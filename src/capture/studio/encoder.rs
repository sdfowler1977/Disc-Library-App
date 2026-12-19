//! Encoder configuration and the packet scheduler both outputs share.
//!
//! The Studio mode records and streams through one packet stream: a config
//! packet first, then key frames on a fixed cadence with delta frames in
//! between, and audio packets interleaved by their own timeline. This module
//! owns the configuration, the schedule and the recording file format; the
//! codec itself is the operating system's (Media Foundation on Windows, the
//! driver encoder when the user forces hardware), and the bytes it produces
//! ride inside the packets scheduled here.

use std::fs::File;
use std::io::Write;
use std::path::{Path, PathBuf};

use super::super::analysis::AudioChunk;
use super::super::config::{StudioSettings, EncoderPreference};
use super::super::frame::R;

/// The video codec the Studio mode schedules. H.264 is the one every RTMP
/// endpoint, every SDI encoder and Media Foundation agree on.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Codec {
    #[default]
    H264,
}

/// Everything the encoder needs to know about one output.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct EncoderConfig {
    pub codec: Codec,
    pub width: u32,
    pub height: u32,
    pub fps: u32,
    pub video_bitrate_kbps: u32,
    pub audio_bitrate_kbps: u32,
    pub audio_sample_rate: u32,
    pub audio_channels: u16,
    pub preference: EncoderPreference,
}

impl EncoderConfig {
    /// Build the output configuration from the persisted Studio settings
    /// and the composited canvas size. The audio side follows the WASAPI
    /// loopback the Basic mode already standardised on: 48 kHz stereo.
    pub fn from_settings(studio: &StudioSettings, width: u32, height: u32) -> R<Self> {
        if width == 0 || height == 0 || width % 2 != 0 || height % 2 != 0 {
            return Err(format!(
                "The encoder needs an even, non-empty canvas, got {width}x{height}"
            ));
        }
        if !(5..=60).contains(&studio.fps) {
            return Err("The studio capture rate must be between 5 and 60 fps".into());
        }
        if !(500..=100_000).contains(&studio.video_bitrate_kbps) {
            return Err("The video bitrate must be between 500 and 100000 kbps".into());
        }
        if !(32..=512).contains(&studio.audio_bitrate_kbps) {
            return Err("The audio bitrate must be between 32 and 512 kbps".into());
        }
        Ok(Self {
            codec: Codec::H264,
            width,
            height,
            fps: studio.fps,
            video_bitrate_kbps: studio.video_bitrate_kbps,
            audio_bitrate_kbps: studio.audio_bitrate_kbps,
            audio_sample_rate: 48_000,
            audio_channels: 2,
            preference: studio.encoder,
        })
    }
}

/// The kinds of packet the stream carries.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PacketKind {
    /// The codec configuration (SPS/PPS equivalent), sent once before media.
    Config,
    /// A full picture: decoders can resynchronise here.
    KeyFrame,
    /// A difference from the previous picture.
    DeltaFrame,
    /// An audio block.
    Audio,
}

impl PacketKind {
    /// The wire byte for this kind.
    pub fn code(&self) -> u8 {
        match self {
            PacketKind::Config => 0,
            PacketKind::KeyFrame => 1,
            PacketKind::DeltaFrame => 2,
            PacketKind::Audio => 3,
        }
    }

    pub fn from_code(code: u8) -> Option<Self> {
        Some(match code {
            0 => PacketKind::Config,
            1 => PacketKind::KeyFrame,
            2 => PacketKind::DeltaFrame,
            3 => PacketKind::Audio,
            _ => return None,
        })
    }
}

/// One scheduled packet: what it is, when it belongs, and its bytes.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Packet {
    pub kind: PacketKind,
    pub pts_ms: u64,
    pub bytes: Vec<u8>,
}

/// The little-endian PCM payload of an audio chunk, the bytes an audio
/// packet carries.
pub fn audio_packet_bytes(chunk: &AudioChunk) -> Vec<u8> {
    let mut out = Vec::with_capacity(chunk.samples.len() * 2);
    for sample in &chunk.samples {
        out.extend_from_slice(&sample.to_le_bytes());
    }
    out
}

/// The packetizer state machine: given presentation timestamps it decides
/// which packet kind goes out next and enforces that each stream's timestamps
/// only advance. Pure and deterministic, so the schedule is testable without
/// a codec, a socket or a file.
pub struct Packetizer {
    config: EncoderConfig,
    key_interval_frames: u32,
    frames_since_key: u32,
    config_emitted: bool,
    video_started: bool,
    audio_started: bool,
    last_video_pts: u64,
    last_audio_pts: u64,
    video_packets: u64,
    audio_packets: u64,
}

impl Packetizer {
    /// A packetizer for one output. `key_interval_seconds` bounds how far a
    /// decoder can be from a resynchronisation point.
    pub fn new(config: EncoderConfig, key_interval_seconds: u32) -> R<Self> {
        if !(1..=10).contains(&key_interval_seconds) {
            return Err("The key frame interval must be between 1 and 10 seconds".into());
        }
        Ok(Self {
            config,
            key_interval_frames: key_interval_seconds.saturating_mul(config.fps),
            // Seeded to the interval so the first media packet is a key frame.
            frames_since_key: key_interval_seconds.saturating_mul(config.fps),
            config_emitted: false,
            video_started: false,
            audio_started: false,
            last_video_pts: 0,
            last_audio_pts: 0,
            video_packets: 0,
            audio_packets: 0,
        })
    }

    pub fn config(&self) -> &EncoderConfig {
        &self.config
    }

    pub fn video_packet_count(&self) -> u64 {
        self.video_packets
    }

    pub fn audio_packet_count(&self) -> u64 {
        self.audio_packets
    }

    /// The kind of the next video packet at `pts_ms`.
    pub fn next_video(&mut self, pts_ms: u64) -> R<PacketKind> {
        if self.video_started && pts_ms <= self.last_video_pts {
            return Err(format!(
                "video timestamps must advance: {pts_ms} after {}",
                self.last_video_pts
            ));
        }
        self.video_started = true;
        self.last_video_pts = pts_ms;
        let kind = if !self.config_emitted {
            self.config_emitted = true;
            PacketKind::Config
        } else if self.frames_since_key.saturating_add(1) >= self.key_interval_frames {
            // The frame about to be emitted is the key-interval-th frame
            // since the last key frame, so it starts a new group.
            PacketKind::KeyFrame
        } else {
            PacketKind::DeltaFrame
        };
        if kind == PacketKind::KeyFrame {
            self.frames_since_key = 0;
        } else if kind == PacketKind::DeltaFrame {
            self.frames_since_key += 1;
        }
        self.video_packets += 1;
        Ok(kind)
    }

    /// The kind of the next audio packet at `pts_ms`. Audio keeps its own
    /// timeline; the engine interleaves the two streams by send order.
    pub fn next_audio(&mut self, pts_ms: u64) -> R<PacketKind> {
        if self.audio_started && pts_ms <= self.last_audio_pts {
            return Err(format!(
                "audio timestamps must advance: {pts_ms} after {}",
                self.last_audio_pts
            ));
        }
        self.audio_started = true;
        self.last_audio_pts = pts_ms;
        self.audio_packets += 1;
        Ok(PacketKind::Audio)
    }
}

/// Where scheduled packets go: a recording file, a stream connection, or a
/// test collector.
pub trait PacketSink {
    /// Accept one packet.
    fn write_packet(&mut self, packet: &Packet) -> R<()>;
    /// Flush and close. Idempotent.
    fn finish(&mut self) -> R<()>;
}

/// The recording file output: an eight-byte magic header followed by
/// length-prefixed packets - the same stream a streaming sink sends over the
/// wire, so a recording can be replayed through the streaming path unchanged.
pub struct PacketFileSink {
    path: PathBuf,
    file: Option<File>,
    packets: u64,
    payload_bytes: u64,
}

const PACKET_FILE_MAGIC: &[u8; 8] = b"DSCPkt\x01\x00";

impl PacketFileSink {
    pub fn create(path: PathBuf) -> R<Self> {
        let file = File::create(&path)
            .map_err(|e| format!("Could not create the packet file {}: {e}", path.display()))?;
        let mut sink = Self {
            path,
            file: Some(file),
            packets: 0,
            payload_bytes: 0,
        };
        let file = sink.file.as_mut().ok_or("The packet file is closed")?;
        file.write_all(PACKET_FILE_MAGIC)
            .map_err(|e| format!("Could not write the packet file header: {e}"))?;
        Ok(sink)
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    /// (packets written, payload bytes written).
    pub fn stats(&self) -> (u64, u64) {
        (self.packets, self.payload_bytes)
    }
}

impl PacketSink for PacketFileSink {
    fn write_packet(&mut self, packet: &Packet) -> R<()> {
        let len = u32::try_from(packet.bytes.len())
            .map_err(|_| "A packet payload exceeds 4 GiB".to_string())?;
        let mut out = Vec::with_capacity(13 + packet.bytes.len());
        out.push(packet.kind.code());
        out.extend_from_slice(&packet.pts_ms.to_le_bytes());
        out.extend_from_slice(&len.to_le_bytes());
        out.extend_from_slice(&packet.bytes);
        let file = self.file.as_mut().ok_or("The packet file is closed")?;
        file.write_all(&out)
            .map_err(|e| format!("Could not write a packet to {}: {e}", self.path.display()))?;
        self.packets += 1;
        self.payload_bytes += packet.bytes.len() as u64;
        Ok(())
    }

    fn finish(&mut self) -> R<()> {
        // Dropping the file flushes and closes it; finishing twice is fine.
        self.file = None;
        Ok(())
    }
}

/// Read a packet file back, the round-trip half of [`PacketFileSink`].
pub fn read_packet_file(path: &Path) -> R<Vec<Packet>> {
    let bytes =
        std::fs::read(path).map_err(|e| format!("Could not read the packet file: {e}"))?;
    if bytes.len() < PACKET_FILE_MAGIC.len() || &bytes[..PACKET_FILE_MAGIC.len()] != PACKET_FILE_MAGIC {
        return Err("The file is not a capture packet file".into());
    }
    let mut out = Vec::new();
    let mut index = PACKET_FILE_MAGIC.len();
    while index < bytes.len() {
        if index + 13 > bytes.len() {
            return Err("The packet file holds a truncated packet header".into());
        }
        let kind = PacketKind::from_code(bytes[index])
            .ok_or("The packet file holds an unknown packet kind")?;
        let pts_ms = u64::from_le_bytes(bytes[index + 1..index + 9].try_into().unwrap());
        let len = u32::from_le_bytes(bytes[index + 9..index + 13].try_into().unwrap()) as usize;
        if index + 13 + len > bytes.len() {
            return Err("The packet file holds a truncated packet payload".into());
        }
        out.push(Packet {
            kind,
            pts_ms,
            bytes: bytes[index + 13..index + 13 + len].to_vec(),
        });
        index += 13 + len;
    }
    Ok(out)
}

/// A sink that keeps every packet in memory: the test seam for the whole
/// engine pipeline.
#[derive(Default)]
pub struct MemorySink {
    pub packets: Vec<Packet>,
    pub finished: bool,
}

impl PacketSink for MemorySink {
    fn write_packet(&mut self, packet: &Packet) -> R<()> {
        self.packets.push(packet.clone());
        Ok(())
    }

    fn finish(&mut self) -> R<()> {
        self.finished = true;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use super::super::super::config::StudioSettings;

    fn config() -> EncoderConfig {
        EncoderConfig::from_settings(&StudioSettings::default(), 1_920, 1_080).unwrap()
    }

    #[test]
    fn encoder_config_comes_from_the_settings() {
        let studio = StudioSettings {
            fps: 60,
            video_bitrate_kbps: 12_000,
            audio_bitrate_kbps: 256,
            encoder: EncoderPreference::Hardware,
            ..StudioSettings::default()
        };
        let config = EncoderConfig::from_settings(&studio, 1_280, 720).unwrap();
        assert_eq!(config.codec, Codec::H264);
        assert_eq!((config.width, config.height), (1_280, 720));
        assert_eq!(config.fps, 60);
        assert_eq!(config.video_bitrate_kbps, 12_000);
        assert_eq!(config.audio_bitrate_kbps, 256);
        assert_eq!(config.audio_sample_rate, 48_000);
        assert_eq!(config.audio_channels, 2);
        assert_eq!(config.preference, EncoderPreference::Hardware);
    }

    #[test]
    fn encoder_config_refuses_unhonourable_outputs() {
        let settings = StudioSettings::default();
        assert!(EncoderConfig::from_settings(&settings, 1_921, 1_080).is_err());
        assert!(EncoderConfig::from_settings(&settings, 0, 1_080).is_err());
        let mut bad = settings.clone();
        bad.fps = 4;
        assert!(EncoderConfig::from_settings(&bad, 64, 64).is_err());
        let mut bad = settings.clone();
        bad.video_bitrate_kbps = 100;
        assert!(EncoderConfig::from_settings(&bad, 64, 64).is_err());
        let mut bad = settings.clone();
        bad.audio_bitrate_kbps = 1_000;
        assert!(EncoderConfig::from_settings(&bad, 64, 64).is_err());
    }

    #[test]
    fn packet_kinds_survive_the_wire_byte() {
        for kind in [
            PacketKind::Config,
            PacketKind::KeyFrame,
            PacketKind::DeltaFrame,
            PacketKind::Audio,
        ] {
            assert_eq!(PacketKind::from_code(kind.code()), Some(kind));
        }
        assert_eq!(PacketKind::from_code(7), None);
    }

    #[test]
    fn the_schedule_puts_config_first_then_keys_on_the_cadence() {
        let mut packetizer = Packetizer::new(config(), 2).unwrap();
        // First packet: the config packet.
        assert_eq!(packetizer.next_video(0).unwrap(), PacketKind::Config);
        // Second: the first key frame, so decoders can start anywhere.
        assert_eq!(packetizer.next_video(33).unwrap(), PacketKind::KeyFrame);
        // Then delta frames until the interval (2 seconds at 30 fps = 60) hits.
        for i in 0..59 {
            assert_eq!(
                packetizer.next_video(66 + i * 33).unwrap(),
                PacketKind::DeltaFrame,
                "frame {i}"
            );
        }
        assert_eq!(packetizer.next_video(66 + 59 * 33).unwrap(), PacketKind::KeyFrame);
        assert_eq!(packetizer.video_packet_count(), 62);
        // Timestamps must only advance, on video and on audio alike.
        assert!(packetizer.next_video(66 + 59 * 33).is_err());
        assert!(packetizer.next_video(10).is_err());
        assert!(packetizer.next_audio(100).is_ok());
        assert!(packetizer.next_audio(100).is_err());
        assert!(packetizer.next_audio(50).is_err());
    }

    #[test]
    fn audio_timestamps_start_free_and_then_advance() {
        let mut packetizer = Packetizer::new(config(), 2).unwrap();
        // The very first audio packet at pts 0 is legal.
        assert_eq!(packetizer.next_audio(0).unwrap(), PacketKind::Audio);
        assert!(packetizer.next_audio(0).is_err());
        assert_eq!(packetizer.next_audio(21).unwrap(), PacketKind::Audio);
        assert_eq!(packetizer.audio_packet_count(), 2);
    }

    #[test]
    fn packetizer_refuses_absurd_key_intervals() {
        assert!(Packetizer::new(config(), 0).is_err());
        assert!(Packetizer::new(config(), 11).is_err());
        assert!(Packetizer::new(config(), 1).is_ok());
    }

    #[test]
    fn audio_packet_bytes_are_little_endian_pcm() {
        let chunk = AudioChunk {
            sample_rate: 48_000,
            channels: 2,
            samples: vec![0x0102i16, -2i16, 0x7fff],
        };
        let bytes = audio_packet_bytes(&chunk);
        assert_eq!(bytes.len(), 6);
        assert_eq!(&bytes[..2], &[0x02, 0x01]);
        assert_eq!(&bytes[2..4], &[0xfe, 0xff]);
        assert_eq!(&bytes[4..6], &[0xff, 0x7f]);
    }

    #[test]
    fn the_packet_file_round_trips() {
        let mut path = std::env::temp_dir();
        path.push(format!(
            "disc_capture_encoder_test-{}-{}.pkt",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_nanos())
                .unwrap_or(0)
        ));
        let mut sink = PacketFileSink::create(path.clone()).unwrap();
        let packets = vec![
            Packet {
                kind: PacketKind::Config,
                pts_ms: 0,
                bytes: Vec::new(),
            },
            Packet {
                kind: PacketKind::KeyFrame,
                pts_ms: 0,
                bytes: vec![1, 2, 3, 4],
            },
            Packet {
                kind: PacketKind::Audio,
                pts_ms: 21,
                bytes: vec![0xff, 0x7f],
            },
        ];
        for packet in &packets {
            sink.write_packet(packet).unwrap();
        }
        assert_eq!(sink.stats(), (3, 6));
        sink.finish().unwrap();
        // Finishing twice is harmless.
        sink.finish().unwrap();

        let restored = read_packet_file(&path).unwrap();
        assert_eq!(restored, packets);
        std::fs::remove_file(&path).ok();
    }

    #[test]
    fn packet_file_reading_refuses_garbage() {
        let mut path = std::env::temp_dir();
        path.push(format!(
            "disc_capture_encoder_bad-{}-{}.pkt",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_nanos())
                .unwrap_or(0)
        ));
        std::fs::write(&path, b"not a packet file at all, friend").unwrap();
        assert!(read_packet_file(&path).unwrap_err().contains("not a capture packet file"));
        // A valid header with a truncated payload is caught.
        let mut bytes = PACKET_FILE_MAGIC.to_vec();
        bytes.push(PacketKind::KeyFrame.code());
        bytes.extend_from_slice(&0u64.to_le_bytes());
        bytes.extend_from_slice(&10u32.to_le_bytes());
        bytes.extend_from_slice(&[1, 2, 3]);
        std::fs::write(&path, &bytes).unwrap();
        assert!(read_packet_file(&path).unwrap_err().contains("truncated"));
        std::fs::remove_file(&path).ok();
    }

    #[test]
    fn memory_sink_collects_and_finishes() {
        let mut sink = MemorySink::default();
        sink.write_packet(&Packet {
            kind: PacketKind::Audio,
            pts_ms: 5,
            bytes: vec![9],
        })
        .unwrap();
        assert!(!sink.finished);
        sink.finish().unwrap();
        assert!(sink.finished);
        assert_eq!(sink.packets.len(), 1);
    }
}
