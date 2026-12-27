//! The instant clip: the recent window of a capture, kept while the capture
//! runs and handed over as a file of its own when it stops.
//!
//! A capture writes its whole recording as it goes, and the file it writes
//! cannot be cut without reading it back. The ring behind this module holds
//! the newest window of the recording in memory as the pictures are encoded,
//! so the product can save what just played from the packets it already has.
//! Both capture modes run the same ring; the mode rides on the receipt.
//!
//! The module starts no external program, holds no unsafe code and writes
//! its file with the product's own MP4 writer, so a saved clip carries the
//! same playback-only metadata as every other file the product writes.

use std::path::Path;

use super::frame::R;
use crate::media_pipeline::mp4::Mp4Writer;
use crate::media_pipeline::types::MediaTags;
use crate::memory_budget::{self, ResourceMode};
use crate::replay_buffer::{
    CaptureMode, FlushedClip, PacketKind, ReplayBuffer, ReplayConfig, ReplayPacket,
    DEFAULT_BUDGET_BYTES,
};

/// How far back the instant clip reaches: the last thirty seconds.
pub const CLIP_WINDOW_MS: u64 = 30_000;

/// The recent window of one capture, kept while the capture runs.
///
/// The window is fed the encoded pictures as they are written, so what the
/// product saves is what the encoder produced and not a second reading of
/// the source. Saving hands the retained window over as a file and answers
/// with the receipt that describes it, so a clip is never described as more
/// than it holds.
pub struct InstantClip {
    ring: ReplayBuffer,
    /// The decoder configuration record the pictures were encoded with. A
    /// clip that starts at a key frame still needs it to be playable, so it
    /// travels with the first key frame into the ring.
    avcc: Vec<u8>,
    admitted: bool,
    width: u32,
    height: u32,
    fps: u32,
    window_ms: u64,
    end_ms: u64,
}

impl InstantClip {
    /// Start keeping the recent window of a capture of the given mode under
    /// the active shared memory budget.
    ///
    /// The pictures are described by the size, the rate and the decoder
    /// configuration record of the encoder that is writing the capture, so
    /// the clip the window becomes can be decoded on its own.
    pub fn new(mode: CaptureMode, width: u32, height: u32, fps: u32, avcc: Vec<u8>) -> Self {
        let policy = memory_budget::shared_system_policy();
        Self::with_policy(mode, width, height, fps, avcc, &policy)
    }

    /// Start keeping the recent window of a capture under a specific R16
    /// resource mode (`Standard` or `Performance`) combined with the shared
    /// configured ceiling and reservation.
    pub fn new_with_resource_mode(
        mode: CaptureMode,
        resource_mode: ResourceMode,
        width: u32,
        height: u32,
        fps: u32,
        avcc: Vec<u8>,
    ) -> Self {
        let policy = memory_budget::policy_for(resource_mode);
        Self::with_policy(mode, width, height, fps, avcc, &policy)
    }

    fn with_policy(
        mode: CaptureMode,
        width: u32,
        height: u32,
        fps: u32,
        avcc: Vec<u8>,
        policy: &memory_budget::BudgetPolicy,
    ) -> Self {
        let budget = memory_budget::capture_ring_budget(policy, DEFAULT_BUDGET_BYTES);
        let config = ReplayConfig::new(mode, CLIP_WINDOW_MS, budget)
            .unwrap_or_else(|_| ReplayConfig::default_for(mode));
        Self {
            ring: ReplayBuffer::new(config),
            avcc,
            admitted: false,
            width,
            height,
            fps: fps.max(1),
            window_ms: CLIP_WINDOW_MS,
            end_ms: 0,
        }
    }

    /// How much of the capture the ring is holding right now.
    pub fn window(&self) -> crate::replay_buffer::ReplayWindow {
        self.ring.inspect()
    }

    /// Admit one encoded picture into the window.
    ///
    /// The configuration record is admitted once, ahead of the first picture,
    /// so a clip cut out of the window carries the record a decoder needs. A
    /// picture larger than the whole budget is refused by the ring and the
    /// refusal is passed on, so a capture is never told it kept a picture it
    /// did not keep.
    pub fn push_picture(&mut self, pts_ms: u64, sample: &[u8], keyframe: bool) -> R<()> {
        if !self.admitted {
            self.admitted = true;
            if !self.avcc.is_empty() {
                self.ring
                    .push(ReplayPacket {
                        kind: PacketKind::Config,
                        pts_ms,
                        bytes: self.avcc.clone(),
                    })
                    .map_err(|e| e.to_string())?;
            }
        }
        self.ring
            .push(ReplayPacket {
                kind: if keyframe {
                    PacketKind::KeyFrame
                } else {
                    PacketKind::DeltaFrame
                },
                pts_ms,
                bytes: sample.to_vec(),
            })
            .map_err(|e| e.to_string())?;
        self.end_ms = self.end_ms.max(pts_ms);
        Ok(())
    }

    /// Hand the recent window over as a file of its own.
    ///
    /// The window is snapshotted at the newest picture the ring holds and at
    /// the key frame that opens it, written to a staging file, and published
    /// to `target` before any packets are removed from the ring. A window that
    /// holds no picture writes no file, and a write or publication failure
    /// leaves the ring completely intact so the save can be retried.
    pub fn save(&mut self, target: &Path, title: &str) -> R<FlushedClip> {
        let width = self.width;
        let height = self.height;
        let fps = self.fps;
        let title = title.to_string();
        self.ring.flush_after(self.end_ms, self.window_ms, |clip| {
            if clip.packets.is_empty() {
                return Ok(());
            }
            if target.is_dir() {
                return Err(format!(
                    "Cannot save replay clip: target {} is a directory",
                    target.display()
                ));
            }
            let parent = match target.parent() {
                Some(p) if !p.as_os_str().is_empty() => p,
                _ => Path::new("."),
            };
            let stamp = std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_nanos())
                .unwrap_or(0);
            let stem = target
                .file_name()
                .map(|n| n.to_string_lossy().into_owned())
                .unwrap_or_else(|| "clip.mp4".to_string());
            let staging = parent.join(format!(".{stem}.{}.{stamp}.tmp", std::process::id()));
            let tags = MediaTags {
                title,
                ..MediaTags::default()
            };
            let write_result = (|| -> R<()> {
                let mut writer = Mp4Writer::create(&staging, width, height, fps, &tags, &[])?;
                for packet in &clip.packets {
                    match packet.kind {
                        PacketKind::Config => writer.set_video_config(packet.bytes.clone()),
                        PacketKind::KeyFrame | PacketKind::DeltaFrame => writer
                            .write_video_sample(&packet.bytes, packet.kind == PacketKind::KeyFrame)?,
                        PacketKind::Audio | PacketKind::AudioAux(_) => {}
                    }
                }
                writer.finish()?;
                if cfg!(windows) && target.exists() {
                    let _ = std::fs::remove_file(target);
                }
                std::fs::rename(&staging, target)
                    .map_err(|e| format!("Cannot publish replay clip to {}: {e}", target.display()))?;
                Ok(())
            })();
            if write_result.is_err() {
                let _ = std::fs::remove_file(&staging);
            }
            write_result
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::media_pipeline::mp4::read_tracks;
    use crate::replay_buffer::CaptureMode;

    /// One AVCC sample carrying a single production NAL unit, so the
    /// writer's own playback-only rule accepts the picture.
    fn sample(nal_type: u8) -> Vec<u8> {
        vec![0, 0, 0, 2, nal_type, 0x80]
    }

    fn scratch(tag: &str) -> std::path::PathBuf {
        let stamp = std::time::SystemTime::now()
            .duration_since(std::time::SystemTime::UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let dir = std::env::temp_dir().join(format!("capture-replay-{stamp}-{tag}"));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("scratch");
        dir
    }

    #[test]
    fn a_window_that_holds_nothing_saves_no_clip() {
        let dir = scratch("empty");
        let mut clip = InstantClip::new(CaptureMode::Basic, 64, 64, 25, vec![1, 2, 3]);
        assert_eq!(clip.window().packet_count, 0);
        let receipt = clip
            .save(&dir.join("clip.mp4"), "Clip")
            .expect("an empty window is answered honestly");
        assert_eq!(receipt.packet_count, 0);
        assert!(!dir.join("clip.mp4").exists());
    }

    #[test]
    fn the_recent_window_is_saved_as_a_playable_clip() {
        let dir = scratch("saved");
        // The configuration record and three pictures: a key frame that opens
        // the window and the differences that follow it.
        let mut clip = InstantClip::new(CaptureMode::Professional, 64, 64, 25, vec![0x01, 0x42, 0xFF]);
        clip.push_picture(0, &sample(5), true).expect("the picture is kept");
        clip.push_picture(40, &sample(1), false)
            .expect("the difference is kept");
        clip.push_picture(80, &sample(1), false)
            .expect("the difference is kept");
        let held = clip.window();
        assert_eq!(held.mode, CaptureMode::Professional);
        assert_eq!(held.packet_count, 4);
        assert!(held.starts_at_keyframe);

        let target = dir.join("clip.mp4");
        let receipt = clip.save(&target, "Clip").expect("the clip is saved");
        assert!(target.is_file());
        assert_eq!(receipt.mode, CaptureMode::Professional);
        assert_eq!(receipt.packet_count, 4);
        assert_eq!(receipt.video_packet_count, 3);
        assert!(receipt.starts_at_keyframe);
        assert!(!receipt.front_trimmed);
        assert_eq!(receipt.duration_ms, 80);

        let tracks = read_tracks(&target).expect("the clip is read back");
        assert_eq!(tracks.len(), 1);
        assert!(tracks[0].is_video());
        assert_eq!(clip.window().packet_count, 0);
    }

    #[test]
    fn failed_instant_clip_save_preserves_ring_packets_for_retry() {
        let dir = scratch("failed-save-retry");
        let mut clip = InstantClip::new(CaptureMode::Professional, 64, 64, 25, vec![0x01, 0x42, 0xFF]);
        clip.push_picture(0, &sample(5), true).unwrap();
        clip.push_picture(40, &sample(1), false).unwrap();
        clip.push_picture(80, &sample(1), false).unwrap();
        let before = clip.window();
        assert_eq!(before.packet_count, 4);

        // Saving into a missing parent directory fails without flushing the ring.
        let missing = dir.join("does-not-exist").join("clip.mp4");
        assert!(clip.save(&missing, "Clip").is_err());
        assert_eq!(clip.window().packet_count, before.packet_count);
        assert_eq!(clip.window().resident_bytes, before.resident_bytes);

        // Saving onto a directory path also fails without flushing the ring.
        assert!(clip.save(&dir, "Clip").is_err());
        assert_eq!(clip.window().packet_count, before.packet_count);
        assert_eq!(clip.window().resident_bytes, before.resident_bytes);

        // Retrying to a valid target succeeds with every packet intact, then flushes.
        let target = dir.join("recovered.mp4");
        let receipt = clip.save(&target, "Clip").expect("retry save succeeds");
        assert!(target.is_file());
        assert_eq!(receipt.packet_count, 4);
        assert_eq!(receipt.video_packet_count, 3);
        assert_eq!(clip.window().packet_count, 0);
        let tracks = read_tracks(&target).expect("recovered clip is readable");
        assert_eq!(tracks.len(), 1);
        assert!(tracks[0].is_video());
    }
}