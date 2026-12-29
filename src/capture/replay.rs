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

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use super::frame::R;
use crate::media_pipeline::mp4::Mp4Writer;
use crate::media_pipeline::types::MediaTags;
use crate::memory_budget::{self, ResourceMode};
use crate::replay_buffer::{
    CaptureMode, FlushedClip, PacketKind, ReplayBuffer, ReplayConfig, ReplayPacket,
    DEFAULT_BUDGET_BYTES,
};

struct StagingFileGuard {
    path: PathBuf,
    armed: bool,
}

impl StagingFileGuard {
    fn new(path: PathBuf) -> Self {
        Self { path, armed: true }
    }

    fn path(&self) -> &Path {
        &self.path
    }

    fn disarm(&mut self) {
        self.armed = false;
    }
}

impl Drop for StagingFileGuard {
    fn drop(&mut self) {
        if self.armed {
            let _ = std::fs::remove_file(&self.path);
        }
    }
}

fn non_sequential_staging_tag(salt: u64) -> String {
    const ALPHABET: &[u8] = b"bcdfghjkmnpqrstwxyz";
    static MIX: AtomicU64 = AtomicU64::new(0x9E37_79B9_7F4A_7C15);
    let prev = MIX.fetch_add(0xBF58_476D_1CE4_E5B9, Ordering::Relaxed);
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos() as u64)
        .unwrap_or(0);
    let mut state = nanos
        ^ prev.rotate_left(17)
        ^ u64::from(std::process::id()).wrapping_mul(0x94D0_49BB_1331_11EB)
        ^ salt.wrapping_mul(0xD6E8_FEB8_6659_FD93);
    let mut out = String::with_capacity(6);
    for _ in 0..6 {
        state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^= z >> 31;
        out.push(ALPHABET[(z as usize) % ALPHABET.len()] as char);
    }
    out
}

fn create_sibling_staging_file(
    parent: &Path,
    target: &Path,
) -> std::io::Result<(std::fs::File, StagingFileGuard)> {
    static SALT: AtomicU64 = AtomicU64::new(1);
    let stem: String = target
        .file_stem()
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_else(|| "clip".to_string())
        .trim_start_matches('.')
        .chars()
        .filter(|c| c.is_ascii_alphanumeric() || *c == '-' || *c == '_')
        .take(48)
        .collect();
    let prefix = if stem.is_empty() {
        "clip"
    } else {
        stem.as_str()
    };
    let ext = if target
        .extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| e.eq_ignore_ascii_case("mov"))
    {
        "mov"
    } else {
        "mp4"
    };
    for attempt in 0..32u64 {
        let salt = SALT
            .fetch_add(1, Ordering::Relaxed)
            .wrapping_mul(31)
            .wrapping_add(attempt);
        let nonce = non_sequential_staging_tag(salt);
        let candidate = parent.join(format!(".{prefix}.{nonce}.staging.{ext}"));
        match std::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&candidate)
        {
            Ok(file) => return Ok((file, StagingFileGuard::new(candidate))),
            Err(err) if err.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(err) => return Err(err),
        }
    }
    Err(std::io::Error::new(
        std::io::ErrorKind::AlreadyExists,
        format!(
            "Cannot allocate a unique replay clip staging file in {}",
            parent.display()
        ),
    ))
}

fn publish_staged_clip_no_replace_with<M, L>(
    staging: &mut StagingFileGuard,
    destination: &Path,
    try_atomic_move: M,
    try_hard_link: L,
) -> std::io::Result<()>
where
    M: FnOnce(&Path, &Path) -> std::io::Result<()>,
    L: FnOnce(&Path, &Path) -> std::io::Result<()>,
{
    match try_atomic_move(staging.path(), destination) {
        Ok(()) => {
            staging.disarm();
            Ok(())
        }
        Err(err) if err.kind() == std::io::ErrorKind::AlreadyExists => Err(err),
        Err(err) if err.kind() == std::io::ErrorKind::Unsupported => {
            try_hard_link(staging.path(), destination)?;
            let _ = std::fs::remove_file(staging.path());
            staging.disarm();
            Ok(())
        }
        Err(err) => Err(err),
    }
}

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
    yolo: bool,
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
            yolo: policy.mode.is_yolo(),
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
    /// the key frame that opens it, written to a private sibling staging file,
    /// synced, and published to `target` atomically without replacing or
    /// deleting an existing file before any packets are removed from the ring.
    /// A window that holds no picture writes no file, and a write, collision,
    /// or publication failure leaves both any existing file at `target` and
    /// the ring completely intact so the save can be retried to a free path.
    pub fn save(&mut self, target: &Path, title: &str) -> R<FlushedClip> {
        self.save_with_publisher(
            target,
            title,
            disc_os_ffi::fs::atomic_move_no_replace,
            |src, dst| std::fs::hard_link(src, dst),
        )
    }

    fn save_with_publisher<M, L>(
        &mut self,
        target: &Path,
        title: &str,
        try_atomic_move: M,
        try_hard_link: L,
    ) -> R<FlushedClip>
    where
        M: FnOnce(&Path, &Path) -> std::io::Result<()>,
        L: FnOnce(&Path, &Path) -> std::io::Result<()>,
    {
        let width = self.width;
        let height = self.height;
        let fps = self.fps;
        let yolo = self.yolo;
        let title = title.to_string();
        self.ring.flush_after(self.end_ms, self.window_ms, |clip| {
            if clip.packets.is_empty() {
                return Ok(());
            }
            match std::fs::symlink_metadata(target) {
                Ok(meta) if meta.is_dir() => {
                    return Err(format!(
                        "Cannot save replay clip: target {} is a directory",
                        target.display()
                    ));
                }
                Ok(_) => {
                    return Err(format!(
                        "Cannot save replay clip: target {} already exists",
                        target.display()
                    ));
                }
                Err(err) if err.kind() == std::io::ErrorKind::NotFound => {}
                Err(err) => {
                    return Err(format!(
                        "Cannot inspect replay clip target {}: {err}",
                        target.display()
                    ));
                }
            }
            let parent = match target.parent() {
                Some(p) if !p.as_os_str().is_empty() => p,
                _ => Path::new("."),
            };
            let (file, mut staging) = create_sibling_staging_file(parent, target)
                .map_err(|e| format!("Cannot create replay clip staging file: {e}"))?;
            let tags = MediaTags {
                title,
                ..MediaTags::default()
            };
            let mut writer =
                Mp4Writer::create_with_file(staging.path(), file, width, height, fps, &tags, &[])?;
            writer.set_yolo(yolo)?;
            for packet in &clip.packets {
                match packet.kind {
                    PacketKind::Config => writer.set_video_config(packet.bytes.clone()),
                    PacketKind::KeyFrame | PacketKind::DeltaFrame => writer
                        .write_video_sample(&packet.bytes, packet.kind == PacketKind::KeyFrame)?,
                    PacketKind::Audio | PacketKind::AudioAux(_) => {}
                }
            }
            writer.finish()?;
            std::fs::OpenOptions::new()
                .write(true)
                .open(staging.path())
                .and_then(|f| f.sync_data())
                .map_err(|e| {
                    format!(
                        "Cannot sync replay clip staging file {}: {e}",
                        staging.path().display()
                    )
                })?;
            publish_staged_clip_no_replace_with(
                &mut staging,
                target,
                try_atomic_move,
                try_hard_link,
            )
            .map_err(|e| format!("Cannot publish replay clip to {}: {e}", target.display()))?;
            Ok(())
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
        let mut clip = InstantClip::new(CaptureMode::Standard, 64, 64, 25, vec![1, 2, 3]);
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
        let mut clip = InstantClip::new(
            CaptureMode::Professional,
            64,
            64,
            25,
            vec![0x01, 0x42, 0xFF],
        );
        clip.push_picture(0, &sample(5), true)
            .expect("the picture is kept");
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
        let mut clip = InstantClip::new(
            CaptureMode::Professional,
            64,
            64,
            25,
            vec![0x01, 0x42, 0xFF],
        );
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

    #[test]
    fn instant_clip_save_refuses_to_replace_or_delete_existing_clip_and_preserves_ring() {
        use crate::media_pipeline::{
            compute::ComputeTopology,
            h264::{BaselineH264Decoder, RealH264Encoder},
            mp4::read_sample,
            types::MemoryPolicy,
        };
        let dir = scratch("no-replace-existing");
        let (w, h, fps) = (64usize, 64usize, 25u32);
        let topo = ComputeTopology::discover(MemoryPolicy::Standard, false);
        let uv = vec![128u8; (w / 2) * (h / 2)];

        // Produce a real encoded first clip and save it to `target`.
        let mut enc_first = RealH264Encoder::new(w, h, fps, 500);
        let mut first = InstantClip::new(
            CaptureMode::Professional,
            w as u32,
            h as u32,
            fps,
            enc_first.avcc_record(),
        );
        for idx in 0..3u64 {
            let y = vec![(40 + idx * 30) as u8; w * h];
            let (frame, _) = enc_first.encode_yuv420p(&topo, &y, &uv, &uv, idx * 40_000, idx == 0);
            first
                .push_picture(idx * 40, &frame.avcc_sample, frame.keyframe)
                .unwrap();
        }
        let target = dir.join("clip.mp4");
        first
            .save(&target, "First")
            .expect("first clip saves cleanly");
        let original_bytes = std::fs::read(&target).expect("read original clip");
        let tracks = read_tracks(&target).expect("original clip is readable");
        assert_eq!(tracks.len(), 1);
        let mut f = std::fs::File::open(&target).unwrap();
        let first_sample = read_sample(&mut f, &tracks[0], 0).unwrap();
        let mut dec = BaselineH264Decoder::from_avcc(&tracks[0].avcc_record).unwrap();
        let pic = dec.decode_avcc_sample(&first_sample).unwrap();
        assert_eq!((pic.width, pic.height), (64, 64));

        // Produce a second real encoded clip and attempt to save onto `target`.
        let mut enc_second = RealH264Encoder::new(w, h, fps, 500);
        let mut second = InstantClip::new(
            CaptureMode::Professional,
            w as u32,
            h as u32,
            fps,
            enc_second.avcc_record(),
        );
        for idx in 0..3u64 {
            let y = vec![(150 + idx * 20) as u8; w * h];
            let (frame, _) = enc_second.encode_yuv420p(&topo, &y, &uv, &uv, idx * 40_000, idx == 0);
            second
                .push_picture(idx * 40, &frame.avcc_sample, frame.keyframe)
                .unwrap();
        }
        let before = second.window();
        assert_eq!(before.packet_count, 4);

        let err = second
            .save(&target, "Second")
            .expect_err("InstantClip::save must refuse to replace an existing clip");
        assert!(err.contains("already exists"), "unexpected error: {err}");
        assert!(target.is_file(), "existing clip must not be deleted");
        assert_eq!(
            std::fs::read(&target).unwrap(),
            original_bytes,
            "existing clip bytes must remain untouched"
        );
        assert_eq!(
            second.window().packet_count,
            before.packet_count,
            "ring packets must stay intact after refused overwrite"
        );
        assert_eq!(second.window().resident_bytes, before.resident_bytes);

        let staging_leftovers: Vec<_> = std::fs::read_dir(&dir)
            .unwrap()
            .filter_map(|e| e.ok())
            .filter(|e| e.file_name().to_string_lossy().contains(".staging."))
            .collect();
        assert!(
            staging_leftovers.is_empty(),
            "no staging leftovers after refusal"
        );

        // Retrying to a free destination succeeds without touching `target`.
        let second_target = dir.join("second-clip.mov");
        let receipt = second
            .save(&second_target, "Second")
            .expect("retry to free .mov path succeeds");
        assert_eq!(receipt.video_packet_count, 3);
        assert_eq!(second.window().packet_count, 0);
        assert_eq!(std::fs::read(&target).unwrap(), original_bytes);
        let mov_bytes = std::fs::read(&second_target).unwrap();
        assert!(
            mov_bytes.windows(4).any(|w| w == b"qt  "),
            "QuickTime brand preserved"
        );
        assert_eq!(read_tracks(&second_target).unwrap().len(), 1);
    }

    #[test]
    fn instant_clip_save_refuses_atomic_race_and_supports_hard_link_fallback() {
        let dir = scratch("atomic-race-and-fallback");
        let mut clip = InstantClip::new(
            CaptureMode::Professional,
            64,
            64,
            25,
            vec![0x01, 0x42, 0xFF],
        );
        clip.push_picture(0, &sample(5), true).unwrap();
        clip.push_picture(40, &sample(1), false).unwrap();
        let before = clip.window();

        // Simulate a TOCTOU race: `raced` does not exist during pre-check,
        // then another writer creates it before atomic_move_no_replace runs.
        let raced = dir.join("raced.mp4");
        let sentinel = b"CONCURRENT-CLIP-MUST-NOT-BE-REPLACED";
        let err = clip
            .save_with_publisher(
                &raced,
                "Race",
                |src, dst| {
                    std::fs::write(dst, sentinel)?;
                    disc_os_ffi::fs::atomic_move_no_replace(src, dst)
                },
                |src, dst| std::fs::hard_link(src, dst),
            )
            .expect_err("atomic no-replace move must refuse concurrent destination");
        assert!(
            err.contains("Cannot publish replay clip"),
            "unexpected error: {err}"
        );
        assert_eq!(
            std::fs::read(&raced).unwrap(),
            sentinel,
            "concurrently created clip must remain untouched"
        );
        assert_eq!(
            clip.window().packet_count,
            before.packet_count,
            "ring stays intact after atomic race refusal"
        );
        let leftovers: Vec<_> = std::fs::read_dir(&dir)
            .unwrap()
            .filter_map(|e| e.ok())
            .filter(|e| e.file_name().to_string_lossy().contains(".staging."))
            .collect();
        assert!(
            leftovers.is_empty(),
            "staging sibling removed after race refusal"
        );

        // Unsupported atomic move falls back to hard_link cleanly without
        // leaving staging siblings behind.
        let fallback = dir.join("fallback.mp4");
        let receipt = clip
            .save_with_publisher(
                &fallback,
                "Fallback",
                |_src, _dst| {
                    Err(std::io::Error::new(
                        std::io::ErrorKind::Unsupported,
                        "simulated unsupported renameat2",
                    ))
                },
                |src, dst| std::fs::hard_link(src, dst),
            )
            .expect("hard_link fallback publishes cleanly");
        assert_eq!(receipt.video_packet_count, 2);
        assert!(fallback.is_file());
        assert_eq!(read_tracks(&fallback).unwrap().len(), 1);
        let leftovers: Vec<_> = std::fs::read_dir(&dir)
            .unwrap()
            .filter_map(|e| e.ok())
            .filter(|e| e.file_name().to_string_lossy().contains(".staging."))
            .collect();
        assert!(
            leftovers.is_empty(),
            "staging sibling removed after hard_link publish"
        );
    }
}
