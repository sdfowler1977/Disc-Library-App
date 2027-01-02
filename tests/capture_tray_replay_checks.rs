//! Headless tray replay checks.
//!
//! These checks drive the tray replay controller over a synthetic
//! constant feed and prove the whole headless path end to end: the feed
//! lifecycle through the tray menu dispatch, the overload step-down mid
//! stream with the replay buffer intact, the automatic recovery when the
//! headroom returns, the keyframe-aligned multi-track save and its clip
//! file round-trip, the counter-named second save after the feed stops,
//! the owner action queue, and the tray no-op parity on platforms without
//! a shell notification area.

use disc_library::capture_tray_replay::{
    is_compliant_clip_filename, read_clip_file, tray_available, CaptureError, CaptureMode,
    EncodeTier, FeedState, FrameObservation, OwnerAction, PacketKind, ReplayPacket,
    TrayReplayController, MENU_KEEP_MEDIUM, MENU_OPEN_WINDOW, MENU_QUIT, MENU_SAVE_REPLAY,
    MENU_START_STOP,
};
use disc_os_ffi::tray_win::TrayEvent;
use std::path::{Path, PathBuf};

/// Build one packet of a synthetic multi-track feed.
fn packet(kind: PacketKind, pts_ms: u64, size: usize) -> ReplayPacket {
    ReplayPacket {
        kind,
        pts_ms,
        bytes: vec![kind.code().unwrap(); size],
    }
}

/// A unique scratch directory inside the project work tree, under the build
/// directory. The directory removes itself when the guard drops.
struct Scratch {
    path: PathBuf,
}

impl Scratch {
    fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.path);
    }
}

fn scratch_directory(label: &str) -> Scratch {
    let root = Path::new(option_env!("CARGO_MANIFEST_DIR").unwrap_or("."));
    let path = root
        .join("bloat").join("tmp")
        .join("capture-tray-replay-checks-scratch")
        .join(format!(
            "{label}-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .subsec_nanos()
        ));
    std::fs::create_dir_all(&path).expect("the scratch directory creates");
    Scratch { path }
}

/// The whole headless path: a tray-driven lifecycle over a synthetic
/// constant feed, an overload step-down mid stream, the recovery, two
/// counter-named saves with their clip round-trips, and the quit.
#[test]
fn the_whole_headless_path_runs_end_to_end() {
    let directory = scratch_directory("headless-session");
    let mut controller = TrayReplayController::new(CaptureMode::Standard);

    // The tray shows on every platform; here it is the no-op parity.
    assert_eq!(tray_available(), cfg!(windows));
    controller.show_tray().expect("the tray shows");
    assert!(controller.tray_shown());
    controller.set_save_directory(directory.path().to_path_buf());

    // The feed starts through the tray menu, exactly as the shell's click
    // would deliver it.
    assert_eq!(controller.feed_state(), FeedState::Stopped);
    controller.dispatch_tray_event(TrayEvent::Menu(MENU_START_STOP));
    assert_eq!(controller.feed_state(), FeedState::Running);

    // Twenty seconds of a synthetic constant feed: the configuration, a
    // key frame every second, a difference in between, audio every two
    // seconds.
    controller
        .ingest(packet(PacketKind::Config, 0, 16))
        .expect("the configuration admits");
    for second in 0..20u64 {
        controller
            .ingest(packet(PacketKind::KeyFrame, second * 1_000, 64))
            .expect("the key frame admits");
        if second > 0 {
            controller
                .ingest(packet(PacketKind::DeltaFrame, second * 1_000 - 500, 12))
                .expect("the difference admits");
        }
        if second < 10 {
            controller
                .ingest(packet(PacketKind::Audio, second * 2_000 + 100, 96))
                .expect("the audio admits");
        }
    }
    let fed = controller.status().window.packet_count;
    assert_eq!(fed, 50, "the whole feed is retained in the ring");

    // The overload steps in mid stream: three late frames step the encode
    // tier down, and the replay buffer survives the step untouched.
    for index in 0..3 {
        controller.observe_frame(FrameObservation::new(
            21_000 + index * 33,
            120,
            33,
            false,
        ));
    }
    assert_eq!(controller.tier(), EncodeTier::Reduced);
    assert_eq!(controller.status().window.packet_count, fed);
    assert_eq!(controller.tooltip(), "Disc Library - capturing (reduced quality)");

    // The feed keeps running through the step down.
    controller
        .ingest(packet(PacketKind::KeyFrame, 20_000, 64))
        .expect("the feed keeps admitting after the step down");
    assert_eq!(controller.status().window.packet_count, fed + 1);

    // The headroom returns: ten good frames step the tier back up, and the
    // tooltip carries no note again.
    for index in 0..10 {
        controller.observe_frame(FrameObservation::new(
            30_000 + index * 33,
            5,
            33,
            false,
        ));
    }
    assert_eq!(controller.tier(), EncodeTier::Full);
    assert_eq!(controller.tooltip(), "Disc Library - capturing");

    // The first save: the tray's save entry writes a compliant unique clip
    // file (without sequence numbers), and the clip round-trips through the container.
    controller.dispatch_tray_event(TrayEvent::Menu(MENU_SAVE_REPLAY));
    let saved = controller
        .last_save()
        .expect("the tray save succeeded")
        .clone();
    assert!(controller.last_error().is_none());
    let first_name = saved.path.file_name().unwrap().to_string_lossy();
    assert!(
        is_compliant_clip_filename(&first_name),
        "first clip name must be compliant without sequence numbers: {first_name}"
    );
    assert!(saved.clip.starts_at_keyframe);
    assert_eq!(saved.clip.video_packet_count, 40);
    assert_eq!(saved.clip.audio_packet_count, 10);
    assert!(saved
        .clip
        .packets
        .iter()
        .any(|p| p.kind == PacketKind::Config));
    let read_back = read_clip_file(&saved.path).expect("the clip reads back");
    assert_eq!(read_back, saved.clip.packets);

    // One more key frame while the feed still runs: the first save emptied
    // the ring, so this is all the second save has to work with.
    controller
        .ingest(packet(PacketKind::KeyFrame, 21_000, 64))
        .expect("the key frame admits");

    // The feed stops through the menu; a stopped feed refuses packets and
    // the ring keeps its newest material.
    controller.dispatch_tray_event(TrayEvent::Menu(MENU_START_STOP));
    assert_eq!(controller.feed_state(), FeedState::Stopped);
    assert!(matches!(
        controller.ingest(packet(PacketKind::KeyFrame, 22_000, 64)),
        Err(CaptureError::FeedStopped)
    ));
    assert_eq!(controller.status().window.packet_count, 1);

    // The second save receives a distinct compliant name and carries that key
    // frame without overwriting the first clip.
    controller.dispatch_tray_event(TrayEvent::Menu(MENU_SAVE_REPLAY));
    let second = controller
        .last_save()
        .expect("the second tray save succeeded")
        .clone();
    assert_ne!(second.path, saved.path);
    let second_name = second.path.file_name().unwrap().to_string_lossy();
    assert!(
        is_compliant_clip_filename(&second_name),
        "second clip name must be compliant without sequence numbers: {second_name}"
    );
    assert_eq!(second.clip.packet_count, 1);
    assert_eq!(second.clip.packets[0].kind, PacketKind::KeyFrame);
    assert_eq!(second.clip.packets[0].pts_ms, 21_000);
    assert!(second.clip.starts_at_keyframe);
    assert!(second.clip.front_trimmed);
    let second_back = read_clip_file(&second.path).expect("the second clip reads back");
    assert_eq!(second_back, second.clip.packets);
    assert_eq!(read_clip_file(&saved.path).unwrap(), saved.clip.packets);

    // The owner action queue carries the window and the quit.
    controller.dispatch_tray_event(TrayEvent::Menu(MENU_OPEN_WINDOW));
    controller.dispatch_tray_event(TrayEvent::Activate);
    assert_eq!(
        controller.drain_owner_actions(),
        vec![OwnerAction::OpenWindow, OwnerAction::OpenWindow]
    );
    controller.dispatch_tray_event(TrayEvent::Menu(MENU_QUIT));
    assert_eq!(controller.drain_owner_actions(), vec![OwnerAction::Quit]);

    // The status snapshot tells the truth about the session.
    let status = controller.status();
    assert_eq!(status.feed, FeedState::Stopped);
    assert_eq!(status.tier, EncodeTier::Full);
    assert_eq!(status.saves, 2);
    assert_eq!(status.tier_changes, 2);
}

/// The overload controller over a live stream: the step-down keeps the
/// buffer and the feed alive, and the recovery brings the tier back.
#[test]
fn a_step_down_mid_stream_keeps_the_buffer_and_the_feed_alive() {
    let directory = scratch_directory("overload-mid-stream");
    let mut controller = TrayReplayController::new(CaptureMode::Standard);
    controller.set_save_directory(directory.path().to_path_buf());
    controller.dispatch_tray_event(TrayEvent::Menu(MENU_START_STOP));

    // Ten seconds of key frames.
    for second in 0..10u64 {
        controller
            .ingest(packet(PacketKind::KeyFrame, second * 1_000, 48))
            .expect("the key frame admits");
    }
    assert_eq!(controller.status().window.packet_count, 10);

    // Three late frames step the tier down; the ring is untouched and the
    // feed keeps admitting.
    for index in 0..3 {
        let change = controller.observe_frame(FrameObservation::new(
            11_000 + index * 33,
            200,
            33,
            true,
        ));
        if index == 2 {
            let change = change.expect("the third late frame steps down");
            assert_eq!(change.from, EncodeTier::Full);
            assert_eq!(change.to, EncodeTier::Reduced);
        } else {
            assert!(change.is_none());
        }
    }
    assert_eq!(controller.tier(), EncodeTier::Reduced);
    assert_eq!(controller.status().window.packet_count, 10);
    controller
        .ingest(packet(PacketKind::KeyFrame, 10_000, 48))
        .expect("the feed keeps admitting");
    assert_eq!(controller.status().window.packet_count, 11);

    // Ten frames with headroom recover the tier.
    for index in 0..10 {
        controller.observe_frame(FrameObservation::new(
            12_000 + index * 33,
            10,
            33,
            false,
        ));
    }
    assert_eq!(controller.tier(), EncodeTier::Full);

    // The save carries every frame of the stream.
    controller.dispatch_tray_event(TrayEvent::Menu(MENU_SAVE_REPLAY));
    let saved = controller.last_save().expect("the save succeeded").clone();
    assert_eq!(saved.clip.video_packet_count, 11);
    assert_eq!(saved.clip.audio_packet_count, 0);
    let read_back = read_clip_file(&saved.path).expect("the clip reads back");
    assert_eq!(read_back, saved.clip.packets);
}

/// The owner action queue and the tray no-op parity: polling an idle tray
/// changes nothing, and the controller runs fully headless.
#[test]
fn the_owner_queue_and_the_tray_parity_hold_together() {
    let directory = scratch_directory("owner-queue");
    let mut controller = TrayReplayController::new(CaptureMode::Professional);
    controller.show_tray().expect("the tray shows");
    assert!(controller.tray_shown());
    controller.set_save_directory(directory.path().to_path_buf());

    // Polling an idle tray never blocks and never invents events.
    controller.poll_tray();
    assert_eq!(controller.feed_state(), FeedState::Stopped);
    assert_eq!(controller.pending_actions(), 0);

    // The window entry and the activation queue the owner action; the keep
    // entry moves the window; the quit queues the quit.
    controller.dispatch_tray_event(TrayEvent::Menu(MENU_OPEN_WINDOW));
    controller.dispatch_tray_event(TrayEvent::Activate);
    assert_eq!(
        controller.drain_owner_actions(),
        vec![OwnerAction::OpenWindow, OwnerAction::OpenWindow]
    );
    controller.dispatch_tray_event(TrayEvent::Menu(MENU_KEEP_MEDIUM));
    assert_eq!(controller.status().retention_ms, 600_000);
    controller.dispatch_tray_event(TrayEvent::Menu(MENU_QUIT));
    assert_eq!(controller.drain_owner_actions(), vec![OwnerAction::Quit]);

    // The headless session works end to end without a single tray event:
    // the lifecycle, the feed and the save are all direct calls.
    controller.start_feed();
    controller
        .ingest(packet(PacketKind::Config, 0, 16))
        .expect("the configuration admits");
    controller
        .ingest(packet(PacketKind::KeyFrame, 0, 64))
        .expect("the key frame admits");
    controller
        .ingest(packet(PacketKind::Audio, 100, 96))
        .expect("the audio admits");
    let saved = controller.save_replay().expect("the headless save");
    assert_eq!(saved.clip.packet_count, 3);
    let read_back = read_clip_file(&saved.path).expect("the clip reads back");
    assert_eq!(read_back, saved.clip.packets);
    assert_eq!(controller.status().saves, 1);
}
