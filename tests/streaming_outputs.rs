//! The live streaming outputs: the destinations a program is published to,
//! the rate it carries, the recovery of a dropped connection, the recording
//! that runs beside them, the camera the program hands pictures to, the keys
//! that drive them and the numbers the program reports.

use disc_library::streaming_outputs;

use std::sync::{Arc, Mutex};

use streaming_outputs::{
    normalize_chord, BitrateLadder, CameraConfig, CameraState, CongestionLevels, CongestionPolicy,
    ConnectionState, CoupledOutputs, CouplingAction, DynamicBitrateController, FanOutManager,
    FileNameTemplate, FocusPolicy, Frame, FrameSink, HotkeyAction, HotkeyBinding, HotkeyEngine,
    NetworkSample, PixelFormat, ReconnectController, ReconnectPolicy, RecordingSplitter,
    RecordingState, SecretRedactor, SplitTrigger, StreamProtocol, StreamTarget, TargetSettings,
    TelemetryAccumulator, TelemetryConfig, TemplateContext, VirtualCamera,
};

/// A sink that keeps every picture it is given, so the test can look at
/// them afterwards.
#[derive(Clone, Default)]
struct Recorder {
    frames: Arc<Mutex<Vec<Frame>>>,
    refuse: bool,
}

impl Recorder {
    fn new() -> Self {
        Self::default()
    }

    fn refusing() -> Self {
        Self {
            frames: Arc::new(Mutex::new(Vec::new())),
            refuse: true,
        }
    }

    fn received(&self) -> Vec<Frame> {
        self.frames.lock().unwrap().clone()
    }
}

impl FrameSink for Recorder {
    fn submit(&mut self, frame: &Frame) -> Result<(), String> {
        if self.refuse {
            return Err("the destination refused the picture".to_string());
        }
        self.frames.lock().unwrap().push(frame.clone());
        Ok(())
    }
}

/// A destination with the given name and rate.
fn target(id: &str, bitrate_kbps: u32) -> StreamTarget {
    StreamTarget::new(
        id,
        StreamProtocol::Rtmps,
        "example.invalid",
        1935,
        "live",
        &format!("{id}-stream-key"),
        TargetSettings::new(bitrate_kbps, 1920, 1080, 2, 2).unwrap(),
    )
    .unwrap()
}

/// A manager whose recovery policy never spreads the wait.
fn build_manager(max_attempts: Option<u32>) -> FanOutManager {
    let policy = ReconnectPolicy::new(max_attempts, 1000, 2.0, None, 0.0).unwrap();
    FanOutManager::new(ReconnectController::new(policy, 42))
}

/// A picture of the given size.
fn frame(sequence: u64, width: u32, height: u32, format: PixelFormat) -> Frame {
    let bytes = PixelFormat::frame_size(format, width, height).unwrap();
    Frame::new(sequence, width, height, format, vec![7u8; bytes])
}

#[test]
fn the_fan_out_reaches_every_destination_at_once() {
    let mut manager = build_manager(Some(10));

    // Six destinations run at the same time, each with its own picture and
    // sound settings.
    let rates = [6000u32, 4500, 3000, 2500, 1800, 1200];
    let recorders: Vec<Recorder> = rates.iter().map(|_| Recorder::new()).collect();
    for (index, rate) in rates.iter().enumerate() {
        let id = format!("destination-{index}");
        manager
            .add_target(target(&id, *rate), Box::new(recorders[index].clone()))
            .unwrap();
    }

    assert_eq!(
        manager.targets().len(),
        6,
        "the manager holds every destination"
    );
    assert_eq!(manager.live_count(), 0, "no destination is live yet");

    let ids: Vec<String> = manager
        .targets()
        .iter()
        .map(|slot| slot.target.id.clone())
        .collect();
    for id in &ids {
        manager.start(id).unwrap();
        manager.connected(id).unwrap();
    }
    assert_eq!(manager.live_count(), 6, "every destination is live");

    // The settings stay independent: each destination carries its own rate.
    let carried: Vec<u32> = manager
        .targets()
        .iter()
        .map(|slot| slot.target.settings.bitrate_kbps)
        .collect();
    assert_eq!(carried, rates.to_vec());

    // One picture reaches every live destination, and the bytes are shared
    // rather than copied.
    let picture = frame(1, 1920, 1080, PixelFormat::Nv12);
    let report = manager.publish(&picture);
    assert_eq!(
        report.delivered, 6,
        "every live destination took the picture"
    );
    assert!(report.refused.is_empty());

    for recorder in &recorders {
        let received = recorder.received();
        assert_eq!(received.len(), 1, "the destination took the picture once");
        assert_eq!(received[0].sequence, 1);
        assert!(
            Arc::ptr_eq(&received[0].pixels, &picture.pixels),
            "the destination holds the same bytes, not a copy of them"
        );
    }

    // The bytes that were carried are counted per destination.
    let bytes = picture.as_slice().len() as u64;
    for slot in manager.targets() {
        assert_eq!(slot.frames_sent, 1);
        assert_eq!(slot.bytes_sent, bytes);
    }
}

#[test]
fn a_destination_that_refuses_a_picture_is_told_why() {
    let mut manager = build_manager(Some(10));
    manager
        .add_target(target("first", 4000), Box::new(Recorder::new()))
        .unwrap();
    manager
        .add_target(target("second", 4000), Box::new(Recorder::refusing()))
        .unwrap();
    let ids: Vec<String> = manager
        .targets()
        .iter()
        .map(|slot| slot.target.id.clone())
        .collect();
    for id in &ids {
        manager.start(id).unwrap();
        manager.connected(id).unwrap();
    }

    let report = manager.publish(&frame(9, 640, 480, PixelFormat::I420));
    assert_eq!(report.delivered, 1);
    assert_eq!(report.refused.len(), 1);
    assert_eq!(report.refused[0].0, "second");
    assert!(report.refused[0].1.contains("refused"));
}

#[test]
fn a_destination_walks_the_connection_lifecycle() {
    let mut manager = build_manager(Some(10));
    manager
        .add_target(target("first", 4000), Box::new(Recorder::new()))
        .unwrap();

    assert_eq!(
        manager.target("first").unwrap().state,
        ConnectionState::Disconnected
    );

    manager.start("first").unwrap();
    assert_eq!(
        manager.target("first").unwrap().state,
        ConnectionState::Connecting
    );

    manager.connected("first").unwrap();
    assert_eq!(
        manager.target("first").unwrap().state,
        ConnectionState::Live
    );

    manager.connection_lost("first", 0).unwrap();
    assert_eq!(
        manager.target("first").unwrap().state,
        ConnectionState::Reconnecting
    );

    manager.stop("first").unwrap();
    assert_eq!(
        manager.target("first").unwrap().state,
        ConnectionState::Stopping
    );

    let events = manager.tick(10);
    assert_eq!(
        manager.target("first").unwrap().state,
        ConnectionState::Disconnected
    );
    assert_eq!(events.len(), 1);
    assert_eq!(
        events[0],
        streaming_outputs::FanOutEvent::Stopped {
            target: "first".to_string()
        }
    );

    // A move the lifecycle does not allow is refused, and the destination
    // stays where it was.
    assert!(manager.connected("first").is_err());
    assert!(manager.stop("first").is_err());
    assert_eq!(
        manager.target("first").unwrap().state,
        ConnectionState::Disconnected
    );

    // The lifecycle itself allows only the moves it names.
    assert!(ConnectionState::Disconnected.may_move_to(ConnectionState::Connecting));
    assert!(!ConnectionState::Disconnected.may_move_to(ConnectionState::Live));
    assert!(ConnectionState::Live.may_move_to(ConnectionState::Reconnecting));
    assert!(!ConnectionState::Live.may_move_to(ConnectionState::Connecting));
    assert!(ConnectionState::Failed.may_move_to(ConnectionState::Connecting));

    // A name is used once, and a destination that is not held is refused.
    assert!(manager
        .add_target(target("first", 4000), Box::new(Recorder::new()))
        .is_err());
    assert!(manager.start("missing").is_err());
    assert!(manager.target("missing").is_none());
}

#[test]
fn the_rate_steps_down_under_congestion_and_back_up_when_the_network_clears() {
    let ladder = BitrateLadder::new(vec![2000, 4000, 8000, 16000]).unwrap();
    let policy = CongestionPolicy::new(
        CongestionLevels::new(200, 5.0, 80.0),
        CongestionLevels::new(80, 1.0, 40.0),
        1,
        2,
    )
    .unwrap();
    let mut controller = DynamicBitrateController::new(ladder, policy, 3).unwrap();
    assert_eq!(controller.current_kbps(), 16000);

    let congested = NetworkSample {
        rtt_ms: 300,
        packet_loss_percent: 8.0,
        send_buffer_percent: 90.0,
        available_bitrate_kbps: 2000,
    };
    let clear = NetworkSample {
        rtt_ms: 40,
        packet_loss_percent: 0.0,
        send_buffer_percent: 10.0,
        available_bitrate_kbps: 12000,
    };

    // The rate walks down the ladder while the network is congested.
    assert_eq!(
        controller.on_sample(&congested),
        streaming_outputs::RateDecision::SteppedDown {
            from_kbps: 16000,
            to_kbps: 8000
        }
    );
    assert_eq!(
        controller.on_sample(&congested),
        streaming_outputs::RateDecision::SteppedDown {
            from_kbps: 8000,
            to_kbps: 4000
        }
    );
    assert_eq!(
        controller.on_sample(&congested),
        streaming_outputs::RateDecision::SteppedDown {
            from_kbps: 4000,
            to_kbps: 2000
        }
    );
    // The lowest rung of the ladder is the floor the caller gave.
    assert_eq!(
        controller.on_sample(&congested),
        streaming_outputs::RateDecision::Unchanged
    );
    assert_eq!(controller.current_kbps(), 2000);

    // The rate only walks back up once the network has been clear long
    // enough.
    assert_eq!(
        controller.on_sample(&clear),
        streaming_outputs::RateDecision::Unchanged
    );
    assert_eq!(
        controller.on_sample(&clear),
        streaming_outputs::RateDecision::SteppedUp {
            from_kbps: 2000,
            to_kbps: 4000
        }
    );
    assert_eq!(controller.current_kbps(), 4000);

    // The rate the controller holds is the rate the destination carries.
    let mut settings = TargetSettings::new(9000, 1280, 720, 2, 1).unwrap();
    controller.apply(&mut settings);
    assert_eq!(settings.bitrate_kbps, 4000);
}

#[test]
fn a_dropped_connection_waits_longer_after_every_try() {
    let policy = ReconnectPolicy::new(Some(3), 1000, 2.0, None, 0.0).unwrap();

    // The wait grows by the factor the policy names.
    assert_eq!(policy.delay_for(0, 0.0), 1000);
    assert_eq!(policy.delay_for(1, 0.0), 2000);
    assert_eq!(policy.delay_for(2, 0.0), 4000);

    // The spread never takes the wait below the share the policy allows.
    let spread = ReconnectPolicy::new(Some(3), 1000, 2.0, None, 0.25).unwrap();
    assert_eq!(spread.delay_for(0, 0.0), 1000);
    assert_eq!(spread.delay_for(0, 1.0), 750);

    // A policy that names a longest wait keeps to it.
    let capped = ReconnectPolicy::new(Some(3), 1000, 2.0, Some(2500), 0.0).unwrap();
    assert_eq!(capped.delay_for(0, 0.0), 1000);
    assert_eq!(capped.delay_for(1, 0.0), 2000);
    assert_eq!(capped.delay_for(2, 0.0), 2500);

    let mut manager = build_manager(Some(3));
    manager
        .add_target(target("first", 4000), Box::new(Recorder::new()))
        .unwrap();
    manager.start("first").unwrap();
    manager.connected("first").unwrap();
    manager.connection_lost("first", 0).unwrap();

    // The first try happens after the first wait.
    assert!(manager.tick(999).is_empty());
    let events = manager.tick(1000);
    assert_eq!(events.len(), 1);
    assert_eq!(
        events[0],
        streaming_outputs::FanOutEvent::ConnectAttempt {
            target: "first".to_string(),
            attempt: 1
        }
    );

    // The try fails and the destination waits longer before the next one.
    manager
        .connection_failed("first", "the host refused the connection")
        .unwrap();
    assert_eq!(
        manager.target("first").unwrap().state,
        ConnectionState::Reconnecting
    );
    assert!(manager.tick(2999).is_empty());
    let events = manager.tick(3000);
    assert_eq!(
        events[0],
        streaming_outputs::FanOutEvent::ConnectAttempt {
            target: "first".to_string(),
            attempt: 2
        }
    );

    manager
        .connection_failed("first", "the host refused the connection")
        .unwrap();
    let events = manager.tick(7000);
    assert_eq!(
        events[0],
        streaming_outputs::FanOutEvent::ConnectAttempt {
            target: "first".to_string(),
            attempt: 3
        }
    );

    // The destination used up its tries and is given up on.
    manager
        .connection_failed("first", "the host refused the connection")
        .unwrap();
    assert_eq!(
        manager.target("first").unwrap().state,
        ConnectionState::Failed
    );
    assert!(
        manager.tick(20_000).is_empty(),
        "a failed destination is not tried again"
    );

    // The reason the destination gave carries no key.
    let reason = manager.target("first").unwrap().last_error.clone().unwrap();
    assert!(!reason.contains("first-stream-key"));
}

#[test]
fn a_destination_whose_first_try_fails_is_tried_again() {
    let mut manager = build_manager(Some(3));
    manager
        .add_target(target("first", 4000), Box::new(Recorder::new()))
        .unwrap();

    // The first try is made and refused.
    manager.start("first").unwrap();
    manager
        .connection_failed("first", "the host refused the connection")
        .unwrap();
    assert_eq!(
        manager.target("first").unwrap().state,
        ConnectionState::Reconnecting
    );

    // The destination waits for the first wait and is tried again.
    assert!(manager.tick(0).is_empty(), "the wait has not passed yet");
    assert_eq!(
        manager.target("first").unwrap().state,
        ConnectionState::Reconnecting
    );
    let events = manager.tick(1000);
    assert_eq!(
        events[0],
        streaming_outputs::FanOutEvent::ConnectAttempt {
            target: "first".to_string(),
            attempt: 1
        }
    );
    assert_eq!(
        manager.target("first").unwrap().state,
        ConnectionState::Connecting
    );
}

#[test]
fn a_destination_that_is_never_given_up_on_keeps_being_tried() {
    let mut manager = build_manager(None);
    manager
        .add_target(target("first", 4000), Box::new(Recorder::new()))
        .unwrap();
    manager.start("first").unwrap();
    manager.connected("first").unwrap();
    manager.connection_lost("first", 0).unwrap();

    let mut now = 0u64;
    for attempt in 1..=6u32 {
        now += 1000 * (1 << (attempt - 1));
        let events = manager.tick(now);
        assert_eq!(
            events[0],
            streaming_outputs::FanOutEvent::ConnectAttempt {
                target: "first".to_string(),
                attempt
            }
        );
        manager
            .connection_failed("first", "the host refused the connection")
            .unwrap();
        assert_eq!(
            manager.target("first").unwrap().state,
            ConnectionState::Reconnecting
        );
    }
}

#[test]
fn a_recording_is_split_by_size_and_by_time() {
    let template = FileNameTemplate::parse("{date}_{time}_{scene}_{title}.{ext}").unwrap();
    let context = TemplateContext {
        date: "2026-12-19".to_string(),
        time: "20-45-00".to_string(),
        scene: "Main".to_string(),
        profile: "Home".to_string(),
        title: "Concert".to_string(),
        extension: "mp4".to_string(),
    };

    let mut splitter = RecordingSplitter::new(
        template.clone(),
        vec![
            SplitTrigger::Size { bytes: 1000 },
            SplitTrigger::Duration { seconds: 10 },
        ],
    )
    .unwrap();

    let first = splitter.start(&context, 0).unwrap();
    assert_eq!(first.name, "2026-12-19_20-45-00_Main_Concert.mp4");

    // The file grows until it reaches the size the caller asked for.
    assert!(splitter.record(600, 100, &context).unwrap().is_none());
    let split = splitter.record(600, 200, &context).unwrap().unwrap();
    assert_eq!(split.trigger, SplitTrigger::Size { bytes: 1000 });
    assert_eq!(split.completed.bytes, 1200);
    assert_eq!(split.completed.name, "2026-12-19_20-45-00_Main_Concert.mp4");
    assert_eq!(split.started.bytes, 0);
    assert_eq!(split.started.started_at_ms, 200);

    // The next file is split when it has run for the length the caller asked
    // for.
    assert!(splitter.record(10, 10_199, &context).unwrap().is_none());
    let split = splitter.record(10, 10_200, &context).unwrap().unwrap();
    assert_eq!(split.trigger, SplitTrigger::Duration { seconds: 10 });
    assert_eq!(split.completed.bytes, 20);
    assert_eq!(split.started.started_at_ms, 10_200);

    // The operator can split the file at any moment.
    let split = splitter.split(&context, 12_000).unwrap();
    assert_eq!(split.trigger, SplitTrigger::Manual);
    assert_eq!(split.completed.started_at_ms, 10_200);
    assert_eq!(split.started.started_at_ms, 12_000);
}

#[test]
fn the_name_of_a_file_carries_the_day_the_time_and_the_scene() {
    let template =
        FileNameTemplate::parse("{date}_{time}_{scene}_{profile}_{title}.{ext}").unwrap();
    let context = TemplateContext {
        date: "2026-12-19".to_string(),
        time: "20-45-00".to_string(),
        scene: "Main stage".to_string(),
        profile: "Home".to_string(),
        title: "Concert".to_string(),
        extension: "mp4".to_string(),
    };

    let name = template.render(&context).unwrap();
    assert_eq!(name, "2026-12-19_20-45-00_Main-stage_Home_Concert.mp4");

    // The name holds no path and no name of the person or of the machine.
    assert!(!name.contains('/'));
    assert!(!name.contains('\\'));
    assert!(!name.contains('~'));

    // A token the template does not know is refused, so no token can ever
    // carry the person or the machine into a name.
    assert!(FileNameTemplate::parse("{user}_{time}").is_err());
    assert!(FileNameTemplate::parse("{host}").is_err());
    assert!(FileNameTemplate::parse("{title").is_err());

    // A template that carries a path is refused.
    assert!(FileNameTemplate::parse("../{title}").is_err());
    assert!(FileNameTemplate::parse("{title}").is_ok());

    let mut audio = context.clone();
    audio.extension = "WAV".to_string();
    assert!(template.render(&audio).unwrap().ends_with(".wav"));
    // Every container the product writes is a name it can give a recording.
    for extension in ["mp4", "mkv", "mov", "flv", "ts", "wav", "flac", "m4a"] {
        let mut written = context.clone();
        written.extension = extension.to_string();
        assert!(
            template
                .render(&written)
                .unwrap()
                .ends_with(&format!(".{extension}")),
            "the product writes {extension} recordings"
        );
    }
    // A container the product never writes is refused, so the name can never
    // promise a file the program will not produce.
    let mut unsupported = context.clone();
    unsupported.extension = "avi".to_string();
    assert!(template.render(&unsupported).is_err());
    let mut missing_extension = context.clone();
    missing_extension.extension.clear();
    assert!(template.render(&missing_extension).is_err());
    let mut splitter =
        RecordingSplitter::new(template.clone(), vec![SplitTrigger::Manual]).unwrap();
    let original = splitter.start(&context, 0).unwrap();
    assert!(splitter.split(&unsupported, 1).is_err());
    assert_eq!(splitter.current(), Some(&original));

    // A value that carries a path is refused, so a title cannot smuggle the
    // name of a person or of a machine into the file name.
    let mut leaked = context.clone();
    leaked.title = "/home/someone/film".to_string();
    assert!(template.render(&leaked).is_err());
    leaked.title = "$HOME".to_string();
    assert!(template.render(&leaked).is_err());

    // A value that is empty falls back to a neutral name.
    let mut empty = context.clone();
    empty.title = String::new();
    empty.extension = "mp4".to_string();
    let name = template.render(&empty).unwrap();
    assert!(name.ends_with("_untitled.mp4"), "the name was {name}");
}

#[test]
fn the_stream_key_never_reaches_a_log() {
    let mut redactor = SecretRedactor::new();
    redactor.register("abc123-secret");
    assert_eq!(
        redactor.redact("the key is abc123-secret and stays out"),
        "the key is [redacted] and stays out"
    );

    // An empty key is ignored, because replacing it would take the whole
    // text with it.
    redactor.register("");
    assert_eq!(redactor.len(), 1);

    let mut manager = build_manager(Some(3));
    manager
        .add_target(target("first", 4000), Box::new(Recorder::new()))
        .unwrap();

    let described = manager.describe("first");
    assert!(!described.contains("first-stream-key"), "{described}");
    assert!(described.contains("RTMPS"));
    assert!(described.contains("4000 kbps"));

    // A refusal that carries the key is redacted before it is kept.
    let mut refusing = build_manager(Some(3));
    refusing
        .add_target(target("second", 4000), Box::new(Recorder::refusing()))
        .unwrap();
    refusing.start("second").unwrap();
    refusing.connected("second").unwrap();
    let report = refusing.publish(&frame(3, 64, 64, PixelFormat::I420));
    assert_eq!(report.refused.len(), 1);
    assert!(!report.refused[0].1.contains("second-stream-key"));

    // The endpoint of a destination never carries the key either.
    let destination = target("third", 4000);
    assert!(!destination.endpoint().contains("third-stream-key"));
    assert!(!destination.describe().contains("third-stream-key"));
}

#[test]
fn the_camera_takes_the_picture_without_copying_it() {
    let config =
        CameraConfig::new(64, 48, 30, 2, PixelFormat::Nv12, vec![PixelFormat::Nv12]).unwrap();
    let mut camera = VirtualCamera::new(config).unwrap();
    assert_eq!(camera.state(), CameraState::Stopped);

    // The camera takes the layout the program would rather use when the
    // program can offer it, and refuses to take one it cannot.
    assert_eq!(
        camera.negotiate(&[PixelFormat::Nv12]),
        Some(PixelFormat::Nv12)
    );
    assert_eq!(camera.negotiate(&[PixelFormat::Rgba]), None);

    camera.start().unwrap();
    assert_eq!(camera.state(), CameraState::Running);

    let picture = frame(1, 64, 48, PixelFormat::Nv12);
    let outcome = camera.publish(&picture, 0).unwrap();
    assert!(outcome.accepted);
    assert!(!outcome.overwrote);
    assert_eq!(outcome.dropped_frames, 0);

    // The consumer takes the bytes the program published.
    let taken = camera.take_latest().unwrap();
    assert!(
        Arc::ptr_eq(&taken, &picture.pixels),
        "the camera handed over the same bytes, not a copy of them"
    );
    assert_eq!(taken.as_slice().len(), 64 * 48 * 3 / 2);

    // A picture that arrives before the frame interval has passed is
    // dropped, and the drop is counted.
    let outcome = camera.publish(&picture, 10).unwrap();
    assert!(!outcome.accepted);
    assert_eq!(outcome.dropped_frames, 1);
    assert_eq!(camera.dropped_frames(), 1);

    // A picture that does not carry the bytes the layout needs is refused.
    let short = Frame::new(2, 64, 48, PixelFormat::Nv12, vec![0u8; 16]);
    assert!(camera.publish(&short, 100).is_err());

    // The ring holds a fixed number of pictures, and the older ones are
    // dropped to make room.
    let mut camera = VirtualCamera::new(
        CameraConfig::new(64, 48, 30, 2, PixelFormat::I420, vec![PixelFormat::I420]).unwrap(),
    )
    .unwrap();
    camera.start().unwrap();
    let first = frame(1, 64, 48, PixelFormat::I420);
    camera.publish(&first, 0).unwrap();
    camera
        .publish(&frame(2, 64, 48, PixelFormat::I420), 100)
        .unwrap();
    let outcome = camera
        .publish(&frame(3, 64, 48, PixelFormat::I420), 200)
        .unwrap();
    assert!(outcome.accepted);
    assert!(outcome.overwrote);
    assert_eq!(outcome.dropped_frames, 1);
    assert_eq!(camera.queued_frames(), 2);
    assert_eq!(camera.published_frames(), 3);
}

#[test]
fn a_key_acts_only_while_the_window_is_focused() {
    let mut engine = HotkeyEngine::new();

    let conflicts = engine.bind(
        HotkeyBinding::new(
            "Ctrl+Shift+T",
            HotkeyAction::ToggleStream,
            FocusPolicy::OnlyWhenFocused,
        )
        .unwrap(),
    );
    assert!(conflicts.is_empty());
    engine.bind(
        HotkeyBinding::new(
            "Ctrl+Shift+M",
            HotkeyAction::PushToTalk,
            FocusPolicy::AlwaysActive,
        )
        .unwrap(),
    );
    engine.bind(
        HotkeyBinding::new(
            "Ctrl+Shift+N",
            HotkeyAction::PushToMute,
            FocusPolicy::AlwaysActive,
        )
        .unwrap(),
    );

    // While another window has the focus, the key does nothing.
    engine.set_focused(false);
    assert!(engine.press("ctrl+shift+t").is_none());

    // While the window has the focus, the key does its work.
    engine.set_focused(true);
    let dispatch = engine.press("ctrl+shift+t").unwrap();
    assert_eq!(dispatch.action, HotkeyAction::ToggleStream);
    assert_eq!(dispatch.phase, streaming_outputs::DispatchPhase::Pressed);
    assert!(dispatch.focused);

    // A key that is only bound for the unfocused window acts the other way
    // round.
    engine.bind(
        HotkeyBinding::new(
            "ctrl+shift+r",
            HotkeyAction::ToggleReplay,
            FocusPolicy::OnlyWhenUnfocused,
        )
        .unwrap(),
    );
    engine.set_focused(true);
    assert!(engine.press("ctrl+shift+r").is_none());
    engine.set_focused(false);
    assert_eq!(
        engine.press("ctrl+shift+r").unwrap().action,
        HotkeyAction::ToggleReplay
    );

    // A held key stays held until it is let go, even when the focus moves
    // away, so a held key can never be left engaged.
    engine.set_focused(true);
    let dispatch = engine.press("ctrl+shift+m").unwrap();
    assert_eq!(dispatch.action, HotkeyAction::PushToTalk);
    assert!(engine.is_held(HotkeyAction::PushToTalk));
    assert!(engine.audio_state().talking);
    assert!(engine.audio_state().can_talk());

    engine.set_focused(false);
    let dispatch = engine.release("ctrl+shift+m").unwrap();
    assert_eq!(dispatch.phase, streaming_outputs::DispatchPhase::Released);
    assert!(!engine.is_held(HotkeyAction::PushToTalk));
    assert!(!engine.audio_state().talking);

    // The mute wins over the talk while both are held.
    engine.press("ctrl+shift+m").unwrap();
    engine.press("ctrl+shift+n").unwrap();
    let audio = engine.audio_state();
    assert!(audio.talking);
    assert!(audio.muted);
    assert!(!audio.can_talk());
}

#[test]
fn two_keys_that_clash_are_found_and_do_not_act() {
    let mut engine = HotkeyEngine::new();

    // The same chord under two policies that cannot act at the same moment
    // is not a clash: the one that fits the focus is the one that acts.
    engine.bind(
        HotkeyBinding::new(
            "ctrl+shift+p",
            HotkeyAction::ToggleReplay,
            FocusPolicy::OnlyWhenFocused,
        )
        .unwrap(),
    );
    let conflicts = engine.bind(
        HotkeyBinding::new(
            "ctrl+shift+p",
            HotkeyAction::ToggleStream,
            FocusPolicy::OnlyWhenUnfocused,
        )
        .unwrap(),
    );
    assert!(conflicts.is_empty(), "the two policies cannot act together");
    assert!(engine.conflicts().is_empty());

    engine.set_focused(true);
    assert_eq!(
        engine.press("ctrl+shift+p").unwrap().action,
        HotkeyAction::ToggleReplay
    );
    engine.set_focused(false);
    assert_eq!(
        engine.press("ctrl+shift+p").unwrap().action,
        HotkeyAction::ToggleStream
    );

    // The same chord under two policies that can act at the same moment is a
    // clash, and the clash is reported.
    engine.bind(
        HotkeyBinding::new(
            "ctrl+shift+s",
            HotkeyAction::ToggleScene,
            FocusPolicy::AlwaysActive,
        )
        .unwrap(),
    );
    let conflicts = engine.bind(
        HotkeyBinding::new(
            "ctrl+shift+s",
            HotkeyAction::ToggleSource,
            FocusPolicy::AlwaysActive,
        )
        .unwrap(),
    );
    assert_eq!(conflicts.len(), 1);
    assert_eq!(conflicts[0].chord, "ctrl+shift+s");
    assert_eq!(conflicts[0].first, HotkeyAction::ToggleScene);
    assert_eq!(conflicts[0].second, HotkeyAction::ToggleSource);
    assert_eq!(engine.conflicts().len(), 1);

    // An ambiguous chord does not act at all.
    engine.set_focused(true);
    assert!(engine.press("ctrl+shift+s").is_none());
    engine.set_focused(false);
    assert!(engine.press("ctrl+shift+s").is_none());

    // The chord is written the same way however it is typed.
    assert_eq!(normalize_chord("Shift+CTRL+T").unwrap(), "ctrl+shift+t");
    assert_eq!(normalize_chord("cmd+k").unwrap(), "cmd+k");
    assert!(normalize_chord("ctrl").is_err());
    assert!(normalize_chord("ctrl+a+b").is_err());
}

#[test]
fn the_frame_time_is_reported_at_the_ninety_fifth_and_ninety_ninth_percentile() {
    let config = TelemetryConfig::new(100, 1000, 1_000_000).unwrap();
    let mut telemetry = TelemetryAccumulator::new(config).unwrap();

    for time in 1..=100u64 {
        telemetry.record_frame(time, time * 2, time);
    }

    let snapshot = telemetry.snapshot();
    assert_eq!(snapshot.samples, 100);
    assert_eq!(snapshot.frame_time_p95_ms, 95);
    assert_eq!(snapshot.frame_time_p99_ms, 99);
    assert_eq!(snapshot.frame_time_ms, 50);
    assert_eq!(snapshot.render_lag_ms, 50);
    assert_eq!(snapshot.encode_lag_ms, 101);
    assert_eq!(snapshot.network_dropped_frames, 0);

    // The rate is read over the window the caller set.
    for step in 0..10u64 {
        telemetry.record_encoded_bytes(1000, step * 100);
    }
    assert_eq!(telemetry.snapshot().rolling_bitrate_kbps, 88);

    // The frames the network dropped are counted.
    telemetry.record_dropped_frames(4);
    assert_eq!(telemetry.snapshot().network_dropped_frames, 4);

    // The window keeps the number of frames the caller set.
    telemetry.record_frame(5, 5, 5);
    assert_eq!(telemetry.snapshot().samples, 100);

    // The free space is reported, and the alert is raised when it falls to
    // the reserve.
    telemetry.set_disk_headroom(500_000);
    let snapshot = telemetry.snapshot();
    assert_eq!(snapshot.disk_headroom_bytes, 500_000);
    assert!(snapshot.disk_headroom_alert);
    telemetry.set_disk_headroom(2_000_000);
    assert!(!telemetry.snapshot().disk_headroom_alert);
}

#[test]
fn the_recording_rolls_to_a_new_file_before_the_disk_is_full() {
    let mut coupled = CoupledOutputs::new(1_000_000);
    coupled.set_live_streams(3);
    assert_eq!(coupled.live_streams(), 3);

    // Without a recording the disk says nothing.
    coupled.set_disk_headroom(100);
    assert_eq!(coupled.action(), CouplingAction::Continue);

    // A recording that can be moved to a new file is moved to one.
    coupled.set_recording(Some(RecordingState {
        name: "2026-12-19_20-45-00_Main.mp4".to_string(),
        bytes: 4096,
        can_roll: true,
    }));
    assert_eq!(coupled.action(), CouplingAction::RollSegment);

    // A recording that cannot be moved to a new file stops instead.
    coupled.set_recording(Some(RecordingState {
        name: "2026-12-19_20-45-00_Main.mp4".to_string(),
        bytes: 4096,
        can_roll: false,
    }));
    assert_eq!(coupled.action(), CouplingAction::StopRecording);

    // The streams are not stopped because of the disk: what the disk decides
    // is what the recording does.
    assert_eq!(coupled.live_streams(), 3);

    // A recording that fits stops the coupling from saying anything.
    coupled.set_disk_headroom(4_000_000);
    assert_eq!(coupled.action(), CouplingAction::Continue);
}

#[test]
fn every_name_the_surface_carries_is_stable() {
    // The transports are stored under their own names and shown under their
    // own labels.
    assert_eq!(StreamProtocol::ALL.len(), 5);
    let transports = [
        (StreamProtocol::Rtmp, "rtmp", "RTMP", 1935),
        (StreamProtocol::Rtmps, "rtmps", "RTMPS", 1935),
        (StreamProtocol::Srt, "srt", "SRT", 9000),
        (StreamProtocol::Whip, "whip", "WHIP", 443),
        (StreamProtocol::Rist, "rist", "RIST", 1968),
    ];
    for (protocol, id, label, port) in transports {
        assert_eq!(protocol.id(), id);
        assert_eq!(protocol.label(), label);
        assert_eq!(protocol.default_port(), port);
        assert_eq!(StreamProtocol::parse(id), Some(protocol));
        assert_eq!(StreamProtocol::parse(&id.to_uppercase()), Some(protocol));
    }
    assert_eq!(StreamProtocol::parse("unknown"), None);
    assert!(StreamProtocol::Rtmp.carries_stream_key());
    assert!(StreamProtocol::Rtmps.carries_stream_key());
    assert!(!StreamProtocol::Srt.carries_stream_key());
    assert!(!StreamProtocol::Whip.carries_stream_key());
    assert!(StreamProtocol::Rtmps.is_protected());
    assert!(StreamProtocol::Whip.is_protected());
    assert!(!StreamProtocol::Rtmp.is_protected());
    assert!(!StreamProtocol::Srt.is_protected());

    // The states of a connection are stored under their own names.
    assert_eq!(ConnectionState::ALL.len(), 6);
    for state in ConnectionState::ALL {
        assert!(!state.id().is_empty());
        assert!(!state.label().is_empty());
        assert!(!state.id().contains(' '));
    }
    assert_eq!(ConnectionState::Live.id(), "live");
    assert_eq!(ConnectionState::Live.label(), "Live");

    // The layouts of a picture are stored under their own names.
    assert_eq!(PixelFormat::ALL.len(), 3);
    for format in PixelFormat::ALL {
        assert_eq!(PixelFormat::parse(format.id()), Some(format));
    }
    assert_eq!(PixelFormat::Rgba.id(), "rgba");
    assert_eq!(PixelFormat::Rgba.label(), "RGBA");
    assert!(PixelFormat::I420.is_planar());
    assert!(!PixelFormat::Nv12.is_planar());
    assert!(!PixelFormat::Rgba.is_planar());
    assert_eq!(PixelFormat::parse("unknown"), None);

    // The triggers of a split are stored under their own names.
    assert_eq!(SplitTrigger::Duration { seconds: 5 }.id(), "duration");
    assert_eq!(SplitTrigger::Size { bytes: 5 }.id(), "size");
    assert_eq!(SplitTrigger::Manual.id(), "manual");
    assert_eq!(SplitTrigger::Duration { seconds: 5 }.label(), "By duration");
    assert_eq!(SplitTrigger::Size { bytes: 5 }.label(), "By size");
    assert_eq!(SplitTrigger::Manual.label(), "Manual");

    // The policies of a key are stored under their own names.
    assert_eq!(FocusPolicy::ALL.len(), 3);
    for policy in FocusPolicy::ALL {
        assert!(!policy.id().is_empty());
        assert!(!policy.label().is_empty());
    }
    assert_eq!(FocusPolicy::AlwaysActive.id(), "always");
    assert_eq!(FocusPolicy::OnlyWhenFocused.label(), "While focused");

    // The actions of a key are stored under their own names.
    assert_eq!(HotkeyAction::ALL.len(), 7);
    for action in HotkeyAction::ALL {
        assert!(!action.id().is_empty());
        assert!(!action.label().is_empty());
        assert!(!action.id().contains(' '));
    }
    assert_eq!(HotkeyAction::ToggleRecord.id(), "toggle-record");
    assert_eq!(HotkeyAction::PushToTalk.label(), "Push to talk");
    assert!(HotkeyAction::PushToTalk.is_hold());
    assert!(HotkeyAction::PushToMute.is_hold());
    assert!(!HotkeyAction::ToggleRecord.is_hold());

    // No name carries a number that reads as a version.
    for name in StreamProtocol::ALL
        .iter()
        .map(|p| p.id())
        .chain(ConnectionState::ALL.iter().map(|s| s.id()))
        .chain(PixelFormat::ALL.iter().map(|f| f.id()))
        .chain(FocusPolicy::ALL.iter().map(|p| p.id()))
        .chain(HotkeyAction::ALL.iter().map(|a| a.id()))
    {
        assert!(!name.contains('.'), "{name} reads as a version");
    }
}

#[test]
fn the_surface_answers_what_it_holds() {
    // The pictures share their bytes.
    let picture = frame(4, 64, 48, PixelFormat::I420);
    let shared = Frame::shared(5, 64, 48, PixelFormat::I420, Arc::clone(&picture.pixels));
    assert!(Arc::ptr_eq(&shared.pixels, &picture.pixels));
    assert_eq!(shared.as_slice().len(), 64 * 48 * 3 / 2);
    assert_eq!(picture.pixels.len(), 64 * 48 * 3 / 2);
    assert!(!picture.pixels.is_empty());
    assert_eq!(streaming_outputs::PixelBuffer::new(Vec::new()).len(), 0);
    assert!(streaming_outputs::PixelBuffer::new(Vec::new()).is_empty());

    // A redactor that is given a mark uses it.
    let mut redactor = SecretRedactor::with_placeholder("(hidden)");
    assert!(redactor.is_empty());
    redactor.register("key");
    assert!(!redactor.is_empty());
    assert_eq!(
        redactor.redact("the key is key"),
        "the (hidden) is (hidden)"
    );

    // A destination can be taken out of the manager.
    let mut manager = build_manager(Some(3));
    manager
        .add_target(target("first", 4000), Box::new(Recorder::new()))
        .unwrap();
    manager
        .add_target(target("second", 4000), Box::new(Recorder::new()))
        .unwrap();
    assert_eq!(manager.targets().len(), 2);
    let taken = manager.remove_target("first").unwrap();
    assert_eq!(taken.target.id, "first");
    assert_eq!(manager.targets().len(), 1);
    assert!(manager.remove_target("first").is_none());

    // The ladder answers where a rate sits.
    let ladder = BitrateLadder::new(vec![1500, 3000, 6000]).unwrap();
    assert!(!ladder.is_empty());
    assert_eq!(ladder.rungs(), &[1500, 3000, 6000]);
    assert_eq!(ladder.lowest(), 1500);
    assert_eq!(ladder.highest(), 6000);
    assert_eq!(ladder.index_of(3000), Some(1));
    assert_eq!(ladder.index_of(9000), None);
    assert_eq!(ladder.rung(2), Some(6000));
    assert_eq!(ladder.rung(9), None);
    assert_eq!(ladder.len(), 3);

    // The controller answers where it stands.
    let policy = CongestionPolicy::new(
        CongestionLevels::new(200, 5.0, 80.0),
        CongestionLevels::new(80, 1.0, 40.0),
        1,
        1,
    )
    .unwrap();
    let controller = DynamicBitrateController::new(ladder, policy, 1).unwrap();
    assert_eq!(controller.current_rung(), 1);
    assert_eq!(controller.current_kbps(), 3000);
    assert_eq!(controller.ladder().highest(), 6000);
    assert_eq!(
        TargetSettings::new(3000, 64, 48, 1, 0)
            .unwrap()
            .bitrate_kbps(),
        3000
    );

    // A destination that used up its tries is given up on.
    let mut reconnect = ReconnectController::new(
        ReconnectPolicy::new(Some(2), 100, 2.0, None, 0.0).unwrap(),
        9,
    );
    assert_eq!(reconnect.policy().max_attempts, Some(2));
    assert_eq!(reconnect.attempts_made("first"), 0);
    reconnect.begin("first", 0).unwrap();
    assert_eq!(
        reconnect.poll("first", 100).unwrap(),
        streaming_outputs::ReconnectPoll::Due(streaming_outputs::ReconnectPlan {
            attempt: 1,
            delay_ms: 100,
            at_ms: 100
        })
    );
    assert_eq!(reconnect.attempts_made("first"), 1);
    assert_eq!(
        reconnect.poll("first", 300).unwrap(),
        streaming_outputs::ReconnectPoll::Due(streaming_outputs::ReconnectPlan {
            attempt: 2,
            delay_ms: 200,
            at_ms: 300
        })
    );
    assert_eq!(
        reconnect.poll("first", 700).unwrap(),
        streaming_outputs::ReconnectPoll::GivenUp { attempts: 2 }
    );
    assert!(reconnect.is_exhausted("first"));
    assert_eq!(
        reconnect.poll("first", 900).unwrap(),
        streaming_outputs::ReconnectPoll::GivenUp { attempts: 2 }
    );
    assert_eq!(reconnect.attempts_made("first"), 2);

    // The template and the splitter answer what they hold.
    let template = FileNameTemplate::parse("{title}.{ext}").unwrap();
    assert_eq!(template.as_str(), "{title}.{ext}");
    let context = TemplateContext {
        title: "Concert".to_string(),
        extension: "mp4".to_string(),
        ..TemplateContext::default()
    };
    let mut splitter = RecordingSplitter::new(template, vec![SplitTrigger::Manual]).unwrap();
    assert_eq!(splitter.template().as_str(), "{title}.{ext}");
    assert!(splitter.current().is_none());
    let segment = splitter.start(&context, 0).unwrap();
    assert_eq!(segment.name, "Concert.mp4");
    assert_eq!(splitter.current().unwrap().bytes, 0);

    // The coupling answers what it holds.
    let mut coupled = CoupledOutputs::new(4096);
    assert_eq!(coupled.reserve_bytes(), 4096);
    assert!(coupled.recording().is_none());
    coupled.set_recording(Some(RecordingState {
        name: "Concert.mp4".to_string(),
        bytes: 10,
        can_roll: false,
    }));
    assert_eq!(coupled.recording().unwrap().bytes, 10);

    // The camera answers what it holds, and it can be stopped.
    let config =
        CameraConfig::new(64, 48, 25, 2, PixelFormat::I420, vec![PixelFormat::I420]).unwrap();
    let mut camera = VirtualCamera::new(config).unwrap();
    assert_eq!(camera.config().fps, 25);
    assert_eq!(camera.config().frame_interval_ms(), 40);
    camera.start().unwrap();
    camera.stop().unwrap();
    assert_eq!(camera.state(), CameraState::Stopped);
    assert!(camera.start().is_ok());
    assert!(camera.stop().is_ok());
    assert!(camera.stop().is_err());

    // The keys answer what they hold.
    let mut engine = HotkeyEngine::new();
    engine.bind(
        HotkeyBinding::new(
            "ctrl+shift+t",
            HotkeyAction::ToggleRecord,
            FocusPolicy::AlwaysActive,
        )
        .unwrap(),
    );
    engine.bind(
        HotkeyBinding::new(
            "ctrl+shift+m",
            HotkeyAction::PushToTalk,
            FocusPolicy::AlwaysActive,
        )
        .unwrap(),
    );
    assert_eq!(engine.bindings().len(), 2);
    assert!(!engine.is_focused());
    engine.set_focused(true);
    assert!(engine.is_focused());
    engine.press("ctrl+shift+m").unwrap();
    assert_eq!(engine.held_actions(), vec![HotkeyAction::PushToTalk]);

    // The numbers answer what they hold.
    let telemetry =
        TelemetryAccumulator::new(TelemetryConfig::new(10, 500, 1024).unwrap()).unwrap();
    assert_eq!(telemetry.config().frame_window, 10);
    assert_eq!(telemetry.config().bitrate_window_ms, 500);
    assert_eq!(telemetry.config().disk_reserve_bytes, 1024);
}

#[test]
fn the_fan_out_publishes_to_live_destinations_in_parallel_with_deterministic_order() {
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::time::{Duration, Instant};

    let cores = std::thread::available_parallelism().map_or(1, |n| n.get());
    let mut manager = build_manager(Some(4));

    struct ConcurrentSink {
        entered: Arc<AtomicUsize>,
        max_concurrent: Arc<AtomicUsize>,
        fail_msg: Option<String>,
        delay_ms: u64,
    }
    impl FrameSink for ConcurrentSink {
        fn submit(&mut self, _frame: &Frame) -> Result<(), String> {
            let now = self.entered.fetch_add(1, Ordering::SeqCst) + 1;
            self.max_concurrent.fetch_max(now, Ordering::SeqCst);
            let deadline = Instant::now() + Duration::from_millis(self.delay_ms);
            while Instant::now() < deadline {
                if self.max_concurrent.load(Ordering::SeqCst) >= 2 {
                    break;
                }
                std::thread::sleep(Duration::from_millis(2));
            }
            self.entered.fetch_sub(1, Ordering::SeqCst);
            if let Some(msg) = &self.fail_msg {
                Err(msg.clone())
            } else {
                Ok(())
            }
        }
    }

    let entered = Arc::new(AtomicUsize::new(0));
    let max_concurrent = Arc::new(AtomicUsize::new(0));
    for (id, fail_msg, delay_ms) in [
        ("dest-0", Some("refused-0".to_string()), 80),
        ("dest-1", None, 80),
        ("dest-2", Some("refused-2".to_string()), 10),
        ("dest-3", None, 10),
    ] {
        manager
            .add_target(
                target(id, 3000),
                Box::new(ConcurrentSink {
                    entered: Arc::clone(&entered),
                    max_concurrent: Arc::clone(&max_concurrent),
                    fail_msg,
                    delay_ms,
                }),
            )
            .unwrap();
        manager.start(id).unwrap();
        manager.connected(id).unwrap();
    }

    let picture = frame(1, 64, 48, PixelFormat::I420);
    let report = manager.publish(&picture);
    assert_eq!(report.delivered, 2);
    // Refusals must be assembled in deterministic destination slot order even
    // though dest-2 finishes faster than dest-0.
    assert_eq!(
        report.refused,
        vec![
            ("dest-0".to_string(), "refused-0".to_string()),
            ("dest-2".to_string(), "refused-2".to_string()),
        ]
    );
    if cores >= 2 {
        assert!(
            max_concurrent.load(Ordering::SeqCst) >= 2,
            "multicore host ({cores} cores) must dispatch independent fan-out sinks concurrently"
        );
    }
}

#[test]
fn persisted_state_never_serializes_plaintext_stream_key_and_rejects_raw_key_input() {
    use streaming_outputs::{OperationState, TargetRecord};

    let mut state = OperationState::default();
    let secret = "sk_unit_secret_991188";
    state.targets.push(TargetRecord {
        id: "t1".into(),
        name: "Primary".into(),
        protocol: StreamProtocol::Rtmps,
        url: "rtmps://127.0.0.1:1935/live".into(),
        stream_key: secret.into(),
        has_stream_key: true,
        enabled: true,
        bitrate_kbps: 4500,
        width: 1920,
        height: 1080,
        frame_rate: 60,
        codec: "h264".into(),
        keyframe_interval_seconds: 2,
        audio_tracks: 2,
        state: ConnectionState::Disconnected,
        frames_sent: 0,
        bytes_sent: 0,
        wire_bytes: 0,
        reconnect_attempts: 0,
        reconnect_at_ms: 0,
        last_error: String::new(),
        backup_url: String::new(),
        backup_stream_key: String::new(),
        has_backup_stream_key: false,
        backup_stream_key_ref: String::new(),
        failover_policy: disc_library::simulcast_failover::FailoverPolicy::default(),
        failover: disc_library::simulcast_failover::FailoverRecord::default(),
        dropped_frames: 0,
        rtt_ms: 0,
    });
    let persisted = state.to_text();
    assert!(
        !persisted.contains(secret),
        "OperationState::to_text must never contain plaintext stream_key: {persisted}"
    );
    assert!(persisted.contains("\"has_stream_key\":true"));
    assert!(persisted.contains("\"stream_key_ref\":\"secret:streaming_outputs/t1\""));
    let roundtrip = OperationState::from_text(&persisted).unwrap();
    assert!(roundtrip.targets[0].has_stream_key);
    assert!(roundtrip.targets[0].stream_key.is_empty());

    // Raw stream_key in settings document must be rejected.
    let raw_injection = r#"{"targets":[{"id":"t1","name":"Primary","url":"rtmps://127.0.0.1:1935/live","stream_key":"sk_leaked"}]}"#;
    assert!(OperationState::from_text(raw_injection).is_err());

    // Defense-in-depth sanitizer removes any legacy stream_key field.
    let sanitized = streaming_outputs::sanitize_state_text(raw_injection);
    assert!(!sanitized.contains("sk_leaked"));
    assert!(sanitized.contains("\"has_stream_key\":true"));
}

#[test]
fn fan_out_manager_publish_fails_over_mid_stream_when_established_primary_errors() {
    use disc_library::simulcast_failover::{FailoverEndpoint, FailoverPolicy, FailoverRecord};

    /// Sink that accepts `ok_before_error` frames and then fails every further submit.
    struct FailAfterSink {
        ok_before_error: usize,
        received: Arc<Mutex<Vec<u64>>>,
    }

    impl FrameSink for FailAfterSink {
        fn submit(&mut self, frame: &Frame) -> Result<(), String> {
            let mut list = self.received.lock().unwrap();
            if list.len() >= self.ok_before_error {
                return Err("RTMP primary connection reset mid-stream".into());
            }
            list.push(frame.sequence);
            Ok(())
        }
    }

    let primary_received = Arc::new(Mutex::new(Vec::<u64>::new()));
    let backup_received = Arc::new(Mutex::new(Vec::<u64>::new()));
    let backup_connects = Arc::new(Mutex::new(0usize));

    let mut manager = build_manager(Some(10));
    let primary_target = target("main", 4000);
    let backup_target = StreamTarget::new(
        "main",
        StreamProtocol::Rtmps,
        "backup.example.invalid",
        1935,
        "live",
        "main-backup-key",
        TargetSettings::new(4000, 1920, 1080, 2, 2).unwrap(),
    )
    .unwrap();

    manager
        .add_target(
            primary_target,
            Box::new(FailAfterSink {
                ok_before_error: 1,
                received: Arc::clone(&primary_received),
            }),
        )
        .unwrap();

    let backup_received_cb = Arc::clone(&backup_received);
    let backup_connects_cb = Arc::clone(&backup_connects);
    manager
        .set_failover(
            "main",
            true,
            FailoverPolicy::default(),
            FailoverRecord::default(),
            FailoverEndpoint::Primary,
            Some(Box::new(move |endpoint| {
                assert_eq!(endpoint, FailoverEndpoint::Backup);
                *backup_connects_cb.lock().unwrap() += 1;
                let received = Arc::clone(&backup_received_cb);
                Ok((
                    backup_target.clone(),
                    Box::new(FailAfterSink {
                        ok_before_error: 100,
                        received,
                    }),
                ))
            })),
        )
        .unwrap();

    manager.start("main").unwrap();
    manager.connected("main").unwrap();

    // Frame 0 succeeds on primary.
    let r0 = manager.publish(&frame(0, 64, 48, PixelFormat::I420));
    assert_eq!(r0.delivered, 1);
    assert!(r0.refused.is_empty());
    assert_eq!(
        manager.target("main").unwrap().active_endpoint,
        FailoverEndpoint::Primary
    );

    // Frame 1 hits send error on established primary -> FanOutManager::publish
    // automatically fails over to backup and delivers frame 1 on backup!
    let r1 = manager.publish(&frame(1, 64, 48, PixelFormat::I420));
    assert_eq!(
        r1.delivered, 1,
        "mid-stream failover must deliver frame 1: {r1:?}"
    );
    assert!(
        r1.refused.is_empty(),
        "mid-stream failover recovered cleanly: {r1:?}"
    );

    // Frame 2 continues on backup.
    let r2 = manager.publish(&frame(2, 64, 48, PixelFormat::I420));
    assert_eq!(r2.delivered, 1);
    assert!(r2.refused.is_empty());

    let slot = manager.target("main").unwrap();
    assert_eq!(slot.state, ConnectionState::Live);
    assert_eq!(slot.active_endpoint, FailoverEndpoint::Backup);
    assert_eq!(slot.failover.active, FailoverEndpoint::Backup);
    assert_eq!(slot.failover.failovers, 1);
    assert_eq!(slot.failover_events.len(), 1);
    assert_eq!(*backup_connects.lock().unwrap(), 1);
    assert_eq!(*primary_received.lock().unwrap(), vec![0]);
    assert_eq!(*backup_received.lock().unwrap(), vec![1, 2]);
}
