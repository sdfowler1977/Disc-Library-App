// SPDX-License-Identifier: LicenseRef-MITNC-1.0
use super::*;
use crate::container_recording::{
    ContainerEncodeOptions, ContainerMediaSink, RecordingAudioCodec, RecordingContainer,
};
use crate::screen_capture::studio::scene::{Scene, SceneSet};
use application_audio::ApplicationDesk;
use disc_library::studio_audio_mixer::Block;

#[test]
fn application_routes_preserve_private_tracks_and_fader_identity() {
    let inputs = application_inputs(
        r#"[
        {"label":"Game", "pid":52, "vod":false, "stream":false},
        {"label":"Music", "executable":"player", "program":false, "isolated":false}
    ]"#,
    )
    .unwrap();
    let mut desk = ApplicationDesk::new(&inputs, true, 1, Some(2)).unwrap();
    assert_eq!(desk.labels(), ["Microphone", "Game", "VOD Clean"]);
    let channels = [0.125, 0.25, 0.5].map(|value| Block::new(2, vec![value; 128]).unwrap());
    let mix = desk
        .mix(&channels, &Default::default(), &Default::default())
        .unwrap();
    assert_eq!(mix.program.samples()[0], 0.375);
    assert_eq!(mix.stream.samples()[0], 0.625);
    assert_eq!(mix.vod.as_ref().unwrap().samples()[0], 0.5);
    assert_eq!(desk.stems(&mix)[1], channels[1].samples());
    assert!(desk.stream_channels(&mix)[1].is_empty());
    let balance = disc_library::studio_audio_mixer::SourceBalanceSyncConfig {
        smoothing_ms: 0.0,
        ..Default::default()
    };
    let solo = desk
        .mix_with_balance(
            &channels,
            &[(3, (false, -6.0))].into(),
            &[3].into(),
            &[(2, balance), (3, balance), (4, balance)].into(),
        )
        .unwrap();
    assert!((solo.program.samples()[0] - 0.1252968).abs() < 0.00001);
    assert_eq!(solo.stream.peak(), 0.0);
    let muted = desk
        .mix_with_balance(
            &channels,
            &[(3, (true, 0.0))].into(),
            &Default::default(),
            &[(2, balance), (3, balance), (4, balance)].into(),
        )
        .unwrap();
    let stems = desk.stems(&muted);
    assert_eq!(stems.len(), 2);
    assert!(stems[1].iter().all(|s| *s == 0.0));
    assert_eq!(stems[0], channels[0].samples());
    assert!(application_inputs(r#"[{"label":"X","pid":0}]"#).is_err());
    assert!(application_inputs(r#"[{"label":"x","pid":2},{"label":"X","pid":3}]"#).is_err());
    assert!(application_inputs(r#"[{"label":"x","pid":2,"executable":"y"}]"#).is_err());
    assert!(application_inputs(r#"[{"label":"x","pid":2,"stream":"false"}]"#).is_err());
}

#[test]
fn application_recording_round_trips_labels_and_aligned_stems() {
    let inputs =
        application_inputs(r#"[{"label":"Game","pid":10},{"label":"Chat","pid":11}]"#).unwrap();
    let mut desk = ApplicationDesk::new(&inputs, true, 1, Some(2)).unwrap();
    let dir = crate::media_pipeline::scratch_dir("application-sound", "recording");
    for container in [
        RecordingContainer::Mp4,
        RecordingContainer::HybridMp4,
        RecordingContainer::Matroska,
    ] {
        let mut settings = EngineSettings::default();
        settings.studio.encoder = crate::screen_capture::config::EncoderPreference::Software;
        let mut scene = Scene::new("Signal", 32, 32);
        scene.layers.push(Layer::full_canvas(
            "Color",
            SourceSpec {
                kind: SourceKind::Color,
                id: "solid".into(),
            },
            32,
            32,
        ));
        let mut session = StudioSession::new(
            &settings,
            SceneSet {
                scenes: vec![scene],
                active: 0,
            },
        )
        .unwrap();
        session.registry_mut().register(
            "solid",
            Box::new(ColorSource {
                color: [23, 44, 66, 255],
                width: 32,
                height: 32,
                pts_ms: 0,
            }),
        );
        let path = dir.join(format!("{}.{}", container.key(), container.extension()));
        let mut opts = ContainerEncodeOptions::basic_default(
            container,
            32,
            32,
            (30, 1),
            500,
            Some((48000, 2)),
        );
        configure_application_recording(&mut opts, &desk.labels()).unwrap();
        opts.audio_sync_offset_ms = match container {
            RecordingContainer::Mp4 => 30,
            RecordingContainer::HybridMp4 => -30,
            _ => 0,
        };
        assert!(opts.audio_bitrate_kbps >= 192);
        let sink = ContainerMediaSink::create(&path, opts).unwrap();
        session.add_sink(Box::new(AdGateSink {
            paused: Arc::new(AtomicBool::new(false)),
            inner: Box::new(PausingSink {
                pause: Arc::new(Mutex::new(PauseController::new())),
                inner: Box::new(OwnedContainerSink {
                    sink: Some(sink),
                    audio_channels: 2,
                    extra_track_ids: Vec::new(),
                    extra_track_bus: None,
                }),
            }),
        }));
        session.step(0, None).unwrap();
        let channels = [330.0_f32, 660.0, 990.0].map(|hz| {
            let samples = (0..1600)
                .flat_map(|i| [(std::f32::consts::TAU * hz * i as f32 / 48000.0).sin() * 0.2; 2])
                .collect();
            Block::new(2, samples).unwrap()
        });
        for pts in [33, 66, 100] {
            let signals = desk
                .mix(&channels, &Default::default(), &Default::default())
                .unwrap();
            let mixed = mix_scene_audio(
                &mut session,
                pts,
                None,
                None,
                &Default::default(),
                &Default::default(),
                &AudioMixDspConfig::from_registry(None),
                &mut AudioMixDspState::default(),
                Some(&signals),
            )
            .unwrap();
            let mut stems = desk.stems(&signals);
            stems.push(mixed.vod.as_deref().unwrap());
            session
                .step_with_stems(pts, mixed.program.as_ref(), &stems)
                .unwrap();
        }
        session.finish().unwrap();
        let expected = ["Program Mix", "Microphone", "Game", "Chat", "VOD Clean"];
        if container == RecordingContainer::Matroska {
            let mkv = crate::media_pipeline::mkv::read_mkv_media(&path).unwrap();
            let audio: Vec<_> = mkv.tracks.iter().filter(|t| t.track_type == 2).collect();
            assert_eq!(
                audio.iter().map(|t| t.name.as_str()).collect::<Vec<_>>(),
                expected
            );
            for track in audio {
                assert!(mkv
                    .blocks
                    .iter()
                    .any(|b| b.track_number == track.track_number && !b.data.is_empty()));
            }
        } else {
            let tracks = crate::media_pipeline::mp4::read_tracks(&path).unwrap();
            let audio: Vec<_> = tracks.iter().filter(|t| t.handler == *b"soun").collect();
            assert_eq!(
                audio.iter().map(|t| t.name.as_str()).collect::<Vec<_>>(),
                expected
            );
            assert!(audio
                .iter()
                .all(|t| !t.sizes.is_empty() && t.duration_ticks == audio[0].duration_ticks));
        }
    }
    std::fs::remove_dir_all(dir).unwrap();
}

#[test]
fn application_matroska_tracks_cross_byte_and_vint_boundaries() {
    let dir = crate::media_pipeline::scratch_dir("application-sound", "many-channels");
    let path = dir.join("channels.mkv");
    let mut opts = ContainerEncodeOptions::basic_default(
        RecordingContainer::Matroska,
        32,
        32,
        (30, 1),
        500,
        Some((48_000, 2)),
    );
    opts.audio_codec = RecordingAudioCodec::Pcm;
    let labels: Vec<_> = (0..260).map(|i| format!("Input {i}")).collect();
    configure_application_recording(&mut opts, &labels).unwrap();
    let mut sink = ContainerMediaSink::create(&path, opts).unwrap();
    sink.push_bgra(&vec![32; 32 * 32 * 4]).unwrap();
    let signal = vec![0.25; 2048];
    sink.push_audio(&signal).unwrap();
    for i in 0..labels.len() {
        sink.push_extra_audio(i, &signal).unwrap();
    }
    sink.finish().unwrap();
    let doc = crate::media_pipeline::mkv::read_mkv_media(&path).unwrap();
    assert_eq!(doc.tracks.len(), labels.len() + 2);
    for (i, name) in labels.iter().enumerate() {
        let track = &doc.tracks[i + 2];
        assert_eq!(&track.name, name);
        assert!(doc
            .blocks
            .iter()
            .any(|b| b.track_number == track.track_number && b.data.len() == 4096));
    }
    std::fs::remove_dir_all(dir).unwrap();
}
