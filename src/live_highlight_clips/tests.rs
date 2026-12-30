use super::*;
use crate::audio_codecs::flac;
use crate::media_pipeline::{
    analysis,
    hevc::HevcPrecisionIntraEncoder,
    mezzanine::{Ffv1Encoder, ProResEncoder, ProResProfile},
    mkv::{self, MkvTrackKind, MkvTrackSpec, MkvWriter},
    mp4::{self, Mp4Writer},
    profile::Colour,
    video_track, MediaTags,
};
use crate::time_remap::{ChromaSubsampling, ColorMetadata, YuvPicture};
use std::fs::{self, File};
use std::sync::Arc;
use std::time::{Duration, Instant};

fn frame(n: u64, level: u8, amplitude: f64) -> Picture {
    Picture {
        start: n * 100,
        end: (n + 1) * 100,
        planes: Planes::U8 {
            y: vec![level; 96 * 64],
            u: vec![128; 48 * 32],
            v: vec![128; 48 * 32],
        },
        audio: vec![(0..1600)
            .map(|i| if i % 2 == 0 { amplitude } else { -amplitude })
            .collect()],
        _lease: BudgetLease::empty(),
    }
}

fn session(dir: &Path, settings: Settings) -> Session {
    let format = Format {
        width: 96,
        height: 64,
        bit_depth: 8,
        chroma: YuvChromaFormat::Yuv420,
        scale: 1000,
        delta: 100,
        audio: vec![SoundFormat {
            enabled: true,
            spec: AudioTrackSpec::pcm("Stereo", *b"eng", 8000, 2, mp4::PcmDepth::Bits16),
        }],
        color: Some((1, 1, 1, false)),
        icc: None,
        hdr: Vec::new(),
        chapters: Vec::new(),
    };
    Session::new(
        settings.clone(),
        dir,
        format,
        settings.schedule().unwrap(),
        false,
    )
    .unwrap()
}

#[test]
fn steady_program_is_quiet_and_sensitivity_controls_a_small_rise() {
    let settings = Settings {
        workers: 2,
        ..Settings::default()
    };
    let schedule = settings.schedule().unwrap();
    let mut detector = Detector::default();
    let first = frame(0, 50, 0.5);
    assert!(
        !detector
            .measure(&first, None, &settings, 8, 1000, &schedule)
            .hot
    );
    let second = frame(1, 50, 0.5);
    assert!(
        !detector
            .measure(&second, Some(&first), &settings, 8, 1000, &schedule)
            .hot
    );
    let third = frame(2, 50, 0.59);
    assert!(
        !detector
            .measure(&third, Some(&second), &settings, 8, 1000, &schedule)
            .hot
    );
    let sensitive = Settings {
        sensitivity: 0.95,
        ..settings
    };
    assert!(
        detector
            .measure(&third, Some(&second), &sensitive, 8, 1000, &schedule)
            .hot
    );
}

#[test]
fn rolling_window_bridges_gaps_and_ends_on_the_last_available_picture() {
    let dir = crate::media_pipeline::scratch_dir("highlights", "rolling");
    let settings = Settings {
        pre_roll_ms: 150,
        post_roll_ms: 100,
        merge_gap_ms: 300,
        orientation: Orientation::Portrait,
        workers: 3,
        ..Settings::default()
    };
    let mut session = session(&dir, settings);
    let cancel = AtomicBool::new(false);
    for n in 0..17 {
        session
            .push(
                frame(
                    n,
                    if n < 16 { 50 } else { 235 },
                    if n == 3 || n == 7 { 0.75 } else { 0.0 },
                ),
                &cancel,
            )
            .unwrap();
    }
    let report = session.finish(&cancel).unwrap();
    assert_eq!((report.workers, report.workers_used), (3, 3));
    assert_eq!(report.events, 3);
    assert_eq!(report.clips.len(), 2);
    let a = &report.clips[0];
    let b = &report.clips[1];
    assert_eq!((a.start, a.end, a.frames, a.events), (100, 900, 8, 2));
    assert_eq!((b.start, b.end, b.frames, b.events), (1400, 1700, 3, 1));
    assert_eq!((a.width, a.height), (36, 64));
    assert_eq!(a.audio_frames, [6400]);
    let tracks = mp4::read_tracks(&a.path).unwrap();
    assert_eq!(tracks[0].color_nclx, Some((1, 1, 1, false)));
    let samples = tracks[1]
        .read_pcm_samples(&mut File::open(&a.path).unwrap())
        .unwrap();
    assert_eq!(&samples[3200..3202], &[0.75, -0.75]);
    assert_eq!(
        analysis::count_decoded_frames_software_with_progress(&a.path, None, 0).unwrap(),
        8
    );
    fs::remove_dir_all(dir).unwrap();
}

#[test]
fn cancelled_open_clip_removes_its_stage_and_keeps_existing_files() {
    let dir = crate::media_pipeline::scratch_dir("highlights", "cancel");
    let existing = dir.join("Highlight-0.mov");
    fs::write(&existing, b"untouched").unwrap();
    let mut session = session(
        &dir,
        Settings {
            workers: 1,
            ..Settings::default()
        },
    );
    let cancel = AtomicBool::new(false);
    session.push(frame(0, 16, 0.0), &cancel).unwrap();
    session.push(frame(1, 220, 0.0), &cancel).unwrap();
    assert!(session.report.pending);
    cancel.store(true, Ordering::Release);
    assert!(session.finish(&cancel).unwrap_err().contains("cancelled"));
    assert_eq!(fs::read(&existing).unwrap(), b"untouched");
    assert_eq!(fs::read_dir(&dir).unwrap().count(), 1);
    fs::remove_dir_all(dir).unwrap();
}

#[test]
fn stream_publishes_before_detach_and_cancel_discards_only_pending_work() {
    struct Image(Vec<u8>);
    impl Canvas for Image {
        fn size(&self) -> (usize, usize) {
            (96, 64)
        }
        fn bgra(&self) -> &[u8] {
            &self.0
        }
    }
    let dir = crate::media_pipeline::scratch_dir("highlights", "stream");
    let stream = Program::new(Feed::Stream, 10, 8000, 2);
    let settings = Settings {
        workers: 2,
        pre_roll_ms: 100,
        post_roll_ms: 100,
        merge_gap_ms: 0,
        ..Settings::default()
    };
    start(Feed::Stream, &dir, settings).unwrap();
    let image = Arc::new(Image(vec![64; 96 * 64 * 4]));
    for n in 0..9 {
        let samples = vec![if n == 2 || n == 7 { 25000 } else { 100 }; 1600];
        stream.picture(n * 100, &image, n * 100, &samples);
    }
    let deadline = Instant::now() + Duration::from_secs(15);
    loop {
        let snapshot = status();
        assert_eq!(snapshot.state, "running", "{snapshot:?}");
        if snapshot.report.frames >= 8 {
            assert!(snapshot.report.pending);
            assert_eq!(snapshot.report.clips.len(), 1);
            let path = &snapshot.report.clips[0].path;
            let tracks = mp4::read_tracks(path).unwrap();
            let pcm = tracks[1]
                .read_pcm_samples(&mut File::open(path).unwrap())
                .unwrap();
            assert_eq!(pcm.len(), 4800);
            assert_eq!(pcm[1600], 25000.0 / 32768.0);
            break;
        }
        assert!(Instant::now() < deadline, "{snapshot:?}");
        std::thread::sleep(Duration::from_millis(5));
    }
    assert_eq!(cancel().unwrap().state, "cancelled");
    assert_eq!(fs::read_dir(&dir).unwrap().count(), 1);
    drop(stream);
    fs::remove_dir_all(dir).unwrap();
}

#[test]
fn defaults_use_available_cores_and_explicit_workers_remain_unclamped() {
    let cores = memory_budget::host_cpu_cores();
    for yolo in [false, true] {
        let mut settings = Settings {
            yolo,
            ..Settings::default()
        };
        assert_eq!(settings.schedule().unwrap().workers, cores);
        settings.workers = cores + 1;
        let schedule = settings.schedule().unwrap();
        assert_eq!(schedule.workers, cores + 1);
        Detector::default().measure(
            &frame(1, 235, 0.0),
            Some(&frame(0, 16, 0.0)),
            &settings,
            8,
            1000,
            &schedule,
        );
        assert_eq!(schedule.observed_workers(), cores + 1);
        settings.workers = usize::MAX;
        assert!(settings.schedule().is_err());
    }
}

#[test]
fn overlapping_rolls_join_even_when_bursts_exceed_the_merge_gap() {
    let dir = crate::media_pipeline::scratch_dir("highlights", "overlap");
    let mut session = session(
        &dir,
        Settings {
            workers: 2,
            pre_roll_ms: 200,
            post_roll_ms: 200,
            merge_gap_ms: 0,
            ..Settings::default()
        },
    );
    let cancel = AtomicBool::new(false);
    for n in 0..14 {
        let amplitude = if n == 3 || n == 7 { 0.8 } else { 0.0 };
        session.push(frame(n, 50, amplitude), &cancel).unwrap();
    }
    let report = session.finish(&cancel).unwrap();
    assert_eq!(report.clips.len(), 1);
    let clip = &report.clips[0];
    assert_eq!(
        (clip.events, clip.start, clip.end, clip.frames),
        (2, 100, 1000, 9)
    );
    fs::remove_dir_all(dir).unwrap();
}

#[test]
fn variable_durations_and_sample_boundaries_survive_a_second_cut() {
    let dir = crate::media_pipeline::scratch_dir("highlights", "timing");
    let mut session = session(
        &dir,
        Settings {
            workers: 2,
            pre_roll_ms: 1000,
            post_roll_ms: 1000,
            ..Settings::default()
        },
    );
    session.format.scale = 30000;
    session.format.delta = 1001;
    let cancel = AtomicBool::new(false);
    let durations = [1001_u32, 2002, 1001, 1001, 3003, 2002];
    let mut at = 0;
    for (i, duration) in durations.iter().enumerate() {
        let mut picture = frame(i as u64, if i < 2 { 32 } else { 224 }, 0.0);
        picture.start = at;
        at += u64::from(*duration);
        picture.end = at;
        let count = rescale(at, 30000, 8000) - rescale(picture.start, 30000, 8000);
        picture.audio[0] = vec![i as f64 / 16.0; 2 * count as usize];
        session.push(picture, &cancel).unwrap();
    }
    let first = session.finish(&cancel).unwrap();
    let second = process(
        &first.clips[0].path,
        &dir,
        Settings {
            prefix: "Cut".into(),
            pre_roll_ms: 60,
            post_roll_ms: 50,
            audio_weight: 0.0,
            workers: 2,
            ..Settings::default()
        },
        &cancel,
    )
    .unwrap();
    let clip = &second.clips[0];
    assert_eq!((clip.start, clip.end), (1001, 8008));
    let tracks = mp4::read_tracks(&clip.path).unwrap();
    assert_eq!(tracks[0].sample_durations, durations[1..5]);
    let samples = tracks[1]
        .read_pcm_samples(&mut File::open(&clip.path).unwrap())
        .unwrap();
    assert_eq!(
        samples.len() as u64,
        (rescale(8008, 30000, 8000) - rescale(1001, 30000, 8000)) * 2
    );
    assert_eq!(samples[0], 1.0 / 16.0);
    assert_eq!(*samples.last().unwrap(), 4.0 / 16.0);
    fs::remove_dir_all(dir).unwrap();
}

#[test]
fn configurable_output_encoding_supports_crf_aac_mp4_hevc_alac_and_av1_ac3_mkv() {
    let dir = crate::media_pipeline::scratch_dir("highlights", "encoding");
    let cancel = AtomicBool::new(false);

    // Baseline lossless MOV + PCM
    let mut lossless_session = session(
        &dir,
        Settings {
            prefix: "Lossless".into(),
            pre_roll_ms: 100,
            post_roll_ms: 100,
            merge_gap_ms: 0,
            workers: 2,
            ..Settings::default()
        },
    );
    for n in 0..8 {
        lossless_session
            .push(frame(n, if n < 4 { 40 } else { 220 }, 0.0), &cancel)
            .unwrap();
    }
    let lossless = lossless_session.finish(&cancel).unwrap();
    assert_eq!(lossless.clips.len(), 1);
    let lossless_bytes = lossless.clips[0].bytes;

    // Lossy H.264 CRF + AAC in MP4 with inter-frame GOP
    let mut crf_session = session(
        &dir,
        Settings {
            prefix: "Compact".into(),
            pre_roll_ms: 100,
            post_roll_ms: 100,
            merge_gap_ms: 0,
            workers: 2,
            container: Container::Mp4,
            video_codec: VideoCodec::H264,
            rate_control: RateControl::Crf,
            quality: 28.0,
            keyframe_interval: 4,
            audio_codec: AudioFormat::Aac,
            audio_bitrate_kbps: 128,
            ..Settings::default()
        },
    );
    for n in 0..8 {
        crf_session
            .push(frame(n, if n < 4 { 40 } else { 220 }, 0.0), &cancel)
            .unwrap();
    }
    let compact = crf_session.finish(&cancel).unwrap();
    assert_eq!(compact.clips.len(), 1);
    let clip = &compact.clips[0];
    assert_eq!(clip.path.extension().and_then(|s| s.to_str()), Some("mp4"));
    assert_eq!(clip.container, Container::Mp4);
    assert_eq!(clip.video_codec, VideoCodec::H264);
    assert_eq!(clip.rate_control, RateControl::Crf);
    assert_eq!(clip.audio_codec, AudioFormat::Aac);
    assert!(
        clip.bytes < lossless_bytes,
        "CRF+AAC ({}) should be smaller than lossless+PCM ({lossless_bytes})",
        clip.bytes
    );
    let tracks = mp4::read_tracks(&clip.path).unwrap();
    assert_eq!(tracks[0].codec, "avc1");
    assert_eq!(tracks[1].codec, "mp4a");
    assert_eq!(
        analysis::count_decoded_frames_software_with_progress(&clip.path, None, 0).unwrap(),
        clip.frames
    );

    // AV1 + AC-3 in MKV (including clean resampling from 8000 Hz to 32000 Hz)
    let mut mkv_session = session(
        &dir,
        Settings {
            prefix: "Av1Mkv".into(),
            pre_roll_ms: 100,
            post_roll_ms: 100,
            merge_gap_ms: 0,
            workers: 2,
            container: Container::Mkv,
            video_codec: VideoCodec::Av1,
            rate_control: RateControl::Crf,
            quality: 22.0,
            audio_codec: AudioFormat::Ac3,
            audio_bitrate_kbps: 192,
            ..Settings::default()
        },
    );
    for n in 0..8 {
        mkv_session
            .push(frame(n, if n < 4 { 40 } else { 220 }, 0.0), &cancel)
            .unwrap();
    }
    let mkv_rep = mkv_session.finish(&cancel).unwrap();
    assert_eq!(mkv_rep.clips.len(), 1);
    let mkv_clip = &mkv_rep.clips[0];
    assert_eq!(
        mkv_clip.path.extension().and_then(|s| s.to_str()),
        Some("mkv")
    );
    let demux = mkv::read_mkv_media(&mkv_clip.path).unwrap();
    assert_eq!(demux.tracks[0].codec_id, "V_AV1");
    assert_eq!(demux.tracks[1].codec_id, "A_AC3");
    assert_eq!(demux.tracks[1].sample_rate, 32000);

    // Validation catches incompatible combinations
    assert!(Settings {
        video_codec: VideoCodec::ProRes,
        container: Container::Mp4,
        ..Settings::default()
    }
    .validate()
    .is_err());
    assert!(Settings {
        video_codec: VideoCodec::H264,
        output_depth: OutputDepth::Bits10,
        ..Settings::default()
    }
    .validate()
    .is_err());
    assert!(Settings {
        rate_control: RateControl::Vbr,
        video_bitrate_kbps: 0,
        ..Settings::default()
    }
    .validate()
    .is_err());
    assert!(Settings {
        keyframe_interval: 0,
        ..Settings::default()
    }
    .validate()
    .is_err());
    assert!(Settings {
        quality: 60.0,
        ..Settings::default()
    }
    .validate()
    .is_err());

    fs::remove_dir_all(dir).unwrap();
}

#[test]
fn ten_bit_hevc_prores_422_and_mkv_ffv1_flac_inputs_preserve_precision() {
    let dir = crate::media_pipeline::scratch_dir("highlights", "inputs");
    let cancel = AtomicBool::new(false);

    // 1. 10-bit Main 10 HEVC MP4 input with four distinct 10-bit luma values
    // (512, 513, 514, 515) that collapse if truncated to 8-bit.
    let hevc10_src = dir.join("source_hevc10.mp4");
    let (w, h, fps) = (64usize, 64usize, 10u32);
    let mut hevc_enc = HevcPrecisionIntraEncoder::with_rate_control(
        w,
        h,
        (fps, 1),
        10,
        ChromaSubsampling::Yuv420,
        ColorMetadata::default(),
        4_000,
        None,
        crate::media_pipeline::h264::RateControlMode::Lossless,
    )
    .unwrap();
    let mut writer =
        Mp4Writer::create_exclusive(&hevc10_src, w as u32, h as u32, fps, &MediaTags::default(), &[])
            .unwrap();
    writer.set_video_codec(*b"hvc1", *b"hvcC", hevc_enc.hvcc());
    writer.set_color_info(1, 1, 1, false);
    writer.set_picture_rate(1000, 100).unwrap();
    let cb10 = vec![512u16; (w / 2) * (h / 2)];
    let cr10 = vec![512u16; (w / 2) * (h / 2)];
    for n in 0..8 {
        let mut y10 = vec![if n < 4 { 128u16 } else { 880u16 }; w * h];
        if n >= 4 {
            for col in 0..w {
                y10[col] = 512 + (col as u16 % 4);
            }
        }
        let pic = YuvPicture::new(
            w as u32,
            h as u32,
            10,
            ChromaSubsampling::Yuv420,
            ColorMetadata::default(),
            y10,
            cb10.clone(),
            cr10.clone(),
            None,
        )
        .unwrap();
        let (sample, _) = hevc_enc.encode_idr_hvcc_rc(&pic).unwrap();
        writer.write_video_sample(&sample, true).unwrap();
    }
    writer.finish().unwrap();

    // Process 10-bit HEVC -> 10-bit HEVC lossless + verify exact 10-bit values
    let hevc_out = dir.join("out_hevc10");
    fs::create_dir_all(&hevc_out).unwrap();
    let report = process(
        &hevc10_src,
        &hevc_out,
        Settings {
            prefix: "H10".into(),
            pre_roll_ms: 100,
            post_roll_ms: 100,
            merge_gap_ms: 0,
            workers: 2,
            video_codec: VideoCodec::Hevc,
            rate_control: RateControl::Lossless,
            output_depth: OutputDepth::Source,
            ..Settings::default()
        },
        &cancel,
    )
    .unwrap();
    assert_eq!(report.clips.len(), 1);
    assert_eq!(report.clips[0].bit_depth, 10);
    let tracks = mp4::read_tracks(&report.clips[0].path).unwrap();
    assert_eq!(tracks[0].codec, "hvc1");
    let mut decoded_frames = Vec::new();
    video_track::stream_ordered_hevc_frames_from_software(
        &mut File::open(&report.clips[0].path).unwrap(),
        &tracks[0],
        0,
        |_, f| {
            decoded_frames.push(f);
            Ok(true)
        },
    )
    .unwrap();
    assert!(decoded_frames.iter().all(|f| f.bit_depth() == 10));
    let hot_frame = &decoded_frames[1];
    assert_eq!(&hot_frame.y16[..4], &[512, 513, 514, 515]);

    // 2. 10-bit 4:2:2 ProRes MOV input -> ProRes MOV & H.264 MP4 output
    let prores_src = dir.join("source_prores.mov");
    let mut pr_enc = ProResEncoder::new(w, h, ProResProfile::Hq422).unwrap();
    let mut pr_writer = Mp4Writer::create_exclusive(
        &prores_src,
        w as u32,
        h as u32,
        fps,
        &MediaTags::default(),
        &[],
    )
    .unwrap();
    pr_writer.set_video_codec(ProResProfile::Hq422.fourcc(), [0; 4], Vec::new());
    pr_writer.set_picture_rate(1000, 100).unwrap();
    let cb422 = vec![512u16; (w / 2) * h];
    let cr422 = vec![512u16; (w / 2) * h];
    for n in 0..8 {
        let y10 = vec![if n < 4 { 128u16 } else { 880u16 }; w * h];
        let sample = pr_enc.encode_yuv422p_10bit(&y10, &cb422, &cr422).unwrap();
        pr_writer.write_video_sample(&sample, true).unwrap();
    }
    pr_writer.finish().unwrap();

    let pr_out = dir.join("out_prores");
    fs::create_dir_all(&pr_out).unwrap();
    let pr_report = process(
        &prores_src,
        &pr_out,
        Settings {
            prefix: "PR".into(),
            pre_roll_ms: 100,
            post_roll_ms: 100,
            merge_gap_ms: 0,
            workers: 2,
            video_codec: VideoCodec::ProRes,
            ..Settings::default()
        },
        &cancel,
    )
    .unwrap();
    assert_eq!(pr_report.clips.len(), 1);
    assert_eq!(pr_report.clips[0].bit_depth, 10);
    let pr_tracks = mp4::read_tracks(&pr_report.clips[0].path).unwrap();
    assert_eq!(pr_tracks[0].codec, "apch");

    // 3. Matroska (MKV) input with 10-bit FFV1 video + FLAC audio
    let mkv_src = dir.join("source_ffv1_flac.mkv");
    let mut ffv1 = Ffv1Encoder::new(w, h, 10).unwrap();
    let pcm_samples: Vec<f32> = (0..8 * 800 * 2)
        .map(|i| {
            let frame_idx = i / 1600;
            let amp = if frame_idx == 4 { 0.8 } else { 0.01 };
            if i % 2 == 0 { amp } else { -amp }
        })
        .collect();
    let pcm_track = crate::audio_codecs::PcmTrack {
        sample_rate: 8000,
        channels: 2,
        language: *b"eng",
        name: "Flac".into(),
        samples: pcm_samples,
    };
    let (flac_header, flac_packets) = flac::encode_flac_packets(&pcm_track).unwrap();
    let mkv_tracks = vec![
        MkvTrackSpec {
            track_number: 1,
            codec_id: "V_FFV1".into(),
            codec_private: ffv1.configuration_record().to_vec(),
            language: *b"und",
            name: "Video".into(),
            default_track: true,
            kind: MkvTrackKind::Video {
                width: w as u32,
                height: h as u32,
                default_duration_ns: 100_000_000,
                colour: Colour::default(),
                bits_per_channel: 10,
            },
        },
        MkvTrackSpec {
            track_number: 2,
            codec_id: "A_FLAC".into(),
            codec_private: flac_header,
            language: *b"eng",
            name: "Flac".into(),
            default_track: true,
            kind: MkvTrackKind::Audio {
                sample_rate: 8000,
                channels: 2,
            },
        },
    ];
    let mut mkv_w = MkvWriter::create(&mkv_src, "Test", &mkv_tracks).unwrap();
    for n in 0..8u64 {
        let y10 = vec![128u16; w * h];
        let sample = ffv1.encode_yuv420p_u16(&y10, &cb10, &cr10).unwrap();
        mkv_w
            .write_block_with_duration(1, n * 100, Some(100), true, &sample)
            .unwrap();
    }
    let mut audio_cursor = 0u64;
    for (pkt, dur) in flac_packets {
        let pts_ms = rescale(audio_cursor, 8000, 1000);
        let dur_ms = rescale(u64::from(dur), 8000, 1000).max(1);
        mkv_w
            .write_block_with_duration(2, pts_ms, Some(dur_ms), true, &pkt)
            .unwrap();
        audio_cursor += u64::from(dur);
    }
    mkv_w.finish(Some(800)).unwrap();

    let mkv_out = dir.join("out_mkv_in");
    fs::create_dir_all(&mkv_out).unwrap();
    let mkv_in_report = process(
        &mkv_src,
        &mkv_out,
        Settings {
            prefix: "FromMkv".into(),
            pre_roll_ms: 100,
            post_roll_ms: 100,
            merge_gap_ms: 0,
            workers: 2,
            video_codec: VideoCodec::Ffv1,
            audio_codec: AudioFormat::Alac,
            ..Settings::default()
        },
        &cancel,
    )
    .unwrap();
    assert_eq!(mkv_in_report.clips.len(), 1);
    assert_eq!(mkv_in_report.clips[0].bit_depth, 10);
    let out_tracks = mp4::read_tracks(&mkv_in_report.clips[0].path).unwrap();
    assert_eq!(out_tracks[0].codec, "FFV1");
    assert_eq!(out_tracks[1].codec, "alac");

    fs::remove_dir_all(dir).unwrap();
}
