use super::*;
use crate::media_pipeline::{analysis, mp4};
use std::fs::{self, File};
use std::sync::Arc;
use std::time::{Duration, Instant};

fn frame(n: u64, level: u8, amplitude: f64) -> Picture {
    Picture {
        start: n * 100,
        end: (n + 1) * 100,
        y: vec![level; 96 * 64],
        u: vec![128; 48 * 32],
        v: vec![128; 48 * 32],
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
            .measure(&first, None, &settings, 1000, &schedule)
            .hot
    );
    let second = frame(1, 50, 0.5);
    assert!(
        !detector
            .measure(&second, Some(&first), &settings, 1000, &schedule)
            .hot
    );
    let third = frame(2, 50, 0.59);
    assert!(
        !detector
            .measure(&third, Some(&second), &settings, 1000, &schedule)
            .hot
    );
    let sensitive = Settings {
        sensitivity: 0.95,
        ..settings
    };
    assert!(
        detector
            .measure(&third, Some(&second), &sensitive, 1000, &schedule)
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
