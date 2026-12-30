use super::*;
use crate::overrides::{test_env_lock, TestDataDir};
use disc_library::audio_codecs::{flac, PcmTrack};
use publication::Stage;

fn sine(freq: f64, phase: f64, frames: usize) -> Soundtrack {
    Soundtrack::new(
        48000,
        1,
        (0..frames)
            .map(|i| {
                ((std::f64::consts::TAU * i as f64 * freq / 48000.0 + phase).sin() * 0.1) as f32
            })
            .collect(),
    )
}

#[test]
fn calibrated_tone_silence_surround_and_peak_are_deterministic() {
    let running = AtomicBool::new(false);
    let t = sine(1000.0, 0.0, 48000);
    let one = analysis::Program::default()
        .measure(&t, false, false, 1, &running)
        .unwrap();
    let many = analysis::Program::default()
        .measure(&t, false, false, 7, &running)
        .unwrap();
    assert_eq!(many.threads, 7);
    let short = sine(1000.0, 0.0, 3);
    assert_eq!(
        analysis::Program::default()
            .measure(&short, false, false, 7, &running)
            .unwrap()
            .threads,
        7
    );
    assert_eq!(one.loudness(), many.loudness());
    assert!((one.loudness().unwrap() + 23.0).abs() < 0.06);
    assert!((one.peak - 0.1).abs() < 1e-7);
    let inter = sine(12000.0, std::f64::consts::FRAC_PI_4, 2400);
    let plain = analysis::Program::default()
        .measure(&inter, false, false, 1, &running)
        .unwrap();
    let oversampled = analysis::Program::default()
        .measure(&inter, false, true, 3, &running)
        .unwrap();
    assert!(oversampled.peak > plain.peak * 1.3);
    assert_eq!(
        oversampled.peak,
        analysis::Program::default()
            .measure(&inter, false, true, 1, &running)
            .unwrap()
            .peak
    );
    let silence = Soundtrack::new(48000, 2, vec![0.0; 9600]);
    let quiet = analysis::Program::default()
        .measure(&silence, false, false, 3, &running)
        .unwrap();
    assert_eq!(quiet.loudness(), None);
    assert_eq!(gain(-18.0, quiet.loudness()), 0.0);
    let lfe = Soundtrack::new(
        48000,
        6,
        t.samples
            .iter()
            .flat_map(|v| [0., 0., 0., *v, 0., 0.])
            .collect(),
    );
    let trace = analysis::Program::default()
        .measure(&lfe, false, false, 2, &running)
        .unwrap();
    assert_eq!(trace.loudness(), None);
    assert_eq!(trace.peak, one.peak);
}

#[test]
fn playback_uses_tag_not_new_analysis_and_has_an_explicit_bypass() {
    let saved = Tags {
        track_gain_db: Some(6.020599913279624),
        track_peak: Some(0.1),
        ..Default::default()
    };
    let request = json!({"playback_mode":"album","hardware":false});
    let track = sine(1000.0, 0., 4800);
    let p = playback(&track, saved, &request, &AtomicBool::new(false)).unwrap();
    assert_eq!(p["used"], "track");
    assert_eq!(p["multiplier"], 2.0);
    assert!((p["output_peak"].as_f64().unwrap() - 0.2).abs() < 0.0001);
    let p = playback(
        &track,
        saved,
        &json!({"playback_mode":"off","preamp_db":8,"hardware":false}),
        &AtomicBool::new(false),
    )
    .unwrap();
    assert_eq!(p["multiplier"], 1.0);
    let p = playback(&track, Tags::default(), &request, &AtomicBool::new(false)).unwrap();
    assert_eq!(p["used"], "untagged");
}

#[test]
fn cancellation_reaches_the_command_and_preserves_the_destination() {
    let _lock = test_env_lock();
    let tmp = TestDataDir::new("gain-cancel");
    let src = tmp.path.join("source.flac");
    let dest = tmp.path.join("out.flac");
    let track = sine(1000.0, 0.0, 4800);
    let data = flac::encode_flac(&PcmTrack::new(48000, 1, track.samples)).unwrap();
    fs::write(&src, &data).unwrap();
    fs::write(&dest, b"untouched").unwrap();
    let x = json!({"action":"write","source":src,"output":dest,"overwrite":true,"workers":2});
    let flag = AtomicBool::new(true);
    let e = crate::engine_cli::operation_cancellable("replay_gain_tagging", &x.to_string(), &flag)
        .unwrap_err();
    assert!(e.contains("cancel"), "{e}");
    assert_eq!(fs::read(&dest).unwrap(), b"untouched");
    assert_eq!(fs::read(&src).unwrap(), data);
    flag.store(false, Ordering::Release);
    crate::engine_cli::operation_cancellable("replay_gain_tagging", &x.to_string(), &flag).unwrap();
    assert_eq!(
        flac::decode_flac(&fs::read(dest).unwrap()).unwrap(),
        flac::decode_flac(&data).unwrap()
    );
}

#[test]
fn cancelled_stage_and_late_collision_restore_all_prior_outputs() {
    let _lock = test_env_lock();
    let tmp = TestDataDir::new("gain-publication");
    let paths = ["prior", "new", "collision"].map(|s| tmp.path.join(s));
    let cancel = AtomicBool::new(false);
    fs::write(&paths[0], b"original").unwrap();
    let mut stages = Vec::new();
    for path in &paths {
        let stage = Stage::new(path, &[], &stages, true, false).unwrap();
        stage.write(b"replacement", &cancel).unwrap();
        stages.push(stage);
    }
    cancel.store(true, Ordering::Release);
    assert!(publication::commit(&mut stages, &cancel).is_err());
    assert!(!paths[1].exists());
    assert_eq!(fs::read(&paths[0]).unwrap(), b"original");
    cancel.store(false, Ordering::Release);
    fs::write(&paths[2], b"other writer").unwrap();
    assert!(publication::commit(&mut stages, &cancel).is_err());
    drop(stages);
    assert_eq!(fs::read(&paths[0]).unwrap(), b"original");
    assert!(!paths[1].exists());
    assert_eq!(fs::read(&paths[2]).unwrap(), b"other writer");
    assert_eq!(fs::read_dir(&tmp.path).unwrap().count(), 2);
}

#[test]
fn arbitrary_track_splits_preserve_continuous_album_loudness() {
    let running = AtomicBool::new(false);
    for rate in [48000, 44100, 11025] {
        let mut samples = Vec::new();
        for i in 0..rate {
            let phase = std::f64::consts::TAU * i as f64 * 997.0 / rate as f64;
            let level = if (0.382..0.406).contains(&(i as f64 / rate as f64)) {
                0.75
            } else {
                0.025
            };
            samples.push((phase.sin() * level) as f32);
        }
        let whole = Soundtrack::new(rate, 1, samples);
        let reference = analysis::Program::default()
            .measure(&whole, false, false, 1, &running)
            .unwrap();
        let mut album = analysis::Program::default();
        let boundaries = [0, rate / 8, rate * 39 / 100, rate * 43 / 100, rate];
        for pair in boundaries.windows(2) {
            let part = Soundtrack::new(
                rate,
                1,
                whole.samples[pair[0] as usize..pair[1] as usize].to_vec(),
            );
            let track = album.measure(&part, false, false, 3, &running).unwrap();
            let single = analysis::Program::default()
                .measure(&part, false, false, 1, &running)
                .unwrap();
            assert_eq!(track.loudness(), single.loudness());
        }
        let difference = album.loudness().unwrap() - reference.loudness().unwrap();
        assert!(
            difference.abs() < 1e-10,
            "{rate} Hz split changed loudness by {difference} LU"
        );
        assert_eq!(album.peak, reference.peak);
    }
}
