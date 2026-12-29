//! The tests of the English soundtrack repair.
//!
//! The repair is the one place where a finished film is given a new
//! soundtrack, so it is checked here that the repair runs inside this
//! process and never starts an outside program.

use super::*;
use std::path::{Path, PathBuf};

/// A finished film with the Dolby track it was delivered with.
///
/// The English track the disc holds is returned beside it, so the repair can
/// be run against the pair.
fn repair_fixture(dir: &Path) -> (PathBuf, Vec<u8>) {
    let original = dir.join("movie.mp4");

    // A short Dolby Digital track: one frame, repeated to the length of a
    // track that is worth reading.
    let track = |role| {
        let stream = crate::media_pipeline::ac3::generate_ac3_stream(1, role);
        let mut track = Vec::new();
        for _ in 0..32 {
            track.extend_from_slice(&stream);
        }
        track
    };
    let rejected = track(crate::media_pipeline::ac3::Ac3Role::Main);
    let english = track(crate::media_pipeline::ac3::Ac3Role::Commentary);

    // A finished film: a picture track and the Dolby track it was delivered
    // with.
    let mut encoder = crate::media_pipeline::h264::RealH264Encoder::with_config(
        crate::media_pipeline::h264::H264EncoderConfig::new(64, 32, 25, 400),
    );
    let mut writer = crate::media_pipeline::mp4::Mp4Writer::create(
        &original,
        64,
        32,
        25,
        &crate::media_pipeline::MediaTags::default(),
        &[],
    )
    .unwrap();
    writer.set_video_config(encoder.avcc_record());
    let audio = writer.add_audio(crate::media_pipeline::mp4::AudioTrackSpec::ac3(
        "Original Dolby Digital",
        *b"eng",
        48_000,
        2,
    ));
    for index in 0..3usize {
        let luma = vec![64u8; 64 * 32];
        let chroma = vec![128u8; 64 * 32 / 4];
        let (sample, _) = encoder.encode_yuv420p(
            &crate::media_pipeline::compute::ComputeTopology::discover(
                crate::media_pipeline::types::MemoryPolicy::Standard,
                false,
            ),
            &luma,
            &chroma,
            &chroma,
            index as u64 * 40_000,
            index == 0,
        );
        writer
            .write_video_sample(&sample.avcc_sample, sample.keyframe)
            .unwrap();
    }
    for index in 0..32usize {
        writer.set_audio_frame_samples(audio, 1536);
        writer
            .write_audio_sample(audio, &rejected[index * 768..(index + 1) * 768])
            .unwrap();
    }
    writer.finish().unwrap();
    (original, english)
}

/// Run a repair against a finished film and the English track.
fn repair_once(dir: &Path, original: &Path) -> (Job, Record, PathBuf) {
    let delivered = crate::media_pipeline::analysis::audio_track_digests(original).unwrap();
    let mut proof = serde_json::json!({
        "name": "A film",
        "audio_ms": 32 * 32,
        "video_ms": 120,
        "audio_hash": delivered[0],
    });
    let selection = serde_json::json!({"start_ms": [0]});
    let mut j = Job::default();
    let (tx, _rx) = std::sync::mpsc::channel();
    let out = j
        .sound_remux(&tx, dir, original, &mut proof, &selection)
        .unwrap();
    (j, proof, out)
}

#[test]
fn repair_swap_rollback_and_backup() {
    let dir = std::env::temp_dir().join(id());
    fs::create_dir(&dir).unwrap();
    let (src, tmp, bak, r) = (dir.join("a"), dir.join("b"), dir.join("c"), dir.join("r"));
    fs::write(&src, "before").unwrap();
    assert!(swap_sound(&src, &tmp, &bak, &r, &Record::Null).is_err());
    assert_eq!(fs::read(&src).unwrap(), b"before");
    fs::write(&tmp, "after").unwrap();
    assert!(swap_sound(
        &src,
        &tmp,
        &bak,
        &dir.join("missing/receipt"),
        &Record::Null
    )
    .is_err());
    assert_eq!(fs::read(&src).unwrap(), b"before");
    swap_sound(&src, &tmp, &bak, &r, &Record::Null).unwrap();
    assert_eq!(fs::read(&src).unwrap(), b"after");
    assert_eq!(fs::read(&bak).unwrap(), b"before");
    fs::remove_dir_all(dir).unwrap();
}
#[test]
fn repair_english_packet_copy() {
    let dir = std::env::temp_dir().join(id());
    fs::create_dir(&dir).unwrap();
    let (original, english) = repair_fixture(&dir);

    // The English track the disc holds, carried across unchanged.
    fs::write(dir.join("english.ac3"), &english).unwrap();

    let (mut j, proof, out) = repair_once(&dir, &original);
    assert!(file_count(&out) > 0);

    // The repaired file keeps the picture and carries the English track.
    let tracks = crate::media_pipeline::mp4::read_tracks(&out).unwrap();
    assert_eq!(tracks.len(), 2);
    assert!(tracks[0].is_video());
    assert!(tracks[1].is_ac3);
    let repaired = crate::media_pipeline::analysis::audio_track_digests(&out).unwrap();
    assert_eq!(
        repaired[0],
        format!(
            "SHA256={}",
            crate::net::digest(&dir.join("english.ac3")).unwrap()
        )
    );

    // The proof holds the new track and the picture that was left alone.
    assert_eq!(proof["audio_hash"], repaired[0]);
    assert_eq!(
        proof["video_sha"],
        crate::media_pipeline::analysis::video_track_digest(&original).unwrap()
    );

    // A second repair of the same film is refused, because the track that
    // was rejected is now the one the proof holds.
    let (tx, _rx) = std::sync::mpsc::channel();
    let mut again = proof.clone();
    assert!(j
        .sound_remux(
            &tx,
            &dir,
            &original,
            &mut again,
            &serde_json::json!({"start_ms": [0]})
        )
        .is_err());
    fs::remove_dir_all(dir).unwrap();
}

/// Write a program that leaves a mark when it starts.
///
/// The mark is what proves that the repair never reached for an outside
/// program: the decoy stands in for every external media tool at once.
fn write_decoy(path: &Path, mark: &Path) {
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let script = format!("#!/bin/sh\nprintf started > '{}'\nexit 1\n", mark.display());
        std::fs::write(path, script).expect("decoy");
        let mut permissions = std::fs::metadata(path).expect("metadata").permissions();
        permissions.set_mode(0o755);
        std::fs::set_permissions(path, permissions).expect("permissions");
    }
    #[cfg(windows)]
    {
        let script = format!(
            "@echo off\r\necho started > \"{}\"\r\nexit /b 1\r\n",
            mark.display()
        );
        std::fs::write(path.with_extension("bat"), script).expect("decoy");
    }
    #[cfg(not(any(unix, windows)))]
    {
        let _ = (path, mark);
    }
}

/// Repair inside this process, with a decoy program in front of it.
///
/// The test that drives this one runs the same code in a child process, so
/// the path the child sees holds the decoy and nothing else.
#[test]
#[ignore]
fn the_repair_runs_inside_the_process() {
    let dir = std::env::temp_dir().join(id());
    fs::create_dir(&dir).unwrap();
    let mark = std::env::var_os("DISC_REPAIR_MARK")
        .map(PathBuf::from)
        .unwrap_or_else(|| dir.join("started"));
    let (original, english) = repair_fixture(&dir);
    fs::write(dir.join("english.ac3"), &english).unwrap();
    let (_, _, out) = repair_once(&dir, &original);
    assert!(file_count(&out) > 0);
    assert!(!mark.exists(), "an external media program was started");
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn the_repair_never_starts_an_external_media_program() {
    let dir = std::env::temp_dir().join(id());
    fs::create_dir(&dir).unwrap();
    let mark = dir.join("started");
    let decoy = dir.join("ffmpeg");
    for name in ["ffmpeg", "ffprobe", "avconv", "handbrakecli"] {
        write_decoy(&dir.join(name), &mark);
    }

    // The work runs in a child process, so the decoy is only ever on the
    // path of that child. The engine setting points at the decoy as well,
    // so a repair that reached for the engine would find it.
    let exe = std::env::current_exe().expect("test binary");
    let path = std::env::var("PATH").unwrap_or_default();
    let status = Command::new(exe)
        .args([
            "--exact",
            "queue::english_repair_tests::the_repair_runs_inside_the_process",
            "--ignored",
            "--nocapture",
        ])
        .env("DISC_REPAIR_MARK", &mark)
        .env("DISC_FFMPEG", &decoy)
        .env(
            "PATH",
            format!("{}{}{}", dir.display(), std::path::MAIN_SEPARATOR, path),
        )
        .status()
        .expect("child");
    assert!(status.success(), "the repair did not finish");
    assert!(
        !mark.exists(),
        "the repair started an external media program"
    );
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn the_repair_holds_no_way_to_start_a_program() {
    // The file of the repair is read at compile time, so this check cannot
    // be fooled by a program that is added to it later.
    let source = include_str!("english_repair.rs");
    for needle in ["Command", "std::process", "process::Command", "CommandExt"] {
        assert!(
            !source.contains(needle),
            "the repair can start a program: {needle}"
        );
    }
}

#[test]
#[ignore]
fn check_saved_sound_editions() {
    let Some(root) = std::env::var_os("DISC_SOUND_RECEIPTS") else {
        return;
    };
    let mut count = 0;
    for file in fs::read_dir(root).unwrap().flatten() {
        let old = record(&file.path()).unwrap()["queen"]["selection"].clone();
        let Some(fixture) = (match old["disc"].as_str().unwrap_or("") {
            "DEXTER_SEASON_1_DISC_1" => Some("DISC_SHARED_EXIT"),
            "DEXTER_SEASON_1_DISC_2" => Some("DISC_DISC_TWO"),
            "FROSTY_THE_SNOWMAN" => Some("DISC_FROST_EDITION"),
            _ => None,
        }) else {
            continue;
        };
        let path = PathBuf::from(std::env::var_os(fixture).unwrap());
        let (all, _) = crate::playback::title_inventory(&path).unwrap();
        let pick = sound_selection(&all, &old).unwrap();
        assert_eq!(pick["language"], "eng");
        let mut bad = old.clone();
        bad["sectors"] = 0.into();
        assert!(sound_selection(&all, &bad).is_err());
        count += 1;
    }
    assert_eq!(count, 4);
}

#[test]
fn stale_sound_request_detects_missing_job_or_mp4() {
    let dir = std::env::temp_dir().join(format!("stale-repair-{}", id()));
    let cache = dir.join("cache");
    fs::create_dir_all(&cache).unwrap();
    let req = serde_json::json!({"job": "12345-1", "program": 0, "identity": "disc-A"});
    assert!(stale_sound_request_in(&cache, &req));
    let job_dir = cache.join("12345-1");
    fs::create_dir_all(&job_dir).unwrap();
    assert!(stale_sound_request_in(&cache, &req));
    let mp4 = dir.join("movie.mp4");
    fs::write(&mp4, b"mp4").unwrap();
    let drv = r"D:\";
    let mut j = Job::new(PathBuf::from(drv), None);
    j.phase = "Saved".into();
    j.saved = mp4.clone();
    save(
        &job_dir.join("job"),
        &format!("Movie\nLABEL\n{drv}\n\n{}\nSaved\n\n0\n", mp4.display()),
    )
    .unwrap();
    assert!(!stale_sound_request_in(&cache, &req));
    fs::remove_file(&mp4).unwrap();
    assert!(stale_sound_request_in(&cache, &req));
    fs::remove_dir_all(dir).unwrap();
}
