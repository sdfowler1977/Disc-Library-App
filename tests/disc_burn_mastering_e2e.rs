//! Real End-to-End Optical Disc Burn & Mastering tests.
//!
//! Exercises:
//! 1. Pure-Rust ISO 9660 + UDF 2.50 / UDF 1.02 / ISO 9660 image authoring & independent `7z` extraction
//! 2. Multi-session ISO/UDF append preserving Session 1 LBAs + `7z` verification of all sessions
//! 3. DVD-Video (`VIDEO_TS` + chapter menu `VIDEO_TS.VOB` + IFO/BUP + VOB + `.iso`) verified by `title_set`, `--dvd-nav`, and `7z`
//! 4. Blu-ray (`BDMV` + M2TS + MPLS + CLPI + BACKUP + UDF 2.50 `.iso`) verified by `--bdmv-scan` and `7z`
//! 5. Audio CD-DA (`.cue` + raw 44.1 kHz 16-bit stereo `.bin` + CRC-verified `.cdt` CD-Text) from multi-rate WAV inputs
//! 6. Settings persistence across restarts (`burn.*` keys in `studio.json`) and CLI/RPC/GUI parity
//! 7. Strict R5 anti-spoofing and honest non-zero failure on physical `burn_disc` without writable media

use disc_library::disc_mastering::cdda::{CDDA_FRAME_BYTES, CDDA_SAMPLE_RATE};
use disc_library::disc_mastering::dvd_author::{build_mpeg2_es, DvdAspect, DvdAudioCoding};
use disc_library::disc_mastering::iso_udf::{
    append_iso_session, sha256_file, verify_iso_image, write_iso_image, DiscFilesystem,
    ImageInputEntry, ImagePayload, IsoImageSpec, SECTOR_SIZE,
};
use serde_json::{json, Value};
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};

static SEQ: AtomicU64 = AtomicU64::new(0);

struct Scratch {
    dir: PathBuf,
}

impl Scratch {
    fn new(label: &str) -> Self {
        let id = SEQ.fetch_add(1, Ordering::SeqCst);
        let dir = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("target")
            .join("disc-mastering-e2e")
            .join(format!("{label}-{}-{id}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("create scratch dir");
        Self { dir }
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.dir);
    }
}

fn bin_cmd(data: &Path) -> Command {
    let mut c = Command::new(env!("CARGO_BIN_EXE_disc-library"));
    c.env("DISC_LIBRARY_DATA", data);
    c
}

fn cli_json(data: &Path, args: &[&str]) -> Value {
    let out = bin_cmd(data).args(args).output().expect("run disc-library");
    assert!(
        out.status.success(),
        "CLI failed for {args:?}:\nstdout: {}\nstderr: {}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    serde_json::from_slice(&out.stdout).unwrap_or_else(|e| {
        panic!(
            "CLI output not JSON ({e}): {}",
            String::from_utf8_lossy(&out.stdout)
        )
    })
}

fn write_tone_wav(path: &Path, sample_rate: u32, channels: u16, freq_hz: f64, duration_ms: u64) {
    let frames = ((u64::from(sample_rate) * duration_ms) / 1000).max(16) as usize;
    let data_bytes = (frames * usize::from(channels) * 2) as u32;
    let mut buf = Vec::with_capacity(44 + data_bytes as usize);
    buf.extend_from_slice(b"RIFF");
    buf.extend_from_slice(&(36 + data_bytes).to_le_bytes());
    buf.extend_from_slice(b"WAVEfmt ");
    buf.extend_from_slice(&16u32.to_le_bytes());
    buf.extend_from_slice(&1u16.to_le_bytes()); // PCM
    buf.extend_from_slice(&channels.to_le_bytes());
    buf.extend_from_slice(&sample_rate.to_le_bytes());
    buf.extend_from_slice(&(sample_rate * u32::from(channels) * 2).to_le_bytes());
    buf.extend_from_slice(&(channels * 2).to_le_bytes());
    buf.extend_from_slice(&16u16.to_le_bytes());
    buf.extend_from_slice(b"data");
    buf.extend_from_slice(&data_bytes.to_le_bytes());

    for i in 0..frames {
        let t = (i as f64) / f64::from(sample_rate);
        let sample_l = ((2.0 * std::f64::consts::PI * freq_hz * t).sin() * 20_000.0) as i16;
        let sample_r = ((2.0 * std::f64::consts::PI * (freq_hz * 1.25) * t).sin() * 18_000.0) as i16;
        if channels == 1 {
            buf.extend_from_slice(&sample_l.to_le_bytes());
        } else {
            buf.extend_from_slice(&sample_l.to_le_bytes());
            buf.extend_from_slice(&sample_r.to_le_bytes());
        }
    }
    fs::write(path, buf).expect("write wav");
}

fn write_mpeg2_sample(path: &Path) {
    let bytes = build_mpeg2_es(160, 112, DvdAspect::Ratio16x9, 90, 140);
    fs::write(path, bytes).expect("write m2v");
}

/// Independent external verification via `/usr/bin/7z` when available on the host.
fn verify_iso_with_7z(iso_path: &Path, expected_files: &[(&str, &Path)]) {
    let check = Command::new("7z").arg("--help").output();
    if check.is_err() {
        return;
    }
    let extract_dir = iso_path.with_extension("7z_extracted");
    let _ = fs::remove_dir_all(&extract_dir);
    fs::create_dir_all(&extract_dir).unwrap();

    let list_out = Command::new("7z")
        .arg("l")
        .arg(iso_path)
        .output()
        .expect("run 7z l");
    assert!(
        list_out.status.success(),
        "7z l rejected ISO {}:\n{}\n{}",
        iso_path.display(),
        String::from_utf8_lossy(&list_out.stdout),
        String::from_utf8_lossy(&list_out.stderr)
    );

    let ext_out = Command::new("7z")
        .arg("x")
        .arg("-y")
        .arg(format!("-o{}", extract_dir.display()))
        .arg(iso_path)
        .output()
        .expect("run 7z x");
    assert!(
        ext_out.status.success(),
        "7z x failed on ISO {}:\n{}\n{}",
        iso_path.display(),
        String::from_utf8_lossy(&ext_out.stdout),
        String::from_utf8_lossy(&ext_out.stderr)
    );

    for &(rel_path, orig_path) in expected_files {
        let extracted = extract_dir.join(rel_path);
        let candidate = if extracted.is_file() {
            extracted
        } else {
            // ISO 9660 pure images uppercase filenames.
            extract_dir.join(rel_path.to_ascii_uppercase())
        };
        assert!(
            candidate.is_file(),
            "7z extraction did not contain {rel_path} under {} (listing:\n{})",
            extract_dir.display(),
            String::from_utf8_lossy(&list_out.stdout)
        );
        assert_eq!(
            fs::read(&candidate).unwrap(),
            fs::read(orig_path).unwrap(),
            "7z extracted bytes differ for {rel_path}"
        );
    }

    let _ = fs::remove_dir_all(&extract_dir);
}

#[test]
fn iso9660_and_udf250_bridge_images_pass_byte_level_and_7z_extraction() {
    let s = Scratch::new("iso-udf");
    let doc_a = s.dir.join("readme.txt");
    let bin_b = s.dir.join("payload.bin");
    let empty_c = s.dir.join("empty.dat");

    fs::write(&doc_a, b"Optical Archive Master Verification Document\n").unwrap();
    // 70 KiB deterministic binary payload spanning 35 sectors.
    let mut big = Vec::with_capacity(70_000);
    let mut x = 0x9E37_79B9u32;
    for _ in 0..70_000 {
        x = x.wrapping_mul(1664525).wrapping_add(1013904223);
        big.push((x >> 24) as u8);
    }
    fs::write(&bin_b, &big).unwrap();
    fs::write(&empty_c, b"").unwrap();

    for (fs_kind, expect_pvd, expect_nsr) in [
        (DiscFilesystem::Iso9660Udf250, true, Some("NSR03")),
        (DiscFilesystem::Iso9660Udf102, true, Some("NSR02")),
        (DiscFilesystem::Udf250, false, Some("NSR03")),
        (DiscFilesystem::Iso9660, true, None),
    ] {
        let iso_path = s.dir.join(format!("test-{}.iso", fs_kind.as_str()));
        let spec = IsoImageSpec {
            volume_label: "ARCHIVE_MASTER".to_owned(),
            filesystem: fs_kind,
            entries: vec![
                ImageInputEntry {
                    disc_path: "Docs/Readme.txt".to_owned(),
                    payload: ImagePayload::File(doc_a.clone()),
                },
                ImageInputEntry {
                    disc_path: "Data/Nested/Payload.bin".to_owned(),
                    payload: ImagePayload::File(bin_b.clone()),
                },
                ImageInputEntry {
                    disc_path: "Data/Empty.dat".to_owned(),
                    payload: ImagePayload::File(empty_c.clone()),
                },
            ],
            finalize: true,
        };
        let mut stages = Vec::new();
        let receipt = write_iso_image(&spec, &iso_path, &mut |stage, _, _| {
            stages.push(stage.to_owned());
        })
        .expect("author ISO");
        assert!(!stages.is_empty());
        assert_eq!(receipt.file_count, 3);
        assert_eq!(receipt.total_bytes % SECTOR_SIZE as u64, 0);

        let report = verify_iso_image(&iso_path).expect("verify ISO");
        assert!(report.verified);
        assert_eq!(report.has_iso9660_pvd, expect_pvd);
        assert_eq!(report.udf_nsr.as_deref(), expect_nsr);
        assert_eq!(report.image_sha256, receipt.image_sha256);

        if expect_nsr.is_some() {
            assert!(report.has_udf_bea01);
            assert!(report.has_udf_tea01);
            assert!(report.has_udf_avdp);
            assert!(report.has_udf_backup_avdp);
            assert_eq!(
                report.udf_files["Data/Nested/Payload.bin"].2,
                sha256_file(&bin_b).unwrap()
            );
        }
        if expect_pvd {
            assert_eq!(report.iso_volume_label.as_deref(), Some("ARCHIVE_MASTER"));
            assert_eq!(
                report.iso_files["DATA/NESTED/PAYLOAD.BIN"].2,
                sha256_file(&bin_b).unwrap()
            );
        }

        verify_iso_with_7z(
            &iso_path,
            &[
                ("Docs/Readme.txt", &doc_a),
                ("Data/Nested/Payload.bin", &bin_b),
                ("Data/Empty.dat", &empty_c),
            ],
        );
    }
}

#[test]
fn multisession_append_preserves_session1_lbas_and_verifies_all_sessions() {
    let s = Scratch::new("multisession");
    let f1 = s.dir.join("session1.txt");
    let f2 = s.dir.join("session2.txt");
    let f3 = s.dir.join("session2_extra.bin");
    fs::write(&f1, b"Session 1 immutable archive payload\n").unwrap();
    fs::write(&f2, b"Session 2 appended document\n").unwrap();
    fs::write(&f3, vec![0xA5u8; 9000]).unwrap();

    let iso = s.dir.join("multi.iso");
    let r1 = write_iso_image(
        &IsoImageSpec {
            volume_label: "MULTI_ARCHIVE".to_owned(),
            filesystem: DiscFilesystem::Iso9660Udf250,
            entries: vec![ImageInputEntry {
                disc_path: "S1/session1.txt".to_owned(),
                payload: ImagePayload::File(f1.clone()),
            }],
            finalize: false,
        },
        &iso,
        &mut |_, _, _| {},
    )
    .unwrap();
    assert_eq!(r1.session_count, 1);
    assert!(!r1.finalized);
    let orig_lba = r1.files[0].lba;

    let r2 = append_iso_session(
        &iso,
        &[
            ImageInputEntry {
                disc_path: "S2/session2.txt".to_owned(),
                payload: ImagePayload::File(f2.clone()),
            },
            ImageInputEntry {
                disc_path: "S2/extra.bin".to_owned(),
                payload: ImagePayload::File(f3.clone()),
            },
        ],
        None,
        true,
        &mut |_, _, _| {},
    )
    .unwrap();
    assert_eq!(r2.session_count, 2);
    assert!(r2.finalized);
    assert_eq!(r2.file_count, 3);

    // Session 1 file MUST stay at its exact original LBA without relocating!
    let s1_rec = r2
        .files
        .iter()
        .find(|f| f.disc_path == "S1/session1.txt")
        .expect("Session 1 file preserved");
    assert_eq!(s1_rec.lba, orig_lba);

    let report = verify_iso_image(&iso).unwrap();
    assert!(report.verified);
    assert_eq!(report.session_count, 2);
    assert_eq!(report.udf_files.len(), 3);
    assert_eq!(report.udf_files["S1/session1.txt"].0, orig_lba);

    verify_iso_with_7z(
        &iso,
        &[
            ("S1/session1.txt", &f1),
            ("S2/session2.txt", &f2),
            ("S2/extra.bin", &f3),
        ],
    );
}

#[test]
fn dvd_video_authoring_passes_title_set_dvd_nav_and_7z_iso_verification() {
    let s = Scratch::new("dvd-video");
    let data = s.dir.join("data");
    fs::create_dir_all(&data).unwrap();

    let clip = s.dir.join("feature.m2v");
    let audio = s.dir.join("soundtrack.wav");
    write_mpeg2_sample(&clip);
    write_tone_wav(&audio, 48_000, 2, 440.0, 500);

    let dvd_dir = s.dir.join("dvd_out");
    let dvd_iso = s.dir.join("dvd_master.iso");

    let req = json!({
        "source": clip,
        "source_audio": audio,
        "output": dvd_dir,
        "iso_output": dvd_iso,
        "volume_label": "MOVIE_DVD",
        "menu_title": "Feature Disc",
        "aspect": "16:9",
        "audio_language": "en",
        "include_menu": true,
        "chapters": [
            {"start_ms": 0, "title": "Opening"},
            {"start_ms": 1000, "title": "Main Act"},
            {"start_ms": 2000, "title": "Finale"}
        ]
    });
    let res = cli_json(&data, &["--disc-mastering", "author_dvd", &req.to_string()]);
    assert_eq!(res["verified"], true, "{res}");
    assert_eq!(res["aspect"], DvdAspect::Ratio16x9.as_str());
    assert_eq!(res["audio_coding"], DvdAudioCoding::Lpcm48k16.as_str());
    assert_eq!(res["chapters"].as_array().unwrap().len(), 3);
    assert!(dvd_dir.join("VIDEO_TS/VIDEO_TS.IFO").is_file());
    assert!(dvd_dir.join("VIDEO_TS/VIDEO_TS.BUP").is_file());
    assert!(dvd_dir.join("VIDEO_TS/VIDEO_TS.VOB").is_file());
    assert!(dvd_dir.join("VIDEO_TS/VTS_01_0.IFO").is_file());
    assert!(dvd_dir.join("VIDEO_TS/VTS_01_0.BUP").is_file());
    assert!(dvd_dir.join("VIDEO_TS/VTS_01_1.VOB").is_file());
    assert!(dvd_dir.join("AUDIO_TS").is_dir());

    // Cross-verify with the product's own `--dvd-nav` CLI parser!
    let nav = cli_json(&data, &["--dvd-nav", dvd_dir.to_str().unwrap()]);
    assert_eq!(nav["titles"].as_array().unwrap().len(), 1, "{nav}");
    assert_eq!(nav["titles"][0]["chapters"], 3, "{nav}");

    // Cross-verify via `--disc-mastering verify`.
    let ver = cli_json(
        &data,
        &[
            "--disc-mastering",
            "verify",
            &json!({"path": dvd_dir}).to_string(),
        ],
    );
    assert_eq!(ver["verified"], true, "{ver}");
    assert_eq!(ver["bup_matches_ifo"], true);
    assert_eq!(ver["chapter_count"], 3);
    assert_eq!(ver["nav_pack_count"], 3);

    // Cross-verify packaged ISO via 7z extraction.
    verify_iso_with_7z(
        &dvd_iso,
        &[
            ("VIDEO_TS/VIDEO_TS.IFO", &dvd_dir.join("VIDEO_TS/VIDEO_TS.IFO")),
            ("VIDEO_TS/VTS_01_0.IFO", &dvd_dir.join("VIDEO_TS/VTS_01_0.IFO")),
            ("VIDEO_TS/VTS_01_1.VOB", &dvd_dir.join("VIDEO_TS/VTS_01_1.VOB")),
        ],
    );
}

#[test]
fn bluray_bdmv_authoring_passes_bdmv_scan_and_udf250_7z_verification() {
    let s = Scratch::new("bdmv");
    let data = s.dir.join("data");
    fs::create_dir_all(&data).unwrap();

    let clip = s.dir.join("hd_feature.m2v");
    let audio = s.dir.join("hd_audio.wav");
    write_mpeg2_sample(&clip);
    write_tone_wav(&audio, 48_000, 2, 523.25, 400);

    let bd_dir = s.dir.join("bdmv_out");
    let bd_iso = s.dir.join("bdmv_master.iso");

    let req = json!({
        "source": clip,
        "source_audio": audio,
        "output": bd_dir,
        "iso_output": bd_iso,
        "volume_label": "BLURAY_MASTER",
        "disc_title": "Feature Presentation HD",
        "audio_language": "eng",
        "chapters": [
            {"start_ms": 0, "title": "Intro"},
            {"start_ms": 1000, "title": "Middle"},
            {"start_ms": 2000, "title": "Credits"}
        ]
    });
    let res = cli_json(&data, &["--disc-mastering", "author_bdmv", &req.to_string()]);
    assert_eq!(res["verified"], true, "{res}");
    assert_eq!(res["chapters"].as_array().unwrap().len(), 3);
    assert!(res["m2ts_packet_count"].as_u64().unwrap() > 0);
    assert_eq!(res["m2ts_bytes"].as_u64().unwrap() % 192, 0);

    // Cross-verify with the product's own `--bdmv-scan` reader (`src/bdmv_reader.rs`)!
    let scan = cli_json(&data, &["--bdmv-scan", bd_dir.to_str().unwrap()]);
    assert!(
        scan["playlists"].as_array().is_some_and(|p| !p.is_empty()),
        "bdmv_reader must discover our authored playlist: {scan}"
    );
    assert_eq!(scan["playlists"][0]["marks"], 3, "{scan}");
    assert_eq!(scan["clip_infos"][0]["source_packets"], res["m2ts_packet_count"], "{scan}");
    assert_eq!(scan["index"]["top_menu"]["name"], "00001", "{scan}");

    // Cross-verify packaged UDF 2.50 ISO with byte-level verifier & 7z extraction.
    let iso_rep = verify_iso_image(&bd_iso).unwrap();
    assert!(iso_rep.verified);
    assert_eq!(iso_rep.udf_nsr.as_deref(), Some("NSR03"));
    assert_eq!(iso_rep.udf_revision.as_deref(), Some("2.50"));

    verify_iso_with_7z(
        &bd_iso,
        &[
            ("BDMV/index.bdmv", &bd_dir.join("BDMV/index.bdmv")),
            ("BDMV/MovieObject.bdmv", &bd_dir.join("BDMV/MovieObject.bdmv")),
            ("BDMV/PLAYLIST/00000.mpls", &bd_dir.join("BDMV/PLAYLIST/00000.mpls")),
            ("BDMV/CLIPINF/00000.clpi", &bd_dir.join("BDMV/CLIPINF/00000.clpi")),
            ("BDMV/STREAM/00000.m2ts", &bd_dir.join("BDMV/STREAM/00000.m2ts")),
        ],
    );
}

#[test]
fn audio_cdda_mastering_resamples_real_wavs_and_verifies_cue_bin_and_cdtext() {
    let s = Scratch::new("cdda");
    let data = s.dir.join("data");
    fs::create_dir_all(&data).unwrap();

    let tr1 = s.dir.join("track1_48k_mono.wav");
    let tr2 = s.dir.join("track2_44k_stereo.wav");
    let tr3 = s.dir.join("track3_22k_stereo.wav");
    write_tone_wav(&tr1, 48_000, 1, 440.0, 300);
    write_tone_wav(&tr2, CDDA_SAMPLE_RATE, 2, 554.37, 250);
    write_tone_wav(&tr3, 22_050, 2, 659.25, 200);

    let cue_path = s.dir.join("concert.cue");
    let req = json!({
        "album_title": "Evening Concert",
        "album_performer": "Chamber Quartet",
        "catalog": "0123456789012",
        "genre": "Classical",
        "date": "2026",
        "output": cue_path,
        "write_cdtext_binary": true,
        "tracks": [
            {"source": tr1, "title": "Prelude", "performer": "Chamber Quartet", "isrc": "USRC12600001"},
            {"source": tr2, "title": "Adagio", "performer": "Chamber Quartet", "pregap_frames": 75, "isrc": "USRC12600002"},
            {"source": tr3, "title": "Allegro", "performer": "Chamber Quartet", "isrc": "USRC12600003"}
        ]
    });
    let res = cli_json(&data, &["--disc-mastering", "author_cdda", &req.to_string()]);
    assert_eq!(res["verified"], true, "{res}");
    assert_eq!(res["tracks"].as_array().unwrap().len(), 3);
    assert_eq!(res["total_bytes"].as_u64().unwrap() % CDDA_FRAME_BYTES as u64, 0);
    for t in res["tracks"].as_array().unwrap() {
        assert!(
            t["peak_sample"].as_u64().unwrap() > 1000,
            "mastered PCM must carry audible signal, got {t}"
        );
    }

    let cue_text = fs::read_to_string(&cue_path).unwrap();
    assert!(cue_text.contains("CATALOG 0123456789012"));
    assert!(cue_text.contains("CDTEXTFILE \"concert.cdt\""));
    assert!(cue_text.contains("TITLE \"Evening Concert\""));
    assert!(cue_text.contains("TRACK 02 AUDIO"));
    assert!(cue_text.contains("INDEX 00 "));

    let ver = cli_json(
        &data,
        &[
            "--disc-mastering",
            "verify",
            &json!({"path": cue_path}).to_string(),
        ],
    );
    assert_eq!(ver["verified"], true, "{ver}");
    assert_eq!(ver["track_count"], 3);
    assert!(ver["cdt_packs_verified"].as_u64().unwrap() >= 5);
}

#[test]
fn settings_persist_across_restarts_and_r5_rejects_spoofing_and_fake_burns() {
    let s = Scratch::new("persist-r5");
    let data = s.dir.join("data");
    let default_out = s.dir.join("mastering_defaults_out");
    fs::create_dir_all(&data).unwrap();
    fs::create_dir_all(&default_out).unwrap();

    // Persist burn.* settings in studio.json across separate CLI invocations.
    for pair in [
        "burn.write_speed=8",
        "burn.verify_after_burn=true",
        "burn.filesystem=udf250",
        "burn.finalize_disc=false",
        &format!("burn.output_dir={}", default_out.display()),
    ] {
        cli_json(&data, &["--settings-set", pair]);
    }

    // Read back from a fresh process to verify persistence across restarts.
    assert_eq!(cli_json(&data, &["--settings-get", "burn.write_speed"])["value"], 8);
    assert_eq!(cli_json(&data, &["--settings-get", "burn.verify_after_burn"])["value"], true);
    assert_eq!(cli_json(&data, &["--settings-get", "burn.filesystem"])["value"], "udf250");
    assert_eq!(cli_json(&data, &["--settings-get", "burn.finalize_disc"])["value"], false);
    assert_eq!(
        cli_json(&data, &["--settings-get", "burn.output_dir"])["value"],
        default_out.display().to_string()
    );

    // Invalid burn settings must be rejected cleanly.
    for bad in ["burn.filesystem=ntfs", "burn.write_speed=-4"] {
        let out = bin_cmd(&data).args(["--settings-set", bad]).output().unwrap();
        assert!(!out.status.success(), "{bad} should fail");
    }

    // Run master_iso omitting output, filesystem, and finalize_disc -> inherits persisted settings!
    let sample = s.dir.join("notes.txt");
    fs::write(&sample, b"Persisted burn settings check\n").unwrap();
    let res = cli_json(
        &data,
        &[
            "--disc-mastering",
            "master_iso",
            &json!({"source": sample, "volume_label": "PERSIST_VOL"}).to_string(),
        ],
    );
    let expected_iso = default_out.join("PERSIST_VOL.iso");
    assert_eq!(res["output"], expected_iso.display().to_string());
    assert_eq!(res["filesystem"], "udf250");
    assert_eq!(res["finalized"], false);
    assert_eq!(res["verified"], true);
    assert!(expected_iso.is_file());

    // Strict R5 anti-spoofing checks via CLI (non-zero exit + clear error).
    let bogus_txt = s.dir.join("not_media.txt");
    fs::write(&bogus_txt, b"plain text pretending to be media").unwrap();
    for bad_args in [
        vec![
            "--disc-mastering",
            "master_iso",
            r#"{"unknown_option":true}"#,
        ],
        vec!["--disc-mastering", "format_floppy", "{}"],
        vec![
            "--disc-mastering",
            "master_iso",
            &json!({"source": sample, "output": s.dir.join("wrong.dmg")}).to_string(),
        ],
        vec![
            "--disc-mastering",
            "author_cdda",
            &json!({"source": bogus_txt, "output": s.dir.join("bad.cue")}).to_string(),
        ],
        vec![
            "--disc-mastering",
            "author_dvd",
            &json!({"source": bogus_txt, "output": s.dir.join("bad_dvd")}).to_string(),
        ],
        vec![
            "--disc-mastering",
            "author_bdmv",
            &json!({"source": bogus_txt, "output": s.dir.join("bad_bdmv")}).to_string(),
        ],
        // Physical burn without a real writable drive/disc MUST fail cleanly, never fake a receipt.
        vec![
            "--disc-mastering",
            "burn_disc",
            &json!({"image": expected_iso, "device": "/dev/nonexistent-optical-burner"}).to_string(),
        ],
    ] {
        let out = bin_cmd(&data).args(&bad_args).output().unwrap();
        assert!(
            !out.status.success(),
            "R5 violation: {bad_args:?} unexpectedly succeeded: {}",
            String::from_utf8_lossy(&out.stdout)
        );
    }

    // Burner discovery succeeds cleanly on any host (reporting 0 or more real drives).
    let burners = cli_json(&data, &["--disc-mastering", "list_burners"]);
    assert!(burners["burners"].is_array());
}

fn generate_real_mp4_with_ffmpeg(path: &Path, width: u32, height: u32, fps: u32, duration_s: &str, freq_hz: u32) {
    let out = Command::new("ffmpeg")
        .args([
            "-y",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            &format!("testsrc=size={width}x{height}:rate={fps}:duration={duration_s}"),
            "-f",
            "lavfi",
            "-i",
            &format!("sine=frequency={freq_hz}:sample_rate=48000:duration={duration_s}"),
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-g",
            "12",
            "-c:a",
            "aac",
            "-ac",
            "2",
            "-b:a",
            "128k",
            path.to_str().unwrap(),
        ])
        .output()
        .expect("run ffmpeg to generate MP4 fixture");
    assert!(
        out.status.success(),
        "ffmpeg MP4 generation failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
}

fn ffprobe_video_frame_count(path: &Path) -> u64 {
    let out = Command::new("ffprobe")
        .args([
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-count_frames",
            "-show_entries",
            "stream=nb_read_frames",
            "-of",
            "default=nokey=1:noprint_wrappers=1",
            path.to_str().unwrap(),
        ])
        .output()
        .expect("run ffprobe frame count");
    assert!(
        out.status.success(),
        "ffprobe failed on {}: {}",
        path.display(),
        String::from_utf8_lossy(&out.stderr)
    );
    String::from_utf8_lossy(&out.stdout)
        .lines()
        .find_map(|l| l.trim().parse::<u64>().ok())
        .unwrap_or_else(|| {
            panic!(
                "parse nb_read_frames from ffprobe stdout: {:?}",
                String::from_utf8_lossy(&out.stdout)
            )
        })
}

fn decode_s16le_audio_with_ffmpeg(path: &Path) -> Vec<i16> {
    let out = Command::new("ffmpeg")
        .args([
            "-v",
            "error",
            "-xerror",
            "-i",
            path.to_str().unwrap(),
            "-vn",
            "-f",
            "s16le",
            "-acodec",
            "pcm_s16le",
            "pipe:1",
        ])
        .output()
        .expect("run ffmpeg audio decode");
    assert!(
        out.status.success() && out.stderr.is_empty(),
        "ffmpeg -v error -xerror audio decode failed on {}:\nstderr={}",
        path.display(),
        String::from_utf8_lossy(&out.stderr)
    );
    out.stdout
        .chunks_exact(2)
        .map(|c| i16::from_le_bytes([c[0], c[1]]))
        .collect()
}

fn decode_gray_frames_with_ffmpeg(path: &Path, width: usize, height: usize) -> Vec<Vec<u8>> {
    let out = Command::new("ffmpeg")
        .args([
            "-v",
            "error",
            "-xerror",
            "-i",
            path.to_str().unwrap(),
            "-an",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "gray",
            "pipe:1",
        ])
        .output()
        .expect("run ffmpeg video decode");
    assert!(
        out.status.success() && out.stderr.is_empty(),
        "ffmpeg -v error -xerror video decode failed on {}:\nstderr={}",
        path.display(),
        String::from_utf8_lossy(&out.stderr)
    );
    let frame_bytes = width * height;
    assert_eq!(
        out.stdout.len() % frame_bytes,
        0,
        "unexpected gray buffer size {} for {}x{}",
        out.stdout.len(),
        width,
        height
    );
    out.stdout
        .chunks_exact(frame_bytes)
        .map(|c| c.to_vec())
        .collect()
}

#[test]
fn mp4_to_dvd_decodes_real_video_and_audio_with_exact_chapter_start_ms_and_zero_frame_drops() {
    let s = Scratch::new("mp4-to-dvd");
    let data = s.dir.join("data");
    fs::create_dir_all(&data).unwrap();

    let mp4_path = s.dir.join("source_25fps.mp4");
    generate_real_mp4_with_ffmpeg(&mp4_path, 320, 240, 25, "2.0", 440);
    let src_frames = ffprobe_video_frame_count(&mp4_path);
    assert_eq!(src_frames, 50);

    let dvd_dir = s.dir.join("dvd_from_mp4");
    let req = json!({
        "source": mp4_path,
        "output": dvd_dir,
        "volume_label": "MP4_DVD",
        "menu_title": "MP4 Feature",
        "aspect": "16:9",
        "audio_language": "en",
        "include_menu": true,
        "chapters": [
            {"start_ms": 0, "title": "Opening"},
            {"start_ms": 600, "title": "Act Two"},
            {"start_ms": 1320, "title": "Finale"}
        ]
    });
    let res = cli_json(&data, &["--disc-mastering", "author_dvd", &req.to_string()]);
    assert_eq!(res["verified"], true, "{res}");
    assert_eq!(res["audio_coding"], "lpcm", "MP4 AAC audio must never be dropped: {res}");

    let chs = res["chapters"].as_array().expect("chapters array");
    assert_eq!(chs.len(), 3);
    assert_eq!(chs[0]["start_ms"], 0);
    assert_eq!(chs[1]["start_ms"], 600);
    assert_eq!(chs[2]["start_ms"], 1320);

    // Inspect VTS_01_0.IFO PGC cell durations directly via `title_set::VtsIfo::parse`.
    let ifo_bytes = fs::read(dvd_dir.join("VIDEO_TS/VTS_01_0.IFO")).unwrap();
    let vts_ifo = disc_library::title_set::VtsIfo::parse(&ifo_bytes).expect("parse VTS_01_0.IFO");
    let pgc = vts_ifo.pgc(0).expect("PGC 1");
    assert_eq!(pgc.cells().len(), 3);
    assert_eq!(pgc.cells()[0].duration_frames, 15, "600 ms @ 25fps = 15 frames");
    assert_eq!(pgc.cells()[1].duration_frames, 18, "720 ms @ 25fps = 18 frames");
    assert_eq!(pgc.cells()[2].duration_frames, 17, "680 ms @ 25fps = 17 frames");

    let vob_path = dvd_dir.join("VIDEO_TS/VTS_01_1.VOB");
    let vob_frames = ffprobe_video_frame_count(&vob_path);
    assert_eq!(vob_frames, src_frames, "DVD authoring must drop zero video frames");

    let decoded_frames = decode_gray_frames_with_ffmpeg(&vob_path, 320, 240);
    assert_eq!(decoded_frames.len() as u64, src_frames);
    let min_px = *decoded_frames[0].iter().min().unwrap();
    let max_px = *decoded_frames[0].iter().max().unwrap();
    assert!(
        max_px.saturating_sub(min_px) > 120,
        "Decoded DVD video must contain real high-contrast testsrc content, got min={min_px} max={max_px}"
    );
    assert_ne!(
        decoded_frames[0], decoded_frames[25],
        "Decoded DVD video must preserve real temporal motion across frames"
    );

    let pcm_samples = decode_s16le_audio_with_ffmpeg(&vob_path);
    // 2.0s stereo @ 48 kHz = 192,000 i16 samples (allow 1 AAC priming frame tolerance).
    assert!(
        pcm_samples.len() >= 188_000,
        "DVD VOB must carry full decoded stereo audio duration, got {} samples",
        pcm_samples.len()
    );
    let peak = pcm_samples.iter().map(|s| s.unsigned_abs()).max().unwrap_or(0);
    assert!(peak >= 2500, "Decoded DVD audio must carry audible sine signal, got peak={peak}");
}

#[test]
fn mp4_to_bdmv_decodes_real_video_and_audio_with_exact_chapter_start_ms_and_zero_frame_drops() {
    let s = Scratch::new("mp4-to-bdmv");
    let data = s.dir.join("data");
    fs::create_dir_all(&data).unwrap();

    let mp4_path = s.dir.join("source_24fps.mp4");
    generate_real_mp4_with_ffmpeg(&mp4_path, 320, 192, 24, "2.0", 523);
    let src_frames = ffprobe_video_frame_count(&mp4_path);
    assert_eq!(src_frames, 48);

    let bd_dir = s.dir.join("bdmv_from_mp4");
    let req = json!({
        "source": mp4_path,
        "output": bd_dir,
        "volume_label": "MP4_BLURAY",
        "disc_title": "MP4 Blu-ray Feature",
        "audio_language": "eng",
        "chapters": [
            {"start_ms": 0, "title": "Ch 1"},
            {"start_ms": 550, "title": "Ch 2"},
            {"start_ms": 1250, "title": "Ch 3"}
        ]
    });
    let res = cli_json(&data, &["--disc-mastering", "author_bdmv", &req.to_string()]);
    assert_eq!(res["verified"], true, "{res}");
    assert_eq!(res["video_coding"], "h264", "{res}");
    assert_eq!(res["audio_coding"], "lpcm", "MP4 AAC audio must be decoded into BD LPCM: {res}");

    let chs = res["chapters"].as_array().expect("chapters array");
    assert_eq!(chs.len(), 3);
    assert_eq!(chs[0]["start_ms"], 0);
    assert_eq!(chs[1]["start_ms"], 550);
    assert_eq!(chs[2]["start_ms"], 1250);
    assert_eq!(chs[0]["time_45k"], 45_000);
    assert_eq!(chs[1]["time_45k"], 45_000 + 24_750);
    assert_eq!(chs[2]["time_45k"], 45_000 + 56_250);

    // Inspect raw `BDMV/PLAYLIST/00000.mpls` PlayListMark binary section directly.
    let mpls = fs::read(bd_dir.join("BDMV/PLAYLIST/00000.mpls")).unwrap();
    let mark_pos = u32::from_be_bytes(mpls[12..16].try_into().unwrap()) as usize;
    let mark_count = u16::from_be_bytes([mpls[mark_pos + 4], mpls[mark_pos + 5]]) as usize;
    assert_eq!(mark_count, 3);
    let mut mpls_pts = Vec::new();
    for i in 0..mark_count {
        let base = mark_pos + 6 + i * 14;
        let pts_45k = u32::from_be_bytes(mpls[base + 4..base + 8].try_into().unwrap());
        mpls_pts.push(pts_45k);
    }
    assert_eq!(mpls_pts, vec![45_000, 69_750, 101_250]);

    let m2ts_path = bd_dir.join("BDMV/STREAM/00000.m2ts");
    let probe = Command::new("ffprobe")
        .args([
            "-v",
            "error",
            "-show_entries",
            "stream=codec_name,sample_rate,channels",
            "-of",
            "compact",
            m2ts_path.to_str().unwrap(),
        ])
        .output()
        .expect("ffprobe m2ts");
    assert!(probe.status.success());
    let probe_txt = String::from_utf8_lossy(&probe.stdout);
    assert!(probe_txt.contains("codec_name=h264"), "expected h264 in {probe_txt}");
    assert!(probe_txt.contains("codec_name=pcm_bluray"), "expected pcm_bluray in {probe_txt}");
    assert!(probe_txt.contains("sample_rate=48000"), "expected 48000 Hz in {probe_txt}");

    let null_dec = Command::new("ffmpeg")
        .args([
            "-v",
            "error",
            "-xerror",
            "-i",
            m2ts_path.to_str().unwrap(),
            "-f",
            "null",
            "-",
        ])
        .output()
        .expect("ffmpeg -xerror null decode");
    assert!(
        null_dec.status.success() && null_dec.stderr.is_empty(),
        "ffmpeg -v error -xerror failed on 00000.m2ts:\n{}",
        String::from_utf8_lossy(&null_dec.stderr)
    );

    let m2ts_frames = ffprobe_video_frame_count(&m2ts_path);
    assert_eq!(m2ts_frames, src_frames, "BDMV authoring must drop zero video frames");

    let decoded_frames = decode_gray_frames_with_ffmpeg(&m2ts_path, 320, 192);
    assert_eq!(decoded_frames.len() as u64, src_frames);
    let min_px = *decoded_frames[0].iter().min().unwrap();
    let max_px = *decoded_frames[0].iter().max().unwrap();
    assert!(
        max_px.saturating_sub(min_px) > 120,
        "Decoded Blu-ray H.264 video must contain real testsrc content, got min={min_px} max={max_px}"
    );
    assert_ne!(
        decoded_frames[0], decoded_frames[24],
        "Decoded Blu-ray H.264 video must preserve real temporal motion"
    );

    let pcm_samples = decode_s16le_audio_with_ffmpeg(&m2ts_path);
    assert!(
        pcm_samples.len() >= 188_000,
        "Blu-ray M2TS must decode full stereo audio duration, got {} samples",
        pcm_samples.len()
    );
    let peak = pcm_samples.iter().map(|s| s.unsigned_abs()).max().unwrap_or(0);
    assert!(peak >= 2500, "Decoded Blu-ray LPCM audio must carry audible tone, got peak={peak}");
}

#[test]
fn bluray_hdmv_lpcm_wav_and_flac_decode_full_duration_with_zero_ffmpeg_errors() {
    let s = Scratch::new("bd-lpcm-wav-flac");
    let data = s.dir.join("data");
    fs::create_dir_all(&data).unwrap();

    let clip = s.dir.join("video_2p5s.m2v");
    fs::write(&clip, build_mpeg2_es(160, 112, DvdAspect::Ratio16x9, 75, 140)).unwrap();

    let wav_2p5s = s.dir.join("tone_2p5s.wav");
    write_tone_wav(&wav_2p5s, 48_000, 2, 660.0, 2500);

    let flac_2p5s = s.dir.join("tone_2p5s_24bit.flac");
    let flac_enc = Command::new("ffmpeg")
        .args([
            "-y",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=587.33:sample_rate=48000:duration=2.5",
            "-ac",
            "2",
            "-c:a",
            "flac",
            "-sample_fmt",
            "s32",
            flac_2p5s.to_str().unwrap(),
        ])
        .output()
        .expect("encode 24-bit flac");
    assert!(flac_enc.status.success());

    for (label, audio_src) in [("wav", &wav_2p5s), ("flac", &flac_2p5s)] {
        let bd_dir = s.dir.join(format!("bd_{label}"));
        let req = json!({
            "source": clip,
            "source_audio": audio_src,
            "output": bd_dir,
            "volume_label": "BD_LPCM_CERT",
            "disc_title": "HDMV LPCM Full Duration",
            "audio_language": "eng"
        });
        let res = cli_json(&data, &["--disc-mastering", "author_bdmv", &req.to_string()]);
        assert_eq!(res["verified"], true, "{res}");
        assert_eq!(res["audio_coding"], "lpcm", "{res}");

        let m2ts_path = bd_dir.join("BDMV/STREAM/00000.m2ts");
        let pcm = decode_s16le_audio_with_ffmpeg(&m2ts_path);
        // Exact 2.500s @ 48 kHz stereo = 120,000 stereo frames = 240,000 i16 samples!
        assert_eq!(
            pcm.len(),
            240_000,
            "Blu-ray HDMV LPCM ({label}) must decode 100% of full 2.500s duration with zero errors"
        );
        let peak = pcm.iter().map(|v| v.unsigned_abs()).max().unwrap_or(0);
        assert!(peak >= 2500, "Blu-ray HDMV LPCM ({label}) peak too low: {peak}");
    }
}

#[test]
fn flac_to_cdda_mastering_and_atomic_failure_cleanup_leaves_zero_partial_files() {
    let s = Scratch::new("flac-cdda-atomic");
    let data = s.dir.join("data");
    fs::create_dir_all(&data).unwrap();

    let wav1 = s.dir.join("t1.wav");
    let wav2 = s.dir.join("t2.wav");
    write_tone_wav(&wav1, 44_100, 2, 440.0, 400);
    write_tone_wav(&wav2, 48_000, 2, 880.0, 350);

    let flac1 = s.dir.join("track1_16bit.flac");
    let flac2 = s.dir.join("track2_24bit_48k.flac");
    assert!(Command::new("ffmpeg")
        .args(["-y", "-v", "error", "-i", wav1.to_str().unwrap(), "-c:a", "flac", flac1.to_str().unwrap()])
        .status()
        .unwrap()
        .success());
    assert!(Command::new("ffmpeg")
        .args([
            "-y",
            "-v",
            "error",
            "-i",
            wav2.to_str().unwrap(),
            "-c:a",
            "flac",
            "-sample_fmt",
            "s32",
            flac2.to_str().unwrap(),
        ])
        .status()
        .unwrap()
        .success());

    let cue_ok = s.dir.join("flac_album.cue");
    let req_ok = json!({
        "album_title": "Lossless Suite",
        "album_performer": "Studio Trio",
        "output": cue_ok,
        "write_cdtext_binary": true,
        "tracks": [
            {"source": flac1, "title": "Movement I"},
            {"source": flac2, "title": "Movement II", "pregap_frames": 30}
        ]
    });
    let res = cli_json(&data, &["--disc-mastering", "author_cdda", &req_ok.to_string()]);
    assert_eq!(res["verified"], true, "{res}");
    assert_eq!(res["tracks"].as_array().unwrap().len(), 2);
    for t in res["tracks"].as_array().unwrap() {
        assert!(t["peak_sample"].as_u64().unwrap() > 10_000, "{t}");
    }
    assert_eq!(
        cli_json(&data, &["--disc-mastering", "verify", &json!({"path": cue_ok}).to_string()])["verified"],
        true
    );

    // Atomic failure cleanup: Track 1 is valid FLAC, Track 2 is corrupt/truncated FLAC.
    // Must exit non-zero AND leave ZERO .bin/.cue/.cdt/.tmp files in `atomic_dir`!
    let corrupt_flac = s.dir.join("corrupt.flac");
    fs::write(&corrupt_flac, b"fLaC\x00\x00\x00\x22truncated_corrupt_stream").unwrap();
    let atomic_dir = s.dir.join("atomic_clean_dir");
    fs::create_dir_all(&atomic_dir).unwrap();
    let broken_cue = atomic_dir.join("broken_album.cue");
    let bad_req = json!({
        "album_title": "Atomic Rollback",
        "album_performer": "Studio Trio",
        "output": broken_cue,
        "write_cdtext_binary": true,
        "tracks": [
            {"source": flac1, "title": "Valid First Track"},
            {"source": corrupt_flac, "title": "Corrupt Second Track"}
        ]
    });
    let bad_out = bin_cmd(&data)
        .args(["--disc-mastering", "author_cdda", &bad_req.to_string()])
        .output()
        .unwrap();
    assert!(
        !bad_out.status.success(),
        "corrupt FLAC second track must fail cleanly"
    );
    let leftover: Vec<PathBuf> = fs::read_dir(&atomic_dir)
        .unwrap()
        .flatten()
        .map(|e| e.path())
        .collect();
    assert!(
        leftover.is_empty(),
        "Atomic CD-DA staging must leave zero partial or 0-byte files on failure, found: {leftover:?}"
    );
}

#[test]
fn mp3_cd_authoring_and_audio_cd_burn_wired_end_to_end() {
    let s = Scratch::new("mp3-cd-burn-audio");
    let data = s.dir.join("data");
    fs::create_dir_all(&data).unwrap();

    cli_json(&data, &["--settings-set", "burn.mp3_bitrate_kbps=160"]);
    assert_eq!(
        cli_json(&data, &["--settings-get", "burn.mp3_bitrate_kbps"])["value"],
        160
    );

    let wav_track = s.dir.join("song1.wav");
    write_tone_wav(&wav_track, 44_100, 2, 440.0, 500);

    let flac_track = s.dir.join("song2.flac");
    assert!(Command::new("ffmpeg")
        .args([
            "-y",
            "-v",
            "error",
            "-i",
            wav_track.to_str().unwrap(),
            "-c:a",
            "flac",
            flac_track.to_str().unwrap(),
        ])
        .status()
        .unwrap()
        .success());

    let mp3_iso = s.dir.join("roadtrip_mp3.iso");
    let req = json!({
        "album_title": "Roadtrip Collection",
        "album_performer": "Acoustic Duo",
        "volume_label": "ROADTRIP_MP3",
        "genre": "Folk",
        "date": "2026",
        "output": mp3_iso,
        "write_playlist": true,
        "tracks": [
            {"source": wav_track, "title": "Sunrise Highway", "performer": "Acoustic Duo"},
            {"source": flac_track, "title": "Mountain Pass", "performer": "Acoustic Duo"}
        ]
    });
    let res = cli_json(&data, &["--disc-mastering", "author_mp3_cd", &req.to_string()]);
    assert_eq!(res["verified"], true, "{res}");
    assert_eq!(res["bitrate_kbps"], 160, "must inherit burn.mp3_bitrate_kbps: {res}");
    assert_eq!(res["track_count"], 2, "{res}");
    assert_eq!(res["playlist_written"], true, "{res}");

    // Extract ISO with 7z and verify PLAYLIST.M3U + full ffmpeg -v error -xerror MP3 decode!
    let ext_dir = s.dir.join("mp3_iso_extracted");
    fs::create_dir_all(&ext_dir).unwrap();
    let ext = Command::new("7z")
        .arg("x")
        .arg("-y")
        .arg(format!("-o{}", ext_dir.display()))
        .arg(&mp3_iso)
        .output()
        .expect("7z extract MP3 CD ISO");
    assert!(ext.status.success(), "7z failed: {}", String::from_utf8_lossy(&ext.stderr));

    let m3u = fs::read_to_string(ext_dir.join("PLAYLIST.M3U")).expect("read PLAYLIST.M3U");
    assert!(m3u.starts_with("#EXTM3U"), "{m3u}");
    let tracks_arr = res["tracks"].as_array().unwrap();
    for tr in tracks_arr {
        let disc_rel = tr["disc_path"].as_str().unwrap();
        assert!(m3u.contains(disc_rel), "PLAYLIST.M3U missing {disc_rel}:\n{m3u}");
        let mp3_file = ext_dir.join(disc_rel);
        assert!(mp3_file.is_file(), "extracted MP3 missing: {}", mp3_file.display());

        let pcm = decode_s16le_audio_with_ffmpeg(&mp3_file);
        assert!(
            pcm.len() >= 40_000,
            "Decoded MP3 {} too short: {} samples",
            disc_rel,
            pcm.len()
        );
        let peak = pcm.iter().map(|v| v.unsigned_abs()).max().unwrap_or(0);
        assert!(peak > 2000, "Decoded MP3 {} must be audible, peak={peak}", disc_rel);
    }

    // Exercise `burn_audio_cd` (and `burn_disc` auto-routing `.cue`) -> honest refusal on missing drive.
    let cue_path = s.dir.join("burn_test.cue");
    cli_json(
        &data,
        &[
            "--disc-mastering",
            "author_cdda",
            &json!({
                "album_title": "Audio Burn Check",
                "album_performer": "Acoustic Duo",
                "output": cue_path,
                "tracks": [{"source": flac_track, "title": "Track 1"}]
            })
            .to_string(),
        ],
    );
    for action in ["burn_audio_cd", "burn_disc"] {
        let out = bin_cmd(&data)
            .args([
                "--disc-mastering",
                action,
                &json!({"image": cue_path, "device": "/dev/nonexistent-optical-burner"}).to_string(),
            ])
            .output()
            .unwrap();
        assert!(
            !out.status.success(),
            "{action} without hardware must fail honestly"
        );
    }
}

#[test]
fn r5_verification_rejects_constant_grey_video_and_dropped_audio_spoofs() {
    let s = Scratch::new("r5-anti-spoof");
    let data = s.dir.join("data");
    fs::create_dir_all(&data).unwrap();

    // 1. Constant-grey MPEG-2 stream generated by ffmpeg MUST be rejected by both DVD & BDMV verification!
    let flat_grey_m2v = s.dir.join("flat_grey.m2v");
    let enc = Command::new("ffmpeg")
        .args([
            "-y",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "color=c=0x808080:s=128x96:r=25:d=0.24",
            "-c:v",
            "mpeg2video",
            "-pix_fmt",
            "yuv420p",
            "-f",
            "mpeg2video",
            flat_grey_m2v.to_str().unwrap(),
        ])
        .output()
        .expect("generate constant-grey m2v");
    assert!(enc.status.success());

    for (action, out_sub) in [("author_dvd", "bad_grey_dvd"), ("author_bdmv", "bad_grey_bd")] {
        let out = bin_cmd(&data)
            .args([
                "--disc-mastering",
                action,
                &json!({"source": flat_grey_m2v, "output": s.dir.join(out_sub)}).to_string(),
            ])
            .output()
            .unwrap();
        assert!(
            !out.status.success(),
            "R5 violation: {action} must reject synthetic constant-grey video frames"
        );
        let err_txt = format!(
            "{}{}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        );
        assert!(
            err_txt.contains("constant-value luma"),
            "expected constant-value luma refusal from {action}, got: {err_txt}"
        );
    }

    // 2. Dropped-audio spoof: author a real DVD with audio, copy it and replace audio PES (0xBD)
    //    with padding stream (0xBE) in VTS_01_1.VOB -> `verify` must reject dropped audio!
    let real_clip = s.dir.join("real.m2v");
    let real_wav = s.dir.join("real.wav");
    write_mpeg2_sample(&real_clip);
    write_tone_wav(&real_wav, 48_000, 2, 440.0, 400);
    let good_dvd = s.dir.join("good_dvd");
    let good_res = cli_json(
        &data,
        &[
            "--disc-mastering",
            "author_dvd",
            &json!({"source": real_clip, "source_audio": real_wav, "output": good_dvd}).to_string(),
        ],
    );
    assert_eq!(good_res["verified"], true);

    let spoof_dvd = s.dir.join("spoof_dropped_audio_dvd");
    fs::create_dir_all(spoof_dvd.join("VIDEO_TS")).unwrap();
    for entry in fs::read_dir(good_dvd.join("VIDEO_TS")).unwrap().flatten() {
        fs::copy(
            entry.path(),
            spoof_dvd.join("VIDEO_TS").join(entry.file_name()),
        )
        .unwrap();
    }
    let spoof_vob_path = spoof_dvd.join("VIDEO_TS/VTS_01_1.VOB");
    let mut vob_bytes = fs::read(&spoof_vob_path).unwrap();
    for sec in vob_bytes.chunks_exact_mut(SECTOR_SIZE) {
        if sec[14..18] == [0x00, 0x00, 0x01, 0xBD] {
            sec[17] = 0xBE; // padding stream -> drops all audio packs
        }
    }
    fs::write(&spoof_vob_path, &vob_bytes).unwrap();

    let spoof_ver = bin_cmd(&data)
        .args([
            "--disc-mastering",
            "verify",
            &json!({"path": spoof_dvd}).to_string(),
        ])
        .output()
        .unwrap();
    assert!(
        !spoof_ver.status.success(),
        "R5 violation: verify must reject DVD VOB with dropped audio packs"
    );

    // Scoped failure isolation: unrelated subsequent verification of `good_dvd` still succeeds cleanly!
    let still_ok = cli_json(
        &data,
        &[
            "--disc-mastering",
            "verify",
            &json!({"path": good_dvd}).to_string(),
        ],
    );
    assert_eq!(still_ok["verified"], true);
}
