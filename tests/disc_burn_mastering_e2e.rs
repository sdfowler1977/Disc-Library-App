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
    let bytes = build_mpeg2_es(160, 112, DvdAspect::Ratio16x9, 6, 140);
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
