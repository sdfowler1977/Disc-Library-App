//! End to end checks of the tape restoration surface: the VHS calibration
//! and restoration tools, the legacy intake survey and the restoration
//! presets. Every check drives the shipped binary - on the command line, on
//! the operations pipeline and on the served RPC - over fixtures this file
//! builds byte for byte, so the answers of the program are the answers the
//! product gives.

use serde_json::{json, Value};
use std::{
    fs,
    io::{BufRead, BufReader, Read, Write},
    net::{TcpListener, TcpStream},
    path::{Path, PathBuf},
    process::{Child, Command, Stdio},
    time::{Duration, SystemTime, UNIX_EPOCH},
};

/// A fresh directory for one check, inside the work tree.
fn scratch_dir(tag: &str) -> PathBuf {
    let dir = Path::new("bloat/tmp").join(format!(
        "disc-vhs-{}-{}-{}",
        tag,
        std::process::id(),
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    fs::create_dir_all(&dir).unwrap();
    dir
}

fn process(dir: &Path) -> Command {
    let mut command = Command::new(env!("CARGO_BIN_EXE_disc-library"));
    command.env("DISC_LIBRARY_DATA", dir);
    command
}

/// Run the binary and answer with the status, the standard output and the
/// standard error.
fn run(dir: &Path, args: &[&str]) -> (bool, String, String) {
    let output = process(dir).args(args).output().unwrap();
    (
        output.status.success(),
        String::from_utf8_lossy(&output.stdout).into_owned(),
        String::from_utf8_lossy(&output.stderr).into_owned(),
    )
}

/// Run the binary and answer with its standard output as JSON.
fn cli(dir: &Path, args: &[&str]) -> Value {
    let (success, stdout, stderr) = run(dir, args);
    assert!(success, "{args:?}: {stderr}");
    serde_json::from_str(stdout.trim()).unwrap_or_else(|e| panic!("{args:?}: {e}: {stdout}"))
}

/// Run the binary and answer with its standard output as text.
fn cli_text(dir: &Path, args: &[&str]) -> String {
    let (success, stdout, stderr) = run(dir, args);
    assert!(success, "{args:?}: {stderr}");
    stdout
}

struct Server(Child);
impl Drop for Server {
    fn drop(&mut self) {
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}

// ---------------------------------------------------------------------------
// Fixtures. Every byte below is written the way the product's own container
// writer writes it, so the binary reads what the tape engine reads.
// ---------------------------------------------------------------------------

const CONTAINER_MAGIC: [u8; 9] = *b"DISCTAPE1";

/// Deterministic values in 0..1, the same sequence the engine's own tests
/// use, so every fixture is reproducible.
fn noise(index: u64) -> f64 {
    let mut x = index.wrapping_mul(0x9E37_79B9_7F4A_7C15);
    x ^= x >> 31;
    x = x.wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x ^= x >> 27;
    x = x.wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^= x >> 31;
    (x >> 11) as f64 / (1u64 << 53) as f64
}

/// Bars luma with noisy head-switching bands at the top and the bottom, the
/// picture a worn tape carries.
fn banded_luma(width: usize, height: usize, top: usize, bottom: usize, seed: u64) -> Vec<u8> {
    let mut out = vec![0u8; width * height];
    for y in 0..height {
        for x in 0..width {
            let mut value = 128.0;
            if (x / 16) % 2 == 0 {
                value += 30.0;
            }
            out[y * width + x] = value as u8;
        }
    }
    for y in 0..top {
        for x in 0..width {
            out[y * width + x] =
                (noise(seed + y as u64 * width as u64 + x as u64) * 255.0) as u8;
        }
    }
    for y in (height - bottom)..height {
        for x in 0..width {
            out[y * width + x] = (noise(seed + 100_000 + y as u64 * width as u64 + x as u64)
                * 255.0) as u8;
        }
    }
    out
}

/// Neutral chroma planes for a fixture picture.
fn neutral_chroma(width: usize, height: usize) -> (Vec<u8>, Vec<u8>) {
    let cw = width / 2;
    let ch = height / 2;
    (vec![128; cw * ch], vec![128; cw * ch])
}

/// A tape capture container: banded pictures, the given field order and, when
/// `sound_samples` is above zero, one second of hum at the given rate.
fn tape_capture(
    dir: &Path,
    name: &str,
    width: usize,
    height: usize,
    pictures: usize,
    field_order: u32,
    sound_samples: usize,
    rate: u32,
) -> PathBuf {
    let path = dir.join(name);
    let mut out = Vec::new();
    out.extend_from_slice(&CONTAINER_MAGIC);
    out.extend_from_slice(&1u32.to_le_bytes());
    out.extend_from_slice(&(width as u32).to_le_bytes());
    out.extend_from_slice(&(height as u32).to_le_bytes());
    out.extend_from_slice(&field_order.to_le_bytes());
    out.extend_from_slice(&(pictures as u64).to_le_bytes());
    let channels = if sound_samples > 0 { 2u32 } else { 0u32 };
    out.extend_from_slice(&channels.to_le_bytes());
    out.extend_from_slice(&rate.to_le_bytes());
    let sound_frames = sound_samples as u64;
    out.extend_from_slice(&sound_frames.to_le_bytes());
    for index in 0..pictures {
        out.extend_from_slice(&banded_luma(width, height, 6, 6, index as u64 + 1));
        let (cb, cr) = neutral_chroma(width, height);
        out.extend_from_slice(&cb);
        out.extend_from_slice(&cr);
    }
    // A fifty hertz hum with its harmonic and a little noise: the sound the
    // restoration pass measures and cancels.
    for frame in 0..sound_frames as usize {
        let t = frame as f64 / rate as f64;
        let hum =
            0.3 * (2.0 * std::f64::consts::PI * 50.0 * t).sin() + 0.1 * (4.0 * std::f64::consts::PI * 50.0 * t).sin();
        let value = (hum + 0.05 * (noise(frame as u64) - 0.5)).clamp(-1.0, 1.0) as f32;
        out.extend_from_slice(&value.to_le_bytes());
        out.extend_from_slice(&value.to_le_bytes());
    }
    fs::write(&path, out).unwrap();
    path
}

/// One tag of an interleaved file.
fn riff_chunk(kind: &[u8; 4], body: &[u8]) -> Vec<u8> {
    let mut out = kind.to_vec();
    out.extend_from_slice(&(body.len() as u32).to_le_bytes());
    out.extend_from_slice(body);
    if body.len() % 2 == 1 {
        out.push(0);
    }
    out
}

/// A little-endian list of chunks of an interleaved file.
fn riff_list(kind: &[u8; 4], chunks: &[u8]) -> Vec<u8> {
    let mut out = b"LIST".to_vec();
    let size = chunks.len() + 4;
    out.extend_from_slice(&(size as u32).to_le_bytes());
    out.extend_from_slice(kind);
    out.extend_from_slice(chunks);
    if size % 2 == 1 {
        out.push(0);
    }
    out
}

/// One entry of an interleaved file index.
fn riff_index_entry(ckid: &[u8; 4], keyframe: bool, offset: u32, size: u32) -> Vec<u8> {
    let mut out = ckid.to_vec();
    out.extend_from_slice(&(if keyframe { 0x10u32 } else { 0x00u32 }).to_le_bytes());
    out.extend_from_slice(&offset.to_le_bytes());
    out.extend_from_slice(&size.to_le_bytes());
    out
}

/// An interleaved file with one picture stream, one sound stream and a frame
/// index, the way an old capture card writes one.
fn build_avi(rate: u32, scale: u32) -> Vec<u8> {
    let mut avih = Vec::new();
    avih.extend_from_slice(&40_000u32.to_le_bytes());
    avih.extend_from_slice(&0u32.to_le_bytes());
    avih.extend_from_slice(&0u32.to_le_bytes());
    avih.extend_from_slice(&0u32.to_le_bytes());
    // The frame count the file declares, the same two the index carries.
    avih.extend_from_slice(&2u32.to_le_bytes());
    avih.extend_from_slice(&0u32.to_le_bytes());
    avih.extend_from_slice(&2u32.to_le_bytes());
    avih.extend_from_slice(&0u32.to_le_bytes());
    avih.extend_from_slice(&320u32.to_le_bytes());
    avih.extend_from_slice(&240u32.to_le_bytes());
    avih.extend_from_slice(&[0u8; 16]);
    let mut video_strh = b"vids".to_vec();
    video_strh.extend_from_slice(b"MJPG");
    video_strh.extend_from_slice(&0u32.to_le_bytes());
    video_strh.extend_from_slice(&0u16.to_le_bytes());
    video_strh.extend_from_slice(&0u16.to_le_bytes());
    video_strh.extend_from_slice(&0u32.to_le_bytes());
    video_strh.extend_from_slice(&scale.to_le_bytes());
    video_strh.extend_from_slice(&rate.to_le_bytes());
    video_strh.extend_from_slice(&[0u8; 28]);
    let mut video_strf = Vec::new();
    video_strf.extend_from_slice(&40u32.to_le_bytes());
    video_strf.extend_from_slice(&320u32.to_le_bytes());
    video_strf.extend_from_slice(&240u32.to_le_bytes());
    video_strf.extend_from_slice(&1u16.to_le_bytes());
    video_strf.extend_from_slice(&24u16.to_le_bytes());
    video_strf.extend_from_slice(b"MJPG");
    video_strf.extend_from_slice(&[0u8; 20]);
    let mut hdrl = Vec::new();
    hdrl.extend_from_slice(&riff_chunk(b"avih", &avih));
    let mut video_strl = Vec::new();
    video_strl.extend_from_slice(&riff_chunk(b"strh", &video_strh));
    video_strl.extend_from_slice(&riff_chunk(b"strf", &video_strf));
    hdrl.extend_from_slice(&riff_list(b"strl", &video_strl));
    let mut audio_strh = b"auds".to_vec();
    audio_strh.extend_from_slice(b"PCM ");
    audio_strh.extend_from_slice(&0u32.to_le_bytes());
    audio_strh.extend_from_slice(&0u16.to_le_bytes());
    audio_strh.extend_from_slice(&0u16.to_le_bytes());
    audio_strh.extend_from_slice(&0u32.to_le_bytes());
    audio_strh.extend_from_slice(&48_000u32.to_le_bytes());
    audio_strh.extend_from_slice(&1u32.to_le_bytes());
    audio_strh.extend_from_slice(&[0u8; 28]);
    let mut audio_strf = Vec::new();
    audio_strf.extend_from_slice(&1u16.to_le_bytes());
    audio_strf.extend_from_slice(&2u16.to_le_bytes());
    audio_strf.extend_from_slice(&48_000u32.to_le_bytes());
    audio_strf.extend_from_slice(&96_000u32.to_le_bytes());
    audio_strf.extend_from_slice(&4u16.to_le_bytes());
    audio_strf.extend_from_slice(&16u16.to_le_bytes());
    audio_strf.extend_from_slice(&[0u8; 2]);
    let mut audio_strl = Vec::new();
    audio_strl.extend_from_slice(&riff_chunk(b"strh", &audio_strh));
    audio_strl.extend_from_slice(&riff_chunk(b"strf", &audio_strf));
    hdrl.extend_from_slice(&riff_list(b"strl", &audio_strl));
    let mut body = Vec::new();
    body.extend_from_slice(&riff_list(b"hdrl", &hdrl));
    body.extend_from_slice(&riff_list(b"movi", &[]));
    let mut idx = Vec::new();
    idx.extend_from_slice(&riff_index_entry(b"00dc", true, 1000, 100));
    idx.extend_from_slice(&riff_index_entry(b"00dc", false, 1100, 100));
    idx.extend_from_slice(&riff_index_entry(b"01wb", false, 3000, 40));
    body.extend_from_slice(&riff_list(b"idx1", &idx));
    let mut out = b"RIFF".to_vec();
    out.extend_from_slice(&((body.len() + 4) as u32).to_le_bytes());
    out.extend_from_slice(b"AVI ");
    out.extend_from_slice(&body);
    out
}

/// A digital video camera tape: picture, sound and subcode blocks in frame
/// segments, carrying the given timecode.
fn build_dv(frames: u64, timecode: (u8, u8, u8, u8, bool)) -> Vec<u8> {
    let mut out = Vec::new();
    let picture_block = vec![0x96; 80];
    let sound_block = vec![0x76; 80];
    for _ in 0..frames {
        for _ in 0..10 {
            for _ in 0..108 {
                out.extend_from_slice(&picture_block);
            }
            for _ in 0..16 {
                out.extend_from_slice(&sound_block);
            }
            let mut subcode = vec![0x3F; 80];
            subcode[1] = 0x13;
            subcode[4] = if timecode.4 { 0x80 } else { 0x00 };
            subcode[5] = timecode.0;
            subcode[6] = timecode.1;
            subcode[7] = timecode.2;
            subcode[8] = timecode.3;
            out.extend_from_slice(&subcode);
        }
    }
    out
}

// ---------------------------------------------------------------------------
// The checks
// ---------------------------------------------------------------------------

#[test]
fn the_calibration_tool_measures_and_corrects_a_tape_capture() {
    let dir = scratch_dir("calibrate");
    let source = tape_capture(&dir, "tape.disctape", 64, 64, 3, 0, 0, 0);
    let output = dir.join("calibrated.raw");
    let source_text = source.to_str().unwrap();
    let output_text = output.to_str().unwrap();

    // The JSON object the operations pipeline speaks for the capability.
    let report = cli(
        &dir,
        &[
            "--vhs-calibrate",
            &serde_json::to_string(&json!({
                "source": source_text,
                "output": output_text,
            }))
            .unwrap(),
        ],
    );
    assert_eq!(report["source"], source_text);
    assert_eq!(report["output"], output_text);
    assert_eq!(report["width"], 64);
    assert_eq!(report["height"], 64);
    assert_eq!(report["pictures"], 3);
    assert_eq!(report["crop_border"], false);
    // The head-switching band the frames carry is measured and reported.
    assert_eq!(report["border"]["found"], true);
    assert_eq!(report["border"]["bottom_lines"], 6);
    assert!(report["border"]["confidence"].as_f64().unwrap() > 0.5);
    // The levels of the bars content are measured.
    assert!(report["levels"]["black_code"].as_f64().unwrap() > 0.0);
    assert!(report["levels"]["white_code"].as_f64().unwrap() > 0.0);
    assert!(report["levels"]["slope"].as_f64().unwrap() > 0.0);
    assert!(report["levels"]["intercept"].is_number());
    // The chroma measurement answers with its own numbers.
    assert!(report["chroma"]["phase_error_deg"].is_number());
    assert!(report["chroma"]["delay_samples"].is_number());
    // The closed-loop re-measurement answers with the residual the
    // correction left on the corrected pictures: at rounding distance from
    // zero on a converged pass.
    assert_eq!(report["verify"]["pictures"].as_u64(), Some(3));
    assert!(
        report["verify"]["residual_drift"].as_f64().unwrap() < 2.0,
        "{report}"
    );
    assert!(
        report["verify"]["residual_phase_deg"].as_f64().unwrap() < 2.0,
        "{report}"
    );
    assert!(
        report["verify"]["residual_black_code"].as_f64().unwrap() < 2.0,
        "{report}"
    );
    // The written picture is the corrected capture, one raw frame per input.
    let written = fs::read(&output).unwrap();
    assert_eq!(written.len(), 3 * 64 * 64 * 3 / 2);

    // The operation flag of the same capability answers the same way.
    let second = dir.join("calibrated-2.raw");
    let piped = cli(
        &dir,
        &[
            "--vhs-calibration",
            &serde_json::to_string(&json!({
                "source": source_text,
                "output": second.to_str().unwrap(),
                "levels": "full",
                "border": true,
                "chroma": true,
            }))
            .unwrap(),
        ],
    );
    assert_eq!(piped["pictures"], 3);
    assert_eq!(piped["width"], 64);
    assert!(second.is_file());

    // The positional command line the tool documents answers too.
    let positional = dir.join("calibrated-3.raw");
    let summary = cli_text(
        &dir,
        &[
            "--vhs-calibrate",
            source_text,
            positional.to_str().unwrap(),
            "--size",
            "64x64",
        ],
    );
    assert!(
        summary.contains("head switch"),
        "The calibration summary must report the band, got {summary}"
    );
    assert!(
        summary.contains("verify"),
        "The calibration summary must report the verify residual, got {summary}"
    );
    assert_eq!(fs::read(&positional).unwrap().len(), 3 * 64 * 64 * 3 / 2);

    // A size it cannot read is refused with the shape it needs.
    let (success, _, stderr) = run(
        &dir,
        &[
            "--vhs-calibrate",
            source_text,
            dir.join("never.raw").to_str().unwrap(),
            "--size",
            "sixty-four",
        ],
    );
    assert!(!success);
    assert!(
        stderr.contains("WIDTHxHEIGHT"),
        "The size error must name the shape, got {stderr}"
    );
    let (success, _, stderr) = run(
        &dir,
        &[
            "--vhs-calibration",
            &serde_json::to_string(&json!({
                "source": source_text,
                "output": output_text,
                "size": "sixty-four",
            }))
            .unwrap(),
        ],
    );
    assert!(!success);
    assert!(
        stderr.contains("WIDTHxHEIGHT"),
        "The size error must name the shape, got {stderr}"
    );
}

#[test]
fn the_restoration_tool_restores_a_tape_capture() {
    let dir = scratch_dir("restore");
    // 64x48 pictures, top field first, one second of hum at eight kilohertz.
    let source = tape_capture(&dir, "worn.disctape", 64, 48, 3, 2, 8_000, 8_000);
    let output = dir.join("restored.disctape");
    let source_text = source.to_str().unwrap();
    let output_text = output.to_str().unwrap();

    let report = cli(
        &dir,
        &[
            "--vhs-restore",
            &serde_json::to_string(&json!({
                "source": source_text,
                "output": output_text,
                "field_order": "top",
                "deinterlace": "bob",
                "workers": 1,
                "hum": "auto",
            }))
            .unwrap(),
        ],
    );
    assert_eq!(report["source"], source_text);
    assert_eq!(report["output"], output_text);
    assert_eq!(report["width"], 64);
    assert_eq!(report["height"], 48);
    assert_eq!(report["frames"], 3);
    assert_eq!(report["field_order"], "top field first");
    assert_eq!(report["deinterlace"], "bob");
    assert_eq!(report["workers"], 1);
    assert_eq!(report["advisor"]["advised"], false);
    assert_eq!(report["advisor"]["applied"].as_array().unwrap().len(), 0);
    for side in ["before", "after"] {
        for key in [
            "combing",
            "luma_noise",
            "chroma_noise",
            "jitter",
            "tracking_error",
            "head_switch_lines",
            "hum_level",
            "hiss_level",
            "clicks",
            "peak",
        ] {
            let value = report[side][key].as_f64().unwrap_or_else(|| {
                panic!("The {side} metrics must carry {key}, got {report}")
            });
            assert!(value.is_finite(), "The {side} {key} must be finite");
        }
    }
    // The hum the fixture carries is measured before the pass and the pass
    // never leaves the hum worse than it found it.
    let before = report["before"]["hum_level"].as_f64().unwrap();
    let after = report["after"]["hum_level"].as_f64().unwrap();
    assert!(
        after <= before + 0.5,
        "The hum must not grow through restoration: {before} -> {after}"
    );
    // The output is a tape capture of the same pictures.
    assert!(output.is_file());
    let written = fs::read(&output).unwrap();
    assert!(written.starts_with(&CONTAINER_MAGIC));

    // The positional command line the tool documents answers too. The tape
    // capture carries its own field order, and the order it declares is the
    // order the pass reports.
    let positional = dir.join("restored-2.disctape");
    let summary = cli_text(
        &dir,
        &[
            "--vhs-restore",
            source_text,
            positional.to_str().unwrap(),
            "--workers",
            "1",
        ],
    );
    assert!(
        summary.contains("top field first"),
        "The declared field order must be reported, got {summary}"
    );
    assert!(summary.contains("pictures"));
    assert!(positional.is_file());

    // A source it cannot read is refused.
    let (success, _, stderr) = run(
        &dir,
        &[
            "--vhs-restore",
            &serde_json::to_string(&json!({
                "source": dir.join("absent.disctape").to_str().unwrap(),
                "output": output_text,
            }))
            .unwrap(),
        ],
    );
    assert!(!success);
    assert!(!stderr.is_empty());
}

#[test]
fn the_legacy_intake_tool_surveys_tapes_and_interleaved_files() {
    let dir = scratch_dir("intake");
    let dv = dir.join("camera.dv");
    fs::write(&dv, build_dv(2, (1, 2, 3, 4, false))).unwrap();
    let avi = dir.join("card.avi");
    fs::write(&avi, build_avi(30_000, 1_001)).unwrap();
    let dv_text = dv.to_str().unwrap();
    let avi_text = avi.to_str().unwrap();

    // The DV tape: its family, its geometry, its timecode and its frames.
    let survey = cli(&dir, &["--legacy-intake", &json!({"source": dv_text}).to_string()]);
    assert_eq!(survey["sources"], 1);
    let file = &survey["files"][0];
    assert_eq!(file["path"], dv_text);
    assert_eq!(file["survey"]["family"], "dv");
    assert_eq!(file["survey"]["video"]["codec"], "dv");
    assert_eq!(file["survey"]["video"]["width"], 720);
    assert_eq!(file["survey"]["video"]["height"], 480);
    assert_eq!(file["survey"]["video"]["fps"], "30000/1001");
    assert_eq!(file["survey"]["video"]["interlaced"], true);
    assert_eq!(file["survey"]["timecode"]["hours"], 1);
    assert_eq!(file["survey"]["timecode"]["minutes"], 2);
    assert_eq!(file["survey"]["timecode"]["seconds"], 3);
    assert_eq!(file["survey"]["timecode"]["frames"], 4);
    assert_eq!(file["survey"]["timecode"]["drop_frame"], false);
    assert_eq!(file["survey"]["frames"], 2);
    assert_eq!(file["demux"]["family"], "dv");
    assert_eq!(file["demux"]["video_packets"], 2);
    assert_eq!(file["demux"]["video_keyframes"], 2);

    // Both files at once: the interleaved file answers with its own streams.
    let both = cli(
        &dir,
        &[
            "--legacy-intake",
            &json!({"sources": [dv_text, avi_text]}).to_string(),
        ],
    );
    assert_eq!(both["sources"], 2);
    assert_eq!(both["files"][1]["path"], avi_text);
    assert_eq!(both["files"][1]["survey"]["family"], "avi");
    assert_eq!(both["files"][1]["survey"]["video"]["codec"], "mjpeg");
    assert_eq!(both["files"][1]["survey"]["video"]["width"], 320);
    assert_eq!(both["files"][1]["survey"]["video"]["height"], 240);
    assert_eq!(both["files"][1]["survey"]["video"]["fps"], "30000/1001");
    let audio = both["files"][1]["survey"]["audio"].as_array().unwrap();
    assert_eq!(audio.len(), 1);
    assert_eq!(audio[0]["codec"], "pcm");
    assert_eq!(audio[0]["sample_rate"], 48_000);
    assert_eq!(audio[0]["channels"], 2);
    assert_eq!(audio[0]["bits"], 16);
    assert_eq!(both["files"][1]["survey"]["frames"], 2);

    // One unreadable file does not stop the others.
    let mixed = cli(
        &dir,
        &[
            "--legacy-intake",
            &json!({"sources": [dv_text, dir.join("absent.avi").to_str().unwrap()]}).to_string(),
        ],
    );
    assert_eq!(mixed["sources"], 2);
    assert!(mixed["files"][1]["error"].is_string());
    assert_eq!(mixed["files"][0]["survey"]["family"], "dv");

    // The positional command line answers the same survey.
    let positional: Value =
        serde_json::from_str(cli_text(&dir, &["--legacy-intake", dv_text]).trim()).unwrap();
    let entry = &positional["files"][0];
    assert_eq!(entry["path"], dv_text);
    assert_eq!(entry["family"], "dv");
    assert_eq!(entry["video"]["width"], 720);
    assert_eq!(entry["packets"], 2);
}

#[test]
fn the_presets_tool_answers_the_catalog_and_builds_plans() {
    let dir = scratch_dir("presets");

    // The catalog, on the command line and on the operations pipeline.
    let catalog = cli(&dir, &["--presets"]);
    let presets = catalog["presets"].as_array().unwrap();
    assert_eq!(presets.len(), 7);
    assert!(presets.iter().any(|p| p["id"] == "dvd-480-to-1080"));
    assert!(presets.iter().any(|p| p["id"] == "tape-interlaced"));
    assert!(catalog["ai"].is_object());
    let served_catalog = cli(&dir, &["--restore-presets", "{}"]);
    assert_eq!(served_catalog["presets"].as_array().unwrap().len(), 7);

    // One preset of the catalog.
    let one = cli(&dir, &["--presets", "dvd-480-to-1080"]);
    assert_eq!(one["preset"]["id"], "dvd-480-to-1080");
    assert_eq!(one["preset"]["max_height"], 1080);

    // A plan over a source geometry, on the command line and on the
    // operations pipeline; the two answer the same way.
    let plan = cli(&dir, &["--presets", "dvd-480-to-1080", "720", "480", "1080"]);
    assert_eq!(plan["id"], "dvd-480-to-1080");
    assert_eq!(plan["plan"]["sw"], 720);
    assert_eq!(plan["plan"]["sh"], 480);
    assert_eq!(plan["plan"]["oh"], 1080);
    assert!(plan["recipe"].is_object());
    let piped = cli(
        &dir,
        &[
            "--restore-presets",
            &json!({"preset": "dvd-480-to-1080", "width": 720, "height": 480, "target": 1080})
                .to_string(),
        ],
    );
    assert_eq!(piped, plan, "The two shapes must answer the same plan");

    // The automatic plan picks the preset a source geometry calls for.
    let auto = cli(&dir, &["--presets", "--auto", "720", "480"]);
    assert!(auto["plan"]["sw"].is_number());
    assert!(auto["plan"]["sh"].is_number());
    assert!(auto["plan"]["oh"].as_u64().unwrap() >= 480);

    // The preset list of the engine carries the same catalog.
    let list = cli(&dir, &["--preset-list"]);
    assert_eq!(list["count"], 7);
    assert_eq!(list["presets"].as_array().unwrap().len(), 7);

    // A preset the catalog does not carry is refused on both shapes.
    let (success, stdout, _) = run(&dir, &["--presets", "no-such-preset"]);
    assert!(success, "The command line reports the refusal as JSON");
    let refused: Value = serde_json::from_str(stdout.trim()).unwrap();
    assert!(refused["error"].as_str().unwrap().contains("no-such-preset"));
    let (success, _, stderr) = run(
        &dir,
        &[
            "--restore-presets",
            &json!({"preset": "no-such-preset"}).to_string(),
        ],
    );
    assert!(!success);
    assert!(stderr.contains("no-such-preset"));
}

#[test]
fn the_served_operations_answer_what_the_command_line_answers() {
    let dir = scratch_dir("served");
    let dv = dir.join("camera.dv");
    fs::write(&dv, build_dv(2, (1, 2, 3, 4, false))).unwrap();
    let source = tape_capture(&dir, "tape.disctape", 64, 64, 3, 2, 0, 0);
    let dv_text = dv.to_str().unwrap();
    let source_text = source.to_str().unwrap();

    // The server answers only when MCP is enabled in Connections: the tenth
    // row of the settings file carries that switch.
    let mut rows = [""; 11];
    rows[9] = "true";
    fs::write(dir.join("settings"), rows.join("\n")).unwrap();
    let port = TcpListener::bind("127.0.0.1:0")
        .unwrap()
        .local_addr()
        .unwrap()
        .port();
    let mut server = Server(
        process(&dir)
            .args(["--serve", &port.to_string()])
            .stdout(Stdio::piped())
            .spawn()
            .unwrap(),
    );
    let mut endpoint = String::new();
    BufReader::new(server.0.stdout.take().unwrap())
        .read_line(&mut endpoint)
        .unwrap();
    let addr = format!("127.0.0.1:{port}");
    assert_eq!(endpoint.trim(), format!("http://{addr}/mcp"));
    let key = fs::read_to_string(dir.join("harness-v2.key")).unwrap();
    let rpc = |method: &str, params: Value| {
        let body = json!({"jsonrpc":"2.0","id":1,"method":method,"params":params}).to_string();
        let mut stream = TcpStream::connect(&addr).unwrap();
        stream
            .set_read_timeout(Some(Duration::from_secs(120)))
            .unwrap();
        write!(
            stream,
            "POST /mcp HTTP/1.1\r\nHost: {addr}\r\nAuthorization: Bearer {}\r\nContent-Length: {}\r\n\r\n{body}",
            key.trim(),
            body.len()
        )
        .unwrap();
        let mut response = String::new();
        stream.read_to_string(&mut response).unwrap();
        let reply: Value =
            serde_json::from_str(response.split_once("\r\n\r\n").unwrap().1).unwrap();
        reply["result"].clone()
    };

    // The four operations are served as tools.
    let tools = rpc("tools/list", json!({}));
    let names: Vec<&str> = tools["tools"]
        .as_array()
        .unwrap()
        .iter()
        .filter_map(|tool| tool["name"].as_str())
        .collect();
    for name in ["vhs_calibration", "vhs_restore", "legacy_intake", "restore_presets"] {
        assert!(names.contains(&name), "The bridge serves no {name} tool");
    }

    let call = |name: &str, args: Value| rpc("tools/call", json!({"name": name, "arguments": args}));

    // The intake survey answers over the RPC the way it answers on the line.
    let intake = call(
        "legacy_intake",
        json!({"input": json!({"source": dv_text}).to_string()}),
    );
    assert_eq!(intake["isError"], false, "{intake}");
    assert_eq!(intake["structuredContent"]["sources"], 1);
    assert_eq!(intake["structuredContent"]["files"][0]["survey"]["family"], "dv");
    assert_eq!(intake["structuredContent"]["files"][0]["demux"]["video_packets"], 2);

    // The preset catalog answers over the RPC the way it answers on the line.
    let served_catalog = call("restore_presets", json!({"input": "{}"}));
    assert_eq!(served_catalog["isError"], false, "{served_catalog}");
    let line_catalog = cli(&dir, &["--presets"]);
    assert_eq!(
        served_catalog["structuredContent"], line_catalog,
        "The served catalog must answer the way the line answers"
    );

    // The calibration measures and writes over the RPC.
    let calibrated = dir.join("served-calibrated.raw");
    let calibration = call(
        "vhs_calibration",
        json!({"input": json!({
            "source": source_text,
            "output": calibrated.to_str().unwrap(),
        })
        .to_string()}),
    );
    assert_eq!(calibration["isError"], false, "{calibration}");
    assert_eq!(calibration["structuredContent"]["pictures"], 3);
    assert_eq!(calibration["structuredContent"]["border"]["found"], true);
    assert_eq!(
        fs::read(&calibrated).unwrap().len(),
        3 * 64 * 64 * 3 / 2
    );

    // The restoration pass answers over the RPC the way it answers on the line.
    let restored = dir.join("served-restored.disctape");
    let restoration = call(
        "vhs_restore",
        json!({"input": json!({
            "source": source_text,
            "output": restored.to_str().unwrap(),
            "workers": 1,
        })
        .to_string()}),
    );
    assert_eq!(restoration["isError"], false, "{restoration}");
    assert_eq!(restoration["structuredContent"]["frames"], 3);
    assert!(restoration["structuredContent"]["after"].is_object());
    assert!(restored.is_file());

    drop(server);
}