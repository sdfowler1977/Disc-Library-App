//! Run the shipping CLI in an empty data folder, including a scoped failure.
use serde_json::Value;
use std::{fs, path::Path, process::Command};

#[test]
fn guided_cli_discovers_a_tape_and_keeps_quality_independent_of_resources() {
    let data = disc_library::overrides::TestDataDir::new("guided-cli");
    let intake = data.path.join("intake");
    fs::create_dir(&intake).unwrap();
    let run = |args: &[&str]| {
        Command::new(env!("CARGO_BIN_EXE_disc-library"))
            .env("DISC_LIBRARY_DATA", &data.path)
            .args(args)
            .output()
            .unwrap()
    };
    let call = |args: &[&str]| -> Value {
        let result = run(args);
        assert!(
            result.status.success(),
            "{args:?} {}",
            String::from_utf8_lossy(&result.stderr)
        );
        serde_json::from_slice(&result.stdout).unwrap()
    };
    let settings = call(&["--settings-describe"]);
    for suffix in ["grab", "crop", "start", "levels", "upscale", "calculate"] {
        let key = format!("capture.auto_{suffix}");
        let descriptor = settings
            .as_array()
            .unwrap()
            .iter()
            .find(|v| v["key"] == key)
            .unwrap();
        assert_eq!(descriptor["value"], true);
        assert_eq!(
            descriptor["modes"],
            serde_json::json!(["standard", "professional"])
        );
    }
    assert!(
        !run(&["--guided", "digitize", "--source", "missing.disctape"])
            .status
            .success()
    );
    call(&["--settings-set", "capture.auto_upscale=false"]);
    // The tape is an interlaced luma staircase with stereo sound and a DC offset.
    let mut bytes = b"DISCTAPE1".to_vec();
    for n in [1u32, 64, 48, 2] {
        bytes.extend(n.to_le_bytes());
    }
    bytes.extend(3u64.to_le_bytes());
    bytes.extend(2u32.to_le_bytes());
    bytes.extend(48000u32.to_le_bytes());
    bytes.extend(4800u64.to_le_bytes());
    for frame in 0..3 {
        bytes.extend(
            (0..64 * 48).map(|i| (40 + (i % 64 + frame + (i / 64) % 2 * 4) % 64 * 3) as u8),
        );
        bytes.extend([128u8; 64 * 48 / 2]);
    }
    for i in 0..9600 {
        bytes.extend(((i as f32 * 0.08).sin() * 0.25 + 0.02).to_le_bytes());
    }
    let path = intake.join("Library.disctape");
    fs::write(&path, &bytes).unwrap();
    fs::write(
        data.path.join("settings"),
        format!("\n1080\nfalse\nfalse\ntrue\nfalse\n{}\n", intake.display()),
    )
    .unwrap();
    let mut outputs = Vec::new();
    for mode in ["standard", "performance", "yolo"] {
        let saved = call(&["--guided", "digitize", "--memory-budget-mode", mode]);
        assert_eq!(saved["frames"], 3);
        assert_eq!(saved["width"], 64);
        assert_eq!(saved["audio_tracks"], 1);
        assert_eq!(saved["time_base_corrected"], true);
        assert_eq!(saved["sound_cleaned"], true);
        let file = Path::new(saved["output"].as_str().unwrap());
        let content = fs::read(file).unwrap();
        assert!(content.windows(4).any(|c| c == b"mdat"));
        assert!(content.windows(4).any(|c| c == b"moov"));
        assert!(!outputs.contains(&file.to_owned()));
        outputs.push(file.to_owned());
    }
    assert_eq!(fs::read(path).unwrap(), bytes);
    let video = |p: &Path| {
        let bytes = fs::read(p).unwrap();
        let start = bytes.windows(4).position(|c| c == b"mdat").unwrap();
        let atom = start - 4;
        let size = u32::from_be_bytes(bytes[atom..start].try_into().unwrap());
        let end = match size {
            0 => bytes.len(),
            1 => {
                atom + u64::from_be_bytes(bytes[start + 4..start + 12].try_into().unwrap()) as usize
            }
            n => atom + n as usize,
        };
        assert!(end > start + 4);
        bytes[start + 4..end].to_vec()
    };
    assert_eq!(video(&outputs[0]), video(&outputs[1]));
    assert_eq!(video(&outputs[1]), video(&outputs[2]));

    // Feed the real archive back through the command-line Studio recorder.
    // Its own soundtrack and movement release the start detector.
    let live_dir = data.path.join("playback");
    let recording = call(&[
        "--guided",
        "record",
        "--source",
        outputs[0].to_str().unwrap(),
        "--directory",
        live_dir.to_str().unwrap(),
        "--duration-ms",
        "3000",
    ]);
    assert!(recording["frames"].as_u64().unwrap() > 0, "{recording}");
    let movie = Path::new(recording["output"].as_str().unwrap());
    assert_eq!(movie.parent(), Some(live_dir.as_path()));
    let content = fs::read(movie).unwrap();
    for atom in [b"vide", b"soun", b"mdat", b"moov"] {
        assert!(content.windows(4).any(|chunk| chunk == atom), "{atom:?}");
    }
}
