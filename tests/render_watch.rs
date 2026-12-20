use serde_json::{json, Value};
use std::{
    fs,
    path::PathBuf,
    process::Command,
    time::{SystemTime, UNIX_EPOCH},
};

fn command(home: &PathBuf, action: &str, body: Value) -> Value {
    let result = Command::new(env!("CARGO_BIN_EXE_disc-library"))
        .env("DISC_LIBRARY_DATA", home)
        .args(["--render-queue", action, &body.to_string()])
        .output()
        .expect("render command starts");
    assert!(
        result.status.success(),
        "{}",
        String::from_utf8_lossy(&result.stderr)
    );
    serde_json::from_slice(&result.stdout).expect("render response is JSON")
}

#[test]
fn watch_settles_a_wave_and_exposes_queued_work() {
    let stamp = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let home = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("bloat/tmp")
        .join(format!("render-watch-{stamp}"));
    fs::create_dir_all(&home).unwrap();
    let source = home.join("sound.wav");
    let samples: Vec<u8> = (0..48_000)
        .flat_map(|index| {
            let phase = index as f64 * 440.0 * std::f64::consts::TAU / 48_000.0;
            ((phase.sin() * 12000.0) as i16).to_le_bytes()
        })
        .collect();
    let mut wave = Vec::new();
    wave.extend(b"RIFF");
    wave.extend(&(36u32 + samples.len() as u32).to_le_bytes());
    wave.extend(b"WAVEfmt ");
    wave.extend(&16u32.to_le_bytes());
    wave.extend(&1u16.to_le_bytes());
    wave.extend(&1u16.to_le_bytes());
    wave.extend(&48_000u32.to_le_bytes());
    wave.extend(&96_000u32.to_le_bytes());
    wave.extend(&2u16.to_le_bytes());
    wave.extend(&16u16.to_le_bytes());
    wave.extend(b"data");
    wave.extend(&(samples.len() as u32).to_le_bytes());
    wave.extend(samples);
    fs::write(&source, wave).unwrap();
    let result = command(
        &home,
        "watch",
        json!({"directory":home,
        "settle_ms":1,"presets":[{"name":"audio","output_suffix":".master.wav"},
            {"name":"audio","output_suffix":".archive.wav"}]}),
    );
    assert_eq!(result["ids"].as_array().unwrap().len(), 2);
    assert_eq!(result["queue"]["depth"], 2);
    let id = result["ids"][0].as_u64().unwrap();
    let status = command(&home, "status", json!({"id":id}));
    assert_eq!(status["state"], "queued");
    assert_eq!(status["queue"]["queued"], 2);
    let listing = command(&home, "list", json!({}));
    assert_eq!(listing["jobs"].as_array().unwrap().len(), 2);
    let execution = command(&home, "run", json!({"max_attempts":1}));
    assert_eq!(execution["jobs"].as_array().unwrap().len(), 2);
    assert!(execution["jobs"]
        .as_array()
        .unwrap()
        .iter()
        .all(|job| job["state"] == "completed"));
    assert!(home.join("sound.master.wav").exists());
    assert!(home.join("sound.archive.wav").exists());
    let finished = command(&home, "status", json!({"id":id}));
    assert_eq!(finished["progress"], 1.0);
    assert_eq!(finished["queue"]["completed"], 2);
    let repeated = command(
        &home,
        "watch",
        json!({"directory":home,
        "settle_ms":1,"presets":[{"name":"audio","output_suffix":".master.wav"},
            {"name":"audio","output_suffix":".archive.wav"}]}),
    );
    assert!(repeated["ids"].as_array().unwrap().is_empty());
}
