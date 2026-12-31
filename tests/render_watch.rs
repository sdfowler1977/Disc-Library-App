use serde_json::{json, Value};
use std::{
    fs,
    io::{BufRead, BufReader, Read, Write},
    path::PathBuf,
    process::{Command, Stdio},
    sync::mpsc,
    thread,
    time::{Duration, SystemTime, UNIX_EPOCH},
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
fn watch_rejects_invalid_profiles_before_entering_service() {
    let stamp = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let home = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("bloat/tmp")
        .join(format!("render-invalid-{stamp}"));
    fs::create_dir_all(&home).unwrap();
    for request in [
        json!({"directory":home.clone(),"workers":0,"presets":[{"name":"audio","output_suffix":".wav"}]}),
        json!({"directory":home.clone(),"workers":1,"presets":[{"name":"video","output_suffix":".mkv"}]}),
    ] {
        let mut child = Command::new(env!("CARGO_BIN_EXE_disc-library"))
            .env("DISC_LIBRARY_DATA", &home)
            .args(["--render-queue", "watch_start", &request.to_string()])
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
            .unwrap();
        let deadline = std::time::Instant::now() + Duration::from_secs(3);
        loop {
            if let Some(status) = child.try_wait().unwrap() {
                assert!(
                    !status.success(),
                    "invalid watch request unexpectedly started"
                );
                break;
            }
            if std::time::Instant::now() >= deadline {
                let _ = child.kill();
                let _ = child.wait();
                panic!("invalid watch request entered the service");
            }
            thread::sleep(Duration::from_millis(20));
        }
    }
}

#[test]
fn live_watch_renders_a_file_arriving_after_start_and_stops() {
    let stamp = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let home = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("bloat/tmp")
        .join(format!("render-live-{stamp}"));
    fs::create_dir_all(&home).unwrap();
    let directory = home.join("incoming");
    fs::create_dir_all(&directory).unwrap();
    let request = json!({"directory":directory,"settle_ms":50,"poll_ms":50,
        "workers":2,"max_attempts":1,"presets":[
            {"name":"audio","output_suffix":".master.wav"},
            {"name":"audio","output_suffix":".archive.wav"}]});
    let mut child = Command::new(env!("CARGO_BIN_EXE_disc-library"))
        .env("DISC_LIBRARY_DATA", &home)
        .args(["--render-queue", "watch_start", &request.to_string()])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("watch process starts");
    let stderr_drain = child.stderr.take().map(|mut pipe| {
        thread::spawn(move || {
            let mut drained = Vec::new();
            let _ = pipe.read_to_end(&mut drained);
            drained
        })
    });
    let stdout = child.stdout.take().unwrap();
    let (sender, receiver) = mpsc::channel();
    thread::spawn(move || {
        for line in BufReader::new(stdout).lines().map_while(Result::ok) {
            if let Ok(value) = serde_json::from_str::<Value>(&line) {
                let _ = sender.send(value);
            }
        }
    });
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
    fs::write(directory.join("sound.wav"), wave).unwrap();
    let output = directory.join("sound.master.wav");
    let second = directory.join("sound.archive.wav");
    let deadline = std::time::Instant::now() + Duration::from_secs(20);
    let mut observed = false;
    while std::time::Instant::now() < deadline {
        if let Ok(status) = receiver.recv_timeout(Duration::from_millis(500)) {
            if status["queue"]["completed"].as_u64().unwrap_or(0) == 2
                && output.is_file()
                && second.is_file()
            {
                observed = true;
                break;
            }
        }
    }
    child.stdin.as_mut().unwrap().write_all(b"stop\n").unwrap();
    let status = child.wait().unwrap();
    let stderr = stderr_drain
        .and_then(|handle| handle.join().ok())
        .unwrap_or_default();
    assert!(status.success(), "{}", String::from_utf8_lossy(&stderr));
    assert!(observed, "watch did not render a settled arriving source");
    assert!(fs::metadata(output).unwrap().len() > 44);
    assert!(fs::metadata(second).unwrap().len() > 44);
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
    assert!(
        result["queue"]["eta_ms"].is_null(),
        "cold queue has no duration estimate"
    );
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
    fs::copy(&source, home.join("fresh.wav")).unwrap();
    let measured = command(
        &home,
        "watch",
        json!({"directory":home,
        "settle_ms":1,"workers":2,
        "presets":[{"name":"audio","output_suffix":".master.wav"},
            {"name":"audio","output_suffix":".archive.wav"}]}),
    );
    assert_eq!(measured["ids"].as_array().unwrap().len(), 2);
    assert!(
        measured["queue"]["eta_ms"].as_u64().unwrap_or(0) > 0,
        "measured queued work must have a nonzero ETA: {measured}"
    );
    let measured_status = command(
        &home,
        "status",
        json!({"id":measured["ids"][0],"workers":2}),
    );
    assert_eq!(
        measured_status["queue"]["eta_ms"],
        measured["queue"]["eta_ms"]
    );
    let _ = command(&home, "run", json!({"max_attempts":1}));
    let repeated = command(
        &home,
        "watch",
        json!({"directory":home,
        "settle_ms":1,"presets":[{"name":"audio","output_suffix":".master.wav"},
            {"name":"audio","output_suffix":".archive.wav"}]}),
    );
    assert!(repeated["ids"].as_array().unwrap().is_empty());
}
