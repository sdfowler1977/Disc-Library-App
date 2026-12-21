//! End-to-end ownership tests for the audio loudness, mastering and routing
//! workflows. Every assertion runs the shipped binary over real WAV files
//! through the CLI and the --serve RPC; there are no mocks and no external
//! programs beyond the binary under test itself.

use serde_json::{json, Value};
use std::{
    fs,
    io::{BufRead, BufReader, Read, Write},
    net::{TcpListener, TcpStream},
    path::{Path, PathBuf},
    process::{Child, Command, Stdio},
    time::{SystemTime, UNIX_EPOCH},
};

fn scratch(name: &str) -> PathBuf {
    let dir = Path::new("bloat/tmp").join(format!(
        "disc-audio-{name}-{}-{}",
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

fn cli(dir: &Path, args: &[&str]) -> Value {
    let output = process(dir).args(args).output().unwrap();
    assert!(
        output.status.success(),
        "{args:?}: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    serde_json::from_slice(&output.stdout).unwrap()
}

fn cli_error(dir: &Path, args: &[&str]) -> String {
    let output = process(dir).args(args).output().unwrap();
    assert!(!output.status.success(), "{args:?} unexpectedly succeeded");
    String::from_utf8_lossy(&output.stderr).into_owned()
}

/// One real WAV file: a sine at the given amplitude, interleaved, 16-bit PCM.
fn tone(path: &Path, rate: u32, channels: u16, seconds: u32, frequency: f64, amplitude: f32) {
    let frames = (rate * seconds) as usize;
    let samples: Vec<i16> = (0..frames)
        .flat_map(|i| {
            let v = (2.0 * std::f64::consts::PI * frequency * i as f64 / rate as f64).sin()
                * f64::from(amplitude);
            vec![(v * i16::MAX as f64) as i16; channels as usize]
        })
        .collect();
    write_wav(path, rate, channels, &samples);
}

fn write_wav(path: &Path, rate: u32, channels: u16, samples: &[i16]) {
    let bytes = (samples.len() * 2) as u32;
    let mut data = Vec::with_capacity(bytes as usize + 44);
    data.extend_from_slice(b"RIFF");
    data.extend_from_slice(&(bytes + 36).to_le_bytes());
    data.extend_from_slice(b"WAVEfmt ");
    data.extend_from_slice(&16u32.to_le_bytes());
    data.extend_from_slice(&1u16.to_le_bytes());
    data.extend_from_slice(&channels.to_le_bytes());
    data.extend_from_slice(&rate.to_le_bytes());
    data.extend_from_slice(&(rate * u32::from(channels) * 2).to_le_bytes());
    data.extend_from_slice(&(u16::from(channels) * 2).to_le_bytes());
    data.extend_from_slice(&16u16.to_le_bytes());
    data.extend_from_slice(b"data");
    data.extend_from_slice(&bytes.to_le_bytes());
    for s in samples {
        data.extend_from_slice(&s.to_le_bytes());
    }
    fs::write(path, data).unwrap();
}

/// The fmt chunk of a WAV file: (channels, sample rate).
fn wav_fmt(path: &Path) -> (u16, u32) {
    let bytes = fs::read(path).unwrap();
    assert!(bytes.starts_with(b"RIFF") && &bytes[8..12] == b"WAVE");
    let mut at = 12;
    while at + 8 <= bytes.len() {
        let kind = &bytes[at..at + 4];
        let length = u32::from_le_bytes(bytes[at + 4..at + 8].try_into().unwrap()) as usize;
        at += 8;
        assert!(at + length <= bytes.len());
        if kind == b"fmt " {
            return (
                u16::from_le_bytes(bytes[at + 2..at + 4].try_into().unwrap()),
                u32::from_le_bytes(bytes[at + 4..at + 8].try_into().unwrap()),
            );
        }
        at += length + length % 2;
    }
    panic!("no fmt chunk in {}", path.display());
}

/// The float samples of a WAV data chunk.
fn wav_samples(path: &Path) -> Vec<f32> {
    let bytes = fs::read(path).unwrap();
    assert!(bytes.starts_with(b"RIFF") && &bytes[8..12] == b"WAVE");
    let mut at = 12;
    while at + 8 <= bytes.len() {
        let kind = &bytes[at..at + 4];
        let length = u32::from_le_bytes(bytes[at + 4..at + 8].try_into().unwrap()) as usize;
        at += 8;
        assert!(at + length <= bytes.len());
        if kind == b"data" {
            return bytes[at..at + length]
                .chunks_exact(4)
                .map(|s| f32::from_le_bytes(s.try_into().unwrap()))
                .collect();
        }
        at += length + length % 2;
    }
    panic!("no data chunk in {}", path.display())
}

/// A WAV file carries signal and stays under the loudness ceiling.
fn assert_audio(path: &Path, ceiling_db: f64) {
    let samples = wav_samples(path);
    assert!(!samples.is_empty(), "{} holds no samples", path.display());
    let ceiling = 10f64.powf(ceiling_db / 20.0) as f32 + 1e-4;
    assert!(
        samples.iter().any(|s| s.abs() > 0.001),
        "{} is silent",
        path.display()
    );
    assert!(
        samples.iter().all(|s| s.abs() <= ceiling),
        "{} passes the {ceiling_db} dB ceiling",
        path.display()
    );
}

struct Server(Child);
impl Drop for Server {
    fn drop(&mut self) {
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}

/// The --serve endpoint of a running server over one data directory.
struct Endpoint {
    addr: String,
    key: String,
    _server: Server,
}

fn serve(dir: &Path) -> Endpoint {
    // The headless server answers only when MCP is enabled in the connections.
    fs::write(
        dir.join("settings"),
        ["", "", "", "", "", "", "", "", "", "true", ""].join("\n"),
    )
    .unwrap();
    let port = TcpListener::bind("127.0.0.1:0")
        .unwrap()
        .local_addr()
        .unwrap()
        .port();
    let mut server = Server(
        process(dir)
            .args(["--serve", &port.to_string()])
            .stdout(Stdio::piped())
            .spawn()
            .unwrap(),
    );
    let mut endpoint_line = String::new();
    BufReader::new(server.0.stdout.take().unwrap())
        .read_line(&mut endpoint_line)
        .unwrap();
    let addr = format!("127.0.0.1:{port}");
    assert_eq!(endpoint_line.trim(), format!("http://{addr}/mcp"));
    let key = fs::read_to_string(dir.join("harness-v2.key")).unwrap();
    Endpoint {
        addr,
        key,
        _server: server,
    }
}

impl Endpoint {
    fn rpc(&self, method: &str, params: Value) -> Value {
        let body = json!({"jsonrpc":"2.0","id":1,"method":method,"params":params}).to_string();
        let mut stream = TcpStream::connect(&self.addr).unwrap();
        stream
            .set_read_timeout(Some(Duration::from_secs(120)))
            .unwrap();
        write!(
            stream,
            "POST /mcp HTTP/1.1\r\nHost: {}\r\nAuthorization: Bearer {}\r\nContent-Length: {}\r\n\r\n{body}",
            self.addr,
            self.key.trim(),
            body.len()
        )
        .unwrap();
        let mut response = String::new();
        stream.read_to_string(&mut response).unwrap();
        let reply: Value =
            serde_json::from_str(response.split_once("\r\n\r\n").unwrap().1).unwrap();
        reply["result"].clone()
    }

    fn call(&self, name: &str, args: Value) -> Value {
        self.rpc("tools/call", json!({"name":name,"arguments":args}))
    }
}

use std::time::Duration;

#[test]
fn audio_loudness_normalizes_a_quiet_soundtrack_and_holds_the_ceiling() {
    let dir = scratch("loudness");
    let source = dir.join("quiet.wav");
    tone(&source, 48_000, 2, 3, 440.0, 0.05);
    let output = dir.join("loud.wav");
    let result = cli(
        &dir,
        &[
            "--audio-loudness",
            &json!({"source": source, "output": output, "target_lufs": -23.0, "ceiling_db": -1.0})
                .to_string(),
        ],
    );
    assert!(result["frames"].as_u64().unwrap_or(0) > 0, "{result}");
    assert_eq!(result["channels"], 2);
    assert_eq!(result["sample_rate"], 48_000);
    let detail = &result["detail"];
    let measured = detail["measured_lufs"].as_f64().expect("measured loudness");
    assert!(
        measured < -23.0,
        "the quiet source must sit below the target: {detail}"
    );
    assert!(
        (detail["applied_gain_db"].as_f64().unwrap() - (-23.0 - measured)).abs() < 1e-9,
        "the gain must be the distance to the target: {detail}"
    );
    let output_lufs = detail["output_lufs"].as_f64().expect("output loudness");
    assert!(
        (output_lufs + 23.0).abs() <= 1.0,
        "the dialogue chain must land near the target: {detail}"
    );
    assert!(
        detail["true_peak_after_dbtp"].as_f64().unwrap() <= -1.0 + 0.6,
        "the limiter must hold the ceiling: {detail}"
    );
    assert_eq!(detail["dialogue"], true);
    assert_eq!(detail["limited"], true);
    // The written file keeps the source geometry, carries signal and holds
    // the ceiling.
    assert_eq!(wav_fmt(&output), (2, 48_000));
    assert_audio(&output, -0.4);

    // A limiter timing below zero is refused before any file is written.
    let err = cli_error(
        &dir,
        &[
            "--audio-loudness",
            &json!({"source": source, "output": dir.join("bad-timing.wav"), "attack_ms": 0.0})
                .to_string(),
        ],
    );
    assert!(
        err.contains("Limiter timing must be positive"),
        "{err}"
    );
    assert!(!dir.join("bad-timing.wav").exists());

    // A non-numeric target is refused too.
    let err = cli_error(
        &dir,
        &[
            "--audio-loudness",
            &json!({"source": source, "output": dir.join("bad-target.wav"), "target_lufs": "loud"})
                .to_string(),
        ],
    );
    assert!(err.contains("Invalid target_lufs"), "{err}");
    fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn audio_mastering_folds_arrangements_and_normalizes_to_the_target() {
    let dir = scratch("mastering");
    let source = dir.join("loud-stereo.wav");
    tone(&source, 48_000, 2, 3, 440.0, 0.3);
    let mono = cli(
        &dir,
        &[
            "--audio-mastering",
            &json!({
                "source": source,
                "output": dir.join("mono.wav"),
                "target_lufs": -16.0,
                "arrangement": "mono",
                "low_frequency": "to_front",
                "cleanup": true
            })
            .to_string(),
        ],
    );
    assert_eq!(mono["channels"], 1);
    assert_eq!(wav_fmt(&dir.join("mono.wav")), (1, 48_000));
    let detail = &mono["detail"];
    let measured = detail["measured_lufs"].as_f64().expect("measured loudness");
    assert!(
        measured > -16.0,
        "the loud source must sit above the target: {detail}"
    );
    let output_lufs = detail["output_lufs"].as_f64().expect("output loudness");
    assert!(
        (output_lufs + 16.0).abs() <= 1.0,
        "mastering must land near the target: {detail}"
    );
    assert!(
        detail["true_peak_after_dbtp"].as_f64().unwrap() <= -1.0 + 0.6,
        "the true-peak limiter must hold the ceiling: {detail}"
    );
    assert_eq!(detail["arrangement"], "mono");
    assert_eq!(detail["low_frequency"], "to_front");
    assert_eq!(detail["cleanup"], true);
    assert_audio(&dir.join("mono.wav"), -0.4);

    // A 5.1 fold widens the file to six channels; a 7.1 fold to eight.
    let five = cli(
        &dir,
        &[
            "--audio-mastering",
            &json!({
                "source": source,
                "output": dir.join("five.wav"),
                "target_lufs": -16.0,
                "arrangement": "surround_five",
                "low_frequency": "drop",
                "cleanup": false
            })
            .to_string(),
        ],
    );
    assert_eq!(five["channels"], 6);
    assert_eq!(wav_fmt(&dir.join("five.wav")).0, 6);
    assert_eq!(five["detail"]["arrangement"], "surround_five");
    let seven = cli(
        &dir,
        &[
            "--audio-mastering",
            &json!({
                "source": source,
                "output": dir.join("seven.wav"),
                "target_lufs": -23.0,
                "arrangement": "surround_seven",
                "low_frequency": "to_surround"
            })
            .to_string(),
        ],
    );
    assert_eq!(seven["channels"], 8);
    assert_eq!(seven["detail"]["arrangement"], "surround_seven");
    assert_eq!(seven["detail"]["low_frequency"], "to_surround");

    // Unknown names are refused before any file is written.
    let err = cli_error(
        &dir,
        &[
            "--audio-mastering",
            &json!({"source": source, "output": dir.join("bad-arrangement.wav"), "arrangement": "octophonic"})
                .to_string(),
        ],
    );
    assert!(err.contains("Unknown arrangement octophonic"), "{err}");
    assert!(!dir.join("bad-arrangement.wav").exists());
    let err = cli_error(
        &dir,
        &[
            "--audio-mastering",
            &json!({"source": source, "output": dir.join("bad-routing.wav"), "low_frequency": "keep"})
                .to_string(),
        ],
    );
    assert!(err.contains("Unknown low_frequency keep"), "{err}");
    fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn audio_route_mixes_sources_onto_buses_and_writes_every_stem() {
    let dir = scratch("route");
    let drums = dir.join("drums.wav");
    tone(&drums, 48_000, 2, 2, 220.0, 0.25);
    let voice = dir.join("voice.wav");
    tone(&voice, 48_000, 2, 3, 660.0, 0.2);

    let result = cli(
        &dir,
        &[
            "--audio-route",
            &json!({
                "sources": [{"source": drums, "bus": 0}, {"source": voice, "bus": 1}],
                "buses": [{"name": "drums", "channels": 2}, {"name": "voice", "channels": 2}],
                "output": dir.join("program.wav")
            })
            .to_string(),
        ],
    );
    let detail = &result["detail"];
    assert_eq!(detail["source_count"], 2);
    assert_eq!(detail["bus_count"], 2);
    assert_eq!(result["channels"], 2);
    let buses = detail["buses"].as_array().unwrap();
    assert_eq!(buses.len(), 2);
    assert_eq!(buses[0]["name"], "drums");
    assert_eq!(buses[1]["name"], "voice");
    // Both stems carry the padded length of the desk and real signal.
    for bus in buses {
        let stem = PathBuf::from(bus["output"].as_str().unwrap());
        assert!(stem.is_file(), "{}", stem.display());
        assert_eq!(bus["frames"].as_u64().unwrap(), 3 * 48_000);
        assert_eq!(bus["channels"], 2);
        assert!(
            wav_samples(&stem).iter().any(|s| s.abs() > 0.001),
            "{} is silent",
            stem.display()
        );
    }
    // The program is the sum of the output buses: audible stereo under the
    // mix ceiling.
    assert_eq!(wav_fmt(&dir.join("program.wav")), (2, 48_000));
    assert_audio(&dir.join("program.wav"), 0.0);

    // A muted source leaves its stem silent and the program exactly equal to
    // the unmuted bus.
    let muted = cli(
        &dir,
        &[
            "--audio-route",
            &json!({
                "sources": [{"source": drums, "bus": 0}, {"source": voice, "bus": 1, "mute": true}],
                "buses": [{"name": "drums2", "channels": 2}, {"name": "voice2", "channels": 2}],
                "output": dir.join("program-muted.wav"),
                "stems_dir": dir.join("muted-stems")
            })
            .to_string(),
        ],
    );
    let muted_buses = muted["detail"]["buses"].as_array().unwrap();
    let voice_stem = PathBuf::from(muted_buses[1]["output"].as_str().unwrap());
    assert!(
        wav_samples(&voice_stem).iter().all(|s| *s == 0.0),
        "the muted stem must be silent"
    );
    let program = wav_samples(&dir.join("program-muted.wav"));
    let unmuted = wav_samples(&dir.join("muted-stems/drums2.wav"));
    assert_eq!(program.len(), unmuted.len());
    for (a, b) in program.iter().zip(&unmuted) {
        assert!((a - b).abs() < 1e-6, "the program must equal the unmuted bus");
    }

    // A monitor-only desk has no program to write and says so.
    let err = cli_error(
        &dir,
        &[
            "--audio-route",
            &json!({
                "sources": [{"source": drums}],
                "buses": [{"name": "pmm", "destination": "monitor"}],
                "output": dir.join("no-output.wav")
            })
            .to_string(),
        ],
    );
    assert!(err.contains("at least one output bus"), "{err}");
    assert!(!dir.join("no-output.wav").exists());

    // A mixed desk writes the monitor stem beside the program stem and keeps
    // the program on the output bus only.
    let mixed = cli(
        &dir,
        &[
            "--audio-route",
            &json!({
                "sources": [
                    {"source": drums, "bus": 0},
                    {"source": voice, "bus": 1, "gain_db": 6.0, "pan": -1.0}
                ],
                "buses": [{"name": "pmm", "destination": "monitor"}, {"name": "prog", "channels": 2}],
                "output": dir.join("mixed.wav"),
                "stems_dir": dir.join("mixed")
            })
            .to_string(),
        ],
    );
    assert_eq!(mixed["detail"]["bus_count"], 2);
    assert!(dir.join("mixed/pmm.wav").is_file());
    assert!(dir.join("mixed/prog.wav").is_file());
    assert_eq!(wav_fmt(&dir.join("mixed.wav")).0, 2);

    // Refusals that happen before any file is written.
    let err = cli_error(
        &dir,
        &[
            "--audio-route",
            &json!({"sources": [{"source": drums}]})
                .to_string(),
        ],
    );
    assert!(err.contains("Missing output"), "{err}");
    let other_rate = dir.join("other-rate.wav");
    tone(&other_rate, 44_100, 2, 1, 440.0, 0.2);
    let err = cli_error(
        &dir,
        &[
            "--audio-route",
            &json!({
                "sources": [{"source": drums}, {"source": other_rate}],
                "output": dir.join("rate-mismatch.wav")
            })
            .to_string(),
        ],
    );
    assert!(err.contains("different sample rate"), "{err}");
    let err = cli_error(
        &dir,
        &[
            "--audio-route",
            &json!({
                "sources": [{"source": drums, "bus": 2}],
                "buses": [{"name": "one"}],
                "output": dir.join("missing-bus.wav")
            })
            .to_string(),
        ],
    );
    assert!(err.contains("missing bus 2"), "{err}");
    fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn served_operations_reproduce_the_cli_results_byte_for_byte() {
    let dir = scratch("rpc");
    let source = dir.join("tone.wav");
    tone(&source, 48_000, 2, 2, 440.0, 0.1);
    let endpoint = serve(&dir);
    let tools = endpoint.rpc("tools/list", json!({}));
    for name in ["audio_loudness", "audio_mastering", "audio_route"] {
        assert!(
            tools["tools"]
                .as_array()
                .unwrap()
                .iter()
                .any(|t| t["name"] == name),
            "{name} is missing from tools/list"
        );
    }
    for (name, input) in [
        (
            "audio_loudness",
            json!({"source": source, "output": dir.join("loud.wav"), "target_lufs": -23.0}),
        ),
        (
            "audio_mastering",
            json!({"source": source, "output": dir.join("mastered.wav"), "target_lufs": -16.0, "arrangement": "mono"}),
        ),
        (
            "audio_route",
            json!({
                "sources": [{"source": source}],
                "buses": [{"name": "master"}],
                "output": dir.join("route.wav")
            }),
        ),
    ] {
        let served_path = dir.join(format!("{name}-served.wav"));
        let mut served_input = input.clone();
        served_input["output"] = json!(served_path);
        let served = endpoint.call(name, json!({"input": served_input.to_string()}));
        assert_eq!(served["isError"], false, "{name}: {served}");
        let expected = cli(
            &dir,
            &[&format!("--{}", name.replace('_', "-")), &input.to_string()],
        );
        assert!(
            expected["frames"].as_u64().unwrap_or(0) > 0,
            "{name}: {expected}"
        );
        let served_output = &served["structuredContent"];
        let written = PathBuf::from(served_output["output"].as_str().unwrap());
        assert_media(&written);
        assert_eq!(
            fs::read(&written).unwrap(),
            fs::read(&served_path).unwrap(),
            "{name}"
        );
        let mut expected = expected.clone();
        expected["output"] = json!(served_path);
        assert_eq!(served_output, &expected, "{name}: {served}");
    }
    fs::remove_dir_all(&dir).unwrap();
}

/// A WAV file carries a data chunk with nonzero float samples.
fn assert_media(path: &Path) {
    let bytes = fs::read(path).unwrap();
    assert!(bytes.starts_with(b"RIFF") && &bytes[8..12] == b"WAVE");
    let samples = wav_samples(path);
    assert!(
        !samples.is_empty() && samples.iter().any(|s| s.abs() > 0.0),
        "{} holds no signal",
        path.display()
    );
}