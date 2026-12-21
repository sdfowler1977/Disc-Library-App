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

/// Build an interleaved `PcmTrack` sine tone with explicit language and name.
fn pcm_tone(
    rate: u32,
    channels: usize,
    seconds: u32,
    frequency: f64,
    amplitude: f32,
    language: [u8; 3],
    name: &str,
) -> disc_library::audio_codecs::PcmTrack {
    let frames = (rate * seconds) as usize;
    let mut samples = Vec::with_capacity(frames * channels);
    for i in 0..frames {
        let v = ((2.0 * std::f64::consts::PI * frequency * i as f64 / f64::from(rate)).sin()
            * f64::from(amplitude)) as f32;
        for ch in 0..channels {
            let scale = if ch % 2 == 0 { 1.0 } else { 0.92 };
            samples.push(v * scale);
        }
    }
    disc_library::audio_codecs::PcmTrack {
        sample_rate: rate,
        channels,
        samples,
        language,
        name: name.to_owned(),
    }
}

/// Verify the genuine container/codec magic signature and parser check for
/// every supported output extension (R5 anti-spoofing).
fn assert_real_format_signature(path: &Path) {
    use disc_library::audio_codecs::{aiff, flac, mpeg_audio, ogg, opus};
    use disc_library::media_organizer::{probe_magic, MediaSignature};
    let bytes = fs::read(path).unwrap_or_else(|e| panic!("cannot read {}: {e}", path.display()));
    assert!(!bytes.is_empty(), "{} is empty", path.display());
    let ext = path
        .extension()
        .and_then(|e| e.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    let sig = probe_magic(&bytes);
    match ext.as_str() {
        "wav" => assert_eq!(sig, Some(MediaSignature::Wave), "{}", path.display()),
        "flac" => {
            assert_eq!(sig, Some(MediaSignature::Flac), "{}", path.display());
            flac::verify_flac(&bytes).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
        }
        "alac" => {
            assert_eq!(sig, Some(MediaSignature::IsoBaseMedia), "{}", path.display());
            assert!(
                bytes.windows(4).any(|w| w == b"alac"),
                "{}: missing alac sample entry",
                path.display()
            );
        }
        "m4a" | "mp4" => {
            assert_eq!(sig, Some(MediaSignature::IsoBaseMedia), "{}", path.display());
        }
        "mov" => {
            assert_eq!(sig, Some(MediaSignature::QuickTime), "{}", path.display());
        }
        "mkv" => {
            assert_eq!(sig, Some(MediaSignature::Matroska), "{}", path.display());
        }
        "mp3" => {
            assert_eq!(sig, Some(MediaSignature::Mp3), "{}", path.display());
            mpeg_audio::verify_mpeg_audio(&bytes, 3)
                .unwrap_or_else(|e| panic!("{}: {e}", path.display()));
        }
        "mp2" => {
            mpeg_audio::verify_mpeg_audio(&bytes, 2)
                .unwrap_or_else(|e| panic!("{}: {e}", path.display()));
        }
        "aac" => {
            assert_eq!(sig, Some(MediaSignature::AacAdts), "{}", path.display());
        }
        "ac3" => {
            assert!(
                bytes.len() >= 8 && bytes[0] == 0x0B && bytes[1] == 0x77,
                "{}: missing AC-3 syncword",
                path.display()
            );
        }
        "aiff" => {
            assert_eq!(sig, Some(MediaSignature::Aiff), "{}", path.display());
            aiff::verify_aiff(&bytes, false)
                .unwrap_or_else(|e| panic!("{}: {e}", path.display()));
        }
        "aifc" => {
            assert_eq!(sig, Some(MediaSignature::Aiff), "{}", path.display());
            aiff::verify_aiff(&bytes, true)
                .unwrap_or_else(|e| panic!("{}: {e}", path.display()));
        }
        "ogg" => {
            assert_eq!(sig, Some(MediaSignature::Ogg), "{}", path.display());
            ogg::verify_ogg_vorbis(&bytes).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
        }
        "opus" => {
            assert_eq!(sig, Some(MediaSignature::Ogg), "{}", path.display());
            opus::verify_ogg_opus(&bytes).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
        }
        other => panic!("unexpected format extension {other}"),
    }
}

/// Measure any produced audio/media file via the product's own in-tree
/// `--audio-master-check` decoder and assert genuine audio content.
fn decode_and_check(dir: &Path, path: &Path, expected_channels: u64, min_seconds: f64) -> Value {
    assert_real_format_signature(path);
    let check = cli(dir, &["--audio-master-check", path.to_str().unwrap()]);
    assert_eq!(
        check["channels"].as_u64(),
        Some(expected_channels),
        "{}: unexpected channels: {check}",
        path.display()
    );
    let secs = check["seconds"].as_f64().unwrap_or(0.0);
    assert!(
        secs >= min_seconds,
        "{}: decoded duration too short ({secs}s < {min_seconds}s): {check}",
        path.display()
    );
    let peak = check["loudness"]["sample_peak"].as_f64().unwrap_or(-120.0);
    assert!(
        peak > -60.0,
        "{}: decoded audio appears silent (peak={peak}): {check}",
        path.display()
    );
    check
}

#[test]
fn all_three_operations_accept_non_wav_inputs_and_write_full_format_matrix() {
    use disc_library::audio_codecs::{aiff, flac, mpeg_audio, ogg, opus};
    let dir = scratch("format-matrix");

    // Create genuine non-WAV inputs using the product's own pure-Rust codecs.
    let quiet_track = pcm_tone(48_000, 2, 2, 440.0, 0.05, *b"eng", "Main");
    let loud_track = pcm_tone(48_000, 2, 2, 440.0, 0.30, *b"eng", "Loud");
    let voice_track = pcm_tone(48_000, 2, 2, 660.0, 0.20, *b"eng", "Voice");

    let quiet_flac = dir.join("input-quiet.flac");
    fs::write(&quiet_flac, flac::encode_flac(&quiet_track).unwrap()).unwrap();
    let loud_mp3 = dir.join("input-loud.mp3");
    fs::write(&loud_mp3, mpeg_audio::encode_mp3(&loud_track, 192).unwrap()).unwrap();
    let voice_ogg = dir.join("input-voice.ogg");
    fs::write(&voice_ogg, ogg::encode_ogg_vorbis(&[voice_track.clone()], 192).unwrap()).unwrap();
    let quiet_opus = dir.join("input-quiet.opus");
    fs::write(&quiet_opus, opus::encode_ogg_opus(&[quiet_track.clone()], 128).unwrap()).unwrap();
    let quiet_aiff = dir.join("input-quiet.aiff");
    fs::write(&quiet_aiff, aiff::encode_aiff(&quiet_track, false).unwrap()).unwrap();
    let quiet_mp2 = dir.join("input-quiet.mp2");
    fs::write(&quiet_mp2, mpeg_audio::encode_mp2(&quiet_track, 192).unwrap()).unwrap();

    // Measure input baseline loudness via the product's own decoder.
    let before_check = decode_and_check(&dir, &quiet_flac, 2, 1.8);
    let before_lufs = before_check["loudness"]["integrated"]
        .as_f64()
        .expect("input integrated loudness");
    assert!(before_lufs < -25.0, "expected quiet input: {before_check}");

    // 1. audio_loudness reading non-WAV (FLAC) -> every required audio & container format.
    for ext in [
        "wav", "flac", "alac", "m4a", "mp3", "mp2", "aac", "ac3", "aiff", "aifc", "ogg", "opus",
        "mp4", "mkv", "mov",
    ] {
        let out = dir.join(format!("loud.{ext}"));
        let res = cli(
            &dir,
            &[
                "--audio-loudness",
                &json!({
                    "source": quiet_flac,
                    "output": out,
                    "target_lufs": -18.0,
                    "ceiling_db": -1.0
                })
                .to_string(),
            ],
        );
        assert_eq!(res["format"], ext, "{ext}: {res}");
        assert_eq!(res["video_preserved"], false, "{ext}: {res}");
        let check = decode_and_check(&dir, &out, 2, 1.8);
        assert_eq!(check["has_video"], false, "{ext}: {check}");
        let after_lufs = check["loudness"]["integrated"]
            .as_f64()
            .unwrap_or_else(|| panic!("{ext}: missing integrated loudness: {check}"));
        assert!(
            after_lufs > before_lufs + 5.0 && (after_lufs + 18.0).abs() <= 2.5,
            "{ext}: loudness did not move to -18 LUFS (before={before_lufs}, after={after_lufs})"
        );
    }

    // Confirm legacy & lossy non-WAV inputs (MP3, OGG, Opus, AIFF, MP2, AC-3) all decode cleanly.
    let ac3_src = dir.join("loud.ac3");
    for (label, src) in [
        ("opus", &quiet_opus),
        ("aiff", &quiet_aiff),
        ("mp2", &quiet_mp2),
        ("ac3", &ac3_src),
    ] {
        let out = dir.join(format!("from-{label}.flac"));
        let res = cli(
            &dir,
            &[
                "--audio-loudness",
                &json!({"source": src, "output": out, "target_lufs": -20.0}).to_string(),
            ],
        );
        assert_eq!(res["format"], "flac", "{label}: {res}");
        let check = decode_and_check(&dir, &out, 2, 1.8);
        let lufs = check["loudness"]["integrated"].as_f64().unwrap();
        assert!((lufs + 20.0).abs() <= 2.5, "{label}: {lufs}");
    }

    // 2. audio_mastering reading non-WAV (MP3) -> FLAC, MP3, M4A, ALAC, OGG, Opus, MP4, MKV, MOV, WAV.
    let loud_before = decode_and_check(&dir, &loud_mp3, 2, 1.8)["loudness"]["integrated"]
        .as_f64()
        .unwrap();
    for (ext, arrangement, expected_ch) in [
        ("flac", "stereo", 2u64),
        ("mp3", "mono", 1),
        ("m4a", "stereo", 2),
        ("alac", "surround_five", 6),
        ("ogg", "stereo", 2),
        ("opus", "surround_five", 6),
        ("mp4", "stereo", 2),
        ("mkv", "surround_five", 6),
        ("mov", "stereo", 2),
        ("ac3", "surround_five", 6),
        ("wav", "stereo", 2),
    ] {
        let out = dir.join(format!("master.{ext}"));
        let res = cli(
            &dir,
            &[
                "--audio-mastering",
                &json!({
                    "source": loud_mp3,
                    "output": out,
                    "target_lufs": -22.0,
                    "ceiling_db": -1.5,
                    "arrangement": arrangement,
                    "low_frequency": "to_front"
                })
                .to_string(),
            ],
        );
        assert_eq!(res["format"], ext, "{ext}: {res}");
        let check = decode_and_check(&dir, &out, expected_ch, 1.8);
        let after = check["loudness"]["integrated"].as_f64().unwrap();
        assert!(
            after < loud_before - 2.0 && (after + 22.0).abs() <= 2.5,
            "{ext}: mastering did not bring loud signal near -22 LUFS (before={loud_before}, after={after})"
        );
    }

    // 3. audio_route reading non-WAV inputs (FLAC + OGG) -> non-WAV program & non-WAV stems.
    for (prog_ext, stem_ext) in [
        ("flac", "flac"),
        ("mp3", "mp3"),
        ("m4a", "aac"),
        ("ogg", "ogg"),
        ("opus", "opus"),
        ("mp4", "m4a"),
        ("mkv", "flac"),
    ] {
        let stems_dir = dir.join(format!("stems-{prog_ext}-{stem_ext}"));
        let out = dir.join(format!("routed-{prog_ext}-{stem_ext}.{prog_ext}"));
        let res = cli(
            &dir,
            &[
                "--audio-route",
                &json!({
                    "sources": [
                        {"source": quiet_flac, "bus": 0, "gain_db": 3.0},
                        {"source": voice_ogg, "bus": 1, "gain_db": -2.0}
                    ],
                    "buses": [
                        {"name": "bed", "channels": 2},
                        {"name": "vox", "channels": 2}
                    ],
                    "output": out,
                    "stems_dir": stems_dir,
                    "stem_format": stem_ext
                })
                .to_string(),
            ],
        );
        assert_eq!(res["format"], prog_ext, "{res}");
        assert_eq!(res["detail"]["stem_format"], stem_ext, "{res}");
        decode_and_check(&dir, &out, 2, 1.8);
        for bus in res["detail"]["buses"].as_array().unwrap() {
            let stem_path = PathBuf::from(bus["output"].as_str().unwrap());
            assert_eq!(
                stem_path.extension().and_then(|e| e.to_str()),
                Some(stem_ext),
                "{stem_path:?}"
            );
            decode_and_check(&dir, &stem_path, 2, 1.8);
        }
    }

    fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn multitrack_sources_preserve_all_tracks_with_english_first_and_default() {
    use disc_library::audio_codecs::ogg;
    let dir = scratch("multitrack");

    // Deliberately put Spanish FIRST, English SECOND, French THIRD in the source.
    let spa = pcm_tone(48_000, 2, 2, 440.0, 0.05, *b"spa", "Spanish Track");
    let eng = pcm_tone(48_000, 2, 2, 660.0, 0.04, *b"eng", "English Main");
    let fra = pcm_tone(48_000, 2, 2, 330.0, 0.06, *b"fra", "French Dub");
    let src_ogg = dir.join("multi.ogg");
    fs::write(
        &src_ogg,
        ogg::encode_ogg_vorbis(&[spa, eng, fra], 192).unwrap(),
    )
    .unwrap();

    let assert_three_tracks_english_first = |path: &Path, expected_lufs: Option<f64>| {
        let check = decode_and_check(&dir, path, 2, 1.8);
        let tracks = check["audio_tracks"]
            .as_array()
            .unwrap_or_else(|| panic!("{}: missing audio_tracks: {check}", path.display()));
        assert_eq!(
            tracks.len(),
            3,
            "{}: expected all 3 audio tracks preserved: {check}",
            path.display()
        );
        assert_eq!(tracks[0]["language"], "eng", "{}: {check}", path.display());
        assert_eq!(tracks[0]["default"], true, "{}: {check}", path.display());
        assert_eq!(tracks[0]["name"], "English Main", "{}: {check}", path.display());
        let other_langs: Vec<&str> = tracks[1..]
            .iter()
            .map(|t| t["language"].as_str().unwrap())
            .collect();
        assert_eq!(other_langs, vec!["spa", "fra"], "{}: {check}", path.display());
        assert_eq!(tracks[1]["default"], false);
        assert_eq!(tracks[2]["default"], false);
        assert_eq!(tracks[1]["name"], "Spanish Track");
        assert_eq!(tracks[2]["name"], "French Dub");
        for tr in tracks {
            let lufs = tr["loudness"]["integrated"]
                .as_f64()
                .unwrap_or_else(|| panic!("{}: track missing loudness: {tr}", path.display()));
            if let Some(target) = expected_lufs {
                assert!(
                    (lufs - target).abs() <= 2.5,
                    "{}: track loudness {lufs} missed target {target}: {tr}",
                    path.display()
                );
            }
        }
    };

    // audio_loudness preserves all 3 tracks across every multi-track container.
    for ext in ["mkv", "mp4", "m4a", "alac", "mov", "ogg", "opus"] {
        let out = dir.join(format!("loud-multi.{ext}"));
        let res = cli(
            &dir,
            &[
                "--audio-loudness",
                &json!({"source": src_ogg, "output": out, "target_lufs": -19.0}).to_string(),
            ],
        );
        assert_eq!(res["audio_tracks"], 3, "{ext}: {res}");
        assert_three_tracks_english_first(&out, Some(-19.0));
    }

    // audio_mastering reading the 3-track MKV preserves all 3 tracks & English-first ordering.
    let mkv_in = dir.join("loud-multi.mkv");
    for ext in ["mp4", "mkv", "opus"] {
        let out = dir.join(format!("master-multi.{ext}"));
        let res = cli(
            &dir,
            &[
                "--audio-mastering",
                &json!({
                    "source": mkv_in,
                    "output": out,
                    "target_lufs": -16.0,
                    "arrangement": "stereo"
                })
                .to_string(),
            ],
        );
        assert_eq!(res["audio_tracks"], 3, "{ext}: {res}");
        assert_three_tracks_english_first(&out, Some(-16.0));
    }

    // audio_route on a multi-track source preserves all 3 tracks English-first.
    let routed_mkv = dir.join("route-multi.mkv");
    let res = cli(
        &dir,
        &[
            "--audio-route",
            &json!({
                "sources": [{"source": src_ogg, "bus": 0, "gain_db": 4.0}],
                "buses": [{"name": "master", "channels": 2}],
                "output": routed_mkv,
                "stems_dir": dir.join("route-multi-stems"),
                "stem_format": "flac"
            })
            .to_string(),
        ],
    );
    assert_eq!(res["audio_tracks"], 3, "{res}");
    assert_three_tracks_english_first(&routed_mkv, None);

    fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn video_containers_preserve_video_streams_and_support_audio_only_outputs() {
    let dir = scratch("video-preserve");
    let quiet_wav = dir.join("quiet.wav");
    tone(&quiet_wav, 48_000, 2, 2, 440.0, 0.05);

    // Produce a real H.264 video + AAC audio MP4 using the binary's own replay_save RPC.
    let endpoint = serve(&dir);
    let saved = endpoint.call(
        "replay_save",
        json!({
            "duration_seconds": 2,
            "width": 64,
            "height": 48,
            "name": "video_input",
            "source_wav": quiet_wav
        }),
    );
    assert_eq!(saved["isError"], false, "{saved}");
    let video_mp4 = PathBuf::from(saved["structuredContent"]["saved"].as_str().unwrap());
    assert!(video_mp4.is_file());
    let src_check = decode_and_check(&dir, &video_mp4, 2, 1.5);
    assert_eq!(src_check["has_video"], true, "{src_check}");

    // 1. audio_loudness: video MP4 -> video MKV, video MOV, video MP4 (all keep video intact).
    let loud_mkv = dir.join("loud-video.mkv");
    let loud_mov = dir.join("loud-video.mov");
    let loud_mp4 = dir.join("loud-video.mp4");
    for out in [&loud_mkv, &loud_mov, &loud_mp4] {
        let res = cli(
            &dir,
            &[
                "--audio-loudness",
                &json!({"source": video_mp4, "output": out, "target_lufs": -18.0}).to_string(),
            ],
        );
        assert_eq!(res["video_preserved"], true, "{}: {res}", out.display());
        let check = decode_and_check(&dir, out, 2, 1.5);
        assert_eq!(check["has_video"], true, "{}: {check}", out.display());
        let lufs = check["loudness"]["integrated"].as_f64().unwrap();
        assert!((lufs + 18.0).abs() <= 2.5, "{}: {lufs}", out.display());
    }

    // 2. audio_mastering: video MKV -> video MP4 preserves video and masters audio.
    let mastered_mp4 = dir.join("mastered-video.mp4");
    let res = cli(
        &dir,
        &[
            "--audio-mastering",
            &json!({
                "source": loud_mkv,
                "output": mastered_mp4,
                "target_lufs": -16.0,
                "arrangement": "stereo"
            })
            .to_string(),
        ],
    );
    assert_eq!(res["video_preserved"], true, "{res}");
    let check = decode_and_check(&dir, &mastered_mp4, 2, 1.5);
    assert_eq!(check["has_video"], true, "{check}");
    let lufs = check["loudness"]["integrated"].as_f64().unwrap();
    assert!((lufs + 16.0).abs() <= 2.5, "{lufs}");

    // 3. audio_route: video MP4 -> video MKV preserves video while writing non-WAV audio stems.
    let routed_mkv = dir.join("routed-video.mkv");
    let res = cli(
        &dir,
        &[
            "--audio-route",
            &json!({
                "sources": [{"source": video_mp4, "bus": 0, "gain_db": 6.0}],
                "buses": [{"name": "mix", "channels": 2}],
                "output": routed_mkv,
                "stems_dir": dir.join("video-stems"),
                "stem_format": "opus"
            })
            .to_string(),
        ],
    );
    assert_eq!(res["video_preserved"], true, "{res}");
    let check = decode_and_check(&dir, &routed_mkv, 2, 1.5);
    assert_eq!(check["has_video"], true, "{check}");
    decode_and_check(&dir, &dir.join("video-stems/mix.opus"), 2, 1.5);

    drop(endpoint);
    fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn anti_spoofing_refusals_rpc_non_wav_and_settings_persistence() {
    use disc_library::audio_codecs::flac;
    let dir = scratch("antispoof-rpc-settings");
    let src_track = pcm_tone(48_000, 2, 2, 440.0, 0.08, *b"eng", "Source");
    let src_flac = dir.join("source.flac");
    fs::write(&src_flac, flac::encode_flac(&src_track).unwrap()).unwrap();

    // 1. CLI --help lists the supported audio formats and format settings.
    let help = process(&dir).arg("--help").output().unwrap();
    assert!(help.status.success());
    let help_text = String::from_utf8_lossy(&help.stdout);
    for token in [
        "FLAC",
        "ALAC",
        "M4A",
        "MP3",
        "MP2",
        "AAC",
        "AC-3",
        "AIFF",
        "OGG",
        "Opus",
        "MP4",
        "MKV",
        "MOV",
        "audio.format",
        "audio.stem_format",
    ] {
        assert!(help_text.contains(token), "--help missing {token}");
    }

    // 2. R5 anti-spoofing: unsupported extension and format/extension mismatch are refused truthfully.
    for (flag, payload) in [
        (
            "--audio-loudness",
            json!({"source": src_flac, "output": dir.join("bad.xyz")}),
        ),
        (
            "--audio-mastering",
            json!({"source": src_flac, "output": dir.join("bad2.xyz")}),
        ),
        (
            "--audio-route",
            json!({"sources": [{"source": src_flac}], "output": dir.join("bad3.xyz")}),
        ),
        (
            "--audio-loudness",
            json!({"source": src_flac, "output": dir.join("disguised.mp3"), "format": "flac"}),
        ),
        (
            "--audio-mastering",
            json!({"source": src_flac, "output": dir.join("disguised.flac"), "format": "wav"}),
        ),
        (
            "--audio-route",
            json!({"sources": [{"source": src_flac}], "output": dir.join("disguised.mkv"), "format": "mp4"}),
        ),
    ] {
        let out_path = PathBuf::from(payload["output"].as_str().unwrap());
        let err = cli_error(&dir, &[flag, &payload.to_string()]);
        assert!(!err.trim().is_empty(), "{flag} returned empty error");
        assert!(
            !out_path.exists(),
            "refused output must not exist on disk: {}",
            out_path.display()
        );
    }

    // 3. --serve RPC: tools/list exposes format enums; non-WAV RPC calls succeed; corrupt input stays scoped.
    let endpoint = serve(&dir);
    let tools = endpoint.rpc("tools/list", json!({}));
    for name in ["audio_loudness", "audio_mastering", "audio_route"] {
        let tool = tools["tools"]
            .as_array()
            .unwrap()
            .iter()
            .find(|t| t["name"] == name)
            .unwrap();
        let format_enum = tool["inputSchema"]["properties"]["format"]["enum"]
            .as_array()
            .unwrap_or_else(|| panic!("{name}: missing format enum in tools/list: {tool}"));
        for fmt in ["auto", "wav", "flac", "mp3", "m4a", "ogg", "opus", "mp4", "mkv", "mov"] {
            assert!(
                format_enum.iter().any(|v| v == fmt),
                "{name}: format enum missing {fmt}"
            );
        }
    }

    // Corrupt non-WAV input fails with a scoped error and does not impair subsequent RPC calls.
    let corrupt_flac = dir.join("corrupt.flac");
    fs::write(&corrupt_flac, b"fLaCnotvalidmetadata").unwrap();
    let corrupt_reply = endpoint.call(
        "audio_loudness",
        json!({
            "input": json!({
                "source": corrupt_flac,
                "output": dir.join("corrupt-out.flac")
            }).to_string()
        }),
    );
    assert_eq!(corrupt_reply["isError"], true, "{corrupt_reply}");
    assert!(!dir.join("corrupt-out.flac").exists());

    // Subsequent valid non-WAV RPC calls succeed cleanly across all 3 operations.
    let rpc_loud = dir.join("rpc-loud.mp3");
    let reply = endpoint.call(
        "audio_loudness",
        json!({"input": json!({"source": src_flac, "output": rpc_loud, "target_lufs": -18.0}).to_string()}),
    );
    assert_eq!(reply["isError"], false, "{reply}");
    decode_and_check(&dir, &rpc_loud, 2, 1.8);

    let rpc_master = dir.join("rpc-master.m4a");
    let reply = endpoint.call(
        "audio_mastering",
        json!({"input": json!({"source": src_flac, "output": rpc_master, "target_lufs": -16.0}).to_string()}),
    );
    assert_eq!(reply["isError"], false, "{reply}");
    decode_and_check(&dir, &rpc_master, 2, 1.8);

    let rpc_route = dir.join("rpc-route.mkv");
    let reply = endpoint.call(
        "audio_route",
        json!({
            "input": json!({
                "sources": [{"source": src_flac, "bus": 0}],
                "buses": [{"name": "main", "channels": 2}],
                "output": rpc_route,
                "stems_dir": dir.join("rpc-stems"),
                "stem_format": "ogg"
            }).to_string()
        }),
    );
    assert_eq!(reply["isError"], false, "{reply}");
    decode_and_check(&dir, &rpc_route, 2, 1.8);
    decode_and_check(&dir, &dir.join("rpc-stems/main.ogg"), 2, 1.8);

    drop(endpoint);

    // 4. Settings persistence for audio.format and audio.stem_format.
    cli(&dir, &["--settings-set", "audio.format=flac"]);
    cli(&dir, &["--settings-set", "audio.stem_format=opus"]);
    assert_eq!(cli(&dir, &["--settings-get", "audio.format"])["value"], "flac");
    assert_eq!(
        cli(&dir, &["--settings-get", "audio.stem_format"])["value"],
        "opus"
    );

    // Persisted audio.format=flac & audio.stem_format=opus are honored by audio_route.
    let persisted_route = dir.join("persisted-route.flac");
    let persisted_stems = dir.join("persisted-stems");
    let res = cli(
        &dir,
        &[
            "--audio-route",
            &json!({
                "sources": [{"source": src_flac, "bus": 0}],
                "buses": [{"name": "bus1", "channels": 2}],
                "output": persisted_route,
                "stems_dir": persisted_stems
            })
            .to_string(),
        ],
    );
    assert_eq!(res["format"], "flac", "{res}");
    assert_eq!(res["detail"]["stem_format"], "opus", "{res}");
    decode_and_check(&dir, &persisted_route, 2, 1.8);
    decode_and_check(&dir, &persisted_stems.join("bus1.opus"), 2, 1.8);

    // Persisted audio.format=flac refuses a mismatched extension unless explicitly overridden.
    let mismatch_err = cli_error(
        &dir,
        &[
            "--audio-loudness",
            &json!({"source": src_flac, "output": dir.join("mismatch-by-setting.mp3")}).to_string(),
        ],
    );
    assert!(mismatch_err.contains("does not match"), "{mismatch_err}");
    assert!(!dir.join("mismatch-by-setting.mp3").exists());

    // Explicit per-request format overrides the persisted setting cleanly.
    let override_mp3 = dir.join("override-setting.mp3");
    let res = cli(
        &dir,
        &[
            "--audio-loudness",
            &json!({"source": src_flac, "output": override_mp3, "format": "mp3", "target_lufs": -18.0})
                .to_string(),
        ],
    );
    assert_eq!(res["format"], "mp3", "{res}");
    decode_and_check(&dir, &override_mp3, 2, 1.8);

    fs::remove_dir_all(&dir).unwrap();
}
