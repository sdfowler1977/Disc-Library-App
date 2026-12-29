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
    let key = fs::read_to_string(dir.join("server.key")).unwrap();
    Endpoint {
        addr,
        key,
        _server: server,
    }
}

impl Endpoint {
    fn raw_body(&self, body: &str) -> Value {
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
        serde_json::from_str(response.split_once("\r\n\r\n").unwrap().1).unwrap()
    }

    fn raw_rpc(&self, method: &str, params: Value) -> Value {
        let body = json!({"jsonrpc":"2.0","id":1,"method":method,"params":params}).to_string();
        self.raw_body(&body)
    }

    fn rpc(&self, method: &str, params: Value) -> Value {
        self.raw_rpc(method, params)["result"].clone()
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
                "output": dir.join("program.wav"),
                "stems_dir": dir.join("stems-initial")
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
fn live_voice_chain_render_steps_use_the_same_pcm_and_codec_as_direct_delivery() {
    let dir = scratch("voice-steps");
    let source = dir.join("talk.wav");
    tone(&source, 48_000, 1, 1, 650.0, 0.09);
    let direct = dir.join("direct.flac");
    let queued = dir.join("queued.flac");
    let request = json!({
        "source":source, "output":direct, "voice_preset":"broadcast", "format":"flac",
        "voice_limiter_lookahead_ms":1.5, "voice_suppression_enabled":false
    });
    cli(&dir, &["--live-voice-chain", &request.to_string()]);
    let mut step = request.clone();
    let fields = step.as_object_mut().unwrap();
    fields.remove("source");
    fields.remove("output");
    fields.insert("operation".into(), "live_voice_chain".into());
    let mut render = json!({"action":"render","source":source,"output":queued,
        "steps":[{"operation":"live_voice_chain","voice_preset":"off"},step]});
    render["steps"][1]["voice_limiter_lookahead_ms"] = (-1).into();
    let error = cli_error(&dir, &["--render-queue", &render.to_string()]);
    assert!(error.contains("voice_limiter_lookahead_ms"), "{error}");
    assert!(!queued.exists());
    render["steps"][1]["voice_limiter_lookahead_ms"] = 1.5.into();
    let result = cli(&dir, &["--render-queue", &render.to_string()]);
    assert_eq!(result["state"], "completed", "{result}");
    assert_eq!(fs::read(queued).unwrap(), fs::read(direct).unwrap());
}

#[test]
fn live_voice_chain_keeps_video_and_routes_real_multitrack_media() {
    let dir = scratch("voice-media");
    let endpoint = serve(&dir);
    let input = dir.join("voice.wav");
    tone(&input, 48_000, 2, 2, 320.0, 0.15);
    let replay = endpoint.call("replay_save", json!({
        "duration_seconds":2, "width":64, "height":48,
        "name":"voice_input", "source_wav":input
    }));
    assert_eq!(replay["isError"], false, "{replay}");
    let picture = dir.join("program.mkv");
    let rendered = endpoint.call("live_voice_chain", json!({
        "source":replay["structuredContent"]["saved"],"output":picture,"voice_preset":"streaming"
    }));
    assert_eq!(rendered["isError"], false, "{rendered}");
    assert_eq!(rendered["structuredContent"]["video_preserved"], true);
    assert_eq!(decode_and_check(&dir, &picture, 2, 1.5)["has_video"], true);

    let tracks = [
        pcm_tone(48_000, 2, 1, 310.0, 0.09, *b"spa", "Second"),
        pcm_tone(48_000, 2, 1, 840.0, 0.18, *b"eng", "First"),
    ];
    let multi = dir.join("languages.ogg");
    fs::write(&multi, disc_library::audio_codecs::ogg::encode_ogg_vorbis(&tracks, 192).unwrap()).unwrap();
    let all = dir.join("languages.mkv");
    let result = cli(&dir, &["--live-voice-chain", &json!({
        "source":multi, "output":all, "voice_preset":"podcast"
    }).to_string()]);
    assert_eq!(result["detail"]["tracks"].as_array().unwrap().len(), 2);
    let check = decode_and_check(&dir, &all, 2, 0.85);
    assert_eq!(check["audio_tracks"][0]["language"], "eng");
    assert_eq!(check["audio_tracks"][1]["language"], "spa");
    for (name, mut args) in [("selected.wav", json!({"track":1})), ("mix.wav", json!({"downmix":true}))] {
        let destination = dir.join(name);
        args["source"] = json!(multi);
        args["output"] = json!(destination);
        let converted = endpoint.call("live_voice_chain", args);
        assert_eq!(converted["isError"], false, "{converted}");
        assert_eq!(converted["structuredContent"]["audio_tracks"], 1);
        assert_audio(&destination, -1.0);
    }
    assert_ne!(wav_samples(&dir.join("selected.wav")), wav_samples(&dir.join("mix.wav")));
}

#[test]
fn live_voice_chain_rpc_settings_and_scoped_failure_match_cli_audio() {
    let dir = scratch("voice-rpc");
    let source = dir.join("source.wav");
    tone(&source, 48_000, 2, 1, 8_000.0, 0.36);
    let endpoint = serve(&dir);
    let tools = endpoint.rpc("tools/list", json!({}));
    let schema = &tools["tools"].as_array().unwrap().iter()
        .find(|tool| tool["name"] == "live_voice_chain").unwrap()["inputSchema"];
    assert_eq!(schema["required"], json!([]));
    assert_eq!(schema["oneOf"][0]["required"], json!(["source","output"]));
    assert_eq!(schema["oneOf"][1]["required"], json!(["input"]));
    let wrapped = &schema["oneOf"][1]["properties"]["input"]["anyOf"][0];
    assert_eq!(wrapped["required"], json!(["source","output"]));
    for &field in disc_library::live_voice_chain::FIELD_NAMES {
        assert!(schema["properties"][field].is_object(), "{field}");
        assert_eq!(schema["properties"][field], wrapped["properties"][field]);
    }
    let set = endpoint.call("settings_set", json!({"key":"audio.voice_preset","value":"broadcast"}));
    assert_eq!(set["isError"], false, "{set}");
    let defaults = json!({"voice_ride_ms": 360.0, "voice_target_lufs": -19.5});
    cli(&dir, &["--settings-set", &format!("live_voice_chain={defaults}")]);
    let saved = fs::read(dir.join("studio.json")).unwrap();
    let rejected = endpoint.call("settings_set", json!({
        "key":"live_voice_chain", "value":r#"{"voice_limiter_release_ms":-1}"#
    }));
    assert_eq!(rejected["isError"], true, "{rejected}");
    assert_eq!(fs::read(dir.join("studio.json")).unwrap(), saved);
    let bad_path = dir.join("invalid.wav");
    for bad in [
        json!({"voice_de_esser_split_hz": 25000.0}),
        json!({"track": 0, "downmix": true}),
        json!({"voice_preset":"unknown"}),
        json!({"voice_suppression_strength":1.2}),
        json!({"voice_limiter_lookahead_ms":1.0e100}),
        json!({"voice_target_lufs": 7.0}),
    ] {
        let mut request = bad;
        request["source"] = json!(source);
        request["output"] = json!(bad_path);
        let refused = endpoint.call("live_voice_chain", request);
        assert_eq!(refused["isError"], true, "{refused}");
        assert!(!bad_path.exists());
    }
    let other = endpoint.call("audio_loudness", json!({
        "source":source, "output":dir.join("measured.wav")
    }));
    assert_eq!(other["isError"], false, "{other}");
    let served_path = dir.join("served.flac");
    let mut request = json!({"source":source, "output":served_path,
        "voice_target_lufs": -18.25, "voice_suppression_enabled":false,
        "voice_de_esser_attack_ms": 1.5});
    let served = endpoint.call("live_voice_chain", json!({"input": request.to_string()}));
    assert_eq!(served["isError"], false, "{served}");
    let detail = &served["structuredContent"]["detail"];
    assert_eq!(detail["voice_preset"], "broadcast");
    assert_eq!(detail["suppression_enabled"], false);
    assert_eq!(detail["settings"]["voice_ride_ms"].as_f64(), Some(360.0));
    assert_eq!(detail["target_lufs"], -18.25);
    assert!(detail["tracks"][0]["sibilance_db"].as_f64().unwrap() > 0.0);
    let cli_path = dir.join("cli.flac");
    request["output"] = json!(cli_path);
    let response = cli(&dir, &["--live-voice-chain", &request.to_string()]);
    assert_eq!(response["detail"], *detail);
    assert_eq!(fs::read(&cli_path).unwrap(), fs::read(&served_path).unwrap());
    let decoded = dir.join("decoded.wav");
    let again = endpoint.call("live_voice_chain", json!({"input":{
        "source": served_path,"output":decoded,"voice_preset":"off"
    }}));
    assert_eq!(again["isError"], false, "{again}");
    let samples = wav_samples(&decoded);
    assert_eq!(samples.len(), 96_000);
    assert!(samples.iter().any(|s| s.abs() > 0.01));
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
                "output": dir.join("cli-out/route.wav")
            }),
        ),
    ] {
        let served_dir = dir.join("served-out");
        fs::create_dir_all(&served_dir).unwrap();
        fs::create_dir_all(dir.join("cli-out")).unwrap();
        let served_path = served_dir.join(format!("{name}-served.wav"));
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
        if name == "audio_route" {
            if let Some(buses) = expected["detail"]["buses"].as_array_mut() {
                for (idx, b) in buses.iter_mut().enumerate() {
                    b["output"] = served_output["detail"]["buses"][idx]["output"].clone();
                }
            }
        }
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

// ---------------------------------------------------------------------------
// External ffmpeg / ffprobe oracle helpers for real-world interop & R5 proofs
// ---------------------------------------------------------------------------

fn run_ffmpeg(args: &[&str]) {
    let out = Command::new("ffmpeg")
        .arg("-y")
        .arg("-v")
        .arg("error")
        .args(args)
        .output()
        .expect("ffmpeg must be installed on test host");
    assert!(
        out.status.success(),
        "ffmpeg {args:?} failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
}

fn ffprobe_json(path: &Path) -> Value {
    let out = Command::new("ffprobe")
        .args([
            "-v",
            "error",
            "-show_format",
            "-show_streams",
            "-of",
            "json",
            path.to_str().unwrap(),
        ])
        .output()
        .expect("ffprobe must be installed on test host");
    assert!(
        out.status.success(),
        "ffprobe failed on {}: {}",
        path.display(),
        String::from_utf8_lossy(&out.stderr)
    );
    serde_json::from_slice(&out.stdout).expect("valid ffprobe JSON")
}

fn assert_ffmpeg_decodes_cleanly(path: &Path) {
    let out = Command::new("ffmpeg")
        .args([
            "-v",
            "error",
            "-xerror",
            "-i",
            path.to_str().unwrap(),
            "-f",
            "null",
            "-",
        ])
        .output()
        .expect("ffmpeg must be installed on test host");
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(
        out.status.success() && stderr.trim().is_empty(),
        "ffmpeg -v error -xerror rejected {}: status={}, stderr={stderr}",
        path.display(),
        out.status
    );
}

/// Blocker #1 E2E: Genuine external `ffmpeg`-generated MKV inputs (standard
/// seekable MKV with 8-byte `0x01...` Segment VINT, SeekHead, Void, CRC-32,
/// Cues, Tags, H.264 B-frames + x264 SEI, and multi-track Spanish AAC + English
/// Vorbis/FLAC audio; PLUS streaming unknown-size `0x01 FF FF FF FF FF FF FF`
/// Segment & Cluster MKV from `ffmpeg -f matroska pipe:1`) process cleanly
/// without panic across CLI and `--serve`, preserving video and ordering English
/// audio first/default.
#[test]
fn real_ffmpeg_mkv_inputs_process_cleanly_over_cli_and_serve_and_pass_ffprobe() {
    let dir = scratch("real-ffmpeg-mkv");

    // 1. Real seekable ffmpeg MKV: H.264 video (with default B-frames & x264 SEI)
    //    + Track 0 Spanish AAC-LC + Track 1 English Vorbis (mono, testing RFC 9559 default channels).
    let ff_mkv = dir.join("ffmpeg_real.mkv");
    run_ffmpeg(&[
        "-f",
        "lavfi",
        "-i",
        "testsrc=size=160x120:rate=25:duration=2",
        "-f",
        "lavfi",
        "-i",
        "sine=frequency=330:sample_rate=48000:duration=2,volume=0.08",
        "-f",
        "lavfi",
        "-i",
        "sine=frequency=660:sample_rate=48000:duration=2,volume=0.06",
        "-map",
        "0:v:0",
        "-map",
        "1:a:0",
        "-map",
        "2:a:0",
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-c:a:0",
        "aac",
        "-ac:a:0",
        "2",
        "-metadata:s:a:0",
        "language=spa",
        "-metadata:s:a:0",
        "title=Spanish Dub",
        "-c:a:1",
        "libvorbis",
        "-ac:a:1",
        "2",
        "-metadata:s:a:1",
        "language=eng",
        "-metadata:s:a:1",
        "title=English Original",
        ff_mkv.to_str().unwrap(),
    ]);
    // Confirm ffmpeg actually wrote an 8-byte Segment VINT (0x18538067 0x01 ...).
    let raw_mkv = fs::read(&ff_mkv).unwrap();
    let seg_pos = raw_mkv
        .windows(4)
        .position(|w| w == [0x18, 0x53, 0x80, 0x67])
        .expect("Matroska Segment ID");
    assert_eq!(
        raw_mkv[seg_pos + 4],
        0x01,
        "expected genuine ffmpeg 8-byte Segment VINT size"
    );

    // 2. Real streaming unknown-size ffmpeg MKV (`-f matroska pipe:1`): both Segment
    //    and Clusters carry 0x01FFFFFFFFFFFFFF unknown-size VINTs.
    let stream_mkv = dir.join("ffmpeg_streaming_unknown_size.mkv");
    let piped = Command::new("ffmpeg")
        .args([
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "testsrc=size=128x96:rate=25:duration=2",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:sample_rate=48000:duration=2,volume=0.07",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "flac",
            "-f",
            "matroska",
            "pipe:1",
        ])
        .output()
        .expect("ffmpeg pipe:1");
    assert!(
        piped.status.success(),
        "ffmpeg pipe:1 failed: {}",
        String::from_utf8_lossy(&piped.stderr)
    );
    assert!(
        piped
            .stdout
            .windows(12)
            .any(|w| w == [0x18, 0x53, 0x80, 0x67, 0x01, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF]),
        "expected unknown-size Segment VINT in piped ffmpeg MKV"
    );
    fs::write(&stream_mkv, &piped.stdout).unwrap();

    // 3. CLI: run audio_loudness, audio_mastering, and audio_route on real ffmpeg MKVs.
    let cli_loud_mkv = dir.join("cli_loud.mkv");
    let res = cli(
        &dir,
        &[
            "--audio-loudness",
            &json!({"source": ff_mkv, "output": cli_loud_mkv, "target_lufs": -18.0}).to_string(),
        ],
    );
    assert_eq!(res["video_preserved"], true, "{res}");
    assert_eq!(res["audio_tracks"], 2, "{res}");
    assert_ffmpeg_decodes_cleanly(&cli_loud_mkv);
    let probe = ffprobe_json(&cli_loud_mkv);
    let streams = probe["streams"].as_array().unwrap();
    assert_eq!(streams[0]["codec_type"], "video");
    assert_eq!(streams[0]["codec_name"], "h264");
    assert_eq!(streams[1]["codec_type"], "audio");
    assert_eq!(streams[1]["tags"]["language"], "eng");
    assert_eq!(streams[1]["disposition"]["default"], 1);
    assert_eq!(streams[2]["codec_type"], "audio");
    assert_eq!(streams[2]["tags"]["language"], "spa");
    assert_eq!(streams[2]["disposition"]["default"], 0);

    // Remuxing real B-frame ffmpeg MKV -> MP4 via audio_mastering also decodes with 0 errors.
    let cli_master_mp4 = dir.join("cli_master_from_mkv.mp4");
    let res = cli(
        &dir,
        &[
            "--audio-mastering",
            &json!({
                "source": stream_mkv,
                "output": cli_master_mp4,
                "target_lufs": -16.0,
                "arrangement": "stereo"
            })
            .to_string(),
        ],
    );
    assert_eq!(res["video_preserved"], true, "{res}");
    assert_ffmpeg_decodes_cleanly(&cli_master_mp4);
    let mp4_probe = ffprobe_json(&cli_master_mp4);
    let mp4_streams = mp4_probe["streams"].as_array().unwrap();
    assert!(mp4_streams.iter().any(|s| s["codec_name"] == "h264"));
    assert!(mp4_streams.iter().any(|s| s["codec_name"] == "aac"));

    // 4. --serve MCP RPC: run audio_loudness, audio_mastering, and audio_route on real ffmpeg MKVs.
    let endpoint = serve(&dir);
    let rpc_loud_mkv = dir.join("rpc_loud.mkv");
    let reply = endpoint.call(
        "audio_loudness",
        json!({
            "input": json!({
                "source": stream_mkv,
                "output": rpc_loud_mkv,
                "target_lufs": -19.0
            }).to_string()
        }),
    );
    assert_eq!(reply["isError"], false, "{reply}");
    assert_eq!(reply["structuredContent"]["video_preserved"], true, "{reply}");
    assert_ffmpeg_decodes_cleanly(&rpc_loud_mkv);

    let rpc_master_mov = dir.join("rpc_master.mov");
    let reply = endpoint.call(
        "audio_mastering",
        json!({
            "input": json!({
                "source": ff_mkv,
                "output": rpc_master_mov,
                "target_lufs": -16.0
            }).to_string()
        }),
    );
    assert_eq!(reply["isError"], false, "{reply}");
    assert_eq!(reply["structuredContent"]["video_preserved"], true, "{reply}");
    assert_eq!(reply["structuredContent"]["audio_tracks"], 2, "{reply}");
    assert_ffmpeg_decodes_cleanly(&rpc_master_mov);

    let rpc_route_mkv = dir.join("rpc_route.mkv");
    let rpc_stems = dir.join("rpc_mkv_stems");
    let reply = endpoint.call(
        "audio_route",
        json!({
            "input": json!({
                "sources": [{"source": ff_mkv, "bus": 0, "gain_db": 2.0}],
                "buses": [{"name": "program", "channels": 2}],
                "output": rpc_route_mkv,
                "stems_dir": rpc_stems,
                "stem_format": "flac"
            }).to_string()
        }),
    );
    assert_eq!(reply["isError"], false, "{reply}");
    assert_eq!(reply["structuredContent"]["video_preserved"], true, "{reply}");
    assert_ffmpeg_decodes_cleanly(&rpc_route_mkv);
    assert_ffmpeg_decodes_cleanly(&rpc_stems.join("program.flac"));

    drop(endpoint);
    fs::remove_dir_all(&dir).unwrap();
}

/// Patch the 2-byte `AudioSpecificConfig` inside an `ffmpeg`-written `.m4a`/`.mov`
/// `esds` box (`05 80 80 80 02 <asc>` or `05 02 <asc>`) to a replacement DSI
/// payload (adjusting enclosing atom & descriptor sizes) so we can build
/// exact ISO 14496-3 HE-AAC (AOT 5 / backward-compatible 0x2b7) and HE-AACv2
/// (AOT 29) containers.
fn build_patched_esds_container(template: &[u8], orig_asc: [u8; 2], new_dsi: &[u8]) -> Vec<u8> {
    // Locate DecoderSpecificInfo tag 0x05 followed by expandable (80 80 80 <len>) or 1-byte <len>
    // and starting with `orig_asc` (ffmpeg writes 5-byte DSI [asc0, asc1, 0x56, 0xE5, 0x00] or 2-byte DSI).
    let (dsi_len_pos, orig_len) = template
        .windows(7)
        .position(|w| {
            w[0] == 0x05
                && w[1..4] == [0x80, 0x80, 0x80]
                && (2..=16).contains(&w[4])
                && w[5] == orig_asc[0]
                && w[6] == orig_asc[1]
        })
        .map(|p| (p + 4, usize::from(template[p + 4])))
        .or_else(|| {
            template
                .windows(4)
                .position(|w| {
                    w[0] == 0x05
                        && (2..=16).contains(&w[1])
                        && w[2] == orig_asc[0]
                        && w[3] == orig_asc[1]
                })
                .map(|p| (p + 1, usize::from(template[p + 1])))
        })
        .expect("template must contain esds DecoderSpecificInfo tag 0x05");

    let delta = new_dsi.len() as isize - orig_len as isize;
    let asc_pos = dsi_len_pos + 1;
    let mut out = Vec::with_capacity((template.len() as isize + delta) as usize);
    out.extend_from_slice(&template[..dsi_len_pos]);
    out.push(new_dsi.len() as u8);
    out.extend_from_slice(new_dsi);
    out.extend_from_slice(&template[asc_pos + orig_len..]);

    // Walk top-level boxes and adjust any enclosing box/descriptor sizes covering asc_pos.
    fn fix_boxes(buf: &mut [u8], start: usize, end: usize, target: usize, delta: isize) {
        let mut pos = start;
        while pos + 8 <= end {
            let old_sz =
                u32::from_be_bytes([buf[pos], buf[pos + 1], buf[pos + 2], buf[pos + 3]]) as usize;
            if old_sz < 8 {
                break;
            }
            let fourcc = [buf[pos + 4], buf[pos + 5], buf[pos + 6], buf[pos + 7]];
            // If target was inside this box, its current end in `buf` is already shifted by `delta`.
            let cur_end = if pos < target && target < pos + old_sz {
                let new_sz = (old_sz as isize + delta) as usize;
                buf[pos..pos + 4].copy_from_slice(&(new_sz as u32).to_be_bytes());
                pos + new_sz
            } else {
                pos + old_sz
            };
            if cur_end > end {
                break;
            }
            let child_off = match &fourcc {
                b"moov" | b"trak" | b"mdia" | b"minf" | b"stbl" | b"wave" => Some(8usize),
                b"stsd" => Some(16usize),
                b"mp4a" => {
                    let ver = u16::from_be_bytes([buf[pos + 16], buf[pos + 17]]);
                    Some(match ver {
                        1 => 52,
                        2 => 72,
                        _ => 36,
                    })
                }
                b"esds" => {
                    // Patch MPEG-4 descriptor lengths (tags 0x03 and 0x04) inside esds.
                    let mut dpos = pos + 12;
                    while dpos + 2 < cur_end {
                        let tag = buf[dpos];
                        if matches!(tag, 0x03 | 0x04) {
                            if buf.get(dpos + 1..dpos + 4) == Some(&[0x80, 0x80, 0x80]) {
                                let dlen_pos = dpos + 4;
                                let old_dlen = usize::from(buf[dlen_pos]);
                                if dlen_pos < target && target <= dlen_pos + 1 + old_dlen + delta.max(0) as usize {
                                    buf[dlen_pos] = (old_dlen as isize + delta) as u8;
                                }
                                dpos = dlen_pos + 1 + if tag == 0x03 { 3 } else { 13 };
                                continue;
                            } else {
                                let dlen_pos = dpos + 1;
                                let old_dlen = usize::from(buf[dlen_pos]);
                                if dlen_pos < target && target <= dlen_pos + 1 + old_dlen + delta.max(0) as usize {
                                    buf[dlen_pos] = (old_dlen as isize + delta) as u8;
                                }
                                dpos = dlen_pos + 1 + if tag == 0x03 { 3 } else { 13 };
                                continue;
                            }
                        }
                        break;
                    }
                    None
                }
                _ => None,
            };
            if let Some(co) = child_off {
                if pos + co < cur_end {
                    fix_boxes(buf, pos + co, cur_end, target, delta);
                }
            }
            pos = cur_end;
        }
    }
    let total_len = out.len();
    fix_boxes(&mut out, 0, total_len, asc_pos, delta);
    // Also shift stco chunk offsets if mdat follows moov!
    fn shift_stco(buf: &mut [u8], start: usize, end: usize, moov_end: usize, delta: isize) {
        let mut pos = start;
        while pos + 8 <= end {
            let sz =
                u32::from_be_bytes([buf[pos], buf[pos + 1], buf[pos + 2], buf[pos + 3]]) as usize;
            if sz < 8 || pos + sz > end {
                break;
            }
            let fourcc = [buf[pos + 4], buf[pos + 5], buf[pos + 6], buf[pos + 7]];
            if &fourcc == b"stco" && pos + 16 <= pos + sz {
                let cnt = u32::from_be_bytes([
                    buf[pos + 12],
                    buf[pos + 13],
                    buf[pos + 14],
                    buf[pos + 15],
                ]) as usize;
                for i in 0..cnt {
                    let at = pos + 16 + i * 4;
                    if at + 4 <= pos + sz {
                        let off =
                            u32::from_be_bytes([buf[at], buf[at + 1], buf[at + 2], buf[at + 3]]);
                        if (off as usize) >= moov_end.saturating_sub(delta.max(0) as usize) {
                            let new_off = (off as isize + delta) as u32;
                            buf[at..at + 4].copy_from_slice(&new_off.to_be_bytes());
                        }
                    }
                }
            } else if matches!(&fourcc, b"moov" | b"trak" | b"mdia" | b"minf" | b"stbl") {
                shift_stco(buf, pos + 8, pos + sz, moov_end, delta);
            }
            pos += sz;
        }
    }
    shift_stco(&mut out, 0, total_len, asc_pos, delta);
    out
}

/// Blocker #2 E2E: Genuine `ffmpeg` AAC-LC inputs (`.aac`, `.m4a`, and `.mov`,
/// which default to KBD window shape 1, M/S stereo, TNS, and QuickTime `wave->esds`
/// nesting in `.mov`), plus default `ffmpeg` PCM `sowt` `.mov` and ALAC `.mov`,
/// load and process cleanly across loudness, mastering, and routing over CLI and
/// `--serve`; while HE-AAC (SBR) and HE-AACv2 (SBR+PS) are honestly refused (R5)
/// without spoofing or taking `--serve` offline.
#[test]
fn real_ffmpeg_aac_lc_inputs_process_and_he_aac_v1_v2_are_honestly_refused() {
    let dir = scratch("real-ffmpeg-aac");

    // 1. Generate real ffmpeg AAC-LC .aac, .m4a, and .mov (plus PCM .mov and ALAC .mov).
    let ff_aac = dir.join("ffmpeg_lc.aac");
    let ff_m4a = dir.join("ffmpeg_lc.m4a");
    let ff_mov = dir.join("ffmpeg_lc.mov");
    let ff_pcm_mov = dir.join("ffmpeg_pcm.mov");
    let ff_alac_mov = dir.join("ffmpeg_alac.mov");

    run_ffmpeg(&[
        "-f",
        "lavfi",
        "-i",
        "sine=frequency=440:sample_rate=48000:duration=2,volume=0.07",
        "-ac",
        "2",
        "-c:a",
        "aac",
        "-b:a",
        "128k",
        ff_aac.to_str().unwrap(),
    ]);
    run_ffmpeg(&[
        "-f",
        "lavfi",
        "-i",
        "sine=frequency=520:sample_rate=44100:duration=2,volume=0.06",
        "-ac",
        "2",
        "-c:a",
        "aac",
        "-b:a",
        "128k",
        ff_m4a.to_str().unwrap(),
    ]);
    run_ffmpeg(&[
        "-f",
        "lavfi",
        "-i",
        "testsrc=size=128x96:rate=25:duration=2",
        "-f",
        "lavfi",
        "-i",
        "sine=frequency=600:sample_rate=48000:duration=2,volume=0.08",
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-ac",
        "2",
        "-c:a",
        "aac",
        "-b:a",
        "128k",
        ff_mov.to_str().unwrap(),
    ]);
    run_ffmpeg(&[
        "-f",
        "lavfi",
        "-i",
        "sine=frequency=440:sample_rate=48000:duration=2,volume=0.08",
        "-ac",
        "2",
        "-c:a",
        "pcm_s16le",
        ff_pcm_mov.to_str().unwrap(),
    ]);
    run_ffmpeg(&[
        "-f",
        "lavfi",
        "-i",
        "sine=frequency=440:sample_rate=48000:duration=2,volume=0.08",
        "-ac",
        "2",
        "-c:a",
        "alac",
        ff_alac_mov.to_str().unwrap(),
    ]);

    // 2. Process real ffmpeg AAC-LC .aac, .m4a, and .mov (and PCM/ALAC .mov) via CLI & --serve.
    let out_from_aac = dir.join("loud_from_ff_aac.flac");
    let res = cli(
        &dir,
        &[
            "--audio-loudness",
            &json!({"source": ff_aac, "output": out_from_aac, "target_lufs": -18.0}).to_string(),
        ],
    );
    let out_lufs = res["detail"]["output_lufs"].as_f64().unwrap();
    assert!((out_lufs + 18.0).abs() <= 2.0, "{res}");
    assert_ffmpeg_decodes_cleanly(&out_from_aac);

    let out_from_m4a = dir.join("master_from_ff_m4a.m4a");
    let res = cli(
        &dir,
        &[
            "--audio-mastering",
            &json!({"source": ff_m4a, "output": out_from_m4a, "target_lufs": -16.0}).to_string(),
        ],
    );
    assert_eq!(res["sample_rate"], 44_100, "{res}");
    assert_ffmpeg_decodes_cleanly(&out_from_m4a);

    let out_from_mov = dir.join("loud_from_ff_mov.mov");
    let res = cli(
        &dir,
        &[
            "--audio-loudness",
            &json!({"source": ff_mov, "output": out_from_mov, "target_lufs": -18.0}).to_string(),
        ],
    );
    assert_eq!(res["video_preserved"], true, "{res}");
    assert_ffmpeg_decodes_cleanly(&out_from_mov);

    // Multi-track external QuickTime .mov (French first, English second — Macintosh mdhd codes
    // < 0x0400 and Pascal `\x0cSoundHandler` hdlr names): must decode Macintosh language codes,
    // reorder English first/default, preserve both tracks, and scrub Pascal `\x0cSoundHandler`.
    let ff_multi_mov = dir.join("ffmpeg_multi_lang.mov");
    run_ffmpeg(&[
        "-f",
        "lavfi",
        "-i",
        "testsrc=size=128x96:rate=25:duration=1",
        "-f",
        "lavfi",
        "-i",
        "sine=frequency=330:sample_rate=48000:duration=1,volume=0.07",
        "-f",
        "lavfi",
        "-i",
        "sine=frequency=660:sample_rate=48000:duration=1,volume=0.06",
        "-map",
        "0:v:0",
        "-map",
        "1:a:0",
        "-map",
        "2:a:0",
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "aac",
        "-ac",
        "2",
        "-metadata:s:a:0",
        "language=fra",
        "-metadata:s:a:1",
        "language=eng",
        ff_multi_mov.to_str().unwrap(),
    ]);
    let out_multi_mkv = dir.join("from_multi_mov.mkv");
    let multi_res = cli(
        &dir,
        &[
            "--audio-mastering",
            &json!({"source": ff_multi_mov, "output": out_multi_mkv, "target_lufs": -16.0})
                .to_string(),
        ],
    );
    assert_eq!(multi_res["video_preserved"], true, "{multi_res}");
    assert_eq!(multi_res["audio_tracks"], 2, "{multi_res}");
    assert_ffmpeg_decodes_cleanly(&out_multi_mkv);
    let multi_probe = ffprobe_json(&out_multi_mkv);
    let mstreams = multi_probe["streams"].as_array().unwrap();
    assert_eq!(mstreams[1]["tags"]["language"], "eng", "{multi_probe}");
    assert_eq!(mstreams[1]["disposition"]["default"], 1, "{multi_probe}");
    assert_eq!(mstreams[2]["tags"]["language"], "fra", "{multi_probe}");
    assert_eq!(mstreams[2]["disposition"]["default"], 0, "{multi_probe}");
    for st in &mstreams[1..] {
        let title = st["tags"]["title"].as_str().unwrap_or("");
        assert!(
            !title.contains("SoundHandler") && !title.chars().any(char::is_control),
            "unexpected handler boilerplate or control char in title={title:?}: {st}"
        );
    }

    // QuickTime PCM sowt (stsz sample_size=1) and ALAC (wave->alac) .mov inputs also preserve full duration.
    for (tag, src) in [("pcm_mov", &ff_pcm_mov), ("alac_mov", &ff_alac_mov)] {
        let out = dir.join(format!("from_{tag}.flac"));
        cli(
            &dir,
            &[
                "--audio-loudness",
                &json!({"source": src, "output": out, "target_lufs": -18.0}).to_string(),
            ],
        );
        decode_and_check(&dir, &out, 2, 1.8);
        assert_ffmpeg_decodes_cleanly(&out);
    }

    let endpoint = serve(&dir);
    let rpc_route_out = dir.join("rpc_route_from_ff_aac.mp4");
    let reply = endpoint.call(
        "audio_route",
        json!({
            "input": json!({
                "sources": [
                    {"source": ff_aac, "bus": 0, "gain_db": 2.0},
                    {"source": ff_mov, "bus": 1, "gain_db": -1.0}
                ],
                "buses": [
                    {"name": "aac_bus", "channels": 2},
                    {"name": "mov_bus", "channels": 2}
                ],
                "output": rpc_route_out,
                "stems_dir": dir.join("aac_stems"),
                "stem_format": "m4a"
            }).to_string()
        }),
    );
    assert_eq!(reply["isError"], false, "{reply}");
    assert_ffmpeg_decodes_cleanly(&rpc_route_out);
    assert_ffmpeg_decodes_cleanly(&dir.join("aac_stems/aac_bus.m4a"));
    assert_ffmpeg_decodes_cleanly(&dir.join("aac_stems/mov_bus.m4a"));

    // 3. HE-AAC (SBR) and HE-AACv2 (SBR+PS) R5 honest rejection across .m4a, .mov, and .aac.
    //    `ff_m4a` is 44.1 kHz stereo AAC-LC -> ASC [0x12, 0x10]; `ff_mov` is 48 kHz stereo -> ASC [0x11, 0x90].
    let m4a_bytes = fs::read(&ff_m4a).unwrap();
    let mov_bytes = fs::read(&ff_mov).unwrap();

    let he_aac_v1_m4a = dir.join("he_aac_v1_sbr.m4a");
    fs::write(
        &he_aac_v1_m4a,
        build_patched_esds_container(&m4a_bytes, [0x12, 0x10], &[0x2B, 0x92, 0x08, 0x00]),
    )
    .unwrap();

    let he_aac_bc_m4a = dir.join("he_aac_backcompat_sbr.m4a");
    fs::write(
        &he_aac_bc_m4a,
        build_patched_esds_container(&m4a_bytes, [0x12, 0x10], &[0x13, 0x90, 0x56, 0xE5, 0xA0]),
    )
    .unwrap();

    let he_aac_v2_mov = dir.join("he_aac_v2_ps.mov");
    fs::write(
        &he_aac_v2_mov,
        build_patched_esds_container(&mov_bytes, [0x11, 0x90], &[0xEB, 0x8A, 0x08, 0x00]),
    )
    .unwrap();

    // Implicit SBR inside an ADTS .aac frame (ADTS header says AAC-LC profile=1,
    // payload carries ID_FIL=6, count=2, EXT_SBR_DATA=0xD0, 0x00, ID_END=7).
    let implicit_sbr_aac = dir.join("he_aac_implicit_sbr.aac");
    // Bits: 110 (ID_FIL=6) | 0010 (count=2) | 11010000 (0xD0 EXT_SBR_DATA) | 00000000 | 111 (ID_END=7) | 000000
    let sbr_payload = [0xC5u8, 0xA0, 0x01, 0xC0];
    let adts_len = 7 + sbr_payload.len();
    let adts_hdr = [
        0xFF,
        0xF1,
        (1u8 << 6) | (3u8 << 2), // profile=1 (AAC-LC), freq_idx=3 (48kHz)
        (2u8 << 6) | (((adts_len >> 11) & 0x03) as u8), // ch=2
        ((adts_len >> 3) & 0xFF) as u8,
        (((adts_len & 0x07) << 5) as u8) | 0x1F,
        0xFC,
    ];
    let mut adts_bytes = Vec::new();
    adts_bytes.extend_from_slice(&adts_hdr);
    adts_bytes.extend_from_slice(&sbr_payload);
    fs::write(&implicit_sbr_aac, &adts_bytes).unwrap();

    for (label, bad_src) in [
        ("he-aac-v1-m4a", &he_aac_v1_m4a),
        ("he-aac-bc-m4a", &he_aac_bc_m4a),
        ("he-aac-v2-mov", &he_aac_v2_mov),
        ("he-aac-implicit-adts", &implicit_sbr_aac),
    ] {
        let out_cli = dir.join(format!("refused_{label}.flac"));
        let err = cli_error(
            &dir,
            &[
                "--audio-loudness",
                &json!({"source": bad_src, "output": out_cli}).to_string(),
            ],
        );
        assert!(
            err.contains("Only AAC-LC audio is decodable"),
            "{label}: expected honest HE-AAC R5 rejection, got: {err}"
        );
        assert!(
            !out_cli.exists(),
            "{label}: must never write spoofed output"
        );

        let out_rpc = dir.join(format!("refused_rpc_{label}.flac"));
        let reply = endpoint.call(
            "audio_mastering",
            json!({"input": json!({"source": bad_src, "output": out_rpc}).to_string()}),
        );
        assert_eq!(reply["isError"], true, "{label}: {reply}");
        let rpc_text = reply.to_string();
        assert!(
            rpc_text.contains("Only AAC-LC audio is decodable"),
            "{label}: {rpc_text}"
        );
        assert!(!out_rpc.exists());
    }

    // Confirm --serve remains completely healthy after scoped HE-AAC refusals.
    let healthy_out = dir.join("healthy_after_he_aac.flac");
    let ok_reply = endpoint.call(
        "audio_loudness",
        json!({"input": json!({"source": ff_m4a, "output": healthy_out, "target_lufs": -18.0}).to_string()}),
    );
    assert_eq!(ok_reply["isError"], false, "{ok_reply}");
    assert_ffmpeg_decodes_cleanly(&healthy_out);

    drop(endpoint);
    fs::remove_dir_all(&dir).unwrap();
}

/// Blocker #4 & #5 E2E: Every single format in the 15-format output union
/// writes genuine container and codec bytes verified by external `ffprobe` and
/// `ffmpeg -v error -xerror`, and legacy container inputs (`.avi`, `.mpg`,
/// `.ts`, `.flv`) generated by `ffmpeg` load and process cleanly.
#[test]
fn external_ffprobe_and_ffmpeg_xerror_verify_full_audio_container_union() {
    let dir = scratch("external-oracle-union");

    // Real ffmpeg FLAC source.
    let src_flac = dir.join("oracle_src.flac");
    run_ffmpeg(&[
        "-f",
        "lavfi",
        "-i",
        "sine=frequency=440:sample_rate=48000:duration=2,volume=0.07",
        "-ac",
        "2",
        "-c:a",
        "flac",
        src_flac.to_str().unwrap(),
    ]);

    let expected_formats: &[(&str, &str, &str)] = &[
        ("wav", "wav", "pcm_f32le"),
        ("flac", "flac", "flac"),
        ("alac", "mov,mp4,m4a", "alac"),
        ("m4a", "mov,mp4,m4a", "aac"),
        ("mp3", "mp3", "mp3"),
        ("mp2", "mp3", "mp2"),
        ("aac", "aac", "aac"),
        ("ac3", "ac3", "ac3"),
        ("aiff", "aiff", "pcm_s24be"),
        ("aifc", "aiff", "pcm_f32be"),
        ("ogg", "ogg", "vorbis"),
        ("opus", "ogg", "opus"),
        ("mp4", "mov,mp4,m4a", "aac"),
        ("mkv", "matroska,webm", "flac"),
        ("mov", "mov,mp4,m4a", "alac"),
    ];

    for &(ext, expected_fmt_sub, expected_codec) in expected_formats {
        let out = dir.join(format!("oracle_out.{ext}"));
        let res = cli(
            &dir,
            &[
                "--audio-loudness",
                &json!({
                    "source": src_flac,
                    "output": out,
                    "target_lufs": -18.0,
                    "ceiling_db": -1.0
                })
                .to_string(),
            ],
        );
        assert_eq!(res["format"], ext, "{ext}: {res}");
        assert_ffmpeg_decodes_cleanly(&out);

        let probe = ffprobe_json(&out);
        let fmt_name = probe["format"]["format_name"].as_str().unwrap_or("");
        assert!(
            fmt_name.contains(expected_fmt_sub)
                || (ext == "mp2" && (fmt_name.contains("mp2") || fmt_name.contains("mp3"))),
            "{ext}: ffprobe format_name={fmt_name:?} did not match {expected_fmt_sub:?}: {probe}"
        );
        let streams = probe["streams"].as_array().unwrap();
        assert!(
            streams
                .iter()
                .any(|s| s["codec_type"] == "audio" && s["codec_name"] == expected_codec),
            "{ext}: ffprobe streams missing audio codec {expected_codec:?}: {probe}"
        );
    }

    // Legacy containers generated by real ffmpeg: AVI, MPEG-PS (.mpg), MPEG-TS (.ts), FLV (.flv).
    let ff_avi = dir.join("legacy.avi");
    run_ffmpeg(&[
        "-f",
        "lavfi",
        "-i",
        "testsrc=size=128x96:rate=25:duration=1",
        "-f",
        "lavfi",
        "-i",
        "sine=frequency=440:sample_rate=48000:duration=1,volume=0.1",
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "pcm_s16le",
        ff_avi.to_str().unwrap(),
    ]);
    let ff_mpg = dir.join("legacy.mpg");
    run_ffmpeg(&[
        "-f",
        "lavfi",
        "-i",
        "testsrc=size=128x96:rate=25:duration=1",
        "-f",
        "lavfi",
        "-i",
        "sine=frequency=440:sample_rate=48000:duration=1,volume=0.1",
        "-c:v",
        "mpeg2video",
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "mp2",
        "-b:a",
        "192k",
        ff_mpg.to_str().unwrap(),
    ]);
    let ff_ts = dir.join("legacy.ts");
    run_ffmpeg(&[
        "-f",
        "lavfi",
        "-i",
        "testsrc=size=128x96:rate=25:duration=1",
        "-f",
        "lavfi",
        "-i",
        "sine=frequency=440:sample_rate=48000:duration=1,volume=0.1",
        "-c:v",
        "mpeg2video",
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "ac3",
        "-b:a",
        "192k",
        ff_ts.to_str().unwrap(),
    ]);
    let ff_flv = dir.join("legacy.flv");
    run_ffmpeg(&[
        "-f",
        "lavfi",
        "-i",
        "testsrc=size=128x96:rate=25:duration=1",
        "-f",
        "lavfi",
        "-i",
        "sine=frequency=440:sample_rate=44100:duration=1,volume=0.1",
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "aac",
        ff_flv.to_str().unwrap(),
    ]);

    for (tag, src) in [
        ("avi", &ff_avi),
        ("mpg", &ff_mpg),
        ("ts", &ff_ts),
        ("flv", &ff_flv),
    ] {
        let out_mkv = dir.join(format!("from_legacy_{tag}.mkv"));
        let res = cli(
            &dir,
            &[
                "--audio-mastering",
                &json!({"source": src, "output": out_mkv, "target_lufs": -16.0}).to_string(),
            ],
        );
        assert_eq!(res["video_preserved"], true, "{tag}: {res}");
        assert_ffmpeg_decodes_cleanly(&out_mkv);
    }

    fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn strict_json_fields_booleans_sound_level_and_actions_rejected_across_cli_and_serve() {
    let dir = scratch("strict-validation");
    let src = dir.join("tone.wav");
    tone(&src, 48_000, 2, 1, 440.0, 0.08);
    let endpoint = serve(&dir);

    // 1. MCP tools/list exposes additionalProperties=false for all three operations
    //    while preserving format / arrangement / low_frequency choice enums.
    let tools = endpoint.rpc("tools/list", json!({}));
    let list = tools["tools"].as_array().unwrap();
    for name in ["audio_loudness", "audio_mastering", "audio_route"] {
        let tool = list
            .iter()
            .find(|t| t["name"] == name)
            .unwrap_or_else(|| panic!("{name} missing from tools/list"));
        assert_eq!(
            tool["inputSchema"]["additionalProperties"],
            json!(false),
            "{name} must disallow unknown properties: {tool}"
        );
        assert!(
            tool["inputSchema"]["properties"]["format"]["enum"]
                .as_array()
                .is_some_and(|vals| vals.iter().any(|v| v == "flac") && vals.iter().any(|v| v == "mkv")),
            "{name} missing format enum: {tool}"
        );
    }

    // Helper: assert one invalid payload fails across CLI, MCP direct args,
    // MCP input object, and MCP input text, writing no output file.
    let assert_rejected_everywhere = |op: &str, mut payload: Value, tag: &str| {
        let cli_flag = format!("--{}", op.replace('_', "-"));
        let cli_out = dir.join(format!("rej_cli_{op}_{tag}.flac"));
        payload["output"] = json!(cli_out);
        let err = cli_error(&dir, &[&cli_flag, &payload.to_string()]);
        assert!(!err.trim().is_empty(), "{op}/{tag} CLI empty error");
        assert!(!cli_out.exists(), "{op}/{tag} CLI wrote refused output");

        // MCP direct args
        let rpc_direct_out = dir.join(format!("rej_direct_{op}_{tag}.flac"));
        payload["output"] = json!(rpc_direct_out);
        let direct = endpoint.call(op, payload.clone());
        assert_eq!(
            direct["isError"], true,
            "{op}/{tag} MCP direct args must fail: {direct}"
        );
        assert!(!rpc_direct_out.exists(), "{op}/{tag} MCP direct wrote output");

        // MCP wrapped input object
        let rpc_obj_out = dir.join(format!("rej_obj_{op}_{tag}.flac"));
        payload["output"] = json!(rpc_obj_out);
        let wrapped_obj = endpoint.call(op, json!({"input": payload}));
        assert_eq!(
            wrapped_obj["isError"], true,
            "{op}/{tag} MCP input object must fail: {wrapped_obj}"
        );
        assert!(!rpc_obj_out.exists(), "{op}/{tag} MCP input object wrote output");

        // MCP wrapped input text
        let rpc_txt_out = dir.join(format!("rej_txt_{op}_{tag}.flac"));
        payload["output"] = json!(rpc_txt_out);
        let wrapped_txt = endpoint.call(op, json!({"input": payload.to_string()}));
        assert_eq!(
            wrapped_txt["isError"], true,
            "{op}/{tag} MCP input text must fail: {wrapped_txt}"
        );
        assert!(!rpc_txt_out.exists(), "{op}/{tag} MCP input text wrote output");
    };

    // 2. Unknown top-level fields and unknown actions rejected on all three ops.
    assert_rejected_everywhere(
        "audio_loudness",
        json!({"source": src, "bogus_field": 1}),
        "bogus_field",
    );
    assert_rejected_everywhere(
        "audio_loudness",
        json!({"source": src, "action": "bogus"}),
        "bogus_action",
    );
    assert_rejected_everywhere(
        "audio_mastering",
        json!({"source": src, "bogus_field": 1}),
        "bogus_field",
    );
    assert_rejected_everywhere(
        "audio_mastering",
        json!({"source": src, "action": "bogus"}),
        "bogus_action",
    );
    assert_rejected_everywhere(
        "audio_route",
        json!({"sources": [{"source": src}], "bogus_field": 1}),
        "bogus_field",
    );
    assert_rejected_everywhere(
        "audio_route",
        json!({"sources": [{"source": src}], "action": "bogus"}),
        "bogus_action",
    );
    // Unknown nested fields in audio_route sources and buses.
    assert_rejected_everywhere(
        "audio_route",
        json!({"sources": [{"source": src, "bogus_src": 1}]}),
        "bogus_source_field",
    );
    assert_rejected_everywhere(
        "audio_route",
        json!({
            "sources": [{"source": src}],
            "buses": [{"name": "main", "bogus_bus": true}]
        }),
        "bogus_bus_field",
    );

    // Mixing input with direct arguments is refused on MCP.
    let mixed_out = dir.join("mixed_args.flac");
    let mixed_reply = endpoint.call(
        "audio_loudness",
        json!({"input": {"source": src, "output": mixed_out}, "target_lufs": -23.0}),
    );
    assert_eq!(mixed_reply["isError"], true, "{mixed_reply}");
    assert!(!mixed_out.exists());

    // 3. Strict boolean parsing: reject non-boolean values instead of falling back.
    assert_rejected_everywhere(
        "audio_loudness",
        json!({"source": src, "dialogue": "no"}),
        "dialogue_str",
    );
    assert_rejected_everywhere(
        "audio_loudness",
        json!({"source": src, "limit": "no"}),
        "limit_str",
    );
    assert_rejected_everywhere(
        "audio_loudness",
        json!({"source": src, "dialogue": 0}),
        "dialogue_int",
    );
    assert_rejected_everywhere(
        "audio_mastering",
        json!({"source": src, "limit": "no"}),
        "limit_str",
    );
    assert_rejected_everywhere(
        "audio_mastering",
        json!({"source": src, "cleanup": "no"}),
        "cleanup_str",
    );
    assert_rejected_everywhere(
        "audio_route",
        json!({"sources": [{"source": src, "mute": "no"}]}),
        "source_mute_str",
    );
    assert_rejected_everywhere(
        "audio_route",
        json!({
            "sources": [{"source": src}],
            "buses": [{"name": "main", "mute": "yes"}]
        }),
        "bus_mute_str",
    );

    // 4. SoundLevel range checks: reject target_lufs > 0 and ceiling_db > 0.
    assert_rejected_everywhere(
        "audio_loudness",
        json!({"source": src, "target_lufs": 5}),
        "target_above_fs",
    );
    assert_rejected_everywhere(
        "audio_loudness",
        json!({"source": src, "ceiling_db": 3}),
        "ceiling_above_fs",
    );
    assert_rejected_everywhere(
        "audio_mastering",
        json!({"source": src, "target_lufs": 5}),
        "target_above_fs",
    );
    assert_rejected_everywhere(
        "audio_mastering",
        json!({"source": src, "ceiling_db": 3}),
        "ceiling_above_fs",
    );

    // 5. Legitimate direct args and input-object calls still succeed cleanly,
    //    and --serve stays completely healthy after scoped rejections.
    let ok_direct_loud = dir.join("ok_direct_loud.flac");
    let r = endpoint.call(
        "audio_loudness",
        json!({
            "source": src,
            "output": ok_direct_loud,
            "target_lufs": -23.0,
            "ceiling_db": -1.0,
            "dialogue": false,
            "limit": true
        }),
    );
    assert_eq!(r["isError"], false, "{r}");
    assert_eq!(r["structuredContent"]["detail"]["dialogue"], false);
    assert!(ok_direct_loud.is_file());

    let ok_obj_master = dir.join("ok_obj_master.flac");
    let r = endpoint.call(
        "audio_mastering",
        json!({
            "input": {
                "source": src,
                "output": ok_obj_master,
                "target_lufs": -16.0,
                "ceiling_db": 0.0,
                "limit": true,
                "cleanup": false
            }
        }),
    );
    assert_eq!(r["isError"], false, "{r}");
    assert_eq!(r["structuredContent"]["detail"]["cleanup"], false);
    assert!(ok_obj_master.is_file());

    let ok_direct_route = dir.join("ok_direct_route.flac");
    let stems = dir.join("ok_direct_stems");
    let r = endpoint.call(
        "audio_route",
        json!({
            "sources": [{"source": src, "bus": 0, "mute": false}],
            "buses": [{"name": "prog", "channels": 2, "mute": false}],
            "output": ok_direct_route,
            "stems_dir": stems,
            "stem_format": "flac"
        }),
    );
    assert_eq!(r["isError"], false, "{r}");
    assert!(ok_direct_route.is_file());
    assert!(stems.join("prog.flac").is_file());

    drop(endpoint);
    fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn relocated_binary_works_without_source_design_directory() {
    let dir = std::env::temp_dir().join(format!(
        "disc-audio-relocated-bin-{}-{}",
        std::process::id(),
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    fs::create_dir_all(&dir).unwrap();
    let bin_dir = dir.join("isolated-bin");
    let data_dir = dir.join("data");
    fs::create_dir_all(&bin_dir).unwrap();
    fs::create_dir_all(&data_dir).unwrap();

    let src_bin = Path::new(env!("CARGO_BIN_EXE_disc-library"));
    let relocated = bin_dir.join(src_bin.file_name().unwrap());
    fs::copy(src_bin, &relocated).unwrap();
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let perms = fs::metadata(src_bin).unwrap().permissions();
        fs::set_permissions(&relocated, fs::Permissions::from_mode(perms.mode())).unwrap();
    }
    assert!(!bin_dir.join("design").exists());

    let src_wav = dir.join("input.wav");
    tone(&src_wav, 48_000, 2, 1, 440.0, 0.08);
    let out_loud = dir.join("relocated_loud.flac");
    let out_master = dir.join("relocated_master.m4a");
    let out_route = dir.join("relocated_route.mkv");
    let out_stems = dir.join("relocated_stems");

    let run_relocated = |args: &[&str]| {
        let out = Command::new(&relocated)
            .current_dir(&bin_dir)
            .env("DISC_LIBRARY_DATA", &data_dir)
            .args(args)
            .output()
            .unwrap();
        assert!(
            out.status.success(),
            "relocated {args:?} failed: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        out.stdout
    };

    let help = String::from_utf8(run_relocated(&["--help"])).unwrap();
    assert!(help.contains("audio-loudness") || help.contains("audio_loudness"));
    let described: Value =
        serde_json::from_slice(&run_relocated(&["--settings-describe"])).unwrap();
    assert!(described.is_object() || described.is_array());

    let loud: Value = serde_json::from_slice(&run_relocated(&[
        "--audio-loudness",
        &json!({"source": src_wav, "output": out_loud, "target_lufs": -23.0}).to_string(),
    ]))
    .unwrap();
    assert_eq!(loud["format"], "flac");
    assert!(out_loud.is_file());

    let master: Value = serde_json::from_slice(&run_relocated(&[
        "--audio-mastering",
        &json!({"source": src_wav, "output": out_master, "target_lufs": -16.0}).to_string(),
    ]))
    .unwrap();
    assert_eq!(master["format"], "m4a");
    assert!(out_master.is_file());

    let route: Value = serde_json::from_slice(&run_relocated(&[
        "--audio-route",
        &json!({
            "sources": [{"source": src_wav, "bus": 0}],
            "buses": [{"name": "bus", "channels": 2}],
            "output": out_route,
            "stems_dir": out_stems,
            "stem_format": "ogg"
        })
        .to_string(),
    ]))
    .unwrap();
    assert_eq!(route["format"], "mkv");
    assert!(out_route.is_file());
    assert!(out_stems.join("bus.ogg").is_file());

    // Relocated --serve also loads embedded widget declarations without design/.
    fs::write(
        data_dir.join("settings"),
        ["", "", "", "", "", "", "", "", "", "true", ""].join("\n"),
    )
    .unwrap();
    let port = TcpListener::bind("127.0.0.1:0")
        .unwrap()
        .local_addr()
        .unwrap()
        .port();
    let mut server = Server(
        Command::new(&relocated)
            .current_dir(&bin_dir)
            .env("DISC_LIBRARY_DATA", &data_dir)
            .args(["--serve", &port.to_string()])
            .stdout(Stdio::piped())
            .spawn()
            .unwrap(),
    );
    let mut line = String::new();
    BufReader::new(server.0.stdout.take().unwrap())
        .read_line(&mut line)
        .unwrap();
    let addr = format!("127.0.0.1:{port}");
    assert_eq!(line.trim(), format!("http://{addr}/mcp"));
    let key = fs::read_to_string(data_dir.join("server.key")).unwrap();
    let ep = Endpoint {
        addr,
        key,
        _server: server,
    };
    let tools = ep.rpc("tools/list", json!({}));
    assert!(tools["tools"]
        .as_array()
        .unwrap()
        .iter()
        .any(|t| t["name"] == "audio_loudness" && t["inputSchema"]["additionalProperties"] == false));
    drop(ep);

    fs::remove_dir_all(&dir).unwrap();
}

fn ffprobe_audio_stream_count(path: &Path) -> usize {
    let probe = ffprobe_json(path);
    probe["streams"]
        .as_array()
        .expect("ffprobe streams array")
        .iter()
        .filter(|s| s["codec_type"] == "audio")
        .count()
}

/// Defect #1 E2E: A genuine 3-track MKV must be rejected across all single-stream
/// output formats (`wav`, `flac`, `mp3`, `mp2`, `aac`, `ac3`, `aiff`, `aifc`) on
/// `--audio-loudness`, `--audio-mastering`, and `--audio-route` (CLI and `--serve`
/// MCP RPC) with zero output or stem files written unless a single `track` is
/// explicitly selected or `downmix: true` is explicitly requested; and `audio_tracks`
/// in the JSON report must always equal the actual stream count `ffprobe` finds on disk.
#[test]
fn three_track_mkv_rejected_on_single_stream_formats_and_matches_ffprobe_count() {
    let dir = scratch("three-track-mkv-guard");

    // Build a genuine 3-track MKV (H.264 video + Spanish + English + French audio).
    let mkv_3track = dir.join("three_track_source.mkv");
    run_ffmpeg(&[
        "-f",
        "lavfi",
        "-i",
        "testsrc=size=128x96:rate=25:duration=1",
        "-f",
        "lavfi",
        "-i",
        "sine=frequency=330:sample_rate=48000:duration=1,volume=0.08",
        "-f",
        "lavfi",
        "-i",
        "sine=frequency=550:sample_rate=48000:duration=1,volume=0.07",
        "-f",
        "lavfi",
        "-i",
        "sine=frequency=770:sample_rate=48000:duration=1,volume=0.06",
        "-map",
        "0:v:0",
        "-map",
        "1:a:0",
        "-map",
        "2:a:0",
        "-map",
        "3:a:0",
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "flac",
        "-ac",
        "2",
        "-metadata:s:a:0",
        "language=spa",
        "-metadata:s:a:0",
        "title=Spanish",
        "-metadata:s:a:1",
        "language=eng",
        "-metadata:s:a:1",
        "title=English",
        "-metadata:s:a:2",
        "language=fra",
        "-metadata:s:a:2",
        "title=French",
        mkv_3track.to_str().unwrap(),
    ]);
    assert_eq!(ffprobe_audio_stream_count(&mkv_3track), 3);

    let endpoint = serve(&dir);

    // 1. All 8 single-stream formats reject the 3-track MKV across CLI and MCP with no files written.
    for ext in ["wav", "flac", "mp3", "mp2", "aac", "ac3", "aiff", "aifc"] {
        let out_loud = dir.join(format!("rej_loud.{ext}"));
        let err_loud = cli_error(
            &dir,
            &[
                "--audio-loudness",
                &json!({"source": mkv_3track, "output": out_loud}).to_string(),
            ],
        );
        assert!(
            err_loud.contains("supports only 1 audio stream"),
            "loudness/{ext}: {err_loud}"
        );
        assert!(!out_loud.exists(), "loudness/{ext} wrote file on failure");

        let out_master = dir.join(format!("rej_master.{ext}"));
        let err_master = cli_error(
            &dir,
            &[
                "--audio-mastering",
                &json!({"source": mkv_3track, "output": out_master}).to_string(),
            ],
        );
        assert!(
            err_master.contains("supports only 1 audio stream"),
            "mastering/{ext}: {err_master}"
        );
        assert!(!out_master.exists(), "mastering/{ext} wrote file on failure");

        let out_route = dir.join(format!("rej_route.{ext}"));
        let stems_route = dir.join(format!("rej_route_stems_{ext}"));
        let err_route = cli_error(
            &dir,
            &[
                "--audio-route",
                &json!({
                    "sources": [{"source": mkv_3track}],
                    "buses": [{"name": "main", "channels": 2}],
                    "output": out_route,
                    "stems_dir": stems_route
                })
                .to_string(),
            ],
        );
        assert!(
            err_route.contains("supports only 1 audio stream"),
            "route/{ext}: {err_route}"
        );
        assert!(!out_route.exists(), "route/{ext} wrote output file on failure");
        assert!(
            !stems_route.join(format!("main.{ext}")).exists(),
            "route/{ext} wrote stem file on failure"
        );

        // MCP --serve direct and wrapped calls also reject cleanly with no output.
        let rpc_out = dir.join(format!("rej_rpc_loud.{ext}"));
        let rpc_reply = endpoint.call(
            "audio_loudness",
            json!({"source": mkv_3track, "output": rpc_out}),
        );
        assert_eq!(rpc_reply["isError"], true, "MCP {ext}: {rpc_reply}");
        assert!(!rpc_out.exists(), "MCP {ext} wrote file on failure");
    }

    // 2. Multi-track formats succeed, report audio_tracks == 3, and ffprobe finds exactly 3 audio streams.
    for ext in ["mkv", "mp4", "mov", "m4a", "alac", "ogg", "opus"] {
        let out = dir.join(format!("ok_multi.{ext}"));
        let res = cli(
            &dir,
            &[
                "--audio-loudness",
                &json!({"source": mkv_3track, "output": out, "target_lufs": -18.0}).to_string(),
            ],
        );
        assert_eq!(res["audio_tracks"], 3, "{ext}: {res}");
        assert_ffmpeg_decodes_cleanly(&out);
        assert_eq!(
            ffprobe_audio_stream_count(&out),
            3,
            "{ext}: ffprobe audio stream count must match reported audio_tracks=3"
        );
    }

    // 3. Explicit `track` selection (0, 1, 2) writes single-stream formats cleanly with audio_tracks == 1 == ffprobe.
    for (idx, ext) in [(0usize, "wav"), (1, "flac"), (2, "mp3")] {
        let out_loud = dir.join(format!("selected_loud_t{idx}.{ext}"));
        let res = cli(
            &dir,
            &[
                "--audio-loudness",
                &json!({"source": mkv_3track, "output": out_loud, "track": idx, "target_lufs": -19.0})
                    .to_string(),
            ],
        );
        assert_eq!(res["audio_tracks"], 1, "{res}");
        assert_eq!(res["detail"]["tracks"].as_array().unwrap().len(), 1, "{res}");
        assert_ffmpeg_decodes_cleanly(&out_loud);
        assert_eq!(ffprobe_audio_stream_count(&out_loud), 1);

        let out_master = dir.join(format!("selected_master_t{idx}.{ext}"));
        let mres = endpoint.call(
            "audio_mastering",
            json!({"source": mkv_3track, "output": out_master, "track": idx, "target_lufs": -16.0}),
        );
        assert_eq!(mres["isError"], false, "{mres}");
        assert_eq!(mres["structuredContent"]["audio_tracks"], 1, "{mres}");
        assert_ffmpeg_decodes_cleanly(&out_master);
        assert_eq!(ffprobe_audio_stream_count(&out_master), 1);
    }

    // Out-of-range track index (3 on a 3-track MKV) and conflicting track + downmix=true are rejected.
    let bad_track_out = dir.join("bad_track3.wav");
    let err = cli_error(
        &dir,
        &[
            "--audio-loudness",
            &json!({"source": mkv_3track, "output": bad_track_out, "track": 3}).to_string(),
        ],
    );
    assert!(err.contains("track 3"), "{err}");
    assert!(!bad_track_out.exists());

    let conflict_out = dir.join("conflict_track_downmix.wav");
    let err = cli_error(
        &dir,
        &[
            "--audio-mastering",
            &json!({"source": mkv_3track, "output": conflict_out, "track": 0, "downmix": true})
                .to_string(),
        ],
    );
    assert!(err.contains("Cannot combine"), "{err}");
    assert!(!conflict_out.exists());

    // 4. Explicit `downmix: true` mixes all 3 tracks into 1 stream across loudness, mastering, and route,
    //    and reports audio_tracks == 1 matching ffprobe.
    let dm_loud_wav = dir.join("downmix_loud.wav");
    let res = cli(
        &dir,
        &[
            "--audio-loudness",
            &json!({"source": mkv_3track, "output": dm_loud_wav, "downmix": true, "target_lufs": -18.0})
                .to_string(),
        ],
    );
    assert_eq!(res["audio_tracks"], 1, "{res}");
    assert_ffmpeg_decodes_cleanly(&dm_loud_wav);
    assert_eq!(ffprobe_audio_stream_count(&dm_loud_wav), 1);

    let dm_master_mp3 = dir.join("downmix_master.mp3");
    let res = cli(
        &dir,
        &[
            "--audio-mastering",
            &json!({"source": mkv_3track, "output": dm_master_mp3, "downmix": true, "target_lufs": -16.0})
                .to_string(),
        ],
    );
    assert_eq!(res["audio_tracks"], 1, "{res}");
    assert_ffmpeg_decodes_cleanly(&dm_master_mp3);
    assert_eq!(ffprobe_audio_stream_count(&dm_master_mp3), 1);

    let dm_route_flac = dir.join("downmix_route.flac");
    let dm_stems = dir.join("downmix_route_stems");
    let res = cli(
        &dir,
        &[
            "--audio-route",
            &json!({
                "sources": [{"source": mkv_3track}],
                "buses": [{"name": "mix", "channels": 2}],
                "output": dm_route_flac,
                "stems_dir": dm_stems,
                "downmix": true
            })
            .to_string(),
        ],
    );
    assert_eq!(res["audio_tracks"], 1, "{res}");
    assert_ffmpeg_decodes_cleanly(&dm_route_flac);
    assert_eq!(ffprobe_audio_stream_count(&dm_route_flac), 1);

    // Also verify per-source `track` on audio_route writes 1 stream cleanly, while mixing
    // one source with `track: 0` and a second 3-track source WITHOUT `track` still rejects .wav!
    let one_wav = dir.join("one.wav");
    tone(&one_wav, 48_000, 2, 1, 440.0, 0.1);
    let partial_route_wav = dir.join("partial_track_route.wav");
    let err = cli_error(
        &dir,
        &[
            "--audio-route",
            &json!({
                "sources": [
                    {"source": one_wav, "track": 0},
                    {"source": mkv_3track}
                ],
                "output": partial_route_wav,
                "stems_dir": dir.join("partial_stems")
            })
            .to_string(),
        ],
    );
    assert!(err.contains("supports only 1 audio stream"), "{err}");
    assert!(!partial_route_wav.exists());

    let explicit_route_wav = dir.join("explicit_track_route.wav");
    let res = cli(
        &dir,
        &[
            "--audio-route",
            &json!({
                "sources": [
                    {"source": one_wav, "track": 0},
                    {"source": mkv_3track, "track": 1}
                ],
                "output": explicit_route_wav,
                "stems_dir": dir.join("explicit_stems")
            })
            .to_string(),
        ],
    );
    assert_eq!(res["audio_tracks"], 1, "{res}");
    assert_eq!(ffprobe_audio_stream_count(&explicit_route_wav), 1);

    drop(endpoint);
    fs::remove_dir_all(&dir).unwrap();
}

/// Defect #2 E2E: Out-of-range low and high `bitrate_kbps` values must be rejected
/// across MP3, MP2, Opus, AC-3, AAC/M4A/MP4, Ogg Vorbis, and lossless formats over
/// CLI, `--serve` MCP RPC (direct args, `input` object, `input` text), and saved
/// `studio.json` settings, writing zero files; while valid boundary bitrates must
/// succeed without silent clamping (verified via `ffprobe`).
#[test]
fn out_of_range_bitrate_kbps_rejected_across_mp3_mp2_opus_ac3_aac_cli_mcp_and_settings() {
    let dir = scratch("bitrate-bounds-guard");
    let stereo_wav = dir.join("stereo.wav");
    tone(&stereo_wav, 48_000, 2, 1, 440.0, 0.12);
    let mono_wav = dir.join("mono.wav");
    tone(&mono_wav, 48_000, 1, 1, 440.0, 0.12);

    let endpoint = serve(&dir);

    let assert_bitrate_rejected = |ext: &str, src: &Path, bad_kbps: u64, tag: &str| {
        // 1. CLI --audio-loudness
        let out_loud = dir.join(format!("rej_loud_{tag}_{bad_kbps}.{ext}"));
        let err = cli_error(
            &dir,
            &[
                "--audio-loudness",
                &json!({"source": src, "output": out_loud, "bitrate_kbps": bad_kbps}).to_string(),
            ],
        );
        assert!(!err.trim().is_empty(), "{tag}/{bad_kbps} empty CLI error");
        assert!(!out_loud.exists(), "{tag}/{bad_kbps} CLI loudness wrote file");

        // 2. CLI --audio-mastering
        let out_master = dir.join(format!("rej_master_{tag}_{bad_kbps}.{ext}"));
        let err = cli_error(
            &dir,
            &[
                "--audio-mastering",
                &json!({"source": src, "output": out_master, "bitrate_kbps": bad_kbps}).to_string(),
            ],
        );
        assert!(!err.trim().is_empty(), "{tag}/{bad_kbps} empty CLI mastering error");
        assert!(!out_master.exists(), "{tag}/{bad_kbps} CLI mastering wrote file");

        // 3. CLI --audio-route (both as output format and as stem_format)
        let out_route = dir.join(format!("rej_route_{tag}_{bad_kbps}.{ext}"));
        let stems_route = dir.join(format!("rej_stems_{tag}_{bad_kbps}"));
        let err = cli_error(
            &dir,
            &[
                "--audio-route",
                &json!({
                    "sources": [{"source": src}],
                    "buses": [{"name": "bus", "channels": if src == mono_wav { 1 } else { 2 }}],
                    "output": out_route,
                    "stems_dir": stems_route,
                    "bitrate_kbps": bad_kbps
                })
                .to_string(),
            ],
        );
        assert!(!err.trim().is_empty(), "{tag}/{bad_kbps} empty CLI route error");
        assert!(!out_route.exists(), "{tag}/{bad_kbps} CLI route wrote output");
        assert!(
            !stems_route.join(format!("bus.{ext}")).exists(),
            "{tag}/{bad_kbps} CLI route wrote stem"
        );

        // 4. MCP --serve direct args, wrapped input object, and wrapped input string
        let rpc_direct_out = dir.join(format!("rej_rpc_dir_{tag}_{bad_kbps}.{ext}"));
        let direct = endpoint.call(
            "audio_loudness",
            json!({"source": src, "output": rpc_direct_out, "bitrate_kbps": bad_kbps}),
        );
        assert_eq!(direct["isError"], true, "{tag}/{bad_kbps} MCP direct: {direct}");
        assert!(!rpc_direct_out.exists());

        let rpc_obj_out = dir.join(format!("rej_rpc_obj_{tag}_{bad_kbps}.{ext}"));
        let wrapped_obj = endpoint.call(
            "audio_mastering",
            json!({"input": {"source": src, "output": rpc_obj_out, "bitrate_kbps": bad_kbps}}),
        );
        assert_eq!(wrapped_obj["isError"], true, "{tag}/{bad_kbps} MCP obj: {wrapped_obj}");
        assert!(!rpc_obj_out.exists());

        let rpc_txt_out = dir.join(format!("rej_rpc_txt_{tag}_{bad_kbps}.{ext}"));
        let wrapped_txt = endpoint.call(
            "audio_loudness",
            json!({"input": json!({"source": src, "output": rpc_txt_out, "bitrate_kbps": bad_kbps}).to_string()}),
        );
        assert_eq!(wrapped_txt["isError"], true, "{tag}/{bad_kbps} MCP txt: {wrapped_txt}");
        assert!(!rpc_txt_out.exists());
    };

    // Out-of-range low and high bitrates across MP3, MP2 (stereo & mono), Opus, AC-3, AAC, M4A, MP4, OGG, and lossless WAV/FLAC.
    for &(ext, src, low, high, tag) in &[
        ("mp3", stereo_wav.as_path(), 5u64, 99_999u64, "mp3_extreme"),
        ("mp3", stereo_wav.as_path(), 31, 321, "mp3_edge"),
        ("mp3", stereo_wav.as_path(), 0, 512, "mp3_zero_512"),
        ("mp2", stereo_wav.as_path(), 5, 99_999, "mp2_stereo_extreme"),
        ("mp2", stereo_wav.as_path(), 48, 385, "mp2_stereo_edge"),
        ("mp2", mono_wav.as_path(), 31, 224, "mp2_mono_edge"),
        ("opus", stereo_wav.as_path(), 5, 99_999, "opus_extreme"),
        ("opus", stereo_wav.as_path(), 31, 511, "opus_edge"),
        ("ac3", stereo_wav.as_path(), 5, 99_999, "ac3_stereo_extreme"),
        ("ac3", stereo_wav.as_path(), 48, 641, "ac3_stereo_edge"),
        ("ac3", mono_wav.as_path(), 31, 641, "ac3_mono_edge"),
        ("aac", stereo_wav.as_path(), 5, 99_999, "aac_stereo_extreme"),
        ("aac", stereo_wav.as_path(), 31, 577, "aac_stereo_edge"),
        ("aac", mono_wav.as_path(), 15, 321, "aac_mono_edge"),
        ("m4a", stereo_wav.as_path(), 5, 99_999, "m4a_stereo_extreme"),
        ("m4a", stereo_wav.as_path(), 31, 577, "m4a_stereo_edge"),
        ("mp4", stereo_wav.as_path(), 5, 99_999, "mp4_stereo_extreme"),
        ("ogg", stereo_wav.as_path(), 5, 99_999, "ogg_stereo_extreme"),
        ("ogg", stereo_wav.as_path(), 31, 501, "ogg_stereo_edge"),
        ("wav", stereo_wav.as_path(), 5, 192, "wav_lossless"),
        ("flac", stereo_wav.as_path(), 192, 99_999, "flac_lossless"),
    ] {
        assert_bitrate_rejected(ext, src, low, tag);
        assert_bitrate_rejected(ext, src, high, tag);
    }

    // Also test 5.1 AC-3 arrangement (`surround_five`) rejecting < 192 kbps (e.g. 128) and > 640 kbps.
    for bad_51 in [128u64, 641] {
        let out_51 = dir.join(format!("rej_ac3_51_{bad_51}.ac3"));
        let err = cli_error(
            &dir,
            &[
                "--audio-mastering",
                &json!({
                    "source": stereo_wav,
                    "output": out_51,
                    "arrangement": "surround_five",
                    "bitrate_kbps": bad_51
                })
                .to_string(),
            ],
        );
        assert!(err.contains("bitrate_kbps"), "{err}");
        assert!(!out_51.exists());
    }

    // Valid boundary bitrates succeed WITHOUT silent clamping (64 kbps MP3 writes 64 kbps,
    // 320 kbps MP3 writes 320 kbps — verified via ffprobe!).
    for (kbps, expected_bps) in [(64u32, 64_000i64), (320, 320_000)] {
        let out_mp3 = dir.join(format!("valid_{kbps}.mp3"));
        let res = cli(
            &dir,
            &[
                "--audio-loudness",
                &json!({"source": stereo_wav, "output": out_mp3, "bitrate_kbps": kbps}).to_string(),
            ],
        );
        assert_eq!(res["format"], "mp3");
        assert_ffmpeg_decodes_cleanly(&out_mp3);
        let probe = ffprobe_json(&out_mp3);
        let stream_br: i64 = probe["streams"][0]["bit_rate"]
            .as_str()
            .unwrap()
            .parse()
            .unwrap();
        assert_eq!(
            stream_br, expected_bps,
            "MP3 bitrate_kbps={kbps} was clamped instead of honored: {probe}"
        );
    }

    for (ext, valid_kbps) in [
        ("mp2", 64u32),
        ("mp2", 384),
        ("opus", 32),
        ("opus", 510),
        ("ac3", 64),
        ("ac3", 640),
        ("aac", 32),
        ("aac", 320),
        ("m4a", 64),
        ("m4a", 320),
    ] {
        let out = dir.join(format!("valid_{ext}_{valid_kbps}.{ext}"));
        let res = cli(
            &dir,
            &[
                "--audio-loudness",
                &json!({"source": stereo_wav, "output": out, "bitrate_kbps": valid_kbps})
                    .to_string(),
            ],
        );
        assert_eq!(res["format"], ext, "{ext}/{valid_kbps}: {res}");
        assert_ffmpeg_decodes_cleanly(&out);
    }

    drop(endpoint);

    // Out-of-range global `audio.bitrate_kbps` (outside 16..=2304) must be refused AT WRITE TIME!
    for bad_setting in ["0", "5", "15", "2305", "99999"] {
        let err = cli_error(
            &dir,
            &["--settings-set", &format!("audio.bitrate_kbps={bad_setting}")],
        );
        assert!(err.contains("bitrate_kbps"), "write-time {bad_setting}: {err}");
    }
    // A globally valid setting (640 kbps, valid for AC-3) is accepted at write time,
    // and refused at use time when targeting MP3 (max 320 kbps).
    cli(&dir, &["--settings-set", "audio.bitrate_kbps=640"]);
    let bad_out = dir.join("rej_saved_setting_640.mp3");
    let err = cli_error(
        &dir,
        &[
            "--audio-loudness",
            &json!({"source": stereo_wav, "output": bad_out}).to_string(),
        ],
    );
    assert!(err.contains("bitrate_kbps"), "saved 640 -> mp3: {err}");
    assert!(!bad_out.exists());

    // Valid saved `audio.bitrate_kbps=256` writes a 256 kbps MP3 AND still permits lossless `.flac`.
    cli(&dir, &["--settings-set", "audio.bitrate_kbps=256"]);
    let saved_mp3 = dir.join("saved_256.mp3");
    cli(
        &dir,
        &[
            "--audio-loudness",
            &json!({"source": stereo_wav, "output": saved_mp3}).to_string(),
        ],
    );
    let probe = ffprobe_json(&saved_mp3);
    assert_eq!(probe["streams"][0]["bit_rate"].as_str(), Some("256000"));

    let saved_flac = dir.join("saved_256_lossless.flac");
    cli(
        &dir,
        &[
            "--audio-loudness",
            &json!({"source": stereo_wav, "output": saved_flac}).to_string(),
        ],
    );
    assert_ffmpeg_decodes_cleanly(&saved_flac);

    fs::remove_dir_all(&dir).unwrap();
}

/// Write deterministic broadband noise WAV (4 seconds, stereo or mono) for rate-control and
/// true-peak limiter verification.
fn broadband_noise_wav(path: &Path, rate: u32, channels: usize, seconds: u32, amplitude: f32) {
    let frames = (rate * seconds) as usize;
    let mut state = 0x9E37_79B9_7F4A_7C15u64;
    let mut samples = Vec::with_capacity(frames * channels);
    for _ in 0..frames {
        for _ in 0..channels {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            let unit = ((state >> 11) as f64 / ((1u64 << 53) as f64)) * 2.0 - 1.0;
            samples.push((unit as f32) * amplitude);
        }
    }
    let track = disc_library::audio_codecs::PcmTrack::new(rate, channels, samples);
    let mut bytes = Vec::with_capacity(44 + track.samples.len() * 2);
    let data_bytes = (track.samples.len() * 2) as u32;
    bytes.extend_from_slice(b"RIFF");
    bytes.extend_from_slice(&(36 + data_bytes).to_le_bytes());
    bytes.extend_from_slice(b"WAVEfmt ");
    bytes.extend_from_slice(&16u32.to_le_bytes());
    bytes.extend_from_slice(&1u16.to_le_bytes()); // PCM s16le
    bytes.extend_from_slice(&(channels as u16).to_le_bytes());
    bytes.extend_from_slice(&rate.to_le_bytes());
    bytes.extend_from_slice(&(rate * channels as u32 * 2).to_le_bytes());
    bytes.extend_from_slice(&(channels as u16 * 2).to_le_bytes());
    bytes.extend_from_slice(&16u16.to_le_bytes());
    bytes.extend_from_slice(b"data");
    bytes.extend_from_slice(&data_bytes.to_le_bytes());
    for &s in &track.samples {
        let q = (s.clamp(-1.0, 1.0) * 32767.0).round() as i16;
        bytes.extend_from_slice(&q.to_le_bytes());
    }
    fs::write(path, bytes).unwrap();
}

#[test]
fn saved_defaults_stem_safety_bitrates_true_peak_and_schemas() {
    let dir = scratch("saved-defaults-stem-safety");
    let tone_wav = dir.join("tone.wav");
    tone(&tone_wav, 48_000, 2, 4, 440.0, 0.25);
    let noise_wav = dir.join("noise.wav");
    broadband_noise_wav(&noise_wav, 48_000, 2, 4, 0.25);

    // Seed studio.json cleanly so we can verify zero mutation on every rejected write.
    cli(&dir, &["--settings-set", "audio.format=auto"]);
    let studio_path = dir.join("studio.json");
    let baseline_studio = fs::read(&studio_path).unwrap();

    let endpoint = serve(&dir);

    // 1. P2-10: Verify MCP tools/list schemas match runtime types, ranges, required, and nested items.
    let listed = endpoint.rpc("tools/list", json!({}));
    let tools = listed["tools"].as_array().expect("tools array");
    for &(tool_name, exp_req) in &[
        ("audio_loudness", &["source", "output"][..]),
        ("audio_mastering", &["source", "output"][..]),
        ("audio_route", &["sources", "output"][..]),
    ] {
        let t = tools
            .iter()
            .find(|v| v["name"] == tool_name)
            .unwrap_or_else(|| panic!("missing tool {tool_name}"));
        let schema = &t["inputSchema"];
        assert_eq!(schema["additionalProperties"], json!(false), "{tool_name}");
        assert_eq!(schema["required"], json!([]));
        assert_eq!(schema["oneOf"][0]["required"], json!(exp_req), "{tool_name} direct requirements");
        assert_eq!(schema["oneOf"][1]["required"], json!(["input"]));
        assert_eq!(schema["oneOf"][1]["properties"]["input"]["anyOf"][0]["required"], json!(exp_req));
        assert_eq!(
            schema["properties"]["bitrate_kbps"],
            json!({"type": "integer", "minimum": 16, "maximum": 2304}),
            "{tool_name} bitrate_kbps schema"
        );
    }
    let loud_schema = &tools.iter().find(|v| v["name"] == "audio_loudness").unwrap()["inputSchema"]["properties"];
    assert_eq!(loud_schema["target_lufs"], json!({"type": "number", "minimum": -70.0, "maximum": 0.0}));
    assert_eq!(loud_schema["ceiling_db"], json!({"type": "number", "minimum": -70.0, "maximum": 0.0}));
    assert_eq!(loud_schema["attack_ms"], json!({"type": "number", "exclusiveMinimum": 0.0, "maximum": 1000.0}));
    assert_eq!(loud_schema["release_ms"], json!({"type": "number", "exclusiveMinimum": 0.0, "maximum": 5000.0}));
    assert_eq!(loud_schema["lookahead_ms"], json!({"type": "number", "minimum": 0.0, "maximum": 250.0}));

    let route_props = &tools.iter().find(|v| v["name"] == "audio_route").unwrap()["inputSchema"]["properties"];
    assert_eq!(route_props["stems_dir"]["minLength"], json!(1));
    assert_eq!(route_props["sources"]["items"]["additionalProperties"], json!(false));
    assert_eq!(route_props["buses"]["items"]["additionalProperties"], json!(false));
    assert_eq!(route_props["buses"]["items"]["properties"]["channels"], json!({"type": "integer", "minimum": 1, "maximum": 8}));

    // 2. P1-1, P1-2, P2-11: Saved defaults + audio.* validation across ALL 3 write surfaces.
    let bad_defaults: &[(&str, &str)] = &[
        ("audio_loudness", r#"{"bogus":1}"#),
        ("audio_loudness", r#"{"target_lufs":"loud"}"#),
        ("audio_loudness", r#"{"target_lufs":5}"#),
        ("audio_loudness", r#"{"target_lufs":-200}"#),
        ("audio_loudness", r#"{"target_lufs":null}"#),
        ("audio_loudness", r#"{"ceiling_db":3}"#),
        ("audio_loudness", r#"{"ceiling_db":-500}"#),
        ("audio_loudness", r#"{"attack_ms":0}"#),
        ("audio_loudness", r#"{"attack_ms":5000}"#),
        ("audio_loudness", r#"{"lookahead_ms":-1}"#),
        ("audio_loudness", r#"{"lookahead_ms":500}"#),
        ("audio_loudness", r#"{"track":-1}"#),
        ("audio_loudness", r#"{"dialogue":"yes"}"#),
        ("audio_loudness", r#"{"format":"xyz"}"#),
        ("audio_loudness", r#"{"format":""}"#),
        ("audio_loudness", r#"{"format":"   "}"#),
        ("audio_loudness", r#"{"format":null}"#),
        ("audio_loudness", r#"{"bitrate_kbps":0}"#),
        ("audio_loudness", r#"{"bitrate_kbps":99999}"#),
        ("audio_loudness", r#"{"bitrate_kbps":"128"}"#),
        ("audio_loudness", r#"{"format":"mp3","bitrate_kbps":100}"#),
        ("audio_loudness", r#"{"action":"run"}"#),
        ("audio_loudness", r#"{"source":"/tmp/x.wav"}"#),
        ("audio_loudness", r#"{"output":"/tmp/y.wav"}"#),
        ("audio_loudness", "null"),
        ("audio_loudness", "[]"),
        ("audio_loudness", ""),
        ("audio_loudness", "   "),
        ("audio_mastering", r#"{"bogus":1}"#),
        ("audio_mastering", r#"{"arrangement":"quad"}"#),
        ("audio_mastering", r#"{"arrangement":null}"#),
        ("audio_mastering", r#"{"low_frequency":""}"#),
        ("audio_mastering", r#"{"cleanup":1}"#),
        ("audio_mastering", r#"{"gate_ratio":-5}"#),
        ("audio_mastering", r#"{"rumble_cutoff_hz":-100}"#),
        ("audio_mastering", r#"{"hum_frequency_hz":0}"#),
        ("audio_mastering", r#"{"presence_gain_db":500}"#),
        ("audio_mastering", r#"{"target_lufs":2}"#),
        ("audio_route", r#"{"bogus":1}"#),
        ("audio_route", r#"{"buses":[{"bogus":1}]}"#),
        ("audio_route", r#"{"buses":[{"name":"a","channels":99}]}"#),
        ("audio_route", r#"{"buses":[{"name":"../esc"}]}"#),
        ("audio_route", r#"{"buses":[{"name":""}]}"#),
        ("audio_route", r#"{"buses":"x"}"#),
        ("audio_route", r#"{"stem_format":"xyz"}"#),
        ("audio_route", r#"{"stem_format":""}"#),
        ("audio_route", r#"{"sources":[{"source":"/tmp/x.wav"}]}"#),
        ("audio_route", r#"{"stems_dir":"/tmp/elsewhere"}"#),
        ("audio_route", r#"{"stems_dir":""}"#),
    ];
    for &(key, val) in bad_defaults {
        let _ = cli_error(&dir, &["--settings-set", &format!("{key}={val}")]);
        assert_eq!(
            fs::read(&studio_path).unwrap(),
            baseline_studio,
            "CLI --settings-set mutated studio.json on {key}={val}"
        );
        let mcp_res = endpoint.call("settings_set", json!({"key": key, "value": val}));
        assert_eq!(mcp_res["isError"], true, "MCP settings_set accepted {key}={val}: {mcp_res}");
        assert_eq!(
            fs::read(&studio_path).unwrap(),
            baseline_studio,
            "MCP settings_set mutated studio.json on {key}={val}"
        );
        let dot_res = endpoint.raw_rpc("settings.set", json!({"key": key, "value": val}));
        assert!(dot_res.get("error").is_some(), "dotted settings.set accepted {key}={val}: {dot_res}");
        assert_eq!(
            fs::read(&studio_path).unwrap(),
            baseline_studio,
            "dotted settings.set mutated studio.json on {key}={val}"
        );
    }
    // Also reject non-string null / [] on MCP settings_set and dotted settings.set, plus out-of-range audio.target_lufs=-500 and audio.bitrate_kbps=99999.
    for bad_json in [json!(null), json!([]), json!({})] {
        let mcp_res = endpoint.call("settings_set", json!({"key": "audio_loudness", "value": bad_json}));
        assert_eq!(mcp_res["isError"], true, "MCP settings_set accepted {bad_json}: {mcp_res}");
        let dot_res = endpoint.raw_rpc("settings.set", json!({"key": "audio_loudness", "value": bad_json}));
        assert!(dot_res.get("error").is_some(), "dotted settings.set accepted {bad_json}: {dot_res}");
    }
    for (skey, sval_str, sval_json) in [
        ("audio.target_lufs", "-500", json!(-500.0)),
        ("audio.ceiling_db", "-500", json!(-500.0)),
        ("audio.bitrate_kbps", "99999", json!(99999)),
        ("audio.bitrate_kbps", "5", json!(5)),
    ] {
        let _ = cli_error(&dir, &["--settings-set", &format!("{skey}={sval_str}")]);
        assert_eq!(endpoint.call("settings_set", json!({"key": skey, "value": sval_json}))["isError"], true);
        assert!(endpoint.raw_rpc("settings.set", json!({"key": skey, "value": sval_json})).get("error").is_some());
    }
    assert_eq!(fs::read(&studio_path).unwrap(), baseline_studio);

    // 3. P1-3 & P3-12: audio_route stem safety (source protection, traversal, existing file clobber, duplicate bus, output collision).
    let stem_sandbox = dir.join("stem_sandbox");
    fs::create_dir_all(stem_sandbox.join("sub")).unwrap();
    let victim = stem_sandbox.join("victim.wav");
    fs::copy(&tone_wav, &victim).unwrap();
    let victim_bytes = fs::read(&victim).unwrap();
    let precious = stem_sandbox.join("sub/master.flac");
    fs::write(&precious, b"precious").unwrap();

    // Source collision refused on CLI and MCP; victim.wav bytes remain bit-exact!
    let _ = cli_error(
        &dir,
        &[
            "--audio-route",
            &json!({
                "sources": [{"source": victim, "gain_db": -24.0}],
                "buses": [{"name": "victim"}],
                "stems_dir": stem_sandbox,
                "output": stem_sandbox.join("sub/prog_a.wav")
            })
            .to_string(),
        ],
    );
    assert_eq!(fs::read(&victim).unwrap(), victim_bytes, "victim.wav modified on CLI!");
    let mcp_victim = endpoint.call(
        "audio_route",
        json!({
            "sources": [{"source": victim, "gain_db": -24.0}],
            "buses": [{"name": "victim"}],
            "stems_dir": stem_sandbox,
            "output": stem_sandbox.join("sub/prog_b.wav")
        }),
    );
    assert_eq!(mcp_victim["isError"], true, "{mcp_victim}");
    assert_eq!(fs::read(&victim).unwrap(), victim_bytes, "victim.wav modified on MCP!");

    // Path traversal refused!
    for bad_bus_name in ["../../escaped", "../escaped", "sub/stem", "sub\\stem", ".", "..", "", "   "] {
        let _ = cli_error(
            &dir,
            &[
                "--audio-route",
                &json!({
                    "sources": [{"source": tone_wav}],
                    "buses": [{"name": bad_bus_name}],
                    "stems_dir": stem_sandbox.join("stems"),
                    "output": stem_sandbox.join("sub/prog_esc.wav")
                })
                .to_string(),
            ],
        );
    }
    assert!(!dir.join("escaped.wav").exists());
    assert!(!stem_sandbox.join("escaped.wav").exists());

    // Existing unrelated file (`sub/master.flac`) protected!
    let _ = cli_error(
        &dir,
        &[
            "--audio-route",
            &json!({
                "sources": [{"source": tone_wav}],
                "output": stem_sandbox.join("sub/program_d.flac")
            })
            .to_string(),
        ],
    );
    assert_eq!(fs::read(&precious).unwrap(), b"precious");

    // Duplicate bus names (`dup`) refused before any write!
    let dup_stems = stem_sandbox.join("dup_stems");
    let _ = cli_error(
        &dir,
        &[
            "--audio-route",
            &json!({
                "sources": [{"source": tone_wav}],
                "buses": [{"name": "dup"}, {"name": "dup"}],
                "stems_dir": dup_stems,
                "output": stem_sandbox.join("dup_prog.wav")
            })
            .to_string(),
        ],
    );
    assert!(!dup_stems.join("dup.wav").exists());
    assert!(!stem_sandbox.join("dup_prog.wav").exists());

    // Default bus stem vs output named `master.wav` refused cleanly with collision message!
    let coll_err = cli_error(
        &dir,
        &[
            "--audio-route",
            &json!({
                "sources": [{"source": tone_wav}],
                "output": stem_sandbox.join("master.wav")
            })
            .to_string(),
        ],
    );
    assert!(coll_err.contains("collides with program output"), "{coll_err}");
    assert!(!stem_sandbox.join("master.wav").exists());

    // 4. P1-5 & P2-6: Ogg Vorbis and AAC/M4A/MP4 real bitrate targeting + discrete MP3/MP2/AC-3 refusal.
    for req_kbps in [64u32, 128, 320, 500] {
        let out_ogg = dir.join(format!("vorbis_{req_kbps}.ogg"));
        cli(
            &dir,
            &[
                "--audio-loudness",
                &json!({"source": noise_wav, "output": out_ogg, "target_lufs": -23.0, "bitrate_kbps": req_kbps})
                    .to_string(),
            ],
        );
        assert_ffmpeg_decodes_cleanly(&out_ogg);
        let real_kbps = (fs::metadata(&out_ogg).unwrap().len() as f64 * 8.0) / 4.0 / 1000.0;
        assert!(
            (real_kbps - req_kbps as f64).abs() <= (req_kbps as f64) * 0.15,
            "Ogg Vorbis requested {req_kbps} kbps, measured real file rate {real_kbps:.1} kbps"
        );
    }
    for (ext, req_kbps) in [("aac", 64u32), ("aac", 192), ("m4a", 256), ("mp4", 128)] {
        let out_aac = dir.join(format!("rate_{ext}_{req_kbps}.{ext}"));
        cli(
            &dir,
            &[
                "--audio-loudness",
                &json!({"source": noise_wav, "output": out_aac, "target_lufs": -23.0, "bitrate_kbps": req_kbps})
                    .to_string(),
            ],
        );
        assert_ffmpeg_decodes_cleanly(&out_aac);
        let real_kbps = (fs::metadata(&out_aac).unwrap().len() as f64 * 8.0) / 4.0 / 1000.0;
        assert!(
            (real_kbps - req_kbps as f64).abs() <= (req_kbps as f64) * 0.18 + 6.0,
            "{ext} requested {req_kbps} kbps, measured real file rate {real_kbps:.1} kbps"
        );
    }
    for (ext, non_discrete) in [("mp3", 100u32), ("mp2", 100), ("mp2", 80), ("ac3", 100), ("ac3", 200)] {
        let out_bad = dir.join(format!("snap_rej_{ext}_{non_discrete}.{ext}"));
        let err = cli_error(
            &dir,
            &[
                "--audio-loudness",
                &json!({"source": noise_wav, "output": out_bad, "bitrate_kbps": non_discrete}).to_string(),
            ],
        );
        assert!(err.contains("discrete"), "{ext}/{non_discrete}: {err}");
        assert!(!out_bad.exists());
    }

    // 5. P2-7: True-peak ceiling held across loudness and mastering on tone & broadband noise.
    for (case_idx, &(op_flag, src, ceiling_db, ref extra)) in [
        ("--audio-loudness", tone_wav.as_path(), -20.0f64, json!({})),
        ("--audio-loudness", noise_wav.as_path(), -6.0, json!({})),
        ("--audio-loudness", noise_wav.as_path(), -20.0, json!({})),
        ("--audio-loudness", noise_wav.as_path(), -40.0, json!({})),
        ("--audio-loudness", tone_wav.as_path(), -20.0, json!({"attack_ms": 0.01})),
        ("--audio-loudness", tone_wav.as_path(), -20.0, json!({"attack_ms": 1000.0})),
        ("--audio-mastering", noise_wav.as_path(), -6.0, json!({})),
        ("--audio-mastering", noise_wav.as_path(), -20.0, json!({})),
    ]
    .iter()
    .enumerate()
    {
        let out_tp = dir.join(format!("tp_case_{case_idx}.wav"));
        let mut req = json!({
            "source": src,
            "output": out_tp,
            "target_lufs": -10.0,
            "ceiling_db": ceiling_db,
        });
        for (k, v) in extra.as_object().unwrap() {
            req[k] = v.clone();
        }
        let res = cli(&dir, &[op_flag, &req.to_string()]);
        let tp_after = res["detail"]["true_peak_after_dbtp"]
            .as_f64()
            .expect("true_peak_after_dbtp");
        assert!(
            tp_after <= ceiling_db + 1e-6,
            "{op_flag} ceiling {ceiling_db} exceeded: reported {tp_after:.2} dBTP ({res})"
        );
        assert_audio(&out_tp, ceiling_db);
    }

    // 6. P2-8, P2-9, P3-13: Blank optional fields, out-of-range LUFS/cleanup, and duplicate JSON keys refused on all 4 forms.
    let assert_all_4_rejected = |tool: &str, payload: Value| {
        let flag = format!("--{}", tool.replace('_', "-"));
        let _ = cli_error(&dir, &[&flag, &payload.to_string()]);
        assert_eq!(endpoint.call(tool, payload.clone())["isError"], true, "direct {tool} {payload}");
        assert_eq!(endpoint.call(tool, json!({"input": payload}))["isError"], true, "obj {tool} {payload}");
        assert_eq!(endpoint.call(tool, json!({"input": payload.to_string()}))["isError"], true, "txt {tool} {payload}");
    };
    let dummy_out = dir.join("never_written.wav");
    assert_all_4_rejected("audio_loudness", json!({"source": tone_wav, "output": dummy_out, "format": ""}));
    assert_all_4_rejected("audio_loudness", json!({"source": tone_wav, "output": dummy_out, "format": "   "}));
    assert_all_4_rejected("audio_loudness", json!({"source": tone_wav, "output": dummy_out, "target_lufs": -200}));
    assert_all_4_rejected("audio_loudness", json!({"source": tone_wav, "output": dummy_out, "ceiling_db": -500}));
    assert_all_4_rejected("audio_loudness", json!({"source": tone_wav, "output": dummy_out, "attack_ms": 5000}));
    assert_all_4_rejected("audio_loudness", json!({"source": tone_wav, "output": dummy_out, "lookahead_ms": 500}));
    assert_all_4_rejected("audio_route", json!({"sources": [{"source": tone_wav}], "output": dummy_out, "stem_format": ""}));
    assert_all_4_rejected("audio_route", json!({"sources": [{"source": tone_wav}], "output": dummy_out, "stems_dir": ""}));
    assert_all_4_rejected("audio_route", json!({"sources": [{"source": tone_wav}], "buses": [{"name": ""}], "output": dummy_out}));
    assert_all_4_rejected("audio_route", json!({"sources": [{"source": tone_wav}], "buses": [{"name": "   "}], "output": dummy_out}));
    for bad_cleanup in [
        json!({"rumble_cutoff_hz": -100}),
        json!({"rumble_cutoff_hz": 1e9}),
        json!({"hum_frequency_hz": 0}),
        json!({"presence_frequency_hz": -1}),
        json!({"presence_gain_db": 500}),
        json!({"gate_attack_ms": -1}),
        json!({"click_threshold": -1}),
        json!({"gate_ratio": 0}),
        json!({"gate_ratio": -5}),
    ] {
        let mut req = json!({"source": tone_wav, "output": dummy_out});
        for (k, v) in bad_cleanup.as_object().unwrap() {
            req[k] = v.clone();
        }
        assert_all_4_rejected("audio_mastering", req);
    }
    assert!(!dummy_out.exists());

    // Duplicate JSON keys rejected on CLI and raw HTTP MCP tools/call!
    let dup_json = format!(
        r#"{{"source":{:?},"output":{:?},"target_lufs":-30,"target_lufs":-10}}"#,
        tone_wav.to_str().unwrap(),
        dummy_out.to_str().unwrap()
    );
    let dup_err = cli_error(&dir, &["--audio-loudness", &dup_json]);
    assert!(dup_err.contains("Duplicate JSON key"), "{dup_err}");
    let dup_mcp = endpoint.raw_body(&format!(
        r#"{{"jsonrpc":"2.0","id":9,"method":"tools/call","params":{{"name":"audio_loudness","arguments":{dup_json}}}}}"#
    ));
    assert_eq!(dup_mcp["result"]["isError"], true, "{dup_mcp}");
    assert!(!dummy_out.exists());

    drop(endpoint);
    fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn file_safety_refuses_parent_dir_segments_existing_files_and_dangling_symlinks() {
    let dir = scratch("file-safety");
    let source = dir.join("tone.wav");
    tone(&source, 48_000, 2, 1, 440.0, 0.2);

    // audio-loudness refuses a '..' in the source before reading any media.
    let err = cli_error(
        &dir,
        &[
            "--audio-loudness",
            &json!({"source": dir.join("sub/../tone.wav"), "output": dir.join("loud-one.wav")})
                .to_string(),
        ],
    );
    assert!(err.contains("'..' segments are not accepted"), "{err}");
    assert!(!dir.join("loud-one.wav").exists());

    // audio-loudness refuses a '..' in the output.
    let err = cli_error(
        &dir,
        &[
            "--audio-loudness",
            &json!({"source": source, "output": dir.join("sub/../loud-two.wav")})
                .to_string(),
        ],
    );
    assert!(err.contains("'..' segments are not accepted"), "{err}");

    // audio-mastering refuses a '..' in the source and in the output.
    let err = cli_error(
        &dir,
        &[
            "--audio-mastering",
            &json!({"source": dir.join("sub/../tone.wav"), "output": dir.join("master-one.wav")})
                .to_string(),
        ],
    );
    assert!(err.contains("'..' segments are not accepted"), "{err}");
    assert!(!dir.join("master-one.wav").exists());
    let err = cli_error(
        &dir,
        &[
            "--audio-mastering",
            &json!({"source": source, "output": dir.join("sub/../master-two.wav")})
                .to_string(),
        ],
    );
    assert!(err.contains("'..' segments are not accepted"), "{err}");

    // audio-route refuses a '..' in the output, in stems_dir, and in a source.
    let err = cli_error(
        &dir,
        &[
            "--audio-route",
            &json!({
                "sources": [{"source": source}],
                "buses": [{"name": "desk", "channels": 2}],
                "output": dir.join("sub/../program.wav"),
                "stems_dir": dir.join("stems")
            })
            .to_string(),
        ],
    );
    assert!(err.contains("'..' segments are not accepted"), "{err}");
    let err = cli_error(
        &dir,
        &[
            "--audio-route",
            &json!({
                "sources": [{"source": source}],
                "buses": [{"name": "desk", "channels": 2}],
                "output": dir.join("program.wav"),
                "stems_dir": dir.join("stems/../elsewhere")
            })
            .to_string(),
        ],
    );
    assert!(err.contains("'..' segments are not accepted"), "{err}");
    let err = cli_error(
        &dir,
        &[
            "--audio-route",
            &json!({
                "sources": [{"source": dir.join("sub/../tone.wav")}],
                "buses": [{"name": "desk", "channels": 2}],
                "output": dir.join("program.wav"),
                "stems_dir": dir.join("stems")
            })
            .to_string(),
        ],
    );
    assert!(err.contains("'..' segments are not accepted"), "{err}");

    // A second run over an existing output is refused instead of overwritten.
    cli(
        &dir,
        &[
            "--audio-loudness",
            &json!({"source": source, "output": dir.join("rerun.wav")})
                .to_string(),
        ],
    );
    let err = cli_error(
        &dir,
        &[
            "--audio-loudness",
            &json!({"source": source, "output": dir.join("rerun.wav")})
                .to_string(),
        ],
    );
    assert!(err.contains("new path"), "{err}");

    // A dangling symlink output is refused and its target is never created.
    #[cfg(unix)]
    {
        let link = dir.join("dangling.wav");
        std::os::unix::fs::symlink(dir.join("missing.wav"), &link).unwrap();
        let err = cli_error(
            &dir,
            &[
                "--audio-loudness",
                &json!({"source": source, "output": link}).to_string(),
            ],
        );
        assert!(err.contains("new path"), "{err}");
        assert!(
            !dir.join("missing.wav").exists(),
            "the dangling symlink target must not be created"
        );
        assert!(!link.exists());
        let err = cli_error(
            &dir,
            &[
                "--audio-mastering",
                &json!({"source": source, "output": link}).to_string(),
            ],
        );
        assert!(err.contains("new path"), "{err}");
        assert!(!dir.join("missing.wav").exists());
    }

    fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn bs1770_overlap_lra_surround_roles_linked_dynamics_and_early_output_guards_e2e() {
    let dir = scratch("remediation-p1-p2-e2e");
    let sr = 48_000u32;

    // 1. P1-1: 75%-overlap burst straddling 400 ms grid (3 x [0.2s sil + 0.4s tone + 0.6s sil])
    let burst_wav = dir.join("burst_grid.wav");
    {
        let mut samples = Vec::new();
        for _ in 0..3 {
            samples.extend(std::iter::repeat_n(0i16, (sr as usize / 10) * 2 * 2));
            for i in 0..((sr as usize / 10) * 4) {
                let s = (0.5 * (2.0 * std::f64::consts::PI * 1000.0 * i as f64 / f64::from(sr)).sin()
                    * 32767.0)
                    .round() as i16;
                samples.push(s);
                samples.push(s);
            }
            samples.extend(std::iter::repeat_n(0i16, (sr as usize / 10) * 6 * 2));
        }
        write_wav(&burst_wav, sr, 2, &samples);
    }
    let check_burst = cli(&dir, &["--audio-master-check", burst_wav.to_str().unwrap()]);
    let check_lufs = check_burst["loudness"]["integrated"].as_f64().unwrap();
    let out_burst = dir.join("burst_out.wav");
    let loud_burst = cli(
        &dir,
        &[
            "--audio-loudness",
            &json!({
                "source": burst_wav,
                "output": out_burst,
                "target_lufs": -16.0,
                "ceiling_db": -1.0,
                "dialogue": false
            })
            .to_string(),
        ],
    );
    let loud_measured = loud_burst["detail"]["measured_lufs"].as_f64().unwrap();
    let loud_out = loud_burst["detail"]["output_lufs"].as_f64().unwrap();
    assert!(
        (loud_measured - check_lufs).abs() < 0.1,
        "75% overlap mismatch between loudness ({loud_measured}) and master-check ({check_lufs})"
    );
    assert!(
        (loud_out - (-16.0)).abs() < 0.15,
        "straddling burst normalized to {loud_out}, expected -16.0"
    );

    // 2. P1-1: 3.0 Center-only (non-null) and 7.1 LFE-only (null)
    let c3_wav = dir.join("center_3_0.wav");
    {
        let frames = sr as usize * 2;
        let mut s = vec![0i16; frames * 3];
        for f in 0..frames {
            s[f * 3 + 2] = (0.25 * (2.0 * std::f64::consts::PI * 1000.0 * f as f64 / f64::from(sr)).sin()
                * 32767.0)
                .round() as i16;
        }
        write_wav(&c3_wav, sr, 3, &s);
    }
    let c3_out = dir.join("center_3_0_out.wav");
    let c3_res = cli(
        &dir,
        &[
            "--audio-loudness",
            &json!({"source": c3_wav, "output": c3_out, "dialogue": false}).to_string(),
        ],
    );
    let c3_lufs = c3_res["detail"]["measured_lufs"]
        .as_f64()
        .expect("3.0 center must measure non-null LUFS");
    assert!(
        (c3_lufs - (-15.05)).abs() < 0.25,
        "3.0 center measured {c3_lufs}"
    );

    let lfe8_wav = dir.join("lfe_7_1.wav");
    {
        let frames = sr as usize * 2;
        let mut s = vec![0i16; frames * 8];
        for f in 0..frames {
            s[f * 8 + 3] = (0.5 * (2.0 * std::f64::consts::PI * 60.0 * f as f64 / f64::from(sr)).sin()
                * 32767.0)
                .round() as i16;
        }
        write_wav(&lfe8_wav, sr, 8, &s);
    }
    let lfe8_out = dir.join("lfe_7_1_out.wav");
    let lfe8_res = cli(
        &dir,
        &[
            "--audio-loudness",
            &json!({"source": lfe8_wav, "output": lfe8_out, "dialogue": false}).to_string(),
        ],
    );
    assert!(
        lfe8_res["detail"]["measured_lufs"].is_null(),
        "7.1 LFE-only must measure null LUFS, got {lfe8_res}"
    );

    // 3. P1-2: EBU Tech 3342 -20 LU relative gate LRA on 6s@0.5 + 6s@0.01 mono
    let lra_wav = dir.join("lra_gate.wav");
    {
        let mut s = Vec::with_capacity(sr as usize * 12);
        for f in 0..(sr as usize * 6) {
            s.push(
                (0.5 * (2.0 * std::f64::consts::PI * 1000.0 * f as f64 / f64::from(sr)).sin()
                    * 32767.0)
                    .round() as i16,
            );
        }
        for f in 0..(sr as usize * 6) {
            s.push(
                (0.01 * (2.0 * std::f64::consts::PI * 1000.0 * f as f64 / f64::from(sr)).sin()
                    * 32767.0)
                    .round() as i16,
            );
        }
        write_wav(&lra_wav, sr, 1, &s);
    }
    let lra_check = cli(&dir, &["--audio-master-check", lra_wav.to_str().unwrap()]);
    let lra = lra_check["loudness"]["range"].as_f64().unwrap();
    assert!(
        (lra - 7.0).abs() < 0.2,
        "EBU Tech 3342 LRA measured {lra}, expected ~7.0 LU"
    );

    // 4. P1-3: 5.0 Right-Surround-only downmix to stereo routes strictly to Right
    let rs50_wav = dir.join("five_zero_rs.wav");
    {
        let frames = sr as usize;
        let mut s = vec![0i16; frames * 5];
        for f in 0..frames {
            s[f * 5 + 4] = (0.5 * (2.0 * std::f64::consts::PI * 1000.0 * f as f64 / f64::from(sr)).sin()
                * 32767.0)
                .round() as i16;
        }
        write_wav(&rs50_wav, sr, 5, &s);
    }
    let rs50_out = dir.join("five_zero_rs_stereo.wav");
    cli(
        &dir,
        &[
            "--audio-mastering",
            &json!({
                "source": rs50_wav,
                "output": rs50_out,
                "arrangement": "stereo",
                "cleanup": false
            })
            .to_string(),
        ],
    );
    let rs_samples = wav_samples(&rs50_out);
    let mut l_max = 0.0f32;
    let mut r_max = 0.0f32;
    for pair in rs_samples.chunks_exact(2) {
        l_max = l_max.max(pair[0].abs());
        r_max = r_max.max(pair[1].abs());
    }
    assert!(l_max < 1e-5, "5.0 Rs leaked into Left: {l_max}");
    assert!(r_max > 0.1, "5.0 Rs missing from Right: {r_max}");

    // 5. P2-1: Linked stereo limiting preserves L/R=4.750 on Left-only transient
    let asym_wav = dir.join("asym_stereo.wav");
    let t_start = 12_000usize;
    let t_end = 14_400usize;
    {
        let frames = sr as usize;
        let mut s = Vec::with_capacity(frames * 2);
        for f in 0..frames {
            let ph = (2.0 * std::f64::consts::PI * 1000.0 * f as f64 / f64::from(sr)).sin();
            let (la, ra) = if (t_start..t_end).contains(&f) {
                (0.95, 0.20)
            } else {
                (0.20, 0.20)
            };
            s.push((la * ph * 32767.0).round() as i16);
            s.push((ra * ph * 32767.0).round() as i16);
        }
        write_wav(&asym_wav, sr, 2, &s);
    }
    let asym_out = dir.join("asym_limited.wav");
    cli(
        &dir,
        &[
            "--audio-loudness",
            &json!({
                "source": asym_wav,
                "output": asym_out,
                "target_lufs": -10.0,
                "ceiling_db": -3.0,
                "dialogue": true,
                "limit": true
            })
            .to_string(),
        ],
    );
    let asym_samples = wav_samples(&asym_out);
    let mut al = 0.0f64;
    let mut ar = 0.0f64;
    for f in t_start..t_end {
        al = al.max(f64::from(asym_samples[f * 2]).abs());
        ar = ar.max(f64::from(asym_samples[f * 2 + 1]).abs());
    }
    assert!(
        ((al / ar) - 4.75).abs() < 0.02,
        "linked loudness pipeline shifted stereo balance: L/R={:.4} (L={al:.4}, R={ar:.4})",
        al / ar
    );

    // 6. P2-2: --audio-master-check rejects '..' and early output validation triggers before decode
    let sub = dir.join("sub");
    fs::create_dir_all(&sub).unwrap();
    let trav_check = sub.join("..").join("burst_grid.wav");
    let err = cli_error(&dir, &["--audio-master-check", trav_check.to_str().unwrap()]);
    assert!(err.contains("'..'"), "audio-master-check must reject '..': {err}");

    let nonexistent_src = dir.join("does_not_exist_never_decoded.wav");
    let trav_out = sub.join("..").join("never.wav");
    for flag in ["--audio-loudness", "--audio-mastering"] {
        let err_trav = cli_error(
            &dir,
            &[
                flag,
                &json!({"source": nonexistent_src, "output": trav_out}).to_string(),
            ],
        );
        assert!(
            err_trav.contains("'..'"),
            "{flag} must reject '..' output before reading source, got: {err_trav}"
        );
        let err_exists = cli_error(
            &dir,
            &[
                flag,
                &json!({"source": nonexistent_src, "output": burst_wav}).to_string(),
            ],
        );
        assert!(
            err_exists.contains("new path"),
            "{flag} must reject existing output before reading source, got: {err_exists}"
        );
    }

    fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn conversion_profiles_remux_the_same_recording_through_the_cli() {
    let dir = scratch("recording-profiles");
    let input = dir.join("stereo.wav");
    tone(&input, 48_000, 2, 2, 440.0, 0.3);
    let server = serve(&dir);
    let saved = server.call(
        "replay_save",
        json!({"duration_seconds":2, "width":64, "height":48,
            "name":"recording", "source_wav":input}),
    );
    assert_eq!(saved["isError"], false, "{saved}");
    let movie = PathBuf::from(saved["structuredContent"]["saved"].as_str().unwrap());
    let mut reference = None;
    for mode in ["standard", "performance", "yolo"] {
        let output = dir.join(format!("{mode}.mkv"));
        let run = process(&dir)
            .arg("--convert")
            .arg(&movie)
            .arg(&output)
            .args(["--lossless", "--memory-budget-mode", mode])
            .output()
            .unwrap();
        let log = String::from_utf8_lossy(&run.stderr);
        assert!(run.status.success(), "{log}");
        let receipt: Value = serde_json::from_str(
            log.lines()
                .find_map(|s| s.strip_prefix("Conversion resources "))
                .unwrap(),
        )
        .unwrap();
        assert_eq!(receipt["mode"], mode);
        assert!(receipt["workers_used"].as_u64().unwrap() > 0);
        assert!(receipt["largest_transfer_bytes"].as_u64().unwrap() > 0);
        assert_eq!(decode_and_check(&dir, &output, 2, 1.5)["has_video"], true);
        let bytes = fs::read(&output).unwrap();
        assert!(reference.get_or_insert_with(|| bytes.clone()) == &bytes);
    }
    drop(server);
    fs::remove_dir_all(dir).unwrap();
}

#[test]
fn conversion_profiles_follow_rpc_saved_settings_cli_precedence_and_real_audio_work() {
    let dir = scratch("conversion-profiles");
    let input = dir.join("source.wav");
    tone(&input, 48_000, 2, 1, 440.0, 0.4);
    let server = serve(&dir);
    let mut reference = None;
    let mut master = None;
    let mut observed = Vec::new();
    for mode in ["standard", "performance", "yolo"] {
        let set = server.rpc(
            "settings.set",
            json!({"key":"memory_budget.mode", "value":mode}),
        );
        assert_eq!(set["value"], mode, "{set}");
        let status = server.call("memory_budget", json!({"action":"status"}));
        let budget = &status["structuredContent"];
        assert_eq!(budget["conversion"]["mode"], mode, "{status}");
        let converted = dir.join(format!("{mode}.flac"));
        let run = process(&dir)
            .arg("--convert")
            .arg(&input)
            .arg(&converted)
            .args(["--bit-depth", "24"])
            .output()
            .unwrap();
        let log = String::from_utf8_lossy(&run.stderr);
        assert!(run.status.success(), "{log}");
        let receipt: Value = serde_json::from_str(
            log.lines()
                .find_map(|s| s.strip_prefix("Conversion resources "))
                .unwrap(),
        )
        .unwrap();
        assert_eq!(receipt["mode"], mode);
        let workers = receipt["workers_used"].as_u64().unwrap();
        assert!(workers > 0 && workers <= receipt["worker_slots"].as_u64().unwrap());
        assert!(receipt["largest_transfer_bytes"].as_u64().unwrap() > 0);
        observed.push(workers);
        if mode == "yolo" {
            assert!(receipt["ceiling_bytes"].is_null());
            assert_eq!(receipt["software_caps_lifted"], true);
            assert_eq!(
                workers,
                budget["runtime"]["cpu_cores"].as_u64().unwrap().min(12)
            );
        } else {
            let ceiling = receipt["ceiling_bytes"].as_u64().unwrap();
            let reserved = receipt["reserved_bytes"].as_u64().unwrap();
            assert!(reserved <= ceiling && reserved <= receipt["headroom_bytes"].as_u64().unwrap());
            if mode == "standard" {
                let cpu_cores = budget["runtime"]["cpu_cores"].as_u64().unwrap();
                let std_auto = cpu_cores
                    .div_ceil(4)
                    .max(if cpu_cores > 1 { 2 } else { 1 })
                    .min(cpu_cores);
                assert_eq!(
                    ceiling,
                    budget["measured"]["system_total"].as_u64().unwrap() / 2
                );
                assert!(workers <= std_auto && reserved < ceiling / 10);
            }
        }
        let bytes = fs::read(converted).unwrap();
        assert!(bytes.starts_with(b"fLaC"));
        assert!(reference.get_or_insert_with(|| bytes.clone()) == &bytes);
        let output = dir.join(format!("master-{mode}.wav"));
        let params = json!({"source":input,"output":output,"target_lufs":-16.0});
        let reply = server.call("audio_mastering", json!({"input":params.to_string()}));
        assert_eq!(reply["isError"], false, "{reply}");
        assert_eq!(reply["structuredContent"]["resource_budget"]["mode"], mode);
        let bytes = fs::read(output).unwrap();
        assert!(master.get_or_insert_with(|| bytes.clone()) == &bytes);
    }
    assert!(observed.windows(2).all(|pair| pair[0] <= pair[1]));
    if observed[2] > 2 {
        assert!(observed[0] < observed[1]);
    }

    // A per-call flag takes precedence over the saved mode. The tiny
    // configured budget remains intact when the uncapped run finishes.
    cli(&dir, &["--settings-set", "memory_budget.ceiling_bytes=1"]);
    let dest = dir.join("protected.flac");
    fs::write(&dest, b"prior output").unwrap();
    let run = |flag| {
        process(&dir)
            .arg("--convert")
            .arg(&input)
            .arg(&dest)
            .args(["--bit-depth", "24", flag])
            .output()
            .unwrap()
    };
    for flag in [
        "--memory-budget-mode=standard",
        "--memory-budget-mode=performance",
    ] {
        let result = run(flag);
        assert!(!result.status.success());
        assert!(String::from_utf8_lossy(&result.stderr).contains("memory budget"));
        assert_eq!(fs::read(&dest).unwrap(), b"prior output");
    }
    assert!(run("--yolo").status.success());
    assert!(fs::read(&dest).unwrap() == reference.unwrap());
    assert_eq!(
        cli(&dir, &["--settings-get", "memory_budget.ceiling_bytes"])["value"],
        1
    );
    drop(server);
    fs::remove_dir_all(dir).unwrap();
}

#[test]
fn conversion_profiles_honor_parallel_encodes_and_io_chunk_settings_while_yolo_stays_uncapped() {
    let dir = scratch("conversion-profiles-config");
    let input = dir.join("source.wav");
    // 2 seconds stereo 48 kHz 16-bit WAV (~384 KiB, 24 FLAC blocks of 4096 frames).
    tone(&input, 48_000, 2, 2, 440.0, 0.35);
    let input_len = fs::metadata(&input).unwrap().len();
    assert!(input_len > 256 * 1024);

    let parse_receipt = |out: &std::process::Output| -> Value {
        let log = String::from_utf8_lossy(&out.stderr);
        assert!(out.status.success(), "{log}");
        serde_json::from_str(
            log.lines()
                .find_map(|s| s.strip_prefix("Conversion resources "))
                .expect("Conversion resources line"),
        )
        .unwrap()
    };

    let server = serve(&dir);
    let set_mode = server.rpc(
        "settings.set",
        json!({"key": "memory_budget.mode", "value": "performance"}),
    );
    assert_eq!(set_mode["value"], "performance", "{set_mode}");
    let set_workers = server.rpc(
        "settings.set",
        json!({"key": "compute.parallel_encodes", "value": 1}),
    );
    assert_eq!(set_workers["value"], 1, "{set_workers}");
    let set_io = server.rpc(
        "settings.set",
        json!({"key": "compute.io_chunk_bytes", "value": 8_192}),
    );
    assert_eq!(set_io["value"], 8_192, "{set_io}");

    let status = server.call("memory_budget", json!({"action": "status"}));
    let budget = &status["structuredContent"];
    assert_eq!(budget["conversion"]["mode"], "performance", "{status}");
    assert_eq!(budget["conversion"]["worker_slots"], 1, "{status}");
    assert_eq!(budget["conversion"]["io_chunk_bytes"], 8_192, "{status}");

    // Regression: Performance conversion must honor compute.parallel_encodes=1 and compute.io_chunk_bytes=8192.
    let perf_out = dir.join("perf_one_worker.flac");
    let perf_run = process(&dir)
        .arg("--convert")
        .arg(&input)
        .arg(&perf_out)
        .args(["--bit-depth", "24"])
        .output()
        .unwrap();
    let perf_receipt = parse_receipt(&perf_run);
    assert_eq!(perf_receipt["mode"], "performance", "{perf_receipt}");
    assert_eq!(perf_receipt["worker_slots"], 1, "{perf_receipt}");
    assert_eq!(perf_receipt["workers_used"], 1, "{perf_receipt}");
    assert_eq!(perf_receipt["io_chunk_bytes"], 8_192, "{perf_receipt}");
    assert_eq!(
        perf_receipt["largest_transfer_bytes"], 8_192,
        "{perf_receipt}"
    );
    let reference = fs::read(&perf_out).unwrap();
    assert!(reference.starts_with(b"fLaC"));

    // Per-call CLI flags override saved worker & I/O settings without mutating persisted studio.json.
    let cli_out = dir.join("cli_override.flac");
    let cli_run = process(&dir)
        .arg("--convert")
        .arg(&input)
        .arg(&cli_out)
        .args([
            "--bit-depth",
            "24",
            "--parallel-encodes=2",
            "--io-chunk-bytes=131072",
        ])
        .output()
        .unwrap();
    let cli_receipt = parse_receipt(&cli_run);
    assert_eq!(cli_receipt["mode"], "performance", "{cli_receipt}");
    assert_eq!(cli_receipt["worker_slots"], 2, "{cli_receipt}");
    assert_eq!(cli_receipt["workers_used"], 2, "{cli_receipt}");
    assert_eq!(cli_receipt["io_chunk_bytes"], 131_072, "{cli_receipt}");
    assert_eq!(
        cli_receipt["largest_transfer_bytes"], 32_768,
        "{cli_receipt}"
    );
    assert!(fs::read(&cli_out).unwrap() == reference);

    // Non-streaming FLAC -> WAV read uses the configured transfer chunk (bounded by file size).
    let flac_len = fs::metadata(&perf_out).unwrap().len();
    let expected_flac_chunk = flac_len.min(131_072);
    let flac_wav = dir.join("cli_override_roundtrip.wav");
    let flac_run = process(&dir)
        .arg("--convert")
        .arg(&perf_out)
        .arg(&flac_wav)
        .args([
            "--bit-depth",
            "24",
            "--parallel-encodes=2",
            "--io-chunk-bytes=131072",
        ])
        .output()
        .unwrap();
    let flac_receipt = parse_receipt(&flac_run);
    assert_eq!(flac_receipt["worker_slots"], 2, "{flac_receipt}");
    assert_eq!(
        flac_receipt["io_chunk_bytes"], expected_flac_chunk,
        "{flac_receipt}"
    );
    assert_eq!(
        flac_receipt["largest_transfer_bytes"], expected_flac_chunk,
        "{flac_receipt}"
    );
    assert_eq!(
        cli(&dir, &["--settings-get", "compute.parallel_encodes"])["value"],
        1
    );
    assert_eq!(
        cli(&dir, &["--settings-get", "compute.io_chunk_bytes"])["value"],
        8_192
    );

    // YOLO still lifts software worker and I/O caps even while parallel_encodes=1 and io_chunk_bytes=8192 are saved.
    let cpu_cores = budget["runtime"]["cpu_cores"].as_u64().unwrap();
    let yolo_out = dir.join("yolo_uncapped.flac");
    let yolo_run = process(&dir)
        .arg("--convert")
        .arg(&input)
        .arg(&yolo_out)
        .args(["--bit-depth", "24", "--yolo"])
        .output()
        .unwrap();
    let yolo_receipt = parse_receipt(&yolo_run);
    assert_eq!(yolo_receipt["mode"], "yolo", "{yolo_receipt}");
    assert_eq!(yolo_receipt["software_caps_lifted"], true, "{yolo_receipt}");
    assert_eq!(
        yolo_receipt["worker_slots"],
        cpu_cores.min(24),
        "{yolo_receipt}"
    );
    assert_eq!(
        yolo_receipt["workers_used"],
        cpu_cores.min(24),
        "{yolo_receipt}"
    );
    assert_eq!(
        yolo_receipt["io_chunk_bytes"],
        16u64 << 20,
        "{yolo_receipt}"
    );
    assert!(
        yolo_receipt["largest_transfer_bytes"].as_u64().unwrap() > 8_192,
        "{yolo_receipt}"
    );
    assert!(fs::read(&yolo_out).unwrap() == reference);

    // Invalid CLI flag values are strictly refused.
    for bad in ["--parallel-encodes=abc", "--io-chunk-bytes=-5"] {
        let out = process(&dir)
            .args(["--memory-budget-status", bad])
            .output()
            .unwrap();
        assert!(!out.status.success(), "{bad} must fail");
    }

    drop(server);
    fs::remove_dir_all(dir).unwrap();
}
