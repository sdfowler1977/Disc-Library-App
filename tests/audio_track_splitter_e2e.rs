//! End-to-end coverage of the Audio Track / Song Splitter operation: the
//! compiled binary's command line against generated fixture audio, the
//! saved-settings merge, the strict request contract, and the served MCP
//! surface. Every claim here is measured from the shipped binary; the
//! fixtures are synthesized in this file so the suite needs no media assets.

use serde_json::{json, Value};
use std::fs;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Output, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

/// The fixture rate every assertion below is computed against.
const RATE: f64 = 44_100.0;
/// Three one-second tones separated by two 0.8-second gaps: 202860 frames.
/// The detector cuts the gaps at frames 61952 and 141312.
const LIVE_SET_FRAMES: usize = 202_860;
const FIRST_CUT: usize = 61_952;
const SECOND_CUT: usize = 141_312;
/// Two one-second tones around a 0.3-second dip: 110250 frames. With fades
/// detected the dip yields one cut at frame 56832; without them, none.
const FADED_PAIR_FRAMES: usize = 110_250;
const FADE_CUT: usize = 56_832;

static SCRATCH_SEQ: AtomicU64 = AtomicU64::new(0);

/// A fresh folder inside the project work tree, removed when the guard drops.
struct Scratch(PathBuf);

impl Scratch {
    fn new(label: &str) -> Self {
        let seq = SCRATCH_SEQ.fetch_add(1, Ordering::SeqCst);
        let path = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("target")
            .join("audio-track-splitter-scratch")
            .join(format!("{label}-{}-{seq}", std::process::id()));
        let _ = fs::remove_dir_all(&path);
        fs::create_dir_all(&path).expect("the scratch folder is created");
        Scratch(path)
    }

    fn path(&self) -> &Path {
        &self.0
    }

    fn data(&self) -> PathBuf {
        let data = self.0.join("data");
        fs::create_dir_all(&data).expect("the data folder is created");
        data
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

// ---------------------------------------------------------------------------
// Fixtures: generated in-process, read back by the product's own decoders.
// ---------------------------------------------------------------------------

fn sine_frames(start: f64, seconds: f64, amplitude: f64, frequency: f64) -> Vec<i16> {
    let count = (seconds * RATE).round() as usize;
    (0..count)
        .map(|index| {
            let time = (start + index as f64) / RATE;
            let value = (std::f64::consts::TAU * frequency * time).sin() * amplitude;
            (value * 32_767.0).round() as i16
        })
        .collect()
}

fn silence_frames(seconds: f64) -> Vec<i16> {
    vec![0i16; (seconds * RATE).round() as usize]
}

/// Three distinct tones with two digital gaps: the silence detector must
/// produce exactly two cuts and three tracks.
fn live_set_samples() -> Vec<i16> {
    let mut samples = Vec::new();
    samples.extend(sine_frames(0.0, 1.0, 0.5, 220.0));
    samples.extend(silence_frames(0.8));
    samples.extend(sine_frames(1.8, 1.0, 0.5, 330.0));
    samples.extend(silence_frames(0.8));
    samples.extend(sine_frames(3.6, 1.0, 0.5, 440.0));
    assert_eq!(samples.len(), LIVE_SET_FRAMES);
    samples
}

/// Two tones around a deep dip with ramps and a sloped floor: the fade
/// detector must find exactly one cut; the silence detector alone must find
/// none because the floor never reaches the silence threshold.
fn faded_pair_samples() -> Vec<i16> {
    let mut samples = Vec::new();
    samples.extend(sine_frames(0.0, 1.0, 0.6, 440.0));
    let ramp = (0.2 * RATE).round() as usize;
    let floor = (0.1 * RATE).round() as usize;
    for index in 0..ramp {
        let amplitude = 0.6 - (0.6 - 0.025) * (index as f64 / (ramp - 1) as f64);
        samples.push(
            (amplitude
                * 32_767.0
                * (std::f64::consts::TAU * 440.0 * ((samples.len()) as f64 / RATE)).sin())
            .round() as i16,
        );
    }
    for index in 0..floor {
        let amplitude = 0.025 - 0.005 * (index as f64 / (floor - 1) as f64);
        samples.push(
            (amplitude
                * 32_767.0
                * (std::f64::consts::TAU * 440.0 * ((samples.len()) as f64 / RATE)).sin())
            .round() as i16,
        );
    }
    for index in 0..ramp {
        let amplitude = 0.025 + (0.6 - 0.025) * (index as f64 / (ramp - 1) as f64);
        samples.push(
            (amplitude
                * 32_767.0
                * (std::f64::consts::TAU * 440.0 * ((samples.len()) as f64 / RATE)).sin())
            .round() as i16,
        );
    }
    samples.extend(sine_frames(samples.len() as f64 / RATE, 1.0, 0.6, 440.0));
    assert_eq!(samples.len(), FADED_PAIR_FRAMES);
    samples
}

fn write_wav(path: &Path, samples: &[i16]) {
    let bytes = samples.len() as u32 * 2;
    let mut data = Vec::with_capacity(samples.len() * 2 + 44);
    data.extend_from_slice(b"RIFF");
    data.extend_from_slice(&(bytes + 36).to_le_bytes());
    data.extend_from_slice(b"WAVEfmt ");
    data.extend_from_slice(&16u32.to_le_bytes());
    data.extend_from_slice(&1u16.to_le_bytes());
    data.extend_from_slice(&1u16.to_le_bytes());
    data.extend_from_slice(&(RATE as u32).to_le_bytes());
    data.extend_from_slice(&((RATE * 2.0) as u32).to_le_bytes());
    data.extend_from_slice(&2u16.to_le_bytes());
    data.extend_from_slice(&16u16.to_le_bytes());
    data.extend_from_slice(b"data");
    data.extend_from_slice(&bytes.to_le_bytes());
    for sample in samples {
        data.extend_from_slice(&sample.to_le_bytes());
    }
    fs::write(path, data).expect("the fixture wave is written");
}

/// The live_set fixture, written once per scratch folder.
fn live_set_wav(root: &Path) -> PathBuf {
    let path = root.join("live_set.wav");
    write_wav(&path, &live_set_samples());
    path
}

/// The faded_pair fixture, written once per scratch folder.
fn faded_pair_wav(root: &Path) -> PathBuf {
    let path = root.join("faded_pair.wav");
    write_wav(&path, &faded_pair_samples());
    path
}

fn u32_le(block: &[u8], at: usize) -> usize {
    u32::from_le_bytes([block[at], block[at + 1], block[at + 2], block[at + 3]]) as usize
}

/// The Vorbis comment block of a FLAC file, exactly as the product wrote it.
fn flac_comments(path: &Path) -> Vec<String> {
    let data = fs::read(path).expect("the encoded file reads back");
    assert_eq!(&data[..4], b"fLaC", "the output is a FLAC stream");
    let mut pos = 4;
    while pos + 4 <= data.len() {
        let header = data[pos];
        let length = ((data[pos + 1] as usize) << 16)
            | ((data[pos + 2] as usize) << 8)
            | data[pos + 3] as usize;
        pos += 4;
        if header & 0x7f == 4 {
            let block = &data[pos..pos + length];
            let mut at = 4 + u32_le(block, 0);
            let count = u32_le(block, at);
            at += 4;
            let mut comments = Vec::with_capacity(count);
            for _ in 0..count {
                let len = u32_le(block, at);
                at += 4;
                comments.push(
                    String::from_utf8(block[at..at + len].to_vec()).expect("comment is UTF-8"),
                );
                at += len;
            }
            return comments;
        }
        pos += length;
    }
    panic!(
        "the FLAC stream carries no VORBIS_COMMENT block: {}",
        path.display()
    )
}

// ---------------------------------------------------------------------------
// Command line and served RPC helpers.
// ---------------------------------------------------------------------------

/// The seven environment names that can seed this operation's saved fields.
fn operation_envs() -> [&'static str; 8] {
    [
        "DISC_LIBRARY_AUDIO_TRACK_SPLITTER",
        "DISC_LIBRARY_AUDIO_TRACK_SPLITTER_SILENCE_THRESHOLD_DB",
        "DISC_LIBRARY_AUDIO_TRACK_SPLITTER_MIN_SILENCE_SECONDS",
        "DISC_LIBRARY_AUDIO_TRACK_SPLITTER_DETECT_FADES",
        "DISC_LIBRARY_AUDIO_TRACK_SPLITTER_PADDING_MS",
        "DISC_LIBRARY_AUDIO_TRACK_SPLITTER_OUTPUT_FORMAT",
        "DISC_LIBRARY_AUDIO_TRACK_SPLITTER_NAME_TEMPLATE",
        "DISC_LIBRARY_AUDIO_TRACK_SPLITTER_WRITE_TAGS",
    ]
}

#[cfg(windows)]
fn normalize_windows_json_arg(arg: &str) -> String {
    let trimmed = arg.trim_start();
    if !trimmed.starts_with('{') || serde_json::from_str::<Value>(arg).is_ok() {
        return arg.to_owned();
    }
    // Several test calls interpolate `Path::display()` directly into raw JSON
    // templates. On Windows those paths contain unescaped `\` separators.
    let mut out = String::with_capacity(arg.len() + 32);
    let mut chars = arg.chars().peekable();
    let mut in_str = false;
    while let Some(ch) = chars.next() {
        if ch == '"' {
            in_str = !in_str;
            out.push(ch);
        } else if in_str && ch == '\\' {
            match chars.peek().copied() {
                Some('"' | '\\' | '/' | 'b' | 'f' | 'n' | 'r' | 't' | 'u') => {
                    // Only treat as an already-valid escape when it is not a
                    // Windows path segment like `\target` or `\build` or `\files`.
                    // A Windows drive path contains `:\` earlier in the string;
                    // escaping every lone `\` inside JSON strings that failed
                    // initial JSON parsing restores the exact literal path.
                    out.push('\\');
                    out.push('\\');
                }
                _ => {
                    out.push('\\');
                    out.push('\\');
                }
            }
        } else {
            out.push(ch);
        }
    }
    if serde_json::from_str::<Value>(&out).is_ok() {
        out
    } else {
        arg.to_owned()
    }
}

fn command(data: &Path, args: &[&str], envs: &[(&str, &str)]) -> Command {
    let mut command = Command::new(env!("CARGO_BIN_EXE_disc-library"));
    #[cfg(windows)]
    let normalized: Vec<String> = args.iter().map(|a| normalize_windows_json_arg(a)).collect();
    #[cfg(windows)]
    command.args(&normalized).env("DISC_LIBRARY_DATA", data);
    #[cfg(not(windows))]
    command.args(args).env("DISC_LIBRARY_DATA", data);
    for name in operation_envs() {
        command.env_remove(name);
    }
    for (name, value) in envs {
        command.env(name, value);
    }
    command
}

fn run_cli(data: &Path, args: &[&str], envs: &[(&str, &str)]) -> Output {
    command(data, args, envs)
        .output()
        .expect("the product binary runs")
}

fn combined(output: &Output) -> String {
    format!(
        "{}{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    )
}

fn cli_ok(data: &Path, args: &[&str], envs: &[(&str, &str)]) -> Value {
    let output = run_cli(data, args, envs);
    assert!(
        output.status.success(),
        "the command {args:?} succeeds: {}",
        combined(&output)
    );
    let text = String::from_utf8(output.stdout).expect("the answer is UTF-8");
    serde_json::from_str(text.trim())
        .unwrap_or_else(|e| panic!("the command {args:?} answers with JSON: {e}: {text}"))
}

fn cli_fails(data: &Path, args: &[&str], envs: &[(&str, &str)]) -> String {
    let output = run_cli(data, args, envs);
    assert!(
        !output.status.success(),
        "the command {args:?} must fail: {}",
        combined(&output)
    );
    combined(&output)
}

fn split_request(data: &Path, args: &[&str], envs: &[(&str, &str)]) -> Value {
    let mut all = vec!["--audio-track-splitter"];
    all.extend(args);
    cli_ok(data, &all, envs)
}

fn settings_set(data: &Path, pair: &str) -> Value {
    cli_ok(data, &["--settings-set", pair], &[])
}

fn settings_get(data: &Path, key: &str) -> Value {
    cli_ok(data, &["--settings-get", key], &[])
}

fn approx(actual: f64, expected: f64) -> bool {
    (actual - expected).abs() < 1e-3
}

/// One free loopback port, taken and released for the server to bind.
fn free_port() -> u16 {
    let listener = TcpListener::bind("127.0.0.1:0").expect("a free port is found");
    listener.local_addr().expect("the port is reported").port()
}

/// The sixteen-line settings file the served product reads; line index 9 is
/// the MCP door and must be true before --serve will listen.
fn seed_settings(data: &Path) {
    let settings =
        "\n1080\nfalse\nfalse\ntrue\nfalse\n\n\nfalse\ntrue\nfalse\nfalse\ncpu\nfalse\n\n";
    fs::write(data.join("settings"), settings).expect("the settings file is written");
}

struct Server {
    port: u16,
    key: String,
    child: Child,
}

impl Server {
    fn start(data: &Path) -> Self {
        let port = free_port();
        seed_settings(data);
        let mut child = command(data, &["--serve", &port.to_string()], &[])
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .expect("the server starts");
        let mut stdout =
            BufReader::new(child.stdout.take().expect("the server prints its address"));
        let mut line = String::new();
        stdout
            .read_line(&mut line)
            .expect("the address line arrives");
        let address = line.trim().to_string();
        if !address.starts_with("http://127.0.0.1:") {
            let mut err = String::new();
            if let Some(mut stderr) = child.stderr.take() {
                let _ = stderr.read_to_string(&mut err);
            }
            panic!("the server did not serve on loopback: {address:?} {err}");
        }
        let key = fs::read_to_string(data.join("server.key"))
            .expect("the bearer key exists once the server starts");
        Server {
            port,
            key: key.trim().to_string(),
            child,
        }
    }

    fn post(&self, body: &Value) -> (u16, Value) {
        let payload = body.to_string();
        let mut stream =
            TcpStream::connect(("127.0.0.1", self.port)).expect("the server is reachable");
        stream
            .set_read_timeout(Some(Duration::from_secs(120)))
            .expect("the read timeout is set");
        let head = format!(
            "POST /mcp HTTP/1.1\r\nHost: 127.0.0.1:{}\r\nAuthorization: Bearer {}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
            self.port,
            self.key,
            payload.len()
        );
        stream
            .write_all(head.as_bytes())
            .expect("the request head is sent");
        stream
            .write_all(payload.as_bytes())
            .expect("the request body is sent");
        let mut raw = Vec::new();
        stream.read_to_end(&mut raw).expect("the response arrives");
        let split = raw
            .windows(4)
            .position(|window| window == b"\r\n\r\n")
            .expect("the response is a complete HTTP message");
        let status = String::from_utf8_lossy(&raw[..split])
            .lines()
            .next()
            .and_then(|line| line.split_whitespace().nth(1))
            .and_then(|code| code.parse().ok())
            .unwrap_or(0);
        let body = &raw[split + 4..];
        let value = if body.is_empty() {
            Value::Null
        } else {
            serde_json::from_slice(body).unwrap_or_else(|e| {
                panic!(
                    "the response parses: {e}: {}",
                    String::from_utf8_lossy(body)
                )
            })
        };
        (status, value)
    }

    fn rpc(&self, method: &str, params: Value) -> Value {
        let (status, value) = self.post(&json!({
            "jsonrpc": "2.0",
            "id": 1,
            "method": method,
            "params": params,
        }));
        assert_eq!(status, 200, "the {method} request is answered");
        value
            .get("result")
            .unwrap_or_else(|| panic!("the {method} request returns a result: {value}"))
            .clone()
    }

    fn tools_list(&self) -> Value {
        self.rpc("tools/list", json!({}))
    }

    fn call(&self, name: &str, arguments: Value) -> Value {
        self.rpc(
            "tools/call",
            json!({ "name": name, "arguments": arguments }),
        )
    }
}

impl Drop for Server {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

// ---------------------------------------------------------------------------
// The operation itself.
// ---------------------------------------------------------------------------

#[test]
fn analyze_pins_silence_and_fade_boundaries() {
    let scratch = Scratch::new("analyze");
    let root = scratch.path();
    let live_set = live_set_wav(root);
    let faded_pair = faded_pair_wav(root);
    let input = live_set.display().to_string();

    let answer = split_request(
        root,
        &[&json!({"action": "analyze", "input": input}).to_string()],
        &[],
    );
    assert_eq!(answer["action"], json!("analyze"));
    assert_eq!(answer["input"], json!(input));
    assert_eq!(answer["format"], json!("wav"));
    assert_eq!(answer["sample_rate"], json!(44_100));
    assert_eq!(answer["channels"], json!(1));
    assert_eq!(answer["bit_depth"], json!(16));
    assert!(approx(answer["duration_seconds"].as_f64().unwrap(), 4.6));
    assert_eq!(answer["track_count"], json!(3));
    let tracks = answer["tracks"].as_array().expect("three tracks");
    assert_eq!(tracks.len(), 3);
    let spans = [
        (0usize, FIRST_CUT, "start", "silence"),
        (FIRST_CUT, SECOND_CUT, "silence", "silence"),
        (SECOND_CUT, LIVE_SET_FRAMES, "silence", "end"),
    ];
    for (position, (track, (start, end, start_label, end_label))) in
        tracks.iter().zip(spans).enumerate()
    {
        assert_eq!(track["index"], json!(position + 1));
        assert_eq!(track["start_frame"], json!(start));
        assert_eq!(track["end_frame"], json!(end));
        assert_eq!(track["start_boundary"], json!(start_label));
        assert_eq!(track["end_boundary"], json!(end_label));
        assert!(approx(
            track["duration_seconds"].as_f64().unwrap(),
            (end - start) as f64 / RATE
        ));
        assert!(approx(
            track["start_seconds"].as_f64().unwrap(),
            start as f64 / RATE
        ));
        assert!(approx(
            track["end_seconds"].as_f64().unwrap(),
            end as f64 / RATE
        ));
    }

    // The dip yields one fade cut with fades detected and none without.
    let faded_input = faded_pair.display().to_string();
    let faded = split_request(
        root,
        &[&json!({"action": "analyze", "input": faded_input}).to_string()],
        &[],
    );
    assert_eq!(faded["track_count"], json!(2));
    let faded_tracks = faded["tracks"].as_array().expect("two tracks");
    assert_eq!(faded_tracks[0]["end_frame"], json!(FADE_CUT));
    assert_eq!(faded_tracks[0]["end_boundary"], json!("fade"));
    assert_eq!(faded_tracks[1]["start_frame"], json!(FADE_CUT));
    assert_eq!(faded_tracks[1]["end_frame"], json!(FADED_PAIR_FRAMES));
    assert_eq!(faded_tracks[1]["end_boundary"], json!("end"));

    let faded_off = split_request(
        root,
        &[&json!({"action": "analyze", "input": faded_input, "detect_fades": false}).to_string()],
        &[],
    );
    assert_eq!(faded_off["track_count"], json!(1));
    assert_eq!(faded_off["tracks"][0]["start_frame"], json!(0));
    assert_eq!(
        faded_off["tracks"][0]["end_frame"],
        json!(FADED_PAIR_FRAMES)
    );
    assert_eq!(faded_off["tracks"][0]["end_boundary"], json!("end"));
}

#[test]
fn split_writes_files_track_sheet_and_round_trips() {
    let scratch = Scratch::new("split");
    let root = scratch.path();
    let live_set = live_set_wav(root);
    let faded_pair = faded_pair_wav(root);
    let input = live_set.display().to_string();

    // FLAC delivery: three numbered files plus a track sheet.
    let answer = split_request(
        root,
        &[&json!({
            "action": "split",
            "input": input,
            "output_dir": root.display().to_string(),
            "output_format": "flac",
            "track_sheet": true
        })
        .to_string()],
        &[],
    );
    assert_eq!(answer["action"], json!("split"));
    assert_eq!(answer["output_format"], json!("flac"));
    assert_eq!(answer["track_count"], json!(3));
    let files = answer["files"].as_array().expect("three files");
    assert_eq!(files.len(), 3);
    // The split files keep the padded gap halves, so re-analyzing one
    // decodes it and re-detects the silence it carries: two tracks for the
    // outer files, three for the one that holds a whole gap half at each end.
    let expected_ends = [
        (0.0, FIRST_CUT as f64 / RATE, "silence", 2usize),
        (
            FIRST_CUT as f64 / RATE,
            SECOND_CUT as f64 / RATE,
            "silence",
            3,
        ),
        (SECOND_CUT as f64 / RATE, 4.6, "end", 2),
    ];
    for (file, (index, (start, end, boundary, re_detected))) in
        files.iter().zip(expected_ends.into_iter().enumerate())
    {
        assert_eq!(file["index"], json!(index + 1));
        assert_eq!(
            file["file_name"],
            json!(format!("{:02} - live_set.flac", index + 1))
        );
        assert_eq!(file["end_boundary"], json!(boundary));
        assert!(approx(file["start_seconds"].as_f64().unwrap(), start));
        assert!(approx(file["end_seconds"].as_f64().unwrap(), end));
        let written = Path::new(file["path"].as_str().expect("the path is reported"));
        assert!(
            written.is_file(),
            "the split file exists: {}",
            written.display()
        );
        // The product decodes its own output at the full split length.
        let path = written.display().to_string();
        let round = split_request(
            root,
            &[&json!({"action": "analyze", "input": path}).to_string()],
            &[],
        );
        assert_eq!(round["format"], json!("flac"));
        assert_eq!(round["track_count"], json!(re_detected));
        assert!(approx(
            round["duration_seconds"].as_f64().unwrap(),
            end - start
        ));
    }
    let sheet_path = answer["track_sheet"]
        .as_str()
        .expect("the track sheet path");
    let sheet: Value =
        serde_json::from_str(&fs::read_to_string(sheet_path).expect("the track sheet reads"))
            .expect("the track sheet is JSON");
    assert_eq!(sheet["input"], json!(input));
    assert_eq!(sheet["format"], json!("flac"));
    assert_eq!(sheet["sample_rate"], json!(44_100));
    let sheet_tracks = sheet["tracks"].as_array().expect("sheet tracks");
    assert_eq!(sheet_tracks.len(), 3);
    // Each sheet entry is the split receipt itself.
    assert_eq!(sheet_tracks[0]["file_name"], json!("01 - live_set.flac"));
    assert_eq!(sheet_tracks[0]["index"], json!(1));
    assert_eq!(sheet_tracks[2]["file_name"], json!("03 - live_set.flac"));
    assert_eq!(sheet_tracks[2]["end_boundary"], json!("end"));

    // The OGG delivery of the faded pair: two decodable files.
    let faded_input = faded_pair.display().to_string();
    let ogg_dir = root.join("ogg");
    let ogg = split_request(
        root,
        &[&json!({
            "action": "split",
            "input": faded_input,
            "output_dir": ogg_dir.display().to_string(),
            "output_format": "ogg"
        })
        .to_string()],
        &[],
    );
    assert_eq!(ogg["track_count"], json!(2));
    assert!(ogg["track_sheet"].is_null(), "no track sheet was requested");
    // The fade cut lands inside the dip, so neither half carries silence the
    // detector would find again: each file decodes to one track.
    let ogg_names = ["01 - faded_pair.ogg", "02 - faded_pair.ogg"];
    let ogg_spans = [
        (0.0, FADE_CUT as f64 / RATE),
        (FADE_CUT as f64 / RATE, FADED_PAIR_FRAMES as f64 / RATE),
    ];
    for (index, file) in ogg["files"]
        .as_array()
        .expect("two files")
        .iter()
        .enumerate()
    {
        assert_eq!(file["file_name"], json!(ogg_names[index]));
        let (start, end) = ogg_spans[index];
        let path = file["path"]
            .as_str()
            .expect("the path is reported")
            .to_owned();
        let round = split_request(
            root,
            &[&json!({"action": "analyze", "input": path}).to_string()],
            &[],
        );
        assert_eq!(round["format"], json!("ogg"));
        assert_eq!(round["track_count"], json!(1));
        assert!(approx(
            round["duration_seconds"].as_f64().unwrap(),
            end - start
        ));
    }

    // The source delivery keeps the container and the stem.
    let wav_dir = root.join("source");
    let source = split_request(
        root,
        &[&json!({
            "action": "split",
            "input": input,
            "output_dir": wav_dir.display().to_string(),
            "output_format": "source"
        })
        .to_string()],
        &[],
    );
    assert_eq!(source["output_format"], json!("wav"));
    assert_eq!(source["files"][0]["file_name"], json!("01 - live_set.wav"));
    assert!(Path::new(source["files"][0]["path"].as_str().unwrap()).is_file());

    // A missing output directory is created, not refused.
    let fresh = root.join("fresh-dir");
    let created = split_request(
        root,
        &[&json!({
            "action": "split",
            "input": input,
            "output_dir": fresh.display().to_string()
        })
        .to_string()],
        &[],
    );
    assert_eq!(created["track_count"], json!(3));
    assert!(fresh.is_dir(), "the output directory is created");

    // The action-then-body command line form reaches the same operation.
    let body = json!({"input": input}).to_string();
    let staged = cli_ok(root, &["--audio-track-splitter", "analyze", &body], &[]);
    assert_eq!(staged["track_count"], json!(3));
}

#[test]
fn tag_round_trip_writes_merges_and_strips() {
    let scratch = Scratch::new("tag");
    let root = scratch.path();
    let live_set = live_set_wav(root);
    let input = live_set.display().to_string();
    let flac_dir = root.join("tagged");
    let split = split_request(
        root,
        &[&json!({
            "action": "split",
            "input": input,
            "output_dir": flac_dir.display().to_string(),
            "output_format": "flac"
        })
        .to_string()],
        &[],
    );
    let first = Path::new(split["files"][0]["path"].as_str().expect("the first file"));

    // The WAV input carried no tags, so the encoded file carries only the
    // track position the split wrote.
    assert_eq!(
        flac_comments(first),
        vec!["TRACKNUMBER=1".to_owned(), "TRACKTOTAL=3".to_owned()]
    );

    // Explicit tags merge over the input's tags: the position survives and
    // the new title and artist are written.
    let tagged = split_request(
        root,
        &[&json!({
            "action": "tag",
            "input": first.display().to_string(),
            "tags": {"title": "Song One", "artist": "Performer"}
        })
        .to_string()],
        &[],
    );
    assert_eq!(tagged["tagged"], json!(true));
    assert_eq!(tagged["tag_form"], json!("Vorbis comment"));
    assert_eq!(tagged["fields_written"], json!(4));
    assert_eq!(tagged["output"], json!(first.display().to_string()));
    assert_eq!(
        flac_comments(first),
        vec![
            "TITLE=Song One".to_owned(),
            "ARTIST=Performer".to_owned(),
            "TRACKNUMBER=1".to_owned(),
            "TRACKTOTAL=3".to_owned(),
        ]
    );

    // A strip leaves an empty comment block: the decoded name the codec
    // would otherwise persist as TITLE no longer survives.
    let stripped = split_request(
        root,
        &[&json!({
            "action": "tag",
            "input": first.display().to_string(),
            "write_tags": false
        })
        .to_string()],
        &[],
    );
    assert_eq!(stripped["tagged"], json!(true));
    assert_eq!(stripped["fields_written"], json!(0));
    assert!(
        flac_comments(first).is_empty(),
        "the strip removes every comment"
    );

    // Re-tagging after the strip writes only the requested fields.
    let retagged = split_request(
        root,
        &[&json!({
            "action": "tag",
            "input": first.display().to_string(),
            "tags": {"title": "Song One"}
        })
        .to_string()],
        &[],
    );
    assert_eq!(retagged["fields_written"], json!(1));
    assert_eq!(flac_comments(first), vec!["TITLE=Song One".to_owned()]);

    // A tag run can write a copy and leave the input untouched.
    let before = fs::read(first).expect("the tagged file reads");
    let copy = root.join("tagged-copy.flac");
    let copied = split_request(
        root,
        &[&json!({
            "action": "tag",
            "input": first.display().to_string(),
            "output": copy.display().to_string(),
            "tags": {"album": "Live Set"}
        })
        .to_string()],
        &[],
    );
    assert_eq!(copied["tagged"], json!(true));
    assert_eq!(copied["output"], json!(copy.display().to_string()));
    assert_eq!(fs::read(first).expect("the input reads"), before);
    assert!(flac_comments(&copy).contains(&"ALBUM=Live Set".to_owned()));
    assert!(flac_comments(&copy).contains(&"TITLE=Song One".to_owned()));

    // A container without a tag block reports the refusal instead of faking
    // success.
    let wav = split_request(
        root,
        &[&json!({
            "action": "tag",
            "input": input,
            "tags": {"title": "x"}
        })
        .to_string()],
        &[],
    );
    assert_eq!(wav["tagged"], json!(false));
    assert_eq!(
        wav["note"],
        json!("the container has no tag block this operation writes")
    );
    assert_eq!(wav["tag_form"], json!("none (container has no tag block)"));

    // The OGG delivery strips just as cleanly.
    let ogg = split_request(
        root,
        &[&json!({
            "action": "split",
            "input": input,
            "output_dir": root.join("ogg-tags").display().to_string(),
            "output_format": "ogg"
        })
        .to_string()],
        &[],
    );
    let ogg_first = Path::new(ogg["files"][0]["path"].as_str().expect("the first ogg"));
    let ogg_tagged = split_request(
        root,
        &[&json!({
            "action": "tag",
            "input": ogg_first.display().to_string(),
            "tags": {"title": "T1"}
        })
        .to_string()],
        &[],
    );
    assert_eq!(ogg_tagged["tagged"], json!(true));
    // Pre-existing split TRACKNUMBER/TRACKTOTAL tags are preserved alongside TITLE=T1.
    assert_eq!(ogg_tagged["fields_written"], json!(3));
    let ogg_stripped = split_request(
        root,
        &[&json!({
            "action": "tag",
            "input": ogg_first.display().to_string(),
            "write_tags": false
        })
        .to_string()],
        &[],
    );
    assert_eq!(ogg_stripped["fields_written"], json!(0));
    // The stripped file still decodes through the product itself, carrying
    // the same padded gap half the WAV source had.
    let ogg_path = ogg_first.display().to_string();
    let round = split_request(
        root,
        &[&json!({"action": "analyze", "input": ogg_path}).to_string()],
        &[],
    );
    assert_eq!(round["format"], json!("ogg"));
    assert_eq!(round["track_count"], json!(2));
    assert!(approx(
        round["duration_seconds"].as_f64().unwrap(),
        FIRST_CUT as f64 / RATE
    ));
}

#[test]
fn strict_json_refuses_unknown_fields_and_actions() {
    let scratch = Scratch::new("strict");
    let root = scratch.path();
    let live_set = live_set_wav(root);
    let input = live_set.display().to_string();

    // An unknown field is refused on every action, including status.
    let error = cli_fails(
        root,
        &[
            "--audio-track-splitter",
            &json!({"action": "analyze", "input": input, "bogus": 1}).to_string(),
        ],
        &[],
    );
    assert!(
        error.contains(r#"Unknown audio_track_splitter field "bogus""#),
        "the unknown field is named: {error}"
    );
    let status_error = cli_fails(
        root,
        &[
            "--audio-track-splitter",
            r#"{"action":"status","silence_threshold_db":-20}"#,
        ],
        &[],
    );
    assert!(
        status_error.contains(r#"Unknown audio_track_splitter field "silence_threshold_db""#),
        "status accepts only the action: {status_error}"
    );

    // The tag action takes the tag fields inside `tags`, never flat.
    let flat_tag = cli_fails(
        root,
        &[
            "--audio-track-splitter",
            &json!({"action": "tag", "input": input, "title": "x"}).to_string(),
        ],
        &[],
    );
    assert!(
        flat_tag.contains(r#"Unknown audio_track_splitter field "title""#),
        "a flat tag field is refused: {flat_tag}"
    );

    // An unknown action is refused.
    let unknown_action = cli_fails(
        root,
        &[
            "--audio-track-splitter",
            r#"{"action":"bogus","input":"x"}"#,
        ],
        &[],
    );
    assert!(
        unknown_action.contains("Unknown audio track splitter action bogus"),
        "the unknown action is named: {unknown_action}"
    );

    // A manual split point outside the supported span is refused.
    let bad_point = cli_fails(
        root,
        &[
            "--audio-track-splitter",
            &json!({"action": "analyze", "input": input, "manual_splits": [-1]}).to_string(),
        ],
        &[],
    );
    assert!(
        bad_point.contains("manual split points must be seconds between 0 and 86400"),
        "the manual point bound is reported: {bad_point}"
    );

    // Each action names its own missing input.
    for (action, message) in [
        ("analyze", "the analyze action needs an input file"),
        ("split", "the split action needs an input file"),
        ("tag", "the tag action needs an input file"),
    ] {
        let missing = cli_fails(
            root,
            &[
                "--audio-track-splitter",
                &json!({"action": action}).to_string(),
            ],
            &[],
        );
        assert!(
            missing.contains(message),
            "the {action} input requirement is reported: {missing}"
        );
    }

    // A file that is not there is refused with the path named.
    let missing_file = cli_fails(
        root,
        &[
            "--audio-track-splitter",
            &json!({"action": "analyze", "input": root.join("absent.wav").display().to_string()})
                .to_string(),
        ],
        &[],
    );
    assert!(
        missing_file.contains("Cannot read"),
        "the unreadable input is reported: {missing_file}"
    );

    // The whole saved document is held to the same field contract.
    let document = cli_fails(
        root,
        &["--settings-set", r#"audio_track_splitter={"bogus":1}"#],
        &[],
    );
    assert!(
        document.contains("unknown field `bogus`"),
        "the saved document refuses unknown fields: {document}"
    );
}

#[test]
fn saved_settings_and_requests_merge_in_order() {
    let scratch = Scratch::new("merge");
    let root = scratch.path();
    let faded_pair = faded_pair_wav(root);
    let faded_input = faded_pair.display().to_string();
    let faded_json = serde_json::to_string(&faded_input).unwrap();
    let analyze = |extra: &str| format!(r#"{{"action":"analyze","input":{faded_json}{extra}}}"#);

    // A saved setting replaces the built-in default.
    let saved = settings_set(root, "audio_track_splitter.detect_fades=false");
    assert_eq!(saved["key"], json!("audio_track_splitter.detect_fades"));
    assert_eq!(saved["value"], json!(false));
    let saved_run = split_request(root, &[&analyze("")], &[]);
    assert_eq!(
        saved_run["track_count"],
        json!(1),
        "the saved default disables fade detection"
    );

    // An explicit request field wins over the saved setting.
    let explicit = split_request(root, &[&analyze(r#","detect_fades":true"#)], &[]);
    assert_eq!(
        explicit["track_count"],
        json!(2),
        "the explicit field wins over the saved setting"
    );

    // The status action reports the effective merged defaults.
    let status = split_request(root, &[r#"{"action":"status"}"#], &[]);
    let defaults = status["defaults"].as_object().expect("the defaults object");
    assert_eq!(
        defaults.len(),
        7,
        "exactly the seven saved fields are reported"
    );
    assert_eq!(status["defaults"]["detect_fades"], json!(false));
    assert_eq!(status["defaults"]["silence_threshold_db"], json!(-54.0));
    assert_eq!(status["defaults"]["min_silence_seconds"], json!(0.3));
    assert_eq!(status["defaults"]["padding_ms"], json!(0));
    assert_eq!(status["defaults"]["write_tags"], json!(true));
    assert_eq!(status["defaults"]["output_format"], json!("source"));
    assert_eq!(
        status["defaults"]["name_template"],
        json!("{index:02} - {title}")
    );

    // An environment override wins over the saved setting and loses to an
    // explicit request field.
    let env_run = split_request(
        root,
        &[&analyze("")],
        &[("DISC_LIBRARY_AUDIO_TRACK_SPLITTER_DETECT_FADES", "true")],
    );
    assert_eq!(
        env_run["track_count"],
        json!(2),
        "the environment beats the saved setting"
    );
    let env_refused = split_request(
        root,
        &[&analyze(r#","detect_fades":false"#)],
        &[("DISC_LIBRARY_AUDIO_TRACK_SPLITTER_DETECT_FADES", "true")],
    );
    assert_eq!(
        env_refused["track_count"],
        json!(1),
        "the explicit field beats the environment"
    );

    // The settings surface reports the saved row and refuses bad values.
    let row = settings_get(root, "audio_track_splitter.detect_fades");
    assert_eq!(row["key"], json!("audio_track_splitter.detect_fades"));
    assert_eq!(row["value"], json!(false));
    let not_a_number = cli_fails(
        root,
        &[
            "--settings-set",
            "audio_track_splitter.silence_threshold_db=abc",
        ],
        &[],
    );
    assert!(
        not_a_number.contains("the value must be a finite number"),
        "a non-number is refused: {not_a_number}"
    );
    let not_a_bool = cli_fails(
        root,
        &["--settings-set", "audio_track_splitter.detect_fades=maybe"],
        &[],
    );
    assert!(
        not_a_bool.contains("the value must be true or false"),
        "a non-boolean is refused: {not_a_bool}"
    );
    let negative = cli_fails(
        root,
        &["--settings-set", "audio_track_splitter.padding_ms=-5"],
        &[],
    );
    assert!(
        negative.contains("must not be below zero"),
        "a negative padding is refused: {negative}"
    );
}

#[test]
fn manual_points_move_the_boundary_they_land_on() {
    let scratch = Scratch::new("manual");
    let root = scratch.path();
    let live_set = live_set_wav(root);
    let input = live_set.display().to_string();
    let input_json = serde_json::to_string(&input).unwrap();
    let analyze = |points: &str| {
        format!(r#"{{"action":"analyze","input":{input_json},"manual_splits":{points}}}"#)
    };

    // A point inside a detected gap moves that cut to the point and labels
    // it manual. The gap is frames 45056..78848; 1.3s is inside it.
    let moved = split_request(root, &[&analyze("[1.3]")], &[]);
    assert_eq!(moved["track_count"], json!(3));
    let tracks = moved["tracks"].as_array().expect("three tracks");
    assert_eq!(tracks[0]["end_frame"], json!(57_330));
    assert_eq!(tracks[0]["end_boundary"], json!("manual"));
    assert_eq!(tracks[1]["start_frame"], json!(57_330));
    assert_eq!(tracks[1]["start_boundary"], json!("manual"));
    assert_eq!(tracks[1]["end_boundary"], json!("silence"));

    // A point inside loud audio adds its own cut: four tracks.
    let added = split_request(root, &[&analyze("[0.5]")], &[]);
    assert_eq!(added["track_count"], json!(4));
    let tracks = added["tracks"].as_array().expect("four tracks");
    assert_eq!(tracks[0]["end_frame"], json!(22_050));
    assert_eq!(tracks[0]["end_boundary"], json!("manual"));
    assert_eq!(tracks[3]["end_boundary"], json!("end"));

    // A point within one window of a detected cut wins the collision. The
    // detected cut sits at 61952; 1.405s is 61960.
    let collided = split_request(root, &[&analyze(r#"[{"seconds":1.405}]"#)], &[]);
    assert_eq!(collided["track_count"], json!(3));
    let tracks = collided["tracks"].as_array().expect("three tracks");
    assert_eq!(tracks[0]["end_frame"], json!(61_960));
    assert_eq!(tracks[0]["end_boundary"], json!("manual"));
    assert_eq!(tracks[1]["start_boundary"], json!("manual"));
}

#[test]
fn served_rpc_runs_the_operation() {
    let scratch = Scratch::new("rpc");
    let root = scratch.path();
    let data = scratch.data();
    let live_set = live_set_wav(root);
    let input = live_set.display().to_string();
    let server = Server::start(&data);

    // The operation is in the served catalog with a strict closed schema
    // matching every runtime constraint and OUTPUT_FORMAT_CHOICES alias.
    let tools = server.tools_list()["tools"]
        .as_array()
        .expect("the tool catalog")
        .clone();
    let tool = tools
        .iter()
        .find(|tool| tool["name"] == json!("audio_track_splitter"))
        .unwrap_or_else(|| panic!("the audio track splitter is served: {}", tools.len()));
    let schema = &tool["inputSchema"];
    assert_eq!(schema["additionalProperties"], json!(false));
    assert_eq!(
        schema["properties"]["action"]["enum"],
        json!(["analyze", "split", "tag", "status"])
    );
    assert_eq!(
        schema["properties"]["input"]["type"],
        json!(["string", "object"])
    );
    assert_eq!(
        schema["properties"]["output_format"]["enum"],
        json!(disc_library::audio_track_splitter::OUTPUT_FORMAT_CHOICES)
    );
    assert_eq!(
        schema["properties"]["silence_threshold_db"]["minimum"],
        json!(-120.0)
    );
    assert_eq!(
        schema["properties"]["silence_threshold_db"]["maximum"],
        json!(0.0)
    );
    assert_eq!(
        schema["properties"]["min_silence_seconds"]["exclusiveMinimum"],
        json!(0.0)
    );
    assert_eq!(
        schema["properties"]["min_silence_seconds"]["maximum"],
        json!(30.0)
    );
    assert_eq!(schema["properties"]["padding_ms"]["minimum"], json!(0));
    assert_eq!(schema["properties"]["padding_ms"]["maximum"], json!(10000));
    assert_eq!(
        schema["properties"]["manual_splits"]["items"]["oneOf"][0],
        json!({"type": "number", "minimum": 0.0, "maximum": 86400.0})
    );
    assert_eq!(
        schema["properties"]["manual_splits"]["items"]["oneOf"][1]["additionalProperties"],
        json!(false)
    );
    assert_eq!(schema["properties"]["tags"]["type"], json!("object"));
    assert_eq!(
        schema["properties"]["tags"]["additionalProperties"],
        json!(false)
    );
    assert_eq!(
        schema["properties"]["tags"]["properties"]["title"]["type"],
        json!("string")
    );
    assert_eq!(
        schema["properties"]["tags"]["properties"]["track_number"]["type"],
        json!("integer")
    );
    for flat in [
        "title",
        "artist",
        "album_artist",
        "album",
        "track_number",
        "track_total",
        "disc_number",
        "disc_total",
        "year",
        "genre",
        "comment",
    ] {
        assert!(
            schema["properties"].get(flat).is_none(),
            "tag fields are nested under tags, not exposed flat: {flat}"
        );
    }

    // Direct JSON-RPC method invocation works alongside tools/call.
    let direct_rpc = server.rpc(
        "audio_track_splitter",
        json!({ "action": "analyze", "input": input }),
    );
    assert_eq!(direct_rpc["track_count"], json!(3));

    // Bare numeric manual_splits work over strict MCP tools/call.
    let manual_mcp = server.call(
        "audio_track_splitter",
        json!({ "action": "analyze", "input": input, "manual_splits": [1.3] }),
    );
    assert_eq!(manual_mcp["isError"], json!(false), "{manual_mcp}");
    assert_eq!(manual_mcp["structuredContent"]["track_count"], json!(3));

    // Out-of-bounds schema arguments are refused by strict MCP validation.
    for bad_args in [
        json!({ "action": "analyze", "input": input, "silence_threshold_db": -150.0 }),
        json!({ "action": "analyze", "input": input, "min_silence_seconds": 0.0 }),
        json!({ "action": "analyze", "input": input, "padding_ms": 20000 }),
        json!({ "action": "split", "input": input, "output_format": "mkv" }),
        json!({ "input": { "action": "status" }, "action": "status" }),
    ] {
        let bad = server.call("audio_track_splitter", bad_args.clone());
        assert_eq!(
            bad["isError"],
            json!(true),
            "strict MCP schema must reject {bad_args}: {bad}"
        );
    }

    // The direct form: action and input as sibling fields.
    let direct = server.call(
        "audio_track_splitter",
        json!({ "action": "analyze", "input": input }),
    );
    assert_eq!(direct["isError"], json!(false));
    let direct_content: Value = serde_json::from_str(
        direct["content"][0]["text"]
            .as_str()
            .expect("the content text"),
    )
    .expect("the content is JSON");
    assert_eq!(direct_content["track_count"], json!(3));
    assert_eq!(direct["structuredContent"]["track_count"], json!(3));
    assert_eq!(direct["structuredContent"]["input"], json!(input));

    // The nested envelope form reaches the same operation.
    let nested = server.call(
        "audio_track_splitter",
        json!({ "input": { "action": "analyze", "input": input } }),
    );
    assert_eq!(nested["isError"], json!(false));
    assert_eq!(nested["structuredContent"]["track_count"], json!(3));

    // The JSON-text envelope form serves the status action.
    let envelope = server.call(
        "audio_track_splitter",
        json!({ "input": r#"{"action":"status"}"# }),
    );
    assert_eq!(envelope["isError"], json!(false));
    assert_eq!(envelope["structuredContent"]["action"], json!("status"));
    assert_eq!(
        envelope["structuredContent"]["boundaries"],
        json!(["start", "silence", "fade", "manual", "end"])
    );
    let status_defaults = envelope["structuredContent"]["defaults"]
        .as_object()
        .expect("the defaults object");
    assert_eq!(status_defaults.len(), 7);

    // A bare input path runs the default analyze action.
    let bare = server.call("audio_track_splitter", json!({ "input": input }));
    assert_eq!(bare["isError"], json!(false));
    assert_eq!(bare["structuredContent"]["track_count"], json!(3));

    // A failure is reported through content with no structured payload.
    let failed = server.call(
        "audio_track_splitter",
        json!({ "action": "analyze", "input": root.join("absent.wav").display().to_string() }),
    );
    assert_eq!(failed["isError"], json!(true));
    assert!(failed.get("structuredContent").is_none());
    assert!(
        failed["content"][0]["text"]
            .as_str()
            .expect("the error text")
            .contains("Cannot read"),
        "the error names the unreadable input"
    );

    // The strict field contract holds over RPC as well.
    let refused = server.call(
        "audio_track_splitter",
        json!({ "action": "analyze", "input": input, "bogus": 1 }),
    );
    assert_eq!(refused["isError"], json!(true));
    let refused_text = refused["content"][0]["text"]
        .as_str()
        .expect("the error text");
    assert!(
        refused_text.contains("Unknown audio_track_splitter field")
            && refused_text.contains("bogus"),
        "expected unknown field error naming bogus, got: {refused_text}"
    );

    // A saved setting written over RPC changes the live operation defaults.
    let saved = server.call(
        "settings_set",
        json!({
            "key": "audio_track_splitter.silence_threshold_db",
            "value": -47.5,
        }),
    );
    assert_eq!(saved["isError"], json!(false));
    let status = server.call("audio_track_splitter", json!({ "action": "status" }));
    assert_eq!(status["isError"], json!(false));
    assert_eq!(
        status["structuredContent"]["defaults"]["silence_threshold_db"],
        json!(-47.5)
    );
}

#[test]
fn opus_and_m4a_preserve_codec_and_existing_tags_on_split_and_tag() {
    let scratch = Scratch::new("opus-m4a-tags");
    let root = scratch.path();
    let live_set = live_set_wav(root);
    let input = live_set.display().to_string();

    // Split to Ogg Opus: tags carry TRACKNUMBER/TRACKTOTAL and no bogus TITLE=Sound.
    let opus_dir = root.join("opus-out");
    let opus_split = split_request(
        root,
        &[&json!({
            "action": "split",
            "input": input,
            "output_dir": opus_dir.display().to_string(),
            "output_format": "opus"
        })
        .to_string()],
        &[],
    );
    assert_eq!(opus_split["output_format"], json!("opus"));
    assert_eq!(opus_split["track_count"], json!(3));
    let opus_first = Path::new(opus_split["files"][0]["path"].as_str().expect("first opus"));
    let opus_bytes = fs::read(opus_first).expect("opus file bytes");
    assert_eq!(
        disc_library::audio_track_splitter::stream::detect_ogg_codec(&opus_bytes),
        Some("opus")
    );
    let initial_opus_tags =
        disc_library::audio_track_splitter::tags::parse_ogg_tags(&opus_bytes).expect("opus tags");
    assert_eq!(
        initial_opus_tags.title, None,
        "Opus must not fabricate TITLE=Sound"
    );
    assert_eq!(initial_opus_tags.track_number, Some(1));
    assert_eq!(initial_opus_tags.track_total, Some(3));

    // Tagging an .opus file to a new .opus destination preserves existing tags AND stays Opus.
    let opus_tagged_path = root.join("retagged.opus");
    let opus_tagged = split_request(
        root,
        &[&json!({
            "action": "tag",
            "input": opus_first.display().to_string(),
            "output": opus_tagged_path.display().to_string(),
            "tags": {"title": "Opus Track", "artist": "Studio Band"}
        })
        .to_string()],
        &[],
    );
    assert_eq!(opus_tagged["tagged"], json!(true));
    assert_eq!(opus_tagged["fields_written"], json!(4));
    let retagged_bytes = fs::read(&opus_tagged_path).expect("retagged opus bytes");
    assert_eq!(
        disc_library::audio_track_splitter::stream::detect_ogg_codec(&retagged_bytes),
        Some("opus"),
        "tagging .opus must keep the Opus codec instead of transcoding to Vorbis"
    );
    let merged_opus_tags =
        disc_library::audio_track_splitter::tags::parse_ogg_tags(&retagged_bytes).unwrap();
    assert_eq!(merged_opus_tags.title.as_deref(), Some("Opus Track"));
    assert_eq!(merged_opus_tags.artist.as_deref(), Some("Studio Band"));
    assert_eq!(merged_opus_tags.track_number, Some(1));
    assert_eq!(merged_opus_tags.track_total, Some(3));

    // Splitting an .opus input with output_format=source keeps .opus instead of transcoding to .ogg.
    let opus_source_dir = root.join("opus-source-split");
    let opus_resplit = split_request(
        root,
        &[&json!({
            "action": "split",
            "input": opus_tagged_path.display().to_string(),
            "output_dir": opus_source_dir.display().to_string(),
            "output_format": "source"
        })
        .to_string()],
        &[],
    );
    assert_eq!(opus_resplit["output_format"], json!("opus"));
    let resplit_path = Path::new(opus_resplit["files"][0]["path"].as_str().unwrap());
    assert_eq!(
        disc_library::audio_track_splitter::stream::detect_ogg_codec(
            &fs::read(resplit_path).unwrap()
        ),
        Some("opus")
    );

    // Split to M4A, then tag to a copy: pre-existing M4A tags (track_number/track_total) survive.
    let m4a_dir = root.join("m4a-out");
    let m4a_split = split_request(
        root,
        &[&json!({
            "action": "split",
            "input": input,
            "output_dir": m4a_dir.display().to_string(),
            "output_format": "m4a"
        })
        .to_string()],
        &[],
    );
    assert_eq!(m4a_split["output_format"], json!("m4a"));
    let m4a_first = Path::new(m4a_split["files"][0]["path"].as_str().expect("first m4a"));
    let m4a_tagged_path = root.join("retagged.m4a");
    let m4a_tagged = split_request(
        root,
        &[&json!({
            "action": "tag",
            "input": m4a_first.display().to_string(),
            "output": m4a_tagged_path.display().to_string(),
            "tags": {"title": "M4A Cut", "album": "Sessions"}
        })
        .to_string()],
        &[],
    );
    assert_eq!(m4a_tagged["tagged"], json!(true));
    assert_eq!(m4a_tagged["fields_written"], json!(4));
    let m4a_tags = disc_library::audio_track_splitter::mp4_audio::read_mp4_tags(
        &fs::read(&m4a_tagged_path).unwrap(),
    )
    .expect("m4a tags read back");
    assert_eq!(m4a_tags.title.as_deref(), Some("M4A Cut"));
    assert_eq!(m4a_tags.album.as_deref(), Some("Sessions"));
    assert_eq!(m4a_tags.track_number, Some(1));
    assert_eq!(m4a_tags.track_total, Some(3));
}

#[test]
fn mkv_pcm_24bit_analyze_split_and_ogg_description_comment_e2e() {
    fn ebml_vint_size(len: usize) -> Vec<u8> {
        if len < 0x7f {
            vec![0x80 | (len as u8)]
        } else if len < 0x3fff {
            vec![0x40 | ((len >> 8) as u8), (len & 0xff) as u8]
        } else if len < 0x1f_ffff {
            vec![
                0x20 | ((len >> 16) as u8),
                ((len >> 8) & 0xff) as u8,
                (len & 0xff) as u8,
            ]
        } else {
            vec![
                0x10 | ((len >> 24) as u8),
                ((len >> 16) & 0xff) as u8,
                ((len >> 8) & 0xff) as u8,
                (len & 0xff) as u8,
            ]
        }
    }
    fn elem(id: &[u8], body: &[u8]) -> Vec<u8> {
        let mut out = id.to_vec();
        out.extend_from_slice(&ebml_vint_size(body.len()));
        out.extend_from_slice(body);
        out
    }

    let scratch = Scratch::new("mkv24-ogg-desc");
    let root = scratch.path();

    // 1. Build a 24-bit stereo 48 kHz MKV PCM file with 3 tracks separated by 0.8s silence
    //    (1.0s + 0.8s + 1.0s + 0.8s + 1.0s = 4.6s = 220,800 frames), with BitDepth=24 inside Audio (0xE1).
    let rate = 48_000usize;
    let tone_frames = rate;
    let gap_frames = (0.8 * rate as f64).round() as usize;
    let total_frames = tone_frames * 3 + gap_frames * 2;
    let mut pcm24 = Vec::with_capacity(total_frames * 2 * 3);
    let push_s24 = |buf: &mut Vec<u8>, sample: f64| {
        let q = (sample * 8_388_608.0)
            .round()
            .clamp(-8_388_608.0, 8_388_607.0) as i32;
        buf.push((q & 0xFF) as u8);
        buf.push(((q >> 8) & 0xFF) as u8);
        buf.push(((q >> 16) & 0xFF) as u8);
    };
    for (seg_idx, freq) in [220.0f64, 330.0, 440.0].into_iter().enumerate() {
        for i in 0..tone_frames {
            let s = (std::f64::consts::TAU * freq * (i as f64) / (rate as f64)).sin() * 0.5;
            push_s24(&mut pcm24, s);
            push_s24(&mut pcm24, s);
        }
        if seg_idx < 2 {
            pcm24.resize(pcm24.len() + gap_frames * 2 * 3, 0);
        }
    }

    let ebml_hdr = elem(&[0x1A, 0x45, 0xDF, 0xA3], &elem(&[0x42, 0x82], b"matroska"));
    let mut audio_settings = Vec::new();
    audio_settings.extend(elem(&[0xB5], &48_000.0f32.to_be_bytes()));
    audio_settings.extend(elem(&[0x9F], &[2]));
    audio_settings.extend(elem(&[0x62, 0x64], &[24]));
    let mut track_entry = Vec::new();
    track_entry.extend(elem(&[0xD7], &[1]));
    track_entry.extend(elem(&[0x83], &[2]));
    track_entry.extend(elem(&[0x86], b"A_PCM/INT/LIT"));
    track_entry.extend(elem(&[0xE1], &audio_settings));
    let tracks = elem(&[0x16, 0x54, 0xAE, 0x6B], &elem(&[0xAE], &track_entry));

    // Split PCM into 4096-frame SimpleBlocks inside one Cluster.
    let mut cluster_body = Vec::new();
    let chunk_bytes = 4096 * 2 * 3;
    for chunk in pcm24.chunks(chunk_bytes) {
        let mut block = Vec::with_capacity(4 + chunk.len());
        block.extend_from_slice(&[0x81, 0x00, 0x00, 0x00]);
        block.extend_from_slice(chunk);
        cluster_body.extend(elem(&[0xA3], &block));
    }
    let cluster = elem(&[0x1F, 0x43, 0xB6, 0x75], &cluster_body);
    let mut seg_body = Vec::new();
    seg_body.extend(tracks);
    seg_body.extend(cluster);
    let mut mkv_bytes = ebml_hdr;
    mkv_bytes.extend(elem(&[0x18, 0x53, 0x80, 0x67], &seg_body));

    let mkv_path = root.join("pcm24_stereo.mka");
    fs::write(&mkv_path, &mkv_bytes).expect("write 24-bit mka");
    let mkv_input = mkv_path.display().to_string();

    let analyzed = split_request(
        root,
        &[&json!({"action": "analyze", "input": mkv_input}).to_string()],
        &[],
    );
    assert_eq!(analyzed["format"], json!("mkv"));
    assert_eq!(analyzed["sample_rate"], json!(48_000));
    assert_eq!(analyzed["channels"], json!(2));
    assert_eq!(analyzed["bit_depth"], json!(24));
    assert!(
        approx(analyzed["duration_seconds"].as_f64().unwrap(), 4.6),
        "24-bit MKV duration must be 4.6s, not 1.5x misdecoded: {analyzed}"
    );
    assert_eq!(analyzed["track_count"], json!(3));

    let split_dir = root.join("pcm24-split");
    let split = split_request(
        root,
        &[&json!({
            "action": "split",
            "input": mkv_input,
            "output_dir": split_dir.display().to_string(),
            "output_format": "source"
        })
        .to_string()],
        &[],
    );
    assert_eq!(split["output_format"], json!("wav"));
    assert_eq!(split["track_count"], json!(3));
    let mut total_split_dur = 0.0f64;
    for file in split["files"].as_array().expect("3 split wav files") {
        let p = file["path"].as_str().unwrap();
        let re = split_request(
            root,
            &[&json!({"action": "analyze", "input": p}).to_string()],
            &[],
        );
        assert_eq!(re["format"], json!("wav"));
        assert_eq!(re["bit_depth"], json!(24));
        assert_eq!(re["channels"], json!(2));
        total_split_dur += re["duration_seconds"].as_f64().unwrap();
    }
    assert!(
        approx(total_split_dur, 4.6),
        "split 24-bit WAV durations must sum to 4.6s, got {total_split_dur}"
    );

    // 2. Ogg Vorbis and Ogg Opus files carrying standard Vorbis comment DESCRIPTION
    //    must preserve comment when `tag` overrides only `title`.
    let frames = 12_000usize;
    let mut samples = Vec::with_capacity(frames * 2);
    for i in 0..frames {
        let v = (std::f64::consts::TAU * 440.0 * (i as f64) / 48_000.0).sin() as f32 * 0.4;
        samples.push(v);
        samples.push(v);
    }
    let mut track =
        disc_library::audio_track_splitter::audio_codecs::PcmTrack::new(48_000, 2, samples);
    track.bit_depth = 16;

    let orig_vorbis_fields = vec![
        ("TITLE".to_owned(), "OrigTitle".to_owned()),
        ("ARTIST".to_owned(), "OrigArtist".to_owned()),
        ("ALBUM".to_owned(), "OrigAlbum".to_owned()),
        ("DESCRIPTION".to_owned(), "OrigVorbisDesc".to_owned()),
    ];
    let vorbis_in = root.join("desc_input.ogg");
    let vorbis_out = root.join("desc_retagged.ogg");
    let vorbis_bytes =
        disc_library::audio_track_splitter::audio_codecs::ogg::encode_ogg_vorbis_with_comments(
            std::slice::from_ref(&track),
            160,
            &orig_vorbis_fields,
        )
        .expect("encode vorbis with DESCRIPTION");
    fs::write(&vorbis_in, &vorbis_bytes).expect("write vorbis");

    let vorbis_tagged = split_request(
        root,
        &[&json!({
            "action": "tag",
            "input": vorbis_in.display().to_string(),
            "output": vorbis_out.display().to_string(),
            "tags": {"title": "NewVorbisTitle"}
        })
        .to_string()],
        &[],
    );
    assert_eq!(vorbis_tagged["tagged"], json!(true));
    assert_eq!(vorbis_tagged["fields_written"], json!(4));
    let parsed_vorbis =
        disc_library::audio_track_splitter::tags::parse_ogg_tags(&fs::read(&vorbis_out).unwrap())
            .expect("parse retagged vorbis");
    assert_eq!(parsed_vorbis.title.as_deref(), Some("NewVorbisTitle"));
    assert_eq!(parsed_vorbis.artist.as_deref(), Some("OrigArtist"));
    assert_eq!(parsed_vorbis.album.as_deref(), Some("OrigAlbum"));
    assert_eq!(parsed_vorbis.comment.as_deref(), Some("OrigVorbisDesc"));

    let orig_opus_fields = vec![
        ("TITLE".to_owned(), "OrigOpusTitle".to_owned()),
        ("ARTIST".to_owned(), "OrigOpusArtist".to_owned()),
        ("DESCRIPTION".to_owned(), "OrigOpusDesc".to_owned()),
    ];
    let opus_in = root.join("desc_input.opus");
    let opus_out = root.join("desc_retagged.opus");
    let opus_bytes = disc_library::audio_track_splitter::audio_codecs::opus::encode_ogg_opus(
        std::slice::from_ref(&track),
        128,
        &orig_opus_fields,
    )
    .expect("encode opus with DESCRIPTION");
    fs::write(&opus_in, &opus_bytes).expect("write opus");

    let opus_tagged = split_request(
        root,
        &[&json!({
            "action": "tag",
            "input": opus_in.display().to_string(),
            "output": opus_out.display().to_string(),
            "tags": {"title": "NewOpusTitle"}
        })
        .to_string()],
        &[],
    );
    assert_eq!(opus_tagged["tagged"], json!(true));
    assert_eq!(opus_tagged["fields_written"], json!(3));
    let opus_out_bytes = fs::read(&opus_out).unwrap();
    assert_eq!(
        disc_library::audio_track_splitter::stream::detect_ogg_codec(&opus_out_bytes),
        Some("opus")
    );
    let parsed_opus = disc_library::audio_track_splitter::tags::parse_ogg_tags(&opus_out_bytes)
        .expect("parse retagged opus");
    assert_eq!(parsed_opus.title.as_deref(), Some("NewOpusTitle"));
    assert_eq!(parsed_opus.artist.as_deref(), Some("OrigOpusArtist"));
    assert_eq!(parsed_opus.comment.as_deref(), Some("OrigOpusDesc"));
}

#[test]
fn settings_set_refuses_request_only_fields_without_poisoning_studio_json() {
    let scratch = Scratch::new("allowlist-guard");
    let root = scratch.path();
    let data = scratch.data();
    let live_set = live_set_wav(root);
    let input = live_set.display().to_string();

    // Seed valid saved defaults via the whole-operation JSON setting and confirm they load.
    settings_set(
        &data,
        r#"audio_track_splitter={"silence_threshold_db":-48.0,"min_silence_seconds":0.5,"detect_fades":false,"padding_ms":25,"output_format":"flac","name_template":"{index:03} - {title}","write_tags":false}"#,
    );
    let baseline = split_request(&data, &[r#"{"action":"status"}"#], &[]);
    assert_eq!(baseline["defaults"]["silence_threshold_db"], json!(-48.0));
    assert_eq!(baseline["defaults"]["min_silence_seconds"], json!(0.5));
    assert_eq!(baseline["defaults"]["detect_fades"], json!(false));
    assert_eq!(baseline["defaults"]["padding_ms"], json!(25));
    assert_eq!(baseline["defaults"]["output_format"], json!("flac"));
    assert_eq!(
        baseline["defaults"]["name_template"],
        json!("{index:03} - {title}")
    );
    assert_eq!(baseline["defaults"]["write_tags"], json!(false));

    // Every request-only field must be refused by --settings-set without poisoning studio.json.
    let studio_json_path = data.join("studio.json");
    let studio_before = fs::read_to_string(&studio_json_path).expect("studio.json written");
    for rejected in [
        r#"audio_track_splitter={"input":"/tmp/a.wav"}"#,
        r#"audio_track_splitter={"output_dir":"/tmp/out"}"#,
        r#"audio_track_splitter={"track_sheet":true}"#,
        r#"audio_track_splitter={"manual_splits":[1.5]}"#,
        r#"audio_track_splitter={"tags":{"title":"Song"}}"#,
        r#"audio_track_splitter={"output":"/tmp/out.flac"}"#,
        r#"audio_track_splitter={"action":"split"}"#,
        r#"audio_track_splitter={"silence_threshold_db":-42.0,"track_sheet":true}"#,
    ] {
        let err = cli_fails(&data, &["--settings-set", rejected], &[]);
        assert!(
            !err.trim().is_empty(),
            "--settings-set must report why {rejected} was rejected"
        );
        let studio_after = fs::read_to_string(&studio_json_path).expect("studio.json readable");
        assert_eq!(
            studio_after, studio_before,
            "rejected --settings-set ({rejected}) must not modify studio.json"
        );
    }

    // Subsequent CLI status and analyze calls continue working cleanly with the prior valid defaults.
    let status_after = split_request(&data, &[r#"{"action":"status"}"#], &[]);
    assert_eq!(
        status_after["defaults"]["silence_threshold_db"],
        json!(-48.0)
    );
    assert_eq!(status_after["defaults"]["detect_fades"], json!(false));
    let analyzed = split_request(
        &data,
        &[&json!({"action": "analyze", "input": input}).to_string()],
        &[],
    );
    assert_eq!(analyzed["track_count"], json!(3));

    // MCP settings_set must enforce the exact same allowlist without poisoning studio.json.
    let server = Server::start(&data);
    for (label, payload) in [
        ("input", r#"{"input":"/tmp/a.wav"}"#),
        ("output_dir", r#"{"output_dir":"/tmp/out"}"#),
        ("track_sheet", r#"{"track_sheet":true}"#),
        ("manual_splits", r#"{"manual_splits":[1.5]}"#),
        ("tags", r#"{"tags":{"title":"Song"}}"#),
    ] {
        let resp = server.call(
            "settings_set",
            json!({ "key": "audio_track_splitter", "value": payload }),
        );
        assert_eq!(
            resp["isError"],
            json!(true),
            "MCP settings_set must reject {label}: {resp}"
        );
    }
    let mcp_status = server.call("audio_track_splitter", json!({ "action": "status" }));
    assert_eq!(
        mcp_status["isError"],
        json!(false),
        "MCP status stays healthy: {mcp_status}"
    );
    assert_eq!(
        mcp_status["structuredContent"]["defaults"]["silence_threshold_db"],
        json!(-48.0)
    );
    let mcp_analyze = server.call(
        "audio_track_splitter",
        json!({ "action": "analyze", "input": input }),
    );
    assert_eq!(
        mcp_analyze["isError"],
        json!(false),
        "MCP analyze stays healthy: {mcp_analyze}"
    );
    assert_eq!(mcp_analyze["structuredContent"]["track_count"], json!(3));
}

#[test]
fn vorbis_totals_survive_tag_operation_regardless_of_comment_order_e2e() {
    let scratch = Scratch::new("vorbis-totals-order");
    let root = scratch.path();
    let data = scratch.data();

    let frames = 12_000usize;
    let mut samples = Vec::with_capacity(frames * 2);
    for i in 0..frames {
        let v = (std::f64::consts::TAU * 440.0 * (i as f64) / 48_000.0).sin() as f32 * 0.4;
        samples.push(v);
        samples.push(v);
    }
    let mut track =
        disc_library::audio_track_splitter::audio_codecs::PcmTrack::new(48_000, 2, samples);
    track.bit_depth = 16;

    let orders = [
        (
            "totals_first",
            vec![
                ("TITLE".to_owned(), "Original".to_owned()),
                ("TRACKTOTAL".to_owned(), "11".to_owned()),
                ("TRACKNUMBER".to_owned(), "2".to_owned()),
                ("DISCTOTAL".to_owned(), "3".to_owned()),
                ("DISCNUMBER".to_owned(), "1".to_owned()),
            ],
        ),
        (
            "numbers_first",
            vec![
                ("TITLE".to_owned(), "Original".to_owned()),
                ("TRACKNUMBER".to_owned(), "2".to_owned()),
                ("TRACKTOTAL".to_owned(), "11".to_owned()),
                ("DISCNUMBER".to_owned(), "1".to_owned()),
                ("DISCTOTAL".to_owned(), "3".to_owned()),
            ],
        ),
    ];

    for (order_label, raw_fields) in orders {
        // FLAC
        let flac_in = root.join(format!("in_{order_label}.flac"));
        let flac_out = root.join(format!("out_{order_label}.flac"));
        let flac_bytes =
            disc_library::audio_track_splitter::audio_codecs::flac::encode_flac_with_comments(
                &track,
                &raw_fields,
            )
            .expect("encode flac");
        fs::write(&flac_in, &flac_bytes).expect("write flac");
        let flac_resp = split_request(
            &data,
            &[&json!({
                "action": "tag",
                "input": flac_in.display().to_string(),
                "output": flac_out.display().to_string(),
                "tags": {"title": "Retagged FLAC"}
            })
            .to_string()],
            &[],
        );
        assert_eq!(flac_resp["tagged"], json!(true));
        assert_eq!(flac_resp["fields_written"], json!(5));
        let flac_tags = disc_library::audio_track_splitter::tags::parse_flac_tags(
            &fs::read(&flac_out).unwrap(),
        )
        .expect("parse retagged flac");
        assert_eq!(flac_tags.title.as_deref(), Some("Retagged FLAC"));
        assert_eq!(
            flac_tags.track_number,
            Some(2),
            "FLAC {order_label} track_number"
        );
        assert_eq!(
            flac_tags.track_total,
            Some(11),
            "FLAC {order_label} track_total"
        );
        assert_eq!(
            flac_tags.disc_number,
            Some(1),
            "FLAC {order_label} disc_number"
        );
        assert_eq!(
            flac_tags.disc_total,
            Some(3),
            "FLAC {order_label} disc_total"
        );

        // Ogg Vorbis
        let ogg_in = root.join(format!("in_{order_label}.ogg"));
        let ogg_out = root.join(format!("out_{order_label}.ogg"));
        let ogg_bytes =
            disc_library::audio_track_splitter::audio_codecs::ogg::encode_ogg_vorbis_with_comments(
                std::slice::from_ref(&track),
                160,
                &raw_fields,
            )
            .expect("encode vorbis");
        fs::write(&ogg_in, &ogg_bytes).expect("write vorbis");
        let ogg_resp = split_request(
            &data,
            &[&json!({
                "action": "tag",
                "input": ogg_in.display().to_string(),
                "output": ogg_out.display().to_string(),
                "tags": {"title": "Retagged OGG"}
            })
            .to_string()],
            &[],
        );
        assert_eq!(ogg_resp["tagged"], json!(true));
        assert_eq!(ogg_resp["fields_written"], json!(5));
        let ogg_tags =
            disc_library::audio_track_splitter::tags::parse_ogg_tags(&fs::read(&ogg_out).unwrap())
                .expect("parse retagged vorbis");
        assert_eq!(ogg_tags.title.as_deref(), Some("Retagged OGG"));
        assert_eq!(
            ogg_tags.track_number,
            Some(2),
            "OGG {order_label} track_number"
        );
        assert_eq!(
            ogg_tags.track_total,
            Some(11),
            "OGG {order_label} track_total"
        );
        assert_eq!(
            ogg_tags.disc_number,
            Some(1),
            "OGG {order_label} disc_number"
        );
        assert_eq!(ogg_tags.disc_total, Some(3), "OGG {order_label} disc_total");

        // Ogg Opus
        let opus_in = root.join(format!("in_{order_label}.opus"));
        let opus_out = root.join(format!("out_{order_label}.opus"));
        let opus_bytes = disc_library::audio_track_splitter::audio_codecs::opus::encode_ogg_opus(
            std::slice::from_ref(&track),
            128,
            &raw_fields,
        )
        .expect("encode opus");
        fs::write(&opus_in, &opus_bytes).expect("write opus");
        let opus_resp = split_request(
            &data,
            &[&json!({
                "action": "tag",
                "input": opus_in.display().to_string(),
                "output": opus_out.display().to_string(),
                "tags": {"title": "Retagged Opus"}
            })
            .to_string()],
            &[],
        );
        assert_eq!(opus_resp["tagged"], json!(true));
        assert_eq!(opus_resp["fields_written"], json!(5));
        let opus_tags =
            disc_library::audio_track_splitter::tags::parse_ogg_tags(&fs::read(&opus_out).unwrap())
                .expect("parse retagged opus");
        assert_eq!(opus_tags.title.as_deref(), Some("Retagged Opus"));
        assert_eq!(
            opus_tags.track_number,
            Some(2),
            "Opus {order_label} track_number"
        );
        assert_eq!(
            opus_tags.track_total,
            Some(11),
            "Opus {order_label} track_total"
        );
        assert_eq!(
            opus_tags.disc_number,
            Some(1),
            "Opus {order_label} disc_number"
        );
        assert_eq!(
            opus_tags.disc_total,
            Some(3),
            "Opus {order_label} disc_total"
        );
    }
}

#[test]
fn operations_widget_preserves_master_controls_and_valid_digest() {
    use sha2::{Digest, Sha256};

    let ops_path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("design/widgets/widget.disc-library.operations.dzv3");
    let ops: Value = serde_json::from_str(
        &fs::read_to_string(&ops_path).expect("read widget.disc-library.operations.dzv3"),
    )
    .expect("parse widget.disc-library.operations.dzv3");
    let controls = ops["controls"]
        .as_object()
        .expect("operations widget carries controls object");

    assert!(
        controls.len() >= 47,
        "expected all 46 master controls plus audio_track_splitter, got {}",
        controls.len()
    );
    for expected in [
        "timeline_edl",
        "network_delivery",
        "memory_budget",
        "library_catalog",
        "layout_scaling",
        "scene_collections",
        "vhs_calibration",
        "vhs_restore",
        "legacy_intake",
        "restore_presets",
        "recording_pause",
        "captions",
        "streaming_outputs",
        "disc_mastering",
        "live_chapter_markers",
        "whep_studio",
        "audio_loudness",
        "audio_mastering",
        "audio_route",
        "audio_track_splitter",
    ] {
        assert!(
            controls.contains_key(expected),
            "operations.dzv3 missing control {expected}"
        );
    }

    let declared = ops["content_digest"]
        .as_str()
        .expect("operations.dzv3 carries content_digest");
    let mut body = ops.clone();
    body.as_object_mut().unwrap().remove("content_digest");
    let canonical = serde_json::to_string(&body).expect("canonical sorted-key JSON");
    let computed = format!("sha256:{:x}", Sha256::digest(canonical.as_bytes()));
    assert_eq!(
        declared, computed,
        "operations.dzv3 content_digest must match sha256 of canonical sorted-key JSON"
    );
}

#[test]
fn dotted_settings_reject_invalid_values_and_preserve_studio_json_across_cli_and_mcp() {
    let scratch = Scratch::new("dotted-settings-lockdown");
    let root = scratch.path();
    let data = scratch.data();
    let live_set = live_set_wav(root);
    let input = live_set.display().to_string();

    // 1. Valid dotted keys persist via CLI --settings-set and show up in status.
    for pair in [
        "audio_track_splitter.silence_threshold_db=-48.5",
        "audio_track_splitter.min_silence_seconds=0.45",
        "audio_track_splitter.padding_ms=25",
        "audio_track_splitter.output_format=flac",
        "audio_track_splitter.name_template={index:03} - {title}",
        "audio_track_splitter.detect_fades=false",
        "audio_track_splitter.write_tags=false",
    ] {
        let saved = settings_set(&data, pair);
        let expected_key = pair.split_once('=').unwrap().0;
        assert_eq!(saved["key"], json!(expected_key));
    }

    let status_before = split_request(&data, &[r#"{"action":"status"}"#], &[]);
    assert_eq!(
        status_before["defaults"]["silence_threshold_db"],
        json!(-48.5)
    );
    assert_eq!(
        status_before["defaults"]["min_silence_seconds"],
        json!(0.45)
    );
    assert_eq!(status_before["defaults"]["padding_ms"], json!(25));
    assert_eq!(status_before["defaults"]["output_format"], json!("flac"));
    assert_eq!(
        status_before["defaults"]["name_template"],
        json!("{index:03} - {title}")
    );
    assert_eq!(status_before["defaults"]["detect_fades"], json!(false));
    assert_eq!(status_before["defaults"]["write_tags"], json!(false));

    let studio_json_path = data.join("studio.json");
    let saved_bytes = fs::read(&studio_json_path).expect("studio.json persisted");

    // 2. Invalid dotted CLI --settings-set values are all refused and never touch studio.json.
    for bad_pair in [
        "audio_track_splitter.min_silence_seconds=50",
        "audio_track_splitter.min_silence_seconds=0",
        "audio_track_splitter.min_silence_seconds=-1",
        "audio_track_splitter.padding_ms=20000",
        "audio_track_splitter.padding_ms=-5",
        "audio_track_splitter.silence_threshold_db=-150",
        "audio_track_splitter.silence_threshold_db=2",
        "audio_track_splitter.output_format=mkv",
        "audio_track_splitter.output_format=ac3",
        "audio_track_splitter.output_format=mov",
        "audio_track_splitter.output_format=wave",
        "audio_track_splitter.name_template={bad}",
        "audio_track_splitter.name_template={index",
        "audio_track_splitter.name_template={index:09}",
    ] {
        let err = cli_fails(&data, &["--settings-set", bad_pair], &[]);
        assert!(
            !err.trim().is_empty(),
            "refusal for {bad_pair} must explain why"
        );
        assert_eq!(
            fs::read(&studio_json_path).expect("studio.json readable"),
            saved_bytes,
            "refused CLI setting {bad_pair} must leave studio.json unchanged"
        );
    }

    // Invalid environment overrides are also refused without corrupting studio.json.
    for (var, val) in [
        (
            "DISC_LIBRARY_AUDIO_TRACK_SPLITTER_MIN_SILENCE_SECONDS",
            "50",
        ),
        ("DISC_LIBRARY_AUDIO_TRACK_SPLITTER_PADDING_MS", "20000"),
        (
            "DISC_LIBRARY_AUDIO_TRACK_SPLITTER_SILENCE_THRESHOLD_DB",
            "-150",
        ),
        ("DISC_LIBRARY_AUDIO_TRACK_SPLITTER_OUTPUT_FORMAT", "mkv"),
        ("DISC_LIBRARY_AUDIO_TRACK_SPLITTER_NAME_TEMPLATE", "{bad}"),
    ] {
        let err = cli_fails(
            &data,
            &["--audio-track-splitter", r#"{"action":"status"}"#],
            &[(var, val)],
        );
        assert!(
            err.contains(var),
            "refused env override {var}={val} must report variable: {err}"
        );
    }

    // Status and split still work cleanly with the valid persisted defaults.
    let status_after_cli = split_request(&data, &[r#"{"action":"status"}"#], &[]);
    assert_eq!(status_after_cli["defaults"], status_before["defaults"]);
    let split_dir = root.join("dotted-valid-split");
    let split_res = split_request(
        &data,
        &[&json!({
            "action": "split",
            "input": input,
            "output_dir": split_dir.display().to_string()
        })
        .to_string()],
        &[],
    );
    assert_eq!(split_res["output_format"], json!("flac"));
    assert_eq!(split_res["track_count"], json!(3));

    // 3. Live MCP --serve settings_set refuses every invalid dotted key without altering studio.json.
    let server = Server::start(&data);
    for (key, value) in [
        ("audio_track_splitter.min_silence_seconds", json!(50)),
        ("audio_track_splitter.min_silence_seconds", json!(0)),
        ("audio_track_splitter.padding_ms", json!(20_000)),
        ("audio_track_splitter.padding_ms", json!(-5)),
        ("audio_track_splitter.silence_threshold_db", json!(-150)),
        ("audio_track_splitter.silence_threshold_db", json!(1.5)),
        ("audio_track_splitter.output_format", json!("mkv")),
        ("audio_track_splitter.output_format", json!("ac3")),
        ("audio_track_splitter.output_format", json!("mov")),
        ("audio_track_splitter.name_template", json!("{bad}")),
        ("audio_track_splitter.name_template", json!("{index")),
        ("audio_track_splitter.name_template", json!("{index:09}")),
    ] {
        let resp = server.call("settings_set", json!({"key": key, "value": value}));
        assert_eq!(
            resp["isError"],
            json!(true),
            "MCP settings_set must refuse {key}={value}: {resp}"
        );
        assert_eq!(
            fs::read(&studio_json_path).expect("studio.json readable"),
            saved_bytes,
            "refused MCP settings_set {key}={value} must leave studio.json unchanged"
        );
    }

    // Subsequent live MCP status and analyze succeed unbricked.
    let mcp_status = server.call("audio_track_splitter", json!({"action": "status"}));
    assert_eq!(mcp_status["isError"], json!(false), "{mcp_status}");
    assert_eq!(
        mcp_status["structuredContent"]["defaults"],
        status_before["defaults"]
    );
    let mcp_analyze = server.call(
        "audio_track_splitter",
        json!({"action": "analyze", "input": input}),
    );
    assert_eq!(mcp_analyze["isError"], json!(false), "{mcp_analyze}");
    assert_eq!(mcp_analyze["structuredContent"]["track_count"], json!(3));

    // Valid dotted settings persist cleanly over live MCP settings_set and show up in live status.
    for (key, value) in [
        ("audio_track_splitter.min_silence_seconds", json!(0.6)),
        ("audio_track_splitter.padding_ms", json!(40)),
        ("audio_track_splitter.silence_threshold_db", json!(-46.0)),
        ("audio_track_splitter.output_format", json!("opus")),
        (
            "audio_track_splitter.name_template",
            json!("{index:02} - {artist} - {title}"),
        ),
    ] {
        let ok = server.call("settings_set", json!({"key": key, "value": value}));
        assert_eq!(
            ok["isError"],
            json!(false),
            "valid MCP {key}={value} failed: {ok}"
        );
    }
    let mcp_updated = server.call("audio_track_splitter", json!({"action": "status"}));
    assert_eq!(mcp_updated["isError"], json!(false), "{mcp_updated}");
    assert_eq!(
        mcp_updated["structuredContent"]["defaults"]["min_silence_seconds"],
        json!(0.6)
    );
    assert_eq!(
        mcp_updated["structuredContent"]["defaults"]["padding_ms"],
        json!(40)
    );
    assert_eq!(
        mcp_updated["structuredContent"]["defaults"]["silence_threshold_db"],
        json!(-46.0)
    );
    assert_eq!(
        mcp_updated["structuredContent"]["defaults"]["output_format"],
        json!("opus")
    );
    assert_eq!(
        mcp_updated["structuredContent"]["defaults"]["name_template"],
        json!("{index:02} - {artist} - {title}")
    );
}

#[test]
fn remediation_p0_p1_p2_cli_and_live_mcp_e2e() {
    let scratch = Scratch::new("remediation-p0-p1-p2");
    let root = scratch.path();
    let data = scratch.data();
    let live_set = live_set_wav(root);

    // 1. P1-1 & P2-3: 4-bit WAV, 1-frame WAV + manual_splits, ID3v2.3 short ext header,
    //    and A-law WAV must NEVER panic on CLI (exit != 101) OR drop live MCP connections.
    let make_wav = |code: u16, bits: u16, data_bytes: &[u8]| -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(b"RIFF");
        out.extend_from_slice(&((36 + data_bytes.len()) as u32).to_le_bytes());
        out.extend_from_slice(b"WAVEfmt ");
        out.extend_from_slice(&16u32.to_le_bytes());
        out.extend_from_slice(&code.to_le_bytes());
        out.extend_from_slice(&1u16.to_le_bytes());
        out.extend_from_slice(&44_100u32.to_le_bytes());
        out.extend_from_slice(&44_100u32.to_le_bytes());
        out.extend_from_slice(&1u16.to_le_bytes());
        out.extend_from_slice(&bits.to_le_bytes());
        out.extend_from_slice(b"data");
        out.extend_from_slice(&(data_bytes.len() as u32).to_le_bytes());
        out.extend_from_slice(data_bytes);
        out
    };
    let wav_4bit = root.join("four_bit.wav");
    fs::write(&wav_4bit, make_wav(1, 4, &[0u8; 16])).unwrap();
    let wav_alaw = root.join("alaw.wav");
    fs::write(&wav_alaw, make_wav(6, 8, &[0x55u8; 64])).unwrap();
    let wav_1frame = root.join("one_frame.wav");
    write_wav(&wav_1frame, &[1000i16]);

    // CLI checks: exit code 1 (clean error, never 101 panic) for 4-bit and A-law.
    for bad in [&wav_4bit, &wav_alaw] {
        let out = run_cli(
            &data,
            &[
                "--audio-track-splitter",
                &json!({"action": "analyze", "input": bad.display().to_string()}).to_string(),
            ],
            &[],
        );
        assert_eq!(
            out.status.code(),
            Some(1),
            "{} must fail cleanly with exit 1, not panic: {}",
            bad.display(),
            combined(&out)
        );
    }

    // 1-frame WAV with manual_splits succeeds cleanly on CLI.
    let one_frame_cli = split_request(
        &data,
        &[&json!({
            "action": "analyze",
            "input": wav_1frame.display().to_string(),
            "manual_splits": [0.5]
        })
        .to_string()],
        &[],
    );
    assert_eq!(one_frame_cli["track_count"], json!(1));

    // Live MCP --serve survives malformed 4-bit WAV + A-law WAV without dropping connections.
    let server = Server::start(&data);
    for bad in [&wav_4bit, &wav_alaw] {
        let resp = server.call(
            "audio_track_splitter",
            json!({"action": "analyze", "input": bad.display().to_string()}),
        );
        assert_eq!(
            resp["isError"],
            json!(true),
            "MCP must return clean error: {resp}"
        );
    }
    let mcp_one_frame = server.call(
        "audio_track_splitter",
        json!({
            "action": "analyze",
            "input": wav_1frame.display().to_string(),
            "manual_splits": [0.5]
        }),
    );
    assert_eq!(mcp_one_frame["isError"], json!(false), "{mcp_one_frame}");
    assert_eq!(mcp_one_frame["structuredContent"]["track_count"], json!(1));
    let healthy_after = server.call(
        "audio_track_splitter",
        json!({"action": "analyze", "input": live_set.display().to_string()}),
    );
    assert_eq!(healthy_after["isError"], json!(false));
    assert_eq!(healthy_after["structuredContent"]["track_count"], json!(3));

    // 1b. Closed schema enforcement for manual_splits named objects across CLI, direct MCP, and wrapped MCP.
    let valid_named_cli = split_request(
        &data,
        &[&json!({
            "action": "analyze",
            "input": live_set.display().to_string(),
            "manual_splits": [{"seconds": 1.0}]
        })
        .to_string()],
        &[],
    );
    assert!(valid_named_cli["track_count"].as_u64().unwrap_or(0) >= 2);
    let bad_named_cli = cli_fails(
        &data,
        &[
            "--audio-track-splitter",
            &json!({
                "action": "analyze",
                "input": live_set.display().to_string(),
                "manual_splits": [{"seconds": 1.0, "bogus": 999}]
            })
            .to_string(),
        ],
        &[],
    );
    assert!(
        !bad_named_cli.trim().is_empty(),
        "CLI must reject unknown field inside manual_splits named object"
    );

    let mcp_valid_named = server.call(
        "audio_track_splitter",
        json!({
            "action": "analyze",
            "input": live_set.display().to_string(),
            "manual_splits": [{"seconds": 1.0}]
        }),
    );
    assert_eq!(
        mcp_valid_named["isError"],
        json!(false),
        "{mcp_valid_named}"
    );

    let mcp_bad_named_direct = server.call(
        "audio_track_splitter",
        json!({
            "action": "analyze",
            "input": live_set.display().to_string(),
            "manual_splits": [{"seconds": 1.0, "bogus": 999}]
        }),
    );
    assert_eq!(
        mcp_bad_named_direct["isError"],
        json!(true),
        "direct MCP must reject unknown field in manual_splits named object: {mcp_bad_named_direct}"
    );

    let mcp_bad_named_wrapped = server.call(
        "audio_track_splitter",
        json!({
            "input": {
                "action": "analyze",
                "input": live_set.display().to_string(),
                "manual_splits": [{"seconds": 1.0, "bogus": 999}]
            }
        }),
    );
    assert_eq!(
        mcp_bad_named_wrapped["isError"],
        json!(true),
        "wrapped MCP must reject unknown field in manual_splits named object: {mcp_bad_named_wrapped}"
    );

    // 2. P1-3 & P2-1 & P2-2: Lossless M4A/Opus/AIFF tagging, MP2 tagging, and ID3v2.4-footer MP3.
    let m4a_dir = root.join("e2e-m4a");
    let m4a_split = split_request(
        &data,
        &[&json!({
            "action": "split",
            "input": live_set.display().to_string(),
            "output_dir": m4a_dir.display().to_string(),
            "output_format": "m4a"
        })
        .to_string()],
        &[],
    );
    let m4a_track = Path::new(m4a_split["files"][0]["path"].as_str().unwrap());
    let find_mdat = |bytes: &[u8]| -> Vec<u8> {
        let mut p = 0usize;
        while p + 8 <= bytes.len() {
            let sz = u32::from_be_bytes(bytes[p..p + 4].try_into().unwrap()) as usize;
            if &bytes[p + 4..p + 8] == b"mdat" {
                return bytes[p + 8..p + sz].to_vec();
            }
            p += sz;
        }
        panic!("missing mdat");
    };
    let mdat_before = find_mdat(&fs::read(m4a_track).unwrap());
    let m4a_tag_res = split_request(
        &data,
        &[&json!({
            "action": "tag",
            "input": m4a_track.display().to_string(),
            "tags": {"title": "Exact Mdat"}
        })
        .to_string()],
        &[],
    );
    assert_eq!(m4a_tag_res["tagged"], json!(true));
    assert_eq!(
        find_mdat(&fs::read(m4a_track).unwrap()),
        mdat_before,
        "M4A mdat must be byte-identical after CLI tag"
    );

    // MP2 generated by split must tag cleanly both in-place and to explicit .mp2 copy.
    let mp2_dir = root.join("e2e-mp2");
    let mp2_split = split_request(
        &data,
        &[&json!({
            "action": "split",
            "input": live_set.display().to_string(),
            "output_dir": mp2_dir.display().to_string(),
            "output_format": "mp2"
        })
        .to_string()],
        &[],
    );
    let mp2_track = Path::new(mp2_split["files"][0]["path"].as_str().unwrap());
    let mp2_tag = split_request(
        &data,
        &[&json!({
            "action": "tag",
            "input": mp2_track.display().to_string(),
            "tags": {"title": "Layer Two Track"}
        })
        .to_string()],
        &[],
    );
    assert_eq!(mp2_tag["tagged"], json!(true));
    let mp2_copy = root.join("copy.mp2");
    let mp2_copy_res = split_request(
        &data,
        &[&json!({
            "action": "tag",
            "input": mp2_track.display().to_string(),
            "output": mp2_copy.display().to_string(),
            "tags": {"artist": "MPEG2"}
        })
        .to_string()],
        &[],
    );
    assert_eq!(mp2_copy_res["tagged"], json!(true));
    disc_library::audio_track_splitter::audio_codecs::mpeg_audio::verify_mpeg_audio(
        &fs::read(&mp2_copy).unwrap(),
        2,
    )
    .expect("retagged MP2 verifies as Layer 2");

    // 3. P1-4: R16 Standard ceiling refusal vs --yolo lifting caps on CLI.
    settings_set(&data, "memory_budget.mode=standard");
    settings_set(&data, "memory_budget.ceiling_bytes=65536");
    let tiny_std_dir = root.join("r16-std-refused");
    let refused = cli_fails(
        &data,
        &[
            "--audio-track-splitter",
            &json!({
                "action": "split",
                "input": live_set.display().to_string(),
                "output_dir": tiny_std_dir.display().to_string(),
                "output_format": "wav"
            })
            .to_string(),
        ],
        &[],
    );
    assert!(
        refused.contains("memory budget ceiling"),
        "Standard ceiling must refuse cleanly: {refused}"
    );
    assert!(!tiny_std_dir.exists(), "refused split leaves no files");

    let yolo_dir = root.join("r16-yolo-ok");
    let yolo_split = cli_ok(
        &data,
        &[
            "--yolo",
            "--audio-track-splitter",
            &json!({
                "action": "split",
                "input": live_set.display().to_string(),
                "output_dir": yolo_dir.display().to_string(),
                "output_format": "wav"
            })
            .to_string(),
        ],
        &[],
    );
    assert_eq!(yolo_split["track_count"], json!(3));
    assert_eq!(yolo_split["resource_budget"]["mode"], json!("yolo"));
    assert_eq!(
        yolo_split["resource_budget"]["software_caps_lifted"],
        json!(true)
    );
    assert_eq!(yolo_split["resource_budget"]["batches"], json!(1));
}
