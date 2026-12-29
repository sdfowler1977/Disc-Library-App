//! Exercise acoustic fingerprint matching end to end: the command line, the
//! served RPC surface, the settings surfaces, and real synthesized material
//! that has been gain-changed, trimmed, lossily re-encoded, resampled and
//! left as an unrelated control.

use serde_json::{json, Value};
use std::{
    fs,
    io::{BufRead, BufReader, Read, Write},
    net::{TcpListener, TcpStream},
    path::{Path, PathBuf},
    process::{Child, Command, Output, Stdio},
    time::{Duration, SystemTime},
};

use disc_library::audio_codecs::{
    flac::encode_flac, mpeg_audio::encode_mp3, ogg::encode_ogg_vorbis, resample_f32, PcmTrack,
};

// ---------------------------------------------------------------------------
// The synthesized material.
// ---------------------------------------------------------------------------

const RATE: u32 = 44_100;
const SECONDS: usize = 12;

/// A multi-segment tone performance: four segments, each mixing two tones at
/// different amplitudes, so the constellation carries stable, distinctive
/// peaks through the whole file.
fn performance_samples() -> Vec<f32> {
    let frames = SECONDS * RATE as usize;
    let mut samples = vec![0.0f32; frames];
    let segments: [(f64, f64, [(f64, f64); 2]); 4] = [
        (0.0, 3.0, [(440.0, 0.55), (1320.0, 0.20)]),
        (3.0, 6.0, [(660.0, 0.50), (990.0, 0.25)]),
        (6.0, 9.0, [(880.0, 0.45), (1760.0, 0.15)]),
        (9.0, 12.0, [(550.0, 0.50), (1100.0, 0.22)]),
    ];
    for (start, end, tones) in segments {
        let from = (start * RATE as f64) as usize;
        let to = (end * RATE as f64) as usize;
        for index in from..to {
            let t = index as f64 / RATE as f64;
            let mut value = 0.0f32;
            for &(hz, amplitude) in &tones {
                value += ((2.0 * std::f64::consts::PI * hz * t).sin() * amplitude) as f32;
            }
            samples[index] = value;
        }
    }
    samples
}

/// A deterministic noise signal: the unrelated control that shares no
/// constellation with the performance.
fn noise_samples(frames: usize) -> Vec<f32> {
    let mut state = 0x9E3779B97F4A7C15u64;
    (0..frames)
        .map(|_| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            ((state >> 33) as f32 / 268_435_456.0) * 2.0 - 1.0
        })
        .collect()
}

/// A 16-bit PCM mono WAV file.
fn write_wav(path: &Path, sample_rate: u32, samples: &[f32]) {
    let data_len = (samples.len() * 2) as u32;
    let mut bytes = Vec::with_capacity(44 + samples.len() * 2);
    bytes.extend_from_slice(b"RIFF");
    bytes.extend_from_slice(&(36 + data_len).to_le_bytes());
    bytes.extend_from_slice(b"WAVEfmt ");
    bytes.extend_from_slice(&16u32.to_le_bytes());
    bytes.extend_from_slice(&1u16.to_le_bytes());
    bytes.extend_from_slice(&1u16.to_le_bytes());
    bytes.extend_from_slice(&sample_rate.to_le_bytes());
    bytes.extend_from_slice(&(sample_rate * 2).to_le_bytes());
    bytes.extend_from_slice(&2u16.to_le_bytes());
    bytes.extend_from_slice(&16u16.to_le_bytes());
    bytes.extend_from_slice(b"data");
    bytes.extend_from_slice(&data_len.to_le_bytes());
    for sample in samples {
        let quantised = (sample.clamp(-1.0, 1.0) * 32_767.0).round() as i16;
        bytes.extend_from_slice(&quantised.to_le_bytes());
    }
    fs::write(path, bytes).unwrap_or_else(|e| panic!("{} is written: {e}", path.display()));
}

fn scratch(name: &str) -> PathBuf {
    let root = std::env::current_dir()
        .unwrap()
        .join("bloat/tmp")
        .join(format!(
            "{name}-{}-{}",
            std::process::id(),
            SystemTime::now()
                .duration_since(SystemTime::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
    fs::create_dir_all(&root).unwrap();
    root
}

/// One scratch workspace: a fixture folder, a data folder for the product's
/// own state, and every copy of the performance the matching has to find.
struct Fixtures {
    root: PathBuf,
    data: PathBuf,
    index: PathBuf,
    original: PathBuf,
    gained: PathBuf,
    trimmed: PathBuf,
    mp3: PathBuf,
    ogg: PathBuf,
    flac: PathBuf,
    resampled: PathBuf,
    unrelated: PathBuf,
    nested: PathBuf,
}

impl Fixtures {
    fn build(name: &str) -> Self {
        let root = scratch(name);
        let data = root.join("data");
        fs::create_dir_all(&data).expect("the data directory is created");
        let samples = performance_samples();

        let original = root.join("performance.wav");
        write_wav(&original, RATE, &samples);

        let gained_samples: Vec<f32> = samples.iter().map(|sample| sample * 0.31).collect();
        let gained = root.join("performance-gain.wav");
        write_wav(&gained, RATE, &gained_samples);

        let from = 2 * RATE as usize;
        let to = 10 * RATE as usize;
        let trimmed = root.join("performance-trimmed.wav");
        write_wav(&trimmed, RATE, &samples[from..to]);

        let track = PcmTrack::new(RATE, 1, samples.clone());
        let mp3 = root.join("performance.mp3");
        fs::write(&mp3, encode_mp3(&track, 192).expect("the mp3 encodes"))
            .expect("the mp3 is written");
        let ogg = root.join("performance.ogg");
        fs::write(&ogg, encode_ogg_vorbis(&[track.clone()], 160).expect("the ogg encodes"))
            .expect("the ogg is written");
        let flac = root.join("performance.flac");
        fs::write(&flac, encode_flac(&track).expect("the flac encodes"))
            .expect("the flac is written");

        let resampled_samples = resample_f32(&samples, 1, RATE, 48_000);
        let resampled = root.join("performance-48k.wav");
        write_wav(&resampled, 48_000, &resampled_samples);

        let unrelated = root.join("unrelated-noise.wav");
        write_wav(&unrelated, RATE, &noise_samples(SECONDS * RATE as usize));

        let album = root.join("album");
        fs::create_dir_all(&album).expect("the nested folder is created");
        let nested = album.join("performance-copy.wav");
        write_wav(&nested, RATE, &samples);

        Fixtures {
            index: root.join("fingerprint-index.jsonl"),
            root,
            data,
            original,
            gained,
            trimmed,
            mp3,
            ogg,
            flac,
            resampled,
            unrelated,
            nested,
        }
    }
}

// ---------------------------------------------------------------------------
// Command line helpers.
// ---------------------------------------------------------------------------

fn command(data: &Path, args: &[&str]) -> Command {
    let mut command = Command::new(env!("CARGO_BIN_EXE_disc-library"));
    command.env("DISC_LIBRARY_DATA", data);
    command.args(args);
    command
}

fn combined(output: &Output) -> String {
    format!(
        "{}{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    )
}

fn cli_ok(data: &Path, args: &[&str]) -> Value {
    let output = command(data, args).output().expect("the product binary runs");
    assert!(
        output.status.success(),
        "the command {args:?} succeeds: {}",
        combined(&output)
    );
    let text = String::from_utf8(output.stdout).expect("the answer is UTF-8");
    serde_json::from_str(text.trim()).unwrap_or_else(|e| {
        panic!("the command {args:?} answers with JSON: {e}: {text}")
    })
}

fn cli_fails(data: &Path, args: &[&str]) -> String {
    let output = command(data, args).output().expect("the product binary runs");
    assert!(
        !output.status.success(),
        "the command {args:?} must fail: {}",
        combined(&output)
    );
    combined(&output)
}

fn fingerprint_ok(data: &Path, request: &Value) -> Value {
    cli_ok(data, &["--audio-fingerprint", &request.to_string()])
}

fn fingerprint_fails(data: &Path, request: &Value) -> String {
    cli_fails(data, &["--audio-fingerprint", &request.to_string()])
}

fn settings_set(data: &Path, pair: &str) -> Value {
    cli_ok(data, &["--settings-set", pair])
}

fn settings_get(data: &Path, key: &str) -> Value {
    cli_ok(data, &["--settings-get", key])
}

fn scan(data: &Path, index: &Path, sources: &[&Path], recursive: bool) -> Value {
    fingerprint_ok(
        data,
        &json!({
            "action": "scan",
            "sources": sources.iter().map(|s| json!(s.display().to_string())).collect::<Vec<Value>>(),
            "index_path": index.display().to_string(),
            "recursive": recursive,
        }),
    )
}

fn list_index(data: &Path, index: &Path) -> Value {
    fingerprint_ok(
        data,
        &json!({"action": "index", "index_path": index.display().to_string()}),
    )
}

// ---------------------------------------------------------------------------
// Answer helpers.
// ---------------------------------------------------------------------------

fn between(value: f64, low: f64, high: f64) -> bool {
    value >= low && value <= high
}

fn find_match<'a>(response: &'a Value, suffix: &str) -> &'a Value {
    response["matches"]
        .as_array()
        .unwrap_or_else(|| panic!("the response carries matches: {response}"))
        .iter()
        .find(|entry| {
            entry["record"]
                .as_str()
                .is_some_and(|record| record.ends_with(suffix))
        })
        .unwrap_or_else(|| panic!("the {suffix} candidate is reported: {response}"))
}

fn offset_of(entry: &Value) -> f64 {
    entry["offset_seconds"].as_f64().expect("an offset")
}

fn overlap_of(entry: &Value) -> f64 {
    entry["overlap_seconds"].as_f64().expect("an overlap")
}

fn confidence_of(entry: &Value) -> f64 {
    entry["confidence_percent"]
        .as_f64()
        .expect("a confidence")
}

// ---------------------------------------------------------------------------
// The served RPC helper.
// ---------------------------------------------------------------------------

fn free_port() -> u16 {
    let listener = TcpListener::bind("127.0.0.1:0").expect("a free port is found");
    listener.local_addr().expect("the port is reported").port()
}

/// The sixteen-line settings file the served product reads; line index 9 is
/// the MCP door and must be true before --serve will listen.
fn seed_settings(data: &Path) {
    let settings = "\n1080\nfalse\nfalse\ntrue\nfalse\n\n\nfalse\ntrue\nfalse\nfalse\ncpu\nfalse\n\n";
    fs::write(data.join("settings"), settings).expect("the settings file is written");
}

struct Server {
    port: u16,
    key: String,
    child: Child,
}

impl Server {
    fn start(data: &Path) -> Self {
        seed_settings(data);
        let port = free_port();
        let mut child = command(data, &["--serve", &port.to_string()])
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
            .set_read_timeout(Some(Duration::from_secs(300)))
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
            serde_json::from_slice(body)
                .unwrap_or_else(|e| panic!("the response parses: {e}: {}", String::from_utf8_lossy(body)))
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
        self.rpc("tools/call", json!({ "name": name, "arguments": arguments }))
    }
}

impl Drop for Server {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

// ---------------------------------------------------------------------------
// The status and the index lifecycle.
// ---------------------------------------------------------------------------

#[test]
fn status_reports_the_settings_and_the_index() {
    let fixtures = Fixtures::build("status");
    let data = &fixtures.data;

    // A fresh status reports the defaults and an empty index.
    let status = fingerprint_ok(data, &json!({"action": "status"}));
    assert_eq!(status["action"], json!("status"));
    assert_eq!(status["records"], json!(0));
    assert_eq!(status["skipped_records"], json!(0));
    assert_eq!(status["threshold_percent"], json!(40.0));
    assert_eq!(status["min_match_seconds"], json!(3.0));
    assert_eq!(status["fft_size"], json!(4096));
    assert_eq!(status["hop_samples"], json!(1024));
    assert_eq!(status["max_peaks_per_frame"], json!(8));
    assert_eq!(status["max_times_per_hash"], json!(8));
    assert_eq!(status["compatible"], json!(true));
    assert_eq!(status["incompatible_records"], json!(0));
    assert_eq!(status["workers"], json!(0));
    assert_eq!(status["recursive"], json!(true));
    assert_eq!(status["format"], json!("audio-fingerprint.constellation"));
    assert!(
        status["index_path"]
            .as_str()
            .is_some_and(|path| !path.is_empty()),
        "the status names the index it watches: {status}"
    );

    // Saved settings replace the reported settings and the index location.
    settings_set(
        data,
        &format!("audio_fingerprint.index_path={}", fixtures.index.display()),
    );
    settings_set(data, "audio_fingerprint.threshold_percent=72.5");
    let status = fingerprint_ok(data, &json!({"action": "status"}));
    assert_eq!(status["index_path"], json!(fixtures.index.display().to_string()));
    assert_eq!(status["threshold_percent"], json!(72.5));

    // Scanning fills the index the status then reports.
    let scanned = scan(data, &fixtures.index, &[&fixtures.root], true);
    assert_eq!(scanned["action"], json!("scan"));
    assert_eq!(scanned["indexed"], json!(9));
    let status = fingerprint_ok(data, &json!({"action": "status"}));
    assert_eq!(status["records"], json!(9));
    assert_eq!(status["skipped_records"], json!(0));
}

#[test]
fn fingerprint_measures_one_file() {
    let fixtures = Fixtures::build("fingerprint");
    let data = &fixtures.data;

    let measured = fingerprint_ok(
        data,
        &json!({"action": "fingerprint", "source": fixtures.original.display().to_string()}),
    );
    assert_eq!(measured["action"], json!("fingerprint"));
    assert_eq!(measured["source"], json!(fixtures.original.display().to_string()));
    assert_eq!(measured["sample_rate"], json!(RATE));
    assert!(
        between(measured["duration_seconds"].as_f64().expect("a duration"), 11.9, 12.1),
        "the duration is the file's: {measured}"
    );
    assert!(measured["peak_count"].as_u64().expect("peaks") > 100);
    assert!(measured["hash_count"].as_u64().expect("hashes") > 100);

    // The copy at another sample rate reports its own rate and carries the
    // same content.
    let resampled = fingerprint_ok(
        data,
        &json!({"action": "fingerprint", "source": fixtures.resampled.display().to_string()}),
    );
    assert_eq!(resampled["sample_rate"], json!(48_000));
    assert!(
        between(resampled["duration_seconds"].as_f64().expect("a duration"), 11.9, 12.1),
        "the resampled copy keeps the duration: {resampled}"
    );
    assert!(resampled["hash_count"].as_u64().expect("hashes") > 100);

    // A missing file is refused by name.
    let missing = fixtures.root.join("absent.wav");
    let fault = fingerprint_fails(
        data,
        &json!({"action": "fingerprint", "source": missing.display().to_string()}),
    );
    assert!(fault.contains("absent.wav"), "the refusal names the file: {fault}");
}

// ---------------------------------------------------------------------------
// The batch scan.
// ---------------------------------------------------------------------------

fn two_track_movie(path: &Path, first: &[f32], second: &[f32], languages: [[u8; 3]; 2]) {
    use disc_library::media_pipeline::{
        mp4::{AudioTrackSpec, Mp4Writer, PcmDepth},
        types::MediaTags,
    };
    let mut writer = Mp4Writer::create(path, 0, 0, 1, &MediaTags::default(), &[]).unwrap();
    for (samples, language, rate) in [
        (first, languages[0], 16_000),
        (second, languages[1], RATE / 2),
    ] {
        let track = writer.add_audio(AudioTrackSpec::pcm(
            "",
            language,
            rate,
            1,
            PcmDepth::Float32,
        ));
        writer.write_pcm_samples(track, samples).unwrap();
    }
    writer.finish().unwrap();
}

#[test]
fn multitrack_fingerprints_find_a_secondary_recording_through_cli_and_served_rpc() {
    let root = scratch("fingerprint-tracks");
    let data = root.join("data");
    fs::create_dir(&data).unwrap();
    let movie = root.join("program.mov");
    let query = root.join("excerpt.wav");
    let index = data.join("tracks.jsonl");
    let excerpt: Vec<_> = performance_samples()
        .into_iter()
        .take(6 * RATE as usize)
        .step_by(2)
        .collect();
    two_track_movie(
        &movie,
        &noise_samples(5 * 16_000),
        &excerpt,
        [*b"eng", *b"fra"],
    );
    write_wav(&query, RATE / 2, &excerpt);

    let scan_request = json!({"action":"scan", "index_path":index, "source":movie});
    let query_request = json!({"action":"match", "index_path":index, "source":query});
    let primary = fingerprint_ok(&data, &scan_request);
    assert_eq!(primary["indexed"], 1, "{primary}");
    assert_eq!(fingerprint_ok(&data, &query_request)["matched"], 0);
    let mut all = scan_request.clone();
    all["audio_track"] = json!("all");
    let scanned = fingerprint_ok(&data, &all);
    assert_eq!(scanned["indexed"], 2, "{scanned}");
    assert_eq!(scanned["records"], 2);
    for (i, rate) in [16_000, RATE / 2].into_iter().enumerate() {
        let row = &scanned["results"][i];
        assert_eq!(row["audio_track"], i + 1);
        assert_eq!(row["sample_rate"], rate);
        assert!(row["hash_count"].as_u64().unwrap() > 0);
    }
    let matched = fingerprint_ok(&data, &query_request);
    assert_eq!(matched["matched"], 1, "{matched}");
    assert_eq!(matched["matches"][0]["audio_track"], 2);
    assert_eq!(matched["matches"][0]["query_audio_track"], 1);
    assert_eq!(fs::read_dir(&data).unwrap().count(), 1);

    // A single-track rescan replaces just that record. Both the automatic
    // analysis upgrade and an explicit reindex keep the other track intact.
    let rescan = fingerprint_ok(
        &data,
        &json!({
            "action":"scan", "source":movie, "index_path":index, "audio_track":2, "hop_samples":512,
        }),
    );
    assert_eq!(rescan["indexed"], 1);
    assert_eq!(rescan["reindexed"], 1);
    assert_eq!(rescan["records"], 2);
    let rebuilt = fingerprint_ok(
        &data,
        &json!({
            "action":"index", "index_path":index, "reindex":true,
        }),
    );
    assert_eq!(rebuilt["reindexed"], 2);
    for (i, rate) in [16_000, RATE / 2].into_iter().enumerate() {
        assert_eq!(rebuilt["records"][i]["audio_track"], i + 1);
        assert_eq!(rebuilt["records"][i]["sample_rate"], rate);
    }
    let before = fs::read(&index).unwrap();
    let failed = fingerprint_ok(
        &data,
        &json!({
            "action":"scan", "source":movie, "index_path":index, "audio_track":3,
        }),
    );
    assert_eq!(failed["failed"], 1);
    assert_eq!(failed["indexed"], 0);
    assert!(failed["results"][0]["error"]
        .as_str()
        .unwrap()
        .contains("track 3"));
    assert_eq!(fs::read(&index).unwrap(), before);
    assert_eq!(fingerprint_ok(&data, &query_request), matched);

    settings_set(&data, r#"audio_fingerprint={"audio_track":2}"#);
    let measure = json!({"action":"fingerprint", "source":movie});
    let selected = fingerprint_ok(&data, &measure);
    assert_eq!(selected["audio_track"], 2);
    assert_eq!(selected["sample_rate"], RATE / 2);
    settings_set(&data, "audio_fingerprint.audio_track=all");
    assert_eq!(
        settings_get(&data, "audio_fingerprint.audio_track")["value"],
        "all"
    );
    let both = fingerprint_ok(&data, &measure);
    assert_eq!(both["tracks"].as_array().unwrap().len(), 2);
    assert_eq!(both["tracks"][1], selected["tracks"][0]);
    assert!(!cli_fails(
        &data,
        &["--settings-set", "audio_fingerprint.audio_track=0"]
    )
    .is_empty());
    assert!(!cli_fails(
        &data,
        &["--settings-set", r#"audio_fingerprint={"audio_track":-1}"#]
    )
    .is_empty());
    let single_error = fingerprint_fails(
        &data,
        &json!({
            "action":"fingerprint", "source":query, "audio_track":2,
        }),
    );
    assert!(single_error.contains("track 2"), "{single_error}");

    let server = Server::start(&data);
    let served = server.rpc("audio_fingerprint", measure);
    assert_eq!(served, both);
    let schema = server.tools_list()["tools"]
        .as_array()
        .unwrap()
        .iter()
        .find(|tool| tool["name"] == "audio_fingerprint")
        .unwrap()["inputSchema"]
        .clone();
    assert_eq!(schema["properties"]["audio_track"]["default"], "primary");
    let wrapped = server.call(
        "audio_fingerprint",
        json!({"input":{
            "action":"match", "source":movie, "audio_track":2, "sources":[query],
        }}),
    );
    assert_eq!(wrapped["isError"], false, "{wrapped}");
    let hit = &wrapped["structuredContent"]["matches"][0];
    assert_eq!(hit["matched"], true);
    assert_eq!(hit["query_audio_track"], 2);
    assert_eq!(hit["audio_track"], 1);
    let all_queries = server.rpc(
        "audio_fingerprint",
        json!({
            "action":"match", "source":movie, "sources":[query, movie], "audio_track":"all",
        }),
    );
    assert_eq!(all_queries["comparisons"], 2);
    assert_eq!(all_queries["matched"], 1);
    assert_eq!(all_queries["matches"][0], *hit);
    let explicit = server.rpc(
        "audio_fingerprint",
        json!({
            "action":"match", "source":query, "sources":[movie], "audio_track":1,
        }),
    );
    assert_eq!(explicit["candidates"], 2);
    assert_eq!(explicit["matched"], 1);
    assert_eq!(explicit["matches"][0]["audio_track"], 2);
    assert_eq!(
        explicit["matches"][0]["confidence_percent"],
        matched["matches"][0]["confidence_percent"]
    );
    let rpc_index = data.join("served.jsonl");
    let rpc_scan = server.call(
        "audio_fingerprint",
        json!({
            "action":"scan", "source":movie, "index_path":rpc_index, "audio_track":"all",
        }),
    );
    assert_eq!(rpc_scan["structuredContent"]["results"], scanned["results"]);
    for bad in [
        json!(3),
        json!(-1),
        json!(0),
        json!(1.5),
        json!("both"),
        json!(true),
    ] {
        let refusal = server.call(
            "audio_fingerprint",
            json!({
                "action":"fingerprint", "source":movie, "audio_track":bad,
            }),
        );
        assert_eq!(refusal["isError"], true, "{refusal}");
        assert!(refusal.get("structuredContent").is_none());
    }
    let healthy = server.rpc(
        "audio_fingerprint",
        json!({
            "action":"match", "source":query, "index_path":rpc_index,
        }),
    );
    assert_eq!(healthy["matches"], matched["matches"]);
    let unrelated = server.call("settings_get", json!({"key":"memory_budget.mode"}));
    assert_eq!(unrelated["isError"], false, "{unrelated}");
}

#[test]
fn multitrack_primary_preference_and_silent_track_failures_preserve_container_numbers() {
    let root = scratch("fingerprint-track-order");
    let data = root.join("data");
    fs::create_dir(&data).unwrap();
    let movie = root.join("program.mov");
    let index = data.join("index.jsonl");
    let excerpt = &performance_samples()[..3 * RATE as usize];
    two_track_movie(&movie, &vec![0.0; 16_000], excerpt, [*b"fra", *b"eng"]);
    let preferred = fingerprint_ok(&data, &json!({"action":"fingerprint", "source":movie}));
    assert_eq!(preferred["audio_track"], 2);
    let error = fingerprint_fails(
        &data,
        &json!({
            "action":"fingerprint", "source":movie, "audio_track":1,
        }),
    );
    assert!(
        error.contains("track 1") && error.contains("no spectral peaks"),
        "{error}"
    );
    let scan = fingerprint_ok(
        &data,
        &json!({
            "action":"scan", "source":movie, "audio_track":"all", "index_path":index,
        }),
    );
    assert_eq!(scan["failed"], 1);
    assert_eq!(scan["indexed"], 1);
    assert_eq!(scan["results"][0]["audio_track"], 1);
    assert_eq!(scan["results"][1]["hash_count"], preferred["hash_count"]);
    assert_eq!(list_index(&data, &index)["records"][0]["audio_track"], 2);
}

#[test]
fn scan_indexes_files_and_folders() {
    let fixtures = Fixtures::build("scan");
    let data = &fixtures.data;

    // A non-recursive scan indexes the top level only.
    let scanned = scan(data, &fixtures.index, &[&fixtures.root], false);
    assert_eq!(scanned["action"], json!("scan"));
    assert_eq!(scanned["scanned"], json!(8));
    assert_eq!(scanned["indexed"], json!(8));
    assert_eq!(scanned["failed"], json!(0));
    assert_eq!(scanned["records"], json!(8));
    let results = scanned["results"].as_array().expect("the results");
    assert_eq!(results.len(), 8);
    for result in results {
        assert_eq!(result["indexed"], json!(true), "every file indexes: {result}");
        assert!(result["hash_count"].as_u64().expect("hashes") > 0);
    }
    assert!(fixtures.index.exists(), "the index file is written");

    // The index action lists the records.
    let listed = list_index(data, &fixtures.index);
    assert_eq!(listed["action"], json!("index"));
    assert_eq!(listed["records"].as_array().expect("the records").len(), 8);
    assert_eq!(listed["skipped_records"], json!(0));
    assert_eq!(listed["removed"], json!(0));

    // A recursive scan adds the nested folder's copy.
    let scanned = scan(data, &fixtures.index, &[&fixtures.root], true);
    assert_eq!(scanned["indexed"], json!(9));
    assert_eq!(scanned["records"], json!(9));
    let listed = list_index(data, &fixtures.index);
    assert_eq!(listed["records"].as_array().expect("the records").len(), 9);

    // An unreadable explicit input fails on its own without costing the batch.
    let note = fixtures.root.join("note.txt");
    fs::write(&note, "not audio at all").expect("the note is written");
    let scanned = scan(data, &fixtures.index, &[&note, &fixtures.original], false);
    assert_eq!(scanned["indexed"], json!(1));
    assert_eq!(scanned["failed"], json!(1));
    let failure = &scanned["results"][0];
    assert_eq!(failure["indexed"], json!(false), "the note fails: {failure}");
    assert!(
        failure["error"].as_str().is_some_and(|text| !text.trim().is_empty()),
        "the failure explains itself: {failure}"
    );

    // A corrupt index line is skipped and counted, never fatal.
    let mut document = fs::read_to_string(&fixtures.index).expect("the index reads");
    document.push_str("{not json at all}\n");
    fs::write(&fixtures.index, document).expect("the index is rewritten");
    let listed = list_index(data, &fixtures.index);
    assert_eq!(listed["skipped_records"], json!(1));
    assert_eq!(listed["records"].as_array().expect("the records").len(), 9);
}

// ---------------------------------------------------------------------------
// The match.
// ---------------------------------------------------------------------------

#[test]
fn match_finds_copies_across_gain_trim_reencodes_and_rates() {
    let fixtures = Fixtures::build("match");
    let data = &fixtures.data;
    let scanned = scan(data, &fixtures.index, &[&fixtures.root], true);
    assert_eq!(scanned["indexed"], json!(9));

    let matched = fingerprint_ok(
        data,
        &json!({
            "action": "match",
            "source": fixtures.original.display().to_string(),
            "index_path": fixtures.index.display().to_string(),
        }),
    );
    assert_eq!(matched["action"], json!("match"));
    assert_eq!(matched["source"], json!(fixtures.original.display().to_string()));
    // The nine indexed records minus the query itself.
    assert_eq!(matched["candidates"], json!(8));
    assert_eq!(matched["threshold_percent"], json!(40.0));
    assert_eq!(matched["min_match_seconds"], json!(3.0));

    // The gain-changed copy matches at offset zero with the full overlap.
    let gained = find_match(&matched, "performance-gain.wav");
    assert_eq!(gained["matched"], json!(true), "the gain copy matches: {gained}");
    assert!(
        between(offset_of(gained), -0.1, 0.1),
        "the gain copy sits at offset zero: {gained}"
    );
    assert!(
        overlap_of(gained) >= 11.0,
        "the gain copy keeps the whole overlap: {gained}"
    );
    assert!(confidence_of(gained) >= 40.0);

    // The trimmed copy matches at its trim offset.
    let trimmed = find_match(&matched, "performance-trimmed.wav");
    assert_eq!(trimmed["matched"], json!(true), "the trimmed copy matches: {trimmed}");
    assert!(
        between(offset_of(trimmed), 1.85, 2.15),
        "the trimmed copy reports its trim offset: {trimmed}"
    );
    assert!(
        between(overlap_of(trimmed), 5.5, 6.5),
        "the trimmed copy reports the overlap that survives: {trimmed}"
    );

    // Every lossy and lossless re-encode matches.
    for suffix in ["performance.mp3", "performance.ogg", "performance.flac"] {
        let copy = find_match(&matched, suffix);
        assert_eq!(copy["matched"], json!(true), "the {suffix} copy matches: {copy}");
        assert!(
            between(offset_of(copy), -0.3, 0.3),
            "the {suffix} copy sits at offset zero: {copy}"
        );
        assert!(confidence_of(copy) >= 40.0, "the {suffix} copy agrees: {copy}");
    }

    // The copy at another sample rate matches.
    let resampled = find_match(&matched, "performance-48k.wav");
    assert_eq!(resampled["matched"], json!(true), "the 48k copy matches: {resampled}");
    assert!(
        between(offset_of(resampled), -0.1, 0.1),
        "the 48k copy sits at offset zero: {resampled}"
    );

    // The nested folder's copy matches too.
    let nested = find_match(&matched, "performance-copy.wav");
    assert_eq!(nested["matched"], json!(true), "the nested copy matches: {nested}");

    // The unrelated noise control does not.
    let noise = find_match(&matched, "unrelated-noise.wav");
    assert_eq!(noise["matched"], json!(false), "the noise stays out: {noise}");
    assert!(
        confidence_of(noise) < 40.0,
        "the noise agrees below the threshold: {noise}"
    );

    assert!(
        matched["matched"].as_u64().expect("the match count") >= 7,
        "seven copies of the performance are found: {matched}"
    );
}

#[test]
fn match_gates_by_threshold_and_duration() {
    let fixtures = Fixtures::build("gates");
    let data = &fixtures.data;
    scan(data, &fixtures.index, &[&fixtures.root], false);

    let request = |extra: Value| {
        let mut request = json!({
            "action": "match",
            "source": fixtures.original.display().to_string(),
            "index_path": fixtures.index.display().to_string(),
        });
        for (key, value) in extra.as_object().expect("an object") {
            request[key] = value.clone();
        }
        request
    };

    // With the default gates the trimmed copy matches.
    let normal = fingerprint_ok(data, &request(json!({})));
    let trimmed = find_match(&normal, "performance-trimmed.wav");
    assert_eq!(trimmed["matched"], json!(true), "the trimmed copy matches: {trimmed}");

    // The duration gate alone refuses it, even though the agreement still
    // clears the threshold.
    let gated = fingerprint_ok(data, &request(json!({"min_match_seconds": 999.0})));
    let trimmed_gated = find_match(&gated, "performance-trimmed.wav");
    assert_eq!(
        trimmed_gated["matched"],
        json!(false),
        "the duration gate refuses the short overlap: {trimmed_gated}"
    );
    assert!(
        confidence_of(trimmed_gated) >= 40.0,
        "the agreement still clears the threshold: {trimmed_gated}"
    );
    let gained_gated = find_match(&gated, "performance-gain.wav");
    assert_eq!(
        gained_gated["matched"],
        json!(false),
        "the duration gate refuses every short overlap: {gained_gated}"
    );

    // The threshold gate keeps the unrelated control out.
    let noise = find_match(&gated, "unrelated-noise.wav");
    assert_eq!(noise["matched"], json!(false), "the noise stays out: {noise}");
    assert!(confidence_of(noise) < 40.0);
}

#[test]
fn match_runs_against_explicit_sources_without_an_index() {
    let fixtures = Fixtures::build("explicit");
    let data = &fixtures.data;

    // The explicit sources replace the index, and the query excludes itself
    // even when it is named among them.
    let unused = fixtures.root.join("unused-index.jsonl");
    let matched = fingerprint_ok(
        data,
        &json!({
            "action": "match",
            "source": fixtures.original.display().to_string(),
            "sources": [
                fixtures.original.display().to_string(),
                fixtures.gained.display().to_string(),
                fixtures.trimmed.display().to_string(),
            ],
            "index_path": unused.display().to_string(),
        }),
    );
    assert_eq!(matched["action"], json!("match"));
    assert_eq!(matched["candidates"], json!(2), "the query excludes itself: {matched}");
    assert!(
        !unused.exists(),
        "the explicit match writes no index file"
    );
    let gained = find_match(&matched, "performance-gain.wav");
    assert_eq!(gained["matched"], json!(true), "the gain copy matches: {gained}");
    let trimmed = find_match(&matched, "performance-trimmed.wav");
    assert_eq!(trimmed["matched"], json!(true), "the trimmed copy matches: {trimmed}");
    assert!(between(offset_of(trimmed), 1.85, 2.15));

    // A folder source works too, and the noise control stays out of the match.
    let matched = fingerprint_ok(
        data,
        &json!({
            "action": "match",
            "source": fixtures.gained.display().to_string(),
            "sources": [fixtures.root.display().to_string()],
            "recursive": false,
        }),
    );
    assert_eq!(matched["candidates"], json!(7), "the folder's eight files minus the query: {matched}");
    let noise = find_match(&matched, "unrelated-noise.wav");
    assert_eq!(noise["matched"], json!(false), "the noise stays out: {noise}");
    let original = find_match(&matched, "performance.wav");
    assert_eq!(original["matched"], json!(true), "the original matches its gain copy: {original}");
}

// ---------------------------------------------------------------------------
// The index housekeeping.
// ---------------------------------------------------------------------------

#[test]
fn index_prunes_missing_records() {
    let fixtures = Fixtures::build("prune");
    let data = &fixtures.data;
    scan(data, &fixtures.index, &[&fixtures.root], false);

    // Pruning without the switch keeps everything.
    let kept = list_index(data, &fixtures.index);
    assert_eq!(kept["removed"], json!(0));
    assert_eq!(kept["records"].as_array().expect("the records").len(), 8);

    // Deleting a file and pruning drops its record.
    fs::remove_file(&fixtures.gained).expect("the gain copy is removed");
    let pruned = fingerprint_ok(
        data,
        &json!({"action": "index", "index_path": fixtures.index.display().to_string(), "prune": true}),
    );
    assert_eq!(pruned["removed"], json!(1), "the missing record is dropped: {pruned}");
    assert_eq!(pruned["records"].as_array().expect("the records").len(), 7);
    assert!(
        pruned["records"]
            .as_array()
            .expect("the records")
            .iter()
            .all(|record| !record["path"]
                .as_str()
                .is_some_and(|path| path.ends_with("performance-gain.wav"))),
        "the pruned record is gone: {pruned}"
    );

    // A second prune finds nothing left to drop.
    let again = fingerprint_ok(
        data,
        &json!({"action": "index", "index_path": fixtures.index.display().to_string(), "prune": true}),
    );
    assert_eq!(again["removed"], json!(0));

    // The pruned record is gone from matching too.
    let matched = fingerprint_ok(
        data,
        &json!({
            "action": "match",
            "source": fixtures.original.display().to_string(),
            "index_path": fixtures.index.display().to_string(),
        }),
    );
    assert_eq!(matched["candidates"], json!(6), "the pruned record leaves the match: {matched}");
    let gain = matched["matches"]
        .as_array()
        .expect("the matches")
        .iter()
        .find(|entry| {
            entry["record"]
                .as_str()
                .is_some_and(|record| record.ends_with("performance-gain.wav"))
        });
    assert!(gain.is_none(), "the pruned record is not a candidate: {matched}");
}

// ---------------------------------------------------------------------------
// The settings surfaces.
// ---------------------------------------------------------------------------

#[test]
fn settings_round_trip_and_refusals() {
    let fixtures = Fixtures::build("settings");
    let data = &fixtures.data;

    // A whole saved document replaces the built-in defaults.
    let saved = settings_set(
        data,
        r#"audio_fingerprint={"min_match_seconds":5.0,"workers":2}"#,
    );
    assert_eq!(saved["key"], json!("audio_fingerprint"));
    let status = fingerprint_ok(data, &json!({"action": "status"}));
    assert_eq!(status["min_match_seconds"], json!(5.0));
    assert_eq!(status["workers"], json!(2));

    // A dotted key beats the saved document for the same field and keeps the
    // document's other fields.
    settings_set(data, "audio_fingerprint.threshold_percent=72.5");
    let row = settings_get(data, "audio_fingerprint.threshold_percent");
    assert_eq!(row["key"], json!("audio_fingerprint.threshold_percent"));
    assert_eq!(row["value"], json!(72.5));
    let status = fingerprint_ok(data, &json!({"action": "status"}));
    assert_eq!(status["threshold_percent"], json!(72.5));
    assert_eq!(status["min_match_seconds"], json!(5.0));
    assert_eq!(status["workers"], json!(2));

    // An explicit request field beats both.
    let explicit = fingerprint_ok(data, &json!({"action": "status", "threshold_percent": 80.0}));
    assert_eq!(explicit["threshold_percent"], json!(80.0));

    // The settings surface refuses what the operation would refuse, and the
    // refusals leave the settings file untouched.
    let studio = data.join("studio.json");
    let before = fs::read_to_string(&studio).expect("the settings file exists");
    for rejected in [
        "audio_fingerprint.threshold_percent=140",
        "audio_fingerprint.fft_size=3000",
        "audio_fingerprint.bogus=1",
        r#"audio_fingerprint={"hop_samples":0}"#,
    ] {
        let error = cli_fails(data, &["--settings-set", rejected]);
        assert!(
            !error.trim().is_empty(),
            "--settings-set must explain {rejected}: {error}"
        );
        let after = fs::read_to_string(&studio).expect("the settings file is readable");
        assert_eq!(after, before, "the refused {rejected} does not poison the file");
    }
    let power_of_two = cli_fails(data, &["--settings-set", "audio_fingerprint.fft_size=3000"]);
    assert!(
        power_of_two.contains("power of two"),
        "the non-power-of-two refusal names the rule: {power_of_two}"
    );
    let unknown = cli_fails(data, &["--settings-set", "audio_fingerprint.bogus=1"]);
    assert!(
        unknown.contains("bogus"),
        "the unknown field refusal names it: {unknown}"
    );

    // The saved values still stand after the refusals.
    let status = fingerprint_ok(data, &json!({"action": "status"}));
    assert_eq!(status["threshold_percent"], json!(72.5));
    assert_eq!(status["min_match_seconds"], json!(5.0));
}

// ---------------------------------------------------------------------------
// The request-layer refusals.
// ---------------------------------------------------------------------------

#[test]
fn cli_refuses_malformed_requests() {
    let fixtures = Fixtures::build("refusals");
    let data = &fixtures.data;

    // An unknown action is refused by name.
    let bad_action = fingerprint_fails(data, &json!({"action": "wobble"}));
    assert!(bad_action.contains("wobble"), "the action refusal names it: {bad_action}");

    // An unknown field is refused by name.
    let bad_field = fingerprint_fails(data, &json!({"action": "status", "bogus": 1}));
    assert!(bad_field.contains("bogus"), "the field refusal names it: {bad_field}");

    // A match needs one source.
    let no_source = fingerprint_fails(data, &json!({"action": "match"}));
    assert!(no_source.contains("source"), "the missing source is named: {no_source}");

    // A fingerprint of a missing file is refused.
    let missing = fixtures.root.join("absent.wav");
    let fault = fingerprint_fails(
        data,
        &json!({"action": "fingerprint", "source": missing.display().to_string()}),
    );
    assert!(fault.contains("absent.wav"), "the refusal names the file: {fault}");

    // Out-of-range values are refused with the rule named.
    let threshold = fingerprint_fails(data, &json!({"action": "status", "threshold_percent": 140.0}));
    assert!(
        threshold.contains("between 0 and 100"),
        "the threshold refusal names the range: {threshold}"
    );
    let negative = fingerprint_fails(data, &json!({"action": "status", "min_match_seconds": -1.0}));
    assert!(
        negative.contains("minimum match duration"),
        "the duration refusal names the field: {negative}"
    );
    let fft = fingerprint_fails(data, &json!({"action": "status", "fft_size": 3000}));
    assert!(fft.contains("power of two"), "the window refusal names the rule: {fft}");
    let workers = fingerprint_fails(data, &json!({"action": "status", "workers": -2}));
    assert!(
        workers.contains("worker"),
        "the worker refusal names the field: {workers}"
    );
}

// ---------------------------------------------------------------------------
// The served MCP surface.
// ---------------------------------------------------------------------------

#[test]
fn served_mcp_carries_the_operation() {
    let fixtures = Fixtures::build("serve");
    let data = &fixtures.data;
    let server = Server::start(data);

    // The operation is in the served catalog with a strict closed schema.
    let tools = server.tools_list()["tools"]
        .as_array()
        .expect("the tool catalog")
        .clone();
    let tool = tools
        .iter()
        .find(|tool| tool["name"] == json!("audio_fingerprint"))
        .unwrap_or_else(|| panic!("the audio fingerprint is served: {}", tools.len()));
    let schema = &tool["inputSchema"];
    assert_eq!(schema["additionalProperties"], json!(false));
    assert_eq!(schema["oneOf"][1]["required"], json!(["input"]));
    assert_eq!(schema["oneOf"][1]["maxProperties"], 1);
    let direct = &schema["oneOf"][1]["properties"]["input"]["anyOf"][0];
    assert_eq!(direct["additionalProperties"], false);
    for key in direct["properties"]
        .as_object()
        .unwrap()
        .keys()
        .filter(|k| *k != "input")
    {
        assert_eq!(
            direct["properties"][key], schema["properties"][key],
            "audio_fingerprint.{key}"
        );
    }
    assert_eq!(
        schema["properties"]["action"]["enum"],
        json!(["status", "fingerprint", "scan", "match", "index"])
    );
    assert_eq!(schema["properties"]["input"]["type"], json!(["object", "string"]));
    assert_eq!(schema["properties"]["threshold_percent"]["minimum"], json!(0));
    assert_eq!(schema["properties"]["threshold_percent"]["maximum"], json!(100));
    assert_eq!(schema["properties"]["min_match_seconds"]["minimum"], json!(0));
    assert_eq!(schema["properties"]["analysis_sample_rate"]["minimum"], json!(1));
    assert_eq!(schema["properties"]["fft_size"]["minimum"], json!(256));
    assert_eq!(schema["properties"]["hop_samples"]["minimum"], json!(1));
    assert_eq!(schema["properties"]["max_peaks_per_frame"]["minimum"], json!(0));
    assert_eq!(schema["properties"]["max_times_per_hash"]["minimum"], json!(0));
    assert_eq!(schema["properties"]["workers"]["minimum"], json!(0));
    assert_eq!(schema["properties"]["recursive"]["type"], json!("boolean"));
    assert_eq!(schema["properties"]["prune"]["type"], json!("boolean"));
    assert_eq!(schema["properties"]["reindex"]["type"], json!("boolean"));
    assert_eq!(schema["properties"]["sources"]["type"], json!("array"));
    assert_eq!(schema["properties"]["sources"]["minItems"], 1);

    // A tools/call scans the real fixtures and matches them.
    let scanned = server.call(
        "audio_fingerprint",
        json!({
            "action": "scan",
            "sources": [fixtures.root.display().to_string()],
            "index_path": fixtures.index.display().to_string(),
        }),
    );
    assert_eq!(scanned["isError"], json!(false), "{scanned}");
    assert!(scanned["structuredContent"]["indexed"].as_u64().expect("indexed") >= 8);

    let matched = server.call(
        "audio_fingerprint",
        json!({
            "action": "match",
            "source": fixtures.original.display().to_string(),
            "index_path": fixtures.index.display().to_string(),
        }),
    );
    assert_eq!(matched["isError"], json!(false), "{matched}");
    let payload = matched["structuredContent"].clone();
    assert_eq!(payload["action"], json!("match"));
    assert!(payload["matched"].as_u64().expect("the match count") >= 6);
    let gained = find_match(&payload, "performance-gain.wav");
    assert_eq!(gained["matched"], json!(true), "the gain copy matches: {gained}");
    let trimmed = find_match(&payload, "performance-trimmed.wav");
    assert_eq!(trimmed["matched"], json!(true), "the trimmed copy matches: {trimmed}");
    assert!(between(offset_of(trimmed), 1.85, 2.15));

    // The wrapped input form works too.
    let wrapped = server.call("audio_fingerprint", json!({"input": {"action": "status"}}));
    assert_eq!(wrapped["isError"], json!(false), "{wrapped}");
    assert_eq!(wrapped["structuredContent"]["action"], json!("status"));

    // The direct RPC method works alongside tools/call.
    let direct = server.rpc("audio_fingerprint", json!({"action": "status"}));
    assert_eq!(direct["action"], json!("status"));

    // A failure is reported through content with no structured payload.
    let failed = server.call(
        "audio_fingerprint",
        json!({
            "action": "fingerprint",
            "source": fixtures.root.join("absent.wav").display().to_string(),
        }),
    );
    assert_eq!(failed["isError"], json!(true));
    assert!(failed.get("structuredContent").is_none());
    assert!(
        !failed["content"][0]["text"]
            .as_str()
            .expect("the error text")
            .trim()
            .is_empty(),
        "the error names what failed"
    );

    // The strict contract holds over MCP: an unknown field is refused by name.
    let bad = server.call("audio_fingerprint", json!({"action": "status", "bogus": 1}));
    assert_eq!(bad["isError"], json!(true), "{bad}");
    let message = bad["content"][0]["text"].as_str().unwrap_or("").to_string();
    assert!(
        message.contains("bogus"),
        "the unknown field is refused by name: {message}"
    );

    // An unreadable index path (directory) fails truthfully over MCP without
    // poisoning subsequent status calls.
    let bad_index = server.call(
        "audio_fingerprint",
        json!({"action": "status", "index_path": fixtures.root.display().to_string()}),
    );
    assert_eq!(bad_index["isError"], json!(true), "{bad_index}");
    assert!(bad_index.get("structuredContent").is_none());
    let recovered_status = server.call("audio_fingerprint", json!({"action": "status"}));
    assert_eq!(recovered_status["isError"], json!(false), "{recovered_status}");

    // A malformed explicit match candidate fails over MCP when no valid
    // candidate remains, and is reported in `failed`/`errors` when mixed with
    // a valid candidate.
    let malformed = fixtures.root.join("malformed-candidate.wav");
    fs::write(&malformed, b"RIFF....not-valid-wave-payload").expect("write malformed wav");
    let bad_match = server.call(
        "audio_fingerprint",
        json!({
            "action": "match",
            "source": fixtures.original.display().to_string(),
            "sources": [malformed.display().to_string()],
        }),
    );
    assert_eq!(bad_match["isError"], json!(true), "{bad_match}");
    let bad_match_msg = bad_match["content"][0]["text"].as_str().unwrap_or("");
    assert!(
        bad_match_msg.contains("malformed-candidate.wav"),
        "malformed candidate error names file: {bad_match_msg}"
    );

    let mixed_match = server.call(
        "audio_fingerprint",
        json!({
            "action": "match",
            "source": fixtures.original.display().to_string(),
            "sources": [
                fixtures.gained.display().to_string(),
                malformed.display().to_string(),
            ],
        }),
    );
    assert_eq!(mixed_match["isError"], json!(false), "{mixed_match}");
    let mixed_payload = &mixed_match["structuredContent"];
    assert_eq!(mixed_payload["candidates"], json!(1));
    assert_eq!(mixed_payload["matched"], json!(1));
    assert_eq!(mixed_payload["failed"], json!(1));
    assert_eq!(
        mixed_payload["errors"].as_array().map(|a| a.len()),
        Some(1),
        "mixed match reports candidate error: {mixed_payload}"
    );
}

#[test]
fn status_and_match_report_unreadable_index_and_malformed_candidates() {
    let fixtures = Fixtures::build("error-reporting");
    let data = &fixtures.data;

    // A directory supplied as index_path is an I/O error, never a fake empty index.
    let dir_err = fingerprint_fails(
        data,
        &json!({
            "action": "status",
            "index_path": fixtures.root.display().to_string(),
        }),
    );
    assert!(
        !dir_err.trim().is_empty(),
        "directory index_path reports an error: {dir_err}"
    );

    // Scoped failure isolation: a following status against the default path still succeeds.
    let healthy_status = fingerprint_ok(data, &json!({"action": "status"}));
    assert_eq!(healthy_status["action"], json!("status"));
    assert_eq!(healthy_status["records"], json!(0));

    // A malformed candidate alone causes match to fail truthfully instead of
    // returning a silent zero-candidate success.
    let malformed = fixtures.root.join("malformed-candidate.wav");
    fs::write(&malformed, b"RIFF....corrupt-audio-bytes").expect("write malformed candidate");
    let malformed_err = fingerprint_fails(
        data,
        &json!({
            "action": "match",
            "source": fixtures.original.display().to_string(),
            "sources": [malformed.display().to_string()],
        }),
    );
    assert!(
        malformed_err.contains("malformed-candidate.wav"),
        "malformed candidate failure names the file: {malformed_err}"
    );

    // Mixed valid + malformed explicit candidates keep the valid match and
    // report the malformed candidate in `failed` and `errors`.
    let mixed = fingerprint_ok(
        data,
        &json!({
            "action": "match",
            "source": fixtures.original.display().to_string(),
            "sources": [
                fixtures.gained.display().to_string(),
                malformed.display().to_string(),
            ],
        }),
    );
    assert_eq!(mixed["candidates"], json!(1));
    assert_eq!(mixed["matched"], json!(1));
    assert_eq!(mixed["failed"], json!(1));
    let errors = mixed["errors"].as_array().expect("errors array");
    assert_eq!(errors.len(), 1);
    assert!(
        errors[0]["source"]
            .as_str()
            .is_some_and(|s| s.ends_with("malformed-candidate.wav")),
        "error names malformed candidate: {mixed}"
    );
    assert!(
        errors[0]["error"]
            .as_str()
            .is_some_and(|s| !s.trim().is_empty()),
        "error carries decode message: {mixed}"
    );

    // Matching against an index with a corrupt line reports `skipped_records`.
    let _ = scan(data, &fixtures.index, &[&fixtures.gained], false);
    let mut index_text = fs::read_to_string(&fixtures.index).expect("read index");
    index_text.push_str("{not valid json}\n");
    fs::write(&fixtures.index, index_text).expect("append corrupt line");
    let indexed_match = fingerprint_ok(
        data,
        &json!({
            "action": "match",
            "source": fixtures.original.display().to_string(),
            "index_path": fixtures.index.display().to_string(),
        }),
    );
    assert_eq!(indexed_match["candidates"], json!(1));
    assert_eq!(indexed_match["matched"], json!(1));
    assert_eq!(indexed_match["failed"], json!(0));
    assert_eq!(indexed_match["skipped_records"], json!(1));
}

#[test]
fn folder_enumeration_errors_surface_through_cli_and_served_rpc() {
    let fixtures = Fixtures::build("folder-enum-errors");
    let data = &fixtures.data;

    // Build a candidate folder containing a valid WAV alongside a failing entry
    // so partial discovery would be observable if errors were silently dropped.
    let broken_folder = fixtures.root.join("broken-folder");
    fs::create_dir_all(&broken_folder).expect("create broken folder");
    let valid_copy = broken_folder.join("valid-copy.wav");
    fs::copy(&fixtures.gained, &valid_copy).expect("copy valid wav");

    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;

        struct RestoreMode(PathBuf);
        impl Drop for RestoreMode {
            fn drop(&mut self) {
                let _ = fs::set_permissions(&self.0, fs::Permissions::from_mode(0o755));
            }
        }

        // 1. Unreadable nested subfolder alongside a valid top-level WAV must
        // fail both scan and match through CLI and served MCP/RPC instead of
        // silently returning a partial candidate set.
        let locked_sub = broken_folder.join("locked-subfolder");
        fs::create_dir_all(&locked_sub).expect("create locked subfolder");
        fs::copy(&fixtures.gained, locked_sub.join("hidden.wav")).expect("copy nested wav");
        fs::set_permissions(&locked_sub, fs::Permissions::from_mode(0o000))
            .expect("lock subfolder permissions");
        let _restore = RestoreMode(locked_sub.clone());

        let locked_index = fixtures.root.join("locked-scan.jsonl");
        let cli_scan_err = fingerprint_fails(
            data,
            &json!({
                "action": "scan",
                "sources": [broken_folder.display().to_string()],
                "index_path": locked_index.display().to_string(),
                "recursive": true,
            }),
        );
        assert!(
            cli_scan_err.contains("locked-subfolder"),
            "CLI scan error names unreadable subfolder: {cli_scan_err}"
        );
        assert!(
            !locked_index.exists(),
            "failed CLI folder scan must not write a partial index"
        );

        let cli_match_err = fingerprint_fails(
            data,
            &json!({
                "action": "match",
                "source": fixtures.original.display().to_string(),
                "sources": [broken_folder.display().to_string()],
                "recursive": true,
            }),
        );
        assert!(
            cli_match_err.contains("locked-subfolder"),
            "CLI match error names unreadable subfolder: {cli_match_err}"
        );

        // Serve MCP/RPC and verify both tools/call and direct RPC report the
        // folder enumeration error and remain healthy afterward.
        let server = Server::start(data);

        let mcp_scan = server.call(
            "audio_fingerprint",
            json!({
                "action": "scan",
                "sources": [broken_folder.display().to_string()],
                "index_path": locked_index.display().to_string(),
                "recursive": true,
            }),
        );
        assert_eq!(mcp_scan["isError"], json!(true), "{mcp_scan}");
        assert!(mcp_scan.get("structuredContent").is_none());
        let mcp_scan_msg = mcp_scan["content"][0]["text"].as_str().unwrap_or("");
        assert!(
            mcp_scan_msg.contains("locked-subfolder"),
            "MCP scan error names unreadable subfolder: {mcp_scan_msg}"
        );

        let mcp_match = server.call(
            "audio_fingerprint",
            json!({
                "action": "match",
                "source": fixtures.original.display().to_string(),
                "sources": [broken_folder.display().to_string()],
                "recursive": true,
            }),
        );
        assert_eq!(mcp_match["isError"], json!(true), "{mcp_match}");
        assert!(mcp_match.get("structuredContent").is_none());
        let mcp_match_msg = mcp_match["content"][0]["text"].as_str().unwrap_or("");
        assert!(
            mcp_match_msg.contains("locked-subfolder"),
            "MCP match error names unreadable subfolder: {mcp_match_msg}"
        );

        let (rpc_status, rpc_match) = server.post(&json!({
            "jsonrpc": "2.0",
            "id": 9,
            "method": "audio_fingerprint",
            "params": {
                "action": "match",
                "source": fixtures.original.display().to_string(),
                "sources": [broken_folder.display().to_string()],
                "recursive": true,
            },
        }));
        assert_eq!(rpc_status, 200);
        let rpc_err_msg = rpc_match["error"]["message"].as_str().unwrap_or("");
        assert!(
            rpc_err_msg.contains("locked-subfolder"),
            "direct RPC match error names unreadable subfolder: {rpc_match}"
        );

        // 2. Broken symlink entry inside a readable folder must also fail both
        // scan and match instead of being silently dropped during expansion.
        let symlink_folder = fixtures.root.join("symlink-folder");
        fs::create_dir_all(&symlink_folder).expect("create symlink folder");
        fs::copy(&fixtures.gained, symlink_folder.join("good.wav")).expect("copy good wav");
        std::os::unix::fs::symlink(
            fixtures.root.join("nonexistent-audio.wav"),
            symlink_folder.join("broken-link.wav"),
        )
        .expect("create broken symlink");

        let link_scan_err = fingerprint_fails(
            data,
            &json!({
                "action": "scan",
                "sources": [symlink_folder.display().to_string()],
                "index_path": fixtures.root.join("link-scan.jsonl").display().to_string(),
            }),
        );
        assert!(
            link_scan_err.contains("broken-link.wav"),
            "CLI scan surfaces broken symlink entry: {link_scan_err}"
        );
        let link_match_err = server.call(
            "audio_fingerprint",
            json!({
                "action": "match",
                "source": fixtures.original.display().to_string(),
                "sources": [symlink_folder.display().to_string()],
            }),
        );
        assert_eq!(link_match_err["isError"], json!(true), "{link_match_err}");
        assert!(
            link_match_err["content"][0]["text"]
                .as_str()
                .is_some_and(|text| text.contains("broken-link.wav")),
            "MCP match surfaces broken symlink entry: {link_match_err}"
        );

        // Scoped failure isolation: healthy scan + match on the valid album
        // folder still succeed on both CLI and the same running MCP server.
        let healthy_mcp = server.call(
            "audio_fingerprint",
            json!({
                "action": "match",
                "source": fixtures.original.display().to_string(),
                "sources": [fixtures.nested.display().to_string()],
            }),
        );
        assert_eq!(healthy_mcp["isError"], json!(false), "{healthy_mcp}");
        assert_eq!(healthy_mcp["structuredContent"]["matched"], json!(1));

        let healthy_cli = fingerprint_ok(
            data,
            &json!({
                "action": "match",
                "source": fixtures.original.display().to_string(),
                "sources": [fixtures.gained.display().to_string()],
            }),
        );
        assert_eq!(healthy_cli["matched"], json!(1));
    }

    #[cfg(windows)]
    {
        // On Windows, exercise a real dangling NTFS junction reparse point
        // inside a readable folder alongside valid-copy.wav using the native
        // Win32 DeviceIoControl(FSCTL_SET_REPARSE_POINT) API (no external
        // process, no cmd.exe quoting/switch issues, no admin elevation or
        // Developer Mode) so folder-enumeration failure assertions always
        // execute on Windows across CLI, MCP, and direct RPC.
        fn create_windows_junction(junction: &Path, target: &Path) -> Result<(), String> {
            use std::ffi::c_void;
            use std::os::windows::ffi::OsStrExt;

            const GENERIC_WRITE: u32 = 0x4000_0000;
            const FILE_SHARE_READ: u32 = 0x0000_0001;
            const FILE_SHARE_WRITE: u32 = 0x0000_0002;
            const FILE_SHARE_DELETE: u32 = 0x0000_0004;
            const OPEN_EXISTING: u32 = 3;
            const FILE_FLAG_OPEN_REPARSE_POINT: u32 = 0x0020_0000;
            const FILE_FLAG_BACKUP_SEMANTICS: u32 = 0x0200_0000;
            const FSCTL_SET_REPARSE_POINT: u32 = 0x0009_00A4;
            const IO_REPARSE_TAG_MOUNT_POINT: u32 = 0xA000_0003;
            const INVALID_HANDLE_VALUE: *mut c_void = -1isize as *mut c_void;

            #[link(name = "kernel32")]
            extern "system" {
                fn CreateFileW(
                    lp_file_name: *const u16,
                    dw_desired_access: u32,
                    dw_share_mode: u32,
                    lp_security_attributes: *mut c_void,
                    dw_creation_disposition: u32,
                    dw_flags_and_attributes: u32,
                    h_template_file: *mut c_void,
                ) -> *mut c_void;
                fn DeviceIoControl(
                    h_device: *mut c_void,
                    dw_io_control_code: u32,
                    lp_in_buffer: *const c_void,
                    n_in_buffer_size: u32,
                    lp_out_buffer: *mut c_void,
                    n_out_buffer_size: u32,
                    lp_bytes_returned: *mut u32,
                    lp_overlapped: *mut c_void,
                ) -> i32;
                fn CloseHandle(h_object: *mut c_void) -> i32;
            }

            let resolved = fs::canonicalize(target)
                .map_err(|e| format!("canonicalize junction target {}: {e}", target.display()))?;
            let normalized = resolved.to_string_lossy().replace('/', "\\");
            let (substitute_name, print_name) = if let Some(rest) = normalized.strip_prefix(r"\\?\UNC\") {
                (format!(r"\??\UNC\{rest}"), format!(r"\\{rest}"))
            } else if let Some(rest) = normalized.strip_prefix(r"\\?\") {
                (format!(r"\??\{rest}"), rest.to_owned())
            } else if let Some(rest) = normalized.strip_prefix(r"\\") {
                (format!(r"\??\UNC\{rest}"), normalized)
            } else {
                (format!(r"\??\{normalized}"), normalized)
            };

            let sub_u16: Vec<u16> = substitute_name.encode_utf16().collect();
            let print_u16: Vec<u16> = print_name.encode_utf16().collect();
            let sub_bytes = (sub_u16.len() * 2) as u16;
            let print_bytes = (print_u16.len() * 2) as u16;
            let print_offset = sub_bytes + 2;
            let reparse_data_length = 8u16 + sub_bytes + 2 + print_bytes + 2;
            let mut buf = Vec::with_capacity(8 + reparse_data_length as usize);
            buf.extend_from_slice(&IO_REPARSE_TAG_MOUNT_POINT.to_le_bytes());
            buf.extend_from_slice(&reparse_data_length.to_le_bytes());
            buf.extend_from_slice(&0u16.to_le_bytes());
            buf.extend_from_slice(&0u16.to_le_bytes());
            buf.extend_from_slice(&sub_bytes.to_le_bytes());
            buf.extend_from_slice(&print_offset.to_le_bytes());
            buf.extend_from_slice(&print_bytes.to_le_bytes());
            for unit in &sub_u16 {
                buf.extend_from_slice(&unit.to_le_bytes());
            }
            buf.extend_from_slice(&0u16.to_le_bytes());
            for unit in &print_u16 {
                buf.extend_from_slice(&unit.to_le_bytes());
            }
            buf.extend_from_slice(&0u16.to_le_bytes());

            fs::create_dir(junction)
                .map_err(|e| format!("create junction dir {}: {e}", junction.display()))?;
            let wide_junction: Vec<u16> = junction
                .as_os_str()
                .encode_wide()
                .map(|u| if u == b'/' as u16 { b'\\' as u16 } else { u })
                .chain(std::iter::once(0))
                .collect();
            let handle = unsafe {
                CreateFileW(
                    wide_junction.as_ptr(),
                    GENERIC_WRITE,
                    FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                    std::ptr::null_mut(),
                    OPEN_EXISTING,
                    FILE_FLAG_BACKUP_SEMANTICS | FILE_FLAG_OPEN_REPARSE_POINT,
                    std::ptr::null_mut(),
                )
            };
            if handle == INVALID_HANDLE_VALUE {
                let err = std::io::Error::last_os_error();
                let _ = fs::remove_dir(junction);
                return Err(format!("open junction dir {}: {err}", junction.display()));
            }
            let mut bytes_returned = 0u32;
            let ok = unsafe {
                DeviceIoControl(
                    handle,
                    FSCTL_SET_REPARSE_POINT,
                    buf.as_ptr() as *const c_void,
                    buf.len() as u32,
                    std::ptr::null_mut(),
                    0,
                    &mut bytes_returned,
                    std::ptr::null_mut(),
                )
            };
            unsafe {
                CloseHandle(handle);
            }
            if ok == 0 {
                let err = std::io::Error::last_os_error();
                let _ = fs::remove_dir(junction);
                return Err(format!(
                    "FSCTL_SET_REPARSE_POINT {} -> {}: {err}",
                    junction.display(),
                    resolved.display()
                ));
            }
            Ok(())
        }

        struct CleanupJunction(PathBuf);
        impl Drop for CleanupJunction {
            fn drop(&mut self) {
                let _ = fs::remove_dir(&self.0);
            }
        }

        let doomed_target = fixtures.root.join("doomed-junction-target");
        fs::create_dir_all(&doomed_target).expect("create junction target");
        let broken_junction = broken_folder.join("broken-junction");
        create_windows_junction(&broken_junction, &doomed_target)
            .expect("create native NTFS directory junction");
        fs::remove_dir(&doomed_target).expect("remove junction target");
        let _cleanup = CleanupJunction(broken_junction);

        let locked_index = fixtures.root.join("win-enum-scan.jsonl");
        let cli_scan_err = fingerprint_fails(
            data,
            &json!({
                "action": "scan",
                "sources": [broken_folder.display().to_string()],
                "index_path": locked_index.display().to_string(),
                "recursive": true,
            }),
        );
        assert!(
            cli_scan_err.contains("broken-junction"),
            "Windows CLI scan error names dangling junction: {cli_scan_err}"
        );
        assert!(
            !locked_index.exists(),
            "failed Windows CLI folder scan must not write a partial index"
        );

        let cli_match_err = fingerprint_fails(
            data,
            &json!({
                "action": "match",
                "source": fixtures.original.display().to_string(),
                "sources": [broken_folder.display().to_string()],
                "recursive": true,
            }),
        );
        assert!(
            cli_match_err.contains("broken-junction"),
            "Windows CLI match error names dangling junction: {cli_match_err}"
        );

        let server = Server::start(data);

        let mcp_scan = server.call(
            "audio_fingerprint",
            json!({
                "action": "scan",
                "sources": [broken_folder.display().to_string()],
                "index_path": locked_index.display().to_string(),
                "recursive": true,
            }),
        );
        assert_eq!(mcp_scan["isError"], json!(true), "{mcp_scan}");
        assert!(mcp_scan.get("structuredContent").is_none());
        let mcp_scan_msg = mcp_scan["content"][0]["text"].as_str().unwrap_or("");
        assert!(
            mcp_scan_msg.contains("broken-junction"),
            "Windows MCP scan error names dangling junction: {mcp_scan_msg}"
        );

        let mcp_match = server.call(
            "audio_fingerprint",
            json!({
                "action": "match",
                "source": fixtures.original.display().to_string(),
                "sources": [broken_folder.display().to_string()],
                "recursive": true,
            }),
        );
        assert_eq!(mcp_match["isError"], json!(true), "{mcp_match}");
        assert!(mcp_match.get("structuredContent").is_none());
        let mcp_match_msg = mcp_match["content"][0]["text"].as_str().unwrap_or("");
        assert!(
            mcp_match_msg.contains("broken-junction"),
            "Windows MCP match error names dangling junction: {mcp_match_msg}"
        );

        let (rpc_status, rpc_match) = server.post(&json!({
            "jsonrpc": "2.0",
            "id": 9,
            "method": "audio_fingerprint",
            "params": {
                "action": "match",
                "source": fixtures.original.display().to_string(),
                "sources": [broken_folder.display().to_string()],
                "recursive": true,
            },
        }));
        assert_eq!(rpc_status, 200);
        let rpc_err_msg = rpc_match["error"]["message"].as_str().unwrap_or("");
        assert!(
            rpc_err_msg.contains("broken-junction"),
            "Windows direct RPC match error names dangling junction: {rpc_match}"
        );

        // Scoped failure isolation: healthy match on valid fixtures still
        // succeeds on the same running MCP server and via CLI.
        let healthy_mcp = server.call(
            "audio_fingerprint",
            json!({
                "action": "match",
                "source": fixtures.original.display().to_string(),
                "sources": [fixtures.nested.display().to_string()],
            }),
        );
        assert_eq!(healthy_mcp["isError"], json!(false), "{healthy_mcp}");
        assert_eq!(healthy_mcp["structuredContent"]["matched"], json!(1));

        let healthy_cli = fingerprint_ok(
            data,
            &json!({
                "action": "match",
                "source": fixtures.original.display().to_string(),
                "sources": [fixtures.gained.display().to_string()],
            }),
        );
        assert_eq!(healthy_cli["matched"], json!(1));
    }
}

#[test]
fn index_incompatibility_and_reindex_across_cli_settings_and_mcp() {
    let fixtures = Fixtures::build("index-compat-e2e");
    let data = &fixtures.data;

    // 1. Scan original performance at hop_samples=1024 and verify match at 1024.
    let scanned = fingerprint_ok(
        data,
        &json!({
            "action": "scan",
            "sources": [fixtures.original.display().to_string()],
            "index_path": fixtures.index.display().to_string(),
            "hop_samples": 1024,
        }),
    );
    assert_eq!(scanned["indexed"], json!(1));
    assert_eq!(scanned["analysis"]["hop_samples"], json!(1024));
    assert_eq!(scanned["analysis"]["fft_size"], json!(4096));
    assert_eq!(scanned["analysis"]["max_peaks_per_frame"], json!(8));

    let matched_1024 = fingerprint_ok(
        data,
        &json!({
            "action": "match",
            "source": fixtures.gained.display().to_string(),
            "index_path": fixtures.index.display().to_string(),
            "hop_samples": 1024,
        }),
    );
    assert_eq!(matched_1024["matched"], json!(1));

    // 2. Changing hop_samples to 4096 without reindexing reports incompatibility
    //    in status and fails match on CLI and served MCP instead of silently
    //    returning zero matches.
    let status_4096 = fingerprint_ok(
        data,
        &json!({
            "action": "status",
            "index_path": fixtures.index.display().to_string(),
            "hop_samples": 4096,
        }),
    );
    assert_eq!(status_4096["compatible"], json!(false));
    assert_eq!(status_4096["incompatible_records"], json!(1));
    assert_eq!(status_4096["index_analysis"]["hop_samples"], json!(1024));

    let cli_incompat = fingerprint_fails(
        data,
        &json!({
            "action": "match",
            "source": fixtures.gained.display().to_string(),
            "index_path": fixtures.index.display().to_string(),
            "hop_samples": 4096,
        }),
    );
    assert!(
        cli_incompat.contains("incompatible") && cli_incompat.contains("hop_samples=1024"),
        "CLI mismatch error explains stored vs requested config: {cli_incompat}"
    );

    // Changing saved settings via --settings-set triggers the same protection.
    settings_set(data, "audio_fingerprint.hop_samples=4096");
    let server = Server::start(data);
    let mcp_incompat = server.call(
        "audio_fingerprint",
        json!({
            "action": "match",
            "source": fixtures.gained.display().to_string(),
            "index_path": fixtures.index.display().to_string(),
        }),
    );
    assert_eq!(mcp_incompat["isError"], json!(true), "{mcp_incompat}");
    let mcp_msg = mcp_incompat["content"][0]["text"].as_str().unwrap_or("");
    assert!(
        mcp_msg.contains("incompatible") && mcp_msg.contains("hop_samples=4096"),
        "MCP mismatch error explains incompatibility: {mcp_msg}"
    );

    // Scoped failure isolation: matching with explicit hop_samples=1024 still works.
    let mcp_1024 = server.call(
        "audio_fingerprint",
        json!({
            "action": "match",
            "source": fixtures.gained.display().to_string(),
            "index_path": fixtures.index.display().to_string(),
            "hop_samples": 1024,
        }),
    );
    assert_eq!(mcp_1024["isError"], json!(false), "{mcp_1024}");
    assert_eq!(mcp_1024["structuredContent"]["matched"], json!(1));

    // 3. Reindexing under the saved hop_samples=4096 makes the index compatible
    //    and restores matching over both MCP and CLI.
    let mcp_reindex = server.call(
        "audio_fingerprint",
        json!({
            "action": "index",
            "index_path": fixtures.index.display().to_string(),
            "reindex": true,
        }),
    );
    assert_eq!(mcp_reindex["isError"], json!(false), "{mcp_reindex}");
    assert_eq!(mcp_reindex["structuredContent"]["reindexed"], json!(1));
    assert_eq!(mcp_reindex["structuredContent"]["compatible"], json!(true));

    let mcp_match_4096 = server.call(
        "audio_fingerprint",
        json!({
            "action": "match",
            "source": fixtures.gained.display().to_string(),
            "index_path": fixtures.index.display().to_string(),
        }),
    );
    assert_eq!(mcp_match_4096["isError"], json!(false), "{mcp_match_4096}");
    assert_eq!(mcp_match_4096["structuredContent"]["matched"], json!(1));
    let gain_entry = find_match(&mcp_match_4096["structuredContent"], "performance.wav");
    assert!(confidence_of(gain_entry) >= 80.0);
}

#[test]
fn peak_and_hash_limits_configurable_via_settings_cli_and_mcp() {
    let fixtures = Fixtures::build("limits-e2e");
    let data = &fixtures.data;

    // Synthesize a 14-tone harmonic WAV so varying max_peaks_per_frame visibly
    // changes peak_count and hash_count on real decoded PCM audio.
    let freqs = [
        220.0, 410.0, 650.0, 920.0, 1230.0, 1580.0, 1970.0,
        2410.0, 2890.0, 3420.0, 4010.0, 4650.0, 5350.0, 6110.0,
    ];
    let frames = 6 * RATE as usize;
    let mut rich = vec![0.0f32; frames];
    for (i, slot) in rich.iter_mut().enumerate() {
        let t = i as f64 / RATE as f64;
        let mut acc = 0.0f64;
        for (k, &hz) in freqs.iter().enumerate() {
            let amp = 0.045 + 0.004 * (freqs.len() - k) as f64;
            acc += (std::f64::consts::TAU * hz * t).sin() * amp;
        }
        *slot = acc as f32;
    }
    let rich_wav = fixtures.root.join("rich-harmonics.wav");
    write_wav(&rich_wav, RATE, &rich);

    // Settings round-trip and negative-value refusals for both new parameters.
    settings_set(data, "audio_fingerprint.max_peaks_per_frame=16");
    settings_set(data, "audio_fingerprint.max_times_per_hash=0");
    assert_eq!(
        settings_get(data, "audio_fingerprint.max_peaks_per_frame")["value"],
        json!(16)
    );
    assert_eq!(
        settings_get(data, "audio_fingerprint.max_times_per_hash")["value"],
        json!(0)
    );
    let status = fingerprint_ok(data, &json!({"action": "status"}));
    assert_eq!(status["max_peaks_per_frame"], json!(16));
    assert_eq!(status["max_times_per_hash"], json!(0));

    let neg_peaks = cli_fails(data, &["--settings-set", "audio_fingerprint.max_peaks_per_frame=-1"]);
    assert!(!neg_peaks.trim().is_empty());
    let neg_times = cli_fails(data, &["--settings-set", "audio_fingerprint.max_times_per_hash=-1"]);
    assert!(!neg_times.trim().is_empty());
    let bad_cli_peaks = fingerprint_fails(data, &json!({"action": "status", "max_peaks_per_frame": -2}));
    assert!(bad_cli_peaks.contains("peaks"));
    let bad_cli_times = fingerprint_fails(data, &json!({"action": "status", "max_times_per_hash": -2}));
    assert!(bad_cli_times.contains("times"));

    // Compare CLI and MCP fingerprint counts across cap=2, cap=8, and 0 (unlimited).
    let fp_2 = fingerprint_ok(
        data,
        &json!({
            "action": "fingerprint",
            "source": rich_wav.display().to_string(),
            "max_peaks_per_frame": 2,
        }),
    );
    let fp_8 = fingerprint_ok(
        data,
        &json!({
            "action": "fingerprint",
            "source": rich_wav.display().to_string(),
            "max_peaks_per_frame": 8,
        }),
    );
    let fp_unlimited = fingerprint_ok(
        data,
        &json!({
            "action": "fingerprint",
            "source": rich_wav.display().to_string(),
            "max_peaks_per_frame": 0,
        }),
    );
    assert!(
        fp_2["peak_count"].as_u64().unwrap() < fp_8["peak_count"].as_u64().unwrap()
            && fp_8["peak_count"].as_u64().unwrap() < fp_unlimited["peak_count"].as_u64().unwrap(),
        "peaks should grow across 2/8/unlimited: {fp_2} / {fp_8} / {fp_unlimited}"
    );
    assert!(
        fp_2["hash_count"].as_u64().unwrap() < fp_8["hash_count"].as_u64().unwrap()
            && fp_8["hash_count"].as_u64().unwrap() < fp_unlimited["hash_count"].as_u64().unwrap(),
        "hashes should grow across 2/8/unlimited: {fp_2} / {fp_8} / {fp_unlimited}"
    );

    // Repeating-chord recording: 11 seconds of a steady chord followed by 1
    // second of a distinct ending chord. Matching the tail [8s..12s] as the
    // query against the full recording tests per-hash occurrence retention:
    // with max_times_per_hash=2 only the first ~0.13s of chord occurrences are
    // kept in the reference, whereas max_times_per_hash=0 (unlimited) retains
    // the occurrences at [8s..11s] as well, raising agreements and aligning at
    // -8.0s over both CLI and served MCP.
    let chord_frames = 12 * RATE as usize;
    let switch_at = 11 * RATE as usize;
    let chord: Vec<f32> = (0..chord_frames)
        .map(|i| {
            let t = i as f64 / RATE as f64;
            if i < switch_at {
                ((std::f64::consts::TAU * 440.0 * t).sin() * 0.55
                    + (std::f64::consts::TAU * 1320.0 * t).sin() * 0.25) as f32
            } else {
                ((std::f64::consts::TAU * 660.0 * t).sin() * 0.45
                    + (std::f64::consts::TAU * 990.0 * t).sin() * 0.25
                    + (std::f64::consts::TAU * 1760.0 * t).sin() * 0.20) as f32
            }
        })
        .collect();
    let long_chord = fixtures.root.join("repeating-chord.wav");
    let tail_chord = fixtures.root.join("repeating-chord-tail.wav");
    write_wav(&long_chord, RATE, &chord);
    write_wav(&tail_chord, RATE, &chord[8 * RATE as usize..]);

    let capped_match = fingerprint_ok(
        data,
        &json!({
            "action": "match",
            "source": tail_chord.display().to_string(),
            "sources": [long_chord.display().to_string()],
            "max_times_per_hash": 2,
            "min_match_seconds": 0.0,
        }),
    );
    let capped_entry = find_match(&capped_match, "repeating-chord.wav");

    let server = Server::start(data);
    let unlimited_mcp = server.call(
        "audio_fingerprint",
        json!({
            "action": "match",
            "source": tail_chord.display().to_string(),
            "sources": [long_chord.display().to_string()],
            "max_times_per_hash": 0,
            "min_match_seconds": 0.0,
        }),
    );
    assert_eq!(unlimited_mcp["isError"], json!(false), "{unlimited_mcp}");
    assert_eq!(unlimited_mcp["structuredContent"]["max_times_per_hash"], json!(0));
    let unlimited_entry = find_match(&unlimited_mcp["structuredContent"], "repeating-chord.wav");
    assert_eq!(unlimited_entry["matched"], json!(true), "{unlimited_entry}");
    assert!(
        between(offset_of(unlimited_entry), -8.25, -7.75),
        "unlimited occurrences align the tail at -8s: {unlimited_entry}"
    );
    assert!(
        confidence_of(unlimited_entry) > confidence_of(capped_entry)
            || unlimited_entry["agreements"].as_u64().unwrap()
                > capped_entry["agreements"].as_u64().unwrap(),
        "unlimited max_times_per_hash retains more agreeing evidence than cap=2: capped={capped_entry}, unlimited={unlimited_entry}"
    );
}

#[test]
fn analysis_sample_rate_configurable_across_settings_cli_and_mcp() {
    let fixtures = Fixtures::build("analysis-rate-e2e");
    let data = &fixtures.data;

    // 1. Settings round-trip and invalid refusals.
    settings_set(data, "audio_fingerprint.analysis_sample_rate=22050");
    assert_eq!(
        settings_get(data, "audio_fingerprint.analysis_sample_rate")["value"],
        json!(22_050)
    );
    let status = fingerprint_ok(data, &json!({"action": "status"}));
    assert_eq!(status["analysis_sample_rate"], json!(22_050));

    let zero_err = cli_fails(
        data,
        &["--settings-set", "audio_fingerprint.analysis_sample_rate=0"],
    );
    assert!(!zero_err.trim().is_empty());
    let neg_err = fingerprint_fails(
        data,
        &json!({"action": "status", "analysis_sample_rate": -100}),
    );
    assert!(neg_err.contains("sample rate"));

    // 2. Scan and match at saved 22050 Hz via CLI, then verify mismatch at 8000 Hz.
    let scanned = fingerprint_ok(
        data,
        &json!({
            "action": "scan",
            "sources": [fixtures.original.display().to_string()],
            "index_path": fixtures.index.display().to_string(),
        }),
    );
    assert_eq!(scanned["indexed"], json!(1));
    assert_eq!(scanned["analysis"]["analysis_sample_rate"], json!(22_050));

    let matched = fingerprint_ok(
        data,
        &json!({
            "action": "match",
            "source": fixtures.resampled.display().to_string(),
            "index_path": fixtures.index.display().to_string(),
        }),
    );
    assert_eq!(matched["matched"], json!(1));
    assert_eq!(matched["analysis"]["analysis_sample_rate"], json!(22_050));

    let incompat = fingerprint_fails(
        data,
        &json!({
            "action": "match",
            "source": fixtures.gained.display().to_string(),
            "index_path": fixtures.index.display().to_string(),
            "analysis_sample_rate": 8_000,
        }),
    );
    assert!(
        incompat.contains("incompatible") && incompat.contains("analysis_sample_rate=22050"),
        "CLI mismatch reports stored analysis_sample_rate: {incompat}"
    );

    // 3. Reindex and match at 8000 Hz over served MCP.
    let server = Server::start(data);
    let mcp_reindex = server.call(
        "audio_fingerprint",
        json!({
            "action": "index",
            "index_path": fixtures.index.display().to_string(),
            "analysis_sample_rate": 8_000,
            "reindex": true,
        }),
    );
    assert_eq!(mcp_reindex["isError"], json!(false), "{mcp_reindex}");
    assert_eq!(mcp_reindex["structuredContent"]["reindexed"], json!(1));
    assert_eq!(mcp_reindex["structuredContent"]["compatible"], json!(true));

    let mcp_match = server.call(
        "audio_fingerprint",
        json!({
            "action": "match",
            "source": fixtures.gained.display().to_string(),
            "index_path": fixtures.index.display().to_string(),
            "analysis_sample_rate": 8_000,
        }),
    );
    assert_eq!(mcp_match["isError"], json!(false), "{mcp_match}");
    assert_eq!(mcp_match["structuredContent"]["matched"], json!(1));
    assert_eq!(
        mcp_match["structuredContent"]["analysis"]["analysis_sample_rate"],
        json!(8_000)
    );
}

#[test]
fn parallel_workers_and_memory_budget_modes_end_to_end() {
    let fixtures = Fixtures::build("workers-budget-e2e");
    let data = &fixtures.data;

    // 1. Single-file fingerprint and multi-candidate match produce identical
    //    deterministic outputs across workers=1, workers=4, workers=10, and workers=0.
    let fp_1 = fingerprint_ok(
        data,
        &json!({
            "action": "fingerprint",
            "source": fixtures.original.display().to_string(),
            "workers": 1,
        }),
    );
    for workers in [4usize, 10, 0] {
        let fp_w = fingerprint_ok(
            data,
            &json!({
                "action": "fingerprint",
                "source": fixtures.original.display().to_string(),
                "workers": workers,
            }),
        );
        assert_eq!(fp_w["peak_count"], fp_1["peak_count"], "workers={workers}");
        assert_eq!(fp_w["hash_count"], fp_1["hash_count"], "workers={workers}");
    }

    let _ = scan(
        data,
        &fixtures.index,
        &[
            &fixtures.gained,
            &fixtures.trimmed,
            &fixtures.resampled,
            &fixtures.unrelated,
        ],
        false,
    );
    let match_1 = fingerprint_ok(
        data,
        &json!({
            "action": "match",
            "source": fixtures.original.display().to_string(),
            "index_path": fixtures.index.display().to_string(),
            "workers": 1,
        }),
    );
    for workers in [4usize, 10, 0] {
        let match_w = fingerprint_ok(
            data,
            &json!({
                "action": "match",
                "source": fixtures.original.display().to_string(),
                "index_path": fixtures.index.display().to_string(),
                "workers": workers,
            }),
        );
        assert_eq!(match_w["matches"], match_1["matches"], "workers={workers}");
    }

    // 2. Standard mode with a streaming ceiling (1.2 MB < raw 48 kHz decoded f32 + resampled
    //    size of ~2.9 MB) succeeds via streaming WAV + bounded chunks.
    settings_set(data, "memory_budget.mode=standard");
    settings_set(data, "memory_budget.ceiling_bytes=1200000");
    let streamed_fp = fingerprint_ok(
        data,
        &json!({
            "action": "fingerprint",
            "source": fixtures.resampled.display().to_string(),
            "workers": 2,
        }),
    );
    assert_eq!(streamed_fp["sample_rate"], json!(48_000));
    assert!(streamed_fp["hash_count"].as_u64().unwrap_or(0) > 100);

    // 3. Standard mode with a tiny ceiling (16 KiB) refuses the over-budget
    //    operation cleanly on both CLI and served MCP without breaking unrelated
    //    operations on the same server.
    settings_set(data, "memory_budget.ceiling_bytes=16384");
    let budget_err = fingerprint_fails(
        data,
        &json!({
            "action": "fingerprint",
            "source": fixtures.original.display().to_string(),
        }),
    );
    assert!(
        budget_err.contains("resident memory") || budget_err.contains("memory budget"),
        "CLI Standard over-budget error explains budget refusal: {budget_err}"
    );

    let server = Server::start(data);
    let mcp_over = server.call(
        "audio_fingerprint",
        json!({
            "action": "fingerprint",
            "source": fixtures.original.display().to_string(),
        }),
    );
    assert_eq!(mcp_over["isError"], json!(true), "{mcp_over}");
    let mcp_msg = mcp_over["content"][0]["text"].as_str().unwrap_or("");
    assert!(
        mcp_msg.contains("resident memory") || mcp_msg.contains("memory budget"),
        "MCP over-budget error explains budget refusal: {mcp_msg}"
    );
    // Scoped failure isolation: unrelated settings_get stays healthy on the same server.
    let settings_ok = server.call(
        "settings_get",
        json!({"key": "audio_fingerprint.analysis_sample_rate"}),
    );
    assert_eq!(settings_ok["isError"], json!(false), "{settings_ok}");

    // 4. Switching to YOLO mode lifts software memory budget caps even with
    //    ceiling_bytes=16384 still configured.
    settings_set(data, "memory_budget.mode=yolo");
    let yolo_fp = fingerprint_ok(
        data,
        &json!({
            "action": "fingerprint",
            "source": fixtures.original.display().to_string(),
        }),
    );
    assert_eq!(yolo_fp["hash_count"], fp_1["hash_count"]);
}

#[test]
fn all_fingerprint_parameters_flow_through_cli_settings_and_served_rpc() {
    let fixtures = Fixtures::build("all-11-params-e2e");
    let data = &fixtures.data;

    // 1. Served MCP tool schema publishes all 11 newly exposed parameters.
    let server = Server::start(data);
    let (status_code, tools_resp) = server.post(&json!({
        "jsonrpc": "2.0",
        "id": 1,
        "method": "tools/list",
        "params": {},
    }));
    assert_eq!(status_code, 200);
    let tools = tools_resp["result"]["tools"]
        .as_array()
        .expect("tools/list array");
    let af_tool = tools
        .iter()
        .find(|t| t["name"] == "audio_fingerprint")
        .expect("audio_fingerprint tool published");
    let props = af_tool["inputSchema"]["properties"]
        .as_object()
        .expect("audio_fingerprint inputSchema properties");
    for field in [
        "min_freq_hz",
        "max_freq_fraction",
        "relative_floor",
        "frame_dynamic_floor",
        "peak_neighbours",
        "floor_window_bins",
        "pair_frame_distances",
        "max_pair_frame_distance",
        "frequency_bins_per_bucket",
        "hash_dt_hz",
        "offset_hz",
    ] {
        assert!(
            props.contains_key(field),
            "MCP schema must publish {field}: {props:?}"
        );
    }

    // 2. Persist all 11 parameters via settings set and confirm CLI + served MCP
    //    + direct RPC status all pick them up.
    for kv in [
        "audio_fingerprint.min_freq_hz=110",
        "audio_fingerprint.max_freq_fraction=0.85",
        "audio_fingerprint.relative_floor=0.25",
        "audio_fingerprint.frame_dynamic_floor=0.002",
        "audio_fingerprint.peak_neighbours=3",
        "audio_fingerprint.floor_window_bins=12",
        "audio_fingerprint.pair_frame_distances=1,3,5",
        "audio_fingerprint.max_pair_frame_distance=5",
        "audio_fingerprint.frequency_bins_per_bucket=16",
        "audio_fingerprint.hash_dt_hz=32",
        "audio_fingerprint.offset_hz=32",
    ] {
        settings_set(data, kv);
    }

    let cli_status = fingerprint_ok(
        data,
        &json!({
            "action": "status",
            "index_path": fixtures.index.display().to_string(),
        }),
    );
    assert_eq!(cli_status["min_freq_hz"], json!(110.0));
    assert_eq!(cli_status["max_freq_fraction"], json!(0.85));
    assert_eq!(cli_status["relative_floor"], json!(0.25));
    assert_eq!(cli_status["frame_dynamic_floor"], json!(0.002));
    assert_eq!(cli_status["peak_neighbours"], json!(3));
    assert_eq!(cli_status["floor_window_bins"], json!(12));
    assert_eq!(cli_status["pair_frame_distances"], json!([1, 3, 5]));
    assert_eq!(cli_status["max_pair_frame_distance"], json!(5));
    assert_eq!(cli_status["frequency_bins_per_bucket"], json!(16));
    assert_eq!(cli_status["hash_dt_hz"], json!(32.0));
    assert_eq!(cli_status["offset_hz"], json!(32.0));

    let mcp_status = server.call(
        "audio_fingerprint",
        json!({
            "action": "status",
            "index_path": fixtures.index.display().to_string(),
        }),
    );
    assert_eq!(mcp_status["isError"], json!(false), "{mcp_status}");
    let sc = &mcp_status["structuredContent"];
    assert_eq!(sc["min_freq_hz"], json!(110.0));
    assert_eq!(sc["max_freq_fraction"], json!(0.85));
    assert_eq!(sc["pair_frame_distances"], json!([1, 3, 5]));
    assert_eq!(sc["max_pair_frame_distance"], json!(5));
    assert_eq!(sc["frequency_bins_per_bucket"], json!(16));
    assert_eq!(sc["hash_dt_hz"], json!(32.0));
    assert_eq!(sc["offset_hz"], json!(32.0));

    // 3. Scan with the saved custom settings, verify match works across CLI and
    //    served MCP (including changing offset_hz at match time without reindexing),
    //    verify changing an analysis parameter refuses match until reindexed.
    let scanned = fingerprint_ok(
        data,
        &json!({
            "action": "scan",
            "sources": [fixtures.gained.display().to_string()],
            "index_path": fixtures.index.display().to_string(),
        }),
    );
    assert_eq!(scanned["indexed"], json!(1));
    assert_eq!(scanned["analysis"]["pair_frame_distances"], json!([1, 3, 5]));
    assert_eq!(scanned["analysis"]["frequency_bins_per_bucket"], json!(16));

    let mcp_match = server.call(
        "audio_fingerprint",
        json!({
            "action": "match",
            "source": fixtures.original.display().to_string(),
            "index_path": fixtures.index.display().to_string(),
            "offset_hz": 128.0,
        }),
    );
    assert_eq!(mcp_match["isError"], json!(false), "{mcp_match}");
    assert_eq!(mcp_match["structuredContent"]["matched"], json!(1));
    assert_eq!(mcp_match["structuredContent"]["offset_hz"], json!(128.0));

    // Changing frequency_bins_per_bucket refuses match with an incompatibility error.
    let incompat_mcp = server.call(
        "audio_fingerprint",
        json!({
            "action": "match",
            "source": fixtures.original.display().to_string(),
            "index_path": fixtures.index.display().to_string(),
            "frequency_bins_per_bucket": 8,
        }),
    );
    assert_eq!(incompat_mcp["isError"], json!(true), "{incompat_mcp}");
    assert!(
        incompat_mcp["content"][0]["text"]
            .as_str()
            .is_some_and(|m| m.contains("incompatible") && m.contains("reindex")),
        "incompatibility error explains cause and fix: {incompat_mcp}"
    );

    // Reindexing via direct JSON-RPC updates the index under frequency_bins_per_bucket=8.
    let (rpc_code, rpc_reindex) = server.post(&json!({
        "jsonrpc": "2.0",
        "id": 20,
        "method": "audio_fingerprint",
        "params": {
            "action": "index",
            "index_path": fixtures.index.display().to_string(),
            "reindex": true,
            "frequency_bins_per_bucket": 8,
            "pair_frame_distances": [1, 2, 6],
            "max_pair_frame_distance": 0,
        },
    }));
    assert_eq!(rpc_code, 200);
    assert_eq!(rpc_reindex["result"]["reindexed"], json!(1));
    assert_eq!(rpc_reindex["result"]["compatible"], json!(true));

    let matched_after_reindex = fingerprint_ok(
        data,
        &json!({
            "action": "match",
            "source": fixtures.original.display().to_string(),
            "index_path": fixtures.index.display().to_string(),
            "frequency_bins_per_bucket": 8,
            "pair_frame_distances": [1, 2, 6],
            "max_pair_frame_distance": 0,
        }),
    );
    assert_eq!(matched_after_reindex["matched"], json!(1));
    assert_eq!(
        matched_after_reindex["analysis"]["pair_frame_distances"],
        json!([1, 2, 6])
    );

    // 4. Scoped failure isolation: invalid parameter values fail cleanly without
    //    affecting subsequent valid RPC calls on the same server.
    for bad_params in [
        json!({"action": "status", "max_freq_fraction": 0.0}),
        json!({"action": "status", "pair_frame_distances": [8], "max_pair_frame_distance": 4}),
        json!({"action": "status", "hash_dt_hz": 0.0}),
        json!({"action": "status", "offset_hz": -1.0}),
    ] {
        let bad = server.call("audio_fingerprint", bad_params.clone());
        assert_eq!(
            bad["isError"],
            json!(true),
            "invalid params {bad_params} must fail: {bad}"
        );
    }
    let healthy_after = server.call(
        "settings_get",
        json!({"key": "audio_fingerprint.pair_frame_distances"}),
    );
    assert_eq!(healthy_after["isError"], json!(false), "{healthy_after}");
}
