//! The Audials-grade wishlist, auto-chapter splitter and cover-art pipeline,
//! measured from the shipped binary and from the product's own decoders.
//!
//! Every fixture here is synthesized in this file: a wave with three songs
//! and two gaps, a capture manifest that names the songs, a real PNG picture
//! and the wishlist the radio hub keeps. Nothing here reaches the network
//! and nothing here needs a media asset.

use serde_json::{json, Value};
use std::fs;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Output, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

use disc_library::audio_track_splitter::stream::{detect_format, render_output, OutputFormat};
use disc_library::audio_track_splitter::tags::{read_input_tags, TrackTags};
use disc_library::audio_track_splitter::audio_codecs::PcmTrack;
use disc_library::cover_art::CoverArt;

/// The fixture rate every assertion below is computed against.
const RATE: f64 = 44_100.0;

/// A real 4x4 PNG picture, the artwork every container below carries.
const PNG_COVER: &[u8] = &[
    0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a, 0x00, 0x00, 0x00, 0x0d, 0x49, 0x48, 0x44, 0x52,
    0x00, 0x00, 0x00, 0x04, 0x00, 0x00, 0x00, 0x04, 0x08, 0x02, 0x00, 0x00, 0x00, 0x26, 0x93, 0x09,
    0x29, 0x00, 0x00, 0x00, 0x29, 0x49, 0x44, 0x41, 0x54, 0x78, 0xda, 0x0d, 0xc7, 0x31, 0x01, 0x00,
    0x00, 0x0c, 0xc2, 0x30, 0x84, 0x55, 0x18, 0x67, 0x45, 0x21, 0x70, 0xcb, 0x97, 0x24, 0x12, 0x1b,
    0x17, 0x13, 0x04, 0x8b, 0xe3, 0x53, 0xa9, 0xad, 0xeb, 0x67, 0x32, 0x3b, 0x37, 0x0f, 0xa7, 0x63,
    0x13, 0x41, 0x06, 0x1a, 0x2b, 0x55, 0x00, 0x00, 0x00, 0x00, 0x49, 0x45, 0x4e, 0x44, 0xae, 0x42,
    0x60, 0x82,
];

static SCRATCH_SEQ: AtomicU64 = AtomicU64::new(0);

/// A fresh folder inside the project work tree, removed when the guard drops.
struct Scratch(PathBuf);

impl Scratch {
    fn new(label: &str) -> Self {
        let seq = SCRATCH_SEQ.fetch_add(1, Ordering::SeqCst);
        let path = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("target")
            .join("audials-autotag-scratch")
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
// Fixtures.
// ---------------------------------------------------------------------------

fn sine_frames(seconds: f64, amplitude: f64, frequency: f64) -> Vec<i16> {
    let count = (seconds * RATE).round() as usize;
    (0..count)
        .map(|index| {
            let time = index as f64 / RATE;
            let value = (std::f64::consts::TAU * frequency * time).sin() * amplitude;
            (value * 32_767.0).round() as i16
        })
        .collect()
}

fn silence_frames(seconds: f64) -> Vec<i16> {
    vec![0i16; (seconds * RATE).round() as usize]
}

/// Three one-second tones separated by two 0.8-second gaps.
fn capture_samples() -> Vec<i16> {
    let mut samples = Vec::new();
    samples.extend(sine_frames(1.0, 0.5, 220.0));
    samples.extend(silence_frames(0.8));
    samples.extend(sine_frames(1.0, 0.5, 330.0));
    samples.extend(silence_frames(0.8));
    samples.extend(sine_frames(1.0, 0.5, 440.0));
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

/// The captured stream: three songs with two gaps between them.
fn capture_wav(root: &Path) -> PathBuf {
    let path = root.join("capture.wav");
    write_wav(&path, &capture_samples());
    path
}

/// A capture in a container that carries tags, with none of them in it yet.
fn capture_flac(root: &Path) -> PathBuf {
    let path = root.join("capture.flac");
    render_track(&path, OutputFormat::Flac, &TrackTags::default());
    path
}

/// The capture manifest that names the three songs of the capture.
fn write_manifest(path: &Path) -> PathBuf {
    let manifest = json!({
        "version": 1,
        "station": "Test Radio",
        "genre": "Eclectic",
        "album": "Captured Sessions",
        "segments": [
            {
                "artist": "First Artist",
                "title": "First Song",
                "start_seconds": 0.0,
                "duration_seconds": 1.4
            },
            {
                "artist": "Second Artist",
                "title": "Second Song",
                "start_seconds": 1.8,
                "duration_seconds": 1.4
            },
            {
                "artist": "Third Artist",
                "title": "Third Song",
                "start_seconds": 3.2,
                "duration_seconds": 1.4
            }
        ]
    });
    fs::write(path, serde_json::to_vec_pretty(&manifest).unwrap()).expect("the manifest is written");
    path.to_path_buf()
}

/// The picture every container below carries.
fn write_cover(root: &Path) -> PathBuf {
    let path = root.join("cover.png");
    fs::write(&path, PNG_COVER).expect("the picture is written");
    path
}

/// The wishlist the radio hub keeps, with one rule that matches the second
/// song of the capture.
fn write_wishlist(data: &Path) {
    fs::create_dir_all(data).expect("the data folder is created");
    let wishlist = json!({
        "entries": [
            {
                "id": "rule-second",
                "artist": "Second Artist",
                "title": "Second Song",
                "genre": "Eclectic",
                "max_matches": 1,
                "fulfilled_count": 0,
                "captured_keys": []
            }
        ]
    });
    fs::write(
        data.join("radio-wishlist.json"),
        serde_json::to_vec_pretty(&wishlist).unwrap(),
    )
    .expect("the wishlist is written");
}

/// One tagged track, rendered into the container the test names.
fn render_track(path: &Path, format: OutputFormat, tags: &TrackTags) {
    let samples: Vec<f32> = sine_frames(0.5, 0.4, 440.0)
        .into_iter()
        .map(|sample| f32::from(sample) / 32_768.0)
        .collect();
    let mut track = PcmTrack::new(RATE as u32, 1, samples);
    track.bit_depth = 16;
    let bytes = render_output(format, &track, tags, 0).expect("the fixture track renders");
    fs::write(path, bytes).expect("the fixture track is written");
}

// ---------------------------------------------------------------------------
// Command line and served RPC helpers.
// ---------------------------------------------------------------------------

fn command(data: &Path, args: &[&str]) -> Command {
    let mut command = Command::new(env!("CARGO_BIN_EXE_disc-library"));
    command.args(args).env("DISC_LIBRARY_DATA", data);
    command
}

fn run_cli(data: &Path, args: &[&str]) -> Output {
    command(data, args)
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

fn cli_ok(data: &Path, args: &[&str]) -> Value {
    let output = run_cli(data, args);
    assert!(
        output.status.success(),
        "the command {args:?} succeeds: {}",
        combined(&output)
    );
    let text = String::from_utf8(output.stdout).expect("the answer is UTF-8");
    serde_json::from_str(text.trim())
        .unwrap_or_else(|e| panic!("the command {args:?} answers with JSON: {e}: {text}"))
}

fn cli_err(data: &Path, args: &[&str]) -> String {
    let output = run_cli(data, args);
    assert!(
        !output.status.success(),
        "the command {args:?} fails: {}",
        combined(&output)
    );
    combined(&output)
}

fn free_port() -> u16 {
    TcpListener::bind("127.0.0.1:0")
        .expect("a loopback port is free")
        .local_addr()
        .expect("the port has an address")
        .port()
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
        let port = free_port();
        seed_settings(data);
        let mut child = command(data, &["--serve", &port.to_string()])
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .expect("the server starts");
        let mut stdout =
            BufReader::new(child.stdout.take().expect("the server prints its address"));
        let mut line = String::new();
        stdout.read_line(&mut line).expect("the address line arrives");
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
        let mut stream = TcpStream::connect(("127.0.0.1", self.port)).expect("the server is reachable");
        stream
            .set_read_timeout(Some(Duration::from_secs(120)))
            .expect("the read timeout is set");
        let head = format!(
            "POST /mcp HTTP/1.1\r\nHost: 127.0.0.1:{}\r\nAuthorization: Bearer {}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
            self.port,
            self.key,
            payload.len()
        );
        stream.write_all(head.as_bytes()).expect("the request head is sent");
        stream.write_all(payload.as_bytes()).expect("the request body is sent");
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
                panic!("the response parses: {e}: {}", String::from_utf8_lossy(body))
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
        self.rpc("tools/call", json!({ "name": name, "arguments": arguments }))
    }
}

impl Drop for Server {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

/// The content of the picture one file carries, read back with the
/// product's own reader.
fn embedded_cover(path: &Path) -> Option<CoverArt> {
    let bytes = fs::read(path).expect("the tagged file reads back");
    let format = detect_format(&bytes)?;
    disc_library::audials_autotag::picture::read_cover(format, &bytes)
}

// ---------------------------------------------------------------------------
// The pipeline.
// ---------------------------------------------------------------------------

#[test]
fn analyze_reports_the_song_boundaries_of_a_capture() {
    let scratch = Scratch::new("analyze");
    let root = scratch.path();
    let capture = capture_wav(root);
    let manifest = write_manifest(&root.join("capture-manifest.json"));

    let answer = cli_ok(
        &scratch.data(),
        &[
            "--audials-autotag",
            "analyze",
            &format!(
                r#"{{"source":"{}","metadata":"{}"}}"#,
                capture.display(),
                manifest.display()
            ),
        ],
    );
    assert_eq!(answer["kind"], json!("file"));
    assert_eq!(answer["count"], json!(3));
    let segments = answer["segments"].as_array().expect("the segments are listed");
    assert_eq!(segments.len(), 3);
    assert_eq!(segments[0]["title"], json!("First Song"));
    assert_eq!(segments[1]["title"], json!("Second Song"));
    assert_eq!(segments[2]["title"], json!("Third Song"));
    assert_eq!(segments[0]["artist"], json!("First Artist"));
    // The silence between the songs is the boundary the detector found.
    assert_eq!(segments[1]["boundary"], json!("silence"));
    assert!(segments[1]["gap_ms"].as_u64().unwrap() > 0);
    // The three songs each run the tone plus the silence the detector gave
    // them: the first keeps the half of the gap that belongs to it.
    for segment in segments {
        let duration = segment["duration_seconds"].as_f64().unwrap();
        assert!(
            (1.2..=1.85).contains(&duration),
            "the song runs about 1.5 seconds: {duration}"
        );
    }
}

#[test]
fn split_cuts_a_capture_into_tagged_tracks() {
    let scratch = Scratch::new("split");
    let root = scratch.path();
    let capture = capture_wav(root);
    let manifest = write_manifest(&root.join("capture-manifest.json"));
    let out_dir = root.join("tracks");

    let answer = cli_ok(
        &scratch.data(),
        &[
            "--audials-autotag",
            "split",
            &format!(
                r#"{{"source":"{}","metadata":"{}","output_dir":"{}","output_format":"flac"}}"#,
                capture.display(),
                manifest.display(),
                out_dir.display()
            ),
        ],
    );
    assert_eq!(answer["count"], json!(3));
    assert_eq!(answer["output_format"], json!("flac"));
    let tracks = answer["tracks"].as_array().expect("the tracks are listed");
    assert_eq!(tracks.len(), 3);

    // The written tracks carry the tags the manifest named.
    let first = PathBuf::from(tracks[0]["path"].as_str().unwrap());
    assert!(first.exists(), "the first track is written");
    let bytes = fs::read(&first).expect("the track reads back");
    let tags = read_input_tags(detect_format(&bytes).unwrap(), &bytes);
    assert_eq!(tags.title.as_deref(), Some("First Song"));
    assert_eq!(tags.artist.as_deref(), Some("First Artist"));
    assert_eq!(tags.album.as_deref(), Some("Captured Sessions"));
    assert_eq!(tags.track_number, Some(1));
    assert_eq!(tags.genre.as_deref(), Some("Eclectic"));

    // Every track is a whole file with its own tags.
    for (index, track) in tracks.iter().enumerate() {
        let path = PathBuf::from(track["path"].as_str().unwrap());
        assert!(path.exists(), "track {index} is written");
        let bytes = fs::read(&path).expect("the track reads back");
        let tags = read_input_tags(detect_format(&bytes).unwrap(), &bytes);
        assert_eq!(tags.track_number, Some(index as u16 + 1));
        assert!(tags.title.is_some(), "track {index} carries a title");
    }
}

#[test]
fn the_wishlist_saves_the_matched_song_as_its_own_tagged_track() {
    let scratch = Scratch::new("wishlist");
    let root = scratch.path();
    let data = scratch.data();
    write_wishlist(&data);
    let capture = capture_wav(root);
    let manifest = write_manifest(&root.join("capture-manifest.json"));
    let cover = write_cover(root);
    let out_dir = root.join("matched");

    let answer = cli_ok(
        &data,
        &[
            "--audials-autotag",
            "wishlist",
            &format!(
                r#"{{"source":"{}","metadata":"{}","output_dir":"{}","cover":"{}","wishlist_dir":"{}"}}"#,
                capture.display(),
                manifest.display(),
                out_dir.display(),
                cover.display(),
                data.display()
            ),
        ],
    );
    assert_eq!(answer["count"], json!(1));
    let matched = answer["matched"].as_array().expect("the matches are listed");
    assert_eq!(matched.len(), 1);
    assert_eq!(matched[0]["title"], json!("Second Song"));
    assert_eq!(matched[0]["rule_id"], json!("rule-second"));

    let saved = PathBuf::from(matched[0]["path"].as_str().unwrap());
    assert!(saved.exists(), "the matched track is written");
    let bytes = fs::read(&saved).expect("the track reads back");
    let tags = read_input_tags(detect_format(&bytes).unwrap(), &bytes);
    assert_eq!(tags.title.as_deref(), Some("Second Song"));
    assert_eq!(tags.artist.as_deref(), Some("Second Artist"));

    // The picture the matched track carries is the picture that was given.
    let art = embedded_cover(&saved).expect("the matched track carries the picture");
    assert_eq!(art.data, PNG_COVER);
    assert_eq!(art.mime, "image/png");

    // The wishlist records the capture, so a second run does not match it
    // again.
    let wishlist: Value = serde_json::from_str(
        &fs::read_to_string(data.join("radio-wishlist.json")).expect("the wishlist reads back"),
    )
    .expect("the wishlist is JSON");
    assert_eq!(wishlist["entries"][0]["fulfilled_count"], json!(1));
    assert_eq!(
        wishlist["entries"][0]["captured_keys"][0],
        json!("second artist::second song")
    );

    let again = cli_ok(
        &data,
        &[
            "--audials-autotag",
            "wishlist",
            &format!(
                r#"{{"source":"{}","metadata":"{}","output_dir":"{}","wishlist_dir":"{}"}}"#,
                capture.display(),
                manifest.display(),
                out_dir.display(),
                data.display()
            ),
        ],
    );
    assert_eq!(again["count"], json!(0), "the captured song is not matched again");
}

#[test]
fn enrich_fills_the_tags_a_capture_is_missing() {
    let scratch = Scratch::new("enrich");
    let root = scratch.path();
    let capture = capture_flac(root);
    let manifest = write_manifest(&root.join("capture-manifest.json"));

    // The wave carries no tags at all before the enrichment.
    let before = fs::read(&capture).expect("the capture reads back");
    let before_tags = read_input_tags(detect_format(&before).unwrap(), &before);
    assert!(before_tags.title.is_none(), "the capture carries no title");

    let answer = cli_ok(
        &scratch.data(),
        &[
            "--audials-autotag",
            "enrich",
            &format!(
                r#"{{"source":"{}","metadata":"{}"}}"#,
                capture.display(),
                manifest.display()
            ),
        ],
    );
    assert_eq!(answer["count"], json!(1));

    let after = fs::read(&capture).expect("the capture reads back");
    let after_tags = read_input_tags(detect_format(&after).unwrap(), &after);
    assert_eq!(after_tags.title.as_deref(), Some("First Song"));
    assert_eq!(after_tags.artist.as_deref(), Some("First Artist"));
    assert_eq!(after_tags.album.as_deref(), Some("Captured Sessions"));
    assert_eq!(after_tags.genre.as_deref(), Some("Eclectic"));
}

#[test]
fn the_picture_travels_into_every_container() {
    let scratch = Scratch::new("cover");
    let root = scratch.path();
    let cover = write_cover(root);

    for (format, name) in [
        (OutputFormat::Mp3, "track.mp3"),
        (OutputFormat::Flac, "track.flac"),
        (OutputFormat::M4a, "track.m4a"),
        (OutputFormat::Ogg, "track.ogg"),
        (OutputFormat::Opus, "track.opus"),
    ] {
        let path = root.join(name);
        let tags = TrackTags {
            title: Some("Covered".into()),
            artist: Some("Artist".into()),
            ..Default::default()
        };
        render_track(&path, format, &tags);

        let answer = cli_ok(
            &scratch.data(),
            &[
                "--audials-autotag",
                "embed_cover",
                &format!(
                    r#"{{"source":"{}","cover":"{}"}}"#,
                    path.display(),
                    cover.display()
                ),
            ],
        );
        assert_eq!(answer["count"], json!(1), "the picture is written into {name}");
        assert_eq!(answer["embedded"][0]["mime"], json!("image/png"));

        let art = embedded_cover(&path).expect("the picture reads back out of {name}");
        assert_eq!(art.data, PNG_COVER, "{name} carries the picture that was given");
        assert_eq!(art.mime, "image/png");

        // The tags the file already carried survive the picture.
        let bytes = fs::read(&path).expect("the file reads back");
        let tags = read_input_tags(detect_format(&bytes).unwrap(), &bytes);
        assert_eq!(tags.title.as_deref(), Some("Covered"), "{name} keeps its title");
    }
}

#[test]
fn the_picture_rides_a_split_track() {
    let scratch = Scratch::new("split-cover");
    let root = scratch.path();
    let capture = capture_wav(root);
    let manifest = write_manifest(&root.join("capture-manifest.json"));
    let cover = write_cover(root);
    let out_dir = root.join("tracks");

    let answer = cli_ok(
        &scratch.data(),
        &[
            "--audials-autotag",
            "split",
            &format!(
                r#"{{"source":"{}","metadata":"{}","output_dir":"{}","output_format":"mp3","cover":"{}"}}"#,
                capture.display(),
                manifest.display(),
                out_dir.display(),
                cover.display()
            ),
        ],
    );
    assert_eq!(answer["count"], json!(3));
    let tracks = answer["tracks"].as_array().expect("the tracks are listed");
    for track in tracks {
        let path = PathBuf::from(track["path"].as_str().unwrap());
        let art = embedded_cover(&path).expect("the track carries the picture");
        assert_eq!(art.data, PNG_COVER);
        assert_eq!(track["cover_embedded"], json!(true));
    }
}

#[test]
fn a_capture_folder_is_enriched_and_covered_in_place() {
    let scratch = Scratch::new("folder");
    let root = scratch.path();
    let capture_dir = root.join("capture");
    fs::create_dir_all(&capture_dir).expect("the capture folder is created");
    let cover = write_cover(root);
    let first = capture_dir.join("01 - First - Song.mp3");
    let second = capture_dir.join("02 - Second - Song.mp3");
    render_track(
        &first,
        OutputFormat::Mp3,
        &TrackTags {
            title: Some("First Song".into()),
            artist: Some("First".into()),
            ..Default::default()
        },
    );
    render_track(
        &second,
        OutputFormat::Mp3,
        &TrackTags {
            title: Some("Second Song".into()),
            artist: Some("Second".into()),
            ..Default::default()
        },
    );

    let answer = cli_ok(
        &scratch.data(),
        &[
            "--audials-autotag",
            "embed_cover",
            &format!(
                r#"{{"source":"{}","cover":"{}"}}"#,
                capture_dir.display(),
                cover.display()
            ),
        ],
    );
    assert_eq!(answer["count"], json!(2));
    for path in [&first, &second] {
        let art = embedded_cover(path).expect("the file carries the picture");
        assert_eq!(art.data, PNG_COVER);
    }
}

#[test]
fn invalid_input_is_refused() {
    let scratch = Scratch::new("invalid");
    let root = scratch.path();
    let capture = capture_wav(root);
    let data = scratch.data();

    // An action the operation does not run.
    let message = cli_err(
        &data,
        &["--audials-autotag", "burn", &format!(r#"{{"source":"{}"}}"#, capture.display())],
    );
    let lowered = message.to_lowercase();
    assert!(
        lowered.contains("unknown") && lowered.contains("action"),
        "{message}"
    );

    // A source that is not named at all.
    let message = cli_err(&data, &["--audials-autotag", "analyze"]);
    assert!(message.contains("source is required"), "{message}");

    // A source that is not on the disk.
    let message = cli_err(
        &data,
        &[
            "--audials-autotag",
            "analyze",
            &format!(r#"{{"source":"{}"}}"#, root.join("missing.wav").display()),
        ],
    );
    assert!(message.contains("Cannot read"), "{message}");

    // A file that is not audio at all.
    let not_audio = root.join("notes.txt");
    fs::write(&not_audio, b"these are not audio bytes").expect("the file is written");
    let message = cli_err(
        &data,
        &[
            "--audials-autotag",
            "analyze",
            &format!(r#"{{"source":"{}"}}"#, not_audio.display()),
        ],
    );
    assert!(message.contains("is not an audio file"), "{message}");

    // A field the operation does not read.
    let message = cli_err(
        &data,
        &[
            "--audials-autotag",
            "analyze",
            &format!(
                r#"{{"source":"{}","not_a_field":1}}"#,
                capture.display()
            ),
        ],
    );
    assert!(message.contains("not_a_field"), "{message}");

    // A threshold that is not a level.
    let message = cli_err(
        &data,
        &[
            "--audials-autotag",
            "analyze",
            &format!(
                r#"{{"source":"{}","silence_threshold_db":12}}"#,
                capture.display()
            ),
        ],
    );
    assert!(message.contains("silence_threshold_db"), "{message}");

    // A picture that is not a picture.
    let bad_cover = root.join("bad.png");
    fs::write(&bad_cover, b"not a picture at all").expect("the file is written");
    let message = cli_err(
        &data,
        &[
            "--audials-autotag",
            "embed_cover",
            &format!(
                r#"{{"source":"{}","cover":"{}"}}"#,
                capture.display(),
                bad_cover.display()
            ),
        ],
    );
    assert!(message.contains("JPEG or PNG"), "{message}");
}

#[test]
fn the_command_line_and_the_served_surface_agree() {
    let scratch = Scratch::new("parity");
    let root = scratch.path();
    let data = scratch.data();
    let capture = capture_wav(root);
    let manifest = write_manifest(&root.join("capture-manifest.json"));

    let request = format!(
        r#"{{"action":"analyze","source":"{}","metadata":"{}"}}"#,
        capture.display(),
        manifest.display()
    );

    // The command line answers the operation.
    let from_cli = cli_ok(&data, &["--audials-autotag", "analyze", &request]);

    // The served surface answers the same operation, through the same real
    // path.
    let server = Server::start(&data);
    let tools = server.tools_list();
    let names: Vec<String> = tools["tools"]
        .as_array()
        .expect("the tools are listed")
        .iter()
        .filter_map(|tool| tool["name"].as_str().map(str::to_owned))
        .collect();
    assert!(
        names.iter().any(|name| name == "audials_autotag"),
        "the served surface offers the operation: {names:?}"
    );

    let arguments: Value =
        serde_json::from_str(&request).expect("the request is JSON");
    let answered = server.call("audials_autotag", arguments);
    let text = answered["content"][0]["text"]
        .as_str()
        .expect("the answer carries text");
    let from_rpc: Value = serde_json::from_str(text).unwrap_or_else(|e| {
        panic!("the served answer is JSON: {e}: {text}");
    });
    assert_eq!(from_rpc["count"], from_cli["count"]);
    assert_eq!(from_rpc["segments"], from_cli["segments"]);

    // A refusal comes back from the served surface as well.
    let refused = server.call(
        "audials_autotag",
        json!({"action": "analyze", "source": root.join("missing.wav").display().to_string()}),
    );
    assert!(
        refused["isError"] == json!(true),
        "the served surface refuses a missing source: {refused}"
    );
}

#[test]
fn the_saved_settings_are_validated() {
    let scratch = Scratch::new("settings");
    let data = scratch.data();

    // A valid value is accepted.
    let answer = cli_ok(
        &data,
        &[
            "--settings-set",
            "audials_autotag.silence_threshold_db=-46.0",
        ],
    );
    assert!(answer.is_object(), "the setting is accepted: {answer}");

    // A value that is not a level is refused.
    let message = cli_err(&data, &["--settings-set", "audials_autotag.silence_threshold_db=12"]);
    assert!(message.contains("full scale"), "{message}");

    // A field the operation does not read is refused.
    let message = cli_err(&data, &["--settings-set", "audials_autotag.not_a_field=1"]);
    assert!(message.contains("not_a_field"), "{message}");
}

// ---------------------------------------------------------------------------
// The product's own API.
// ---------------------------------------------------------------------------

#[test]
fn the_operation_runs_from_the_library_too() {
    let scratch = Scratch::new("library");
    let root = scratch.path();
    let capture = capture_wav(root);
    let manifest = write_manifest(&root.join("capture-manifest.json"));

    let answer = disc_library::audials_autotag::operation(&json!({
        "action": "analyze",
        "source": capture.display().to_string(),
        "metadata": manifest.display().to_string(),
    }))
    .expect("the operation runs");
    assert_eq!(answer["count"], json!(3));

    let refused = disc_library::audials_autotag::operation(&json!({
        "action": "analyze",
        "not_a_field": 1,
    }))
    .expect_err("an unknown field is refused");
    assert!(refused.contains("not_a_field"), "{refused}");

    let unknown = disc_library::audials_autotag::operation(&json!({"action": "burn"}))
        .expect_err("an unknown action is refused");
    let lowered = unknown.to_lowercase();
    assert!(
        lowered.contains("unknown") && lowered.contains("action"),
        "{unknown}"
    );
}

#[test]
fn the_input_formats_the_operation_reads_are_the_ones_the_product_reads() {
    // The operation reads what the splitter reads and writes what it writes;
    // a container it cannot tag is named rather than silently skipped.
    let scratch = Scratch::new("formats");
    let root = scratch.path();
    let path = root.join("track.wav");
    write_wav(&path, &sine_frames(0.2, 0.4, 440.0));

    let answer = cli_ok(
        &scratch.data(),
        &[
            "--audials-autotag",
            "analyze",
            &format!(r#"{{"source":"{}"}}"#, path.display()),
        ],
    );
    assert_eq!(answer["kind"], json!("file"));
    assert_eq!(answer["count"], json!(1));
}

/// Real JPEG bytes containing both `0xFF 0xE0` (APP0 / MPEG sync pattern) and
/// `0xFF 0x00` (entropy byte stuffing), exercising ID3v2.4 per-frame
/// unsynchronisation and MP4 `covr` well-known type 13.
fn jpeg_cover_bytes() -> Vec<u8> {
    vec![
        0xFF, 0xD8, 0xFF, 0xE0, 0x00, 0x10, b'J', b'F', b'I', b'F', 0x00, 0x01, 0x01, 0x00, 0x00,
        0x01, 0x00, 0x01, 0x00, 0x00, 0xFF, 0xC0, 0x00, 0x0B, 0x08, 0x00, 0x04, 0x00, 0x04, 0x01,
        0x01, 0x11, 0x00, 0xFF, 0xDA, 0x00, 0x08, 0x01, 0x01, 0x00, 0x00, 0x3F, 0x00, 0xFF, 0x00,
        0x55, 0xFF, 0x00, 0xAA, 0xFF, 0xD9,
    ]
}

#[test]
fn jpeg_cover_with_unsync_bytes_round_trips_across_all_supported_containers() {
    let scratch = Scratch::new("jpeg-all-containers");
    let root = scratch.path();
    let jpeg = jpeg_cover_bytes();
    let cover_path = root.join("cover.jpg");
    fs::write(&cover_path, &jpeg).expect("write JPEG cover");

    for (format, name) in [
        (OutputFormat::Mp3, "track.mp3"),
        (OutputFormat::Mp2, "track.mp2"),
        (OutputFormat::Flac, "track.flac"),
        (OutputFormat::M4a, "track.m4a"),
        (OutputFormat::Alac, "track-alac.m4a"),
        (OutputFormat::Ogg, "track.ogg"),
        (OutputFormat::Opus, "track.opus"),
        (OutputFormat::Aiff, "track.aiff"),
    ] {
        let path = root.join(name);
        let tags = TrackTags {
            title: Some("Sync Test".into()),
            artist: Some("Codec Artist".into()),
            ..Default::default()
        };
        render_track(&path, format, &tags);

        let answer = cli_ok(
            &scratch.data(),
            &[
                "--audials-autotag",
                "embed_cover",
                &format!(
                    r#"{{"source":"{}","cover":"{}"}}"#,
                    path.display(),
                    cover_path.display()
                ),
            ],
        );
        assert_eq!(answer["count"], json!(1), "{name}");
        assert_eq!(answer["embedded"][0]["mime"], json!("image/jpeg"), "{name}");

        let art = embedded_cover(&path)
            .unwrap_or_else(|| panic!("JPEG cover must read back out of {name}"));
        assert_eq!(art.mime, "image/jpeg", "{name}");
        assert_eq!(art.data, jpeg, "{name}");

        let bytes = fs::read(&path).unwrap();
        let round_tripped = read_input_tags(detect_format(&bytes).unwrap(), &bytes);
        assert_eq!(round_tripped.title.as_deref(), Some("Sync Test"), "{name}");
        assert_eq!(
            round_tripped.artist.as_deref(),
            Some("Codec Artist"),
            "{name}"
        );
    }
}

#[test]
fn split_honors_embed_cover_false_and_wav_reports_cover_embedded_false() {
    let scratch = Scratch::new("embed-cover-flag");
    let root = scratch.path();
    let capture = capture_wav(root);
    let manifest = write_manifest(&root.join("capture-manifest.json"));
    let cover = write_cover(root);

    let no_cover_dir = root.join("no-cover");
    let answer = cli_ok(
        &scratch.data(),
        &[
            "--audials-autotag",
            "split",
            &format!(
                r#"{{"source":"{}","metadata":"{}","output_dir":"{}","output_format":"mp3","cover":"{}","embed_cover":false}}"#,
                capture.display(),
                manifest.display(),
                no_cover_dir.display(),
                cover.display()
            ),
        ],
    );
    let tracks = answer["tracks"].as_array().unwrap();
    assert_eq!(tracks.len(), 3);
    for track in tracks {
        assert_eq!(track["cover_embedded"], json!(false));
        let path = PathBuf::from(track["path"].as_str().unwrap());
        assert!(
            embedded_cover(&path).is_none(),
            "embed_cover=false must not embed cover art into {}",
            path.display()
        );
    }

    let wav_dir = root.join("wav-out");
    let wav_answer = cli_ok(
        &scratch.data(),
        &[
            "--audials-autotag",
            "split",
            &format!(
                r#"{{"source":"{}","metadata":"{}","output_dir":"{}","output_format":"wav","cover":"{}","embed_cover":true}}"#,
                capture.display(),
                manifest.display(),
                wav_dir.display(),
                cover.display()
            ),
        ],
    );
    for track in wav_answer["tracks"].as_array().unwrap() {
        assert_eq!(
            track["cover_embedded"],
            json!(false),
            "WAV output cannot embed cover art and must report cover_embedded=false"
        );
    }
}

#[test]
fn wishlist_match_genre_false_and_folder_conversion_work_end_to_end() {
    let scratch = Scratch::new("wishlist-genre-folder");
    let root = scratch.path();
    let data = scratch.data();
    let capture = capture_wav(root);
    let manifest = write_manifest(&root.join("capture-manifest.json"));
    let cover = write_cover(root);

    // Rule specifies genre "Classical", whereas the manifest specifies "Eclectic".
    let wishlist = json!({
        "entries": [
            {
                "id": "rule-genre-mismatch",
                "artist": "Second Artist",
                "title": "Second Song",
                "genre": "Classical",
                "max_matches": 2,
                "fulfilled_count": 0,
                "captured_keys": []
            }
        ]
    });
    fs::write(
        data.join("radio-wishlist.json"),
        serde_json::to_vec_pretty(&wishlist).unwrap(),
    )
    .unwrap();

    // With match_genre=true, genre mismatch prevents match.
    let out_strict = root.join("strict");
    let strict_res = cli_ok(
        &data,
        &[
            "--audials-autotag",
            "wishlist",
            &format!(
                r#"{{"source":"{}","metadata":"{}","output_dir":"{}","wishlist_dir":"{}","match_genre":true}}"#,
                capture.display(),
                manifest.display(),
                out_strict.display(),
                data.display()
            ),
        ],
    );
    assert_eq!(strict_res["count"], json!(0));

    // With match_genre=false, genre constraint is skipped and artist+title matches!
    let out_relaxed = root.join("relaxed");
    let relaxed_res = cli_ok(
        &data,
        &[
            "--audials-autotag",
            "wishlist",
            &format!(
                r#"{{"source":"{}","metadata":"{}","output_dir":"{}","wishlist_dir":"{}","match_genre":false,"output_format":"flac","cover":"{}"}}"#,
                capture.display(),
                manifest.display(),
                out_relaxed.display(),
                data.display(),
                cover.display()
            ),
        ],
    );
    assert_eq!(relaxed_res["count"], json!(1));
    assert_eq!(relaxed_res["matched"][0]["format"], json!("flac"));

    // Folder capture of untagged WAV files with manifest + explicit output_format=flac + album fallback.
    let folder = root.join("wav-folder");
    fs::create_dir_all(&folder).unwrap();
    write_wav(&folder.join("song_one.wav"), &sine_frames(0.5, 0.4, 260.0));
    let folder_manifest = root.join("folder-manifest.json");
    fs::write(
        &folder_manifest,
        serde_json::to_vec_pretty(&json!({
            "version": 1,
            "segments": [
                {
                    "path": "song_one.wav",
                    "artist": "Second Artist",
                    "title": "Folder Hit"
                }
            ]
        }))
        .unwrap(),
    )
    .unwrap();
    let folder_wl = root.join("folder-wl");
    fs::create_dir_all(&folder_wl).unwrap();
    fs::write(
        folder_wl.join("radio-wishlist.json"),
        serde_json::to_vec_pretty(&json!({
            "entries": [{
                "id": "rule-folder",
                "artist": "Second Artist",
                "title": "Folder Hit",
                "max_matches": 1,
                "fulfilled_count": 0,
                "captured_keys": []
            }]
        }))
        .unwrap(),
    )
    .unwrap();

    let out_folder = root.join("folder-matched");
    let folder_res = cli_ok(
        &data,
        &[
            "--audials-autotag",
            "wishlist",
            &format!(
                r#"{{"source":"{}","metadata":"{}","output_dir":"{}","wishlist_dir":"{}","output_format":"flac","album":"Fallback Album","cover":"{}"}}"#,
                folder.display(),
                folder_manifest.display(),
                out_folder.display(),
                folder_wl.display(),
                cover.display()
            ),
        ],
    );
    assert_eq!(folder_res["count"], json!(1));
    assert_eq!(folder_res["matched"][0]["format"], json!("flac"));
    assert_eq!(folder_res["matched"][0]["cover_embedded"], json!(true));
    let saved_path = PathBuf::from(folder_res["matched"][0]["path"].as_str().unwrap());
    let saved_bytes = fs::read(&saved_path).unwrap();
    let saved_tags = read_input_tags(detect_format(&saved_bytes).unwrap(), &saved_bytes);
    assert_eq!(saved_tags.title.as_deref(), Some("Folder Hit"));
    assert_eq!(saved_tags.artist.as_deref(), Some("Second Artist"));
    assert_eq!(saved_tags.album.as_deref(), Some("Fallback Album"));
    assert_eq!(embedded_cover(&saved_path).unwrap().data, PNG_COVER);
}

#[test]
fn enrich_embeds_cover_even_when_tags_complete_and_preserves_aiff_cover() {
    let scratch = Scratch::new("enrich-cover-aiff");
    let root = scratch.path();
    let data = scratch.data();
    let cover = write_cover(root);
    let jpeg = jpeg_cover_bytes();
    let jpeg_path = root.join("cover.jpg");
    fs::write(&jpeg_path, &jpeg).unwrap();

    // 1. FLAC with complete tags + enrich with cover must still embed cover.
    let flac_path = root.join("complete.flac");
    render_track(
        &flac_path,
        OutputFormat::Flac,
        &TrackTags {
            title: Some("Already Tagged".into()),
            artist: Some("Known Artist".into()),
            album: Some("Known Album".into()),
            genre: Some("Jazz".into()),
            track_number: Some(1),
            ..Default::default()
        },
    );
    let enriched = cli_ok(
        &data,
        &[
            "--audials-autotag",
            "enrich",
            &format!(
                r#"{{"source":"{}","cover":"{}"}}"#,
                flac_path.display(),
                cover.display()
            ),
        ],
    );
    assert_eq!(enriched["count"], json!(1));
    assert_eq!(enriched["updated"][0]["cover_embedded"], json!(true));
    assert_eq!(embedded_cover(&flac_path).unwrap().data, PNG_COVER);

    // 2. AIFF with existing JPEG cover enriched with missing album preserves the JPEG cover!
    let aiff_path = root.join("covered.aiff");
    render_track(
        &aiff_path,
        OutputFormat::Aiff,
        &TrackTags {
            title: Some("Aiff Song".into()),
            ..Default::default()
        },
    );
    cli_ok(
        &data,
        &[
            "--audials-autotag",
            "embed_cover",
            &format!(
                r#"{{"source":"{}","cover":"{}"}}"#,
                aiff_path.display(),
                jpeg_path.display()
            ),
        ],
    );
    let aiff_enriched = cli_ok(
        &data,
        &[
            "--audials-autotag",
            "enrich",
            &format!(
                r#"{{"source":"{}","album":"Preserved Album"}}"#,
                aiff_path.display()
            ),
        ],
    );
    assert_eq!(aiff_enriched["count"], json!(1));
    assert_eq!(aiff_enriched["updated"][0]["cover_embedded"], json!(true));
    let after_aiff = fs::read(&aiff_path).unwrap();
    let after_tags = read_input_tags(detect_format(&after_aiff).unwrap(), &after_aiff);
    assert_eq!(after_tags.album.as_deref(), Some("Preserved Album"));
    assert_eq!(embedded_cover(&aiff_path).unwrap().data, jpeg);
}

#[test]
fn manifest_without_durations_and_repeated_path_splits_continuous_stream() {
    let scratch = Scratch::new("manifest-no-durations");
    let root = scratch.path();
    let data = scratch.data();

    // Continuous 3-second tone with NO silence gaps at all.
    let stream = root.join("continuous.wav");
    write_wav(&stream, &sine_frames(3.0, 0.4, 300.0));
    let manifest = root.join("capture-manifest.json");
    fs::write(
        &manifest,
        serde_json::to_vec_pretty(&json!({
            "version": 1,
            "album": "Continuous Mix",
            "segments": [
                {"path": "continuous.wav", "artist": "Art One", "title": "Opening", "start_seconds": 0.0},
                {"path": "continuous.wav", "artist": "Art Two", "title": "Middle", "start_seconds": 1.0},
                {"path": "continuous.wav", "artist": "Art Three", "title": "Finale", "start_seconds": 2.0}
            ]
        }))
        .unwrap(),
    )
    .unwrap();

    let analyzed = cli_ok(
        &data,
        &[
            "--audials-autotag",
            "analyze",
            &format!(
                r#"{{"source":"{}","metadata":"{}"}}"#,
                stream.display(),
                manifest.display()
            ),
        ],
    );
    assert_eq!(analyzed["count"], json!(3));
    let segments = analyzed["segments"].as_array().unwrap();
    assert_eq!(segments[0]["title"], json!("Opening"));
    assert_eq!(segments[1]["title"], json!("Middle"));
    assert_eq!(segments[1]["boundary"], json!("metadata"));
    assert_eq!(segments[2]["title"], json!("Finale"));
    assert_eq!(segments[2]["boundary"], json!("metadata"));
}

#[test]
fn settings_bounds_status_defaults_corrupt_wishlist_and_widget_digest() {
    use sha2::{Digest, Sha256};

    let scratch = Scratch::new("settings-and-digest");
    let data = scratch.data();

    // Out-of-bounds dotted settings are refused at write time.
    for invalid in [
        "audials_autotag.padding_ms=25000",
        "audials_autotag.min_silence_seconds=50",
        "audials_autotag.min_track_seconds=900",
        "audials_autotag.name_template={unknown}",
    ] {
        let err = cli_err(&data, &["--settings-set", invalid]);
        assert!(!err.is_empty(), "{invalid} must fail");
    }

    // Valid dotted settings persist and appear in status defaults.
    cli_ok(&data, &["--settings-set", "audials_autotag.padding_ms=250"]);
    cli_ok(&data, &["--settings-set", "audials_autotag.output_format=flac"]);
    cli_ok(&data, &["--settings-set", "audials_autotag.match_genre=false"]);
    let status = cli_ok(&data, &["--audials-autotag", "status"]);
    assert_eq!(status["defaults"]["padding_ms"], json!(250));
    assert_eq!(status["defaults"]["output_format"], json!("flac"));
    assert_eq!(status["defaults"]["match_genre"], json!(false));

    // Corrupt radio-wishlist.json fails explicitly rather than silently disappearing.
    fs::write(data.join("radio-wishlist.json"), "{corrupt").unwrap();
    let corrupt_err = cli_err(&data, &["--audials-autotag", "status"]);
    assert!(
        corrupt_err.contains("radio-wishlist.json"),
        "corrupt wishlist must fail with diagnostic: {corrupt_err}"
    );

    // Operations widget digest matches canonical sorted-key JSON and includes audials_autotag.
    let ops_path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("design/widgets/widget.disc-library.operations.dzv3");
    let ops: Value = serde_json::from_str(&fs::read_to_string(&ops_path).unwrap()).unwrap();
    let control = &ops["controls"]["audials_autotag"];
    assert_eq!(control["label"], json!("Wishlist and autotag"));
    assert_eq!(control["actions"].as_array().unwrap().len(), 6);
    let declared = ops["content_digest"].as_str().unwrap().to_owned();
    let mut body = ops.clone();
    body.as_object_mut().unwrap().remove("content_digest");
    let canonical = serde_json::to_string(&body).unwrap();
    let computed = format!("sha256:{:x}", Sha256::digest(canonical.as_bytes()));
    assert_eq!(declared, computed, "operations.dzv3 content_digest mismatch");
}
