//! The scopes and the delivery presets, end to end.
//!
//! The harness drives the built program the way a user drives it: the
//! command line measures a real picture and writes the scopes out, the
//! delivery command line publishes the presets and measures a delivery, the
//! settings command line reads the settings that name the scope and the
//! preset, and the served session answers the same questions over the
//! protocol.
//!
//! Nothing here stands in for the product. The picture is written with the
//! picture writer of the program and read back with the picture reader of
//! the program, the scopes are measured by the scope engine, and the served
//! session is the program's own `--serve` mode.

use std::fs;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};

use serde_json::{json, Value as V};

static SCRATCH_SEQ: AtomicU64 = AtomicU64::new(0);

/// A fresh data folder inside the target directory, named by a counter so
/// two runs never collide.
fn scratch(label: &str) -> PathBuf {
    let seq = SCRATCH_SEQ.fetch_add(1, Ordering::SeqCst);
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("target")
        .join("scopes-delivery-e2e-scratch")
        .join(format!("{label}-{}-{seq}", std::process::id()));
    fs::create_dir_all(&path).expect("the scratch folder is created");
    path
}

/// The settings file the program reads at start: line-based, and the tenth
/// line is the MCP switch.
fn seed_settings(data: &Path, dest: &Path) {
    let settings = format!(
        "{}\n1080\nfalse\nfalse\ntrue\nfalse\n\n\nfalse\ntrue\nfalse\nfalse\ncpu\nfalse\n\n",
        dest.display()
    );
    fs::write(data.join("settings"), settings).expect("the settings file is written");
}

// The product's own picture encoder, pulled in by path: the seeded source
// picture is written by the very code the product runs, without a second
// copy of it.
#[path = "../src/snapshot_png.rs"]
mod snapshot_png;

// The product's own pipeline engine, pulled in by path the same way: the
// seeded source program is packed with the very code the product runs, and
// the delivered files are read back with the product's own picture reader,
// without a second copy of either. Each submodule is declared with an
// explicit path: a module reached through a path attribute looks for its
// own submodules in the directory of the file it was loaded from, so the
// children are named by their full path here. The H.264 engine's own tests
// reach the overrides module, which is included beside them.
mod media_pipeline {
    #[path = "../../src/media_pipeline/ac3.rs"]
    pub mod ac3;
    #[path = "../../src/media_pipeline/compute.rs"]
    pub mod compute;
    #[path = "../../src/media_pipeline/h264.rs"]
    pub mod h264;
    #[path = "../../src/media_pipeline/h264_cabac.rs"]
    pub mod h264_cabac;
    #[path = "../../src/media_pipeline/h264_deblock.rs"]
    pub mod h264_deblock;
    #[path = "../../src/media_pipeline/metadata.rs"]
    pub mod metadata;
    #[path = "../../src/media_pipeline/mp4.rs"]
    pub mod mp4;
    #[path = "../../src/media_pipeline/mpeg2.rs"]
    pub mod mpeg2;
    #[path = "../../src/media_pipeline/types.rs"]
    pub mod types;
}
#[path = "../src/overrides.rs"]
mod overrides;

use media_pipeline::mpeg2::{generate_mpeg2_clip, Mpeg2ClipSpec, VideoAspect};
use media_pipeline::mp4::{read_tracks, AudioTrackSpec, Mp4Writer};
use media_pipeline::types::MemoryPolicy;

/// A picture of the given size, written with the picture writer of the
/// program. The picture carries a red ramp, a green ramp and a blue ramp, so
/// every scope of it holds something to measure.
fn picture(width: usize, height: usize) -> Vec<u8> {
    let mut pixels = vec![0u32; width * height];
    for y in 0..height {
        for x in 0..width {
            let red = (x * 255 / width.max(1)) as u32;
            let green = (y * 255 / height.max(1)) as u32;
            let blue = ((x + y) % 256) as u32;
            pixels[y * width + x] = (red << 16) | (green << 8) | blue;
        }
    }
    snapshot_png::encode(width, height, &pixels, &[])
}

/// The program, run with one data folder and one set of arguments.
fn run(data: &Path, args: &[&str]) -> (String, String, bool) {
    let out = Command::new(env!("CARGO_BIN_EXE_disc-library"))
        .args(args)
        .env("DISC_LIBRARY_DATA", data)
        .output()
        .expect("the program runs");
    (
        String::from_utf8_lossy(&out.stdout).to_string(),
        String::from_utf8_lossy(&out.stderr).to_string(),
        out.status.success(),
    )
}

/// The program, run with one data folder, one set of arguments and one
/// environment variable on top.
fn run_with(data: &Path, args: &[&str], name: &str, value: &str) -> (String, String, bool) {
    let out = Command::new(env!("CARGO_BIN_EXE_disc-library"))
        .args(args)
        .env("DISC_LIBRARY_DATA", data)
        .env(name, value)
        .output()
        .expect("the program runs");
    (
        String::from_utf8_lossy(&out.stdout).to_string(),
        String::from_utf8_lossy(&out.stderr).to_string(),
        out.status.success(),
    )
}

#[test]
fn the_command_line_measures_every_scope_of_a_picture() {
    let data = scratch("scopes-all");
    let movies = data.join("Movies");
    fs::create_dir_all(&movies).expect("the movie folder is made");
    seed_settings(&data, &movies);
    let source = movies.join("picture.png");
    fs::write(&source, picture(64, 48)).expect("the picture is written");
    let out = data.join("scopes");

    let (stdout, stderr, ok) = run(
        &data,
        &[
            "--scopes",
            source.to_str().unwrap(),
            "--kind",
            "all",
            "--out",
            out.to_str().unwrap(),
        ],
    );
    assert!(ok, "the scope command line succeeds: {stderr}");
    for kind in ["parade", "waveform", "vectorscope", "histogram"] {
        let file = out.join(format!("{kind}.png"));
        assert!(file.is_file(), "the {kind} scope is written");
        let bytes = fs::read(&file).expect("the scope is readable");
        assert_eq!(
            &bytes[..8],
            b"\x89PNG\r\n\x1a\n",
            "the {kind} scope is a picture"
        );
    }
    let report: V = serde_json::from_str(&stdout).expect("the report is JSON");
    assert_eq!(report["scopes"].as_array().expect("scopes").len(), 4);
    assert_eq!(report["picture"]["width"], json!(64));
    assert_eq!(report["picture"]["height"], json!(48));
    let parade = &report["scopes"][0];
    assert_eq!(parade["kind"], json!("parade"));
    assert_eq!(parade["image"], json!("parade.png"));
    assert_eq!(parade["width"], json!(640));
    assert_eq!(parade["height"], json!(360));
    // The picture carries a red ramp, so the red channel of the parade holds
    // the whole range of the picture.
    let red = &parade["statistics"]["channels"]["red"];
    assert_eq!(red["count"], json!(64 * 48));
    assert!(red["high"].as_u64().expect("a high") > 0, "the red channel is measured");
    assert!(red["low"].as_u64().expect("a low") < 65535, "the red channel is measured");
    assert!(out.join("scopes.json").is_file(), "the statistics are written");
    fs::remove_dir_all(&data).ok();
}

#[test]
fn the_command_line_measures_the_scope_the_settings_name() {
    let data = scratch("scopes-one");
    let movies = data.join("Movies");
    fs::create_dir_all(&movies).expect("the movie folder is made");
    seed_settings(&data, &movies);
    let source = movies.join("picture.png");
    fs::write(&source, picture(32, 32)).expect("the picture is written");
    let out = data.join("scopes");

    let (stdout, stderr, ok) = run(
        &data,
        &[
            "--scopes",
            source.to_str().unwrap(),
            "--kind",
            "histogram",
            "--out",
            out.to_str().unwrap(),
        ],
    );
    assert!(ok, "the scope command line succeeds: {stderr}");
    assert!(out.join("histogram.png").is_file(), "the histogram is written");
    assert!(!out.join("parade.png").exists(), "no other scope is written");
    let report: V = serde_json::from_str(&stdout).expect("the report is JSON");
    assert_eq!(report["scopes"].as_array().expect("scopes").len(), 1);
    assert_eq!(report["scopes"][0]["kind"], json!("histogram"));
    fs::remove_dir_all(&data).ok();
}

#[test]
fn the_command_line_measures_a_scope_of_the_size_it_is_asked_for() {
    let data = scratch("scopes-size");
    let movies = data.join("Movies");
    fs::create_dir_all(&movies).expect("the movie folder is made");
    seed_settings(&data, &movies);
    let source = movies.join("picture.png");
    fs::write(&source, picture(16, 16)).expect("the picture is written");
    let out = data.join("scopes");

    let (stdout, stderr, ok) = run(
        &data,
        &[
            "--scopes",
            source.to_str().unwrap(),
            "--kind",
            "vectorscope",
            "--width",
            "320",
            "--height",
            "240",
            "--cells",
            "16",
            "--out",
            out.to_str().unwrap(),
        ],
    );
    assert!(ok, "the scope command line succeeds: {stderr}");
    let report: V = serde_json::from_str(&stdout).expect("the report is JSON");
    assert_eq!(report["scopes"][0]["width"], json!(320));
    assert_eq!(report["scopes"][0]["height"], json!(240));
    assert_eq!(report["scopes"][0]["statistics"]["cells"], json!(16));
    fs::remove_dir_all(&data).ok();
}

#[test]
fn the_delivery_command_line_publishes_and_measures_the_presets() {
    let data = scratch("delivery-cli");

    let (stdout, stderr, ok) = run(&data, &["--delivery-presets", "list"]);
    assert!(ok, "the delivery list succeeds: {stderr}");
    let list: V = serde_json::from_str(&stdout).expect("the list is JSON");
    let presets = list["presets"].as_array().expect("presets");
    assert_eq!(presets.len(), 4, "the catalog carries the published presets");
    let web = presets
        .iter()
        .find(|p| p["id"] == json!("web-streaming"))
        .expect("the catalog carries the web streaming preset");
    assert_eq!(web["container"], json!("mp4"));
    assert_eq!(web["width"], json!(1920));
    // The file deliveries carry the MP4 shape and nothing else: no MOV and
    // no MXF sits in the published catalog.
    for preset in presets {
        if preset["target"] == json!("file") {
            assert_eq!(preset["container"], json!("mp4"), "a file delivery is an MP4");
        }
        let container = preset["container"].as_str().unwrap_or("");
        assert!(container != "mov" && container != "mxf", "no MOV or MXF is published");
    }

    let (stdout, stderr, ok) = run(
        &data,
        &["--delivery-presets", "estimate", "--preset", "web-streaming", "--duration", "60"],
    );
    assert!(ok, "the estimate succeeds: {stderr}");
    let estimate: V = serde_json::from_str(&stdout).expect("the estimate is JSON");
    assert_eq!(estimate["duration_seconds"], json!(60.0));
    let total = estimate["estimates"][0]["total_bytes"]
        .as_u64()
        .expect("a total size");
    assert!(total > 0, "the delivery has a size");
    // The estimate grows with the program it is taken over.
    let (longer, stderr, ok) = run(
        &data,
        &["--delivery-presets", "estimate", "--preset", "web-streaming", "--duration", "600"],
    );
    assert!(ok, "the longer estimate succeeds: {stderr}");
    let longer: V = serde_json::from_str(&longer).expect("the estimate is JSON");
    assert!(
        longer["estimates"][0]["total_bytes"].as_u64().expect("a total size") > total,
        "the longer program is a larger delivery"
    );

    let (stdout, stderr, ok) = run(
        &data,
        &["--delivery-presets", "check", "--preset", "optical-bluray", "--duration", "600"],
    );
    assert!(ok, "the check succeeds: {stderr}");
    let check: V = serde_json::from_str(&stdout).expect("the check is JSON");
    let checks = check["checks"][0]["checks"].as_array().expect("checks");
    assert!(!checks.is_empty(), "the check holds its checks");
    assert!(checks.iter().all(|c| c["field"].is_string()), "each check names a field");

    let file = data.join("presets.json");
    let (_stdout, stderr, ok) = run(
        &data,
        &[
            "--delivery-presets",
            "export",
            "--out",
            file.to_str().unwrap(),
        ],
    );
    assert!(ok, "the export succeeds: {stderr}");
    assert!(file.is_file(), "the catalog is written");
    let exported: V = serde_json::from_str(&fs::read_to_string(&file).expect("the file is read"))
        .expect("the catalog is JSON");
    assert!(
        exported["presets"].as_array().expect("presets").len() == presets.len(),
        "the written catalog holds every preset"
    );
    fs::remove_dir_all(&data).ok();
}

#[test]
fn the_settings_command_line_reads_the_scope_and_the_delivery_settings() {
    let data = scratch("settings-cli");
    seed_settings(&data, &data.join("Movies"));

    let (stdout, stderr, ok) = run(&data, &["--settings-get", "scope.kind"]);
    assert!(ok, "the setting is read: {stderr}");
    let value: V = serde_json::from_str(&stdout).expect("the setting is JSON");
    assert_eq!(value["key"], json!("scope.kind"));
    assert_eq!(value["value"], json!("waveform"));
    assert_eq!(value["origin"], json!("built-in default"));

    let (stdout, stderr, ok) = run(&data, &["--settings-get", "delivery.preset"]);
    assert!(ok, "the setting is read: {stderr}");
    let value: V = serde_json::from_str(&stdout).expect("the setting is JSON");
    assert_eq!(value["value"], json!("web-streaming"));

    let (stdout, stderr, ok) = run(&data, &["--settings-describe"]);
    assert!(ok, "the settings are described: {stderr}");
    let described: V = serde_json::from_str(&stdout).expect("the settings are JSON");
    let keys: Vec<&str> = described
        .as_array()
        .expect("the described settings are a list")
        .iter()
        .map(|s| s["key"].as_str().expect("a key"))
        .collect();
    for key in [
        "scope.kind",
        "scope.workers",
        "scope.cells",
        "scope.bins",
        "scope.width",
        "scope.height",
        "delivery.preset",
        "delivery.duration",
    ] {
        assert!(keys.contains(&key), "the settings name {key}");
    }
    fs::remove_dir_all(&data).ok();
}

#[test]
fn the_environment_outranks_the_configuration_file_and_the_file_outranks_the_built_in() {
    let data = scratch("settings-layers");
    seed_settings(&data, &data.join("Movies"));
    fs::write(
        data.join("scopes.txt"),
        "scope.kind=vectorscope\nscope.cells=32\n",
    )
    .expect("the configuration file is written");

    let (stdout, stderr, ok) = run(&data, &["--settings-get", "scope.kind"]);
    assert!(ok, "the setting is read: {stderr}");
    let value: V = serde_json::from_str(&stdout).expect("the setting is JSON");
    assert_eq!(value["value"], json!("vectorscope"));
    assert_eq!(value["origin"], json!("config file"));

    let (stdout, stderr, ok) = run_with(
        &data,
        &["--settings-get", "scope.kind"],
        "DISC_SCOPE_KIND",
        "waveform",
    );
    assert!(ok, "the setting is read: {stderr}");
    let value: V = serde_json::from_str(&stdout).expect("the setting is JSON");
    assert_eq!(value["value"], json!("waveform"));
    assert_eq!(value["origin"], json!("environment"));

    let (stdout, stderr, ok) = run_with(
        &data,
        &["--settings-get", "scope.kind"],
        "DISC_SCOPE_KIND",
        "histogram",
    );
    assert!(ok, "the setting is read: {stderr}");
    let value: V = serde_json::from_str(&stdout).expect("the setting is JSON");
    assert_eq!(value["value"], json!("histogram"));
    fs::remove_dir_all(&data).ok();
}

#[test]
fn the_command_line_setting_outranks_the_environment() {
    let data = scratch("settings-cli-layer");
    seed_settings(&data, &data.join("Movies"));
    let (stdout, stderr, ok) = run_with(
        &data,
        &["--settings-set", "scope.kind=waveform", "--settings-get", "scope.kind"],
        "DISC_SCOPE_KIND",
        "histogram",
    );
    assert!(ok, "the setting is read: {stderr}");
    // The command line names one run outright, so it keeps the value it was
    // given for the rest of that run.
    let value: V = serde_json::from_str(&stdout).expect("the setting is JSON");
    assert_eq!(value["value"], json!("waveform"));
    assert_eq!(value["origin"], json!("session"));
    fs::remove_dir_all(&data).ok();
}

/// One free loopback port, taken and released for the server to bind.
fn free_port() -> u16 {
    let listener = TcpListener::bind("127.0.0.1:0").expect("a free port is found");
    listener.local_addr().expect("the port is reported").port()
}

/// The spawned server, its address, its bearer key and its data folder.
struct Server {
    port: u16,
    key: String,
    child: Child,
}

impl Server {
    fn start(label: &str, data: &Path) -> Server {
        let port = free_port();
        let mut child = Command::new(env!("CARGO_BIN_EXE_disc-library"))
            .arg("--serve")
            .arg(port.to_string())
            .env("DISC_LIBRARY_DATA", data)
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
            panic!("the {label} server did not serve on loopback: {address:?} {err}");
        }
        let key = fs::read_to_string(data.join("harness-v2.key"))
            .expect("the bearer key exists once the server starts");
        Server {
            port,
            key: key.trim().to_string(),
            child,
        }
    }

    fn post(&self, body: &V) -> V {
        let mut stream =
            TcpStream::connect(("127.0.0.1", self.port)).expect("the server is reachable");
        stream
            .set_read_timeout(Some(std::time::Duration::from_secs(30)))
            .expect("the read timeout is set");
        let payload = body.to_string();
        let head = format!(
            "POST /mcp HTTP/1.1\r\nHost: 127.0.0.1:{}\r\nAuthorization: Bearer {}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
            self.port,
            self.key,
            payload.len()
        );
        stream.write_all(head.as_bytes()).expect("the request is sent");
        stream.write_all(payload.as_bytes()).expect("the body is sent");
        let mut raw = Vec::new();
        stream.read_to_end(&mut raw).expect("the response arrives");
        let split = raw
            .windows(4)
            .position(|w| w == b"\r\n\r\n")
            .expect("the response is a complete HTTP message");
        let head_text = String::from_utf8_lossy(&raw[..split]).to_string();
        let status = head_text
            .lines()
            .next()
            .and_then(|l| l.split_whitespace().nth(1))
            .and_then(|s| s.parse().ok())
            .unwrap_or(0);
        assert_eq!(status, 200, "the request is answered with 200");
        serde_json::from_slice(&raw[split + 4..]).expect("the answer is JSON")
    }

    fn call(&self, name: &str, args: V) -> V {
        let body = json!({
            "jsonrpc": "2.0",
            "id": 1,
            "method": "tools/call",
            "params": {"name": name, "arguments": args}
        });
        let value = self.post(&body);
        let result = value
            .get("result")
            .unwrap_or_else(|| panic!("the {name} call returns a result: {value}"))
            .clone();
        assert_ne!(
            result["isError"],
            json!(true),
            "the {name} call succeeds: {}",
            result["content"][0]["text"]
        );
        result["structuredContent"].clone()
    }
}

impl Drop for Server {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

#[test]
fn the_served_session_answers_the_scope_and_the_delivery_methods() {
    let data = scratch("serve-scopes");
    let movies = data.join("Movies");
    fs::create_dir_all(&movies).expect("the movie folder is made");
    seed_settings(&data, &movies);
    let source = movies.join("picture.png");
    fs::write(&source, picture(48, 32)).expect("the picture is written");
    let server = Server::start("serve-scopes", &data);

    let catalog = server.post(&json!({"jsonrpc":"2.0","id":1,"method":"tools/list"}));
    let names: Vec<&str> = catalog["result"]["tools"]
        .as_array()
        .expect("tools")
        .iter()
        .map(|t| t["name"].as_str().expect("a name"))
        .collect();
    for name in [
        "scopes.describe",
        "scopes.measure",
        "delivery_presets.list",
        "delivery_presets.estimate",
        "delivery_presets.check",
        "delivery_presets.export",
    ] {
        assert!(names.contains(&name), "the served catalog names {name}");
    }

    let described = server.call("scopes.describe", json!({}));
    assert_eq!(described["scopes"].as_array().expect("scopes").len(), 4);
    let setting = described["settings"]
        .as_array()
        .expect("settings")
        .iter()
        .find(|s| s["key"] == json!("scope.kind"))
        .expect("the scope kind is described")
        .clone();
    assert_eq!(setting["value"], json!("waveform"));

    let measured = server.call(
        "scopes.measure",
        json!({"file": source.to_str().unwrap(), "kind": "waveform"}),
    );
    assert_eq!(measured["scopes"][0]["kind"], json!("waveform"));
    assert_eq!(measured["picture"]["width"], json!(48));

    let presets = server.call("delivery_presets.list", json!({}));
    assert_eq!(
        presets["presets"].as_array().expect("presets").len(),
        4,
        "the session publishes the presets"
    );

    let estimate = server.call(
        "delivery_presets.estimate",
        json!({"preset": "web-streaming", "duration_seconds": 120}),
    );
    assert_eq!(estimate["duration_seconds"], json!(120.0));
    assert!(
        estimate["results"][0]["total_bytes"].as_u64().expect("a size") > 0,
        "the session measures the delivery"
    );

    let check = server.call(
        "delivery_presets.check",
        json!({"preset": "optical-dvd", "duration_seconds": 600}),
    );
    assert!(
        !check["results"][0]["checks"].as_array().expect("checks").is_empty(),
        "the session reads the verdict"
    );

    let exported = server.call(
        "delivery_presets.export",
        json!({"file": movies.join("presets.json").to_str().unwrap()}),
    );
    assert!(
        exported["written"].as_str().expect("a path").ends_with("presets.json"),
        "the session writes the catalog"
    );
    assert!(
        movies.join("presets.json").is_file(),
        "the catalog is written into the movie folder"
    );

    let setting = server.call("settings.get", json!({"key": "delivery.preset"}));
    assert_eq!(setting["value"], json!("web-streaming"));

    fs::remove_dir_all(&data).ok();
}

#[test]
fn the_served_session_refuses_a_path_outside_the_movie_folder() {
    let data = scratch("serve-refusal");
    let movies = data.join("Movies");
    fs::create_dir_all(&movies).expect("the movie folder is made");
    seed_settings(&data, &movies);
    let outside = data.join("outside.png");
    fs::write(&outside, picture(16, 16)).expect("the picture is written");
    let server = Server::start("serve-refusal", &data);

    let body = json!({
        "jsonrpc": "2.0",
        "id": 1,
        "method": "tools/call",
        "params": {
            "name": "scopes.measure",
            "arguments": {"file": outside.to_str().unwrap()}
        }
    });
    let value = server.post(&body);
    let result = value["result"].clone();
    assert_eq!(result["isError"], json!(true), "the outside path is refused");
    let text = result["content"][0]["text"].as_str().unwrap_or("");
    assert!(
        text.contains("outside the currently authorized movie folder"),
        "the refusal names the reason: {text}"
    );
    fs::remove_dir_all(&data).ok();
}

/// A pack header with no stuffing bytes.
fn pack_header() -> Vec<u8> {
    let mut out = vec![0x00, 0x00, 0x01, 0xBA];
    out.extend_from_slice(&[0x44, 0x00, 0x04, 0x00, 0x04, 0x01, 0x00, 0x00, 0x03]);
    out.extend_from_slice(&[0xF8, 0x00, 0x00]);
    out.push(0xF8);
    out
}

/// A packet carrying one elementary stream.
fn packet(code: u8, payload: &[u8]) -> Vec<u8> {
    let mut out = vec![0x00, 0x00, 0x01, code];
    let length = 3 + payload.len();
    out.extend_from_slice(&(length as u16).to_be_bytes());
    out.extend_from_slice(&[0x80, 0x80, 0x00]);
    out.extend_from_slice(payload);
    out
}

/// A program stream holding a short MPEG-2 clip and a Dolby Digital track,
/// packed with the very generators the product runs.
fn program_stream(pictures: u32, frames: usize) -> Vec<u8> {
    let clip = generate_mpeg2_clip(&Mpeg2ClipSpec {
        width: 160,
        height: 96,
        aspect: VideoAspect::Ratio16x9,
        frame_count: pictures,
        telecined: false,
        letterboxed: false,
        luma_level: 100,
    });
    let sound =
        media_pipeline::ac3::generate_ac3_stream(frames, media_pipeline::ac3::Ac3Role::Main);
    let mut out = pack_header();
    out.extend_from_slice(&packet(0xE0, &clip));
    out.extend_from_slice(&pack_header());
    out.extend_from_slice(&packet(0xC0, &sound));
    out
}

/// The delivery the command line makes: the source program is rendered by
/// the program's own engine, and the finished file is read back with the
/// product's own picture reader. The picture is the picture of the preset,
/// the soundtrack of the source is carried across, and the English track
/// comes first.
#[test]
fn the_delivery_command_line_delivers_a_real_mp4_and_reads_it_back() {
    let data = scratch("delivery-execute");
    let movies = data.join("Movies");
    fs::create_dir_all(&movies).expect("the movie folder is made");
    seed_settings(&data, &movies);
    let source = movies.join("source.mpg");
    fs::write(&source, program_stream(12, 15)).expect("the source program is written");
    let out = movies.join("delivered.mp4");

    let (stdout, stderr, ok) = run(
        &data,
        &[
            "--delivery-presets",
            "execute",
            "--source",
            source.to_str().unwrap(),
            "--out",
            out.to_str().unwrap(),
            "--preset",
            "web-streaming",
        ],
    );
    assert!(ok, "the delivery execute succeeds: {stderr}");
    let receipt: V = serde_json::from_str(&stdout).expect("the receipt is JSON");
    assert_eq!(receipt["ok"], json!(true));
    assert_eq!(receipt["preset"], json!("web-streaming"));
    assert_eq!(receipt["output"], json!(out.display().to_string()));
    assert!(out.is_file(), "the delivered file exists");

    // The delivered file is read back with the product's own picture
    // reader: the picture is H.264 at the height of the preset, and the
    // soundtrack of the source is carried across with the English track
    // first.
    let tracks = read_tracks(&out).expect("the delivered file is read");
    let video = tracks.iter().find(|t| t.is_video()).expect("a picture track");
    assert_eq!(video.codec, "avc1", "the picture is H.264");
    assert_eq!(video.height, 1080, "the picture is the height of the preset");
    assert!(!video.sizes.is_empty(), "the picture holds pictures");
    let sound: Vec<_> = tracks.iter().filter(|t| !t.is_video()).collect();
    assert_eq!(sound.len(), 1, "the soundtrack is carried across");
    assert_eq!(&sound[0].language, b"eng", "the English track comes first");
    assert_eq!(receipt["picture"]["height"], json!(1080));
    assert_eq!(receipt["sound"]["tracks"], json!(1));
    assert_eq!(receipt["sound"]["english_first"], json!(true));
    fs::remove_dir_all(&data).ok();
}

/// The delivery keeps every sound track of its source and places the
/// English one first. The source movie is written with the product's own
/// writer: two sound tracks, the French one added first, so the finished
/// file must hold both and lead with the English one.
#[test]
fn the_delivery_keeps_every_sound_track_with_the_english_one_first() {
    let data = scratch("delivery-multiaudio");
    let movies = data.join("Movies");
    fs::create_dir_all(&movies).expect("the movie folder is made");
    seed_settings(&data, &movies);

    let source = movies.join("two-sound-tracks.mp4");
    let topology =
        media_pipeline::compute::ComputeTopology::discover(MemoryPolicy::Standard, false);
    let (width, height) = (160usize, 96usize);
    // The baseline profile: the delivery reads the picture of a finished
    // movie back with the owned decoder, which reads the streams the owned
    // encoder writes at the baseline profile.
    let config = media_pipeline::h264::H264EncoderConfig {
        use_cabac: false,
        ..media_pipeline::h264::H264EncoderConfig::new(width, height, 25, 800)
    };
    let mut encoder = media_pipeline::h264::RealH264Encoder::with_config(config);
    let mut writer = Mp4Writer::create(
        &source,
        width as u32,
        height as u32,
        25,
        &media_pipeline::types::MediaTags::default(),
        &[],
    )
    .expect("the writer is created");
    writer.set_video_config(encoder.avcc_record());
    let french = writer.add_audio(AudioTrackSpec::ac3("French", *b"fre", 48_000, 2));
    let english = writer.add_audio(AudioTrackSpec::ac3("English", *b"eng", 48_000, 2));
    let luma = vec![100u8; width * height];
    let cb = vec![120u8; (width / 2) * (height / 2)];
    let cr = vec![140u8; (width / 2) * (height / 2)];
    let sound =
        media_pipeline::ac3::generate_ac3_stream(4, media_pipeline::ac3::Ac3Role::Main);
    for index in 0..4usize {
        let (sample, _) = encoder.encode_yuv420p(
            &topology,
            &luma,
            &cb,
            &cr,
            index as u64 * 40_000,
            index == 0,
        );
        writer
            .write_video_sample(&sample.avcc_sample, sample.keyframe)
            .expect("the picture is written");
        for track in [french, english] {
            writer.set_audio_frame_samples(track, 1536);
            writer
                .write_audio_sample(track, &sound[index * 768..(index + 1) * 768])
                .expect("the sound is written");
        }
    }
    writer.finish().expect("the writer is finished");

    let out = movies.join("delivered.mp4");
    let (stdout, stderr, ok) = run(
        &data,
        &[
            "--delivery-presets",
            "execute",
            "--source",
            source.to_str().unwrap(),
            "--out",
            out.to_str().unwrap(),
            "--preset",
            "mobile-playback",
        ],
    );
    assert!(ok, "the delivery execute succeeds: {stderr}");
    let receipt: V = serde_json::from_str(&stdout).expect("the receipt is JSON");
    assert_eq!(receipt["ok"], json!(true));
    assert_eq!(
        receipt["sound"]["tracks"],
        json!(2),
        "both sound tracks are kept"
    );
    assert_eq!(
        receipt["sound"]["english_first"],
        json!(true),
        "the English track comes first"
    );

    // The delivered file is read back with the product's own picture
    // reader: both sound tracks are there, the English one leads, and the
    // picture is at the height of the preset.
    let tracks = read_tracks(&out).expect("the delivered file is read");
    let video = tracks.iter().find(|t| t.is_video()).expect("a picture track");
    assert_eq!(video.codec, "avc1", "the picture is H.264");
    assert_eq!(video.height, 720, "the picture is the height of the preset");
    let sound: Vec<_> = tracks.iter().filter(|t| !t.is_video()).collect();
    assert_eq!(sound.len(), 2, "both sound tracks are kept");
    assert_eq!(&sound[0].language, b"eng", "the English track comes first");
    // The writer packs ISO 639-2 codes as the terminologic codes the movie
    // header requires, so the French bibliographic code "fre" comes back as
    // "fra". The track itself is kept.
    assert_eq!(&sound[1].language, b"fra", "the French track is kept");
    fs::remove_dir_all(&data).ok();
}
