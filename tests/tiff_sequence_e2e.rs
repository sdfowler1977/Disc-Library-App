//! End-to-end TIFF image-sequence export on real media.
//!
//! The fixture is a real uncompressed RGBA movie written by the product's own
//! encoder; the exports are driven through the command line and the served RPC
//! surface and read back with the product's own TIFF reader, so every picture
//! is proved to hold the pixels the source carried rather than merely reported
//! to have been written.

#![allow(dead_code)]

use std::fs;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Output, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

use serde_json::{json, Value};

use disc_library::media_pipeline::mkv::{MkvTrackKind, MkvTrackSpec, MkvWriter};
use disc_library::media_pipeline::mp4::{Mp4Brand, Mp4Writer};
use disc_library::media_pipeline::profile::Colour;
use disc_library::media_pipeline::types::MediaTags;
use disc_library::preview_media_io::{read_source_frame, FrameSelector};
use disc_library::tiff::{decode, SampleFormat};

const WIDTH: u32 = 16;
const HEIGHT: u32 = 12;
const FRAMES: usize = 6;
const FPS: u32 = 24;

/// The scratch root: inside this work tree, so nothing escapes the lane.
fn scratch_root() -> PathBuf {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("bloat/scratch/tiff-sequence-e2e");
    fs::create_dir_all(&root).expect("the scratch root exists");
    root
}

static COUNTER: AtomicU64 = AtomicU64::new(0);

/// One test's private folder inside the scratch root.
struct Scratch {
    root: PathBuf,
    data: PathBuf,
}

impl Scratch {
    fn new(tag: &str) -> Self {
        let stamp = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let serial = COUNTER.fetch_add(1, Ordering::SeqCst);
        let root = scratch_root().join(format!("{tag}-{}-{serial}-{stamp}", std::process::id()));
        fs::create_dir_all(&root).expect("the scratch folder is created");
        let data = root.join("data");
        fs::create_dir_all(&data).expect("the data folder is created");
        Scratch { root, data }
    }

    fn path(&self) -> &Path {
        &self.root
    }

    fn data(&self) -> &Path {
        &self.data
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.root);
    }
}

// ---------------------------------------------------------------------------
// The fixture: a real uncompressed RGBA movie.
// ---------------------------------------------------------------------------

/// The source colour of one sample, straight from the pattern the fixture is
/// built from, so the expectation never comes from the exporter under test.
fn source_channel(frame: usize, x: u32, y: u32, channel: usize) -> u16 {
    let x = x as usize;
    let y = y as usize;
    match channel {
        0 => (frame * 4096 + x * 257) as u16,
        1 => (frame * 8191 + y * 997) as u16,
        2 => (x * 131 + y * 313 + frame * 613) as u16,
        _ => ((x * 7 + y * 11 + frame * 17) * 997) as u16,
    }
}

/// Write a real uncompressed RGBA movie that carries an alpha channel.
///
/// The uncompressed format keeps every sample exactly, so a test that measures
/// a colour conversion measures the conversion and nothing else. The sample
/// carries the alpha sample first, which is what the `b64a` fourcc means.
fn write_source(path: &Path) {
    let mut writer =
        Mp4Writer::create(path, WIDTH, HEIGHT, FPS, &MediaTags::default(), &[])
            .expect("the writer starts");
    writer.set_brand(Mp4Brand::QuickTime);
    writer.set_video_codec(*b"b64a", [0; 4], Vec::new());
    for frame in 0..FRAMES {
        let mut sample = Vec::with_capacity(WIDTH as usize * HEIGHT as usize * 8);
        for y in 0..HEIGHT {
            for x in 0..WIDTH {
                for channel in [3, 0, 1, 2] {
                    sample.extend_from_slice(&source_channel(frame, x, y, channel).to_be_bytes());
                }
            }
        }
        writer
            .write_video_sample(&sample, true)
            .expect("the picture is written");
    }
    writer.finish().expect("the movie is closed");
}

/// The samples a reader must find in an eight-bit unsigned picture.
fn expected_eight_bit(frame: usize, alpha: bool) -> Vec<u8> {
    let mut samples = Vec::with_capacity(WIDTH as usize * HEIGHT as usize * 4);
    for y in 0..HEIGHT {
        for x in 0..WIDTH {
            for channel in 0..3 {
                samples.push(eight_bit(source_channel(frame, x, y, channel)));
            }
            samples.push(eight_bit(if alpha {
                source_channel(frame, x, y, 3)
            } else {
                65_535
            }));
        }
    }
    samples
}

/// The samples a reader must find in a sixteen-bit unsigned picture.
fn expected_sixteen_bit(frame: usize, alpha: bool) -> Vec<u8> {
    let mut samples = Vec::with_capacity(WIDTH as usize * HEIGHT as usize * 8);
    for y in 0..HEIGHT {
        for x in 0..WIDTH {
            for channel in 0..4 {
                let value = if channel == 3 && !alpha {
                    65_535
                } else {
                    source_channel(frame, x, y, channel)
                };
                samples.extend_from_slice(&value.to_le_bytes());
            }
        }
    }
    samples
}

/// Quantise one sixteen-bit channel to eight bits, the way the encoder does.
fn eight_bit(channel: u16) -> u8 {
    ((u32::from(channel) * 255 + 32_767) / 65_535) as u8
}

// ---------------------------------------------------------------------------
// Command line helpers.
// ---------------------------------------------------------------------------

fn command(data: &Path, args: &[&str]) -> Command {
    command_with_envs(data, args, &[])
}

/// The product command with extra environment variables. The memory-budget
/// environment is removed first so a host-level preference never leaks into
/// a test that does not name one, matching the sibling budget E2E.
fn command_with_envs(data: &Path, args: &[&str], envs: &[(&str, &str)]) -> Command {
    let mut command = Command::new(env!("CARGO_BIN_EXE_disc-library"));
    command.args(args).env("DISC_LIBRARY_DATA", data);
    command.env("XDG_DATA_HOME", data.join("xdg-data"));
    command.env("XDG_CONFIG_HOME", data.join("xdg-config"));
    command.env("XDG_CACHE_HOME", data.join("xdg-cache"));
    for name in [
        "DISC_LIBRARY_MEMORY_BUDGET_MODE",
        "DISC_LIBRARY_MEMORY_BUDGET_CEILING_BYTES",
        "DISC_LIBRARY_MEMORY_BUDGET_RESERVE_BYTES",
    ] {
        command.env_remove(name);
    }
    for (name, value) in envs {
        command.env(name, value);
    }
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
    cli_ok_with_envs(data, args, &[])
}

fn cli_ok_with_envs(data: &Path, args: &[&str], envs: &[(&str, &str)]) -> Value {
    let output = command_with_envs(data, args, envs)
        .output()
        .expect("the product binary runs");
    assert!(
        output.status.success(),
        "the command {args:?} succeeds: {}",
        combined(&output)
    );
    let text = String::from_utf8(output.stdout).expect("the answer is UTF-8");
    serde_json::from_str(text.trim())
        .unwrap_or_else(|e| panic!("the command {args:?} answers with JSON: {e}: {text}"))
}

fn cli_fails(data: &Path, args: &[&str]) -> String {
    cli_fails_with_envs(data, args, &[])
}

fn cli_fails_with_envs(data: &Path, args: &[&str], envs: &[(&str, &str)]) -> String {
    let output = command_with_envs(data, args, envs)
        .output()
        .expect("the product binary runs");
    assert!(
        !output.status.success(),
        "the command {args:?} must fail: {}",
        combined(&output)
    );
    combined(&output)
}

/// Run the operation through the command line.
fn export(data: &Path, request: Value) -> Value {
    export_with_envs(data, request, &[])
}

fn export_with_envs(data: &Path, request: Value, envs: &[(&str, &str)]) -> Value {
    let payload = request.to_string();
    cli_ok_with_envs(data, &["--tiff-sequence-export", &payload], envs)
}

/// Read one written picture back with the product's own reader.
fn read_back(path: &Path) -> disc_library::tiff::TiffPicture {
    let bytes = fs::read(path).unwrap_or_else(|e| panic!("{} reads: {e}", path.display()));
    decode(&bytes).unwrap_or_else(|e| panic!("{} decodes: {e}", path.display()))
}

// ---------------------------------------------------------------------------
// The served RPC surface.
// ---------------------------------------------------------------------------

fn free_port() -> u16 {
    let listener = TcpListener::bind("127.0.0.1:0").expect("a free port is found");
    listener.local_addr().expect("the port is reported").port()
}

/// The sixteen-line settings file the served product reads; line index 9 is
/// the MCP door and must be true before --serve will listen.
fn seed_settings(data: &Path) {
    fs::create_dir_all(data).expect("the data folder exists");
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
        Server::start_with_envs(data, &[])
    }

    /// Start the server with extra environment variables, so a served
    /// operation can be driven under a named memory budget.
    fn start_with_envs(data: &Path, envs: &[(&str, &str)]) -> Self {
        let port = free_port();
        seed_settings(data);
        let mut child = command_with_envs(data, &["--serve", &port.to_string()], envs)
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .expect("the server starts");
        let mut stdout = BufReader::new(child.stdout.take().expect("the server prints its address"));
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
            .set_read_timeout(Some(Duration::from_secs(180)))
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

    fn call(&self, name: &str, input: Value) -> Value {
        let (status, answer) = self.post(&json!({
            "jsonrpc": "2.0",
            "id": 1,
            "method": "tools/call",
            "params": {"name": name, "arguments": {"input": input}}
        }));
        assert_eq!(status, 200, "the call answers with a success status");
        answer
    }
}

impl Drop for Server {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

// ---------------------------------------------------------------------------
// The export itself.
// ---------------------------------------------------------------------------

#[test]
fn an_eight_bit_sequence_reads_back_pixel_for_pixel() {
    let scratch = Scratch::new("eight-bit");
    let source = scratch.path().join("source.mp4");
    write_source(&source);
    let data = scratch.data();

    let answer = export(
        &data,
        json!({
            "source": source.to_string_lossy(),
            "output": format!("{}/frame_%03d.tif", scratch.path().display()),
            "bits_per_sample": 8,
        }),
    );
    assert_eq!(answer["operation"], json!("tiff_sequence_export"));
    assert_eq!(answer["frames"], json!(FRAMES));
    assert_eq!(answer["width"], json!(WIDTH));
    assert_eq!(answer["height"], json!(HEIGHT));
    assert_eq!(answer["verified"], json!(true));
    assert_eq!(answer["alpha_written"], json!(true));
    assert_eq!(answer["files"].as_array().map(Vec::len), Some(FRAMES));

    for frame in 0..FRAMES {
        let path = scratch.path().join(format!("frame_{frame:03}.tif"));
        assert!(path.is_file(), "frame {frame} was written to {}", path.display());
        let picture = read_back(&path);
        assert_eq!(picture.width, WIDTH, "frame {frame} keeps its width");
        assert_eq!(picture.height, HEIGHT, "frame {frame} keeps its height");
        assert_eq!(picture.extra_samples_alpha, true, "frame {frame} carries an alpha sample");
        assert_eq!(picture.samples_per_pixel, 4);
        assert_eq!(picture.bits_per_sample, 8);
        assert_eq!(picture.compression, disc_library::tiff::Compression::None);
        assert_eq!(
            picture.samples,
            expected_eight_bit(frame, true),
            "frame {frame} holds the source pixels"
        );
    }
}

#[test]
fn the_container_controls_survive_a_read_back() {
    let scratch = Scratch::new("container");
    let source = scratch.path().join("source.mp4");
    write_source(&source);
    let data = scratch.data();

    let answer = export(
        &data,
        json!({
            "source": source.to_string_lossy(),
            "output": format!("{}/deep/%03d.tif", scratch.path().display()),
            "bits_per_sample": 16,
            "compression": "lzw",
            "compression_level": 9,
            "predictor": true,
            "planar": true,
            "big_tiff": true,
            "big_endian": true,
            "rows_per_strip": 4,
            "pixel_format": "rgba",
            "resolution_x": 300,
            "resolution_y": 300,
            "resolution_unit": 2,
        }),
    );
    assert_eq!(answer["frames"], json!(FRAMES));
    assert_eq!(answer["verified"], json!(true));
    assert_eq!(answer["compression"], json!("lzw"));
    assert_eq!(answer["predictor"], json!(true));
    assert_eq!(answer["planar"], json!(true));
    assert_eq!(answer["big_tiff"], json!(true));
    assert_eq!(answer["big_endian"], json!(true));
    assert_eq!(answer["rows_per_strip"], json!(4));
    assert_eq!(answer["bit_depth"], json!(16));
    assert_eq!(answer["total_bytes"].as_u64().unwrap_or(0) > 0, true);

    for frame in 0..FRAMES {
        let path = scratch.path().join("deep").join(format!("{frame:03}.tif"));
        let picture = read_back(&path);
        assert_eq!(picture.width, WIDTH, "frame {frame} keeps its width");
        assert_eq!(picture.height, HEIGHT, "frame {frame} keeps its height");
        assert_eq!(picture.extra_samples_alpha, true, "frame {frame} carries an alpha sample");
        assert_eq!(picture.big_tiff, true, "frame {frame} is a BigTIFF");
        assert_eq!(picture.planar, true, "frame {frame} stores separate planes");
        assert_eq!(picture.predictor, true, "frame {frame} carries the predictor tag");
        assert_eq!(picture.compression, disc_library::tiff::Compression::Lzw);
        assert_eq!(picture.bits_per_sample, 16);
        assert_eq!(
            picture.samples,
            expected_sixteen_bit(frame, true),
            "frame {frame} holds the source pixels after the predictor, the plane \
split, the strip split and the byte order"
        );
    }
}

#[test]
fn the_frame_range_selects_the_frames_it_names() {
    let scratch = Scratch::new("range");
    let source = scratch.path().join("source.mp4");
    write_source(&source);
    let data = scratch.data();

    let answer = export(
        &data,
        json!({
            "source": source.to_string_lossy(),
            "output": format!("{}/cut/%02d.tif", scratch.path().display()),
            "start": 1,
            "end": 5,
            "step": 2,
        }),
    );
    assert_eq!(answer["frames"], json!(2), "the range yields frames 1 and 3");
    let indices: Vec<u64> = answer["files"]
        .as_array()
        .expect("the receipt lists the files")
        .iter()
        .map(|file| file["index"].as_u64().expect("the index is a number"))
        .collect();
    assert_eq!(indices, vec![1, 3]);
    for &index in &indices {
        let path = scratch.path().join("cut").join(format!("{index:02}.tif"));
        let picture = read_back(&path);
        assert_eq!(
            picture.samples,
            expected_eight_bit(index as usize, true),
            "frame {index} holds its own source pixels"
        );
    }
    assert!(
        !scratch.path().join("cut").join("00.tif").exists(),
        "a frame outside the range is not written"
    );

    let ceiling = export(
        &data,
        json!({
            "source": source.to_string_lossy(),
            "output": format!("{}/cap/%02d.tif", scratch.path().display()),
            "count": 2,
            "overwrite": true,
        }),
    );
    assert_eq!(ceiling["frames"], json!(2), "the ceiling stops the run early");

    let from_the_end = export(
        &data,
        json!({
            "source": source.to_string_lossy(),
            "output": format!("{}/tail/%02d.tif", scratch.path().display()),
            "start": -2,
        }),
    );
    assert_eq!(from_the_end["frames"], json!(2), "a negative start counts back");
    let indices: Vec<u64> = from_the_end["files"]
        .as_array()
        .expect("the receipt lists the files")
        .iter()
        .map(|file| file["index"].as_u64().expect("the index is a number"))
        .collect();
    assert_eq!(indices, vec![4, 5]);
}

#[test]
fn a_directory_output_names_the_files_from_the_source_stem() {
    let scratch = Scratch::new("directory");
    let source = scratch.path().join("reel_a.mp4");
    write_source(&source);
    let data = scratch.data();

    let answer = export(
        &data,
        json!({
            "source": source.to_string_lossy(),
            "output": scratch.path().join("out").to_string_lossy(),
        }),
    );
    assert_eq!(answer["frames"], json!(FRAMES));
    for frame in 0..FRAMES {
        let path = scratch
            .path()
            .join("out")
            .join(format!("reel_a_{frame:05}.tif"));
        assert!(
            path.is_file(),
            "the directory form wrote {}",
            path.display()
        );
        let picture = read_back(&path);
        assert_eq!(
            picture.samples,
            expected_eight_bit(frame, true),
            "the directory form holds the source pixels"
        );
    }
}

#[test]
fn a_time_range_selects_by_presentation_time() {
    let scratch = Scratch::new("time-range");
    let source = scratch.path().join("source.mp4");
    write_source(&source);
    let data = scratch.data();

    // 24 fps: frame 2 starts at 83 ms, frame 4 at 166 ms and frame 5 at 208 ms.
    let answer = export(
        &data,
        json!({
            "source": source.to_string_lossy(),
            "output": format!("{}/win/%02d.tif", scratch.path().display()),
            "start_time_ms": 80,
            "end_time_ms": 170,
        }),
    );
    assert_eq!(answer["frames"], json!(3), "frames 2, 3 and 4 sit inside");
    let indices: Vec<u64> = answer["files"]
        .as_array()
        .expect("the receipt lists the files")
        .iter()
        .map(|file| file["index"].as_u64().expect("the index is a number"))
        .collect();
    assert_eq!(indices, vec![2, 3, 4]);

    let whole = export(
        &data,
        json!({
            "source": source.to_string_lossy(),
            "output": format!("{}/all/%02d.tif", scratch.path().display()),
            "start_time_ms": 0,
            "end_time_ms": 10_000,
        }),
    );
    assert_eq!(whole["frames"], json!(FRAMES), "the whole clip sits inside");

    let past_the_end = cli_fails(
        &data,
        &[
            "--tiff-sequence-export",
            &json!({
                "source": source.to_string_lossy(),
                "output": format!("{}/none/%02d.tif", scratch.path().display()),
                "start_time_ms": 5000,
                "end_time_ms": 6000,
            })
            .to_string(),
        ],
    );
    assert!(
        past_the_end.contains("holds no frames"),
        "a range past the last frame selects nothing: {past_the_end}"
    );
}

#[test]
fn the_operation_refuses_a_field_and_a_value_it_does_not_know() {
    let scratch = Scratch::new("refusals");
    let source = scratch.path().join("source.mp4");
    write_source(&source);
    let data = scratch.data();
    let source_text = source.to_string_lossy().to_string();

    let refusal = cli_fails(
        &data,
        &["--tiff-sequence-export", &json!({"source": source_text, "colour": "red"}).to_string()],
    );
    assert!(refusal.contains("colour"), "{refusal}");

    let refusal = cli_fails(
        &data,
        &[
            "--tiff-sequence-export",
            &json!({"source": source_text, "output": "d", "bits_per_sample": 10}).to_string(),
        ],
    );
    assert!(refusal.contains("bits_per_sample"), "{refusal}");

    let refusal = cli_fails(
        &data,
        &["--tiff-sequence-export", &json!({"output": "d"}).to_string()],
    );
    assert!(refusal.contains("source"), "{refusal}");

    let refusal = cli_fails(
        &data,
        &[
            "--tiff-sequence-export",
            &json!({
                "source": format!("{}/absent.mp4", scratch.path().display()),
                "output": format!("{}/none/%02d.tif", scratch.path().display()),
            })
            .to_string(),
        ],
    );
    assert!(refusal.contains("absent.mp4"), "{refusal}");
}

#[test]
fn an_existing_file_is_refused_until_overwrite_is_named() {
    let scratch = Scratch::new("overwrite");
    let source = scratch.path().join("source.mp4");
    write_source(&source);
    let data = scratch.data();
    let template = format!("{}/one/%02d.tif", scratch.path().display());

    export(
        &data,
        json!({"source": source.to_string_lossy(), "output": template, "count": 1}),
    );
    let refusal = cli_fails(
        &data,
        &[
            "--tiff-sequence-export",
            &json!({
                "source": source.to_string_lossy(),
                "output": template,
                "count": 1,
            })
            .to_string(),
        ],
    );
    assert!(refusal.contains("already exists"), "{refusal}");

    let replaced = export(
        &data,
        json!({
            "source": source.to_string_lossy(),
            "output": template,
            "count": 1,
            "overwrite": true,
        }),
    );
    assert_eq!(replaced["frames"], json!(1), "overwrite replaces the file");
}

#[test]
fn the_workers_never_oversubscribe_the_measured_topology() {
    let scratch = Scratch::new("workers");
    let source = scratch.path().join("source.mp4");
    write_source(&source);
    let data = scratch.data();

    let measured = std::thread::available_parallelism()
        .map(usize::from)
        .unwrap_or(1)
        .max(1);
    let answer = export(
        &data,
        json!({
            "source": source.to_string_lossy(),
            "output": format!("{}/wide/%02d.tif", scratch.path().display()),
            "workers": 512,
        }),
    );
    let workers = answer["workers"].as_u64().expect("the receipt names the workers");
    assert!(
        workers <= measured as u64,
        "the export used {workers} workers on a {measured}-core host"
    );
    assert!(workers >= 1, "the export used no worker at all");
    assert_eq!(answer["frames"], json!(FRAMES));
    for frame in 0..FRAMES {
        let path = scratch.path().join("wide").join(format!("{frame:02}.tif"));
        assert_eq!(
            read_back(&path).samples,
            expected_eight_bit(frame, true),
            "frame {frame} holds the source pixels with many workers"
        );
    }
}

#[test]
fn the_operation_is_served_over_rpc() {
    let scratch = Scratch::new("served");
    let source = scratch.path().join("source.mp4");
    write_source(&source);
    let data = scratch.data();
    let server = Server::start(data);

    let listed = server.post(&json!({
        "jsonrpc": "2.0",
        "id": 1,
        "method": "tools/list",
        "params": {}
    }));
    assert_eq!(listed.0, 200);
    let tools = listed
        .1
        .get("result")
        .and_then(|result| result.get("tools"))
        .and_then(Value::as_array)
        .cloned()
        .unwrap_or_default();
    let served = tools
        .iter()
        .any(|tool| tool["name"] == json!("tiff_sequence_export"));
    assert!(served, "the served catalog holds the operation");

    let answer = server.call(
        "tiff_sequence_export",
        json!({
            "source": source.to_string_lossy(),
            "output": format!("{}/rpc/%02d.tif", scratch.path().display()),
            "bits_per_sample": 16,
            "compression": "deflate",
            "compression_level": 6,
        }),
    );
    let text = answer
        .get("result")
        .and_then(|result| result.get("content"))
        .and_then(Value::as_array)
        .and_then(|content| content.first())
        .and_then(|item| item.get("text"))
        .and_then(Value::as_str)
        .unwrap_or_default()
        .to_string();
    let receipt: Value = serde_json::from_str(&text)
        .unwrap_or_else(|e| panic!("the served answer is a receipt: {e}: {text}"));
    assert_eq!(receipt["operation"], json!("tiff_sequence_export"));
    assert_eq!(receipt["frames"], json!(FRAMES));
    assert_eq!(receipt["verified"], json!(true));
    assert_eq!(receipt["compression"], json!("deflate"));
    assert_eq!(receipt["bit_depth"], json!(16));
    for frame in 0..FRAMES {
        let path = scratch.path().join("rpc").join(format!("{frame:02}.tif"));
        let picture = read_back(&path);
        assert_eq!(
            picture.samples,
            expected_sixteen_bit(frame, true),
            "the served export holds the source pixels"
        );
    }
}

// ---------------------------------------------------------------------------
// Regression tests on real media for every audited finding.
// ---------------------------------------------------------------------------

/// Write a real 16-bit RGBA movie whose pixels explicitly span black (0),
/// mid-gray (32768), and white (65535) alongside gradients.
fn write_tonal_source(path: &Path) {
    let mut writer =
        Mp4Writer::create(path, WIDTH, HEIGHT, FPS, &MediaTags::default(), &[])
            .expect("the writer starts");
    writer.set_brand(Mp4Brand::QuickTime);
    writer.set_video_codec(*b"b64a", [0; 4], Vec::new());
    let mut sample = Vec::with_capacity(WIDTH as usize * HEIGHT as usize * 8);
    for y in 0..HEIGHT {
        for x in 0..WIDTH {
            let (r, g, b, a) = match (x, y) {
                (0, 0) => (0u16, 0u16, 0u16, 65_535u16),
                (1, 0) => (32_768u16, 32_768u16, 32_768u16, 65_535u16),
                (2, 0) => (65_535u16, 65_535u16, 65_535u16, 65_535u16),
                _ => (
                    source_channel(0, x, y, 0),
                    source_channel(0, x, y, 1),
                    source_channel(0, x, y, 2),
                    source_channel(0, x, y, 3),
                ),
            };
            for channel in [a, r, g, b] {
                sample.extend_from_slice(&channel.to_be_bytes());
            }
        }
    }
    writer
        .write_video_sample(&sample, true)
        .expect("the picture is written");
    writer.finish().expect("the movie is closed");
}

/// Write a real variable-frame-rate Matroska movie (`V_UNCOMPRESSED` RGB24)
/// whose six frames carry distinct solid colours at explicit non-uniform
/// presentation timestamps in milliseconds.
fn write_vfr_mkv_source(path: &Path, timestamps_ms: &[u64]) {
    let track = MkvTrackSpec {
        track_number: 1,
        codec_id: "V_UNCOMPRESSED".to_owned(),
        codec_private: Vec::new(),
        language: *b"und",
        name: "vfr-video".to_owned(),
        default_track: true,
        kind: MkvTrackKind::Video {
            width: WIDTH,
            height: HEIGHT,
            default_duration_ns: 41_666_667, // nominal 24 fps
            colour: Colour::default(),
            bits_per_channel: 8,
        },
    };
    let mut writer =
        MkvWriter::create(path, "VFR TIFF Regression Fixture", &[track]).expect("mkv opens");
    for (idx, &pts_ms) in timestamps_ms.iter().enumerate() {
        let mut rgb = Vec::with_capacity(WIDTH as usize * HEIGHT as usize * 3);
        let r = ((idx as u8).wrapping_mul(40)).wrapping_add(10);
        let g = ((idx as u8).wrapping_mul(30)).wrapping_add(20);
        let b = ((idx as u8).wrapping_mul(25)).wrapping_add(30);
        for _ in 0..(WIDTH * HEIGHT) {
            rgb.push(r);
            rgb.push(g);
            rgb.push(b);
        }
        writer
            .write_block(1, pts_ms, true, &rgb)
            .expect("vfr block writes");
    }
    writer.finish(None).expect("mkv finishes");
}

#[test]
fn signed_samples_preserve_tonal_values_and_sample_format_tag() {
    let scratch = Scratch::new("signed-samples");
    let source = scratch.path().join("tonal.mp4");
    write_tonal_source(&source);
    let data = scratch.data();

    for bits in [8u16, 16, 32, 64] {
        let out = scratch.path().join(format!("signed_{bits}_%02d.tif"));
        let answer = export(
            data,
            json!({
                "source": source.to_string_lossy(),
                "output": out.to_string_lossy(),
                "bits_per_sample": bits,
                "sample_format": "signed",
                "pixel_format": "gray",
            }),
        );
        assert_eq!(answer["verified"], json!(true));
        assert_eq!(answer["sample_format"], json!("signed"));
        assert_eq!(answer["bit_depth"], json!(bits));

        let path = scratch.path().join(format!("signed_{bits}_00.tif"));
        let picture = read_back(&path);
        assert_eq!(picture.sample_format, SampleFormat::Signed);
        assert_eq!(picture.bits_per_sample, bits);

        match bits {
            8 => {
                assert_eq!(picture.samples[0] as i8, i8::MIN, "8-bit signed black is -128");
                assert_eq!(picture.samples[1] as i8, 0i8, "8-bit signed mid-gray is 0");
                assert_eq!(picture.samples[2] as i8, i8::MAX, "8-bit signed white is +127");
            }
            16 => {
                assert_eq!(
                    i16::from_le_bytes(picture.samples[0..2].try_into().unwrap()),
                    i16::MIN
                );
                assert_eq!(
                    i16::from_le_bytes(picture.samples[2..4].try_into().unwrap()),
                    0i16
                );
                assert_eq!(
                    i16::from_le_bytes(picture.samples[4..6].try_into().unwrap()),
                    i16::MAX
                );
            }
            32 => {
                assert_eq!(
                    i32::from_le_bytes(picture.samples[0..4].try_into().unwrap()),
                    i32::MIN
                );
                assert_eq!(
                    i32::from_le_bytes(picture.samples[8..12].try_into().unwrap()),
                    i32::MAX
                );
            }
            64 => {
                assert_eq!(
                    i64::from_le_bytes(picture.samples[0..8].try_into().unwrap()),
                    i64::MIN
                );
                assert_eq!(
                    i64::from_le_bytes(picture.samples[16..24].try_into().unwrap()),
                    i64::MAX
                );
            }
            _ => unreachable!(),
        }

        // Both tiff::decode::to_rgba16 and preview_media_io::read_source_frame
        // must recover black=0 and white=65535 without sign inversion.
        let rgba16 = picture.to_rgba16().expect("converts to rgba16");
        assert_eq!(rgba16[0], 0, "{bits}-bit signed black");
        assert_eq!(rgba16[8], 65_535, "{bits}-bit signed white");

        let preview = read_source_frame(&path, &FrameSelector::default(), 0)
            .expect("preview reader reads signed TIFF");
        assert_eq!(preview.rgba16[0], 0, "{bits}-bit preview black");
        assert_eq!(preview.rgba16[8], 65_535, "{bits}-bit preview white");
    }
}

#[test]
fn declared_bit_depths_pack_1bit_and_encode_64bit_int_and_float_accurately() {
    let scratch = Scratch::new("bit-depths");
    let source = scratch.path().join("tonal.mp4");
    write_tonal_source(&source);
    let data = scratch.data();

    // 1-bit unsigned Gray: must be packed 8 samples/byte (16/8 = 2 bytes/row => 24 bytes total).
    let out1 = scratch.path().join("onebit_%02d.tif");
    let answer1 = export(
        data,
        json!({
            "source": source.to_string_lossy(),
            "output": out1.to_string_lossy(),
            "bits_per_sample": 1,
            "sample_format": "unsigned",
            "pixel_format": "gray",
        }),
    );
    assert_eq!(answer1["verified"], json!(true));
    assert_eq!(answer1["bit_depth"], json!(1));
    let pic1 = read_back(&scratch.path().join("onebit_00.tif"));
    assert_eq!(pic1.bits_per_sample, 1);
    assert_eq!(pic1.samples.len(), (HEIGHT as usize) * (WIDTH as usize).div_ceil(8));
    // Pixel (0,0)=black(0), (1,0)=mid 32768(1), (2,0)=white(1) -> MSB bits 0,1,1...
    assert_eq!((pic1.samples[0] >> 7) & 1, 0, "1-bit black is bit 0");
    assert_eq!((pic1.samples[0] >> 6) & 1, 1, "1-bit mid 32768 is bit 1");
    assert_eq!((pic1.samples[0] >> 5) & 1, 1, "1-bit white is bit 1");
    let rgba1 = pic1.to_rgba16().unwrap();
    assert_eq!(rgba1[0], 0);
    assert_eq!(rgba1[8], 65_535);

    // 64-bit unsigned: white must be u64::MAX, not u32::MAX.
    let out64u = scratch.path().join("u64_%02d.tif");
    export(
        data,
        json!({
            "source": source.to_string_lossy(),
            "output": out64u.to_string_lossy(),
            "bits_per_sample": 64,
            "sample_format": "unsigned",
            "pixel_format": "gray",
        }),
    );
    let pic64u = read_back(&scratch.path().join("u64_00.tif"));
    assert_eq!(u64::from_le_bytes(pic64u.samples[0..8].try_into().unwrap()), 0);
    assert_eq!(
        u64::from_le_bytes(pic64u.samples[16..24].try_into().unwrap()),
        u64::MAX
    );

    // 16-bit, 32-bit, and 64-bit IEEE 754 float (including Deflate + Predictor=3).
    for bits in [16u16, 32, 64] {
        let out = scratch.path().join(format!("float_{bits}_%02d.tif"));
        let answer = export(
            data,
            json!({
                "source": source.to_string_lossy(),
                "output": out.to_string_lossy(),
                "bits_per_sample": bits,
                "sample_format": "float",
                "pixel_format": "gray",
                "compression": "deflate",
                "predictor": true,
            }),
        );
        assert_eq!(answer["verified"], json!(true));
        assert_eq!(answer["predictor"], json!(true));
        assert_eq!(answer["predictor_tag"], json!(3));

        let path = scratch.path().join(format!("float_{bits}_00.tif"));
        let pic = read_back(&path);
        assert_eq!(pic.sample_format, SampleFormat::Float);
        assert_eq!(pic.bits_per_sample, bits);
        assert_eq!(pic.predictor_tag, 3);
        match bits {
            16 => {
                assert_eq!(u16::from_le_bytes(pic.samples[0..2].try_into().unwrap()), 0x0000);
                assert_eq!(u16::from_le_bytes(pic.samples[4..6].try_into().unwrap()), 0x3C00);
            }
            32 => {
                assert_eq!(f32::from_le_bytes(pic.samples[0..4].try_into().unwrap()), 0.0);
                assert_eq!(f32::from_le_bytes(pic.samples[8..12].try_into().unwrap()), 1.0);
            }
            64 => {
                assert_eq!(f64::from_le_bytes(pic.samples[0..8].try_into().unwrap()), 0.0);
                assert_eq!(f64::from_le_bytes(pic.samples[16..24].try_into().unwrap()), 1.0);
            }
            _ => unreachable!(),
        }
        let rgba16 = pic.to_rgba16().unwrap();
        assert_eq!(rgba16[0], 0);
        assert_eq!(rgba16[8], 65_535);
    }

    // Unsupported layouts and truncating bit-depth values must be refused.
    for bad in [
        json!({"source": source.to_string_lossy(), "output": scratch.path().join("bad1").to_string_lossy(), "bits_per_sample": 1, "sample_format": "signed"}),
        json!({"source": source.to_string_lossy(), "output": scratch.path().join("bad2").to_string_lossy(), "bits_per_sample": 1, "sample_format": "float"}),
        json!({"source": source.to_string_lossy(), "output": scratch.path().join("bad3").to_string_lossy(), "bits_per_sample": 8, "sample_format": "float"}),
        json!({"source": source.to_string_lossy(), "output": scratch.path().join("bad4").to_string_lossy(), "bits_per_sample": 65544}),
    ] {
        let err = cli_fails(data, &["--tiff-sequence-export", &bad.to_string()]);
        assert!(!err.is_empty(), "refused {bad}");
    }
}

#[test]
fn vfr_timestamps_drive_time_range_selection_and_receipt() {
    let scratch = Scratch::new("vfr-timestamps");
    let source = scratch.path().join("vfr.mkv");
    let vfr_ms = [0u64, 20, 50, 400, 410, 900];
    write_vfr_mkv_source(&source, &vfr_ms);
    let data = scratch.data();

    // Nominal 24 fps would put frame 3 at 125 ms and frame 4 at 166 ms, so a
    // nominal-rate calculation would return 0 frames for [350, 500]. Real VFR
    // presentation timestamps must select frames 3 (400 ms) and 4 (410 ms).
    let answer = export(
        data,
        json!({
            "source": source.to_string_lossy(),
            "output": format!("{}/vfr_win/%02d.tif", scratch.path().display()),
            "start_time_ms": 350,
            "end_time_ms": 500,
        }),
    );
    assert_eq!(answer["frames"], json!(2));
    let files = answer["files"].as_array().expect("files array");
    assert_eq!(files[0]["index"], json!(3));
    assert_eq!(files[0]["time_ms"], json!(400));
    assert_eq!(files[1]["index"], json!(4));
    assert_eq!(files[1]["time_ms"], json!(410));

    // Confirm the exported TIFF pixels actually came from frames 3 and 4.
    let f3 = read_back(&scratch.path().join("vfr_win/03.tif"));
    assert_eq!(&f3.samples[0..3], &[130, 110, 105]);
    let f4 = read_back(&scratch.path().join("vfr_win/04.tif"));
    assert_eq!(&f4.samples[0..3], &[170, 140, 130]);

    // Exporting the full VFR clip preserves every presentation timestamp.
    let all = export(
        data,
        json!({
            "source": source.to_string_lossy(),
            "output": format!("{}/vfr_all/%02d.tif", scratch.path().display()),
        }),
    );
    let recorded_times: Vec<u64> = all["files"]
        .as_array()
        .expect("files array")
        .iter()
        .map(|entry| entry["time_ms"].as_u64().expect("time_ms"))
        .collect();
    assert_eq!(recorded_times, vfr_ms);
}

#[test]
fn step_and_field_overflow_are_handled_without_wrapping_or_hanging() {
    let scratch = Scratch::new("overflow");
    let source = scratch.path().join("source.mp4");
    write_source(&source);
    let data = scratch.data();

    // step = i64::MAX + 1 must not cast to negative or hang; from start=0 it
    // selects frame 0 and exits cleanly.
    let large_step = export(
        data,
        json!({
            "source": source.to_string_lossy(),
            "output": format!("{}/large_step/%02d.tif", scratch.path().display()),
            "start": 0,
            "step": (i64::MAX as u64) + 1,
        }),
    );
    assert_eq!(large_step["frames"], json!(1));
    assert_eq!(large_step["files"][0]["index"], json!(0));

    // start=1 + step=u64::MAX overflows u64 and must be refused cleanly.
    let err = cli_fails(
        data,
        &[
            "--tiff-sequence-export",
            &json!({
                "source": source.to_string_lossy(),
                "output": format!("{}/overflow_step/%02d.tif", scratch.path().display()),
                "start": 1,
                "step": u64::MAX,
            })
            .to_string(),
        ],
    );
    assert!(err.contains("overflow"), "{err}");
    assert!(!scratch.path().join("overflow_step/01.tif").exists());

    // rows_per_strip > u32::MAX must be refused instead of wrapping to 0.
    let err = cli_fails(
        data,
        &[
            "--tiff-sequence-export",
            &json!({
                "source": source.to_string_lossy(),
                "output": format!("{}/overflow_rows/%02d.tif", scratch.path().display()),
                "rows_per_strip": (u32::MAX as u64) + 1,
            })
            .to_string(),
        ],
    );
    assert!(err.contains("overflow"), "{err}");
}

#[test]
fn resolution_units_match_tiff_tag_296() {
    let scratch = Scratch::new("resolution-units");
    let source = scratch.path().join("tonal.mp4");
    write_tonal_source(&source);
    let data = scratch.data();

    // Default unit when resolution is set is 2 (inches per TIFF 6.0).
    let def = export(
        data,
        json!({
            "source": source.to_string_lossy(),
            "output": format!("{}/def_%02d.tif", scratch.path().display()),
            "resolution_x": 300.0,
            "resolution_y": 300.0,
        }),
    );
    assert_eq!(def["resolution_unit"], json!(2));
    assert_eq!(read_back(&scratch.path().join("def_00.tif")).resolution_unit, Some(2));

    // Explicit units 1 (none), 2 (inches), and 3 (centimetres).
    for unit in [1u16, 2, 3] {
        let answer = export(
            data,
            json!({
                "source": source.to_string_lossy(),
                "output": format!("{}/unit_{unit}_%02d.tif", scratch.path().display()),
                "resolution_x": 240.0,
                "resolution_y": 120.0,
                "resolution_unit": unit,
            }),
        );
        assert_eq!(answer["resolution_unit"], json!(unit));
        let pic = read_back(&scratch.path().join(format!("unit_{unit}_00.tif")));
        assert_eq!(pic.resolution_unit, Some(unit));
        assert!((pic.resolution_x.unwrap() - 240.0).abs() < 1e-3);
        assert!((pic.resolution_y.unwrap() - 120.0).abs() < 1e-3);
    }

    for bad in [0u64, 4] {
        let err = cli_fails(
            data,
            &[
                "--tiff-sequence-export",
                &json!({
                    "source": source.to_string_lossy(),
                    "output": format!("{}/bad_{bad}_%02d.tif", scratch.path().display()),
                    "resolution_x": 72.0,
                    "resolution_y": 72.0,
                    "resolution_unit": bad,
                })
                .to_string(),
            ],
        );
        assert!(err.contains("resolution_unit") || err.contains("resolution unit"), "{err}");
    }
}

#[test]
fn predictor_receipt_matches_encoded_tiff_tag() {
    let scratch = Scratch::new("predictor-receipt");
    let source = scratch.path().join("tonal.mp4");
    write_tonal_source(&source);
    let data = scratch.data();

    for (label, compression, bits, sample_format, want_predictor, want_tag) in [
        ("none", "none", 16u16, "unsigned", false, 1u16),
        ("packbits", "packbits", 16, "unsigned", false, 1),
        ("deflate_1bit", "deflate", 1, "unsigned", false, 1),
        ("deflate_u16", "deflate", 16, "unsigned", true, 2),
        ("lzw_i16", "lzw", 16, "signed", true, 2),
        ("deflate_f32", "deflate", 32, "float", true, 3),
    ] {
        let answer = export(
            data,
            json!({
                "source": source.to_string_lossy(),
                "output": format!("{}/{label}_%02d.tif", scratch.path().display()),
                "compression": compression,
                "bits_per_sample": bits,
                "sample_format": sample_format,
                "pixel_format": "gray",
                "predictor": true,
            }),
        );
        assert_eq!(
            answer["predictor"],
            json!(want_predictor),
            "{label}: receipt predictor must match file"
        );
        assert_eq!(
            answer["predictor_tag"],
            json!(want_tag),
            "{label}: receipt predictor_tag must match file"
        );
        let pic = read_back(&scratch.path().join(format!("{label}_00.tif")));
        assert_eq!(pic.predictor, want_predictor, "{label}: file predictor");
        assert_eq!(pic.predictor_tag, want_tag, "{label}: file predictor tag");
    }
}

#[test]
fn settings_cli_rejects_invalid_tiff_values_and_applies_resolution_settings() {
    let scratch = Scratch::new("settings-validation");
    let source = scratch.path().join("clip.mov");
    write_source(&source);
    let data = scratch.data();

    // Invalid step and bit depth must be rejected at settings time (R12).
    let step_err = cli_fails(data, &["--settings-set", "tiff_sequence.step=0"]);
    assert!(!step_err.is_empty());
    let bits_err = cli_fails(data, &["--settings-set", "tiff_sequence.bits_per_sample=2"]);
    assert!(!bits_err.is_empty());
    let unknown_comp_err = cli_fails(
        data,
        &["--settings-set", "tiff_sequence.compression=unknown_codec"],
    );
    assert!(!unknown_comp_err.is_empty());

    // Resolution settings exist, persist, and flow into the exported TIFF.
    let unit_default = cli_ok(data, &["--settings-get", "tiff_sequence.resolution_unit"]);
    assert_eq!(unit_default["value"], json!(2));
    cli_ok(data, &["--settings-set", "tiff_sequence.resolution_x=300"]);
    cli_ok(data, &["--settings-set", "tiff_sequence.resolution_y=200"]);
    cli_ok(data, &["--settings-set", "tiff_sequence.resolution_unit=3"]);
    cli_ok(
        data,
        &["--settings-set", "tiff_sequence.compression=deflate_legacy"],
    );

    let answer = export(
        data,
        json!({
            "source": source.to_string_lossy(),
            "output": format!("{}/from_settings_%02d.tif", scratch.path().display()),
            "count": 1,
        }),
    );
    assert_eq!(answer["resolution_unit"], json!(3));
    assert_eq!(answer["compression"], json!("deflate_legacy"));
    let pic = read_back(&scratch.path().join("from_settings_00.tif"));
    assert_eq!(pic.resolution_unit, Some(3));
    assert!((pic.resolution_x.unwrap() - 300.0).abs() < 1e-3);
    assert!((pic.resolution_y.unwrap() - 200.0).abs() < 1e-3);
    assert_eq!(pic.compression, disc_library::tiff::Compression::DeflateLegacy);
}

#[test]
fn mixed_per_channel_bits_and_sample_formats_export_and_verify_e2e() {
    let scratch = Scratch::new("mixed-channels");
    let source = scratch.path().join("clip.mov");
    write_source(&source);
    let data = scratch.data();

    // 5/6/5 RGB (classic TIFF 6.0 mixed component widths example).
    let rgb565 = export(
        data,
        json!({
            "source": source.to_string_lossy(),
            "output": format!("{}/rgb565_%02d.tif", scratch.path().display()),
            "pixel_format": "rgb",
            "channel_bits": [5, 6, 5],
            "count": 2,
        }),
    );
    assert_eq!(rgb565["bits_per_sample_per_channel"], json!([5, 6, 5]));
    assert_eq!(rgb565["verified"], json!(true));
    let pic565 = read_back(&scratch.path().join("rgb565_00.tif"));
    assert_eq!(pic565.bits_per_sample_per_channel, vec![5, 6, 5]);
    assert_eq!(pic565.to_rgba16().unwrap().len(), (WIDTH * HEIGHT * 4) as usize);

    // Mixed per-channel bit widths AND sample formats: 32-bit float RGB + 16-bit unsigned alpha.
    let mixed_rgba = export(
        data,
        json!({
            "source": source.to_string_lossy(),
            "output": format!("{}/mixed_rgba_%02d.tif", scratch.path().display()),
            "pixel_format": "rgba",
            "channel_bits": "32,32,32,16",
            "channel_sample_formats": "float,float,float,unsigned",
            "compression": "deflate",
            "planar": true,
            "count": 1,
        }),
    );
    assert_eq!(
        mixed_rgba["bits_per_sample_per_channel"],
        json!([32, 32, 32, 16])
    );
    assert_eq!(
        mixed_rgba["sample_format_per_channel"],
        json!(["float", "float", "float", "unsigned"])
    );
    let pic_mixed = read_back(&scratch.path().join("mixed_rgba_00.tif"));
    assert_eq!(pic_mixed.bits_per_sample_per_channel, vec![32, 32, 32, 16]);
    assert_eq!(
        pic_mixed.sample_format_per_channel,
        vec![
            SampleFormat::Float,
            SampleFormat::Float,
            SampleFormat::Float,
            SampleFormat::Unsigned,
        ]
    );
}

#[test]
fn single_frame_export_schedules_intra_frame_multicore_workers() {
    let scratch = Scratch::new("single-frame-multicore");
    let source = scratch.path().join("clip.mov");
    write_source(&source);
    let data = scratch.data();

    let measured = std::thread::available_parallelism()
        .map(usize::from)
        .unwrap_or(1)
        .max(1);
    let answer = export(
        data,
        json!({
            "source": source.to_string_lossy(),
            "output": format!("{}/single_%02d.tif", scratch.path().display()),
            "count": 1,
            "rows_per_strip": 4,
            "compression": "deflate",
            "predictor": true,
        }),
    );
    assert_eq!(answer["frames"], json!(1));
    assert_eq!(answer["frame_workers"], json!(1));
    assert_eq!(answer["intra_frame_workers"], json!(measured));
    assert_eq!(answer["verified"], json!(true));
}

#[test]
fn mid_run_failure_leaves_zero_partial_or_staging_files() {
    let scratch = Scratch::new("atomic-failure");
    let source = scratch.path().join("clip.mov");
    write_source(&source);
    let data = scratch.data();

    // Frame 0 targets `<out>/0/pic.tif` (valid), while frame 1 targets
    // `<out>/1/pic.tif` where `<out>/1` is an existing regular file so creating
    // its parent directory fails mid-run.
    let out_root = scratch.path().join("out");
    fs::create_dir_all(&out_root).unwrap();
    fs::write(out_root.join("1"), b"blocker").unwrap();

    let err = cli_fails(
        data,
        &[
            "--tiff-sequence-export",
            &json!({
                "source": source.to_string_lossy(),
                "output": format!("{}/{{index}}/pic.tif", out_root.display()),
                "count": 3,
                "workers": 1,
            })
            .to_string(),
        ],
    );
    assert!(!err.is_empty());

    // Frame 0's final output MUST NOT exist, and no staging .tmp files may remain.
    assert!(
        !out_root.join("0").join("pic.tif").exists(),
        "mid-run failure must not commit frame 0"
    );
    if out_root.join("0").exists() {
        let leftover: Vec<_> = fs::read_dir(out_root.join("0"))
            .unwrap()
            .filter_map(|e| e.ok())
            .collect();
        assert!(
            leftover.is_empty(),
            "no staging files may remain after mid-run failure: {leftover:?}"
        );
    }
}

#[test]
fn memory_budget_enforces_standard_ceiling_and_yolo_lifts_it() {
    let scratch = Scratch::new("memory-budget");
    let source = scratch.path().join("clip.mov");
    write_source(&source);
    let data = scratch.data();

    // Configure an intentionally tiny Standard ceiling (4 KiB) smaller than a
    // single 16x12 RGBA16 frame working set (~10 KiB).
    cli_ok(data, &["--settings-set", "memory_budget.mode=standard"]);
    cli_ok(
        data,
        &["--settings-set", "memory_budget.ceiling_bytes=4096"],
    );

    let out_std = scratch.path().join("std_out");
    let err = cli_fails(
        data,
        &[
            "--tiff-sequence-export",
            &json!({
                "source": source.to_string_lossy(),
                "output": out_std.to_string_lossy(),
                "count": 2,
            })
            .to_string(),
        ],
    );
    assert!(
        err.to_ascii_lowercase().contains("memory budget"),
        "Standard mode must refuse over-budget export truthfully: {err}"
    );
    assert!(!out_std.exists(), "over-budget refusal must leave no files");

    // In YOLO mode, software ceiling caps are lifted and the exact same export succeeds.
    let out_yolo = scratch.path().join("yolo_out");
    let answer = cli_ok(
        data,
        &[
            "--yolo",
            "--tiff-sequence-export",
            &json!({
                "source": source.to_string_lossy(),
                "output": out_yolo.to_string_lossy(),
                "count": 2,
            })
            .to_string(),
        ],
    );
    assert_eq!(answer["frames"], json!(2));
    assert_eq!(answer["verified"], json!(true));
}

/// Write a large constant-rate source: `frames` QuickTime-brand b64a
/// pictures at 24 fps carrying the same per-pixel pattern the small fixture
/// carries, scaled by frame, so the presentation timestamps land at
/// `floor(frame * 1000 / 24)` milliseconds exactly as the small fixture's do.
fn write_large_source(path: &Path, frames: usize) {
    let mut writer =
        Mp4Writer::create(path, WIDTH, HEIGHT, FPS, &MediaTags::default(), &[])
            .expect("the writer starts");
    writer.set_brand(Mp4Brand::QuickTime);
    writer.set_video_codec(*b"b64a", [0; 4], Vec::new());
    for frame in 0..frames {
        let mut sample = Vec::with_capacity(WIDTH as usize * HEIGHT as usize * 8);
        for y in 0..HEIGHT {
            for x in 0..WIDTH {
                for channel in [3, 0, 1, 2] {
                    sample.extend_from_slice(&source_channel(frame, x, y, channel).to_be_bytes());
                }
            }
        }
        writer
            .write_video_sample(&sample, true)
            .expect("the picture is written");
    }
    writer.finish().expect("the movie is closed");
}

#[test]
fn the_timestamp_index_is_charged_against_a_tight_memory_budget() {
    let scratch = Scratch::new("timestamp-budget");
    let source = scratch.path().join("clip.mov");
    // 100,000 frames make the presentation-timestamp index (4 MB) dominate
    // the parse itself, so a ceiling that fits the parse and the display-order
    // index but only half of the millisecond index refuses the export exactly
    // at the index reservation — a refusal the unaccounted parse could never
    // produce, because the index is what the budget charges.
    let frames = 100_000usize;
    write_large_source(&source, frames);
    let data = scratch.data();

    // Measure the exact per-sample table reservation the parse keeps alive —
    // the same figure the export charges against the budget.
    let held = disc_library::media_pipeline::mp4::read_tracks_budgeted(&source, false)
        .expect("the parse succeeds under the default ceiling");
    let tables = held.reserved_bytes();
    assert!(tables > 0, "the parse reserves the per-sample tables");
    drop(held);

    let order_bytes = frames as u64 * std::mem::size_of::<(i128, usize)>() as u64;
    let index_bytes = frames as u64 * std::mem::size_of::<u64>() as u64;

    // 24 fps: frames 999 and 1000 start at 41625 and 41666 ms, inside the
    // window below; frame 998 starts at 41583 ms and frame 1001 at 41708 ms,
    // outside it. The selection proves the timestamp index drives the range
    // at full millisecond precision at scale.
    let request = json!({
        "source": source.to_string_lossy(),
        "output": format!("{}/win/%03d.tif", scratch.path().display()),
        "start_time_ms": 41_600,
        "end_time_ms": 41_700,
        "bits_per_sample": 8,
    });

    // A ceiling that fits the parse and the display-order index but only
    // half of the millisecond index refuses the export at the timestamp-index
    // reservation with a scoped error, over the command line.
    let tight = tables + order_bytes + index_bytes / 2;
    let tight_ceiling = tight.to_string();
    let tight_envs: Vec<(&str, &str)> = vec![
        ("DISC_LIBRARY_MEMORY_BUDGET_MODE", "standard"),
        ("DISC_LIBRARY_MEMORY_BUDGET_CEILING_BYTES", &tight_ceiling),
    ];
    let refusal = cli_fails_with_envs(
        &data,
        &["--tiff-sequence-export", &request.to_string()],
        &tight_envs,
    );
    assert!(
        refusal.contains("preview_media_io:timestamp_index"),
        "the tight ceiling refuses the export at the timestamp index: {refusal}"
    );
    assert!(
        refusal.contains("resident memory"),
        "the refusal is a scoped memory-budget error: {refusal}"
    );

    // The same export under a ceiling that fits the whole index succeeds, and
    // the presentation timestamps still drive the selection: exactly frames
    // 999 and 1000 sit inside the window, pixel for pixel.
    let generous = tables + order_bytes + index_bytes + (2 << 20);
    let generous_ceiling = generous.to_string();
    let generous_envs: Vec<(&str, &str)> = vec![
        ("DISC_LIBRARY_MEMORY_BUDGET_MODE", "standard"),
        ("DISC_LIBRARY_MEMORY_BUDGET_CEILING_BYTES", &generous_ceiling),
    ];
    let answer = export_with_envs(&data, request.clone(), &generous_envs);
    assert_eq!(answer["frames"], json!(2));
    assert_eq!(answer["verified"], json!(true));
    let indices: Vec<u64> = answer["files"]
        .as_array()
        .expect("the receipt lists the files")
        .iter()
        .map(|file| file["index"].as_u64().expect("the index is a number"))
        .collect();
    assert_eq!(indices, vec![999, 1000], "the timestamps select frames 999 and 1000");
    for frame in [999usize, 1000] {
        let path = scratch.path().join(format!("win/{frame:03}.tif"));
        let picture = read_back(&path);
        assert_eq!(
            picture.samples,
            expected_eight_bit(frame, true),
            "frame {frame} holds the source pixels under the generous budget"
        );
    }

    // YOLO mode lifts the ceiling without an artificial cap: the very same
    // export succeeds under a ceiling that would refuse it in Standard mode.
    let yolo_ceiling = "4096".to_string();
    let yolo_envs: Vec<(&str, &str)> = vec![
        ("DISC_LIBRARY_MEMORY_BUDGET_MODE", "yolo"),
        ("DISC_LIBRARY_MEMORY_BUDGET_CEILING_BYTES", &yolo_ceiling),
    ];
    let yolo_request = json!({
        "source": source.to_string_lossy(),
        "output": format!("{}/yolo/%03d.tif", scratch.path().display()),
        "start_time_ms": 41_600,
        "end_time_ms": 41_700,
        "bits_per_sample": 8,
    });
    let answer = export_with_envs(&data, yolo_request, &yolo_envs);
    assert_eq!(answer["frames"], json!(2), "YOLO mode lifts the cap");
    assert_eq!(answer["verified"], json!(true));

    // Over the served RPC surface the same tight budget refuses the export
    // with an isError answer naming the timestamp-index scope, while leaving
    // the server healthy and unrelated operations untouched.
    let small_source = scratch.path().join("small.mov");
    write_source(&small_source);
    let server = Server::start_with_envs(data, &tight_envs);
    let answer = server.call("tiff_sequence_export", request);
    let result = answer.get("result").expect("the call answers with a result");
    assert_eq!(
        result["isError"],
        json!(true),
        "the served export refuses under the tight budget: {answer}"
    );
    let text = result["content"]
        .as_array()
        .and_then(|content| content.first())
        .and_then(|item| item.get("text"))
        .and_then(Value::as_str)
        .unwrap_or_default()
        .to_string();
    assert!(
        text.contains("preview_media_io:timestamp_index"),
        "the served refusal names the timestamp-index scope: {text}"
    );

    // Scoped-failure isolation: an unrelated RPC (`tools/list`) and a small
    // export that fits the tight budget both succeed on the same server.
    let (list_status, list_body) = server.post(&json!({
        "jsonrpc": "2.0",
        "id": 2,
        "method": "tools/list",
        "params": {}
    }));
    assert_eq!(list_status, 200, "tools/list stays available after refusal");
    assert!(
        list_body["result"]["tools"].is_array(),
        "tools/list returns the catalog after refusal: {list_body}"
    );
    let small_answer = server.call(
        "tiff_sequence_export",
        json!({
            "source": small_source.to_string_lossy(),
            "output": format!("{}/small_ok/%02d.tif", scratch.path().display()),
            "start_time_ms": 40,
            "end_time_ms": 130,
            "bits_per_sample": 8,
        }),
    );
    assert_ne!(
        small_answer["result"]["isError"],
        json!(true),
        "a small export fitting the tight budget succeeds on the same server: {small_answer}"
    );
}

/// Write a large real Matroska `.mkv` (`V_UNCOMPRESSED` RGB24) carrying
/// `frames` frames spaced 40 ms apart with deterministic per-frame solid RGB
/// colours so time-window exports can verify exact frame selection and pixels.
fn write_large_mkv_source(path: &Path, frames: usize) {
    let track = MkvTrackSpec {
        track_number: 1,
        codec_id: "V_UNCOMPRESSED".to_owned(),
        codec_private: Vec::new(),
        language: *b"und",
        name: "large-mkv".to_owned(),
        default_track: true,
        kind: MkvTrackKind::Video {
            width: WIDTH,
            height: HEIGHT,
            default_duration_ns: 40_000_000,
            colour: Colour::default(),
            bits_per_channel: 8,
        },
    };
    let mut writer = MkvWriter::create(path, "Large MKV Timestamp Fixture", &[track])
        .expect("large mkv opens");
    let pixels = WIDTH as usize * HEIGHT as usize;
    let mut palette: Vec<Vec<u8>> = Vec::with_capacity(16);
    for bucket in 0..16u8 {
        let mut rgb = Vec::with_capacity(pixels * 3);
        let r = bucket.wrapping_mul(15).wrapping_add(11);
        let g = bucket.wrapping_mul(11).wrapping_add(37);
        let b = bucket.wrapping_mul(7).wrapping_add(73);
        for _ in 0..pixels {
            rgb.push(r);
            rgb.push(g);
            rgb.push(b);
        }
        palette.push(rgb);
    }
    for frame in 0..frames {
        writer
            .write_block(1, (frame as u64) * 40, true, &palette[frame % 16])
            .expect("mkv block writes");
    }
    writer.finish(None).expect("large mkv closes");
}

/// Write a large real WebM `.webm` (`DocType = "webm"`, `V_VP8`) carrying
/// `frames` real VP8 keyframes spaced 40 ms apart encoded by `Vp8Encoder`.
fn write_large_webm_source(path: &Path, frames: usize) {
    let mut enc = disc_library::media_pipeline::vp8::Vp8Encoder::new(16, 16, 12, 0);
    let mut palette: Vec<Vec<u8>> = Vec::with_capacity(8);
    for bucket in 0..8usize {
        let luma = (32 + bucket * 28) as u8;
        let cb = (80 + bucket * 12) as u8;
        let cr = (176 - bucket * 12) as u8;
        let y = vec![luma; 16 * 16];
        let u = vec![cb; 8 * 8];
        let v = vec![cr; 8 * 8];
        palette.push(enc.encode_keyframe(&y, &u, &v));
    }
    let track = MkvTrackSpec {
        track_number: 1,
        codec_id: "V_VP8".to_owned(),
        codec_private: Vec::new(),
        language: *b"und",
        name: "large-webm".to_owned(),
        default_track: true,
        kind: MkvTrackKind::Video {
            width: 16,
            height: 16,
            default_duration_ns: 40_000_000,
            colour: Colour::default(),
            bits_per_channel: 8,
        },
    };
    let mut writer = MkvWriter::create_webm(path, "Large WebM Timestamp Fixture", &[track])
        .expect("large webm opens");
    for frame in 0..frames {
        writer
            .write_block(1, (frame as u64) * 40, true, &palette[frame % 8])
            .expect("webm block writes");
    }
    writer.finish(None).expect("large webm closes");
}

#[test]
fn matroska_and_webm_timestamp_index_is_charged_against_a_tight_memory_budget() {
    let scratch = Scratch::new("mkv-webm-timestamp-budget");
    let frames = 32_768usize;
    let mkv_source = scratch.path().join("clip.mkv");
    let webm_source = scratch.path().join("clip.webm");
    write_large_mkv_source(&mkv_source, frames);
    write_large_webm_source(&webm_source, frames);

    let small_mkv = scratch.path().join("small.mkv");
    write_vfr_mkv_source(&small_mkv, &[0, 40, 80, 120, 160, 200]);

    let data = scratch.data();
    let order_bytes = frames as u64 * std::mem::size_of::<(u64, usize)>() as u64;
    let index_bytes = frames as u64 * std::mem::size_of::<u64>() as u64;

    for (label, source, is_mkv) in [
        ("mkv", &mkv_source, true),
        ("webm", &webm_source, false),
    ] {
        let held = disc_library::media_pipeline::mkv::index_mkv_video_streaming_budgeted(
            source, false,
        )
        .expect("budgeted MKV/WebM parse succeeds under default ceiling")
        .expect("MKV/WebM carries a video track");
        let tables = held.reserved_bytes();
        assert!(tables > 0, "{label}: packet table must reserve memory");
        drop(held);

        // 40 ms per frame: frames 1000 and 1001 land at 40,000 ms and
        // 40,040 ms, inside [39,990, 40,050]; frames 999 (39,960 ms) and
        // 1002 (40,080 ms) fall outside.
        let out_dir = scratch.path().join(format!("{label}_win"));
        let request = json!({
            "source": source.to_string_lossy(),
            "output": format!("{}/%04d.tif", out_dir.display()),
            "start_time_ms": 39_990,
            "end_time_ms": 40_050,
            "bits_per_sample": 8,
        });

        // 1. Tight Standard ceiling fitting mkv_reader + order but only half
        //    of timestamp_index refuses over CLI at preview_media_io:timestamp_index.
        let tight = tables + order_bytes + index_bytes / 2;
        let tight_ceiling = tight.to_string();
        let tight_envs: Vec<(&str, &str)> = vec![
            ("DISC_LIBRARY_MEMORY_BUDGET_MODE", "standard"),
            ("DISC_LIBRARY_MEMORY_BUDGET_CEILING_BYTES", &tight_ceiling),
        ];
        let refusal = cli_fails_with_envs(
            data,
            &["--tiff-sequence-export", &request.to_string()],
            &tight_envs,
        );
        assert!(
            refusal.contains("preview_media_io:timestamp_index"),
            "{label}: tight ceiling must refuse at timestamp_index: {refusal}"
        );
        assert!(
            refusal.contains("resident memory"),
            "{label}: refusal must be a scoped memory-budget error: {refusal}"
        );
        assert!(
            !out_dir.exists(),
            "{label}: refused export must leave no output directory"
        );

        // 2. Generous Standard ceiling succeeds, selects frames 1000 & 1001,
        //    and produces pixel-verified TIFF pictures.
        let generous = tables + order_bytes + index_bytes + (2 << 20);
        let generous_ceiling = generous.to_string();
        let generous_envs: Vec<(&str, &str)> = vec![
            ("DISC_LIBRARY_MEMORY_BUDGET_MODE", "standard"),
            ("DISC_LIBRARY_MEMORY_BUDGET_CEILING_BYTES", &generous_ceiling),
        ];
        let answer = export_with_envs(data, request.clone(), &generous_envs);
        assert_eq!(answer["frames"], json!(2), "{label}: exports 2 frames");
        assert_eq!(answer["verified"], json!(true), "{label}: verified readback");
        let indices: Vec<u64> = answer["files"]
            .as_array()
            .expect("receipt lists files")
            .iter()
            .map(|f| f["index"].as_u64().expect("frame index"))
            .collect();
        assert_eq!(
            indices,
            vec![1000, 1001],
            "{label}: timestamps select frames 1000 and 1001"
        );
        let pic_1000 = read_back(&out_dir.join("1000.tif"));
        let pic_1001 = read_back(&out_dir.join("1001.tif"));
        if is_mkv {
            let bucket0 = (1000usize % 16) as u8;
            let bucket1 = (1001usize % 16) as u8;
            assert_eq!(
                &pic_1000.samples[0..3],
                &[
                    bucket0.wrapping_mul(15).wrapping_add(11),
                    bucket0.wrapping_mul(11).wrapping_add(37),
                    bucket0.wrapping_mul(7).wrapping_add(73),
                ],
                "mkv frame 1000 preserves exact source RGB pixels"
            );
            assert_eq!(
                &pic_1001.samples[0..3],
                &[
                    bucket1.wrapping_mul(15).wrapping_add(11),
                    bucket1.wrapping_mul(11).wrapping_add(37),
                    bucket1.wrapping_mul(7).wrapping_add(73),
                ],
                "mkv frame 1001 preserves exact source RGB pixels"
            );
        } else {
            assert_eq!(pic_1000.width, 16);
            assert_eq!(pic_1000.height, 16);
            assert_ne!(
                pic_1000.samples, pic_1001.samples,
                "webm frames 1000 and 1001 decode to distinct VP8 pictures"
            );
        }

        // 3. YOLO mode lifts the ceiling without an artificial cap.
        let yolo_ceiling = "4096".to_string();
        let yolo_envs: Vec<(&str, &str)> = vec![
            ("DISC_LIBRARY_MEMORY_BUDGET_MODE", "yolo"),
            ("DISC_LIBRARY_MEMORY_BUDGET_CEILING_BYTES", &yolo_ceiling),
        ];
        let yolo_request = json!({
            "source": source.to_string_lossy(),
            "output": format!("{}/{label}_yolo/%04d.tif", scratch.path().display()),
            "start_time_ms": 39_990,
            "end_time_ms": 40_050,
            "bits_per_sample": 8,
        });
        let yolo_answer = export_with_envs(data, yolo_request, &yolo_envs);
        assert_eq!(yolo_answer["frames"], json!(2), "{label}: YOLO lifts cap");
        assert_eq!(yolo_answer["verified"], json!(true));

        // 4. Served RPC refuses under tight budget and preserves server health
        //    for unrelated RPCs and small exports that fit the budget.
        let server = Server::start_with_envs(data, &tight_envs);
        let rpc_answer = server.call("tiff_sequence_export", request);
        let rpc_result = rpc_answer
            .get("result")
            .expect("served call answers with result");
        assert_eq!(
            rpc_result["isError"],
            json!(true),
            "{label}: served export refuses under tight budget: {rpc_answer}"
        );
        let text = rpc_result["content"]
            .as_array()
            .and_then(|c| c.first())
            .and_then(|item| item.get("text"))
            .and_then(Value::as_str)
            .unwrap_or_default();
        assert!(
            text.contains("preview_media_io:timestamp_index"),
            "{label}: served refusal names timestamp_index scope: {text}"
        );

        let (list_status, list_body) = server.post(&json!({
            "jsonrpc": "2.0",
            "id": 2,
            "method": "tools/list",
            "params": {}
        }));
        assert_eq!(list_status, 200, "{label}: tools/list stays available");
        assert!(list_body["result"]["tools"].is_array());

        let small_out = scratch.path().join(format!("{label}_small_ok/%02d.tif"));
        let small_rpc = server.call(
            "tiff_sequence_export",
            json!({
                "source": small_mkv.to_string_lossy(),
                "output": small_out.to_string_lossy(),
                "start_time_ms": 40,
                "end_time_ms": 120,
                "bits_per_sample": 8,
            }),
        );
        assert_ne!(
            small_rpc["result"]["isError"],
            json!(true),
            "{label}: small MKV export succeeds on the same server after refusal: {small_rpc}"
        );
    }
}

#[test]
fn matroska_large_codec_id_hits_budget_boundary_over_cli_and_rpc() {
    let scratch = Scratch::new("mkv-large-codec-id-budget");
    let data = scratch.data();

    // Real Matroska file carrying a 64 KiB valid CodecID so that reading
    // `Tracks` (~64.1 KiB) fits inside an 80 KiB ceiling, while copying the
    // 64 KiB CodecID beside the live Tracks buffer (~128.1 KiB peak) crosses
    // the exact CodecID budget boundary.
    let large_codec_id = format!("V_CUSTOM/{}", "A".repeat(64 * 1024));
    let codec_id_len = large_codec_id.len() as u64;
    let large_cid_mkv = scratch.path().join("large_codec_id.mkv");
    let track = MkvTrackSpec {
        track_number: 1,
        codec_id: large_codec_id,
        codec_private: Vec::new(),
        language: *b"und",
        name: "large-codec-id".to_owned(),
        default_track: true,
        kind: MkvTrackKind::Video {
            width: WIDTH,
            height: HEIGHT,
            default_duration_ns: 40_000_000,
            colour: Colour::default(),
            bits_per_channel: 8,
        },
    };
    let mut writer =
        MkvWriter::create(&large_cid_mkv, "Large CodecID E2E Fixture", &[track])
            .expect("large codec_id mkv opens");
    for frame in 0..4u64 {
        writer
            .write_block(1, frame * 40, true, &[0x11, 0x22, 0x33, 0x44])
            .expect("mkv block writes");
    }
    writer.finish(None).expect("large codec_id mkv closes");

    // Normal decodable MKV used to confirm scoped-failure isolation on the
    // same server immediately after the CodecID budget refusal.
    let small_mkv = scratch.path().join("small_ok.mkv");
    write_vfr_mkv_source(&small_mkv, &[0, 40, 80, 120]);

    let tight_ceiling = (codec_id_len + 16 * 1024).to_string();
    let tight_envs: Vec<(&str, &str)> = vec![
        ("DISC_LIBRARY_MEMORY_BUDGET_MODE", "standard"),
        ("DISC_LIBRARY_MEMORY_BUDGET_CEILING_BYTES", &tight_ceiling),
    ];
    let refused_out = scratch.path().join("large_cid_refused");
    let request = json!({
        "source": large_cid_mkv.to_string_lossy(),
        "output": format!("{}/%02d.tif", refused_out.display()),
        "start_time_ms": 0,
        "end_time_ms": 120,
        "bits_per_sample": 8,
    });

    // 1. CLI refuses at the CodecID memory-budget boundary and leaves no output.
    let cli_refusal = cli_fails_with_envs(
        data,
        &["--tiff-sequence-export", &request.to_string()],
        &tight_envs,
    );
    assert!(
        cli_refusal.contains("codec ID") || cli_refusal.contains("mkv_reader:codec_id"),
        "CLI refusal must identify the CodecID allocation scope: {cli_refusal}"
    );
    assert!(
        cli_refusal.to_ascii_lowercase().contains("memory budget")
            || cli_refusal.contains("resident memory"),
        "CLI refusal must be a scoped R16 memory-budget error: {cli_refusal}"
    );
    assert!(
        !refused_out.exists(),
        "refused large-CodecID export must leave no output directory"
    );

    // 2. Under a ceiling fitting Tracks + CodecID, the request clears the
    //    memory budget check and reaches the truthful unsupported-codec error.
    let generous_ceiling = (codec_id_len * 2 + 256 * 1024).to_string();
    let generous_envs: Vec<(&str, &str)> = vec![
        ("DISC_LIBRARY_MEMORY_BUDGET_MODE", "standard"),
        ("DISC_LIBRARY_MEMORY_BUDGET_CEILING_BYTES", &generous_ceiling),
    ];
    let codec_err = cli_fails_with_envs(
        data,
        &["--tiff-sequence-export", &request.to_string()],
        &generous_envs,
    );
    assert!(
        !codec_err.to_ascii_lowercase().contains("memory budget")
            && !codec_err.contains("resident memory"),
        "generous ceiling must pass the CodecID budget boundary instead of refusing on memory: {codec_err}"
    );

    // 3. Served RPC returns the same scoped CodecID memory refusal and leaves
    //    the server healthy for unrelated RPCs and a normal MKV export.
    let server = Server::start_with_envs(data, &tight_envs);
    let rpc_answer = server.call("tiff_sequence_export", request);
    let rpc_result = rpc_answer
        .get("result")
        .expect("served call answers with result");
    assert_eq!(
        rpc_result["isError"],
        json!(true),
        "served RPC must refuse large CodecID under tight ceiling: {rpc_answer}"
    );
    let rpc_text = rpc_result["content"]
        .as_array()
        .and_then(|c| c.first())
        .and_then(|item| item.get("text"))
        .and_then(Value::as_str)
        .unwrap_or_default();
    assert!(
        rpc_text.contains("codec ID") || rpc_text.contains("mkv_reader:codec_id"),
        "served refusal must identify the CodecID scope: {rpc_text}"
    );
    assert!(
        rpc_text.to_ascii_lowercase().contains("memory budget")
            || rpc_text.contains("resident memory"),
        "served refusal must be a scoped R16 memory-budget error: {rpc_text}"
    );

    let (list_status, list_body) = server.post(&json!({
        "jsonrpc": "2.0",
        "id": 2,
        "method": "tools/list",
        "params": {}
    }));
    assert_eq!(list_status, 200, "tools/list stays available after refusal");
    assert!(list_body["result"]["tools"].is_array());

    let ok_out = scratch.path().join("small_after_cid_refusal");
    let ok_rpc = server.call(
        "tiff_sequence_export",
        json!({
            "source": small_mkv.to_string_lossy(),
            "output": format!("{}/%02d.tif", ok_out.display()),
            "start_time_ms": 40,
            "end_time_ms": 80,
            "bits_per_sample": 8,
        }),
    );
    assert_ne!(
        ok_rpc["result"]["isError"],
        json!(true),
        "normal MKV export must succeed on the same server after CodecID refusal: {ok_rpc}"
    );
    let ok_pic = read_back(&ok_out.join("01.tif"));
    assert_eq!(ok_pic.width, WIDTH);
    assert_eq!(ok_pic.height, HEIGHT);
}