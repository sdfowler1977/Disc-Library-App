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

use disc_library::media_pipeline::mp4::{Mp4Brand, Mp4Writer};
use disc_library::media_pipeline::types::MediaTags;
use disc_library::tiff::decode;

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
    let mut command = Command::new(env!("CARGO_BIN_EXE_disc-library"));
    command.args(args).env("DISC_LIBRARY_DATA", data);
    command.env("XDG_DATA_HOME", data.join("xdg-data"));
    command.env("XDG_CONFIG_HOME", data.join("xdg-config"));
    command.env("XDG_CACHE_HOME", data.join("xdg-cache"));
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
    serde_json::from_str(text.trim())
        .unwrap_or_else(|e| panic!("the command {args:?} answers with JSON: {e}: {text}"))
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

/// Run the operation through the command line.
fn export(data: &Path, request: Value) -> Value {
    let payload = request.to_string();
    cli_ok(data, &["--tiff-sequence-export", &payload])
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
        let port = free_port();
        seed_settings(data);
        let mut child = command(data, &["--serve", &port.to_string()])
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