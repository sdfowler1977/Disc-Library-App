//! End-to-end verification of the privacy pixelation engine on real picture
//! material: a real P6 PPM still, a real PNG still and a real H.264 recording
//! with an AAC soundtrack, driven over the command line and the served MCP
//! surface. Every pixel the engine lays down is held against a number worked
//! out here from the published geometry of the mask, never taken from the
//! engine's own receipt.

#![allow(dead_code)]

use disc_library::capture_studio_widgets::canonical_digest;
use disc_library::media_pipeline::{aac, compute, h264, mp4, types};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::{
    fs,
    io::{BufRead, BufReader, Read, Write},
    net::{TcpListener, TcpStream},
    path::{Path, PathBuf},
    process::{Child, Command, Stdio},
    sync::atomic::{AtomicU64, Ordering},
    time::{Duration, SystemTime, UNIX_EPOCH},
};

/// The geometry of the stills every test works with.
const STILL_WIDTH: usize = 64;
const STILL_HEIGHT: usize = 48;
/// The geometry of the recording every test works with.
const VIDEO_WIDTH: u32 = 64;
const VIDEO_HEIGHT: u32 = 48;
const VIDEO_FPS: u32 = 30;
const VIDEO_FRAMES: usize = 10;
/// The pixels a rectangle of 0.4 by 0.4 in the centre of a sixty four by
/// forty eight picture stands on: twenty six columns by twenty rows.
const RECTANGLE_PIXELS: u64 = 520;

// ---------------------------------------------------------------------------
// The harness.
// ---------------------------------------------------------------------------

struct ScratchDir(PathBuf);

impl ScratchDir {
    fn new(tag: &str) -> Self {
        static SEQ: AtomicU64 = AtomicU64::new(1);
        let seq = SEQ.fetch_add(1, Ordering::Relaxed);
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!(
            "disc-library-privacy-pixelation-e2e-{tag}-{}-{seq}-{nanos}",
            std::process::id()
        ));
        fs::create_dir_all(&dir).unwrap();
        Self(dir)
    }
}

impl std::ops::Deref for ScratchDir {
    type Target = Path;
    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

impl Drop for ScratchDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn bin_cmd(data_dir: &Path) -> Command {
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_disc-library"));
    cmd.env("DISC_LIBRARY_DATA", data_dir);
    cmd
}

fn cli_ok(data_dir: &Path, request: &Value) -> Value {
    let out = bin_cmd(data_dir)
        .args(["--privacy-pixelation", &request.to_string()])
        .output()
        .expect("run disc-library --privacy-pixelation");
    assert!(
        out.status.success(),
        "CLI privacy_pixelation failed for {request}: stderr={}",
        String::from_utf8_lossy(&out.stderr)
    );
    serde_json::from_slice(&out.stdout)
        .unwrap_or_else(|e| panic!("CLI stdout is not valid JSON for {request}: {e}"))
}

fn cli_err(data_dir: &Path, request: &Value) -> String {
    let out = bin_cmd(data_dir)
        .args(["--privacy-pixelation", &request.to_string()])
        .output()
        .expect("run disc-library --privacy-pixelation");
    assert!(
        !out.status.success(),
        "CLI privacy_pixelation was expected to refuse {request}"
    );
    String::from_utf8_lossy(&out.stderr).into_owned()
}

struct ServeHarness {
    child: Child,
    port: u16,
    key: String,
}

impl ServeHarness {
    fn start(data_dir: &Path) -> Self {
        fs::create_dir_all(data_dir).unwrap();
        fs::write(
            data_dir.join("settings"),
            "\n1080\nfalse\nfalse\ntrue\nfalse\n\n\nfalse\ntrue\nfalse\nfalse\ncpu\nfalse\n\n",
        )
        .unwrap();
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        drop(listener);

        let mut child = bin_cmd(data_dir)
            .args(["--serve", &port.to_string()])
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .expect("spawn disc-library --serve");
        let mut line = String::new();
        BufReader::new(child.stdout.take().unwrap())
            .read_line(&mut line)
            .unwrap();
        assert!(
            line.starts_with("http://127.0.0.1:"),
            "unexpected --serve startup banner: {line:?}"
        );
        let key = fs::read_to_string(data_dir.join("server.key")).unwrap();
        Self { child, port, key }
    }

    fn raw_rpc(&self, payload: Value) -> Value {
        let body = payload.to_string();
        let mut stream = TcpStream::connect(("127.0.0.1", self.port)).unwrap();
        stream
            .set_read_timeout(Some(Duration::from_secs(180)))
            .unwrap();
        write!(
            stream,
            "POST /mcp HTTP/1.1\r\nHost: 127.0.0.1:{}\r\nAuthorization: Bearer {}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
            self.port,
            self.key.trim(),
            body.len(),
            body
        )
        .unwrap();
        let mut resp = Vec::new();
        stream.read_to_end(&mut resp).unwrap();
        let sep = resp
            .windows(4)
            .position(|w| w == b"\r\n\r\n")
            .expect("HTTP header separator");
        serde_json::from_slice(&resp[sep + 4..]).expect("JSON-RPC response body")
    }

    fn call_tool(&self, name: &str, arguments: Value) -> Value {
        let reply = self.raw_rpc(json!({
            "jsonrpc": "2.0",
            "id": 1,
            "method": "tools/call",
            "params": {"name": name, "arguments": arguments},
        }));
        assert!(
            reply.get("error").is_none(),
            "unexpected RPC protocol error: {reply}"
        );
        reply["result"].clone()
    }

    fn call_ok(&self, arguments: Value) -> Value {
        let res = self.call_tool("privacy_pixelation", arguments.clone());
        assert_eq!(
            res["isError"],
            json!(false),
            "expected RPC privacy_pixelation success for {arguments}, got {res}"
        );
        res["structuredContent"].clone()
    }

    fn call_err(&self, arguments: Value) -> String {
        let res = self.call_tool("privacy_pixelation", arguments.clone());
        assert_eq!(
            res["isError"],
            json!(true),
            "expected RPC privacy_pixelation error for {arguments}, got {res}"
        );
        res.to_string()
    }

    fn tool_names(&self) -> Vec<String> {
        let reply = self.raw_rpc(json!({"jsonrpc": "2.0", "id": 1, "method": "tools/list"}));
        reply["result"]["tools"]
            .as_array()
            .expect("the tool list")
            .iter()
            .filter_map(|tool| tool["name"].as_str().map(str::to_owned))
            .collect()
    }

    fn tool(&self, name: &str) -> Value {
        let reply = self.raw_rpc(json!({"jsonrpc": "2.0", "id": 1, "method": "tools/list"}));
        reply["result"]["tools"]
            .as_array()
            .expect("the tool list")
            .iter()
            .find(|tool| tool["name"].as_str() == Some(name))
            .cloned()
            .unwrap_or_else(|| panic!("the catalog does not carry {name}"))
    }
}

impl Drop for ServeHarness {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

// ---------------------------------------------------------------------------
// The material.
// ---------------------------------------------------------------------------

/// The colour of one pixel of the still every test works with: a gradient
/// that no two rows share, so a pixel that moves says which pixel it was.
fn still_pixel(x: usize, y: usize) -> [u8; 3] {
    [
        (x * 4) as u8,
        (y * 5) as u8,
        30 + (x + y) as u8,
    ]
}

/// Writes a P6 plain picture.
fn write_ppm(path: &Path, width: usize, height: usize) {
    let mut bytes = Vec::with_capacity(width * height * 3 + 32);
    bytes.extend_from_slice(format!("P6\n{width} {height}\n255\n").as_bytes());
    for y in 0..height {
        for x in 0..width {
            bytes.extend_from_slice(&still_pixel(x, y));
        }
    }
    fs::write(path, bytes).expect("the picture is written");
}

/// Reads a P6 plain picture back.
fn read_ppm(path: &Path) -> (usize, usize, Vec<[u8; 3]>) {
    let bytes = fs::read(path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    let mut at = 0usize;
    let mut tokens = Vec::new();
    while tokens.len() < 4 {
        while at < bytes.len() && bytes[at].is_ascii_whitespace() {
            at += 1;
        }
        let start = at;
        while at < bytes.len() && !bytes[at].is_ascii_whitespace() {
            at += 1;
        }
        tokens.push(String::from_utf8(bytes[start..at].to_vec()).unwrap());
    }
    assert_eq!(tokens[0], "P6", "the picture is not in the plain sample format");
    let width: usize = tokens[1].parse().unwrap();
    let height: usize = tokens[2].parse().unwrap();
    assert_eq!(tokens[3], "255");
    at += 1;
    let need = width * height;
    assert_eq!(bytes.len() - at, need * 3, "the picture carries the wrong samples");
    let pixels = (0..need)
        .map(|index| {
            [
                bytes[at + index * 3],
                bytes[at + index * 3 + 1],
                bytes[at + index * 3 + 2],
            ]
        })
        .collect();
    (width, height, pixels)
}

fn png_crc32(kind: &[u8; 4], data: &[u8]) -> u32 {
    let mut crc = 0xffff_ffffu32;
    for &byte in kind.iter().chain(data.iter()) {
        crc ^= u32::from(byte);
        for _ in 0..8 {
            let mask = if crc & 1 != 0 { 0xedb8_8320 } else { 0 };
            crc = (crc >> 1) ^ mask;
        }
    }
    !crc
}

fn png_adler32(data: &[u8]) -> u32 {
    let mut s1 = 1u32;
    let mut s2 = 0u32;
    for &byte in data {
        s1 = (s1 + u32::from(byte)) % 65521;
        s2 = (s2 + s1) % 65521;
    }
    (s2 << 16) | s1
}

fn push_png_chunk(out: &mut Vec<u8>, chunk_type: &[u8; 4], data: &[u8]) {
    out.extend_from_slice(&(data.len() as u32).to_be_bytes());
    out.extend_from_slice(chunk_type);
    out.extend_from_slice(data);
    out.extend_from_slice(&png_crc32(chunk_type, data).to_be_bytes());
}

fn zlib_stored(raw: &[u8]) -> Vec<u8> {
    let mut out = vec![0x78, 0x01];
    let mut pos = 0usize;
    while pos < raw.len() {
        let len = (raw.len() - pos).min(65535);
        let is_final = pos + len == raw.len();
        out.push(if is_final { 1 } else { 0 });
        out.extend_from_slice(&(len as u16).to_le_bytes());
        out.extend_from_slice(&(!(len as u16)).to_le_bytes());
        out.extend_from_slice(&raw[pos..pos + len]);
        pos += len;
    }
    out.extend_from_slice(&png_adler32(raw).to_be_bytes());
    out
}

/// Writes an eight bit picture with an alpha channel as a real PNG.
fn write_rgba8_png(path: &Path, width: usize, height: usize, pixels: &[[u8; 4]]) {
    assert_eq!(pixels.len(), width * height);
    let mut raw = Vec::with_capacity(height * (1 + width * 4));
    for y in 0..height {
        raw.push(0); // filter None
        for x in 0..width {
            raw.extend_from_slice(&pixels[y * width + x]);
        }
    }
    let mut out = Vec::new();
    out.extend_from_slice(b"\x89PNG\r\n\x1a\n");
    let mut ihdr = [0u8; 13];
    ihdr[0..4].copy_from_slice(&(width as u32).to_be_bytes());
    ihdr[4..8].copy_from_slice(&(height as u32).to_be_bytes());
    ihdr[8] = 8;
    ihdr[9] = 6;
    push_png_chunk(&mut out, b"IHDR", &ihdr);
    push_png_chunk(&mut out, b"IDAT", &zlib_stored(&raw));
    push_png_chunk(&mut out, b"IEND", &[]);
    fs::write(path, out).expect("the picture is written");
}

/// Reads the header of a PNG straight off the disk.
fn read_png_ihdr(bytes: &[u8]) -> (u32, u32, u8, u8) {
    assert!(
        bytes.len() >= 33 && &bytes[..8] == b"\x89PNG\r\n\x1a\n",
        "the file is not a PNG"
    );
    assert_eq!(&bytes[12..16], b"IHDR", "the first chunk must be the header");
    let ihdr = &bytes[16..29];
    let width = u32::from_be_bytes([ihdr[0], ihdr[1], ihdr[2], ihdr[3]]);
    let height = u32::from_be_bytes([ihdr[4], ihdr[5], ihdr[6], ihdr[7]]);
    (width, height, ihdr[8], ihdr[9])
}

/// Writes a real H.264 recording with an AAC soundtrack through the product's
/// own encoder and container writer.
fn write_recording(dir: &Path) -> PathBuf {
    let path = dir.join("recording.mp4");
    let width = VIDEO_WIDTH as usize;
    let height = VIDEO_HEIGHT as usize;
    let config = h264::H264EncoderConfig::new(width, height, VIDEO_FPS, 600);
    let mut encoder = h264::RealH264Encoder::with_config(config);
    let topology = compute::ComputeTopology::discover(types::MemoryPolicy::Standard, true);
    let mut writer = mp4::Mp4Writer::create(
        &path,
        VIDEO_WIDTH,
        VIDEO_HEIGHT,
        VIDEO_FPS,
        &types::MediaTags::default(),
        &[],
    )
    .expect("the recording writer creates");
    writer.set_picture_rate(VIDEO_FPS, 1).expect("picture rate");
    writer.set_video_config(encoder.avcc_record());
    let chroma_width = width / 2;
    let chroma_height = height / 2;
    for frame in 0..VIDEO_FRAMES {
        // A dark picture with one bright mark that walks across it, so a
        // decoded frame says where the mark stood.
        let mut luma = vec![32u8; width * height];
        let mark = frame * 2;
        for row in 0..8 {
            for column in 0..8 {
                luma[row * width + mark + column] = 200;
            }
        }
        let chroma_u = vec![128u8; chroma_width * chroma_height];
        let chroma_v = vec![128u8; chroma_width * chroma_height];
        let pts_us = (frame as u64) * 1_000_000 / u64::from(VIDEO_FPS);
        let (sample, _) = encoder.encode_yuv420p(
            &topology,
            &luma,
            &chroma_u,
            &chroma_v,
            pts_us,
            frame == 0,
        );
        writer
            .write_video_sample(&sample.avcc_sample, sample.keyframe)
            .expect("video sample written");
    }
    let rate = 44_100u32;
    let channels = 1u16;
    let audio_encoder = aac::AacEncoder::new(rate, channels, 128);
    let track = writer.add_audio(mp4::AudioTrackSpec::aac(
        "Sound 1",
        *b"eng",
        rate,
        channels,
        audio_encoder.audio_specific_config(),
    ));
    let samples = (VIDEO_FRAMES as usize * rate as usize) / VIDEO_FPS as usize;
    let mut pcm = Vec::with_capacity(samples);
    for n in 0..samples {
        pcm.push(
            ((2.0 * std::f32::consts::PI * 440.0 * n as f32 / rate as f32).sin() * 18_000.0)
                as i16,
        );
    }
    let mut stream = aac::AacPcmStream::new(audio_encoder);
    for packet in stream.push(&pcm) {
        writer
            .set_audio_frame_samples(track, packet.samples_per_channel as u32);
        writer
            .write_audio_sample(track, &packet.data)
            .expect("audio sample written");
    }
    for packet in stream.finish() {
        writer
            .set_audio_frame_samples(track, packet.samples_per_channel as u32);
        writer
            .write_audio_sample(track, &packet.data)
            .expect("tail audio sample written");
    }
    writer.finish().expect("the recording finishes");
    path
}

/// Decodes the first frames of a clip through the product's own decoder.
fn decode_frames(path: &Path, count: usize) -> Vec<h264::DecodedYuvFrame> {
    let tracks = mp4::read_tracks(path).expect("the clip reads back");
    let video = tracks
        .iter()
        .find(|track| track.is_video())
        .expect("the clip carries a picture track");
    let mut decoder =
        h264::BaselineH264Decoder::from_avcc(&video.avcc_record).expect("the decoder takes the records");
    let mut file = fs::File::open(path).unwrap();
    let mut frames = Vec::new();
    for index in 0..count {
        let sample = mp4::read_sample(&mut file, video, index).expect("the sample reads back");
        frames.push(
            decoder
                .decode_avcc_sample(&sample)
                .expect("the sample decodes"),
        );
    }
    frames
}

/// The luma of one pixel of a decoded frame.
fn luma_at(frame: &h264::DecodedYuvFrame, x: usize, y: usize) -> u8 {
    frame.y[y * frame.width + x]
}

/// The columns and rows a rectangle of the given share, centred in the
/// picture, stands on. Worked out here from the published geometry rather
/// than read back from the engine.
fn rectangle_bounds(width: usize, height: usize, share: f64) -> (Vec<usize>, Vec<usize>) {
    let half_width = share * width as f64 / 2.0;
    let half_height = share * height as f64 / 2.0;
    let columns = (0..width)
        .filter(|x| ((*x as f64 + 0.5) - width as f64 / 2.0).abs() <= half_width)
        .collect::<Vec<usize>>();
    let rows = (0..height)
        .filter(|y| ((*y as f64 + 0.5) - height as f64 / 2.0).abs() <= half_height)
        .collect::<Vec<usize>>();
    (columns, rows)
}

/// The pixels an ellipse of the given share, centred in the picture, stands on.
fn ellipse_pixels(width: usize, height: usize, share: f64) -> Vec<(usize, usize)> {
    let half_width = share * width as f64 / 2.0;
    let half_height = share * height as f64 / 2.0;
    let mut covered = Vec::new();
    for y in 0..height {
        for x in 0..width {
            let u = (x as f64 + 0.5 - width as f64 / 2.0) / half_width;
            let v = (y as f64 + 0.5 - height as f64 / 2.0) / half_height;
            if u * u + v * v <= 1.0 {
                covered.push((x, y));
            }
        }
    }
    covered
}

fn sha256_hex(bytes: &[u8]) -> String {
    let mut hasher = Sha256::new();
    hasher.update(bytes);
    format!("{:x}", hasher.finalize())
}

/// The colour a pixelation lays down over a block: the average of the pixels
/// the block holds, worked out here from the picture that went in.
fn block_average(x0: usize, y0: usize, x1: usize, y1: usize) -> [u8; 3] {
    let mut totals = [0u64; 3];
    let mut count = 0u64;
    for y in y0..y1 {
        for x in x0..x1 {
            let pixel = still_pixel(x, y);
            for channel in 0..3 {
                totals[channel] += u64::from(pixel[channel]);
            }
            count += 1;
        }
    }
    [
        (totals[0] / count) as u8,
        (totals[1] / count) as u8,
        (totals[2] / count) as u8,
    ]
}

/// The colour a picture carries over black, which is what a plain picture
/// without an alpha channel holds.
fn over_black(pixel: [u8; 3], alpha: u8) -> [u8; 3] {
    let level = f64::from(alpha) / 255.0;
    let mut out = [0u8; 3];
    for channel in 0..3 {
        out[channel] = (f64::from(pixel[channel]) * level).round().clamp(0.0, 255.0) as u8;
    }
    out
}

// ---------------------------------------------------------------------------
// The stills.
// ---------------------------------------------------------------------------

/// A real still is masked, and the picture that comes out carries the mask on
/// exactly the pixels the published geometry names.
#[test]
fn a_real_still_is_masked_and_the_pixels_match_the_published_geometry() {
    let home = ScratchDir::new("still");
    let source = home.join("picture.ppm");
    write_ppm(&source, STILL_WIDTH, STILL_HEIGHT);
    let before = sha256_hex(&fs::read(&source).unwrap());
    let output = home.join("masked.ppm");

    let receipt = cli_ok(
        &home,
        &json!({
            "source": source,
            "output": output,
            "regions": [{
                "shape": "rectangle", "x": 0.5, "y": 0.5,
                "width": 0.4, "height": 0.4, "effect": "fill", "color": "#ff0000"
            }],
        }),
    );

    assert_eq!(receipt["width"], json!(STILL_WIDTH));
    assert_eq!(receipt["height"], json!(STILL_HEIGHT));
    assert_eq!(receipt["frames"], json!(1));
    assert_eq!(receipt["format"], json!("picture"));
    assert_eq!(receipt["container"], json!("ppm"));
    let measured = &receipt["privacy"];
    assert_eq!(measured["pixels"], json!((STILL_WIDTH * STILL_HEIGHT) as u64));
    assert_eq!(measured["masked_pixels"], json!(RECTANGLE_PIXELS));
    assert_eq!(measured["regions"], json!(1));
    assert_eq!(measured["active_regions"], json!(1));
    assert_eq!(receipt["regions"][0]["shape"], json!("rectangle"));
    assert_eq!(receipt["regions"][0]["effect"], json!("fill"));

    let (columns, rows) = rectangle_bounds(STILL_WIDTH, STILL_HEIGHT, 0.4);
    assert_eq!(columns.len() as u64 * rows.len() as u64, RECTANGLE_PIXELS);
    let (width, height, written) = read_ppm(&output);
    assert_eq!((width, height), (STILL_WIDTH, STILL_HEIGHT));
    let mut covered = 0usize;
    for y in 0..height {
        for x in 0..width {
            let inside = columns.contains(&x) && rows.contains(&y);
            let pixel = written[y * width + x];
            if inside {
                assert_eq!(pixel, [255, 0, 0], "the mask is not on the pixel {x},{y}");
                covered += 1;
            } else {
                assert_eq!(
                    pixel,
                    still_pixel(x, y),
                    "the picture changed outside the mask at {x},{y}"
                );
            }
        }
    }
    assert_eq!(covered as u64, RECTANGLE_PIXELS);

    // The picture that came in is left exactly as it was.
    assert_eq!(sha256_hex(&fs::read(&source).unwrap()), before);
}

/// An ellipse stands on its own shape and not on the square around it.
#[test]
fn an_ellipse_lays_its_own_shape_down() {
    let home = ScratchDir::new("ellipse");
    let source = home.join("picture.ppm");
    write_ppm(&source, STILL_WIDTH, STILL_HEIGHT);
    let output = home.join("ellipse.ppm");

    let receipt = cli_ok(
        &home,
        &json!({
            "source": source,
            "output": output,
            "regions": [{
                "shape": "ellipse", "x": 0.5, "y": 0.5,
                "width": 0.4, "height": 0.4, "effect": "fill", "color": "#00ff00"
            }],
        }),
    );

    let expected = ellipse_pixels(STILL_WIDTH, STILL_HEIGHT, 0.4);
    assert_eq!(receipt["privacy"]["masked_pixels"], json!(expected.len() as u64));
    assert!(expected.len() < RECTANGLE_PIXELS as usize);
    let (_, _, written) = read_ppm(&output);
    for y in 0..STILL_HEIGHT {
        for x in 0..STILL_WIDTH {
            let inside = expected.contains(&(x, y));
            let painted = written[y * STILL_WIDTH + x] == [0, 255, 0];
            assert_eq!(
                inside, painted,
                "the ellipse does not stand on the pixel {x},{y} as it should"
            );
        }
    }
}

/// A feathered edge reaches past the shape and softens what it touches.
#[test]
fn a_feathered_edge_softens_between_the_shape_and_the_picture() {
    let home = ScratchDir::new("feather");
    let source = home.join("picture.ppm");
    write_ppm(&source, STILL_WIDTH, STILL_HEIGHT);
    let output = home.join("feathered.ppm");

    let receipt = cli_ok(
        &home,
        &json!({
            "source": source,
            "output": output,
            "regions": [{
                "shape": "rectangle", "x": 0.5, "y": 0.5,
                "width": 0.4, "height": 0.4, "feather": 4.0,
                "effect": "fill", "color": "#ff0000"
            }],
        }),
    );

    let (columns, rows) = rectangle_bounds(STILL_WIDTH, STILL_HEIGHT, 0.4);
    let first_column = columns[0];
    let first_row = rows[0];
    let edge = first_column - 1;
    let receipt_pixels = receipt["privacy"]["masked_pixels"]
        .as_u64()
        .expect("the receipt counts the pixels");
    assert!(
        receipt_pixels > RECTANGLE_PIXELS,
        "the feather did not reach past the shape: {receipt_pixels}"
    );

    let (_, _, written) = read_ppm(&output);
    assert_eq!(
        written[first_row * STILL_WIDTH + first_column],
        [255, 0, 0],
        "the shape itself is not fully covered"
    );
    // The feathered edge carries the fill and the picture mixed together.
    let feathered = written[first_row * STILL_WIDTH + edge];
    let open = still_pixel(edge, first_row);
    for channel in 0..3 {
        let picture = f64::from(open[channel]);
        let fill = f64::from([255u8, 0, 0][channel]);
        let mixed = f64::from(feathered[channel]);
        assert!(
            mixed > picture.min(fill) && mixed < picture.max(fill),
            "the feathered edge carries {feathered:?} and is neither open nor covered"
        );
    }
    assert_eq!(
        written[first_row * STILL_WIDTH + edge - 6],
        still_pixel(edge - 6, first_row),
        "the picture past the feather changed"
    );
}

/// A pixelation lays the colour of the block down over the block.
#[test]
fn a_pixelation_lays_the_block_colour_down() {
    let home = ScratchDir::new("pixelate");
    let source = home.join("picture.ppm");
    write_ppm(&source, STILL_WIDTH, STILL_HEIGHT);
    let output = home.join("pixelated.ppm");

    cli_ok(
        &home,
        &json!({
            "source": source,
            "output": output,
            "regions": [{
                "shape": "rectangle", "x": 0.5, "y": 0.5,
                "width": 1.0, "height": 1.0, "effect": "pixelate", "block_size": 16
            }],
        }),
    );

    let (_, _, written) = read_ppm(&output);
    // The block in the top left corner of the picture holds sixteen columns
    // of the gradient, so every pixel of it carries their average.
    let expected = block_average(0, 0, 16, 16);
    assert_eq!(written[0], expected);
    assert_eq!(written[15], expected);
    // The block to the right of it holds the next sixteen columns.
    let second = block_average(16, 0, 32, 16);
    assert_eq!(written[16], second);
    assert_eq!(written[31], second);
    // And the block below the first one holds the next sixteen rows.
    let third = block_average(0, 16, 16, 32);
    assert_eq!(written[16 * STILL_WIDTH], third);
    assert_eq!(written[16 * STILL_WIDTH + 15], third);
}

/// A blur softens the edge it reaches without touching the rest.
#[test]
fn a_blur_softens_the_edge_it_reaches() {
    let home = ScratchDir::new("blur");
    let source = home.join("picture.ppm");
    // A picture with one hard step in it.
    let mut bytes = Vec::new();
    bytes.extend_from_slice(format!("P6\n{STILL_WIDTH} {STILL_HEIGHT}\n255\n").as_bytes());
    for _ in 0..STILL_HEIGHT {
        for x in 0..STILL_WIDTH {
            let level = if x < STILL_WIDTH / 2 { 0u8 } else { 255u8 };
            bytes.extend_from_slice(&[level, level, level]);
        }
    }
    fs::write(&source, bytes).unwrap();
    let output = home.join("blurred.ppm");

    cli_ok(
        &home,
        &json!({
            "source": source,
            "output": output,
            "regions": [{
                "shape": "rectangle", "x": 0.5, "y": 0.5,
                "width": 1.0, "height": 1.0, "effect": "blur", "blur_radius": 2.0
            }],
        }),
    );

    let (_, _, written) = read_ppm(&output);
    let row = STILL_HEIGHT / 2;
    assert!(
        written[row * STILL_WIDTH + 30][0] > 0,
        "the blur did not soften the step"
    );
    assert_eq!(
        written[row * STILL_WIDTH + 2][0], 0,
        "the blur reached further than its radius"
    );
    assert_eq!(
        written[row * STILL_WIDTH + 62][0], 255,
        "the blur reached further than its radius"
    );
}

/// An inverted mask hides the rest of the picture instead of the shape.
#[test]
fn an_inverted_mask_hides_the_rest_of_the_picture() {
    let home = ScratchDir::new("invert");
    let source = home.join("picture.ppm");
    write_ppm(&source, STILL_WIDTH, STILL_HEIGHT);
    let output = home.join("inverted.ppm");

    let receipt = cli_ok(
        &home,
        &json!({
            "source": source,
            "output": output,
            "invert": true,
            "regions": [{
                "shape": "rectangle", "x": 0.5, "y": 0.5,
                "width": 0.4, "height": 0.4, "effect": "fill", "color": "#ff0000"
            }],
        }),
    );

    let total = (STILL_WIDTH * STILL_HEIGHT) as u64;
    assert_eq!(
        receipt["privacy"]["masked_pixels"],
        json!(total - RECTANGLE_PIXELS)
    );
    let (columns, rows) = rectangle_bounds(STILL_WIDTH, STILL_HEIGHT, 0.4);
    let (_, _, written) = read_ppm(&output);
    assert_eq!(written[0], [255, 0, 0], "the corner is not hidden");
    assert_eq!(
        written[rows[0] * STILL_WIDTH + columns[0]],
        still_pixel(columns[0], rows[0]),
        "the shape itself is hidden too"
    );
}

/// A PNG still keeps its shape and its alpha channel.
#[test]
fn a_png_picture_keeps_its_shape_and_its_alpha() {
    let home = ScratchDir::new("png");
    let source = home.join("picture.png");
    let mut pixels = Vec::with_capacity(STILL_WIDTH * STILL_HEIGHT);
    for y in 0..STILL_HEIGHT {
        for x in 0..STILL_WIDTH {
            pixels.push([
                (x * 4) as u8,
                (y * 5) as u8,
                30 + (x + y) as u8,
                if x < STILL_WIDTH / 2 { 255 } else { 128 },
            ]);
        }
    }
    write_rgba8_png(&source, STILL_WIDTH, STILL_HEIGHT, &pixels);
    let output = home.join("masked.png");

    let receipt = cli_ok(
        &home,
        &json!({
            "source": source,
            "output": output,
            "regions": [{
                "shape": "rectangle", "x": 0.5, "y": 0.5,
                "width": 0.4, "height": 0.4, "effect": "fill", "color": "#ff0000"
            }],
        }),
    );

    assert_eq!(receipt["container"], json!("png"));
    assert_eq!(receipt["width"], json!(STILL_WIDTH));
    assert_eq!(receipt["height"], json!(STILL_HEIGHT));
    assert_eq!(receipt["alpha"], json!(true));
    assert_eq!(receipt["privacy"]["masked_pixels"], json!(RECTANGLE_PIXELS));

    let written = fs::read(&output).expect("the picture is written");
    let (width, height, depth, colour) = read_png_ihdr(&written);
    assert_eq!((width, height), (STILL_WIDTH as u32, STILL_HEIGHT as u32));
    assert_eq!(depth, 8);
    assert_eq!(colour, 6, "the picture lost its alpha channel");

    // Read the picture back through the product's own reader: a pixelation
    // of one pixel blocks lays the picture down unchanged.
    let copy = home.join("copy.ppm");
    cli_ok(
        &home,
        &json!({
            "source": output,
            "output": copy,
            "regions": [{
                "shape": "rectangle", "x": 0.5, "y": 0.5,
                "width": 1.0, "height": 1.0, "effect": "pixelate", "block_size": 1
            }],
        }),
    );
    let (width, height, read) = read_ppm(&copy);
    assert_eq!((width, height), (STILL_WIDTH, STILL_HEIGHT));
    let (columns, rows) = rectangle_bounds(STILL_WIDTH, STILL_HEIGHT, 0.4);
    for y in 0..height {
        for x in 0..width {
            let source = pixels[y * width + x];
            // A plain picture holds the colour of the picture over black, so
            // the alpha the picture carries shows in the colour that is left.
            let expected = if columns.contains(&x) && rows.contains(&y) {
                over_black([255, 0, 0], source[3])
            } else {
                over_black(
                    [source[0], source[1], source[2]],
                    source[3],
                )
            };
            assert_eq!(read[y * width + x], expected, "the pixel {x},{y} came back wrong");
        }
    }
}

// ---------------------------------------------------------------------------
// The recording.
// ---------------------------------------------------------------------------

/// A real recording is masked frame by frame and keeps its sound, its
/// geometry and its timing.
#[test]
fn a_real_recording_is_masked_frame_by_frame_and_keeps_its_sound() {
    let home = ScratchDir::new("recording");
    let source = write_recording(&home);
    let before = sha256_hex(&fs::read(&source).unwrap());
    let output = home.join("masked.mp4");

    let receipt = cli_ok(
        &home,
        &json!({
            "source": source,
            "output": output,
            "regions": [{
                "shape": "rectangle", "x": 0.5, "y": 0.5,
                "width": 0.4, "height": 0.4, "effect": "fill", "color": "#ff0000"
            }],
        }),
    );

    assert_eq!(receipt["format"], json!("video"));
    assert_eq!(receipt["container"], json!("mp4"));
    assert_eq!(receipt["width"], json!(VIDEO_WIDTH));
    assert_eq!(receipt["height"], json!(VIDEO_HEIGHT));
    assert_eq!(receipt["frames"], json!(VIDEO_FRAMES as u64));
    assert_eq!(receipt["fps"], json!([VIDEO_FPS, 1]));
    assert_eq!(receipt["audio_preserved"], json!(true));
    assert_eq!(
        receipt["privacy"]["masked_pixels"],
        json!(RECTANGLE_PIXELS * VIDEO_FRAMES as u64)
    );

    // The clip that comes out carries the recording's pictures and its sound.
    let tracks = mp4::read_tracks(&output).expect("the masked clip reads back");
    let pictures: Vec<_> = tracks.iter().filter(|track| track.is_video()).collect();
    assert_eq!(pictures.len(), 1);
    assert_eq!(pictures[0].width, VIDEO_WIDTH);
    assert_eq!(pictures[0].height, VIDEO_HEIGHT);
    assert_eq!(pictures[0].sample_durations.len(), VIDEO_FRAMES as usize);
    let sound: Vec<_> = tracks.iter().filter(|track| track.is_audio()).collect();
    assert_eq!(sound.len(), 1, "the soundtrack did not ride through");
    assert!(!sound[0].sizes.is_empty(), "the soundtrack came back empty");

    // The mask stands on the frames of the clip.
    let frames = decode_frames(&output, 2);
    assert_eq!(frames.len(), 2);
    let (columns, rows) = rectangle_bounds(VIDEO_WIDTH as usize, VIDEO_HEIGHT as usize, 0.4);
    for frame in &frames {
        let inside = luma_at(frame, columns[columns.len() / 2], rows[rows.len() / 2]);
        // The mark of the recording walks across the top of the picture, so
        // the foot of the picture is clear of it.
        let outside = luma_at(frame, 2, VIDEO_HEIGHT as usize - 4);
        assert!(
            inside > 50,
            "the mask is not on the frame: {inside}"
        );
        assert!(outside < 50, "the mask spread over the frame: {outside}");
    }

    // The recording that came in is left exactly as it was.
    assert_eq!(sha256_hex(&fs::read(&source).unwrap()), before);
}

/// A region with a time range stands only on the frames it names.
#[test]
fn a_time_range_keeps_the_mask_off_the_other_frames() {
    let home = ScratchDir::new("time-range");
    let source = write_recording(&home);
    let output = home.join("ranged.mp4");

    let receipt = cli_ok(
        &home,
        &json!({
            "source": source,
            "output": output,
            "regions": [{
                "shape": "rectangle", "x": 0.5, "y": 0.5,
                "width": 0.4, "height": 0.4,
                "start_frame": 2, "end_frame": 6,
                "effect": "fill", "color": "#ff0000"
            }],
        }),
    );

    // Frames two to five, and no other.
    assert_eq!(
        receipt["privacy"]["masked_pixels"],
        json!(RECTANGLE_PIXELS * 4)
    );
    assert_eq!(receipt["privacy"]["active_regions"], json!(1));
    let frames = decode_frames(&output, VIDEO_FRAMES);
    let (columns, rows) = rectangle_bounds(VIDEO_WIDTH as usize, VIDEO_HEIGHT as usize, 0.4);
    for (index, frame) in frames.iter().enumerate() {
        let inside = luma_at(frame, columns[columns.len() / 2], rows[rows.len() / 2]);
        let masked = inside > 50;
        assert_eq!(
            masked,
            (2..6).contains(&index),
            "the mask stands on the wrong frame: {index}"
        );
    }
}

/// A keyframe moves the mask across the recording.
#[test]
fn a_keyframe_moves_the_mask_across_the_recording() {
    let home = ScratchDir::new("keyframe");
    let source = write_recording(&home);
    let output = home.join("moved.mp4");

    let receipt = cli_ok(
        &home,
        &json!({
            "source": source,
            "output": output,
            "regions": [{
                "shape": "rectangle", "x": 0.2, "y": 0.5,
                "width": 0.2, "height": 0.4,
                "keyframes": [
                    {"frame": 0, "x": 0.2},
                    {"frame": 9, "x": 0.8}
                ],
                "effect": "fill", "color": "#ff0000"
            }],
        }),
    );

    assert_eq!(receipt["regions"][0]["keyframes"], json!(2));
    let frames = decode_frames(&output, VIDEO_FRAMES);
    let first = &frames[0];
    let last = &frames[VIDEO_FRAMES - 1];
    // The mask stands near the left of the picture on the first frame and
    // near the right of it on the last.
    assert!(
        luma_at(first, 12, 24) > 50,
        "the mask did not start on the left: {}",
        luma_at(first, 12, 24)
    );
    assert!(
        luma_at(first, 52, 24) < 50,
        "the mask stood on the right too soon: {}",
        luma_at(first, 52, 24)
    );
    assert!(
        luma_at(last, 52, 24) > 50,
        "the mask did not reach the right: {}",
        luma_at(last, 52, 24)
    );
    assert!(
        luma_at(last, 12, 24) < 50,
        "the mask stayed on the left: {}",
        luma_at(last, 12, 24)
    );
}

// ---------------------------------------------------------------------------
// The served surface.
// ---------------------------------------------------------------------------

/// The served surface carries the operation and masks the same picture the
/// command line masks.
#[test]
fn the_served_surface_masks_the_same_picture() {
    let home = ScratchDir::new("served");
    let source = home.join("picture.ppm");
    write_ppm(&source, STILL_WIDTH, STILL_HEIGHT);
    let server = ServeHarness::start(&home);

    let names = server.tool_names();
    assert!(
        names.iter().any(|name| name == "privacy_pixelation"),
        "the catalog does not carry the operation: {names:?}"
    );
    let tool = server.tool("privacy_pixelation");
    assert_eq!(tool["description"].as_str().unwrap().contains("Privacy"), true);

    let output = home.join("served.ppm");
    let receipt = server.call_ok(json!({
        "source": source,
        "output": output,
        "regions": [{
            "shape": "rectangle", "x": 0.5, "y": 0.5,
            "width": 0.4, "height": 0.4, "effect": "fill", "color": "#ff0000"
        }],
    }));
    assert_eq!(receipt["privacy"]["masked_pixels"], json!(RECTANGLE_PIXELS));
    assert_eq!(receipt["width"], json!(STILL_WIDTH));

    let (_, _, written) = read_ppm(&output);
    let (columns, rows) = rectangle_bounds(STILL_WIDTH, STILL_HEIGHT, 0.4);
    assert_eq!(written[rows[0] * STILL_WIDTH + columns[0]], [255, 0, 0]);
    assert_eq!(written[0], still_pixel(0, 0));

    // The served surface refuses what the command line refuses.
    let refusal = server.call_err(json!({
        "source": source,
        "output": home.join("refused.ppm"),
        "shade": 1
    }));
    assert!(
        refusal.contains("Unknown privacy_pixelation field 'shade'"),
        "the refusal does not name the field: {refusal}"
    );
}

// ---------------------------------------------------------------------------
// The saved defaults.
// ---------------------------------------------------------------------------

/// The saved defaults reach the operation, and a default the engine cannot
/// read is refused where it is saved.
#[test]
fn the_saved_defaults_reach_the_operation() {
    let home = ScratchDir::new("settings");
    let source = home.join("picture.ppm");
    write_ppm(&source, STILL_WIDTH, STILL_HEIGHT);

    // The registry knows the operation and ships it with empty defaults.
    let untouched = settings_get(&home, "privacy_pixelation");
    assert_eq!(untouched["value"], json!("{}"));

    settings_set(
        &home,
        "privacy_pixelation",
        r##"{"regions":[{"shape":"ellipse","x":0.5,"y":0.5,"width":0.4,"height":0.4,"effect":"fill","color":"#ff0000"}]}"##,
    );
    let saved = settings_get(&home, "privacy_pixelation");
    assert_eq!(saved["origin"], json!("user override"));

    // The saved default masks the picture.
    let output = home.join("saved.ppm");
    let receipt = cli_ok(
        &home,
        &json!({
            "source": source,
            "output": output,
        }),
    );
    assert_eq!(receipt["regions"][0]["shape"], json!("ellipse"));
    let expected = ellipse_pixels(STILL_WIDTH, STILL_HEIGHT, 0.4);
    assert_eq!(receipt["privacy"]["masked_pixels"], json!(expected.len() as u64));

    // A request still outranks the saved default.
    let output = home.join("asked.ppm");
    let receipt = cli_ok(
        &home,
        &json!({
            "source": source,
            "output": output,
            "regions": [{
                "shape": "rectangle", "x": 0.5, "y": 0.5,
                "width": 0.4, "height": 0.4, "effect": "fill", "color": "#ff0000"
            }],
        }),
    );
    assert_eq!(receipt["regions"][0]["shape"], json!("rectangle"));
    assert_eq!(receipt["privacy"]["masked_pixels"], json!(RECTANGLE_PIXELS));

    // A saved default the engine cannot read is refused where it is saved.
    let refused = settings_set(
        &home,
        "privacy_pixelation",
        r#"{"regions":[{"shape":"triangle"}]}"#,
    );
    assert_eq!(refused.status.code(), Some(1));
    let message = String::from_utf8_lossy(&refused.stderr).into_owned();
    assert!(
        message.contains("shape carries \"triangle\""),
        "the refusal does not name the field: {message}"
    );
    assert_eq!(
        settings_get(&home, "privacy_pixelation")["value"],
        json!(r##"{"regions":[{"shape":"ellipse","x":0.5,"y":0.5,"width":0.4,"height":0.4,"effect":"fill","color":"#ff0000"}]}"##)
    );

    // The saved defaults may not carry the source or the output.
    let refused = settings_set(&home, "privacy_pixelation", r#"{"source":"/tmp/a.ppm"}"#);
    assert_eq!(refused.status.code(), Some(1));
    assert!(
        String::from_utf8_lossy(&refused.stderr).contains("Provide source with the operation"),
        "the refusal does not name the field"
    );
}

fn settings_set(dir: &Path, key: &str, value: &str) -> std::process::Output {
    bin_cmd(dir)
        .args(["--settings-set", &format!("{key}={value}")])
        .output()
        .expect("run disc-library --settings-set")
}

fn settings_get(dir: &Path, key: &str) -> Value {
    let output = bin_cmd(dir)
        .args(["--settings-get", key])
        .output()
        .expect("run disc-library --settings-get");
    assert!(
        output.status.success(),
        "the registry reads the setting: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    serde_json::from_slice(&output.stdout).unwrap()
}

// ---------------------------------------------------------------------------
// The refusals.
// ---------------------------------------------------------------------------

/// Every request the engine cannot run is refused with a message that names
/// what is wrong.
#[test]
fn a_request_the_engine_cannot_run_is_refused() {
    let home = ScratchDir::new("refusals");
    let source = home.join("picture.ppm");
    write_ppm(&source, STILL_WIDTH, STILL_HEIGHT);

    // A field the engine does not read.
    let refusal = cli_err(
        &home,
        &json!({
            "source": source,
            "output": home.join("a.ppm"),
            "shade": 1,
        }),
    );
    assert!(
        refusal.contains("Unknown privacy_pixelation field 'shade'"),
        "the refusal does not name the field: {refusal}"
    );

    // A region that reaches out of the picture.
    let refusal = cli_err(
        &home,
        &json!({
            "source": source,
            "output": home.join("b.ppm"),
            "regions": [{"shape": "rectangle", "width": 1.5, "height": 0.4}],
        }),
    );
    assert!(
        refusal.contains("regions[0].width"),
        "the refusal does not name the field: {refusal}"
    );

    // A shape the engine does not know.
    let refusal = cli_err(
        &home,
        &json!({
            "source": source,
            "output": home.join("c.ppm"),
            "regions": [{"shape": "triangle", "width": 0.4, "height": 0.4}],
        }),
    );
    assert!(
        refusal.contains("regions[0].shape"),
        "the refusal does not name the field: {refusal}"
    );

    // An output the engine cannot write.
    let refusal = cli_err(
        &home,
        &json!({
            "source": source,
            "output": home.join("d.txt"),
            "regions": [{"width": 0.4, "height": 0.4}],
        }),
    );
    assert!(
        refusal.contains("Privacy picture output must be a PNG, PPM, BMP, JPEG, or HDR file"),
        "the refusal does not name the container: {refusal}"
    );

    // A source that is not there.
    let refusal = cli_err(
        &home,
        &json!({
            "source": home.join("nowhere.ppm"),
            "output": home.join("e.ppm"),
            "regions": [{"width": 0.4, "height": 0.4}],
        }),
    );
    assert!(
        refusal.contains("could not be read"),
        "the refusal does not name the source: {refusal}"
    );

    // A picture that is already there is never written over.
    let output = home.join("f.ppm");
    cli_ok(
        &home,
        &json!({
            "source": source,
            "output": output,
            "regions": [{"width": 0.4, "height": 0.4}],
        }),
    );
    let refusal = cli_err(
        &home,
        &json!({
            "source": source,
            "output": output,
            "regions": [{"width": 0.4, "height": 0.4}],
        }),
    );
    assert!(
        refusal.contains("already exists"),
        "the refusal does not name the picture: {refusal}"
    );
}

// ---------------------------------------------------------------------------
// The widget.
// ---------------------------------------------------------------------------

/// The operations widget carries the operation and its fields.
#[test]
fn the_operations_widget_carries_the_operation() {
    const WIDGET: &str = include_str!("../design/widgets/widget.disc-library.operations.dzv3");
    let document: Value = serde_json::from_str(WIDGET).expect("the widget parses");
    assert_eq!(
        document["content_digest"].as_str(),
        Some(canonical_digest(WIDGET).as_str()),
        "the widget digest covers the document"
    );
    let entry = &document["controls"]["privacy_pixelation"];
    assert!(entry.is_object(), "the widget carries the operation");
    assert_eq!(entry["label"], json!("Privacy pixelation"));
    let raw_fields: Vec<&str> = entry["fields"]
        .as_array()
        .expect("the fields")
        .iter()
        .filter_map(Value::as_str)
        .collect();
    let fields: Vec<&str> = raw_fields
        .iter()
        .map(|field| field.split(':').next().unwrap_or(""))
        .collect();
    for field in [
        "source",
        "output",
        "regions",
        "keyframes",
        "invert",
        "feather",
        "workers",
        "bitrate_kbps",
    ] {
        assert!(fields.contains(&field), "the widget carries {field}: {entry}");
    }
    let regions_spec = raw_fields
        .iter()
        .find(|spec| spec.starts_with("regions:list:"))
        .expect("regions list spec");
    for col in ["start_seconds.float", "end_seconds.float", "start_frame.uint", "end_frame.uint"] {
        assert!(
            regions_spec.contains(col),
            "regions widget spec missing {col}: {regions_spec}"
        );
    }
    let keyframes_spec = raw_fields
        .iter()
        .find(|spec| spec.starts_with("keyframes:list:"))
        .expect("keyframes list spec");
    for col in [
        "region.uint",
        "frame.uint",
        "x.float",
        "y.float",
        "width.float",
        "height.float",
        "rotation.float",
        "feather.float",
        "block_size.uint",
        "blur_radius.float",
        "color.text",
        "effect.text",
    ] {
        assert!(
            keyframes_spec.contains(col),
            "keyframes widget spec missing {col}: {keyframes_spec}"
        );
    }
}

// ---------------------------------------------------------------------------
// Regression tests for audit findings: high-bit/HDR precision, no artificial
// caps, truthful workers, additional still formats, and memory accounting.
// ---------------------------------------------------------------------------

/// Write a real 16-bit RGBA PNG with an HDR cICP chunk (BT.2020 PQ).
fn write_rgba16_hdr_png(path: &Path, width: usize, height: usize, pixels: &[[u16; 4]]) {
    assert_eq!(pixels.len(), width * height);
    let mut raw = Vec::with_capacity(height * (1 + width * 8));
    for y in 0..height {
        raw.push(0);
        for x in 0..width {
            for ch in pixels[y * width + x] {
                raw.extend_from_slice(&ch.to_be_bytes());
            }
        }
    }
    let mut out = Vec::new();
    out.extend_from_slice(b"\x89PNG\r\n\x1a\n");
    let mut ihdr = [0u8; 13];
    ihdr[0..4].copy_from_slice(&(width as u32).to_be_bytes());
    ihdr[4..8].copy_from_slice(&(height as u32).to_be_bytes());
    ihdr[8] = 16;
    ihdr[9] = 6;
    push_png_chunk(&mut out, b"IHDR", &ihdr);
    // BT.2020 primaries (9), PQ transfer (16), identity matrix (0), full range (1).
    push_png_chunk(&mut out, b"cICP", &[9, 16, 0, 1]);
    push_png_chunk(&mut out, b"IDAT", &zlib_stored(&raw));
    push_png_chunk(&mut out, b"IEND", &[]);
    fs::write(path, out).expect("16-bit HDR PNG written");
}

/// Read a 16-bit P6 PPM (`maxval = 65535`) directly from disk.
fn read_ppm16(path: &Path) -> (usize, usize, Vec<[u16; 3]>) {
    let bytes = fs::read(path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    let mut at = 0usize;
    let mut tokens = Vec::new();
    while tokens.len() < 4 {
        while at < bytes.len() && bytes[at].is_ascii_whitespace() {
            at += 1;
        }
        let start = at;
        while at < bytes.len() && !bytes[at].is_ascii_whitespace() {
            at += 1;
        }
        tokens.push(String::from_utf8(bytes[start..at].to_vec()).unwrap());
    }
    assert_eq!(tokens[0], "P6");
    let width: usize = tokens[1].parse().unwrap();
    let height: usize = tokens[2].parse().unwrap();
    assert_eq!(tokens[3], "65535", "expected 16-bit P6 PPM maxval 65535");
    at += 1;
    let need = width * height;
    assert_eq!(bytes.len() - at, need * 6);
    let pixels = (0..need)
        .map(|i| {
            let off = at + i * 6;
            [
                u16::from_be_bytes([bytes[off], bytes[off + 1]]),
                u16::from_be_bytes([bytes[off + 2], bytes[off + 3]]),
                u16::from_be_bytes([bytes[off + 4], bytes[off + 5]]),
            ]
        })
        .collect();
    (width, height, pixels)
}

/// Extract a named PNG chunk payload directly from PNG bytes.
fn find_png_chunk<'a>(bytes: &'a [u8], kind: &[u8; 4]) -> Option<&'a [u8]> {
    let mut pos = 8usize;
    while pos + 12 <= bytes.len() {
        let len = u32::from_be_bytes([bytes[pos], bytes[pos + 1], bytes[pos + 2], bytes[pos + 3]])
            as usize;
        let tag = &bytes[pos + 4..pos + 8];
        let payload_start = pos + 8;
        let payload_end = payload_start + len;
        if payload_end + 4 > bytes.len() {
            break;
        }
        if tag == kind {
            return Some(&bytes[payload_start..payload_end]);
        }
        pos = payload_end + 4;
    }
    None
}

#[test]
fn a_sixteen_bit_hdr_png_preserves_depth_alpha_and_cicp_metadata() {
    let home = ScratchDir::new("png16-hdr");
    let source = home.join("hdr16.png");
    let (width, height) = (16usize, 16usize);
    let mut pixels = Vec::with_capacity(width * height);
    for y in 0..height {
        for x in 0..width {
            pixels.push([
                0x1234 + (x as u16) * 7,
                0x5678 + (y as u16) * 11,
                0x9abc,
                0x8045,
            ]);
        }
    }
    write_rgba16_hdr_png(&source, width, height, &pixels);
    let output = home.join("masked16.png");

    let receipt = cli_ok(
        &home,
        &json!({
            "source": source,
            "output": output,
            "regions": [{
                "shape": "rectangle",
                "x": 0.5,
                "y": 0.5,
                "width": 0.5,
                "height": 0.5,
                "effect": "fill",
                "color": "#ff0000"
            }]
        }),
    );

    assert_eq!(receipt["bit_depth"], json!(16));
    assert_eq!(receipt["hdr"], json!(true));
    assert_eq!(receipt["alpha"], json!(true));
    assert_eq!(receipt["privacy"]["bit_depth"], json!(16));
    assert_eq!(receipt["privacy"]["precision"], json!("u16"));

    let written = fs::read(&output).expect("output PNG");
    let (ow, oh, depth, colour) = read_png_ihdr(&written);
    assert_eq!((ow, oh, depth, colour), (16, 16, 16, 6));
    assert_eq!(
        find_png_chunk(&written, b"cICP"),
        Some(&[9u8, 16, 0, 1][..]),
        "output PNG must preserve exact HDR cICP chunk"
    );

    // Round-trip through 16-bit PPM to verify exact 16-bit samples & 16-bit alpha.
    let copy16 = home.join("copy16.ppm");
    let copy_receipt = cli_ok(
        &home,
        &json!({
            "source": output,
            "output": copy16,
            "regions": []
        }),
    );
    assert_eq!(copy_receipt["bit_depth"], json!(16));
    let (cw, ch, decoded) = read_ppm16(&copy16);
    assert_eq!((cw, ch), (width, height));
    let over_black16 = |ch_val: u16, alpha: u16| -> u16 {
        (f64::from(ch_val) * (f64::from(alpha) / 65535.0))
            .round()
            .clamp(0.0, 65535.0) as u16
    };
    assert_eq!(
        decoded[0],
        [
            over_black16(pixels[0][0], 0x8045),
            over_black16(pixels[0][1], 0x8045),
            over_black16(pixels[0][2], 0x8045),
        ],
        "unmasked corner must retain full 16-bit precision and alpha"
    );
    let mid = 8 * width + 8;
    assert_eq!(
        decoded[mid],
        [over_black16(65535, 0x8045), 0, 0],
        "masked center must retain full 16-bit fill and original 16-bit alpha"
    );
}

#[test]
fn a_sixteen_bit_ppm_preserves_sixteen_bit_precision() {
    let home = ScratchDir::new("ppm16");
    let source = home.join("source16.ppm");
    let (width, height) = (16usize, 16usize);
    let mut raw = format!("P6\n{width} {height}\n65535\n").into_bytes();
    for y in 0..height {
        for x in 0..width {
            let r = 0x1023u16 + (x as u16) * 13;
            let g = 0x2045u16 + (y as u16) * 17;
            let b = 0x3067u16;
            raw.extend_from_slice(&r.to_be_bytes());
            raw.extend_from_slice(&g.to_be_bytes());
            raw.extend_from_slice(&b.to_be_bytes());
        }
    }
    fs::write(&source, &raw).unwrap();
    let output = home.join("masked16.ppm");

    let receipt = cli_ok(
        &home,
        &json!({
            "source": source,
            "output": output,
            "regions": [{
                "shape": "rectangle",
                "x": 0.5,
                "y": 0.5,
                "width": 0.5,
                "height": 0.5,
                "effect": "fill",
                "color": "#00ff00"
            }]
        }),
    );
    assert_eq!(receipt["bit_depth"], json!(16));
    assert_eq!(receipt["privacy"]["bit_depth"], json!(16));
    let (ow, oh, decoded) = read_ppm16(&output);
    assert_eq!((ow, oh), (width, height));
    assert_eq!(decoded[0], [0x1023, 0x2045, 0x3067]);
    let mid = 8 * width + 8;
    assert_eq!(decoded[mid], [0, 65535, 0]);
}

#[test]
fn a_radiance_hdr_picture_preserves_scene_referred_values_above_one() {
    let home = ScratchDir::new("radiance-hdr");
    let source = home.join("scene.hdr");
    let (width, height) = (16u32, 16u32);
    let pixels = vec![[8.0f64, 2.5, 0.5]; (width * height) as usize];
    let encoded = disc_library::radiance_hdr::encode_frame(&pixels, width, height, true, 1.0, true);
    fs::write(&source, encoded.as_bytes()).unwrap();
    let output = home.join("masked.hdr");

    let receipt = cli_ok(
        &home,
        &json!({
            "source": source,
            "output": output,
            "regions": [{
                "shape": "rectangle",
                "x": 0.5,
                "y": 0.5,
                "width": 0.5,
                "height": 0.5,
                "effect": "fill",
                "color": "#000000"
            }]
        }),
    );
    assert_eq!(receipt["bit_depth"], json!(32));
    assert_eq!(receipt["hdr"], json!(true));
    assert_eq!(receipt["privacy"]["precision"], json!("f64_hdr"));

    let out_bytes = fs::read(&output).unwrap();
    let decoded = disc_library::radiance_hdr::decode(&out_bytes).expect("decode masked HDR");
    assert_eq!((decoded.width, decoded.height), (16, 16));
    // Corner outside mask preserves HDR light > 1.0 without clipping.
    assert!(decoded.pixels[0][0] > 7.5 && decoded.pixels[0][0] < 8.5);
    assert!(decoded.pixels[0][1] > 2.2 && decoded.pixels[0][1] < 2.8);
    // Center inside mask is filled to black.
    let mid = 8 * 16 + 8;
    assert!(decoded.pixels[mid][0] < 0.01);
}

#[test]
fn a_sixteen_bit_hdr_video_clip_preserves_high_bit_precision_and_alpha() {
    let home = ScratchDir::new("video-16bit-hdr");
    let source = home.join("hdr16.mov");
    let (width, height) = (16u32, 16u32);
    let mut writer = mp4::Mp4Writer::create(
        &source,
        width,
        height,
        24,
        &types::MediaTags::default(),
        &[],
    )
    .expect("create 16-bit MOV");
    writer.set_brand(mp4::Mp4Brand::QuickTime);
    writer.set_picture_rate(24, 1).unwrap();
    writer.set_color_info(9, 16, 9, true); // BT.2020 PQ HDR
    writer.set_video_codec(*b"b64a", [0; 4], Vec::new());
    writer.set_video_sample_depth(0x0040);

    // Pack two 16-bit ARGB (b64a) frames with fine 16-bit values & non-trivial alpha.
    let mut b64a_frame = Vec::with_capacity((width * height * 8) as usize);
    for y in 0..height {
        for x in 0..width {
            let a = 0x8045u16;
            let r = 0x1234u16 + (x as u16) * 5;
            let g = 0x4321u16 + (y as u16) * 9;
            let b = 0x7654u16;
            b64a_frame.extend_from_slice(&a.to_be_bytes());
            b64a_frame.extend_from_slice(&r.to_be_bytes());
            b64a_frame.extend_from_slice(&g.to_be_bytes());
            b64a_frame.extend_from_slice(&b.to_be_bytes());
        }
    }
    writer.write_video_sample(&b64a_frame, true).unwrap();
    writer.write_video_sample(&b64a_frame, true).unwrap();
    writer.finish().unwrap();

    let output = home.join("masked_hdr16.mov");
    let receipt = cli_ok(
        &home,
        &json!({
            "source": source,
            "output": output,
            "regions": [{
                "shape": "rectangle",
                "x": 0.5,
                "y": 0.5,
                "width": 0.5,
                "height": 0.5,
                "effect": "fill",
                "color": "#ff0000"
            }]
        }),
    );

    assert_eq!(receipt["bit_depth"], json!(16));
    assert_eq!(receipt["hdr"], json!(true));
    assert_eq!(receipt["codec"], json!("b64a"));
    assert_eq!(receipt["alpha"], json!(true));
    assert_eq!(receipt["frames"], json!(2));
    assert_eq!(receipt["privacy"]["precision"], json!("u16"));

    // Read output b64a sample directly and confirm exact 16-bit samples & alpha.
    let tracks = mp4::read_tracks(&output).expect("read output MOV tracks");
    let video = tracks.iter().find(|t| t.is_video()).expect("video track");
    let mut file = fs::File::open(&output).unwrap();
    let sample0 = mp4::read_sample(&mut file, video, 0).expect("sample 0");
    assert_eq!(sample0.len(), b64a_frame.len());
    let px = |idx: usize| -> [u16; 4] {
        let off = idx * 8;
        [
            u16::from_be_bytes([sample0[off], sample0[off + 1]]),
            u16::from_be_bytes([sample0[off + 2], sample0[off + 3]]),
            u16::from_be_bytes([sample0[off + 4], sample0[off + 5]]),
            u16::from_be_bytes([sample0[off + 6], sample0[off + 7]]),
        ]
    };
    assert_eq!(px(0), [0x8045, 0x1234, 0x4321, 0x7654]);
    let mid = (8 * width + 8) as usize;
    assert_eq!(px(mid), [0x8045, 65535, 0, 0]);
}

#[test]
fn large_block_size_blur_radius_and_feather_and_truthful_workers_work_over_cli_and_rpc() {
    let home = ScratchDir::new("no-caps-workers");
    let source = home.join("tiny.ppm");
    write_ppm(&source, 16, 4);
    let server = ServeHarness::start(&home);

    // 4-row image with workers=16 must truthfully report workers=4 (not 16)
    // and accept block_size=4097, blur_radius=600, feather=600 without caps.
    let cli_out = home.join("cli_out.ppm");
    let cli_receipt = cli_ok(
        &home,
        &json!({
            "source": source,
            "output": cli_out,
            "feather": 600.0,
            "workers": 16,
            "regions": [
                {
                    "shape": "rectangle",
                    "x": 0.5,
                    "y": 0.5,
                    "width": 1.0,
                    "height": 1.0,
                    "effect": "pixelate",
                    "block_size": 4097
                },
                {
                    "shape": "rectangle",
                    "x": 0.5,
                    "y": 0.5,
                    "width": 1.0,
                    "height": 1.0,
                    "effect": "blur",
                    "blur_radius": 600.0
                }
            ]
        }),
    );
    assert_eq!(cli_receipt["privacy"]["workers"], json!(4));
    assert_eq!(cli_receipt["privacy"]["requested_workers"], json!(16));
    assert!(cli_receipt["privacy"]["reserved_bytes"].as_u64().unwrap_or(0) > 0);
    assert!(cli_out.is_file());

    let rpc_out = home.join("rpc_out.bmp");
    let rpc_receipt = server.call_ok(json!({
        "source": source,
        "output": rpc_out,
        "feather": 600.0,
        "workers": 16,
        "regions": [{
            "shape": "rectangle",
            "x": 0.5,
            "y": 0.5,
            "width": 1.0,
            "height": 1.0,
            "effect": "pixelate",
            "block_size": 4097
        }]
    }));
    assert_eq!(rpc_receipt["container"], json!("bmp"));
    assert_eq!(rpc_receipt["privacy"]["workers"], json!(4));
    assert!(rpc_out.is_file());
}
