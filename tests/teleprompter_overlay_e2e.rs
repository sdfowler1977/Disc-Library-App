//! Teleprompter overlay: a script that scrolls up over a picture, exercised
//! end to end over the command line and the served RPC surface.
//!
//! The fixture is a real recording written by the product's own encoder: an
//! H.264 picture with an AAC soundtrack. The prompter is burned into it with
//! the product's own renderer and read back with the product's own decoder, so
//! the picture is proved to survive the trip rather than merely reported. The
//! live session is driven from both surfaces, and every refusal is checked
//! for the scope it claims.

#![allow(dead_code)]

use std::fs;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

use serde_json::{json, Value};

use disc_library::media_pipeline::aac::{AacEncoder, AacPcmStream};
use disc_library::media_pipeline::analysis;
use disc_library::media_pipeline::compute::ComputeTopology;
use disc_library::media_pipeline::h264::{DecodedYuvFrame, H264EncoderConfig, RealH264Encoder};
use disc_library::media_pipeline::hevc::HevcPrecisionIntraEncoder;
use disc_library::media_pipeline::mp4::{self, AudioTrackSpec, Mp4Writer};
use disc_library::media_pipeline::types::{MediaTags, MemoryPolicy};
use disc_library::time_remap::{ChromaSubsampling, ColorMetadata, YuvPicture};

const WIDTH: u32 = 640;
const HEIGHT: u32 = 360;
const FPS: u32 = 30;
const FRAMES: usize = 60;

/// The script the prompter scrolls.
const SCRIPT: &str = "WELCOME TO THE SHOW\nSOMEONE SAYS SOMETHING ELSE\nAND THE SHOW GOES ON";

static SCRATCH_SEQ: AtomicU64 = AtomicU64::new(0);

/// A fresh folder inside the build tree, removed when the guard drops.
struct Scratch(PathBuf);

impl Scratch {
    fn new(label: &str) -> Self {
        let seq = SCRATCH_SEQ.fetch_add(1, Ordering::SeqCst);
        let base = std::env::var_os("CARGO_TARGET_DIR")
            .map(PathBuf::from)
            .unwrap_or_else(|| Path::new(env!("CARGO_MANIFEST_DIR")).join("target"));
        let path = base
            .join("teleprompter-scratch")
            .join(format!("{label}-{}-{seq}", std::process::id()));
        let _ = fs::remove_dir_all(&path);
        fs::create_dir_all(&path).expect("the scratch folder is created");
        Scratch(path)
    }

    fn path(&self) -> &Path {
        &self.0
    }
}

impl std::ops::Deref for Scratch {
    type Target = Path;

    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn scratch(label: &str) -> Scratch {
    Scratch::new(label)
}

/// Builds the product command with the environment the tests run in.
fn process(dir: &Path) -> Command {
    let mut command = Command::new(env!("CARGO_BIN_EXE_disc-library"));
    command.env("DISC_LIBRARY_DATA", dir);
    command.env("XDG_DATA_HOME", dir.join("xdg"));
    command.env("CUDA_VISIBLE_DEVICES", "");
    command.env("LIBVA_DRIVERS_PATH", "/nonexistent");
    command
}

/// Runs one teleprompter request over the command line and answers with the
/// receipt.
fn operation(dir: &Path, request: Value) -> Value {
    let output = process(dir)
        .args(["--teleprompter-overlay", &request.to_string()])
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "{request}: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    serde_json::from_slice(&output.stdout)
        .unwrap_or_else(|error| panic!("{request} gave no JSON receipt: {error}"))
}

/// Runs one teleprompter request over the command line and answers with the
/// refusal.
fn refused(dir: &Path, request: Value) -> String {
    let output = process(dir)
        .args(["--teleprompter-overlay", &request.to_string()])
        .output()
        .unwrap();
    assert_eq!(
        output.status.code(),
        Some(1),
        "the product must refuse {request}: {}",
        String::from_utf8_lossy(&output.stdout)
    );
    String::from_utf8_lossy(&output.stderr).to_string()
}

// ---------------------------------------------------------------------------
// Fixture: a real recording with a real soundtrack.
// ---------------------------------------------------------------------------

/// Writes a real H.264 recording with an AAC soundtrack and answers with its
/// path.
fn write_recording(dir: &Path) -> PathBuf {
    let path = dir.join("recording.mp4");
    let width = WIDTH as usize;
    let height = HEIGHT as usize;
    let config = H264EncoderConfig::new(width, height, FPS, 900);
    let mut encoder = RealH264Encoder::with_config(config);
    let topology = ComputeTopology::discover(MemoryPolicy::Standard, false);
    let mut writer = Mp4Writer::create(&path, WIDTH, HEIGHT, FPS, &MediaTags::default(), &[])
        .expect("the recording writer creates");
    writer.set_picture_rate(FPS, 1).expect("picture rate");
    writer.set_video_config(encoder.avcc_record());
    let chroma_width = width / 2;
    let chroma_height = height / 2;
    for frame in 0..FRAMES {
        let mut y = vec![0u8; width * height];
        for row in 0..height {
            for column in 0..width {
                y[row * width + column] = (40 + ((row * 3 + column + frame * 7) % 160)) as u8;
            }
        }
        let u = vec![(112 + (frame % 16)) as u8; chroma_width * chroma_height];
        let v = vec![(144 - (frame % 16)) as u8; chroma_width * chroma_height];
        let pts_us = (frame as u64) * 1_000_000 / u64::from(FPS);
        let (sample, _) = encoder.encode_yuv420p(&topology, &y, &u, &v, pts_us, frame == 0);
        writer
            .write_video_sample(&sample.avcc_sample, sample.keyframe)
            .expect("video sample written");
    }
    let rate = 44_100u32;
    let channels = 1u16;
    let mut pcm = Vec::new();
    let total_samples = (FRAMES as f64 / f64::from(FPS) * f64::from(rate)) as usize;
    for sample in 0..total_samples {
        let value = ((2.0 * std::f32::consts::PI * 440.0 * sample as f32 / rate as f32).sin()
            * 18_000.0) as i16;
        for _ in 0..channels {
            pcm.push(value);
        }
    }
    let audio_encoder = AacEncoder::new(rate, channels, 128);
    let track = writer.add_audio(AudioTrackSpec::aac(
        "Sound 1",
        *b"eng",
        rate,
        channels,
        audio_encoder.audio_specific_config(),
    ));
    let mut stream = AacPcmStream::new(audio_encoder);
    for packet in stream.push(&pcm) {
        writer.set_audio_frame_samples(track, packet.samples_per_channel);
        writer
            .write_audio_sample(track, &packet.data)
            .expect("audio sample written");
    }
    for packet in stream.finish() {
        writer.set_audio_frame_samples(track, packet.samples_per_channel);
        writer
            .write_audio_sample(track, &packet.data)
            .expect("tail audio sample written");
    }
    writer.finish().expect("the recording finishes");
    path
}

/// Writes a short playable 10-bit HEVC recording with the product encoder.
fn write_ten_bit_recording(dir: &Path) -> PathBuf {
    let path = dir.join("ten-bit-source.mp4");
    let (width, height) = (320usize, 180usize);
    let color = ColorMetadata::bt709();
    let mut encoder = HevcPrecisionIntraEncoder::new(
        width,
        height,
        (FPS, 1),
        10,
        ChromaSubsampling::Yuv420,
        color,
    )
    .expect("the product creates a 10-bit encoder");
    let mut writer = Mp4Writer::create(
        &path,
        width as u32,
        height as u32,
        FPS,
        &MediaTags::default(),
        &[],
    )
    .expect("the 10-bit recording writer creates");
    writer.set_picture_rate(FPS, 1).expect("picture rate");
    writer.set_video_codec(*b"hvc1", *b"hvcC", encoder.hvcc());
    for frame in 0..2usize {
        let y = (0..width * height)
            .map(|index| (211 + (index * 13 + frame * 17) % 700) as u16)
            .collect();
        let u = vec![493 + frame as u16; (width / 2) * (height / 2)];
        let v = vec![547 + frame as u16; (width / 2) * (height / 2)];
        let picture = YuvPicture::new(
            width as u32,
            height as u32,
            10,
            ChromaSubsampling::Yuv420,
            color,
            y,
            u,
            v,
            None,
        )
        .expect("the source picture matches 10-bit 4:2:0 geometry");
        let (sample, _) = encoder
            .encode_idr_hvcc_rc(&picture)
            .expect("the source picture encodes");
        writer
            .write_video_sample(&sample, true)
            .expect("the source picture is written");
    }
    writer.finish().expect("the 10-bit source finishes");
    path
}

/// Counts the bright pixels of the lower part of one decoded picture.
fn bright_pixels(frame: &DecodedYuvFrame) -> usize {
    let top = frame.height * 4 / 5;
    let mut count = 0;
    for row in top..frame.height {
        for column in 0..frame.width {
            if frame.y[row * frame.width + column] >= 190 {
                count += 1;
            }
        }
    }
    count
}

/// A digest of the lower part of one decoded picture, so two pictures can be
/// compared for the same pixels.
fn band_digest(frame: &DecodedYuvFrame) -> u64 {
    let top = frame.height * 4 / 5;
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    for row in top..frame.height {
        for column in 0..frame.width {
            hash ^= u64::from(frame.y[row * frame.width + column]);
            hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
        }
    }
    hash
}

/// Decodes a file with the product's own software decoder.
fn decode(path: &Path) -> analysis::VideoTrack {
    analysis::decode_video_software(path).unwrap_or_else(|error| panic!("{path:?}: {error}"))
}

/// A dark, stationary picture makes the script the only source of movement.
fn short_recording(dir: &Path, clock: u32, durations: &[u32]) -> PathBuf {
    short_movie(dir, clock, durations, false)
}

fn short_movie(dir: &Path, clock: u32, durations: &[u32], sound: bool) -> PathBuf {
    let path = dir.join("clock.mp4");
    let (w, h) = (320, 180);
    let config = H264EncoderConfig::new_rational(w, h, clock, durations[0], 900);
    let mut writer = Mp4Writer::create(
        &path,
        w as u32,
        h as u32,
        config.fps,
        &MediaTags::default(),
        &[],
    )
    .unwrap();
    let mut encoder = RealH264Encoder::with_config(config);
    let topology = ComputeTopology::discover(MemoryPolicy::Standard, false);
    writer.set_picture_rate(clock, durations[0]).unwrap();
    writer.set_video_config(encoder.avcc_record());
    let y = vec![30; w * h];
    let chroma = vec![128; w * h / 4];
    let mut ticks = 0u64;
    for &delta in durations {
        let pts = ticks * 1_000_000 / u64::from(clock);
        let (sample, _) = encoder
            .try_encode_yuv420p(&topology, &y, &chroma, &chroma, pts, ticks == 0)
            .unwrap();
        writer
            .write_video_sample(&sample.avcc_sample, sample.keyframe)
            .unwrap();
        ticks += u64::from(delta);
    }
    writer.set_video_durations(durations).unwrap();
    if sound {
        let aac = AacEncoder::new(48_000, 1, 128);
        let main = writer.add_audio(AudioTrackSpec::aac(
            "Dialogue",
            *b"eng",
            48_000,
            1,
            aac.audio_specific_config(),
        ));
        writer.set_audio_default(main, false);
        let mut stream = AacPcmStream::new(aac);
        let mut packets = stream.push(&[750; 4096]);
        packets.extend(stream.finish());
        for packet in packets {
            writer.set_audio_frame_samples(main, packet.samples_per_channel);
            writer.write_audio_sample(main, &packet.data).unwrap();
        }
        let alternate = writer.add_audio(AudioTrackSpec::pcm(
            "Commentary",
            *b"fra",
            44_100,
            2,
            mp4::PcmDepth::Bits24,
        ));
        writer.set_audio_default(alternate, true);
        writer.set_audio_lead_ms(alternate, 7);
        writer.set_audio_media_start(alternate, 10).unwrap();
        for frames in [1000, 1010, 900] {
            writer
                .write_pcm_samples(alternate, &vec![0.375; 2 * frames])
                .unwrap();
        }
    }
    writer.finish().unwrap();
    path
}

fn video_track(path: &Path) -> disc_library::media_pipeline::mp4::Mp4Track {
    disc_library::media_pipeline::mp4::read_tracks(path)
        .unwrap()
        .into_iter()
        .find(|track| track.handler == *b"vide")
        .unwrap()
}

fn decode_png_rgba(bytes: &[u8]) -> Result<disc_library::web_page::Picture, String> {
    let image = disc_library::jpeg2000::image_io::decode_png_with_options(bytes, true)?;
    let count = image.width * image.height;
    let to_u8 = |comp: &disc_library::jpeg2000::codestream::Component, idx: usize| -> u8 {
        let value = comp.samples[idx];
        if comp.bit_depth > 8 {
            (value >> (comp.bit_depth - 8)) as u8
        } else {
            value as u8
        }
    };
    let mut pixels = Vec::with_capacity(count);
    for i in 0..count {
        let r = to_u8(&image.components[0], i);
        let g = image.components.get(1).map_or(r, |c| to_u8(c, i));
        let b = image.components.get(2).map_or(r, |c| to_u8(c, i));
        let a = image.components.get(3).map_or(255, |c| to_u8(c, i));
        pixels.push(disc_library::web_page::Rgba { r, g, b, a });
    }
    Ok(disc_library::web_page::Picture {
        width: image.width as u32,
        height: image.height as u32,
        pixels,
    })
}

fn live_pixels(response: &Value) -> Vec<disc_library::web_page::Rgba> {
    let frame = &response["frame"];
    let bytes = fs::read(frame["path"].as_str().unwrap()).unwrap();
    assert_eq!(frame["bytes"], bytes.len());
    assert_eq!(frame["elapsed_ms"], response["session"]["elapsed_ms"]);
    let image = decode_png_rgba(&bytes).unwrap();
    assert_eq!((image.width, image.height), (320, 180));
    assert_eq!(image.pixels[0].a, 0);
    assert!(image.pixels.iter().any(|p| p.a > 0 && p.a < 255));
    assert!(
        image
            .pixels
            .iter()
            .filter(|p| p.a == 255 && p.r > 240)
            .count()
            > 100
    );
    image.pixels
}

// ---------------------------------------------------------------------------
// The served RPC surface.
// ---------------------------------------------------------------------------

struct Serve {
    child: Child,
    port: u16,
    key: String,
}

impl Serve {
    fn start_in(data: &Path) -> Self {
        fs::create_dir_all(data).unwrap();
        fs::write(
            data.join("settings"),
            "\n1080\nfalse\nfalse\ntrue\nfalse\n\n\nfalse\ntrue\nfalse\nfalse\ncpu\nfalse\n\n",
        )
        .unwrap();
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        drop(listener);
        let mut command = Command::new(env!("CARGO_BIN_EXE_disc-library"));
        command
            .arg("--serve")
            .arg(port.to_string())
            .env("DISC_LIBRARY_DATA", data)
            .env("XDG_DATA_HOME", data.join("xdg"))
            .env("CUDA_VISIBLE_DEVICES", "")
            .env("LIBVA_DRIVERS_PATH", "/nonexistent")
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());
        let mut child = command.spawn().unwrap();
        let mut address = String::new();
        BufReader::new(child.stdout.take().unwrap())
            .read_line(&mut address)
            .unwrap();
        assert!(
            address.starts_with("http://127.0.0.1:"),
            "unexpected serve output: {address:?}"
        );
        let key = fs::read_to_string(data.join("server.key")).unwrap();
        Self { child, port, key }
    }

    fn exchange(&self, request: Value) -> Vec<u8> {
        let body = request.to_string();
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
        let mut response = Vec::new();
        stream.read_to_end(&mut response).unwrap();
        let split = response
            .windows(4)
            .position(|window| window == b"\r\n\r\n")
            .expect("HTTP response header separator");
        response[split + 4..].to_vec()
    }

    fn raw_rpc(&self, request: Value) -> Value {
        serde_json::from_slice(&self.exchange(request)).unwrap()
    }

    fn rpc(&self, request: Value) -> Value {
        let reply = self.raw_rpc(request);
        assert!(reply.get("error").is_none(), "RPC protocol error: {reply}");
        reply["result"].clone()
    }

    fn call(&self, name: &str, arguments: Value) -> Value {
        self.rpc(json!({
            "jsonrpc": "2.0",
            "id": 1,
            "method": "tools/call",
            "params": {"name": name, "arguments": arguments},
        }))
    }

    fn structured(&self, name: &str, arguments: Value) -> Value {
        let result = self.call(name, arguments);
        assert_eq!(result["isError"], false, "RPC {name} failed: {result}");
        result["structuredContent"].clone()
    }
}

impl Drop for Serve {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

// ---------------------------------------------------------------------------
// The operation reports what it read.
// ---------------------------------------------------------------------------

#[test]
fn the_operation_reports_its_configuration() {
    let dir = scratch("report");
    let receipt = operation(dir.path(), json!({"action": "report"}));
    assert_eq!(receipt["operation"], json!("teleprompter_overlay"));
    assert_eq!(
        receipt["actions"],
        json!([
            "report", "preview", "render", "start", "pause", "resume", "restart", "status", "stop"
        ])
    );
    assert_eq!(receipt["alignments"], json!(["left", "center", "right"]));
    assert_eq!(receipt["codecs"], json!(["h264", "hevc"]));
    assert_eq!(receipt["containers"], json!(["mp4", "mov"]));
    let config = &receipt["config"];
    assert_eq!(config["alignment"], json!("center"));
    assert_eq!(config["font_size"], json!(6));
    assert_eq!(config["text_color"], json!("#FFFFFF"));
    assert_eq!(config["mirror"], json!(false));

    // A request changes the configuration the report answers with.
    let tuned = operation(
        dir.path(),
        json!({"action": "report", "speed": 2.5, "alignment": "left", "mirror": true}),
    );
    assert_eq!(tuned["config"]["speed"], json!(2.5));
    assert_eq!(tuned["config"]["alignment"], json!("left"));
    assert_eq!(tuned["config"]["mirror"], json!(true));
}

#[test]
fn saved_rates_and_margins_are_overridable_at_runtime() {
    let dir = scratch("settings");
    for (field, value) in [
        ("margin_left", 9000),
        ("margin_right", 9100),
        ("margin_top", 9200),
        ("margin_bottom", 9300),
        ("bitrate_kbps", 250000),
        ("fps", 600),
        ("fps_den", 2),
    ] {
        let saved = process(&dir)
            .arg("--settings-set")
            .arg(format!("teleprompter_overlay.{field}={value}"))
            .output()
            .unwrap();
        assert!(
            saved.status.success(),
            "{}",
            String::from_utf8_lossy(&saved.stderr)
        );
        assert_eq!(
            operation(&dir, json!({"action":"report"}))["config"][field],
            value
        );
    }
    let source = short_recording(&dir, 150, &[1, 1]);
    let output = dir.join("adjusted.mp4");
    let render = operation(
        &dir,
        json!({
            "action":"render", "source":source, "output":output, "text":"ON AIR",
            "margin_left":4, "margin_right":4, "margin_top":4, "margin_bottom":4,
        }),
    );
    assert_eq!(render["bitrate_kbps"], 250000);
    assert_eq!(render["frames"], 4);
    let track = video_track(&output);
    assert_eq!(track.timescale, 300 * track.sample_delta);
    assert_eq!(decode(&output).frames.len(), 4);
    assert_eq!(
        operation(&dir, json!({"action":"report","fps":1,"bitrate_kbps":12}))["config"]
            ["bitrate_kbps"],
        12
    );
}

#[test]
fn source_clocks_survive_high_fractional_slow_and_variable_rates() {
    for (clock, durations) in [
        (480, [1, 1, 1]),
        (30000, [1001, 1001, 1001]),
        (1, [2, 2, 2]),
        (600, [2, 3, 4]),
    ] {
        let dir = scratch("source-timing");
        let source = short_recording(&dir, clock, &durations);
        let output = dir.join("rendered.mp4");
        let response = operation(
            &dir,
            json!({
                "action":"render", "source":source, "output":output, "text":"TEST",
                "font_size":3, "bitrate_kbps":32,
            }),
        );
        assert_eq!(response["bitrate_kbps"], 32);
        let track = video_track(&output);
        assert_eq!(track.timescale, clock);
        assert_eq!(track.sample_durations, durations);
        assert_eq!(decode(&output).frames.len(), durations.len());
    }
}

#[test]
fn overflowing_fonts_refuse_only_the_request_and_publish_nothing() {
    let dir = scratch("font");
    let output = dir.join("preview.png");
    assert_eq!(
        operation(&dir, json!({}))["operation"],
        "teleprompter_overlay"
    );
    for size in [1_000_000_000u32, u32::MAX] {
        let error = refused(
            &dir,
            json!({"action":"preview","font_size":size,"output":output}),
        );
        assert!(error.contains("font_size"), "{error}");
        assert!(!output.exists());
    }
    operation(
        &dir,
        json!({"action":"preview","text":"TEST","output":output,"width":320,"height":180}),
    );
    assert!(decode_png_rgba(&fs::read(output).unwrap()).is_ok());
    assert!(process(&dir)
        .arg("--settings-describe")
        .output()
        .unwrap()
        .status
        .success());
}

// ---------------------------------------------------------------------------
// The prompter is burned into a new video.
// ---------------------------------------------------------------------------

#[test]
fn the_prompter_is_burned_into_a_video_that_keeps_the_original() {
    let dir = scratch("render");
    let source = write_recording(dir.path());
    let source_bytes = fs::read(&source).unwrap();
    let output = dir.path().join("prompter.mp4");

    let receipt = operation(
        dir.path(),
        json!({
            "action": "render",
            "source": source.to_str().unwrap(),
            "output": output.to_str().unwrap(),
            "text": SCRIPT,
            "font_size": 4,
            "speed": 1.0,
        }),
    );
    assert_eq!(receipt["action"], json!("render"));
    assert_eq!(receipt["width"], json!(WIDTH));
    assert_eq!(receipt["height"], json!(HEIGHT));
    assert_eq!(receipt["frames"], json!(FRAMES as u64));
    assert!(receipt["audio_samples"].as_u64().unwrap() > 0);
    assert_eq!(receipt["source_unchanged"], json!(true));
    assert_eq!(receipt["source_bytes"], source_bytes.len());
    assert_eq!(receipt["bytes"], fs::metadata(&output).unwrap().len());
    assert_eq!(receipt["codec"], "h264");
    assert_eq!(receipt["container"], "mp4");
    assert!(output.is_file(), "the rendered video must exist");

    // The original recording is untouched.
    assert_eq!(fs::read(&source).unwrap(), source_bytes);

    // The rendered video holds the same number of pictures at the same size.
    let rendered = decode(&output);
    assert_eq!(rendered.frames.len(), FRAMES);
    assert_eq!(
        (rendered.width, rendered.height),
        (WIDTH as usize, HEIGHT as usize)
    );

    // The prompter band carries script pixels the original did not have.
    let original = decode(&source);
    let bright_before = bright_pixels(&original.frames[0]);
    let bright_after = bright_pixels(&rendered.frames[0]);
    assert!(
        bright_after > bright_before + 50,
        "the prompter must draw script pixels (before={bright_before}, after={bright_after})"
    );

    // The script travels: the band holds different pixels later on.
    assert_ne!(
        band_digest(&rendered.frames[0]),
        band_digest(&rendered.frames[30]),
        "the script must scroll over the picture"
    );
}

#[test]
fn ten_bit_hevc_render_keeps_precision_and_h264_refusal_stays_scoped() {
    let dir = scratch("precision");
    let source = write_ten_bit_recording(dir.path());
    let decoded_source = disc_library::media_pipeline::video_track::decode_video_planar(&source)
        .expect("the product reads its 10-bit source");
    assert_eq!(
        decoded_source.bit_depth,
        disc_os_ffi::video_decode::BitDepth::Ten,
        "the fixture carries native 10-bit samples"
    );

    let output = dir.path().join("ten-bit-overlay.mp4");
    let receipt = operation(
        dir.path(),
        json!({
            "action":"render", "source":source, "output":output,
            "text":"CUE", "font_size":3, "codec":"hevc"
        }),
    );
    assert_eq!(receipt["frames"], 2);
    let rendered = disc_library::media_pipeline::video_track::decode_video_planar(&output)
        .expect("the product reads the rendered HEVC stream");
    assert_eq!(rendered.bit_depth, disc_os_ffi::video_decode::BitDepth::Ten);
    assert_eq!(rendered.frames.len(), 2);
    let disc_os_ffi::video_decode::Planes::Ten { y, .. } = &rendered.frames[0].planes else {
        panic!("the rendered stream must carry native 10-bit planes");
    };
    assert!(
        y.iter().any(|sample| sample % 4 != 0),
        "rendered samples retain information that cannot survive an 8-bit round trip"
    );

    let refused_output = dir.path().join("unsupported-eight-bit-output.mp4");
    let error = refused(
        dir.path(),
        json!({
            "action":"render", "source":source, "output":refused_output,
            "text":"CUE", "font_size":3, "codec":"h264"
        }),
    );
    assert!(
        error.contains("cannot preserve this 10-bit source"),
        "{error}"
    );
    assert!(
        !refused_output.exists(),
        "the scoped refusal publishes no output"
    );
    assert!(
        process(dir.path())
            .arg("--settings-describe")
            .output()
            .unwrap()
            .status
            .success(),
        "an unrelated settings workflow stays available"
    );
}

#[test]
fn the_render_honours_the_worker_count_it_is_given() {
    let dir = scratch("render-workers");
    let source = write_recording(dir.path());

    // An explicit worker count is taken as asked rather than clamped.
    let receipt = operation(
        dir.path(),
        json!({
            "action": "render",
            "source": source.to_str().unwrap(),
            "output": dir.path().join("workers.mp4").to_str().unwrap(),
            "text": SCRIPT,
            "font_size": 4,
            "workers": 3,
        }),
    );
    assert_eq!(receipt["workers"], json!(3));

    // Without one, every available resource is used.
    let cores = std::thread::available_parallelism()
        .map(|count| count.get())
        .unwrap_or(1);
    let receipt = operation(
        dir.path(),
        json!({
            "action": "render",
            "source": source.to_str().unwrap(),
            "output": dir.path().join("yolo.mp4").to_str().unwrap(),
            "text": SCRIPT,
            "font_size": 4,
            "yolo": true,
        }),
    );
    assert_eq!(receipt["workers"], json!(cores));
}

#[test]
fn the_rendered_video_keeps_the_original_soundtrack() {
    let dir = scratch("render-audio");
    let source = write_recording(dir.path());
    let output = dir.path().join("prompter.mp4");
    operation(
        dir.path(),
        json!({
            "action": "render",
            "source": source.to_str().unwrap(),
            "output": output.to_str().unwrap(),
            "text": SCRIPT,
            "font_size": 4,
        }),
    );

    let tracks = |path: &Path| {
        disc_library::media_pipeline::mp4::read_tracks(path).expect("the tracks are read")
    };
    let source_audio = tracks(&source)
        .into_iter()
        .find(|track| track.handler == *b"soun")
        .expect("the source holds a soundtrack");
    let rendered_audio = tracks(&output)
        .into_iter()
        .find(|track| track.handler == *b"soun")
        .expect("the rendered video holds the soundtrack");
    assert_eq!(
        rendered_audio.sizes.len(),
        source_audio.sizes.len(),
        "the soundtrack must ride along unchanged"
    );
    assert_eq!(rendered_audio.sample_rate, source_audio.sample_rate);
    assert_eq!(rendered_audio.channels, source_audio.channels);
}

#[test]
fn export_preserves_each_soundtrack_and_its_clock() {
    let dir = scratch("soundtracks");
    let source = short_movie(&dir, 30, &[1, 1, 1], true);
    let output = dir.join("overlay.mp4");
    let result = operation(
        &dir,
        json!({
            "action":"render", "source":source, "output":output, "text":"CUE", "font_size":3,
        }),
    );
    let sound = |path: &Path| {
        mp4::read_tracks(path)
            .unwrap()
            .into_iter()
            .filter(mp4::Mp4Track::is_audio)
            .collect::<Vec<_>>()
    };
    let before = sound(&source);
    let after = sound(&output);
    assert_eq!(before.len(), 2);
    assert_eq!(after.len(), before.len());
    assert_eq!(result["audio_tracks"], before.len());
    assert_eq!(
        result["audio_samples"],
        before.iter().map(|t| t.sizes.len()).sum::<usize>()
    );
    for (a, b) in before.iter().zip(&after) {
        assert_eq!(a.name, b.name);
        assert_eq!(a.language, b.language);
        assert_eq!(a.enabled, b.enabled);
        assert_eq!(a.codec, b.codec);
        assert_eq!(a.aac_config(), b.aac_config());
        assert_eq!(a.pcm, b.pcm);
        assert_eq!(a.channels, b.channels);
        assert_eq!(a.sample_rate, b.sample_rate);
        assert_eq!(a.timescale, b.timescale);
        assert_eq!(a.start_delay_ms, b.start_delay_ms);
        assert_eq!(a.media_start, b.media_start);
        assert_eq!(a.sample_durations, b.sample_durations);
        assert_eq!(a.sizes, b.sizes);
    }
    assert_eq!(
        analysis::audio_track_digests(&source).unwrap(),
        analysis::audio_track_digests(&output).unwrap()
    );
}

#[test]
fn export_choices_control_the_bitstream_and_container() {
    let dir = scratch("formats");
    let source = short_movie(&dir, 600, &[20, 23, 17], true);
    let server = Serve::start_in(&dir);
    for (key, value) in [("codec", "hevc"), ("container", "mov")] {
        let saved = process(&dir)
            .arg("--settings-set")
            .arg(format!("teleprompter_overlay.{key}={value}"))
            .output()
            .unwrap();
        assert!(
            saved.status.success(),
            "{}",
            String::from_utf8_lossy(&saved.stderr)
        );
        assert_eq!(operation(&dir, json!({}))["config"][key], value);
    }
    for (codec, container) in [
        ("hevc", "mov"),
        ("hevc", "mp4"),
        ("h264", "mov"),
        ("h264", "mp4"),
    ] {
        let output = dir.join(format!("{codec}.{container}"));
        let mut request = json!({
            "action":"render", "source":source, "output":output, "text":"CUE", "font_size":3,
            "quality":16,
        });
        let result = if codec == "hevc" && container == "mov" {
            operation(&dir, request)
        } else {
            request["codec"] = json!(codec);
            request["container"] = json!(container);
            server.structured("teleprompter_overlay", request)
        };
        assert_eq!(result["codec"], codec);
        assert_eq!(result["container"], container);
        assert_eq!(result["bytes"], fs::metadata(&output).unwrap().len());
        assert_eq!(
            &fs::read(&output).unwrap()[8..12],
            if container == "mov" { b"qt  " } else { b"isom" }
        );
        let track = video_track(&output);
        assert_eq!(track.codec, if codec == "hevc" { "hvc1" } else { "avc1" });
        assert_eq!(track.sample_durations, [20, 23, 17]);
        assert_eq!(track.timescale, 600);
        let frames = disc_library::media_pipeline::video_track::decode_video(&output)
            .unwrap()
            .frames;
        assert_eq!(frames.len(), 3);
        assert!(frames[0].y.iter().filter(|&&v| v > 160).count() > 60);
        assert_eq!(
            analysis::audio_track_digests(&source).unwrap(),
            analysis::audio_track_digests(&output).unwrap()
        );
    }
}

#[test]
fn export_refusals_are_local_and_never_replace_the_source() {
    let dir = scratch("export-errors");
    let source = short_recording(&dir, 30, &[1, 1]);
    let original = fs::read(&source).unwrap();
    let output = dir.join("result.mp4");
    let server = Serve::start_in(&dir);
    let request = json!({
        "action":"render", "source":source, "output":output, "text":"CUE", "font_size":3,
    });
    for (key, value) in [
        ("workers", json!(u64::from(u32::MAX) + 1)),
        ("workers", json!(u64::from(u32::MAX) + 4)),
        ("codec", json!("unknown")),
        ("container", json!("unknown")),
    ] {
        let mut invalid = request.clone();
        invalid[key] = value;
        let message = refused(&dir, invalid.clone());
        assert!(message.contains(key), "{message}");
        let result = server.call("teleprompter_overlay", json!({"input":invalid}));
        assert_eq!(result["isError"], true, "{result}");
        assert!(result.to_string().contains(key), "{result}");
        assert!(!output.exists());
    }
    let mut collision = request.clone();
    collision["output"] = json!(source);
    collision["overwrite"] = json!(true);
    assert!(refused(&dir, collision).contains("source"));
    assert_eq!(fs::read(&source).unwrap(), original);
    assert_eq!(
        server.structured("teleprompter_overlay", request)["frames"],
        2
    );
    assert_eq!(
        server.structured("settings_get", json!({"key":"teleprompter_overlay.fps"}))["value"],
        0
    );
}

fn render_scratch(dir: &Path) -> Vec<PathBuf> {
    fs::read_dir(dir)
        .unwrap()
        .filter_map(|entry| {
            let path = entry.unwrap().path();
            path.file_name()
                .unwrap()
                .to_string_lossy()
                .contains(".teleprompter-")
                .then_some(path)
        })
        .collect()
}

fn wait_for_staging(dir: &Path) {
    let deadline = std::time::Instant::now() + Duration::from_secs(30);
    while render_scratch(dir).is_empty() {
        assert!(
            std::time::Instant::now() < deadline,
            "render never began staging"
        );
        std::thread::sleep(Duration::from_millis(5));
    }
}

#[test]
fn export_rechecks_the_source_content_before_replacing_output() {
    let dir = scratch("source-integrity");
    let source = short_recording(&dir, 1, &[1]);
    let output = dir.join("held.mp4");
    fs::write(&output, b"previous movie").unwrap();
    let mut bytes = fs::read(&source).unwrap();
    let request = json!({
        "action":"render", "source":source, "output":output, "text":"CUE",
        "font_size":3, "fps":24, "overwrite":true,
    });
    let child = process(&dir)
        .args(["--teleprompter-overlay", &request.to_string()])
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    wait_for_staging(&dir);
    // Change a compatible-brand byte, leaving the size and decodable payload intact.
    bytes[19] ^= 1;
    let replacement = dir.join("replacement.mp4");
    fs::write(&replacement, bytes).unwrap();
    fs::rename(replacement, &source).unwrap();
    let result = child.wait_with_output().unwrap();
    assert!(
        !result.status.success(),
        "{}",
        String::from_utf8_lossy(&result.stdout)
    );
    assert!(String::from_utf8_lossy(&result.stderr).contains("source"));
    assert_eq!(fs::read(output).unwrap(), b"previous movie");
    assert!(render_scratch(&dir).is_empty());
}

#[test]
fn export_audio_read_failure_cleans_all_staged_files() {
    let dir = scratch("audio-error");
    let source = short_movie(&dir, 30, &[1, 1, 1], true);
    let file = fs::OpenOptions::new().write(true).open(&source).unwrap();
    file.set_len(file.metadata().unwrap().len() - 1).unwrap();
    drop(file);
    let output = dir.join("overlay.mp4");
    let error = refused(
        &dir,
        json!({
            "action":"render", "source":source, "output":output, "text":"CUE", "font_size":3,
        }),
    );
    assert!(error.contains("audio"), "{error}");
    assert!(!output.exists());
    assert!(render_scratch(&dir).is_empty());
}

#[test]
fn export_rpc_cancellation_preserves_the_destination_and_allows_retry() {
    let dir = scratch("cancel");
    let source = short_recording(&dir, 1, &[1]);
    let output = dir.join("existing.mp4");
    fs::write(&output, b"held").unwrap();
    let server = Serve::start_in(&dir);
    let request = json!({
        "action":"render", "source":source, "output":output, "text":"CUE",
        "font_size":3, "fps":240, "overwrite":true,
    });
    std::thread::scope(|scope| {
        let render = scope.spawn(|| server.call("teleprompter_overlay", request.clone()));
        wait_for_staging(&dir);
        assert!(server
            .exchange(json!({
                "jsonrpc":"2.0", "method":"notifications/cancelled", "params":{"requestId":1},
            }))
            .is_empty());
        let result = render.join().unwrap();
        assert_eq!(result["isError"], true, "{result}");
        assert!(result.to_string().contains("cancelled"), "{result}");
    });
    assert!(render_scratch(&dir).is_empty());
    assert_eq!(fs::read(&output).unwrap(), b"held");
    let mut retry = request;
    retry["fps"] = json!(0);
    assert_eq!(
        server.structured("teleprompter_overlay", retry)["frames"],
        1
    );
    assert_eq!(decode(&output).frames.len(), 1);
    assert_eq!(
        server.structured("settings_get", json!({"key":"teleprompter_overlay.fps"}))["value"],
        0
    );
}

#[test]
fn a_mirrored_prompter_draws_the_script_the_other_way_round() {
    let dir = scratch("render-mirror");
    let source = write_recording(dir.path());

    let plain = dir.path().join("plain.mp4");
    let mirrored = dir.path().join("mirrored.mp4");
    for (output, mirror) in [(&plain, false), (&mirrored, true)] {
        operation(
            dir.path(),
            json!({
                "action": "render",
                "source": source.to_str().unwrap(),
                "output": output.to_str().unwrap(),
                "text": "ABCDEFGH",
                "font_size": 4,
                "alignment": "left",
                "mirror": mirror,
            }),
        );
    }
    let plain_frames = decode(&plain).frames;
    let mirrored_frames = decode(&mirrored).frames;

    // The script is drawn in a different place when the prompter is mirrored.
    let column_of = |frame: &DecodedYuvFrame| {
        let top = frame.height * 4 / 5;
        (0..frame.width).find(|column| frame.y[top * frame.width + column] >= 190)
    };
    assert_ne!(
        column_of(&plain_frames[0]),
        column_of(&mirrored_frames[0]),
        "the mirrored prompter must draw the script the other way round"
    );
}

// ---------------------------------------------------------------------------
// The prompter previews as a still picture.
// ---------------------------------------------------------------------------

#[test]
fn the_prompter_previews_as_a_still_picture() {
    let dir = scratch("preview");
    let source = write_recording(dir.path());
    let preview = dir.path().join("preview.png");

    let receipt = operation(
        dir.path(),
        json!({
            "action": "preview",
            "source": source.to_str().unwrap(),
            "output": preview.to_str().unwrap(),
            "text": SCRIPT,
            "font_size": 4,
            "at_ms": 0,
        }),
    );
    assert_eq!(receipt["width"], json!(WIDTH));
    assert_eq!(receipt["height"], json!(HEIGHT));
    let bytes = fs::read(&preview).expect("the preview exists");
    assert_eq!(&bytes[..8], b"\x89PNG\r\n\x1a\n", "the preview is a PNG");
    assert!(bytes.len() > 1000, "the preview holds a picture");

    // A preview without a source is drawn on a neutral picture of the size
    // that was asked for.
    let plain = dir.path().join("plain.png");
    let receipt = operation(
        dir.path(),
        json!({
            "action": "preview",
            "output": plain.to_str().unwrap(),
            "text": SCRIPT,
            "font_size": 4,
            "width": 320,
            "height": 180,
        }),
    );
    assert_eq!(receipt["width"], json!(320));
    assert_eq!(receipt["height"], json!(180));
    assert!(plain.is_file(), "the plain preview exists");

    // Preview refuses to replace an existing file without overwrite, replaces
    // it when overwrite is true, and never overwrites its own source.
    let held = refused(
        dir.path(),
        json!({
            "action": "preview",
            "source": source.to_str().unwrap(),
            "output": preview.to_str().unwrap(),
            "text": "UPDATED SCRIPT",
            "font_size": 4,
            "at_ms": 500,
        }),
    );
    assert!(held.contains("already exists"), "{held}");
    assert_eq!(fs::read(&preview).unwrap(), bytes);

    let replaced = operation(
        dir.path(),
        json!({
            "action": "preview",
            "source": source.to_str().unwrap(),
            "output": preview.to_str().unwrap(),
            "text": "UPDATED SCRIPT",
            "font_size": 4,
            "at_ms": 500,
            "overwrite": true,
            "workers": 2,
            "yolo": true,
        }),
    );
    assert_eq!(replaced["width"], json!(WIDTH));
    assert_eq!(replaced["height"], json!(HEIGHT));
    let updated_bytes = fs::read(&preview).unwrap();
    assert_eq!(&updated_bytes[..8], b"\x89PNG\r\n\x1a\n");
    assert_ne!(
        updated_bytes, bytes,
        "overwrite must replace the preview image"
    );

    let source_bytes = fs::read(&source).unwrap();
    let collision = refused(
        dir.path(),
        json!({
            "action": "preview",
            "source": source.to_str().unwrap(),
            "output": source.to_str().unwrap(),
            "text": SCRIPT,
            "overwrite": true,
        }),
    );
    assert!(collision.contains("source"), "{collision}");
    assert_eq!(fs::read(&source).unwrap(), source_bytes);
}

#[test]
fn render_with_duration_ms_trims_video_and_soundtracks_together() {
    let dir = scratch("render-duration-ms");
    let source = write_recording(dir.path());
    let output = dir.path().join("trimmed.mp4");

    let source_tracks = mp4::read_tracks(&source).unwrap();
    let source_audio = source_tracks
        .iter()
        .find(|track| track.is_audio())
        .expect("source has audio");

    let receipt = operation(
        dir.path(),
        json!({
            "action": "render",
            "source": source.to_str().unwrap(),
            "output": output.to_str().unwrap(),
            "text": SCRIPT,
            "font_size": 4,
            "duration_ms": 500,
        }),
    );
    assert_eq!(receipt["frames"], json!(15));
    assert_eq!(receipt["audio_tracks"], json!(1));
    let kept_samples = receipt["audio_samples"].as_u64().unwrap() as usize;
    assert!(
        kept_samples > 0 && kept_samples < source_audio.sizes.len(),
        "audio samples must be trimmed (kept={kept_samples}, source={})",
        source_audio.sizes.len()
    );

    let out_tracks = mp4::read_tracks(&output).unwrap();
    let out_video = out_tracks.iter().find(|t| t.is_video()).unwrap();
    let out_audio = out_tracks.iter().find(|t| t.is_audio()).unwrap();
    assert_eq!(out_video.sizes.len(), 15);
    assert_eq!(out_audio.sizes.len(), kept_samples);
    let video_dur_ms = (out_video
        .sample_durations
        .iter()
        .map(|&d| u64::from(d))
        .sum::<u64>()
        * 1000)
        / u64::from(out_video.timescale);
    assert_eq!(
        video_dur_ms, 500,
        "500 ms limit at 30 fps must produce exact 500 ms"
    );
    let audio_dur_ms = (out_audio
        .sample_durations
        .iter()
        .map(|&d| u64::from(d))
        .sum::<u64>()
        * 1000)
        / u64::from(out_audio.timescale);
    assert!(
        audio_dur_ms <= video_dur_ms && video_dur_ms.saturating_sub(audio_dur_ms) <= 30,
        "trimmed audio ({audio_dur_ms} ms) must match trimmed video ({video_dur_ms} ms)"
    );
    assert_eq!(decode(&output).frames.len(), 15);

    // Zero duration_ms is refused as a scoped failure without disturbing later renders.
    let zero_out = dir.path().join("zero.mp4");
    let zero_err = refused(
        dir.path(),
        json!({
            "action": "render",
            "source": source.to_str().unwrap(),
            "output": zero_out.to_str().unwrap(),
            "text": SCRIPT,
            "duration_ms": 0,
        }),
    );
    assert!(zero_err.contains("duration_ms"), "{zero_err}");
    assert!(!zero_out.exists());

    // Multi-track movie where track 2 has a start_delay_ms beyond duration_ms
    // and track 1 starts at 0 with priming samples: track 2 is omitted cleanly
    // while track 1 is trimmed to the rendered video duration.
    let multi = dir.path().join("multi.mp4");
    let (w, h) = (320, 180);
    let config = H264EncoderConfig::new(w, h, 30, 600);
    let mut encoder = RealH264Encoder::with_config(config);
    let topology = ComputeTopology::discover(MemoryPolicy::Standard, false);
    let mut writer =
        Mp4Writer::create(&multi, w as u32, h as u32, 30, &MediaTags::default(), &[]).unwrap();
    writer.set_picture_rate(30, 1).unwrap();
    writer.set_video_config(encoder.avcc_record());
    let y = vec![32u8; w * h];
    let uv = vec![128u8; w * h / 4];
    for frame in 0..30u64 {
        let (sample, _) =
            encoder.encode_yuv420p(&topology, &y, &uv, &uv, frame * 1_000_000 / 30, frame == 0);
        writer
            .write_video_sample(&sample.avcc_sample, sample.keyframe)
            .unwrap();
    }
    let main = writer.add_audio(AudioTrackSpec::pcm(
        "Main",
        *b"eng",
        48_000,
        1,
        mp4::PcmDepth::Bits16,
    ));
    writer.set_audio_media_start(main, 480).unwrap();
    for _ in 0..20 {
        writer.write_pcm_samples(main, &vec![0.25; 2400]).unwrap();
    }
    let late = writer.add_audio(AudioTrackSpec::pcm(
        "Late",
        *b"fra",
        48_000,
        1,
        mp4::PcmDepth::Bits16,
    ));
    writer.set_audio_lead_ms(late, 600);
    for _ in 0..10 {
        writer.write_pcm_samples(late, &vec![0.125; 2400]).unwrap();
    }
    writer.finish().unwrap();

    let trimmed_multi = dir.path().join("trimmed-multi.mp4");
    let multi_receipt = operation(
        dir.path(),
        json!({
            "action": "render",
            "source": multi.to_str().unwrap(),
            "output": trimmed_multi.to_str().unwrap(),
            "text": "TRIM",
            "font_size": 3,
            "duration_ms": 200,
        }),
    );
    assert_eq!(multi_receipt["frames"], json!(6));
    assert_eq!(multi_receipt["audio_tracks"], json!(1));
    let multi_tracks = mp4::read_tracks(&trimmed_multi).unwrap();
    let multi_video = multi_tracks.iter().find(|t| t.is_video()).unwrap();
    let multi_video_ms = (multi_video
        .sample_durations
        .iter()
        .map(|&d| u64::from(d))
        .sum::<u64>()
        * 1000)
        / u64::from(multi_video.timescale);
    assert_eq!(multi_video_ms, 200);
    let multi_audio: Vec<_> = multi_tracks.into_iter().filter(|t| t.is_audio()).collect();
    assert_eq!(multi_audio.len(), 1);
    assert_eq!(multi_audio[0].name, "Main");
    assert_eq!(multi_audio[0].media_start, 480);
    assert_eq!(multi_audio[0].sizes.len(), 4);
}

#[test]
fn odd_sized_420_preview_preserves_chroma_alignment() {
    let dir = scratch("odd-preview");
    for (width, height) in [(853u32, 480u32), (321u32, 181u32)] {
        let preview = dir.path().join(format!("odd-{width}x{height}.png"));
        let receipt = operation(
            dir.path(),
            json!({
                "action": "preview",
                "output": preview.to_str().unwrap(),
                "text": "ODD",
                "width": width,
                "height": height,
                "font_size": 3,
                "text_opacity": 0.0,
                "background_color": "#FF0000",
                "background_opacity": 1.0,
                "margin_left": 0,
                "margin_right": 0,
                "margin_top": 0,
                "margin_bottom": 0,
                "workers": 4,
            }),
        );
        assert_eq!(receipt["width"], json!(width));
        assert_eq!(receipt["height"], json!(height));
        let image = decode_png_rgba(&fs::read(&preview).unwrap()).unwrap();
        assert_eq!((image.width, image.height), (width, height));
        // Top row sits above the prompter band and stays neutral dark gray (no chroma wrap).
        for x in [0usize, width as usize / 2, width as usize - 1] {
            let p = image.pixels[x];
            assert!(
                p.r.abs_diff(p.g) <= 8 && p.r.abs_diff(p.b) <= 12,
                "{width}x{height} top row x={x} should stay neutral, got ({},{},{})",
                p.r,
                p.g,
                p.b
            );
        }
        // Bottom row sits inside the red prompter band across the entire width, including odd rightmost column.
        let last_row = (height as usize - 1) * width as usize;
        for x in [0usize, width as usize / 2, width as usize - 1] {
            let p = image.pixels[last_row + x];
            assert!(
                p.r >= 245 && p.g <= 10 && p.b <= 10,
                "{width}x{height} bottom row x={x} should be red, got ({},{},{})",
                p.r,
                p.g,
                p.b
            );
        }
    }
}

#[test]
fn bt2020_source_preserves_matrix_and_overlay_colours_in_preview_and_render() {
    let dir = scratch("bt2020");
    let source = dir.path().join("bt2020.mp4");
    let (w, h) = (320usize, 180usize);
    let mut config = H264EncoderConfig::new(w, h, 30, 1800);
    config.color_primaries = Some(9);
    config.transfer_characteristics = Some(14);
    config.matrix_coefficients = Some(9);
    config.full_range = false;
    let mut encoder = RealH264Encoder::with_config(config);
    let topology = ComputeTopology::discover(MemoryPolicy::Standard, false);
    let mut writer =
        Mp4Writer::create(&source, w as u32, h as u32, 30, &MediaTags::default(), &[]).unwrap();
    writer.set_picture_rate(30, 1).unwrap();
    writer.set_color_info(9, 14, 9, false);
    writer.set_video_config(encoder.avcc_record());

    // Fill the source with BT.2020 limited-range pure green (Kr=0.2627, Kg=0.6780, Kb=0.0593):
    // Y = 16 + 219 * 0.6780 = 164.48, Cb = 128 - 224 * 0.6780 / (2 * 0.9407) = 47.28,
    // Cr = 128 - 224 * 0.6780 / (2 * 0.7373) = 25.01.
    let y = vec![164u8; w * h];
    let u = vec![47u8; (w / 2) * (h / 2)];
    let v = vec![25u8; (w / 2) * (h / 2)];
    for frame in 0..3u64 {
        let (sample, _) =
            encoder.encode_yuv420p(&topology, &y, &u, &v, frame * 1_000_000 / 30, frame == 0);
        writer
            .write_video_sample(&sample.avcc_sample, sample.keyframe)
            .unwrap();
    }
    writer.finish().unwrap();
    assert_eq!(video_track(&source).matrix_coefficients, Some(9));

    // Preview must decode the BT.2020 background and composite the red band in BT.2020.
    let preview = dir.path().join("bt2020-preview.png");
    operation(
        dir.path(),
        json!({
            "action": "preview",
            "source": source.to_str().unwrap(),
            "output": preview.to_str().unwrap(),
            "text": "BT2020",
            "font_size": 3,
            "text_opacity": 0.0,
            "background_color": "#FF0000",
            "background_opacity": 1.0,
            "margin_left": 0,
            "margin_right": 0,
            "margin_top": 0,
            "margin_bottom": 0,
        }),
    );
    let image = decode_png_rgba(&fs::read(&preview).unwrap()).unwrap();
    let top_px = image.pixels[10 * w + w / 2];
    assert!(
        top_px.r <= 25 && top_px.g >= 230 && top_px.b <= 25,
        "BT.2020 green background should decode cleanly as green, got ({},{},{})",
        top_px.r,
        top_px.g,
        top_px.b
    );
    let bot_px = image.pixels[(h - 10) * w + w / 2];
    assert!(
        bot_px.r >= 245 && bot_px.g <= 10 && bot_px.b <= 10,
        "BT.2020 red band should preview as pure red, got ({},{},{})",
        bot_px.r,
        bot_px.g,
        bot_px.b
    );

    // Render must retain BT.2020 matrix metadata and write BT.2020 YUV for the red band
    // (BT.2020 red Y ≈ 73.5 vs BT.709 ≈ 62.6 and BT.601 ≈ 81.5).
    let output = dir.path().join("bt2020-out.mp4");
    operation(
        dir.path(),
        json!({
            "action": "render",
            "source": source.to_str().unwrap(),
            "output": output.to_str().unwrap(),
            "text": "BT2020",
            "font_size": 3,
            "text_opacity": 0.0,
            "background_color": "#FF0000",
            "background_opacity": 1.0,
            "margin_left": 0,
            "margin_right": 0,
            "margin_top": 0,
            "margin_bottom": 0,
            "quality": 8,
        }),
    );
    assert_eq!(video_track(&output).matrix_coefficients, Some(9));
    let decoded = decode(&output);
    let frame = &decoded.frames[0];
    let mut sum_y = 0u64;
    let mut count = 0u64;
    for row in (h - 24)..(h - 4) {
        for col in 16..(w - 16) {
            sum_y += u64::from(frame.y[row * w + col]);
            count += 1;
        }
    }
    let avg_y = sum_y as f64 / count as f64;
    assert!(
        (70.0..=77.0).contains(&avg_y),
        "BT.2020 red band luma should be ~73.5 (not BT.709 ~62.6 or BT.601 ~81.5), got {avg_y:.2}"
    );
}

// ---------------------------------------------------------------------------
// The live session.
// ---------------------------------------------------------------------------

#[test]
fn the_live_session_runs_pauses_and_resumes() {
    let dir = scratch("session");
    let started = operation(
        dir.path(),
        json!({"action": "start", "session": "prompter", "text": SCRIPT, "speed": 2.0,
            "width":320, "height":180, "font_size":3, "loop_script":true}),
    );
    assert_eq!(started["session"]["state"], json!("running"));
    assert_eq!(started["session"]["config"]["speed"], json!(2.0));
    let first = live_pixels(&started);
    let path = PathBuf::from(started["frame"]["path"].as_str().unwrap());
    let first_row = |pixels: &[disc_library::web_page::Rgba]| {
        pixels.iter().position(|p| p.a == 255 && p.r > 240).unwrap() / 320
    };
    std::thread::sleep(Duration::from_millis(110));
    let moving = operation(&dir, json!({"action":"status","session":"prompter"}));
    assert!(first_row(&live_pixels(&moving)) < first_row(&first));

    let paused = operation(
        dir.path(),
        json!({"action": "pause", "session": "prompter"}),
    );
    assert_eq!(paused["session"]["state"], json!("paused"));
    let held = paused["session"]["elapsed_ms"].as_u64().unwrap();
    let frozen = live_pixels(&paused);
    // The picture is an output, never a prerequisite for the next draw.
    fs::remove_file(&path).unwrap();
    std::thread::sleep(Duration::from_millis(75));

    let status = operation(
        dir.path(),
        json!({"action": "status", "session": "prompter"}),
    );
    assert!(live_pixels(&status) == frozen);
    assert_eq!(status["session"]["state"], json!("paused"));
    assert_eq!(
        status["session"]["elapsed_ms"].as_u64().unwrap(),
        held,
        "a paused session must not travel"
    );

    let resumed = operation(
        dir.path(),
        json!({"action": "resume", "session": "prompter"}),
    );
    assert_eq!(resumed["session"]["state"], json!("running"));
    assert!(live_pixels(&resumed) == frozen);
    std::thread::sleep(Duration::from_millis(100));
    let again = operation(&dir, json!({"action":"status","session":"prompter"}));
    assert!(live_pixels(&again) != frozen);

    let restarted = operation(
        dir.path(),
        json!({"action": "restart", "session": "prompter"}),
    );
    assert_eq!(restarted["session"]["state"], json!("running"));
    assert!(live_pixels(&restarted) == first);
    assert!(
        restarted["session"]["elapsed_ms"].as_u64().unwrap() < held + 1_000,
        "a restarted session starts over"
    );

    let stopped = operation(dir.path(), json!({"action": "stop", "session": "prompter"}));
    assert_eq!(stopped["stopped"], json!(true));
    assert!(!path.exists());
    let refusal = refused(
        dir.path(),
        json!({"action": "status", "session": "prompter"}),
    );
    assert!(
        refusal.contains("session"),
        "a stopped session must be gone: {refusal}"
    );
}

// ---------------------------------------------------------------------------
// The scoped failures.
// ---------------------------------------------------------------------------

#[test]
fn the_operation_refuses_a_scoped_failure() {
    let dir = scratch("refusals");
    let source = write_recording(dir.path());
    let output = dir.path().join("prompter.mp4");

    // A render without a source names the source.
    let no_source = refused(dir.path(), json!({"action": "render"}));
    assert!(no_source.contains("source"), "{no_source}");

    // A render over a source that is not there names the path.
    let missing = refused(
        dir.path(),
        json!({
            "action": "render",
            "source": dir.path().join("absent.mp4").to_str().unwrap(),
            "output": output.to_str().unwrap(),
            "text": SCRIPT,
        }),
    );
    assert!(missing.contains("absent.mp4"), "{missing}");

    // An unknown action names itself.
    let unknown = refused(dir.path(), json!({"action": "wobble"}));
    assert!(unknown.contains("wobble"), "{unknown}");

    // A colour that is not a colour is refused.
    let colour = refused(
        dir.path(),
        json!({
            "action": "render",
            "source": source.to_str().unwrap(),
            "output": output.to_str().unwrap(),
            "text": SCRIPT,
            "text_color": "green",
        }),
    );
    assert!(colour.contains("#RRGGBB"), "{colour}");

    // An existing output is not replaced unless the caller says so.
    fs::write(&output, b"held").unwrap();
    let held = refused(
        dir.path(),
        json!({
            "action": "render",
            "source": source.to_str().unwrap(),
            "output": output.to_str().unwrap(),
            "text": SCRIPT,
        }),
    );
    assert!(held.contains("already exists"), "{held}");
    assert_eq!(
        fs::read(&output).unwrap(),
        b"held",
        "the output is untouched"
    );

    // With overwrite the output is replaced.
    operation(
        dir.path(),
        json!({
            "action": "render",
            "source": source.to_str().unwrap(),
            "output": output.to_str().unwrap(),
            "text": SCRIPT,
            "font_size": 4,
            "overwrite": true,
        }),
    );
    assert_eq!(
        decode(&output).frames.len(),
        FRAMES,
        "the output was replaced"
    );
}

// ---------------------------------------------------------------------------
// The served RPC surface.
// ---------------------------------------------------------------------------

#[test]
fn the_operation_is_served_over_rpc() {
    let dir = scratch("rpc");
    let source = write_recording(dir.path());
    let server = Serve::start_in(dir.path());

    // The operation is advertised with a closed schema.
    let listed = server.rpc(json!({
        "jsonrpc": "2.0",
        "id": 1,
        "method": "tools/list",
        "params": {},
    }));
    let tool = listed["tools"]
        .as_array()
        .unwrap()
        .iter()
        .find(|tool| tool["name"] == json!("teleprompter_overlay"))
        .unwrap_or_else(|| panic!("the operation is not served: {listed}"));
    assert!(
        tool["description"]
            .as_str()
            .is_some_and(|text| text.contains("Teleprompter")),
        "the served tool must carry the operation's description: {tool}"
    );
    assert_eq!(
        tool["inputSchema"]["additionalProperties"],
        json!(false),
        "the served schema must forbid additionalProperties: {tool}"
    );
    assert_eq!(
        tool["inputSchema"]["properties"]["action"]["enum"],
        json!([
            "report", "preview", "render", "start", "pause", "resume", "restart", "status", "stop"
        ]),
        "the served schema must carry the actions: {tool}"
    );
    for field in [
        "source",
        "output",
        "text",
        "speed",
        "font_size",
        "fps",
        "fps_den",
        "bitrate_kbps",
        "margin_left",
        "margin_right",
        "margin_top",
        "margin_bottom",
        "alignment",
        "mirror",
    ] {
        assert!(
            tool["inputSchema"]["properties"][field].is_object(),
            "the served schema must carry {field}: {tool}"
        );
    }

    let properties = &tool["inputSchema"]["properties"];
    assert_eq!(properties["workers"]["maximum"], u32::MAX);
    assert_eq!(properties["codec"]["enum"], json!(["h264", "hevc"]));
    assert_eq!(properties["container"]["enum"], json!(["mp4", "mov"]));

    // The served report is the report the command line gave.
    let served = server.structured(
        "teleprompter_overlay",
        json!({"input": {"action": "report", "speed": 3.0}}),
    );
    assert_eq!(served["operation"], json!("teleprompter_overlay"));
    assert_eq!(served["config"]["speed"], json!(3.0));

    // The served render burns the prompter just as the command line does.
    let output = dir.path().join("rpc.mp4");
    let rendered = server.structured(
        "teleprompter_overlay",
        json!({
            "input": {
                "action": "render",
                "source": source.to_str().unwrap(),
                "output": output.to_str().unwrap(),
                "text": SCRIPT,
                "font_size": 4,
            }
        }),
    );
    assert_eq!(rendered["frames"], json!(FRAMES as u64));
    assert!(output.is_file(), "the served render wrote the video");
    assert!(
        bright_pixels(&decode(&output).frames[0]) > 50,
        "the served render drew the script"
    );

    // A refusal reaches the caller as an error rather than as a receipt.
    let refused_call = server.call(
        "teleprompter_overlay",
        json!({"input": {"action": "render"}}),
    );
    assert_eq!(refused_call["isError"], json!(true), "{refused_call}");
    assert!(
        refused_call.to_string().contains("source"),
        "the refusal must name the source: {refused_call}"
    );
}

#[test]
fn the_live_session_is_served_over_rpc() {
    let dir = scratch("rpc-session");
    let server = Serve::start_in(dir.path());
    let started = server.structured(
        "teleprompter_overlay",
        json!({"input": {"action": "start", "session": "rpc-prompter", "text": SCRIPT,
            "width":320, "height":180, "font_size":3, "loop_script":true, "speed":2.0}}),
    );
    assert_eq!(started["session"]["state"], json!("running"));
    let first = live_pixels(&started);
    std::thread::sleep(Duration::from_millis(120));
    let bad = server.call(
        "teleprompter_overlay",
        json!({
            "action":"start","session":"rpc-prompter","text":"INVALID","font_size":1_000_000_000,
        }),
    );
    assert_eq!(bad["isError"], true);
    assert!(bad.to_string().contains("font_size"), "{bad}");
    assert!(
        live_pixels(&started) == first,
        "a refused replacement changed the active frame"
    );
    assert_eq!(
        server.structured("settings_get", json!({"key":"teleprompter_overlay.fps"}))["value"],
        0
    );
    let paused = server.structured(
        "teleprompter_overlay",
        json!({"input": {"action": "pause", "session": "rpc-prompter"}}),
    );
    assert_eq!(paused["session"]["state"], json!("paused"));
    let held = live_pixels(&paused);
    assert!(first != held);
    let status = server.structured(
        "teleprompter_overlay",
        json!({"action":"status","session":"rpc-prompter"}),
    );
    assert!(live_pixels(&status) == held);

    // No text is supplied here. The named session drives real encoded pictures.
    let source = short_recording(&dir, 2, &[1, 1, 1]);
    let output = dir.join("session.mp4");
    let rendered = server.structured(
        "teleprompter_overlay",
        json!({
            "action":"render", "session":"rpc-prompter", "source":source, "output":output,
        }),
    );
    assert_eq!(rendered["frames"], 3);
    let frames = decode(&output).frames;
    assert_eq!(frames.len(), 3);
    assert!(decode(&source)
        .frames
        .iter()
        .all(|frame| frame.y.iter().all(|&y| y < 100)));
    let expected = held.iter().filter(|p| p.a == 255 && p.r > 240).count();
    for frame in frames {
        let matching = frame
            .y
            .iter()
            .zip(&held)
            .filter(|(y, p)| **y > 160 && p.a == 255 && p.r > 240)
            .count();
        assert!(
            matching * 10 > expected * 9,
            "only {matching} of {expected} glyph pixels"
        );
    }
    let restarted = server.structured(
        "teleprompter_overlay",
        json!({"action":"restart","session":"rpc-prompter"}),
    );
    assert!(live_pixels(&restarted) == first);
    let stopped = server.structured(
        "teleprompter_overlay",
        json!({"input": {"action": "stop", "session": "rpc-prompter"}}),
    );
    assert_eq!(stopped["stopped"], json!(true));
    assert!(!Path::new(started["frame"]["path"].as_str().unwrap()).exists());
    assert_eq!(
        server.structured("teleprompter_overlay", json!({"action":"report"}))["operation"],
        "teleprompter_overlay"
    );
}

// ---------------------------------------------------------------------------
// The widget and the settings registry.
// ---------------------------------------------------------------------------

#[test]
fn the_operations_widget_carries_the_operation() {
    const WIDGET: &str = include_str!("../design/widgets/widget.disc-library.operations.dzv3");
    let document: Value = serde_json::from_str(WIDGET).expect("the widget parses");
    assert_eq!(
        document["content_digest"].as_str(),
        Some(disc_library::capture_studio_widgets::canonical_digest(WIDGET).as_str()),
        "the widget digest covers the document"
    );
    let entry = &document["controls"]["teleprompter_overlay"];
    assert!(entry.is_object(), "the widget carries the operation");
    assert_eq!(entry["label"], json!("Teleprompter overlay"));
    assert_eq!(
        entry["actions"],
        json!([
            "report", "preview", "render", "start", "pause", "resume", "restart", "status", "stop"
        ])
    );
    let fields = entry["fields"].as_array().unwrap();
    for field in [
        "source:path",
        "output:path",
        "text:text",
        "speed:float",
        "font_size:uint",
        "fps:uint",
        "fps_den:uint",
        "bitrate_kbps:uint",
        "codec:choice:h264|hevc",
        "container:choice:mp4|mov",
        "alignment:choice:left|center|right",
        "mirror:bool",
    ] {
        assert!(
            fields.contains(&json!(field)),
            "the widget must carry {field}: {fields:?}"
        );
    }
}

#[test]
fn the_settings_registry_carries_the_operation() {
    let operation = disc_library::settings_registry::OPERATIONS
        .iter()
        .find(|(key, _, _)| *key == "teleprompter_overlay")
        .expect("the registry carries the operation");
    assert!(operation.1.contains("Teleprompter"));
    let defaults: Value = serde_json::from_str(operation.2).expect("the defaults parse");
    assert_eq!(defaults["font_size"], json!(6));
    assert_eq!(defaults["alignment"], json!("center"));
    assert_eq!(defaults["codec"], "h264");
    assert_eq!(defaults["container"], "mp4");
    assert_eq!(defaults["bitrate_kbps"], 8000);
    assert_eq!(defaults["fps"], 0);
    assert_eq!(defaults["fps_den"], 1);
}

#[test]
fn the_merged_surface_carries_both_operations() {
    // The lane carries the teleprompter overlay; the master it merges with
    // carries the teletext subtitles. A merge that resolves one side into the
    // other silently drops a control, a route and a test, so both operations
    // have to survive in the widget, in the registry and on the wire.
    const WIDGET: &str = include_str!("../design/widgets/widget.disc-library.operations.dzv3");
    let document: Value = serde_json::from_str(WIDGET).expect("the widget parses");
    assert_eq!(
        document["content_digest"].as_str(),
        Some(disc_library::capture_studio_widgets::canonical_digest(WIDGET).as_str()),
        "the widget digest covers the merged document"
    );
    for (name, label) in [
        ("teleprompter_overlay", "Teleprompter overlay"),
        ("teletext_subtitles", "Teletext subtitles"),
        ("audio_stereo_widening", "Stereo widening"),
    ] {
        let entry = &document["controls"][name];
        assert!(entry.is_object(), "the widget must carry {name}");
        assert_eq!(entry["label"], json!(label));
        assert!(
            entry["actions"]
                .as_array()
                .is_some_and(|actions| !actions.is_empty()),
            "the widget must carry the actions of {name}"
        );
    }

    for name in [
        "teleprompter_overlay",
        "teletext_subtitles",
        "audio_stereo_widening",
    ] {
        assert!(
            disc_library::settings_registry::OPERATIONS
                .iter()
                .any(|(key, _, _)| *key == name),
            "the registry must carry {name}"
        );
    }

    let dir = scratch("merged-surface");
    let server = Serve::start_in(dir.path());
    let listed = server.rpc(json!({
        "jsonrpc": "2.0",
        "id": 1,
        "method": "tools/list",
        "params": {},
    }));
    let tools = listed["tools"].as_array().unwrap();
    for name in [
        "teleprompter_overlay",
        "teletext_subtitles",
        "audio_stereo_widening",
    ] {
        let tool = tools
            .iter()
            .find(|tool| tool["name"] == json!(name))
            .unwrap_or_else(|| panic!("the operation {name} is not served"));
        assert_eq!(
            tool["inputSchema"]["additionalProperties"],
            json!(false),
            "the served schema of {name} must forbid additionalProperties"
        );
        for field in ["source", "output"] {
            assert!(
                tool["inputSchema"]["properties"][field].is_object(),
                "the served schema of {name} must carry {field}: {tool}"
            );
        }
    }
    let prompter = tools
        .iter()
        .find(|tool| tool["name"] == json!("teleprompter_overlay"))
        .unwrap();
    let teletext = tools
        .iter()
        .find(|tool| tool["name"] == json!("teletext_subtitles"))
        .unwrap();
    let stereo = tools
        .iter()
        .find(|tool| tool["name"] == json!("audio_stereo_widening"))
        .unwrap();
    assert_ne!(
        prompter["inputSchema"], teletext["inputSchema"],
        "each operation must keep its own schema"
    );
    assert_ne!(
        prompter["inputSchema"], stereo["inputSchema"],
        "each operation must keep its own schema"
    );
    assert!(
        prompter["inputSchema"]["properties"]["text"].is_object(),
        "the prompter must keep its script field: {prompter}"
    );
    assert!(
        teletext["inputSchema"]["properties"]["page"].is_object(),
        "the teletext work must keep its page field: {teletext}"
    );
    assert!(
        stereo["inputSchema"]["properties"]["width"].is_object(),
        "the stereo widening work must keep its width field: {stereo}"
    );
}

#[test]
fn explicit_workers_above_host_cores_and_yolo_render_on_real_video() {
    let dir = scratch("explicit-workers-yolo");
    let source = write_recording(dir.path());
    let output = dir.path().join("prompter-yolo.mp4");
    let host_cores = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1)
        .max(1);
    let requested_workers = (host_cores + 4) as u64;
    let receipt = operation(
        dir.path(),
        json!({
            "action": "render",
            "source": source,
            "output": output,
            "text": "R16 WORKERS AND YOLO",
            "font_size": 2,
            "margin_left": 8,
            "margin_right": 8,
            "margin_top": 8,
            "margin_bottom": 8,
            "workers": requested_workers,
            "yolo": true,
        }),
    );
    assert_eq!(receipt["workers"], json!(requested_workers));
    assert_eq!(receipt["frames"], json!(FRAMES));
    assert!(output.is_file());
    let tracks = disc_library::media_pipeline::mp4::read_tracks(&output).unwrap();
    assert!(tracks.iter().any(|t| t.is_video()));
    assert!(tracks.iter().any(|t| t.is_audio()));
}

#[test]
fn declared_empty_audio_survives_shared_writer_and_teleprompter_omits_trimmed_tracks_cleanly() {
    let dir = scratch("empty-audio-audit");
    let empty_audio_mp4 = dir.path().join("empty-audio.mp4");
    let (w, h) = (320, 180);
    let topology = ComputeTopology::discover(MemoryPolicy::Standard, false);
    let mut encoder = RealH264Encoder::with_config(H264EncoderConfig::new(w, h, 30, 600));
    let mut writer = Mp4Writer::create(
        &empty_audio_mp4,
        w as u32,
        h as u32,
        30,
        &MediaTags::default(),
        &[],
    )
    .unwrap();
    writer.set_picture_rate(30, 1).unwrap();
    writer.set_video_config(encoder.avcc_record());
    let aac = AacEncoder::new(48_000, 2, 128);
    writer.add_audio(AudioTrackSpec::aac(
        "SilentDeclared",
        *b"eng",
        48_000,
        2,
        aac.audio_specific_config(),
    ));
    let y = vec![48u8; w * h];
    let uv = vec![128u8; w * h / 4];
    for frame in 0..6u64 {
        let (sample, _) =
            encoder.encode_yuv420p(&topology, &y, &uv, &uv, frame * 1_000_000 / 30, frame == 0);
        writer
            .write_video_sample(&sample.avcc_sample, sample.keyframe)
            .unwrap();
    }
    writer.finish().unwrap();

    // Shared Mp4Writer must keep the declared-but-empty sound track so callers
    // and the product output audit see the true layout.
    let tracks = mp4::read_tracks(&empty_audio_mp4).unwrap();
    assert!(
        tracks.iter().any(|t| t.is_audio() && t.sizes.is_empty()),
        "shared Mp4Writer must preserve declared-but-empty audio tracks"
    );

    let audit_run = process(dir.path())
        .args(["--output-audit", empty_audio_mp4.to_str().unwrap()])
        .output()
        .unwrap();
    let audit_text = String::from_utf8_lossy(&audit_run.stdout);
    let audit_json: Value = serde_json::from_str(audit_text.trim())
        .unwrap_or_else(|e| panic!("audit JSON parse failed ({e}): stdout={audit_text} stderr={}", String::from_utf8_lossy(&audit_run.stderr)));
    assert_eq!(
        audit_json["clean"],
        json!(false),
        "output audit must truthfully report an empty sound track: {audit_json}"
    );
    let findings = audit_json["findings"].as_array().expect("findings array");
    assert!(
        findings
            .iter()
            .any(|f| f.as_str().is_some_and(|s| s.contains("the sound track carries no samples"))),
        "output audit must report empty sound track finding: {audit_json}"
    );

    // Rendering that source through teleprompter_overlay does not write an
    // empty audio track; its output audits cleanly with audio_tracks == 0.
    let rendered = dir.path().join("prompter-from-empty-audio.mp4");
    let receipt = operation(
        dir.path(),
        json!({
            "action": "render",
            "source": empty_audio_mp4,
            "output": rendered,
            "text": "CLEAN RENDER",
            "font_size": 3,
            "margin_left": 8,
            "margin_right": 8,
            "margin_top": 8,
            "margin_bottom": 8,
        }),
    );
    assert_eq!(receipt["frames"], json!(6));
    assert_eq!(receipt["audio_tracks"], json!(0));
    assert_eq!(receipt["audio_samples"], json!(0));
    let out_tracks = mp4::read_tracks(&rendered).unwrap();
    assert!(out_tracks.iter().all(|t| !t.is_audio()));

    let clean_audit = process(dir.path())
        .args(["--output-audit", rendered.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(
        clean_audit.status.success(),
        "teleprompter render should audit clean: stdout={} stderr={}",
        String::from_utf8_lossy(&clean_audit.stdout),
        String::from_utf8_lossy(&clean_audit.stderr)
    );
    let clean_json: Value =
        serde_json::from_str(String::from_utf8_lossy(&clean_audit.stdout).trim()).unwrap();
    assert_eq!(clean_json["clean"], json!(true), "{clean_json}");
    assert_eq!(clean_json["findings"], json!([]), "{clean_json}");
}
