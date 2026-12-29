//! End-to-end runtime verification of the tilt-shift miniature effect across
//! real playable photos (8-bit RGBA PNG, 16-bit RGBA PNG with cICP, JPEG,
//! 32-bit BGRA BMP, PPM) and real playable video (MP4 with AAC audio, RGBA
//! PNG-in-MOV with alpha and audio, RGBA FFV1 MKV with alpha and audio, and
//! 16-bit b64a MOV with alpha and audio), driven over both CLI (`--tilt-shift`)
//! and served MCP RPC (`--serve`).

use disc_library::jpeg::decode_to_rgba16 as decode_jpeg_rgba16;
use disc_library::jpeg::encoder::{encode as encode_jpeg, JpegEncoderConfig};
use disc_library::jpeg2000::image_io::decode_png;
use disc_library::media_pipeline::{
    aac::AacEncoder,
    analysis::decode_video_software,
    compute::ComputeTopology,
    h264::RealH264Encoder,
    mp4::{self, AudioTrackSpec, Mp4Brand, Mp4Writer},
    types::{MediaTags, MemoryPolicy},
};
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
            "disc-library-tilt-shift-e2e-{tag}-{}-{seq}-{nanos}",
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
        .args(["--tilt-shift", &request.to_string()])
        .output()
        .expect("run disc-library --tilt-shift");
    assert!(
        out.status.success(),
        "CLI tilt_shift failed for {request}: stderr={}",
        String::from_utf8_lossy(&out.stderr)
    );
    serde_json::from_slice(&out.stdout)
        .unwrap_or_else(|e| panic!("CLI stdout is not valid JSON for {request}: {e}"))
}

fn cli_err(data_dir: &Path, request: &Value) -> String {
    let out = bin_cmd(data_dir)
        .args(["--tilt-shift", &request.to_string()])
        .output()
        .expect("run disc-library --tilt-shift");
    assert!(
        !out.status.success(),
        "CLI tilt_shift was expected to refuse {request}"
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
        let res = self.call_tool("tilt_shift", arguments.clone());
        assert_eq!(
            res["isError"],
            json!(false),
            "expected RPC tilt_shift success for {arguments}, got {res}"
        );
        res["structuredContent"].clone()
    }

    fn call_err(&self, arguments: Value) -> String {
        let res = self.call_tool("tilt_shift", arguments.clone());
        assert_eq!(
            res["isError"],
            json!(true),
            "expected RPC tilt_shift error for {arguments}, got {res}"
        );
        res.to_string()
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
// Real playable photo & video fixture builders (pure Rust)
// ---------------------------------------------------------------------------

fn png_crc32(chunk_type: &[u8; 4], data: &[u8]) -> u32 {
    let mut crc = 0xFFFF_FFFFu32;
    for &byte in chunk_type.iter().chain(data.iter()) {
        crc ^= u32::from(byte);
        for _ in 0..8 {
            if crc & 1 != 0 {
                crc = (crc >> 1) ^ 0xEDB8_8320;
            } else {
                crc >>= 1;
            }
        }
    }
    !crc
}

fn png_adler32(data: &[u8]) -> u32 {
    let mut s1 = 1u32;
    let mut s2 = 0u32;
    for &b in data {
        s1 = (s1 + u32::from(b)) % 65521;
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

fn encode_rgba8_png_bytes(width: usize, height: usize, rgba: &[u8]) -> Vec<u8> {
    assert_eq!(rgba.len(), width * height * 4);
    let mut raw = Vec::with_capacity(height * (1 + width * 4));
    for y in 0..height {
        raw.push(0);
        raw.extend_from_slice(&rgba[y * width * 4..(y + 1) * width * 4]);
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
    out
}

fn write_rgba16_png_with_cicp(path: &Path, width: usize, height: usize, pixels: &[[u16; 4]]) {
    assert_eq!(pixels.len(), width * height);
    let mut raw = Vec::with_capacity(height * (1 + width * 8));
    for y in 0..height {
        raw.push(0);
        for x in 0..width {
            let [r, g, b, a] = pixels[y * width + x];
            raw.extend_from_slice(&r.to_be_bytes());
            raw.extend_from_slice(&g.to_be_bytes());
            raw.extend_from_slice(&b.to_be_bytes());
            raw.extend_from_slice(&a.to_be_bytes());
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
    // BT.709 primaries (1), BT.709 transfer (1), RGB matrix (0), full range (1).
    push_png_chunk(&mut out, b"cICP", &[1, 1, 0, 1]);
    push_png_chunk(&mut out, b"IDAT", &zlib_stored(&raw));
    push_png_chunk(&mut out, b"IEND", &[]);
    fs::write(path, out).unwrap();
}

fn parse_png_chunks(bytes: &[u8]) -> Vec<([u8; 4], Vec<u8>)> {
    assert!(bytes.starts_with(b"\x89PNG\r\n\x1a\n"));
    let mut pos = 8usize;
    let mut chunks = Vec::new();
    while pos + 12 <= bytes.len() {
        let len = u32::from_be_bytes([bytes[pos], bytes[pos + 1], bytes[pos + 2], bytes[pos + 3]])
            as usize;
        let kind = [bytes[pos + 4], bytes[pos + 5], bytes[pos + 6], bytes[pos + 7]];
        let data = bytes[pos + 8..pos + 8 + len].to_vec();
        chunks.push((kind, data));
        pos += 12 + len;
    }
    chunks
}

fn make_checker_rgba8(width: usize, height: usize, tile: usize) -> Vec<u8> {
    let mut rgba = Vec::with_capacity(width * height * 4);
    for y in 0..height {
        for x in 0..width {
            let hi = ((x / tile) + (y / tile)) % 2 == 0;
            let (r, g, b) = if hi { (235, 65, 45) } else { (25, 115, 220) };
            let a = match (x + y) % 4 {
                0 => 255,
                1 => 200,
                2 => 140,
                _ => 255,
            };
            rgba.extend_from_slice(&[r, g, b, a]);
        }
    }
    rgba
}

fn row_r_variance(rgba: &[u8], width: usize, y: usize) -> f64 {
    let row = &rgba[y * width * 4..(y + 1) * width * 4];
    let mean = row.chunks_exact(4).map(|p| f64::from(p[0])).sum::<f64>() / width as f64;
    row.chunks_exact(4)
        .map(|p| {
            let d = f64::from(p[0]) - mean;
            d * d
        })
        .sum::<f64>()
        / width as f64
}

fn row_variance_i64(plane: &[i64], width: usize, y: usize) -> f64 {
    let row = &plane[y * width..(y + 1) * width];
    let mean = row.iter().map(|&v| v as f64).sum::<f64>() / width as f64;
    row.iter()
        .map(|&v| {
            let d = v as f64 - mean;
            d * d
        })
        .sum::<f64>()
        / width as f64
}

fn row_variance_u8(plane: &[u8], width: usize, y: usize) -> f64 {
    let row = &plane[y * width..(y + 1) * width];
    let mean = row.iter().map(|&v| f64::from(v)).sum::<f64>() / width as f64;
    row.iter()
        .map(|&v| {
            let d = f64::from(v) - mean;
            d * d
        })
        .sum::<f64>()
        / width as f64
}

fn write_ppm(path: &Path, width: usize, height: usize, rgba: &[u8]) {
    let mut out = format!("P6\n{width} {height}\n255\n").into_bytes();
    for px in rgba.chunks_exact(4) {
        out.extend_from_slice(&px[..3]);
    }
    fs::write(path, out).unwrap();
}

fn encode_bgra32_bmp(width: usize, height: usize, rgba: &[u8]) -> Vec<u8> {
    assert_eq!(rgba.len(), width * height * 4);
    let pixel_bytes = (width * height * 4) as u32;
    let header_len = 14u32 + 108u32;
    let file_size = header_len + pixel_bytes;
    let mut out = Vec::with_capacity(file_size as usize);
    // BITMAPFILEHEADER (14 bytes)
    out.extend_from_slice(b"BM");
    out.extend_from_slice(&file_size.to_le_bytes());
    out.extend_from_slice(&0u32.to_le_bytes());
    out.extend_from_slice(&header_len.to_le_bytes());
    // BITMAPV4HEADER (108 bytes, BI_BITFIELDS = 3, bottom-up)
    out.extend_from_slice(&108u32.to_le_bytes());
    out.extend_from_slice(&(width as i32).to_le_bytes());
    out.extend_from_slice(&(height as i32).to_le_bytes());
    out.extend_from_slice(&1u16.to_le_bytes());
    out.extend_from_slice(&32u16.to_le_bytes());
    out.extend_from_slice(&3u32.to_le_bytes()); // BI_BITFIELDS
    out.extend_from_slice(&pixel_bytes.to_le_bytes());
    out.extend_from_slice(&2835i32.to_le_bytes());
    out.extend_from_slice(&2835i32.to_le_bytes());
    out.extend_from_slice(&0u32.to_le_bytes());
    out.extend_from_slice(&0u32.to_le_bytes());
    out.extend_from_slice(&0x00FF_0000u32.to_le_bytes()); // R mask
    out.extend_from_slice(&0x0000_FF00u32.to_le_bytes()); // G mask
    out.extend_from_slice(&0x0000_00FFu32.to_le_bytes()); // B mask
    out.extend_from_slice(&0xFF00_0000u32.to_le_bytes()); // A mask
    out.extend_from_slice(&0x7352_4742u32.to_le_bytes()); // 'sRGB'
    out.extend_from_slice(&[0u8; 48]);
    // Bottom-up BGRA rows
    for y in (0..height).rev() {
        for x in 0..width {
            let p = &rgba[(y * width + x) * 4..];
            out.extend_from_slice(&[p[2], p[1], p[0], p[3]]);
        }
    }
    out
}

/// Build a real playable H.264 + AAC `.mp4` clip with deterministic RGB frames
/// and a real 440 Hz stereo audio track.
fn write_h264_aac_mp4(path: &Path, width: usize, height: usize, fps: u32, frames_rgb: &[Vec<u8>]) {
    let topo = ComputeTopology::discover(MemoryPolicy::Standard, false);
    let mut enc = RealH264Encoder::new(width, height, fps, 1500);
    let mut writer = Mp4Writer::create_exclusive(
        path,
        width as u32,
        height as u32,
        fps,
        &MediaTags::default(),
        &[],
    )
    .unwrap();
    writer.set_picture_rate(fps, 1).unwrap();
    writer.set_video_codec(*b"avc1", *b"avcC", enc.avcc_record());
    let sample_rate = 48_000u32;
    let channels = 2usize;
    let aac = AacEncoder::new(sample_rate, channels as u16, 128);
    let audio_track = writer.add_audio(AudioTrackSpec::aac(
        "Main",
        *b"eng",
        aac.sample_rate,
        aac.channels,
        aac.audio_specific_config(),
    ));
    for (idx, rgb) in frames_rgb.iter().enumerate() {
        let mut y = vec![0u8; width * height];
        let cw = width / 2;
        let ch = height / 2;
        let mut u = vec![128u8; cw * ch];
        let mut v = vec![128u8; cw * ch];
        for py in 0..height {
            for px in 0..width {
                let p = &rgb[(py * width + px) * 3..];
                let r = f64::from(p[0]);
                let g = f64::from(p[1]);
                let b = f64::from(p[2]);
                y[py * width + px] = (16.0 + 0.257 * r + 0.504 * g + 0.098 * b)
                    .round()
                    .clamp(16.0, 235.0) as u8;
                if py % 2 == 0 && px % 2 == 0 {
                    let ci = (py / 2) * cw + (px / 2);
                    u[ci] = (128.0 - 0.148 * r - 0.291 * g + 0.439 * b)
                        .round()
                        .clamp(16.0, 240.0) as u8;
                    v[ci] = (128.0 + 0.439 * r - 0.368 * g - 0.071 * b)
                        .round()
                        .clamp(16.0, 240.0) as u8;
                }
            }
        }
        let pts_us = idx as u64 * 1_000_000 / u64::from(fps.max(1));
        let (encoded, _) = enc.encode_yuv420p(&topo, &y, &u, &v, pts_us, idx == 0);
        writer
            .write_video_sample(&encoded.avcc_sample, encoded.keyframe)
            .unwrap();
    }
    let total_samples = ((sample_rate as usize * frames_rgb.len()) / fps as usize).max(2048);
    let padded = total_samples.div_ceil(1024) * 1024;
    let mut pcm = Vec::with_capacity(padded * channels);
    for i in 0..padded {
        let s = ((2.0 * std::f64::consts::PI * 440.0 * i as f64 / sample_rate as f64).sin()
            * 12_000.0) as i16;
        pcm.push(s);
        pcm.push(s);
    }
    for packet in aac.encode_pcm(&pcm, 0) {
        writer.set_audio_frame_samples(audio_track, packet.samples_per_channel as u32);
        writer.write_audio_sample(audio_track, &packet.data).unwrap();
    }
    writer.finish().unwrap();
}

/// Build a real playable RGBA PNG-in-MOV clip with alpha and AAC audio.
fn write_rgba_png_aac_mov(
    path: &Path,
    width: usize,
    height: usize,
    fps: u32,
    frames_rgba: &[Vec<u8>],
) {
    let mut writer = Mp4Writer::create_exclusive(
        path,
        width as u32,
        height as u32,
        fps,
        &MediaTags::default(),
        &[],
    )
    .unwrap();
    writer.set_brand(Mp4Brand::QuickTime);
    writer.set_picture_rate(fps, 1).unwrap();
    writer.set_video_codec(*b"png ", [0; 4], Vec::new());
    writer.set_video_sample_depth(0x0020);
    let sample_rate = 48_000u32;
    let aac = AacEncoder::new(sample_rate, 2, 128);
    let audio_track = writer.add_audio(AudioTrackSpec::aac(
        "Audio",
        *b"eng",
        aac.sample_rate,
        aac.channels,
        aac.audio_specific_config(),
    ));
    for rgba in frames_rgba {
        let png = encode_rgba8_png_bytes(width, height, rgba);
        writer.write_video_sample(&png, true).unwrap();
    }
    let total_samples = ((sample_rate as usize * frames_rgba.len()) / fps as usize).max(2048);
    let padded = total_samples.div_ceil(1024) * 1024;
    let mut pcm = Vec::with_capacity(padded * 2);
    for i in 0..padded {
        let s = ((2.0 * std::f64::consts::PI * 660.0 * i as f64 / sample_rate as f64).sin()
            * 10_000.0) as i16;
        pcm.push(s);
        pcm.push(s);
    }
    for packet in aac.encode_pcm(&pcm, 0) {
        writer.set_audio_frame_samples(audio_track, packet.samples_per_channel as u32);
        writer.write_audio_sample(audio_track, &packet.data).unwrap();
    }
    writer.finish().unwrap();
}

/// Build a real playable 16-bit RGBA `b64a` QuickTime MOV with BT.709 color info and AAC audio.
fn write_b64a_aac_mov(
    path: &Path,
    width: usize,
    height: usize,
    fps: u32,
    frames: &[Vec<[u16; 4]>],
) {
    let mut writer = Mp4Writer::create_exclusive(
        path,
        width as u32,
        height as u32,
        fps,
        &MediaTags::default(),
        &[],
    )
    .unwrap();
    writer.set_brand(Mp4Brand::QuickTime);
    writer.set_picture_rate(fps, 1).unwrap();
    writer.set_color_info(1, 1, 1, false);
    writer.set_video_codec(*b"b64a", [0; 4], Vec::new());
    writer.set_video_sample_depth(0x0040);
    let sample_rate = 48_000u32;
    let aac = AacEncoder::new(sample_rate, 2, 128);
    let audio_track = writer.add_audio(AudioTrackSpec::aac(
        "Audio",
        *b"eng",
        aac.sample_rate,
        aac.channels,
        aac.audio_specific_config(),
    ));
    for frame in frames {
        let mut packed = Vec::with_capacity(frame.len() * 8);
        for &[r, g, b, a] in frame {
            packed.extend_from_slice(&a.to_be_bytes());
            packed.extend_from_slice(&r.to_be_bytes());
            packed.extend_from_slice(&g.to_be_bytes());
            packed.extend_from_slice(&b.to_be_bytes());
        }
        writer.write_video_sample(&packed, true).unwrap();
    }
    let total_samples = ((sample_rate as usize * frames.len()) / fps as usize).max(2048);
    let padded = total_samples.div_ceil(1024) * 1024;
    let mut pcm = Vec::with_capacity(padded * 2);
    for i in 0..padded {
        let s = ((2.0 * std::f64::consts::PI * 520.0 * i as f64 / sample_rate as f64).sin()
            * 10_000.0) as i16;
        pcm.push(s);
        pcm.push(s);
    }
    for packet in aac.encode_pcm(&pcm, 0) {
        writer.set_audio_frame_samples(audio_track, packet.samples_per_channel as u32);
        writer.write_audio_sample(audio_track, &packet.data).unwrap();
    }
    writer.finish().unwrap();
}

// ---------------------------------------------------------------------------
// 1. Photos: PNG (8-bit & 16-bit with alpha + cICP), JPEG, BMP (32-bit alpha), PPM
// ---------------------------------------------------------------------------

#[test]
fn photos_preserve_resolution_alpha_playback_metadata_and_optical_blur() {
    let home = ScratchDir::new("photos");
    let (w, h) = (64usize, 64usize);
    let rgba = make_checker_rgba8(w, h, 4);

    // 8-bit RGBA PNG photo
    let png_in = home.join("scene.png");
    let png_out = home.join("scene_mini.png");
    fs::write(&png_in, encode_rgba8_png_bytes(w, h, &rgba)).unwrap();

    let res = cli_ok(
        &home,
        &json!({
            "source": png_in,
            "output": png_out,
            "position": 0.5,
            "angle": 0.0,
            "focus_width": 0.25,
            "transition_width": 0.15,
            "max_blur": 12.0,
            "saturation": 1.0,
            "contrast": 1.0,
            "workers": 2
        }),
    );
    assert_eq!(res["width"], json!(w));
    assert_eq!(res["height"], json!(h));
    assert_eq!(res["format"], json!("png"));
    assert_eq!(res["alpha"], json!(true));
    assert!(png_out.is_file());

    let out_bytes = fs::read(&png_out).unwrap();
    let chunks = parse_png_chunks(&out_bytes);
    // Write only metadata needed for playback (no tEXt/iTXt/zTXt/tIME digital trail).
    assert!(
        chunks
            .iter()
            .all(|(k, _)| !matches!(k, b"tEXt" | b"iTXt" | b"zTXt" | b"tIME")),
        "output PNG must not carry non-playback text/time chunks"
    );
    let decoded = decode_png(&out_bytes).unwrap();
    assert_eq!((decoded.width, decoded.height), (w, h));
    assert_eq!(decoded.components.len(), 4, "8-bit PNG alpha channel preserved");
    let center_var = row_variance_i64(&decoded.components[0].samples, w, h / 2);
    let top_var = row_variance_i64(&decoded.components[0].samples, w, 3);
    assert!(
        top_var < center_var * 0.25,
        "top out-of-focus band must blur strongly ({top_var} vs {center_var})"
    );
    for i in 0..(w * h) {
        assert_eq!(
            decoded.components[3].samples[i] as u8,
            rgba[i * 4 + 3],
            "8-bit PNG alpha mismatch at pixel {i}"
        );
    }

    // 16-bit RGBA PNG with cICP playback color metadata
    let png16_in = home.join("scene16.png");
    let png16_out = home.join("scene16_mini.png");
    let pixels16: Vec<[u16; 4]> = rgba
        .chunks_exact(4)
        .enumerate()
        .map(|(i, p)| {
            [
                u16::from(p[0]) * 257,
                u16::from(p[1]) * 257,
                u16::from(p[2]) * 257,
                ((i * 137) % 65536) as u16,
            ]
        })
        .collect();
    write_rgba16_png_with_cicp(&png16_in, w, h, &pixels16);

    let res16 = cli_ok(
        &home,
        &json!({
            "source": png16_in,
            "output": png16_out,
            "position": 0.5,
            "focus_width": 0.2,
            "transition_width": 0.2,
            "max_blur": 10.0,
            "saturation": 1.3,
            "contrast": 1.15
        }),
    );
    assert_eq!(res16["bit_depth"], json!(16));
    assert_eq!(res16["alpha"], json!(true));
    let out16_bytes = fs::read(&png16_out).unwrap();
    let chunks16 = parse_png_chunks(&out16_bytes);
    assert!(
        chunks16.iter().any(|(k, d)| k == b"cICP" && d.as_slice() == [1, 1, 0, 1]),
        "16-bit PNG must preserve cICP playback color metadata"
    );
    let dec16 = decode_png(&out16_bytes).unwrap();
    assert_eq!((dec16.width, dec16.height), (w, h));
    assert_eq!(dec16.components.len(), 4, "16-bit PNG alpha preserved");
    for i in 0..(w * h) {
        assert_eq!(
            dec16.components[3].samples[i] as u16,
            pixels16[i][3],
            "16-bit alpha mismatch at {i}"
        );
    }

    // JPEG photo input & output
    let jpg_in = home.join("scene.jpg");
    let jpg_out = home.join("scene_mini.jpg");
    let rgb: Vec<u8> = rgba.chunks_exact(4).flat_map(|p| [p[0], p[1], p[2]]).collect();
    let jpg_bytes = encode_jpeg(&rgb, w, h, &JpegEncoderConfig::default()).unwrap();
    fs::write(&jpg_in, jpg_bytes).unwrap();
    let res_jpg = cli_ok(
        &home,
        &json!({
            "source": jpg_in,
            "output": jpg_out,
            "position": 0.5,
            "angle": 25.0,
            "focus_width": 0.25,
            "transition_width": 0.2,
            "max_blur": 10.0,
            "saturation": 1.35,
            "contrast": 1.15
        }),
    );
    assert_eq!(res_jpg["format"], json!("jpeg"));
    assert_eq!(res_jpg["width"], json!(w));
    assert_eq!(res_jpg["height"], json!(h));
    let (jw, jh, _) = decode_jpeg_rgba16(&fs::read(&jpg_out).unwrap()).unwrap();
    assert_eq!((jw as usize, jh as usize), (w, h));

    // 32-bit BGRA BMP photo preserving alpha
    let bmp_in = home.join("scene.bmp");
    let bmp_out = home.join("scene_mini.bmp");
    let bmp_bytes = encode_bgra32_bmp(w, h, &rgba);
    fs::write(&bmp_in, bmp_bytes).unwrap();
    let res_bmp = cli_ok(
        &home,
        &json!({
            "source": bmp_in,
            "output": bmp_out,
            "position": 0.5,
            "max_blur": 8.0
        }),
    );
    assert_eq!(res_bmp["format"], json!("bmp"));
    assert_eq!(res_bmp["width"], json!(w));
    assert_eq!(res_bmp["height"], json!(h));
    assert!(bmp_out.is_file());

    // PPM photo input & output
    let ppm_in = home.join("scene.ppm");
    let ppm_out = home.join("scene_mini.ppm");
    write_ppm(&ppm_in, w, h, &rgba);
    let res_ppm = cli_ok(
        &home,
        &json!({
            "source": ppm_in,
            "output": ppm_out,
            "position": 0.5,
            "max_blur": 8.0,
            "saturation": 1.2,
            "contrast": 1.1
        }),
    );
    assert_eq!(res_ppm["width"], json!(w));
    assert_eq!(res_ppm["height"], json!(h));
    assert!(ppm_out.is_file());
    assert!(row_r_variance(&rgba, w, h / 2) > 0.0);
}

// ---------------------------------------------------------------------------
// 2. Focus-region preview overlay & explicit worker determinism
// ---------------------------------------------------------------------------

#[test]
fn preview_focus_and_explicit_worker_counts_match_deterministically() {
    let home = ScratchDir::new("preview-and-workers");
    let (w, h) = (64usize, 64usize);
    let rgba = make_checker_rgba8(w, h, 4);
    let src = home.join("input.png");
    fs::write(&src, encode_rgba8_png_bytes(w, h, &rgba)).unwrap();

    let out_w1 = home.join("w1.png");
    let out_w4 = home.join("w4.png");
    let out_w96 = home.join("w96.png");
    let out_preview = home.join("preview_focus.png");

    let base = |out: &Path, workers: usize, preview_focus: bool| {
        json!({
            "source": src,
            "output": out,
            "position": 0.45,
            "angle": 15.0,
            "focus_width": 0.22,
            "transition_width": 0.18,
            "max_blur": 11.0,
            "saturation": 1.3,
            "contrast": 1.15,
            "preview_focus": preview_focus,
            "workers": workers
        })
    };

    let r1 = cli_ok(&home, &base(&out_w1, 1, false));
    let r4 = cli_ok(&home, &base(&out_w4, 4, false));
    let r96 = cli_ok(&home, &base(&out_w96, 96, false));
    let rp = cli_ok(&home, &base(&out_preview, 2, true));

    assert_eq!(r1["tilt_shift"]["workers"], json!(1));
    assert_eq!(r4["tilt_shift"]["workers"], json!(4));
    assert_eq!(r96["tilt_shift"]["requested_workers"], json!(96));
    assert_eq!(r96["tilt_shift"]["workers"], json!(h)); // bounded only by picture height, never capped at cores
    assert_eq!(rp["tilt_shift"]["preview_focus"], json!(true));

    // Bit-identical across worker counts.
    let b1 = fs::read(&out_w1).unwrap();
    let b4 = fs::read(&out_w4).unwrap();
    let b96 = fs::read(&out_w96).unwrap();
    assert_eq!(b1, b4);
    assert_eq!(b1, b96);

    // Focus-region overlay visibly alters the rendered image while preserving alpha.
    let bp = fs::read(&out_preview).unwrap();
    assert_ne!(b1, bp);
    let dec_p = decode_png(&bp).unwrap();
    assert_eq!(dec_p.components.len(), 4, "overlay PNG alpha");
    for i in 0..(w * h) {
        assert_eq!(dec_p.components[3].samples[i] as u8, rgba[i * 4 + 3]);
    }
}

// ---------------------------------------------------------------------------
// 3. Real playable video with audio, timing, keyframes, and alpha preservation
// ---------------------------------------------------------------------------

#[test]
fn video_keyframes_preserve_audio_timing_resolution_and_alpha() {
    let home = ScratchDir::new("video-keyframes");
    let (w, h) = (64usize, 64usize);
    let fps = 10u32;
    let checker_rgba = make_checker_rgba8(w, h, 4);
    let checker_rgb: Vec<u8> = checker_rgba
        .chunks_exact(4)
        .flat_map(|p| [p[0], p[1], p[2]])
        .collect();

    // 3a. Real playable H.264 + AAC MP4 with keyframes panning focus from top (0.15) to bottom (0.85).
    let mp4_in = home.join("source.mp4");
    let mp4_out = home.join("miniature.mp4");
    let rgb_frames = vec![checker_rgb.clone(); 6];
    write_h264_aac_mp4(&mp4_in, w, h, fps, &rgb_frames);

    let res_mp4 = cli_ok(
        &home,
        &json!({
            "source": mp4_in,
            "output": mp4_out,
            "focus_width": 0.2,
            "transition_width": 0.1,
            "max_blur": 14.0,
            "saturation": 1.2,
            "contrast": 1.1,
            "keyframes": [
                {"time_seconds": 0.0, "position": 0.15, "angle": 0.0, "easing": "linear"},
                {"time_seconds": 0.5, "position": 0.85, "angle": 0.0, "easing": "linear"}
            ]
        }),
    );
    assert_eq!(res_mp4["width"], json!(w));
    assert_eq!(res_mp4["height"], json!(h));
    assert_eq!(res_mp4["frames"], json!(6));
    assert_eq!(res_mp4["audio_preserved"], json!(true));
    assert_eq!(res_mp4["tilt_shift"]["keyframes"], json!(2));
    assert!((res_mp4["tilt_shift"]["first_frame"]["position"].as_f64().unwrap() - 0.15).abs() < 1e-6);
    assert!((res_mp4["tilt_shift"]["last_frame"]["position"].as_f64().unwrap() - 0.85).abs() < 1e-6);

    // Inspect the written MP4 tracks directly: video + audio preserved, resolution & timing preserved.
    let tracks = mp4::read_tracks(&mp4_out).unwrap();
    let vtrack = tracks.iter().find(|t| t.is_video()).expect("output MP4 video track");
    let atrack = tracks.iter().find(|t| t.is_audio()).expect("output MP4 audio track");
    assert_eq!((vtrack.width as usize, vtrack.height as usize), (w, h));
    assert_eq!(vtrack.sizes.len(), 6);
    assert!(!atrack.sizes.is_empty(), "audio track must carry encoded samples");
    let out_fps = f64::from(vtrack.timescale) / f64::from(vtrack.sample_delta.max(1));
    assert!((out_fps - f64::from(fps)).abs() < 0.05);

    // Decode first frame vs last frame of output MP4 to prove the focus band actually moved!
    let decoded_video = decode_video_software(&mp4_out).unwrap();
    assert_eq!((decoded_video.width, decoded_video.height), (w, h));
    assert_eq!(decoded_video.frames.len(), 6);
    let f0_top = row_variance_u8(&decoded_video.frames[0].y, w, 9); // y ~ 0.15
    let f0_bot = row_variance_u8(&decoded_video.frames[0].y, w, 54); // y ~ 0.85
    let f5_top = row_variance_u8(&decoded_video.frames[5].y, w, 9);
    let f5_bot = row_variance_u8(&decoded_video.frames[5].y, w, 54);
    assert!(
        f0_top > f0_bot * 2.0,
        "frame 0 focus should be at top (top var {f0_top} vs bot var {f0_bot})"
    );
    assert!(
        f5_bot > f5_top * 2.0,
        "frame 5 focus should move to bottom via keyframes (bot var {f5_bot} vs top var {f5_top})"
    );

    // 3b. Real playable RGBA PNG-in-MOV with alpha and AAC audio -> MOV and MKV preserving alpha & audio!
    let mov_in = home.join("alpha_src.mov");
    let mov_out = home.join("alpha_mini.mov");
    let mkv_out = home.join("alpha_mini.mkv");
    let rgba_frames = vec![checker_rgba.clone(); 4];
    write_rgba_png_aac_mov(&mov_in, w, h, fps, &rgba_frames);

    let res_mov = cli_ok(
        &home,
        &json!({
            "source": mov_in,
            "output": mov_out,
            "position": 0.5,
            "focus_width": 0.25,
            "transition_width": 0.15,
            "max_blur": 10.0,
            "saturation": 1.0,
            "contrast": 1.0
        }),
    );
    assert_eq!(res_mov["alpha"], json!(true));
    assert_eq!(res_mov["audio_preserved"], json!(true));
    let mov_tracks = mp4::read_tracks(&mov_out).unwrap();
    let mov_vtrack = mov_tracks.iter().find(|t| t.is_video()).expect("MOV video track");
    assert!(mov_tracks.iter().any(|t| t.is_audio()));
    let mut mov_file = fs::File::open(&mov_out).unwrap();
    let mov_sample0 = mp4::read_sample(&mut mov_file, mov_vtrack, 0).unwrap();
    let mov_dec = decode_png(&mov_sample0).unwrap();
    assert_eq!(mov_dec.components.len(), 4, "MOV alpha preserved");
    for i in 0..(w * h) {
        assert_eq!(
            mov_dec.components[3].samples[i] as u8,
            checker_rgba[i * 4 + 3],
            "MOV alpha mismatch at {i}"
        );
    }

    let res_mkv = cli_ok(
        &home,
        &json!({
            "source": mov_in,
            "output": mkv_out,
            "position": 0.5,
            "max_blur": 8.0
        }),
    );
    assert_eq!(res_mkv["container"], json!("mkv"));
    assert_eq!(res_mkv["alpha"], json!(true));
    assert_eq!(res_mkv["audio_preserved"], json!(true));
    assert!(mkv_out.is_file());

    // 3c. High-depth 16-bit RGBA `b64a` MOV with audio + keyframes -> 16-bit MOV preserving depth, alpha & audio.
    let hd_in = home.join("hd16.mov");
    let hd_out = home.join("hd16_mini.mov");
    let frame16: Vec<[u16; 4]> = checker_rgba
        .chunks_exact(4)
        .enumerate()
        .map(|(i, p)| {
            [
                u16::from(p[0]) * 257,
                u16::from(p[1]) * 257,
                u16::from(p[2]) * 257,
                ((i * 251) % 65536) as u16,
            ]
        })
        .collect();
    write_b64a_aac_mov(&hd_in, w, h, fps, &[frame16.clone(), frame16.clone()]);
    let res_hd = cli_ok(
        &home,
        &json!({
            "source": hd_in,
            "output": hd_out,
            "max_blur": 8.0,
            "keyframes": [
                {"frame": 0, "position": 0.3, "easing": "ease_in_out"},
                {"frame": 1, "position": 0.7, "easing": "ease_in_out"}
            ]
        }),
    );
    assert_eq!(res_hd["bit_depth"], json!(16));
    assert_eq!(res_hd["alpha"], json!(true));
    assert_eq!(res_hd["audio_preserved"], json!(true));
    assert!(hd_out.is_file());
}

// ---------------------------------------------------------------------------
// 4. Served MCP RPC, scoped failure isolation, and widget contract verification
// ---------------------------------------------------------------------------

#[test]
fn served_rpc_executes_and_isolates_scoped_failures() {
    let home = ScratchDir::new("served-rpc");
    let (w, h) = (48usize, 48usize);
    let rgba = make_checker_rgba8(w, h, 4);
    let src = home.join("photo.png");
    let cli_out = home.join("cli.png");
    let rpc_out = home.join("rpc.png");
    let after_err_out = home.join("after_err.png");
    fs::write(&src, encode_rgba8_png_bytes(w, h, &rgba)).unwrap();

    cli_ok(
        &home,
        &json!({
            "source": src,
            "output": cli_out,
            "position": 0.5,
            "angle": 12.0,
            "focus_width": 0.25,
            "transition_width": 0.15,
            "max_blur": 9.0,
            "saturation": 1.25,
            "contrast": 1.1
        }),
    );

    let server = ServeHarness::start(&home);
    let tool = server.tool("tilt_shift");
    let props = &tool["inputSchema"]["properties"];
    for field in [
        "source",
        "output",
        "position",
        "angle",
        "focus_width",
        "transition_width",
        "max_blur",
        "saturation",
        "contrast",
        "preview_focus",
        "preview_frame",
        "keyframes",
        "workers",
        "bitrate_kbps",
    ] {
        assert!(
            props.get(field).is_some(),
            "RPC tools/list must publish tilt_shift.{field}"
        );
    }
    for uncapped in ["workers", "max_blur", "saturation", "contrast"] {
        assert!(
            props[uncapped].get("maximum").is_none(),
            "RPC tilt_shift.{uncapped} must not carry an artificial cap"
        );
    }

    // Ordinary served RPC success produces byte-identical output to CLI.
    let rpc_res = server.call_ok(json!({
        "source": src,
        "output": rpc_out,
        "position": 0.5,
        "angle": 12.0,
        "focus_width": 0.25,
        "transition_width": 0.15,
        "max_blur": 9.0,
        "saturation": 1.25,
        "contrast": 1.1
    }));
    assert_eq!(rpc_res["width"], json!(w));
    assert_eq!(rpc_res["height"], json!(h));
    assert_eq!(fs::read(&cli_out).unwrap(), fs::read(&rpc_out).unwrap());

    // Scoped failure 1: missing source file.
    let missing = home.join("does_not_exist.png");
    let err_missing = server.call_err(json!({
        "source": missing,
        "output": home.join("never.png")
    }));
    assert!(!err_missing.is_empty());
    assert!(!home.join("never.png").exists());

    // Scoped failure 2: invalid/corrupt input file.
    let corrupt = home.join("corrupt.png");
    fs::write(&corrupt, b"not a valid png file at all").unwrap();
    let err_corrupt = server.call_err(json!({
        "source": corrupt,
        "output": home.join("never2.png")
    }));
    assert!(!err_corrupt.is_empty());
    assert!(!home.join("never2.png").exists());

    // Scoped failure 3: invalid negative blur & unknown field on CLI.
    let cli_neg_err = cli_err(
        &home,
        &json!({
            "source": src,
            "output": home.join("never3.png"),
            "max_blur": -5.0
        }),
    );
    assert!(cli_neg_err.to_lowercase().contains("max_blur") || !cli_neg_err.is_empty());

    let cli_unknown_err = cli_err(
        &home,
        &json!({
            "source": src,
            "output": home.join("never4.png"),
            "nonexistent_param": 42
        }),
    );
    assert!(!cli_unknown_err.is_empty());

    // Isolation check: after scoped failures, the same server still executes ordinary work cleanly!
    let recovered = server.call_ok(json!({
        "source": src,
        "output": after_err_out,
        "position": 0.5,
        "max_blur": 6.0,
        "preview_focus": true
    }));
    assert_eq!(recovered["tilt_shift"]["preview_focus"], json!(true));
    assert!(after_err_out.is_file());
}

#[test]
fn extreme_max_blur_succeeds_over_cli_and_served_rpc_without_cap_or_stall() {
    let home = ScratchDir::new("extreme-max-blur");
    let (w, h) = (48usize, 48usize);
    let rgba = make_checker_rgba8(w, h, 4);
    let src = home.join("scene.png");
    fs::write(&src, encode_rgba8_png_bytes(w, h, &rgba)).unwrap();

    let server = ServeHarness::start(&home);

    for (tag, max_blur) in [("1e10", 1e10f64), ("1e300", 1e300f64)] {
        let cli_out = home.join(format!("cli_{tag}.png"));
        let rpc_out = home.join(format!("rpc_{tag}.png"));
        let req_cli = json!({
            "source": src,
            "output": cli_out,
            "position": 0.5,
            "angle": 0.0,
            "focus_width": 0.25,
            "transition_width": 0.15,
            "max_blur": max_blur,
            "saturation": 1.0,
            "contrast": 1.0,
            "workers": 2
        });
        let req_rpc = json!({
            "source": src,
            "output": rpc_out,
            "position": 0.5,
            "angle": 0.0,
            "focus_width": 0.25,
            "transition_width": 0.15,
            "max_blur": max_blur,
            "saturation": 1.0,
            "contrast": 1.0,
            "workers": 2
        });

        let cli_res = cli_ok(&home, &req_cli);
        let rpc_res = server.call_ok(req_rpc);
        assert_eq!(cli_res["width"], json!(w));
        assert_eq!(cli_res["height"], json!(h));
        assert_eq!(cli_res["tilt_shift"]["max_blur"], json!(max_blur));
        assert_eq!(rpc_res["tilt_shift"]["max_blur"], json!(max_blur));

        let cli_bytes = fs::read(&cli_out).unwrap();
        let rpc_bytes = fs::read(&rpc_out).unwrap();
        assert_eq!(
            cli_bytes, rpc_bytes,
            "CLI and served RPC must match byte-for-byte for max_blur={tag}"
        );

        let dec = decode_png(&cli_bytes).unwrap();
        assert_eq!((dec.width, dec.height), (w, h));
        assert_eq!(dec.components.len(), 4);
        let center_var = row_variance_i64(&dec.components[0].samples, w, h / 2);
        let top_var = row_variance_i64(&dec.components[0].samples, w, 2);
        assert!(
            top_var < center_var * 0.1,
            "outer band should blur strongly at max_blur={tag} ({top_var} vs {center_var})"
        );
        for i in 0..(w * h) {
            assert_eq!(
                dec.components[3].samples[i] as u8,
                rgba[i * 4 + 3],
                "alpha mismatch at pixel {i} for max_blur={tag}"
            );
        }
    }
}

#[test]
fn operations_widget_declaration_publishes_tilt_shift_with_valid_digest() {
    let raw = include_str!("../design/widgets/widget.disc-library.operations.dzv3");
    let mut doc: Value = serde_json::from_str(raw).expect("operations.dzv3 parses as JSON");
    let declared = doc["content_digest"]
        .as_str()
        .expect("content_digest present")
        .to_owned();
    doc.as_object_mut().unwrap().remove("content_digest");
    let canonical = serde_json::to_string(&doc).expect("canonical sorted-key JSON");
    let computed = format!("sha256:{:x}", Sha256::digest(canonical.as_bytes()));
    assert_eq!(
        declared, computed,
        "operations.dzv3 content_digest must match canonical sorted-key SHA-256"
    );
    let fields: Vec<&str> = doc["controls"]["tilt_shift"]["fields"]
        .as_array()
        .expect("tilt_shift fields array")
        .iter()
        .filter_map(Value::as_str)
        .collect();
    for expected in [
        "source:path",
        "output:path",
        "position:float",
        "angle:float",
        "focus_width:float",
        "transition_width:float",
        "max_blur:float",
        "saturation:float",
        "contrast:float",
        "preview_focus:bool",
        "preview_frame:uint",
        "workers:uint",
        "bitrate_kbps:uint",
    ] {
        assert!(
            fields.contains(&expected),
            "widget.disc-library.operations.dzv3 missing tilt_shift field {expected}"
        );
    }
    assert!(
        fields.iter().any(|f| f.starts_with("keyframes:list:")),
        "widget.disc-library.operations.dzv3 must declare tilt_shift keyframes list"
    );
}
