//! End-to-end verification of the `motion_blur` feature on real playable photos
//! (PPM, 8-bit RGBA PNG, 16-bit RGBA PNG) and real playable video (H.264+AAC
//! MP4, RGBA PNG+AAC MOV, FFV1 RGBA+audio MKV, 16-bit b64a MOV) across CLI,
//! served MCP/RPC, settings registry, and widget diagnostics.

use disc_library::media_pipeline::{
    aac::AacEncoder,
    compute::ComputeTopology,
    h264::{H264EncoderConfig, RateControlMode, RealH264Encoder},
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
            "disc-library-motion-blur-e2e-{tag}-{}-{seq}-{nanos}",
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
    cmd.current_dir(data_dir).env("DISC_LIBRARY_DATA", data_dir);
    cmd
}

fn cli_ok(data_dir: &Path, request: &Value) -> Value {
    let out = bin_cmd(data_dir)
        .args(["--motion-blur", &request.to_string()])
        .output()
        .expect("run disc-library --motion-blur");
    assert!(
        out.status.success(),
        "CLI motion_blur failed for {request}: stderr={}",
        String::from_utf8_lossy(&out.stderr)
    );
    serde_json::from_slice(&out.stdout)
        .unwrap_or_else(|e| panic!("CLI stdout is not valid JSON for {request}: {e}"))
}

fn cli_err(data_dir: &Path, request: &Value) -> String {
    let out = bin_cmd(data_dir)
        .args(["--motion-blur", &request.to_string()])
        .output()
        .expect("run disc-library --motion-blur");
    assert!(
        !out.status.success(),
        "CLI motion_blur was expected to refuse {request}"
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
        let res = self.call_tool("motion_blur", arguments.clone());
        assert_eq!(
            res["isError"],
            json!(false),
            "expected RPC motion_blur success for {arguments}, got {res}"
        );
        res["structuredContent"].clone()
    }

    fn call_err(&self, arguments: Value) -> String {
        let res = self.call_tool("motion_blur", arguments.clone());
        assert_eq!(
            res["isError"],
            json!(true),
            "expected RPC motion_blur error for {arguments}, got {res}"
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
// Minimal standards-compliant PNG and video fixture builders & decoders
// ---------------------------------------------------------------------------

fn png_crc32(chunk_type: &[u8; 4], data: &[u8]) -> u32 {
    let mut crc = 0xFFFF_FFFFu32;
    for &byte in chunk_type.iter().chain(data.iter()) {
        crc ^= u32::from(byte);
        for _ in 0..8 {
            crc = if (crc & 1) != 0 {
                (crc >> 1) ^ 0xEDB8_8320
            } else {
                crc >> 1
            };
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

fn png_chunk(out: &mut Vec<u8>, kind: &[u8; 4], data: &[u8]) {
    out.extend_from_slice(&(data.len() as u32).to_be_bytes());
    out.extend_from_slice(kind);
    out.extend_from_slice(data);
    out.extend_from_slice(&png_crc32(kind, data).to_be_bytes());
}

fn zlib_stored(raw: &[u8]) -> Vec<u8> {
    let mut z = Vec::with_capacity(raw.len() + 32);
    z.extend_from_slice(&[0x78, 0x01]);
    let mut pos = 0usize;
    while pos < raw.len() {
        let end = (pos + 65535).min(raw.len());
        let final_flag = u8::from(end == raw.len());
        let len = (end - pos) as u16;
        z.push(final_flag);
        z.extend_from_slice(&len.to_le_bytes());
        z.extend_from_slice(&(!len).to_le_bytes());
        z.extend_from_slice(&raw[pos..end]);
        pos = end;
    }
    z.extend_from_slice(&png_adler32(raw).to_be_bytes());
    z
}

fn encode_rgba8_png(width: u32, height: u32, rgba: &[u8]) -> Vec<u8> {
    let w = width as usize;
    let h = height as usize;
    assert_eq!(rgba.len(), w * h * 4);
    let mut raw = Vec::with_capacity(h * (1 + w * 4));
    for y in 0..h {
        raw.push(0); // filter = None
        raw.extend_from_slice(&rgba[y * w * 4..(y + 1) * w * 4]);
    }
    let mut out = b"\x89PNG\r\n\x1a\n".to_vec();
    let mut ihdr = Vec::with_capacity(13);
    ihdr.extend_from_slice(&width.to_be_bytes());
    ihdr.extend_from_slice(&height.to_be_bytes());
    ihdr.extend_from_slice(&[8, 6, 0, 0, 0]); // 8-bit RGBA
    png_chunk(&mut out, b"IHDR", &ihdr);
    png_chunk(&mut out, b"IDAT", &zlib_stored(&raw));
    png_chunk(&mut out, b"IEND", &[]);
    out
}

fn encode_rgba16_png(width: u32, height: u32, pixels: &[[u16; 4]]) -> Vec<u8> {
    let w = width as usize;
    let h = height as usize;
    assert_eq!(pixels.len(), w * h);
    let mut raw = Vec::with_capacity(h * (1 + w * 8));
    for y in 0..h {
        raw.push(0);
        for x in 0..w {
            for ch in pixels[y * w + x] {
                raw.extend_from_slice(&ch.to_be_bytes());
            }
        }
    }
    let mut out = b"\x89PNG\r\n\x1a\n".to_vec();
    let mut ihdr = Vec::with_capacity(13);
    ihdr.extend_from_slice(&width.to_be_bytes());
    ihdr.extend_from_slice(&height.to_be_bytes());
    ihdr.extend_from_slice(&[16, 6, 0, 0, 0]); // 16-bit RGBA
    png_chunk(&mut out, b"IHDR", &ihdr);
    png_chunk(&mut out, b"IDAT", &zlib_stored(&raw));
    png_chunk(&mut out, b"IEND", &[]);
    out
}

fn decode_png_bytes(bytes: &[u8], label: &str) -> (usize, usize, u8, Vec<u16>, Vec<u16>, Vec<u16>, Option<Vec<u16>>) {
    // Verify no non-playback ancillary text/author/signature chunks were written.
    let mut pos = 8usize;
    while pos + 12 <= bytes.len() {
        let len = u32::from_be_bytes(bytes[pos..pos + 4].try_into().unwrap()) as usize;
        let kind = &bytes[pos + 4..pos + 8];
        assert!(
            !matches!(kind, b"tEXt" | b"iTXt" | b"zTXt" | b"tIME"),
            "unexpected metadata chunk {:?} in {label}",
            std::str::from_utf8(kind),
        );
        pos += 12 + len;
    }
    let img = disc_library::jpeg2000::image_io::decode_png(bytes).expect("decode PNG");
    let depth = img.max_bit_depth();
    let to_u16 = |samples: &[i64]| -> Vec<u16> {
        samples.iter().map(|&v| v.clamp(0, 65535) as u16).collect()
    };
    let r = to_u16(&img.components[0].samples);
    let g = to_u16(&img.components[1].samples);
    let b = to_u16(&img.components[2].samples);
    let a = if img.components.len() >= 4 {
        Some(to_u16(&img.components[3].samples))
    } else {
        None
    };
    (img.width, img.height, depth, r, g, b, a)
}

fn decode_png_rgba(path: &Path) -> (usize, usize, u8, Vec<u16>, Vec<u16>, Vec<u16>, Option<Vec<u16>>) {
    let bytes = fs::read(path).expect("read PNG");
    decode_png_bytes(&bytes, &path.display().to_string())
}

fn write_ppm(path: &Path, width: usize, height: usize, pixel_fn: impl Fn(usize, usize) -> [u8; 3]) {
    let mut out = format!("P6\n{width} {height}\n255\n").into_bytes();
    for y in 0..height {
        for x in 0..width {
            out.extend_from_slice(&pixel_fn(x, y));
        }
    }
    fs::write(path, out).unwrap();
}

fn read_ppm_rgb(path: &Path) -> (usize, usize, Vec<u8>) {
    let bytes = fs::read(path).unwrap();
    assert!(bytes.starts_with(b"P6\n"));
    let rest = &bytes[3..];
    let nl1 = rest.iter().position(|&b| b == b'\n').unwrap();
    let dims = std::str::from_utf8(&rest[..nl1]).unwrap();
    let mut it = dims.split_whitespace();
    let w: usize = it.next().unwrap().parse().unwrap();
    let h: usize = it.next().unwrap().parse().unwrap();
    let rest2 = &rest[nl1 + 1..];
    let nl2 = rest2.iter().position(|&b| b == b'\n').unwrap();
    assert_eq!(&rest2[..nl2], b"255");
    let body = rest2[nl2 + 1..].to_vec();
    assert_eq!(body.len(), w * h * 3);
    (w, h, body)
}

/// Build a real playable H.264 + AAC MP4 clip with distinct moving frames and a 440 Hz tone.
fn write_playable_h264_aac_mp4(path: &Path, width: usize, height: usize, frames_rgb: &[Vec<u8>], fps: u32) {
    let topology = ComputeTopology::discover(MemoryPolicy::Standard, false);
    let mut cfg = H264EncoderConfig::new(width, height, fps, 2_000);
    cfg.rate_control = RateControlMode::Cqp { qp: 4 };
    cfg.keyframe_interval = 1;
    cfg.b_frames = 0;
    let mut enc = RealH264Encoder::with_config(cfg);
    let aac = AacEncoder::new(48_000, 2, 128);
    let mut writer = Mp4Writer::create_exclusive(
        path,
        width as u32,
        height as u32,
        fps,
        &MediaTags::default(),
        &[],
    )
    .expect("Mp4Writer");
    writer.set_picture_rate(fps, 1).unwrap();
    writer.set_video_config(enc.avcc_record());
    let audio_track = writer.add_audio(AudioTrackSpec::aac(
        "",
        *b"und",
        aac.sample_rate,
        aac.channels,
        aac.audio_specific_config(),
    ));

    let frame_us = 1_000_000u64 / u64::from(fps);
    for (idx, rgb) in frames_rgb.iter().enumerate() {
        let (y_plane, u_plane, v_plane) = rgb_to_yuv420_planes(rgb, width, height);
        let mut batch = enc.encode_picture(
            &topology,
            &y_plane,
            &u_plane,
            &v_plane,
            (idx as u64) * frame_us,
            true,
        );
        batch.append(&mut enc.flush_pictures(&topology));
        assert!(!batch.is_empty(), "frame {idx} must encode");
        for (coded, _) in &batch {
            writer
                .write_video_sample_at(&coded.avcc_sample, coded.keyframe, 0)
                .unwrap();
        }
    }

    let total_samples = ((frames_rgb.len() as u64 * 48_000) / u64::from(fps)).max(2048) as usize;
    let padded = total_samples.div_ceil(1024) * 1024;
    let mut pcm = Vec::with_capacity(padded * 2);
    for i in 0..padded {
        let t = i as f64 / 48_000.0;
        let v = ((2.0 * std::f64::consts::PI * 440.0 * t).sin() * 12000.0) as i16;
        pcm.push(v);
        pcm.push(v);
    }
    for sample in aac.encode_pcm(&pcm, 0) {
        writer.set_audio_frame_samples(audio_track, sample.samples_per_channel as u32);
        writer.write_audio_sample(audio_track, &sample.data).unwrap();
    }
    writer.finish().unwrap();
}

/// Build a real playable RGBA PNG-in-MOV clip with alpha and an AAC audio track.
fn write_playable_rgba_mov_with_audio(
    path: &Path,
    width: u32,
    height: u32,
    frames_rgba: &[Vec<u8>],
    fps: u32,
) {
    let aac = AacEncoder::new(48_000, 2, 128);
    let mut writer = Mp4Writer::create_exclusive(
        path,
        width,
        height,
        fps,
        &MediaTags::default(),
        &[],
    )
    .expect("Mp4Writer MOV");
    writer.set_brand(Mp4Brand::QuickTime);
    writer.set_picture_rate(fps, 1).unwrap();
    writer.set_video_codec(*b"png ", [0; 4], Vec::new());
    writer.set_video_sample_depth(0x0020);
    let audio_track = writer.add_audio(AudioTrackSpec::aac(
        "",
        *b"und",
        aac.sample_rate,
        aac.channels,
        aac.audio_specific_config(),
    ));
    for rgba in frames_rgba {
        let png = encode_rgba8_png(width, height, rgba);
        writer.write_video_sample(&png, true).unwrap();
    }
    let total_samples = ((frames_rgba.len() as u64 * 48_000) / u64::from(fps)).max(2048) as usize;
    let padded = total_samples.div_ceil(1024) * 1024;
    let mut pcm = Vec::with_capacity(padded * 2);
    for i in 0..padded {
        let t = i as f64 / 48_000.0;
        let v = ((2.0 * std::f64::consts::PI * 520.0 * t).sin() * 10000.0) as i16;
        pcm.push(v);
        pcm.push(v);
    }
    for sample in aac.encode_pcm(&pcm, 0) {
        writer.set_audio_frame_samples(audio_track, sample.samples_per_channel as u32);
        writer.write_audio_sample(audio_track, &sample.data).unwrap();
    }
    writer.finish().unwrap();
}

/// Build a real playable 16-bit RGBA (`b64a`) QuickTime MOV clip with an AAC audio track.
fn write_playable_b64a_mov_with_audio(
    path: &Path,
    width: u32,
    height: u32,
    frames_rgba16: &[Vec<[u16; 4]>],
    fps: u32,
) {
    let aac = AacEncoder::new(48_000, 2, 128);
    let mut writer = Mp4Writer::create_exclusive(
        path,
        width,
        height,
        fps,
        &MediaTags::default(),
        &[],
    )
    .expect("Mp4Writer b64a MOV");
    writer.set_brand(Mp4Brand::QuickTime);
    writer.set_picture_rate(fps, 1).unwrap();
    writer.set_video_codec(*b"b64a", [0; 4], Vec::new());
    writer.set_video_sample_depth(0x0040);
    let audio_track = writer.add_audio(AudioTrackSpec::aac(
        "",
        *b"und",
        aac.sample_rate,
        aac.channels,
        aac.audio_specific_config(),
    ));
    for frame in frames_rgba16 {
        let mut packed = Vec::with_capacity(frame.len() * 8);
        for &[r, g, b, a] in frame {
            // b64a stores big-endian ARGB16.
            packed.extend_from_slice(&a.to_be_bytes());
            packed.extend_from_slice(&r.to_be_bytes());
            packed.extend_from_slice(&g.to_be_bytes());
            packed.extend_from_slice(&b.to_be_bytes());
        }
        writer.write_video_sample(&packed, true).unwrap();
    }
    let total_samples = ((frames_rgba16.len() as u64 * 48_000) / u64::from(fps)).max(2048) as usize;
    let padded = total_samples.div_ceil(1024) * 1024;
    let mut pcm = Vec::with_capacity(padded * 2);
    for i in 0..padded {
        let t = i as f64 / 48_000.0;
        let v = ((2.0 * std::f64::consts::PI * 660.0 * t).sin() * 9000.0) as i16;
        pcm.push(v);
        pcm.push(v);
    }
    for sample in aac.encode_pcm(&pcm, 0) {
        writer.set_audio_frame_samples(audio_track, sample.samples_per_channel as u32);
        writer.write_audio_sample(audio_track, &sample.data).unwrap();
    }
    writer.finish().unwrap();
}

fn rgb_to_yuv420_planes(rgb: &[u8], w: usize, h: usize) -> (Vec<u8>, Vec<u8>, Vec<u8>) {
    let mut y_plane = vec![0u8; w * h];
    let mut u_plane = vec![0u8; (w / 2) * (h / 2)];
    let mut v_plane = vec![0u8; (w / 2) * (h / 2)];
    for y in 0..h {
        for x in 0..w {
            let off = (y * w + x) * 3;
            let r = f64::from(rgb[off]);
            let g = f64::from(rgb[off + 1]);
            let b = f64::from(rgb[off + 2]);
            let luma = (16.0 + 0.257 * r + 0.504 * g + 0.098 * b)
                .round()
                .clamp(16.0, 235.0) as u8;
            y_plane[y * w + x] = luma;
        }
    }
    for cy in 0..(h / 2) {
        for cx in 0..(w / 2) {
            let mut sr = 0.0;
            let mut sg = 0.0;
            let mut sb = 0.0;
            for dy in 0..2 {
                for dx in 0..2 {
                    let off = ((cy * 2 + dy) * w + (cx * 2 + dx)) * 3;
                    sr += f64::from(rgb[off]);
                    sg += f64::from(rgb[off + 1]);
                    sb += f64::from(rgb[off + 2]);
                }
            }
            sr *= 0.25;
            sg *= 0.25;
            sb *= 0.25;
            u_plane[cy * (w / 2) + cx] = (128.0 - 0.148 * sr - 0.291 * sg + 0.439 * sb)
                .round()
                .clamp(16.0, 240.0) as u8;
            v_plane[cy * (w / 2) + cx] = (128.0 + 0.439 * sr - 0.368 * sg - 0.071 * sb)
                .round()
                .clamp(16.0, 240.0) as u8;
        }
    }
    (y_plane, u_plane, v_plane)
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[test]
fn photo_directional_radial_zoom_alpha_and_precision_via_cli_and_rpc() {
    let home = ScratchDir::new("photo-modes");
    let ppm_in = home.join("bar.ppm");
    write_ppm(&ppm_in, 32, 16, |x, _| if x == 16 { [255, 255, 255] } else { [0, 0, 0] });

    // 1. Directional horizontal blur over CLI with exact analytical verification.
    let dir_out = home.join("dir.ppm");
    let res = cli_ok(
        &home,
        &json!({
            "source": ppm_in,
            "output": dir_out,
            "mode": "directional",
            "strength": 8.0,
            "angle": 0.0,
            "sample_quality": "custom",
            "samples": 9,
            "shutter_angle": 360.0,
            "blend": 1.0,
            "workers": 4
        }),
    );
    assert_eq!(res["format"], "ppm");
    assert_eq!(res["width"], 32);
    assert_eq!(res["height"], 16);
    assert_eq!(res["motion_blur"]["mode"], "directional");
    assert_eq!(res["motion_blur"]["samples"], 9);
    assert_eq!(res["motion_blur"]["workers"], 4);

    let (w, h, rgb) = read_ppm_rgb(&dir_out);
    assert_eq!((w, h), (32, 16));
    // Bar at x=16 smeared over x=12..=20 with 255/9 = 28.
    for x in 12..=20 {
        assert_eq!(rgb[(8 * w + x) * 3], 28, "expected 28 at x={x}");
    }
    assert_eq!(rgb[(8 * w + 11) * 3], 0);
    assert_eq!(rgb[(8 * w + 21) * 3], 0);

    // 2. Radial & Zoom blur on a spoke/ring photo with transparent alpha preserved in PNG.
    let alpha_in = home.join("alpha-spoke.png");
    let mut rgba_in = vec![0u8; 33 * 33 * 4];
    for y in 0..33usize {
        for x in 0..33usize {
            let off = (y * 33 + x) * 4;
            if x == 16 && y == 16 {
                rgba_in[off..off + 4].copy_from_slice(&[20, 220, 40, 255]);
            } else if y == 16 && x > 16 {
                rgba_in[off..off + 4].copy_from_slice(&[255, 0, 0, 255]);
            } else {
                rgba_in[off..off + 4].copy_from_slice(&[0, 0, 0, 0]);
            }
        }
    }
    fs::write(&alpha_in, encode_rgba8_png(33, 33, &rgba_in)).unwrap();

    let server = ServeHarness::start(&home);
    let tool = server.tool("motion_blur");
    assert_eq!(tool["name"], "motion_blur");

    let radial_out = home.join("radial.png");
    let radial_res = server.call_ok(json!({
        "source": alpha_in,
        "output": radial_out,
        "mode": "radial",
        "strength": 45.0,
        "center_x": 0.5,
        "center_y": 0.5,
        "sample_quality": "high",
        "shutter_angle": 360.0,
        "blend": 1.0
    }));
    assert_eq!(radial_res["format"], "png");
    assert_eq!(radial_res["alpha"], true);
    assert_eq!(radial_res["motion_blur"]["samples"], 21);

    let (rw, rh, rdepth, rr, rg, rb, ra) = decode_png_rgba(&radial_out);
    assert_eq!((rw, rh, rdepth), (33, 33, 8));
    let ra = ra.expect("radial PNG must preserve alpha plane");
    // Center stays exact opaque green.
    let center = 16 * 33 + 16;
    assert_eq!(
        (rr[center], rg[center], rb[center], ra[center]),
        (20, 220, 40, 255)
    );
    // Tangentially smeared red spoke over transparent background has semi-transparent alpha
    // AND pure unpremultiplied red (no dark haloing!).
    let smear = 14 * 33 + 28;
    assert!(ra[smear] > 0 && ra[smear] < 255, "alpha must feather tangentially");
    assert_eq!(rr[smear], 255, "premultiplied alpha must prevent dark red fringe");
    assert_eq!(rg[smear], 0);
    assert_eq!(rb[smear], 0);

    // 3. Zoom blur over RPC with custom off-center and blend strength.
    let zoom_out = home.join("zoom.png");
    let zoom_res = server.call_ok(json!({
        "source": alpha_in,
        "output": zoom_out,
        "mode": "zoom",
        "strength": 50.0,
        "center_x": 0.5,
        "center_y": 0.5,
        "sample_quality": "ultra",
        "shutter_angle": 180.0,
        "blend": 0.5
    }));
    assert_eq!(zoom_res["motion_blur"]["mode"], "zoom");
    assert_eq!(zoom_res["motion_blur"]["samples"], 33);
    assert_eq!(zoom_res["motion_blur"]["blend"], 0.5);
    assert!(zoom_out.is_file());

    // 4. 16-bit RGBA PNG preserves 16-bit depth and alpha end to end.
    let png16_in = home.join("still16.png");
    let mut px16 = vec![[0u16, 0, 0, 0]; 16 * 8];
    for y in 0..8 {
        for x in 0..8 {
            px16[y * 16 + x] = [60000, 30000, 15000, 65535];
        }
    }
    fs::write(&png16_in, encode_rgba16_png(16, 8, &px16)).unwrap();
    let png16_out = home.join("still16-blurred.png");
    let res16 = cli_ok(
        &home,
        &json!({
            "source": png16_in,
            "output": png16_out,
            "mode": "directional",
            "strength": 4.0,
            "angle": 0.0,
            "shutter_angle": 360.0,
            "samples": 5
        }),
    );
    assert_eq!(res16["bit_depth"], 16);
    assert_eq!(res16["alpha"], true);
    let (_, _, d16, r16, _, _, a16) = decode_png_rgba(&png16_out);
    assert_eq!(d16, 16);
    let a16 = a16.expect("16-bit PNG preserves alpha");
    let edge = 4 * 16 + 8;
    assert!(a16[edge] > 0 && a16[edge] < 65535, "16-bit alpha feathers at edge");
    assert!((i32::from(r16[edge]) - 60000).abs() <= 2, "16-bit color precision preserved");
}

#[test]
fn video_mp4_preserves_audio_timing_resolution_and_animates_keyframes_and_temporal_blur() {
    let home = ScratchDir::new("video-mp4");
    let src_mp4 = home.join("moving.mp4");
    let width = 64usize;
    let height = 48usize;
    let fps = 24u32;

    // 5 frames: a bright white vertical bar moves rightward from x=12 to x=44 (step +8 px/frame).
    let mut frames_rgb = Vec::new();
    for f in 0..5usize {
        let bar_x = 12 + f * 8;
        let mut rgb = vec![0u8; width * height * 3];
        for y in 0..height {
            for x in 0..width {
                if x.abs_diff(bar_x) <= 1 {
                    let off = (y * width + x) * 3;
                    rgb[off..off + 3].copy_from_slice(&[240, 240, 240]);
                }
            }
        }
        frames_rgb.push(rgb);
    }
    write_playable_h264_aac_mp4(&src_mp4, width, height, &frames_rgb, fps);

    // 1. Keyframed spatial directional blur (strength ramps 0 -> 20, angle ramps 0 -> 90, center shifts).
    let kf_out = home.join("keyframed.mp4");
    let kf_res = cli_ok(
        &home,
        &json!({
            "source": src_mp4,
            "output": kf_out,
            "mode": "directional",
            "shutter_angle": 360.0,
            "sample_quality": "balanced",
            "temporal": false,
            "keyframes": [
                {"frame": 0, "strength": 0.0, "angle": 0.0, "center_x": 0.25, "center_y": 0.5},
                {"frame": 4, "strength": 20.0, "angle": 90.0, "center_x": 0.75, "center_y": 0.5}
            ],
            "workers": 2,
            "bitrate_kbps": 6000
        }),
    );
    assert_eq!(kf_res["format"], "video");
    assert_eq!(kf_res["container"], "mp4");
    assert_eq!(kf_res["width"], width);
    assert_eq!(kf_res["height"], height);
    assert_eq!(kf_res["frames"], 5);
    assert_eq!(kf_res["audio_preserved"], true);
    assert_eq!(kf_res["motion_blur"]["keyframes"], 2);
    assert_eq!(kf_res["motion_blur"]["temporal_applied"], false);
    assert_eq!(kf_res["motion_blur"]["workers"], 2);

    // Inspect output MP4 tracks directly: video resolution, frame count, timing (fps), audio track preserved,
    // and no creator/tool/author metadata atoms written.
    let tracks = mp4::read_tracks(&kf_out).expect("read output MP4 tracks");
    let vtrack = tracks.iter().find(|t| t.is_video()).expect("video track");
    let atrack = tracks.iter().find(|t| !t.is_video()).expect("audio track preserved");
    assert_eq!((vtrack.width as usize, vtrack.height as usize), (width, height));
    assert_eq!(vtrack.sizes.len(), 5);
    let measured_fps =
        (vtrack.sizes.len() as f64 * f64::from(vtrack.timescale)) / vtrack.duration_ticks.max(1) as f64;
    assert!((measured_fps - f64::from(fps)).abs() < 0.05, "fps preserved: {measured_fps}");
    assert!(!atrack.sizes.is_empty(), "audio samples preserved");
    let raw_mp4 = fs::read(&kf_out).unwrap();
    assert!(
        !raw_mp4.windows(4).any(|w| w == b"\xa9too" || w == b"\xa9ART" || w == b"udta"),
        "output MP4 should write only playback metadata, no creator/tool tags"
    );

    // 2. Temporal blur across neighboring frames on MOV (and MKV) preserving audio & alpha!
    let src_mov = home.join("moving-alpha.mov");
    let mut frames_rgba = Vec::new();
    for f in 0..3usize {
        let mut rgba = vec![0u8; 32 * 32 * 4];
        let color = match f {
            0 => [240u8, 0, 0, 255],
            1 => [0u8, 240, 0, 255],
            _ => [0u8, 0, 240, 255],
        };
        for y in 0..32usize {
            for x in 0..32usize {
                let off = (y * 32 + x) * 4;
                if x < 16 {
                    rgba[off..off + 4].copy_from_slice(&color);
                } else {
                    rgba[off..off + 4].copy_from_slice(&[0, 0, 0, 0]);
                }
            }
        }
        frames_rgba.push(rgba);
    }
    write_playable_rgba_mov_with_audio(&src_mov, 32, 32, &frames_rgba, 24);

    let server = ServeHarness::start(&home);
    let temp_mov = home.join("temporal.mov");
    let temp_res = server.call_ok(json!({
        "source": src_mov,
        "output": temp_mov,
        "mode": "directional",
        "strength": 0.0,
        "shutter_angle": 360.0,
        "temporal": true,
        "temporal_frames": 3,
        "temporal_decay": 0.5,
        "blend": 1.0,
        "workers": 4
    }));
    assert_eq!(temp_res["container"], "mov");
    assert_eq!(temp_res["alpha"], true);
    assert_eq!(temp_res["audio_preserved"], true);
    assert_eq!(temp_res["frames"], 3);
    assert_eq!(temp_res["motion_blur"]["temporal_applied"], true);
    assert_eq!(temp_res["motion_blur"]["temporal_window"], 3);
    assert_eq!(temp_res["motion_blur"]["workers"], 4);

    // Decode middle PNG sample from output MOV directly and verify exact temporal mix & alpha!
    let mov_tracks = mp4::read_tracks(&temp_mov).expect("read temporal MOV tracks");
    let mv = mov_tracks.iter().find(|t| t.is_video()).expect("MOV video track");
    let ma = mov_tracks.iter().find(|t| !t.is_video()).expect("MOV audio track preserved");
    assert_eq!((mv.width, mv.height, mv.sizes.len()), (32, 32, 3));
    assert!(!ma.sizes.is_empty());
    let mut mov_file = fs::File::open(&temp_mov).unwrap();
    let sample1 = mp4::read_sample(&mut mov_file, mv, 1).unwrap();
    let (_, _, _, r1, g1, b1, alpha1) = decode_png_bytes(&sample1, "MOV frame 1 PNG");
    let alpha1 = alpha1.expect("MOV preserves alpha");
    // Left half mixes frame 0 (240,0,0) w=0.5, frame 1 (0,240,0) w=1.0, frame 2 (0,0,240) w=0.5 -> (60,120,60,255).
    let left_idx = 16 * 32 + 4;
    assert_eq!(r1[left_idx], 60);
    assert_eq!(g1[left_idx], 120);
    assert_eq!(b1[left_idx], 60);
    assert_eq!(alpha1[left_idx], 255);
    // Right half stays transparent (0, 0, 0, 0).
    let right_idx = 16 * 32 + 24;
    assert_eq!(alpha1[right_idx], 0);

    // 3. MKV output with FFV1 RGBA alpha preservation + audio.
    let mkv_out = home.join("blurred.mkv");
    let mkv_res = cli_ok(
        &home,
        &json!({
            "source": src_mov,
            "output": mkv_out,
            "mode": "zoom",
            "strength": 35.0,
            "shutter_angle": 180.0,
            "temporal": true,
            "temporal_frames": 3
        }),
    );
    assert_eq!(mkv_res["container"], "mkv");
    assert_eq!(mkv_res["alpha"], true);
    assert_eq!(mkv_res["audio_preserved"], true);
    assert_eq!(mkv_res["frames"], 3);
    let mkv_bytes = fs::read(&mkv_out).unwrap();
    assert_eq!(&mkv_bytes[0..4], &[0x1A, 0x45, 0xDF, 0xA3]);
}

#[test]
fn identity_skips_workers_and_trajectory_overflow_stays_local_to_one_rpc() {
    let home = ScratchDir::new("trajectory");
    let source = home.join("bar.ppm");
    write_ppm(&source, 8, 4, |x, _| if x == 4 { [255; 3] } else { [0; 3] });
    let identity = home.join("copy.ppm");
    let copy = cli_ok(
        &home,
        &json!({
            "source": source, "output": identity, "strength": 0,
            "samples": usize::MAX, "workers": 4
        }),
    );
    assert_eq!(read_ppm_rgb(&identity), read_ppm_rgb(&source));
    assert_eq!(copy["motion_blur"]["requested_workers"], 4);
    assert_eq!(copy["motion_blur"]["workers"], 0);
    assert_eq!(copy["motion_blur"]["resident_bytes"], 0);

    let server = ServeHarness::start(&home);
    let blurred = home.join("blur.ppm");
    let result = server.call_ok(json!({
        "source": source, "output": blurred, "strength": 4, "shutter_angle": 360,
        "samples": 5, "workers": 2
    }));
    assert_eq!(result["motion_blur"]["workers"], 2);
    assert_eq!(result["motion_blur"]["resident_bytes"], 5 * 16);
    assert_eq!(&read_ppm_rgb(&blurred).2[9..12], &[51; 3]);

    let refused = home.join("refused.ppm");
    let err = server.call_err(json!({
        "source": source, "output": refused, "mode": "radial", "samples": usize::MAX
    }));
    assert!(err.contains("trajectory") && err.contains("overflow"), "{err}");
    assert!(!refused.exists());

    let cropped = home.join("crop.ppm");
    let other = server.call_tool("video_filters", json!({
        "source": source, "output": cropped,
        "effects": [{"effect": "crop_pad", "crop_x": 4, "crop_width": 2, "crop_height": 1}]
    }));
    assert_eq!(other["isError"], false, "{other}");
    assert_eq!(read_ppm_rgb(&cropped), (2, 1, vec![255, 255, 255, 0, 0, 0]));
}

#[test]
fn scoped_failure_isolation_settings_registry_and_widget_diagnostics() {
    let home = ScratchDir::new("scoped-failure");
    let ppm_in = home.join("valid.ppm");
    write_ppm(&ppm_in, 16, 16, |x, _| if x == 8 { [255, 255, 255] } else { [0, 0, 0] });

    // 1. Settings registry exposes motion_blur and validates persisted defaults.
    let describe = bin_cmd(&home).args(["--settings-describe"]).output().unwrap();
    assert!(describe.status.success());
    let desc_text = String::from_utf8_lossy(&describe.stdout);
    assert!(desc_text.contains("motion_blur"), "settings-describe must list motion_blur");

    let set_ok = bin_cmd(&home)
        .args([
            "--settings-set",
            r#"motion_blur={"mode":"radial","strength":20.0,"shutter_angle":240.0,"workers":3}"#,
        ])
        .output()
        .unwrap();
    assert!(
        set_ok.status.success(),
        "settings-set valid motion_blur failed: {}",
        String::from_utf8_lossy(&set_ok.stderr)
    );

    let set_bad = bin_cmd(&home)
        .args(["--settings-set", r#"motion_blur={"source":"bad.png"}"#])
        .output()
        .unwrap();
    assert!(!set_bad.status.success(), "settings-set must reject source in defaults");

    // 2. Widget declaration carries valid canonical content_digest and --widget-diagnostics passes.
    let raw_widget = include_str!("../design/widgets/widget.disc-library.operations.dzv3");
    let mut doc: Value = serde_json::from_str(raw_widget).expect("parse operations.dzv3");
    let declared = doc["content_digest"].as_str().unwrap().to_owned();
    doc.as_object_mut().unwrap().remove("content_digest");
    let computed = format!(
        "sha256:{:x}",
        Sha256::digest(serde_json::to_string(&doc).unwrap().as_bytes())
    );
    assert_eq!(declared, computed, "operations.dzv3 content_digest mismatch");
    assert!(doc["controls"]["motion_blur"].is_object());

    let diag = bin_cmd(&home).args(["--widget-diagnostics"]).output().unwrap();
    assert!(
        diag.status.success(),
        "--widget-diagnostics failed: stdout={} stderr={}",
        String::from_utf8_lossy(&diag.stdout),
        String::from_utf8_lossy(&diag.stderr)
    );

    // 3. CLI scoped failure on missing input and invalid fields.
    let missing_err = cli_err(
        &home,
        &json!({
            "source": home.join("does-not-exist.png"),
            "output": home.join("never.png")
        }),
    );
    assert!(!missing_err.trim().is_empty());
    assert!(!home.join("never.png").exists());

    let invalid_err = cli_err(
        &home,
        &json!({
            "source": ppm_in,
            "output": home.join("bad.png"),
            "mode": "hyperwarp"
        }),
    );
    assert!(invalid_err.contains("hyperwarp") || invalid_err.contains("mode"));

    // 4. Served RPC scoped failure leaves backend completely healthy for subsequent ordinary execution.
    let server = ServeHarness::start(&home);
    let rpc_err = server.call_err(json!({
        "source": home.join("missing-rpc.png"),
        "output": home.join("missing-rpc-out.png")
    }));
    assert!(!rpc_err.is_empty());
    assert!(!home.join("missing-rpc-out.png").exists());

    // Immediately follow with an ordinary success using explicit high worker count (no artificial 64 cap).
    let ok_out = home.join("after-failure.png");
    let ok_res = server.call_ok(json!({
        "source": ppm_in,
        "output": ok_out,
        "mode": "directional",
        "strength": 6.0,
        "workers": 72
    }));
    assert_eq!(ok_res["format"], "png");
    assert_eq!(ok_res["motion_blur"]["requested_workers"], 72);
    assert!(ok_out.is_file());
}

#[test]
fn high_depth_video_configures_precision_reader_max_cached_frames_via_cli_settings_and_rpc() {
    let home = ScratchDir::new("high-depth-cache");
    let src_mov = home.join("still-bar-16bit.mov");
    let width = 16usize;
    let height = 8usize;
    let mut frames = Vec::new();
    for f in 0..3usize {
        let bar_x = 6 + f * 2;
        let mut frame = vec![[0u16, 0, 0, 65535]; width * height];
        for y in 0..height {
            frame[y * width + bar_x] = [60000, 30000, 15000, 65535];
        }
        frames.push(frame);
    }
    write_playable_b64a_mov_with_audio(&src_mov, width as u32, height as u32, &frames, 24);

    // 1. Default Standard auto cache resolves to 2 frames on PrecisionVideoReader.
    let out_auto = home.join("auto.mov");
    let res_auto = cli_ok(
        &home,
        &json!({
            "source": src_mov,
            "output": out_auto,
            "mode": "directional",
            "strength": 4.0,
            "angle": 0.0,
            "shutter_angle": 360.0,
            "samples": 5
        }),
    );
    assert_eq!(res_auto["bit_depth"], 16);
    assert_eq!(res_auto["codec"], "b64a");
    assert_eq!(res_auto["audio_preserved"], true);
    assert_eq!(res_auto["motion_blur"]["requested_max_cached_frames"], 0);
    assert_eq!(res_auto["motion_blur"]["max_cached_frames"], 2);

    // 2. Explicit CLI max_cached_frames is passed directly to PrecisionVideoReader.
    let out_cli = home.join("cli-cache.mov");
    let res_cli = cli_ok(
        &home,
        &json!({
            "source": src_mov,
            "output": out_cli,
            "mode": "directional",
            "strength": 4.0,
            "angle": 0.0,
            "shutter_angle": 360.0,
            "samples": 5,
            "max_cached_frames": 12
        }),
    );
    assert_eq!(res_cli["motion_blur"]["requested_max_cached_frames"], 12);
    assert_eq!(res_cli["motion_blur"]["max_cached_frames"], 12);

    // Verify blurred 16-bit b64a pixels in frame 0 (bar at x=6 smeared over x=4..=8 -> 60000/5=12000).
    let tracks = mp4::read_tracks(&out_cli).expect("read b64a output tracks");
    let vtrack = tracks.iter().find(|t| t.is_video()).expect("video track");
    let atrack = tracks.iter().find(|t| !t.is_video()).expect("audio track preserved");
    assert_eq!((vtrack.width, vtrack.height, vtrack.sizes.len()), (16, 8, 3));
    assert!(!atrack.sizes.is_empty());
    let mut file = fs::File::open(&out_cli).unwrap();
    let sample0 = mp4::read_sample(&mut file, vtrack, 0).unwrap();
    assert_eq!(sample0.len(), width * height * 8);
    let px = |x: usize, y: usize| -> [u16; 4] {
        let off = (y * width + x) * 8;
        let a = u16::from_be_bytes([sample0[off], sample0[off + 1]]);
        let r = u16::from_be_bytes([sample0[off + 2], sample0[off + 3]]);
        let g = u16::from_be_bytes([sample0[off + 4], sample0[off + 5]]);
        let b = u16::from_be_bytes([sample0[off + 6], sample0[off + 7]]);
        [r, g, b, a]
    };
    assert_eq!(px(6, 4), [12000, 6000, 3000, 65535]);
    assert_eq!(px(4, 4), [12000, 6000, 3000, 65535]);
    assert_eq!(px(8, 4), [12000, 6000, 3000, 65535]);
    assert_eq!(px(3, 4), [0, 0, 0, 65535]);

    // 3. Dedicated setting motion_blur.max_cached_frames is inherited by CLI and overridden explicitly.
    let set_dotted = bin_cmd(&home)
        .args(["--settings-set", "motion_blur.max_cached_frames=9"])
        .output()
        .unwrap();
    assert!(
        set_dotted.status.success(),
        "settings-set motion_blur.max_cached_frames failed: {}",
        String::from_utf8_lossy(&set_dotted.stderr)
    );
    let out_inherited = home.join("inherited-setting.mov");
    let res_inherited = cli_ok(
        &home,
        &json!({
            "source": src_mov,
            "output": out_inherited,
            "mode": "directional",
            "strength": 4.0,
            "samples": 5
        }),
    );
    assert_eq!(res_inherited["motion_blur"]["requested_max_cached_frames"], 9);
    assert_eq!(res_inherited["motion_blur"]["max_cached_frames"], 9);

    // 4. Served RPC exposes max_cached_frames without an artificial cap, inherits settings,
    //    honors explicit overrides, and scopes invalid max_cached_frames failures cleanly.
    let server = ServeHarness::start(&home);
    let tool = server.tool("motion_blur");
    let cache_schema = &tool["inputSchema"]["properties"]["max_cached_frames"];
    assert_eq!(cache_schema["type"], "integer");
    assert_eq!(cache_schema["minimum"], 0);
    assert!(
        cache_schema.get("maximum").is_none(),
        "motion_blur.max_cached_frames must not carry an artificial maximum"
    );

    let bad_rpc = server.call_err(json!({
        "source": src_mov,
        "output": home.join("bad-cache.mov"),
        "max_cached_frames": -1
    }));
    assert!(!bad_rpc.is_empty());
    assert!(!home.join("bad-cache.mov").exists());

    let out_rpc = home.join("rpc-override.mov");
    let res_rpc = server.call_ok(json!({
        "source": src_mov,
        "output": out_rpc,
        "mode": "directional",
        "strength": 4.0,
        "samples": 5,
        "max_cached_frames": 16
    }));
    assert_eq!(res_rpc["motion_blur"]["requested_max_cached_frames"], 16);
    assert_eq!(res_rpc["motion_blur"]["max_cached_frames"], 16);
    assert!(out_rpc.is_file());
}
