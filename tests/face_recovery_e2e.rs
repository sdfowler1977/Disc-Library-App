//! End-to-end runtime verification of pure-Rust local face recovery on real
//! playable photos (PPM, 8-bit PNG, 16-bit PNG) and real playable H.264+AAC
//! MP4 video over both the CLI (`--face-recovery`) and served MCP RPC
//! (`/mcp` `tools/call` `face_recovery`).

use disc_library::media_pipeline::{
    aac::AacEncoder,
    color,
    compute::ComputeTopology,
    h264::RealH264Encoder,
    mp4::{self, AudioTrackSpec, Mp4Writer},
    types::{MediaTags, MemoryPolicy},
};
use serde_json::{json, Value};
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
            "disc-library-face-recovery-e2e-{tag}-{}-{seq}-{nanos}",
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
        .args(["--face-recovery", &request.to_string()])
        .output()
        .expect("run disc-library --face-recovery");
    assert!(
        out.status.success(),
        "CLI face_recovery failed for {request}: stderr={}",
        String::from_utf8_lossy(&out.stderr)
    );
    serde_json::from_slice(&out.stdout)
        .unwrap_or_else(|e| panic!("CLI stdout is not valid JSON for {request}: {e}"))
}

fn cli_err(data_dir: &Path, request: &Value) -> String {
    let out = bin_cmd(data_dir)
        .args(["--face-recovery", &request.to_string()])
        .output()
        .expect("run disc-library --face-recovery");
    assert!(
        !out.status.success(),
        "CLI face_recovery was expected to refuse {request}"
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
        let res = self.call_tool("face_recovery", arguments.clone());
        assert_eq!(
            res["isError"],
            json!(false),
            "RPC face_recovery failed for {arguments}: {res}"
        );
        let text = res["content"][0]["text"]
            .as_str()
            .expect("tool content text");
        serde_json::from_str(text).expect("tool JSON result")
    }

    fn call_err(&self, arguments: Value) -> String {
        let res = self.call_tool("face_recovery", arguments.clone());
        assert_eq!(
            res["isError"],
            json!(true),
            "RPC face_recovery was expected to fail for {arguments}: {res}"
        );
        res["content"][0]["text"]
            .as_str()
            .unwrap_or_default()
            .to_owned()
    }
}

impl Drop for ServeHarness {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

// ============================================================================
// Real Playable Media Fixtures (Photos + H.264/AAC MP4 Video)
// ============================================================================

fn studio_backdrop(w: usize, h: usize) -> Vec<u8> {
    let mut rgb = vec![0u8; w * h * 3];
    for y in 0..h {
        let t = y as f64 / h.max(1) as f64;
        for x in 0..w {
            let i = (y * w + x) * 3;
            rgb[i] = (42.0 + 18.0 * t) as u8;
            rgb[i + 1] = (68.0 + 24.0 * t) as u8;
            rgb[i + 2] = (112.0 + 28.0 * t) as u8;
        }
    }
    rgb
}

fn landscape_no_face(w: usize, h: usize) -> Vec<u8> {
    let mut rgb = vec![0u8; w * h * 3];
    for y in 0..h {
        for x in 0..w {
            let i = (y * w + x) * 3;
            if y < h / 2 {
                rgb[i] = 68;
                rgb[i + 1] = 138;
                rgb[i + 2] = 220;
            } else {
                rgb[i] = 54;
                rgb[i + 1] = 148;
                rgb[i + 2] = 64;
            }
        }
    }
    rgb
}

fn paint_face_rgb24(
    rgb: &mut [u8],
    w: usize,
    h: usize,
    cx: f64,
    cy: f64,
    rx: f64,
    ry: f64,
    skin: [f64; 3],
) {
    for y in 0..h {
        for x in 0..w {
            let nx = (x as f64 + 0.5 - cx) / rx;
            let ny = (y as f64 + 0.5 - cy) / ry;
            let r2 = nx * nx + ny * ny;
            let idx = (y * w + x) * 3;

            let hair = nx * nx + ((ny + 0.35) / 0.85).powi(2);
            if hair < 1.02 && ny < -0.15 {
                rgb[idx] = 36;
                rgb[idx + 1] = 28;
                rgb[idx + 2] = 24;
            }
            if r2 <= 1.0 {
                let z = (1.0 - r2).sqrt();
                let shade = 0.68 + 0.32 * z;
                let mut col = [skin[0] * shade, skin[1] * shade, skin[2] * shade];

                // Nose bridge highlight
                let bridge = (nx / 0.12).powi(2) + ((ny + 0.02) / 0.32).powi(2);
                if bridge < 1.0 {
                    let boost = (1.0 - bridge) * 0.11;
                    for c in &mut col {
                        *c = (*c + boost).min(1.0);
                    }
                }
                // Eyebrows
                for bx in [-0.40, 0.40] {
                    let d2 = ((nx - bx) / 0.23).powi(2) + ((ny + 0.36) / 0.065).powi(2);
                    if d2 < 1.0 {
                        let k = (1.0 - d2).powf(0.7);
                        col[0] = col[0] * (1.0 - 0.72 * k) + 0.12 * k;
                        col[1] = col[1] * (1.0 - 0.72 * k) + 0.09 * k;
                        col[2] = col[2] * (1.0 - 0.72 * k) + 0.07 * k;
                    }
                }
                // Eyes + sclera + iris + catchlight
                for ex in [-0.38, 0.38] {
                    let socket = ((nx - ex) / 0.21).powi(2) + ((ny + 0.18) / 0.12).powi(2);
                    if socket < 1.0 {
                        let s = 1.0 - (1.0 - socket) * 0.45;
                        for c in &mut col {
                            *c *= s;
                        }
                    }
                    let sclera = ((nx - ex) / 0.16).powi(2) + ((ny + 0.17) / 0.075).powi(2);
                    if sclera < 1.0 {
                        col = [0.88, 0.87, 0.86];
                        if ((nx - ex) / 0.085).powi(2) + ((ny + 0.17) / 0.068).powi(2) < 1.0 {
                            col = [0.16, 0.13, 0.11];
                            if ((nx - (ex - 0.025)) / 0.028).powi(2)
                                + ((ny + 0.19) / 0.024).powi(2)
                                < 1.0
                            {
                                col = [0.95, 0.96, 0.98];
                            }
                        }
                    }
                }
                // Mouth
                let lips = (nx / 0.34).powi(2) + ((ny - 0.46) / 0.105).powi(2);
                if lips < 1.0 {
                    let k = (1.0 - lips).powf(0.6);
                    col[0] = col[0] * (1.0 - 0.55 * k) + 0.52 * k;
                    col[1] = col[1] * (1.0 - 0.65 * k) + 0.20 * k;
                    col[2] = col[2] * (1.0 - 0.65 * k) + 0.21 * k;
                    let seam = (nx / 0.30).powi(2) + ((ny - 0.46) / 0.032).powi(2);
                    if seam < 1.0 {
                        let s = 1.0 - 0.65 * (1.0 - seam);
                        for c in &mut col {
                            *c *= s;
                        }
                    }
                }
                rgb[idx] = (col[0] * 255.0).round().clamp(0.0, 255.0) as u8;
                rgb[idx + 1] = (col[1] * 255.0).round().clamp(0.0, 255.0) as u8;
                rgb[idx + 2] = (col[2] * 255.0).round().clamp(0.0, 255.0) as u8;
            }
        }
    }
}

fn degrade_rgb24(rgb: &mut [u8], w: usize, h: usize, amp: i32, seed: u64) {
    // 8x8 macroblock artifacts
    for by in (0..h).step_by(8) {
        for bx in (0..w).step_by(8) {
            let y1 = (by + 8).min(h);
            let x1 = (bx + 8).min(w);
            let mut sum = [0u64; 3];
            let mut n = 0u64;
            for y in by..y1 {
                for x in bx..x1 {
                    let i = (y * w + x) * 3;
                    for ch in 0..3 {
                        sum[ch] += u64::from(rgb[i + ch]);
                    }
                    n += 1;
                }
            }
            let avg = [(sum[0] / n) as u8, (sum[1] / n) as u8, (sum[2] / n) as u8];
            for y in by..y1 {
                for x in bx..x1 {
                    let i = (y * w + x) * 3;
                    for ch in 0..3 {
                        rgb[i + ch] = ((u16::from(rgb[i + ch]) + u16::from(avg[ch]) * 2) / 3) as u8;
                    }
                }
            }
        }
    }
    // Deterministic sensor noise
    for y in 0..h {
        for x in 0..w {
            let i = (y * w + x) * 3;
            let mut hval = ((x as u64).wrapping_mul(73856093)
                ^ (y as u64).wrapping_mul(19349663)
                ^ seed.wrapping_mul(83492791))
                .wrapping_add(0x9e37_79b9_7f4a_7c15);
            for ch in 0..3 {
                hval ^= hval >> 12;
                hval ^= hval << 25;
                hval ^= hval >> 27;
                let v = (hval.wrapping_mul(0x2545_f491_4f6c_dd1d) >> 32) as i64;
                let delta = ((v % (2 * amp as i64 + 1)) - amp as i64) as i32;
                rgb[i + ch] = (i32::from(rgb[i + ch]) + delta).clamp(0, 255) as u8;
            }
        }
    }
}

fn write_ppm(path: &Path, w: usize, h: usize, rgb: &[u8]) {
    let mut out = format!("P6\n{w} {h}\n255\n").into_bytes();
    out.extend_from_slice(rgb);
    fs::write(path, out).unwrap();
}

fn read_ppm(path: &Path) -> (usize, usize, Vec<u8>) {
    let bytes = fs::read(path).unwrap();
    let mut nl = 0usize;
    let mut pos = 0usize;
    while nl < 3 && pos < bytes.len() {
        if bytes[pos] == b'\n' {
            nl += 1;
        }
        pos += 1;
    }
    let header = std::str::from_utf8(&bytes[..pos]).unwrap();
    let parts: Vec<&str> = header.split_whitespace().collect();
    assert_eq!(parts[0], "P6");
    let w: usize = parts[1].parse().unwrap();
    let h: usize = parts[2].parse().unwrap();
    (w, h, bytes[pos..].to_vec())
}

fn write_mp4_with_audio(path: &Path, w: usize, h: usize, fps: (u32, u32), frames: &[Vec<u8>]) {
    let rounded = ((u64::from(fps.0) + u64::from(fps.1) / 2) / u64::from(fps.1)).max(1) as u32;
    let mut encoder = RealH264Encoder::new(w, h, rounded, 6000);
    let topology = ComputeTopology::discover(MemoryPolicy::Standard, false);
    let mut writer =
        Mp4Writer::create(path, w as u32, h as u32, rounded, &MediaTags::default(), &[]).unwrap();
    writer.set_picture_rate(fps.0, fps.1).unwrap();
    writer.set_video_config(encoder.avcc_record());

    // Real 48 kHz stereo AAC audio track matching clip duration.
    let sample_rate = 48_000u32;
    let channels = 2u16;
    let enc = AacEncoder::new(sample_rate, channels, 128);
    let audio_idx = writer.add_audio(AudioTrackSpec::aac(
        "Audio",
        *b"und",
        enc.sample_rate,
        enc.channels,
        enc.audio_specific_config(),
    ));

    for (index, rgb) in frames.iter().enumerate() {
        let (y, u, v) = color::rgb24_to_yuv420p(rgb, w, h).unwrap();
        let pts = (index as u128 * 1_000_000 * u128::from(fps.1) / u128::from(fps.0)) as u64;
        let (sample, _) = encoder.encode_yuv420p(&topology, &y, &u, &v, pts, index == 0);
        writer
            .write_video_sample(&sample.avcc_sample, sample.keyframe)
            .unwrap();
    }

    let total_samples = ((sample_rate as usize * frames.len() * fps.1 as usize) / fps.0 as usize)
        .max(2048);
    let padded = total_samples.div_ceil(1024) * 1024;
    let mut pcm = Vec::with_capacity(padded * 2);
    for i in 0..padded {
        let s = ((2.0 * std::f64::consts::PI * 440.0 * i as f64 / sample_rate as f64).sin()
            * 12000.0) as i16;
        pcm.push(s);
        pcm.push(s);
    }
    for pkt in enc.encode_pcm(&pcm, 0) {
        writer.set_audio_frame_samples(audio_idx, pkt.samples_per_channel as u32);
        writer.write_audio_sample(audio_idx, &pkt.data).unwrap();
    }
    writer.finish().unwrap();
}

fn mse_rgb24(a: &[u8], b: &[u8], w: usize, x0: usize, y0: usize, bw: usize, bh: usize) -> f64 {
    let mut sum: f64 = 0.0;
    let mut n: f64 = 0.0;
    for y in y0..(y0 + bh) {
        for x in x0..(x0 + bw) {
            let i = (y * w + x) * 3;
            for ch in 0..3 {
                let d = f64::from(a[i + ch]) - f64::from(b[i + ch]);
                sum += d * d;
                n += 1.0;
            }
        }
    }
    sum / n.max(1.0)
}

// ============================================================================
// E2E Tests
// ============================================================================

#[test]
fn cli_photo_inspect_recover_region_selection_and_no_face_preservation() {
    let dir = ScratchDir::new("photo-cli");
    let data = dir.join("data");
    fs::create_dir_all(&data).unwrap();

    // 1. Two-face noisy/blocky portrait photo
    let (w, h) = (320usize, 192usize);
    let mut clean = studio_backdrop(w, h);
    paint_face_rgb24(&mut clean, w, h, 84.0, 96.0, 36.0, 44.0, [0.84, 0.64, 0.52]);
    paint_face_rgb24(&mut clean, w, h, 236.0, 96.0, 36.0, 44.0, [0.76, 0.56, 0.44]);
    let mut degraded = clean.clone();
    degrade_rgb24(&mut degraded, w, h, 20, 1);

    let source = dir.join("two_faces.ppm");
    write_ppm(&source, w, h, &degraded);

    // Inspect without output: detects 2 faces, stores zero identity, writes no output file.
    let inspect = cli_ok(
        &data,
        &json!({
            "action": "inspect",
            "source": source,
        }),
    );
    let fr = &inspect["face_recovery"];
    assert_eq!(fr["action"], "inspect");
    assert_eq!(fr["faces_detected"], 2);
    assert_eq!(fr["identity_stored"], false);
    assert_eq!(fr["pixels_modified"], 0);
    assert!(inspect.get("output").is_none());

    // Recover only region 1: face 1 improves against ground truth, face 2 & background stay bit-exact!
    let out_one = dir.join("face1_only.ppm");
    let rec_one = cli_ok(
        &data,
        &json!({
            "action": "recover",
            "source": source,
            "output": out_one,
            "strength": 0.85,
            "denoise": 0.75,
            "deblock": 0.70,
            "deblur": 0.45,
            "skin_preserve": 0.75,
            "selected_regions": "1",
        }),
    );
    assert!(out_one.is_file());
    assert_eq!(rec_one["width"], w);
    assert_eq!(rec_one["height"], h);
    assert_eq!(rec_one["face_recovery"]["faces_recovered_total"], 1);
    let b1 = &rec_one["face_recovery"]["regions"][0]["bounds"];
    let b2 = &rec_one["face_recovery"]["regions"][1]["bounds"];
    let (rw, rh, out_rgb) = read_ppm(&out_one);
    assert_eq!((rw, rh), (w, h));
    let mse_before_1 = mse_rgb24(
        &clean,
        &degraded,
        w,
        b1["x"].as_u64().unwrap() as usize,
        b1["y"].as_u64().unwrap() as usize,
        b1["width"].as_u64().unwrap() as usize,
        b1["height"].as_u64().unwrap() as usize,
    );
    let mse_after_1 = mse_rgb24(
        &clean,
        &out_rgb,
        w,
        b1["x"].as_u64().unwrap() as usize,
        b1["y"].as_u64().unwrap() as usize,
        b1["width"].as_u64().unwrap() as usize,
        b1["height"].as_u64().unwrap() as usize,
    );
    assert!(
        mse_after_1 < mse_before_1 * 0.92,
        "selected face 1 MSE must improve: before={mse_before_1:.2} after={mse_after_1:.2}"
    );
    assert!(
        rec_one["face_recovery"]["metrics"]["noise_after"].as_f64().unwrap()
            < rec_one["face_recovery"]["metrics"]["noise_before"].as_f64().unwrap() * 0.75,
        "selected face 1 measured noise must drop substantially: {}",
        rec_one["face_recovery"]["metrics"]
    );
    let mse_diff_2 = mse_rgb24(
        &degraded,
        &out_rgb,
        w,
        b2["x"].as_u64().unwrap() as usize,
        b2["y"].as_u64().unwrap() as usize,
        b2["width"].as_u64().unwrap() as usize,
        b2["height"].as_u64().unwrap() as usize,
    );
    assert_eq!(mse_diff_2, 0.0, "unselected face 2 must be bit-exact unchanged");

    // 2. Photo with NO detected faces: clean success, bit-exact unchanged output.
    let no_face_src = dir.join("landscape.ppm");
    let no_face_out = dir.join("landscape_out.ppm");
    let land = landscape_no_face(192, 160);
    write_ppm(&no_face_src, 192, 160, &land);
    let no_face_res = cli_ok(
        &data,
        &json!({
            "action": "recover",
            "source": no_face_src,
            "output": no_face_out,
            "strength": 0.9,
        }),
    );
    assert_eq!(no_face_res["face_recovery"]["faces_detected"], 0);
    assert_eq!(no_face_res["face_recovery"]["pixels_modified"], 0);
    let (_, _, land_out) = read_ppm(&no_face_out);
    assert_eq!(land_out, land, "image with no faces must be bit-exact unchanged");

    // 3. Inspect WITH output PNG writes a valid PNG file with region overlay boxes.
    let overlay_png = dir.join("inspect_boxes.png");
    let insp_png = cli_ok(
        &data,
        &json!({
            "action": "inspect",
            "source": source,
            "output": overlay_png,
        }),
    );
    assert!(overlay_png.is_file());
    assert_eq!(insp_png["format"], "png");
    let png_bytes = fs::read(&overlay_png).unwrap();
    assert_eq!(&png_bytes[..8], b"\x89PNG\r\n\x1a\n");

    // 4. Explicit manual box selection (`box:x,y,w,h`) recovers the specified region on PNG output.
    let manual_png = dir.join("manual_box.png");
    let manual_res = cli_ok(
        &data,
        &json!({
            "action": "recover",
            "source": source,
            "output": manual_png,
            "strength": 0.8,
            "selected_regions": "box:50,56,68,82",
        }),
    );
    assert!(manual_png.is_file());
    assert_eq!(manual_res["format"], "png");
    assert_eq!(manual_res["face_recovery"]["faces_recovered_total"], 1);
    assert!(manual_res["face_recovery"]["pixels_modified"].as_u64().unwrap() > 0);
}

#[test]
fn cli_and_rpc_real_video_tracking_audio_timing_and_scoped_failure_isolation() {
    let dir = ScratchDir::new("video-rpc");
    let data = dir.join("data");
    fs::create_dir_all(&data).unwrap();

    // Build real playable 6-frame 192x160 24fps H.264+AAC MP4 video with a moving degraded face.
    let (w, h) = (192usize, 160usize);
    let mut face_frames = Vec::new();
    for f in 0..6 {
        let mut rgb = studio_backdrop(w, h);
        let cx = 86.0 + f as f64 * 4.0;
        paint_face_rgb24(&mut rgb, w, h, cx, 80.0, 34.0, 41.0, [0.82, 0.62, 0.50]);
        degrade_rgb24(&mut rgb, w, h, 14, f as u64 + 10);
        face_frames.push(rgb);
    }
    let face_mp4 = dir.join("portrait_clip.mp4");
    write_mp4_with_audio(&face_mp4, w, h, (24, 1), &face_frames);

    // Build real playable 4-frame MP4 video with NO detected faces + AAC audio.
    let no_face_frames = vec![landscape_no_face(w, h); 4];
    let no_face_mp4 = dir.join("landscape_clip.mp4");
    write_mp4_with_audio(&no_face_mp4, w, h, (24, 1), &no_face_frames);

    // Start live served MCP server (normal E2E cleanup via Drop).
    let server = ServeHarness::start(&data);

    // 1. Scoped failure over served RPC (missing source + invalid strength + unknown field).
    let missing_out = dir.join("should_not_exist.mp4");
    let err_missing = server.call_err(json!({
        "action": "recover",
        "source": dir.join("missing.mp4"),
        "output": missing_out,
    }));
    assert!(!err_missing.is_empty());
    assert!(!missing_out.exists(), "failed request must not write output");

    let err_strength = server.call_err(json!({
        "action": "recover",
        "source": face_mp4,
        "output": dir.join("bad_strength.mp4"),
        "strength": 1.8,
    }));
    assert!(!err_strength.is_empty());

    let err_unknown = server.call_err(json!({
        "action": "inspect",
        "source": face_mp4,
        "not_a_field": 42,
    }));
    assert!(!err_unknown.is_empty());

    // 2. Ordinary succeeding RPC call on the SAME server immediately after scoped failures
    // (proves zero backend poisoning / zero closure gate).
    let face_out_mp4 = dir.join("portrait_recovered.mp4");
    let rpc_res = server.call_ok(json!({
        "action": "recover",
        "source": face_mp4,
        "output": face_out_mp4,
        "strength": 0.75,
        "denoise": 0.65,
        "deblock": 0.55,
        "deblur": 0.45,
        "temporal_smoothing": 0.75,
        "workers": 2,
        "bitrate_kbps": 6000,
    }));
    assert!(face_out_mp4.is_file());
    assert_eq!(rpc_res["width"], w);
    assert_eq!(rpc_res["height"], h);
    assert_eq!(rpc_res["frames"], 6);
    assert_eq!(rpc_res["fps"], json!([24, 1]));
    assert_eq!(rpc_res["audio_preserved"], true);
    let fr = &rpc_res["face_recovery"];
    assert_eq!(fr["frames_processed"], 6);
    assert!(
        fr["frames_with_faces"].as_u64().unwrap() >= 5,
        "expected consistent face tracking across video frames: {fr}"
    );
    assert_eq!(fr["identity_stored"], false);
    assert_eq!(fr["workers"], 2);

    // Inspect the real playable output MP4 container directly!
    let tracks = mp4::read_tracks(&face_out_mp4).expect("output MP4 must parse cleanly");
    let vtrack = tracks
        .iter()
        .find(|t| t.handler == *b"vide")
        .expect("output MP4 must contain video track");
    let atrack = tracks
        .iter()
        .find(|t| t.handler == *b"soun")
        .expect("output MP4 must preserve audio track");
    assert_eq!((vtrack.width as usize, vtrack.height as usize), (w, h));
    assert_eq!(vtrack.sizes.len(), 6, "output MP4 must preserve all 6 frames");
    assert!(!atrack.sizes.is_empty(), "output MP4 audio track must have samples");

    // Verify no creator/user metadata tags leaked into MP4 bytes.
    let mp4_bytes = fs::read(&face_out_mp4).unwrap();
    for forbidden in [b"udta".as_slice(), b"c2pa".as_slice(), b"C2PA".as_slice()] {
        assert!(
            !mp4_bytes.windows(forbidden.len()).any(|w| w == forbidden),
            "output MP4 must not contain non-playback metadata atom {:?}",
            String::from_utf8_lossy(forbidden)
        );
    }

    // 3. Video with NO detected faces over served RPC: succeeds, preserves audio/timing/resolution.
    let no_face_out_mp4 = dir.join("landscape_out.mp4");
    let nf_res = server.call_ok(json!({
        "action": "recover",
        "source": no_face_mp4,
        "output": no_face_out_mp4,
        "strength": 0.8,
    }));
    assert!(no_face_out_mp4.is_file());
    assert_eq!(nf_res["width"], w);
    assert_eq!(nf_res["height"], h);
    assert_eq!(nf_res["frames"], 4);
    assert_eq!(nf_res["audio_preserved"], true);
    assert_eq!(nf_res["face_recovery"]["faces_detected_total"], 0);
    let nf_tracks = mp4::read_tracks(&no_face_out_mp4).expect("no-face output MP4 must parse");
    assert!(nf_tracks.iter().any(|t| t.handler == *b"vide" && t.sizes.len() == 4));
    assert!(nf_tracks.iter().any(|t| t.handler == *b"soun" && !t.sizes.is_empty()));

    // 4. Deterministic multicore worker verification via CLI (workers=1 vs workers=4).
    let src_ppm = dir.join("workers_src.ppm");
    write_ppm(&src_ppm, w, h, &face_frames[0]);
    let out_w1 = dir.join("workers_1.ppm");
    let out_w4 = dir.join("workers_4.ppm");
    let r1 = cli_ok(
        &data,
        &json!({"source": src_ppm, "output": out_w1, "workers": 1, "strength": 0.7}),
    );
    let r4 = cli_ok(
        &data,
        &json!({"source": src_ppm, "output": out_w4, "workers": 4, "strength": 0.7}),
    );
    assert_eq!(r1["face_recovery"]["workers"], 1);
    assert_eq!(r4["face_recovery"]["workers"], 4);
    assert_eq!(
        fs::read(&out_w1).unwrap(),
        fs::read(&out_w4).unwrap(),
        "workers=1 and workers=4 must produce byte-identical output"
    );

    // 5. CLI scoped failure check for missing output on action=recover.
    let err_cli = cli_err(&data, &json!({"action": "recover", "source": src_ppm}));
    assert!(!err_cli.is_empty());

    // 6. Uncapped runtime `analysis_max_dim` setting (0 = full native resolution,
    //    >640 honored without cap, 1..15 refused) and truthful SIMD/CPU execution receipts.
    let (hw, hh) = (800usize, 700usize);
    let mut hi_rgb = studio_backdrop(hw, hh);
    paint_face_rgb24(
        &mut hi_rgb,
        hw,
        hh,
        400.0,
        320.0,
        96.0,
        116.0,
        [0.84, 0.64, 0.52],
    );
    // Subtle natural camera grain on the high-resolution portrait (no heavy 8x8 block walls).
    for y in 0..hh {
        for x in 0..hw {
            let i = (y * hw + x) * 3;
            let mut hval = ((x as u64).wrapping_mul(73856093) ^ (y as u64).wrapping_mul(19349663))
                .wrapping_add(0x9e37_79b9_7f4a_7c15);
            for ch in 0..3 {
                hval ^= hval >> 12;
                hval ^= hval << 25;
                hval ^= hval >> 27;
                let v = (hval.wrapping_mul(0x2545_f491_4f6c_dd1d) >> 32) as i64;
                let delta = ((v % 7) - 3) as i32;
                hi_rgb[i + ch] = (i32::from(hi_rgb[i + ch]) + delta).clamp(0, 255) as u8;
            }
        }
    }
    let hi_src = dir.join("hi_portrait.ppm");
    write_ppm(&hi_src, hw, hh, &hi_rgb);

    // Default 640 analysis grid vs uncapped 0 (full 800x700) vs explicit 720.
    let hi_def = server.call_ok(json!({
        "action": "inspect",
        "source": hi_src,
    }));
    assert_eq!(hi_def["face_recovery"]["analysis_max_dim"], 640);
    assert_eq!(hi_def["face_recovery"]["analysis_width"], 640);
    assert_eq!(hi_def["face_recovery"]["analysis_height"], 560);
    assert_eq!(hi_def["face_recovery"]["faces_detected"], 1);

    let hi_full_out = dir.join("hi_full_out.png");
    let hi_full = server.call_ok(json!({
        "action": "recover",
        "source": hi_src,
        "output": hi_full_out,
        "analysis_max_dim": 0,
        "accelerator": "simd",
    }));
    assert!(hi_full_out.is_file());
    assert_eq!(hi_full["face_recovery"]["analysis_max_dim"], 0);
    assert_eq!(hi_full["face_recovery"]["analysis_width"], hw);
    assert_eq!(hi_full["face_recovery"]["analysis_height"], hh);
    assert_eq!(hi_full["face_recovery"]["faces_detected"], 1);
    let sharp_before = hi_full["face_recovery"]["metrics"]["sharpness_before"]
        .as_f64()
        .unwrap();
    let sharp_after = hi_full["face_recovery"]["metrics"]["sharpness_after"]
        .as_f64()
        .unwrap();
    assert!(
        sharp_after >= sharp_before,
        "sharpness must not drop on real-resolution portrait: before={sharp_before:.5} after={sharp_after:.5}"
    );
    let expected_simd = disc_os_ffi::simd_kernels::face_recovery_vector_backend(true);
    assert_eq!(hi_full["face_recovery"]["execution"]["selected"], expected_simd);
    assert_eq!(
        hi_full["face_recovery"]["execution"]["device_class"],
        if expected_simd == "cpu_scalar" {
            "cpu"
        } else {
            "cpu_vector"
        }
    );

    // Explicit `accelerator: "cpu"` executes scalar kernel and reports `cpu_scalar` truthfully.
    let hi_cpu = cli_ok(
        &data,
        &json!({
            "action": "inspect",
            "source": hi_full_out,
            "analysis_max_dim": 2048,
            "accelerator": "cpu",
        }),
    );
    assert_eq!(hi_cpu["face_recovery"]["analysis_max_dim"], 2048);
    assert_eq!(hi_cpu["face_recovery"]["analysis_width"], hw);
    assert_eq!(hi_cpu["face_recovery"]["analysis_height"], hh);
    assert_eq!(hi_cpu["face_recovery"]["faces_detected"], 1);
    assert_eq!(hi_cpu["face_recovery"]["execution"]["selected"], "cpu_scalar");
    assert_eq!(hi_cpu["face_recovery"]["execution"]["device_class"], "cpu");

    // Refuses invalid non-zero analysis_max_dim < 16 cleanly over RPC.
    let err_dim = server.call_err(json!({
        "action": "inspect",
        "source": hi_src,
        "analysis_max_dim": 8,
    }));
    assert!(!err_dim.is_empty());
}

fn fixture_path(name: &str) -> PathBuf {
    Path::new("tests/fixtures/face_recovery").join(name)
}

fn blur3_rgb24(rgb: &mut [u8], w: usize, h: usize) {
    let src = rgb.to_vec();
    for y in 1..h.saturating_sub(1) {
        for x in 1..w.saturating_sub(1) {
            let dst = (y * w + x) * 3;
            for ch in 0..3 {
                let mut sum = 0u32;
                for dy in -1isize..=1 {
                    for dx in -1isize..=1 {
                        let wt = if dx == 0 && dy == 0 {
                            4
                        } else if dx == 0 || dy == 0 {
                            2
                        } else {
                            1
                        };
                        let i = ((y as isize + dy) as usize * w + (x as isize + dx) as usize) * 3;
                        sum += u32::from(src[i + ch]) * wt;
                    }
                }
                rgb[dst + ch] = ((sum + 8) / 16) as u8;
            }
        }
    }
}

#[test]
fn cli_and_rpc_authentic_real_photographs_detection_restoration_and_isolation() {
    let dir = ScratchDir::new("real-photos");
    let data = dir.join("data");
    fs::create_dir_all(&data).unwrap();

    // 1. Single studio portrait with gold visor + flag distractors (CLI inspect).
    let studio_a = fixture_path("portrait_studio_a.jpg");
    let insp_a = cli_ok(
        &data,
        &json!({
            "action": "inspect",
            "source": studio_a,
        }),
    );
    let fr_a = &insp_a["face_recovery"];
    assert_eq!(fr_a["faces_detected"], 1, "studio_a must detect 1 face: {fr_a}");
    assert_eq!(fr_a["identity_stored"], false);
    assert_eq!(
        fr_a["face_prior"]["model"],
        "degradation_conditioned_codebook_prior"
    );
    assert_eq!(fr_a["face_prior"]["detector"], "two_stage_landmark_cnn");
    let lm_a = fr_a["regions"][0]["landmarks_5pt"]
        .as_array()
        .expect("real portrait must emit 5-point landmarks");
    assert_eq!(lm_a.len(), 5);
    assert!(lm_a[0][0].as_f64().unwrap() < lm_a[1][0].as_f64().unwrap());

    // 2. Diverse 4-person crew portrait: detect all 4 faces, selectively recover ONLY faces 1 and 3.
    let group_four = fixture_path("group_portrait_four.jpg");
    let group_clean_ppm = dir.join("group_clean.ppm");
    let group_zero = cli_ok(
        &data,
        &json!({
            "action": "recover",
            "source": group_four,
            "output": group_clean_ppm,
            "strength": 0.0,
        }),
    );
    assert_eq!(
        group_zero["face_recovery"]["faces_detected"], 4,
        "group_portrait_four.jpg must detect all 4 diverse faces: {}",
        group_zero["face_recovery"]
    );
    let (gw, gh, group_orig_rgb) = read_ppm(&group_clean_ppm);

    let mut group_deg_rgb = group_orig_rgb.clone();
    degrade_rgb24(&mut group_deg_rgb, gw, gh, 14, 7);
    let group_deg_ppm = dir.join("group_deg.ppm");
    write_ppm(&group_deg_ppm, gw, gh, &group_deg_rgb);

    let group_sel_out = dir.join("group_sel_1_3.ppm");
    let group_sel = cli_ok(
        &data,
        &json!({
            "action": "recover",
            "source": group_deg_ppm,
            "output": group_sel_out,
            "strength": 0.85,
            "denoise": 0.70,
            "deblock": 0.65,
            "deblur": 0.55,
            "selected_regions": "1,3",
        }),
    );
    assert_eq!(group_sel["face_recovery"]["faces_detected"], 4);
    assert_eq!(group_sel["face_recovery"]["faces_recovered_total"], 2);
    let (_, _, group_out_rgb) = read_ppm(&group_sel_out);
    let regions = group_sel["face_recovery"]["regions"].as_array().unwrap();
    for (idx, r) in regions.iter().enumerate() {
        let b = &r["bounds"];
        let bx = b["x"].as_u64().unwrap() as usize;
        let by = b["y"].as_u64().unwrap() as usize;
        let bw = b["width"].as_u64().unwrap() as usize;
        let bh = b["height"].as_u64().unwrap() as usize;
        let diff = mse_rgb24(&group_deg_rgb, &group_out_rgb, gw, bx, by, bw, bh);
        if idx == 0 || idx == 2 {
            assert!(diff > 0.5, "selected real face {} must be recovered", idx + 1);
            let before_mse = mse_rgb24(&group_orig_rgb, &group_deg_rgb, gw, bx, by, bw, bh);
            let after_mse = mse_rgb24(&group_orig_rgb, &group_out_rgb, gw, bx, by, bw, bh);
            assert!(
                after_mse < before_mse * 0.90,
                "selected real face {} MSE must improve: {before_mse:.2} -> {after_mse:.2}",
                idx + 1
            );
        } else {
            assert_eq!(
                diff, 0.0,
                "unselected real face {} must remain bit-exact unchanged",
                idx + 1
            );
        }
    }

    // 3. Authentic non-face Earth terrain landscape: 0 detections, bit-exact unchanged output.
    let terrain = fixture_path("landscape_terrain.jpg");
    let terrain_base = dir.join("terrain_base.ppm");
    let _ = cli_ok(
        &data,
        &json!({
            "action": "recover",
            "source": terrain,
            "output": terrain_base,
            "strength": 0.0,
        }),
    );
    let terrain_out = dir.join("terrain_out.ppm");
    let terrain_res = cli_ok(
        &data,
        &json!({
            "action": "recover",
            "source": terrain_base,
            "output": terrain_out,
            "strength": 0.90,
        }),
    );
    assert_eq!(terrain_res["face_recovery"]["faces_detected"], 0);
    assert_eq!(terrain_res["face_recovery"]["pixels_modified"], 0);
    assert_eq!(
        fs::read(&terrain_base).unwrap(),
        fs::read(&terrain_out).unwrap(),
        "authentic non-face landscape must be bit-exact unchanged"
    );

    // 4. Live served MCP RPC on degraded authentic studio portrait + 1936 vintage B&W old photo
    //    + same-server scoped-failure isolation with an unrelated picture workflow (halftone_print).
    let server = ServeHarness::start(&data);

    // Scoped failure on missing source must not write output or poison server/unrelated workflows.
    let missing_out = dir.join("never_written.png");
    let err = server.call_err(json!({
        "action": "recover",
        "source": dir.join("no_such_portrait.jpg"),
        "output": missing_out,
    }));
    assert!(!err.is_empty());
    assert!(!missing_out.exists());

    // Unrelated workflow (halftone_print) succeeds immediately on the SAME server.
    let halftone_out = dir.join("halftone_isolation.ppm");
    let ht_res = server.call_tool(
        "halftone_print",
        json!({
            "source": terrain_base,
            "output": halftone_out,
        }),
    );
    assert_eq!(
        ht_res["isError"],
        json!(false),
        "unrelated halftone_print must remain available after scoped face_recovery failure: {ht_res}"
    );
    assert!(halftone_out.is_file() && fs::metadata(&halftone_out).unwrap().len() > 0);

    // Degraded authentic studio_b portrait over served RPC: objective MSE + noise + VRE identity.
    let studio_b_clean = dir.join("studio_b_clean.ppm");
    let _ = cli_ok(
        &data,
        &json!({
            "action": "recover",
            "source": fixture_path("portrait_studio_b.jpg"),
            "output": studio_b_clean,
            "strength": 0.0,
        }),
    );
    let (bw_img, bh_img, b_clean_rgb) = read_ppm(&studio_b_clean);
    let mut b_deg_rgb = b_clean_rgb.clone();
    blur3_rgb24(&mut b_deg_rgb, bw_img, bh_img);
    degrade_rgb24(&mut b_deg_rgb, bw_img, bh_img, 16, 42);
    let studio_b_deg = dir.join("studio_b_deg.ppm");
    write_ppm(&studio_b_deg, bw_img, bh_img, &b_deg_rgb);

    let studio_b_rec = dir.join("studio_b_rec.ppm");
    let rpc_b = server.call_ok(json!({
        "action": "recover",
        "source": studio_b_deg,
        "output": studio_b_rec,
        "strength": 0.85,
        "denoise": 0.70,
        "deblock": 0.65,
        "deblur": 0.55,
        "skin_preserve": 0.75,
    }));
    let fr_b = &rpc_b["face_recovery"];
    assert_eq!(fr_b["faces_detected"], 1);
    assert!(
        fr_b["face_prior"]["mean_identity_consistency"].as_f64().unwrap() >= 0.80,
        "real portrait VRE identity consistency must remain high: {fr_b}"
    );
    assert!(
        fr_b["metrics"]["noise_after"].as_f64().unwrap()
            < fr_b["metrics"]["noise_before"].as_f64().unwrap() * 0.70,
        "real portrait noise must decrease substantially: {}",
        fr_b["metrics"]
    );
    let (_, _, b_rec_rgb) = read_ppm(&studio_b_rec);
    let rb = &fr_b["regions"][0]["bounds"];
    let rbx = rb["x"].as_u64().unwrap() as usize;
    let rby = rb["y"].as_u64().unwrap() as usize;
    let rbw = rb["width"].as_u64().unwrap() as usize;
    let rbh = rb["height"].as_u64().unwrap() as usize;
    let b_mse_before = mse_rgb24(&b_clean_rgb, &b_deg_rgb, bw_img, rbx, rby, rbw, rbh);
    let b_mse_after = mse_rgb24(&b_clean_rgb, &b_rec_rgb, bw_img, rbx, rby, rbw, rbh);
    assert!(
        b_mse_after < b_mse_before * 0.85,
        "real studio_b face MSE must drop >=15%: before={b_mse_before:.2} after={b_mse_after:.2}"
    );

    // 1936 authentic vintage grayscale portrait over served RPC.
    let vintage_out = dir.join("vintage_bw_recovered.png");
    let rpc_v = server.call_ok(json!({
        "action": "recover",
        "source": fixture_path("portrait_vintage_bw.jpg"),
        "output": vintage_out,
        "strength": 0.75,
        "denoise": 0.65,
        "deblock": 0.50,
        "deblur": 0.55,
    }));
    assert!(vintage_out.is_file());
    assert_eq!(rpc_v["face_recovery"]["faces_detected"], 1);
    assert_eq!(rpc_v["face_recovery"]["faces_recovered_total"], 1);
    assert!(
        rpc_v["face_recovery"]["face_prior"]["mean_identity_consistency"]
            .as_f64()
            .unwrap()
            >= 0.80
    );
}

#[test]
fn cli_and_rpc_authentic_degraded_real_footage_mp4_tracking_and_recovery() {
    let dir = ScratchDir::new("real-footage-mp4");
    let data = dir.join("data");
    fs::create_dir_all(&data).unwrap();

    let clean_mp4 = fixture_path("interview_clip.mp4");
    let degraded_mp4 = fixture_path("interview_clip_degraded.mp4");
    assert!(clean_mp4.is_file(), "missing authentic footage fixture {}", clean_mp4.display());
    assert!(degraded_mp4.is_file(), "missing degraded authentic footage fixture {}", degraded_mp4.display());

    let server = ServeHarness::start(&data);

    // 1. Inspect authentic real-footage MP4 directly over served RPC.
    let insp = server.call_ok(json!({
        "action": "inspect",
        "source": clean_mp4,
    }));
    let ifr = &insp["face_recovery"];
    assert_eq!(ifr["frames_processed"], 8);
    assert!(
        ifr["frames_with_faces"].as_u64().unwrap() >= 7,
        "authentic real interview footage must track the speaking face across frames: {ifr}"
    );
    assert_eq!(ifr["unique_tracks"], 1, "single speaking person should hold 1 consistent track: {ifr}");
    assert_eq!(ifr["identity_stored"], false);

    // 2. Recover degraded authentic real-footage MP4 (blur + 8x8 blocks + sensor noise) over served RPC.
    let out_mp4 = dir.join("interview_degraded_recovered.mp4");
    let rec = server.call_ok(json!({
        "action": "recover",
        "source": degraded_mp4,
        "output": out_mp4,
        "strength": 0.80,
        "denoise": 0.70,
        "deblock": 0.65,
        "deblur": 0.55,
        "temporal_smoothing": 0.70,
        "workers": 2,
        "bitrate_kbps": 6000,
    }));
    assert!(out_mp4.is_file());
    assert_eq!(rec["width"], 320);
    assert_eq!(rec["height"], 176);
    assert_eq!(rec["frames"], 8);
    assert_eq!(rec["fps"], json!([24, 1]));
    assert_eq!(rec["audio_preserved"], true);
    let rfr = &rec["face_recovery"];
    assert_eq!(rfr["frames_processed"], 8);
    assert!(
        rfr["frames_with_faces"].as_u64().unwrap() >= 7,
        "degraded real interview footage must track the speaking face: {rfr}"
    );
    assert!(
        rfr["faces_recovered_total"].as_u64().unwrap() >= 7,
        "degraded real interview footage must recover face across frames: {rfr}"
    );
    assert!(
        rfr["metrics"]["noise_after"].as_f64().unwrap()
            < rfr["metrics"]["noise_before"].as_f64().unwrap() * 0.78,
        "degraded real footage noise must decrease substantially: {}",
        rfr["metrics"]
    );
    assert!(
        rfr["face_prior"]["mean_identity_consistency"]
            .as_f64()
            .unwrap()
            >= 0.80,
        "degraded real footage VRE identity consistency must remain high: {rfr}"
    );
    assert_eq!(rfr["identity_stored"], false);

    // Verify playable output MP4 container directly: H.264 video + AAC audio + zero non-playback metadata.
    let tracks = mp4::read_tracks(&out_mp4).expect("recovered real-footage MP4 must parse cleanly");
    let vtrack = tracks
        .iter()
        .find(|t| t.handler == *b"vide")
        .expect("output MP4 must contain video track");
    let atrack = tracks
        .iter()
        .find(|t| t.handler == *b"soun")
        .expect("output MP4 must preserve AAC audio track");
    assert_eq!((vtrack.width, vtrack.height), (320, 176));
    assert_eq!(vtrack.sizes.len(), 8);
    assert!(!atrack.sizes.is_empty());

    let mp4_bytes = fs::read(&out_mp4).unwrap();
    for forbidden in [b"udta".as_slice(), b"c2pa".as_slice(), b"C2PA".as_slice()] {
        assert!(
            !mp4_bytes.windows(forbidden.len()).any(|w| w == forbidden),
            "output MP4 must not contain non-playback metadata atom {:?}",
            String::from_utf8_lossy(forbidden)
        );
    }
}

#[test]
fn cli_blend_feather_and_detection_threshold_runtime_range_and_isolation() {
    let dir = ScratchDir::new("feather-threshold-cli");
    let data = dir.join("data");
    fs::create_dir_all(&data).unwrap();

    // Degraded two-face portrait with strong synthetic faces.
    let (w, h) = (320usize, 192usize);
    let mut clean = studio_backdrop(w, h);
    paint_face_rgb24(&mut clean, w, h, 84.0, 96.0, 36.0, 44.0, [0.84, 0.64, 0.52]);
    paint_face_rgb24(&mut clean, w, h, 236.0, 96.0, 36.0, 44.0, [0.76, 0.56, 0.44]);
    let mut degraded = clean.clone();
    degrade_rgb24(&mut degraded, w, h, 20, 1);
    let source = dir.join("two_faces.ppm");
    write_ppm(&source, w, h, &degraded);

    // 1. Ordinary success: blend_feather 0.8 — above the feather mask's former
    //    0.5 clamp — is honored end to end at a detection_threshold these
    //    faces clear: the receipt echoes the runtime values, both faces are
    //    recovered, and every recovered region improves against ground truth.
    let out_wide = dir.join("wide.ppm");
    let rec = cli_ok(
        &data,
        &json!({
            "action": "recover",
            "source": source,
            "output": out_wide,
            "blend_feather": 0.8,
            "detection_threshold": 0.5,
        }),
    );
    assert!(out_wide.is_file());
    assert_eq!(rec["face_recovery"]["action"], "recover");
    assert_eq!(rec["face_recovery"]["blend_feather"], 0.8);
    assert_eq!(rec["face_recovery"]["detection_threshold"], 0.5);
    assert_eq!(rec["face_recovery"]["faces_recovered_total"], 2);
    let regions = rec["face_recovery"]["regions"]
        .as_array()
        .expect("receipt must list recovered regions");
    assert_eq!(regions.len(), 2);
    let (rw, rh, out_wide_rgb) = read_ppm(&out_wide);
    assert_eq!((rw, rh), (w, h));
    for region in regions {
        let b = &region["bounds"];
        let (bx, by) = (
            b["x"].as_u64().unwrap() as usize,
            b["y"].as_u64().unwrap() as usize,
        );
        let (bw, bh) = (
            b["width"].as_u64().unwrap() as usize,
            b["height"].as_u64().unwrap() as usize,
        );
        let before = mse_rgb24(&clean, &degraded, w, bx, by, bw, bh);
        let after = mse_rgb24(&clean, &out_wide_rgb, w, bx, by, bw, bh);
        assert!(
            after < before,
            "wide-feather recovery must improve MSE in every region: before={before:.2} after={after:.2}"
        );
    }

    // 2. blend_feather is a live runtime control: the same request at the
    //    default 0.22 feather produces a different blended output.
    let out_default_feather = dir.join("default-feather.ppm");
    let rec_default = cli_ok(
        &data,
        &json!({
            "action": "recover",
            "source": source,
            "output": out_default_feather,
            "detection_threshold": 0.5,
        }),
    );
    assert_eq!(rec_default["face_recovery"]["blend_feather"], 0.22);
    assert_eq!(rec_default["face_recovery"]["faces_recovered_total"], 2);
    assert_ne!(
        fs::read(&out_wide).unwrap(),
        fs::read(&out_default_feather).unwrap(),
        "blend_feather 0.8 must change the blended output against the default 0.22"
    );

    // 3. detection_threshold is a live control across the whole natural range:
    //    a permissive 0.05 still recovers both faces, and a strict 0.97 is
    //    accepted and echoed even though the raw final gate then finds no
    //    face above it — neither end is clamped away.
    let out_low = dir.join("low.ppm");
    let rec_low = cli_ok(
        &data,
        &json!({
            "action": "recover",
            "source": source,
            "output": out_low,
            "blend_feather": 0.8,
            "detection_threshold": 0.05,
        }),
    );
    assert_eq!(rec_low["face_recovery"]["detection_threshold"], 0.05);
    assert!(out_low.is_file());
    assert!(
        rec_low["face_recovery"]["faces_recovered_total"]
            .as_u64()
            .unwrap()
            >= 2,
        "a permissive detection_threshold must still recover both faces: {}",
        rec_low["face_recovery"]
    );

    let out_high = dir.join("high.ppm");
    let rec_high = cli_ok(
        &data,
        &json!({
            "action": "recover",
            "source": source,
            "output": out_high,
            "blend_feather": 0.8,
            "detection_threshold": 0.97,
        }),
    );
    assert!(out_high.is_file());
    assert_eq!(rec_high["face_recovery"]["detection_threshold"], 0.97);
    assert_eq!(
        rec_high["face_recovery"]["faces_recovered_total"], 0,
        "a strict detection_threshold must suppress recovery of these faces: {}",
        rec_high["face_recovery"]
    );

    // 4. Scoped failures: values outside the natural [0, 1] range are refused
    //    with a range error, and no output file is written for a refused run.
    for (name, request, field) in [
        (
            "bad_feather_high.ppm",
            json!({"action": "recover", "source": source, "output": dir.join("bad_feather_high.ppm"), "blend_feather": 1.5}),
            "blend_feather",
        ),
        (
            "bad_feather_low.ppm",
            json!({"action": "recover", "source": source, "output": dir.join("bad_feather_low.ppm"), "blend_feather": -0.1}),
            "blend_feather",
        ),
        (
            "bad_threshold_high.ppm",
            json!({"action": "recover", "source": source, "output": dir.join("bad_threshold_high.ppm"), "detection_threshold": 1.5}),
            "detection_threshold",
        ),
        (
            "bad_threshold_low.ppm",
            json!({"action": "recover", "source": source, "output": dir.join("bad_threshold_low.ppm"), "detection_threshold": -0.2}),
            "detection_threshold",
        ),
    ] {
        let err = cli_err(&data, &request);
        assert!(err.contains(field), "refusal must name {field}: {err}");
        assert!(
            err.contains("out of range"),
            "refusal must state the range violation: {err}"
        );
        assert!(
            !dir.join(name).is_file(),
            "refused {name} must not be written"
        );
    }
}
