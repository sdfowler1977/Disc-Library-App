//! End-to-end tests for custom capture profiles across CLI, runtime settings,
//! real-media capture/recording/streaming execution, scoped failure isolation,
//! built-in delivery profile preservation, and served `--serve` RPC.

use disc_library::media_pipeline::{
    ac3, color,
    compute::ComputeTopology,
    h264::{BaselineH264Decoder, H264EncoderConfig, RateControlMode, RealH264Encoder},
    mkv,
    mp4::{self, AudioTrackSpec, Mp4Writer},
    types::{MediaTags, MemoryPolicy},
};
use serde_json::{json, Value};
use std::{
    collections::HashMap,
    fs,
    io::{BufRead, BufReader, Read, Write},
    net::{TcpListener, TcpStream},
    path::{Path, PathBuf},
    process::{Child, Command, Output, Stdio},
    sync::atomic::{AtomicU64, Ordering},
    thread,
    time::Duration,
};

static SEQ: AtomicU64 = AtomicU64::new(1);

struct Scratch {
    dir: PathBuf,
}

impl Scratch {
    fn new(tag: &str) -> Self {
        let id = SEQ.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir()
            .join("custom-capture-profiles-e2e")
            .join(format!("{tag}-{}-{id}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("create scratch directory");
        Self { dir }
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.dir);
    }
}

fn command(data: &Path, args: &[&str]) -> Command {
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_disc-library"));
    cmd.env("DISC_LIBRARY_DATA", data);
    cmd.args(args);
    cmd
}

fn run_raw(data: &Path, args: &[&str]) -> Output {
    command(data, args).output().expect("execute disc-library")
}

fn cli_json(data: &Path, args: &[&str]) -> Value {
    let out = run_raw(data, args);
    assert!(
        out.status.success(),
        "{args:?} failed:\nstdout: {}\nstderr: {}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    serde_json::from_slice(&out.stdout).unwrap_or_else(|e| {
        panic!(
            "invalid JSON from {args:?}: {e}\n{}",
            String::from_utf8_lossy(&out.stdout)
        )
    })
}

fn profile_op(data: &Path, body: Value) -> Value {
    cli_json(data, &["--custom-capture-profiles", &body.to_string()])
}

fn profile_op_err(data: &Path, body: Value) -> String {
    let out = run_raw(data, &["--custom-capture-profiles", &body.to_string()]);
    assert!(
        !out.status.success(),
        "expected failure for {body}, got success:\n{}",
        String::from_utf8_lossy(&out.stdout)
    );
    String::from_utf8_lossy(&out.stderr).into_owned()
}

/// Author a real playable H.264 + AC-3 stereo MP4 fixture with in-house encoders.
fn author_real_media_mp4(path: &Path, width: usize, height: usize, frames: usize) {
    let topo = ComputeTopology::discover(MemoryPolicy::Standard, false);
    let cfg = H264EncoderConfig {
        rate_control: RateControlMode::Cqp { qp: 20 },
        keyframe_interval: 4,
        use_cabac: false,
        ..H264EncoderConfig::new(width, height, 30, 2_000)
    };
    let mut enc = RealH264Encoder::with_config(cfg);
    let mut writer = Mp4Writer::create(
        path,
        width as u32,
        height as u32,
        30,
        &MediaTags::default(),
        &[],
    )
    .expect("create Mp4Writer");
    writer.set_picture_rate(30_000, 1_001).unwrap();
    writer.set_video_config(enc.avcc_record());
    for i in 0..frames {
        let mut y = vec![0u8; width * height];
        for r in 0..height {
            for c in 0..width {
                y[r * width + c] =
                    ((40 + (c * 140 / width) + (r * 40 / height) + i * 15) % 235) as u8;
            }
        }
        let uv = vec![128u8; (width / 2) * (height / 2)];
        let (coded, _) = enc.encode_yuv420p(&topo, &y, &uv, &uv, (i as u64) * 33_367, i == 0);
        writer
            .write_video_sample(&coded.avcc_sample, coded.keyframe)
            .expect("write video sample");
    }
    let audio_track = writer.add_audio(AudioTrackSpec::ac3("Main", *b"eng", 48_000, 2));
    let ac3_stream = ac3::generate_ac3_stream(8, ac3::Ac3Role::Main);
    let packets = ac3::split_syncframes(&ac3_stream).frames;
    assert!(!packets.is_empty());
    for packet in &packets {
        writer.set_audio_frame_samples(audio_track, 1536);
        writer
            .write_audio_sample(audio_track, packet)
            .expect("write audio sample");
    }
    writer.finish().expect("finish Mp4Writer");
}

fn free_port() -> u16 {
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind ephemeral port");
    listener.local_addr().expect("read local addr").port()
}

fn seed_serve_settings(data: &Path) {
    let settings =
        "\n1080\nfalse\nfalse\ntrue\nfalse\n\n\nfalse\ntrue\nfalse\nfalse\ncpu\nfalse\n\n";
    fs::write(data.join("settings"), settings).expect("write settings");
}

struct ServedNode {
    port: u16,
    key: String,
    child: Child,
}

impl ServedNode {
    fn start(data: &Path) -> Self {
        let port = free_port();
        seed_serve_settings(data);
        let mut child = command(data, &["--serve", &port.to_string()])
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .expect("spawn --serve");
        let mut stdout = BufReader::new(child.stdout.take().expect("capture stdout"));
        let mut line = String::new();
        stdout.read_line(&mut line).expect("read server address");
        assert!(
            line.trim().starts_with("http://127.0.0.1:"),
            "unexpected server startup output: {line:?}"
        );
        let key = fs::read_to_string(data.join("server.key"))
            .expect("read server.key")
            .trim()
            .to_owned();
        Self { port, key, child }
    }

    fn post_mcp(&self, body: &Value) -> (u16, Value) {
        let payload = body.to_string();
        let mut stream = TcpStream::connect(("127.0.0.1", self.port)).expect("connect to --serve");
        stream
            .set_read_timeout(Some(Duration::from_secs(120)))
            .expect("set timeout");
        let head = format!(
            "POST /mcp HTTP/1.1\r\nHost: 127.0.0.1:{}\r\nAuthorization: Bearer {}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
            self.port,
            self.key,
            payload.len()
        );
        stream.write_all(head.as_bytes()).expect("write HTTP head");
        stream
            .write_all(payload.as_bytes())
            .expect("write HTTP body");
        let mut raw = Vec::new();
        stream.read_to_end(&mut raw).expect("read HTTP response");
        let split = raw
            .windows(4)
            .position(|w| w == b"\r\n\r\n")
            .expect("HTTP response separator");
        let status = String::from_utf8_lossy(&raw[..split])
            .lines()
            .next()
            .and_then(|l| l.split_whitespace().nth(1))
            .and_then(|c| c.parse().ok())
            .unwrap_or(0);
        let parsed = serde_json::from_slice(&raw[split + 4..]).expect("parse JSON response");
        (status, parsed)
    }

    fn rpc(&self, method: &str, params: Value) -> Value {
        let (status, val) = self.post_mcp(&json!({
            "jsonrpc": "2.0",
            "id": 1,
            "method": method,
            "params": params,
        }));
        assert_eq!(status, 200, "MCP {method} HTTP status: {val}");
        val.get("result")
            .unwrap_or_else(|| panic!("MCP {method} missing result: {val}"))
            .clone()
    }

    fn call_tool(&self, name: &str, arguments: Value) -> Value {
        self.rpc(
            "tools/call",
            json!({ "name": name, "arguments": arguments }),
        )
    }
}

impl Drop for ServedNode {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

#[test]
fn cli_full_lifecycle_preserves_builtin_delivery_profiles() {
    let s = Scratch::new("lifecycle");
    let export_path = s.dir.join("exported").join("cinema-profile.json");

    // 1. Initial list shows 0 custom profiles and all preserved built-in delivery profiles.
    let initial = cli_json(&s.dir, &["--custom-capture-profiles", "list"]);
    assert_eq!(initial["action"], "list");
    assert_eq!(initial["count"], 0);
    let builtins = initial["delivery_profiles"].as_array().unwrap();
    assert!(
        builtins.len() >= 5,
        "built-in delivery profiles must be preserved: {builtins:?}"
    );
    assert!(builtins.iter().any(|b| b["id"] == "archival-master"));
    assert!(builtins.iter().any(|b| b["id"] == "living-room-1080p"));
    assert!(builtins.iter().any(|b| b["id"] == "portable"));

    // 2. Built-in delivery profiles are protected from creation/rename/deletion collisions.
    let err_create_builtin = profile_op_err(
        &s.dir,
        json!({ "action": "create", "name": "archival-master" }),
    );
    assert!(
        err_create_builtin.to_ascii_lowercase().contains("built-in"),
        "{err_create_builtin}"
    );
    let err_del_builtin = profile_op_err(
        &s.dir,
        json!({ "action": "delete", "profile": "living-room-1080p" }),
    );
    assert!(
        err_del_builtin.to_ascii_lowercase().contains("built-in"),
        "{err_del_builtin}"
    );

    // 3. Create a custom profile seeded from a built-in delivery profile with fractional fps and custom audio.
    let created = profile_op(
        &s.dir,
        json!({
            "action": "create",
            "name": "Cinema-23976",
            "from_builtin": "living-room-1080p",
            "container": "mkv",
            "video_codec": "h264",
            "audio_codec": "aac",
            "rate_control": "crf",
            "quality": 19,
            "bitrate_kbps": 10000,
            "width": 1280,
            "height": 720,
            "scaling_mode": "fit",
            "scaling_filter": "lanczos",
            "fps_num": 24000,
            "fps_den": 1001,
            "fps_mode": "fractional",
            "audio_channels": "stereo",
            "audio_sample_rate_hz": 48000,
            "audio_bitrate_kbps": 256
        }),
    );
    assert_eq!(created["action"], "create");
    assert_eq!(created["name"], "Cinema-23976");
    assert_eq!(created["profile"]["fps_text"], "24000/1001");
    assert_eq!(created["profile"]["video"]["scaling_filter"], "lanczos");

    // 4. Duplicate with studio archival overrides.
    let dup = profile_op(
        &s.dir,
        json!({
            "action": "duplicate",
            "profile": "Cinema-23976",
            "new_name": "Archival-Master-Copy",
            "container": "mkv",
            "video_codec": "ffv1",
            "audio_codec": "flac",
            "audio_channels": "surround_5_1",
            "targets": ["studio"]
        }),
    );
    assert_eq!(dup["action"], "duplicate");
    assert_eq!(dup["name"], "Archival-Master-Copy");
    assert_eq!(dup["profile"]["video"]["codec"], "ffv1");
    assert_eq!(dup["profile"]["audio"]["codec"], "flac");
    assert_eq!(dup["profile"]["audio"]["channels"], 6);

    // 5. Rename the duplicated profile.
    let renamed = profile_op(
        &s.dir,
        json!({
            "action": "rename",
            "profile": "Archival-Master-Copy",
            "new_name": "Studio-Archival-51"
        }),
    );
    assert_eq!(renamed["action"], "rename");
    assert_eq!(renamed["from"], "Archival-Master-Copy");
    assert_eq!(renamed["name"], "Studio-Archival-51");

    // 6. Export and verify standalone JSON with zero digital trail + safe path rejection.
    let exported = profile_op(
        &s.dir,
        json!({
            "action": "export",
            "profile": "Studio-Archival-51",
            "path": export_path.to_string_lossy()
        }),
    );
    assert_eq!(exported["action"], "export");
    assert!(exported["bytes"].as_u64().unwrap() > 0);
    assert!(export_path.is_file());
    let exported_text = fs::read_to_string(&export_path).unwrap();
    assert!(exported_text.contains("disc-library.capture-profile"));
    assert!(!exported_text.contains("created_by"));

    // Path traversal on export is refused.
    let traversal_err = profile_op_err(
        &s.dir,
        json!({
            "action": "export",
            "profile": "Studio-Archival-51",
            "path": "../escape.json"
        }),
    );
    assert!(traversal_err.contains(".."), "{traversal_err}");

    // 7. Import under a new name and verify round-trip fidelity.
    let imported = profile_op(
        &s.dir,
        json!({
            "action": "import",
            "path": export_path.to_string_lossy(),
            "new_name": "Imported-Archival-51"
        }),
    );
    assert_eq!(imported["action"], "import");
    assert_eq!(imported["name"], "Imported-Archival-51");
    assert_eq!(imported["profile"]["video"]["codec"], "ffv1");
    assert_eq!(imported["profile"]["audio"]["channels"], 6);

    // 8. Delete removes profile from active list while preserving it in archive.
    let deleted = profile_op(
        &s.dir,
        json!({
            "action": "delete",
            "profile": "Imported-Archival-51"
        }),
    );
    assert_eq!(deleted["action"], "delete");
    assert_eq!(deleted["removed"], true);
    assert!(Path::new(deleted["archived"].as_str().unwrap()).is_file());

    let after = profile_op(&s.dir, json!({ "action": "list" }));
    assert_eq!(after["count"], 2);
}

#[test]
fn real_media_apply_basic_studio_streaming_and_scoped_failures() {
    let s = Scratch::new("real-media");
    let source = s.dir.join("real-source.mp4");
    let basic_out = s.dir.join("basic-out.mp4");
    let studio_out = s.dir.join("studio-out.mkv");
    let stream_out = s.dir.join("stream-out.flv");

    author_real_media_mp4(&source, 96, 64, 6);

    // 1. Ordinary success: Basic capture profile with scaling, fractional fps (30000/1001), H.264 + AAC.
    profile_op(
        &s.dir,
        json!({
            "action": "create",
            "name": "Basic-Scaled-NTSC",
            "container": "mp4",
            "video_codec": "h264",
            "audio_codec": "aac",
            "rate_control": "vbr",
            "bitrate_kbps": 3200,
            "width": 128,
            "height": 80,
            "scaling_mode": "stretch",
            "scaling_filter": "lanczos",
            "fps_num": 30000,
            "fps_den": 1001,
            "fps_mode": "fractional",
            "audio_channels": "stereo",
            "audio_sample_rate_hz": 48000,
            "audio_bitrate_kbps": 192
        }),
    );
    let basic_res = profile_op(
        &s.dir,
        json!({
            "action": "apply",
            "profile": "Basic-Scaled-NTSC",
            "target": "basic",
            "source": source.to_string_lossy(),
            "output": basic_out.to_string_lossy()
        }),
    );
    assert_eq!(basic_res["action"], "apply");
    assert_eq!(basic_res["target"], "basic");
    assert_eq!(
        basic_res["applied_settings"]["capture.basic_profile"],
        "Basic-Scaled-NTSC"
    );
    assert_eq!(basic_res["applied_settings"]["video.fps_num"], 30000);
    assert_eq!(basic_res["applied_settings"]["video.fps_den"], 1001);
    assert_eq!(basic_res["execution"]["frames_encoded"], 6);
    assert_eq!(basic_res["execution"]["width"], 128);
    assert_eq!(basic_res["execution"]["height"], 80);
    assert_eq!(basic_res["execution"]["fps_num"], 30000);
    assert_eq!(basic_res["execution"]["fps_den"], 1001);
    assert!(basic_out.is_file());

    // Parse real MP4 output to confirm real video + audio tracks and exact scaled geometry.
    let mp4_tracks = mp4::read_tracks(&basic_out).expect("parse encoded MP4");
    let vtrack = mp4_tracks
        .iter()
        .find(|t| t.is_video())
        .expect("video track");
    let atrack = mp4_tracks
        .iter()
        .find(|t| !t.is_video())
        .expect("audio track");
    assert_eq!(vtrack.width, 128);
    assert_eq!(vtrack.height, 80);
    assert_eq!(vtrack.sizes.len(), 6);
    assert!(!atrack.sizes.is_empty());

    // 2. Ordinary success: Studio recording profile with MKV + FFV1 + FLAC + 5.1 surround + 24000/1001 fps.
    profile_op(
        &s.dir,
        json!({
            "action": "create",
            "name": "Studio-FFV1-Surround",
            "targets": ["studio"],
            "container": "mkv",
            "video_codec": "ffv1",
            "audio_codec": "flac",
            "rate_control": "lossless",
            "bitrate_kbps": 20000,
            "width": 64,
            "height": 48,
            "scaling_mode": "stretch",
            "scaling_filter": "bicubic",
            "fps_num": 24000,
            "fps_den": 1001,
            "fps_mode": "fractional",
            "audio_channels": "surround_5_1",
            "audio_sample_rate_hz": 48000,
            "audio_bit_depth": 24
        }),
    );
    let studio_res = profile_op(
        &s.dir,
        json!({
            "action": "apply",
            "profile": "Studio-FFV1-Surround",
            "target": "studio",
            "source": source.to_string_lossy(),
            "output": studio_out.to_string_lossy()
        }),
    );
    assert_eq!(studio_res["target"], "studio");
    assert_eq!(
        studio_res["applied_settings"]["capture.studio_profile"],
        "Studio-FFV1-Surround"
    );
    assert_eq!(studio_res["execution"]["container"], "mkv");
    assert_eq!(studio_res["execution"]["video_codec"], "ffv1");
    assert_eq!(studio_res["execution"]["audio_channels"], 6);
    assert_eq!(studio_res["execution"]["frames_encoded"], 6);
    assert!(studio_out.is_file());
    let parsed_mkv = mkv::read_mkv_media(&studio_out).expect("parse encoded MKV");
    let mkv_video = parsed_mkv
        .tracks
        .iter()
        .find(|t| t.track_type == 1)
        .expect("MKV video track");
    assert_eq!(mkv_video.width, 64);
    assert_eq!(mkv_video.height, 48);

    /// Minimal real RTMP loopback server used to verify live wire transmission
    /// of `onMetaData`, AVC sequence header/frames, and AAC sequence header/frames.
    fn start_loopback_rtmp_server(
        assigned_stream_id: u32,
    ) -> (u16, thread::JoinHandle<Vec<(u8, Vec<u8>)>>) {
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind RTMP loopback");
        let port = listener.local_addr().unwrap().port();
        let handle = thread::spawn(move || {
            fn amf0_str(s: &str) -> Vec<u8> {
                let mut v = Vec::with_capacity(3 + s.len());
                v.push(0x02);
                v.extend_from_slice(&(s.len() as u16).to_be_bytes());
                v.extend_from_slice(s.as_bytes());
                v
            }
            fn amf0_num(n: f64) -> Vec<u8> {
                let mut v = Vec::with_capacity(9);
                v.push(0x00);
                v.extend_from_slice(&n.to_be_bytes());
                v
            }
            fn amf0_obj(props: &[(&str, Vec<u8>)]) -> Vec<u8> {
                let mut v = vec![0x03];
                for (k, val) in props {
                    v.extend_from_slice(&(k.len() as u16).to_be_bytes());
                    v.extend_from_slice(k.as_bytes());
                    v.extend_from_slice(val);
                }
                v.extend_from_slice(&[0x00, 0x00, 0x09]);
                v
            }
            fn chunk_msg(
                csid: u8,
                msg_type: u8,
                stream_id: u32,
                chunk_size: usize,
                payload: &[u8],
            ) -> Vec<u8> {
                let mut out = Vec::new();
                let mut offset = 0usize;
                while offset < payload.len() || (offset == 0 && payload.is_empty()) {
                    if offset == 0 {
                        out.push(csid & 0x3F);
                        out.extend_from_slice(&[0, 0, 0]); // timestamp
                        let len = payload.len() as u32;
                        out.push(((len >> 16) & 0xFF) as u8);
                        out.push(((len >> 8) & 0xFF) as u8);
                        out.push((len & 0xFF) as u8);
                        out.push(msg_type);
                        out.extend_from_slice(&stream_id.to_le_bytes());
                    } else {
                        out.push(0xC0 | (csid & 0x3F));
                    }
                    let take = (payload.len() - offset).min(chunk_size);
                    out.extend_from_slice(&payload[offset..offset + take]);
                    offset += take;
                    if payload.is_empty() {
                        break;
                    }
                }
                out
            }
            fn read_rtmp_msg(
                stream: &mut TcpStream,
                chunk_size: usize,
                prev: &mut HashMap<u32, (u32, u8)>,
            ) -> std::io::Result<(u8, Vec<u8>)> {
                let mut assembled: Option<(u32, u8, Vec<u8>)> = None;
                loop {
                    let mut b0 = [0u8; 1];
                    stream.read_exact(&mut b0)?;
                    let fmt = (b0[0] >> 6) & 0x03;
                    let mut csid = u32::from(b0[0] & 0x3F);
                    if csid == 0 {
                        let mut b1 = [0u8; 1];
                        stream.read_exact(&mut b1)?;
                        csid = 64 + u32::from(b1[0]);
                    } else if csid == 1 {
                        let mut b2 = [0u8; 2];
                        stream.read_exact(&mut b2)?;
                        csid = 64 + u32::from(b2[0]) + 256 * u32::from(b2[1]);
                    }
                    let (msg_len, msg_type) = match fmt {
                        0 => {
                            let mut h = [0u8; 11];
                            stream.read_exact(&mut h)?;
                            let ts = ((h[0] as u32) << 16) | ((h[1] as u32) << 8) | (h[2] as u32);
                            let len = ((h[3] as u32) << 16) | ((h[4] as u32) << 8) | (h[5] as u32);
                            let ty = h[6];
                            if ts == 0xFF_FFFF {
                                let mut ext = [0u8; 4];
                                stream.read_exact(&mut ext)?;
                            }
                            prev.insert(csid, (len, ty));
                            (len, ty)
                        }
                        1 => {
                            let mut h = [0u8; 7];
                            stream.read_exact(&mut h)?;
                            let ts = ((h[0] as u32) << 16) | ((h[1] as u32) << 8) | (h[2] as u32);
                            let len = ((h[3] as u32) << 16) | ((h[4] as u32) << 8) | (h[5] as u32);
                            let ty = h[6];
                            if ts == 0xFF_FFFF {
                                let mut ext = [0u8; 4];
                                stream.read_exact(&mut ext)?;
                            }
                            prev.insert(csid, (len, ty));
                            (len, ty)
                        }
                        2 => {
                            let mut h = [0u8; 3];
                            stream.read_exact(&mut h)?;
                            let ts = ((h[0] as u32) << 16) | ((h[1] as u32) << 8) | (h[2] as u32);
                            if ts == 0xFF_FFFF {
                                let mut ext = [0u8; 4];
                                stream.read_exact(&mut ext)?;
                            }
                            *prev.get(&csid).unwrap_or(&(0, 0))
                        }
                        _ => *prev.get(&csid).unwrap_or(&(0, 0)),
                    };
                    let state = assembled.get_or_insert_with(|| {
                        (msg_len, msg_type, Vec::with_capacity(msg_len as usize))
                    });
                    let rem = (state.0 as usize).saturating_sub(state.2.len());
                    let take = rem.min(chunk_size);
                    let mut part = vec![0u8; take];
                    stream.read_exact(&mut part)?;
                    state.2.extend_from_slice(&part);
                    if state.2.len() >= state.0 as usize {
                        let (_, ty, buf) = assembled.take().unwrap();
                        return Ok((ty, buf));
                    }
                }
            }

            let (mut stream, _) = listener.accept().expect("accept RTMP client");
            stream
                .set_read_timeout(Some(Duration::from_secs(10)))
                .unwrap();
            let mut c0c1 = vec![0u8; 1 + 1536];
            stream.read_exact(&mut c0c1).expect("read C0+C1");
            assert_eq!(c0c1[0], 3, "RTMP version 3");
            let s1 = vec![0x5Au8; 1536];
            let mut s0s1s2 = Vec::with_capacity(1 + 1536 + 1536);
            s0s1s2.push(3);
            s0s1s2.extend_from_slice(&s1);
            s0s1s2.extend_from_slice(&c0c1[1..]);
            stream.write_all(&s0s1s2).expect("write S0+S1+S2");
            let mut c2 = vec![0u8; 1536];
            stream.read_exact(&mut c2).expect("read C2");

            let mut in_chunk = 128usize;
            let out_chunk = 128usize;
            let mut prev = HashMap::new();
            let mut received = Vec::new();
            while let Ok((msg_type, payload)) = read_rtmp_msg(&mut stream, in_chunk, &mut prev) {
                match msg_type {
                    1 if payload.len() >= 4 => {
                        in_chunk =
                            u32::from_be_bytes([payload[0], payload[1], payload[2], payload[3]])
                                as usize;
                    }
                    20 => {
                        // AMF0 command
                        let name = if payload.len() >= 3 && payload[0] == 0x02 {
                            let n = u16::from_be_bytes([payload[1], payload[2]]) as usize;
                            String::from_utf8_lossy(&payload[3..(3 + n).min(payload.len())])
                                .into_owned()
                        } else {
                            String::new()
                        };
                        if name == "connect" {
                            let mut reply = amf0_str("_result");
                            reply.extend_from_slice(&amf0_num(1.0));
                            reply.extend_from_slice(&amf0_obj(&[("fmsVer", amf0_str("FMS/3,5"))]));
                            reply.extend_from_slice(&amf0_obj(&[(
                                "code",
                                amf0_str("NetConnection.Connect.Success"),
                            )]));
                            stream
                                .write_all(&chunk_msg(3, 20, 0, out_chunk, &reply))
                                .unwrap();
                        } else if name == "createStream" {
                            let mut reply = amf0_str("_result");
                            reply.extend_from_slice(&amf0_num(2.0));
                            reply.push(0x05); // null
                            reply.extend_from_slice(&amf0_num(f64::from(assigned_stream_id)));
                            stream
                                .write_all(&chunk_msg(3, 20, 0, out_chunk, &reply))
                                .unwrap();
                        } else if name == "publish" {
                            let mut reply = amf0_str("onStatus");
                            reply.extend_from_slice(&amf0_num(0.0));
                            reply.push(0x05); // null
                            reply.extend_from_slice(&amf0_obj(&[
                                ("level", amf0_str("status")),
                                ("code", amf0_str("NetStream.Publish.Start")),
                            ]));
                            stream
                                .write_all(&chunk_msg(5, 20, assigned_stream_id, out_chunk, &reply))
                                .unwrap();
                        }
                    }
                    8 | 9 | 18 => {
                        received.push((msg_type, payload));
                    }
                    _ => {}
                }
            }
            received
        });
        (port, handle)
    }

    // 3. Ordinary success: Streaming profile (RTMP + H.264 + AAC CBR) actually connects and transmits
    // real RTMP metadata, AVC sequence header/frames, and AAC sequence header/frames to a live peer.
    let (rtmp_port, rtmp_server) = start_loopback_rtmp_server(9);
    let live_endpoint = format!("rtmp://127.0.0.1:{rtmp_port}/live/streamkey");
    profile_op(
        &s.dir,
        json!({
            "action": "create",
            "name": "Stream-RTMP-CBR",
            "container": "flv",
            "video_codec": "h264",
            "audio_codec": "aac",
            "rate_control": "cbr",
            "bitrate_kbps": 4500,
            "keyframe_interval_sec": 2,
            "width": 96,
            "height": 64,
            "scaling_mode": "source",
            "fps_num": 30,
            "fps_den": 1,
            "audio_channels": "stereo",
            "audio_sample_rate_hz": 48000,
            "audio_bitrate_kbps": 160,
            "stream_protocol": "rtmp",
            "endpoint": live_endpoint
        }),
    );
    let stream_res = profile_op(
        &s.dir,
        json!({
            "action": "apply",
            "profile": "Stream-RTMP-CBR",
            "target": "streaming",
            "source": source.to_string_lossy(),
            "output": stream_out.to_string_lossy()
        }),
    );
    assert_eq!(stream_res["target"], "streaming");
    assert_eq!(
        stream_res["applied_settings"]["capture.stream_profile"],
        "Stream-RTMP-CBR"
    );
    assert_eq!(stream_res["execution"]["container"], "flv");
    assert_eq!(stream_res["execution"]["stream_protocol"], "rtmp");
    assert_eq!(stream_res["execution"]["frames_encoded"], 6);
    assert_eq!(stream_res["execution"]["transport"]["connected"], true);
    assert_eq!(stream_res["execution"]["transport"]["stream_id"], 9);
    assert!(
        stream_res["execution"]["transport"]["wire_bytes"]
            .as_u64()
            .unwrap()
            > 0
    );
    assert!(
        stream_res["execution"]["transport"]["video_packets_sent"]
            .as_u64()
            .unwrap()
            >= 7
    );
    assert!(
        stream_res["execution"]["transport"]["audio_packets_sent"]
            .as_u64()
            .unwrap()
            >= 1
    );

    let received = rtmp_server.join().expect("RTMP loopback server finished");
    assert!(
        received
            .iter()
            .any(|(t, p)| *t == 18 && String::from_utf8_lossy(p).contains("onMetaData")),
        "RTMP peer must receive onMetaData"
    );
    assert!(
        received
            .iter()
            .any(|(t, p)| *t == 9 && p.len() >= 5 && &p[0..2] == &[0x17, 0x00]),
        "RTMP peer must receive AVC sequence header"
    );
    assert!(
        received
            .iter()
            .any(|(t, p)| *t == 9 && p.len() >= 5 && &p[0..2] == &[0x17, 0x01]),
        "RTMP peer must receive AVC keyframe"
    );
    assert!(
        received
            .iter()
            .any(|(t, p)| *t == 8 && p.len() >= 4 && &p[0..2] == &[0xAF, 0x00]),
        "RTMP peer must receive AAC sequence header"
    );
    assert!(
        received
            .iter()
            .any(|(t, p)| *t == 8 && p.len() > 4 && &p[0..2] == &[0xAF, 0x01]),
        "RTMP peer must receive encoded AAC audio frames"
    );
    let flv_bytes = fs::read(&stream_out).expect("read optional FLV mirror output");
    assert!(
        flv_bytes.starts_with(b"FLV\x01"),
        "optional mirror output must carry a real FLV header"
    );

    // Unreachable streaming endpoint MUST fail truthfully and roll back stream_profile without clobbering local files.
    let closed_port = free_port();
    profile_op(
        &s.dir,
        json!({
            "action": "create",
            "name": "Stream-Unreachable",
            "container": "flv",
            "video_codec": "h264",
            "audio_codec": "aac",
            "rate_control": "cbr",
            "bitrate_kbps": 3000,
            "keyframe_interval_sec": 2,
            "stream_protocol": "rtmp",
            "endpoint": format!("rtmp://127.0.0.1:{closed_port}/live/fail")
        }),
    );
    let err_unreachable = profile_op_err(
        &s.dir,
        json!({
            "action": "apply",
            "profile": "Stream-Unreachable",
            "target": "streaming",
            "source": source.to_string_lossy()
        }),
    );
    assert!(!err_unreachable.is_empty());
    assert_eq!(
        cli_json(&s.dir, &["--settings-get", "capture.stream_profile"])["value"],
        "Stream-RTMP-CBR",
        "failed streaming transport must roll back active stream profile"
    );

    // 4. Scoped failure: incompatible combinations are rejected without corrupting settings or state.
    let bad_vp8_mp4 = profile_op_err(
        &s.dir,
        json!({
            "action": "create",
            "name": "Bad-VP8-MP4",
            "container": "mp4",
            "video_codec": "vp8",
            "audio_codec": "aac"
        }),
    );
    assert!(
        bad_vp8_mp4.to_ascii_lowercase().contains("vp8"),
        "expected scoped VP8/MP4 error: {bad_vp8_mp4}"
    );

    let bad_flac_flv = profile_op_err(
        &s.dir,
        json!({
            "action": "create",
            "name": "Bad-FLAC-FLV",
            "container": "flv",
            "video_codec": "h264",
            "audio_codec": "flac"
        }),
    );
    assert!(
        bad_flac_flv.to_ascii_lowercase().contains("flv"),
        "expected scoped FLAC/FLV error: {bad_flac_flv}"
    );

    // Applying studio-only FFV1/FLAC profile to streaming or basic fails cleanly with scoped error.
    let bad_stream_apply = profile_op_err(
        &s.dir,
        json!({
            "action": "apply",
            "profile": "Studio-FFV1-Surround",
            "target": "streaming",
            "stream_protocol": "rtmps"
        }),
    );
    assert!(
        bad_stream_apply.to_ascii_lowercase().contains("streaming")
            || bad_stream_apply
                .to_ascii_lowercase()
                .contains("not enabled"),
        "{bad_stream_apply}"
    );

    // Even when a profile enables all targets, applying an incompatible FFV1/FLAC profile to streaming is rejected.
    profile_op(
        &s.dir,
        json!({
            "action": "create",
            "name": "AllTargets-FFV1",
            "targets": ["basic", "studio", "streaming"],
            "container": "mkv",
            "video_codec": "ffv1",
            "audio_codec": "flac"
        }),
    );
    let bad_codec_stream = profile_op_err(
        &s.dir,
        json!({
            "action": "apply",
            "profile": "AllTargets-FFV1",
            "target": "streaming",
            "stream_protocol": "rtmps"
        }),
    );
    assert!(
        bad_codec_stream
            .to_ascii_lowercase()
            .contains("incompatible"),
        "{bad_codec_stream}"
    );
    let bad_codec_basic = profile_op_err(
        &s.dir,
        json!({
            "action": "apply",
            "profile": "AllTargets-FFV1",
            "target": "basic"
        }),
    );
    assert!(
        bad_codec_basic
            .to_ascii_lowercase()
            .contains("incompatible"),
        "{bad_codec_basic}"
    );

    // Verify previously applied streaming & basic profiles in studio.json were NOT mutated by scoped failures.
    let active_stream = cli_json(&s.dir, &["--settings-get", "capture.stream_profile"]);
    assert_eq!(active_stream["value"], "Stream-RTMP-CBR");
    let active_basic = cli_json(&s.dir, &["--settings-get", "capture.basic_profile"]);
    assert_eq!(active_basic["value"], "Basic-Scaled-NTSC");
}

#[test]
fn served_rpc_advertises_executes_ordinary_and_isolates_scoped_failure() {
    let s = Scratch::new("served-rpc");
    let source = s.dir.join("rpc-source.mp4");
    let output = s.dir.join("rpc-recorded.mp4");
    author_real_media_mp4(&source, 64, 48, 5);

    let server = ServedNode::start(&s.dir);

    // 1. tools/list advertises custom_capture_profiles with strict schema.
    let tools = server.rpc("tools/list", json!({}));
    let list = tools["tools"].as_array().expect("tools array");
    let tool = list
        .iter()
        .find(|t| t["name"] == "custom_capture_profiles")
        .expect("custom_capture_profiles registered on /mcp");
    assert_eq!(tool["inputSchema"]["additionalProperties"], json!(false));
    assert!(tool["inputSchema"]["properties"]["container"].is_object());
    assert!(tool["inputSchema"]["properties"]["fps_num"].is_object());
    assert!(tool["inputSchema"]["properties"]["audio_channels"].is_object());

    // 2. Ordinary success over served RPC: create + apply + real-media record.
    let create_resp = server.call_tool(
        "custom_capture_profiles",
        json!({
            "action": "create",
            "name": "RPC-Broadcast",
            "container": "mp4",
            "video_codec": "h264",
            "audio_codec": "aac",
            "rate_control": "vbr",
            "bitrate_kbps": 3000,
            "width": 96,
            "height": 64,
            "scaling_mode": "stretch",
            "scaling_filter": "lanczos",
            "fps_num": 30000,
            "fps_den": 1001,
            "audio_channels": "stereo",
            "audio_sample_rate_hz": 48000,
            "audio_bitrate_kbps": 192
        }),
    );
    assert_ne!(create_resp["isError"], json!(true), "{create_resp}");
    let created_payload: Value =
        serde_json::from_str(create_resp["content"][0]["text"].as_str().unwrap()).unwrap();
    assert_eq!(created_payload["name"], "RPC-Broadcast");

    // 3. Scoped failure over served RPC: incompatible container+codec returns isError without breaking the server.
    let fail_resp = server.call_tool(
        "custom_capture_profiles",
        json!({
            "action": "create",
            "name": "RPC-Bad-Combo",
            "container": "webm",
            "video_codec": "h264",
            "audio_codec": "aac"
        }),
    );
    assert_eq!(
        fail_resp["isError"],
        json!(true),
        "incompatible WebM/H.264 must fail: {fail_resp}"
    );

    // 4. Server remains healthy and executes real-media recording via RPC immediately after the scoped failure.
    let record_resp = server.call_tool(
        "custom_capture_profiles",
        json!({
            "action": "record",
            "profile": "RPC-Broadcast",
            "target": "studio",
            "source": source.to_string_lossy(),
            "output": output.to_string_lossy()
        }),
    );
    assert_ne!(record_resp["isError"], json!(true), "{record_resp}");
    let rec_payload: Value =
        serde_json::from_str(record_resp["content"][0]["text"].as_str().unwrap()).unwrap();
    assert_eq!(rec_payload["action"], "record");
    assert_eq!(rec_payload["frames_encoded"], 5);
    assert_eq!(rec_payload["width"], 96);
    assert_eq!(rec_payload["height"], 64);
    assert!(output.is_file());
    let tracks = mp4::read_tracks(&output).expect("parse RPC recorded MP4");
    assert_eq!(tracks.iter().find(|t| t.is_video()).unwrap().width, 96);
}

#[test]
fn overwrite_atomic_publish_apply_rollback_and_scaling_mode_persistence() {
    let s = Scratch::new("atomic-rollback-scaling");
    let real_source = s.dir.join("real-source.mp4");
    let corrupt_source = s.dir.join("corrupt-source.mp4");
    let existing_output = s.dir.join("existing-output.mp4");
    let sentinel = b"PREEXISTING-SENTINEL-OUTPUT-PAYLOAD";

    author_real_media_mp4(&real_source, 96, 64, 5);
    fs::write(&corrupt_source, b"not-an-mp4-at-all").expect("write corrupt source");
    fs::write(&existing_output, sentinel).expect("write sentinel destination");

    // 1. Create and apply Baseline-Fit profile (scaling_mode = "fit").
    profile_op(
        &s.dir,
        json!({
            "action": "create",
            "name": "Baseline-Fit",
            "container": "mp4",
            "video_codec": "h264",
            "audio_codec": "aac",
            "width": 128,
            "height": 80,
            "scaling_mode": "fit",
            "scaling_filter": "bicubic",
            "fps_num": 30000,
            "fps_den": 1001,
            "bitrate_kbps": 3000,
            "audio_channels": "stereo",
            "audio_sample_rate_hz": 48000,
            "audio_bitrate_kbps": 192
        }),
    );
    let base_applied = profile_op(
        &s.dir,
        json!({
            "action": "apply",
            "profile": "Baseline-Fit",
            "target": "all"
        }),
    );
    assert_eq!(
        base_applied["applied_settings"]["video.scaling_mode"],
        "fit"
    );
    assert_eq!(
        cli_json(&s.dir, &["--settings-get", "video.scaling_mode"])["value"],
        "fit"
    );
    let cap_settings_base = fs::read_to_string(s.dir.join("capture-settings"))
        .expect("capture-settings written after apply");
    assert!(
        cap_settings_base.contains("cap.basic.scaling_mode=fit"),
        "basic scaling_mode must persist in capture-settings:\n{cap_settings_base}"
    );
    assert!(
        cap_settings_base.contains("cap.adv.scaling_mode=fit"),
        "studio scaling_mode must persist in capture-settings:\n{cap_settings_base}"
    );

    // 2. Create Candidate-Upscale profile (scaling_mode = "upscale").
    profile_op(
        &s.dir,
        json!({
            "action": "create",
            "name": "Candidate-Upscale",
            "container": "mp4",
            "video_codec": "h264",
            "audio_codec": "aac",
            "width": 128,
            "height": 96,
            "scaling_mode": "upscale",
            "scaling_filter": "lanczos",
            "fps_num": 30,
            "fps_den": 1,
            "bitrate_kbps": 3500,
            "audio_channels": "stereo",
            "audio_sample_rate_hz": 48000,
            "audio_bitrate_kbps": 192
        }),
    );

    // 3. Apply with source-only or output-only fails BEFORE persisting settings.
    let err_src_only = profile_op_err(
        &s.dir,
        json!({
            "action": "apply",
            "profile": "Candidate-Upscale",
            "target": "studio",
            "source": real_source.to_string_lossy()
        }),
    );
    assert!(
        err_src_only.contains("source") && err_src_only.contains("output"),
        "{err_src_only}"
    );
    let err_out_only = profile_op_err(
        &s.dir,
        json!({
            "action": "apply",
            "profile": "Candidate-Upscale",
            "target": "studio",
            "output": existing_output.to_string_lossy()
        }),
    );
    assert!(
        err_out_only.contains("source") && err_out_only.contains("output"),
        "{err_out_only}"
    );
    assert_eq!(
        cli_json(&s.dir, &["--settings-get", "capture.studio_profile"])["value"],
        "Baseline-Fit"
    );
    assert_eq!(
        cli_json(&s.dir, &["--settings-get", "video.scaling_mode"])["value"],
        "fit"
    );

    // 4. Record with overwrite=true and malformed source fails without deleting existing output.
    let err_bad_record = profile_op_err(
        &s.dir,
        json!({
            "action": "record",
            "profile": "Candidate-Upscale",
            "target": "studio",
            "source": corrupt_source.to_string_lossy(),
            "output": existing_output.to_string_lossy(),
            "overwrite": true
        }),
    );
    assert!(!err_bad_record.is_empty());
    assert_eq!(
        fs::read(&existing_output).expect("existing output must remain intact"),
        sentinel
    );
    // Scoped failure isolation: unrelated list succeeds immediately afterwards.
    let listed = profile_op(&s.dir, json!({ "action": "list" }));
    assert_eq!(listed["count"], 2);

    // 5. Apply with overwrite=true and malformed source rolls back settings AND preserves existing output.
    let err_bad_apply = profile_op_err(
        &s.dir,
        json!({
            "action": "apply",
            "profile": "Candidate-Upscale",
            "target": "all",
            "source": corrupt_source.to_string_lossy(),
            "output": existing_output.to_string_lossy(),
            "overwrite": true
        }),
    );
    assert!(
        err_bad_apply.to_ascii_lowercase().contains("mp4"),
        "expected media decode error on bad apply, got: {err_bad_apply}"
    );
    assert_eq!(
        fs::read(&existing_output).expect("existing output must remain intact after failed apply"),
        sentinel
    );
    assert_eq!(
        cli_json(&s.dir, &["--settings-get", "capture.studio_profile"])["value"],
        "Baseline-Fit"
    );
    assert_eq!(
        cli_json(&s.dir, &["--settings-get", "video.scaling_mode"])["value"],
        "fit"
    );
    let cap_settings_after_fail =
        fs::read_to_string(s.dir.join("capture-settings")).expect("capture-settings rolled back");
    assert!(cap_settings_after_fail.contains("cap.adv.scaling_mode=fit"));
    assert!(!cap_settings_after_fail.contains("cap.adv.scaling_mode=upscale"));

    // 6. Apply with overwrite=true and a real playable source succeeds, atomically replaces output,
    // persists scaling_mode="upscale", and leaves zero staging files behind.
    let ok_apply = profile_op(
        &s.dir,
        json!({
            "action": "apply",
            "profile": "Candidate-Upscale",
            "target": "all",
            "source": real_source.to_string_lossy(),
            "output": existing_output.to_string_lossy(),
            "overwrite": true
        }),
    );
    assert_eq!(
        ok_apply["applied_settings"]["video.scaling_mode"],
        "upscale"
    );
    assert_eq!(ok_apply["execution"]["frames_encoded"], 5);
    assert_eq!(ok_apply["execution"]["width"], 128);
    assert_eq!(ok_apply["execution"]["height"], 96);
    assert_eq!(
        cli_json(&s.dir, &["--settings-get", "video.scaling_mode"])["value"],
        "upscale"
    );
    let cap_settings_ok =
        fs::read_to_string(s.dir.join("capture-settings")).expect("capture-settings updated");
    assert!(cap_settings_ok.contains("cap.basic.scaling_mode=upscale"));
    assert!(cap_settings_ok.contains("cap.adv.scaling_mode=upscale"));

    let tracks = mp4::read_tracks(&existing_output).expect("replaced output is a valid MP4");
    let vtrack = tracks.iter().find(|t| t.is_video()).expect("video track");
    assert_eq!(vtrack.width, 128);
    assert_eq!(vtrack.height, 96);
    for entry in fs::read_dir(&s.dir).unwrap() {
        let name = entry.unwrap().file_name().to_string_lossy().into_owned();
        assert!(
            !name.contains(".tmp."),
            "no staging temp file may remain after atomic publish: {name}"
        );
    }
}

/// Author a 96x64 H.264 MP4 with left 16px RED, center 64px GREEN, right 16px BLUE bands.
fn author_color_banded_mp4(path: &Path) {
    let width = 96usize;
    let height = 64usize;
    let topo = ComputeTopology::discover(MemoryPolicy::Standard, true);
    let cfg = H264EncoderConfig {
        rate_control: RateControlMode::Cqp { qp: 14 },
        keyframe_interval: 4,
        use_cabac: false,
        ..H264EncoderConfig::new(width, height, 30, 3_000)
    };
    let mut enc = RealH264Encoder::with_config(cfg);
    let mut writer = Mp4Writer::create(
        path,
        width as u32,
        height as u32,
        30,
        &MediaTags::default(),
        &[],
    )
    .expect("create Mp4Writer");
    writer.set_video_config(enc.avcc_record());
    let mut rgb = vec![0u8; width * height * 3];
    for r in 0..height {
        for c in 0..width {
            let p = (r * width + c) * 3;
            if c < 16 {
                rgb[p] = 240;
                rgb[p + 1] = 16;
                rgb[p + 2] = 16;
            } else if c < 80 {
                rgb[p] = 16;
                rgb[p + 1] = 240;
                rgb[p + 2] = 16;
            } else {
                rgb[p] = 16;
                rgb[p + 1] = 16;
                rgb[p + 2] = 240;
            }
        }
    }
    let (y, u, v) = color::rgb24_to_yuv420p(&rgb, width, height).unwrap();
    for i in 0..3u64 {
        let (coded, _) = enc.encode_yuv420p(&topo, &y, &u, &v, i * 33_333, i == 0);
        writer
            .write_video_sample(&coded.avcc_sample, coded.keyframe)
            .unwrap();
    }
    writer.finish().unwrap();
}

fn decode_first_mp4_rgb_frame(path: &Path) -> (usize, usize, Vec<u8>) {
    let tracks = mp4::read_tracks(path).expect("read MP4 tracks");
    let vtrack = tracks.iter().find(|t| t.is_video()).expect("video track");
    let mut file = fs::File::open(path).unwrap();
    let sample = mp4::read_sample(&mut file, vtrack, 0).unwrap();
    let mut dec = BaselineH264Decoder::from_avcc(&vtrack.avcc_record).unwrap();
    let frame = dec.decode_avcc_sample(&sample).unwrap();
    let rgb =
        color::yuv420p_to_rgb24(&frame.y, &frame.u, &frame.v, frame.width, frame.height).unwrap();
    (frame.width, frame.height, rgb)
}

#[test]
fn cli_audit_regressions_defaults_fill_accelerators_and_mkv_audio_preservation() {
    let s = Scratch::new("audit-regressions");

    // 1. Registered profile defaults in SettingsRegistry MUST control profile creation via CLI.
    for pair in [
        "custom_capture_profiles.default_container=mkv",
        "custom_capture_profiles.default_video_codec=ffv1",
        "custom_capture_profiles.default_audio_codec=flac",
        "custom_capture_profiles.default_scaling_mode=upscale",
        "custom_capture_profiles.default_scaling_filter=bicubic",
    ] {
        let out = run_raw(&s.dir, &["--settings-set", pair]);
        assert!(
            out.status.success(),
            "settings-set {pair} failed: {}",
            String::from_utf8_lossy(&out.stderr)
        );
    }
    let from_defaults = profile_op(
        &s.dir,
        json!({
            "action": "create",
            "name": "CLI-From-Defaults"
        }),
    );
    assert_eq!(from_defaults["profile"]["container"], "mkv");
    assert_eq!(from_defaults["profile"]["video"]["codec"], "ffv1");
    assert_eq!(from_defaults["profile"]["audio"]["codec"], "flac");
    assert_eq!(from_defaults["profile"]["video"]["scaling_mode"], "upscale");
    assert_eq!(
        from_defaults["profile"]["video"]["scaling_filter"],
        "bicubic"
    );

    // 2. Fill scaling mode preserves aspect ratio and center-crops (distinct from stretch).
    let banded_src = s.dir.join("banded-96x64.mp4");
    let fill_out = s.dir.join("fill-64x64.mp4");
    let stretch_out = s.dir.join("stretch-64x64.mp4");
    author_color_banded_mp4(&banded_src);

    profile_op(
        &s.dir,
        json!({
            "action": "create",
            "name": "Fill-64x64",
            "container": "mp4",
            "video_codec": "h264",
            "audio_codec": "aac",
            "rate_control": "cqp",
            "quality": 14,
            "width": 64,
            "height": 64,
            "scaling_mode": "fill",
            "scaling_filter": "lanczos"
        }),
    );
    profile_op(
        &s.dir,
        json!({
            "action": "create",
            "name": "Stretch-64x64",
            "container": "mp4",
            "video_codec": "h264",
            "audio_codec": "aac",
            "rate_control": "cqp",
            "quality": 14,
            "width": 64,
            "height": 64,
            "scaling_mode": "stretch",
            "scaling_filter": "lanczos"
        }),
    );

    let fill_res = profile_op(
        &s.dir,
        json!({
            "action": "record",
            "profile": "Fill-64x64",
            "target": "studio",
            "source": banded_src.to_string_lossy(),
            "output": fill_out.to_string_lossy()
        }),
    );
    assert_eq!(fill_res["scale_plan"]["scaled_width"], 96);
    assert_eq!(fill_res["scale_plan"]["scaled_height"], 64);
    assert_eq!(fill_res["scale_plan"]["crop_x"], 16);
    assert_eq!(fill_res["scale_plan"]["preserves_aspect_ratio"], true);
    // Verify accelerator policy and measured compute receipt are truthfully reported (not hardcoded false).
    assert_eq!(fill_res["compute"]["accelerators_enabled"], true);
    assert!(fill_res["compute"]["bytes_processed"].as_u64().unwrap() > 0);
    assert!(
        fill_res["compute"]["resident_ceiling_bytes"]
            .as_u64()
            .unwrap()
            > 0
    );
    assert!(fill_res["compute"]["batch_frames"].as_u64().unwrap() >= 1);

    let stretch_res = profile_op(
        &s.dir,
        json!({
            "action": "record",
            "profile": "Stretch-64x64",
            "target": "studio",
            "source": banded_src.to_string_lossy(),
            "output": stretch_out.to_string_lossy()
        }),
    );
    assert_eq!(stretch_res["scale_plan"]["crop_x"], 0);
    assert_eq!(stretch_res["scale_plan"]["preserves_aspect_ratio"], false);

    let (fw, fh, fill_rgb) = decode_first_mp4_rgb_frame(&fill_out);
    assert_eq!((fw, fh), (64, 64));
    let fill_left = &fill_rgb[(32 * fw + 3) * 3..(32 * fw + 3) * 3 + 3];
    let fill_right = &fill_rgb[(32 * fw + 60) * 3..(32 * fw + 60) * 3 + 3];
    assert!(
        fill_left[1] > fill_left[0] + 60 && fill_left[1] > fill_left[2] + 60,
        "fill mode must crop red left strip leaving green at left edge, got RGB {fill_left:?}"
    );
    assert!(
        fill_right[1] > fill_right[0] + 60 && fill_right[1] > fill_right[2] + 60,
        "fill mode must crop blue right strip leaving green at right edge, got RGB {fill_right:?}"
    );

    let (sw, sh, stretch_rgb) = decode_first_mp4_rgb_frame(&stretch_out);
    assert_eq!((sw, sh), (64, 64));
    let stretch_left = &stretch_rgb[(32 * sw + 3) * 3..(32 * sw + 3) * 3 + 3];
    let stretch_right = &stretch_rgb[(32 * sw + 60) * 3..(32 * sw + 60) * 3 + 3];
    assert!(
        stretch_left[0] > stretch_left[1] + 40,
        "stretch mode must squash red left strip into left edge, got RGB {stretch_left:?}"
    );
    assert!(
        stretch_right[2] > stretch_right[1] + 40,
        "stretch mode must squash blue right strip into right edge, got RGB {stretch_right:?}"
    );

    // Explicit --accelerator cpu override must be truthfully reported in compute telemetry.
    let cpu_out = s.dir.join("cpu-forced.mp4");
    let cpu_req = json!({
        "action": "record",
        "profile": "Fill-64x64",
        "target": "studio",
        "source": banded_src.to_string_lossy(),
        "output": cpu_out.to_string_lossy()
    });
    let cpu_res = cli_json(
        &s.dir,
        &[
            "--accelerator",
            "cpu",
            "--custom-capture-profiles",
            &cpu_req.to_string(),
        ],
    );
    assert_eq!(cpu_res["compute"]["accelerators_enabled"], false);
    assert_eq!(cpu_res["compute"]["fallback_used"], true);

    // 3. Real-media MKV (FFV1 + FLAC) input preserves BOTH video and audio through CLI record!
    let mp4_seed = s.dir.join("audio-seed.mp4");
    let mkv_source = s.dir.join("source-ffv1-flac.mkv");
    let mp4_from_mkv = s.dir.join("recorded-from-mkv.mp4");
    author_real_media_mp4(&mp4_seed, 64, 48, 5);

    // Record MKV (FFV1 + FLAC) using CLI-From-Defaults (override dimensions to 64x48 source).
    profile_op(
        &s.dir,
        json!({
            "action": "update",
            "profile": "CLI-From-Defaults",
            "width": 64,
            "height": 48,
            "scaling_mode": "source"
        }),
    );
    let mkv_created = profile_op(
        &s.dir,
        json!({
            "action": "record",
            "profile": "CLI-From-Defaults",
            "target": "studio",
            "source": mp4_seed.to_string_lossy(),
            "output": mkv_source.to_string_lossy()
        }),
    );
    assert_eq!(mkv_created["container"], "mkv");
    assert_eq!(mkv_created["video_codec"], "ffv1");
    assert_eq!(mkv_created["audio_present"], true);

    // Now feed that real FFV1+FLAC MKV as input into a standard MP4/H.264/AAC profile!
    let mkv_ingested = profile_op(
        &s.dir,
        json!({
            "action": "record",
            "profile": "Fill-64x64",
            "target": "studio",
            "source": mkv_source.to_string_lossy(),
            "output": mp4_from_mkv.to_string_lossy()
        }),
    );
    assert_eq!(mkv_ingested["frames_encoded"], 5);
    assert_eq!(mkv_ingested["audio_present"], true);
    assert!(mkv_ingested["audio_samples_encoded"].as_u64().unwrap() > 0);
    let out_tracks = mp4::read_tracks(&mp4_from_mkv).expect("parse MP4 recorded from MKV");
    assert!(out_tracks
        .iter()
        .any(|t| t.is_video() && t.sizes.len() == 5));
    assert!(
        out_tracks
            .iter()
            .any(|t| !t.is_video() && !t.sizes.is_empty()),
        "recording from MKV source must preserve non-empty audio track"
    );

    // 4. Standard memory budget ceiling is enforced end-to-end via CLI; YOLO lifts the software ceiling;
    // unrelated workflows (--memory-budget-status) remain completely healthy after scoped refusal.
    assert!(
        run_raw(&s.dir, &["--settings-set", "memory_budget.mode=standard"])
            .status
            .success()
    );
    assert!(run_raw(
        &s.dir,
        &["--settings-set", "memory_budget.ceiling_bytes=32768"]
    )
    .status
    .success());
    let budget_fail_out = s.dir.join("budget-refused.mp4");
    let budget_err = profile_op_err(
        &s.dir,
        json!({
            "action": "record",
            "profile": "Fill-64x64",
            "target": "studio",
            "source": banded_src.to_string_lossy(),
            "output": budget_fail_out.to_string_lossy(),
            "resource_mode": "standard"
        }),
    );
    assert!(
        budget_err.contains("resident memory ceiling") || budget_err.contains("memory budget"),
        "expected Standard R16 resident ceiling refusal via CLI, got: {budget_err}"
    );
    assert!(!budget_fail_out.exists());

    // Unrelated workflow succeeds immediately after the scoped failure.
    let mb_status = cli_json(&s.dir, &["--memory-budget-status"]);
    assert!(
        mb_status.is_object(),
        "unrelated --memory-budget-status must succeed: {mb_status}"
    );

    // Explicit YOLO mode lifts the software ceiling cap and completes cleanly.
    let yolo_out = s.dir.join("budget-yolo.mp4");
    let yolo_res = profile_op(
        &s.dir,
        json!({
            "action": "record",
            "profile": "Fill-64x64",
            "target": "studio",
            "source": banded_src.to_string_lossy(),
            "output": yolo_out.to_string_lossy(),
            "resource_mode": "yolo"
        }),
    );
    assert_eq!(yolo_res["resource_mode"], "yolo");
    assert_eq!(yolo_res["frames_encoded"], 3);
    assert!(yolo_out.is_file());
}

#[test]
fn cli_and_rpc_runtime_queue_io_network_options_uncapped_and_scoped_failure() {
    let s = Scratch::new("runtime-queue-io-network");
    let source = s.dir.join("real-36f.mp4");
    author_real_media_mp4(&source, 64, 48, 36);

    // Create a local profile used across CLI and served RPC checks.
    profile_op(
        &s.dir,
        json!({
            "action": "create",
            "name": "Runtime-Tune-Profile",
            "container": "mp4",
            "video_codec": "h264",
            "audio_codec": "aac",
            "rate_control": "cbr",
            "bitrate_kbps": 2000,
            "width": 64,
            "height": 48,
            "scaling_mode": "source",
            "fps_num": 30000,
            "fps_den": 1001,
            "stream_protocol": "rtmp"
        }),
    );

    // 1. CLI YOLO mode lifts the former 32-frame cap and processes all 36 frames in one batch.
    let cli_yolo_out = s.dir.join("cli-yolo-36f.mp4");
    let cli_yolo = profile_op(
        &s.dir,
        json!({
            "action": "record",
            "profile": "Runtime-Tune-Profile",
            "target": "studio",
            "source": source.to_string_lossy(),
            "output": cli_yolo_out.to_string_lossy(),
            "resource_mode": "yolo"
        }),
    );
    assert_eq!(cli_yolo["frames_encoded"], 36);
    assert_eq!(cli_yolo["compute"]["batch_frames"], 36);
    assert!(cli_yolo_out.is_file());
    let yolo_tracks = mp4::read_tracks(&cli_yolo_out).expect("parse YOLO MP4 output");
    assert!(yolo_tracks
        .iter()
        .any(|t| t.is_video() && t.sizes.len() == 36));

    // 2. CLI Standard mode honors explicit batch_frames (>16), audio_packet_batch (>32),
    // and digest_buffer_bytes without artificial caps.
    let cli_std_out = s.dir.join("cli-std-explicit.mp4");
    let cli_std = profile_op(
        &s.dir,
        json!({
            "action": "record",
            "profile": "Runtime-Tune-Profile",
            "target": "studio",
            "source": source.to_string_lossy(),
            "output": cli_std_out.to_string_lossy(),
            "resource_mode": "standard",
            "workers": 2,
            "batch_frames": 24,
            "audio_packet_batch": 64,
            "digest_buffer_bytes": 4096
        }),
    );
    assert_eq!(cli_std["frames_encoded"], 36);
    assert_eq!(cli_std["compute"]["batch_frames"], 24);
    assert_eq!(cli_std["compute"]["audio_packet_batch"], 64);
    assert_eq!(cli_std["compute"]["digest_buffer_bytes"], 4096);
    assert!(cli_std_out.is_file());

    // 3. SettingsRegistry defaults via --settings-set govern CLI runs when request omits them.
    for kv in [
        "custom_capture_profiles.batch_frames=20",
        "custom_capture_profiles.audio_packet_batch=48",
        "custom_capture_profiles.stream_connect_timeout_ms=250",
        "custom_capture_profiles.digest_buffer_bytes=8192",
    ] {
        let out = run_raw(&s.dir, &["--settings-set", kv]);
        assert!(
            out.status.success(),
            "--settings-set {kv} failed: {}",
            String::from_utf8_lossy(&out.stderr)
        );
    }
    let cli_reg_out = s.dir.join("cli-from-settings.mp4");
    let cli_reg = profile_op(
        &s.dir,
        json!({
            "action": "record",
            "profile": "Runtime-Tune-Profile",
            "target": "studio",
            "source": source.to_string_lossy(),
            "output": cli_reg_out.to_string_lossy(),
            "resource_mode": "standard"
        }),
    );
    assert_eq!(cli_reg["compute"]["batch_frames"], 20);
    assert_eq!(cli_reg["compute"]["audio_packet_batch"], 48);
    assert_eq!(cli_reg["compute"]["stream_connect_timeout_ms"], 250);
    assert_eq!(cli_reg["compute"]["digest_buffer_bytes"], 8192);

    // 4. Served --serve RPC: verify uncapped tool schema, scoped failure isolation,
    // runtime stream_connect_timeout_ms against a stalled loopback socket, and ordinary success.
    let node = ServedNode::start(&s.dir);
    let _ = node.rpc(
        "initialize",
        json!({
            "protocolVersion": "2024-11-05",
            "capabilities": {},
            "clientInfo": { "name": "test-client", "version": "1.0" }
        }),
    );
    let tools = node.rpc("tools/list", json!({}));
    let ccp_tool = tools["tools"]
        .as_array()
        .expect("tools array")
        .iter()
        .find(|t| t["name"] == "custom_capture_profiles")
        .expect("custom_capture_profiles tool registered");
    let props = &ccp_tool["inputSchema"]["properties"];
    // quality and bframes carry no schema ceiling either: the per-codec
    // quantizer range is enforced at runtime with a standard citation.
    for key in [
        "batch_frames",
        "audio_packet_batch",
        "stream_connect_timeout_ms",
        "digest_buffer_bytes",
        "quality",
        "bframes",
    ] {
        assert!(props[key].is_object(), "RPC schema missing property {key}");
        assert!(
            props[key].get("maximum").is_none(),
            "RPC schema property {key} must not have an artificial maximum ceiling"
        );
    }

    // Scoped failure via RPC: zero stream_connect_timeout_ms is rejected without hurting the server.
    let bad_rpc = node.call_tool(
        "custom_capture_profiles",
        json!({
            "action": "record",
            "profile": "Runtime-Tune-Profile",
            "target": "studio",
            "source": source.to_string_lossy(),
            "output": s.dir.join("rpc-bad.mp4").to_string_lossy(),
            "stream_connect_timeout_ms": 0
        }),
    );
    assert_eq!(
        bad_rpc["isError"], true,
        "expected scoped RPC error: {bad_rpc}"
    );

    // Stalled loopback socket proves runtime stream_connect_timeout_ms=150ms overrides 5s default.
    let stall_listener = TcpListener::bind("127.0.0.1:0").expect("bind silent listener");
    let stall_port = stall_listener.local_addr().unwrap().port();
    let stop_flag = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
    let stop_srv = std::sync::Arc::clone(&stop_flag);
    let srv_handle = thread::spawn(move || {
        if let Ok((_sock, _)) = stall_listener.accept() {
            while !stop_srv.load(Ordering::Acquire) {
                thread::sleep(Duration::from_millis(20));
            }
        }
    });
    let timeout_rpc = node.call_tool(
        "custom_capture_profiles",
        json!({
            "action": "record",
            "profile": "Runtime-Tune-Profile",
            "target": "streaming",
            "endpoint": format!("rtmp://127.0.0.1:{stall_port}/live/stall"),
            "source": source.to_string_lossy(),
            "stream_connect_timeout_ms": 150
        }),
    );
    stop_flag.store(true, Ordering::Release);
    let _ = srv_handle.join();
    assert_eq!(
        timeout_rpc["isError"], true,
        "stalled loopback stream must return scoped RPC error: {timeout_rpc}"
    );
    let timeout_text = timeout_rpc["content"][0]["text"]
        .as_str()
        .unwrap_or_default();
    assert!(
        timeout_text.contains("connect timeout 150 ms"),
        "expected configured 150 ms connect timeout in scoped RPC error, got: {timeout_text}"
    );

    // Subsequent ordinary RPC record on real media succeeds with uncapped runtime options.
    let rpc_ok_out = s.dir.join("rpc-ok-36f.mp4");
    let ok_rpc = node.call_tool(
        "custom_capture_profiles",
        json!({
            "action": "record",
            "profile": "Runtime-Tune-Profile",
            "target": "studio",
            "source": source.to_string_lossy(),
            "output": rpc_ok_out.to_string_lossy(),
            "resource_mode": "yolo",
            "batch_frames": 36,
            "audio_packet_batch": 64,
            "digest_buffer_bytes": 16384
        }),
    );
    assert_ne!(
        ok_rpc["isError"], true,
        "subsequent RPC record must succeed: {ok_rpc}"
    );
    let rpc_body: Value = serde_json::from_str(
        ok_rpc["content"][0]["text"]
            .as_str()
            .expect("RPC text content"),
    )
    .expect("parse RPC record JSON");
    assert_eq!(rpc_body["frames_encoded"], 36);
    assert_eq!(rpc_body["compute"]["batch_frames"], 36);
    assert_eq!(rpc_body["compute"]["audio_packet_batch"], 64);
    assert_eq!(rpc_body["compute"]["digest_buffer_bytes"], 16384);
    assert!(rpc_ok_out.is_file());
}

#[test]
fn uncapped_profile_names_and_per_codec_quality_scoped_failures() {
    let s = Scratch::new("uncapped-limits");

    // 1. Profile names longer than the removed 80-character ceiling create,
    //    list, and update intact.
    let long_name = format!("Uncapped-{}", "L".repeat(120));
    let created = profile_op(
        &s.dir,
        json!({ "action": "create", "name": long_name, "container": "mkv" }),
    );
    assert_eq!(created["action"], "create");
    assert_eq!(created["name"], long_name);
    let listed = profile_op(&s.dir, json!({ "action": "list" }));
    assert!(
        listed["profiles"]
            .as_array()
            .expect("profiles array")
            .iter()
            .any(|p| p["name"] == long_name),
        "long-named profile must be listed: {listed}"
    );

    // 2. H.264 quality 52 is a scoped failure citing ITU-T H.264 clause 7.4.1.
    let err = profile_op_err(
        &s.dir,
        json!({ "action": "update", "profile": long_name, "quality": 52 }),
    );
    assert!(err.contains("ITU-T H.264 clause 7.4.1"), "{err}");
    assert!(err.contains("got 52"), "{err}");

    // 3. The standard maximum (51) is accepted.
    let ok = profile_op(
        &s.dir,
        json!({ "action": "update", "profile": long_name, "quality": 51 }),
    );
    assert_eq!(ok["action"], "update");
    assert_eq!(ok["profile"]["video"]["quality"], 51);

    // 4. HEVC quality 52 is a scoped failure citing ITU-T H.265.
    let hevc = profile_op(
        &s.dir,
        json!({
            "action": "create",
            "name": "Uncapped-HEVC-Quality",
            "container": "mkv",
            "video_codec": "hevc"
        }),
    );
    assert_eq!(hevc["profile"]["video"]["codec"], "hevc");
    let err = profile_op_err(
        &s.dir,
        json!({ "action": "update", "profile": "Uncapped-HEVC-Quality", "quality": 52 }),
    );
    assert!(err.contains("ITU-T H.265 clause 8.6"), "{err}");

    // 5. AV1 accepts quality above the removed 51 ceiling (8-bit base_q_idx).
    let av1 = profile_op(
        &s.dir,
        json!({
            "action": "create",
            "name": "Uncapped-AV1-Quality",
            "container": "mkv",
            "video_codec": "av1",
            "quality": 200
        }),
    );
    assert_eq!(av1["profile"]["video"]["quality"], 200);

    // 6. B-frames above the removed cap of 8 are accepted.
    let bf = profile_op(
        &s.dir,
        json!({ "action": "update", "profile": long_name, "bframes": 16 }),
    );
    assert_eq!(bf["profile"]["video"]["bframes"], 16);

    // 7. Applying bframes > 8 persists through runtime settings (studio.json)
    //    and capture settings (capture-settings) without clamping to 8.
    let applied = profile_op(
        &s.dir,
        json!({
            "action": "apply",
            "profile": long_name,
            "target": "all"
        }),
    );
    assert_eq!(applied["applied_settings"]["output.bframes"], 16);
    assert_eq!(
        cli_json(&s.dir, &["--settings-get", "output.bframes"])["value"],
        16
    );
    let capture_settings =
        fs::read_to_string(s.dir.join("capture-settings")).expect("read capture-settings");
    assert!(
        capture_settings.contains("cap.basic.bframes=16"),
        "{capture_settings}"
    );
    assert!(
        capture_settings.contains("cap.adv.bframes=16"),
        "{capture_settings}"
    );
}

/// Author a real VFR H.264 MP4 fixture at 90 kHz timescale with explicit per-sample durations.
fn author_vfr_media_mp4(path: &Path, width: usize, height: usize, durations_90k: &[u32]) {
    let topo = ComputeTopology::discover(MemoryPolicy::Standard, false);
    let cfg = H264EncoderConfig {
        rate_control: RateControlMode::Cqp { qp: 20 },
        keyframe_interval: 1,
        use_cabac: false,
        ..H264EncoderConfig::new(width, height, 30, 1_500)
    };
    let mut enc = RealH264Encoder::with_config(cfg);
    let mut writer = Mp4Writer::create(
        path,
        width as u32,
        height as u32,
        30,
        &MediaTags::default(),
        &[],
    )
    .expect("create VFR Mp4Writer");
    writer.set_picture_rate(90_000, 1).unwrap();
    writer.set_video_config(enc.avcc_record());
    let mut pts_ticks = 0u64;
    for (i, &dur) in durations_90k.iter().enumerate() {
        let mut y = vec![0u8; width * height];
        for r in 0..height {
            for c in 0..width {
                y[r * width + c] =
                    ((40 + (c * 140 / width) + (r * 40 / height) + i * 25) % 235) as u8;
            }
        }
        let uv = vec![128u8; (width / 2) * (height / 2)];
        let pts_us = (pts_ticks * 1_000_000) / 90_000;
        let (coded, _) = enc.encode_yuv420p(&topo, &y, &uv, &uv, pts_us, i == 0);
        writer
            .write_video_sample(&coded.avcc_sample, coded.keyframe)
            .expect("write VFR video sample");
        pts_ticks += u64::from(dur);
    }
    writer.set_video_durations(durations_90k).unwrap();
    writer.finish().expect("finish VFR Mp4Writer");
}

#[test]
fn vfr_timing_preserved_end_to_end_local_and_rtmp_streaming() {
    let s = Scratch::new("vfr-e2e");
    let source = s.dir.join("vfr-source.mp4");
    // Variable 90 kHz durations: ~16.7ms, 60ms, 20ms, 100ms, 45ms.
    let durations_90k = [1_500u32, 5_400, 1_800, 9_000, 4_050];
    author_vfr_media_mp4(&source, 64, 48, &durations_90k);

    // 1. Local VFR MP4 recording via CLI preserves exact variable stts durations.
    profile_op(
        &s.dir,
        json!({
            "action": "create",
            "name": "E2E-VFR-Local",
            "container": "mp4",
            "video_codec": "h264",
            "audio_codec": "aac",
            "rate_control": "vbr",
            "bitrate_kbps": 1500,
            "width": 64,
            "height": 48,
            "scaling_mode": "source",
            "frame_timing": "vfr",
            "targets": ["studio", "streaming"]
        }),
    );
    let out_vfr_mp4 = s.dir.join("e2e-vfr.mp4");
    let rec = profile_op(
        &s.dir,
        json!({
            "action": "record",
            "profile": "E2E-VFR-Local",
            "target": "studio",
            "source": source.to_string_lossy(),
            "output": out_vfr_mp4.to_string_lossy()
        }),
    );
    assert_eq!(rec["cfr"], false);
    assert_eq!(rec["frames_encoded"], durations_90k.len() as u64);
    let out_tracks = mp4::read_tracks(&out_vfr_mp4).expect("read VFR output MP4");
    let vtrack = out_tracks
        .iter()
        .find(|t| t.is_video())
        .expect("video track");
    assert_eq!(vtrack.timescale, 90_000);
    assert_eq!(
        vtrack.sample_durations, durations_90k,
        "E2E VFR MP4 must preserve variable source durations"
    );

    // 2. Local VFR MKV recording via CLI preserves non-uniform timestamps (including <33 ms).
    profile_op(
        &s.dir,
        json!({
            "action": "create",
            "name": "E2E-VFR-MKV",
            "container": "mkv",
            "video_codec": "h264",
            "audio_codec": "aac",
            "width": 64,
            "height": 48,
            "scaling_mode": "source",
            "frame_timing": "vfr",
            "targets": ["studio"]
        }),
    );
    let out_vfr_mkv = s.dir.join("e2e-vfr.mkv");
    profile_op(
        &s.dir,
        json!({
            "action": "record",
            "profile": "E2E-VFR-MKV",
            "target": "studio",
            "source": source.to_string_lossy(),
            "output": out_vfr_mkv.to_string_lossy()
        }),
    );
    let mkv_idx = mkv::index_mkv_media(&out_vfr_mkv).expect("index VFR MKV");
    let vnum = mkv_idx
        .tracks
        .iter()
        .find(|t| t.track_type == 1)
        .expect("MKV video track")
        .track_number;
    let mkv_pts: Vec<u64> = mkv_idx
        .blocks
        .iter()
        .filter(|b| b.track_number == vnum)
        .map(|b| b.pts_ms)
        .collect();
    assert_eq!(mkv_pts, vec![0, 16, 76, 96, 196]);

    // 3. Live RTMP VFR streaming transmits variable video packet timestamps to a real peer.
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind RTMP VFR listener");
    let port = listener.local_addr().unwrap().port();
    let srv = thread::spawn(move || {
        fn amf0_str(s: &str) -> Vec<u8> {
            let mut v = vec![0x02];
            v.extend_from_slice(&(s.len() as u16).to_be_bytes());
            v.extend_from_slice(s.as_bytes());
            v
        }
        fn amf0_num(n: f64) -> Vec<u8> {
            let mut v = vec![0x00];
            v.extend_from_slice(&n.to_be_bytes());
            v
        }
        fn amf0_obj(props: &[(&str, Vec<u8>)]) -> Vec<u8> {
            let mut v = vec![0x03];
            for (k, val) in props {
                v.extend_from_slice(&(k.len() as u16).to_be_bytes());
                v.extend_from_slice(k.as_bytes());
                v.extend_from_slice(val);
            }
            v.extend_from_slice(&[0x00, 0x00, 0x09]);
            v
        }
        fn chunk_msg(
            csid: u8,
            msg_type: u8,
            stream_id: u32,
            chunk_size: usize,
            payload: &[u8],
        ) -> Vec<u8> {
            let mut out = Vec::new();
            let mut offset = 0usize;
            while offset < payload.len() || (offset == 0 && payload.is_empty()) {
                if offset == 0 {
                    out.push(csid & 0x3F);
                    out.extend_from_slice(&[0, 0, 0]);
                    let len = payload.len() as u32;
                    out.push(((len >> 16) & 0xFF) as u8);
                    out.push(((len >> 8) & 0xFF) as u8);
                    out.push((len & 0xFF) as u8);
                    out.push(msg_type);
                    out.extend_from_slice(&stream_id.to_le_bytes());
                } else {
                    out.push(0xC0 | (csid & 0x3F));
                }
                let take = (payload.len() - offset).min(chunk_size);
                out.extend_from_slice(&payload[offset..offset + take]);
                offset += take;
                if payload.is_empty() {
                    break;
                }
            }
            out
        }
        // Track (msg_len, msg_type, last_abs_ts, last_delta) per chunk stream ID.
        fn read_rtmp_msg_timed(
            stream: &mut TcpStream,
            chunk_size: usize,
            prev: &mut HashMap<u32, (u32, u8, u32, u32)>,
        ) -> std::io::Result<(u8, u32, Vec<u8>)> {
            let mut assembled: Option<(u32, u8, u32, Vec<u8>)> = None;
            loop {
                let mut b0 = [0u8; 1];
                stream.read_exact(&mut b0)?;
                let fmt = (b0[0] >> 6) & 0x03;
                let mut csid = u32::from(b0[0] & 0x3F);
                if csid == 0 {
                    let mut b1 = [0u8; 1];
                    stream.read_exact(&mut b1)?;
                    csid = 64 + u32::from(b1[0]);
                } else if csid == 1 {
                    let mut b2 = [0u8; 2];
                    stream.read_exact(&mut b2)?;
                    csid = 64 + u32::from(b2[0]) + 256 * u32::from(b2[1]);
                }
                let prev_entry = *prev.get(&csid).unwrap_or(&(0, 0, 0, 0));
                let (msg_len, msg_type, msg_ts, delta) = match fmt {
                    0 => {
                        let mut h = [0u8; 11];
                        stream.read_exact(&mut h)?;
                        let mut ts = ((h[0] as u32) << 16) | ((h[1] as u32) << 8) | (h[2] as u32);
                        let len = ((h[3] as u32) << 16) | ((h[4] as u32) << 8) | (h[5] as u32);
                        let ty = h[6];
                        if ts == 0xFF_FFFF {
                            let mut ext = [0u8; 4];
                            stream.read_exact(&mut ext)?;
                            ts = u32::from_be_bytes(ext);
                        }
                        (len, ty, ts, 0)
                    }
                    1 => {
                        let mut h = [0u8; 7];
                        stream.read_exact(&mut h)?;
                        let mut d = ((h[0] as u32) << 16) | ((h[1] as u32) << 8) | (h[2] as u32);
                        let len = ((h[3] as u32) << 16) | ((h[4] as u32) << 8) | (h[5] as u32);
                        let ty = h[6];
                        if d == 0xFF_FFFF {
                            let mut ext = [0u8; 4];
                            stream.read_exact(&mut ext)?;
                            d = u32::from_be_bytes(ext);
                        }
                        (len, ty, prev_entry.2.wrapping_add(d), d)
                    }
                    2 => {
                        let mut h = [0u8; 3];
                        stream.read_exact(&mut h)?;
                        let mut d = ((h[0] as u32) << 16) | ((h[1] as u32) << 8) | (h[2] as u32);
                        if d == 0xFF_FFFF {
                            let mut ext = [0u8; 4];
                            stream.read_exact(&mut ext)?;
                            d = u32::from_be_bytes(ext);
                        }
                        (prev_entry.0, prev_entry.1, prev_entry.2.wrapping_add(d), d)
                    }
                    _ => (
                        prev_entry.0,
                        prev_entry.1,
                        if assembled.is_none() {
                            prev_entry.2.wrapping_add(prev_entry.3)
                        } else {
                            prev_entry.2
                        },
                        prev_entry.3,
                    ),
                };
                if assembled.is_none() {
                    prev.insert(csid, (msg_len, msg_type, msg_ts, delta));
                }
                let state = assembled.get_or_insert_with(|| {
                    (
                        msg_len,
                        msg_type,
                        msg_ts,
                        Vec::with_capacity(msg_len as usize),
                    )
                });
                let rem = (state.0 as usize).saturating_sub(state.3.len());
                let take = rem.min(chunk_size);
                let mut part = vec![0u8; take];
                stream.read_exact(&mut part)?;
                state.3.extend_from_slice(&part);
                if state.3.len() >= state.0 as usize {
                    let (_, ty, ts, buf) = assembled.take().unwrap();
                    return Ok((ty, ts, buf));
                }
            }
        }

        let (mut stream, _) = listener.accept().expect("accept VFR RTMP client");
        stream
            .set_read_timeout(Some(Duration::from_secs(10)))
            .unwrap();
        let mut c0c1 = vec![0u8; 1 + 1536];
        stream.read_exact(&mut c0c1).unwrap();
        let s1 = vec![0x5Au8; 1536];
        let mut s0s1s2 = Vec::with_capacity(1 + 1536 + 1536);
        s0s1s2.push(3);
        s0s1s2.extend_from_slice(&s1);
        s0s1s2.extend_from_slice(&c0c1[1..]);
        stream.write_all(&s0s1s2).unwrap();
        let mut c2 = vec![0u8; 1536];
        stream.read_exact(&mut c2).unwrap();

        let mut in_chunk = 128usize;
        let out_chunk = 128usize;
        let mut prev = HashMap::new();
        let mut video_frame_ts = Vec::new();
        while let Ok((msg_type, ts, payload)) =
            read_rtmp_msg_timed(&mut stream, in_chunk, &mut prev)
        {
            match msg_type {
                1 if payload.len() >= 4 => {
                    in_chunk = u32::from_be_bytes([payload[0], payload[1], payload[2], payload[3]])
                        as usize;
                }
                20 => {
                    let name = if payload.len() >= 3 && payload[0] == 0x02 {
                        let n = u16::from_be_bytes([payload[1], payload[2]]) as usize;
                        String::from_utf8_lossy(&payload[3..(3 + n).min(payload.len())])
                            .into_owned()
                    } else {
                        String::new()
                    };
                    if name == "connect" {
                        let mut reply = amf0_str("_result");
                        reply.extend_from_slice(&amf0_num(1.0));
                        reply.extend_from_slice(&amf0_obj(&[("fmsVer", amf0_str("FMS/3,5"))]));
                        reply.extend_from_slice(&amf0_obj(&[(
                            "code",
                            amf0_str("NetConnection.Connect.Success"),
                        )]));
                        stream
                            .write_all(&chunk_msg(3, 20, 0, out_chunk, &reply))
                            .unwrap();
                    } else if name == "createStream" {
                        let mut reply = amf0_str("_result");
                        reply.extend_from_slice(&amf0_num(2.0));
                        reply.push(0x05);
                        reply.extend_from_slice(&amf0_num(7.0));
                        stream
                            .write_all(&chunk_msg(3, 20, 0, out_chunk, &reply))
                            .unwrap();
                    } else if name == "publish" {
                        let mut reply = amf0_str("onStatus");
                        reply.extend_from_slice(&amf0_num(0.0));
                        reply.push(0x05);
                        reply.extend_from_slice(&amf0_obj(&[
                            ("level", amf0_str("status")),
                            ("code", amf0_str("NetStream.Publish.Start")),
                        ]));
                        stream
                            .write_all(&chunk_msg(5, 20, 7, out_chunk, &reply))
                            .unwrap();
                    }
                }
                9 if payload.len() >= 2 && payload[1] == 1 => {
                    // AVC NALU video frame (exclude avc_pkt_type == 0 sequence header).
                    video_frame_ts.push(ts);
                }
                _ => {}
            }
        }
        video_frame_ts
    });

    let stream_rec = profile_op(
        &s.dir,
        json!({
            "action": "record",
            "profile": "E2E-VFR-Local",
            "target": "streaming",
            "stream_protocol": "rtmp",
            "endpoint": format!("rtmp://127.0.0.1:{port}/live/vfr"),
            "source": source.to_string_lossy()
        }),
    );
    assert_eq!(stream_rec["cfr"], false);
    assert_eq!(stream_rec["frames_encoded"], durations_90k.len() as u64);
    let rtmp_ts = srv.join().expect("join RTMP VFR server");
    assert_eq!(
        rtmp_ts,
        vec![0, 16, 76, 96, 196],
        "RTMP live streaming under VFR must transmit variable source timestamps"
    );
}

#[test]
fn delivery_presets_export_import_validate_and_bframes_save_bound_e2e() {
    let s = Scratch::new("delivery-presets-and-bframes");
    let source = s.dir.join("real-source.mp4");
    author_real_media_mp4(&source, 128, 96, 12);

    // 1. Saving output.bframes=255 succeeds, while 256 fails immediately at save time
    //    and leaves the previously saved value intact.
    let _ = cli_json(&s.dir, &["--settings-set", "output.bframes=255"]);
    assert_eq!(
        cli_json(&s.dir, &["--settings-get", "output.bframes"])["value"],
        255
    );
    let bad_bf = run_raw(&s.dir, &["--settings-set", "output.bframes=256"]);
    assert!(
        !bad_bf.status.success(),
        "output.bframes=256 must be rejected at save time"
    );
    assert_eq!(
        cli_json(&s.dir, &["--settings-get", "output.bframes"])["value"],
        255
    );

    // Saved custom_capture_profiles operation defaults also reject bframes > 255.
    let bad_default = run_raw(
        &s.dir,
        &[
            "--settings-set",
            r#"custom_capture_profiles={"bframes":256}"#,
        ],
    );
    assert!(
        !bad_default.status.success(),
        "custom_capture_profiles saved default bframes=256 must be rejected"
    );

    // 2. Validate built-in delivery preset with an override exceeding DVD limits:
    //    routes through PresetCatalog::apply_overrides -> DeliveryPreset::apply_field
    //    and delivery_presets::{estimate, compatibility}.
    let dvd_val = profile_op(
        &s.dir,
        json!({
            "action": "validate",
            "profile": "optical-dvd",
            "bitrate_kbps": 15000
        }),
    );
    assert_eq!(dvd_val["built_in"], true);
    assert_eq!(dvd_val["valid"], false);
    assert_eq!(dvd_val["delivery_compatibility"]["compatible"], false);
    assert!(
        dvd_val["delivery_estimate"]["total_bytes"]
            .as_u64()
            .unwrap()
            > 0
    );

    // 3. Export built-in delivery presets catalog (PresetCatalog::export_json),
    //    import one preset into a local capture profile (PresetCatalog::import_json),
    //    and record real media with the imported profile.
    let exported = s.dir.join("exports").join("presets.json");
    let exp = profile_op(
        &s.dir,
        json!({
            "action": "export",
            "profile": "delivery-presets",
            "path": exported.to_string_lossy()
        }),
    );
    assert_eq!(exp["format"], "disc-delivery-presets");
    assert!(exported.is_file());

    let imp = profile_op(
        &s.dir,
        json!({
            "action": "import",
            "path": exported.to_string_lossy(),
            "profile": "web-streaming",
            "new_name": "Imported-Web-Profile"
        }),
    );
    assert_eq!(imp["name"], "Imported-Web-Profile");
    assert_eq!(imp["profile"]["video"]["width"], 1920);
    assert_eq!(imp["profile"]["video"]["height"], 1080);

    // Update imported profile to compact dimensions for fast real-media recording.
    let _ = profile_op(
        &s.dir,
        json!({
            "action": "update",
            "profile": "Imported-Web-Profile",
            "width": 64,
            "height": 48,
            "bitrate_kbps": 1200
        }),
    );
    let rec_out = s.dir.join("imported-web-recorded.mp4");
    let rec = profile_op(
        &s.dir,
        json!({
            "action": "record",
            "profile": "Imported-Web-Profile",
            "target": "studio",
            "source": source.to_string_lossy(),
            "output": rec_out.to_string_lossy()
        }),
    );
    assert_eq!(rec["frames_encoded"], 12);
    assert_eq!(rec["width"], 64);
    assert_eq!(rec["height"], 48);
    assert!(rec_out.is_file());
}
