//! End-to-end tests for per-source audio balance, constant-power panning,
//! stereo/multichannel mono downmix, and positive/negative sync offsets
//! across CLI, served HTTP/WebSocket RPC, runtime settings, and live capture.

use serde_json::{json, Value};
use std::{
    fs,
    io::{BufRead, BufReader, Read, Write},
    net::{TcpListener, TcpStream},
    path::{Path, PathBuf},
    process::{Child, Command, Stdio},
    thread,
    time::{Duration, Instant},
};

struct ScratchDir {
    path: PathBuf,
}

impl ScratchDir {
    fn new(label: &str) -> Self {
        let path = std::env::temp_dir().join(format!(
            "capture-audio-balance-sync-{label}-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        fs::create_dir_all(&path).unwrap();
        Self { path }
    }
}

impl Drop for ScratchDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

fn bin(data_dir: &Path) -> Command {
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_disc-library"));
    cmd.env("DISC_LIBRARY_DATA", data_dir);
    cmd
}

/// Write a standard RIFF WAVE PCM 16-bit file with arbitrary channel count.
fn write_wav_i16(path: &Path, sample_rate: u32, channels: u16, samples: &[i16]) {
    let data_bytes = (samples.len() * 2) as u32;
    let byte_rate = sample_rate * u32::from(channels) * 2;
    let block_align = channels * 2;
    let mut out = Vec::with_capacity(44 + data_bytes as usize);
    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&(36 + data_bytes).to_le_bytes());
    out.extend_from_slice(b"WAVE");
    out.extend_from_slice(b"fmt ");
    out.extend_from_slice(&16u32.to_le_bytes());
    out.extend_from_slice(&1u16.to_le_bytes()); // PCM
    out.extend_from_slice(&channels.to_le_bytes());
    out.extend_from_slice(&sample_rate.to_le_bytes());
    out.extend_from_slice(&byte_rate.to_le_bytes());
    out.extend_from_slice(&block_align.to_le_bytes());
    out.extend_from_slice(&16u16.to_le_bytes());
    out.extend_from_slice(b"data");
    out.extend_from_slice(&data_bytes.to_le_bytes());
    for &s in samples {
        out.extend_from_slice(&s.to_le_bytes());
    }
    fs::write(path, out).unwrap();
}

/// Decode a RIFF WAVE PCM (16-bit, 24-bit, or 32-bit float) file into f64 samples.
fn read_wav_f64(path: &Path) -> (u32, u16, Vec<f64>) {
    let bytes = fs::read(path).unwrap();
    assert!(bytes.len() >= 44 && &bytes[0..4] == b"RIFF" && &bytes[8..12] == b"WAVE");
    let mut pos = 12usize;
    let mut format_tag = 0u16;
    let mut channels = 0u16;
    let mut sample_rate = 0u32;
    let mut bits_per_sample = 0u16;
    let mut data = Vec::new();
    while pos + 8 <= bytes.len() {
        let id = &bytes[pos..pos + 4];
        let size = u32::from_le_bytes(bytes[pos + 4..pos + 8].try_into().unwrap()) as usize;
        let body_start = pos + 8;
        let body_end = (body_start + size).min(bytes.len());
        let body = &bytes[body_start..body_end];
        if id == b"fmt " && body.len() >= 16 {
            format_tag = u16::from_le_bytes(body[0..2].try_into().unwrap());
            channels = u16::from_le_bytes(body[2..4].try_into().unwrap());
            sample_rate = u32::from_le_bytes(body[4..8].try_into().unwrap());
            bits_per_sample = u16::from_le_bytes(body[14..16].try_into().unwrap());
            if format_tag == 0xFFFE && body.len() >= 40 {
                format_tag = u16::from_le_bytes(body[24..26].try_into().unwrap());
            }
        } else if id == b"data" {
            match (format_tag, bits_per_sample) {
                (1, 16) => {
                    for chunk in body.chunks_exact(2) {
                        data.push(f64::from(i16::from_le_bytes([chunk[0], chunk[1]])) / 32768.0);
                    }
                }
                (1, 24) => {
                    for chunk in body.chunks_exact(3) {
                        let raw = ((i32::from(chunk[2] as i8)) << 16)
                            | (i32::from(chunk[1]) << 8)
                            | i32::from(chunk[0]);
                        data.push(f64::from(raw) / 8_388_608.0);
                    }
                }
                (3, 32) => {
                    for chunk in body.chunks_exact(4) {
                        data.push(f64::from(f32::from_le_bytes(chunk.try_into().unwrap())));
                    }
                }
                other => panic!("unsupported WAV format in test decode: {other:?}"),
            }
        }
        pos = body_end + (size & 1);
    }
    assert!(channels > 0 && sample_rate > 0 && !data.is_empty());
    (sample_rate, channels, data)
}

fn channel_rms(samples: &[f64], channels: usize, channel: usize) -> f64 {
    let frames = samples.len() / channels;
    let sum: f64 = (0..frames)
        .map(|f| {
            let v = samples[f * channels + channel];
            v * v
        })
        .sum();
    (sum / frames.max(1) as f64).sqrt()
}

fn peak_frame_index(samples: &[f64], channels: usize) -> usize {
    let frames = samples.len() / channels;
    let mut best_idx = 0usize;
    let mut best_mag = 0.0f64;
    for f in 0..frames {
        let mut mag = 0.0f64;
        for c in 0..channels {
            mag = mag.max(samples[f * channels + c].abs());
        }
        if mag > best_mag {
            best_mag = mag;
            best_idx = f;
        }
    }
    best_idx
}

struct ServedStudio {
    child: Child,
    http_port: u16,
    ws_addr: String,
    key: String,
    connection_file: PathBuf,
}

impl Drop for ServedStudio {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

impl ServedStudio {
    fn start(data_dir: &Path, wav_source: &Path) -> Self {
        let reserve = || TcpListener::bind("127.0.0.1:0").unwrap();
        let (rpc_sock, ws_sock) = (reserve(), reserve());
        let http_port = rpc_sock.local_addr().unwrap().port();
        let ws_addr = ws_sock.local_addr().unwrap();
        drop((rpc_sock, ws_sock));

        let scene = json!({
            "version": 1,
            "active": 0,
            "scenes": [{
                "name": "Main",
                "width": 128,
                "height": 96,
                "layers": [
                    {"name": "Backdrop", "source": {"kind": "color", "id": "204080"}}
                ]
            }]
        });
        fs::write(data_dir.join("capture-scenes"), scene.to_string()).unwrap();
        let _ = wav_source;
        let mut settings = [""; 11];
        settings[9] = "true";
        fs::write(data_dir.join("settings"), settings.join("\n")).unwrap();
        fs::write(
            data_dir.join("studio.json"),
            json!({
                "overrides": {
                    "studio.remote_enabled": true,
                    "studio.remote_port": ws_addr.port(),
                    "output.replay_buffer_enabled": false,
                    "video.fps_num": 15,
                    "video.fps_den": 1,
                    "audio.desktop_device_1": "Disabled",
                    "audio.mic_device_1": "Disabled"
                }
            })
            .to_string(),
        )
        .unwrap();

        let mut child = bin(data_dir)
            .args(["--serve", &http_port.to_string()])
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .spawn()
            .unwrap();
        let mut banner = String::new();
        BufReader::new(child.stdout.take().unwrap())
            .read_line(&mut banner)
            .unwrap();
        assert_eq!(banner.trim(), format!("http://127.0.0.1:{http_port}/mcp"));
        let key = fs::read_to_string(data_dir.join("server.key"))
            .unwrap()
            .trim()
            .to_owned();
        let connection_file = data_dir.join("connection");
        fs::write(
            &connection_file,
            format!("127.0.0.1:{http_port}\n{key}\n"),
        )
        .unwrap();

        let server = Self {
            child,
            http_port,
            ws_addr: ws_addr.to_string(),
            key,
            connection_file,
        };
        // Initialize MCP session and wait until WebSocket studio remote listens.
        server.mcp_raw(
            "initialize",
            json!({"protocolVersion":"2026-07-28","capabilities":{},"clientInfo":{"name":"e2e","version":"1"}}),
        );
        let deadline = Instant::now() + Duration::from_secs(10);
        while server.mcp_tool("studio_status", json!({}))["remote"]["listening"] != true {
            assert!(Instant::now() < deadline, "studio websocket failed to start");
            thread::sleep(Duration::from_millis(50));
        }
        server
    }

    fn mcp_raw(&self, method: &str, params: Value) -> Value {
        let body = json!({"jsonrpc": "2.0", "id": 1, "method": method, "params": params})
            .to_string();
        let mut s = TcpStream::connect(("127.0.0.1", self.http_port)).unwrap();
        s.set_read_timeout(Some(Duration::from_secs(30))).unwrap();
        write!(
            s,
            "POST /mcp HTTP/1.1\r\nHost: 127.0.0.1:{}\r\nAuthorization: Bearer {}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
            self.http_port,
            self.key,
            body.len(),
            body
        )
        .unwrap();
        let mut raw = String::new();
        s.read_to_string(&mut raw).unwrap();
        let split = raw.find("\r\n\r\n").expect("http response header boundary");
        serde_json::from_str(&raw[split + 4..]).expect("json-rpc response")
    }

    fn mcp_tool_result(&self, name: &str, arguments: Value) -> Result<Value, String> {
        let resp = self.mcp_raw("tools/call", json!({"name": name, "arguments": arguments}));
        if let Some(err) = resp.get("error") {
            return Err(err.to_string());
        }
        let result = &resp["result"];
        let text = result["content"][0]["text"].as_str().unwrap_or("");
        if result["isError"].as_bool() == Some(true) {
            return Err(text.to_owned());
        }
        serde_json::from_str(text).map_err(|e| format!("{e}: {text}"))
    }

    fn mcp_tool(&self, name: &str, arguments: Value) -> Value {
        self.mcp_tool_result(name, arguments)
            .unwrap_or_else(|e| panic!("mcp tool {name} failed: {e}"))
    }

    fn ws_connect(&self) -> WsClient {
        let mut s = TcpStream::connect(&self.ws_addr).unwrap();
        s.set_read_timeout(Some(Duration::from_secs(30))).unwrap();
        s.set_nodelay(true).unwrap();
        write!(
            s,
            "GET /studio HTTP/1.1\r\nHost: {}\r\nConnection: keep-alive, Upgrade\r\nUpgrade: websocket\r\nSec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==\r\nSec-WebSocket-Version: 13\r\nAuthorization: Bearer {}\r\n\r\n",
            self.ws_addr, self.key
        )
        .unwrap();
        let mut reader = BufReader::new(s);
        let mut headers = String::new();
        while !headers.ends_with("\r\n\r\n") {
            assert!(reader.read_line(&mut headers).unwrap() > 0);
        }
        assert!(headers.starts_with("HTTP/1.1 101"), "{headers}");
        WsClient(reader)
    }
}

struct WsClient(BufReader<TcpStream>);

impl WsClient {
    fn request(&mut self, method: &str, params: Value) -> Value {
        let bytes =
            serde_json::to_vec(&json!({"jsonrpc":"2.0","id":7,"method":method,"params":params}))
                .unwrap();
        let mask = [11, 29, 47, 83];
        let mut frame = vec![129u8];
        if bytes.len() < 126 {
            frame.push(128 | bytes.len() as u8);
        } else {
            frame.push(254);
            frame.extend_from_slice(&(bytes.len() as u16).to_be_bytes());
        }
        frame.extend_from_slice(&mask);
        frame.extend(bytes.iter().enumerate().map(|(i, b)| b ^ mask[i % 4]));
        self.0.get_mut().write_all(&frame).unwrap();

        let mut hdr = [0u8; 2];
        self.0.read_exact(&mut hdr).unwrap();
        assert_eq!(hdr[0], 129);
        let len = match hdr[1] {
            126 => {
                self.0.read_exact(&mut hdr).unwrap();
                u16::from_be_bytes(hdr) as usize
            }
            127 => {
                let mut n = [0u8; 8];
                self.0.read_exact(&mut n).unwrap();
                u64::from_be_bytes(n) as usize
            }
            n => n as usize,
        };
        let mut payload = vec![0u8; len];
        self.0.read_exact(&mut payload).unwrap();
        serde_json::from_slice(&payload).unwrap()
    }
}

#[test]
fn cli_balance_constant_power_mono_downmix_multichannel_and_sync_offset_on_real_wav() {
    let dir = ScratchDir::new("cli-real-wav");
    let sr = 48_000u32;
    let frames = 24_000usize; // 0.5 s

    // 1. Real stereo WAV: 440 Hz on Left, 880 Hz on Right.
    let stereo_in = dir.path.join("stereo.wav");
    let mut stereo_pcm = Vec::with_capacity(frames * 2);
    for i in 0..frames {
        let l = (2.0 * std::f64::consts::PI * 440.0 * i as f64 / sr as f64).sin() * 16_000.0;
        let r = (2.0 * std::f64::consts::PI * 880.0 * i as f64 / sr as f64).sin() * 16_000.0;
        stereo_pcm.push(l.round() as i16);
        stereo_pcm.push(r.round() as i16);
    }
    write_wav_i16(&stereo_in, sr, 2, &stereo_pcm);

    // 1a. Constant-power panning at center (0.0) and right (+0.6) preserves total power.
    let cp_center = dir.path.join("cp_center.wav");
    let out = bin(&dir.path)
        .args([
            "--studio-audio-mixer",
            &json!({
                "source": stereo_in,
                "output": cp_center,
                "balance": 0.0,
                "pan_law": "constant_power"
            })
            .to_string(),
        ])
        .output()
        .unwrap();
    assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
    let receipt: Value = serde_json::from_slice(&out.stdout).unwrap();
    assert_eq!(receipt["detail"]["pan_law"], "constant_power", "{receipt}");

    let cp_right = dir.path.join("cp_right.wav");
    let out2 = bin(&dir.path)
        .args([
            "--studio-audio-mixer",
            &json!({
                "source": stereo_in,
                "output": cp_right,
                "balance": 0.6,
                "pan_law": "constant_power"
            })
            .to_string(),
        ])
        .output()
        .unwrap();
    assert!(out2.status.success(), "{}", String::from_utf8_lossy(&out2.stderr));

    let (_, c1, s_center) = read_wav_f64(&cp_center);
    let (_, c2, s_right) = read_wav_f64(&cp_right);
    assert_eq!((c1, c2), (2, 2));
    let p_center = channel_rms(&s_center, 2, 0).powi(2) + channel_rms(&s_center, 2, 1).powi(2);
    let p_right = channel_rms(&s_right, 2, 0).powi(2) + channel_rms(&s_right, 2, 1).powi(2);
    assert!(
        (p_center - p_right).abs() < 0.005,
        "constant-power pan must conserve total stereo energy: center={p_center}, right={p_right}"
    );
    assert!(
        channel_rms(&s_right, 2, 1) > channel_rms(&s_right, 2, 0) * 2.5,
        "right channel must dominate at balance=+0.6"
    );

    // 1b. Stereo-to-mono downmix folds both channels equally onto L and R.
    let mono_out = dir.path.join("mono_fold.wav");
    let out_mono = bin(&dir.path)
        .args([
            "--studio-audio-mixer",
            &json!({
                "source": stereo_in,
                "output": mono_out,
                "mono_downmix": true,
                "balance": 0.0,
                "pan_law": "balance"
            })
            .to_string(),
        ])
        .output()
        .unwrap();
    assert!(
        out_mono.status.success(),
        "{}",
        String::from_utf8_lossy(&out_mono.stderr)
    );
    let (_, cm, s_mono) = read_wav_f64(&mono_out);
    assert_eq!(cm, 2);
    let max_lr_diff = (0..frames)
        .map(|f| (s_mono[f * 2] - s_mono[f * 2 + 1]).abs())
        .fold(0.0f64, f64::max);
    assert!(
        max_lr_diff < 1e-4,
        "mono downmix at center must yield identical L and R channels, max_diff={max_lr_diff}"
    );

    // 2. Real 5.1 (6-channel) WAV: verify multichannel-aware balance preserves FC and LFE.
    let surround_in = dir.path.join("surround51.wav");
    let mut pcm_51 = Vec::with_capacity(frames * 6);
    for i in 0..frames {
        let s = (2.0 * std::f64::consts::PI * 300.0 * i as f64 / sr as f64).sin();
        pcm_51.push((s * 18_000.0).round() as i16); // FL
        pcm_51.push((s * 14_000.0).round() as i16); // FR
        pcm_51.push((s * 20_000.0).round() as i16); // FC
        pcm_51.push((s * 12_000.0).round() as i16); // LFE
        pcm_51.push((s * 10_000.0).round() as i16); // BL
        pcm_51.push((s * 8_000.0).round() as i16);  // BR
    }
    write_wav_i16(&surround_in, sr, 6, &pcm_51);
    let surround_out = dir.path.join("surround51_balanced.wav");
    let out_51 = bin(&dir.path)
        .args([
            "--studio-audio-mixer",
            &json!({
                "source": surround_in,
                "output": surround_out,
                "balance": 0.5,
                "pan_law": "balance"
            })
            .to_string(),
        ])
        .output()
        .unwrap();
    assert!(
        out_51.status.success(),
        "{}",
        String::from_utf8_lossy(&out_51.stderr)
    );
    let (_, ch51, d51) = read_wav_f64(&surround_out);
    assert_eq!(ch51, 6);
    let (_, _, orig51) = read_wav_f64(&surround_in);
    let ratio = |c: usize| channel_rms(&d51, 6, c) / channel_rms(&orig51, 6, c);
    assert!((ratio(0) - 0.5).abs() < 0.02, "FL ratio={}", ratio(0));
    assert!((ratio(1) - 1.0).abs() < 0.02, "FR ratio={}", ratio(1));
    assert!((ratio(2) - 1.0).abs() < 0.02, "FC must stay unity, got {}", ratio(2));
    assert!((ratio(3) - 1.0).abs() < 0.02, "LFE must stay unity, got {}", ratio(3));
    assert!((ratio(4) - 0.5).abs() < 0.02, "BL ratio={}", ratio(4));
    assert!((ratio(5) - 1.0).abs() < 0.02, "BR ratio={}", ratio(5));

    // 3. Positive (+40 ms) and negative (-25 ms) sync offsets on a real impulse WAV.
    let imp_in = dir.path.join("impulse.wav");
    let imp_frames = 9_600usize; // 200 ms
    let mut imp_pcm = vec![0i16; imp_frames * 2];
    let origin_frame = 2_400usize; // 50 ms
    imp_pcm[origin_frame * 2] = 28_000;
    imp_pcm[origin_frame * 2 + 1] = 28_000;
    write_wav_i16(&imp_in, sr, 2, &imp_pcm);

    for (offset_ms, expected_frame) in [(40.0f64, 4_320usize), (-25.0f64, 1_200usize)] {
        let shifted = dir.path.join(format!("imp_{offset_ms}.wav"));
        let res = bin(&dir.path)
            .args([
                "--studio-audio-mixer",
                &json!({
                    "source": imp_in,
                    "output": shifted,
                    "sync_offset_ms": offset_ms
                })
                .to_string(),
            ])
            .output()
            .unwrap();
        assert!(res.status.success(), "{}", String::from_utf8_lossy(&res.stderr));
        let (_, ch, samples) = read_wav_f64(&shifted);
        let peak = peak_frame_index(&samples, ch as usize);
        assert_eq!(
            peak, expected_frame,
            "sync_offset_ms={offset_ms} must place impulse at frame {expected_frame}, got {peak}"
        );
    }
}

#[test]
fn served_rpc_websocket_and_live_capture_balance_mono_and_sync_offset_e2e() {
    let dir = ScratchDir::new("served-live-capture");
    let sr = 48_000u32;
    let frames = 96_000usize; // 2 s stereo WAV bed for live scene audio
    let wav_bed = dir.path.join("scene_bed.wav");
    let mut pcm = Vec::with_capacity(frames * 2);
    for i in 0..frames {
        let l = (2.0 * std::f64::consts::PI * 330.0 * i as f64 / sr as f64).sin() * 14_000.0;
        let r = (2.0 * std::f64::consts::PI * 660.0 * i as f64 / sr as f64).sin() * 14_000.0;
        pcm.push(l.round() as i16);
        pcm.push(r.round() as i16);
    }
    write_wav_i16(&wav_bed, sr, 2, &pcm);

    let server = ServedStudio::start(&dir.path, &wav_bed);
    let mut ws = server.ws_connect();

    // 1. Configure runtime settings through served RPC.
    server.mcp_tool(
        "settings_set",
        json!({"key": "audio.pan_law", "value": "constant_power"}),
    );
    server.mcp_tool(
        "settings_set",
        json!({"key": "audio.transition_smoothing_ms", "value": 12.0}),
    );
    server.mcp_tool(
        "settings_set",
        json!({"key": "audio.source_balance_sync_json", "value": r#"{"track:4":{"balance":-0.25,"pan_law":"constant_power","mono_downmix":false,"sync_offset_ms":15.0}}"#}),
    );
    let got_law = server.mcp_tool("settings_get", json!({"key": "audio.pan_law"}));
    assert_eq!(got_law["value"], "constant_power");

    // 2. Drive per-source balance, mono downmix, and positive/negative sync offset
    // via HTTP MCP RPC, WebSocket JSON-RPC, and `--studio` CLI.
    let bal_reply = server.mcp_tool(
        "audio_balance",
        json!({"track": 1, "balance": 0.4, "pan_law": "constant_power", "smoothing_ms": 12.0}),
    );
    assert_eq!(bal_reply["balance"], 0.4);
    assert_eq!(bal_reply["pan_law"], "constant_power");

    let ws_mono = ws.request(
        "audio_mono_downmix",
        json!({"track": 2, "mono_downmix": true}),
    );
    assert_eq!(ws_mono["result"]["mono_downmix"], true, "{ws_mono}");

    let cli_sync = bin(&dir.path)
        .arg("--studio")
        .arg(&server.connection_file)
        .args([
            "audio_sync_offset",
            &json!({"track": 1, "sync_offset_ms": -25.0}).to_string(),
        ])
        .output()
        .unwrap();
    assert!(
        cli_sync.status.success(),
        "{}",
        String::from_utf8_lossy(&cli_sync.stderr)
    );
    let cli_sync_json: Value = serde_json::from_slice(&cli_sync.stdout).unwrap();
    assert_eq!(cli_sync_json["sync_offset_ms"], -25.0);

    // 3. Verify studio_status reports all live balance/pan/mono/sync fields accurately.
    let status = server.mcp_tool("studio_status", json!({}));
    let tracks = status["audio_tracks"].as_array().unwrap();
    let t1 = tracks.iter().find(|t| t["track"] == 1).unwrap();
    let t2 = tracks.iter().find(|t| t["track"] == 2).unwrap();
    assert_eq!(t1["balance"], 0.4);
    assert_eq!(t1["pan_law"], "constant_power");
    assert_eq!(t1["sync_offset_ms"], -25.0);
    assert_eq!(t2["mono_downmix"], true);

    // 4. Pack the real stereo WAV into a playable MP4 clip via replay_save, attach it
    // as a real media layer, start live capture, and adjust balance/pan/mono/sync AT RUNTIME.
    let clip_receipt = server.mcp_tool(
        "replay_save",
        json!({
            "duration_seconds": 2,
            "width": 128,
            "height": 96,
            "name": "audio-bed-clip",
            "source_wav": wav_bed.display().to_string(),
            "container": "mp4"
        }),
    );
    let media_clip = clip_receipt["saved"]
        .as_str()
        .expect("replay_save must produce a real playable clip")
        .to_owned();
    server.mcp_tool(
        "source_switch",
        json!({"kind": "media", "id": media_clip}),
    );
    let started = server.mcp_tool(
        "capture_start",
        json!({"name": "live-balance-sync-e2e"}),
    );
    assert!(started.is_object(), "{started}");
    thread::sleep(Duration::from_millis(300));

    let mid_update = server.mcp_tool(
        "audio_source_mix",
        json!({
            "track": 1,
            "balance": -0.5,
            "pan_law": "equal_power_balance",
            "mono_downmix": true,
            "sync_offset_ms": 35.0,
            "smoothing_ms": 15.0
        }),
    );
    assert_eq!(mid_update["balance"], -0.5);
    assert_eq!(mid_update["pan_law"], "equal_power_balance");
    assert_eq!(mid_update["mono_downmix"], true);
    assert_eq!(mid_update["sync_offset_ms"], 35.0);
    thread::sleep(Duration::from_millis(300));

    let neg_update = server.mcp_tool(
        "audio_sync_offset",
        json!({"track": 1, "sync_offset_ms": -15.0, "smoothing_ms": 15.0}),
    );
    assert_eq!(neg_update["sync_offset_ms"], -15.0);
    thread::sleep(Duration::from_millis(250));

    let stopped = server.mcp_tool("capture_stop", json!({}));
    let out_path = PathBuf::from(
        stopped["output"]
            .as_str()
            .expect("recording stop receipt must carry output path"),
    );
    assert!(
        out_path.exists() && fs::metadata(&out_path).unwrap().len() > 256,
        "live recording output must exist and be non-empty: {stopped}"
    );
}

#[test]
fn scoped_failure_isolation_on_served_rpc_and_cli() {
    let dir = ScratchDir::new("scoped-failure");
    let sr = 48_000u32;
    let wav_in = dir.path.join("tone.wav");
    let mut pcm = Vec::with_capacity(4800 * 2);
    for i in 0..4800 {
        let s = (2.0 * std::f64::consts::PI * 440.0 * i as f64 / sr as f64).sin() * 12_000.0;
        pcm.push(s.round() as i16);
        pcm.push(s.round() as i16);
    }
    write_wav_i16(&wav_in, sr, 2, &pcm);

    let server = ServedStudio::start(&dir.path, &wav_in);

    // Seed a valid live track state first.
    let seeded = server.mcp_tool(
        "audio_source_mix",
        json!({
            "track": 1,
            "balance": 0.25,
            "pan_law": "constant_power",
            "mono_downmix": false,
            "sync_offset_ms": 15.0
        }),
    );
    assert_eq!(seeded["balance"], 0.25);

    // Scoped failures: out-of-range balance, unknown pan_law, unknown track,
    // invalid settings JSON, and invalid file-backed operation input.
    let err_bal = server
        .mcp_tool_result("audio_balance", json!({"track": 1, "balance": 2.5}))
        .expect_err("balance > 1.0 must fail");
    assert!(err_bal.contains("-1.0") || err_bal.contains("balance"), "{err_bal}");

    let err_law = server
        .mcp_tool_result(
            "audio_balance",
            json!({"track": 1, "balance": 0.0, "pan_law": "unknown_law"}),
        )
        .expect_err("unknown pan_law must fail");
    assert!(err_law.contains("pan_law"), "{err_law}");

    let err_track = server
        .mcp_tool_result("audio_sync_offset", json!({"track": 0, "sync_offset_ms": 10.0}))
        .expect_err("track 0 must fail");
    assert!(err_track.contains("track"), "{err_track}");

    let err_setting = server
        .mcp_tool_result(
            "settings_set",
            json!({"key": "audio.source_balance_sync_json", "value": r#"{"mic":{"bogus_field":1}}"#}),
        )
        .expect_err("unknown source_balance_sync field must fail");
    assert!(err_setting.contains("unknown field"), "{err_setting}");

    let failed_out = dir.path.join("should_not_exist.wav");
    let err_op = server
        .mcp_tool_result(
            "studio_audio_mixer",
            json!({
                "source": wav_in,
                "output": failed_out,
                "pan_law": "not_a_real_law"
            }),
        )
        .expect_err("invalid pan_law on studio_audio_mixer must fail");
    assert!(!err_op.is_empty());
    assert!(!failed_out.exists(), "failed operation must not leave output file");

    // Verify complete isolation: Track 1 kept its valid seeded state, studio_status
    // is healthy, and a subsequent valid real-media operation succeeds cleanly.
    let status = server.mcp_tool("studio_status", json!({}));
    let t1 = status["audio_tracks"]
        .as_array()
        .unwrap()
        .iter()
        .find(|t| t["track"] == 1)
        .unwrap();
    assert_eq!(t1["balance"], 0.25);
    assert_eq!(t1["pan_law"], "constant_power");
    assert_eq!(t1["sync_offset_ms"], 15.0);

    let ok_out = dir.path.join("after_failure_ok.wav");
    let ok_res = server.mcp_tool(
        "studio_audio_mixer",
        json!({
            "source": wav_in,
            "output": ok_out,
            "balance": -0.5,
            "pan_law": "constant_power",
            "mono_downmix": true,
            "sync_offset_ms": -10.0
        }),
    );
    assert_eq!(ok_res["detail"]["pan_law"], "constant_power", "{ok_res}");
    assert!(ok_out.exists() && fs::metadata(&ok_out).unwrap().len() > 44);
}

#[test]
fn widget_diagnostics_and_operations_descriptor_verify_cleanly() {
    let dir = ScratchDir::new("widget-diag");
    let out = bin(&dir.path)
        .arg("--widget-diagnostics")
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "widget diagnostics failed: {} {}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    assert!(
        String::from_utf8_lossy(&out.stdout).contains("Widget declarations verified"),
        "{}",
        String::from_utf8_lossy(&out.stdout)
    );
}

#[test]
fn large_sync_offset_budget_refusal_and_yolo_recovery_e2e() {
    let dir = ScratchDir::new("large-sync-budget");
    let sr = 48_000u32;
    let wav_in = dir.path.join("tone.wav");
    let mut pcm = Vec::with_capacity(4800 * 2);
    for i in 0..4800 {
        let s = (2.0 * std::f64::consts::PI * 440.0 * i as f64 / sr as f64).sin() * 12_000.0;
        pcm.push(s.round() as i16);
        pcm.push(s.round() as i16);
    }
    write_wav_i16(&wav_in, sr, 2, &pcm);

    let server = ServedStudio::start(&dir.path, &wav_in);

    // 1. Configure a tight 16 MiB Standard memory budget via served RPC.
    server.mcp_tool(
        "settings_set",
        json!({"key": "memory_budget.mode", "value": "standard"}),
    );
    server.mcp_tool(
        "settings_set",
        json!({"key": "memory_budget.ceiling_bytes", "value": 16_777_216}),
    );

    // Seed valid live track 2 state.
    let seeded = server.mcp_tool(
        "audio_source_mix",
        json!({
            "track": 2,
            "balance": -0.25,
            "pan_law": "constant_power",
            "mono_downmix": false,
            "sync_offset_ms": 20.0
        }),
    );
    assert_eq!(seeded["sync_offset_ms"], 20.0);

    // 2. Oversized live RPC sync offset (60 s stereo f64 = ~46 MiB > 16 MiB) must return
    // a scoped operation error without mutating track 2 or harming backend readiness.
    let err_rpc = server
        .mcp_tool_result(
            "audio_sync_offset",
            json!({"track": 2, "sync_offset_ms": 60_000.0}),
        )
        .expect_err("60 s sync offset must be refused under 16 MiB Standard ceiling");
    assert!(
        err_rpc.contains("memory budget") || err_rpc.contains("ceiling"),
        "expected memory budget refusal, got: {err_rpc}"
    );

    // Oversized settings writes (master + per-source JSON) must also fail with scoped errors.
    let err_master_setting = server
        .mcp_tool_result(
            "settings_set",
            json!({"key": "audio.sync_offset_ms", "value": 3_600_000}),
        )
        .expect_err("1 hour master sync_offset_ms must be refused under 16 MiB Standard ceiling");
    assert!(
        err_master_setting.contains("memory budget"),
        "{err_master_setting}"
    );

    let err_json_setting = server
        .mcp_tool_result(
            "settings_set",
            json!({
                "key": "audio.source_balance_sync_json",
                "value": r#"{"mic":{"sync_offset_ms":60000.0}}"#
            }),
        )
        .expect_err("60 s per-source sync JSON must be refused under 16 MiB Standard ceiling");
    assert!(
        err_json_setting.contains("memory budget"),
        "{err_json_setting}"
    );

    // Oversized file-backed studio_audio_mixer with smoothing must fail cleanly without creating output.
    let refused_out = dir.path.join("over_budget_sync.wav");
    let err_file = server
        .mcp_tool_result(
            "studio_audio_mixer",
            json!({
                "source": wav_in,
                "output": refused_out,
                "sync_offset_ms": 60_000.0,
                "smoothing_ms": 10.0
            }),
        )
        .expect_err("60 s smoothed studio_audio_mixer sync delay must be refused under 16 MiB");
    assert!(
        err_file.contains("memory budget") || err_file.contains("ceiling"),
        "{err_file}"
    );
    assert!(
        !refused_out.exists(),
        "over-budget operation must not leave an output file"
    );

    // 3. Verify complete scoped-failure isolation: track 2 still holds 20.0 ms,
    // studio_status is healthy, and an ordinary real-media mix succeeds cleanly.
    let status = server.mcp_tool("studio_status", json!({}));
    let t2 = status["audio_tracks"]
        .as_array()
        .unwrap()
        .iter()
        .find(|t| t["track"] == 2)
        .unwrap();
    assert_eq!(t2["sync_offset_ms"], 20.0);
    assert_eq!(t2["balance"], -0.25);

    let ok_out = dir.path.join("ordinary_after_budget_refusal.wav");
    let ok_res = server.mcp_tool(
        "studio_audio_mixer",
        json!({
            "source": wav_in,
            "output": ok_out,
            "balance": 0.35,
            "pan_law": "constant_power",
            "sync_offset_ms": 10.0,
            "smoothing_ms": 5.0
        }),
    );
    assert_eq!(ok_res["detail"]["sync_offset_ms"], 10.0);
    assert!(ok_out.exists() && fs::metadata(&ok_out).unwrap().len() > 44);

    // 4. Switching to YOLO lifts the software budget ceiling (no arbitrary fixed cap):
    // 60 s sync offset is now accepted on track 2, while an overflowing finite value
    // (1e18 ms) is still refused cleanly without crashing the server.
    server.mcp_tool(
        "settings_set",
        json!({"key": "memory_budget.mode", "value": "yolo"}),
    );
    let yolo_ok = server.mcp_tool(
        "audio_sync_offset",
        json!({"track": 2, "sync_offset_ms": 60_000.0}),
    );
    assert_eq!(yolo_ok["sync_offset_ms"], 60_000.0);

    let err_overflow = server
        .mcp_tool_result(
            "audio_sync_offset",
            json!({"track": 2, "sync_offset_ms": 1e18}),
        )
        .expect_err("overflowing finite sync_offset_ms must be refused even in YOLO mode");
    assert!(
        err_overflow.contains("overflow") || err_overflow.contains("capacity"),
        "{err_overflow}"
    );
    let status_after = server.mcp_tool("studio_status", json!({}));
    let t2_after = status_after["audio_tracks"]
        .as_array()
        .unwrap()
        .iter()
        .find(|t| t["track"] == 2)
        .unwrap();
    assert_eq!(
        t2_after["sync_offset_ms"], 60_000.0,
        "server must stay healthy with prior YOLO sync offset intact after overflow refusal"
    );
}
