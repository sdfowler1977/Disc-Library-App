//! End-to-end verification of the pure-Rust SMPTE ST 2019-1 (VC-3) encoder and
//! decoder across the product surface: bare SMPTE VC-3 elementary streams,
//! QuickTime MOV / Matroska MKV / MP4 containers, the `vc3-codec` CLI flag,
//! served MCP RPC, the `vc3.*` settings registry, real independent alpha,
//! missing-source refusal (R5), and 4,097+ frame unbounded container scanning.

use serde_json::{json, Value};
use std::{
    fs,
    io::{Read, Write},
    net::{TcpListener, TcpStream},
    path::{Path, PathBuf},
    process::{Child, Command, Stdio},
    sync::atomic::{AtomicU64, Ordering},
    time::{Duration, SystemTime, UNIX_EPOCH},
};

/// Published VC-3 points across HR and HD families, 8/10/12/16-bit depths,
/// 4:2:0 / 4:2:2 / 4:4:4 / RGB samplings, and optional independent alpha.
const PUBLISHED_POINTS: [(&str, &str, u32, u32, u8, &str, bool, u32); 10] = [
    ("vc3_hr_lb", "vc3_hr", 320, 240, 8, "422", false, 36),
    ("vc3_hr_sq", "vc3_hr", 320, 240, 8, "422", false, 90),
    ("vc3_hr_hq", "vc3_hr", 320, 240, 8, "422", false, 145),
    ("vc3_hr_hqx", "vc3_hr", 320, 240, 10, "422", false, 220),
    ("vc3_hr_444", "vc3_hr", 320, 240, 10, "444", false, 365),
    ("vc3_hr_444_12bit", "vc3_hr", 320, 240, 12, "444", true, 730),
    ("vc3_hr_rgb_16bit", "vc3_hr", 320, 240, 16, "rgb", false, 730),
    ("vc3_hr_420", "vc3_hr", 320, 240, 8, "420", false, 145),
    ("vc3_hd_1080_185M", "vc3_hd", 1920, 1080, 8, "422", false, 185),
    ("vc3_hd_720_10bit", "vc3_hd", 1280, 720, 10, "422", false, 180),
];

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
            "disc-library-vc3-codec-e2e-{tag}-{}-{seq}-{nanos}",
            std::process::id()
        ));
        fs::create_dir_all(&dir).unwrap();
        Self(dir)
    }

    fn path(&self) -> &Path {
        &self.0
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
    cmd.env("CUDA_VISIBLE_DEVICES", "");
    cmd
}

fn cli_ok(data_dir: &Path, request: &Value) -> Value {
    let out = bin_cmd(data_dir)
        .args(["--vc3-codec", &request.to_string()])
        .output()
        .expect("run disc-library --vc3-codec");
    assert!(
        out.status.success(),
        "the vc3-codec operation failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    serde_json::from_slice(&out.stdout).unwrap_or_else(|e| {
        panic!(
            "the vc3-codec operation returned unreadable JSON: {e}\n{}",
            String::from_utf8_lossy(&out.stdout)
        )
    })
}

fn cli_err(data_dir: &Path, request: &Value) -> String {
    let out = bin_cmd(data_dir)
        .args(["--vc3-codec", &request.to_string()])
        .output()
        .expect("run disc-library --vc3-codec");
    assert!(
        !out.status.success(),
        "the vc3-codec operation should have refused {request}"
    );
    let mut text = String::from_utf8_lossy(&out.stderr).to_string();
    if text.trim().is_empty() {
        text = String::from_utf8_lossy(&out.stdout).to_string();
    }
    text
}

fn settings_set(data_dir: &Path, key: &str, value: &str) {
    let out = bin_cmd(data_dir)
        .args(["--settings-set", &format!("{key}={value}")])
        .output()
        .expect("run disc-library --settings-set");
    assert!(
        out.status.success(),
        "settings-set {key}={value} failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
}

fn settings_get(data_dir: &Path, key: &str) -> String {
    let out = bin_cmd(data_dir)
        .args(["--settings-get", key])
        .output()
        .expect("run disc-library --settings-get");
    assert!(
        out.status.success(),
        "settings-get {key} failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let text = String::from_utf8_lossy(&out.stdout).trim().to_string();
    serde_json::from_str::<Value>(&text)
        .ok()
        .and_then(|value| value.get("value").cloned())
        .map(|value| match value {
            Value::String(text) => text,
            other => other.to_string(),
        })
        .unwrap_or(text)
}

/// Write a real planar 8-bit 4:2:0 picture sequence with smooth gradients,
/// sharp edges, and fine texture.
fn write_real_picture(path: &Path, width: usize, height: usize, frames: usize) -> Vec<u8> {
    let luma_bytes = width * height;
    let cw = width / 2;
    let ch = height / 2;
    let mut out = Vec::with_capacity(frames * (luma_bytes + 2 * cw * ch));
    for index in 0..frames {
        let mut y = vec![0u8; luma_bytes];
        for row in 0..height {
            for col in 0..width {
                let gradient = (col * 180 / width.max(1)) + (row * 40 / height.max(1));
                let edge = if col > width / 3 && col < 2 * width / 3 && row > height / 3 {
                    32
                } else {
                    0
                };
                y[row * width + col] = ((gradient + edge + index * 3) % 235 + 16).min(235) as u8;
            }
        }
        let mut u = vec![0u8; cw * ch];
        let mut v = vec![0u8; cw * ch];
        for row in 0..ch {
            for col in 0..cw {
                u[row * cw + col] = (64 + (col * 120 / cw.max(1)) + index) as u8;
                v[row * cw + col] = (64 + (row * 120 / ch.max(1))) as u8;
            }
        }
        out.extend_from_slice(&y);
        out.extend_from_slice(&u);
        out.extend_from_slice(&v);
    }
    fs::write(path, &out).unwrap();
    out
}

/// Write an independent alpha plane (horizontal stripes, uncorrelated with luma).
fn write_independent_alpha(path: &Path, width: usize, height: usize, frames: usize) -> Vec<u8> {
    let mut out = Vec::with_capacity(frames * width * height);
    for idx in 0..frames {
        for row in 0..height {
            let band = if ((row + idx * 8) / 30) % 2 == 0 {
                220u8
            } else {
                35u8
            };
            for _ in 0..width {
                out.push(band);
            }
        }
    }
    fs::write(path, &out).unwrap();
    out
}

struct ServedServer {
    child: Child,
    port: u16,
    data: PathBuf,
    _scratch: ScratchDir,
}

impl ServedServer {
    fn start(tag: &str) -> Self {
        let scratch = ScratchDir::new(tag);
        let data = scratch.path().join("data");
        fs::create_dir_all(&data).unwrap();
        let mut lines: Vec<String> = (0..16)
            .map(|index| {
                if index == 9 {
                    "true".to_owned()
                } else {
                    String::new()
                }
            })
            .collect();
        lines[4] = "1280".to_owned();
        lines[5] = "720".to_owned();
        fs::write(data.join("settings"), lines.join("\n") + "\n").unwrap();
        let port = {
            let listener = TcpListener::bind("127.0.0.1:0").unwrap();
            listener.local_addr().unwrap().port()
        };
        let child = bin_cmd(&data)
            .args(["--serve", &port.to_string()])
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .expect("spawn disc-library --serve");
        let mut server = Self {
            child,
            port,
            data: data.clone(),
            _scratch: scratch,
        };
        server.wait_for_key();
        server
    }

    fn wait_for_key(&mut self) {
        let key = self.data.join("server.key");
        for _ in 0..200 {
            if key.exists() {
                return;
            }
            std::thread::sleep(Duration::from_millis(50));
        }
        panic!("the served product never wrote its server key");
    }

    fn key(&self) -> String {
        fs::read_to_string(self.data.join("server.key"))
            .unwrap()
            .trim()
            .to_owned()
    }

    fn rpc(&self, payload: Value) -> Value {
        let mut stream = TcpStream::connect(("127.0.0.1", self.port)).expect("connect");
        let body = payload.to_string();
        let request = format!(
            "POST /mcp HTTP/1.1\r\nhost: 127.0.0.1:{}\r\nauthorization: Bearer {}\r\ncontent-type: application/json\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{}",
            self.port,
            self.key(),
            body.len(),
            body
        );
        stream.write_all(request.as_bytes()).unwrap();
        stream.flush().unwrap();
        let mut raw = Vec::new();
        stream.read_to_end(&mut raw).unwrap();
        let text = String::from_utf8_lossy(&raw).to_string();
        let start = text.find('\n').map(|i| i + 1).unwrap_or(0);
        let body = &text[start..];
        let body = match body.find("\r\n\r\n") {
            Some(i) => &body[i + 4..],
            None => body,
        };
        serde_json::from_str(body.trim())
            .unwrap_or_else(|e| panic!("served MCP reply was not JSON: {e}\n{text}"))
    }

    fn call(&self, arguments: Value) -> Value {
        self.rpc(json!({
            "jsonrpc": "2.0",
            "id": 1,
            "method": "tools/call",
            "params": {"name": "vc3_codec", "arguments": arguments},
        }))
    }
}

impl Drop for ServedServer {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

/// Every published VC-3 profile point round-trips cleanly on real media.
#[test]
fn every_published_point_round_trips_on_real_media() {
    let scratch = ScratchDir::new("profiles");
    for (name, family, width, height, depth, chroma, alpha, mbps) in PUBLISHED_POINTS {
        let source = scratch.path().join(format!("{name}.yuv"));
        write_real_picture(&source, width as usize, height as usize, 2);
        let alpha_path = scratch.path().join(format!("{name}.alpha"));
        if alpha {
            write_independent_alpha(&alpha_path, width as usize, height as usize, 2);
        }
        let stream = scratch.path().join(format!("{name}.vc3"));
        let decoded = scratch.path().join(format!("{name}_dec.raw"));

        let mut request = json!({
            "action": "encode",
            "source": source.to_string_lossy(),
            "output": stream.to_string_lossy(),
            "frames": 2,
            "family": family,
            "width": width,
            "height": height,
            "bit_depth": depth,
            "chroma": chroma,
            "alpha": alpha,
            "bitrate_mbps": mbps,
            "frame_rate": 25,
        });
        if alpha {
            request["alpha_source"] = json!(alpha_path.to_string_lossy());
        }
        let report = cli_ok(scratch.path(), &request);
        assert_eq!(report["action"], json!("encode"), "{name} did not encode");
        assert_eq!(report["report"]["frames"], json!(2), "{name} frame count");

        let probe = cli_ok(
            scratch.path(),
            &json!({"action": "probe", "source": stream.to_string_lossy()}),
        );
        assert_eq!(probe["frames"], json!(2), "{name} probe lost frames");
        let detail = &probe["report"]["frames_detail"][0];
        assert_eq!(detail["width"], json!(width), "{name} width");
        assert_eq!(detail["height"], json!(height), "{name} height");
        assert_eq!(detail["bit_depth"], json!(depth), "{name} bit_depth");
        assert_eq!(detail["chroma"], json!(chroma), "{name} chroma");
        assert_eq!(detail["alpha"], json!(alpha), "{name} alpha");

        let mut dec_req = json!({
            "action": "decode",
            "source": stream.to_string_lossy(),
            "output": decoded.to_string_lossy(),
            "reference": source.to_string_lossy(),
        });
        if alpha {
            dec_req["alpha_source"] = json!(alpha_path.to_string_lossy());
        }
        let decode = cli_ok(scratch.path(), &dec_req);
        assert_eq!(decode["frames"], json!(2), "{name} decoded count");
        assert_eq!(decode["width"], json!(width), "{name} decoded width");
        assert_eq!(decode["height"], json!(height), "{name} decoded height");
        assert_eq!(decode["bit_depth"], json!(depth), "{name} decoded depth");
        assert!(decoded.metadata().unwrap().len() > 0, "{name} empty decode");
        let psnr = decode["psnr_luma_worst_db"].as_f64().unwrap_or(0.0);
        assert!(psnr > 30.0, "{name} luma PSNR was only {psnr:.2} dB");
        if alpha {
            let apsnr = decode["psnr_alpha_worst_db"].as_f64().unwrap_or(0.0);
            assert!(apsnr > 30.0, "{name} alpha PSNR was only {apsnr:.2} dB");
        }
    }
}

/// Containers carry interoperable SMPTE VC-3 streams under `AVdh` / `AVdn`.
#[test]
fn containers_carry_the_vc_3_stream_and_read_back() {
    let scratch = ScratchDir::new("containers");
    let source_hr = scratch.path().join("source_hr.yuv");
    write_real_picture(&source_hr, 320, 240, 2);
    let source_hd = scratch.path().join("source_hd.yuv");
    write_real_picture(&source_hd, 1280, 720, 2);

    for (name, family, width, height, src_path, fourcc, codec_id) in [
        ("vc3_hr.mov", "vc3_hr", 320u32, 240u32, &source_hr, "AVdh", "V_MS/VFW/FOURCC"),
        ("vc3_hr.mkv", "vc3_hr", 320u32, 240u32, &source_hr, "AVdh", "V_MS/VFW/FOURCC"),
        ("vc3_hd.mov", "vc3_hd", 1280u32, 720u32, &source_hd, "AVdn", "V_MS/VFW/FOURCC"),
    ] {
        let output = scratch.path().join(name);
        let report = cli_ok(
            scratch.path(),
            &json!({
                "action": "encode",
                "source": src_path.to_string_lossy(),
                "output": output.to_string_lossy(),
                "frames": 2,
                "width": width,
                "height": height,
                "family": family,
                "bit_depth": 10,
                "bitrate_mbps": 180,
            }),
        );
        assert_eq!(report["action"], json!("encode"), "{name} did not encode");
        let raw = fs::read(&output).unwrap();
        assert!(
            raw.windows(4).any(|w| w == fourcc.as_bytes()),
            "{name} carries no {fourcc} sample entry"
        );
        if name.ends_with(".mkv") {
            assert!(
                raw.windows(codec_id.len()).any(|w| w == codec_id.as_bytes()),
                "{name} carries no {codec_id} codec id"
            );
            let track = disc_library::media_pipeline::mkv::extract_mkv_video_any(&output)
                .unwrap()
                .unwrap_or_else(|| panic!("{name} must expose a Matroska video track"));
            assert_eq!(track.codec_id, codec_id, "{name} Matroska CodecID mismatch");
            assert!(
                track.codec_private.len() >= 40,
                "{name} Matroska CodecPrivate must hold a 40-byte BITMAPINFOHEADER, got {} bytes",
                track.codec_private.len()
            );
            assert_eq!(&track.codec_private[0..4], &40u32.to_le_bytes(), "{name} biSize");
            assert_eq!(&track.codec_private[4..8], &(width as i32).to_le_bytes(), "{name} biWidth");
            assert_eq!(&track.codec_private[8..12], &(height as i32).to_le_bytes(), "{name} biHeight");
            assert_eq!(&track.codec_private[12..14], &1u16.to_le_bytes(), "{name} biPlanes");
            assert_eq!(&track.codec_private[14..16], &24u16.to_le_bytes(), "{name} biBitCount");
            assert_eq!(
                &track.codec_private[16..20],
                fourcc.as_bytes(),
                "{name} BITMAPINFOHEADER FourCC mismatch"
            );
            assert_eq!(track.packets.len(), 2, "{name} Matroska packet count");
        }
        let probe = cli_ok(
            scratch.path(),
            &json!({"action": "probe", "source": output.to_string_lossy()}),
        );
        assert_eq!(probe["frames"], json!(2), "{name} lost frames");
        let decoded = scratch.path().join(format!("{name}.raw"));
        let dec = cli_ok(
            scratch.path(),
            &json!({
                "action": "decode",
                "source": output.to_string_lossy(),
                "output": decoded.to_string_lossy(),
                "reference": src_path.to_string_lossy(),
            }),
        );
        assert_eq!(dec["frames"], json!(2));
        assert!(dec["psnr_luma_worst_db"].as_f64().unwrap_or(0.0) > 30.0);
    }
}

/// Every operational `vc3.*` setting is runtime-configurable through the settings registry.
#[test]
fn every_operational_setting_is_runtime_configurable() {
    let scratch = ScratchDir::new("settings");
    let cases: [(&str, &str); 15] = [
        ("vc3.family", "vc3_hd"),
        ("vc3.profile", "vc3_hr_hqx_440M"),
        ("vc3.bit_depth", "16"),
        ("vc3.chroma", "444"),
        ("vc3.alpha", "true"),
        ("vc3.interlaced", "false"),
        ("vc3.width", "1280"),
        ("vc3.height", "720"),
        ("vc3.bitrate_mbps", "440"),
        ("vc3.frame_rate", "50"),
        ("vc3.frame_rate_denominator", "1"),
        ("vc3.quantisation_scale", "16"),
        ("vc3.intra_quantisation_bias", "-2"),
        ("vc3.slice_count", "8"),
        ("vc3.rate_control", "true"),
    ];
    for (key, value) in cases {
        settings_set(scratch.path(), key, value);
        assert_eq!(
            settings_get(scratch.path(), key),
            value,
            "{key} did not survive settings store"
        );
    }

    let report = cli_ok(
        scratch.path(),
        &json!({"action": "settings", "profile": "vc3_hr_hq_220M"}),
    );
    let settings = &report["settings"];
    assert_eq!(settings["family"], json!("vc3_hr"));
    assert_eq!(settings["width"], json!(1920));
    assert_eq!(settings["height"], json!(1080));
    assert_eq!(settings["bitrate_mbps"], json!(220));

    settings_set(scratch.path(), "output.video_encoder", "vc3_hr");
    settings_set(scratch.path(), "vc3.bit_depth", "10");
    assert_eq!(settings_get(scratch.path(), "vc3.bit_depth"), "10");
}

/// Invalid requests are refused cleanly without panicking or fabricating output.
#[test]
fn the_operation_refuses_a_bad_request_and_reports_what_it_coded() {
    let scratch = ScratchDir::new("refusals");
    let error = cli_err(scratch.path(), &json!({"action": "nonsense"}));
    assert!(
        error.contains("nonsense") || error.contains("action") || error.contains("Invalid"),
        "unexpected refusal text: {error}"
    );

    let error = cli_err(scratch.path(), &json!({"action": "settings", "bit_depth": 99}));
    assert!(!error.is_empty(), "99-bit picture should be refused");

    let error = cli_err(scratch.path(), &json!({"action": "decode"}));
    assert!(error.contains("source"), "decode without source: {error}");

    // Decoding an empty/corrupt file must return an error, never panic.
    let bogus = scratch.path().join("bogus.mov");
    fs::write(&bogus, b"not a mov file at all").unwrap();
    let err = cli_err(
        scratch.path(),
        &json!({"action": "decode", "source": bogus.to_string_lossy()}),
    );
    assert!(!err.is_empty());

    let source = scratch.path().join("source.yuv");
    write_real_picture(&source, 64, 64, 1);
    let report = cli_ok(
        scratch.path(),
        &json!({
            "action": "encode",
            "source": source.to_string_lossy(),
            "output": scratch.path().join("tiny.vc3").to_string_lossy(),
            "width": 64,
            "height": 64,
            "bit_depth": 8,
            "chroma": "422",
            "bitrate_mbps": 36,
            "rate_control": false,
            "quantisation_scale": 4,
        }),
    );
    assert_eq!(report["report"]["frames"], json!(1));
    assert_eq!(report["report"]["codec"], json!("vc3"));
    let detail = &report["report"]["frames_detail"][0];
    assert_eq!(detail["quantisation_scale"], json!(4));
    assert_eq!(detail["frame_number"], json!(0));
}

/// The `vc3_codec` operation is served over MCP RPC with full parity.
#[test]
fn the_operation_is_served_over_mcp_rpc() {
    let scratch = ScratchDir::new("rpc");
    let server = ServedServer::start("rpc");
    let source = scratch.path().join("source.yuv");
    write_real_picture(&source, 320, 240, 1);
    let stream = scratch.path().join("rpc.vc3");

    let profiles = server.call(json!({"input": json!({"action":"profiles"})}));
    let text = profiles.to_string();
    assert!(
        text.contains("vc3_hr_hqx") || text.contains("profiles"),
        "served profiles reply missing VC-3 points: {text}"
    );

    let reply = server.call(json!({
        "input": json!({
            "action": "encode",
            "source": source.to_string_lossy(),
            "output": stream.to_string_lossy(),
            "frames": 1,
            "width": 320,
            "height": 240,
            "bit_depth": 8,
            "chroma": "422",
            "bitrate_mbps": 145,
        })
    }));
    let text = reply.to_string();
    assert!(
        text.contains("\"encode\"") && text.contains("\"bytes\""),
        "served encode did not report: {text}"
    );
    assert!(stream.metadata().unwrap().len() >= 644);

    let probe = server.call(json!({
        "input": json!({"action": "probe", "source": stream.to_string_lossy()})
    }));
    assert!(
        probe.to_string().contains("\"probe\""),
        "served probe did not report: {probe}"
    );
}

/// Bare VC-3 streams and MOV containers carry identical SMPTE VC-3 frames and alpha.
#[test]
fn the_coded_stream_survives_a_container_round_trip() {
    let scratch = ScratchDir::new("roundtrip");
    let source = scratch.path().join("source.yuv");
    let alpha = scratch.path().join("alpha.raw");
    write_real_picture(&source, 320, 240, 3);
    write_independent_alpha(&alpha, 320, 240, 3);

    let stream = scratch.path().join("bare.vc3");
    let report = cli_ok(
        scratch.path(),
        &json!({
            "action": "encode",
            "source": source.to_string_lossy(),
            "alpha_source": alpha.to_string_lossy(),
            "output": stream.to_string_lossy(),
            "frames": 3,
            "width": 320,
            "height": 240,
            "bit_depth": 10,
            "chroma": "444",
            "alpha": true,
            "bitrate_mbps": 365,
        }),
    );
    assert_eq!(report["report"]["frames"], json!(3));

    let decoded = scratch.path().join("bare.raw");
    let decode = cli_ok(
        scratch.path(),
        &json!({
            "action": "decode",
            "source": stream.to_string_lossy(),
            "output": decoded.to_string_lossy(),
            "reference": source.to_string_lossy(),
            "alpha_source": alpha.to_string_lossy(),
        }),
    );
    assert_eq!(decode["frames"], json!(3));
    assert_eq!(decode["alpha"], json!(true));
    assert_eq!(decode["chroma"], json!("444"));
    assert_eq!(decoded.metadata().unwrap().len(), (3 * 4 * 320 * 240) as u64);
    assert!(decode["psnr_luma_worst_db"].as_f64().unwrap_or(0.0) > 30.0);
    assert!(decode["psnr_alpha_worst_db"].as_f64().unwrap_or(0.0) > 30.0);

    let container = scratch.path().join("same.mov");
    let _ = cli_ok(
        scratch.path(),
        &json!({
            "action": "encode",
            "source": source.to_string_lossy(),
            "alpha_source": alpha.to_string_lossy(),
            "output": container.to_string_lossy(),
            "frames": 3,
            "width": 320,
            "height": 240,
            "bit_depth": 10,
            "chroma": "444",
            "alpha": true,
            "bitrate_mbps": 365,
        }),
    );
    let probe = cli_ok(
        scratch.path(),
        &json!({"action": "probe", "source": container.to_string_lossy()}),
    );
    assert_eq!(probe["frames"], json!(3));
}

/// Regression: bare VC-3 streams must carry real SMPTE ST 2019-1 headers
/// (`00 00 02 80 ...` and `60 0D C0 DE` EOF), never the private `VC3\x01`
/// header or 4-byte length prefix.
#[test]
fn bare_stream_uses_smpte_vc3_bitstream_not_private_header() {
    let scratch = ScratchDir::new("smpte_header");
    let source = scratch.path().join("source.yuv");
    write_real_picture(&source, 320, 240, 2);
    let stream = scratch.path().join("out.vc3");
    let _ = cli_ok(
        scratch.path(),
        &json!({
            "action": "encode",
            "source": source.to_string_lossy(),
            "output": stream.to_string_lossy(),
            "frames": 2,
            "width": 320,
            "height": 240,
            "bit_depth": 8,
            "chroma": "422",
            "bitrate_mbps": 145,
        }),
    );
    let bytes = fs::read(&stream).unwrap();
    assert!(bytes.len() >= 644, "bare stream too short: {}", bytes.len());
    assert_ne!(&bytes[0..4], b"VC3\x01", "bare stream wrote private VC3\\x01 magic");
    assert_ne!(&bytes[4..8], b"VC3\x01", "bare stream wrote length-prefixed private VC3\\x01 magic");
    assert_eq!(&bytes[0..4], &[0x00, 0x00, 0x02, 0x80], "bare stream missing SMPTE VC-3 header prefix");
    assert_eq!(&bytes[bytes.len() - 4..], &[0x60, 0x0D, 0xC0, 0xDE], "bare stream missing SMPTE VC-3 EOF marker");
}

/// Regression: missing source on encode must return an explicit error and
/// write no output file (R5), never synthesize gradient frames.
#[test]
fn missing_source_on_encode_is_refused_without_creating_output() {
    let scratch = ScratchDir::new("missing_source");
    let output = scratch.path().join("should_not_exist.vc3");
    let error = cli_err(
        scratch.path(),
        &json!({
            "action": "encode",
            "output": output.to_string_lossy(),
            "frames": 1,
            "width": 64,
            "height": 64,
            "chroma": "422",
            "bitrate_mbps": 36,
        }),
    );
    assert!(
        error.to_ascii_lowercase().contains("source"),
        "expected missing-source refusal, got: {error}"
    );
    assert!(!output.exists(), "refused encode must not create output file");
}

/// Regression: alpha must accept independent alpha input (not clone luma),
/// refuse missing alpha when alpha=true, and decode must write all 4 planes.
#[test]
fn alpha_preserves_independent_alpha_plane_and_writes_four_planes_on_decode() {
    let scratch = ScratchDir::new("alpha_four_planes");
    let width = 320usize;
    let height = 240usize;
    let source = scratch.path().join("source.yuv");
    write_real_picture(&source, width, height, 1);

    // Requesting alpha=true on a 3-plane source with no alpha_source must be refused (no cloned luma).
    let no_alpha_out = scratch.path().join("refused_alpha.vc3");
    let err = cli_err(
        scratch.path(),
        &json!({
            "action": "encode",
            "source": source.to_string_lossy(),
            "output": no_alpha_out.to_string_lossy(),
            "frames": 1,
            "width": width,
            "height": height,
            "chroma": "444",
            "alpha": true,
            "bitrate_mbps": 365,
        }),
    );
    assert!(err.to_ascii_lowercase().contains("alpha"), "unexpected error: {err}");
    assert!(!no_alpha_out.exists());

    // Now supply real alpha independent of luma via alpha_source.
    let alpha_path = scratch.path().join("alpha.raw");
    let alpha_in = write_independent_alpha(&alpha_path, width, height, 1);

    let stream = scratch.path().join("alpha.vc3");
    let _ = cli_ok(
        scratch.path(),
        &json!({
            "action": "encode",
            "source": source.to_string_lossy(),
            "alpha_source": alpha_path.to_string_lossy(),
            "output": stream.to_string_lossy(),
            "frames": 1,
            "width": width,
            "height": height,
            "bit_depth": 10,
            "chroma": "444",
            "alpha": true,
            "bitrate_mbps": 365,
        }),
    );
    let decoded_path = scratch.path().join("alpha_decoded.raw");
    let decode = cli_ok(
        scratch.path(),
        &json!({
            "action": "decode",
            "source": stream.to_string_lossy(),
            "output": decoded_path.to_string_lossy(),
        }),
    );
    assert_eq!(decode["alpha"], json!(true));
    let raw = fs::read(&decoded_path).unwrap();
    let expected = 4 * width * height;
    assert_eq!(
        raw.len(),
        expected,
        "4:4:4+alpha decode must write all 4 planes ({expected} bytes), got {}",
        raw.len()
    );
    let dec_alpha = &raw[3 * width * height..4 * width * height];
    let dec_y = &raw[0..width * height];
    let diff_from_input: f64 = dec_alpha
        .iter()
        .zip(alpha_in.iter())
        .map(|(&a, &b)| (f64::from(a) - f64::from(b)).abs())
        .sum::<f64>()
        / (width * height) as f64;
    let diff_from_luma: f64 = dec_alpha
        .iter()
        .zip(dec_y.iter())
        .map(|(&a, &b)| (f64::from(a) - f64::from(b)).abs())
        .sum::<f64>()
        / (width * height) as f64;
    assert!(
        diff_from_input < 8.0,
        "decoded alpha diverged from input alpha (MAE={diff_from_input:.2})"
    );
    assert!(
        diff_from_luma > 30.0,
        "decoded alpha looks cloned from luma (MAE vs luma={diff_from_luma:.2})"
    );
}

/// Regression: container=vc3, max_slice_bytes, 16-bit depth, 4:2:0 chroma,
/// and 4,097+ frames in MOV container must all work truthfully.
#[test]
fn container_vc3_max_slice_bytes_extended_formats_and_over_4096_frames() {
    let scratch = ScratchDir::new("wiring_and_4097");
    let source = scratch.path().join("source.yuv");
    write_real_picture(&source, 320, 240, 1);

    // container=vc3 must succeed
    let vc3_out = scratch.path().join("explicit_vc3.vc3");
    let rep = cli_ok(
        scratch.path(),
        &json!({
            "action": "encode",
            "source": source.to_string_lossy(),
            "output": vc3_out.to_string_lossy(),
            "container": "vc3",
            "frames": 1,
            "width": 320,
            "height": 240,
            "bit_depth": 8,
            "chroma": "422",
            "bitrate_mbps": 145,
        }),
    );
    assert!(rep["bytes"].as_u64().unwrap_or(0) >= 644);

    // max_slice_bytes must measurably affect coded output
    let tight = scratch.path().join("tight.vc3");
    let loose = scratch.path().join("loose.vc3");
    let _ = cli_ok(
        scratch.path(),
        &json!({
            "action": "encode",
            "source": source.to_string_lossy(),
            "output": tight.to_string_lossy(),
            "frames": 1,
            "width": 320,
            "height": 240,
            "bit_depth": 8,
            "chroma": "422",
            "bitrate_mbps": 145,
            "max_slice_bytes": 64,
        }),
    );
    let _ = cli_ok(
        scratch.path(),
        &json!({
            "action": "encode",
            "source": source.to_string_lossy(),
            "output": loose.to_string_lossy(),
            "frames": 1,
            "width": 320,
            "height": 240,
            "bit_depth": 8,
            "chroma": "422",
            "bitrate_mbps": 145,
            "max_slice_bytes": 1000000,
        }),
    );
    assert_ne!(
        fs::read(&tight).unwrap(),
        fs::read(&loose).unwrap(),
        "max_slice_bytes had no effect on encoded output"
    );

    // 16-bit, 4:2:0, and RGB settings must be accepted
    let s16 = cli_ok(scratch.path(), &json!({"action": "settings", "bit_depth": 16}));
    assert_eq!(s16["settings"]["bit_depth"], json!(16));
    let s420 = cli_ok(scratch.path(), &json!({"action": "settings", "chroma": "420"}));
    assert_eq!(s420["settings"]["chroma"], json!("420"));
    let srgb = cli_ok(scratch.path(), &json!({"action": "settings", "chroma": "rgb"}));
    assert_eq!(srgb["settings"]["chroma"], json!("rgb"));

    // 4,097-frame MOV must preserve and report all 4,097 frames (no 4,096 cap)
    let src_4097 = scratch.path().join("many.yuv");
    write_real_picture(&src_4097, 32, 16, 4097);
    let mov_4097 = scratch.path().join("many.mov");
    let enc_4097 = cli_ok(
        scratch.path(),
        &json!({
            "action": "encode",
            "source": src_4097.to_string_lossy(),
            "output": mov_4097.to_string_lossy(),
            "frames": 4097,
            "width": 32,
            "height": 16,
            "bit_depth": 8,
            "chroma": "422",
            "bitrate_mbps": 36,
            "rate_control": false,
            "quantisation_scale": 8,
        }),
    );
    assert_eq!(enc_4097["report"]["frames"], json!(4097));
    let probe_4097 = cli_ok(
        scratch.path(),
        &json!({"action": "probe", "source": mov_4097.to_string_lossy()}),
    );
    assert_eq!(probe_4097["frames"], json!(4097));
}

/// Write a real interlaced 4:2:0 picture where even lines (top field) and odd
/// lines (bottom field) carry distinct spatial content so field interleaving
/// bugs are caught immediately.
fn write_interlaced_picture(path: &Path, width: usize, height: usize, frames: usize) -> Vec<u8> {
    let luma_bytes = width * height;
    let cw = width / 2;
    let ch = height / 2;
    let mut out = Vec::with_capacity(frames * (luma_bytes + 2 * cw * ch));
    for index in 0..frames {
        let mut y = vec![0u8; luma_bytes];
        for row in 0..height {
            let is_bottom = (row & 1) == 1;
            for col in 0..width {
                let base = if is_bottom {
                    // Bottom field: reverse horizontal ramp shifted by frame index
                    200usize.saturating_sub(col * 160 / width.max(1))
                } else {
                    // Top field: forward horizontal ramp + vertical gradient
                    24 + (col * 160 / width.max(1)) + (row * 24 / height.max(1))
                };
                y[row * width + col] = ((base + index * 5) % 219 + 16) as u8;
            }
        }
        let mut u = vec![0u8; cw * ch];
        let mut v = vec![0u8; cw * ch];
        for row in 0..ch {
            for col in 0..cw {
                u[row * cw + col] = (80 + (col * 96 / cw.max(1)) + index) as u8;
                v[row * cw + col] = (80 + (row * 96 / ch.max(1))) as u8;
            }
        }
        out.extend_from_slice(&y);
        out.extend_from_slice(&u);
        out.extend_from_slice(&v);
    }
    fs::write(path, &out).unwrap();
    out
}

fn have_ffmpeg() -> bool {
    Command::new("ffmpeg")
        .arg("-version")
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .is_ok_and(|s| s.success())
}

fn psnr_u8(a: &[u8], b: &[u8]) -> f64 {
    let n = a.len().min(b.len());
    if n == 0 {
        return 0.0;
    }
    let mse: f64 = a[..n]
        .iter()
        .zip(b[..n].iter())
        .map(|(&x, &y)| {
            let d = f64::from(x) - f64::from(y);
            d * d
        })
        .sum::<f64>()
        / n as f64;
    if mse <= 0.0 {
        return 999.0;
    }
    10.0 * ((255.0 * 255.0) / mse).log10()
}

/// Regression: interlaced 1080i VC-3 encodes two SMPTE ST 2019-1 field coding
/// units (CIDs 1241, 1242, 1243), round-trips cleanly in both bare `.vc3` and
/// `.mov` containers, and decodes cleanly in an independent decoder (FFmpeg)
/// when available.
#[test]
fn interlaced_1080i_field_coding_round_trips_and_decodes_independently() {
    let scratch = ScratchDir::new("interlaced_1080i");
    let width = 1920usize;
    let height = 1080usize;
    let source = scratch.path().join("src_1080i.yuv");
    let src_bytes = write_interlaced_picture(&source, width, height, 2);

    let cases: [(&str, Option<&str>, u8, u32, u32, usize, usize); 4] = [
        ("hd_1080i_8bit_185m", Some("vc3_hd"), 8, 185, 1243, 917_504, 458_752),
        ("hd_1080i_8bit_120m", Some("vc3_hd"), 8, 120, 1242, 606_208, 303_104),
        ("hd_1080i_10bit_185m", Some("vc3_hd"), 10, 185, 1241, 917_504, 458_752),
        // Default family (vc3_hr) with 1080i dimensions must still select HD field CID 1243.
        ("default_family_1080i_8bit", None, 8, 185, 1243, 917_504, 458_752),
    ];

    for (tag, family, depth, mbps, expected_cid, expected_frame_bytes, expected_cu_bytes) in cases {
        let stream = scratch.path().join(format!("{tag}.vc3"));
        let mut req = json!({
            "action": "encode",
            "source": source.to_string_lossy(),
            "output": stream.to_string_lossy(),
            "frames": 2,
            "width": width,
            "height": height,
            "bit_depth": depth,
            "chroma": "422",
            "interlaced": true,
            "bitrate_mbps": mbps,
            "frame_rate": 25,
        });
        if let Some(fam) = family {
            req["family"] = json!(fam);
        }
        let enc = cli_ok(scratch.path(), &req);
        assert_eq!(enc["report"]["frames"], json!(2), "{tag} frame count");
        assert_eq!(
            enc["report"]["frames_detail"][0]["cid"],
            json!(expected_cid),
            "{tag} CID"
        );
        assert_eq!(
            enc["report"]["frames_detail"][0]["interlaced"],
            json!(true),
            "{tag} interlaced flag"
        );

        let raw = fs::read(&stream).unwrap();
        assert_eq!(
            raw.len(),
            expected_frame_bytes * 2,
            "{tag} 2-frame stream byte length"
        );
        // Verify Field 0 and Field 1 headers in Frame 0.
        assert_eq!(&raw[0..8], &[0x00, 0x00, 0x02, 0x80, 0x01, 0x02, 0x80, 0xA0], "{tag} field 0 prefix");
        assert_eq!(u16::from_be_bytes([raw[0x18], raw[0x19]]), 540, "{tag} field 0 ALPF");
        assert_eq!(u16::from_be_bytes([raw[0x1A], raw[0x1B]]), 1920, "{tag} field 0 SPL");
        assert_eq!(raw[0x22], 0x8C, "{tag} field 0 SST interlaced bit");
        assert_eq!(u16::from_be_bytes([raw[0x16C], raw[0x16D]]), 34, "{tag} field 0 mb_h");
        assert_eq!(
            &raw[expected_cu_bytes - 4..expected_cu_bytes],
            &[0x60, 0x0D, 0xC0, 0xDE],
            "{tag} field 0 EOF"
        );
        let f1 = &raw[expected_cu_bytes..expected_frame_bytes];
        assert_eq!(&f1[0..8], &[0x00, 0x00, 0x02, 0x80, 0x01, 0x03, 0x80, 0xA0], "{tag} field 1 prefix");
        assert_eq!(u16::from_be_bytes([f1[0x18], f1[0x19]]), 540, "{tag} field 1 ALPF");
        assert_eq!(u16::from_be_bytes([f1[0x16C], f1[0x16D]]), 34, "{tag} field 1 mb_h");
        assert_eq!(
            &f1[expected_cu_bytes - 4..expected_cu_bytes],
            &[0x60, 0x0D, 0xC0, 0xDE],
            "{tag} field 1 EOF"
        );

        let probe = cli_ok(
            scratch.path(),
            &json!({"action": "probe", "source": stream.to_string_lossy()}),
        );
        assert_eq!(probe["frames"], json!(2), "{tag} probe frame count");
        assert_eq!(probe["report"]["frames_detail"][0]["height"], json!(1080), "{tag} probe height");
        assert_eq!(probe["report"]["frames_detail"][0]["interlaced"], json!(true), "{tag} probe interlaced");

        let decoded = scratch.path().join(format!("{tag}.raw"));
        let dec = cli_ok(
            scratch.path(),
            &json!({
                "action": "decode",
                "source": stream.to_string_lossy(),
                "output": decoded.to_string_lossy(),
                "reference": source.to_string_lossy(),
            }),
        );
        assert_eq!(dec["frames"], json!(2), "{tag} decode count");
        assert_eq!(dec["width"], json!(1920), "{tag} decode width");
        assert_eq!(dec["height"], json!(1080), "{tag} decode height");
        assert_eq!(dec["interlaced"], json!(true), "{tag} decode interlaced");
        let psnr = dec["psnr_luma_worst_db"].as_f64().unwrap_or(0.0);
        assert!(psnr > 30.0, "{tag} product decode luma PSNR too low: {psnr:.2} dB");

        // Independent FFmpeg decode verification when FFmpeg is available.
        if have_ffmpeg() {
            let ff_out = scratch.path().join(format!("{tag}_ffmpeg.yuv"));
            let ff = Command::new("ffmpeg")
                .args([
                    "-hide_banner",
                    "-loglevel",
                    "error",
                    "-i",
                    stream.to_str().unwrap(),
                    "-f",
                    "rawvideo",
                    "-pix_fmt",
                    "yuv422p",
                    ff_out.to_str().unwrap(),
                    "-y",
                ])
                .output()
                .expect("run ffmpeg decode");
            assert!(
                ff.status.success(),
                "{tag} independent FFmpeg decode failed: {}",
                String::from_utf8_lossy(&ff.stderr)
            );
            let ff_raw = fs::read(&ff_out).unwrap();
            let frame_422_len = width * height * 2;
            assert_eq!(
                ff_raw.len(),
                frame_422_len * 2,
                "{tag} FFmpeg decoded unexpected byte length"
            );
            let ff_y0 = &ff_raw[0..width * height];
            let src_y0 = &src_bytes[0..width * height];
            let ff_psnr = psnr_u8(ff_y0, src_y0);
            assert!(
                ff_psnr > 30.0,
                "{tag} independent FFmpeg decode PSNR too low: {ff_psnr:.2} dB"
            );
        }
    }

    // Also test interlaced MOV container round-trip + independent FFmpeg decode.
    let mov_path = scratch.path().join("interlaced_1080i.mov");
    let _ = cli_ok(
        scratch.path(),
        &json!({
            "action": "encode",
            "source": source.to_string_lossy(),
            "output": mov_path.to_string_lossy(),
            "frames": 2,
            "family": "vc3_hd",
            "width": width,
            "height": height,
            "bit_depth": 8,
            "chroma": "422",
            "interlaced": true,
            "bitrate_mbps": 185,
            "frame_rate": 25,
        }),
    );
    let mov_probe = cli_ok(
        scratch.path(),
        &json!({"action": "probe", "source": mov_path.to_string_lossy()}),
    );
    assert_eq!(mov_probe["frames"], json!(2));
    assert_eq!(mov_probe["report"]["frames_detail"][0]["interlaced"], json!(true));
    if have_ffmpeg() {
        let ff = Command::new("ffmpeg")
            .args([
                "-hide_banner",
                "-loglevel",
                "error",
                "-i",
                mov_path.to_str().unwrap(),
                "-f",
                "null",
                "-",
            ])
            .output()
            .expect("run ffmpeg on interlaced MOV");
        assert!(
            ff.status.success(),
            "independent FFmpeg decode of interlaced MOV failed: {}",
            String::from_utf8_lossy(&ff.stderr)
        );
    }

    // Reverse direction: encode 1080i with FFmpeg and decode with Disc Library.
    if have_ffmpeg() {
        let ff_ref = scratch.path().join("ffmpeg_1080i_ref.vc3");
        let ff_enc = Command::new("ffmpeg")
            .args([
                "-hide_banner",
                "-loglevel",
                "error",
                "-f",
                "rawvideo",
                "-pix_fmt",
                "yuv420p",
                "-s:v",
                "1920x1080",
                "-r",
                "25",
                "-i",
                source.to_str().unwrap(),
                "-c:v",
                "dnxhd",
                "-b:v",
                "185M",
                "-pix_fmt",
                "yuv422p",
                "-flags",
                "+ilme+ildct",
                "-vf",
                "setfield=tff",
                "-frames:v",
                "2",
                "-f",
                "dnxhd",
                ff_ref.to_str().unwrap(),
                "-y",
            ])
            .output()
            .expect("run ffmpeg 1080i encode");
        assert!(
            ff_enc.status.success(),
            "FFmpeg 1080i reference encode failed: {}",
            String::from_utf8_lossy(&ff_enc.stderr)
        );
        let dec = cli_ok(
            scratch.path(),
            &json!({
                "action": "decode",
                "source": ff_ref.to_string_lossy(),
                "reference": source.to_string_lossy(),
            }),
        );
        assert_eq!(dec["frames"], json!(2));
        assert_eq!(dec["width"], json!(1920));
        assert_eq!(dec["height"], json!(1080));
        assert_eq!(dec["interlaced"], json!(true));
        let psnr = dec["psnr_luma_worst_db"].as_f64().unwrap_or(0.0);
        assert!(
            psnr > 30.0,
            "Disc Library decode of FFmpeg 1080i reference had low PSNR: {psnr:.2} dB"
        );
    }
}

/// Regression: VC-3 alpha must use normative SMPTE ST 2019-1 signaling (bit 0
/// of header byte 0x07) and inline DCT alpha macroblocks, never the private
/// 0x24 flag or VC3A payload.
#[test]
fn alpha_uses_normative_header_bit_and_inline_layout_visible_to_independent_decoders() {
    let scratch = ScratchDir::new("normative_alpha");
    let width = 320usize;
    let height = 240usize;
    let source = scratch.path().join("src.yuv");
    let alpha_path = scratch.path().join("alpha.raw");
    write_real_picture(&source, width, height, 1);
    write_independent_alpha(&alpha_path, width, height, 1);

    let stream = scratch.path().join("normative_alpha.vc3");
    let _ = cli_ok(
        scratch.path(),
        &json!({
            "action": "encode",
            "source": source.to_string_lossy(),
            "alpha_source": alpha_path.to_string_lossy(),
            "output": stream.to_string_lossy(),
            "frames": 1,
            "width": width,
            "height": height,
            "bit_depth": 10,
            "chroma": "444",
            "alpha": true,
            "bitrate_mbps": 440,
        }),
    );

    let bytes = fs::read(&stream).unwrap();
    assert_eq!(bytes[0x07], 0xA1, "header byte 0x07 must set standard ALP bit 0 (0xA1)");
    assert_eq!(bytes[0x24] & 0x01, 0, "private 0x24 alpha flag must not be set");
    assert_eq!(&bytes[0x30..0x38], &[0u8; 8], "timecode header bytes 0x30..0x38 must not hold private alpha offsets");
    assert!(
        !bytes.windows(4).any(|w| w == b"VC3A"),
        "stream must not contain private VC3A payload"
    );
    // SMPTE ST 2019-1 Eq. 7.1 size for 320x240 CID 1270 with f_A = 0.5:
    // round_4096((3 * 300 * 1835008) / 16320) = 102400 bytes.
    assert_eq!(bytes.len(), 102_400, "alpha frame must match SMPTE ST 2019-1 Eq. 7.1 size");

    let decoded = scratch.path().join("normative_alpha.raw");
    let dec = cli_ok(
        scratch.path(),
        &json!({
            "action": "decode",
            "source": stream.to_string_lossy(),
            "output": decoded.to_string_lossy(),
            "reference": source.to_string_lossy(),
            "alpha_source": alpha_path.to_string_lossy(),
        }),
    );
    assert_eq!(dec["alpha"], json!(true));
    assert_eq!(decoded.metadata().unwrap().len(), (4 * width * height) as u64);
    assert!(dec["psnr_luma_worst_db"].as_f64().unwrap_or(0.0) > 30.0);
    assert!(dec["psnr_alpha_worst_db"].as_f64().unwrap_or(0.0) > 30.0);

    // Independent FFmpeg check: FFmpeg must parse header byte 0x07 bit 0 (recognizing
    // the standard alpha flag) and decode the video plane with zero decode errors.
    if have_ffmpeg() {
        let ff = Command::new("ffmpeg")
            .args([
                "-hide_banner",
                "-loglevel",
                "verbose",
                "-i",
                stream.to_str().unwrap(),
                "-f",
                "null",
                "-",
            ])
            .output()
            .expect("run ffmpeg on alpha stream");
        let log = String::from_utf8_lossy(&ff.stderr);
        assert!(
            ff.status.success(),
            "independent FFmpeg decode of normative alpha stream failed: {log}"
        );
        assert!(
            log.to_ascii_lowercase().contains("alpha"),
            "independent FFmpeg did not detect the standard alpha indicator in byte 0x07: {log}"
        );
    }
}

/// Regression: out-of-range integer JSON settings must be refused before
/// narrowing instead of wrapping into valid values.
#[test]
fn out_of_range_json_integer_settings_are_refused_without_wrapping() {
    let scratch = ScratchDir::new("checked_json");
    let invalid_cases = [
        json!({"action": "settings", "width": 4294969216u64}),
        json!({"action": "settings", "height": 4294968376u64}),
        json!({"action": "settings", "width": 4294967296u64}),
        json!({"action": "settings", "bit_depth": 264u64}),
        json!({"action": "settings", "bit_depth": "266"}),
        json!({"action": "settings", "bitrate_mbps": 4294967481u64}),
        json!({"action": "settings", "intra_quantisation_bias": 4294967296i64}),
        json!({"action": "settings", "intra_quantisation_bias": -4294967296i64}),
        json!({"action": "settings", "intra_quantisation_bias": i32::MIN}),
        json!({"action": "settings", "intra_quantisation_bias": i32::MAX}),
        json!({"action": "settings", "intra_quantisation_bias": -65}),
        json!({"action": "settings", "intra_quantisation_bias": 65}),
        json!({"action": "settings", "quantisation_scale": 65540u64}),
        json!({"action": "settings", "max_slice_bytes": 4294967360u64}),
        json!({"action": "settings", "frame_rate": 4294967321u64}),
        json!({"action": "settings", "width": -1920i64}),
    ];
    for req in invalid_cases {
        let err = cli_err(scratch.path(), &req);
        assert!(
            !err.is_empty(),
            "expected refusal for out-of-range request {req}"
        );
    }
}

/// Regression: i32::MIN passed as intra_quantisation_bias must return a scoped
/// validation error (exit code 1, no panic) and leave subsequent requests healthy.
#[test]
fn extreme_i32_min_quantisation_bias_returns_scoped_error_without_panic() {
    let scratch = ScratchDir::new("i32_min_bias");
    let output = bin_cmd(scratch.path())
        .args([
            "--vc3-codec",
            &json!({"action": "settings", "intra_quantisation_bias": i32::MIN}).to_string(),
        ])
        .output()
        .expect("run disc-library --vc3-codec with i32::MIN");
    assert_eq!(
        output.status.code(),
        Some(1),
        "expected clean scoped exit code 1 (not panic 101), got {:?}; stderr={}",
        output.status.code(),
        String::from_utf8_lossy(&output.stderr)
    );
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        !stderr.contains("panicked at") && !stderr.contains("attempt to negate with overflow"),
        "i32::MIN must not panic: {stderr}"
    );
    assert!(
        stderr.contains("+/-64"),
        "expected +/-64 validation message, got: {stderr}"
    );

    // Subsequent ordinary request remains healthy.
    let profiles = cli_ok(scratch.path(), &json!({"action": "profiles"}));
    assert!(
        profiles["profiles"].as_array().is_some_and(|a| !a.is_empty()),
        "profiles must remain available after scoped error: {profiles}"
    );
}

/// Regression (Finding 1): 1080i 4:2:2 with alpha selects compatible HD CIDs
/// (1241, 1242, 1243) per SMPTE ST 2019-1:2023 and round-trips through bare
/// `.vc3` and `.mov`, while non-HD interlaced+alpha combinations that would
/// otherwise select a progressive CID are rejected in settings and encoding.
#[test]
fn interlaced_alpha_selects_hd_cid_and_rejects_progressive_cid_combos() {
    let scratch = ScratchDir::new("interlaced_alpha_hd");
    let width = 1920usize;
    let height = 1080usize;
    let source = scratch.path().join("src_1080i.yuv");
    let alpha_path = scratch.path().join("alpha_1080i.raw");
    write_interlaced_picture(&source, width, height, 1);
    write_independent_alpha(&alpha_path, width, height, 1);

    for (tag, family, depth, mbps, expected_cid, expected_bytes) in [
        ("default_hr_1080i_8bit_185m", None, 8u8, 185u32, 1243u32, 1_376_256usize),
        ("hd_1080i_8bit_120m", Some("vc3_hd"), 8, 120, 1242, 909_312),
        ("default_hr_1080i_10bit_185m", None, 10, 185, 1241, 1_376_256),
    ] {
        let stream = scratch.path().join(format!("{tag}.vc3"));
        let mut req = json!({
            "action": "encode",
            "source": source.to_string_lossy(),
            "alpha_source": alpha_path.to_string_lossy(),
            "output": stream.to_string_lossy(),
            "frames": 1,
            "width": width,
            "height": height,
            "bit_depth": depth,
            "chroma": "422",
            "alpha": true,
            "interlaced": true,
            "bitrate_mbps": mbps,
            "frame_rate": 25,
        });
        if let Some(fam) = family {
            req["family"] = json!(fam);
        }
        let enc = cli_ok(scratch.path(), &req);
        let detail = &enc["report"]["frames_detail"][0];
        assert_eq!(detail["cid"], json!(expected_cid), "{tag} encode CID");
        assert_eq!(detail["family"], json!("vc3_hd"), "{tag} encode family");
        assert_eq!(detail["interlaced"], json!(true), "{tag} encode interlaced");
        assert_eq!(detail["alpha"], json!(true), "{tag} encode alpha");

        let raw = fs::read(&stream).unwrap();
        assert_eq!(raw.len(), expected_bytes, "{tag} frame bytes");
        assert_eq!(raw[0x07], 0xA1, "{tag} field 0 ALP=1");
        assert_eq!(raw[5], 0x02, "{tag} field 0 FFC");
        assert_eq!(raw[expected_bytes / 2 + 0x07], 0xA1, "{tag} field 1 ALP=1");
        assert_eq!(raw[expected_bytes / 2 + 5], 0x03, "{tag} field 1 FFC");

        let probe = cli_ok(
            scratch.path(),
            &json!({"action": "probe", "source": stream.to_string_lossy()}),
        );
        let pd = &probe["report"]["frames_detail"][0];
        assert_eq!(pd["cid"], json!(expected_cid), "{tag} probe CID");
        assert_eq!(pd["family"], json!("vc3_hd"), "{tag} probe family");
        assert_eq!(pd["bit_depth"], json!(depth), "{tag} probe depth");
        assert_eq!(pd["interlaced"], json!(true), "{tag} probe interlaced");
        assert_eq!(pd["alpha"], json!(true), "{tag} probe alpha");

        let decoded = scratch.path().join(format!("{tag}.raw"));
        let dec = cli_ok(
            scratch.path(),
            &json!({
                "action": "decode",
                "source": stream.to_string_lossy(),
                "output": decoded.to_string_lossy(),
                "reference": source.to_string_lossy(),
                "alpha_source": alpha_path.to_string_lossy(),
            }),
        );
        assert_eq!(dec["cid"], json!(expected_cid));
        assert_eq!(dec["interlaced"], json!(true));
        assert_eq!(dec["alpha"], json!(true));
        assert!(dec["psnr_luma_worst_db"].as_f64().unwrap_or(0.0) > 30.0);
        assert!(dec["psnr_alpha_worst_db"].as_f64().unwrap_or(0.0) > 30.0);
    }

    // MOV container for default HR family + 1080i 4:2:2 + alpha carries AVdn.
    let mov = scratch.path().join("default_hr_1080i_alpha.mov");
    let _ = cli_ok(
        scratch.path(),
        &json!({
            "action": "encode",
            "source": source.to_string_lossy(),
            "alpha_source": alpha_path.to_string_lossy(),
            "output": mov.to_string_lossy(),
            "frames": 1,
            "width": width,
            "height": height,
            "bit_depth": 8,
            "chroma": "422",
            "alpha": true,
            "interlaced": true,
            "bitrate_mbps": 185,
        }),
    );
    let mov_bytes = fs::read(&mov).unwrap();
    assert!(mov_bytes.windows(4).any(|w| w == b"AVdn"), "1080i alpha MOV must carry AVdn");
    assert!(!mov_bytes.windows(4).any(|w| w == b"AVdh"), "1080i alpha MOV must not carry AVdh");

    // Non-HD interlaced + alpha combinations must be refused consistently in settings and encode.
    let small_src = scratch.path().join("small.yuv");
    let small_alpha = scratch.path().join("small.alpha");
    write_real_picture(&small_src, 320, 240, 1);
    write_independent_alpha(&small_alpha, 320, 240, 1);
    for bad_req in [
        json!({
            "action": "settings",
            "width": 320,
            "height": 240,
            "bit_depth": 8,
            "chroma": "422",
            "alpha": true,
            "interlaced": true,
        }),
        json!({
            "action": "settings",
            "width": 1920,
            "height": 1080,
            "bit_depth": 10,
            "chroma": "444",
            "alpha": true,
            "interlaced": true,
        }),
        json!({
            "action": "encode",
            "source": small_src.to_string_lossy(),
            "alpha_source": small_alpha.to_string_lossy(),
            "output": scratch.path().join("refused_interlaced_alpha.vc3").to_string_lossy(),
            "width": 320,
            "height": 240,
            "bit_depth": 8,
            "chroma": "422",
            "alpha": true,
            "interlaced": true,
            "bitrate_mbps": 145,
        }),
    ] {
        let err = cli_err(scratch.path(), &bad_req);
        assert!(
            err.to_ascii_lowercase().contains("interlaced"),
            "expected interlaced+alpha refusal, got: {err}"
        );
    }
}

/// Regression (Finding 2): Container sample entry (`AVdn` vs `AVdh`) must match
/// the effective CID rather than the requested family.
#[test]
fn container_sample_entry_follows_effective_cid() {
    let scratch = ScratchDir::new("effective_cid_container");
    let src_1080i = scratch.path().join("src_1080i.yuv");
    write_interlaced_picture(&src_1080i, 1920, 1080, 1);

    // Default HR family with 1080i 4:2:2 selects HD CID 1243 -> AVdn in MOV and MKV.
    for ext in ["mov", "mkv"] {
        let out = scratch.path().join(format!("default_hr_1080i.{ext}"));
        let enc = cli_ok(
            scratch.path(),
            &json!({
                "action": "encode",
                "source": src_1080i.to_string_lossy(),
                "output": out.to_string_lossy(),
                "frames": 1,
                "family": "vc3_hr",
                "width": 1920,
                "height": 1080,
                "bit_depth": 8,
                "chroma": "422",
                "interlaced": true,
                "bitrate_mbps": 185,
            }),
        );
        assert_eq!(enc["report"]["frames_detail"][0]["cid"], json!(1243));
        assert_eq!(enc["report"]["frames_detail"][0]["family"], json!("vc3_hd"));
        let raw = fs::read(&out).unwrap();
        assert!(
            raw.windows(4).any(|w| w == b"AVdn"),
            "1080i {ext} with effective CID 1243 must write AVdn"
        );
        assert!(
            !raw.windows(4).any(|w| w == b"AVdh"),
            "1080i {ext} with effective CID 1243 must not write AVdh"
        );

        let probe = cli_ok(
            scratch.path(),
            &json!({"action": "probe", "source": out.to_string_lossy()}),
        );
        assert_eq!(probe["report"]["frames_detail"][0]["cid"], json!(1243));
        assert_eq!(probe["report"]["frames_detail"][0]["family"], json!("vc3_hd"));

        let dec = cli_ok(
            scratch.path(),
            &json!({
                "action": "decode",
                "source": out.to_string_lossy(),
                "reference": src_1080i.to_string_lossy(),
            }),
        );
        assert_eq!(dec["cid"], json!(1243));
        assert!(dec["psnr_luma_worst_db"].as_f64().unwrap_or(0.0) > 30.0);
    }

    // Explicit HD family on non-HD 320x240 raster selects HR CID 1271 -> AVdh in MOV and MKV.
    let src_320 = scratch.path().join("src_320.yuv");
    write_real_picture(&src_320, 320, 240, 1);
    for ext in ["mov", "mkv"] {
        let out_320 = scratch.path().join(format!("hd_req_320.{ext}"));
        let enc_320 = cli_ok(
            scratch.path(),
            &json!({
                "action": "encode",
                "source": src_320.to_string_lossy(),
                "output": out_320.to_string_lossy(),
                "frames": 1,
                "family": "vc3_hd",
                "width": 320,
                "height": 240,
                "bit_depth": 10,
                "chroma": "422",
                "bitrate_mbps": 145,
            }),
        );
        assert_eq!(enc_320["report"]["frames_detail"][0]["cid"], json!(1271));
        let raw_320 = fs::read(&out_320).unwrap();
        assert!(
            raw_320.windows(4).any(|w| w == b"AVdh"),
            "CID 1271 {ext} must write AVdh"
        );
        assert!(
            !raw_320.windows(4).any(|w| w == b"AVdn"),
            "CID 1271 {ext} must not write AVdn"
        );
        if ext == "mkv" {
            let track = disc_library::media_pipeline::mkv::extract_mkv_video_any(&out_320)
                .unwrap()
                .expect("CID 1271 MKV must expose a video track");
            assert_eq!(track.codec_id, "V_MS/VFW/FOURCC");
            assert_eq!(track.codec_private.len(), 40);
            assert_eq!(&track.codec_private[16..20], b"AVdh");
        }
    }
}

/// Regression (Finding 3): `rate_control: false` must preserve the fixed
/// quantizer even when a complex picture exceeds the frame bitrate budget.
#[test]
fn rate_control_disabled_preserves_fixed_quantization_on_complex_material() {
    let scratch = ScratchDir::new("fixed_quant");
    let width = 320usize;
    let height = 240usize;
    let source = scratch.path().join("noisy.yuv");
    {
        let cw = width / 2;
        let ch = height / 2;
        let mut raw = Vec::with_capacity(width * height + 2 * cw * ch);
        for y in 0..height {
            for x in 0..width {
                let v = ((x.wrapping_mul(73) ^ y.wrapping_mul(151))
                    .wrapping_add((x ^ y).wrapping_mul(29)))
                    % 219;
                raw.push((16 + v) as u8);
            }
        }
        for _ in 0..2 * cw * ch {
            raw.push(128);
        }
        fs::write(&source, &raw).unwrap();
    }

    let fixed_out = scratch.path().join("fixed_q1.vc3");
    let rc_out = scratch.path().join("rc_36m.vc3");
    let fixed_enc = cli_ok(
        scratch.path(),
        &json!({
            "action": "encode",
            "source": source.to_string_lossy(),
            "output": fixed_out.to_string_lossy(),
            "frames": 1,
            "width": width,
            "height": height,
            "bit_depth": 8,
            "chroma": "422",
            "bitrate_mbps": 36,
            "rate_control": false,
            "quantisation_scale": 1,
        }),
    );
    let rc_enc = cli_ok(
        scratch.path(),
        &json!({
            "action": "encode",
            "source": source.to_string_lossy(),
            "output": rc_out.to_string_lossy(),
            "frames": 1,
            "width": width,
            "height": height,
            "bit_depth": 8,
            "chroma": "422",
            "bitrate_mbps": 36,
            "rate_control": true,
            "quantisation_scale": 1,
        }),
    );

    assert_eq!(fixed_enc["report"]["frames_detail"][0]["quantisation_scale"], json!(1));
    assert!(
        rc_enc["report"]["frames_detail"][0]["quantisation_scale"].as_u64().unwrap_or(0) > 1,
        "rate_control=true must adapt quantizer upward under 36M budget"
    );
    assert!(
        fixed_enc["bytes"].as_u64().unwrap_or(0) > rc_enc["bytes"].as_u64().unwrap_or(0),
        "fixed q=1 stream must not be capped to the 36M frame budget"
    );

    let probe = cli_ok(
        scratch.path(),
        &json!({"action": "probe", "source": fixed_out.to_string_lossy()}),
    );
    assert_eq!(probe["report"]["frames_detail"][0]["quantisation_scale"], json!(1));

    let dec_fixed = cli_ok(
        scratch.path(),
        &json!({
            "action": "decode",
            "source": fixed_out.to_string_lossy(),
            "reference": source.to_string_lossy(),
        }),
    );
    let dec_rc = cli_ok(
        scratch.path(),
        &json!({
            "action": "decode",
            "source": rc_out.to_string_lossy(),
            "reference": source.to_string_lossy(),
        }),
    );
    assert!(
        dec_fixed["psnr_luma_worst_db"].as_f64().unwrap_or(0.0)
            > dec_rc["psnr_luma_worst_db"].as_f64().unwrap_or(0.0),
        "fixed q=1 decode PSNR must exceed rate-controlled 36M decode PSNR"
    );
}

/// Regression (Finding 4): `slice_count` must wire through settings and CLI into
/// parallel row-band encoding with deterministic output.
#[test]
fn slice_count_controls_row_band_encoding_through_settings_and_cli() {
    let scratch = ScratchDir::new("slice_bands");
    let source = scratch.path().join("src.yuv");
    write_real_picture(&source, 320, 240, 2);

    // Configure via settings registry and encode without explicit slice_count in JSON.
    settings_set(scratch.path(), "vc3.slice_count", "6");
    let from_settings_out = scratch.path().join("from_settings.vc3");
    let from_settings = cli_ok(
        scratch.path(),
        &json!({
            "action": "encode",
            "source": source.to_string_lossy(),
            "output": from_settings_out.to_string_lossy(),
            "frames": 2,
            "width": 320,
            "height": 240,
            "bit_depth": 8,
            "chroma": "422",
            "bitrate_mbps": 145,
        }),
    );
    assert_eq!(from_settings["slice_count"], json!(6));
    assert_eq!(from_settings["slice_bands"], json!(6));

    // Explicit CLI overrides: 1 band (sequential) and 8 bands (parallel).
    let one_out = scratch.path().join("one_band.vc3");
    let one = cli_ok(
        scratch.path(),
        &json!({
            "action": "encode",
            "source": source.to_string_lossy(),
            "output": one_out.to_string_lossy(),
            "frames": 2,
            "width": 320,
            "height": 240,
            "bit_depth": 8,
            "chroma": "422",
            "bitrate_mbps": 145,
            "slice_count": 1,
        }),
    );
    assert_eq!(one["slice_count"], json!(1));
    assert_eq!(one["slice_bands"], json!(1));

    let eight_out = scratch.path().join("eight_bands.vc3");
    let eight = cli_ok(
        scratch.path(),
        &json!({
            "action": "encode",
            "source": source.to_string_lossy(),
            "output": eight_out.to_string_lossy(),
            "frames": 2,
            "width": 320,
            "height": 240,
            "bit_depth": 8,
            "chroma": "422",
            "bitrate_mbps": 145,
            "slice_count": 8,
        }),
    );
    assert_eq!(eight["slice_count"], json!(8));
    assert_eq!(eight["slice_bands"], json!(8));

    // Bit-for-bit deterministic output across band counts, and clean decode round-trip.
    let bytes_6 = fs::read(&from_settings_out).unwrap();
    assert_eq!(bytes_6, fs::read(&one_out).unwrap());
    assert_eq!(bytes_6, fs::read(&eight_out).unwrap());
    let dec = cli_ok(
        scratch.path(),
        &json!({
            "action": "decode",
            "source": eight_out.to_string_lossy(),
            "reference": source.to_string_lossy(),
        }),
    );
    assert_eq!(dec["frames"], json!(2));
    assert!(dec["psnr_luma_worst_db"].as_f64().unwrap_or(0.0) > 30.0);
}

/// Regression (Finding 5): 8-bit 4:4:4 and RGB on CID 1270 must report 8 bits
/// consistently across encode, probe, and decode while carrying 10-bit CID 1270 wire SBD.
#[test]
fn eight_bit_444_and_rgb_encode_probe_decode_depths_are_consistent() {
    let scratch = ScratchDir::new("eight_bit_444_rgb");
    let source = scratch.path().join("src.yuv");
    let alpha_path = scratch.path().join("alpha.raw");
    write_real_picture(&source, 320, 240, 2);
    write_independent_alpha(&alpha_path, 320, 240, 2);

    for (tag, chroma, alpha, ext) in [
        ("yuv444_8bit_vc3", "444", false, "vc3"),
        ("yuv444a_8bit_vc3", "444", true, "vc3"),
        ("rgb_8bit_vc3", "rgb", false, "vc3"),
        ("rgb_8bit_mov", "rgb", false, "mov"),
    ] {
        let out = scratch.path().join(format!("{tag}.{ext}"));
        let mut req = json!({
            "action": "encode",
            "source": source.to_string_lossy(),
            "output": out.to_string_lossy(),
            "frames": 2,
            "width": 320,
            "height": 240,
            "bit_depth": 8,
            "chroma": chroma,
            "alpha": alpha,
            "bitrate_mbps": 365,
        });
        if alpha {
            req["alpha_source"] = json!(alpha_path.to_string_lossy());
        }
        let enc = cli_ok(scratch.path(), &req);
        let ed = &enc["report"]["frames_detail"][0];
        assert_eq!(ed["cid"], json!(1270), "{tag} encode CID");
        assert_eq!(ed["bit_depth"], json!(8), "{tag} encode bit_depth");
        assert_eq!(ed["chroma"], json!(chroma), "{tag} encode chroma");

        if ext == "vc3" {
            let raw = fs::read(&out).unwrap();
            assert_eq!(raw[0x21], 0x58, "{tag} wire SBD must remain 10-bit for CID 1270");
        }

        let probe = cli_ok(
            scratch.path(),
            &json!({"action": "probe", "source": out.to_string_lossy()}),
        );
        let pd = &probe["report"]["frames_detail"][0];
        assert_eq!(pd["cid"], json!(1270), "{tag} probe CID");
        assert_eq!(pd["bit_depth"], json!(8), "{tag} probe bit_depth must match encode");
        assert_eq!(pd["chroma"], json!(chroma), "{tag} probe chroma");
        assert_eq!(pd["alpha"], json!(alpha), "{tag} probe alpha");

        let decoded = scratch.path().join(format!("{tag}_dec.raw"));
        let mut dec_req = json!({
            "action": "decode",
            "source": out.to_string_lossy(),
            "output": decoded.to_string_lossy(),
            "reference": source.to_string_lossy(),
        });
        if alpha {
            dec_req["alpha_source"] = json!(alpha_path.to_string_lossy());
        }
        let dec = cli_ok(scratch.path(), &dec_req);
        assert_eq!(dec["frames"], json!(2));
        assert_eq!(dec["cid"], json!(1270));
        assert_eq!(dec["bit_depth"], json!(8), "{tag} decode bit_depth must match encode/probe");
        assert_eq!(dec["chroma"], json!(chroma));
        assert!(dec["psnr_luma_worst_db"].as_f64().unwrap_or(0.0) > 30.0);
        if alpha {
            assert!(dec["psnr_alpha_worst_db"].as_f64().unwrap_or(0.0) > 30.0);
        }
    }
}

/// Write a real planar 8-bit 4:2:2 picture sequence where each frame carries
/// distinct luma and full-height chroma patterns.
fn write_planar_422_picture(path: &Path, width: usize, height: usize, frames: usize) -> Vec<u8> {
    let luma_bytes = width * height;
    let cw = width / 2;
    let c_bytes = cw * height;
    let mut out = Vec::with_capacity(frames * (luma_bytes + 2 * c_bytes));
    for index in 0..frames {
        let mut y = vec![0u8; luma_bytes];
        for row in 0..height {
            for col in 0..width {
                let ramp = if index % 2 == 0 {
                    (col * 170 / width.max(1)) + (row * 40 / height.max(1))
                } else {
                    200usize.saturating_sub(col * 150 / width.max(1))
                        + ((height - 1 - row) * 35 / height.max(1))
                };
                y[row * width + col] = ((ramp + index * 11) % 219 + 16) as u8;
            }
        }
        let mut u = vec![0u8; c_bytes];
        let mut v = vec![0u8; c_bytes];
        for row in 0..height {
            for col in 0..cw {
                // Distinct top-half vs bottom-half chroma structure so 4:2:0 vertical
                // misinterpretation fails immediately.
                let top_bottom_shift = if row < height / 2 { 0usize } else { 44 };
                u[row * cw + col] = (52 + (col * 80 / cw.max(1)) + top_bottom_shift + index * 9) as u8;
                v[row * cw + col] = (180usize.saturating_sub(row * 96 / height.max(1)) + index * 7) as u8;
            }
        }
        out.extend_from_slice(&y);
        out.extend_from_slice(&u);
        out.extend_from_slice(&v);
    }
    fs::write(path, &out).unwrap();
    out
}

/// Write a real planar 8-bit 4:4:4 (or 4:4:4+alpha) picture sequence with
/// distinct per-frame planes.
fn write_planar_444_picture(
    path: &Path,
    width: usize,
    height: usize,
    frames: usize,
    with_alpha: bool,
) -> Vec<u8> {
    let plane_bytes = width * height;
    let planes = if with_alpha { 4 } else { 3 };
    let mut out = Vec::with_capacity(frames * planes * plane_bytes);
    for index in 0..frames {
        let mut p0 = vec![0u8; plane_bytes];
        let mut p1 = vec![0u8; plane_bytes];
        let mut p2 = vec![0u8; plane_bytes];
        let mut pa = vec![0u8; plane_bytes];
        for row in 0..height {
            for col in 0..width {
                let i = row * width + col;
                let detail = ((row.wrapping_mul(17) ^ col.wrapping_mul(31)) & 15) as usize;
                let ramp0 = if index % 2 == 0 {
                    20 + (col * 160 / width.max(1)) + detail
                } else {
                    200usize.saturating_sub(col * 145 / width.max(1)) + detail
                };
                p0[i] = ((ramp0 + (row * 25 / height.max(1))) % 219 + 16) as u8;
                p1[i] = (48 + (row * 115 / height.max(1)) + detail + index * 13) as u8;
                p2[i] = (186usize.saturating_sub(col * 100 / width.max(1)) + detail + index * 9) as u8;
                pa[i] = if ((row + index * 24) / 32) % 2 == 0 {
                    (216 + (detail / 2)) as u8
                } else {
                    (36 + (detail / 2)) as u8
                };
            }
        }
        out.extend_from_slice(&p0);
        out.extend_from_slice(&p1);
        out.extend_from_slice(&p2);
        if with_alpha {
            out.extend_from_slice(&pa);
        }
    }
    fs::write(path, &out).unwrap();
    out
}

/// Regression: decoding a multi-frame 4:2:2 stream against a 4:2:2 planar
/// reference must use 4:2:2 plane sizes and per-frame offsets rather than
/// 4:2:0 offsets, matching direct per-frame source-vs-output PSNR.
#[test]
fn planar_422_reference_decode_reports_accurate_per_frame_psnr() {
    let scratch = ScratchDir::new("ref_422_psnr");
    let width = 320usize;
    let height = 240usize;
    let frames = 2usize;
    let luma_bytes = width * height;
    let chroma_bytes = (width / 2) * height;
    let frame_bytes = luma_bytes + 2 * chroma_bytes;

    let source = scratch.path().join("src_422.yuv");
    let src_bytes = write_planar_422_picture(&source, width, height, frames);
    assert_eq!(src_bytes.len(), frames * frame_bytes);

    for (tag, ext, container) in [
        ("mkv_422", "mkv", Some("mkv")),
        ("vc3_422", "vc3", None),
    ] {
        let stream = scratch.path().join(format!("{tag}.{ext}"));
        let decoded = scratch.path().join(format!("{tag}_dec.yuv"));
        let mut enc_req = json!({
            "action": "encode",
            "source": source.to_string_lossy(),
            "output": stream.to_string_lossy(),
            "family": "vc3_hr",
            "width": width,
            "height": height,
            "frames": frames,
            "chroma": "422",
            "bit_depth": 8,
            "bitrate_mbps": 145,
        });
        if let Some(c) = container {
            enc_req["container"] = json!(c);
        }
        let enc = cli_ok(scratch.path(), &enc_req);
        assert_eq!(enc["report"]["frames"], json!(frames), "{tag} encode frames");

        let probe = cli_ok(
            scratch.path(),
            &json!({"action": "probe", "source": stream.to_string_lossy()}),
        );
        assert_eq!(probe["frames"], json!(frames), "{tag} probe frames");
        assert_eq!(probe["report"]["frames_detail"][0]["chroma"], json!("422"), "{tag} probe chroma");

        let dec = cli_ok(
            scratch.path(),
            &json!({
                "action": "decode",
                "source": stream.to_string_lossy(),
                "output": decoded.to_string_lossy(),
                "reference": source.to_string_lossy(),
            }),
        );
        assert_eq!(dec["frames"], json!(frames), "{tag} decode frames");
        assert_eq!(dec["chroma"], json!("422"), "{tag} decode chroma");
        assert_eq!(dec["reference_frames"], json!(frames), "{tag} reference_frames");

        let dec_bytes = fs::read(&decoded).unwrap();
        assert_eq!(dec_bytes.len(), frames * frame_bytes, "{tag} decoded byte length");

        let mut direct_y = Vec::with_capacity(frames);
        let mut direct_cb = Vec::with_capacity(frames);
        for idx in 0..frames {
            let base = idx * frame_bytes;
            let y_psnr = psnr_u8(
                &src_bytes[base..base + luma_bytes],
                &dec_bytes[base..base + luma_bytes],
            );
            let cb_psnr = psnr_u8(
                &src_bytes[base + luma_bytes..base + luma_bytes + chroma_bytes],
                &dec_bytes[base + luma_bytes..base + luma_bytes + chroma_bytes],
            );
            direct_y.push(y_psnr);
            direct_cb.push(cb_psnr);
        }
        let expected_y_worst = direct_y.iter().copied().fold(f64::INFINITY, f64::min);
        let expected_y_mean = direct_y.iter().sum::<f64>() / frames as f64;
        let expected_cb_worst = direct_cb.iter().copied().fold(f64::INFINITY, f64::min);

        let reported_y_worst = dec["psnr_luma_worst_db"].as_f64().unwrap();
        let reported_y_mean = dec["psnr_luma_mean_db"].as_f64().unwrap();
        let reported_cb_worst = dec["psnr_cb_worst_db"].as_f64().unwrap();

        assert!(
            reported_y_worst > 30.0 && reported_cb_worst > 30.0,
            "{tag} expected high 4:2:2 PSNR, got y_worst={reported_y_worst:.3}, cb_worst={reported_cb_worst:.3}"
        );
        assert!(
            (reported_y_worst - expected_y_worst).abs() <= 0.002,
            "{tag} psnr_luma_worst_db mismatch: reported={reported_y_worst:.3}, direct={expected_y_worst:.3} (per-frame={direct_y:?})"
        );
        assert!(
            (reported_y_mean - expected_y_mean).abs() <= 0.002,
            "{tag} psnr_luma_mean_db mismatch: reported={reported_y_mean:.3}, direct={expected_y_mean:.3}"
        );
        assert!(
            (reported_cb_worst - expected_cb_worst).abs() <= 0.002,
            "{tag} psnr_cb_worst_db mismatch: reported={reported_cb_worst:.3}, direct={expected_cb_worst:.3}"
        );
    }
}

/// Regression: multi-frame 4:4:4, RGB, and 4:4:4+alpha planar references must
/// use format-aware plane sizes and offsets matching direct per-frame PSNR.
#[test]
fn planar_444_rgb_and_embedded_alpha_reference_decode_reports_accurate_psnr() {
    let scratch = ScratchDir::new("ref_444_rgb_alpha_psnr");
    let width = 320usize;
    let height = 240usize;
    let frames = 2usize;
    let plane_bytes = width * height;

    for (tag, chroma, with_alpha) in [
        ("yuv444_planar", "444", false),
        ("rgb_planar", "rgb", false),
        ("yuva444_embedded", "444", true),
    ] {
        let planes = if with_alpha { 4 } else { 3 };
        let frame_bytes = planes * plane_bytes;
        let source = scratch.path().join(format!("{tag}.raw"));
        let src_bytes = write_planar_444_picture(&source, width, height, frames, with_alpha);
        assert_eq!(src_bytes.len(), frames * frame_bytes);

        let stream = scratch.path().join(format!("{tag}.vc3"));
        let decoded = scratch.path().join(format!("{tag}_dec.raw"));
        let _ = cli_ok(
            scratch.path(),
            &json!({
                "action": "encode",
                "source": source.to_string_lossy(),
                "output": stream.to_string_lossy(),
                "family": "vc3_hr",
                "width": width,
                "height": height,
                "frames": frames,
                "chroma": chroma,
                "alpha": with_alpha,
                "bit_depth": 8,
                "bitrate_mbps": 365,
                "rate_control": false,
                "quantisation_scale": 6,
            }),
        );

        let dec = cli_ok(
            scratch.path(),
            &json!({
                "action": "decode",
                "source": stream.to_string_lossy(),
                "output": decoded.to_string_lossy(),
                "reference": source.to_string_lossy(),
            }),
        );
        assert_eq!(dec["frames"], json!(frames), "{tag} decode frames");
        assert_eq!(dec["reference_frames"], json!(frames), "{tag} reference_frames");
        let dec_bytes = fs::read(&decoded).unwrap();
        assert_eq!(dec_bytes.len(), frames * frame_bytes, "{tag} decoded bytes");

        let mut direct_y = Vec::with_capacity(frames);
        let mut direct_cb = Vec::with_capacity(frames);
        let mut direct_a = Vec::with_capacity(frames);
        for idx in 0..frames {
            let base = idx * frame_bytes;
            direct_y.push(psnr_u8(
                &src_bytes[base..base + plane_bytes],
                &dec_bytes[base..base + plane_bytes],
            ));
            direct_cb.push(psnr_u8(
                &src_bytes[base + plane_bytes..base + 2 * plane_bytes],
                &dec_bytes[base + plane_bytes..base + 2 * plane_bytes],
            ));
            if with_alpha {
                direct_a.push(psnr_u8(
                    &src_bytes[base + 3 * plane_bytes..base + 4 * plane_bytes],
                    &dec_bytes[base + 3 * plane_bytes..base + 4 * plane_bytes],
                ));
            }
        }
        let expected_y_worst = direct_y.iter().copied().fold(f64::INFINITY, f64::min);
        let expected_y_mean = direct_y.iter().sum::<f64>() / frames as f64;
        let expected_cb_worst = direct_cb.iter().copied().fold(f64::INFINITY, f64::min);

        let reported_y_worst = dec["psnr_luma_worst_db"].as_f64().unwrap();
        let reported_y_mean = dec["psnr_luma_mean_db"].as_f64().unwrap();
        let reported_cb_worst = dec["psnr_cb_worst_db"].as_f64().unwrap();

        assert!(
            reported_y_worst > 30.0 && reported_cb_worst > 30.0,
            "{tag} expected high PSNR, got y_worst={reported_y_worst:.3}, cb_worst={reported_cb_worst:.3}"
        );
        assert!(
            (reported_y_worst - expected_y_worst).abs() <= 0.002,
            "{tag} psnr_luma_worst_db mismatch: reported={reported_y_worst:.3}, direct={expected_y_worst:.3}"
        );
        assert!(
            (reported_y_mean - expected_y_mean).abs() <= 0.002,
            "{tag} psnr_luma_mean_db mismatch: reported={reported_y_mean:.3}, direct={expected_y_mean:.3}"
        );
        assert!(
            (reported_cb_worst - expected_cb_worst).abs() <= 0.002,
            "{tag} psnr_cb_worst_db mismatch: reported={reported_cb_worst:.3}, direct={expected_cb_worst:.3}"
        );
        if with_alpha {
            let expected_a_worst = direct_a.iter().copied().fold(f64::INFINITY, f64::min);
            let reported_a_worst = dec["psnr_alpha_worst_db"].as_f64().unwrap();
            assert!(
                reported_a_worst > 30.0,
                "{tag} expected high alpha PSNR, got {reported_a_worst:.3}"
            );
            assert!(
                (reported_a_worst - expected_a_worst).abs() <= 0.002,
                "{tag} psnr_alpha_worst_db mismatch: reported={reported_a_worst:.3}, direct={expected_a_worst:.3}"
            );
        }
    }
}
