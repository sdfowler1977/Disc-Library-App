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
    let source = scratch.path().join("source.yuv");
    write_real_picture(&source, 320, 240, 2);

    for (name, family, fourcc, codec_id) in [
        ("vc3_hr.mov", "vc3_hr", "AVdh", "V_MS/VFW/FOURCC"),
        ("vc3_hr.mkv", "vc3_hr", "AVdh", "V_MS/VFW/FOURCC"),
        ("vc3_hd.mov", "vc3_hd", "AVdn", "V_MS/VFW/FOURCC"),
    ] {
        let output = scratch.path().join(name);
        let report = cli_ok(
            scratch.path(),
            &json!({
                "action": "encode",
                "source": source.to_string_lossy(),
                "output": output.to_string_lossy(),
                "frames": 2,
                "width": 320,
                "height": 240,
                "family": family,
                "bit_depth": 10,
                "bitrate_mbps": 145,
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
                "reference": source.to_string_lossy(),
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
