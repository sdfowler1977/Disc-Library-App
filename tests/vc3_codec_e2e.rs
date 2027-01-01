//! End-to-end verification of the pure-Rust SMPTE ST 2019-1 (VC-3) encoder and
//! decoder across the product surface: bare SMPTE VC-3 elementary streams,
//! QuickTime MOV / Matroska MKV / MP4 containers, the `vc3-codec` CLI flag,
//! served MCP RPC, the `vc3.*` settings registry, real independent alpha,
//! missing-source refusal (R5), and 4,097+ frame unbounded container scanning.

use serde_json::{json, Value};

#[path = "support/vc3_reference.rs"]
mod reference;
use std::{
    fs,
    io::{Read, Write},
    net::{TcpListener, TcpStream},
    path::{Path, PathBuf},
    process::{Child, Command, Stdio},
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
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!(
            "disc-library-vc3-codec-e2e-{tag}-{}-{nanos}",
            std::process::id()
        ));
        fs::create_dir(&dir).unwrap();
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
    cmd.current_dir(data_dir);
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
        server.wait_for_service();
        server
    }

    fn wait_for_service(&mut self) {
        let key = self.data.join("server.key");
        // Key publication can precede binding the loopback listener.
        for _ in 0..200 {
            if let Some(status) = self.child.try_wait().unwrap() {
                panic!("served product exited during startup: {status}");
            }
            if fs::read_to_string(&key).is_ok_and(|s| !s.trim().is_empty())
                && TcpStream::connect(("127.0.0.1", self.port)).is_ok()
            {
                return;
            }
            std::thread::sleep(Duration::from_millis(50));
        }
        panic!("served product did not start listening with a usable key");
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
        if payload["method"] == "notifications/cancelled" {
            assert!(text.starts_with("HTTP/1.1 2"), "{text}");
            return Value::Null;
        }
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
    let cases: [(&str, &str); 16] = [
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
        ("vc3.workers", "6"),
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

fn product(data: &Path, flag: &str, request: Value) -> Value {
    let response = bin_cmd(data).args([flag, &request.to_string()]).output().unwrap();
    assert!(response.status.success(), "{flag} {request}: {}", String::from_utf8_lossy(&response.stderr));
    serde_json::from_slice(&response.stdout).unwrap()
}

#[test]
fn failed_reference_and_late_decode_preserve_the_destination() {
    let dir = ScratchDir::new("publication");
    let source = dir.join("motion.yuv");
    let stream = dir.join("motion.vc3");
    let reference = dir.join("short.yuv");
    let dest = dir.join("previous.yuv");
    write_planar_422_picture(&source, 64, 64, 2);
    cli_ok(&dir, &json!({"action":"encode", "source":source, "output":stream,
        "width":64, "height":64, "frames":2, "bit_depth":8}));
    fs::write(&reference, b"short").unwrap();
    fs::write(&dest, b"prior output").unwrap();
    let err = cli_err(&dir, &json!({"action":"decode", "source":stream, "output":dest, "reference":reference}));
    assert!(err.contains("frame"), "{err}");
    assert_eq!(fs::read(&dest).unwrap(), b"prior output");

    // The second frame has an invalid internal row offset. The first one
    // has already been decoded and staged when this error occurs.
    let mut coded = fs::read(&stream).unwrap();
    let second = coded.len()/2;
    coded[second + 0x174..second + 0x178].copy_from_slice(&u32::MAX.to_be_bytes());
    fs::write(&stream, coded).unwrap();
    assert!(cli_err(&dir, &json!({"action":"decode","source":stream,"output":dest})).contains("row"));
    assert_eq!(fs::read(&dest).unwrap(), b"prior output");
    assert!(!fs::read_dir(&*dir).unwrap().any(|e| e.unwrap().path().extension().is_some_and(|s| s == "partial")));
}

#[test]
fn high_depth_words_distinguish_chroma_and_preserve_sub_byte_precision() {
    let dir = ScratchDir::new("chroma");
    const PIXELS: usize = 64 * 64;
    let mut earlier = Vec::new();
    for (tag, depth, cb, cr) in [
        ("warm",10,880u16,144u16), ("cool",10,144,880),
        ("deep",12,3461,709), ("full",16,53659,10991),
    ] {
        let source = dir.join(format!("{tag}.yuv"));
        let stream = dir.join(format!("{tag}.vc3"));
        let output = dir.join(format!("{tag}.raw"));
        // Constant patches at non-byte-aligned levels. The low bits of
        // adjacent patches alternate even where their top eight are identical.
        let y: Vec<u16> = (0..PIXELS).map(|i| (1 << (depth-1)) + if (i/8)%2 == 0 { 1 } else { 3 }).collect();
        let samples: Vec<_> = y.iter().copied()
            .chain(std::iter::repeat_n(cb, PIXELS/2)).chain(std::iter::repeat_n(cr, PIXELS/2)).collect();
        fs::write(&source, samples.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>()).unwrap();
        let mut request = json!({"action":"encode","source":source,"output":stream,
            "bit_depth":depth,"width":64,"height":64,"chroma":"422","frames":1});
        if depth > 10 { request["raw_layout"] = json!("u16le"); }
        let encoded = cli_ok(&dir, &request);
        assert_eq!(encoded["raw_layout"], "u16le");
        assert_eq!(encoded["report"]["frames_detail"][0]["wire_bit_depth"], depth.min(12));
        let wire = fs::read(&stream).unwrap();
        assert_eq!(wire[0x21] >> 5, if depth == 10 { 2 } else { 3 });
        if depth == 10 {
            assert_ne!(wire, earlier);
            let independent = smpte_vc3_ref::decode_vc3_stream(&wire).unwrap();
            assert!(independent[0].cb_u8[0].abs_diff((cb >> 2) as u8) < 3);
            assert!(independent[0].cr_u8[0].abs_diff((cr >> 2) as u8) < 3);
            earlier = wire;
        }
        let report = cli_ok(&dir, &json!({"action":"decode","source":stream,"output":output,"reference":source}));
        assert_eq!(report["raw_layout"], "u16le");
        assert_eq!(report["wire_bit_depth"], depth.min(12));
        assert_eq!(report["bytes"], PIXELS * 4);
        for metric in ["psnr_luma_worst_db","psnr_cb_worst_db","psnr_cr_worst_db"] {
            assert!(report[metric].as_f64().unwrap() > 48.0, "{tag} {report}");
        }
        let raw = fs::read(&output).unwrap();
        let words: Vec<_> = raw.chunks_exact(2).map(|p| u16::from_le_bytes([p[0],p[1]])).collect();
        let tolerance = if depth == 16 { 9 } else { 1 };
        for (&got, &expected) in words.iter().zip(&samples) {
            assert!(got.abs_diff(expected) <= tolerance, "{tag} {got} vs {expected}");
        }
        if depth != 16 { assert_ne!(words[0], words[8]); }
    }

    let dest = dir.join("invalid.vc3");
    let source = dir.join("invalid.yuv");
    fs::write(&source, vec![255u8; PIXELS * 4]).unwrap();
    assert!(cli_err(&dir, &json!({"action":"encode","source":source,"output":dest,
        "width":64,"height":64,"raw_layout":"u16le","bit_depth":10})).contains("range"));
    assert!(!dest.exists());
}

#[test]
fn container_clocks_and_explicit_probe_rates_have_distinct_targets() {
    let dir = ScratchDir::new("clock");
    let source = dir.join("motion.yuv");
    write_planar_422_picture(&source, 64, 64, 2);
    for ext in ["vc3", "mov", "mp4", "mkv"] {
        let output = dir.join(format!("moving.{ext}"));
        let enc = cli_ok(&dir, &json!({"action":"encode","source":source,"output":output,
            "frames":2,"width":64,"height":64,"bit_depth":8,"frame_rate":50,"bitrate_mbps":36}));
        let info = &enc["report"]["frames_detail"][0];
        assert_eq!(info["target_bitrate_mbps"], 36, "{ext}");
        assert_eq!(info["achieved_bitrate_mbps"], 3.277, "{ext}");
        assert_eq!(enc["report"]["mean_bitrate_mbps"], 3.277);
        let probe = cli_ok(&dir, &json!({"action":"probe","source":output}));
        let details = &probe["report"]["frames_detail"][0];
        assert!(details["target_bitrate_mbps"].is_null());
        if ext == "vc3" {
            assert!(details["achieved_bitrate_mbps"].is_null());
            assert!(probe["report"]["mean_bitrate_mbps"].is_null());
            for (n,d,expected) in [(50,1,3.277),(30000,1001,1.964)] {
                let explicit = cli_ok(&dir,&json!({"action":"probe","source":output,
                    "frame_rate":n,"frame_rate_denominator":d}));
                assert_eq!(explicit["report"]["mean_bitrate_mbps"], expected);
                assert!(explicit["report"]["frames_detail"][0]["target_bitrate_mbps"].is_null());
            }
        } else {
            assert_eq!(details["achieved_bitrate_mbps"], 3.277, "{ext}: {probe}");
        }
    }
}

#[test]
fn single_matroska_picture_without_timing_has_no_implied_bitrate() {
    let dir = ScratchDir::new("untimed");
    let source = dir.join("single.yuv");
    let output = dir.join("single.mkv");
    write_planar_422_picture(&source, 64, 64, 1);
    cli_ok(&dir, &json!({"action":"encode","source":source,"output":output,
        "width":64,"height":64,"bit_depth":8,"frame_rate":50}));
    let mut bytes = fs::read(&output).unwrap();
    // Replace the track DefaultDuration ID with an unknown element of equal width.
    let offset = bytes.windows(3).position(|x| x == [0x23,0xe3,0x83]).unwrap();
    bytes[offset + 2] = 0x84;
    fs::write(&output, bytes).unwrap();
    let no_rate = cli_ok(&dir, &json!({"action":"probe","source":output}));
    assert!(no_rate["report"]["mean_bitrate_mbps"].is_null());
    let given = cli_ok(&dir, &json!({"action":"probe","source":output,"frame_rate":50}));
    assert_eq!(given["report"]["mean_bitrate_mbps"], 3.277);
}

#[test]
fn default_low_bandwidth_and_hq_frames_reach_conversion_and_cpu_preview() {
    let dir = ScratchDir::new("consumers");
    let source = dir.join("motion.yuv");
    write_planar_422_picture(&source, 64, 64, 2);
    for (tag, cid, rate, ext) in [("default",1271,0,"mov"),("low",1274,36,"mov"),
        ("hq",1272,145,"mov"),("bare",1274,36,"vc3"),("matroska",1271,0,"mkv")] {
        let movie = dir.join(format!("{tag}.{ext}"));
        let mut request = json!({"action":"encode","source":source,"output":movie,
            "frames":2,"width":64,"height":64,"frame_rate":50});
        if rate != 0 {
            request["bit_depth"] = json!(8);
            request["bitrate_mbps"] = json!(rate);
        }
        let result = cli_ok(&dir, &request);
        assert_eq!(result["report"]["frames_detail"][0]["cid"], cid);
        let preview = product(&dir, "--preview-viewport", json!({"action":"inspect",
            "source":movie,"frame":1,"accelerator":"cpu"}));
        assert_eq!(preview["picture"]["width"],64, "{tag}: {preview}");
        assert_eq!(preview["picture"]["height"],64);
        if ext != "vc3" {
            let output = dir.join(format!("{tag}.mp4"));
            let converted = product(&dir,"--conversion-profiles",json!({"action":"apply",
                "profile":"share","source":movie,"output":output,
                "overrides":{"rate_control":"vbr_1pass","sidecars":false}}));
            assert_eq!(converted["frames"], 2, "{tag}: {converted}");
            let tracks = disc_library::media_pipeline::mp4::read_tracks(&output).unwrap();
            let video = tracks.iter().find(|t| t.is_video()).unwrap();
            assert_eq!(video.sizes.len(), 2);
            assert_eq!(video.timescale, 50 * video.sample_delta);
        }
    }
}

#[test]
fn direct_saved_and_memory_limits_refuse_without_publishing() {
    let dir = ScratchDir::new("limits");
    let source = dir.join("motion.yuv");
    let dest = dir.join("limited.mov");
    write_planar_422_picture(&source, 64, 64, 2);
    fs::write(&dest, b"previous").unwrap();
    let req = json!({"action":"encode","source":source,"output":dest,
        "width":64,"height":64,"frames":2,"bit_depth":8,"rate_control":true});
    let mut tight = req.clone();
    tight["max_slice_bytes"] = json!(1);
    assert!(cli_err(&dir,&tight).contains("max_slice_bytes"));
    settings_set(&dir, "vc3.max_slice_bytes", "32");
    assert!(cli_err(&dir,&req).contains("max_slice_bytes"));
    assert_eq!(fs::read(&dest).unwrap(), b"previous");
    settings_set(&dir, "vc3.max_slice_bytes", "1048576");
    settings_set(&dir, "memory_budget.ceiling_bytes", "4096");
    assert!(cli_err(&dir,&req).contains("memory budget"));
    assert_eq!(fs::read(&dest).unwrap(), b"previous");
    settings_set(&dir, "memory_budget.ceiling_bytes", "16777216");
    let report = cli_ok(&dir,&req);
    assert_eq!(report["report"]["frames"], 2);
    settings_set(&dir, "memory_budget.ceiling_bytes", "4096");
    assert!(cli_err(&dir, &json!({"action":"decode","source":dest,"output":source})).contains("budget"));
    assert_eq!(fs::metadata(&source).unwrap().len(), 16384);
}

#[test]
fn pictures_stream_through_a_budget_smaller_than_the_raw_media() {
    let dir = ScratchDir::new("streaming");
    let source = dir.join("input.yuv");
    let stream = dir.join("movie.vc3");
    let output = dir.join("decoded.yuv");
    let (w, h, frames) = (192usize, 128usize, 192usize);
    let mut raw = fs::File::create(&source).unwrap();
    for i in 0..frames {
        raw.write_all(&vec![i as u8 + 16; w * h]).unwrap();
        raw.write_all(&vec![128; w * h]).unwrap();
    }
    drop(raw);
    assert_eq!(fs::metadata(&source).unwrap().len(), 9 * 1024 * 1024);
    settings_set(&dir, "memory_budget.ceiling_bytes", "6291456");
    let enc = cli_ok(&dir,&json!({"action":"encode","source":source,"output":stream,
        "frames":frames,"width":w,"height":h,"bit_depth":8,"chroma":"422"}));
    assert_eq!(enc["report"]["frames"], frames);
    let decoded = cli_ok(&dir, &json!({"action":"decode","source":stream,
        "reference":source,"output":output}));
    assert_eq!(decoded["reference_frames"], frames);
    assert_eq!(decoded["bytes"], w*h*2*frames);
    assert!(decoded["psnr_luma_worst_db"].as_f64().unwrap() > 45.0);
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

    let previous = scratch.path().join("previous.yuv");
    fs::write(&previous, b"prior").unwrap();
    let failure = server.call(json!({"input":{"action":"decode","source":stream,
        "reference":previous,"output":previous}}));
    assert_eq!(failure["result"]["isError"], true, "{failure}");
    assert_eq!(fs::read(&previous).unwrap(), b"prior");
    let decoded = server.call(json!({"input":{"action":"decode","source":stream,
        "output":previous,"reference":source}}));
    assert_ne!(decoded["result"]["isError"], true, "{decoded}");
    let cli = scratch.path().join("cli.yuv");
    cli_ok(&scratch, &json!({"action":"decode","source":stream,"output":cli}));
    assert_eq!(fs::read(&previous).unwrap(), fs::read(cli).unwrap());
    let status = server.rpc(json!({"jsonrpc":"2.0","id":2,"method":"tools/call",
        "params":{"name":"memory_budget","arguments":{"input":{"action":"status"}}}}));
    assert!(status["result"]["structuredContent"]["mode"].is_string(), "{status}");
    let probe = server.call(json!({
        "input": json!({"action": "probe", "source": stream.to_string_lossy()})
    }));
    assert!(
        probe.to_string().contains("\"probe\""),
        "served probe did not report: {probe}"
    );
}

#[test]
fn served_cancellation_stops_running_encode_without_replacing_media() {
    let dir = ScratchDir::new("cancel");
    let server = ServedServer::start("cancel-service");
    let source = dir.join("motion.yuv");
    let dest = dir.join("existing.vc3");
    // Stream 160 frames of 320x240 4:2:2 (~24.6 MB) so the encode stays in flight
    // long enough on high-core hosts for real coded bytes to land before cancellation.
    let (w, h, frames) = (320usize, 240usize, 160usize);
    {
        let mut raw = fs::File::create(&source).unwrap();
        let luma_len = w * h;
        let chroma_len = (w / 2) * h;
        let mut y = vec![0u8; luma_len];
        let mut u = vec![0u8; chroma_len];
        let mut v = vec![0u8; chroma_len];
        for idx in 0..frames {
            for row in 0..h {
                for col in 0..w {
                    y[row * w + col] = ((col * 170 / w + row * 40 / h + idx * 11) % 219 + 16) as u8;
                }
            }
            for row in 0..h {
                for col in 0..(w / 2) {
                    u[row * (w / 2) + col] = (64 + (col * 80 / (w / 2)) + idx * 5) as u8;
                    v[row * (w / 2) + col] = (180usize.saturating_sub(row * 96 / h) + idx * 3) as u8;
                }
            }
            raw.write_all(&y).unwrap();
            raw.write_all(&u).unwrap();
            raw.write_all(&v).unwrap();
        }
    }
    fs::write(&dest, b"prior").unwrap();
    let result = std::thread::scope(|scope| {
        let request = scope.spawn(|| server.call(json!({"input":{
            "action":"encode","source":source,"output":dest,
            "frames":frames,"width":w,"height":h,"bit_depth":8,"chroma":"422","raw_layout":"u8"
        }})));
        // Wait for real coded bytes, so pre-dispatch cancellation cannot pass.
        // Open the staged `.partial` file directly to query its live FCB size
        // (`GetFileInformationByHandle` on Windows NTFS / `fstat` on Unix) rather
        // than relying on directory-entry metadata which can cache size 0 while open.
        let start = std::time::Instant::now();
        loop {
            let observed_bytes = fs::read_dir(&*dir)
                .unwrap()
                .flatten()
                .any(|entry| {
                    entry.path().extension().is_some_and(|v| v == "partial")
                        && fs::File::open(entry.path())
                            .and_then(|f| f.metadata())
                            .is_ok_and(|m| m.len() > 0)
                });
            if observed_bytes {
                break;
            }
            if request.is_finished() || start.elapsed() > Duration::from_secs(30) {
                panic!("No in-flight coded frame: {:?}", request.join().unwrap());
            }
            std::thread::sleep(Duration::from_millis(5));
        }
        server.rpc(json!({"jsonrpc":"2.0","method":"notifications/cancelled","params":{"requestId":1}}));
        request.join().unwrap()
    });
    assert_eq!(result["result"]["isError"], true, "{result}");
    assert!(result.to_string().to_lowercase().contains("cancel"), "{result}");
    assert_eq!(fs::read(&dest).unwrap(), b"prior");
    let leftover_partial = fs::read_dir(&*dir)
        .unwrap()
        .flatten()
        .any(|entry| entry.path().extension().is_some_and(|v| v == "partial"));
    assert!(!leftover_partial, "cancelled encode must clean up staged .partial file");
    let healthy = server.call(json!({"input":{"action":"profiles"}}));
    assert_eq!(healthy["result"]["isError"], false);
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
    assert_eq!(decoded.metadata().unwrap().len(), (3 * 4 * 320 * 240 * 2) as u64);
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
            "raw_layout": "u8",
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
            "max_slice_bytes": 512,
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

    let data = fs::read(&tight).unwrap();
    let offsets: Vec<_> = data[0x170..0x170 + 15 * 4].chunks_exact(4)
        .map(|b| u32::from_be_bytes(b.try_into().unwrap()) as usize).collect();
    assert!(offsets.windows(2).all(|pair| (1..=512).contains(&(pair[1] - pair[0]))));
    // The last scan line is followed by zero stuffing and the terminal marker.
    assert!(data[0x280 + offsets[14] + 512..data.len()-4].iter().all(|&v| v == 0));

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

/// Write a real interlaced 4:2:0 picture whose luma and chroma planes carry
/// high spatial-frequency detail (8-pixel DCT-block checkerboard plus
/// deterministic LCG grain) on top of field-distinct ramps, so that quantized
/// coefficients are produced across the entire 8x8 zigzag scan order in both
/// luma and chroma.
///
/// Sample ranges follow Recommendation ITU-R BT.709-6 (06/2015), Section 4.6,
/// Table 4 (cited as a normative reference in SMPTE ST 2019-1:2026-07 Clause 3,
/// page 8): 8-bit narrow-range luma spans `16..=235` (220 levels) and 8-bit
/// narrow-range color-difference channels span `16..=240` (225 levels).
fn write_textured_interlaced_picture(
    path: &Path,
    width: usize,
    height: usize,
    frames: usize,
) -> Vec<u8> {
    assert!(
        width > 0 && width % 2 == 0 && height > 0 && height % 2 == 0,
        "4:2:0 interlaced test picture requires positive even dimensions, got {width}x{height}"
    );
    // ITU-R BT.709-6 Section 4.6 Table 4 8-bit narrow-range sample bounds.
    const BT709_LUMA_BLACK: usize = 16;
    const BT709_LUMA_LEVELS: usize = 220; // 16..=235
    const BT709_CHROMA_MIN: usize = 16;
    const BT709_CHROMA_LEVELS: usize = 225; // 16..=240

    // SMPTE ST 2019-1:2026-07 Clause 10.3.9.2 (page 64): 8x8 DCT block side.
    const DCT_BLOCK_SIDE: usize = 8;

    let luma_bytes = width * height;
    let cw = width / 2;
    let ch = height / 2;
    let mut out = Vec::with_capacity(frames * (luma_bytes + 2 * cw * ch));
    // Deterministic 64-bit LCG (Knuth, TAOCP Vol. 2, 3rd ed., Section 3.3.4, Table 1).
    let mut noise = 0x2545_F491_4F6C_DD1Du64;
    for index in 0..frames {
        let mut y = vec![0u8; luma_bytes];
        for row in 0..height {
            let is_bottom = (row & 1) == 1;
            for col in 0..width {
                // Field-distinct base so field interleaving bugs stay visible.
                // Since `col < width`, `col * 160 / width < 160 < 200`.
                let base = if is_bottom {
                    200 - (col * 160 / width)
                } else {
                    24 + (col * 160 / width) + (row * 24 / height)
                };
                // 8-pixel checkerboard aligned to the 8x8 DCT block grid.
                let checker = if ((col / DCT_BLOCK_SIDE) + (row / DCT_BLOCK_SIDE)) % 2 == 0 {
                    26
                } else {
                    0
                };
                // Deterministic per-pixel grain excites mid- and high-frequency AC terms.
                noise = noise
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1_442_695_040_888_963_407);
                let grain = ((noise >> 33) % 17) as usize;
                y[row * width + col] = (BT709_LUMA_BLACK
                    + (base + checker + grain + index * 5) % BT709_LUMA_LEVELS)
                    as u8;
            }
        }
        let mut u = vec![0u8; cw * ch];
        let mut v = vec![0u8; cw * ch];
        for row in 0..ch {
            for col in 0..cw {
                let checker = if ((col / DCT_BLOCK_SIDE) + (row / DCT_BLOCK_SIDE)) % 2 == 0 {
                    18
                } else {
                    0
                };
                noise = noise
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1_442_695_040_888_963_407);
                let grain_u = ((noise >> 33) % 15) as usize;
                noise = noise
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1_442_695_040_888_963_407);
                let grain_v = ((noise >> 33) % 15) as usize;
                u[row * cw + col] = (BT709_CHROMA_MIN
                    + (64 + (col * 96 / cw) + checker + grain_u + index * 3) % BT709_CHROMA_LEVELS)
                    as u8;
                v[row * cw + col] = (BT709_CHROMA_MIN
                    + (64 + (row * 96 / ch) + checker + grain_v + index * 3) % BT709_CHROMA_LEVELS)
                    as u8;
            }
        }
        out.extend_from_slice(&y);
        out.extend_from_slice(&u);
        out.extend_from_slice(&v);
    }
    fs::write(path, &out).unwrap();
    out
}

/// Independent in-house Rust SMPTE ST 2019-1 (VC-3) parser/decoder, QuickTime
/// MOV box parser, and 1080i CID 1243 reference writer for cross-verification
/// without any external tools.
mod smpte_vc3_ref {
    use super::reference as tables;
    use std::f64::consts::{FRAC_1_SQRT_2, PI};
    use std::sync::{
        atomic::{AtomicUsize, Ordering},
        Mutex,
    };

    const EOF_MARKER: [u8; 4] = [0x60, 0x0D, 0xC0, 0xDE];
    const ROW_TABLE_OFFSET: usize = 0x170;
    const HEADER_SIZE: usize = 0x280;

    pub const ZIGZAG: [usize; 64] = [
        0, 1, 8, 16, 9, 2, 3, 10, 17, 24, 32, 25, 18, 11, 4, 5, 12, 19, 26, 33, 40, 48, 41, 34,
        27, 20, 13, 6, 7, 14, 21, 28, 35, 42, 49, 56, 57, 50, 43, 36, 29, 22, 15, 23, 30, 37, 44,
        51, 58, 59, 52, 45, 38, 31, 39, 46, 53, 60, 61, 54, 47, 55, 62, 63,
    ];

    struct RefCodebook<'a> {
        dc_tree: VlcTree,
        ac_tree: VlcTree,
        run_tree: VlcTree,
        ac_info: &'static [u8],
        run_values: &'static [u8],
        luma_weight: &'a [u8],
        chroma_weight: &'a [u8],
        index_bits: u8,
        eob_index: usize,
        level_bias: i32,
        level_shift: u32,
    }

    /// Binary prefix trie for independent bit-by-bit VLC decoding.
    struct VlcTree {
        /// Positive entries are child node indices; negative entries encode `-(sym + 1)`; `0` = invalid.
        nodes: Vec<[i32; 2]>,
    }

    impl VlcTree {
        fn from_u16(codes: &[u16], bits: &[u8]) -> Self {
            let mut nodes = vec![[0i32; 2]];
            for (sym, (&code, &len)) in codes.iter().zip(bits.iter()).enumerate() {
                if len == 0 {
                    continue;
                }
                let mut cur = 0usize;
                for shift in (0..len).rev() {
                    let bit = ((code >> shift) & 1) as usize;
                    if shift == 0 {
                        nodes[cur][bit] = -(sym as i32 + 1);
                    } else {
                        let next = nodes[cur][bit];
                        if next > 0 {
                            cur = next as usize;
                        } else {
                            let new_idx = nodes.len();
                            nodes.push([0, 0]);
                            nodes[cur][bit] = new_idx as i32;
                            cur = new_idx;
                        }
                    }
                }
            }
            Self { nodes }
        }

        fn from_u8(codes: &[u8], bits: &[u8]) -> Self {
            let wide: Vec<u16> = codes.iter().map(|&c| u16::from(c)).collect();
            Self::from_u16(&wide, bits)
        }
    }

    fn codebook_for(cid: u32, wire_bit_depth: u8) -> Result<RefCodebook<'static>, String> {
        let (
            dc_codes,
            dc_bits,
            ac_codes,
            ac_bits,
            ac_info,
            run_codes,
            run_bits,
            run_values,
            luma_weight,
            chroma_weight,
            index_bits,
            eob_index,
            level_bias,
            level_shift,
        ): (
            &'static [u8],
            &'static [u8],
            &'static [u16],
            &'static [u8],
            &'static [u8],
            &'static [u16],
            &'static [u8],
            &'static [u8],
            &'static [u8],
            &'static [u8],
            u8,
            usize,
            i32,
            u32,
        ) = match cid {
            1241 => (
                &tables::DC_CODES_10BIT,
                &tables::DC_BITS_10BIT,
                &tables::AC_CODES_HQX,
                &tables::AC_BITS_HQX,
                &tables::AC_INFO_HQX,
                &tables::RUN_CODES_HQX,
                &tables::RUN_BITS_HQX,
                &tables::RUN_VALUES_HQX,
                &tables::LUMA_WEIGHT_1241,
                &tables::CHROMA_WEIGHT_1241,
                6,
                4,
                8,
                4,
            ),
            1242 => (
                &tables::DC_CODES_8BIT,
                &tables::DC_BITS_8BIT,
                &tables::AC_CODES_LB,
                &tables::AC_BITS_LB,
                &tables::AC_INFO_LB,
                &tables::RUN_CODES_LB,
                &tables::RUN_BITS_LB,
                &tables::RUN_VALUES_LB,
                &tables::LUMA_WEIGHT_1242,
                &tables::CHROMA_WEIGHT_1242,
                4,
                3,
                32,
                6,
            ),
            1243 => (
                &tables::DC_CODES_8BIT,
                &tables::DC_BITS_8BIT,
                &tables::AC_CODES_HQ,
                &tables::AC_BITS_HQ,
                &tables::AC_INFO_HQ,
                &tables::RUN_CODES_HQ,
                &tables::RUN_BITS_HQ,
                &tables::RUN_VALUES_HQ,
                &tables::LUMA_WEIGHT_1243,
                &tables::CHROMA_WEIGHT_1243,
                4,
                4,
                32,
                6,
            ),
            // SMPTE ST 2019-1:2026-07 (Approved July 8, 2026):
            // - Annex C, Table C.1 (page 74): CID 1244 uses Quantization Table D.7
            //   and VLC Tables E.4 to E.6 with QRID 1 (8-bit).
            // - Annex D, Table D.7 (page 78) + Clause 10.3.7 Figure 50 (page 62):
            //   LUMA_WEIGHT_1244 / CHROMA_WEIGHT_1244 derived from 8x8 W(u,v) matrices.
            // - Annex A, Clause A.2 (page 68): 8-bit sampling uses 4-bit index P (`index_bits = 4`).
            // - Annex E.3, Table E.4 (page 86): EOB codeword `101` is 0-based entry `3`.
            // - Clause 10.3.8, Formula (10.1) (page 63): inverse quantization `p = 32`
            //   (`level_bias = 32`, `level_shift = 6` since `2 * p = 64 = 2^6`).
            1244 => (
                &tables::DC_CODES_8BIT,
                &tables::DC_BITS_8BIT,
                &tables::AC_CODES_LB,
                &tables::AC_BITS_LB,
                &tables::AC_INFO_LB,
                &tables::RUN_CODES_LB,
                &tables::RUN_BITS_LB,
                &tables::RUN_VALUES_LB,
                &tables::LUMA_WEIGHT_1244,
                &tables::CHROMA_WEIGHT_1244,
                4,
                3,
                32,
                6,
            ),
            1270 | 1256 => (
                &tables::DC_CODES_10BIT,
                &tables::DC_BITS_10BIT,
                &tables::AC_CODES_HQX,
                &tables::AC_BITS_HQX,
                &tables::AC_INFO_HQX,
                &tables::RUN_CODES_HQX,
                &tables::RUN_BITS_HQX,
                &tables::RUN_VALUES_HQX,
                &tables::LUMA_WEIGHT_HQX,
                &tables::LUMA_WEIGHT_HQX,
                6,
                4,
                32,
                if wire_bit_depth >= 12 { 4 } else { 6 },
            ),
            1271 => (
                &tables::DC_CODES_10BIT,
                &tables::DC_BITS_10BIT,
                &tables::AC_CODES_HQX,
                &tables::AC_BITS_HQX,
                &tables::AC_INFO_HQX,
                &tables::RUN_CODES_HQX,
                &tables::RUN_BITS_HQX,
                &tables::RUN_VALUES_HQX,
                &tables::LUMA_WEIGHT_HQX,
                &tables::CHROMA_WEIGHT_HQX,
                6,
                4,
                if wire_bit_depth >= 12 { 8 } else { 32 },
                if wire_bit_depth >= 12 { 4 } else { 6 },
            ),
            1272 | 1238 | 1251 => (
                &tables::DC_CODES_8BIT,
                &tables::DC_BITS_8BIT,
                &tables::AC_CODES_HQ,
                &tables::AC_BITS_HQ,
                &tables::AC_INFO_HQ,
                &tables::RUN_CODES_HQ,
                &tables::RUN_BITS_HQ,
                &tables::RUN_VALUES_HQ,
                &tables::LUMA_WEIGHT_HQ,
                &tables::CHROMA_WEIGHT_HQ,
                4,
                4,
                32,
                6,
            ),
            1273 | 1274 | 1237 | 1252 | 1253 => (
                &tables::DC_CODES_8BIT,
                &tables::DC_BITS_8BIT,
                &tables::AC_CODES_LB,
                &tables::AC_BITS_LB,
                &tables::AC_INFO_LB,
                &tables::RUN_CODES_LB,
                &tables::RUN_BITS_LB,
                &tables::RUN_VALUES_LB,
                &tables::LUMA_WEIGHT_LB,
                &tables::CHROMA_WEIGHT_LB,
                4,
                3,
                32,
                6,
            ),
            other => return Err(format!("reference parser: unsupported CID {other}")),
        };
        Ok(RefCodebook {
            dc_tree: VlcTree::from_u8(dc_codes, dc_bits),
            ac_tree: VlcTree::from_u16(ac_codes, ac_bits),
            run_tree: VlcTree::from_u16(run_codes, run_bits),
            ac_info,
            run_values,
            luma_weight,
            chroma_weight,
            index_bits,
            eob_index,
            level_bias,
            level_shift,
        })
    }

    struct MsbBitReader<'a> {
        data: &'a [u8],
        bit_pos: usize,
        bit_end: usize,
    }

    impl<'a> MsbBitReader<'a> {
        fn new(data: &'a [u8]) -> Self {
            Self {
                data,
                bit_pos: 0,
                bit_end: data.len() * 8,
            }
        }

        #[inline]
        fn read_bit(&mut self) -> Result<u32, String> {
            if self.bit_pos >= self.bit_end {
                return Err("reference VC-3 parser: unexpected end of row bitstream".into());
            }
            let b = self.data[self.bit_pos >> 3];
            let bit = (b >> (7 - (self.bit_pos & 7))) & 1;
            self.bit_pos += 1;
            Ok(u32::from(bit))
        }

        #[inline]
        fn read_bits(&mut self, n: u32) -> Result<u32, String> {
            let mut v = 0u32;
            for _ in 0..n {
                v = (v << 1) | self.read_bit()?;
            }
            Ok(v)
        }

        #[inline]
        fn read_vlc(&mut self, tree: &VlcTree) -> Result<usize, String> {
            let mut node = 0usize;
            loop {
                let bit = self.read_bit()? as usize;
                let entry = tree.nodes[node][bit];
                if entry < 0 {
                    return Ok((-entry - 1) as usize);
                }
                if entry == 0 {
                    return Err("reference VC-3 parser: invalid VLC prefix code".into());
                }
                node = entry as usize;
            }
        }
    }

    struct MsbBitWriter {
        out: Vec<u8>,
        acc: u64,
        nbits: u32,
    }

    impl MsbBitWriter {
        fn new() -> Self {
            Self {
                out: Vec::with_capacity(512),
                acc: 0,
                nbits: 0,
            }
        }

        #[inline]
        fn put(&mut self, val: u32, bits: u32) {
            if bits == 0 {
                return;
            }
            let mask = if bits == 32 {
                u64::from(u32::MAX)
            } else {
                (1u64 << bits) - 1
            };
            self.acc = (self.acc << bits) | (u64::from(val) & mask);
            self.nbits += bits;
            while self.nbits >= 8 {
                self.nbits -= 8;
                self.out.push((self.acc >> self.nbits) as u8);
            }
            self.acc &= (1u64 << self.nbits) - 1;
        }

        fn finish_word_aligned(mut self) -> Vec<u8> {
            if self.nbits > 0 {
                self.out.push((self.acc << (8 - self.nbits)) as u8);
            }
            while self.out.len() % 4 != 0 {
                self.out.push(0);
            }
            self.out
        }
    }

    fn cos_table() -> [[f64; 8]; 8] {
        let mut t = [[0.0f64; 8]; 8];
        for (k, row) in t.iter_mut().enumerate() {
            for (n, cell) in row.iter_mut().enumerate() {
                *cell = ((2 * n + 1) as f64 * k as f64 * PI / 16.0).cos();
            }
        }
        t
    }

    fn idct_8x8(coeffs: &[f64; 64], cos: &[[f64; 8]; 8]) -> [f64; 64] {
        let mut tmp = [0.0f64; 64];
        for v in 0..8 {
            let row = v * 8;
            for x in 0..8 {
                let mut s = coeffs[row] * cos[0][x] * FRAC_1_SQRT_2;
                for u in 1..8 {
                    s += coeffs[row + u] * cos[u][x];
                }
                tmp[row + x] = s;
            }
        }
        let mut out = [0.0f64; 64];
        for y in 0..8 {
            for x in 0..8 {
                let mut s = tmp[x] * cos[0][y] * FRAC_1_SQRT_2;
                for v in 1..8 {
                    s += tmp[v * 8 + x] * cos[v][y];
                }
                out[y * 8 + x] = s * 0.25;
            }
        }
        out
    }

    fn fdct_8x8(samples: &[f64; 64], cos: &[[f64; 8]; 8]) -> [f64; 64] {
        let mut tmp = [0.0f64; 64];
        for y in 0..8 {
            let row = y * 8;
            for u in 0..8 {
                let mut s = 0.0;
                for x in 0..8 {
                    s += samples[row + x] * cos[u][x];
                }
                tmp[row + u] = if u == 0 { s * FRAC_1_SQRT_2 } else { s };
            }
        }
        let mut out = [0.0f64; 64];
        for v in 0..8 {
            for u in 0..8 {
                let mut s = 0.0;
                for y in 0..8 {
                    s += tmp[y * 8 + u] * cos[v][y];
                }
                out[v * 8 + u] = if v == 0 {
                    s * FRAC_1_SQRT_2 * 0.25
                } else {
                    s * 0.25
                };
            }
        }
        out
    }

    #[derive(Debug)]
    struct CuHeader {
        data_offset: usize,
        ffc: u8,
        alpha_present: bool,
        lossless_alpha: bool,
        width: usize,
        alpf: usize,
        wire_bit_depth: u8,
        sst_interlaced: bool,
        cid: u32,
        wire_444: bool,
        mb_h: usize,
        row_offsets: Vec<usize>,
        cu_len: usize,
    }

    fn parse_cu_header(bytes: &[u8]) -> Result<CuHeader, String> {
        if bytes.len() < HEADER_SIZE {
            return Err(format!(
                "reference VC-3 parser: coding unit shorter than 640 bytes ({})",
                bytes.len()
            ));
        }
        let data_offset = u32::from_be_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]) as usize;
        if data_offset < HEADER_SIZE || data_offset > bytes.len() {
            return Err(format!(
                "reference VC-3 parser: invalid data_offset {data_offset}"
            ));
        }
        let hvn = bytes[4];
        let ffc = bytes[5] & 0x03;
        if !matches!(hvn, 1..=3)
            || !matches!(ffc, 1..=3)
            || (bytes[6] & 0xC0) != 0x80
            || (bytes[7] & 0xF8) != 0xA0
        {
            return Err(format!(
                "reference VC-3 parser: invalid SMPTE prefix {:02x?}",
                &bytes[0..8]
            ));
        }
        let alpha_present = (bytes[7] & 0x01) != 0;
        let lossless_alpha = (bytes[7] & 0x02) != 0;
        let alpf = u16::from_be_bytes([bytes[0x18], bytes[0x19]]) as usize;
        let width = u16::from_be_bytes([bytes[0x1A], bytes[0x1B]]) as usize;
        let wire_bit_depth = match bytes[0x21] >> 5 {
            1 => 8,
            2 => 10,
            3 => 12,
            other => {
                return Err(format!(
                    "reference VC-3 parser: unknown SBD code {other}"
                ))
            }
        };
        let sst_interlaced = (bytes[0x22] & 0x04) != 0;
        let cid = u32::from_be_bytes([bytes[0x28], bytes[0x29], bytes[0x2A], bytes[0x2B]]);
        let clr = bytes[0x2C];
        let wire_444 = cid == 1270 || cid == 1256 || (clr & 0x40) != 0;
        let mb_h = u16::from_be_bytes([bytes[0x16C], bytes[0x16D]]) as usize;
        if mb_h == 0 || ROW_TABLE_OFFSET + mb_h * 4 > data_offset {
            return Err(format!(
                "reference VC-3 parser: invalid mb_h {mb_h} for data_offset {data_offset}"
            ));
        }
        let mut row_offsets = Vec::with_capacity(mb_h);
        let mut prev = 0usize;
        for r in 0..mb_h {
            let p = ROW_TABLE_OFFSET + r * 4;
            let off = u32::from_be_bytes([bytes[p], bytes[p + 1], bytes[p + 2], bytes[p + 3]])
                as usize;
            if off % 4 != 0 || (r > 0 && off < prev) {
                return Err(format!(
                    "reference VC-3 parser: non-monotonic or unaligned row offset {off} at row {r}"
                ));
            }
            prev = off;
            row_offsets.push(off);
        }
        let search_from = data_offset + *row_offsets.last().unwrap();
        if search_from + 4 > bytes.len() {
            return Err("reference VC-3 parser: last row offset past buffer end".into());
        }
        let eof_pos = bytes[search_from..]
            .windows(4)
            .position(|w| w == EOF_MARKER)
            .ok_or_else(|| "reference VC-3 parser: missing 60 0D C0 DE EOF marker".to_owned())?;
        let cu_len = search_from + eof_pos + 4;
        Ok(CuHeader {
            data_offset,
            ffc,
            alpha_present,
            lossless_alpha,
            width,
            alpf,
            wire_bit_depth,
            sst_interlaced,
            cid,
            wire_444,
            mb_h,
            row_offsets,
            cu_len,
        })
    }

    struct DecodedCu {
        y: Vec<u16>,
        cb: Vec<u16>,
        cr: Vec<u16>,
        alpha: Option<Vec<u16>>,
    }

    fn decode_block(
        cb: &RefCodebook<'_>,
        reader: &mut MsbBitReader<'_>,
        last_dc: &mut i32,
        is_chroma: bool,
        q: i32,
        dc_mul: f64,
    ) -> Result<[f64; 64], String> {
        let dc_len = reader.read_vlc(&cb.dc_tree)?;
        if dc_len > 0 {
            let bits = reader.read_bits(dc_len as u32)? as i32;
            let diff = if (bits & (1 << (dc_len - 1))) != 0 {
                bits
            } else {
                bits + 1 - (1 << dc_len)
            };
            *last_dc += diff;
        }
        let mut coeffs = [0.0f64; 64];
        coeffs[0] = f64::from(*last_dc) * dc_mul;

        let weights = if is_chroma {
            cb.chroma_weight
        } else {
            cb.luma_weight
        };
        let mut idx = 0usize;
        loop {
            let sym = reader.read_vlc(&cb.ac_tree)?;
            if sym == cb.eob_index {
                break;
            }
            let mut level = i32::from(cb.ac_info[2 * sym]);
            let flags = cb.ac_info[2 * sym + 1];
            let neg = reader.read_bit()? == 1;
            if (flags & 1) != 0 {
                level += (reader.read_bits(u32::from(cb.index_bits))? as i32) << 7;
            }
            if (flags & 2) != 0 {
                let rsym = reader.read_vlc(&cb.run_tree)?;
                idx += usize::from(cb.run_values[rsym]);
            }
            idx += 1;
            if idx > 63 {
                return Err("reference VC-3 parser: AC coefficient index > 63".into());
            }
            let w = i32::from(weights[idx]);
            let scale = q.saturating_mul(w);
            let bias = if cb.level_bias < 32 || w != cb.level_bias {
                cb.level_bias
            } else {
                0
            };
            let mag = ((i64::from(level) * i64::from(scale)
                + i64::from(scale >> 1)
                + i64::from(bias))
                >> cb.level_shift) as i32;
            coeffs[ZIGZAG[idx]] = if neg { -f64::from(mag) } else { f64::from(mag) };
        }
        Ok(coeffs)
    }

    fn decode_cu(
        bytes: &[u8],
        hdr: &CuHeader,
        weight_override: Option<(&[u8; 64], &[u8; 64])>,
    ) -> Result<DecodedCu, String> {
        if hdr.alpha_present && hdr.lossless_alpha {
            return Err("reference VC-3 parser: unexpected lossless alpha flag".into());
        }
        let mut cb = codebook_for(hdr.cid, hdr.wire_bit_depth)?;
        if let Some((luma_w, chroma_w)) = weight_override {
            cb.luma_weight = luma_w;
            cb.chroma_weight = chroma_w;
        }
        let cos = cos_table();
        let width = hdr.width;
        let height = hdr.alpf;
        let mb_w = width.div_ceil(16);
        let cw = if hdr.wire_444 { width } else { width / 2 };
        let blocks_per_mb = if hdr.wire_444 { 12 } else { 8 };
        let dc_start = if hdr.wire_bit_depth >= 10 { 4096 } else { 1024 };
        let dc_mul = if hdr.wire_bit_depth >= 12 { 4.0 } else { 1.0 };
        let peak = ((1u32 << hdr.wire_bit_depth) - 1) as f64;

        let decode_one_row = |row: usize| -> Result<(Vec<u16>, Vec<u16>, Vec<u16>, Option<Vec<u16>>), String> {
            let start = hdr.data_offset + hdr.row_offsets[row];
            let end = if row + 1 < hdr.mb_h {
                hdr.data_offset + hdr.row_offsets[row + 1]
            } else {
                hdr.cu_len - 4
            };
            if start > end || end > bytes.len() {
                return Err(format!("reference VC-3 parser: invalid row {row} slice {start}..{end}"));
            }
            let mut reader = MsbBitReader::new(&bytes[start..end]);
            let mut last_dc = [dc_start; 3];
            let row_h = (height.saturating_sub(row * 16)).min(16);
            let mut ry = vec![0u16; width * row_h];
            let mut rcb = vec![0u16; cw * row_h];
            let mut rcr = vec![0u16; cw * row_h];

            for col in 0..mb_w {
                let q = reader.read_bits(11)? as i32;
                let _acf = reader.read_bit()?;
                for blk in 0..blocks_per_mb {
                    let (comp, ox, oy) = if hdr.wire_444 {
                        match blk {
                            0 => (0, 0, 0),
                            1 => (0, 8, 0),
                            2 => (1, 0, 0),
                            3 => (1, 8, 0),
                            4 => (2, 0, 0),
                            5 => (2, 8, 0),
                            6 => (0, 0, 8),
                            7 => (0, 8, 8),
                            8 => (1, 0, 8),
                            9 => (1, 8, 8),
                            10 => (2, 0, 8),
                            _ => (2, 8, 8),
                        }
                    } else {
                        match blk {
                            0 => (0, 0, 0),
                            1 => (0, 8, 0),
                            2 => (1, 0, 0),
                            3 => (2, 0, 0),
                            4 => (0, 0, 8),
                            5 => (0, 8, 8),
                            6 => (1, 0, 8),
                            _ => (2, 0, 8),
                        }
                    };
                    let coeffs = decode_block(
                        &cb,
                        &mut reader,
                        &mut last_dc[comp],
                        comp != 0,
                        q,
                        dc_mul,
                    )?;
                    let px = idct_8x8(&coeffs, &cos);
                    let left = if hdr.wire_444 || comp == 0 {
                        col * 16 + ox
                    } else {
                        col * 8 + ox
                    };
                    let (dst, pw) = match comp {
                        0 => (&mut ry[..], width),
                        1 => (&mut rcb[..], cw),
                        _ => (&mut rcr[..], cw),
                    };
                    for y in 0..8 {
                        let ly = oy + y;
                        if ly >= row_h {
                            break;
                        }
                        for x in 0..8 {
                            let dx = left + x;
                            if dx >= pw {
                                break;
                            }
                            dst[ly * pw + dx] = px[y * 8 + x].round().clamp(0.0, peak) as u16;
                        }
                    }
                }
            }

            let ralpha = if hdr.alpha_present {
                let mut ra = vec![0u16; width * row_h];
                let mut last_a_dc = dc_start;
                for col in 0..mb_w {
                    let aq = reader.read_bits(11)? as i32;
                    let _aacf = reader.read_bit()?;
                    for (ox, oy) in [(0usize, 0usize), (8, 0), (0, 8), (8, 8)] {
                        let coeffs = decode_block(&cb, &mut reader, &mut last_a_dc, false, aq, dc_mul)?;
                        let px = idct_8x8(&coeffs, &cos);
                        let left = col * 16 + ox;
                        for y in 0..8 {
                            let ly = oy + y;
                            if ly >= row_h {
                                break;
                            }
                            for x in 0..8 {
                                let dx = left + x;
                                if dx >= width {
                                    break;
                                }
                                ra[ly * width + dx] = px[y * 8 + x].round().clamp(0.0, peak) as u16;
                            }
                        }
                    }
                }
                Some(ra)
            } else {
                None
            };

            Ok((ry, rcb, rcr, ralpha))
        };

        let workers = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1)
            .min(hdr.mb_h.max(1))
            .min(4);
        let slots: Vec<Mutex<Option<Result<(Vec<u16>, Vec<u16>, Vec<u16>, Option<Vec<u16>>), String>>>> =
            (0..hdr.mb_h).map(|_| Mutex::new(None)).collect();
        let next = AtomicUsize::new(0);
        std::thread::scope(|scope| {
            for _ in 0..workers {
                scope.spawn(|| loop {
                    let r = next.fetch_add(1, Ordering::Relaxed);
                    if r >= hdr.mb_h {
                        break;
                    }
                    let res = decode_one_row(r);
                    *slots[r].lock().unwrap() = Some(res);
                });
            }
        });

        let mut y = Vec::with_capacity(width * height);
        let mut cb_out = Vec::with_capacity(cw * height);
        let mut cr_out = Vec::with_capacity(cw * height);
        let mut alpha_out = hdr.alpha_present.then(|| Vec::with_capacity(width * height));
        for slot in slots {
            let (ry, rcb, rcr, ra) = slot.into_inner().unwrap().unwrap()?;
            y.extend_from_slice(&ry);
            cb_out.extend_from_slice(&rcb);
            cr_out.extend_from_slice(&rcr);
            if let (Some(dst), Some(src)) = (alpha_out.as_mut(), ra) {
                dst.extend_from_slice(&src);
            }
        }
        Ok(DecodedCu {
            y,
            cb: cb_out,
            cr: cr_out,
            alpha: alpha_out,
        })
    }

    fn scale_to_u8(samples: &[u16], wire_bit_depth: u8) -> Vec<u8> {
        match wire_bit_depth {
            8 => samples.iter().map(|&v| v.min(255) as u8).collect(),
            10 => samples
                .iter()
                .map(|&v| ((u32::from(v) + 2) >> 2).min(255) as u8)
                .collect(),
            12 => samples
                .iter()
                .map(|&v| ((u32::from(v) + 8) >> 4).min(255) as u8)
                .collect(),
            _ => samples.iter().map(|&v| v.min(255) as u8).collect(),
        }
    }

    fn interleave_fields(top: &[u16], bot: &[u16], width: usize, field_h: usize) -> Vec<u16> {
        let mut out = vec![0u16; width * field_h * 2];
        for r in 0..field_h {
            let src = r * width;
            out[(2 * r) * width..(2 * r + 1) * width].copy_from_slice(&top[src..src + width]);
            out[(2 * r + 1) * width..(2 * r + 2) * width].copy_from_slice(&bot[src..src + width]);
        }
        out
    }

    pub struct RefDecodedFrame {
        pub width: usize,
        pub height: usize,
        pub cid: u32,
        pub wire_bit_depth: u8,
        pub interlaced: bool,
        pub alpha_present: bool,
        pub wire_444: bool,
        pub y_u8: Vec<u8>,
        pub cb_u8: Vec<u8>,
        pub cr_u8: Vec<u8>,
        pub alpha_u8: Option<Vec<u8>>,
    }

    /// Independently parse and decode every SMPTE ST 2019-1 frame in a bare stream
    /// or single access unit, verifying headers, row offset tables, EOF markers,
    /// field interleaving, and inline DCT alpha macroblocks.
    pub fn decode_vc3_stream(bytes: &[u8]) -> Result<Vec<RefDecodedFrame>, String> {
        decode_vc3_stream_with_weights(bytes, None)
    }

    /// Decode a VC-3 stream while substituting explicit 64-entry zigzag weight
    /// tables (used by sensitivity tests to prove quantization weights affect
    /// decoded luma and chroma planes).
    pub fn decode_vc3_stream_with_weights(
        bytes: &[u8],
        weight_override: Option<(&[u8; 64], &[u8; 64])>,
    ) -> Result<Vec<RefDecodedFrame>, String> {
        let mut frames = Vec::new();
        let mut pos = 0usize;
        while pos < bytes.len() {
            let hdr0 = parse_cu_header(&bytes[pos..])?;
            let cu0_slice = &bytes[pos..pos + hdr0.cu_len];
            let cu0 = decode_cu(cu0_slice, &hdr0, weight_override)?;
            pos += hdr0.cu_len;

            if hdr0.ffc == 0x02 {
                if pos >= bytes.len() {
                    return Err("reference VC-3 parser: field 0 not followed by field 1".into());
                }
                let hdr1 = parse_cu_header(&bytes[pos..])?;
                if hdr1.ffc != 0x03
                    || hdr1.width != hdr0.width
                    || hdr1.alpf != hdr0.alpf
                    || hdr1.cid != hdr0.cid
                    || hdr1.alpha_present != hdr0.alpha_present
                {
                    return Err(format!(
                        "reference VC-3 parser: mismatched second field header (ffc={}, {}x{}, cid={})",
                        hdr1.ffc, hdr1.width, hdr1.alpf, hdr1.cid
                    ));
                }
                let cu1_slice = &bytes[pos..pos + hdr1.cu_len];
                let cu1 = decode_cu(cu1_slice, &hdr1, weight_override)?;
                pos += hdr1.cu_len;

                let cw = if hdr0.wire_444 {
                    hdr0.width
                } else {
                    hdr0.width / 2
                };
                let y = interleave_fields(&cu0.y, &cu1.y, hdr0.width, hdr0.alpf);
                let cb = interleave_fields(&cu0.cb, &cu1.cb, cw, hdr0.alpf);
                let cr = interleave_fields(&cu0.cr, &cu1.cr, cw, hdr0.alpf);
                let alpha = match (&cu0.alpha, &cu1.alpha) {
                    (Some(a0), Some(a1)) => {
                        Some(interleave_fields(a0, a1, hdr0.width, hdr0.alpf))
                    }
                    _ => None,
                };
                frames.push(RefDecodedFrame {
                    width: hdr0.width,
                    height: hdr0.alpf * 2,
                    cid: hdr0.cid,
                    wire_bit_depth: hdr0.wire_bit_depth,
                    interlaced: true,
                    alpha_present: hdr0.alpha_present,
                    wire_444: hdr0.wire_444,
                    y_u8: scale_to_u8(&y, hdr0.wire_bit_depth),
                    cb_u8: scale_to_u8(&cb, hdr0.wire_bit_depth),
                    cr_u8: scale_to_u8(&cr, hdr0.wire_bit_depth),
                    alpha_u8: alpha.as_deref().map(|a| scale_to_u8(a, hdr0.wire_bit_depth)),
                });
            } else {
                frames.push(RefDecodedFrame {
                    width: hdr0.width,
                    height: hdr0.alpf,
                    cid: hdr0.cid,
                    wire_bit_depth: hdr0.wire_bit_depth,
                    interlaced: hdr0.sst_interlaced,
                    alpha_present: hdr0.alpha_present,
                    wire_444: hdr0.wire_444,
                    y_u8: scale_to_u8(&cu0.y, hdr0.wire_bit_depth),
                    cb_u8: scale_to_u8(&cu0.cb, hdr0.wire_bit_depth),
                    cr_u8: scale_to_u8(&cu0.cr, hdr0.wire_bit_depth),
                    alpha_u8: cu0
                        .alpha
                        .as_deref()
                        .map(|a| scale_to_u8(a, hdr0.wire_bit_depth)),
                });
            }
        }
        if frames.is_empty() {
            return Err("reference VC-3 parser: empty stream".into());
        }
        Ok(frames)
    }

    pub struct ParsedMovVideo {
        pub fourcc: [u8; 4],
        pub width: u16,
        pub height: u16,
        pub samples: Vec<Vec<u8>>,
    }

    fn iter_boxes(data: &[u8]) -> Result<Vec<([u8; 4], usize, usize)>, String> {
        let mut out = Vec::new();
        let mut pos = 0usize;
        while pos + 8 <= data.len() {
            let size32 = u32::from_be_bytes([data[pos], data[pos + 1], data[pos + 2], data[pos + 3]])
                as usize;
            let kind = [data[pos + 4], data[pos + 5], data[pos + 6], data[pos + 7]];
            let (hdr_len, total_size) = if size32 == 1 {
                if pos + 16 > data.len() {
                    return Err("reference MOV parser: truncated 64-bit box header".into());
                }
                let s64 = u64::from_be_bytes([
                    data[pos + 8],
                    data[pos + 9],
                    data[pos + 10],
                    data[pos + 11],
                    data[pos + 12],
                    data[pos + 13],
                    data[pos + 14],
                    data[pos + 15],
                ]) as usize;
                (16usize, s64)
            } else if size32 == 0 {
                (8usize, data.len() - pos)
            } else {
                (8usize, size32)
            };
            if total_size < hdr_len || pos + total_size > data.len() {
                return Err(format!(
                    "reference MOV parser: box {:?} size {total_size} exceeds bounds",
                    std::str::from_utf8(&kind).unwrap_or("????")
                ));
            }
            out.push((kind, pos + hdr_len, pos + total_size));
            pos += total_size;
        }
        Ok(out)
    }

    /// Independently parse QuickTime MOV / ISO BMFF atoms (`ftyp`, `mdat`,
    /// `moov` -> `trak` -> `mdia` -> `minf` -> `stbl` -> `stsd`/`stsz`/`stsc`/`stco`/`co64`)
    /// and extract raw video samples directly from `mdat`.
    pub fn parse_mov_video_samples(data: &[u8]) -> Result<ParsedMovVideo, String> {
        let top = iter_boxes(data)?;
        if !top.iter().any(|(k, _, _)| k == b"ftyp") {
            return Err("reference MOV parser: missing ftyp box".into());
        }
        let mdat_ranges: Vec<(usize, usize)> = top
            .iter()
            .filter(|(k, _, _)| k == b"mdat")
            .map(|&(_, s, e)| (s, e))
            .collect();
        if mdat_ranges.is_empty() {
            return Err("reference MOV parser: missing mdat box".into());
        }
        let (_, moov_s, moov_e) = top
            .iter()
            .find(|(k, _, _)| k == b"moov")
            .copied()
            .ok_or_else(|| "reference MOV parser: missing moov box".to_owned())?;

        for (k, ts, te) in iter_boxes(&data[moov_s..moov_e])? {
            if &k != b"trak" {
                continue;
            }
            let trak = &data[moov_s + ts..moov_s + te];
            let Some((_, ms, me)) = iter_boxes(trak)?.into_iter().find(|(k, _, _)| k == b"mdia")
            else {
                continue;
            };
            let mdia = &trak[ms..me];
            let mdia_boxes = iter_boxes(mdia)?;
            if let Some((_, hs, he)) = mdia_boxes.iter().find(|(k, _, _)| k == b"hdlr").copied() {
                let hdlr = &mdia[hs..he];
                if hdlr.len() >= 12 && &hdlr[8..12] != b"vide" {
                    continue;
                }
            }
            let Some((_, mis, mie)) = mdia_boxes.into_iter().find(|(k, _, _)| k == b"minf") else {
                continue;
            };
            let minf = &mdia[mis..mie];
            let Some((_, ss, se)) = iter_boxes(minf)?.into_iter().find(|(k, _, _)| k == b"stbl")
            else {
                continue;
            };
            let stbl = &minf[ss..se];
            let stbl_boxes = iter_boxes(stbl)?;

            let (_, stsd_s, stsd_e) = stbl_boxes
                .iter()
                .find(|(k, _, _)| k == b"stsd")
                .copied()
                .ok_or_else(|| "reference MOV parser: missing stsd".to_owned())?;
            let stsd = &stbl[stsd_s..stsd_e];
            if stsd.len() < 44 {
                return Err("reference MOV parser: truncated stsd video sample entry".into());
            }
            let fourcc = [stsd[12], stsd[13], stsd[14], stsd[15]];
            let width = u16::from_be_bytes([stsd[40], stsd[41]]);
            let height = u16::from_be_bytes([stsd[42], stsd[43]]);

            let (_, stsz_s, stsz_e) = stbl_boxes
                .iter()
                .find(|(k, _, _)| k == b"stsz")
                .copied()
                .ok_or_else(|| "reference MOV parser: missing stsz".to_owned())?;
            let stsz = &stbl[stsz_s..stsz_e];
            if stsz.len() < 12 {
                return Err("reference MOV parser: truncated stsz".into());
            }
            let uniform_size = u32::from_be_bytes([stsz[4], stsz[5], stsz[6], stsz[7]]) as usize;
            let sample_count = u32::from_be_bytes([stsz[8], stsz[9], stsz[10], stsz[11]]) as usize;
            let mut sizes = Vec::with_capacity(sample_count);
            if uniform_size != 0 {
                sizes.resize(sample_count, uniform_size);
            } else {
                if stsz.len() < 12 + sample_count * 4 {
                    return Err("reference MOV parser: truncated stsz table".into());
                }
                for i in 0..sample_count {
                    let o = 12 + i * 4;
                    sizes.push(u32::from_be_bytes([stsz[o], stsz[o + 1], stsz[o + 2], stsz[o + 3]])
                        as usize);
                }
            }

            let mut chunk_offsets: Vec<usize> = Vec::new();
            if let Some((_, cs, ce)) = stbl_boxes.iter().find(|(k, _, _)| k == b"stco").copied() {
                let stco = &stbl[cs..ce];
                let count = u32::from_be_bytes([stco[4], stco[5], stco[6], stco[7]]) as usize;
                for i in 0..count {
                    let o = 8 + i * 4;
                    chunk_offsets.push(
                        u32::from_be_bytes([stco[o], stco[o + 1], stco[o + 2], stco[o + 3]])
                            as usize,
                    );
                }
            } else if let Some((_, cs, ce)) =
                stbl_boxes.iter().find(|(k, _, _)| k == b"co64").copied()
            {
                let co64 = &stbl[cs..ce];
                let count = u32::from_be_bytes([co64[4], co64[5], co64[6], co64[7]]) as usize;
                for i in 0..count {
                    let o = 8 + i * 8;
                    chunk_offsets.push(u64::from_be_bytes([
                        co64[o],
                        co64[o + 1],
                        co64[o + 2],
                        co64[o + 3],
                        co64[o + 4],
                        co64[o + 5],
                        co64[o + 6],
                        co64[o + 7],
                    ]) as usize);
                }
            } else {
                return Err("reference MOV parser: missing stco/co64".into());
            }

            let mut stsc_runs: Vec<(usize, usize)> = Vec::new();
            if let Some((_, cs, ce)) = stbl_boxes.iter().find(|(k, _, _)| k == b"stsc").copied() {
                let stsc = &stbl[cs..ce];
                let count = u32::from_be_bytes([stsc[4], stsc[5], stsc[6], stsc[7]]) as usize;
                for i in 0..count {
                    let o = 8 + i * 12;
                    let first_chunk =
                        u32::from_be_bytes([stsc[o], stsc[o + 1], stsc[o + 2], stsc[o + 3]])
                            as usize;
                    let spc =
                        u32::from_be_bytes([stsc[o + 4], stsc[o + 5], stsc[o + 6], stsc[o + 7]])
                            as usize;
                    stsc_runs.push((first_chunk, spc));
                }
            }

            let mut samples = Vec::with_capacity(sample_count);
            let mut sample_idx = 0usize;
            for (c_idx, &chunk_off) in chunk_offsets.iter().enumerate() {
                let chunk_1based = c_idx + 1;
                let spc = stsc_runs
                    .iter()
                    .rev()
                    .find(|&&(first, _)| first <= chunk_1based)
                    .map(|&(_, s)| s)
                    .unwrap_or(1);
                let mut cur = chunk_off;
                for _ in 0..spc {
                    if sample_idx >= sizes.len() {
                        break;
                    }
                    let sz = sizes[sample_idx];
                    let end = cur.checked_add(sz).ok_or("reference MOV parser: offset overflow")?;
                    if end > data.len() {
                        return Err("reference MOV parser: sample extends past file end".into());
                    }
                    let in_mdat = mdat_ranges.iter().any(|&(ms, me)| cur >= ms && end <= me);
                    if !in_mdat {
                        return Err("reference MOV parser: sample offset outside mdat box".into());
                    }
                    samples.push(data[cur..end].to_vec());
                    cur = end;
                    sample_idx += 1;
                }
            }
            if samples.len() != sample_count {
                return Err(format!(
                    "reference MOV parser: extracted {} samples, stsz declared {sample_count}",
                    samples.len()
                ));
            }
            return Ok(ParsedMovVideo {
                fourcc,
                width,
                height,
                samples,
            });
        }
        Err("reference MOV parser: no video track found".into())
    }

    /// Independently write a conformant SMPTE ST 2019-1 1080i 8-bit 4:2:2
    /// CID 1243 (185 Mbps, 458,752 bytes/field) reference bitstream directly
    /// from planar 8-bit 4:2:0 frames, using strictly standard SMPTE headers
    /// with zero product-private flags (`bytes[0x24] == 0x00`).
    pub fn encode_reference_1080i_cid1243(yuv420: &[u8], frames: usize) -> Vec<u8> {
        const W: usize = 1920;
        const H: usize = 1080;
        const FIELD_H: usize = 540;
        const MB_W: usize = 120;
        const MB_H: usize = 34;
        const CU_BYTES: usize = 458_752;
        const ROW_BUDGET: usize = (CU_BYTES - HEADER_SIZE - 4) / MB_H;

        let cos = cos_table();
        let mut ac_enc = [[u16::MAX; 4]; 64];
        for (sym, pair) in tables::AC_INFO_HQ.chunks_exact(2).enumerate() {
            let level = i32::from(pair[0]);
            let flags = usize::from(pair[1]);
            if (3..=129).contains(&level) && (level - 3) % 2 == 0 && flags < 4 {
                let base = ((level - 3) / 2) as usize;
                if ac_enc[base][flags] == u16::MAX {
                    ac_enc[base][flags] = sym as u16;
                }
            }
        }
        let mut run_enc = [0usize; 63];
        for (sym, &v) in tables::RUN_VALUES_HQ.iter().enumerate() {
            if (1..63).contains(&v) {
                run_enc[usize::from(v)] = sym;
            }
        }

        let encode_field = |fy: &[u8], fcb: &[u8], fcr: &[u8], ffc: u8| -> Vec<u8> {
            let encode_row = |row: usize| -> Vec<u8> {
                let mut dcts = Vec::with_capacity(MB_W * 8);
                for col in 0..MB_W {
                    for blk in 0..8 {
                        let (comp, ox, oy) = match blk {
                            0 => (0, 0, 0),
                            1 => (0, 8, 0),
                            2 => (1, 0, 0),
                            3 => (2, 0, 0),
                            4 => (0, 0, 8),
                            5 => (0, 8, 8),
                            6 => (1, 0, 8),
                            _ => (2, 0, 8),
                        };
                        let (plane, pw) = match comp {
                            0 => (fy, W),
                            1 => (fcb, W / 2),
                            _ => (fcr, W / 2),
                        };
                        let left = if comp == 0 { col * 16 + ox } else { col * 8 + ox };
                        let top = row * 16 + oy;
                        let mut samples = [0.0f64; 64];
                        for y in 0..8 {
                            let sy = (top + y).min(FIELD_H - 1);
                            for x in 0..8 {
                                let sx = (left + x).min(pw - 1);
                                samples[y * 8 + x] = f64::from(plane[sy * pw + sx]);
                            }
                        }
                        dcts.push((comp, fdct_8x8(&samples, &cos)));
                    }
                }

                let mut q = 4i32;
                loop {
                    let mut bw = MsbBitWriter::new();
                    let mut last_dc = [1024i32; 3];
                    for col in 0..MB_W {
                        bw.put(q as u32, 11);
                        bw.put(0, 1);
                        for blk in 0..8 {
                            let (comp, ref coeffs) = dcts[col * 8 + blk];
                            let dc = coeffs[0].round() as i32;
                            let diff = (dc - last_dc[comp]).clamp(-2047, 2047);
                            last_dc[comp] += diff;
                            if diff == 0 {
                                bw.put(
                                    u32::from(tables::DC_CODES_8BIT[0]),
                                    u32::from(tables::DC_BITS_8BIT[0]),
                                );
                            } else {
                                let mag = diff.unsigned_abs();
                                let len = (32 - mag.leading_zeros()) as usize;
                                let mask = (1u32 << len) - 1;
                                let field = if diff > 0 { mag & mask } else { mask - (mag & mask) };
                                bw.put(
                                    u32::from(tables::DC_CODES_8BIT[len]),
                                    u32::from(tables::DC_BITS_8BIT[len]),
                                );
                                bw.put(field, len as u32);
                            }

                            let weights = if comp == 0 {
                                &tables::LUMA_WEIGHT_1243
                            } else {
                                &tables::CHROMA_WEIGHT_1243
                            };
                            let mut prev_pos = 0usize;
                            for pos in 1..64 {
                                let target = coeffs[ZIGZAG[pos]].round() as i32;
                                if target == 0 {
                                    continue;
                                }
                                let w = i32::from(weights[pos]);
                                let scale = q * w;
                                let bias = if w != 32 { 32 } else { 0 };
                                let exact = ((i64::from(target.abs()) << 6)
                                    - i64::from(bias)
                                    - i64::from(scale >> 1))
                                    / (2 * i64::from(scale));
                                if exact < 1 {
                                    continue;
                                }
                                let clamped = exact.min(64 * 16) as usize;
                                let esc = ((clamped - 1) / 64) as u32;
                                let base = (clamped - 1) % 64;
                                let gap = pos - prev_pos - 1;
                                let flags = usize::from(esc > 0) | (usize::from(gap > 0) << 1);
                                let sym = ac_enc[base][flags];
                                if sym == u16::MAX {
                                    continue;
                                }
                                bw.put(
                                    u32::from(tables::AC_CODES_HQ[usize::from(sym)]),
                                    u32::from(tables::AC_BITS_HQ[usize::from(sym)]),
                                );
                                bw.put(u32::from(target < 0), 1);
                                if esc > 0 {
                                    bw.put(esc, 4);
                                }
                                if gap > 0 {
                                    let rsym = run_enc[gap];
                                    bw.put(
                                        u32::from(tables::RUN_CODES_HQ[rsym]),
                                        u32::from(tables::RUN_BITS_HQ[rsym]),
                                    );
                                }
                                prev_pos = pos;
                            }
                            // EOB index for HQ codebook is 4.
                            bw.put(
                                u32::from(tables::AC_CODES_HQ[4]),
                                u32::from(tables::AC_BITS_HQ[4]),
                            );
                        }
                    }
                    let row_bytes = bw.finish_word_aligned();
                    if row_bytes.len() <= ROW_BUDGET || q >= 256 {
                        return row_bytes;
                    }
                    q *= 2;
                }
            };

            let workers = std::thread::available_parallelism()
                .map(|n| n.get())
                .unwrap_or(1)
                .min(MB_H)
                .min(4);
            let slots: Vec<Mutex<Vec<u8>>> = (0..MB_H).map(|_| Mutex::new(Vec::new())).collect();
            let next = AtomicUsize::new(0);
            std::thread::scope(|scope| {
                for _ in 0..workers {
                    scope.spawn(|| loop {
                        let r = next.fetch_add(1, Ordering::Relaxed);
                        if r >= MB_H {
                            break;
                        }
                        *slots[r].lock().unwrap() = encode_row(r);
                    });
                }
            });

            let mut cu = vec![0u8; CU_BYTES];
            cu[0..4].copy_from_slice(&(HEADER_SIZE as u32).to_be_bytes());
            cu[4] = 0x01; // HVN
            cu[5] = ffc; // 0x02 top field, 0x03 bottom field
            cu[6] = 0x80;
            cu[7] = 0xA0; // ALP=0
            cu[0x18..0x1A].copy_from_slice(&(FIELD_H as u16).to_be_bytes());
            cu[0x1A..0x1C].copy_from_slice(&(W as u16).to_be_bytes());
            cu[0x1D..0x1F].copy_from_slice(&(FIELD_H as u16).to_be_bytes());
            cu[0x21] = 0x38; // 8-bit SBD
            cu[0x22] = 0x8C; // SST interlaced
            cu[0x24] = 0x00; // Strict external encoder: no private flags
            cu[0x28..0x2C].copy_from_slice(&1243u32.to_be_bytes());
            cu[0x2C] = 0x00; // FFE=0 (field coding), 4:2:2 YCbCr
            cu[0x5F] = 0x01;
            cu[0x167] = 0x02;
            cu[0x16A..0x16C].copy_from_slice(&((MB_H * 4 + 4) as u16).to_be_bytes());
            cu[0x16C..0x16E].copy_from_slice(&(MB_H as u16).to_be_bytes());
            cu[0x16F] = 0x10;

            let mut rel_off = 0u32;
            let mut dst = HEADER_SIZE;
            for (r, slot) in slots.into_iter().enumerate() {
                let row_bytes = slot.into_inner().unwrap();
                let t = ROW_TABLE_OFFSET + r * 4;
                cu[t..t + 4].copy_from_slice(&rel_off.to_be_bytes());
                cu[dst..dst + row_bytes.len()].copy_from_slice(&row_bytes);
                rel_off += row_bytes.len() as u32;
                dst += row_bytes.len();
            }
            cu[CU_BYTES - 4..CU_BYTES].copy_from_slice(&EOF_MARKER);
            cu
        };

        let y_len = W * H;
        let c_len = (W / 2) * (H / 2);
        let frame_len = y_len + 2 * c_len;
        let mut out = Vec::with_capacity(frames * CU_BYTES * 2);
        for idx in 0..frames {
            let base = idx * frame_len;
            let y_plane = &yuv420[base..base + y_len];
            let cb_plane = &yuv420[base + y_len..base + y_len + c_len];
            let cr_plane = &yuv420[base + y_len + c_len..base + frame_len];
            for (parity, ffc) in [(0usize, 0x02u8), (1usize, 0x03u8)] {
                let mut fy = Vec::with_capacity(W * FIELD_H);
                for r in 0..FIELD_H {
                    let src_row = (2 * r + parity) * W;
                    fy.extend_from_slice(&y_plane[src_row..src_row + W]);
                }
                // 4:2:0 vertical chroma height equals FIELD_H (540), so each field
                // takes one full 960x540 chroma plane directly.
                out.extend_from_slice(&encode_field(&fy, cb_plane, cr_plane, ffc));
            }
        }
        out
    }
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
/// `.mov` containers, and cross-verifies against an independent in-house
/// SMPTE ST 2019-1 parser/decoder, QuickTime MOV box parser, and 1080i writer.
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

        // Independent in-house SMPTE ST 2019-1 bitstream parse & decode verification.
        let ref_frames = smpte_vc3_ref::decode_vc3_stream(&raw)
            .unwrap_or_else(|e| panic!("{tag} independent SMPTE VC-3 decode failed: {e}"));
        assert_eq!(ref_frames.len(), 2, "{tag} independent parser frame count");
        for (fidx, rf) in ref_frames.iter().enumerate() {
            assert_eq!(rf.width, width, "{tag} frame {fidx} width");
            assert_eq!(rf.height, height, "{tag} frame {fidx} height");
            assert_eq!(rf.cid, expected_cid, "{tag} frame {fidx} CID");
            assert_eq!(rf.wire_bit_depth, depth, "{tag} frame {fidx} wire bit depth");
            assert!(rf.interlaced, "{tag} frame {fidx} must be field-coded interlaced");
            assert!(!rf.alpha_present, "{tag} frame {fidx} must not declare alpha");
            assert_eq!(rf.y_u8.len(), width * height, "{tag} frame {fidx} luma length");
            assert_eq!(rf.cb_u8.len(), (width / 2) * height, "{tag} frame {fidx} cb length");
            assert_eq!(rf.cr_u8.len(), (width / 2) * height, "{tag} frame {fidx} cr length");
            let frame_420_len = width * height + 2 * (width / 2) * (height / 2);
            let src_y = &src_bytes[fidx * frame_420_len..fidx * frame_420_len + width * height];
            let ref_psnr = psnr_u8(&rf.y_u8, src_y);
            assert!(
                ref_psnr > 30.0,
                "{tag} independent SMPTE VC-3 decode frame {fidx} PSNR too low: {ref_psnr:.2} dB"
            );
        }
    }

    // Also test interlaced MOV container round-trip + independent MOV box parser & VC-3 decode.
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
    let mov_bytes = fs::read(&mov_path).unwrap();
    let parsed_mov = smpte_vc3_ref::parse_mov_video_samples(&mov_bytes)
        .unwrap_or_else(|e| panic!("independent QuickTime MOV parse of interlaced MOV failed: {e}"));
    assert_eq!(&parsed_mov.fourcc, b"AVdn", "interlaced MOV stsd FourCC must be AVdn");
    assert_eq!(parsed_mov.width as usize, width, "interlaced MOV stsd width");
    assert_eq!(parsed_mov.height as usize, height, "interlaced MOV stsd height");
    assert_eq!(parsed_mov.samples.len(), 2, "interlaced MOV sample count");
    let frame_420_len = width * height + 2 * (width / 2) * (height / 2);
    for (fidx, sample) in parsed_mov.samples.iter().enumerate() {
        assert_eq!(sample.len(), 917_504, "interlaced MOV sample {fidx} byte length");
        let decoded_samples = smpte_vc3_ref::decode_vc3_stream(sample).unwrap_or_else(|e| {
            panic!("independent decode of interlaced MOV sample {fidx} failed: {e}")
        });
        assert_eq!(decoded_samples.len(), 1);
        let rf = &decoded_samples[0];
        assert!(rf.interlaced && rf.cid == 1243 && rf.width == width && rf.height == height);
        let src_y = &src_bytes[fidx * frame_420_len..fidx * frame_420_len + width * height];
        let mov_psnr = psnr_u8(&rf.y_u8, src_y);
        assert!(
            mov_psnr > 30.0,
            "independent decode of interlaced MOV sample {fidx} PSNR too low: {mov_psnr:.2} dB"
        );
    }

    // Reverse direction: write a conformant 1080i CID 1243 stream with the independent
    // reference writer (zero private header flags) and decode it with Disc Library.
    let ref_1080i = scratch.path().join("independent_1080i_ref.vc3");
    let ref_stream = smpte_vc3_ref::encode_reference_1080i_cid1243(&src_bytes, 2);
    assert_eq!(ref_stream.len(), 917_504 * 2);
    assert_eq!(ref_stream[0x24], 0x00, "reference writer must leave byte 0x24 zero");
    fs::write(&ref_1080i, &ref_stream).unwrap();
    let dec = cli_ok(
        scratch.path(),
        &json!({
            "action": "decode",
            "source": ref_1080i.to_string_lossy(),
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
        "Disc Library decode of independent 1080i reference had low PSNR: {psnr:.2} dB"
    );
}

/// Regression: verify that the CID 1244 luma and chroma quantization weighting
/// vectors in `tests/support/vc3_reference.rs` are derived directly from the
/// normative 8x8 `W(u, v)` matrices in SMPTE ST 2019-1:2026-07 (Approved July 8,
/// 2026), Annex D, Table D.7 (page 78 of 124) via Clause 10.3.7, Figure 50
/// (page 62 of 124), and are distinct from all other CID weight tables.
#[test]
fn cid_1244_table_d7_provenance_and_zigzag_mapping() {
    // 1. Figure 50 (page 62) is an exact inverse of `smpte_vc3_ref::ZIGZAG`.
    let mut seen = [false; 64];
    for v in 0..8usize {
        for u in 0..8usize {
            let r = usize::from(reference::ZIGZAG_ORDER_MATRIX[v][u]);
            assert!(r < 64 && !seen[r], "Figure 50 duplicate/out-of-range r={r}");
            seen[r] = true;
            assert_eq!(
                smpte_vc3_ref::ZIGZAG[r],
                v * 8 + u,
                "Figure 50 mismatch at (v={v}, u={u}, r={r})"
            );
            assert_eq!(
                reference::LUMA_WEIGHT_1244[r],
                reference::LUMA_WEIGHT_MATRIX_1244[v][u],
                "Table D.7 luma weight mismatch at (v={v}, u={u}, r={r})"
            );
            assert_eq!(
                reference::CHROMA_WEIGHT_1244[r],
                reference::CHROMA_WEIGHT_MATRIX_1244[v][u],
                "Table D.7 chroma weight mismatch at (v={v}, u={u}, r={r})"
            );
        }
    }
    assert!(
        seen.iter().all(|&x| x),
        "Figure 50 must cover all 64 indices"
    );

    // 2. Normative corner anchors and exact sums from SMPTE ST 2019-1:2026-07
    //    Table D.7 (page 78) and Clause 10.3.8 (page 63, DC unscaled).
    assert_eq!(reference::LUMA_WEIGHT_MATRIX_1244[0][0], 0);
    assert_eq!(reference::CHROMA_WEIGHT_MATRIX_1244[0][0], 0);
    assert_eq!(reference::LUMA_WEIGHT_MATRIX_1244[0][1], 32);
    assert_eq!(reference::CHROMA_WEIGHT_MATRIX_1244[0][1], 32);
    assert_eq!(reference::LUMA_WEIGHT_MATRIX_1244[0][7], 53);
    assert_eq!(reference::CHROMA_WEIGHT_MATRIX_1244[0][7], 45);
    assert_eq!(reference::LUMA_WEIGHT_MATRIX_1244[7][0], 36);
    assert_eq!(reference::CHROMA_WEIGHT_MATRIX_1244[7][0], 46);
    assert_eq!(reference::LUMA_WEIGHT_MATRIX_1244[7][7], 54);
    assert_eq!(reference::CHROMA_WEIGHT_MATRIX_1244[7][7], 58);

    let luma_sum: u32 = reference::LUMA_WEIGHT_1244
        .iter()
        .map(|&w| u32::from(w))
        .sum();
    let chroma_sum: u32 = reference::CHROMA_WEIGHT_1244
        .iter()
        .map(|&w| u32::from(w))
        .sum();
    assert_eq!(luma_sum, 2731, "Table D.7 luma weight sum");
    assert_eq!(chroma_sum, 2897, "Table D.7 chroma weight sum");

    // 3. Table D.7 weights are distinct from every other CID weighting table.
    for other in [
        &reference::LUMA_WEIGHT_LB,
        &reference::LUMA_WEIGHT_HQ,
        &reference::LUMA_WEIGHT_HQX,
        &reference::LUMA_WEIGHT_1241,
        &reference::LUMA_WEIGHT_1242,
        &reference::LUMA_WEIGHT_1243,
    ] {
        assert_ne!(
            &reference::LUMA_WEIGHT_1244,
            other,
            "Table D.7 luma weights must remain distinct from other CID tables"
        );
    }
    for other in [
        &reference::CHROMA_WEIGHT_LB,
        &reference::CHROMA_WEIGHT_HQ,
        &reference::CHROMA_WEIGHT_HQX,
        &reference::CHROMA_WEIGHT_1241,
        &reference::CHROMA_WEIGHT_1242,
        &reference::CHROMA_WEIGHT_1243,
    ] {
        assert_ne!(
            &reference::CHROMA_WEIGHT_1244,
            other,
            "Table D.7 chroma weights must remain distinct from other CID tables"
        );
    }
}

/// Regression: CID 1244 (1440x1080 8-bit 4:2:2 field-coded HD Profile Level TR,
/// SMPTE ST 2019-1:2026-07 Table C.1 page 74 & Table D.7 page 78) encodes real
/// textured interlaced material to exact normative frame size (`606,208` bytes
/// per frame), decodes through the independent ST 2019-1:2026-07 decoder using
/// Table D.7 weights bit-for-bit identically to the product decoder on Y, Cb,
/// and Cr, and is actively sensitive to both luma and chroma Table D.7 weights.
#[test]
fn cid_1244_independent_reference_decode_matches_product_bit_for_bit() {
    let scratch = ScratchDir::new("cid_1244_reference");
    // SMPTE ST 2019-1:2026-07 Annex C, Table C.1 (page 74): CID 1244 raster is
    // 1440 samples/line x 540 active lines/field (1080 lines/frame), 8-bit
    // (QRID 1), 4:2:2 interlaced, 606,208 compressed bytes/frame (303,104 bytes
    // per field coding unit). Annex G, Table G.1 (page 119): 120 Mbps at 25 fps.
    const CID_1244_WIDTH: usize = 1440;
    const CID_1244_HEIGHT: usize = 1080;
    const CID_1244_COMPRESSED_FRAME_BYTES: usize = 606_208;
    const TEST_FRAMES: usize = 2;

    let source = scratch.path().join("src_1440x1080i.yuv");
    write_textured_interlaced_picture(&source, CID_1244_WIDTH, CID_1244_HEIGHT, TEST_FRAMES);

    let stream = scratch.path().join("cid_1244.vc3");
    let enc = cli_ok(
        scratch.path(),
        &json!({
            "action": "encode",
            "source": source.to_string_lossy(),
            "output": stream.to_string_lossy(),
            "frames": TEST_FRAMES,
            "family": "vc3_hd",
            "width": CID_1244_WIDTH,
            "height": CID_1244_HEIGHT,
            "bit_depth": 8,
            "chroma": "422",
            "interlaced": true,
            "bitrate_mbps": 120,
            "frame_rate": 25,
        }),
    );
    assert_eq!(
        enc["report"]["frames"],
        json!(TEST_FRAMES),
        "CID 1244 frame count"
    );
    assert_eq!(
        enc["report"]["frames_detail"][0]["cid"],
        json!(1244),
        "CID 1244 selection"
    );
    assert_eq!(
        enc["report"]["frames_detail"][0]["interlaced"],
        json!(true),
        "CID 1244 interlaced flag"
    );

    let raw = fs::read(&stream).unwrap();
    assert_eq!(
        raw.len(),
        TEST_FRAMES * CID_1244_COMPRESSED_FRAME_BYTES,
        "CID 1244 compressed stream length must match SMPTE ST 2019-1:2026-07 Table C.1 (606,208 bytes/frame)"
    );

    // Independent in-house SMPTE ST 2019-1:2026-07 bitstream parse & decode.
    let ref_frames = smpte_vc3_ref::decode_vc3_stream(&raw)
        .unwrap_or_else(|e| panic!("independent SMPTE VC-3 decode failed: {e}"));
    assert_eq!(
        ref_frames.len(),
        TEST_FRAMES,
        "independent parser frame count"
    );

    // Product decode of the very same stream.
    let decoded = scratch.path().join("cid_1244.raw");
    let dec = cli_ok(
        scratch.path(),
        &json!({
            "action": "decode",
            "source": stream.to_string_lossy(),
            "output": decoded.to_string_lossy(),
            "reference": source.to_string_lossy(),
        }),
    );
    assert_eq!(
        dec["frames"],
        json!(TEST_FRAMES),
        "product decode frame count"
    );
    assert_eq!(dec["width"], json!(CID_1244_WIDTH), "product decode width");
    assert_eq!(
        dec["height"],
        json!(CID_1244_HEIGHT),
        "product decode height"
    );
    assert_eq!(dec["interlaced"], json!(true), "product decode interlaced");

    let product = fs::read(&decoded).unwrap();
    let luma_len = CID_1244_WIDTH * CID_1244_HEIGHT;
    let chroma_len = (CID_1244_WIDTH / 2) * CID_1244_HEIGHT;
    let frame_len = luma_len + 2 * chroma_len;
    assert_eq!(
        product.len(),
        TEST_FRAMES * frame_len,
        "product raw byte length"
    );

    for (index, rf) in ref_frames.iter().enumerate() {
        assert_eq!(rf.width, CID_1244_WIDTH, "frame {index} width");
        assert_eq!(rf.height, CID_1244_HEIGHT, "frame {index} height");
        assert_eq!(rf.cid, 1244, "frame {index} CID");
        assert_eq!(rf.wire_bit_depth, 8, "frame {index} wire bit depth");
        assert!(
            rf.interlaced,
            "frame {index} must be field-coded interlaced"
        );
        assert!(!rf.alpha_present, "frame {index} must not declare alpha");
        assert_eq!(rf.y_u8.len(), luma_len, "frame {index} luma length");
        assert_eq!(rf.cb_u8.len(), chroma_len, "frame {index} cb length");
        assert_eq!(rf.cr_u8.len(), chroma_len, "frame {index} cr length");

        let base = index * frame_len;
        assert_eq!(
            &product[base..base + luma_len],
            &rf.y_u8[..],
            "frame {index} luma differs from the independent decode"
        );
        assert_eq!(
            &product[base + luma_len..base + luma_len + chroma_len],
            &rf.cb_u8[..],
            "frame {index} cb differs from the independent decode"
        );
        assert_eq!(
            &product[base + luma_len + chroma_len..base + frame_len],
            &rf.cr_u8[..],
            "frame {index} cr differs from the independent decode"
        );
    }

    // Weight-sensitivity verification: perturbing a Table D.7 luma weight by +1
    // must change decoded luma (leaving chroma untouched), and perturbing a
    // Table D.7 chroma weight by +1 must change decoded chroma (leaving luma
    // untouched), proving the real CID 1244 stream actively exercises both
    // Table D.7 weighting matrices.
    let mut perturbed_luma = reference::LUMA_WEIGHT_1244;
    perturbed_luma[10] += 1;
    let luma_perturbed = smpte_vc3_ref::decode_vc3_stream_with_weights(
        &raw,
        Some((&perturbed_luma, &reference::CHROMA_WEIGHT_1244)),
    )
    .expect("perturbed luma reference decode");
    assert_ne!(
        luma_perturbed[0].y_u8, ref_frames[0].y_u8,
        "perturbing a Table D.7 luma AC weight must change decoded CID 1244 luma"
    );
    assert_eq!(
        luma_perturbed[0].cb_u8, ref_frames[0].cb_u8,
        "perturbing a Table D.7 luma AC weight must not alter decoded Cb"
    );

    let mut perturbed_chroma = reference::CHROMA_WEIGHT_1244;
    perturbed_chroma[4] += 1;
    let chroma_perturbed = smpte_vc3_ref::decode_vc3_stream_with_weights(
        &raw,
        Some((&reference::LUMA_WEIGHT_1244, &perturbed_chroma)),
    )
    .expect("perturbed chroma reference decode");
    assert_eq!(
        chroma_perturbed[0].y_u8, ref_frames[0].y_u8,
        "perturbing a Table D.7 chroma AC weight must not alter decoded luma"
    );
    assert!(
        chroma_perturbed[0].cb_u8 != ref_frames[0].cb_u8
            || chroma_perturbed[0].cr_u8 != ref_frames[0].cr_u8,
        "perturbing a Table D.7 chroma AC weight must change decoded CID 1244 chroma"
    );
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
    assert_eq!(decoded.metadata().unwrap().len(), (4 * width * height * 2) as u64);
    assert!(dec["psnr_luma_worst_db"].as_f64().unwrap_or(0.0) > 30.0);
    assert!(dec["psnr_alpha_worst_db"].as_f64().unwrap_or(0.0) > 30.0);

    // Independent in-house SMPTE ST 2019-1 check: parse header byte 0x07 bit 0
    // (standard ALP indicator), decode both video and inline DCT alpha macroblocks
    // on every scan line, and verify luma and alpha PSNR against the real inputs.
    let ref_frames = smpte_vc3_ref::decode_vc3_stream(&bytes)
        .unwrap_or_else(|e| panic!("independent SMPTE VC-3 decode of normative alpha stream failed: {e}"));
    assert_eq!(ref_frames.len(), 1, "normative alpha stream must decode 1 frame");
    let rf = &ref_frames[0];
    assert!(
        rf.alpha_present,
        "independent parser did not detect standard ALP bit 0 in header byte 0x07"
    );
    assert_eq!(rf.cid, 1270);
    assert_eq!(rf.wire_bit_depth, 10);
    assert!(rf.wire_444);
    assert_eq!(rf.width, width);
    assert_eq!(rf.height, height);
    let ref_alpha = rf
        .alpha_u8
        .as_deref()
        .expect("independent parser must decode inline DCT alpha plane");
    assert_eq!(ref_alpha.len(), width * height);
    let src_raw = fs::read(&source).unwrap();
    let alpha_raw = fs::read(&alpha_path).unwrap();
    let ref_y_psnr = psnr_u8(&rf.y_u8, &src_raw[0..width * height]);
    let ref_a_psnr = psnr_u8(ref_alpha, &alpha_raw[0..width * height]);
    assert!(
        ref_y_psnr > 30.0,
        "independent decode of normative alpha luma had low PSNR: {ref_y_psnr:.2} dB"
    );
    assert!(
        ref_a_psnr > 30.0,
        "independent decode of normative inline alpha had low PSNR: {ref_a_psnr:.2} dB"
    );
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
        json!({"action": "settings", "bit_depth": 7}),
        json!({"action": "settings", "bit_depth": 17}),
        json!({"action": "settings", "alpha_bit_depth": 7}),
        json!({"action": "settings", "alpha_bit_depth": 17}),
        json!({"action": "settings", "bitrate_mbps": 4294967481u64}),
        json!({"action": "settings", "intra_quantisation_bias": 4294967296i64}),
        json!({"action": "settings", "intra_quantisation_bias": -4294967296i64}),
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

/// Regression: extreme i32::MIN passed as intra_quantisation_bias must never
/// panic and must leave subsequent requests healthy, while out-of-i32 integers
/// return a scoped exit-1 error.
#[test]
fn extreme_i32_min_quantisation_bias_does_not_panic_and_out_of_i32_returns_scoped_error() {
    let scratch = ScratchDir::new("i32_min_bias");
    let ok = cli_ok(
        scratch.path(),
        &json!({"action": "settings", "intra_quantisation_bias": i32::MIN}),
    );
    assert_eq!(ok["settings"]["intra_quantisation_bias"], json!(i32::MIN));

    let output = bin_cmd(scratch.path())
        .args([
            "--vc3-codec",
            &json!({"action": "settings", "intra_quantisation_bias": -4294967296i64}).to_string(),
        ])
        .output()
        .expect("run disc-library --vc3-codec with out-of-i32 bias");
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
        "out-of-i32 bias must not panic: {stderr}"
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

/// Regression (R16): YOLO mode without an explicit `slice_count` or `workers`
/// override must expand default row bands and workers across all usable CPU
/// cores on eligible frames, and explicit user-requested worker counts must be
/// honored verbatim without clamping.
#[test]
fn yolo_mode_scales_default_slice_bands_and_honors_explicit_workers() {
    let scratch = ScratchDir::new("r16_yolo_workers");
    let width = 640usize;
    let height = 384usize; // 24 macroblock rows
    let mb_h = height.div_ceil(16);
    let frames = 2usize;
    let source = scratch.path().join("src_640x384.yuv");
    write_planar_422_picture(&source, width, height, frames);

    let cores = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1)
        .max(1);
    let std_auto = if cores <= 1 {
        1
    } else {
        (cores / 2).max(2).min(cores)
    };

    // Standard mode (default): scales automatically to 50% of usable cores.
    let std_out = scratch.path().join("std.vc3");
    let std_enc = cli_ok(
        scratch.path(),
        &json!({
            "action": "encode",
            "source": source.to_string_lossy(),
            "output": std_out.to_string_lossy(),
            "frames": frames,
            "width": width,
            "height": height,
            "bit_depth": 8,
            "chroma": "422",
            "bitrate_mbps": 145,
        }),
    );
    assert_eq!(std_enc["resource_mode"], json!("standard"), "{std_enc}");
    assert_eq!(std_enc["slice_count"], json!(std_auto), "{std_enc}");
    assert_eq!(std_enc["slice_bands"], json!(std_auto.min(mb_h)), "{std_enc}");
    assert_eq!(std_enc["workers"], json!(std_auto.min(mb_h)), "{std_enc}");

    // YOLO mode with no slice_count or workers override: scales across all usable cores
    // for both raw VC-3 elementary streams and container outputs.
    settings_set(scratch.path(), "memory_budget.mode", "yolo");
    let yolo_vc3 = scratch.path().join("yolo.vc3");
    let yolo_enc = cli_ok(
        scratch.path(),
        &json!({
            "action": "encode",
            "source": source.to_string_lossy(),
            "output": yolo_vc3.to_string_lossy(),
            "frames": frames,
            "width": width,
            "height": height,
            "bit_depth": 8,
            "chroma": "422",
            "bitrate_mbps": 145,
        }),
    );
    assert_eq!(yolo_enc["resource_mode"], json!("yolo"), "{yolo_enc}");
    assert_eq!(yolo_enc["slice_count"], json!(cores), "{yolo_enc}");
    assert_eq!(yolo_enc["slice_bands"], json!(cores.min(mb_h)), "{yolo_enc}");
    assert_eq!(yolo_enc["workers"], json!(cores.min(mb_h)), "{yolo_enc}");
    assert_eq!(
        fs::read(&std_out).unwrap(),
        fs::read(&yolo_vc3).unwrap(),
        "Standard and YOLO encodes must remain bit-for-bit deterministic"
    );

    let yolo_mov = scratch.path().join("yolo.mov");
    let yolo_mov_enc = cli_ok(
        scratch.path(),
        &json!({
            "action": "encode",
            "source": source.to_string_lossy(),
            "output": yolo_mov.to_string_lossy(),
            "frames": frames,
            "width": width,
            "height": height,
            "bit_depth": 8,
            "chroma": "422",
            "bitrate_mbps": 145,
        }),
    );
    assert_eq!(yolo_mov_enc["resource_mode"], json!("yolo"), "{yolo_mov_enc}");
    assert_eq!(yolo_mov_enc["slice_count"], json!(cores), "{yolo_mov_enc}");
    assert_eq!(yolo_mov_enc["slice_bands"], json!(cores.min(mb_h)), "{yolo_mov_enc}");
    assert_eq!(yolo_mov_enc["workers"], json!(cores.min(mb_h)), "{yolo_mov_enc}");

    let yolo_dec = cli_ok(
        scratch.path(),
        &json!({
            "action": "decode",
            "source": yolo_mov.to_string_lossy(),
            "reference": source.to_string_lossy(),
        }),
    );
    assert_eq!(yolo_dec["resource_mode"], json!("yolo"), "{yolo_dec}");
    assert_eq!(yolo_dec["workers"], json!(cores.min(mb_h)), "{yolo_dec}");
    assert!(yolo_dec["psnr_luma_worst_db"].as_f64().unwrap_or(0.0) > 30.0);

    // Explicit user-requested worker counts above host core count must be honored without clamping.
    let explicit_workers = cores + 4;
    let explicit_out = scratch.path().join("explicit_workers.vc3");
    let explicit_enc = cli_ok(
        scratch.path(),
        &json!({
            "action": "encode",
            "source": source.to_string_lossy(),
            "output": explicit_out.to_string_lossy(),
            "frames": frames,
            "width": width,
            "height": height,
            "bit_depth": 8,
            "chroma": "422",
            "bitrate_mbps": 145,
            "workers": explicit_workers,
        }),
    );
    assert_eq!(explicit_enc["workers"], json!(explicit_workers), "{explicit_enc}");
    assert_eq!(explicit_enc["slice_count"], json!(explicit_workers), "{explicit_enc}");
    assert_eq!(
        explicit_enc["slice_bands"],
        json!(explicit_workers.min(mb_h)),
        "{explicit_enc}"
    );
    assert_eq!(fs::read(&std_out).unwrap(), fs::read(&explicit_out).unwrap());

    let explicit_dec = cli_ok(
        scratch.path(),
        &json!({
            "action": "decode",
            "source": explicit_out.to_string_lossy(),
            "reference": source.to_string_lossy(),
            "workers": explicit_workers,
        }),
    );
    assert_eq!(explicit_dec["workers"], json!(explicit_workers), "{explicit_dec}");
    assert!(explicit_dec["psnr_luma_worst_db"].as_f64().unwrap_or(0.0) > 30.0);
}

/// Full ST 2019-1:2026 (Avid DNx FAQ) raster range (2x2 through 16384x16384):
/// narrow even widths 2 through 14 must validate, encode, probe, and decode
/// cleanly across CLI, raw VC-3 streams, containers, and independent parsing.
#[test]
fn narrow_even_widths_2_through_14_encode_probe_and_decode_cli_and_containers() {
    let scratch = ScratchDir::new("narrow_widths");
    for width in [2usize, 4, 6, 8, 10, 12, 14] {
        let height = 2usize;
        let settings_resp = cli_ok(
            scratch.path(),
            &json!({
                "action": "settings",
                "family": "vc3_hr",
                "width": width,
                "height": height,
                "bit_depth": 8,
                "chroma": "422",
            }),
        );
        assert_eq!(settings_resp["settings"]["width"], json!(width));
        assert_eq!(settings_resp["settings"]["height"], json!(height));

        let src_422 = scratch.path().join(format!("narrow_{width}x{height}.yuv"));
        let raw_in = write_planar_422_picture(&src_422, width, height, 2);
        let stream = scratch.path().join(format!("narrow_{width}x{height}.vc3"));
        let decoded = scratch.path().join(format!("narrow_{width}x{height}_dec.raw"));

        let enc = cli_ok(
            scratch.path(),
            &json!({
                "action": "encode",
                "source": src_422.to_string_lossy(),
                "output": stream.to_string_lossy(),
                "frames": 2,
                "family": "vc3_hr",
                "width": width,
                "height": height,
                "bit_depth": 8,
                "chroma": "422",
                "bitrate_mbps": 145,
            }),
        );
        assert_eq!(enc["report"]["frames"], json!(2), "width={width}");

        let probe = cli_ok(
            scratch.path(),
            &json!({"action": "probe", "source": stream.to_string_lossy()}),
        );
        assert_eq!(probe["frames"], json!(2), "width={width}");
        let detail = &probe["report"]["frames_detail"][0];
        assert_eq!(detail["width"], json!(width), "width={width}");
        assert_eq!(detail["height"], json!(height), "width={width}");

        let dec = cli_ok(
            scratch.path(),
            &json!({
                "action": "decode",
                "source": stream.to_string_lossy(),
                "output": decoded.to_string_lossy(),
                "reference": src_422.to_string_lossy(),
            }),
        );
        assert_eq!(dec["frames"], json!(2), "width={width}");
        assert_eq!(dec["width"], json!(width), "width={width}");
        assert_eq!(dec["height"], json!(height), "width={width}");
        assert_eq!(
            fs::metadata(&decoded).unwrap().len() as usize,
            raw_in.len(),
            "width={width} decoded byte length"
        );
        assert!(
            dec["psnr_luma_worst_db"].as_f64().unwrap_or(0.0) > 30.0,
            "width={width} decode PSNR: {dec}"
        );

        let stream_bytes = fs::read(&stream).unwrap();
        let ref_frames = smpte_vc3_ref::decode_vc3_stream(&stream_bytes)
            .unwrap_or_else(|e| panic!("independent parser failed for width={width}: {e}"));
        assert_eq!(ref_frames.len(), 2, "width={width}");
        assert_eq!((ref_frames[0].width, ref_frames[0].height), (width, height));
    }

    // Verify container mux/probe/decode also accept narrow rasters (2x2 and 8x2).
    for (width, ext) in [(2usize, "mov"), (8usize, "mkv")] {
        let height = 2usize;
        let src = scratch.path().join(format!("narrow_{width}x{height}_{ext}.yuv"));
        write_planar_422_picture(&src, width, height, 2);
        let container = scratch.path().join(format!("narrow_{width}x{height}.{ext}"));
        let decoded = scratch.path().join(format!("narrow_{width}x{height}_{ext}.raw"));

        let enc = cli_ok(
            scratch.path(),
            &json!({
                "action": "encode",
                "source": src.to_string_lossy(),
                "output": container.to_string_lossy(),
                "frames": 2,
                "family": "vc3_hr",
                "width": width,
                "height": height,
                "bit_depth": 8,
                "chroma": "422",
                "bitrate_mbps": 145,
            }),
        );
        assert_eq!(enc["report"]["frames"], json!(2));
        let probe = cli_ok(
            scratch.path(),
            &json!({"action": "probe", "source": container.to_string_lossy()}),
        );
        assert_eq!(probe["report"]["frames_detail"][0]["width"], json!(width));
        assert_eq!(probe["report"]["frames_detail"][0]["height"], json!(height));
        let dec = cli_ok(
            scratch.path(),
            &json!({
                "action": "decode",
                "source": container.to_string_lossy(),
                "output": decoded.to_string_lossy(),
                "reference": src.to_string_lossy(),
            }),
        );
        assert_eq!(dec["width"], json!(width));
        assert_eq!(dec["height"], json!(height));
        assert!(dec["psnr_luma_worst_db"].as_f64().unwrap_or(0.0) > 30.0);
    }

    // Verify 16384 upper bound acceptance and out-of-range refusal via CLI.
    let max_ok = cli_ok(
        scratch.path(),
        &json!({
            "action": "settings",
            "family": "vc3_hr",
            "width": 16384,
            "height": 16384,
            "bit_depth": 8,
            "chroma": "422",
        }),
    );
    assert_eq!(max_ok["settings"]["width"], json!(16384));
    assert_eq!(max_ok["settings"]["height"], json!(16384));

    for bad in [
        json!({"action": "settings", "family": "vc3_hr", "width": 1, "height": 2}),
        json!({"action": "settings", "family": "vc3_hr", "width": 16386, "height": 2}),
        json!({"action": "settings", "family": "vc3_hr", "width": 2, "height": 16386}),
    ] {
        assert!(!cli_err(scratch.path(), &bad).is_empty(), "must reject {bad}");
    }
}

/// Regression (Findings 2, 4, 6): full 8..=16-bit I/O, independent alpha depth,
/// lossless RLE alpha (LLA=1), chroma-specific odd dimension parity, color tags,
/// and unbounded default `max_slice_bytes == 0` end-to-end through the CLI.
#[test]
fn vc3_cli_extended_bit_depths_independent_lossless_alpha_odd_dims_and_color_tags() {
    let scratch = ScratchDir::new("audit_repairs");

    // 1. Default max_slice_bytes is 0 (unbounded) and all 8..=16 bit depths validate on both HD and HR.
    for family in ["vc3_hd", "vc3_hr"] {
        for depth in 8u8..=16 {
            let res = cli_ok(
                scratch.path(),
                &json!({
                    "action": "settings",
                    "family": family,
                    "width": 1280,
                    "height": 720,
                    "bit_depth": depth,
                    "chroma": "422",
                }),
            );
            assert_eq!(res["settings"]["bit_depth"], json!(depth));
            assert_eq!(res["settings"]["max_slice_bytes"], json!(0));
        }
    }

    // 2. Odd-dimension chroma parity: 4:2:2 accepts even width + odd height (64x47),
    // 4:4:4 accepts odd width + odd height (15x17), 4:2:0 rejects odd height or width.
    assert!(cli_err(
        scratch.path(),
        &json!({"action": "settings", "width": 63, "height": 48, "chroma": "422"})
    )
    .contains("even width"));
    assert!(cli_err(
        scratch.path(),
        &json!({"action": "settings", "width": 64, "height": 47, "chroma": "420"})
    )
    .contains("even height"));

    // Encode, probe, and decode 15x17 11-bit 4:4:4 with independent 16-bit lossless RLE alpha (LLA=1)
    // and user-selected BT.2020 + PQ + full range color tags.
    let (w, h) = (15usize, 17usize);
    let src_path = scratch.path().join("odd_11bit_444.raw");
    let alpha_path = scratch.path().join("odd_16bit_alpha.raw");
    let stream_path = scratch.path().join("odd_11bit_lla.vc3");
    let dec_path = scratch.path().join("odd_11bit_dec.raw");

    let mut video_bytes = Vec::with_capacity(w * h * 3 * 2);
    for plane in 0..3usize {
        for y in 0..h {
            for x in 0..w {
                let v = ((128 + x * 41 + y * 53 + plane * 211) % 2048) as u16;
                video_bytes.extend_from_slice(&v.to_le_bytes());
            }
        }
    }
    fs::write(&src_path, &video_bytes).unwrap();

    let mut alpha_samples = Vec::with_capacity(w * h);
    let mut alpha_bytes = Vec::with_capacity(w * h * 2);
    for y in 0..h {
        for x in 0..w {
            let a = if x < 5 {
                0u16
            } else if x < 10 {
                65_535u16
            } else {
                ((x * 1999 + y * 3571) % 65_536) as u16
            };
            alpha_samples.push(a);
            alpha_bytes.extend_from_slice(&a.to_le_bytes());
        }
    }
    fs::write(&alpha_path, &alpha_bytes).unwrap();

    let enc = cli_ok(
        scratch.path(),
        &json!({
            "action": "encode",
            "source": src_path.to_string_lossy(),
            "alpha_source": alpha_path.to_string_lossy(),
            "output": stream_path.to_string_lossy(),
            "frames": 1,
            "family": "vc3_hr",
            "width": w,
            "height": h,
            "bit_depth": 11,
            "chroma": "444",
            "alpha": true,
            "alpha_bit_depth": 16,
            "lossless_alpha": true,
            "color_primaries": "bt2020",
            "color_transfer": "pq",
            "color_matrix": "bt2020nc",
            "full_range": true,
            "bitrate_mbps": 440,
        }),
    );
    assert_eq!(enc["report"]["frames"], json!(1));
    let raw_stream = fs::read(&stream_path).unwrap();
    assert_eq!(raw_stream[0x07], 0xA3, "ALP=1 and LLA=1 must be set in Coding Control A");

    let probe = cli_ok(
        scratch.path(),
        &json!({"action": "probe", "source": stream_path.to_string_lossy()}),
    );
    let detail = &probe["report"]["frames_detail"][0];
    assert_eq!(detail["width"], json!(w));
    assert_eq!(detail["height"], json!(h));
    assert_eq!(detail["bit_depth"], json!(11));
    assert_eq!(detail["alpha"], json!(true));
    assert_eq!(detail["alpha_bit_depth"], json!(16));
    assert_eq!(detail["lossless_alpha"], json!(true));
    assert_eq!(detail["color_primaries"], json!(9));
    assert_eq!(detail["color_transfer"], json!(16));
    assert_eq!(detail["color_matrix"], json!(9));
    assert_eq!(detail["full_range"], json!(true));

    let dec = cli_ok(
        scratch.path(),
        &json!({
            "action": "decode",
            "source": stream_path.to_string_lossy(),
            "output": dec_path.to_string_lossy(),
            "reference": src_path.to_string_lossy(),
            "alpha_source": alpha_path.to_string_lossy(),
        }),
    );
    assert_eq!(dec["bit_depth"], json!(11));
    assert_eq!(dec["alpha_bit_depth"], json!(16));
    assert_eq!(dec["lossless_alpha"], json!(true));
    assert_eq!(dec["color_primaries"], json!(9));
    assert_eq!(dec["color_transfer"], json!(16));
    assert_eq!(dec["color_matrix"], json!(9));
    assert_eq!(dec["full_range"], json!(true));
    assert!(dec["psnr_luma_worst_db"].as_f64().unwrap_or(0.0) > 30.0);
    assert_eq!(
        dec["psnr_alpha_worst_db"].as_f64().unwrap_or(0.0),
        999.0,
        "lossless RLE alpha must report infinite/lossless PSNR sentinel"
    );

    // Verify decoded alpha plane bytes on disk are bit-for-bit identical to input 16-bit alpha.
    let decoded_raw = fs::read(&dec_path).unwrap();
    let plane_bytes = w * h * 2;
    assert_eq!(decoded_raw.len(), plane_bytes * 4);
    assert_eq!(&decoded_raw[plane_bytes * 3..], alpha_bytes.as_slice());
}
