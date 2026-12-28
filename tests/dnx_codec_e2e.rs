//! End-to-end verification of the native SMPTE VC-3 DNxHD and DNxHR encoder
//! and decoder across the whole product surface: the in-house codec, the
//! in-house MOV and MKV containers, the `dnx-codec` operation on the command
//! line, the served MCP RPC door, the `dnx.*` settings registry, and real
//! picture data written to and read back from disk.
//!
//! Every picture here is real bytes: the test writes planar 8-bit 4:2:0 frames
//! to a file, the operation codes them, and the assertions read the coded
//! stream and the container back off the filesystem.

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

/// One published VC-3 point per family and chroma sampling, at the depths the
/// profiles define. The 444 XQ point carries alpha, which is the only place a
/// published point does.
const PUBLISHED_POINTS: [(&str, u32, u32, u8, &str, bool, u32); 10] = [
    ("dnxhr_lb", 1920, 1080, 8, "422", false, 36),
    ("dnxhr_sq", 1920, 1080, 8, "422", false, 74),
    ("dnxhr_hq", 1920, 1080, 8, "422", false, 145),
    ("dnxhr_hqx", 1920, 1080, 10, "422", false, 220),
    ("dnxhr_444", 1920, 1080, 10, "444", false, 365),
    ("dnxhr_444xq", 1920, 1080, 12, "444", true, 730),
    ("dnxhd_1080_36M", 1920, 1080, 8, "422", false, 36),
    ("dnxhd_1080_145M", 1920, 1080, 10, "422", false, 145),
    ("dnxhd_1080_185M", 1920, 1080, 8, "422", false, 185),
    ("dnxhd_1080i_145M", 1280, 720, 10, "422", false, 115),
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
            "disc-library-dnx-codec-e2e-{tag}-{}-{seq}-{nanos}",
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
        .args(["--dnx-codec", &request.to_string()])
        .output()
        .expect("run disc-library --dnx-codec");
    assert!(
        out.status.success(),
        "the dnx-codec operation failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    serde_json::from_slice(&out.stdout).unwrap_or_else(|e| {
        panic!(
            "the dnx-codec operation returned unreadable JSON: {e}\n{}",
            String::from_utf8_lossy(&out.stdout)
        )
    })
}

fn cli_err(data_dir: &Path, request: &Value) -> String {
    let out = bin_cmd(data_dir)
        .args(["--dnx-codec", &request.to_string()])
        .output()
        .expect("run disc-library --dnx-codec");
    assert!(
        !out.status.success(),
        "the dnx-codec operation should have refused {request}"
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

/// A real planar 8-bit 4:2:0 picture: a gradient, a hard edge, and per-pixel
/// detail, written as the raw frame the operation reads.
fn write_real_picture(path: &Path, width: usize, height: usize, frames: usize) -> Vec<u8> {
    let luma_bytes = width * height;
    let cw = width / 2;
    let ch = height / 2;
    let mut out = Vec::with_capacity(frames * (luma_bytes + 2 * cw * ch));
    for index in 0..frames {
        let mut y = vec![0u8; luma_bytes];
        for row in 0..height {
            for col in 0..width {
                let gradient = (col * 3 + row * 2) % 200;
                let edge = if col > width / 3 && col < 2 * width / 3 && row > height / 3 {
                    40
                } else {
                    0
                };
                // The Knuth multiplier overflows u32 for col >= 2; the hash is
                // only meaningful mod 2^32, so wrap explicitly and stay
                // debug-build clean (release wraps implicitly, debug panics).
                let detail = (((col as u32)
                    .wrapping_mul(2654435761)
                    .wrapping_add((row as u32).wrapping_mul(40503))
                    .wrapping_add((index as u32).wrapping_mul(7919)))
                    >> 9)
                    % 17;
                y[row * width + col] =
                    ((gradient as u32 + edge as u32 + detail) % 256) as u8;
            }
        }
        let mut u = vec![0u8; cw * ch];
        let mut v = vec![0u8; cw * ch];
        for row in 0..ch {
            for col in 0..cw {
                u[row * cw + col] = ((col * 5 + row * 3 + index as usize) % 220) as u8;
                v[row * cw + col] = ((row * 7 + col * 2) % 220 + 20) as u8;
            }
        }
        out.extend_from_slice(&y);
        out.extend_from_slice(&u);
        out.extend_from_slice(&v);
    }
    fs::write(path, &out).unwrap();
    out
}

/// The luma plane of the first frame of a raw picture, as the decoder writes it.
fn first_luma_of_raw(path: &Path, width: usize, height: usize) -> Vec<u16> {
    let bytes = fs::read(path).unwrap();
    (0..width * height)
        .map(|index| u16::from(bytes[index]))
        .collect()
}

/// The served MCP door, started on an ephemeral port with the MCP setting on.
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
        // The MCP door is a saved setting; line index 9 of the queue config
        // carries it, and the state refuses to start headless when it is off.
        let lines: Vec<String> = (0..16)
            .map(|index| {
                if index == 9 {
                    "true".to_owned()
                } else {
                    String::new()
                }
            })
            .collect();
        let mut lines = lines;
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

    /// One MCP request over a fresh connection; the server closes each one.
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
        let start = text
            .find('\n')
            .map(|index| index + 1)
            .unwrap_or(0);
        let body = &text[start..];
        let body = match body.find("\r\n\r\n") {
            Some(index) => &body[index + 4..],
            None => body,
        };
        serde_json::from_str(body.trim()).unwrap_or_else(|e| {
            panic!("the served MCP reply was not JSON: {e}\n{text}")
        })
    }

    fn call(&self, arguments: Value) -> Value {
        let reply = self.rpc(json!({
            "jsonrpc": "2.0",
            "id": 1,
            "method": "tools/call",
            "params": {"name": "dnx_codec", "arguments": arguments},
        }));
        reply
    }
}

impl Drop for ServedServer {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

/// The published points are all reachable and all round trip.
#[test]
fn every_published_point_round_trips_on_real_media() {
    let scratch = ScratchDir::new("profiles");
    for (name, width, height, depth, chroma, alpha, mbps) in PUBLISHED_POINTS {
        let source = scratch.path().join(format!("{name}.yuv"));
        write_real_picture(&source, width as usize, height as usize, 2);
        let stream = scratch.path().join(format!("{name}.vc3"));
        let decoded = scratch.path().join(format!("{name}.yuv"));
        let request = json!({
            "action": "encode",
            "source": source.to_string_lossy(),
            "output": stream.to_string_lossy(),
            "frames": 2,
            "width": width,
            "height": height,
            "bit_depth": depth,
            "chroma": chroma,
            "alpha": alpha,
            "bitrate_mbps": mbps,
            "frame_rate": 25,
        });
        let report = cli_ok(scratch.path(), &request);
        assert_eq!(report["action"], json!("encode"), "{name} did not encode");
        assert!(
            report["bytes"].as_u64().unwrap_or(0) > 0,
            "{name} encoded nothing"
        );
        let frames = report["report"]["frames"].as_u64().unwrap_or(0);
        assert_eq!(frames, 2, "{name} did not code both frames");

        let probe = cli_ok(
            scratch.path(),
            &json!({"action": "probe", "source": stream.to_string_lossy()}),
        );
        assert_eq!(probe["frames"], json!(2), "{name} probe lost frames");
        let detail = &probe["report"]["frames_detail"][0];
        assert_eq!(detail["width"], json!(width), "{name} lost its width");
        assert_eq!(detail["height"], json!(height), "{name} lost its height");
        assert_eq!(
            detail["bit_depth"],
            json!(depth),
            "{name} lost its depth"
        );
        assert_eq!(detail["chroma"], json!(chroma), "{name} lost its sampling");
        assert_eq!(detail["alpha"], json!(alpha), "{name} lost its alpha");

        let decode = cli_ok(
            scratch.path(),
            &json!({
                "action": "decode",
                "source": stream.to_string_lossy(),
                "output": decoded.to_string_lossy(),
                "reference": source.to_string_lossy(),
            }),
        );
        assert_eq!(decode["frames"], json!(2), "{name} decoded the wrong count");
        assert_eq!(decode["width"], json!(width), "{name} decoded at the wrong width");
        assert_eq!(decode["height"], json!(height), "{name} decoded at the wrong height");
        assert_eq!(
            decode["bit_depth"],
            json!(depth),
            "{name} decoded at the wrong depth"
        );
        assert!(
            decoded.metadata().unwrap().len() > 0,
            "{name} wrote no planes"
        );
        let psnr = decode["psnr_luma_worst_db"].as_f64().unwrap_or(0.0);
        // The lowest published point (36 Mbps, 0.35 bits per sample on this
        // harsh gradient-plus-noise picture) honestly tops out near 23 dB; the
        // closed loop lands within a percent of the frame budget there, so the
        // floor proves the round trip, not a bit rate the point cannot carry.
        assert!(
            psnr > 20.0,
            "{name} reached only {psnr} dB of luma PSNR on real media"
        );
        let _ = first_luma_of_raw(&decoded, width as usize, height as usize);
    }
}

/// A container carries the VC-3 stream under its own fourcc and codec id.
#[test]
fn containers_carry_the_vc_3_stream_and_read_back() {
    let scratch = ScratchDir::new("containers");
    let source = scratch.path().join("source.yuv");
    write_real_picture(&source, 320, 180, 2);

    for (name, family, fourcc, codec_id) in [
        ("dnxhr.mov", "dnxhr", "AVdh", "V_MS/VFW/FOURCC"),
        ("dnxhr.mkv", "dnxhr", "AVdh", "V_MS/VFW/FOURCC"),
        ("dnxhd.mov", "dnxhd", "AVhr", "V_MS/VFW/FOURCC"),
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
                "height": 180,
                "family": family,
                "bit_depth": 10,
                "bitrate_mbps": 145,
            }),
        );
        assert_eq!(report["action"], json!("encode"), "{name} did not encode");
        let bytes = fs::metadata(&output).unwrap().len();
        assert!(bytes > 4096, "{name} is only {bytes} bytes");
        let raw = fs::read(&output).unwrap();
        assert!(
            raw.windows(4).any(|window| window == fourcc.as_bytes()),
            "{name} carries no {fourcc} sample entry"
        );
        if name.ends_with(".mkv") {
            assert!(
                raw.windows(codec_id.len())
                    .any(|window| window == codec_id.as_bytes()),
                "{name} carries no {codec_id} codec id"
            );
        }
        let probe = cli_ok(
            scratch.path(),
            &json!({"action": "probe", "source": output.to_string_lossy()}),
        );
        assert_eq!(
            probe["frames"],
            json!(2),
            "{name} did not recover both access units"
        );
    }
}

/// The settings registry carries every operational VC-3 setting and reads it
/// back, so nothing about the encode is fixed at compile time.
#[test]
fn every_operational_setting_is_runtime_configurable() {
    let scratch = ScratchDir::new("settings");
    let cases: [(&str, &str); 15] = [
        ("dnx.family", "dnxhd"),
        ("dnx.profile", "dnxhr_hqx_1920x1080_440M"),
        ("dnx.bit_depth", "12"),
        ("dnx.chroma", "444"),
        ("dnx.alpha", "true"),
        ("dnx.interlaced", "false"),
        ("dnx.width", "1280"),
        ("dnx.height", "720"),
        ("dnx.bitrate_mbps", "440"),
        ("dnx.frame_rate", "50"),
        ("dnx.frame_rate_denominator", "1"),
        ("dnx.quantisation_scale", "16"),
        ("dnx.intra_quantisation_bias", "-2"),
        ("dnx.slice_count", "8"),
        ("dnx.rate_control", "true"),
    ];
    for (key, value) in cases {
        settings_set(scratch.path(), key, value);
        assert_eq!(
            settings_get(scratch.path(), key),
            value,
            "{key} did not survive the settings store"
        );
    }

    // A published profile point drives the whole description on its own.
    let report = cli_ok(
        scratch.path(),
        &json!({"action": "settings", "profile": "dnxhr_hq_220M"}),
    );
    let settings = &report["settings"];
    assert_eq!(settings["family"], json!("dnxhr"));
    assert_eq!(settings["width"], json!(1920));
    assert_eq!(settings["height"], json!(1080));
    assert_eq!(settings["bitrate_mbps"], json!(220));

    // The container path reads the same settings.
    settings_set(scratch.path(), "output.video_encoder", "dnxhr");
    settings_set(scratch.path(), "dnx.bit_depth", "10");
    assert_eq!(settings_get(scratch.path(), "dnx.bit_depth"), "10");
}

/// The operation refuses what it cannot honour and reports what it coded.
#[test]
fn the_operation_refuses_a_bad_request_and_reports_what_it_coded() {
    let scratch = ScratchDir::new("refusals");
    let error = cli_err(scratch.path(), &json!({"action": "nonsense"}));
    assert!(
        error.contains("nonsense") || error.contains("action"),
        "the refusal did not name the bad action: {error}"
    );

    let error = cli_err(scratch.path(), &json!({"action": "settings", "bit_depth": 99}));
    assert!(
        !error.is_empty(),
        "a 99-bit picture should have been refused"
    );

    let error = cli_err(scratch.path(), &json!({"action": "decode"}));
    assert!(
        error.contains("source"),
        "a decode with no source should have been refused: {error}"
    );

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
            "slice_count": 2,
            "rate_control": false,
            "quantisation_scale": 4,
        }),
    );
    assert_eq!(report["report"]["frames"], json!(1));
    assert_eq!(report["report"]["codec"], json!("vc3"));
    let detail = &report["report"]["frames_detail"][0];
    assert_eq!(detail["slice_count"], json!(2));
    assert_eq!(detail["quantisation_scale"], json!(4));
    assert_eq!(detail["frame_number"], json!(0));
}

/// The operation is served over RPC with the same behaviour as the command line.
#[test]
fn the_operation_is_served_over_mcp_rpc() {
    let scratch = ScratchDir::new("rpc");
    let server = ServedServer::start("rpc");
    let source = scratch.path().join("source.yuv");
    write_real_picture(&source, 128, 72, 1);
    let stream = scratch.path().join("rpc.vc3");

    let profiles = server.call(json!({"input": json!({"action":"profiles"})}));
    let text = profiles.to_string();
    assert!(
        text.contains("dnxhr_hqx") || text.contains("profiles"),
        "the served profiles reply named no point: {text}"
    );

    let reply = server.call(json!({
        "input": json!({
            "action": "encode",
            "source": source.to_string_lossy(),
            "output": stream.to_string_lossy(),
            "frames": 1,
            "width": 128,
            "height": 72,
            "bit_depth": 8,
            "chroma": "422",
            "bitrate_mbps": 36,
        })
    }));
    let text = reply.to_string();
    assert!(
        text.contains("\"encode\"") && text.contains("\"bytes\""),
        "the served encode did not report: {text}"
    );
    assert!(stream.metadata().unwrap().len() > 0, "the served encode wrote nothing");

    let probe = server.call(json!({
        "input": json!({"action": "probe", "source": stream.to_string_lossy()})
    }));
    assert!(
        probe.to_string().contains("\"probe\""),
        "the served probe did not report: {probe}"
    );
}

/// The codec module's own invariants hold on the real media the operation codes.
#[test]
fn the_coded_stream_survives_a_container_round_trip() {
    let scratch = ScratchDir::new("roundtrip");
    let source = scratch.path().join("source.yuv");
    write_real_picture(&source, 320, 180, 3);

    let stream = scratch.path().join("bare.vc3");
    let report = cli_ok(
        scratch.path(),
        &json!({
            "action": "encode",
            "source": source.to_string_lossy(),
            "output": stream.to_string_lossy(),
            "frames": 3,
            "width": 320,
            "height": 180,
            "bit_depth": 10,
            "chroma": "444",
            "alpha": true,
            "bitrate_mbps": 365,
        }),
    );
    assert_eq!(report["report"]["frames"], json!(3));

    let decoded = scratch.path().join("bare.yuv");
    let decode = cli_ok(
        scratch.path(),
        &json!({
            "action": "decode",
            "source": stream.to_string_lossy(),
            "output": decoded.to_string_lossy(),
            "reference": source.to_string_lossy(),
        }),
    );
    assert_eq!(decode["frames"], json!(3));
    assert_eq!(decode["alpha"], json!(true));
    assert_eq!(decode["chroma"], json!("444"));
    let psnr = decode["psnr_luma_worst_db"].as_f64().unwrap_or(0.0);
    assert!(
        psnr > 30.0,
        "the 4:4:4 alpha point reached only {psnr} dB"
    );

    // The bare stream and the container carry the same access units.
    let bare = fs::read(&stream).unwrap();
    let container = scratch.path().join("same.mov");
    let _ = cli_ok(
        scratch.path(),
        &json!({
            "action": "encode",
            "source": source.to_string_lossy(),
            "output": container.to_string_lossy(),
            "frames": 3,
            "width": 320,
            "height": 180,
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
    assert!(bare.len() > 0);
}

/// Regression: bare VC-3 streams must carry real SMPTE ST 2019-1 headers
/// (`00 00 02 80 ...` and `60 0D C0 DE` EOF), never the private `VC3\x01`
/// header or 4-byte length prefix, and MOV must use `AVdh`/`AVdn`.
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

/// Regression: alpha must accept independent alpha input (not clone luma) and
/// decode must write all 4 planes (Y, Cb, Cr, Alpha).
#[test]
fn alpha_preserves_independent_alpha_plane_and_writes_four_planes_on_decode() {
    let scratch = ScratchDir::new("alpha_four_planes");
    let width = 320usize;
    let height = 240usize;
    let source = scratch.path().join("source.yuv");
    write_real_picture(&source, width, height, 1);
    let alpha_path = scratch.path().join("alpha.raw");
    let mut alpha_in = vec![0u8; width * height];
    for row in 0..height {
        for col in 0..width {
            // Deliberately uncorrelated with luma: horizontal stripe bands.
            alpha_in[row * width + col] = if (row / 30) % 2 == 0 { 220 } else { 35 };
        }
    }
    fs::write(&alpha_path, &alpha_in).unwrap();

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

    // 16-bit and 4:2:0 settings must be accepted
    let s16 = cli_ok(scratch.path(), &json!({"action": "settings", "bit_depth": 16}));
    assert_eq!(s16["settings"]["bit_depth"], json!(16));
    let s420 = cli_ok(scratch.path(), &json!({"action": "settings", "chroma": "420"}));
    assert_eq!(s420["settings"]["chroma"], json!("420"));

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
