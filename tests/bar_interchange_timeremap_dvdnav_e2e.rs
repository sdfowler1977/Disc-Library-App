//! Real end-to-end vertical integration tests for BAR-audit items:
//! - FAIL-009 + FAIL-023: `time_remap` (uncapped refinements, R4 multicore
//!   `std::thread::scope` parallelism bit-identical to single-thread, speed
//!   ramps, WSOLA + phase-vocoder audio time-stretch, CLI, `--serve` RPC,
//!   settings registry, and `--pipeline`).
//! - FAIL-011: `interchange_atoms` (MP4/MOV/XMP/MXF/EDL metadata atoms,
//!   markers, timecode, reel names, language tags, CLI `--interchange-read` /
//!   `--interchange-write`, `--serve` RPC, settings registry, playback-only
//!   gate, and `--pipeline` metadata preservation).
//! - FAIL-013: unified `dvd_nav` (folded `title_set` angle-block selection,
//!   seamless-branching chapter maps, CLUT + subtitle stream discovery, SPU
//!   highlight/alpha decode, CLI `--dvd-nav` / `--ifo` / `--spu` / `--subpicture`,
//!   and `--serve` RPC `dvd_nav`).

#[path = "../src/media_pipeline/mpeg2.rs"]
mod mpeg2;

use std::fs;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use mpeg2::{generate_mpeg2_clip, Mpeg2ClipSpec, VideoAspect};
use serde_json::{json, Value};

static SEQ: AtomicU64 = AtomicU64::new(0);

struct WorkDir(PathBuf);

impl WorkDir {
    fn new(label: &str) -> Self {
        let stamp = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let n = SEQ.fetch_add(1, Ordering::SeqCst);
        let path = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("bloat/tmp")
            .join(format!("bar-e2e-{label}-{}-{stamp}-{n}", std::process::id()));
        fs::create_dir_all(&path).expect("create temp dir");
        // Line 10 = "true" enables --serve MCP bridge.
        let mut settings = [""; 11];
        settings[9] = "true";
        fs::write(path.join("settings"), settings.join("\n")).expect("write settings");
        Self(path)
    }

    fn path(&self, name: &str) -> PathBuf {
        self.0.join(name)
    }

    fn cmd(&self) -> Command {
        let mut c = Command::new(env!("CARGO_BIN_EXE_disc-library"));
        c.env("DISC_LIBRARY_DATA", &self.0);
        c
    }

    fn run_json(&self, args: &[&str]) -> Value {
        let out = self.cmd().args(args).output().expect("spawn disc-library");
        assert!(
            out.status.success(),
            "CLI {:?} failed:\nstdout: {}\nstderr: {}",
            args,
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr),
        );
        serde_json::from_slice(&out.stdout).unwrap_or_else(|e| {
            panic!(
                "CLI {:?} returned non-JSON: {e}\nstdout: {}",
                args,
                String::from_utf8_lossy(&out.stdout)
            )
        })
    }

    fn write_m2v(&self, name: &str, frames: usize) -> PathBuf {
        let p = self.path(name);
        let bytes = generate_mpeg2_clip(&Mpeg2ClipSpec {
            width: 64,
            height: 32,
            aspect: VideoAspect::Ratio4x3,
            frame_count: frames as u32,
            telecined: false,
            letterboxed: false,
            luma_level: 110,
        });
        assert!(bytes.len() > 100);
        fs::write(&p, bytes).unwrap();
        p
    }

    fn write_stereo_wav(&self, name: &str, rate: u32, frames: usize) -> PathBuf {
        let p = self.path(name);
        let channels: u16 = 2;
        let bits: u16 = 16;
        let data_bytes = (frames * usize::from(channels) * 2) as u32;
        let mut wav = Vec::with_capacity(44 + data_bytes as usize);
        wav.extend_from_slice(b"RIFF");
        wav.extend_from_slice(&(36 + data_bytes).to_le_bytes());
        wav.extend_from_slice(b"WAVEfmt ");
        wav.extend_from_slice(&16u32.to_le_bytes());
        wav.extend_from_slice(&1u16.to_le_bytes()); // PCM
        wav.extend_from_slice(&channels.to_le_bytes());
        wav.extend_from_slice(&rate.to_le_bytes());
        wav.extend_from_slice(&(rate * u32::from(channels) * 2).to_le_bytes());
        wav.extend_from_slice(&(channels * 2).to_le_bytes());
        wav.extend_from_slice(&bits.to_le_bytes());
        wav.extend_from_slice(b"data");
        wav.extend_from_slice(&data_bytes.to_le_bytes());
        for i in 0..frames {
            let t = i as f64 / rate as f64;
            let l = ((2.0 * std::f64::consts::PI * 440.0 * t).sin() * 14000.0) as i16;
            let r = ((2.0 * std::f64::consts::PI * 660.0 * t).sin() * 14000.0) as i16;
            wav.extend_from_slice(&l.to_le_bytes());
            wav.extend_from_slice(&r.to_le_bytes());
        }
        fs::write(&p, wav).unwrap();
        p
    }

    fn build_mp4_with_audio(&self, name: &str, frames: usize) -> PathBuf {
        let m2v = self.write_m2v(&format!("{name}.src.m2v"), frames);
        let wav = self.write_stereo_wav(&format!("{name}.src.wav"), 48_000, 12_000);
        let mp4 = self.path(name);
        let out = self
            .cmd()
            .args([
                "--pipeline",
                m2v.to_str().unwrap(),
                mp4.to_str().unwrap(),
                "archival-master",
                "--soundtrack",
                wav.to_str().unwrap(),
                "--cpu",
            ])
            .output()
            .expect("pipeline mp4");
        assert!(
            out.status.success(),
            "build_mp4_with_audio failed: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        assert!(mp4.is_file());
        mp4
    }
}

impl Drop for WorkDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

struct RpcServer {
    port: u16,
    key: String,
    child: Child,
}

impl RpcServer {
    fn start(work: &WorkDir) -> Self {
        let port = TcpListener::bind("127.0.0.1:0")
            .unwrap()
            .local_addr()
            .unwrap()
            .port();
        let mut child = Command::new(env!("CARGO_BIN_EXE_disc-library"))
            .args(["--serve", &port.to_string()])
            .env("DISC_LIBRARY_DATA", &work.0)
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .expect("spawn --serve");
        let mut stdout = BufReader::new(child.stdout.take().unwrap());
        let mut line = String::new();
        stdout.read_line(&mut line).expect("server address line");
        assert!(
            line.trim().starts_with("http://127.0.0.1:"),
            "unexpected server banner: {line:?}"
        );
        let key = fs::read_to_string(work.path("harness-v2.key"))
            .expect("read bearer key")
            .trim()
            .to_string();
        let server = Self { port, key, child };
        let (status, _) = server.post(&json!({
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize",
            "params": {
                "protocolVersion": "2025-11-25",
                "clientInfo": {"name": "bar-e2e", "version": "1.0"},
                "capabilities": {}
            }
        }));
        assert_eq!(status, 200);
        let (status, _) = server.post(&json!({
            "jsonrpc": "2.0",
            "method": "notifications/initialized"
        }));
        assert_eq!(status, 202);
        server
    }

    fn post(&self, body: &Value) -> (u16, Value) {
        let bytes = body.to_string().into_bytes();
        let mut stream = TcpStream::connect(("127.0.0.1", self.port)).expect("connect rpc");
        stream
            .set_read_timeout(Some(Duration::from_secs(120)))
            .unwrap();
        let req = format!(
            "POST /mcp HTTP/1.1\r\nHost: 127.0.0.1:{}\r\nAuthorization: Bearer {}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
            self.port,
            self.key,
            bytes.len()
        );
        stream.write_all(req.as_bytes()).unwrap();
        stream.write_all(&bytes).unwrap();
        stream.flush().unwrap();
        let mut raw = Vec::new();
        stream.read_to_end(&mut raw).unwrap();
        let split = raw
            .windows(4)
            .position(|w| w == b"\r\n\r\n")
            .expect("http header separator");
        let head = String::from_utf8_lossy(&raw[..split]);
        let status: u16 = head
            .lines()
            .next()
            .unwrap()
            .split_whitespace()
            .nth(1)
            .unwrap()
            .parse()
            .unwrap();
        let payload = &raw[split + 4..];
        if payload.is_empty() {
            return (status, Value::Null);
        }
        (status, serde_json::from_slice(payload).unwrap())
    }

    fn call_tool(&self, id: u64, name: &str, arguments: Value) -> Value {
        let (status, resp) = self.post(&json!({
            "jsonrpc": "2.0",
            "id": id,
            "method": "tools/call",
            "params": {"name": name, "arguments": arguments}
        }));
        assert_eq!(status, 200, "tools/call {name} HTTP status: {resp}");
        assert!(
            resp.get("error").is_none(),
            "tools/call {name} returned JSON-RPC error: {resp}"
        );
        assert_ne!(
            resp["result"]["isError"],
            json!(true),
            "tools/call {name} returned tool error: {resp}"
        );
        let text = resp["result"]["content"][0]["text"]
            .as_str()
            .expect("tool call text response");
        serde_json::from_str(text).unwrap_or_else(|e| {
            panic!("tools/call {name} non-JSON text: {e}\ntext={text}")
        })
    }
}

impl Drop for RpcServer {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

fn find_box<'a>(bytes: &'a [u8], tag: &[u8; 4]) -> Option<&'a [u8]> {
    let mut pos = 0;
    while pos + 8 <= bytes.len() {
        let size = u32::from_be_bytes(bytes[pos..pos + 4].try_into().ok()?) as usize;
        if size < 8 || pos + size > bytes.len() {
            break;
        }
        if &bytes[pos + 4..pos + 8] == tag {
            return Some(&bytes[pos + 8..pos + size]);
        }
        pos += size;
    }
    None
}

// ---------------------------------------------------------------------------
// 1. FAIL-009 + FAIL-023: time_remap end-to-end (CLI, settings, RPC, pipeline)
// ---------------------------------------------------------------------------

#[test]
fn time_remap_e2e_cli_settings_rpc_multicore_and_pipeline() {
    let work = WorkDir::new("timeremap");
    let source_mp4 = work.build_mp4_with_audio("source.mp4", 4);

    // Settings registry exposes uncapped refinements, workers, interpolation, audio_stretch.
    let set_ref = work.run_json(&["--settings-set", "time_remap.refinements=8"]);
    assert_eq!(set_ref["value"], json!(8));
    let set_workers = work.run_json(&["--settings-set", "time_remap.workers=4"]);
    assert_eq!(set_workers["value"], json!(4));
    let set_interp = work.run_json(&["--settings-set", "time_remap.interpolation=motion"]);
    assert_eq!(set_interp["value"], json!("motion"));
    let set_stretch = work.run_json(&["--settings-set", "time_remap.audio_stretch=wsola"]);
    assert_eq!(set_stretch["value"], json!("wsola"));

    // Verify CLI --time-remap with workers=1 vs workers=4 on real video+audio MP4
    // using speed-ramp segments, uncapped refinements=6, and WSOLA audio stretch.
    let out_w1 = work.path("remap_w1.mp4");
    let out_w4 = work.path("remap_w4.mp4");
    let segments = json!([
        {"kind": "play", "start": 0.0, "end": 0.08, "from": 1.5, "to": 2.5, "shape": "bezier", "direction": "forward"},
        {"kind": "hold", "at": 0.08, "seconds": 0.08}
    ]);
    let rec_w1 = work.run_json(&[
        "--time-remap",
        &json!({
            "source": source_mp4,
            "output": out_w1,
            "segments": segments,
            "interpolation": "motion",
            "refinements": 6,
            "workers": 1,
            "audio_stretch": "wsola"
        })
        .to_string(),
    ]);
    let rec_w4 = work.run_json(&[
        "--time-remap",
        &json!({
            "source": source_mp4,
            "output": out_w4,
            "segments": segments,
            "interpolation": "motion",
            "refinements": 6,
            "workers": 4,
            "audio_stretch": "wsola"
        })
        .to_string(),
    ]);
    assert_eq!(rec_w1["refinements"], json!(6));
    assert_eq!(rec_w1["workers"], json!(1));
    assert_eq!(rec_w4["workers"], json!(4));
    assert_eq!(rec_w1["audio_stretch"], json!("wsola"));
    assert_eq!(rec_w1["frames"], rec_w4["frames"]);
    assert!(rec_w1["frames"].as_u64().unwrap() >= 4);

    let bytes_w1 = fs::read(&out_w1).unwrap();
    let bytes_w4 = fs::read(&out_w4).unwrap();
    assert!(find_box(&bytes_w1, b"ftyp").is_some());
    assert!(find_box(&bytes_w1, b"moov").is_some());
    assert!(find_box(&bytes_w1, b"mdat").is_some());
    assert_eq!(
        bytes_w1, bytes_w4,
        "multicore workers=4 MP4 render must be bit-identical to workers=1"
    );

    // Phase-vocoder audio time-stretch on real WAV via CLI shorthand `apply`.
    let wav = work.write_stereo_wav("tone.wav", 48_000, 9_600);
    let wav_out = work.path("tone_phase.wav");
    let wav_rec = work.run_json(&[
        "--time-remap",
        "apply",
        &json!({
            "source": wav,
            "output": wav_out,
            "speed": 2.0,
            "audio_stretch": "phase",
            "workers": 2
        })
        .to_string(),
    ]);
    assert_eq!(wav_rec["detail"]["audio_stretch"], json!("phase"));
    assert_eq!(wav_rec["detail"]["workers"], json!(2));
    assert!(wav_rec["frames"].as_u64().unwrap() > 14_000);
    assert!(wav_out.is_file());

    // Live --serve RPC calls: time_remap_preview (with PNG output) + time_remap_apply.
    let server = RpcServer::start(&work);
    let preview_png = work.path("preview.png");
    let preview = server.call_tool(
        10,
        "time_remap_preview",
        json!({
            "source": source_mp4,
            "speed": 2.0,
            "interpolation": "motion",
            "refinements": 6,
            "workers": 2,
            "preview_frame": 2,
            "output": preview_png
        }),
    );
    assert!(preview["output_frames"].as_u64().unwrap() >= 6);
    assert_eq!(preview["refinements"], json!(6));
    assert_eq!(preview["workers"], json!(2));
    let png_bytes = fs::read(&preview_png).unwrap();
    assert_eq!(&png_bytes[..8], b"\x89PNG\r\n\x1a\n");

    let rpc_out = work.path("rpc_remap.mp4");
    let applied = server.call_tool(
        11,
        "time_remap_apply",
        json!({
            "source": source_mp4,
            "output": rpc_out,
            "speed": 2.0,
            "interpolation": "motion",
            "refinements": 6,
            "workers": 3,
            "audio_stretch": "phase"
        }),
    );
    assert_eq!(applied["workers"], json!(3));
    assert_eq!(applied["audio_stretch"], json!("phase"));
    assert!(rpc_out.is_file());
    let rpc_bytes = fs::read(&rpc_out).unwrap();
    assert!(find_box(&rpc_bytes, b"moov").is_some());

    // Real --pipeline integration with time_remap step.
    let pipe_out = work.path("pipeline_remap.mp4");
    let pipe_steps = json!([{
        "operation": "time_remap",
        "speed": 2.0,
        "interpolation": "motion",
        "refinements": 6,
        "workers": 2,
        "audio_stretch": "wsola"
    }]);
    let pipe_res = work.run_json(&[
        "--pipeline",
        source_mp4.to_str().unwrap(),
        pipe_out.to_str().unwrap(),
        "archival-master",
        "--steps",
        &pipe_steps.to_string(),
        "--cpu",
    ]);
    assert_eq!(pipe_res["metadata_clean"], json!(true));
    assert!(pipe_out.is_file());
}

// ---------------------------------------------------------------------------
// 2. FAIL-011: interchange_atoms end-to-end (MP4/MOV/XMP/EDL/MXF, CLI, RPC, pipeline)
// ---------------------------------------------------------------------------

#[test]
fn interchange_atoms_e2e_mp4_mov_xmp_edl_mxf_cli_rpc_and_pipeline() {
    let work = WorkDir::new("interchange");
    let source_mp4 = work.build_mp4_with_audio("source.mp4", 3);
    let source_bytes = fs::read(&source_mp4).unwrap();
    let original_mdat = find_box(&source_bytes, b"mdat")
        .expect("source mdat")
        .to_vec();

    // Settings registry exposes interchange defaults.
    let set_lang = work.run_json(&["--settings-set", "interchange.default_language=eng"]);
    assert_eq!(set_lang["value"], json!("eng"));
    let set_preserve = work.run_json(&["--settings-set", "interchange.preserve_on_export=true"]);
    assert_eq!(set_preserve["value"], json!(true));
    let set_xmp = work.run_json(&["--settings-set", "interchange.write_xmp=true"]);
    assert_eq!(set_xmp["value"], json!(true));

    let payload = json!({
        "horizontal": 4,
        "vertical": 3,
        "colour": "bt709",
        "fields": 1,
        "field_detail": 0,
        "crop_width_n": 64,
        "crop_width_d": 1,
        "crop_height_n": 32,
        "crop_height_d": 1,
        "horizontal_offset_n": 0,
        "horizontal_offset_d": 1,
        "vertical_offset_n": 0,
        "vertical_offset_d": 1,
        "timecode": {
            "hours": 1,
            "minutes": 2,
            "seconds": 3,
            "frames": 4,
            "drop_frame": true,
            "rate": "29.97"
        },
        "chapters": [
            {"start_ms": 0, "label": "Opening"},
            {"start_ms": 1000, "label": "Scene One"}
        ],
        "chapter_duration_ms": 5000,
        "track_name": "Feature Master",
        "reel_name": "REEL_007B",
        "language": "spa",
        "markers": [
            {"start_ms": 500, "duration_ms": 250, "name": "Cue A", "note": "Sync mark", "color": "green"},
            {"start_ms": 1200, "duration_ms": 0, "name": "Cue B", "note": "Cut point", "color": "blue"}
        ],
        "write_xmp": true
    });

    // CLI --interchange-write & --interchange-read on MP4.
    let tagged_mp4 = work.path("tagged.mp4");
    let write_mp4 = work.run_json(&[
        "--interchange-write",
        source_mp4.to_str().unwrap(),
        tagged_mp4.to_str().unwrap(),
        &payload.to_string(),
    ]);
    assert_eq!(write_mp4["format"], json!("mp4"));
    assert_eq!(write_mp4["playback_only_clean"], json!(true));

    let tagged_bytes = fs::read(&tagged_mp4).unwrap();
    assert_eq!(
        find_box(&tagged_bytes, b"mdat").unwrap(),
        original_mdat.as_slice(),
        "interchange write must preserve MP4 media sample bytes verbatim"
    );
    disc_library::interchange_atoms::verify_playback_only(&tagged_bytes)
        .expect("playback-only gate passes on written MP4");

    let read_mp4 = work.run_json(&["--interchange-read", tagged_mp4.to_str().unwrap()]);
    assert_eq!(read_mp4["playback_only_clean"], json!(true));
    assert_eq!(read_mp4["horizontal"], json!(4));
    assert_eq!(read_mp4["vertical"], json!(3));
    assert_eq!(read_mp4["atoms"]["timecode"]["hours"], json!(1));
    assert_eq!(read_mp4["atoms"]["timecode"]["minutes"], json!(2));
    assert_eq!(read_mp4["atoms"]["timecode"]["seconds"], json!(3));
    assert_eq!(read_mp4["atoms"]["timecode"]["frames"], json!(4));
    assert_eq!(read_mp4["atoms"]["timecode"]["drop_frame"], json!(true));
    assert_eq!(read_mp4["atoms"]["timecode"]["rate"], json!("29.97"));
    assert_eq!(read_mp4["atoms"]["track_name"], json!("Feature Master"));
    assert_eq!(read_mp4["atoms"]["reel_name"], json!("REEL_007B"));
    assert_eq!(read_mp4["atoms"]["language"], json!("spa"));
    assert_eq!(read_mp4["atoms"]["chapters"].as_array().unwrap().len(), 2);
    assert_eq!(read_mp4["atoms"]["markers"].as_array().unwrap().len(), 2);
    assert_eq!(read_mp4["atoms"]["markers"][0]["name"], json!("Cue A"));

    // CLI --interchange-write & --interchange-read on QuickTime MOV container.
    let tagged_mov = work.path("tagged.mov");
    let write_mov = work.run_json(&[
        "--interchange-write",
        source_mp4.to_str().unwrap(),
        tagged_mov.to_str().unwrap(),
        &payload.to_string(),
    ]);
    assert_eq!(write_mov["format"], json!("mov"));
    let mov_bytes = fs::read(&tagged_mov).unwrap();
    let ftyp = find_box(&mov_bytes, b"ftyp").expect("mov ftyp");
    assert_eq!(&ftyp[..4], b"qt  ", "MOV container carries QuickTime qt brand");
    let read_mov = work.run_json(&["--interchange-read", tagged_mov.to_str().unwrap()]);
    assert_eq!(read_mov["atoms"]["reel_name"], json!("REEL_007B"));
    assert_eq!(read_mov["atoms"]["language"], json!("spa"));
    assert_eq!(read_mov["atoms"]["timecode"]["hours"], json!(1));

    // --serve RPC interchange_write & interchange_read across XMP, EDL, and MXF.
    let server = RpcServer::start(&work);
    for (ext, expected_format) in [("xmp", "xmp"), ("edl", "edl"), ("mxf", "mxf")] {
        let out_file = work.path(&format!("sidecar.{ext}"));
        let mut req = payload.clone();
        req["output"] = json!(out_file);
        let w = server.call_tool(20, "interchange_write", req);
        assert_eq!(w["format"], json!(expected_format));
        let r = server.call_tool(21, "interchange_read", json!({"source": out_file}));
        assert_eq!(r["format"], json!(expected_format));
        assert_eq!(r["atoms"]["reel_name"], json!("REEL_007B"));
        assert_eq!(r["atoms"]["track_name"], json!("Feature Master"));
        assert_eq!(r["atoms"]["language"], json!("spa"));
        assert_eq!(r["atoms"]["timecode"]["hours"], json!(1));
        assert!(!r["atoms"]["markers"].as_array().unwrap().is_empty());
    }

    // Real --pipeline preserves source MP4 interchange atoms into the delivered MP4.
    let delivered = work.path("delivered.mp4");
    let pipe = work.run_json(&[
        "--pipeline",
        tagged_mp4.to_str().unwrap(),
        delivered.to_str().unwrap(),
        "archival-master",
        "--cpu",
    ]);
    assert_eq!(pipe["metadata_clean"], json!(true));
    let preserved = work.run_json(&["--interchange-read", delivered.to_str().unwrap()]);
    assert_eq!(preserved["playback_only_clean"], json!(true));
    assert_eq!(preserved["atoms"]["reel_name"], json!("REEL_007B"));
    assert_eq!(preserved["atoms"]["track_name"], json!("Feature Master"));
    assert_eq!(preserved["atoms"]["language"], json!("spa"));
    assert_eq!(preserved["atoms"]["timecode"]["hours"], json!(1));
    assert_eq!(preserved["atoms"]["markers"].as_array().unwrap().len(), 2);
}

// ---------------------------------------------------------------------------
// 3. FAIL-013: unified dvd_nav end-to-end (real disc + synthetic branching + SPU)
// ---------------------------------------------------------------------------

fn build_synthetic_branching_vts_ifo() -> Vec<u8> {
    const PGCIT_SECTOR: u32 = 2;
    let pgcit_base = PGCIT_SECTOR as usize * 2048;
    let dur_25hz: [u8; 4] = [0x00, 0x00, 0x10, 0x40]; // 10s @ 25 Hz = 250 frames
    let cell = |cond: u8, first: u32, last: u32| -> [u8; 24] {
        let mut e = [0u8; 24];
        e[0] = cond;
        e[4..8].copy_from_slice(&dur_25hz);
        e[8..12].copy_from_slice(&first.to_be_bytes());
        e[20..24].copy_from_slice(&last.to_be_bytes());
        e
    };
    let programs: [u8; 3] = [1, 3, 6];
    let cells = [
        cell(0x00, 100, 149), // 0: normal (ch 1)
        cell(0x20, 150, 199), // 1: seamless branch
        cell(0x50, 200, 249), // 2: angle 1 (ch 2)
        cell(0xD0, 250, 299), // 3: angle 2
        cell(0x80, 300, 349), // 4: seamless branch
        cell(0x00, 350, 399), // 5: normal (ch 3)
    ];
    let pgc_base = pgcit_base + 16;
    let total = (pgc_base + 0xEC + programs.len() + cells.len() * 24).max(3 * 2048);
    let mut img = vec![0u8; total];
    img[..12].copy_from_slice(b"DVDVIDEO-VTS");
    img[0xCC..0xD0].copy_from_slice(&PGCIT_SECTOR.to_be_bytes());
    // 2 subtitle streams: en, fr
    img[0x254..0x256].copy_from_slice(&2u16.to_be_bytes());
    img[0x256 + 2..0x256 + 4].copy_from_slice(b"en");
    img[0x256 + 6 + 2..0x256 + 6 + 4].copy_from_slice(b"fr");
    img[pgcit_base..pgcit_base + 2].copy_from_slice(&1u16.to_be_bytes());
    img[pgcit_base + 8] = 0x81;
    img[pgcit_base + 12..pgcit_base + 16]
        .copy_from_slice(&((pgc_base - pgcit_base) as u32).to_be_bytes());
    img[pgc_base + 2] = programs.len() as u8;
    img[pgc_base + 3] = cells.len() as u8;
    let map_off = 0xECusize;
    img[pgc_base + 0xE6..pgc_base + 0xE8].copy_from_slice(&(map_off as u16).to_be_bytes());
    let cell_off = map_off + programs.len();
    img[pgc_base + 0xE8..pgc_base + 0xEA].copy_from_slice(&(cell_off as u16).to_be_bytes());
    img[pgc_base + map_off..pgc_base + map_off + programs.len()].copy_from_slice(&programs);
    for (i, c) in cells.iter().enumerate() {
        let at = pgc_base + cell_off + i * 24;
        img[at..at + 24].copy_from_slice(c);
    }
    img
}

fn build_highlighted_spu_and_palette() -> (Vec<u8>, Vec<u8>) {
    // 4x2 highlighted subpicture: 2-bit RLE filling top & bottom fields with color 3.
    let mut spu = vec![
        0, 0, // packet size patched below
        0, 4, // control table offset = 4
        0, 0, // delay = 0
        0, 4, // next control offset = self (single sequence)
        0x00, // forced/highlight display
        0x03, 0xE1, 0x42, // colormap: color3=14, color2=1, color1=4, color0=2
        0x04, 0xF0, 0x00, // alpha: color3=15 (opaque), others=0
        0x05, 0x00, 0x00, 0x03, 0x00, 0x00, 0x01, // area: x=0..=3 (w=4), y=0..=1 (h=2)
        0x06, 0x00, 28, 0x00, 31, // top field at 28, bottom field at 31
        0xFF, // end control sequence
        0x90, 0x00, 0x30, // top field: fill line with color 3
        0x90, 0x00, 0x30, // bottom field: fill line with color 3
    ];
    let size = spu.len() as u16;
    spu[..2].copy_from_slice(&size.to_be_bytes());

    let mut palette = vec![0u8; 48];
    // Entry 14 = bright white in YCbCr (235, 128, 128).
    palette[14 * 3..14 * 3 + 3].copy_from_slice(&[235, 128, 128]);
    (spu, palette)
}

#[test]
fn dvd_nav_unified_e2e_book_of_life_cli_rpc_angles_branching_and_spu() {
    let work = WorkDir::new("dvdnav");
    let book = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/book_of_life");
    let book_ifo = book.join("VIDEO_TS/VTS_02_0.IFO");
    assert!(book_ifo.is_file(), "real DVD fixture exists");

    // 1. Real disc inspection via CLI `--dvd-nav ROOT`.
    let summary = work.run_json(&["--dvd-nav", book.to_str().unwrap()]);
    let title2 = summary["titles"]
        .as_array()
        .unwrap()
        .iter()
        .find(|t| t["title"] == json!(2))
        .expect("title 2 in book_of_life");
    assert_eq!(title2["angles"], json!(3));
    assert_eq!(title2["angle_blocks"].as_array().unwrap().len(), 6);
    assert_eq!(title2["chapter_map"].as_array().unwrap().len(), 29);
    assert_eq!(title2["subtitle_tracks"], json!(5));
    assert_eq!(title2["has_clut"], json!(true));
    assert_eq!(title2["subtitle_streams"][0]["language"], json!("en"));
    assert_eq!(title2["subtitle_streams"][2]["language"], json!("es"));
    assert_eq!(title2["subtitle_streams"][4]["language"], json!("fr"));

    // 2. Real VTS IFO inspection via CLI `--dvd-nav --ifo FILE`.
    let inspected = work.run_json(&["--dvd-nav", "--ifo", book_ifo.to_str().unwrap()]);
    let pgc0 = &inspected["pgcs"][0];
    assert_eq!(pgc0["cell_count"], json!(70));
    assert_eq!(pgc0["angle_blocks"].as_array().unwrap().len(), 6);
    assert_eq!(pgc0["angles"].as_array().unwrap().len(), 3);
    assert_ne!(pgc0["angles"][0]["cells"], pgc0["angles"][1]["cells"]);
    assert_ne!(pgc0["angles"][1]["cells"], pgc0["angles"][2]["cells"]);
    assert_eq!(pgc0["chapters"].as_array().unwrap().len(), 29);

    // 3. Synthetic seamless-branching + angle-block VTS IFO via CLI & RPC.
    let synth_ifo = work.path("VTS_01_0.IFO");
    fs::write(&synth_ifo, build_synthetic_branching_vts_ifo()).unwrap();
    let synth_cli = work.run_json(&["--dvd-nav", "--ifo", synth_ifo.to_str().unwrap()]);
    assert_eq!(synth_cli["pgcs"][0]["branch_cells"], json!([1, 4]));
    assert_eq!(synth_cli["pgcs"][0]["angle_blocks"][0]["cells"], json!([2, 3]));
    assert_eq!(synth_cli["pgcs"][0]["angles"][0]["cells"], json!([0, 1, 2, 4, 5]));
    assert_eq!(synth_cli["pgcs"][0]["angles"][1]["cells"], json!([0, 1, 3, 4, 5]));
    assert_eq!(synth_cli["pgcs"][0]["chapters"].as_array().unwrap().len(), 3);
    assert_eq!(synth_cli["subtitle_streams"][0]["language"], json!("en"));
    assert_eq!(synth_cli["subtitle_streams"][1]["language"], json!("fr"));

    // 4. SPU highlight/alpha decode via CLI `--dvd-nav --spu` and `--subpicture`.
    let (spu_bytes, pal_bytes) = build_highlighted_spu_and_palette();
    let spu_path = work.path("menu.spu");
    let pal_path = work.path("menu.clut");
    let png_path = work.path("menu_spu.png");
    fs::write(&spu_path, &spu_bytes).unwrap();
    fs::write(&pal_path, &pal_bytes).unwrap();

    let spu_cli = work.run_json(&[
        "--dvd-nav",
        "--spu",
        spu_path.to_str().unwrap(),
        pal_path.to_str().unwrap(),
    ]);
    assert_eq!(spu_cli["count"], json!(1));
    assert_eq!(spu_cli["has_palette"], json!(true));
    let sub0 = &spu_cli["subpictures"][0];
    assert_eq!(sub0["highlighted"], json!(true));
    assert_eq!(sub0["width"], json!(4));
    assert_eq!(sub0["height"], json!(2));
    assert_eq!(sub0["colormap"], json!([2, 4, 1, 14]));
    assert_eq!(sub0["alpha"], json!([0, 0, 0, 15]));
    assert_eq!(sub0["painted_rgba_bytes"], json!(32));
    // 2 transparent (color 1, alpha 0) + 2 opaque (color 3, alpha 15) per row across 2 rows.
    assert_eq!(sub0["opaque_pixels"], json!(4));

    let subpic_out = work
        .cmd()
        .args([
            "--dvd-nav",
            "--subpicture",
            spu_path.to_str().unwrap(),
            pal_path.to_str().unwrap(),
            png_path.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(
        subpic_out.status.success(),
        "--subpicture failed: {}",
        String::from_utf8_lossy(&subpic_out.stderr)
    );
    assert_eq!(&fs::read(&png_path).unwrap()[..8], b"\x89PNG\r\n\x1a\n");

    // 5. Live --serve RPC `dvd_nav`: navigation state + angle selection + ifo_inspect + decode_spu.
    let server = RpcServer::start(&work);
    let nav_rpc = server.call_tool(
        30,
        "dvd_nav",
        json!({
            "source": book,
            "title": 2,
            "chapter": 1,
            "angle": 2,
            "subtitle": 2,
            "action": "next_chapter"
        }),
    );
    assert_eq!(nav_rpc["position"]["title"], json!(2));
    assert_eq!(nav_rpc["position"]["chapter"], json!(2));
    assert_eq!(nav_rpc["position"]["angle"], json!(2));
    assert_eq!(nav_rpc["selected_subtitle"]["language"], json!("es"));
    assert_eq!(nav_rpc["angle_blocks"].as_array().unwrap().len(), 6);
    assert_eq!(nav_rpc["chapter_map"].as_array().unwrap().len(), 29);
    assert_eq!(nav_rpc["has_clut"], json!(true));

    let rpc_ifo = server.call_tool(
        31,
        "dvd_nav",
        json!({
            "action": "ifo_inspect",
            "source": synth_ifo,
            "angle": 2
        }),
    );
    assert_eq!(rpc_ifo["pgcs"][0]["selected_angle_cells"], json!([0, 1, 3, 4, 5]));

    let rpc_spu_png = work.path("rpc_spu.png");
    let rpc_spu = server.call_tool(
        32,
        "dvd_nav",
        json!({
            "action": "decode_spu",
            "packet": spu_path,
            "palette": pal_path,
            "output": rpc_spu_png
        }),
    );
    assert_eq!(rpc_spu["subpictures"][0]["highlighted"], json!(true));
    assert_eq!(rpc_spu["subpictures"][0]["opaque_pixels"], json!(4));
    assert_eq!(&fs::read(&rpc_spu_png).unwrap()[..8], b"\x89PNG\r\n\x1a\n");
}
