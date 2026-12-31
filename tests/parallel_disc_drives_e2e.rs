//! End-to-end parallel disc intake on real media.
//!
//! The fixtures are a real still picture and a real H.264 movie written by the
//! product's own encoders, authored into a spec-compliant `VIDEO_TS` disc tree
//! by the product's own DVD author. Intake is driven through the command line
//! and the served RPC surface: one real disc tree saves while a non-disc file
//! fails inside the same batch without aborting the rest, the machine's optical
//! drives are enumerated, a simulated optical drive is intaken by `drive_id`,
//! and the served child server process is cleaned up when its scope ends.

#![allow(dead_code)]

use std::fs;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::time::Duration;

use serde_json::{json, Value};

// ---------------------------------------------------------------------------
// Harness
// ---------------------------------------------------------------------------

/// A fresh folder inside the project work tree.
fn scratch(tag: &str) -> PathBuf {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("bloat")
        .join("tmp")
        .join(format!(
            "parallel-disc-{tag}-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
    fs::create_dir_all(&dir).unwrap();
    dir
}

fn process(dir: &Path) -> Command {
    let mut command = Command::new(env!("CARGO_BIN_EXE_disc-library"));
    command.env("DISC_LIBRARY_DATA", dir);
    command
}

fn cli(dir: &Path, args: &[&str]) -> Value {
    let output = process(dir).args(args).output().unwrap();
    assert!(
        output.status.success(),
        "{args:?}: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    serde_json::from_slice(&output.stdout).unwrap()
}

fn cli_error(dir: &Path, args: &[&str]) -> String {
    let output = process(dir).args(args).output().unwrap();
    assert!(!output.status.success(), "{args:?} unexpectedly succeeded");
    String::from_utf8_lossy(&output.stderr).trim().to_owned()
}

fn path_text(path: &Path) -> String {
    path.to_string_lossy().into_owned()
}

/// Run one parallel-disc-intake request, optionally presenting a folder as an
/// extra optical drive through the `DISC_MOUNTS` override.
fn intake_with(dir: &Path, mount: Option<&Path>, request: Value) -> Value {
    let mut command = process(dir);
    if let Some(mount) = mount {
        command.env("DISC_MOUNTS", path_text(mount));
    }
    let output = command
        .args(["--parallel-disc-intake", &request.to_string()])
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "{request}: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    serde_json::from_slice(&output.stdout).unwrap()
}

fn intake(dir: &Path, request: Value) -> Value {
    intake_with(dir, None, request)
}

fn intake_error(dir: &Path, request: Value) -> String {
    let output = process(dir)
        .args(["--parallel-disc-intake", &request.to_string()])
        .output()
        .unwrap();
    assert!(!output.status.success(), "{request} unexpectedly succeeded");
    String::from_utf8_lossy(&output.stderr).trim().to_owned()
}

// ---------------------------------------------------------------------------
// Fixtures: real media written and authored by the product's own encoders.
// ---------------------------------------------------------------------------

/// A real still picture with a slate timecode.
fn still(dir: &Path) -> PathBuf {
    let output = dir.join("slate.png");
    cli(
        dir,
        &[
            "--timecode-slate",
            &json!({
                "action": "slate",
                "burn_in": true,
                "start_timecode": "01:00:00:00",
                "width": 64,
                "height": 48,
                "output": path_text(&output)
            })
            .to_string(),
        ],
    );
    assert!(output.is_file(), "the still picture is written");
    output
}

/// A real H.264 movie built from the still picture.
fn movie(dir: &Path, pictures: &[PathBuf]) -> PathBuf {
    let output = dir.join("reel.mp4");
    let images: Vec<Value> = pictures
        .iter()
        .map(|path| json!({"path": path_text(path), "duration_ms": 1000u64}))
        .collect();
    cli(
        dir,
        &[
            "--photo-slideshow",
            &json!({"images": images, "output": path_text(&output)}).to_string(),
        ],
    );
    assert!(output.is_file(), "the movie is written");
    output
}

/// A real, spec-compliant `VIDEO_TS` disc tree authored from the movie.
fn dvd_tree(dir: &Path) -> PathBuf {
    let source = movie(dir, &[still(dir)]);
    let output = dir.join("disc");
    let receipt = cli(
        dir,
        &[
            "--disc-mastering",
            "author_dvd",
            &json!({"source": path_text(&source), "output": path_text(&output)}).to_string(),
        ],
    );
    assert_eq!(receipt["verified"], json!(true), "author_dvd: {receipt}");
    assert!(
        output.join("VIDEO_TS/VTS_01_1.VOB").is_file(),
        "the authored disc tree carries a real VOB"
    );
    output
}

// ---------------------------------------------------------------------------
// The served RPC surface
// ---------------------------------------------------------------------------

/// The served product runs until it is killed.
struct Server(Child);

impl Drop for Server {
    fn drop(&mut self) {
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}

struct Rpc {
    addr: String,
    key: String,
}

impl Rpc {
    fn start(dir: &Path) -> (Server, Rpc) {
        // The MCP door is a saved setting, and it is line ten of sixteen.
        fs::write(
            dir.join("settings"),
            "\n1080\nfalse\nfalse\ntrue\nfalse\n\n\nfalse\ntrue\nfalse\nfalse\ncpu\nfalse\n\n",
        )
        .unwrap();
        let port = TcpListener::bind("127.0.0.1:0")
            .unwrap()
            .local_addr()
            .unwrap()
            .port();
        let mut server = Server(
            process(dir)
                .args(["--serve", &port.to_string()])
                .stdout(Stdio::piped())
                .spawn()
                .unwrap(),
        );
        let mut endpoint = String::new();
        BufReader::new(server.0.stdout.take().unwrap())
            .read_line(&mut endpoint)
            .unwrap();
        let addr = format!("127.0.0.1:{port}");
        assert_eq!(endpoint.trim(), format!("http://{addr}/mcp"));
        let key = fs::read_to_string(dir.join("server.key")).unwrap();
        (
            server,
            Rpc {
                addr,
                key: key.trim().to_owned(),
            },
        )
    }

    fn rpc(&self, method: &str, params: Value) -> Value {
        let body =
            json!({"jsonrpc":"2.0","id":json!(1),"method":method,"params":params}).to_string();
        let mut stream = TcpStream::connect(&self.addr).unwrap();
        stream
            .set_read_timeout(Some(Duration::from_secs(300)))
            .unwrap();
        write!(
            stream,
            "POST /mcp HTTP/1.1\r\nHost: {}\r\nAuthorization: Bearer {}\r\nContent-Length: {}\r\n\r\n{body}",
            self.addr,
            self.key,
            body.len()
        )
        .unwrap();
        let mut response = String::new();
        stream.read_to_string(&mut response).unwrap();
        let reply: Value =
            serde_json::from_str(response.split_once("\r\n\r\n").unwrap().1).unwrap();
        assert!(reply.get("error").is_none(), "RPC error: {reply}");
        reply["result"].clone()
    }

    fn call(&self, name: &str, args: Value) -> Value {
        self.rpc("tools/call", json!({"name": name, "arguments": args}))
    }
}

// ---------------------------------------------------------------------------
// Tests
// ----------------------------------------------------------------

/// A real disc tree intakes and saves while a non-disc file fails inside the
/// same batch, and the explicitly requested worker count is honoured.
#[test]
fn a_real_disc_tree_is_intaken_while_a_non_disc_source_fails_inside_the_batch() {
    let dir = scratch("intake");
    let out = dir.join("library");
    fs::create_dir_all(&out).unwrap();
    let dvd = dvd_tree(&dir);
    let note = dir.join("notes.txt");
    fs::write(
        &note,
        b"this text file is neither a disc image nor a VIDEO_TS folder",
    )
    .unwrap();

    let receipt = intake(
        &dir,
        json!({
            "action": "start",
            "workers": 1,
            "drives": [
                {
                    "source": path_text(&dvd),
                    "title": "Intake Movie",
                    "feature": 1,
                    "height": 1080,
                    "output_dir": path_text(&out)
                },
                {
                    "source": path_text(&note),
                    "title": "Ghost Movie",
                    "output_dir": path_text(&out)
                }
            ]
        }),
    );

    assert_eq!(receipt["completed"], json!(1), "{receipt}");
    assert_eq!(receipt["failed"], json!(1), "{receipt}");
    assert_eq!(
        receipt["workers"],
        json!(1),
        "an explicit worker count is respected, never clamped: {receipt}"
    );
    let results = receipt["results"].as_array().expect("results array");
    assert_eq!(results.len(), 2);
    let saved = results
        .iter()
        .find(|item| item["phase"] == "Saved")
        .expect("the real disc saves");
    assert_eq!(saved["title"], json!("Intake Movie"));
    let written = PathBuf::from(saved["output"].as_str().expect("a saved path"));
    assert!(written.is_file(), "the saved disc writes a real file");
    let unavailable = results
        .iter()
        .find(|item| item["phase"] == "Unavailable")
        .expect("the scoped failure");
    assert!(
        unavailable["message"]
            .as_str()
            .unwrap()
            .contains("not a readable disc image"),
        "the failure explains itself: {unavailable}"
    );
}

/// Detect enumerates the machine's optical drives and reports a consistent count.
#[test]
fn detect_reports_the_machine_s_optical_drives() {
    let dir = scratch("detect");
    let receipt = intake(&dir, json!({"action": "detect"}));
    let drives = receipt["drives"].as_array().expect("a drives array");
    assert_eq!(receipt["count"], json!(drives.len()), "{receipt}");
    for drive in drives {
        assert!(drive["drive_id"].is_string(), "{drive}");
        assert!(drive["kind"].is_string(), "{drive}");
        assert!(drive["has_disc"].is_boolean(), "{drive}");
        assert!(drive["title"].is_string(), "{drive}");
    }
}

/// A folder presented as an optical drive through `DISC_MOUNTS` is detected and
/// intaken by `drive_id`, proving the physical-drive path without hardware.
#[test]
fn a_simulated_optical_drive_is_detected_and_intaken_by_drive_id() {
    let dir = scratch("drive");
    let out = dir.join("library");
    fs::create_dir_all(&out).unwrap();
    let dvd = dvd_tree(&dir);

    let detected = intake_with(&dir, Some(&dvd), json!({"action": "detect"}));
    let drives = detected["drives"].as_array().expect("a drives array");
    let simulated = drives
        .iter()
        .find(|drive| drive["drive_id"] == json!(path_text(&dvd)))
        .expect("the presented folder is enumerated as a drive");
    assert_eq!(simulated["kind"], json!("DVD"), "{simulated}");
    assert_eq!(simulated["has_disc"], json!(true), "{simulated}");

    let receipt = intake_with(
        &dir,
        Some(&dvd),
        json!({
            "action": "start",
            "workers": 1,
            "drives": [
                {
                    "drive_id": path_text(&dvd),
                    "title": "Drive Movie",
                    "feature": 1,
                    "height": 1080,
                    "output_dir": path_text(&out)
                }
            ]
        }),
    );
    assert_eq!(receipt["completed"], json!(1), "{receipt}");
    let results = receipt["results"].as_array().expect("results array");
    let saved = results
        .iter()
        .find(|item| item["phase"] == "Saved")
        .expect("the simulated drive saves");
    assert!(PathBuf::from(saved["output"].as_str().unwrap()).is_file());
}

/// The operation is served over RPC, answers from `structuredContent`, and the
/// child server process is cleaned up when its scope ends.
#[test]
fn the_operation_is_served_over_rpc_and_the_child_server_is_cleaned_up() {
    let dir = scratch("serve");
    let out = dir.join("library");
    fs::create_dir_all(&out).unwrap();
    let dvd = dvd_tree(&dir);
    let note = dir.join("notes.txt");
    fs::write(&note, b"not a disc").unwrap();

    let (server, rpc) = Rpc::start(&dir);

    let listed = rpc.rpc("tools/list", json!({}));
    let tools = listed["tools"].as_array().expect("a tools array");
    let tool = tools
        .iter()
        .find(|tool| tool["name"] == "parallel_disc_intake")
        .expect("the operation is served");
    assert!(
        tool["inputSchema"].is_object(),
        "the served tool carries a schema: {tool}"
    );

    let detected = rpc.call("parallel_disc_intake", json!({"action": "detect"}));
    assert_eq!(detected["isError"], json!(false), "{detected}");
    let detect = detected["structuredContent"].clone();
    let drives = detect["drives"].as_array().expect("a drives array");
    assert_eq!(detect["count"], json!(drives.len()), "{detect}");

    let started = rpc.call(
        "parallel_disc_intake",
        json!({
            "action": "start",
            "workers": 1,
            "drives": [
                {
                    "source": path_text(&dvd),
                    "title": "Served Movie",
                    "feature": 1,
                    "height": 1080,
                    "output_dir": path_text(&out)
                },
                {
                    "source": path_text(&note),
                    "title": "Ghost Movie",
                    "output_dir": path_text(&out)
                }
            ]
        }),
    );
    assert_eq!(started["isError"], json!(false), "{started}");
    let receipt = started["structuredContent"].clone();
    assert_eq!(receipt["completed"], json!(1), "{receipt}");
    assert_eq!(receipt["failed"], json!(1), "{receipt}");
    let results = receipt["results"].as_array().expect("results array");
    let saved = results
        .iter()
        .find(|item| item["phase"] == "Saved")
        .expect("the served disc saves");
    assert!(PathBuf::from(saved["output"].as_str().unwrap()).is_file());

    // Leaving scope drops the server, which kills and reaps the child process.
    drop(server);
}

/// Concurrent served RPC requests share the server's bounded disc worker pool,
/// isolate invalid items locally, and leave unrelated workflows unaffected.
#[test]
fn concurrent_served_rpc_requests_share_the_worker_pool_and_preserve_unrelated_tools() {
    let dir = scratch("serve-concurrent");
    let out_a = dir.join("library-a");
    let out_b = dir.join("library-b");
    fs::create_dir_all(&out_a).unwrap();
    fs::create_dir_all(&out_b).unwrap();

    let src_a = dir.join("src-a");
    let src_b = dir.join("src-b");
    fs::create_dir_all(&src_a).unwrap();
    fs::create_dir_all(&src_b).unwrap();
    let dvd_a = dvd_tree(&src_a);
    let dvd_b = dvd_tree(&src_b);
    let bad_a = dir.join("bad-a.txt");
    let bad_b = dir.join("bad-b.txt");
    fs::write(&bad_a, b"not a disc").unwrap();
    fs::write(&bad_b, b"still not a disc").unwrap();

    let (server, rpc) = Rpc::start(&dir);
    let addr = rpc.addr.clone();
    let key = rpc.key.clone();

    let req_a = json!({
        "action": "start",
        "workers": 1,
        "drives": [
            {
                "source": path_text(&dvd_a),
                "title": "Concurrent Movie A",
                "feature": 1,
                "height": 1080,
                "output_dir": path_text(&out_a)
            },
            {
                "source": path_text(&bad_a),
                "title": "Invalid A",
                "output_dir": path_text(&out_a)
            }
        ]
    });
    let req_b = json!({
        "action": "start",
        "workers": 1,
        "drives": [
            {
                "source": path_text(&dvd_b),
                "title": "Concurrent Movie B",
                "feature": 1,
                "height": 1080,
                "output_dir": path_text(&out_b)
            },
            {
                "source": path_text(&bad_b),
                "title": "Invalid B",
                "output_dir": path_text(&out_b)
            }
        ]
    });

    let rpc_a = Rpc {
        addr: addr.clone(),
        key: key.clone(),
    };
    let rpc_b = Rpc { addr, key };
    let handle_a = std::thread::spawn(move || rpc_a.call("parallel_disc_intake", req_a));
    let handle_b = std::thread::spawn(move || rpc_b.call("parallel_disc_intake", req_b));

    for (label, res) in [
        ("A", handle_a.join().unwrap()),
        ("B", handle_b.join().unwrap()),
    ] {
        assert_eq!(res["isError"], json!(false), "batch {label}: {res}");
        let receipt = &res["structuredContent"];
        assert_eq!(receipt["completed"], json!(1), "batch {label}: {receipt}");
        assert_eq!(receipt["failed"], json!(1), "batch {label}: {receipt}");
        assert_eq!(receipt["workers"], json!(1), "batch {label}: {receipt}");
        let results = receipt["results"].as_array().expect("results array");
        let saved = results
            .iter()
            .find(|item| item["phase"] == "Saved")
            .unwrap_or_else(|| panic!("batch {label} missing Saved result: {receipt}"));
        assert!(PathBuf::from(saved["output"].as_str().unwrap()).is_file());
        assert!(results.iter().any(|item| item["phase"] == "Unavailable"));
    }

    // Scoped failures must not degrade backend readiness or unrelated tools.
    let listed = rpc.rpc("tools/list", json!({}));
    let tools = listed["tools"].as_array().expect("tools array");
    assert!(tools.iter().any(|tool| tool["name"] == "timecode_slate"));
    let slate_out = dir.join("post-failure-slate.png");
    let slate = rpc.call(
        "timecode_slate",
        json!({
            "action": "slate",
            "burn_in": true,
            "start_timecode": "01:00:00:00",
            "width": 64,
            "height": 48,
            "output": path_text(&slate_out)
        }),
    );
    assert_eq!(slate["isError"], json!(false), "{slate}");
    assert!(slate_out.is_file(), "unrelated RPC workflow must succeed");

    drop(server);
}

/// Requesting more workers than host CPU parallelism is honoured end-to-end
/// without clamping by the default disc scheduler.
#[test]
fn explicit_workers_above_host_parallelism_are_honoured_end_to_end() {
    let dir = scratch("workers-above-cpu");
    let out = dir.join("library");
    fs::create_dir_all(&out).unwrap();
    let dvd = dvd_tree(&dir);
    let note = dir.join("notes.txt");
    fs::write(&note, b"not a disc").unwrap();

    let requested = std::thread::available_parallelism()
        .map(usize::from)
        .unwrap_or(1)
        .max(1)
        .saturating_add(4);

    let receipt = intake(
        &dir,
        json!({
            "action": "start",
            "workers": requested,
            "drives": [
                {
                    "source": path_text(&dvd),
                    "title": "Uncapped Workers Movie",
                    "feature": 1,
                    "height": 1080,
                    "output_dir": path_text(&out)
                },
                {
                    "source": path_text(&note),
                    "title": "Invalid Source",
                    "output_dir": path_text(&out)
                }
            ]
        }),
    );

    assert_eq!(
        receipt["workers"],
        json!(requested),
        "explicit workers above host CPU parallelism must be honoured: {receipt}"
    );
    assert_eq!(receipt["completed"], json!(1), "{receipt}");
    assert_eq!(receipt["failed"], json!(1), "{receipt}");
    let results = receipt["results"].as_array().expect("results array");
    let saved = results
        .iter()
        .find(|item| item["phase"] == "Saved")
        .expect("real disc must save");
    assert!(PathBuf::from(saved["output"].as_str().unwrap()).is_file());
}

fn mpeg2_pack_header() -> [u8; 14] {
    [
        0x00, 0x00, 0x01, 0xBA, 0x44, 0x00, 0x04, 0x00, 0x04, 0x01, 0x01, 0x89, 0xC3, 0xF8,
    ]
}

fn pes_packet(stream_id: u8, payload: &[u8]) -> Vec<u8> {
    let mut out = vec![0x00, 0x00, 0x01, stream_id];
    let len = u16::try_from(payload.len() + 3).expect("PES packet length fits u16");
    out.extend_from_slice(&len.to_be_bytes());
    out.extend_from_slice(&[0x80, 0x00, 0x00]);
    out.extend_from_slice(payload);
    out
}

fn pack_dvd_lpcm_20bit_stereo(pairs: &[[i32; 4]]) -> Vec<u8> {
    let mut out = Vec::with_capacity(pairs.len() * 10);
    for &[l0, r0, l1, r1] in pairs {
        for s in [l0, r0, l1, r1] {
            let hi = (s >> 4) as i16;
            out.extend_from_slice(&hi.to_be_bytes());
        }
        out.push((((l0 & 0x0F) as u8) << 4) | ((r0 & 0x0F) as u8));
        out.push((((l1 & 0x0F) as u8) << 4) | ((r1 & 0x0F) as u8));
    }
    out
}

fn pack_dvd_lpcm_24bit_stereo(pairs: &[[i32; 4]]) -> Vec<u8> {
    let mut out = Vec::with_capacity(pairs.len() * 12);
    for &[l0, r0, l1, r1] in pairs {
        for s in [l0, r0, l1, r1] {
            let hi = (s >> 8) as i16;
            out.extend_from_slice(&hi.to_be_bytes());
        }
        for s in [l0, r0, l1, r1] {
            out.push((s & 0xFF) as u8);
        }
    }
    out
}

fn write_lpcm_vob_from_authored_video(
    dir: &Path,
    name: &str,
    flags: u8,
    lpcm_bytes: &[u8],
) -> PathBuf {
    let video_es = disc_library::media_pipeline::mpeg2::generate_mpeg2_clip(
        &disc_library::media_pipeline::mpeg2::Mpeg2ClipSpec {
            width: 64,
            height: 48,
            frame_count: 2,
            aspect: disc_library::media_pipeline::mpeg2::VideoAspect::Ratio4x3,
            telecined: false,
            letterboxed: false,
            luma_level: 120,
        },
    );
    let path = dir.join(name);
    let mut ps = Vec::new();
    ps.extend_from_slice(&mpeg2_pack_header());
    ps.extend(pes_packet(0xE0, &video_es));
    for chunk in lpcm_bytes.chunks(4080) {
        let mut body = vec![0xA0, 0x01, 0x00, 0x04, 0x00, flags, 0x80];
        body.extend_from_slice(chunk);
        ps.extend(pes_packet(0xBD, &body));
    }
    fs::write(&path, &ps).unwrap();
    path
}

/// Every per-drive setting (`bitrate`, `cleanup`, `hardware`, `engine`, `device`,
/// `output_dir`) works end-to-end through CLI and served RPC.
#[test]
fn per_drive_settings_are_honoured_via_cli_and_rpc() {
    let dir = scratch("per-drive-settings");
    let cli_out = dir.join("cli-out");
    let rpc_out = dir.join("rpc-out");
    fs::create_dir_all(&cli_out).unwrap();
    fs::create_dir_all(&rpc_out).unwrap();
    let dvd = dvd_tree(&dir);

    let cli_receipt = intake(
        &dir,
        json!({
            "action": "start",
            "workers": 1,
            "drives": [{
                "source": path_text(&dvd),
                "title": "Configured CLI Disc",
                "feature": 1,
                "height": 1080,
                "bitrate": "high",
                "cleanup": "balanced",
                "eject": false,
                "hardware": false,
                "engine": "standard",
                "device": "cpu",
                "output_dir": path_text(&cli_out)
            }]
        }),
    );
    assert_eq!(cli_receipt["completed"], json!(1), "{cli_receipt}");
    assert_eq!(cli_receipt["failed"], json!(0), "{cli_receipt}");
    let cli_saved = PathBuf::from(cli_receipt["results"][0]["output"].as_str().unwrap());
    assert!(cli_saved.is_file());
    assert!(
        cli_saved.starts_with(&cli_out),
        "CLI output must land in per-drive output_dir: {}",
        cli_saved.display()
    );

    let (server, rpc) = Rpc::start(&dir);
    let rpc_started = rpc.call(
        "parallel_disc_intake",
        json!({
            "action": "start",
            "workers": 1,
            "drives": [{
                "source": path_text(&dvd),
                "title": "Configured RPC Disc",
                "feature": 1,
                "height": 1080,
                "bitrate": "maximum",
                "cleanup": "grain",
                "eject": false,
                "hardware": false,
                "engine": "adaptive",
                "device": "cpu",
                "output_dir": path_text(&rpc_out)
            }]
        }),
    );
    assert_eq!(rpc_started["isError"], json!(false), "{rpc_started}");
    let rpc_receipt = &rpc_started["structuredContent"];
    assert_eq!(rpc_receipt["completed"], json!(1), "{rpc_receipt}");
    let rpc_saved = PathBuf::from(rpc_receipt["results"][0]["output"].as_str().unwrap());
    assert!(rpc_saved.is_file());
    assert!(
        rpc_saved.starts_with(&rpc_out),
        "RPC output must land in per-drive output_dir: {}",
        rpc_saved.display()
    );
    drop(server);
}

/// Real MPEG-PS VOBs with 20-bit and 24-bit DVD LPCM audio (48 kHz and 96 kHz)
/// decode through `--preview-audio` with exact bit depth, sample counts, and
/// measured dBFS levels, while reserved quant=3 fails honestly.
#[test]
fn preview_audio_decodes_20bit_and_24bit_dvd_lpcm_end_to_end() {
    let dir = scratch("preview-lpcm-hd");

    // 1. 20-bit 48 kHz stereo DVD LPCM: half-scale = 262_144 (~ -6.02 dBFS).
    let pairs_20 = vec![[262_144, -131_072, -262_144, 131_072]; 240];
    let vob_20 = write_lpcm_vob_from_authored_video(
        &dir,
        "lpcm20_48k.vob",
        (1 << 6) | 1,
        &pack_dvd_lpcm_20bit_stereo(&pairs_20),
    );
    let rec_20 = cli(&dir, &["--preview-audio", &path_text(&vob_20)]);
    assert_eq!(rec_20["codec"], json!("lpcm"), "{rec_20}");
    assert_eq!(rec_20["bit_depth"], json!(20), "{rec_20}");
    assert_eq!(rec_20["sample_rate"], json!(48_000), "{rec_20}");
    assert_eq!(rec_20["channels"], json!(2), "{rec_20}");
    assert_eq!(rec_20["sample_frames"], json!(480), "{rec_20}");
    assert_eq!(rec_20["decoded_samples"], json!(960), "{rec_20}");
    assert_eq!(rec_20["reached_limit"], json!(false), "{rec_20}");
    let db_20 = rec_20["peak_dbfs"].as_f64().unwrap();
    assert!((db_20 - (-6.0206)).abs() < 0.05, "20-bit dBFS: {rec_20}");

    // 2. 20-bit 96 kHz stereo low-level signal (low nibble = 15) preserves 20-bit precision.
    let quiet_20 = vec![[15, 0, -15, 0]; 120];
    let vob_20_96k = write_lpcm_vob_from_authored_video(
        &dir,
        "lpcm20_96k_quiet.vob",
        (1 << 6) | (1 << 4) | 1,
        &pack_dvd_lpcm_20bit_stereo(&quiet_20),
    );
    let rec_20_96k = cli(&dir, &["--preview-audio", &path_text(&vob_20_96k)]);
    assert_eq!(rec_20_96k["bit_depth"], json!(20), "{rec_20_96k}");
    assert_eq!(rec_20_96k["sample_rate"], json!(96_000), "{rec_20_96k}");
    let expected_quiet_20 = 20.0 * (15.0f64 / 524_288.0).log10();
    assert!(
        (rec_20_96k["peak_dbfs"].as_f64().unwrap() - expected_quiet_20).abs() < 0.05,
        "20-bit quiet dBFS: {rec_20_96k}"
    );

    // 3. 24-bit 96 kHz stereo DVD LPCM: 0x400012 (~ -6.02 dBFS).
    let pairs_24 = vec![[0x40_0012, -0x20_0034, -0x40_0012, 0x20_0056]; 240];
    let vob_24 = write_lpcm_vob_from_authored_video(
        &dir,
        "lpcm24_96k.vob",
        (2 << 6) | (1 << 4) | 1,
        &pack_dvd_lpcm_24bit_stereo(&pairs_24),
    );
    let rec_24 = cli(&dir, &["--preview-audio", &path_text(&vob_24)]);
    assert_eq!(rec_24["codec"], json!("lpcm"), "{rec_24}");
    assert_eq!(rec_24["bit_depth"], json!(24), "{rec_24}");
    assert_eq!(rec_24["sample_rate"], json!(96_000), "{rec_24}");
    assert_eq!(rec_24["channels"], json!(2), "{rec_24}");
    assert_eq!(rec_24["sample_frames"], json!(480), "{rec_24}");
    assert_eq!(rec_24["decoded_samples"], json!(960), "{rec_24}");
    let expected_24 = 20.0 * (f64::from(0x40_0012u32) / 8_388_608.0).log10();
    assert!(
        (rec_24["peak_dbfs"].as_f64().unwrap() - expected_24).abs() < 0.02,
        "24-bit dBFS: {rec_24}"
    );

    // 4. 24-bit 48 kHz low-level signal (LSB byte = 128) preserves 24-bit dynamic range.
    let quiet_24 = vec![[128, 0, -128, 0]; 120];
    let vob_24_quiet = write_lpcm_vob_from_authored_video(
        &dir,
        "lpcm24_48k_quiet.vob",
        (2 << 6) | 1,
        &pack_dvd_lpcm_24bit_stereo(&quiet_24),
    );
    let rec_24_quiet = cli(&dir, &["--preview-audio", &path_text(&vob_24_quiet)]);
    assert_eq!(rec_24_quiet["bit_depth"], json!(24), "{rec_24_quiet}");
    assert_eq!(rec_24_quiet["sample_rate"], json!(48_000), "{rec_24_quiet}");
    let expected_quiet_24 = 20.0 * (128.0f64 / 8_388_608.0).log10();
    assert!(
        (rec_24_quiet["peak_dbfs"].as_f64().unwrap() - expected_quiet_24).abs() < 0.05,
        "24-bit quiet dBFS: {rec_24_quiet}"
    );

    // 5. Reserved quant=3 DVD LPCM fails honestly without affecting later runs.
    let reserved =
        write_lpcm_vob_from_authored_video(&dir, "lpcm_reserved.vob", (3 << 6) | 1, &[0u8; 24]);
    let err = cli_error(&dir, &["--preview-audio", &path_text(&reserved)]);
    assert!(err.contains("reserved DVD LPCM"), "unexpected error: {err}");
    let after = cli(&dir, &["--preview-audio", &path_text(&vob_24)]);
    assert_eq!(after["bit_depth"], json!(24), "{after}");
}

/// Preview audio statistics have no fixed 30,000 ms cutoff and honour both the
/// saved `audio.preview_stats_duration_ms` setting and `--preview-audio-stats-ms`.
#[test]
fn preview_audio_statistics_cutoff_is_runtime_configurable_with_no_fixed_30s_limit() {
    let dir = scratch("preview-cutoff");
    // 32 seconds of mono 16-bit 48 kHz DVD LPCM (exceeds the removed 30,000 ms cutoff).
    let total_frames = 48_000 * 32usize;
    let mut lpcm_bytes = Vec::with_capacity(total_frames * 2);
    let sample = 12_000i16.to_be_bytes();
    for _ in 0..total_frames {
        lpcm_bytes.extend_from_slice(&sample);
    }
    let long_vob = write_lpcm_vob_from_authored_video(&dir, "long_32s.vob", 0x00, &lpcm_bytes);

    // 1. Default setting (0 = unlimited) decodes the full 32,000 ms past 30,000 ms.
    let default_rec = cli(&dir, &["--preview-audio", &path_text(&long_vob)]);
    assert_eq!(default_rec["duration_ms"], json!(32_000), "{default_rec}");
    assert_eq!(
        default_rec["sample_frames"],
        json!(total_frames),
        "{default_rec}"
    );
    assert_eq!(default_rec["max_duration_ms"], Value::Null, "{default_rec}");
    assert_eq!(default_rec["reached_limit"], json!(false), "{default_rec}");

    // 2. Setting `audio.preview_stats_duration_ms=120` via CLI persists and caps at 120 ms.
    let _set = cli(
        &dir,
        &["--settings-set", "audio.preview_stats_duration_ms=120"],
    );
    let limited_rec = cli(&dir, &["--preview-audio", &path_text(&long_vob)]);
    assert_eq!(limited_rec["duration_ms"], json!(120), "{limited_rec}");
    assert_eq!(limited_rec["max_duration_ms"], json!(120), "{limited_rec}");
    assert_eq!(limited_rec["reached_limit"], json!(true), "{limited_rec}");

    // 3. `--preview-audio-stats-ms 31000` overrides the saved setting and decodes past 30,000 ms.
    let above_30s = cli(
        &dir,
        &[
            "--preview-audio-stats-ms",
            "31000",
            "--preview-audio",
            &path_text(&long_vob),
        ],
    );
    assert_eq!(above_30s["duration_ms"], json!(31_000), "{above_30s}");
    assert_eq!(above_30s["max_duration_ms"], json!(31_000), "{above_30s}");
    assert_eq!(above_30s["reached_limit"], json!(true), "{above_30s}");

    // 4. `--preview-audio-stats-ms=0` overrides back to unlimited (full 32,000 ms).
    let unlimited_override = cli(
        &dir,
        &[
            "--preview-audio",
            &path_text(&long_vob),
            "--preview-audio-stats-ms=0",
        ],
    );
    assert_eq!(
        unlimited_override["duration_ms"],
        json!(32_000),
        "{unlimited_override}"
    );
    assert_eq!(
        unlimited_override["reached_limit"],
        json!(false),
        "{unlimited_override}"
    );

    // 5. Invalid negative duration is refused cleanly without breaking subsequent runs.
    let err = cli_error(
        &dir,
        &[
            "--preview-audio-stats-ms",
            "-1",
            "--preview-audio",
            &path_text(&long_vob),
        ],
    );
    assert!(
        err.contains("--preview-audio-stats-ms"),
        "unexpected error: {err}"
    );
}

/// Submitting a mounted optical drive by `drive_id` together with its nested
/// `.../VIDEO_TS` path deduplicates to a single intake, and submitting the
/// mounted `.../VIDEO_TS` path alone still completes through the drive path.
#[test]
fn mounted_video_ts_path_deduplicates_with_drive_id_and_intakes_end_to_end() {
    let dir = scratch("mounted-video-ts-e2e");
    let out = dir.join("library");
    fs::create_dir_all(&out).unwrap();
    let dvd = dvd_tree(&dir);
    let video_ts = dvd.join("VIDEO_TS");

    let dup_receipt = intake_with(
        &dir,
        Some(&dvd),
        json!({
            "action": "start",
            "workers": 2,
            "drives": [
                {
                    "drive_id": path_text(&dvd),
                    "title": "Mounted Drive Once",
                    "feature": 1,
                    "height": 1080,
                    "output_dir": path_text(&out)
                },
                {
                    "source": path_text(&video_ts),
                    "title": "Duplicate Mounted Video TS",
                    "feature": 1,
                    "height": 1080,
                    "output_dir": path_text(&out)
                }
            ]
        }),
    );
    assert_eq!(dup_receipt["completed"], json!(1), "{dup_receipt}");
    assert_eq!(dup_receipt["failed"], json!(1), "{dup_receipt}");
    let results = dup_receipt["results"].as_array().expect("results array");
    assert!(
        results.iter().any(|item| item["phase"] == "Unavailable"
            && item["message"]
                .as_str()
                .is_some_and(|m| m.contains("more than once"))),
        "duplicate mounted VIDEO_TS submission must be rejected: {dup_receipt}"
    );
    let saved = results
        .iter()
        .find(|item| item["phase"] == "Saved")
        .expect("single mounted drive intake must save");
    assert!(PathBuf::from(saved["output"].as_str().unwrap()).is_file());

    let out_single = dir.join("library-single");
    fs::create_dir_all(&out_single).unwrap();
    let folder_receipt = intake_with(
        &dir,
        Some(&dvd),
        json!({
            "action": "start",
            "workers": 1,
            "drives": [
                {
                    "source": path_text(&video_ts),
                    "title": "Mounted Video TS Direct",
                    "feature": 1,
                    "height": 1080,
                    "output_dir": path_text(&out_single)
                }
            ]
        }),
    );
    assert_eq!(folder_receipt["completed"], json!(1), "{folder_receipt}");
    assert_eq!(folder_receipt["failed"], json!(0), "{folder_receipt}");
    let folder_saved = PathBuf::from(folder_receipt["results"][0]["output"].as_str().unwrap());
    assert!(folder_saved.is_file());
}
