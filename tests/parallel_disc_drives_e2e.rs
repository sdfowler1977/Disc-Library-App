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

    for (label, res) in [("A", handle_a.join().unwrap()), ("B", handle_b.join().unwrap())] {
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
