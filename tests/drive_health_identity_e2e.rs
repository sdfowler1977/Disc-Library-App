//! End-to-end ownership of drive health, the drive watcher, disc identity
//! and the Dazzle drive widgets through the command and local RPC entrypoints.

#[path = "../src/disc_optical/ifo.rs"]
mod ifo;

use ifo::{AspectRatio, AudioCoding, AudioRole, AudioTrack, CellSpec, PgcSpec, VtsSpec};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::{
    fs,
    io::{BufRead, BufReader, Read, Write},
    net::{TcpListener, TcpStream},
    path::{Path, PathBuf},
    process::{Child, Command, Output, Stdio},
    time::{Duration, SystemTime, UNIX_EPOCH},
};

const SECTOR_BYTES: usize = 2048;

fn workspace(name: &str) -> PathBuf {
    let stamp = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .expect("the clock is after the epoch")
        .as_nanos();
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join(format!("bloat/tmp/drive-health-{name}-{stamp}"));
    fs::create_dir_all(&path).expect("the scratch directory is created");
    path
}

fn binary() -> &'static str {
    env!("CARGO_BIN_EXE_disc-library")
}

fn run_cli(data: &Path, args: &[String]) -> Output {
    Command::new(binary())
        .args(args)
        .env("DISC_LIBRARY_DATA", data)
        .output()
        .expect("the binary runs")
}

fn cli_json(data: &Path, args: &[String]) -> Value {
    let output = run_cli(data, args);
    assert!(
        output.status.success(),
        "command {args:?} failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    serde_json::from_slice(&output.stdout).expect("the answer is JSON")
}

struct Serve {
    child: Child,
    port: u16,
    key: String,
}

impl Serve {
    fn start(data: &Path) -> Self {
        fs::create_dir_all(data).expect("the data directory is created");
        fs::write(
            data.join("settings"),
            "\n1080\nfalse\nfalse\ntrue\nfalse\n\n\nfalse\ntrue\nfalse\nfalse\ncpu\nfalse\n\n",
        )
        .expect("the settings enable MCP");
        let listener = TcpListener::bind("127.0.0.1:0").expect("a free port is bound");
        let port = listener.local_addr().expect("the port is known").port();
        drop(listener);
        let mut child = Command::new(binary())
            .arg("--serve")
            .arg(port.to_string())
            .env("DISC_LIBRARY_DATA", data)
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .expect("the RPC server starts");
        let mut address = String::new();
        BufReader::new(child.stdout.take().expect("the server prints its address"))
            .read_line(&mut address)
            .expect("the address line is read");
        assert!(
            address.starts_with("http://127.0.0.1:"),
            "the server printed {address:?}"
        );
        let key = fs::read_to_string(data.join("harness-v2.key")).expect("the harness key exists");
        Self { child, port, key }
    }

    fn call(&self, name: &str, arguments: Value) -> Value {
        let request = json!({
            "jsonrpc": "2.0",
            "id": 1,
            "method": "tools/call",
            "params": {"name": name, "arguments": arguments},
        })
        .to_string();
        let mut stream = TcpStream::connect(("127.0.0.1", self.port)).expect("the server accepts");
        stream
            .set_read_timeout(Some(Duration::from_secs(120)))
            .expect("the read timeout is set");
        write!(
            stream,
            "POST /mcp HTTP/1.1\r\nHost: 127.0.0.1:{}\r\nAuthorization: Bearer {}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
            self.port,
            self.key.trim(),
            request.len(),
            request
        )
        .expect("the request is written");
        let mut response = Vec::new();
        stream.read_to_end(&mut response).expect("the reply is read");
        let split = response
            .windows(4)
            .position(|window| window == b"\r\n\r\n")
            .expect("the reply has headers");
        let reply: Value = serde_json::from_slice(&response[split + 4..]).expect("JSON-RPC reply");
        assert!(reply.get("error").is_none(), "RPC failed: {reply}");
        reply["result"].clone()
    }

    fn structured(&self, name: &str, arguments: Value) -> Value {
        let result = self.call(name, arguments);
        assert_eq!(result["isError"], false, "RPC operation failed: {result}");
        result["structuredContent"].clone()
    }
}

impl Drop for Serve {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

fn disc_fixture(root: &Path) {
    let video_ts = root.join("VIDEO_TS");
    fs::create_dir_all(&video_ts).expect("VIDEO_TS is created");
    let spec = VtsSpec {
        vts_number: 1,
        aspect: AspectRatio::Ratio16x9,
        angles: 1,
        audio_tracks: vec![AudioTrack {
            index: 0,
            coding: AudioCoding::Ac3,
            channels: 6,
            language: "en".to_string(),
            role: AudioRole::Normal,
        }],
        pgcs: vec![PgcSpec {
            chapters: 3,
            cells: vec![CellSpec {
                vob_id: 1,
                cell_id: 1,
                first_sector: 0,
                last_sector: 100,
                duration_secs: 60,
            }],
            vm_commands: vec![],
        }],
    };
    fs::write(
        video_ts.join("VIDEO_TS.IFO"),
        ifo::build_vmg_ifo(std::slice::from_ref(&spec), &[]),
    )
    .expect("VMG IFO is written");
    fs::write(video_ts.join("VTS_01_0.IFO"), ifo::build_vts_ifo(&spec))
        .expect("VTS IFO is written");
}

fn iso_image(path: &Path, label: &str) {
    let mut image = vec![0u8; 16 * SECTOR_BYTES + SECTOR_BYTES];
    let pvd = &mut image[16 * SECTOR_BYTES..];
    pvd[0] = 1;
    pvd[1..6].copy_from_slice(b"CD001");
    pvd[6] = 1;
    let put = |field: &mut [u8], text: &str| {
        field[..text.len()].copy_from_slice(text.as_bytes());
    };
    put(&mut pvd[40..72], label);
    put(&mut pvd[120..248], "PUBLISHER");
    put(&mut pvd[248..376], "PREPARER");
    put(&mut pvd[376..504], "APPLICATION");
    fs::write(path, image).expect("the image is written");
}

#[test]
fn drive_health_measures_a_read_session_through_command_and_rpc() {
    let root = workspace("health");
    let data = root.join("data");
    fs::create_dir_all(&data).expect("data directory");
    let image = root.join("disc-session.bin");
    let sectors = 1024usize;
    let payload: Vec<u8> = (0..sectors * SECTOR_BYTES)
        .map(|index| ((index * 31 + 7) % 251) as u8)
        .collect();
    fs::write(&image, &payload).expect("the file is written");
    let report = root.join("health-report.txt");

    let document = cli_json(
        &data,
        &[
            "--drive-health".to_string(),
            json!({
                "path": image,
                "attempts": 2,
                "report": report,
            })
            .to_string(),
        ],
    );
    assert_eq!(document["condition"], "sound", "{document}");
    assert_eq!(document["kind"], Value::Null);
    assert_eq!(document["path"], image.display().to_string());
    assert_eq!(document["size"], (sectors * SECTOR_BYTES) as u64);
    assert_eq!(document["sectors"], sectors as u64);
    assert_eq!(document["retries"]["reads"], sectors as u64);
    assert_eq!(document["retries"]["first_pass_reads"], sectors as u64);
    assert_eq!(document["retries"]["failed_reads"], 0);
    assert_eq!(document["retries"]["retried_reads"], 0);
    assert_eq!(document["rate"]["samples"], 2);
    assert_eq!(document["rate"]["total_sectors"], sectors as u64);

    let widget = &document["widget"];
    assert_eq!(widget["id"], "widget.disc-library.drive-health");
    assert_eq!(widget["contract"], "drive.health.measurements");
    assert_eq!(widget["condition"], "sound");
    assert_eq!(widget["reads"], sectors as u64);
    assert_eq!(widget["retries"], 0);
    assert_eq!(widget["status_lines"][0], "Condition: sound.");
    assert_eq!(
        widget["status_lines"][1],
        format!("{sectors} reads measured, 0 retries.")
    );
    let lines = widget["lines"].as_array().expect("the widget carries lines");
    assert!(!lines.is_empty());
    assert_eq!(lines[0], "Condition: sound.");
    let commands = widget["commands"]
        .as_array()
        .expect("the widget carries its declared commands");
    assert!(commands
        .iter()
        .any(|command| command["command"] == "report"));
    assert_eq!(
        widget["geometry"]["row_height_dip"].as_f64().is_some(),
        true,
        "the declaration geometry is reported"
    );

    let report_text = fs::read_to_string(&report).expect("the report is written");
    assert_eq!(report_text, document["report"].as_str().unwrap());
    assert!(
        report_text.to_lowercase().contains("condition: sound"),
        "{report_text}"
    );

    let missing = run_cli(
        &data,
        &[
            "--drive-health".to_string(),
            json!({"path": root.join("not-there.bin")}).to_string(),
        ],
    );
    assert!(!missing.status.success());
    assert!(
        String::from_utf8_lossy(&missing.stderr).contains("not-there.bin"),
        "{}",
        String::from_utf8_lossy(&missing.stderr)
    );

    let server = Serve::start(&data);
    let rpc = server.structured(
        "drive_health",
        json!({"path": image, "attempts": 2}),
    );
    assert_eq!(rpc["condition"], "sound", "{rpc}");
    assert_eq!(rpc["sectors"], sectors as u64);
    assert_eq!(rpc["retries"]["reads"], sectors as u64);
    assert_eq!(rpc["retries"]["first_pass_reads"], sectors as u64);
    assert_eq!(rpc["widget"]["id"], "widget.disc-library.drive-health");
    assert_eq!(rpc["widget"]["contract"], "drive.health.measurements");
    assert_eq!(rpc["widget"]["status_lines"][0], "Condition: sound.");
    assert_eq!(rpc["widget"]["lines"][0], "Condition: sound.");

    let refused = server.call("drive_health", json!({"path": root.join("not-there.bin")}));
    assert_eq!(refused["isError"], true, "{refused}");
}

#[test]
fn disc_identify_reads_mounted_discs_and_iso_images_through_command_and_rpc() {
    let root = workspace("identity");
    let data = root.join("data");
    fs::create_dir_all(&data).expect("data directory");
    let disc = root.join("disc");
    disc_fixture(&disc);
    let image = root.join("disc-image.iso");
    iso_image(&image, "MATRIX_DISC");

    let mounted = cli_json(
        &data,
        &[
            "--disc-identify".to_string(),
            json!({"path": disc, "volume_label": "The.Matrix.1999"}).to_string(),
        ],
    );
    assert_eq!(mounted["kind"], "disc", "{mounted}");
    assert_eq!(mounted["volume_label"], "THE.MATRIX.1999");
    assert!(!mounted["identity"].as_str().unwrap_or_default().is_empty());
    assert_eq!(mounted["titles"].as_array().unwrap().len(), 1);
    assert_eq!(mounted["titles"][0]["chapters"], 3);
    assert_eq!(mounted["title"]["kind"], "movie");
    assert_eq!(mounted["title"]["name"], "The Matrix");
    assert_eq!(mounted["title"]["year"], 1999);
    assert_eq!(mounted["title"]["display"], "The Matrix (1999)");
    assert!(mounted["tags"]
        .as_array()
        .unwrap()
        .iter()
        .any(|tag| tag["key"] == "title" && tag["value"] == "The Matrix"));
    assert_eq!(mounted["chapters"].as_array().unwrap().len(), 3);

    let volume = cli_json(&data, &["--disc-identify".to_string(), image.display().to_string()]);
    assert_eq!(volume["kind"], "image", "{volume}");
    assert_eq!(volume["volume_label"], "MATRIX_DISC");
    assert_eq!(
        volume["provenance"],
        json!(["publisher", "preparer", "application"])
    );
    let expected: String = format!("{:x}", Sha256::digest(&fs::read(&image).unwrap()));
    assert_eq!(volume["fingerprint"], expected);

    let missing = run_cli(
        &data,
        &[
            "--disc-identify".to_string(),
            root.join("missing-disc").display().to_string(),
        ],
    );
    assert!(!missing.status.success());
    assert!(
        String::from_utf8_lossy(&missing.stderr).contains("missing-disc"),
        "{}",
        String::from_utf8_lossy(&missing.stderr)
    );

    let server = Serve::start(&data);
    let rpc_mounted = server.structured(
        "disc_identify",
        json!({"path": disc, "volume_label": "The.Matrix.1999"}),
    );
    assert_eq!(rpc_mounted["identity"], mounted["identity"]);
    assert_eq!(rpc_mounted["title"]["display"], "The Matrix (1999)");
    assert_eq!(rpc_mounted["chapters"], mounted["chapters"]);

    let rpc_volume = server.structured("disc_identify", json!({"path": image}));
    assert_eq!(rpc_volume["volume_label"], "MATRIX_DISC");
    assert_eq!(rpc_volume["fingerprint"], volume["fingerprint"]);
    assert_eq!(rpc_volume["provenance"], volume["provenance"]);

    let refused = server.call("disc_identify", json!({"path": root.join("missing-disc")}));
    assert_eq!(refused["isError"], true, "{refused}");
}

#[test]
fn drive_watch_keeps_its_checkpoint_and_queue_state_across_command_and_rpc() {
    let root = workspace("watch");
    let data = root.join("data");
    fs::create_dir_all(&data).expect("data directory");

    let first = cli_json(
        &data,
        &[
            "--drive-watch".to_string(),
            json!({
                "poll_interval_ms": 500,
                "confirmations": 1,
                "auto_eject": true,
                "paused": true,
            })
            .to_string(),
        ],
    );
    assert_eq!(first["poll_interval_ms"], 500, "{first}");
    assert_eq!(first["confirmations"], 1);
    assert_eq!(first["paused"], true);
    assert_eq!(first["tray_policy"]["auto_eject"], true);
    assert_eq!(first["checkpoint"], data.join("drive-watcher.json").display().to_string());
    assert!(first["drives"].is_array());
    assert!(first["events"].is_array());
    assert!(first["lines"].as_array().is_some_and(|lines| !lines.is_empty()));
    let checkpoint = data.join("drive-watcher.json");
    let saved: Value = serde_json::from_str(&fs::read_to_string(&checkpoint).unwrap()).unwrap();
    assert_eq!(saved["paused"], true);
    assert_eq!(saved["sequence"], first["sequence"]);

    // A fresh command with no queue switch restores the durable paused state.
    let restored = cli_json(&data, &["--drive-watch".to_string(), "{}".to_string()]);
    assert_eq!(restored["paused"], true, "{restored}");
    assert_eq!(restored["poll_interval_ms"], 2000);
    assert_eq!(restored["confirmations"], 2);
    assert_eq!(restored["tray_policy"]["auto_eject"], false);
    assert_eq!(restored["checkpoint"], first["checkpoint"]);

    let server = Serve::start(&data);
    let over_rpc = server.structured(
        "drive_watch",
        json!({"paused": false, "auto_eject": true, "poll_interval_ms": 250}),
    );
    assert_eq!(over_rpc["paused"], false, "{over_rpc}");
    assert_eq!(over_rpc["tray_policy"]["auto_eject"], true);
    assert_eq!(over_rpc["poll_interval_ms"], 250);
    let saved: Value = serde_json::from_str(&fs::read_to_string(&checkpoint).unwrap()).unwrap();
    assert_eq!(saved["paused"], false);

    let refused = server.call("drive_watch", json!({"confirmations": 0}));
    assert_eq!(refused["isError"], true, "{refused}");
}

#[test]
fn verify_delivery_answers_through_the_network_delivery_widget() {
    let root = workspace("delivery");
    let data = root.join("data");
    fs::create_dir_all(&data).expect("data directory");
    let source = root.join("payload.bin");
    let payload: Vec<u8> = (0..65536).map(|index| (index % 251) as u8).collect();
    fs::write(&source, &payload).expect("the source is written");
    let destination = root.join("dest");
    fs::create_dir_all(&destination).expect("the destination is created");

    let receipt = cli_json(
        &data,
        &[
            "--verify-delivery".to_string(),
            source.display().to_string(),
            destination.display().to_string(),
        ],
    );
    assert_eq!(receipt["verified"], true, "{receipt}");
    assert_eq!(receipt["size"], payload.len() as u64);
    assert_eq!(
        receipt["destination"],
        destination.join("payload.bin").display().to_string()
    );
    assert_eq!(
        fs::read(destination.join("payload.bin")).expect("the delivered copy is read"),
        payload
    );

    let widget = &receipt["widget"];
    assert_eq!(widget["id"], "widget.disc-library.network-delivery");
    assert_eq!(widget["contract"], "network.delivery.receipt");
    assert!(!widget["status_lines"].as_array().unwrap().is_empty());
    assert!(!widget["lines"].as_array().unwrap().is_empty());
    assert_eq!(widget["delivery_rows"].as_array().unwrap().len(), 1);
    assert_eq!(widget["delivery_rows"][0]["job"], receipt["job"]);
}
