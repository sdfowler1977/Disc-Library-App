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
        let key = fs::read_to_string(data.join("server.key")).expect("the harness key exists");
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
        stream
            .read_to_end(&mut response)
            .expect("the reply is read");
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

fn iso_image_with_provenance(
    path: &Path,
    label: &str,
    publisher: &str,
    preparer: &str,
    application: &str,
) {
    let mut image = vec![0u8; 16 * SECTOR_BYTES + SECTOR_BYTES];
    let pvd = &mut image[16 * SECTOR_BYTES..];
    pvd[0] = 1;
    pvd[1..6].copy_from_slice(b"CD001");
    pvd[6] = 1;
    // Populate realistic ISO9660 header bytes at 120..190 (volume set size, block size, root dir).
    pvd[120..124].copy_from_slice(&[1, 0, 0, 1]);
    pvd[128..132].copy_from_slice(&[0, 8, 8, 0]);
    pvd[156] = 34;
    let put = |field: &mut [u8], text: &str| {
        field.fill(b' ');
        field[..text.len()].copy_from_slice(text.as_bytes());
    };
    put(&mut pvd[40..72], label);
    put(&mut pvd[318..446], publisher);
    put(&mut pvd[446..574], preparer);
    put(&mut pvd[574..702], application);
    fs::write(path, image).expect("the image is written");
}

fn iso_image(path: &Path, label: &str) {
    iso_image_with_provenance(path, label, "PUBLISHER", "PREPARER", "APPLICATION");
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
    let lines = widget["lines"]
        .as_array()
        .expect("the widget carries lines");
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
    let rpc = server.structured("drive_health", json!({"path": image, "attempts": 2}));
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

    let volume = cli_json(
        &data,
        &["--disc-identify".to_string(), image.display().to_string()],
    );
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
    assert_eq!(
        first["checkpoint"],
        data.join("drive-watcher.json").display().to_string()
    );
    assert!(first["drives"].is_array());
    assert!(first["events"].is_array());
    assert!(first["lines"]
        .as_array()
        .is_some_and(|lines| !lines.is_empty()));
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

#[test]
fn drive_health_refuses_non_optical_empty_unreadable_and_missing_paths_across_cli_and_rpc() {
    let root = workspace("health-faults");
    let data = root.join("data");
    fs::create_dir_all(&data).expect("data directory");

    // 1. Empty 0-byte regular file must never report condition "sound" or exit 0.
    let empty_file = root.join("empty.bin");
    fs::write(&empty_file, []).expect("empty file");
    let empty_report = root.join("empty-report.txt");
    let cli_empty = run_cli(
        &data,
        &[
            "--drive-health".to_string(),
            json!({"path": empty_file, "report": empty_report}).to_string(),
        ],
    );
    assert!(!cli_empty.status.success(), "empty file must exit non-zero");
    let stderr_empty = String::from_utf8_lossy(&cli_empty.stderr);
    assert!(stderr_empty.contains("unavailable"), "{stderr_empty}");
    assert!(!stderr_empty.contains("condition: sound"), "{stderr_empty}");
    let report_text = fs::read_to_string(&empty_report).expect("fault report written");
    assert!(
        report_text.contains("condition: unavailable"),
        "{report_text}"
    );
    assert!(!report_text.contains("condition: sound"), "{report_text}");

    // 2. Non-optical directory must be refused honestly with non-zero exit.
    let plain_dir = root.join("plain-folder");
    fs::create_dir_all(&plain_dir).expect("plain dir");
    let cli_dir = run_cli(
        &data,
        &[
            "--drive-health".to_string(),
            json!({"path": plain_dir}).to_string(),
        ],
    );
    assert!(!cli_dir.status.success(), "directory must exit non-zero");
    let stderr_dir = String::from_utf8_lossy(&cli_dir.stderr);
    assert!(stderr_dir.contains("not an optical drive"), "{stderr_dir}");
    assert!(
        !stderr_dir.contains("\"condition\":\"sound\""),
        "{stderr_dir}"
    );

    // 3. Linux non-optical devices (/dev/null, /dev/nvme0n1, /dev/loop0) and /tmp must be refused.
    #[cfg(target_os = "linux")]
    for dev in ["/tmp", "/", "/dev/null", "/dev/nvme0n1", "/dev/loop0"] {
        if !Path::new(dev).exists() {
            continue;
        }
        let out = run_cli(
            &data,
            &[
                "--drive-health".to_string(),
                json!({"path": dev}).to_string(),
            ],
        );
        assert!(!out.status.success(), "{dev} must exit non-zero");
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(stderr.contains("not an optical drive"), "{dev}: {stderr}");
        assert!(
            out.stdout.is_empty(),
            "{dev} must not emit sound JSON on stdout"
        );
    }

    // 4. Unreadable regular file must fail with non-zero exit.
    #[cfg(unix)]
    let unreadable = {
        use std::os::unix::fs::PermissionsExt;
        let path = root.join("locked.bin");
        fs::write(&path, vec![1u8; SECTOR_BYTES]).expect("locked file");
        fs::set_permissions(&path, fs::Permissions::from_mode(0o000)).expect("chmod 000");
        let out = run_cli(
            &data,
            &[
                "--drive-health".to_string(),
                json!({"path": path}).to_string(),
            ],
        );
        assert!(!out.status.success(), "unreadable file must exit non-zero");
        path
    };

    // 5. Same refusals over --serve RPC must set isError: true and surface the fault.
    let server = Serve::start(&data);
    for bad_path in [
        empty_file.clone(),
        plain_dir.clone(),
        root.join("missing.bin"),
    ] {
        let res = server.call("drive_health", json!({"path": bad_path}));
        assert_eq!(res["isError"], true, "{bad_path:?}: {res}");
        let msg = res["content"][0]["text"].as_str().unwrap_or("");
        assert!(
            !msg.is_empty() && !msg.contains("\"condition\":\"sound\""),
            "{msg}"
        );
    }
    #[cfg(target_os = "linux")]
    for dev in ["/tmp", "/dev/null", "/dev/nvme0n1", "/dev/loop0"] {
        if !Path::new(dev).exists() {
            continue;
        }
        let res = server.call("drive_health", json!({"path": dev}));
        assert_eq!(res["isError"], true, "{dev}: {res}");
        let msg = res["content"][0]["text"].as_str().unwrap_or("");
        assert!(msg.contains("not an optical drive"), "{dev}: {msg}");
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let res = server.call("drive_health", json!({"path": unreadable}));
        assert_eq!(res["isError"], true, "{res}");
        let _ = fs::set_permissions(&unreadable, fs::Permissions::from_mode(0o644));
    }

    // 6. Real non-empty ISO image file succeeds with wide attempt budget (> 255).
    let iso = root.join("readable.iso");
    iso_image(&iso, "READABLE_ISO");
    let ok_cli = cli_json(
        &data,
        &[
            "--drive-health".to_string(),
            json!({"path": iso, "attempts": 300}).to_string(),
        ],
    );
    assert_eq!(ok_cli["condition"], "sound");
    assert!(ok_cli["sectors"].as_u64().unwrap() > 0);
}

#[test]
fn disc_identify_book_of_life_returns_29_feature_chapters_with_timestamps() {
    let root = workspace("book-of-life");
    let data = root.join("data");
    fs::create_dir_all(&data).expect("data directory");
    let fixture = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/book_of_life");
    assert!(fixture.join("VIDEO_TS/VIDEO_TS.IFO").is_file());

    // Direct IFO reader verification as well as CLI and RPC end-to-end.
    let summary = ifo::read_dvd_structure(&fixture).expect("read book_of_life IFO");
    let direct = ifo::read_dvd_feature_chapters(&fixture, &summary, None)
        .expect("feature chapters")
        .expect("has feature");
    assert_eq!(direct.title_number, 2);
    assert_eq!(direct.chapters.len(), 29);

    let cli = cli_json(
        &data,
        &[
            "--disc-identify".to_string(),
            json!({"path": fixture, "volume_label": "BOOK_OF_LIFE"}).to_string(),
        ],
    );
    assert_eq!(cli["kind"], "disc", "{cli}");
    assert_eq!(cli["feature_title"], 2, "{cli}");
    assert!(
        cli["duration_ms"].as_u64().unwrap_or(0) > 5_000_000,
        "{cli}"
    );
    let chapters = cli["chapters"].as_array().expect("chapters array");
    assert_eq!(
        chapters.len(),
        29,
        "book_of_life feature title 2 has 29 chapters"
    );
    assert_eq!(chapters[0]["number"], 1);
    assert_eq!(chapters[0]["label"], "Chapter 01");
    assert_eq!(chapters[0]["start_ms"], 0);
    assert_eq!(chapters[1]["number"], 2);
    assert_eq!(chapters[1]["start_ms"], 180047);
    assert_eq!(chapters[28]["number"], 29);
    assert_eq!(chapters[28]["label"], "Chapter 29");
    assert_eq!(chapters[28]["start_ms"], 5726087);
    let starts: Vec<u64> = chapters
        .iter()
        .map(|c| c["start_ms"].as_u64().expect("real start_ms"))
        .collect();
    assert!(
        starts.windows(2).all(|w| w[0] < w[1]),
        "chapter timestamps must be strictly increasing"
    );

    let server = Serve::start(&data);
    let rpc = server.structured(
        "disc_identify",
        json!({"path": fixture, "volume_label": "BOOK_OF_LIFE"}),
    );
    assert_eq!(rpc["feature_title"], 2);
    assert_eq!(rpc["chapters"], cli["chapters"]);
}

#[test]
fn drive_watch_poll_interval_drives_real_bounded_polling_across_cli_and_rpc() {
    let root = workspace("watch-polling");
    let data = root.join("data");
    fs::create_dir_all(&data).expect("data directory");

    let cli = cli_json(
        &data,
        &[
            "--drive-watch".to_string(),
            json!({"poll_interval_ms": 80, "polls": 3, "confirmations": 2}).to_string(),
        ],
    );
    assert_eq!(cli["polls"], 3, "{cli}");
    assert_eq!(cli["poll_interval_ms"], 80);
    assert_eq!(cli["cancelled"], false);
    assert!(
        cli["elapsed_ms"].as_u64().unwrap_or(0) >= 140,
        "3 polls at 80ms must sleep at least ~160ms, got {}",
        cli["elapsed_ms"]
    );

    // Omitting polls defaults to confirmations (2 polls = 1 real interval sleep).
    let cli_default = cli_json(
        &data,
        &[
            "--drive-watch".to_string(),
            json!({"poll_interval_ms": 75, "confirmations": 2}).to_string(),
        ],
    );
    assert_eq!(cli_default["polls"], 2, "{cli_default}");
    assert!(
        cli_default["elapsed_ms"].as_u64().unwrap_or(0) >= 65,
        "2 polls at 75ms must sleep ~75ms, got {}",
        cli_default["elapsed_ms"]
    );

    let server = Serve::start(&data);
    let rpc = server.structured(
        "drive_watch",
        json!({"poll_interval_ms": 60, "duration_ms": 150}),
    );
    assert!(rpc["polls"].as_u64().unwrap_or(0) >= 2, "{rpc}");
    assert!(rpc["elapsed_ms"].as_u64().unwrap_or(0) >= 120, "{rpc}");
}

#[test]
fn provenance_unknown_fields_settings_validation_and_operations_widget_contract() {
    let root = workspace("item8-item4");
    let data = root.join("data");
    fs::create_dir_all(&data).expect("data directory");

    // 1. Blank ISO9660 provenance fields must report empty provenance array.
    let plain_iso = root.join("plain.iso");
    iso_image_with_provenance(&plain_iso, "PLAIN_ISO", "", "", "");
    let plain = cli_json(
        &data,
        &[
            "--disc-identify".to_string(),
            plain_iso.display().to_string(),
        ],
    );
    assert_eq!(plain["volume_label"], "PLAIN_ISO");
    assert_eq!(plain["provenance"], json!([]), "{plain}");

    let partial_iso = root.join("partial.iso");
    iso_image_with_provenance(&partial_iso, "PARTIAL_ISO", "ACME", "", "WRITER");
    let partial = cli_json(
        &data,
        &[
            "--disc-identify".to_string(),
            partial_iso.display().to_string(),
        ],
    );
    assert_eq!(
        partial["provenance"],
        json!(["publisher", "application"]),
        "{partial}"
    );

    // 2. Unknown request fields must be rejected across CLI and RPC.
    for (flag, payload) in [
        ("--drive-health", json!({"bogus_field": 1})),
        ("--drive-watch", json!({"bogus_field": 1})),
        (
            "--disc-identify",
            json!({"path": plain_iso, "bogus_field": 1}),
        ),
    ] {
        let out = run_cli(&data, &[flag.to_string(), payload.to_string()]);
        assert!(!out.status.success(), "{flag} must reject unknown fields");
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(stderr.contains("unknown field"), "{flag}: {stderr}");
    }

    // 3. --settings-set must validate drive_health, drive_watch, and disc_identify at set time.
    for bad in [
        r#"drive_health={"attempts":"abc"}"#,
        r#"drive_health={"attempts":0}"#,
        r#"drive_health={"bogus":1}"#,
        r#"drive_watch={"poll_interval_ms":0}"#,
        r#"drive_watch={"polls":0}"#,
        r#"drive_watch={"bogus":1}"#,
        r#"disc_identify={"volume_label":123}"#,
        r#"disc_identify={"bogus":1}"#,
    ] {
        let out = run_cli(&data, &["--settings-set".to_string(), bad.to_string()]);
        assert!(
            !out.status.success(),
            "--settings-set {bad} must fail at set time"
        );
    }

    // Valid wide attempts (> 255) persists and reaches runtime.
    let set_ok = cli_json(
        &data,
        &[
            "--settings-set".to_string(),
            r#"drive_health={"attempts":300}"#.to_string(),
        ],
    );
    assert_eq!(set_ok["key"], "drive_health");
    let health_ok = cli_json(
        &data,
        &[
            "--drive-health".to_string(),
            json!({"path": plain_iso}).to_string(),
        ],
    );
    assert_eq!(health_ok["condition"], "sound");

    // Stored unknown field in studio.json must be refused without overwriting studio.json.
    let studio_path = data.join("studio.json");
    let bad_studio = r#"{"overrides":{"drive_health":"{\"unknown_setting\":1}"}}"#;
    fs::write(&studio_path, bad_studio).expect("write studio.json");
    let bad_run = run_cli(
        &data,
        &[
            "--drive-health".to_string(),
            json!({"path": plain_iso}).to_string(),
        ],
    );
    assert!(!bad_run.status.success());
    assert_eq!(fs::read_to_string(&studio_path).unwrap(), bad_studio);
    fs::remove_file(&studio_path).unwrap();

    // 4. Wired disc_mastering control is present in operations.dzv3 and digest self-verifies.
    let ops_path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("design/widgets/widget.disc-library.operations.dzv3");
    let ops: Value = serde_json::from_str(&fs::read_to_string(&ops_path).unwrap()).unwrap();
    assert!(
        ops["controls"].get("disc_mastering").is_some(),
        "wired disc_mastering control must exist in operations.dzv3"
    );
    let declared = ops["content_digest"].as_str().expect("content_digest");
    let mut body = ops.clone();
    body.as_object_mut().unwrap().remove("content_digest");
    let canonical = serde_json::to_string(&body).unwrap();
    let computed = format!("sha256:{:x}", Sha256::digest(canonical.as_bytes()));
    assert_eq!(
        declared, computed,
        "operations.dzv3 content_digest mismatch"
    );

    let dm_cli = run_cli(&data, &["--disc-mastering".to_string(), "{}".to_string()]);
    assert!(!dm_cli.status.success());

    let server = Serve::start(&data);
    let dm_rpc = server.call("disc_mastering", json!({}));
    assert_eq!(dm_rpc["isError"], true, "{dm_rpc}");
    let bad_rpc = server.call("drive_health", json!({"bogus_field": 1}));
    assert_eq!(bad_rpc["isError"], true, "{bad_rpc}");
}
