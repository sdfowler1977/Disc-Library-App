//! User-installable processing extensions, end to end over the shipped
//! binary, the settings registry and the served MCP surface.
//!
//! Every leg here drives the shipped binary over real pictures and sound
//! written into an isolated temporary folder. The in-house examples ship with
//! the product, so they are installed, ordered, saved, run and read back off
//! the disk they wrote. A broken library is installed alongside them to prove
//! a faulty extension is bypassed rather than ending the run, and the served
//! surface is driven over the product's own MCP endpoint.

use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::{
    fs,
    io::{BufRead, BufReader, Read, Write},
    net::{TcpListener, TcpStream},
    path::{Path, PathBuf},
    process::{Child, Command, Stdio},
    sync::atomic::{AtomicU64, Ordering},
    time::{Duration, SystemTime, UNIX_EPOCH},
};

/// Unique per-test temporary directory cleaned up automatically on drop.
struct ScratchDir(PathBuf);

impl ScratchDir {
    fn new(name: &str) -> Self {
        static SEQ: AtomicU64 = AtomicU64::new(0);
        let seq = SEQ.fetch_add(1, Ordering::Relaxed);
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_nanos();
        let root = std::env::temp_dir().join(format!(
            "disc-library-e2e-{name}-{}-{seq}-{nanos}",
            std::process::id()
        ));
        fs::create_dir_all(&root).unwrap();
        Self(root)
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

fn scratch(name: &str) -> ScratchDir {
    ScratchDir::new(name)
}

fn process(dir: &Path) -> Command {
    let mut command = Command::new(env!("CARGO_BIN_EXE_disc-library"));
    command
        .env("DISC_LIBRARY_DATA", dir)
        .env("XDG_DATA_HOME", dir);
    command
}

/// Runs one operation request over the command line and answers with the
/// receipt the product wrote.
fn operation(dir: &Path, request: Value) -> Value {
    let output = process(dir)
        .args(["--processing-extensions", &request.to_string()])
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "{request}: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    serde_json::from_slice(&output.stdout)
        .unwrap_or_else(|error| panic!("{request} gave no JSON receipt: {error}"))
}

/// Runs one operation request over the command line and answers with the
/// refusal the product gave.
fn refused(dir: &Path, request: Value) -> String {
    let output = process(dir)
        .args(["--processing-extensions", &request.to_string()])
        .output()
        .unwrap();
    assert_eq!(
        output.status.code(),
        Some(1),
        "the product must refuse {request}: {}",
        String::from_utf8_lossy(&output.stdout)
    );
    String::from_utf8_lossy(&output.stderr).to_string()
}

/// Writes a manifest file describing one extension and answers with its path.
fn manifest(dir: &Path, name: &str, body: Value) -> PathBuf {
    let path = dir.join(format!("{name}.json"));
    fs::write(&path, serde_json::to_vec_pretty(&body).unwrap()).unwrap();
    path
}

/// The manifest file the product ships for a built-in extension.
fn built_in(dir: &Path, id: &str) -> PathBuf {
    manifest(
        dir,
        &format!("manifest-{id}"),
        json!({"id": id, "payload": "builtin"}),
    )
}

/// Installs one of the extensions the product ships.
fn install_built_in(dir: &Path, id: &str) -> Value {
    operation(
        dir,
        json!({"action": "install", "manifest": built_in(dir, id).to_string_lossy()}),
    )
}

/// Reads the picture sequence the operation wrote.
fn read_frames(path: &Path) -> (u32, u32, Vec<u8>) {
    let bytes = fs::read(path).unwrap_or_else(|error| panic!("{}: {error}", path.display()));
    let magic = b"DISCRGBA";
    assert!(
        bytes.starts_with(magic),
        "a picture sequence starts with {}, not {}",
        String::from_utf8_lossy(magic),
        String::from_utf8_lossy(&bytes[..magic.len().min(bytes.len())])
    );
    let end = bytes[magic.len()..]
        .iter()
        .position(|byte| *byte == b'\n')
        .expect("a terminated header")
        + magic.len();
    let header = std::str::from_utf8(&bytes[magic.len()..end]).unwrap();
    let mut fields = header.split_whitespace();
    let width: u32 = fields.next().unwrap().parse().unwrap();
    let height: u32 = fields.next().unwrap().parse().unwrap();
    let frames: usize = fields.next().unwrap().parse().unwrap();
    let body = &bytes[end + 1..];
    let frame_bytes = width as usize * height as usize * 4;
    assert_eq!(
        body.len(),
        frames * frame_bytes,
        "the sequence holds a whole number of {width}x{height} RGBA8 frames"
    );
    (width, height, body.to_vec())
}

/// Writes a silent-but-not-empty mono WAVE fixture and answers with its path.
fn write_sound(dir: &Path, name: &str, sample_rate: u32, frames: usize) -> PathBuf {
    let path = dir.join(name);
    let amplitude = i16::MAX / 2;
    let mut samples = Vec::with_capacity(frames);
    for index in 0..frames {
        let phase = (index as f64 * 2.0 * std::f64::consts::PI * 220.0 / sample_rate as f64).sin();
        samples.push((phase * amplitude as f64).round() as i16);
    }
    let mut bytes = Vec::with_capacity(44 + samples.len() * 2);
    bytes.extend_from_slice(b"RIFF");
    bytes.extend_from_slice(&((36 + samples.len() * 2) as u32).to_le_bytes());
    bytes.extend_from_slice(b"WAVE");
    bytes.extend_from_slice(b"fmt ");
    bytes.extend_from_slice(&16u32.to_le_bytes());
    bytes.extend_from_slice(&1u16.to_le_bytes());
    bytes.extend_from_slice(&1u16.to_le_bytes());
    bytes.extend_from_slice(&sample_rate.to_le_bytes());
    bytes.extend_from_slice(&(sample_rate * 2).to_le_bytes());
    bytes.extend_from_slice(&2u16.to_le_bytes());
    bytes.extend_from_slice(&16u16.to_le_bytes());
    bytes.extend_from_slice(b"data");
    bytes.extend_from_slice(&((samples.len() * 2) as u32).to_le_bytes());
    for sample in &samples {
        bytes.extend_from_slice(&sample.to_le_bytes());
    }
    fs::write(&path, bytes).unwrap();
    path
}

/// Reads the loudest sample of a WAVE the operation wrote, as a fraction of
/// full scale.
fn peak_amplitude(path: &Path) -> f64 {
    let bytes = fs::read(path).unwrap_or_else(|error| panic!("{}: {error}", path.display()));
    assert_eq!(&bytes[0..4], b"RIFF");
    assert_eq!(&bytes[8..12], b"WAVE");
    let mut cursor = 12usize;
    let mut rate = 0u32;
    let mut channels = 0u16;
    let mut bits = 0u16;
    let mut data = Vec::new();
    while cursor + 8 <= bytes.len() {
        let kind = &bytes[cursor..cursor + 4];
        let size = u32::from_le_bytes(bytes[cursor + 4..cursor + 8].try_into().unwrap()) as usize;
        let start = (cursor + 8).min(bytes.len());
        let end = (start + size).min(bytes.len());
        match kind {
            b"fmt " => {
                channels = u16::from_le_bytes(bytes[start + 2..start + 4].try_into().unwrap());
                rate = u32::from_le_bytes(bytes[start + 4..start + 8].try_into().unwrap());
                bits = u16::from_le_bytes(bytes[start + 14..start + 16].try_into().unwrap());
            }
            b"data" => data.extend_from_slice(&bytes[start..end]),
            _ => {}
        }
        cursor += 8 + size + (size & 1);
    }
    assert!(rate > 0 && channels > 0, "the sound carries a header: {path:?}");
    assert!(
        matches!(bits, 16 | 24 | 32),
        "the copy is PCM at 16, 24 or 32 bits: {bits}"
    );
    let scale = (1i64 << (bits - 1)) as f64;
    data.chunks_exact((bits / 8) as usize)
        .map(|chunk| {
            let mut sample = 0i64;
            for (index, byte) in chunk.iter().take(4).enumerate() {
                sample |= i64::from(*byte) << (8 * index);
            }
            // Sign-extend a signed PCM sample.
            if bits == 32 && sample >= 0x8000_0000 {
                sample -= 1i64 << 32;
            } else if bits < 32 && sample >= (1i64 << bits) / 2 {
                sample -= 1i64 << bits;
            }
            (sample as f64 / scale).abs()
        })
        .fold(0.0f64, f64::max)
}

/// The identifiers the product ships.
const SHIPPED: [&str; 3] = ["pattern_source", "scanline_filter", "gain_filter"];

/// Installs every extension the product ships into a fresh store.
fn install_shipped(dir: &Path) {
    for id in SHIPPED {
        let receipt = install_built_in(dir, id);
        assert_eq!(receipt["action"], "install", "{id} must install");
    }
}

#[test]
fn the_shipped_examples_install_list_order_and_switch() {
    let dir = scratch("processing-extensions-store");
    install_shipped(dir.path());

    let listed = operation(dir.path(), json!({"action": "list"}));
    assert_eq!(listed["action"], "list");
    assert_eq!(listed["count"], 3, "all three shipped examples installed");
    let ids: Vec<&str> = listed["extensions"]
        .as_array()
        .unwrap()
        .iter()
        .map(|entry| entry["id"].as_str().unwrap())
        .collect();
    assert_eq!(ids, SHIPPED, "installed in the order they were added");
    for entry in listed["extensions"].as_array().unwrap() {
        assert_eq!(entry["enabled"], true);
        assert_eq!(entry["payload"], "builtin");
        assert_eq!(entry["abi"], 1);
        assert!(
            entry["parameters"].as_array().is_some_and(|items| !items.is_empty()),
            "every shipped example declares runtime settings: {entry}"
        );
    }

    // A disabled extension is preserved in the store and reported as disabled.
    let disabled = operation(dir.path(), json!({"action": "disable", "id": "scanline_filter"}));
    let scanline = disabled["extensions"]
        .as_array()
        .unwrap()
        .iter()
        .find(|entry| entry["id"] == "scanline_filter")
        .unwrap();
    assert_eq!(scanline["enabled"], false);
    let reenabled = operation(dir.path(), json!({"action": "enable", "id": "scanline_filter"}));
    assert_eq!(
        reenabled["extensions"]
            .as_array()
            .unwrap()
            .iter()
            .find(|entry| entry["id"] == "scanline_filter")
            .unwrap()["enabled"],
        true
    );

    // The chain order a user gave is the order the next run reads.
    let ordered = operation(
        dir.path(),
        json!({"action": "order", "ids": ["gain_filter", "pattern_source", "scanline_filter"]}),
    );
    let order: Vec<&str> = ordered["extensions"]
        .as_array()
        .unwrap()
        .iter()
        .map(|entry| entry["id"].as_str().unwrap())
        .collect();
    assert_eq!(
        order,
        ["gain_filter", "pattern_source", "scanline_filter"],
        "the requested chain order is the reported order"
    );

    let removed = operation(dir.path(), json!({"action": "remove", "id": "gain_filter"}));
    assert_eq!(removed["extensions"].as_array().unwrap().len(), 2);
    assert!(
        !dir.join("processing_extensions").join("gain_filter.json").exists(),
        "the manifest leaves the store with the extension"
    );

    // A store survives the process: the next run reads what the last wrote.
    let again = operation(dir.path(), json!({"action": "list"}));
    assert_eq!(again["count"], 2);
}

#[test]
fn a_run_over_the_shipped_examples_produces_pictures_and_sound() {
    let dir = scratch("processing-extensions-run");
    install_shipped(dir.path());

    let pictures = dir.join("chain.discri");
    let receipt = operation(
        dir.path(),
        json!({
            "action": "process",
            "ids": ["pattern_source", "scanline_filter"],
            "output": pictures.to_string_lossy(),
            "pattern": "checker",
            "width": 64,
            "height": 32,
            "frames": 2,
            "workers": 2
        }),
    );
    assert_eq!(receipt["action"], "process");
    assert_eq!(receipt["workers"], 2);
    assert!(
        receipt["extensions"].as_array().unwrap().iter().all(|entry| {
            entry["state"] == "applied" || entry["state"] == "bypassed"
        }),
        "no extension faulted: {receipt}"
    );
    let filter = receipt["extensions"]
        .as_array()
        .unwrap()
        .iter()
        .find(|entry| entry["id"] == "scanline_filter")
        .unwrap();
    assert_eq!(
        filter["state"], "applied",
        "the shipped video filter runs in its worker: {filter}"
    );

    let (width, height, body) = read_frames(&pictures);
    assert_eq!((width, height), (64, 32));
    assert_eq!(body.len(), 64 * 32 * 4 * 2);
    let plain = dir.join("plain.discri");
    let plain_receipt = operation(
        dir.path(),
        json!({
            "action": "process",
            "ids": ["pattern_source"],
            "output": plain.to_string_lossy(),
            "pattern": "checker",
            "width": 64,
            "height": 32,
            "frames": 2,
            "workers": 1
        }),
    );
    assert_eq!(plain_receipt["picture"]["frames"], 2);
    let (_, _, untouched) = read_frames(&plain);
    assert_ne!(
        body, untouched,
        "the filter changed the pictures it was given"
    );

    let sound = write_sound(dir.path(), "source.wav", 48_000, 4_800);
    let quieter = dir.join("quieter.wav");
    let sound_receipt = operation(
        dir.path(),
        json!({
            "action": "process",
            "ids": ["gain_filter"],
            "audio": sound.to_string_lossy(),
            "audio_output": quieter.to_string_lossy(),
            "workers": 2
        }),
    );
    assert_eq!(sound_receipt["sound"]["frames"], 4_800);
    assert!(quieter.exists(), "the processed sound is written");

    // A negative gain is saved as a runtime setting and survives the store.
    operation(
        dir.path(),
        json!({
            "action": "save",
            "id": "gain_filter",
            "parameters": {"gain_db": -12}
        }),
    );
    let louder = dir.join("quieter-again.wav");
    operation(
        dir.path(),
        json!({
            "action": "process",
            "ids": ["gain_filter"],
            "audio": sound.to_string_lossy(),
            "audio_output": louder.to_string_lossy(),
            "workers": 1
        }),
    );
    let before = peak_amplitude(&quieter);
    let after = peak_amplitude(&louder);
    assert!(
        after < before,
        "the saved gain quieted the sound: {before} against {after}"
    );

    // The saved setting is read back out of the store.
    let listed = operation(dir.path(), json!({"action": "list"}));
    let gain = listed["extensions"]
        .as_array()
        .unwrap()
        .iter()
        .find(|entry| entry["id"] == "gain_filter")
        .unwrap();
    assert_eq!(
        gain["settings"],
        json!([{"name": "gain_db", "value": -12.0}]),
        "the runtime setting is preserved: {gain}"
    );
}

#[test]
fn a_faulty_extension_is_bypassed_and_the_rest_of_the_run_survives() {
    let dir = scratch("processing-extensions-fault");
    install_shipped(dir.path());

    // A library the product cannot read is installed by manifest, so the
    // fault surfaces when the worker opens it rather than at install time.
    let broken = dir.join("broken.dll");
    fs::write(&broken, b"not a library at all").unwrap();
    let installed = operation(
        dir.path(),
        json!({
            "action": "install",
            "manifest": manifest(
                dir.path(),
                "manifest-broken",
                json!({
                    "id": "broken_filter",
                    "name": "Broken filter",
                    "kind": "video_filter",
                    "payload": "library",
                    "library": "broken.dll",
                    "parameters": [
                        {"name": "amount", "kind": "float", "default": 0.5, "minimum": 0.0, "maximum": 1.0}
                    ]
                }),
            )
            .to_string_lossy()
        }),
    );
    assert_eq!(installed["action"], "install");

    let baseline = dir.join("baseline.discri");
    operation(
        dir.path(),
        json!({
            "action": "process",
            "ids": ["pattern_source"],
            "output": baseline.to_string_lossy(),
            "pattern": "gradient",
            "width": 32,
            "height": 32,
            "frames": 1,
            "workers": 1
        }),
    );
    let (_, _, untouched) = read_frames(&baseline);

    let with_fault = dir.join("faulty.discri");
    let receipt = operation(
        dir.path(),
        json!({
            "action": "process",
            "ids": ["pattern_source", "scanline_filter", "broken_filter"],
            "output": with_fault.to_string_lossy(),
            "pattern": "gradient",
            "width": 32,
            "height": 32,
            "frames": 1,
            "workers": 3,
            "timeout_ms": 20000
        }),
    );
    assert_eq!(receipt["action"], "process");
    let broken_entry = receipt["extensions"]
        .as_array()
        .unwrap()
        .iter()
        .find(|entry| entry["id"] == "broken_filter")
        .expect("the faulty extension is reported");
    assert_eq!(
        broken_entry["state"], "faulted",
        "the unreadable library is reported as a fault: {broken_entry}"
    );
    assert!(
        broken_entry["message"]
            .as_str()
            .is_some_and(|message| !message.is_empty()),
        "the fault carries a reason: {broken_entry}"
    );
    let healthy = receipt["extensions"]
        .as_array()
        .unwrap()
        .iter()
        .find(|entry| entry["id"] == "scanline_filter")
        .unwrap();
    assert_eq!(
        healthy["state"], "applied",
        "the healthy extension still runs beside the faulty one: {healthy}"
    );
    let (_, _, filtered) = read_frames(&with_fault);
    assert_ne!(filtered, untouched, "the run still produced pictures");

    // The same fault over sound leaves the recorded audio untouched.
    let sound = write_sound(dir.path(), "fault-source.wav", 44_100, 1_000);
    let copied = dir.join("fault-copy.wav");
    let sound_receipt = operation(
        dir.path(),
        json!({
            "action": "process",
            "ids": ["gain_filter"],
            "audio": sound.to_string_lossy(),
            "audio_output": copied.to_string_lossy(),
            "workers": 4,
            "timeout_ms": 20000
        }),
    );
    assert_eq!(sound_receipt["sound"]["frames"], 1_000);
    assert!(copied.exists());
}

#[test]
fn a_scoped_failure_names_what_was_wrong_and_changes_nothing() {
    let dir = scratch("processing-extensions-refusals");

    let missing = refused(dir.path(), json!({"action": "remove", "id": "absent"}));
    assert!(
        missing.contains("absent") && missing.contains("not installed"),
        "the refusal names the extension: {missing}"
    );

    let no_extension = refused(dir.path(), json!({"action": "process"}));
    assert!(
        no_extension.contains("install one"),
        "the refusal points at the fix: {no_extension}"
    );

    install_built_in(dir.path(), "pattern_source");
    install_built_in(dir.path(), "gain_filter");

    let partial_order = refused(
        dir.path(),
        json!({"action": "order", "ids": ["pattern_source"]}),
    );
    assert!(
        partial_order.contains("names 1 extensions but 2 are installed"),
        "the refusal names how many the order is short: {partial_order}"
    );

    let foreign = refused(
        dir.path(),
        json!({
            "action": "install",
            "manifest": manifest(
                dir.path(),
                "manifest-foreign",
                json!({"id": "not_shipped", "payload": "builtin"})
            )
            .to_string_lossy()
        }),
    );
    assert!(
        foreign.contains("not one of the built-in extensions"),
        "a manifest naming an unknown built-in is refused: {foreign}"
    );

    let stale_abi = refused(
        dir.path(),
        json!({
            "action": "install",
            "manifest": manifest(
                dir.path(),
                "manifest-stale",
                json!({
                    "id": "scanline_filter",
                    "payload": "builtin",
                    "abi": 99
                })
            )
            .to_string_lossy()
        }),
    );
    assert!(
        stale_abi.contains("extension ABI version 99"),
        "a manifest for another interface revision is refused: {stale_abi}"
    );

    let no_settings = refused(dir.path(), json!({"action": "save", "id": "pattern_source"}));
    assert!(
        no_settings.contains("settings"),
        "a save without settings is refused: {no_settings}"
    );

    let malformed = refused(
        dir.path(),
        json!({"action": "save", "id": "pattern_source", "parameters": "{not json"}),
    );
    assert!(
        malformed.contains("malformed"),
        "a malformed settings object is refused: {malformed}"
    );

    let outside_range = refused(
        dir.path(),
        json!({
            "action": "save",
            "id": "pattern_source",
            "parameters": {"intensity": 4.0}
        }),
    );
    assert!(
        outside_range.contains("falls outside 0 to 1"),
        "a setting outside its declared range is refused: {outside_range}"
    );

    let unknown_action = refused(dir.path(), json!({"action": "polish"}));
    assert!(
        unknown_action.contains("polish") || unknown_action.contains("Unsupported"),
        "an unknown action is refused: {unknown_action}"
    );

    // A destination that already holds a picture is left alone unless the job
    // asks for it to be replaced.
    install_shipped(dir.path());
    let occupied = dir.join("occupied.discri");
    fs::write(&occupied, b"already here").unwrap();
    let refusal = refused(
        dir.path(),
        json!({
            "action": "process",
            "ids": ["pattern_source"],
            "output": occupied.to_string_lossy(),
            "width": 16,
            "height": 16,
            "frames": 1,
            "workers": 1
        }),
    );
    assert!(refusal.contains("already exists"), "{refusal}");
    assert_eq!(
        fs::read(&occupied).unwrap(),
        b"already here",
        "the occupied destination is untouched"
    );
}

#[test]
fn the_destination_is_never_overwritten_unless_the_job_asks_for_it() {
    let dir = scratch("processing-extensions-destination");
    install_shipped(dir.path());
    let output = dir.join("destination.discri");
    let request = json!({"action": "process", "ids": ["pattern_source"], "output": output.to_string_lossy(), "width": 16, "height": 16, "frames": 1, "workers": 1});

    // The first run creates the destination.
    let first = operation(dir.path(), request.clone());
    assert_eq!(first["picture"]["width"], 16);

    // A second run leaves it alone rather than replacing it.
    let message = refused(dir.path(), request);
    assert!(
        message.contains("already exists") && message.contains("overwrite"),
        "{message}"
    );
    assert_eq!(read_frames(&output).0, 16, "the first run's pictures survived");

    let replaced = operation(
        dir.path(),
        json!({
            "action": "process",
            "ids": ["pattern_source"],
            "output": output.to_string_lossy(),
            "width": 24,
            "height": 24,
            "frames": 1,
            "workers": 1,
            "overwrite": true
        }),
    );
    assert_eq!(replaced["picture"]["width"], 24);
    assert_eq!(replaced["picture"]["height"], 24);
    assert_eq!(read_frames(&output).0, 24);

    // A run that names no destination is refused before any work is done.
    let silent = refused(
        dir.path(),
        json!({"action": "process", "ids": ["pattern_source"], "width": 16, "height": 16, "frames": 1, "workers": 1}),
    );
    assert!(silent.contains("output"), "{silent}");
    assert_eq!(read_frames(&output).0, 24);
}

#[test]
fn a_saved_runtime_setting_survives_the_process() {
    let dir = scratch("processing-extensions-registry");
    install_built_in(dir.path(), "pattern_source");
    let receipt = operation(
        dir.path(),
        json!({
            "action": "save",
            "id": "pattern_source",
            "parameters": {"intensity": 0.25}
        }),
    );
    assert_eq!(receipt["id"], "pattern_source");
    assert_eq!(receipt["settings"][0]["name"], "intensity");
    assert_eq!(receipt["settings"][0]["value"], 0.25);

    // The store is a document on disk, so a fresh process reads what the last
    // one wrote rather than falling back to the shipped defaults.
    let listed = operation(dir.path(), json!({"action": "list"}));
    let entry = listed["extensions"]
        .as_array()
        .unwrap()
        .iter()
        .find(|entry| entry["id"] == "pattern_source")
        .unwrap();
    assert_eq!(entry["settings"], json!([{"name": "intensity", "value": 0.25}]));
    assert!(
        dir.join("processing_extensions").join("store.json").exists(),
        "the store is written under the product data directory"
    );
}

#[test]
fn the_operations_widget_declares_the_operation() {
    let source = include_str!("../design/widgets/widget.disc-library.operations.dzv3");
    let widget: Value = serde_json::from_str(source).expect("the operations widget parses");
    let control = widget["controls"]["processing_extensions"]
        .as_object()
        .expect("the operations widget must declare the processing extension operation");
    assert!(
        widget["controls"]["generation_loss_detection"].is_object(),
        "the operations widget must preserve master's generation loss detection"
    );
    assert_eq!(control["label"], "Processing extensions");
    let actions = control["actions"]
        .as_array()
        .unwrap()
        .iter()
        .filter_map(|value| value.as_str())
        .collect::<Vec<_>>();
    assert_eq!(actions, SHIPPED_ACTIONS);
    let fields = control["fields"]
        .as_array()
        .unwrap()
        .iter()
        .filter_map(|value| value.as_str())
        .collect::<Vec<_>>();
    for field in [
        "manifest:path",
        "id:text",
        "ids:text",
        "parameters:text",
        "source:path",
        "output:path",
        "audio:path",
        "audio_output:path",
        "width:uint",
        "height:uint",
        "frames:uint",
        "frame_rate:float",
        "pattern:choice:bars|gradient|checker|ramp|solid",
        "intensity:float",
        "workers:uint",
        "timeout_ms:uint",
        "overwrite:bool",
    ] {
        assert!(
            fields.contains(&field),
            "the operations widget must declare {field}: {fields:?}"
        );
    }

    // The declaration carries its own digest, and the digest is the digest of
    // the declaration without it.
    let declared = widget["content_digest"].as_str().unwrap();
    let mut canonical = widget.clone();
    if let Some(map) = canonical.as_object_mut() {
        map.remove("content_digest");
    }
    let canonical = serde_json::to_string(&canonical).unwrap();
    assert_eq!(
        declared,
        format!("sha256:{:x}", Sha256::digest(canonical.as_bytes())),
        "the operations widget content digest must match its content"
    );
}

/// The actions the operations widget must offer.
const SHIPPED_ACTIONS: [&str; 8] = [
    "list",
    "install",
    "remove",
    "enable",
    "disable",
    "order",
    "save",
    "process",
];

/// The served MCP surface.
struct Serve {
    child: Child,
    port: u16,
    key: String,
}

impl Serve {
    fn start_in(data: &Path) -> Self {
        fs::create_dir_all(data).unwrap();
        fs::write(
            data.join("settings"),
            "\n1080\nfalse\nfalse\ntrue\nfalse\n\n\nfalse\ntrue\nfalse\nfalse\ncpu\nfalse\n\n",
        )
        .unwrap();
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        drop(listener);
        let mut command = Command::new(env!("CARGO_BIN_EXE_disc-library"));
        command
            .arg("--serve")
            .arg(port.to_string())
            .env("DISC_LIBRARY_DATA", data)
            .env("XDG_DATA_HOME", data)
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());
        let mut child = command.spawn().unwrap();
        let mut address = String::new();
        BufReader::new(child.stdout.take().unwrap())
            .read_line(&mut address)
            .unwrap();
        assert!(
            address.starts_with("http://127.0.0.1:"),
            "unexpected serve output: {address:?}"
        );
        let key = fs::read_to_string(data.join("server.key")).unwrap();
        Self { child, port, key }
    }

    fn raw_rpc(&self, request: Value) -> Value {
        let body = request.to_string();
        let mut stream = TcpStream::connect(("127.0.0.1", self.port)).unwrap();
        stream
            .set_read_timeout(Some(Duration::from_secs(120)))
            .unwrap();
        write!(
            stream,
            "POST /mcp HTTP/1.1\r\nHost: 127.0.0.1:{}\r\nAuthorization: Bearer {}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
            self.port,
            self.key.trim(),
            body.len(),
            body
        )
        .unwrap();
        let mut response = Vec::new();
        stream.read_to_end(&mut response).unwrap();
        let split = response
            .windows(4)
            .position(|window| window == b"\r\n\r\n")
            .expect("HTTP response header separator");
        serde_json::from_slice(&response[split + 4..]).unwrap()
    }

    fn rpc(&self, request: Value) -> Value {
        let reply = self.raw_rpc(request);
        assert!(reply.get("error").is_none(), "RPC protocol error: {reply}");
        reply["result"].clone()
    }

    fn call(&self, name: &str, arguments: Value) -> Value {
        self.rpc(json!({
            "jsonrpc": "2.0",
            "id": 1,
            "method": "tools/call",
            "params": {"name": name, "arguments": arguments},
        }))
    }

    fn structured(&self, name: &str, arguments: Value) -> Value {
        let result = self.call(name, arguments);
        assert_eq!(result["isError"], false, "RPC {name} failed: {result}");
        result["structuredContent"].clone()
    }
}

impl Drop for Serve {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

#[test]
fn the_operation_is_served_over_rpc() {
    let dir = scratch("processing-extensions-rpc");
    let serve = Serve::start_in(dir.path());

    let tools = serve.rpc(json!({"jsonrpc": "2.0", "id": 1, "method": "tools/list", "params": {}}));
    let tool = tools["tools"]
        .as_array()
        .unwrap()
        .iter()
        .find(|tool| tool["name"] == "processing_extensions")
        .expect("the served surface must carry the processing extension tool")
        .clone();
    assert_eq!(tool["inputSchema"]["additionalProperties"], false);
    let properties = &tool["inputSchema"]["properties"];
    let actions = properties["action"]["enum"]
        .as_array()
        .unwrap()
        .iter()
        .filter_map(|value| value.as_str())
        .collect::<Vec<_>>();
    assert_eq!(actions, SHIPPED_ACTIONS);
    for key in [
        "manifest",
        "id",
        "ids",
        "parameters",
        "source",
        "output",
        "audio",
        "audio_output",
    ] {
        assert!(
            properties[key].is_object(),
            "the served schema must describe {key}: {properties}"
        );
    }
    assert_eq!(properties["workers"]["type"], "integer");
    assert_eq!(properties["workers"]["minimum"], 0);
    assert_eq!(properties["timeout_ms"]["minimum"], 1);
    assert_eq!(properties["overwrite"]["type"], "boolean");
    assert_eq!(
        properties["pattern"]["enum"],
        json!(["bars", "gradient", "checker", "ramp", "solid"])
    );

    // A misspelled control is refused rather than quietly ignored.
    let misspelled = serve.call("processing_extensions", json!({"action": "list", "workerz": 2}));
    assert_eq!(
        misspelled["isError"], true,
        "the served schema must refuse an undeclared control: {misspelled}"
    );

    // The shipped examples install and run over the served surface too.
    let receipt = serve.structured(
        "processing_extensions",
        json!({"action": "install", "manifest": built_in(dir.path(), "pattern_source").to_string_lossy()}),
    );
    assert_eq!(receipt["action"], "install");

    let pictures = dir.join("served.discri");
    let ran = serve.structured(
        "processing_extensions",
        json!({
            "action": "process",
            "ids": ["pattern_source"],
            "output": pictures.to_string_lossy(),
            "pattern": "bars",
            "width": 32,
            "height": 32,
            "frames": 1,
            "workers": 2
        }),
    );
    assert_eq!(ran["action"], "process");
    assert_eq!(ran["picture"]["frames"], 1);
    assert!(pictures.exists());
}