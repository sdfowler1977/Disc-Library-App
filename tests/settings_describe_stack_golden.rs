//! Golden tests verifying that `disc-library --settings-describe` runs cleanly
//! on the default main-thread stack for the target and that `settings_registry`
//! construction keeps small, O(1) stack frames that do not grow with feature count.

use std::collections::BTreeSet;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use disc_library::settings_registry::{
    audio_visualization_settings, built_in_descriptors, cli_dispatch, dlna_settings,
    slideshow_settings, CliOutcome, SettingsRegistry, OPERATIONS,
};
use serde_json::Value;

static SCRATCH_SEQ: AtomicUsize = AtomicUsize::new(0);

struct ScratchDir {
    path: PathBuf,
}

impl ScratchDir {
    fn new(label: &str) -> Self {
        let seq = SCRATCH_SEQ.fetch_add(1, Ordering::Relaxed);
        let stamp = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let path = std::env::temp_dir().join(format!(
            "disc-library-settings-stack-golden-{label}-{}-{seq}-{stamp}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&path);
        fs::create_dir_all(&path).expect("create scratch directory");
        Self { path }
    }

    fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for ScratchDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

fn bin_path() -> &'static str {
    env!("CARGO_BIN_EXE_disc-library")
}

/// Read `SizeOfStackReserve` directly from the Windows PE optional header
/// in both the application and the unmodified integration test executable.
#[cfg(windows)]
fn pe_stack_reserve_bytes(exe: &Path) -> u64 {
    let bytes = fs::read(exe).expect("read executable bytes");
    assert!(bytes.len() >= 0x40 && &bytes[0..2] == b"MZ", "valid MZ header");
    let pe_offset = u32::from_le_bytes(bytes[0x3c..0x40].try_into().unwrap()) as usize;
    assert!(
        bytes.len() >= pe_offset + 24 + 80 && &bytes[pe_offset..pe_offset + 4] == b"PE\0\0",
        "valid PE signature"
    );
    let opt = pe_offset + 24;
    let magic = u16::from_le_bytes(bytes[opt..opt + 2].try_into().unwrap());
    match magic {
        0x20b => {
            // PE32+: SizeOfStackReserve is a u64 at optional-header offset 72.
            u64::from_le_bytes(bytes[opt + 72..opt + 80].try_into().unwrap())
        }
        0x10b => {
            // PE32: SizeOfStackReserve is a u32 at optional-header offset 72.
            u64::from(u32::from_le_bytes(bytes[opt + 72..opt + 76].try_into().unwrap()))
        }
        other => panic!("unexpected PE optional header magic: 0x{other:x}"),
    }
}

#[test]
fn settings_describe_runs_on_default_windows_stack() {
    let exe = Path::new(bin_path());
    assert!(exe.is_file(), "disc-library binary must exist: {}", exe.display());

    #[cfg(windows)]
    {
        let reserve = pe_stack_reserve_bytes(exe);
        // The linker default varies by target. Use the same-build test
        // executable as the reference for SizeOfStackReserve. The separate
        // 256 KiB worker still exercises a fixed, small stack.
        let reference = std::env::current_exe().expect("test executable");
        assert_eq!(
            reserve,
            pe_stack_reserve_bytes(&reference),
            "application stack reserve differs from the target default"
        );
    }

    let scratch = ScratchDir::new("default-stack");
    let output = Command::new(bin_path())
        .arg("--settings-describe")
        .env("DISC_LIBRARY_DATA", scratch.path())
        .env_remove("RUST_MIN_STACK")
        .output()
        .expect("spawn disc-library --settings-describe");

    assert!(
        output.status.success(),
        "disc-library --settings-describe failed on default stack (status {:?}):\nstderr: {}",
        output.status.code(),
        String::from_utf8_lossy(&output.stderr)
    );

    let rows: Value = serde_json::from_slice(&output.stdout)
        .expect("--settings-describe must emit valid JSON");
    let array = rows
        .as_array()
        .expect("--settings-describe must emit a JSON array");
    let expected_count = built_in_descriptors().len();
    assert_eq!(
        array.len(),
        expected_count,
        "--settings-describe row count must match built_in_descriptors()"
    );
    assert!(
        array.len() >= 1000,
        "expected full settings inventory, got only {} rows",
        array.len()
    );

    let mut seen_keys = BTreeSet::new();
    for row in array {
        let obj = row.as_object().expect("descriptor row must be an object");
        let key = obj
            .get("key")
            .and_then(Value::as_str)
            .expect("descriptor row must carry string key");
        assert!(seen_keys.insert(key.to_owned()), "duplicate setting key: {key}");
        for required in [
            "label", "type", "unit", "default", "value", "origin", "modes", "visible", "readers",
        ] {
            assert!(
                obj.contains_key(required),
                "setting {key} missing required field {required}"
            );
        }
    }

    for &(op_key, _, _) in OPERATIONS {
        assert!(
            seen_keys.contains(op_key),
            "--settings-describe missing registered operation key {op_key}"
        );
    }

    // Exercise --settings-set -> --settings-get -> --settings-describe on the
    // same default stack to confirm persisted studio.json loading and validation
    // also fit the target default stack.
    let set_out = Command::new(bin_path())
        .args(["--settings-set", "video.fps_num=60"])
        .env("DISC_LIBRARY_DATA", scratch.path())
        .env_remove("RUST_MIN_STACK")
        .output()
        .expect("spawn --settings-set");
    assert!(
        set_out.status.success(),
        "--settings-set failed: {}",
        String::from_utf8_lossy(&set_out.stderr)
    );

    let after_out = Command::new(bin_path())
        .arg("--settings-describe")
        .env("DISC_LIBRARY_DATA", scratch.path())
        .env_remove("RUST_MIN_STACK")
        .output()
        .expect("spawn second --settings-describe");
    assert!(
        after_out.status.success(),
        "second --settings-describe failed: {}",
        String::from_utf8_lossy(&after_out.stderr)
    );
    let after_rows: Value = serde_json::from_slice(&after_out.stdout).expect("valid JSON");
    let fps_row = after_rows
        .as_array()
        .unwrap()
        .iter()
        .find(|row| row["key"] == "video.fps_num")
        .expect("video.fps_num present after set");
    assert_eq!(fps_row["value"], 60);
    assert_eq!(fps_row["origin"], "user override");
}

#[test]
fn settings_registry_builds_and_describes_within_tight_stack_budget() {
    // 256 KiB is smaller than the old studio_entries() stack frame alone (~270 KiB),
    // so any regression back to large stack-allocated descriptor tables or arrays
    // will fail immediately even in debug builds.
    let handle = std::thread::Builder::new()
        .name("settings-tight-stack".into())
        .stack_size(256 * 1024)
        .spawn(|| {
            let descriptors = built_in_descriptors();
            assert!(!descriptors.is_empty());

            let mut registry = SettingsRegistry::new();
            let views = registry.describe();
            assert_eq!(views.len(), descriptors.len());

            let audit = registry.audit();
            assert!(
                audit.is_empty(),
                "built-in registry audit must stay clean, got: {audit:?}"
            );

            let outcome = cli_dispatch(&["--settings-describe".to_owned()], &mut registry);
            match outcome {
                CliOutcome::Described(rows) => assert_eq!(rows.len(), descriptors.len()),
                other => panic!("expected CliOutcome::Described, got {other:?}"),
            }

            let saved = registry.to_json_string();
            let reloaded = SettingsRegistry::from_json(&saved).expect("round-trip from_json");
            assert_eq!(reloaded.describe().len(), descriptors.len());

            assert!(!slideshow_settings().is_empty());
            assert!(!audio_visualization_settings().is_empty());
            assert!(!dlna_settings().is_empty());
        })
        .expect("spawn 256 KiB stack worker");

    handle
        .join()
        .expect("settings_registry must build and describe cleanly within a 256 KiB stack");
}

#[test]
fn settings_describe_scoped_error_does_not_affect_subsequent_describe() {
    let scratch = ScratchDir::new("scoped-error");

    let bad = Command::new(bin_path())
        .args(["--settings-describe", "unexpected-extra-arg"])
        .env("DISC_LIBRARY_DATA", scratch.path())
        .env_remove("RUST_MIN_STACK")
        .output()
        .expect("spawn invalid --settings-describe");
    assert!(
        !bad.status.success(),
        "unexpected extra argument to --settings-describe must fail cleanly"
    );

    let good = Command::new(bin_path())
        .arg("--settings-describe")
        .env("DISC_LIBRARY_DATA", scratch.path())
        .env_remove("RUST_MIN_STACK")
        .output()
        .expect("spawn subsequent --settings-describe");
    assert!(
        good.status.success(),
        "subsequent --settings-describe must succeed after a scoped failure: {}",
        String::from_utf8_lossy(&good.stderr)
    );
    let rows: Value = serde_json::from_slice(&good.stdout).expect("valid JSON");
    assert_eq!(rows.as_array().unwrap().len(), built_in_descriptors().len());
}
