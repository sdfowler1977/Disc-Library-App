//! The command line of the Dazzle restore widgets, end to end.
//!
//! `--restore-plan` and `--vhs-report` are the terminal faces of the two
//! restore surfaces: each must answer with the widget's own command list, the
//! document the widget exports and the measurements the restoration made on a
//! real capture. Nothing here is stubbed - the pictures are written to disk,
//! the real binary is run, and the assertions read the JSON it answers with.

use serde_json::Value;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};

static SCRATCH_SEQ: AtomicU64 = AtomicU64::new(0);

/// A unique scratch folder inside the project work tree, gitignored under
/// `target/`.
fn scratch(label: &str) -> PathBuf {
    let seq = SCRATCH_SEQ.fetch_add(1, Ordering::SeqCst);
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("target")
        .join("restore-widget-cli-scratch")
        .join(format!("{label}-{}-{seq}", std::process::id()));
    fs::create_dir_all(&path).expect("the scratch folder is created");
    path
}

fn run(data: &Path, args: &[&str]) -> Value {
    let output = Command::new(env!("CARGO_BIN_EXE_disc-library"))
        .env("DISC_LIBRARY_DATA", data)
        .args(args)
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    serde_json::from_slice(&output.stdout).expect("the command answers with JSON")
}

fn run_failing(data: &Path, args: &[&str]) -> String {
    let output = Command::new(env!("CARGO_BIN_EXE_disc-library"))
        .env("DISC_LIBRARY_DATA", data)
        .args(args)
        .output()
        .unwrap();
    assert!(
        !output.status.success(),
        "the command must refuse: {}",
        String::from_utf8_lossy(&output.stdout)
    );
    String::from_utf8_lossy(&output.stderr).to_string()
}

/// A deterministic byte stream, so a measurement never depends on luck.
fn noise(count: usize, seed: u32) -> Vec<u8> {
    let mut state = seed | 1;
    (0..count)
        .map(|_| {
            state = state.wrapping_mul(1664525).wrapping_add(1013904223);
            (state >> 16) as u8
        })
        .collect()
}

#[test]
fn restore_plan_answers_the_widget_commands_and_the_recipe() {
    let data = scratch("plan");
    let plan = run(&data, &["--restore-plan", "film-grain"]);

    let commands = plan["commands"].as_array().expect("the widget commands");
    assert!(!commands.is_empty(), "the widget declares its commands");
    let names: Vec<&str> = commands
        .iter()
        .map(|command| command["command"].as_str().expect("a command name"))
        .collect();
    for expected in ["apply_preset", "export_plan", "refine_preset"] {
        assert!(
            names.contains(&expected),
            "the plan must carry {expected}, got {names:?}"
        );
    }
    for command in commands {
        let node = command["node"].as_str().expect("a node name");
        assert!(
            node.starts_with("action.disc-library.restore_presets.")
                || node.starts_with("control.disc-library.restore_presets."),
            "every command belongs to the restore presets widget: {node}"
        );
    }

    let exported = &plan["exported"];
    assert_eq!(exported["preset"], "film-grain");
    assert_eq!(exported["label"], "Film grain");
    assert_eq!(exported["source_width"], 720);
    assert_eq!(exported["source_height"], 480);

    // What the panel shows is what the plan exports: every recipe value the
    // widget carries is on a row, and the row agrees with the export.
    let recipe = exported["recipe"].as_object().expect("the exported recipe");
    let rows = plan["recipe"].as_array().expect("the recipe rows");
    let mut seen = Vec::new();
    for row in rows {
        let field = row["field"].as_str().expect("a field");
        let value = row["value"].as_str().expect("a value");
        seen.push(field);
        let published = &recipe[field];
        if let Some(flag) = published.as_bool() {
            assert_eq!(
                value,
                if flag { "true" } else { "false" },
                "the {field} row disagrees with the plan"
            );
        } else if let Some(number) = published.as_f64() {
            let shown: f64 = value.parse().unwrap_or_else(|e| panic!("{field}: {e}"));
            assert!(
                (shown - number).abs() < 1e-9,
                "the {field} row shows {value} but the plan exports {number}"
            );
        } else {
            assert_eq!(
                published.as_str().unwrap_or_else(|| panic!("{field} is not a scalar")),
                value,
                "the {field} row disagrees with the plan"
            );
        }
    }
    for field in recipe.keys() {
        assert!(seen.contains(&field.as_str()), "no row carries {field}");
    }
    for field in [
        "denoise_luma",
        "denoise_chroma",
        "denoise_temporal",
        "deband",
        "sharpen",
        "grain_preserved",
    ] {
        assert!(seen.contains(&field), "the denoise and grain recipe is on the panel");
    }
    assert_eq!(recipe["grain_preserved"], true, "the grain preset keeps the grain");
}

#[test]
fn restore_plan_selects_the_preset_and_honours_the_requested_size() {
    let data = scratch("plan-select");
    let grain = run(&data, &["--restore-plan", "film-grain"]);
    let tape = run(&data, &["--restore-plan", "tape-interlaced", "720x576", "1080"]);
    assert_ne!(grain["exported"]["recipe"], tape["exported"]["recipe"]);
    assert_eq!(tape["exported"]["preset"], "tape-interlaced");
    assert_eq!(tape["exported"]["source_width"], 720);
    assert_eq!(tape["exported"]["source_height"], 576);
    assert_eq!(tape["exported"]["output_height"], 1080);

    let missing = run_failing(&data, &["--restore-plan", "no-such-preset"]);
    assert!(!missing.is_empty(), "an unknown preset is refused by name");
    let bare = run_failing(&data, &["--restore-plan"]);
    assert!(bare.contains("preset"), "the missing identifier is named: {bare}");
}

#[test]
fn vhs_report_measures_a_tape_capture_and_reports_the_restoration() {
    let data = scratch("tape");
    // Three noisy 32x32 pictures of planar 4:2:0 samples, written as a raw
    // capture the surface reads without a container.
    let width = 32usize;
    let height = 32usize;
    let plane = width * height * 3 / 2;
    let mut bytes = Vec::new();
    for frame in 0..3usize {
        bytes.extend_from_slice(&noise(plane, 0x5eed_0001 + frame as u32 * 7919));
    }
    let capture = data.join("tape.raw");
    fs::write(&capture, &bytes).unwrap();

    let report = run(
        &data,
        &[
            "--vhs-report",
            capture.to_str().unwrap(),
            "--size",
            "32x32",
        ],
    );
    let surface = &report["report"];
    assert_eq!(surface["frames"], 3, "every picture of the capture is measured");
    let before = &surface["before"];
    let after = &surface["after"];
    for metric in [
        "luma_noise",
        "chroma_noise",
        "combing",
        "jitter",
        "tracking_error",
    ] {
        assert!(
            before[metric].as_f64().is_some(),
            "the capture reports {metric}"
        );
        assert!(after[metric].as_f64().is_some(), "the restoration reports {metric}");
    }
    assert!(
        after["luma_noise"].as_f64().unwrap() < before["luma_noise"].as_f64().unwrap(),
        "the noise is measured down: {:?} -> {:?}",
        before["luma_noise"],
        after["luma_noise"]
    );
    assert!(
        after["chroma_noise"].as_f64().unwrap() < before["chroma_noise"].as_f64().unwrap(),
        "the chroma noise is measured down"
    );
    assert!(
        after["combing"].as_f64().unwrap() < before["combing"].as_f64().unwrap(),
        "the dot crawl is measured down"
    );

    // The widget's own controls reach the surface: naming a field order that
    // the capture does not carry is refused rather than silently applied.
    let refused = run_failing(
        &data,
        &[
            "--vhs-report",
            capture.to_str().unwrap(),
            "--size",
            "32x32",
            "--field-order",
            "not-a-field-order",
        ],
    );
    assert!(refused.contains("field order"), "{refused}");

    let raw_needs_size = run_failing(&data, &["--vhs-report", capture.to_str().unwrap()]);
    assert!(raw_needs_size.contains("--size"), "{raw_needs_size}");
}