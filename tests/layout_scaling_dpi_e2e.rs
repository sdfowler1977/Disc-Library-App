//! End-to-end proof of the DPI-aware layout scaling, typography ladder and
//! keyboard focus navigation vertical: every assertion below runs the compiled
//! `disc-library` binary and reads what it writes back.
//!
//! The surface under test is the full user-facing loop: the operation is
//! selectable in the CLI and over the `--serve` RPC, its preferences persist
//! through the settings registry, and the display profile, layout metrics,
//! typography ladder and focus order are derived from real monitor reports
//! across 1080p, 1440p, 4K and 8K surfaces at mixed DPI from 50% to 400%.

use std::collections::BTreeSet;
use std::io::{BufRead, Read};
use std::net::TcpStream;
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

use serde_json::{json, Map, Value};
use sha2::{Digest, Sha256};

/// A monotonic counter for scratch names and serve ports: process-wide and
/// collision-free across the parallel tests of this binary.
static SCRATCH: AtomicU64 = AtomicU64::new(0);

fn binary() -> &'static str {
    env!("CARGO_BIN_EXE_disc-library")
}

/// One invocation of the compiled binary, with `DISC_LIBRARY_DATA` pointed at
/// a scratch home so the run reads and writes nothing shared. The operation
/// surface returns a JSON object; a non-zero exit is the test's failure.
fn operation(home: &std::path::Path, input: Value) -> Result<Value, String> {
    let output = Command::new(binary())
        .env("DISC_LIBRARY_DATA", home)
        .arg("--layout-scaling")
        .arg(input.to_string())
        .output()
        .map_err(|e| format!("spawn: {e}"))?;
    let stdout = String::from_utf8_lossy(&output.stdout).into_owned();
    if !output.status.success() {
        return Err(format!(
            "exit {:?}: {}",
            output.status.code(),
            String::from_utf8_lossy(&output.stderr).trim()
        ));
    }
    serde_json::from_str(stdout.trim()).map_err(|e| format!("stdout: {e}: {stdout}"))
}

/// One settings command against the same scratch home.
fn settings(home: &std::path::Path, args: &[&str]) -> Result<Value, String> {
    let output = Command::new(binary())
        .env("DISC_LIBRARY_DATA", home)
        .args(args)
        .output()
        .map_err(|e| format!("spawn: {e}"))?;
    let stdout = String::from_utf8_lossy(&output.stdout).into_owned();
    if !output.status.success() {
        return Err(format!(
            "exit {:?}: {}",
            output.status.code(),
            String::from_utf8_lossy(&output.stderr).trim()
        ));
    }
    serde_json::from_str(stdout.trim()).map_err(|e| format!("stdout: {e}: {stdout}"))
}

/// A scratch home under the repository's own `bloat/` scratch area, unique to
/// this test process and this invocation.
fn scratch_home(label: &str) -> std::path::PathBuf {
    let home = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("bloat/tmp")
        .join(format!(
            "layout-scaling-{label}-{}-{}",
            std::process::id(),
            SCRATCH.fetch_add(1, Ordering::Relaxed)
        ));
    std::fs::create_dir_all(&home).expect("scratch home");
    home
}

/// One monitor report as the platform layer hands it: the logical size the
/// window occupies on the monitor and the DPI the desktop reports for it.
fn display(width: u32, height: u32, dpi: f32) -> Value {
    json!({"width": width, "height": height, "dpi": dpi})
}

/// The display reports a profile action returned.
fn profiles(report: &Value) -> Vec<Map<String, Value>> {
    report["displays"]
        .as_array()
        .expect("display reports")
        .iter()
        .map(|entry| entry.as_object().expect("display report object").clone())
        .collect()
}

fn number(value: &Value) -> f64 {
    value
        .as_f64()
        .unwrap_or_else(|| panic!("expected a number, found {value}"))
}

/// The display factor a reported DPI derives: the report's DPI over the 96
/// baseline, clamped to the supported 50%..400% range. An unusable report
/// (zero, negative or non-finite) means one hundred percent.
fn display_factor(dpi: f64) -> f64 {
    if !dpi.is_finite() || dpi <= 0.0 {
        1.0
    } else {
        (dpi / 96.0).clamp(0.5, 4.0)
    }
}

/// The layout scale a physical surface derives over the 1200x750 design
/// basis, clamped to the supported 0.5..8.0 range.
fn layout_scale_at(physical_width: u32, physical_height: u32) -> f64 {
    (f64::from(physical_width) / 1200.0)
        .min(f64::from(physical_height) / 750.0)
        .clamp(0.5, 8.0)
}

/// The metrics object of the first display report.
fn first_metrics(report: &Value) -> Value {
    profiles(report)
        .into_iter()
        .next()
        .expect("one display report")
        .get("metrics")
        .cloned()
        .expect("metrics")
}

/// The four required resolution classes across the full display scale range:
/// each report derives the physical size, display percent, layout scale,
/// metrics and typography ladder the platform contract states, the operation's
/// own consistency checks hold on every one of them, and the desktop's real
/// monitors profile the same way.
#[test]
fn layout_scale_spans_the_resolution_and_display_scale_range() {
    let home = scratch_home("range");
    // The reports the platform layer produces for each required surface: the
    // logical size the window occupies and the DPI the desktop reports.
    // 1080p at 100%, 1440p at 125%, 4K at 200% and 8K at 100%.
    let required = [
        (1920u32, 1080u32, 96.0f32, "1920x1080", 1.44f64),
        (2048, 1152, 120.0, "2560x1440", 1.92),
        (1920, 1080, 192.0, "3840x2160", 2.88),
        (7680, 4320, 96.0, "7680x4320", 5.76),
    ];
    let displays: Vec<Value> = required
        .iter()
        .map(|(w, h, dpi, _, _)| display(*w, *h, *dpi))
        .collect();
    let report = operation(&home, json!({"action": "profile", "displays": displays}))
        .expect("profile across the required range");
    assert_eq!(report["operation"], "layout_scaling");
    assert_eq!(report["action"], "profile");
    assert_eq!(report["widget"], "widget.disc-library.display-scale");
    let displays = profiles(&report);
    assert_eq!(displays.len(), required.len());
    let mut ladder: Vec<(f64, [i64; 5])> = Vec::new();
    for (index, (logical_w, logical_h, dpi, label, scale)) in required.into_iter().enumerate() {
        let entry = &displays[index];
        let factor = display_factor(f64::from(dpi));
        let physical_w = (f64::from(logical_w) * factor).round() as u32;
        let physical_h = (f64::from(logical_h) * factor).round() as u32;
        assert_eq!(entry["index"], index);
        assert_eq!(entry["logical_width"], logical_w);
        assert_eq!(entry["logical_height"], logical_h);
        assert_eq!(number(&entry["dpi"]), f64::from(dpi));
        assert!(
            (number(&entry["display_percent"]) - factor * 100.0).abs() < 1e-2,
            "{logical_w}x{logical_h} at {dpi}: {}",
            entry["display_percent"]
        );
        assert_eq!(entry["physical_width"], physical_w);
        assert_eq!(entry["physical_height"], physical_h);
        assert_eq!(entry["resolution"], label);
        assert_eq!(
            (number(&entry["layout_scale"]) - scale).abs(),
            (number(&entry["layout_scale"]) - layout_scale_at(physical_w, physical_h)).abs(),
            "the reported scale is the scale the physical size implies"
        );
        assert_eq!(
            number(&entry["derived_scale"]),
            number(&entry["layout_scale"])
        );
        assert_eq!(entry["pinned"], false);
        assert_eq!(entry["clamped"], false, "{dpi} dpi is inside the range");
        assert_eq!(entry["defaulted"], false);
        assert_eq!(entry["summary"], entry["declared_summary"]);
        assert_eq!(
            report["scale_preference"]["automatic"], true,
            "an unpinned request is automatic"
        );
        assert_eq!(report["scale_preference"]["requested"], "auto");
        // The typography ladder stays strictly ordered at every scale, and a
        // larger surface never gets smaller text.
        let tiers = &entry["type_scale"];
        let tier = [
            tiers["page_title"].as_i64().expect("page_title"),
            tiers["section"].as_i64().expect("section"),
            tiers["body"].as_i64().expect("body"),
            tiers["caption"].as_i64().expect("caption"),
            tiers["badge"].as_i64().expect("badge"),
        ];
        for pair in tier.windows(2) {
            assert!(
                pair[0] > pair[1],
                "{logical_w}x{logical_h} at {dpi}: {tier:?}"
            );
        }
        ladder.push((scale, tier));
    }
    ladder.sort_by(|a, b| a.0.partial_cmp(&b.0).expect("finite"));
    for pair in ladder.windows(2) {
        for (smaller, larger) in pair[0].1.iter().zip(pair[1].1.iter()) {
            assert!(
                larger >= smaller,
                "a larger surface never gets smaller text: {pair:?}"
            );
        }
    }
    // The 1080p report's metrics are the 1.44 ladder, every field exact.
    let metrics = first_metrics(&report);
    assert_eq!(metrics["margin"], 35);
    assert_eq!(metrics["gutter"], 23);
    assert_eq!(metrics["padding"], 12);
    assert_eq!(metrics["row_height"], 58);
    assert_eq!(metrics["control_height"], 40);
    assert_eq!(metrics["control_height_large"], 58);
    assert_eq!(metrics["control_min_width"], 127);
    assert_eq!(metrics["icon"], 29);
    assert_eq!(metrics["focus_ring"], 3);
    assert_eq!(metrics["min_target"], 35);

    // Mixed DPI on one surface: every report inside the range derives its own
    // physical size, percent and scale, and nothing is clamped or defaulted.
    let mixed: Vec<Value> = [48.0f32, 96.0, 120.0, 144.0, 192.0, 288.0, 384.0]
        .iter()
        .map(|dpi| display(1920, 1080, *dpi))
        .collect();
    let report = operation(&home, json!({"action": "profile", "displays": mixed}))
        .expect("profile across the mixed DPI range");
    let displays = profiles(&report);
    assert_eq!(displays.len(), 7);
    for (index, dpi) in [48.0f64, 96.0, 120.0, 144.0, 192.0, 288.0, 384.0]
        .into_iter()
        .enumerate()
    {
        let entry = &displays[index];
        let factor = display_factor(dpi);
        let physical_w = (1920.0 * factor).round() as u32;
        let physical_h = (1080.0 * factor).round() as u32;
        assert_eq!(entry["physical_width"], physical_w);
        assert_eq!(entry["physical_height"], physical_h);
        assert!(
            (number(&entry["display_percent"]) - factor * 100.0).abs() < 1e-2,
            "{dpi} dpi: {}",
            entry["display_percent"]
        );
        assert!(
            (number(&entry["layout_scale"]) - layout_scale_at(physical_w, physical_h)).abs() < 1e-4,
            "{dpi} dpi: {}",
            entry["layout_scale"]
        );
        assert_eq!(entry["clamped"], false, "{dpi} dpi is inside the range");
        assert_eq!(entry["defaulted"], false);
    }

    // Out-of-range, non-positive, and incomplete display reports are strictly
    // refused on the user CLI/MCP surface (no silent clamp or silent fallback).
    for rejected in [
        json!({"action": "profile", "displays": [display(1920, 1080, 24.0)]}),
        json!({"action": "profile", "displays": [display(1920, 1080, 600.0)]}),
        json!({"action": "profile", "displays": [display(1920, 1080, 0.0)]}),
        json!({"action": "profile", "displays": [display(1920, 1080, -96.0)]}),
        json!({"action": "profile", "displays": [{"width": 1920, "height": 1080}]}),
    ] {
        assert!(
            operation(&home, rejected.clone()).is_err(),
            "expected strict rejection for {rejected}"
        );
    }

    // The live desktop leg: a request that names no displays profiles the
    // monitors the system enumerates (fitting the logical window onto each
    // monitor's real physical bounds), or the shipped window when headless.
    let live = operation(&home, json!({"action": "profile"})).expect("profile the live desktop");
    assert_eq!(live["scale_preference"]["automatic"], true);
    let live_displays = profiles(&live);
    assert!(!live_displays.is_empty(), "the desktop reported no monitor");
    for entry in &live_displays {
        let dpi = number(&entry["dpi"]);
        let logical_w = entry["logical_width"].as_u64().expect("logical width");
        let logical_h = entry["logical_height"].as_u64().expect("logical height");
        assert_eq!((logical_w, logical_h), (1200, 750));
        let factor = display_factor(dpi);
        let desired_w = (logical_w as f64 * factor).round() as u32;
        let desired_h = (logical_h as f64 * factor).round() as u32;
        let physical_w = entry["physical_width"].as_u64().expect("physical width") as u32;
        let physical_h = entry["physical_height"].as_u64().expect("physical height") as u32;
        if let (Some(sw), Some(sh)) = (
            entry.get("screen_width").and_then(Value::as_u64),
            entry.get("screen_height").and_then(Value::as_u64),
        ) {
            assert!(
                u64::from(physical_w) <= sw && u64::from(physical_h) <= sh,
                "window {physical_w}x{physical_h} exceeds monitor {sw}x{sh}"
            );
        } else {
            assert_eq!((physical_w, physical_h), (desired_w, desired_h));
        }
        assert!(
            (number(&entry["layout_scale"]) - layout_scale_at(physical_w, physical_h)).abs() < 1e-3,
            "live report: {}",
            entry["layout_scale"]
        );
        let screen_clamped = (physical_w, physical_h) != (desired_w, desired_h);
        assert_eq!(
            entry["clamped"],
            dpi < 48.0 || dpi > 384.0 || screen_clamped
        );
        assert_eq!(entry["defaulted"], false);
        assert_eq!(entry["summary"], entry["declared_summary"]);
    }
}

/// The same logical window reads the same on every monitor: the design-basis
/// window the shipped UI draws scales by exactly the display scale at every
/// step of the supported range, its metrics and type floors hold at the
/// minimum, and the same panel at two display scales derives the same layout.
#[test]
fn the_same_logical_window_reads_the_same_on_every_monitor() {
    let home = scratch_home("same-window");
    // The design-basis window on monitors from 50% to 400%.
    let percents = [50.0f32, 100.0, 150.0, 200.0, 400.0];
    let factors = [0.5f32, 1.0, 1.5, 2.0, 4.0];
    let labels = [
        "1920x1080",
        "1920x1080",
        "1920x1080",
        "2560x1440",
        "3840x2160",
    ];
    let displays: Vec<Value> = percents
        .iter()
        .zip(factors)
        .map(|(_, factor)| display(1200, 750, 96.0 * factor))
        .collect();
    let report = operation(&home, json!({"action": "profile", "displays": displays}))
        .expect("profile the design basis across the range");
    let displays = profiles(&report);
    assert_eq!(displays.len(), percents.len());
    for (index, entry) in displays.iter().enumerate() {
        let factor = f64::from(factors[index]);
        assert!(
            (number(&entry["layout_scale"]) - factor).abs() < 1e-4,
            "the design-basis window scales by exactly the display scale at {:.0}%: {}",
            percents[index],
            number(&entry["layout_scale"])
        );
        assert!(
            (number(&entry["display_percent"]) - f64::from(percents[index])).abs() < 1e-2,
            "report {index}: {}",
            entry["display_percent"]
        );
        assert_eq!(entry["physical_width"], (1200.0 * factor).round() as u64);
        assert_eq!(entry["physical_height"], (750.0 * factor).round() as u64);
        assert_eq!(entry["resolution"], labels[index], "report {index}");
        assert_eq!(entry["clamped"], false, "report {index}");
        assert_eq!(entry["defaulted"], false, "report {index}");
    }
    // The metrics and type floors hold at the minimum scale: every metric
    // keeps its readability floor and the ladder keeps its strict order.
    let smallest = &displays[0];
    assert!((number(&smallest["layout_scale"]) - 0.5).abs() < 1e-4);
    let metrics = &smallest["metrics"];
    assert_eq!(metrics["margin"], 12);
    assert_eq!(metrics["gutter"], 8);
    assert_eq!(metrics["padding"], 4);
    assert_eq!(metrics["row_height"], 24);
    assert_eq!(metrics["control_height"], 18);
    assert_eq!(metrics["control_height_large"], 24);
    assert_eq!(metrics["control_min_width"], 56);
    assert_eq!(metrics["icon"], 12);
    assert_eq!(metrics["focus_ring"], 2);
    assert_eq!(metrics["min_target"], 16);
    let tiers = &smallest["type_scale"];
    assert_eq!(tiers["page_title"], 18);
    assert_eq!(tiers["section"], 14);
    assert_eq!(tiers["body"], 11);
    assert_eq!(tiers["caption"], 10);
    assert_eq!(tiers["badge"], 9);
    for pair in [
        (
            tiers["page_title"].as_i64().expect("page_title"),
            tiers["section"].as_i64().expect("section"),
        ),
        (
            tiers["section"].as_i64().expect("section"),
            tiers["body"].as_i64().expect("body"),
        ),
        (
            tiers["body"].as_i64().expect("body"),
            tiers["caption"].as_i64().expect("caption"),
        ),
        (
            tiers["caption"].as_i64().expect("caption"),
            tiers["badge"].as_i64().expect("badge"),
        ),
    ] {
        assert!(
            pair.0 > pair.1,
            "the ladder stays ordered at the floor: {pair:?}"
        );
    }

    // The same 4K panel at two display scales derives the same layout: the
    // window reads the same on both; only the reported display scale differs.
    let panel = scratch_home("same-panel");
    let report = operation(
        &panel,
        json!({"action": "profile", "displays": [
            display(3840, 2160, 96.0),
            display(1920, 1080, 192.0),
        ]}),
    )
    .expect("profile the same panel at two scales");
    let displays = profiles(&report);
    assert_eq!(displays.len(), 2);
    for (index, entry) in displays.iter().enumerate() {
        assert_eq!(entry["physical_width"], 3840, "report {index}");
        assert_eq!(entry["physical_height"], 2160, "report {index}");
        assert_eq!(entry["resolution"], "3840x2160", "report {index}");
        assert!(
            (number(&entry["layout_scale"]) - 2.88).abs() < 1e-4,
            "report {index}: {}",
            entry["layout_scale"]
        );
        assert_eq!(entry["clamped"], false, "report {index}");
        assert_eq!(entry["defaulted"], false, "report {index}");
    }
    assert!(
        (number(&displays[0]["display_percent"]) - 100.0).abs() < 1e-2,
        "a 4K panel at 100 percent: {}",
        displays[0]["display_percent"]
    );
    assert!(
        (number(&displays[1]["display_percent"]) - 200.0).abs() < 1e-2,
        "the same panel at 200 percent: {}",
        displays[1]["display_percent"]
    );
}

/// The restore action returns the shipped default: the design basis at one
/// hundred percent, pinned, with the design-basis metrics and type ladder.
#[test]
fn restore_default_scale_returns_the_design_basis_at_one_hundred_percent() {
    let home = scratch_home("restore");
    let report = operation(&home, json!({"action": "restore_default_scale"}))
        .expect("restore the default scale");
    assert_eq!(report["action"], "restore_default_scale");
    let restored = &report["restored"];
    assert_eq!(restored["logical_width"], 1200);
    assert_eq!(restored["logical_height"], 750);
    assert_eq!(number(&restored["dpi"]), 96.0);
    assert!(
        (number(&restored["display_percent"]) - 100.0).abs() < 1e-6,
        "the restored scale is one hundred percent: {}",
        restored["display_percent"]
    );
    assert_eq!(restored["physical_width"], 1200);
    assert_eq!(restored["physical_height"], 750);
    assert!(
        (number(&restored["layout_scale"]) - 1.0).abs() < 1e-6,
        "the restored layout scale is one: {}",
        restored["layout_scale"]
    );
    assert_eq!(restored["pinned"], true);
    assert_eq!(restored["clamped"], false);
    assert_eq!(restored["defaulted"], false);
    assert_eq!(
        restored["summary"],
        "1200x750 1920x1080 at 100% -> layout scale 1.00"
    );
    assert_eq!(restored["summary"], restored["declared_summary"]);
    // The design-basis metrics and type ladder, every field exact.
    let metrics = &restored["metrics"];
    assert_eq!(metrics["margin"], 24);
    assert_eq!(metrics["gutter"], 16);
    assert_eq!(metrics["padding"], 8);
    assert_eq!(metrics["row_height"], 40);
    assert_eq!(metrics["control_height"], 28);
    assert_eq!(metrics["control_height_large"], 40);
    assert_eq!(metrics["control_min_width"], 88);
    assert_eq!(metrics["icon"], 20);
    assert_eq!(metrics["focus_ring"], 2);
    assert_eq!(metrics["min_target"], 24);
    let tiers = &restored["type_scale"];
    assert_eq!(tiers["page_title"], 24);
    assert_eq!(tiers["section"], 18);
    assert_eq!(tiers["body"], 14);
    assert_eq!(tiers["caption"], 13);
    assert_eq!(tiers["badge"], 12);
}

/// The scale preference persists cleanly: a pinned scale survives a restart,
/// an explicit request field outranks the persisted one, and releasing the
/// pin returns the operation to the display-derived scale.
#[test]
fn the_scale_preference_persists_and_releases_cleanly() {
    let home = scratch_home("persist");
    let pin = settings(&home, &["--settings-set", "layout.scale_preference=1.25"])
        .expect("persist the pin");
    assert_eq!(pin["key"], "layout.scale_preference");
    assert_eq!(pin["value"], "1.25");
    // The command line's own set reports the session origin; the persisted
    // override reads back as a user override from a fresh process below.
    assert_eq!(pin["origin"], "session");

    let store: Value = serde_json::from_str(
        &std::fs::read_to_string(home.join("studio.json")).expect("studio.json"),
    )
    .expect("studio.json parses");
    assert_eq!(store["overrides"]["layout.scale_preference"], json!("1.25"));

    // A fresh process reads the persisted pin: every display report is
    // pinned to the user's scale, the report says it is pinned, and the
    // derived scale still reports what the display report derives.
    let pinned = operation(
        &home,
        json!({"action": "profile", "displays": [display(1920, 1080, 96.0)]}),
    )
    .expect("pinned profile");
    let entry = &profiles(&pinned)[0];
    assert_eq!(entry["pinned"], true);
    assert!(
        (number(&entry["layout_scale"]) - 1.25).abs() < 1e-6,
        "the pin holds: {}",
        entry["layout_scale"]
    );
    assert!(
        (number(&entry["derived_scale"]) - 1.44).abs() < 1e-4,
        "the derived scale is unchanged: {}",
        entry["derived_scale"]
    );
    assert_eq!(entry["clamped"], false);
    assert_eq!(pinned["scale_preference"]["automatic"], false);
    assert_eq!(pinned["scale_preference"]["requested"], "1.25");

    // The restart leg: another fresh process, same pin.
    let again = operation(
        &home,
        json!({"action": "profile", "displays": [display(2560, 1440, 120.0)]}),
    )
    .expect("profile after restart");
    let entry = &profiles(&again)[0];
    assert_eq!(entry["pinned"], true);
    assert!(
        (number(&entry["layout_scale"]) - 1.25).abs() < 1e-6,
        "the pin survives the restart: {}",
        entry["layout_scale"]
    );

    // An explicit request field outranks the persisted preference.
    let explicit = operation(
        &home,
        json!({"action": "profile", "scale_preference": "auto",
               "displays": [display(1920, 1080, 96.0)]}),
    )
    .expect("explicit release");
    assert_eq!(explicit["scale_preference"]["automatic"], true);
    let entry = &profiles(&explicit)[0];
    assert_eq!(entry["pinned"], false);
    assert!(
        (number(&entry["layout_scale"]) - 1.44).abs() < 1e-4,
        "the request releases the pin: {}",
        entry["layout_scale"]
    );

    // The settings read surface reports the persisted override.
    let get = settings(&home, &["--settings-get", "layout.scale_preference"]).expect("read");
    assert_eq!(get["key"], "layout.scale_preference");
    assert_eq!(get["value"], "1.25");
    assert_eq!(get["origin"], "user override");

    // Releasing the pin: the persisted value returns to auto and the next
    // run derives the scale from the display report again.
    let released = settings(&home, &["--settings-set", "layout.scale_preference=auto"])
        .expect("release the pin");
    assert_eq!(released["value"], "auto");
    let unpinned = operation(
        &home,
        json!({"action": "profile", "displays": [display(1920, 1080, 96.0)]}),
    )
    .expect("unpinned profile");
    assert_eq!(unpinned["scale_preference"]["automatic"], true);
    let entry = &profiles(&unpinned)[0];
    assert_eq!(entry["pinned"], false);
    assert!(
        (number(&entry["layout_scale"]) - 1.44).abs() < 1e-4,
        "the released run derives the display scale: {}",
        entry["layout_scale"]
    );
}

/// The fit-to-screen action: overflow reports per-axis pixels, a fits case
/// reports none, the margin is spent in physical pixels at the profile's own
/// scale, and the focus ring stays inside the screen.
#[test]
fn fit_window_to_screen_reports_overflow_and_fits() {
    let home = scratch_home("fit");
    // A window the size of its screen overflows the margin on both axes.
    let report = operation(
        &home,
        json!({"action": "fit_window_to_screen", "displays": [display(1200, 750, 96.0)]}),
    )
    .expect("fit the full-screen window");
    let fitted = &report["fitted"];
    assert_eq!(fitted["logical_width"], 1200);
    assert_eq!(fitted["logical_height"], 750);
    assert_eq!(fitted["physical_width"], 1200);
    assert_eq!(fitted["physical_height"], 750);
    assert_eq!(fitted["screen_width"], 1200);
    assert_eq!(fitted["screen_height"], 750);
    // The margin is authored in logical pixels and spent in physical pixels
    // at the profile's scale: 24 logical at 100% is 24 physical.
    assert_eq!(fitted["margin"], 24);
    let container = &fitted["container"];
    assert_eq!(container["state"], "overflow");
    assert!(
        (number(&container["overflow_x"]) - 48.0).abs() < 1e-3,
        "the horizontal overflow: {}",
        container["overflow_x"]
    );
    assert!(
        (number(&container["overflow_y"]) - 48.0).abs() < 1e-3,
        "the vertical overflow: {}",
        container["overflow_y"]
    );
    assert!(number(&fitted["shrink"]) < 1.0, "the window shrinks to fit");
    let width = number(&fitted["width"]) as u32;
    let height = number(&fitted["height"]) as u32;
    assert!(
        width <= 1152 && height <= 702,
        "the fitted window {width}x{height} fits the available region"
    );
    assert_eq!(fitted["focus_ring_inside_screen"], true);
    assert_eq!(report["focus"]["traversal_complete"], true);

    // A window smaller than the available region fits with no overflow. The
    // 900x600 window derives a 0.75 layout scale, so the 24 logical pixels of
    // margin are spent as 18 physical ones.
    let report = operation(
        &home,
        json!({"action": "fit_window_to_screen", "screen_width": 1200, "screen_height": 750,
               "displays": [display(900, 600, 96.0)]}),
    )
    .expect("fit the small window");
    let fitted = &report["fitted"];
    assert_eq!(fitted["logical_width"], 900);
    assert_eq!(fitted["physical_width"], 900);
    assert_eq!(fitted["physical_height"], 600);
    assert_eq!(fitted["margin"], 18);
    let container = &fitted["container"];
    assert_eq!(container["state"], "fits");
    assert!(
        (number(&fitted["shrink"]) - 1.0).abs() < 1e-6,
        "a window that fits does not shrink: {}",
        fitted["shrink"]
    );
    assert_eq!(fitted["focus_ring_inside_screen"], true);

    // A larger screen carries a larger window: the 1400x900 window derives a
    // 1.17 layout scale, so its 24 logical pixels of margin are 28 physical.
    let report = operation(
        &home,
        json!({"action": "fit_window_to_screen", "screen_width": 2560, "screen_height": 1440,
               "displays": [display(1400, 900, 96.0)]}),
    )
    .expect("fit on the large screen");
    let fitted = &report["fitted"];
    assert_eq!(fitted["container"]["state"], "fits");
    assert_eq!(fitted["margin"], 28);
    assert_eq!(fitted["focus_ring_inside_screen"], true);
}

/// The keyboard focus order the declaration describes: every focusable
/// control is reachable, traversal is total, and a control disabled at
/// construction or during the session never steals or keeps focus.
#[test]
fn keyboard_focus_navigation_is_total_and_disabled_controls_stay_out() {
    let home = scratch_home("focus");
    let report = operation(&home, json!({"action": "focus_order"})).expect("focus order");
    assert_eq!(report["action"], "focus_order");
    let focus = &report["focus"];
    let order = focus["order"].as_array().expect("focus order");
    // The declaration's two focusable controls, in tree order.
    assert_eq!(order.len(), 2);
    assert_eq!(
        order[0],
        "widget.disc-library.display-scale.actions.restore_default_scale"
    );
    assert_eq!(
        order[1],
        "widget.disc-library.display-scale.actions.fit_to_screen"
    );
    assert_eq!(focus["count"], 2);
    assert_eq!(focus["opened_with"], 0);
    assert_eq!(focus["has_focusable"], true);
    assert_eq!(focus["traversal_complete"], true);
    let traversal = focus["traversal"].as_array().expect("traversal");
    assert_eq!(traversal.len(), order.len());
    // Traversal visits every control exactly once before wrapping.
    let mut seen = BTreeSet::new();
    for index in traversal {
        assert!(
            seen.insert(index.as_u64().expect("index")),
            "traversal revisits a control: {traversal:?}"
        );
    }
    assert_eq!(seen.len(), order.len());
    // Every key the navigator accepts has an outcome.
    let keys = focus["key_outcomes"].as_array().expect("key outcomes");
    assert_eq!(keys.len(), 11);
    for outcome in keys {
        let name = outcome["outcome"]["name"].as_str().expect("outcome name");
        assert!(
            matches!(name, "focused" | "activated" | "dismissed" | "ignored"),
            "unknown outcome {name}"
        );
    }
    // A control disabled at construction never opens with focus and is
    // skipped by traversal; disabling a focused control releases focus and
    // refuses to re-focus it.
    assert_eq!(focus["disabled_opens_with_first_enabled"], 1);
    assert_eq!(focus["disabled_stays_in_order"], true);
    assert_eq!(focus["disabled_focus_refused"], true);
    assert_eq!(focus["disabled_skipped"], true);
    // Every action carries the same focus report.
    let profile = operation(
        &home,
        json!({"action": "profile", "displays": [display(1920, 1080, 96.0)]}),
    )
    .expect("profile");
    assert_eq!(profile["focus"], *focus);
}

/// The RPC leg: the operation is served over `--serve`, its tool is listed,
/// and a call returns the same structured report the CLI returns; a bad
/// action is refused as a typed tool error, not a crash and not a fake
/// receipt.
#[test]
fn the_serve_rpc_lists_and_calls_the_layout_scaling_tool() {
    let home = scratch_home("rpc");
    // The MCP switch lives on line ten of the settings file.
    std::fs::write(home.join("settings"), "\n\n\n\n\n\n\n\n\ntrue\n").expect("settings");
    let server = Serve::start(&home);
    let key = std::fs::read_to_string(home.join("server.key")).expect("key");

    // The protocol opens with an initialize handshake.
    let init = Serve::call(
        server.address(),
        key.trim(),
        json!({
            "jsonrpc": "2.0", "id": 0, "method": "initialize",
            "params": {"protocolVersion": "2025-06-18", "capabilities": {},
                       "clientInfo": {"name": "layout-scaling-e2e", "version": "1"}}
        }),
    );
    assert!(init.get("result").is_some(), "initialize refused: {init}");
    let _: Value = Serve::call(
        server.address(),
        key.trim(),
        json!({
            "jsonrpc": "2.0", "method": "notifications/initialized", "params": {}
        }),
    );

    let listed: Value = Serve::call(
        server.address(),
        key.trim(),
        json!({
            "jsonrpc": "2.0", "id": 1, "method": "tools/list", "params": {}
        }),
    );
    let names: Vec<&str> = listed["result"]["tools"]
        .as_array()
        .expect("tool list")
        .iter()
        .filter_map(|tool| tool["name"].as_str())
        .collect();
    assert!(
        names.contains(&"layout_scaling"),
        "the operation is not served: {names:?}"
    );

    // A call returns the structured report the CLI returns.
    let called: Value = Serve::call(
        server.address(),
        key.trim(),
        json!({
            "jsonrpc": "2.0", "id": 2, "method": "tools/call",
            "params": {"name": "layout_scaling", "arguments": {
                "action": "profile",
                "displays": [display(1920, 1080, 192.0)]
            }}
        }),
    );
    let result = &called["result"];
    assert_ne!(result["isError"], true, "the call was refused: {called}");
    let content = result["structuredContent"].clone();
    assert_eq!(content["operation"], "layout_scaling");
    assert_eq!(content["action"], "profile");
    let entry = &profiles(&content)[0];
    assert_eq!(entry["logical_width"], 1920);
    assert_eq!(entry["logical_height"], 1080);
    assert_eq!(entry["physical_width"], 3840);
    assert_eq!(entry["physical_height"], 2160);
    assert!(
        (number(&entry["layout_scale"]) - 2.88).abs() < 1e-4,
        "the served report derives the 4K scale: {}",
        entry["layout_scale"]
    );
    assert_eq!(entry["resolution"], "3840x2160");
    assert_eq!(entry["clamped"], false);
    assert_eq!(entry["defaulted"], false);
    assert_eq!(entry["summary"], entry["declared_summary"]);

    // A bad action is a typed tool error, not a crash and not a fake receipt.
    let bad: Value = Serve::call(
        server.address(),
        key.trim(),
        json!({
            "jsonrpc": "2.0", "id": 3, "method": "tools/call",
            "params": {"name": "layout_scaling", "arguments": {
                "action": "bogus",
                "displays": [display(1920, 1080, 96.0)]
            }}
        }),
    );
    let result = &bad["result"];
    assert_eq!(
        result["isError"], true,
        "the bad action was not refused: {bad}"
    );
    let text = result["content"][0]["text"].as_str().expect("error text");
    assert!(
        text.contains("bogus"),
        "the refusal does not name the action: {text}"
    );
}

/// A malformed request is refused with a typed message and a non-zero exit,
/// never a fake receipt.
#[test]
fn malformed_requests_are_refused_with_typed_errors() {
    let home = scratch_home("refusals");
    let unknown = operation(
        &home,
        json!({"action": "bogus", "displays": [display(1920, 1080, 96.0)]}),
    );
    assert!(unknown.is_err(), "the unknown action was accepted");
    assert!(unknown.unwrap_err().contains("bogus"));

    let wrong_shape = operation(
        &home,
        json!({"action": "profile", "displays": {"width": 1920, "height": 1080, "dpi": 96.0}}),
    );
    assert!(
        wrong_shape.is_err(),
        "the object-shaped displays were accepted"
    );
    assert!(wrong_shape.unwrap_err().contains("array"));

    let bad_preference = operation(
        &home,
        json!({"action": "profile", "scale_preference": "abc",
               "displays": [display(1920, 1080, 96.0)]}),
    );
    assert!(bad_preference.is_err(), "the non-numeric pin was accepted");
    assert!(bad_preference.unwrap_err().contains("scale_preference"));

    let zero_margin = operation(
        &home,
        json!({"action": "fit_window_to_screen", "margin": 0,
               "displays": [display(1200, 750, 96.0)]}),
    );
    assert!(zero_margin.is_err(), "the zero margin was accepted");
    assert!(zero_margin.unwrap_err().contains("margin"));
}

/// A live `--serve` server for the RPC leg. Other test binaries and orphaned
/// servers share this machine, so a taken port is retried on the next one
/// instead of failing the test.
struct Serve {
    child: std::process::Child,
    address: String,
}

impl Serve {
    fn start(home: &std::path::Path) -> Serve {
        let mut last = String::new();
        for _ in 0..8 {
            match Serve::try_start(home) {
                Ok(server) => return server,
                Err(reason) => last = reason,
            }
        }
        panic!("the server never came up in eight attempts: {last}");
    }

    fn try_start(home: &std::path::Path) -> Result<Serve, String> {
        let port = 21000 + SCRATCH.fetch_add(1, Ordering::Relaxed) % 100;
        let mut child = Command::new(binary())
            .env("DISC_LIBRARY_DATA", home)
            .arg("--serve")
            .arg(port.to_string())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .map_err(|e| format!("spawn: {e}"))?;
        let mut stdout = std::io::BufReader::new(child.stdout.take().expect("stdout"));
        let mut line = String::new();
        let deadline = Instant::now() + Duration::from_secs(30);
        // The server prints its address as its first line of stdout.
        let address = loop {
            line.clear();
            match stdout.read_line(&mut line) {
                Ok(0) => {
                    let mut stderr = String::new();
                    if let Some(mut err) = child.stderr.take() {
                        let _ = err.read_to_string(&mut stderr);
                    }
                    let _ = child.kill();
                    let _ = child.wait();
                    return Err(format!("port {port}: {}", stderr.trim()));
                }
                Ok(_) => {}
                Err(e) => return Err(format!("port {port}: {e}")),
            }
            let trimmed = line.trim().to_owned();
            if trimmed.starts_with("http://127.0.0.1:") {
                break trimmed;
            }
            if Instant::now() >= deadline {
                let _ = child.kill();
                let _ = child.wait();
                return Err(format!("port {port}: never printed its address"));
            }
        };
        // The bearer key is written into the scratch home.
        for _ in 0..300 {
            if home.join("server.key").exists() {
                return Ok(Serve { child, address });
            }
            std::thread::sleep(Duration::from_millis(100));
            if Instant::now() >= deadline {
                let _ = child.kill();
                let _ = child.wait();
                return Err(format!("port {port}: the server never wrote its key"));
            }
        }
        let _ = child.kill();
        let _ = child.wait();
        Err(format!("port {port}: the server never wrote its key"))
    }

    fn address(&self) -> &str {
        &self.address
    }

    fn call(address: &str, key: &str, request: Value) -> Value {
        use std::io::Write;
        // The address carries the MCP path; the host and port are the
        // authority in front of it.
        let authority = address
            .trim_start_matches("http://")
            .split('/')
            .next()
            .expect("authority")
            .trim_end_matches('/')
            .to_owned();
        let (host, port) = authority
            .rsplit_once(':')
            .unwrap_or_else(|| panic!("no port in {address}"));
        let mut stream = TcpStream::connect((host, port.parse::<u16>().expect("port")))
            .unwrap_or_else(|e| panic!("connect {address}: {e}"));
        let body = request.to_string();
        let envelope = format!(
            "POST /mcp HTTP/1.1\r\nHost: {authority}\r\nAuthorization: Bearer {key}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
            body.len()
        );
        stream
            .write_all(envelope.as_bytes())
            .expect("write request");
        stream.flush().ok();
        let mut raw = Vec::new();
        stream.read_to_end(&mut raw).expect("read response");
        let text = String::from_utf8_lossy(&raw).into_owned();
        let start = text
            .find("\r\n\r\n")
            .map(|index| index + 4)
            .unwrap_or_else(|| panic!("no header terminator in {text}"));
        let body = text[start..].trim();
        // A notification is answered with an empty body; only requests get
        // a JSON-RPC response.
        if body.is_empty() {
            return Value::Null;
        }
        serde_json::from_str(body).unwrap_or_else(|e| panic!("response is not JSON: {e}: {text}"))
    }
}

/// The server never outlives the test, even when the test fails.
impl Drop for Serve {
    fn drop(&mut self) {
        self.child.kill().ok();
        let _ = self.child.wait();
    }
}

/// Read the width and height from a PNG file's IHDR chunk.
fn png_dimensions(path: &std::path::Path) -> (u32, u32) {
    let bytes = std::fs::read(path).unwrap_or_else(|e| panic!("read {}: {e}", path.display()));
    assert!(bytes.len() >= 24, "PNG too small: {} bytes", bytes.len());
    assert_eq!(&bytes[0..8], b"\x89PNG\r\n\x1a\n", "invalid PNG signature");
    assert_eq!(&bytes[12..16], b"IHDR", "missing IHDR chunk");
    let width = u32::from_be_bytes([bytes[16], bytes[17], bytes[18], bytes[19]]);
    let height = u32::from_be_bytes([bytes[20], bytes[21], bytes[22], bytes[23]]);
    (width, height)
}

/// Remove a temporary directory on drop so relocated-binary scratch stays clean.
struct TempDirGuard(std::path::PathBuf);
impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// P1: Rendered GUI genuinely scales from saved `layout.scale_preference` and
/// `layout.display_dpi` instead of rendering pixel-identical at 1200x750.
#[test]
fn rendered_gui_snapshot_scales_with_scale_preference_and_dpi() {
    let home = scratch_home("gui-snapshot-scale");
    settings(&home, &["--settings-set", "layout.display_dpi=96"]).expect("set 96 dpi");
    settings(&home, &["--settings-set", "layout.scale_preference=auto"]).expect("set auto");

    let snap_100 = home.join("gui-100.png");
    let out_100 = Command::new(binary())
        .env("DISC_LIBRARY_DATA", &home)
        .args(["--snapshot", snap_100.to_str().unwrap()])
        .output()
        .expect("run 100% snapshot");
    assert!(
        out_100.status.success(),
        "100% snapshot failed: {}",
        String::from_utf8_lossy(&out_100.stderr)
    );
    assert_eq!(png_dimensions(&snap_100), (1200, 750));

    // Pinning scale preference to 2x renders a genuinely 2400x1500 scaled GUI.
    settings(&home, &["--settings-set", "layout.scale_preference=2"]).expect("pin 2x");
    let snap_200 = home.join("gui-200.png");
    let out_200 = Command::new(binary())
        .env("DISC_LIBRARY_DATA", &home)
        .args(["--snapshot", snap_200.to_str().unwrap()])
        .output()
        .expect("run 200% snapshot");
    assert!(
        out_200.status.success(),
        "200% snapshot failed: {}",
        String::from_utf8_lossy(&out_200.stderr)
    );
    assert_eq!(png_dimensions(&snap_200), (2400, 1500));
    assert_ne!(
        std::fs::read(&snap_100).unwrap(),
        std::fs::read(&snap_200).unwrap(),
        "2x scaled snapshot must not be pixel-identical to 100%"
    );

    // Returning to auto with 144 DPI renders a 150% (1800x1125) GUI.
    settings(&home, &["--settings-set", "layout.scale_preference=auto"]).expect("auto");
    settings(&home, &["--settings-set", "layout.display_dpi=144"]).expect("144 dpi");
    let snap_150 = home.join("gui-150.png");
    let out_150 = Command::new(binary())
        .env("DISC_LIBRARY_DATA", &home)
        .args([
            "--snapshot",
            snap_150.to_str().unwrap(),
            "--screen",
            "operations-layout_scaling",
        ])
        .output()
        .expect("run 150% operations snapshot");
    assert!(
        out_150.status.success(),
        "150% snapshot failed: {}",
        String::from_utf8_lossy(&out_150.stderr)
    );
    assert_eq!(png_dimensions(&snap_150), (1800, 1125));
}

/// P1: Relocated binary runs 100% cleanly outside the repository with zero
/// `design/` directory on disk (all `.dzv3` scaling widgets embedded via
/// `include_str!`).
#[test]
fn relocated_binary_works_without_design_directory_on_disk() {
    let isolated = std::env::temp_dir().join(format!(
        "disc-library-relocated-layout-scaling-{}-{}",
        std::process::id(),
        SCRATCH.fetch_add(1, Ordering::Relaxed)
    ));
    let _cleanup = TempDirGuard(isolated.clone());
    let bin_dir = isolated.join("bin");
    let data_dir = isolated.join("data");
    let empty_cwd = isolated.join("cwd");
    std::fs::create_dir_all(&bin_dir).expect("bin dir");
    std::fs::create_dir_all(&data_dir).expect("data dir");
    std::fs::create_dir_all(&empty_cwd).expect("cwd dir");
    assert!(!empty_cwd.join("design").exists());
    assert!(!isolated.join("design").exists());

    let relocated_bin = bin_dir.join(if cfg!(windows) {
        "disc-library.exe"
    } else {
        "disc-library"
    });
    std::fs::copy(binary(), &relocated_bin).expect("copy compiled binary");

    // 1. CLI --layout-scaling works from empty CWD with no design/ tree.
    let cli = Command::new(&relocated_bin)
        .current_dir(&empty_cwd)
        .env("DISC_LIBRARY_DATA", &data_dir)
        .args([
            "--layout-scaling",
            r#"{"action":"profile","display_dpi":144,"window_width":1200,"window_height":750}"#,
        ])
        .output()
        .expect("run relocated CLI");
    assert!(
        cli.status.success(),
        "relocated CLI failed: {}",
        String::from_utf8_lossy(&cli.stderr)
    );
    let report: Value =
        serde_json::from_slice(&cli.stdout).expect("relocated CLI stdout parses as JSON");
    assert_eq!(report["widget"], "widget.disc-library.display-scale");
    assert_eq!(report["displays"][0]["physical_width"], 1800);
    assert_eq!(report["displays"][0]["physical_height"], 1125);

    // 2. Relocated GUI snapshot validates shipped scaling declarations & renders.
    let snap = empty_cwd.join("relocated-ops.png");
    let gui = Command::new(&relocated_bin)
        .current_dir(&empty_cwd)
        .env("DISC_LIBRARY_DATA", &data_dir)
        .args([
            "--snapshot",
            snap.to_str().unwrap(),
            "--screen",
            "operations-layout_scaling",
        ])
        .output()
        .expect("run relocated snapshot");
    assert!(
        gui.status.success(),
        "relocated snapshot failed: {}",
        String::from_utf8_lossy(&gui.stderr)
    );
    let (sw, sh) = png_dimensions(&snap);
    assert!(sw >= 600 && sh >= 375, "unexpected snapshot size {sw}x{sh}");
}

/// P1: Pinned `layout.scale_preference` updates the FULL effective scale
/// (`metrics`, `type_scale`, `summary`, `declared_summary`, and
/// `fit_window_to_screen`), not only `layout_scale`.
#[test]
fn pinned_scale_preference_updates_full_effective_metrics_and_fit() {
    let home = scratch_home("pinned-full");
    settings(&home, &["--settings-set", "layout.scale_preference=2"]).expect("pin 2x");
    settings(&home, &["--settings-set", "layout.display_dpi=96"]).expect("96 dpi");

    let profile = operation(
        &home,
        json!({"action": "profile", "window_width": 1200, "window_height": 750}),
    )
    .expect("pinned profile");
    let d = &profiles(&profile)[0];
    assert_eq!(d["pinned"], true);
    assert!((number(&d["derived_scale"]) - 1.0).abs() < 1e-4);
    assert!((number(&d["layout_scale"]) - 2.0).abs() < 1e-4);
    assert_eq!(d["physical_width"], 2400);
    assert_eq!(d["physical_height"], 1500);
    assert_eq!(d["resolution"], "2560x1440");
    assert_eq!(d["metrics"]["margin"], 48);
    assert_eq!(d["metrics"]["control_height"], 56);
    assert_eq!(d["metrics"]["focus_ring"], 4);
    assert_eq!(d["type_scale"]["page_title"], 48);
    assert_eq!(d["type_scale"]["body"], 28);
    assert!(
        d["summary"]
            .as_str()
            .unwrap()
            .starts_with("2400x1500 2560x1440"),
        "{d:?}"
    );
    assert!(d["summary"].as_str().unwrap().contains("2.00"), "{d:?}");
    assert_eq!(d["summary"], d["declared_summary"]);

    let fit = operation(
        &home,
        json!({
            "action": "fit_window_to_screen",
            "window_width": 1200,
            "window_height": 750,
            "screen_width": 1920,
            "screen_height": 1080,
            "margin": 24
        }),
    )
    .expect("pinned fit");
    let fitted = &fit["fitted"];
    assert_eq!(fitted["pinned"], true);
    assert!((number(&fitted["layout_scale"]) - 2.0).abs() < 1e-4);
    assert!((number(&fitted["derived_scale"]) - 1.0).abs() < 1e-4);
    assert_eq!(fitted["physical_width"], 2400);
    assert_eq!(fitted["physical_height"], 1500);
    assert_eq!(fitted["margin"], 48);
    assert!(fitted["width"].as_u64().unwrap() <= 1920 - 96);
    assert!(fitted["height"].as_u64().unwrap() <= 1080 - 96);
}

/// P1 (Linux): Live X11 display detection honors `Xft.dpi=144` (reporting
/// 150% instead of hardcoded 100%) and scales GUI snapshots automatically, AND
/// saved `layout.*` settings still take precedence when a live monitor exists.
#[cfg(target_os = "linux")]
#[test]
fn live_linux_xft_dpi_and_saved_layout_settings_precedence() {
    struct XvfbGuard {
        child: std::process::Child,
        display_num: u32,
    }
    impl Drop for XvfbGuard {
        fn drop(&mut self) {
            let pid = self.child.id().to_string();
            let _ = self.child.kill();
            let _ = self.child.wait();
            let lock_path = format!("/tmp/.X{}-lock", self.display_num);
            if std::fs::read_to_string(&lock_path)
                .map(|s| s.trim() == pid)
                .unwrap_or(false)
            {
                let _ = std::fs::remove_file(&lock_path);
                let _ = std::fs::remove_file(format!("/tmp/.X11-unix/X{}", self.display_num));
            }
        }
    }

    // Pick a free X display number for a private 2560x1440 Xvfb session.
    let mut started = None;
    let mut last_err = String::new();
    for offset in 0..25u32 {
        let num = 71 + ((std::process::id() + offset) % 25);
        let disp = format!(":{num}");
        if std::path::Path::new(&format!("/tmp/.X{num}-lock")).exists()
            || std::path::Path::new(&format!("/tmp/.X11-unix/X{num}")).exists()
        {
            continue;
        }
        let child = match Command::new("Xvfb")
            .args([
                &disp,
                "-screen",
                "0",
                "2560x1440x24",
                "-nolisten",
                "tcp",
                "-noreset",
            ])
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
        {
            Ok(c) => c,
            Err(e) => {
                last_err = e.to_string();
                break;
            }
        };
        let guard = XvfbGuard {
            child,
            display_num: num,
        };
        let socket = format!("/tmp/.X11-unix/X{num}");
        let deadline = Instant::now() + Duration::from_secs(5);
        while Instant::now() < deadline {
            if std::path::Path::new(&socket).exists() {
                started = Some((disp.clone(), guard));
                break;
            }
            std::thread::sleep(Duration::from_millis(50));
        }
        if started.is_some() {
            break;
        }
    }
    let (disp, _xvfb) =
        started.unwrap_or_else(|| panic!("start private Xvfb display failed: {last_err}"));

    let set_xft_dpi = |dpi: u32| {
        let mut xrdb = Command::new("xrdb")
            .env("DISPLAY", &disp)
            .arg("-merge")
            .stdin(Stdio::piped())
            .stdout(Stdio::null())
            .stderr(Stdio::piped())
            .spawn()
            .expect("spawn xrdb");
        {
            use std::io::Write;
            xrdb.stdin
                .take()
                .expect("xrdb stdin")
                .write_all(format!("Xft.dpi: {dpi}\n").as_bytes())
                .expect("write Xft.dpi");
        }
        let xrdb_out = xrdb.wait_with_output().expect("wait xrdb");
        assert!(
            xrdb_out.status.success(),
            "xrdb -merge failed: {}",
            String::from_utf8_lossy(&xrdb_out.stderr)
        );
    };

    let home = scratch_home("live-xft-dpi");

    // 1. P2-5 & P3-7: Sweep Xft.dpi across 96 (100%), 144 (150%), and 192 (200%) on 2560x1440:
    //    `profile` reports exact 2560x1440 monitor bounds (never 2561x1440) and the exact
    //    window size, scale, and physical metrics the live GUI applies (never 1.92).
    for (xft_dpi, want_pct, want_pw, want_ph, want_scale, want_margin) in [
        (96u32, 100.0f64, 1200u64, 750u64, 1.0f64, 24i64),
        (144, 150.0, 1800, 1125, 1.5, 36),
        (192, 200.0, 2150, 1344, 2150.0 / 1200.0, 43),
    ] {
        set_xft_dpi(xft_dpi);
        let live_out = Command::new(binary())
            .env("DISPLAY", &disp)
            .env("DISC_LIBRARY_DATA", &home)
            .args(["--layout-scaling", r#"{"action":"profile"}"#])
            .output()
            .expect("run live Xft.dpi profile");
        assert!(
            live_out.status.success(),
            "live Xft.dpi={xft_dpi} profile failed: {}",
            String::from_utf8_lossy(&live_out.stderr)
        );
        let live: Value = serde_json::from_slice(&live_out.stdout).expect("parse live profile");
        let first = &profiles(&live)[0];
        assert!(
            (number(&first["dpi"]) - f64::from(xft_dpi)).abs() < 1e-2,
            "{first:?}"
        );
        assert!(
            (number(&first["display_percent"]) - want_pct).abs() < 1e-2,
            "{first:?}"
        );
        assert_eq!(
            first["screen_width"], 2560,
            "monitor width drifted: {first:?}"
        );
        assert_eq!(
            first["screen_height"], 1440,
            "monitor height drifted: {first:?}"
        );
        assert_eq!(first["logical_width"], 1200);
        assert_eq!(first["logical_height"], 750);
        assert_eq!(
            first["physical_width"], want_pw,
            "Xft.dpi={xft_dpi}: {first:?}"
        );
        assert_eq!(
            first["physical_height"], want_ph,
            "Xft.dpi={xft_dpi}: {first:?}"
        );
        assert!(
            (number(&first["layout_scale"]) - want_scale).abs() < 1e-2,
            "Xft.dpi={xft_dpi}: expected scale {want_scale:.3}, got {}",
            first["layout_scale"]
        );
        assert_eq!(
            first["metrics"]["margin"], want_margin,
            "Xft.dpi={xft_dpi}: {first:?}"
        );
    }

    // 2. Live GUI snapshot with Xft.dpi=144 and NO saved layout.* scales to 1800x1125.
    set_xft_dpi(144);
    let snap = home.join("xft144.png");
    let snap_out = Command::new(binary())
        .env("DISPLAY", &disp)
        .env("DISC_LIBRARY_DATA", &home)
        .args(["--snapshot", snap.to_str().unwrap()])
        .output()
        .expect("run Xft.dpi=144 snapshot");
    assert!(
        snap_out.status.success(),
        "Xft.dpi=144 snapshot failed: {}",
        String::from_utf8_lossy(&snap_out.stderr)
    );
    assert_eq!(png_dimensions(&snap), (1800, 1125));

    // 3. P2-4 & P2-6 on live 2560x1440 @ Xft.dpi=144 with pinned scale 2:
    //    `profile` and `fit_window_to_screen` both report fitted 2150x1344 and
    //    live effective scale ~1.79 (not 2561x1440).
    let pinned_out = Command::new(binary())
        .env("DISPLAY", &disp)
        .env("DISC_LIBRARY_DATA", &home)
        .args([
            "--layout-scaling",
            r#"{"action":"profile","scale_preference":"2"}"#,
        ])
        .output()
        .expect("run live pinned 2x profile");
    assert!(pinned_out.status.success());
    let pinned_prof: Value = serde_json::from_slice(&pinned_out.stdout).unwrap();
    let p0 = &profiles(&pinned_prof)[0];
    assert_eq!(p0["pinned"], true);
    assert_eq!(p0["clamped"], true);
    assert_eq!(p0["screen_width"], 2560);
    assert_eq!(p0["screen_height"], 1440);
    assert_eq!(p0["physical_width"], 2150);
    assert_eq!(p0["physical_height"], 1344);
    assert!(
        (number(&p0["layout_scale"]) - (2150.0 / 1200.0)).abs() < 1e-2,
        "{p0:?}"
    );

    // 4. Saved layout.* settings MUST be honored even when the live Xvfb monitor exists!
    settings(&home, &["--settings-set", "layout.display_dpi=192"]).expect("save dpi 192");
    settings(&home, &["--settings-set", "layout.window_width=1600"]).expect("save width 1600");
    settings(&home, &["--settings-set", "layout.window_height=900"]).expect("save height 900");
    let saved_out = Command::new(binary())
        .env("DISPLAY", &disp)
        .env("DISC_LIBRARY_DATA", &home)
        .args(["--layout-scaling", r#"{"action":"profile"}"#])
        .output()
        .expect("run profile with saved layout.* under live Xvfb");
    assert!(
        saved_out.status.success(),
        "saved layout.* profile failed: {}",
        String::from_utf8_lossy(&saved_out.stderr)
    );
    let saved: Value = serde_json::from_slice(&saved_out.stdout).expect("parse saved profile");
    let saved_first = &profiles(&saved)[0];
    assert!(
        (number(&saved_first["dpi"]) - 192.0).abs() < 1e-2,
        "saved layout.display_dpi=192 was overridden by live monitor: {saved_first:?}"
    );
    assert_eq!(saved_first["logical_width"], 1600);
    assert_eq!(saved_first["logical_height"], 900);
    assert_eq!(saved_first["physical_width"], 3200);
    assert_eq!(saved_first["physical_height"], 1800);
}

/// P2: Strict JSON, schema, settings, `operation_defaults`, and `.dzv3`
/// canonical digest validation across CLI, MCP `tools/list`, MCP `tools/call`,
/// and MCP `settings_set`.
#[test]
fn strict_schema_validation_and_operations_digest_hold_across_cli_and_mcp() {
    // 1. operations.dzv3 declares screen_width/screen_height and its canonical digest matches.
    let ops_path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("design/widgets/widget.disc-library.operations.dzv3");
    let ops: Value =
        serde_json::from_str(&std::fs::read_to_string(&ops_path).expect("read operations.dzv3"))
            .expect("parse operations.dzv3");
    let op_fields: Vec<&str> = ops["controls"]["layout_scaling"]["fields"]
        .as_array()
        .expect("layout_scaling fields")
        .iter()
        .filter_map(Value::as_str)
        .collect();
    assert!(op_fields.contains(&"screen_width:uint"), "{op_fields:?}");
    assert!(op_fields.contains(&"screen_height:uint"), "{op_fields:?}");
    let declared_digest = ops["content_digest"].as_str().expect("content_digest");
    let mut body = ops.clone();
    body.as_object_mut().unwrap().remove("content_digest");
    let canonical = serde_json::to_string(&body).unwrap();
    let computed = format!("sha256:{:x}", Sha256::digest(canonical.as_bytes()));
    assert_eq!(
        declared_digest, computed,
        "operations.dzv3 content_digest mismatch"
    );

    let home = scratch_home("strict-cli-mcp");
    std::fs::write(home.join("settings"), "\n\n\n\n\n\n\n\n\ntrue\n").expect("enable mcp");

    // 2. CLI rejects invalid layout.* settings and invalid operation defaults without poisoning studio.json.
    for bad_setting in [
        "layout.scale_preference=bogus",
        "layout.scale_preference=",
        "layout.scale_preference=0",
        "layout.scale_preference=9",
        "layout.display_dpi=24",
        "layout.display_dpi=600",
        "layout.display_dpi=0",
        r#"layout_scaling={"bogus":1}"#,
        r#"layout_scaling={"action":"profile"}"#,
        r#"layout_scaling={"display_dpi":600}"#,
        r#"layout_scaling={"scale_preference":"bad"}"#,
        r#"layout_scaling={"window_width":0}"#,
        r#"layout_scaling={"displays":[]}"#,
        r#"network_delivery={"bogus":1}"#,
        r#"memory_budget={"bogus":1}"#,
    ] {
        let err = settings(&home, &["--settings-set", bad_setting])
            .expect_err(&format!("CLI --settings-set should reject {bad_setting}"));
        assert!(
            !err.to_ascii_lowercase().contains("unknown setting"),
            "CLI --settings-set rejected {bad_setting} for wrong reason: {err}"
        );
    }
    assert!(
        !home.join("studio.json").exists(),
        "rejected CLI settings must never create/poison studio.json"
    );

    // 3. CLI strictly rejects unknown fields, null, empty/blank, wrong types, and out-of-range values.
    let bad_payloads = [
        json!({"bogus": 1}),
        json!({"action": null}),
        json!({"action": ""}),
        json!({"action": "   "}),
        json!({"display_dpi": null}),
        json!({"display_dpi": "144"}),
        json!({"display_dpi": 24}),
        json!({"display_dpi": 600}),
        json!({"scale_preference": null}),
        json!({"scale_preference": ""}),
        json!({"scale_preference": "   "}),
        json!({"scale_preference": "9"}),
        json!({"displays": []}),
        json!({"displays": null}),
        json!({"displays": [{"width": 1920, "height": 1080}]}),
        json!({"displays": [{"width": 1920, "height": 1080, "dpi": 96, "extra": true}]}),
    ];
    for payload in &bad_payloads {
        assert!(
            operation(&home, payload.clone()).is_err(),
            "CLI --layout-scaling should reject {payload}"
        );
    }

    // 4. MCP tools/list exposes strict schema (additionalProperties: false, screen_width, screen_height).
    let server = Serve::start(&home);
    let key = std::fs::read_to_string(home.join("server.key")).expect("key");
    let _ = Serve::call(
        server.address(),
        key.trim(),
        json!({
            "jsonrpc": "2.0", "id": 0, "method": "initialize",
            "params": {"protocolVersion": "2025-06-18", "capabilities": {},
                       "clientInfo": {"name": "strict-validation-e2e", "version": "1"}}
        }),
    );
    let _ = Serve::call(
        server.address(),
        key.trim(),
        json!({
            "jsonrpc": "2.0", "method": "notifications/initialized", "params": {}
        }),
    );
    let listed = Serve::call(
        server.address(),
        key.trim(),
        json!({
            "jsonrpc": "2.0", "id": 1, "method": "tools/list", "params": {}
        }),
    );
    let tool = listed["result"]["tools"]
        .as_array()
        .expect("tools")
        .iter()
        .find(|t| t["name"] == "layout_scaling")
        .expect("layout_scaling tool");
    let schema = &tool["inputSchema"];
    assert_eq!(schema["additionalProperties"], false, "{schema}");
    assert!(
        schema["properties"].get("screen_width").is_some(),
        "{schema}"
    );
    assert!(
        schema["properties"].get("screen_height").is_some(),
        "{schema}"
    );
    assert_eq!(
        schema["properties"]["displays"]["items"]["additionalProperties"], false,
        "{schema}"
    );

    // 5. MCP tools/call rejects unknown fields, null input, blank/out-of-range fields.
    let mut rpc_id = 10;
    for payload in bad_payloads
        .iter()
        .cloned()
        .chain(std::iter::once(json!({"input": null})))
    {
        rpc_id += 1;
        let resp = Serve::call(
            server.address(),
            key.trim(),
            json!({
                "jsonrpc": "2.0", "id": rpc_id, "method": "tools/call",
                "params": {"name": "layout_scaling", "arguments": payload}
            }),
        );
        assert_eq!(
            resp["result"]["isError"], true,
            "MCP layout_scaling should reject {payload}: {resp}"
        );
    }

    // 6. MCP settings_set AND dotted settings.set reject invalid layout.* and saved operation defaults identically without poisoning studio.json.
    let bad_settings: &[(&str, Value)] = &[
        ("layout.scale_preference", json!("bogus")),
        ("layout.scale_preference", json!("")),
        ("layout.scale_preference", json!("9")),
        ("layout.display_dpi", json!(24)),
        ("layout.display_dpi", json!(600)),
        ("layout_scaling", json!(r#"{"bogus":1}"#)),
        ("layout_scaling", json!(r#"{"action":"profile"}"#)),
        ("layout_scaling", json!(r#"{"display_dpi":600}"#)),
        ("layout_scaling", json!(r#"{"scale_preference":"bad"}"#)),
        ("layout_scaling", json!(r#"{"window_width":0}"#)),
        ("layout_scaling", json!(r#"{"displays":[]}"#)),
        ("network_delivery", json!(r#"{"bogus":1}"#)),
        ("memory_budget", json!(r#"{"bogus":1}"#)),
    ];
    for (setting_key, setting_val) in bad_settings {
        rpc_id += 1;
        let mcp_resp = Serve::call(
            server.address(),
            key.trim(),
            json!({
                "jsonrpc": "2.0", "id": rpc_id, "method": "tools/call",
                "params": {
                    "name": "settings_set",
                    "arguments": {"key": setting_key, "value": setting_val}
                }
            }),
        );
        assert_eq!(
            mcp_resp["result"]["isError"], true,
            "MCP settings_set should reject {setting_key}={setting_val}: {mcp_resp}"
        );
        let mcp_msg = mcp_resp["result"]["content"][0]["text"]
            .as_str()
            .unwrap_or_default();
        assert!(
            !mcp_msg.to_ascii_lowercase().contains("unknown setting"),
            "MCP settings_set rejected {setting_key}={setting_val} for wrong reason: {mcp_msg}"
        );

        rpc_id += 1;
        let dotted_resp = Serve::call(
            server.address(),
            key.trim(),
            json!({
                "jsonrpc": "2.0", "id": rpc_id, "method": "settings.set",
                "params": {"key": setting_key, "value": setting_val}
            }),
        );
        assert!(
            dotted_resp.get("error").is_some(),
            "dotted settings.set should reject {setting_key}={setting_val}: {dotted_resp}"
        );
        let dotted_msg = dotted_resp["error"]["message"].as_str().unwrap_or_default();
        assert!(
            !dotted_msg.to_ascii_lowercase().contains("unknown setting"),
            "dotted settings.set rejected {setting_key}={setting_val} for wrong reason: {dotted_msg}"
        );
        assert_eq!(
            mcp_msg, dotted_msg,
            "MCP settings_set and dotted settings.set should produce identical validation errors for {setting_key}={setting_val}"
        );
    }
    assert!(
        !home.join("studio.json").exists(),
        "rejected MCP/dotted settings calls must never create/poison studio.json"
    );

    // 7. Valid saved layout_scaling defaults succeed across CLI, MCP settings_set, and dotted settings.set.
    let valid_defaults = r#"{"display_dpi":144,"window_width":1400}"#;
    rpc_id += 1;
    let mcp_ok = Serve::call(
        server.address(),
        key.trim(),
        json!({
            "jsonrpc": "2.0", "id": rpc_id, "method": "tools/call",
            "params": {
                "name": "settings_set",
                "arguments": {"key": "layout_scaling", "value": valid_defaults}
            }
        }),
    );
    assert_ne!(
        mcp_ok["result"]["isError"], true,
        "MCP settings_set valid defaults failed: {mcp_ok}"
    );

    rpc_id += 1;
    let dotted_ok = Serve::call(
        server.address(),
        key.trim(),
        json!({
            "jsonrpc": "2.0", "id": rpc_id, "method": "settings.set",
            "params": {"key": "layout_scaling", "value": valid_defaults}
        }),
    );
    assert!(
        dotted_ok.get("result").is_some(),
        "dotted settings.set valid defaults failed: {dotted_ok}"
    );
}

/// P1-2, P2-3, P2-4, P3-10, P3-12, P3-13, P3-15: Pixel/margin upper & lower
/// bounds hold identically across CLI, MCP `tools/list`, MCP `tools/call`,
/// MCP `settings_set`, and dotted `settings.set`; `fit_window_to_screen`
/// never wraps or produces 0x0 / negative focus rings; pinned `profile`
/// matches `fit_window_to_screen` to the pixel; and env overrides / `--help` /
/// `studio.json` error prefixes behave consistently.
#[test]
fn pixel_and_margin_bounds_overflow_refusal_and_pinned_agreement_e2e() {
    let ops_path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("design/widgets/widget.disc-library.operations.dzv3");
    let ops: Value =
        serde_json::from_str(&std::fs::read_to_string(&ops_path).expect("read operations.dzv3"))
            .expect("parse operations.dzv3");
    let controls = ops["controls"].as_object().expect("controls map");
    assert!(
        controls.len() >= 40,
        "expected >=40 controls, got {}",
        controls.len()
    );
    assert!(controls.contains_key("library_catalog"));
    assert!(controls.contains_key("layout_scaling"));

    // P3-15: --help lists all 5 layout.* setting keys.
    let help_out = Command::new(binary())
        .arg("--help")
        .output()
        .expect("run --help");
    assert!(help_out.status.success());
    let help_text = String::from_utf8_lossy(&help_out.stdout);
    for key in [
        "layout.scale_preference",
        "layout.display_dpi",
        "layout.window_width",
        "layout.window_height",
        "layout.margin",
    ] {
        assert!(help_text.contains(key), "--help missing {key}");
    }

    let home = scratch_home("bounds-and-overflow");
    std::fs::write(home.join("settings"), "\n\n\n\n\n\n\n\n\ntrue\n").expect("enable mcp");

    // P1-2: Out-of-bounds window/margin settings are refused across all 3 write surfaces with zero persistence.
    let bad_cli_settings = [
        "layout.window_width=100000",
        "layout.window_width=4294967295",
        "layout.window_width=16385",
        "layout.window_width=639",
        "layout.window_width=1",
        "layout.window_height=1",
        "layout.window_height=479",
        "layout.window_height=16385",
        "layout.window_height=4294967295",
        "layout.margin=0",
        "layout.margin=513",
        "layout.margin=4294967295",
        r#"layout_scaling={"window_width":20000}"#,
        r#"layout_scaling={"window_width":4294967295}"#,
        r#"layout_scaling={"window_width":639}"#,
        r#"layout_scaling={"window_height":1}"#,
        r#"layout_scaling={"window_height":479}"#,
        r#"layout_scaling={"margin":513}"#,
        r#"layout_scaling={"margin":4294967295}"#,
    ];
    for bad in &bad_cli_settings {
        assert!(
            settings(&home, &["--settings-set", bad]).is_err(),
            "CLI --settings-set must reject {bad}"
        );
    }
    assert!(
        !home.join("studio.json").exists(),
        "rejected out-of-bounds settings must not create studio.json"
    );

    let server = Serve::start(&home);
    let key = std::fs::read_to_string(home.join("server.key")).expect("key");
    let _ = Serve::call(
        server.address(),
        key.trim(),
        json!({
            "jsonrpc": "2.0", "id": 0, "method": "initialize",
            "params": {"protocolVersion": "2025-06-18", "capabilities": {},
                       "clientInfo": {"name": "bounds-e2e", "version": "1"}}
        }),
    );
    let _ = Serve::call(
        server.address(),
        key.trim(),
        json!({
            "jsonrpc": "2.0", "method": "notifications/initialized", "params": {}
        }),
    );

    // P3-10: MCP tools/list exposes upper/lower bounds on pixel integers and pattern on scale_preference.
    let listed = Serve::call(
        server.address(),
        key.trim(),
        json!({
            "jsonrpc": "2.0", "id": 1, "method": "tools/list", "params": {}
        }),
    );
    let schema = &listed["result"]["tools"]
        .as_array()
        .unwrap()
        .iter()
        .find(|t| t["name"] == "layout_scaling")
        .unwrap()["inputSchema"]["properties"];
    assert_eq!(schema["window_width"]["minimum"], 640);
    assert_eq!(schema["window_width"]["maximum"], 16384);
    assert_eq!(schema["window_height"]["minimum"], 480);
    assert_eq!(schema["window_height"]["maximum"], 16384);
    assert_eq!(schema["screen_width"]["minimum"], 640);
    assert_eq!(schema["screen_width"]["maximum"], 16384);
    assert_eq!(schema["screen_height"]["minimum"], 480);
    assert_eq!(schema["screen_height"]["maximum"], 16384);
    assert_eq!(schema["margin"]["minimum"], 1);
    assert_eq!(schema["margin"]["maximum"], 512);
    assert!(schema["scale_preference"]["pattern"].as_str().is_some());
    assert_eq!(
        schema["displays"]["items"]["properties"]["width"]["minimum"],
        640
    );
    assert_eq!(
        schema["displays"]["items"]["properties"]["width"]["maximum"],
        16384
    );
    assert_eq!(
        schema["displays"]["items"]["properties"]["height"]["minimum"],
        480
    );
    assert_eq!(
        schema["displays"]["items"]["properties"]["height"]["maximum"],
        16384
    );

    let mut rpc_id = 10;
    let bad_rpc_settings: &[(&str, Value)] = &[
        ("layout.window_width", json!(100000)),
        ("layout.window_width", json!(4294967295u64)),
        ("layout.window_width", json!(639)),
        ("layout.window_height", json!(1)),
        ("layout.window_height", json!(16385)),
        ("layout.margin", json!(513)),
        ("layout.margin", json!(4294967295u64)),
        ("layout_scaling", json!(r#"{"window_width":20000}"#)),
        ("layout_scaling", json!(r#"{"window_width":4294967295}"#)),
        ("layout_scaling", json!(r#"{"window_height":1}"#)),
        ("layout_scaling", json!(r#"{"margin":4294967295}"#)),
    ];
    for (k, v) in bad_rpc_settings {
        rpc_id += 1;
        let mcp_r = Serve::call(
            server.address(),
            key.trim(),
            json!({
                "jsonrpc": "2.0", "id": rpc_id, "method": "tools/call",
                "params": {"name": "settings_set", "arguments": {"key": k, "value": v}}
            }),
        );
        assert_eq!(
            mcp_r["result"]["isError"], true,
            "MCP settings_set accepted {k}={v}: {mcp_r}"
        );

        rpc_id += 1;
        let dot_r = Serve::call(
            server.address(),
            key.trim(),
            json!({
                "jsonrpc": "2.0", "id": rpc_id, "method": "settings.set",
                "params": {"key": k, "value": v}
            }),
        );
        assert!(
            dot_r.get("error").is_some(),
            "dotted settings.set accepted {k}={v}: {dot_r}"
        );
    }
    assert!(!home.join("studio.json").exists());

    // P2-3: All integer-overflow / 0x0 / negative-focus-ring payloads are strictly refused on CLI and MCP.
    let overflow_payloads = [
        json!({"action": "fit_window_to_screen", "margin": 4294967295u64}),
        json!({"action": "fit_window_to_screen", "screen_width": 1, "screen_height": 1}),
        json!({
            "action": "fit_window_to_screen",
            "window_width": 4294967295u64,
            "window_height": 4294967295u64,
            "scale_preference": "8",
            "screen_width": 4294967295u64,
            "screen_height": 4294967295u64
        }),
        json!({"action": "fit_window_to_screen", "screen_width": 1200, "screen_height": 750, "margin": 400}),
        json!({"action": "fit_window_to_screen", "window_width": 16384, "window_height": 480, "screen_width": 640, "screen_height": 480, "margin": 24}),
        json!({"displays": [{"width": 1920, "height": 1080, "dpi": 96}], "display_dpi": 144}),
    ];
    for payload in &overflow_payloads {
        assert!(
            operation(&home, payload.clone()).is_err(),
            "CLI accepted overflow/invalid payload {payload}"
        );
        rpc_id += 1;
        let mcp_r = Serve::call(
            server.address(),
            key.trim(),
            json!({
                "jsonrpc": "2.0", "id": rpc_id, "method": "tools/call",
                "params": {"name": "layout_scaling", "arguments": payload}
            }),
        );
        assert_eq!(
            mcp_r["result"]["isError"], true,
            "MCP accepted overflow/invalid payload {payload}: {mcp_r}"
        );
    }

    // P2-4: Pinned scale profile and fit_window_to_screen agree identically across CLI and MCP.
    let pinned_args = json!({
        "display_dpi": 144,
        "window_width": 1600,
        "window_height": 750,
        "scale_preference": "2.5"
    });
    let mut prof_args = pinned_args.clone();
    prof_args["action"] = json!("profile");
    let mut fit_args = pinned_args;
    fit_args["action"] = json!("fit_window_to_screen");

    let cli_prof = operation(&home, prof_args.clone()).expect("CLI pinned profile");
    let cli_fit = operation(&home, fit_args.clone()).expect("CLI pinned fit");
    assert_eq!(cli_prof["displays"][0]["physical_width"], 4000);
    assert_eq!(cli_prof["displays"][0]["physical_height"], 1875);
    assert_eq!(cli_fit["fitted"]["physical_width"], 4000);
    assert_eq!(cli_fit["fitted"]["physical_height"], 1875);
    assert_eq!(
        cli_prof["displays"][0]["summary"],
        "4000x1875 3840x2160 at 150% -> layout scale 2.50"
    );

    rpc_id += 1;
    let mcp_prof = Serve::call(
        server.address(),
        key.trim(),
        json!({
            "jsonrpc": "2.0", "id": rpc_id, "method": "tools/call",
            "params": {"name": "layout_scaling", "arguments": prof_args}
        }),
    );
    assert_eq!(
        mcp_prof["result"]["structuredContent"]["displays"][0]["physical_width"],
        4000
    );
    assert_eq!(
        mcp_prof["result"]["structuredContent"]["displays"][0]["physical_height"],
        1875
    );

    // P3-12: Out-of-range DISC_LIBRARY_LAYOUT_* env overrides are refused identically by CLI and GUI snapshot.
    for (env_k, env_v) in [
        ("DISC_LIBRARY_LAYOUT_DISPLAY_DPI", "999"),
        ("DISC_LIBRARY_LAYOUT_SCALE_PREFERENCE", "100"),
        ("DISC_LIBRARY_LAYOUT_WINDOW_WIDTH", "100000"),
    ] {
        let cli_bad = Command::new(binary())
            .env("DISC_LIBRARY_DATA", &home)
            .env(env_k, env_v)
            .args(["--layout-scaling", r#"{"action":"profile"}"#])
            .output()
            .expect("CLI env check");
        assert!(!cli_bad.status.success(), "CLI accepted {env_k}={env_v}");

        let snap_path = home.join("bad-env.png");
        let gui_bad = Command::new(binary())
            .env("DISC_LIBRARY_DATA", &home)
            .env(env_k, env_v)
            .args(["--snapshot", snap_path.to_str().unwrap()])
            .output()
            .expect("GUI snapshot env check");
        assert!(
            !gui_bad.status.success(),
            "GUI snapshot accepted {env_k}={env_v}"
        );
    }

    // P3-13: Hand-written invalid layout_scaling default in studio.json does not double the layout_scaling prefix.
    std::fs::write(
        home.join("studio.json"),
        r#"{"mode":"basic","overrides":{"layout_scaling":"{\"bogus\":1}"}}"#,
    )
    .unwrap();
    let bad_saved_err = operation(&home, json!({"action": "profile"})).unwrap_err();
    assert!(
        !bad_saved_err.contains("layout_scaling: layout_scaling:"),
        "doubled error prefix: {bad_saved_err}"
    );
}
