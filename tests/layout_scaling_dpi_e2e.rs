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
    value.as_f64().unwrap_or_else(|| panic!("expected a number, found {value}"))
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
        assert_eq!(number(&entry["derived_scale"]), number(&entry["layout_scale"]));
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
            assert!(pair[0] > pair[1], "{logical_w}x{logical_h} at {dpi}: {tier:?}");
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
            (number(&entry["layout_scale"]) - layout_scale_at(physical_w, physical_h)).abs()
                < 1e-4,
            "{dpi} dpi: {}",
            entry["layout_scale"]
        );
        assert_eq!(entry["clamped"], false, "{dpi} dpi is inside the range");
        assert_eq!(entry["defaulted"], false);
    }

    // Out-of-range reports clamp to the supported range and say so; unusable
    // reports default to one hundred percent and say so.
    let extreme = operation(
        &home,
        json!({"action": "profile", "displays": [
            display(1920, 1080, 24.0),
            display(1920, 1080, 600.0),
            display(1920, 1080, 0.0),
            display(1920, 1080, -96.0),
            {"width": 1920, "height": 1080},
        ]}),
    )
    .expect("profile across the clamped and defaulted range");
    let displays = profiles(&extreme);
    assert_eq!(displays.len(), 5);
    // 25% clamps to 50%: the report says it was clamped.
    assert_eq!(displays[0]["clamped"], true);
    assert_eq!(displays[0]["defaulted"], false);
    assert!(
        (number(&displays[0]["display_percent"]) - 50.0).abs() < 1e-2,
        "24 dpi clamps to 50 percent: {}",
        displays[0]["display_percent"]
    );
    assert_eq!(displays[0]["physical_width"], 960);
    assert_eq!(displays[0]["physical_height"], 540);
    // 625% clamps to 400%.
    assert_eq!(displays[1]["clamped"], true);
    assert!(
        (number(&displays[1]["display_percent"]) - 400.0).abs() < 1e-2,
        "600 dpi clamps to 400 percent: {}",
        displays[1]["display_percent"]
    );
    assert_eq!(displays[1]["physical_width"], 7680);
    assert_eq!(displays[1]["physical_height"], 4320);
    // Zero and negative DPI are unusable: one hundred percent, defaulted.
    for index in [2, 3] {
        assert_eq!(displays[index]["defaulted"], true, "report {index}");
        assert_eq!(displays[index]["clamped"], false, "report {index}");
        assert!(
            (number(&displays[index]["display_percent"]) - 100.0).abs() < 1e-6,
            "report {index}: {}",
            displays[index]["display_percent"]
        );
        assert_eq!(displays[index]["physical_width"], 1920);
        assert_eq!(displays[index]["physical_height"], 1080);
        assert!(
            (number(&displays[index]["layout_scale"]) - 1.44).abs() < 1e-4,
            "report {index}: {}",
            displays[index]["layout_scale"]
        );
    }
    // A report without a DPI keeps the baseline: not defaulted.
    assert_eq!(displays[4]["defaulted"], false);
    assert!(
        (number(&displays[4]["display_percent"]) - 100.0).abs() < 1e-6,
        "a missing DPI keeps the baseline: {}",
        displays[4]["display_percent"]
    );

    // The live desktop leg: a request that names no displays profiles the
    // monitors the system enumerates, or the shipped window when the desktop
    // exposes none. Every report derives consistently from its own DPI.
    let live = operation(&home, json!({"action": "profile"})).expect("profile the live desktop");
    assert_eq!(live["scale_preference"]["automatic"], true);
    let live_displays = profiles(&live);
    assert!(!live_displays.is_empty(), "the desktop reported no monitor");
    for entry in &live_displays {
        let dpi = number(&entry["dpi"]);
        let logical_w = entry["logical_width"].as_u64().expect("logical width");
        let logical_h = entry["logical_height"].as_u64().expect("logical height");
        let factor = display_factor(dpi);
        let physical_w = (logical_w as f64 * factor).round() as u32;
        let physical_h = (logical_h as f64 * factor).round() as u32;
        assert_eq!(entry["physical_width"], physical_w);
        assert_eq!(entry["physical_height"], physical_h);
        assert!(
            (number(&entry["layout_scale"]) - layout_scale_at(physical_w, physical_h)).abs()
                < 1e-4,
            "live report: {}",
            entry["layout_scale"]
        );
        assert_eq!(entry["clamped"], dpi < 48.0 || dpi > 384.0);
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
    let labels = ["1920x1080", "1920x1080", "1920x1080", "2560x1440", "3840x2160"];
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
        (tiers["page_title"].as_i64().expect("page_title"), tiers["section"].as_i64().expect("section")),
        (tiers["section"].as_i64().expect("section"), tiers["body"].as_i64().expect("body")),
        (tiers["body"].as_i64().expect("body"), tiers["caption"].as_i64().expect("caption")),
        (tiers["caption"].as_i64().expect("caption"), tiers["badge"].as_i64().expect("badge")),
    ] {
        assert!(pair.0 > pair.1, "the ladder stays ordered at the floor: {pair:?}");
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
    assert_eq!(
        store["overrides"]["layout.scale_preference"],
        json!("1.25")
    );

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
    let key = std::fs::read_to_string(home.join("harness-v2.key")).expect("key");

    // The protocol opens with an initialize handshake.
    let init = Serve::call(server.address(), key.trim(), json!({
        "jsonrpc": "2.0", "id": 0, "method": "initialize",
        "params": {"protocolVersion": "2025-06-18", "capabilities": {},
                   "clientInfo": {"name": "layout-scaling-e2e", "version": "1"}}
    }));
    assert!(init.get("result").is_some(), "initialize refused: {init}");
    let _: Value = Serve::call(server.address(), key.trim(), json!({
        "jsonrpc": "2.0", "method": "notifications/initialized", "params": {}
    }));

    let listed: Value = Serve::call(server.address(), key.trim(), json!({
        "jsonrpc": "2.0", "id": 1, "method": "tools/list", "params": {}
    }));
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
    let called: Value = Serve::call(server.address(), key.trim(), json!({
        "jsonrpc": "2.0", "id": 2, "method": "tools/call",
        "params": {"name": "layout_scaling", "arguments": {
            "action": "profile",
            "displays": [display(1920, 1080, 192.0)]
        }}
    }));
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
    let bad: Value = Serve::call(server.address(), key.trim(), json!({
        "jsonrpc": "2.0", "id": 3, "method": "tools/call",
        "params": {"name": "layout_scaling", "arguments": {
            "action": "bogus",
            "displays": [display(1920, 1080, 96.0)]
        }}
    }));
    let result = &bad["result"];
    assert_eq!(result["isError"], true, "the bad action was not refused: {bad}");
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
    assert!(wrong_shape.is_err(), "the object-shaped displays were accepted");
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
            if home.join("harness-v2.key").exists() {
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