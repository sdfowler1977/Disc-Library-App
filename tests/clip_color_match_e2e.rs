//! End-to-end coverage of the clip colour match operation.
//!
//! Every leg here runs the shipped binary over real pictures written into an
//! isolated temporary folder - no mocks, and no program outside the package
//! is started. The measurements are checked against the numbers the
//! fixtures' own samples produce, the matched pictures are read back off the
//! disk the operation wrote them to, the exported table is read back and
//! carried through the product's own colour operation again, and the served
//! surface is driven over the product's own MCP endpoint.

use serde_json::{json, Value};
use std::{
    fs,
    io::{BufRead, BufReader, Read, Write},
    net::{TcpListener, TcpStream},
    path::{Path, PathBuf},
    process::{Child, Command, Stdio},
    sync::atomic::{AtomicU64, Ordering},
    time::{Duration, SystemTime, UNIX_EPOCH},
};

/// The width of the fixture pictures.
const WIDTH: usize = 4;

/// The height of the fixture pictures.
const HEIGHT: usize = 2;

/// The luma coefficients the standard publishes for the range.
const LUMA_WEIGHTS: [f64; 3] = [0.2126, 0.7152, 0.0722];

/// The reference picture: warm and bright.
///
/// The eight pixels carry two warm greys and their darker neighbours, so the
/// picture has a cast to correct and a spread of luma to hold.
const REFERENCE: [(u8, u8, u8); 8] = [
    (220, 205, 185),
    (200, 185, 165),
    (170, 155, 135),
    (140, 125, 105),
    (230, 215, 195),
    (185, 170, 150),
    (160, 145, 125),
    (110, 95, 75),
];

/// The target picture: cool and dark.
///
/// The picture carries the same spread of luma as the reference at a lower
/// level and with the cast the other way round, so a match has both an
/// exposure and a white balance to correct.
const TARGET: [(u8, u8, u8); 8] = [
    (70, 85, 110),
    (60, 75, 100),
    (80, 95, 120),
    (50, 65, 90),
    (90, 105, 130),
    (55, 70, 95),
    (75, 90, 115),
    (45, 60, 85),
];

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
    serde_json::from_slice(&output.stdout)
        .unwrap_or_else(|error| panic!("{args:?} gave no JSON receipt: {error}"))
}

/// Runs one operation request over the command line and answers with the
/// refusal the product gave.
fn refused(dir: &Path, request: Value) -> String {
    let output = process(dir)
        .args(["--clip-color-match", &request.to_string()])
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

fn operation(dir: &Path, request: Value) -> Value {
    cli(dir, &["--clip-color-match", &request.to_string()])
}

/// Writes a picture in the plain sample format and answers with its path.
fn write_picture(dir: &Path, name: &str, pixels: &[(u8, u8, u8)]) -> PathBuf {
    let path = dir.join(name);
    let mut bytes = format!("P6\n{WIDTH} {HEIGHT}\n255\n").into_bytes();
    for (red, green, blue) in pixels {
        bytes.push(*red);
        bytes.push(*green);
        bytes.push(*blue);
    }
    fs::write(&path, bytes).unwrap();
    path
}

/// Reads a picture the product wrote back off the disk.
fn read_picture(path: &Path) -> (usize, usize, Vec<(u8, u8, u8)>) {
    let bytes = fs::read(path).unwrap_or_else(|error| panic!("{}: {error}", path.display()));
    let mut at = 0usize;
    let mut tokens = Vec::new();
    while tokens.len() < 4 {
        while at < bytes.len() && bytes[at].is_ascii_whitespace() {
            at += 1;
        }
        let start = at;
        while at < bytes.len() && !bytes[at].is_ascii_whitespace() {
            at += 1;
        }
        tokens.push(String::from_utf8(bytes[start..at].to_vec()).unwrap());
    }
    assert_eq!(
        tokens[0], "P6",
        "the operation did not write a picture in the plain sample format"
    );
    let width: usize = tokens[1].parse().unwrap();
    let height: usize = tokens[2].parse().unwrap();
    assert_eq!(
        tokens[3], "255",
        "the operation wrote a picture at another peak"
    );
    at += 1;
    let need = width * height;
    assert_eq!(
        bytes.len() - at,
        need * 3,
        "the picture carries the wrong number of samples"
    );
    let pixels = (0..need)
        .map(|index| {
            (
                bytes[at + index * 3],
                bytes[at + index * 3 + 1],
                bytes[at + index * 3 + 2],
            )
        })
        .collect();
    (width, height, pixels)
}

/// The mean luma of a set of samples, worked out from the samples themselves
/// and the coefficients the standard publishes.
fn mean_luma(pixels: &[(u8, u8, u8)]) -> f64 {
    let count = pixels.len().max(1) as f64;
    let total: f64 = pixels
        .iter()
        .map(|(red, green, blue)| {
            (LUMA_WEIGHTS[0] * *red as f64
                + LUMA_WEIGHTS[1] * *green as f64
                + LUMA_WEIGHTS[2] * *blue as f64)
                / 255.0
        })
        .sum();
    total / count
}

/// The white balance of a set of samples: the mean of each channel over the
/// mean luma.
fn white_balance(pixels: &[(u8, u8, u8)]) -> [f64; 3] {
    let count = pixels.len().max(1) as f64;
    let level = mean_luma(pixels).max(1e-9);
    let mut means = [0.0f64; 3];
    for (red, green, blue) in pixels {
        means[0] += *red as f64 / 255.0;
        means[1] += *green as f64 / 255.0;
        means[2] += *blue as f64 / 255.0;
    }
    [
        means[0] / count / level,
        means[1] / count / level,
        means[2] / count / level,
    ]
}

/// The distance between two white balances, measured on the cast alone.
fn cast_distance(one: [f64; 3], other: [f64; 3]) -> f64 {
    let blue_over_red = |balance: [f64; 3]| balance[2] / balance[0].max(1e-9);
    (blue_over_red(one) - blue_over_red(other)).abs()
}

#[test]
fn the_operation_measures_the_reference_and_the_target() {
    let dir = scratch("clip-color-match-measure");
    let reference = write_picture(&dir, "reference.ppm", &REFERENCE);
    let target = write_picture(&dir, "target.ppm", &TARGET);
    let result = operation(
        &dir,
        json!({
            "action": "analyze",
            "reference": reference.to_str().unwrap(),
            "targets": [target.to_str().unwrap()],
        }),
    );

    assert_eq!(result["action"], json!("analyze"));
    assert_eq!(result["operation"], json!("clip_color_match"));
    assert_eq!(
        result["reference"]["path"],
        json!(reference.to_str().unwrap())
    );
    assert_eq!(result["attributes"].as_array().unwrap().len(), 5);

    // The exposure the operation reports is the mean luma of the samples.
    let reported = result["reference"]["signature"]["exposure"]
        .as_f64()
        .unwrap();
    let expected = mean_luma(&REFERENCE);
    assert!(
        (reported - expected).abs() < 1e-3,
        "the reported exposure {reported} is not the mean luma {expected} of the fixture"
    );

    // The shot carries the measurement of the target before the match.
    let shots = result["shots"].as_array().unwrap();
    assert_eq!(shots.len(), 1);
    let before = shots[0]["before"]["exposure"].as_f64().unwrap();
    assert!(
        (before - mean_luma(&TARGET)).abs() < 1e-3,
        "the reported exposure {before} is not the mean luma {} of the target",
        mean_luma(&TARGET)
    );
    assert!(
        before < reported,
        "the target {before} must sit below the reference {reported}"
    );

    // The white balance the operation reports is the cast of the samples.
    let balance = result["reference"]["signature"]["white_balance"].clone();
    let expected_balance = white_balance(&REFERENCE);
    for (channel, value) in ["red", "green", "blue"].iter().enumerate() {
        let reported = balance[value].as_f64().unwrap();
        assert!(
            (reported - expected_balance[channel]).abs() < 1e-3,
            "the reported {value} balance {reported} is not the {expected_balance:?} of the fixture"
        );
    }
}

#[test]
fn the_match_carries_the_target_onto_the_reference() {
    let dir = scratch("clip-color-match-match");
    let reference = write_picture(&dir, "reference.ppm", &REFERENCE);
    let target = write_picture(&dir, "target.ppm", &TARGET);
    let output = dir.join("matched.ppm");
    let result = operation(
        &dir,
        json!({
            "action": "match",
            "reference": reference.to_str().unwrap(),
            "targets": [target.to_str().unwrap()],
            "output": output.to_str().unwrap(),
        }),
    );

    assert_eq!(result["action"], json!("match"));
    let outputs = result["outputs"].as_array().unwrap();
    assert_eq!(outputs.len(), 1);
    assert_eq!(outputs[0]["target"], json!(target.to_str().unwrap()));
    assert_eq!(outputs[0]["output"], json!(output.to_str().unwrap()));

    // The picture the operation wrote is a real picture on the disk.
    let (width, height, pixels) = read_picture(&output);
    assert_eq!((width, height), (WIDTH, HEIGHT));

    // The written picture sits closer to the reference than the target did.
    let reference_level = mean_luma(&REFERENCE);
    let target_level = mean_luma(&TARGET);
    let matched_level = mean_luma(&pixels);
    assert!(
        (matched_level - reference_level).abs() < (target_level - reference_level).abs(),
        "the matched picture at {matched_level} is no closer to the reference {reference_level} \
         than the target at {target_level}"
    );

    // The cast the target carried is carried onto the reference too.
    let reference_cast = white_balance(&REFERENCE);
    let target_cast = white_balance(&TARGET);
    let matched_cast = white_balance(&pixels);
    assert!(
        cast_distance(matched_cast, reference_cast) < cast_distance(target_cast, reference_cast),
        "the matched cast {matched_cast:?} is no closer to the reference {reference_cast:?} \
         than the target cast {target_cast:?}"
    );

    // The report the operation writes carries the same measurement.
    let report = dir.join("match.json");
    let reported = operation(
        &dir,
        json!({
            "action": "analyze",
            "reference": reference.to_str().unwrap(),
            "targets": [target.to_str().unwrap()],
            "report": report.to_str().unwrap(),
        }),
    );
    assert_eq!(reported["report"], json!(report.to_str().unwrap()));
    let written: Value = serde_json::from_str(&fs::read_to_string(&report).unwrap()).unwrap();
    assert_eq!(
        written["shots"][0]["before"]["exposure"], reported["shots"][0]["before"]["exposure"],
        "the written report must carry the measurement the receipt carries"
    );
    assert_eq!(
        written["report"],
        json!(report.to_str().unwrap()),
        "the written report must name the report it is"
    );
}

#[test]
fn the_match_strength_scales_the_correction() {
    let dir = scratch("clip-color-match-strength");
    let reference = write_picture(&dir, "reference.ppm", &REFERENCE);
    let target = write_picture(&dir, "target.ppm", &TARGET);

    // A strength of nothing leaves the picture alone.
    let untouched = dir.join("untouched.ppm");
    operation(
        &dir,
        json!({
            "action": "match",
            "reference": reference.to_str().unwrap(),
            "targets": [target.to_str().unwrap()],
            "output": untouched.to_str().unwrap(),
            "match_strength": 0.0,
        }),
    );
    let (_, _, pixels) = read_picture(&untouched);
    for (index, pixel) in TARGET.iter().enumerate() {
        assert_eq!(
            pixels[index], *pixel,
            "a match of no strength must leave the picture alone"
        );
    }

    // A strength of everything takes the whole correction.
    let full = dir.join("full.ppm");
    operation(
        &dir,
        json!({
            "action": "match",
            "reference": reference.to_str().unwrap(),
            "targets": [target.to_str().unwrap()],
            "output": full.to_str().unwrap(),
            "match_strength": 1.0,
        }),
    );
    let (_, _, pixels) = read_picture(&full);
    assert_ne!(
        pixels,
        TARGET.to_vec(),
        "a match of full strength must move the picture"
    );
}

#[test]
fn the_attributes_choose_what_is_matched() {
    let dir = scratch("clip-color-match-attributes");
    let reference = write_picture(&dir, "reference.ppm", &REFERENCE);
    let target = write_picture(&dir, "target.ppm", &TARGET);

    // With the exposure alone the cast of the target stays where it was.
    let exposure_only = dir.join("exposure.ppm");
    operation(
        &dir,
        json!({
            "action": "match",
            "reference": reference.to_str().unwrap(),
            "targets": [target.to_str().unwrap()],
            "output": exposure_only.to_str().unwrap(),
            "attributes": ["exposure"],
        }),
    );
    let (_, _, pixels) = read_picture(&exposure_only);
    let target_cast = white_balance(&TARGET);
    let matched_cast = white_balance(&pixels);
    assert!(
        cast_distance(matched_cast, target_cast) < 0.05,
        "a match of the exposure alone must leave the cast alone: {matched_cast:?}"
    );

    // With the white balance as well the cast moves onto the reference.
    let with_cast = dir.join("cast.ppm");
    operation(
        &dir,
        json!({
            "action": "match",
            "reference": reference.to_str().unwrap(),
            "targets": [target.to_str().unwrap()],
            "output": with_cast.to_str().unwrap(),
            "attributes": ["exposure", "white_balance"],
        }),
    );
    let (_, _, pixels) = read_picture(&with_cast);
    let matched_cast = white_balance(&pixels);
    let reference_cast = white_balance(&REFERENCE);
    assert!(
        cast_distance(matched_cast, reference_cast) < cast_distance(matched_cast, target_cast),
        "a match of the white balance must carry the cast onto the reference"
    );
}

#[test]
fn the_preview_reports_the_frame_before_and_after() {
    let dir = scratch("clip-color-match-preview");
    let reference = write_picture(&dir, "reference.ppm", &REFERENCE);
    let target = write_picture(&dir, "target.ppm", &TARGET);
    let result = operation(
        &dir,
        json!({
            "action": "preview",
            "reference": reference.to_str().unwrap(),
            "targets": [target.to_str().unwrap()],
            "frame": 0,
        }),
    );

    assert_eq!(result["action"], json!("preview"));
    let shots = result["preview"].as_array().unwrap();
    assert_eq!(shots.len(), 1);
    assert_eq!(shots[0]["frame"], 0);
    assert_eq!(shots[0]["timestamp_ms"], 0);
    let before = shots[0]["before"]["exposure"].as_f64().unwrap();
    let after = shots[0]["after"]["exposure"].as_f64().unwrap();
    assert!(
        (before - mean_luma(&TARGET)).abs() < 1e-3,
        "the preview must report the frame as it was"
    );
    assert!(
        (after - mean_luma(&REFERENCE)).abs() < (before - mean_luma(&REFERENCE)).abs(),
        "the preview must report the frame closer to the reference: {after} against {before}"
    );
}

#[test]
fn the_export_writes_a_table_the_product_reads_back() {
    let dir = scratch("clip-color-match-lut");
    let reference = write_picture(&dir, "reference.ppm", &REFERENCE);
    let target = write_picture(&dir, "target.ppm", &TARGET);
    let table = dir.join("match.cube");
    let result = operation(
        &dir,
        json!({
            "action": "export_lut",
            "reference": reference.to_str().unwrap(),
            "targets": [target.to_str().unwrap()],
            "output": table.to_str().unwrap(),
        }),
    );

    assert_eq!(result["action"], json!("export_lut"));
    assert_eq!(result["lut"], json!(table.to_str().unwrap()));
    let text = fs::read_to_string(&table).unwrap();
    assert!(
        text.contains("LUT_3D_SIZE"),
        "the exported table must carry a three dimensional size: {text}"
    );

    // The table the operation wrote is carried through the product's own
    // colour operation.
    let graded = dir.join("through-the-table.ppm");
    let receipt = cli(
        &dir,
        &[
            "--color-scopes",
            &json!({
                "action": "grade",
                "source": target.to_str().unwrap(),
                "output": graded.to_str().unwrap(),
                "lut": table.to_str().unwrap(),
            })
            .to_string(),
        ],
    );
    assert_eq!(receipt["action"], json!("grade"));
    let (_, _, pixels) = read_picture(&graded);
    assert_eq!(pixels.len(), TARGET.len());
}

#[test]
fn the_operation_refuses_what_it_cannot_do() {
    let dir = scratch("clip-color-match-refusals");
    let reference = write_picture(&dir, "reference.ppm", &REFERENCE);
    let target = write_picture(&dir, "target.ppm", &TARGET);

    for (request, needle) in [
        (
            json!({"action": "no_such_action", "reference": reference.to_str().unwrap()}),
            "no_such_action",
        ),
        (
            json!({
                "action": "analyze",
                "reference": reference.to_str().unwrap(),
                "attributes": ["no_such_attribute"],
            }),
            "no_such_attribute",
        ),
        (
            json!({
                "action": "analyze",
                "reference": reference.to_str().unwrap(),
                "no_such_setting": 1,
            }),
            "no_such_setting",
        ),
        (
            // A request that names no action still refuses the keys it does
            // not read before it reports the missing action.
            json!({"zzz_bogus": true}),
            "zzz_bogus",
        ),
        (json!({"action": "analyze"}), "reference"),
        (
            json!({
                "action": "match",
                "reference": reference.to_str().unwrap(),
                "targets": [target.to_str().unwrap()],
                "match_strength": 2.0,
            }),
            "match_strength",
        ),
        (
            json!({
                "action": "match",
                "reference": reference.to_str().unwrap(),
                "targets": [target.to_str().unwrap()],
                "output": dir.join("both.ppm").to_str().unwrap(),
                "output_dir": dir.to_str().unwrap(),
            }),
            "output",
        ),
    ] {
        let refusal = refused(&dir, request.clone());
        assert!(
            refusal.contains(needle),
            "the refusal of {request} must name {needle}: {refusal}"
        );
    }
}

#[test]
fn the_operation_writes_into_a_directory() {
    let dir = scratch("clip-color-match-directory");
    let reference = write_picture(&dir, "reference.ppm", &REFERENCE);
    let target = write_picture(&dir, "target.ppm", &TARGET);
    let outputs = dir.join("written");
    fs::create_dir_all(&outputs).unwrap();
    let result = operation(
        &dir,
        json!({
            "action": "match",
            "reference": reference.to_str().unwrap(),
            "targets": [target.to_str().unwrap()],
            "output_dir": outputs.to_str().unwrap(),
        }),
    );

    let written = result["outputs"].as_array().unwrap()[0]["output"]
        .as_str()
        .unwrap()
        .to_string();
    assert!(
        written.ends_with("target.matched.png"),
        "the matched clip must carry the name the operation gives it: {written}"
    );
    let bytes = fs::read(&written).unwrap();
    assert_eq!(
        &bytes[..8],
        &[0x89, b'P', b'N', b'G', 0x0d, 0x0a, 0x1a, 0x0a],
        "the matched clip must be a real picture"
    );
}

#[test]
fn the_settings_registry_carries_the_runtime_controls() {
    let dir = scratch("clip-color-match-settings");
    let reference = write_picture(&dir, "reference.ppm", &REFERENCE);
    let target = write_picture(&dir, "target.ppm", &TARGET);
    let output = dir.join("matched.ppm");

    // A saved setting reaches the operation.
    let saved = operation(
        &dir,
        json!({
            "action": "match",
            "reference": reference.to_str().unwrap(),
            "targets": [target.to_str().unwrap()],
            "output": output.to_str().unwrap(),
        }),
    );
    assert_eq!(saved["match_strength"], json!(1.0));

    let set = process(&dir)
        .args([
            "--settings-set",
            r#"clip_color_match={"match_strength":0.0,"consistency":"off","consistency_window":2,"distribution_bins":513,"analysis_frames":300,"iterations":72,"damping":0.8,"contrast_damping":0.55,"lut_edge":5,"workers":1,"output_depth":16,"alpha":"black"}"#,
        ])
        .output()
        .unwrap();
    assert!(
        set.status.success(),
        "the setting must be accepted: {}",
        String::from_utf8_lossy(&set.stderr)
    );

    let saved = operation(
        &dir,
        json!({
            "action": "match",
            "reference": reference.to_str().unwrap(),
            "targets": [target.to_str().unwrap()],
            "output": dir.join("saved.png").to_str().unwrap(),
        }),
    );
    assert_eq!(saved["match_strength"], json!(0.0));
    assert_eq!(saved["outputs"][0]["output_depth"], 16);
    assert_eq!(fs::read(dir.join("saved.png")).unwrap()[24], 16);
    assert_eq!(saved["consistency"], json!("off"));
    assert_eq!(saved["distribution_bins"], 513);
    assert_eq!(saved["analysis_frames"], 300);
    assert_eq!(saved["iterations"], 72);
    assert_eq!(saved["damping"], 0.8);
    assert_eq!(saved["contrast_damping"], 0.55);
    assert_eq!(saved["shots"][0]["before"]["frames"], 1);
    let table = dir.join("saved.cube");
    let exported = operation(
        &dir,
        json!({
            "action":"export_lut", "reference":reference, "targets":[target], "output":table
        }),
    );
    assert_eq!(exported["lut_edge"], 5);
    assert!(fs::read_to_string(table).unwrap().contains("LUT_3D_SIZE 5"));

    // A request still outranks the saved setting.
    let explicit = operation(
        &dir,
        json!({
            "action": "match",
            "reference": reference.to_str().unwrap(),
            "targets": [target.to_str().unwrap()],
            "output": dir.join("explicit.ppm").to_str().unwrap(),
            "match_strength": 1.0,
            "output_depth": 8,
        }),
    );
    assert_eq!(explicit["match_strength"], json!(1.0));
    assert_eq!(explicit["outputs"][0]["output_depth"], 8);

    // Invalid saved settings are refused and never poison the store.
    let before = fs::read_to_string(dir.join("studio.json")).unwrap();
    for bad in [
        r#"clip_color_match={broken"#,
        r#"clip_color_match={"no_such_setting":1}"#,
        r#"clip_color_match={"reference":"/tmp/a.ppm"}"#,
        r#"clip_color_match={"output":"/tmp/b.ppm"}"#,
        r#"clip_color_match={"report":"/tmp/r.json"}"#,
        r#"clip_color_match={"action":"analyze"}"#,
        r#"clip_color_match={"match_strength":2.0}"#,
        r#"clip_color_match={"consistency":"sometimes"}"#,
        r#"clip_color_match={"consistency_window":0}"#,
        r#"clip_color_match={"distribution_bins":1}"#,
        r#"clip_color_match={"analysis_frames":0}"#,
        r#"clip_color_match={"iterations":0}"#,
        r#"clip_color_match={"damping":0}"#,
        r#"clip_color_match={"contrast_damping":1.1}"#,
        r#"clip_color_match={"lut_edge":1}"#,
        r#"clip_color_match={"output_depth":12}"#,
        r#"clip_color_match={"alpha":"unknown"}"#,
        r#"clip_color_match={"attributes":null}"#,
        r#"clip_color_match={"attributes":["no_such_attribute"]}"#,
    ] {
        let out = process(&dir)
            .args(["--settings-set", bad])
            .output()
            .unwrap();
        assert!(
            !out.status.success(),
            "CLI --settings-set must refuse {bad}"
        );
    }
    assert_eq!(
        fs::read_to_string(dir.join("studio.json")).unwrap(),
        before,
        "refused --settings-set calls must not modify studio.json"
    );
}

#[test]
fn the_operation_form_carries_the_controls() {
    let widget_path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("design/widgets/widget.disc-library.operations.dzv3");
    let widget: Value = serde_json::from_str(&fs::read_to_string(&widget_path).unwrap()).unwrap();
    let controls = widget["controls"].as_object().unwrap();
    let control = &controls["clip_color_match"];
    assert_eq!(control["label"], json!("Clip colour match"));
    assert_eq!(
        control["actions"],
        json!(["analyze", "preview", "match", "export_lut"])
    );
    let fields = control["fields"].as_array().unwrap();
    for field in [
        "reference:path",
        "targets:list:path.path",
        "output:path",
        "output_dir:path",
        "match_strength:float",
        "attributes:text",
        "consistency:choice:off|sequence|smoothed",
        "consistency_window:uint",
        "distribution_bins:uint",
        "analysis_frames:uint",
        "iterations:uint",
        "damping:float",
        "contrast_damping:float",
        "lut_edge:uint",
        "output_depth:choice:8|16",
        "workers:uint",
    ] {
        assert!(
            fields.contains(&json!(field)),
            "the operation form must carry the {field} control: {fields:?}"
        );
    }
}

struct Serve {
    child: Child,
    port: u16,
    key: String,
}

impl Serve {
    fn start_in(data: &Path, cwd: Option<&Path>) -> Self {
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
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());
        if let Some(dir) = cwd {
            command.current_dir(dir);
        }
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
    let dir = scratch("clip-color-match-rpc");
    let isolated_cwd = scratch("clip-color-match-no-design-cwd");
    let reference = write_picture(&dir, "reference.ppm", &REFERENCE);
    let target = write_picture(&dir, "target.ppm", &TARGET);
    // Start the server from a working directory with no design/ folder to
    // prove the embedded form's independence.
    let server = Serve::start_in(&dir, Some(isolated_cwd.path()));

    let listed = server.rpc(json!({
        "jsonrpc": "2.0",
        "id": 1,
        "method": "tools/list",
        "params": {},
    }));
    let tool = listed["tools"]
        .as_array()
        .unwrap()
        .iter()
        .find(|tool| tool["name"] == json!("clip_color_match"))
        .unwrap_or_else(|| panic!("the operation is not served: {listed}"));
    assert!(
        tool["description"]
            .as_str()
            .is_some_and(|text| text.contains("Clip colour matching")),
        "the served tool must carry the operation's description: {tool}"
    );
    assert_eq!(
        tool["inputSchema"]["additionalProperties"],
        json!(false),
        "clip_color_match MCP schema must forbid additionalProperties: {tool}"
    );
    assert!(
        tool["inputSchema"]["properties"]["input"].is_object(),
        "the served tool must take an input: {tool}"
    );
    assert_eq!(
        tool["inputSchema"]["properties"]["action"]["enum"],
        json!(["analyze", "preview", "match", "export_lut"]),
        "the served tool must declare its actions: {tool}"
    );
    assert_eq!(
        tool["inputSchema"]["properties"]["match_strength"]["maximum"],
        json!(1),
        "the served tool must bound the match strength: {tool}"
    );

    for key in [
        "distribution_bins",
        "analysis_frames",
        "iterations",
        "workers",
        "lut_edge",
    ] {
        let schema = &tool["inputSchema"]["properties"][key];
        assert_eq!(schema["type"], "integer");
        assert!(schema.get("maximum").is_none(), "{key}: {schema}");
    }

    // The served measurement is the measurement the command line gave.
    let served = server.structured(
        "clip_color_match",
        json!({
            "action": "analyze",
            "reference": reference.to_str().unwrap(),
            "targets": [target.to_str().unwrap()],
        }),
    );
    assert_eq!(served["action"], json!("analyze"));
    assert_eq!(served["operation"], json!("clip_color_match"));
    let reference_level = mean_luma(&REFERENCE);
    let reported = served["reference"]["signature"]["exposure"]
        .as_f64()
        .unwrap();
    assert!(
        (reported - reference_level).abs() < 1e-3,
        "the served exposure {reported} is not the mean luma {reference_level} of the fixture"
    );

    // The served match writes the same picture the command line wrote.
    let served_picture = dir.join("served.ppm");
    let receipt = server.structured(
        "clip_color_match",
        json!({
            "action": "match",
            "reference": reference.to_str().unwrap(),
            "targets": [target.to_str().unwrap()],
            "output": served_picture.to_str().unwrap(),
            "distribution_bins": 360, "iterations": 70, "analysis_frames": 300,
            "damping": 0.85, "contrast_damping": 0.5, "workers": 1,
        }),
    );
    assert_eq!(receipt["action"], json!("match"));
    assert_eq!(receipt["distribution_bins"], 360);
    assert_eq!(receipt["iterations"], 70);
    assert_eq!(receipt["analysis_frames"], 300);
    assert_eq!(receipt["damping"], 0.85);
    assert_eq!(receipt["contrast_damping"], 0.5);
    assert_eq!(
        receipt["outputs"][0]["output"],
        json!(served_picture.to_str().unwrap())
    );
    let (_, _, pixels) = read_picture(&served_picture);
    assert_eq!(pixels.len(), TARGET.len());

    // The served surface refuses a request the operation does not read.
    let bad_args = json!({
        "action": "analyze",
        "reference": reference.to_str().unwrap(),
        "no_such_setting": 1,
    });
    let reply = server.call("clip_color_match", bad_args);
    assert_eq!(
        reply["isError"], true,
        "the served surface must refuse an unknown field: {reply}"
    );
    assert!(reply.to_string().contains("no_such_setting"));
    let next = server.structured(
        "clip_color_match",
        json!({
            "action":"analyze", "reference":reference, "targets":[target]
        }),
    );
    assert_eq!(next["shots"][0]["before"]["frames"], 1);
    let scopes = server.structured(
        "color_scopes",
        json!({
            "action":"measure", "source":served_picture, "scopes":"parade"
        }),
    );
    assert_eq!(scopes["width"], WIDTH);
    assert_eq!(scopes["height"], HEIGHT);
}

#[test]
fn black_endpoints_and_high_contrast_follow_the_requested_strength() {
    let dir = scratch("clip-endpoints");
    let black = write_picture(&dir, "black.ppm", &[(0, 0, 0); 8]);
    let colour = write_picture(&dir, "colour.ppm", &[(210, 120, 40); 8]);
    for (name, reference, target) in [("fade.ppm", &black, &colour), ("lift.ppm", &colour, &black)]
    {
        let output = dir.join(name);
        operation(
            &dir,
            json!({
                "action":"match", "reference":reference, "targets":[target], "output":output,
                "attributes":"exposure,white_balance", "match_strength":0.5, "workers":1
            }),
        );
        let (_, _, pixels) = read_picture(&output);
        assert_eq!(pixels, vec![(105, 60, 20); 8]);
    }
    let steps = |low, high| {
        std::array::from_fn::<_, 8, _>(|i| {
            let v = if i % 2 == 0 { low } else { high };
            (v, v, v)
        })
    };
    let wide = write_picture(&dir, "wide.ppm", &steps(110, 120));
    let narrow = write_picture(&dir, "narrow.ppm", &steps(126, 127));
    let result = operation(
        &dir,
        json!({
            "action":"analyze","reference":wide,"targets":[narrow],
            "attributes":"contrast","workers":1
        }),
    );
    let shot = &result["shots"][0];
    assert!(
        shot["grading"]["exponent"]["red"].as_f64().unwrap() > 5.0,
        "{shot}"
    );
    assert!(
        shot["residual"]["contrast"].as_f64().unwrap() < 0.001,
        "{shot}"
    );
}

#[test]
fn high_gain_and_saturation_refinements_follow_measured_pixels() {
    let dir = scratch("clip-correction");
    let dark = write_picture(&dir, "dark.ppm", &[(1, 1, 1); 8]);
    let light = write_picture(&dir, "light.ppm", &[(160, 160, 160); 8]);
    for (reference, target, expected) in [(&light, &dark, 160.0), (&dark, &light, 1.0 / 160.0)] {
        let result = operation(
            &dir,
            json!({
                "action":"analyze", "reference":reference, "targets":[target],
                "attributes":"exposure", "iterations":80, "workers":1
            }),
        );
        let shot = &result["shots"][0];
        assert!((shot["grading"]["gain"]["red"].as_f64().unwrap() - expected).abs() < 1e-9);
        assert!(shot["residual"]["exposure"].as_f64().unwrap() < 1e-9);
    }
    let weak = write_picture(&dir, "weak.ppm", &[(129, 127, 127); 8]);
    let strong = write_picture(&dir, "strong.ppm", &[(228, 28, 28); 8]);
    let solve = |passes| {
        operation(
            &dir,
            json!({
                "action":"analyze", "reference":strong, "targets":[weak],
                "attributes":"saturation", "iterations":passes, "workers":1
            }),
        )
    };
    let first = solve(1);
    let refined = solve(70);
    let error = |r: &Value| r["shots"][0]["residual"]["saturation"].as_f64().unwrap();
    assert!(first["shots"][0]["grading"]["saturation"].as_f64().unwrap() > 8.0);
    assert!(
        error(&refined) < error(&first) && error(&refined) < 0.001,
        "{refined}"
    );
}

#[test]
fn mpeg_timeline_survives_automatic_match_and_explicit_movie_output() {
    use disc_library::media_pipeline::mpeg2::{generate_mpeg2_clip, Mpeg2ClipSpec, VideoAspect};
    let dir = scratch("clip-mpeg");
    let reference = write_picture(&dir, "reference.ppm", &REFERENCE);
    let video = dir.join("scene.m2v");
    let count = 260;
    fs::write(
        &video,
        generate_mpeg2_clip(&Mpeg2ClipSpec {
            width: 32,
            height: 32,
            aspect: VideoAspect::Ratio4x3,
            frame_count: count,
            telecined: false,
            letterboxed: false,
            luma_level: 90,
        }),
    )
    .unwrap();
    let matched = dir.join("scene.matched.mov");
    let result = operation(
        &dir,
        json!({
            "action":"match", "reference":reference, "targets":[video], "output_dir":dir.path(),
            "attributes":"exposure", "analysis_frames": 258, "iterations":1, "workers":1
        }),
    );
    assert_eq!(result["shots"][0]["before"]["frames"], 258);
    assert_eq!(result["outputs"][0]["frames"], count);
    assert_eq!(result["outputs"][0]["output"], json!(matched));
    let read = |path: &Path, frame: u32| {
        cli(
            &dir,
            &[
                "--color-scopes",
                &json!({
                    "action":"measure", "source":path, "scopes":"parade", "frame":frame
                })
                .to_string(),
            ],
        )
    };
    for frame in [0, 129, count - 1] {
        let source = read(&video, frame);
        let graded = read(&matched, frame);
        assert_eq!(graded["source_format"], "mov");
        assert_eq!(graded["frames"], count);
        assert_eq!(graded["timestamp_ms"], source["timestamp_ms"]);
        assert_ne!(graded["scopes"], source["scopes"]);
    }
    let explicit = dir.join("explicit.mov");
    let server = Serve::start_in(&dir, None);
    let result = server.structured(
        "clip_color_match",
        json!({
            "action":"match", "reference":reference, "targets":[{"path":video}], "output":explicit,
            "match_strength":0, "analysis_frames":1, "iterations":1, "workers":1
        }),
    );
    assert_eq!(result["outputs"][0]["frames"], count);
    assert_eq!(
        read(&explicit, count - 1)["scopes"],
        read(&video, count - 1)["scopes"]
    );
    let preview = server.structured(
        "clip_color_match",
        json!({
            "action":"preview", "reference":reference, "targets":[explicit],
            "frame":count - 1, "match_strength":0, "analysis_frames":1
        }),
    );
    assert_eq!(preview["preview"][0]["frame"], count - 1);
    assert_eq!(
        preview["preview"][0]["timestamp_ms"],
        read(&video, count - 1)["timestamp_ms"]
    );
}

#[test]
fn automatic_avi_match_retains_pcm_timing_and_samples() {
    use disc_library::media_pipeline::mp4::read_tracks;

    fn chunk(id: &[u8; 4], body: &[u8]) -> Vec<u8> {
        let mut out = id.to_vec();
        out.extend_from_slice(&(body.len() as u32).to_le_bytes());
        out.extend_from_slice(body);
        if body.len() % 2 == 1 {
            out.push(0);
        }
        out
    }
    fn stream(kind: &[u8; 4], rate: u32, len: u32, format: &[u8]) -> Vec<u8> {
        let mut header = [0u8; 56];
        header[..4].copy_from_slice(kind);
        if kind == b"vids" {
            header[4..8].copy_from_slice(b"DIB ");
        } else {
            header[44..48].copy_from_slice(&2u32.to_le_bytes());
        }
        header[20..24].copy_from_slice(&1u32.to_le_bytes());
        header[24..28].copy_from_slice(&rate.to_le_bytes());
        header[32..36].copy_from_slice(&len.to_le_bytes());
        chunk(
            b"LIST",
            &[
                b"strl".to_vec(),
                chunk(b"strh", &header),
                chunk(b"strf", format),
            ]
            .concat(),
        )
    }

    let dir = scratch("clip-sound");
    let reference = write_picture(&dir, "reference.ppm", &REFERENCE);
    let source = dir.join("sound.avi");
    let mut dib = [0u8; 40];
    for (i, value) in [40u32, 16, 16, 1 | (24 << 16)].into_iter().enumerate() {
        dib[i * 4..i * 4 + 4].copy_from_slice(&value.to_le_bytes());
    }
    let wave: Vec<u8> = [1u16, 1, 8000, 0, 16000, 0, 2, 16]
        .into_iter()
        .flat_map(u16::to_le_bytes)
        .collect();
    let header = chunk(
        b"LIST",
        &[
            b"hdrl".to_vec(),
            stream(b"vids", 25, 2, &dib),
            stream(b"auds", 8000, 640, &wave),
        ]
        .concat(),
    );
    let mut payload = b"movi".to_vec();
    let samples: Vec<i16> = (0..640).map(|n| ((n % 37) - 18) * 512).collect();
    for (n, packet) in samples.chunks(320).enumerate() {
        payload.extend(chunk(b"00db", &vec![60 + 30 * n as u8; 16 * 16 * 3]));
        let bytes: Vec<_> = packet.iter().flat_map(|s| s.to_le_bytes()).collect();
        payload.extend(chunk(b"01wb", &bytes));
    }
    fs::write(
        &source,
        chunk(
            b"RIFF",
            &[b"AVI ".to_vec(), header, chunk(b"LIST", &payload)].concat(),
        ),
    )
    .unwrap();
    let response = operation(
        &dir,
        json!({
            "action":"match","reference":reference,"targets":[source],"output_dir":dir.path(),
            "attributes":"exposure","workers":1
        }),
    );
    assert_eq!(response["outputs"][0]["frames"], 2);
    let path = dir.join("sound.matched.mov");
    let tracks = read_tracks(&path).unwrap();
    let audio = tracks.iter().find(|t| t.is_audio()).unwrap();
    assert_eq!(audio.timescale, 8000);
    assert_eq!(audio.sample_durations.iter().sum::<u32>(), 640);
    let decoded = audio
        .read_pcm_samples(&mut fs::File::open(path).unwrap())
        .unwrap();
    assert_eq!(decoded.len(), samples.len());
    for (value, original) in decoded.iter().zip(samples) {
        assert!((value * 32768.0 - f32::from(original)).abs() <= 1.0);
    }
}
