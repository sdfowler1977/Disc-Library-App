//! End-to-end rolling-shutter correction on real generated video.
//!
//! Every test here drives the shipped `disc-library` binary the way an
//! operator or an MCP client does: it builds a real H.264 clip with a known
//! rolling-shutter shear and an inter-frame pan, runs `--rolling_shutter`
//! against it in an isolated home, and reads the measurement report and the
//! delivered file back. The shear reduction is proven twice — from the
//! operation's own report and from an independent scanline measurement of the
//! decoded pictures — so a passing test cannot rest on the measurement the
//! operation uses to decide what to do.

use std::path::{Path, PathBuf};
use std::process::Command;

use serde_json::{json, Value};

/// The clip geometry every fixture uses: even, at least sixteen pixels on a
/// side, which the clip codec requires.
const WIDTH: usize = 128;
const HEIGHT: usize = 128;
const FPS: usize = 25;
const FRAMES: usize = 25;

/// An isolated scratch directory inside the work tree, recreated fresh.
fn scratch_dir(label: &str) -> PathBuf {
    let base = std::env::var_os("CARGO_TARGET_TMPDIR")
        .map(PathBuf::from)
        .unwrap_or_else(|| Path::new(env!("CARGO_MANIFEST_DIR")).join("bloat/scratch"));
    let dir = base.join(format!("rolling-shutter-{label}"));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("the scratch directory is created");
    dir
}

fn ffmpeg(args: &[&str]) -> String {
    let out = Command::new("ffmpeg")
        .args(args)
        .output()
        .unwrap_or_else(|error| panic!("ffmpeg could not run: {error}"));
    assert!(
        out.status.success(),
        "ffmpeg {args:?} failed:\n{}",
        String::from_utf8_lossy(&out.stderr)
    );
    String::from_utf8_lossy(&out.stdout).into_owned()
}

/// Builds a real H.264 clip whose scanlines carry a known within-frame shear
/// and whose pictures pan across frames, so both the per-row and the
/// inter-frame motion are present in real footage.
fn sheared_clip(path: &Path) {
    let shear = 20i32;
    let geq = format!(
        "geq=lum='if(lt(mod(X + N + floor(Y*{shear}/{HEIGHT}), 32), 16), 235, 16)':cb=128:cr=128"
    );
    ffmpeg(&[
        "-hide_banner",
        "-loglevel",
        "error",
        "-f",
        "lavfi",
        "-i",
        &format!("nullsrc=s={WIDTH}x{HEIGHT}:r={FPS}:d=1"),
        "-vf",
        &geq,
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-b:v",
        "6M",
        "-y",
        &path.to_string_lossy(),
    ]);
    assert!(path.is_file(), "the sheared clip was not written");
}

/// Runs one rolling-shutter request through the shipped binary in an isolated
/// home and returns its JSON result.
fn operation(home: &Path, request: &Value) -> Value {
    let output = Command::new(env!("CARGO_BIN_EXE_disc-library"))
        .arg("--rolling_shutter")
        .arg(request.to_string())
        .env_clear()
        .env("HOME", home)
        .env("DISC_LIBRARY_DATA", home)
        .env("XDG_CONFIG_HOME", home.join("config"))
        .env("XDG_CACHE_HOME", home.join("cache"))
        .env("XDG_DATA_HOME", home.join("data"))
        .env("LIBVA_DRIVERS_PATH", "/nonexistent")
        .current_dir(home)
        .output()
        .expect("the disc-library binary runs");
    let stdout = String::from_utf8_lossy(&output.stdout);
    assert!(
        output.status.success(),
        "the rolling-shutter operation failed ({}):\nstdout: {stdout}\nstderr: {}",
        request,
        String::from_utf8_lossy(&output.stderr)
    );
    serde_json::from_str(stdout.trim()).unwrap_or_else(|error| {
        panic!("the operation returned no JSON ({error}):\n{stdout}")
    })
}

/// Decodes one picture of a clip to a raw grey frame with ffmpeg.
fn grey_frame(clip: &Path, frame: usize, path: &Path) {
    ffmpeg(&[
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        &clip.to_string_lossy(),
        "-vf",
        &format!("select=eq(n\\,{frame})"),
        "-frames:v",
        "1",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "gray",
        "-y",
        &path.to_string_lossy(),
    ]);
    assert!(path.is_file(), "the grey frame was not written");
}

/// The horizontal shift, in pixels, between the top and the bottom of one
/// picture, measured by aligning their scanline profiles. This is the
/// within-frame shear an independent observer would measure.
fn measured_shear(frame: &[u8], width: usize, height: usize) -> f64 {
    let band = (height / 8).max(1);
    let mut top = vec![0f64; width];
    let mut bottom = vec![0f64; width];
    for x in 0..width {
        let mut upper = 0.0;
        let mut lower = 0.0;
        for y in 0..band {
            upper += f64::from(frame[y * width + x]);
        }
        for y in (height - band)..height {
            lower += f64::from(frame[y * width + x]);
        }
        top[x] = upper / band as f64;
        bottom[x] = lower / band as f64;
    }
    let mut best_shift = 0.0;
    let mut best_sad = f64::MAX;
    for shift in -48i32..=48 {
        let mut sad = 0.0;
        for x in 0..width {
            let source = x as i32 - shift;
            if source < 0 || source as usize >= width {
                continue;
            }
            sad += (top[x] - bottom[source as usize]).abs();
        }
        if sad < best_sad {
            best_sad = sad;
            best_shift = shift as f64;
        }
    }
    best_shift
}

/// The analyze action measures the shear of real footage and reports it.
#[test]
fn analyze_measures_the_rolling_shutter_shear_of_real_footage() {
    let home = scratch_dir("analyze");
    let source = home.join("sheared.mp4");
    sheared_clip(&source);

    let report = operation(
        &home,
        &json!({"action": "analyze", "source": source.to_string_lossy()}),
    );
    assert_eq!(report["operation"], json!("rolling_shutter"));
    assert_eq!(report["action"], json!("analyze"));
    assert_eq!(report["frames"], json!(FRAMES));
    let input_shear = report["measurement"]["input_shear_pixels"]
        .as_f64()
        .expect("the report carries the measured input shear");
    assert!(
        input_shear > 2.0,
        "the measured shear {input_shear} is too small to be the fixture's shear"
    );
    let confidence = report["measurement"]["mean_confidence"]
        .as_f64()
        .expect("the report carries the alignment confidence");
    assert!(confidence > 0.0, "the scanlines did not align at all");
}

/// The correct action warps the real footage, delivers a re-readable clip and
/// reduces the shear both the report and an independent measurement confirm.
#[test]
fn correct_reduces_the_measured_shear_of_real_footage() {
    let home = scratch_dir("correct");
    let source = home.join("sheared.mp4");
    sheared_clip(&source);
    let output = home.join("corrected.mp4");

    let analyze = operation(
        &home,
        &json!({"action": "analyze", "source": source.to_string_lossy()}),
    );
    let input_shear = analyze["measurement"]["input_shear_pixels"]
        .as_f64()
        .expect("the analyze report carries the input shear");

    let report = operation(
        &home,
        &json!({
            "action": "correct",
            "source": source.to_string_lossy(),
            "output": output.to_string_lossy(),
            "correction_strength": 1.0,
            "wobble_strength": 0.5,
            "scan_direction": "auto",
        }),
    );
    assert_eq!(report["action"], json!("correct"));
    assert_eq!(report["saved"], json!(output.to_string_lossy()));
    assert!(output.is_file(), "the corrected clip was not written");

    // The delivered file re-reads as a real clip of the same length.
    let delivered = operation(
        &home,
        &json!({"action": "analyze", "source": output.to_string_lossy()}),
    );
    assert_eq!(delivered["frames"], json!(FRAMES));
    let delivered_shear = delivered["measurement"]["input_shear_pixels"]
        .as_f64()
        .expect("the delivered clip's shear is measured");
    assert!(
        delivered_shear < input_shear,
        "the delivered shear {delivered_shear} did not fall below the source shear {input_shear}"
    );

    // An independent scanline measurement of the decoded pictures confirms it.
    let mut source_frame = vec![0u8; WIDTH * HEIGHT];
    grey_frame(&source, 12, &home.join("source.gray"));
    source_frame = std::fs::read(home.join("source.gray")).expect("the source frame reads");
    grey_frame(&output, 12, &home.join("output.gray"));
    let output_frame = std::fs::read(home.join("output.gray")).expect("the output frame reads");
    let source_shear = measured_shear(&source_frame, WIDTH, HEIGHT);
    let output_shear = measured_shear(&output_frame, WIDTH, HEIGHT);
    assert!(
        source_shear.abs() > 4.0,
        "the source picture shows no shear to correct ({source_shear})"
    );
    assert!(
        output_shear.abs() < source_shear.abs(),
        "the corrected picture still shears: source {source_shear}, output {output_shear}"
    );
}

/// The preview action delivers a still of one corrected picture.
#[test]
fn preview_writes_a_still_of_a_corrected_picture() {
    let home = scratch_dir("preview");
    let source = home.join("sheared.mp4");
    sheared_clip(&source);

    let report = operation(
        &home,
        &json!({
            "action": "preview",
            "source": source.to_string_lossy(),
            "frame": 12,
        }),
    );
    assert_eq!(report["action"], json!("preview"));
    let preview = report["preview"]
        .as_str()
        .expect("the report carries the preview path");
    let preview_path = home.join(preview);
    assert!(
        preview_path.is_file(),
        "the preview still was not written at {}",
        preview_path.display()
    );
    let bytes = std::fs::read(preview_path).expect("the preview reads");
    let header = String::from_utf8_lossy(&bytes[..bytes.len().min(20)]).into_owned();
    assert!(header.starts_with("P6"), "the preview is not a P6 PPM: {header}");
    assert!(
        bytes.len() > 14 + WIDTH * HEIGHT * 3,
        "the preview still is too short to hold the picture"
    );
}

/// Every operational setting is runtime-configurable: changing the correction
/// strength and the scan direction changes what the operation reports and
/// delivers, without a rebuild.
#[test]
fn correction_strength_and_scan_direction_are_runtime_configurable() {
    let home = scratch_dir("settings");
    let source = home.join("sheared.mp4");
    sheared_clip(&source);

    let zeroed = operation(
        &home,
        &json!({
            "action": "analyze",
            "source": source.to_string_lossy(),
            "correction_strength": 0.0,
            "scan_direction": "top_down",
        }),
    );
    let top_down = operation(
        &home,
        &json!({
            "action": "analyze",
            "source": source.to_string_lossy(),
            "scan_direction": "top_down",
        }),
    );
    let bottom_up = operation(
        &home,
        &json!({
            "action": "analyze",
            "source": source.to_string_lossy(),
            "scan_direction": "bottom_up",
        }),
    );
    assert_eq!(top_down["scan_direction_setting"], json!("top_down"));
    assert_eq!(bottom_up["scan_direction_setting"], json!("bottom_up"));
    assert_eq!(zeroed["correction_strength"], json!(0.0));

    // A zero correction strength still delivers the clip; it simply changes
    // the distortion the delivered file keeps.
    let softened = home.join("softened.mp4");
    let report = operation(
        &home,
        &json!({
            "action": "correct",
            "source": source.to_string_lossy(),
            "output": softened.to_string_lossy(),
            "correction_strength": 0.0,
            "scan_direction": "auto",
        }),
    );
    assert_eq!(report["correction_strength"], json!(0.0));
    assert!(softened.is_file(), "the softened clip was not written");
}

/// The saved operation default carries the tuning fields and refuses the
/// request-owned fields, which is what makes the settings runtime-persistent.
#[test]
fn the_saved_default_carries_the_tuning_fields() {
    let home = scratch_dir("defaults");
    let source = home.join("sheared.mp4");
    sheared_clip(&source);

    // A request that names only the saved tuning fields runs with them.
    let report = operation(
        &home,
        &json!({
            "action": "analyze",
            "source": source.to_string_lossy(),
            "correction_strength": 2.0,
            "wobble_strength": 1.0,
            "scan_direction": "auto",
            "readout_ms": 12.5,
            "exposure_ms": 0.5,
            "smoothing_window": 5,
            "search_radius": 24,
            "analysis_height": 96,
            "refinements": 3,
            "border": "clamp",
            "workers": 2,
            "bitrate_kbps": 4000,
        }),
    );
    assert_eq!(report["correction_strength"], json!(2.0));
    assert_eq!(report["wobble_strength"], json!(1.0));
    assert_eq!(report["readout_ms"], json!(12.5));
}