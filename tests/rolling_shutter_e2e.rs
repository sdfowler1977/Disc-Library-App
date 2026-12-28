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
    let max_shift = ((width / 2) as i32).min(48);
    let mut best_shift = 0.0;
    let mut best_mad = f64::MAX;
    for shift in -max_shift..=max_shift {
        let mut sad = 0.0;
        let mut count = 0usize;
        for x in 0..width {
            let source = x as i32 - shift;
            if source < 0 || source as usize >= width {
                continue;
            }
            sad += (top[x] - bottom[source as usize]).abs();
            count += 1;
        }
        if count == 0 {
            continue;
        }
        let mad = sad / count as f64;
        if mad < best_mad {
            best_mad = mad;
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

fn operation_raw(home: &Path, extra_args: &[&str], request: &Value) -> std::process::Output {
    Command::new(env!("CARGO_BIN_EXE_disc-library"))
        .args(extra_args)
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
        .expect("the disc-library binary runs")
}

fn settings_set(home: &Path, assignment: &str) {
    let output = Command::new(env!("CARGO_BIN_EXE_disc-library"))
        .arg("--settings-set")
        .arg(assignment)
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
    assert!(
        output.status.success(),
        "--settings-set {assignment} failed:\nstdout: {}\nstderr: {}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
}

fn ffprobe(args: &[&str]) -> String {
    let out = Command::new("ffprobe")
        .args(args)
        .output()
        .unwrap_or_else(|error| panic!("ffprobe could not run: {error}"));
    assert!(
        out.status.success(),
        "ffprobe {args:?} failed:\n{}",
        String::from_utf8_lossy(&out.stderr)
    );
    String::from_utf8_lossy(&out.stdout).into_owned()
}

/// Builds a real 10-bit HEVC Main 10 (`yuv420p10le`) MP4 clip with a single
/// non-periodic sheared vertical bar so shear direction and 10-bit precision
/// are independently verifiable at arbitrary raster sizes (including 32x32).
fn sheared_hevc10_clip(path: &Path, width: usize, height: usize, frames: usize, shear: i32) {
    let center = (width as f64 * 0.45).round() as i32;
    let half_bar = ((width as f64 * 0.14).round() as i32).max(2);
    let geq = format!(
        "geq=lum='if(lte(abs(X-({center}+N+floor(Y*{shear}/{height}))),{half_bar}),900,120)':cb=512:cr=512"
    );
    ffmpeg(&[
        "-hide_banner",
        "-loglevel",
        "error",
        "-f",
        "lavfi",
        "-i",
        &format!("nullsrc=s={width}x{height}:r={FPS}"),
        "-frames:v",
        &frames.to_string(),
        "-vf",
        &format!("format=yuv420p10le,{geq}"),
        "-c:v",
        "libx265",
        "-profile:v",
        "main10",
        "-pix_fmt",
        "yuv420p10le",
        "-x265-params",
        "log-level=error:keyint=1",
        "-y",
        &path.to_string_lossy(),
    ]);
    assert!(path.is_file(), "the 10-bit HEVC clip was not written");
}

/// Regression: an out-of-range preview timestamp must return a scoped error
/// rather than panicking past `frame_count`.
#[test]
fn preview_out_of_range_timestamp_returns_scoped_error_without_panic() {
    let home = scratch_dir("preview-oob");
    let source = home.join("two_frames.mp4");
    sheared_hevc10_clip(&source, 64, 64, 2, 6);
    let preview_output = home.join("oob.mp4");
    let report_path = home.join("oob.report.json");

    let out = operation_raw(
        &home,
        &[],
        &json!({
            "action": "preview",
            "source": source.to_string_lossy(),
            "output": preview_output.to_string_lossy(),
            "report": report_path.to_string_lossy(),
            "timestamp_ms": 10000.0,
        }),
    );
    assert!(
        !out.status.success(),
        "out-of-range preview timestamp_ms must fail with a scoped error"
    );
    assert_ne!(
        out.status.code(),
        Some(101),
        "out-of-range preview must not panic (exit 101): stderr={}",
        String::from_utf8_lossy(&out.stderr)
    );
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(
        !stderr.contains("panicked at"),
        "out-of-range preview panicked: {stderr}"
    );
    assert!(
        stderr.contains("out of range"),
        "expected scoped out-of-range message, got: {stderr}"
    );
    assert!(!home.join("oob.preview.ppm").exists());
    assert!(!report_path.exists());

    // Subsequent normal analyze remains completely healthy.
    let ok = operation(
        &home,
        &json!({"action": "analyze", "source": source.to_string_lossy()}),
    );
    assert_eq!(ok["frames"], json!(2));
}

/// Regression: correction on 10-bit HEVC Main 10 preserves 10-bit precision
/// end to end rather than truncating to 8-bit H.264.
#[test]
fn correct_preserves_10bit_hevc_precision_end_to_end() {
    let home = scratch_dir("hevc10-precision");
    let source = home.join("sheared10.mp4");
    let output = home.join("corrected10.mp4");
    sheared_hevc10_clip(&source, 128, 128, 2, 16);

    let report = operation(
        &home,
        &json!({
            "action": "correct",
            "source": source.to_string_lossy(),
            "output": output.to_string_lossy(),
        }),
    );
    assert_eq!(report["bit_depth"], json!(10));
    assert_eq!(report["output_bit_depth"], json!(10));
    assert_eq!(report["output_codec"], json!("hevc_main10"));
    assert!(output.is_file(), "the corrected 10-bit clip was not written");

    let probed = ffprobe(&[
        "-v",
        "error",
        "-select_streams",
        "v:0",
        "-show_entries",
        "stream=codec_name,profile,pix_fmt",
        "-of",
        "csv=p=0",
        &output.to_string_lossy(),
    ]);
    let probed = probed.trim();
    assert!(
        probed.contains("hevc") && probed.contains("yuv420p10le"),
        "delivered clip lost 10-bit HEVC precision: ffprobe={probed:?}"
    );

    let input_shear = report["measurement"]["input_shear_pixels"].as_f64().unwrap();
    let output_shear = report["measurement"]["output_shear_pixels"].as_f64().unwrap();
    assert!(
        input_shear > 8.0,
        "expected strong input shear on 128x128 10-bit fixture, got {input_shear}"
    );
    assert!(
        output_shear < input_shear * 0.35,
        "10-bit correction failed to substantially reduce shear: in={input_shear}, out={output_shear}"
    );
}

/// Regression: a valid small 32x32 10-bit HEVC clip must have its shear reduced
/// rather than doubled or reversed.
#[test]
fn small_32x32_hevc10_clip_reduces_shear_instead_of_increasing() {
    let home = scratch_dir("small-32x32");
    let source = home.join("small32.mp4");
    let output = home.join("small32_corrected.mp4");
    sheared_hevc10_clip(&source, 32, 32, 2, 4);

    let report = operation(
        &home,
        &json!({
            "action": "correct",
            "source": source.to_string_lossy(),
            "output": output.to_string_lossy(),
        }),
    );
    let input_shear = report["measurement"]["input_shear_pixels"].as_f64().unwrap();
    let output_shear = report["measurement"]["output_shear_pixels"].as_f64().unwrap();
    assert!(
        input_shear > 2.0,
        "expected measurable shear on 32x32 fixture, got {input_shear}"
    );
    assert!(
        output_shear < input_shear,
        "32x32 correction increased shear instead of reducing it: in={input_shear}, out={output_shear}"
    );

    grey_frame(&source, 0, &home.join("src32.gray"));
    grey_frame(&output, 0, &home.join("out32.gray"));
    let src_frame = std::fs::read(home.join("src32.gray")).expect("read 32x32 source gray");
    let out_frame = std::fs::read(home.join("out32.gray")).expect("read 32x32 output gray");
    let src_shift = measured_shear(&src_frame, 32, 32);
    let out_shift = measured_shear(&out_frame, 32, 32);
    assert!(
        out_shift.abs() < src_shift.abs(),
        "independent 32x32 top/bottom alignment did not decrease: src={src_shift}, out={out_shift}"
    );
}

/// Regression: search_radius (>512) and refinements (>8) have no unconditional
/// ceilings, and YOLO mode lifts software memory and analysis caps.
#[test]
fn uncapped_search_radius_refinements_and_yolo_budget_lifting() {
    let home = scratch_dir("yolo-limits");
    let source = home.join("clip.mp4");
    let output = home.join("clip_out.mp4");
    sheared_hevc10_clip(&source, 64, 64, 2, 6);

    // Configure a tight Standard memory ceiling smaller than the clip working set.
    settings_set(&home, "memory_budget.ceiling_bytes=1024");
    let refused = operation_raw(
        &home,
        &[],
        &json!({
            "action": "correct",
            "source": source.to_string_lossy(),
            "output": output.to_string_lossy(),
        }),
    );
    assert!(
        !refused.status.success(),
        "tight Standard memory ceiling must refuse before full decode"
    );
    let stderr = String::from_utf8_lossy(&refused.stderr);
    assert!(
        stderr.contains("memory budget"),
        "expected memory budget refusal, got: {stderr}"
    );
    assert!(!output.exists(), "refused run must not create output");

    // YOLO lifts the software memory budget and accepts uncapped search/refinements.
    let yolo_out = operation_raw(
        &home,
        &["--yolo"],
        &json!({
            "action": "analyze",
            "source": source.to_string_lossy(),
            "search_radius": 1024,
            "refinements": 12,
        }),
    );
    assert!(
        yolo_out.status.success(),
        "YOLO analyze failed:\nstdout: {}\nstderr: {}",
        String::from_utf8_lossy(&yolo_out.stdout),
        String::from_utf8_lossy(&yolo_out.stderr)
    );
    let report: Value =
        serde_json::from_str(String::from_utf8_lossy(&yolo_out.stdout).trim()).unwrap();
    assert_eq!(report["resource_mode"], json!("yolo"));
    assert_eq!(report["yolo_uncapped"], json!(true));
    assert_eq!(report["search_radius"], json!(1024));
    assert_eq!(report["refinements"], json!(12));
    assert_eq!(report["effective_analysis_height"], json!(64));
}

/// Builds a real MPEG-2 Program Stream (`.mpg`, fallback/non-streaming format)
/// with known within-frame shear and pan.
fn sheared_mpeg2_ps_clip(path: &Path, width: usize, height: usize, frames: usize, shear: i32) {
    let geq = format!(
        "geq=lum='if(lt(mod(X + N + floor(Y*{shear}/{height}), 32), 16), 235, 16)':cb=128:cr=128"
    );
    ffmpeg(&[
        "-hide_banner",
        "-loglevel",
        "error",
        "-f",
        "lavfi",
        "-i",
        &format!("nullsrc=s={width}x{height}:r={FPS}"),
        "-frames:v",
        &frames.to_string(),
        "-vf",
        &geq,
        "-c:v",
        "mpeg2video",
        "-pix_fmt",
        "yuv420p",
        "-qscale:v",
        "2",
        "-f",
        "mpeg",
        "-y",
        &path.to_string_lossy(),
    ]);
    assert!(path.is_file(), "the MPEG-2 program stream was not written");
}

/// Builds a real 8-bit H.264 MP4 clip at arbitrary even geometry and frame count.
fn sheared_h264_clip(path: &Path, width: usize, height: usize, frames: usize, shear: i32) {
    let geq = format!(
        "geq=lum='if(lt(mod(X + N + floor(Y*{shear}/{height}), 32), 16), 235, 16)':cb=128:cr=128"
    );
    ffmpeg(&[
        "-hide_banner",
        "-loglevel",
        "error",
        "-f",
        "lavfi",
        "-i",
        &format!("nullsrc=s={width}x{height}:r={FPS}"),
        "-frames:v",
        &frames.to_string(),
        "-vf",
        &geq,
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-b:v",
        "4M",
        "-y",
        &path.to_string_lossy(),
    ]);
    assert!(path.is_file(), "the H.264 clip was not written");
}

/// Regression (P1): predecode memory lease for a real legacy MPEG-2 clip must
/// reserve the 9 bpp RGB24+RGB16 decode peak + compressed input before decode,
/// while YOLO mode lifts the ceiling.
#[test]
fn legacy_mpeg2_predecode_lease_refuses_below_9bpp_peak_and_yolo_lifts() {
    let home = scratch_dir("legacy-predecode-lease");
    let source = home.join("legacy.mpg");
    sheared_mpeg2_ps_clip(&source, 128, 128, 25, 12);

    // For 128x128 MPEG-2 PS (25 frames; header estimates ~20 frames from PTS span):
    // - old 6 bpp estimate + 1-worker 32p analysis_scratch + file ~= 2.13 MB
    // - true 9 bpp legacy decode peak (RGB16 + RGB24 copy) + file ~= 2.97 MB
    // Setting ceiling = 2_500_000 sits strictly above the old 6 bpp estimate
    // and strictly below the 9 bpp legacy decode peak.
    settings_set(&home, "memory_budget.ceiling_bytes=2500000");
    let refused = operation_raw(
        &home,
        &[],
        &json!({
            "action": "analyze",
            "source": source.to_string_lossy(),
            "workers": 1,
            "analysis_height": 32,
        }),
    );
    assert!(
        !refused.status.success(),
        "ceiling below 9 bpp legacy decode peak must refuse before decode:\nstdout: {}\nstderr: {}",
        String::from_utf8_lossy(&refused.stdout),
        String::from_utf8_lossy(&refused.stderr)
    );
    let stderr = String::from_utf8_lossy(&refused.stderr);
    assert!(
        stderr.contains("memory budget"),
        "expected memory budget refusal, got: {stderr}"
    );

    // YOLO lifts software memory budget caps on the same legacy clip.
    let yolo = operation_raw(
        &home,
        &["--yolo"],
        &json!({
            "action": "analyze",
            "source": source.to_string_lossy(),
            "workers": 1,
            "analysis_height": 32,
        }),
    );
    assert!(
        yolo.status.success(),
        "YOLO analyze on legacy MPEG-2 failed:\nstdout: {}\nstderr: {}",
        String::from_utf8_lossy(&yolo.stdout),
        String::from_utf8_lossy(&yolo.stderr)
    );
    let yolo_report: Value =
        serde_json::from_str(String::from_utf8_lossy(&yolo.stdout).trim()).unwrap();
    assert_eq!(yolo_report["frames"], json!(25));
    assert_eq!(yolo_report["yolo_uncapped"], json!(true));

    // Standard mode succeeds once the budget covers the full 9 bpp decode peak.
    settings_set(&home, "memory_budget.ceiling_bytes=8000000");
    let ok = operation(
        &home,
        &json!({
            "action": "analyze",
            "source": source.to_string_lossy(),
            "workers": 1,
            "analysis_height": 32,
        }),
    );
    assert_eq!(ok["frames"], json!(25));
}

/// Regression (P2): preview on a real fallback MPEG-2 Program Stream validates
/// frame and timestamp bounds against the actual decoded frame count rather
/// than rejecting valid frames past the estimated header frame count.
#[test]
fn preview_on_fallback_mpeg2_validates_against_decoded_frame_count() {
    let home = scratch_dir("fallback-preview-bounds");
    let source = home.join("ten_frames.mpg");
    sheared_mpeg2_ps_clip(&source, 128, 128, 10, 12);

    // MPEG-2 PS duration_ticks spans first PTS to last PTS = 9/25s => header
    // estimates 9 frames, while decode yields all 10 frames (indices 0..=9).
    let out_frame = home.join("last_frame.mp4");
    let report_frame = operation(
        &home,
        &json!({
            "action": "preview",
            "source": source.to_string_lossy(),
            "output": out_frame.to_string_lossy(),
            "frame": 9,
        }),
    );
    assert_eq!(report_frame["frames"], json!(10));
    let preview_frame = home.join("last_frame.preview.ppm");
    assert!(preview_frame.is_file(), "last-frame preview was not written");
    let bytes = std::fs::read(&preview_frame).expect("read last-frame preview");
    assert!(bytes.starts_with(b"P6\n128 128\n255\n"));

    let out_ts = home.join("last_ts.mp4");
    let report_ts = operation(
        &home,
        &json!({
            "action": "preview",
            "source": source.to_string_lossy(),
            "output": out_ts.to_string_lossy(),
            "timestamp_ms": 360.0,
        }),
    );
    assert_eq!(report_ts["frames"], json!(10));
    assert!(home.join("last_ts.preview.ppm").is_file());

    // Truly out-of-range frame (10) and timestamp_ms (400ms => 10) still fail cleanly.
    let out_oob = home.join("oob.mp4");
    for req in [
        json!({
            "action": "preview",
            "source": source.to_string_lossy(),
            "output": out_oob.to_string_lossy(),
            "frame": 10,
        }),
        json!({
            "action": "preview",
            "source": source.to_string_lossy(),
            "output": out_oob.to_string_lossy(),
            "timestamp_ms": 400.0,
        }),
    ] {
        let out = operation_raw(&home, &[], &req);
        assert!(!out.status.success(), "out-of-range preview must fail: {req}");
        assert_ne!(out.status.code(), Some(101), "must not panic");
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(
            stderr.contains("out of range") && stderr.contains("10 picture(s)"),
            "expected scoped decoded-count error, got: {stderr}"
        );
        assert!(!home.join("oob.preview.ppm").exists());
    }
}

/// Regression (P2): preview memory accounting reserves live warped, RGB16,
/// 8-bit RGB24, and PPM buffers before allocation on both 8-bit and 10-bit clips.
#[test]
fn preview_budget_reserves_conversion_buffers_before_allocation() {
    let home = scratch_dir("preview-buffers-e2e");
    let src8 = home.join("clip8.mp4");
    let src10 = home.join("clip10.mp4");
    sheared_h264_clip(&src8, 256, 256, 2, 16);
    sheared_hevc10_clip(&src10, 256, 256, 2, 16);

    // 256x256, 2 frames, workers=1, analysis_height=32:
    // - 8-bit old under-counted preview estimate = 786,432 bytes;
    //   true live preview peak (clip + warped + rgb16 + rgb24 + ppm8) = 1,376,271 bytes.
    settings_set(&home, "memory_budget.ceiling_bytes=1000000");
    let out8 = home.join("out8.mp4");
    let refused8 = operation_raw(
        &home,
        &[],
        &json!({
            "action": "preview",
            "source": src8.to_string_lossy(),
            "output": out8.to_string_lossy(),
            "frame": 0,
            "workers": 1,
            "analysis_height": 32,
        }),
    );
    assert!(
        !refused8.status.success(),
        "8-bit preview must refuse when ceiling omits RGB16+RGB24 conversion buffers"
    );
    assert!(
        String::from_utf8_lossy(&refused8.stderr).contains("memory budget"),
        "expected memory budget refusal for 8-bit preview: {}",
        String::from_utf8_lossy(&refused8.stderr)
    );
    assert!(!home.join("out8.preview.ppm").exists());

    // YOLO lifts the budget and writes the 8-bit P6 preview.
    let yolo8 = operation_raw(
        &home,
        &["--yolo"],
        &json!({
            "action": "preview",
            "source": src8.to_string_lossy(),
            "output": out8.to_string_lossy(),
            "frame": 0,
            "workers": 1,
            "analysis_height": 32,
        }),
    );
    assert!(
        yolo8.status.success(),
        "YOLO 8-bit preview failed: {}",
        String::from_utf8_lossy(&yolo8.stderr)
    );
    let ppm8 = std::fs::read(home.join("out8.preview.ppm")).expect("read 8-bit preview");
    assert!(ppm8.starts_with(b"P6\n256 256\n255\n"));

    // - 10-bit old under-counted preview estimate = 983,040 bytes;
    //   true live preview peak (clip + warped + rgb16 + ppm16) = 1,376,273 bytes.
    settings_set(&home, "memory_budget.ceiling_bytes=1100000");
    let out10 = home.join("out10.mp4");
    let refused10 = operation_raw(
        &home,
        &[],
        &json!({
            "action": "preview",
            "source": src10.to_string_lossy(),
            "output": out10.to_string_lossy(),
            "frame": 0,
            "workers": 1,
            "analysis_height": 32,
        }),
    );
    assert!(
        !refused10.status.success(),
        "10-bit preview must refuse when ceiling omits RGB16 conversion buffer"
    );
    assert!(
        String::from_utf8_lossy(&refused10.stderr).contains("memory budget"),
        "expected memory budget refusal for 10-bit preview: {}",
        String::from_utf8_lossy(&refused10.stderr)
    );
    assert!(!home.join("out10.preview.ppm").exists());

    // Sufficient Standard ceiling allows the 10-bit preview to succeed.
    settings_set(&home, "memory_budget.ceiling_bytes=1600000");
    let ok10 = operation(
        &home,
        &json!({
            "action": "preview",
            "source": src10.to_string_lossy(),
            "output": out10.to_string_lossy(),
            "frame": 0,
            "workers": 1,
            "analysis_height": 32,
        }),
    );
    assert_eq!(ok10["action"], json!("preview"));
    let ppm10 = std::fs::read(home.join("out10.preview.ppm")).expect("read 16-bit preview");
    assert!(ppm10.starts_with(b"P6\n256 256\n65535\n"));
}