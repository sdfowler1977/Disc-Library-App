//! Public safety and signal-integrity checks for the scope operation.
use serde_json::{json, Value};
use std::{
    fs,
    path::{Path, PathBuf},
    process::Command,
    sync::atomic::{AtomicU64, Ordering},
};

struct Scratch(PathBuf);
impl Scratch {
    fn new() -> Self {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let path = std::env::temp_dir().join(format!(
            "scope-integrity-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir(&path).unwrap();
        Self(path)
    }
    fn path(&self) -> &Path {
        &self.0
    }
}
impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}
fn run(dir: &Path, request: Value) -> std::process::Output {
    Command::new(env!("CARGO_BIN_EXE_disc-library"))
        .env("DISC_LIBRARY_DATA", dir)
        .current_dir(dir)
        .args(["--color-scopes", &request.to_string()])
        .output()
        .unwrap()
}
fn success(dir: &Path, request: Value) -> Value {
    let output = run(dir, request);
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    serde_json::from_slice(&output.stdout).unwrap()
}
fn ppm(
    dir: &Path,
    name: &str,
    width: usize,
    height: usize,
    max: u16,
    samples: &[[u16; 3]],
) -> PathBuf {
    assert_eq!(samples.len(), width * height);
    let path = dir.join(name);
    let mut bytes = format!("P6\n{width} {height}\n{max}\n").into_bytes();
    for pixel in samples {
        for channel in pixel {
            if max > 255 {
                bytes.extend_from_slice(&channel.to_be_bytes());
            } else {
                bytes.push(*channel as u8);
            }
        }
    }
    fs::write(&path, bytes).unwrap();
    path
}
fn ppm_samples(path: &Path) -> (u16, Vec<[u16; 3]>) {
    let bytes = fs::read(path).unwrap();
    let mut chunks = bytes.splitn(4, |byte| *byte == b'\n');
    assert_eq!(chunks.next(), Some(&b"P6"[..]));
    let dimensions = std::str::from_utf8(chunks.next().unwrap()).unwrap();
    let (w, h) = dimensions.split_once(' ').unwrap();
    let count = w.parse::<usize>().unwrap() * h.parse::<usize>().unwrap();
    let max = std::str::from_utf8(chunks.next().unwrap())
        .unwrap()
        .parse::<u16>()
        .unwrap();
    let body = chunks.next().unwrap();
    let stride = if max > 255 { 6 } else { 3 };
    assert_eq!(body.len(), count * stride);
    let samples = body
        .chunks_exact(stride)
        .map(|p| {
            if stride == 6 {
                [
                    u16::from_be_bytes([p[0], p[1]]),
                    u16::from_be_bytes([p[2], p[3]]),
                    u16::from_be_bytes([p[4], p[5]]),
                ]
            } else {
                [p[0] as u16, p[1] as u16, p[2] as u16]
            }
        })
        .collect();
    (max, samples)
}

#[test]
fn grade_precision_and_report_publication() {
    let dir = Scratch::new();
    let pixels = [[4660, 32768, 1], [4661, 32769, 2]];
    let source = ppm(dir.path(), "input.ppm", 2, 1, 65535, &pixels);
    let output = dir.path().join("graded.ppm");
    let report = dir.path().join("absent/report.json");
    let refusal = run(
        dir.path(),
        json!({"action":"grade", "source":source, "output":output, "report":report, "output_depth":16, "alpha":"preserve"}),
    );
    assert!(!refusal.status.success());
    assert!(!output.exists(), "failed report published the primary file");
    success(
        dir.path(),
        json!({"action":"grade", "source":source, "output":output, "output_depth":16, "alpha":"preserve"}),
    );
    assert_eq!(ppm_samples(&output), (65535, pixels.to_vec()));
    let eight = dir.path().join("delivery.ppm");
    success(
        dir.path(),
        json!({"action":"grade", "source":source, "output":eight, "output_depth":8, "alpha":"black"}),
    );
    assert_eq!(ppm_samples(&eight).0, 255);
}

#[test]
fn scopes_work_without_unrelated_widget_tree() {
    let dir = Scratch::new();
    let source = ppm(dir.path(), "input.ppm", 1, 1, 255, &[[20, 40, 60]]);
    assert!(!dir.path().join("design").exists());
    let answer = success(
        dir.path(),
        json!({"action":"measure", "source":source, "scopes":"parade"}),
    );
    assert_eq!(answer["scopes"]["parade"]["red"]["statistics"]["count"], 1);
}

#[test]
fn neutral_hue_and_worker_receipt_are_deterministic() {
    let dir = Scratch::new();
    let mut pixels = vec![[255, 0, 0]; 64 * 32];
    pixels.extend(vec![[0, 255, 255]; 64 * 32]);
    let source = ppm(dir.path(), "balanced.ppm", 64, 64, 255, &pixels);
    let mut baseline = None;
    for workers in [1, 2, 4, 8] {
        let answer = success(
            dir.path(),
            json!({"action":"measure", "source":source, "scopes":"vectorscope", "workers":workers}),
        );
        let hue = answer["scopes"]["vectorscope"]["statistics"]["hue"]
            .as_f64()
            .expect("numeric hue");
        assert!(hue.is_finite());
        if let Some(expected) = baseline {
            assert_eq!(hue, expected);
        } else {
            baseline = Some(hue);
        }
    }
    let row = ppm(
        dir.path(),
        "row.ppm",
        2,
        1,
        255,
        &[[10, 20, 30], [40, 50, 60]],
    );
    let answer = success(
        dir.path(),
        json!({"action":"measure", "source":row, "scopes":"vectorscope", "workers":900}),
    );
    assert_eq!(answer["workers"], 1, "receipt must report useful workers");
}

#[test]
fn standalone_curve_works_and_large_lut_obeys_memory_ceiling() {
    let dir = Scratch::new();
    let source = ppm(dir.path(), "input.ppm", 1, 1, 255, &[[64, 128, 192]]);
    let lut = dir.path().join("curve.cube");
    fs::write(&lut, "LUT_1D_SIZE 2\n0 0 0\n1 1 1\n").unwrap();
    let answer = success(
        dir.path(),
        json!({"action":"grade", "source":source, "lut":lut, "output":dir.path().join("curve.ppm")}),
    );
    assert_eq!(answer["output_format"], "ppm");
    assert_eq!(
        ppm_samples(&dir.path().join("curve.ppm")).1,
        vec![[64, 128, 192]]
    );
    let large = dir.path().join("large.cube");
    success(
        dir.path(),
        json!({"action":"export_lut", "output":large, "lut_edge":17}),
    );
    let deep = ppm(
        dir.path(),
        "deep.ppm",
        2,
        1,
        65535,
        &[[4660, 32768, 1], [4661, 32769, 2]],
    );
    let copied = dir.path().join("deep-copy.ppm");
    success(
        dir.path(),
        json!({"action":"grade","source":deep,"output":copied,"lut":large}),
    );
    assert_eq!(fs::read(&deep).unwrap(), fs::read(copied).unwrap());
    let settings = Command::new(env!("CARGO_BIN_EXE_disc-library"))
        .env("DISC_LIBRARY_DATA", dir.path())
        .current_dir(dir.path())
        .args(["--settings-set", "memory_budget.ceiling_bytes=1024"])
        .output()
        .unwrap();
    assert!(
        settings.status.success(),
        "{}",
        String::from_utf8_lossy(&settings.stderr)
    );
    let output = dir.path().join("budgeted.ppm");
    let refusal = run(
        dir.path(),
        json!({"action":"grade", "source":source, "output":output, "lut":large, "workers":1}),
    );
    assert!(!refusal.status.success());
    assert!(!output.exists());
}
