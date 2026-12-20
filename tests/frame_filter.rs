use std::{
    fs,
    process::Command,
    time::{SystemTime, UNIX_EPOCH},
};

#[test]
fn explicit_cpu_filter_runs_in_the_file_upscale_operation() {
    let nonce = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let dir = std::env::temp_dir().join(format!("frame-filter-{}-{nonce}", std::process::id()));
    fs::create_dir(&dir).unwrap();
    let app_data = dir.join("app-data");
    fs::create_dir(&app_data).unwrap();
    let input = dir.join("input.rgb");
    let first = dir.join("first.rgb");
    let second = dir.join("second.rgb");
    let mut pixels = Vec::new();
    for y in 0..8u8 {
        for x in 0..8u8 {
            pixels.extend_from_slice(&[x * 27, y * 29, (x ^ y) * 25]);
        }
    }
    pixels[(4 * 8 + 4) * 3] = 255;
    fs::write(&input, pixels).unwrap();
    for output in [&first, &second] {
        let run = Command::new(env!("CARGO_BIN_EXE_disc-library"))
            .env("DISC_LIBRARY_DATA", &app_data)
            .args(["--accelerator", "cpu", "--upscale"])
            .arg(&input)
            .arg(output)
            .args(["8x8", "16x16", "--no-denoise", "--no-sharpen"])
            .output()
            .unwrap();
        assert!(
            run.status.success(),
            "{}",
            String::from_utf8_lossy(&run.stderr)
        );
        assert!(String::from_utf8_lossy(&run.stdout).contains("fixed compute filter ran on cpu"));
    }
    let a = fs::read(first).unwrap();
    let b = fs::read(second).unwrap();
    assert_eq!(a.len(), 16 * 16 * 3);
    assert_eq!(a, b);
    let denoised = dir.join("denoised.rgb");
    let run = Command::new(env!("CARGO_BIN_EXE_disc-library"))
        .env("DISC_LIBRARY_DATA", &app_data)
        .args(["--accelerator", "cpu", "--upscale"])
        .arg(&input)
        .arg(&denoised)
        .args(["8x8", "16x16", "--denoise", "--no-sharpen"])
        .output()
        .unwrap();
    assert!(
        run.status.success(),
        "{}",
        String::from_utf8_lossy(&run.stderr)
    );
    let clean = fs::read(denoised).unwrap();
    assert_eq!(clean.len(), a.len());
    assert_ne!(
        clean, a,
        "the denoise operation must affect the delivered frame"
    );
    let _ = fs::remove_dir_all(dir);
}
