use std::{
    fs,
    process::Command,
    time::{SystemTime, UNIX_EPOCH},
};

#[test]
fn cpu_selection_preserves_file_upscale_pixels_without_implicit_filter() {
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
        assert!(!String::from_utf8_lossy(&run.stdout).contains("fixed compute filter"));
    }
    let a = fs::read(first).unwrap();
    let b = fs::read(second).unwrap();
    assert_eq!(a.len(), 16 * 16 * 3);
    assert_eq!(a, b);
    let automatic = dir.join("automatic.rgb");
    let run = Command::new(env!("CARGO_BIN_EXE_disc-library"))
        .env("DISC_LIBRARY_DATA", &app_data)
        .args(["--accelerator", "auto", "--upscale"])
        .arg(&input)
        .arg(&automatic)
        .args(["8x8", "16x16", "--no-denoise", "--no-sharpen"])
        .output()
        .unwrap();
    assert!(
        run.status.success(),
        "{}",
        String::from_utf8_lossy(&run.stderr)
    );
    if !String::from_utf8_lossy(&run.stdout).contains("2x enlargement ran on") {
        assert_eq!(a, fs::read(automatic).unwrap());
    }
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

#[test]
fn loaded_signed_model_non_square_and_unbounded_tile_options() {
    let nonce = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let dir = std::env::temp_dir().join(format!("model-frame-{}-{nonce}", std::process::id()));
    fs::create_dir(&dir).unwrap();
    let mut weights = vec![0f32; 12 * 3 * 9];
    for channel in 0..3 {
        for subpixel in 0..4 {
            weights[((channel * 4 + subpixel) * 3 + channel) * 9 + 4] =
                if channel == 1 { -0.25 } else { 0.25 };
        }
    }
    let mut data = Vec::new();
    for value in weights {
        data.extend_from_slice(&value.to_le_bytes());
    }
    let weight_bytes = data.len();
    data.extend_from_slice(&[0u8; 48]);
    let header = serde_json::json!({
        "body.0.weight":{"dtype":"F32","shape":[12,3,3,3],"data_offsets":[0,weight_bytes]},
        "body.0.bias":{"dtype":"F32","shape":[12],"data_offsets":[weight_bytes,data.len()]}
    })
    .to_string();
    let mut model = (header.len() as u64).to_le_bytes().to_vec();
    model.extend_from_slice(header.as_bytes());
    model.extend_from_slice(&data);
    let model_path = dir.join("weights.safetensors");
    fs::write(&model_path, model).unwrap();
    let input = dir.join("input.rgb");
    let pixels: Vec<u8> = (0..15)
        .flat_map(|i| [40 + i * 4, 80 + i * 4, 120 + i * 4])
        .collect();
    fs::write(&input, &pixels).unwrap();
    let mut expected = Vec::new();
    for y in 0..6 {
        for x in 0..10 {
            for c in 0..3 {
                let sample = pixels[((y / 2) * 5 + x / 2) * 3 + c];
                expected.push((sample as f32 * if c == 1 { 0.75 } else { 1.25 }).round() as u8);
            }
        }
    }
    for (route, tile, halo) in [
        ("cpu", "2", "1"),
        ("cpu", "9223372036854775807", "9223372036854775807"),
        ("dsp", "9223372036854775807", "9223372036854775807"),
    ] {
        let output = dir.join(format!("{route}-{tile}.rgb"));
        let run = Command::new(env!("CARGO_BIN_EXE_disc-library"))
            .env("DISC_LIBRARY_DATA", &dir)
            .args([
                "--accelerator",
                route,
                "--accel-tile",
                tile,
                "--accel-halo",
                halo,
                "--upscale",
            ])
            .arg(&input)
            .arg(&output)
            .args(["5x3", "10x6", "--weights"])
            .arg(&model_path)
            .args(["--no-denoise", "--no-sharpen", "--grain-mode", "off"])
            .output()
            .unwrap();
        assert!(
            run.status.success(),
            "{}",
            String::from_utf8_lossy(&run.stderr)
        );
        let actual = fs::read(output).unwrap();
        assert_eq!(actual.len(), expected.len());
        assert!(
            actual
                .iter()
                .zip(&expected)
                .all(|(a, b)| a.abs_diff(*b) <= 1),
            "signed model output mismatch: {:?}",
            actual
        );
        let report = String::from_utf8_lossy(&run.stdout);
        assert!(report.contains("model backend"), "{report}");
        if route == "cpu" {
            assert!(!report.contains("fell back"), "{report}");
        }
    }
}
