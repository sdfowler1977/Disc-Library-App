use disc_library::denoise_grain::{process_rgb24, process_rgba, Mode};

#[test]
fn modes_change_real_pixels_and_preserve_alpha() {
    let width = 9;
    let height = 9;
    let mut source = vec![120u8; width * height * 4];
    for (index, pixel) in source.chunks_exact_mut(4).enumerate() {
        let noise = if index % 2 == 0 { 14 } else { 0 };
        pixel[0] += noise;
        pixel[1] += noise;
        pixel[2] += noise;
        pixel[3] = index as u8;
    }
    let mut off = source.clone();
    process_rgba(width, height, &mut off, Mode::Off).unwrap();
    assert_eq!(off, source);
    for mode in [Mode::Remove, Mode::Preserve, Mode::Synthesize] {
        let mut treated = source.clone();
        process_rgba(width, height, &mut treated, mode).unwrap();
        assert_ne!(treated, source);
        assert!(treated
            .chunks_exact(4)
            .zip(source.chunks_exact(4))
            .all(|(a, b)| a[3] == b[3]));
        let mut repeated = source.clone();
        process_rgba(width, height, &mut repeated, mode).unwrap();
        assert_eq!(treated, repeated);
    }
}

#[test]
fn rgb_geometry_and_mode_are_checked() {
    let mut rgb = vec![100u8; 3 * 3 * 3];
    process_rgb24(3, 3, &mut rgb, Mode::Remove).unwrap();
    assert!(process_rgb24(4, 3, &mut rgb, Mode::Remove).is_err());
    assert!(Mode::parse("unknown").is_err());
}

#[test]
fn persisted_mode_and_explicit_cli_override_reach_upscale() {
    use std::process::Command;
    let dir = std::env::temp_dir().join(format!(
        "grain-cli-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    std::fs::create_dir(&dir).unwrap();
    let run = |args: &[&str]| {
        Command::new(env!("CARGO_BIN_EXE_disc-library"))
            .env("DISC_LIBRARY_DATA", &dir)
            .args(args)
            .output()
            .unwrap()
    };
    let set = run(&["--settings-set", "denoise_grain.mode=remove"]);
    assert!(
        set.status.success(),
        "{}",
        String::from_utf8_lossy(&set.stderr)
    );
    let get = run(&["--settings-get", "denoise_grain.mode"]);
    assert!(String::from_utf8_lossy(&get.stdout).contains("\"value\":\"remove\""));
    let input = dir.join("input.rgb");
    let pixels: Vec<u8> = (0..81)
        .flat_map(|index| [if index % 2 == 0 { 128 } else { 144 }; 3])
        .collect();
    std::fs::write(&input, pixels).unwrap();
    let source = input.to_str().unwrap();
    let removed = dir.join("removed.rgb");
    let off = dir.join("off.rgb");
    let a = run(&[
        "--upscale",
        source,
        removed.to_str().unwrap(),
        "9x9",
        "18x18",
        "--cpu",
    ]);
    assert!(a.status.success(), "{}", String::from_utf8_lossy(&a.stderr));
    let b = run(&[
        "--upscale",
        source,
        off.to_str().unwrap(),
        "9x9",
        "18x18",
        "--cpu",
        "--grain-mode",
        "off",
    ]);
    assert!(b.status.success(), "{}", String::from_utf8_lossy(&b.stderr));
    assert_ne!(std::fs::read(removed).unwrap(), std::fs::read(off).unwrap());
    let tile = run(&["--settings-set", "accelerator_tile=64"]);
    assert!(
        tile.status.success(),
        "{}",
        String::from_utf8_lossy(&tile.stderr)
    );
    let tile_get = run(&["--settings-get", "accelerator_tile"]);
    assert!(String::from_utf8_lossy(&tile_get.stdout).contains("\"value\":64"));

    let missing = dir.join("missing.weights");
    let missing = missing.to_str().unwrap();
    let output = dir.join("invalid.rgb");
    let invalid = run(&[
        "--upscale",
        source,
        output.to_str().unwrap(),
        "9x9",
        "18x18",
        "--weights",
        missing,
    ]);
    assert!(!invalid.status.success());
    assert!(String::from_utf8_lossy(&invalid.stderr).contains("Weight file does not exist"));
    assert!(!output.exists());
    let pipeline = run(&[
        "--pipeline",
        source,
        output.to_str().unwrap(),
        "--weights",
        missing,
    ]);
    assert!(!pipeline.status.success());
    assert!(String::from_utf8_lossy(&pipeline.stderr).contains("Weight file does not exist"));
    assert!(!output.exists());
    let missing_arg = run(&[
        "--upscale",
        source,
        output.to_str().unwrap(),
        "9x9",
        "18x18",
        "--weights",
        "--grain-mode",
        "off",
    ]);
    assert!(!missing_arg.status.success());
    assert!(String::from_utf8_lossy(&missing_arg.stderr).contains("--weights requires a file path"));
}
