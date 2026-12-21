//! Optional photographic comparison. Run with QUALITY_PHOTO_PPM pointing to
//! the P6 source image; the sample data stays outside the product tree.

#[path = "../crates/disc-os-ffi/src/compute/half.rs"]
mod half;
#[path = "../crates/disc-os-ffi/src/compute/interpolation.rs"]
mod interpolation;

fn compare(reference: &[u8], output: &[u8]) -> (f64, f64) {
    let n = reference.len() as f64;
    let mse = reference
        .iter()
        .zip(output)
        .map(|(a, b)| {
            let d = f64::from(*a) - f64::from(*b);
            d * d
        })
        .sum::<f64>()
        / n;
    let psnr = 10.0 * (255.0 * 255.0 / mse).log10();
    let ma = reference.iter().map(|x| f64::from(*x)).sum::<f64>() / n;
    let mb = output.iter().map(|x| f64::from(*x)).sum::<f64>() / n;
    let (mut va, mut vb, mut cov) = (0.0, 0.0, 0.0);
    for (a, b) in reference.iter().zip(output) {
        let da = f64::from(*a) - ma;
        let db = f64::from(*b) - mb;
        va += da * da;
        vb += db * db;
        cov += da * db;
    }
    va /= n;
    vb /= n;
    cov /= n;
    let ssim = ((2.0 * ma * mb + 6.5025) * (2.0 * cov + 58.5225))
        / ((ma * ma + mb * mb + 6.5025) * (va + vb + 58.5225));
    (psnr, ssim)
}

#[test]
#[ignore = "requires an explicitly supplied published P6 photograph"]
fn photographic_area_downsample_comparison() {
    let path = std::env::var("QUALITY_PHOTO_PPM").expect("set QUALITY_PHOTO_PPM");
    let bytes = std::fs::read(path).unwrap();
    let mut lines = bytes.splitn(4, |&b| b == b'\n');
    assert_eq!(lines.next().unwrap(), b"P6");
    let (width, height) = std::str::from_utf8(lines.next().unwrap())
        .unwrap()
        .split_once(' ')
        .unwrap();
    let w = width.parse::<usize>().unwrap();
    let height = height.parse::<usize>().unwrap();
    assert_eq!(lines.next().unwrap(), b"255");
    let rgb = lines.next().unwrap();
    assert_eq!(rgb.len(), w * height * 3);
    assert!(w >= 2 && w % 2 == 0 && height >= 2);
    // An unmatched final scanline has no complete two-row sample.
    let h = height - height % 2;
    let reference = &rgb[..w * h * 3];
    let (sw, sh) = (w / 2, h / 2);
    let mut small = vec![0u8; sw * sh * 3];
    for y in 0..sh {
        for x in 0..sw {
            for c in 0..3 {
                let sum: u16 = (0..2)
                    .flat_map(|dy| {
                        (0..2).map(move |dx| {
                            reference[((2 * y + dy) * w + 2 * x + dx) * 3 + c] as u16
                        })
                    })
                    .sum();
                small[(y * sw + x) * 3 + c] = ((sum + 2) / 4) as u8;
            }
        }
    }
    let mut old = vec![0u8; reference.len()];
    let mut new = old.clone();
    let mut reference_cubic = old.clone();
    let phases = [
        interpolation::phase_weights(0, 2),
        interpolation::phase_weights(1, 2),
    ];
    for y in 0..h {
        for x in 0..w {
            for c in 0..3 {
                let wx = if x % 2 == 0 {
                    [0.25, 0.75, 0.0]
                } else {
                    [0.0, 0.75, 0.25]
                };
                let wy = if y % 2 == 0 {
                    [0.25, 0.75, 0.0]
                } else {
                    [0.0, 0.75, 0.25]
                };
                let mut old_v = 0.0f32;
                for ky in 0..3 {
                    for kx in 0..3 {
                        let sx = (x / 2 + kx).clamp(1, sw);
                        let sy = (y / 2 + ky).clamp(1, sh);
                        old_v += wx[kx]
                            * wy[ky]
                            * half::from_f16(half::to_f16(
                                f32::from(small[((sy - 1) * sw + sx - 1) * 3 + c]) / 255.0,
                            ));
                    }
                }
                old[(y * w + x) * 3 + c] = (half::from_f16(half::to_f16(old_v)) * 255.0)
                    .round()
                    .clamp(0.0, 255.0) as u8;
                let mut new_v = 0.0f32;
                let mut full = 0.0f32;
                for ky in 0..5 {
                    for kx in 0..5 {
                        let sx = (x / 2) as isize + kx as isize - 2;
                        let sy = (y / 2) as isize + ky as isize - 2;
                        let sx = sx.clamp(0, sw as isize - 1) as usize;
                        let sy = sy.clamp(0, sh as isize - 1) as usize;
                        let coefficient =
                            half::from_f16(half::to_f16(phases[y % 2][ky] * phases[x % 2][kx]));
                        let input = half::from_f16(half::to_f16(
                            f32::from(small[(sy * sw + sx) * 3 + c]) / 255.0,
                        ));
                        new_v += coefficient * input;
                        full += phases[y % 2][ky]
                            * phases[x % 2][kx]
                            * f32::from(small[(sy * sw + sx) * 3 + c]);
                    }
                }
                new[(y * w + x) * 3 + c] = (half::from_f16(half::to_f16(new_v)) * 255.0)
                    .round()
                    .clamp(0.0, 255.0) as u8;
                reference_cubic[(y * w + x) * 3 + c] = full.round().clamp(0., 255.) as u8;
            }
        }
    }
    let old_score = compare(reference, &old);
    let new_score = compare(reference, &new);
    eprintln!("PHOTO_2X old: PSNR {:.4} dB, global SSIM {:.6}; bicubic FP16-coefficient host estimate: PSNR {:.4} dB, global SSIM {:.6}",old_score.0,old_score.1,new_score.0,new_score.1);
    let full_score = compare(reference, &reference_cubic);
    eprintln!(
        "Full precision bicubic PSNR {:.4} dB, global SSIM {:.6}",
        full_score.0, full_score.1
    );
    if let Ok(device) = std::env::var("QUALITY_DEVICE") {
        assert!(matches!(device.as_str(), "gpu" | "npu" | "dsp"));
        let dir = std::env::temp_dir().join(format!(
            "photo-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir(&dir).unwrap();
        let input = dir.join("input.ppm");
        let mut source = format!("P6\n{sw} {sh}\n255\n").into_bytes();
        source.extend_from_slice(&small);
        std::fs::write(&input, source).unwrap();
        let result = std::process::Command::new(env!("CARGO_BIN_EXE_disc-library"))
            .env("DISC_LIBRARY_DATA", &dir)
            .args([
                "--accelerator",
                &device,
                "--accel-tile",
                "192",
                "--accel-bench",
            ])
            .arg(input)
            .arg("--out")
            .arg(&dir)
            .args(["--scale", "2"])
            .output()
            .unwrap();
        assert!(
            result.status.success(),
            "{}",
            String::from_utf8_lossy(&result.stderr)
        );
        let receipt: serde_json::Value = serde_json::from_slice(&result.stdout).unwrap();
        assert_eq!(receipt["active_backend"], device, "{receipt}");
        assert!(receipt["device_tile_count"].as_u64().unwrap() > 0);
        assert_eq!(receipt["cpu_tile_count"], 0);
        let frame = std::fs::read(dir.join("frame.ppm")).unwrap();
        let header = format!("P6\n{w} {h}\n255\n");
        let actual = frame.strip_prefix(header.as_bytes()).unwrap();
        assert_eq!(actual.len(), reference.len());
        let measured = compare(reference, actual);
        eprintln!(
            "{device} readback PSNR {:.4} dB, global SSIM {:.6}",
            measured.0, measured.1
        );
        assert!(actual
            .iter()
            .zip(&reference_cubic)
            .all(|(a, b)| a.abs_diff(*b) <= 1));
        assert!(measured.0 > old_score.0 && measured.1 > old_score.1);
    }
    assert!(new_score.0 > old_score.0 && new_score.1 > old_score.1);
    assert!(new
        .iter()
        .zip(reference_cubic)
        .all(|(a, b)| a.abs_diff(b) <= 1));
    assert!(old_score.0.is_finite() && new_score.0.is_finite());
}
