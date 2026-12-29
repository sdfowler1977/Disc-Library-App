use serde_json::{json, Value};
use std::{
    fs::{self, File, OpenOptions},
    io::{Read, Write},
    path::Path,
    time::Instant,
};

fn token(bytes: &[u8], pos: &mut usize) -> Result<String, String> {
    loop {
        while *pos < bytes.len() && bytes[*pos].is_ascii_whitespace() {
            *pos += 1;
        }
        if bytes.get(*pos) == Some(&b'#') {
            while *pos < bytes.len() && bytes[*pos] != b'\n' {
                *pos += 1;
            }
        } else {
            break;
        }
    }
    let start = *pos;
    while *pos < bytes.len() && !bytes[*pos].is_ascii_whitespace() && bytes[*pos] != b'#' {
        *pos += 1;
    }
    if start == *pos {
        return Err("Incomplete PPM header".into());
    }
    String::from_utf8(bytes[start..*pos].to_vec()).map_err(|e| e.to_string())
}

pub fn bench(
    input: &Path,
    out: &Path,
    scale: usize,
    request: Option<&crate::accelerator::Options>,
) -> Result<Value, String> {
    crate::accelerator::configuration_check()?;
    if scale == 0 {
        return Err("Scale must be positive".into());
    }
    let meta = input.symlink_metadata().map_err(|e| e.to_string())?;
    if !meta.file_type().is_file() {
        return Err("Input must be a regular file".into());
    }
    let mut bytes = Vec::new();
    bytes
        .try_reserve_exact(usize::try_from(meta.len()).map_err(|_| "Input too large")?)
        .map_err(|e| e.to_string())?;
    File::open(input)
        .and_then(|mut f| f.read_to_end(&mut bytes))
        .map_err(|e| e.to_string())?;
    let mut pos = 0;
    if token(&bytes, &mut pos)? != "P6" {
        return Err("Expected P6 PPM".into());
    }
    let width: usize = token(&bytes, &mut pos)?
        .parse()
        .map_err(|_| "Invalid width")?;
    let height: usize = token(&bytes, &mut pos)?
        .parse()
        .map_err(|_| "Invalid height")?;
    if token(&bytes, &mut pos)? != "255" {
        return Err("Expected eight-bit PPM".into());
    }
    if width == 0 || height == 0 {
        return Err("Empty frame".into());
    }
    if !bytes.get(pos).is_some_and(u8::is_ascii_whitespace) {
        return Err("Missing pixel separator".into());
    }
    pos += 1;
    if bytes.get(pos - 1) == Some(&b'\r') && bytes.get(pos) == Some(&b'\n') {
        pos += 1;
    }
    let count = width.checked_mul(height).ok_or("Frame size overflow")?;
    let length = count.checked_mul(3).ok_or("Frame size overflow")?;
    if bytes.len() != pos.checked_add(length).ok_or("Frame size overflow")? {
        return Err("PPM payload size mismatch".into());
    }
    let ow = width.checked_mul(scale).ok_or("Output size overflow")?;
    let oh = height.checked_mul(scale).ok_or("Output size overflow")?;
    let out_len = ow
        .checked_mul(oh)
        .and_then(|n| n.checked_mul(3))
        .ok_or("Output size overflow")?;
    let input_bytes = u64::try_from(length).map_err(|_| "Frame size overflow")?;
    let output_bytes = u64::try_from(out_len).map_err(|_| "Output size overflow")?;
    let resident_bytes = input_bytes
        .checked_mul(5)
        // Includes both the measured output and the full FP32 CPU reference.
        .and_then(|n| output_bytes.checked_mul(13).and_then(|m| n.checked_add(m)))
        .ok_or("Frame memory overflow")?;
    let policy = crate::memory_budget::shared_policy();
    if resident_bytes > policy.system_ceiling() {
        return Err(format!(
            "Frame exceeds {} memory budget ({resident_bytes} bytes needed, {} allowed)",
            policy.mode.label(),
            policy.system_ceiling()
        ));
    }
    let mut output = Vec::new();
    output
        .try_reserve_exact(out_len)
        .map_err(|e| e.to_string())?;
    output.resize(out_len, 0u8);
    let mut pixels = Vec::new();
    pixels
        .try_reserve_exact(length)
        .map_err(|e| e.to_string())?;
    for channel in 0..3 {
        pixels.extend(
            bytes[pos..]
                .chunks_exact(3)
                .map(|rgb| f32::from(rgb[channel]) / 255.0),
        );
    }
    let start = Instant::now();
    let (result, receipt) = crate::accelerator::benchmark(&pixels, width, height, scale, request)?;
    let elapsed_us = receipt["elapsed_us"]
        .as_u64()
        .map(u128::from)
        .unwrap_or_else(|| start.elapsed().as_micros());
    let reference = crate::accelerator::cpu_reference(&pixels, width, height, scale, 3)?;
    if reference.len() != result.len() {
        return Err("CPU reference dimensions differ".into());
    }
    // Compare emitted eight-bit samples so the metric matches frame.ppm.
    let mut max_pixel_error = 0u8;
    let mut sum_square_error = 0.0f64;
    for (&actual, &expected) in result.iter().zip(&reference) {
        let code = |v: f32| (v.clamp(0.0, 1.0) * 255.0).round() as u8;
        let delta = code(actual).abs_diff(code(expected));
        max_pixel_error = max_pixel_error.max(delta);
        sum_square_error += f64::from(delta).powi(2);
    }
    let mse = sum_square_error / result.len() as f64;
    let psnr_db = if mse == 0.0 {
        None
    } else {
        Some(10.0 * (255.0f64.powi(2) / mse).log10())
    };
    let plane_len = ow.checked_mul(oh).ok_or("Output size overflow")?;
    if result.len() != plane_len.checked_mul(3).ok_or("Output size overflow")? {
        return Err("Accelerator returned incorrect dimensions".into());
    }
    for channel in 0..3 {
        for (pixel, value) in result[channel * plane_len..(channel + 1) * plane_len]
            .iter()
            .enumerate()
        {
            if !value.is_finite() {
                return Err("Accelerator returned a nonfinite pixel".into());
            }
            output[pixel * 3 + channel] = (value.clamp(0.0, 1.0) * 255.0).round() as u8;
        }
    }
    fs::create_dir_all(out).map_err(|e| e.to_string())?;
    if !out
        .symlink_metadata()
        .map_err(|e| e.to_string())?
        .file_type()
        .is_dir()
    {
        return Err("Output must be a directory".into());
    }
    let target = out.join("frame.ppm");
    let mut options = OpenOptions::new();
    options.write(true).create_new(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        options.mode(0o600);
    }
    let mut file = options.open(&target).map_err(|e| e.to_string())?;
    write!(file, "P6\n{ow} {oh}\n255\n")
        .and_then(|_| file.write_all(&output))
        .and_then(|_| file.sync_all())
        .map_err(|e| e.to_string())?;
    let requested = receipt["requested"].as_str().unwrap_or("unknown");
    let backend = receipt["backend"].as_str().unwrap_or("unknown");
    let fallback_errors = receipt["fallback_errors"]
        .as_array()
        .cloned()
        .unwrap_or_default();
    let reason = if let Some(reason) = receipt["fallback_reason"]
        .as_str()
        .or_else(|| receipt["reason"].as_str())
    {
        reason
    } else if requested == "cpu" {
        "CPU requested"
    } else if backend
        == requested
            .split_once(':')
            .map_or(requested, |(kind, _)| kind)
    {
        "Requested accelerator executed"
    } else if requested == "auto" && backend == "cpu" {
        "No eligible accelerator selected; CPU executed"
    } else if requested == "auto" {
        "Automatic selection executed"
    } else if fallback_errors.is_empty() {
        "Requested accelerator unavailable; fallback executed"
    } else {
        "Accelerator dispatch failed; fallback executed"
    };
    Ok(
        json!({"requested":requested,"selected":receipt["selected"],"backend":backend,"active_backend":receipt["active_backend"],"device_tile_count":receipt["device_tile_count"],"cpu_tile_count":receipt["cpu_tile_count"],"reason":reason,"fallback_reason":receipt["fallback_reason"],"device_operators":receipt["device_operators"],"elapsed_us":elapsed_us,"tiles":receipt["tiles"],"output":target.display().to_string(),"width":ow,"height":oh,"planes":receipt["planes"],"max_pixel_error":max_pixel_error,"mse":mse,"psnr_db":psnr_db,"within_tolerance":max_pixel_error <= 1,"p95_ms":receipt["p95_ms"],"p95_tile_ms":receipt["p95_tile_ms"],"p95_estimated_frame_ms":receipt["p95_estimated_frame_ms"],"p95_frame_elapsed_ms":receipt["p95_frame_elapsed_ms"],"fallback_errors":fallback_errors,"npu_tiles":receipt["npu_tiles"],"gpu_tiles":receipt["gpu_tiles"],"cpu_tiles":receipt["cpu_tiles"],"dsp_tiles":receipt["dsp_tiles"]}),
    )
}

fn parsed_args(
    a: &[String],
) -> Result<(Vec<String>, Option<crate::accelerator::Options>, bool), String> {
    let mut clean = vec![a.first().cloned().unwrap_or_default()];
    let mut options = None;
    let mut seen = [false; 4];
    let flags = [
        ("--accelerator", "accelerator"),
        ("--accel-tile", "tile"),
        ("--accel-halo", "halo"),
        ("--accel-budget-ms", "budget"),
    ];
    let frame = a
        .iter()
        .any(|value| matches!(value.as_str(), "--accel-probe" | "--accel-bench"));
    let mut i = 1;
    while i < a.len() {
        let found = flags
            .iter()
            .enumerate()
            .chain(frame.then_some((0, &("--backend", "accelerator"))))
            .find_map(|(n, (flag, field))| {
                if a[i] == *flag {
                    Some((n, *flag, *field, None))
                } else {
                    a[i].strip_prefix(&format!("{flag}="))
                        .map(|value| (n, *flag, *field, Some(value)))
                }
            });
        if let Some((n, flag, field, attached)) = found {
            if seen[n] {
                return Err(format!("Duplicate {flag}"));
            }
            seen[n] = true;
            let value = match attached {
                Some(value) if !value.is_empty() => value,
                Some(_) => return Err(format!("Missing {flag} value")),
                None => a
                    .get(i + 1)
                    .filter(|v| !v.starts_with("--"))
                    .map(String::as_str)
                    .ok_or_else(|| format!("Missing {flag} value"))?,
            };
            let o = options.get_or_insert_with(crate::accelerator::options);
            set_option(o, field, value)?;
            i += if attached.is_some() { 1 } else { 2 };
        } else {
            clean.push(a[i].clone());
            i += 1;
        }
    }
    Ok((clean, options, seen[0]))
}
pub fn configure_and_strip(a: &[String]) -> Result<Vec<String>, String> {
    let (clean, options, explicit_accelerator) = parsed_args(a)?;
    if let Some(o) = options {
        crate::accelerator::configure(&o.accelerator, o.tile, o.halo, o.budget_ms)?;
        if explicit_accelerator {
            crate::overrides::set_cli_override("accelerator", "--accelerator", &o.accelerator);
        }
    }
    Ok(clean)
}
fn set_option(o: &mut crate::accelerator::Options, field: &str, value: &str) -> Result<(), String> {
    match field {
        "accelerator" => o.accelerator = value.into(),
        "tile" => o.tile = value.parse().map_err(|_| "Invalid accelerator tile")?,
        "halo" => o.halo = value.parse().map_err(|_| "Invalid accelerator halo")?,
        _ => o.budget_ms = value.parse().map_err(|_| "Invalid accelerator budget")?,
    }
    Ok(())
}
pub fn cli(a: &[String]) -> Result<String, String> {
    crate::accelerator::configuration_check()?;
    let (_, request, explicit_accelerator) = parsed_args(a)?;
    if let Some(o) = &request {
        crate::accelerator::configure(&o.accelerator, o.tile, o.halo, o.budget_ms)?;
        if explicit_accelerator {
            crate::overrides::set_cli_override("accelerator", "--accelerator", &o.accelerator);
        }
    }
    if a.iter().any(|v| v == "--accel-probe") {
        return Ok(crate::accelerator::probe().to_string());
    }
    let i = a
        .iter()
        .position(|v| v == "--accel-bench")
        .ok_or("Missing --accel-bench")?;
    let input = a.get(i + 1).ok_or("Missing frame input")?;
    if input.starts_with("--") {
        return Err("Missing frame input".into());
    }
    let j = a.iter().position(|v| v == "--out").ok_or("Missing --out")?;
    let out = a.get(j + 1).ok_or("Missing output directory")?;
    if out.starts_with("--") {
        return Err("Missing output directory".into());
    }
    let scale = if let Some(k) = a.iter().position(|v| v == "--scale") {
        a.get(k + 1)
            .ok_or("Missing scale")?
            .parse()
            .map_err(|_| "Invalid scale")?
    } else {
        2
    };
    Ok(bench(Path::new(input), Path::new(out), scale, None)?.to_string())
}

pub fn rpc(name: &str, args: &Value) -> Result<Value, String> {
    match name {
        "accelerator.probe" => {
            crate::accelerator::configuration_check()?;
            Ok(crate::accelerator::probe())
        }
        "accelerator.select" => {
            crate::accelerator::configuration_check()?;
            let mut options = crate::accelerator::options();
            options.accelerator = args["accelerator"]
                .as_str()
                .ok_or("Missing accelerator")?
                .into();
            if let Some(v) = args.get("tile") {
                options.tile = usize::try_from(v.as_u64().ok_or("Invalid tile")?)
                    .map_err(|_| "Invalid tile")?;
            }
            if let Some(v) = args.get("halo") {
                options.halo = usize::try_from(v.as_u64().ok_or("Invalid halo")?)
                    .map_err(|_| "Invalid halo")?;
            }
            if let Some(v) = args.get("budget_ms") {
                options.budget_ms = v.as_f64().ok_or("Invalid budget_ms")?;
            }
            crate::accelerator::configure_persistent(
                &options.accelerator,
                options.tile,
                options.halo,
                options.budget_ms,
            )?;
            if options.accelerator == "dsp" {
                Ok(crate::accelerator::probe())
            } else {
                if matches!(options.accelerator.as_str(), "auto" | "npu" | "gpu") {
                    let _ = crate::accelerator::hardware_selected();
                }
                Ok(crate::accelerator::status())
            }
        }
        "accelerator.bench" => {
            let mut options = crate::accelerator::options();
            let scoped = ["backend", "accelerator", "tile", "halo", "budget_ms"]
                .iter()
                .any(|key| args.get(*key).is_some());
            let requested = match (args.get("backend"), args.get("accelerator")) {
                (Some(_), Some(_)) => return Err("Duplicate accelerator selection".into()),
                (Some(value), None) | (None, Some(value)) => {
                    Some(value.as_str().ok_or("Invalid accelerator")?)
                }
                (None, None) => None,
            };
            if let Some(value) = requested {
                options.accelerator = value.into();
            }
            if let Some(value) = args.get("tile") {
                options.tile = usize::try_from(value.as_u64().ok_or("Invalid tile")?)
                    .map_err(|_| "Invalid tile")?;
            }
            if let Some(value) = args.get("halo") {
                options.halo = usize::try_from(value.as_u64().ok_or("Invalid halo")?)
                    .map_err(|_| "Invalid halo")?;
            }
            if let Some(value) = args.get("budget_ms") {
                options.budget_ms = value.as_f64().ok_or("Invalid budget_ms")?;
            }
            bench(
                Path::new(args["input"].as_str().ok_or("Missing input")?),
                Path::new(args["out"].as_str().ok_or("Missing out")?),
                usize::try_from(match args.get("scale") {
                    Some(v) => v.as_u64().ok_or("Invalid scale")?,
                    None => 2,
                })
                .map_err(|_| "Invalid scale")?,
                scoped.then_some(&options),
            )
        }
        _ => Err("Unknown accelerator method".into()),
    }
}
