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
    let elapsed_us = receipt["elapsed_us"].as_u64().map(u128::from).unwrap_or_else(|| start.elapsed().as_micros());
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
    let frame = a.iter().any(|value| {
        matches!(
            value.as_str(),
            "--accel-probe" | "--accel-bench" | "--accel-decode"
        )
    });
    let mut i = 1;
    while i < a.len() {
        let found = flags.iter().enumerate().chain(frame.then_some((0, &("--backend", "accelerator")))).find_map(|(n, (flag, field))| {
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
fn fnv1a_update(mut hash: u64, bytes: &[u8]) -> u64 {
    for &b in bytes {
        hash ^= u64::from(b);
        hash = hash.wrapping_mul(0x0000_0100_0000_01B3);
    }
    hash
}

fn validate_decode_accelerator(policy: &str) -> Result<String, String> {
    let trimmed = policy.trim();
    if matches!(trimmed, "auto" | "npu" | "gpu" | "cpu" | "dsp") {
        return Ok(trimmed.to_owned());
    }
    if let Some((kind, id)) = trimmed.split_once(':') {
        if matches!(kind, "gpu" | "npu") && !id.trim().is_empty() {
            return Ok(trimmed.to_owned());
        }
    }
    Err(format!("unknown accelerator {policy:?}"))
}

fn write_planar_ppm(
    frame: &disc_os_ffi::video_decode::PlanarFrame,
    target: &Path,
) -> Result<(), String> {
    let w = frame.width as usize;
    let h = frame.height as usize;
    if let Some(parent) = target.parent().filter(|p| !p.as_os_str().is_empty()) {
        fs::create_dir_all(parent).map_err(|e| e.to_string())?;
    }
    let mut options = OpenOptions::new();
    options.write(true).create_new(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        options.mode(0o600);
    }
    let mut file = options.open(target).map_err(|e| e.to_string())?;
    match &frame.planes {
        disc_os_ffi::video_decode::Planes::Eight { y, u, v } => {
            let rgb = if u.is_empty() && v.is_empty() {
                disc_library::media_pipeline::color::yuv_planar_matrix_to_rgb24(
                    y, u, v, w, h, true, true, true, 8, 1, false,
                )?
            } else {
                disc_library::media_pipeline::color::yuv420p_bt709_to_rgb24(y, u, v, w, h)?
            };
            write!(file, "P6\n{w} {h}\n255\n")
                .and_then(|_| file.write_all(&rgb))
                .and_then(|_| file.sync_all())
                .map_err(|e| e.to_string())?;
        }
        disc_os_ffi::video_decode::Planes::Ten { y, u, v } => {
            let (r16, g16, b16) = if u.is_empty() && v.is_empty() {
                disc_library::media_pipeline::color::yuv_planar_matrix_to_rgb16(
                    y, u, v, w, h, true, true, true, 10, 1, false, None,
                )?
            } else {
                disc_library::media_pipeline::color::yuv420p_matrix_to_rgb16(
                    y, u, v, w, h, 10, 1, false, None,
                )?
            };
            let mut be = Vec::with_capacity(w * h * 6);
            for idx in 0..(w * h) {
                be.extend_from_slice(&r16[idx].to_be_bytes());
                be.extend_from_slice(&g16[idx].to_be_bytes());
                be.extend_from_slice(&b16[idx].to_be_bytes());
            }
            write!(file, "P6\n{w} {h}\n65535\n")
                .and_then(|_| file.write_all(&be))
                .and_then(|_| file.sync_all())
                .map_err(|e| e.to_string())?;
        }
    }
    Ok(())
}

/// Decode a real encoded video media file (MP4/MOV carrying H.264, HEVC
/// 8/10-bit, or AV1 8/10-bit) through the hardware-first / CPU-fallback video
/// decoder pipeline and return deterministic decoded frame digests, optional
/// clean PPM outputs, and measured hardware/software decode telemetry.
pub fn decode_media(
    input: &Path,
    out: Option<&Path>,
    start_frame: usize,
    max_frames: Option<usize>,
    include_frame_stats: bool,
    requested_accelerator: Option<&str>,
) -> Result<Value, String> {
    crate::accelerator::configuration_check()?;
    if max_frames == Some(0) {
        return Err("max_frames must be positive".into());
    }
    let scoped_policy = match requested_accelerator {
        Some(policy) => Some(validate_decode_accelerator(policy)?),
        None => None,
    };
    let meta = input.symlink_metadata().map_err(|e| e.to_string())?;
    if !meta.file_type().is_file() {
        return Err("Input must be a regular file".into());
    }
    let tracks = disc_library::media_pipeline::mp4::read_tracks(input)?;
    let video = tracks
        .iter()
        .find(|track| track.is_video())
        .ok_or("The file has no picture track")?;
    if video.sizes.is_empty() {
        return Err("The picture track has no frames".into());
    }
    if start_frame >= video.sizes.len() {
        return Err(format!(
            "start_frame ({start_frame}) exceeds available video sample count ({})",
            video.sizes.len()
        ));
    }
    let codec_label = match video.codec.as_str() {
        "avc1" | "avc3" => "h264",
        "hvc1" | "hev1" => "hevc",
        "av01" => "av1",
        other => return Err(format!("Unsupported MP4 video codec {other:?}")),
    };
    let out_is_single_ppm = out.is_some_and(|p| {
        p.extension()
            .and_then(|e| e.to_str())
            .is_some_and(|e| e.eq_ignore_ascii_case("ppm"))
    });
    if let Some(out_path) = out {
        if !out_is_single_ppm {
            fs::create_dir_all(out_path).map_err(|e| e.to_string())?;
            if !out_path
                .symlink_metadata()
                .map_err(|e| e.to_string())?
                .file_type()
                .is_dir()
            {
                return Err("Output must be a directory or a .ppm file path".into());
            }
        }
    }

    let run_decode = || -> Result<Value, String> {
        let effective_policy = disc_library::media_pipeline::hw_decode::active_accelerator_policy();
        let started = Instant::now();

        let mut file = File::open(input).map_err(|e| format!("Cannot read the file: {e}"))?;
        let mut frames_decoded: usize = 0;
        let mut width: usize = video.width as usize;
        let mut height: usize = video.height as usize;
        let mut bit_depth: u8 = 8;
        let mut track_digest: u64 = 0xcbf2_9ce4_8422_2325;
        let mut frame_stats: Vec<Value> = Vec::new();
        let mut written_frames: Vec<String> = Vec::new();

        let (decode_res, receipt) =
            disc_library::media_pipeline::hw_decode::capture_execution_receipt(|| {
                disc_library::media_pipeline::video_track::stream_ordered_video_planar_from(
                    &mut file,
                    video,
                    start_frame,
                    |sample_idx, frame| {
                        let fw = frame.width as usize;
                        let fh = frame.height as usize;
                        if frames_decoded == 0 {
                            width = fw;
                            height = fh;
                        }
                        let mut fhash: u64 = 0xcbf2_9ce4_8422_2325;
                        fhash = fnv1a_update(fhash, &frame.width.to_le_bytes());
                        fhash = fnv1a_update(fhash, &frame.height.to_le_bytes());
                        let (bd, luma_min, luma_max, luma_mean) = match &frame.planes {
                            disc_os_ffi::video_decode::Planes::Eight { y, u, v } => {
                                fhash = fnv1a_update(fhash, &[8]);
                                fhash = fnv1a_update(fhash, y);
                                fhash = fnv1a_update(fhash, u);
                                fhash = fnv1a_update(fhash, v);
                                let mut min_v = u16::MAX;
                                let mut max_v = 0u16;
                                let mut sum = 0u64;
                                for &px in y {
                                    let pv = u16::from(px);
                                    min_v = min_v.min(pv);
                                    max_v = max_v.max(pv);
                                    sum += u64::from(px);
                                }
                                let mean = if y.is_empty() {
                                    0.0
                                } else {
                                    sum as f64 / y.len() as f64
                                };
                                (8u8, if y.is_empty() { 0 } else { min_v }, max_v, mean)
                            }
                            disc_os_ffi::video_decode::Planes::Ten { y, u, v } => {
                                fhash = fnv1a_update(fhash, &[10]);
                                let mut min_v = u16::MAX;
                                let mut max_v = 0u16;
                                let mut sum = 0u64;
                                for &px in y {
                                    fhash = fnv1a_update(fhash, &px.to_le_bytes());
                                    min_v = min_v.min(px);
                                    max_v = max_v.max(px);
                                    sum += u64::from(px);
                                }
                                for &px in u {
                                    fhash = fnv1a_update(fhash, &px.to_le_bytes());
                                }
                                for &px in v {
                                    fhash = fnv1a_update(fhash, &px.to_le_bytes());
                                }
                                let mean = if y.is_empty() {
                                    0.0
                                } else {
                                    sum as f64 / y.len() as f64
                                };
                                (10u8, if y.is_empty() { 0 } else { min_v }, max_v, mean)
                            }
                        };
                        bit_depth = bd;
                        track_digest = fnv1a_update(track_digest, &fhash.to_le_bytes());

                        if let Some(out_path) = out {
                            if out_is_single_ppm {
                                if frames_decoded == 0 {
                                    write_planar_ppm(&frame, out_path)?;
                                    written_frames.push(out_path.display().to_string());
                                }
                            } else {
                                let target =
                                    out_path.join(format!("frame_{frames_decoded:06}.ppm"));
                                write_planar_ppm(&frame, &target)?;
                                written_frames.push(target.display().to_string());
                            }
                        }

                        if include_frame_stats {
                            frame_stats.push(json!({
                                "index": frames_decoded,
                                "sample_index": sample_idx,
                                "width": fw,
                                "height": fh,
                                "bit_depth": bd,
                                "luma_min": luma_min,
                                "luma_max": luma_max,
                                "luma_mean": luma_mean,
                                "digest_hex": format!("{fhash:016x}"),
                            }));
                        }

                        frames_decoded += 1;
                        if let Some(limit) = max_frames {
                            if frames_decoded >= limit {
                                return Ok(false);
                            }
                        }
                        Ok(true)
                    },
                )
            });
        decode_res?;

        if frames_decoded == 0 {
            return Err("No frames were decoded from the picture track".into());
        }

        let wall_ms = started.elapsed().as_secs_f64() * 1000.0;

        let mut payload = json!({
            "input": input.display().to_string(),
            "codec": codec_label,
            "fourcc": video.codec,
            "width": width,
            "height": height,
            "bit_depth": bit_depth,
            "frames_decoded": frames_decoded,
            "start_frame": start_frame,
            "requested_policy": effective_policy,
            "planned_decoder": receipt.as_ref().map_or("software", |r| r.planned_decoder.as_str()),
            "actual_decoder": receipt.as_ref().map_or("software", |r| r.actual_decoder.as_str()),
            "adapter": receipt.as_ref().map_or("", |r| r.adapter.as_str()),
            "adapter_luid": receipt.as_ref().map_or("", |r| r.adapter_luid.as_str()),
            "transfer_mode": receipt.as_ref().map_or("cpu_software", |r| r.transfer_mode.as_str()),
            "bytes_read_back": receipt.as_ref().map_or(0, |r| r.bytes_read_back),
            "host_transfers": receipt.as_ref().map_or(0, |r| r.host_transfers),
            "surface_pool_bytes": receipt.as_ref().map_or(0, |r| r.surface_pool_bytes),
            "measured_residency_bytes": receipt.as_ref().map_or(0, |r| r.measured_residency_bytes),
            "process_video_memory_usage_bytes": receipt.as_ref().map_or(0, |r| r.process_video_memory_usage_bytes),
            "os_video_memory_budget_bytes": receipt.as_ref().map_or(0, |r| r.os_video_memory_budget_bytes),
            "unified_memory": receipt.as_ref().is_some_and(|r| r.unified_memory),
            "elapsed_ms": receipt.as_ref().map_or(wall_ms, |r| r.elapsed_ms),
            "fallback_reason": receipt.as_ref().and_then(|r| r.fallback_reason.clone()),
            "plane_digest_hex": format!("{track_digest:016x}"),
            "written_frames": written_frames,
        });
        if include_frame_stats {
            payload["frames"] = Value::Array(frame_stats);
        }
        Ok(payload)
    };

    if let Some(policy) = scoped_policy.as_deref() {
        disc_os_ffi::compute::with_job_device(policy, run_decode)
    } else {
        run_decode()
    }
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
    if let Some(i) = a.iter().position(|v| v == "--accel-decode") {
        let input = a.get(i + 1).ok_or("Missing media input")?;
        if input.starts_with("--") {
            return Err("Missing media input".into());
        }
        let out = if let Some(j) = a.iter().position(|v| v == "--out") {
            let value = a.get(j + 1).ok_or("Missing output path")?;
            if value.starts_with("--") {
                return Err("Missing output path".into());
            }
            Some(Path::new(value.as_str()))
        } else {
            None
        };
        let start_frame = if let Some(k) = a.iter().position(|v| v == "--start-frame") {
            a.get(k + 1)
                .ok_or("Missing --start-frame value")?
                .parse::<usize>()
                .map_err(|_| "Invalid --start-frame value")?
        } else {
            0
        };
        let max_frames = if let Some(k) = a.iter().position(|v| v == "--max-frames") {
            Some(
                a.get(k + 1)
                    .ok_or("Missing --max-frames value")?
                    .parse::<usize>()
                    .map_err(|_| "Invalid --max-frames value")?,
            )
        } else {
            None
        };
        return Ok(decode_media(
            Path::new(input),
            out,
            start_frame,
            max_frames,
            true,
            request.as_ref().map(|o| o.accelerator.as_str()),
        )?
        .to_string());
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
            let scoped = ["backend", "accelerator", "tile", "halo", "budget_ms"].iter().any(|key| args.get(*key).is_some());
            let requested = match (args.get("backend"), args.get("accelerator")) {
                (Some(_), Some(_)) => return Err("Duplicate accelerator selection".into()),
                (Some(value), None) | (None, Some(value)) => Some(value.as_str().ok_or("Invalid accelerator")?),
                (None, None) => None,
            };
            if let Some(value) = requested { options.accelerator = value.into(); }
            if let Some(value) = args.get("tile") { options.tile = usize::try_from(value.as_u64().ok_or("Invalid tile")?).map_err(|_| "Invalid tile")?; }
            if let Some(value) = args.get("halo") { options.halo = usize::try_from(value.as_u64().ok_or("Invalid halo")?).map_err(|_| "Invalid halo")?; }
            if let Some(value) = args.get("budget_ms") { options.budget_ms = value.as_f64().ok_or("Invalid budget_ms")?; }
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
        },
        "accelerator.decode" => {
            let requested = match (args.get("backend"), args.get("accelerator")) {
                (Some(_), Some(_)) => return Err("Duplicate accelerator selection".into()),
                (Some(value), None) | (None, Some(value)) => {
                    Some(value.as_str().ok_or("Invalid accelerator")?)
                }
                (None, None) => None,
            };
            let input = Path::new(args["input"].as_str().ok_or("Missing input")?);
            let out = match args.get("out") {
                Some(v) => Some(Path::new(v.as_str().ok_or("Invalid out")?)),
                None => None,
            };
            let start_frame = match args.get("start_frame") {
                Some(v) => usize::try_from(v.as_u64().ok_or("Invalid start_frame")?)
                    .map_err(|_| "Invalid start_frame")?,
                None => 0,
            };
            let max_frames = match args.get("max_frames") {
                Some(v) => Some(
                    usize::try_from(v.as_u64().ok_or("Invalid max_frames")?)
                        .map_err(|_| "Invalid max_frames")?,
                ),
                None => None,
            };
            let include_frame_stats = match args.get("include_frame_stats") {
                Some(v) => v.as_bool().ok_or("Invalid include_frame_stats")?,
                None => true,
            };
            decode_media(
                input,
                out,
                start_frame,
                max_frames,
                include_frame_stats,
                requested,
            )
        }
        _ => Err("Unknown accelerator method".into()),
    }
}
