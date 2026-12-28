// The sink retains reconstruction/reference planes, conversion and motion
// scratch, plus container sample tables. Budget the padded block geometry,
// not the visible crop. MP4 finalization also uses a 1 MiB transfer buffer.
fn encoder_residency(
    width: usize,
    height: usize,
    count: usize,
    video_codec: RecordingVideoCodec,
) -> R<u64> {
    let blocks = width
        .div_ceil(16)
        .checked_mul(height.div_ceil(16))
        .ok_or("Encoder size overflow")?;
    let bytes_per_block = if video_codec.prores_profile().is_some() {
        // ProRes 10-bit 4:2:2 retains RGBA16 input (8 B/px), 10-bit Y/Cb/Cr planes (4 B/px),
        // DCT/slice buffers, and coded frame staging (4 B/px).
        16 * 16 * 80
    } else {
        16 * 16 * 64
    };
    let working = blocks
        .checked_mul(bytes_per_block)
        .ok_or("Encoder workspace overflow")?;
    let tables = count
        .checked_mul(256)
        .ok_or("Container index size overflow")?;
    working
        .checked_add(tables)
        .and_then(|n| n.checked_add((1 << 20) + 65536))
        .map(|n| n as u64)
        .ok_or_else(|| "Comparison encoder footprint overflow".into())
}

fn portable_input(meta: &InputMeta, role: &str) -> Value {
    json!({
        "role": role,
        "width": meta.width,
        "height": meta.height,
        "frames": meta.frames,
        "fps": meta.fps,
        "bit_depth": meta.bit_depth,
        "color_matrix": meta.color_matrix,
        "full_range": meta.full_range,
    })
}

fn write_json(file: &mut std::fs::File, value: &Value) -> R<()> {
    serde_json::to_writer(file, value)
        .map_err(|e| format!("Cannot write comparison measurements: {e}"))
}

#[allow(clippy::too_many_arguments)]
fn export(
    input: &Value,
    output: PathBuf,
    format: OutputFormat,
    sidecar_path: Option<PathBuf>,
    mode: String,
    split_ratio: f64,
    gain: f64,
    video_encode: VideoExportSettings,
) -> R<Value> {
    clear_preview();
    reset_view_execution();
    ROW_WORKERS.with(|n| n.set(1));
    let started = std::time::Instant::now();
    let topology = active_topology();
    let budget = BudgetGuard::from_topology(&topology);
    let sources = Sources::open(input, &budget)?;
    let a = &sources.a.meta;
    let b = &sources.b.meta;
    let (first, second) = if sources.reverse { (b, a) } else { (a, b) };
    let reference = if sources.reverse { "second" } else { "first" };
    let resampled_input = if sources.dimension_mismatch {
        Some(if sources.reverse { "first" } else { "second" })
    } else {
        None
    };
    let dimension_alignment = json!({
        "matched": !sources.dimension_mismatch,
        "reference": reference,
        "reference_dimensions": [a.width, a.height],
        "first_dimensions": [first.width, first.height],
        "second_dimensions": [second.width, second.height],
        "resampled_input": resampled_input,
        "resampler": if sources.dimension_mismatch { json!("lanczos3") } else { Value::Null },
    });
    let max_input_bit_depth = a.bit_depth.max(b.bit_depth);
    let output_bit_depth: u8 = match &format {
        OutputFormat::Png if max_input_bit_depth > 8 => 16,
        OutputFormat::Video(_) if video_encode.video_codec.prores_profile().is_some() => 10,
        _ => 8,
    };
    let display_label = match &format {
        OutputFormat::Png if output_bit_depth == 16 => "16-bit RGB",
        OutputFormat::Video(_) if output_bit_depth == 10 => "10-bit ProRes",
        _ => "8-bit RGB",
    };
    let alignment = input
        .get("alignment")
        .and_then(Value::as_str)
        .unwrap_or("frame");
    let parallel = should_parallelize_rows(&topology, a.width, a.height, false)
        || (sources.count > 1 && topology.cpu_cores > 1);
    let width = a
        .width
        .checked_mul(if mode == "side_by_side" { 2 } else { 1 })
        .ok_or("Comparison width overflow")?;
    let height = a.height;
    let mut stage = None;
    let mut sink = None;
    let mut video_cfr = true;
    let (out_w, out_h, work) = if let OutputFormat::Video(container) = format {
        let w = width.checked_add(width % 2).ok_or("Video width overflow")?;
        let h = height
            .checked_add(height % 2)
            .ok_or("Video height overflow")?;
        if w < MIN_VIDEO_EDGE || h < MIN_VIDEO_EDGE {
            return Err(format!("The comparison canvas {width}x{height} cannot be muxed; the container needs dimensions of at least {MIN_VIDEO_EDGE}x{MIN_VIDEO_EDGE}"));
        }
        let work = budget.with_reserved(
            encoder_residency(w, h, sources.count, video_encode.video_codec)?,
            "video encoder and container",
        )?;
        work.check(
            sources.a.resident() + sources.b.resident(),
            "resident inputs with encoder",
        )?;
        let (guard, file) = reserve_temp_sibling(&output)?;
        // Standard and hybrid MP4 both record into the same crash-safe fragment
        // layout. Their final flat MP4 is produced below in a second owned
        // reservation, never by renaming over the staged handle.
        let live = if matches!(
            container,
            RecordingContainer::Mp4 | RecordingContainer::HybridMp4
        ) {
            RecordingContainer::FragmentedMp4
        } else {
            container
        };
        let output_fps = video_encode
            .output_fps
            .or(a.fps)
            .unwrap_or(STILL_VIDEO_FPS);
        let mut options = ContainerEncodeOptions::basic_default(
            live,
            w,
            h,
            output_fps,
            video_encode.video_bitrate_kbps,
            None,
        );
        options.video_codec = video_encode.video_codec;
        options.rate_control = video_encode.rate_control.clone();
        options.multipass = video_encode.multipass.clone();
        options.max_bitrate_kbps = video_encode.max_bitrate_kbps;
        options.qp_crf = video_encode.qp_crf;
        options.cfr = video_encode
            .cfr
            .unwrap_or(!sources.timed || video_encode.output_fps.is_some());
        if let Some(kf) = video_encode.keyframe_interval {
            options.keyframe_interval_frames = kf;
        }
        options.preset = video_encode.preset.clone();
        options.profile = video_encode.profile.clone();
        if let Some(m) = a.matrix_coefficients {
            options.matrix_coefficients = u16::from(m);
            options.write_colr_nclx = true;
        }
        if let Some(p) = a.color_primaries {
            options.color_primaries = u16::from(p);
        }
        if let Some(t) = a.transfer_characteristics {
            options.transfer_characteristics = u16::from(t);
        }
        if let Some(fr) = a.full_range {
            options.full_range = fr;
        }
        video_cfr = options.cfr;
        sink = Some(ContainerMediaSink::create_with_file(
            guard.path(),
            file,
            options,
        )?);
        stage = Some(guard);
        (w, h, work)
    } else {
        (width, height, budget)
    };
    let mut metrics_file = if let Some(path) = sidecar_path {
        let (guard, mut file) = reserve_temp_sibling(&path)?;
        let heading = json!({"operation":"ab_compare","mode":mode,"split_ratio":split_ratio,"difference_gain":gain,
            "alignment":alignment,"reference":reference,"mismatch":sources.mismatch,
            "dimension_mismatch":sources.dimension_mismatch,"timing_mismatch":sources.timing_mismatch,
            "dimension_alignment":dimension_alignment,"output_bit_depth":output_bit_depth,
            "first":portable_input(first,"first"),"second":portable_input(second,"second"),"frames_compared":sources.count});
        // Emit the object incrementally. At most one frame's statistics exist
        // at once, irrespective of the selected resource mode or clip length.
        file.write_all(b"{").map_err(|e| e.to_string())?;
        for (key, value) in heading.as_object().unwrap() {
            write!(file, "\"{key}\":").map_err(|e| e.to_string())?;
            write_json(&mut file, value)?;
            file.write_all(b",").map_err(|e| e.to_string())?;
        }
        file.write_all(b"\"frames\":[").map_err(|e| e.to_string())?;
        Some((path, guard, file))
    } else {
        None
    };

    let mut totals = Aggregate::default();
    let resident = (sources.a.resident().max(a.frame_resident_bytes()?))
        .saturating_add(sources.b.resident().max(b.frame_resident_bytes()?));
    let batch = choose_stream_batch_size(
        &topology,
        &work,
        sources.count,
        resident,
        ssim_working_bytes(a.width, a.height)?,
    )?;
    for start in (0..sources.count).step_by(batch) {
        for index in start..start.saturating_add(batch).min(sources.count) {
            let (measurement, paired) = sources.pair(
                index,
                &work,
                parallel,
                |left, right, paired, frame_budget| {
                    let device_delta = accelerated_delta(left, right, frame_budget);
                    let m = compare_frames_with_delta(
                        left,
                        right,
                        frame_budget,
                        parallel,
                        device_delta.as_deref(),
                    )?;
                    if index == 0 || sink.is_some() {
                        let rendered = render_comparison_with_delta(
                            &mode,
                            left,
                            right,
                            split_ratio,
                            gain,
                            frame_budget,
                            parallel,
                            device_delta.as_deref(),
                        )?;
                        if let Some(encoder) = sink.as_mut() {
                            let encoded = frame_budget
                                .with_reserved(rendered.resident(), "rendered frame")?;
                            check_cancelled()?;
                            if rendered.precise.is_some()
                                && video_encode.video_codec.prores_profile().is_some()
                            {
                                let rgba16 =
                                    frame_to_even_rgba16(&rendered, out_w, out_h, &encoded)?;
                                if !video_cfr && sources.timed {
                                    let (pts, span) = sources.reference_interval(index)?;
                                    encoder.push_rgba16_vfr(&rgba16, pts / 1000, span / 1000)?;
                                } else {
                                    encoder.push_rgba16(&rgba16)?;
                                }
                            } else {
                                let bgra = frame_to_even_bgra(&rendered, out_w, out_h, &encoded)?;
                                if !video_cfr && sources.timed {
                                    let (pts, span) = sources.reference_interval(index)?;
                                    encoder.push_bgra_vfr(&bgra, pts / 1000, span / 1000)?;
                                } else {
                                    encoder.push_bgra(&bgra)?;
                                }
                            }
                        } else {
                            stage = Some(stage_still(&output, &format, &rendered, frame_budget)?);
                        }
                    }
                    Ok((m, paired))
                },
            )?;
            totals.add(&measurement);
            if let Some((_, _, file)) = metrics_file.as_mut() {
                if index != 0 {
                    file.write_all(b",").map_err(|e| e.to_string())?;
                }
                let mut record = metrics_json(&measurement, index);
                record["reference_index"] = json!(index);
                record["paired_index"] = json!(paired);
                record["reference_time_ns"] = json!(sources.a.time(index)?);
                record["paired_time_ns"] = json!(sources.b.time(paired)?);
                write_json(file, &record)?;
            }
        }
        check_cancelled()?;
    }
    let encode_report = if let Some(encoder) = sink {
        Some(encoder.finish_with_report()?)
    } else {
        None
    };
    let staged_output = stage.ok_or("Comparison produced no picture")?;
    let staged_output = if matches!(
        format,
        OutputFormat::Video(RecordingContainer::Mp4 | RecordingContainer::HybridMp4)
    ) {
        check_cancelled()?;
        let (flat, target) = reserve_temp_sibling(&output)?;
        crate::crash_safe_mp4::flatten_into(
            staged_output.file.try_clone().map_err(|e| e.to_string())?,
            target,
        )?;
        flat
    } else {
        staged_output
    };
    let aggregate = totals.json_with_context(
        display_label,
        !sources.dimension_mismatch,
        resampled_input,
    );
    let staged_sidecar = if let Some((path, guard, mut file)) = metrics_file {
        file.write_all(b"],\"aggregate\":")
            .map_err(|e| e.to_string())?;
        write_json(&mut file, &aggregate)?;
        file.write_all(b"}\n")
            .and_then(|_| file.sync_data())
            .map_err(|e| e.to_string())?;
        Some((path, guard))
    } else {
        None
    };
    check_cancelled()?;
    let committed_sidecar = commit_pair(staged_output, &output, staged_sidecar)?;
    let absolute = std::path::absolute(&output).unwrap_or(output);
    let mut response = json!({
        "output":absolute.display().to_string(),
        "format":match &format {OutputFormat::Png=>"png",OutputFormat::Bmp=>"bmp",OutputFormat::Video(c)=>c.key()},
        "width":out_w,"height":out_h,"frames":sources.count,"mode":mode,"split_ratio":split_ratio,"difference_gain":gain,
        "output_bit_depth":output_bit_depth,
        "reference":reference,"alignment":alignment,"mismatch":sources.mismatch,
        "dimension_mismatch":sources.dimension_mismatch,"timing_mismatch":sources.timing_mismatch,
        "dimension_alignment":dimension_alignment,
        "first":input_json(first),"second":input_json(second),
        "metrics":aggregate,"metrics_path":committed_sidecar,
        "execution":{"cpu_workers":ROW_WORKERS.with(|n|n.get()),"cpu_cores":topology.cpu_cores,
            "simd_isa":active_simd_isa(),
            "compute_topology":{
                "cpu_cores":topology.cpu_cores,
                "default_workers":topology.default_workers,
                "memory_policy":work.mode.label(),
                "accelerators_enabled":accelerators_enabled_by_policy(),
            },
            "metrics_precision":"u16 samples, u128 sums, f64 SSIM","view":view_execution(),
            "elapsed_us":started.elapsed().as_micros().min(u64::MAX as u128) as u64}
    });
    if let Some(rep) = encode_report {
        response["encode"] = json!({
            "container": match &format { OutputFormat::Video(c) => c.key(), _ => rep.container.as_str() },
            "video_codec": rep.video_codec,
            "rate_control": rep.rate_control,
            "profile": rep.profile,
            "profile_idc": rep.profile_idc,
            "preset": rep.preset,
            "sample_bit_depth": rep.sample_bit_depth,
            "high_depth_preserved": rep.high_depth_preserved,
            "multipass": rep.multipass,
            "passes_executed": rep.passes_executed,
            "pass1_width": rep.pass1_width,
            "pass1_height": rep.pass1_height,
            "pass1_frames": rep.pass1_frames,
            "pass2_frames": rep.pass2_frames,
            "frames_encoded": rep.frames_encoded,
            "target_bitrate_kbps": rep.target_bitrate_kbps,
            "max_bitrate_kbps": rep.max_bitrate_kbps,
            "achieved_bitrate_kbps": rep.achieved_bitrate_kbps,
            "qp_crf": rep.qp_crf,
            "cfr": rep.cfr,
            "fps": [rep.fps.0, rep.fps.1],
            "keyframe_interval_frames": rep.keyframe_interval_frames,
            "video_bytes": rep.video_bytes,
        });
    }
    Ok(response)
}
