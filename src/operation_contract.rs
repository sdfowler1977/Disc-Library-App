//! A single direct request shape for the editor, command line and served
//! operations. Only the protocol envelope differs between these surfaces.
mod capture;
mod picture;
mod shortcuts;
mod sound;

use crate::net::validation::validate;
use serde_json::{json, Value};

fn record(properties: Value) -> Value {
    json!({"type":"object","properties":properties,"additionalProperties":false})
}

#[inline(never)]
fn properties_subtitle_search(_name: &str, props: &mut Value) {
    for key in ["source", "service", "title", "language", "match_id", "output"] {
        props[key]["minLength"] = json!(1);
    }
    // Positive timeout (>= 1 ms) and u32 wire width for Request::year (0..=u32::MAX).
    props["timeout_ms"]["minimum"] = json!(1);
    props["year"]["maximum"] = json!(u32::MAX);
}

#[inline(never)]
fn properties_library_playlists(_name: &str, props: &mut Value) {
    props["items"] = json!({"type":"array","items":{"oneOf":[
        {"type":"string","minLength":1},
        {"type":"object","required":["path"],"additionalProperties":false,
         "properties":{"path":{"type":"string","minLength":1}}}
    ]}});
}

#[inline(never)]
fn properties_silence_splitting(_name: &str, props: &mut Value) {
    props["source"]["minLength"] = json!(1);
    props["output"]["minLength"] = json!(1);
    props["threshold_db"]["maximum"] = json!(0);
    props["min_silence_ms"]["minimum"] = json!(1);
    props["audio_track"]["minimum"] = json!(1);
}

#[inline(never)]
fn properties_keyframe_restoration(_name: &str, props: &mut Value) {
    let uint = json!({"type":"integer","minimum":0});
    let fraction = json!({"type":"number","minimum":0,"maximum":1});
    let offset = json!({"type":"number","minimum":-1,"maximum":1});
    let gain = json!({"type":"number","minimum":0});
    let positive = json!({"type":"integer","minimum":1});
    for key in ["source", "output"] {
        props[key]["minLength"] = json!(1);
    }
    for key in [
        "denoise",
        "correction_strength",
        "decay",
        "color_tolerance",
        "scene_cut_threshold",
    ] {
        props[key] = fraction.clone();
    }
    for key in ["sharpen", "contrast", "consistency"] {
        props[key] = gain.clone();
    }
    for key in ["search_radius", "window_radius"] {
        props[key] = positive.clone();
    }
    props["read_cache_frames"] = json!({"type":"integer","minimum":2});
    props["accelerator"] = json!({"type":"string","enum":["auto","gpu","npu","cpu"]});
    props["brightness"] = offset.clone();
    let mut keyframe = record(json!({
        "frame":uint, "strength":fraction, "denoise":fraction,
        "brightness":offset, "contrast":gain, "sharpen":gain,
        "red":offset, "green":offset, "blue":offset,
        "x":uint, "y":uint, "width":positive, "height":positive
    }));
    keyframe["required"] = json!(["frame"]);
    props["keyframes"] = json!({"type":"array","items":{"anyOf":[uint,keyframe]}});
    let mut cut = record(json!({"frame":positive}));
    cut["required"] = json!(["frame"]);
    props["cuts"] = json!({"type":"array","items":{"anyOf":[positive,cut]}});
}

#[inline(never)]
fn properties_teleprompter_overlay(_name: &str, props: &mut Value) {
    // 32-bit unsigned field representation (`0..=u32::MAX` = 4,294,967,295),
    // matching Rust `u32` and ISO/IEC 14496-12 32-bit unsigned box fields.
    for key in [
        "margin_left",
        "margin_right",
        "margin_top",
        "margin_bottom",
        "fps",
        "workers",
    ] {
        props[key] = json!({"type":"integer","minimum":0,"maximum":u32::MAX});
    }
    props["workers"]["description"] = json!("Worker count. Zero selects automatic scheduling.");
    props["codec"]["description"] =
        json!("Output video codec. Soundtracks keep their original encoding.");
    props["container"]["description"] = json!("Output container, independent of the filename.");
    // ITU-T H.264 §7.4.2.2 / ITU-T H.265 §7.4.3.3.1: 8-bit luma QP range `0..=51`.
    props["quality"] = json!({"type":"integer","minimum":0,"maximum":51});
    // Strictly positive millisecond duration (`>= 1`).
    props["duration_ms"] = json!({"type":"integer","minimum":1});
    // Positive 32-bit unsigned field representation (`1..=u32::MAX`).
    for key in ["fps_den", "bitrate_kbps", "width", "height", "font_size"] {
        props[key] = json!({"type":"integer","minimum":1,"maximum":u32::MAX});
    }
    props["fps"]["description"] =
        json!("Rate numerator. Zero keeps source timing or uses 30 fps for live display.");
    props["fps_den"]["description"] = json!("Rate denominator, for example 1001 with fps 30000.");
    props["session"]["description"] = json!("Named live overlay. Start and status publish the current transparent frame. Render and preview can use the session script and clock.");
}

#[inline(never)]
fn properties_combing_detection(_name: &str, props: &mut Value) {
    for key in ["source", "report", "output"] {
        props[key] = json!({"type":"string","minLength":1});
    }
    for key in ["sensitivity", "motion_threshold"] {
        props[key] = json!({"type":"number","minimum":0,"maximum":1});
    }
    for key in ["min_pixels", "outline_width"] {
        props[key] = json!({"type":"integer","minimum":1});
    }
}

#[inline(never)]
fn properties_live_private_data_redaction(_name: &str, props: &mut Value) {
    // Match docs/private-data-redaction.md: x/y >= 0, width/height >= 1,
    // optional start_ms >= 0 and end_ms >= 1 with end_ms > start_ms,
    // tolerance >= 0 with no maximum, contrast >= 1 with no maximum,
    // strength >= 2, min_height >= 1, and bitrate_kbps <= u32::MAX.
    let uint = json!({"type":"integer","minimum":0});
    props["protected_windows"] = json!({"anyOf":[
        {"type":"string","description":"Comma-separated window or studio source IDs"},
        {"type":"array","items":{"anyOf":[{"type":"integer","minimum":1},{"type":"string","minLength":1}]}}
    ]});
    props["regions"] = json!({"type":"array","items":{
        "type":"object",
        "description":"Protected rectangle; when end_ms is supplied it must be greater than start_ms (default 0)",
        "additionalProperties":false,
        "required":["x","y","width","height"],
        "properties":{
            "x":uint,
            "y":uint,
            "width":{"type":"integer","minimum":1},
            "height":{"type":"integer","minimum":1},
            "start_ms":uint,
            "end_ms":{"type":"integer","minimum":1,"description":"Exclusive end time in milliseconds; must be greater than start_ms (default 0)"}
        }
    }});
    props["tolerance"] = json!({"type":"number","minimum":0});
    props["contrast"] = json!({"type":"integer","minimum":1});
    props["strength"]["minimum"] = json!(2);
    props["min_height"]["minimum"] = json!(1);
    // The codec input is u32; the documented maximum is exactly 4_294_967_295.
    props["bitrate_kbps"]["maximum"] = json!(u32::MAX);
}

#[inline(never)]
fn properties_watch_state(_name: &str, props: &mut Value) {
    props["threshold_percent"] = json!({"type":"number","minimum":0,"maximum":100});
    props["title"] = json!({"type":"integer","minimum":1,"maximum":u32::MAX});
    props["source"]["minLength"] = json!(1);
}

#[inline(never)]
fn properties_lip_sync_correction(_name: &str, props: &mut Value) {
    for key in ["sensitivity", "min_confidence", "mouth_x", "mouth_y"] {
        props[key]["minimum"] = json!(0);
        props[key]["maximum"] = json!(1);
    }
    for key in ["window_ms", "step_ms", "grain_ms", "max_offset_ms", "speech_high_hz", "mouth_width", "mouth_height"] {
        props[key]["exclusiveMinimum"] = json!(0);
    }
    for key in ["mouth_width", "mouth_height"] {
        props[key]["maximum"] = json!(1);
    }
    for key in ["fade_ms", "search_ms", "speech_low_hz"] {
        props[key]["minimum"] = json!(0);
    }
    props["drift_ppm"]["exclusiveMinimum"] = json!(-1000000);
    props["offset_ms"]["description"] = json!("Manual audio lag in ms. Positive means sound arrives late.");
    props["target_ms"]["description"] = json!("Desired audio lag after correction in ms.");
    props["audio_track"]["description"] = json!("Zero-based audio track in container order.");
    props["audio_codec"]["description"] = json!("Output audio codec: auto preserves lossless source codec/precision, or choose pcm, alac, flac, aac, ac3, opus, or vorbis.");
    props["audio_bit_depth"] = json!({
        "type": ["string", "integer"],
        "enum": ["auto", "16", "24", "32", "32f", "64f", 16, 24, 32],
        "description": "Output sample depth/format for PCM, ALAC, or FLAC (auto preserves source precision)."
    });
    props["audio_bitrate_kbps"] = json!({
        "type": "integer",
        "minimum": 0,
        "maximum": u32::MAX,
        "description": "Output bitrate in kbps for lossy codecs (0 selects codec default)."
    });
    props["segments"] = json!({
        "type": "array",
        "description": "Optional ordered non-overlapping timing segments for abrupt timing changes.",
        "items": {
            "type": "object",
            "required": ["start_ms", "end_ms"],
            "additionalProperties": false,
            "properties": {
                "start_ms": {"type": "number", "minimum": 0},
                "end_ms": {"type": "number", "exclusiveMinimum": 0},
                "offset_ms": {"type": "number"},
                "drift_ppm": {"type": "number", "exclusiveMinimum": -1000000}
            }
        }
    });
    props["source"]["minLength"] = json!(1);
    props["output"]["minLength"] = json!(1);
}

#[inline(never)]
fn properties_target_quality_encoding(_name: &str, props: &mut Value) {
    props["target_quality"] = json!({"type":"number","minimum":0,"maximum":100});
    for (key, min, max) in [
        ("min_qp", 0, 51),
        ("max_qp", 0, 51),
        ("qp_step", 1, 51),
        ("keyframe_interval", 1, u32::MAX),
        ("audio_kbps", 1, u32::MAX),
        ("histogram_bins", 4, 256),
        ("block_delta", 0, 255),
        ("block_change_percent", 0, 100),
        ("hard_cut_percent", 0, 100),
    ] {
        props[key] = json!({"type":"integer", "minimum":min, "maximum":max});
    }
    props["block_size"]["minimum"] = json!(2);
    props["adaptive_window"]["minimum"] = json!(4);
}

#[inline(never)]
fn properties_generation_loss_detection(_name: &str, props: &mut Value) {
    for key in ["sensitivity", "cut_threshold"] {
        props[key] = json!({"type":"number","minimum":0,"maximum":100});
    }
    props["source"]["minLength"] = json!(1);
    props["output"]["minLength"] = json!(1);
    props["output"]["description"] = json!("Optional JSON report path");
    props["min_repetitions"]["minimum"] = json!(3);
}

#[inline(never)]
fn properties_save_locations(_name: &str, props: &mut Value) {
            props["action"] = json!({"type":"string","enum":["status","configure","preview"]});
            props["action"]["description"] = json!("Report the configured locations, change them, or preview a destination");
            // An empty location clears the setting and keeps the existing
            // output location as the default, so empty text is valid here.
            props["audio_dir"] = json!({"type":"string","minLength":0,"description":"Separate save location for audio-only conversion outputs (empty uses the existing output location)"});
            props["video_dir"] = json!({"type":"string","minLength":0,"description":"Separate save location for video conversion outputs (empty uses the existing output location)"});
            props["name"] = json!({"type":"string","minLength":1,"description":"Output file name to preview, with or without an extension"});
            props["format"] = json!({"type":"string","minLength":1,"description":"Target format that fixes the output extension, for example flac or mp4"});
            props["kind"] = json!({"type":"string","enum":["audio","video"],"description":"Declared output kind, checked against the classified kind"});
            props["output"] = json!({"type":"string","minLength":1,"description":"Explicit per-job output override that wins over both locations"});
            props["output_dir"] = json!({"type":"string","minLength":0,"description":"Existing output location the flow would use when no location is configured"});
}

#[inline(never)]
fn properties_webp_sequence(_name: &str, props: &mut Value) {
    props["prefix"]["description"] = json!("Filename prefix without a path, drive or stream");
    props["quality"] = json!({"type":"integer","minimum":0,"maximum":100});
    for key in ["frame_start", "frame_count", "start_number", "digits"] {
        let min = u32::from(matches!(key, "start_number" | "digits"));
        props[key] = json!({"type":"integer","minimum":min,"maximum":u32::MAX});
    }
}

#[inline(never)]
fn properties_pcx_sequence(_name: &str, props: &mut Value) {
    props["action"]["enum"] = json!(["export", "import"]);
    props["pixel_format"]["enum"] = json!(["palette8", "rgb24", "rgba32"]);
    props["compression"]["enum"] = json!(["rle", "none"]);
    props["alpha"]["enum"] = json!(["keep", "discard"]);
    props["prefix"]["description"] = json!("Filename prefix without a path, drive or stream");
    for key in ["frame_start", "frame_count", "start_number", "digits"] {
        let min = u32::from(matches!(key, "start_number" | "digits"));
        let max = if key == "digits" { 250u32 } else { u32::MAX };
        props[key] = json!({"type":"integer","minimum":min,"maximum":max});
    }
    props["overwrite"] = json!({"type":"boolean"});
    props["manifest_write_buffer_bytes"] = json!({"type":"integer","minimum":0});
}

#[inline(never)]
fn properties_jpeg_sequence(_name: &str, props: &mut Value) {
    props["prefix"]["description"] = json!("Filename prefix without a path, drive or stream");
    props["quality"] = json!({"type":"integer","minimum":1,"maximum":100});
    props["restart_interval"] = json!({"type":"integer","minimum":0,"maximum":u16::MAX});
    for key in ["frame_start", "frame_count", "start_number", "digits"] {
        let min = u32::from(matches!(key, "start_number" | "digits"));
        props[key] = json!({"type":"integer","minimum":min,"maximum":u32::MAX});
    }
}

#[inline(never)]
fn properties_vhs_restore(_name: &str, props: &mut Value) {
    props["field_order"]["enum"] = json!([
        "auto",
        "frames",
        "top_field_first",
        "bottom_field_first",
        "unknown",
        "progressive",
        "psf",
        "top",
        "tff",
        "top-first",
        "top field first",
        "bottom",
        "bff",
        "bottom-first",
        "bottom field first"
    ]);
    props["deinterlace"]["enum"] =
        json!(["none", "bob", "blend", "adaptive", "field", "weave", "merge", "auto", "off"]);
}

#[inline(never)]
fn properties_audio_track_splitter(_name: &str, props: &mut Value) {
    props["input"] = json!({"type":"string","minLength":1});
}

#[inline(never)]
fn properties_web_page(_name: &str, props: &mut Value) {
    props["schema"] = json!({"type":"string","minLength":1});
    props["accepted_schemas"] = json!({"type":"array","items":{"type":"string","minLength":1}});
    props["required_capabilities"] =
        json!({"type":"array","items":{"type":"string","minLength":1}});
    props["source_descriptor"] = json!({"anyOf":[{"type":"string","minLength":1},{"type":"object","additionalProperties":true}]});
}

#[inline(never)]
fn properties_capture_studio_widgets(_name: &str, props: &mut Value) {
    capture::properties(props);
}

#[inline(never)]
fn properties_hotkey_macros(_name: &str, props: &mut Value) {
    shortcuts::properties(props);
}

#[inline(never)]
fn properties_video_filters(name: &str, props: &mut Value) {
    picture::properties(name, props);
    if name == "interchange_atoms" {
        for key in ["crop_x", "crop_y", "crop_width", "crop_height"] {
            props[key] = json!({"type":"integer"});
        }
    }
}

#[inline(never)]
fn properties_capture_playbooks(_name: &str, props: &mut Value) {
    let mut limits = record(json!({}));
    for key in [
        "playbook_bytes",
        "playbook_lines",
        "line_len",
        "variables",
        "name_len",
        "value_len",
        "triggers",
        "actions",
        "expression_len",
        "ast_depth",
        "eval_steps",
        "string_len",
    ] {
        limits["properties"][key] = json!({"type":["integer","null"],"minimum":0});
    }
    props["limits"] = limits;
}

#[inline(never)]
fn properties_timeline_edl(_name: &str, props: &mut Value) {
    let text = json!({"type":"string"});

    props["sources"] = json!({"type":["object","array"],"additionalProperties":text,
                "items":record(json!({"reel":text,"path":text}))});
}

#[inline(never)]
fn properties_nested_sequences(_name: &str, props: &mut Value) {
    let uint = json!({"type":"integer","minimum":0});
    let text = json!({"type":"string"});

    let cut = json!({"type":"string","format":"multiline"});
    props["sources"] = json!({"type":["object","array"],"additionalProperties":text.clone(),
                "items":record(json!({"reel":text.clone(),"path":text.clone()}))});
    props["sequences"] = json!({"type":"object","additionalProperties":cut.clone()});
    props["changes"] = json!({"type":"object","additionalProperties":cut});
    props["placements"]["items"] = record(json!({
                "parent":text.clone(),"sequence":text.clone(),"track":uint,
                "at":{"type":"number"},"source_in":{"type":"number"},"source_out":{"type":"number"},
                "transition":{"type":"string","enum":["C","D"]}}));
}

#[inline(never)]
fn properties_qoi_sequence(_name: &str, props: &mut Value) {
    let text = json!({"type":"string"});

    props["sources"] = json!({"type":["object","array"],"additionalProperties":text,
                "items":record(json!({"reel":text,"path":text}))});
}

#[inline(never)]
fn properties_bmp_sequence(_name: &str, props: &mut Value) {
    let text = json!({"type":"string"});

    props["bit_depth"] = json!({"type":"integer","enum":[24,32]});
    props["sources"] = json!({"type":"object","additionalProperties":text});
    props["timeline_text"] = json!({"type":"string","format":"multiline"});
}

#[inline(never)]
fn properties_jpeg_xl_sequence_export(_name: &str, props: &mut Value) {
    // A panel choice control answers with text and the command line
    // and RPC answer with a number, so both spellings are accepted.
    // Zero follows the source depth.
    props["name"]["description"] =
        json!("Filename pattern inside the output directory without path separators or traversal");
    props["bit_depth"] = json!({
        "type": ["integer", "string"],
        "enum": [0, 8, 10, 12, 16, "0", "8", "10", "12", "16"]
    });
    props["color_profile"] = json!({
        "type": "string",
        "enum": [
            "auto",
            "srgb",
            "bt709",
            "display_p3",
            "p3_pq",
            "bt2020_sdr",
            "bt2020_pq",
            "bt2020_hlg",
            "linear_srgb",
            "linear_bt2020"
        ]
    });
    props["icc_profile"] = json!({
        "type": "string",
        "description": "Optional path to an ICC profile file (.icc/.icm) to embed into each exported JPEG XL frame"
    });
    props["intensity_target"] = json!({
        "type": "number",
        "minimum": 0,
        "maximum": 65504,
        "description": "Target peak luminance in nits (0 = automatic for the active transfer function)"
    });
    props["encoding_mode"] = json!({
        "type": "string",
        "enum": ["auto", "modular", "vardct"],
        "description": "JPEG XL coding mode (auto selects modular for lossless and vardct for lossy quality)"
    });
    props["progressive"] = json!({
        "type": "boolean",
        "description": "Enable progressive coding (multi-pass spectral in VarDCT, Haar Squeeze pyramid in Modular)"
    });
    props["passes"] = json!({
        "type": "integer",
        "minimum": 0,
        "maximum": 11,
        "description": "Progressive pass count (0 = automatic, 1..=11 per ISO/IEC 18181-1)"
    });
    props["max_icc_profile_bytes"] = json!({
        "type": "integer",
        "minimum": 0,
        "description": "Maximum ICC profile size in bytes (default 67108864; 0 = uncapped; automatically uncapped in YOLO mode)"
    });
    props["memory_budget_bytes"] = json!({
        "type": "integer",
        "minimum": 0,
        "description": "Optional resident memory budget override in bytes (0 = follow active Standard/Performance/YOLO budget policy)"
    });
    props["accelerator"] = json!({
        "type": "string",
        "enum": ["auto", "gpu", "simd", "cpu"],
        "description": "Hardware acceleration policy (auto probes GPU -> CPU SIMD -> multicore scalar CPU fallback)"
    });
    props["workers"] = json!({"type":"integer","minimum":0});
    props["read_cache_frames"] = json!({
        "type": "integer",
        "minimum": 0,
        "description": "Decoded frame cache capacity per video reader (0 = automatic for active Standard/Performance/YOLO resource mode; positive values floor at 2 slots)"
    });
    props["overwrite"] = json!({
        "type": "boolean",
        "description": "Allow replacing existing output files (defaults to false; refuses collisions before writing)"
    });
    props["yolo"] = json!({"type":"boolean"});
}

#[inline(never)]
fn properties_halftone_print(_name: &str, props: &mut Value) {
    props["cell_size"] = json!({"type":"integer","minimum":1});
    props["angle"] = json!({"type":"number","minimum":0,"maximum":180});
    props["angle_step"] = json!({"type":"number","minimum":-180,"maximum":180});
    props["dither_strength"] = json!({"type":"number","minimum":0,"maximum":1});
    props["intensity"] = json!({"type":"number","minimum":0,"maximum":4});
    props["black_generation"] = json!({"type":"number","minimum":0,"maximum":1});
    props["workers"] = json!({"type":"integer","minimum":0});
    props["bitrate_kbps"] = json!({"type":"integer","minimum":0,"maximum":u32::MAX});
    for key in ["ink", "paper"] {
        props[key] = json!({"type":"string","minLength":0,"maxLength":7});
    }
}

#[inline(never)]
fn properties_emboss_effect(_name: &str, props: &mut Value) {
            props["angle"] = json!({"type":"number","minimum":0});
            for key in ["strength", "depth", "contrast", "blend"] {
                props[key] = json!({"type":"number","minimum":0});
            }
            props["grayscale"] = json!({"type":"boolean"});
            props["workers"] = json!({"type":"integer","minimum":0});
            props["bitrate_kbps"] = json!({"type":"integer","minimum":1,"maximum":u32::MAX});
            props["time_range_start"] = json!({"type":"number","minimum":0});
            props["time_range_end"] = json!({"type":"number","minimum":0});
            props["keyframes"] = json!({"type":"array","items":{"type":"object",
                "additionalProperties":false,
                "required":["time"],
                "properties":{
                    "time":{"type":"number","minimum":0},
                    "angle":{"type":"number","minimum":0},
                    "strength":{"type":"number","minimum":0},
                    "depth":{"type":"number","minimum":0},
                    "contrast":{"type":"number","minimum":0},
                    "blend":{"type":"number","minimum":0},
                    "grayscale":{"type":"boolean"}}}});
}

#[inline(never)]
fn properties_oil_paint_effect(_name: &str, props: &mut Value) {
    // Every published bound and its exact reference value (the same table is
    // kept in `docs/oil-paint-effect.md`):
    // - brush_size / stroke_length / directions / canvas_grain minimum 1: one
    //   pixel or angular partition is the discrete grid floor.
    // - brush_layers minimum 1: a painting carries at least one brush layer.
    // - palette_colors minimum 2: a multi-colour palette needs at least two
    //   distinct swatches.
    // - share controls (palette_strength, paint_relief, detail,
    //   canvas_texture, blend, anisotropy, temporal_smoothing) minimum 0
    //   maximum 1: the unit interval [0, 1] (0 = none, 1 = full).
    // - spacing minimum 0.25 with no maximum: exact reference 0.25 (half of
    //   the 0.5 smallest demonstrated grid-spacing factor; see Research
    //   references in `docs/oil-paint-effect.md`), with the 1-pixel lattice
    //   floor bounding the densest packing.
    // - jpeg_quality minimum 1 maximum 100: ITU-T T.81 JPEG quality scale.
    // - seed / workers / accelerator_min_edge / bitrate_kbps minimum 0: the
    //   natural non-negative integer floor (workers 0 selects automatic
    //   capacity; accelerator_min_edge 0 disables any small-image cutoff).
    props["brush_size"] = json!({"type":"integer","minimum":1});
    props["stroke_length"] = json!({"type":"integer","minimum":1});
    props["brush_layers"] = json!({"type":"integer","minimum":1});
    props["palette_colors"] = json!({"type":"integer","minimum":2});
    props["palette_strength"] = json!({"type":"number","minimum":0,"maximum":1});
    props["paint_relief"] = json!({"type":"number","minimum":0,"maximum":1});
    props["light_angle"] = json!({"type":"number"});
    props["detail"] = json!({"type":"number","minimum":0,"maximum":1});
    props["canvas_texture"] = json!({"type":"number","minimum":0,"maximum":1});
    props["canvas_grain"] = json!({"type":"integer","minimum":1});
    props["blend"] = json!({"type":"number","minimum":0,"maximum":1});
    props["directions"] = json!({"type":"integer","minimum":1});
    props["anisotropy"] = json!({"type":"number","minimum":0,"maximum":1});
    props["temporal_smoothing"] = json!({"type":"number","minimum":0,"maximum":1});
    // Exact reference: 0.25 (half of the 0.5 smallest demonstrated grid-
    // spacing factor; see Research references in `docs/oil-paint-effect.md`).
    props["spacing"] = json!({"type":"number","minimum":0.25});
    props["seed"] = json!({"type":"integer","minimum":0});
    props["workers"] = json!({"type":"integer","minimum":0});
    props["bitrate_kbps"] = json!({"type":"integer","minimum":0,"maximum":u32::MAX});
    props["accelerator"] = json!({"type":"string","enum":["auto","gpu","npu","simd","cpu"]});
    props["accelerator_min_edge"] = json!({"type":"integer","minimum":0});
    props["jpeg_quality"] = json!({"type":"integer","minimum":1,"maximum":100,"default":92});
    props["jpeg_subsampling"] = json!({"type":"string","enum":["444","422","420"],"default":"444"});
}

#[inline(never)]
fn properties_posterize_effect(_name: &str, props: &mut Value) {
    // Published GIMP Posterize defines 2..=256 levels per channel;
    // MIN_LEVELS (1) is a product-defined single-level midpoint extension
    // with no artificial upper ceiling beyond u32::MAX.
    props["levels"] = json!({"type":"integer","minimum":crate::posterize_effect::MIN_LEVELS});
    props["dither"] = json!({"type":"string","enum":["none","ordered","floyd_steinberg"]});
    // Linear dry/wet blend factor on the closed unit interval [0, 1].
    props["strength"] = json!({"type":"number","minimum":0,"maximum":1});
    // Source timeline timestamps start at 0 s (frame 0) with no upper cap.
    props["start_seconds"] = json!({"type":"number","minimum":0});
    props["end_seconds"] = json!({"type":"number","minimum":0});
    // 0 selects automatic resource-policy scheduling; positive values pick explicit workers.
    props["workers"] = json!({"type":"integer","minimum":0});
    // Compute accelerator preference (R20).
    props["accelerator"] = json!({"type":"string","enum":["auto","gpu","npu","simd","cpu"]});
    // Positive 32-bit unsigned bitrate in kbps (1..=u32::MAX, matching chroma_key::parse_bitrate_kbps).
    props["bitrate_kbps"] = json!({"type":"integer","minimum":1,"maximum":u32::MAX});
    props["keyframes"] = json!({
        "type":"array",
        "items":{
            "type":"object",
            "required":["time_ms"],
            "additionalProperties":false,
            "properties":{
                // Timeline moment in whole milliseconds from frame 0 (>= 0).
                "time_ms":{"type":"integer","minimum":0},
                "levels":{"type":"integer","minimum":crate::posterize_effect::MIN_LEVELS},
                "strength":{"type":"number","minimum":0,"maximum":1},
                "dither":{"type":"string","enum":["none","ordered","floyd_steinberg"]},
                "easing":{"type":"string","enum":[
                    "ease_in_out","linear","ease_in","ease_out","hold"
                ]}
            }
        }
    });
}

/// Schema bounds for `privacy_pixelation`:
/// - `x`, `y` in `[0, 1]` and `width`, `height` in `(0, 1]`: normalized frame
///   coordinates relative to picture width and height.
/// - `feather`, `blur_radius`, `workers`, `frame`, `start_frame`, `end_frame`,
///   `start_seconds`, `end_seconds` >= `0`: non-negative domains with no upper cap.
/// - `block_size` >= `1`: at least 1 pixel per mosaic block, with no upper cap.
/// - `rotation`: finite degrees with no artificial lower or upper cap.
/// - `bitrate_kbps` in `[0, u32::MAX]`: natural `u32` range of `parse_bitrate_kbps`.
/// - `color` length `0..=7`: W3C CSS Color Level 4 6-digit `#RRGGBB` hex string
///   (7 ASCII characters, or empty string when unset in form state).
#[inline(never)]
fn properties_privacy_pixelation(_name: &str, props: &mut Value) {
    props["invert"] = json!({"type":"boolean"});
    props["feather"] = json!({"type":"number","minimum":0});
    props["workers"] = json!({"type":"integer","minimum":0});
    props["accelerator"] = json!({"type":"string","enum":["auto","gpu","npu","simd","cpu"]});
    props["bitrate_kbps"] = json!({"type":"integer","minimum":0,"maximum":u32::MAX});
    let keyframe_properties = json!({
        "frame":{"type":"integer","minimum":0},
        "x":{"type":"number","minimum":0,"maximum":1},
        "y":{"type":"number","minimum":0,"maximum":1},
        "width":{"type":"number","exclusiveMinimum":0,"maximum":1},
        "height":{"type":"number","exclusiveMinimum":0,"maximum":1},
        "rotation":{"type":"number"},
        "feather":{"type":"number","minimum":0},
        "block_size":{"type":"integer","minimum":1},
        "blur_radius":{"type":"number","minimum":0},
        "color":{"type":"string","minLength":0,"maxLength":7},
        "effect":{"type":"string","enum":["pixelate","blur","fill"]}
    });
    let region_properties = json!({
        "shape":{"type":"string","enum":["rectangle","ellipse"]},
        "x":{"type":"number","minimum":0,"maximum":1},
        "y":{"type":"number","minimum":0,"maximum":1},
        "width":{"type":"number","exclusiveMinimum":0,"maximum":1},
        "height":{"type":"number","exclusiveMinimum":0,"maximum":1},
        "rotation":{"type":"number"},
        "feather":{"type":"number","minimum":0},
        "effect":{"type":"string","enum":["pixelate","blur","fill"]},
        "block_size":{"type":"integer","minimum":1},
        "blur_radius":{"type":"number","minimum":0},
        "color":{"type":"string","minLength":0,"maxLength":7},
        "invert":{"type":"boolean"},
        "start_frame":{"type":"integer","minimum":0},
        "end_frame":{"type":"integer","minimum":0},
        "start_seconds":{"type":"number","minimum":0},
        "end_seconds":{"type":"number","minimum":0},
        "keyframes":{"type":"array","items":{"type":"object","properties":keyframe_properties,"required":["frame"]}}
    });
    props["regions"] = json!({
        "type":"array",
        "items":{"type":"object","properties":region_properties}
    });
}

#[inline(never)]
fn properties_kaleidoscope(_name: &str, props: &mut Value) {
    let uint = json!({"type":"integer","minimum":0});
    props["segments"] = json!({"type":"integer","minimum":1});
    props["center_x"] = json!({"type":"number"});
    props["center_y"] = json!({"type":"number"});
    props["rotation"] = json!({"type":"number"});
    props["source_rotation"] = json!({"type":"number"});
    props["zoom"] = json!({"type":"number","exclusiveMinimum":0});
    props["blend"] = json!({"type":"number","minimum":0,"maximum":1});
    props["edge_mode"] =
        json!({"type":"string","enum":["mirror","clamp","wrap","transparent","color"]});
    props["edge_color"] = json!({"type":"string","minLength":0,"maxLength":7});
    props["sampling"] = json!({"type":"string","enum":["bicubic","bilinear","lanczos"]});
    props["keyframes"] = json!({
        "type": "array",
        "items": record(json!({
            "time_ms": uint,
            "frame": uint,
            "center_x": {"type":"number"},
            "center_y": {"type":"number"},
            "rotation": {"type":"number"},
            "zoom": {"type":"number","exclusiveMinimum":0},
            "easing": {"type":"string","enum":["linear","hold","ease_in","ease_out","ease_in_out"]}
        }))
    });
    props["workers"] = json!({"type":"integer","minimum":0});
    props["bitrate_kbps"] = json!({"type":"integer","minimum":0,"maximum":u32::MAX});
}

#[inline(never)]
fn properties_tilt_shift(_name: &str, props: &mut Value) {
    props["position"] = json!({"type":"number"});
    props["angle"] = json!({"type":"number"});
    props["focus_width"] = json!({"type":"number","minimum":0});
    props["transition_width"] = json!({"type":"number","minimum":0});
    props["max_blur"] = json!({"type":"number","minimum":0});
    props["saturation"] = json!({"type":"number","minimum":0});
    props["contrast"] = json!({"type":"number","minimum":0});
    props["preview_focus"] = json!({"type":"boolean"});
    props["preview_frame"] = json!({"type":"integer","minimum":0});
    props["workers"] = json!({"type":"integer","minimum":0});
    props["bitrate_kbps"] = json!({"type":"integer","minimum":0,"maximum":u32::MAX});
    props["keyframes"] = json!({
        "type": "array",
        "items": record(json!({
            "time_seconds": {"type": "number", "minimum": 0},
            "frame": {"type": "integer", "minimum": 0},
            "position": {"type": "number"},
            "angle": {"type": "number"},
            "focus_width": {"type": "number", "minimum": 0},
            "transition_width": {"type": "number", "minimum": 0},
            "max_blur": {"type": "number", "minimum": 0},
            "saturation": {"type": "number", "minimum": 0},
            "contrast": {"type": "number", "minimum": 0},
            "easing": {"type": "string", "enum": ["linear", "hold", "ease_in", "ease_out", "ease_in_out"]}
        }))
    });
}

#[inline(never)]
fn properties_motion_blur(_name: &str, props: &mut Value) {
    props["strength"] = json!({"type":"number","minimum":0});
    props["angle"] = json!({"type":"number"});
    props["center_x"] = json!({"type":"number"});
    props["center_y"] = json!({"type":"number"});
    props["samples"] = json!({"type":"integer","minimum":0});
    props["shutter_angle"] = json!({"type":"number","minimum":0});
    props["blend"] = json!({"type":"number","minimum":0,"maximum":1});
    props["temporal_frames"] = json!({"type":"integer","minimum":1});
    props["temporal_decay"] = json!({"type":"number","minimum":0,"maximum":1});
    props["workers"] = json!({"type":"integer","minimum":0});
    props["max_cached_frames"] = json!({"type":"integer","minimum":0});
    props["bitrate_kbps"] = json!({"type":"integer","minimum":1,"maximum":u32::MAX});
    props["keyframes"]["items"] = json!({
        "type": "object",
        "required": ["frame"],
        "additionalProperties": false,
        "properties": {
            "frame": {"type": "integer", "minimum": 0},
            "strength": {"type": "number", "minimum": 0},
            "angle": {"type": "number"},
            "center_x": {"type": "number"},
            "center_y": {"type": "number"}
        }
    });
}

#[inline(never)]
fn properties_bloom_effect(_name: &str, props: &mut Value) {
    for key in ["source", "output"] {
        props[key] = json!({"type":"string","minLength":1});
    }
    for (key, description) in [
        (
            "threshold",
            "Linear highlight level relative to diffuse white",
        ),
        (
            "softness",
            "Half-width of the threshold knee in linear light",
        ),
        ("radius", "Width of the broadest halo in pixels"),
        ("intensity", "Gain applied to the scattered light"),
    ] {
        props[key] = json!({"type":"number","minimum":0,"description":description});
    }
    props["tint"] = json!({"type":"string","description":"RGB multipliers in #RRGGBB notation"});
    props["blend"] = json!({"type":"number","minimum":0,"maximum":1});
    props["workers"] =
        json!({"type":"integer","minimum":0,"description":"Zero uses all available CPUs"});
}

fn properties_watercolor_effect(_name: &str, props: &mut Value) {
    props["wash_strength"] = json!({"type":"number","minimum":0,"maximum":1});
    props["edge_intensity"] = json!({"type":"number","minimum":0,"maximum":2});
    props["palette_detail"] = json!({
        "type":"integer",
        "minimum":crate::watercolor_effect::MIN_PALETTE_DETAIL,
        "maximum":crate::watercolor_effect::MAX_PALETTE_DETAIL
    });
    props["paper_texture"] = json!({"type":"number","minimum":0,"maximum":1});
    props["blend"] = json!({"type":"number","minimum":0,"maximum":1});
    props["temporal_smooth"] = json!({"type":"number","minimum":0,"maximum":1});
    props["paper_color"] = json!({"type":"string","minLength":0,"maxLength":7});
    props["workers"] = json!({"type":"integer","minimum":0});
    props["bitrate_kbps"] = json!({"type":"integer","minimum":0,"maximum":u32::MAX});
}

#[inline(never)]
fn properties_face_recovery(_name: &str, props: &mut Value) {
    for key in [
        "strength",
        "denoise",
        "deblock",
        "deblur",
        "skin_preserve",
        "temporal_smoothing",
    ] {
        props[key] = json!({"type":"number","minimum":0,"maximum":1});
    }
    props["blend_feather"] = json!({"type":"number","minimum":0});
    props["detection_threshold"] = json!({"type":"number","minimum":0,"maximum":1});
    props["proposal_gate_ratio"] = json!({"type":"number","minimum":0});
    props["refine_gate_ratio"] = json!({"type":"number","minimum":0});
    props["proposal_nms_iou"] = json!({"type":"number","minimum":0,"maximum":1});
    props["max_proposals"] = json!({"type":"integer","minimum":0});
    props["min_face_size"] = json!({"type":"integer","minimum":8});
    props["max_faces"] = json!({"type":"integer","minimum":0});
    props["analysis_max_dim"] = json!({"type":"integer","minimum":0});
    props["selected_regions"] = json!({
        "anyOf": [
            {"type":"string","minLength":0},
            {"type":"array","items":{"type":"integer","minimum":1}}
        ]
    });
    props["workers"] = json!({"type":"integer","minimum":0});
    props["bitrate_kbps"] = json!({"type":"integer","minimum":0,"maximum":u32::MAX});
}

#[inline(never)]
fn properties_psd_sequence(_name: &str, props: &mut Value) {
    let text = json!({"type":"string"});

    props["bit_depth"] = json!({"type":"integer","enum":[1,8,16,32]});
    props["color_mode"] = json!({
        "type": "string",
        "enum": [
            "bitmap",
            "grayscale",
            "indexed",
            "rgb",
            "cmyk",
            "multichannel",
            "duotone",
            "lab"
        ]
    });
    props["sources"] = json!({"type":"object","additionalProperties":text});
    props["timeline_text"] = json!({"type":"string","format":"multiline"});
    props["codec"] = json!({"type":"string","enum":["lossless","h264"]});
    props["bitrate_kbps"] = json!({"type":"integer","minimum":1});
    props["read_cache_frames"] = json!({"type":"integer","minimum":0});
    props["queue_depth"] = json!({"type":"integer","minimum":0});
}

#[inline(never)]
fn properties_dds_sequence(_name: &str, props: &mut Value) {
    let uint = json!({"type":"integer","minimum":0});
    let text = json!({"type":"string"});

    props["compression"] = json!({
        "type":"string",
        "enum":[
            "uncompressed_rgba",
            "uncompressed_rgba16",
            "uncompressed_rgba16f",
            "bc1",
            "bc2",
            "bc3",
            "bc4",
            "bc5",
            "bc6",
            "bc7"
        ]
    });
    props["header"] = json!({"type":"string","enum":["classic","dx10"]});
    props["alpha"] = json!({"type":"string","enum":["source","opaque","premultiplied"]});
    props["import_codec"] = json!({
        "type":"string",
        "enum":["auto","uncompressed_rgba","prores_4444","prores_4444_xq","h264"]
    });
    props["bitrate_kbps"] = uint.clone();
    props["read_cache_frames"] = uint.clone();
    props["memory_budget_mb"] = uint.clone();
    props["folder"] = text.clone();
}

#[inline(never)]
fn properties_sgi_rgb_sequence(_name: &str, props: &mut Value) {
    let text = json!({"type":"string"});

    props["bit_depth"] = json!({"type":"string","enum":["8","16"]});
    props["channels"] = json!({"type":"string","enum":["1","2","3","4"]});
    props["compression"] = json!({"type":"string","enum":["verbatim","rle"]});
    props["resource_mode"] =
        json!({"type":"string","enum":["auto","standard","performance","yolo"]});
    props["memory_budget_bytes"] = json!({"type":"integer","minimum":0});
    props["frame_digits"] = json!({"type":"integer","minimum":1,"maximum":u32::MAX});
    props["fps"] = json!({"type":"integer","minimum":0,"maximum":u32::MAX});
    props["denominator"] = json!({"type":"integer","minimum":1,"maximum":u32::MAX});
    props["frame_step"] = json!({"type":"integer","minimum":1});
    props["sources"] = json!({"type":"object","additionalProperties":text});
    props["timeline_text"] = json!({"type":"string","format":"multiline"});
}

#[inline(never)]
fn properties_proxy_smartrender(_name: &str, props: &mut Value) {
    let uint = json!({"type":"integer","minimum":0});

    props["spans"]["items"] = record(json!({"start":uint,"end":uint}));
    props["switches"]["items"] = record(json!({"frame":uint,"proxy":{"type":"boolean"}}));
}

#[inline(never)]
fn properties_media_organizer(_name: &str, props: &mut Value) {
    let text = json!({"type":"string"});

    props["tag_source"] = text.clone();
    props["extensions"]["items"] = text;
}

#[inline(never)]
fn properties_transport_srt(_name: &str, props: &mut Value) {
    let uint = json!({"type":"integer","minimum":0});
    let text = json!({"type":"string"});

    props["packets"]["items"] = record(json!({"kind":uint,"pts_ms":uint,"payload_base64":text}));
}

#[inline(never)]
fn properties_codec_widgets(_name: &str, props: &mut Value) {
    let text = json!({"type":"string"});

    props["commands"]["items"] = record(json!({"widget":text,"command":text}));
}

#[inline(never)]
fn properties_live_chapter_markers(_name: &str, props: &mut Value) {
    let uint = json!({"type":"integer","minimum":0});

    let metadata = json!({"type":"object","additionalProperties":{"type":["string","boolean","number"],"minLength":0}});
    props["metadata"] = metadata.clone();
    props["markers"]["items"] = record(
        json!({"id":uint,"at_ms":uint,"label":{"type":"string","minLength":0},
                "source":{"type":["string","null"]},"metadata":{"anyOf":[metadata,{"type":"null"}]}}),
    );
}

#[inline(never)]
fn properties_scene_collections(_name: &str, props: &mut Value) {
    let text = json!({"type":"string"});
    props["replacements"]["additionalProperties"] = text;
}

#[inline(never)]
fn properties_subtitle_image_recognition(_name: &str, props: &mut Value) {
    // The confidence of a reading is a fraction of one, and the time a
    // cue moves by may be a negative number of milliseconds.
    props["minimum_confidence"] = json!({"type":"number","minimum":0.0,"maximum":1.0});
    props["review_threshold"] = json!({"type":"number","minimum":0.0,"maximum":1.0});
    props["offset_ms"] = json!({"type":"integer"});
    props["space_gap"] = json!({"type":"integer","minimum":0});
    props["workers"] = json!({"type":"integer","minimum":0});
    props["overwrite"] = json!({"type":"boolean"});
}

#[inline(never)]
fn properties_watch_folder_auto_convert(_name: &str, props: &mut Value) {
    let text = json!({"type":"string"});

    props["folders"] = json!({"type":["string","array"],"items":{"type":"string"}});
    props["queue"] = text.clone();
    props["stream"] = json!({"type":"boolean"});
}

#[inline(never)]
fn properties_midi_control(_name: &str, props: &mut Value) {
    let text = json!({"type":"string"});

    let color = json!({"type":"array","items":{"type":"integer","minimum":0,"maximum":127},"minItems":3,"maxItems":3});
    let action = json!({"type":"object","properties":{
                "kind":{"type":"string","minLength":1},
                "scene":text,
                "label":{"type":"string","minLength":0},
                "name":text,
                "root":{"type":"string","minLength":0},
                "source":{"type":"string","minLength":0},
                "destination":{"type":"string","minLength":0}
            },"required":["kind"],"additionalProperties":false});
    let binding = record(json!({"trigger":text,"action":action}));
    let profile_doc = record(json!({"name":text,"bindings":{"type":"array","items":binding}}));
    props["profile"] = json!({"anyOf":[text, profile_doc]});
    props["bindings"] = json!({"type":"array","items":binding});
    props["target"] = json!({"anyOf":[text, action]});
    props["bytes"] = json!({"anyOf":[text, {"type":"array","items":{"type":"integer","minimum":0,"maximum":255}}]});
    props["colors"] = record(json!({"idle":color,"fired":color,"learning":color}));
    props["learn_timeout_ms"] = json!({"type":"integer","minimum":1});
    props["message"] = record(json!({
        "kind":{"type":"string","enum":["note_on","note_off","control_change","program_change","channel_pressure","pitch_bend","system"]},
        "channel":{"type":"integer","minimum":1,"maximum":16},
        "note":{"type":"integer","minimum":0,"maximum":127},
        "velocity":{"type":"integer","minimum":0,"maximum":127},
        "controller":{"type":"integer","minimum":0,"maximum":127},
        "program":{"type":"integer","minimum":0,"maximum":127},
        "value":{"type":"integer","minimum":0,"maximum":16383},
        "event":text
    }));
}

#[inline(never)]
fn properties_render_queue(_name: &str, props: &mut Value) {
    let text = json!({"type":"string"});

    // The queue supplies the paths, action and worker count itself.
    let mut grade = direct("color_scopes", "", "")["inputSchema"].take();
    let allowed = crate::color_scopes::allowed_fields_for_action("grade")
        .expect("grade is a colour scopes action");
    grade["properties"]
        .as_object_mut()
        .unwrap()
        .retain(|key, _| {
            allowed.contains(&key.as_str())
                && !matches!(key.as_str(), "action" | "source" | "output" | "workers")
        });
    props["color_scopes"] = grade;
    props["action"]["enum"]
        .as_array_mut()
        .unwrap()
        .push(json!("watch"));
    props["steps"]["items"] = json!({"$ref":"#/$defs/media_step"});
    let settings = record(json!({"bitrate_kbps":text, "height":text}));
    props["settings"] = settings.clone();
    props["ignore_suffixes"]["items"] = text.clone();
    let profile = record(
        json!({"name":text,"output_suffix":text,"settings":settings,"steps":props["steps"]}),
    );
    props["presets"]["items"] = profile.clone();
    props["preset"] = json!({"anyOf":[text,profile]});
}

#[inline(never)]
fn properties_teletext_subtitles(_name: &str, props: &mut Value) {
    props["page"] = json!({"type":"integer","anyOf":[{"const":0},{"type":"integer","minimum":100,"maximum":899}]});
    for key in ["pid", "output_pid"] {
        props[key] = json!({"type":"integer","anyOf":[{"const":0},{"type":"integer","minimum":32,"maximum":8190}]});
    }
    props["final_hold_ms"] = json!({"type":"integer","minimum":1});
}

#[inline(never)]
fn properties_faded_color_restoration(_name: &str, props: &mut Value) {
    // Settings::validate defines unit fractions 0..1, percentiles 0..100,
    // and nonnegative seconds. Zero selects automatic workers/cache or
    // lossless coding. Encoder bitrate uses u32. A path needs one character.
    // Positive chroma dimensions follow YuvPicture (u32). The previous minimum
    // was 16 samples per axis at 486cf20d, src/faded_color_restoration.rs:827.
    props["min_chroma_tile"] = json!({"type":"integer","minimum":1,"maximum":u32::MAX,
        "default":disc_library::faded_color_restoration::DEFAULT_MIN_CHROMA_TILE,
        "description":"Minimum width and height in chroma samples for GPU/NPU color balancing"});
    for key in [
        "strength",
        "balance_strength",
        "contrast_strength",
        "color_strength",
        "target_black",
        "target_white",
        "target_chroma",
        "neutral_radius",
        "lighting_protection",
        "cut_threshold",
        "drift_tracking",
    ] {
        props[key] = json!({"type":"number","minimum":0,"maximum":1});
    }
    for key in ["black_percentile", "white_percentile"] {
        props[key] = json!({"type":"number","minimum":0,"maximum":100});
    }
    props["temporal_smoothing"] = json!({"type":"number","minimum":0,"description":"Time constant in seconds, zero disables smoothing"});
    props["workers"] = json!({"type":"integer","minimum":0,"description":"Zero selects automatic CPU scheduling; positive values request that many workers"});
    props["read_cache_frames"] = json!({"type":"integer","minimum":0,"description":"Decoded frame cache capacity per video reader (0 = automatic for active Standard/Performance/YOLO resource mode; positive values floor at 2 slots)"});
    props["accelerator"] = json!({"type":"string","enum":["auto","gpu","npu","simd","cpu"],"description":"Compute accelerator policy (auto schedules compatible GPU/NPU/media/SIMD accelerators by default with deterministic CPU fallback)"});
    props["bitrate_kbps"] = json!({"type":"integer","minimum":0,"maximum":u32::MAX,"description":"Zero selects lossless video"});
    props["source"]["minLength"] = json!(1);
    props["output"]["minLength"] = json!(1);
}

#[inline(never)]
fn properties_rolling_shutter(_name: &str, props: &mut Value) {
    props["audio_bitrate_kbps"] = json!({"type":"integer","minimum":1,"maximum":u32::MAX});
    props["shear_sample_rows"] = json!({"type":"integer","minimum":2,"maximum":u32::MAX});
}

#[inline(never)]
fn properties_tiff_sequence_export(_name: &str, props: &mut Value) {
    // A panel choice control answers with text and the command line
    // and RPC answer with a number, so both spellings are accepted.
    props["bits_per_sample"] = json!({
        "type": ["integer", "string"],
        "enum": [1, 8, 16, 32, 64, "1", "8", "16", "32", "64"]
    });
    props["resolution_unit"] = json!({
        "type": ["integer", "string"],
        "enum": [1, 2, 3, "1", "2", "3"]
    });
    props["step"] = json!({
        "type": ["integer", "string"],
        "minimum": 1
    });
    props["channel_bits"] = json!({
        "type": ["string", "array"],
        "items": {"type": "integer", "minimum": 1, "maximum": 64}
    });
    props["channel_sample_formats"] = json!({
        "type": ["string", "array"],
        "items": {"type": "string", "enum": ["unsigned", "signed", "float"]}
    });
}

#[inline(never)]
fn properties_adaptive_stream_export(_name: &str, props: &mut Value) {
    props["formats"] = json!({
        "anyOf": [
            {"type": "string"},
            {"type": "array", "items": {"type": "string"}}
        ]
    });
    props["renditions"] = json!({
        "anyOf": [
            {"type": "string"},
            {"type": "array", "items": {"anyOf": [
                {"type": "integer", "minimum": 16},
                {"type": "object"}
            ]}}
        ]
    });
    props["audio_tracks"] = json!({
        "anyOf": [
            {"type": "string"},
            {"type": "integer", "minimum": 0},
            {"type": "array", "items": {"anyOf": [
                {"type": "string"},
                {"type": "integer", "minimum": 0}
            ]}}
        ]
    });
    props["subtitles"] = json!({
        "anyOf": [
            {"type": "string"},
            {"type": "array", "items": {"type": "string"}}
        ]
    });
    props["subtitle_languages"] = json!({
        "anyOf": [
            {"type": "string"},
            {"type": "array", "items": {"type": "string"}}
        ]
    });
    props["fps"] = json!({
        "anyOf": [
            {"type": "string"},
            {"type": "integer", "minimum": 1}
        ]
    });
    props["naming"] = json!({
        "anyOf": [
            {"type": "string"},
            {"type": "object", "additionalProperties": {"type": "string"}}
        ]
    });
}

#[inline(never)]
fn properties_copy_repair(_name: &str, props: &mut Value) {
    let text = json!({"type":"string","minLength":1});
    props["source"] = json!({
        "type": "string",
        "minLength": 1,
        "description": "The damaged media file or disc folder to repair."
    });
    props["copies"] = json!({
        "description": "Candidate duplicate copies: one path, or a list of paths. A folder copy supplies the file named after each damaged file.",
        "type": ["string", "array"],
        "minLength": 1,
        "minItems": 1,
        "items": {
            "anyOf": [
                {"type": "string", "minLength": 1},
                record(json!({"copies": text.clone()}))
            ]
        }
    });
    props["output"] = json!({
        "type": "string",
        "minLength": 1,
        "description": "The repaired file or folder to write. The default sits beside the source."
    });
    props["action"] = json!({
        "type": "string",
        "enum": ["preview", "repair"],
        "description": "Preview what can be repaired, or write the repaired copy."
    });
    props["workers"] = json!({
        "type": "integer",
        "minimum": 0,
        "description": "Scan workers. Zero follows the resource mode."
    });
    props["block_size"] = json!({
        "type": "integer",
        "minimum": 1,
        "description": "The comparison block size in bytes (minimum 1 byte, smallest positive integer partition size; default 2048 bytes per ECMA-119 / ISO/IEC 9660:2023, ECMA-267 DVD-ROM, and OSTA UDF 2.60; no upper cap)."
    });
    props["min_match_percent"] = json!({
        "type": "integer",
        "minimum": 51,
        "maximum": 100,
        "description": "Minimum strict-majority aligned-block overlap percentage (51-100; smallest integer > 50% strict majority per von Neumann 1956 / Lyons & Vanderkulk 1962 / Boyer & Moore 1991, up to 100% unity per ISO 80000-1) required when no source SHA-256 digest matches."
    });
    props["expected_sha256"] = json!({
        "type": "string",
        "minLength": 64,
        "maxLength": 64,
        "description": "Optional 64-character hexadecimal SHA-256 digest (NIST FIPS 180-4) of the intact single source file."
    });
    props["overwrite"] = json!({
        "type": "boolean",
        "description": "Allow replacing an existing different output, or the source in place."
    });
    props["resource_mode"] = json!({
        "type": "string",
        "enum": ["standard", "performance", "yolo"],
        "description": "The R16 resource mode for scanning the copies."
    });
}

#[inline(never)]
fn properties_studio_compositor(_name: &str, props: &mut Value) {
    props["action"] = json!({"type": "string", "enum": ["status", "render"]});
    props["show"] = json!({"type": ["object", "string"]});
    props["show_file"] = json!({"type": "string", "minLength": 1});
    props["scene"] = json!({"type": "string"});
    props["output"] = json!({"type": "string", "minLength": 1});
    props["sources"] = json!({"type": "object"});
    props["sources_file"] = json!({"type": "string", "minLength": 1});
    for key in [
        "width",
        "height",
        "workers",
        "frames",
        "fps",
        "fps_num",
        "fps_den",
        "bitrate_kbps",
        "max_bitrate_kbps",
        "keyframe_interval",
    ] {
        props[key] = json!({"type": "integer", "minimum": 1, "maximum": u32::MAX});
    }
    props["bit_depth"] = json!({"type": "integer", "enum": [8, 16]});
    props["transparent"] = json!({"type": "boolean"});
    props["cancel_file"] = json!({"type": "string", "minLength": 1});
    props["accelerator"] = json!({"type": "string", "minLength": 1});
    props["layout"] = json!({"type": "string", "enum": ["program", "studio_mode", "multiview"]});
    props["transition"] = json!({"type": "string", "enum": ["cut", "fade", "swipe", "slide", "luma_wipe"]});
    props["transition_to_scene"] = json!({"type": "string"});
    props["transition_progress"] = json!({"type": "number", "minimum": 0.0, "maximum": 1.0});
    props["cfr"] = json!({"type": "boolean"});
    props["frame_durations_ms"] = json!({
        "type": "array",
        "minItems": 1,
        "items": {"type": "integer", "minimum": 1, "maximum": u32::MAX}
    });
    props["codec"] = json!({"type": "string", "enum": ["h264", "h264_intra", "hevc", "hevc_intra"]});
    props["rate_control"] = json!({"type": "string", "enum": ["vbr", "cbr", "cqp", "crf", "lossless"]});
    props["passes"] = json!({"type": "integer", "enum": [1, 2]});
    props["qp"] = json!({"type": "integer", "minimum": 0, "maximum": 51});
    props["crf"] = json!({"type": "integer", "minimum": 0, "maximum": 51});
    props["b_frames"] = json!({"type": "integer", "minimum": 0, "maximum": u8::MAX});
    props["profile"] = json!({"type": "string", "enum": ["baseline", "main", "high", "mezzanine"]});
    props["color_space"] = json!({"type": "string", "enum": ["bt709", "bt601", "bt2020_pq", "bt2020_hlg"]});
    props["full_range"] = json!({"type": "boolean"});
    props["audio_source"] = json!({"type": "string", "minLength": 1});
    props["audio_tracks"] = json!({"type": "array", "items": {"type": "object"}});
    props["audio_bitrate_kbps"] = json!({"type": "integer", "minimum": 1});
    props["audio_resync"] = json!({
        "type": "object",
        "additionalProperties": false,
        "properties": {
            "offset_ms": {"type": "integer"},
            "video_speed_ratio": {"type": "number", "minimum": 0.5, "maximum": 2.0},
            "reference_audio": {"type": "string", "minLength": 1}
        }
    });
}

#[inline(never)]
fn properties_audio_bitcrusher(_name: &str, props: &mut Value) {
    // Binary quantization requires at least 1 bit (2 levels); no artificial upper cap.
    props["bit_depth"] = json!({"type":"number","minimum":1});
    // Decimation holds at least 1 source frame per capture.
    props["rate_divisor"] = json!({"type":"number","minimum":1});
    // 0 disables/defers to rate_divisor; positive values set Hz (below Nyquist for filters).
    for hz in ["downsample_hz", "hp_cutoff_hz", "lp_cutoff_hz"] {
        props[hz] = json!({"type":"number","minimum":0});
    }
    // Normalized unit-interval controls [0, 1].
    for unit in ["mix", "smooth", "scale", "jitter"] {
        props[unit] = json!({"type":"number","minimum":0,"maximum":1});
    }
    // Unbounded finite decibel gain staging.
    for db in ["in_gain_db", "out_gain_db"] {
        props[db] = json!({"type":"number"});
    }
    // Rust u32 capacity for 32-bit unsigned encoder bitrate and bit index parameters.
    props["bitrate_kbps"]["maximum"] = json!(u32::MAX);
    props["bit_copy_source"]["maximum"] = json!(u32::MAX);
    for path in ["source", "output"] {
        props[path]["minLength"] = json!(1);
    }
}

static OPERATION_PROPERTY_PATCHERS: &[(&str, fn(&str, &mut Value))] = &[
    ("subtitle_search", properties_subtitle_search),
    ("audio_bitcrusher", properties_audio_bitcrusher),
    ("teletext_subtitles", properties_teletext_subtitles),
    (
        "live_private_data_redaction",
        properties_live_private_data_redaction,
    ),
    ("library_playlists", properties_library_playlists),
    ("silence_splitting", properties_silence_splitting),
    (
        "generation_loss_detection",
        properties_generation_loss_detection,
    ),
    ("keyframe_restoration", properties_keyframe_restoration),
    ("teleprompter_overlay", properties_teleprompter_overlay),
    ("combing_detection", properties_combing_detection),
    ("save_locations", properties_save_locations),
    ("watch_state", properties_watch_state),
    ("lip_sync_correction", properties_lip_sync_correction),
    (
        "target_quality_encoding",
        properties_target_quality_encoding,
    ),
    ("webp_sequence", properties_webp_sequence),
    ("pcx_sequence", properties_pcx_sequence),
    ("jpeg_sequence", properties_jpeg_sequence),
    ("vhs_restore", properties_vhs_restore),
    ("audio_track_splitter", properties_audio_track_splitter),
    ("audiobook_hub", properties_audio_track_splitter),
    ("beat_analysis", properties_audio_track_splitter),
    ("music_video_rip", properties_audio_track_splitter),
    ("premiere_ingest", properties_audio_track_splitter),
    ("web_page", properties_web_page),
    ("capture_studio_widgets", properties_capture_studio_widgets),
    ("hotkey_macros", properties_hotkey_macros),
    ("video_filters", properties_video_filters),
    ("keyframe_motion", properties_video_filters),
    ("motion_graphics", properties_video_filters),
    ("interchange_atoms", properties_video_filters),
    ("capture_playbooks", properties_capture_playbooks),
    ("timeline_edl", properties_timeline_edl),
    ("nested_sequences", properties_nested_sequences),
    ("qoi_sequence", properties_qoi_sequence),
    ("bmp_sequence", properties_bmp_sequence),
    (
        "jpeg_xl_sequence_export",
        properties_jpeg_xl_sequence_export,
    ),
    ("halftone_print", properties_halftone_print),
    ("privacy_pixelation", properties_privacy_pixelation),
    ("emboss_effect", properties_emboss_effect),
    ("oil_paint_effect", properties_oil_paint_effect),
    ("posterize_effect", properties_posterize_effect),
    ("kaleidoscope", properties_kaleidoscope),
    ("tilt_shift", properties_tilt_shift),
    ("motion_blur", properties_motion_blur),
    ("bloom_effect", properties_bloom_effect),
    ("watercolor_effect", properties_watercolor_effect),
    ("face_recovery", properties_face_recovery),
    ("psd_sequence", properties_psd_sequence),
    ("dds_sequence", properties_dds_sequence),
    ("sgi_rgb_sequence", properties_sgi_rgb_sequence),
    ("proxy_smartrender", properties_proxy_smartrender),
    ("media_organizer", properties_media_organizer),
    ("transport_srt", properties_transport_srt),
    ("codec_widgets", properties_codec_widgets),
    ("live_chapter_markers", properties_live_chapter_markers),
    ("scene_collections", properties_scene_collections),
    (
        "subtitle_image_recognition",
        properties_subtitle_image_recognition,
    ),
    (
        "watch_folder_auto_convert",
        properties_watch_folder_auto_convert,
    ),
    ("midi_control", properties_midi_control),
    ("render_queue", properties_render_queue),
    ("faded_color_restoration", properties_faded_color_restoration),
    ("rolling_shutter", properties_rolling_shutter),
    ("tiff_sequence_export", properties_tiff_sequence_export),
    ("adaptive_stream_export", properties_adaptive_stream_export),
    ("copy_repair", properties_copy_repair),
    ("verified_copy_repair", properties_copy_repair),
    ("studio_compositor", properties_studio_compositor),
];

fn properties(name: &str, props: &mut Value) {
    if let Some(&(_, patch)) = OPERATION_PROPERTY_PATCHERS
        .iter()
        .find(|&&(k, _)| k == name)
    {
        patch(name, props);
    } else {
        sound::properties(name, props);
    }
}

fn direct(name: &str, description: &str, defaults: &str) -> Value {
    let mut entry = crate::bridge::operation_tool(name, description, defaults);
    crate::net::enrich_tool(&mut entry);
    let schema = &mut entry["inputSchema"];
    if name == "faded_color_restoration" {
        schema["required"] = json!(["source"]);
        schema["additionalProperties"] = json!(false);
    }
    if name == "audio_tremolo" {
        schema["required"] = json!(["source", "output"]);
        schema["additionalProperties"] = json!(false);
        let props = &mut schema["properties"];
        for key in ["source", "output"] {
            props[key]["minLength"] = json!(1);
        }
        for key in ["depth", "mix"] {
            props[key] = json!({"type":"number","minimum":0,"maximum":1});
        }
        props["rate_hz"] = json!({"type":"number","exclusiveMinimum":0});
        props["square_smoothing"] = json!({"type":"number","exclusiveMinimum":0,"maximum":0.5,
            "default":0.05,"description":"Duration of each smoothed edge as a fraction of the period"});
        props["bitrate_kbps"]["maximum"] = json!(u32::MAX);
    }
    if matches!(
        name,
        "target_quality_encoding" | "keyframe_restoration" | "bloom_effect"
    ) {
        schema["required"] = json!(["source", "output"]);
        schema["additionalProperties"] = json!(false);
    } else if name == "lip_sync_correction" {
        schema["required"] = json!(["source"]);
    }
    if matches!(name, "generation_loss_detection" | "combing_detection") {
        schema["required"] = json!(["source"]);
        schema["additionalProperties"] = json!(false);
    }
    if name == "silence_splitting" {
        schema["required"] = json!(["source"]);
        schema["additionalProperties"] = json!(false);
    }
    if name == "audio_bitcrusher" {
        schema["required"] = json!(["source"]);
    }
    let props = &mut schema["properties"];
    props.as_object_mut().unwrap().remove("input");
    properties(name, props);
    if name == "subtitle_search" {
        schema["required"] = json!(["source"]);
        schema["additionalProperties"] = json!(false);
    } else if name == "watch_state" {
        schema["required"] = json!(["action"]);
        schema["additionalProperties"] = json!(false);
    } else if name == "motion_graphics" {
        let defs = props["template"]
            .as_object_mut()
            .unwrap()
            .remove("$defs")
            .unwrap();
        props["layers"]["items"]["properties"]["template"]
            .as_object_mut()
            .unwrap()
            .remove("$defs");
        schema["$defs"] = defs;
    }
    picture::schema_constraints(name, schema);
    if name == "render_queue" {
        let mut definitions = json!({});
        let mut choices = Vec::new();
        for &operation in crate::planner::MEDIA_OPERATIONS {
            let mut step = direct(operation, "", "")["inputSchema"].take();
            if let Some(defs) = step.as_object_mut().unwrap().remove("$defs") {
                definitions = defs;
            }
            for key in ["source", "source_path", "output"] {
                step["properties"].as_object_mut().unwrap().remove(key);
            }
            step["properties"]["operation"] = json!({"const":operation});
            step["required"] = json!(["operation"]);
            choices.push(step);
        }
        definitions["media_step"] = json!({"oneOf":choices});
        schema["$defs"] = definitions;
    }
    entry
}

/// The direct and wrapped alternatives are disjoint, including for a
/// path-valued input. Required media paths belong inside a wrapped object.
pub(crate) fn tool(name: &str, description: &str, defaults: &str) -> Value {
    let mut entry = direct(name, description, defaults);
    let schema = &mut entry["inputSchema"];
    let mut plain = json!({"required":schema["required"],"not":{"required":["input"]}});
    let encoded =
        json!({"type":"string","contentMediaType":"application/json","pattern":r"^\s*\{"});
    let wrapped = json!({"required":["input"],"maxProperties":1,
        "properties":{"input":{"anyOf":[schema,encoded]}}});
    schema["properties"]["input"] = if matches!(
        name,
        "audio_track_splitter"
            | "audiobook_hub"
            | "beat_analysis"
            | "music_video_rip"
            | "premiere_ingest"
    ) {
        plain = json!({"properties":{"input":{"type":"string","minLength":1,"not":{"pattern":r"^\s*\{"}}}});
        json!({"type":["string","object"],"minLength":1})
    } else {
        json!({"type":["object","string"]})
    };
    schema["required"] = json!([]);
    schema["oneOf"] = json!([plain, wrapped]);
    entry
}

pub(crate) fn check(name: &str, request: &Value, defaults: bool) -> Result<(), String> {
    let mut entry = direct(name, "", "");
    let schema = &mut entry["inputSchema"];
    if defaults {
        schema["required"] = json!([]);
        if name == "dvd_remote" {
            // Stored selections may be unset. The public jump fields are integers.
            for key in ["title", "chapter", "angle", "audio", "subtitle"] {
                schema["properties"][key]["type"] = json!(["integer", "null"]);
            }
        }
    }
    validate(schema, request, name)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::net::normalize_operation;

    // Exercise the structural contract separately from engine-specific
    // fixtures. Required siblings remain present when just one key changes.
    fn example(schema: &Value, root: &Value) -> Value {
        if let Some(reference) = schema["$ref"].as_str() {
            return example(root.pointer(&reference[1..]).unwrap(), root);
        }
        if let Some(value) = schema.get("const").or_else(|| schema["enum"].get(0)) {
            return value.clone();
        }
        for kind in ["oneOf", "anyOf"] {
            if let Some(first) = schema[kind].get(0) {
                return example(first, root);
            }
        }
        let ty = schema["type"]
            .as_str()
            .or_else(|| schema["type"][0].as_str());
        match ty {
            Some("object") => {
                let mut value = json!({});
                for key in schema["required"].as_array().into_iter().flatten() {
                    let key = key.as_str().unwrap();
                    value[key] = example(&schema["properties"][key], root);
                }
                value
            }
            Some("array") => {
                let len = schema["minItems"].as_u64().unwrap_or(0) as usize;
                Value::Array((0..len).map(|_| example(&schema["items"], root)).collect())
            }
            Some("boolean") => json!(true),
            Some("number")
                if schema["exclusiveMinimum"].is_number()
                    && (schema["exclusiveMaximum"].is_number()
                        || schema["maximum"].is_number()) =>
            {
                let low = schema["exclusiveMinimum"].as_f64().unwrap();
                let high = schema["exclusiveMaximum"]
                    .as_f64()
                    .or_else(|| schema["maximum"].as_f64())
                    .unwrap();
                json!((low + high) / 2.0)
            }
            Some("integer") | Some("number") => schema
                .get("minimum")
                .or_else(|| {
                    schema
                        .get("maximum")
                        .filter(|v| v.as_f64().is_some_and(|n| n < 1.0))
                })
                .cloned()
                .unwrap_or(json!(1)),
            Some("string") => {
                let min = schema["minLength"].as_u64().unwrap_or(0) as usize;
                let max = schema["maxLength"].as_u64().map(|n| n as usize);
                let len = max.map_or(min.max(4), |limit| min.max(4).min(limit));
                if len == 4 {
                    json!("test")
                } else {
                    json!("a".repeat(len))
                }
            }
            Some("null") => Value::Null,
            _ => panic!("Missing example for {schema}"),
        }
    }

    #[test]
    fn every_published_field_round_trips_and_refuses_a_one_key_mutation() {
        for &(name, description, defaults) in crate::settings_registry::OPERATIONS {
            let entry = tool(name, description, defaults);
            let direct = &entry["inputSchema"]["oneOf"][1]["properties"]["input"]["anyOf"][0];
            let base = example(direct, direct);
            for (key, prop) in direct["properties"].as_object().unwrap() {
                let mut request = base.clone();
                let value = example(prop, direct);
                request[key] = value.clone();
                let mut typo = base.clone();
                typo.as_object_mut().unwrap().remove(key);
                let bad = format!("{key}_typo");
                typo[&bad] = value;
                let forms = |fields: &Value| {
                    [
                        fields.clone(),
                        json!({"input":fields}),
                        json!({"input":fields.to_string()}),
                    ]
                };
                for payload in forms(&request) {
                    let normalized = normalize_operation(name, &payload).unwrap();
                    assert_eq!(request, normalized, "{name}.{key}");
                    validate(direct, &normalized, name)
                        .unwrap_or_else(|e| panic!("{name}.{key}: {e}"));
                }
                for payload in forms(&typo) {
                    let normalized = normalize_operation(name, &payload).unwrap();
                    let error = validate(direct, &normalized, name).unwrap_err();
                    assert!(error.contains(&bad), "{name}.{key}: {error}");
                }
            }
        }
    }

    #[test]
    fn tape_aliases_are_published_and_accepted_by_the_engine() {
        let entry = direct("vhs_restore", "", "");
        let schema = &entry["inputSchema"];
        for key in ["field_order", "deinterlace"] {
            for value in schema["properties"][key]["enum"].as_array().unwrap() {
                let request = json!({key:value});
                validate(schema, &request, "vhs_restore").unwrap();
                crate::vhs_restore::validate_defaults(&request).unwrap();
            }
        }
        let normalized = normalize_operation(
            "vhs_restore",
            &json!({"input":{"field_order":" TFF ", "deinterlace":"Weave"}}),
        )
        .unwrap();
        assert_eq!(
            normalized,
            json!({"field_order":"tff", "deinterlace":"weave"})
        );
    }

    #[test]
    fn audio_bitcrusher_bit_depth_is_continuous_with_no_artificial_ceiling() {
        let entry = direct("audio_bitcrusher", "", "");
        let props = &entry["inputSchema"]["properties"];
        let bit_depth = &props["bit_depth"];
        assert_eq!(bit_depth["type"], json!("number"));
        assert_eq!(bit_depth["minimum"], json!(1));
        assert!(
            bit_depth.get("maximum").is_none(),
            "bit_depth must not impose an uncited upper cap: {bit_depth}"
        );
        for depth in [json!(1), json!(1.5), json!(32), json!(64), json!(255), json!(256), json!(2048)] {
            check("audio_bitcrusher", &json!({"source":"a","bit_depth":depth}), false)
                .unwrap_or_else(|e| panic!("bit_depth {depth} rejected: {e}"));
        }
        for depth in [json!(0), json!(0.5), json!(-1)] {
            assert!(
                check("audio_bitcrusher", &json!({"source":"a","bit_depth":depth}), false)
                    .is_err(),
                "bit_depth {depth} must be refused"
            );
        }
        check(
            "audio_bitcrusher",
            &json!({
                "source": "a",
                "bit_depth": 4.5,
                "downsample_hz": 8000,
                "low_bit_mode": "preserve",
                "bit_op": "invert",
                "bit_mask": 128,
                "bit_copy_source": 7,
                "in_gain_db": 6.0,
                "out_gain_db": -3.0,
                "smooth": 0.5,
                "scale": 0.75,
                "jitter": 0.25,
                "hp_cutoff_hz": 120,
                "lp_cutoff_hz": 6500
            }),
            false,
        )
        .unwrap();
    }

    #[test]
    fn splitter_paths_do_not_open_mixed_or_recursive_envelopes() {
        let name = "audio_track_splitter";
        let input = json!({"input":"voice.wav","action":"analyze"});
        for value in [
            input.clone(),
            json!({"input":input}),
            json!({"input":input.to_string()}),
        ] {
            let fields = normalize_operation(name, &value).unwrap();
            assert_eq!(fields, input);
            check(name, &fields, false).unwrap();
        }
        for envelope in [input.clone(), json!(input.to_string())] {
            assert!(
                normalize_operation(name, &json!({"input":envelope,"action":"split"})).is_err()
            );
        }
        assert!(
            normalize_operation("dvd_nav", &json!({"input":r#"{"title":1,"title":2}"#})).is_err()
        );
        let nested =
            normalize_operation("dvd_nav", &json!({"input":{"input":{"title":1}}})).unwrap();
        assert!(check("dvd_nav", &nested, false).is_err());
    }

    #[test]
    fn interchange_atoms_rejects_mixed_nested_and_flat_forms_while_keeping_single_forms() {
        let entry = tool("interchange_atoms", "", "{}");
        let direct_schema = &entry["inputSchema"]["oneOf"][1]["properties"]["input"]["anyOf"][0];
        assert!(entry["inputSchema"]["allOf"].is_array());
        assert_eq!(entry["inputSchema"]["allOf"], direct_schema["allOf"]);

        for (flat_key, flat_value) in [
            ("timecode_rate", json!("29.97")),
            ("timecode_hours", json!(2)),
            ("timecode_minutes", json!(3)),
            ("timecode_seconds", json!(4)),
            ("timecode_frames", json!(5)),
            ("timecode_drop_frame", json!(true)),
            ("rate", json!("29.97")),
            ("drop_frame", json!(true)),
        ] {
            let mixed = json!({
                "source": "clip.mp4",
                "output": "out.mp4",
                "timecode": {"rate": "24", "hours": 1},
                flat_key: flat_value
            });
            for defaults in [false, true] {
                let err = check("interchange_atoms", &mixed, defaults).unwrap_err();
                assert!(
                    err.contains("Use either timecode or flat timecode fields"),
                    "{flat_key} defaults={defaults}: {err}"
                );
            }
            let err = validate(direct_schema, &mixed, "interchange_atoms").unwrap_err();
            assert!(
                err.contains("Use either timecode or flat timecode fields"),
                "direct {flat_key}: {err}"
            );
            let step_err = check(
                "render_queue",
                &json!({"action":"submit","steps":[{"operation":"interchange_atoms","timecode":{"rate":"24"},flat_key:flat_value}]}),
                false,
            )
            .unwrap_err();
            assert!(
                step_err.contains("Use either timecode or flat timecode fields"),
                "render_queue {flat_key}: {step_err}"
            );
        }

        for (flat_key, flat_value) in [("horizontal", json!(4)), ("vertical", json!(3))] {
            let mixed = json!({
                "source": "clip.mp4",
                "output": "out.mp4",
                "pixel_aspect_ratio": {"horizontal": 16, "vertical": 9},
                flat_key: flat_value
            });
            for defaults in [false, true] {
                let err = check("interchange_atoms", &mixed, defaults).unwrap_err();
                assert!(
                    err.contains("Use either pixel_aspect_ratio or flat spacing fields"),
                    "{flat_key} defaults={defaults}: {err}"
                );
            }
        }

        for valid in [
            json!({"timecode": {"rate": "24", "hours": 1, "drop_frame": false}}),
            json!({"timecode_rate": "24", "timecode_hours": 1, "timecode_drop_frame": false}),
            json!({"rate": 29.97, "drop_frame": true}),
            json!({"pixel_aspect_ratio": {"horizontal": 4, "vertical": 3}}),
            json!({"horizontal": 4, "vertical": 3}),
            json!({"pixel_aspect_ratio": {"horizontal": 4, "vertical": 3}, "timecode_rate": "24", "timecode_hours": 1}),
            json!({"horizontal": 4, "vertical": 3, "timecode": {"rate": "24", "hours": 1}}),
        ] {
            for defaults in [false, true] {
                check("interchange_atoms", &valid, defaults)
                    .unwrap_or_else(|e| panic!("valid={valid} defaults={defaults}: {e}"));
            }
        }
    }

    #[test]
    fn halftone_print_contract_has_no_artificial_64_cap_on_workers_or_cell_size() {
        let entry = direct("halftone_print", "", "{}");
        let props = &entry["inputSchema"]["properties"];
        assert!(
            props["workers"].get("maximum").is_none(),
            "halftone_print.workers must not carry an artificial maximum: {}",
            props["workers"]
        );
        assert!(
            props["cell_size"].get("maximum").is_none(),
            "halftone_print.cell_size must not carry an artificial maximum: {}",
            props["cell_size"]
        );
        check(
            "halftone_print",
            &json!({"source": "in.ppm", "output": "out.ppm", "cell_size": 128, "workers": 96}),
            false,
        )
        .expect("contract accepts cell_size > 64 and workers > 64");
        assert!(
            check(
                "halftone_print",
                &json!({"source": "in.ppm", "output": "out.ppm", "cell_size": 0}),
                false,
            )
            .is_err(),
            "contract must still refuse cell_size == 0"
        );
    }

    #[test]
    fn face_recovery_contract_has_no_artificial_caps_and_accepts_inspect_and_regions() {
        let entry = direct("face_recovery", "", "{}");
        let props = &entry["inputSchema"]["properties"];
        for uncapped in [
            "workers",
            "min_face_size",
            "max_faces",
            "analysis_max_dim",
            "blend_feather",
            "proposal_gate_ratio",
            "refine_gate_ratio",
            "max_proposals",
        ] {
            assert!(
                props[uncapped].get("maximum").is_none(),
                "face_recovery.{uncapped} must not carry an artificial maximum: {}",
                props[uncapped]
            );
        }
        // The detection threshold keeps the genuine probability domain and the
        // proposal NMS keeps the genuine overlap domain; neither is narrowed to
        // an interior window any more.
        assert_eq!(props["detection_threshold"]["minimum"], json!(0));
        assert_eq!(props["detection_threshold"]["maximum"], json!(1));
        assert_eq!(props["proposal_nms_iou"]["minimum"], json!(0));
        assert_eq!(props["proposal_nms_iou"]["maximum"], json!(1));
        check(
            "face_recovery",
            &json!({
                "action": "inspect",
                "source": "in.png",
                "min_face_size": 128,
                "max_faces": 100,
                "analysis_max_dim": 4096,
                "workers": 96,
                "selected_regions": [1, 2],
            }),
            false,
        )
        .expect("contract accepts inspect without output, array selected_regions, and workers > 64");
        check(
            "face_recovery",
            &json!({
                "action": "recover",
                "source": "in.png",
                "output": "out.png",
                "selected_regions": "1,box:10,20,64,76",
            }),
            false,
        )
        .expect("contract accepts text selected_regions");
        assert!(
            check(
                "face_recovery",
                &json!({"source": "in.png", "min_face_size": 4}),
                false,
            )
            .is_err(),
            "contract must refuse min_face_size < 8"
        );
    }

    #[test]
    fn face_recovery_contract_accepts_full_range_detector_tuning() {
        // Values the old contract refused: a detection threshold above the old
        // 0.95 ceiling, a feather wider than the old 0.5 ceiling, and the
        // detector stage-gate settings that replaced the fixed clamps.
        check(
            "face_recovery",
            &json!({
                "action": "inspect",
                "source": "in.png",
                "detection_threshold": 0.96,
                "blend_feather": 1.0,
                "proposal_gate_ratio": 2.5,
                "refine_gate_ratio": 0.0,
                "proposal_nms_iou": 0.9,
                "max_proposals": 65536,
            }),
            false,
        )
        .expect("contract accepts the full probability range and uncapped detector tuning");
        check(
            "face_recovery",
            &json!({
                "action": "inspect",
                "source": "in.png",
                "detection_threshold": 0.0,
                "blend_feather": 0.0,
                "proposal_gate_ratio": 0.0,
                "refine_gate_ratio": 0.0,
                "proposal_nms_iou": 0.0,
                "max_proposals": 0,
            }),
            false,
        )
        .expect("contract accepts zeroed detector tuning, where zero removes a ceiling");
        for refused in [
            json!({"source": "in.png", "detection_threshold": 1.5}),
            json!({"source": "in.png", "detection_threshold": -0.01}),
            json!({"source": "in.png", "blend_feather": -0.5}),
            json!({"source": "in.png", "proposal_gate_ratio": -1.0}),
            json!({"source": "in.png", "refine_gate_ratio": -1.0}),
            json!({"source": "in.png", "proposal_nms_iou": 1.5}),
            json!({"source": "in.png", "max_proposals": -1}),
        ] {
            assert!(
                check("face_recovery", &refused, false).is_err(),
                "contract must refuse {refused}"
            );
        }
    }

    #[test]
    fn emboss_effect_contract_has_no_artificial_cap_on_workers_or_bitrate() {
        let entry = direct("emboss_effect", "", "{}");
        let props = &entry["inputSchema"]["properties"];
        assert!(
            props["workers"].get("maximum").is_none(),
            "emboss_effect.workers must not carry an artificial maximum: {}",
            props["workers"]
        );
        check(
            "emboss_effect",
            &json!({"source": "in.ppm", "output": "out.ppm", "workers": 4096, "bitrate_kbps": 250000}),
            false,
        )
        .expect("contract accepts a worker count and a bitrate above any house number");
        check(
            "emboss_effect",
            &json!({"source": "in.ppm", "output": "out.ppm", "angle": 361.0}),
            false,
        )
        .expect("the contract no longer caps the angle at one turn");
    }

    #[test]
    fn emboss_effect_contract_carries_no_ceiling_on_the_relief_controls() {
        let entry = direct("emboss_effect", "", "{}");
        let props = &entry["inputSchema"]["properties"];
        for key in ["angle", "strength", "depth", "contrast", "blend"] {
            assert!(
                props[key].get("maximum").is_none(),
                "emboss_effect.{key} must not carry a ceiling: {}",
                props[key]
            );
            let moment = &props["keyframes"]["items"]["properties"][key];
            assert!(
                moment.get("maximum").is_none(),
                "an emboss_effect keyframe {key} must not carry a ceiling: {moment}"
            );
        }
        check(
            "emboss_effect",
            &json!({
                "source": "in.ppm",
                "output": "out.ppm",
                "angle": 900.0,
                "strength": 250.0,
                "depth": 250.0,
                "contrast": 250.0,
                "blend": 250.0
            }),
            false,
        )
        .expect("the contract accepts relief controls above their old ceilings");
        check(
            "emboss_effect",
            &json!({
                "source": "in.ppm",
                "output": "out.ppm",
                "keyframes": [{"time": 0.0, "angle": 900.0, "strength": 250.0}]
            }),
            false,
        )
        .expect("the contract accepts keyframes above the old ceilings");
        assert!(
            check(
                "emboss_effect",
                &json!({"source": "in.ppm", "output": "out.ppm", "angle": -1.0}),
                false,
            )
            .is_err(),
            "the contract must still refuse an angle below its floor"
        );
    }

    #[test]
    fn oil_paint_effect_contract_has_no_artificial_64_cap_on_workers_or_brush_size() {
        let entry = direct("oil_paint_effect", "", "{}");
        let props = &entry["inputSchema"]["properties"];
        assert!(
            props["workers"].get("maximum").is_none(),
            "oil_paint_effect.workers must not carry an artificial maximum: {}",
            props["workers"]
        );
        assert!(
            props["brush_size"].get("maximum").is_none(),
            "oil_paint_effect.brush_size must not carry an artificial maximum: {}",
            props["brush_size"]
        );
        assert!(
            props["stroke_length"].get("maximum").is_none(),
            "oil_paint_effect.stroke_length must not carry an artificial maximum: {}",
            props["stroke_length"]
        );
        assert!(
            props["accelerator_min_edge"].get("maximum").is_none(),
            "oil_paint_effect.accelerator_min_edge must not carry an artificial maximum: {}",
            props["accelerator_min_edge"]
        );
        assert!(
            props["brush_layers"].get("maximum").is_none(),
            "oil_paint_effect.brush_layers must not carry an artificial maximum: {}",
            props["brush_layers"]
        );
        assert!(
            props["palette_colors"].get("maximum").is_none(),
            "oil_paint_effect.palette_colors must not carry an artificial maximum: {}",
            props["palette_colors"]
        );
        assert!(
            props["spacing"].get("maximum").is_none(),
            "oil_paint_effect.spacing must not carry an artificial maximum: {}",
            props["spacing"]
        );
        assert_eq!(
            props["spacing"]["minimum"], 0.25,
            "oil_paint_effect.spacing must keep the 0.25 floor"
        );
        check(
            "oil_paint_effect",
            &json!({
                "source": "in.tiff",
                "output": "out.webp",
                "brush_size": 96,
                "stroke_length": 128,
                "brush_layers": 8,
                "palette_colors": 256,
                "palette_strength": 0.65,
                "paint_relief": 0.7,
                "light_angle": 135.0,
                "spacing": 8.0,
                "workers": 96,
                "accelerator_min_edge": 256,
            }),
            false,
        )
        .expect(
            "contract accepts brush_size > 64, stroke_length > 64, spacing 8.0 above the \
             former 4.0 ceiling, multi-scale/palette/relief controls, workers > 64 and \
             accelerator_min_edge > 64",
        );
        check(
            "oil_paint_effect",
            &json!({
                "source": "in.ppm",
                "output": "out.ppm",
                "accelerator_min_edge": 0,
            }),
            false,
        )
        .expect("contract accepts accelerator_min_edge == 0 to disable the small-image cutoff");
        assert!(
            check(
                "oil_paint_effect",
                &json!({"source": "in.ppm", "output": "out.ppm", "brush_size": 0}),
                false,
            )
            .is_err(),
            "contract must still refuse brush_size == 0"
        );
        assert!(
            check(
                "oil_paint_effect",
                &json!({"source": "in.ppm", "output": "out.ppm", "detail": 1.5}),
                false,
            )
            .is_err(),
            "contract must still refuse a detail share above one"
        );
        assert!(
            check(
                "oil_paint_effect",
                &json!({"source": "in.ppm", "output": "out.ppm", "spacing": 0.1}),
                false,
            )
            .is_err(),
            "contract must still refuse spacing below the 0.25 floor"
        );
    }


    #[test]
    fn oil_paint_effect_jpeg_output_controls_are_contract_bound() {
        let entry = direct("oil_paint_effect", "", "{}");
        let props = &entry["inputSchema"]["properties"];
        assert_eq!(props["jpeg_quality"]["minimum"], 1);
        assert_eq!(props["jpeg_quality"]["maximum"], 100);
        assert_eq!(props["jpeg_quality"]["default"], 92);
        assert_eq!(props["jpeg_subsampling"]["enum"], json!(["444", "422", "420"]));
        assert_eq!(props["jpeg_subsampling"]["default"], "444");
        check(
            "oil_paint_effect",
            &json!({
                "source": "in.ppm",
                "output": "out.jpg",
                "jpeg_quality": 73,
                "jpeg_subsampling": "422"
            }),
            false,
        )
        .expect("the request contract accepts supported JPEG encoder settings");
        for request in [
            json!({"source":"in.ppm","output":"out.jpg","jpeg_quality":0}),
            json!({"source":"in.ppm","output":"out.jpg","jpeg_quality":101}),
            json!({"source":"in.ppm","output":"out.jpg","jpeg_subsampling":"440"}),
        ] {
            assert!(check("oil_paint_effect", &request, false).is_err());
        }
    }

    #[test]
    fn kaleidoscope_contract_has_no_artificial_caps_and_validates_keyframes() {
        let entry = direct("kaleidoscope", "", "{}");
        let props = &entry["inputSchema"]["properties"];
        assert!(
            props["segments"].get("maximum").is_none(),
            "{}",
            props["segments"]
        );
        assert!(props["zoom"].get("maximum").is_none(), "{}", props["zoom"]);
        assert!(
            props["workers"].get("maximum").is_none(),
            "{}",
            props["workers"]
        );
        check(
            "kaleidoscope",
            &json!({
                "source": "in.mp4",
                "output": "out.mov",
                "segments": 128,
                "zoom": 12.5,
                "workers": 96,
                "keyframes": [
                    {"time_ms": 0, "center_x": 0.25, "center_y": 0.25, "rotation": 0.0, "zoom": 1.0, "easing": "ease_in_out"},
                    {"time_ms": 1000, "center_x": 0.75, "center_y": 0.75, "rotation": 360.0, "zoom": 2.5}
                ]
            }),
            false,
        )
        .expect("contract accepts uncapped segments, zoom, workers and valid keyframes");
        let wide = "340282366920938463463374607431768211457";
        let request = json!({
            "source": "in.ppm", "output": "out.ppm",
            "segments": wide.parse::<serde_json::Number>().unwrap(),
        });
        for args in [
            request.clone(),
            json!({"input": request}),
            json!({"input": request.to_string()}),
        ] {
            let normalized = normalize_operation("kaleidoscope", &args).unwrap();
            assert_eq!(normalized["segments"].to_string(), wide);
            check("kaleidoscope", &normalized, false).unwrap();
        }
        for bad in [json!(0), json!(-1), json!(1.5), json!(wide)] {
            let mut invalid = request.clone();
            invalid["segments"] = bad;
            let error = check("kaleidoscope", &invalid, false).unwrap_err();
            assert!(error.contains("segments"), "{error}");
        }
        assert!(check("kaleidoscope", &json!({"segments": 0}), false).is_err());
        assert!(check("kaleidoscope", &json!({"zoom": 0.0}), false).is_err());
        assert!(check("kaleidoscope", &json!({"blend": 1.5}), false).is_err());
    }

    #[test]
    fn intro_credits_markers_contract_has_no_artificial_256_cap_on_workers() {
        let entry = direct("intro_credits_markers", "", "{}");
        let props = &entry["inputSchema"]["properties"];
        assert!(
            props["workers"].get("maximum").is_none(),
            "intro_credits_markers.workers must not carry an artificial maximum: {}",
            props["workers"]
        );
        check(
            "intro_credits_markers",
            &json!({"action": "analyze", "source": "ep01.mp4", "workers": 512}),
            false,
        )
        .expect("contract accepts workers > 256");
        assert!(
            check(
                "intro_credits_markers",
                &json!({"action": "analyze", "source": "ep01.mp4", "workers": -1}),
                false,
            )
            .is_err(),
            "contract must still refuse negative workers"
        );
    }

    #[test]
    fn tilt_shift_contract_has_no_artificial_caps_and_validates_keyframes() {
        let entry = direct("tilt_shift", "", "{}");
        let props = &entry["inputSchema"]["properties"];
        for key in [
            "workers",
            "max_blur",
            "saturation",
            "contrast",
            "focus_width",
            "transition_width",
        ] {
            assert!(
                props[key].get("maximum").is_none(),
                "tilt_shift.{key} must not carry an artificial maximum: {}",
                props[key]
            );
        }
        check(
            "tilt_shift",
            &json!({
                "source": "in.png",
                "output": "out.png",
                "position": 0.45,
                "angle": -15.0,
                "focus_width": 0.25,
                "transition_width": 0.2,
                "max_blur": 120.0,
                "saturation": 2.5,
                "contrast": 2.0,
                "preview_focus": true,
                "preview_frame": 2,
                "workers": 96,
                "keyframes": [
                    {"time_seconds": 0.0, "position": 0.2, "easing": "linear"},
                    {"time_seconds": 1.5, "position": 0.8, "max_blur": 24.0, "easing": "ease_in_out"}
                ]
            }),
            false,
        )
        .expect("contract accepts full tilt_shift request with keyframes and high values");
        assert!(
            check(
                "tilt_shift",
                &json!({"source": "in.png", "output": "out.png", "max_blur": -1.0}),
                false,
            )
            .is_err(),
            "contract must refuse negative max_blur"
        );
        assert!(
            check(
                "tilt_shift",
                &json!({"source": "in.png", "output": "out.png", "unknown_knob": 1}),
                false,
            )
            .is_err(),
            "contract must refuse unknown fields"
        );
    }

    #[test]
    fn live_redaction_recognition_parameters_have_no_artificial_upper_limits() {
        let name = crate::private_data_redaction::NAME;
        let (_, _, raw_defaults) = crate::settings_registry::OPERATIONS
            .iter()
            .find(|operation| operation.0 == name)
            .unwrap();
        let entry = direct(name, "", raw_defaults);
        let properties = &entry["inputSchema"]["properties"];
        for key in ["tolerance", "contrast"] {
            assert!(
                properties[key].get("maximum").is_none(),
                "{name}.{key} must not carry an artificial maximum: {}",
                properties[key]
            );
        }

        let mut request: Value = serde_json::from_str(raw_defaults).unwrap();
        request["action"] = json!("configure");
        request["tolerance"] = json!(2.0);
        request["contrast"] = json!(512);
        check(name, &request, false)
            .expect("the operation contract accepts recognition settings above the old ceilings");

        request["tolerance"] = json!(-0.1);
        assert!(check(name, &request, false).is_err());
        request["tolerance"] = json!(2.0);
        request["contrast"] = json!(0);
        assert!(check(name, &request, false).is_err());
        request["contrast"] = json!(36);

        // Region time ordering is enforced by the published contract and matches the parser.
        assert_eq!(
            properties["regions"]["items"]["properties"]["end_ms"]["minimum"],
            json!(1)
        );
        for bad_region in [
            json!({"x": 0, "y": 0, "width": 10, "height": 10, "end_ms": 0}),
            json!({"x": 0, "y": 0, "width": 10, "height": 10, "start_ms": 50, "end_ms": 50}),
            json!({"x": 0, "y": 0, "width": 10, "height": 10, "start_ms": 100, "end_ms": 40}),
        ] {
            let mut timed = request.clone();
            timed["regions"] = json!([bad_region]);
            let err = check(name, &timed, false).unwrap_err();
            assert!(err.contains("end_ms"), "{bad_region}: {err}");
            assert!(validate(&entry["inputSchema"], &timed, name).is_err());
        }
        for good_region in [
            json!({"x": 0, "y": 0, "width": 10, "height": 10}),
            json!({"x": 0, "y": 0, "width": 10, "height": 10, "start_ms": 50}),
            json!({"x": 0, "y": 0, "width": 10, "height": 10, "end_ms": 1}),
            json!({"x": 0, "y": 0, "width": 10, "height": 10, "start_ms": 50, "end_ms": 51}),
        ] {
            let mut timed = request.clone();
            timed["regions"] = json!([good_region]);
            check(name, &timed, false).unwrap_or_else(|e| panic!("{good_region}: {e}"));
        }
    }

    #[test]
    fn motion_blur_contract_exposes_all_controls_without_artificial_caps() {
        let entry = direct("motion_blur", "", "{}");
        let props = &entry["inputSchema"]["properties"];
        for key in [
            "workers",
            "max_cached_frames",
            "samples",
            "strength",
            "shutter_angle",
            "temporal_frames",
        ] {
            assert!(
                props[key].get("maximum").is_none(),
                "motion_blur.{key} must not carry an artificial maximum: {}",
                props[key]
            );
        }
        check(
            "motion_blur",
            &json!({
                "source": "in.png",
                "output": "out.png",
                "mode": "zoom",
                "strength": 150.0,
                "angle": 45.0,
                "center_x": 0.25,
                "center_y": 0.75,
                "sample_quality": "custom",
                "samples": 129,
                "shutter_angle": 720.0,
                "blend": 0.85,
                "temporal": true,
                "temporal_frames": 9,
                "temporal_decay": 0.6,
                "keyframes": [
                    {"frame": 0, "strength": 0.0, "angle": 0.0, "center_x": 0.2, "center_y": 0.5},
                    {"frame": 12, "strength": 48.0, "angle": 90.0, "center_x": 0.8, "center_y": 0.5}
                ],
                "workers": 128,
                "max_cached_frames": 256,
                "bitrate_kbps": 12000
            }),
            false,
        )
        .expect("contract accepts high custom values, keyframes, and unclamped workers");
        assert!(
            check(
                "motion_blur",
                &json!({"source": "in.png", "output": "out.png", "blend": 1.5}),
                false,
            )
            .is_err(),
            "contract must refuse blend > 1"
        );
        assert!(
            check(
                "motion_blur",
                &json!({"source": "in.png", "output": "out.png", "temporal_frames": 0}),
                false,
            )
            .is_err(),
            "contract must refuse temporal_frames == 0"
        );
        assert!(
            check(
                "motion_blur",
                &json!({"source": "in.png", "output": "out.png", "max_cached_frames": -1}),
                false,
            )
            .is_err(),
            "contract must refuse negative max_cached_frames"
        );
    }

    #[test]
    fn no_item_declares_the_same_attribute_twice() {
        // A repeated attribute says nothing the first one did not say, and
        // the compiler warns that it will become a hard error.
        let source = include_str!("operation_contract.rs");
        let product = source.split("#[cfg(test)]").next().unwrap();
        let mut block: Vec<&str> = Vec::new();
        for (number, line) in product.lines().enumerate() {
            let line = line.trim();
            if line.starts_with('#') && line.ends_with(']') {
                block.push(line);
                continue;
            }
            if line.is_empty() {
                continue;
            }
            for (index, attribute) in block.iter().enumerate() {
                assert!(
                    !block[index + 1..].contains(attribute),
                    "line {} repeats the attribute {attribute}",
                    number + 1
                );
            }
            block.clear();
        }
    }

    #[test]
    fn privacy_pixelation_contract_exposes_rotation_without_an_artificial_cap() {
        let entry = direct("privacy_pixelation", "", "{}");
        let regions = &entry["inputSchema"]["properties"]["regions"]["items"]["properties"];
        for (label, rotation) in [
            ("region", &regions["rotation"]),
            (
                "keyframe",
                &regions["keyframes"]["items"]["properties"]["rotation"],
            ),
        ] {
            assert!(
                rotation.get("minimum").is_none(),
                "privacy_pixelation.{label} rotation must not carry a lower bound: {rotation}"
            );
            assert!(
                rotation.get("maximum").is_none(),
                "privacy_pixelation.{label} rotation must not carry an upper bound: {rotation}"
            );
        }
        check(
            "privacy_pixelation",
            &json!({
                "source": "in.mp4",
                "output": "out.mp4",
                "regions": [{
                    "shape": "rectangle",
                    "x": 0.5,
                    "y": 0.5,
                    "width": 0.4,
                    "height": 0.4,
                    "rotation": 720.0,
                    "effect": "fill",
                    "keyframes": [
                        {"frame": 0, "rotation": 0.0},
                        {"frame": 10, "rotation": 1080.0}
                    ]
                }]
            }),
            false,
        )
        .expect("contract accepts a region and its keyframes turning more than once round");
    }
}
