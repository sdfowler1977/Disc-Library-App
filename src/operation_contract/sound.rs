use serde_json::{json, Value};

/// Extend the form-derived operation properties with the file-backed sound
/// handler's scalar and structured inputs. Nested records are closed so a
/// misspelled control cannot silently change a different part of a render.
pub(super) fn properties(name: &str, props: &mut Value) {
    if !matches!(
        name,
        "studio_audio_mixer"
            | "mixer_widgets"
            | "audio_restoration"
            | "time_remap"
            | "frame_interpolation"
            | "multicam_sync"
            | "scene_transitions"
    ) {
        return;
    }
    let fields = props
        .as_object_mut()
        .expect("operation properties are an object");
    for (key, schema) in [
        ("source", json!({"type":"string"})),
        ("source_path", json!({"type":"string"})),
        ("output", json!({"type":"string"})),
        ("media", json!({"type":"boolean"})),
        ("format", json!({"type":"string"})),
        ("bitrate_kbps", json!({"type":"integer","minimum":0})),
    ] {
        fields.insert(key.into(), schema);
    }
    match name {
        "studio_audio_mixer" | "mixer_widgets" => {
            for (key, schema) in [
                ("gain_db", json!({"type":"number"})),
                ("pan", json!({"type":"number"})),
                ("balance", json!({"type":"number"})),
                (
                    "pan_law",
                    json!({"type":"string","enum":["balance","constant_power","equal_power_balance"]}),
                ),
                ("mono_downmix", json!({"type":"boolean"})),
                ("sync_offset_ms", json!({"type":"number"})),
                ("smoothing_ms", json!({"type":"number"})),
                ("output_channels", json!({"type":"integer","minimum":1})),
                ("mute", json!({"type":"boolean"})),
                ("solo", json!({"type":"boolean"})),
                ("offset_seconds", json!({"type":"number"})),
                ("minimum_gain_db", json!({"type":"number"})),
                ("maximum_gain_db", json!({"type":"number"})),
                (
                    "eq_bands",
                    json!({"type":"array","items":{
                        "type":"object","properties":{
                            "kind":{"type":"string","enum":["peaking","low_shelf","high_shelf"]},
                            "frequency_hz":{"type":"number"},"gain_db":{"type":"number"},
                            "q":{"type":"number"}
                        },"additionalProperties":false
                    }}),
                ),
                (
                    "tracks",
                    json!({"type":"array","items":{
                        "type":"object","properties":{
                            "source":{"type":"string"},"gain_db":{"type":"number"},
                            "pan":{"type":"number"},"balance":{"type":"number"},
                            "pan_law":{"type":"string","enum":["balance","constant_power","equal_power_balance"]},
                            "mono_downmix":{"type":"boolean"},
                            "sync_offset_ms":{"type":"number"},
                            "smoothing_ms":{"type":"number"},
                            "mute":{"type":"boolean"},
                            "solo":{"type":"boolean"},"offset_seconds":{"type":"number"}
                        },"required":["source"],"additionalProperties":false
                    }}),
                ),
            ] {
                fields.insert(key.into(), schema);
            }
        }
        "audio_restoration" => {
            for key in [
                "de_click", "de_hum", "denoise", "de_esser", "leveler", "downmix",
            ] {
                fields.insert(key.into(), json!({"type":"boolean"}));
            }
            fields.insert("track".into(), json!({"type":"integer","minimum":0}));
            for key in [
                "noise_share",
                "hum_hz",
                "target_level",
                "minimum_gain_db",
                "maximum_gain_db",
            ] {
                fields.insert(key.into(), json!({"type":"number"}));
            }
            fields.insert(
                "noise_leading_samples".into(),
                json!({"type":"integer","minimum":0}),
            );
            for (key, values) in [
                ("noise_learning", json!(["quietest", "leading"])),
                ("denoise_method", json!(["wiener", "spectral_subtraction"])),
                (
                    "impulse_detector",
                    json!(["median", "linear_prediction", "both"]),
                ),
                ("level_measure", json!(["rms", "loudness"])),
            ] {
                fields.insert(key.into(), json!({"type":"string","enum":values}));
            }
        }
        "scene_transitions" => {
            fields.insert("second".into(), json!({"type":"string"}));
            fields.insert("duration_seconds".into(), json!({"type":"number"}));
            fields.insert(
                "style".into(),
                json!({"type":"string","enum":["cut","cross_fade","wipe"]}),
            );
            fields.insert(
                "shape".into(),
                json!({"type":"string","enum":["linear","equal_power","smooth"]}),
            );
        }
        "time_remap" => {
            crate::net::enrich_time_remap_properties(props);
        }
        "frame_interpolation" => {
            for (key, schema) in [
                (
                    "target_fps",
                    json!({"type":["number","string"],"minimum":0}),
                ),
                (
                    "scene_cut_threshold",
                    json!({"type":"number","minimum":0,"maximum":1}),
                ),
                ("refinements", json!({"type":"integer","minimum":0})),
                ("search_radius", json!({"type":"integer","minimum":0})),
                ("window_radius", json!({"type":"integer","minimum":0})),
                ("workers", json!({"type":"integer","minimum":0})),
                (
                    "accelerator",
                    json!({"type":"string","enum":["auto","gpu","npu","cpu"]}),
                ),
                (
                    "container",
                    json!({"type":"string","enum":["auto","mp4","hybrid_mp4","fmp4","mov","mkv","webm","avi","ts","flv"]}),
                ),
                (
                    "video_codec",
                    json!({"type":"string","enum":["auto","h264","h264_intra","hevc_intra","v210","yuv16","rgba16","vp8"]}),
                ),
                (
                    "audio_codec",
                    json!({"type":"string","enum":["auto","aac","pcm","flac","alac","ac3","vorbis"]}),
                ),
                (
                    "rate_control",
                    json!({"type":"string","enum":["vbr_1pass","vbr_2pass","cbr","cqp","crf","lossless"]}),
                ),
                ("bitrate_kbps", json!({"type":"integer","minimum":0})),
                ("max_bitrate_kbps", json!({"type":"integer","minimum":0})),
                ("qp", json!({"type":"integer","minimum":0,"maximum":51})),
                ("crf", json!({"type":"number","minimum":0,"maximum":51})),
                ("passes", json!({"type":"integer","minimum":1,"maximum":2})),
                ("keyframe_interval", json!({"type":"integer","minimum":0})),
                (
                    "bit_depth",
                    json!({"type":["string","integer"],"enum":["auto","8","10","12","16",8,10,12,16]}),
                ),
                (
                    "chroma",
                    json!({"type":"string","enum":["auto","420","422","444"]}),
                ),
                ("preserve_alpha", json!({"type":"boolean"})),
                ("audio_bitrate_kbps", json!({"type":"integer","minimum":0})),
                (
                    "audio_bit_depth",
                    json!({"type":["string","integer"],"enum":["auto","0","16","24",0,16,24]}),
                ),
            ] {
                fields.insert(key.into(), schema);
            }
        }
        "multicam_sync" => {
            fields.insert("second".into(), json!({"type":"string"}));
            for key in ["timecode_seconds", "offset_seconds"] {
                fields.insert(key.into(), json!({"type":"number"}));
            }
            for key in ["window", "max_lag", "min_overlap"] {
                fields.insert(key.into(), json!({"type":"integer","minimum":0}));
            }
            fields.insert(
                "sync_method".into(),
                json!({"type":"string","enum":["timecode","audio"]}),
            );
            fields.insert(
                "audio_mode".into(),
                json!({"type":"string","enum":["master","follow"]}),
            );
            fields.insert(
                "angles".into(),
                json!({"type":"array","items":{
                    "type":"object","properties":{
                        "source":{"type":"string"},"timecode_seconds":{"type":"number"},
                        "offset_seconds":{"type":"number"}
                    },"required":["source"],"additionalProperties":false
                }}),
            );
            fields.insert(
                "cuts".into(),
                json!({"type":"array","items":{
                    "type":"object","properties":{
                        "at_seconds":{"type":"number"},"angle":{"type":"integer","minimum":0}
                    },"required":["angle"],"additionalProperties":false
                }}),
            );
        }
        _ => unreachable!(),
    }
}
