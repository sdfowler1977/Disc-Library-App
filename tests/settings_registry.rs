//! The mode-aware settings registry: the layers, the bounds, the proposals,
//! the audit and the saved document.

pub use disc_library::actor_director_search_core;
pub use disc_library::subtitle_search;
pub use disc_library::audials_autotag;
pub use disc_library::audio_ducking;
pub use disc_library::audio_track_splitter;
pub use disc_library::cd_rip;
pub use disc_library::frame_interpolation;
pub use disc_library::intro_credits_markers;
pub use disc_library::media_hub;
pub use disc_library::memory_budget;
pub use disc_library::music_video_rip;
pub use disc_library::premiere_ingest;
pub use disc_library::radiance_hdr;
pub use disc_library::radio_podcast;
pub use disc_library::render_delay_filter;
pub use disc_library::source_scroll_filter;
pub use disc_library::spectral_editor_defaults;
pub use disc_library::spoken_language;
pub use disc_library::watch_state;

#[path = "../src/settings_registry.rs"]
mod settings_registry;

#[path = "../src/disc_filesystem.rs"]
mod disc_filesystem;
#[path = "../src/projector_limits.rs"]
mod projector_limits;

use serde_json::{json, Value};
use settings_registry::{
    built_in_descriptors, cli_dispatch, discover_compute_devices, is_valid_compute_device_id,
    rpc_dispatch, validate_compute_device, AuditFinding, CliOutcome, ComputeDevice, Mode, Origin,
    Rule, SettingDescriptor, SettingValue, SettingsRegistry, Unit, UpperBound, ValueType,
    ASSISTANT_KEY, MODE_KEY,
};

/// A key that only the basic mode shows and that no preset holds, so every
/// layer of it can be walked one after another.
const LAYER_KEY: &str = "cap.basic.motion_threshold";

#[test]
fn subtitle_search_settings_are_typed_and_offline_by_default() {
    let mut registry = SettingsRegistry::new();
    assert_eq!(registry.get_bool("subtitle_search.online"), Ok(false));
    assert_eq!(registry.get_int("subtitle_search.workers"), Ok(0));
    for (key, value) in [
        ("subtitle_search.service", SettingValue::Text("subtitles.json".into())),
        ("subtitle_search.language", SettingValue::Text("pt-BR".into())),
        ("subtitle_search.workers", SettingValue::Int(513)),
        ("subtitle_search.identity", SettingValue::Text("require".into())),
        ("subtitle_search.delivery", SettingValue::Text("embed".into())),
        ("subtitle_search.resource_mode", SettingValue::Text("yolo".into())),
        ("subtitle_search.timeout_ms", SettingValue::Int(9000)),
        ("subtitle_search.max_bytes", SettingValue::Int(1000000)),
        ("subtitle_search.online", SettingValue::Bool(true)),
    ] {
        registry.set_user(key, value.clone()).unwrap();
        assert_eq!(registry.get_with_origin(key).unwrap().0, value);
    }
    assert!(registry.set_user("subtitle_search.timeout_ms", SettingValue::Int(0)).is_err());
    assert!(registry.set_user("subtitle_search.delivery", SettingValue::Text("erase".into())).is_err());
}

#[test]
fn b_frame_setting_matches_the_encoder_field_range() {
    let mut registry = SettingsRegistry::new();
    registry
        .set_user("output.bframes", SettingValue::Int(i128::from(u8::MAX)))
        .expect("the encoder's maximum b-frame count is accepted");
    assert_eq!(registry.get_int("output.bframes").unwrap(), i64::from(u8::MAX));
    assert!(registry
        .set_user("output.bframes", SettingValue::Int(i128::from(u8::MAX) + 1))
        .is_err());
}

#[test]
fn audio_bitcrusher_preferences_round_trip_without_destinations_or_overwrite() {
    let mut registry = SettingsRegistry::new();
    let key = "audio_bitcrusher";
    let good = r#"{"bit_depth":4.5,"rate_divisor":2.75,"downsample_hz":8000,"mix":0.45,"dither":"highpass","low_bit_mode":"preserve","bit_op":"invert","bit_mask":128,"bit_copy_source":7,"in_gain_db":3.5,"out_gain_db":-1.5,"smooth":0.6,"scale":0.75,"jitter":0.25,"hp_cutoff_hz":120,"lp_cutoff_hz":6000,"seed":7,"hardware":false,"buffer_frames":2048,"workers":129,"resource_mode":"yolo","bitrate_kbps":160}"#;
    registry.set_user(key, SettingValue::Text(good.into())).unwrap();
    for bad in [
        r#"{"output":"mix.wav"}"#, r#"{"track":1}"#, r#"{"overwrite":true}"#,
        r#"{"dither":"wrong"}"#, r#"{"low_bit_mode":"wrong"}"#, r#"{"bit_op":"wrong"}"#,
        r#"{"bit_depth":0}"#, r#"{"bit_depth":0.5}"#, r#"{"bit_depth":-1}"#,
        r#"{"rate_divisor":0.5}"#, r#"{"downsample_hz":-10}"#,
        r#"{"mix":1.01}"#, r#"{"smooth":-0.1}"#, r#"{"scale":1.5}"#, r#"{"jitter":2}"#,
        r#"{"hp_cutoff_hz":-1}"#, r#"{"lp_cutoff_hz":-1}"#,
        r#"{"workers":-1}"#, r#"{"seed":1.5}"#,
    ] {
        assert!(registry.set_user(key, SettingValue::Text(bad.into())).is_err(), "{bad}");
    }
    for deep in [
        r#"{"bit_depth":1.5}"#,
        r#"{"bit_depth":33}"#,
        r#"{"bit_depth":64}"#,
        r#"{"bit_depth":256}"#,
        r#"{"bit_depth":2048}"#,
    ] {
        registry.set_user(key, SettingValue::Text(deep.into())).unwrap();
        assert_eq!(registry.get_text(key).unwrap(), deep);
    }
    registry.set_user(key, SettingValue::Text(good.into())).unwrap();
    let restored = SettingsRegistry::from_json(&registry.to_json_string()).unwrap();
    assert_eq!(restored.get_text(key).unwrap(), good);
}

#[test]
fn audio_dereverberation_preserves_other_filters_and_rejects_bad_source_controls() {
    let mut registry = SettingsRegistry::new();
    let document = r#"{"mic":{"gain_db":2,"dereverberation":{"strength":0.7,"decay_mode":"manual","decay_s":0.45,"mix":0.9,"workers":97,"resource_mode":"yolo"}}}"#;
    let key = "audio.source_filters_json";
    registry.set_user(key, SettingValue::Text(document.into())).unwrap();
    for invalid in [
        json!({"decay_s":0}), json!({"decay_mode":"oops"}), json!({"mix":1.1}),
        json!({"strength":-0.1}), json!({"workers":-1}), json!({"unknown":1}),
        json!({"bands":0}), json!({"analysis_ms":0}), json!({"early_ms":0}),
        json!({"smoothing_ms":-1}), json!({"resource_mode":"other"}),
    ] {
        let raw = json!({"mic":{"dereverberation":invalid}}).to_string();
        assert!(registry.set_user(key,SettingValue::Text(raw)).is_err());
        assert_eq!(registry.get_text(key).unwrap(),document);
    }
    let defaults: Value = serde_json::from_str(&registry.get_text("audio_dereverberation").unwrap()).unwrap();
    assert_eq!(defaults["decay_mode"], "auto");
    assert_eq!(defaults["early_ms"], 50);
    assert_eq!(defaults["workers"], 0);
}

#[test]
fn capture_performance_settings_preserve_runtime_periods_and_summary_consent() {
    let mut settings = SettingsRegistry::new();
    assert!(settings.get_bool("capture_performance.enabled").unwrap());
    assert!(!settings
        .get_bool("capture_performance.record_summary")
        .unwrap());
    for name in [
        "sample_every_frames",
        "persist_every_frames",
        "window_frames",
    ] {
        let key = format!("capture_performance.{name}");
        assert!(settings.set_user(&key, SettingValue::Int(0)).is_err());
        settings.set_user(&key, SettingValue::Int(7777)).unwrap();
    }
    settings
        .set_user(
            "capture_performance.record_summary",
            SettingValue::Bool(true),
        )
        .unwrap();
    settings
        .set_user("capture_performance.ring_capacity", SettingValue::Int(0))
        .unwrap();
    let saved = SettingsRegistry::from_json_value(&settings.to_json()).unwrap();
    assert!(saved
        .get_bool("capture_performance.record_summary")
        .unwrap());
    assert_eq!(
        saved.get_u64("capture_performance.ring_capacity").unwrap(),
        0
    );
    for name in [
        "sample_every_frames",
        "persist_every_frames",
        "window_frames",
    ] {
        assert_eq!(
            saved
                .get_u64(&format!("capture_performance.{name}"))
                .unwrap(),
            7777
        );
    }
}

#[test]
fn the_render_delay_settings_are_read_back() {
    let mut registry = SettingsRegistry::new();

    // The built-in default holds nothing back.
    let spec = settings_registry::render_delay_spec(&registry).expect("the delay reads");
    assert!(!spec.enabled);
    assert_eq!(spec.effective_delay_ms(), 0);

    // The saved values are read back as the delay they name.
    registry
        .set_user("render_delay.enabled", SettingValue::Bool(true))
        .unwrap();
    registry
        .set_user("render_delay.delay_ms", SettingValue::Int(120))
        .unwrap();
    registry
        .set_user(
            "render_delay.unit",
            SettingValue::Text("milliseconds".into()),
        )
        .unwrap();
    let spec = settings_registry::render_delay_spec(&registry).expect("the delay reads");
    assert!(spec.enabled);
    assert_eq!(spec.effective_delay_ms(), 120);

    // A source may carry a delay of its own.
    registry
        .set_user(
            "render_delay.sources",
            SettingValue::Text(r#"{"camera:0":{"delay_ms":60}}"#.into()),
        )
        .unwrap();
    let sources = settings_registry::render_delay_sources(&registry).expect("the sources read");
    assert_eq!(sources.len(), 1);
    assert_eq!(
        sources
            .get("camera:0")
            .map(|spec| spec.effective_delay_ms()),
        Some(60)
    );

    // A saved document the filter cannot read is refused.
    assert!(registry
        .set_user(
            "render_delay.sources",
            SettingValue::Text(r#"{"camera:0":{"nonsense":1}}"#.into()),
        )
        .is_err());
}

#[test]
fn render_delay_settings_respect_standard_budget_and_yolo_uncapped() {
    let mut registry = SettingsRegistry::new();
    // 16 MiB Standard ceiling: fits ~1 frame at 1920x1080 BGRA (~8.3 MiB),
    // not 30 frames (1000 ms at 30 fps ~= 249 MiB).
    registry
        .set_user(
            "memory_budget.ceiling_bytes",
            SettingValue::Int(16 * 1024 * 1024),
        )
        .unwrap();
    let refused = registry
        .set_user("render_delay.delay_ms", SettingValue::Int(1_000))
        .expect_err("over-budget delay must be refused in Standard mode");
    assert!(
        refused.to_string().contains("Standard"),
        "error should name active Standard budget: {refused}"
    );
    // A 1-frame delay fits inside the 16 MiB ceiling.
    registry
        .set_user("render_delay.delay_ms", SettingValue::Int(30))
        .expect("in-budget delay is accepted");
    // Per-source overrides that exceed the ceiling are refused too.
    assert!(registry
        .set_user(
            "render_delay.sources",
            SettingValue::Text(r#"{"cam:0":{"delay_ms":1000}}"#.into()),
        )
        .is_err());

    // Switching to YOLO lifts software memory budget caps.
    registry
        .set_user("memory_budget.mode", SettingValue::Text("yolo".into()))
        .unwrap();
    registry
        .set_user("render_delay.delay_ms", SettingValue::Int(1_000))
        .expect("YOLO mode lifts software render delay ceiling");
    registry
        .set_user(
            "render_delay.sources",
            SettingValue::Text(r#"{"cam:0":{"delay_ms":1000}}"#.into()),
        )
        .expect("YOLO mode accepts per-source delays without artificial ceiling");
}

#[test]
fn the_layers_are_walked_from_the_highest_to_the_lowest() {
    let mut registry = SettingsRegistry::new();

    // The built-in default is where the setting starts.
    assert_eq!(registry.get_int(LAYER_KEY).unwrap(), 12);
    assert_eq!(
        registry.get_with_origin(LAYER_KEY).unwrap().1,
        Origin::BuiltInDefault
    );

    // A saved profile sits above the built-in default.
    registry
        .set_profile(LAYER_KEY, SettingValue::Int(20))
        .unwrap();
    assert_eq!(registry.get_int(LAYER_KEY).unwrap(), 20);
    assert_eq!(
        registry.get_with_origin(LAYER_KEY).unwrap().1,
        Origin::Profile
    );

    // The preset of the running mode sits above the profile.
    registry
        .set(LAYER_KEY, SettingValue::Int(30), Origin::ModePreset)
        .unwrap();
    assert_eq!(registry.get_int(LAYER_KEY).unwrap(), 30);
    assert_eq!(
        registry.get_with_origin(LAYER_KEY).unwrap().1,
        Origin::ModePreset
    );

    // A recommendation the program worked out sits above the preset.
    registry
        .set_recommendation(LAYER_KEY, SettingValue::Int(40))
        .unwrap();
    assert_eq!(registry.get_int(LAYER_KEY).unwrap(), 40);
    assert_eq!(
        registry.get_with_origin(LAYER_KEY).unwrap().1,
        Origin::DeterministicRecommendation
    );

    // A user override sits above the recommendation.
    registry.set_user(LAYER_KEY, SettingValue::Int(50)).unwrap();
    assert_eq!(registry.get_int(LAYER_KEY).unwrap(), 50);
    assert_eq!(
        registry.get_with_origin(LAYER_KEY).unwrap().1,
        Origin::UserOverride
    );

    // A value from the command line or a served session sits above all of
    // them.
    registry
        .set_session(LAYER_KEY, SettingValue::Int(60))
        .unwrap();
    assert_eq!(registry.get_int(LAYER_KEY).unwrap(), 60);
    assert_eq!(
        registry.get_with_origin(LAYER_KEY).unwrap().1,
        Origin::CliOrServeSession
    );

    // Each layer holds its own value and reads on its own: the built-in
    // default reads through the descriptor, and a layer that holds nothing
    // reads as None.
    assert_eq!(
        registry.layer_value(Origin::BuiltInDefault, LAYER_KEY),
        Some(SettingValue::Int(12))
    );
    assert_eq!(
        registry.layer_value(Origin::Profile, LAYER_KEY),
        Some(SettingValue::Int(20))
    );
    assert_eq!(
        registry.layer_value(Origin::ModePreset, LAYER_KEY),
        Some(SettingValue::Int(30))
    );
    assert_eq!(
        registry.layer_value(Origin::DeterministicRecommendation, LAYER_KEY),
        Some(SettingValue::Int(40))
    );
    assert_eq!(registry.layer_value(Origin::AiProposal, LAYER_KEY), None);
    assert_eq!(
        registry.layer_value(Origin::UserOverride, LAYER_KEY),
        Some(SettingValue::Int(50))
    );
    assert_eq!(
        registry.layer_value(Origin::CliOrServeSession, LAYER_KEY),
        Some(SettingValue::Int(60))
    );

    // A key that no layer holds reads as None at every layer.
    assert_eq!(
        registry.layer_value(Origin::BuiltInDefault, "cap.no.such.key"),
        None
    );
    assert_eq!(
        registry.layer_value(Origin::CliOrServeSession, "cap.no.such.key"),
        None
    );

    // The order of the origins is the order of the layers.
    assert!(Origin::BuiltInDefault < Origin::Profile);
    assert!(Origin::Profile < Origin::ModePreset);
    assert!(Origin::ModePreset < Origin::DeterministicRecommendation);
    assert!(Origin::DeterministicRecommendation < Origin::AiProposal);
    assert!(Origin::AiProposal < Origin::UserOverride);
    assert!(Origin::UserOverride < Origin::CliOrServeSession);
}

#[test]
fn a_saved_professional_mode_is_read_as_the_professional_mode() {
    // The earlier builds saved the professional mode under another name.
    // Legacy "basic" also migrates cleanly to Standard Mode and writes "standard".
    let legacy_basic = r#"{"capture_mode": "basic"}"#;
    let reg_basic = SettingsRegistry::from_json(legacy_basic).unwrap();
    assert_eq!(reg_basic.mode(), Mode::Standard);
    assert_eq!(reg_basic.get_text(MODE_KEY).unwrap(), "standard");
    assert!(!reg_basic.to_json_string().contains("\"basic\""));

    let legacy = r#"{"capture_mode": "advanced"}"#;
    let registry = SettingsRegistry::from_json(legacy).unwrap();
    assert_eq!(registry.mode(), Mode::Professional);
    assert_eq!(registry.get_text(MODE_KEY).unwrap(), "professional");

    // The name the earlier builds saved for the setting itself is read as
    // the name the registry uses now.
    let legacy = r#"{"capture_mode": "advanced", "overrides": {"cap.adv.video_kbps": 24000}}"#;
    let registry = SettingsRegistry::from_json(legacy).unwrap();
    assert_eq!(registry.mode(), Mode::Professional);
    assert_eq!(registry.get_int("cap.pro.video_kbps").unwrap(), 24000);
    assert_eq!(
        registry.get_with_origin("cap.pro.video_kbps").unwrap().1,
        Origin::UserOverride
    );

    // The name the earlier builds saved for the setting itself is read as
    // the name the registry uses now.
    let legacy = r#"{"adv.capture_mode": "advanced"}"#;
    let registry = SettingsRegistry::from_json(legacy).unwrap();
    assert_eq!(registry.mode(), Mode::Professional);
}

#[test]
fn the_mode_is_stored_in_the_name_the_registry_uses_now() {
    let mut registry = SettingsRegistry::new();

    // The name the earlier builds saved is read as the professional mode and
    // is kept in the name the registry uses now.
    registry
        .set_user(MODE_KEY, SettingValue::Text("advanced".to_owned()))
        .unwrap();
    assert_eq!(registry.mode(), Mode::Professional);
    assert_eq!(registry.get_text(MODE_KEY).unwrap(), "professional");
    assert!(!registry.to_json_string().contains("advanced"));

    // A mode the program does not know is refused.
    let refused = registry.set_user(MODE_KEY, SettingValue::Text("cinema".to_owned()));
    assert!(refused.is_err());
    assert_eq!(registry.mode(), Mode::Professional);

    // The running mode cannot be set by a mode preset.
    let refused = registry.set(
        MODE_KEY,
        SettingValue::Text("standard".to_owned()),
        Origin::ModePreset,
    );
    assert!(refused.is_err());
    assert_eq!(registry.mode(), Mode::Professional);
}

#[test]
fn the_legacy_document_survives_a_round_trip() {
    // Legacy "basic" also migrates cleanly to Standard Mode and writes "standard".
    let legacy_basic = r#"{"capture_mode": "basic"}"#;
    let reg_basic = SettingsRegistry::from_json(legacy_basic).unwrap();
    assert_eq!(reg_basic.mode(), Mode::Standard);
    assert_eq!(reg_basic.get_text(MODE_KEY).unwrap(), "standard");
    assert!(!reg_basic.to_json_string().contains("\"basic\""));

    let legacy = r#"{"capture_mode": "advanced"}"#;
    let registry = SettingsRegistry::from_json(legacy).unwrap();
    assert_eq!(registry.mode(), Mode::Professional);

    let saved = registry.to_json_string();
    assert!(
        saved.contains("professional"),
        "the saved document must carry the mode it read: {saved}"
    );
    assert!(
        !saved.contains("advanced"),
        "the saved document must carry the name the registry uses now: {saved}"
    );

    let again = SettingsRegistry::from_json(&saved).unwrap();
    assert_eq!(again.mode(), Mode::Professional);
    assert_eq!(again.to_json_string(), saved);
}

#[test]
fn the_built_in_defaults_are_the_starting_values() {
    let registry = SettingsRegistry::new();

    // The values the product shipped with are the values a setting starts
    // from. They are not locked: a layer above them moves them.
    assert_eq!(registry.get_int("cap.basic.fps").unwrap(), 30);
    assert_eq!(registry.get_bool("cap.basic.auto_start").unwrap(), true);
    assert_eq!(
        registry.get_bool("hotkeys.suppress_from_source").unwrap(),
        true
    );
    assert_eq!(registry.get_int("cap.pro.video_kbps").unwrap(), 8000);
    assert_eq!(registry.get_int("cap.pro.audio_kbps").unwrap(), 192);
    assert_eq!(registry.get_int("cap.pro.output_height").unwrap(), 1080);
    assert_eq!(registry.get_int("enc.target_height").unwrap(), 1080);
    assert_eq!(registry.get_bool("enc.hardware").unwrap(), true);
    assert_eq!(registry.get_text("enc.device").unwrap(), "cpu");
    assert_eq!(registry.get_bool("enc.force_software").unwrap(), false);
    assert_eq!(registry.get_bool("enc.auto_start").unwrap(), false);
    assert_eq!(registry.get_bool("enc.sequential").unwrap(), false);
    assert_eq!(registry.get_bool("disc.eject_after").unwrap(), false);
    assert_eq!(registry.get_bool("upscale.denoise").unwrap(), false);
    assert_eq!(registry.get_bool("upscale.sharpen").unwrap(), true);
    assert_eq!(
        registry.get_text("upscale.interpolation").unwrap(),
        "lanczos"
    );
    assert_eq!(registry.get_text("restore.rate").unwrap(), "normal");
    assert_eq!(registry.get_text("restore.texture").unwrap(), "off");
    assert_eq!(registry.get_int("replay.retention_ms").unwrap(), 30000);
    assert_eq!(registry.get_int("replay.budget_bytes").unwrap(), 268435456);
    assert_eq!(registry.get_int("daemon.serve_port").unwrap(), 18767);
    assert_eq!(registry.get_float("audio.target_lufs").unwrap(), -23.0);
    assert_eq!(registry.get_float("audio.ceiling_db").unwrap(), -1.0);

    // The assistant is switched off, so it proposes nothing.
    assert_eq!(registry.get_bool(ASSISTANT_KEY).unwrap(), false);
    assert!(!registry.assistant_enabled());

    // A document that says nothing else leaves every setting at its
    // built-in default.
    let registry = SettingsRegistry::from_json(r#"{"capture_mode": "advanced"}"#).unwrap();
    assert_eq!(registry.get_int("cap.pro.video_kbps").unwrap(), 8000);
    assert_eq!(
        registry.get_with_origin("cap.pro.video_kbps").unwrap().1,
        Origin::BuiltInDefault
    );
}

#[test]
fn a_large_picture_a_high_rate_and_a_wide_rate_are_accepted() {
    let mut registry = SettingsRegistry::new();
    registry.set_mode(Mode::Professional);

    // A picture eight times as wide as the delivered one, a rate of two
    // hundred and forty frames a second and a rate of five hundred megabits
    // a second are all values the hardware can carry.
    registry
        .set_user("cap.pro.output_height", SettingValue::Int(4320))
        .unwrap();
    registry
        .set_user("cap.pro.upscale_height", SettingValue::Int(4320))
        .unwrap();
    registry
        .set_user("cap.pro.fps", SettingValue::Int(240))
        .unwrap();
    registry
        .set_user("cap.pro.video_kbps", SettingValue::Int(500000))
        .unwrap();

    assert_eq!(registry.get_int("cap.pro.output_height").unwrap(), 4320);
    assert_eq!(registry.get_int("cap.pro.upscale_height").unwrap(), 4320);
    assert_eq!(registry.get_int("cap.pro.fps").unwrap(), 240);
    assert_eq!(registry.get_int("cap.pro.video_kbps").unwrap(), 500000);

    // Nothing in the inventory holds a ceiling that would have refused them.
    for descriptor in registry.descriptors() {
        match &descriptor.upper_bound {
            UpperBound::Unbounded => {}
            UpperBound::ProtocolMaximum { value, protocol } => {
                assert!(
                    descriptor.rule == Rule::Port,
                    "{}: a protocol bound belongs to a port: {protocol}",
                    descriptor.key
                );
                assert_eq!(value.as_int(), Some(65535));
            }
            UpperBound::PhysicalMaximum { .. } => {}
            UpperBound::Artificial { .. } => panic!(
                "{}: the setting carries a ceiling the program invented",
                descriptor.key
            ),
        }
    }
}

#[test]
fn a_zero_or_an_odd_picture_size_is_refused_and_the_value_is_untouched() {
    let mut registry = SettingsRegistry::new();
    registry.set_mode(Mode::Professional);
    registry
        .set_user("cap.pro.output_height", SettingValue::Int(2160))
        .unwrap();

    // A picture size of zero is refused, and the reason says why.
    let refused = registry.set_user("cap.pro.output_height", SettingValue::Int(0));
    let reason = refused.unwrap_err().to_string();
    assert!(
        reason.contains("larger than zero"),
        "the refusal must say what is wrong: {reason}"
    );
    assert_eq!(registry.get_int("cap.pro.output_height").unwrap(), 2160);

    // A picture size that is not even is refused, because the frame is
    // carried on a 4:2:0 grid.
    let refused = registry.set_user("cap.pro.output_height", SettingValue::Int(2161));
    let reason = refused.unwrap_err().to_string();
    assert!(
        reason.contains("even"),
        "the refusal must say what is wrong: {reason}"
    );
    assert_eq!(registry.get_int("cap.pro.output_height").unwrap(), 2160);

    // The value is never quietly replaced by a smaller one.
    assert_eq!(registry.get_int("cap.pro.output_height").unwrap(), 2160);
    assert_eq!(
        registry.get_with_origin("cap.pro.output_height").unwrap().1,
        Origin::UserOverride
    );
}

#[test]
fn a_port_outside_the_transport_range_is_refused() {
    let mut registry = SettingsRegistry::new();

    assert!(registry
        .set_user("daemon.serve_port", SettingValue::Int(0))
        .is_err());
    assert!(registry
        .set_user("daemon.serve_port", SettingValue::Int(65536))
        .is_err());
    assert_eq!(registry.get_int("daemon.serve_port").unwrap(), 18767);

    // The ends of the range the transport allows are taken.
    registry
        .set_user("daemon.serve_port", SettingValue::Int(1))
        .unwrap();
    assert_eq!(registry.get_int("daemon.serve_port").unwrap(), 1);
    registry
        .set_user("daemon.serve_port", SettingValue::Int(65535))
        .unwrap();
    assert_eq!(registry.get_int("daemon.serve_port").unwrap(), 65535);
}

#[test]
fn no_setting_carries_an_invented_ceiling_and_no_key_is_dead() {
    let registry = SettingsRegistry::new();
    let findings = registry.audit();
    assert!(
        findings.is_empty(),
        "the shipped inventory must be clean: {findings:?}"
    );

    // Every setting is read by at least one reader.
    for descriptor in registry.descriptors() {
        assert!(
            descriptor.reader_count > 0,
            "{}: the setting is read by nobody",
            descriptor.key
        );
    }

    // Every setting carries a descriptor with the pieces the audit reads.
    for descriptor in registry.descriptors() {
        assert!(!descriptor.key.is_empty());
        assert!(!descriptor.label.is_empty());
        assert!(!descriptor.visible_modes.is_empty());
    }
}

#[test]
fn the_audit_reports_a_dead_key_and_an_invented_ceiling() {
    let mut descriptors = built_in_descriptors();
    descriptors.push(SettingDescriptor {
        key: "test.dead_key",
        label: "A setting nobody reads",
        kind: ValueType::Bool,
        unit: Unit::None,
        default: SettingValue::Bool(false),
        rule: Rule::Boolean,
        visible_modes: &[Mode::Standard, Mode::Professional],
        reader_count: 0,
        upper_bound: UpperBound::Unbounded,
    });
    descriptors.push(SettingDescriptor {
        key: "test.invented_ceiling",
        label: "A setting with a ceiling the program invented",
        kind: ValueType::Int,
        unit: Unit::Level,
        default: SettingValue::Int(10),
        rule: Rule::Positive,
        visible_modes: &[Mode::Standard, Mode::Professional],
        reader_count: 1,
        upper_bound: UpperBound::Artificial {
            value: SettingValue::Int(100),
        },
    });
    let registry = SettingsRegistry::with_descriptors(descriptors);

    let findings = registry.audit();
    let dead: Vec<&AuditFinding> = findings
        .iter()
        .filter(|f| f.key == "test.dead_key")
        .collect();
    assert_eq!(dead.len(), 1, "the dead key must be reported: {findings:?}");
    assert!(dead[0].reason.contains("no reader"));

    let ceiling: Vec<&AuditFinding> = findings
        .iter()
        .filter(|f| f.key == "test.invented_ceiling")
        .collect();
    assert_eq!(
        ceiling.len(),
        1,
        "the ceiling must be reported: {findings:?}"
    );
    assert!(ceiling[0].reason.contains("invented"));
}

#[test]
fn a_proposal_is_never_the_value_the_program_runs_with() {
    let mut registry = SettingsRegistry::new();
    registry
        .set_user(ASSISTANT_KEY, SettingValue::Bool(true))
        .unwrap();
    registry.set_user(LAYER_KEY, SettingValue::Int(40)).unwrap();

    // A proposal is staged, and the value the program runs with does not
    // move.
    registry
        .stage_ai_proposal(LAYER_KEY, SettingValue::Int(99))
        .unwrap();
    assert_eq!(registry.staged_proposals().len(), 1);
    assert_eq!(registry.get_int(LAYER_KEY).unwrap(), 40);
    assert_eq!(
        registry.get_with_origin(LAYER_KEY).unwrap().1,
        Origin::UserOverride
    );

    // No key is ever read from the proposal layer.
    for key in registry.staged_proposals().keys() {
        let origin = registry.get_with_origin(key).unwrap().1;
        assert_ne!(origin, Origin::AiProposal, "{key} was read from a proposal");
    }

    // The proposal does not outrank a recommendation either.
    registry
        .set_recommendation("cap.basic.black_level", SettingValue::Int(50))
        .unwrap();
    registry
        .stage_ai_proposal("cap.basic.black_level", SettingValue::Int(99))
        .unwrap();
    assert_eq!(registry.get_int("cap.basic.black_level").unwrap(), 50);
    assert_eq!(
        registry.get_with_origin("cap.basic.black_level").unwrap().1,
        Origin::DeterministicRecommendation
    );

    // Only when the user accepts the proposal does it become the value the
    // program runs with, and it becomes a user override.
    registry.accept_ai_proposal(LAYER_KEY).unwrap();
    assert_eq!(registry.get_int(LAYER_KEY).unwrap(), 99);
    assert_eq!(
        registry.get_with_origin(LAYER_KEY).unwrap().1,
        Origin::UserOverride
    );
    assert!(!registry.staged_proposals().contains_key(LAYER_KEY));

    // The other proposal is untouched: accepting one proposal accepts that
    // one only.
    assert!(registry
        .staged_proposals()
        .contains_key("cap.basic.black_level"));
}

#[test]
fn a_proposal_is_refused_while_the_assistant_is_off() {
    let mut registry = SettingsRegistry::new();

    // The assistant is switched off, so it may propose nothing.
    let refused = registry.stage_ai_proposal(LAYER_KEY, SettingValue::Int(99));
    assert!(refused.is_err(), "the proposal must be refused");
    let reason = refused.unwrap_err().to_string();
    assert!(
        reason.contains("switched off"),
        "the refusal must say why: {reason}"
    );
    assert!(registry.staged_proposals().is_empty());

    // A proposal cannot be written into a layer either.
    assert!(registry
        .set(LAYER_KEY, SettingValue::Int(99), Origin::AiProposal)
        .is_err());
}

#[test]
fn a_setting_of_the_other_mode_is_refused() {
    let mut registry = SettingsRegistry::new();
    assert_eq!(registry.mode(), Mode::Standard);
    assert_eq!(registry.mode().label(), "Standard Mode");

    // Both Standard Mode and Professional Mode expose full capture, studio,
    // rate-control, and automation controls while keeping automated defaults
    // in Standard Mode and manual defaults in Professional Mode.
    registry
        .set_user("cap.pro.video_kbps", SettingValue::Int(24000))
        .unwrap();
    assert_eq!(registry.get_int("cap.pro.video_kbps").unwrap(), 24000);
    registry
        .set_user("enc.rate_control", SettingValue::Text("vbr_2pass".into()))
        .unwrap();
    assert_eq!(registry.get_text("enc.rate_control").unwrap(), "vbr_2pass");

    registry.set_mode(Mode::Professional);
    assert_eq!(registry.mode().label(), "Professional Mode");
    assert_eq!(registry.get_int("cap.pro.video_kbps").unwrap(), 24000);

    registry
        .set_user("cap.basic.motion_threshold", SettingValue::Int(20))
        .unwrap();
    assert_eq!(registry.get_int("cap.basic.motion_threshold").unwrap(), 20);
}

#[test]
fn the_document_holds_the_registry_and_nothing_about_the_person() {
    let registry = SettingsRegistry::new();
    let document = registry.to_json_string();

    // The document holds the mode, the profile, the overrides and the
    // proposals, and nothing else.
    let parsed: Value = serde_json::from_str(&document).unwrap();
    let object = parsed.as_object().unwrap();
    let mut names: Vec<String> = object.keys().cloned().collect();
    names.sort();
    assert_eq!(
        names,
        vec![
            "mode".to_owned(),
            "overrides".to_owned(),
            "profile".to_owned(),
            "proposals".to_owned(),
        ]
    );

    // Nothing about the person or the machine is written.
    for name in ["USER", "USERNAME", "LOGNAME", "HOME"] {
        if let Ok(value) = std::env::var(name) {
            if value.is_empty() {
                continue;
            }
            assert!(
                !document.contains(&value),
                "the document must not carry {name}: {document}"
            );
        }
    }

    // Every key the document holds is a setting the inventory knows.
    for section in ["profile", "overrides", "proposals"] {
        let values = object[section].as_object().unwrap();
        for key in values.keys() {
            assert!(
                registry.descriptor(key).is_some(),
                "{section} holds {key}, which the inventory does not know"
            );
        }
    }
}

#[test]
fn the_document_survives_a_save_and_a_load() {
    let mut registry = SettingsRegistry::new();
    registry.set_mode(Mode::Professional);
    registry
        .set_user("cap.pro.video_kbps", SettingValue::Int(24000))
        .unwrap();
    registry
        .set_user("cap.pro.fps", SettingValue::Int(60))
        .unwrap();
    registry
        .set_profile("enc.sequential", SettingValue::Bool(true))
        .unwrap();
    registry
        .set_user(ASSISTANT_KEY, SettingValue::Bool(true))
        .unwrap();
    registry
        .stage_ai_proposal("cap.pro.output_height", SettingValue::Int(2160))
        .unwrap();

    let document = registry.to_json_string();
    let loaded = SettingsRegistry::from_json(&document).unwrap();

    assert_eq!(loaded.mode(), Mode::Professional);
    assert_eq!(loaded.get_int("cap.pro.video_kbps").unwrap(), 24000);
    assert_eq!(loaded.get_int("cap.pro.fps").unwrap(), 60);
    assert_eq!(loaded.get_bool("enc.sequential").unwrap(), true);
    assert_eq!(
        loaded.get_with_origin("enc.sequential").unwrap().1,
        Origin::Profile
    );
    assert_eq!(loaded.get_bool(ASSISTANT_KEY).unwrap(), true);
    assert_eq!(loaded.staged_proposals().len(), 1);

    // The preset of the running mode sits above a saved profile, so a
    // profile that names a setting the mode also names does not move it.
    registry
        .set_profile("enc.target_height", SettingValue::Int(2160))
        .unwrap();
    assert_eq!(registry.get_int("enc.target_height").unwrap(), 1080);
    assert_eq!(
        registry.get_with_origin("enc.target_height").unwrap().1,
        Origin::ModePreset
    );

    // The loaded document reads the same way as the one it was loaded from.
    assert_eq!(loaded.to_json_string(), document);

    // A value that breaks its rule is refused when the document is read.
    let broken = r#"{"overrides": {"cap.pro.output_height": 1081}}"#;
    assert!(SettingsRegistry::from_json(broken).is_err());

    // A setting the inventory does not know is refused when the document is
    // read.
    let unknown = r#"{"overrides": {"test.nothing": 1}}"#;
    assert!(SettingsRegistry::from_json(unknown).is_err());
}

#[test]
fn the_command_line_describes_gets_and_sets() {
    let mut registry = SettingsRegistry::new();

    let described = cli_dispatch(&["--settings-describe".to_owned()], &mut registry);
    match described {
        CliOutcome::Described(views) => {
            assert!(views.len() > 50, "every setting must be described");
            assert!(views.iter().any(|v| v.key == MODE_KEY));
        }
        other => panic!("the command line must describe the settings: {other:?}"),
    }

    let got = cli_dispatch(
        &["--settings-get".to_owned(), LAYER_KEY.to_owned()],
        &mut registry,
    );
    match got {
        CliOutcome::Got(view) => {
            assert_eq!(view.key, LAYER_KEY);
            assert_eq!(view.origin, Origin::BuiltInDefault);
        }
        other => panic!("the command line must read the setting: {other:?}"),
    }

    let set = cli_dispatch(
        &["--settings-set".to_owned(), format!("{LAYER_KEY}=42")],
        &mut registry,
    );
    match set {
        CliOutcome::Set(view) => {
            assert_eq!(view.value, SettingValue::Int(42));
            assert_eq!(view.origin, Origin::CliOrServeSession);
        }
        other => panic!("the command line must write the setting: {other:?}"),
    }
    assert_eq!(registry.get_int(LAYER_KEY).unwrap(), 42);

    // A value that breaks the rule is refused, and the refusal says why.
    let refused = cli_dispatch(
        &[
            "--settings-set".to_owned(),
            "daemon.serve_port=0".to_owned(),
        ],
        &mut registry,
    );
    match refused {
        CliOutcome::Failed(reason) => {
            assert!(
                reason.contains("port"),
                "the refusal must say why: {reason}"
            )
        }
        other => panic!("the command line must refuse the value: {other:?}"),
    }
    assert_eq!(registry.get_int("daemon.serve_port").unwrap(), 18767);
}

#[test]
fn the_registry_reads_and_writes_a_file_and_a_profile() {
    let mut registry = SettingsRegistry::new();

    // Both modes are offered.
    assert_eq!(Mode::ALL, [Mode::Standard, Mode::Professional]);

    // A saved profile is read into the registry, below the preset of the
    // running mode.
    let mut profile = std::collections::BTreeMap::new();
    profile.insert("enc.sequential".to_owned(), SettingValue::Bool(true));
    profile.insert(
        "cap.basic.motion_threshold".to_owned(),
        SettingValue::Int(18),
    );
    registry.load_profile(&profile).unwrap();
    assert_eq!(registry.get_bool("enc.sequential").unwrap(), true);
    assert_eq!(registry.get_int("cap.basic.motion_threshold").unwrap(), 18);
    assert_eq!(
        registry
            .get_with_origin("cap.basic.motion_threshold")
            .unwrap()
            .1,
        Origin::Profile
    );

    // A profile that names a setting the inventory does not know is refused,
    // and the profile the registry holds is left as it was.
    let mut unknown = std::collections::BTreeMap::new();
    unknown.insert("test.nothing".to_owned(), SettingValue::Bool(true));
    assert!(registry.load_profile(&unknown).is_err());
    assert_eq!(registry.get_int("cap.basic.motion_threshold").unwrap(), 18);
    assert_eq!(
        registry
            .get_with_origin("cap.basic.motion_threshold")
            .unwrap()
            .1,
        Origin::Profile
    );

    // The registry is written to a file and read back from it.
    let folder = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("bloat/tmp")
        .join(format!("settings-registry-test-{}", std::process::id()));
    let path = folder.join("settings.json");
    registry
        .set_user("cap.basic.auto_crop", SettingValue::Bool(false))
        .unwrap();
    registry.save_file(&path).unwrap();
    let loaded = SettingsRegistry::load_file(&path).unwrap();
    assert_eq!(loaded.get_bool("cap.basic.auto_crop").unwrap(), false);
    assert_eq!(loaded.get_int("cap.basic.motion_threshold").unwrap(), 18);
    assert_eq!(
        loaded
            .get_with_origin("cap.basic.motion_threshold")
            .unwrap()
            .1,
        Origin::Profile
    );

    // A file that is not there is refused with the reason.
    let missing = folder.join("nothing-here.json");
    assert!(SettingsRegistry::load_file(&missing).is_err());

    // A proposal that is dropped is gone.
    registry
        .set_user(ASSISTANT_KEY, SettingValue::Bool(true))
        .unwrap();
    registry
        .stage_ai_proposal(LAYER_KEY, SettingValue::Int(44))
        .unwrap();
    assert_eq!(registry.staged_proposals().len(), 1);
    registry.discard_ai_proposal(LAYER_KEY).unwrap();
    assert!(registry.staged_proposals().is_empty());
}

#[test]
fn the_request_surface_describes_gets_and_sets() {
    let mut registry = SettingsRegistry::new();

    let answered = rpc_dispatch(&mut registry, r#"{"method": "settings.describe"}"#);
    let parsed: Value = serde_json::from_str(&answered).unwrap();
    assert_eq!(parsed["ok"], json!(true));
    let settings = parsed["result"].as_array().unwrap();
    assert!(settings.len() > 50);

    let answered = rpc_dispatch(
        &mut registry,
        r#"{"method": "settings.get", "key": "daemon.serve_port"}"#,
    );
    let parsed: Value = serde_json::from_str(&answered).unwrap();
    assert_eq!(parsed["ok"], json!(true));
    assert_eq!(parsed["result"]["value"], json!(18767));
    assert_eq!(parsed["result"]["key"], json!("daemon.serve_port"));

    let answered = rpc_dispatch(
        &mut registry,
        r#"{"method": "settings.set", "key": "daemon.serve_port", "value": 18800}"#,
    );
    let parsed: Value = serde_json::from_str(&answered).unwrap();
    assert_eq!(parsed["ok"], json!(true));
    assert_eq!(registry.get_int("daemon.serve_port").unwrap(), 18800);

    // A value that breaks the rule is refused, and the answer says why.
    let answered = rpc_dispatch(
        &mut registry,
        r#"{"method": "settings.set", "key": "daemon.serve_port", "value": 70000}"#,
    );
    let parsed: Value = serde_json::from_str(&answered).unwrap();
    assert_eq!(parsed["ok"], json!(false));
    assert!(parsed["error"].as_str().unwrap().contains("port"));
    assert_eq!(registry.get_int("daemon.serve_port").unwrap(), 18800);

    // A setting the inventory does not know is refused.
    let answered = rpc_dispatch(
        &mut registry,
        r#"{"method": "settings.get", "key": "test.nothing"}"#,
    );
    let parsed: Value = serde_json::from_str(&answered).unwrap();
    assert_eq!(parsed["ok"], json!(false));

    // The audit is asked for the same way.
    let answered = rpc_dispatch(&mut registry, r#"{"method": "settings.audit"}"#);
    let parsed: Value = serde_json::from_str(&answered).unwrap();
    assert_eq!(parsed["ok"], json!(true));
    assert!(parsed["result"].as_array().unwrap().is_empty());
}

#[test]
fn radio_and_podcast_formats_and_fragment_limits_round_trip_via_settings_rpc() {
    let mut registry = SettingsRegistry::new();
    for key in ["radio.output_format", "podcast.output_format"] {
        for name in radio_podcast::AUDIO_OUTPUT_FORMATS {
            audio_track_splitter::stream::OutputFormat::from_option(name).unwrap();
            registry
                .set_user(key, SettingValue::Text(name.into()))
                .unwrap();
        }
    }
    for (key, value, invalid) in [
        ("radio.output_format", json!("m4b"), json!("mkv")),
        ("podcast.output_format", json!("m4b"), json!("mkv")),
        ("output.fragment_frames", json!(3), json!(0)),
        ("output.fragment_bytes", json!(4096), json!(-1)),
    ] {
        for (candidate, ok) in [(&value, true), (&invalid, false)] {
            let request = json!({"method": "settings.set", "key": key, "value": candidate});
            let response = rpc_dispatch(&mut registry, &request.to_string());
            let result: Value = serde_json::from_str(&response).unwrap();
            assert_eq!(result["ok"], ok, "{request}: {result}");
        }
        let request = json!({"method": "settings.get", "key": key});
        let response = rpc_dispatch(&mut registry, &request.to_string());
        let result: Value = serde_json::from_str(&response).unwrap();
        assert_eq!(result["result"]["value"], value, "{key}: {result}");
    }
    assert!(registry.audit().is_empty());
}

#[test]
fn encode_device_is_uncapped_and_validated_against_dynamic_discovery() {
    let descriptor = SettingsRegistry::new()
        .descriptor("enc.device")
        .cloned()
        .expect("enc.device descriptor");
    assert_eq!(descriptor.default, SettingValue::Text("cpu".to_owned()));
    assert_eq!(descriptor.rule, Rule::ComputeDevice);
    assert_eq!(descriptor.upper_bound, UpperBound::Unbounded);

    // Live OS discovery always exposes at least the CPU baseline.
    let live = discover_compute_devices();
    assert!(live.iter().any(|d| d.id == "cpu" && d.available));

    // Syntax helper allows uncapped CUDA indices, NPU, DirectML, Vulkan, DSP, CPU, and auto,
    // while rejecting malformed or bare class tokens.
    for valid in [
        "cpu",
        "auto",
        "dsp",
        "npu:0000000000012c88",
        "gpu:0000000000012c87",
        "directml:0",
        "dml:1",
        "vulkan:0",
        "cuda:0",
        "cuda:1",
        "cuda:2",
        "cuda:16",
    ] {
        assert!(
            is_valid_compute_device_id(valid),
            "expected valid syntax: {valid}"
        );
    }
    for invalid in [
        "", "bogus", "gpu", "npu", "npu:", "gpu:", "cuda:", "cuda:abc", "cuda:-1", "opencl:0",
    ] {
        assert!(
            !is_valid_compute_device_id(invalid),
            "expected invalid syntax: {invalid}"
        );
    }

    // Dynamic inventory with NPU, non-CUDA GPUs (DirectML + Vulkan), uncapped CUDA (>1),
    // DSP, CPU, and an unavailable/offline NPU.
    let inventory = vec![
        ComputeDevice {
            id: "cpu".to_owned(),
            name: "CPU".to_owned(),
            backend: "cpu".to_owned(),
            available: true,
        },
        ComputeDevice {
            id: "npu:0000000000012c88".to_owned(),
            name: "Neural Processing Unit".to_owned(),
            backend: "npu".to_owned(),
            available: true,
        },
        ComputeDevice {
            id: "gpu:0000000000012c87".to_owned(),
            name: "DirectML GPU".to_owned(),
            backend: "gpu".to_owned(),
            available: true,
        },
        ComputeDevice {
            id: "vulkan:0".to_owned(),
            name: "Vulkan GPU".to_owned(),
            backend: "vulkan".to_owned(),
            available: true,
        },
        ComputeDevice {
            id: "directml:0".to_owned(),
            name: "DirectML Adapter 0".to_owned(),
            backend: "directml".to_owned(),
            available: true,
        },
        ComputeDevice {
            id: "cuda:2".to_owned(),
            name: "Compute GPU 2".to_owned(),
            backend: "cuda".to_owned(),
            available: true,
        },
        ComputeDevice {
            id: "dsp".to_owned(),
            name: "Signal processor".to_owned(),
            backend: "dsp".to_owned(),
            available: true,
        },
        ComputeDevice {
            id: "npu:offline".to_owned(),
            name: "Offline NPU".to_owned(),
            backend: "npu".to_owned(),
            available: false,
        },
    ];

    for accepted in [
        "cpu",
        "auto",
        "npu:0000000000012c88",
        "gpu:0000000000012c87",
        "vulkan:0",
        "directml:0",
        "cuda:2",
        "dsp",
    ] {
        assert!(
            validate_compute_device(accepted, &inventory).is_ok(),
            "discovered device {accepted} must be accepted"
        );
    }
    for rejected in [
        "npu:offline",
        "npu:absent",
        "gpu:absent",
        "vulkan:9",
        "directml:9",
        "cuda:0",
        "cuda:99",
        "bogus",
        "gpu",
        "",
    ] {
        assert!(
            validate_compute_device(rejected, &inventory).is_err(),
            "unavailable or unknown device {rejected:?} must be rejected"
        );
    }

    let mut registry = SettingsRegistry::new().with_compute_devices(inventory.clone());
    assert_eq!(registry.compute_devices(), inventory);

    // Registry direct set, CLI dispatch, and RPC dispatch all accept discovered NPU,
    // non-CUDA GPUs, and uncapped CUDA devices.
    registry
        .set_user(
            "enc.device",
            SettingValue::Text("npu:0000000000012c88".to_owned()),
        )
        .unwrap();
    assert_eq!(
        registry.get_text("enc.device").unwrap(),
        "npu:0000000000012c88"
    );

    // Round-trip through JSON with the discovered inventory preserves the uncapped NPU id.
    let saved = registry.to_json();
    let reloaded =
        SettingsRegistry::from_json_value_with_devices(&saved, Some(inventory.clone())).unwrap();
    assert_eq!(
        reloaded.get_text("enc.device").unwrap(),
        "npu:0000000000012c88"
    );

    // CLI dispatch accepts a non-CUDA GPU (vulkan:0) and uncapped cuda:2, and rejects unavailable ids.
    match cli_dispatch(
        &[
            "--settings-set".to_owned(),
            "enc.device=vulkan:0".to_owned(),
        ],
        &mut registry,
    ) {
        CliOutcome::Set(row) => assert_eq!(row.value, SettingValue::Text("vulkan:0".to_owned())),
        other => panic!("expected vulkan:0 accepted via cli_dispatch, got {other:?}"),
    }
    match cli_dispatch(
        &["--settings-set".to_owned(), "enc.device=cuda:2".to_owned()],
        &mut registry,
    ) {
        CliOutcome::Set(row) => assert_eq!(row.value, SettingValue::Text("cuda:2".to_owned())),
        other => panic!("expected cuda:2 accepted via cli_dispatch, got {other:?}"),
    }
    match cli_dispatch(
        &[
            "--settings-set".to_owned(),
            "enc.device=npu:offline".to_owned(),
        ],
        &mut registry,
    ) {
        CliOutcome::Failed(reason) => assert!(reason.contains("unavailable"), "{reason}"),
        other => panic!("expected npu:offline rejected via cli_dispatch, got {other:?}"),
    }
    assert_eq!(registry.get_text("enc.device").unwrap(), "cuda:2");

    // RPC dispatch writes Origin::UserOverride; verify on a registry without a
    // higher-precedence CLI session override shadowing the user layer.
    let mut rpc_registry = SettingsRegistry::new().with_compute_devices(inventory.clone());
    let ok_dml: Value = serde_json::from_str(&rpc_dispatch(
        &mut rpc_registry,
        r#"{"method": "settings.set", "key": "enc.device", "value": "directml:0"}"#,
    ))
    .unwrap();
    assert_eq!(ok_dml["ok"], json!(true), "{ok_dml}");
    assert_eq!(ok_dml["result"]["value"], json!("directml:0"));

    let ok_npu: Value = serde_json::from_str(&rpc_dispatch(
        &mut rpc_registry,
        r#"{"method": "settings.set", "key": "enc.device", "value": "npu:0000000000012c88"}"#,
    ))
    .unwrap();
    assert_eq!(ok_npu["ok"], json!(true), "{ok_npu}");
    assert_eq!(ok_npu["result"]["value"], json!("npu:0000000000012c88"));

    let rejected_rpc: Value = serde_json::from_str(&rpc_dispatch(
        &mut rpc_registry,
        r#"{"method": "settings.set", "key": "enc.device", "value": "npu:missing"}"#,
    ))
    .unwrap();
    assert_eq!(rejected_rpc["ok"], json!(false), "{rejected_rpc}");
    assert!(
        rejected_rpc["error"]
            .as_str()
            .unwrap()
            .contains("unavailable"),
        "{rejected_rpc}"
    );
    assert_eq!(
        rpc_registry.get_text("enc.device").unwrap(),
        "npu:0000000000012c88"
    );
    rpc_registry.clear_compute_devices();
    assert_eq!(
        rpc_registry.get_text("enc.device").unwrap(),
        "npu:0000000000012c88"
    );
    assert!(rpc_registry
        .set_user(
            "enc.device",
            SettingValue::Text("npu:definitely-unavailable-device".to_owned())
        )
        .is_err());

    // Live default registry (without injected devices) accepts cpu and auto and rejects
    // unavailable explicit device ids against real OS discovery.
    let mut live_reg = SettingsRegistry::new();
    live_reg
        .set_user("enc.device", SettingValue::Text("auto".to_owned()))
        .unwrap();
    assert_eq!(live_reg.get_text("enc.device").unwrap(), "auto");
    assert!(live_reg
        .set_user(
            "enc.device",
            SettingValue::Text("npu:definitely-unavailable-device".to_owned())
        )
        .is_err());
    assert!(live_reg
        .set_user(
            "enc.device",
            SettingValue::Text("vulkan:definitely-unavailable".to_owned())
        )
        .is_err());
    assert!(live_reg
        .set_user("enc.device", SettingValue::Text("cuda:999".to_owned()))
        .is_err());
    assert_eq!(live_reg.get_text("enc.device").unwrap(), "auto");
}

#[test]
fn clear_layer_removes_precedence_override_and_cli_rejects_extra_args() {
    let mut registry = SettingsRegistry::new();
    registry
        .set_profile(
            "capture.source",
            SettingValue::Text("monitor:HDMI-0".into()),
        )
        .unwrap();
    registry
        .set_user("capture.source", SettingValue::Text("monitor:DP-1".into()))
        .unwrap();
    assert_eq!(registry.get_text("capture.source").unwrap(), "monitor:DP-1");
    registry.clear_layer(Origin::UserOverride, "capture.source");
    assert_eq!(
        registry.get_text("capture.source").unwrap(),
        "monitor:HDMI-0"
    );
    registry.clear_layer(Origin::Profile, "capture.source");
    assert_eq!(registry.get_text("capture.source").unwrap(), "auto");

    let args: Vec<String> = vec![
        "--settings-get".into(),
        "capture.source".into(),
        "--bogus".into(),
    ];
    match cli_dispatch(&args, &mut registry) {
        CliOutcome::Failed(msg) => assert!(msg.contains("--bogus"), "unexpected: {msg}"),
        other => panic!("expected Failed on extra CLI arg, got {other:?}"),
    }
}

#[test]
fn memory_budget_yolo_persists_reloads_and_strictly_rejects_invalid_inputs() {
    let mut registry = SettingsRegistry::new();
    assert_eq!(registry.get_text("memory_budget.mode").unwrap(), "standard");

    // Persist and reload "yolo" through JSON document and disk file.
    registry
        .set_user("memory_budget.mode", SettingValue::Text("yolo".to_owned()))
        .unwrap();
    assert_eq!(registry.get_text("memory_budget.mode").unwrap(), "yolo");
    let doc = registry.to_json_string();
    let reloaded = SettingsRegistry::from_json(&doc).unwrap();
    assert_eq!(reloaded.get_text("memory_budget.mode").unwrap(), "yolo");
    assert_eq!(
        reloaded.get_with_origin("memory_budget.mode").unwrap().1,
        Origin::UserOverride
    );

    let folder = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("bloat/tmp")
        .join(format!(
            "settings-registry-yolo-test-{}",
            std::process::id()
        ));
    let path = folder.join("studio.json");
    registry.save_file(&path).unwrap();
    let disk_reloaded = SettingsRegistry::load_file(&path).unwrap();
    assert_eq!(
        disk_reloaded.get_text("memory_budget.mode").unwrap(),
        "yolo"
    );
    let _ = std::fs::remove_dir_all(&folder);

    // Reject unknown modes via set_user, from_json, and rpc_dispatch.
    for bad_mode in ["turbo", "warp", "max", "", "YOLO"] {
        assert!(
            registry
                .set_user(
                    "memory_budget.mode",
                    SettingValue::Text(bad_mode.to_owned())
                )
                .is_err(),
            "unknown mode {bad_mode:?} must be refused"
        );
        let bad_doc = json!({"overrides": {"memory_budget.mode": bad_mode}}).to_string();
        assert!(
            SettingsRegistry::from_json(&bad_doc).is_err(),
            "from_json must refuse unknown mode {bad_mode:?}"
        );
    }

    // Reject wrong JSON types for memory_budget.mode and memory_budget.ceiling_bytes.
    for bad_json in [
        r#"{"overrides": {"memory_budget.mode": 123}}"#,
        r#"{"overrides": {"memory_budget.mode": true}}"#,
        r#"{"overrides": {"memory_budget.mode": null}}"#,
        r#"{"overrides": {"memory_budget.mode": ["yolo"]}}"#,
        r#"{"overrides": {"memory_budget.mode": {"mode": "yolo"}}}"#,
        r#"{"overrides": {"memory_budget.ceiling_bytes": "1024"}}"#,
        r#"{"overrides": {"memory_budget.ceiling_bytes": true}}"#,
        r#"{"overrides": {"memory_budget.ceiling_bytes": 1.5}}"#,
    ] {
        assert!(
            SettingsRegistry::from_json(bad_json).is_err(),
            "wrong JSON type must be refused: {bad_json}"
        );
    }

    // Reject unknown top-level fields and unknown override keys in from_json.
    for unknown_field_doc in [
        r#"{"bogus_top_level": true, "overrides": {"memory_budget.mode": "yolo"}}"#,
        r#"{"extra": 1}"#,
        r#"{"overrides": {"memory_budget.unknown_key": "yolo"}}"#,
    ] {
        assert!(
            SettingsRegistry::from_json(unknown_field_doc).is_err(),
            "unknown field must be refused: {unknown_field_doc}"
        );
    }

    // Dotted settings.set / settings.get over rpc_dispatch: accept yolo, reject invalid types & unknown fields.
    let mut rpc_reg = SettingsRegistry::new();
    let set_yolo: Value = serde_json::from_str(&rpc_dispatch(
        &mut rpc_reg,
        r#"{"method": "settings.set", "key": "memory_budget.mode", "value": "yolo"}"#,
    ))
    .unwrap();
    assert_eq!(set_yolo["ok"], json!(true));
    assert_eq!(set_yolo["result"]["value"], json!("yolo"));

    let get_yolo: Value = serde_json::from_str(&rpc_dispatch(
        &mut rpc_reg,
        r#"{"method": "settings.get", "key": "memory_budget.mode"}"#,
    ))
    .unwrap();
    assert_eq!(get_yolo["ok"], json!(true));
    assert_eq!(get_yolo["result"]["value"], json!("yolo"));

    for bad_rpc in [
        r#"{"method": "settings.set", "key": "memory_budget.mode", "value": "turbo"}"#,
        r#"{"method": "settings.set", "key": "memory_budget.mode", "value": 42}"#,
        r#"{"method": "settings.set", "key": "memory_budget.mode", "value": true}"#,
        r#"{"method": "settings.set", "key": "memory_budget.mode", "value": "yolo", "extra": 1}"#,
        r#"{"method": "settings.get", "key": "memory_budget.mode", "extra": 1}"#,
        r#"{"method": "settings.describe", "extra": 1}"#,
    ] {
        let resp: Value = serde_json::from_str(&rpc_dispatch(&mut rpc_reg, bad_rpc)).unwrap();
        assert_eq!(
            resp["ok"],
            json!(false),
            "must refuse invalid RPC: {bad_rpc}"
        );
    }
    // State remained intact ("yolo") after all rejected attempts.
    assert_eq!(rpc_reg.get_text("memory_budget.mode").unwrap(), "yolo");
}

#[test]
fn output_projector_settings_bounds_match_projector_limits() {
    let mut reg = SettingsRegistry::new();
    assert_eq!(projector_limits::MAX_PICTURE_EDGE, 16_384);
    assert_eq!(projector_limits::MAX_BADGE_LEN, 64);
    assert!(reg
        .set_user(
            "output_projector.default_window_width",
            SettingValue::Int(i128::from(projector_limits::MAX_PICTURE_EDGE))
        )
        .is_ok());
    assert!(reg
        .set_user(
            "output_projector.default_window_width",
            SettingValue::Int(i128::from(projector_limits::MAX_PICTURE_EDGE) + 1)
        )
        .is_err());
    assert!(reg
        .set_user(
            "output_projector.default_window_height",
            SettingValue::Int(0)
        )
        .is_err());
}

#[test]
fn music_video_rip_settings_match_effective_defaults() {
    let status = music_video_rip::operation(&json!({"action":"status"})).unwrap();
    let mut fields = std::collections::BTreeSet::new();
    for descriptor in built_in_descriptors().iter() {
        if let Some(field) = descriptor.key.strip_prefix("music_video_rip.") {
            assert_eq!(
                descriptor.default.to_json(),
                status["defaults"][field],
                "{field}"
            );
            fields.insert(field);
        }
    }
    assert_eq!(
        fields,
        music_video_rip::SAVED_DEFAULT_FIELDS
            .iter()
            .copied()
            .collect()
    );

    let mut registry = SettingsRegistry::new();
    registry.set_mode(Mode::Professional);
    for (name, number) in [
        ("fft_size", 300),
        ("frame_hop_ms", 0),
        ("peak_tolerance", 256),
        ("title_card_extreme_percent", 101),
    ] {
        let key = format!("music_video_rip.{name}");
        assert!(
            registry.set_user(&key, SettingValue::Int(number)).is_err(),
            "{name}"
        );
    }
    for duration in [0, i64::from(u32::MAX) + 1] {
        registry
            .set_user(
                "music_video_rip.max_clip_ms",
                SettingValue::Int(i128::from(duration)),
            )
            .unwrap();
        assert_eq!(
            registry.get_int("music_video_rip.max_clip_ms").unwrap(),
            duration
        );
    }
}

#[test]
fn replay_gain_preferences_round_trip_without_paths_or_file_actions() {
    let key = "replay_gain_tagging";
    let mut registry = SettingsRegistry::new();
    let defaults: Value = serde_json::from_str(&registry.get_text(key).unwrap()).unwrap();
    assert_eq!(defaults, json!({
        "target_lufs": -18.0, "peak_mode": "sample", "playback_mode": "track",
        "preamp_db": 0.0, "prevent_clipping": true, "hardware": true,
        "workers": 0, "resource_mode": "auto"
    }));
    let preferences = json!({
        "target_lufs": -16.5, "peak_mode": "true_peak", "playback_mode": "album",
        "preamp_db": 1.75, "prevent_clipping": false, "hardware": false,
        "workers": 351, "resource_mode": "yolo"
    });
    registry.set_user(key, SettingValue::Text(preferences.to_string())).unwrap();
    let mut loaded = SettingsRegistry::from_json(&registry.to_json().to_string()).unwrap();
    loaded.set_mode(Mode::Professional);
    let saved: Value = serde_json::from_str(&loaded.get_text(key).unwrap()).unwrap();
    assert_eq!(saved, preferences);
}

#[test]
fn generation_loss_detection_defaults_match_live_controls() {
    let defaults: Value = serde_json::from_str(settings_registry::OPERATIONS.iter()
        .find(|op| op.0 == "generation_loss_detection").unwrap().2).unwrap();
    let mut registry = SettingsRegistry::new();
    for (name, value) in defaults.as_object().unwrap() {
        let key = format!("generation_loss_detection.{name}");
        assert_eq!(registry.get(&key).unwrap().to_json(), *value, "{key}");
    }
    for name in ["source", "output", "action", "overwrite"] {
        assert!(defaults.get(name).is_none());
    }
    for (name, value) in [("frame_count", 0), ("frame_start", 12), ("workers", 1_000_000), ("min_repetitions", 5)] {
        let key = format!("generation_loss_detection.{name}");
        registry.set_user(&key, SettingValue::Int(value)).unwrap();
        assert_eq!(registry.get(&key).unwrap().to_json(), json!(value));
    }
    for name in ["cut_threshold", "sensitivity"] {
        let key = format!("generation_loss_detection.{name}");
        registry.set_user(&key, SettingValue::Float(35.25)).unwrap();
        assert!(registry.set_user(&key, SettingValue::Float(101.0)).is_err());
    }
}

#[test]
fn desktop_audio_loopback_ships_a_valid_saved_default() {
    let (_, _, default) = settings_registry::OPERATIONS
        .iter()
        .find(|(name, _, _)| *name == "desktop_audio_loopback")
        .expect("the desktop audio loopback operation is registered");
    let saved: serde_json::Map<String, Value> =
        serde_json::from_str(default).expect("the saved default is a JSON object");
    // Request fields are supplied per call and are never persisted.
    for request_field in ["action", "source", "source_path", "output", "second", "id"] {
        assert!(
            !saved.contains_key(request_field),
            "the saved default carries the request field {request_field}"
        );
    }
    // The capture defaults the operation documents.
    assert_eq!(saved["sample_rate"].as_u64(), Some(48000));
    assert_eq!(saved["channels"].as_u64(), Some(2));
    assert_eq!(saved["bit_depth"].as_u64(), Some(16));
    assert_eq!(saved["sync_offset_ms"].as_u64(), Some(0));
}

#[test]
fn silence_splitting_defaults_persist_and_respect_physical_bounds() {
    let mut registry = SettingsRegistry::new();
    let defaults: Value = serde_json::from_str(
        settings_registry::OPERATIONS
            .iter()
            .find(|op| op.0 == "silence_splitting")
            .unwrap()
            .2,
    )
    .unwrap();
    for (field, setting) in defaults.as_object().unwrap() {
        let key = format!("silence_splitting.{field}");
        assert_eq!(
            registry.get_with_origin(&key).unwrap().0.to_json(),
            *setting
        );
    }
    for (field, value) in [
        ("workers", 513),
        ("min_silence_ms", 60001),
        ("keep_silence_ms", 40000),
        ("min_segment_ms", 630000),
        ("audio_track", 4),
    ] {
        registry
            .set_user(
                &format!("silence_splitting.{field}"),
                SettingValue::Int(value),
            )
            .unwrap();
    }
    registry
        .set_user(
            "silence_splitting.threshold_db",
            SettingValue::Float(-125.25),
        )
        .unwrap();
    assert!(registry
        .set_user("silence_splitting.threshold_db", SettingValue::Float(0.25))
        .is_err());
    for (field, invalid) in [
        ("min_silence_ms", 0),
        ("keep_silence_ms", -1),
        ("min_segment_ms", -1),
        ("workers", -1),
        ("audio_track", 0),
    ] {
        assert!(registry
            .set_user(
                &format!("silence_splitting.{field}"),
                SettingValue::Int(invalid)
            )
            .is_err());
    }
    let loaded = SettingsRegistry::from_json(&registry.to_json_string()).unwrap();
    assert_eq!(
        loaded.get_float("silence_splitting.threshold_db").unwrap(),
        -125.25
    );
    assert_eq!(loaded.get_int("silence_splitting.workers").unwrap(), 513);
}

#[test]
fn audio_track_splitter_saved_default_fields_match_registry_and_defaults() {
    use std::collections::BTreeSet;

    let allowlist: BTreeSet<&str> = audio_track_splitter::SAVED_DEFAULT_FIELDS
        .iter()
        .copied()
        .collect();
    let registry_fields: BTreeSet<&str> = built_in_descriptors()
        .iter()
        .filter_map(|d| d.key.strip_prefix("audio_track_splitter."))
        .collect();
    assert_eq!(
        registry_fields, allowlist,
        "audio_track_splitter.* registry keys must match SAVED_DEFAULT_FIELDS"
    );

    let (_, _, built_in_json) = settings_registry::OPERATIONS
        .iter()
        .find(|(key, _, _)| *key == "audio_track_splitter")
        .expect("audio_track_splitter registered in OPERATIONS");
    let built_in_map: serde_json::Map<String, Value> =
        serde_json::from_str(built_in_json).expect("valid built-in defaults JSON");
    audio_track_splitter::validate_defaults(&built_in_map)
        .expect("built-in defaults pass validate_defaults");
    let built_in_keys: BTreeSet<&str> = built_in_map.keys().map(String::as_str).collect();
    assert_eq!(
        built_in_keys, allowlist,
        "built-in audio_track_splitter defaults keys must match SAVED_DEFAULT_FIELDS"
    );
}

#[test]
fn audio_track_splitter_dotted_settings_enforce_validate_defaults_and_format_choices() {
    let mut registry = SettingsRegistry::new();

    // Every OUTPUT_FORMAT_CHOICES value is accepted by OutputFormat::from_option and the registry.
    for choice in audio_track_splitter::OUTPUT_FORMAT_CHOICES {
        audio_track_splitter::stream::OutputFormat::from_option(choice)
            .unwrap_or_else(|e| panic!("OUTPUT_FORMAT_CHOICES {choice:?} must parse: {e}"));
        registry
            .set_user(
                "audio_track_splitter.output_format",
                SettingValue::Text((*choice).to_owned()),
            )
            .unwrap_or_else(|e| panic!("registry must accept output_format={choice:?}: {e}"));
    }

    // Every unsupported container in audio_codecs::FORMAT_CHOICES is refused everywhere.
    for bad_fmt in ["wave", "ac3", "aif", "m4v", "mkv", "mka", "mov"] {
        assert!(
            audio_track_splitter::stream::OutputFormat::from_option(bad_fmt).is_err(),
            "{bad_fmt} is unsupported by OutputFormat::from_option"
        );
        assert!(
            registry
                .set_user(
                    "audio_track_splitter.output_format",
                    SettingValue::Text(bad_fmt.to_owned()),
                )
                .is_err(),
            "set_user must refuse unsupported output_format {bad_fmt:?}"
        );
        let doc = json!({"overrides": {"audio_track_splitter.output_format": bad_fmt}}).to_string();
        assert!(
            SettingsRegistry::from_json(&doc).is_err(),
            "from_json must refuse unsupported output_format {bad_fmt:?}"
        );
    }

    // Full -120..=0 dBFS range works for silence_threshold_db while EBU R128 SoundLevel stays -70..=0 dB.
    registry
        .set_user(
            "audio_track_splitter.silence_threshold_db",
            SettingValue::Float(-120.0),
        )
        .unwrap();
    assert_eq!(
        registry
            .get_float("audio_track_splitter.silence_threshold_db")
            .unwrap(),
        -120.0
    );
    assert!(
        registry
            .set_user("audio.target_lufs", SettingValue::Float(-70.1))
            .is_err(),
        "audio.target_lufs must keep EBU R128 -70 dB floor"
    );

    // Valid dotted values persist, audit cleanly, and round-trip through JSON.
    registry
        .set_user(
            "audio_track_splitter.silence_threshold_db",
            SettingValue::Float(-48.5),
        )
        .unwrap();
    registry
        .set_user(
            "audio_track_splitter.min_silence_seconds",
            SettingValue::Float(0.5),
        )
        .unwrap();
    registry
        .set_user("audio_track_splitter.padding_ms", SettingValue::Int(250))
        .unwrap();
    registry
        .set_user(
            "audio_track_splitter.output_format",
            SettingValue::Text("flac".to_owned()),
        )
        .unwrap();
    registry
        .set_user(
            "audio_track_splitter.name_template",
            SettingValue::Text("{index:03} - {title}".to_owned()),
        )
        .unwrap();
    assert!(
        registry.audit().is_empty(),
        "valid dotted values must audit cleanly"
    );
    let reloaded = SettingsRegistry::from_json(&registry.to_json_string()).unwrap();
    assert_eq!(
        reloaded
            .get_float("audio_track_splitter.silence_threshold_db")
            .unwrap(),
        -48.5
    );
    assert_eq!(
        reloaded
            .get_float("audio_track_splitter.min_silence_seconds")
            .unwrap(),
        0.5
    );
    assert_eq!(
        reloaded.get_int("audio_track_splitter.padding_ms").unwrap(),
        250
    );
    assert_eq!(
        reloaded
            .get_text("audio_track_splitter.output_format")
            .unwrap(),
        "flac"
    );
    assert_eq!(
        reloaded
            .get_text("audio_track_splitter.name_template")
            .unwrap(),
        "{index:03} - {title}"
    );

    // Invalid dotted values are refused by set_user, from_json, cli_dispatch, and rpc_dispatch.
    let invalid_cases: Vec<(&str, SettingValue, Value, &str)> = vec![
        (
            "audio_track_splitter.min_silence_seconds",
            SettingValue::Float(50.0),
            json!(50.0),
            "50",
        ),
        (
            "audio_track_splitter.min_silence_seconds",
            SettingValue::Float(0.0),
            json!(0.0),
            "0",
        ),
        (
            "audio_track_splitter.padding_ms",
            SettingValue::Int(20_000),
            json!(20_000),
            "20000",
        ),
        (
            "audio_track_splitter.padding_ms",
            SettingValue::Int(-5),
            json!(-5),
            "-5",
        ),
        (
            "audio_track_splitter.silence_threshold_db",
            SettingValue::Float(-150.0),
            json!(-150.0),
            "-150",
        ),
        (
            "audio_track_splitter.silence_threshold_db",
            SettingValue::Float(1.0),
            json!(1.0),
            "1",
        ),
        (
            "audio_track_splitter.output_format",
            SettingValue::Text("mkv".to_owned()),
            json!("mkv"),
            "mkv",
        ),
        (
            "audio_track_splitter.output_format",
            SettingValue::Text("ac3".to_owned()),
            json!("ac3"),
            "ac3",
        ),
        (
            "audio_track_splitter.name_template",
            SettingValue::Text("{bad}".to_owned()),
            json!("{bad}"),
            "{bad}",
        ),
        (
            "audio_track_splitter.name_template",
            SettingValue::Text("{index".to_owned()),
            json!("{index"),
            "{index",
        ),
        (
            "audio_track_splitter.name_template",
            SettingValue::Text("{index:09}".to_owned()),
            json!("{index:09}"),
            "{index:09}",
        ),
    ];

    for (key, typed, raw_json, cli_text) in invalid_cases {
        assert!(
            registry.set_user(key, typed).is_err(),
            "set_user must refuse {key}={cli_text}"
        );
        let doc = json!({"overrides": {key: raw_json}}).to_string();
        assert!(
            SettingsRegistry::from_json(&doc).is_err(),
            "from_json must refuse {key}={cli_text}"
        );
        let cli_args = vec!["--settings-set".to_owned(), format!("{key}={cli_text}")];
        assert!(
            matches!(
                cli_dispatch(&cli_args, &mut registry),
                CliOutcome::Failed(_)
            ),
            "cli_dispatch must refuse {key}={cli_text}"
        );
        let rpc_req = json!({"method": "settings.set", "key": key, "value": raw_json}).to_string();
        let rpc_resp: Value = serde_json::from_str(&rpc_dispatch(&mut registry, &rpc_req)).unwrap();
        assert_eq!(
            rpc_resp["ok"],
            json!(false),
            "rpc_dispatch must refuse {key}={cli_text}: {rpc_resp}"
        );
    }

    // Previously saved valid values remained completely intact after all rejected writes.
    assert_eq!(
        registry
            .get_float("audio_track_splitter.silence_threshold_db")
            .unwrap(),
        -48.5
    );
    assert_eq!(
        registry
            .get_float("audio_track_splitter.min_silence_seconds")
            .unwrap(),
        0.5
    );
    assert_eq!(
        registry.get_int("audio_track_splitter.padding_ms").unwrap(),
        250
    );
    assert_eq!(
        registry
            .get_text("audio_track_splitter.output_format")
            .unwrap(),
        "flac"
    );
    assert_eq!(
        registry
            .get_text("audio_track_splitter.name_template")
            .unwrap(),
        "{index:03} - {title}"
    );
}

#[test]
fn persisted_stale_custom_default_preset_loads_cleanly_while_writes_stay_strict() {
    // Loading studio.json when a previously saved custom default preset no
    // longer exists in restore-presets.json must not brick registry load,
    // audit, or unrelated settings writes.
    let stale_doc = json!({
        "mode": "professional",
        "overrides": {
            "restore_presets.default_preset": "removed-custom-preset",
            "memory_budget.mode": "yolo",
        }
    })
    .to_string();
    let mut loaded = SettingsRegistry::from_json(&stale_doc)
        .expect("persisted syntactically valid custom preset slug must load");
    assert_eq!(
        loaded.get_text("restore_presets.default_preset").unwrap(),
        "removed-custom-preset"
    );
    assert_eq!(loaded.get_text("memory_budget.mode").unwrap(), "yolo");
    assert!(
        loaded.audit().is_empty(),
        "persisted custom preset slug must not trigger audit failure: {:?}",
        loaded.audit()
    );

    // Unrelated writes and repairing default_preset back to a built-in both succeed.
    loaded
        .set_user(
            "memory_budget.mode",
            SettingValue::Text("performance".into()),
        )
        .expect("unrelated setting write must succeed");
    assert_eq!(
        loaded.get_text("memory_budget.mode").unwrap(),
        "performance"
    );
    loaded
        .set_user(
            "restore_presets.default_preset",
            SettingValue::Text("dvd-480-to-1080".into()),
        )
        .expect("repairing default_preset to a built-in must succeed");
    assert_eq!(
        loaded.get_text("restore_presets.default_preset").unwrap(),
        "dvd-480-to-1080"
    );

    // Writing a nonexistent preset id remains strictly refused.
    let write_err = loaded
        .set_user(
            "restore_presets.default_preset",
            SettingValue::Text("removed-custom-preset".into()),
        )
        .unwrap_err()
        .to_string();
    assert!(
        write_err.contains("use one of:"),
        "write of nonexistent preset must be refused with choices: {write_err:?}"
    );

    // Malformed / non-slug values remain refused even on load.
    for bad_persisted in [
        json!({"overrides": {"restore_presets.default_preset": ""}}),
        json!({"overrides": {"restore_presets.default_preset": "../evil"}}),
        json!({"overrides": {"restore_presets.default_preset": "UPPER_BAD"}}),
        json!({"overrides": {"restore_presets.default_preset": "a".repeat(65)}}),
        json!({"overrides": {"restore_presets.default_preset": 42}}),
    ] {
        assert!(
            SettingsRegistry::from_json(&bad_persisted.to_string()).is_err(),
            "malformed restore_presets.default_preset must fail load: {bad_persisted}"
        );
    }
}

#[test]
fn ab_compare_and_child_keys_map_to_nle_color_category() {
    let registry = SettingsRegistry::new();
    for key in [
        "ab_compare",
        "ab_compare.mode",
        "ab_compare.reference",
        "ab_compare.alignment",
        "ab_compare.split_ratio",
        "ab_compare.difference_gain",
        "ab_compare.metrics",
    ] {
        assert!(
            registry.descriptor(key).is_some(),
            "{key} must be registered in SettingsRegistry"
        );
        assert_eq!(
            settings_registry::setting_category(key),
            "nle_color",
            "{key} must belong to the nle_color Settings category"
        );
    }
    assert_eq!(registry.get_text("ab_compare.reference").unwrap(), "first");
    assert_eq!(registry.get_text("ab_compare.alignment").unwrap(), "frame");
}

#[test]
fn broadcast_streaming_discovery_and_ingest_settings_are_accessible_and_tunable_in_both_modes() {
    let required_both_mode_keys = [
        // Streaming / Broadcast Studio floor
        "studio.studio_mode",
        "studio.auto_record_when_streaming",
        "studio.snapping_enabled",
        "stream.protocol",
        "stream.service",
        "stream.server",
        "stream.extra_endpoints",
        "stream.whip_bearer_token",
        "stream.auto_reconnect",
        "stream.dynamic_bitrate",
        "stream.vod_track_enabled",
        "output.container",
        "output.video_encoder",
        "output.rate_control",
        "output.video_bitrate_kbps",
        "output.video_max_bitrate_kbps",
        "output.qp_crf",
        "output.multipass",
        "output.keyframe_interval_sec",
        "output.bframes",
        "output.replay_buffer_enabled",
        "output.virtual_camera_enabled",
        "output.record_audio_tracks",
        "recording.pause_enabled",
        "recording.chapter_markers_enabled",
        "audio.sample_rate_hz",
        "audio.bit_depth",
        "audio.sync_offset_ms",
        "audio.auto_sync_enabled",
        "audio.sync_reference_path",
        "audio.noise_gate_enabled",
        "audio.compressor_enabled",
        "audio.limiter_enabled",
        "audio.eq_enabled",
        "video.canvas_width",
        "video.canvas_height",
        "video.fps_num",
        "video.fps_den",
        "video.transition_duration_ms",
        "nle.write_nclx_colr_atom",
        "nle.gop_aligned_render",
        // Stream capture / Scheduler / Radio & Podcast discovery floor
        "stream.scheduler_enabled",
        "stream.scheduler_poll_secs",
        "stream.podcast_auto_sync",
        "stream.wishlist_auto_match",
        "capture.auto_skip_ads",
        "capture.ad_skip_enter_frames",
        "capture.ad_skip_resume_frames",
        "capture.auto_chapter_markers",
        // Optical & legacy tape preservation floor
        "disc.multi_language_audio",
        "disc.keep_subtitles",
        "vhs.tbc_enabled",
        "vhs.dropout_concealment",
    ];

    for mode in [Mode::Standard, Mode::Professional] {
        let mut reg = SettingsRegistry::new();
        reg.set_mode(mode);
        let visible: std::collections::HashSet<&str> = reg
            .descriptors()
            .iter()
            .filter(|d| d.visible_modes.contains(&mode))
            .map(|d| d.key)
            .collect();
        for key in required_both_mode_keys {
            assert!(
                visible.contains(key),
                "setting {key} must be accessible in {mode:?} mode"
            );
            // Verify the key is genuinely tunable in this mode by writing back its own default.
            let default_val = reg.get(key).unwrap().clone();
            reg.set_user(key, default_val)
                .unwrap_or_else(|e| panic!("setting {key} must be tunable in {mode:?} mode: {e}"));
        }
        assert!(
            reg.audit().is_empty(),
            "registry must remain audit-clean in {mode:?}: {:?}",
            reg.audit()
        );
    }
}

#[test]
fn audio_json_whip_tracks_and_track_languages_reject_malformed_inputs() {
    let mut registry = SettingsRegistry::new();

    for bad_eq in [
        "not-json",
        "{}",
        "[]",
        r#"[{"filter_type":"peaking","freq_hz":1000.0,"bogus":true}]"#,
        r#"[{"filter_type":"unknown","freq_hz":1000.0}]"#,
        r#"[{"filter_type":"peaking","freq_hz":-10.0}]"#,
        r#"[{"filter_type":"peaking","freq_hz":1000.0,"gain_db":40.0}]"#,
        r#"[{"filter_type":"peaking","freq_hz":1000.0,"q":-1.0}]"#,
    ] {
        assert!(
            registry
                .set_user("audio.eq_bands_json", SettingValue::Text(bad_eq.into()))
                .is_err(),
            "audio.eq_bands_json must reject {bad_eq:?}"
        );
    }

    for bad_filters in [
        "not-json",
        "[]",
        r#"{"": {"gain_db": 0.0}}"#,
        r#"{"desktop": {"unknown": 1}}"#,
        r#"{"desktop": {"gain_db": 99.0}}"#,
        r#"{"mic": {"noise_suppression_method": "invalid"}}"#,
        r#"{"mic": {"expander_preset": "invalid"}}"#,
        r#"{"mic": {"expander_detector": "invalid"}}"#,
        r#"{"mic": {"eq_bands": [{"filter_type": "peaking", "freq_hz": 0.0}]}}"#,
    ] {
        assert!(
            registry
                .set_user(
                    "audio.source_filters_json",
                    SettingValue::Text(bad_filters.into())
                )
                .is_err(),
            "audio.source_filters_json must reject {bad_filters:?}"
        );
    }

    for bad_whip in ["0", "7", "foo", "1,foo", "1,", ",2", "1,,3", "3,3"] {
        assert!(
            registry
                .set_user(
                    "stream.whip_audio_tracks",
                    SettingValue::Text(bad_whip.into())
                )
                .is_err(),
            "stream.whip_audio_tracks must reject {bad_whip:?}"
        );
    }

    for bad_langs in [
        "123",
        "english",
        "7:eng",
        "2:zz",
        "1:eng,1:fra",
        "1:eng,fra",
        "eng,",
    ] {
        assert!(
            registry
                .set_user(
                    "output.audio_track_languages",
                    SettingValue::Text(bad_langs.into())
                )
                .is_err(),
            "output.audio_track_languages must reject {bad_langs:?}"
        );
    }

    // Valid values must be accepted.
    registry
        .set_user(
            "audio.eq_bands_json",
            SettingValue::Text(
                r#"[{"enabled":true,"filter_type":"high_pass","freq_hz":90.0,"gain_db":0.0,"q":0.707}]"#
                    .into(),
            ),
        )
        .unwrap();
    registry
        .set_user(
            "audio.source_filters_json",
            SettingValue::Text(r#"{"desktop":{"gain_db":-3.0,"limiter_enabled":true}}"#.into()),
        )
        .unwrap();
    registry
        .set_user(
            "stream.whip_audio_tracks",
            SettingValue::Text("1, 2, 4".into()),
        )
        .unwrap();
    registry
        .set_user(
            "output.audio_track_languages",
            SettingValue::Text("1:eng,2:ja,3:fra".into()),
        )
        .unwrap();
    assert_eq!(
        settings_registry::resolve_audio_track_language(Some(&registry), 1, *b"und"),
        *b"eng"
    );
    assert_eq!(
        settings_registry::resolve_audio_track_language(Some(&registry), 2, *b"und"),
        *b"jpn"
    );
    assert_eq!(
        settings_registry::resolve_audio_track_language(Some(&registry), 3, *b"und"),
        *b"fra"
    );
}

#[test]
fn source_filter_loudness_fields_validate_types_ranges_and_unknown_names() {
    let mut registry = SettingsRegistry::new();

    // Valid loudness chains must be accepted, including the range edges: the
    // knobs are runtime-configurable with no artificial caps inside them.
    for good_filters in [
        r#"{"desktop":{"loudness_enabled":true}}"#,
        r#"{"mic":{"loudness_response_ms":30000,"loudness_ceiling_dbtp":-71,"loudness_target_lufs":-100}}"#,
        r#"{"desktop":{"loudness_enabled":true,"loudness_target_lufs":-23.0,"loudness_ceiling_dbtp":-1.0,"loudness_response_ms":400.0,"loudness_bypass":false}}"#,
        r#"{"mic":{"loudness_enabled":true,"loudness_target_lufs":-99.0,"loudness_ceiling_dbtp":-70.0,"loudness_response_ms":0.0}}"#,
        r#"{"track:3":{"loudness_target_lufs":12.0,"loudness_ceiling_dbtp":0.0,"loudness_response_ms":5000.0,"loudness_bypass":true}}"#,
        r#"{"scene-src-1":{"gain_db":-3.0,"loudness_enabled":true,"loudness_target_lufs":-16.0}}"#,
        r#"{"desktop":{"loudness_channel_positions":[{"azimuth_degrees":-90,"elevation_degrees":0},{"azimuth_degrees":90,"elevation_degrees":0}],"loudness_render_context":{"loudspeaker_configuration":"2+5+0","rendering_algorithm":"rendered PCM"}}}"#,
    ] {
        registry
            .set_user(
                "audio.source_filters_json",
                SettingValue::Text(good_filters.into()),
            )
            .unwrap_or_else(|e| panic!("audio.source_filters_json must accept {good_filters:?}: {e}"));
    }

    // Malformed loudness chains must be rejected.
    for bad_filters in [
        r#"{"desktop":{"loudness_enabled":"yes"}}"#,
        r#"{"desktop":{"loudness_bypass":1}}"#,
        r#"{"desktop":{"loudness_target_lufs":"loud"}}"#,
        r#"{"desktop":{"loudness_target_lufs":1e300}}"#,
        r#"{"desktop":{"loudness_ceiling_dbtp":0.5}}"#,
        r#"{"desktop":{"loudness_response_ms":-1.0}}"#,
        r#"{"desktop":{"loudness_channel_positions":[{"azimuth_degrees":181,"elevation_degrees":0}]}}"#,
        r#"{"desktop":{"loudness_channel_positions":[{"azimuth_degrees":0}]}}"#,
        r#"{"desktop":{"loudness_render_context":{"loudspeaker_configuration":"","rendering_algorithm":"rendered PCM"}}}"#,
        r#"{"desktop":{"loudness_channel_positions":[]}}"#,
        r#"{"desktop":{"loudness_targett_lufs":-23.0}}"#,
        r#"{"desktop":{"loudness":{"target":-23.0}}}"#,
    ] {
        assert!(
            registry
                .set_user(
                    "audio.source_filters_json",
                    SettingValue::Text(bad_filters.into())
                )
                .is_err(),
            "audio.source_filters_json must reject {bad_filters:?}"
        );
    }

    // The descriptor documents the loudness fields so the RPC surface and the
    // Settings tab can present them.
    let descriptor = settings_registry::built_in_descriptors()
        .into_iter()
        .find(|d| d.key == "audio.source_filters_json")
        .expect("the source filters setting is registered");
    assert!(
        descriptor.label.contains("loudness_enabled"),
        "the descriptor must document loudness_enabled: {}",
        descriptor.label
    );
    assert!(
        descriptor.label.contains("loudness_bypass"),
        "the descriptor must document loudness_bypass: {}",
        descriptor.label
    );
    assert!(
        descriptor.label.contains("loudness_channel_positions")
            && descriptor.label.contains("loudness_render_context"),
        "the descriptor must document advanced layout and object render metadata: {}",
        descriptor.label
    );
}

#[test]
fn voice_loudness_channel_positions_validate_and_round_trip() {
    let mut registry = SettingsRegistry::new();
    assert_eq!(
        registry
            .get_text("audio.voice_loudness_channel_positions")
            .unwrap(),
        ""
    );

    // An empty value leaves the published weights of the channel count in
    // charge, so it is not an error.
    registry
        .set_user(
            "audio.voice_loudness_channel_positions",
            SettingValue::Text("".into()),
        )
        .unwrap();

    for good in [
        r#"[{"azimuth_degrees":-90,"elevation_degrees":0}]"#,
        r#"[{"azimuth_degrees":0,"elevation_degrees":0,"low_frequency_effect":true},{"azimuth_degrees":120,"elevation_degrees":0}]"#,
        r#"[{"azimuth_degrees":-180,"elevation_degrees":-90},{"azimuth_degrees":180,"elevation_degrees":90}]"#,
    ] {
        registry
            .set_user(
                "audio.voice_loudness_channel_positions",
                SettingValue::Text(good.into()),
            )
            .unwrap_or_else(|e| {
                panic!("audio.voice_loudness_channel_positions must accept {good:?}: {e}")
            });
        assert_eq!(
            registry
                .get_text("audio.voice_loudness_channel_positions")
                .unwrap(),
            good
        );
    }

    for bad in [
        "not-json",
        r#"{"azimuth_degrees":0}"#,
        r#"[{"azimuth_degrees":181,"elevation_degrees":0}]"#,
        r#"[{"azimuth_degrees":0,"elevation_degrees":91}]"#,
        r#"[{"elevation_degrees":0}]"#,
        r#"[{"azimuth_degrees":0,"elevation_degrees":0,"low_frequency_effect":"yes"}]"#,
    ] {
        assert!(
            registry
                .set_user(
                    "audio.voice_loudness_channel_positions",
                    SettingValue::Text(bad.into())
                )
                .is_err(),
            "audio.voice_loudness_channel_positions must reject {bad:?}"
        );
    }

    let descriptor = settings_registry::built_in_descriptors()
        .into_iter()
        .find(|d| d.key == "audio.voice_loudness_channel_positions")
        .expect("the rendered speaker positions setting is registered");
    assert!(
        descriptor.label.contains("live voice loudness"),
        "the descriptor must say what the positions are for: {}",
        descriptor.label
    );
}

#[test]
fn audio_balance_pan_law_mono_and_source_balance_sync_settings_validate_and_round_trip() {
    let mut reg = SettingsRegistry::new();
    assert_eq!(reg.get_float("audio.balance").unwrap(), 0.0);
    assert_eq!(reg.get_text("audio.pan_law").unwrap(), "balance");
    assert!(!reg.get_bool("audio.mono_downmix").unwrap());
    assert_eq!(
        reg.get_float("audio.transition_smoothing_ms").unwrap(),
        10.0
    );
    assert_eq!(reg.get_text("audio.source_balance_sync_json").unwrap(), "");
    assert_eq!(
        settings_registry::setting_category("audio.balance"),
        "audio_video"
    );
    assert_eq!(
        settings_registry::setting_category("audio.pan_law"),
        "audio_video"
    );
    assert_eq!(
        settings_registry::setting_category("audio.mono_downmix"),
        "audio_video"
    );
    assert_eq!(
        settings_registry::setting_category("audio.source_balance_sync_json"),
        "audio_video"
    );

    // Valid updates including uncapped positive/negative sync offsets.
    reg.set_user("audio.balance", SettingValue::Float(-0.65))
        .unwrap();
    reg.set_user("audio.pan_law", SettingValue::Text("constant_power".into()))
        .unwrap();
    reg.set_user("audio.mono_downmix", SettingValue::Bool(true))
        .unwrap();
    reg.set_user("audio.transition_smoothing_ms", SettingValue::Float(15.0))
        .unwrap();
    reg.set_user("audio.sync_offset_ms", SettingValue::Int(-75_000))
        .unwrap();
    reg.set_user(
        "audio.source_balance_sync_json",
        SettingValue::Text(
            r#"{"desktop":{"balance":0.5,"pan_law":"constant_power","mono_downmix":true,"sync_offset_ms":125.5,"smoothing_ms":12.0},"mic":{"balance":-0.25,"sync_offset_ms":-45000.0}}"#
                .into(),
        ),
    )
    .unwrap();

    let saved = reg.to_json();
    let loaded = SettingsRegistry::from_json_value(&saved).unwrap();
    assert_eq!(loaded.get_float("audio.balance").unwrap(), -0.65);
    assert_eq!(loaded.get_text("audio.pan_law").unwrap(), "constant_power");
    assert!(loaded.get_bool("audio.mono_downmix").unwrap());
    assert_eq!(
        loaded.get_float("audio.transition_smoothing_ms").unwrap(),
        15.0
    );
    assert_eq!(loaded.get_int("audio.sync_offset_ms").unwrap(), -75_000);

    // Invalid values are refused without disturbing valid settings.
    assert!(reg
        .set_user("audio.balance", SettingValue::Float(1.5))
        .is_err());
    assert!(reg
        .set_user("audio.balance", SettingValue::Float(-1.1))
        .is_err());
    assert!(reg
        .set_user("audio.pan_law", SettingValue::Text("bogus".into()))
        .is_err());
    assert!(reg
        .set_user("audio.transition_smoothing_ms", SettingValue::Float(-1.0))
        .is_err());
    for bad in [
        "not json",
        "[]",
        r#"{"":{"balance":0.0}}"#,
        r#"{"mic":{"balance":2.0}}"#,
        r#"{"mic":{"pan_law":"invalid"}}"#,
        r#"{"mic":{"mono_downmix":"yes"}}"#,
        r#"{"mic":{"smoothing_ms":-2.0}}"#,
        r#"{"mic":{"unknown_key":1}}"#,
    ] {
        assert!(
            reg.set_user(
                "audio.source_balance_sync_json",
                SettingValue::Text(bad.into())
            )
            .is_err(),
            "audio.source_balance_sync_json must reject {bad}"
        );
    }
    assert_eq!(reg.get_float("audio.balance").unwrap(), -0.65);
    assert_eq!(reg.get_text("audio.pan_law").unwrap(), "constant_power");
}

#[test]
fn live_ad_skip_debounce_settings_default_to_6_and_4_and_have_no_upper_cap() {
    let mut reg = SettingsRegistry::new();
    assert_eq!(reg.get_int("capture.ad_skip_enter_frames").unwrap(), 6);
    assert_eq!(reg.get_int("capture.ad_skip_resume_frames").unwrap(), 4);
    assert_eq!(
        settings_registry::setting_category("capture.ad_skip_enter_frames"),
        "broadcast_output"
    );
    assert_eq!(
        settings_registry::setting_category("capture.ad_skip_resume_frames"),
        "broadcast_output"
    );
    for key in [
        "capture.ad_skip_enter_frames",
        "capture.ad_skip_resume_frames",
    ] {
        assert!(reg.set_user(key, SettingValue::Int(0)).is_err());
        assert!(reg.set_user(key, SettingValue::Int(-1)).is_err());
        reg.set_user(key, SettingValue::Int(1)).unwrap();
        reg.set_user(key, SettingValue::Int(1_000_000)).unwrap();
        reg.set_user(key, SettingValue::Int(i128::from(i64::MAX)))
            .unwrap();
        assert_eq!(reg.get_int(key).unwrap(), i64::MAX);
    }
    assert!(reg.audit().is_empty());
}

#[test]
fn live_ad_skip_classifier_thresholds_are_registered_bounded_and_audit_clean() {
    let mut reg = SettingsRegistry::new();
    for &(key, _, _, default, min, max) in settings_registry::LIVE_AD_SKIP_THRESHOLDS {
        assert_eq!(reg.get_int(key).unwrap(), default, "{key} default");
        assert_eq!(
            settings_registry::setting_category(key),
            "broadcast_output",
            "{key} category"
        );
        assert!(
            reg.set_user(key, SettingValue::Int(i128::from(min) - 1))
                .is_err(),
            "{key} must reject below min {min}"
        );
        assert!(
            reg.set_user(key, SettingValue::Int(i128::from(max) + 1))
                .is_err(),
            "{key} must reject above max {max}"
        );
        reg.set_user(key, SettingValue::Int(i128::from(min)))
            .unwrap();
        assert_eq!(reg.get_int(key).unwrap(), min);
        reg.set_user(key, SettingValue::Int(i128::from(max)))
            .unwrap();
        assert_eq!(reg.get_int(key).unwrap(), max);
        reg.set_user(key, SettingValue::Int(i128::from(default)))
            .unwrap();
    }
    assert!(reg.audit().is_empty());
}

#[test]
fn premiere_ingest_settings_enforce_exact_schema_numeric_bounds_and_workers() {
    let mut reg = SettingsRegistry::new();
    // Registry audit passes cleanly with zero findings on premiere_ingest.*.
    let findings = reg.audit();
    assert!(
        findings
            .iter()
            .all(|f| !f.key.starts_with("premiere_ingest.")),
        "unexpected audit findings for premiere_ingest settings: {findings:?}"
    );

    // target_bitrate and max_bitrate require 1..=u32::MAX.
    for key in [
        "premiere_ingest.target_bitrate",
        "premiere_ingest.max_bitrate",
    ] {
        assert!(
            reg.set_user(key, SettingValue::Int(0)).is_err(),
            "{key} must refuse 0"
        );
        assert!(
            reg.set_user(key, SettingValue::Int(-1)).is_err(),
            "{key} must refuse -1"
        );
        assert!(
            reg.set_user(key, SettingValue::Int(i128::from(u32::MAX) + 1))
                .is_err(),
            "{key} must refuse u32::MAX + 1"
        );
        assert!(
            reg.set_user(key, SettingValue::Int(1)).is_ok(),
            "{key} must accept 1"
        );
        assert!(
            reg.set_user(key, SettingValue::Int(i128::from(u32::MAX)))
                .is_ok(),
            "{key} must accept u32::MAX"
        );
    }

    // crf requires 0..=51.
    assert!(reg
        .set_user("premiere_ingest.crf", SettingValue::Int(-1))
        .is_err());
    assert!(reg
        .set_user("premiere_ingest.crf", SettingValue::Int(52))
        .is_err());
    assert!(reg
        .set_user("premiere_ingest.crf", SettingValue::Int(255))
        .is_err());
    assert!(reg
        .set_user("premiere_ingest.crf", SettingValue::Int(0))
        .is_ok());
    assert!(reg
        .set_user("premiere_ingest.crf", SettingValue::Int(51))
        .is_ok());

    // frame_rate accepts named preset choices and arbitrary valid positive
    // finite rational/decimal rates, rejecting only invalid rates.
    for valid_rate in ["23.976", "24", "12.5", "24000/1001", "0.5", "144", "1000"] {
        assert!(
            reg.set_user(
                "premiere_ingest.frame_rate",
                SettingValue::Text(valid_rate.into())
            )
            .is_ok(),
            "premiere_ingest.frame_rate must accept {valid_rate:?}"
        );
    }
    for bad_rate in [
        "",
        "   ",
        "0",
        "0.0",
        "-12.5",
        "-24",
        "nan",
        "inf",
        "-inf",
        "24/0",
        "0/1",
        "-24/1",
        "4294967296",
        "1/4294967296",
        "1e20",
        "1e-20",
        "twelve",
    ] {
        assert!(
            reg.set_user(
                "premiere_ingest.frame_rate",
                SettingValue::Text(bad_rate.into())
            )
            .is_err(),
            "premiere_ingest.frame_rate must refuse {bad_rate:?}"
        );
    }

    // workers accepts 0 (auto) and any positive u32 (runtime configurable, uncapped).
    assert!(reg
        .set_user("premiere_ingest.workers", SettingValue::Int(-1))
        .is_err());
    assert!(reg
        .set_user("premiere_ingest.workers", SettingValue::Int(0))
        .is_ok());
    assert!(reg
        .set_user("premiere_ingest.workers", SettingValue::Int(16))
        .is_ok());
    assert!(reg
        .set_user("premiere_ingest.workers", SettingValue::Int(64))
        .is_ok());

    // mkv_metadata_limit_bytes defaults to 64 MiB, accepts 0 (uncapped) and any
    // non-negative byte count without an artificial ceiling, and refuses negatives.
    assert_eq!(
        reg.get_int("premiere_ingest.mkv_metadata_limit_bytes")
            .unwrap(),
        crate::premiere_ingest::DEFAULT_MKV_METADATA_LIMIT_BYTES as i64
    );
    assert!(reg
        .set_user(
            "premiere_ingest.mkv_metadata_limit_bytes",
            SettingValue::Int(-1)
        )
        .is_err());
    for valid_bytes in [0i64, 1024, 128 * 1024 * 1024, i64::MAX] {
        assert!(
            reg.set_user(
                "premiere_ingest.mkv_metadata_limit_bytes",
                SettingValue::Int(i128::from(valid_bytes))
            )
            .is_ok(),
            "premiere_ingest.mkv_metadata_limit_bytes must accept {valid_bytes}"
        );
    }
}

#[test]
fn radiance_hdr_export_settings_validate_persist_and_audit_clean() {
    use std::collections::BTreeSet;

    // The dotted registry keys and the built-in operation defaults name the
    // same fields, so a saved dotted value and a saved whole-operation default
    // can never disagree about which fields exist.
    let registry_fields: BTreeSet<&str> = built_in_descriptors()
        .iter()
        .filter_map(|d| d.key.strip_prefix("radiance_hdr_export."))
        .collect();

    let (_, _, built_in_json) = settings_registry::OPERATIONS
        .iter()
        .find(|(key, _, _)| *key == "radiance_hdr_export")
        .expect("radiance_hdr_export registered in OPERATIONS");
    let built_in_map: serde_json::Map<String, Value> =
        serde_json::from_str(built_in_json).expect("valid built-in defaults JSON");
    radiance_hdr::validate_defaults(&built_in_map)
        .expect("built-in defaults pass validate_defaults");
    let built_in_keys: BTreeSet<&str> = built_in_map.keys().map(String::as_str).collect();
    assert_eq!(
        built_in_keys, registry_fields,
        "radiance_hdr_export.* registry keys must match the built-in defaults"
    );

    let mut registry = SettingsRegistry::new();

    // Every supported compression and row order is accepted by the registry.
    for choice in ["rle", "none"] {
        registry
            .set_user(
                "radiance_hdr_export.compression",
                SettingValue::Text(choice.to_owned()),
            )
            .unwrap_or_else(|e| panic!("registry must accept compression={choice:?}: {e}"));
    }
    for choice in ["top_down", "bottom_up"] {
        registry
            .set_user(
                "radiance_hdr_export.row_order",
                SettingValue::Text(choice.to_owned()),
            )
            .unwrap_or_else(|e| panic!("registry must accept row_order={choice:?}: {e}"));
    }
    for choice in ["black", "white"] {
        registry
            .set_user(
                "radiance_hdr_export.background",
                SettingValue::Text(choice.to_owned()),
            )
            .unwrap_or_else(|e| panic!("registry must accept background={choice:?}: {e}"));
    }

    // The number digits stay inside the one-to-twelve padding range and the
    // exposure stays at zero or above.
    assert!(registry
        .set_user("radiance_hdr_export.number_digits", SettingValue::Int(8))
        .is_ok());
    assert!(registry
        .set_user("radiance_hdr_export.number_digits", SettingValue::Int(0))
        .is_err());
    assert!(registry
        .set_user("radiance_hdr_export.number_digits", SettingValue::Int(13))
        .is_err());
    assert!(registry
        .set_user("radiance_hdr_export.exposure", SettingValue::Float(2.5))
        .is_ok());
    assert!(registry
        .set_user("radiance_hdr_export.exposure", SettingValue::Float(-1.0))
        .is_err());

    // Unsupported choices and out-of-range numbers are refused everywhere the
    // settings can enter.
    for bad in [
        ("radiance_hdr_export.compression", "lz4"),
        ("radiance_hdr_export.row_order", "sideways"),
        ("radiance_hdr_export.background", "grey"),
    ] {
        assert!(
            registry
                .set_user(bad.0, SettingValue::Text(bad.1.to_owned()))
                .is_err(),
            "set_user must refuse {}={:?}",
            bad.0,
            bad.1
        );
        let doc = json!({"overrides": {bad.0: bad.1}}).to_string();
        assert!(
            SettingsRegistry::from_json(&doc).is_err(),
            "from_json must refuse {}={:?}",
            bad.0,
            bad.1
        );
    }

    // Valid dotted values persist, audit cleanly, and round-trip through JSON,
    // including number_start values above u32::MAX (matching validate_defaults)
    // and the overwrite boolean switch.
    assert!(
        registry
            .set_user("radiance_hdr_export.number_start", SettingValue::Int(-1))
            .is_err(),
        "number_start must reject negative values"
    );
    let above_u32_max = i64::from(u32::MAX) + 1;
    for valid_start in [0i64, 100, above_u32_max, 5_000_000_000, i64::MAX] {
        registry
            .set_user(
                "radiance_hdr_export.number_start",
                SettingValue::Int(i128::from(valid_start)),
            )
            .unwrap_or_else(|e| {
                panic!("registry must accept radiance_hdr_export.number_start={valid_start}: {e}")
            });
    }
    assert_eq!(
        registry.get_bool("radiance_hdr_export.overwrite").unwrap(),
        false,
        "overwrite must default to false"
    );
    assert!(
        SettingsRegistry::from_json(r#"{"overrides":{"radiance_hdr_export.overwrite":"yes"}}"#)
            .is_err(),
        "overwrite must reject non-boolean values"
    );
    registry
        .set_user(
            "radiance_hdr_export.compression",
            SettingValue::Text("none".to_owned()),
        )
        .unwrap();
    registry
        .set_user(
            "radiance_hdr_export.row_order",
            SettingValue::Text("bottom_up".to_owned()),
        )
        .unwrap();
    registry
        .set_user(
            "radiance_hdr_export.name_prefix",
            SettingValue::Text("radiance".to_owned()),
        )
        .unwrap();
    registry
        .set_user(
            "radiance_hdr_export.number_start",
            SettingValue::Int(i128::from(above_u32_max)),
        )
        .unwrap();
    registry
        .set_user("radiance_hdr_export.overwrite", SettingValue::Bool(true))
        .unwrap();
    assert!(
        registry.audit().is_empty(),
        "valid dotted values must audit cleanly"
    );
    let reloaded = SettingsRegistry::from_json(&registry.to_json_string()).unwrap();
    assert_eq!(
        reloaded
            .get_text("radiance_hdr_export.compression")
            .unwrap(),
        "none"
    );
    assert_eq!(
        reloaded.get_text("radiance_hdr_export.row_order").unwrap(),
        "bottom_up"
    );
    assert_eq!(
        reloaded
            .get_text("radiance_hdr_export.name_prefix")
            .unwrap(),
        "radiance"
    );
    assert_eq!(
        reloaded
            .get_int("radiance_hdr_export.number_start")
            .unwrap(),
        above_u32_max
    );
    assert_eq!(
        reloaded.get_bool("radiance_hdr_export.overwrite").unwrap(),
        true
    );
}

#[test]
fn cineon_sequence_export_settings_validate_timeline_sources_and_orientations() {
    let mut reg = SettingsRegistry::new();
    assert_eq!(
        reg.get_text("cineon_sequence_export.text_file").unwrap(),
        ""
    );
    assert_eq!(reg.get_text("cineon_sequence_export.sources").unwrap(), "");

    reg.set_user(
        "cineon_sequence_export.text_file",
        SettingValue::Text("/media/edit.edl".into()),
    )
    .expect("text_file accepts path text");
    reg.set_user(
        "cineon_sequence_export.sources",
        SettingValue::Text(r#"{"REELA":"/media/a.mov","REELB":"/media/b.mov"}"#.into()),
    )
    .expect("sources accepts JSON object");
    reg.set_user(
        "cineon_sequence_export.sources",
        SettingValue::Text(r#"[{"reel":"REELA","path":"/media/a.mov"}]"#.into()),
    )
    .expect("sources accepts JSON array of reel rows");
    reg.set_user(
        "cineon_sequence_export.sources",
        SettingValue::Text(String::new()),
    )
    .expect("sources accepts empty string");

    for bad in [
        "not json",
        "123",
        r#"{"REELA":42}"#,
        r#"{"":"/media/a.mov"}"#,
        r#"[{"reel":"REELA"}]"#,
        r#"[{"path":"/media/a.mov"}]"#,
    ] {
        assert!(
            reg.set_user(
                "cineon_sequence_export.sources",
                SettingValue::Text(bad.into()),
            )
            .is_err(),
            "cineon_sequence_export.sources must reject {bad}"
        );
    }
}

#[test]
fn hardware_decode_settings_describe_windows_d3d11va_and_vulkan_video() {
    let reg = SettingsRegistry::new();
    let enabled = reg
        .descriptor("hardware_decode.enabled")
        .expect("hardware_decode.enabled descriptor must exist");
    assert!(
        enabled.label.contains("D3D11VA"),
        "hardware_decode.enabled description must include Windows D3D11VA: {}",
        enabled.label
    );
    assert!(
        enabled.label.contains("Vulkan Video"),
        "hardware_decode.enabled description must also include Vulkan Video: {}",
        enabled.label
    );
    let av1 = reg
        .descriptor("hardware_decode.av1_enabled")
        .expect("hardware_decode.av1_enabled descriptor must exist");
    assert!(
        av1.label.contains("D3D11VA") && av1.label.contains("Vulkan Video"),
        "hardware_decode.av1_enabled description must include both D3D11VA and Vulkan Video: {}",
        av1.label
    );
    assert!(reg.audit().is_empty());
}

#[test]
fn ad_breaks_snap_ms_is_uncapped_and_capture_ad_features_remain_opt_in() {
    let mut reg = SettingsRegistry::new();
    assert_eq!(reg.get_int("ad_breaks.snap_ms").unwrap(), 2000);
    assert_eq!(reg.get_bool("capture.auto_skip_ads").unwrap(), false);
    assert_eq!(reg.get_bool("capture.clean_copy").unwrap(), false);

    let snap_desc = reg
        .descriptors()
        .iter()
        .find(|d| d.key == "ad_breaks.snap_ms")
        .expect("ad_breaks.snap_ms descriptor");
    assert_eq!(snap_desc.rule, Rule::NonNegative);

    for accepted in [0i64, 30_000, 30_001, 45_000, 1_000_000] {
        reg.set_user("ad_breaks.snap_ms", SettingValue::Int(i128::from(accepted)))
            .unwrap_or_else(|e| panic!("ad_breaks.snap_ms must accept {accepted}: {e}"));
        assert_eq!(reg.get_int("ad_breaks.snap_ms").unwrap(), accepted);
    }
    assert!(
        reg.set_user("ad_breaks.snap_ms", SettingValue::Int(-1))
            .is_err(),
        "ad_breaks.snap_ms must reject negative values"
    );
    for key in [
        "ad_breaks.stream_chunk_bytes",
        "ad_breaks.audio_working_bytes",
    ] {
        assert_eq!(
            reg.get_int(key).unwrap(),
            0,
            "{key} default must be 0 (auto)"
        );
        let desc = reg
            .descriptors()
            .iter()
            .find(|d| d.key == key)
            .unwrap_or_else(|| panic!("{key} descriptor missing"));
        assert_eq!(desc.unit, Unit::Bytes);
        assert_eq!(desc.rule, Rule::NonNegative);
        for accepted in [
            0i64,
            65_536,
            2 * 1024 * 1024,
            16 * 1024 * 1024,
            256 * 1024 * 1024,
        ] {
            reg.set_user(key, SettingValue::Int(i128::from(accepted)))
                .unwrap_or_else(|e| panic!("{key} must accept {accepted}: {e}"));
            assert_eq!(reg.get_int(key).unwrap(), accepted);
        }
        assert!(
            reg.set_user(key, SettingValue::Int(-1)).is_err(),
            "{key} must reject negative values"
        );
    }
    assert!(reg.audit().is_empty(), "{:?}", reg.audit());
}

#[test]
fn tiff_sequence_settings_validate_bit_depth_step_resolution_and_neutral_compression() {
    let mut reg = SettingsRegistry::new();

    // Defaults must match TIFF 6.0 and the export backend.
    assert_eq!(reg.get_int("tiff_sequence.bits_per_sample").unwrap(), 8);
    assert_eq!(reg.get_int("tiff_sequence.step").unwrap(), 1);
    assert_eq!(reg.get_int("tiff_sequence.resolution_unit").unwrap(), 2);
    assert_eq!(reg.get_float("tiff_sequence.resolution_x").unwrap(), 0.0);
    assert_eq!(reg.get_float("tiff_sequence.resolution_y").unwrap(), 0.0);
    assert_eq!(reg.get_text("tiff_sequence.channel_bits").unwrap(), "");
    assert_eq!(
        reg.get_text("tiff_sequence.channel_sample_formats")
            .unwrap(),
        ""
    );

    // step = 0 and negative values must be rejected.
    for bad_step in [-1, 0] {
        assert!(
            reg.set_user("tiff_sequence.step", SettingValue::Int(bad_step))
                .is_err(),
            "tiff_sequence.step must reject {bad_step}"
        );
    }
    reg.set_user("tiff_sequence.step", SettingValue::Int(3))
        .expect("positive step accepted");

    // bits_per_sample accepts only 1, 8, 16, 32, 64 and rejects invalid widths like 2 or 10.
    for bad_bits in [0, 2, 4, 10, 12, 24, 65] {
        assert!(
            reg.set_user("tiff_sequence.bits_per_sample", SettingValue::Int(bad_bits))
                .is_err(),
            "tiff_sequence.bits_per_sample must reject {bad_bits}"
        );
    }
    for good_bits in [1, 8, 16, 32, 64] {
        reg.set_user(
            "tiff_sequence.bits_per_sample",
            SettingValue::Int(good_bits),
        )
        .unwrap_or_else(|e| panic!("bits_per_sample={good_bits} must succeed: {e}"));
    }

    // Resolution settings validate domain accurately.
    for unit in [1, 2, 3] {
        reg.set_user("tiff_sequence.resolution_unit", SettingValue::Int(unit))
            .unwrap();
    }
    for bad_unit in [0, 4, -1] {
        assert!(reg
            .set_user("tiff_sequence.resolution_unit", SettingValue::Int(bad_unit))
            .is_err());
    }
    reg.set_user("tiff_sequence.resolution_x", SettingValue::Float(300.0))
        .unwrap();
    reg.set_user("tiff_sequence.resolution_y", SettingValue::Float(200.0))
        .unwrap();
    assert!(reg
        .set_user("tiff_sequence.resolution_x", SettingValue::Float(-1.0))
        .is_err());
    assert!(reg
        .set_user("tiff_sequence.resolution_y", SettingValue::Float(f64::NAN))
        .is_err());

    // Per-channel bit widths and sample formats validate cleanly.
    reg.set_user(
        "tiff_sequence.channel_bits",
        SettingValue::Text("5,6,5".into()),
    )
    .unwrap();
    reg.set_user(
        "tiff_sequence.channel_sample_formats",
        SettingValue::Text("float,float,float,unsigned".into()),
    )
    .unwrap();
    for bad_cb in ["0,8,8", "65", "8,,8", "abc"] {
        assert!(reg
            .set_user(
                "tiff_sequence.channel_bits",
                SettingValue::Text(bad_cb.into())
            )
            .is_err());
    }
    for bad_sf in ["bogus", "unsigned,,float"] {
        assert!(reg
            .set_user(
                "tiff_sequence.channel_sample_formats",
                SettingValue::Text(bad_sf.into())
            )
            .is_err());
    }

    // Neutral compression choice (R15): deflate_legacy accepted, unknown choices refused.
    reg.set_user(
        "tiff_sequence.compression",
        SettingValue::Text("deflate_legacy".into()),
    )
    .expect("deflate_legacy accepted");
    assert!(
        reg.set_user(
            "tiff_sequence.compression",
            SettingValue::Text("unknown_codec".into())
        )
        .is_err(),
        "unknown compression choice must not be accepted"
    );
    assert_eq!(
        disc_library::tiff::Compression::labels(),
        vec!["none", "lzw", "deflate", "deflate_legacy", "packbits"]
    );
}

#[test]
fn psd_sequence_settings_validate_all_depths_color_modes_and_runtime_tuning() {
    let mut reg = SettingsRegistry::new();
    for depth in [1, 8, 16, 32] {
        reg.set_user("psd_sequence.bit_depth", SettingValue::Int(depth))
            .unwrap_or_else(|e| panic!("psd_sequence.bit_depth={depth} rejected: {e}"));
    }
    for bad_depth in [0, 4, 12, 24, 64] {
        assert!(
            reg.set_user("psd_sequence.bit_depth", SettingValue::Int(bad_depth))
                .is_err(),
            "psd_sequence.bit_depth={bad_depth} must be refused"
        );
    }
    for mode in [
        "bitmap",
        "grayscale",
        "indexed",
        "rgb",
        "cmyk",
        "multichannel",
        "duotone",
        "lab",
    ] {
        reg.set_user("psd_sequence.color_mode", SettingValue::Text(mode.into()))
            .unwrap_or_else(|e| panic!("psd_sequence.color_mode={mode} rejected: {e}"));
    }
    assert!(
        reg.set_user("psd_sequence.color_mode", SettingValue::Text("yuv".into()))
            .is_err(),
        "unknown psd_sequence.color_mode must be refused"
    );
    reg.set_user("psd_sequence.read_cache_frames", SettingValue::Int(0))
        .unwrap();
    reg.set_user("psd_sequence.read_cache_frames", SettingValue::Int(32))
        .unwrap();
    assert!(reg
        .set_user("psd_sequence.read_cache_frames", SettingValue::Int(-1))
        .is_err());
    reg.set_user("psd_sequence.queue_depth", SettingValue::Int(0))
        .unwrap();
    reg.set_user("psd_sequence.queue_depth", SettingValue::Int(16))
        .unwrap();
    assert!(reg
        .set_user("psd_sequence.queue_depth", SettingValue::Int(-1))
        .is_err());
    for codec in ["lossless", "h264"] {
        reg.set_user("psd_sequence.codec", SettingValue::Text(codec.into()))
            .unwrap_or_else(|e| panic!("psd_sequence.codec={codec} rejected: {e}"));
    }
    assert!(
        reg.set_user("psd_sequence.codec", SettingValue::Text("vp9".into()))
            .is_err(),
        "unknown psd_sequence.codec must be refused"
    );
    reg.set_user("psd_sequence.bitrate_kbps", SettingValue::Int(150))
        .unwrap();
    reg.set_user("psd_sequence.bitrate_kbps", SettingValue::Int(12000))
        .unwrap();
    assert!(reg
        .set_user("psd_sequence.bitrate_kbps", SettingValue::Int(0))
        .is_err());
    assert!(reg
        .set_user("psd_sequence.bitrate_kbps", SettingValue::Int(-5))
        .is_err());
}

/// The PNG sequence reader cache is a count, and a count the user chose
/// reaches past the signed 32-bit range without being rounded.
#[test]
fn the_png_sequence_read_cache_carries_a_count_past_the_32_bit_range() {
    let mut registry = SettingsRegistry::new();

    // The count just past the signed 32-bit range is taken as it was written.
    let past_the_signed_range = 4_294_967_296i128;
    registry
        .set_user(
            "png_sequence.read_cache_frames",
            SettingValue::Int(past_the_signed_range),
        )
        .unwrap();
    assert_eq!(
        registry.get_int("png_sequence.read_cache_frames").unwrap(),
        4_294_967_296
    );

    // The widest count the setting carries is taken whole as well.
    registry
        .set_user(
            "png_sequence.read_cache_frames",
            SettingValue::Int(i128::from(u64::MAX)),
        )
        .unwrap();
    assert_eq!(
        registry.get_u64("png_sequence.read_cache_frames").unwrap(),
        u64::MAX
    );

    // A count below zero, a count past the widest one and a value that is
    // not a count at all are each refused, and the refusal says why.
    for refused in [
        SettingValue::Int(-1),
        SettingValue::Int(i128::from(u64::MAX) + 1),
        SettingValue::Text("not a count".into()),
        SettingValue::Float(1.5),
    ] {
        let answer = registry.set_user("png_sequence.read_cache_frames", refused.clone());
        assert!(
            answer.is_err(),
            "png_sequence.read_cache_frames must refuse {refused:?}"
        );
    }

    // The value the user chose is still the one that is held.
    assert_eq!(
        registry.get_u64("png_sequence.read_cache_frames").unwrap(),
        u64::MAX
    );
}

/// The count the user chose travels the command line, the request surface
/// and the saved document without losing a digit.
#[test]
fn the_png_sequence_read_cache_count_survives_the_command_line_the_rpc_and_the_document() {
    // The command line writes the count as it was typed.
    let mut from_the_command_line = SettingsRegistry::new();
    let set = cli_dispatch(
        &[
            "--settings-set".to_owned(),
            format!("png_sequence.read_cache_frames={}", u64::MAX),
        ],
        &mut from_the_command_line,
    );
    match set {
        CliOutcome::Set(view) => {
            assert_eq!(view.value, SettingValue::Int(i128::from(u64::MAX)))
        }
        other => panic!("the command line must write the setting: {other:?}"),
    }
    assert_eq!(
        from_the_command_line
            .get_u64("png_sequence.read_cache_frames")
            .unwrap(),
        u64::MAX
    );

    // The request surface writes the count as it was sent.
    let mut from_the_request = SettingsRegistry::new();
    let request = json!({
        "method": "settings.set",
        "key": "png_sequence.read_cache_frames",
        "value": 4_294_967_296u64
    });
    let answered = rpc_dispatch(&mut from_the_request, &request.to_string());
    let parsed: Value = serde_json::from_str(&answered).unwrap();
    assert_eq!(parsed["ok"], json!(true));
    assert_eq!(
        from_the_request
            .get_int("png_sequence.read_cache_frames")
            .unwrap(),
        4_294_967_296
    );

    // The request surface reads the count back whole.
    let answered = rpc_dispatch(
        &mut from_the_request,
        r#"{"method": "settings.get", "key": "png_sequence.read_cache_frames"}"#,
    );
    let parsed: Value = serde_json::from_str(&answered).unwrap();
    assert_eq!(parsed["ok"], json!(true));
    assert_eq!(parsed["result"]["value"], json!(4_294_967_296u64));

    // The saved document carries the count and gives it back unchanged.
    let mut saved = SettingsRegistry::new();
    saved
        .set_user(
            "png_sequence.read_cache_frames",
            SettingValue::Int(i128::from(u64::MAX)),
        )
        .unwrap();
    let document = saved.to_json_string();
    assert!(
        document.contains(&u64::MAX.to_string()),
        "the document must carry the count whole: {document}"
    );
    let loaded = SettingsRegistry::from_json(&document).unwrap();
    assert_eq!(
        loaded.get_u64("png_sequence.read_cache_frames").unwrap(),
        u64::MAX
    );
}

#[test]
fn watch_state_preferences_round_trip_and_invalid_threshold_is_scoped() {
    let mut settings = SettingsRegistry::new();
    for (key, value) in [
        ("watch_state.threshold_percent", SettingValue::Float(81.25)),
        ("watch_state.auto_resume", SettingValue::Bool(false)),
        ("watch_state.checkpoint_ms", SettingValue::Int(0)),
    ] {
        settings.set_user(key, value).unwrap();
        assert_eq!(
            settings_registry::setting_category(key),
            "disc_tape_compute"
        );
    }
    assert!(settings
        .set_user("watch_state.threshold_percent", SettingValue::Float(101.0))
        .is_err());
    let restored = SettingsRegistry::from_json_value(&settings.to_json()).unwrap();
    assert_eq!(
        restored.get_float("watch_state.threshold_percent").unwrap(),
        81.25
    );
    assert!(!restored.get_bool("watch_state.auto_resume").unwrap());
    assert_eq!(restored.get_int("watch_state.checkpoint_ms").unwrap(), 0);
}

#[test]
fn teletext_subtitles_settings_keep_service_and_worker_preferences() {
    let mut registry = SettingsRegistry::new();
    let key = "teletext_subtitles";
    let defaults = registry.get_text(key).unwrap();
    let preferences = r#"{"page":777,"language":"deu","pid":258,"format":"vtt","workers":512,"resource_mode":"yolo"}"#;
    registry
        .set_user(key, SettingValue::Text(preferences.into()))
        .unwrap();
    let restored = SettingsRegistry::from_json(&registry.to_json_string()).unwrap();
    assert_eq!(restored.get_text(key).unwrap(), preferences);
    assert_eq!(SettingsRegistry::new().get_text(key).unwrap(), defaults);
}

#[test]
fn keyframe_restoration_controls_keep_their_domains_and_large_worker_counts() {
    let mut registry = SettingsRegistry::new();
    let key = "keyframe_restoration.workers";
    assert_eq!(registry.get_u64(key).unwrap(), 0);
    registry.set_user(key, SettingValue::Int(513)).unwrap();
    assert_eq!(registry.get_u64(key).unwrap(), 513);
    for (name, invalid) in [
        ("workers", SettingValue::Int(-1)),
        ("max_distance", SettingValue::Int(-1)),
        ("read_cache_frames", SettingValue::Int(1)),
        ("search_radius", SettingValue::Int(0)),
        ("window_radius", SettingValue::Int(0)),
        ("decay", SettingValue::Float(1.01)),
        ("scene_cut_threshold", SettingValue::Float(-0.1)),
        ("correction_strength", SettingValue::Float(1.01)),
        ("brightness", SettingValue::Float(-1.01)),
        ("propagation", SettingValue::Text("unknown".into())),
    ] {
        assert!(
            registry
                .set_user(&format!("keyframe_restoration.{name}"), invalid)
                .is_err(),
            "{name}"
        );
    }
    assert_eq!(registry.get_u64(key).unwrap(), 513);
    assert_eq!(
        registry
            .get_float("keyframe_restoration.correction_strength")
            .unwrap(),
        1.
    );
    for direction in ["none", "forward", "backward", "bidirectional"] {
        registry
            .set_user(
                "keyframe_restoration.propagation",
                SettingValue::Text(direction.into()),
            )
            .unwrap();
    }
}

#[test]
fn intro_credits_markers_workers_has_no_256_cap() {
    let mut registry = SettingsRegistry::new();
    let descriptor = registry
        .descriptor("intro_credits_markers.workers")
        .expect("intro_credits_markers.workers is registered");
    assert_eq!(descriptor.rule, Rule::NonNegative);
    assert_eq!(descriptor.upper_bound, UpperBound::Unbounded);

    // Explicit worker counts above 256 are accepted without clamping so YOLO
    // and high-core runs are never artificially capped.
    registry
        .set_user("intro_credits_markers.workers", SettingValue::Int(512))
        .expect("workers above 256 must be accepted");
    assert_eq!(
        registry.get_int("intro_credits_markers.workers").unwrap(),
        512
    );

    // Negative worker counts remain refused.
    assert!(
        registry
            .set_user("intro_credits_markers.workers", SettingValue::Int(-1))
            .is_err(),
        "negative worker counts must be refused"
    );
}

#[test]
fn radio_transport_timeout_setting_defaults_validates_and_round_trips() {
    let mut registry = SettingsRegistry::new();
    assert_eq!(
        registry.get_int("radio.transport_timeout_ms").unwrap(),
        15_000
    );
    assert!(registry
        .set_user("radio.transport_timeout_ms", SettingValue::Int(0))
        .is_err());
    assert!(registry
        .set_user("radio.transport_timeout_ms", SettingValue::Int(-1))
        .is_err());

    // Accepts short and arbitrarily large positive timeouts with no artificial ceiling.
    registry
        .set_user("radio.transport_timeout_ms", SettingValue::Int(250))
        .unwrap();
    assert_eq!(registry.get_int("radio.transport_timeout_ms").unwrap(), 250);
    registry
        .set_user("radio.transport_timeout_ms", SettingValue::Int(120_000))
        .unwrap();
    assert_eq!(
        registry.get_int("radio.transport_timeout_ms").unwrap(),
        120_000
    );

    // Round-trips cleanly through saved JSON and CLI/RPC dispatch.
    let saved = registry.to_json_string();
    let loaded = SettingsRegistry::from_json(&saved).unwrap();
    assert_eq!(
        loaded.get_int("radio.transport_timeout_ms").unwrap(),
        120_000
    );

    let mut via_rpc = SettingsRegistry::new();
    let answered = rpc_dispatch(
        &mut via_rpc,
        r#"{"method": "settings.set", "key": "radio.transport_timeout_ms", "value": 750}"#,
    );
    let parsed: Value = serde_json::from_str(&answered).unwrap();
    assert_eq!(parsed["ok"], json!(true));
    assert_eq!(via_rpc.get_int("radio.transport_timeout_ms").unwrap(), 750);

    // Audit remains clean and radio setting descriptions stay brand-neutral.
    assert!(registry.audit().is_empty());
    for desc in registry.descriptors() {
        if desc.key.starts_with("radio.") {
            let label = desc.label.to_ascii_lowercase();
            assert!(!label.contains("icecast"), "{}", desc.label);
            assert!(!label.contains("shoutcast"), "{}", desc.label);
        }
    }
}

#[test]
fn custom_capture_profiles_settings_and_operation_register_and_validate() {
    let mut registry = SettingsRegistry::new();

    // Operation descriptor is registered in both Standard and Professional modes.
    let op_desc = registry
        .descriptor("custom_capture_profiles")
        .expect("custom_capture_profiles operation is registered");
    assert!(op_desc.visible_modes.contains(&Mode::Standard));
    assert!(op_desc.visible_modes.contains(&Mode::Professional));

    // Active profile keys and builder defaults exist with expected defaults and categories.
    for key in [
        "capture.active_profile",
        "capture.basic_profile",
        "capture.studio_profile",
        "capture.stream_profile",
        "custom_capture_profiles.directory",
    ] {
        assert_eq!(registry.get_text(key).unwrap(), "");
        assert_eq!(settings_registry::setting_category(key), "broadcast_output");
    }
    assert_eq!(
        registry.get_text("custom_capture_profiles.default_target").unwrap(),
        "studio"
    );
    assert_eq!(
        registry.get_text("custom_capture_profiles.default_container").unwrap(),
        "mp4"
    );
    assert_eq!(
        registry.get_text("custom_capture_profiles.default_video_codec").unwrap(),
        "h264"
    );
    assert_eq!(
        registry.get_text("custom_capture_profiles.default_audio_codec").unwrap(),
        "aac"
    );
    assert_eq!(
        registry.get_text("custom_capture_profiles.default_scaling_mode").unwrap(),
        "fit"
    );
    assert_eq!(
        registry.get_text("custom_capture_profiles.default_scaling_filter").unwrap(),
        "lanczos"
    );
    assert_eq!(registry.get_text("video.scaling_mode").unwrap(), "stretch");
    assert_eq!(registry.get_int("custom_capture_profiles.batch_frames").unwrap(), 0);
    assert_eq!(registry.get_int("custom_capture_profiles.audio_packet_batch").unwrap(), 0);
    assert_eq!(
        registry
            .get_int("custom_capture_profiles.stream_connect_timeout_ms")
            .unwrap(),
        5_000
    );
    assert_eq!(
        registry
            .get_int("custom_capture_profiles.digest_buffer_bytes")
            .unwrap(),
        65_536
    );
    for key in [
        "custom_capture_profiles.batch_frames",
        "custom_capture_profiles.audio_packet_batch",
        "custom_capture_profiles.stream_connect_timeout_ms",
        "custom_capture_profiles.digest_buffer_bytes",
    ] {
        assert_eq!(settings_registry::setting_category(key), "broadcast_output");
    }

    // Valid overrides persist and round-trip through JSON, including uncapped values above 32.
    registry
        .set_user("capture.studio_profile", SettingValue::Text("Broadcast-HD".into()))
        .unwrap();
    registry
        .set_user("custom_capture_profiles.default_target", SettingValue::Text("streaming".into()))
        .unwrap();
    registry
        .set_user("custom_capture_profiles.default_container", SettingValue::Text("mkv".into()))
        .unwrap();
    registry
        .set_user("custom_capture_profiles.default_video_codec", SettingValue::Text("hevc".into()))
        .unwrap();
    registry
        .set_user("custom_capture_profiles.default_audio_codec", SettingValue::Text("flac".into()))
        .unwrap();
    registry
        .set_user("custom_capture_profiles.default_scaling_mode", SettingValue::Text("upscale".into()))
        .unwrap();
    registry
        .set_user("custom_capture_profiles.default_scaling_filter", SettingValue::Text("bicubic".into()))
        .unwrap();
    registry
        .set_user("custom_capture_profiles.batch_frames", SettingValue::Int(256))
        .unwrap();
    registry
        .set_user("custom_capture_profiles.audio_packet_batch", SettingValue::Int(512))
        .unwrap();
    registry
        .set_user(
            "custom_capture_profiles.stream_connect_timeout_ms",
            SettingValue::Int(30_000),
        )
        .unwrap();
    registry
        .set_user(
            "custom_capture_profiles.digest_buffer_bytes",
            SettingValue::Int(1_048_576),
        )
        .unwrap();
    registry
        .set_user("video.scaling_mode", SettingValue::Text("fit".into()))
        .unwrap();

    // Invalid choices and non-positive/negative operational settings are refused without disturbing stored values.
    assert!(registry
        .set_user("custom_capture_profiles.default_target", SettingValue::Text("invalid".into()))
        .is_err());
    assert!(registry
        .set_user("custom_capture_profiles.default_container", SettingValue::Text("avi".into()))
        .is_err());
    assert!(registry
        .set_user("custom_capture_profiles.default_audio_codec", SettingValue::Text("wma".into()))
        .is_err());
    assert!(registry
        .set_user("custom_capture_profiles.default_scaling_mode", SettingValue::Text("crop".into()))
        .is_err());
    assert!(registry
        .set_user("custom_capture_profiles.default_scaling_filter", SettingValue::Text("nearest".into()))
        .is_err());
    assert!(registry
        .set_user("custom_capture_profiles.batch_frames", SettingValue::Int(-1))
        .is_err());
    assert!(registry
        .set_user("custom_capture_profiles.audio_packet_batch", SettingValue::Int(-1))
        .is_err());
    assert!(registry
        .set_user("custom_capture_profiles.stream_connect_timeout_ms", SettingValue::Int(0))
        .is_err());
    assert!(registry
        .set_user("custom_capture_profiles.digest_buffer_bytes", SettingValue::Int(0))
        .is_err());
    assert!(registry
        .set_user("video.scaling_mode", SettingValue::Text("crop".into()))
        .is_err());

    let saved = registry.to_json_string();
    let loaded = SettingsRegistry::from_json(&saved).unwrap();
    assert_eq!(loaded.get_text("capture.studio_profile").unwrap(), "Broadcast-HD");
    assert_eq!(loaded.get_text("custom_capture_profiles.default_target").unwrap(), "streaming");
    assert_eq!(loaded.get_text("custom_capture_profiles.default_container").unwrap(), "mkv");
    assert_eq!(loaded.get_text("custom_capture_profiles.default_video_codec").unwrap(), "hevc");
    assert_eq!(loaded.get_text("custom_capture_profiles.default_audio_codec").unwrap(), "flac");
    assert_eq!(loaded.get_text("custom_capture_profiles.default_scaling_mode").unwrap(), "upscale");
    assert_eq!(loaded.get_text("custom_capture_profiles.default_scaling_filter").unwrap(), "bicubic");
    assert_eq!(loaded.get_int("custom_capture_profiles.batch_frames").unwrap(), 256);
    assert_eq!(loaded.get_int("custom_capture_profiles.audio_packet_batch").unwrap(), 512);
    assert_eq!(
        loaded
            .get_int("custom_capture_profiles.stream_connect_timeout_ms")
            .unwrap(),
        30_000
    );
    assert_eq!(
        loaded
            .get_int("custom_capture_profiles.digest_buffer_bytes")
            .unwrap(),
        1_048_576
    );
    assert_eq!(loaded.get_text("video.scaling_mode").unwrap(), "fit");
    assert!(registry.audit().is_empty());
}

#[test]
fn the_library_playlist_mode_setting_carries_the_four_playback_orders() {
    let mut registry = SettingsRegistry::new();

    // Every order the built-in player understands is accepted.
    for mode in ["sequential", "shuffle", "repeat_one", "repeat_all"] {
        registry
            .set_user("library_playlists.mode", SettingValue::Text(mode.into()))
            .unwrap_or_else(|e| panic!("library_playlists.mode={mode} is refused: {e}"));
        assert_eq!(registry.get_text("library_playlists.mode").unwrap(), mode);
    }

    // An order the player does not have is refused, and the last good one
    // survives the refusal.
    assert!(registry
        .set_user(
            "library_playlists.mode",
            SettingValue::Text("random".into())
        )
        .is_err());
    assert_eq!(
        registry.get_text("library_playlists.mode").unwrap(),
        "repeat_all"
    );

    // The setting round-trips through saved JSON.
    let saved = registry.to_json_string();
    let loaded = SettingsRegistry::from_json(&saved).unwrap();
    assert_eq!(
        loaded.get_text("library_playlists.mode").unwrap(),
        "repeat_all"
    );

    // The operation is described alongside the other published operations.
    assert!(settings_registry::OPERATIONS
        .iter()
        .any(|(name, _, _)| *name == "library_playlists"));
}

#[test]
fn jpeg_xl_sequence_export_overwrite_setting_defaults_false_and_round_trips() {
    let mut registry = SettingsRegistry::new();
    assert_eq!(
        registry
            .get_bool("jpeg_xl_sequence_export.overwrite")
            .expect("jpeg_xl_sequence_export.overwrite is registered"),
        false
    );
    assert_eq!(
        settings_registry::setting_category("jpeg_xl_sequence_export.overwrite"),
        "nle_color"
    );

    // Rejects non-boolean values cleanly.
    assert!(registry
        .set_user("jpeg_xl_sequence_export.overwrite", SettingValue::Int(1))
        .is_err());

    // Accepts boolean updates and round-trips through JSON, CLI, and RPC dispatch.
    registry
        .set_user(
            "jpeg_xl_sequence_export.overwrite",
            SettingValue::Bool(true),
        )
        .unwrap();
    assert!(registry
        .get_bool("jpeg_xl_sequence_export.overwrite")
        .unwrap());

    let saved = registry.to_json_string();
    let loaded = SettingsRegistry::from_json(&saved).unwrap();
    assert!(loaded
        .get_bool("jpeg_xl_sequence_export.overwrite")
        .unwrap());

    let mut via_rpc = SettingsRegistry::new();
    let answered = rpc_dispatch(
        &mut via_rpc,
        r#"{"method": "settings.set", "key": "jpeg_xl_sequence_export.overwrite", "value": true}"#,
    );
    let parsed: Value = serde_json::from_str(&answered).unwrap();
    assert_eq!(parsed["ok"], json!(true));
    assert!(via_rpc
        .get_bool("jpeg_xl_sequence_export.overwrite")
        .unwrap());

    let mut via_cli = SettingsRegistry::new();
    match cli_dispatch(
        &[
            "--settings-set".to_owned(),
            "jpeg_xl_sequence_export.overwrite=true".to_owned(),
        ],
        &mut via_cli,
    ) {
        CliOutcome::Set(view) => {
            assert_eq!(view.value, SettingValue::Bool(true));
        }
        other => panic!("expected CLI set success, got {other:?}"),
    }
    assert!(via_cli
        .get_bool("jpeg_xl_sequence_export.overwrite")
        .unwrap());
    assert!(registry.audit().is_empty());
}

#[test]
fn jpeg_xl_sequence_export_read_cache_frames_setting_defaults_zero_and_round_trips() {
    let mut registry = SettingsRegistry::new();
    assert_eq!(
        registry
            .get_int("jpeg_xl_sequence_export.read_cache_frames")
            .expect("jpeg_xl_sequence_export.read_cache_frames is registered"),
        0
    );
    assert_eq!(
        settings_registry::setting_category("jpeg_xl_sequence_export.read_cache_frames"),
        "nle_color"
    );

    // Rejects negative and non-integer values cleanly.
    assert!(registry
        .set_user(
            "jpeg_xl_sequence_export.read_cache_frames",
            SettingValue::Int(-1)
        )
        .is_err());
    assert!(registry
        .set_user(
            "jpeg_xl_sequence_export.read_cache_frames",
            SettingValue::Bool(true)
        )
        .is_err());

    // Accepts non-negative integer updates and round-trips through JSON, RPC, and CLI.
    registry
        .set_user(
            "jpeg_xl_sequence_export.read_cache_frames",
            SettingValue::Int(10),
        )
        .unwrap();
    assert_eq!(
        registry
            .get_int("jpeg_xl_sequence_export.read_cache_frames")
            .unwrap(),
        10
    );

    let saved = registry.to_json_string();
    let loaded = SettingsRegistry::from_json(&saved).unwrap();
    assert_eq!(
        loaded
            .get_int("jpeg_xl_sequence_export.read_cache_frames")
            .unwrap(),
        10
    );

    let mut via_rpc = SettingsRegistry::new();
    let answered = rpc_dispatch(
        &mut via_rpc,
        r#"{"method": "settings.set", "key": "jpeg_xl_sequence_export.read_cache_frames", "value": 12}"#,
    );
    let parsed: Value = serde_json::from_str(&answered).unwrap();
    assert_eq!(parsed["ok"], json!(true));
    assert_eq!(
        via_rpc
            .get_int("jpeg_xl_sequence_export.read_cache_frames")
            .unwrap(),
        12
    );

    let mut via_cli = SettingsRegistry::new();
    match cli_dispatch(
        &[
            "--settings-set".to_owned(),
            "jpeg_xl_sequence_export.read_cache_frames=8".to_owned(),
        ],
        &mut via_cli,
    ) {
        CliOutcome::Set(view) => {
            assert_eq!(view.value, SettingValue::Int(8));
        }
        other => panic!("expected CLI set success, got {other:?}"),
    }
    assert_eq!(
        via_cli
            .get_int("jpeg_xl_sequence_export.read_cache_frames")
            .unwrap(),
        8
    );
    assert!(registry.audit().is_empty());
}

#[test]
fn audio_visualization_fft_size_respects_memory_budget_and_yolo_uncapped() {
    let mut registry = SettingsRegistry::new();

    // No fixed 65,536 ceiling: 131,072 is accepted under ordinary host RAM.
    registry
        .set_user("audio_visualization.fft_size", SettingValue::Int(131_072))
        .expect("131072-point FFT should be accepted without a fixed 65536 ceiling");
    assert_eq!(
        registry.get_int("audio_visualization.fft_size").unwrap(),
        131_072
    );

    // Non-power-of-two and below-64 values remain refused.
    assert!(registry
        .set_user("audio_visualization.fft_size", SettingValue::Int(100_000))
        .is_err());
    assert!(registry
        .set_user("audio_visualization.fft_size", SettingValue::Int(32))
        .is_err());

    // Under a tight 2 MiB Standard ceiling, 131,072 (~3.67 MiB) is refused
    // because it exceeds the active Standard budget.
    registry
        .set_user("audio_visualization.fft_size", SettingValue::Int(2048))
        .unwrap();
    registry
        .set_user(
            "memory_budget.ceiling_bytes",
            SettingValue::Int(2 * 1024 * 1024),
        )
        .unwrap();
    let refused = registry
        .set_user("audio_visualization.fft_size", SettingValue::Int(131_072))
        .expect_err("over-budget FFT size must be refused in Standard mode");
    assert!(
        refused.to_string().contains("Standard"),
        "refusal should name Standard budget: {refused}"
    );

    // Switching to YOLO lifts software memory budget caps.
    registry
        .set_user("memory_budget.mode", SettingValue::Text("yolo".into()))
        .unwrap();
    registry
        .set_user("audio_visualization.fft_size", SettingValue::Int(131_072))
        .expect("YOLO mode lifts software FFT memory cap");
    assert_eq!(
        registry.get_int("audio_visualization.fft_size").unwrap(),
        131_072
    );

    // Profile, H.264 rate control, multi-track, and worker settings are registered.
    for (key, value) in [
        (
            "audio_visualization.rdd36_profile",
            SettingValue::Text("4444".into()),
        ),
        (
            "audio_visualization.h264_rate_control",
            SettingValue::Text("cqp".into()),
        ),
        ("audio_visualization.h264_crf", SettingValue::Int(14)),
        (
            "audio_visualization.h264_bitrate_kbps",
            SettingValue::Int(6000),
        ),
        (
            "audio_visualization.audio_track_mode",
            SettingValue::Text("mix".into()),
        ),
        ("audio_visualization.audio_track", SettingValue::Int(2)),
        ("audio_visualization.workers", SettingValue::Int(16)),
    ] {
        registry
            .set_user(key, value)
            .unwrap_or_else(|e| panic!("failed setting {key}: {e}"));
    }
}

#[test]
fn sgi_rgb_sequence_frame_digits_has_no_artificial_cap_of_twelve() {
    let mut registry = SettingsRegistry::new();

    // Values wider than 12 up to u32::MAX are accepted cleanly.
    for valid in [1i64, 13, 24, i64::from(u32::MAX)] {
        registry
            .set_user(
                "sgi_rgb_sequence.frame_digits",
                SettingValue::Int(i128::from(valid)),
            )
            .unwrap_or_else(|e| panic!("frame_digits={valid} must be accepted: {e}"));
        assert_eq!(
            registry.get_int("sgi_rgb_sequence.frame_digits").unwrap(),
            valid
        );
    }

    // Zero, negative, and out-of-range (> u32::MAX) values are rejected.
    for invalid in [
        0i128,
        -1,
        i128::from(u32::MAX) + 1,
        i128::from(u32::MAX) + 2,
    ] {
        assert!(
            registry
                .set_user("sgi_rgb_sequence.frame_digits", SettingValue::Int(invalid))
                .is_err(),
            "frame_digits={invalid} must be rejected"
        );
    }

    // Descriptor upper bound reflects the 32-bit unsigned count, never an artificial cap of 12.
    let desc = built_in_descriptors()
        .into_iter()
        .find(|d| d.key == "sgi_rgb_sequence.frame_digits")
        .expect("sgi_rgb_sequence.frame_digits descriptor exists");
    assert_eq!(
        desc.upper_bound,
        UpperBound::PhysicalMaximum {
            value: SettingValue::Int(i128::from(u32::MAX)),
            quantity: "a 32-bit unsigned count",
        }
    );
}

#[test]
fn media_metadata_refresh_fields_and_sort_round_trip() {
    let mut reg = SettingsRegistry::new();
    assert_eq!(
        reg.get_text("library.search.refresh").unwrap(),
        "incremental"
    );
    assert_eq!(reg.get_text("library.search.fields").unwrap(), "");
    for field in ["artist", "album", "bitrate", "track"] {
        reg.set_user(
            "library.search.default_sort",
            SettingValue::Text(field.into()),
        )
        .unwrap();
    }
    reg.set_user(
        "library.search.refresh",
        SettingValue::Text("always".into()),
    )
    .unwrap();
    reg.set_user(
        "library.search.fields",
        SettingValue::Text("streams,cover_art".into()),
    )
    .unwrap();
    assert!(reg
        .set_user("library.search.refresh", SettingValue::Text("never".into()))
        .is_err());
    let loaded = SettingsRegistry::from_json(&reg.to_json_string()).unwrap();
    assert_eq!(loaded.get_text("library.search.refresh").unwrap(), "always");
    assert_eq!(
        loaded.get_text("library.search.fields").unwrap(),
        "streams,cover_art"
    );
    assert_eq!(
        loaded.get_text("library.search.default_sort").unwrap(),
        "track"
    );
}

#[test]
fn media_version_grouping_preferences_round_trip_without_library_selections() {
    let mut reg = SettingsRegistry::new();
    let key = "media_version_grouping";
    let defaults: Value = serde_json::from_str(&reg.get_text(key).unwrap()).unwrap();
    assert_eq!(defaults["workers"], 0);
    assert_eq!(defaults["recursive"], true);
    assert!(defaults.get("members").is_none());
    assert!(defaults.get("root").is_none());
    let options = json!({
        "workers": 137,
        "recursive": false,
        "samples": 21,
        "tolerance_ms": 0,
        "similarity_percent": 92.25,
        "tagged_percent": 85.5
    });
    reg.set_user(key, SettingValue::Text(options.to_string())).unwrap();
    let loaded = SettingsRegistry::from_json(&reg.to_json_string()).unwrap();
    let saved: Value = serde_json::from_str(&loaded.get_text(key).unwrap()).unwrap();
    assert_eq!(saved, options);
}

#[test]
fn library_tag_naming_preferences_round_trip_without_the_library_folder() {
    let mut reg = SettingsRegistry::new();
    let key = "library_tag_naming";
    let defaults: Value = serde_json::from_str(&reg.get_text(key).unwrap()).unwrap();
    assert_eq!(defaults["rules"], json!([]));
    assert_eq!(defaults["folders"], "keep");
    assert_eq!(defaults["collision"], "rename");
    assert_eq!(defaults["case"], "as_is");
    assert_eq!(defaults["separator"], " - ");
    assert_eq!(defaults["recursive"], true);
    assert_eq!(defaults["workers"], 0);
    // The library folder and the preset name belong to a request, so a saved
    // preference never carries either of them.
    assert!(defaults.get("root").is_none());
    assert!(defaults.get("preset").is_none());

    let options = json!({
        "rules":["movie_title_year_dash","series_show_season_episode"],
        "folders":"rule",
        "collision":"skip",
        "case":"upper",
        "separator":" _ ",
        "recursive":false,
        "workers":4,
        "template":"{title}",
        "folder_template":"{title} ({year})"
    });
    reg.set_user(key, SettingValue::Text(options.to_string())).unwrap();
    let loaded = SettingsRegistry::from_json(&reg.to_json_string()).unwrap();
    let saved: Value = serde_json::from_str(&loaded.get_text(key).unwrap()).unwrap();
    assert_eq!(saved, options);
}

#[test]
fn portable_device_transfer_preferences_round_trip_without_selections() {
    let mut reg = SettingsRegistry::new();
    let key = "portable_device_transfer";
    let defaults: Value = serde_json::from_str(&reg.get_text(key).unwrap()).unwrap();
    assert_eq!(defaults["format"], "source");
    assert_eq!(defaults["collision"], "rename");
    assert_eq!(defaults["verify"], true);
    assert!(defaults.get("items").is_none());
    assert!(defaults.get("destination").is_none());
    let options = json!({
        "format": "mp4",
        "height": 720,
        "folder_template": "{show}/{title}",
        "file_template": "{title}",
        "include_subtitles": false,
        "include_artwork": true,
        "collision": "fail",
        "verify": false,
        "workers": 3,
        "reserve_bytes": 1024
    });
    reg.set_user(key, SettingValue::Text(options.to_string())).unwrap();
    let loaded = SettingsRegistry::from_json(&reg.to_json_string()).unwrap();
    let saved: Value = serde_json::from_str(&loaded.get_text(key).unwrap()).unwrap();
    assert_eq!(saved, options);
}

#[test]
fn audio_stereo_widening_settings_retain_band_gains_and_requested_workers() {
    let key = "audio_stereo_widening";
    let mut registry = SettingsRegistry::new();
    let mut settings: Value = serde_json::from_str(&registry.get_text(key).unwrap()).unwrap();
    assert_eq!(settings["workers"], 0);
    assert!(settings["low_crossover_hz"].as_f64() < settings["high_crossover_hz"].as_f64());
    settings["low_width"] = json!(0.5);
    settings["mid_width"] = json!(1.375);
    settings["high_width"] = json!(2.125);
    settings["bass_mono_hz"] = json!(103.75);
    settings["resource_mode"] = json!("yolo");
    settings["workers"] = json!(513);
    registry.set_user(key, SettingValue::Text(settings.to_string())).unwrap();
    let loaded = SettingsRegistry::from_json(&registry.to_json_string()).unwrap();
    let saved: Value = serde_json::from_str(&loaded.get_text(key).unwrap()).unwrap();
    assert_eq!(settings, saved);
}

#[test]
fn composition_outputs_registers_one_operation_over_the_saved_show() {
    let key = "composition_outputs";
    let registry = SettingsRegistry::new();
    let defaults: Value = serde_json::from_str(&registry.get_text(key).unwrap()).unwrap();
    assert_eq!(defaults, json!({}), "the composition show starts out empty");
    let entry = settings_registry::OPERATIONS
        .iter()
        .find(|operation| operation.0 == key)
        .unwrap_or_else(|| panic!("the {key} operation is registered"));
    assert_eq!(entry.2, "{}", "the registered defaults are not the empty show");
    for action in [
        "status",
        "list",
        "add",
        "remove",
        "rename",
        "enable",
        "disable",
        "bind",
        "unbind",
        "budget",
        "start",
        "stop",
        "restart",
        "check",
    ] {
        assert!(
            entry.1.contains(action),
            "the {key} description does not name {action}: {}",
            entry.1
        );
    }
    assert_eq!(
        settings_registry::setting_category(key),
        "broadcast_output",
        "the {key} operation is not filed with the outputs"
    );
}

#[test]
fn library_search_settings_validate_the_default_sort_and_saved_path() {
    let mut reg = SettingsRegistry::new();

    // The built-in defaults hold the catalog's own order and the product data
    // folder, so a fresh install searches by title and stores saved searches
    // beside the rest of the library state.
    assert_eq!(
        reg.get_text("library.search.default_sort").unwrap(),
        "title"
    );
    assert_eq!(reg.get_text("library.search.saved_path").unwrap(), "");

    // The default sort is a closed choice over the indexable fields; every
    // field the search engine knows is accepted and anything else is refused.
    for field in [
        "title",
        "year",
        "size",
        "duration",
        "path",
        "modified",
        "format",
        "resolution",
        "genre",
        "collection",
    ] {
        reg.set_user(
            "library.search.default_sort",
            SettingValue::Text(field.into()),
        )
        .unwrap_or_else(|e| panic!("library.search.default_sort={field} must be accepted: {e}"));
        assert_eq!(reg.get_text("library.search.default_sort").unwrap(), field);
    }
    for bad in ["bogus", "sideways", "TITLE", "year asc", ""] {
        assert!(
            reg.set_user(
                "library.search.default_sort",
                SettingValue::Text(bad.into()),
            )
            .is_err(),
            "library.search.default_sort must reject {bad:?}"
        );
    }
    // A non-text value never reaches the choice rule.
    assert!(
        reg.set_user("library.search.default_sort", SettingValue::Int(7))
            .is_err(),
        "library.search.default_sort must reject a whole number"
    );

    // The saved path is free text: a folder, a full .json file, or empty to
    // fall back to the product data folder.
    reg.set_user(
        "library.search.saved_path",
        SettingValue::Text("/media/library/saved-searches".into()),
    )
    .expect("a folder path is accepted");
    assert_eq!(
        reg.get_text("library.search.saved_path").unwrap(),
        "/media/library/saved-searches"
    );
    reg.set_user(
        "library.search.saved_path",
        SettingValue::Text("/tmp/custom.json".into()),
    )
    .expect("a .json file path is accepted");
    reg.set_user(
        "library.search.saved_path",
        SettingValue::Text(String::new()),
    )
    .expect("empty falls back to the default folder");
    assert_eq!(reg.get_text("library.search.saved_path").unwrap(), "");
    assert!(
        reg.set_user("library.search.saved_path", SettingValue::Bool(true))
            .is_err(),
        "library.search.saved_path must reject a boolean"
    );

    // Both custom values survive a save and reload untouched, and a persisted
    // document carrying an unknown sort field is refused on load.
    reg.set_user(
        "library.search.default_sort",
        SettingValue::Text("year".into()),
    )
    .unwrap();
    reg.set_user(
        "library.search.saved_path",
        SettingValue::Text("/media/library/saved".into()),
    )
    .unwrap();
    assert!(
        reg.audit().is_empty(),
        "valid library search values audit cleanly"
    );
    let reloaded = SettingsRegistry::from_json(&reg.to_json_string()).unwrap();
    assert_eq!(
        reloaded.get_text("library.search.default_sort").unwrap(),
        "year"
    );
    assert_eq!(
        reloaded.get_text("library.search.saved_path").unwrap(),
        "/media/library/saved"
    );
    assert!(
        SettingsRegistry::from_json(r#"{"overrides":{"library.search.default_sort":"sideways"}}"#)
            .is_err(),
        "a persisted document must refuse an unknown default sort"
    );

    // The parallel container-probe worker setting defaults to 0 (automatic
    // multicore topology), accepts any non-negative worker count without an
    // artificial upper cap, and refuses negative or non-integer values.
    assert_eq!(reg.get_int("library.search.workers").unwrap(), 0);
    for count in [0i64, 1, 8, 64, 1024] {
        reg.set_user(
            "library.search.workers",
            SettingValue::Int(i128::from(count)),
        )
        .unwrap_or_else(|e| panic!("library.search.workers={count} must be accepted: {e}"));
        assert_eq!(reg.get_int("library.search.workers").unwrap(), count);
    }
    assert!(reg
        .set_user("library.search.workers", SettingValue::Int(-1))
        .is_err());
    assert!(reg
        .set_user("library.search.workers", SettingValue::Text("4".into()))
        .is_err());
    let reloaded_workers = SettingsRegistry::from_json(&reg.to_json_string()).unwrap();
    assert_eq!(
        reloaded_workers.get_int("library.search.workers").unwrap(),
        1024
    );
}

#[test]
fn audio_fingerprint_track_selection_round_trips_and_rejects_invalid_positions() {
    let mut registry = SettingsRegistry::new();
    let key = "audio_fingerprint.audio_track";
    assert_eq!(registry.get_text(key).unwrap(), "primary");
    for selection in ["2", "all", "primary", "1234"] {
        registry
            .set_user(key, SettingValue::Text(selection.into()))
            .unwrap();
        let saved = SettingsRegistry::from_json(&registry.to_json_string()).unwrap();
        assert_eq!(saved.get_text(key).unwrap(), selection);
        assert!(saved.audit().is_empty());
    }
    for bad in [
        "",
        "0",
        "-1",
        "1.5",
        "1,2",
        "second",
        "18446744073709551616",
    ] {
        assert!(
            registry
                .set_user(key, SettingValue::Text(bad.into()))
                .is_err(),
            "{bad}"
        );
    }
    assert_eq!(registry.get_text(key).unwrap(), "1234");
}

#[test]
fn audio_fingerprint_operational_parameters_register_validate_and_audit_cleanly() {
    let mut reg = SettingsRegistry::new();

    // Every newly exposed peak-selection, hashing, and alignment parameter is
    // registered with its exact documented built-in default.
    assert_eq!(
        reg.get_float("audio_fingerprint.min_freq_hz").unwrap(),
        70.0
    );
    assert_eq!(
        reg.get_float("audio_fingerprint.max_freq_fraction")
            .unwrap(),
        0.92
    );
    assert_eq!(
        reg.get_float("audio_fingerprint.relative_floor").unwrap(),
        0.30
    );
    assert_eq!(
        reg.get_float("audio_fingerprint.frame_dynamic_floor")
            .unwrap(),
        0.001
    );
    assert_eq!(reg.get_int("audio_fingerprint.peak_neighbours").unwrap(), 2);
    assert_eq!(
        reg.get_int("audio_fingerprint.floor_window_bins").unwrap(),
        16
    );
    assert_eq!(
        reg.get_text("audio_fingerprint.pair_frame_distances")
            .unwrap(),
        "1,2,4"
    );
    assert_eq!(
        reg.get_int("audio_fingerprint.max_pair_frame_distance")
            .unwrap(),
        4
    );
    assert_eq!(
        reg.get_int("audio_fingerprint.frequency_bins_per_bucket")
            .unwrap(),
        32
    );
    assert_eq!(reg.get_float("audio_fingerprint.hash_dt_hz").unwrap(), 16.0);
    assert_eq!(reg.get_float("audio_fingerprint.offset_hz").unwrap(), 64.0);

    // Valid overrides are accepted across all 11 settings.
    reg.set_user("audio_fingerprint.min_freq_hz", SettingValue::Float(100.0))
        .unwrap();
    reg.set_user(
        "audio_fingerprint.max_freq_fraction",
        SettingValue::Float(0.8),
    )
    .unwrap();
    reg.set_user(
        "audio_fingerprint.relative_floor",
        SettingValue::Float(0.45),
    )
    .unwrap();
    reg.set_user(
        "audio_fingerprint.frame_dynamic_floor",
        SettingValue::Float(0.0),
    )
    .unwrap();
    reg.set_user("audio_fingerprint.peak_neighbours", SettingValue::Int(3))
        .unwrap();
    reg.set_user("audio_fingerprint.floor_window_bins", SettingValue::Int(24))
        .unwrap();
    reg.set_user(
        "audio_fingerprint.pair_frame_distances",
        SettingValue::Text("1, 3, 6".into()),
    )
    .unwrap();
    reg.set_user(
        "audio_fingerprint.max_pair_frame_distance",
        SettingValue::Int(0),
    )
    .unwrap();
    reg.set_user(
        "audio_fingerprint.frequency_bins_per_bucket",
        SettingValue::Int(16),
    )
    .unwrap();
    reg.set_user("audio_fingerprint.hash_dt_hz", SettingValue::Float(32.0))
        .unwrap();
    reg.set_user("audio_fingerprint.offset_hz", SettingValue::Float(128.0))
        .unwrap();

    assert!(
        reg.audit().is_empty(),
        "valid audio_fingerprint settings audit cleanly"
    );

    // Persistence round-trip preserves all 11 overrides.
    let reloaded = SettingsRegistry::from_json(&reg.to_json_string()).unwrap();
    assert_eq!(
        reloaded.get_float("audio_fingerprint.min_freq_hz").unwrap(),
        100.0
    );
    assert_eq!(
        reloaded
            .get_float("audio_fingerprint.max_freq_fraction")
            .unwrap(),
        0.8
    );
    assert_eq!(
        reloaded
            .get_text("audio_fingerprint.pair_frame_distances")
            .unwrap(),
        "1, 3, 6"
    );
    assert_eq!(
        reloaded
            .get_int("audio_fingerprint.max_pair_frame_distance")
            .unwrap(),
        0
    );
    assert_eq!(
        reloaded
            .get_int("audio_fingerprint.frequency_bins_per_bucket")
            .unwrap(),
        16
    );
    assert_eq!(
        reloaded.get_float("audio_fingerprint.hash_dt_hz").unwrap(),
        32.0
    );
    assert_eq!(
        reloaded.get_float("audio_fingerprint.offset_hz").unwrap(),
        128.0
    );

    // Invalid values are refused by every setting's rule.
    for (key, bad) in [
        ("audio_fingerprint.min_freq_hz", SettingValue::Float(-1.0)),
        (
            "audio_fingerprint.max_freq_fraction",
            SettingValue::Float(0.0),
        ),
        (
            "audio_fingerprint.max_freq_fraction",
            SettingValue::Float(1.1),
        ),
        (
            "audio_fingerprint.relative_floor",
            SettingValue::Float(-0.5),
        ),
        (
            "audio_fingerprint.frame_dynamic_floor",
            SettingValue::Float(-0.1),
        ),
        (
            "audio_fingerprint.frame_dynamic_floor",
            SettingValue::Float(1.1),
        ),
        ("audio_fingerprint.peak_neighbours", SettingValue::Int(0)),
        ("audio_fingerprint.floor_window_bins", SettingValue::Int(0)),
        (
            "audio_fingerprint.pair_frame_distances",
            SettingValue::Text(String::new()),
        ),
        (
            "audio_fingerprint.pair_frame_distances",
            SettingValue::Text("0,2".into()),
        ),
        (
            "audio_fingerprint.pair_frame_distances",
            SettingValue::Text("1,abc".into()),
        ),
        (
            "audio_fingerprint.max_pair_frame_distance",
            SettingValue::Int(-1),
        ),
        (
            "audio_fingerprint.frequency_bins_per_bucket",
            SettingValue::Int(0),
        ),
        ("audio_fingerprint.hash_dt_hz", SettingValue::Float(0.0)),
        ("audio_fingerprint.offset_hz", SettingValue::Float(-4.0)),
    ] {
        assert!(
            reg.set_user(key, bad.clone()).is_err(),
            "{key}={bad:?} must be refused"
        );
    }
}

#[test]
fn frame_interpolation_crf_and_audio_bit_depth_share_engine_validation() {
    let mut registry = SettingsRegistry::new();
    assert!(registry.audit().is_empty());

    // CRF must stay within 0.0..=51.0 across direct API, CLI, and RPC.
    for valid in [0.0, 18.5, 51.0] {
        registry
            .set_user("frame_interpolation.crf", SettingValue::Float(valid))
            .unwrap();
        assert_eq!(
            registry.get_float("frame_interpolation.crf").unwrap(),
            valid
        );
    }
    for invalid in [-0.1, -1.0, 51.1, 52.0, 100.0] {
        assert!(
            registry
                .set_user("frame_interpolation.crf", SettingValue::Float(invalid))
                .is_err(),
            "crf {invalid} must be rejected"
        );
    }
    assert!(matches!(
        cli_dispatch(
            &[
                "--settings-set".to_owned(),
                "frame_interpolation.crf=52".to_owned(),
            ],
            &mut registry
        ),
        CliOutcome::Failed(_)
    ));
    assert_eq!(registry.get_float("frame_interpolation.crf").unwrap(), 51.0);

    // audio_bit_depth accepts auto, 0, 16, 24 and rejects unsupported depths.
    assert_eq!(
        registry
            .get_text("frame_interpolation.audio_bit_depth")
            .unwrap(),
        "auto"
    );
    for valid in ["auto", "0", "16", "24"] {
        registry
            .set_user(
                "frame_interpolation.audio_bit_depth",
                SettingValue::Text(valid.to_owned()),
            )
            .unwrap();
        assert_eq!(
            registry
                .get_text("frame_interpolation.audio_bit_depth")
                .unwrap(),
            valid
        );
    }
    for invalid in ["8", "32", "-1", "bogus", ""] {
        assert!(
            registry
                .set_user(
                    "frame_interpolation.audio_bit_depth",
                    SettingValue::Text(invalid.to_owned()),
                )
                .is_err(),
            "audio_bit_depth {invalid:?} must be rejected"
        );
    }
    assert!(matches!(
        cli_dispatch(
            &[
                "--settings-set".to_owned(),
                "frame_interpolation.audio_bit_depth=8".to_owned(),
            ],
            &mut registry
        ),
        CliOutcome::Failed(_)
    ));
    assert_eq!(
        registry
            .get_text("frame_interpolation.audio_bit_depth")
            .unwrap(),
        "24"
    );

    // Integer JSON values (0, 16, 24) stay compatible on RPC and persisted documents,
    // while invalid integers like 8 are rejected.
    let ok_rpc: Value = serde_json::from_str(&rpc_dispatch(
        &mut registry,
        r#"{"method":"settings.set","key":"frame_interpolation.audio_bit_depth","value":16}"#,
    ))
    .unwrap();
    assert_eq!(ok_rpc["ok"], json!(true));
    assert_eq!(
        registry
            .get_text("frame_interpolation.audio_bit_depth")
            .unwrap(),
        "16"
    );
    let bad_rpc: Value = serde_json::from_str(&rpc_dispatch(
        &mut registry,
        r#"{"method":"settings.set","key":"frame_interpolation.audio_bit_depth","value":8}"#,
    ))
    .unwrap();
    assert_eq!(bad_rpc["ok"], json!(false));

    let legacy_doc =
        r#"{"mode":"standard","overrides":{"frame_interpolation.audio_bit_depth":24}}"#;
    let loaded = SettingsRegistry::from_json(legacy_doc).unwrap();
    assert_eq!(
        loaded
            .get_text("frame_interpolation.audio_bit_depth")
            .unwrap(),
        "24"
    );
    let bad_doc = r#"{"mode":"standard","overrides":{"frame_interpolation.audio_bit_depth":8}}"#;
    assert!(SettingsRegistry::from_json(bad_doc).is_err());
}

#[test]
fn min_int_and_bounded_float_rules_both_enforce_their_bounds() {
    let mut registry = SettingsRegistry::new();

    // Master's Rule::MinInt enforces lower floors without artificial upper ceilings.
    let repeat_desc = registry
        .descriptors()
        .iter()
        .find(|d| d.key == "ad_breaks.repeat_ms")
        .expect("ad_breaks.repeat_ms descriptor");
    assert_eq!(repeat_desc.rule, Rule::MinInt { min: 500 });
    for accepted in [500i64, 2500, 60_000, 3_600_000] {
        registry
            .set_user(
                "ad_breaks.repeat_ms",
                SettingValue::Int(i128::from(accepted)),
            )
            .unwrap_or_else(|e| panic!("ad_breaks.repeat_ms must accept {accepted}: {e}"));
        assert_eq!(registry.get_int("ad_breaks.repeat_ms").unwrap(), accepted);
    }
    assert!(
        registry
            .set_user("ad_breaks.repeat_ms", SettingValue::Int(499))
            .is_err(),
        "ad_breaks.repeat_ms must reject values below its MinInt floor"
    );

    // Lane's Rule::BoundedFloat enforces finite bounds on codec CRF.
    let crf_desc = registry
        .descriptors()
        .iter()
        .find(|d| d.key == "frame_interpolation.crf")
        .expect("frame_interpolation.crf descriptor");
    assert_eq!(
        crf_desc.rule,
        Rule::BoundedFloat {
            min: frame_interpolation::MIN_CRF,
            max: frame_interpolation::MAX_CRF,
        }
    );
    for accepted in [0.0, 18.0, 51.0] {
        registry
            .set_user("frame_interpolation.crf", SettingValue::Float(accepted))
            .unwrap_or_else(|e| panic!("frame_interpolation.crf must accept {accepted}: {e}"));
        assert_eq!(
            registry.get_float("frame_interpolation.crf").unwrap(),
            accepted
        );
    }
    for rejected in [-0.1, 51.1, f64::NAN, f64::INFINITY] {
        assert!(
            registry
                .set_user("frame_interpolation.crf", SettingValue::Float(rejected))
                .is_err(),
            "frame_interpolation.crf must reject {rejected}"
        );
    }
}

#[test]
fn post_save_verification_tolerances_samples_and_workers_are_uncapped() {
    let mut registry = SettingsRegistry::new();

    for (key, rule, large_value, rejected) in [
        ("post_save_verification.runtime_tolerance_ms", Rule::NonNegative, 10_000_000i64, -1i64),
        ("post_save_verification.chapter_tolerance", Rule::NonNegative, 5_000i64, -1i64),
        ("post_save_verification.timing_tolerance_ms", Rule::NonNegative, 300_000i64, -1i64),
        ("post_save_verification.quality_samples", Rule::MinInt { min: 1 }, 1_000i64, 0i64),
        ("post_save_verification.workers", Rule::NonNegative, 4_096i64, -1i64),
    ] {
        let desc = registry
            .descriptors()
            .iter()
            .find(|d| d.key == key)
            .unwrap_or_else(|| panic!("{key} descriptor must exist"));
        assert_eq!(desc.rule, rule, "{key} must not carry a fixed upper ceiling");

        registry
            .set_user(key, SettingValue::Int(i128::from(large_value)))
            .unwrap_or_else(|e| panic!("{key} must accept {large_value}: {e}"));
        assert_eq!(registry.get_int(key).unwrap(), large_value);

        assert!(
            registry
                .set_user(key, SettingValue::Int(i128::from(rejected)))
                .is_err(),
            "{key} must still reject {rejected}"
        );
    }
}

#[test]
fn pcx_sequence_manifest_write_buffer_bytes_is_wide_persisted_and_validated() {
    let mut registry = SettingsRegistry::new();
    let desc = registry
        .descriptors()
        .iter()
        .find(|d| d.key == "pcx_sequence.manifest_write_buffer_bytes")
        .expect("pcx_sequence.manifest_write_buffer_bytes descriptor");
    assert_eq!(desc.rule, Rule::NonNegativeU64);
    assert_eq!(
        registry
            .get_u64("pcx_sequence.manifest_write_buffer_bytes")
            .unwrap(),
        0
    );

    for accepted in [0u64, 4096, 131_072, 4_294_967_296, u64::MAX] {
        registry
            .set_user(
                "pcx_sequence.manifest_write_buffer_bytes",
                SettingValue::Int(i128::from(accepted)),
            )
            .unwrap_or_else(|e| {
                panic!("pcx_sequence.manifest_write_buffer_bytes must accept {accepted}: {e}")
            });
        assert_eq!(
            registry
                .get_u64("pcx_sequence.manifest_write_buffer_bytes")
                .unwrap(),
            accepted
        );
    }

    for rejected in [
        SettingValue::Int(-1),
        SettingValue::Text("65536".into()),
        SettingValue::Float(4096.5),
    ] {
        assert!(
            registry
                .set_user("pcx_sequence.manifest_write_buffer_bytes", rejected.clone())
                .is_err(),
            "pcx_sequence.manifest_write_buffer_bytes must reject {rejected:?}"
        );
    }
    assert_eq!(
        registry
            .get_u64("pcx_sequence.manifest_write_buffer_bytes")
            .unwrap(),
        u64::MAX
    );

    // JSON round-trip preserves u64::MAX cleanly.
    let doc = registry.to_json_string();
    let loaded = SettingsRegistry::from_json(&doc).unwrap();
    assert_eq!(
        loaded
            .get_u64("pcx_sequence.manifest_write_buffer_bytes")
            .unwrap(),
        u64::MAX
    );

    // CLI and RPC dispatch accept wide non-negative values.
    let mut cli_reg = SettingsRegistry::new();
    let outcome = cli_dispatch(
        &[
            "--settings-set".to_owned(),
            "pcx_sequence.manifest_write_buffer_bytes=262144".to_owned(),
        ],
        &mut cli_reg,
    );
    match outcome {
        CliOutcome::Set(view) => assert_eq!(view.value, SettingValue::Int(262_144)),
        other => panic!("CLI must set pcx_sequence.manifest_write_buffer_bytes: {other:?}"),
    }

    let mut rpc_reg = SettingsRegistry::new();
    let answered = rpc_dispatch(
        &mut rpc_reg,
        &json!({
            "method": "settings.set",
            "key": "pcx_sequence.manifest_write_buffer_bytes",
            "value": 131_072u64
        })
        .to_string(),
    );
    let parsed: Value = serde_json::from_str(&answered).unwrap();
    assert_eq!(parsed["ok"], json!(true));
    assert_eq!(
        rpc_reg
            .get_u64("pcx_sequence.manifest_write_buffer_bytes")
            .unwrap(),
        131_072
    );
}

#[test]
fn audio_tremolo_preferences_survive_reload_without_request_fields() {
    let mut registry = SettingsRegistry::new();
    let key = "audio_tremolo";
    let mut prefs: Value = serde_json::from_str(&registry.get_text(key).unwrap()).unwrap();
    assert_eq!(prefs["mode"], "tremolo");
    assert_eq!(prefs["workers"], 0);
    prefs["mode"] = json!("auto_pan");
    prefs["waveform"] = json!("smoothed_square");
    prefs["phase_deg"] = json!(-450.5);
    prefs["workers"] = json!(100_000);
    prefs["resource_mode"] = json!("yolo");
    let value = SettingValue::Text(prefs.to_string());
    registry.set_user(key, value.clone()).unwrap();
    let mut loaded = SettingsRegistry::from_json(&registry.to_json_string()).unwrap();
    assert_eq!(loaded.get(key).unwrap(), value);
    for invalid in [
        json!({"output":"previous.wav"}),
        json!({"overwrite":true}),
        json!({"track":1}),
        json!({"workers":-1}),
        json!({"mix":2}),
        json!({"square_smoothing":0}),
        json!({"rate_hz":"zero"}),
        json!({"waveform":"unknown"}),
        json!([]),
    ] {
        assert!(loaded
            .set_user(key, SettingValue::Text(invalid.to_string()))
            .is_err());
        assert_eq!(loaded.get(key).unwrap(), value);
    }
    assert!(loaded.audit().iter().all(|f| f.key != key));
}

#[test]
fn source_scroll_settings_accept_any_finite_speed_and_refuse_invalid_values() {
    let mut registry = SettingsRegistry::new();

    for (key, speed) in [
        ("source_scroll.speed_x", 5000.0),
        ("source_scroll.speed_x", -100_000.0),
        ("source_scroll.speed_x", 1.0e9),
        ("source_scroll.speed_y", -5000.0),
        ("source_scroll.speed_y", 250_000.0),
    ] {
        registry
            .set_user(key, SettingValue::Float(speed))
            .unwrap_or_else(|e| panic!("{key} must accept finite speed {speed}: {e}"));
        assert_eq!(registry.get_float(key).unwrap(), speed);
    }

    registry
        .set_user(
            "source_scroll.sources",
            SettingValue::Text(r#"{"camera:0":{"speed_x":10000,"speed_y":-25000}}"#.into()),
        )
        .expect("per-source scroll speeds above 4096 px/s must be accepted");

    for non_finite in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        assert!(
            registry
                .set_user("source_scroll.speed_x", SettingValue::Float(non_finite))
                .is_err(),
            "source_scroll.speed_x must reject non-finite speed {non_finite}"
        );
        assert!(
            registry
                .set_user("source_scroll.speed_y", SettingValue::Float(non_finite))
                .is_err(),
            "source_scroll.speed_y must reject non-finite speed {non_finite}"
        );
    }

    assert!(
        registry
            .set_user(
                "source_scroll.bounds",
                SettingValue::Text(r#"{"x":{"min":50,"max":10}}"#.into()),
            )
            .is_err(),
        "source_scroll.bounds must reject backwards bounds"
    );
}

#[test]
fn audio_sync_offset_settings_honor_active_memory_budget_without_fixed_cap() {
    let mut reg = SettingsRegistry::new();
    reg.set_user("memory_budget.mode", SettingValue::Text("standard".into()))
        .unwrap();
    reg.set_user(
        "memory_budget.ceiling_bytes",
        SettingValue::Int(16 * 1024 * 1024),
    )
    .unwrap();
    reg.set_user("audio.sample_rate_hz", SettingValue::Int(48_000))
        .unwrap();
    reg.set_user("audio.channels", SettingValue::Text("stereo".into()))
        .unwrap();

    // Small positive and negative offsets fit within 16 MiB.
    reg.set_user("audio.sync_offset_ms", SettingValue::Int(250))
        .expect("250 ms master sync fits");
    reg.set_user(
        "audio.source_balance_sync_json",
        SettingValue::Text(
            r#"{"mic":{"sync_offset_ms":-150.0},"desktop":{"sync_offset_ms":100.0}}"#.into(),
        ),
    )
    .expect("small per-source sync offsets fit");

    // 1 hour positive master offset (~691 MiB i16 prepend) exceeds 16 MiB Standard ceiling.
    let err_master = reg
        .set_user("audio.sync_offset_ms", SettingValue::Int(3_600_000))
        .expect_err("1 hour master sync offset must be refused under 16 MiB Standard ceiling");
    assert!(
        err_master.to_string().contains("memory budget"),
        "{err_master}"
    );
    assert_eq!(
        reg.get_int("audio.sync_offset_ms").unwrap(),
        250,
        "refused write must leave previous audio.sync_offset_ms intact"
    );

    // Per-source 60 s delay (~46 MiB f64 history) or negative -60 s peer delay exceeds 16 MiB.
    for payload in [
        r#"{"mic":{"sync_offset_ms":60000.0}}"#,
        r#"{"mic":{"sync_offset_ms":-60000.0}}"#,
        r#"{"mic":{"sync_offset_ms":15000.0},"desktop":{"sync_offset_ms":15000.0}}"#,
    ] {
        let err = reg
            .set_user(
                "audio.source_balance_sync_json",
                SettingValue::Text(payload.into()),
            )
            .expect_err("over-budget per-source sync JSON must be refused");
        assert!(
            err.to_string().contains("memory budget"),
            "{payload}: {err}"
        );
    }

    // Switching to YOLO lifts the software ceiling so the same large offset is accepted
    // without any arbitrary fixed millisecond cap.
    reg.set_user("memory_budget.mode", SettingValue::Text("yolo".into()))
        .unwrap();
    reg.set_user("audio.sync_offset_ms", SettingValue::Int(3_600_000))
        .expect("YOLO mode must accept 1 hour master sync offset without artificial fixed cap");
    reg.set_user(
        "audio.source_balance_sync_json",
        SettingValue::Text(r#"{"mic":{"sync_offset_ms":60000.0}}"#.into()),
    )
    .expect("YOLO mode must accept 60 s per-source sync offset");

    // Address-space overflow values are still refused cleanly even in YOLO mode.
    assert!(
        reg.set_user(
            "audio.sync_offset_ms",
            SettingValue::Int(i128::from(i64::MAX))
        )
        .is_err(),
        "overflowing master sync_offset_ms must be refused even in YOLO mode"
    );
    assert!(
        reg.set_user(
            "audio.source_balance_sync_json",
            SettingValue::Text(r#"{"mic":{"sync_offset_ms":1e18}}"#.into()),
        )
        .is_err(),
        "overflowing per-source sync_offset_ms must be refused even in YOLO mode"
    );
}

#[test]
fn lip_sync_correction_settings_retain_signed_values_and_worker_count() {
    let key = "lip_sync_correction";
    let mut registry = SettingsRegistry::new();
    let mut options: Value = serde_json::from_str(&registry.get_text(key).unwrap()).unwrap();
    assert_eq!(options["offset_mode"], "auto");
    assert_eq!(options["mode"], "drift");
    assert_eq!(options["workers"], 0);
    assert_eq!(options["audio_codec"], "auto");
    assert_eq!(options["audio_bit_depth"], "auto");
    assert_eq!(options["audio_bitrate_kbps"], 0);
    assert_eq!(options["fade_ms"], json!(4.0));
    assert_eq!(options["segments"], json!([]));
    for transient in ["source", "output", "overwrite"] {
        assert!(options.get(transient).is_none());
    }
    // The segment-boundary fade is a documented runtime setting. The
    // registry carries it like every other operation field; the refusal of
    // a negative value is asserted where saved defaults are validated and
    // where the operation parses it (lip_sync_correction_e2e).
    let entry = settings_registry::OPERATIONS
        .iter()
        .find(|op| op.0 == key)
        .unwrap();
    assert!(entry.1.contains("fade_ms"));
    let mut edited = options.clone();
    edited["fade_ms"] = json!(2.5);
    registry
        .set_user(key, SettingValue::Text(edited.to_string()))
        .unwrap();
    let stored: Value = serde_json::from_str(&registry.get_text(key).unwrap()).unwrap();
    assert_eq!(stored["fade_ms"], json!(2.5));
    options["fade_ms"] = json!(2.5);
    options["offset_mode"] = json!("manual");
    options["offset_ms"] = json!(-17.125);
    options["drift_ppm"] = json!(-512.0625);
    options["workers"] = json!(521);
    options["audio_codec"] = json!("alac");
    options["audio_bit_depth"] = json!("32");
    options["audio_bitrate_kbps"] = json!(0);
    options["segments"] = json!([
        {"start_ms": 0.0, "end_ms": 5000.0, "offset_ms": 120.5},
        {"start_ms": 5000.0, "end_ms": 10000.0, "offset_ms": -80.25, "drift_ppm": 250.0}
    ]);
    registry.set_user(key, SettingValue::Text(options.to_string())).unwrap();
    let restored = SettingsRegistry::from_json(&registry.to_json_string()).unwrap();
    let loaded: Value = serde_json::from_str(&restored.get_text(key).unwrap()).unwrap();
    assert_eq!(loaded, options);
}

#[test]
fn private_data_redaction_settings_round_trip_with_categories_and_uncapped_workers() {
    let key = "live_private_data_redaction";
    let mut registry = SettingsRegistry::new();
    let mut config: Value = serde_json::from_str(&registry.get_text(key).unwrap()).unwrap();
    assert_eq!(config["enabled"], false);
    assert_eq!(config["workers"], 0);
    assert_eq!(config["style"], "solid");
    for field in ["emails", "phones", "cards"] {
        assert_eq!(config[field], true);
    }
    config["workers"] = json!(memory_budget::host_cpu_cores() + 7);
    config["protected_windows"] = json!(["slides", "window:12"]);
    config["enabled"] = json!(true);
    config["phones"] = json!(false);
    config["regions"] = json!([{"x":20,"y":16,"width":60,"height":30}]);
    for mode in [Mode::Standard, Mode::Professional] {
        registry.set_mode(mode);
        registry
            .set_user(key, SettingValue::Text(config.to_string()))
            .unwrap();
        let restored = SettingsRegistry::from_json(&registry.to_json_string()).unwrap();
        let actual: Value = serde_json::from_str(&restored.get_text(key).unwrap()).unwrap();
        assert_eq!(actual, config);
    }
}

#[test]
fn combing_detection_defaults_match_the_live_settings_and_preserve_worker_counts() {
    let mut registry = SettingsRegistry::new();
    let defaults: Value = serde_json::from_str(
        settings_registry::OPERATIONS
            .iter()
            .find(|op| op.0 == "combing_detection")
            .unwrap()
            .2,
    )
    .unwrap();
    let fields = defaults.as_object().unwrap();
    for (field, value) in fields {
        let key = format!("combing_detection.{field}");
        assert_eq!(registry.get(&key).unwrap().to_json(), *value, "{key}");
    }
    for (key, value) in [
        ("sensitivity", SettingValue::Float(-0.001)),
        ("motion_threshold", SettingValue::Float(1.001)),
        ("min_duration_ms", SettingValue::Int(-1)),
        ("min_pixels", SettingValue::Int(0)),
        ("outline_width", SettingValue::Int(0)),
        ("region_width", SettingValue::Int(-1)),
        ("artifacts", SettingValue::Text("unknown".into())),
    ] {
        assert!(registry
            .set_user(&format!("combing_detection.{key}"), value)
            .is_err());
    }
    registry
        .set_user("combing_detection.workers", SettingValue::Int(513))
        .unwrap();
    assert_eq!(registry.get_int("combing_detection.workers").unwrap(), 513);
}

#[test]
fn motion_blur_max_cached_frames_setting_validates_and_roundtrips_cli_rpc_and_json() {
    let mut registry = SettingsRegistry::new();
    assert_eq!(
        registry.get_u64("motion_blur.max_cached_frames").unwrap(),
        0
    );

    registry
        .set_user("motion_blur.max_cached_frames", SettingValue::Int(12))
        .unwrap();
    assert_eq!(
        registry.get_u64("motion_blur.max_cached_frames").unwrap(),
        12
    );

    registry
        .set_user(
            "motion_blur.max_cached_frames",
            SettingValue::Int(i128::from(u64::MAX)),
        )
        .unwrap();
    assert_eq!(
        registry.get_u64("motion_blur.max_cached_frames").unwrap(),
        u64::MAX
    );

    for refused in [
        SettingValue::Int(-1),
        SettingValue::Int(i128::from(u64::MAX) + 1),
        SettingValue::Text("eight".into()),
        SettingValue::Float(4.5),
    ] {
        assert!(
            registry
                .set_user("motion_blur.max_cached_frames", refused.clone())
                .is_err(),
            "motion_blur.max_cached_frames must refuse {refused:?}"
        );
    }

    let mut via_cli = SettingsRegistry::new();
    let set = cli_dispatch(
        &[
            "--settings-set".to_owned(),
            "motion_blur.max_cached_frames=16".to_owned(),
        ],
        &mut via_cli,
    );
    match set {
        CliOutcome::Set(view) => assert_eq!(view.value, SettingValue::Int(16)),
        other => panic!("CLI must set motion_blur.max_cached_frames: {other:?}"),
    }

    let mut via_rpc = SettingsRegistry::new();
    let set_resp: Value = serde_json::from_str(&rpc_dispatch(
        &mut via_rpc,
        r#"{"method": "settings.set", "key": "motion_blur.max_cached_frames", "value": 24}"#,
    ))
    .unwrap();
    assert_eq!(set_resp["ok"], json!(true));
    let get_resp: Value = serde_json::from_str(&rpc_dispatch(
        &mut via_rpc,
        r#"{"method": "settings.get", "key": "motion_blur.max_cached_frames"}"#,
    ))
    .unwrap();
    assert_eq!(get_resp["result"]["value"], json!(24));

    let doc = via_rpc.to_json_string();
    let reloaded = SettingsRegistry::from_json(&doc).unwrap();
    assert_eq!(
        reloaded.get_u64("motion_blur.max_cached_frames").unwrap(),
        24
    );
}

#[test]
fn audio_vibrato_job_notifications_and_audio_fingerprint_validations_coexist() {
    let mut reg = SettingsRegistry::new();

    // Valid values for all three merged validators succeed.
    reg.set_user(
        "audio_vibrato",
        SettingValue::Text(
            r#"{"waveform":"triangle","rate_hz":5.5,"depth_cents":35,"mix":0.75}"#.into(),
        ),
    )
    .expect("valid audio_vibrato preset");
    reg.set_user(
        "job_notifications.quiet_start",
        SettingValue::Text("22:30".into()),
    )
    .expect("valid job_notifications.quiet_start");
    reg.set_user(
        "job_notifications.quiet_end",
        SettingValue::Text("07:15".into()),
    )
    .expect("valid job_notifications.quiet_end");
    reg.set_user(
        "audio_fingerprint.audio_track",
        SettingValue::Text("1".into()),
    )
    .expect("valid audio_fingerprint.audio_track");

    // Invalid values for each merged validator are still refused without corrupting state.
    assert!(reg
        .set_user(
            "audio_vibrato",
            SettingValue::Text(r#"{"waveform":"pulse"}"#.into()),
        )
        .is_err());
    assert!(reg
        .set_user(
            "audio_vibrato",
            SettingValue::Text(r#"{"source":"voice.wav"}"#.into()),
        )
        .is_err());
    assert!(reg
        .set_user(
            "job_notifications.quiet_start",
            SettingValue::Text("25:99".into()),
        )
        .is_err());
    assert!(reg
        .set_user(
            "audio_fingerprint.audio_track",
            SettingValue::Text("not-a-track".into()),
        )
        .is_err());

    assert_eq!(
        reg.get_text("job_notifications.quiet_start").unwrap(),
        "22:30"
    );
    assert_eq!(reg.get_text("audio_fingerprint.audio_track").unwrap(), "1");
    assert!(reg.get_text("audio_vibrato").unwrap().contains("triangle"));
}

#[test]
fn speech_boost_enabled_reflects_flv_single_track_default_and_explicit_override() {
    let mut reg = SettingsRegistry::new();

    // Default MP4 (Standard) and Hybrid MP4 (Professional): speech_boost.enabled defaults to true
    // with no FLV compatibility notice.
    let mp4_view = reg.view("speech_boost.enabled").unwrap();
    assert_eq!(mp4_view.value, SettingValue::Bool(true));
    assert_eq!(mp4_view.default, SettingValue::Bool(true));
    assert_eq!(mp4_view.origin, Origin::BuiltInDefault);
    assert!(mp4_view.notice.is_none());

    // Selecting FLV flips the built-in default and effective value truthfully to false
    // and attaches a clear FLV single-track compatibility notice.
    reg.set_user("output.container", SettingValue::Text("flv".into()))
        .unwrap();
    assert!(reg.is_flv_container());
    assert!(!reg.get_bool("speech_boost.enabled").unwrap());
    let flv_view = reg.view("speech_boost.enabled").unwrap();
    assert_eq!(flv_view.value, SettingValue::Bool(false));
    assert_eq!(flv_view.default, SettingValue::Bool(false));
    assert_eq!(flv_view.origin, Origin::BuiltInDefault);
    assert!(flv_view.notice.is_some_and(|n| n.contains("FLV")));
    let flv_json = settings_registry::view_to_json(&flv_view);
    assert_eq!(flv_json["value"], json!(false));
    assert_eq!(flv_json["default"], json!(false));
    assert!(flv_json["notice"]
        .as_str()
        .is_some_and(|n| n.contains("FLV")));

    // CLI `--settings-get speech_boost.enabled` matches the same view.
    match cli_dispatch(
        &[
            "--settings-get".to_owned(),
            "speech_boost.enabled".to_owned(),
        ],
        &mut reg,
    ) {
        CliOutcome::Got(view) => {
            assert_eq!(view.value, SettingValue::Bool(false));
            assert_eq!(view.default, SettingValue::Bool(false));
            assert!(view.notice.is_some_and(|n| n.contains("FLV")));
        }
        other => panic!("expected Got for speech_boost.enabled under FLV: {other:?}"),
    }

    // Explicit user override speech_boost.enabled=true on FLV is honored and reports the
    // FLV multitrack override notice while keeping effective default=false.
    reg.set_user("speech_boost.enabled", SettingValue::Bool(true))
        .unwrap();
    assert!(reg.get_bool("speech_boost.enabled").unwrap());
    let override_view = reg.view("speech_boost.enabled").unwrap();
    assert_eq!(override_view.value, SettingValue::Bool(true));
    assert_eq!(override_view.default, SettingValue::Bool(false));
    assert_eq!(override_view.origin, Origin::UserOverride);
    assert!(override_view
        .notice
        .is_some_and(|n| n.contains("multitrack")));

    // Clearing the user override restores the truthful FLV built-in default (false).
    reg.clear_user_override("speech_boost.enabled");
    assert!(!reg.get_bool("speech_boost.enabled").unwrap());
    let reset_view = reg.view("speech_boost.enabled").unwrap();
    assert_eq!(reset_view.value, SettingValue::Bool(false));
    assert_eq!(reset_view.origin, Origin::BuiltInDefault);

    // Switching back to MKV restores the general multitrack default (true) with no FLV notice.
    reg.set_user("output.container", SettingValue::Text("mkv".into()))
        .unwrap();
    assert!(!reg.is_flv_container());
    let mkv_view = reg.view("speech_boost.enabled").unwrap();
    assert_eq!(mkv_view.value, SettingValue::Bool(true));
    assert_eq!(mkv_view.default, SettingValue::Bool(true));
    assert_eq!(mkv_view.origin, Origin::BuiltInDefault);
    assert!(mkv_view.notice.is_none());
}

#[test]
fn output_bframes_enforces_u8_encoder_field_range() {
    let mut reg = SettingsRegistry::new();
    for valid in [0i128, 2, 16, 255] {
        reg.set_user("output.bframes", SettingValue::Int(valid))
            .unwrap_or_else(|e| panic!("output.bframes must accept {valid}: {e}"));
        assert_eq!(reg.get_int("output.bframes").unwrap(), valid as i64);
    }
    for invalid in [-1i128, 256, 300] {
        let err = reg
            .set_user("output.bframes", SettingValue::Int(invalid))
            .expect_err(&format!("output.bframes must reject {invalid}"))
            .to_string();
        assert!(
            err.contains("255") || err.contains("0") || err.contains("output.bframes"),
            "unexpected error for output.bframes={invalid}: {err}"
        );
    }
    let bad_doc = json!({"overrides": {"output.bframes": 256}}).to_string();
    assert!(
        SettingsRegistry::from_json(&bad_doc).is_err(),
        "from_json must refuse output.bframes=256"
    );
}

#[test]
fn actor_director_tag_search_settings_validate_sources_conflict_policy_and_defaults() {
    let mut reg = SettingsRegistry::new();

    // Built-in defaults keep local catalog search as default and preserve user edits.
    assert!(!reg.get_bool("library.credits.online_enabled").unwrap());
    assert_eq!(reg.get_text("library.credits.metadata_source").unwrap(), "");
    assert_eq!(reg.get_text("library.credits.sources_json").unwrap(), "");
    assert_eq!(reg.get_u64("library.credits.timeout_ms").unwrap(), 15_000);
    assert_eq!(
        reg.get_text("library.credits.conflict_policy").unwrap(),
        "preserve_user_edits"
    );
    assert_eq!(reg.get_u64("library.credits.workers").unwrap(), 0);
    assert!(reg.get_bool("library.credits.include_nfo").unwrap());
    assert!(!reg.get_bool("library.credits.write_nfo").unwrap());
    reg.set_user("library.credits.include_nfo", SettingValue::Bool(false))
        .unwrap();
    assert!(!reg.get_bool("library.credits.include_nfo").unwrap());
    assert!(reg
        .set_user(
            "library.credits.include_nfo",
            SettingValue::Text("yes".into())
        )
        .is_err());
    reg.set_user("library.credits.include_nfo", SettingValue::Bool(true))
        .unwrap();
    assert!(reg.get_bool("library.credits.include_nfo").unwrap());
    let lib_search_desc = settings_registry::OPERATIONS
        .iter()
        .find(|(name, _, _)| *name == "library_search")
        .map(|(_, desc, _)| *desc)
        .expect("library_search operation descriptor");
    assert!(
        lib_search_desc.contains("include_nfo"),
        "library_search descriptor must mention include_nfo: {lib_search_desc}"
    );
    assert!(
        lib_search_desc.contains("stops reading NFO files")
            && lib_search_desc.contains("apply_credits")
            && lib_search_desc.contains("edit_credits"),
        "library_search descriptor must explain include_nfo=false keeps applied credits: {lib_search_desc}"
    );
    let include_nfo_desc = reg
        .view("library.credits.include_nfo")
        .expect("library.credits.include_nfo view")
        .label;
    assert!(
        include_nfo_desc.contains("stops reading NFO files")
            && include_nfo_desc.contains("already applied"),
        "library.credits.include_nfo description must clarify applied credits precedence: {include_nfo_desc}"
    );

    // Operation key defaults round-trip and reject unknown or unsafe keys.
    let op_defaults: Value =
        serde_json::from_str(&reg.get_text("actor_director_tag_search").unwrap()).unwrap();
    assert_eq!(op_defaults["online"], false);
    assert_eq!(op_defaults["conflict_policy"], "preserve_user_edits");
    assert_eq!(op_defaults["workers"], 0);

    // Valid configured sources JSON and conflict policy choices round-trip cleanly.
    let sources = json!([{
        "name": "catalog_feed",
        "url_template": "https://metadata.example/search?actor={actor}&director={director}",
        "format": "json",
        "timeout_ms": 8000,
        "enabled": true
    }]);
    reg.set_user(
        "library.credits.sources_json",
        SettingValue::Text(sources.to_string()),
    )
    .unwrap();
    reg.set_user(
        "library.credits.metadata_source",
        SettingValue::Text("catalog_feed".into()),
    )
    .unwrap();
    for policy in ["preserve_user_edits", "merge_missing", "overwrite_confirmed"] {
        reg.set_user(
            "library.credits.conflict_policy",
            SettingValue::Text(policy.into()),
        )
        .unwrap();
        assert_eq!(
            reg.get_text("library.credits.conflict_policy").unwrap(),
            policy
        );
    }
    reg.set_user("library.credits.workers", SettingValue::Int(12))
        .unwrap();
    reg.set_user("library.credits.timeout_ms", SettingValue::Int(2500))
        .unwrap();

    // Invalid values are refused at the settings boundary.
    assert!(reg
        .set_user(
            "library.credits.sources_json",
            SettingValue::Text(r#"[{"name":"bad","url_template":"javascript:alert(1)"}]"#.into()),
        )
        .is_err());
    assert!(reg
        .set_user(
            "library.credits.conflict_policy",
            SettingValue::Text("silent_overwrite".into()),
        )
        .is_err());
    assert!(reg
        .set_user("library.credits.timeout_ms", SettingValue::Int(0))
        .is_err());
    assert!(reg
        .set_user("library.credits.workers", SettingValue::Int(-1))
        .is_err());
    assert!(reg
        .set_user(
            "actor_director_tag_search",
            SettingValue::Text(r#"{"root":"/should/not/persist"}"#.into()),
        )
        .is_err());

    // Plaintext credentials in library.credits.sources_json or operation defaults are refused
    // and the rejected secret is never echoed in the error message.
    let secret_probe = "secret_registry_probe_5512";
    let plaintext_sources = json!([{
        "name": "auth_feed",
        "url_template": "https://metadata.example/auth",
        "auth_header": "X-Catalog-Token",
        "auth_token": secret_probe,
        "enabled": true
    }])
    .to_string();
    let err = reg
        .set_user(
            "library.credits.sources_json",
            SettingValue::Text(plaintext_sources),
        )
        .unwrap_err()
        .to_string();
    assert!(!err.contains(secret_probe), "settings error echoed secret: {err}");

    let alias_sources = json!([{
        "name": "auth_feed",
        "url_template": "https://metadata.example/auth",
        "source_auth_token": secret_probe
    }])
    .to_string();
    let err_alias = reg
        .set_user(
            "library.credits.sources_json",
            SettingValue::Text(alias_sources),
        )
        .unwrap_err()
        .to_string();
    assert!(
        !err_alias.contains(secret_probe),
        "settings error echoed source_auth_token: {err_alias}"
    );

    let default_secret_err = reg
        .set_user(
            "actor_director_tag_search",
            SettingValue::Text(json!({"source_auth_token": secret_probe}).to_string()),
        )
        .unwrap_err()
        .to_string();
    assert!(
        !default_secret_err.contains(secret_probe),
        "operation default error echoed secret: {default_secret_err}"
    );

    // Protected source metadata references round-trip cleanly without raw tokens.
    let protected_sources = json!([{
        "name": "auth_feed",
        "url_template": "https://metadata.example/auth",
        "format": "json",
        "auth_header": "X-Catalog-Token",
        "has_auth_token": true,
        "auth_token_ref": "metadata_source:auth_feed",
        "enabled": true
    }])
    .to_string();
    reg.set_user(
        "library.credits.sources_json",
        SettingValue::Text(protected_sources),
    )
    .unwrap();

    // Round-trip serialization preserves user settings intact.
    let reloaded = SettingsRegistry::from_json(&reg.to_json_string()).unwrap();
    assert_eq!(
        reloaded.get_text("library.credits.metadata_source").unwrap(),
        "catalog_feed"
    );
    assert_eq!(reloaded.get_u64("library.credits.workers").unwrap(), 12);
    assert_eq!(
        reloaded.get_u64("library.credits.timeout_ms").unwrap(),
        2500
    );
    assert!(settings_registry::OPERATIONS
        .iter()
        .any(|(name, _, _)| *name == "actor_director_tag_search"));
}

#[test]
fn save_locations_settings_are_folder_settings_with_closed_validation() {
    for key in ["save_locations.audio_dir", "save_locations.video_dir"] {
        let mut registry = SettingsRegistry::new();

        // The key exists, starts empty, and reads through the built-in
        // default: no separate location means the existing output location.
        let descriptor = registry.descriptor(key).expect("the key exists");
        assert_eq!(descriptor.kind, settings_registry::ValueType::Text);
        assert_eq!(descriptor.unit, settings_registry::Unit::Folder);
        assert_eq!(descriptor.rule, settings_registry::Rule::OutputFolder);
        assert_eq!(registry.get_text(key).unwrap(), "");
        assert_eq!(
            registry.get_with_origin(key).unwrap().1,
            Origin::BuiltInDefault
        );

        // An absolute folder path is accepted and reads back as a user
        // override above the built-in default.
        let folder = format!("/tmp/save-locations/{key}");
        registry
            .set_user(key, SettingValue::Text(folder.clone()))
            .unwrap();
        assert_eq!(registry.get_text(key).unwrap(), folder);
        assert_eq!(
            registry.get_with_origin(key).unwrap().1,
            Origin::UserOverride
        );

        // The OutputFolder rule refuses parent-directory walks (with `/` or
        // `\`) and NUL bytes, while a dotted segment that is not ".." stays
        // valid.
        for refused in [
            "../x",
            "a/../../b",
            "a/../b",
            "x/..",
            r"..\x",
            r"a\..\b",
            r"x\..",
            "nul\0byte",
        ] {
            assert!(
                registry
                    .set_user(key, SettingValue::Text(refused.to_owned()))
                    .is_err(),
                "{refused:?} must be refused for {key}"
            );
        }
        registry
            .set_user(key, SettingValue::Text("a/..b/c".to_owned()))
            .expect("a dotted segment is not a parent-directory walk");
        registry
            .set_user(key, SettingValue::Text(r"a\..b\c".to_owned()))
            .expect("a dotted backslash segment is not a parent-directory walk");

        // An empty value clears the location and restores the default
        // routing for that kind.
        registry
            .set_user(key, SettingValue::Text(String::new()))
            .unwrap();
        assert_eq!(registry.get_text(key).unwrap(), "");

        // The keys sit in the disc tape and compute category, next to the
        // other library and conversion settings.
        assert_eq!(
            settings_registry::setting_category(key),
            "disc_tape_compute"
        );
    }

    // The save_locations operation is published alongside the settings.
    assert!(settings_registry::OPERATIONS
        .iter()
        .any(|&(name, _, _)| name == "save_locations"));
}
