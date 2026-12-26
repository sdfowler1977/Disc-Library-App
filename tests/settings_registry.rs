//! The mode-aware settings registry: the layers, the bounds, the proposals,
//! the audit and the saved document.

pub use disc_library::audio_track_splitter;
pub use disc_library::delivery_presets;

#[path = "../src/settings_registry.rs"]
mod settings_registry;

#[path = "../src/projector_limits.rs"]
mod projector_limits;
#[path = "../src/disc_filesystem.rs"]
mod disc_filesystem;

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
    registry
        .set_user(LAYER_KEY, SettingValue::Int(50))
        .unwrap();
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
        SettingValue::Text("basic".to_owned()),
        Origin::ModePreset,
    );
    assert!(refused.is_err());
    assert_eq!(registry.mode(), Mode::Professional);
}

#[test]
fn the_legacy_document_survives_a_round_trip() {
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
    assert_eq!(registry.get_bool("hotkeys.suppress_from_source").unwrap(), true);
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
    assert_eq!(registry.get_text("upscale.interpolation").unwrap(), "lanczos");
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
        visible_modes: &[Mode::Basic, Mode::Professional],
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
        visible_modes: &[Mode::Basic, Mode::Professional],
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
    assert_eq!(ceiling.len(), 1, "the ceiling must be reported: {findings:?}");
    assert!(ceiling[0].reason.contains("invented"));
}

#[test]
fn a_proposal_is_never_the_value_the_program_runs_with() {
    let mut registry = SettingsRegistry::new();
    registry.set_user(ASSISTANT_KEY, SettingValue::Bool(true)).unwrap();
    registry
        .set_user(LAYER_KEY, SettingValue::Int(40))
        .unwrap();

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
    assert!(registry.staged_proposals().contains_key("cap.basic.black_level"));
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
    assert_eq!(registry.mode(), Mode::Basic);

    // The professional settings are not shown while the basic mode runs.
    let refused = registry.set_user("cap.pro.video_kbps", SettingValue::Int(24000));
    let reason = refused.unwrap_err().to_string();
    assert!(
        reason.contains("Professional"),
        "the refusal must name the mode that owns the setting: {reason}"
    );

    // In the professional mode they are.
    registry.set_mode(Mode::Professional);
    registry
        .set_user("cap.pro.video_kbps", SettingValue::Int(24000))
        .unwrap();
    assert_eq!(registry.get_int("cap.pro.video_kbps").unwrap(), 24000);

    // The basic settings are then the ones that are refused.
    assert!(registry
        .set_user("cap.basic.motion_threshold", SettingValue::Int(20))
        .is_err());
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
    registry.set_user(ASSISTANT_KEY, SettingValue::Bool(true)).unwrap();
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

    let got = cli_dispatch(&["--settings-get".to_owned(), LAYER_KEY.to_owned()], &mut registry);
    match got {
        CliOutcome::Got(view) => {
            assert_eq!(view.key, LAYER_KEY);
            assert_eq!(view.origin, Origin::BuiltInDefault);
        }
        other => panic!("the command line must read the setting: {other:?}"),
    }

    let set = cli_dispatch(
        &[
            "--settings-set".to_owned(),
            format!("{LAYER_KEY}=42"),
        ],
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
            assert!(reason.contains("port"), "the refusal must say why: {reason}")
        }
        other => panic!("the command line must refuse the value: {other:?}"),
    }
    assert_eq!(registry.get_int("daemon.serve_port").unwrap(), 18767);
}

#[test]
fn the_registry_reads_and_writes_a_file_and_a_profile() {
    let mut registry = SettingsRegistry::new();

    // Both modes are offered.
    assert_eq!(Mode::ALL, [Mode::Basic, Mode::Professional]);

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
        registry.get_with_origin("cap.basic.motion_threshold").unwrap().1,
        Origin::Profile
    );

    // A profile that names a setting the inventory does not know is refused,
    // and the profile the registry holds is left as it was.
    let mut unknown = std::collections::BTreeMap::new();
    unknown.insert("test.nothing".to_owned(), SettingValue::Bool(true));
    assert!(registry.load_profile(&unknown).is_err());
    assert_eq!(registry.get_int("cap.basic.motion_threshold").unwrap(), 18);
    assert_eq!(
        registry.get_with_origin("cap.basic.motion_threshold").unwrap().1,
        Origin::Profile
    );

    // The registry is written to a file and read back from it.
    let folder = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("target")
        .join("settings-registry-test");
    let path = folder.join("settings.json");
    registry
        .set_user("cap.basic.auto_crop", SettingValue::Bool(false))
        .unwrap();
    registry.save_file(&path).unwrap();
    let loaded = SettingsRegistry::load_file(&path).unwrap();
    assert_eq!(loaded.get_bool("cap.basic.auto_crop").unwrap(), false);
    assert_eq!(loaded.get_int("cap.basic.motion_threshold").unwrap(), 18);
    assert_eq!(
        loaded.get_with_origin("cap.basic.motion_threshold").unwrap().1,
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
        assert!(is_valid_compute_device_id(valid), "expected valid syntax: {valid}");
    }
    for invalid in ["", "bogus", "gpu", "npu", "npu:", "gpu:", "cuda:", "cuda:abc", "cuda:-1", "opencl:0"] {
        assert!(!is_valid_compute_device_id(invalid), "expected invalid syntax: {invalid}");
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
        .set_profile("capture.source", SettingValue::Text("monitor:HDMI-0".into()))
        .unwrap();
    registry
        .set_user("capture.source", SettingValue::Text("monitor:DP-1".into()))
        .unwrap();
    assert_eq!(registry.get_text("capture.source").unwrap(), "monitor:DP-1");
    registry.clear_layer(Origin::UserOverride, "capture.source");
    assert_eq!(registry.get_text("capture.source").unwrap(), "monitor:HDMI-0");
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
        .join("target")
        .join("settings-registry-yolo-test");
    let path = folder.join("studio.json");
    registry.save_file(&path).unwrap();
    let disk_reloaded = SettingsRegistry::load_file(&path).unwrap();
    assert_eq!(disk_reloaded.get_text("memory_budget.mode").unwrap(), "yolo");
    let _ = std::fs::remove_dir_all(&folder);

    // Reject unknown modes via set_user, from_json, and rpc_dispatch.
    for bad_mode in ["turbo", "warp", "max", "", "YOLO"] {
        assert!(
            registry
                .set_user("memory_budget.mode", SettingValue::Text(bad_mode.to_owned()))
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
        assert_eq!(resp["ok"], json!(false), "must refuse invalid RPC: {bad_rpc}");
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
            SettingValue::Int(projector_limits::MAX_PICTURE_EDGE)
        )
        .is_ok());
    assert!(reg
        .set_user(
            "output_projector.default_window_width",
            SettingValue::Int(projector_limits::MAX_PICTURE_EDGE + 1)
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
    for bad_fmt in ["wave", "m4b", "ac3", "aif", "m4v", "mkv", "mka", "mov"] {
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
        registry.get_float("audio_track_splitter.silence_threshold_db").unwrap(),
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
    assert!(registry.audit().is_empty(), "valid dotted values must audit cleanly");
    let reloaded = SettingsRegistry::from_json(&registry.to_json_string()).unwrap();
    assert_eq!(reloaded.get_float("audio_track_splitter.silence_threshold_db").unwrap(), -48.5);
    assert_eq!(reloaded.get_float("audio_track_splitter.min_silence_seconds").unwrap(), 0.5);
    assert_eq!(reloaded.get_int("audio_track_splitter.padding_ms").unwrap(), 250);
    assert_eq!(reloaded.get_text("audio_track_splitter.output_format").unwrap(), "flac");
    assert_eq!(
        reloaded.get_text("audio_track_splitter.name_template").unwrap(),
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
            matches!(cli_dispatch(&cli_args, &mut registry), CliOutcome::Failed(_)),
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
    assert_eq!(registry.get_float("audio_track_splitter.silence_threshold_db").unwrap(), -48.5);
    assert_eq!(registry.get_float("audio_track_splitter.min_silence_seconds").unwrap(), 0.5);
    assert_eq!(registry.get_int("audio_track_splitter.padding_ms").unwrap(), 250);
    assert_eq!(registry.get_text("audio_track_splitter.output_format").unwrap(), "flac");
    assert_eq!(
        registry.get_text("audio_track_splitter.name_template").unwrap(),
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
        .set_user("memory_budget.mode", SettingValue::Text("performance".into()))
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
fn delivery_presets_defaults_and_dotted_settings_are_validated_across_registry_cli_and_rpc() {
    let mut registry = SettingsRegistry::new();
    let valid_catalog = delivery_presets::PresetCatalog::with_builtins()
        .export_json()
        .expect("export built-in catalog");
    let valid_overrides = r#"["web-streaming.video.bitrate_bps=25000000","mezzanine.video.width=7680"]"#;
    let valid_defaults = r#"{"duration_seconds":90,"overrides":["web-streaming.video.bitrate_bps=12000000"]}"#;

    // Built-in defaults validate and audit cleanly.
    assert!(
        registry.audit().is_empty(),
        "built-in registry must audit cleanly: {:?}",
        registry.audit()
    );
    delivery_presets::validate_defaults_json(
        &registry.get_text("delivery_presets").unwrap(),
    )
    .expect("built-in delivery_presets default must be valid");

    // Valid values persist, audit cleanly, and round-trip through JSON.
    registry
        .set_user(
            "delivery_presets",
            SettingValue::Text(valid_defaults.to_owned()),
        )
        .expect("valid delivery_presets JSON accepted");
    registry
        .set_user(
            "delivery_presets.catalog",
            SettingValue::Text(valid_catalog.clone()),
        )
        .expect("valid delivery_presets.catalog accepted");
    registry
        .set_user(
            "delivery_presets.overrides",
            SettingValue::Text(valid_overrides.to_owned()),
        )
        .expect("valid delivery_presets.overrides accepted");
    assert!(
        registry.audit().is_empty(),
        "valid delivery_presets settings must audit cleanly: {:?}",
        registry.audit()
    );
    let reloaded = SettingsRegistry::from_json(&registry.to_json_string())
        .expect("valid delivery_presets settings round-trip");
    assert_eq!(reloaded.get_text("delivery_presets").unwrap(), valid_defaults);
    assert_eq!(
        reloaded.get_text("delivery_presets.catalog").unwrap(),
        valid_catalog
    );
    assert_eq!(
        reloaded.get_text("delivery_presets.overrides").unwrap(),
        valid_overrides
    );

    // Invalid whole-JSON and dotted settings are refused across set_user,
    // from_json, cli_dispatch, and rpc_dispatch without corrupting prior state.
    let invalid_cases: Vec<(&str, &str)> = vec![
        ("delivery_presets", r#"{"bogus":1}"#),
        ("delivery_presets", r#"{"action":"list"}"#),
        ("delivery_presets", r#"{"preset":"web-streaming"}"#),
        ("delivery_presets", r#"{"duration_seconds":0}"#),
        ("delivery_presets", r#"{"duration_seconds":-10}"#),
        ("delivery_presets", r#"{"duration_seconds":"60"}"#),
        ("delivery_presets", r#"{"duration_seconds":null}"#),
        ("delivery_presets", r#"{"overrides":"not-json"}"#),
        ("delivery_presets", r#"{"overrides":["web-streaming.bogus=1"]}"#),
        ("delivery_presets", r#"{"catalog":"not-json"}"#),
        ("delivery_presets", r#"not-json"#),
        ("delivery_presets", r#"[]"#),
        ("delivery_presets.catalog", "not-json"),
        ("delivery_presets.catalog", "{}"),
        (
            "delivery_presets.catalog",
            r#"{"format":"wrong-format","presets":[]}"#,
        ),
        (
            "delivery_presets.catalog",
            r#"{"format":"disc-delivery-presets","presets":[{"id":"bad"}]}"#,
        ),
        ("delivery_presets.overrides", "not-json"),
        ("delivery_presets.overrides", "{}"),
        ("delivery_presets.overrides", "[123]"),
        ("delivery_presets.overrides", r#"["missing-dot-and-equals"]"#),
        ("delivery_presets.overrides", r#"["web-streaming.video.width"]"#),
        ("delivery_presets.overrides", r#"["bad id.video.width=1920"]"#),
        ("delivery_presets.overrides", r#"["web-streaming.bogus=1"]"#),
        (
            "delivery_presets.overrides",
            r#"["web-streaming.video.bitrate_bps=abc"]"#,
        ),
        ("delivery_presets.overrides", r#"["web-streaming.video.width=0"]"#),
        (
            "delivery_presets.overrides",
            r#"["web-streaming.video.frame_rate=0/1"]"#,
        ),
        ("delivery_presets.overrides", r#"["web-streaming.target=vhs"]"#),
    ];

    for (key, bad_text) in invalid_cases {
        assert!(
            registry
                .set_user(key, SettingValue::Text(bad_text.to_owned()))
                .is_err(),
            "set_user must refuse {key}={bad_text}"
        );
        let doc = json!({"overrides": {key: bad_text}}).to_string();
        assert!(
            SettingsRegistry::from_json(&doc).is_err(),
            "from_json must refuse {key}={bad_text}"
        );
        let cli_args = vec!["--settings-set".to_owned(), format!("{key}={bad_text}")];
        assert!(
            matches!(cli_dispatch(&cli_args, &mut registry), CliOutcome::Failed(_)),
            "cli_dispatch must refuse {key}={bad_text}"
        );
        let rpc_req = json!({"method": "settings.set", "key": key, "value": bad_text}).to_string();
        let rpc_resp: Value = serde_json::from_str(&rpc_dispatch(&mut registry, &rpc_req)).unwrap();
        assert_eq!(
            rpc_resp["ok"],
            json!(false),
            "rpc_dispatch must refuse {key}={bad_text}: {rpc_resp}"
        );
    }

    // Previously saved valid values remained completely intact after all rejected writes.
    assert_eq!(registry.get_text("delivery_presets").unwrap(), valid_defaults);
    assert_eq!(
        registry.get_text("delivery_presets.catalog").unwrap(),
        valid_catalog
    );
    assert_eq!(
        registry.get_text("delivery_presets.overrides").unwrap(),
        valid_overrides
    );

    // Empty resets on catalog/overrides and "{}" on delivery_presets succeed cleanly.
    registry
        .set_user("delivery_presets.catalog", SettingValue::Text(String::new()))
        .expect("empty delivery_presets.catalog reset accepted");
    registry
        .set_user(
            "delivery_presets.overrides",
            SettingValue::Text(String::new()),
        )
        .expect("empty delivery_presets.overrides reset accepted");
    registry
        .set_user("delivery_presets", SettingValue::Text("{}".to_owned()))
        .expect("empty object delivery_presets reset accepted");
    assert!(registry.audit().is_empty());
}
