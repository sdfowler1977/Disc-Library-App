//! The proof that the capture studio and the macro pad hold their shape: the
//! declarations carry the five positional slots, the canonical digest, the
//! neutral labels and the two mode states; the engines carry the source,
//! the uncapped rate controls, the live record, stream and replay-save state,
//! the configurable macro grid, the tally, the playbook and the instant clip.

#[path = "../src/dazzle_capture_studio_widgets.rs"]
mod dazzle_capture_studio_widgets;

use dazzle_capture_studio_widgets::{
    canonical_digest, classes_for, forbidden_label, validate_declaration, version_number,
    well_formed_stable_id, BindingError, CaptureStudioState, PadCommandOutcome, ProductMode,
    SceneTransition, SourceEntry, SourceKind, StudioCommandOutcome, StreamDeckPadState, TallyState,
    VideoCodec, CAPTURE_STUDIO_COMMANDS, CAPTURE_STUDIO_DOCUMENT_PATH, CAPTURE_STUDIO_FIELDS,
    CAPTURE_STUDIO_SOURCE, CAPTURE_STUDIO_WIDGET, CONTROL_VALUES, FORBIDDEN_USER_TOKENS,
    NODE_TYPES, REPLAY_WINDOW_DEFAULT_SECONDS, REPLAY_WINDOW_MAX_SECONDS,
    REPLAY_WINDOW_MIN_SECONDS, STREAM_DECK_PAD_COMMANDS, STREAM_DECK_PAD_DOCUMENT_PATH,
    STREAM_DECK_PAD_SOURCE, STREAM_DECK_PAD_WIDGET, USER_TEXT_KEYS, WIDGET_SLOT_CATALOG,
};
use serde_json::Value;

// ---------------------------------------------------------------------------
// Declaration walkers
// ---------------------------------------------------------------------------

/// Every node of an object tree, in tree order.
fn nodes_of(tree: &Value) -> Vec<&Value> {
    let mut out = Vec::new();
    fn walk<'a>(node: &'a Value, out: &mut Vec<&'a Value>) {
        out.push(node);
        if let Some(children) = node.get("children").and_then(|v| v.as_array()) {
            for child in children {
                walk(child, out);
            }
        }
    }
    walk(tree, &mut out);
    out
}

/// The node whose properties carry both product modes.
fn mode_node_of(tree: &Value) -> &Value {
    nodes_of(tree)
        .into_iter()
        .find(|node| {
            node.get("properties")
                .and_then(|properties| properties.get("modes"))
                .and_then(|modes| modes.as_array())
                .map(|modes| {
                    modes.iter().any(|mode| mode == "basic")
                        && modes.iter().any(|mode| mode == "professional")
                })
                .unwrap_or(false)
        })
        .expect("the declaration carries a Basic and Professional mode state")
}

/// The sorted strings of a flat string array.
fn sorted_strings(value: Option<&Value>) -> Vec<String> {
    let mut out: Vec<String> = value
        .and_then(|v| v.as_array())
        .map(|items| {
            items
                .iter()
                .filter_map(|item| item.as_str().map(str::to_owned))
                .collect()
        })
        .unwrap_or_default();
    out.sort();
    out
}

// ---------------------------------------------------------------------------
// The declarations
// ---------------------------------------------------------------------------

#[test]
fn capture_studio_declaration_validates_against_the_binding() {
    let document = dazzle_capture_studio_widgets::capture_studio_declaration()
        .expect("the capture studio declaration validates");
    assert_eq!(
        document.get("id").and_then(|v| v.as_str()),
        Some(CAPTURE_STUDIO_WIDGET)
    );
    assert_eq!(
        document.get("title").and_then(|v| v.as_str()),
        Some("Capture Studio")
    );
    // The stored digest binds the body: the canonical digest of the embedded
    // source recomputes to the stored value.
    let stored = document
        .get("content_digest")
        .and_then(|v| v.as_str())
        .expect("the declaration carries a content digest");
    assert_eq!(canonical_digest(CAPTURE_STUDIO_SOURCE), stored);
}

#[test]
fn stream_deck_pad_declaration_validates_against_the_binding() {
    let document = dazzle_capture_studio_widgets::stream_deck_pad_declaration()
        .expect("the macro pad declaration validates");
    assert_eq!(
        document.get("id").and_then(|v| v.as_str()),
        Some(STREAM_DECK_PAD_WIDGET)
    );
    assert_eq!(
        document.get("title").and_then(|v| v.as_str()),
        Some("Stream Deck Pad")
    );
    let stored = document
        .get("content_digest")
        .and_then(|v| v.as_str())
        .expect("the declaration carries a content digest");
    assert_eq!(canonical_digest(STREAM_DECK_PAD_SOURCE), stored);
}

#[test]
fn a_tampered_digest_is_refused() {
    let mut document: Value =
        serde_json::from_str(CAPTURE_STUDIO_SOURCE).expect("the declaration parses");
    document["content_digest"] = Value::from(format!("sha256:{}", "0".repeat(64)));
    let tampered = serde_json::to_string(&document).expect("the tampered body serializes");
    let error = validate_declaration(
        &tampered,
        CAPTURE_STUDIO_WIDGET,
        &CAPTURE_STUDIO_COMMANDS,
    )
    .expect_err("the tampered digest is refused");
    assert!(
        matches!(error, BindingError::Digest { .. }),
        "the refusal names the digest: {error}"
    );
}

#[test]
fn a_tampered_body_breaks_the_digest() {
    let tampered = CAPTURE_STUDIO_SOURCE.replacen("Capture Studio", "Capture Studio Pro", 1);
    assert_ne!(
        canonical_digest(&tampered),
        CAPTURE_STUDIO_SOURCE
            .parse::<Value>()
            .expect("parses")
            .get("content_digest")
            .and_then(|v| v.as_str())
            .expect("carries a digest"),
        "the canonical digest binds the whole body"
    );
    let error = validate_declaration(
        &tampered,
        CAPTURE_STUDIO_WIDGET,
        &CAPTURE_STUDIO_COMMANDS,
    )
    .expect_err("the tampered body is refused");
    assert!(
        matches!(error, BindingError::Digest { .. }),
        "the refusal names the digest: {error}"
    );
}

#[test]
fn both_declarations_carry_the_five_positional_slots() {
    for (source, widget) in [
        (CAPTURE_STUDIO_SOURCE, CAPTURE_STUDIO_WIDGET),
        (STREAM_DECK_PAD_SOURCE, STREAM_DECK_PAD_WIDGET),
    ] {
        let document: Value =
            serde_json::from_str(source).unwrap_or_else(|e| panic!("{widget} parses: {e}"));
        let slots = document
            .get("slots")
            .and_then(|v| v.as_array())
            .unwrap_or_else(|| panic!("{widget} carries a slots array"));
        assert_eq!(slots.len(), WIDGET_SLOT_CATALOG.len(), "{widget} slot count");
        for (index, want) in WIDGET_SLOT_CATALOG.iter().enumerate() {
            let got = &slots[index];
            assert_eq!(
                got.get("id").and_then(|v| v.as_str()),
                Some(want.id),
                "{widget} slot {index} answers to the catalog slot in order"
            );
            assert_eq!(
                got.get("type").and_then(|v| v.as_str()),
                Some(want.slot_type),
                "{widget} slot {:?} carries the catalog type",
                want.id
            );
            let mut want_nesting: Vec<String> =
                want.allowed_nesting.iter().map(|s| s.to_string()).collect();
            want_nesting.sort();
            assert_eq!(
                sorted_strings(got.get("allowed_nesting")),
                want_nesting,
                "{widget} slot {:?} allows the catalog nesting",
                want.id
            );
            assert_eq!(
                got.get("min_count").and_then(|v| v.as_u64()),
                Some(want.min_count),
                "{widget} slot {:?} carries the catalog minimum",
                want.id
            );
            assert_eq!(
                got.get("max_count").and_then(|v| v.as_u64()),
                Some(want.max_count),
                "{widget} slot {:?} carries the catalog maximum",
                want.id
            );
            assert_eq!(
                got.get("optional").and_then(|v| v.as_bool()),
                Some(want.optional),
                "{widget} slot {:?} carries the catalog optional flag",
                want.id
            );
            assert_eq!(
                got.get("order").and_then(|v| v.as_u64()),
                Some(want.order),
                "{widget} slot {:?} carries the catalog order",
                want.id
            );
        }
        // The host contract names the same catalog and the same five slots.
        let catalog = document
            .get("host_contract")
            .and_then(|host| host.get("slot_catalog"))
            .expect("the host contract carries a slot catalog");
        assert_eq!(
            catalog.get("catalog").and_then(|v| v.as_str()),
            Some("slot_catalog.widget")
        );
        assert_eq!(catalog.get("schema_version").and_then(|v| v.as_u64()), Some(2));
        // The host contract binds the catalog's five slots, in order.
        let bound: Vec<String> = catalog
            .get("slots")
            .and_then(|v| v.as_array())
            .map(|items| {
                items
                    .iter()
                    .filter_map(|item| item.as_str().map(str::to_owned))
                    .collect()
            })
            .unwrap_or_default();
        assert_eq!(
            bound,
            WIDGET_SLOT_CATALOG
                .iter()
                .map(|slot| slot.id.to_owned())
                .collect::<Vec<_>>()
        );
    }
}

#[test]
fn both_declarations_carry_basic_and_professional_mode_states() {
    for (source, widget) in [
        (CAPTURE_STUDIO_SOURCE, CAPTURE_STUDIO_WIDGET),
        (STREAM_DECK_PAD_SOURCE, STREAM_DECK_PAD_WIDGET),
    ] {
        let document: Value =
            serde_json::from_str(source).unwrap_or_else(|e| panic!("{widget} parses: {e}"));
        let matrix: Vec<&str> = document
            .get("state_matrix")
            .and_then(|v| v.as_array())
            .unwrap_or_else(|| panic!("{widget} carries a state matrix"))
            .iter()
            .filter_map(|state| state.as_str())
            .collect();
        assert!(matrix.contains(&"basic"), "{widget} state matrix carries basic");
        assert!(
            matrix.contains(&"professional"),
            "{widget} state matrix carries professional"
        );
        let mode_node = mode_node_of(&document["object_tree"]);
        assert_eq!(
            mode_node
                .get("properties")
                .and_then(|properties| properties.get("control"))
                .and_then(|v| v.as_str()),
            Some("exclusive_pair"),
            "{widget} mode state is an exclusive pair"
        );
        let children = mode_node
            .get("children")
            .and_then(|v| v.as_array())
            .expect("the mode state carries toggles");
        for mode in ["basic", "professional"] {
            let carried = children.iter().any(|child| {
                child.get("properties")
                    .and_then(|properties| properties.get("mode"))
                    .and_then(|v| v.as_str())
                    == Some(mode)
            });
            assert!(carried, "{widget} mode state carries the {mode:?} toggle");
        }
    }
}

#[test]
fn every_declared_command_is_one_the_binding_answers() {
    for (source, widget, commands) in [
        (
            CAPTURE_STUDIO_SOURCE,
            CAPTURE_STUDIO_WIDGET,
            CAPTURE_STUDIO_COMMANDS.as_slice(),
        ),
        (
            STREAM_DECK_PAD_SOURCE,
            STREAM_DECK_PAD_WIDGET,
            STREAM_DECK_PAD_COMMANDS.as_slice(),
        ),
    ] {
        let document: Value =
            serde_json::from_str(source).unwrap_or_else(|e| panic!("{widget} parses: {e}"));
        let mut declared = Vec::new();
        for node in nodes_of(&document["object_tree"]) {
            if let Some(command) = node
                .get("properties")
                .and_then(|properties| properties.get("command"))
                .and_then(|v| v.as_str())
            {
                assert!(
                    commands.contains(&command),
                    "{widget} declares the command {command:?}, which the binding answers"
                );
                declared.push(command);
            }
        }
        assert!(!declared.is_empty(), "{widget} declares at least one command");
    }
    // The capture studio's live buttons are the record, the stream and the
    // replay save.
    let document: Value =
        serde_json::from_str(CAPTURE_STUDIO_SOURCE).expect("the capture studio parses");
    let action_commands: Vec<&str> = nodes_of(&document["object_tree"])
        .into_iter()
        .filter(|node| node.get("slot").and_then(|v| v.as_str()) == Some("actions"))
        .filter_map(|node| {
            node.get("properties")
                .and_then(|properties| properties.get("command"))
                .and_then(|v| v.as_str())
        })
        .collect();
    assert_eq!(
        action_commands,
        vec!["start_capture", "start_stream", "save_replay_clip"],
        "the capture studio's live buttons are record, stream and replay save"
    );
    // The macro pad's triggers are the playbook run and the instant clip.
    let document: Value =
        serde_json::from_str(STREAM_DECK_PAD_SOURCE).expect("the macro pad parses");
    let action_commands: Vec<&str> = nodes_of(&document["object_tree"])
        .into_iter()
        .filter(|node| node.get("slot").and_then(|v| v.as_str()) == Some("actions"))
        .filter_map(|node| {
            node.get("properties")
                .and_then(|properties| properties.get("command"))
                .and_then(|v| v.as_str())
        })
        .collect();
    assert_eq!(
        action_commands,
        vec!["run_playbook", "save_replay_clip"],
        "the macro pad's triggers are the playbook and the instant clip"
    );
}

#[test]
fn every_declared_data_contract_is_one_the_declaration_carries() {
    for source in [CAPTURE_STUDIO_SOURCE, STREAM_DECK_PAD_SOURCE] {
        let document: Value = serde_json::from_str(source).expect("the declaration parses");
        let carried: Vec<&str> = document
            .get("data_contracts")
            .and_then(|v| v.as_array())
            .expect("the declaration carries data contracts")
            .iter()
            .filter_map(|contract| contract.as_str())
            .collect();
        for node in nodes_of(&document["object_tree"]) {
            if let Some(contract) = node
                .get("properties")
                .and_then(|properties| properties.get("data_contract"))
                .and_then(|v| v.as_str())
            {
                assert!(
                    carried.contains(&contract),
                    "the node reads the contract {contract:?}, which the declaration carries"
                );
            }
        }
        // The status surface binds the status contract.
        let status_contract: Vec<&str> = nodes_of(&document["object_tree"])
            .into_iter()
            .filter(|node| node.get("slot").and_then(|v| v.as_str()) == Some("status"))
            .filter_map(|node| {
                node.get("properties")
                    .and_then(|properties| properties.get("data_contract"))
                    .and_then(|v| v.as_str())
            })
            .collect();
        assert_eq!(status_contract.len(), 1, "the status slot holds one surface");
        let contract = status_contract[0];
        assert!(
            contract.ends_with(".status"),
            "the status surface binds the status contract, not the state"
        );
    }
}

#[test]
fn drawn_text_is_neutral_and_versionless() {
    for source in [CAPTURE_STUDIO_SOURCE, STREAM_DECK_PAD_SOURCE] {
        let document: Value = serde_json::from_str(source).expect("the declaration parses");
        let mut checked = 0usize;
        for node in nodes_of(&document["object_tree"]) {
            for scope in ["properties", "semantics"] {
                if let Some(entries) = node.get(scope).and_then(|v| v.as_object()) {
                    for (key, value) in entries {
                        if !USER_TEXT_KEYS.contains(&key.as_str()) {
                            continue;
                        }
                        let Some(text) = value.as_str() else {
                            continue;
                        };
                        assert_eq!(
                            forbidden_label(text),
                            None,
                            "the drawn text {text:?} carries a forbidden name"
                        );
                        assert_eq!(
                            version_number(text),
                            None,
                            "the drawn text {text:?} carries a version number"
                        );
                        checked += 1;
                    }
                }
            }
        }
        assert!(checked > 10, "the walk finds the drawn text it checks");
        for key in ["title", "description"] {
            let text = document
                .get(key)
                .and_then(|v| v.as_str())
                .expect("the declaration carries the field");
            assert_eq!(forbidden_label(text), None, "the {key} is neutral");
            assert_eq!(version_number(text), None, "the {key} carries no version");
        }
    }
}

#[test]
fn the_label_rule_finds_every_forbidden_token() {
    for token in FORBIDDEN_USER_TOKENS {
        assert!(
            forbidden_label(token).is_some(),
            "the rule finds the forbidden token {token:?}"
        );
    }
    for label in [
        "Capture Studio",
        "Stream Deck Pad",
        "Constant Frame Rate",
        "Multi-track Audio",
        "Scene Transition",
        "Basic Mode",
        "Professional Mode",
        "Record",
        "Instant Clip",
        "Replay Save",
    ] {
        assert_eq!(
            forbidden_label(label),
            None,
            "the drawn label {label:?} carries no forbidden name"
        );
    }
}

#[test]
fn the_version_rule_finds_versions_and_leaves_labels_alone() {
    assert_eq!(version_number("version 3.0").as_deref(), Some("3.0"));
    assert_eq!(version_number("the v3.0 format").as_deref(), Some("3.0"));
    assert_eq!(version_number("Version 12.5.1").as_deref(), Some("12.5.1"));
    for label in [
        "Capture Studio",
        "Frame Rate",
        "Stream Deck Pad",
        "Multi-track Audio",
        "SDI",
    ] {
        assert_eq!(
            version_number(label),
            None,
            "the drawn label {label:?} carries no version"
        );
    }
}

#[test]
fn the_stable_identifier_rule_accepts_well_formed_identifiers() {
    assert!(well_formed_stable_id("0aa33812-d2fb-5cda-9c7c-0f8f1c698666"));
    assert!(well_formed_stable_id("4e968ffe-3bec-50f6-b17b-bc09fffe12f7"));
    assert!(!well_formed_stable_id("not-an-identifier"));
    assert!(!well_formed_stable_id("0aa33812-d2fb-5cda-9c7c-0f8f1c69866"));
    assert!(!well_formed_stable_id("0aa33812d2fb-5cda-9c7c-0f8f1c698666"));
    assert!(!well_formed_stable_id("0aa33812-d2fb-5cda-9c7c-0f8f1c6986666"));
}

#[test]
fn the_node_vocabulary_covers_every_declared_node() {
    for source in [CAPTURE_STUDIO_SOURCE, STREAM_DECK_PAD_SOURCE] {
        let document: Value = serde_json::from_str(source).expect("the declaration parses");
        for node in nodes_of(&document["object_tree"]) {
            let node_type = node
                .get("type")
                .and_then(|v| v.as_str())
                .expect("the node carries a type");
            assert!(
                NODE_TYPES.contains(&node_type),
                "the node type {node_type:?} is in the vocabulary"
            );
            let class = node
                .get("widget_class")
                .and_then(|v| v.as_str())
                .expect("the node carries a class");
            assert!(
                classes_for(node_type).contains(&class),
                "the class {class:?} belongs to the type {node_type:?}"
            );
        }
    }
    assert!(CONTROL_VALUES.contains(&"exclusive_pair"));
    assert!(CONTROL_VALUES.contains(&"bounded_collection"));
}

// ---------------------------------------------------------------------------
// The capture studio engine
// ---------------------------------------------------------------------------

#[test]
fn the_source_selector_selects_by_name_index_and_wraps() {
    // The source family vocabulary is the declaration's vocabulary.
    assert_eq!(SourceKind::Screen.label(), "screen");
    assert_eq!(SourceKind::Window.label(), "window");
    assert_eq!(SourceKind::Camera.label(), "camera");
    assert_eq!(SourceKind::Microphone.label(), "microphone");
    assert_eq!(SourceKind::Media.label(), "media");
    assert_eq!(SourceKind::Sdi.label(), "sdi");
    assert_eq!(SourceKind::Color.label(), "color");
    assert_eq!(SourceKind::parse("screen"), Some(SourceKind::Screen));
    assert_eq!(SourceKind::parse("sdi"), Some(SourceKind::Sdi));
    assert_eq!(SourceKind::parse("hue"), None);
    let mut studio = CaptureStudioState::new();
    assert_eq!(studio.source_count(), 7);
    assert_eq!(studio.selected_source().name, "Screen");
    studio.select_source_named("Camera").expect("the source is taken");
    assert_eq!(studio.selected_source().name, "Camera");
    studio.select_source(5).expect("the source is taken");
    assert_eq!(studio.selected_source().name, "SDI");
    assert_eq!(studio.selected_source_index(), 5);
    studio.select_next_source().expect("the source is taken");
    assert_eq!(studio.selected_source().name, "Color");
    studio.select_next_source().expect("the source wraps");
    assert_eq!(studio.selected_source().name, "Screen");
    studio.select_previous_source().expect("the source is taken");
    assert_eq!(studio.selected_source().name, "Color");
    let error = studio.select_source(99).expect_err("the index is refused");
    assert!(matches!(error, BindingError::Engine { .. }));
    let error = studio
        .select_source_named("No such source")
        .expect_err("the name is refused");
    assert!(matches!(error, BindingError::Engine { .. }));
}

#[test]
fn the_rescan_keeps_the_selection_by_name() {
    let mut studio = CaptureStudioState::new();
    studio.select_source_named("Camera").expect("the source is taken");
    // The re-discovery keeps the selection by name while it still reports it.
    studio.rescan();
    assert_eq!(studio.selected_source().name, "Camera");
    let discovered = vec![
        SourceEntry {
            kind: SourceKind::Camera,
            name: "Camera".to_owned(),
        },
        SourceEntry {
            kind: SourceKind::Sdi,
            name: "SDI 2".to_owned(),
        },
    ];
    studio
        .rescan_sources(discovered)
        .expect("the rescan lands");
    assert_eq!(studio.source_count(), 2);
    assert_eq!(
        studio.selected_source().name,
        "Camera",
        "the selection survives a rescan that still reports it"
    );
    let discovered = vec![SourceEntry {
        kind: SourceKind::Sdi,
        name: "SDI 3".to_owned(),
    }];
    studio.rescan_sources(discovered).expect("the rescan lands");
    assert_eq!(
        studio.selected_source_index(),
        0,
        "the selection falls to the first source when the rescan drops it"
    );
    let error = studio
        .rescan_sources(Vec::new())
        .expect_err("an empty rescan is refused");
    assert!(matches!(error, BindingError::Engine { .. }));
    // Once the name is gone, the re-discovery falls to the first source.
    studio.rescan();
    assert_eq!(studio.selected_source_index(), 0);
    assert_eq!(studio.selected_source().name, "Screen");
}

#[test]
fn the_frame_rate_and_bitrate_carry_no_ceiling() {
    let mut studio = CaptureStudioState::new();
    // The default is a real rate, and any rate above zero is accepted.
    assert_eq!(studio.frame_rate(), 30);
    assert_eq!(studio.bitrate_kbps(), 8_000);
    for fps in [1u32, 24, 60, 120, 240, 360, 1_000, u32::MAX] {
        studio.set_frame_rate(fps).expect("the rate is accepted");
        assert_eq!(studio.frame_rate(), fps);
    }
    for kbps in [1u64, 1_500, 8_000, 50_000, 250_000, 1_000_000, u64::MAX] {
        studio.set_bitrate_kbps(kbps).expect("the rate is accepted");
        assert_eq!(studio.bitrate_kbps(), kbps);
    }
    let error = studio.set_frame_rate(0).expect_err("zero is refused");
    assert!(matches!(error, BindingError::Engine { .. }));
    let error = studio.set_bitrate_kbps(0).expect_err("zero is refused");
    assert!(matches!(error, BindingError::Engine { .. }));
}

#[test]
fn basic_mode_holds_the_capture_controls() {
    let mut studio = CaptureStudioState::new();
    assert_eq!(studio.mode(), ProductMode::Professional);
    studio.set_mode(ProductMode::Basic);
    assert_eq!(studio.mode(), ProductMode::Basic);
    // Every control the engine holds is refused in Basic mode.
    assert!(matches!(
        studio.set_frame_rate(60),
        Err(BindingError::Engine { .. })
    ));
    assert!(matches!(
        studio.set_bitrate_kbps(12_000),
        Err(BindingError::Engine { .. })
    ));
    assert!(matches!(
        studio.set_codec(VideoCodec::Av1),
        Err(BindingError::Engine { .. })
    ));
    assert!(matches!(
        studio.set_constant_frame_rate(true),
        Err(BindingError::Engine { .. })
    ));
    assert!(matches!(
        studio.set_multi_track_audio(true),
        Err(BindingError::Engine { .. })
    ));
    assert!(matches!(
        studio.set_transition(SceneTransition::Fade),
        Err(BindingError::Engine { .. })
    ));
    assert!(matches!(
        studio.select_source(1),
        Err(BindingError::Engine { .. })
    ));
    assert!(matches!(
        studio.select_source_named("Camera"),
        Err(BindingError::Engine { .. })
    ));
    assert!(matches!(
        studio.select_next_source(),
        Err(BindingError::Engine { .. })
    ));
    assert!(matches!(
        studio.select_previous_source(),
        Err(BindingError::Engine { .. })
    ));
    // The live operations and the mode itself stay open in Basic mode.
    studio.start_recording().expect("the capture starts");
    studio.stop_recording().expect("the capture stops");
    studio.start_streaming().expect("the stream starts");
    studio.stop_streaming().expect("the stream stops");
    // Professional mode carries the controls again.
    studio.set_mode(ProductMode::Professional);
    studio.set_frame_rate(60).expect("the rate is accepted");
    studio.set_codec(VideoCodec::Av1).expect("the codec is accepted");
    studio.select_source(2).expect("the source is taken");
    assert_eq!(studio.frame_rate(), 60);
    assert_eq!(studio.codec(), VideoCodec::Av1);
    assert_eq!(studio.selected_source().name, "Camera");
}

#[test]
fn the_codec_cfr_audio_and_transition_controls_move_the_state() {
    let mut studio = CaptureStudioState::new();
    assert_eq!(studio.codec(), VideoCodec::Hevc);
    studio.set_codec(VideoCodec::H264).expect("the codec moves");
    assert_eq!(studio.codec(), VideoCodec::H264);
    studio.set_codec(VideoCodec::Av1).expect("the codec moves");
    assert_eq!(studio.codec(), VideoCodec::Av1);
    assert_eq!(VideoCodec::H264.label(), "h264");
    assert_eq!(VideoCodec::Hevc.label(), "hevc");
    assert_eq!(VideoCodec::Av1.label(), "av1");
    assert_eq!(VideoCodec::parse("h264"), Some(VideoCodec::H264));
    assert_eq!(VideoCodec::parse("hevc"), Some(VideoCodec::Hevc));
    assert_eq!(VideoCodec::parse("av1"), Some(VideoCodec::Av1));
    assert_eq!(VideoCodec::parse("vp9"), None);

    assert!(!studio.constant_frame_rate());
    studio
        .set_constant_frame_rate(true)
        .expect("the switch moves");
    assert!(studio.constant_frame_rate());
    studio
        .set_constant_frame_rate(false)
        .expect("the switch moves");
    assert!(!studio.constant_frame_rate());

    assert!(!studio.multi_track_audio());
    assert_eq!(studio.audio_tracks().len(), 1);
    studio
        .set_multi_track_audio(true)
        .expect("the toggle moves");
    assert!(studio.multi_track_audio());
    assert_eq!(studio.audio_tracks().len(), 2);
    studio
        .set_multi_track_audio(false)
        .expect("the toggle moves");
    assert!(!studio.multi_track_audio());
    assert_eq!(studio.audio_tracks().len(), 1);

    assert_eq!(studio.transition(), SceneTransition::Cut);
    studio
        .set_transition(SceneTransition::LumaWipe)
        .expect("the transition moves");
    assert_eq!(studio.transition(), SceneTransition::LumaWipe);
    assert_eq!(SceneTransition::Cut.label(), "cut");
    assert_eq!(SceneTransition::Fade.label(), "fade");
    assert_eq!(SceneTransition::Swipe.label(), "swipe");
    assert_eq!(SceneTransition::LumaWipe.label(), "luma_wipe");
    assert_eq!(SceneTransition::parse("cut"), Some(SceneTransition::Cut));
    assert_eq!(
        SceneTransition::parse("luma_wipe"),
        Some(SceneTransition::LumaWipe)
    );
    assert_eq!(SceneTransition::parse("dissolve"), None);
}

#[test]
fn the_record_and_stream_buttons_drive_the_state_machine() {
    let mut studio = CaptureStudioState::new();
    assert!(!studio.recording());
    assert!(!studio.streaming());
    studio.select_source_named("Camera").expect("the source is taken");
    studio.set_frame_rate(60).expect("the rate is accepted");
    studio
        .set_multi_track_audio(true)
        .expect("the toggle moves");
    studio.start_recording().expect("the capture starts");
    assert!(studio.recording());
    let error = studio.start_recording().expect_err("the double start is refused");
    assert!(matches!(error, BindingError::Engine { .. }));
    let receipt = studio.stop_recording().expect("the capture stops");
    assert!(!studio.recording());
    assert_eq!(receipt.source, "Camera");
    assert_eq!(receipt.codec, VideoCodec::Hevc);
    assert_eq!(receipt.frame_rate, 60);
    assert!(receipt.multi_track_audio);
    let error = studio.stop_recording().expect_err("the double stop is refused");
    assert!(matches!(error, BindingError::Engine { .. }));

    studio.start_streaming().expect("the stream starts");
    assert!(studio.streaming());
    let error = studio.start_streaming().expect_err("the double start is refused");
    assert!(matches!(error, BindingError::Engine { .. }));
    let receipt = studio.stop_streaming().expect("the stream stops");
    assert!(!studio.streaming());
    assert_eq!(receipt.source, "Camera");
    let error = studio.stop_streaming().expect_err("the double stop is refused");
    assert!(matches!(error, BindingError::Engine { .. }));
    // Record and stream run independently.
    studio.start_recording().expect("the capture starts");
    studio.start_streaming().expect("the stream starts");
    assert!(studio.recording() && studio.streaming());
    studio.stop_recording().expect("the capture stops");
    assert!(studio.recording() == false && studio.streaming() == true);
}

#[test]
fn the_replay_clip_window_has_bounds_and_the_empty_ring_is_honest() {
    let mut studio = CaptureStudioState::new();
    assert_eq!(REPLAY_WINDOW_MIN_SECONDS, 30);
    assert_eq!(REPLAY_WINDOW_MAX_SECONDS, 86_400);
    assert_eq!(REPLAY_WINDOW_DEFAULT_SECONDS, 60);
    assert_eq!(studio.retention_window_seconds(), REPLAY_WINDOW_MIN_SECONDS);
    // The window bounds are refused outside, accepted on the edges.
    assert!(matches!(
        studio.save_replay_clip(29),
        Err(BindingError::Engine { .. })
    ));
    assert!(matches!(
        studio.save_replay_clip(86_401),
        Err(BindingError::Engine { .. })
    ));
    let clip = studio.save_replay_clip(30).expect("the edge is accepted");
    assert_eq!(clip.requested_seconds, 30);
    assert!(!clip.retention_grown, "the window already holds thirty seconds");
    // A press on an empty ring saves an empty clip and says so honestly.
    assert!(clip.empty);
    assert_eq!(clip.packet_count, 0);
    // The retention window grows to hold a longer request.
    let clip = studio.save_replay_clip(120).expect("the longer window is accepted");
    assert!(clip.retention_grown);
    assert_eq!(studio.retention_window_seconds(), 120);
    let clip = studio.save_replay_clip(60).expect("the shorter window is accepted");
    assert!(!clip.retention_grown, "the ring already holds the longer window");
    assert_eq!(studio.retention_window_seconds(), 120);
    // The ring carries what the capture loop feeds it.
    studio.retain(100, 5_000);
    studio.retain(50, 2_500);
    let clip = studio
        .save_replay_clip(REPLAY_WINDOW_DEFAULT_SECONDS)
        .expect("the clip is saved");
    assert_eq!(clip.packet_count, 150);
    assert_eq!(clip.byte_count, 7_500);
    assert!(!clip.empty);
    assert_eq!(studio.last_clip().map(|clip| clip.packet_count), Some(150));
}

#[test]
fn the_studio_binding_answers_every_command_it_declares() {
    let mut studio = CaptureStudioState::new();
    assert_eq!(
        studio
            .run_command("select_source", Some("Camera"))
            .expect("the command lands"),
        StudioCommandOutcome::SourceSelected {
            name: "Camera".to_owned()
        }
    );
    assert_eq!(
        studio
            .run_command("select_next_source", None)
            .expect("the command lands"),
        StudioCommandOutcome::SourceSelected {
            name: "Microphone".to_owned()
        }
    );
    assert_eq!(
        studio
            .run_command("select_previous_source", None)
            .expect("the command lands"),
        StudioCommandOutcome::SourceSelected {
            name: "Camera".to_owned()
        }
    );
    assert!(matches!(
        studio.run_command("rescan_sources", None).expect("the command lands"),
        StudioCommandOutcome::SourcesRescanned { count: 7 }
    ));
    assert_eq!(
        studio
            .run_command("select_codec", Some("av1"))
            .expect("the command lands"),
        StudioCommandOutcome::CodecSelected {
            codec: VideoCodec::Av1
        }
    );
    assert_eq!(
        studio
            .run_command("set_constant_frame_rate", Some("on"))
            .expect("the command lands"),
        StudioCommandOutcome::ConstantFrameRateSet { on: true }
    );
    assert_eq!(
        studio
            .run_command("set_multi_track_audio", Some("on"))
            .expect("the command lands"),
        StudioCommandOutcome::MultiTrackAudioSet { on: true }
    );
    assert_eq!(
        studio
            .run_command("select_transition", Some("fade"))
            .expect("the command lands"),
        StudioCommandOutcome::TransitionSelected {
            transition: SceneTransition::Fade
        }
    );
    assert_eq!(
        studio.run_command("start_capture", None).expect("the command lands"),
        StudioCommandOutcome::RecordingStarted
    );
    assert!(matches!(
        studio.run_command("stop_capture", None).expect("the command lands"),
        StudioCommandOutcome::RecordingStopped { .. }
    ));
    assert_eq!(
        studio.run_command("start_stream", None).expect("the command lands"),
        StudioCommandOutcome::StreamingStarted
    );
    assert!(matches!(
        studio.run_command("stop_stream", None).expect("the command lands"),
        StudioCommandOutcome::StreamingStopped { .. }
    ));
    studio.retain(10, 500);
    let outcome = studio
        .run_command("save_replay_clip", Some("45"))
        .expect("the command lands");
    match outcome {
        StudioCommandOutcome::ClipSaved { receipt } => {
            assert_eq!(receipt.requested_seconds, 45);
            assert_eq!(receipt.packet_count, 10);
        }
        other => panic!("the command saves a clip: {other:?}"),
    }
    // The default window applies when the command carries no parameter.
    studio.retain(5, 250);
    match studio
        .run_command("save_replay_clip", None)
        .expect("the command lands")
    {
        StudioCommandOutcome::ClipSaved { receipt } => {
            assert_eq!(receipt.requested_seconds, REPLAY_WINDOW_DEFAULT_SECONDS);
        }
        other => panic!("the command saves a clip: {other:?}"),
    }
    // A command the binding does not answer is refused.
    assert!(matches!(
        studio.run_command("start_the_thing", None),
        Err(BindingError::Engine { .. })
    ));
    // A command that needs a parameter refuses its absence.
    assert!(matches!(
        studio.run_command("select_source", None),
        Err(BindingError::Engine { .. })
    ));
    // A command with a bad parameter is refused.
    assert!(matches!(
        studio.run_command("select_codec", Some("vp9")),
        Err(BindingError::Engine { .. })
    ));
}

// ---------------------------------------------------------------------------
// The macro pad engine
// ---------------------------------------------------------------------------

#[test]
fn the_macro_grid_is_configurable_without_a_cap() {
    let mut pad = StreamDeckPadState::new();
    // The default grid is the declaration's three by five.
    assert_eq!(pad.grid_size(), (3, 5));
    assert_eq!(pad.key_count(), 15);
    // One row and one column is the smallest grid; no cap stands above it.
    for (rows, columns) in [(1usize, 1usize), (4, 6), (16, 32), (100, 200)] {
        pad.configure_grid(rows, columns)
            .expect("the grid is configured");
        assert_eq!(pad.grid_size(), (rows, columns));
        assert_eq!(pad.key_count(), rows * columns);
        assert_eq!(pad.keys().len(), rows * columns);
    }
    // A zero row or column is refused.
    assert!(matches!(
        pad.configure_grid(0, 5),
        Err(BindingError::Engine { .. })
    ));
    assert!(matches!(
        pad.configure_grid(3, 0),
        Err(BindingError::Engine { .. })
    ));
    // A resize keeps the keys that already exist and fills the new keys.
    pad.configure_grid(3, 5).expect("the grid is configured");
    pad.assign(0, "Record", "start_capture")
        .expect("the key is assigned");
    pad.assign(4, "Clip", "save_replay_clip")
        .expect("the key is assigned");
    pad.set_tally(4, TallyState::OnAir).expect("the tally moves");
    pad.configure_grid(5, 3).expect("the grid is configured");
    assert_eq!(pad.key_count(), 15);
    assert_eq!(pad.key(0).expect("the key exists").label, "Record");
    assert_eq!(
        pad.key(0).expect("the key exists").command.as_deref(),
        Some("start_capture")
    );
    assert_eq!(pad.key(4).expect("the key exists").label, "Clip");
    assert_eq!(pad.tally(4).expect("the key exists"), TallyState::OnAir);
    // The new keys carry the default label and no command.
    let last = pad.key(14).expect("the key exists");
    assert_eq!(last.label, "Key 15");
    assert_eq!(last.command, None);
}

#[test]
fn the_macro_key_assignment_and_press_fire_the_binding() {
    let mut pad = StreamDeckPadState::new();
    // An empty label and an unknown command are refused.
    assert!(matches!(
        pad.assign(0, "  ", "start_capture"),
        Err(BindingError::Engine { .. })
    ));
    assert!(matches!(
        pad.assign(0, "Record", "start_the_thing"),
        Err(BindingError::Engine { .. })
    ));
    assert!(matches!(
        pad.assign(99, "Record", "start_capture"),
        Err(BindingError::Engine { .. })
    ));
    pad.assign(0, "Record", "start_capture")
        .expect("the key is assigned");
    let key = pad.key(0).expect("the key exists");
    assert_eq!(key.label, "Record");
    assert_eq!(key.command.as_deref(), Some("start_capture"));
    // An unassigned key reports no command.
    assert!(matches!(pad.press(1), Err(BindingError::Engine { .. })));
    // A key beyond the grid is refused.
    assert!(matches!(pad.press(99), Err(BindingError::Engine { .. })));
    // A pad command fires through the press.
    pad.register_playbook("Live Op").expect("the playbook is registered");
    pad.assign(1, "Playbook", "run_playbook")
        .expect("the key is assigned");
    // The trigger refuses while no playbook is selected.
    assert!(matches!(pad.press(1), Err(BindingError::Engine { .. })));
    pad.select_playbook("Live Op").expect("the playbook is selected");
    match pad.press(1).expect("the key fires") {
        PadCommandOutcome::PlaybookRun { receipt } => {
            assert_eq!(receipt.name, "Live Op");
        }
        other => panic!("the key runs the playbook: {other:?}"),
    }
    // A studio command forwards to the studio.
    pad.assign(2, "Capture", "start_capture")
        .expect("the key is assigned");
    assert_eq!(
        pad.press(2).expect("the key fires"),
        PadCommandOutcome::CommandForwarded {
            command: "start_capture".to_owned()
        }
    );
}

#[test]
fn the_tally_state_mirrors_the_live_state() {
    let mut pad = StreamDeckPadState::new();
    assert_eq!(pad.tally(0).expect("the key exists"), TallyState::Off);
    assert_eq!(TallyState::OnAir.label(), "on_air");
    assert_eq!(TallyState::Preview.label(), "preview");
    assert_eq!(TallyState::Off.label(), "off");
    assert_eq!(TallyState::parse("on_air"), Some(TallyState::OnAir));
    assert_eq!(TallyState::parse("preview"), Some(TallyState::Preview));
    assert_eq!(TallyState::parse("off"), Some(TallyState::Off));
    assert_eq!(TallyState::parse("live"), None);
    pad.set_tally(0, TallyState::OnAir)
        .expect("the tally moves");
    pad.set_tally(1, TallyState::Preview)
        .expect("the tally moves");
    assert_eq!(pad.tally(0).expect("the key exists"), TallyState::OnAir);
    assert_eq!(pad.tally(1).expect("the key exists"), TallyState::Preview);
    let tallies = pad.tallies();
    assert_eq!(tallies.len(), pad.key_count());
    assert_eq!(tallies[0], TallyState::OnAir);
    assert_eq!(tallies[1], TallyState::Preview);
    assert!(tallies[2..].iter().all(|tally| *tally == TallyState::Off));
    assert!(matches!(
        pad.set_tally(99, TallyState::OnAir),
        Err(BindingError::Engine { .. })
    ));
    assert!(matches!(pad.tally(99), Err(BindingError::Engine { .. })));
}

#[test]
fn the_playbook_trigger_runs_the_registered_playbook() {
    let mut pad = StreamDeckPadState::new();
    assert!(pad.playbooks().is_empty());
    assert_eq!(pad.selected_playbook(), None);
    pad.register_playbook("Live Op").expect("the playbook is registered");
    pad.register_playbook("Replay Review")
        .expect("the playbook is registered");
    assert_eq!(pad.playbooks(), ["Live Op", "Replay Review"]);
    // A duplicate and an empty name are refused.
    assert!(matches!(
        pad.register_playbook("Live Op"),
        Err(BindingError::Engine { .. })
    ));
    assert!(matches!(
        pad.register_playbook("   "),
        Err(BindingError::Engine { .. })
    ));
    pad.select_playbook("Replay Review")
        .expect("the playbook is selected");
    assert_eq!(pad.selected_playbook(), Some("Replay Review"));
    assert!(matches!(
        pad.select_playbook("No Such Playbook"),
        Err(BindingError::Engine { .. })
    ));
    let receipt = pad.run_playbook("Live Op").expect("the playbook runs");
    assert_eq!(receipt.name, "Live Op");
    assert!(matches!(
        pad.run_playbook("No Such Playbook"),
        Err(BindingError::Engine { .. })
    ));
    // The trigger runs the selected playbook when no name is given.
    match pad
        .run_command("run_playbook", None)
        .expect("the trigger fires")
    {
        PadCommandOutcome::PlaybookRun { receipt } => {
            assert_eq!(receipt.name, "Replay Review");
        }
        other => panic!("the trigger runs the selected playbook: {other:?}"),
    }
    // The selection command selects.
    match pad
        .run_command("select_playbook", Some("Live Op"))
        .expect("the command lands")
    {
        PadCommandOutcome::PlaybookSelected { name } => assert_eq!(name, "Live Op"),
        other => panic!("the command selects: {other:?}"),
    }
    assert_eq!(pad.selected_playbook(), Some("Live Op"));
}

#[test]
fn the_instant_clip_trigger_saves_the_configured_window() {
    let mut pad = StreamDeckPadState::new();
    assert_eq!(pad.clip_window_seconds(), REPLAY_WINDOW_DEFAULT_SECONDS);
    // The window bounds are the replay window's bounds.
    assert!(matches!(
        pad.set_clip_window(29),
        Err(BindingError::Engine { .. })
    ));
    assert!(matches!(
        pad.set_clip_window(86_401),
        Err(BindingError::Engine { .. })
    ));
    pad.set_clip_window(30).expect("the edge is accepted");
    assert_eq!(pad.clip_window_seconds(), 30);
    pad.set_clip_window(300).expect("the window moves");
    // An empty ring saves an empty clip and says so honestly.
    let clip = pad.instant_clip().expect("the clip is saved");
    assert_eq!(clip.requested_seconds, 300);
    assert!(clip.retention_grown, "the ring grows to hold the window");
    assert!(clip.empty);
    assert_eq!(pad.last_clip().map(|clip| clip.packet_count), Some(0));
    // The ring carries what the capture loop feeds it.
    pad.retain(42, 2_100);
    let clip = pad.instant_clip().expect("the clip is saved");
    assert_eq!(clip.packet_count, 42);
    assert_eq!(clip.byte_count, 2_100);
    assert!(!clip.empty);
    // The trigger command saves the configured window, or the one it names.
    match pad
        .run_command("save_replay_clip", None)
        .expect("the trigger fires")
    {
        PadCommandOutcome::ClipSaved { receipt } => {
            assert_eq!(receipt.requested_seconds, 300);
            assert_eq!(receipt.packet_count, 42);
        }
        other => panic!("the trigger saves a clip: {other:?}"),
    }
    match pad
        .run_command("save_replay_clip", Some("60"))
        .expect("the trigger fires")
    {
        PadCommandOutcome::ClipSaved { receipt } => {
            assert_eq!(receipt.requested_seconds, 60);
            assert!(!receipt.retention_grown, "the ring holds the longer window");
        }
        other => panic!("the trigger saves a clip: {other:?}"),
    }
    assert!(matches!(
        pad.run_command("save_replay_clip", Some("9")),
        Err(BindingError::Engine { .. })
    ));
}

#[test]
fn the_pad_binding_answers_its_commands_and_forwards_the_studios() {
    let mut pad = StreamDeckPadState::new();
    // Every studio command the pad may forward answers as a forward.
    for command in [
        "select_source",
        "select_previous_source",
        "select_next_source",
        "rescan_sources",
        "select_codec",
        "set_constant_frame_rate",
        "set_multi_track_audio",
        "select_transition",
        "start_capture",
        "stop_capture",
        "start_stream",
        "stop_stream",
    ] {
        assert_eq!(
            pad.run_command(command, None).expect("the command forwards"),
            PadCommandOutcome::CommandForwarded {
                command: command.to_owned()
            },
            "the pad forwards {command:?} to the studio"
        );
    }
    // A command the pad does not answer is refused.
    assert!(matches!(
        pad.run_command("start_the_thing", None),
        Err(BindingError::Engine { .. })
    ));
    // The selection command refuses a missing parameter.
    assert!(matches!(
        pad.run_command("select_playbook", None),
        Err(BindingError::Engine { .. })
    ));
}

#[test]
fn the_product_modes_parse_and_label() {
    assert_eq!(ProductMode::parse("basic"), Some(ProductMode::Basic));
    assert_eq!(
        ProductMode::parse("professional"),
        Some(ProductMode::Professional)
    );
    assert_eq!(ProductMode::parse("idle"), None);
    assert_eq!(ProductMode::Basic.label(), "Basic");
    assert_eq!(ProductMode::Professional.label(), "Professional");
    // The pad carries the mode state too.
    let mut pad = StreamDeckPadState::new();
    assert_eq!(pad.mode(), ProductMode::Professional);
    pad.set_mode(ProductMode::Basic);
    assert_eq!(pad.mode(), ProductMode::Basic);
}

#[test]
fn the_widget_identities_and_fields_are_the_declared_ones() {
    assert_eq!(CAPTURE_STUDIO_WIDGET, "widget.disc-library.capture-studio");
    assert_eq!(STREAM_DECK_PAD_WIDGET, "widget.disc-library.stream-deck-pad");
    assert_eq!(
        CAPTURE_STUDIO_DOCUMENT_PATH,
        "dazzle/widgets/widget.disc-library.capture-studio.dzv3"
    );
    assert_eq!(
        STREAM_DECK_PAD_DOCUMENT_PATH,
        "dazzle/widgets/widget.disc-library.stream-deck-pad.dzv3"
    );
    assert_eq!(CAPTURE_STUDIO_FIELDS, ["frame_rate", "bitrate"]);
    // The declared text fields bind the declared fields.
    let document: Value = serde_json::from_str(CAPTURE_STUDIO_SOURCE).expect("parses");
    let mut fields = Vec::new();
    for node in nodes_of(&document["object_tree"]) {
        if let Some(field) = node
            .get("properties")
            .and_then(|properties| properties.get("field"))
            .and_then(|v| v.as_str())
        {
            fields.push(field.to_owned());
        }
    }
    fields.sort();
    let mut declared_fields: Vec<String> =
        CAPTURE_STUDIO_FIELDS.iter().map(|field| field.to_string()).collect();
    declared_fields.sort();
    assert_eq!(
        fields, declared_fields,
        "the declared fields bind the binding's fields"
    );
    // The command surfaces are the declared ones.
    for command in [
        "select_source",
        "select_codec",
        "set_constant_frame_rate",
        "set_multi_track_audio",
        "select_transition",
        "start_capture",
        "stop_capture",
        "start_stream",
        "stop_stream",
        "save_replay_clip",
    ] {
        assert!(
            CAPTURE_STUDIO_COMMANDS.contains(&command),
            "the capture studio binding answers {command:?}"
        );
    }
    assert_eq!(
        STREAM_DECK_PAD_COMMANDS,
        ["select_playbook", "run_playbook", "save_replay_clip"],
        "the macro pad binding answers its three commands"
    );
}