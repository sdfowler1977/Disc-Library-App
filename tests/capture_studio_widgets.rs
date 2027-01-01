//! The proof that the capture studio and the macro pad hold their shape: the
//! declarations carry the five positional slots, the canonical digest, the
//! neutral labels and the two mode states; the engines carry the source,
//! the uncapped rate controls, the live record, stream and replay-save state,
//! the configurable macro grid, the tally, the playbook and the instant clip.

#[path = "support/scene_audio.rs"]
mod scene_audio;

use disc_library::capture_studio_widgets;

use capture_studio_widgets::{
    canonical_digest, classes_for, forbidden_label, validate_declaration, version_number,
    well_formed_stable_id, BindingError, CaptureStudioState, PadCommandOutcome, ProductMode,
    SceneTransition, SourceEntry, SourceKind, StreamDeckPadState, StudioCommandOutcome, TallyState,
    VideoCodec, CAPTURE_STUDIO_COMMANDS, CAPTURE_STUDIO_DOCUMENT_PATH, CAPTURE_STUDIO_FIELDS,
    CAPTURE_STUDIO_SOURCE, CAPTURE_STUDIO_WIDGET, CONTROL_VALUES, FORBIDDEN_USER_TOKENS,
    NODE_TYPES, REPLAY_INITIAL_RETENTION_SECONDS, REPLAY_WINDOW_DEFAULT_SECONDS,
    STREAM_DECK_PAD_COMMANDS, STREAM_DECK_PAD_DOCUMENT_PATH, STREAM_DECK_PAD_SOURCE,
    STREAM_DECK_PAD_WIDGET, USER_TEXT_KEYS, WIDGET_SLOT_CATALOG,
};
use serde_json::{json, Value};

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
                    modes.iter().any(|mode| mode == "standard")
                        && modes.iter().any(|mode| mode == "professional")
                })
                .unwrap_or(false)
        })
        .expect("the declaration carries a Standard and Professional mode state")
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
    let document = capture_studio_widgets::capture_studio_declaration()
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
fn neutral_declaration_and_macro_pad_state_remain_compatible() {
    fn normalize_nodes(node: &mut Value) {
        if let Some(kind) = node.get("type").and_then(Value::as_str).map(str::to_owned) {
            if let Some(rest) = kind.strip_prefix("component.v3.") {
                node["type"] = json!(format!("component.{rest}"));
            }
        }
        if let Some(children) = node.get_mut("children").and_then(Value::as_array_mut) {
            for child in children {
                normalize_nodes(child);
            }
        }
    }
    let mut neutral: Value = serde_json::from_str(CAPTURE_STUDIO_SOURCE).unwrap();
    neutral["format"] = json!("widget.declaration");
    neutral["host_contract"]["format"] = json!("widget.host");
    neutral["host_contract"]["host_id"] = json!("host.widget");
    neutral["host_contract"]
        .as_object_mut()
        .unwrap()
        .remove("host_version");
    neutral["host_contract"]["slot_catalog"]
        .as_object_mut()
        .unwrap()
        .remove("schema_version");
    normalize_nodes(&mut neutral["object_tree"]);
    neutral["content_digest"] = json!(canonical_digest(&neutral.to_string()));
    assert!(validate_declaration(
        &neutral.to_string(),
        CAPTURE_STUDIO_WIDGET,
        &CAPTURE_STUDIO_COMMANDS
    )
    .is_ok());
    neutral["host_contract"]["host_id"] = json!("invalid.host");
    neutral["content_digest"] = json!(canonical_digest(&neutral.to_string()));
    assert!(validate_declaration(
        &neutral.to_string(),
        CAPTURE_STUDIO_WIDGET,
        &CAPTURE_STUDIO_COMMANDS
    )
    .is_err());

    let mut state = json!({"state": {}});
    state["state"][capture_studio_widgets::MACRO_PAD_WIDGET] = json!({});
    assert!(capture_studio_widgets::states_from_document(&state).is_ok());
}

#[test]
fn stream_deck_pad_declaration_validates_against_the_binding() {
    let document = capture_studio_widgets::stream_deck_pad_declaration()
        .expect("the macro pad declaration validates");
    assert_eq!(
        document.get("id").and_then(|v| v.as_str()),
        Some(STREAM_DECK_PAD_WIDGET)
    );
    assert_eq!(
        document.get("title").and_then(|v| v.as_str()),
        Some("Macro Pad")
    );
    let stored = document
        .get("content_digest")
        .and_then(|v| v.as_str())
        .expect("the declaration carries a content digest");
    assert_eq!(canonical_digest(STREAM_DECK_PAD_SOURCE), stored);
    assert!(!STREAM_DECK_PAD_SOURCE.contains("Stream Deck"));
    assert!(!CAPTURE_STUDIO_SOURCE.contains("/home/"));
    assert!(!STREAM_DECK_PAD_SOURCE.contains("/home/"));
}

#[test]
fn a_tampered_digest_is_refused() {
    let mut document: Value =
        serde_json::from_str(CAPTURE_STUDIO_SOURCE).expect("the declaration parses");
    document["content_digest"] = Value::from(format!("sha256:{}", "0".repeat(64)));
    let tampered = serde_json::to_string(&document).expect("the tampered body serializes");
    let error = validate_declaration(&tampered, CAPTURE_STUDIO_WIDGET, &CAPTURE_STUDIO_COMMANDS)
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
    let error = validate_declaration(&tampered, CAPTURE_STUDIO_WIDGET, &CAPTURE_STUDIO_COMMANDS)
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
        assert_eq!(
            slots.len(),
            WIDGET_SLOT_CATALOG.len(),
            "{widget} slot count"
        );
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
        assert_eq!(
            catalog.get("schema_version").and_then(|v| v.as_u64()),
            Some(2)
        );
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
        assert!(matrix.contains(&"standard"), "{widget} state matrix carries standard");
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
        for mode in ["standard", "professional"] {
            let carried = children.iter().any(|child| {
                child
                    .get("properties")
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
        assert!(
            !declared.is_empty(),
            "{widget} declares at least one command"
        );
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
        assert_eq!(
            status_contract.len(),
            1,
            "the status slot holds one surface"
        );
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
    assert!(
        forbidden_label("Stream Deck Pad").is_some(),
        "the R15 rule refuses Stream Deck brand strings in drawn text"
    );
    for label in [
        "Capture Studio",
        "Macro Pad",
        "Constant Frame Rate",
        "Multi-track Audio",
        "Scene Transition",
        "Standard Mode",
        "Professional Mode",
        "Record",
        "Stream",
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
        "Macro Pad",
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
    assert!(well_formed_stable_id(
        "0aa33812-d2fb-5cda-9c7c-0f8f1c698666"
    ));
    assert!(well_formed_stable_id(
        "4e968ffe-3bec-50f6-b17b-bc09fffe12f7"
    ));
    assert!(!well_formed_stable_id("not-an-identifier"));
    assert!(!well_formed_stable_id(
        "0aa33812-d2fb-5cda-9c7c-0f8f1c69866"
    ));
    assert!(!well_formed_stable_id(
        "0aa33812d2fb-5cda-9c7c-0f8f1c698666"
    ));
    assert!(!well_formed_stable_id(
        "0aa33812-d2fb-5cda-9c7c-0f8f1c6986666"
    ));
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
    assert_eq!(SourceKind::GameCapture.label(), "game_capture");
    assert_eq!(SourceKind::Camera.label(), "camera");
    assert_eq!(SourceKind::Microphone.label(), "microphone");
    assert_eq!(SourceKind::Media.label(), "media");
    assert_eq!(SourceKind::Image.label(), "image");
    assert_eq!(SourceKind::Text.label(), "text");
    assert_eq!(SourceKind::Browser.label(), "browser");
    assert_eq!(SourceKind::Sdi.label(), "sdi");
    assert_eq!(SourceKind::Color.label(), "color");
    assert_eq!(SourceKind::WebPage.label(), "web_page");
    assert_eq!(SourceKind::parse("screen"), Some(SourceKind::Screen));
    assert_eq!(SourceKind::parse("game_capture"), Some(SourceKind::GameCapture));
    assert_eq!(SourceKind::parse("image"), Some(SourceKind::Image));
    assert_eq!(SourceKind::parse("text"), Some(SourceKind::Text));
    assert_eq!(SourceKind::parse("browser"), Some(SourceKind::Browser));
    assert_eq!(SourceKind::parse("sdi"), Some(SourceKind::Sdi));
    assert_eq!(SourceKind::parse("web_page"), Some(SourceKind::WebPage));
    assert_eq!(SourceKind::parse("web-page"), Some(SourceKind::WebPage));
    assert_eq!(SourceKind::parse("hue"), None);
    let mut studio = CaptureStudioState::new();
    assert_eq!(studio.source_count(), 12);
    assert_eq!(studio.selected_source().name, "Screen");
    studio
        .select_source_named("Camera")
        .expect("the source is taken");
    assert_eq!(studio.selected_source().name, "Camera");
    studio.select_source(9).expect("the source is taken");
    assert_eq!(studio.selected_source().name, "SDI");
    assert_eq!(studio.selected_source_index(), 9);
    studio.select_next_source().expect("the source is taken");
    assert_eq!(studio.selected_source().name, "Color");
    studio.select_next_source().expect("the source is taken");
    assert_eq!(studio.selected_source().name, "Web Page");
    assert_eq!(studio.selected_source().kind, SourceKind::WebPage);
    studio.select_next_source().expect("the source wraps");
    assert_eq!(studio.selected_source().name, "Screen");
    studio
        .select_previous_source()
        .expect("the source is taken");
    assert_eq!(studio.selected_source().name, "Web Page");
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
    studio
        .select_source_named("Camera")
        .expect("the source is taken");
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
    studio.rescan_sources(discovered).expect("the rescan lands");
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
    studio.set_mode(ProductMode::Standard);
    assert_eq!(studio.mode(), ProductMode::Standard);
    // Standard Mode provides automated defaults while keeping 100% of studio
    // capture controls accessible and tunable.
    studio.set_frame_rate(60).expect("rate tunable in Standard Mode");
    studio.set_bitrate_kbps(12_000).expect("bitrate tunable in Standard Mode");
    studio.set_codec(VideoCodec::Av1).expect("codec tunable in Standard Mode");
    studio.set_constant_frame_rate(true).expect("CFR tunable in Standard Mode");
    studio.set_multi_track_audio(true).expect("multi-track audio tunable in Standard Mode");
    studio.set_transition(SceneTransition::Fade).expect("transition tunable in Standard Mode");
    studio.select_source(1).expect("source index tunable in Standard Mode");
    studio.select_source_named("Camera").expect("source name tunable in Standard Mode");
    studio.select_next_source().expect("next source tunable in Standard Mode");
    studio.select_previous_source().expect("previous source tunable in Standard Mode");
    // Live operations stay open in Standard Mode.
    studio.start_recording().expect("the capture starts");
    studio.stop_recording().expect("the capture stops");
    studio.start_streaming().expect("the stream starts");
    studio.stop_streaming().expect("the stream stops");
    // Professional Mode carries the controls as well and preserves tuned state.
    studio.set_mode(ProductMode::Professional);
    studio.set_frame_rate(60).expect("the rate is accepted");
    studio
        .set_codec(VideoCodec::Av1)
        .expect("the codec is accepted");
    studio.select_source(2).expect("the source is taken");
    assert_eq!(studio.selected_source().name, "Game Capture");
    studio.select_source(3).expect("the source is taken");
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
    studio
        .select_source_named("Camera")
        .expect("the source is taken");
    studio.set_frame_rate(60).expect("the rate is accepted");
    studio
        .set_multi_track_audio(true)
        .expect("the toggle moves");
    studio.start_recording().expect("the capture starts");
    assert!(studio.recording());
    let error = studio
        .start_recording()
        .expect_err("the double start is refused");
    assert!(matches!(error, BindingError::Engine { .. }));
    let receipt = studio.stop_recording().expect("the capture stops");
    assert!(!studio.recording());
    assert_eq!(receipt.source, "Camera");
    assert_eq!(receipt.codec, VideoCodec::Hevc);
    assert_eq!(receipt.frame_rate, 60);
    assert!(receipt.multi_track_audio);
    let error = studio
        .stop_recording()
        .expect_err("the double stop is refused");
    assert!(matches!(error, BindingError::Engine { .. }));

    studio.start_streaming().expect("the stream starts");
    assert!(studio.streaming());
    let error = studio
        .start_streaming()
        .expect_err("the double start is refused");
    assert!(matches!(error, BindingError::Engine { .. }));
    let receipt = studio.stop_streaming().expect("the stream stops");
    assert!(!studio.streaming());
    assert_eq!(receipt.source, "Camera");
    let error = studio
        .stop_streaming()
        .expect_err("the double stop is refused");
    assert!(matches!(error, BindingError::Engine { .. }));
    // Record and stream run independently.
    studio.start_recording().expect("the capture starts");
    studio.start_streaming().expect("the stream starts");
    assert!(studio.recording() && studio.streaming());
    studio.stop_recording().expect("the capture stops");
    assert!(studio.recording() == false && studio.streaming() == true);
}

#[test]
fn the_replay_clip_window_is_uncapped_and_the_empty_ring_is_honest() {
    let mut studio = CaptureStudioState::new();
    assert_eq!(REPLAY_INITIAL_RETENTION_SECONDS, 30);
    assert_eq!(REPLAY_WINDOW_DEFAULT_SECONDS, 60);
    assert_eq!(
        studio.retention_window_seconds(),
        REPLAY_INITIAL_RETENTION_SECONDS
    );
    // Zero is refused, while any positive duration (below 30s and above 86,400s)
    // is accepted without artificial caps.
    assert!(matches!(
        studio.save_replay_clip(0),
        Err(BindingError::Engine { .. })
    ));
    let short = studio
        .save_replay_clip(5)
        .expect("short clip window accepted");
    assert_eq!(short.requested_seconds, 5);
    assert!(!short.retention_grown);
    assert!(short.empty);
    assert_eq!(short.packet_count, 0);
    let long = studio
        .save_replay_clip(100_000)
        .expect("long clip window above 86,400s accepted");
    assert_eq!(long.requested_seconds, 100_000);
    assert!(long.retention_grown);
    assert_eq!(studio.retention_window_seconds(), 100_000);
    let shorter = studio
        .save_replay_clip(60)
        .expect("shorter window accepted after growth");
    assert!(!shorter.retention_grown);
    assert_eq!(studio.retention_window_seconds(), 100_000);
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
        studio
            .run_command("rescan_sources", None)
            .expect("the command lands"),
        StudioCommandOutcome::SourcesRescanned { count: 12 }
    ));
    assert_eq!(
        studio
            .run_command("configure_web_page", Some("data:text/html,<body>hi</body>"))
            .expect("the command lands"),
        StudioCommandOutcome::WebPageConfigured {
            name: "Web Page".to_owned(),
            url: "data:text/html,<body>hi</body>".to_owned(),
        }
    );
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
        studio
            .run_command("start_capture", None)
            .expect("the command lands"),
        StudioCommandOutcome::RecordingStarted
    );
    assert!(matches!(
        studio
            .run_command("stop_capture", None)
            .expect("the command lands"),
        StudioCommandOutcome::RecordingStopped { .. }
    ));
    assert_eq!(
        studio
            .run_command("start_stream", None)
            .expect("the command lands"),
        StudioCommandOutcome::StreamingStarted
    );
    assert!(matches!(
        studio
            .run_command("stop_stream", None)
            .expect("the command lands"),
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
    pad.set_tally(4, TallyState::OnAir)
        .expect("the tally moves");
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
    pad.register_playbook("Live Op")
        .expect("the playbook is registered");
    pad.assign(1, "Playbook", "run_playbook")
        .expect("the key is assigned");
    // The trigger refuses while no playbook is selected.
    assert!(matches!(pad.press(1), Err(BindingError::Engine { .. })));
    pad.select_playbook("Live Op")
        .expect("the playbook is selected");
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
    pad.register_playbook("Live Op")
        .expect("the playbook is registered");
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
    // Zero is refused; values below 30s and above 86,400s are accepted.
    assert!(matches!(
        pad.set_clip_window(0),
        Err(BindingError::Engine { .. })
    ));
    pad.set_clip_window(5).expect("5s window is accepted");
    assert_eq!(pad.clip_window_seconds(), 5);
    pad.set_clip_window(100_000)
        .expect("100,000s window is accepted");
    assert_eq!(pad.clip_window_seconds(), 100_000);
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
        .run_command("save_replay_clip", Some("9"))
        .expect("9s clip window is accepted")
    {
        PadCommandOutcome::ClipSaved { receipt } => {
            assert_eq!(receipt.requested_seconds, 9);
            assert!(!receipt.retention_grown, "the ring holds the longer window");
        }
        other => panic!("the trigger saves a clip: {other:?}"),
    }
    assert!(matches!(
        pad.run_command("save_replay_clip", Some("0")),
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
            pad.run_command(command, None)
                .expect("the command forwards"),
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
    assert_eq!(ProductMode::parse("standard"), Some(ProductMode::Standard));
    assert_eq!(ProductMode::parse("basic"), Some(ProductMode::Standard));
    assert_eq!(
        ProductMode::parse("professional"),
        Some(ProductMode::Professional)
    );
    assert_eq!(ProductMode::parse("idle"), None);
    assert_eq!(ProductMode::Standard.label(), "Standard");
    assert_eq!(ProductMode::Professional.label(), "Professional");
    // The pad carries the mode state too.
    let mut pad = StreamDeckPadState::new();
    assert_eq!(pad.mode(), ProductMode::Professional);
    pad.set_mode(ProductMode::Standard);
    assert_eq!(pad.mode(), ProductMode::Standard);
}

#[test]
fn the_widget_identities_and_fields_are_the_declared_ones() {
    assert_eq!(CAPTURE_STUDIO_WIDGET, "widget.disc-library.capture-studio");
    assert_eq!(
        STREAM_DECK_PAD_WIDGET,
        "widget.disc-library.macro-pad"
    );
    assert_eq!(
        CAPTURE_STUDIO_DOCUMENT_PATH,
        "design/widgets/widget.disc-library.capture-studio.dzv3"
    );
    assert_eq!(
        STREAM_DECK_PAD_DOCUMENT_PATH,
        "design/widgets/widget.disc-library.macro-pad.dzv3"
    );
    assert_eq!(
        CAPTURE_STUDIO_FIELDS,
        ["frame_rate", "bitrate", "web_page_url"]
    );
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
    let mut declared_fields: Vec<String> = CAPTURE_STUDIO_FIELDS
        .iter()
        .map(|field| field.to_string())
        .collect();
    declared_fields.sort();
    assert_eq!(
        fields, declared_fields,
        "the declared fields bind the binding's fields"
    );
    // The command surfaces are the declared ones.
    for command in [
        "select_source",
        "configure_web_page",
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

// ---------------------------------------------------------------------------
// End-to-end persistence, --serve binding, real media verification, and
// relocated binary .dzv3 resolution
// ---------------------------------------------------------------------------

fn scratch_dir(tag: &str) -> std::path::PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "disc-capture-studio-e2e-{tag}-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

fn drain_stderr(
    stderr: Option<std::process::ChildStderr>,
) -> Option<std::thread::JoinHandle<Vec<u8>>> {
    stderr.map(|mut pipe| {
        std::thread::spawn(move || {
            use std::io::Read;
            let mut drained = Vec::new();
            let _ = pipe.read_to_end(&mut drained);
            drained
        })
    })
}

struct ChildGuard {
    child: std::process::Child,
    stderr_drain: Option<std::thread::JoinHandle<Vec<u8>>>,
}
impl Drop for ChildGuard {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
        if let Some(drain) = self.stderr_drain.take() {
            let _ = drain.join();
        }
    }
}

fn enable_mcp_settings(data_dir: &std::path::Path) {
    let mut rows = [""; 11];
    rows[9] = "true";
    std::fs::write(data_dir.join("settings"), rows.join("\n")).unwrap();
}

fn verify_mp4_playback(path: &std::path::Path) {
    assert!(
        path.is_file(),
        "media output does not exist: {}",
        path.display()
    );
    assert!(
        std::fs::metadata(path).unwrap().len() > 0,
        "media output is empty: {}",
        path.display()
    );
    #[cfg(windows)]
    {
        // Exercise the installed system decoder even on hosts without
        // additional command line inspection tools. Decode to end of stream.
        use disc_os_ffi::media_mf::{kind, ALL, C, V, VID};
        let reader = C::reader(path).unwrap();
        let info = reader.info().unwrap();
        assert!(info.size.0 > 0 && info.size.1 > 0);
        reader.select(ALL, false).unwrap();
        reader.select(V, true).unwrap();
        reader.set(V, &C::ty(VID, kind(u32::from_le_bytes(*b"NV12"))).unwrap()).unwrap();
        let mut frames = 0;
        loop {
            let (sample, _, flags) = reader.read(V).unwrap();
            if !sample.is_null() { frames += 1; }
            if flags & 2 != 0 { break; }
        }
        assert!(frames > 0, "No pictures in {}", path.display());
    }
    // Always verify container structure, codec configuration, dimensions, and real
    // encoded sample payloads using our owned pure-Rust MP4 parser (R1).
    let tracks = disc_library::media_pipeline::mp4::read_tracks(path)
        .unwrap_or_else(|e| panic!("owned MP4 reader failed on {}: {e}", path.display()));
    let video = tracks
        .iter()
        .find(|t| t.is_video())
        .unwrap_or_else(|| panic!("no video track in {}", path.display()));
    assert!(
        video.width > 0 && video.height > 0,
        "invalid video dimensions {}x{} in {}",
        video.width,
        video.height,
        path.display()
    );
    assert_eq!(video.codec, "avc1");
    assert!(
        !video.sizes.is_empty() && !video.avcc_record.is_empty(),
        "video track carries no encoded samples or avcC config in {}",
        path.display()
    );
    let mut file = std::fs::File::open(path).expect("reopen saved mp4");
    let first_sample = disc_library::media_pipeline::mp4::read_sample(&mut file, video, 0)
        .unwrap_or_else(|e| panic!("read first video sample from {}: {e}", path.display()));
    assert!(
        first_sample.len() >= 5,
        "first video sample unexpectedly short ({} bytes) in {}",
        first_sample.len(),
        path.display()
    );

    let mut decoder = disc_library::media_pipeline::h264::BaselineH264Decoder::from_avcc(
        &video.avcc_record,
    )
    .expect("initialize clip decoder");
    for index in 0..video.sizes.len() {
        let sample = disc_library::media_pipeline::mp4::read_sample(&mut file, video, index)
            .expect("read saved clip sample");
        decoder
            .decode_avcc_sample_checked(&sample)
            .unwrap_or_else(|e| panic!("clip sample {index} failed to decode: {e}"));
        assert_eq!((decoder.width(), decoder.height()), (video.width as usize, video.height as usize));
    }
}

fn parse_serve_port(line: &str) -> Option<u16> {
    let trimmed = line.trim();
    let after_scheme = trimmed
        .strip_prefix("http://")
        .or_else(|| trimmed.strip_prefix("https://"))?;
    let host_port = after_scheme.split('/').next()?;
    let (_, port_text) = host_port.rsplit_once(':')?;
    port_text.parse::<u16>().ok().filter(|&p| p != 0)
}

fn start_serve_process(
    bin: &std::path::Path,
    data_dir: &std::path::Path,
    cwd: Option<&std::path::Path>,
    extra_env: &[(&str, &str)],
) -> (ChildGuard, u16, String) {
    use std::io::{BufRead, BufReader};
    // Port 0 requests an atomic kernel-assigned ephemeral TCP port inside
    // `--serve`, avoiding TOCTOU port races across concurrent widget tests.
    let mut cmd = std::process::Command::new(workspace_binary::verified(bin));
    cmd.env("DISC_LIBRARY_DATA", data_dir)
        .args(["--serve", "0"])
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped());
    if let Some(dir) = cwd {
        cmd.current_dir(dir);
    }
    for (k, v) in extra_env {
        cmd.env(k, v);
    }
    let mut spawned = cmd.spawn().expect("spawn --serve");
    let stderr_drain = drain_stderr(spawned.stderr.take());
    let mut child = ChildGuard {
        child: spawned,
        stderr_drain,
    };
    let stdout = child.child.stdout.take().unwrap();
    let (sender, receiver) = std::sync::mpsc::channel();
    let reader = std::thread::spawn(move || {
        let mut line = String::new();
        let result = BufReader::new(stdout).read_line(&mut line);
        let _ = sender.send(result.map(|_| line));
    });
    let line = match receiver.recv_timeout(std::time::Duration::from_secs(15)) {
        Ok(Ok(line)) => line,
        other => {
            let _ = child.child.kill();
            let _ = child.child.wait();
            let _ = reader.join();
            panic!("--serve did not advertise /mcp in time: {other:?}");
        }
    };
    let _ = reader.join();
    if !line.contains("/mcp") {
        let _ = child.child.kill();
        let _ = child.child.wait();
        let err = child
            .stderr_drain
            .take()
            .and_then(|handle| handle.join().ok())
            .map(|bytes| String::from_utf8_lossy(&bytes).into_owned())
            .unwrap_or_default();
        panic!("--serve failed to advertise /mcp (got {line:?}, stderr={err:?})");
    }
    let port = parse_serve_port(&line)
        .unwrap_or_else(|| panic!("--serve advertised unparseable endpoint: {line:?}"));
    let key = std::fs::read_to_string(data_dir.join("server.key")).unwrap();
    (child, port, key.trim().to_owned())
}

fn drain_pipe<R: std::io::Read + Send + 'static>(
    pipe: Option<R>,
) -> Option<std::thread::JoinHandle<Vec<u8>>> {
    pipe.map(|mut reader| {
        std::thread::spawn(move || {
            let mut buf = Vec::new();
            let _ = reader.read_to_end(&mut buf);
            buf
        })
    })
}

fn bounded_output(command: &mut std::process::Command) -> std::process::Output {
    let mut child = command
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped())
        .spawn()
        .expect("spawn bounded command");
    // Drain stdout and stderr concurrently while polling so output exceeding
    // the OS pipe buffer never stalls the child until the 30-second deadline.
    let stdout_drain = drain_pipe(child.stdout.take());
    let stderr_drain = drain_pipe(child.stderr.take());
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(30);
    let status = loop {
        if let Some(status) = child.try_wait().expect("poll bounded command") {
            break status;
        }
        if std::time::Instant::now() >= deadline {
            let _ = child.kill();
            let _ = child.wait();
            let stdout = stdout_drain
                .and_then(|h| h.join().ok())
                .unwrap_or_default();
            let stderr = stderr_drain
                .and_then(|h| h.join().ok())
                .unwrap_or_default();
            panic!(
                "command timed out: stderr={} stdout={}",
                String::from_utf8_lossy(&stderr),
                String::from_utf8_lossy(&stdout)
            );
        }
        std::thread::sleep(std::time::Duration::from_millis(25));
    };
    let stdout = stdout_drain
        .and_then(|h| h.join().ok())
        .unwrap_or_default();
    let stderr = stderr_drain
        .and_then(|h| h.join().ok())
        .unwrap_or_default();
    std::process::Output {
        status,
        stdout,
        stderr,
    }
}

fn rpc_call(port: u16, key: &str, method: &str, params: Value) -> Value {
    // Keep the widget RPC deadline of 30 seconds for single-phase calls.
    rpc_with_timeout(port, key, method, params, std::time::Duration::from_secs(30))
}

fn rpc_with_timeout(
    port: u16,
    key: &str,
    method: &str,
    params: Value,
    timeout: std::time::Duration,
) -> Value {
    use std::io::{Read, Write};
    let body = json!({"jsonrpc": "2.0", "id": 1, "method": method, "params": params}).to_string();
    let mut stream = std::net::TcpStream::connect(("127.0.0.1", port)).unwrap();
    stream.set_read_timeout(Some(timeout)).unwrap();
    write!(
        stream,
        "POST /mcp HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nAuthorization: Bearer {key}\r\nConnection: close\r\nContent-Length: {}\r\n\r\n{body}",
        body.len()
    )
    .unwrap();
    let mut response = String::new();
    stream
        .read_to_string(&mut response)
        .unwrap_or_else(|e| panic!("RPC {method} ({params}) timed out/failed after {timeout:?}: {e}"));
    let reply: Value = serde_json::from_str(response.split_once("\r\n\r\n").unwrap().1)
        .unwrap_or_else(|e| panic!("bad RPC reply: {e}: {response}"));
    reply["result"].clone()
}

// A broken widget must fail its own RPC without stopping the listener.
// Waiting for --serve to exit here hangs as long as other tools are healthy.
fn check_widget_isolation(bin: &std::path::Path, data: &std::path::Path, cwd: &std::path::Path) {
    let (_server, port, key) = start_serve_process(bin, data, Some(cwd), &[]);
    let call = |name: &str| {
        rpc_call(
            port,
            &key,
            "tools/call",
            json!({"name":name, "arguments":{}}),
        )
    };
    let failed = call("capture_studio_widgets");
    assert_eq!(failed["isError"], true, "{failed}");
    let status = call("studio_status");
    assert_eq!(status["isError"], false, "{status}");
    assert_eq!(status["structuredContent"]["capture"]["running"], false);
}

fn wait_udp_bound(address: std::net::SocketAddr) {
    for _ in 0..150 {
        if std::net::UdpSocket::bind(address).is_err() {
            return;
        }
        std::thread::sleep(std::time::Duration::from_millis(20));
    }
    panic!("receiver did not bind {address}");
}

#[test]
fn operations_and_pad_declarations_are_clean_and_uncapped() {
    // Operations widget includes capture_studio_widgets with valid digest.
    let ops_source = include_str!("../design/widgets/widget.disc-library.operations.dzv3");
    let ops: Value = serde_json::from_str(ops_source).expect("operations.dzv3 parses");
    assert!(
        ops["controls"].get("capture_studio_widgets").is_some(),
        "operations.dzv3 must declare capture_studio_widgets"
    );
    let stored = ops["content_digest"]
        .as_str()
        .expect("operations.dzv3 carries content_digest");
    assert_eq!(canonical_digest(ops_source), stored);

    // Macro Pad clip-window node carries no hardcoded 30s floor or 86,400s ceiling.
    let pad: Value = serde_json::from_str(STREAM_DECK_PAD_SOURCE).expect("pad parses");
    let clip_node = nodes_of(&pad["object_tree"])
        .into_iter()
        .find(|n| n["id"] == "widget.disc-library.macro-pad.content.clip-window")
        .expect("clip-window node");
    assert!(
        clip_node["properties"].get("minimum").is_none(),
        "clip-window must not hardcode a 30s floor"
    );
    assert!(
        clip_node["properties"].get("maximum").is_none(),
        "clip-window must not hardcode an 86,400s ceiling"
    );
}

#[test]
fn cli_state_persists_across_fresh_processes_and_corrupt_state_fails() {
    let dir = scratch_dir("cli-persist");
    let bin = std::path::Path::new(env!("CARGO_BIN_EXE_disc-library"));

    // Process 1: configure frame rate, bitrate, codec, CFR, multi-track, transition,
    // grid, key assignments, and uncapped clip window.
    let commands = json!({
        "commands": [
            {"widget": CAPTURE_STUDIO_WIDGET, "command": "set_frame_rate", "parameter": "144"},
            {"widget": CAPTURE_STUDIO_WIDGET, "command": "set_bitrate_kbps", "parameter": "25000"},
            {"widget": CAPTURE_STUDIO_WIDGET, "command": "select_codec", "parameter": "av1"},
            {"widget": CAPTURE_STUDIO_WIDGET, "command": "set_constant_frame_rate", "parameter": "on"},
            {"widget": CAPTURE_STUDIO_WIDGET, "command": "set_multi_track_audio", "parameter": "on"},
            {"widget": CAPTURE_STUDIO_WIDGET, "command": "select_transition", "parameter": "luma_wipe"},
            {"widget": STREAM_DECK_PAD_WIDGET, "command": "configure_grid", "rows": 4, "columns": 6},
            {"widget": STREAM_DECK_PAD_WIDGET, "command": "assign_key", "index": 0, "label": "Record", "runs": "start_capture"},
            {"widget": STREAM_DECK_PAD_WIDGET, "command": "assign_key", "index": 17, "label": "Clip", "runs": "save_replay_clip"},
            {"widget": STREAM_DECK_PAD_WIDGET, "command": "set_clip_window", "parameter": "5"},
            {"widget": STREAM_DECK_PAD_WIDGET, "command": "set_clip_window", "parameter": "100000"}
        ]
    });
    let out1 = std::process::Command::new(workspace_binary::verified(bin))
        .env("DISC_LIBRARY_DATA", &dir)
        .args(["--capture-studio-widgets", &commands.to_string()])
        .output()
        .unwrap();
    assert!(
        out1.status.success(),
        "process 1 failed: {}",
        String::from_utf8_lossy(&out1.stderr)
    );

    // Process 2: fresh CLI process with empty input must restore every saved field.
    let out2 = std::process::Command::new(workspace_binary::verified(bin))
        .env("DISC_LIBRARY_DATA", &dir)
        .args(["--capture-studio-widgets", "{}"])
        .output()
        .unwrap();
    assert!(
        out2.status.success(),
        "process 2 failed: {}",
        String::from_utf8_lossy(&out2.stderr)
    );
    let restored: Value = serde_json::from_slice(&out2.stdout).unwrap();
    let cs = &restored["state"][CAPTURE_STUDIO_WIDGET];
    let pad = &restored["state"][STREAM_DECK_PAD_WIDGET];
    assert_eq!(cs["frame_rate"], 144);
    assert_eq!(cs["bitrate_kbps"], 25000);
    assert_eq!(cs["codec"], "av1");
    assert_eq!(cs["constant_frame_rate"], true);
    assert_eq!(cs["multi_track_audio"], true);
    assert_eq!(cs["transition"], "luma_wipe");
    assert_eq!(pad["rows"], 4);
    assert_eq!(pad["columns"], 6);
    assert_eq!(pad["keys"][0]["label"], "Record");
    assert_eq!(pad["keys"][0]["command"], "start_capture");
    assert_eq!(pad["keys"][17]["label"], "Clip");
    assert_eq!(pad["keys"][17]["command"], "save_replay_clip");
    assert_eq!(pad["clip_window_seconds"], 100000);

    // Corrupt saved state MUST fail explicitly (never silently reset to defaults).
    let studio_json = dir.join("studio.json");
    for corrupt_override in [
        // Bare map without outer "state" wrapper (the old P0 bug shape)
        json!({CAPTURE_STUDIO_WIDGET: {"frame_rate": 60}}).to_string(),
        // Non-object "state"
        json!({"state": "corrupt"}).to_string(),
        // Invalid codec type
        json!({"state": {CAPTURE_STUDIO_WIDGET: {"codec": 123}}}).to_string(),
        // Invalid frame rate value
        json!({"state": {CAPTURE_STUDIO_WIDGET: {"frame_rate": 0}}}).to_string(),
        // Malformed JSON text inside override
        "{not-json".to_owned(),
    ] {
        let mut store: Value =
            serde_json::from_str(&std::fs::read_to_string(&studio_json).unwrap()).unwrap();
        store["overrides"]["capture_studio_widgets"] = json!(corrupt_override);
        std::fs::write(&studio_json, store.to_string()).unwrap();

        let bad_cli = std::process::Command::new(workspace_binary::verified(bin))
            .env("DISC_LIBRARY_DATA", &dir)
            .args(["--capture-studio-widgets", "{}"])
            .output()
            .unwrap();
        assert!(
            !bad_cli.status.success(),
            "CLI unexpectedly succeeded on corrupt saved state: {corrupt_override}"
        );

        let bad_gui = std::process::Command::new(workspace_binary::verified(bin))
            .env("DISC_LIBRARY_DATA", &dir)
            .args([
                "--snapshot",
                dir.join("corrupt.png").to_str().unwrap(),
                "capture",
            ])
            .output()
            .unwrap();
        assert!(
            !bad_gui.status.success(),
            "GUI startup unexpectedly succeeded on corrupt saved state: {corrupt_override}"
        );
    }

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn serve_binds_all_outcomes_surfaces_errors_and_saves_decodable_clip() {
    let dir = scratch_dir("serve-e2e");
    scene_audio::scene_audio_only(&dir);
    enable_mcp_settings(&dir);
    let playbooks_dir = dir.join("capture-playbooks");
    std::fs::create_dir_all(&playbooks_dir).unwrap();
    std::fs::write(
        playbooks_dir.join("studio-check.md"),
        "# Studio Check\n```action\naudio_mute track=1 mute=true\n```\n",
    )
    .unwrap();

    let bin = std::path::Path::new(env!("CARGO_BIN_EXE_disc-library"));
    let (server1, port1, key1) = start_serve_process(bin, &dir, None, &[]);
    let call1 = |name: &str, args: Value| {
        rpc_call(
            port1,
            &key1,
            "tools/call",
            json!({"name": name, "arguments": args}),
        )
    };

    // Create a small even Color scene so headless Linux records real frames quickly.
    let scene = call1(
        "scene_new",
        json!({"name": "ColorStage", "width": 64, "height": 64}),
    );
    assert_eq!(scene["isError"], false, "{scene}");

    // 1. Bind every previously unbound setting + grid + keys + playbook + uncapped clip window.
    let setup = call1(
        "capture_studio_widgets",
        json!({
            "commands": [
                {"widget": CAPTURE_STUDIO_WIDGET, "command": "set_mode", "parameter": "professional"},
                {"widget": CAPTURE_STUDIO_WIDGET, "command": "select_source", "parameter": "Color"},
                {"widget": CAPTURE_STUDIO_WIDGET, "command": "set_frame_rate", "parameter": "30"},
                {"widget": CAPTURE_STUDIO_WIDGET, "command": "set_bitrate_kbps", "parameter": "6000"},
                {"widget": CAPTURE_STUDIO_WIDGET, "command": "select_codec", "parameter": "h264"},
                {"widget": CAPTURE_STUDIO_WIDGET, "command": "set_constant_frame_rate", "parameter": "on"},
                {"widget": CAPTURE_STUDIO_WIDGET, "command": "set_multi_track_audio", "parameter": "on"},
                {"widget": CAPTURE_STUDIO_WIDGET, "command": "select_transition", "parameter": "fade"},
                {"widget": CAPTURE_STUDIO_WIDGET, "command": "rescan_sources"},
                {"widget": STREAM_DECK_PAD_WIDGET, "command": "configure_grid", "rows": 4, "columns": 5},
                {"widget": STREAM_DECK_PAD_WIDGET, "command": "assign_key", "index": 0, "label": "Record", "runs": "start_capture"},
                {"widget": STREAM_DECK_PAD_WIDGET, "command": "assign_key", "index": 1, "label": "Stop", "runs": "stop_capture"},
                {"widget": STREAM_DECK_PAD_WIDGET, "command": "assign_key", "index": 2, "label": "Clip", "runs": "save_replay_clip"},
                {"widget": STREAM_DECK_PAD_WIDGET, "command": "assign_key", "index": 3, "label": "Book", "runs": "run_playbook"},
                {"widget": STREAM_DECK_PAD_WIDGET, "command": "select_playbook", "parameter": "studio-check"},
                {"widget": STREAM_DECK_PAD_WIDGET, "command": "set_clip_window", "parameter": "2"}
            ]
        }),
    );
    assert_eq!(setup["isError"], false, "setup failed: {setup}");
    let bound = setup["structuredContent"]["studio_sync"]["bound"]
        .as_array()
        .unwrap();
    assert_eq!(bound.len(), 16);
    for entry in bound {
        assert_eq!(entry["studio"]["applied"], true, "unbound outcome: {entry}");
    }
    let status = call1("studio_status", json!({}))["structuredContent"].clone();
    assert_eq!(status["capture_settings"]["fps"], 30);
    assert_eq!(status["capture_settings"]["bitrate_kbps"], 6000);
    assert_eq!(status["capture_settings"]["codec"], "h264");
    assert_eq!(status["capture_settings"]["constant_frame_rate"], true);
    assert_eq!(status["capture_settings"]["multi_track_audio"], true);
    assert_eq!(status["capture_settings"]["transition"], "fade");

    // 2. Failed applies MUST surface as isError: true.
    let no_stream_ep = call1(
        "capture_studio_widgets",
        json!({"commands": [{"widget": CAPTURE_STUDIO_WIDGET, "command": "start_stream"}]}),
    );
    assert_eq!(
        no_stream_ep["isError"], true,
        "start_stream without endpoint must return isError: true: {no_stream_ep}"
    );
    let empty_clip = call1(
        "capture_studio_widgets",
        json!({"commands": [{"widget": STREAM_DECK_PAD_WIDGET, "command": "press_key", "index": 2}]}),
    );
    assert_eq!(
        empty_clip["isError"], true,
        "save_replay_clip on empty ring must return isError: true: {empty_clip}"
    );

    // 3. press_key forwards start_capture cleanly and recording state persists across calls.
    let started = call1(
        "capture_studio_widgets",
        json!({"commands": [{"widget": STREAM_DECK_PAD_WIDGET, "command": "press_key", "index": 0}]}),
    );
    assert_eq!(
        started["isError"], false,
        "press_key start_capture failed: {started}"
    );
    assert_eq!(started["structuredContent"]["live"]["recording"], true);
    assert_eq!(
        started["structuredContent"]["state"][STREAM_DECK_PAD_WIDGET]["keys"][0]["tally"],
        "on_air"
    );
    // Double start_capture across consecutive calls must fail consistently.
    let double_start = call1(
        "capture_studio_widgets",
        json!({"commands": [{"widget": CAPTURE_STUDIO_WIDGET, "command": "start_capture"}]}),
    );
    assert_eq!(
        double_start["isError"], true,
        "double start_capture must fail consistently: {double_start}"
    );

    // Wait until real Studio capture encodes real H.264 frames into ReplayBuffer.
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(30);
    loop {
        let status = call1("studio_status", json!({}))["structuredContent"].clone();
        if status["replay"]["packet_count"].as_u64().unwrap_or(0) > 3 {
            break;
        }
        assert!(
            status["capture"]["running"] == true && std::time::Instant::now() < deadline,
            "No replay packets from live recording. {status}"
        );
        std::thread::sleep(std::time::Duration::from_millis(50));
    }
    // Save replay clip via Macro Pad press_key (key 2 -> save_replay_clip, 2s window).
    let saved_clip = call1(
        "capture_studio_widgets",
        json!({"commands": [{"widget": STREAM_DECK_PAD_WIDGET, "command": "press_key", "index": 2}]}),
    );
    assert_eq!(
        saved_clip["isError"], false,
        "press_key clip save failed: {saved_clip}"
    );
    let clip_path = saved_clip["structuredContent"]["studio_sync"]["bound"][0]["studio"]["result"]
        ["saved"]
        .as_str()
        .expect("saved clip path");
    verify_mp4_playback(std::path::Path::new(clip_path));

    // Stop capture via Macro Pad press_key (key 1 -> stop_capture) on next call.
    let stopped = call1(
        "capture_studio_widgets",
        json!({"commands": [{"widget": STREAM_DECK_PAD_WIDGET, "command": "press_key", "index": 1}]}),
    );
    assert_eq!(
        stopped["isError"], false,
        "press_key stop_capture failed: {stopped}"
    );
    assert_eq!(stopped["structuredContent"]["live"]["recording"], false);
    assert_eq!(
        stopped["structuredContent"]["state"][STREAM_DECK_PAD_WIDGET]["keys"][0]["tally"],
        "off"
    );

    // Run real playbook via Macro Pad press_key (key 3 -> run_playbook).
    let pb_run = call1(
        "capture_studio_widgets",
        json!({"commands": [{"widget": STREAM_DECK_PAD_WIDGET, "command": "press_key", "index": 3}]}),
    );
    assert_eq!(
        pb_run["isError"], false,
        "press_key playbook failed: {pb_run}"
    );
    assert_eq!(
        pb_run["structuredContent"]["studio_sync"]["bound"][0]["studio"]["result"]["actions_run"],
        1
    );
    let muted =
        call1("studio_status", json!({}))["structuredContent"]["audio_tracks"][0]["muted"].clone();
    assert_eq!(
        muted, true,
        "playbook must have mutated live studio track 1"
    );

    // 4. Restart --serve (Process 2) on same data dir and verify state restoration + SRT streaming.
    let udp = std::net::UdpSocket::bind("127.0.0.1:0")
        .unwrap()
        .local_addr()
        .unwrap();
    let phrase = "capture studio stream test";
    drop(server1);

    let endpoint = format!("srt://{udp}?mode=caller");
    let (server2, port2, key2) = start_serve_process(
        bin,
        &dir,
        None,
        &[
            ("DISC_LIBRARY_SRT_PASSPHRASE", phrase),
            ("DISC_CAPTURE_STREAM", &endpoint),
        ],
    );
    let call2 = |name: &str, args: Value| {
        rpc_call(
            port2,
            &key2,
            "tools/call",
            json!({"name": name, "arguments": args}),
        )
    };
    let after_restart = call2("capture_studio_widgets", json!({}));
    assert_eq!(after_restart["isError"], false, "{after_restart}");
    let cs2 = &after_restart["structuredContent"]["state"][CAPTURE_STUDIO_WIDGET];
    let pad2 = &after_restart["structuredContent"]["state"][STREAM_DECK_PAD_WIDGET];
    assert_eq!(cs2["frame_rate"], 30);
    assert_eq!(cs2["bitrate_kbps"], 6000);
    assert_eq!(cs2["codec"], "h264");
    assert_eq!(cs2["constant_frame_rate"], true);
    assert_eq!(cs2["multi_track_audio"], true);
    assert_eq!(cs2["transition"], "fade");
    assert_eq!(pad2["rows"], 4);
    assert_eq!(pad2["columns"], 5);
    assert_eq!(pad2["keys"][0]["command"], "start_capture");
    assert_eq!(pad2["clip_window_seconds"], 2);

    // Use the sender's srt.timeout_ms (30,000 ms by default) for each
    // transport phase. The start RPC waits for both handshake and video.
    let transport_ms = disc_library::settings_registry::SettingsRegistry::new()
        .get_int("srt.timeout_ms")
        .unwrap();
    let phase = std::time::Duration::from_millis(transport_ms.try_into().unwrap());
    // The live receiver fixture reads four complete transport packets.
    let mut receiver = std::process::Command::new(workspace_binary::verified(bin))
        .env("DISC_LIBRARY_DATA", &dir)
        .env("DISC_LIBRARY_SRT_PASSPHRASE", phrase)
        .args([
            "--transport-srt",
            "live-receive",
            &json!({"role": "listener", "bind": udp.to_string(), "count": 4, "timeout_ms": transport_ms})
                .to_string(),
        ])
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped())
        .spawn()
        .unwrap();
    let receiver_stderr = drain_stderr(receiver.stderr.take());
    wait_udp_bound(udp);

    let stream_start = rpc_with_timeout(
        port2,
        &key2,
        "tools/call",
        json!({"name": "capture_studio_widgets", "arguments": {
            "commands": [{"widget": CAPTURE_STUDIO_WIDGET, "command": "start_stream"}]
        }}),
        phase + phase,
    );
    assert_eq!(
        stream_start["isError"], false,
        "start_stream failed: {stream_start}"
    );
    assert_eq!(stream_start["structuredContent"]["live"]["streaming"], true);
    let recv_out = receiver.wait_with_output().unwrap();
    let recv_err = receiver_stderr
        .and_then(|handle| handle.join().ok())
        .unwrap_or_default();
    if !recv_out.status.success() {
        let diag_status = call2("studio_status", json!({}));
        let diag_stop = call2(
            "capture_studio_widgets",
            json!({"commands": [{"widget": CAPTURE_STUDIO_WIDGET, "command": "stop_stream"}]}),
        );
        panic!(
            "SRT receiver failed: {}\nstudio_status={diag_status}\nstop_stream={diag_stop}",
            String::from_utf8_lossy(&recv_err)
        );
    }
    let stream_stop = call2(
        "capture_studio_widgets",
        json!({"commands": [{"widget": CAPTURE_STUDIO_WIDGET, "command": "stop_stream"}]}),
    );
    assert_eq!(
        stream_stop["isError"], false,
        "stop_stream failed: {stream_stop}"
    );
    assert_eq!(stream_stop["structuredContent"]["live"]["streaming"], false);

    drop(server2);
    let _ = std::fs::remove_dir_all(&dir);
}

fn assert_widget_entrypoints(
    binary: &std::path::Path,
    data: &std::path::Path,
    cwd: &std::path::Path,
    snapshot: &std::path::Path,
) {
    let cli = std::process::Command::new(workspace_binary::verified(binary))
        .current_dir(cwd)
        .env("DISC_LIBRARY_DATA", data)
        .args(["--capture-studio-widgets", "{}"])
        .output()
        .unwrap();
    assert!(
        cli.status.success(),
        "CLI in {cwd:?}: {}",
        String::from_utf8_lossy(&cli.stderr)
    );
    let report: Value = serde_json::from_slice(&cli.stdout).unwrap();
    assert!(report["state"][CAPTURE_STUDIO_WIDGET].is_object());
    assert!(report["state"][STREAM_DECK_PAD_WIDGET].is_object());

    let (server, port, key) = start_serve_process(binary, data, Some(cwd), &[]);
    let tools = rpc_call(port, &key, "tools/list", json!({}));
    assert!(tools["tools"]
        .as_array()
        .unwrap()
        .iter()
        .any(|tool| tool["name"] == "dvd_remote"));
    let keymap = rpc_call(
        port,
        &key,
        "tools/call",
        json!({
            "name":"dvd_remote", "arguments":{"action":"keymap"}
        }),
    );
    assert_eq!(
        keymap["structuredContent"]["keymap"]["select"], "enter",
        "{keymap}"
    );
    let invalid = rpc_call(port, &key, "tools/call", json!({"name": "capture_studio_widgets", "arguments": {"commands": 7}}));
    assert_eq!(invalid["isError"], true, "invalid operation must fail locally: {invalid}");
    let valid = rpc_call(port, &key, "tools/call", json!({"name": "capture_studio_widgets", "arguments": {"commands": []}}));
    assert_eq!(valid["isError"], false, "valid operation must recover: {valid}");
    let settings = rpc_call(
        port,
        &key,
        "settings.get",
        json!({"key": "audio.attack_ms"}),
    );
    assert_eq!(settings["value"], 1.0, "{settings}");
    drop(server);

    let gui = bounded_output(
        std::process::Command::new(workspace_binary::verified(binary))
            .current_dir(cwd)
            .env("DISC_LIBRARY_DATA", data)
            .arg("--snapshot")
            .arg(snapshot)
            .arg("capture"),
    );
    assert!(
        gui.status.success(),
        "GUI in {cwd:?}: {}",
        String::from_utf8_lossy(&gui.stderr)
    );
    assert!(std::fs::metadata(snapshot).unwrap().len() > 0);
}

#[test]
fn relocated_binary_uses_embedded_widgets_when_disk_copy_is_corrupt() {
    let root = scratch_dir("relocated-bin");
    let data = root.join("data");
    let reloc = root.join("install");
    let widgets_dir = reloc.join("design").join("widgets");
    let outside_cwd = root.join("empty-cwd");
    std::fs::create_dir_all(&data).unwrap();
    std::fs::create_dir_all(&widgets_dir).unwrap();
    std::fs::create_dir_all(&outside_cwd).unwrap();
    enable_mcp_settings(&data);

    let src_bin = std::path::Path::new(env!("CARGO_BIN_EXE_disc-library"));
    let reloc_bin = reloc.join(src_bin.file_name().unwrap());
    std::fs::copy(src_bin, &reloc_bin).unwrap();
    std::fs::write(
        widgets_dir.join("widget.disc-library.capture-studio.dzv3"),
        CAPTURE_STUDIO_SOURCE,
    )
    .unwrap();
    std::fs::write(
        widgets_dir.join("widget.disc-library.macro-pad.dzv3"),
        STREAM_DECK_PAD_SOURCE,
    )
    .unwrap();

    assert_widget_entrypoints(
        &reloc_bin,
        &data,
        &outside_cwd,
        &root.join("capture-ok.png"),
    );

    // Reproduce the missing-digest startup failure with an otherwise valid
    // file. Corrupt metadata should be visible only in explicit diagnostics.
    let source = root.join("source.ppm");
    let pixels = b"P6\n2 1\n255\n\x01\x02\x03\x04\x05\x06";
    std::fs::write(&source, pixels).unwrap();
    for case in ["valid", "missing", "stale"] {
        let mut declaration: Value = serde_json::from_str(CAPTURE_STUDIO_SOURCE).unwrap();
        match case {
            "missing" => { declaration.as_object_mut().unwrap().remove("content_digest"); }
            "stale" => declaration["content_digest"] = json!(format!("sha256:{}", "0".repeat(64))),
            _ => {}
        }
        std::fs::write(
            widgets_dir.join("widget.disc-library.capture-studio.dzv3"),
            serde_json::to_vec(&declaration).unwrap(),
        )
        .unwrap();
        let run = |args: &[&str]| {
            std::process::Command::new(&reloc_bin)
                .current_dir(&outside_cwd)
                .env("DISC_LIBRARY_DATA", &data)
                .args(args)
                .output()
                .unwrap()
        };
        let diagnostic = run(&["--widget-diagnostics"]);
        assert_eq!(diagnostic.status.success(), case == "valid",
            "{case}: {}", String::from_utf8_lossy(&diagnostic.stderr));
        assert!(run(&["--settings-get", "capture.mode"]).status.success());
        let snapshot = root.join(format!("{case}.png"));
        assert!(run(&["--snapshot", snapshot.to_str().unwrap(), "operations-dvd_nav"]).status.success());
        assert!(std::fs::read(snapshot).unwrap().starts_with(b"\x89PNG\r\n\x1a\n"));
        let (serve, port, key) = start_serve_process(&reloc_bin, &data, Some(&outside_cwd), &[]);
        let request = |output: &std::path::Path| {
            rpc_call(
                port,
                &key,
                "tools/call",
                json!({
                    "name":"video_filters", "arguments":{"source":source, "output":output,
                        "effects":[{"effect":"crop_pad","crop_width":1,"crop_height":1}]}
                }),
            )
        };
        assert_eq!(request(&source)["isError"], true);
        assert_eq!(std::fs::read(&source).unwrap(), pixels);
        let output = root.join(format!("{case}.ppm"));
        assert_eq!(request(&output)["isError"], false);
        assert_eq!(std::fs::read(output).unwrap(), b"P6\n1 1\n255\n\x01\x02\x03");
        drop(serve);
    }

    // 2. Corrupt on-disk declarations MUST NOT block live CLI, --serve, or GUI startup
    // (R5/R8 closure-gate eradication: live surfaces bind embedded declarations), while
    // explicit offline declaration validation still detects corrupt documents.
    let document = widgets_dir.join("widget.disc-library.capture-studio.dzv3");
    std::fs::write(&document, "{corrupt-widget-json").unwrap();
    std::fs::write(
        widgets_dir.join("widget.disc-library.capture-monitor-picker.dzv3"),
        "{corrupt-picker-json",
    )
    .unwrap();
    assert!(
        validate_declaration(
            &std::fs::read_to_string(&document).unwrap(),
            CAPTURE_STUDIO_WIDGET,
            &CAPTURE_STUDIO_COMMANDS,
        )
        .is_err(),
        "offline validator must reject corrupt widget JSON"
    );
    assert_widget_entrypoints(
        &reloc_bin,
        &data,
        &outside_cwd,
        &root.join("capture-fallback.png"),
    );

    let _ = std::fs::remove_dir_all(&root);
}

#[test]
fn cli_refuses_live_only_studio_actions_while_preserving_persistent_config_and_non_live_keys() {
    let dir = scratch_dir("cli-live-refusal");
    let bin = std::path::Path::new(env!("CARGO_BIN_EXE_disc-library"));

    // 1. Persistent configuration (including assigning keys to live commands and
    // registering/selecting playbooks) succeeds cleanly on CLI without faking live state.
    let setup = json!({
        "commands": [
            {"widget": CAPTURE_STUDIO_WIDGET, "command": "set_frame_rate", "parameter": "60"},
            {"widget": STREAM_DECK_PAD_WIDGET, "command": "assign_key", "index": 0, "label": "Start Rec", "runs": "start_capture"},
            {"widget": STREAM_DECK_PAD_WIDGET, "command": "assign_key", "index": 1, "label": "Stop Rec", "runs": "stop_capture"},
            {"widget": STREAM_DECK_PAD_WIDGET, "command": "assign_key", "index": 2, "label": "Start Stream", "runs": "start_stream"},
            {"widget": STREAM_DECK_PAD_WIDGET, "command": "assign_key", "index": 3, "label": "Stop Stream", "runs": "stop_stream"},
            {"widget": STREAM_DECK_PAD_WIDGET, "command": "assign_key", "index": 4, "label": "Clip", "runs": "save_replay_clip"},
            {"widget": STREAM_DECK_PAD_WIDGET, "command": "assign_key", "index": 5, "label": "Book", "runs": "run_playbook"},
            {"widget": STREAM_DECK_PAD_WIDGET, "command": "assign_key", "index": 6, "label": "Next Src", "runs": "select_next_source"},
            {"widget": STREAM_DECK_PAD_WIDGET, "command": "register_playbook", "parameter": "studio-check"},
            {"widget": STREAM_DECK_PAD_WIDGET, "command": "select_playbook", "parameter": "studio-check"}
        ]
    });
    let setup_out = std::process::Command::new(workspace_binary::verified(bin))
        .env("DISC_LIBRARY_DATA", &dir)
        .args(["--capture-studio-widgets", &setup.to_string()])
        .output()
        .unwrap();
    assert!(
        setup_out.status.success(),
        "persistent CLI config failed: {}",
        String::from_utf8_lossy(&setup_out.stderr)
    );
    let setup_json: Value = serde_json::from_slice(&setup_out.stdout).unwrap();
    assert_eq!(setup_json["live"]["recording"], false);
    assert_eq!(setup_json["live"]["streaming"], false);

    // 2. Every live-only action (studio direct, default widget, pad direct/forwarded,
    // press_key bound to persisted or same-batch live actions) MUST fail non-zero with
    // a clear error referencing `--serve` or the GUI and never return fake exit-0 receipts.
    let live_cases = vec![
        json!({"commands": [{"widget": CAPTURE_STUDIO_WIDGET, "command": "start_capture"}]}),
        json!({"commands": [{"widget": CAPTURE_STUDIO_WIDGET, "command": "stop_capture"}]}),
        json!({"commands": [{"widget": CAPTURE_STUDIO_WIDGET, "command": "start_stream"}]}),
        json!({"commands": [{"widget": CAPTURE_STUDIO_WIDGET, "command": "stop_stream"}]}),
        json!({"commands": [{"widget": CAPTURE_STUDIO_WIDGET, "command": "save_replay_clip"}]}),
        json!({"commands": [{"widget": CAPTURE_STUDIO_WIDGET, "command": "save_replay_clip", "parameter": "15"}]}),
        json!({"commands": [{"command": "start_capture"}]}),
        json!({"commands": [{"widget": STREAM_DECK_PAD_WIDGET, "command": "save_replay_clip"}]}),
        json!({"commands": [{"widget": STREAM_DECK_PAD_WIDGET, "command": "run_playbook"}]}),
        json!({"commands": [{"widget": STREAM_DECK_PAD_WIDGET, "command": "run_playbook", "parameter": "studio-check"}]}),
        json!({"commands": [{"widget": STREAM_DECK_PAD_WIDGET, "command": "start_capture"}]}),
        json!({"commands": [{"widget": STREAM_DECK_PAD_WIDGET, "command": "stop_capture"}]}),
        json!({"commands": [{"widget": STREAM_DECK_PAD_WIDGET, "command": "start_stream"}]}),
        json!({"commands": [{"widget": STREAM_DECK_PAD_WIDGET, "command": "stop_stream"}]}),
        json!({"commands": [{"widget": STREAM_DECK_PAD_WIDGET, "command": "press_key", "index": 0}]}),
        json!({"commands": [{"widget": STREAM_DECK_PAD_WIDGET, "command": "press_key", "index": 1}]}),
        json!({"commands": [{"widget": STREAM_DECK_PAD_WIDGET, "command": "press_key", "index": 2}]}),
        json!({"commands": [{"widget": STREAM_DECK_PAD_WIDGET, "command": "press_key", "index": 3}]}),
        json!({"commands": [{"widget": STREAM_DECK_PAD_WIDGET, "command": "press_key", "index": 4}]}),
        json!({"commands": [{"widget": STREAM_DECK_PAD_WIDGET, "command": "press_key", "index": 5}]}),
        json!({"commands": [
            {"widget": STREAM_DECK_PAD_WIDGET, "command": "assign_key", "index": 7, "label": "Inline Rec", "runs": "start_capture"},
            {"widget": STREAM_DECK_PAD_WIDGET, "command": "press_key", "index": 7}
        ]}),
    ];
    for payload in live_cases {
        let out = std::process::Command::new(workspace_binary::verified(bin))
            .env("DISC_LIBRARY_DATA", &dir)
            .args(["--capture-studio-widgets", &payload.to_string()])
            .output()
            .unwrap();
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(
            !out.status.success(),
            "CLI unexpectedly returned exit 0 for live-only payload {payload}: stdout={}",
            String::from_utf8_lossy(&out.stdout)
        );
        assert!(
            stderr.contains("--serve") && stderr.contains("GUI"),
            "CLI live-action error must direct caller to --serve or GUI for {payload}: {stderr}"
        );
    }

    // 3. A mixed batch containing a config change plus a live-only action must fail
    // non-zero and must NOT partially persist the config change.
    let mixed = json!({
        "commands": [
            {"widget": CAPTURE_STUDIO_WIDGET, "command": "set_frame_rate", "parameter": "240"},
            {"widget": CAPTURE_STUDIO_WIDGET, "command": "start_capture"}
        ]
    });
    let mixed_out = std::process::Command::new(workspace_binary::verified(bin))
        .env("DISC_LIBRARY_DATA", &dir)
        .args(["--capture-studio-widgets", &mixed.to_string()])
        .output()
        .unwrap();
    assert!(
        !mixed_out.status.success(),
        "mixed batch must fail non-zero"
    );

    // 4. Non-live press_key (key 6 -> select_next_source) works cleanly and persists,
    // while frame_rate remains 60 (untouched by the failed mixed batch).
    let non_live_press = json!({
        "commands": [
            {"widget": STREAM_DECK_PAD_WIDGET, "command": "press_key", "index": 6}
        ]
    });
    let press_out = std::process::Command::new(workspace_binary::verified(bin))
        .env("DISC_LIBRARY_DATA", &dir)
        .args(["--capture-studio-widgets", &non_live_press.to_string()])
        .output()
        .unwrap();
    assert!(
        press_out.status.success(),
        "non-live press_key failed: {}",
        String::from_utf8_lossy(&press_out.stderr)
    );
    let press_json: Value = serde_json::from_slice(&press_out.stdout).unwrap();
    assert_eq!(press_json["state"][CAPTURE_STUDIO_WIDGET]["frame_rate"], 60);
    assert_eq!(
        press_json["state"][CAPTURE_STUDIO_WIDGET]["source"],
        "Window"
    );
    assert_eq!(press_json["live"]["recording"], false);
    assert_eq!(press_json["live"]["streaming"], false);

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn local_widget_audit_keeps_its_search_order_without_disabling_the_runtime() {
    let root = scratch_dir("cwd-widgets-no-fallthrough");
    let data = root.join("data");
    std::fs::create_dir_all(&data).unwrap();
    enable_mcp_settings(&data);

    let bin = std::path::Path::new(env!("CARGO_BIN_EXE_disc-library"));
    let manifest = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"));

    // The auditor must identify the local tree even when files are missing.
    // Production entrypoints can still use the built-in controls.
    let check_runtime = |binary: &std::path::Path, cwd: &std::path::Path, label: &str| {
        assert_widget_entrypoints(binary, &data, cwd, &root.join(format!("snap-{label}.png")));
    };

    let empty_cwd = root.join("empty-widgets");
    std::fs::create_dir_all(empty_cwd.join("design").join("widgets")).unwrap();
    assert_eq!(
        capture_studio_widgets::resolve_widget_document_path_in(
            &[empty_cwd.clone(), manifest.clone()],
            CAPTURE_STUDIO_DOCUMENT_PATH,
        ),
        Some(empty_cwd.join(CAPTURE_STUDIO_DOCUMENT_PATH)),
        "empty CWD design/widgets must not fall through to manifest"
    );
    check_runtime(bin, &empty_cwd, "empty-cwd");

    // 2. Incomplete CWD design/widgets (only capture-studio present, macro-pad missing).
    let incomplete_pad = root.join("incomplete-pad");
    let incomplete_pad_dir = incomplete_pad.join("design").join("widgets");
    std::fs::create_dir_all(&incomplete_pad_dir).unwrap();
    std::fs::write(
        incomplete_pad_dir.join("widget.disc-library.capture-studio.dzv3"),
        CAPTURE_STUDIO_SOURCE,
    )
    .unwrap();
    assert_eq!(
        capture_studio_widgets::resolve_widget_document_path_in(
            &[incomplete_pad.clone(), manifest.clone()],
            STREAM_DECK_PAD_DOCUMENT_PATH,
        ),
        Some(incomplete_pad.join(STREAM_DECK_PAD_DOCUMENT_PATH)),
        "incomplete CWD design/widgets must not fall through for missing pad declaration"
    );
    check_runtime(bin, &incomplete_pad, "incomplete-pad");

    // 3. Incomplete CWD design/widgets (only macro-pad present, capture-studio missing).
    let incomplete_studio = root.join("incomplete-studio");
    let incomplete_studio_dir = incomplete_studio.join("design").join("widgets");
    std::fs::create_dir_all(&incomplete_studio_dir).unwrap();
    std::fs::write(
        incomplete_studio_dir.join("widget.disc-library.macro-pad.dzv3"),
        STREAM_DECK_PAD_SOURCE,
    )
    .unwrap();
    check_runtime(bin, &incomplete_studio, "incomplete-studio");

    // A stale digest is development metadata, not a startup dependency.
    let stale_cwd = root.join("stale-digest");
    let stale_dir = stale_cwd.join("design").join("widgets");
    std::fs::create_dir_all(&stale_dir).unwrap();
    let mut stale: Value = serde_json::from_str(CAPTURE_STUDIO_SOURCE).unwrap();
    stale["content_digest"] = Value::from(format!("sha256:{}", "0".repeat(64)));
    std::fs::write(
        stale_dir.join("widget.disc-library.capture-studio.dzv3"),
        serde_json::to_vec(&stale).unwrap(),
    )
    .unwrap();
    check_runtime(bin, &stale_cwd, "stale-digest");

    // 4. Non-directory file at CWD design/widgets remains visible to the auditor.
    let file_cwd = root.join("file-widgets");
    std::fs::create_dir_all(file_cwd.join("design")).unwrap();
    std::fs::write(file_cwd.join("design").join("widgets"), "not-a-directory").unwrap();
    assert_eq!(
        capture_studio_widgets::resolve_widget_document_path_in(
            &[file_cwd.clone(), manifest.clone()],
            CAPTURE_STUDIO_DOCUMENT_PATH,
        ),
        Some(file_cwd.join(CAPTURE_STUDIO_DOCUMENT_PATH)),
        "regular file at CWD design/widgets must not fall through to manifest"
    );
    check_runtime(bin, &file_cwd, "file-widgets");

    // 5. Dangling symlink at CWD design/widgets remains visible to the auditor.
    #[cfg(unix)]
    {
        let broken_link_cwd = root.join("broken-link-widgets");
        std::fs::create_dir_all(broken_link_cwd.join("design")).unwrap();
        std::os::unix::fs::symlink(
            root.join("does-not-exist"),
            broken_link_cwd.join("design").join("widgets"),
        )
        .unwrap();
        assert_eq!(
            capture_studio_widgets::resolve_widget_document_path_in(
                &[broken_link_cwd.clone(), manifest.clone()],
                CAPTURE_STUDIO_DOCUMENT_PATH,
            ),
            Some(broken_link_cwd.join(CAPTURE_STUDIO_DOCUMENT_PATH)),
            "dangling symlink at CWD design/widgets must not fall through to manifest"
        );
        check_runtime(bin, &broken_link_cwd, "broken-link-widgets");
    }

    // 6. Standalone relocated binary also works with empty CWD
    // design/widgets, while returning None when no candidate root has design/widgets at all.
    let standalone_dir = root.join("standalone");
    let clean_cwd = root.join("clean-cwd");
    std::fs::create_dir_all(&standalone_dir).unwrap();
    std::fs::create_dir_all(&clean_cwd).unwrap();
    let standalone_bin = standalone_dir.join(bin.file_name().unwrap());
    std::fs::copy(bin, &standalone_bin).unwrap();
    check_runtime(&standalone_bin, &empty_cwd, "standalone-empty-cwd");
    assert_eq!(
        capture_studio_widgets::resolve_widget_document_path_in(
            &[standalone_dir, clean_cwd],
            CAPTURE_STUDIO_DOCUMENT_PATH,
        ),
        None,
        "standalone roots without any design/widgets legitimately fall back to embedded"
    );

    let _ = std::fs::remove_dir_all(&root);
}

#[test]
fn web_page_source_is_added_and_configured_from_capture_studio_widget_to_live_scene() {
    // 1. Capture Studio .dzv3 declaration exposes web_page in source_kinds and web_page_url control.
    let doc: Value = serde_json::from_str(CAPTURE_STUDIO_SOURCE).expect("capture studio parses");
    let source_node = nodes_of(&doc["object_tree"])
        .into_iter()
        .find(|n| n["id"] == "widget.disc-library.capture-studio.content.source")
        .expect("source node exists");
    let kinds = source_node["properties"]["source_kinds"]
        .as_array()
        .expect("source_kinds declared");
    assert!(
        kinds.iter().any(|k| k == "web_page"),
        "capture-studio.dzv3 must declare web_page source kind: {kinds:?}"
    );
    let web_node = nodes_of(&doc["object_tree"])
        .into_iter()
        .find(|n| n["id"] == "widget.disc-library.capture-studio.content.web-page-url")
        .expect("web-page-url node exists");
    assert_eq!(web_node["properties"]["field"], "web_page_url");
    assert_eq!(web_node["properties"]["command"], "configure_web_page");

    // 2. CaptureStudioState configures a live web page source and round-trips through persistence.
    let root = scratch_dir("web-page-studio-widget");
    let page = root.join("overlay.html");
    std::fs::write(
        &page,
        "<!DOCTYPE html><html><body style=\"background:#00ff00\"></body></html>",
    )
    .unwrap();
    let page_url = page.display().to_string();

    let mut studio = CaptureStudioState::new();
    let configured = studio
        .configure_web_page(&page_url, Some("Scoreboard"))
        .expect("configure web page source");
    assert_eq!(configured, "Scoreboard");
    assert_eq!(studio.selected_source().kind, SourceKind::WebPage);
    assert_eq!(studio.selected_source().name, "Scoreboard");
    assert_eq!(studio.web_page_url(), page_url);
    let restored = CaptureStudioState::from_state(&studio.to_state()).expect("restore state");
    assert_eq!(restored.selected_source().kind, SourceKind::WebPage);
    assert_eq!(restored.selected_source().name, "Scoreboard");
    assert_eq!(restored.web_page_url(), page_url);

    // 3. Live --serve wires Capture Studio configure_web_page straight to the active Studio scene.
    let data = root.join("data");
    std::fs::create_dir_all(&data).unwrap();
    enable_mcp_settings(&data);
    let bin = std::path::Path::new(env!("CARGO_BIN_EXE_disc-library"));
    let (server, port, key) = start_serve_process(bin, &data, None, &[]);

    let reply = rpc_call(
        port,
        &key,
        "tools/call",
        json!({
            "name": "capture_studio_widgets",
            "arguments": {
                "input": {
                    "commands": [
                        {
                            "widget": CAPTURE_STUDIO_WIDGET,
                            "command": "configure_web_page",
                            "name": "LowerThird",
                            "url": page_url,
                            "width": 640,
                            "height": 360,
                            "fps": 25
                        }
                    ]
                }
            }
        }),
    );
    assert_eq!(reply["isError"], false, "RPC failed: {reply}");
    let sc = &reply["structuredContent"];
    assert_eq!(
        sc["state"][CAPTURE_STUDIO_WIDGET]["source"],
        "LowerThird"
    );
    let bound = sc["studio_sync"]["bound"]
        .as_array()
        .expect("studio_sync bound outcomes");
    assert_eq!(bound.len(), 1, "{sc}");
    assert_eq!(bound[0]["outcome"], "web_page_configured");
    assert_eq!(bound[0]["studio"]["applied"], true);
    let layers = bound[0]["studio"]["result"]["layers"]
        .as_array()
        .expect("scene layers");
    let web_layer = layers
        .iter()
        .find(|layer| layer["kind"] == "web_page")
        .expect("live web_page layer added to active scene");
    let parsed_spec: serde_json::Value = web_layer["source"]
        .as_str()
        .and_then(|spec| serde_json::from_str(spec).ok())
        .expect("web_page layer source should be valid JSON spec");
    assert_eq!(
        parsed_spec["url"].as_str(),
        Some(page_url.as_str()),
        "web_page layer should carry configured url: {web_layer}"
    );
    assert_eq!(
        parsed_spec["fps"].as_u64(),
        Some(25),
        "web_page layer should carry configured fps: {web_layer}"
    );

    drop(server);
    let _ = std::fs::remove_dir_all(&root);
}

#[test]
fn clip_receipt_duration_formatting_distinguishes_actual_duration_from_requested_window() {
    use capture_studio_widgets::{format_clip_duration_ms, ClipReceipt};

    assert_eq!(format_clip_duration_ms(0), "0.0 s");
    assert_eq!(format_clip_duration_ms(33), "33 ms");
    assert_eq!(format_clip_duration_ms(999), "999 ms");
    assert_eq!(format_clip_duration_ms(1_000), "1 s");
    assert_eq!(format_clip_duration_ms(2_940), "2.9 s");
    assert_eq!(format_clip_duration_ms(2_982), "3.0 s");
    assert_eq!(format_clip_duration_ms(60_000), "60 s");
    // Uncapped multi-hour/multi-day durations preserve exact tenths with no cap.
    assert_eq!(format_clip_duration_ms(100_000_500), "100000.5 s");

    let short_actual = ClipReceipt {
        requested_seconds: 60,
        duration_ms: Some(2_982),
        retention_grown: true,
        packet_count: 90,
        byte_count: 24_576,
        empty: false,
        saved_path: Some("/tmp/replay.mp4".to_owned()),
    };
    assert_eq!(short_actual.pad_summary(), "Saved 3.0 s (req 60 s, 90 pkts)");
    assert_eq!(
        short_actual.studio_summary(),
        "last clip 3.0 s (req 60 s, 90 pkts)"
    );

    let sub_second = ClipReceipt {
        requested_seconds: 30,
        duration_ms: Some(450),
        retention_grown: false,
        packet_count: 14,
        byte_count: 4_096,
        empty: false,
        saved_path: Some("/tmp/short.mp4".to_owned()),
    };
    assert_eq!(sub_second.pad_summary(), "Saved 450 ms (req 30 s, 14 pkts)");
    assert_eq!(
        sub_second.studio_summary(),
        "last clip 450 ms (req 30 s, 14 pkts)"
    );

    // Unmeasured widget-only receipts must not falsely report "Saved N s".
    let unmeasured = ClipReceipt {
        requested_seconds: 60,
        duration_ms: None,
        retention_grown: false,
        packet_count: 0,
        byte_count: 0,
        empty: true,
        saved_path: None,
    };
    assert_eq!(unmeasured.pad_summary(), "Requested 60 s (0 pkts)");
    assert_eq!(unmeasured.studio_summary(), "last clip req 60 s (0 pkts)");
}

#[test]
fn bounded_output_drains_large_stdout_and_concurrent_serve_binds_distinct_ports() {
    let dir_a = scratch_dir("serve-ephemeral-a");
    let dir_b = scratch_dir("serve-ephemeral-b");
    enable_mcp_settings(&dir_a);
    enable_mcp_settings(&dir_b);
    let bin = std::path::Path::new(env!("CARGO_BIN_EXE_disc-library"));

    // `--settings-describe` emits well over Linux's 65,536-byte default pipe
    // buffer (16 * 4,096 B); `bounded_output` must drain concurrently rather
    // than blocking on a full pipe until the 30-second deadline.
    let described = bounded_output(
        std::process::Command::new(workspace_binary::verified(bin))
            .env("DISC_LIBRARY_DATA", &dir_a)
            .arg("--settings-describe"),
    );
    assert!(
        described.status.success(),
        "--settings-describe failed: {}",
        String::from_utf8_lossy(&described.stderr)
    );
    assert!(
        described.stdout.len() > 65_536,
        "expected >65,536 bytes from --settings-describe to exercise pipe draining, got {}",
        described.stdout.len()
    );
    let _: Value = serde_json::from_slice(&described.stdout).expect("valid settings-describe JSON");

    let (server_a, port_a, key_a) = start_serve_process(bin, &dir_a, None, &[]);
    let (server_b, port_b, key_b) = start_serve_process(bin, &dir_b, None, &[]);
    assert_ne!(port_a, port_b, "concurrent --serve 0 instances must bind distinct ports");
    let status_a = rpc_call(
        port_a,
        &key_a,
        "tools/call",
        json!({"name": "studio_status", "arguments": {}}),
    );
    let status_b = rpc_call(
        port_b,
        &key_b,
        "tools/call",
        json!({"name": "studio_status", "arguments": {}}),
    );
    assert_eq!(status_a["isError"], false, "{status_a}");
    assert_eq!(status_b["isError"], false, "{status_b}");
    drop(server_b);
    drop(server_a);
    let _ = std::fs::remove_dir_all(&dir_a);
    let _ = std::fs::remove_dir_all(&dir_b);
}

#[path = "support/workspace_binary.rs"]
mod workspace_binary;
