//! The checks the two new widget declarations and their bindings carry.
//!
//! The tests prove the four things the wave owes: every shipped declaration
//! parses against the widget slot catalog, the digest every declaration
//! carries is the digest of the document it sits in, every label the
//! declarations draw is a neutral domain label with no version number in it,
//! and the basic and professional state bindings round-trip through the
//! canonical state document in both modes. The refusals are proved the same
//! way every check in this tree is proved: a mutation that should fail the
//! contract must fail it, and a mutation that should not must not.

#[path = "../src/studio_mixer_widgets.rs"]
mod studio_mixer_widgets;

use studio_mixer_widgets::{
    canonical_json, forbidden_label, parse_declaration, parse_json, parse_json_declaration,
    sha256_hex, version_number, Json, StudioAudioMixer, StudioMode, TimelineScopes,
    TimelineState, AUDIO_MIXER_SOURCE, AUDIO_MIXER_WIDGET_FILE, AUDIO_MIXER_WIDGET_ID,
    FADER_DEFAULT_DB, MIXER_MONITOR_COMMAND, MIXER_RESET_COMMAND,
    SYNC_OFFSET_DEFAULT_MS, TIMELINE_CUT_COMMAND, TIMELINE_RIPPLE_COMMAND,
    TIMELINE_RESET_COMMAND, TIMELINE_SCOPES_SOURCE, TIMELINE_SCOPES_WIDGET_FILE,
    TIMELINE_SCOPES_WIDGET_ID, WIDGET_CATALOG, WIDGET_CATALOG_NAME,
    WIDGET_CATALOG_CONTRACT, ZOOM_DEFAULT_SCALE,
};

/// The audio mixer declaration as this tree ships it.
fn mixer_declaration() -> studio_mixer_widgets::Declaration {
    parse_declaration(AUDIO_MIXER_SOURCE, AUDIO_MIXER_WIDGET_ID)
        .expect("the audio mixer declaration reads")
}

/// The timeline and scopes declaration as this tree ships it.
fn timeline_declaration() -> studio_mixer_widgets::Declaration {
    parse_declaration(TIMELINE_SCOPES_SOURCE, TIMELINE_SCOPES_WIDGET_ID)
        .expect("the timeline declaration reads")
}

/// One sine wave at one frequency, amplitude and length.
fn sine(frequency: f64, amplitude: f64, seconds: f64, sample_rate: u32) -> Vec<f64> {
    let total = (seconds * sample_rate as f64) as usize;
    (0..total)
        .map(|index| {
            amplitude
                * (2.0 * std::f64::consts::PI * frequency * index as f64
                    / sample_rate as f64)
                .sin()
        })
        .collect()
}

/// The declared document with the root node's title replaced, so the label
/// rule and the digest check can be proved against a mutation of the shipped
/// declaration.
fn with_root_title(declaration_source: &str, title: &str) -> Json {
    let document = parse_json(declaration_source).expect("the declaration parses");
    let mut root = match document {
        Json::Object(map) => map,
        _ => panic!("the declaration is an object"),
    };
    let object_tree = match root.get_mut("object_tree") {
        Some(Json::Object(map)) => map,
        _ => panic!("the declaration declares an object tree"),
    };
    let properties = match object_tree.get_mut("properties") {
        Some(Json::Object(map)) => map,
        _ => panic!("the root carries properties"),
    };
    properties.insert("title".to_owned(), Json::Str(title.to_owned()));
    Json::Object(root)
}

// ---------------------------------------------------------------------------
// Declaration parsing
// ---------------------------------------------------------------------------

#[test]
fn the_audio_mixer_declaration_parses() {
    let declaration = mixer_declaration();
    assert_eq!(declaration.id, AUDIO_MIXER_WIDGET_ID);
    assert_eq!(declaration.title, "Studio Audio Mixer");
    assert!(!declaration.labels.is_empty());
    assert_eq!(
        declaration.state_matrix,
        vec!["idle", "mixing", "monitored"]
    );
    assert_eq!(
        declaration.commands(),
        vec![
            MIXER_MONITOR_COMMAND.to_owned(),
            MIXER_RESET_COMMAND.to_owned()
        ]
    );
    assert_eq!(
        declaration.root().slot,
        "root",
        "the root binds the root slot"
    );
    assert!(
        std::path::Path::new(AUDIO_MIXER_WIDGET_FILE).exists(),
        "the file the constant names is the file the tree ships"
    );
    let content = declaration
        .node(&format!("{AUDIO_MIXER_WIDGET_ID}.content"))
        .expect("the content group is declared");
    assert_eq!(content.kind, "component.layout.group");
    assert_eq!(content.widget_class, "group");
    assert_eq!(content.slot, "content");
    assert!(content.minimum_width.is_some() && content.minimum_height.is_some());
    assert!(!content.children.is_empty());
}

#[test]
fn the_timeline_scopes_declaration_parses() {
    let declaration = timeline_declaration();
    assert_eq!(declaration.id, TIMELINE_SCOPES_WIDGET_ID);
    assert_eq!(declaration.title, "Timeline and Scopes");
    assert!(!declaration.labels.is_empty());
    assert_eq!(
        declaration.state_matrix,
        vec!["empty", "playing", "paused"]
    );
    assert_eq!(
        declaration.commands(),
        vec![
            TIMELINE_CUT_COMMAND.to_owned(),
            TIMELINE_RIPPLE_COMMAND.to_owned(),
            TIMELINE_RESET_COMMAND.to_owned()
        ]
    );
    assert_eq!(declaration.root().slot, "root");
    assert!(
        std::path::Path::new(TIMELINE_SCOPES_WIDGET_FILE).exists(),
        "the file the constant names is the file the tree ships"
    );
    let playhead = declaration
        .node(&format!("{TIMELINE_SCOPES_WIDGET_ID}.content.playhead"))
        .expect("the playhead is declared");
    assert_eq!(playhead.kind, "component.control.scrub_bar");
    assert_eq!(playhead.widget_class, "scrub_bar");
}

#[test]
fn every_declaration_slot_matches_the_catalog_position_by_position() {
    for declaration in [mixer_declaration(), timeline_declaration()] {
        assert_eq!(declaration.slots.len(), WIDGET_CATALOG.len());
        for (index, slot) in declaration.slots.iter().enumerate() {
            let expected = WIDGET_CATALOG[index];
            assert_eq!(slot.id, expected.id, "slot {index} is in catalog order");
            assert_eq!(slot.kind, expected.kind);
            assert_eq!(slot.order, expected.order);
            assert_eq!(slot.min, expected.min);
            assert_eq!(slot.max, expected.max);
            assert_eq!(slot.optional, expected.optional);
            assert_eq!(
                slot.nesting,
                expected.nesting.iter().map(|entry| entry.to_string()).collect::<Vec<_>>(),
                "slot {} nests what the catalog says",
                slot.id
            );
        }
    }
}

#[test]
fn the_catalog_constants_name_the_product_contract() {
    assert_eq!(studio_mixer_widgets::SOURCE_FORMAT, "widget.source");
    assert_eq!(WIDGET_CATALOG_NAME, "slot_catalog.widget");
    assert_eq!(WIDGET_CATALOG_CONTRACT, "widget-slot-catalog");
    assert_eq!(
        WIDGET_CATALOG
            .iter()
            .map(|slot| slot.id)
            .collect::<Vec<_>>(),
        vec!["content", "decoration", "status", "actions", "future_extensions"]
    );
    assert_eq!(
        WIDGET_CATALOG[4].nesting,
        ["widget", "resource"],
        "the future extension slot nests widgets and resources"
    );
}

#[test]
fn a_declaration_under_a_wrong_identifier_is_refused() {
    let error = parse_declaration(AUDIO_MIXER_SOURCE, "widget.disc-library.other")
        .expect_err("a wrong identifier is refused");
    assert!(
        error.contains("declares the identifier"),
        "the refusal names the identifier: {error}"
    );
}

#[test]
fn a_declaration_with_one_slot_few_is_refused() {
    let document = parse_json(AUDIO_MIXER_SOURCE).expect("the declaration parses");
    let mut root = match document {
        Json::Object(map) => map,
        _ => panic!("the declaration is an object"),
    };
    let mut slots = match root.get("slots") {
        Some(Json::Array(items)) => items.clone(),
        _ => panic!("the declaration declares slots"),
    };
    slots.remove(2);
    root.insert("slots".to_owned(), Json::Array(slots));
    let error = parse_json_declaration(&Json::Object(root), AUDIO_MIXER_WIDGET_ID)
        .expect_err("a declaration with four slots is refused");
    assert!(
        error.contains("the declaration declares 4 slots, the catalog declares 5"),
        "the refusal names the count: {error}"
    );
}

#[test]
fn a_slot_out_of_catalog_order_is_refused() {
    let document = parse_json(AUDIO_MIXER_SOURCE).expect("the declaration parses");
    let mut root = match document {
        Json::Object(map) => map,
        _ => panic!("the declaration is an object"),
    };
    let mut slots = match root.get("slots") {
        Some(Json::Array(items)) => items.clone(),
        _ => panic!("the declaration declares slots"),
    };
    slots.swap(2, 3);
    root.insert("slots".to_owned(), Json::Array(slots));
    let error = parse_json_declaration(&Json::Object(root), AUDIO_MIXER_WIDGET_ID)
        .expect_err("a slot out of catalog order is refused");
    assert!(
        error.contains("slot 2 is actions, the catalog declares status"),
        "the refusal names the position: {error}"
    );
}

// ---------------------------------------------------------------------------
// The canonical digest check
// ---------------------------------------------------------------------------

#[test]
fn the_digest_of_each_declaration_is_its_own() {
    for source in [AUDIO_MIXER_SOURCE, TIMELINE_SCOPES_SOURCE] {
        let document = parse_json(source).expect("the declaration parses");
        let declared = match &document {
            Json::Object(map) => match map.get("content_digest") {
                Some(Json::Str(text)) => text.clone(),
                _ => panic!("the declaration declares a content digest"),
            },
            _ => panic!("the declaration is an object"),
        };
        let mut body = match document {
            Json::Object(map) => Json::Object(map.clone()),
            _ => Json::Null,
        };
        if let Json::Object(map) = &mut body {
            map.remove("content_digest");
        }
        let canonical = canonical_json(&body);
        let computed = format!("sha256:{}", sha256_hex(canonical.as_bytes()));
        assert_eq!(computed, declared, "the digest is the digest of the document");
    }
}

#[test]
fn a_changed_document_breaks_the_digest() {
    let changed = with_root_title(AUDIO_MIXER_SOURCE, "Studio Mixer Controls");
    let error = parse_json_declaration(&changed, AUDIO_MIXER_WIDGET_ID)
        .expect_err("a changed document breaks the digest");
    assert_eq!(
        error,
        "the declared digest is not the digest of the document"
    );
}

#[test]
fn a_declaration_without_a_digest_is_refused() {
    let document = parse_json(TIMELINE_SCOPES_SOURCE).expect("the declaration parses");
    let mut root = match document {
        Json::Object(map) => map,
        _ => panic!("the declaration is an object"),
    };
    root.remove("content_digest");
    let error =
        parse_json_declaration(&Json::Object(root), TIMELINE_SCOPES_WIDGET_ID)
            .expect_err("a declaration without a digest is refused");
    assert_eq!(error, "the declaration declares no content digest");
}

// ---------------------------------------------------------------------------
// The label rule
// ---------------------------------------------------------------------------

#[test]
fn every_label_is_neutral_and_unnumbered() {
    for declaration in [mixer_declaration(), timeline_declaration()] {
        assert!(
            declaration.labels.len() > 20,
            "the declaration carries its labels: {}",
            declaration.labels.len()
        );
        for label in &declaration.labels {
            assert!(
                forbidden_label(label).is_none(),
                "{} carries the not neutral label {label:?}",
                declaration.id
            );
            assert!(
                version_number(label).is_none(),
                "{} carries the version {label:?}",
                declaration.id
            );
        }
    }
}

#[test]
fn a_label_that_is_not_neutral_is_refused() {
    let mut tree = match parse_json(AUDIO_MIXER_SOURCE).expect("parses") {
        Json::Object(map) => map,
        _ => panic!("the declaration is an object"),
    };
    let object_tree = match tree.get_mut("object_tree") {
        Some(Json::Object(map)) => map,
        _ => panic!("the declaration declares an object tree"),
    };
    let semantics = match object_tree.get_mut("semantics") {
        Some(Json::Object(map)) => map,
        _ => panic!("the root carries semantics"),
    };
    semantics.insert(
        "name".to_owned(),
        Json::Str("The Dazzle Panel".to_owned()),
    );
    let error = parse_json_declaration(&Json::Object(tree), AUDIO_MIXER_WIDGET_ID)
        .expect_err("a not neutral label is refused");
    assert!(
        error.contains("not a neutral domain label"),
        "the refusal names the rule: {error}"
    );
}

#[test]
fn a_version_shown_in_a_label_is_refused() {
    let changed = with_root_title(TIMELINE_SCOPES_SOURCE, "Timeline 1.0");
    let error = parse_json_declaration(&changed, TIMELINE_SCOPES_WIDGET_ID)
        .expect_err("a version in user-facing text is refused");
    assert!(
        error.contains("in user-facing text"),
        "the refusal names the rule: {error}"
    );
}

#[test]
fn the_label_rule_catches_whole_words_only() {
    assert_eq!(forbidden_label("The Dazzle Panel"), Some("dazzle"));
    assert_eq!(forbidden_label("observed at the edge"), None);
    assert_eq!(forbidden_label("modelling the mix"), None);
    assert_eq!(version_number("Timeline 1.0"), Some("1.0"));
    assert_eq!(version_number("Track 1 of 12"), None);
    assert_eq!(version_number("port 8080"), None);
}

// ---------------------------------------------------------------------------
// The declaration and the binding agree
// ---------------------------------------------------------------------------

#[test]
fn the_mode_control_matches_the_binding_modes() {
    for (declaration, id) in [
        (mixer_declaration(), AUDIO_MIXER_WIDGET_ID),
        (timeline_declaration(), TIMELINE_SCOPES_WIDGET_ID),
    ] {
        let mode = declaration
            .node(&format!("{id}.content.mode"))
            .expect("the mode control is declared");
        let declared: Vec<String> = match mode.properties.get("modes") {
            Some(Json::Array(items)) => items
                .iter()
                .map(|item| match item {
                    Json::Str(text) => text.clone(),
                    _ => panic!("the mode names are text"),
                })
                .collect(),
            _ => panic!("the mode control declares its modes"),
        };
        assert_eq!(
            declared,
            StudioMode::all()
                .iter()
                .map(|mode| mode.id().to_owned())
                .collect::<Vec<_>>(),
            "the mode control names the modes the binding carries"
        );
        assert_eq!(
            mode.properties.get("control"),
            Some(&Json::Str("exclusive_pair".to_owned())),
            "the mode control is an exclusive pair"
        );
    }
}

#[test]
fn the_labels_name_the_modes_and_states_in_product_words() {
    assert_eq!(StudioMode::Basic.label(), "Basic Mode");
    assert_eq!(StudioMode::Professional.label(), "Professional Mode");
    assert_eq!(studio_mixer_widgets::MixerState::Idle.label(), "idle");
    assert_eq!(studio_mixer_widgets::MixerState::Mixing.label(), "mixing");
    assert_eq!(
        studio_mixer_widgets::MixerState::Monitored.label(),
        "monitored"
    );
    assert_eq!(TimelineState::Empty.label(), "stopped");
    assert_eq!(TimelineState::Playing.label(), "playing");
    assert_eq!(TimelineState::Paused.label(), "paused");
}

#[test]
fn the_state_matrices_match_the_bindings() {
    let mixer = mixer_declaration();
    assert_eq!(
        mixer.state_matrix,
        studio_mixer_widgets::MixerState::all()
            .iter()
            .map(|state| state.id().to_owned())
            .collect::<Vec<_>>()
    );
    let timeline = timeline_declaration();
    assert_eq!(
        timeline.state_matrix,
        TimelineState::all()
            .iter()
            .map(|state| state.id().to_owned())
            .collect::<Vec<_>>()
    );
}

#[test]
fn the_commands_match_the_bindings() {
    let mixer = mixer_declaration();
    assert_eq!(
        mixer.commands(),
        vec![
            MIXER_MONITOR_COMMAND.to_owned(),
            MIXER_RESET_COMMAND.to_owned()
        ]
    );
    let timeline = timeline_declaration();
    assert_eq!(
        timeline.commands(),
        vec![
            TIMELINE_CUT_COMMAND.to_owned(),
            TIMELINE_RIPPLE_COMMAND.to_owned(),
            TIMELINE_RESET_COMMAND.to_owned()
        ]
    );
}

#[test]
fn every_node_is_bound_to_a_declared_slot_and_carries_a_stable_identifier() {
    for declaration in [mixer_declaration(), timeline_declaration()] {
        for node in &declaration.nodes {
            if node.id == declaration.root().id {
                assert_eq!(node.slot, "root");
                continue;
            }
            assert!(
                declaration.slot(&node.slot).is_some(),
                "{} binds {} to the undeclared slot {}",
                declaration.id,
                node.id,
                node.slot
            );
            let characters: Vec<char> = node.stable_id.chars().collect();
            assert_eq!(characters.len(), 36, "{} carries an identifier", node.id);
            assert!(
                node.minimum_width.is_some() && node.minimum_height.is_some(),
                "{} declares its geometry",
                node.id
            );
            assert!(!node.kind.is_empty() && !node.widget_class.is_empty());
        }
    }
}

// ---------------------------------------------------------------------------
// The mixer state binding round-trips
// ---------------------------------------------------------------------------

#[test]
fn the_mixer_state_round_trips_in_the_professional_mode() {
    let mut mixer = StudioAudioMixer::new();
    mixer.set_mode(StudioMode::Professional);
    let first = mixer.add_track();
    let second = mixer.add_track();
    assert_eq!((first, second), (0, 1));
    assert_eq!(mixer.track_count(), 2);
    mixer.set_fader_db(first, -3.5).expect("the fader takes");
    mixer.set_fader_db(second, 12.25).expect("the fader takes");
    mixer.set_muted(first, true).expect("the mute takes");
    mixer.set_solo(second, true).expect("the solo takes");
    mixer.set_sync_offset_ms(first, 12.5).expect("the offset takes");
    mixer.set_equalizer(first, true).expect("the equalizer takes");
    mixer.set_noise_gate(first, true).expect("the gate takes");
    mixer.set_compressor(second, true).expect("the compressor takes");
    mixer.set_sidechain(second, true).expect("the sidechain takes");
    mixer.set_de_esser(first, true).expect("the de-esser takes");
    mixer.set_limiter(second, true).expect("the limiter takes");
    let reading = mixer
        .measure_loudness(&sine(1000.0, 1.0, 2.0, 48000), 48000)
        .expect("the measurement runs");
    assert!(reading.is_some());
    mixer.monitor_mix();
    assert_eq!(mixer.state(), studio_mixer_widgets::MixerState::Monitored);

    let document = mixer.to_state_json();
    assert!(
        !document.contains(' '),
        "the state document is the canonical form"
    );
    assert_eq!(
        document,
        canonical_json(&parse_json(&document).expect("the state parses")),
        "the state document is fixed by canonicalisation"
    );
    let restored = StudioAudioMixer::from_state_json(&document)
        .expect("the state document reads");
    assert_eq!(restored, mixer, "the state round-trips in the professional mode");
    assert_eq!(restored.mode(), StudioMode::Professional);
    assert_eq!(
        restored.track(first).expect("the track is carried").fader_db,
        -3.5
    );
    assert_eq!(restored.loudness_lufs(), mixer.loudness_lufs());
}

#[test]
fn the_mixer_state_round_trips_in_the_basic_mode() {
    let mut mixer = StudioAudioMixer::new();
    assert_eq!(mixer.mode(), StudioMode::Basic);
    let first = mixer.add_track();
    mixer.set_fader_db(first, -6.0).expect("the fader takes");
    mixer.set_muted(first, true).expect("the mute takes");
    mixer.set_solo(first, true).expect("the solo takes");
    // The professional values are held from the professional mode and keep
    // their values across the switch to the basic mode.
    mixer.set_mode(StudioMode::Professional);
    mixer.set_sync_offset_ms(first, -20.0).expect("the offset takes");
    mixer.set_equalizer(first, true).expect("the equalizer takes");
    mixer.set_mode(StudioMode::Basic);
    assert_eq!(
        mixer.track(first).expect("the track is carried").sync_offset_ms,
        -20.0,
        "the value survives the mode switch"
    );
    assert_eq!(
        mixer.track(first).expect("the track is carried").equalizer,
        true,
        "the value survives the mode switch"
    );

    let document = mixer.to_state_json();
    let restored = StudioAudioMixer::from_state_json(&document)
        .expect("the state document reads");
    assert_eq!(restored, mixer, "the state round-trips in the basic mode");
    assert_eq!(restored.mode(), StudioMode::Basic);
}

#[test]
fn a_professional_control_is_refused_in_the_basic_mode() {
    let mut mixer = StudioAudioMixer::new();
    let first = mixer.add_track();
    let refusals = vec![
        mixer
            .set_sync_offset_ms(first, 5.0)
            .expect_err("the offset is refused in the basic mode"),
        mixer
            .set_equalizer(first, true)
            .expect_err("the equalizer is refused in the basic mode"),
        mixer
            .set_noise_gate(first, true)
            .expect_err("the gate is refused in the basic mode"),
        mixer
            .set_compressor(first, true)
            .expect_err("the compressor is refused in the basic mode"),
        mixer
            .set_sidechain(first, true)
            .expect_err("the sidechain is refused in the basic mode"),
        mixer
            .set_de_esser(first, true)
            .expect_err("the de-esser is refused in the basic mode"),
        mixer
            .set_limiter(first, true)
            .expect_err("the limiter is refused in the basic mode"),
    ];
    for refusal in refusals {
        assert!(matches!(
            refusal,
            studio_mixer_widgets::MixerError::RequiresProfessionalMode { .. }
        ));
    }
    mixer.set_mode(StudioMode::Professional);
    mixer.set_sync_offset_ms(first, 5.0).expect("the offset takes");
    mixer.set_equalizer(first, true).expect("the equalizer takes");
    mixer.set_noise_gate(first, true).expect("the gate takes");
    mixer.set_compressor(first, true).expect("the compressor takes");
    mixer.set_sidechain(first, true).expect("the sidechain takes");
    mixer.set_de_esser(first, true).expect("the de-esser takes");
    mixer.set_limiter(first, true).expect("the limiter takes");
}

#[test]
fn an_unknown_track_is_refused() {
    let mut mixer = StudioAudioMixer::new();
    mixer.add_track();
    assert_eq!(
        mixer.set_fader_db(4, 0.0).expect_err("the track is not in the mix"),
        studio_mixer_widgets::MixerError::UnknownTrack { index: 4 }
    );
    assert!(mixer.track(4).is_none());
}

#[test]
fn a_fader_of_no_finite_level_is_refused() {
    let mut mixer = StudioAudioMixer::new();
    let first = mixer.add_track();
    assert!(matches!(
        mixer
            .set_fader_db(first, f64::NAN)
            .expect_err("the level is not finite"),
        studio_mixer_widgets::MixerError::FaderNotFinite { held } if held.is_nan()
    ));
    // The offset control is shown in the professional mode only, so the
    // professional mode must hold before the finiteness refusal can be read.
    mixer.set_mode(StudioMode::Professional);
    assert!(matches!(
        mixer
            .set_sync_offset_ms(first, f64::INFINITY)
            .expect_err("the offset is not finite"),
        studio_mixer_widgets::MixerError::SyncOffsetNotFinite { held }
            if held.is_infinite()
    ));
    assert_eq!(
        mixer.track(first).expect("the track is carried").fader_db,
        FADER_DEFAULT_DB,
        "the refused level leaves the fader where it was"
    );
    assert_eq!(
        mixer.track(first).expect("the track is carried").sync_offset_ms,
        SYNC_OFFSET_DEFAULT_MS,
        "the refused offset leaves the track where it was"
    );
}

#[test]
fn the_mixer_starts_at_the_values_the_mix_starts_from() {
    let mixer = StudioAudioMixer::new();
    assert_eq!(mixer.mode(), StudioMode::Basic);
    assert_eq!(mixer.track_count(), 0);
    assert_eq!(mixer.state(), studio_mixer_widgets::MixerState::Idle);
    assert!(mixer.loudness_lufs().is_none());
    let first = {
        let mut mixer = mixer.clone();
        mixer.add_track()
    };
    assert_eq!(first, 0);
    let mut mixer = mixer.clone();
    let index = mixer.add_track();
    mixer.set_fader_db(index, -12.0).expect("the fader takes");
    mixer.set_muted(index, true).expect("the mute takes");
    assert_eq!(mixer.state(), studio_mixer_widgets::MixerState::Mixing);
    mixer.reset();
    assert_eq!(mixer, StudioAudioMixer::new());
    assert_eq!(mixer.mode(), StudioMode::Basic);
    assert_eq!(mixer.track_count(), 0);
    assert_eq!(
        mixer.track(0),
        None,
        "the reset empties the mix"
    );
}

// ---------------------------------------------------------------------------
// The loudness engine
// ---------------------------------------------------------------------------

#[test]
fn the_loudness_measurement_matches_the_published_filter() {
    // The golden reading is computed by an independent implementation of the
    // published K-weighting filter over a full-scale one kilohertz tone: the
    // engine and the mirror agree on the coefficients and the gates, so the
    // reading matches to well within a tenth of a loudness unit.
    let reading = studio_mixer_widgets::gated_loudness_lufs(
        &sine(1000.0, 1.0, 2.0, 48000),
        48000,
    )
    .expect("the tone reads");
    assert!(
        (reading - (-3.0036555010104022)).abs() < 0.001,
        "the reading is the published reading: {reading}"
    );
}

#[test]
fn the_loudness_measurement_is_deterministic_and_monotone() {
    let signal = sine(1000.0, 1.0, 2.0, 48000);
    let first = studio_mixer_widgets::gated_loudness_lufs(&signal, 48000);
    let second = studio_mixer_widgets::gated_loudness_lufs(&signal, 48000);
    assert_eq!(first, second, "the measurement is deterministic");
    let louder = studio_mixer_widgets::gated_loudness_lufs(
        &sine(1000.0, 2.0, 2.0, 48000),
        48000,
    )
    .expect("the louder tone reads");
    let quieter = studio_mixer_widgets::gated_loudness_lufs(
        &sine(1000.0, 0.5, 2.0, 48000),
        48000,
    )
    .expect("the quieter tone reads");
    let base = first.expect("the tone reads");
    assert!(
        (louder - base - 6.0206).abs() < 0.01,
        "doubling the level adds six decibels: {louder} against {base}"
    );
    assert!(
        (base - quieter - 6.0206).abs() < 0.01,
        "halving the level takes six decibels: {base} against {quieter}"
    );
    let low = studio_mixer_widgets::gated_loudness_lufs(
        &sine(100.0, 1.0, 2.0, 48000),
        48000,
    )
    .expect("the low tone reads");
    assert!(
        low < base,
        "the weighting reads the low tone below the high one: {low} against {base}"
    );
    // A derived rate reads the same published reading: the derived
    // coefficients at forty-eight kHz are close to the published pair.
    let derived = studio_mixer_widgets::gated_loudness_lufs(
        &sine(1000.0, 1.0, 2.0, 48001),
        48001,
    )
    .expect("the derived rate reads");
    assert!(
        (derived - base).abs() < 0.01,
        "the derived rate reads the published reading: {derived} against {base}"
    );
}

#[test]
fn a_silent_mix_reports_no_loudness() {
    let mut mixer = StudioAudioMixer::new();
    mixer.add_track();
    assert_eq!(
        mixer
            .measure_loudness(&[0.0; 96000], 48000)
            .expect("the measurement runs"),
        None,
        "silence reports no loudness"
    );
    assert_eq!(
        mixer.measure_loudness(&[], 48000).expect("the measurement runs"),
        None,
        "no samples report no loudness"
    );
    assert_eq!(
        mixer
            .measure_loudness(&sine(1000.0, 1.0, 1.0, 48000), 0)
            .expect_err("the rate must stand above zero"),
        studio_mixer_widgets::MixerError::SampleRateNotPositive { held: 0 }
    );
    assert!(mixer.loudness_lufs().is_none());
    assert_eq!(
        studio_mixer_widgets::gated_loudness_lufs(&[0.0; 10], 0),
        None
    );
}

// ---------------------------------------------------------------------------
// The timeline state binding round-trips
// ---------------------------------------------------------------------------

#[test]
fn the_timeline_state_round_trips_in_both_modes() {
    let mut timeline = TimelineScopes::new();
    assert_eq!(timeline.mode(), StudioMode::Basic);
    timeline
        .move_playhead_to(1234.5)
        .expect("the playhead takes");
    timeline.set_zoom_scale(2.5).expect("the zoom takes");
    timeline.set_scope_waveform(true);
    timeline.set_mode(StudioMode::Professional);
    timeline
        .set_ripple_edit(true)
        .expect("the ripple tool takes");
    timeline.set_cut_tool(true).expect("the cut tool takes");
    timeline
        .set_scope_rgb_parade(true)
        .expect("the parade takes");
    timeline
        .set_scope_vectorscope(true)
        .expect("the vectorscope takes");
    timeline
        .set_scope_histogram(true)
        .expect("the histogram takes");
    timeline.play().expect("the transport runs");
    timeline.advance_ms(500.0).expect("the playhead advances");
    timeline.cut_at_playhead().expect("the cut lands");
    timeline.pause().expect("the transport holds");
    assert_eq!(timeline.state(), TimelineState::Paused);

    let document = timeline.to_state_json();
    assert!(!document.contains(' '), "the state document is canonical");
    let restored = TimelineScopes::from_state_json(&document)
        .expect("the state document reads");
    assert_eq!(
        restored, timeline,
        "the state round-trips in the professional mode"
    );

    timeline.set_mode(StudioMode::Basic);
    let document = timeline.to_state_json();
    let restored = TimelineScopes::from_state_json(&document)
        .expect("the state document reads");
    assert_eq!(restored, timeline, "the state round-trips in the basic mode");
    assert_eq!(restored.mode(), StudioMode::Basic);
    assert_eq!(
        restored.playhead_ms(),
        1734.5,
        "the playhead keeps the position the transport carried it to"
    );
    assert!(timeline.scope_waveform());
    assert!(timeline.scope_rgb_parade());
    assert!(timeline.scope_vectorscope());
    assert!(timeline.scope_histogram());
    timeline.reset();
    assert_eq!(
        timeline,
        TimelineScopes::new(),
        "the reset returns the timeline to its start"
    );
}

#[test]
fn a_timeline_tool_is_refused_in_the_basic_mode() {
    let mut timeline = TimelineScopes::new();
    let refusals = vec![
        timeline
            .set_ripple_edit(true)
            .expect_err("the ripple tool is refused in the basic mode"),
        timeline
            .set_cut_tool(true)
            .expect_err("the cut tool is refused in the basic mode"),
        timeline
            .set_scope_rgb_parade(true)
            .expect_err("the parade is refused in the basic mode"),
        timeline
            .set_scope_vectorscope(true)
            .expect_err("the vectorscope is refused in the basic mode"),
        timeline
            .set_scope_histogram(true)
            .expect_err("the histogram is refused in the basic mode"),
    ];
    for refusal in refusals {
        assert!(matches!(
            refusal,
            studio_mixer_widgets::TimelineError::RequiresProfessionalMode {
                ..
            }
        ));
    }
    // The waveform scope is carried in both modes.
    timeline.set_scope_waveform(true);
    assert!(timeline.scope_waveform());
    timeline.set_mode(StudioMode::Professional);
    timeline.set_ripple_edit(true).expect("the ripple tool takes");
    timeline.set_cut_tool(true).expect("the cut tool takes");
    timeline
        .set_scope_rgb_parade(true)
        .expect("the parade takes");
    timeline
        .set_scope_vectorscope(true)
        .expect("the vectorscope takes");
    timeline
        .set_scope_histogram(true)
        .expect("the histogram takes");
    assert!(timeline.ripple_edit() && timeline.cut_tool());
}

#[test]
fn the_transport_moves_the_playhead_only_while_it_runs() {
    let mut timeline = TimelineScopes::new();
    assert_eq!(timeline.state(), TimelineState::Empty);
    assert_eq!(
        timeline.advance_ms(100.0).expect_err("the transport is stopped"),
        studio_mixer_widgets::TimelineError::NotPlaying
    );
    timeline.play().expect("the transport runs");
    assert_eq!(timeline.state(), TimelineState::Playing);
    assert_eq!(
        timeline.play().expect_err("the transport already runs"),
        studio_mixer_widgets::TimelineError::AlreadyPlaying
    );
    timeline.advance_ms(100.0).expect("the playhead advances");
    assert_eq!(timeline.playhead_ms(), 100.0);
    timeline.pause().expect("the transport holds");
    assert_eq!(timeline.state(), TimelineState::Paused);
    assert_eq!(
        timeline.advance_ms(10.0).expect_err("the transport holds"),
        studio_mixer_widgets::TimelineError::NotPlaying
    );
    timeline
        .move_playhead_to(500.0)
        .expect("the playhead moves while held");
    assert_eq!(timeline.playhead_ms(), 500.0);
    timeline.stop();
    assert_eq!(timeline.state(), TimelineState::Empty);
    assert_eq!(timeline.playhead_ms(), 0.0);
    assert!(timeline
        .move_playhead_to(-1.0)
        .is_err(),
        "the playhead cannot rest before the start"
    );
    assert!(timeline.move_playhead_to(f64::NAN).is_err());
    timeline.play().expect("the transport runs");
    timeline
        .move_playhead_to(10.0)
        .expect("the playhead moves");
    assert!(timeline
        .advance_ms(-20.0)
        .is_err(),
        "the playhead cannot be moved before the start"
    );
    assert!(timeline.advance_ms(f64::NAN).is_err());
    timeline.set_zoom_scale(0.0).expect_err("the scale must stand above zero");
    timeline.set_zoom_scale(-2.0).expect_err("the scale must stand above zero");
    timeline.set_zoom_scale(f64::NAN).expect_err("the scale must be finite");
    timeline.set_zoom_scale(1.0).expect("the scale takes");
    assert_eq!(timeline.zoom_scale(), 1.0);
    assert_eq!(timeline.zoom_scale(), ZOOM_DEFAULT_SCALE);
}

#[test]
fn a_cut_lands_where_the_playhead_rests() {
    let mut timeline = TimelineScopes::new();
    timeline.set_mode(StudioMode::Professional);
    assert_eq!(
        timeline.cut_at_playhead().expect_err("the cut tool is not in use"),
        studio_mixer_widgets::TimelineError::CutToolNotInUse
    );
    timeline.set_cut_tool(true).expect("the cut tool takes");
    timeline.move_playhead_to(1000.0).expect("the playhead moves");
    assert_eq!(timeline.cut_at_playhead().expect("the cut lands"), 1000.0);
    assert_eq!(timeline.cuts(), &[1000.0]);
    timeline.move_playhead_to(500.0).expect("the playhead moves");
    timeline.cut_at_playhead().expect("the cut lands");
    assert_eq!(
        timeline.cuts(),
        &[500.0, 1000.0],
        "the edit points stay in the order the timeline carries them"
    );
}

#[test]
fn the_ripple_delete_closes_the_tail() {
    let mut timeline = TimelineScopes::new();
    timeline.set_mode(StudioMode::Professional);
    timeline.set_cut_tool(true).expect("the cut tool takes");
    for position in [100.0, 400.0, 700.0, 1000.0] {
        timeline.move_playhead_to(position).expect("the playhead moves");
        timeline.cut_at_playhead().expect("the cut lands");
    }
    assert_eq!(timeline.cuts().len(), 4);
    // The ripple tool is not in use yet: the delete is refused.
    assert_eq!(
        timeline.ripple_delete().expect_err("the ripple tool is not in use"),
        studio_mixer_widgets::TimelineError::RippleToolNotInUse
    );
    timeline.set_ripple_edit(true).expect("the ripple tool takes");
    assert!(timeline.ripple_edit(), "the ripple tool is in use");
    timeline.move_playhead_to(500.0).expect("the playhead moves");
    let removed = timeline.ripple_delete().expect("the ripple delete runs");
    assert_eq!(removed, 2, "the edit points from the playhead onward leave");
    assert_eq!(timeline.cuts(), &[100.0, 400.0]);
    // Turning the tool off refuses the next delete.
    timeline.set_ripple_edit(false).expect("the tool takes");
    assert_eq!(
        timeline.ripple_delete().expect_err("the ripple tool is not in use"),
        studio_mixer_widgets::TimelineError::RippleToolNotInUse
    );
}

#[test]
fn a_state_document_of_the_wrong_shape_is_refused() {
    let mixer_errors = vec![
        StudioAudioMixer::from_state_json("{}")
            .expect_err("the empty document is refused"),
        StudioAudioMixer::from_state_json("[]")
            .expect_err("an array is not a state document"),
        StudioAudioMixer::from_state_json(
            r#"{"loudness_lufs":null,"mode":"expert","monitoring":false,"tracks":[]}"#,
        )
        .expect_err("the unknown mode is refused"),
        StudioAudioMixer::from_state_json(
            r#"{"loudness_lufs":null,"mode":"basic","monitoring":false}"#,
        )
        .expect_err("the missing tracks are refused"),
        StudioAudioMixer::from_state_json(
            r#"{"loudness_lufs":null,"mode":"basic","monitoring":"false","tracks":[]}"#,
        )
        .expect_err("the monitoring flag is not a flag"),
        StudioAudioMixer::from_state_json(
            r#"{"loudness_lufs":"-3.0","mode":"basic","monitoring":false,"tracks":[]}"#,
        )
        .expect_err("the loudness is not a number"),
        StudioAudioMixer::from_state_json(
            r#"{"loudness_lufs":null,"mode":"basic","monitoring":false,"tracks":[{"compressor":false,"equalizer":false,"fader_db":0.0,"limiter":false,"muted":false,"noise_gate":false,"solo":false}]}"#,
        )
        .expect_err("the track is missing its fields"),
    ];
    for error in &mixer_errors {
        assert!(!error.is_empty());
    }
    let timeline_errors = vec![
        TimelineScopes::from_state_json("{}")
            .expect_err("the empty document is refused"),
        TimelineScopes::from_state_json(
            r#"{"cuts":[],"mode":"basic","playhead_ms":0.0,"ripple_edit":false,"scope_histogram":false,"scope_rgb_parade":false,"scope_vectorscope":false,"scope_waveform":false,"state":"stopped","zoom_scale":1.0}"#,
        )
        .expect_err("the unknown state is refused"),
        TimelineScopes::from_state_json(
            r#"{"cuts":[],"mode":"basic","playhead_ms":-1.0,"ripple_edit":false,"scope_histogram":false,"scope_rgb_parade":false,"scope_vectorscope":false,"scope_waveform":false,"state":"empty","zoom_scale":1.0}"#,
        )
        .expect_err("the playhead is before the start"),
        TimelineScopes::from_state_json(
            r#"{"cuts":[],"mode":"basic","playhead_ms":0.0,"ripple_edit":false,"scope_histogram":false,"scope_rgb_parade":false,"scope_vectorscope":false,"scope_waveform":false,"state":"empty","zoom_scale":0.0}"#,
        )
        .expect_err("the zoom is not above zero"),
        TimelineScopes::from_state_json(
            r#"{"cuts":["1.0"],"cut_tool":false,"mode":"basic","playhead_ms":0.0,"ripple_edit":false,"scope_histogram":false,"scope_rgb_parade":false,"scope_vectorscope":false,"scope_waveform":false,"state":"empty","zoom_scale":1.0}"#,
        )
        .expect_err("the edit point is not a number"),
    ];
    for error in &timeline_errors {
        assert!(!error.is_empty());
    }
}

#[test]
fn the_state_documents_carry_the_defaults_the_controls_start_at() {
    let mixer = StudioAudioMixer::new();
    match parse_json(&mixer.to_state_json()).expect("the state parses") {
        Json::Object(entries) => {
            assert_eq!(
                entries.get("mode"),
                Some(&Json::Str("basic".to_owned())),
                "the mixer starts in the basic mode"
            );
            assert_eq!(entries.get("monitoring"), Some(&Json::Bool(false)));
            assert_eq!(
                entries.get("loudness_lufs"),
                Some(&Json::Null),
                "an unmeasured mix reports no loudness"
            );
            assert_eq!(entries.get("tracks"), Some(&Json::Array(Vec::new())));
        }
        _ => panic!("the state is an object"),
    }
    let timeline = TimelineScopes::new();
    match parse_json(&timeline.to_state_json()).expect("the state parses") {
        Json::Object(entries) => {
            assert_eq!(
                entries.get("mode"),
                Some(&Json::Str("basic".to_owned())),
                "the timeline starts in the basic mode"
            );
            assert_eq!(
                entries.get("state"),
                Some(&Json::Str("empty".to_owned())),
                "the transport starts stopped"
            );
            assert_eq!(
                entries.get("zoom_scale"),
                Some(&Json::Float(ZOOM_DEFAULT_SCALE))
            );
            assert_eq!(entries.get("playhead_ms"), Some(&Json::Float(0.0)));
            assert_eq!(entries.get("cuts"), Some(&Json::Array(Vec::new())));
            assert_eq!(entries.get("cut_tool"), Some(&Json::Bool(false)));
        }
        _ => panic!("the state is an object"),
    }
    assert_eq!(FADER_DEFAULT_DB, 0.0);
    assert_eq!(SYNC_OFFSET_DEFAULT_MS, 0.0);
}

#[test]
fn persisted_pre_upgrade_state_without_sidechain_or_de_esser_migrates_cleanly() {
    // Legacy state JSON written by master before `sidechain` and `de_esser` were added.
    let legacy = r#"{"loudness_lufs":-14.5,"mode":"professional","monitoring":true,"tracks":[{"compressor":true,"equalizer":true,"fader_db":-3.0,"limiter":true,"muted":false,"noise_gate":true,"solo":false,"sync_offset_ms":4.5}]}"#;
    let restored = StudioAudioMixer::from_state_json(legacy)
        .expect("legacy master state document without sidechain/de_esser must migrate");
    assert_eq!(restored.mode(), StudioMode::Professional);
    assert_eq!(restored.track_count(), 1);
    let track = restored.track(0).expect("track 0");
    assert_eq!(track.fader_db, -3.0);
    assert!(track.compressor);
    assert!(track.equalizer);
    assert!(track.noise_gate);
    assert!(track.limiter);
    assert!(!track.sidechain, "missing sidechain must default to false");
    assert!(!track.de_esser, "missing de_esser must default to false");

    // Non-boolean `de_esser` or `sidechain` must still be rejected.
    let bad_de_esser = r#"{"loudness_lufs":null,"mode":"basic","monitoring":false,"tracks":[{"compressor":false,"de_esser":123,"equalizer":false,"fader_db":0.0,"limiter":false,"muted":false,"noise_gate":false,"solo":false,"sync_offset_ms":0.0}]}"#;
    assert!(
        StudioAudioMixer::from_state_json(bad_de_esser).is_err(),
        "malformed de_esser type must be rejected"
    );
    assert_eq!(restored.monitor_device(), "Default");
}

#[test]
fn monitor_device_stop_monitor_and_clean_neutral_declarations() {
    let mut mixer = StudioAudioMixer::new();
    mixer.add_track();
    mixer.set_monitor_device("Studio Headphones");
    assert_eq!(mixer.monitor_device(), "Studio Headphones");
    mixer.monitor_mix();
    assert!(mixer.is_monitoring());
    assert_eq!(mixer.state(), studio_mixer_widgets::MixerState::Monitored);
    mixer.stop_monitor();
    assert!(!mixer.is_monitoring());
    assert_eq!(mixer.state(), studio_mixer_widgets::MixerState::Mixing);

    let json = mixer.to_state_json();
    let restored = StudioAudioMixer::from_state_json(&json).expect("round-trip with monitor_device");
    assert_eq!(restored.monitor_device(), "Studio Headphones");
    assert!(!restored.is_monitoring());

    for src in [AUDIO_MIXER_SOURCE, TIMELINE_SCOPES_SOURCE] {
        let lower = src.to_ascii_lowercase();
        for banned in ["dazzle", "opentelemetry", "sota", "component.v3", "/home/shawn"] {
            assert!(
                !lower.contains(banned),
                "shipped widget declaration must not contain {banned:?}"
            );
        }
    }
}
