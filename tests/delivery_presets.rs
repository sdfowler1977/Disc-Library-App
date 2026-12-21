//! Delivery preset catalog tests.
//!
//! Every published preset is resolved by its identifier, and every built-in
//! preset is measured against the limits of the target it is delivered to.
//! The runtime extension is proved two ways - the command line and the JSON
//! file - with rates, frame rates and picture sizes far past every published
//! limit, which the catalog carries rather than refuses. The JSON export is
//! carried through a round trip with the readable format marker enforced,
//! and the export is measured against the product's own metadata rule: it
//! names the work and nothing that made it. The size estimate is proved
//! exact against hand-computed byte counts, including the rounding rule,
//! and the compatibility estimator is proved to report every published
//! limit in both directions. The request surface - the one entry point the
//! command line and the served RPC both reach - is proved over its whole
//! action list: list, plan, add, replace, import and export.

#[path = "../src/delivery_presets.rs"]
mod delivery_presets;

// The product's own metadata rule, included by path exactly as the sibling
// interchange test includes it: the export must obey the playback-only rule
// the product enforces on every file it writes, and the export's free text
// must pass the rule's own provenance test. `metadata` reaches `types`
// through `super::`, the way it reaches its siblings in the product.
#[path = "../src/media_pipeline/types.rs"]
mod types;
#[path = "../src/media_pipeline/metadata.rs"]
mod metadata;

use delivery_presets::{
    compatibility, estimate, AudioSpec, CompatibilityCheck, CompatibilityReport, DeliveryPreset,
    DeliveryTarget, FORMAT_MARKER, FrameRate, PresetCatalog, VideoSpec,
};
use metadata::{looks_like_provenance, verify_clean_metadata};
use serde_json::{json, Value};
use std::{fs, path::Path};

/// The seven published presets, in catalog order: one per delivery
/// category, with the optical category carrying one preset per disc format.
const PUBLISHED: [(&str, &str); 7] = [
    ("archival-master", "Archival Master"),
    ("broadcast-mastering", "Broadcast Mastering"),
    ("web-streaming", "Web Streaming"),
    ("mobile-playback", "Mobile Playback"),
    ("optical-dvd", "Optical Disc DVD"),
    ("optical-bluray", "Optical Disc Blu-ray"),
    ("editing-intermediate", "Editing Intermediate"),
];

/// Build one valid preset of the shape the catalog carries, with the given
/// identifier and video rate, for the tests that extend and replace the
/// catalog.
fn custom_preset(id: &str, video_bitrate_bps: u64) -> DeliveryPreset {
    DeliveryPreset {
        id: id.to_owned(),
        label: format!("{id} fixture"),
        target: DeliveryTarget::File,
        container: "mp4".to_owned(),
        video: VideoSpec {
            width: 1_920,
            height: 1_080,
            frame_rate: FrameRate::new(30, 1),
            codec: "h264".to_owned(),
            bitrate_bps: video_bitrate_bps,
            gop_seconds: 1.0,
        },
        audio: AudioSpec {
            codec: "aac".to_owned(),
            channels: 2,
            sample_rate_hz: 48_000,
            bitrate_bps: 192_000,
        },
    }
}

/// Build one valid preset of the JSON shape the request surface carries,
/// with the given identifier and video rate.
fn custom_preset_json(id: &str, video_bitrate_bps: u64) -> Value {
    json!({
        "id": id,
        "label": format!("{id} fixture"),
        "target": "file",
        "container": "mp4",
        "video": {
            "width": 1_920,
            "height": 1_080,
            "frame_rate": "30/1",
            "codec": "h264",
            "bitrate_bps": video_bitrate_bps,
            "gop_seconds": 1.0,
        },
        "audio": {
            "codec": "aac",
            "channels": 2,
            "sample_rate_hz": 48_000,
            "bitrate_bps": 192_000,
        },
    })
}

/// Find one check of a compatibility report.
fn check<'a>(report: &'a CompatibilityReport, field: &str) -> &'a CompatibilityCheck {
    report
        .checks
        .iter()
        .find(|found| found.field == field)
        .unwrap_or_else(|| panic!("the report carries no {field} check: {:?}", report.checks))
}

/// Collect every string the document carries, keys included.
fn collect_strings(value: &Value, out: &mut Vec<String>) {
    match value {
        Value::String(text) => out.push(text.clone()),
        Value::Array(items) => {
            for item in items {
                collect_strings(item, out);
            }
        }
        Value::Object(map) => {
            for (key, item) in map {
                out.push(key.clone());
                collect_strings(item, out);
            }
        }
        _ => {}
    }
}

#[test]
fn the_catalog_resolves_every_published_preset() {
    let catalog = PresetCatalog::with_builtins();
    assert_eq!(catalog.presets().len(), PUBLISHED.len());
    for (preset, (id, label)) in catalog.presets().iter().zip(PUBLISHED) {
        assert_eq!(preset.id, id, "the catalog order is the published order");
        assert_eq!(preset.label, label);
        preset.validate().expect("a published preset carries the required shape");
        assert!(catalog.get(id).is_some());
        assert_eq!(
            DeliveryTarget::from_id(preset.target.id()),
            Some(preset.target)
        );
    }
    let mut ids: Vec<&str> = catalog.ids();
    ids.sort_unstable();
    let unique = ids.len();
    ids.dedup();
    assert_eq!(unique, PUBLISHED.len(), "the preset ids must be unique");
    let mut labels: Vec<&str> = catalog.presets().iter().map(|p| p.label.as_str()).collect();
    labels.sort_unstable();
    let unique = labels.len();
    labels.dedup();
    assert_eq!(unique, PUBLISHED.len(), "the preset labels must be unique");
}

#[test]
fn an_unknown_id_resolves_to_nothing() {
    let catalog = PresetCatalog::with_builtins();
    assert!(catalog.get("no-such-preset").is_none());
    assert!(catalog.get("").is_none());
    assert!(catalog.get("ARCHIVAL-MASTER").is_none(), "the id is exact");
    assert!(DeliveryTarget::from_id("file").is_some());
    assert!(DeliveryTarget::from_id("no-such-target").is_none());
}

#[test]
fn the_published_presets_fit_their_targets() {
    let catalog = PresetCatalog::with_builtins();
    for preset in catalog.presets() {
        let plan = estimate(preset, 3_600.0).expect("a published preset estimates");
        let report = compatibility(preset, &plan);
        assert!(
            report.compatible,
            "the preset {} does not fit its target: {:?}",
            preset.id,
            report.checks.iter().filter(|c| !c.compatible).collect::<Vec<_>>()
        );
    }
}

#[test]
fn an_override_lifts_the_bitrate_past_any_ceiling() {
    let mut catalog = PresetCatalog::with_builtins();
    catalog
        .apply_overrides(&[
            "web-streaming.video.bitrate_bps=500000000".to_owned(),
            "web-streaming.video.frame_rate=240/1".to_owned(),
            "web-streaming.video.width=7680".to_owned(),
            "web-streaming.video.height=4320".to_owned(),
            "web-streaming.video.gop_seconds=3600".to_owned(),
        ])
        .expect("nothing in the catalog caps a rate, a frame rate or a picture");
    let preset = catalog.get("web-streaming").expect("the preset stays");
    assert_eq!(preset.video.bitrate_bps, 500_000_000, "500 megabits per second");
    assert_eq!(preset.video.frame_rate, FrameRate::new(240, 1));
    assert!((preset.video.frame_rate.frames_per_second() - 240.0).abs() < 1e-9);
    assert_eq!((preset.video.width, preset.video.height), (7_680, 4_320), "8K");
    assert_eq!(preset.video.gop_seconds, 3_600.0);
    // A file target publishes no limit, so the uncapped delivery is carried.
    let plan = estimate(preset, 10.0).expect("the uncapped delivery estimates");
    assert_eq!(plan.gop_frames, 864_000);
    let report = compatibility(preset, &plan);
    assert!(report.compatible);
    assert!(report.checks.iter().all(|found| found.compatible));
}

#[test]
fn a_json_import_extends_the_catalog_with_uncapped_values() {
    let mut catalog = PresetCatalog::with_builtins();
    let document = json!({
        "format": FORMAT_MARKER,
        "presets": [{
            "id": "web-streaming",
            "label": "Web Streaming",
            "target": "file",
            "container": "mp4",
            "video": {
                "width": 7680,
                "height": 4320,
                "frame_rate": "240/1",
                "codec": "av1",
                "bitrate_bps": 500000000u64,
                "gop_seconds": 3600.0,
            },
            "audio": {
                "codec": "aac",
                "channels": 8,
                "sample_rate_hz": 96000,
                "bitrate_bps": 768000u64,
            },
        }],
    });
    catalog
        .import_json(&document.to_string())
        .expect("the file replaces the preset it names");
    let preset = catalog.get("web-streaming").expect("the preset stays");
    assert_eq!(preset.video.bitrate_bps, 500_000_000);
    assert_eq!(preset.video.frame_rate, FrameRate::new(240, 1));
    assert_eq!((preset.video.width, preset.video.height), (7_680, 4_320));
    assert_eq!(preset.video.codec, "av1");
    assert_eq!(preset.audio.channels, 8);
    assert_eq!(catalog.presets().len(), PUBLISHED.len(), "the import replaces, never appends");
}

#[test]
fn an_unknown_field_or_preset_is_refused_and_the_catalog_stays() {
    let mut catalog = PresetCatalog::with_builtins();
    let before: Vec<String> = catalog.ids().into_iter().map(str::to_owned).collect();
    let err = catalog.apply_override("web-streaming.video.nonsense=1").unwrap_err();
    assert!(err.contains("does not carry"), "{err}");
    let err = catalog.apply_override("no-such-preset.video.width=1").unwrap_err();
    assert!(err.contains("does not carry"), "{err}");
    let err = catalog.apply_override("web-streaming.video.width").unwrap_err();
    assert!(err.contains("names no value"), "{err}");
    let err = catalog.apply_override("web-streaming").unwrap_err();
    assert!(err.contains("names no preset"), "{err}");
    let err = catalog.apply_override("web-streaming.video.frame_rate=abc").unwrap_err();
    assert!(err.contains("not a rate"), "{err}");
    let err = catalog.apply_override("web-streaming.video.bitrate_bps=-1").unwrap_err();
    assert!(err.contains("digits only"), "{err}");
    let err = catalog.apply_override("web-streaming.target=disc").unwrap_err();
    assert!(err.contains("does not publish"), "{err}");
    let now: Vec<String> = catalog.ids().into_iter().map(str::to_owned).collect();
    assert_eq!(now, before);
    // A batch is all applied or none: the first token is not kept when the
    // second is refused.
    let err = catalog
        .apply_overrides(&[
            "web-streaming.video.width=1024".to_owned(),
            "web-streaming.video.nonsense=1".to_owned(),
        ])
        .unwrap_err();
    assert!(err.contains("does not carry"), "{err}");
    assert_eq!(
        catalog.get("web-streaming").unwrap().video.width,
        1_920,
        "the refused batch leaves the catalog untouched"
    );
}

#[test]
fn a_json_round_trip_carries_the_catalog_unchanged() {
    let source = PresetCatalog::with_builtins();
    let text = source.export_json().expect("the catalog encodes");
    let mut restored = PresetCatalog::with_builtins();
    restored.import_json(&text).expect("the export reads back");
    assert_eq!(restored.presets(), source.presets());
    let second = restored.export_json().expect("the restored catalog encodes");
    assert_eq!(second, text, "the round trip is stable");
}

#[test]
fn the_export_carries_the_readable_format_marker() {
    let catalog = PresetCatalog::with_builtins();
    let text = catalog.export_json().expect("the catalog encodes");
    assert_eq!(FORMAT_MARKER, "disc-delivery-presets");
    let document: Value = serde_json::from_str(&text).expect("the export parses");
    assert_eq!(document["format"], json!("disc-delivery-presets"));
    assert_eq!(document["presets"].as_array().map(Vec::len), Some(PUBLISHED.len()));
}

#[test]
fn a_file_without_the_marker_is_refused() {
    let mut catalog = PresetCatalog::with_builtins();
    let err = catalog.import_json(r#"{"presets":[]}"#).unwrap_err();
    assert!(err.contains("no format marker"), "{err}");
    let err = catalog
        .import_json(r#"{"format":"disc-delivery-catalog","presets":[]}"#)
        .unwrap_err();
    assert!(err.contains("disc-delivery-catalog"), "{err}");
    let err = catalog.import_json("{not json").unwrap_err();
    assert!(err.contains("parse"), "{err}");
    let err = catalog
        .import_json(r#"{"format":"disc-delivery-presets"}"#)
        .unwrap_err();
    assert!(err.contains("presets"), "{err}");
    // A refused file leaves the catalog untouched.
    assert_eq!(catalog.presets().len(), PUBLISHED.len());
}

#[test]
fn the_export_carries_no_host_or_user_identity() {
    let catalog = PresetCatalog::with_builtins();
    let text = catalog.export_json().expect("the catalog encodes");
    let document: Value = serde_json::from_str(&text).expect("the export parses");
    // Every string the export carries passes the product's own provenance
    // rule: none of it names a tool, a host or a user.
    let mut leaves: Vec<String> = Vec::new();
    collect_strings(&document, &mut leaves);
    for leaf in &leaves {
        assert!(
            !looks_like_provenance(leaf),
            "the export leaf {leaf:?} names the host or the user"
        );
    }
    // No identity-bearing key sits in the document or in any preset.
    let forbidden_keys = [
        "host", "hostname", "user", "username", "machine", "author", "creator", "owner",
        "created", "created_at", "modified", "modified_at", "timestamp", "time", "path",
        "device", "node", "session", "source_service",
    ];
    for key in forbidden_keys {
        assert!(document.get(key).is_none(), "the export carries the key {key:?}");
        for preset in document["presets"].as_array().expect("the presets") {
            assert!(preset.get(key).is_none(), "a preset carries the key {key:?}");
        }
    }
    // The machine's own identity is absent from the text.
    if let Ok(user) = std::env::var("USER") {
        if !user.is_empty() {
            assert!(!text.contains(&user), "the export names the user {user:?}");
        }
    }
    if let Ok(host) = std::env::var("HOSTNAME") {
        if !host.is_empty() {
            assert!(!text.contains(&host), "the export names the host {host:?}");
        }
    }
    assert!(!text.contains("/home/"), "the export carries a home path");
    // The export obeys the product's playback-only metadata rule itself.
    verify_clean_metadata(text.as_bytes()).expect("the export is playback-only");
}

#[test]
fn the_size_estimate_is_exact() {
    let catalog = PresetCatalog::with_builtins();
    let web = catalog.get("web-streaming").expect("the preset");
    // 8 megabits of video and 192 kilobits of soundtrack over 100 seconds:
    // 100000000 and 2400000 bytes, exactly.
    let plan = estimate(web, 100.0).expect("the estimate");
    assert_eq!(plan.video_bytes, 100_000_000);
    assert_eq!(plan.audio_bytes, 2_400_000);
    assert_eq!(plan.total_bytes, 102_400_000);
    assert_eq!(plan.gop_frames, 60, "a two-second group at 30 pictures per second");
    assert_eq!(plan.duration_seconds, 100.0);
    // The rounding is to the nearest byte: 12500 bits per second over one
    // millisecond is 1.5625 bytes and rounds to 2, while 11000 bits per
    // second is 1.375 bytes and rounds to 1.
    let mut staged = PresetCatalog::with_builtins();
    let mut fixture = custom_preset("fixture", 12_500);
    fixture.audio.bitrate_bps = 1;
    staged.upsert(fixture).expect("the fixture enters");
    let plan = estimate(staged.get("fixture").expect("the fixture"), 0.001).expect("the estimate");
    assert_eq!(plan.video_bytes, 2);
    assert_eq!(plan.audio_bytes, 0);
    let mut staged = PresetCatalog::with_builtins();
    let mut fixture = custom_preset("fixture", 11_000);
    fixture.audio.bitrate_bps = 1;
    staged.upsert(fixture).expect("the fixture enters");
    let plan = estimate(staged.get("fixture").expect("the fixture"), 0.001).expect("the estimate");
    assert_eq!(plan.video_bytes, 1);
    // A length the estimate cannot carry is refused.
    for bad in [0.0, -1.0, f64::NAN, f64::INFINITY] {
        let err = estimate(web, bad).unwrap_err();
        assert!(err.contains("program length"), "{err}");
    }
}

#[test]
fn the_compatibility_estimator_reports_every_published_limit() {
    let catalog = PresetCatalog::with_builtins();
    // The DVD preset fits its target exactly, and its picture group is the
    // half-second group the encoder carries: 15 pictures at the field rate.
    let dvd = catalog.get("optical-dvd").expect("the preset").clone();
    let plan = estimate(&dvd, 3_600.0).expect("the estimate");
    assert_eq!(plan.gop_frames, 15);
    let report = compatibility(&dvd, &plan);
    assert!(report.compatible, "{:?}", report.checks);
    // A 500 megabit override on the DVD target is carried by the catalog and
    // reported by the estimator: the video rate and the multiplexed rate
    // both exceed what the format carries, and the rest still carries.
    let mut wide = dvd.clone();
    wide.apply_field("video.bitrate_bps", "500000000").expect("the override");
    let report = compatibility(&wide, &estimate(&wide, 3_600.0).expect("the estimate"));
    assert!(!report.compatible);
    assert!(!check(&report, "video bitrate").compatible);
    assert!(!check(&report, "combined bitrate").compatible);
    assert!(check(&report, "picture width").compatible);
    // 8K on the DVD target.
    let mut wide = dvd.clone();
    wide.apply_field("video.width", "7680").expect("the override");
    wide.apply_field("video.height", "4320").expect("the override");
    let report = compatibility(&wide, &estimate(&wide, 3_600.0).expect("the estimate"));
    assert!(!check(&report, "picture width").compatible);
    assert!(!check(&report, "picture height").compatible);
    // 240 pictures per second on the DVD target: the report names the rate.
    let mut fast = dvd.clone();
    fast.apply_field("video.frame_rate", "240/1").expect("the override");
    let report = compatibility(&fast, &estimate(&fast, 3_600.0).expect("the estimate"));
    let rate = check(&report, "frame rate");
    assert!(!rate.compatible);
    assert!(rate.detail.contains("240/1"), "{}", rate.detail);
    // Eight channels on the DVD target: the channels are refused while the
    // 448 kilobit rate still carries.
    let mut loud = dvd.clone();
    loud.apply_field("audio.channels", "8").expect("the override");
    let report = compatibility(&loud, &estimate(&loud, 3_600.0).expect("the estimate"));
    assert!(!check(&report, "audio channels").compatible);
    assert!(check(&report, "audio bitrate").compatible);
    // A four-second picture group on the DVD target: 120 pictures against
    // the 18 the format carries.
    let mut lazy = dvd.clone();
    lazy.apply_field("video.gop_seconds", "4").expect("the override");
    let plan = estimate(&lazy, 3_600.0).expect("the estimate");
    assert_eq!(plan.gop_frames, 120);
    let report = compatibility(&lazy, &plan);
    assert!(!check(&report, "picture group").compatible);
    // A program longer than any DVD stock: the capacity is refused while the
    // rates still carry.
    let report = compatibility(&dvd, &estimate(&dvd, 20_000.0).expect("the estimate"));
    assert!(!check(&report, "disc capacity").compatible);
    assert!(check(&report, "video bitrate").compatible);
    // The Blu-ray preset fits, a 500 megabit override is reported, and the
    // Blu-ray target publishes no picture group limit.
    let bluray = catalog.get("optical-bluray").expect("the preset").clone();
    let plan = estimate(&bluray, 3_600.0).expect("the estimate");
    assert!(compatibility(&bluray, &plan).compatible);
    let mut wide = bluray.clone();
    wide.apply_field("video.bitrate_bps", "500000000").expect("the override");
    let report = compatibility(&wide, &estimate(&wide, 3_600.0).expect("the estimate"));
    assert!(!check(&report, "video bitrate").compatible);
    assert!(!check(&report, "combined bitrate").compatible);
    let bluray_report = compatibility(&bluray, &plan);
    let group = check(&bluray_report, "picture group");
    assert!(group.compatible);
    assert!(group.detail.contains("no picture group limit"), "{}", group.detail);
    // A file target publishes no limit on any field.
    let archival = catalog.get("archival-master").expect("the preset").clone();
    let report = compatibility(&archival, &estimate(&archival, 100.0).expect("the estimate"));
    assert!(report.compatible);
    assert_eq!(report.checks.len(), 9);
    for found in &report.checks {
        assert!(found.compatible);
        assert!(
            found.detail.contains("publishes no") || found.detail.contains("any length"),
            "{}",
            found.detail
        );
    }
}

#[test]
fn the_catalog_extends_and_replaces_by_identifier() {
    let mut catalog = PresetCatalog::with_builtins();
    let count = catalog.presets().len();
    let custom = custom_preset("mezzanine", 90_000_000);
    catalog.upsert(custom.clone()).expect("the preset enters");
    assert_eq!(catalog.presets().len(), count + 1);
    assert_eq!(catalog.get("mezzanine"), Some(&custom));
    // The same identifier replaces rather than appends.
    let mut replaced = custom;
    replaced.label = "Mezzanine Replacement".to_owned();
    catalog.upsert(replaced.clone()).expect("the preset is replaced");
    assert_eq!(catalog.presets().len(), count + 1);
    assert_eq!(catalog.get("mezzanine").expect("the preset").label, "Mezzanine Replacement");
    // A JSON file adds a preset the catalog does not carry.
    let document = json!({
        "format": FORMAT_MARKER,
        "presets": [{
            "id": "archive-copy",
            "label": "Archive Copy",
            "target": "file",
            "container": "mov",
            "video": {
                "width": 3840,
                "height": 2160,
                "frame_rate": "24/1",
                "codec": "hevc",
                "bitrate_bps": 200000000u64,
                "gop_seconds": 5.0,
            },
            "audio": {
                "codec": "pcm",
                "channels": 8,
                "sample_rate_hz": 96000,
                "bitrate_bps": 9216000u64,
            },
        }],
    });
    catalog.import_json(&document.to_string()).expect("the file extends");
    assert_eq!(catalog.presets().len(), count + 2);
    assert_eq!(
        catalog.get("archive-copy").expect("the preset").video.bitrate_bps,
        200_000_000
    );
}

#[test]
fn a_preset_that_carries_no_shape_is_refused() {
    let mut catalog = PresetCatalog::with_builtins();
    let mut bad = custom_preset("bad", 1_000_000);
    bad.id = String::new();
    assert!(catalog.upsert(bad).is_err(), "an empty identifier is refused");
    let bad = custom_preset("bad.two", 1_000_000);
    let err = catalog.upsert(bad).unwrap_err();
    assert!(err.contains("override token"), "{err}");
    let bad = custom_preset("bad", 0);
    assert!(catalog.upsert(bad).is_err(), "a zero video rate is refused");
    let mut bad = custom_preset("bad", 1_000_000);
    bad.video.width = 0;
    assert!(catalog.upsert(bad).is_err(), "an empty picture is refused");
    let mut bad = custom_preset("bad", 1_000_000);
    bad.video.gop_seconds = 0.0;
    assert!(catalog.upsert(bad).is_err(), "an empty picture group is refused");
    let mut bad = custom_preset("bad", 1_000_000);
    bad.label = "   ".to_owned();
    assert!(catalog.upsert(bad).is_err(), "an empty name is refused");
    // No ceiling: the largest counts a machine can carry are accepted.
    let mut big = custom_preset("big", u64::MAX);
    big.video.width = u32::MAX;
    big.video.height = u32::MAX;
    big.video.frame_rate = FrameRate::new(u32::MAX, 1);
    big.video.gop_seconds = 3_600.0;
    big.audio.channels = u32::MAX;
    catalog.upsert(big).expect("nothing in the catalog caps a count");
}

#[test]
fn the_request_surface_serves_the_catalog_plan_and_extension() {
    // The list action answers the published catalog, and the bare request
    // lists it the same way.
    let listed = delivery_presets::request(&json!({"action": "list"})).expect("the list");
    assert_eq!(listed["format"], json!(FORMAT_MARKER));
    assert_eq!(listed["count"], json!(PUBLISHED.len()));
    assert_eq!(
        listed["ids"],
        json!(PUBLISHED.iter().map(|(id, _)| *id).collect::<Vec<_>>())
    );
    let bare = delivery_presets::request(&json!({})).expect("the bare request");
    assert_eq!(bare, listed);

    // The plan action estimates the published catalog and reports the
    // compatibility of the estimate: a one-hour Blu-ray is exact.
    let plan = delivery_presets::request(&json!({
        "action": "plan",
        "preset": "optical-bluray",
        "duration_seconds": 3600,
    }))
    .expect("the plan");
    assert_eq!(plan["action"], json!("plan"));
    assert_eq!(plan["preset"]["id"], json!("optical-bluray"));
    assert_eq!(plan["estimate"]["video_bytes"], json!(13_500_000_000u64));
    assert_eq!(plan["estimate"]["audio_bytes"], json!(2_592_000_000u64));
    assert_eq!(plan["estimate"]["total_bytes"], json!(16_092_000_000u64));
    assert_eq!(plan["estimate"]["gop_frames"], json!(24));
    assert_eq!(plan["compatibility"]["compatible"], json!(true));

    // The override tokens reshape the working catalog without any cap.
    let reshaped = delivery_presets::request(&json!({
        "action": "list",
        "overrides": [
            "optical-dvd.video.bitrate_bps=99800000",
            "optical-dvd.video.width=7680"
        ],
    }))
    .expect("the reshaped list");
    let dvd = reshaped["presets"]
        .as_array()
        .expect("the presets")
        .iter()
        .find(|entry| entry["id"] == "optical-dvd")
        .expect("the dvd preset");
    assert_eq!(dvd["video"]["bitrate_bps"], json!(99_800_000));
    assert_eq!(dvd["video"]["width"], json!(7_680));

    // The add action extends the catalog and returns it, and the saved
    // catalog field carries the extension into the next request.
    let added = delivery_presets::request(&json!({
        "action": "add",
        "preset": custom_preset_json("mezzanine", 90_000_000),
    }))
    .expect("the add");
    assert_eq!(added["action"], json!("add"));
    assert_eq!(added["count"], json!(PUBLISHED.len() + 1));
    let saved = added["catalog"].as_str().expect("the catalog").to_owned();
    let extended = delivery_presets::request(&json!({
        "action": "list",
        "catalog": saved,
    }))
    .expect("the extended list");
    assert_eq!(extended["count"], json!(PUBLISHED.len() + 1));
    assert!(
        extended["ids"]
            .as_array()
            .expect("the ids")
            .iter()
            .any(|id| id == "mezzanine"),
        "the saved catalog carries the extension: {extended}"
    );

    // An add refuses an identifier the saved catalog already carries, and a
    // replace updates one in place.
    let err = delivery_presets::request(&json!({
        "action": "add",
        "catalog": saved,
        "preset": custom_preset_json("mezzanine", 90_000_000),
    }))
    .expect_err("the add refuses an existing identifier");
    assert!(err.contains("already carries"), "{err}");
    let replaced = delivery_presets::request(&json!({
        "action": "replace",
        "catalog": saved,
        "preset": custom_preset_json("mezzanine", 120_000_000),
    }))
    .expect("the replace");
    assert_eq!(replaced["action"], json!("replace"));
    assert_eq!(replaced["count"], json!(PUBLISHED.len() + 1));

    // A replace of an identifier the catalog does not carry, an unknown
    // action, and a plan without a program length are all refused.
    let err = delivery_presets::request(&json!({
        "action": "replace",
        "preset": custom_preset_json("no-such-preset", 1_000_000),
    }))
    .expect_err("the replace refuses a missing identifier");
    assert!(err.contains("carries no preset"), "{err}");
    let err = delivery_presets::request(&json!({"action": "deliver"}))
        .expect_err("the unknown action is refused");
    assert!(err.contains("is not carried"), "{err}");
    let err = delivery_presets::request(&json!({
        "action": "plan",
        "preset": "web-streaming",
    }))
    .expect_err("the plan without a length is refused");
    assert!(err.contains("program length"), "{err}");

    // The export action carries the catalog text, and the import action
    // reads a catalog file back into the working catalog.
    let exported = delivery_presets::request(&json!({"action": "export"})).expect("the export");
    assert_eq!(exported["count"], json!(PUBLISHED.len()));
    let text = exported["catalog"].as_str().expect("the catalog");
    let document: Value = serde_json::from_str(text).expect("the export parses");
    assert_eq!(document["format"], json!(FORMAT_MARKER));
    let dir = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("target")
        .join("delivery-presets-whitebox");
    fs::create_dir_all(&dir).expect("the scratch folder is created");
    let file = dir.join("import-catalog.json");
    fs::write(&file, document.to_string()).expect("the catalog file writes");
    let imported = delivery_presets::request(&json!({
        "action": "import",
        "file": file.to_str().expect("the path"),
    }))
    .expect("the import");
    assert_eq!(imported["action"], json!("import"));
    assert_eq!(imported["count_before"], json!(PUBLISHED.len()));
    assert_eq!(imported["count"], json!(PUBLISHED.len()));
    let _ = fs::remove_file(&file);
}
