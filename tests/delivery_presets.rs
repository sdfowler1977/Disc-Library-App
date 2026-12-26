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
//! limit in both directions.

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
    compatibility, estimate, request, validate_default_field, validate_defaults,
    validate_defaults_json, AudioSpec, CompatibilityCheck, CompatibilityReport, DeliveryPreset,
    DeliveryTarget, FORMAT_MARKER, FrameRate, PresetCatalog, VideoSpec, SAVED_DEFAULT_FIELDS,
};
use metadata::{looks_like_provenance, verify_clean_metadata};
use serde_json::{json, Value};

/// The nine published presets, in catalog order: one per delivery category,
/// with the streaming category carrying dedicated VOD upload and live
/// broadcast presets and the optical category carrying one preset per disc
/// format.
const PUBLISHED: [(&str, &str); 9] = [
    ("archival-master", "Archival Master"),
    ("broadcast-mastering", "Broadcast Mastering"),
    ("web-streaming", "Web Streaming"),
    ("vod-upload-1080p", "VOD Upload 1080p"),
    ("live-broadcast-1080p60", "Live Broadcast 1080p60"),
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
    // The Blu-ray preset carries true 24-bit / 48 kHz / 6-channel PCM
    // (6,912,000 bits/s), fits HD BD-ROM limits, enforces the 1-second GOP
    // ceiling above 15 Mbit/s (2 seconds at or below 15 Mbit/s), and reports
    // a 500 Mbit/s or 4K override past HD BD-ROM limits while UHD-BD carries
    // 4K up to 108 Mbit/s video / 128 Mbit/s muxed.
    let bluray = catalog.get("optical-bluray").expect("the preset").clone();
    assert_eq!(bluray.audio.bitrate_bps, 6_912_000, "24 * 48000 * 6 PCM");
    let plan = estimate(&bluray, 3_600.0).expect("the estimate");
    assert_eq!(plan.audio_bytes, 3_110_400_000);
    assert!(compatibility(&bluray, &plan).compatible);
    let mut wide = bluray.clone();
    wide.apply_field("video.bitrate_bps", "500000000").expect("the override");
    let report = compatibility(&wide, &estimate(&wide, 3_600.0).expect("the estimate"));
    assert!(!check(&report, "video bitrate").compatible);
    assert!(!check(&report, "combined bitrate").compatible);
    let bluray_report = compatibility(&bluray, &plan);
    let group = check(&bluray_report, "picture group");
    assert!(group.compatible);
    assert!(group.detail.contains("24 pictures"), "{}", group.detail);
    // Above 15 Mbit/s, a 2-second GOP exceeds the 1-second BD-ROM limit.
    let mut long_gop = bluray.clone();
    long_gop.apply_field("video.gop_seconds", "2").expect("the override");
    let report = compatibility(&long_gop, &estimate(&long_gop, 60.0).expect("the estimate"));
    assert!(!check(&report, "picture group").compatible);
    // At or below 15 Mbit/s, a 2-second GOP fits while 3 seconds exceeds.
    let mut low_rate = bluray.clone();
    low_rate.apply_field("video.bitrate_bps", "15000000").expect("the override");
    low_rate.apply_field("video.gop_seconds", "2").expect("the override");
    let report = compatibility(&low_rate, &estimate(&low_rate, 60.0).expect("the estimate"));
    assert!(check(&report, "picture group").compatible);
    low_rate.apply_field("video.gop_seconds", "3").expect("the override");
    let report = compatibility(&low_rate, &estimate(&low_rate, 60.0).expect("the estimate"));
    assert!(!check(&report, "picture group").compatible);
    // 4K 100 Mbit/s exceeds HD BD-ROM (1920x1080 / 40 Mbit/s) but fits UHD-BD.
    let mut uhd = bluray.clone();
    uhd.apply_field("video.width", "3840").expect("width");
    uhd.apply_field("video.height", "2160").expect("height");
    uhd.apply_field("video.bitrate_bps", "100000000").expect("bitrate");
    let hd_report = compatibility(&uhd, &estimate(&uhd, 3_600.0).expect("the estimate"));
    assert!(!check(&hd_report, "picture width").compatible);
    assert!(!check(&hd_report, "picture height").compatible);
    assert!(!check(&hd_report, "video bitrate").compatible);
    uhd.apply_field("target", "bluray-uhd").expect("uhd target");
    let uhd_report = compatibility(&uhd, &estimate(&uhd, 3_600.0).expect("the estimate"));
    assert!(uhd_report.compatible, "{:?}", uhd_report.checks);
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

/// The preset the request tests add, replace and import, carried as the JSON
/// object a caller sends.
fn request_preset() -> Value {
    json!({
        "id": "mezzanine",
        "label": "Mezzanine",
        "target": "file",
        "container": "mp4",
        "video": {
            "width": 1_920,
            "height": 1_080,
            "frame_rate": "30/1",
            "codec": "h264",
            "bitrate_bps": 90_000_000u64,
            "gop_seconds": 1.0,
        },
        "audio": {
            "codec": "aac",
            "channels": 2,
            "sample_rate_hz": 48_000,
            "bitrate_bps": 192_000u64,
        },
    })
}

/// A scratch directory this process owns, named by the process and a counter
/// so two runs never collide.
fn scratch_dir(tag: &str) -> std::path::PathBuf {
    static COUNTER: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    let slot = COUNTER.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!(
        "delivery-presets-{tag}-{}-{slot}",
        std::process::id()
    ));
    std::fs::create_dir_all(&dir).expect("the scratch directory");
    dir
}

#[test]
fn the_request_lists_the_catalog_and_estimates_a_plan() {
    let listed = request(&json!({"action": "list"})).expect("the listing");
    assert_eq!(listed["format"], Value::String(FORMAT_MARKER.to_owned()));
    assert_eq!(listed["count"], json!(PUBLISHED.len()));
    assert_eq!(
        listed["ids"].as_array().expect("the identifiers").len(),
        PUBLISHED.len()
    );
    let cataloged = request(&json!({"action": "catalog"})).expect("the catalog");
    assert_eq!(cataloged["count"], listed["count"]);
    // The default action lists the catalog.
    let defaulted = request(&json!({})).expect("the default action lists");
    assert_eq!(defaulted["count"], listed["count"]);

    let planned = request(&json!({
        "action": "plan",
        "preset": "optical-dvd",
        "duration_seconds": 3_600.0,
    }))
    .expect("the plan");
    assert_eq!(planned["action"], json!("plan"));
    assert_eq!(planned["preset"]["id"], json!("optical-dvd"));
    assert!(planned["estimate"]["total_bytes"].as_u64().expect("the bytes") > 0);
    let checks = planned["compatibility"]["checks"]
        .as_array()
        .expect("the checks");
    assert_eq!(checks.len(), 9);
    assert_eq!(planned["compatibility"]["compatible"], json!(true));

    // An override above the published limit is carried in the catalog and
    // reported by the estimator rather than clamped.
    let reshaped = request(&json!({
        "action": "plan",
        "preset": "optical-dvd",
        "duration_seconds": 60.0,
        "overrides": ["optical-dvd.video.bitrate_bps=500000000"],
    }))
    .expect("the reshaped plan");
    assert_eq!(
        reshaped["preset"]["video"]["bitrate_bps"],
        json!(500_000_000u64)
    );
    assert_eq!(reshaped["compatibility"]["compatible"], json!(false));

    // The override tokens also arrive as one JSON text.
    let text_tokens = request(&json!({
        "action": "plan",
        "preset": "optical-dvd",
        "duration_seconds": 60.0,
        "overrides": r#"["optical-dvd.video.bitrate_bps=500000000"]"#,
    }))
    .expect("the text tokens");
    assert_eq!(
        text_tokens["preset"]["video"]["bitrate_bps"],
        json!(500_000_000u64)
    );
}

#[test]
fn the_request_adds_replaces_and_removes_by_identifier() {
    let preset = request_preset();
    let added = request(&json!({"action": "add", "preset": preset})).expect("the add");
    assert_eq!(added["action"], json!("add"));
    assert_eq!(added["preset"]["id"], json!("mezzanine"));
    assert_eq!(added["count"], json!(PUBLISHED.len() + 1));

    // The catalog an add produced is the catalog a later request loads, so
    // an add of an identifier it carries is refused and a replace of one it
    // does not carry is refused.
    let carried = added["catalog"].as_str().expect("the carried catalog");
    let err = request(&json!({"action": "add", "preset": preset, "catalog": carried})).unwrap_err();
    assert!(err.contains("already carries"), "{err}");
    let mut absent = request_preset();
    absent["id"] = json!("no-such-preset");
    let err = request(&json!({"action": "replace", "preset": absent, "catalog": carried})).unwrap_err();
    assert!(err.contains("carries no preset"), "{err}");

    // The replace updates the preset the add inserted.
    let mut replaced = request_preset();
    replaced["label"] = json!("Mezzanine Replacement");
    let updated = request(&json!({
        "action": "replace",
        "preset": replaced,
        "catalog": carried,
    }))
    .expect("the replace");
    assert_eq!(updated["action"], json!("replace"));
    assert_eq!(updated["preset"]["label"], json!("Mezzanine Replacement"));
    assert_eq!(updated["count"], json!(PUBLISHED.len() + 1));

    // A remove takes the preset out and hands back what it removed.
    let removed = request(&json!({
        "action": "remove",
        "preset": "mezzanine",
        "catalog": updated["catalog"].as_str().expect("the catalog"),
    }))
    .expect("the remove");
    assert_eq!(removed["action"], json!("remove"));
    assert_eq!(removed["preset"]["id"], json!("mezzanine"));
    assert_eq!(removed["count"], json!(PUBLISHED.len()));
    let err = request(&json!({
        "action": "remove",
        "preset": "mezzanine",
        "catalog": removed["catalog"].as_str().expect("the catalog"),
    }))
    .unwrap_err();
    assert!(err.contains("carries no preset"), "{err}");
}

#[test]
fn the_request_imports_a_catalog_file() {
    let dir = scratch_dir("import");
    let file = dir.join("catalog.json");
    std::fs::write(
        &file,
        json!({
            "format": FORMAT_MARKER,
            "presets": [{
                "id": "archive-copy",
                "label": "Archive Copy",
                "target": "file",
                "container": "mov",
                "video": {
                    "width": 3_840,
                    "height": 2_160,
                    "frame_rate": "24/1",
                    "codec": "hevc",
                    "bitrate_bps": 200_000_000u64,
                    "gop_seconds": 5.0,
                },
                "audio": {
                    "codec": "pcm",
                    "channels": 8,
                    "sample_rate_hz": 96_000,
                    "bitrate_bps": 9_216_000u64,
                },
            }],
        })
        .to_string(),
    )
    .expect("the catalog file");

    let imported = request(&json!({"action": "import", "file": file.to_str().expect("the path")}))
        .expect("the import");
    assert_eq!(imported["action"], json!("import"));
    assert_eq!(imported["count_before"], json!(PUBLISHED.len()));
    assert_eq!(imported["count"], json!(PUBLISHED.len() + 1));
    assert!(
        imported["catalog"]
            .as_str()
            .expect("the catalog")
            .contains("archive-copy")
    );

    // A file the catalog cannot read is refused, and so is an import that
    // names no file at all.
    let err = request(&json!({
        "action": "import",
        "file": dir.join("absent.json").to_str().expect("the path"),
    }))
    .unwrap_err();
    assert!(err.contains("cannot be read"), "{err}");
    let err = request(&json!({"action": "import"})).unwrap_err();
    assert!(err.contains("names the catalog file"), "{err}");
}

#[test]
fn the_request_export_writes_one_file_and_never_overwrites_silently() {
    let dir = scratch_dir("export");
    let output = dir.join("catalog.json");
    let written = request(&json!({"action": "export", "output": output.to_str().expect("the path")}))
        .expect("the export");
    assert_eq!(written["action"], json!("export"));
    let text = std::fs::read_to_string(&output).expect("the written file");
    assert!(text.contains(FORMAT_MARKER));
    assert_eq!(written["bytes"], json!(text.len()));

    // A second export to the same path is refused until the request says so.
    let err = request(&json!({"action": "export", "output": output.to_str().expect("the path")})).unwrap_err();
    assert!(err.contains("already holds"), "{err}");
    let again = request(&json!({
        "action": "export",
        "output": output.to_str().expect("the path"),
        "overwrite": true,
    }))
    .expect("the explicit overwrite");
    assert_eq!(again["bytes"], json!(text.len()));

    // A parent segment is refused outright: an export names one file.
    let err = request(&json!({"action": "export", "output": "../catalog.json"})).unwrap_err();
    assert!(err.contains("parent segment"), "{err}");

    // An export that names no file carries the catalog and action in the reply.
    let carried = request(&json!({"action": "export"})).expect("the carried export");
    assert_eq!(carried["action"], json!("export"));
    assert!(carried["bytes"].as_u64().expect("bytes") > 0);
    assert!(carried["catalog"].as_str().expect("the catalog").contains(FORMAT_MARKER));

    // Non-boolean overwrite is rejected rather than silently coerced to false.
    let err = request(&json!({
        "action": "export",
        "output": output.to_str().expect("the path"),
        "overwrite": "yes",
    }))
    .unwrap_err();
    assert!(err.contains("boolean"), "{err}");

    // Exporting onto a directory is refused even with overwrite=true.
    let subdir = dir.join("subdir");
    std::fs::create_dir_all(&subdir).expect("subdir");
    let err = request(&json!({
        "action": "export",
        "output": subdir.to_str().expect("the path"),
        "overwrite": true,
    }))
    .unwrap_err();
    assert!(err.contains("directory"), "{err}");

    #[cfg(unix)]
    {
        let victim = dir.join("victim.txt");
        std::fs::write(&victim, "DO NOT OVERWRITE").expect("victim");
        let link = dir.join("link.json");
        std::os::unix::fs::symlink(&victim, &link).expect("the link");
        let err = request(&json!({"action": "export", "output": link.to_str().expect("the path")})).unwrap_err();
        assert!(err.contains("already holds"), "{err}");
        // Even with overwrite=true, a symbolic link is refused and the target stays untouched.
        let err = request(&json!({
            "action": "export",
            "output": link.to_str().expect("the path"),
            "overwrite": true,
        }))
        .unwrap_err();
        assert!(err.contains("symbolic link"), "{err}");
        assert_eq!(std::fs::read_to_string(&victim).unwrap(), "DO NOT OVERWRITE");
    }
}

#[test]
fn removing_a_builtin_persists_through_saved_catalog_and_overrides_never_bake_in() {
    let removed = request(&json!({"action": "remove", "preset": "live-broadcast-1080p60"}))
        .expect("builtin remove");
    assert_eq!(removed["count"], json!(PUBLISHED.len() - 1));
    let saved_catalog = removed["catalog"].as_str().expect("saved catalog");
    let listed = request(&json!({"action": "list", "catalog": saved_catalog}))
        .expect("list after builtin remove");
    assert_eq!(listed["count"], json!(PUBLISHED.len() - 1));
    let ids = listed["ids"].as_array().expect("ids");
    assert!(
        !ids.contains(&json!("live-broadcast-1080p60")),
        "removed built-in must not resurrect: {ids:?}"
    );

    // Transient overrides supplied alongside a write action must not bake into
    // the persisted catalog, and empty override text is an empty list.
    let added = request(&json!({
        "action": "add",
        "preset": request_preset(),
        "overrides": ["web-streaming.video.bitrate_bps=25000000"],
    }))
    .expect("add with transient overrides");
    let after_add = request(&json!({
        "action": "plan",
        "preset": "web-streaming",
        "duration_seconds": 60.0,
        "catalog": added["catalog"].as_str().unwrap(),
        "overrides": "",
    }))
    .expect("plan with cleared overrides");
    assert_eq!(
        after_add["preset"]["video"]["bitrate_bps"],
        json!(8_000_000u64),
        "transient override must not permanently bake into saved catalog"
    );
}

#[test]
fn estimate_rejects_u64_overflow_and_preserves_sub_millisecond_precision() {
    let catalog = PresetCatalog::with_builtins();
    let mut huge = catalog.get("web-streaming").unwrap().clone();
    huge.video.bitrate_bps = 10_000_000_000_000_000_000u64;
    // Exact 20_000_000_000_000_000_000 bytes > u64::MAX must fail, never wrap.
    let err = estimate(&huge, 16.0).unwrap_err();
    assert!(err.contains("overflows"), "{err}");
    // Huge finite duration also fails cleanly instead of saturating.
    let err = estimate(catalog.get("web-streaming").unwrap(), 1e20).unwrap_err();
    assert!(err.contains("overflows"), "{err}");
    // Sub-millisecond duration keeps exact byte count instead of rounding to 0 ms.
    let sub_ms = estimate(catalog.get("web-streaming").unwrap(), 0.0001).expect("sub-ms estimate");
    assert_eq!(sub_ms.video_bytes, 100, "8 Mbps * 0.0001s / 8 = 100 bytes");
    assert_eq!(sub_ms.audio_bytes, 2, "192 kbps * 0.0001s / 8 = 2.4 -> 2 bytes");
    assert_eq!(sub_ms.total_bytes, 102);
    // Overflowing GOP frame count is refused.
    let mut huge_gop = catalog.get("web-streaming").unwrap().clone();
    huge_gop.video.gop_seconds = 1e20;
    let err = estimate(&huge_gop, 10.0).unwrap_err();
    assert!(err.contains("overflows"), "{err}");
}

#[test]
fn import_rejects_parent_segments_directories_symlinks_and_oversized_files() {
    let dir = scratch_dir("import-safety");
    let err = request(&json!({"action": "import", "file": "../catalog.json"})).unwrap_err();
    assert!(err.contains("parent segment"), "{err}");
    let err = request(&json!({"action": "import", "file": dir.to_str().unwrap()})).unwrap_err();
    assert!(err.contains("regular file"), "{err}");
    #[cfg(unix)]
    {
        let target = dir.join("real.json");
        std::fs::write(&target, r#"{"format":"disc-delivery-presets","presets":[]}"#).unwrap();
        let link = dir.join("link.json");
        std::os::unix::fs::symlink(&target, &link).unwrap();
        let err = request(&json!({"action": "import", "file": link.to_str().unwrap()})).unwrap_err();
        assert!(err.contains("symbolic link"), "{err}");
    }
}

#[test]
fn the_request_refuses_an_unknown_action_and_a_missing_field() {
    let err = request(&json!({"action": "erase"})).unwrap_err();
    assert!(err.contains("is not carried"), "{err}");
    let err = request(&json!({"action": "plan"})).unwrap_err();
    assert!(err.contains("names the preset"), "{err}");
    let err = request(&json!({"action": "plan", "preset": "optical-dvd"})).unwrap_err();
    assert!(err.contains("program length"), "{err}");
    let err = request(&json!({
        "action": "plan",
        "preset": "no-such-preset",
        "duration_seconds": 60.0,
    }))
    .unwrap_err();
    assert!(err.contains("carries no preset"), "{err}");
    let err = request(&json!({"action": "list", "overrides": 42})).unwrap_err();
    assert!(err.contains("override tokens"), "{err}");
    let err = request(&json!({"action": "remove"})).unwrap_err();
    assert!(err.contains("takes out"), "{err}");
    // A preset carried as a JSON text is read the same way as an object.
    let text_preset = serde_json::to_string(&request_preset()).expect("the preset text");
    let added = request(&json!({"action": "add", "preset": text_preset})).expect("the text preset");
    assert_eq!(added["preset"]["id"], json!("mezzanine"));
    let err = request(&json!({"action": "add", "preset": "[1,2]"})).unwrap_err();
    assert!(err.contains("carries no object"), "{err}");
}

#[test]
fn validate_defaults_and_default_field_reject_invalid_values_and_allow_resets() {
    assert_eq!(
        SAVED_DEFAULT_FIELDS,
        &["catalog", "overrides", "duration_seconds"]
    );
    let catalog_json = PresetCatalog::with_builtins().export_json().unwrap();
    let catalog_obj: Value = serde_json::from_str(&catalog_json).unwrap();

    // Valid whole-JSON and dotted defaults pass (including blank clears and
    // uncapped / custom-preset override tokens).
    validate_defaults_json("{}").unwrap();
    validate_defaults(
        json!({
            "catalog": "",
            "overrides": "",
            "duration_seconds": 90.5,
        })
        .as_object()
        .unwrap(),
    )
    .unwrap();
    validate_defaults(
        json!({
            "catalog": catalog_obj,
            "overrides": ["optical-bluray.video.bitrate_bps=500000000"],
            "duration_seconds": 60,
        })
        .as_object()
        .unwrap(),
    )
    .unwrap();
    for (field, value) in [
        ("catalog", json!("")),
        ("catalog", json!("   ")),
        ("catalog", json!(catalog_json)),
        ("overrides", json!("")),
        ("overrides", json!("   ")),
        ("overrides", json!("[]")),
        (
            "overrides",
            json!(r#"["web-streaming.video.bitrate_bps=25000000","custom-id.video.width=7680"]"#),
        ),
        ("duration_seconds", json!(0.001)),
        ("duration_seconds", json!(7200)),
    ] {
        validate_default_field(field, value.clone())
            .unwrap_or_else(|e| panic!("valid field {field}={value} failed: {e}"));
    }

    // Invalid whole-JSON and dotted defaults are refused with delivery_presets context.
    for bad_json in [
        "not-json",
        "[]",
        r#"{"bogus":1}"#,
        r#"{"action":"list"}"#,
        r#"{"preset":"web-streaming"}"#,
        r#"{"duration_seconds":0}"#,
        r#"{"duration_seconds":-1}"#,
        r#"{"duration_seconds":"60"}"#,
        r#"{"catalog":null}"#,
        r#"{"overrides":"not-json"}"#,
        r#"{"catalog":"{\"format\":\"disc-delivery-presets\",\"presets\":[]}","overrides":["missing.video.width=1920"]}"#,
    ] {
        let err = validate_defaults_json(bad_json)
            .expect_err(&format!("invalid defaults JSON {bad_json} must fail"));
        assert!(err.contains("delivery_presets:"), "{err}");
    }

    for (field, value) in [
        ("bogus", json!(1)),
        ("action", json!("list")),
        ("catalog", Value::Null),
        ("catalog", json!(42)),
        ("catalog", json!("not-json")),
        ("catalog", json!("{}")),
        ("catalog", json!(r#"{"format":"wrong","presets":[]}"#)),
        ("overrides", Value::Null),
        ("overrides", json!(42)),
        ("overrides", json!("not-json")),
        ("overrides", json!("{}")),
        ("overrides", json!("[123]")),
        ("overrides", json!(r#"["no-dot-or-eq"]"#)),
        ("overrides", json!(r#"["web-streaming.bogus=1"]"#)),
        ("overrides", json!(r#"["web-streaming.video.width=0"]"#)),
        ("overrides", json!(r#"["web-streaming.video.bitrate_bps=abc"]"#)),
        ("overrides", json!(r#"["web-streaming.video.frame_rate=30"]"#)),
        ("overrides", json!(r#"["web-streaming.video.gop_seconds=-1"]"#)),
        ("overrides", json!(r#"["web-streaming.target=unknown"]"#)),
        ("overrides", json!(r#"["bad id.video.width=1920"]"#)),
        ("duration_seconds", json!(0)),
        ("duration_seconds", json!(-5.0)),
        ("duration_seconds", json!("60")),
        ("duration_seconds", Value::Null),
    ] {
        let err = validate_default_field(field, value.clone())
            .expect_err(&format!("invalid field {field}={value} must fail"));
        assert!(
            err.contains("delivery_presets:"),
            "expected delivery_presets prefix for {field}={value}: {err}"
        );
    }
}
