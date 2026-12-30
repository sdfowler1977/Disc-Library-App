use super::*;
use std::sync::atomic::AtomicBool;

fn options() -> Options {
    Options {
        visual: true,
        ocr: true,
        speech: true,
        captions: true,
        recursive: true,
        extensions: vec![],
        interval: 0,
        threshold: 0.25,
        visual_confidence: 0.90,
        ocr_confidence: 0.84,
        ocr_language: "eng".into(),
        speech_confidence: 0.92,
        language_confidence: 0.5,
        pause: 250,
        workers: 0,
        start: 0,
        end: 0,
        gap: 0,
        limit: 0,
        offset: 0,
        order: "relevance".into(),
        vocabulary: None,
    }
}

fn search(query: &str, events: &[Event], opts: &Options) -> Vec<Hit> {
    query::Query::parse(query)
        .unwrap()
        .search(
            "film",
            events.iter().map(|e| e.end).max().unwrap_or(0),
            events,
            opts,
            &AtomicBool::new(false),
        )
        .unwrap()
}

#[test]
fn sequence_requires_a_complete_strictly_ordered_path_within_each_gap() {
    let events = [
        Event::new(0, 50, "visual", "pixels", "red scene".into(), 1.),
        Event::new(0, 55, "ocr", "pixels", "EXIT".into(), 1.),
        Event::new(10, 20, "ocr", "pixels", "EXIT".into(), 1.),
        Event::new(80, 110, "ocr", "pixels", "EXIT".into(), 0.9),
        Event::new(140, 160, "speech", "embedded", "Yes, then go!".into(), 1.),
    ];
    let mut opts = options();
    let query = r#"a scarlet shot THEN text:exit followed by speech:"yes then go""#;
    opts.gap = 30;
    let hits = search(query, &events, &opts);
    assert_eq!(hits.len(), 1);
    assert_eq!(hits[0].events[1].start, 80);
    assert_eq!(hits[0].end, 160);
    opts.gap = 29;
    assert!(search(query, &events, &opts).is_empty());
    assert!(search("speech:go then visual:red", &events, &opts).is_empty());
    assert!(search("red then red", &events, &opts).is_empty());
    assert!(search("ocr:yes", &events, &opts).is_empty());
    assert!(search("speech:scarlet", &events, &opts).is_empty());
    assert!(search("ocr:exit then visual:red", &events, &opts).is_empty());
}

#[test]
fn overlapping_time_range_clips_both_ends_and_preserves_literal_phrases() {
    let events = [Event::new(
        10,
        110,
        "speech",
        "sidecar",
        "First test, then more".into(),
        1.,
    )];
    let mut opts = options();
    opts.start = 45;
    opts.end = 60;
    let hits = search(r#"ocr:first | speech:"test then""#, &events, &opts);
    assert_eq!((hits[0].start, hits[0].end), (45, 60));
    assert!(search(r#""first more""#, &events, &opts).is_empty());
    assert!(search("fir", &events, &opts).is_empty());
    opts.start = 110;
    opts.end = 0;
    assert!(search("first", &events, &opts).is_empty());
    for bad in [
        "",
        "-> red",
        "red ->",
        "red then",
        "then red",
        "red followed by",
        "red | | sky",
        "ocr:",
        "thing:red",
        "\"a",
    ] {
        assert!(query::Query::parse(bad).is_err(), "{bad}");
    }
}

#[test]
fn motion_and_location_follow_measured_foreground_across_frames() {
    let opts = options();
    let mut timeline = vision::Timeline::default();
    for i in 0..4 {
        let mut rgb = vec![0; 80 * 48 * 3];
        for y in 10..22 {
            for x in (6 + i * 4)..(18 + i * 4) {
                rgb[(y * 80 + x) * 3] = 240;
            }
        }
        timeline.push(
            vision::sample(&rgb, 80, 48, i as u64 * 100, &opts, &AtomicBool::new(false)).unwrap(),
            &opts,
        );
    }
    let mut events = vec![];
    timeline.finish(400, &mut events);
    let hits = search("red square moving right", &events, &opts);
    assert_eq!(hits[0].start, 100);
    assert!(search("green", &events, &opts).is_empty());
}

#[test]
fn ocr_reads_both_polarities_and_merges_the_same_line_across_frames() {
    for background in [0, 255] {
        let opts = options();
        let mut rgb = vec![background; 96 * 40 * 3];
        for (i, ch) in "EXIT".chars().enumerate() {
            for (col, bits) in crate::timecode_slate::glyph_of(ch).iter().enumerate() {
                for y in 0..21 {
                    if bits & (1 << (y / 3)) != 0 {
                        let base = ((4 + y) * 96 + 8 + 18 * i + 3 * col) * 3;
                        rgb[base..base + 9].fill(255 - background);
                    }
                }
            }
        }
        let mut timeline = vision::Timeline::default();
        for t in [0, 50, 120] {
            timeline.push(
                vision::sample(&rgb, 96, 40, t, &opts, &AtomicBool::new(false)).unwrap(),
                &opts,
            );
        }
        let mut events = vec![];
        timeline.finish(250, &mut events);
        let hits = search("ocr:exit", &events, &opts);
        assert_eq!(hits.len(), 1, "{events:?}");
        assert_eq!(hits[0].end, 250);
    }
}

#[test]
fn worker_policy_keeps_explicit_counts_and_uses_every_yolo_core() {
    let explicit = memory_budget::host_cpu_cores() + 41;
    assert_eq!(Schedule::new(explicit).workers, explicit);
    let _guard =
        memory_budget::enter_local_config(memory_budget::BudgetConfig::new(ResourceMode::Yolo));
    assert_eq!(Schedule::new(0).workers, memory_budget::host_cpu_cores());
    assert_eq!(Schedule::new(2).workers, 2);
}

#[test]
fn cancelled_publication_and_invalid_sources_leave_prior_index_intact() {
    let _guard = crate::overrides::test_env_lock();
    let data = crate::overrides::TestDataDir::new("moment-publication");
    let index = data.path.join(cache::FILE);
    let mut library = cache::Library::new();
    library.insert(
        "source".into(),
        Document {
            stamp: "prior".into(),
            analysis: "settings".into(),
            captions: true,
            duration: 30,
            events: vec![],
        },
    );
    cache::publish(&index, &library, &AtomicBool::new(false)).unwrap();
    let before = fs::read(&index).unwrap();
    let cancel = AtomicBool::new(true);
    assert!(cache::publish(&index, &cache::Library::new(), &cancel).is_err());
    let request = format!(
        r#"{{"action":"reindex","directory":"{}","source":"{}"}}"#,
        data.path.display(),
        data.path.join("absent.mp4").display()
    );
    assert!(
        crate::engine_cli::operation_cancellable("archive_moment_search", &request, &cancel)
            .unwrap_err()
            .contains("cancelled")
    );
    assert_eq!(before, fs::read(&index).unwrap());
    let lock = cache::writer(&data.path).unwrap();
    assert!(cache::writer(&data.path).is_err());
    drop(lock);
    assert_eq!(
        library,
        cache::load(&index, false, &AtomicBool::new(false)).unwrap()
    );
    fs::write(&index, &before[..before.len() - 1]).unwrap();
    assert!(cache::load(&index, false, &AtomicBool::new(false)).is_err());
    assert!(cache::load(&index, true, &AtomicBool::new(false))
        .unwrap()
        .is_empty());
    fs::write(&index, b"Unrelated file occupying the intended destination").unwrap();
    assert!(cache::load(&index, true, &AtomicBool::new(false)).is_err());
}
