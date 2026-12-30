use super::*;
use std::io::{Read, Write};
use std::net::TcpListener;
use std::sync::atomic::AtomicBool;

fn read_http_request(stream: &mut std::net::TcpStream) -> String {
    let mut raw = Vec::new();
    let mut chunk = [0u8; 4096];
    let mut header_end = None;
    let mut content_len = 0usize;
    loop {
        let n = stream.read(&mut chunk).unwrap_or(0);
        if n == 0 {
            break;
        }
        raw.extend_from_slice(&chunk[..n]);
        if header_end.is_none() {
            if let Some(pos) = raw.windows(4).position(|w| w == b"\r\n\r\n") {
                let end = pos + 4;
                header_end = Some(end);
                let head = String::from_utf8_lossy(&raw[..end]);
                for line in head.lines() {
                    if let Some((k, v)) = line.split_once(':') {
                        if k.trim().eq_ignore_ascii_case("content-length") {
                            content_len = v.trim().parse().unwrap_or(0);
                        }
                    }
                }
            }
        }
        if let Some(end) = header_end {
            if raw.len() >= end + content_len {
                break;
            }
        }
    }
    String::from_utf8_lossy(&raw).into_owned()
}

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
        semantic_threshold: 0.35,
        phonetic_confidence: 0.78,
        ai_assist: "off".into(),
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
    let _ = timeline.finish(400, &mut events);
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
        let _ = timeline.finish(250, &mut events);
        let hits = search("ocr:exit", &events, &opts);
        assert_eq!(hits.len(), 1, "{events:?}");
        assert_eq!(hits[0].end, 250);
    }
}

#[test]
fn ocr_confidence_below_legacy_floor_is_honored_without_hidden_cutoff() {
    use crate::subtitle_image_recognition::{language, layout, picture_lines};
    let profile = language::profile("eng").unwrap();
    // Build a 6-word line whose word average AND minimum confidence both sit
    // strictly below the legacy 0.34 MIN_TEXT_SCORE floor:
    // - Word 0 (64x256 at y=8..264) establishes cap_height=256, baseline=264, mid_y=123.
    // - Words 1..5 each consist of 4 vertically-stacked 480x10 disconnected
    //   lattice strips (y=68..113, below mid_y=123 so they do not move baseline)
    //   that merge_pieces combines into a single 4-component glyph (comp_sim=0.20),
    //   with aspect 10.0, 200+ enclosed holes, and zero chamfer/density overlap.
    let (w, h) = (2880usize, 272usize);
    let mut ink = vec![0u8; w * h];
    let mut coverage = vec![0.0f32; w * h];
    for dy in 0..256usize {
        for dx in 0..64usize {
            if dy % 16 == 0 || dx % 4 == 0 {
                let idx = (8 + dy) * w + (8 + dx);
                ink[idx] = 1;
                coverage[idx] = 0.40;
            }
        }
    }
    for x0 in [160usize, 700, 1240, 1780, 2320] {
        for strip_y in [68usize, 80, 92, 104] {
            for dy in 0..10usize {
                for dx in 0..480usize {
                    if dy % 3 == 0 || dx % 30 == 0 {
                        let idx = (strip_y + dy) * w + (x0 + dx);
                        ink[idx] = 1;
                        coverage[idx] = 0.40;
                    }
                }
            }
        }
    }
    let mask = layout::mask_from_ink(coverage, ink, w, h);

    let admitted = picture_lines(&mask, &profile, 0.05);
    assert!(
        !admitted.is_empty(),
        "expected low-confidence OCR line to be admitted when threshold is 0.05"
    );
    let measured_conf = admitted[0].confidence;
    eprintln!("low-confidence OCR fixture measured_conf={measured_conf:.4}");
    assert!(
        measured_conf < 0.34,
        "test fixture should produce confidence < 0.34 to test the legacy floor, got {measured_conf}"
    );
    assert!(
        picture_lines(&mask, &profile, 0.35).is_empty(),
        "threshold 0.35 must still filter out line with confidence {measured_conf}"
    );
    assert!(
        !picture_lines(&mask, &profile, (measured_conf - 0.01).max(0.0)).is_empty(),
        "threshold just below {measured_conf} must admit the line"
    );
}

#[test]
fn natural_language_semantic_overlap_and_negation_queries_work() {
    let events = [
        Event::new(
            0,
            600,
            "visual",
            "pixels",
            "scene blue green bright colorful blue sky outdoor horizon landscape vegetation still"
                .into(),
            1.0,
        ),
        Event::new(
            200,
            500,
            "speech",
            "voice activity",
            "speech voice dialogue English eng".into(),
            1.0,
        ),
        Event::new(
            600,
            1000,
            "visual",
            "pixels",
            "scene black red rectangle square motion right".into(),
            1.0,
        ),
        Event::new(650, 950, "ocr", "pixels", "EXIT".into(), 0.96),
        Event::new(
            1000,
            1400,
            "visual",
            "pixels",
            "scene black red circle still".into(),
            1.0,
        ),
        Event::new(
            1050,
            1350,
            "speech",
            "audio scene",
            "music melody song".into(),
            0.85,
        ),
    ];
    let opts = options();

    // Open-vocabulary natural-language visual search (morphological + concept expansion)
    let nature = search("bright outdoor scenery with trees", &events, &opts);
    assert_eq!(nature.len(), 1, "{nature:?}");
    assert_eq!(nature[0].start, 0);

    // Cross-modal natural-language OCR cue ("sign reading exit")
    let sign = search("sign reading exit", &events, &opts);
    assert_eq!(sign.len(), 1, "{sign:?}");
    assert_eq!(sign[0].events[0].channel, "ocr");
    assert_eq!(sign[0].start, 650);

    // Cross-modal natural-language speech cue ("person speaking in english")
    let spoken = search("person speaking in english", &events, &opts);
    assert_eq!(spoken.len(), 1, "{spoken:?}");
    assert_eq!(spoken[0].events[0].channel, "speech");
    assert_eq!(spoken[0].start, 200);

    // Natural-language audio scene search ("singing soundtrack")
    let music = search("singing soundtrack", &events, &opts);
    assert_eq!(music.len(), 1, "{music:?}");
    assert_eq!(music[0].start, 1050);

    // Inflected plurals + adverbs ("red boxes moving rightward")
    let moving = search("red boxes moving rightward", &events, &opts);
    assert_eq!(moving.len(), 1, "{moving:?}");
    assert_eq!(moving[0].start, 600);

    // Simultaneous/overlapping temporal join (`while` / `during`)
    let overlap = search("visual:outdoor while speech:voice", &events, &opts);
    assert_eq!(overlap.len(), 1, "{overlap:?}");
    assert_eq!(overlap[0].events.len(), 2);
    assert!(search("visual:outdoor while ocr:exit", &events, &opts).is_empty());

    // Negation (`without` / `not`)
    let no_circle = search("visual:red without circle", &events, &opts);
    assert_eq!(no_circle.len(), 1, "{no_circle:?}");
    assert_eq!(no_circle[0].start, 600);
}

#[test]
fn image_region_video_dtw_and_phonetic_matching_locate_moments() {
    let cancel = AtomicBool::new(false);
    let opts = options();

    // Build a 6-frame visual timeline: frames 2..4 contain a bright yellow square
    // in the upper-right quadrant on a dark background, surrounded by blue scenes.
    let mut timeline = vision::Timeline::default();
    let mut query_frames = Vec::new();
    for i in 0..6u64 {
        let mut rgb = vec![0u8; 96 * 72 * 3];
        if (2..=4).contains(&i) {
            for y in 6..34 {
                for x in (44 + (i as usize - 2) * 4)..(84 + (i as usize - 2) * 4) {
                    let p = (y * 96 + x) * 3;
                    rgb[p] = 245;
                    rgb[p + 1] = 220;
                    rgb[p + 2] = 20;
                }
            }
        } else {
            for p in rgb.chunks_exact_mut(3) {
                p[2] = 220;
            }
        }
        let s = vision::sample(&rgb, 96, 72, i * 200, &opts, &cancel).unwrap();
        if (2..=4).contains(&i) {
            query_frames.push(vision::VisualFrame {
                at: (i - 2) * 200,
                grid: s.grid,
                hog: s.hog,
                motion: [0, 0],
            });
        }
        timeline.push(s, &opts);
    }
    let mut events = Vec::new();
    let (vframes, _) = timeline.finish(1200, &mut events);

    // 1. Cropped object/region image-conditioned query: pure yellow patch matches
    // the upper-right quadrant of frames 2..4 via multi-scale region matching!
    let yellow_crop = vision::Example {
        name: "yellow badge".into(),
        grid: [[245, 220, 20]; vision::GRID * vision::GRID],
        hog: [0; vision::HOG_LEN],
    };
    let img_hits = vision::match_image_query(&yellow_crop, &vframes, 1200, 0.85, &cancel).unwrap();
    assert_eq!(img_hits.len(), 1, "{img_hits:?}");
    assert_eq!(img_hits[0].origin, "image match");
    assert_eq!(img_hits[0].start, 400);
    assert_eq!(img_hits[0].end, 1000);

    // 2. Video-conditioned temporal sequence DTW query matches frames 2..4!
    let vid_hits =
        vision::match_video_query("badge clip", &query_frames, &vframes, 1200, 0.88, &cancel)
            .unwrap();
    assert_eq!(vid_hits.len(), 1, "{vid_hits:?}");
    assert_eq!(vid_hits[0].origin, "video match");
    assert_eq!(vid_hits[0].start, 400);
    assert_eq!(vid_hits[0].end, 1000);

    // 3. Open-vocabulary acoustic-phonetic spotting locates a G2P target sequence
    // inside uncaptioned speech frames and honors phonetic_confidence!
    let target = speech::text_to_phonetic("station");
    assert!(target.len() >= 4);
    let mut aframes = Vec::new();
    for i in 0..24u64 {
        let mut phone = [0u8; speech::PHONETIC_CLASSES];
        let speech_on = (8..8 + target.len() as u64).contains(&i);
        if speech_on {
            let tv = target[(i - 8) as usize];
            for k in 0..speech::PHONETIC_CLASSES {
                phone[k] = (tv[k] * 255.0).round() as u8;
            }
        } else {
            phone[0] = 255;
        }
        aframes.push(speech::AcousticFrame {
            start_ms: i * speech::ACOUSTIC_HOP_MS,
            speech: speech_on,
            mel: [0; speech::ACOUSTIC_MEL_LEN],
            phone,
        });
    }
    let phone_hits = speech::match_phonetic_query("station", &aframes, 0.80, &cancel).unwrap();
    assert_eq!(phone_hits.len(), 1, "{phone_hits:?}");
    assert_eq!(phone_hits[0].origin, "phonetic match");
    assert_eq!(phone_hits[0].start, 8 * speech::ACOUSTIC_HOP_MS);
    assert!(speech::match_phonetic_query("station", &aframes, 0.9999, &cancel)
        .unwrap()
        .is_empty()
        || phone_hits[0].confidence >= 0.9999);
}

#[test]
fn optional_ai_peer_describes_expands_and_reranks_and_falls_back_when_unconfigured() {
    let _guard = crate::overrides::test_env_lock();
    let data = crate::overrides::TestDataDir::new("moment-ai-peer");
    let cancel = AtomicBool::new(false);

    // 1. Unconfigured environment -> truthful unavailable status, never errors.
    let unconfigured = semantic::PeerContext::load("auto");
    let st = unconfigured.status_for("auto", Capability::Vision);
    assert_eq!(st.status, "unavailable");
    assert!(!st.used);

    // 2. Spin up a local loopback HTTP chat peer and configure providers.json.
    let listener = TcpListener::bind(("127.0.0.1", 0)).unwrap();
    let port = listener.local_addr().unwrap().port();
    let server = std::thread::spawn(move || {
        for _ in 0..3 {
            let (mut stream, _) = listener.accept().unwrap();
            let req = read_http_request(&mut stream);
            let reply_content = if req.contains("data:image/png;base64,") {
                r#"{"caption":"vintage steam locomotive at station platform","objects":["locomotive","platform"],"setting":"railway"}"#
            } else if req.contains("Expand a video archive search query") {
                r#"{"terms":["locomotive","railway","station","train"]}"#
            } else {
                r#"{"scores":[{"index":0,"score":0.20},{"index":1,"score":0.97}]}"#
            };
            let body = serde_json::json!({
                "choices": [{"message": {"content": reply_content}}]
            })
            .to_string();
            let resp = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                body.len()
            );
            stream.write_all(resp.as_bytes()).unwrap();
            stream.flush().unwrap();
        }
    });

    let cfg = serde_json::json!({
        "enabled": true,
        "providers": [{
            "id": "local-test-peer",
            "kind": "chat",
            "url": format!("http://127.0.0.1:{port}"),
            "model": "test-multimodal",
            "capabilities": ["vision", "text"]
        }]
    });
    fs::write(
        crate::ai_providers::config_path(&data.path),
        serde_json::to_string_pretty(&cfg).unwrap(),
    )
    .unwrap();

    let peers = semantic::PeerContext::load("auto");
    assert!(peers.has_vision("auto"));

    let rgb = vec![120u8; 16 * 12 * 3];
    let (caption, v_status) = peers
        .describe_frame("auto", 16, 12, &rgb, "scene gray", &cancel)
        .unwrap();
    assert!(v_status.used);
    assert_eq!(v_status.status, "active");
    let (text, _) = caption.expect("expected vision caption");
    assert!(text.contains("locomotive"), "{text}");

    let (terms, e_status) = peers
        .expand_query("auto", "historic train arriving", &cancel)
        .unwrap();
    assert!(e_status.used);
    assert!(terms.iter().any(|t| t == "locomotive"), "{terms:?}");

    let mut hits = vec![
        Hit {
            path: "a.mov".into(),
            duration: 1000,
            start: 0,
            end: 500,
            score: 0.70,
            events: vec![Event::new(0, 500, "visual", "pixels", "scene gray".into(), 0.7)],
        },
        Hit {
            path: "a.mov".into(),
            duration: 1000,
            start: 500,
            end: 1000,
            score: 0.65,
            events: vec![Event::new(
                500,
                1000,
                "visual",
                "ai vision",
                text,
                0.95,
            )],
        },
    ];
    let r_status = peers
        .rerank_hits("auto", "steam locomotive", &mut hits, &cancel)
        .unwrap();
    assert!(r_status.used);
    assert!(hits[1].score > hits[0].score, "{hits:?}");
    server.join().unwrap();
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
            visual_frames: vec![],
            acoustic_frames: vec![],
        },
    );
    cache::publish(&index, &library, &AtomicBool::new(false)).unwrap();
    let before = fs::read(&index).unwrap();
    let cancel = AtomicBool::new(true);
    assert!(cache::publish(&index, &cache::Library::new(), &cancel).is_err());
    let request = serde_json::json!({
        "action": "reindex",
        "directory": data.path,
        "source": data.path.join("absent.mp4")
    })
    .to_string();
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
