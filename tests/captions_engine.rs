//! Tests for the captions engine: format round trips, cross-format
//! conversion, CEA-608 and CEA-708 decoding, frame-rate conform, timing
//! shift, overlap resolution and safe-area layout.

use disc_library::captions_engine::*;

// ---------------------------------------------------------------------------
// SRT.
// ---------------------------------------------------------------------------

#[test]
fn srt_round_trip_preserves_every_cue() {
    let srt = "1\n00:00:01,000 --> 00:00:04,000\nHello <i>world</i>\nSecond line\n\n\
               2\n00:00:05,000 --> 00:00:06,500\nBye\n\n";
    let cues = parse_srt(srt).expect("sample SRT parses");
    assert_eq!(cues.len(), 2);
    assert_eq!(cues[0].start_ms, 1_000);
    assert_eq!(cues[0].end_ms, 4_000);
    assert_eq!(cues[0].text, "Hello <i>world</i>\nSecond line");
    assert_eq!(cues[1].start_ms, 5_000);
    assert_eq!(cues[1].end_ms, 6_500);
    assert_eq!(cues[1].text, "Bye");
    let written = write_srt(&cues);
    assert_eq!(written, srt, "canonical SRT output matches the sample");
    let reparsed = parse_srt(&written).expect("written SRT parses");
    assert_eq!(reparsed, cues, "SRT round trip is lossless");
}

#[test]
fn srt_accepts_missing_index_lines_and_bom_and_crlf() {
    let srt = "\u{feff}00:00:01,000 --> 00:00:02,000\r\nNo index\r\n\r\n\
               00:00:03,000 --> 00:00:04,000\r\nStill none\r\n\r\n";
    let cues = parse_srt(srt).expect("index-free SRT parses");
    assert_eq!(cues.len(), 2);
    assert_eq!(cues[0].text, "No index");
    assert_eq!(cues[1].start_ms, 3_000);
}

#[test]
fn srt_empty_document_yields_no_cues() {
    assert!(parse_srt("").expect("empty SRT parses").is_empty());
    assert!(parse_srt("\n\n  \n").expect("blank SRT parses").is_empty());
}

#[test]
fn srt_rejects_malformed_timing_lines() {
    let err = parse_srt("1\nfoo --> bar\nx\n").expect_err("bad timecode fails");
    assert!(
        err.contains("bad start timecode"),
        "error names the fault: {}",
        err
    );
    let err = parse_srt("1\nno arrow here\n").expect_err("missing arrow fails");
    assert!(
        err.contains("missing '-->'"),
        "error names the fault: {}",
        err
    );
}

// ---------------------------------------------------------------------------
// WebVTT.
// ---------------------------------------------------------------------------

#[test]
fn vtt_round_trip_preserves_identifiers_and_settings() {
    let vtt = "WEBVTT\n\nNOTE\na note block\n\n\
               intro\n00:00:01.000 --> 00:00:04.000 line:0 position:50%\nHello\n\n\
               00:00:05.000 --> 00:00:06.500\nBye\n\n";
    let cues = parse_vtt(vtt).expect("sample VTT parses");
    assert_eq!(cues.len(), 2, "the NOTE block is not a cue");
    assert_eq!(cues[0].identifier.as_deref(), Some("intro"));
    assert_eq!(
        cues[0].settings,
        vec!["line:0".to_string(), "position:50%".to_string()]
    );
    assert_eq!(cues[0].start_ms, 1_000);
    assert_eq!(cues[0].end_ms, 4_000);
    assert_eq!(cues[0].text, "Hello");
    let written = write_vtt(&cues);
    assert!(
        written.starts_with("WEBVTT\n\n"),
        "output carries the header"
    );
    let reparsed = parse_vtt(&written).expect("written VTT parses");
    assert_eq!(reparsed, cues, "VTT round trip is lossless");
}

#[test]
fn vtt_requires_the_header_line() {
    let err =
        parse_vtt("00:00:01.000 --> 00:00:02.000\nx\n").expect_err("header-less document fails");
    assert!(err.contains("WEBVTT"), "error names the fault: {}", err);
    let err = parse_vtt("WEBVTT\n\njust text\n").expect_err("cue without timing fails");
    assert!(
        err.contains("missing '-->'"),
        "error names the fault: {}",
        err
    );
}

// ---------------------------------------------------------------------------
// ASS/SSA.
// ---------------------------------------------------------------------------

fn sample_ass() -> String {
    "[Script Info]\n\
     Title: Test\n\
     ScriptType: v4.00+\n\
     \n\
     [V4+ Styles]\n\
     Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding\n\
     Style: Default,Arial,20,&H00FFFFFF,&H000000FF,&H00000000,&H00000000,0,0,0,0,100,100,0,0,1,2,0,2,20,20,20,1\n\
     \n\
     [Events]\n\
     Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text\n\
     Dialogue: 0,0:00:01.00,0:00:04.00,Default,,0,0,0,,Hello {\\i1}world{\\i0}\n\
     Comment: 0,0:00:05.00,0:00:06.00,Default,,0,0,0,,a note\n"
        .to_string()
}

#[test]
fn ass_round_trip_is_structurally_lossless() {
    let doc = parse_ass(&sample_ass()).expect("sample ASS parses");
    assert_eq!(doc.header_sections.len(), 3);
    assert_eq!(doc.header_sections[0].name, "Script Info");
    assert_eq!(doc.header_sections[0].get("Title"), Some("Test"));
    assert_eq!(doc.styles.len(), 1);
    assert_eq!(doc.events.len(), 2);
    let written = doc.write();
    let reparsed = parse_ass(&written).expect("written ASS parses");
    assert_eq!(reparsed, doc, "ASS round trip is structurally lossless");
}

#[test]
fn ass_dialogue_records_convert_to_cues() {
    let doc = parse_ass(&sample_ass()).expect("sample ASS parses");
    let cues = doc.to_cues();
    assert_eq!(cues.len(), 1, "the Comment record is not a cue");
    assert_eq!(cues[0].start_ms, 1_000);
    assert_eq!(cues[0].end_ms, 4_000);
    assert_eq!(cues[0].text, "Hello {\\i1}world{\\i0}");
    assert_eq!(cues[0].style.as_deref(), Some("Default"));
    assert_eq!(cues[0].plain_text(), "Hello world");
}

#[test]
fn ass_from_cues_round_trips_through_the_serialiser() {
    let cues = vec![
        Cue::new(1_000, 4_000, "Hello world"),
        Cue::new(5_000, 6_500, "Bye"),
    ];
    let doc = AssDocument::from_cues(&cues, "Default");
    let written = doc.write();
    let reparsed = parse_ass(&written).expect("generated ASS parses");
    let back = reparsed.to_cues();
    assert_eq!(back.len(), cues.len());
    for (original, restored) in cues.iter().zip(back.iter()) {
        assert_eq!(restored.start_ms, original.start_ms);
        assert_eq!(restored.end_ms, original.end_ms);
        assert_eq!(restored.text, original.text);
        assert_eq!(restored.style.as_deref(), Some("Default"));
    }
}

#[test]
fn ass_timecodes_use_centiseconds() {
    assert_eq!(format_ass_time(1_000), "0:00:01.00");
    assert_eq!(format_ass_time(3_723_450), "1:02:03.45");
    assert_eq!(parse_ass_time("0:00:01.00"), Some(1_000));
    assert_eq!(parse_ass_time("1:02:03.45"), Some(3_723_450));
    assert_eq!(parse_ass_time("0:00:01"), Some(1_000));
    assert_eq!(parse_ass_time("garbage"), None);
}

#[test]
fn ass_dialogue_overflow_is_a_scoped_parse_error() {
    let format = "[Events]\nFormat: Start, End, Text\n";
    let invalid_start = format!("{format}Dialogue: 18446744073709551615:00:00.00,0:00:02.00,bad\n");
    let error = parse_ass(&invalid_start).unwrap_err();
    assert!(
        error.contains("line 3") && error.contains("Dialogue Start"),
        "{error}"
    );

    let invalid_end = format!("{format}Dialogue: 0:00:01.00,18446744073709551615:00:00.00,bad\n");
    let error = parse_ass(&invalid_end).unwrap_err();
    assert!(
        error.contains("line 3") && error.contains("Dialogue End"),
        "{error}"
    );

    let comment = format!("{format}Comment: 18446744073709551615:00:00.00,0:00:02.00,kept\n");
    let parsed = parse_ass(&comment).unwrap();
    assert_eq!(parsed.events.len(), 1);
    assert_eq!(parsed.events[0].kind, "Comment");
}

#[test]
fn timestamp_overflow_returns_none_without_panicking() {
    assert_eq!(parse_timecode("18446744073709551615:00:00.000"), None);
    assert_eq!(parse_timecode("5124095576030:59:59.999"), None);
    assert_eq!(parse_ass_time("18446744073709551615:00:00.00"), None);
    assert_eq!(parse_ass_time("5124095576030:59:59.99"), None);
    assert_eq!(parse_timecode(&format_srt_time(u64::MAX)), Some(u64::MAX));
}

#[test]
fn decimal_frame_rate_rejects_out_of_range_without_truncation() {
    assert_eq!(FrameRate::from_label("4294967297.0"), None);
    assert_eq!(FrameRate::from_label("4294967296.0"), None);
    assert_eq!(
        FrameRate::from_label("42.000000000000000000"),
        FrameRate::new(42, 1).ok()
    );
    assert_eq!(FrameRate::from_label("1.25"), FrameRate::new(5, 4).ok());
    assert_eq!(
        FrameRate::from_label("24000/1001"),
        Some(FrameRate::RATE_23976)
    );
}

#[test]
fn strip_ass_markup_removes_overrides_and_unescapes() {
    assert_eq!(strip_ass_markup("Hello {\\i1}world{\\i0}"), "Hello world");
    assert_eq!(
        strip_ass_markup("line one\\Nline two"),
        "line one\nline two"
    );
    assert_eq!(strip_ass_markup("a\\hb"), "a b");
    assert_eq!(strip_ass_markup("{\\an8}centred"), "centred");
    assert_eq!(strip_ass_markup("plain text"), "plain text");
}

// ---------------------------------------------------------------------------
// Cross-format conversion.
// ---------------------------------------------------------------------------

#[test]
fn every_format_converts_to_every_other() {
    let srt = "1\n00:00:01,000 --> 00:00:04,000\nFirst cue\n\n\
               2\n00:00:05,000 --> 00:00:06,000\nSecond cue\n\n";
    let from_srt = parse_srt(srt).expect("SRT parses");
    let vtt = write_vtt(&from_srt);
    let via_vtt = parse_vtt(&vtt).expect("VTT parses");
    assert_eq!(via_vtt, from_srt, "SRT survives conversion through VTT");
    let ass_doc = AssDocument::from_cues(&from_srt, "Default");
    let ass = ass_doc.write();
    let via_ass = parse_ass(&ass).expect("ASS parses").to_cues();
    assert_eq!(via_ass.len(), from_srt.len());
    for (original, restored) in from_srt.iter().zip(via_ass.iter()) {
        assert_eq!(restored.start_ms, original.start_ms);
        assert_eq!(restored.end_ms, original.end_ms);
        assert_eq!(restored.text, original.text);
    }
    let back_to_srt = write_srt(&via_vtt);
    assert_eq!(
        parse_srt(&back_to_srt).expect("VTT back to SRT parses"),
        from_srt
    );
}

// ---------------------------------------------------------------------------
// CEA-608.
// ---------------------------------------------------------------------------

#[test]
fn cea608_pop_on_decodes_a_caption() {
    let mut decoder = Cea608::new(1);
    // Preamble address code: row 14, no indent, white.
    let pac = decoder.feed(&[(0x14, 0x40)], 1_000);
    assert!(pac.is_empty(), "a preamble releases nothing on its own");
    decoder.feed(&[(0x48, 0x45)], 1_010); // "HE"
    decoder.feed(&[(0x4C, 0x4C)], 1_020); // "LL"
    decoder.feed(&[(0x4F, 0x20)], 1_030); // "O "
    let flip = decoder.feed(&[(0x14, 0x2F)], 1_040);
    assert!(flip.is_empty(), "the first flip shows an empty screen");
    let cues = decoder.flush(1_050);
    assert_eq!(cues.len(), 1);
    assert_eq!(cues[0].rows, vec!["HELLO".to_string()]);
    assert_eq!(
        cues[0].start_ms, 1_040,
        "a pop-on caption starts when it is flipped on screen"
    );
    assert_eq!(cues[0].end_ms, 1_050);
    assert_eq!(cues[0].channel, 1);
}

#[test]
fn cea608_roll_up_emits_when_the_window_is_full() {
    let mut decoder = Cea608::new(1);
    decoder.feed(&[(0x14, 0x25)], 1_000); // roll-up, two rows
    decoder.feed(&[(0x14, 0x40)], 1_010); // preamble: row 14
    decoder.feed(&[(0x41, 0x41)], 1_020); // "AA"
    decoder.feed(&[(0x14, 0x2D)], 1_030); // carriage return scrolls
    let after_first = decoder.feed(&[(0x42, 0x42)], 1_040); // "BB"
    assert!(
        after_first.is_empty(),
        "one row of content is not yet a cue"
    );
    let cues = decoder.feed(&[(0x14, 0x2D)], 1_050); // carriage return fills the window
    assert_eq!(cues.len(), 1);
    assert_eq!(cues[0].rows, vec!["AA".to_string(), "BB".to_string()]);
    assert_eq!(
        cues[0].start_ms, 1_020,
        "the roll-up caption starts at its first painted cell"
    );
    assert_eq!(cues[0].end_ms, 1_050);
    let tail = decoder.flush(1_060);
    assert_eq!(tail.len(), 1);
    assert_eq!(tail[0].rows, vec!["BB".to_string()]);
}

#[test]
fn cea608_special_characters_replace_the_cell_before_the_cursor() {
    let mut decoder = Cea608::new(1);
    decoder.feed(&[(0x41, 0x42)], 1_000); // "AB"
                                          // The Portuguese set maps 0x13 0x31 to lowercase a with diaeresis.
    decoder.feed(&[(0x13, 0x31)], 1_010);
    decoder.feed(&[(0x14, 0x2F)], 1_020); // flip
    let cues = decoder.flush(1_030);
    assert_eq!(cues.len(), 1);
    assert_eq!(cues[0].rows, vec!["Aä".to_string()]);

    let mut decoder = Cea608::new(1);
    decoder.feed(&[(0x41, 0x42)], 1_000);
    // The Spanish set maps 0x12 0x20 to capital A with acute accent.
    decoder.feed(&[(0x12, 0x20)], 1_010);
    decoder.feed(&[(0x14, 0x2F)], 1_020);
    assert_eq!(decoder.flush(1_030)[0].rows, vec!["AÁ".to_string()]);
}

#[test]
fn cea608_ignores_pairs_from_the_other_channel() {
    let mut decoder = Cea608::new(1);
    // Channel-2 preamble: the decoder stays where it is.
    decoder.feed(&[(0x18, 0x40)], 1_000);
    decoder.feed(&[(0x41, 0x41)], 1_010);
    // Channel-1 preamble: row 11, then the caption text.
    decoder.feed(&[(0x10, 0x40)], 1_020);
    decoder.feed(&[(0x43, 0x43)], 1_030);
    decoder.feed(&[(0x14, 0x2F)], 1_040);
    let cues = decoder.flush(1_050);
    assert_eq!(cues.len(), 1);
    assert_eq!(cues[0].rows, vec!["CC".to_string()]);
}

#[test]
fn cea608_packet_helper_decodes_a_stream() {
    let packets: Vec<(Vec<u8>, u64)> = vec![
        (vec![0x14, 0x40], 1_000),
        (vec![0x57, 0x48], 1_010), // "WH"
        (vec![0x41, 0x54], 1_020), // "AT"
        (vec![0x14, 0x2F], 1_030),
    ];
    let cues = decode_cea608(&packets, 1);
    assert_eq!(cues.len(), 1);
    assert_eq!(cues[0].rows, vec!["WHAT".to_string()]);
    assert_eq!(cues[0].start_ms, 1_030);
}

// ---------------------------------------------------------------------------
// CEA-708.
// ---------------------------------------------------------------------------

#[test]
fn cea708_window_text_decodes_to_a_cue() {
    // One service block: define window 0 (visible, two rows, twenty columns),
    // select it, display it and print "HI".
    let mut block = vec![
        0x98, 0x20, 0x00, 0x00, 0x01, 0x13, 0x00, // define window 0
        0x80, // select window 0
        0x89, 0x01, // display window 0
        0x48, 0x49, // "HI"
    ];
    let mut payload = vec![(1u8 << 5) | block.len() as u8];
    payload.append(&mut block);
    let mut decoder = Cea708::new();
    let released = decoder.feed(&payload, 1_000, 1);
    assert!(
        released.is_empty(),
        "the first composition is not yet released"
    );
    let cues = decoder.flush(1_050, 1);
    assert_eq!(cues.len(), 1);
    assert_eq!(cues[0].text, "HI");
    assert_eq!(cues[0].start_ms, 1_000);
    assert_eq!(cues[0].end_ms, 1_050);
    assert_eq!(cues[0].service, 1);
}

#[test]
fn cea708_helper_decodes_a_packet_stream() {
    let mut block = vec![
        0x98, 0x20, 0x00, 0x00, 0x01, 0x13, 0x00, 0x80, 0x89, 0x01, 0x4F, 0x4B, // "OK"
    ];
    let mut payload = vec![(1u8 << 5) | block.len() as u8];
    payload.append(&mut block);
    let packets: Vec<(Vec<u8>, u64, u8)> = vec![(payload, 2_000, 1)];
    let cues = decode_cea708(&packets);
    assert_eq!(cues.len(), 1);
    assert_eq!(cues[0].text, "OK");
    assert_eq!(cues[0].start_ms, 2_000);
    assert_eq!(cues[0].end_ms, 2_001);
}

// ---------------------------------------------------------------------------
// Frame rates and timing.
// ---------------------------------------------------------------------------

#[test]
fn frame_rate_labels_round_trip() {
    assert_eq!(FrameRate::RATE_23976.label(), "23.976");
    assert_eq!(FrameRate::RATE_25.label(), "25");
    assert_eq!(FrameRate::RATE_2997.label(), "29.97");
    assert_eq!(FrameRate::from_label("23.976"), Some(FrameRate::RATE_23976));
    assert_eq!(
        FrameRate::from_label("29.97fps"),
        Some(FrameRate::RATE_2997)
    );
    assert_eq!(FrameRate::from_label("25"), Some(FrameRate::RATE_25));
    assert_eq!(
        FrameRate::from_label("24000/1001"),
        Some(FrameRate::RATE_23976)
    );
    assert_eq!(FrameRate::from_label("nonsense"), None);
    assert_eq!(FrameRate::RATE_23976.numerator(), 24_000);
    assert_eq!(FrameRate::RATE_23976.denominator(), 1_001);
}

#[test]
fn frame_rate_conform_is_exact_between_the_standards() {
    // 23.976 -> 29.97 scales by exactly 24000/30000 = 4/5.
    assert_eq!(
        conform_ms(1_000, FrameRate::RATE_23976, FrameRate::RATE_2997),
        800
    );
    assert_eq!(
        conform_ms(800, FrameRate::RATE_2997, FrameRate::RATE_23976),
        1_000
    );
    // 23.976 -> 25 scales by 24000/25025; one second conforms to 959 ms.
    assert_eq!(
        conform_ms(1_000, FrameRate::RATE_23976, FrameRate::RATE_25),
        959
    );
    // A whole track conforms endpoint-wise and keeps its text and order.
    let cues = vec![Cue::new(1_000, 2_000, "a"), Cue::new(3_000, 4_000, "b")];
    let conformed = conform_track(&cues, FrameRate::RATE_23976, FrameRate::RATE_2997);
    assert_eq!(conformed[0].start_ms, 800);
    assert_eq!(conformed[0].end_ms, 1_600);
    assert_eq!(conformed[1].start_ms, 2_400);
    assert_eq!(conformed[1].end_ms, 3_200);
    assert_eq!(conformed[0].text, "a");
    assert_eq!(conformed[1].text, "b");
}

#[test]
fn frame_rate_conform_round_trips_within_one_millisecond() {
    let samples = [0u64, 1, 999, 1_000, 12_345, 60_000, 3_600_000, 3_599_999];
    for ms in samples {
        let there = conform_ms(ms, FrameRate::RATE_23976, FrameRate::RATE_25);
        let back = conform_ms(there, FrameRate::RATE_25, FrameRate::RATE_23976);
        let drift = (back as i64 - ms as i64).abs();
        assert!(drift <= 1, "round trip drifted {} ms for {}", drift, ms);
        let there = conform_ms(ms, FrameRate::RATE_25, FrameRate::RATE_2997);
        let back = conform_ms(there, FrameRate::RATE_2997, FrameRate::RATE_25);
        let drift = (back as i64 - ms as i64).abs();
        assert!(drift <= 1, "round trip drifted {} ms for {}", drift, ms);
    }
}

#[test]
fn timing_shift_moves_and_clamps_at_zero() {
    let cues = vec![Cue::new(1_000, 2_000, "a")];
    let shifted = shift_track(&cues, 500);
    assert_eq!(shifted[0].start_ms, 1_500);
    assert_eq!(shifted[0].end_ms, 2_500);
    let shifted = shift_track(&cues, -1_500);
    assert_eq!(shifted[0].start_ms, 0, "a negative shift clamps at zero");
    assert_eq!(shifted[0].end_ms, 500);
    let shifted = shift_track(&cues, -5_000);
    assert_eq!(shifted[0].start_ms, 0);
    assert_eq!(shifted[0].end_ms, 0);
}

// ---------------------------------------------------------------------------
// Overlap resolution.
// ---------------------------------------------------------------------------

#[test]
fn overlap_report_finds_every_pair() {
    let cues = vec![
        Cue::new(0, 1_000, "a"),
        Cue::new(500, 1_500, "b"),
        Cue::new(2_000, 3_000, "c"),
        Cue::new(1_200, 2_100, "d"),
    ];
    let overlaps = find_overlaps(&cues);
    assert!(overlaps.contains(&Overlap {
        earlier: 0,
        later: 1
    }));
    assert!(overlaps.contains(&Overlap {
        earlier: 1,
        later: 3
    }));
    assert!(overlaps.contains(&Overlap {
        earlier: 3,
        later: 2
    }));
    assert_eq!(overlaps.len(), 3);
}

#[test]
fn overlap_trim_policy_trims_the_earlier_cue() {
    let cues = vec![
        Cue::new(0, 1_000, "a"),
        Cue::new(500, 1_500, "b"),
        Cue::new(2_000, 3_000, "c"),
    ];
    let resolved = resolve_overlaps(&cues, OverlapPolicy::Trim);
    assert_eq!(resolved[0].end_ms, 500);
    assert_eq!(resolved[0].text, "a");
    assert_eq!(resolved[1].start_ms, 500);
    assert_eq!(resolved[2].end_ms, 3_000);
    assert!(find_overlaps(&resolved).is_empty(), "no overlap remains");
}

#[test]
fn overlap_merge_policy_joins_the_texts() {
    let cues = vec![
        Cue::new(0, 1_000, "a"),
        Cue::new(500, 1_500, "b"),
        Cue::new(2_000, 3_000, "c"),
    ];
    let resolved = resolve_overlaps(&cues, OverlapPolicy::Merge);
    assert_eq!(resolved.len(), 2);
    assert_eq!(resolved[0].start_ms, 0);
    assert_eq!(resolved[0].end_ms, 1_500);
    assert_eq!(resolved[0].text, "a\nb");
    assert_eq!(resolved[1].text, "c");
    assert!(find_overlaps(&resolved).is_empty(), "no overlap remains");
}

#[test]
fn overlap_drop_policy_lets_the_later_cue_win() {
    let cues = vec![
        Cue::new(0, 1_000, "a"),
        Cue::new(500, 1_500, "b"),
        Cue::new(2_000, 3_000, "c"),
    ];
    let resolved = resolve_overlaps(&cues, OverlapPolicy::Drop);
    assert_eq!(resolved.len(), 2);
    assert_eq!(resolved[0].text, "b");
    assert_eq!(resolved[1].text, "c");
    assert!(find_overlaps(&resolved).is_empty(), "no overlap remains");
}

// ---------------------------------------------------------------------------
// Safe-area layout.
// ---------------------------------------------------------------------------

#[test]
fn layout_wraps_to_the_safe_area_and_measures_cps() {
    // Safe area 176 px wide at a 16 px glyph width: eleven characters a line.
    let settings = LayoutSettings::new(640, 480, 232, 0, 32, 0.5, 1.2, 0.0)
        .expect("layout settings are valid");
    let safe = settings.safe_area();
    assert_eq!(
        (safe.x, safe.y, safe.width, safe.height),
        (232, 0, 176, 480)
    );
    assert_eq!(settings.max_chars_per_line(), 11);
    let cues = vec![Cue::new(0, 2_000, "alpha beta gamma")];
    let layouts = layout_cues(&cues, &settings);
    assert_eq!(layouts.len(), 1);
    assert_eq!(
        layouts[0].lines,
        vec!["alpha beta".to_string(), "gamma".to_string()]
    );
    assert_eq!(layouts[0].block_width_px, 160.0);
    assert_eq!(layouts[0].block_height_px, 76.8);
    assert!(layouts[0].fits_safe_area);
    assert_eq!(
        layouts[0].cps, 7.0,
        "fourteen non-whitespace characters in two seconds"
    );
    assert!(layouts[0].cps_within_limit);
    assert_eq!(layouts[0].top_y_px, 480.0 - 76.8);
}

#[test]
fn layout_flags_a_cue_over_the_cps_budget() {
    let settings = LayoutSettings::new(640, 480, 232, 0, 32, 0.5, 1.2, 5.0)
        .expect("layout settings are valid");
    let cues = vec![Cue::new(0, 2_000, "alpha beta gamma")];
    let layouts = layout_cues(&cues, &settings);
    assert!(
        !layouts[0].cps_within_limit,
        "seven characters per second over a five budget"
    );
    let cues = vec![Cue::new(0, 0, "abc")];
    let layouts = layout_cues(&cues, &settings);
    assert!(
        layouts[0].cps.is_infinite(),
        "a zero-duration cue has an infinite rate"
    );
}

#[test]
fn layout_flags_a_block_taller_than_the_safe_area() {
    // Safe area only 32 px tall, one line is 38.4 px.
    let settings =
        LayoutSettings::new(640, 80, 0, 24, 32, 0.5, 1.2, 0.0).expect("layout settings are valid");
    let cues = vec![Cue::new(0, 1_000, "one line")];
    let layouts = layout_cues(&cues, &settings);
    assert!(!layouts[0].fits_safe_area);
}

#[test]
fn layout_settings_reject_unusable_geometry() {
    assert!(
        LayoutSettings::new(640, 480, 320, 0, 32, 0.5, 1.2, 0.0).is_err(),
        "margins that consume the whole width fail"
    );
    assert!(
        LayoutSettings::new(640, 480, 0, 0, 0, 0.5, 1.2, 0.0).is_err(),
        "a zero font size fails"
    );
    assert!(
        LayoutSettings::new(640, 480, 0, 0, 32, 0.0, 1.2, 0.0).is_err(),
        "a zero glyph width fails"
    );
}

// ---------------------------------------------------------------------------
// Unbounded tracks.
// ---------------------------------------------------------------------------

#[test]
fn no_track_or_cue_count_cap_exists() {
    // A generated SRT with thousands of cues parses, serialises, conforms,
    // resolves and lays out without any count limit.
    let mut srt = String::new();
    let mut cues = Vec::new();
    for index in 0..4_096u64 {
        let start = index * 2_000;
        let end = start + 1_500;
        srt.push_str(&format!(
            "{}\n{} --> {}\ncue {}\n\n",
            index + 1,
            format_srt_time(start),
            format_srt_time(end),
            index
        ));
        cues.push(Cue::new(start, end, format!("cue {}", index)));
    }
    let parsed = parse_srt(&srt).expect("generated SRT parses");
    assert_eq!(parsed.len(), 4_096);
    assert_eq!(write_srt(&parsed), srt);
    let conformed = conform_track(&parsed, FrameRate::RATE_23976, FrameRate::RATE_2997);
    assert_eq!(conformed.len(), 4_096);
    let settings = LayoutSettings::new(1920, 1080, 96, 60, 24, 0.5, 1.2, 0.0)
        .expect("layout settings are valid");
    let layouts = layout_cues(&parsed, &settings);
    assert_eq!(layouts.len(), 4_096);
    // Overlapping copies of the whole track resolve under every policy.
    let doubled: Vec<Cue> = parsed
        .iter()
        .map(|cue| Cue {
            start_ms: cue.start_ms + 100,
            ..cue.clone()
        })
        .collect();
    let mut all = parsed.clone();
    all.extend(doubled);
    assert!(!find_overlaps(&all).is_empty());
    let trimmed = resolve_overlaps(&all, OverlapPolicy::Trim);
    assert_eq!(
        trimmed.len(),
        8_192,
        "trim shortens every cue but removes none"
    );
    assert!(
        find_overlaps(&trimmed).is_empty(),
        "no overlap remains after trim"
    );
    let merged = resolve_overlaps(&all, OverlapPolicy::Merge);
    assert_eq!(merged.len(), 4_096);
    assert!(
        find_overlaps(&merged).is_empty(),
        "no overlap remains after merge"
    );
}

// ---------------------------------------------------------------------------
// Audit regression coverage (P0-4, P1-1, P1-3, P1-6, P2-4).
// ---------------------------------------------------------------------------

#[test]
fn ass_from_cues_escapes_multiline_cues_with_backslash_n() {
    let cues = vec![Cue::new(1_000, 4_000, "Line one\nLine two\nLine three")];
    let doc = AssDocument::from_cues(&cues, "Default");
    let written = doc.write();
    let dialogue_lines: Vec<&str> = written
        .lines()
        .filter(|line| line.starts_with("Dialogue:"))
        .collect();
    assert_eq!(dialogue_lines.len(), 1, "one Dialogue line:\n{written}");
    assert!(
        dialogue_lines[0].contains("Line one\\NLine two\\NLine three"),
        "newlines must be escaped as \\N:\n{written}"
    );
    let reparsed = parse_ass(&written).expect("escaped ASS parses");
    let back = reparsed.to_cues();
    assert_eq!(back.len(), 1);
    assert_eq!(back[0].plain_text(), "Line one\nLine two\nLine three");
}

#[test]
fn vtt_accepts_two_part_timestamps_and_region_blocks() {
    let vtt = "WEBVTT\n\n\
               REGION\n\
               id:top\n\
               width:40%\n\
               lines:2\n\n\
               00:01.000 --> 00:04.250 region:top\n\
               Two-part timing\n\n\
               REGION1\n\
               05:12.500 --> 05:15.000\n\
               Cue named REGION1\n\n";
    let cues = parse_vtt(vtt).expect("two-part VTT and REGION block parse");
    assert_eq!(cues.len(), 2);
    assert_eq!(cues[0].start_ms, 1_000);
    assert_eq!(cues[0].end_ms, 4_250);
    assert_eq!(cues[0].text, "Two-part timing");
    assert_eq!(cues[0].settings, vec!["region:top".to_string()]);
    assert_eq!(cues[1].identifier.as_deref(), Some("REGION1"));
    assert_eq!(cues[1].start_ms, 312_500);
    assert_eq!(cues[1].end_ms, 315_000);
    assert_eq!(cues[1].text, "Cue named REGION1");
}

#[test]
fn srt_and_vtt_reject_inverted_cues() {
    let srt_err = parse_srt("1\n00:00:05,000 --> 00:00:02,000\nBackwards\n\n")
        .expect_err("inverted SRT must fail");
    assert!(srt_err.contains("precedes"), "{srt_err}");
    let vtt_err = parse_vtt("WEBVTT\n\n00:05.000 --> 00:02.000\nBackwards\n\n")
        .expect_err("inverted VTT must fail");
    assert!(vtt_err.contains("precedes"), "{vtt_err}");
}

#[test]
fn snap_ms_uses_exact_rational_arithmetic_without_float_drift() {
    // 100 hours at 29.97 fps: exact frame 10_789_200 -> 10_789_200 * 1001 / 30 = 359_999_604 ms.
    let at_100h = 360_000_000u64;
    let snapped = snap_ms(at_100h, FrameRate::RATE_2997);
    assert_eq!(snap_ms(snapped, FrameRate::RATE_2997), snapped);
    // Very large timeline beyond f64's 53-bit exact integer range for frame * 1001000:
    let huge = 9_007_199_254_740_000u64; // ~9e15 ms
    let snapped_25 = snap_ms(huge, FrameRate::RATE_25);
    assert_eq!(snapped_25 % 40, 0);
    assert_eq!(snapped_25, huge);
    let snapped_25_tie = snap_ms(huge + 20, FrameRate::RATE_25);
    assert_eq!(snapped_25_tie, huge + 40);
}

#[test]
fn cea708_g2_g3_unicode_and_set_pen_color_decode_per_cta708() {
    // Define visible window 0 (2x40), select it, set pen colour (fg=0x30 solid red,
    // bg=0x00, edge=0x00), then emit G2 characters and G3 [CC] icon in a second
    // service block (CTA-708 service blocks carry at most 31 bytes each).
    let setup = [
        0x98, 0x20, 0x00, 0x00, 0x01, 0x27, 0x00, // define window 0
        0x80, // select window 0
        0x89, 0x01, // display window 0
        0x91, 0x30, 0x00, 0x00, // SetPenColor: solid red (r=3, g=0, b=0 -> 0xFF0000)
    ];
    let text_block = [
        0x10, 0x33, // “
        0x48, 0x69, // Hi
        0x10, 0x25, // …
        0x10, 0x34, // ”
        0x10, 0x39, // ™
        0x10, 0x2A, // Š
        0x10, 0x2C, // Œ
        0x10, 0x30, // █
        0x10, 0xA0, // G3 [CC]
    ];
    let mut payload = vec![(1u8 << 5) | setup.len() as u8];
    payload.extend_from_slice(&setup);
    payload.push((1u8 << 5) | text_block.len() as u8);
    payload.extend_from_slice(&text_block);
    let cues = decode_cea708(&[(payload, 1_000, 1)]);
    assert_eq!(cues.len(), 1);
    assert_eq!(cues[0].text, "“Hi…”™ŠŒ█[CC]");
    assert_eq!(cues[0].color, 0x00FF0000);

    // Translucent cyan foreground: opacity=2 (0b10), r=0, g=3, b=3 => 0x8F -> 0x00FFFF.
    let block2 = [
        0x98, 0x20, 0x00, 0x00, 0x00, 0x0F, 0x00, 0x80, 0x89, 0x01, 0x91, 0x8F, 0x00, 0x00, 0x10,
        0x31, 0x41, 0x10, 0x32, 0x10, 0x35, // ‘A’•
    ];
    let mut payload2 = vec![(1u8 << 5) | block2.len() as u8];
    payload2.extend_from_slice(&block2);
    let cues2 = decode_cea708(&[(payload2, 2_000, 1)]);
    assert_eq!(cues2.len(), 1);
    assert_eq!(cues2[0].text, "‘A’•");
    assert_eq!(cues2[0].color, 0x0000FFFF);
}

#[test]
fn decode_cea708_isolates_multiple_services() {
    let make_packet = |service: u8, letters: &[u8]| {
        let mut block = vec![0x98, 0x20, 0x00, 0x00, 0x01, 0x13, 0x00, 0x80, 0x89, 0x01];
        block.extend_from_slice(letters);
        let mut payload = vec![(service << 5) | block.len() as u8];
        payload.append(&mut block);
        payload
    };
    let packets = vec![
        (make_packet(1, b"ENG"), 1_000, 1),
        (make_packet(2, b"ESP"), 1_500, 2),
        // Hide service 1 window at 3_000 — must NOT disturb service 2!
        (vec![(1u8 << 5) | 2, 0x8A, 0x01], 3_000, 1),
        // Hide service 2 window at 4_000.
        (vec![(2u8 << 5) | 2, 0x8A, 0x01], 4_000, 2),
    ];
    let cues = decode_cea708(&packets);
    assert_eq!(cues.len(), 2, "both services decoded cleanly: {cues:?}");
    let s1 = cues.iter().find(|c| c.service == 1).expect("service 1 cue");
    let s2 = cues.iter().find(|c| c.service == 2).expect("service 2 cue");
    assert_eq!(s1.text, "ENG");
    assert_eq!((s1.start_ms, s1.end_ms), (1_000, 3_000));
    assert_eq!(s2.text, "ESP");
    assert_eq!((s2.start_ms, s2.end_ms), (1_500, 4_000));
}

#[test]
fn cea608_channel2_handles_0x1f_and_xds_does_not_collide() {
    let mut cc2 = Cea608::new(2);
    // 0x1F 0x40 is Channel 2 Row 9 PAC (0x17 + 8 = 0x1F).
    cc2.feed(&[(0x1F, 0x40), (0x4F, 0x4B)], 1_000);
    // XDS packet 0x01..0x0F must not write garbage to CC2.
    cc2.feed(&[(0x01, 0x02), (0x58, 0x58), (0x0F, 0x00)], 1_010);
    // Channel 2 flip on screen (0x1C 0x2F).
    cc2.feed(&[(0x1C, 0x2F)], 1_020);
    let cues = cc2.flush(2_000);
    assert_eq!(cues.len(), 1);
    assert_eq!(cues[0].rows, vec!["OK".to_string()]);
}
