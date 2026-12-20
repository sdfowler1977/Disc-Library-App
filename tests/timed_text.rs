use disc_library::captions_engine::{parse_ttml, write_ttml, Cue};

#[test]
fn namespaces_comments_cdata_and_inline_content() {
    let xml = r#"<?xml version="1.0"?><tt:tt xmlns:tt="http://www.w3.org/ns/ttml" xmlns:foreign="urn:other"><tt:body><tt:div><!-- <tt:p begin="0s">phantom</tt:p> --><foreign:p begin="1s" end="2s">omit</foreign:p><tt:p xml:id="caption" begin="1s" end="3s">A <tt:span>B &amp; C</tt:span><tt:br/>D <![CDATA[<literal>]]></tt:p></tt:div></tt:body></tt:tt>"#;
    let cues = parse_ttml(xml).unwrap();
    assert_eq!(cues.len(), 1);
    assert_eq!(cues[0].text, "A B & C\nD <literal>");
    assert_eq!(cues[0].identifier.as_deref(), Some("caption"));
}

#[test]
fn inherited_timing_and_lesser_end_or_duration() {
    let xml = r#"<tt><body begin="2s" end="10s"><div begin="1s" end="6s"><p begin="1s" end="5s" dur="2s">short</p><p begin="4s" dur="9s">clip</p></div></body></tt>"#;
    let cues = parse_ttml(xml).unwrap();
    assert_eq!((cues[0].start_ms, cues[0].end_ms), (4000, 6000));
    assert_eq!((cues[1].start_ms, cues[1].end_ms), (7000, 8000));
}

#[test]
fn frame_multiplier_and_tick_offsets() {
    let xml = r#"<tt xmlns:ttp="http://www.w3.org/ns/ttml#parameter" ttp:frameRate="30" ttp:frameRateMultiplier="1000 1001" ttp:tickRate="100"><body><div><p begin="30f" dur="50t">x</p><p begin="00:00:01:15" dur="1s">y</p></div></body></tt>"#;
    let cues = parse_ttml(xml).unwrap();
    assert_eq!((cues[0].start_ms, cues[0].end_ms), (1001, 1501));
    assert_eq!((cues[1].start_ms, cues[1].end_ms), (1501, 2501));
}

#[test]
fn unspecified_tick_rate_uses_effective_frame_rate() {
    let xml = r#"<tt xmlns:ttp="http://www.w3.org/ns/ttml#parameter" ttp:frameRate="25" ttp:subFrameRate="2"><body><p begin="50t" dur="25t">x</p></body></tt>"#;
    let cues = parse_ttml(xml).unwrap();
    assert_eq!((cues[0].start_ms, cues[0].end_ms), (1000, 1500));
}

#[test]
fn xml_entities_are_validated() {
    assert!(parse_ttml("<tt><body><p begin=\"0s\" end=\"1s\">&#0;</p></body></tt>").is_err());
    assert!(parse_ttml("<tt><body><p begin=\"0s\" end=\"1s\">&bogus;</p></body></tt>").is_err());
    assert!(parse_ttml("<tt><body><p begin=\"0s\" end=\"1s\">ok</body></tt>").is_err());
}

#[test]
fn writer_uses_unique_valid_ids() {
    let mut cues = vec![
        Cue::new(0, 1000, "A & <B>\nC"),
        Cue::new(1000, 2000, "Second"),
        Cue::new(2000, 3000, "Third"),
    ];
    cues[0].identifier = Some("same".into());
    cues[1].identifier = Some("same".into());
    cues[2].identifier = Some("9 invalid".into());
    let xml = write_ttml(&cues);
    let parsed = parse_ttml(&xml).unwrap();
    let ids: Vec<_> = parsed
        .iter()
        .map(|c| c.identifier.as_deref().unwrap())
        .collect();
    assert_eq!(ids.len(), 3);
    assert_ne!(ids[0], ids[1]);
    assert_ne!(ids[1], ids[2]);
    assert_eq!(parsed[0].text, "A & <B>\nC");
}

#[test]
fn writer_replaces_xml_forbidden_characters() {
    let xml = write_ttml(&[Cue::new(0, 1000, "A\u{0000}B")]);
    assert!(!xml.contains('\u{0000}'));
    assert_eq!(parse_ttml(&xml).unwrap()[0].text, "A\u{fffd}B");
}

#[test]
fn decimal_offset_checks_u64_millisecond_boundary() {
    for (seconds, expected) in [
        ("18446744073709551.614s", u64::MAX - 1),
        ("18446744073709551.615s", u64::MAX),
    ] {
        let xml = format!("<tt><p begin=\"{seconds}\" end=\"{seconds}\">x</p></tt>");
        let cues = parse_ttml(&xml).unwrap();
        assert_eq!((cues[0].start_ms, cues[0].end_ms), (expected, expected));
    }
    let overflow =
        "<tt><p begin=\"18446744073709551.616s\" end=\"18446744073709551.616s\">x</p></tt>";
    assert!(parse_ttml(overflow).is_err());
    assert!(parse_ttml("<tt><p begin=\"18446744073709551616ms\" end=\"1ms\">x</p></tt>").is_err());
}
