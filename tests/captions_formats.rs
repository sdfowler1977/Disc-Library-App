use disc_library::captions_engine::{
    parse_mcc, parse_scc, parse_ttml, try_write_mcc, try_write_scc, write_mcc, write_scc,
    write_ttml, Cue,
};

#[test]
fn scc_preserves_two_rows_and_channel() {
    let mut cue = Cue::new(1_000, 3_000, "Hello\nworld");
    cue.identifier = Some("CC2".into());
    let output = write_scc(&[cue]);
    assert!(output.starts_with("Scenarist_SCC V1.0"));
    let decoded = parse_scc(&output).unwrap();
    assert_eq!(decoded.len(), 1);
    assert_eq!(decoded[0].text, "Hello\nworld");
    assert_eq!(decoded[0].identifier.as_deref(), Some("CC2"));
    assert!((decoded[0].start_ms as i64 - 1_000).abs() <= 17);
    assert!((decoded[0].end_ms as i64 - 3_000).abs() <= 17);
}

#[test]
fn scc_keeps_a_cue_at_zero_seconds() {
    // A cue at frame zero holds no frames before it, so its loading words
    // share frame zero itself; the cue keeps its timing through the round
    // trip, and the cue that follows keeps the schedule after it.
    let first = Cue::new(0, 2_000, "Opening line\nstill here");
    let second = Cue::new(3_000, 5_000, "Closing line");
    let encoded = try_write_scc(&[first, second.clone()]).unwrap();
    let decoded = parse_scc(&encoded).unwrap();
    assert_eq!(decoded.len(), 2);
    assert_eq!(decoded[0].text, "Opening line\nstill here");
    assert_eq!(decoded[0].start_ms, 0);
    assert!((decoded[0].end_ms as i64 - 2_000).abs() <= 34);
    assert_eq!(decoded[1].text, "Closing line");
    assert!((decoded[1].start_ms as i64 - 3_000).abs() <= 34);
    assert!((decoded[1].end_ms as i64 - 5_000).abs() <= 34);
}

#[test]
fn mcc_cdp_preserves_extended_service() {
    let mut cue = Cue::new(1_000, 3_000, "Digital caption");
    cue.identifier = Some("SERVICE63".into());
    let output = write_mcc(&[cue]);
    assert!(output.contains("Time Code Rate=30DF"));
    let decoded = parse_mcc(&output).unwrap();
    assert_eq!(decoded.len(), 1);
    assert_eq!(decoded[0].text, "Digital caption");
    assert_eq!(decoded[0].identifier.as_deref(), Some("SERVICE63"));
}

#[test]
fn mcc_accepts_standard_alias_payload() {
    let input = "File Format=MacCaption_MCC V1.0\nTime Code Rate=30DF\n\n00:00:22;07\tT49S494F43ZZ72F4FC9420ROO74ZZ0BAB\n";
    assert!(parse_mcc(input).unwrap().is_empty());
}

#[test]
fn ttml_preserves_entities_rows_and_frame_clock() {
    let input = "<tt xmlns=\"http://www.w3.org/ns/ttml\" xmlns:ttp=\"http://www.w3.org/ns/ttml#parameter\" ttp:frameRate=\"25\"><body><div><p xml:id=\"a\" begin=\"00:00:01:12\" dur=\"2s\">A &amp; B<br/>C</p></div></body></tt>";
    let cues = parse_ttml(input).unwrap();
    assert_eq!(cues[0].start_ms, 1_480);
    assert_eq!(cues[0].end_ms, 3_480);
    assert_eq!(cues[0].text, "A & B\nC");
    assert_eq!(cues[0].identifier.as_deref(), Some("a"));
    assert_eq!(parse_ttml(&write_ttml(&cues)).unwrap(), cues);
}

#[test]
fn malformed_payloads_fail_locally() {
    assert!(parse_scc("Scenarist_SCC V1.0\n\n00:01:00;00\t9420").is_err());
    assert!(parse_mcc("File Format=MacCaption_MCC V1.0\n00:00:01;00\tT49SGARBAGE").is_err());
    assert!(parse_ttml("<tt><p begin=\"1s\">x</p></tt>").is_err());
}

#[test]
fn broadcast_writers_reject_unrepresentable_cues() {
    let wide = Cue::new(1_000, 3_000, "x".repeat(65));
    assert!(try_write_scc(&[wide.clone()]).is_err());
    assert!(try_write_mcc(&[wide]).is_err());
    let mut digital = Cue::new(1_000, 3_000, "💡");
    digital.identifier = Some("SERVICE7".into());
    assert!(try_write_mcc(&[digital]).is_err());
}

#[test]
fn mcc_keeps_independent_services() {
    let mut one = Cue::new(1_000, 3_000, "First");
    one.identifier = Some("SERVICE1".into());
    let mut other = Cue::new(1_500, 3_500, "Other");
    other.identifier = Some("SERVICE63".into());
    let decoded = parse_mcc(&try_write_mcc(&[one, other]).unwrap()).unwrap();
    assert_eq!(decoded.len(), 2);
    assert_eq!(decoded[0].identifier.as_deref(), Some("SERVICE1"));
    assert_eq!(decoded[0].text, "First");
    assert_eq!(decoded[1].identifier.as_deref(), Some("SERVICE63"));
    assert_eq!(decoded[1].text, "Other");
}

#[test]
fn mcc_keeps_second_field_channels() {
    for channel in ["CC3", "CC4"] {
        let mut cue = Cue::new(1_000, 3_000, "Field two");
        cue.identifier = Some(channel.into());
        let decoded = parse_mcc(&try_write_mcc(&[cue]).unwrap()).unwrap();
        assert_eq!(decoded.len(), 1);
        assert_eq!(decoded[0].identifier.as_deref(), Some(channel));
        assert_eq!(decoded[0].text, "Field two");
    }
}

#[test]
fn scc_preserves_accented_608_characters() {
    let cue = Cue::new(1_000, 3_000, "Café ÁÉ ñ");
    let encoded = try_write_scc(&[cue]).unwrap();
    let decoded = parse_scc(&encoded).unwrap();
    assert_eq!(decoded[0].text, "Café ÁÉ ñ");
}

#[test]
fn all_608_channels_keep_accents() {
    for channel in ["CC1", "CC2", "CC3", "CC4"] {
        let mut cue = Cue::new(1_000, 3_000, "Café ÁÉ ä");
        cue.identifier = Some(channel.into());
        let encoded = try_write_mcc(&[cue]).unwrap();
        let decoded = parse_mcc(&encoded).unwrap();
        assert_eq!(decoded.len(), 1, "{channel}");
        assert_eq!(decoded[0].identifier.as_deref(), Some(channel));
        assert_eq!(decoded[0].text, "Café ÁÉ ä");
    }
}

#[test]
fn scc_packs_basic_character_pairs_and_orders_events() {
    let early = Cue::new(1_000, 1_500, "ABCD");
    let late = Cue::new(1_600, 2_200, "EF");
    let encoded = try_write_scc(&[late, early]).unwrap();
    assert!(encoded.contains("c1c2"), "AB should share one 608 word");
    let clocks: Vec<_> = encoded
        .lines()
        .filter_map(|line| line.split_once('\t').map(|p| p.0))
        .collect();
    assert!(clocks.windows(2).all(|pair| pair[0] <= pair[1]));
    let cues = parse_scc(&encoded).unwrap();
    assert_eq!(cues.len(), 2);
    assert_eq!(cues[0].text, "ABCD");
    assert_eq!(cues[1].text, "EF");
}

#[test]
fn arbitrary_source_identifier_does_not_block_broadcast_conversion() {
    let mut cue = Cue::new(1_000, 3_000, "Caption");
    cue.identifier = Some("intro".into());
    assert_eq!(
        parse_scc(&try_write_scc(&[cue.clone()]).unwrap()).unwrap()[0]
            .identifier
            .as_deref(),
        Some("CC1")
    );
    assert_eq!(
        parse_mcc(&try_write_mcc(&[cue]).unwrap()).unwrap()[0]
            .identifier
            .as_deref(),
        Some("CC1")
    );
}
