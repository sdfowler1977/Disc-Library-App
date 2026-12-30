use super::*;

struct Workspace(PathBuf);
impl Workspace {
    fn new(label: &str) -> Self {
        let dir = std::env::temp_dir().join(format!("subtitles-{label}-{}", std::process::id()));
        fs::create_dir(&dir).unwrap();
        Self(dir)
    }
}
impl Drop for Workspace {
    fn drop(&mut self) {
        fs::remove_dir_all(&self.0).unwrap();
    }
}

#[test]
fn movie_identity_uses_both_windows_and_wraps_without_reading_the_middle() {
    let dir = Workspace::new("identity");
    let path = dir.0.join("video");
    let mut bytes = vec![0u8; 160_000];
    bytes[..8].copy_from_slice(&u64::MAX.to_le_bytes());
    bytes[80000] = 9;
    bytes[159992..].copy_from_slice(&0x1020u64.to_le_bytes());
    fs::write(&path, &bytes).unwrap();
    for workers in [1, 3, 43] {
        assert_eq!(
            movie_hash(&path, 160_000, workers, &AtomicBool::new(false)).unwrap(),
            format!("{:016x}", 160000 + 0x101f)
        );
    }
    fs::write(&path, b"abc").unwrap();
    assert_eq!(
        movie_hash(&path, 3, 4, &AtomicBool::new(false)).unwrap(),
        "sha256:ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
    );
}

#[test]
fn scheduling_respects_explicit_width_and_keeps_results_ordered() {
    let data: Vec<_> = (0..149).collect();
    for workers in [1, 2, 67] {
        let chunks = parallel(&data, workers, |slice| {
            Ok((std::thread::current().id(), slice.to_vec()))
        })
        .unwrap();
        let ids: std::collections::HashSet<_> = chunks.iter().map(|v| v.0).collect();
        assert_eq!(ids.len(), workers);
        assert_eq!(
            chunks.into_iter().flat_map(|v| v.1).collect::<Vec<_>>(),
            data
        );
    }
}

#[test]
fn cancellation_and_io_failure_after_staging_preserve_the_existing_destination() {
    let dir = Workspace::new("publication");
    let destination = dir.0.join("video.en.srt");
    let cancel = AtomicBool::new(false);
    fs::write(&destination, b"original").unwrap();
    let cancelled = publish(
        &destination,
        true,
        || check(&cancel),
        |file| {
            file.write_all(b"changed").unwrap();
            cancel.store(true, Ordering::Release);
            Ok(())
        },
    );
    assert!(cancelled.unwrap_err().contains("cancelled"));
    assert!(publish(
        &destination,
        true,
        || Ok(()),
        |file| {
            file.write_all(b"partial").unwrap();
            Err("interrupted transfer".into())
        }
    )
    .is_err());
    assert!(publish(&destination, false, || Ok(()), |_| Ok(())).is_err());
    assert_eq!(fs::read(destination).unwrap(), b"original");
    assert_eq!(fs::read_dir(&dir.0).unwrap().count(), 1);
}

#[test]
fn subtitle_tags_cannot_escape_the_sidecar_directory() {
    assert_eq!(iso_code("cy-gb"), Ok(*b"cym"));
    assert_eq!(iso_code("id"), Ok(*b"ind"));
    assert!(same_language("is", "ice"));
    assert!(same_language("fr", "fre-ca"));
    assert!(same_language("chi-hant", "zho-hant"));
    assert!(same_language("pt", "por-br"));
    assert!(!same_language("pt-br", "pt-pt"));
    assert!(!same_language("en", "es"));
    assert_eq!(language_tag("ZH_Hant").unwrap(), "zh-hant");
    for invalid in ["en/../fr", "en-", "en--ca", "en.SRT", "de\\fr", "../en"] {
        assert!(language_tag(invalid).is_err(), "{invalid}");
    }
}

#[test]
fn language_tags_follow_the_rfc_5646_subtag_grammar() {
    // RFC 5646 section 2.1: a subtag is one to eight alphanumerics, and the
    // primary language subtag is checked against that same grammar.
    for valid in [
        "e", "en", "eng", "english", "abcdefgh", "12", "zh-hant", "pt-br", "ZH_Hant",
    ] {
        assert_eq!(
            language_tag(valid).unwrap(),
            valid.to_ascii_lowercase().replace('_', "-")
        );
    }
    for invalid in [
        "",
        "abcdefghi",
        "en-",
        "en--ca",
        "en.SRT",
        "de\\fr",
        "../en",
        "en/../fr",
    ] {
        assert!(language_tag(invalid).is_err(), "{invalid}");
    }
}

#[test]
fn malformed_or_empty_subtitles_do_not_count_as_a_download() {
    for invalid in [
        "",
        "unavailable",
        "00:00:00,000 --> 00:00:00,000\ninvalid",
        "1\n00:00:00,000 --> 00:00:01,000\n\n",
        "00:00:00,000 --> 00:00:01,000\n\0",
    ] {
        assert!(parse_cues(invalid.as_bytes(), "srt").is_err());
    }
    let cues = parse_cues(
        b"\xef\xbb\xbfWEBVTT\n\n00:00.042 --> 00:00.780\nhello\n",
        "vtt",
    )
    .unwrap();
    assert_eq!((cues[0].start_ms, cues[0].end_ms), (42, 780));
}

#[test]
fn timed_text_and_preview_show_dialogue_without_formatting_commands() {
    let vtt = "WEBVTT\n\n00:00.010 --> 00:01.800\n<v Ada><i>This &amp; that</i> <00:00.900>3 < 4\n";
    assert_eq!(
        parse_cues(vtt.as_bytes(), "vtt").unwrap()[0].text,
        "This & that 3 < 4"
    );
    let ass = "[Events]\nFormat: Layer, Start, End, Text\nDialogue: 0,0:00:00.10,0:00:01.00,{\\i1}Hello\\Nagain\n";
    assert_eq!(
        parse_cues(ass.as_bytes(), "ass").unwrap()[0].text,
        "Hello\nagain"
    );
    assert_eq!(
        visible_text("<b>One</b><br/>Two &lt;three&gt;"),
        "One\nTwo <three>"
    );
}

#[test]
fn duplicate_keys_and_oversized_record_nesting_are_rejected() {
    use crate::hdr_replay_widgets::parse_record_json;
    assert!(parse_record_json(r#"{"matches":[{"id":"first","id":"last"}]}"#, 3).is_err());
    assert!(parse_record_json(&"[".repeat(50000), 3).is_err());
    assert!(parse_record_json(r#"{"matches":[{"title":"[text]"}]}"#, 3).is_ok());
}
