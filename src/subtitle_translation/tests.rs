use super::dictionary::Entry;
use super::*;

struct Workspace(PathBuf);
impl Workspace {
    fn new(label: &str) -> Self {
        let dir = std::env::temp_dir().join(format!(
            "subtitle-translation-{label}-{}-{:?}",
            std::process::id(),
            std::thread::current().id()
        ));
        fs::create_dir_all(&dir).unwrap();
        Self(dir)
    }
}
impl Drop for Workspace {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn entry(source_language: &str, target_language: &str, source: &str, target: &str) -> Entry {
    Entry {
        source_language: source_language.into(),
        target_language: target_language.into(),
        source: source.into(),
        target: target.into(),
    }
}

fn lexicon(entries: Vec<Entry>) -> engine::Lexicon {
    engine::Lexicon::build(&entries, &[], "en", "fr")
}

#[test]
fn tokenize_keeps_markup_and_splits_words_from_gaps() {
    let tokens = super::engine::tokenize("<i>Hello</i>, world!");
    assert_eq!(
        tokens,
        vec![
            super::engine::Token::Markup("<i>".into()),
            super::engine::Token::Word("Hello".into()),
            super::engine::Token::Markup("</i>".into()),
            super::engine::Token::Gap(", ".into()),
            super::engine::Token::Word("world".into()),
            super::engine::Token::Gap("!".into()),
        ]
    );
}

#[test]
fn tokenize_trims_trailing_apostrophes_into_the_gap() {
    use super::engine::{split_words, Token};
    let mut tokens = Vec::new();
    split_words(&mut tokens, "friends' hello");
    assert_eq!(
        tokens,
        vec![
            Token::Word("friends".into()),
            Token::Gap("' ".into()),
            Token::Word("hello".into()),
        ]
    );
}

#[test]
fn dictionary_substitution_preserves_case_and_markup() {
    let lexicon = lexicon(vec![
        entry("en", "fr", "hello", "bonjour"),
        entry("en", "fr", "friend", "ami"),
        entry("en", "fr", "my", "mon"),
    ]);
    let result = engine::translate_cue("<i>Hello</i> my friend", &lexicon);
    assert_eq!(result.text, "<i>Bonjour</i> mon ami");
    assert!(!result.flagged);
    assert!(result.untranslated.is_empty());

    let result = engine::translate_cue("HELLO", &lexicon);
    assert_eq!(result.text, "BONJOUR");
    assert!(!result.flagged);
}

#[test]
fn phrases_match_before_words_and_never_cross_newlines() {
    let lexicon = lexicon(vec![
        entry("en", "fr", "good", "bon"),
        entry("en", "fr", "night", "nuit"),
        entry("en", "fr", "good night", "bonne nuit"),
        entry("en", "fr", "hello", "bonjour"),
        entry("en", "fr", "friend", "ami"),
    ]);
    let result = engine::translate_cue("Good night", &lexicon);
    assert_eq!(result.text, "Bonne nuit");
    assert!(!result.flagged);

    // The newline gap blocks the phrase, so the words stay separate.
    let result = engine::translate_cue("good\nnight", &lexicon);
    assert_eq!(result.text, "bon\nnuit");
    assert!(!result.flagged);
}

#[test]
fn uncovered_words_are_kept_verbatim_and_flagged() {
    let lexicon = lexicon(vec![entry("en", "fr", "hello", "bonjour")]);
    let result = engine::translate_cue("Hello stranger", &lexicon);
    assert_eq!(result.text, "Bonjour stranger");
    assert!(result.flagged);
    assert_eq!(result.untranslated, vec!["stranger".to_string()]);

    // Digits and markup-only cues are not translatable, so nothing flags.
    let result = engine::translate_cue("<i>42</i>", &lexicon);
    assert_eq!(result.text, "<i>42</i>");
    assert!(!result.flagged);
}

#[test]
fn glossary_overrides_the_dictionary_and_regions_share_a_base_language() {
    let entries = vec![entry("en", "fr", "house", "maison")];
    let glossary = vec![entry("en", "fr", "house", "logis")];
    let map_pair = engine::Lexicon::build(&entries, &glossary, "en", "fr");
    assert_eq!(
        engine::translate_cue("house", &map_pair).text,
        "logis"
    );

    // pt-BR source matches pt entries through the base language.
    let pt = engine::Lexicon::build(
        &[entry("pt", "en", "ola", "hello")],
        &[],
        "pt-BR",
        "en",
    );
    assert_eq!(engine::translate_cue("Ola", &pt).text, "Hello");
}

#[test]
fn language_guess_counts_vocabulary_hits() {
    let entries = vec![
        entry("en", "fr", "hello", "bonjour"),
        entry("fr", "en", "bonjour", "hello"),
        entry("fr", "en", "nuit", "night"),
    ];
    let cues = vec![
        Cue::new(0, 1000, "bonjour la nuit"),
        Cue::new(1000, 2000, "bonjour"),
    ];
    assert_eq!(engine::guess_language(&cues, &entries), "fr");
    assert_eq!(engine::guess_language(&[], &entries), "und");
    let empty: Vec<Entry> = Vec::new();
    assert_eq!(engine::guess_language(&cues, &empty), "und");
}

#[test]
fn base_language_strips_the_region_subtag() {
    assert_eq!(engine::base_language("pt-BR"), "pt");
    assert_eq!(engine::base_language("EN-us"), "en");
}

#[test]
fn ai_markup_drift_detects_dropped_or_reordered_tags() {
    assert!(ai::markup_drift("<i>hello</i>", "bonjour"));
    assert!(ai::markup_drift("<i>a</i> <b>b</b>", "<b>b</b> <i>a</i>"));
    assert!(!ai::markup_drift("<i>hello</i>", "<i>bonjour</i>"));
    assert!(!ai::markup_drift("plain", "plain"));
}

#[test]
fn dictionary_seeds_the_default_location_and_validates_user_files() {
    let dir = Workspace::new("seed");
    let dictionary = dir.0.join("subtitle_translation").join("dictionary.json");
    let glossary = dir.0.join("subtitle_translation").join("glossary.json");
    let loaded = dictionary::load_all(&dictionary, &glossary, true).unwrap();
    assert!(loaded.seeded);
    assert!(loaded.entries.len() > 100);
    assert!(loaded.glossary.is_empty());
    assert!(dictionary.exists());
    assert!(glossary.exists());
    // The built-in vocabulary covers english, french, spanish and german.
    assert_eq!(loaded.language_count(), 4);
    // The built-in vocabulary is mirrored in both directions.
    assert!(loaded
        .entries
        .iter()
        .any(|e| e.source_language == "fr" && e.target_language == "en"));
    let summary = loaded.dictionary_summary();
    assert_eq!(summary["entries"].as_u64().unwrap() as usize, loaded.entries.len());
    assert_eq!(summary["seeded"], json!(true));

    // A second load reads the seeded files instead of reseeding.
    let again = dictionary::load_all(&dictionary, &glossary, true).unwrap();
    assert_eq!(again.entries.len(), loaded.entries.len());

    // A user-specified missing file is a scoped error, never seeded.
    let missing = dir.0.join("mine.json");
    let error = dictionary::load_all(&missing, &glossary, false).unwrap_err();
    assert!(error.contains("Cannot open"));
    assert!(!missing.exists());

    // Corrupt JSON and malformed entries report the file.
    fs::write(&missing, "{ not json").unwrap();
    let error = dictionary::load_all(&missing, &glossary, false).unwrap_err();
    assert!(error.contains("not valid JSON"));
    fs::write(&missing, json!({"entries": [{"source_language": "en"}]}).to_string()).unwrap();
    let error = dictionary::load_all(&missing, &glossary, false).unwrap_err();
    assert!(error.contains("Entry 0"));
}

#[test]
fn saved_settings_validation_rejects_unknown_and_invalid_values() {
    let valid: Map<String, V> = serde_json::from_str(
        r#"{"action":"translate","source_language":"auto","target_language":"fr","method":"dictionary","format":"vtt","resource_mode":"standard","embed":true,"overwrite":false,"workers":4}"#,
    )
    .unwrap();
    validate_defaults(&valid).unwrap();

    let unknown: Map<String, V> = serde_json::from_str(r#"{"colour":"red"}"#).unwrap();
    assert!(validate_defaults(&unknown).unwrap_err().contains("Unknown"));
    let bad_method: Map<String, V> = serde_json::from_str(r#"{"method":"magic"}"#).unwrap();
    assert!(validate_defaults(&bad_method).unwrap_err().contains("dictionary, ai"));
    let bad_workers: Map<String, V> = serde_json::from_str(r#"{"workers":"four"}"#).unwrap();
    assert!(validate_defaults(&bad_workers).unwrap_err().contains("integer"));

    let numeric_track: Map<String, V> = serde_json::from_str(r#"{"track":0}"#).unwrap();
    validate_defaults(&numeric_track).unwrap();
    let language_track: Map<String, V> = serde_json::from_str(r#"{"track":"fra"}"#).unwrap();
    validate_defaults(&language_track).unwrap();
    let bad_track: Map<String, V> = serde_json::from_str(r#"{"track":true}"#).unwrap();
    assert!(validate_defaults(&bad_track).unwrap_err().contains("language code"));
    let empty_dictionary: Map<String, V> = serde_json::from_str(r#"{"dictionary_path":""}"#).unwrap();
    validate_defaults(&empty_dictionary).unwrap();
    let bad_output: Map<String, V> = serde_json::from_str(r#"{"output":7}"#).unwrap();
    assert!(validate_defaults(&bad_output).unwrap_err().contains("path"));
}

fn request_json(_dir: &Workspace, source: &Path, extra: &str) -> V {
    let mut value = json!({
        "action": "translate",
        "source": source.display().to_string(),
        "target_language": "fr",
        "source_language": "en",
    });
    if !extra.is_empty() {
        let patch: V = serde_json::from_str(extra).unwrap();
        let object = value.as_object_mut().unwrap();
        for (key, item) in patch.as_object().unwrap() {
            object.insert(key.clone(), item.clone());
        }
    }
    value
}

#[test]
fn request_validation_scopes_every_bad_choice() {
    let dir = Workspace::new("request");
    let source = dir.0.join("movie.srt");
    fs::write(&source, "1\n00:00:01,000 --> 00:00:02,000\nHello\n").unwrap();

    let missing = request_json(&dir, &dir.0.join("absent.srt"), "");
    assert!(parse_request(&missing).unwrap_err().contains("Cannot open"));

    let bad_action = request_json(&dir, &source, r#"{"action":"guess"}"#);
    assert!(parse_request(&bad_action).unwrap_err().contains("inspect or translate"));
    let bad_method = request_json(&dir, &source, r#"{"method":"magic"}"#);
    assert!(parse_request(&bad_method).unwrap_err().contains("dictionary or ai"));
    let bad_format = request_json(&dir, &source, r#"{"format":"ass"}"#);
    assert!(parse_request(&bad_format).unwrap_err().contains("srt or vtt"));
    let bad_mode = request_json(&dir, &source, r#"{"resource_mode":"turbo"}"#);
    assert!(parse_request(&bad_mode).unwrap_err().contains("resource_mode"));
    let same_language = request_json(&dir, &source, r#"{"target_language":"en"}"#);
    assert!(parse_request(&same_language).unwrap_err().contains("same"));
    let bad_tag = request_json(&dir, &source, r#"{"target_language":"english!"}"#);
    assert!(parse_request(&bad_tag).unwrap_err().contains("RFC 5646"));
    let embed_file = request_json(&dir, &source, r#"{"embed":true}"#);
    assert!(parse_request(&embed_file).unwrap_err().contains("MP4"));
    let bad_workers = request_json(&dir, &source, r#"{"workers":"four"}"#);
    assert!(parse_request(&bad_workers).unwrap_err().contains("integer"));
    let bad_embed = request_json(&dir, &source, r#"{"embed":"yes"}"#);
    assert!(parse_request(&bad_embed).unwrap_err().contains("true or false"));
    let bad_track = request_json(&dir, &source, r#"{"track":true}"#);
    assert!(parse_request(&bad_track).unwrap_err().contains("language code"));

    let valid = request_json(&dir, &source, "");
    let ok = parse_request(&valid).unwrap();
    assert_eq!(ok.action, "translate");
    assert_eq!(ok.method, "dictionary");

    let numeric_track = request_json(&dir, &source, r#"{"track":0}"#);
    let ok = parse_request(&numeric_track).unwrap();
    assert_eq!(ok.track.as_deref(), Some("0"));
    let language_track = request_json(&dir, &source, r#"{"track":"fra"}"#);
    let ok = parse_request(&language_track).unwrap();
    assert_eq!(ok.track.as_deref(), Some("fra"));
}

#[test]
fn operation_translates_a_sidecar_end_to_end_and_flags_gaps() {
    let dir = Workspace::new("operation");
    let source = dir.0.join("movie.srt");
    fs::write(
        &source,
        "1\n00:00:01,000 --> 00:00:02,000\nHello my friend\n\n2\n00:00:03,000 --> 00:00:04,000\n<i>Good night</i>\n\n3\n00:00:05,000 --> 00:00:06,000\nHello stranger\n",
    )
    .unwrap();
    let dictionary = dir.0.join("dictionary.json");
    let glossary = dir.0.join("glossary.json");
    fs::write(
        &dictionary,
        json!({"version": 1, "entries": [
            {"source_language": "en", "target_language": "fr", "source": "hello", "target": "bonjour"},
            {"source_language": "en", "target_language": "fr", "source": "my", "target": "mon"},
            {"source_language": "en", "target_language": "fr", "source": "friend", "target": "ami"},
            {"source_language": "en", "target_language": "fr", "source": "good night", "target": "bonne nuit"},
        ]})
        .to_string(),
    )
    .unwrap();
    fs::write(&glossary, json!({"version": 1, "entries": []}).to_string()).unwrap();

    let request = json!({
        "action": "translate",
        "source": source.display().to_string(),
        "source_language": "en",
        "target_language": "fr",
        "dictionary_path": dictionary.display().to_string(),
        "glossary_path": glossary.display().to_string(),
    });
    let result = operation(&request, &AtomicBool::new(false)).unwrap();
    assert_eq!(result["cues"], json!(3));
    assert_eq!(result["translated"], json!(2));
    assert_eq!(result["flagged"], json!(1));
    let flags = result["flagged_segments"].as_array().unwrap();
    assert_eq!(flags.len(), 1);
    assert_eq!(flags[0]["index"], json!(2));
    assert_eq!(flags[0]["untranslated"], json!(["stranger"]));

    let output = Path::new(result["output"].as_str().unwrap());
    assert_eq!(
        output.file_name().unwrap().to_str().unwrap(),
        "movie.fr.srt"
    );
    let text = fs::read_to_string(output).unwrap();
    assert!(text.contains("Bonjour mon ami"));
    assert!(text.contains("<i>Bonne nuit</i>"));
    assert!(text.contains("Bonjour stranger"));
    // Timing lines survive untouched.
    assert!(text.contains("00:00:01,000 --> 00:00:02,000"));
    // The source is never modified.
    assert!(fs::read_to_string(&source).unwrap().contains("Hello my friend"));

    // The default output name already exists: refusing without overwrite
    // is the scoped failure, and overwrite replaces it.
    let again = operation(&request, &AtomicBool::new(false)).unwrap_err();
    assert!(again.contains("Cannot save"));
    let mut replace = request.clone();
    replace["overwrite"] = json!(true);
    operation(&replace, &AtomicBool::new(false)).unwrap();
}

#[test]
fn operation_inspect_reports_tracks_language_and_vocabulary() {
    let dir = Workspace::new("inspect");
    let source = dir.0.join("movie.srt");
    fs::write(
        &source,
        "1\n00:00:01,000 --> 00:00:02,000\nbonjour la nuit\n",
    )
    .unwrap();
    let dictionary = dir.0.join("dictionary.json");
    let glossary = dir.0.join("glossary.json");
    dictionary::load_all(&dictionary, &glossary, true).unwrap();

    let request = json!({
        "action": "inspect",
        "source": source.display().to_string(),
        "dictionary_path": dictionary.display().to_string(),
        "glossary_path": glossary.display().to_string(),
    });
    let result = operation(&request, &AtomicBool::new(false)).unwrap();
    assert_eq!(result["action"], json!("inspect"));
    assert_eq!(result["kind"], json!("file"));
    assert_eq!(result["cues"], json!(1));
    assert_eq!(result["language_guess"], json!("fr"));
    assert!(result["message"].as_str().unwrap().contains("cue(s)"));
    assert_eq!(result["dictionary"]["entries"].as_u64().unwrap() > 0, true);
}

#[test]
fn auto_source_language_uses_the_dictionary_and_errors_when_unknown() {
    let dir = Workspace::new("autolang");
    let source = dir.0.join("movie.srt");
    fs::write(
        &source,
        "1\n00:00:01,000 --> 00:00:02,000\nbonjour mon ami\n",
    )
    .unwrap();
    let dictionary = dir.0.join("dictionary.json");
    let glossary = dir.0.join("glossary.json");
    fs::write(
        &dictionary,
        json!({"version": 1, "entries": [
            {"source_language": "fr", "target_language": "en", "source": "bonjour", "target": "hello"},
            {"source_language": "fr", "target_language": "en", "source": "mon", "target": "my"},
            {"source_language": "fr", "target_language": "en", "source": "ami", "target": "friend"},
        ]})
        .to_string(),
    )
    .unwrap();
    fs::write(&glossary, json!({"version": 1, "entries": []}).to_string()).unwrap();

    let request = json!({
        "action": "translate",
        "source": source.display().to_string(),
        "target_language": "en",
        "dictionary_path": dictionary.display().to_string(),
        "glossary_path": glossary.display().to_string(),
    });
    let result = operation(&request, &AtomicBool::new(false)).unwrap();
    assert_eq!(result["source_language"], json!("fr"));
    assert_eq!(result["target_language"], json!("en"));
    let text = fs::read_to_string(Path::new(result["output"].as_str().unwrap())).unwrap();
    assert!(text.contains("hello my friend"));

    // Text outside every vocabulary cannot be guessed.
    let other = dir.0.join("alien.srt");
    fs::write(&other, "1\n00:00:01,000 --> 00:00:02,000\nzzz qqq\n").unwrap();
    let request = json!({
        "action": "translate",
        "source": other.display().to_string(),
        "target_language": "en",
        "dictionary_path": dictionary.display().to_string(),
        "glossary_path": glossary.display().to_string(),
    });
    let error = operation(&request, &AtomicBool::new(false)).unwrap_err();
    assert!(error.contains("Could not detect"));
}

#[test]
fn parallel_map_keeps_order_honours_width_and_cancellation() {
    let data: Vec<usize> = (0..23).collect();
    for workers in [1, 2, 64] {
        let results = parallel_map(data.len(), workers, &AtomicBool::new(false), |index| {
            Ok(data[index] * 2)
        })
        .unwrap();
        assert_eq!(results, data.iter().map(|value| value * 2).collect::<Vec<_>>());
    }
    let cancel = AtomicBool::new(true);
    let error = parallel_map(8, 4, &cancel, |index| Ok(index)).unwrap_err();
    assert!(error.contains("cancelled"));
}

#[test]
fn destination_defaults_and_refuses_to_replace_the_source() {
    let dir = Workspace::new("destination");
    let source = dir.0.join("movie.srt");
    fs::write(&source, b"1\n").unwrap();
    let request = Request {
        action: "translate",
        source: &source,
        track: None,
        source_language: "en",
        target_language: "fr",
        method: "dictionary",
        dictionary_path: None,
        glossary_path: None,
        format: "vtt",
        output: None,
        embed: false,
        overwrite: false,
        workers: 0,
        resource_mode: "auto",
    };
    let output = destination(&request, "fr").unwrap();
    assert_eq!(output.file_name().unwrap().to_str().unwrap(), "movie.fr.vtt");

    let mut same = request;
    same.output = Some(&source);
    let error = destination(&same, "fr").unwrap_err();
    assert!(error.contains("overwrite the source"));
}

#[test]
fn operations_widget_declares_subtitle_translation_and_valid_digest() {
    let raw = include_str!("../../design/widgets/widget.disc-library.operations.dzv3");
    let doc: V = serde_json::from_str(raw).expect("operations widget JSON");
    let declared = doc["content_digest"].as_str().expect("content_digest");
    let mut canonical = doc.clone();
    canonical.as_object_mut().unwrap().remove("content_digest");
    let computed = format!(
        "sha256:{}",
        crate::hdr_replay_widgets::sha256_hex(
            serde_json::to_string(&canonical).unwrap().as_bytes()
        )
    );
    assert_eq!(declared, computed, "operations widget content_digest mismatch");

    let control = &doc["controls"]["subtitle_translation"];
    assert_eq!(control["label"], "Subtitle translation");
    let actions: Vec<&str> = control["actions"]
        .as_array()
        .expect("actions array")
        .iter()
        .filter_map(V::as_str)
        .collect();
    assert_eq!(actions, ACTIONS);
    let fields: Vec<&str> = control["fields"]
        .as_array()
        .expect("fields array")
        .iter()
        .filter_map(V::as_str)
        .collect();
    for spec in [
        "source:path",
        "track:uint",
        "source_language:text",
        "target_language:text",
        "method:choice:dictionary|ai",
        "dictionary_path:path",
        "glossary_path:path",
        "format:choice:srt|vtt",
        "output:path",
        "embed:bool",
        "overwrite:bool",
        "workers:uint",
        "resource_mode:choice:auto|standard|performance|yolo",
    ] {
        assert!(fields.contains(&spec), "missing field {spec}");
    }
}