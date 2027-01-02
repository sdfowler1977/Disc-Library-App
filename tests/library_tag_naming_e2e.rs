//! The library tag naming rules end to end: the catalog, the saved rule
//! set, the preview, the retroactive rename, the presets, the settings
//! registry, the served tool and the operations widget.

#[path = "support/movie_rpc.rs"]
mod rpc;

use serde_json::{json, Value};
use std::{
    fs,
    path::{Path, PathBuf},
    process::Command,
};

const NAME: &str = "library_tag_naming";
const CLI: &str = "--library-tag-naming";

struct Library {
    data: PathBuf,
    root: PathBuf,
}

impl Library {
    fn new(test: &str) -> Self {
        let data =
            std::env::temp_dir().join(format!("library-naming-{test}-{}", std::process::id()));
        let root = data.join("media");
        fs::create_dir_all(&root).unwrap();
        Self { data, root }
    }

    fn command(&self) -> Command {
        let mut cmd = Command::new(env!("CARGO_BIN_EXE_disc-library"));
        cmd.env("DISC_LIBRARY_DATA", &self.data);
        cmd
    }

    /// Run an action that is expected to succeed and return the document.
    fn action(&self, action: &str, mut request: Value) -> Value {
        let object = request.as_object_mut().expect("an object request");
        object.insert("action".to_owned(), json!(action));
        // The three actions that only read the saved state do not take a folder.
        if matches!(action, "list" | "presets" | "reset") {
            object.remove("root");
        } else {
            object.insert("root".to_owned(), json!(self.root));
        }
        let out = self
            .command()
            .args([CLI, &request.to_string()])
            .output()
            .unwrap();
        assert!(
            out.status.success(),
            "{request}: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        serde_json::from_slice(&out.stdout).unwrap()
    }

    /// Run a request that is expected to be refused.
    fn refusal(&self, mut request: Value) -> String {
        let object = request.as_object_mut().expect("an object request");
        let action = object
            .get("action")
            .and_then(Value::as_str)
            .unwrap_or_default()
            .to_owned();
        if !matches!(action.as_str(), "list" | "presets" | "reset") {
            object.insert("root".to_owned(), json!(self.root));
        }
        let out = self
            .command()
            .args([CLI, &request.to_string()])
            .output()
            .unwrap();
        assert!(
            !out.status.success(),
            "{request}: {}",
            String::from_utf8_lossy(&out.stdout)
        );
        let stderr = String::from_utf8_lossy(&out.stderr).to_string();
        assert!(!stderr.is_empty(), "{request} was refused without a reason");
        stderr
    }

    /// Write a media file the tagger can read the name of.
    fn media(&self, relative: &str) -> PathBuf {
        let path = self.root.join(relative);
        fs::create_dir_all(path.parent().unwrap()).unwrap();
        fs::write(&path, b"media").unwrap();
        path
    }

    /// The names under the library folder, sorted and relative.
    fn names(&self) -> Vec<String> {
        fn walk(root: &Path, folder: &Path, out: &mut Vec<String>) {
            let mut entries: Vec<_> = fs::read_dir(folder).unwrap().map(|e| e.unwrap()).collect();
            entries.sort_by_key(|entry| entry.path());
            for entry in entries {
                let path = entry.path();
                if path.is_dir() {
                    walk(root, &path, out);
                } else {
                    out.push(
                        path.strip_prefix(root)
                            .unwrap()
                            .components()
                            .map(|part| part.as_os_str().to_string_lossy())
                            .collect::<Vec<_>>()
                            .join("/"),
                    );
                }
            }
        }
        let mut out = Vec::new();
        walk(&self.root, &self.root, &mut out);
        out
    }
}

impl Drop for Library {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.data);
    }
}

#[test]
fn the_catalog_names_the_rules_and_the_media_they_cover() {
    let library = Library::new("catalog");
    let catalog = library.action("list", json!({}));
    let rules = catalog["rules"].as_array().expect("the rule list");
    assert!(!rules.is_empty());
    assert_eq!(catalog["count"], rules.len());

    // Every rule has a name, a description, a scope and templates.
    let mut ids: Vec<&str> = Vec::new();
    for rule in rules {
        let id = rule["id"].as_str().expect("a rule id");
        assert!(!id.is_empty());
        assert!(!rule["name"].as_str().unwrap().is_empty());
        assert!(!rule["description"].as_str().unwrap().is_empty());
        assert!(rule["scope"].is_string());
        assert!(rule["template"].is_string());
        ids.push(id);
    }
    let mut sorted = ids.clone();
    sorted.sort_unstable();
    sorted.dedup();
    assert_eq!(sorted.len(), ids.len(), "two rules share a name");

    // The catalog covers the three kinds of media the library holds.
    let scopes: Vec<&str> = rules
        .iter()
        .map(|rule| rule["scope"].as_str().unwrap())
        .collect();
    for scope in ["movie", "series", "music", "any"] {
        assert!(scopes.contains(&scope), "no rule covers {scope}");
    }

    // The rules that move a file into a folder of its own say which one.
    let folders: Vec<&str> = rules
        .iter()
        .filter_map(|rule| rule["folder_template"].as_str())
        .collect();
    assert!(!folders.is_empty(), "no rule states a folder");
    for folder in &folders {
        assert!(!folder.is_empty(), "an empty folder template");
        assert!(
            !folder.starts_with('/') && !folder.contains(".."),
            "a folder template may not reach out of the library: {folder}"
        );
    }
}

#[test]
fn a_preview_names_the_files_and_changes_nothing() {
    let library = Library::new("preview");
    library.media("Movies/Alien BluRay (1979).mkv");
    library.media("Series/Breaking Bad - S01E02.mkv");
    let before = library.names();

    let preview = library.action(
        "preview",
        json!({"rules":["movie_title_year_dash","series_show_season_episode"]}),
    );
    assert_eq!(preview["files"], 2, "{preview}");
    assert_eq!(preview["renamed"], 1, "{preview}");
    assert_eq!(preview["skipped"], 0);
    assert_eq!(preview["failed"], 0);
    let plans = preview["plans"].as_array().unwrap();
    assert_eq!(plans[0]["rule"], "movie_title_year_dash");
    assert_eq!(plans[0]["kind"], "movie");
    assert!(Path::new(plans[0]["destination"].as_str().unwrap())
        .ends_with(Path::new("Movies").join("Alien BluRay - 1979.mkv")));
    assert_eq!(plans[1]["rule"], "series_show_season_episode");
    assert_eq!(plans[1]["state"], "unchanged");

    // The preview reads the library and leaves every file where it was.
    assert_eq!(library.names(), before);
}

#[test]
fn a_set_that_keeps_the_folders_leaves_the_layout_alone() {
    let library = Library::new("folders");
    library.media("Movies/Alien BluRay (1979).mkv");
    library.media("Series/Breaking Bad - S01E02.mkv");

    let applied = library.action(
        "apply",
        json!({"rules":["movie_title_year_dash","series_show_season_episode"],"folders":"keep"}),
    );
    assert_eq!(applied["renamed"], 1, "{applied}");
    let names = library.names();
    assert!(
        names.contains(&"Movies/Alien BluRay - 1979.mkv".to_string()),
        "{names:?}"
    );
    assert!(
        names.contains(&"Series/Breaking Bad - S01E02.mkv".to_string()),
        "{names:?}"
    );

    // A set that states its own folders moves the files into them, and the
    // folder of the rule replaces the folder the file was found in.
    let moved = library.action(
        "apply",
        json!({"rules":["movie_title_year_dash"],"folders":"rule"}),
    );
    assert_eq!(moved["renamed"], 1, "{moved}");
    let names = library.names();
    assert!(
        names.contains(&"Alien BluRay (1979)/Alien BluRay - 1979.mkv".to_string()),
        "{names:?}"
    );
    assert!(
        !names.contains(&"Movies/Alien BluRay - 1979.mkv".to_string()),
        "{names:?}"
    );
}

#[test]
fn a_rename_never_overwrites_and_honours_the_collision_policy() {
    // The rename policy gives the file that cannot be named a numbered name.
    let renaming = Library::new("collision-rename");
    renaming.media("Alien (1979).mkv");
    renaming.media("Alien - 1979.mkv");
    let preview = renaming.action(
        "preview",
        json!({"rules":["movie_title_year_dash"],"collision":"rename"}),
    );
    let renamed = renaming.action(
        "apply",
        json!({"rules":["movie_title_year_dash"],"collision":"rename"}),
    );
    assert_eq!(preview["plans"], renamed["plans"]);
    assert_eq!(renamed["renamed"], 1, "{renamed}");
    assert_eq!(renamed["skipped"], 0, "{renamed}");
    assert_eq!(renamed["failed"], 0, "{renamed}");
    let names = renaming.names();
    assert!(names.contains(&"Alien - 1979.mkv".to_string()), "{names:?}");
    assert!(
        names.contains(&"Alien - 1979 (1).mkv".to_string()),
        "{names:?}"
    );

    // The skip policy leaves the file that cannot be named alone.
    let skipping = Library::new("collision-skip");
    skipping.media("Alien (1979).mkv");
    skipping.media("Alien - 1979.mkv");
    let preview = skipping.action(
        "preview",
        json!({"rules":["movie_title_year_dash"],"collision":"skip"}),
    );
    let skipped = skipping.action(
        "apply",
        json!({"rules":["movie_title_year_dash"],"collision":"skip"}),
    );
    assert_eq!(preview["plans"], skipped["plans"]);
    assert_eq!(preview["skipped"], 1);
    assert_eq!(skipped["skipped"], 1, "{skipped}");
    assert_eq!(skipped["renamed"], 0, "{skipped}");
    let names = skipping.names();
    assert!(names.contains(&"Alien (1979).mkv".to_string()), "{names:?}");
    assert!(names.contains(&"Alien - 1979.mkv".to_string()), "{names:?}");

    // The fail policy refuses the request rather than losing a file.
    let failing = Library::new("collision-fail");
    failing.media("Alien (1979).mkv");
    failing.media("Alien - 1979.mkv");
    let preview = failing
        .refusal(json!({"action":"preview","rules":["movie_title_year_dash"],"collision":"fail"}));
    assert!(preview.contains("already exists"), "{preview}");
    let stderr = failing.refusal(json!({
        "action":"apply",
        "rules":["movie_title_year_dash"],
        "collision":"fail"
    }));
    assert!(stderr.contains("already exists"), "{stderr}");
    let names = failing.names();
    assert!(names.contains(&"Alien (1979).mkv".to_string()), "{names:?}");
    assert!(names.contains(&"Alien - 1979.mkv".to_string()), "{names:?}");
}

#[test]
fn a_name_may_never_reach_out_of_the_library_folder() {
    let library = Library::new("boundary");
    library.media("Alien (1979).mkv");
    let outside = library.data.join("outside");
    fs::create_dir_all(&outside).unwrap();
    fs::write(outside.join("Secret.mkv"), b"media").unwrap();

    for folder_template in ["../outside", "/tmp", "../.."] {
        let stderr = library.refusal(json!({
            "action":"preview",
            "root":library.root,
            "folders":"rule",
            "folder_template":folder_template,
            "rules":["movie_title_year"]
        }));
        assert!(
            stderr.contains("escapes the root") || stderr.contains("is absolute"),
            "{stderr}"
        );
    }
    // Nothing reached outside, and the file inside is untouched.
    assert_eq!(library.names(), vec!["Alien (1979).mkv".to_string()]);
    assert!(outside.join("Secret.mkv").exists());
}

#[test]
fn the_saved_rule_set_survives_the_next_request() {
    let library = Library::new("saved");
    library.media("Alien (1979).mkv");

    let configured = library.action(
        "configure",
        json!({
            "rules":["movie_title_year_dash"],
            "folders":"keep",
            "collision":"skip",
            "case":"upper",
            "separator":" - ",
            "recursive":true,
            "workers":2
        }),
    );
    assert_eq!(configured["config"]["case"], "upper", "{configured}");
    assert_eq!(configured["config"]["collision"], "skip", "{configured}");
    assert_eq!(configured["config"]["workers"], 2, "{configured}");

    // The next request reads the saved set without being told again.
    let preview = library.action("preview", json!({}));
    assert_eq!(preview["config"]["case"], "upper", "{preview}");
    assert_eq!(preview["config"]["collision"], "skip", "{preview}");
    assert_eq!(preview["config"]["rules"][0], "movie_title_year_dash");
    assert_eq!(preview["workers_used"], 2, "{preview}");

    // The reset clears it again.
    let reset = library.action("reset", json!({}));
    assert_eq!(reset["config"]["case"], "as_is", "{reset}");
    assert_eq!(reset["config"]["rules"].as_array().unwrap().len(), 0);
    let after = library.action("preview", json!({"rules":["movie_title_year_dash"]}));
    assert_eq!(after["config"]["case"], "as_is", "{after}");
    assert_eq!(after["config"]["rules"][0], "movie_title_year_dash");

    // A rule set that names no rule is refused rather than guessed at.
    library.refusal(json!({"action":"preview"}));
}

#[test]
fn the_presets_are_saved_named_and_loaded() {
    let library = Library::new("presets");
    library.media("Alien (1979).mkv");

    let saved = library.action(
        "save_preset",
        json!({"preset":"Movies","rules":["movie_title_year_dash"],"case":"upper"}),
    );
    assert_eq!(saved["preset"], "Movies", "{saved}");
    let presets = library.action("presets", json!({}));
    let names: Vec<&str> = presets["presets"]
        .as_array()
        .unwrap()
        .iter()
        .map(|preset| preset["name"].as_str().unwrap())
        .collect();
    assert!(names.contains(&"Movies"), "{names:?}");

    // Loading a preset makes it the set that the next request uses.
    library.action("configure", json!({"rules":[]}));
    let loaded = library.action("load_preset", json!({"preset":"Movies"}));
    assert_eq!(loaded["config"]["case"], "upper", "{loaded}");
    let preview = library.action("preview", json!({}));
    assert_eq!(preview["config"]["case"], "upper", "{preview}");

    // Deleting it takes it away again.
    let deleted = library.action("delete_preset", json!({"preset":"Movies"}));
    assert_eq!(deleted["presets"].as_array().unwrap().len(), 0, "{deleted}");
    library.refusal(json!({"action":"load_preset","preset":"Movies"}));
}

#[test]
fn long_preset_names_save_list_load_and_delete_without_length_cap() {
    let library = Library::new("long-preset");
    library.media("Alien (1979).mkv");

    let long_name = "archival-movie-and-series-naming-preset-with-descriptive-label-exceeding-sixty-four-characters-for-full-library-organization";

    let saved = library.action(
        "save_preset",
        json!({
            "preset": long_name,
            "rules": ["movie_title_year_dash"],
            "case": "title"
        }),
    );
    assert_eq!(saved["preset"], long_name, "{saved}");

    let presets = library.action("presets", json!({}));
    let names: Vec<&str> = presets["presets"]
        .as_array()
        .unwrap()
        .iter()
        .map(|preset| preset["name"].as_str().unwrap())
        .collect();
    assert!(names.contains(&long_name), "{names:?}");

    library.action("configure", json!({"rules": []}));
    let loaded = library.action("load_preset", json!({"preset": long_name}));
    assert_eq!(loaded["preset"], long_name, "{loaded}");
    assert_eq!(loaded["config"]["case"], "title", "{loaded}");

    let preview = library.action("preview", json!({}));
    assert_eq!(preview["config"]["case"], "title", "{preview}");

    let deleted = library.action("delete_preset", json!({"preset": long_name}));
    assert_eq!(deleted["presets"].as_array().unwrap().len(), 0, "{deleted}");

    // Blank names and names carrying path separators remain refused.
    library
        .refusal(json!({"action":"save_preset","preset":"   ","rules":["movie_title_year_dash"]}));
    library.refusal(
        json!({"action":"save_preset","preset":"bad/name","rules":["movie_title_year_dash"]}),
    );
}

#[test]
fn real_audio_media_survives_preview_and_apply_byte_for_byte() {
    use disc_library::audio_track_splitter::{
        audio_codecs::{flac, PcmTrack},
        stream,
    };

    let library = Library::new("real-material");
    let rate = 8000u32;
    let samples: Vec<f32> = (0..rate)
        .map(|frame| {
            let t = frame as f32 / rate as f32;
            (std::f32::consts::TAU * 440.0 * t).sin() * 0.5
        })
        .collect();
    let mut track = PcmTrack::new(rate, 1, samples);
    track.bit_depth = 16;

    let flac_bytes = flac::encode_flac_with_comments(
        &track,
        &[
            ("TITLE".into(), "Overdrive".into()),
            ("ARTIST".into(), "Ensemble".into()),
            ("ALBUM".into(), "Signals".into()),
            ("TRACKNUMBER".into(), "03/10".into()),
        ],
    )
    .unwrap();
    let wav_bytes = stream::write_wav(&track).unwrap();

    let flac_src = library
        .root
        .join("Incoming/Other - Wrong - 08 Mistake.flac");
    let wav_src = library
        .root
        .join("Incoming/Ensemble - Signals - 04 Echoes.wav");
    fs::create_dir_all(flac_src.parent().unwrap()).unwrap();
    fs::write(&flac_src, &flac_bytes).unwrap();
    fs::write(&wav_src, &wav_bytes).unwrap();

    let preset =
        "real-media-music-organization-preset-with-a-name-longer-than-sixty-four-characters";
    library.action(
        "save_preset",
        json!({
            "preset": preset,
            "rules": ["music_artist_album_track_title_underscore"],
            "folders": "rule",
            "collision": "rename",
            "workers": 0
        }),
    );
    library.action("load_preset", json!({"preset": preset}));

    let preview = library.action("preview", json!({}));
    assert_eq!(preview["files"], 2, "{preview}");
    assert_eq!(preview["renamed"], 2, "{preview}");
    assert!(flac_src.exists() && wav_src.exists());

    let applied = library.action("apply", json!({}));
    assert_eq!(applied["renamed"], 2, "{applied}");
    assert_eq!(applied["failed"], 0, "{applied}");

    let flac_dst = library
        .root
        .join("Ensemble/Signals/Ensemble_Signals_03_Overdrive.flac");
    let wav_dst = library
        .root
        .join("Ensemble/Signals/Ensemble_Signals_04_Echoes.wav");
    assert!(
        flac_dst.exists(),
        "renamed FLAC missing: {:?}",
        library.names()
    );
    assert!(
        wav_dst.exists(),
        "renamed WAV missing: {:?}",
        library.names()
    );

    let flac_after = fs::read(&flac_dst).unwrap();
    let wav_after = fs::read(&wav_dst).unwrap();
    assert_eq!(flac_after, flac_bytes);
    assert_eq!(wav_after, wav_bytes);

    let decoded_flac = stream::decode_input(
        stream::detect_format(&flac_after).unwrap(),
        &flac_after,
        &flac_dst,
    )
    .unwrap();
    assert_eq!(decoded_flac.frames() as u32, rate);

    let decoded_wav = stream::decode_input(
        stream::detect_format(&wav_after).unwrap(),
        &wav_after,
        &wav_dst,
    )
    .unwrap();
    assert_eq!(decoded_wav.frames() as u32, rate);
}

#[test]
fn the_worker_count_is_honoured_and_the_cores_are_used_by_default() {
    let library = Library::new("workers");
    library.media("Alien (1979).mkv");

    let explicit = library.action(
        "preview",
        json!({"rules":["movie_title_year_dash"],"workers":3}),
    );
    assert_eq!(explicit["workers_used"], 3, "{explicit}");

    let automatic = library.action(
        "preview",
        json!({"rules":["movie_title_year_dash"],"workers":0}),
    );
    assert_eq!(
        automatic["workers_used"],
        std::thread::available_parallelism().unwrap().get()
    );
}

#[test]
fn a_request_that_names_nothing_well_is_refused() {
    let library = Library::new("refusals");
    library.media("Alien (1979).mkv");
    for request in [
        json!({"action":"preview","rules":["no_such_rule"]}),
        json!({"action":"preview","case":"sideways"}),
        json!({"action":"preview","folders":"flatten"}),
        json!({"action":"preview","collision":"overwrite"}),
        json!({"action":"preview","template":"{studio}"}),
        json!({"action":"preview","workers":-1}),
        json!({"action":"no_such_action"}),
    ] {
        library.refusal(request);
    }
    // The library is untouched by every refusal.
    assert_eq!(library.names(), vec!["Alien (1979).mkv".to_string()]);
}

#[test]
fn the_served_tool_carries_the_same_actions_and_refusals() {
    let library = Library::new("served");
    library.media("Movies/Alien BluRay (1979).mkv");
    rpc::enable_mcp_settings(&library.data);
    let (_server, port, key) = rpc::start_serve(&library.data);

    let tools = rpc::rpc_call(port, &key, "tools/list", json!({}));
    let tool = tools["tools"]
        .as_array()
        .unwrap()
        .iter()
        .find(|tool| tool["name"] == NAME)
        .expect("the served tool");
    let schema = &tool["inputSchema"];
    assert_eq!(
        schema["properties"]["action"]["enum"]
            .as_array()
            .unwrap()
            .iter()
            .map(|value| value.as_str().unwrap())
            .collect::<Vec<_>>(),
        vec![
            "list",
            "configure",
            "preview",
            "apply",
            "presets",
            "save_preset",
            "load_preset",
            "delete_preset",
            "reset"
        ]
    );
    assert_eq!(
        schema["properties"]["collision"]["enum"],
        json!(["rename", "skip", "fail"])
    );
    // The rule list takes an array or the text the interface field holds.
    let rules = &schema["properties"]["rules"]["type"];
    assert!(rules.as_array().unwrap().contains(&json!("array")));
    assert!(rules.as_array().unwrap().contains(&json!("string")));

    let call = |input: Value| rpc::tool_call(port, &key, NAME, input);
    let listed = call(json!({"action":"list"}));
    assert_eq!(listed["rules"], library.action("list", json!({}))["rules"]);
    let configured = call(json!({
        "action":"configure",
        "rules":["movie_title_year_dash"],
        "case":"upper"
    }));
    assert_eq!(configured["config"]["case"], "upper", "{configured}");

    // The saved set reaches the served requests too.
    let preview = call(json!({"action":"preview","root":library.root}));
    assert_eq!(preview["config"]["case"], "upper", "{preview}");
    assert_eq!(preview["files"], 1, "{preview}");

    // A refusal comes back as an error and changes nothing.
    let response = rpc::rpc_reply(
        port,
        &key,
        "tools/call",
        json!({"name":NAME,"arguments":{"action":"preview","rules":["no_such_rule"]}}),
    );
    assert!(
        response.get("error").is_some() || response["result"]["isError"] == true,
        "{response}"
    );
    assert_eq!(
        library.names(),
        vec!["Movies/Alien BluRay (1979).mkv".to_string()]
    );
}

#[test]
fn the_operations_widget_declares_the_control_and_keeps_its_digest() {
    use sha2::Digest;

    let raw = fs::read_to_string(
        Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("design/widgets/widget.disc-library.operations.dzv3"),
    )
    .expect("operations widget is available");
    let mut document: Value = serde_json::from_str(&raw).expect("operations widget parses");
    let control = document["controls"]["library_tag_naming"]
        .as_object()
        .expect("the library tag naming control");
    assert_eq!(control["label"], "Library tag naming rules");
    assert_eq!(
        control["actions"].as_array().unwrap().len(),
        9,
        "every action is declared"
    );
    let fields: Vec<&str> = control["fields"]
        .as_array()
        .unwrap()
        .iter()
        .map(|field| field.as_str().unwrap())
        .collect();
    for field in [
        "root:path",
        "rules:text",
        "folders:choice:keep|rule",
        "collision:choice:rename|skip|fail",
        "case:choice:as_is|lower|upper|title",
        "separator:text",
        "recursive:bool",
        "workers:uint",
        "template:text",
        "folder_template:text",
        "preset:text",
    ] {
        assert!(fields.contains(&field), "missing field {field}");
    }

    let declared = document["content_digest"]
        .as_str()
        .expect("widget digest is present")
        .to_owned();
    document.as_object_mut().unwrap().remove("content_digest");
    let canonical = serde_json::to_string(&document).expect("canonical widget JSON");
    let computed = format!("sha256:{:x}", sha2::Sha256::digest(canonical.as_bytes()));
    assert_eq!(
        declared, computed,
        "operations widget digest matches its content"
    );
}

#[test]
fn the_settings_registry_keeps_the_rule_set() {
    use disc_library::settings_registry::{SettingValue, SettingsRegistry};

    let mut registry = SettingsRegistry::new();
    let defaults: Value = serde_json::from_str(&registry.get_text(NAME).unwrap()).unwrap();
    assert_eq!(defaults["rules"], json!([]));
    assert_eq!(defaults["folders"], "keep");
    assert_eq!(defaults["collision"], "rename");
    assert_eq!(defaults["case"], "as_is");
    assert_eq!(defaults["separator"], " - ");
    assert_eq!(defaults["recursive"], true);
    assert_eq!(defaults["workers"], 0);
    // The library folder and the preset name belong to a request.
    assert!(defaults.get("root").is_none());
    assert!(defaults.get("preset").is_none());

    let options = json!({
        "rules":["movie_title_year_dash","series_show_season_episode"],
        "folders":"rule",
        "collision":"skip",
        "case":"upper",
        "separator":" _ ",
        "recursive":false,
        "workers":4,
        "template":"{title}",
        "folder_template":"{title} ({year})"
    });
    registry
        .set_user(NAME, SettingValue::Text(options.to_string()))
        .unwrap();
    let loaded = SettingsRegistry::from_json(&registry.to_json_string()).unwrap();
    let saved: Value = serde_json::from_str(&loaded.get_text(NAME).unwrap()).unwrap();
    assert_eq!(saved, options);
}

#[test]
fn series_rules_preserve_ranges_dates_parts_and_scoped_provider_ids() {
    let library = Library::new("television");
    for name in [
        "News.2024.02.29.mkv",
        "News.31.12.2025.mkv",
        "Voyage.S1234E5678-E5680.Part.2.mkv",
        "Voyage.1234x05-1234x07.mkv",
        "Voyage.S01E03E05.mkv",
        "Voyage.S01E05-E08S02E01-E04.mkv",
        "Voyage.ep01-ep03.mkv",
        "Voyage (2001) [tvdbid-007]/Season 04 [tmdbid-005]/S04E01 [imdbid-tt001].mkv",
    ] {
        library.media(name);
    }
    let options = json!({"rules":["series_show_season_episode"], "workers":1});
    let preview = library.action("preview", options.clone());
    let parallel = library.action("preview", json!({"rules":["series_show_season_episode"]}));
    assert_eq!(preview["plans"], parallel["plans"]);
    let plans = preview["plans"].as_array().unwrap();
    for expected in [
        "News - 2024-02-29.mkv",
        "News - 2025-12-31.mkv",
        "Voyage - S1234E5678-E5680 Part 2.mkv",
        "Voyage - S1234E05-E07.mkv",
        "Voyage - S01E03E05.mkv",
        "Voyage - S01E05-E08S02E01-E04.mkv",
        "Voyage - S01E01-E03.mkv",
        "Voyage - S04E01.mkv",
    ] {
        assert!(
            plans
                .iter()
                .any(|row| Path::new(row["destination"].as_str().unwrap()).ends_with(expected)),
            "{expected} in {plans:?}"
        );
    }
    let tagged = library.action("preview", json!({"rules":["series_show_season_episode"],
        "template":"{showtitle} - {episode_label} {episode_provider_ids}",
        "folders":"rule", "folder_template":"{showtitle} {show_provider_ids}/Season {season:02} {season_provider_ids}"}));
    let row = tagged["plans"]
        .as_array()
        .unwrap()
        .iter()
        .find(|r| r["tags"]["provider_id"] == "tt001")
        .unwrap();
    assert!(
        Path::new(row["destination"].as_str().unwrap()).ends_with(
            "Voyage [tvdbid-007]/Season 04 [tmdbid-005]/Voyage - S04E01 [imdbid-tt001].mkv"
        ),
        "{row}"
    );
    assert_eq!(row["tags"]["tvdbid"], "007");
    assert_eq!(row["tags"]["tmdbid"], "005");
    let applied = library.action("apply", options);
    assert_eq!(preview["plans"], applied["plans"]);
    assert_eq!(applied["failed"], 0);
}

#[test]
fn movie_identifiers_are_available_to_custom_templates() {
    let library = Library::new("identifiers");
    library.media("Cinema (2021) [imdbid-tt12801262] [tmdbid-0123].mkv");
    let result = library.action(
        "apply",
        json!({"rules":"movie_title_year", "template":"{title} - {year} {movie_provider_ids}"}),
    );
    assert_eq!(result["plans"][0]["tags"]["tmdbid"], "0123");
    assert!(library
        .root
        .join("Cinema - 2021 [imdbid-tt12801262] [tmdbid-0123].mkv")
        .is_file());
}

#[test]
fn real_wave_tags_after_sound_and_served_collision_isolation() {
    use disc_library::audio_track_splitter::{audio_codecs::PcmTrack, stream};
    let library = Library::new("wave");
    let mut bytes = stream::write_wav(&PcmTrack::new(8000, 1, vec![0.25, -0.25, 0.0])).unwrap();
    // RIFF WORD alignment adds a pad byte after odd-sized PCM before LIST.
    if bytes.len() % 2 != 0 {
        bytes.push(0);
    }
    let mut info = b"INFO".to_vec();
    for (key, text) in [
        (b"INAM", "Dawn"),
        (b"IART", "Group"),
        (b"IPRD", "Night"),
        (b"ITRK", "4/9"),
    ] {
        info.extend(key);
        info.extend(((text.len() + 1) as u32).to_le_bytes());
        info.extend(text.as_bytes());
        info.push(0);
        if info.len() % 2 != 0 {
            info.push(0);
        }
    }
    bytes.extend(b"LIST");
    bytes.extend((info.len() as u32).to_le_bytes());
    bytes.extend(info);
    let size = (bytes.len() - 8) as u32;
    bytes[4..8].copy_from_slice(&size.to_le_bytes());
    let original = library.root.join("untitled.wav");
    fs::write(&original, &bytes).unwrap();
    let target = library.root.join("Group - Night - 04 Dawn.wav");
    rpc::enable_mcp_settings(&library.data);
    let (_server, port, key) = rpc::start_serve(&library.data);
    let request = |action: &str| json!({"action":action,"root":library.root,"rules":"music_artist_album_track_title","collision":"fail"});
    let preview = rpc::tool_call(port, &key, NAME, request("preview"));
    assert_eq!(preview["plans"][0]["tags"]["title"], "Dawn");
    let applied = rpc::tool_call(port, &key, NAME, request("apply"));
    assert_eq!(preview["plans"], applied["plans"]);
    assert_eq!(fs::read(&target).unwrap(), bytes);
    fs::write(&original, &bytes).unwrap();
    for action in ["preview", "apply"] {
        let refusal = rpc::rpc_reply(
            port,
            &key,
            "tools/call",
            json!({"name":NAME,"arguments":request(action)}),
        );
        assert!(refusal.to_string().contains("already exists"), "{refusal}");
    }
    assert_eq!(fs::read(&target).unwrap(), bytes);
    assert_eq!(fs::read(&original).unwrap(), bytes);
    let scan = rpc::tool_call(
        port,
        &key,
        "library_export",
        json!({"action":"scan","root":library.root}),
    );
    assert_eq!(scan["action"], "scan", "{scan}");
    assert_eq!(
        rpc::tool_call(port, &key, NAME, json!({"action":"list"}))["action"],
        "list"
    );
}

#[test]
fn two_sources_claiming_one_new_name_are_resolved_before_any_move() {
    let library = Library::new("claims");
    library.media("A.mkv");
    library.media("B.mkv");
    library.media("C.mkv");
    let names = library.names();
    for action in ["preview", "apply"] {
        let error = library.refusal(json!({"action":action, "rules":"title_only","template":"Common","collision":"fail","workers":1}));
        assert!(error.contains("already exists"), "{error}");
        assert_eq!(library.names(), names);
    }
    let preview = library.action(
        "preview",
        json!({"rules":"title_only","template":"Common","workers":1}),
    );
    let applied = library.action("apply", json!({"rules":"title_only","template":"Common"}));
    assert_eq!(preview["plans"], applied["plans"]);
    assert_eq!(applied["renamed"], names.len());
    assert!(library.root.join("Common (2).mkv").is_file());
}

#[test]
fn real_mp3_uses_embedded_metadata_and_keeps_missing_filename_fields() {
    use disc_library::audio_track_splitter::{
        audio_codecs::{mpeg_audio, PcmTrack},
        tags::{prepend_id3v2, TrackTags},
    };
    let library = Library::new("mp3");
    let track = PcmTrack::new(44100, 1, vec![0.0; 44100]);
    let bytes = prepend_id3v2(
        mpeg_audio::encode_mp3(&track, 128).unwrap(),
        &TrackTags {
            title: Some("Été / Matin".into()),
            artist: Some("Studio".into()),
            track_number: Some(105),
            disc_number: Some(2),
            year: Some(2025),
            ..TrackTags::default()
        },
    );
    let source = library.root.join("Other - Signals - 03 Mistake.mp3");
    fs::write(&source, &bytes).unwrap();
    let options = json!({"rules":"music_artist_album_track_title", "folders":"rule",
        "template":"{disc}-{track:02} {title} ({year})"});
    let preview = library.action("preview", options.clone());
    let tags = &preview["plans"][0]["tags"];
    assert_eq!(tags["title"], "Été / Matin");
    assert_eq!(tags["album"], "Signals");
    assert_eq!(tags["disc"], 2);
    let applied = library.action("apply", options);
    assert_eq!(preview["plans"], applied["plans"]);
    assert_eq!(
        fs::read(
            library
                .root
                .join("Studio/Signals/2-105 Été _ Matin (2025).mp3")
        )
        .unwrap(),
        bytes
    );
}

#[test]
fn workers_reuse_the_scan_order_across_nested_directories() {
    let library = Library::new("directory-order");
    for file in [
        "West/Title.mkv",
        "East/Inside/Title.mkv",
        "East/Title.mkv",
        "East.mkv",
        "Before.mkv",
    ] {
        library.media(file);
    }
    let sequential = library.action("preview", json!({"rules":"title_only","workers":1}));
    let multiple = library.action("preview", json!({"rules":"title_only","workers":2}));
    assert_eq!(sequential["plans"], multiple["plans"]);
    let paths: Vec<_> = sequential["plans"]
        .as_array()
        .unwrap()
        .iter()
        .map(|row| Path::new(row["source"].as_str().unwrap()))
        .collect();
    assert!(paths.is_sorted());
    assert_eq!(paths.len(), library.names().len());
    let flat = library.action("preview", json!({"rules":"title_only","recursive":false}));
    assert_eq!(flat["files"], 2);
}
