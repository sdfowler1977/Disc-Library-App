//! Translate a subtitle language through the shipped command and the served tools.

use serde_json::{json, Value};
use std::{
    fs,
    io::{BufRead, BufReader, Read, Write},
    net::{TcpListener, TcpStream},
    path::PathBuf,
    process::{Child, Command, Stdio},
    time::Duration,
};

/// One cue fully covered by the built-in vocabulary, one phrase entry and one
/// cue that only the built-in vocabulary partly covers.
const MOVIE_SRT: &str = "1\n00:00:01,000 --> 00:00:03,000\nHello my friend\n\n2\n00:00:04,500 --> 00:00:06,000\nGood night\n\n3\n00:00:07,000 --> 00:00:08,500\nThe stranger waits here\n";

struct Session(PathBuf);
impl Session {
    fn new(name: &str) -> Self {
        let path = std::env::current_dir()
            .unwrap()
            .join("bloat/tmp")
            .join(format!("subtitle-translation-{name}-{}", std::process::id()));
        fs::create_dir_all(&path).unwrap();
        fs::write(path.join("movie.srt"), MOVIE_SRT).unwrap();
        Self(path)
    }
    fn command(&self) -> Command {
        let mut cmd = Command::new(env!("CARGO_BIN_EXE_disc-library"));
        cmd.env("DISC_LIBRARY_DATA", &self.0)
            .env("HOME", &self.0)
            .current_dir(&self.0);
        cmd
    }
    fn cli(&self, args: &[&str], ok: bool) -> String {
        let result = self.command().args(args).output().unwrap();
        let stdout = String::from_utf8(result.stdout).unwrap();
        let stderr = String::from_utf8(result.stderr).unwrap();
        assert_eq!(result.status.success(), ok, "{args:?} {stdout} {stderr}");
        if ok {
            stdout
        } else {
            stderr
        }
    }
    /// The shipped operation through its generated command-line flag.
    fn operation(&self, request: &Value) -> Value {
        let stdout = self.cli(&["--subtitle-translation", &request.to_string()], true);
        serde_json::from_str(stdout.trim()).expect("the operation reports one JSON result")
    }
    fn failed(&self, request: &Value) -> String {
        self.cli(&["--subtitle-translation", &request.to_string()], false)
    }
}
impl Drop for Session {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

struct Server {
    child: Child,
    port: u16,
    key: String,
}
impl Drop for Server {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}
impl Server {
    fn start(home: &Session) -> Self {
        home.cli(&["--settings-set", "daemon.mcp=true"], true);
        let port = TcpListener::bind("127.0.0.1:0")
            .unwrap()
            .local_addr()
            .unwrap()
            .port();
        let child = home
            .command()
            .args(["--serve", &port.to_string()])
            .stdout(Stdio::piped())
            .spawn()
            .unwrap();
        let mut server = Self {
            child,
            port,
            key: String::new(),
        };
        let mut banner = String::new();
        BufReader::new(server.child.stdout.take().unwrap())
            .read_line(&mut banner)
            .unwrap();
        assert!(banner.starts_with("http://127.0.0.1:"), "{banner}");
        server.key = fs::read_to_string(home.0.join("server.key")).unwrap();
        server
    }
    fn rpc(&self, method: &str, params: &str) -> Value {
        let body = format!(r#"{{"jsonrpc":"2.0","id":1,"method":"{method}","params":{params}}}"#);
        let mut stream = TcpStream::connect(("127.0.0.1", self.port)).unwrap();
        stream
            .set_read_timeout(Some(Duration::from_secs(120)))
            .unwrap();
        write!(stream,"POST /mcp HTTP/1.1\r\nHost: 127.0.0.1:{}\r\nAuthorization: Bearer {}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",self.port,self.key.trim(),body.len(),body).unwrap();
        let mut reply = String::new();
        stream.read_to_string(&mut reply).unwrap();
        let (headers, body) = reply.split_once("\r\n\r\n").unwrap();
        assert!(headers.contains("200"), "{headers}");
        serde_json::from_str(body).unwrap_or_else(|e| panic!("the server answers JSON: {e}: {body}"))
    }
    fn call(&self, arguments: &Value) -> Value {
        let reply = self.rpc(
            "tools/call",
            &format!(r#"{{"name":"subtitle_translation","arguments":{arguments}}}"#),
        );
        reply["result"].clone()
    }
}

#[test]
fn a_sidecar_translates_to_french_preserving_timing_and_flagging_gaps() {
    let home = Session::new("translate");
    let original = fs::read(home.0.join("movie.srt")).unwrap();

    let result = home.operation(&json!({"source": "movie.srt", "target_language": "fr"}));

    assert_eq!(result["operation"], "subtitle_translation");
    assert_eq!(result["action"], "translate");
    assert_eq!(result["kind"], "file");
    assert_eq!(result["source"], "movie.srt");
    // The source language was detected from the built-in vocabulary.
    assert_eq!(result["source_language"], "en");
    assert_eq!(result["target_language"], "fr");
    assert_eq!(result["method"], "dictionary");
    assert_eq!(result["format"], "srt");
    assert_eq!(result["embedded"], false);
    assert!(result["track"].is_null());
    assert_eq!(result["cues"], 3);
    assert_eq!(result["translated"], 2);
    assert_eq!(result["flagged"], 1);
    assert!(result["workers"].as_u64().is_some_and(|workers| workers >= 1));
    assert!(result["resource_mode"].as_str().is_some_and(|mode| !mode.is_empty()));
    assert!(result["dictionary"]["entries"]
        .as_u64()
        .is_some_and(|entries| entries >= 100));
    assert_eq!(result["dictionary"]["seeded"], true);
    assert_eq!(result["glossary"]["entries"], 0);
    assert!(result["provider"].is_null());
    assert!(result["message"]
        .as_str()
        .is_some_and(|message| message.contains("Translated 3 cues en to fr")));

    // The one partly covered cue is reported for review: the covered word is
    // translated and the uncovered words stay verbatim and named.
    let flags = result["flagged_segments"].as_array().unwrap();
    assert_eq!(flags.len(), 1);
    assert_eq!(flags[0]["index"], 2);
    assert_eq!(flags[0]["start_ms"], 7000);
    assert_eq!(flags[0]["end_ms"], 8500);
    assert_eq!(flags[0]["original"], "The stranger waits here");
    assert_eq!(flags[0]["translated"], "The stranger waits ici");
    // The uncovered words stay verbatim, capitalization included.
    assert_eq!(flags[0]["untranslated"], json!(["The", "stranger", "waits"]));
    assert_eq!(flags[0]["reason"], "untranslated_words");

    // The default destination sits beside the source, the source is untouched
    // and the editable dictionary was seeded into the data home.
    let destination = home.0.join("movie.fr.srt");
    assert_eq!(
        std::path::Path::new(result["output"].as_str().unwrap())
            .file_name()
            .unwrap()
            .to_str()
            .unwrap(),
        "movie.fr.srt"
    );
    let translated = fs::read_to_string(&destination).unwrap();
    assert!(translated.contains("Bonjour mon ami"), "{translated}");
    assert!(translated.contains("Bonne nuit"), "{translated}");
    assert!(translated.contains("The stranger waits ici"), "{translated}");
    assert!(translated.contains("00:00:01,000 --> 00:00:03,000"), "{translated}");
    assert!(translated.contains("00:00:04,500 --> 00:00:06,000"), "{translated}");
    assert_eq!(fs::read(home.0.join("movie.srt")).unwrap(), original);
    assert!(home.0.join("subtitle_translation/dictionary.json").is_file());
}

#[test]
fn an_explicit_output_is_written_once_and_replaced_only_on_request() {
    let home = Session::new("output");

    let first = home.operation(&json!({
        "source": "movie.srt",
        "target_language": "fr",
        "output": "francais.srt"
    }));
    assert_eq!(first["output"], "francais.srt");
    assert_eq!(first["cues"], 3);
    let written = fs::read_to_string(home.0.join("francais.srt")).unwrap();
    assert!(written.contains("Bonjour mon ami"));

    // Without overwrite the occupied destination is refused, not replaced.
    let refused = home.failed(&json!({
        "source": "movie.srt",
        "target_language": "fr",
        "output": "francais.srt"
    }));
    assert!(
        refused.contains("Cannot save the translated subtitle to"),
        "{refused}"
    );
    assert_eq!(fs::read_to_string(home.0.join("francais.srt")).unwrap(), written);

    let replaced = home.operation(&json!({
        "source": "movie.srt",
        "target_language": "fr",
        "output": "francais.srt",
        "overwrite": true
    }));
    assert_eq!(replaced["output"], "francais.srt");
    assert_eq!(fs::read_to_string(home.0.join("francais.srt")).unwrap(), written);

    // A WebVTT request publishes the requested delivery format instead.
    let vtt = home.operation(&json!({
        "source": "movie.srt",
        "target_language": "es",
        "format": "vtt",
        "output": "espanol.vtt"
    }));
    assert_eq!(vtt["format"], "vtt");
    let webvtt = fs::read_to_string(home.0.join("espanol.vtt")).unwrap();
    assert!(webvtt.starts_with("WEBVTT"), "{webvtt}");
    assert!(webvtt.contains("Hola mi amigo"), "{webvtt}");
}

#[test]
fn inspect_reports_the_language_and_the_vocabulary_without_writing() {
    let home = Session::new("inspect");

    // The action travels as the command-line argument before the JSON body.
    let stdout = home.cli(
        &["--subtitle-translation", "inspect", r#"{"source":"movie.srt"}"#],
        true,
    );
    let result: Value = serde_json::from_str(stdout.trim()).unwrap();

    assert_eq!(result["operation"], "subtitle_translation");
    assert_eq!(result["action"], "inspect");
    assert_eq!(result["kind"], "file");
    assert_eq!(result["format"], "srt");
    assert_eq!(result["cues"], 3);
    assert!(result["bytes"].as_u64().is_some_and(|bytes| bytes > 0));
    assert_eq!(result["language_guess"], "en");
    assert!(result["dictionary"]["entries"]
        .as_u64()
        .is_some_and(|entries| entries >= 100));
    assert_eq!(result["glossary_entries"], 0);
    // The built-in vocabulary covers English, French, Spanish and German.
    assert!(result["languages"].as_u64().is_some_and(|languages| languages >= 4));
    assert!(result.get("tracks").is_none());
    assert!(result["message"]
        .as_str()
        .is_some_and(|message| message.contains("best language guess en")));
    assert!(!home.0.join("movie.en.srt").exists());
}

#[test]
fn scoped_failures_name_the_offending_choice() {
    let home = Session::new("failures");

    let missing = home.failed(&json!({"source": "missing.srt", "target_language": "fr"}));
    assert!(missing.contains("Cannot open"), "{missing}");

    let tag = home.failed(&json!({"source": "movie.srt", "target_language": "not a tag"}));
    assert!(
        tag.contains("Use an RFC 5646 subtitle language tag"),
        "{tag}"
    );

    let same = home.failed(&json!({
        "source": "movie.srt",
        "source_language": "fr",
        "target_language": "fr"
    }));
    assert!(
        same.contains("The source and target languages are the same"),
        "{same}"
    );

    // The published contract refuses a method the tool never advertises.
    let method = home.failed(&json!({"source": "movie.srt", "method": "magic"}));
    assert!(method.contains("Invalid method"), "{method}");

    let embed = home.failed(&json!({
        "source": "movie.srt",
        "target_language": "fr",
        "embed": true
    }));
    assert!(
        embed.contains("Embedding requires an MP4, M4V or MOV movie"),
        "{embed}"
    );

    // A scoped failure leaves the library untouched.
    assert!(!home.0.join("movie.fr.srt").exists());
}

#[test]
fn the_served_session_lists_translates_and_refuses_bad_requests() {
    let home = Session::new("rpc");
    let server = Server::start(&home);

    // The published tool carries the operation's own fields, its actions and
    // the contract refinements (a source needs one character; a track travels
    // as a number or a language code).
    let listing = server.rpc("tools/list", "{}");
    let tools = listing["result"]["tools"].as_array().unwrap().clone();
    let tool = tools
        .iter()
        .find(|tool| tool["name"] == "subtitle_translation")
        .expect("the served session lists the operation");
    let schema = &tool["inputSchema"];
    let branches = schema["oneOf"].as_array().unwrap();
    assert_eq!(branches.len(), 2);
    let plain = &branches[0];
    assert!(plain["properties"].get("source").is_some() || plain["required"].as_array().is_some_and(|required| required.contains(&json!("source"))));
    let wrapped = &branches[1];
    let direct = &wrapped["properties"]["input"]["anyOf"][0];
    let properties = direct["properties"].as_object().unwrap();
    for field in [
        "source",
        "track",
        "source_language",
        "target_language",
        "method",
        "dictionary_path",
        "glossary_path",
        "format",
        "output",
        "embed",
        "overwrite",
        "workers",
        "resource_mode",
    ] {
        assert!(properties.contains_key(field), "the tool publishes {field}");
    }
    assert_eq!(properties["action"]["enum"], json!(["inspect", "translate"]));
    assert_eq!(properties["source"]["minLength"], 1);
    assert_eq!(properties["track"]["type"], json!(["integer", "string"]));

    // The wrapped request form inspects the sidecar.
    let inspected = server.call(&json!({"input": {"action": "inspect", "source": "movie.srt"}}));
    assert_ne!(inspected["isError"], true, "{inspected}");
    assert_eq!(inspected["structuredContent"]["action"], "inspect");
    assert_eq!(inspected["structuredContent"]["language_guess"], "en");

    // The flat request form translates with an explicit worker count.
    let translated = server.call(&json!({
        "source": "movie.srt",
        "target_language": "fr",
        "workers": 2
    }));
    assert_ne!(translated["isError"], true, "{translated}");
    let result = &translated["structuredContent"];
    assert_eq!(result["operation"], "subtitle_translation");
    assert_eq!(result["action"], "translate");
    assert_eq!(result["workers"], 2);
    assert_eq!(result["cues"], 3);
    assert_eq!(result["translated"], 2);
    assert_eq!(result["flagged"], 1);
    assert!(home.0.join("movie.fr.srt").is_file());
    assert!(fs::read_to_string(home.0.join("movie.fr.srt"))
        .unwrap()
        .contains("Bonjour mon ami"));

    // A request the contract refuses comes back as one scoped error and the
    // library stays untouched.
    let refused = server.call(&json!({"source": "missing.srt", "target_language": "fr"}));
    assert_eq!(refused["isError"], true, "{refused}");
    assert!(refused["content"][0]["text"]
        .as_str()
        .is_some_and(|text| text.contains("Cannot open")));
    assert!(!home.0.join("missing.fr.srt").exists());
}