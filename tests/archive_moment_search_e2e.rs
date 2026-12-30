//! Exercise the installed request surface, including an isolated loopback server.
//! Both encoder and decoder, speech samples and wire reader belong to this workspace.
#[path = "support/moment_media.rs"]
mod media;
use disc_library::hdr_replay_widgets::{canonical_json, parse_json, Json};
use std::{
    fs,
    io::{BufRead, BufReader, Read, Write},
    net::{TcpListener, TcpStream},
    path::{Path, PathBuf},
    process::{Child, Command, Stdio},
    time::Duration,
};

struct Home(PathBuf);
impl Home {
    fn new(label: &str) -> Self {
        let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("bloat/tmp")
            .join(format!(
                "moments-{label}-{}-{}",
                std::process::id(),
                std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH)
                    .unwrap()
                    .as_nanos()
            ));
        fs::create_dir_all(dir.join("media")).unwrap();
        Self(dir)
    }
    fn file(&self, name: &str) -> PathBuf {
        self.0.join("media").join(name)
    }
    fn command(&self) -> Command {
        let mut command = Command::new(env!("CARGO_BIN_EXE_disc-library"));
        command.env("DISC_LIBRARY_DATA", &self.0);
        command
    }
    fn cli(&self, action: &str, request: &str) -> Json {
        let mut command = self.command();
        command.arg("--archive-moment-search");
        if !action.is_empty() {
            command.arg(action);
        }
        let out = command.arg(request).output().unwrap();
        assert!(
            out.status.success(),
            "{request}: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        parse_json(std::str::from_utf8(&out.stdout).unwrap()).unwrap()
    }
    fn refused(&self, request: &str) {
        let out = self
            .command()
            .args(["--archive-moment-search", request])
            .output()
            .unwrap();
        assert!(!out.status.success(), "unexpected success on {request}");
        assert!(!out.stderr.is_empty() || !out.stdout.is_empty());
    }
}
impl Drop for Home {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn field<'a>(v: &'a Json, key: &str) -> &'a Json {
    let Json::Object(obj) = v else {
        panic!("expected object for {key}, got {v:?}")
    };
    obj.get(key)
        .unwrap_or_else(|| panic!("missing {key} in {v:?}"))
}
fn list(v: &Json) -> &[Json] {
    let Json::Array(a) = v else {
        panic!("missing list {v:?}")
    };
    a
}
fn quote(p: &Path) -> String {
    canonical_json(&Json::Str(p.to_str().unwrap().into()))
}
fn num(v: &Json, key: &str) -> i64 {
    let Json::Int(i) = field(v, key) else {
        panic!("missing {key}")
    };
    *i
}
fn value(v: &Json, key: &str) -> String {
    let Json::Str(s) = field(v, key) else {
        panic!("missing {key}")
    };
    s.clone()
}

#[test]
fn cli_movie_pixels_embedded_dialogue_seek_and_atomic_failure() {
    let home = Home::new("sequence");
    let source = home.file("take.mov");
    media::movie(&source);
    let original = fs::read(&source).unwrap();
    let request = format!(r#"{{"source":{},"workers":3}}"#, quote(&source));
    let report = home.cli("index", &request);
    assert_eq!(num(&report, "sources"), 1);
    assert_eq!(num(&report, "workers"), 3);
    assert_eq!(num(&report, "active_workers"), 3);
    let counts = field(&report, "counts");
    assert!(num(counts, "visual") >= 3, "{report:?}");
    assert_eq!(num(counts, "ocr"), 1, "{report:?}");
    assert!(num(counts, "speech") > 0);
    let search = home.cli(
        "",
        r#"{"query":"a red scene then ocr:exit then speech:\"all aboard\" then visual:blue"}"#,
    );
    assert_eq!(num(&search, "reused"), 1);
    assert_eq!(num(&search, "total"), 1, "{search:?}");
    let hit = &list(field(&search, "results"))[0];
    let steps = list(field(hit, "events"));
    assert_eq!(
        steps
            .iter()
            .map(|step| num(step, "start_ms"))
            .collect::<Vec<_>>(),
        [0, 500, 1075, 1250]
    );
    assert_eq!(value(&steps[1], "text"), "EXIT");
    assert_eq!(value(&steps[2], "evidence"), "embedded");
    let found = home.cli(
        "search",
        r#"{"query":"ocr:EXIT","start_ms":630,"end_ms":990}"#,
    );
    let row = &list(field(&found, "results"))[0];
    assert_eq!((num(row, "start_ms"), num(row, "end_ms")), (630, 990));
    let jump = home.cli("", &canonical_json(field(row, "jump")));
    assert_eq!(num(&jump, "timestamp_ms"), 630);
    assert_eq!(num(&jump, "frame"), 2);
    assert_eq!(num(&jump, "decoded_ms"), 500);
    assert_eq!((num(&jump, "width"), num(&jump, "height")), (160, 80));
    assert!(value(&jump, "description").contains("EXIT"));
    let reverse = home.cli("search", r#"{"query":"blue then red"}"#);
    assert_eq!(num(&reverse, "total"), 0);
    let index = PathBuf::from(value(&report, "index"));
    let snapshot = fs::read(&index).unwrap();
    let invalid = home.file("bad.mp4");
    fs::write(&invalid, b"not a movie").unwrap();
    for request in [
        format!(r#"{{"action":"index","root":{}}}"#, quote(&home.file(""))),
        format!(
            r#"{{"action":"jump","source":{},"timestamp_ms":2000}}"#,
            quote(&source)
        ),
        r#"{"action":"index","source":"absent.mp4"}"#.into(),
        r#"{"query":"hello ->"}"#.into(),
        r#"{"query":"hello","order":"random"}"#.into(),
        r#"{"query":"hello","workers":-1}"#.into(),
        r#"{"query":"hello","start_ms":300,"end_ms":300}"#.into(),
        r#"{"query":"hello","workers":1,"workers":4}"#.into(),
        r#"{"query":"hello","visual":false,"speech":false,"ocr":false}"#.into(),
        r#"{"query":"hello","unsupported":1}"#.into(),
    ] {
        home.refused(&request);
        assert_eq!(snapshot, fs::read(&index).unwrap());
    }
    assert_eq!(original, fs::read(&source).unwrap());
    assert_eq!(
        num(&home.cli("search", r#"{"query":"ocr:exit"}"#), "total"),
        1
    );
}

#[test]
fn cli_scope_incremental_refresh_order_and_catalog() {
    let home = Home::new("scope");
    let folder = home.file("");
    let nested = home.file("nested");
    let first = home.file("take.mov");
    let second = nested.join("another.mov");
    media::movie(&first);
    fs::create_dir(&nested).unwrap();
    fs::copy(&first, &second).unwrap();
    let captions = first.with_extension("vtt");
    fs::write(
        &captions,
        "WEBVTT\n\n00:00.250 --> 00:00.420\nEarly bird\n\n00:01.550 --> 00:01.900\nLate bird\n",
    )
    .unwrap();
    let index = home.0.join("index");
    let flags = format!(
        r#""root":{},"directory":{},"extensions":"mov","workers":2"#,
        quote(&folder),
        quote(&index)
    );
    let scoped = home.cli(
        "search",
        &format!(r#"{{{flags},"recursive":false,"query":"ocr:exit"}}"#),
    );
    assert_eq!(num(&scoped, "sources"), 1);
    let all = home.cli("search", &format!(r#"{{{flags},"query":"ocr:exit"}}"#));
    assert_eq!(
        (
            num(&all, "total"),
            num(&all, "reused"),
            num(&all, "analyzed")
        ),
        (2, 1, 1)
    );
    let order = home.cli(
        "search",
        &format!(r#"{{{flags},"query":"speech:bird","order":"latest","limit":1}}"#),
    );
    assert_eq!(num(&order, "total"), 2);
    assert_eq!(num(&list(field(&order, "results"))[0], "start_ms"), 1550);
    let offset = home.cli(
        "search",
        &format!(r#"{{{flags},"query":"bird","order":"latest","limit":1,"offset":1}}"#),
    );
    assert_eq!(num(&list(field(&offset, "results"))[0], "start_ms"), 250);
    fs::write(
        &captions,
        "WEBVTT\n\n00:00.740 --> 00:01.100\nGreen lantern\n",
    )
    .unwrap();
    let changed = home.cli("search", &format!(r#"{{{flags},"query":"lantern"}}"#));
    assert_eq!((num(&changed, "total"), num(&changed, "analyzed")), (1, 1));
    let disabled = home.cli(
        "search",
        &format!(r#"{{{flags},"query":"ocr:exit","ocr":false}}"#),
    );
    assert_eq!(num(&disabled, "total"), 0);
    let out = home
        .command()
        .args([
            "--library-catalog",
            "scan",
            &format!(r#"{{"root":{},"digest":false}}"#, quote(&folder)),
        ])
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    let catalog = home.cli("index", r#"{"workers":1}"#);
    assert_eq!(num(&catalog, "sources"), 2);
    let wide = home.cli("search", r#"{"query":"red","workers":777}"#);
    assert_eq!(num(&wide, "workers"), 777);
    assert_eq!(num(&wide, "total"), 2);
}

struct Server(Child, u16, String);
impl Drop for Server {
    fn drop(&mut self) {
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}
impl Server {
    fn start(home: &Home) -> Self {
        let port = TcpListener::bind(("127.0.0.1", 0))
            .unwrap()
            .local_addr()
            .unwrap()
            .port();
        fs::write(
            home.0.join("settings"),
            "\n1080\nfalse\nfalse\ntrue\nfalse\n\n\nfalse\ntrue\nfalse\nfalse\ncpu\nfalse\n\n",
        )
        .unwrap();
        let child = home
            .command()
            .args(["--serve", &port.to_string()])
            .stdout(Stdio::piped())
            .spawn()
            .unwrap();
        let mut server = Self(child, port, String::new());
        let mut line = String::new();
        BufReader::new(server.0.stdout.take().unwrap())
            .read_line(&mut line)
            .unwrap();
        assert!(line.contains("/mcp"), "{line}");
        server.2 = fs::read_to_string(home.0.join("server.key"))
            .unwrap()
            .trim()
            .to_owned();
        server
    }
    fn rpc(&self, method: &str, params: &str) -> Json {
        let body = format!(r#"{{"jsonrpc":"2.0","method":"{method}","params":{params},"id":8}}"#);
        let mut stream = TcpStream::connect(("127.0.0.1", self.1)).unwrap();
        stream
            .set_read_timeout(Some(Duration::from_secs(120)))
            .unwrap();
        write!(stream,"POST /mcp HTTP/1.1\r\nHost: 127.0.0.1:{}\r\nAuthorization: Bearer {}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",self.1,self.2,body.len()).unwrap();
        let mut data = String::new();
        stream.read_to_string(&mut data).unwrap();
        let parsed = parse_json(data.split_once("\r\n\r\n").unwrap().1).unwrap();
        field(&parsed, "result").clone()
    }
    fn call(&self, body: &str) -> Json {
        self.rpc(
            "tools/call",
            &format!(r#"{{"name":"archive_moment_search","arguments":{body}}}"#),
        )
    }
}

#[test]
fn served_rpc_returns_the_same_moments_and_recovers_after_a_scoped_error() {
    let home = Home::new("rpc");
    let path = home.file("reel.mov");
    media::movie(&path);
    let server = Server::start(&home);
    let tools = server.rpc("tools/list", "{}");
    let tool = list(field(&tools, "tools"))
        .iter()
        .find(|t| value(t, "name") == "archive_moment_search")
        .unwrap();
    let schema = field(tool, "inputSchema");
    assert_eq!(field(schema, "additionalProperties"), &Json::Bool(false));
    let widget = parse_json(include_str!(
        "../design/widgets/widget.disc-library.operations.dzv3"
    ))
    .unwrap();
    let controls = field(field(&widget, "controls"), "archive_moment_search");
    for spec in list(field(controls, "fields")) {
        let Json::Str(spec) = spec else { panic!() };
        field(field(schema, "properties"), spec.split(':').next().unwrap());
    }
    let request = format!(
        r#"{{"source":{},"query":"ocr:exit then speech:aboard","workers":2}}"#,
        quote(&path)
    );
    let response = server.call(&request);
    assert_eq!(
        field(&response, "isError"),
        &Json::Bool(false),
        "{response:?}"
    );
    let hit = &list(field(field(&response, "structuredContent"), "results"))[0];
    assert_eq!(num(hit, "start_ms"), 500);
    assert_eq!(num(hit, "end_ms"), 1395);
    for invalid in [
        r#"{"action":"index","source":"missing.mp4"}"#,
        r#"{"query":"red","typo":1}"#,
    ] {
        assert_eq!(field(&server.call(invalid), "isError"), &Json::Bool(true));
    }
    let jump = server.call(&format!(
        r#"{{"input":{}}}"#,
        canonical_json(field(hit, "jump"))
    ));
    assert_eq!(num(field(&jump, "structuredContent"), "frame"), 2);
    assert_eq!(
        field(&server.call(&request), "structuredContent"),
        &home.cli("", &request)
    );
    let other = server.rpc(
        "tools/call",
        r#"{"name":"memory_budget","arguments":{"action":"status"}}"#,
    );
    assert_eq!(field(&other, "isError"), &Json::Bool(false));
}
