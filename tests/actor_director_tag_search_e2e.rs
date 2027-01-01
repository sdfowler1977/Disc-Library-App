//! End-to-end verification of `actor_director_tag_search`:
//! - Local catalog default search with distinct actor and director indexing
//!   from real MP4 (`moov/udta/meta/ilst` + `iTunMOVI` plist), real Matroska
//!   (`Tags`), and XML `.nfo` sidecars.
//! - Streaming CLI (`"stream": true`) and returning every matching result
//!   without silent truncation.
//! - Explicit user-triggered optional online metadata search through
//!   configurable metadata sources (JSON, chunked NDJSON stream, XML NFO)
//!   over a real loopback HTTP/1.1 server.
//! - Conflict-safe online credit application preserving existing user edits
//!   by default, supporting `merge_missing`, refusing unconfirmed overwrites,
//!   and honoring `overwrite_confirmed` with explicit `confirm_overwrite=true`.
//! - Served RPC over `disc-library --serve` (MCP `tools/list`, `tools/call`,
//!   direct JSON-RPC, MCP SSE streaming, and `/stream/actor_director_tag_search`
//!   NDJSON streaming).
//! - Scoped failure isolation when an online metadata source fails or is
//!   unconfigured while local catalog search and server readiness remain intact.
//! - `--widget-diagnostics` verification on the shipped operations declaration.

use serde_json::{json, Value};
use std::fs;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::Arc;
use std::thread;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

static SCRATCH_SEQ: AtomicUsize = AtomicUsize::new(0);

struct ScratchDir {
    path: PathBuf,
}

impl ScratchDir {
    fn new(tag: &str) -> Self {
        let seq = SCRATCH_SEQ.fetch_add(1, Ordering::Relaxed);
        let ns = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let path = std::env::current_dir()
            .unwrap()
            .join("bloat/tmp")
            .join(format!(
                "actor-director-e2e-{tag}-{}-{seq}-{ns}",
                std::process::id()
            ));
        fs::create_dir_all(&path).unwrap();
        Self { path }
    }
}

impl Drop for ScratchDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

fn bin_cmd(data: &Path) -> Command {
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_disc-library"));
    cmd.env("DISC_LIBRARY_DATA", data)
        .env("CUDA_VISIBLE_DEVICES", "")
        .env("LIBVA_DRIVERS_PATH", "/nonexistent");
    cmd
}

fn run_cli_json(data: &Path, args: &[&str]) -> Value {
    let out = bin_cmd(data).args(args).output().expect("spawn disc-library");
    assert!(
        out.status.success(),
        "CLI failed ({args:?}):\nstdout: {}\nstderr: {}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    serde_json::from_slice(&out.stdout).unwrap_or_else(|e| {
        panic!(
            "CLI did not return valid JSON ({e}):\nstdout: {}",
            String::from_utf8_lossy(&out.stdout)
        )
    })
}

/// Build a real minimal ISO BMFF MP4 file carrying `moov/udta/meta/ilst`
/// title, year, `DIRECTOR`, `ACTOR`, and `iTunMOVI` tags with zero external tools.
fn build_tagged_mp4(title: &str, year: &str, directors: &[&str], actors: &[&str]) -> Vec<u8> {
    fn box_wrap(kind: &[u8; 4], body: &[u8]) -> Vec<u8> {
        let size = (8 + body.len()) as u32;
        let mut out = Vec::with_capacity(size as usize);
        out.extend_from_slice(&size.to_be_bytes());
        out.extend_from_slice(kind);
        out.extend_from_slice(body);
        out
    }
    fn data_atom(text: &str) -> Vec<u8> {
        let mut payload = Vec::with_capacity(8 + text.len());
        payload.extend_from_slice(&1u32.to_be_bytes()); // UTF-8
        payload.extend_from_slice(&0u32.to_be_bytes()); // locale
        payload.extend_from_slice(text.as_bytes());
        box_wrap(b"data", &payload)
    }
    fn freeform(name: &str, value: &str) -> Vec<u8> {
        let mut mean_body = vec![0u8; 4];
        mean_body.extend_from_slice(b"com.apple.iTunes");
        let mut name_body = vec![0u8; 4];
        name_body.extend_from_slice(name.as_bytes());
        let mut body = Vec::new();
        body.extend_from_slice(&box_wrap(b"mean", &mean_body));
        body.extend_from_slice(&box_wrap(b"name", &name_body));
        body.extend_from_slice(&data_atom(value));
        box_wrap(b"----", &body)
    }

    let mut ftyp_body = Vec::new();
    ftyp_body.extend_from_slice(b"isom");
    ftyp_body.extend_from_slice(&0u32.to_be_bytes());
    ftyp_body.extend_from_slice(b"isommp42");
    let ftyp = box_wrap(b"ftyp", &ftyp_body);

    let mut ilst_body = Vec::new();
    ilst_body.extend_from_slice(&box_wrap(b"\xa9nam", &data_atom(title)));
    ilst_body.extend_from_slice(&box_wrap(b"\xa9day", &data_atom(year)));
    for dir in directors {
        ilst_body.extend_from_slice(&freeform("DIRECTOR", dir));
    }
    for actor in actors {
        ilst_body.extend_from_slice(&freeform("ACTOR", actor));
    }
    let ilst = box_wrap(b"ilst", &ilst_body);

    let mut hdlr_body = vec![0u8; 8];
    hdlr_body.extend_from_slice(b"mdir");
    hdlr_body.extend_from_slice(&[0u8; 13]);
    let hdlr = box_wrap(b"hdlr", &hdlr_body);

    let mut meta_body = vec![0u8; 4]; // FullBox version/flags
    meta_body.extend_from_slice(&hdlr);
    meta_body.extend_from_slice(&ilst);
    let meta = box_wrap(b"meta", &meta_body);
    let udta = box_wrap(b"udta", &meta);
    let moov = box_wrap(b"moov", &udta);

    let mut file = Vec::new();
    file.extend_from_slice(&ftyp);
    file.extend_from_slice(&moov);
    file
}

/// Build a real minimal Matroska (EBML + Segment + Info + Tags) file with
/// `DIRECTOR` and `ACTOR` simple tags.
fn build_tagged_mkv(title: &str, tags: &[(&str, &str)]) -> Vec<u8> {
    fn vint_size(len: usize) -> Vec<u8> {
        if len < 0x7F {
            vec![0x80 | (len as u8)]
        } else if len < 0x3FFF {
            vec![0x40 | ((len >> 8) as u8), (len & 0xFF) as u8]
        } else {
            vec![
                0x20 | ((len >> 16) as u8),
                ((len >> 8) & 0xFF) as u8,
                (len & 0xFF) as u8,
            ]
        }
    }
    fn elem(id: &[u8], body: &[u8]) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(id);
        out.extend_from_slice(&vint_size(body.len()));
        out.extend_from_slice(body);
        out
    }

    let mut ebml_body = Vec::new();
    ebml_body.extend_from_slice(&elem(&[0x42, 0x82], b"matroska"));
    let ebml = elem(&[0x1A, 0x45, 0xDF, 0xA3], &ebml_body);

    let info = elem(&[0x15, 0x49, 0xA9, 0x66], &elem(&[0x7B, 0xA9], title.as_bytes()));

    let mut tag_body = Vec::new();
    for (k, v) in tags {
        let mut simple = Vec::new();
        simple.extend_from_slice(&elem(&[0x45, 0xA3], k.as_bytes()));
        simple.extend_from_slice(&elem(&[0x44, 0x87], v.as_bytes()));
        tag_body.extend_from_slice(&elem(&[0x67, 0xC8], &simple));
    }
    let tags_elem = elem(&[0x12, 0x54, 0xC3, 0x67], &elem(&[0x73, 0x73], &tag_body));

    let mut seg_body = Vec::new();
    seg_body.extend_from_slice(&info);
    seg_body.extend_from_slice(&tags_elem);
    let segment = elem(&[0x18, 0x53, 0x80, 0x67], &seg_body);

    let mut out = Vec::new();
    out.extend_from_slice(&ebml);
    out.extend_from_slice(&segment);
    out
}

/// Real in-process HTTP/1.1 metadata source server supporting JSON, chunked
/// NDJSON streaming, XML NFO, auth header verification, and a 503 failure route.
struct MockMetadataServer {
    port: u16,
    hits: Arc<AtomicUsize>,
    stop: Arc<AtomicBool>,
    handle: Option<thread::JoinHandle<()>>,
}

impl MockMetadataServer {
    fn start() -> Self {
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind loopback");
        listener.set_nonblocking(true).unwrap();
        let port = listener.local_addr().unwrap().port();
        let hits = Arc::new(AtomicUsize::new(0));
        let stop = Arc::new(AtomicBool::new(false));
        let hits_bg = hits.clone();
        let stop_bg = stop.clone();

        let handle = thread::spawn(move || {
            while !stop_bg.load(Ordering::Relaxed) {
                match listener.accept() {
                    Ok((mut stream, _)) => {
                        hits_bg.fetch_add(1, Ordering::Relaxed);
                        let _ = stream.set_read_timeout(Some(Duration::from_secs(5)));
                        let mut buf = [0u8; 4096];
                        let n = stream.read(&mut buf).unwrap_or(0);
                        let req_text = String::from_utf8_lossy(&buf[..n]);
                        let first_line = req_text.lines().next().unwrap_or("");
                        let path = first_line.split_whitespace().nth(1).unwrap_or("/");
                        // Verify no client-identifying User-Agent header is ever sent.
                        assert!(
                            !req_text.to_ascii_lowercase().contains("user-agent:"),
                            "metadata request must omit User-Agent header: {req_text}"
                        );

                        if path.starts_with("/fail") {
                            let resp = "HTTP/1.1 503 Service Unavailable\r\nContent-Length: 11\r\nConnection: close\r\n\r\nunavailable";
                            let _ = stream.write_all(resp.as_bytes());
                        } else if path.starts_with("/auth") {
                            if !req_text.contains("X-Catalog-Token: secret-token-123") {
                                let resp = "HTTP/1.1 401 Unauthorized\r\nContent-Length: 12\r\nConnection: close\r\n\r\nunauthorized";
                                let _ = stream.write_all(resp.as_bytes());
                            } else {
                                let body = json!({
                                    "results": [{
                                        "id": "ext-auth-1",
                                        "title": "Sicario",
                                        "year": 2015,
                                        "directors": ["Denis Villeneuve"],
                                        "actors": [
                                            {"name": "Emily Blunt", "role": "Kate Macer"},
                                            {"name": "Benicio del Toro", "role": "Alejandro"}
                                        ]
                                    }]
                                })
                                .to_string();
                                let resp = format!(
                                    "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                                    body.len(),
                                    body
                                );
                                let _ = stream.write_all(resp.as_bytes());
                            }
                        } else if path.starts_with("/stream.ndjson") {
                            let head = "HTTP/1.1 200 OK\r\nContent-Type: application/x-ndjson\r\nTransfer-Encoding: chunked\r\nConnection: close\r\n\r\n";
                            let _ = stream.write_all(head.as_bytes());
                            let lines = [
                                json!({
                                    "id": "nd-1",
                                    "title": "Dune",
                                    "year": 2021,
                                    "directors": ["Denis Villeneuve"],
                                    "actors": [
                                        {"name": "Timothée Chalamet", "role": "Paul Atreides"},
                                        {"name": "Rebecca Ferguson", "role": "Lady Jessica"},
                                        {"name": "Zendaya", "role": "Chani"}
                                    ]
                                })
                                .to_string(),
                                json!({
                                    "id": "nd-2",
                                    "title": "Blade Runner 2049",
                                    "year": 2017,
                                    "directors": ["Denis Villeneuve"],
                                    "actors": [
                                        {"name": "Ryan Gosling", "role": "K"},
                                        {"name": "Harrison Ford", "role": "Rick Deckard"}
                                    ]
                                })
                                .to_string(),
                                json!({
                                    "id": "nd-3",
                                    "title": "Little Women",
                                    "year": 2019,
                                    "directors": ["Greta Gerwig"],
                                    "actors": [
                                        {"name": "Saoirse Ronan", "role": "Jo March"},
                                        {"name": "Timothée Chalamet", "role": "Laurie"}
                                    ]
                                })
                                .to_string(),
                            ];
                            for line in &lines {
                                let payload = format!("{line}\n");
                                let chunk = format!("{:x}\r\n{}\r\n", payload.len(), payload);
                                let _ = stream.write_all(chunk.as_bytes());
                                let _ = stream.flush();
                            }
                            let _ = stream.write_all(b"0\r\n\r\n");
                        } else if path.starts_with("/catalog.xml") {
                            let xml = r#"<?xml version="1.0" encoding="UTF-8"?>
<movies>
  <movie>
    <id>xml-1</id>
    <title>Arrival</title>
    <year>2016</year>
    <director>Denis Villeneuve</director>
    <actor><name>Amy Adams</name><role>Louise Banks</role></actor>
    <actor><name>Jeremy Renner</name><role>Ian Donnelly</role></actor>
  </movie>
</movies>"#;
                            let resp = format!(
                                "HTTP/1.1 200 OK\r\nContent-Type: application/xml\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                                xml.len(),
                                xml
                            );
                            let _ = stream.write_all(resp.as_bytes());
                        } else {
                            let body = json!({
                                "results": [
                                    {
                                        "id": "json-1",
                                        "title": "Dune",
                                        "year": 2021,
                                        "directors": ["Denis Villeneuve"],
                                        "actors": [
                                            {"name": "Timothée Chalamet", "role": "Paul Atreides"},
                                            {"name": "Zendaya", "role": "Chani"},
                                            {"name": "Oscar Isaac", "role": "Duke Leto"}
                                        ]
                                    },
                                    {
                                        "id": "json-2",
                                        "title": "Prisoners",
                                        "year": 2013,
                                        "directors": ["Denis Villeneuve"],
                                        "actors": [
                                            {"name": "Hugh Jackman", "role": "Keller Dover"},
                                            {"name": "Jake Gyllenhaal", "role": "Detective Loki"}
                                        ]
                                    }
                                ]
                            })
                            .to_string();
                            let resp = format!(
                                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                                body.len(),
                                body
                            );
                            let _ = stream.write_all(resp.as_bytes());
                        }
                    }
                    Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                        thread::sleep(Duration::from_millis(10));
                    }
                    Err(_) => break,
                }
            }
        });

        Self {
            port,
            hits,
            stop,
            handle: Some(handle),
        }
    }

    fn base_url(&self) -> String {
        format!("http://127.0.0.1:{}", self.port)
    }
}

impl Drop for MockMetadataServer {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
    }
}

struct ServedRpc {
    port: u16,
    key: String,
    child: Child,
}

impl ServedRpc {
    fn start(data: &Path) -> Self {
        let settings =
            "\n1080\nfalse\nfalse\ntrue\nfalse\n\n\nfalse\ntrue\nfalse\nfalse\ncpu\nfalse\n\n";
        fs::write(data.join("settings"), settings).unwrap();
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        drop(listener);
        let mut child = bin_cmd(data)
            .args(["--serve", &port.to_string()])
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .expect("spawn --serve");
        let mut stdout = BufReader::new(child.stdout.take().unwrap());
        let mut line = String::new();
        stdout.read_line(&mut line).unwrap();
        assert!(
            line.trim().starts_with("http://127.0.0.1:"),
            "unexpected serve banner: {line:?}"
        );
        let key = fs::read_to_string(data.join("server.key"))
            .unwrap()
            .trim()
            .to_owned();
        Self { port, key, child }
    }

    fn post_raw(&self, path: &str, accept: &str, body: &Value) -> (u16, String, Vec<u8>) {
        let payload = body.to_string();
        let mut stream = TcpStream::connect(("127.0.0.1", self.port)).unwrap();
        stream
            .set_read_timeout(Some(Duration::from_secs(60)))
            .unwrap();
        let head = format!(
            "POST {path} HTTP/1.1\r\nHost: 127.0.0.1:{}\r\nAuthorization: Bearer {}\r\nAccept: {accept}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
            self.port,
            self.key,
            payload.len()
        );
        stream.write_all(head.as_bytes()).unwrap();
        stream.write_all(payload.as_bytes()).unwrap();
        let mut raw = Vec::new();
        stream.read_to_end(&mut raw).unwrap();
        let split = raw
            .windows(4)
            .position(|w| w == b"\r\n\r\n")
            .expect("HTTP header separator");
        let header_str = String::from_utf8_lossy(&raw[..split]).into_owned();
        let status = header_str
            .lines()
            .next()
            .and_then(|l| l.split_whitespace().nth(1))
            .and_then(|c| c.parse().ok())
            .unwrap_or(0);
        (status, header_str, raw[split + 4..].to_vec())
    }

    fn rpc(&self, method: &str, params: Value) -> Value {
        let (status, _, body) = self.post_raw(
            "/mcp",
            "application/json",
            &json!({"jsonrpc": "2.0", "id": 1, "method": method, "params": params}),
        );
        assert_eq!(status, 200);
        serde_json::from_slice(&body).unwrap()
    }

    fn handshake(&self) {
        let init = self.rpc(
            "initialize",
            json!({
                "protocolVersion": "2025-11-25",
                "clientInfo": {"name": "actor-director-e2e", "version": "1.0"},
                "capabilities": {}
            }),
        );
        assert!(init.get("result").is_some(), "{init}");
        let (status, _, _) = self.post_raw(
            "/mcp",
            "application/json",
            &json!({"jsonrpc": "2.0", "method": "notifications/initialized"}),
        );
        assert_eq!(status, 202);
    }
}

impl Drop for ServedRpc {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

#[test]
fn local_catalog_default_indexing_role_separation_and_streaming_every_match() {
    let scratch = ScratchDir::new("local-stream");
    let data = scratch.path.join("data");
    let root = scratch.path.join("library");
    fs::create_dir_all(&data).unwrap();
    fs::create_dir_all(&root).unwrap();

    // Real MP4 container with DIRECTOR + ACTOR tags.
    let dune = root.join("Dune (2021).mp4");
    fs::write(
        &dune,
        build_tagged_mp4(
            "Dune",
            "2021",
            &["Denis Villeneuve"],
            &["Timothée Chalamet", "Zendaya"],
        ),
    )
    .unwrap();

    // Real MKV container with DIRECTOR + ACTOR tags.
    let blade = root.join("Blade Runner 2049 (2017).mkv");
    fs::write(
        &blade,
        build_tagged_mkv(
            "Blade Runner 2049",
            &[
                ("DIRECTOR", "Denis Villeneuve"),
                ("ACTOR", "Ryan Gosling; Harrison Ford"),
            ],
        ),
    )
    .unwrap();

    // 22 additional library items with NFO sidecars to prove streaming returns EVERY match.
    for i in 0..22 {
        let path = root.join(format!("Archive Film {i:02} (2020).mkv"));
        fs::write(&path, format!("mkv-placeholder-{i}")).unwrap();
        fs::write(
            path.with_extension("nfo"),
            format!(
                "<movie><title>Archive Film {i:02}</title><year>2020</year><director>Denis Villeneuve</director><actor><name>Rebecca Ferguson</name><role>Lead</role></actor></movie>"
            ),
        )
        .unwrap();
    }

    // Configure an online mock server that MUST NOT be contacted during default local search.
    let mock = MockMetadataServer::start();
    let cfg_add = run_cli_json(
        &data,
        &[
            "--actor-director-tag-search",
            "sources",
            &json!({
                "source_action": "add",
                "source_name": "loopback_json",
                "source_url": format!("{}/search?actor={{actor}}&director={{director}}", mock.base_url()),
                "source_format": "json"
            })
            .to_string(),
        ],
    );
    assert_eq!(cfg_add["count"], 1);

    // 1. Local catalog default search by director: returns all 24 matching titles, zero online calls.
    let local = run_cli_json(
        &data,
        &[
            "--actor-director-tag-search",
            "search",
            &json!({
                "root": root.display().to_string(),
                "director": "Denis Villeneuve",
                "workers": 3
            })
            .to_string(),
        ],
    );
    assert_eq!(local["scope"], "local");
    assert_eq!(local["online_requested"], false);
    assert_eq!(local["online_status"], "disabled");
    assert_eq!(local["workers"], 3);
    assert_eq!(local["matched"], 24);
    assert_eq!(local["returned"], 24);
    assert_eq!(local["results"].as_array().unwrap().len(), 24);
    assert_eq!(
        mock.hits.load(Ordering::Relaxed),
        0,
        "default local catalog search must NOT contact online metadata sources"
    );

    // 2. Role preservation: searching actor="Denis Villeneuve" returns 0; actor="Zendaya" returns Dune only.
    let wrong_role = run_cli_json(
        &data,
        &[
            "--actor-director-tag-search",
            "search",
            &json!({
                "root": root.display().to_string(),
                "actor": "Denis Villeneuve"
            })
            .to_string(),
        ],
    );
    assert_eq!(wrong_role["matched"], 0);

    let zendaya = run_cli_json(
        &data,
        &[
            "--actor-director-tag-search",
            "search",
            &json!({
                "root": root.display().to_string(),
                "actor": "Zendaya"
            })
            .to_string(),
        ],
    );
    assert_eq!(zendaya["matched"], 1);
    assert_eq!(zendaya["results"][0]["title"], "Dune");
    assert_eq!(zendaya["results"][0]["directors"], json!(["Denis Villeneuve"]));

    // 3. CLI streaming mode (`stream: true`) emits NDJSON events for every single match + summary.
    let stream_out = bin_cmd(&data)
        .args([
            "--actor-director-tag-search",
            "search",
            &json!({
                "root": root.display().to_string(),
                "director": "Denis Villeneuve",
                "stream": true
            })
            .to_string(),
        ])
        .output()
        .unwrap();
    assert!(
        stream_out.status.success(),
        "streaming CLI failed: {}",
        String::from_utf8_lossy(&stream_out.stderr)
    );
    let stdout_str = String::from_utf8(stream_out.stdout).unwrap();
    let events: Vec<Value> = stdout_str
        .lines()
        .filter(|l| !l.trim().is_empty())
        .map(|l| serde_json::from_str(l).unwrap())
        .collect();
    let local_events = events
        .iter()
        .filter(|e| e["event"] == "local_match")
        .count();
    let summary_events = events.iter().filter(|e| e["event"] == "summary").count();
    assert_eq!(local_events, 24, "must stream every matching result");
    assert_eq!(summary_events, 1);
    assert_eq!(events.last().unwrap()["payload"]["matched"], 24);
}

#[test]
fn online_search_and_conflict_safe_credit_application_preserve_user_edits() {
    let scratch = ScratchDir::new("online-apply");
    let data = scratch.path.join("data");
    let root = scratch.path.join("library");
    fs::create_dir_all(&data).unwrap();
    fs::create_dir_all(&root).unwrap();

    let dune = root.join("Dune (2021).mkv");
    fs::write(&dune, b"dune-placeholder").unwrap();
    let arrival = root.join("Arrival (2016).mkv");
    fs::write(&arrival, b"arrival-placeholder").unwrap();

    let mock = MockMetadataServer::start();

    // Configure multiple metadata sources via CLI `sources` action (JSON, chunked NDJSON, XML NFO, Auth).
    for (name, path, fmt, auth_h, auth_t) in [
        ("ndjson_stream", "/stream.ndjson?actor={actor}", "ndjson", None, None),
        ("xml_catalog", "/catalog.xml", "xml_nfo", None, None),
        (
            "auth_catalog",
            "/auth?director={director}",
            "json",
            Some("X-Catalog-Token"),
            Some("secret-token-123"),
        ),
    ] {
        let mut req = json!({
            "source_action": "add",
            "source_name": name,
            "source_url": format!("{}{path}", mock.base_url()),
            "source_format": fmt
        });
        if let Some(h) = auth_h {
            req["source_auth_header"] = json!(h);
        }
        if let Some(t) = auth_t {
            req["source_auth_token"] = json!(t);
        }
        run_cli_json(&data, &["--actor-director-tag-search", "sources", &req.to_string()]);
    }

    // Listing sources must NOT leak secret auth tokens.
    let listed = run_cli_json(
        &data,
        &[
            "--actor-director-tag-search",
            "sources",
            &json!({"source_action": "list"}).to_string(),
        ],
    );
    assert_eq!(listed["count"], 3);
    let listed_text = listed.to_string();
    assert!(!listed_text.contains("secret-token-123"));

    // 1. Explicit user-triggered online_search against chunked NDJSON stream.
    let online_ndjson = run_cli_json(
        &data,
        &[
            "--actor-director-tag-search",
            "online_search",
            &json!({
                "root": root.display().to_string(),
                "actor": "Timothée Chalamet",
                "metadata_source": "ndjson_stream"
            })
            .to_string(),
        ],
    );
    assert_eq!(online_ndjson["matched"], 2);
    let dune_online = online_ndjson["results"]
        .as_array()
        .unwrap()
        .iter()
        .find(|r| r["title"] == "Dune")
        .expect("Dune online match");
    assert_eq!(
        dune_online["matching_local_paths"],
        json!([dune.display().to_string()])
    );

    // 2. Explicit online_search against XML NFO feed and Auth-protected JSON source.
    let online_xml = run_cli_json(
        &data,
        &[
            "--actor-director-tag-search",
            "online_search",
            &json!({
                "root": root.display().to_string(),
                "actor": "Amy Adams",
                "metadata_source": "xml_catalog"
            })
            .to_string(),
        ],
    );
    assert_eq!(online_xml["matched"], 1);
    assert_eq!(online_xml["results"][0]["title"], "Arrival");
    assert_eq!(
        online_xml["results"][0]["matching_local_paths"],
        json!([arrival.display().to_string()])
    );

    let online_auth = run_cli_json(
        &data,
        &[
            "--actor-director-tag-search",
            "online_search",
            &json!({
                "director": "Denis Villeneuve",
                "metadata_source": "auth_catalog"
            })
            .to_string(),
        ],
    );
    assert_eq!(online_auth["matched"], 1);
    assert_eq!(online_auth["results"][0]["title"], "Sicario");

    // 3. Apply selected online credits to unedited local item + write sibling NFO.
    let apply_fresh = run_cli_json(
        &data,
        &[
            "--actor-director-tag-search",
            "apply_credits",
            &json!({
                "root": root.display().to_string(),
                "item": dune.display().to_string(),
                "actor_credits": [
                    {"name": "Timothée Chalamet", "role": "Paul Atreides"},
                    {"name": "Zendaya", "role": "Chani"}
                ],
                "directors": ["Denis Villeneuve"],
                "metadata_source": "ndjson_stream",
                "write_nfo": true
            })
            .to_string(),
        ],
    );
    assert_eq!(apply_fresh["changed"], true);
    assert_eq!(apply_fresh["requires_confirmation"], false);
    assert_eq!(apply_fresh["actors"], json!(["Timothée Chalamet", "Zendaya"]));
    assert_eq!(apply_fresh["directors"], json!(["Denis Villeneuve"]));
    let nfo_text = fs::read_to_string(dune.with_extension("nfo")).unwrap();
    assert!(nfo_text.contains("<director>Denis Villeneuve</director>"));
    assert!(nfo_text.contains("<name>Timothée Chalamet</name>"));

    // Verify applied credits are immediately searchable in both actor_director_tag_search and library_search.
    let local_after = run_cli_json(
        &data,
        &[
            "--actor-director-tag-search",
            "search",
            &json!({"root": root.display().to_string(), "actor": "Zendaya"}).to_string(),
        ],
    );
    assert_eq!(local_after["matched"], 1);
    let lib_search_after = run_cli_json(
        &data,
        &[
            "--library-search",
            "search",
            &json!({"root": root.display().to_string(), "director": "Denis Villeneuve"}).to_string(),
        ],
    );
    assert_eq!(lib_search_after["matched"], 1);

    // 4. User edits credits manually -> marked as protected user edits.
    let user_edit = run_cli_json(
        &data,
        &[
            "--actor-director-tag-search",
            "edit_credits",
            &json!({
                "root": root.display().to_string(),
                "item": dune.display().to_string(),
                "actors": ["Timothée Chalamet", "Rebecca Ferguson"],
                "directors": ["Denis Villeneuve (Director Cut)"]
            })
            .to_string(),
        ],
    );
    assert_eq!(user_edit["user_edited_actors"], true);
    assert_eq!(user_edit["user_edited_directors"], true);

    // 5. Applying conflicting online credits under default policy MUST NOT overwrite silently!
    let blocked = run_cli_json(
        &data,
        &[
            "--actor-director-tag-search",
            "apply_credits",
            &json!({
                "root": root.display().to_string(),
                "item": dune.display().to_string(),
                "actors": ["Oscar Isaac"],
                "directors": ["Denis Villeneuve"],
                "metadata_source": "ndjson_stream"
            })
            .to_string(),
        ],
    );
    assert_eq!(blocked["requires_confirmation"], true);
    assert_eq!(blocked["changed"], false);
    assert_eq!(blocked["conflicts"].as_array().unwrap().len(), 2);
    assert_eq!(
        blocked["actors"],
        json!(["Timothée Chalamet", "Rebecca Ferguson"])
    );
    assert_eq!(
        blocked["directors"],
        json!(["Denis Villeneuve (Director Cut)"])
    );

    // 6. `merge_missing` preserves all user edits and adds only missing selected online credits.
    let merged = run_cli_json(
        &data,
        &[
            "--actor-director-tag-search",
            "apply_credits",
            &json!({
                "root": root.display().to_string(),
                "item": dune.display().to_string(),
                "actors": ["Timothée Chalamet", "Oscar Isaac"],
                "conflict_policy": "merge_missing",
                "metadata_source": "ndjson_stream"
            })
            .to_string(),
        ],
    );
    assert_eq!(merged["changed"], true);
    assert_eq!(merged["requires_confirmation"], false);
    assert_eq!(
        merged["actors"],
        json!(["Timothée Chalamet", "Rebecca Ferguson", "Oscar Isaac"])
    );
    assert_eq!(merged["user_edited_actors"], true);

    // 7. `overwrite_confirmed` with confirm_overwrite=false still refuses; with true replaces explicitly.
    let still_blocked = run_cli_json(
        &data,
        &[
            "--actor-director-tag-search",
            "apply_credits",
            &json!({
                "root": root.display().to_string(),
                "item": dune.display().to_string(),
                "directors": ["Denis Villeneuve"],
                "conflict_policy": "overwrite_confirmed",
                "confirm_overwrite": false
            })
            .to_string(),
        ],
    );
    assert_eq!(still_blocked["requires_confirmation"], true);
    assert_eq!(
        still_blocked["directors"],
        json!(["Denis Villeneuve (Director Cut)"])
    );

    let overwritten = run_cli_json(
        &data,
        &[
            "--actor-director-tag-search",
            "apply_credits",
            &json!({
                "root": root.display().to_string(),
                "item": dune.display().to_string(),
                "directors": ["Denis Villeneuve"],
                "conflict_policy": "overwrite_confirmed",
                "confirm_overwrite": true
            })
            .to_string(),
        ],
    );
    assert_eq!(overwritten["overwritten_user_edits"], true);
    assert_eq!(overwritten["directors"], json!(["Denis Villeneuve"]));
}

#[test]
fn served_rpc_streaming_and_scoped_failure_isolation_and_widget_diagnostics() {
    let scratch = ScratchDir::new("served-rpc");
    let data = scratch.path.join("data");
    let root = scratch.path.join("library");
    fs::create_dir_all(&data).unwrap();
    fs::create_dir_all(&root).unwrap();

    for (name, dir, actor) in [
        ("Dune (2021).mp4", "Denis Villeneuve", "Timothée Chalamet"),
        ("Arrival (2016).mp4", "Denis Villeneuve", "Amy Adams"),
        ("Sicario (2015).mp4", "Denis Villeneuve", "Emily Blunt"),
    ] {
        fs::write(
            root.join(name),
            build_tagged_mp4(name.split(" (").next().unwrap(), "2020", &[dir], &[actor]),
        )
        .unwrap();
    }

    let mock = MockMetadataServer::start();
    let rpc = ServedRpc::start(&data);
    rpc.handshake();

    // 1. tools/list advertises strict actor_director_tag_search schema.
    let tools = rpc.rpc("tools/list", json!({}));
    let tool = tools["result"]["tools"]
        .as_array()
        .unwrap()
        .iter()
        .find(|t| t["name"] == "actor_director_tag_search")
        .expect("actor_director_tag_search served in tools/list");
    assert_eq!(tool["inputSchema"]["additionalProperties"], json!(false));

    // 2. Ordinary success via MCP tools/call (local default + explicit online combined).
    let combined = rpc.rpc(
        "tools/call",
        json!({
            "name": "actor_director_tag_search",
            "arguments": {
                "action": "search",
                "root": root.display().to_string(),
                "director": "Denis Villeneuve",
                "online": true,
                "source_url": format!("{}/stream.ndjson", mock.base_url()),
                "source_format": "ndjson",
                "workers": 2
            }
        }),
    );
    assert_eq!(combined["result"]["isError"], false, "{combined}");
    let sc = &combined["result"]["structuredContent"];
    assert_eq!(sc["scope"], "local+online");
    assert_eq!(sc["matched"], 3);
    assert_eq!(sc["online_matched"], 2);
    assert_eq!(sc["streamed_count"], 5);

    // 3. Served MCP SSE streaming (`POST /mcp` with `Accept: text/event-stream`).
    let (sse_status, sse_headers, sse_body) = rpc.post_raw(
        "/mcp",
        "text/event-stream",
        &json!({
            "jsonrpc": "2.0",
            "id": 42,
            "method": "tools/call",
            "params": {
                "name": "actor_director_tag_search",
                "arguments": {
                    "action": "search",
                    "root": root.display().to_string(),
                    "director": "Denis Villeneuve"
                }
            }
        }),
    );
    assert_eq!(sse_status, 200);
    assert!(
        sse_headers.to_ascii_lowercase().contains("text/event-stream"),
        "{sse_headers}"
    );
    let sse_text = String::from_utf8(sse_body).unwrap();
    let local_progress_count = sse_text.matches("\"event\":\"local_match\"").count();
    assert_eq!(local_progress_count, 3, "SSE must stream every local match: {sse_text}");
    assert!(sse_text.contains("\"id\":42"), "SSE must end with final JSON-RPC reply");

    // 4. Dedicated NDJSON streaming route (`POST /stream/actor_director_tag_search`).
    let (nd_status, nd_headers, nd_body) = rpc.post_raw(
        "/stream/actor_director_tag_search",
        "application/x-ndjson",
        &json!({
            "action": "search",
            "root": root.display().to_string(),
            "director": "Denis Villeneuve",
            "online": true,
            "source_url": format!("{}/stream.ndjson", mock.base_url())
        }),
    );
    assert_eq!(nd_status, 200);
    assert!(
        nd_headers.to_ascii_lowercase().contains("application/x-ndjson"),
        "{nd_headers}"
    );
    let nd_events: Vec<Value> = String::from_utf8(nd_body)
        .unwrap()
        .lines()
        .filter(|l| !l.trim().is_empty())
        .map(|l| serde_json::from_str(l).unwrap())
        .collect();
    assert_eq!(
        nd_events.iter().filter(|e| e["event"] == "local_match").count(),
        3
    );
    assert_eq!(
        nd_events.iter().filter(|e| e["event"] == "online_match").count(),
        2
    );
    assert_eq!(
        nd_events.iter().filter(|e| e["event"] == "summary").count(),
        1
    );

    // 5. Scoped failure isolation:
    // (a) Combined search with a failing 503 online source STILL returns all local matches + source_errors.
    let degraded = rpc.rpc(
        "tools/call",
        json!({
            "name": "actor_director_tag_search",
            "arguments": {
                "action": "search",
                "root": root.display().to_string(),
                "director": "Denis Villeneuve",
                "online": true,
                "source_url": format!("{}/fail", mock.base_url())
            }
        }),
    );
    assert_eq!(degraded["result"]["isError"], false, "{degraded}");
    let degraded_sc = &degraded["result"]["structuredContent"];
    assert_eq!(degraded_sc["matched"], 3);
    assert_eq!(degraded_sc["online_status"], "error");
    assert_eq!(degraded_sc["source_errors"].as_array().unwrap().len(), 1);

    // (b) Explicit online_search targeting 503 fails truthfully and locally.
    let failed_online = rpc.rpc(
        "tools/call",
        json!({
            "name": "actor_director_tag_search",
            "arguments": {
                "action": "online_search",
                "director": "Denis Villeneuve",
                "source_url": format!("{}/fail", mock.base_url())
            }
        }),
    );
    assert_eq!(failed_online["result"]["isError"], true, "{failed_online}");

    // (c) Immediately subsequent unrelated RPC and local search remain completely healthy.
    let jobs = rpc.rpc("tools/call", json!({"name": "list_jobs", "arguments": {}}));
    assert_eq!(jobs["result"]["isError"], false, "{jobs}");
    let local_again = rpc.rpc(
        "actor_director_tag_search",
        json!({
            "action": "search",
            "root": root.display().to_string(),
            "actor": "Amy Adams"
        }),
    );
    assert_eq!(local_again["result"]["matched"], 1, "{local_again}");

    // 6. Real --widget-diagnostics check passes cleanly.
    let diag = bin_cmd(&data).arg("--widget-diagnostics").output().unwrap();
    assert!(
        diag.status.success(),
        "--widget-diagnostics failed:\nstdout: {}\nstderr: {}",
        String::from_utf8_lossy(&diag.stdout),
        String::from_utf8_lossy(&diag.stderr)
    );
}

/// Multi-threaded loopback HTTP/1.1 metadata server that enforces a real
/// concurrency rendezvous across simultaneous connections so sequential
/// fetching would time out while concurrent fetching completes immediately.
struct ConcurrentBarrierServer {
    port: u16,
    stop: Arc<AtomicBool>,
    peak_in_flight: Arc<AtomicUsize>,
    handle: Option<thread::JoinHandle<()>>,
}

impl ConcurrentBarrierServer {
    fn start(required_concurrent: usize) -> Self {
        use std::sync::{Condvar, Mutex};

        let listener = TcpListener::bind("127.0.0.1:0").expect("bind loopback");
        listener.set_nonblocking(true).unwrap();
        let port = listener.local_addr().unwrap().port();
        let stop = Arc::new(AtomicBool::new(false));
        let stop_bg = stop.clone();
        let peak_in_flight = Arc::new(AtomicUsize::new(0));
        let peak_bg = peak_in_flight.clone();
        let rendezvous = Arc::new((Mutex::new((0usize, 0usize, 0usize)), Condvar::new()));
        let rv_bg = rendezvous.clone();

        let handle = thread::spawn(move || {
            let mut conns = Vec::new();
            while !stop_bg.load(Ordering::Relaxed) {
                match listener.accept() {
                    Ok((mut stream, _)) => {
                        let rv = rv_bg.clone();
                        let peak = peak_bg.clone();
                        conns.push(thread::spawn(move || {
                            let _ = stream.set_read_timeout(Some(Duration::from_secs(5)));
                            let mut buf = [0u8; 4096];
                            let n = stream.read(&mut buf).unwrap_or(0);
                            let req_text = String::from_utf8_lossy(&buf[..n]);
                            let path = req_text
                                .lines()
                                .next()
                                .and_then(|l| l.split_whitespace().nth(1))
                                .unwrap_or("/");
                            assert!(
                                !req_text.to_ascii_lowercase().contains("user-agent:"),
                                "metadata request must omit User-Agent header: {req_text}"
                            );

                            if path.starts_with("/fail") {
                                let resp = "HTTP/1.1 503 Service Unavailable\r\nContent-Length: 11\r\nConnection: close\r\n\r\nunavailable";
                                let _ = stream.write_all(resp.as_bytes());
                                return;
                            }

                            let is_barrier = path.starts_with("/barrier/");
                            if is_barrier {
                                let (lock, cvar) = &*rv;
                                let mut guard = lock.lock().unwrap();
                                // tuple = (in_flight, arrived_in_gen, generation)
                                guard.0 += 1;
                                peak.fetch_max(guard.0, Ordering::AcqRel);
                                let my_gen = guard.2;
                                guard.1 += 1;
                                if guard.1 >= required_concurrent {
                                    guard.2 += 1;
                                    guard.1 = 0;
                                    cvar.notify_all();
                                } else {
                                    let deadline =
                                        std::time::Instant::now() + Duration::from_secs(4);
                                    while guard.2 == my_gen {
                                        let now = std::time::Instant::now();
                                        if now >= deadline {
                                            break;
                                        }
                                        let (next_g, _) =
                                            cvar.wait_timeout(guard, deadline - now).unwrap();
                                        guard = next_g;
                                    }
                                }
                                let reached = guard.2 > my_gen;
                                drop(guard);
                                if !reached {
                                    let resp = "HTTP/1.1 504 Gateway Timeout\r\nContent-Length: 14\r\nConnection: close\r\n\r\nnot concurrent";
                                    let _ = stream.write_all(resp.as_bytes());
                                    let mut g = lock.lock().unwrap();
                                    g.0 = g.0.saturating_sub(1);
                                    return;
                                }
                                // Stagger completion in reverse order (alpha slowest, gamma fastest)
                                // so deterministic result ordering is actively tested.
                                if path.contains("alpha") {
                                    thread::sleep(Duration::from_millis(60));
                                } else if path.contains("beta") {
                                    thread::sleep(Duration::from_millis(25));
                                }
                            }

                            if path.contains("gamma") {
                                let xml = r#"<?xml version="1.0" encoding="UTF-8"?>
<movies>
  <movie>
    <id>gamma-1</id>
    <title>Sicario</title>
    <year>2015</year>
    <director>Denis Villeneuve</director>
    <actor><name>Emily Blunt</name><role>Kate Macer</role></actor>
  </movie>
</movies>"#;
                                let resp = format!(
                                    "HTTP/1.1 200 OK\r\nContent-Type: application/xml\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                                    xml.len(),
                                    xml
                                );
                                let _ = stream.write_all(resp.as_bytes());
                            } else if path.contains("beta") {
                                let line = json!({
                                    "id": "beta-1",
                                    "title": "Blade Runner 2049",
                                    "year": 2017,
                                    "directors": ["Denis Villeneuve"],
                                    "actors": [{"name": "Ryan Gosling", "role": "K"}]
                                })
                                .to_string();
                                let payload = format!("{line}\n");
                                let resp = format!(
                                    "HTTP/1.1 200 OK\r\nContent-Type: application/x-ndjson\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                                    payload.len(),
                                    payload
                                );
                                let _ = stream.write_all(resp.as_bytes());
                            } else {
                                let body = json!({
                                    "results": [{
                                        "id": "alpha-1",
                                        "title": "Dune",
                                        "year": 2021,
                                        "directors": ["Denis Villeneuve"],
                                        "actors": [{"name": "Timothée Chalamet", "role": "Paul Atreides"}]
                                    }]
                                })
                                .to_string();
                                let resp = format!(
                                    "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                                    body.len(),
                                    body
                                );
                                let _ = stream.write_all(resp.as_bytes());
                            }

                            if is_barrier {
                                let (lock, _) = &*rv;
                                let mut g = lock.lock().unwrap();
                                g.0 = g.0.saturating_sub(1);
                            }
                        }));
                    }
                    Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                        thread::sleep(Duration::from_millis(5));
                    }
                    Err(_) => break,
                }
            }
            for h in conns {
                let _ = h.join();
            }
        });

        Self {
            port,
            stop,
            peak_in_flight,
            handle: Some(handle),
        }
    }

    fn base_url(&self) -> String {
        format!("http://127.0.0.1:{}", self.port)
    }
}

impl Drop for ConcurrentBarrierServer {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
    }
}

#[test]
fn concurrent_multi_source_fetching_cli_rpc_and_scoped_failure_isolation() {
    let scratch = ScratchDir::new("concurrent-e2e");
    let data = scratch.path.join("data");
    let root = scratch.path.join("library");
    fs::create_dir_all(&data).unwrap();
    fs::create_dir_all(&root).unwrap();

    fs::write(
        root.join("Dune (2021).mp4"),
        build_tagged_mp4("Dune", "2021", &["Denis Villeneuve"], &["Timothée Chalamet"]),
    )
    .unwrap();

    // 1. Default multicore concurrent fetching (no explicit workers or source_workers):
    // uses a 2-source barrier so it proves default concurrency on any >= 2-core host.
    let cores = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1);
    if cores >= 2 {
        let default_server = ConcurrentBarrierServer::start(2);
        let default_online = run_cli_json(
            &data,
            &[
                "--actor-director-tag-search",
                "online_search",
                &json!({
                    "director": "Denis Villeneuve",
                    "metadata_sources": [
                        format!("{}/barrier/alpha", default_server.base_url()),
                        format!("{}/barrier/beta", default_server.base_url())
                    ]
                })
                .to_string(),
            ],
        );
        assert_eq!(default_online["online_status"], "queried");
        assert_eq!(default_online["matched"], 2);
        assert!(
            default_online["source_workers"].as_u64().unwrap() >= 2,
            "default multicore mode must allocate >= 2 source workers: {default_online}"
        );
        assert!(
            default_online["peak_concurrent_sources"].as_u64().unwrap() >= 2,
            "{default_online}"
        );
        assert!(
            default_server.peak_in_flight.load(Ordering::Acquire) >= 2,
            "server must observe >= 2 simultaneous requests under default multicore workers"
        );
        let titles: Vec<&str> = default_online["results"]
            .as_array()
            .unwrap()
            .iter()
            .map(|r| r["title"].as_str().unwrap())
            .collect();
        assert_eq!(titles, vec!["Dune", "Blade Runner 2049"]);
    }

    // 2. Configure 4 enabled sources in settings (alpha JSON, broken 503, beta NDJSON, gamma XML)
    // and verify concurrent fetching, uncapped explicit worker count, deterministic order, and
    // scoped failure isolation across CLI and served RPC (tools/call + NDJSON + SSE).
    let server = ConcurrentBarrierServer::start(3);
    for (name, route, fmt) in [
        ("alpha_json", "/barrier/alpha", "json"),
        ("broken_503", "/fail/503", "json"),
        ("beta_ndjson", "/barrier/beta", "ndjson"),
        ("gamma_xml", "/barrier/gamma", "xml_nfo"),
    ] {
        run_cli_json(
            &data,
            &[
                "--actor-director-tag-search",
                "sources",
                &json!({
                    "source_action": "add",
                    "source_name": name,
                    "source_url": format!("{}{route}", server.base_url()),
                    "source_format": fmt
                })
                .to_string(),
            ],
        );
    }

    // CLI combined local + concurrent online search with explicit uncapped source_workers=12.
    let cli_partial = run_cli_json(
        &data,
        &[
            "--actor-director-tag-search",
            "search",
            &json!({
                "root": root.display().to_string(),
                "director": "Denis Villeneuve",
                "online": true,
                "source_workers": 12
            })
            .to_string(),
        ],
    );
    assert_eq!(cli_partial["scope"], "local+online");
    assert_eq!(cli_partial["online_status"], "partial");
    assert_eq!(cli_partial["source_workers"], 12);
    assert_eq!(cli_partial["active_source_workers"], 4);
    assert!(
        cli_partial["peak_concurrent_sources"].as_u64().unwrap() >= 3,
        "{cli_partial}"
    );
    assert!(
        server.peak_in_flight.load(Ordering::Acquire) >= 3,
        "server must observe >= 3 simultaneous connections"
    );
    assert_eq!(cli_partial["matched"], 1);
    assert_eq!(cli_partial["online_matched"], 3);
    assert_eq!(cli_partial["source_errors"].as_array().unwrap().len(), 1);
    assert_eq!(cli_partial["source_errors"][0]["source"], "broken_503");
    let online_titles: Vec<&str> = cli_partial["online_results"]
        .as_array()
        .unwrap()
        .iter()
        .map(|r| r["title"].as_str().unwrap())
        .collect();
    assert_eq!(
        online_titles,
        vec!["Dune", "Blade Runner 2049", "Sicario"],
        "deterministic configured source order must be preserved"
    );
    assert_eq!(
        cli_partial["online_results"][0]["matching_local_paths"],
        json!([root.join("Dune (2021).mp4").display().to_string()])
    );

    // Compare deterministic output between serial (source_workers=1) and concurrent (source_workers=3)
    // on fast non-barrier routes.
    let fast_sources = json!([
        format!("{}/fast/alpha", server.base_url()),
        format!("{}/fail/503", server.base_url()),
        format!("{}/fast/beta", server.base_url()),
        format!("{}/fast/gamma", server.base_url())
    ]);
    let serial_cmp = run_cli_json(
        &data,
        &[
            "--actor-director-tag-search",
            "online_search",
            &json!({
                "director": "Denis Villeneuve",
                "metadata_sources": fast_sources,
                "source_workers": 1
            })
            .to_string(),
        ],
    );
    let parallel_cmp = run_cli_json(
        &data,
        &[
            "--actor-director-tag-search",
            "online_search",
            &json!({
                "director": "Denis Villeneuve",
                "metadata_sources": fast_sources,
                "source_workers": 3
            })
            .to_string(),
        ],
    );
    assert_eq!(serial_cmp["results"], parallel_cmp["results"]);
    assert_eq!(serial_cmp["source_errors"], parallel_cmp["source_errors"]);
    assert_eq!(serial_cmp["active_source_workers"], 1);
    assert_eq!(parallel_cmp["active_source_workers"], 3);

    // 3. Served RPC concurrent multi-source fetch + NDJSON streaming + scoped failure isolation.
    let rpc = ServedRpc::start(&data);
    rpc.handshake();

    let rpc_call = rpc.rpc(
        "tools/call",
        json!({
            "name": "actor_director_tag_search",
            "arguments": {
                "action": "online_search",
                "root": root.display().to_string(),
                "director": "Denis Villeneuve",
                "source_workers": 4
            }
        }),
    );
    assert_eq!(rpc_call["result"]["isError"], false, "{rpc_call}");
    let sc = &rpc_call["result"]["structuredContent"];
    assert_eq!(sc["online_status"], "partial");
    assert_eq!(sc["matched"], 3);
    assert_eq!(sc["source_workers"], 4);
    assert_eq!(sc["active_source_workers"], 4);
    assert!(sc["peak_concurrent_sources"].as_u64().unwrap() >= 3, "{sc}");
    assert_eq!(sc["source_errors"].as_array().unwrap().len(), 1);
    assert_eq!(sc["source_errors"][0]["source"], "broken_503");

    // Dedicated NDJSON streaming route with explicit metadata_sources + uncapped source_workers=16.
    let (nd_status, _, nd_body) = rpc.post_raw(
        "/stream/actor_director_tag_search",
        "application/x-ndjson",
        &json!({
            "action": "online_search",
            "director": "Denis Villeneuve",
            "metadata_sources": ["alpha_json", "broken_503", "beta_ndjson", "gamma_xml"],
            "source_workers": 16
        }),
    );
    assert_eq!(nd_status, 200);
    let nd_events: Vec<Value> = String::from_utf8(nd_body)
        .unwrap()
        .lines()
        .filter(|l| !l.trim().is_empty())
        .map(|l| serde_json::from_str(l).unwrap())
        .collect();
    assert_eq!(
        nd_events.iter().filter(|e| e["event"] == "online_match").count(),
        3
    );
    assert_eq!(
        nd_events.iter().filter(|e| e["event"] == "source_error").count(),
        1
    );
    let summary = nd_events
        .iter()
        .find(|e| e["event"] == "summary")
        .expect("summary event");
    assert_eq!(summary["payload"]["source_workers"], 16);
    assert_eq!(summary["payload"]["active_source_workers"], 4);
    assert!(
        summary["payload"]["peak_concurrent_sources"]
            .as_u64()
            .unwrap()
            >= 3
    );

    // Scoped all-sources-fail error must fail truthfully and locally without impacting server readiness.
    let all_fail = rpc.rpc(
        "tools/call",
        json!({
            "name": "actor_director_tag_search",
            "arguments": {
                "action": "online_search",
                "director": "Denis Villeneuve",
                "metadata_sources": [
                    format!("{}/fail/1", server.base_url()),
                    format!("{}/fail/2", server.base_url())
                ],
                "source_workers": 2
            }
        }),
    );
    assert_eq!(all_fail["result"]["isError"], true, "{all_fail}");

    // Immediately subsequent unrelated RPC and local search remain healthy.
    let jobs = rpc.rpc("tools/call", json!({"name": "list_jobs", "arguments": {}}));
    assert_eq!(jobs["result"]["isError"], false, "{jobs}");
    let local_again = rpc.rpc(
        "actor_director_tag_search",
        json!({
            "action": "search",
            "root": root.display().to_string(),
            "director": "Denis Villeneuve"
        }),
    );
    assert_eq!(local_again["result"]["matched"], 1, "{local_again}");
}

#[test]
fn metadata_credential_protection_saves_reloads_migrates_masks_uses_and_isolates_failures() {
    let scratch = ScratchDir::new("cred-protection");
    let data = scratch.path.join("data");
    let root = scratch.path.join("library");
    fs::create_dir_all(&data).unwrap();
    fs::create_dir_all(&root).unwrap();

    fs::write(
        root.join("Arrival (2016).mp4"),
        build_tagged_mp4("Arrival", "2016", &["Denis Villeneuve"], &["Amy Adams"]),
    )
    .unwrap();

    let mock = MockMetadataServer::start();
    let secret = "secret-token-123";

    // -----------------------------------------------------------------------
    // 1. Saving, masking, reloading, preserving on update, and using via CLI
    // -----------------------------------------------------------------------
    let added = run_cli_json(
        &data,
        &[
            "--actor-director-tag-search",
            "sources",
            &json!({
                "source_action": "add",
                "source_name": "auth_catalog",
                "source_url": format!("{}/auth?director={{director}}", mock.base_url()),
                "source_format": "json",
                "source_auth_header": "X-Catalog-Token",
                "source_auth_token": secret
            })
            .to_string(),
        ],
    );
    assert_eq!(added["credential_protection"], "encrypted_vault");
    assert_eq!(added["sources"][0]["has_auth_token"], true);
    assert!(!added.to_string().contains(secret), "sources add echoed secret");

    // Add a second unauthenticated source alongside the authenticated one.
    run_cli_json(
        &data,
        &[
            "--actor-director-tag-search",
            "sources",
            &json!({
                "source_action": "add",
                "source_name": "public_catalog",
                "source_url": format!("{}/catalog.xml", mock.base_url()),
                "source_format": "xml_nfo"
            })
            .to_string(),
        ],
    );

    // Neither studio.json nor the encrypted vault on disk may contain plaintext secret.
    let studio_on_disk = fs::read_to_string(data.join("studio.json")).unwrap();
    assert!(
        !studio_on_disk.contains(secret),
        "studio.json leaked plaintext token: {studio_on_disk}"
    );
    assert!(studio_on_disk.contains("has_auth_token"));
    let vault_path = data.join("secrets").join("metadata_credentials.vault");
    assert!(vault_path.is_file(), "encrypted credential vault must exist");
    let vault_raw = fs::read(&vault_path).unwrap();
    assert!(
        !String::from_utf8_lossy(&vault_raw).contains(secret),
        "vault file on disk must be encrypted and never contain plaintext token"
    );

    // CLI --settings-get and --settings-describe must never echo the token.
    let got_setting = run_cli_json(&data, &["--settings-get", "library.credits.sources_json"]);
    assert!(
        !got_setting.to_string().contains(secret),
        "--settings-get leaked plaintext token"
    );
    let described = run_cli_json(&data, &["--settings-describe"]);
    assert!(
        !described.to_string().contains(secret),
        "--settings-describe leaked plaintext token"
    );

    // CLI --settings-set must reject plaintext auth_token without echoing it.
    let bad_set = bin_cmd(&data)
        .args([
            "--settings-set",
            &format!(
                "library.credits.sources_json=[{{\"name\":\"auth_catalog\",\"url_template\":\"{}/auth\",\"auth_token\":\"{secret}\"}}]",
                mock.base_url()
            ),
        ])
        .output()
        .unwrap();
    assert!(!bad_set.status.success(), "--settings-set must refuse plaintext auth_token");
    assert!(
        !String::from_utf8_lossy(&bad_set.stderr).contains(secret)
            && !String::from_utf8_lossy(&bad_set.stdout).contains(secret),
        "--settings-set error echoed plaintext token"
    );

    // Updating another field on the source without re-entering source_auth_token preserves it.
    let updated = run_cli_json(
        &data,
        &[
            "--actor-director-tag-search",
            "sources",
            &json!({
                "source_action": "add",
                "source_name": "auth_catalog",
                "source_url": format!("{}/auth?director={{director}}", mock.base_url()),
                "source_format": "json",
                "source_auth_header": "X-Catalog-Token",
                "timeout_ms": 9000
            })
            .to_string(),
        ],
    );
    assert_eq!(updated["sources"][0]["has_auth_token"], true);
    assert!(!updated.to_string().contains(secret));

    // Fresh CLI process reloads from encrypted vault and authenticates to the real HTTP server.
    let online_auth = run_cli_json(
        &data,
        &[
            "--actor-director-tag-search",
            "online_search",
            &json!({
                "director": "Denis Villeneuve",
                "metadata_source": "auth_catalog"
            })
            .to_string(),
        ],
    );
    assert_eq!(online_auth["matched"], 1);
    assert_eq!(online_auth["results"][0]["title"], "Sicario");
    assert!(!online_auth.to_string().contains(secret));

    // -----------------------------------------------------------------------
    // 2. Served RPC (MCP + JSON-RPC) writeOnly schema, masking, refusal, usage
    // -----------------------------------------------------------------------
    let rpc = ServedRpc::start(&data);
    rpc.handshake();

    let tools = rpc.rpc("tools/list", json!({}));
    let tool = tools["result"]["tools"]
        .as_array()
        .unwrap()
        .iter()
        .find(|t| t["name"] == "actor_director_tag_search")
        .expect("actor_director_tag_search in tools/list");
    assert_eq!(
        tool["inputSchema"]["properties"]["source_auth_token"]["writeOnly"],
        json!(true)
    );
    assert_eq!(
        tool["inputSchema"]["properties"]["auth_token"]["writeOnly"],
        json!(true)
    );

    // MCP settings_get, JSON-RPC settings.get, and settings.describe never echo the secret.
    let mcp_get = rpc.rpc(
        "tools/call",
        json!({"name": "settings_get", "arguments": {"key": "library.credits.sources_json"}}),
    );
    assert_eq!(mcp_get["result"]["isError"], false, "{mcp_get}");
    assert!(!mcp_get.to_string().contains(secret));

    let rpc_get = rpc.rpc("settings.get", json!({"key": "library.credits.sources_json"}));
    assert!(!rpc_get.to_string().contains(secret));

    let rpc_desc = rpc.rpc("settings.describe", json!({}));
    assert!(!rpc_desc.to_string().contains(secret));

    // MCP settings_set and JSON-RPC settings.set refuse plaintext auth_token without echoing it.
    let mcp_bad_set = rpc.rpc(
        "tools/call",
        json!({
            "name": "settings_set",
            "arguments": {
                "key": "library.credits.sources_json",
                "value": json!([{
                    "name": "auth_catalog",
                    "url_template": format!("{}/auth", mock.base_url()),
                    "auth_token": secret
                }]).to_string()
            }
        }),
    );
    assert_eq!(mcp_bad_set["result"]["isError"], true, "{mcp_bad_set}");
    assert!(!mcp_bad_set.to_string().contains(secret));

    // Served RPC online_search authenticates using the saved protected credential.
    let rpc_auth = rpc.rpc(
        "tools/call",
        json!({
            "name": "actor_director_tag_search",
            "arguments": {
                "action": "online_search",
                "director": "Denis Villeneuve",
                "metadata_source": "auth_catalog"
            }
        }),
    );
    assert_eq!(rpc_auth["result"]["isError"], false, "{rpc_auth}");
    assert_eq!(
        rpc_auth["result"]["structuredContent"]["results"][0]["title"],
        "Sicario"
    );
    assert!(!rpc_auth.to_string().contains(secret));

    // -----------------------------------------------------------------------
    // 3. Scoped failure isolation: tampered vault fails ONLY authenticated source
    // -----------------------------------------------------------------------
    let mut tampered: Value = serde_json::from_slice(&fs::read(&vault_path).unwrap()).unwrap();
    tampered["ciphertext"] = json!("AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA=");
    fs::write(&vault_path, serde_json::to_vec(&tampered).unwrap()).unwrap();

    // Targeted authenticated online_search fails cleanly with a scoped error and zero secret leak.
    let failed_auth = rpc.rpc(
        "tools/call",
        json!({
            "name": "actor_director_tag_search",
            "arguments": {
                "action": "online_search",
                "director": "Denis Villeneuve",
                "metadata_source": "auth_catalog"
            }
        }),
    );
    assert_eq!(failed_auth["result"]["isError"], true, "{failed_auth}");
    assert!(!failed_auth.to_string().contains(secret));
    assert!(
        failed_auth.to_string().contains("authentication failed"),
        "expected decryption failure message: {failed_auth}"
    );

    // Combined local + online search across both sources still returns local AND public_catalog
    // results while recording ONLY auth_catalog in source_errors!
    let partial = rpc.rpc(
        "tools/call",
        json!({
            "name": "actor_director_tag_search",
            "arguments": {
                "action": "search",
                "root": root.display().to_string(),
                "director": "Denis Villeneuve",
                "online": true
            }
        }),
    );
    assert_eq!(partial["result"]["isError"], false, "{partial}");
    let sc = &partial["result"]["structuredContent"];
    assert_eq!(sc["matched"], 1, "local catalog search must remain intact: {sc}");
    assert_eq!(
        sc["online_matched"], 1,
        "unauthenticated public_catalog must still succeed: {sc}"
    );
    assert_eq!(sc["online_status"], "partial");
    assert_eq!(sc["source_errors"].as_array().unwrap().len(), 1);
    assert_eq!(sc["source_errors"][0]["source"], "auth_catalog");
    assert!(!sc.to_string().contains(secret));

    // Unrelated RPC settings_get remains completely healthy.
    let unrelated = rpc.rpc("settings.get", json!({"key": "library.credits.timeout_ms"}));
    assert!(unrelated.get("error").is_none(), "{unrelated}");

    drop(rpc);

    // -----------------------------------------------------------------------
    // 4. Lossless automatic migration of legacy plaintext credentials on disk
    // -----------------------------------------------------------------------
    let mig_data = scratch.path.join("legacy-data");
    fs::create_dir_all(&mig_data).unwrap();
    let legacy_sources = json!([
        {
            "name": "public_keep",
            "url_template": format!("{}/catalog.xml", mock.base_url()),
            "format": "xml_nfo",
            "enabled": true
        },
        {
            "name": "legacy_auth",
            "url_template": format!("{}/auth?director={{director}}", mock.base_url()),
            "format": "json",
            "auth_header": "X-Catalog-Token",
            "auth_token": secret,
            "timeout_ms": 8000,
            "enabled": true
        }
    ])
    .to_string();
    let legacy_studio = json!({
        "mode": "standard",
        "profile": {},
        "overrides": {
            "library.credits.sources_json": legacy_sources
        }
    });
    fs::write(
        mig_data.join("studio.json"),
        serde_json::to_string_pretty(&legacy_studio).unwrap(),
    )
    .unwrap();

    // First settings read triggers lossless migration and never echoes the legacy token.
    let migrated_get = run_cli_json(&mig_data, &["--settings-get", "library.credits.sources_json"]);
    assert!(!migrated_get.to_string().contains(secret));
    let migrated_studio_on_disk = fs::read_to_string(mig_data.join("studio.json")).unwrap();
    assert!(
        !migrated_studio_on_disk.contains(secret),
        "migrated studio.json must not retain plaintext auth_token"
    );
    assert!(migrated_studio_on_disk.contains("public_keep"));
    assert!(migrated_studio_on_disk.contains("legacy_auth"));

    // Both the migrated authenticated source AND the existing unauthenticated source work.
    let migrated_auth = run_cli_json(
        &mig_data,
        &[
            "--actor-director-tag-search",
            "online_search",
            &json!({
                "director": "Denis Villeneuve",
                "metadata_source": "legacy_auth"
            })
            .to_string(),
        ],
    );
    assert_eq!(migrated_auth["matched"], 1);
    assert_eq!(migrated_auth["results"][0]["title"], "Sicario");
    assert!(!migrated_auth.to_string().contains(secret));

    let migrated_public = run_cli_json(
        &mig_data,
        &[
            "--actor-director-tag-search",
            "online_search",
            &json!({
                "actor": "Amy Adams",
                "metadata_source": "public_keep"
            })
            .to_string(),
        ],
    );
    assert_eq!(migrated_public["matched"], 1);
    assert_eq!(migrated_public["results"][0]["title"], "Arrival");

    // clear_auth_token revokes the saved credential without removing the source.
    let cleared = run_cli_json(
        &mig_data,
        &[
            "--actor-director-tag-search",
            "sources",
            &json!({
                "source_action": "add",
                "source_name": "legacy_auth",
                "source_url": format!("{}/auth?director={{director}}", mock.base_url()),
                "source_format": "json",
                "source_auth_header": "X-Catalog-Token",
                "clear_auth_token": true
            })
            .to_string(),
        ],
    );
    let legacy_entry = cleared["sources"]
        .as_array()
        .unwrap()
        .iter()
        .find(|s| s["name"] == "legacy_auth")
        .unwrap();
    assert_eq!(legacy_entry["has_auth_token"], false);
}
