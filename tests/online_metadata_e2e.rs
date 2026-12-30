//! Online metadata lookup, artwork and sidecar metadata, driven through the
//! shipped binary - `--online-metadata` on the command line and the served
//! MCP `tools/call` envelope - against an in-house local test server that
//! answers the standard movie and television metadata service protocol.

use serde_json::{json, Value};
use std::{
    fs,
    io::{BufRead, BufReader, Read, Write},
    net::{TcpListener, TcpStream},
    path::{Path, PathBuf},
    process::{Child, Command, Stdio},
    sync::{
        atomic::{AtomicU64, Ordering},
        Arc, Mutex,
    },
    thread::JoinHandle,
    time::{Duration, SystemTime, UNIX_EPOCH},
};

/// The actions the operation accepts, mirrored here so the wire schema and
/// the widget declaration are checked against the same fixed list.
const ACTIONS: [&str; 6] = ["status", "search", "match", "fetch", "write", "rename"];
const KINDS: [&str; 3] = ["movie", "tvshow", "episode"];

/// The credential the tests hand to the operation. No answer, sidecar file
/// or error message may ever name it.
const CREDENTIAL: &str = "s3cr3t-service-key";

/// How the local test server answers.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Answer {
    /// The ordinary answers.
    Normal,
    /// The service refuses the credential.
    Refused,
    /// The service answers with something that is not the expected JSON.
    Malformed,
    /// The service answers with an error status.
    Broken,
    /// A title answer names a private artwork address.
    PrivateArtwork,
    /// An artwork response ends before its declared body is complete.
    IncompleteArtwork,
    /// A search answer contains the numeric film title.
    NumericTitle,
}

/// The behaviour of the local test server.
#[derive(Clone, Copy)]
struct Behaviour {
    answer: Answer,
    /// True when the search answers with two equally scored candidates.
    ambiguous: bool,
}

impl Default for Behaviour {
    fn default() -> Self {
        Self {
            answer: Answer::Normal,
            ambiguous: false,
        }
    }
}

/// The in-house local test server that answers the metadata service
/// protocol and serves the artwork.
struct TestService {
    port: u16,
    requests: Arc<Mutex<Vec<String>>>,
    behaviour: Arc<Mutex<Behaviour>>,
    handle: Option<JoinHandle<()>>,
}

impl TestService {
    fn start() -> Self {
        Self::start_with(false)
    }

    /// Start the service, optionally answering with an ambiguous search.
    fn start_with(ambiguous: bool) -> Self {
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind the local test service");
        let port = listener
            .local_addr()
            .expect("the local test service address")
            .port();
        let requests = Arc::new(Mutex::new(Vec::new()));
        let behaviour = Arc::new(Mutex::new(Behaviour {
            answer: Answer::Normal,
            ambiguous,
        }));
        let served = requests.clone();
        let served_behaviour = behaviour.clone();
        let handle = std::thread::spawn(move || {
            for stream in listener.incoming() {
                let Ok(stream) = stream else { continue };
                let requests = served.clone();
                let behaviour = served_behaviour.clone();
                std::thread::spawn(move || {
                    serve_one(stream, &requests, &behaviour);
                });
            }
        });
        Self {
            port,
            requests,
            behaviour,
            handle: Some(handle),
        }
    }

    /// The address of the service.
    fn endpoint(&self) -> String {
        format!("http://127.0.0.1:{}", self.port)
    }

    /// The address the artwork is served from.
    fn image_base(&self) -> String {
        format!("http://127.0.0.1:{}/art", self.port)
    }

    fn set(&self, behaviour: Behaviour) {
        *self.behaviour.lock().expect("the behaviour lock") = behaviour;
    }

    /// Every request line the service has answered.
    fn requests(&self) -> Vec<String> {
        self.requests.lock().expect("the request lock").clone()
    }
}

impl Drop for TestService {
    fn drop(&mut self) {
        // The listener thread ends when the process ends; the handle is left
        // alone so the test does not wait on a blocked accept.
        let _ = self.handle.take();
    }
}

/// Answer one request on the local test service.
fn serve_one(
    mut stream: TcpStream,
    requests: &Arc<Mutex<Vec<String>>>,
    behaviour: &Arc<Mutex<Behaviour>>,
) {
    let _ = stream.set_read_timeout(Some(Duration::from_secs(30)));
    let mut raw = Vec::new();
    let mut chunk = [0u8; 4096];
    let header_end = loop {
        if let Some(position) = raw.windows(4).position(|window| window == b"\r\n\r\n") {
            break position;
        }
        match stream.read(&mut chunk) {
            Ok(0) => return,
            Ok(read) => raw.extend_from_slice(&chunk[..read]),
            Err(_) => return,
        }
    };
    let head = String::from_utf8_lossy(&raw[..header_end]).into_owned();
    let request_line = head.lines().next().unwrap_or("").to_owned();
    let credential_seen = head
        .lines()
        .any(|line| line.to_ascii_lowercase().starts_with("authorization:"));
    requests
        .lock()
        .expect("the request lock")
        .push(request_line.clone());
    let behaviour = *behaviour.lock().expect("the behaviour lock");
    let target = request_line.split_whitespace().nth(1).unwrap_or("/");
    let path = target.split('?').next().unwrap_or("/");
    let query = target.split_once('?').map(|(_, query)| query).unwrap_or("");

    let (status, content_type, body) = match behaviour.answer {
        Answer::Refused => (401u16, "text/plain", b"unauthorised".to_vec()),
        Answer::Broken => (503u16, "text/plain", b"unavailable".to_vec()),
        Answer::Malformed => (200u16, "application/json", b"{ this is not json".to_vec()),
        Answer::Normal => {
            if path.starts_with("/art/") {
                (200u16, "image/png", png_fixture(4, 4))
            } else if path == "/3/search/movie" || path == "/3/search/tv" {
                (
                    200u16,
                    "application/json",
                    search_answer(behaviour.ambiguous).into_bytes(),
                )
            } else if path.starts_with("/3/tv/") && path.contains("/season/") {
                (200u16, "application/json", episode_answer().into_bytes())
            } else if path.starts_with("/3/movie/") {
                (200u16, "application/json", movie_answer().into_bytes())
            } else if path.starts_with("/3/tv/") {
                (200u16, "application/json", show_answer().into_bytes())
            } else {
                (404u16, "text/plain", b"no such resource".to_vec())
            }
        }
        Answer::PrivateArtwork => {
            let mut answer: Value = serde_json::from_str(&movie_answer()).unwrap();
            answer["poster_url"] = json!("http://127.0.0.2:80/private-poster.png");
            answer.as_object_mut().unwrap().remove("poster_path");
            (200u16, "application/json", answer.to_string().into_bytes())
        }
        Answer::IncompleteArtwork => {
            if path.starts_with("/art/") {
                (200u16, "image/png", b"partial-image".to_vec())
            } else if path.starts_with("/3/movie/") {
                (200u16, "application/json", movie_answer().into_bytes())
            } else {
                (
                    200u16,
                    "application/json",
                    search_answer(behaviour.ambiguous).into_bytes(),
                )
            }
        }
        Answer::NumericTitle => (
            200u16,
            "application/json",
            json!({
                "results": [{
                    "id": 917,
                    "title": "1917",
                    "original_title": "1917",
                    "release_date": "2019-12-25"
                }]
            })
            .to_string()
            .into_bytes(),
        ),
    };
    let _ = credential_seen;
    let header = format!(
        "HTTP/1.1 {status} X\r\nContent-Type: {content_type}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
        if behaviour.answer == Answer::IncompleteArtwork && path.starts_with("/art/") {
            body.len() + 25
        } else {
            body.len()
        }
    );
    let _ = stream.write_all(header.as_bytes());
    let _ = stream.write_all(&body);
    let _ = stream.flush();
    let _ = query;
}

/// The search answer. The ambiguous answer offers two candidates that score
/// the same, so the operation must leave the choice to the user.
fn search_answer(ambiguous: bool) -> String {
    let first = json!({
        "id": 101,
        "title": "The Long Voyage",
        "original_title": "The Long Voyage",
        "release_date": "1972-03-24",
        "overview": "A ship crosses the ocean and survives.",
        "poster_path": "/poster.png",
        "backdrop_path": "/fanart.png",
        "vote_average": 8.2
    });
    let second = json!({
        "id": 102,
        "title": "The Long Voyage",
        "original_title": "The Long Voyage",
        "release_date": "1972-09-10",
        "overview": "A second voyage with the same name.",
        "poster_path": "/poster.png",
        "backdrop_path": "/fanart.png",
        "vote_average": 7.4
    });
    let results = if ambiguous {
        json!([first, second])
    } else {
        json!([first])
    };
    json!({"results": results, "total_results": 1}).to_string()
}

/// The movie detail answer.
fn movie_answer() -> String {
    json!({
        "id": 101,
        "title": "Salt & Stone <Voyage>",
        "original_title": "Salt & Stone",
        "release_date": "1972-03-24",
        "overview": "A ship crosses the ocean & survives.",
        "poster_path": "/poster.png",
        "backdrop_path": "/fanart.png",
        "genres": [{"id": 1, "name": "Drama"}, {"id": 2, "name": "Adventure"}],
        "production_companies": [{"name": "Harbour Films"}],
        "credits": {
            "cast": [{"name": "Ada Reed", "character": "Captain"}],
            "crew": [{"name": "Bo Lane", "job": "Director"}]
        },
        "vote_average": 8.2,
        "certification": "PG"
    })
    .to_string()
}

/// The television detail answer.
fn show_answer() -> String {
    json!({
        "id": 201,
        "name": "Harbour Lights",
        "original_name": "Harbour Lights",
        "first_air_date": "1984-05-06",
        "overview": "A lighthouse keeps a dangerous shore.",
        "poster_path": "/poster.png",
        "backdrop_path": "/fanart.png",
        "genres": [{"id": 3, "name": "Drama"}],
        "networks": [{"name": "Coastal Television"}],
        "vote_average": 7.9
    })
    .to_string()
}

/// The detail answer of one selected episode.
fn episode_answer() -> String {
    json!({
        "id": 404,
        "name": "The Missing Signal",
        "air_date": "2021-11-09",
        "season_number": 3,
        "episode_number": 7,
        "overview": "A signal returns after years of silence.",
        "still_path": "/episode.png",
        "vote_average": 8.4
    })
    .to_string()
}

// ---------------------------------------------------------------------------
// Picture fixture builder
// ---------------------------------------------------------------------------

fn crc32(data: &[u8]) -> u32 {
    let mut table = [0u32; 256];
    for index in 0..256u32 {
        let mut value = index;
        for _ in 0..8 {
            value = if value & 1 != 0 {
                0xEDB8_8320 ^ (value >> 1)
            } else {
                value >> 1
            };
        }
        table[index as usize] = value;
    }
    let mut crc = 0xFFFF_FFFFu32;
    for byte in data {
        crc = table[((crc ^ *byte as u32) & 0xFF) as usize] ^ (crc >> 8);
    }
    !crc
}

fn adler32(data: &[u8]) -> u32 {
    let (mut a, mut b) = (1u32, 0u32);
    for byte in data {
        a = (a + *byte as u32) % 65521;
        b = (b + a) % 65521;
    }
    (b << 16) | a
}

fn write_png_chunk(out: &mut Vec<u8>, kind: &[u8; 4], payload: &[u8]) {
    out.extend_from_slice(&(payload.len() as u32).to_be_bytes());
    out.extend_from_slice(kind);
    out.extend_from_slice(payload);
    let mut crc_input = kind.to_vec();
    crc_input.extend_from_slice(payload);
    out.extend_from_slice(&crc32(&crc_input).to_be_bytes());
}

fn zlib_stored(raw: &[u8]) -> Vec<u8> {
    let mut out = vec![0x78, 0x01];
    let mut offset = 0;
    while offset < raw.len() {
        let take = (raw.len() - offset).min(65535);
        let last = offset + take >= raw.len();
        out.push(if last { 1 } else { 0 });
        out.extend_from_slice(&(take as u16).to_le_bytes());
        out.extend_from_slice(&(!take as u16).to_le_bytes());
        out.extend_from_slice(&raw[offset..offset + take]);
        offset += take;
    }
    out.extend_from_slice(&adler32(raw).to_be_bytes());
    out
}

fn png_fixture(width: u32, height: u32) -> Vec<u8> {
    let row = width as usize * 3;
    let mut raw = Vec::with_capacity((row + 1) * height as usize);
    for y in 0..height {
        raw.push(0u8);
        for x in 0..row {
            raw.push(((x + y as usize) % 251) as u8);
        }
    }
    let mut out = vec![0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A];
    let mut ihdr = Vec::with_capacity(13);
    ihdr.extend_from_slice(&width.to_be_bytes());
    ihdr.extend_from_slice(&height.to_be_bytes());
    ihdr.push(8);
    ihdr.push(2);
    ihdr.extend_from_slice(&[0, 0, 0]);
    write_png_chunk(&mut out, b"IHDR", &ihdr);
    write_png_chunk(&mut out, b"IDAT", &zlib_stored(&raw));
    write_png_chunk(&mut out, b"IEND", &[]);
    out
}

// ---------------------------------------------------------------------------
// Scratch material
// ---------------------------------------------------------------------------

struct ScratchDir {
    root: PathBuf,
    data: PathBuf,
}

impl ScratchDir {
    fn new(tag: &str) -> Self {
        static SEQ: AtomicU64 = AtomicU64::new(1);
        let seq = SEQ.fetch_add(1, Ordering::Relaxed);
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_nanos();
        let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("bloat")
            .join("tmp")
            .join(format!(
                "online-metadata-harness-{tag}-{}-{seq}-{nanos}",
                std::process::id()
            ));
        let data = root.join("data");
        fs::create_dir_all(&data).unwrap();
        Self { root, data }
    }

    fn data(&self) -> &Path {
        &self.data
    }

    /// Create a media folder holding one media file.
    fn media_folder(&self, name: &str) -> PathBuf {
        let folder = self.root.join(name);
        fs::create_dir_all(&folder).unwrap();
        fs::write(folder.join("playable-media.wav"), playable_wav_fixture()).unwrap();
        folder
    }
}

/// A one-second mono PCM wave file that can be played without an external
/// generator or codec process.
fn playable_wav_fixture() -> Vec<u8> {
    let sample_rate = 8_000u32;
    let channels = 1u16;
    let bits_per_sample = 16u16;
    let sample_bytes =
        sample_rate as usize * usize::from(channels) * usize::from(bits_per_sample / 8);
    let mut wave = Vec::with_capacity(44 + sample_bytes);
    wave.extend_from_slice(b"RIFF");
    wave.extend_from_slice(&(36u32 + sample_bytes as u32).to_le_bytes());
    wave.extend_from_slice(b"WAVEfmt ");
    wave.extend_from_slice(&16u32.to_le_bytes());
    wave.extend_from_slice(&1u16.to_le_bytes());
    wave.extend_from_slice(&channels.to_le_bytes());
    wave.extend_from_slice(&sample_rate.to_le_bytes());
    wave.extend_from_slice(
        &(sample_rate * u32::from(channels) * u32::from(bits_per_sample / 8)).to_le_bytes(),
    );
    wave.extend_from_slice(&(channels * (bits_per_sample / 8)).to_le_bytes());
    wave.extend_from_slice(&bits_per_sample.to_le_bytes());
    wave.extend_from_slice(b"data");
    wave.extend_from_slice(&(sample_bytes as u32).to_le_bytes());
    wave.resize(44 + sample_bytes, 0);
    wave
}

impl Drop for ScratchDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.root);
    }
}

fn bin_cmd(data_dir: &Path) -> Command {
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_disc-library"));
    cmd.env("DISC_LIBRARY_DATA", data_dir);
    cmd
}

fn parse_stdout(output: &std::process::Output) -> Value {
    let stdout = String::from_utf8_lossy(&output.stdout);
    serde_json::from_str(&stdout).unwrap_or_else(|error| {
        panic!(
            "stdout was not JSON ({error}): {stdout}\nstderr: {}",
            String::from_utf8_lossy(&output.stderr)
        )
    })
}

fn cli_ok(data_dir: &Path, request: &Value) -> Value {
    let output = bin_cmd(data_dir)
        .args(["--online-metadata", &request.to_string()])
        .output()
        .expect("run disc-library --online-metadata");
    assert!(
        output.status.success(),
        "expected success for {request}, stderr: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    parse_stdout(&output)
}

fn cli_err(data_dir: &Path, request: &Value) -> String {
    let output = bin_cmd(data_dir)
        .args(["--online-metadata", &request.to_string()])
        .output()
        .expect("run disc-library --online-metadata");
    assert!(
        !output.status.success(),
        "expected a failure for {request}, stdout: {}",
        String::from_utf8_lossy(&output.stdout)
    );
    format!(
        "{}{}",
        String::from_utf8_lossy(&output.stderr),
        String::from_utf8_lossy(&output.stdout)
    )
}

/// The request the tests send, with the service the local test server runs.
fn make_request(service: &TestService, action: &str) -> Value {
    json!({
        "action": action,
        "enabled": true,
        "endpoint": service.endpoint(),
        "credential": CREDENTIAL,
        "image_base": service.image_base(),
        "timeout_ms": 20000
    })
}

// ---------------------------------------------------------------------------
// Served RPC harness
// ---------------------------------------------------------------------------

struct ServeHarness {
    child: Child,
    port: u16,
    key: String,
}

impl ServeHarness {
    fn start(data_dir: &Path) -> Self {
        fs::create_dir_all(data_dir).unwrap();
        // The served bridge only answers peers once the MCP switch is on.
        let mut rows = [""; 11];
        rows[9] = "true";
        fs::write(data_dir.join("settings"), rows.join("\n")).unwrap();
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        drop(listener);
        let mut child = bin_cmd(data_dir)
            .args(["--serve", &port.to_string()])
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .expect("spawn disc-library --serve");
        let mut line = String::new();
        BufReader::new(child.stdout.take().unwrap())
            .read_line(&mut line)
            .unwrap();
        assert!(
            line.starts_with("http://127.0.0.1:"),
            "unexpected --serve startup banner: {line:?}"
        );
        let key = fs::read_to_string(data_dir.join("server.key")).unwrap();
        Self { child, port, key }
    }

    fn raw_rpc(&self, payload: Value) -> Value {
        let body = payload.to_string();
        let mut stream = TcpStream::connect(("127.0.0.1", self.port)).unwrap();
        stream
            .set_read_timeout(Some(Duration::from_secs(120)))
            .unwrap();
        write!(
            stream,
            "POST /mcp HTTP/1.1\r\nHost: 127.0.0.1:{}\r\nAuthorization: Bearer {}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
            self.port,
            self.key.trim(),
            body.len(),
            body
        )
        .unwrap();
        let mut resp = Vec::new();
        stream.read_to_end(&mut resp).unwrap();
        let sep = resp
            .windows(4)
            .position(|w| w == b"\r\n\r\n")
            .expect("HTTP header separator");
        serde_json::from_slice(&resp[sep + 4..]).expect("JSON-RPC response body")
    }

    fn call_tool(&self, name: &str, arguments: Value) -> Value {
        let reply = self.raw_rpc(json!({
            "jsonrpc": "2.0",
            "id": 1,
            "method": "tools/call",
            "params": {"name": name, "arguments": arguments},
        }));
        assert!(
            reply.get("error").is_none(),
            "unexpected RPC protocol error: {reply}"
        );
        reply["result"].clone()
    }

    fn list_tools(&self) -> Value {
        let reply = self.raw_rpc(json!({
            "jsonrpc": "2.0",
            "id": 1,
            "method": "tools/list",
            "params": {},
        }));
        assert!(
            reply.get("error").is_none(),
            "unexpected RPC protocol error: {reply}"
        );
        reply["result"]["tools"].clone()
    }
}

impl Drop for ServeHarness {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

fn rpc_error_text(result: &Value) -> String {
    result["content"]
        .as_array()
        .and_then(|items| items.first())
        .and_then(|item| item["text"].as_str())
        .unwrap_or_default()
        .to_string()
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[test]
fn the_status_action_reports_the_service_without_naming_the_credential() {
    let service = TestService::start();
    let scratch = ScratchDir::new("status");
    let mut request = make_request(&service, "status");
    request["endpoint"] = json!(service.endpoint());
    let answer = cli_ok(scratch.data(), &request);
    assert_eq!(answer["enabled"], json!(true));
    assert_eq!(answer["credential_present"], json!(true));
    assert_eq!(answer["credential_mode"], json!("query"));
    assert_eq!(answer["ready"], json!(true));
    let rendered = answer.to_string();
    assert!(
        !rendered.contains(CREDENTIAL),
        "the status answer named the credential: {rendered}"
    );
}

#[test]
fn the_search_action_lists_the_candidates_the_service_offers() {
    let service = TestService::start();
    let scratch = ScratchDir::new("search");
    let mut request = make_request(&service, "search");
    request["title"] = json!("The Long Voyage");
    request["year"] = json!(1972);
    let answer = cli_ok(scratch.data(), &request);
    assert_eq!(answer["action"], json!("search"));
    assert_eq!(answer["count"], json!(1));
    let candidate = &answer["candidates"][0];
    assert_eq!(candidate["id"], json!("101"));
    assert_eq!(candidate["title"], json!("The Long Voyage"));
    assert_eq!(candidate["year"], json!(1972));
    assert!(candidate["score"].as_f64().unwrap_or(0.0) > 0.9);
    // The credential travels in the query, never in the answer.
    let request_line = service
        .requests()
        .into_iter()
        .find(|line| line.contains("/3/search/movie"))
        .expect("the search request");
    assert!(
        request_line.contains("api_key="),
        "the search request carried no credential: {request_line}"
    );
    assert!(!answer.to_string().contains(CREDENTIAL));
}

#[test]
fn the_match_action_chooses_only_when_the_choice_is_unambiguous() {
    let service = TestService::start();
    let scratch = ScratchDir::new("match");
    let folder = scratch.media_folder("The Long Voyage (1972)");

    let mut request = make_request(&service, "match");
    request["source"] = json!(folder.to_string_lossy());
    let answer = cli_ok(scratch.data(), &request);
    assert_eq!(answer["automatic"], json!(true));
    assert_eq!(answer["selected"]["id"], json!("101"));

    service.set(Behaviour {
        answer: Answer::Normal,
        ambiguous: true,
    });
    let answer = cli_ok(scratch.data(), &request);
    assert_eq!(answer["automatic"], json!(false));
    assert!(
        answer["selected"].is_null(),
        "a choice was made for the user"
    );
    assert_eq!(answer["count"], json!(2));
    assert!(
        answer["reason"]
            .as_str()
            .unwrap_or_default()
            .contains("needs a choice"),
        "unexpected reason: {answer}"
    );
}

#[test]
fn a_numeric_title_matches_a_playable_media_folder() {
    let service = TestService::start();
    service.set(Behaviour {
        answer: Answer::NumericTitle,
        ambiguous: false,
    });
    let scratch = ScratchDir::new("numeric-title");
    let folder = scratch.media_folder("1917");
    let mut request = make_request(&service, "match");
    request["source"] = json!(folder.to_string_lossy());
    let answer = cli_ok(scratch.data(), &request);
    assert_eq!(answer["title"], json!("1917"));
    assert_eq!(answer["selected"]["id"], json!("917"));
    assert_eq!(answer["selected"]["title"], json!("1917"));
}

#[test]
fn the_fetch_action_returns_the_chosen_description() {
    let service = TestService::start();
    let scratch = ScratchDir::new("fetch");
    let mut request = make_request(&service, "fetch");
    request["id"] = json!("101");
    let answer = cli_ok(scratch.data(), &request);
    let metadata = &answer["metadata"];
    assert_eq!(metadata["title"], json!("Salt & Stone <Voyage>"));
    assert_eq!(metadata["year"], json!(1972));
    assert_eq!(
        metadata["plot"],
        json!("A ship crosses the ocean & survives.")
    );
    assert_eq!(metadata["genre"], json!(["Drama", "Adventure"]));
    assert_eq!(metadata["studio"], json!("Harbour Films"));
    assert_eq!(metadata["director"], json!(["Bo Lane"]));
    assert_eq!(metadata["actors"][0]["name"], json!("Ada Reed"));
    assert_eq!(metadata["actors"][0]["role"], json!("Captain"));
    assert_eq!(metadata["rating"], json!(8.2));
    assert_eq!(metadata["mpaa"], json!("PG"));
    assert_eq!(
        metadata["poster"],
        json!(format!("{}/poster.png", service.image_base()))
    );
    assert!(!answer.to_string().contains(CREDENTIAL));
}

#[test]
fn the_write_action_takes_the_title_the_service_offers_when_the_match_is_unambiguous() {
    let service = TestService::start();
    let scratch = ScratchDir::new("write-match");
    let folder = scratch.media_folder("The Long Voyage (1972)");
    let mut request = make_request(&service, "write");
    // No candidate is named, so the service is asked and the answer is taken
    // because one candidate leads the rest.
    request["title"] = json!("The Long Voyage");
    request["year"] = json!(1972);
    request["source"] = json!(folder.to_string_lossy());
    let answer = cli_ok(scratch.data(), &request);
    assert_eq!(answer["metadata"]["title"], json!("Salt & Stone <Voyage>"));
    let nfo = folder.join("The Long Voyage (1972).nfo");
    assert!(
        nfo.is_file(),
        "the sidecar metadata was not written: {nfo:?}"
    );
    let text = fs::read_to_string(&nfo).unwrap();
    assert!(
        text.contains("Salt &amp; Stone &lt;Voyage&gt;"),
        "the sidecar metadata was not escaped: {text}"
    );
    assert!(service
        .requests()
        .iter()
        .any(|line| line.contains("/3/search/movie")));
    assert!(service
        .requests()
        .iter()
        .any(|line| line.contains("/3/movie/101")));
}

#[test]
fn the_write_action_asks_for_a_choice_when_the_match_is_ambiguous() {
    let service = TestService::start_with(true);
    let scratch = ScratchDir::new("write-ambiguous");
    let folder = scratch.media_folder("The Long Voyage (1972)");
    let mut request = make_request(&service, "write");
    request["title"] = json!("The Long Voyage");
    request["year"] = json!(1972);
    request["source"] = json!(folder.to_string_lossy());
    let message = cli_err(scratch.data(), &request);
    assert!(
        message.contains("needs a choice"),
        "the ambiguous match was not reported: {message}"
    );
    assert!(
        !folder.join("The Long Voyage (1972).nfo").exists(),
        "the metadata was written although the match was ambiguous"
    );
}

#[test]
fn the_automatic_choice_follows_the_threshold_the_user_sets() {
    let service = TestService::start();
    let scratch = ScratchDir::new("write-threshold");
    let folder = scratch.media_folder("The Long Voyage (1972)");
    let mut request = make_request(&service, "write");
    // The wanted title is close to the one the service offers but not the
    // same, so the score stays under the default threshold.
    request["title"] = json!("Long Voyage");
    request["year"] = json!(1972);
    request["source"] = json!(folder.to_string_lossy());
    let message = cli_err(scratch.data(), &request);
    assert!(
        message.contains("needs a choice"),
        "the score under the default threshold was still chosen: {message}"
    );

    // Lowering the threshold lets the same answer through.
    let other = ScratchDir::new("write-threshold-low");
    let folder = other.media_folder("The Long Voyage (1972)");
    let mut request = make_request(&service, "write");
    request["title"] = json!("Long Voyage");
    request["year"] = json!(1972);
    request["source"] = json!(folder.to_string_lossy());
    request["auto_score"] = json!(80);
    let answer = cli_ok(other.data(), &request);
    assert_eq!(answer["metadata"]["title"], json!("Salt & Stone <Voyage>"));
}

#[test]
fn the_fetch_action_reads_a_television_description() {
    let service = TestService::start();
    let scratch = ScratchDir::new("fetch-tv");
    let mut request = make_request(&service, "fetch");
    request["kind"] = json!("tvshow");
    request["id"] = json!("201");
    let answer = cli_ok(scratch.data(), &request);
    assert_eq!(answer["metadata"]["title"], json!("Harbour Lights"));
    assert_eq!(answer["metadata"]["year"], json!(1984));
    assert_eq!(answer["metadata"]["studio"], json!("Coastal Television"));
    assert!(service
        .requests()
        .iter()
        .any(|line| line.contains("/3/tv/201")));
}

#[test]
fn episode_fetch_write_and_rename_keep_episode_and_show_metadata_distinct() {
    let service = TestService::start();
    let scratch = ScratchDir::new("episode");
    let mut request = make_request(&service, "fetch");
    request["kind"] = json!("episode");
    request["id"] = json!("201");
    request["season"] = json!(3);
    request["episode"] = json!(7);

    let answer = cli_ok(scratch.data(), &request);
    assert_eq!(answer["metadata"]["title"], json!("The Missing Signal"));
    assert_eq!(answer["metadata"]["showtitle"], json!("Harbour Lights"));
    assert_eq!(answer["metadata"]["season"], json!(3));
    assert_eq!(answer["metadata"]["episode"], json!(7));
    let requests = service.requests();
    assert!(requests
        .iter()
        .any(|line| line.contains("/3/tv/201/season/3/episode/7")));
    assert!(requests.iter().any(|line| line.contains("/3/tv/201")));

    let folder = scratch.media_folder("Harbour Lights S03E07");
    request["action"] = json!("write");
    request["source"] = json!(folder.to_string_lossy());
    request["artwork"] = json!(false);
    let written = cli_ok(scratch.data(), &request);
    assert_eq!(written["metadata"]["title"], json!("The Missing Signal"));
    assert_eq!(written["metadata"]["showtitle"], json!("Harbour Lights"));
    let sidecars: Vec<PathBuf> = fs::read_dir(&folder)
        .unwrap()
        .filter_map(Result::ok)
        .map(|entry| entry.path())
        .filter(|path| path.extension().is_some_and(|extension| extension == "nfo"))
        .collect();
    assert_eq!(
        sidecars.len(),
        1,
        "unexpected episode sidecars: {sidecars:?}"
    );
    let sidecar = fs::read_to_string(&sidecars[0]).unwrap();
    assert!(
        sidecar.contains("The Missing Signal"),
        "missing episode title: {sidecar}"
    );
    assert!(
        sidecar.contains("Harbour Lights"),
        "missing show title: {sidecar}"
    );

    request["action"] = json!("rename");
    request.as_object_mut().unwrap().remove("artwork");
    let renamed = cli_ok(scratch.data(), &request);
    assert_eq!(renamed["result"]["renamed"], json!(true));
    let target = PathBuf::from(renamed["result"]["target"].as_str().unwrap());
    assert!(target
        .file_name()
        .unwrap()
        .to_string_lossy()
        .contains("The Missing Signal"));
    assert!(target.join("playable-media.wav").is_file());
}

#[test]
fn the_write_action_saves_the_metadata_and_the_artwork_beside_the_media() {
    let service = TestService::start();
    let scratch = ScratchDir::new("write");
    let folder = scratch.media_folder("The Long Voyage (1972)");
    let mut request = make_request(&service, "write");
    request["id"] = json!("101");
    request["source"] = json!(folder.to_string_lossy());
    request["target"] = json!("kodi");
    let answer = cli_ok(scratch.data(), &request);
    // The name a title takes drops the characters that cannot sit in a file
    // name, so the angle brackets of the title are not part of it.
    assert_eq!(answer["file_stem"], json!("Salt & Stone Voyage (1972)"));

    let nfo = folder.join("The Long Voyage (1972).nfo");
    assert!(
        nfo.is_file(),
        "the sidecar metadata was not written: {nfo:?}"
    );
    let text = fs::read_to_string(&nfo).unwrap();
    assert!(
        text.starts_with("<?xml"),
        "the sidecar metadata is not a document: {text}"
    );
    assert!(
        text.contains("<movie>"),
        "unexpected sidecar metadata: {text}"
    );
    // The title carries an ampersand and angle brackets, so the document must
    // escape them.
    assert!(
        text.contains("Salt &amp; Stone &lt;Voyage&gt;"),
        "the sidecar metadata was not escaped: {text}"
    );
    assert!(
        text.contains("<year>1972</year>"),
        "unexpected sidecar metadata: {text}"
    );
    assert!(
        text.contains("A ship crosses the ocean &amp; survives."),
        "the plot was not escaped: {text}"
    );
    assert!(
        text.contains("<thumb aspect=\"poster\">"),
        "the poster reference is missing: {text}"
    );
    assert!(
        text.contains("<fanart>"),
        "the fan artwork reference is missing: {text}"
    );
    // The credential never reaches the sidecar file.
    assert!(
        !text.contains(CREDENTIAL),
        "the sidecar metadata named the credential: {text}"
    );

    // The artwork sits beside the media.
    let poster = folder.join("poster.png");
    let fanart = folder.join("fanart.png");
    assert!(poster.is_file(), "the poster was not saved: {poster:?}");
    assert!(
        fanart.is_file(),
        "the fan artwork was not saved: {fanart:?}"
    );
    assert_eq!(fs::read(&poster).unwrap(), png_fixture(4, 4));
    assert!(service
        .requests()
        .iter()
        .any(|line| line.contains("/art/poster.png")));
}

#[test]
fn the_write_action_keeps_an_existing_file_until_the_user_allows_the_replace() {
    let service = TestService::start();
    let scratch = ScratchDir::new("write-collision");
    let folder = scratch.media_folder("The Long Voyage (1972)");
    let nfo = folder.join("The Long Voyage (1972).nfo");
    fs::write(&nfo, "an earlier document").unwrap();

    let mut request = make_request(&service, "write");
    request["id"] = json!("101");
    request["source"] = json!(folder.to_string_lossy());
    request["collision"] = json!("overwrite");
    let failure = cli_err(scratch.data(), &request);
    assert!(
        failure.contains("overwrite"),
        "the overwrite was not refused: {failure}"
    );
    assert_eq!(fs::read_to_string(&nfo).unwrap(), "an earlier document");

    // Without the overwrite the file is left alone and the write is skipped.
    let mut request = make_request(&service, "write");
    request["id"] = json!("101");
    request["source"] = json!(folder.to_string_lossy());
    request["collision"] = json!("skip");
    let answer = cli_ok(scratch.data(), &request);
    assert!(!answer["result"]["written"]
        .as_array()
        .unwrap()
        .iter()
        .any(|path| path.as_str().unwrap_or_default().ends_with(".nfo")));
    assert_eq!(fs::read_to_string(&nfo).unwrap(), "an earlier document");

    // With the overwrite the file is replaced.
    let mut request = make_request(&service, "write");
    request["id"] = json!("101");
    request["source"] = json!(folder.to_string_lossy());
    request["collision"] = json!("overwrite");
    request["overwrite"] = json!(true);
    cli_ok(scratch.data(), &request);
    assert_ne!(fs::read_to_string(&nfo).unwrap(), "an earlier document");
}

#[test]
fn the_write_action_previews_without_writing_anything() {
    let service = TestService::start();
    let scratch = ScratchDir::new("write-dry-run");
    let folder = scratch.media_folder("The Long Voyage (1972)");
    fs::write(
        folder.join("The Long Voyage (1972).nfo"),
        "existing sidecar",
    )
    .unwrap();
    fs::write(folder.join("poster.png"), "existing poster").unwrap();
    fs::write(folder.join("fanart.png"), "existing fanart").unwrap();
    let mut request = make_request(&service, "write");
    request["id"] = json!("101");
    request["source"] = json!(folder.to_string_lossy());
    request["dry_run"] = json!(true);
    request["collision"] = json!("rename");
    let answer = cli_ok(scratch.data(), &request);
    assert_eq!(answer["result"]["dry_run"], json!(true));
    let written: Vec<String> = answer["result"]["written"]
        .as_array()
        .unwrap()
        .iter()
        .filter_map(Value::as_str)
        .map(str::to_owned)
        .collect();
    assert!(
        written.iter().any(|name| name.ends_with("poster (1).png")),
        "poster preview omitted its collision name: {written:?}"
    );
    assert!(
        written.iter().any(|name| name.ends_with("fanart (1).png")),
        "fanart preview omitted its collision name: {written:?}"
    );
    assert!(
        written
            .iter()
            .any(|name| name.ends_with("The Long Voyage (1972) (1).nfo")),
        "NFO preview omitted its collision name: {written:?}"
    );
    assert_eq!(
        fs::read_to_string(folder.join("The Long Voyage (1972).nfo")).unwrap(),
        "existing sidecar"
    );
    assert_eq!(
        fs::read_to_string(folder.join("poster.png")).unwrap(),
        "existing poster"
    );
    assert_eq!(
        fs::read_to_string(folder.join("fanart.png")).unwrap(),
        "existing fanart"
    );
    assert!(!folder.join("poster (1).png").exists());
    assert!(!folder.join("fanart (1).png").exists());
    assert!(!folder.join("The Long Voyage (1972) (1).nfo").exists());
}

#[test]
fn artwork_urls_from_the_service_cannot_target_another_private_origin() {
    let service = TestService::start();
    service.set(Behaviour {
        answer: Answer::PrivateArtwork,
        ambiguous: false,
    });
    let scratch = ScratchDir::new("private-artwork");
    let folder = scratch.media_folder("The Long Voyage (1972)");
    let mut request = make_request(&service, "write");
    request["id"] = json!("101");
    request["source"] = json!(folder.to_string_lossy());
    let failure = cli_err(scratch.data(), &request);
    assert!(
        failure.contains("private or non-public network address"),
        "unexpected failure: {failure}"
    );
    assert!(!folder.join("poster.png").exists());
    assert!(!folder.join("The Long Voyage (1972).nfo").exists());
}

#[test]
fn an_incomplete_artwork_response_fails_without_writing_a_partial_image() {
    let service = TestService::start();
    service.set(Behaviour {
        answer: Answer::IncompleteArtwork,
        ambiguous: false,
    });
    let scratch = ScratchDir::new("incomplete-artwork");
    let folder = scratch.media_folder("The Long Voyage (1972)");
    let mut request = make_request(&service, "write");
    request["id"] = json!("101");
    request["source"] = json!(folder.to_string_lossy());
    let failure = cli_err(scratch.data(), &request);
    assert!(
        failure.contains("ended after") || failure.contains("Read the reply"),
        "unexpected failure: {failure}"
    );
    assert!(!folder.join("poster.png").exists());
    assert!(!folder.join("The Long Voyage (1972).nfo").exists());
}

#[test]
fn the_rename_action_gives_the_media_the_title_and_the_year() {
    let service = TestService::start();
    let scratch = ScratchDir::new("rename");
    let folder = scratch.media_folder("the long voyage 1972 disc");
    let mut request = make_request(&service, "rename");
    request["id"] = json!("101");
    request["source"] = json!(folder.to_string_lossy());
    let answer = cli_ok(scratch.data(), &request);
    assert_eq!(answer["result"]["renamed"], json!(true));
    let renamed = scratch.root.join("Salt & Stone Voyage (1972)");
    assert!(renamed.is_dir(), "the media was not renamed: {renamed:?}");
    assert!(renamed.join("playable-media.wav").is_file());
    assert!(!folder.exists());
}

#[test]
fn the_rename_action_avoids_a_name_that_is_already_taken() {
    let service = TestService::start();
    let scratch = ScratchDir::new("rename-collision");
    let folder = scratch.media_folder("the long voyage 1972 disc");
    let taken = scratch.root.join("Salt & Stone Voyage (1972)");
    fs::create_dir_all(&taken).unwrap();
    fs::write(taken.join("other.mkv"), b"another copy").unwrap();

    let mut request = make_request(&service, "rename");
    request["id"] = json!("101");
    request["source"] = json!(folder.to_string_lossy());
    let answer = cli_ok(scratch.data(), &request);
    assert_eq!(answer["result"]["renamed"], json!(true));
    assert!(
        scratch.root.join("Salt & Stone Voyage (1972) (1)").is_dir(),
        "the collision was not avoided: {answer}"
    );
    assert!(
        taken.join("other.mkv").is_file(),
        "the taken folder was disturbed"
    );
}

#[test]
fn the_rename_action_refuses_to_replace_a_taken_name_without_the_overwrite() {
    let service = TestService::start();
    let scratch = ScratchDir::new("rename-overwrite");
    let folder = scratch.media_folder("the long voyage 1972 disc");
    let taken = scratch.root.join("Salt & Stone Voyage (1972)");
    fs::create_dir_all(&taken).unwrap();
    fs::write(taken.join("other.mkv"), b"another copy").unwrap();

    let mut request = make_request(&service, "rename");
    request["id"] = json!("101");
    request["source"] = json!(folder.to_string_lossy());
    request["collision"] = json!("overwrite");
    let failure = cli_err(scratch.data(), &request);
    assert!(
        failure.contains("overwrite"),
        "the overwrite was not refused: {failure}"
    );
    assert!(taken.join("other.mkv").is_file());
    assert!(folder.is_dir());
}

#[test]
fn a_refused_credential_is_a_scoped_error_that_never_names_it() {
    let service = TestService::start();
    service.set(Behaviour {
        answer: Answer::Refused,
        ambiguous: false,
    });
    let scratch = ScratchDir::new("refused");
    let mut request = make_request(&service, "search");
    request["title"] = json!("The Long Voyage");
    let failure = cli_err(scratch.data(), &request);
    assert!(
        failure.contains("refused the credential"),
        "unexpected failure: {failure}"
    );
    assert!(
        !failure.contains(CREDENTIAL),
        "the failure named the credential: {failure}"
    );
    assert!(
        !failure.contains("api_key="),
        "the failure named the credential parameter: {failure}"
    );
}

#[test]
fn a_malformed_answer_is_a_scoped_error() {
    let service = TestService::start();
    service.set(Behaviour {
        answer: Answer::Malformed,
        ambiguous: false,
    });
    let scratch = ScratchDir::new("malformed");
    let mut request = make_request(&service, "search");
    request["title"] = json!("The Long Voyage");
    let failure = cli_err(scratch.data(), &request);
    assert!(
        failure.contains("malformed response"),
        "unexpected failure: {failure}"
    );
    assert!(!failure.contains(CREDENTIAL));
}

#[test]
fn an_unreachable_service_is_a_scoped_error() {
    let scratch = ScratchDir::new("unreachable");
    let mut request = json!({
        "action": "search",
        "enabled": true,
        "endpoint": "http://127.0.0.1:1",
        "title": "The Long Voyage",
        "timeout_ms": 2000
    });
    request["title"] = json!("The Long Voyage");
    let failure = cli_err(scratch.data(), &request);
    assert!(
        failure.contains("metadata service"),
        "unexpected failure: {failure}"
    );
}

#[test]
fn the_lookup_stays_off_until_it_is_switched_on() {
    let service = TestService::start();
    let scratch = ScratchDir::new("disabled");
    let mut request = make_request(&service, "search");
    request["enabled"] = json!(false);
    request["title"] = json!("The Long Voyage");
    let failure = cli_err(scratch.data(), &request);
    assert!(
        failure.contains("switched off"),
        "unexpected failure: {failure}"
    );
    assert!(
        service.requests().is_empty(),
        "the service was asked while the lookup was off"
    );
}

#[test]
fn an_unknown_field_is_refused_before_the_service_is_asked() {
    let service = TestService::start();
    let scratch = ScratchDir::new("unknown-field");
    let mut request = make_request(&service, "search");
    request["title"] = json!("The Long Voyage");
    request["nonsense"] = json!("value");
    let failure = cli_err(scratch.data(), &request);
    assert!(
        failure.contains("nonsense"),
        "unexpected failure: {failure}"
    );
    assert!(service.requests().is_empty());
}

#[test]
fn the_served_rpc_reaches_the_same_operation() {
    let service = TestService::start();
    let scratch = ScratchDir::new("rpc");
    let harness = ServeHarness::start(scratch.data());

    let tools = harness.list_tools();
    let names: Vec<String> = tools
        .as_array()
        .unwrap()
        .iter()
        .map(|tool| tool["name"].as_str().unwrap_or_default().to_owned())
        .collect();
    assert!(
        names.iter().any(|name| name == "online_metadata"),
        "the operation is not offered by the served RPC: {names:?}"
    );

    let mut arguments = make_request(&service, "search");
    arguments["title"] = json!("The Long Voyage");
    let result = harness.call_tool("online_metadata", arguments);
    let text = rpc_error_text(&result);
    let answer: Value = serde_json::from_str(text.trim()).expect("the operation answer is JSON");
    assert_eq!(answer["count"], json!(1));
    assert_eq!(answer["candidates"][0]["title"], json!("The Long Voyage"));
    assert!(!answer.to_string().contains(CREDENTIAL));
}

#[test]
fn the_served_rpc_reports_a_scoped_failure() {
    let service = TestService::start();
    service.set(Behaviour {
        answer: Answer::Refused,
        ambiguous: false,
    });
    let scratch = ScratchDir::new("rpc-failure");
    let harness = ServeHarness::start(scratch.data());
    let mut arguments = make_request(&service, "search");
    arguments["title"] = json!("The Long Voyage");
    let result = harness.call_tool("online_metadata", arguments);
    let text = rpc_error_text(&result);
    assert!(
        text.contains("refused the credential"),
        "unexpected failure: {text}"
    );
    assert!(
        !text.contains(CREDENTIAL),
        "the failure named the credential: {text}"
    );

    // A local service refusal leaves the bridge ready for an unrelated
    // product-owned metadata read over real playable audio.
    let folder = scratch.media_folder("Harbour Lights");
    let unrelated = harness.call_tool(
        "media_metadata",
        json!({"path": folder.join("playable-media.wav")} ),
    );
    assert_eq!(
        unrelated["isError"],
        false,
        "{}",
        rpc_error_text(&unrelated)
    );
    assert_eq!(unrelated["structuredContent"]["files_ok"], json!(1));
}

#[test]
fn the_widget_declares_the_actions_and_the_fields() {
    let declaration_path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("design")
        .join("widgets")
        .join("widget.disc-library.operations.dzv3");
    let declaration_text =
        fs::read_to_string(declaration_path).expect("read the operations widget declaration");
    let declaration: Value =
        serde_json::from_str(&declaration_text).expect("the operations widget declaration is JSON");
    assert_eq!(
        declaration["content_digest"],
        json!(disc_library::capture_studio_widgets::canonical_digest(
            &declaration_text
        )),
        "the operations declaration digest is stale"
    );
    let control = &declaration["controls"]["online_metadata"];
    assert_eq!(control["label"], json!("Online metadata"));
    let actions: Vec<String> = control["actions"]
        .as_array()
        .expect("the declared actions")
        .iter()
        .map(|action| action.as_str().unwrap_or_default().to_owned())
        .collect();
    assert_eq!(actions, ACTIONS.to_vec());
    let fields: Vec<String> = control["fields"]
        .as_array()
        .expect("the declared fields")
        .iter()
        .map(|field| field.as_str().unwrap_or_default().to_owned())
        .collect();
    for expected in [
        "enabled:bool",
        "endpoint:text",
        "credential:text",
        "credential_parameter:text",
        "credential_mode:choice:query|header",
        "image_base:text",
        "fanart_base:text",
        "language:text",
        "kind:choice:movie|tvshow|episode",
        "target:choice:kodi|jellyfin|plex",
        "collision:choice:rename|skip|overwrite|fail",
        "source:path",
        "output:path",
        "season:uint",
        "episode:uint",
        "overwrite:bool",
        "dry_run:bool",
        "auto_score:uint",
        "auto_margin:uint",
    ] {
        assert!(
            fields.iter().any(|field| field == expected),
            "the widget declaration is missing {expected}: {fields:?}"
        );
    }
    assert!(
        disc_library::online_metadata::allowed_fields_for_action("fetch")
            .unwrap()
            .contains(&"episode"),
        "the GUI's episode field is not available to fetch"
    );
    assert_eq!(KINDS.len(), 3);
}

#[test]
fn the_operation_is_listed_with_its_own_description() {
    let scratch = ScratchDir::new("describe");
    let output = bin_cmd(scratch.data())
        .args(["--help"])
        .output()
        .expect("run disc-library --help");
    let text = String::from_utf8_lossy(&output.stdout);
    assert!(
        text.contains("--online-metadata"),
        "the operation is not listed in the help: {text}"
    );
}
