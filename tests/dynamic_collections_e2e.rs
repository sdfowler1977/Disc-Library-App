//! End-to-end verification of `dynamic_collections`: rule-based collections
//! built over the Local Media Library catalog. Every case builds real media
//! files and real NFO sidecars on disk, scans them into the real catalog with
//! the shipped binary, and then drives the dynamic collection operations over
//! both the command line (`--dynamic-collections`) and the served MCP
//! `tools/call` surface. Nothing is mocked: membership, the frozen saved
//! collections, the exported playlists and the collection store are all
//! read back off the filesystem, and the failures are asserted to leave the
//! store exactly as they found it.

use serde_json::{json, Value};
use std::fs;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

/// The operation every surface carries.
const OPERATION: &str = "dynamic_collections";

/// The shipped closed-schema enums, mirrored here so the wire schema and the
/// widget declaration are checked against the same fixed lists.
const ACTIONS: [&str; 10] = [
    "status", "list", "describe", "create", "update", "delete", "refresh", "members", "convert",
    "export",
];
const FORMATS: [&str; 3] = ["m3u", "pls", "json"];
const FIELDS: [&str; 8] = [
    "title",
    "year",
    "genre",
    "duration",
    "media_type",
    "folder",
    "path",
    "size",
];

// ---------------------------------------------------------------------------
// Harness
// ---------------------------------------------------------------------------

static SCRATCHES: AtomicU64 = AtomicU64::new(0);

/// One scratch library: a data folder holding the catalog, the collection
/// store and the settings, a library folder holding real media files with
/// real NFO sidecars, and an export folder the playlists land in.
struct Scratch {
    data: PathBuf,
    library: PathBuf,
    exports: PathBuf,
}

impl Scratch {
    fn new(tag: &str) -> Self {
        let seq = SCRATCHES.fetch_add(1, Ordering::SeqCst);
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_nanos();
        let root = std::env::temp_dir().join(format!(
            "disc-library-dynamic-collections-e2e-{tag}-{}-{seq}-{nanos}",
            std::process::id()
        ));
        let data = root.join("data");
        let library = root.join("library");
        let exports = root.join("exports");
        for dir in [&data, &library, &exports] {
            fs::create_dir_all(dir).expect("every scratch folder is created");
        }
        // The catalog and the collection store live in their own folders,
        // placed by the library settings exactly as the product places them.
        // Each override carries the JSON type its setting declares: a path
        // is text, a switch is a boolean, a limit is a whole number.
        Self::write_settings(
            &data,
            &[
                (
                    "library.catalog_dir",
                    Value::String(data.join("library-catalog").display().to_string()),
                ),
                (
                    "library.dynamic_collections_dir",
                    Value::String(data.join("dynamic-collections").display().to_string()),
                ),
                ("library.digest_content", json!(true)),
            ],
        );
        Self {
            data,
            library,
            exports,
        }
    }

    /// Rewrites the settings overrides, so a test can move the catalog, the
    /// store or a default mid-run.
    fn write_settings(data: &Path, overrides: &[(&str, Value)]) {
        let mut map = serde_json::Map::new();
        for (key, value) in overrides {
            map.insert((*key).to_owned(), value.clone());
        }
        fs::write(
            data.join("studio.json"),
            json!({"overrides": map}).to_string(),
        )
        .expect("the settings override is written");
    }

    fn set_override(&self, key: &str, value: Value) {
        let path = self.data.join("studio.json");
        let mut document: Value =
            serde_json::from_str(&fs::read_to_string(&path).expect("the settings exist"))
                .expect("the settings parse");
        document["overrides"][key] = value;
        fs::write(&path, document.to_string()).expect("the override is rewritten");
    }

    /// The environment every run of the shipped binary sees: the CPU-only
    /// environment and this scratch data folder, so no setting from the
    /// live home can reach the collections.
    fn command(&self) -> Command {
        let mut command = Command::new(env!("CARGO_BIN_EXE_disc-library"));
        command
            .env("CUDA_VISIBLE_DEVICES", "")
            .env("DISC_LIBRARY_DATA", &self.data)
            .env("HOME", &self.data)
            .current_dir(&self.data);
        command
    }

    fn operation(&self, input: Value) -> Value {
        let output = self
            .command()
            .arg("--dynamic-collections")
            .arg(input.to_string())
            .output()
            .expect("the shipped binary runs");
        assert!(
            output.status.success(),
            "the dynamic collection operation failed: {}",
            String::from_utf8_lossy(&output.stderr)
        );
        serde_json::from_slice(&output.stdout).expect("the operation reports JSON")
    }

    fn operation_error(&self, input: Value) -> String {
        let output = self
            .command()
            .arg("--dynamic-collections")
            .arg(input.to_string())
            .output()
            .expect("the shipped binary runs");
        assert!(
            !output.status.success(),
            "the operation was expected to be refused, stdout: {}",
            String::from_utf8_lossy(&output.stdout)
        );
        String::from_utf8_lossy(&output.stderr).into_owned()
    }

    /// The library scan that feeds the collections, run through the
    /// catalog operation exactly as the product runs it.
    fn scan(&self) -> Value {
        let output = self
            .command()
            .arg("--library-catalog")
            .arg(
                json!({
                    "action": "scan",
                    "root": self.library.display().to_string(),
                })
                .to_string(),
            )
            .output()
            .expect("the shipped binary runs");
        assert!(
            output.status.success(),
            "the catalog scan failed: {}",
            String::from_utf8_lossy(&output.stderr)
        );
        serde_json::from_slice(&output.stdout).expect("the scan reports JSON")
    }

    fn catalog_dir(&self) -> PathBuf {
        self.data.join("library-catalog")
    }

    fn store_dir(&self) -> PathBuf {
        self.data.join("dynamic-collections")
    }

    fn store_file(&self) -> PathBuf {
        self.store_dir().join("collections.json")
    }

    fn store(&self) -> Value {
        let text = fs::read_to_string(self.store_file()).expect("the collection store is on disk");
        serde_json::from_str(&text).expect("the collection store parses")
    }

    /// The member paths one collection holds, read back off the store file.
    fn stored_members(&self, name: &str) -> Vec<String> {
        let store = self.store();
        let collection = store["collections"]
            .as_array()
            .unwrap_or_else(|| panic!("the store holds a collection list"))
            .iter()
            .find(|entry| entry["name"].as_str() == Some(name))
            .unwrap_or_else(|| panic!("the store holds the collection {name}"));
        collection["members"]
            .as_array()
            .unwrap_or_else(|| panic!("the collection holds a member list"))
            .iter()
            .map(|member| member["path"].as_str().unwrap_or_default().to_owned())
            .collect()
    }

    fn cleanup(&self) {
        let _ = fs::remove_dir_all(
            self.data
                .parent()
                .expect("the scratch root holds the data folder"),
        );
    }
}

/// The scratch folder survives until the test finishes, so a panic leaves
/// the evidence behind for reading.
impl Drop for Scratch {
    fn drop(&mut self) {
        if std::env::var_os("KEEP_DYNAMIC_COLLECTIONS_E2E").is_none() {
            self.cleanup();
        }
    }
}

fn free_port() -> u16 {
    let listener = TcpListener::bind("127.0.0.1:0").expect("a port is reserved");
    let port = listener.local_addr().expect("the port is known").port();
    drop(listener);
    port
}

/// The served request surface: the shipped binary on a local port, the MCP
/// switch turned on exactly as the Connections panel does, and the bearer
/// key read from the data folder.
struct LiveServer {
    child: Child,
    port: u16,
    key: String,
}

impl LiveServer {
    fn start(data: &Path) -> Self {
        let port = free_port();
        let mut rows = vec!["127.0.0.1"; 11];
        rows[9] = "true";
        fs::write(data.join("settings"), rows.join("\n")).expect("the MCP switch is written");
        let mut child = Command::new(env!("CARGO_BIN_EXE_disc-library"))
            .env("CUDA_VISIBLE_DEVICES", "")
            .env("DISC_LIBRARY_DATA", data)
            .env("HOME", data)
            .arg("--serve")
            .arg(port.to_string())
            .current_dir(data)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .expect("the served process starts");
        let stdout = child.stdout.as_mut().expect("the served stdout");
        let mut lines = BufReader::new(stdout);
        let mut banner = String::new();
        lines.read_line(&mut banner).expect("the served banner");
        let endpoint = banner
            .split_whitespace()
            .find(|word| word.contains("/mcp"))
            .unwrap_or_else(|| panic!("the served banner names an endpoint: {banner}"))
            .to_owned();
        assert!(endpoint.contains("127.0.0.1"), "the endpoint is local");
        assert!(endpoint.contains(&port.to_string()));
        let key_path = data.join("server.key");
        let mut key = String::new();
        for _ in 0..200 {
            if let Ok(text) = fs::read_to_string(&key_path) {
                key = text.trim().to_owned();
                if !key.is_empty() {
                    break;
                }
            }
            std::thread::sleep(Duration::from_millis(25));
        }
        assert!(!key.is_empty(), "the served key was written");
        Self { child, port, key }
    }

    fn request(&self, method: &str, params: Value) -> Value {
        let mut stream = TcpStream::connect(("127.0.0.1", self.port)).expect("the port answers");
        stream
            .set_read_timeout(Some(Duration::from_secs(120)))
            .unwrap();
        let body = json!({
            "jsonrpc": "2.0",
            "id": 1,
            "method": method,
            "params": params,
        })
        .to_string();
        write!(
            stream,
            "POST /mcp HTTP/1.1\r\n\
             Host: 127.0.0.1:{port}\r\n\
             Authorization: Bearer {key}\r\n\
             Content-Type: application/json\r\n\
             Content-Length: {len}\r\n\
             Connection: close\r\n\
             \r\n\
             {body}",
            port = self.port,
            key = self.key,
            len = body.len(),
        )
        .expect("the request is written");
        stream.flush().expect("the request is flushed");
        let mut raw = Vec::new();
        BufReader::new(stream)
            .read_to_end(&mut raw)
            .expect("the response is read");
        let text = String::from_utf8_lossy(&raw).into_owned();
        let split = text
            .find("\r\n\r\n")
            .expect("the served surface answers with a header block");
        let head = &text[..split];
        let body = &text[split + 4..];
        assert!(
            head.contains("200"),
            "the served surface refused the request: {head}"
        );
        serde_json::from_str(body).expect("the response is JSON")
    }

    fn call(&self, tool: &str, input: Value) -> Value {
        let response = self.request(
            "tools/call",
            json!({"name": tool, "arguments": {"input": input}}),
        );
        assert!(
            response["result"]["isError"] != true,
            "the served call was refused: {response}"
        );
        let content = &response["result"]["structuredContent"];
        assert!(
            content.is_object(),
            "the served call reports structured content: {response}"
        );
        content.clone()
    }

    fn call_direct(&self, tool: &str, arguments: Value) -> Value {
        let response = self.request("tools/call", json!({"name": tool, "arguments": arguments}));
        assert!(
            response["result"]["isError"] != true,
            "the direct served call was refused: {response}"
        );
        response["result"]["structuredContent"].clone()
    }

    fn call_error(&self, tool: &str, arguments: Value) -> Value {
        let response = self.request("tools/call", json!({"name": tool, "arguments": arguments}));
        assert_eq!(
            response["result"]["isError"],
            json!(true),
            "expected MCP isError: true for {arguments}, got: {response}"
        );
        response
    }

    fn list_tools(&self) -> Value {
        let reply = self.request("tools/list", json!({}));
        assert!(reply.get("error").is_none(), "tools/list failed: {reply}");
        reply["result"]["tools"].clone()
    }

    fn stop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

impl Drop for LiveServer {
    fn drop(&mut self) {
        self.stop();
    }
}

fn read_text(path: &Path) -> String {
    fs::read_to_string(path)
        .unwrap_or_else(|error| panic!("{} is readable: {error}", path.display()))
}

fn member_paths(value: &Value) -> Vec<String> {
    // The members action reports them at the top level, describe nests
    // them inside the collection, and the mutating actions freeze them
    // into member_list.
    value["collection"]["members"]
        .as_array()
        .or_else(|| value["members"].as_array())
        .or_else(|| value["member_list"].as_array())
        .map_or_else(Vec::new, |members| {
            members
                .iter()
                .map(|member| member["path"].as_str().unwrap_or_default().to_owned())
                .collect()
        })
}

fn names(value: &Value) -> Vec<String> {
    value["collections"]
        .as_array()
        .map_or_else(Vec::new, |collections| {
            collections
                .iter()
                .map(|entry| entry["name"].as_str().unwrap_or_default().to_owned())
                .collect()
        })
}

// ---------------------------------------------------------------------------
// Library fixtures: real media files with real NFO sidecars
// ---------------------------------------------------------------------------

/// Encode a moving stripe with the product's CPU video encoder and check
/// the muxed track before using this movie in a catalog or playlist.
fn movie(path: &Path, phase: usize) {
    use disc_library::media_pipeline::{
        compute::ComputeTopology,
        h264::{BaselineH264Decoder, H264EncoderConfig, RateControlMode, RealH264Encoder},
        mp4::{encode_ilst_text, read_sample, read_tracks, Mp4Writer},
        types::{MediaTags, MemoryPolicy},
    };
    let topology = ComputeTopology::discover(MemoryPolicy::Standard, false);
    let mut config = H264EncoderConfig::new(64, 48, 8, 600);
    config.rate_control = RateControlMode::Cqp { qp: 20 };
    config.keyframe_interval = 1;
    config.b_frames = 0;
    let mut encoder = RealH264Encoder::with_config(config);
    let mut writer = Mp4Writer::create(path, 64, 48, 8, &MediaTags::default(), &[]).unwrap();
    writer.set_video_config(encoder.avcc_record());
    if phase == 0 {
        let mut tags = encode_ilst_text(b"\xa9gen", "Adventure");
        tags.extend(encode_ilst_text(b"\xa9day", "2021"));
        writer.set_custom_ilst_body(tags);
    }
    let chroma = [128; 32 * 24];
    for frame in 0..6 {
        let luma: Vec<_> = (0..64 * 48)
            .map(|pixel| {
                if (pixel + phase + frame * 4) % 64 < 16 {
                    210
                } else {
                    32
                }
            })
            .collect();
        let mut batch = encoder.encode_picture(
            &topology,
            &luma,
            &chroma,
            &chroma,
            frame as u64 * 125_000,
            true,
        );
        batch.extend(encoder.flush_pictures(&topology));
        for (coded, _) in batch {
            writer
                .write_video_sample(&coded.avcc_sample, coded.keyframe)
                .unwrap();
        }
    }
    writer.finish().unwrap();
    let tracks = read_tracks(path).unwrap();
    let video = tracks.iter().find(|t| t.is_video()).unwrap();
    assert_eq!(video.sizes.len(), 6);
    let mut file = fs::File::open(path).unwrap();
    let mut decoder = BaselineH264Decoder::from_avcc(&video.avcc_record).unwrap();
    let mut pictures = Vec::new();
    for index in 0..video.sizes.len() {
        let sample = read_sample(&mut file, video, index).unwrap();
        pictures.push(decoder.decode_avcc_sample(&sample).unwrap().y);
    }
    assert_ne!(pictures.first(), pictures.last(), "the stripe moves");
}

/// Writes one media file and, when a sidecar is asked for, the real NFO
/// document beside it that carries the year, genre and duration the
/// collection rules read.
fn write_media(library: &Path, relative: &str, phase: usize, nfo: Option<(&str, &str, &str)>) {
    let path = library.join(relative);
    fs::create_dir_all(path.parent().expect("every file has a folder")).unwrap();
    movie(&path, phase);
    if let Some((year, genre, duration)) = nfo {
        let sidecar = path.with_extension("nfo");
        fs::write(
            &sidecar,
            format!(
                "<movie>\n  <title>{}</title>\n  <year>{year}</year>\n  <genre>{genre}</genre>\n  <duration>{duration}</duration>\n</movie>\n",
                path.file_stem().unwrap_or_default().to_string_lossy()
            ),
        )
        .unwrap_or_else(|error| panic!("{} is written: {error}", sidecar.display()));
    }
}

/// The library every case scans: two films held over two folders (one copy
/// with a sidecar and one without), one documentary, a show held over two
/// episodes, and one non-media file that must stay out of the catalog.
fn library_tree(library: &Path) {
    write_media(
        library,
        "Movies/Dune.2021.mp4",
        0,
        Some(("2021", "Science Fiction", "02:26:00")),
    );
    write_media(library, "Backup/Dune.2021.mp4", 0, None);
    write_media(
        library,
        "Movies/Holder.2024.mp4",
        5,
        Some(("2024", "Documentary", "00:41:12")),
    );
    write_media(
        library,
        "Shows/North/Season 01/North.S01E01.mp4",
        10,
        Some(("2023", "Drama", "00:52:30")),
    );
    write_media(
        library,
        "Shows/North/Season 01/North.S01E02.mp4",
        15,
        Some(("2023", "Drama", "00:48:00")),
    );
    fs::write(library.join("Movies/notes.txt"), b"notes").unwrap();
}

fn condition(field: &str, op: &str, value: &str) -> Value {
    json!({"kind": "condition", "field": field, "op": op, "value": value})
}

fn all(rules: Vec<Value>) -> Value {
    json!({"kind": "all", "rules": rules})
}

fn any(rules: Vec<Value>) -> Value {
    json!({"kind": "any", "rules": rules})
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

/// A scanned real library feeds the rule engine: a nested AND/OR tree picks
/// exactly the catalog entries the sidecars and folders describe, the
/// collection describes and lists itself, and the exports land on disk in
/// all three formats.
#[test]
fn nested_rules_select_members_from_a_scanned_real_library() {
    let scratch = Scratch::new("rules");
    library_tree(&scratch.library);
    let scan = scratch.scan();
    assert_eq!(
        scan["catalog"]["entries"], 5,
        "five media files are catalogued"
    );

    let vault_rules = all(vec![
        condition("media_type", "contains", "movie"),
        any(vec![
            condition("genre", "contains", "Science Fiction"),
            condition("path", "contains", "Backup"),
        ]),
    ]);
    let created = scratch.operation(json!({
        "action": "create",
        "name": "Vault",
        "rules": vault_rules,
    }));
    assert_eq!(created["action"], "create");
    assert_eq!(created["name"], "Vault");
    assert_eq!(created["kind"], "dynamic");
    assert_eq!(
        created["members"], 2,
        "the film held twice is two members; the sidecar-less copy still \
         matches through its folder, the documentary and the show do not"
    );
    let dune_movies = scratch.library.join("Movies/Dune.2021.mp4");
    let dune_backup = scratch.library.join("Backup/Dune.2021.mp4");
    let paths = member_paths(&created);
    assert!(
        paths.iter().any(|path| Path::new(path) == &dune_movies),
        "the sidecar copy is a member: {paths:?}"
    );
    assert!(
        paths.iter().any(|path| Path::new(path) == &dune_backup),
        "the folder match admits the sidecar-less copy: {paths:?}"
    );
    assert!(
        created["member_list"]
            .as_array()
            .unwrap()
            .iter()
            .all(|member| member["title"].as_str() == Some("Dune 2021")),
        "both copies carry the title the catalog grouped them under"
    );

    // The store file is a real file carrying the rule tree and the members.
    let store = scratch.store();
    assert!(store.get("version").is_none());
    assert_eq!(store["collections"].as_array().unwrap().len(), 1);
    assert_eq!(store["collections"][0]["kind"], "dynamic");
    assert_eq!(scratch.stored_members("Vault"), {
        let mut expected = vec![
            dune_backup.display().to_string(),
            dune_movies.display().to_string(),
        ];
        expected.sort();
        expected
    });

    // Describe returns the rule tree exactly as it was written.
    let described = scratch.operation(json!({"action": "describe", "name": "Vault"}));
    assert_eq!(described["action"], "describe");
    assert_eq!(described["collection"]["name"], "Vault");
    assert_eq!(described["collection"]["kind"], "dynamic");
    assert_eq!(described["collection"]["rules"], vault_rules);
    assert_eq!(
        described["collection"]["members"].as_array().unwrap().len(),
        2
    );

    // List reports the collection with its rules summary and fresh stamp.
    let listed = scratch.operation(json!({"action": "list"}));
    assert_eq!(listed["action"], "list");
    assert_eq!(names(&listed), vec!["Vault".to_owned()]);
    let entry = &listed["collections"][0];
    assert_eq!(entry["kind"], "dynamic");
    assert_eq!(entry["members"], 2);
    assert_eq!(entry["stale"], false);
    assert!(
        entry["rules_summary"]
            .as_str()
            .is_some_and(|summary| !summary.is_empty()),
        "the list states what the rules select"
    );

    // Members lists the catalog facts one member at a time.
    let members = scratch.operation(json!({"action": "members", "name": "Vault"}));
    assert_eq!(members["action"], "members");
    assert_eq!(members["name"], "Vault");
    assert_eq!(members["members"].as_array().unwrap().len(), 2);
    for member in members["members"].as_array().unwrap() {
        assert!(member["path"].as_str().is_some());
        assert!(member["title"].as_str().is_some());
        assert_eq!(member["media_type"], "movie");
        assert!(member["size"].as_u64().unwrap_or(0) > 0);
    }

    // The m3u export is a real playlist file naming every member.
    let m3u_path = scratch.exports.join("vault.m3u");
    let exported = scratch.operation(json!({
        "action": "export",
        "name": "Vault",
        "output": m3u_path.display().to_string(),
        "format": "m3u",
    }));
    assert_eq!(exported["action"], "export");
    assert_eq!(exported["format"], "m3u");
    assert_eq!(exported["entries"], 2);
    let m3u_text = read_text(&m3u_path);
    assert!(m3u_text.starts_with("#EXTM3U\n"), "{m3u_text}");
    assert_eq!(m3u_text.matches("#EXTINF").count(), 2);
    assert!(m3u_text.contains("Dune 2021"));
    assert!(m3u_text.contains(&dune_movies.display().to_string()));

    // The pls and json exports land beside it, and the default export path
    // comes from the store folder.
    let pls_path = scratch.exports.join("vault.pls");
    scratch.operation(json!({
        "action": "export",
        "name": "Vault",
        "output": pls_path.display().to_string(),
        "format": "pls",
    }));
    let pls_text = read_text(&pls_path);
    assert!(
        pls_text.starts_with("[playlist]\nNumberOfEntries=2\n"),
        "{pls_text}"
    );
    assert!(pls_text.contains("Title1=Dune 2021"));
    assert!(pls_text.contains("Length1=-1\n") && pls_text.contains("Length2=-1\n"));

    let json_path = scratch.exports.join("vault.json");
    scratch.operation(json!({
        "action": "export",
        "name": "Vault",
        "output": json_path.display().to_string(),
        "format": "json",
    }));
    let json_export: Value = serde_json::from_str(&read_text(&json_path)).unwrap();
    assert_eq!(json_export["name"], "Vault");
    assert_eq!(json_export["kind"], "dynamic");
    assert_eq!(json_export["entries"], 2);
    assert_eq!(json_export["members"].as_array().unwrap().len(), 2);

    // Without an output the playlist lands in the store's exports folder.
    let default_export = scratch.operation(json!({
        "action": "export",
        "name": "Vault",
    }));
    assert_eq!(default_export["format"], "m3u");
    assert!(
        Path::new(default_export["path"].as_str().unwrap()).is_file(),
        "the default export path holds a file"
    );
    assert!(
        default_export["path"]
            .as_str()
            .unwrap()
            .ends_with("dynamic-collections/exports/vault.m3u"),
        "the default export path is the store's exports folder: {}",
        default_export["path"]
    );

    // An existing export is only replaced with an explicit overwrite.
    let refused = scratch.operation_error(json!({
        "action": "export",
        "name": "Vault",
        "output": m3u_path.display().to_string(),
        "format": "m3u",
    }));
    assert!(refused.contains("already exists"), "{refused}");
    scratch.operation(json!({
        "action": "export",
        "name": "Vault",
        "output": m3u_path.display().to_string(),
        "format": "m3u",
        "overwrite": true,
    }));

    scratch.cleanup();
}

#[test]
fn embedded_metadata_and_sidecar_edits_refresh_without_touching_the_movie() {
    let scratch = Scratch::new("metadata");
    library_tree(&scratch.library);
    scratch.set_override("compute.parallel_encodes", json!(3));
    scratch.scan();
    assert_eq!(scratch.operation(json!({"action":"status"}))["workers"], 3);
    let created = scratch.operation(json!({
        "action":"create","name":"Short",
        "rules":all(vec![condition("folder","ends_with","Backup"),
            condition("genre","equals","Adventure"),condition("year","equals","2021"),
            condition("duration","equals","0.75")])
    }));
    assert_eq!(created["members"], 1);
    let sidecar = scratch.library.join("Backup/Dune.2021.nfo");
    fs::write(&sidecar, "<movie><genre>Drama</genre></movie>").unwrap();
    scratch.scan();
    assert!(scratch.stored_members("Short").is_empty());
    fs::write(&sidecar, "<movie><genre>Adventure</genre></movie>").unwrap();
    let listed = scratch.operation(json!({"action":"list"}));
    assert_eq!(listed["auto_refreshed"], json!(["Short"]));
    assert_eq!(listed["collections"][0]["members"], 1);
    fs::remove_file(scratch.library.join("Backup/Dune.2021.mp4")).unwrap();
    scratch.scan();
    assert!(scratch.stored_members("Short").is_empty());
}

#[test]
fn concurrent_writers_preserve_each_collection() {
    let scratch = Scratch::new("writers");
    library_tree(&scratch.library);
    scratch.scan();
    std::thread::scope(|scope| {
        for name in ["First", "Second", "Third", "Fourth"] {
            let scratch = &scratch;
            scope.spawn(move || {
                let response = scratch.operation(json!({"action":"create","name":name,
                    "rules":condition("title","contains","Dune")}));
                assert_eq!(response["members"], 2);
            });
        }
    });
    assert_eq!(
        names(&scratch.operation(json!({"action":"list"}))),
        ["First", "Fourth", "Second", "Third"]
    );
}

/// Membership follows the library: a new real file changes the next list
/// without a request, the stale flag and the explicit refresh action carry
/// the same truth when auto-refresh is switched off, and the runtime
/// settings are what the operation reports.
#[test]
fn membership_follows_the_library_and_the_settings_steer_it() {
    let scratch = Scratch::new("follows");
    library_tree(&scratch.library);
    scratch.scan();

    let recent_rules = all(vec![
        condition("media_type", "contains", "movie"),
        condition("year", "at_least", "2024"),
    ]);
    let created = scratch.operation(json!({
        "action": "create",
        "name": "Recent",
        "rules": recent_rules,
    }));
    assert_eq!(created["members"], 1, "only the 2024 documentary qualifies");
    assert_eq!(
        member_paths(&created)[0],
        scratch
            .library
            .join("Movies/Holder.2024.mp4")
            .display()
            .to_string()
    );

    // The status action reports the runtime settings the operation runs on.
    let status = scratch.operation(json!({"action": "status"}));
    assert_eq!(status["action"], "status");
    assert_eq!(status["auto_refresh"], true);
    assert_eq!(status["export_format"], "m3u");
    assert_eq!(status["dynamic"], 1);
    assert_eq!(status["saved"], 0);
    assert!(status["store_dir"].as_str().is_some());

    // A new real film lands in the library; the next scan refreshes the
    // stale collection through the catalog hook, without a request.
    write_media(
        &scratch.library,
        "Movies/Holder.2025.mp4",
        20,
        Some(("2025", "Documentary", "00:39:00")),
    );
    let rescan = scratch.scan();
    assert_eq!(rescan["scan"]["added"], 1);
    let listed = scratch.operation(json!({"action": "list"}));
    assert_eq!(
        listed["auto_refreshed"],
        json!([]),
        "the scan hook already refreshed the stale collection inside the \
         scan process, so the list finds everything fresh"
    );
    let recent = listed["collections"]
        .as_array()
        .unwrap()
        .iter()
        .find(|entry| entry["name"].as_str() == Some("Recent"))
        .expect("the collection is listed");
    assert_eq!(recent["members"], 2);
    assert_eq!(recent["stale"], false);
    let described = scratch.operation(json!({"action": "describe", "name": "Recent"}));
    let paths = member_paths(&described);
    assert!(
        paths.iter().any(|path| path.ends_with("Holder.2025.mp4")),
        "the new film joined the collection: {paths:?}"
    );

    // With auto-refresh off, a new file leaves the collection stale until
    // the refresh action runs.
    scratch.set_override("library.dynamic_collections_auto_refresh", json!(false));
    write_media(
        &scratch.library,
        "Movies/Holder.2026.mp4",
        25,
        Some(("2026", "Documentary", "00:35:00")),
    );
    scratch.scan();
    let listed = scratch.operation(json!({"action": "list"}));
    let recent = listed["collections"]
        .as_array()
        .unwrap()
        .iter()
        .find(|entry| entry["name"].as_str() == Some("Recent"))
        .expect("the collection is listed");
    assert_eq!(
        recent["stale"], true,
        "auto-refresh is off, so it stays stale"
    );
    assert_eq!(
        recent["members"], 2,
        "the stale membership is kept until a refresh"
    );

    let refreshed = scratch.operation(json!({"action": "refresh", "name": "Recent"}));
    assert_eq!(refreshed["action"], "refresh");
    assert_eq!(refreshed["refreshed"], 1);
    assert_eq!(refreshed["names"], json!(["Recent"]));
    let described = scratch.operation(json!({"action": "describe", "name": "Recent"}));
    assert_eq!(
        member_paths(&described).len(),
        3,
        "the refresh recomputed the membership"
    );
    let listed = scratch.operation(json!({"action": "list"}));
    let recent = listed["collections"]
        .as_array()
        .unwrap()
        .iter()
        .find(|entry| entry["name"].as_str() == Some("Recent"))
        .expect("the collection is listed");
    assert_eq!(recent["stale"], false);

    // A refresh without a name covers every dynamic collection.
    fs::copy(
        scratch.library.join("Backup/Dune.2021.mp4"),
        scratch.library.join("Backup/Dune.2021.mp4.bak"),
    )
    .unwrap();
    // The .bak extension is not media, so the catalog is unchanged; the
    // refresh simply proves the store stays consistent.
    scratch.scan();
    let refreshed = scratch.operation(json!({"action": "refresh"}));
    assert_eq!(refreshed["refreshed"], 1);

    scratch.cleanup();
}

/// A dynamic collection freezes into a saved collection: the members are kept
/// as they were, the rules are gone, and later library changes no longer
/// move it. The saved collection still exports as a playlist.
#[test]
fn a_collection_freezes_into_a_saved_one_that_leaves_the_library_behind() {
    let scratch = Scratch::new("freeze");
    library_tree(&scratch.library);
    scratch.scan();

    let vault_rules = all(vec![
        condition("media_type", "contains", "movie"),
        condition("genre", "contains", "Science Fiction"),
    ]);
    scratch.operation(json!({
        "action": "create",
        "name": "Vault",
        "rules": vault_rules,
    }));
    assert_eq!(
        scratch.operation(json!({"action": "describe", "name": "Vault"}))["collection"]["members"]
            .as_array()
            .unwrap()
            .len(),
        1
    );

    // Convert freezes the collection under a new name.
    let converted = scratch.operation(json!({
        "action": "convert",
        "name": "Vault",
        "output": "Vault Frozen",
    }));
    assert_eq!(converted["action"], "convert");
    assert_eq!(converted["name"], "Vault");
    assert_eq!(converted["output"], "Vault Frozen");
    assert_eq!(converted["kind"], "saved");
    assert_eq!(converted["members"], 1);

    // The frozen collection carries no rules and keeps its members.
    let described = scratch.operation(json!({"action": "describe", "name": "Vault Frozen"}));
    assert_eq!(described["collection"]["kind"], "saved");
    assert_eq!(described["collection"]["rules"], Value::Null);
    assert_eq!(
        described["collection"]["members"].as_array().unwrap().len(),
        1
    );

    // The frozen copy stands beside the rule-based original, which keeps
    // following the library on its own.
    let listed = scratch.operation(json!({"action": "list"}));
    assert_eq!(
        names(&listed),
        vec!["Vault".to_owned(), "Vault Frozen".to_owned()]
    );
    assert_eq!(listed["collections"][0]["kind"], "dynamic");
    assert_eq!(listed["collections"][1]["kind"], "saved");

    // A new matching film joins the library; the frozen collection does
    // not follow it.
    write_media(
        &scratch.library,
        "Movies/Arrival.2016.mp4",
        30,
        Some(("2016", "Science Fiction", "01:56:00")),
    );
    scratch.scan();
    let described = scratch.operation(json!({"action": "describe", "name": "Vault Frozen"}));
    assert_eq!(
        described["collection"]["members"].as_array().unwrap().len(),
        1,
        "a saved collection keeps exactly the members it was frozen with"
    );
    let vault = scratch.operation(json!({"action": "describe", "name": "Vault"}));
    assert_eq!(
        vault["collection"]["members"].as_array().unwrap().len(),
        2,
        "the rule-based original keeps following the library"
    );

    // The frozen collection still exports, and its kind is stated.
    let export_path = scratch.exports.join("vault-frozen.m3u");
    let exported = scratch.operation(json!({
        "action": "export",
        "name": "Vault Frozen",
        "output": export_path.display().to_string(),
    }));
    assert_eq!(exported["name"], "Vault Frozen");
    assert_eq!(exported["entries"], 1);
    let json_path = scratch.exports.join("vault-frozen.json");
    scratch.operation(json!({
        "action": "export",
        "name": "Vault Frozen",
        "output": json_path.display().to_string(),
        "format": "json",
    }));
    let json_export: Value = serde_json::from_str(&read_text(&json_path)).unwrap();
    assert_eq!(json_export["kind"], "saved");

    // Converting onto an existing name is refused without overwrite.
    let refused = scratch.operation_error(json!({
        "action": "convert",
        "name": "Vault Frozen",
        "output": "Vault Frozen",
    }));
    assert!(refused.contains("already exists"), "{refused}");
    scratch.operation(json!({
        "action": "convert",
        "name": "Vault Frozen",
        "output": "Vault Frozen",
        "overwrite": true,
    }));
    let listed = scratch.operation(json!({"action": "list"}));
    assert_eq!(
        names(&listed),
        vec!["Vault".to_owned(), "Vault Frozen".to_owned()]
    );

    // The default export format comes from the runtime setting.
    scratch.set_override("library.dynamic_collections_export_format", json!("pls"));
    let exported = scratch.operation(json!({
        "action": "export",
        "name": "Vault Frozen",
        "output": scratch.exports.join("vault-frozen-default.pls").display().to_string(),
    }));
    assert_eq!(exported["format"], "pls");
    assert!(
        read_text(&scratch.exports.join("vault-frozen-default.pls")).starts_with("[playlist]\n")
    );

    scratch.cleanup();
}

/// The served request surface carries the same operation with the same
/// closed schema, and answers the same requests the command line does.
#[test]
fn the_served_request_surface_carries_dynamic_collections() {
    let scratch = Scratch::new("served");
    library_tree(&scratch.library);
    scratch.scan();

    let mut server = LiveServer::start(&scratch.data);

    // The tool is registered with the closed schema the widget declares.
    let tools = server.list_tools();
    let tool = tools
        .as_array()
        .expect("the tools are listed")
        .iter()
        .find(|tool| tool["name"].as_str() == Some(OPERATION))
        .unwrap_or_else(|| panic!("the {OPERATION} tool is registered: {tools}"));
    let schema = &tool["inputSchema"];
    assert_eq!(schema["additionalProperties"], json!(false));
    let properties = schema["properties"]
        .as_object()
        .expect("the schema states properties");
    for field in ["name", "new_name", "rules", "output", "format", "overwrite"] {
        assert!(
            properties.contains_key(field),
            "the schema carries the {field} property: {schema}"
        );
    }
    let actions: Vec<&str> = schema["properties"]["action"]["enum"]
        .as_array()
        .unwrap_or_else(|| panic!("the schema states the action enum"))
        .iter()
        .map(|value| value.as_str().unwrap_or_default())
        .collect();
    assert_eq!(actions, ACTIONS, "the action enum is the shipped list");
    let formats: Vec<&str> = schema["properties"]["format"]["enum"]
        .as_array()
        .unwrap_or_else(|| panic!("the schema states the format enum"))
        .iter()
        .map(|value| value.as_str().unwrap_or_default())
        .collect();
    assert_eq!(formats, FORMATS, "the format enum is the shipped list");
    assert_eq!(schema["properties"]["rules"]["type"], json!("object"));
    let variants = &schema["properties"]["rules"]["oneOf"];
    assert_eq!(
        variants[0]["properties"]["rules"]["items"]["$ref"],
        "#/properties/rules"
    );
    for field in FIELDS {
        assert!(
            [1, 2].iter().any(
                |&index: &usize| variants[index]["properties"]["field"]["enum"]
                    .as_array()
                    .unwrap()
                    .contains(&json!(field))
            ),
            "{field} missing from rule schema"
        );
    }

    // The wrapped input spelling answers status and list.
    let status = server.call(OPERATION, json!({"action": "status"}));
    assert_eq!(status["action"], "status");
    assert_eq!(status["operation"], OPERATION);
    let listed = server.call(OPERATION, json!({"action": "list"}));
    assert_eq!(listed["action"], "list");

    // The flat spelling carries the same operation.
    let created = server.call_direct(
        OPERATION,
        json!({
            "action": "create",
            "name": "Served Vault",
            "rules": all(vec![condition("media_type", "contains", "movie")]),
        }),
    );
    assert_eq!(created["action"], "create");
    assert_eq!(created["name"], "Served Vault");
    assert_eq!(created["kind"], "dynamic");
    assert_eq!(created["members"], 3, "the three films are the members");

    let described = server.call(
        OPERATION,
        json!({"action": "describe", "name": "Served Vault"}),
    );
    assert_eq!(described["collection"]["name"], "Served Vault");
    assert_eq!(
        described["collection"]["members"].as_array().unwrap().len(),
        3
    );

    // A refused action comes back as an MCP error, not a crash.
    let refused = server.call_error(
        OPERATION,
        json!({"input": {"action": "fly", "name": "Served Vault"}}),
    );
    let text = refused["result"]["content"]
        .as_array()
        .and_then(|items| items.first())
        .and_then(|item| item["text"].as_str())
        .unwrap_or_default()
        .to_owned();
    assert!(
        text.contains("fly"),
        "the refusal names the bad action: {text}"
    );

    let recovered = server.call(OPERATION, json!({"action":"members","name":"Served Vault"}));
    assert_eq!(recovered["members"].as_array().unwrap().len(), 3);
    let catalog = server.call("library_catalog", json!({"action":"report"}));
    assert_eq!(catalog["catalog"]["entries"], 5);

    // The store the served surface wrote is the store on disk.
    assert!(scratch.store_file().is_file());
    let stored = scratch.store();
    assert!(stored.get("version").is_none());
    assert_eq!(stored["collections"].as_array().unwrap().len(), 1);
    assert_eq!(stored["collections"][0]["name"], "Served Vault");

    server.stop();
    scratch.cleanup();
}

/// Every failure is scoped: the refusal names what is wrong, the store is
/// left exactly as it was found, and the rule-tree limits the settings
/// declare are enforced.
#[test]
fn scoped_failures_are_refused_and_leave_the_store_untouched() {
    let scratch = Scratch::new("failures");
    library_tree(&scratch.library);
    scratch.scan();
    scratch.operation(json!({
        "action": "create",
        "name": "Vault",
        "rules": all(vec![condition("media_type", "contains", "movie")]),
    }));
    let store_before = fs::read_to_string(scratch.store_file()).unwrap();

    let refused = |scratch: &Scratch, input: Value, wanted: &str| {
        let text = scratch.operation_error(input.clone());
        assert!(
            text.to_lowercase().contains(&wanted.to_lowercase()),
            "the refusal for {input} should mention {wanted:?}, got: {text}"
        );
        text
    };

    // The action and the fields each action reads.
    refused(
        &scratch,
        json!({"action": "fly"}),
        "unknown dynamic collection action",
    );
    refused(
        &scratch,
        json!({"action": "create", "name": "No Rules"}),
        "needs a rules object",
    );
    refused(
        &scratch,
        json!({
            "action": "create",
            "name": "Extra Field",
            "rules": condition("media_type", "contains", "movie"),
            "format": "m3u",
        }),
        "does not read the 'format' field",
    );
    refused(
        &scratch,
        json!({"action": "update", "name": "Vault", "format": "m3u"}),
        "does not read the 'format' field",
    );
    refused(
        &scratch,
        json!({"action": "update", "name": "Vault"}),
        "needs rules, new_name, or both",
    );
    refused(
        &scratch,
        json!({"action": "describe"}),
        "needs a 'name' value",
    );
    refused(
        &scratch,
        json!({"action": "export", "name": "Vault", "format": "wma"}),
        "unknown export format",
    );
    refused(
        &scratch,
        json!({"action": "describe", "name": "Ghost"}),
        "no dynamic collection named",
    );
    refused(
        &scratch,
        json!({"action": "delete", "name": "Ghost"}),
        "no dynamic collection named",
    );
    refused(
        &scratch,
        json!({"action": "refresh", "name": "Ghost"}),
        "no dynamic collection named",
    );
    refused(
        &scratch,
        json!({"action": "create", "name": "Vault", "rules": condition("media_type", "contains", "movie")}),
        "already exists",
    );

    for (key, value) in [
        ("output", json!(12)),
        ("format", json!(42)),
        ("overwrite", json!("true")),
    ] {
        refused(
            &scratch,
            json!({"action":"export", "name":"Vault", key:value}),
            key,
        );
    }
    refused(&scratch, json!({"action":"refresh","name":false}), "name");
    refused(
        &scratch,
        json!({"action":"update","name":"Vault","rules":{
        "kind":"condition","field":"title","op":"equals","value":"Dune","typo":true}}),
        "typo",
    );
    for path in [
        scratch.store_file(),
        scratch.catalog_dir().join("catalog.json"),
        scratch.library.join("Movies/Dune.2021.mp4"),
    ] {
        let before = fs::read(&path).unwrap();
        refused(
            &scratch,
            json!({"action":"export", "name":"Vault", "output":path, "overwrite":true}),
            "replace library data",
        );
        assert_eq!(fs::read(path).unwrap(), before);
    }

    // The rule tree itself: an unknown node kind, an unknown field, a
    // numeric operator over text, an empty value and an empty group.
    refused(
        &scratch,
        json!({
            "action": "create",
            "name": "Bad Tree",
            "rules": {"kind": "maybe", "rules": []},
        }),
        "nested AND/OR rule tree",
    );
    refused(
        &scratch,
        json!({
            "action": "create",
            "name": "Bad Field",
            "rules": condition("actor", "contains", "Nobody"),
        }),
        "unknown dynamic collection field",
    );
    refused(
        &scratch,
        json!({
            "action": "create",
            "name": "Bad Op",
            "rules": condition("title", "at_least", "3"),
        }),
        "at_least",
    );
    refused(
        &scratch,
        json!({
            "action": "create",
            "name": "Empty Value",
            "rules": condition("genre", "contains", "  "),
        }),
        "empty value",
    );
    refused(
        &scratch,
        json!({
            "action": "create",
            "name": "Empty Group",
            "rules": all(vec![]),
        }),
        "at least one child rule",
    );
    refused(
        &scratch,
        json!({
            "action": "create",
            "name": "Text Rules",
            "rules": "not a tree",
        }),
        "nested AND/OR rule tree",
    );

    // The settings limits: two conditions is the ceiling, and the depth is
    // measured from the root group.
    scratch.set_override("library.dynamic_collections_max_rules", json!(2));
    refused(
        &scratch,
        json!({
            "action": "create",
            "name": "Too Many",
            "rules": all(vec![
                condition("media_type", "contains", "movie"),
                condition("year", "at_least", "2000"),
                condition("size", "at_least", "1"),
            ]),
        }),
        "allows 2",
    );
    scratch.set_override("library.dynamic_collections_max_rules", json!(0));
    scratch.set_override("library.dynamic_collections_max_depth", json!(2));
    refused(
        &scratch,
        json!({
            "action": "create",
            "name": "Too Deep",
            "rules": all(vec![any(vec![all(vec![condition("media_type", "contains", "movie")])])]),
        }),
        "max_depth",
    );
    assert_eq!(read_text(&scratch.store_file()), store_before);
    // A tree within the depth limit is accepted once the limit is lifted.
    scratch.set_override("library.dynamic_collections_max_depth", json!(0));
    let accepted = scratch.operation(json!({
        "action": "create",
        "name": "Deep Enough",
        "rules": all(vec![any(vec![all(vec![condition("media_type", "contains", "movie")])])]),
    }));
    assert_eq!(accepted["members"], 3);

    // Every refusal above left the store byte-identical, apart from the
    // one collection the limit test was allowed to add.
    let store_after = scratch.store();
    let store_names: Vec<&str> = store_after["collections"]
        .as_array()
        .unwrap()
        .iter()
        .map(|entry| entry["name"].as_str().unwrap_or_default())
        .collect();
    // The store keeps its collections sorted by name, and every refusal
    // above left the store exactly as the accepted collections made it.
    assert_eq!(store_names, vec!["Deep Enough", "Vault"]);
    assert!(
        fs::read_to_string(scratch.store_file()).unwrap().len() >= store_before.len(),
        "the store only ever grew by accepted collections"
    );

    // Update changes the rules and the name, and the change is live.
    let updated = scratch.operation(json!({
        "action": "update",
        "name": "Vault",
        "new_name": "Vault Renamed",
        "rules": all(vec![condition("media_type", "contains", "episode")]),
    }));
    assert_eq!(updated["action"], "update");
    assert_eq!(updated["name"], "Vault Renamed");
    assert_eq!(updated["members"], 2, "the two show episodes now match");
    let listed = scratch.operation(json!({"action": "list"}));
    assert!(
        names(&listed).contains(&"Vault Renamed".to_owned()),
        "the rename is in the store: {listed}"
    );

    // Delete removes it for real.
    let deleted = scratch.operation(json!({"action": "delete", "name": "Vault Renamed"}));
    assert_eq!(deleted["deleted"], true);
    assert_eq!(deleted["collections"], 1);
    let listed = scratch.operation(json!({"action": "list"}));
    assert_eq!(names(&listed), vec!["Deep Enough".to_owned()]);
    let store_after_delete = scratch.store();
    assert!(
        store_after_delete["collections"]
            .as_array()
            .unwrap()
            .iter()
            .all(|entry| entry["name"].as_str() != Some("Vault Renamed")),
        "the deleted collection is gone from the store file"
    );

    scratch.cleanup();
}

/// The settings surface validates every operation's effective defaults, and
/// a dynamic collection's saved document carries its standing action. The
/// describe surface must accept the built-in and the saved standing action,
/// and the operation must still run past a saved one.
#[test]
fn the_standing_action_default_survives_settings_validation() {
    let scratch = Scratch::new("standing-action");

    // A fresh data folder describes the built-in defaults; the dynamic
    // collection's built-in default carries its standing action and the
    // describe surface must accept it.
    let built_in = scratch
        .command()
        .arg("--settings-describe")
        .output()
        .expect("the shipped binary runs");
    assert!(
        built_in.status.success(),
        "the describe surface refused the built-in default: {}",
        String::from_utf8_lossy(&built_in.stderr)
    );
    serde_json::from_slice::<Value>(&built_in.stdout).expect("the describe reports JSON");

    // The product persists an operation's saved defaults as the document's
    // JSON text. A saved standing action must survive the same validation,
    // and the operation must still run.
    scratch.set_override(
        OPERATION,
        Value::String(json!({"action": "status"}).to_string()),
    );
    let saved = scratch
        .command()
        .arg("--settings-describe")
        .output()
        .expect("the shipped binary runs");
    assert!(
        saved.status.success(),
        "the describe surface refused the saved standing action: {}",
        String::from_utf8_lossy(&saved.stderr)
    );
    let ran = scratch.operation(json!({"action": "list"}));
    assert_eq!(
        ran["action"], "list",
        "the operation ran past the saved default: {ran}"
    );

    scratch.cleanup();
}

/// Byte-size predicates use exact 64-bit unsigned integers across both the
/// command line and the served MCP surface: files differing by one byte above
/// the binary64 precision boundary (`2^53`) are distinguished cleanly, and
/// non-integer or out-of-range byte counts are refused without touching the
/// store.
#[test]
fn byte_size_predicates_preserve_exact_64_bit_integers_across_cli_and_served_rpc() {
    let scratch = Scratch::new("exact-size");
    library_tree(&scratch.library);
    scratch.scan();

    // First verify exact byte-size selection over the real scanned MP4 files.
    let dune_path = scratch.library.join("Movies/Dune.2021.mp4");
    let dune_bytes = fs::metadata(&dune_path).unwrap().len();
    let exact_real = scratch.operation(json!({
        "action": "create",
        "name": "Exact Real Size",
        "rules": all(vec![
            condition("folder", "ends_with", "Movies"),
            condition("size", "equals", &dune_bytes.to_string()),
        ]),
    }));
    assert_eq!(exact_real["members"], 1);
    assert_eq!(member_paths(&exact_real), vec![dune_path.display().to_string()]);

    // Now test the 2^53 and u64::MAX precision boundaries where binary64
    // collapses adjacent integers into the same float.
    let boundary = 1u64 << 53; // 9007199254740992
    let boundary_plus_one = boundary + 1; // 9007199254740993
    let max_minus_one = u64::MAX - 1;
    let max_u64 = u64::MAX;
    let catalog_path = scratch.catalog_dir().join("catalog.json");
    let mut catalog: Value = serde_json::from_str(&read_text(&catalog_path)).unwrap();
    let entries = catalog["entries"].as_array_mut().unwrap();
    for (name, bytes) in [
        ("Archive2p53", boundary),
        ("Archive2p53Plus1", boundary_plus_one),
        ("ArchiveNearMax", max_minus_one),
        ("ArchiveMax", max_u64),
    ] {
        entries.push(json!({
            "path": scratch.library.join(format!("Archive/{name}.mp4")).display().to_string(),
            "size": bytes,
            "modified_ns": 1_700_000_000_000_000_000i64,
            "title": {"kind": "movie", "name": name},
            "fingerprint": null,
            "digest": null,
        }));
    }
    fs::write(&catalog_path, catalog.to_string()).unwrap();

    // CLI exact equals and ordering across 2^53 vs 2^53 + 1.
    let eq_plus_one = scratch.operation(json!({
        "action": "create",
        "name": "Boundary Plus One",
        "rules": condition("size", "equals", &boundary_plus_one.to_string()),
    }));
    assert_eq!(eq_plus_one["members"], 1);
    assert_eq!(
        eq_plus_one["member_list"][0]["size"].as_u64(),
        Some(boundary_plus_one)
    );

    let after_boundary = scratch.operation(json!({
        "action": "create",
        "name": "After Boundary",
        "rules": condition("size", "after", &boundary.to_string()),
    }));
    let after_sizes: Vec<u64> = after_boundary["member_list"]
        .as_array()
        .unwrap()
        .iter()
        .map(|member| member["size"].as_u64().unwrap())
        .collect();
    assert_eq!(after_sizes.len(), 3);
    assert!(!after_sizes.contains(&boundary));
    assert!(after_sizes.contains(&boundary_plus_one));
    assert!(after_sizes.contains(&max_minus_one));
    assert!(after_sizes.contains(&max_u64));

    // Non-integer, negative, and overflowing byte sizes are refused and leave
    // the store byte-identical.
    let store_before = read_text(&scratch.store_file());
    for bad in ["10.5", "-1", "1e16", "18446744073709551616"] {
        let err = scratch.operation_error(json!({
            "action": "create",
            "name": "Invalid Size",
            "rules": condition("size", "equals", bad),
        }));
        assert!(
            err.contains("whole number of bytes"),
            "refusal for {bad} should require a whole number of bytes, got: {err}"
        );
    }
    assert_eq!(read_text(&scratch.store_file()), store_before);

    // Served MCP surface preserves the same exact 64-bit integer behavior and
    // refuses invalid byte counts locally without affecting unrelated tools.
    let mut server = LiveServer::start(&scratch.data);
    let served_eq = server.call_direct(
        OPERATION,
        json!({
            "action": "create",
            "name": "Served Max U64",
            "rules": condition("size", "equals", &max_u64.to_string()),
        }),
    );
    assert_eq!(served_eq["members"], 1);
    assert_eq!(served_eq["member_list"][0]["size"].as_u64(), Some(max_u64));

    let served_before = server.call_direct(
        OPERATION,
        json!({
            "action": "create",
            "name": "Served Between 2p53 And Max",
            "rules": all(vec![
                condition("size", "at_least", &boundary_plus_one.to_string()),
                condition("size", "before", &max_u64.to_string()),
            ]),
        }),
    );
    let between_sizes: Vec<u64> = served_before["member_list"]
        .as_array()
        .unwrap()
        .iter()
        .map(|member| member["size"].as_u64().unwrap())
        .collect();
    assert_eq!(between_sizes.len(), 2);
    assert!(between_sizes.contains(&boundary_plus_one));
    assert!(between_sizes.contains(&max_minus_one));

    let refused = server.call_error(
        OPERATION,
        json!({
            "action": "create",
            "name": "Served Fractional Size",
            "rules": condition("size", "equals", "9007199254740992.5"),
        }),
    );
    let text = refused["result"]["content"][0]["text"]
        .as_str()
        .unwrap_or_default();
    assert!(text.contains("whole number of bytes"), "{text}");

    let still_ok = server.call(OPERATION, json!({"action": "members", "name": "Served Max U64"}));
    assert_eq!(still_ok["members"].as_array().unwrap().len(), 1);
    assert_eq!(still_ok["members"][0]["size"].as_u64(), Some(max_u64));

    server.stop();
    scratch.cleanup();
}
