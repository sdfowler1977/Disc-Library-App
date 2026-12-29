//! End-to-end tests for the portable movie collections of the Local Media
//! Library Catalog.
//!
//! Every case builds real media files on disk, drives the real shipped
//! binary over the command line and the served request surface, and then
//! reads the media bytes, the collection state and the metadata sidecars
//! back off the filesystem. Nothing is mocked, nothing is stubbed and no
//! external program is started: the movies are written by the test, the
//! content digests are SHA-256 computed here and compared against the
//! bytes the product left on disk.
//!
//! A collection is a portable group of movies. It never moves a media
//! file and never rewrites a movie's own bytes: it writes a `<set>` tag
//! into the movie's sidecar and it remembers the tag the movie carried
//! before, so removing the movie from the collection puts the sidecar
//! back the way the user left it.

use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::fs;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

/// The operation the collections are reached through on every surface.
const OPERATION: &str = "library_catalog";

/// The state file the collections are written into, held beside the
/// movies it describes so a portable library carries its own grouping.
const COLLECTIONS_FILE: &str = ".media-collections.json";

static SCRATCHES: AtomicU64 = AtomicU64::new(0);

/// One scratch library: a data folder holding the settings the shipped
/// binary reads, and a library folder holding real media files.
struct Scratch {
    data: PathBuf,
    library: PathBuf,
}

impl Scratch {
    fn new() -> Self {
        let root = std::env::temp_dir().join(format!(
            "disc-library-collections-e2e-{}-{}",
            std::process::id(),
            SCRATCHES.fetch_add(1, Ordering::SeqCst)
        ));
        fs::create_dir_all(&root).expect("the scratch root is created");
        let data = root.join("data");
        let library = root.join("library");
        for dir in [&data, &library] {
            fs::create_dir_all(dir).expect("every scratch folder is created");
        }
        fs::write(
            data.join("studio.json"),
            json!({"overrides": {}}).to_string(),
        )
        .expect("the settings file is written");
        Self { data, library }
    }

    /// The environment every run of the shipped binary sees: an empty
    /// environment plus this scratch data folder, so no setting from the
    /// live home can reach the library.
    fn command(&self) -> Command {
        let mut command = Command::new(env!("CARGO_BIN_EXE_disc-library"));
        command
            .env_clear()
            .env("DISC_LIBRARY_DATA", &self.data)
            .env("HOME", &self.data)
            .current_dir(&self.data);
        command
    }

    fn operation(&self, input: Value) -> Value {
        let output = self
            .command()
            .arg(format!("--{OPERATION}"))
            .arg(input.to_string())
            .output()
            .expect("the shipped binary runs");
        assert!(
            output.status.success(),
            "the catalog operation failed: {}",
            String::from_utf8_lossy(&output.stderr)
        );
        serde_json::from_slice(&output.stdout).expect("the operation reports JSON")
    }

    fn operation_error(&self, input: Value) -> String {
        let output = self
            .command()
            .arg(format!("--{OPERATION}"))
            .arg(input.to_string())
            .output()
            .expect("the shipped binary runs");
        assert!(
            !output.status.success(),
            "the operation was expected to be refused: {}",
            String::from_utf8_lossy(&output.stdout)
        );
        String::from_utf8_lossy(&output.stderr).into_owned()
    }

    fn state_path(&self) -> PathBuf {
        self.library.join(COLLECTIONS_FILE)
    }

    fn state_bytes(&self) -> Vec<u8> {
        fs::read(self.state_path()).expect("the collection state is on disk")
    }

    fn media(&self, relative: &str) -> PathBuf {
        self.library.join(relative)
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
        if std::env::var_os("KEEP_LIBRARY_COLLECTIONS_E2E").is_none() {
            self.cleanup();
        }
    }
}

/// Deterministic bytes for one movie. The content is what a movie holds;
/// only its length and its SHA-256 matter here.
fn movie_bytes(tag: &str, length: usize) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(length);
    while bytes.len() < length {
        bytes.extend_from_slice(tag.as_bytes());
    }
    bytes.truncate(length);
    bytes
}

fn digest_of(bytes: &[u8]) -> String {
    format!("{:x}", Sha256::digest(bytes))
}

/// The library the collection actions work on: two sequels of one film
/// and one film that stands alone, held in real folders on disk.
fn library_tree(library: &Path) -> Vec<(&'static str, Vec<u8>)> {
    let files = vec![
        ("Movies/Journey 2.mp4", movie_bytes("JOURNEY-TWO", 4096)),
        ("Movies/Journey 3.mp4", movie_bytes("JOURNEY-THREE", 4096)),
        ("Movies/Solo.2024.mkv", movie_bytes("SOLO-ONE", 2048)),
    ];
    for (relative, bytes) in &files {
        let path = library.join(relative);
        fs::create_dir_all(path.parent().expect("every movie has a folder")).unwrap();
        fs::write(&path, bytes)
            .unwrap_or_else(|error| panic!("{} is written: {error}", path.display()));
    }
    files
}

fn relative_of(scratch: &Scratch, relative: &str) -> String {
    scratch.library.join(relative).display().to_string()
}

/// The name of the one collection the result holds.
fn collection_name(result: &Value) -> String {
    result["collections"]
        .as_array()
        .and_then(|collections| collections.first())
        .map(|collection| collection["name"].as_str().unwrap_or_default().to_owned())
        .unwrap_or_default()
}

/// The `<set><name>` the product wrote into a movie sidecar, read back
/// from the bytes on disk.
fn set_name_of(scratch: &Scratch, relative: &str) -> Option<String> {
    let nfo = scratch.media(relative).with_extension("nfo");
    if !nfo.is_file() {
        return None;
    }
    let bytes = fs::read(&nfo).expect("the sidecar is readable");
    let node = disc_library::library_export::parse_xml(&bytes).expect("the sidecar parses");
    let set = node
        .children
        .iter()
        .find(|child| child.name.eq_ignore_ascii_case("set"))?;
    set.children
        .iter()
        .find(|child| child.name.eq_ignore_ascii_case("name"))
        .map(|child| child.text.trim().to_owned())
        .filter(|name| !name.is_empty())
}

/// A collection is created, filled with real movies, ordered, renamed and
/// emptied again through the shipped command line. The movies keep their
/// bytes, the sidecars carry the `<set>` tag, and a movie that carried a
/// tag before gets it back when it leaves the collection.
#[test]
fn collections_are_created_assigned_ordered_renamed_and_removed_through_the_cli() {
    let scratch = Scratch::new();
    let files = library_tree(&scratch.library);
    let before: Vec<(String, String)> = files
        .iter()
        .map(|(relative, bytes)| (relative.to_string(), digest_of(bytes)))
        .collect();

    // The library starts with no collection and no state file.
    let empty = scratch.operation(json!({
        "action": "collections",
        "root": scratch.library.display().to_string(),
    }));
    assert_eq!(empty["action"], "collections");
    assert_eq!(empty["collections"].as_array().map_or(0, Vec::len), 0);

    // A collection is created by name.
    let created = scratch.operation(json!({
        "action": "create_collection",
        "root": scratch.library.display().to_string(),
        "name": "Journeys & Beyond",
    }));
    assert_eq!(created["collection"], "Journeys & Beyond");
    assert_eq!(collection_name(&created), "Journeys & Beyond");
    assert_eq!(created["collections"][0]["count"], 0);
    assert_eq!(created["collections"][0]["automatic"], false);

    // Two real movies join it, by the paths a user sees on disk.
    let assigned = scratch.operation(json!({
        "action": "assign_items",
        "root": scratch.library.display().to_string(),
        "collection": "Journeys & Beyond",
        "items": [
            relative_of(&scratch, "Movies/Journey 2.mp4"),
            relative_of(&scratch, "Movies/Journey 3.mp4"),
        ],
    }));
    assert_eq!(assigned["assigned"], 2);
    assert_eq!(assigned["collections"][0]["count"], 2);

    // The movies kept their bytes: a collection never rewrites a movie.
    for (relative, digest) in &before {
        let bytes = fs::read(scratch.media(relative)).expect("the movie is readable");
        assert_eq!(digest_of(&bytes), *digest, "{relative} kept its bytes");
    }

    // Each member carries the collection as a portable set tag in its own
    // sidecar, beside the movie.
    assert_eq!(
        set_name_of(&scratch, "Movies/Journey 2.mp4").as_deref(),
        Some("Journeys & Beyond")
    );
    assert_eq!(
        set_name_of(&scratch, "Movies/Journey 3.mp4").as_deref(),
        Some("Journeys & Beyond")
    );
    assert!(
        !scratch
            .media("Movies/Solo.2024.mkv")
            .with_extension("nfo")
            .exists(),
        "a movie outside the collection gets no sidecar"
    );

    // The state is a real file beside the movies it describes.
    let state: Value =
        serde_json::from_slice(&scratch.state_bytes()).expect("the collection state parses");
    assert_eq!(state["format"], "media-collections");
    assert_eq!(state["collections"][0]["name"], "Journeys & Beyond");
    assert_eq!(
        state["collections"][0]["items"][0]["path"],
        "Movies/Journey 2.mp4"
    );

    // The collection is renamed and the sidecars follow the new name.
    let renamed = scratch.operation(json!({
        "action": "rename_collection",
        "root": scratch.library.display().to_string(),
        "collection": "Journeys & Beyond",
        "new_name": "Journey Collection",
    }));
    assert_eq!(renamed["collection"], "Journey Collection");
    assert_eq!(renamed["previous_name"], "Journeys & Beyond");
    assert_eq!(
        set_name_of(&scratch, "Movies/Journey 2.mp4").as_deref(),
        Some("Journey Collection")
    );

    // The order of the members is the order the user states.
    let ordered = scratch.operation(json!({
        "action": "order_items",
        "root": scratch.library.display().to_string(),
        "collection": "Journey Collection",
        "items": [
            relative_of(&scratch, "Movies/Journey 3.mp4"),
            relative_of(&scratch, "Movies/Journey 2.mp4"),
        ],
    }));
    assert_eq!(ordered["ordered"], true);
    let listed = scratch.operation(json!({
        "action": "collections",
        "root": scratch.library.display().to_string(),
    }));
    let members = listed["collections"][0]["items"]
        .as_array()
        .expect("the members are listed");
    assert_eq!(members.len(), 2);
    assert_eq!(members[0]["relative_path"], "Movies/Journey 3.mp4");
    assert_eq!(members[1]["relative_path"], "Movies/Journey 2.mp4");

    // A member leaves the collection and the sidecar the product created
    // for it is taken away again.
    let removed = scratch.operation(json!({
        "action": "remove_items",
        "root": scratch.library.display().to_string(),
        "collection": "Journey Collection",
        "items": [relative_of(&scratch, "Movies/Journey 3.mp4")],
    }));
    assert_eq!(removed["removed"], 1);
    let after_removal = scratch.operation(json!({
        "action": "collections",
        "root": scratch.library.display().to_string(),
    }));
    assert_eq!(after_removal["collections"][0]["count"], 1);
    assert!(
        !scratch
            .media("Movies/Journey 3.mp4")
            .with_extension("nfo")
            .exists(),
        "the sidecar created for membership is removed with it"
    );
    assert_eq!(
        set_name_of(&scratch, "Movies/Journey 2.mp4").as_deref(),
        Some("Journey Collection"),
        "the member that stayed keeps the tag"
    );

    // The movies are still the movies the user had.
    for (relative, digest) in &before {
        let bytes = fs::read(scratch.media(relative)).expect("the movie is readable");
        assert_eq!(digest_of(&bytes), *digest, "{relative} kept its bytes");
    }
}

/// A movie that carried a set tag before it joined a collection gets that
/// tag back when it leaves, and a movie that carried no sidecar gets none
/// left behind.
#[test]
fn a_movie_that_leaves_a_collection_gets_its_own_metadata_back() {
    let scratch = Scratch::new();
    library_tree(&scratch.library);
    let nfo = scratch.media("Movies/Journey 2.mp4").with_extension("nfo");
    fs::write(
        &nfo,
        "<?xml version=\"1.0\"?><movie><title>Journey 2</title><plot>Keep this plot.</plot><set><name>Previous Set</name><overview>Keep overview.</overview></set></movie>",
    )
    .expect("the sidecar is written");
    let movie = fs::read(scratch.media("Movies/Journey 2.mp4")).expect("the movie is readable");

    scratch.operation(json!({
        "action": "create_collection",
        "root": scratch.library.display().to_string(),
        "name": "Journey Collection",
    }));
    scratch.operation(json!({
        "action": "assign_items",
        "root": scratch.library.display().to_string(),
        "collection": "Journey Collection",
        "items": [relative_of(&scratch, "Movies/Journey 2.mp4")],
    }));
    assert_eq!(
        set_name_of(&scratch, "Movies/Journey 2.mp4").as_deref(),
        Some("Journey Collection"),
        "the assignment replaced the old tag"
    );
    let plot = fs::read_to_string(&nfo).expect("the sidecar is readable");
    assert!(
        plot.contains("Keep this plot."),
        "the rest of the sidecar survived the assignment: {plot}"
    );

    let deleted = scratch.operation(json!({
        "action": "delete_collection",
        "root": scratch.library.display().to_string(),
        "collection": "Journey Collection",
    }));
    assert_eq!(deleted["collection"], "Journey Collection");
    assert_eq!(deleted["removed_items"], 1);
    assert_eq!(
        set_name_of(&scratch, "Movies/Journey 2.mp4").as_deref(),
        Some("Previous Set"),
        "the tag the movie carried before is restored"
    );
    let restored = fs::read_to_string(&nfo).expect("the sidecar is readable");
    assert!(
        restored.contains("Keep overview."),
        "the whole set tag came back: {restored}"
    );
    assert_eq!(
        fs::read(scratch.media("Movies/Journey 2.mp4")).expect("the movie is readable"),
        movie,
        "the movie kept its bytes"
    );
}

/// Sequels of one film are grouped into a portable collection on their
/// own, without a media file being moved and without a ceiling on the
/// number of the sequel.
#[test]
fn sequels_are_grouped_into_a_portable_collection_without_moving_media() {
    let scratch = Scratch::new();
    library_tree(&scratch.library);
    let before: Vec<String> = ["Movies/Journey 2.mp4", "Movies/Journey 3.mp4"]
        .iter()
        .map(|relative| {
            digest_of(&fs::read(scratch.media(relative)).expect("the movie is readable"))
        })
        .collect();

    let grouped = scratch.operation(json!({
        "action": "auto_group_franchises",
        "root": scratch.library.display().to_string(),
    }));
    assert_eq!(grouped["action"], "auto_group_franchises");
    assert_eq!(grouped["groups_found"], 1);
    assert_eq!(grouped["created"], 1);
    assert_eq!(grouped["assigned"], 2);
    assert_eq!(collection_name(&grouped), "Journey");
    assert_eq!(grouped["collections"][0]["automatic"], true);
    assert_eq!(grouped["collections"][0]["count"], 2);

    // The grouping is a portable tag, not a move.
    for relative in ["Movies/Journey 2.mp4", "Movies/Journey 3.mp4"] {
        assert_eq!(
            set_name_of(&scratch, relative).as_deref(),
            Some("Journey"),
            "{relative} carries the collection"
        );
    }
    assert!(
        !scratch
            .media("Movies/Solo.2024.mkv")
            .with_extension("nfo")
            .exists(),
        "a film with no sequel gets no collection"
    );
    let after: Vec<String> = ["Movies/Journey 2.mp4", "Movies/Journey 3.mp4"]
        .iter()
        .map(|relative| {
            digest_of(&fs::read(scratch.media(relative)).expect("the movie is readable"))
        })
        .collect();
    assert_eq!(after, before, "the movies kept their bytes");

    // Running the grouping again changes nothing: it is idempotent.
    let again = scratch.operation(json!({
        "action": "auto_group_franchises",
        "root": scratch.library.display().to_string(),
    }));
    assert_eq!(again["groups_found"], 1);
    assert_eq!(again["created"], 0);
    assert_eq!(again["assigned"], 0);
    assert_eq!(again["changed"], false);
}

/// A refused collection action changes nothing. The saved state keeps its
/// bytes, the movies keep their bytes, no sidecar is written, and the
/// next valid action still succeeds.
#[test]
fn a_refused_collection_action_changes_no_state_no_metadata_and_no_media() {
    let scratch = Scratch::new();
    library_tree(&scratch.library);
    scratch.operation(json!({
        "action": "create_collection",
        "root": scratch.library.display().to_string(),
        "name": "Held",
    }));
    let state_before = scratch.state_bytes();
    let movie = fs::read(scratch.media("Movies/Solo.2024.mkv")).expect("the movie is readable");

    // A movie outside the library root is not a member of anything.
    let outside = scratch.data.join("Outside.2024.mkv");
    fs::write(&outside, movie_bytes("OUTSIDE", 1024)).expect("the outside movie is written");
    let error = scratch.operation_error(json!({
        "action": "assign_items",
        "root": scratch.library.display().to_string(),
        "collection": "Held",
        "items": [outside.display().to_string()],
    }));
    assert!(
        error.contains("outside the library"),
        "the refusal names the rule: {error}"
    );

    // A collection name that is already taken is refused too.
    let duplicate = scratch.operation_error(json!({
        "action": "create_collection",
        "root": scratch.library.display().to_string(),
        "name": "Held",
    }));
    assert!(
        duplicate.contains("already exists"),
        "the refusal names the rule: {duplicate}"
    );

    // A name that would write into the folder tree is refused.
    let path_name = scratch.operation_error(json!({
        "action": "create_collection",
        "root": scratch.library.display().to_string(),
        "name": "Nested/Name",
    }));
    assert!(
        path_name.contains("path separators"),
        "the refusal names the rule: {path_name}"
    );

    // Nothing moved: the state kept its bytes, the movies kept their
    // bytes, and no sidecar was written for the movie that was refused.
    assert_eq!(
        scratch.state_bytes(),
        state_before,
        "the saved state is unchanged"
    );
    assert_eq!(
        fs::read(scratch.media("Movies/Solo.2024.mkv")).expect("the movie is readable"),
        movie,
        "the movie kept its bytes"
    );
    assert!(
        !scratch
            .media("Movies/Solo.2024.mkv")
            .with_extension("nfo")
            .exists(),
        "a refused assignment writes no sidecar"
    );

    // The next valid action still succeeds: the refusal was scoped.
    let listed = scratch.operation(json!({
        "action": "collections",
        "root": scratch.library.display().to_string(),
    }));
    assert_eq!(listed["collections"].as_array().map_or(0, Vec::len), 1);
    assert_eq!(collection_name(&listed), "Held");
    assert_eq!(listed["collections"][0]["count"], 0);
}

/// The served request surface offers the same collection actions as the
/// command line, and refuses the same inputs.
#[test]
fn the_served_request_surface_offers_the_same_collection_actions() {
    let scratch = Scratch::new();
    library_tree(&scratch.library);
    let mut server = LiveServer::start(&scratch.data);

    let created = server.call_direct(
        OPERATION,
        json!({
            "action": "create_collection",
            "root": scratch.library.display().to_string(),
            "name": "Served Collection",
        }),
    );
    assert_eq!(created["collection"], "Served Collection");

    let assigned = server.call_direct(
        OPERATION,
        json!({
            "action": "assign_items",
            "root": scratch.library.display().to_string(),
            "collection": "Served Collection",
            "items": [relative_of(&scratch, "Movies/Solo.2024.mkv")],
        }),
    );
    assert_eq!(assigned["assigned"], 1);
    assert_eq!(
        set_name_of(&scratch, "Movies/Solo.2024.mkv").as_deref(),
        Some("Served Collection"),
        "the served surface wrote the same sidecar"
    );

    let listed = server.call_direct(
        OPERATION,
        json!({
            "action": "collections",
            "root": scratch.library.display().to_string(),
        }),
    );
    assert_eq!(collection_name(&listed), "Served Collection");
    assert_eq!(listed["collections"][0]["count"], 1);

    // The served surface refuses a field the action does not take, just
    // as the command line does.
    server.call_error(
        OPERATION,
        json!({
            "action": "collections",
            "root": scratch.library.display().to_string(),
            "name": "Not Allowed",
        }),
    );
    let after = scratch.operation(json!({
        "action": "collections",
        "root": scratch.library.display().to_string(),
    }));
    assert_eq!(after["collections"][0]["count"], 1);
    assert_eq!(
        after["collections"][0]["items"][0]["relative_path"], "Movies/Solo.2024.mkv",
        "the refused call left the members alone"
    );

    server.stop();
}

/// A real served process speaking the product's own request protocol.
struct LiveServer {
    data: PathBuf,
    child: Child,
    port: u16,
    key: String,
}

impl LiveServer {
    fn start(data: &Path) -> Self {
        let port = free_port();
        // The served surface only starts once the shipped settings turn MCP
        // on, exactly as the Connections panel does.
        let mut rows = vec!["127.0.0.1"; 11];
        rows[9] = "true";
        fs::write(data.join("settings"), rows.join("\n")).expect("the MCP switch is written");
        let mut child = Command::new(env!("CARGO_BIN_EXE_disc-library"))
            .env_clear()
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
        Self {
            data: data.to_path_buf(),
            child,
            port,
            key,
        }
    }

    fn request(&self, method: &str, params: Value) -> Value {
        let mut stream = TcpStream::connect(("127.0.0.1", self.port)).expect("the port answers");
        stream
            .set_read_timeout(Some(Duration::from_secs(30)))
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

    fn call_direct(&self, tool: &str, arguments: Value) -> Value {
        let response = self.request("tools/call", json!({"name": tool, "arguments": arguments}));
        assert!(
            response["result"]["isError"] != true,
            "the served call was refused: {response}"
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

    fn stop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
        let _ = fs::remove_dir_all(
            self.data
                .parent()
                .expect("the scratch root holds the data folder"),
        );
    }
}

fn free_port() -> u16 {
    let listener = TcpListener::bind("127.0.0.1:0").expect("a port is reserved");
    let port = listener.local_addr().expect("the port is known").port();
    drop(listener);
    port
}
