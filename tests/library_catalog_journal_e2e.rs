//! End-to-end tests for the Local Media Library Catalog and its
//! crash-safe destination save journal.
//!
//! Every case builds real media files on disk, drives the real shipped
//! binary over the command line and the served request surface, and then
//! reads the bytes, the catalog state and the save journal back off the
//! filesystem. Nothing is mocked, nothing is stubbed and no external
//! program is started: the media files are written by the test, the
//! content digests are SHA-256 computed here and compared against the
//! digests the product recorded.

use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::fs;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

/// The operation the library catalog is reached through on every surface.
const OPERATION: &str = "library_catalog";

static SCRATCHES: AtomicU64 = AtomicU64::new(0);

/// One scratch library: a data folder holding the catalog and its save
/// journal, a library folder holding real media files, and a destination
/// folder the saves land in.
struct Scratch {
    data: PathBuf,
    library: PathBuf,
    destination: PathBuf,
}

impl Scratch {
    fn new() -> Self {
        let root = std::env::temp_dir().join(format!(
            "disc-library-catalog-journal-e2e-{}-{}",
            std::process::id(),
            SCRATCHES.fetch_add(1, Ordering::SeqCst)
        ));
        fs::create_dir_all(&root).expect("the scratch root is created");
        let data = root.join("data");
        let library = root.join("library");
        let destination = root.join("destination");
        for dir in [&data, &library, &destination] {
            fs::create_dir_all(dir).expect("every scratch folder is created");
        }
        // The catalog and its journal live in their own folder, placed by
        // the library.catalog_dir setting exactly as the product places it.
        fs::write(
            data.join("studio.json"),
            json!({
                "overrides": {
                    "library.catalog_dir": data.join("library-catalog").display().to_string(),
                    "library.digest_content": true,
                }
            })
            .to_string(),
        )
        .expect("the settings override is written");
        Self {
            data,
            library,
            destination,
        }
    }

    /// The environment every run of the shipped binary sees: an empty
    /// environment plus this scratch data folder, so no setting from the
    /// live home can reach the catalog.
    fn command(&self) -> Command {
        let mut command = Command::new(env!("CARGO_BIN_EXE_disc-library"));
        command
            .env_clear()
            .env("DISC_LIBRARY_DATA", &self.data)
            .env("HOME", &self.data);
        #[cfg(windows)]
        {
            for key in ["SYSTEMROOT", "WINDIR", "PATH", "TEMP", "TMP"] {
                if let Some(val) = std::env::var_os(key) {
                    command.env(key, val);
                }
            }
            command.env("USERPROFILE", &self.data);
        }
        command.current_dir(&self.data);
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
            "the operation was expected to be refused"
        );
        String::from_utf8_lossy(&output.stderr).into_owned()
    }

    fn catalog_dir(&self) -> PathBuf {
        self.data.join("library-catalog")
    }

    fn journal_path(&self) -> PathBuf {
        self.catalog_dir().join("journal.jsonl")
    }

    fn state_path(&self) -> PathBuf {
        self.catalog_dir().join("catalog.json")
    }

    fn staging_dir(&self) -> PathBuf {
        self.destination.join(".catalog-staging")
    }

    /// Appends one journal record exactly as the product writes it, so a
    /// test can place the product mid-journey between two records.
    fn append_journal(&self, record: Value) {
        let mut file = fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(self.journal_path())
            .expect("the journal is open for append");
        file.write_all(record.to_string().as_bytes())
            .expect("the record is written");
        file.write_all(b"\n").expect("the record is terminated");
    }

    fn journal_records(&self) -> Vec<Value> {
        fs::read_to_string(self.journal_path())
            .expect("the journal is on disk")
            .lines()
            .map(|line| serde_json::from_str(line).expect("every journal record parses"))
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

/// Deterministic bytes for one media file. The content is what a rip
/// holds; only its length and its SHA-256 matter to the catalog.
fn media_bytes(tag: &str, length: usize) -> Vec<u8> {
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

/// The library the scan catalogues: two copies of one film held under two
/// folders, one film held once, and one show held over two seasons with
/// episode one of the first season held twice. A non-media file sits
/// beside them and must not be catalogued.
fn library_tree(library: &Path) -> Vec<(&'static str, Vec<u8>)> {
    let files = vec![
        ("Movies/Dune.2021.mp4", media_bytes("DUNE-MASTER", 4096)),
        ("Backup/Dune.2021.mp4", media_bytes("DUNE-MASTER", 4096)),
        ("Movies/Holder.2024.mp4", media_bytes("HOLDER-ONE", 2048)),
        (
            "Shows/North/Season 01/North.S01E01.mkv",
            media_bytes("NORTH-E01", 3072),
        ),
        (
            "Shows/North/Season 01/North.S01E02.mkv",
            media_bytes("NORTH-E02", 3072),
        ),
        ("Backup/North.S01E01.mkv", media_bytes("NORTH-E01", 3072)),
        (
            "Shows/North/Season 02/North.S02E01.mkv",
            media_bytes("NORTH-E03", 3072),
        ),
        ("Movies/notes.txt", b"not a media file".to_vec()),
    ];
    for (relative, bytes) in &files {
        let path = library.join(relative);
        fs::create_dir_all(path.parent().expect("every file has a folder")).unwrap();
        fs::write(&path, bytes).unwrap_or_else(|error| panic!("{} is written: {error}", path.display()));
    }
    files
}

fn source(library: &Path, relative: &str) -> String {
    relative
        .split('/')
        .fold(library.to_path_buf(), |path, part| path.join(part))
        .display()
        .to_string()
}

fn read_bytes(path: &Path) -> Vec<u8> {
    fs::read(path).unwrap_or_else(|error| panic!("{} is readable: {error}", path.display()))
}

fn texts(value: &Value) -> Vec<String> {
    value
        .as_array()
        .map_or_else(Vec::new, |items| {
            items
                .iter()
                .map(|item| item.as_str().unwrap_or_default().to_owned())
                .collect()
        })
}

fn numbers(value: &Value) -> Vec<u64> {
    value
        .as_array()
        .map_or_else(Vec::new, |items| {
            items.iter().filter_map(Value::as_u64).collect()
        })
}

fn title<'a>(result: &'a Value, wanted: &str) -> &'a Value {
    result["titles"]
        .as_array()
        .unwrap_or_else(|| panic!("the report holds titles"))
        .iter()
        .find(|title| title["title"].as_str() == Some(wanted))
        .unwrap_or_else(|| panic!("the report holds the title {wanted}"))
}

/// A scan of a real library catalogues every real media file, groups the
/// titles and seasons it found, and proves the duplicate groups from the
/// SHA-256 of the bytes on disk.
#[test]
fn the_scan_catalogues_real_files_titles_seasons_and_content_duplicates() {
    let scratch = Scratch::new();
    let files = library_tree(&scratch.library);
    let scan = scratch.operation(json!({
        "action": "scan",
        "root": scratch.library.display().to_string(),
    }));

    // Every media file was read from disk and hashed; the text file was not.
    assert_eq!(scan["action"], "scan");
    assert_eq!(scan["scan"]["added"], 7, "seven media files are catalogued");
    assert_eq!(scan["scan"]["digests_taken"], 7);
    assert_eq!(
        scan["scan"]["errors"].as_array().map_or(0, Vec::len),
        0,
        "no file failed to read"
    );
    assert_eq!(scan["catalog"]["entries"], 7);
    assert_eq!(scan["catalog"]["movies"], 3);
    assert_eq!(scan["catalog"]["episodes"], 4);

    // The state file is a real file in the configured folder. A scan makes
    // no save job, so the journal is not created by a scan alone.
    assert!(scratch.state_path().is_file(), "the catalog state is on disk");
    assert!(
        !scratch.journal_path().exists(),
        "a scan writes no save journal record"
    );

    // The two copies of the film are one title holding two files, each
    // carrying the path the catalog recorded.
    let dune = title(&scan, "Dune 2021");
    assert_eq!(dune["episode"], false);
    let dune_files = dune["files"].as_array().expect("the files are listed");
    assert_eq!(dune_files.len(), 2);
    let dune_paths: Vec<&str> = dune_files
        .iter()
        .map(|file| file["path"].as_str().expect("the path is stated"))
        .collect();
    assert!(dune_paths.contains(&source(&scratch.library, "Movies/Dune.2021.mp4").as_str()));
    assert!(dune_paths.contains(&source(&scratch.library, "Backup/Dune.2021.mp4").as_str()));
    assert_eq!(
        dune_files[0]["name"], "Dune.2021.mp4",
        "the report names the file it holds"
    );

    // The show is one title holding four episode files over two seasons.
    // Episode one of the first season is held twice: the season lists the
    // held copies file by file, and the group flags the repeated number.
    let north = title(&scan, "North");
    assert_eq!(north["episode"], true);
    assert_eq!(north["files"].as_array().map_or(0, Vec::len), 4);
    let seasons = north["seasons"].as_array().expect("the seasons are listed");
    assert_eq!(seasons.len(), 2);
    assert_eq!(seasons[0]["season"], 1);
    assert_eq!(numbers(&seasons[0]["episodes"]), vec![1, 1, 2]);
    assert_eq!(seasons[1]["season"], 2);
    assert_eq!(numbers(&seasons[1]["episodes"]), vec![1]);
    assert_eq!(numbers(&north["repeated"]), vec![1]);

    // The series report states the held episodes uniquely, with the gaps
    // between the lowest and the highest held number and the repeated
    // numbers, season by season.
    let series = scan["series"].as_array().expect("the series are listed");
    assert_eq!(series.len(), 1);
    assert_eq!(series[0]["show"], "North");
    let reported = series[0]["seasons"].as_array().expect("the seasons");
    assert_eq!(reported.len(), 2);
    assert_eq!(numbers(&reported[0]["episodes"]), vec![1, 2]);
    assert_eq!(numbers(&reported[0]["missing"]), Vec::<u64>::new());
    assert_eq!(numbers(&reported[0]["repeated"]), vec![1]);
    assert_eq!(numbers(&reported[1]["episodes"]), vec![1]);
    assert_eq!(numbers(&reported[1]["missing"]), Vec::<u64>::new());
    assert_eq!(numbers(&reported[1]["repeated"]), Vec::<u64>::new());

    // Two duplicate groups are proved from the content digests, and the
    // quality sweep ranks the same files.
    let exact = scan["duplicates"]["exact"]
        .as_array()
        .expect("the exact duplicate groups");
    assert_eq!(exact.len(), 2, "two content duplicates are proved");
    for group in exact {
        assert_eq!(group["basis"], "digest");
        let members = group["files"].as_array().expect("the members");
        assert_eq!(members.len(), 2);
        let digest = group["value"].as_str().expect("the digest");
        assert_eq!(digest.len(), 64, "a SHA-256 is 64 hex characters");
    }
    let held = exact
        .iter()
        .flat_map(|group| texts(&group["files"]))
        .collect::<Vec<_>>();
    assert!(held.contains(&"Dune.2021.mp4".to_owned()));
    assert!(held.contains(&"North.S01E01.mkv".to_owned()));

    let quality = scan["quality_duplicates"]
        .as_array()
        .expect("the quality duplicates");
    assert!(!quality.is_empty(), "the quality sweep reports the copies");
    for group in quality {
        assert!(group["identity"].as_str().is_some());
        assert!(group["keeper"].as_str().is_some());
        assert!(
            group["copies"].as_array().map_or(0, Vec::len) >= 2,
            "a group holds more than one copy"
        );
    }

    // A second scan of the same library is idempotent: the bytes on disk
    // did not change, so nothing is added and every file is unchanged.
    let again = scratch.operation(json!({
        "action": "scan",
        "root": scratch.library.display().to_string(),
    }));
    assert_eq!(again["scan"]["added"], 0);
    assert_eq!(again["scan"]["updated"], 0);
    assert_eq!(again["scan"]["removed"], 0);
    assert_eq!(again["scan"]["unchanged"], 7);
    assert_eq!(again["scan"]["digests_taken"], 0);

    // The reported digests are the SHA-256 of the bytes the test wrote.
    // The state file holds the catalog entries as one list of records.
    let state: Value =
        serde_json::from_str(&fs::read_to_string(scratch.state_path()).unwrap())
            .expect("the catalog state parses");
    let entries = state["entries"]
        .as_array()
        .expect("the state holds the entry list");
    assert_eq!(entries.len(), 7);
    for (path, bytes) in &files {
        if path.ends_with(".txt") {
            continue;
        }
        let entry = entries
            .iter()
            .find(|entry| {
                entry["path"]
                    .as_str()
                    .is_some_and(|held| held.replace('\\', "/").ends_with(path))
            })
            .unwrap_or_else(|| panic!("{} is catalogued", path));
        assert_eq!(
            entry["digest"].as_str(),
            Some(digest_of(bytes).as_str()),
            "{} holds the digest of its own bytes",
            path
        );
    }

    scratch.cleanup();
}

/// A save stages the bytes inside the destination, proves them against the
/// source digest, renames them into place and journals every step. The
/// journal is the proof the destination holds the file.
#[test]
fn a_save_is_staged_verified_and_committed_and_the_journal_proves_it() {
    let scratch = Scratch::new();
    library_tree(&scratch.library);
    scratch.operation(json!({
        "action": "scan",
        "root": scratch.library.display().to_string(),
    }));

    let saved = scratch.operation(json!({
        "action": "save",
        "source": source(&scratch.library, "Movies/Holder.2024.mp4"),
        "destination": scratch.destination.display().to_string(),
    }));

    let landed = scratch.destination.join("Holder.2024.mp4");
    assert_eq!(saved["action"], "save");
    assert_eq!(saved["source"], source(&scratch.library, "Movies/Holder.2024.mp4"));
    assert_eq!(saved["destination"], landed.display().to_string());
    assert_eq!(saved["size"], 2048);
    assert_eq!(
        saved["digest"],
        digest_of(&media_bytes("HOLDER-ONE", 2048))
    );
    assert_eq!(
        saved["journal"].as_array().map_or(0, Vec::len),
        4,
        "the save reports the journal it wrote"
    );
    assert!(landed.is_file(), "the file landed on the destination");
    assert_eq!(
        read_bytes(&landed),
        media_bytes("HOLDER-ONE", 2048),
        "the destination holds the source bytes"
    );

    // The journal holds one record per step of the save, in order.
    let journal = scratch.journal_records();
    assert_eq!(journal.len(), 4, "planned, staged, verified, committed");
    let states: Vec<&str> = journal
        .iter()
        .map(|record| record["state"].as_str().unwrap())
        .collect();
    assert_eq!(states, ["planned", "staged", "verified", "committed"]);
    for record in &journal {
        assert_eq!(record["job"], journal[0]["job"], "one job, four records");
        assert_eq!(record["destination"], landed.display().to_string());
        assert_eq!(record["size"], 2048);
        assert_eq!(
            record["digest"],
            digest_of(&media_bytes("HOLDER-ONE", 2048))
        );
        assert!(record["at_ns"].as_u64().unwrap() > 0);
    }
    assert!(
        journal[1]["staging"]
            .as_str()
            .is_some_and(|path| path.starts_with(
                scratch.staging_dir().display().to_string().as_str()
            )),
        "the staged bytes sat inside the destination root"
    );
    let staging_name = Path::new(journal[1]["staging"].as_str().unwrap())
        .file_name()
        .expect("the staging file has a name")
        .to_string_lossy()
        .into_owned();
    assert!(
        !scratch.staging_dir().join(&staging_name).exists(),
        "the staging file is renamed into place, not left behind"
    );

    // Saving the identical bytes again is proved without copying.
    let again = scratch.operation(json!({
        "action": "save",
        "source": source(&scratch.library, "Movies/Holder.2024.mp4"),
        "destination": scratch.destination.display().to_string(),
    }));
    assert_eq!(again["digest"], saved["digest"]);
    assert_eq!(again["destination"], saved["destination"]);
    assert_eq!(
        scratch.journal_records().len(),
        4,
        "a proven save writes no new job"
    );

    // A foreign file of that name is refused rather than replaced.
    fs::write(&landed, media_bytes("SOMETHING-ELSE", 2048)).unwrap();
    let refused = scratch.operation_error(json!({
        "action": "save",
        "source": source(&scratch.library, "Movies/Holder.2024.mp4"),
        "destination": scratch.destination.display().to_string(),
    }));
    assert!(
        refused.contains("already holds a different file"),
        "the refusal names the held file: {refused}"
    );
    assert_eq!(
        read_bytes(&landed),
        media_bytes("SOMETHING-ELSE", 2048),
        "the refused save did not replace the held file"
    );

    // A destination that is not there is an error, never a folder created.
    let missing = scratch.data.join("no-such-destination");
    let refused = scratch.operation_error(json!({
        "action": "save",
        "source": source(&scratch.library, "Movies/Holder.2024.mp4"),
        "destination": missing.display().to_string(),
    }));
    assert!(
        refused.contains("destination folder is not present"),
        "the refusal names the missing folder: {refused}"
    );
    assert!(!missing.exists(), "the missing destination was not created");

    // The status action reports the journal the destination proved.
    let status = scratch.operation(json!({ "action": "status" }));
    assert_eq!(status["catalog_dir"], scratch.catalog_dir().display().to_string());
    assert_eq!(status["jobs"], 4);
    assert_eq!(status["job_states"]["committed"], 1);
    assert_eq!(status["journal"].as_array().map_or(0, Vec::len), 4);
    assert_eq!(
        status["journal"][3]["state"], "committed",
        "the last record states the committed save"
    );

    scratch.cleanup();
}

/// A save interrupted between two journal records is recovered: the staged
/// bytes are moved into place and the job is committed, a job that never
/// reached staging is offered for resume, a committed job whose file is
/// gone is reported lost, and a journal record torn in half by a power cut
/// is cut rather than trusted.
#[test]
fn recovery_resumes_an_interrupted_save_and_cuts_a_torn_journal_record() {
    let scratch = Scratch::new();
    let files = library_tree(&scratch.library);
    scratch.operation(json!({
        "action": "scan",
        "root": scratch.library.display().to_string(),
    }));

    // One complete save, so the journal starts from a proven state.
    scratch.operation(json!({
        "action": "save",
        "source": source(&scratch.library, "Movies/Holder.2024.mp4"),
        "destination": scratch.destination.display().to_string(),
    }));
    let committed = scratch.journal_records();
    assert_eq!(committed.len(), 4);
    let job = committed[0]["job"].as_str().expect("the job id").to_owned();

    // A job that was staged and then lost its process: the staged bytes
    // are on disk and the journal stops at the staged record.
    let interrupted_source = files
        .iter()
        .find(|(path, _)| path.ends_with("North.S01E02.mkv"))
        .expect("the episode is in the library");
    let interrupted_staging = scratch
        .staging_dir()
        .join("interrupted-1.part");
    fs::create_dir_all(scratch.staging_dir()).unwrap();
    fs::write(&interrupted_staging, &interrupted_source.1).unwrap();
    let interrupted_destination = scratch.destination.join("North.S01E02.mkv");
    scratch.append_journal(json!({
        "job": "interrupted-1",
        "source": source(&scratch.library, "Shows/North/Season 01/North.S01E02.mkv"),
        "staging": interrupted_staging.display().to_string(),
        "destination": interrupted_destination.display().to_string(),
        "size": interrupted_source.1.len(),
        "digest": digest_of(&interrupted_source.1),
        "state": "staged",
        "at_ns": 1_700_000_000_000_000_000u64,
        "note": null,
    }));

    // A job that was planned but never staged, and whose destination never
    // appeared: recovery can only offer to resume it.
    scratch.append_journal(json!({
        "job": "interrupted-2",
        "source": source(&scratch.library, "Movies/Dune.2021.mp4"),
        "staging": scratch
            .staging_dir()
            .join("interrupted-2.part")
            .display()
            .to_string(),
        "destination": scratch.destination.join("Dune.2021.mp4").display().to_string(),
        "size": 4096,
        "digest": digest_of(&files[0].1),
        "state": "planned",
        "at_ns": 1_700_000_000_100_000_000u64,
        "note": null,
    }));

    // A job the journal says committed, whose file is no longer there.
    scratch.append_journal(json!({
        "job": "interrupted-3",
        "source": source(&scratch.library, "Movies/Holder.2024.mp4"),
        "staging": scratch
            .staging_dir()
            .join("interrupted-3.part")
            .display()
            .to_string(),
        "destination": scratch.destination.join("Holder.2024.gone.mp4").display().to_string(),
        "size": 2048,
        "digest": digest_of(&files[2].1),
        "state": "committed",
        "at_ns": 1_700_000_000_200_000_000u64,
        "note": null,
    }));

    // A record the power cut in half: the last line holds no newline and
    // ends mid-token, so the product must cut it rather than trust it.
    let mut torn_record = json!({
        "job": "torn-1",
        "source": source(&scratch.library, "Movies/Holder.2024.mp4"),
        "staging": scratch
            .staging_dir()
            .join("torn-1.part")
            .display()
            .to_string(),
        "destination": scratch
            .destination
            .join("Holder.2024.torn.mp4")
            .display()
            .to_string(),
        "size": 2048u64,
        "digest": digest_of(&files[2].1),
        "state": "committed",
        "at_ns": 1_700_000_000_300_000_000u64,
        "note": null,
    })
    .to_string();
    torn_record.truncate(torn_record.len() - 14);
    assert!(
        !torn_record.ends_with('}'),
        "the torn record really stops mid-object"
    );
    {
        let mut file = fs::OpenOptions::new()
            .append(true)
            .open(scratch.journal_path())
            .unwrap();
        file.write_all(torn_record.as_bytes()).unwrap();
    }
    let torn = fs::read_to_string(scratch.journal_path()).unwrap();
    assert!(
        !torn.ends_with('\n'),
        "the journal really ends mid-record"
    );

    let recovered = scratch.operation(json!({ "action": "recover" }));
    let jobs = recovered["jobs"].as_array().expect("the recovery report");
    assert_eq!(
        recovered["catalog_dir"],
        scratch.catalog_dir().display().to_string()
    );

    let action_of = |wanted: &str| {
        jobs.iter()
            .find(|row| row["job"].as_str() == Some(wanted))
            .unwrap_or_else(|| panic!("the recovery report names {wanted}"))["action"]
            .as_str()
            .unwrap_or_else(|| panic!("the report states an action for {wanted}"))
            .to_owned()
    };
    assert_eq!(action_of("interrupted-1"), "Committed");
    assert_eq!(action_of("interrupted-2"), "Resume");
    assert_eq!(action_of("interrupted-3"), "Lost");
    assert!(
        jobs.iter()
            .all(|row| row["job"].as_str() != Some("torn-1")),
        "the torn record was cut before recovery ran"
    );

    // The staged bytes were moved into place and proved.
    assert!(
        interrupted_destination.is_file(),
        "the interrupted save reached the destination"
    );
    assert_eq!(
        read_bytes(&interrupted_destination),
        interrupted_source.1,
        "the recovered file holds the source bytes"
    );
    assert!(
        !interrupted_staging.exists(),
        "the staging file was renamed, not left behind"
    );

    // The torn record is gone from the journal and the recovered job is
    // committed in its place.
    let journal = scratch.journal_records();
    assert!(
        journal.iter().all(|record| record["job"] != "torn-1"),
        "the torn record was cut from the journal"
    );
    assert_eq!(
        journal
            .iter()
            .filter(|record| record["job"] == "interrupted-1")
            .filter(|record| record["state"] == "committed")
            .count(),
        1,
        "the interrupted job was committed by recovery"
    );
    assert_eq!(
        journal
            .iter()
            .filter(|record| record["job"] == "interrupted-2")
            .count(),
        1,
        "a job offered for resume keeps its one planned record"
    );
    assert_eq!(
        journal
            .iter()
            .filter(|record| record["job"] == "interrupted-2")
            .all(|record| record["state"] == "planned"),
        true
    );

    // The status report counts the journal records the recovery left: the
    // complete save, the interrupted job the recovery committed, the job
    // offered for resume and the job the destination no longer holds.
    let status = scratch.operation(json!({ "action": "status" }));
    let states = status["job_states"].as_object().expect("the job states");
    assert_eq!(status["jobs"], 8);
    assert_eq!(states.get("committed").and_then(Value::as_u64), Some(3u64));
    assert_eq!(states.get("planned").and_then(Value::as_u64), Some(2u64));
    assert_eq!(states.get("staged").and_then(Value::as_u64), Some(2u64));
    assert_eq!(states.get("verified").and_then(Value::as_u64), Some(1u64));
    assert!(
        states.get("lost").is_none(),
        "a lost job is reported by the recovery, not written into the journal"
    );
    assert_eq!(job, journal[0]["job"], "the first job is untouched");

    scratch.cleanup();
}

/// The served request surface carries the same operation, the same
/// catalog and the same journal as the command line.
#[test]
fn the_served_request_surface_carries_the_same_catalog_as_the_command_line() {
    let scratch = Scratch::new();
    let files = library_tree(&scratch.library);
    let mut server = LiveServer::start(&scratch.data);

    let listed = server.request("tools/list", json!({}));
    let tools = listed["result"]["tools"].as_array().expect("the tool list");
    let lib_tool = tools
        .iter()
        .find(|tool| tool["name"].as_str() == Some(OPERATION))
        .expect("the operation is registered on the served surface");
    assert_eq!(
        lib_tool["inputSchema"]["additionalProperties"],
        json!(false),
        "library_catalog schema enforces strict fields"
    );
    for prop in [
        "input",
        "action",
        "root",
        "source",
        "destination",
        "file_name",
        "directory",
        "digest",
    ] {
        assert!(
            lib_tool["inputSchema"]["properties"].get(prop).is_some(),
            "library_catalog MCP schema missing property {prop}: {lib_tool}"
        );
    }

    let scanned = server.call(OPERATION, json!({
        "action": "scan",
        "root": scratch.library.display().to_string(),
    }));
    assert_eq!(scanned["scan"]["added"], 7);
    assert_eq!(scanned["catalog"]["entries"], 7);
    assert_eq!(
        scanned["duplicates"]["exact"]
            .as_array()
            .map_or(0, Vec::len),
        2
    );

    let saved = server.call(OPERATION, json!({
        "action": "save",
        "source": source(&scratch.library, "Shows/North/Season 01/North.S01E01.mkv"),
        "destination": scratch.destination.display().to_string(),
    }));
    let landed = scratch.destination.join("North.S01E01.mkv");
    assert!(landed.is_file(), "the served save landed");
    assert_eq!(
        read_bytes(&landed),
        files
            .iter()
            .find(|(path, _)| path.ends_with("North.S01E01.mkv"))
            .map(|(_, bytes)| bytes.clone())
            .expect("the episode is in the library")
    );
    assert_eq!(saved["digest"], digest_of(&media_bytes("NORTH-E01", 3072)));

    // The command line reads the very same catalog and journal the server
    // wrote, in the very same folder.
    let status = scratch.operation(json!({ "action": "status" }));
    assert_eq!(status["jobs"], 4);
    assert_eq!(status["job_states"]["committed"], 1);
    assert_eq!(status["catalog"]["entries"], 7);

    let recovered = scratch.operation(json!({ "action": "recover" }));
    let jobs = recovered["jobs"].as_array().expect("the recovery report");
    assert_eq!(jobs.len(), 1, "the server left exactly one job");
    assert_eq!(jobs[0]["action"], "Confirmed");
    assert_eq!(jobs[0]["job"], scratch.journal_records()[0]["job"]);

    server.stop();
    scratch.cleanup();
}

/// The scan takes the digest field on every surface and honours it: the
/// saved default asks for a digest of every file, and a scan that switches
/// the digest off takes none, which only holds when the request-level field
/// reaches the module instead of being refused by the engine's allowlist.
#[test]
fn the_scan_digest_field_is_accepted_and_honoured_on_every_surface() {
    let scratch = Scratch::new();
    library_tree(&scratch.library);
    let mut server = LiveServer::start(&scratch.data);

    let scanned = server.call(OPERATION, json!({
        "action": "scan",
        "root": scratch.library.display().to_string(),
        "digest": false,
    }));
    assert_eq!(scanned["scan"]["added"], 7);
    assert_eq!(scanned["scan"]["digests_taken"], 0, "the served scan honoured digest:false over the saved default");

    // The command line reaches the same module through the same allowlist.
    let again = scratch.operation(json!({
        "action": "scan",
        "root": scratch.library.display().to_string(),
        "digest": false,
    }));
    assert_eq!(again["scan"]["added"], 0);
    assert_eq!(again["scan"]["digests_taken"], 0, "the command line scan honoured digest:false");

    // Explicit null inherits the saved default (digest_content = true) on every surface.
    let cli_null = scratch.operation(json!({
        "action": "scan",
        "root": scratch.library.display().to_string(),
        "digest": null,
    }));
    assert_eq!(cli_null["scan"]["digests_taken"], 7, "CLI scan with digest:null inherits saved default");

    // Non-boolean, non-null digest values must be rejected identically on CLI,
    // direct MCP, MCP object envelope, and MCP JSON-string envelope (P1-4 parity).
    for bad_digest in [
        json!("false"),
        json!("true"),
        json!(0),
        json!(1),
        json!([]),
        json!({}),
    ] {
        let payload = json!({
            "action": "scan",
            "root": scratch.library.display().to_string(),
            "digest": bad_digest,
        });
        let cli_err = scratch.operation_error(payload.clone());
        assert!(
            cli_err.to_ascii_lowercase().contains("digest"),
            "CLI must reject non-boolean digest {bad_digest}: {cli_err}"
        );
        server.call_error(OPERATION, payload.clone());
        server.call_error(OPERATION, json!({"input": payload.clone()}));
        server.call_error(OPERATION, json!({"input": payload.to_string()}));
    }

    // `digest` is only allowed on `scan`, never on report/status/recover/save.
    for non_scan in ["report", "status", "recover"] {
        let payload = json!({"action": non_scan, "digest": false});
        scratch.operation_error(payload.clone());
        server.call_error(OPERATION, payload.clone());
        server.call_error(OPERATION, json!({"input": payload}));
    }

    // Scoped-failure isolation: valid status and scan still succeed immediately after refusals.
    let status = server.call_direct(OPERATION, json!({"action": "status"}));
    assert_eq!(status["catalog"]["entries"], 7);
    let cli_status = scratch.operation(json!({"action": "status"}));
    assert_eq!(cli_status["catalog"]["entries"], 7);

    server.stop();
    scratch.cleanup();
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
        let mut command = Command::new(env!("CARGO_BIN_EXE_disc-library"));
        command
            .env_clear()
            .env("DISC_LIBRARY_DATA", data)
            .env("HOME", data)
            .arg("--serve")
            .arg(port.to_string())
            .current_dir(data)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());
        #[cfg(windows)]
        {
            for key in ["SYSTEMROOT", "WINDIR", "PATH", "TEMP", "TMP"] {
                if let Some(val) = std::env::var_os(key) {
                    command.env(key, val);
                }
            }
            command.env("USERPROFILE", data);
        }
        let mut child = command.spawn().expect("the served process starts");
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
        stream.set_read_timeout(Some(Duration::from_secs(30))).unwrap();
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
        let response = self.request(
            "tools/call",
            json!({"name": tool, "arguments": arguments}),
        );
        assert!(
            response["result"]["isError"] != true,
            "the direct served call was refused: {response}"
        );
        response["result"]["structuredContent"].clone()
    }

    fn call_error(&self, tool: &str, arguments: Value) -> Value {
        let response = self.request(
            "tools/call",
            json!({"name": tool, "arguments": arguments}),
        );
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

impl Drop for LiveServer {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

fn free_port() -> u16 {
    let listener = TcpListener::bind("127.0.0.1:0").expect("a port is reserved");
    let port = listener.local_addr().expect("the port is known").port();
    drop(listener);
    port
}

/// The scratch folder survives until the test finishes, so a panic leaves
/// the evidence behind for reading.
impl Drop for Scratch {
    fn drop(&mut self) {
        if std::env::var_os("KEEP_LIBRARY_CATALOG_E2E").is_none() {
            self.cleanup();
        }
    }
}

/// The scratch folder is created inside the system temporary directory and
/// removed by its own drop, so no test leaves a folder behind.
#[test]
fn the_scratch_folder_holds_a_real_catalog_directory() {
    let scratch = Scratch::new();
    assert!(scratch.data.is_dir());
    assert!(scratch.library.is_dir());
    assert!(scratch.destination.is_dir());
    let settings: Value =
        serde_json::from_str(&fs::read_to_string(scratch.data.join("studio.json")).unwrap())
            .expect("the settings parse");
    assert_eq!(
        settings["overrides"]["library.catalog_dir"],
        scratch.catalog_dir().display().to_string()
    );
    assert_eq!(settings["overrides"]["library.digest_content"], true);
    let _ = SystemTime::now().duration_since(UNIX_EPOCH);
    scratch.cleanup();
}

/// Strict schema validation, wrong-type directory rejection, non-mutating
/// read-only status/report, mid-file journal corruption preservation, and
/// missing-file markers in report work end-to-end across CLI and --serve MCP.
#[test]
fn strict_fields_readonly_dirs_midfile_corruption_and_missing_file_report_e2e() {
    let scratch = Scratch::new();
    library_tree(&scratch.library);

    // 1. Read-only status/report must NOT create missing directories on disk.
    let absent_dir = scratch.data.join("never-created-dir");
    assert!(!scratch.catalog_dir().exists());
    assert!(!absent_dir.exists());
    let st = scratch.operation(json!({"action": "status"}));
    assert_eq!(st["catalog"]["entries"], 0);
    assert!(!scratch.catalog_dir().exists(), "CLI status created default catalog_dir");
    let rep = scratch.operation(json!({
        "action": "report",
        "directory": absent_dir.display().to_string(),
    }));
    assert_eq!(rep["catalog"]["entries"], 0);
    assert!(!absent_dir.exists(), "CLI report created explicit absent directory");

    // 2. Strict JSON field allowlist and wrong-type directory fail on CLI (rc != 0).
    for bad in [
        json!({"action": "status", "bogus_field": 1}),
        json!({"action": "status", "root": scratch.library.display().to_string()}),
        json!({"action": "scan", "root": scratch.library.display().to_string(), "source": source(&scratch.library, "Movies/Holder.2024.mp4")}),
        json!({"action": "status", "directory": 7}),
        json!({"action": "report", "directory": ["/x"]}),
    ] {
        let err = scratch.operation_error(bad.clone());
        assert!(!err.trim().is_empty(), "expected error text for {bad}");
    }
    assert!(!scratch.catalog_dir().exists());

    // 3. Scan, delete Holder.2024.mp4 (its only file), rescan, and verify report marks it missing.
    scratch.operation(json!({
        "action": "scan",
        "root": scratch.library.display().to_string(),
    }));
    let holder_path = scratch.library.join("Movies/Holder.2024.mp4");
    fs::remove_file(&holder_path).unwrap();
    let rescan = scratch.operation(json!({
        "action": "scan",
        "root": scratch.library.display().to_string(),
    }));
    assert_eq!(rescan["scan"]["removed"], 1);
    let rep = scratch.operation(json!({"action": "report"}));
    assert_eq!(rep["catalog"]["missing"], 1);
    let holder_title = title(&rep, "Holder 2024");
    assert_eq!(holder_title["missing"], true, "deleted title must be marked missing: {holder_title}");
    assert_eq!(holder_title["present"], false);
    assert_eq!(holder_title["status"], "missing");
    assert_eq!(holder_title["files"].as_array().unwrap().len(), 0);
    assert_eq!(holder_title["missing_files"].as_array().unwrap().len(), 1);

    // 4. Mid-file journal corruption preserves trailing committed records on status and recover.
    let first_save = scratch.operation(json!({
        "action": "save",
        "source": source(&scratch.library, "Movies/Dune.2021.mp4"),
        "destination": scratch.destination.display().to_string(),
    }));
    let trailing_dest = scratch.destination.join("North.S01E02.mkv");
    let trailing_bytes = fs::read(scratch.library.join("Shows/North/Season 01/North.S01E02.mkv")).unwrap();
    fs::write(&trailing_dest, &trailing_bytes).unwrap();
    {
        let mut f = fs::OpenOptions::new()
            .append(true)
            .open(scratch.journal_path())
            .unwrap();
        f.write_all(b"MID_FILE_GARBAGE_CORRUPT_LINE\n").unwrap();
    }
    scratch.append_journal(json!({
        "job": "trailing-committed-job",
        "source": source(&scratch.library, "Shows/North/Season 01/North.S01E02.mkv"),
        "staging": scratch.staging_dir().join("trailing-committed-job.part").display().to_string(),
        "destination": trailing_dest.display().to_string(),
        "size": trailing_bytes.len(),
        "digest": digest_of(&trailing_bytes),
        "state": "committed",
        "at_ns": 1_700_000_000_500_000_000u64,
        "note": null,
    }));
    let st_corrupt = scratch.operation(json!({"action": "status"}));
    assert_eq!(st_corrupt["journal_integrity"]["state"], "mid_file_corruption");
    assert_eq!(st_corrupt["jobs"], 5, "all 4 + 1 trailing valid records preserved");
    let rec = scratch.operation(json!({"action": "recover"}));
    assert_eq!(rec["journal_integrity"]["state"], "quarantined");
    let jobs = rec["jobs"].as_array().unwrap();
    assert!(
        jobs.iter().any(|j| j["job"] == "trailing-committed-job" && j["action"] == "Confirmed"),
        "trailing committed job must not be truncated: {rec}"
    );
    assert!(
        scratch.catalog_dir().join("journal.quarantine.jsonl").is_file(),
        "corrupt line quarantined"
    );
    assert_eq!(first_save["action"], "save");

    // 5. MCP parity: direct save with source, strict field rejections, wrong-type directory,
    // non-creating read-only report, and missing-file marker.
    let mut server = LiveServer::start(&scratch.data);
    let direct_saved = server.call_direct(
        OPERATION,
        json!({
            "action": "save",
            "source": source(&scratch.library, "Shows/North/Season 02/North.S02E01.mkv"),
            "destination": scratch.destination.display().to_string(),
        }),
    );
    assert_eq!(direct_saved["action"], "save");
    assert!(scratch.destination.join("North.S02E01.mkv").is_file());

    let mcp_absent = scratch.data.join("mcp-never-created");
    let mcp_rep = server.call_direct(
        OPERATION,
        json!({"action": "report", "directory": mcp_absent.display().to_string()}),
    );
    assert_eq!(mcp_rep["catalog"]["entries"], 0);
    assert!(!mcp_absent.exists(), "MCP report created missing directory");

    let mcp_real_rep = server.call_direct(OPERATION, json!({"action": "report"}));
    let mcp_holder = title(&mcp_real_rep, "Holder 2024");
    assert_eq!(mcp_holder["missing"], true);
    assert_eq!(mcp_holder["present"], false);

    // Direct and wrapped invalid arguments must both return MCP isError: true.
    for bad in [
        json!({"action": "status", "bogus_field": 1}),
        json!({"action": "status", "root": scratch.library.display().to_string()}),
        json!({"action": "scan", "root": scratch.library.display().to_string(), "source": source(&scratch.library, "Movies/Dune.2021.mp4")}),
        json!({"action": "status", "directory": 7}),
        json!({"action": "report", "directory": ["/x"]}),
        json!({"input": {"action": "status", "bogus_field": 1}}),
        json!({"input": {"action": "status", "directory": 7}}),
        json!({"input": {"action": "scan", "root": scratch.library.display().to_string(), "source": "/tmp/x"}}),
    ] {
        server.call_error(OPERATION, bad);
    }

    server.stop();
    scratch.cleanup();
}

/// Explicit `directory: null`, `""`, and whitespace-only `"   "` must be
/// refused across CLI and all three MCP call forms (direct arguments,
/// `input` object, and `input` text), while omitting `directory` still
/// resolves to the configured catalog.
#[test]
fn explicit_null_empty_and_whitespace_directory_are_refused_across_cli_and_mcp() {
    let scratch = Scratch::new();
    library_tree(&scratch.library);

    // Populate the configured default catalog so any silent fallback would
    // observe 7 entries instead of failing.
    let scanned = scratch.operation(json!({
        "action": "scan",
        "root": scratch.library.display().to_string(),
    }));
    assert_eq!(scanned["catalog"]["entries"], 7);

    // Omitted `directory` still uses the configured default catalog on CLI.
    let cli_omitted = scratch.operation(json!({"action": "status"}));
    assert_eq!(cli_omitted["catalog"]["entries"], 7);
    assert_eq!(
        cli_omitted["catalog_dir"],
        scratch.catalog_dir().display().to_string()
    );

    // Explicit null, empty, and whitespace-only `directory` must fail on CLI.
    for bad_dir in [json!(null), json!(""), json!("   "), json!(" \t\n ")] {
        for payload in [
            json!({"action": "status", "directory": bad_dir}),
            json!({"action": "report", "directory": bad_dir}),
            json!({"action": "recover", "directory": bad_dir}),
            json!({
                "action": "scan",
                "root": scratch.library.display().to_string(),
                "directory": bad_dir,
            }),
            json!({
                "action": "save",
                "source": source(&scratch.library, "Movies/Dune.2021.mp4"),
                "destination": scratch.destination.display().to_string(),
                "directory": bad_dir,
            }),
        ] {
            let err = scratch.operation_error(payload.clone());
            assert!(
                !err.trim().is_empty(),
                "CLI must refuse explicit invalid directory in {payload}"
            );
        }
    }

    let mut server = LiveServer::start(&scratch.data);

    // Omitted `directory` succeeds across all three MCP forms.
    let mcp_direct_ok = server.call_direct(OPERATION, json!({"action": "status"}));
    assert_eq!(mcp_direct_ok["catalog"]["entries"], 7);
    let mcp_obj_ok = server.call(OPERATION, json!({"action": "status"}));
    assert_eq!(mcp_obj_ok["catalog"]["entries"], 7);
    let mcp_txt_ok = server.call_direct(
        OPERATION,
        json!({"input": json!({"action": "status"}).to_string()}),
    );
    assert_eq!(mcp_txt_ok["catalog"]["entries"], 7);

    // Explicit null, empty, and whitespace-only `directory` must return
    // `isError: true` across MCP direct arguments, `input` object, and `input` text.
    for bad_dir in [json!(null), json!(""), json!("   ")] {
        for action_payload in [
            json!({"action": "status", "directory": bad_dir}),
            json!({"action": "report", "directory": bad_dir}),
            json!({"action": "recover", "directory": bad_dir}),
            json!({
                "action": "scan",
                "root": scratch.library.display().to_string(),
                "directory": bad_dir,
            }),
            json!({
                "action": "save",
                "source": source(&scratch.library, "Movies/Dune.2021.mp4"),
                "destination": scratch.destination.display().to_string(),
                "directory": bad_dir,
            }),
        ] {
            // 1. Direct arguments
            server.call_error(OPERATION, action_payload.clone());
            // 2. Wrapped `input` object
            server.call_error(OPERATION, json!({"input": action_payload}));
            // 3. Wrapped `input` text
            server.call_error(OPERATION, json!({"input": action_payload.to_string()}));
        }
    }

    server.stop();
    scratch.cleanup();
}

/// MCP `settings_set` runs the exact same `operation_defaults` validation as
/// CLI `--settings-set`, refusing invalid `library_catalog` defaults with
/// `isError: true` and leaving `studio.json` untouched on disk.
#[test]
fn mcp_settings_set_validates_library_catalog_operation_defaults_without_poisoning_studio_json() {
    let scratch = Scratch::new();
    library_tree(&scratch.library);
    scratch.operation(json!({
        "action": "scan",
        "root": scratch.library.display().to_string(),
    }));

    let studio_path = scratch.data.join("studio.json");
    let initial_bytes = read_bytes(&studio_path);

    let invalid_defaults = [
        r#"{"root":"/x"}"#,
        r#"{"action":"status"}"#,
        r#"{"source":"/x"}"#,
        r#"{"destination":"/x"}"#,
        r#"{"file_name":"a.mp4"}"#,
        r#"{"bogus":1}"#,
        r#"{"directory":123}"#,
        r#"{"directory":null}"#,
        r#"{"directory":""}"#,
        r#"{"directory":"   "}"#,
        "not-json",
    ];

    // CLI `--settings-set` refuses every invalid saved default and leaves studio.json intact.
    for bad in invalid_defaults {
        let out = scratch
            .command()
            .arg("--settings-set")
            .arg(format!("library_catalog={bad}"))
            .output()
            .expect("CLI --settings-set runs");
        assert!(
            !out.status.success(),
            "CLI --settings-set should refuse library_catalog={bad}"
        );
        assert_eq!(
            read_bytes(&studio_path),
            initial_bytes,
            "CLI --settings-set mutated studio.json on rejected library_catalog={bad}"
        );
    }

    let mut server = LiveServer::start(&scratch.data);
    let before_mcp_bytes = read_bytes(&studio_path);
    assert_eq!(before_mcp_bytes, initial_bytes);

    // MCP `settings_set` refuses every invalid `library_catalog` default (and
    // invalid `network_delivery` default) with `isError: true` and writes nothing.
    for bad in invalid_defaults {
        server.call_error(
            "settings_set",
            json!({
                "key": "library_catalog",
                "value": bad,
            }),
        );
        assert_eq!(
            read_bytes(&studio_path),
            before_mcp_bytes,
            "MCP settings_set poisoned studio.json for library_catalog={bad}"
        );
    }
    server.call_error(
        "settings_set",
        json!({
            "key": "network_delivery",
            "value": r#"{"bogus":1}"#,
        }),
    );
    assert_eq!(
        read_bytes(&studio_path),
        before_mcp_bytes,
        "MCP settings_set poisoned studio.json for network_delivery"
    );

    // Both CLI and MCP `library_catalog` remain completely usable afterward.
    let cli_status = scratch.operation(json!({"action": "status"}));
    assert_eq!(cli_status["catalog"]["entries"], 7);
    let mcp_status = server.call_direct(OPERATION, json!({"action": "status"}));
    assert_eq!(mcp_status["catalog"]["entries"], 7);

    // A valid `library_catalog` default saved via MCP `settings_set` persists
    // cleanly, directs omitted-directory calls to that folder, and still does
    // not mask explicit null/empty/whitespace `directory` refusals.
    let alt_dir = scratch.data.join("alt-catalog");
    let valid_default = json!({"directory": alt_dir.display().to_string()}).to_string();
    let set_ok = server.call_direct(
        "settings_set",
        json!({
            "key": "library_catalog",
            "value": valid_default,
        }),
    );
    assert_eq!(set_ok["key"], "library_catalog");

    let alt_cli = scratch.operation(json!({"action": "status"}));
    assert_eq!(alt_cli["catalog_dir"], alt_dir.display().to_string());
    assert_eq!(alt_cli["catalog"]["entries"], 0);
    assert!(!alt_dir.exists(), "read-only status must not create alt-catalog");

    let alt_mcp = server.call_direct(OPERATION, json!({"action": "status"}));
    assert_eq!(alt_mcp["catalog_dir"], alt_dir.display().to_string());

    for bad_dir in [json!(null), json!(""), json!("   ")] {
        scratch.operation_error(json!({"action": "status", "directory": bad_dir}));
        server.call_error(OPERATION, json!({"action": "status", "directory": bad_dir}));
        server.call_error(OPERATION, json!({"input": {"action": "status", "directory": bad_dir}}));
        server.call_error(
            OPERATION,
            json!({"input": json!({"action": "status", "directory": bad_dir}).to_string()}),
        );
    }

    server.stop();
    scratch.cleanup();
}
