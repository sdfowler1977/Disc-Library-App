//! Moved-media recovery end-to-end tests.
//!
//! Every test drives the real `disc-library` binary against an isolated
//! `DISC_LIBRARY_DATA` home, with a real MPEG-2 clip as the tracked media.
//! Nothing is stubbed: the batch queue, the movie queue and the recovery
//! ledger are the product's own persisted state, and the scan, relink, skip
//! and remove paths are the product's own command line.

use disc_library::media_pipeline::mpeg2::{
    generate_mpeg2_clip, Mpeg2ClipSpec, VideoAspect,
};
use serde_json::{json, Value};
use std::{
    fs,
    path::{Path, PathBuf},
    process::{Command, Output},
    time::{SystemTime, UNIX_EPOCH},
};

fn binary() -> &'static str {
    env!("CARGO_BIN_EXE_disc-library")
}

/// A working folder that belongs to this test alone, inside the lane's own
/// bloat scratch tree so it never touches the shared temp directory.
fn work_dir(tag: &str) -> PathBuf {
    let stamp = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let work = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("bloat/tmp")
        .join(format!("moved-media-{tag}-{}-{stamp}", std::process::id()));
    fs::create_dir_all(&work).unwrap();
    work
}

/// A real MPEG-2 clip written to `path`. `frames` changes the byte size, so
/// two clips with different frame counts have different content identities.
fn clip(path: &Path, frames: u32) {
    let bytes = generate_mpeg2_clip(&Mpeg2ClipSpec {
        width: 320,
        height: 240,
        aspect: VideoAspect::Ratio4x3,
        frame_count: frames,
        telecined: false,
        letterboxed: false,
        luma_level: 100,
    });
    fs::write(path, bytes).unwrap();
}

/// The isolated data home for a run, plus the configured library folder that
/// recovery searches. The library folder is written as the config `dest` row
/// so the recovery policy picks it up exactly as a real installation would.
struct Env {
    work: PathBuf,
    data: PathBuf,
    library: PathBuf,
}

impl Env {
    fn new(tag: &str) -> Self {
        let work = work_dir(tag);
        let data = work.join("data");
        let library = work.join("library");
        fs::create_dir_all(&data).unwrap();
        fs::create_dir_all(&library).unwrap();
        // Config::load reads the settings file line by line; the first row is
        // the destination, which the recovery policy treats as a search root.
        fs::write(data.join("settings"), format!("{}\n", library.display())).unwrap();
        Self {
            work,
            data,
            library,
        }
    }

    fn cli(&self, args: &[&str]) -> Output {
        Command::new(binary())
            .env("DISC_LIBRARY_DATA", &self.data)
            .args(args)
            .output()
            .unwrap()
    }

    /// Run a command that must succeed and answer with JSON.
    fn ok(&self, args: &[&str]) -> Value {
        let out = self.cli(args);
        assert!(
            out.status.success(),
            "{} failed: {}",
            args.join(" "),
            String::from_utf8_lossy(&out.stderr)
        );
        serde_json::from_slice(&out.stdout).unwrap_or_else(|error| {
            panic!(
                "{} answered with unreadable JSON: {error}: {}",
                args.join(" "),
                String::from_utf8_lossy(&out.stdout)
            )
        })
    }

    /// Run a command that must fail, and return its error text.
    fn fail(&self, args: &[&str]) -> String {
        let out = self.cli(args);
        assert!(
            !out.status.success(),
            "{} unexpectedly succeeded: {}",
            args.join(" "),
            String::from_utf8_lossy(&out.stdout)
        );
        let mut text = String::from_utf8_lossy(&out.stderr).into_owned();
        if text.trim().is_empty() {
            text = String::from_utf8_lossy(&out.stdout).into_owned();
        }
        text
    }

    fn scan(&self) -> Value {
        self.ok(&["--moved-media-scan"])
    }

    fn status(&self) -> Value {
        self.ok(&["--moved-media-status"])
    }

    /// The stored record for one id, read straight from the ledger so the
    /// assertion never trusts a transient command result. The ledger is a
    /// flat `{id: record}` map, exactly as RecoveryStore::save writes it.
    fn record(&self, id: &str) -> Value {
        let ledger: Value =
            serde_json::from_str(&fs::read_to_string(self.data.join("moved-media.json")).unwrap())
                .unwrap();
        ledger
            .as_object()
            .and_then(|records| records.get(id))
            .cloned()
            .unwrap_or_else(|| panic!("no ledger record {id:?}: {ledger}"))
    }

    fn batch_queue(&self) -> Value {
        serde_json::from_str(&fs::read_to_string(self.data.join("batch-queue.json")).unwrap())
            .unwrap()
    }

    fn job_file(&self, id: &str) -> String {
        fs::read_to_string(self.data.join("cache").join(id).join("job")).unwrap()
    }
}

/// Write a batch-queue checkpoint holding one file-origin item per entry.
fn write_batch_queue(env: &Env, items: &[(&str, &str, &Path, i32)]) {
    let rows: Vec<Value> = items
        .iter()
        .enumerate()
        .map(|(index, (id, title, source, priority))| {
            json!({
                "id": id,
                "title": title,
                "origin": {"kind": "file", "path": source.display().to_string()},
                "priority": priority,
                "phase": "queued",
                "attempts": 0,
                "retry_after_ms": null,
                "last_error": "",
                "note": "",
                "progress": 0.0,
                "resident_bytes": 67_108_864u64,
                "resource_mode": null,
                "work_bytes": null,
                "enqueued_ms": 1_700_000_000_000u64 + index as u64,
                "active_since_ms": null,
                "finished_ms": null,
                "completed_ms": null,
            })
        })
        .collect();
    let queue = json!({
        "paused": false,
        "next_id": items.len() as u64 + 1,
        "telemetry": {
            "completed": 0,
            "failed": 0,
            "completed_work_bytes": 0,
            "total_completed_ms": 0,
            "duration_ema_ms": 0.0,
            "first_started_ms": null,
            "last_finished_ms": null,
        },
        "ejects": [],
        "items": rows,
    });
    fs::write(env.data.join("batch-queue.json"), queue.to_string()).unwrap();
}

/// Write one movie-queue job cache folder. The job file is the product's own
/// line-based checkpoint; the source is the third row.
fn write_movie_job(env: &Env, id: &str, name: &str, source: &Path) {
    let dir = env.data.join("cache").join(id);
    fs::create_dir_all(&dir).unwrap();
    let lines = [
        name.to_owned(),               // name
        String::new(),                 // label
        source.display().to_string(),  // source
        String::new(),                 // ready
        String::new(),                 // saved
        "Queued".to_owned(),           // phase
        String::new(),                 // note
        "0".to_owned(),                // expected
        String::new(),                 // remote_id
        "0".to_owned(),                // pick
        String::new(),                 // disc key
        String::new(),                 // disc kind
        String::new(),                 // donor
    ];
    fs::write(dir.join("job"), lines.join("\n")).unwrap();
}

/// A batch item whose saved source is moved into the library folder keeps its
/// queue position and priority, is found by content, and relinks cleanly.
#[test]
fn batch_moved_source_recovers_end_to_end() {
    let env = Env::new("batch");
    let incoming = env.work.join("incoming");
    fs::create_dir_all(&incoming).unwrap();
    let original = incoming.join("feature.mp4");
    clip(&original, 8);

    write_batch_queue(&env, &[("1700000000001-1", "Feature", &original, 7)]);

    // First scan: the source is present and its identity is recorded.
    let report = env.scan();
    assert_eq!(report["scanned"], 1, "scan report: {report}");
    assert_eq!(report["present"], 1, "scan report: {report}");
    assert_eq!(report["missing"], 0, "scan report: {report}");
    assert_eq!(env.record("batch:1700000000001-1")["state"], "present");

    // The saved source is moved into the configured library folder.
    let moved_folder = env.library.join("movies");
    fs::create_dir_all(&moved_folder).unwrap();
    let moved = moved_folder.join("feature.mp4");
    fs::rename(&original, &moved).unwrap();
    assert!(!original.exists());

    // Second scan: the item is missing and the moved copy is a candidate.
    let report = env.scan();
    assert_eq!(report["missing"], 1, "scan report: {report}");
    let record = env.record("batch:1700000000001-1");
    assert_eq!(record["state"], "missing", "record: {record}");
    let matches = record["matches"].as_array().expect("matches array");
    assert!(
        matches.iter().any(|m| {
            m["path"]
                .as_str()
                .is_some_and(|p| Path::new(p).canonicalize().ok().as_ref() == Some(&moved.canonicalize().unwrap()))
                && m["grade"] == "identical"
        }),
        "the moved copy must be an identical candidate: {record}"
    );

    // Relink to the moved copy. The queue keeps its position and priority.
    let linked = env.ok(&[
        "--moved-media-relink",
        "batch:1700000000001-1",
        moved.to_str().unwrap(),
    ]);
    assert_eq!(linked["state"], "linked", "relink: {linked}");
    assert_eq!(env.record("batch:1700000000001-1")["state"], "linked");

    let queue = env.batch_queue();
    let item = queue["items"]
        .as_array()
        .unwrap()
        .iter()
        .find(|i| i["id"] == "1700000000001-1")
        .expect("the batch item survives the relink");
    let origin_path = item["origin"]["path"].as_str().unwrap();
    assert_eq!(
        Path::new(origin_path).canonicalize().ok(),
        Some(moved.canonicalize().unwrap()),
        "the queue origin must point at the moved copy"
    );
    assert_eq!(item["priority"], 7, "the queue priority must be preserved");
    assert_eq!(item["phase"], "queued", "the item stays queued");

    // A third scan sees the relinked source; the item keeps its Linked state
    // because its recorded resolution points at the current source.
    let report = env.scan();
    assert_eq!(report["linked"], 1, "scan report: {report}");
    assert_eq!(env.record("batch:1700000000001-1")["state"], "linked");
}

/// A queued movie job whose source is moved recovers the same way, and the
/// job cache file is updated in place.
#[test]
fn movie_job_moved_source_recovers_end_to_end() {
    let env = Env::new("movie");
    let incoming = env.work.join("incoming");
    fs::create_dir_all(&incoming).unwrap();
    let original = incoming.join("scene.mp4");
    clip(&original, 12);

    write_movie_job(&env, "1700000000002-1", "Scene", &original);

    let report = env.scan();
    assert_eq!(report["scanned"], 1, "scan report: {report}");
    assert_eq!(report["present"], 1, "scan report: {report}");
    assert_eq!(env.record("movie:1700000000002-1")["state"], "present");

    // Move the source into the library folder.
    let moved = env.library.join("scene.mp4");
    fs::rename(&original, &moved).unwrap();

    let report = env.scan();
    assert_eq!(report["missing"], 1, "scan report: {report}");
    assert_eq!(env.record("movie:1700000000002-1")["state"], "missing");

    // Relink; the job cache file's source row is rewritten.
    let linked = env.ok(&[
        "--moved-media-relink",
        "movie:1700000000002-1",
        moved.to_str().unwrap(),
    ]);
    assert_eq!(linked["state"], "linked", "relink: {linked}");

    let job = env.job_file("1700000000002-1");
    let source_row = job.lines().nth(2).unwrap();
    assert_eq!(
        Path::new(source_row).canonicalize().ok(),
        Some(moved.canonicalize().unwrap()),
        "the job source must point at the moved copy: {job}"
    );
}

/// A relink that cannot be honoured fails on its own item and leaves every
/// other item untouched. Forcing relinks different content anyway.
#[test]
fn relink_failures_stay_scoped_to_the_item() {
    let env = Env::new("scoped");
    let incoming = env.work.join("incoming");
    fs::create_dir_all(&incoming).unwrap();
    let first = incoming.join("one.mp4");
    let second = incoming.join("two.mp4");
    clip(&first, 8);
    clip(&second, 8);
    // Different content for the force-relink case.
    let different = env.work.join("different.mp4");
    clip(&different, 20);

    write_batch_queue(
        &env,
        &[
            ("1700000000003-1", "One", &first, 3),
            ("1700000000003-2", "Two", &second, 4),
        ],
    );

    // The first scan runs while both sources are present, so each item's
    // content identity is recorded; a later relink verifies against it.
    env.scan();
    assert_eq!(env.record("batch:1700000000003-1")["state"], "present");
    assert_eq!(env.record("batch:1700000000003-2")["state"], "present");

    // Move only the first item's source.
    let moved_folder = env.library.join("movies");
    fs::create_dir_all(&moved_folder).unwrap();
    let moved = moved_folder.join("one.mp4");
    fs::rename(&first, &moved).unwrap();

    // The second scan marks the first item missing; its identity survives.
    env.scan();
    assert_eq!(env.record("batch:1700000000003-1")["state"], "missing");
    assert_eq!(env.record("batch:1700000000003-2")["state"], "present");

    // Relinking to a path that does not exist fails on this item only.
    let error = env.fail(&[
        "--moved-media-relink",
        "batch:1700000000003-1",
        env.work.join("nowhere.mp4").to_str().unwrap(),
    ]);
    assert!(
        error.contains("does not exist"),
        "the error must name the missing replacement: {error}"
    );
    assert_eq!(env.record("batch:1700000000003-1")["state"], "missing");
    assert_eq!(env.record("batch:1700000000003-2")["state"], "present");

    // Relinking to different content fails the identity check without force.
    let error = env.fail(&[
        "--moved-media-relink",
        "batch:1700000000003-1",
        different.to_str().unwrap(),
    ]);
    assert!(
        error.contains("--force"),
        "the mismatch error must mention --force: {error}"
    );
    assert_eq!(env.record("batch:1700000000003-1")["state"], "missing");

    // Forcing relinks the different content anyway.
    let forced = env.ok(&[
        "--moved-media-relink",
        "batch:1700000000003-1",
        different.to_str().unwrap(),
        "--force",
    ]);
    assert_eq!(forced["state"], "linked", "forced relink: {forced}");
    assert_eq!(env.record("batch:1700000000003-1")["state"], "linked");

    // The untouched second item is still present and still queued.
    assert_eq!(env.record("batch:1700000000003-2")["state"], "present");
    let queue = env.batch_queue();
    let other = queue["items"]
        .as_array()
        .unwrap()
        .iter()
        .find(|i| i["id"] == "1700000000003-2")
        .expect("the other item survives");
    assert_eq!(other["priority"], 4);
    assert_eq!(other["phase"], "queued");
}

/// Skip parks an item out of the queue; remove takes it out of the queue and
/// the ledger keeps the audit record. Neither touches the other item.
#[test]
fn skip_and_remove_are_scoped_and_survive_restart() {
    let env = Env::new("skip-remove");
    let incoming = env.work.join("incoming");
    fs::create_dir_all(&incoming).unwrap();
    let first = incoming.join("one.mp4");
    let second = incoming.join("two.mp4");
    clip(&first, 8);
    clip(&second, 8);

    write_batch_queue(
        &env,
        &[
            ("1700000000004-1", "One", &first, 1),
            ("1700000000004-2", "Two", &second, 2),
        ],
    );
    env.scan();

    // Skip the first item: the batch item is held and the record is skipped.
    let skipped = env.ok(&["--moved-media-skip", "batch:1700000000004-1"]);
    assert_eq!(skipped["state"], "skipped", "skip: {skipped}");
    let queue = env.batch_queue();
    let held = queue["items"]
        .as_array()
        .unwrap()
        .iter()
        .find(|i| i["id"] == "1700000000004-1")
        .expect("the held item survives");
    assert_eq!(held["phase"], "held");

    // Remove the second item: it leaves the queue, the ledger keeps the audit.
    let removed = env.ok(&["--moved-media-remove", "batch:1700000000004-2"]);
    assert_eq!(removed["state"], "removed", "remove: {removed}");
    let queue = env.batch_queue();
    assert!(
        queue["items"]
            .as_array()
            .unwrap()
            .iter()
            .all(|i| i["id"] != "1700000000004-2"),
        "the removed item must leave the queue: {queue}"
    );
    // The media file is never deleted by a plain remove.
    assert!(second.exists(), "remove must not delete the user's media");

    // The first item is untouched by the second item's removal.
    assert_eq!(env.record("batch:1700000000004-1")["state"], "skipped");

    // A fresh status read (a new process, i.e. after a restart) still shows
    // the persisted ledger: the skipped item and the removed audit.
    let status = env.status();
    let counts = &status["counts"];
    assert_eq!(counts["skipped"], 1, "status: {status}");
    assert_eq!(counts["removed"], 1, "status: {status}");
    assert!(
        status["items"]
            .as_array()
            .unwrap()
            .iter()
            .any(|r| r["id"] == "batch:1700000000004-2" && r["state"] == "removed"),
        "the ledger must keep the removed item as an audit: {status}"
    );
}

/// A retry re-searches a still-missing item so the user sees current
/// candidates, and rearms a held item once its source is back.
#[test]
fn retry_rearms_and_researches() {
    let env = Env::new("retry");
    let incoming = env.work.join("incoming");
    fs::create_dir_all(&incoming).unwrap();
    let original = incoming.join("feature.mp4");
    clip(&original, 8);
    write_batch_queue(&env, &[("1700000000005-1", "Feature", &original, 1)]);
    env.scan();

    // Move the source away. A retry re-searches: the state stays missing and
    // the candidate list is refreshed. `matches` is omitted when empty, so a
    // missing key counts as a failure.
    let moved = env.library.join("feature.mp4");
    fs::rename(&original, &moved).unwrap();
    env.scan();
    assert_eq!(env.record("batch:1700000000005-1")["state"], "missing");
    let retried = env.ok(&["--moved-media-retry", "batch:1700000000005-1"]);
    assert_eq!(retried["state"], "missing", "retry: {retried}");
    assert!(
        !retried["matches"].as_array().map_or(true, Vec::is_empty),
        "retry must re-search and surface candidates: {retried}"
    );

    // Skip parks the item; restoring the source and retrying rearms it to
    // present and returns it to the dispatch pool.
    env.ok(&["--moved-media-skip", "batch:1700000000005-1"]);
    assert_eq!(env.record("batch:1700000000005-1")["state"], "skipped");
    fs::rename(&moved, &original).unwrap();
    let retried = env.ok(&["--moved-media-retry", "batch:1700000000005-1"]);
    assert_eq!(retried["state"], "present", "retry: {retried}");
    let queue = env.batch_queue();
    let item = queue["items"]
        .as_array()
        .unwrap()
        .iter()
        .find(|i| i["id"] == "1700000000005-1")
        .expect("the item survives");
    assert_eq!(item["phase"], "queued", "retry must rearm the held item");
}