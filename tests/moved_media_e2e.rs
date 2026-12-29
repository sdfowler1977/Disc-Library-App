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
    io::{BufRead, BufReader, Read, Write},
    net::{TcpListener, TcpStream},
    path::{Path, PathBuf},
    process::{Child, Command, Output, Stdio},
    time::{Duration, SystemTime, UNIX_EPOCH},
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

/// A real MPEG-2 clip written to `path`. `frames` changes the byte size, and
/// `luma` changes the encoded frame bytes at the same frame count.
fn clip_with_luma(path: &Path, frames: u32, luma: u8) {
    let bytes = generate_mpeg2_clip(&Mpeg2ClipSpec {
        width: 320,
        height: 240,
        aspect: VideoAspect::Ratio4x3,
        frame_count: frames,
        telecined: false,
        letterboxed: false,
        luma_level: luma,
    });
    fs::write(path, bytes).unwrap();
}

/// A real MPEG-2 clip written to `path`. `frames` changes the byte size, so
/// two clips with different frame counts have different content identities.
fn clip(path: &Path, frames: u32) {
    clip_with_luma(path, frames, 100);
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

/// Write one movie-queue job cache folder with an optional repair donor folder.
/// The job file is the product's own line-based checkpoint; the source is row 2
/// and the donor folder is row 12.
fn write_movie_job_with_donor(
    env: &Env,
    id: &str,
    name: &str,
    source: &Path,
    donor: Option<&Path>,
) {
    let dir = env.data.join("cache").join(id);
    fs::create_dir_all(&dir).unwrap();
    let lines = [
        name.to_owned(),                                                      // name
        String::new(),                                                        // label
        source.display().to_string(),                                         // source
        String::new(),                                                        // ready
        String::new(),                                                        // saved
        "Queued".to_owned(),                                                  // phase
        String::new(),                                                        // note
        "0".to_owned(),                                                       // expected
        String::new(),                                                        // remote_id
        "0".to_owned(),                                                       // pick
        String::new(),                                                        // disc key
        String::new(),                                                        // disc kind
        donor.map(|p| p.display().to_string()).unwrap_or_default(),           // donor
    ];
    fs::write(dir.join("job"), lines.join("\n")).unwrap();
}

/// Write one movie-queue job cache folder. The job file is the product's own
/// line-based checkpoint; the source is the third row.
fn write_movie_job(env: &Env, id: &str, name: &str, source: &Path) {
    write_movie_job_with_donor(env, id, name, source, None);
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

/// A queued movie job backed by a real MPEG-2 elementary stream (`.m2v`) is
/// tracked across moves, never falsely marked `removed` / `no_longer_queued`,
/// discovers the moved `.m2v` candidate as identical, and relinks cleanly.
#[test]
fn movie_job_moved_m2v_source_recovers_end_to_end() {
    let env = Env::new("movie-m2v");
    let incoming = env.work.join("incoming");
    fs::create_dir_all(&incoming).unwrap();
    let original = incoming.join("scene.m2v");
    clip(&original, 10);

    write_movie_job(&env, "1700000000010-1", "Elementary Scene", &original);

    // Initial scan: the .m2v source is present and its identity is recorded.
    let initial = env.scan();
    assert_eq!(initial["scanned"], 1, "initial scan: {initial}");
    assert_eq!(initial["present"], 1, "initial scan: {initial}");
    assert_eq!(initial["missing"], 0, "initial scan: {initial}");
    assert_eq!(initial["removed"], 0, "initial scan: {initial}");
    assert_eq!(env.record("movie:1700000000010-1")["state"], "present");

    // Move the .m2v file into the configured recovery folder.
    let moved_dir = env.library.join("elementary");
    fs::create_dir_all(&moved_dir).unwrap();
    let moved = moved_dir.join("scene.m2v");
    fs::rename(&original, &moved).unwrap();
    assert!(!original.exists());

    // Second scan: the still-queued job must be reported as Missing with the
    // moved .m2v copy as an Identical candidate, never Removed.
    let after_move = env.scan();
    assert_eq!(after_move["scanned"], 1, "after move scan: {after_move}");
    assert_eq!(after_move["missing"], 1, "after move scan: {after_move}");
    assert_eq!(after_move["removed"], 0, "after move scan: {after_move}");

    let record = env.record("movie:1700000000010-1");
    assert_eq!(record["state"], "missing", "m2v record: {record}");
    assert!(
        record.get("resolution").is_none() || record["resolution"].is_null(),
        "still-queued m2v job must not carry a no_longer_queued resolution: {record}"
    );
    let moved_canon = moved.canonicalize().unwrap();
    let matches = record["matches"].as_array().expect("matches array");
    assert!(
        matches.iter().any(|m| {
            m["path"]
                .as_str()
                .is_some_and(|p| Path::new(p).canonicalize().ok().as_ref() == Some(&moved_canon))
                && m["grade"] == "identical"
        }),
        "moved .m2v copy must be found as an identical candidate: {record}"
    );

    let status = env.status();
    assert_eq!(status["counts"]["missing"], 1, "status: {status}");
    assert_eq!(status["counts"]["removed"], 0, "status: {status}");

    // Relink to the moved .m2v copy and verify the cache job and follow-up scan.
    let linked = env.ok(&[
        "--moved-media-relink",
        "movie:1700000000010-1",
        moved.to_str().unwrap(),
    ]);
    assert_eq!(linked["state"], "linked", "m2v relink: {linked}");

    let job = env.job_file("1700000000010-1");
    let source_row = job.lines().nth(2).unwrap();
    assert_eq!(
        Path::new(source_row).canonicalize().ok(),
        Some(moved_canon),
        "movie job source row must point at moved .m2v copy: {job}"
    );

    let after_relink = env.scan();
    assert_eq!(after_relink["linked"], 1, "after relink scan: {after_relink}");
    assert_eq!(after_relink["missing"], 0, "after relink scan: {after_relink}");
    assert_eq!(after_relink["removed"], 0, "after relink scan: {after_relink}");

    // A queued .m2v movie job whose source is already missing before any scan
    // is still enumerated as Missing rather than ignored.
    let already_missing = incoming.join("pre_missing.m2v");
    write_movie_job(&env, "1700000000010-2", "Pre-Missing Elementary", &already_missing);
    let with_pre_missing = env.scan();
    assert_eq!(with_pre_missing["scanned"], 2, "pre-missing scan: {with_pre_missing}");
    assert_eq!(with_pre_missing["linked"], 1, "pre-missing scan: {with_pre_missing}");
    assert_eq!(with_pre_missing["missing"], 1, "pre-missing scan: {with_pre_missing}");
    assert_eq!(with_pre_missing["removed"], 0, "pre-missing scan: {with_pre_missing}");
    assert_eq!(env.record("movie:1700000000010-2")["state"], "missing");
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

/// An item that leaves the queue between scans transitions to Removed and
/// increments the scan report's `removed` counter so the report, returned
/// items, and status ledger agree.
#[test]
fn vanished_queue_item_reports_removed_count_and_matches_status() {
    let env = Env::new("vanished");
    let incoming = env.work.join("incoming");
    fs::create_dir_all(&incoming).unwrap();
    let original = incoming.join("vanish.mpg");
    clip(&original, 8);

    write_batch_queue(&env, &[("1700000000006-1", "Vanish", &original, 1)]);
    let initial = env.scan();
    assert_eq!(initial["scanned"], 1, "initial scan: {initial}");
    assert_eq!(initial["present"], 1, "initial scan: {initial}");
    assert_eq!(initial["removed"], 0, "initial scan: {initial}");

    // Empty the batch queue outside moved-media so the item vanishes.
    write_batch_queue(&env, &[]);

    let after_vanish = env.scan();
    assert_eq!(after_vanish["scanned"], 0, "vanish scan: {after_vanish}");
    assert_eq!(after_vanish["removed"], 1, "vanish scan must count removed: {after_vanish}");
    let items = after_vanish["items"].as_array().expect("items array");
    assert_eq!(items.len(), 1, "vanish scan items: {after_vanish}");
    assert_eq!(items[0]["id"], "batch:1700000000006-1");
    assert_eq!(items[0]["state"], "removed");

    let status = env.status();
    assert_eq!(status["counts"]["removed"], 1, "status counts: {status}");

    // A subsequent scan keeps `removed` consistent with returned items & ledger.
    let repeat = env.scan();
    assert_eq!(repeat["scanned"], 0, "repeat scan: {repeat}");
    assert_eq!(repeat["removed"], 1, "repeat scan must keep removed=1: {repeat}");
}

/// Repair donor folders verify full file contents across the entire tree (no
/// 512-entry or six-level sampling cap): a same-name, same-size decoy folder
/// with different bytes is rejected without `--force`, while the real moved
/// donor folder is matched as Identical and relinked cleanly.
#[test]
fn donor_folder_verifies_contents_and_recovers_end_to_end() {
    let env = Env::new("donor-folder");
    let incoming = env.work.join("incoming");
    let donor_orig = incoming.join("donor_disc");
    let deep_sub = Path::new("VIDEO_TS/one/two/three/four/five/six/seven");
    fs::create_dir_all(donor_orig.join(deep_sub)).unwrap();

    let primary = incoming.join("main.mpg");
    clip(&primary, 8);

    // Real MPEG-2 media inside the donor folder plus a deeply nested (>6 levels)
    // file so full-tree content verification is exercised end to end.
    let vob_bytes_a = generate_mpeg2_clip(&Mpeg2ClipSpec {
        width: 320,
        height: 240,
        aspect: VideoAspect::Ratio4x3,
        frame_count: 8,
        telecined: false,
        letterboxed: false,
        luma_level: 90,
    });
    let mut vob_bytes_b = vob_bytes_a.clone();
    // Flip a byte in the middle of the same-size MPEG-2 payload for the decoy.
    let mid = vob_bytes_b.len() / 2;
    vob_bytes_b[mid] ^= 0x3C;

    fs::write(donor_orig.join("VIDEO_TS/VTS_01_1.VOB"), &vob_bytes_a).unwrap();
    fs::write(donor_orig.join(deep_sub).join("deep.bin"), b"deep-donor-alpha").unwrap();

    write_movie_job_with_donor(
        &env,
        "1700000000007-1",
        "Donor Feature",
        &primary,
        Some(&donor_orig),
    );

    let initial = env.scan();
    assert_eq!(initial["scanned"], 2, "initial scan: {initial}");
    assert_eq!(initial["present"], 2, "initial scan: {initial}");
    let donor_id = "movie:1700000000007-1@donor";
    let initial_rec = env.record(donor_id);
    assert_eq!(initial_rec["identity"]["is_folder"], true, "record: {initial_rec}");
    assert!(
        initial_rec["identity"]["digest"]
            .as_str()
            .is_some_and(|d| d.len() == 64),
        "donor folder must record a full SHA-256 content digest: {initial_rec}"
    );

    // Move the real donor folder into the library folder.
    let donor_moved = env.library.join("moved_donor_disc");
    fs::rename(&donor_orig, &donor_moved).unwrap();

    // Place two decoy donor folders in the library with the exact same relative
    // paths and exact same byte sizes: one differs in the VOB bytes, the other
    // differs only at depth 8 (beyond the old 6-level cap).
    let decoy_vob = env.library.join("decoy_same_size_vob");
    fs::create_dir_all(decoy_vob.join(deep_sub)).unwrap();
    fs::write(decoy_vob.join("VIDEO_TS/VTS_01_1.VOB"), &vob_bytes_b).unwrap();
    fs::write(decoy_vob.join(deep_sub).join("deep.bin"), b"deep-donor-alpha").unwrap();

    let decoy_deep = env.library.join("decoy_same_size_deep");
    fs::create_dir_all(decoy_deep.join(deep_sub)).unwrap();
    fs::write(decoy_deep.join("VIDEO_TS/VTS_01_1.VOB"), &vob_bytes_a).unwrap();
    fs::write(decoy_deep.join(deep_sub).join("deep.bin"), b"deep-donor-bravo").unwrap();

    // Scan: only the true moved donor folder is matched as Identical.
    let after_move = env.scan();
    assert_eq!(after_move["missing"], 1, "after move: {after_move}");
    let rec = env.record(donor_id);
    let matches = rec["matches"].as_array().expect("matches array");
    let moved_canon = donor_moved.canonicalize().unwrap();
    let decoy_vob_canon = decoy_vob.canonicalize().unwrap();
    let decoy_deep_canon = decoy_deep.canonicalize().unwrap();
    assert!(
        matches.iter().any(|m| {
            m["path"]
                .as_str()
                .is_some_and(|p| Path::new(p).canonicalize().ok().as_ref() == Some(&moved_canon))
                && m["grade"] == "identical"
        }),
        "moved donor folder must match as identical: {rec}"
    );
    assert!(
        !matches.iter().any(|m| {
            let p = m["path"].as_str().and_then(|s| Path::new(s).canonicalize().ok());
            p.as_ref() == Some(&decoy_vob_canon) || p.as_ref() == Some(&decoy_deep_canon)
        }),
        "same-name same-size decoy folders must NOT be accepted: {rec}"
    );

    // Normal relink without --force refuses both decoys and a plain file.
    let err_vob = env.fail(&["--moved-media-relink", donor_id, decoy_vob.to_str().unwrap()]);
    assert!(err_vob.contains("--force"), "vob decoy error: {err_vob}");
    let err_deep = env.fail(&["--moved-media-relink", donor_id, decoy_deep.to_str().unwrap()]);
    assert!(err_deep.contains("--force"), "deep decoy error: {err_deep}");
    let err_file = env.fail(&["--moved-media-relink", donor_id, primary.to_str().unwrap()]);
    assert!(err_file.contains("must be a folder"), "file kind error: {err_file}");

    // Normal relink without --force succeeds for the true moved donor folder.
    let linked = env.ok(&[
        "--moved-media-relink",
        donor_id,
        donor_moved.to_str().unwrap(),
    ]);
    assert_eq!(linked["state"], "linked", "donor relink: {linked}");
    let job = env.job_file("1700000000007-1");
    let donor_row = job.lines().nth(12).unwrap();
    assert_eq!(
        Path::new(donor_row).canonicalize().ok(),
        Some(moved_canon),
        "movie job donor row must point at the moved donor folder: {job}"
    );
}

fn free_port() -> u16 {
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind ephemeral port");
    listener.local_addr().expect("local addr").port()
}

struct ServedMcp {
    port: u16,
    key: String,
    child: Child,
}

impl ServedMcp {
    fn start(env: &Env) -> Self {
        let port = free_port();
        // Line 0 is destination (recovery root); line index 9 opens the MCP door.
        let settings = format!(
            "{}\n1080\nfalse\nfalse\ntrue\nfalse\n\n\nfalse\ntrue\nfalse\nfalse\ncpu\nfalse\n\n",
            env.library.display()
        );
        fs::write(env.data.join("settings"), settings).unwrap();
        let mut child = Command::new(binary())
            .env("DISC_LIBRARY_DATA", &env.data)
            .args(["--serve", &port.to_string()])
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .expect("spawn disc-library --serve");
        let mut stdout = BufReader::new(child.stdout.take().expect("server stdout"));
        let mut line = String::new();
        stdout.read_line(&mut line).expect("read server address");
        let addr = line.trim();
        assert!(
            addr.starts_with("http://127.0.0.1:"),
            "server did not print loopback URL: {addr:?}"
        );
        let key = fs::read_to_string(env.data.join("server.key"))
            .expect("server.key written")
            .trim()
            .to_owned();
        Self { port, key, child }
    }

    fn rpc(&self, method: &str, params: Value) -> Value {
        let payload = json!({
            "jsonrpc": "2.0",
            "id": 1,
            "method": method,
            "params": params,
        })
        .to_string();
        let mut stream =
            TcpStream::connect(("127.0.0.1", self.port)).expect("connect loopback MCP");
        stream
            .set_read_timeout(Some(Duration::from_secs(60)))
            .unwrap();
        let head = format!(
            "POST /mcp HTTP/1.1\r\nHost: 127.0.0.1:{}\r\nAuthorization: Bearer {}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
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
            .expect("HTTP response header boundary");
        let status: u16 = String::from_utf8_lossy(&raw[..split])
            .lines()
            .next()
            .and_then(|l| l.split_whitespace().nth(1))
            .and_then(|c| c.parse().ok())
            .unwrap_or(0);
        assert_eq!(status, 200, "HTTP status for {method}");
        let body: Value = serde_json::from_slice(&raw[split + 4..]).expect("JSON-RPC body");
        body.get("result")
            .unwrap_or_else(|| panic!("missing result for {method}: {body}"))
            .clone()
    }

    fn call_tool(&self, name: &str, arguments: Value) -> (String, bool) {
        let res = self.rpc(
            "tools/call",
            json!({ "name": name, "arguments": arguments }),
        );
        let is_error = res["isError"].as_bool().unwrap_or(false);
        let text = res["content"]
            .as_array()
            .expect("tool content array")
            .iter()
            .filter_map(|p| p["text"].as_str())
            .collect::<String>();
        (text, is_error)
    }
}

impl Drop for ServedMcp {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

/// Real served MCP JSON-RPC end-to-end test: initialize, ordinary moved-media
/// scan, scoped failing relink, successful status, and unrelated `movie_queue`
/// remain healthy with zero non-safety artifacts present.
#[test]
fn served_mcp_rpc_scans_relinks_and_isolates_scoped_failure() {
    let env = Env::new("served-rpc");
    let incoming = env.work.join("incoming");
    fs::create_dir_all(&incoming).unwrap();
    let media_a = incoming.join("rpc_one.mpg");
    let media_b = incoming.join("rpc_two.mpg");
    clip(&media_a, 8);
    clip(&media_b, 10);
    write_batch_queue(
        &env,
        &[
            ("1700000000008-1", "RPC One", &media_a, 2),
            ("1700000000008-2", "RPC Two", &media_b, 3),
        ],
    );

    let server = ServedMcp::start(&env);
    let init = server.rpc(
        "initialize",
        json!({
            "protocolVersion": "2024-11-05",
            "capabilities": {},
            "clientInfo": { "name": "moved-media-e2e", "version": "1.0" }
        }),
    );
    assert!(init.get("serverInfo").is_some(), "initialize: {init}");

    // 1. Ordinary scan succeeds.
    let (scan_text, scan_err) = server.call_tool("moved_media_scan", json!({}));
    assert!(!scan_err, "scan failed: {scan_text}");
    let scan_val: Value = serde_json::from_str(&scan_text).unwrap();
    assert_eq!(scan_val["scanned"], 2);
    assert_eq!(scan_val["present"], 2);

    // Move first clip into the library and rescan.
    let moved_a = env.library.join("rpc_one.mpg");
    fs::rename(&media_a, &moved_a).unwrap();
    let (rescan_text, rescan_err) = server.call_tool("moved_media_scan", json!({}));
    assert!(!rescan_err, "rescan failed: {rescan_text}");
    let rescan_val: Value = serde_json::from_str(&rescan_text).unwrap();
    assert_eq!(rescan_val["missing"], 1);
    assert_eq!(rescan_val["present"], 1);

    // 2. Scoped failure: relink to a nonexistent path returns a scoped tool error.
    let (bad_text, bad_err) = server.call_tool(
        "moved_media_relink",
        json!({
            "id": "batch:1700000000008-1",
            "path": env.work.join("missing.mpg").display().to_string(),
        }),
    );
    assert!(bad_err, "nonexistent relink must return tool error: {bad_text}");
    assert!(bad_text.contains("does not exist"), "error text: {bad_text}");

    // 3. Relink to the moved real MPEG-2 clip succeeds; other item untouched.
    let (ok_text, ok_err) = server.call_tool(
        "moved_media_relink",
        json!({
            "id": "batch:1700000000008-1",
            "path": moved_a.display().to_string(),
        }),
    );
    assert!(!ok_err, "valid relink failed: {ok_text}");
    let linked_val: Value = serde_json::from_str(&ok_text).unwrap();
    assert_eq!(linked_val["state"], "linked");

    // 4. Status and unrelated `movie_queue` both succeed after the scoped error.
    let (status_text, status_err) = server.call_tool("moved_media_status", json!({}));
    assert!(!status_err, "status failed: {status_text}");
    let status_val: Value = serde_json::from_str(&status_text).unwrap();
    assert_eq!(status_val["counts"]["linked"], 1);
    assert_eq!(status_val["counts"]["present"], 1);

    let (queue_text, queue_err) = server.call_tool("movie_queue", json!({}));
    assert!(!queue_err, "unrelated movie_queue failed: {queue_text}");
}

/// Served MCP `settings_set`/`settings_get` for `media_recovery.*` drives the
/// effective scanner store, and concurrent CLI scan + relink/skip processes
/// serialize cleanly over the shared ledger lock without losing updates.
#[test]
fn served_mcp_recovery_settings_and_concurrent_cli_serialize() {
    let env = Env::new("mcp-settings-concurrent");
    let incoming = env.work.join("incoming");
    let extra_archive = env.work.join("extra_archive");
    let deep_dir = extra_archive.join("a/b/c/d/e/f");
    fs::create_dir_all(&incoming).unwrap();
    fs::create_dir_all(&deep_dir).unwrap();

    let clip_one = incoming.join("deep_one.mpg");
    let clip_two = incoming.join("deep_two.mpg");
    clip_with_luma(&clip_one, 8, 90);
    clip_with_luma(&clip_two, 10, 140);
    write_batch_queue(
        &env,
        &[
            ("1700000000009-1", "Deep One", &clip_one, 4),
            ("1700000000009-2", "Deep Two", &clip_two, 5),
        ],
    );

    // Record initial identities while present.
    assert_eq!(env.scan()["present"], 2);

    // Move clip_one 6 levels deep inside extra_archive (outside env.library)
    // and remove clip_two so both are missing.
    let moved_one = deep_dir.join("deep_one.mpg");
    fs::rename(&clip_one, &moved_one).unwrap();
    fs::remove_file(&clip_two).unwrap();

    let server = ServedMcp::start(&env);
    let _ = server.rpc(
        "initialize",
        json!({
            "protocolVersion": "2024-11-05",
            "capabilities": {},
            "clientInfo": { "name": "moved-media-settings-e2e", "version": "1.0" }
        }),
    );

    // Update recovery folder and depth via MCP settings_set tool and verify readback.
    let (set_folder_text, set_folder_err) = server.call_tool(
        "settings_set",
        json!({
            "key": "media_recovery.folders",
            "value": extra_archive.display().to_string(),
        }),
    );
    assert!(!set_folder_err, "settings_set folders failed: {set_folder_text}");
    let (set_depth_text, set_depth_err) = server.call_tool(
        "settings_set",
        json!({
            "key": "media_recovery.search_depth",
            "value": 7,
        }),
    );
    assert!(!set_depth_err, "settings_set depth failed: {set_depth_text}");

    let (get_depth_text, get_depth_err) =
        server.call_tool("settings_get", json!({ "key": "media_recovery.search_depth" }));
    assert!(!get_depth_err, "settings_get depth failed: {get_depth_text}");
    let get_depth_val: Value = serde_json::from_str(&get_depth_text).unwrap();
    assert_eq!(get_depth_val["value"], 7);

    // Scan via MCP now discovers the deeply nested moved clip in extra_archive.
    let (scan_text, scan_err) = server.call_tool("moved_media_scan", json!({}));
    assert!(!scan_err, "scan failed: {scan_text}");
    let rec_one = env.record("batch:1700000000009-1");
    assert!(
        rec_one["matches"].as_array().unwrap().iter().any(|m| {
            m["path"].as_str().is_some_and(|p| {
                Path::new(p).canonicalize().ok() == moved_one.canonicalize().ok()
            }) && m["grade"] == "identical"
        }),
        "MCP scan must discover deeply nested clip via settings_set: {rec_one}"
    );
    drop(server);

    // Launch concurrent real CLI processes: scan + relink(one) + skip(two).
    let spawn_cli = |args: Vec<String>| {
        Command::new(binary())
            .env("DISC_LIBRARY_DATA", &env.data)
            .args(args)
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .unwrap()
    };
    let p_scan_1 = spawn_cli(vec!["--moved-media-scan".into()]);
    let p_relink = spawn_cli(vec![
        "--moved-media-relink".into(),
        "batch:1700000000009-1".into(),
        moved_one.display().to_string(),
    ]);
    let p_skip = spawn_cli(vec![
        "--moved-media-skip".into(),
        "batch:1700000000009-2".into(),
    ]);
    let p_scan_2 = spawn_cli(vec!["--moved-media-scan".into()]);

    for (label, child) in [
        ("scan1", p_scan_1),
        ("relink", p_relink),
        ("skip", p_skip),
        ("scan2", p_scan_2),
    ] {
        let out = child.wait_with_output().unwrap();
        assert!(
            out.status.success(),
            "concurrent CLI {label} failed: {}",
            String::from_utf8_lossy(&out.stderr)
        );
    }

    // Both mutations must survive concurrent scans without stale overwrites.
    assert_eq!(env.record("batch:1700000000009-1")["state"], "linked");
    assert_eq!(env.record("batch:1700000000009-2")["state"], "skipped");
    let final_status = env.status();
    assert_eq!(final_status["counts"]["linked"], 1);
    assert_eq!(final_status["counts"]["skipped"], 1);
    assert_eq!(final_status["counts"]["missing"], 0);
}