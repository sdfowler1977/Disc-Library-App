//! The batch render queue: the priority dispatch order, the retry backoff and
//! the dead-letter transition, the watch-folder settle detection on files a
//! writer is still growing, the preset fan-out of one source, and the
//! crash-safe checkpoint round-trip with its telemetry.

#[path = "../src/render_queue.rs"]
mod render_queue;

use render_queue::{
    HandlerRegistry, JobState, RenderExecutor, RenderPolicy, RenderPreset, RenderQueue,
    SettleDetector, WatchPolicy, CHECKPOINT_FILE, FORMAT_MARKER,
};
use serde_json::{json, Value};
use std::collections::BTreeMap;
use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

/// A fixed clock base far from the epoch boundary, so every timestamp in the
/// tests is synthetic and deterministic.
const BASE: u64 = 1_700_000_000_000;

fn at(ms: u64) -> SystemTime {
    UNIX_EPOCH + Duration::from_millis(ms)
}

/// A unique scratch directory inside the project work tree, removed when the
/// guard drops.
struct Scratch(PathBuf);

impl Scratch {
    fn new(label: &str) -> Self {
        static SEQ: AtomicUsize = AtomicUsize::new(0);
        let seq = SEQ.fetch_add(1, Ordering::SeqCst);
        let path = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("target")
            .join("render-queue-scratch")
            .join(format!("{label}-{}-{seq}", std::process::id()));
        fs::create_dir_all(&path).unwrap();
        Scratch(path)
    }

    fn file(&self, name: &str) -> PathBuf {
        self.0.join(name)
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

/// The test policy: two slots, three attempts, a 100 ms base delay that
/// doubles, and no delay ceiling.
fn policy() -> RenderPolicy {
    RenderPolicy {
        concurrency: 2,
        max_attempts: 3,
        base_delay: Duration::from_millis(100),
        factor: 2,
        max_delay: None,
    }
}

fn preset(name: &str, suffix: &str) -> RenderPreset {
    let mut settings = BTreeMap::new();
    settings.insert("profile".to_owned(), name.to_owned());
    RenderPreset {
        name: name.to_owned(),
        output_suffix: suffix.to_owned(),
        settings,
    }
}

fn source(scratch: &Scratch, name: &str, bytes: usize) -> PathBuf {
    let path = scratch.file(name);
    fs::write(&path, vec![7u8; bytes]).unwrap();
    path
}

/// True when the document carries the key at any depth.
fn carries_key(document: &Value, key: &str) -> bool {
    match document {
        Value::Object(map) => map.iter().any(|(k, v)| k == key || carries_key(v, key)),
        Value::Array(items) => items.iter().any(|v| carries_key(v, key)),
        _ => false,
    }
}

/// Every string value the document carries, at any depth.
fn string_values(document: &Value, out: &mut Vec<String>) {
    match document {
        Value::String(value) => out.push(value.clone()),
        Value::Array(items) => {
            for item in items {
                string_values(item, out);
            }
        }
        Value::Object(map) => {
            for (_, value) in map {
                string_values(value, out);
            }
        }
        _ => {}
    }
}

/// Dispatch admits the highest priorities first, then the submission order,
/// and never more jobs than there are free slots.
#[test]
fn dispatch_runs_highest_priority_first_and_keeps_submission_order() {
    let scratch = Scratch::new("priority");
    let movie = source(&scratch, "movie.mkv", 4096);
    let mut queue = RenderQueue::open(scratch.file(CHECKPOINT_FILE), policy()).unwrap();
    assert_eq!(queue.path(), scratch.file(CHECKPOINT_FILE));

    let low = queue.enqueue(&movie, preset("main", ".mp4"), 1).unwrap();
    let top = queue.enqueue(&movie, preset("main", ".mp4"), 9).unwrap();
    let mid = queue.enqueue(&movie, preset("main", ".mp4"), 5).unwrap();
    let midlow = queue.enqueue(&movie, preset("main", ".mp4"), 3).unwrap();

    // Two slots: the two highest priorities go first, in priority order.
    assert_eq!(queue.dispatch(at(BASE)).unwrap(), vec![top, mid]);
    let pending = queue.pending();
    assert_eq!(
        pending.iter().map(|job| job.id).collect::<Vec<_>>(),
        vec![top, mid, midlow, low]
    );
    // While both slots are busy nothing more is admitted.
    assert!(queue.dispatch(at(BASE)).unwrap().is_empty());
    queue
        .complete(top, at(BASE), Duration::from_millis(500))
        .unwrap();
    queue
        .complete(mid, at(BASE), Duration::from_millis(500))
        .unwrap();
    // The remaining two, highest priority first.
    assert_eq!(queue.dispatch(at(BASE)).unwrap(), vec![midlow, low]);
    queue
        .complete(midlow, at(BASE), Duration::from_millis(500))
        .unwrap();
    queue
        .complete(low, at(BASE), Duration::from_millis(500))
        .unwrap();
    assert!(queue.dispatch(at(BASE)).unwrap().is_empty());

    // Equal priority keeps the submission order.
    let first = queue.enqueue(&movie, preset("main", ".mp4"), 5).unwrap();
    let second = queue.enqueue(&movie, preset("main", ".mp4"), 5).unwrap();
    assert_eq!(queue.dispatch(at(BASE)).unwrap(), vec![first, second]);

    // The consumer replaces the policy at runtime; a zero concurrency is
    // refused rather than clamped.
    let mut narrower = policy();
    narrower.concurrency = 1;
    queue.set_policy(narrower).unwrap();
    assert_eq!(queue.policy().concurrency, 1);
    assert!(queue
        .set_policy(RenderPolicy {
            concurrency: 0,
            ..policy()
        })
        .is_err());
}

/// A failed job waits the geometric backoff; one millisecond before the
/// deadline it is not admitted, and spending the attempt budget dead-letters
/// it.
#[test]
fn retry_backoff_grows_geometrically_and_dead_letters_at_the_budget() {
    let scratch = Scratch::new("backoff");
    let movie = source(&scratch, "movie.mkv", 4096);
    let mut policy = policy();
    policy.max_attempts = 3;
    let mut queue = RenderQueue::open(scratch.file(CHECKPOINT_FILE), policy).unwrap();
    let job = queue.enqueue(&movie, preset("main", ".mp4"), 5).unwrap();

    let t0 = at(BASE);
    assert_eq!(queue.dispatch(t0).unwrap(), vec![job]);
    queue.fail(job, t0, "render failed").unwrap();
    let state = queue.get(job).unwrap();
    assert_eq!(state.state, JobState::Waiting);
    assert_eq!(state.attempts, 1);
    // The first failure waits the base delay.
    assert_eq!(state.retry_after_ms, Some(BASE + 100));
    // One millisecond early the deadline holds.
    assert!(queue.dispatch(at(BASE + 99)).unwrap().is_empty());
    assert_eq!(queue.dispatch(at(BASE + 100)).unwrap(), vec![job]);

    queue.fail(job, at(BASE + 100), "render failed").unwrap();
    let state = queue.get(job).unwrap();
    assert_eq!(state.attempts, 2);
    // The second failure waits double the base delay.
    assert_eq!(state.retry_after_ms, Some(BASE + 300));
    assert!(queue.dispatch(at(BASE + 299)).unwrap().is_empty());
    assert_eq!(queue.dispatch(at(BASE + 300)).unwrap(), vec![job]);

    queue.fail(job, at(BASE + 300), "render failed").unwrap();
    let state = queue.get(job).unwrap();
    // The attempt budget of three is spent: the job is dead-lettered.
    assert_eq!(state.state, JobState::DeadLettered);
    assert_eq!(state.attempts, 3);
    assert_eq!(state.last_error.as_deref(), Some("render failed"));
    assert_eq!(queue.telemetry().dead_lettered, 1);
    assert!(queue.pending().is_empty());
}

/// An attempt budget of zero is unlimited: the delay keeps growing and the
/// job is never dead-lettered. A configured ceiling caps one delay only.
#[test]
fn unlimited_attempts_keep_growing_and_a_ceiling_caps_a_single_delay() {
    let scratch = Scratch::new("unlimited");
    let movie = source(&scratch, "movie.mkv", 4096);
    let mut policy = policy();
    policy.max_attempts = 0;
    policy.max_delay = Some(Duration::from_millis(250));
    let mut queue = RenderQueue::open(scratch.file(CHECKPOINT_FILE), policy).unwrap();
    let job = queue.enqueue(&movie, preset("main", ".mp4"), 5).unwrap();

    let mut deadline = BASE;
    let expected = [BASE + 100, BASE + 300, BASE + 550, BASE + 800, BASE + 1050];
    for attempt in 1..=5u32 {
        assert_eq!(queue.dispatch(at(deadline)).unwrap(), vec![job]);
        queue.fail(job, at(deadline), "render failed").unwrap();
        let state = queue.get(job).unwrap();
        // Unlimited attempts: the job is never dead-lettered.
        assert_eq!(state.state, JobState::Waiting);
        assert_eq!(state.attempts, attempt);
        // The geometric delay grows until the ceiling holds it.
        deadline = state.retry_after_ms.unwrap();
        assert_eq!(deadline, expected[attempt as usize - 1]);
    }
    assert!(queue.policy().can_retry(1_000_000));
    assert!(!RenderPolicy {
        concurrency: 1,
        max_attempts: 2,
        base_delay: Duration::from_millis(0),
        factor: 2,
        max_delay: None,
    }
    .can_retry(2));
}

/// The watch folder ignores a file while a writer is growing it, settles it
/// once its size and modification time stand still for the whole window,
/// reports each settle episode once, ignores the in-progress suffixes, and
/// drops files that vanished.
#[test]
fn watch_folder_ignores_growing_files_until_size_and_mtime_stand_still() {
    let scratch = Scratch::new("watch");
    let movie = source(&scratch, "movie.mkv", 1024);
    let partial = scratch.file("movie.mkv.part");
    fs::write(&partial, vec![0u8; 512]).unwrap();
    let mut watch_policy = WatchPolicy::default();
    watch_policy.settle_window = Duration::from_secs(2);
    let mut detector = SettleDetector::new(watch_policy);
    assert_eq!(
        detector.policy().ignore_suffixes,
        vec![".part".to_owned(), ".tmp".to_owned()]
    );

    let t0 = at(BASE);
    // The first scan observes everything; nothing has stood still long enough.
    let report = detector.scan(&scratch.0, t0).unwrap();
    assert!(report.settled.is_empty());
    assert_eq!(report.growing, vec![movie.clone()]);
    assert_eq!(report.ignored, vec![partial.clone()]);

    // The writer appends: even after the window has passed the file is still
    // growing, because the change restarted the window.
    let mut writer = fs::OpenOptions::new().append(true).open(&movie).unwrap();
    writer.write_all(&vec![0u8; 512]).unwrap();
    let t1 = t0 + Duration::from_secs(3);
    let report = detector.scan(&scratch.0, t1).unwrap();
    assert!(report.settled.is_empty());
    assert_eq!(report.growing, vec![movie.clone()]);

    // The writer is done: after standing still for the whole window the file
    // settles.
    let t2 = t1 + Duration::from_millis(2_001);
    let report = detector.scan(&scratch.0, t2).unwrap();
    assert_eq!(report.settled, vec![movie.clone()]);
    assert!(report.growing.is_empty());

    // A settled file is reported once per episode.
    let report = detector
        .scan(&scratch.0, t2 + Duration::from_millis(1))
        .unwrap();
    assert!(report.settled.is_empty());
    assert!(report.growing.is_empty());

    // A size-preserving modification-time change — a writer touching the file
    // — also restarts the window.
    let handle = fs::OpenOptions::new().write(true).open(&movie).unwrap();
    handle.set_modified(at(BASE + 100_000_000)).unwrap();
    let report = detector
        .scan(&scratch.0, t2 + Duration::from_millis(2))
        .unwrap();
    assert!(report.settled.is_empty());
    assert_eq!(report.growing, vec![movie.clone()]);
    let report = detector
        .scan(&scratch.0, t2 + Duration::from_millis(2_002))
        .unwrap();
    assert_eq!(report.settled, vec![movie.clone()]);

    // The partial is ignored while it carries the in-progress suffix; once it
    // is renamed into the folder it is observed from scratch and settles on
    // its own window.
    let bonus = scratch.file("bonus.mkv");
    fs::rename(&partial, &bonus).unwrap();
    let report = detector
        .scan(&scratch.0, t2 + Duration::from_millis(2_003))
        .unwrap();
    assert!(report.ignored.is_empty());
    assert!(report.settled.is_empty());
    assert_eq!(report.growing, vec![bonus.clone()]);
    let report = detector
        .scan(&scratch.0, t2 + Duration::from_millis(4_004))
        .unwrap();
    assert_eq!(report.settled, vec![bonus.clone()]);

    // A file that vanished leaves its observation behind.
    fs::remove_file(&bonus).unwrap();
    let report = detector
        .scan(&scratch.0, t2 + Duration::from_millis(4_005))
        .unwrap();
    assert!(report.settled.is_empty());
    assert!(report.growing.is_empty());
    assert!(report.ignored.is_empty());
}

/// One source fans out to one job per preset: every job carries the same
/// source and priority, each writes to the output its own preset names, and
/// dispatch admits only as many jobs as there are free slots.
#[test]
fn one_source_fans_out_to_one_job_per_preset() {
    let scratch = Scratch::new("fanout");
    let movie = source(&scratch, "movie.mkv", 8192);
    let mut queue = RenderQueue::open(scratch.file(CHECKPOINT_FILE), policy()).unwrap();
    let presets = vec![
        preset("1080p", ".mp4"),
        preset("720p", ".webm"),
        RenderPreset::new("audio", ".mka"),
    ];

    let ids = queue.enqueue_fanout(&movie, &presets, 7).unwrap();
    assert_eq!(ids.len(), 3);
    let mut outputs = Vec::new();
    for (id, expected) in ids.iter().zip(&presets) {
        let job = queue.get(*id).unwrap();
        assert_eq!(job.source, movie);
        assert_eq!(job.preset, *expected);
        assert_eq!(job.priority, 7);
        assert_eq!(job.state, JobState::Queued);
        assert_eq!(job.attempts, 0);
        outputs.push(job.output_path());
    }
    assert_eq!(
        outputs,
        vec![
            scratch.file("movie.mp4"),
            scratch.file("movie.webm"),
            scratch.file("movie.mka"),
        ]
    );

    let dispatched = queue.dispatch(at(BASE)).unwrap();
    assert_eq!(dispatched.len(), 2);
    assert_eq!(queue.counts().queued, 1);
}

/// Settled watch sources fan out once; ingesting the same source again adds
/// nothing while its work is pending, and a source whose work has all
/// finished is ingested again.
#[test]
fn settled_watch_sources_are_ingested_once_until_their_work_finishes() {
    let scratch = Scratch::new("ingest");
    let movie = source(&scratch, "movie.mkv", 4096);
    let mut queue = RenderQueue::open(scratch.file(CHECKPOINT_FILE), policy()).unwrap();
    let presets = vec![preset("1080p", ".mp4"), preset("720p", ".webm")];
    let sources = vec![movie.clone()];

    let first = queue.ingest_settled(&sources, &presets, 3).unwrap();
    assert_eq!(first.len(), 2);
    // Ingesting the same settled source again adds nothing while its work is
    // pending.
    let again = queue.ingest_settled(&sources, &presets, 3).unwrap();
    assert!(again.is_empty());
    assert_eq!(queue.counts().queued, 2);

    // Once every job for the source has finished, a new ingest enqueues it
    // again, because a settled file can be replaced by a new version.
    let dispatched = queue.dispatch(at(BASE)).unwrap();
    assert_eq!(dispatched.len(), 2);
    queue
        .complete(dispatched[0], at(BASE), Duration::from_millis(500))
        .unwrap();
    queue
        .complete(dispatched[1], at(BASE), Duration::from_millis(500))
        .unwrap();
    let third = queue.ingest_settled(&sources, &presets, 3).unwrap();
    assert_eq!(third.len(), 2);
    assert!(third.iter().all(|id| !first.contains(id)));
    assert_eq!(queue.counts().queued, 2);
}

/// The checkpoint round-trip: a fresh open writes the marker, the mixed state
/// survives the restart exactly, interrupted work is rescheduled through the
/// retry machinery with its attempt count preserved, the telemetry survives,
/// and the file carries no host or user identity.
#[test]
fn checkpoint_roundtrip_preserves_state_and_recovers_interrupted_work() {
    let scratch = Scratch::new("checkpoint");
    let path = scratch.file(CHECKPOINT_FILE);
    let movie = source(&scratch, "movie.mkv", 4096);

    let mut policy = policy();
    policy.max_attempts = 3;
    let mut queue = RenderQueue::open(&path, policy.clone()).unwrap();

    // A fresh open writes the checkpoint with a readable format marker.
    let document: Value = serde_json::from_str(&fs::read_to_string(&path).unwrap()).unwrap();
    assert_eq!(document["format"], FORMAT_MARKER);

    // Build the mixed state: one completed, one dead-lettered, one waiting,
    // one running, and two still queued at the checkpoint.
    let a = queue.enqueue(&movie, preset("main", ".mp4"), 5).unwrap();
    let b = queue.enqueue(&movie, preset("main", ".mp4"), 5).unwrap();
    let c = queue.enqueue(&movie, preset("main", ".mp4"), 5).unwrap();
    let d = queue.enqueue(&movie, preset("main", ".mp4"), 5).unwrap();
    let e = queue.enqueue(&movie, preset("main", ".mp4"), 5).unwrap();
    let f = queue.enqueue(&movie, preset("main", ".mp4"), 5).unwrap();

    let t0 = at(BASE);
    assert_eq!(queue.dispatch(t0).unwrap(), vec![a, b]);
    queue.complete(a, t0, Duration::from_millis(1000)).unwrap();
    queue.fail(b, t0, "render failed").unwrap();
    // b's deadline passes; the dispatch admits b and c.
    assert_eq!(queue.dispatch(at(BASE + 100)).unwrap(), vec![b, c]);
    queue.fail(b, at(BASE + 100), "render failed").unwrap();
    queue.fail(c, at(BASE + 100), "render failed").unwrap();
    // c's deadline passes; the dispatch admits c and d.
    assert_eq!(queue.dispatch(at(BASE + 200)).unwrap(), vec![c, d]);
    queue.fail(c, at(BASE + 200), "render failed").unwrap();
    // b's deadline passes; one free slot admits b, which spends its budget.
    assert_eq!(queue.dispatch(at(BASE + 300)).unwrap(), vec![b]);
    queue.fail(b, at(BASE + 300), "render failed").unwrap();
    // d stays running and e and f stay queued at the checkpoint.
    let counts = queue.counts();
    assert_eq!(
        (
            counts.completed,
            counts.dead_lettered,
            counts.waiting,
            counts.running,
            counts.queued
        ),
        (1, 1, 1, 1, 2)
    );

    drop(queue);
    let before = SystemTime::now();
    let mut reloaded = RenderQueue::open(&path, policy.clone()).unwrap();
    let after = SystemTime::now();

    // The completed and dead-lettered jobs survive exactly as they were.
    let a_job = reloaded.get(a).unwrap();
    assert_eq!(a_job.state, JobState::Completed);
    assert_eq!(a_job.finished_ms, Some(BASE));
    let b_job = reloaded.get(b).unwrap();
    assert_eq!(b_job.state, JobState::DeadLettered);
    assert_eq!(b_job.attempts, 3);
    assert_eq!(b_job.last_error.as_deref(), Some("render failed"));
    // The waiting job keeps its attempt count and its deadline.
    let c_job = reloaded.get(c).unwrap();
    assert_eq!(c_job.state, JobState::Waiting);
    assert_eq!(c_job.attempts, 2);
    assert_eq!(c_job.retry_after_ms, Some(BASE + 400));
    // The queued jobs survive.
    assert_eq!(reloaded.get(e).unwrap().state, JobState::Queued);
    assert_eq!(reloaded.get(f).unwrap().state, JobState::Queued);
    // The interrupted run is rescheduled through the retry machinery: its
    // attempt count is preserved and the base delay sits ahead of the reopen.
    let d_job = reloaded.get(d).unwrap();
    assert_eq!(d_job.state, JobState::Waiting);
    assert_eq!(d_job.attempts, 1);
    assert_eq!(d_job.last_error.as_deref(), Some("Interrupted by restart"));
    let deadline = d_job.retry_after_ms.unwrap();
    let before_ms = before.duration_since(UNIX_EPOCH).unwrap().as_millis() as u64;
    let after_ms = after.duration_since(UNIX_EPOCH).unwrap().as_millis() as u64;
    assert!(
        deadline >= before_ms + 100 && deadline <= after_ms + 100,
        "the recovered deadline {deadline} is not within the reopen window"
    );
    // The telemetry survives.
    let telemetry = reloaded.telemetry();
    assert_eq!(telemetry.completed, 1);
    assert_eq!(telemetry.dead_lettered, 1);
    assert_eq!(telemetry.total_duration_ms, 1000);
    assert_eq!(telemetry.duration_ema_ms, 1000.0);

    // The checkpoint carries the readable marker and no host or user identity.
    let text = fs::read_to_string(&path).unwrap();
    assert!(text.contains(FORMAT_MARKER));
    let document: Value = serde_json::from_str(&text).unwrap();
    for key in [
        "user", "host", "hostname", "machine", "creator", "author", "pid", "process",
    ] {
        assert!(
            !carries_key(&document, key),
            "the checkpoint carries the {key:?} identity field"
        );
    }
    let mut values = Vec::new();
    string_values(&document, &mut values);
    for name in ["USER", "HOSTNAME", "LOGNAME"] {
        if let Ok(value) = std::env::var(name) {
            if !value.is_empty() {
                assert!(
                    !values.iter().any(|v| v == &value),
                    "the checkpoint carries the {name} identity value"
                );
            }
        }
    }
    // A clean save leaves no temporary wreckage beside the checkpoint.
    let leftovers: Vec<PathBuf> = fs::read_dir(&scratch.0)
        .unwrap()
        .flatten()
        .map(|entry| entry.path())
        .filter(|path| {
            path.file_name()
                .unwrap()
                .to_string_lossy()
                .starts_with("render-queue.json.tmp-")
        })
        .collect();
    assert!(leftovers.is_empty());

    // The recovered job is not recovered twice: re-saving and reopening
    // leaves the attempt count where the first recovery put it.
    reloaded.checkpoint().unwrap();
    let twice = RenderQueue::open(&path, policy.clone()).unwrap();
    assert_eq!(twice.counts(), reloaded.counts());
    assert_eq!(twice.get(d).unwrap().state, JobState::Waiting);
    assert_eq!(twice.get(d).unwrap().attempts, 1);

    // A new job takes a fresh identity beyond every job in the checkpoint.
    let fresh = reloaded.enqueue(&movie, preset("main", ".mp4"), 5).unwrap();
    assert!(fresh > f);
}

/// A checkpoint file that carries no recognizable format marker is refused
/// rather than guessed at, and the refused file is left untouched. A stale
/// temporary left by a crashed write is cleaned on open.
#[test]
fn checkpoint_refuses_foreign_and_corrupt_files_without_clobbering_them() {
    let scratch = Scratch::new("corrupt");
    let path = scratch.file(CHECKPOINT_FILE);

    // A file carrying a different format marker is refused, not guessed at.
    fs::write(&path, "{\"format\": \"disc-library.recipe\", \"jobs\": []}").unwrap();
    let error = RenderQueue::open(&path, policy()).unwrap_err();
    assert!(error.contains("disc-library.recipe"), "refusal: {error}");
    assert!(fs::read_to_string(&path)
        .unwrap()
        .contains("disc-library.recipe"));

    // A file carrying no marker at all is refused.
    fs::write(&path, "{\"jobs\": []}").unwrap();
    let error = RenderQueue::open(&path, policy()).unwrap_err();
    assert!(error.contains("format marker"), "refusal: {error}");

    // Garbage and an empty file are refused.
    fs::write(&path, "not json at all").unwrap();
    assert!(RenderQueue::open(&path, policy()).is_err());
    fs::write(&path, "").unwrap();
    assert!(RenderQueue::open(&path, policy()).is_err());

    // A valid marker with a broken job row is refused, naming the job.
    fs::write(
        &path,
        json!({
            "format": FORMAT_MARKER,
            "next_id": 2,
            "telemetry": {
                "completed": 0,
                "dead_lettered": 0,
                "total_duration_ms": 0,
                "duration_ema_ms": 0.0,
            },
            "jobs": [{"id": 1}],
        })
        .to_string(),
    )
    .unwrap();
    let error = RenderQueue::open(&path, policy()).unwrap_err();
    assert!(error.contains("job 1"), "refusal: {error}");

    // A stale temporary left by a write that never finished is cleaned on
    // open, and the intact checkpoint beside it is read.
    let good = scratch.file("good.json");
    let movie = source(&scratch, "movie.mkv", 128);
    let mut queue = RenderQueue::open(&good, policy()).unwrap();
    queue.enqueue(&movie, preset("main", ".mp4"), 1).unwrap();
    let stale = scratch.file("good.json.tmp-1-2-3");
    fs::write(&stale, "half-written").unwrap();
    drop(queue);
    let reloaded = RenderQueue::open(&good, policy()).unwrap();
    assert!(!stale.exists());
    assert_eq!(reloaded.counts().queued, 1);
}

/// A checkpoint whose rename cannot land leaves the target in place and no
/// half-written temporary behind.
#[test]
fn a_checkpoint_that_cannot_land_leaves_the_target_and_no_wreckage() {
    let scratch = Scratch::new("atomic");
    let path = scratch.file(CHECKPOINT_FILE);
    let movie = source(&scratch, "movie.mkv", 128);
    let mut queue = RenderQueue::open(&path, policy()).unwrap();
    queue.enqueue(&movie, preset("main", ".mp4"), 1).unwrap();
    assert!(path.is_file());

    // Make the target unwritable by a rename: a directory stands in its place.
    fs::remove_file(&path).unwrap();
    fs::create_dir(&path).unwrap();
    let error = queue.checkpoint().unwrap_err();
    assert!(
        error.contains(&path.display().to_string()),
        "failure: {error}"
    );
    assert!(path.is_dir());
    // The failed write leaves no half-written temporary behind.
    let leftovers: Vec<PathBuf> = fs::read_dir(&scratch.0)
        .unwrap()
        .flatten()
        .map(|entry| entry.path())
        .filter(|path| {
            path.file_name()
                .unwrap()
                .to_string_lossy()
                .starts_with("render-queue.json.tmp-")
        })
        .collect();
    assert!(leftovers.is_empty());
}

/// The telemetry: no measurement before the first completion, the exact
/// moving average over equal durations, the ETA in waves of the average
/// pushed by the latest retry deadline, and the throughput over the measured
/// span.
#[test]
fn telemetry_reports_eta_and_throughput() {
    let scratch = Scratch::new("telemetry");
    let movie = source(&scratch, "movie.mkv", 128);
    let mut queue = RenderQueue::open(scratch.file(CHECKPOINT_FILE), policy()).unwrap();

    // No measurement yet: no average, no ETA, no throughput.
    let a = queue.enqueue(&movie, preset("main", ".mp4"), 1).unwrap();
    let b = queue.enqueue(&movie, preset("main", ".mp4"), 1).unwrap();
    let c = queue.enqueue(&movie, preset("main", ".mp4"), 1).unwrap();
    assert!(queue.average_duration().is_none());
    assert!(queue.eta(at(BASE)).is_none());
    assert!(queue.throughput_per_hour().is_none());

    let t0 = at(BASE);
    assert_eq!(queue.dispatch(t0).unwrap(), vec![a, b]);
    queue.complete(a, t0, Duration::from_millis(1000)).unwrap();
    queue
        .complete(b, t0 + Duration::from_secs(4), Duration::from_millis(1000))
        .unwrap();

    // Equal durations keep the moving average exact.
    assert_eq!(queue.average_duration(), Some(Duration::from_millis(1000)));
    // One job remains and there are two slots: one wave of the average.
    assert_eq!(
        queue.eta(t0 + Duration::from_secs(4)),
        Some(Duration::from_millis(1000))
    );
    // Throughput: two jobs over the four-second span from the first dispatch.
    assert_eq!(queue.throughput_per_hour(), Some(1800.0));

    // A waiting job pushes the ETA to its deadline plus one average duration:
    // the job waits the 100 ms base delay, so the bound is 100 + 1000 ms.
    assert_eq!(
        queue.dispatch(t0 + Duration::from_secs(4)).unwrap(),
        vec![c]
    );
    queue
        .fail(c, t0 + Duration::from_secs(4), "render failed")
        .unwrap();
    assert_eq!(
        queue.eta(t0 + Duration::from_secs(4)),
        Some(Duration::from_millis(1100))
    );

    // With every job finished the estimate ends.
    let resumed = t0 + Duration::from_secs(4) + Duration::from_millis(100);
    assert_eq!(queue.dispatch(resumed).unwrap(), vec![c]);
    queue
        .complete(c, resumed, Duration::from_millis(1000))
        .unwrap();
    assert!(queue.eta(resumed).is_none());
}
// ---------------------------------------------------------------------------
// The pool
// ---------------------------------------------------------------------------

/// The manifest that belongs to an output file.
fn manifest_of(output: &Path) -> PathBuf {
    PathBuf::from(format!("{}.manifest.json", output.display()))
}

fn wave(scratch: &Scratch, name: &str) -> PathBuf {
    let path = scratch.file(name);
    let mut bytes = Vec::new();
    let samples = 48_000u32;
    bytes.extend_from_slice(b"RIFF");
    bytes.extend_from_slice(&(36 + samples * 2).to_le_bytes());
    bytes.extend_from_slice(b"WAVEfmt ");
    bytes.extend_from_slice(&16u32.to_le_bytes());
    bytes.extend_from_slice(&1u16.to_le_bytes());
    bytes.extend_from_slice(&1u16.to_le_bytes());
    bytes.extend_from_slice(&48_000u32.to_le_bytes());
    bytes.extend_from_slice(&96_000u32.to_le_bytes());
    bytes.extend_from_slice(&2u16.to_le_bytes());
    bytes.extend_from_slice(&16u16.to_le_bytes());
    bytes.extend_from_slice(b"data");
    bytes.extend_from_slice(&(samples * 2).to_le_bytes());
    for n in 0..samples {
        let sample = ((n % 100) as i16 - 50) * 200;
        bytes.extend_from_slice(&sample.to_le_bytes());
    }
    fs::write(&path, bytes).unwrap();
    path
}

/// The public render operation runs real media work and writes its manifest.
#[test]
fn the_pool_runs_the_jobs_at_once_and_writes_their_output() {
    let scratch = Scratch::new("pool");
    let mut outputs = Vec::new();
    for index in 0..4 {
        let movie = wave(&scratch, &format!("movie-{index}.wav"));
        let output = scratch.file(&format!("movie-{index}.master.wav"));
        let request = json!({"action":"submit","source":movie,"output":output,"workers":4});
        let result = std::process::Command::new(env!("CARGO_BIN_EXE_disc-library"))
            .arg("--render-queue")
            .arg(request.to_string())
            .env("DISC_LIBRARY_DATA", &scratch.0)
            .output()
            .unwrap();
        assert!(
            result.status.success(),
            "{}",
            String::from_utf8_lossy(&result.stderr)
        );
        outputs.push(output);
    }
    let result = std::process::Command::new(env!("CARGO_BIN_EXE_disc-library"))
        .arg("--render-queue")
        .arg(r#"{"action":"run","workers":4}"#)
        .env("DISC_LIBRARY_DATA", &scratch.0)
        .output()
        .unwrap();
    assert!(
        result.status.success(),
        "{}",
        String::from_utf8_lossy(&result.stderr)
    );
    let response: Value = serde_json::from_slice(&result.stdout).unwrap();
    assert_eq!(response["jobs"].as_array().unwrap().len(), 4);
    for job in response["jobs"].as_array().unwrap() {
        assert_eq!(job["state"], "completed");
        assert_eq!(job["workers"], 4);
        assert!(job["frames"].as_u64().unwrap() > 0);
    }
    for output in outputs {
        assert!(
            fs::metadata(&output).unwrap().len() > 44,
            "the output holds audio frames"
        );
        assert!(manifest_of(&output).exists());
    }
}

/// The handler that ships with the module writes the output and the manifest
/// that records what it did, and the manifest names no machine and no
/// person.
#[test]
fn the_pool_writes_the_output_and_the_manifest() {
    let scratch = Scratch::new("manifest");
    let movie = wave(&scratch, "movie.wav");
    let output = scratch.file("movie.preview.wav");
    let request = json!({"source":movie,"output":output,"workers":2});
    let result = std::process::Command::new(env!("CARGO_BIN_EXE_disc-library"))
        .arg("--render-queue")
        .arg(request.to_string())
        .env("DISC_LIBRARY_DATA", &scratch.0)
        .output()
        .unwrap();
    assert!(
        result.status.success(),
        "{}",
        String::from_utf8_lossy(&result.stderr)
    );
    assert!(
        fs::metadata(&output).unwrap().len() > 44,
        "the audio render contains frames"
    );

    let manifest = manifest_of(&output);
    assert!(manifest.exists(), "the job wrote {}", manifest.display());
    let document: Value = serde_json::from_str(&fs::read_to_string(&manifest).unwrap()).unwrap();
    assert!(document["job"].as_u64().unwrap() > 0);
    assert_eq!(document["preset"], json!("audio"));
    assert!(document["audio_frames"].as_u64().unwrap() > 0);
    assert_eq!(
        document["output_bytes"],
        json!(fs::metadata(&output).unwrap().len())
    );
    assert_eq!(
        document["output_sha256"].as_str().unwrap().len(),
        64,
        "the manifest carries the digest of the output"
    );
    let mut keys: Vec<&String> = document.as_object().unwrap().keys().collect();
    keys.sort();
    assert_eq!(
        keys,
        vec![
            "audio_frames",
            "job",
            "output",
            "output_bytes",
            "output_sha256",
            "preset",
            "source",
        ],
        "the manifest carries the work and nothing that names the machine"
    );
}

/// A job that is called off stops and settles as a cancelled job.
#[test]
fn the_pool_calls_a_job_off() {
    let scratch = Scratch::new("cancel");
    let movie = wave(&scratch, "movie.wav");
    let pool = RenderExecutor::open(
        scratch.file(CHECKPOINT_FILE),
        policy(),
        HandlerRegistry::new(),
    )
    .unwrap();
    let running = pool
        .enqueue(&movie, preset("audio", ".master.wav"), 0)
        .unwrap();
    let waiting = pool
        .enqueue(&movie, preset("audio", ".master.wav"), 0)
        .unwrap();
    assert_eq!(pool.cancel_all(), 2);

    for id in [running, waiting] {
        let job = pool.get(id).expect("the job");
        assert_eq!(
            job.state,
            JobState::Cancelled,
            "job {id} settled as cancelled"
        );
    }
    assert_eq!(
        pool.counts().cancelled,
        2,
        "the queue counted the cancelled jobs"
    );
    assert_eq!(
        pool.counts().waiting,
        0,
        "the cancelled jobs were not rescheduled"
    );
}

/// The pool stops the workers and puts the work it did not run back on the
/// queue.
#[test]
fn the_pool_stops_and_leaves_the_work_it_did_not_run() {
    let scratch = Scratch::new("shutdown");
    let movie = wave(&scratch, "movie.wav");
    let mut pool = RenderExecutor::open(
        scratch.file(CHECKPOINT_FILE),
        policy(),
        HandlerRegistry::new(),
    )
    .unwrap();
    let id = pool
        .enqueue(&movie, preset("audio", ".master.wav"), 0)
        .unwrap();
    pool.shutdown();
    assert_eq!(pool.workers(), 0, "the workers stopped");
    let job = pool.get(id).expect("the job");
    assert_ne!(
        job.state,
        JobState::Completed,
        "the job that was called off did not finish"
    );
}
/// The real handler retries an unavailable source and observes cross-process cancellation.
#[test]
fn the_pool_runs_a_failed_job_again() {
    for cancel in [false, true] {
        let scratch = Scratch::new("retry");
        let source = wave(&scratch, "recording.wav");
        let output = scratch.file("master.wav");
        let hidden = scratch.file("offline.wav");
        let command = |action: &str, args: Value| {
            let mut cmd = std::process::Command::new(env!("CARGO_BIN_EXE_disc-library"));
            cmd.env("DISC_LIBRARY_DATA", &scratch.0).args([
                "--render-queue",
                action,
                &args.to_string(),
            ]);
            cmd
        };
        let call = |action: &str, args: Value| {
            let response = command(action, args).output().unwrap();
            assert!(
                response.status.success(),
                "{}",
                String::from_utf8_lossy(&response.stderr)
            );
            serde_json::from_slice::<Value>(&response.stdout).unwrap()
        };
        let job = call("submit", json!({"source":source,"output":output}));
        let query = json!({"id":job["id"]});
        fs::rename(&source, &hidden).unwrap();
        let mut run = command("run", json!({"workers":1,"base_ms":1000,"max_attempts":2}))
            .stdout(std::process::Stdio::piped())
            .stderr(std::process::Stdio::piped())
            .spawn()
            .unwrap();
        let run_stderr = run.stderr.take().map(|mut pipe| {
            std::thread::spawn(move || {
                use std::io::Read;
                let mut drained = Vec::new();
                let _ = pipe.read_to_end(&mut drained);
                drained
            })
        });
        let deadline = std::time::Instant::now() + Duration::from_secs(10);
        loop {
            let status = call("status", query.clone());
            if status["state"] == "waiting" {
                assert_eq!(status["attempts"], 1);
                assert!(status["error"].as_str().unwrap().contains("recording.wav"));
                break;
            }
            assert!(std::time::Instant::now() < deadline, "{status}");
            std::thread::sleep(Duration::from_millis(10));
        }
        if cancel {
            let result = call("cancel", query.clone());
            assert_eq!(result["state"], "cancelling");
        }
        fs::rename(&hidden, &source).unwrap();
        let result = run.wait_with_output().unwrap();
        let stderr = run_stderr
            .and_then(|handle| handle.join().ok())
            .unwrap_or_default();
        assert!(
            result.status.success(),
            "{}",
            String::from_utf8_lossy(&stderr)
        );
        let status = call("status", query);
        assert_eq!(status["attempts"], 1);
        if cancel {
            assert_eq!(status["state"], "cancelled");
            assert!(!output.exists());
        } else {
            assert_eq!(status["state"], "completed");
            assert_eq!(status["frames"], 48000);
            let bytes = fs::read(&output).unwrap();
            assert_eq!(&bytes[..4], b"RIFF");
            assert_eq!(u16::from_le_bytes(bytes[34..36].try_into().unwrap()), 24);
            assert!(bytes.len() >= 48_000 * 3);
        }
    }
}
