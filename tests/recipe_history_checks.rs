//! Checks for the local recipe history: the planner warm start, override
//! learning, persistence without identity, inspect, reset, the class diff and
//! the on-disk file fingerprint.
//!
//! The module under test is included directly from the product source, the
//! same way the product wires it.

#[path = "../src/recipe_history.rs"]
mod recipe_history;

use recipe_history::{
    file_fingerprint, source_fingerprint, FORMAT_MARKER, PARAMETER_NAMES, JobOutcome, Recipe,
    RecipeHistory, WarmBasis, WarmStart,
};
use serde_json::{json, Value};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

/// Source families. Fingerprints that differ only in low bytes belong to one
/// class; the anchors below are far apart in the fingerprint space, so each
/// family forms its own class.
const ANCHOR_A: u64 = 0x1122_3344_5566_7788;
const ANCHOR_B: u64 = 0x99AA_BBCC_DDEE_FF00;
const FAR_C: u64 = 0xCAFE_BABE_DECA_FEBE;
const FAR_D: u64 = 0x0123_4567_89AB_CDEF;
const OUTLIER_E: u64 = 0xFEDC_BA98_7654_3210;
const OUTLIER_F: u64 = 0x1357_9BDF_2468_ACE0;

fn recipe(
    height: u32,
    bitrate_kbps: u32,
    denoise: f64,
    sharpen: f64,
    deband: f64,
    stabilize: f64,
) -> Recipe {
    Recipe {
        height,
        bitrate_kbps,
        denoise,
        sharpen,
        deband,
        stabilize,
    }
}

fn truth_a1() -> Recipe {
    recipe(1080, 8000, 0.75, 0.60, 0.50, 0.35)
}

fn truth_a2() -> Recipe {
    recipe(1080, 8000, 0.76, 0.59, 0.51, 0.34)
}

fn truth_b1() -> Recipe {
    recipe(2160, 16000, 0.66, 0.55, 0.45, 0.25)
}

fn truth_b2() -> Recipe {
    recipe(2160, 16000, 0.67, 0.54, 0.46, 0.25)
}

fn truth_c() -> Recipe {
    recipe(1080, 8000, 0.70, 0.55, 0.45, 0.30)
}

fn truth_outlier() -> Recipe {
    recipe(2160, 4000, 0.10, 0.05, 0.10, 0.05)
}

fn near(left: f64, right: f64) -> bool {
    (left - right).abs() < 1e-9
}

fn same_recipe(left: &Recipe, right: &Recipe) -> bool {
    left.height == right.height
        && left.bitrate_kbps == right.bitrate_kbps
        && near(left.denoise, right.denoise)
        && near(left.sharpen, right.sharpen)
        && near(left.deband, right.deband)
        && near(left.stabilize, right.stabilize)
}

/// One simulated job: warm the planner from history, then record the result.
fn run_job(
    history: &mut RecipeHistory,
    fingerprint: u64,
    truth: Recipe,
    quality_delta: f64,
) -> (WarmStart, JobOutcome) {
    let warm = history.warm_start(fingerprint);
    let outcome = history
        .record_job(fingerprint, warm.recipe, truth, quality_delta)
        .expect("the job records cleanly");
    (warm, outcome)
}

struct TempDir {
    path: PathBuf,
}

static TEMP_SEQ: AtomicUsize = AtomicUsize::new(0);

impl TempDir {
    fn new(label: &str) -> TempDir {
        let seq = TEMP_SEQ.fetch_add(1, Ordering::SeqCst);
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .subsec_nanos();
        let path = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("target")
            .join("recipe-history-scratch")
            .join(format!("{label}-{}-{seq}-{nanos}", std::process::id()));
        fs::create_dir_all(&path).unwrap();
        TempDir { path }
    }

    fn path(&self) -> &Path {
        &self.path
    }

    fn file(&self, name: &str) -> PathBuf {
        self.path.join(name)
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

/// Every string in the document is the format marker and every other leaf is a
/// number; no key carries an identity word.
fn assert_no_identity(value: &Value) {
    match value {
        Value::String(text) => assert_eq!(
            text,
            FORMAT_MARKER,
            "a non-numeric string leaked into the history file"
        ),
        Value::Number(_) => {}
        Value::Bool(flag) => panic!("the history file holds the boolean {flag}"),
        Value::Null => panic!("the history file holds a null"),
        Value::Array(items) => {
            for item in items {
                assert_no_identity(item);
            }
        }
        Value::Object(map) => {
            for (key, item) in map {
                let lower = key.to_lowercase();
                for token in [
                    "user",
                    "host",
                    "machine",
                    "author",
                    "name",
                    "path",
                    "time",
                    "date",
                    "stamp",
                    "serial",
                    "uuid",
                    "owner",
                    "creator",
                    "title",
                ] {
                    assert!(
                        !lower.contains(token),
                        "the key {key:?} carries the identity token {token:?}"
                    );
                }
                assert_no_identity(item);
            }
        }
    }
}

#[test]
fn source_fingerprints_are_deterministic_and_content_bound() {
    let first = source_fingerprint(b"a disc");
    assert_eq!(first, source_fingerprint(b"a disc"));
    for _ in 0..100 {
        assert_eq!(first, source_fingerprint(b"a disc"));
    }
    assert_ne!(first, source_fingerprint(b"a dice"));
    assert_ne!(first, source_fingerprint(b""));
    assert_eq!(source_fingerprint(b""), source_fingerprint(b""));
    // Fingerprinted sources feed the class machinery: identical content lands
    // in one class, different content in another.
    let mut history = RecipeHistory::new();
    let same = source_fingerprint(b"same source");
    let other = source_fingerprint(b"other source");
    run_job(&mut history, same, truth_a1(), 0.1);
    let (_, outcome) = run_job(&mut history, other, truth_b1(), 0.1);
    assert!(outcome.class_created);
    assert_eq!(history.inspect().class_count, 2);
}

#[test]
fn fingerprint_distance_groups_similar_sources_and_separates_distant_ones() {
    let mut history = RecipeHistory::new();
    let empty = history.warm_start(ANCHOR_A);
    assert_eq!(empty.basis, WarmBasis::ProductBaseline);
    assert!(empty.nearest_distance.is_infinite());
    assert!(same_recipe(&empty.recipe, &Recipe::baseline()));

    let near_fingerprint = ANCHOR_A + 1;
    let (_, first) = run_job(&mut history, ANCHOR_A, truth_a1(), 0.1);
    assert!(first.class_created);
    let (_, second) = run_job(&mut history, near_fingerprint, truth_a2(), 0.1);
    assert!(!second.class_created);
    assert_eq!(second.class_anchor, ANCHOR_A);

    // A source one byte away from the anchor is grounded by the class.
    let warm = history.warm_start(near_fingerprint);
    assert_eq!(warm.basis, WarmBasis::ClassConsensus);
    assert!(warm.nearest_distance < 0.05);
    assert_eq!(warm.class_anchor, Some(ANCHOR_A));
    assert_eq!(warm.supporting_records, 2);

    // A distant source opens its own class instead of joining.
    let (_, third) = run_job(&mut history, ANCHOR_B, truth_b1(), 0.1);
    assert!(third.class_created);
    assert_eq!(history.inspect().class_count, 2);

    // With history present but no class close enough, the nearest recorded job
    // grounds the warm start.
    let warm = history.warm_start(FAR_C);
    assert_eq!(warm.basis, WarmBasis::NearestRecord);
    assert!(warm.nearest_distance < 2.5);
    assert!(warm.class_anchor.is_none());
}

#[test]
fn a_single_override_never_shifts_a_class_default() {
    let mut history = RecipeHistory::new();
    let (warm, outcome) = run_job(&mut history, ANCHOR_A, truth_a1(), 0.1);
    assert_eq!(warm.basis, WarmBasis::ProductBaseline);
    assert!(outcome.overridden);
    assert_eq!(outcome.overridden_dimensions, 4);
    assert_eq!(outcome.consistent_observations, 1);
    assert!(!outcome.default_shifted);
    let report = history.inspect();
    let class = report
        .classes
        .iter()
        .find(|class| class.anchor == ANCHOR_A)
        .expect("the class exists");
    assert_eq!(class.observation_count, 1);
    assert!(!class.shifted);
    assert!(same_recipe(&class.default, &Recipe::baseline()));

    // A second class with its own single override is equally unmoved.
    let (_, outcome) = run_job(&mut history, ANCHOR_B, truth_b1(), 0.1);
    assert_eq!(outcome.consistent_observations, 1);
    assert!(!outcome.default_shifted);
    let report = history.inspect();
    let class = report
        .classes
        .iter()
        .find(|class| class.anchor == ANCHOR_B)
        .expect("the class exists");
    assert!(!class.shifted);
    assert!(same_recipe(&class.default, &Recipe::baseline()));
}

#[test]
fn two_consistent_overrides_shift_a_class_default() {
    let mut history = RecipeHistory::new();
    let (_, first) = run_job(&mut history, ANCHOR_A, truth_a1(), 0.1);
    assert!(!first.default_shifted);
    let (_, second) = run_job(&mut history, ANCHOR_A + 1, truth_a2(), 0.1);
    assert!(second.default_shifted);
    assert_eq!(second.consistent_observations, 2);
    let report = history.inspect();
    let class = report
        .classes
        .iter()
        .find(|class| class.anchor == ANCHOR_A)
        .expect("the class exists");
    let expected = recipe(1080, 8000, 0.755, 0.595, 0.505, 0.345);
    assert!(same_recipe(&class.default, &expected));
    assert!(class.shifted);
    assert_eq!(class.agreeing_observations, 2);
}

#[test]
fn conflicting_overrides_are_outliers_and_never_shift() {
    let mut history = RecipeHistory::new();
    let (_, first) = run_job(&mut history, ANCHOR_A, truth_a1(), 0.1);
    assert_eq!(first.consistent_observations, 1);
    // An override that pulls every strength the opposite way conflicts with
    // the first observation: it is recorded but never moves the default.
    let (_, outlier) = run_job(&mut history, ANCHOR_A + 1, truth_outlier(), 0.1);
    assert!(outlier.overridden);
    assert_eq!(outlier.consistent_observations, 1);
    assert!(!outlier.default_shifted);
    let report = history.inspect();
    let class = report
        .classes
        .iter()
        .find(|class| class.anchor == ANCHOR_A)
        .expect("the class exists");
    assert!(same_recipe(&class.default, &Recipe::baseline()));
    assert_eq!(class.agreeing_observations, 0);
    // A later override that agrees with the first still shifts the default.
    let (_, third) = run_job(&mut history, ANCHOR_A + 2, truth_a2(), 0.1);
    assert_eq!(third.consistent_observations, 2);
    assert!(third.default_shifted);
}

#[test]
fn replayed_jobs_show_overrides_decreasing_on_similar_sources() {
    let mut history = RecipeHistory::new();
    // Eleven jobs on one source family, six on another, two lone sources and
    // two outliers: twenty-one jobs in all.
    let mut jobs: Vec<(u64, Recipe)> = Vec::new();
    for index in 0..11u64 {
        jobs.push((
            ANCHOR_A + index,
            if index % 2 == 0 {
                truth_a1()
            } else {
                truth_a2()
            },
        ));
    }
    for index in 0..6u64 {
        jobs.push((
            ANCHOR_B + index,
            if index % 2 == 0 {
                truth_b1()
            } else {
                truth_b2()
            },
        ));
    }
    jobs.push((FAR_C, truth_c()));
    jobs.push((FAR_D, truth_c()));
    jobs.push((OUTLIER_E, truth_outlier()));
    jobs.push((OUTLIER_F, truth_outlier()));
    assert_eq!(jobs.len(), 21);

    let mut warm_starts = Vec::new();
    let mut outcomes = Vec::new();
    for (index, (fingerprint, truth)) in jobs.iter().enumerate() {
        let quality_delta = 0.1 + 0.001 * index as f64;
        let (warm, outcome) = run_job(&mut history, *fingerprint, *truth, quality_delta);
        warm_starts.push(warm);
        outcomes.push(outcome);
    }

    // The first job of family A starts from the product baseline and is
    // corrected in four dimensions.
    assert_eq!(warm_starts[0].basis, WarmBasis::ProductBaseline);
    assert!(outcomes[0].overridden);
    assert_eq!(outcomes[0].overridden_dimensions, 4);
    assert!(outcomes[0].class_created);
    assert_eq!(outcomes[0].consistent_observations, 1);
    assert!(!outcomes[0].default_shifted);

    // The second consistent override shifts the family A default.
    assert!(!outcomes[1].class_created);
    assert_eq!(outcomes[1].class_anchor, ANCHOR_A);
    assert_eq!(outcomes[1].consistent_observations, 2);
    assert!(outcomes[1].default_shifted);
    let report = history.inspect();
    let class_a = report
        .classes
        .iter()
        .find(|class| class.anchor == ANCHOR_A)
        .expect("class A exists");
    assert!(class_a.shifted);
    assert_eq!(class_a.observation_count, 2);
    assert_eq!(class_a.agreeing_observations, 2);
    let expected_a = recipe(1080, 8000, 0.755, 0.595, 0.505, 0.345);
    assert!(same_recipe(&class_a.default, &expected_a));

    // From the third job on, the warmed planner already matches the user's
    // corrections: manual overrides on similar jobs decrease to zero.
    for index in 2..11 {
        assert_eq!(warm_starts[index].basis, WarmBasis::ClassConsensus);
        assert!(warm_starts[index].nearest_distance < 0.05);
        assert!(!outcomes[index].overridden);
        assert_eq!(outcomes[index].overridden_dimensions, 0);
    }
    let family_a: Vec<usize> = outcomes[..11]
        .iter()
        .map(|outcome| outcome.overridden_dimensions)
        .collect();
    for window in family_a.windows(2) {
        assert!(
            window[1] <= window[0],
            "overrides increased within family A: {family_a:?}"
        );
    }
    assert_eq!(family_a[10], 0);

    // Family B learns independently, to its own different default.
    assert!(outcomes[11].class_created);
    assert!(outcomes[12].default_shifted);
    assert_eq!(outcomes[12].consistent_observations, 2);
    let class_b = report
        .classes
        .iter()
        .find(|class| class.anchor == ANCHOR_B)
        .expect("class B exists");
    let expected_b = recipe(2160, 16000, 0.665, 0.545, 0.455, 0.25);
    assert!(same_recipe(&class_b.default, &expected_b));
    for index in 13..17 {
        assert_eq!(outcomes[index].overridden_dimensions, 0);
    }
    let family_b: Vec<usize> = outcomes[11..17]
        .iter()
        .map(|outcome| outcome.overridden_dimensions)
        .collect();
    for window in family_b.windows(2) {
        assert!(
            window[1] <= window[0],
            "overrides increased within family B: {family_b:?}"
        );
    }
    assert!(!same_recipe(&class_a.default, &class_b.default));

    // The lone sources and the outliers open classes of their own and never
    // shift their defaults from a single observation.
    assert_eq!(report.class_count, 6);
    for anchor in [FAR_C, FAR_D, OUTLIER_E, OUTLIER_F] {
        let class = report
            .classes
            .iter()
            .find(|class| class.anchor == anchor)
            .expect("the class exists");
        assert!(!class.shifted);
        assert!(same_recipe(&class.default, &Recipe::baseline()));
        assert!(class.observation_count <= 1);
    }
    assert_eq!(outcomes[19].class_anchor, OUTLIER_E);
    assert!(!outcomes[19].default_shifted);
    assert_eq!(outcomes[20].class_anchor, OUTLIER_F);
    assert!(!outcomes[20].default_shifted);
    // At least one job was grounded by the nearest recorded job rather than a
    // class or the baseline.
    assert!(warm_starts
        .iter()
        .any(|warm| warm.basis == WarmBasis::NearestRecord));

    // Every measured quality delta is stored verbatim.
    let records = history.records();
    assert_eq!(records.len(), 21);
    for (index, record) in records.iter().enumerate() {
        assert!(near(record.quality_delta, 0.1 + 0.001 * index as f64));
    }
}

#[test]
fn persisted_files_carry_zero_identity_fields() {
    let temp = TempDir::new("identity");
    let mut history = RecipeHistory::new();
    run_job(&mut history, ANCHOR_A, truth_a1(), 0.12);
    run_job(&mut history, ANCHOR_A + 1, truth_a2(), 0.14);
    run_job(&mut history, ANCHOR_B, truth_b1(), -0.05);
    let file = temp.file("history.json");
    history.save(&file).expect("the history saves");
    // The crash-safe write leaves only the history file behind.
    let entries: Vec<String> = fs::read_dir(temp.path())
        .unwrap()
        .map(|entry| entry.unwrap().file_name().to_string_lossy().into_owned())
        .collect();
    assert_eq!(entries, vec!["history.json".to_owned()]);

    let text = fs::read_to_string(&file).expect("the file reads back");
    assert_eq!(text.matches(FORMAT_MARKER).count(), 1);
    assert!(!text.contains('/'), "a persisted path leaked into the file");
    let document: Value = serde_json::from_str(&text).expect("the file parses");
    assert_no_identity(&document);

    let loaded = RecipeHistory::load(&file).expect("the file loads");
    let before = history.inspect();
    let after = loaded.inspect();
    assert_eq!(before.record_count, after.record_count);
    assert_eq!(before.class_count, after.class_count);
    for (left, right) in before.classes.iter().zip(after.classes.iter()) {
        assert_eq!(left.anchor, right.anchor);
        assert!(same_recipe(&left.default, &right.default));
        assert_eq!(left.observation_count, right.observation_count);
        assert_eq!(left.agreeing_observations, right.agreeing_observations);
        assert_eq!(left.shifted, right.shifted);
    }
    for (left, right) in history.records().iter().zip(loaded.records().iter()) {
        assert_eq!(left.fingerprint, right.fingerprint);
        assert!(same_recipe(&left.parameters, &right.parameters));
        assert!(near(left.quality_delta, right.quality_delta));
    }
    let warm_before = history.warm_start(ANCHOR_A + 1);
    let warm_after = loaded.warm_start(ANCHOR_A + 1);
    assert_eq!(warm_before.basis, warm_after.basis);
    assert!(same_recipe(&warm_before.recipe, &warm_after.recipe));
    assert_eq!(warm_before.class_anchor, warm_after.class_anchor);
    assert!(near(warm_before.nearest_distance, warm_after.nearest_distance));
}

#[test]
fn load_refuses_an_unrecognized_format_marker() {
    let temp = TempDir::new("marker");
    let wrong = temp.file("wrong.json");
    fs::write(
        &wrong,
        "{\"format\": \"something-else\", \"records\": [], \"classes\": []}",
    )
    .unwrap();
    let error = RecipeHistory::load(&wrong).expect_err("a foreign marker is refused");
    assert!(
        error.contains("unrecognized"),
        "the error names the problem: {error}"
    );

    let missing = temp.file("missing.json");
    fs::write(&missing, "{\"records\": [], \"classes\": []}").unwrap();
    assert!(RecipeHistory::load(&missing).is_err());

    let garbage = temp.file("garbage.json");
    fs::write(&garbage, "not json at all").unwrap();
    assert!(RecipeHistory::load(&garbage).is_err());

    let broken = temp.file("broken.json");
    fs::write(
        &broken,
        "{\"format\": \"disc-recipe-history\", \"records\": [{\"quality_delta\": 0.1, \
         \"parameters\": {\"height\": 1080, \"bitrate_kbps\": 8000, \"denoise\": 0.5, \
         \"sharpen\": 0.3, \"deband\": 0.2, \"stabilize\": 0.1}}], \"classes\": []}",
    )
    .unwrap();
    assert!(
        RecipeHistory::load(&broken).is_err(),
        "a record without a fingerprint is refused"
    );

    assert!(RecipeHistory::load(&temp.file("absent.json")).is_err());
}

#[test]
fn reset_clears_history_and_restores_the_baseline() {
    let mut history = RecipeHistory::new();
    run_job(&mut history, ANCHOR_A, truth_a1(), 0.1);
    run_job(&mut history, ANCHOR_A + 1, truth_a2(), 0.1);
    let report = history.inspect();
    assert_eq!(report.record_count, 2);
    assert!(report.classes[0].shifted);

    history.reset();
    let report = history.inspect();
    assert_eq!(report.record_count, 0);
    assert_eq!(report.class_count, 0);
    assert!(history.records().is_empty());
    let warm = history.warm_start(ANCHOR_A);
    assert_eq!(warm.basis, WarmBasis::ProductBaseline);
    assert!(same_recipe(&warm.recipe, &Recipe::baseline()));
    assert!(warm.nearest_distance.is_infinite());

    // A saved and reloaded empty history stays empty.
    let temp = TempDir::new("reset");
    let file = temp.file("history.json");
    history.save(&file).expect("the empty history saves");
    let loaded = RecipeHistory::load(&file).expect("the empty history loads");
    assert_eq!(loaded.inspect().record_count, 0);
    assert_eq!(loaded.inspect().class_count, 0);

    // The next job starts from the product baseline again.
    let (_, outcome) = run_job(&mut history, ANCHOR_A, truth_a1(), 0.1);
    assert!(outcome.class_created);
    assert_eq!(outcome.consistent_observations, 1);
    assert!(!outcome.default_shifted);
    let report = history.inspect();
    assert!(same_recipe(&report.classes[0].default, &Recipe::baseline()));
}

#[test]
fn measured_values_are_stored_verbatim() {
    let mut history = RecipeHistory::new();
    let fingerprint = source_fingerprint(b"measured source");
    history
        .record_job(fingerprint, Recipe::baseline(), truth_a1(), -0.25)
        .expect("the job records");
    history
        .record_job(fingerprint, truth_a1(), truth_a1(), 0.0)
        .expect("the job records");
    let records = history.records();
    assert_eq!(records[0].fingerprint, fingerprint);
    assert!(near(records[0].quality_delta, -0.25));
    assert!(near(records[1].quality_delta, 0.0));
    assert!(same_recipe(&records[0].parameters, &truth_a1()));

    let temp = TempDir::new("verbatim");
    let file = temp.file("history.json");
    history.save(&file).expect("the history saves");
    let loaded = RecipeHistory::load(&file).expect("the history loads");
    let records = loaded.records();
    assert_eq!(records.len(), 2);
    assert_eq!(records[0].fingerprint, fingerprint);
    assert!(near(records[0].quality_delta, -0.25));
    assert!(near(records[1].quality_delta, 0.0));
}

#[test]
fn non_finite_numbers_are_refused() {
    let mut bad = recipe(1080, 8000, f64::NAN, 0.3, 0.2, 0.1);
    assert!(bad.validate().is_err());
    bad.denoise = f64::INFINITY;
    assert!(bad.validate().is_err());
    let good = Recipe::baseline();
    assert!(good.validate().is_ok());

    let mut history = RecipeHistory::new();
    assert!(history
        .record_job(ANCHOR_A, bad, Recipe::baseline(), 0.1)
        .is_err());
    assert!(history
        .record_job(ANCHOR_A, Recipe::baseline(), bad, 0.1)
        .is_err());
    assert!(history
        .record_job(ANCHOR_A, Recipe::baseline(), Recipe::baseline(), f64::NAN)
        .is_err());
    assert!(history
        .record_job(ANCHOR_A, Recipe::baseline(), Recipe::baseline(), f64::INFINITY)
        .is_err());
    assert!(history.records().is_empty());
}

#[test]
fn grounded_context_is_deterministic_numeric_and_grounded() {
    let mut history = RecipeHistory::new();
    run_job(&mut history, ANCHOR_A, truth_a1(), 0.12);
    run_job(&mut history, ANCHOR_A + 1, truth_a2(), 0.14);

    let context = history.grounded_context(ANCHOR_A + 1);
    assert_eq!(context, history.grounded_context(ANCHOR_A + 1));
    assert!(context.contains("Recipe history grounding"));
    assert!(context.contains("Recorded jobs: 2"));
    assert!(context.contains("Classes: 1"));
    assert!(context.contains("Warm start basis: class consensus"));
    assert!(context.contains("Class default: height 1080, bitrate 8000, denoise 0.75"));
    assert!(context.contains("Override observations: 2"));
    assert!(!context.contains('/'));
    assert!(!context.contains('@'));
    assert_eq!(PARAMETER_NAMES.len(), 6);

    // A fingerprint no class covers is grounded by the nearest recorded job.
    let distant = history.grounded_context(FAR_C);
    assert!(distant.contains("Warm start basis: nearest recorded job"));

    // The context tracks the measured history: a third job changes it.
    run_job(&mut history, ANCHOR_A + 2, truth_a1(), 0.16);
    assert_ne!(context, history.grounded_context(ANCHOR_A + 1));
}

#[test]
fn the_file_fingerprint_is_the_size_and_window_shape_the_product_records() {
    // The on-disk fingerprint of a small source is the length prefix and the
    // whole file, hashed together: the shape the product records a finished
    // job under, so a warm start on the same source meets that record.
    let temp = TempDir::new("file-fingerprint");
    let source = temp.file("source.bin");
    let bytes = b"a disc";
    fs::write(&source, bytes).expect("the source writes");
    let mut windowed = bytes.len().to_be_bytes().to_vec();
    windowed.extend_from_slice(bytes);
    assert_eq!(
        file_fingerprint(&source).expect("the file fingerprints"),
        source_fingerprint(&windowed)
    );
    // The fingerprint is deterministic and bound to the file's content.
    assert_eq!(
        file_fingerprint(&source).expect("the file fingerprints"),
        source_fingerprint(&windowed)
    );
    fs::write(&source, b"a dice").expect("the source rewrites");
    let mut windowed = 6u64.to_be_bytes().to_vec();
    windowed.extend_from_slice(b"a dice");
    assert_eq!(
        file_fingerprint(&source).expect("the file fingerprints"),
        source_fingerprint(&windowed)
    );
    // A source that is not there is refused, not silently zero.
    assert!(file_fingerprint(&temp.file("absent.bin")).is_err());
}

#[test]
fn the_class_diff_reports_every_class_and_the_json_reports_the_same_facts() {
    // One class learns to a shifted default from two consistent overrides;
    // one distant source keeps the baseline. The diff reports both, ordered
    // by anchor, with the counts, the baseline, the first override and the
    // learned default behind each class.
    let mut history = RecipeHistory::new();
    run_job(&mut history, ANCHOR_A, truth_a1(), 0.1);
    run_job(&mut history, ANCHOR_A + 1, truth_a2(), 0.1);
    run_job(&mut history, ANCHOR_B, truth_b1(), 0.1);
    let diffs = history.diff();
    assert_eq!(diffs.len(), 2);
    assert!(diffs[0].anchor < diffs[1].anchor);

    let (a, b) = (&diffs[0], &diffs[1]);
    assert_eq!(a.anchor, ANCHOR_A);
    assert_eq!(a.records, 2);
    assert_eq!(a.overrides, 2);
    assert!(same_recipe(&a.baseline, &Recipe::baseline()));
    assert!(same_recipe(
        a.first_override.as_ref().expect("the first override exists"),
        &truth_a1()
    ));
    assert!(same_recipe(
        &a.learned,
        &recipe(1080, 8000, 0.755, 0.595, 0.505, 0.345)
    ));
    assert!(a.changed);

    assert_eq!(b.anchor, ANCHOR_B);
    assert_eq!(b.records, 1);
    assert_eq!(b.overrides, 1);
    assert!(same_recipe(&b.baseline, &Recipe::baseline()));
    assert!(same_recipe(
        b.first_override.as_ref().expect("the first override exists"),
        &truth_b1()
    ));
    assert!(same_recipe(&b.learned, &Recipe::baseline()));
    assert!(!b.changed);

    // The JSON carries the same facts as the struct.
    let json = a.to_json();
    assert_eq!(json["anchor"], json!(ANCHOR_A));
    assert_eq!(json["records"], json!(2));
    assert_eq!(json["overrides"], json!(2));
    assert_eq!(json["changed"], json!(true));
    assert_eq!(json["baseline"]["denoise"], json!(0.5));
    assert!(near(json["learned"]["denoise"].as_f64().unwrap(), 0.755));
    assert!(near(
        json["first_override"]["denoise"].as_f64().unwrap(),
        0.75
    ));
    let json_b = b.to_json();
    assert_eq!(json_b["changed"], json!(false));
    assert!(near(json_b["learned"]["denoise"].as_f64().unwrap(), 0.5));
    assert!(json_b["first_override"].is_object());

    // A job delivered exactly at the product baseline opens a class without
    // any override: its diff carries no first override and nothing changed.
    let mut plain = RecipeHistory::new();
    run_job(&mut plain, ANCHOR_A, Recipe::baseline(), 0.0);
    let diffs = plain.diff();
    assert_eq!(diffs.len(), 1);
    assert_eq!(diffs[0].records, 1);
    assert_eq!(diffs[0].overrides, 0);
    assert!(diffs[0].first_override.is_none());
    assert!(diffs[0].to_json()["first_override"].is_null());
    assert!(!diffs[0].changed);
}