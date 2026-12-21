//! Local recipe history for the disc library.
//!
//! Every completed job leaves one record: a numeric source fingerprint, the
//! recipe parameters that ran, and the measured quality delta. Nothing else is
//! stored - no paths, titles, user, machine or author fields (R16). The records
//! answer two consumers:
//!
//! * the deterministic planner is warmed by a nearest-neighbor lookup over the
//!   recorded fingerprints, so no job needs a model per job (R18);
//! * an optional AI peer receives the grounded history summary and may propose
//!   refinements; the deterministic engine stays the authority (R13).
//!
//! Override learning: similar sources form a class and each class carries a
//! default recipe. The default shifts only after at least two consistent user
//! overrides - a single outlier never moves it. Inspect and reset are supported.
//! Every recording and every reset leaves a step in a bounded undo and redo
//! ledger, so a change the library made by accident can be put back and put
//! away again. The persisted file carries a readable format marker and numeric
//! values only (R21).

use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
use std::fs;
use std::path::Path;

/// The readable format marker every persisted history file carries.
pub const FORMAT_MARKER: &str = "disc-recipe-history";

/// The number of ledger steps kept when nothing says otherwise.
///
/// The ledger is bounded because every step carries a whole history: an
/// unbounded ledger would grow with the number of jobs ever recorded rather
/// than with the number of changes a person can still walk back.
pub const LEDGER_DEPTH: usize = 32;

/// The parameter dimensions of a recipe, in fixed order.
pub const PARAMETER_NAMES: [&str; 6] = [
    "height",
    "bitrate",
    "denoise",
    "sharpen",
    "deband",
    "stabilize",
];

/// Fingerprints within this vector distance belong to the same class. The
/// byte-expanded fingerprint space separates unrelated sources by roughly one
/// full distance unit, so a quarter unit admits closely matching sources while
/// keeping unrelated ones apart.
const CLASS_RADIUS: f64 = 0.25;

/// Per-dimension agreement tolerances, on the normalized recipe vector: a
/// height inside plus or minus one hundred eight pixels, a bitrate inside plus
/// or minus eight hundred kilobits, and each strength inside plus or minus
/// fifteen hundredths. A correction beyond a tolerance is a user override; a
/// correction inside every tolerance is agreement.
const TOLERANCES: [f64; 6] = [0.05, 0.1, 0.15, 0.15, 0.15, 0.15];

/// The height a normalized height dimension divides by.
const HEIGHT_REFERENCE: f64 = 2160.0;

/// The bitrate a normalized bitrate dimension divides by.
const BITRATE_REFERENCE: f64 = 8000.0;

/// A processing recipe: the numeric parameters applied to one job.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Recipe {
    /// The output picture height in pixels.
    pub height: u32,
    /// The encode target bitrate in kilobits per second.
    pub bitrate_kbps: u32,
    /// Noise cleanup strength, zero to one.
    pub denoise: f64,
    /// Detail restoration strength, zero to one.
    pub sharpen: f64,
    /// Banding cleanup strength, zero to one.
    pub deband: f64,
    /// Motion stabilization strength, zero to one.
    pub stabilize: f64,
}

impl Recipe {
    /// The product baseline: the recipe every class starts from before any
    /// user override is recorded.
    pub fn baseline() -> Recipe {
        Recipe {
            height: 1080,
            bitrate_kbps: 8000,
            denoise: 0.5,
            sharpen: 0.3,
            deband: 0.2,
            stabilize: 0.1,
        }
    }

    /// True when every strength dimension is a finite number.
    pub fn validate(&self) -> Result<(), String> {
        for strength in [self.denoise, self.sharpen, self.deband, self.stabilize] {
            if !strength.is_finite() {
                return Err("recipe parameters must be finite numbers".to_owned());
            }
        }
        Ok(())
    }

    /// The normalized numeric vector: heights against the height reference,
    /// bitrates against the bitrate reference, strengths as themselves.
    /// Distances and tolerances are computed on this vector.
    fn normalized(&self) -> [f64; 6] {
        [
            self.height as f64 / HEIGHT_REFERENCE,
            self.bitrate_kbps as f64 / BITRATE_REFERENCE,
            self.denoise,
            self.sharpen,
            self.deband,
            self.stabilize,
        ]
    }

    /// The parameter values as drawn in reports: raw heights and bitrates.
    fn display_values(&self) -> [f64; 6] {
        [
            self.height as f64,
            self.bitrate_kbps as f64,
            self.denoise,
            self.sharpen,
            self.deband,
            self.stabilize,
        ]
    }
}

/// A numeric source fingerprint: the leading bytes of the content hash folded
/// into a single number. Callers that read from disk pass the measured source
/// bytes, or their size plus leading and trailing windows; the result is
/// deterministic and carries no identity.
pub fn source_fingerprint(content: &[u8]) -> u64 {
    let digest = Sha256::digest(content);
    let mut bytes = [0u8; 8];
    bytes.copy_from_slice(&digest[..8]);
    u64::from_be_bytes(bytes)
}

/// Expand a fingerprint into a feature vector: each of the eight bytes becomes
/// a value in zero to one. Sources with closely matching fingerprints land
/// close together in this space; the distance between two vectors is Euclidean.
fn fingerprint_vector(fingerprint: u64) -> [f64; 8] {
    let mut vector = [0f64; 8];
    for index in 0..8 {
        vector[index] = ((fingerprint >> (56 - 8 * index)) & 0xff) as f64 / 255.0;
    }
    vector
}

/// The Euclidean distance between two numeric fingerprints.
fn fingerprint_distance(left: u64, right: u64) -> f64 {
    let a = fingerprint_vector(left);
    let b = fingerprint_vector(right);
    (0..8)
        .map(|index| (a[index] - b[index]).powi(2))
        .sum::<f64>()
        .sqrt()
}

/// One completed job: the source fingerprint, the parameters that ran, and the
/// measured quality delta. Numeric only; no identity fields (R16).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct JobRecord {
    /// The numeric fingerprint of the job's source.
    pub fingerprint: u64,
    /// The recipe parameters that ran.
    pub parameters: Recipe,
    /// The measured quality delta of the run.
    pub quality_delta: f64,
}

/// The learned state of one class of similar sources.
#[derive(Clone, Debug)]
struct ClassState {
    /// The fingerprint the class was opened with.
    anchor: u64,
    /// The class default recipe, moved only by consistent overrides.
    default: Recipe,
    /// Every user override recorded for the class, in arrival order.
    observations: Vec<Recipe>,
}

/// Where a planner warm start came from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WarmBasis {
    /// The learned default of a class the fingerprint belongs to.
    ClassConsensus,
    /// The parameters of the nearest recorded job.
    NearestRecord,
    /// The product baseline; no recorded job is close enough to ground one.
    ProductBaseline,
}

/// A warm start for the deterministic planner, grounded in measured history.
#[derive(Clone, Copy, Debug)]
pub struct WarmStart {
    /// The recipe the planner should start from.
    pub recipe: Recipe,
    /// What grounded the suggestion.
    pub basis: WarmBasis,
    /// Distance from the fingerprint to the nearest class anchor or recorded
    /// job. Infinite when no history exists.
    pub nearest_distance: f64,
    /// The class anchor when a class grounded the suggestion.
    pub class_anchor: Option<u64>,
    /// Recorded jobs within class radius of the fingerprint.
    pub supporting_records: usize,
}

/// What recording a job did to the history.
#[derive(Clone, Copy, Debug)]
pub struct JobOutcome {
    /// The class the job was recorded into.
    pub class_anchor: u64,
    /// True when the job opened a new class.
    pub class_created: bool,
    /// True when the confirmed parameters differed from the suggested ones
    /// beyond agreement tolerance: a user override.
    pub overridden: bool,
    /// How many parameter dimensions the user changed.
    pub overridden_dimensions: usize,
    /// Override observations now consistent with this job's, including it. Zero
    /// when the confirmed recipe matched the class default.
    pub consistent_observations: usize,
    /// True when this observation moved the class default.
    pub default_shifted: bool,
}

/// A readable summary of one class.
#[derive(Clone, Debug)]
pub struct ClassReport {
    /// The class anchor fingerprint.
    pub anchor: u64,
    /// The current class default recipe.
    pub default: Recipe,
    /// Override observations recorded for the class.
    pub observation_count: usize,
    /// Observations that agree with the current default within tolerance.
    pub agreeing_observations: usize,
    /// True once the default has moved away from the product baseline.
    pub shifted: bool,
}

/// A readable summary of the whole history.
#[derive(Clone, Debug)]
pub struct HistoryReport {
    /// The number of recorded jobs.
    pub record_count: usize,
    /// The number of classes.
    pub class_count: usize,
    /// One summary per class, ordered by anchor fingerprint.
    pub classes: Vec<ClassReport>,
    /// The product baseline.
    pub baseline: Recipe,
}

// ---------------------------------------------------------------------------
// The undo and redo ledger
// ---------------------------------------------------------------------------

/// One step of the ledger: the whole history as it stood before a change.
///
/// A step stores the state rather than a description of the change, so
/// putting a step back restores exactly what was there and taking it away
/// again restores exactly what followed. Nothing is recomputed and nothing
/// is inferred, which is what makes a put-back deterministic.
#[derive(Clone, Debug)]
struct LedgerStep {
    records: Vec<JobRecord>,
    classes: BTreeMap<u64, ClassState>,
}

impl LedgerStep {
    fn of(records: &[JobRecord], classes: &BTreeMap<u64, ClassState>) -> LedgerStep {
        LedgerStep {
            records: records.to_vec(),
            classes: classes.clone(),
        }
    }
}

/// The bounded undo and redo ledger over one recipe history.
///
/// Every recording and every reset leaves a step behind, so the changes the
/// library made can be walked back. The ledger is saved with the history, so
/// a restart does not lose the steps a person has not taken yet.
#[derive(Clone, Debug)]
pub struct Ledger {
    depth: usize,
    undo: Vec<LedgerStep>,
    redo: Vec<LedgerStep>,
}

impl Default for Ledger {
    fn default() -> Ledger {
        Ledger {
            depth: LEDGER_DEPTH,
            undo: Vec::new(),
            redo: Vec::new(),
        }
    }
}

impl Ledger {
    /// The number of steps the ledger keeps.
    pub fn depth(&self) -> usize {
        self.depth
    }

    /// The number of changes that can still be put back.
    pub fn undoable(&self) -> usize {
        self.undo.len()
    }

    /// The number of put-back changes that can still be taken away again.
    pub fn redoable(&self) -> usize {
        self.redo.len()
    }

    /// Leaves a step behind before a change is made, and drops the steps a
    /// new change makes unreachable: once the history moves on its own, the
    /// changes that were taken away can no longer be taken away again.
    fn observe(&mut self, step: LedgerStep) {
        self.redo.clear();
        self.undo.push(step);
        while self.undo.len() > self.depth {
            self.undo.remove(0);
        }
    }

    /// Takes the newest step off the undo side.
    fn take_undo(&mut self) -> Option<LedgerStep> {
        self.undo.pop()
    }

    /// Takes the newest step off the redo side.
    fn take_redo(&mut self) -> Option<LedgerStep> {
        self.redo.pop()
    }

    /// A readable summary of the ledger.
    pub fn report(&self) -> LedgerReport {
        LedgerReport {
            depth: self.depth(),
            undoable: self.undo.len(),
            redoable: self.redo.len(),
        }
    }
}

/// A readable summary of the ledger.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LedgerReport {
    /// The number of steps the ledger keeps.
    pub depth: usize,
    /// The number of changes that can still be put back.
    pub undoable: usize,
    /// The number of put-back changes that can still be taken away again.
    pub redoable: usize,
}

/// What one step of the ledger did to the history.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LedgerMove {
    /// True when a change was put back, false when it was taken away again.
    pub undone: bool,
    /// The number of records the history holds afterwards.
    pub records: usize,
    /// The number of classes the history holds afterwards.
    pub classes: usize,
    /// The number of changes that can still be put back.
    pub undoable: usize,
    /// The number of put-back changes that can still be taken away again.
    pub redoable: usize,
}

/// True when two recipes agree within every dimension's tolerance.
fn within_tolerance(left: &Recipe, right: &Recipe) -> bool {
    let a = left.normalized();
    let b = right.normalized();
    (0..6).all(|dimension| (a[dimension] - b[dimension]).abs() <= TOLERANCES[dimension])
}

/// The consensus mean of a cluster of override recipes: the arithmetic mean of
/// every normalized dimension, with heights and bitrates rounded back to
/// integer units. The mean of valid recipes stays inside their bounds.
fn mean_recipe(cluster: &[Recipe]) -> Recipe {
    let count = cluster.len() as f64;
    let mean = |dimension: usize| {
        cluster
            .iter()
            .map(|recipe| recipe.normalized()[dimension])
            .sum::<f64>()
            / count
    };
    Recipe {
        height: (mean(0) * HEIGHT_REFERENCE).round() as u32,
        bitrate_kbps: (mean(1) * BITRATE_REFERENCE).round() as u32,
        denoise: mean(2),
        sharpen: mean(3),
        deband: mean(4),
        stabilize: mean(5),
    }
}

fn basis_name(basis: WarmBasis) -> &'static str {
    match basis {
        WarmBasis::ClassConsensus => "class consensus",
        WarmBasis::NearestRecord => "nearest recorded job",
        WarmBasis::ProductBaseline => "product baseline",
    }
}

fn parameter_list(recipe: Recipe) -> String {
    PARAMETER_NAMES
        .iter()
        .zip(recipe.display_values())
        .map(|(name, value)| format!("{name} {value}"))
        .collect::<Vec<_>>()
        .join(", ")
}

fn recipe_json(recipe: Recipe) -> Value {
    json!({
        "height": recipe.height,
        "bitrate_kbps": recipe.bitrate_kbps,
        "denoise": recipe.denoise,
        "sharpen": recipe.sharpen,
        "deband": recipe.deband,
        "stabilize": recipe.stabilize,
    })
}

fn recipe_field(value: &Value) -> Result<Recipe, String> {
    let recipe = Recipe {
        height: u32_field(value, "height")?,
        bitrate_kbps: u32_field(value, "bitrate_kbps")?,
        denoise: f64_field(value, "denoise")?,
        sharpen: f64_field(value, "sharpen")?,
        deband: f64_field(value, "deband")?,
        stabilize: f64_field(value, "stabilize")?,
    };
    recipe.validate()?;
    Ok(recipe)
}

fn u64_field(value: &Value, key: &str) -> Result<u64, String> {
    value
        .get(key)
        .and_then(Value::as_u64)
        .ok_or_else(|| format!("the recipe history file is missing the numeric field {key:?}"))
}

fn u32_field(value: &Value, key: &str) -> Result<u32, String> {
    match value.get(key).and_then(Value::as_u64) {
        Some(number) if number <= u64::from(u32::MAX) => Ok(number as u32),
        _ => Err(format!("the recipe history file is missing the numeric field {key:?}")),
    }
}

fn f64_field(value: &Value, key: &str) -> Result<f64, String> {
    value
        .get(key)
        .and_then(Value::as_f64)
        .ok_or_else(|| format!("the recipe history file is missing the numeric field {key:?}"))
}

/// The recorded jobs as JSON, in a fixed order of keys.
fn records_json(records: &[JobRecord]) -> Vec<Value> {
    records
        .iter()
        .map(|record| {
            json!({
                "fingerprint": record.fingerprint,
                "parameters": recipe_json(record.parameters),
                "quality_delta": record.quality_delta,
            })
        })
        .collect()
}

/// The learned classes as JSON, in a fixed order of keys.
fn classes_json(classes: &BTreeMap<u64, ClassState>) -> Vec<Value> {
    classes
        .values()
        .map(|class| {
            json!({
                "anchor": class.anchor,
                "default": recipe_json(class.default),
                "observations": class
                    .observations
                    .iter()
                    .map(|recipe| recipe_json(*recipe))
                    .collect::<Vec<_>>(),
            })
        })
        .collect()
}

/// One ledger step as JSON: the whole history it holds.
fn ledger_step_json(step: &LedgerStep) -> Value {
    json!({
        "records": records_json(&step.records),
        "classes": classes_json(&step.classes),
    })
}

/// The recorded jobs read back from JSON.
fn records_field(value: &Value) -> Result<Vec<JobRecord>, String> {
    let records = value
        .as_array()
        .ok_or("the recipe history file carries no records array")?;
    let mut parsed = Vec::with_capacity(records.len());
    for record in records {
        parsed.push(JobRecord {
            fingerprint: u64_field(record, "fingerprint")?,
            parameters: recipe_field(
                record
                    .get("parameters")
                    .ok_or("a record in the recipe history file carries no parameters object")?,
            )?,
            quality_delta: f64_field(record, "quality_delta")?,
        });
    }
    Ok(parsed)
}

/// The learned classes read back from JSON.
fn classes_field(value: &Value) -> Result<BTreeMap<u64, ClassState>, String> {
    let classes = value
        .as_array()
        .ok_or("the recipe history file carries no classes array")?;
    let mut parsed = BTreeMap::new();
    for class in classes {
        let anchor = u64_field(class, "anchor")?;
        let default = recipe_field(
            class
                .get("default")
                .ok_or("a class in the recipe history file carries no default recipe")?,
        )?;
        let observations = class
            .get("observations")
            .ok_or("a class in the recipe history file carries no observations array")?;
        let observations = observations.as_array().ok_or_else(|| {
            "a class in the recipe history file carries no observations array".to_owned()
        })?;
        let mut observations_parsed = Vec::with_capacity(observations.len());
        for observation in observations {
            observations_parsed.push(recipe_field(observation)?);
        }
        parsed.insert(anchor, ClassState {
            anchor,
            default,
            observations: observations_parsed,
        });
    }
    Ok(parsed)
}

/// One ledger step read back from JSON.
fn ledger_step_field(value: &Value) -> Result<LedgerStep, String> {
    Ok(LedgerStep {
        records: records_field(
            value
                .get("records")
                .ok_or("a ledger step carries no records array")?,
        )?,
        classes: classes_field(
            value
                .get("classes")
                .ok_or("a ledger step carries no classes array")?,
        )?,
    })
}

/// The local recipe history: every completed job, the classes its fingerprint
/// belongs to, and the defaults those classes have learned.
#[derive(Clone, Debug, Default)]
pub struct RecipeHistory {
    records: Vec<JobRecord>,
    classes: BTreeMap<u64, ClassState>,
    ledger: Ledger,
}

impl RecipeHistory {
    /// A new, empty history.
    pub fn new() -> RecipeHistory {
        RecipeHistory::default()
    }

    /// Every recorded job, oldest first.
    pub fn records(&self) -> &[JobRecord] {
        &self.records
    }

    /// The nearest class anchor and the distance to it.
    fn nearest_class(&self, fingerprint: u64) -> Option<(u64, f64)> {
        let mut best: Option<(u64, f64)> = None;
        for anchor in self.classes.keys() {
            let distance = fingerprint_distance(*anchor, fingerprint);
            if best
                .map(|(_, best_distance)| distance < best_distance)
                .unwrap_or(true)
            {
                best = Some((*anchor, distance));
            }
        }
        best
    }

    /// The nearest recorded job within the class radius and its distance.
    fn nearest_record_within(&self, fingerprint: u64) -> Option<(f64, Recipe)> {
        let mut best: Option<(f64, Recipe)> = None;
        for record in &self.records {
            let distance = fingerprint_distance(record.fingerprint, fingerprint);
            if distance <= CLASS_RADIUS
                && best
                    .map(|(best_distance, _)| distance < best_distance)
                    .unwrap_or(true)
            {
                best = Some((distance, record.parameters));
            }
        }
        best
    }

    /// Warm the deterministic planner for a fingerprint without asking a model.
    ///
    /// A class whose default has been learned contributes that default. A class
    /// that has not learned a default yet - its default is still the product
    /// baseline - defers to the nearest recorded job inside the class radius,
    /// which carries the family's first measured recipe. With no class close
    /// enough, the nearest recorded job is the suggestion; with no history at
    /// all, the product baseline is. The reported distance and supporting record
    /// count say how much the suggestion is grounded.
    pub fn warm_start(&self, fingerprint: u64) -> WarmStart {
        let supporting = self
            .records
            .iter()
            .filter(|record| {
                fingerprint_distance(record.fingerprint, fingerprint) <= CLASS_RADIUS
            })
            .count();
        if let Some((anchor, distance)) = self.nearest_class(fingerprint) {
            if distance <= CLASS_RADIUS {
                if let Some(class) = self.classes.get(&anchor) {
                    if class.default != Recipe::baseline() {
                        return WarmStart {
                            recipe: class.default,
                            basis: WarmBasis::ClassConsensus,
                            nearest_distance: distance,
                            class_anchor: Some(anchor),
                            supporting_records: supporting,
                        };
                    }
                    if let Some((record_distance, recipe)) =
                        self.nearest_record_within(fingerprint)
                    {
                        return WarmStart {
                            recipe,
                            basis: WarmBasis::NearestRecord,
                            nearest_distance: record_distance,
                            class_anchor: Some(anchor),
                            supporting_records: supporting,
                        };
                    }
                    return WarmStart {
                        recipe: class.default,
                        basis: WarmBasis::ClassConsensus,
                        nearest_distance: distance,
                        class_anchor: Some(anchor),
                        supporting_records: supporting,
                    };
                }
            }
        }
        let mut best: Option<(f64, Recipe)> = None;
        for record in &self.records {
            let distance = fingerprint_distance(record.fingerprint, fingerprint);
            if best
                .map(|(best_distance, _)| distance < best_distance)
                .unwrap_or(true)
            {
                best = Some((distance, record.parameters));
            }
        }
        if let Some((distance, recipe)) = best {
            return WarmStart {
                recipe,
                basis: WarmBasis::NearestRecord,
                nearest_distance: distance,
                class_anchor: None,
                supporting_records: supporting,
            };
        }
        WarmStart {
            recipe: Recipe::baseline(),
            basis: WarmBasis::ProductBaseline,
            nearest_distance: f64::INFINITY,
            class_anchor: None,
            supporting_records: supporting,
        }
    }

    /// Record one completed job and learn from it.
    ///
    /// The job joins the nearest class within class radius, or opens a new one.
    /// When the confirmed parameters diverge from the class's current default
    /// beyond agreement tolerance the job is recorded as a class observation:
    /// the user's measured choice overrides what the class believes. The class
    /// default shifts only when at least two consistent observations agree - a
    /// single outlier never moves it.
    pub fn record_job(
        &mut self,
        fingerprint: u64,
        planned: Recipe,
        confirmed: Recipe,
        quality_delta: f64,
    ) -> Result<JobOutcome, String> {
        planned.validate()?;
        confirmed.validate()?;
        if !quality_delta.is_finite() {
            return Err("the measured quality delta must be a finite number".to_owned());
        }
        self.ledger
            .observe(LedgerStep::of(&self.records, &self.classes));
        let mut class_created = false;
        let class_anchor = match self.nearest_class(fingerprint) {
            Some((anchor, distance)) if distance <= CLASS_RADIUS => anchor,
            _ => {
                self.classes.insert(
                    fingerprint,
                    ClassState {
                        anchor: fingerprint,
                        default: Recipe::baseline(),
                        observations: Vec::new(),
                    },
                );
                class_created = true;
                fingerprint
            }
        };
        self.records.push(JobRecord {
            fingerprint,
            parameters: confirmed,
            quality_delta,
        });
        let planned_values = planned.normalized();
        let confirmed_values = confirmed.normalized();
        let overridden_dimensions: Vec<usize> = (0..6)
            .filter(|dimension| {
                (confirmed_values[*dimension] - planned_values[*dimension]).abs()
                    > TOLERANCES[*dimension]
            })
            .collect();
        let overridden = !overridden_dimensions.is_empty();
        let class = self
            .classes
            .get_mut(&class_anchor)
            .expect("the class the job belongs to exists");
        // The learning signal is divergence from the class default, not from
        // the warm start: a job that merely confirms the nearest recorded
        // recipe still overrides a class default that has not learned it.
        let diverges_from_default = (0..6).any(|dimension| {
            (confirmed_values[dimension] - class.default.normalized()[dimension]).abs()
                > TOLERANCES[dimension]
        });
        let mut consistent_observations = 0;
        let mut default_shifted = false;
        if diverges_from_default {
            class.observations.push(confirmed);
            let cluster: Vec<Recipe> = class
                .observations
                .iter()
                .filter(|observation| within_tolerance(observation, &confirmed))
                .copied()
                .collect();
            consistent_observations = cluster.len();
            if cluster.len() >= 2 {
                let shifted = mean_recipe(&cluster);
                if shifted != class.default {
                    class.default = shifted;
                    default_shifted = true;
                }
            }
        }
        Ok(JobOutcome {
            class_anchor,
            class_created,
            overridden,
            overridden_dimensions: overridden_dimensions.len(),
            consistent_observations,
            default_shifted,
        })
    }

    /// A readable summary of the whole history.
    pub fn inspect(&self) -> HistoryReport {
        HistoryReport {
            record_count: self.records.len(),
            class_count: self.classes.len(),
            classes: self
                .classes
                .values()
                .map(|class| ClassReport {
                    anchor: class.anchor,
                    default: class.default,
                    observation_count: class.observations.len(),
                    agreeing_observations: class
                        .observations
                        .iter()
                        .filter(|observation| within_tolerance(&class.default, observation))
                        .count(),
                    shifted: class.default != Recipe::baseline(),
                })
                .collect(),
            baseline: Recipe::baseline(),
        }
    }

    /// Clear every record and class. The next job starts from the product
    /// baseline again.
    ///
    /// The history as it stood is left in the ledger, so the clear can be put
    /// back with `undo`.
    pub fn reset(&mut self) {
        self.ledger
            .observe(LedgerStep::of(&self.records, &self.classes));
        self.records.clear();
        self.classes.clear();
    }

    /// True when a recorded change can be put back.
    pub fn can_undo(&self) -> bool {
        self.ledger.undoable() > 0
    }

    /// True when a put-back change can be taken away again.
    pub fn can_redo(&self) -> bool {
        self.ledger.redoable() > 0
    }

    /// The ledger summary: how many changes can be walked back, and how many
    /// of those walked back can be taken away again.
    pub fn ledger_report(&self) -> LedgerReport {
        self.ledger.report()
    }

    /// Sets how many changes the ledger keeps.
    ///
    /// A caller that reads the depth from the settings store says so here,
    /// because a ledger that outlives the process is only as deep as the
    /// setting that produced it. Steps beyond the new depth leave the ledger
    /// from the oldest end.
    pub fn set_ledger_depth(&mut self, depth: usize) {
        self.ledger.depth = depth;
        while self.ledger.undo.len() > depth {
            self.ledger.undo.remove(0);
        }
        while self.ledger.redo.len() > depth {
            self.ledger.redo.remove(0);
        }
    }

    /// Puts the last recorded change back.
    ///
    /// The history returns to the state it was in before that change, and the
    /// change moves to the redo side so it can be taken away again with
    /// `redo`. A history with nothing to put back is refused rather than
    /// answered with a change that changes nothing.
    pub fn undo(&mut self) -> Result<LedgerMove, String> {
        let step = self
            .ledger
            .take_undo()
            .ok_or("the recipe ledger has nothing to put back")?;
        let left = LedgerStep::of(&self.records, &self.classes);
        self.records = step.records;
        self.classes = step.classes;
        self.ledger.redo.push(left);
        Ok(LedgerMove {
            undone: true,
            records: self.records.len(),
            classes: self.classes.len(),
            undoable: self.ledger.undoable(),
            redoable: self.ledger.redoable(),
        })
    }

    /// Takes the last put-back change away again.
    ///
    /// The history returns to the state it was in after that change. A ledger
    /// with nothing taken away is refused rather than answered with a change
    /// that changes nothing.
    pub fn redo(&mut self) -> Result<LedgerMove, String> {
        let step = self
            .ledger
            .take_redo()
            .ok_or("the recipe ledger has nothing to take away again")?;
        let left = LedgerStep::of(&self.records, &self.classes);
        self.records = step.records;
        self.classes = step.classes;
        self.ledger.undo.push(left);
        Ok(LedgerMove {
            undone: false,
            records: self.records.len(),
            classes: self.classes.len(),
            undoable: self.ledger.undoable(),
            redoable: self.ledger.redoable(),
        })
    }

    /// The grounded history summary an optional AI peer receives: measured
    /// counts, the warm start slice for the fingerprint, and the class state
    /// behind it. The peer is optional; nothing here requires one (R13).
    pub fn grounded_context(&self, fingerprint: u64) -> String {
        let warm = self.warm_start(fingerprint);
        let report = self.inspect();
        let mut lines = vec!["Recipe history grounding".to_owned()];
        lines.push(format!("Recorded jobs: {}", report.record_count));
        lines.push(format!("Classes: {}", report.class_count));
        lines.push(format!("Fingerprint: {fingerprint}"));
        lines.push(format!(
            "Warm start basis: {}",
            basis_name(warm.basis)
        ));
        lines.push(format!(
            "Warm start distance: {}",
            warm.nearest_distance
        ));
        lines.push(format!(
            "Class anchor: {}",
            warm
                .class_anchor
                .map_or_else(|| "none".to_owned(), |anchor| anchor.to_string())
        ));
        lines.push(format!(
            "Supporting records: {}",
            warm.supporting_records
        ));
        lines.push(format!("Product baseline: {}", parameter_list(report.baseline)));
        if let Some(anchor) = warm.class_anchor {
            if let Some(class) = report.classes.iter().find(|class| class.anchor == anchor) {
                lines.push(format!("Class default: {}", parameter_list(class.default)));
                lines.push(format!(
                    "Override observations: {}",
                    class.observation_count
                ));
                lines.push(format!(
                    "Agreeing overrides: {}",
                    class.agreeing_observations
                ));
            }
        }
        lines.join("\n")
    }

    /// Write the history to a file: a readable format marker and numeric values
    /// only, no identity fields. The write goes through a sibling part file and
    /// an atomic rename, so a failed write never truncates the stored history.
    pub fn save(&self, path: &Path) -> Result<(), String> {
        let document = json!({
            "format": FORMAT_MARKER,
            "records": records_json(&self.records),
            "classes": classes_json(&self.classes),
            "ledger": {
                "depth": self.ledger.depth,
                "undo": self
                    .ledger
                    .undo
                    .iter()
                    .map(ledger_step_json)
                    .collect::<Vec<_>>(),
                "redo": self
                    .ledger
                    .redo
                    .iter()
                    .map(ledger_step_json)
                    .collect::<Vec<_>>(),
            },
        });
        let text = serde_json::to_string_pretty(&document)
            .map_err(|e| format!("encode the recipe history: {e}"))?;
        let mut part = path.as_os_str().to_os_string();
        part.push(".part");
        let part = Path::new(&part);
        fs::write(part, format!("{text}\n"))
            .map_err(|e| format!("write {}: {e}", part.display()))?;
        fs::rename(part, path).map_err(|e| format!("rename {}: {e}", path.display()))?;
        Ok(())
    }

    /// Read a persisted history file. A file that carries no recognizable
    /// format marker is refused rather than guessed at; unknown extra fields
    /// are ignored, so a newer file still loads.
    pub fn load(path: &Path) -> Result<RecipeHistory, String> {
        let text =
            fs::read_to_string(path).map_err(|e| format!("read {}: {e}", path.display()))?;
        let document: Value = serde_json::from_str(&text)
            .map_err(|e| format!("parse the recipe history file: {e}"))?;
        let format = document
            .get("format")
            .and_then(Value::as_str)
            .ok_or("the recipe history file carries no format marker")?;
        if format != FORMAT_MARKER {
            return Err(format!(
                "the recipe history file carries the unrecognized format marker {format:?}"
            ));
        }
        let mut history = RecipeHistory::new();
        history.records = records_field(
            document
                .get("records")
                .ok_or("the recipe history file carries no records array")?,
        )?;
        history.classes = classes_field(
            document
                .get("classes")
                .ok_or("the recipe history file carries no classes array")?,
        )?;
        // A file written before the ledger existed carries no ledger. That is
        // an empty ledger, not a refused file: the history itself is intact.
        if let Some(ledger) = document.get("ledger") {
            history.ledger.depth = ledger
                .get("depth")
                .and_then(Value::as_u64)
                .filter(|depth| *depth > 0)
                .map(|depth| depth as usize)
                .unwrap_or(LEDGER_DEPTH);
            for side in ["undo", "redo"] {
                let steps = ledger
                    .get(side)
                    .and_then(Value::as_array)
                    .ok_or_else(|| format!("the recipe ledger carries no {side} array"))?;
                let target = if side == "undo" {
                    &mut history.ledger.undo
                } else {
                    &mut history.ledger.redo
                };
                for step in steps {
                    target.push(ledger_step_field(step)?);
                }
            }
        }
        Ok(history)
    }
}
// ---------------------------------------------------------------------------
// The service and panel entry
// ---------------------------------------------------------------------------

/// One recipe parameter read from an operation input.
///
/// The product baseline stands in for a parameter the caller did not name, so
/// a caller that names one dimension does not silently reset the others.
fn recipe_dimension(input: &Value, name: &str, baseline: f64) -> Result<f64, String> {
    match input.get(name) {
        None => Ok(baseline),
        Some(value) => value
            .as_f64()
            .or_else(|| value.as_u64().map(|number| number as f64))
            .ok_or_else(|| format!("the recipe parameter {name:?} is not a number")),
    }
}

/// The recipe an operation input names, over the product baseline.
fn recipe_from(input: &Value) -> Result<Recipe, String> {
    let baseline = Recipe::baseline();
    let recipe = Recipe {
        height: recipe_dimension(input, "height", f64::from(baseline.height))? as u32,
        bitrate_kbps: recipe_dimension(input, "bitrate_kbps", f64::from(baseline.bitrate_kbps))?
            as u32,
        denoise: recipe_dimension(input, "denoise", baseline.denoise)?,
        sharpen: recipe_dimension(input, "sharpen", baseline.sharpen)?,
        deband: recipe_dimension(input, "deband", baseline.deband)?,
        stabilize: recipe_dimension(input, "stabilize", baseline.stabilize)?,
    };
    recipe.validate()?;
    Ok(recipe)
}

/// The ledger summary as JSON.
fn ledger_json(report: &LedgerReport) -> Value {
    json!({
        "depth": report.depth,
        "undoable": report.undoable,
        "redoable": report.redoable,
    })
}

/// The history summary as JSON.
fn history_json(history: &RecipeHistory) -> Value {
    let report = history.inspect();
    json!({
        "records": report.record_count,
        "classes": report.class_count,
        "can_undo": history.can_undo(),
        "can_redo": history.can_redo(),
        "baseline": recipe_json(report.baseline),
        "ledger": ledger_json(&history.ledger_report()),
        "class_list": report
            .classes
            .iter()
            .map(|class| json!({
                "anchor": class.anchor,
                "default": recipe_json(class.default),
                "observations": class.observation_count,
                "agreeing": class.agreeing_observations,
                "shifted": class.shifted,
            }))
            .collect::<Vec<_>>(),
    })
}

/// The Operations panel and the service entry for the recipe history.
///
/// `action` names what the entry does: `record` writes one completed job into
/// the history, `undo` puts the last recorded change back, `redo` takes a
/// put-back change away again, `reset` clears the history, and `inspect` and
/// `ledger` report what the history and the ledger hold. Every change is
/// saved to the history file, so the ledger survives the process that wrote
/// it.
///
/// `ledger_depth` is the number of changes the ledger keeps. The caller reads
/// it from the settings store, so a person who wants more of them kept gets
/// them on every surface at once.
pub fn operation(input: &Value, ledger_depth: usize) -> Result<Value, String> {
    // A missing action reports the history; the saved default of this
    // operation carries no action of its own, so the entry chooses.
    let action = input
        .get("action")
        .and_then(Value::as_str)
        .filter(|text| !text.is_empty())
        .unwrap_or("inspect");
    let file = match input.get("history").and_then(Value::as_str) {
        Some(text) if !text.is_empty() => Path::new(text).to_path_buf(),
        _ => return Err("recipe_history needs the history file".to_owned()),
    };
    // A history file that is not there yet starts empty; one that is there
    // but cannot be read is refused rather than silently replaced.
    let mut history = if file.exists() {
        RecipeHistory::load(&file)?
    } else {
        RecipeHistory::new()
    };
    history.set_ledger_depth(if ledger_depth > 0 {
        ledger_depth
    } else {
        LEDGER_DEPTH
    });
    let mut moved: Option<LedgerMove> = None;
    let mut recorded: Option<Value> = None;
    match action {
        "record" => {
            let fingerprint = match input.get("fingerprint").and_then(Value::as_u64) {
                Some(number) => number,
                None => {
                    let source = input
                        .get("source")
                        .and_then(Value::as_str)
                        .filter(|text| !text.is_empty())
                        .ok_or("recipe_history record needs a source or a fingerprint")?;
                    let bytes = fs::read(source)
                        .map_err(|e| format!("read {source}: {e}"))?;
                    source_fingerprint(&bytes)
                }
            };
            let warm = history.warm_start(fingerprint);
            let confirmed = recipe_from(input)?;
            let quality_delta = input
                .get("quality_delta")
                .and_then(Value::as_f64)
                .filter(|delta| delta.is_finite())
                .ok_or("recipe_history record needs a measured quality delta")?;
            let outcome = history.record_job(fingerprint, warm.recipe, confirmed, quality_delta)?;
            recorded = Some(json!({
                "fingerprint": fingerprint,
                "class_anchor": outcome.class_anchor,
                "class_created": outcome.class_created,
                "overridden": outcome.overridden,
                "overridden_dimensions": outcome.overridden_dimensions,
                "consistent_observations": outcome.consistent_observations,
                "default_shifted": outcome.default_shifted,
            }));
        }
        "undo" => moved = Some(history.undo()?),
        "redo" => moved = Some(history.redo()?),
        "reset" => {
            history.reset();
            moved = Some(LedgerMove {
                undone: true,
                records: history.records.len(),
                classes: history.classes.len(),
                undoable: history.ledger.undoable(),
                redoable: history.ledger.redoable(),
            });
        }
        "inspect" | "ledger" => {}
        other => return Err(format!("the recipe history does not know the action {other:?}")),
    }
    history.save(&file)?;
    let mut receipt = history_json(&history);
    if let Some(moved) = moved {
        receipt["moved"] = json!({
            "undone": moved.undone,
            "records": moved.records,
            "classes": moved.classes,
            "undoable": moved.undoable,
            "redoable": moved.redoable,
        });
    }
    if let Some(recorded) = recorded {
        receipt["recorded"] = recorded;
    }
    Ok(receipt)
}
