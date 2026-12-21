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
//! The persisted file carries a readable format marker and numeric values only
//! (R21).

use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
use std::fs;
use std::path::Path;

/// The readable format marker every persisted history file carries.
pub const FORMAT_MARKER: &str = "disc-recipe-history";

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

/// The fingerprint the product records for a source file: its size and the
/// leading and trailing windows of its bytes, hashed together so that a whole
/// film does not have to be held in memory. The surface that records a
/// finished job and the surface that warms a new one on a source read the
/// file through this one shape, or a source never meets the record it was
/// learned from.
pub fn file_fingerprint(path: &Path) -> Result<u64, String> {
    use std::io::{Read, Seek};
    const WINDOW: usize = 1 << 16;
    let read = |error: std::io::Error| format!("read {}: {error}", path.display());
    let mut file = fs::File::open(path).map_err(read)?;
    let length = file.metadata().map_err(read)?.len();
    let head = WINDOW.min(length as usize);
    let mut content = Vec::with_capacity(head + WINDOW + 8);
    content.extend_from_slice(&length.to_be_bytes());
    file.by_ref()
        .take(head as u64)
        .read_to_end(&mut content)
        .map_err(read)?;
    if length > head as u64 {
        file.seek(std::io::SeekFrom::End(-(WINDOW as i64)))
            .map_err(read)?;
        file.read_to_end(&mut content).map_err(read)?;
    }
    Ok(source_fingerprint(&content))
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

/// One class's learned overrides measured against the product baseline: the
/// recipe the class started from, the first override recorded for it, and the
/// default its overrides have moved to. This is the diff of a class's recipe
/// and overrides.
#[derive(Clone, Debug)]
pub struct ClassDiff {
    /// The class anchor fingerprint.
    pub anchor: u64,
    /// Recorded jobs that fall inside the class radius of the anchor.
    pub records: usize,
    /// Override observations recorded for the class.
    pub overrides: usize,
    /// The product baseline the class started from.
    pub baseline: Recipe,
    /// The first override the class recorded, when it recorded any.
    pub first_override: Option<Recipe>,
    /// The class default the overrides hold now; it equals the baseline while
    /// no consistent override has shifted it.
    pub learned: Recipe,
    /// True when the learned default differs from the product baseline.
    pub changed: bool,
}

impl ClassDiff {
    /// The JSON one class diff reports: the baseline, the first override and
    /// the learned default as recipes, with the counts behind them.
    pub fn to_json(&self) -> Value {
        json!({
            "anchor": self.anchor,
            "records": self.records,
            "overrides": self.overrides,
            "baseline": recipe_json(self.baseline),
            "first_override": self.first_override.map(recipe_json),
            "learned": recipe_json(self.learned),
            "changed": self.changed,
        })
    }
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

/// The local recipe history: every completed job, the classes its fingerprint
/// belongs to, and the defaults those classes have learned.
#[derive(Clone, Debug, Default)]
pub struct RecipeHistory {
    records: Vec<JobRecord>,
    classes: BTreeMap<u64, ClassState>,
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

    /// One diff per class, ordered by anchor fingerprint: the product
    /// baseline the class started from, the first override recorded for it,
    /// and the default its overrides have moved to.
    pub fn diff(&self) -> Vec<ClassDiff> {
        let mut out: Vec<ClassDiff> = self
            .classes
            .values()
            .map(|class| ClassDiff {
                anchor: class.anchor,
                records: self
                    .records()
                    .iter()
                    .filter(|record| fingerprint_distance(record.fingerprint, class.anchor) <= CLASS_RADIUS)
                    .count(),
                overrides: class.observations.len(),
                baseline: Recipe::baseline(),
                first_override: class.observations.first().copied(),
                learned: class.default,
                changed: class.default != Recipe::baseline(),
            })
            .collect();
        out.sort_by_key(|diff| diff.anchor);
        out
    }

    /// Clear every record and class. The next job starts from the product
    /// baseline again.
    pub fn reset(&mut self) {
        self.records.clear();
        self.classes.clear();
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
        let records: Vec<Value> = self
            .records
            .iter()
            .map(|record| {
                json!({
                    "fingerprint": record.fingerprint,
                    "parameters": recipe_json(record.parameters),
                    "quality_delta": record.quality_delta,
                })
            })
            .collect();
        let classes: Vec<Value> = self
            .classes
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
            .collect();
        let document = json!({
            "format": FORMAT_MARKER,
            "records": records,
            "classes": classes,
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
        let records = document
            .get("records")
            .and_then(Value::as_array)
            .ok_or("the recipe history file carries no records array")?;
        let mut history = RecipeHistory::new();
        for value in records {
            history.records.push(JobRecord {
                fingerprint: u64_field(value, "fingerprint")?,
                parameters: recipe_field(value.get("parameters").ok_or(
                    "a record in the recipe history file carries no parameters object",
                )?)?,
                quality_delta: f64_field(value, "quality_delta")?,
            });
        }
        let classes = document
            .get("classes")
            .and_then(Value::as_array)
            .ok_or("the recipe history file carries no classes array")?;
        for value in classes {
            let anchor = u64_field(value, "anchor")?;
            let default = recipe_field(
                value
                    .get("default")
                    .ok_or("a class in the recipe history file carries no default recipe")?,
            )?;
            let observations = value
                .get("observations")
                .and_then(Value::as_array)
                .ok_or("a class in the recipe history file carries no observations array")?;
            let mut parsed = Vec::new();
            for observation in observations {
                parsed.push(recipe_field(observation)?);
            }
            history
                .classes
                .insert(anchor, ClassState { anchor, default, observations: parsed });
        }
        Ok(history)
    }
}