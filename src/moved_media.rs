//! Recovery for repair jobs and queued jobs whose saved source file has
//! been moved, renamed, or deleted.
//!
//! A job records the path of the media it was built from. When that path
//! disappears the job cannot run, and the user is left with a stalled item
//! and no record of what it pointed at. This module keeps a durable ledger
//! of every tracked item's content identity, searches the configured
//! library folders for a moved copy when the saved source is missing,
//! distinguishes identical duplicates, and lets the user relink, retry,
//! skip, or remove the affected item. Queue position and every job setting
//! are preserved across a relink, and a failure on one item never disturbs
//! the others. The ledger survives application restarts and never deletes
//! or overwrites user media.

use crate::{
    batch_queue::{BatchQueue, Origin, Phase},
    disc::{Io, R},
    memory_budget,
    queue::{self, home},
};
use disc_library::content_fingerprint;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::{
    collections::{BTreeMap, BTreeSet},
    fs,
    path::{Path, PathBuf},
    time::{SystemTime, UNIX_EPOCH},
};

/// The durable ledger file, written under the data home.
pub const STORE_FILE: &str = "moved-media.json";

/// The default number of directory levels searched under each recovery
/// folder when looking for a moved copy.
pub const DEFAULT_SEARCH_DEPTH: usize = 4;

/// The default ceiling on how many candidate matches one item reports.
pub const DEFAULT_MAX_MATCHES: usize = 16;

/// The suffix that marks a recovery record as tracking a job's repair
/// (donor) source rather than its primary source.
pub const DONOR_SUFFIX: &str = "@donor";

/// The file extensions a recovery search recognises as media. A source
/// path that is missing but carries one of these extensions is still
/// tracked; a missing source with any other extension is not.
const MEDIA_EXTENSIONS: &[&str] = &[
    "mp4", "mkv", "avi", "mov", "m2ts", "mts", "ts", "vob", "mpg", "mpeg", "wmv", "flv", "webm",
    "mp3", "wav", "flac", "m4a", "aac", "ogg", "wma", "opus", "m4v", "mpv", "ogv", "3gp",
];

/// The current time in unix milliseconds.
fn now_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_millis() as u64
}

/// The modification time of `meta` in unix milliseconds, when readable.
fn mtime_ms(meta: &fs::Metadata) -> Option<u64> {
    meta.modified().ok().and_then(|t| {
        t.duration_since(UNIX_EPOCH)
            .ok()
            .map(|d| d.as_millis() as u64)
    })
}

/// True when `path` carries a recognised media extension.
pub fn has_media_ext(path: &Path) -> bool {
    path.extension()
        .and_then(|e| e.to_str())
        .is_some_and(|ext| {
            MEDIA_EXTENSIONS
                .iter()
                .any(|known| ext.eq_ignore_ascii_case(known))
        })
}

/// Make `path` absolute against the current directory when it is relative.
fn absolute_path(path: &Path) -> R<PathBuf> {
    if path.is_absolute() {
        return Ok(path.to_path_buf());
    }
    let cwd = std::env::current_dir().map_err(|e| format!("Cannot read current directory: {e}"))?;
    Ok(cwd.join(path))
}

/// The content identity of one tracked source: enough local information to
/// recognise the same recording again whichever folder it is found in.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct ContentIdentity {
    /// The size of the source in bytes.
    pub size: u64,
    /// The last-modified time of the source, when readable.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub modified_ms: Option<u64>,
    /// The structural fingerprint of the source bytes.
    pub fingerprint: String,
    /// The full content digest, when digest verification is on.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub digest: Option<String>,
    /// True when this identity describes a folder listing rather than a
    /// single file.
    #[serde(default, skip_serializing_if = "is_false")]
    pub is_folder: bool,
}

/// A serde helper: serialise `false` as absent.
fn is_false(value: &bool) -> bool {
    !*value
}

impl ContentIdentity {
    /// Observe the identity of the file at `path`.
    pub fn observe_file(path: &Path, verify_digest: bool) -> R<Self> {
        let meta = fs::metadata(path).msg()?;
        let size = meta.len();
        let fingerprint = content_fingerprint::fingerprint(path, size)?;
        let digest = if verify_digest {
            Some(content_fingerprint::content_digest(path)?)
        } else {
            None
        };
        Ok(Self {
            size,
            modified_ms: mtime_ms(&meta),
            fingerprint,
            digest,
            is_folder: false,
        })
    }

    /// Observe the identity of the folder at `root` from its file listing.
    pub fn observe_folder(root: &Path) -> R<Self> {
        let meta = fs::metadata(root).msg()?;
        let mut entries: Vec<String> = Vec::new();
        let mut total: u64 = 0;
        collect_listing(root, root, 6, 512, &mut entries, &mut total)?;
        entries.sort();
        entries.truncate(512);
        let mut hasher = Sha256::new();
        for line in &entries {
            hasher.update(line.as_bytes());
            hasher.update([0]);
        }
        Ok(Self {
            size: total,
            modified_ms: mtime_ms(&meta),
            fingerprint: format!("{:x}", hasher.finalize()),
            digest: None,
            is_folder: true,
        })
    }

    /// True when the saved source at `path` no longer matches this identity
    /// by size or modification time, so it must be re-observed.
    pub fn is_stale(&self, path: &Path) -> bool {
        let Ok(meta) = fs::metadata(path) else {
            return true;
        };
        if self.size != meta.len() {
            return true;
        }
        match (self.modified_ms, mtime_ms(&meta)) {
            (Some(saved), Some(now)) => saved != now,
            _ => false,
        }
    }

    /// True when this identity carries no evidence yet.
    pub fn is_empty(&self) -> bool {
        self.fingerprint.is_empty() && self.size == 0
    }
}

/// Walk `dir` collecting `relpath:size` listing lines up to a depth and an
/// entry cap, accumulating the total byte size.
fn collect_listing(
    root: &Path,
    dir: &Path,
    depth: usize,
    cap: usize,
    entries: &mut Vec<String>,
    total: &mut u64,
) -> R<()> {
    if entries.len() >= cap {
        return Ok(());
    }
    let read = match fs::read_dir(dir) {
        Ok(read) => read,
        Err(_) => return Ok(()),
    };
    for entry in read.flatten() {
        if entries.len() >= cap {
            break;
        }
        let Ok(file_type) = entry.file_type() else {
            continue;
        };
        let path = entry.path();
        if file_type.is_dir() {
            if depth > 0 {
                let rel = path
                    .strip_prefix(root)
                    .unwrap_or(path.as_path())
                    .to_string_lossy()
                    .into_owned();
                entries.push(format!("{rel}/"));
                collect_listing(root, &path, depth - 1, cap, entries, total)?;
            }
        } else if file_type.is_file() {
            let Ok(len) = entry.metadata().map(|m| m.len()) else {
                continue;
            };
            let rel = path
                .strip_prefix(root)
                .unwrap_or(path.as_path())
                .to_string_lossy()
                .into_owned();
            entries.push(format!("{rel}:{len}"));
            *total = total.saturating_add(len);
        }
    }
    Ok(())
}

/// Which queue a tracked item belongs to.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum JobKind {
    /// An item of the crash-resistant batch queue.
    Batch,
    /// An item of the movie queue (including its repair donor source).
    MovieQueue,
}

/// The recovery state of one tracked item.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum RecoveryState {
    /// The saved source is present.
    #[default]
    Present,
    /// The saved source is missing and a moved copy may exist.
    Missing,
    /// The user relinked the item to a replacement source.
    Linked,
    /// The user parked the item out of the way.
    Skipped,
    /// The item left the queue; the ledger keeps the record as an audit.
    Removed,
}

impl RecoveryState {
    /// True when the item still asks the user for a decision.
    pub fn actionable(self) -> bool {
        matches!(self, RecoveryState::Missing | RecoveryState::Skipped)
    }
    /// True when the item belongs in the recovery panel.
    pub fn visible(self) -> bool {
        matches!(
            self,
            RecoveryState::Missing | RecoveryState::Skipped | RecoveryState::Linked
        )
    }
}

/// How strongly a candidate match is believed to be the moved source.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum MatchGrade {
    /// The candidate's content digest equals the recorded digest.
    Identical,
    /// The candidate's structural fingerprint matches; the digest is
    /// unconfirmed or verification was off.
    Structural,
    /// No recorded identity to compare against.
    Unverified,
}

/// One candidate found by a recovery search.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CandidateMatch {
    /// Where the candidate was found.
    pub path: PathBuf,
    /// The candidate's size in bytes.
    pub size: u64,
    /// How strongly the match is believed.
    pub grade: MatchGrade,
    /// The candidate's content digest, when it was computed.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub digest: Option<String>,
}

/// A group of candidate copies that share one content digest.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct DuplicateGroup {
    /// The shared content digest.
    pub digest: String,
    /// The copies that share it.
    pub paths: Vec<PathBuf>,
}

/// The user's resolution of one tracked item.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Resolution {
    /// What the user did: relink, skip, remove, or no_longer_queued.
    pub action: String,
    /// The replacement path, for a relink.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub path: Option<PathBuf>,
    /// When the resolution was recorded, in unix milliseconds.
    pub at_ms: u64,
}

/// One durable record of a tracked item and its recovery state.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct RecoveryRecord {
    /// The ledger key: "{kind}:{id}", or "{kind}:{job_id}@donor".
    pub id: String,
    /// Which queue the item belongs to.
    pub kind: JobKind,
    /// The consumer-facing title.
    pub title: String,
    /// The saved source path the item was built from.
    pub source: PathBuf,
    /// The content identity observed while the source was present.
    pub identity: ContentIdentity,
    /// The current recovery state.
    pub state: RecoveryState,
    /// Candidate copies found while the source was missing.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub matches: Vec<CandidateMatch>,
    /// Groups of identical duplicates among the matches.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub duplicates: Vec<DuplicateGroup>,
    /// The user's resolution, when one was recorded.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub resolution: Option<Resolution>,
    /// When this record was last updated, in unix milliseconds.
    pub updated_ms: u64,
}

/// The search policy in force for one recovery scan.
#[derive(Clone, Debug, PartialEq)]
pub struct RecoveryPolicy {
    /// The folders searched for a moved copy.
    pub folders: Vec<PathBuf>,
    /// How many directory levels below each folder are searched.
    pub max_depth: usize,
    /// Whether candidates are confirmed by full content digest.
    pub verify_digest: bool,
    /// The ceiling on candidate matches reported per item.
    pub max_matches: usize,
    /// The explicit worker count; zero defers to the resource mode.
    pub workers: u32,
}

impl RecoveryPolicy {
    /// Build the policy from the saved configuration: the library folders
    /// the queue already knows about, plus the recovery folders the user
    /// added. Every runtime parameter is user-configurable.
    pub fn from_config(cfg: &queue::Config) -> Self {
        let mut folders: Vec<PathBuf> = Vec::new();
        let push = |raw: &str, folders: &mut Vec<PathBuf>| {
            for part in raw.split(';') {
                let trimmed = part.trim();
                if trimmed.is_empty() {
                    continue;
                }
                let path = PathBuf::from(trimmed);
                if path.is_dir() && !folders.contains(&path) {
                    folders.push(path);
                }
            }
        };
        push(&cfg.dest, &mut folders);
        push(&cfg.watch, &mut folders);
        push(&cfg.ai, &mut folders);
        push(&cfg.extra.recovery_folders, &mut folders);
        Self {
            folders,
            max_depth: cfg.extra.recovery_search_depth.max(1),
            verify_digest: cfg.extra.recovery_verify_digest,
            max_matches: cfg.extra.recovery_max_matches.max(1),
            workers: cfg.extra.recovery_workers,
        }
    }

    /// Refuse a policy that cannot search.
    pub fn validate(&self) -> R<()> {
        if self.max_depth == 0 {
            return Err("Recovery search depth must be at least 1".into());
        }
        if self.max_matches == 0 {
            return Err("Recovery match limit must be at least 1".into());
        }
        for folder in &self.folders {
            if folder.to_string_lossy().contains(['\n', '\r', '\0']) {
                return Err(format!("Recovery folder {:#?} is not a usable path", folder));
            }
        }
        Ok(())
    }

    /// The policy as JSON, for status reports.
    pub fn to_json(&self) -> Value {
        json!({
            "folders": self.folders.iter().map(|p| p.display().to_string()).collect::<Vec<_>>(),
            "search_depth": self.max_depth,
            "verify_digest": self.verify_digest,
            "max_matches": self.max_matches,
            "workers": self.workers,
        })
    }
}

/// The number of worker threads a scan runs with. An explicit count is
/// honoured exactly (R16: no ceiling clamps it); zero defers to the active
/// resource mode, which uses every available processor under YOLO and one
/// otherwise.
pub fn resolve_workers(policy: &RecoveryPolicy) -> usize {
    if policy.workers > 0 {
        return policy.workers as usize;
    }
    if memory_budget::shared_config().mode.is_yolo() {
        std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1)
    } else {
        1
    }
}

/// One item to track during a scan.
struct Target {
    /// The ledger key of the item.
    id: String,
    /// Which queue the item belongs to.
    kind: JobKind,
    /// The consumer-facing title.
    title: String,
    /// The saved source path.
    source: PathBuf,
    /// True when the source is a folder (a repair donor) rather than a file.
    folder: bool,
}

/// The durable ledger of recovery records.
pub struct RecoveryStore {
    path: PathBuf,
    records: BTreeMap<String, RecoveryRecord>,
}

impl RecoveryStore {
    /// The default ledger path under the data home.
    pub fn default_path() -> PathBuf {
        home().join(STORE_FILE)
    }

    /// Open the ledger at `path`. A missing file is an empty ledger; a
    /// corrupt file is an error rather than a silent reset.
    pub fn open(path: &Path) -> R<Self> {
        let records = match fs::read_to_string(path) {
            Ok(text) => {
                if text.trim().is_empty() {
                    BTreeMap::new()
                } else {
                    serde_json::from_str::<BTreeMap<String, RecoveryRecord>>(&text)
                        .map_err(|e| format!("Cannot read {}: {e}", path.display()))?
                }
            }
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => BTreeMap::new(),
            Err(e) => return Err(format!("Cannot read {}: {e}", path.display())),
        };
        Ok(Self {
            path: path.to_path_buf(),
            records,
        })
    }

    /// Write the ledger atomically.
    pub fn save(&self) -> R<()> {
        if let Some(parent) = self.path.parent() {
            fs::create_dir_all(parent).msg()?;
        }
        let text =
            serde_json::to_string_pretty(&self.records).map_err(|e| e.to_string())?;
        queue::save(&self.path, &format!("{text}\n"))
    }

    /// Insert or replace one record.
    pub fn upsert(&mut self, record: RecoveryRecord) {
        self.records.insert(record.id.clone(), record);
    }

    /// Read one record.
    pub fn record(&self, id: &str) -> Option<&RecoveryRecord> {
        self.records.get(id)
    }

    /// Every record in the ledger.
    pub fn records(&self) -> &BTreeMap<String, RecoveryRecord> {
        &self.records
    }

    /// Every record in the ledger, mutably.
    pub fn records_mut(&mut self) -> &mut BTreeMap<String, RecoveryRecord> {
        &mut self.records
    }

    /// Remove one record, returning it.
    pub fn remove_record(&mut self, id: &str) -> Option<RecoveryRecord> {
        self.records.remove(id)
    }

    /// The records the recovery panel shows: the items still awaiting a
    /// decision or carrying a relink.
    pub fn affected(&self) -> Vec<&RecoveryRecord> {
        self.records
            .values()
            .filter(|record| record.state.visible())
            .collect()
    }
}

/// Enumerate the items to track: batch-queue items that read from a file
/// and have not completed, movie-queue jobs that have not finished, and the
/// repair donor source of any job that carries one. A failure to open one
/// queue is a scoped note, never a scan failure.
fn enumerate_targets() -> (Vec<Target>, Vec<String>) {
    let mut targets = Vec::new();
    let mut notes = Vec::new();
    match BatchQueue::open(&BatchQueue::default_path()) {
        Ok(queue) => {
            for item in queue.list() {
                if item.phase == Phase::Done {
                    continue;
                }
                if let Origin::File { path } = &item.origin {
                    targets.push(Target {
                        id: format!("batch:{}", item.id),
                        kind: JobKind::Batch,
                        title: item.title.clone(),
                        source: path.clone(),
                        folder: false,
                    });
                }
            }
        }
        Err(e) => notes.push(format!("Batch queue unavailable: {e}")),
    }
    for job in queue::history() {
        let terminal = matches!(job.phase.as_str(), "Saved" | "Archived" | "Bonus disc");
        if !terminal
            && (job.source.is_file() || (!job.source.exists() && has_media_ext(&job.source)))
        {
            targets.push(Target {
                id: format!("movie:{}", job.id),
                kind: JobKind::MovieQueue,
                title: job.title(),
                source: job.source.clone(),
                folder: false,
            });
        }
        if let Some(donor) = &job.donor {
            let folder = donor.is_dir() || !donor.exists();
            targets.push(Target {
                id: format!("movie:{}{DONOR_SUFFIX}", job.id),
                kind: JobKind::MovieQueue,
                title: format!("{} (repair source)", job.title()),
                source: donor.clone(),
                folder,
            });
        }
    }
    (targets, notes)
}

/// Refresh one record against the current state of its source. This never
/// fails: an unreadable source keeps the previous identity, and only the
/// explicit user actions return errors.
fn process_target(
    target: &Target,
    existing: Option<&RecoveryRecord>,
    policy: &RecoveryPolicy,
) -> RecoveryRecord {
    let mut record = existing.cloned().unwrap_or_else(|| RecoveryRecord {
        id: target.id.clone(),
        kind: target.kind,
        title: target.title.clone(),
        source: target.source.clone(),
        identity: ContentIdentity::default(),
        state: RecoveryState::Present,
        matches: Vec::new(),
        duplicates: Vec::new(),
        resolution: None,
        updated_ms: now_ms(),
    });
    record.title = target.title.clone();
    record.source = target.source.clone();

    if let Ok(meta) = fs::metadata(&target.source) {
        let observed = if meta.is_dir() {
            ContentIdentity::observe_folder(&target.source)
        } else {
            ContentIdentity::observe_file(&target.source, policy.verify_digest)
        };
        if let Ok(identity) = observed {
            record.identity = identity;
        }
        record.state = match record.state {
            RecoveryState::Linked => {
                let relinked = record
                    .resolution
                    .as_ref()
                    .and_then(|r| r.path.as_deref())
                    .is_some_and(|path| path == target.source);
                if relinked {
                    RecoveryState::Linked
                } else {
                    RecoveryState::Present
                }
            }
            RecoveryState::Skipped | RecoveryState::Removed => record.state,
            _ => RecoveryState::Present,
        };
        record.matches = Vec::new();
        record.duplicates = Vec::new();
    } else {
        if record.identity.is_empty() && target.folder {
            // A missing folder with no prior identity cannot be graded;
            // there is nothing to observe. The state still goes Missing so
            // the user is told.
        }
        record.state = match record.state {
            RecoveryState::Skipped | RecoveryState::Removed => record.state,
            _ => RecoveryState::Missing,
        };
        record.matches = search_candidates(&record.source, &record.identity, target.folder, policy);
        record.duplicates = duplicate_groups(&record.matches);
    }
    record.updated_ms = now_ms();
    record
}

/// Search the configured folders for a moved copy of the missing source.
/// This never fails: an unreadable folder is skipped and a candidate that
/// cannot be graded is dropped.
fn search_candidates(
    original: &Path,
    identity: &ContentIdentity,
    folder: bool,
    policy: &RecoveryPolicy,
) -> Vec<CandidateMatch> {
    let mut seen = BTreeSet::new();
    let mut out = Vec::new();
    for root in &policy.folders {
        if !root.is_dir() {
            continue;
        }
        walk_for_matches(
            root,
            root,
            policy.max_depth,
            policy.max_matches,
            folder,
            identity,
            &mut seen,
            &mut out,
        );
        if out.len() >= policy.max_matches {
            break;
        }
    }
    out.truncate(policy.max_matches);
    out.retain(|candidate| candidate.path != original);
    out
}

/// Walk one recovery folder collecting candidate matches. Directories are
/// always descended; the `folder` flag decides whether files or directories
/// are candidates. Unreadable entries are skipped.
fn walk_for_matches(
    root: &Path,
    dir: &Path,
    depth: usize,
    cap: usize,
    folder: bool,
    identity: &ContentIdentity,
    seen: &mut BTreeSet<PathBuf>,
    out: &mut Vec<CandidateMatch>,
) {
    if out.len() >= cap {
        return;
    }
    let read = match fs::read_dir(dir) {
        Ok(read) => read,
        Err(_) => return,
    };
    for entry in read.flatten() {
        if out.len() >= cap {
            return;
        }
        let Ok(file_type) = entry.file_type() else {
            continue;
        };
        let path = entry.path();
        if file_type.is_dir() {
            if depth > 0 {
                walk_for_matches(root, &path, depth - 1, cap, folder, identity, seen, out);
            }
            if folder {
                // The directory itself may be the moved copy.
                grade_folder_candidate(&path, identity, seen, out);
            }
        } else if file_type.is_file() && !folder {
            grade_file_candidate(&path, identity, seen, out);
        }
    }
    if depth > 0 && folder {
        // The starting directory itself may be the moved copy.
        grade_folder_candidate(dir, identity, seen, out);
    }
}

/// Grade one file candidate against the recorded identity.
fn grade_file_candidate(
    path: &Path,
    identity: &ContentIdentity,
    seen: &mut BTreeSet<PathBuf>,
    out: &mut Vec<CandidateMatch>,
) {
    let Ok(canonical) = path.canonicalize() else {
        return;
    };
    if !seen.insert(canonical.clone()) {
        return;
    }
    let Ok(meta) = fs::metadata(path) else {
        return;
    };
    let size = meta.len();
    if identity.is_empty() {
        out.push(CandidateMatch {
            path: canonical,
            size,
            grade: MatchGrade::Unverified,
            digest: None,
        });
        return;
    }
    if identity.size != 0 && size != identity.size {
        return;
    }
    let Ok(fingerprint) = content_fingerprint::fingerprint(path, size) else {
        return;
    };
    if fingerprint != identity.fingerprint {
        return;
    }
    let (grade, digest) = grade_digest(path, identity);
    out.push(CandidateMatch {
        path: canonical,
        size,
        grade,
        digest,
    });
}

/// Grade one folder candidate against the recorded folder identity.
fn grade_folder_candidate(
    path: &Path,
    identity: &ContentIdentity,
    seen: &mut BTreeSet<PathBuf>,
    out: &mut Vec<CandidateMatch>,
) {
    let Ok(canonical) = path.canonicalize() else {
        return;
    };
    if !seen.insert(canonical.clone()) {
        return;
    }
    if !identity.is_folder || identity.is_empty() {
        return;
    }
    let Ok(observed) = ContentIdentity::observe_folder(path) else {
        return;
    };
    if observed.fingerprint != identity.fingerprint || observed.size != identity.size {
        return;
    }
    out.push(CandidateMatch {
        path: canonical,
        size: observed.size,
        grade: MatchGrade::Structural,
        digest: Some(observed.fingerprint.clone()),
    });
}

/// Confirm a fingerprint-matched candidate by digest: Identical when the
/// recorded digest matches, Structural otherwise or when verification is
/// off.
fn grade_digest(path: &Path, identity: &ContentIdentity) -> (MatchGrade, Option<String>) {
    if !identity.digest.is_some() {
        return (MatchGrade::Structural, None);
    }
    let Ok(digest) = content_fingerprint::content_digest(path) else {
        return (MatchGrade::Structural, None);
    };
    let grade = if identity.digest.as_deref() == Some(digest.as_str()) {
        MatchGrade::Identical
    } else {
        MatchGrade::Structural
    };
    (grade, Some(digest))
}

/// Group the candidate copies that share one content digest. Only a group
/// of two or more identical copies is reported.
fn duplicate_groups(matches: &[CandidateMatch]) -> Vec<DuplicateGroup> {
    let mut by_digest: BTreeMap<&str, Vec<PathBuf>> = BTreeMap::new();
    for candidate in matches {
        if let Some(digest) = &candidate.digest {
            by_digest
                .entry(digest)
                .or_default()
                .push(candidate.path.clone());
        }
    }
    by_digest
        .into_iter()
        .filter(|(_, paths)| paths.len() >= 2)
        .map(|(digest, paths)| DuplicateGroup {
            digest: digest.to_owned(),
            paths,
        })
        .collect()
}

/// The outcome of one recovery scan.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct ScanReport {
    /// How many items were tracked.
    pub scanned: usize,
    /// How many tracked items have their source present.
    pub present: usize,
    /// How many tracked items are missing their source.
    pub missing: usize,
    /// How many tracked items carry a relink.
    pub linked: usize,
    /// How many tracked items are parked by the user.
    pub skipped: usize,
    /// How many tracked items left the queue.
    pub removed: usize,
    /// Scoped notes: a queue that could not be opened, a worker that died.
    pub notes: Vec<String>,
    /// Every record after the scan.
    pub items: Vec<RecoveryRecord>,
}

impl ScanReport {
    /// The report as JSON.
    pub fn to_json(&self) -> Value {
        json!({
            "scanned": self.scanned,
            "present": self.present,
            "missing": self.missing,
            "linked": self.linked,
            "skipped": self.skipped,
            "removed": self.removed,
            "notes": self.notes,
            "items": self.items.iter().map(record_to_json).collect::<Vec<_>>(),
        })
    }
}

/// Scan every tracked item, refresh the ledger, and report the outcome.
/// The scan itself never fails on one bad item: processing is infallible
/// and only an unwritable ledger returns an error.
pub fn scan(store: &mut RecoveryStore, policy: &RecoveryPolicy) -> R<ScanReport> {
    policy.validate()?;
    let (targets, mut notes) = enumerate_targets();
    let existing = std::sync::Arc::new(store.records().clone());

    let workers = resolve_workers(policy).max(1);
    let mut records: Vec<RecoveryRecord> = Vec::with_capacity(targets.len());
    if workers > 1 && targets.len() > 1 {
        let chunk_len = (targets.len() + workers - 1) / workers;
        std::thread::scope(|scope| {
            let mut handles = Vec::new();
            for chunk in targets.chunks(chunk_len) {
                let existing = std::sync::Arc::clone(&existing);
                handles.push(scope.spawn(move || {
                    chunk
                        .iter()
                        .map(|target| {
                            process_target(target, existing.get(&target.id), policy)
                        })
                        .collect::<Vec<_>>()
                }));
            }
            for handle in handles {
                match handle.join() {
                    Ok(mut part) => records.append(&mut part),
                    Err(_) => notes.push(
                        "A recovery worker stopped unexpectedly; those items keep their previous records."
                            .into(),
                    ),
                }
            }
        });
    } else {
        records = targets
            .iter()
            .map(|target| process_target(target, existing.get(&target.id), policy))
            .collect();
    }

    let mut report = ScanReport {
        scanned: records.len(),
        ..Default::default()
    };
    for record in records {
        match record.state {
            RecoveryState::Present => report.present += 1,
            RecoveryState::Missing => report.missing += 1,
            RecoveryState::Linked => report.linked += 1,
            RecoveryState::Skipped => report.skipped += 1,
            RecoveryState::Removed => report.removed += 1,
        }
        store.upsert(record.clone());
    }

    // Items that left every queue keep an audit record, never a stale
    // actionable state.
    let live: BTreeSet<String> = targets.iter().map(|target| target.id.clone()).collect();
    let vanished: Vec<String> = store
        .records()
        .keys()
        .filter(|id| !live.contains(*id))
        .cloned()
        .collect();
    for id in vanished {
        if let Some(record) = store.records_mut().get_mut(&id) {
            if record.state != RecoveryState::Removed {
                record.state = RecoveryState::Removed;
                record.resolution = Some(Resolution {
                    action: "no_longer_queued".into(),
                    path: None,
                    at_ms: now_ms(),
                });
                record.matches = Vec::new();
                record.duplicates = Vec::new();
                record.updated_ms = now_ms();
                if record.state.visible() {
                    report.removed += 1;
                }
            }
        }
    }

    report.notes = notes;
    report.items = store
        .records()
        .values()
        .filter(|record| record.state != RecoveryState::Present || !record.matches.is_empty())
        .cloned()
        .collect();
    store.save()?;
    Ok(report)
}

/// Relink one tracked item to a replacement source. The queue position,
/// priority, and every job setting are preserved: only the recorded source
/// path changes. Without `force` the replacement must match the recorded
/// identity.
pub fn relink(
    store: &mut RecoveryStore,
    policy: &RecoveryPolicy,
    id: &str,
    replacement: &Path,
    force: bool,
) -> R<RecoveryRecord> {
    let record = store
        .record(id)
        .cloned()
        .ok_or_else(|| format!("No moved-media record {id:?}"))?;
    let replacement = absolute_path(replacement)?;
    if !replacement.is_file() && !replacement.is_dir() {
        return Err(format!(
            "Replacement {} does not exist",
            replacement.display()
        ));
    }
    let observed = if replacement.is_dir() {
        ContentIdentity::observe_folder(&replacement)?
    } else {
        ContentIdentity::observe_file(&replacement, true)?
    };
    if !force && !record.identity.is_empty() {
        if observed.size != record.identity.size || observed.fingerprint != record.identity.fingerprint
        {
            return Err(format!(
                "Replacement {} does not match the recorded identity of {} (size {} vs {}, fingerprint {}…). Pass --force to relink anyway.",
                replacement.display(),
                record.title,
                observed.size,
                record.identity.size,
                &record.identity.fingerprint.chars().take(12).collect::<String>()
            ));
        }
        if let (Some(want), Some(got)) = (&record.identity.digest, &observed.digest) {
            if want != got {
                return Err(format!(
                    "Replacement {} has a different content digest than the recorded source of {}. Pass --force to relink anyway.",
                    replacement.display(),
                    record.title
                ));
            }
        }
    }
    apply_source_update(&record, &replacement)?;
    let mut updated = record;
    updated.identity = observed;
    updated.source = replacement.clone();
    updated.state = RecoveryState::Linked;
    updated.matches = Vec::new();
    updated.duplicates = Vec::new();
    updated.resolution = Some(Resolution {
        action: "relink".into(),
        path: Some(replacement),
        at_ms: now_ms(),
    });
    updated.updated_ms = now_ms();
    let _ = policy;
    store.upsert(updated.clone());
    store.save()?;
    Ok(updated)
}

/// Point the underlying queue item at its replacement source. Batch items
/// keep their queue position, priority, and every setting; movie jobs keep
/// their options, drive, and destination. A donor record updates the job's
/// donor rather than its source.
fn apply_source_update(record: &RecoveryRecord, replacement: &Path) -> R<()> {
    match record.kind {
        JobKind::Batch => {
            let mut queue = BatchQueue::open(&BatchQueue::default_path())?;
            queue.relink(&record.id.split_once(':').map(|(_, id)| id).unwrap_or(&record.id).to_owned(), replacement)?;
        }
        JobKind::MovieQueue => {
            let keyed = record
                .id
                .split_once(':')
                .map(|(_, id)| id)
                .unwrap_or(&record.id);
            let donor = keyed.ends_with(DONOR_SUFFIX);
            let job_id = keyed
                .strip_suffix(DONOR_SUFFIX)
                .unwrap_or(keyed)
                .to_owned();
            let mut job = queue::load_job(&job_id)?;
            if donor {
                job.donor = Some(replacement.to_path_buf());
            } else {
                if job.ready == record.source {
                    job.ready = replacement.to_path_buf();
                }
                job.source = replacement.to_path_buf();
            }
            job.persist()?;
        }
    }
    Ok(())
}

/// Retry one tracked item. When the source is back, the identity is
/// refreshed and the item returns to the queue with a fresh attempt
/// budget; when it is still missing, the search runs again so the user
/// sees the current candidates.
pub fn retry(store: &mut RecoveryStore, policy: &RecoveryPolicy, id: &str) -> R<RecoveryRecord> {
    let mut record = store
        .record(id)
        .cloned()
        .ok_or_else(|| format!("No moved-media record {id:?}"))?;
    if record.source.is_file() || record.source.is_dir() {
        let observed = if record.source.is_dir() {
            ContentIdentity::observe_folder(&record.source)
        } else {
            ContentIdentity::observe_file(&record.source, policy.verify_digest)
        };
        if let Ok(identity) = observed {
            record.identity = identity;
        }
        record.state = RecoveryState::Present;
        record.resolution = None;
        record.matches = Vec::new();
        record.duplicates = Vec::new();
        rearm_queue_item(&record)?;
    } else {
        record.matches =
            search_candidates(&record.source, &record.identity, record.identity.is_folder, policy);
        record.duplicates = duplicate_groups(&record.matches);
    }
    record.updated_ms = now_ms();
    store.upsert(record.clone());
    store.save()?;
    Ok(record)
}

/// Park one tracked item out of the way without touching its media.
pub fn skip(store: &mut RecoveryStore, id: &str) -> R<RecoveryRecord> {
    let mut record = store
        .record(id)
        .cloned()
        .ok_or_else(|| format!("No moved-media record {id:?}"))?;
    match record.kind {
        JobKind::Batch => {
            let mut queue = BatchQueue::open(&BatchQueue::default_path())?;
            queue.skip(&record.id.split_once(':').map(|(_, id)| id).unwrap_or(&record.id).to_owned())?;
        }
        JobKind::MovieQueue => {
            let keyed = record
                .id
                .split_once(':')
                .map(|(_, id)| id)
                .unwrap_or(&record.id);
            let job_id = keyed
                .strip_suffix(DONOR_SUFFIX)
                .unwrap_or(keyed)
                .to_owned();
            let mut job = queue::load_job(&job_id)?;
            if !matches!(job.phase.as_str(), "Skipped" | "Saved" | "Archived") {
                job.phase = "Skipped".into();
                job.persist()?;
            }
        }
    }
    record.state = RecoveryState::Skipped;
    record.resolution = Some(Resolution {
        action: "skip".into(),
        path: None,
        at_ms: now_ms(),
    });
    record.updated_ms = now_ms();
    store.upsert(record.clone());
    store.save()?;
    Ok(record)
}

/// Remove one tracked item from its queue. The ledger keeps the record as
/// an audit trail; no user media is deleted unless `delete_file` asks for
/// the saved output to go with it.
pub fn remove_item(store: &mut RecoveryStore, id: &str, delete_file: bool) -> R<RecoveryRecord> {
    let record = store
        .record(id)
        .cloned()
        .ok_or_else(|| format!("No moved-media record {id:?}"))?;
    match record.kind {
        JobKind::Batch => {
            let mut queue = BatchQueue::open(&BatchQueue::default_path())?;
            queue.remove(&record.id.split_once(':').map(|(_, id)| id).unwrap_or(&record.id).to_owned())?;
        }
        JobKind::MovieQueue => {
            let keyed = record
                .id
                .split_once(':')
                .map(|(_, id)| id)
                .unwrap_or(&record.id);
            if keyed.ends_with(DONOR_SUFFIX) {
                // The donor leaves no file of its own; the job keeps its
                // donor field cleared by the next scan's enumeration only
                // when the job itself is removed. Clear the donor here.
                let job_id = keyed.strip_suffix(DONOR_SUFFIX).unwrap_or(keyed).to_owned();
                let mut job = queue::load_job(&job_id)?;
                job.donor = None;
                job.persist()?;
            } else {
                let job_id = keyed.to_owned();
                let mut jobs = queue::history();
                queue::remove_job_entry(&mut jobs, &job_id, delete_file)?;
            }
        }
    }
    let mut updated = record;
    updated.state = RecoveryState::Removed;
    updated.resolution = Some(Resolution {
        action: "remove".into(),
        path: None,
        at_ms: now_ms(),
    });
    updated.matches = Vec::new();
    updated.duplicates = Vec::new();
    updated.updated_ms = now_ms();
    store.upsert(updated.clone());
    store.save()?;
    Ok(updated)
}

/// Return one queue item to the dispatch pool after a successful retry.
fn rearm_queue_item(record: &RecoveryRecord) -> R<()> {
    let keyed = record
        .id
        .split_once(':')
        .map(|(_, id)| id)
        .unwrap_or(&record.id)
        .to_owned();
    match record.kind {
        JobKind::Batch => {
            let mut queue = BatchQueue::open(&BatchQueue::default_path())?;
            queue.rearm(&keyed)?;
        }
        JobKind::MovieQueue => {
            let job_id = keyed.strip_suffix(DONOR_SUFFIX).unwrap_or(&keyed).to_owned();
            let mut job = queue::load_job(&job_id)?;
            if job.phase == "Skipped" {
                job.phase = "Queued".into();
                job.persist()?;
            }
        }
    }
    Ok(())
}

/// One ledger record as JSON.
pub fn record_to_json(record: &RecoveryRecord) -> Value {
    serde_json::to_value(record).unwrap_or_else(|_| json!({"id": record.id, "state": "present"}))
}

/// The status report: the policy in force, the state counts, and every
/// record in the ledger.
pub fn status_json(policy: &RecoveryPolicy, store: &RecoveryStore) -> Value {
    let counts = |state: RecoveryState| {
        store
            .records()
            .values()
            .filter(|record| record.state == state)
            .count()
    };
    json!({
        "policy": policy.to_json(),
        "counts": {
            "total": store.records().len(),
            "present": counts(RecoveryState::Present),
            "missing": counts(RecoveryState::Missing),
            "linked": counts(RecoveryState::Linked),
            "skipped": counts(RecoveryState::Skipped),
            "removed": counts(RecoveryState::Removed),
        },
        "items": store.records().values().map(record_to_json).collect::<Vec<_>>(),
    })
}

/// Serve one moved-media action for the RPC and MCP surfaces. Every call
/// opens the ledger, performs one action, and returns JSON.
pub fn dispatch(cfg: &queue::Config, key: &str, args: &Value) -> R<Value> {
    let mut store = RecoveryStore::open(&RecoveryStore::default_path())?;
    let policy = RecoveryPolicy::from_config(cfg);
    match key {
        "moved_media_status" => Ok(status_json(&policy, &store)),
        "moved_media_scan" => {
            let report = scan(&mut store, &policy)?;
            Ok(report.to_json())
        }
        "moved_media_relink" => {
            let id = arg_str(args, "id")?;
            let path = arg_str(args, "path")?;
            let force = args.get("force").and_then(Value::as_bool).unwrap_or(false);
            let record = relink(&mut store, &policy, &id, Path::new(&path), force)?;
            Ok(record_to_json(&record))
        }
        "moved_media_retry" => {
            let id = arg_str(args, "id")?;
            let record = retry(&mut store, &policy, &id)?;
            Ok(record_to_json(&record))
        }
        "moved_media_skip" => {
            let id = arg_str(args, "id")?;
            let record = skip(&mut store, &id)?;
            Ok(record_to_json(&record))
        }
        "moved_media_remove" => {
            let id = arg_str(args, "id")?;
            let delete_file = args
                .get("delete_file")
                .and_then(Value::as_bool)
                .unwrap_or(false);
            let record = remove_item(&mut store, &id, delete_file)?;
            Ok(record_to_json(&record))
        }
        other => Err(format!("Unknown moved-media action: {other}")),
    }
}

/// Read one required string argument.
fn arg_str(args: &Value, name: &str) -> R<String> {
    args.get(name)
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|text| !text.is_empty())
        .map(str::to_owned)
        .ok_or_else(|| format!("Missing {name} argument"))
}

#[cfg(test)]
mod tests {
    use super::{
        duplicate_groups, grade_digest, has_media_ext, resolve_workers, CandidateMatch,
        ContentIdentity, JobKind, MatchGrade, RecoveryPolicy, RecoveryRecord, RecoveryState,
        RecoveryStore,
    };
    use serde_json::json;
    use std::{fs, path::{Path, PathBuf}};

    /// A scratch folder inside the lane's own bloat tree, unique per test.
    fn scratch(tag: &str) -> PathBuf {
        let stamp = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("bloat/tmp")
            .join(format!("mm-unit-{tag}-{}-{stamp}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn policy(depth: usize, matches: usize) -> RecoveryPolicy {
        RecoveryPolicy {
            folders: Vec::new(),
            max_depth: depth,
            verify_digest: true,
            max_matches: matches,
            workers: 0,
        }
    }

    #[test]
    fn media_extension_recognition() {
        assert!(has_media_ext(Path::new("a/movie.mp4")));
        assert!(has_media_ext(Path::new("a/movie.MKV")));
        assert!(has_media_ext(Path::new("a/song.flac")));
        assert!(has_media_ext(Path::new("a/title.vob")));
        assert!(!has_media_ext(Path::new("a/notes.txt")));
        assert!(!has_media_ext(Path::new("a/movie")));
        assert!(!has_media_ext(Path::new("a/tool.exe")));
    }

    #[test]
    fn persisted_names_are_stable() {
        // The ledger on disk uses these exact names; a rename would orphan
        // every saved record, so the serde casing is part of the contract.
        assert_eq!(serde_json::to_value(RecoveryState::Present).unwrap(), json!("present"));
        assert_eq!(serde_json::to_value(RecoveryState::Missing).unwrap(), json!("missing"));
        assert_eq!(serde_json::to_value(RecoveryState::Linked).unwrap(), json!("linked"));
        assert_eq!(serde_json::to_value(RecoveryState::Skipped).unwrap(), json!("skipped"));
        assert_eq!(serde_json::to_value(RecoveryState::Removed).unwrap(), json!("removed"));
        assert_eq!(serde_json::to_value(JobKind::Batch).unwrap(), json!("batch"));
        assert_eq!(serde_json::to_value(JobKind::MovieQueue).unwrap(), json!("movie_queue"));
        assert_eq!(serde_json::to_value(MatchGrade::Identical).unwrap(), json!("identical"));
        assert_eq!(serde_json::to_value(MatchGrade::Structural).unwrap(), json!("structural"));
        assert_eq!(serde_json::to_value(MatchGrade::Unverified).unwrap(), json!("unverified"));
        // And every name round-trips back to its variant.
        assert_eq!(
            serde_json::from_value::<RecoveryState>(json!("linked")).unwrap(),
            RecoveryState::Linked
        );
        assert_eq!(
            serde_json::from_value::<JobKind>(json!("movie_queue")).unwrap(),
            JobKind::MovieQueue
        );
    }

    #[test]
    fn observe_file_records_identity_and_optional_digest() {
        let dir = scratch("observe");
        let file = dir.join("clip.bin");
        fs::write(&file, b"abc123").unwrap();
        let with_digest = ContentIdentity::observe_file(&file, true).unwrap();
        assert_eq!(with_digest.size, 6);
        assert!(!with_digest.fingerprint.is_empty());
        assert!(with_digest.digest.is_some());
        assert!(!with_digest.is_folder);
        assert!(!with_digest.is_empty());
        // Verification off still records the structural identity, no digest.
        let without = ContentIdentity::observe_file(&file, false).unwrap();
        assert_eq!(without.size, 6);
        assert!(!without.fingerprint.is_empty());
        assert!(without.digest.is_none());
        // The same bytes always fingerprint the same.
        assert_eq!(with_digest.fingerprint, without.fingerprint);
    }

    #[test]
    fn grade_digest_separates_identical_from_different() {
        let dir = scratch("grade");
        let a = dir.join("a.bin");
        let b = dir.join("b.bin");
        fs::write(&a, b"content-a").unwrap();
        fs::write(&b, b"content-b-different").unwrap();
        let identity = ContentIdentity::observe_file(&a, true).unwrap();
        // The recorded source grades its own content Identical.
        assert_eq!(grade_digest(&a, &identity).0, MatchGrade::Identical);
        // Different content grades only Structural.
        assert_eq!(grade_digest(&b, &identity).0, MatchGrade::Structural);
        // An identity with no digest can never confirm Identical.
        let mut no_digest = identity.clone();
        no_digest.digest = None;
        assert_eq!(grade_digest(&a, &no_digest).0, MatchGrade::Structural);
    }

    #[test]
    fn duplicate_groups_need_repeated_copies() {
        let candidate = |path: &str, digest: Option<&str>| CandidateMatch {
            path: path.into(),
            size: 10,
            grade: MatchGrade::Identical,
            digest: digest.map(str::to_owned),
        };
        let a = candidate("a.mp4", Some("d1"));
        let b = candidate("b.mp4", Some("d1"));
        let c = candidate("c.mp4", Some("d2"));
        let no_digest = candidate("d.mp4", None);
        // Two copies sharing one digest form one group.
        let groups = duplicate_groups(&[a.clone(), b.clone()]);
        assert_eq!(groups.len(), 1);
        assert_eq!(groups[0].digest, "d1");
        assert_eq!(groups[0].paths.len(), 2);
        // A single copy, two different digests, and missing digests do not.
        assert!(duplicate_groups(&[a.clone()]).is_empty());
        assert!(duplicate_groups(&[a.clone(), c.clone()]).is_empty());
        assert!(duplicate_groups(&[no_digest.clone(), no_digest]).is_empty());
    }

    #[test]
    fn policy_validation_rejects_unusable_settings() {
        assert!(policy(4, 16).validate().is_ok());
        assert!(policy(0, 16).validate().is_err());
        assert!(policy(4, 0).validate().is_err());
    }

    #[test]
    fn explicit_worker_count_is_honoured_without_clamping() {
        // R16: an explicit worker count is respected exactly; no ceiling
        // clamps it down, however large.
        let mut p = policy(4, 16);
        p.workers = 1;
        assert_eq!(resolve_workers(&p), 1);
        p.workers = 7;
        assert_eq!(resolve_workers(&p), 7);
        p.workers = 128;
        assert_eq!(resolve_workers(&p), 128);
    }

    #[test]
    fn ledger_persists_across_reopen() {
        let dir = scratch("ledger");
        let path = dir.join("moved-media.json");
        let record = RecoveryRecord {
            id: "batch:1700000000001-1".into(),
            kind: JobKind::Batch,
            title: "Feature".into(),
            source: dir.join("feature.mp4"),
            identity: ContentIdentity::default(),
            state: RecoveryState::Missing,
            matches: Vec::new(),
            duplicates: Vec::new(),
            resolution: None,
            updated_ms: 1_700_000_000_000,
        };
        let mut store = RecoveryStore::open(&path).unwrap();
        assert!(store.record("batch:1700000000001-1").is_none());
        store.upsert(record.clone());
        store.save().unwrap();
        // A fresh open — as after an application restart — reads it back.
        let reopened = RecoveryStore::open(&path).unwrap();
        assert_eq!(reopened.record("batch:1700000000001-1"), Some(&record));
    }
}