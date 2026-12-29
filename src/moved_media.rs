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
    sync::{
        atomic::{AtomicBool, Ordering},
        Condvar, Mutex, OnceLock,
    },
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

/// True when `path` carries a recognised media extension according to the
/// product's authoritative supported-format lists: watch-folder video, audio,
/// and disc-image inputs plus the organizer's default and runtime-configured
/// media extensions.
pub fn has_media_ext(path: &Path) -> bool {
    if disc_library::watch_folder_convert::classify_file(path).is_some()
        || disc_library::media_organizer::is_media(path)
    {
        return true;
    }
    let configured = crate::library::configured_extensions();
    disc_library::media_organizer::is_media_with(path, &configured)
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

    /// Observe the complete identity of the folder at `root` from every
    /// directory and file inside it, with no entry or depth cap.
    ///
    /// The structural `fingerprint` hashes every relative directory and file
    /// path together with each file's byte size and structural fingerprint.
    /// When `verify_digest` is true, `digest` hashes the full streaming
    /// SHA-256 content digest of every byte in every file.
    pub fn observe_folder(root: &Path, verify_digest: bool) -> R<Self> {
        let meta = fs::metadata(root).msg()?;
        if !meta.is_dir() {
            return Err(format!("{} is not a folder", root.display()));
        }
        let tree = collect_folder_tree(root, None)?
            .ok_or_else(|| format!("Cannot inspect folder {}", root.display()))?;
        let fingerprint = folder_fingerprint(&tree)?;
        let digest = if verify_digest {
            Some(folder_digest(&tree)?)
        } else {
            None
        };
        Ok(Self {
            size: tree.total_size,
            modified_ms: mtime_ms(&meta),
            fingerprint,
            digest,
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

/// The complete, deterministically ordered directory and file inventory of a
/// folder tree.
struct FolderTree {
    dirs: Vec<String>,
    files: Vec<(String, u64, PathBuf)>,
    total_size: u64,
}

/// Normalize a path relative to `root` using forward slashes so folder
/// identities match identically across platforms.
fn relative_key(root: &Path, path: &Path) -> String {
    let rel = path.strip_prefix(root).unwrap_or(path);
    rel.components()
        .map(|component| component.as_os_str().to_string_lossy())
        .collect::<Vec<_>>()
        .join("/")
}

/// Walk every directory and file under `root` without entry-count or depth
/// caps. When `size_limit` is `Some(limit)`, returns `Ok(None)` early as soon
/// as the accumulated byte size exceeds `limit`.
fn collect_folder_tree(root: &Path, size_limit: Option<u64>) -> R<Option<FolderTree>> {
    let canonical_root = fs::canonicalize(root).msg()?;
    let mut visited_dirs = BTreeSet::new();
    visited_dirs.insert(canonical_root);
    let mut tree = FolderTree {
        dirs: Vec::new(),
        files: Vec::new(),
        total_size: 0,
    };
    if !walk_folder_tree(root, root, size_limit, &mut visited_dirs, &mut tree)? {
        return Ok(None);
    }
    tree.dirs.sort();
    tree.files.sort_by(|a, b| a.0.cmp(&b.0));
    Ok(Some(tree))
}

fn walk_folder_tree(
    root: &Path,
    dir: &Path,
    size_limit: Option<u64>,
    visited_dirs: &mut BTreeSet<PathBuf>,
    tree: &mut FolderTree,
) -> R<bool> {
    let read = fs::read_dir(dir).map_err(|e| format!("Cannot read {}: {e}", dir.display()))?;
    for entry in read {
        let entry = entry.map_err(|e| format!("Cannot read entry in {}: {e}", dir.display()))?;
        let file_type = entry
            .file_type()
            .map_err(|e| format!("Cannot inspect {}: {e}", entry.path().display()))?;
        let path = entry.path();
        if file_type.is_dir() {
            let canonical = fs::canonicalize(&path)
                .map_err(|e| format!("Cannot inspect {}: {e}", path.display()))?;
            if !visited_dirs.insert(canonical) {
                continue;
            }
            tree.dirs.push(relative_key(root, &path));
            if !walk_folder_tree(root, &path, size_limit, visited_dirs, tree)? {
                return Ok(false);
            }
        } else if file_type.is_file() {
            let len = entry
                .metadata()
                .map_err(|e| format!("Cannot inspect {}: {e}", path.display()))?
                .len();
            tree.total_size = tree.total_size.saturating_add(len);
            if let Some(limit) = size_limit {
                if tree.total_size > limit {
                    return Ok(false);
                }
            }
            tree.files.push((relative_key(root, &path), len, path));
        }
    }
    Ok(true)
}

/// Compute the structural fingerprint of every directory and file in `tree`.
fn folder_fingerprint(tree: &FolderTree) -> R<String> {
    let mut hasher = Sha256::new();
    hasher.update(b"disc-library-folder-fingerprint\0");
    for rel in &tree.dirs {
        hasher.update(b"D\0");
        hasher.update(rel.as_bytes());
        hasher.update([0]);
    }
    for (rel, len, path) in &tree.files {
        let fp = content_fingerprint::fingerprint(path, *len)?;
        hasher.update(b"F\0");
        hasher.update(rel.as_bytes());
        hasher.update([0]);
        hasher.update(len.to_be_bytes());
        hasher.update(fp.as_bytes());
        hasher.update([0]);
    }
    Ok(format!("{:x}", hasher.finalize()))
}

/// Compute the full byte-for-byte content digest of every directory and file
/// in `tree`.
fn folder_digest(tree: &FolderTree) -> R<String> {
    let mut hasher = Sha256::new();
    hasher.update(b"disc-library-folder-digest\0");
    for rel in &tree.dirs {
        hasher.update(b"D\0");
        hasher.update(rel.as_bytes());
        hasher.update([0]);
    }
    for (rel, len, path) in &tree.files {
        let digest = content_fingerprint::content_digest(path)?;
        hasher.update(b"F\0");
        hasher.update(rel.as_bytes());
        hasher.update([0]);
        hasher.update(len.to_be_bytes());
        hasher.update(digest.as_bytes());
        hasher.update([0]);
    }
    Ok(format!("{:x}", hasher.finalize()))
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

impl RecoveryRecord {
    /// True when this record tracks a folder source (such as a repair donor
    /// folder) rather than a single file, so a relink expects a directory.
    pub fn expects_folder(&self) -> bool {
        self.identity.is_folder
            || self.id.ends_with(DONOR_SUFFIX)
            || self.source.is_dir()
    }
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

/// Compute the scan worker count for an explicit count, active resource mode,
/// and measured host CPU core count.
///
/// An explicit non-zero count is honoured verbatim without clamping (R16).
/// When `explicit_workers` is zero, Standard mode uses the multicore CPU
/// baseline (half of usable cores, at least 2 whenever more than one core is
/// available, or 1 on a single-core host), and Performance / YOLO modes use
/// every usable CPU core (R4, R16).
pub fn resolve_workers_for(
    explicit_workers: u32,
    mode: memory_budget::ResourceMode,
    cpu_cores: usize,
) -> usize {
    if explicit_workers > 0 {
        return explicit_workers as usize;
    }
    memory_budget::auto_parallel_encodes(mode, cpu_cores)
}

/// The number of worker threads a scan runs with. An explicit count is
/// honoured exactly (R16: no ceiling clamps it); zero defers to the active
/// resource mode and measured host CPU topology (multicore by default in
/// Standard mode, all usable cores in Performance and YOLO modes).
pub fn resolve_workers(policy: &RecoveryPolicy) -> usize {
    resolve_workers_for(
        policy.workers,
        memory_budget::shared_config().mode,
        memory_budget::host_cpu_cores(),
    )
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

struct PathLocks {
    active: Mutex<BTreeSet<PathBuf>>,
    ready: Condvar,
}

fn path_locks() -> &'static PathLocks {
    static LOCKS: OnceLock<PathLocks> = OnceLock::new();
    LOCKS.get_or_init(|| PathLocks {
        active: Mutex::new(BTreeSet::new()),
        ready: Condvar::new(),
    })
}

/// Serializes mutating operations on a recovery ledger across both threads in
/// this process and separate processes sharing the same ledger path.
struct StoreLock {
    key: PathBuf,
    file: Option<fs::File>,
}

impl Drop for StoreLock {
    fn drop(&mut self) {
        // Release the OS file lock before waking in-process waiters.
        self.file.take();
        let locks = path_locks();
        let mut active = locks.active.lock().unwrap_or_else(|e| e.into_inner());
        active.remove(&self.key);
        locks.ready.notify_all();
    }
}

fn canonical_lock_paths(path: &Path) -> R<(PathBuf, PathBuf)> {
    let abs = absolute_path(path)?;
    let parent = abs
        .parent()
        .ok_or_else(|| format!("Ledger path {} has no parent directory", abs.display()))?;
    fs::create_dir_all(parent).msg()?;
    let canonical_parent = fs::canonicalize(parent).unwrap_or_else(|_| parent.to_path_buf());
    let file_name = abs
        .file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_else(|| STORE_FILE.to_owned());
    let key = canonical_parent.join(&file_name);
    let lock_name = if file_name == STORE_FILE {
        "moved-media.lock".to_owned()
    } else {
        format!("{file_name}.lock")
    };
    Ok((key, canonical_parent.join(lock_name)))
}

fn lock_store(path: &Path) -> R<StoreLock> {
    let (key, lock_path) = canonical_lock_paths(path)?;
    let locks = path_locks();
    {
        let mut active = locks.active.lock().unwrap_or_else(|e| e.into_inner());
        while !active.insert(key.clone()) {
            active = locks.ready.wait(active).unwrap_or_else(|e| e.into_inner());
        }
    }
    let mut guard = StoreLock { key, file: None };
    let file = fs::File::options()
        .create(true)
        .read(true)
        .write(true)
        .open(&lock_path)
        .map_err(|e| format!("Cannot open {}: {e}", lock_path.display()))?;
    file.lock()
        .map_err(|e| format!("Cannot lock {}: {e}", lock_path.display()))?;
    guard.file = Some(file);
    Ok(guard)
}

#[cfg(test)]
type ScanHook = Box<dyn FnMut() + Send>;

#[cfg(test)]
fn scan_test_hook() -> &'static Mutex<Option<ScanHook>> {
    static HOOK: OnceLock<Mutex<Option<ScanHook>>> = OnceLock::new();
    HOOK.get_or_init(|| Mutex::new(None))
}

/// The durable ledger of recovery records.
pub struct RecoveryStore {
    path: PathBuf,
    records: BTreeMap<String, RecoveryRecord>,
    dirty: AtomicBool,
}

impl RecoveryStore {
    /// The default ledger path under the data home.
    pub fn default_path() -> PathBuf {
        home().join(STORE_FILE)
    }

    fn read_records(path: &Path) -> R<BTreeMap<String, RecoveryRecord>> {
        match fs::read_to_string(path) {
            Ok(text) => {
                if text.trim().is_empty() {
                    Ok(BTreeMap::new())
                } else {
                    serde_json::from_str::<BTreeMap<String, RecoveryRecord>>(&text)
                        .map_err(|e| format!("Cannot read {}: {e}", path.display()))
                }
            }
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(BTreeMap::new()),
            Err(e) => Err(format!("Cannot read {}: {e}", path.display())),
        }
    }

    /// Open the ledger at `path`. A missing file is an empty ledger; a
    /// corrupt file is an error rather than a silent reset.
    pub fn open(path: &Path) -> R<Self> {
        let records = Self::read_records(path)?;
        Ok(Self {
            path: path.to_path_buf(),
            records,
            dirty: AtomicBool::new(false),
        })
    }

    /// Reload the latest committed ledger from disk under an active lock when
    /// this handle has no unsaved local mutations, so a stale snapshot never
    /// overwrites newer state saved by another operation.
    fn refresh_if_clean(&mut self) -> R<()> {
        if !self.dirty.load(Ordering::Relaxed) {
            self.records = Self::read_records(&self.path)?;
        }
        Ok(())
    }

    fn save_unlocked(&self) -> R<()> {
        if let Some(parent) = self.path.parent() {
            fs::create_dir_all(parent).msg()?;
        }
        let text =
            serde_json::to_string_pretty(&self.records).map_err(|e| e.to_string())?;
        queue::save(&self.path, &format!("{text}\n"))?;
        self.dirty.store(false, Ordering::Relaxed);
        Ok(())
    }

    /// Write the ledger atomically.
    pub fn save(&self) -> R<()> {
        let _lock = lock_store(&self.path)?;
        self.save_unlocked()
    }

    /// Insert or replace one record.
    pub fn upsert(&mut self, record: RecoveryRecord) {
        self.records.insert(record.id.clone(), record);
        self.dirty.store(true, Ordering::Relaxed);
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
        self.dirty.store(true, Ordering::Relaxed);
        &mut self.records
    }

    /// Remove one record, returning it.
    pub fn remove_record(&mut self, id: &str) -> Option<RecoveryRecord> {
        self.dirty.store(true, Ordering::Relaxed);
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

/// Result of enumerating live queues for a recovery scan.
struct EnumeratedTargets {
    targets: Vec<Target>,
    notes: Vec<String>,
    /// Every non-terminal queue item ID currently present in a queue so a
    /// still-queued job is never marked as removed.
    still_queued_ids: BTreeSet<String>,
    /// True when the batch queue was opened and enumerated successfully.
    batch_queue_available: bool,
}

/// True when a non-terminal movie-queue job tracks a file-backed source rather
/// than an optical disc drive or directory.
fn is_file_backed_movie_job(job: &queue::Job, existing: Option<&RecoveryRecord>) -> bool {
    if job.source.as_os_str().is_empty() || job.source.is_dir() {
        return false;
    }
    if job.source.is_file() {
        return true;
    }
    // Physical optical drives (job.drive.is_some()) represent removable media
    // mounts rather than moved local files.
    if job.drive.is_some() {
        return false;
    }
    // Keep tracking any still-queued job previously observed as a file
    // regardless of extension, as well as any missing source matching the
    // authoritative supported media-format lists.
    existing.is_some_and(|rec| !rec.expects_folder()) || has_media_ext(&job.source)
}

/// Enumerate the items to track: batch-queue items that read from a file
/// and have not completed, movie-queue jobs that have not finished, and the
/// repair donor source of any job that carries one. A failure to open one
/// queue is a scoped note, never a scan failure.
fn enumerate_targets(existing: &BTreeMap<String, RecoveryRecord>) -> EnumeratedTargets {
    let mut targets = Vec::new();
    let mut notes = Vec::new();
    let mut still_queued_ids = BTreeSet::new();
    let mut batch_queue_available = false;
    match BatchQueue::open(&BatchQueue::default_path()) {
        Ok(queue) => {
            batch_queue_available = true;
            for item in queue.list() {
                if item.phase == Phase::Done {
                    continue;
                }
                let id = format!("batch:{}", item.id);
                still_queued_ids.insert(id.clone());
                if let Origin::File { path } = &item.origin {
                    targets.push(Target {
                        id,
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
        let movie_id = format!("movie:{}", job.id);
        if !terminal {
            still_queued_ids.insert(movie_id.clone());
            if is_file_backed_movie_job(&job, existing.get(&movie_id)) {
                targets.push(Target {
                    id: movie_id,
                    kind: JobKind::MovieQueue,
                    title: job.title(),
                    source: job.source.clone(),
                    folder: false,
                });
            }
        }
        if let Some(donor) = &job.donor {
            let donor_id = format!("movie:{}{DONOR_SUFFIX}", job.id);
            still_queued_ids.insert(donor_id.clone());
            let folder = donor.is_dir() || !donor.exists();
            targets.push(Target {
                id: donor_id,
                kind: JobKind::MovieQueue,
                title: format!("{} (repair source)", job.title()),
                source: donor.clone(),
                folder,
            });
        }
    }
    EnumeratedTargets {
        targets,
        notes,
        still_queued_ids,
        batch_queue_available,
    }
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
            ContentIdentity::observe_folder(&target.source, policy.verify_digest)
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
            RecoveryState::Skipped => RecoveryState::Skipped,
            RecoveryState::Removed => {
                record.resolution = None;
                RecoveryState::Present
            }
            _ => RecoveryState::Present,
        };
        record.matches = Vec::new();
        record.duplicates = Vec::new();
    } else {
        if record.identity.is_empty() && target.folder {
            // Preserve folder expectations even when a donor folder was
            // already missing before the first scan observed it.
            record.identity.is_folder = true;
        }
        record.state = match record.state {
            RecoveryState::Skipped => RecoveryState::Skipped,
            RecoveryState::Removed => {
                record.resolution = None;
                RecoveryState::Missing
            }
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
///
/// Every directory and file inside the candidate folder is verified (with no
/// entry-count or depth sampling cap). When the recorded identity carries a
/// full content digest, the candidate must match byte-for-byte to be accepted.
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
    let Ok(Some(tree)) = collect_folder_tree(path, Some(identity.size)) else {
        return;
    };
    if tree.total_size != identity.size {
        return;
    }
    let Ok(fingerprint) = folder_fingerprint(&tree) else {
        return;
    };
    if fingerprint != identity.fingerprint {
        return;
    }
    let (grade, digest) = if let Some(want_digest) = identity.digest.as_deref() {
        let Ok(got_digest) = folder_digest(&tree) else {
            return;
        };
        if got_digest != want_digest {
            return;
        }
        (MatchGrade::Identical, Some(got_digest))
    } else {
        (MatchGrade::Structural, None)
    };
    out.push(CandidateMatch {
        path: canonical,
        size: tree.total_size,
        grade,
        digest,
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
    let _lock = lock_store(&store.path)?;
    store.refresh_if_clean()?;
    #[cfg(test)]
    if let Some(mut hook) = scan_test_hook().lock().unwrap_or_else(|e| e.into_inner()).take() {
        hook();
    }
    let EnumeratedTargets {
        targets,
        mut notes,
        still_queued_ids,
        batch_queue_available,
    } = enumerate_targets(store.records());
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
    // actionable state. Still-queued jobs are never marked removed, and batch
    // items are not marked removed when the batch queue could not be opened.
    let live: BTreeSet<String> = targets.iter().map(|target| target.id.clone()).collect();
    let vanished: Vec<String> = store
        .records()
        .keys()
        .filter(|id| {
            !live.contains(*id)
                && !still_queued_ids.contains(*id)
                && (batch_queue_available || !id.starts_with("batch:"))
        })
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
            }
            report.removed += 1;
        }
    }

    report.notes = notes;
    report.items = store
        .records()
        .values()
        .filter(|record| record.state != RecoveryState::Present || !record.matches.is_empty())
        .cloned()
        .collect();
    store.save_unlocked()?;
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
    let _lock = lock_store(&store.path)?;
    store.refresh_if_clean()?;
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
    if record.expects_folder() && !replacement.is_dir() {
        return Err(format!(
            "Replacement {} must be a folder for {}",
            replacement.display(),
            record.title
        ));
    }
    if !record.expects_folder() && replacement.is_dir() {
        return Err(format!(
            "Replacement {} must be a file for {}",
            replacement.display(),
            record.title
        ));
    }
    let observed = if replacement.is_dir() {
        ContentIdentity::observe_folder(&replacement, true)?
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
    store.save_unlocked()?;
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
    let _lock = lock_store(&store.path)?;
    store.refresh_if_clean()?;
    let mut record = store
        .record(id)
        .cloned()
        .ok_or_else(|| format!("No moved-media record {id:?}"))?;
    if record.source.is_file() || record.source.is_dir() {
        let observed = if record.source.is_dir() {
            ContentIdentity::observe_folder(&record.source, policy.verify_digest)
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
        record.matches = search_candidates(
            &record.source,
            &record.identity,
            record.expects_folder(),
            policy,
        );
        record.duplicates = duplicate_groups(&record.matches);
    }
    record.updated_ms = now_ms();
    store.upsert(record.clone());
    store.save_unlocked()?;
    Ok(record)
}

/// Park one tracked item out of the way without touching its media.
pub fn skip(store: &mut RecoveryStore, id: &str) -> R<RecoveryRecord> {
    let _lock = lock_store(&store.path)?;
    store.refresh_if_clean()?;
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
    store.save_unlocked()?;
    Ok(record)
}

/// Remove one tracked item from its queue. The ledger keeps the record as
/// an audit trail; no user media is deleted unless `delete_file` asks for
/// the saved output to go with it.
pub fn remove_item(store: &mut RecoveryStore, id: &str, delete_file: bool) -> R<RecoveryRecord> {
    let _lock = lock_store(&store.path)?;
    store.refresh_if_clean()?;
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
    store.save_unlocked()?;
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
        duplicate_groups, grade_digest, grade_folder_candidate, has_media_ext, relink,
        resolve_workers, resolve_workers_for, scan, CandidateMatch, ContentIdentity, JobKind,
        MatchGrade, RecoveryPolicy, RecoveryRecord, RecoveryState, RecoveryStore,
    };
    use crate::memory_budget::{self, ResourceMode};
    use serde_json::json;
    use std::{
        collections::BTreeSet,
        fs,
        path::{Path, PathBuf},
    };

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
        assert!(has_media_ext(Path::new("a/scene.m2v")));
        assert!(has_media_ext(Path::new("a/scene.M2V")));
        assert!(has_media_ext(Path::new("a/disc.iso")));
        assert!(!has_media_ext(Path::new("a/notes.txt")));
        assert!(!has_media_ext(Path::new("a/movie")));
        assert!(!has_media_ext(Path::new("a/tool.exe")));
    }

    #[test]
    fn still_queued_m2v_and_custom_file_movie_jobs_never_marked_removed() {
        let _env_lock = crate::overrides::test_env_lock();
        let data = crate::overrides::TestDataDir::new("mm-m2v-queued");
        let incoming = data.path.join("incoming");
        let library = data.path.join("library");
        fs::create_dir_all(&incoming).unwrap();
        fs::create_dir_all(&library).unwrap();

        let m2v_orig = incoming.join("scene.m2v");
        let custom_orig = incoming.join("capture.rawclip");
        fs::write(&m2v_orig, sample_mpeg2_bytes(6, 110)).unwrap();
        fs::write(&custom_orig, sample_mpeg2_bytes(8, 150)).unwrap();

        let write_job = |id: &str, name: &str, source: &Path| {
            let dir = data.path.join("cache").join(id);
            fs::create_dir_all(&dir).unwrap();
            let lines = [
                name.to_owned(),
                String::new(),
                source.display().to_string(),
                String::new(),
                String::new(),
                "Queued".to_owned(),
                String::new(),
                "0".to_owned(),
                String::new(),
                "0".to_owned(),
                String::new(),
                String::new(),
                String::new(),
            ];
            fs::write(dir.join("job"), lines.join("\n")).unwrap();
        };
        write_job("1700000000020-1", "Elementary Scene", &m2v_orig);
        write_job("1700000000020-2", "Custom Raw Capture", &custom_orig);

        let mut p = policy(4, 16);
        p.folders.push(library.clone());
        let ledger_path = RecoveryStore::default_path();
        let mut store = RecoveryStore::open(&ledger_path).unwrap();

        let initial = scan(&mut store, &p).unwrap();
        assert_eq!(initial.scanned, 2);
        assert_eq!(initial.present, 2);
        assert_eq!(initial.missing, 0);
        assert_eq!(initial.removed, 0);

        let m2v_moved = library.join("scene.m2v");
        let custom_moved = library.join("capture.rawclip");
        fs::rename(&m2v_orig, &m2v_moved).unwrap();
        fs::rename(&custom_orig, &custom_moved).unwrap();

        let after_move = scan(&mut store, &p).unwrap();
        assert_eq!(after_move.scanned, 2);
        assert_eq!(after_move.missing, 2);
        assert_eq!(after_move.removed, 0);

        for (id, expected_path) in [
            ("movie:1700000000020-1", &m2v_moved),
            ("movie:1700000000020-2", &custom_moved),
        ] {
            let rec = store.record(id).expect("record exists");
            assert_eq!(rec.state, RecoveryState::Missing, "record {id} must be missing");
            assert!(
                rec.resolution.is_none(),
                "still-queued record {id} must not carry a removed resolution: {:?}",
                rec.resolution
            );
            let want = expected_path.canonicalize().unwrap();
            assert!(
                rec.matches.iter().any(|m| {
                    m.path.canonicalize().ok().as_ref() == Some(&want)
                        && m.grade == MatchGrade::Identical
                }),
                "record {id} must find its moved copy: {:?}",
                rec.matches
            );
        }

        // Even if an older ledger had erroneously marked a still-queued job as
        // Removed / no_longer_queued, scanning heals it back to Missing.
        if let Some(rec) = store.records_mut().get_mut("movie:1700000000020-1") {
            rec.state = RecoveryState::Removed;
            rec.resolution = Some(super::Resolution {
                action: "no_longer_queued".into(),
                path: None,
                at_ms: 1_700_000_000_000,
            });
        }
        store.save().unwrap();

        let healed = scan(&mut store, &p).unwrap();
        assert_eq!(healed.missing, 2);
        assert_eq!(healed.removed, 0);
        let rec = store.record("movie:1700000000020-1").unwrap();
        assert_eq!(rec.state, RecoveryState::Missing);
        assert!(rec.resolution.is_none());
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
    fn default_standard_scan_is_multicore_and_modes_scale_per_r4_r16() {
        // R4: single-core fallback only when the host exposes 1 usable core.
        assert_eq!(resolve_workers_for(0, ResourceMode::Standard, 1), 1);
        assert_eq!(resolve_workers_for(0, ResourceMode::Performance, 1), 1);
        assert_eq!(resolve_workers_for(0, ResourceMode::Yolo, 1), 1);
        // R4 + R16: Standard default is multicore (50% of cores, min 2 when >1 core).
        assert_eq!(resolve_workers_for(0, ResourceMode::Standard, 2), 2);
        assert_eq!(resolve_workers_for(0, ResourceMode::Standard, 3), 2);
        assert_eq!(resolve_workers_for(0, ResourceMode::Standard, 4), 2);
        assert_eq!(resolve_workers_for(0, ResourceMode::Standard, 8), 4);
        assert_eq!(resolve_workers_for(0, ResourceMode::Standard, 16), 8);
        // Performance and YOLO use all measured usable CPU cores when unset.
        assert_eq!(resolve_workers_for(0, ResourceMode::Performance, 8), 8);
        assert_eq!(resolve_workers_for(0, ResourceMode::Yolo, 8), 8);
        // Explicit worker count is honoured verbatim in every mode (no clamp).
        assert_eq!(resolve_workers_for(64, ResourceMode::Standard, 4), 64);
        assert_eq!(resolve_workers_for(1, ResourceMode::Yolo, 8), 1);
        // Live default Standard scan on a multicore host must be multicore.
        let p = policy(4, 16);
        let cores = memory_budget::host_cpu_cores();
        if cores > 1 {
            assert!(
                resolve_workers(&p) >= 2,
                "default scan must be multicore on a {cores}-core host"
            );
        }
    }

    #[test]
    fn vanished_items_increment_scan_removed_count() {
        let _env_lock = crate::overrides::test_env_lock();
        let data = crate::overrides::TestDataDir::new("mm-vanished-removed");
        let ledger_path = data.path.join("moved-media.json");
        let mut store = RecoveryStore::open(&ledger_path).unwrap();
        store.upsert(RecoveryRecord {
            id: "batch:vanished-present".into(),
            kind: JobKind::Batch,
            title: "Gone Present".into(),
            source: data.path.join("gone-present.mp4"),
            identity: ContentIdentity::default(),
            state: RecoveryState::Present,
            matches: Vec::new(),
            duplicates: Vec::new(),
            resolution: None,
            updated_ms: 1_700_000_000_000,
        });
        store.upsert(RecoveryRecord {
            id: "batch:vanished-missing".into(),
            kind: JobKind::Batch,
            title: "Gone Missing".into(),
            source: data.path.join("gone-missing.mp4"),
            identity: ContentIdentity::default(),
            state: RecoveryState::Missing,
            matches: Vec::new(),
            duplicates: Vec::new(),
            resolution: None,
            updated_ms: 1_700_000_000_000,
        });
        store.save().unwrap();

        let p = policy(4, 16);
        let first = scan(&mut store, &p).unwrap();
        assert_eq!(first.scanned, 0);
        assert_eq!(first.removed, 2);
        assert_eq!(first.items.len(), 2);
        assert!(first.items.iter().all(|r| r.state == RecoveryState::Removed));

        // A subsequent scan keeps the removed count consistent with the ledger
        // and the returned items without overwriting the recorded resolution.
        let second = scan(&mut store, &p).unwrap();
        assert_eq!(second.scanned, 0);
        assert_eq!(second.removed, 2);
        assert_eq!(second.items.len(), 2);
    }

    #[test]
    fn folder_identity_verifies_contents_for_same_names_and_sizes() {
        let dir = scratch("folder-contents");
        let original = dir.join("donor_original");
        let same_size_diff_head = dir.join("donor_diff_head");
        let same_windows_diff_interior = dir.join("donor_diff_interior");
        let exact_copy = dir.join("donor_exact_copy");
        for root in [
            &original,
            &same_size_diff_head,
            &same_windows_diff_interior,
            &exact_copy,
        ] {
            fs::create_dir_all(root.join("VIDEO_TS")).unwrap();
        }

        // 300 KiB payload so offset 80 KiB lies strictly between the 64 KiB
        // head window [0, 64 KiB) and the 64 KiB middle window [118 KiB, 182 KiB).
        let base = vec![0x42u8; 300 * 1024];
        let mut diff_head = base.clone();
        diff_head[0] ^= 0xFF;
        let mut diff_interior = base.clone();
        diff_interior[80 * 1024] ^= 0x5A;

        fs::write(original.join("VIDEO_TS/VTS_01_1.VOB"), &base).unwrap();
        fs::write(same_size_diff_head.join("VIDEO_TS/VTS_01_1.VOB"), &diff_head).unwrap();
        fs::write(
            same_windows_diff_interior.join("VIDEO_TS/VTS_01_1.VOB"),
            &diff_interior,
        )
        .unwrap();
        fs::write(exact_copy.join("VIDEO_TS/VTS_01_1.VOB"), &base).unwrap();

        let id_orig = ContentIdentity::observe_folder(&original, true).unwrap();
        let id_diff_head = ContentIdentity::observe_folder(&same_size_diff_head, true).unwrap();
        let id_diff_interior =
            ContentIdentity::observe_folder(&same_windows_diff_interior, true).unwrap();
        let id_exact = ContentIdentity::observe_folder(&exact_copy, true).unwrap();

        assert!(id_orig.is_folder);
        assert!(id_orig.digest.is_some());
        assert_eq!(id_orig.size, id_diff_head.size);
        assert_ne!(id_orig.fingerprint, id_diff_head.fingerprint);
        assert_ne!(id_orig.digest, id_diff_head.digest);

        // Interior-only byte change keeps structural windows equal, but full
        // folder digest MUST detect the difference.
        assert_eq!(id_orig.fingerprint, id_diff_interior.fingerprint);
        assert_ne!(id_orig.digest, id_diff_interior.digest);

        // Exact copy matches on size, fingerprint, and full digest.
        assert_eq!(id_orig.fingerprint, id_exact.fingerprint);
        assert_eq!(id_orig.digest, id_exact.digest);

        // Candidate grading rejects both wrong donor folders and accepts the
        // exact copy as Identical.
        let mut seen = BTreeSet::new();
        let mut out = Vec::new();
        grade_folder_candidate(&same_size_diff_head, &id_orig, &mut seen, &mut out);
        grade_folder_candidate(&same_windows_diff_interior, &id_orig, &mut seen, &mut out);
        assert!(
            out.is_empty(),
            "mismatched donor folders must never be accepted as candidates: {out:?}"
        );
        grade_folder_candidate(&exact_copy, &id_orig, &mut seen, &mut out);
        assert_eq!(out.len(), 1);
        assert_eq!(out[0].grade, MatchGrade::Identical);
        assert_eq!(out[0].digest, id_orig.digest);
    }

    #[test]
    fn folder_identity_has_no_512_entry_or_six_level_cap() {
        let dir = scratch("folder-uncapped");

        // 1. More than 512 entries (600 files): modifying only the 600th file
        // with the same byte size must produce a different fingerprint & digest.
        let large_a = dir.join("large_a");
        let large_b = dir.join("large_b");
        let large_copy = dir.join("large_copy");
        for root in [&large_a, &large_b, &large_copy] {
            fs::create_dir_all(root).unwrap();
            for idx in 0..600usize {
                let name = format!("entry_{idx:04}.bin");
                let mut payload = format!("payload-{idx:04}").into_bytes();
                if root == &large_b && idx == 599 {
                    payload[0] ^= 0xFF;
                }
                fs::write(root.join(name), payload).unwrap();
            }
        }
        let id_large_a = ContentIdentity::observe_folder(&large_a, true).unwrap();
        let id_large_b = ContentIdentity::observe_folder(&large_b, true).unwrap();
        let id_large_copy = ContentIdentity::observe_folder(&large_copy, true).unwrap();
        assert_eq!(id_large_a.size, id_large_b.size);
        assert_ne!(id_large_a.fingerprint, id_large_b.fingerprint);
        assert_ne!(id_large_a.digest, id_large_b.digest);
        assert_eq!(id_large_a.fingerprint, id_large_copy.fingerprint);
        assert_eq!(id_large_a.digest, id_large_copy.digest);

        let mut seen = BTreeSet::new();
        let mut out = Vec::new();
        grade_folder_candidate(&large_b, &id_large_a, &mut seen, &mut out);
        assert!(out.is_empty(), "600th file mismatch must be rejected");
        grade_folder_candidate(&large_copy, &id_large_a, &mut seen, &mut out);
        assert_eq!(out.len(), 1);
        assert_eq!(out[0].grade, MatchGrade::Identical);

        // 2. Deeper than six directory levels (9 levels): modifying only the
        // deepest file with the same size must produce a different identity.
        let deep_rel = Path::new("one/two/three/four/five/six/seven/eight/nine");
        let deep_a = dir.join("deep_a");
        let deep_b = dir.join("deep_b");
        let deep_copy = dir.join("deep_copy");
        for (root, bytes) in [
            (&deep_a, b"deep-clip-bytes-alpha".as_slice()),
            (&deep_b, b"deep-clip-bytes-bravo".as_slice()),
            (&deep_copy, b"deep-clip-bytes-alpha".as_slice()),
        ] {
            let leaf_dir = root.join(deep_rel);
            fs::create_dir_all(&leaf_dir).unwrap();
            fs::write(leaf_dir.join("clip.bin"), bytes).unwrap();
        }
        let id_deep_a = ContentIdentity::observe_folder(&deep_a, true).unwrap();
        let id_deep_b = ContentIdentity::observe_folder(&deep_b, true).unwrap();
        let id_deep_copy = ContentIdentity::observe_folder(&deep_copy, true).unwrap();
        assert_eq!(id_deep_a.size, id_deep_b.size);
        assert_ne!(id_deep_a.fingerprint, id_deep_b.fingerprint);
        assert_ne!(id_deep_a.digest, id_deep_b.digest);
        assert_eq!(id_deep_a.fingerprint, id_deep_copy.fingerprint);
        assert_eq!(id_deep_a.digest, id_deep_copy.digest);

        let mut seen = BTreeSet::new();
        let mut out = Vec::new();
        grade_folder_candidate(&deep_b, &id_deep_a, &mut seen, &mut out);
        assert!(out.is_empty(), "depth-9 mismatch must be rejected");
        grade_folder_candidate(&deep_copy, &id_deep_a, &mut seen, &mut out);
        assert_eq!(out.len(), 1);
        assert_eq!(out[0].grade, MatchGrade::Identical);
    }

    #[test]
    fn relink_rejects_wrong_donor_folder_without_force_and_enforces_kind() {
        let dir = scratch("relink-donor");
        let original = dir.join("donor_orig");
        let decoy = dir.join("donor_decoy");
        let stray_file = dir.join("not_a_folder.vob");
        fs::create_dir_all(original.join("VIDEO_TS")).unwrap();
        fs::create_dir_all(decoy.join("VIDEO_TS")).unwrap();
        fs::write(original.join("VIDEO_TS/VTS_01_1.VOB"), b"donor-bytes-one").unwrap();
        fs::write(decoy.join("VIDEO_TS/VTS_01_1.VOB"), b"donor-bytes-two").unwrap();
        fs::write(&stray_file, b"donor-bytes-one").unwrap();

        let id = "movie:donor-unit@donor";
        let identity = ContentIdentity::observe_folder(&original, true).unwrap();
        let mut store = RecoveryStore::open(&dir.join("moved-media.json")).unwrap();
        store.upsert(RecoveryRecord {
            id: id.into(),
            kind: JobKind::MovieQueue,
            title: "Donor Movie (repair source)".into(),
            source: original.clone(),
            identity,
            state: RecoveryState::Missing,
            matches: Vec::new(),
            duplicates: Vec::new(),
            resolution: None,
            updated_ms: 1_700_000_000_000,
        });
        let p = policy(4, 16);

        // Wrong donor folder with same name and byte size is refused without force.
        let err = relink(&mut store, &p, id, &decoy, false).unwrap_err();
        assert!(err.contains("--force"), "unexpected error: {err}");

        // Passing a file when the record expects a folder is refused even with force.
        let err = relink(&mut store, &p, id, &stray_file, true).unwrap_err();
        assert!(err.contains("must be a folder"), "unexpected error: {err}");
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

    fn sample_mpeg2_bytes(frames: u32, luma: u8) -> Vec<u8> {
        use disc_library::media_pipeline::mpeg2::{
            generate_mpeg2_clip, Mpeg2ClipSpec, VideoAspect,
        };
        generate_mpeg2_clip(&Mpeg2ClipSpec {
            width: 320,
            height: 240,
            aspect: VideoAspect::Ratio4x3,
            frame_count: frames,
            telecined: false,
            letterboxed: false,
            luma_level: luma,
        })
    }

    #[test]
    fn stale_scan_snapshot_cannot_overwrite_newer_relink() {
        let _env_lock = crate::overrides::test_env_lock();
        let data = crate::overrides::TestDataDir::new("mm-stale-scan");
        let incoming = data.path.join("incoming");
        let library = data.path.join("library");
        fs::create_dir_all(&incoming).unwrap();
        fs::create_dir_all(&library).unwrap();

        let original = incoming.join("feature.mpg");
        fs::write(&original, sample_mpeg2_bytes(6, 100)).unwrap();

        let mut bq =
            crate::batch_queue::BatchQueue::open(&crate::batch_queue::BatchQueue::default_path())
                .unwrap();
        let item = bq.enqueue_file("Feature", &original).unwrap();
        let record_id = format!("batch:{}", item.id);

        let mut p = policy(4, 16);
        p.folders.push(library.clone());
        let ledger_path = RecoveryStore::default_path();

        let mut store = RecoveryStore::open(&ledger_path).unwrap();
        assert_eq!(scan(&mut store, &p).unwrap().present, 1);

        let moved = library.join("feature.mpg");
        fs::rename(&original, &moved).unwrap();
        assert_eq!(scan(&mut store, &p).unwrap().missing, 1);

        // Open two independent snapshots before either operation runs.
        let mut stale_scan_store = RecoveryStore::open(&ledger_path).unwrap();
        let mut relink_store = RecoveryStore::open(&ledger_path).unwrap();

        // Relink commits newer Linked state first.
        let linked = relink(&mut relink_store, &p, &record_id, &moved, false).unwrap();
        assert_eq!(linked.state, RecoveryState::Linked);

        // A scan using the earlier snapshot must refresh under lock and keep
        // Linked rather than overwriting with stale Missing state.
        let report = scan(&mut stale_scan_store, &p).unwrap();
        assert_eq!(report.linked, 1);
        assert_eq!(report.missing, 0);

        let reopened = RecoveryStore::open(&ledger_path).unwrap();
        let rec = reopened.record(&record_id).unwrap();
        assert_eq!(rec.state, RecoveryState::Linked);
        assert_eq!(
            rec.source.canonicalize().ok(),
            moved.canonicalize().ok(),
            "persisted record must keep relinked source"
        );
    }

    #[test]
    fn concurrent_scan_and_relink_serialize_without_losing_updates() {
        let _env_lock = crate::overrides::test_env_lock();
        let data = crate::overrides::TestDataDir::new("mm-concurrent-lock");
        let incoming = data.path.join("incoming");
        let library = data.path.join("library");
        fs::create_dir_all(&incoming).unwrap();
        fs::create_dir_all(&library).unwrap();

        let original = incoming.join("clip.mpg");
        fs::write(&original, sample_mpeg2_bytes(6, 120)).unwrap();

        let mut bq =
            crate::batch_queue::BatchQueue::open(&crate::batch_queue::BatchQueue::default_path())
                .unwrap();
        let item = bq.enqueue_file("Concurrent Clip", &original).unwrap();
        let record_id = format!("batch:{}", item.id);

        let mut p = policy(4, 16);
        p.folders.push(library.clone());
        let ledger_path = RecoveryStore::default_path();

        let mut store = RecoveryStore::open(&ledger_path).unwrap();
        assert_eq!(scan(&mut store, &p).unwrap().present, 1);

        let moved = library.join("clip.mpg");
        fs::rename(&original, &moved).unwrap();
        assert_eq!(scan(&mut store, &p).unwrap().missing, 1);

        // Deterministically pause the background scan while it holds StoreLock,
        // then start a concurrent relink and verify it blocks until scan finishes.
        let (entered_tx, entered_rx) = std::sync::mpsc::channel::<()>();
        let (release_tx, release_rx) = std::sync::mpsc::channel::<()>();
        *super::scan_test_hook().lock().unwrap() = Some(Box::new(move || {
            let _ = entered_tx.send(());
            let _ = release_rx.recv();
        }));

        let scan_path = ledger_path.clone();
        let scan_policy = p.clone();
        let scan_thread = std::thread::spawn(move || {
            let mut s = RecoveryStore::open(&scan_path)?;
            scan(&mut s, &scan_policy)
        });

        entered_rx
            .recv_timeout(std::time::Duration::from_secs(5))
            .expect("scan thread entered critical section");

        let (relink_done_tx, relink_done_rx) = std::sync::mpsc::channel::<()>();
        let relink_path = ledger_path.clone();
        let relink_policy = p.clone();
        let relink_id = record_id.clone();
        let relink_moved = moved.clone();
        let relink_thread = std::thread::spawn(move || {
            let mut s = RecoveryStore::open(&relink_path)?;
            let out = relink(&mut s, &relink_policy, &relink_id, &relink_moved, false);
            let _ = relink_done_tx.send(());
            out
        });

        // While scan holds the lock, relink must stay serialized behind it.
        assert!(
            relink_done_rx
                .recv_timeout(std::time::Duration::from_millis(80))
                .is_err(),
            "relink must wait until the in-flight scan releases the ledger lock"
        );

        release_tx.send(()).unwrap();
        let scan_res = scan_thread.join().unwrap().unwrap();
        let relink_res = relink_thread.join().unwrap().unwrap();
        assert_eq!(scan_res.missing, 1);
        assert_eq!(relink_res.state, RecoveryState::Linked);

        // Final persisted state must retain the relink and never revert to Missing.
        let reopened = RecoveryStore::open(&ledger_path).unwrap();
        let rec = reopened.record(&record_id).unwrap();
        assert_eq!(rec.state, RecoveryState::Linked);
        assert_eq!(rec.source.canonicalize().ok(), moved.canonicalize().ok());

        let mut verify_store = RecoveryStore::open(&ledger_path).unwrap();
        let follow_up = scan(&mut verify_store, &p).unwrap();
        assert_eq!(follow_up.linked, 1);
        assert_eq!(follow_up.missing, 0);
    }

    #[test]
    fn independent_store_handles_preserve_each_others_updates() {
        let _env_lock = crate::overrides::test_env_lock();
        let data = crate::overrides::TestDataDir::new("mm-independent-handles");
        let incoming = data.path.join("incoming");
        let library = data.path.join("library");
        fs::create_dir_all(&incoming).unwrap();
        fs::create_dir_all(&library).unwrap();

        let clip_a = incoming.join("a.mpg");
        let clip_b = incoming.join("b.mpg");
        fs::write(&clip_a, sample_mpeg2_bytes(6, 90)).unwrap();
        fs::write(&clip_b, sample_mpeg2_bytes(8, 140)).unwrap();

        let mut bq =
            crate::batch_queue::BatchQueue::open(&crate::batch_queue::BatchQueue::default_path())
                .unwrap();
        let item_a = bq.enqueue_file("Clip A", &clip_a).unwrap();
        let item_b = bq.enqueue_file("Clip B", &clip_b).unwrap();
        let id_a = format!("batch:{}", item_a.id);
        let id_b = format!("batch:{}", item_b.id);

        let mut p = policy(4, 16);
        p.folders.push(library.clone());
        let ledger_path = RecoveryStore::default_path();

        let mut store = RecoveryStore::open(&ledger_path).unwrap();
        assert_eq!(scan(&mut store, &p).unwrap().present, 2);

        let moved_a = library.join("a.mpg");
        let moved_b = library.join("b.mpg");
        fs::rename(&clip_a, &moved_a).unwrap();
        fs::rename(&clip_b, &moved_b).unwrap();
        assert_eq!(scan(&mut store, &p).unwrap().missing, 2);

        // Open both handles against the same Missing snapshot before either writes.
        let mut handle_a = RecoveryStore::open(&ledger_path).unwrap();
        let mut handle_b = RecoveryStore::open(&ledger_path).unwrap();

        relink(&mut handle_a, &p, &id_a, &moved_a, false).unwrap();
        super::skip(&mut handle_b, &id_b).unwrap();

        let reopened = RecoveryStore::open(&ledger_path).unwrap();
        assert_eq!(reopened.record(&id_a).unwrap().state, RecoveryState::Linked);
        assert_eq!(reopened.record(&id_b).unwrap().state, RecoveryState::Skipped);
    }
}