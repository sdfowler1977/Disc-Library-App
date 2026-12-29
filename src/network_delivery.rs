//! Resilient delivery of media files to a destination drive, local or
//! network.
//!
//! A delivery moves one source file onto a destination root - a local disk
//! or an SMB or NFS network share - and proves the result before the job
//! is called complete. The bytes are copied in chunks into a staging
//! directory inside the destination root, so the final move is an atomic
//! no-replace rename on the destination filesystem. Every chunk is hashed
//! as it is written and its digest is journaled, so a transient disconnect
//! resumes from the last durable chunk instead of restarting. Before the
//! first byte moves, the destination volume is checked for free space.
//! After the rename the delivered file is read back from the destination
//! drive and re-hashed against the source digest; a job is never marked
//! complete until those bytes verify.
//!
//! The destination folder must already be present: a disconnected share is
//! an error, never a folder quietly created on the local disk. A
//! destination that already holds the identical bytes is proven and
//! returned without copying; a different file of that name is refused
//! rather than replaced in silence. Every step is journaled before it
//! happens, so a crash between steps is recovered by `recover`.
//!
//! The engine holds no unsafe code and starts no external program: the
//! SHA-256 digest comes from the vendored crypto library, the no-replace
//! move and the free-space query come from the product's own operating
//! system boundary crate, and the destination classification reads the
//! system mount table directly.

use crate::disc::{clean, Io, R};
use serde_json::{json, Map, Value as J};
use sha2::{Digest, Sha256};
use std::{
    fs::{self, File, OpenOptions},
    io::{self, ErrorKind, Read, Seek, SeekFrom, Write},
    path::{Path, PathBuf},
    thread,
    time::{Duration, SystemTime, UNIX_EPOCH},
};

/// The staging folder created inside the destination root. The staged file
/// lives on the destination filesystem, so the final move into place is an
/// atomic rename that can never cross a filesystem.
pub const STAGING_DIR: &str = ".delivery-staging";

/// The delivery journal, kept beside the staged files in the staging
/// folder.
const JOURNAL_NAME: &str = "delivery.jsonl";

/// The default copy chunk size.
pub const DEFAULT_CHUNK_BYTES: usize = 1 << 20;

/// Where a destination drive sits: a local disk or a network share.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DestinationKind {
    /// The drive is attached to this machine.
    Local,
    /// The drive is reached over the network, such as an SMB or NFS share.
    Network,
}

impl DestinationKind {
    /// The neutral label the product reports for this kind.
    pub fn label(self) -> &'static str {
        match self {
            Self::Local => "local",
            Self::Network => "network",
        }
    }
}

// ---------------------------------------------------------------------------
// Destination classification
// ---------------------------------------------------------------------------

/// The filesystem types that mark a mount as a network share.
const NETWORK_FSTYPES: [&str; 8] = [
    "nfs",
    "nfs4",
    "cifs",
    "smb2",
    "smb3",
    "smbfs",
    "9p",
    "fuse.sshfs",
];

/// One row of a mount table: the source and the filesystem type of one
/// mount.
struct MountRow {
    source: String,
    fstype: String,
}

/// Classifies a destination path. A UNC path is always a network share. On
/// Windows a drive letter is a network share when it maps to a share root.
/// Elsewhere the mount that contains the path decides: a network filesystem
/// type marks the path as a network share, anything else is local.
pub fn classify(path: &Path) -> DestinationKind {
    classify_with_mounts(path, &read_mount_table())
}

/// Classifies a destination path against a mount table instead of the live
/// one, keeping the path-shape rules (UNC and Windows drive letters) that
/// never depend on a mount table.
pub fn classify_with_mounts(path: &Path, mounts: &str) -> DestinationKind {
    let raw = path.to_string_lossy().to_string();
    if raw.starts_with("\\\\") {
        return DestinationKind::Network;
    }
    #[cfg(target_os = "windows")]
    if let Some(kind) = drive_kind(&raw) {
        return kind;
    }
    classify_mounts(path, mounts)
}

/// The live system mount table, for callers that classify several paths
/// against the same snapshot.
pub(crate) fn mount_table() -> String {
    read_mount_table()
}

/// The kind a Windows drive letter names: a mapped share is a network
/// destination, an unmapped letter is a local path. None when the path
/// carries no drive letter.
#[cfg(target_os = "windows")]
fn drive_kind(raw: &str) -> Option<DestinationKind> {
    let bytes = raw.as_bytes();
    if bytes.len() < 2 || !bytes[0].is_ascii_alphabetic() || bytes[1] != b':' {
        return None;
    }
    let letter = bytes[0].to_ascii_uppercase();
    Some(match disc_os_ffi::fs::mapped_network_share(letter) {
        Some(_) => DestinationKind::Network,
        None => DestinationKind::Local,
    })
}

/// Classifies a destination path against a mount table instead of the live
/// one, so the rule is testable without a network mount present.
pub fn classify_mounts(path: &Path, mounts: &str) -> DestinationKind {
    match network_row(path, mounts) {
        Some(_) => DestinationKind::Network,
        None => DestinationKind::Local,
    }
}

/// The network mount row containing `path`, if any: the longest mount point
/// that contains the path and whose filesystem type is a network type.
fn network_row(path: &Path, mounts: &str) -> Option<MountRow> {
    mount_row(path, mounts, true)
}

/// The mount row holding `path`: the longest mount point that contains the
/// path. The deepest mount always wins, so a local bind mount nested inside
/// a network share stays local. With `network_only` set, the deepest mount
/// itself must be a network filesystem type.
fn mount_row(path: &Path, mounts: &str, network_only: bool) -> Option<MountRow> {
    let target = path.to_string_lossy().to_string();
    let mut best: Option<(usize, MountRow)> = None;
    for line in mounts.lines() {
        let mut fields = line.split_whitespace();
        let (Some(_source), Some(mount), Some(fstype)) =
            (fields.next(), fields.next(), fields.next())
        else {
            continue;
        };
        if !path_under(&target, mount) {
            continue;
        }
        let depth = mount.trim_end_matches('/').len();
        if best.as_ref().is_none_or(|(longer, _)| depth >= *longer) {
            best = Some((
                depth,
                MountRow {
                    source: _source.to_owned(),
                    fstype: fstype.to_owned(),
                },
            ));
        }
    }
    let (_, row) = best?;
    if network_only && !NETWORK_FSTYPES.contains(&row.fstype.as_str()) {
        return None;
    }
    Some(row)
}

/// The filesystem type of the mount holding a path: the type the volume is
/// actually formatted with, such as `nfs4` for a network share. None when
/// the mount table names no mount for the path.
pub fn mount_fstype(path: &Path) -> Option<String> {
    mount_row(path, &read_mount_table(), false).map(|row| row.fstype)
}

/// True when `target` is `mount` or lies under it, by path components.
fn path_under(target: &str, mount: &str) -> bool {
    if mount == "/" {
        return true;
    }
    let mount = mount.trim_end_matches('/');
    target == mount || target.starts_with(&format!("{mount}/"))
}

/// Reads the system mount table. An unreadable table is an empty one: the
/// destination is then classified by its path shape alone.
fn read_mount_table() -> String {
    #[cfg(target_os = "linux")]
    {
        fs::read_to_string("/proc/mounts").unwrap_or_default()
    }
    #[cfg(not(target_os = "linux"))]
    {
        String::new()
    }
}

/// The share root a destination path reaches over the network: the server
/// and share of a UNC path, or the mapped share root of a Windows drive
/// letter, or the source of the containing network mount. None when the
/// path is local or the share cannot be resolved.
pub fn network_root(path: &Path) -> Option<String> {
    let raw = path.to_string_lossy().to_string();
    if raw.starts_with("\\\\") {
        return unc_root(&raw);
    }
    #[cfg(target_os = "windows")]
    if let Some(root) = drive_root(&raw) {
        return Some(root);
    }
    network_root_with_mounts(path, &read_mount_table())
}

/// The UNC root of a UNC path: its server and share components. The path
/// opens with two backslashes, so the split carries two leading empties.
fn unc_root(raw: &str) -> Option<String> {
    let mut parts = raw.split('\\').skip(2);
    match (parts.next(), parts.next()) {
        (Some(server), Some(share)) if !server.is_empty() && !share.is_empty() => {
            Some(format!("\\\\{server}\\{share}"))
        }
        _ => None,
    }
}

/// The mapped share root a Windows drive letter names. None when the path
/// carries no drive letter.
#[cfg(target_os = "windows")]
fn drive_root(raw: &str) -> Option<String> {
    let bytes = raw.as_bytes();
    if bytes.len() < 2 || !bytes[0].is_ascii_alphabetic() || bytes[1] != b':' {
        return None;
    }
    disc_os_ffi::fs::mapped_network_share(bytes[0].to_ascii_uppercase())
        .map(|root| root.display().to_string())
}

/// Resolves the network root against a mount table instead of the live
/// one, so the rule is testable without a network mount present.
pub fn network_root_with_mounts(path: &Path, mounts: &str) -> Option<String> {
    network_row(path, mounts).map(|row| row.source)
}

// ---------------------------------------------------------------------------
// The free-space preflight
// ---------------------------------------------------------------------------

/// The free-space rule the preflight applies to the destination volume.
#[derive(Clone, Debug)]
pub struct SpacePolicy {
    /// Bytes kept free on the volume beyond the delivered file. The staged
    /// copy shares the volume with the final file and the move into place
    /// adds no bytes, so the reserve covers the volume's other users, not
    /// a second copy of this file.
    pub reserve_bytes: u64,
}

impl Default for SpacePolicy {
    fn default() -> Self {
        Self {
            reserve_bytes: 64 << 20,
        }
    }
}

/// Refuses a delivery the destination volume cannot hold. The requirement
/// is the source size plus the reserve.
pub fn space_check(size: u64, free: u64, policy: &SpacePolicy) -> R<()> {
    let required = size
        .checked_add(policy.reserve_bytes)
        .ok_or_else(|| "The required free space overflows a byte count.".to_owned())?;
    if free < required {
        return Err(format!(
            "The destination holds {} free bytes and the delivery needs {} for a {} byte file with the {} byte reserve.",
            free, required, size, policy.reserve_bytes
        ));
    }
    Ok(())
}

/// The free bytes on the volume holding a path, or an honest error.
fn free_bytes(path: &Path) -> R<u64> {
    #[cfg(target_os = "windows")]
    {
        disc_os_ffi::fs::available_disk_bytes(path)
            .ok_or_else(|| format!("The free-space query failed for {}.", path.display()))
    }
    #[cfg(not(target_os = "windows"))]
    {
        disc_os_ffi::fs::available_disk_bytes(path)
            .map_err(|e| format!("The free-space query failed for {}: {e}.", path.display()))
    }
}

// ---------------------------------------------------------------------------
// The delivery options and the proof
// ---------------------------------------------------------------------------

/// The tuning of one delivery engine.
#[derive(Clone, Debug)]
pub struct DeliveryOptions {
    /// The copy chunk size in bytes.
    pub chunk_bytes: usize,
    /// The bounded number of delivery attempts. A transient failure
    /// resumes the job from its last durable chunk on the next attempt.
    pub max_attempts: u32,
    /// The backoff before the first retry. It doubles per attempt up to the
    /// cap, scaled by a deterministic jitter derived from the job id, so
    /// concurrent deliveries do not retry in lockstep.
    pub retry_base: Duration,
    /// The ceiling of the retry backoff.
    pub retry_cap: Duration,
    /// The free-space rule for the preflight.
    pub space: SpacePolicy,
    /// Sync each chunk before its journal record is appended, so a crash
    /// loses at most the chunk being written. When false, the staged file
    /// is synced once at the end of the copy.
    pub sync_each_chunk: bool,
}

impl Default for DeliveryOptions {
    fn default() -> Self {
        Self {
            chunk_bytes: DEFAULT_CHUNK_BYTES,
            max_attempts: 5,
            retry_base: Duration::from_millis(250),
            retry_cap: Duration::from_secs(8),
            space: SpacePolicy::default(),
            sync_each_chunk: true,
        }
    }
}

/// The proof a completed delivery returns. The receipt exists only after
/// the delivered bytes verified against the source digest on the
/// destination drive.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DeliveryReceipt {
    /// The job identifier the journal holds.
    pub job: String,
    /// The source file as it was given.
    pub source: String,
    /// The delivered file at its destination.
    pub destination: String,
    /// "local" or "network": where the destination drive sits.
    pub kind: String,
    /// The resolved share root when the destination is a network mount.
    pub network_root: Option<String>,
    /// The size of the delivered file in bytes.
    pub size: u64,
    /// The SHA-256 of the delivered bytes, proven against the source.
    pub digest: String,
    /// The number of copy chunks the file was split into.
    pub chunks: u64,
    /// The delivery attempts used. More than one means a transient failure
    /// was retried and the job resumed.
    pub attempts: u32,
    /// True when the job resumed from a durable checkpoint.
    pub resumed: bool,
}

/// What recovery did with one journaled job.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RecoveryAction {
    /// The destination already held the delivered bytes and they were
    /// proven; the job is marked committed.
    Confirmed,
    /// A staged or interrupted job was finished: the bytes were verified,
    /// moved into place and read back.
    Completed,
    /// The job had failed; its staging remnant was removed.
    Cleaned,
    /// The journal claims progress the destination cannot support: the
    /// source is gone, or the destination holds a different file.
    Lost,
}

impl RecoveryAction {
    /// The neutral label the product reports for this action.
    pub fn label(self) -> &'static str {
        match self {
            Self::Confirmed => "confirmed",
            Self::Completed => "completed",
            Self::Cleaned => "cleaned",
            Self::Lost => "lost",
        }
    }
}

/// The recovery report for one job.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RecoveryOutcome {
    /// The job identifier.
    pub job: String,
    /// What recovery did with the job.
    pub action: RecoveryAction,
    /// The reason behind the outcome.
    pub note: String,
}

// ---------------------------------------------------------------------------
// The target verification
// ---------------------------------------------------------------------------

/// The proof one file in a delivery target carries.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TargetFile {
    /// The file name inside the target.
    pub name: String,
    /// The size of the file in bytes.
    pub size: u64,
    /// The SHA-256 of the bytes read from the target.
    pub digest: String,
    /// The delivery job that delivered the file, when the journal names it.
    pub job: Option<String>,
    /// Whether the bytes match the digest the delivery recorded.
    pub verified: bool,
    /// The reason the file did or did not verify.
    pub note: String,
}

/// The report a target verification returns.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TargetReport {
    /// The verified target root.
    pub root: String,
    /// "local" or "network": where the target sits.
    pub kind: String,
    /// The resolved share root when the target is a network mount.
    pub network_root: Option<String>,
    /// The filesystem type of the mount holding the target.
    pub fstype: Option<String>,
    /// The free bytes on the volume holding the target.
    pub free_bytes: u64,
    /// The files proven in the target.
    pub files: Vec<TargetFile>,
    /// The files whose bytes match the digest the delivery recorded.
    pub verified: usize,
    /// The files that failed their proof.
    pub failed: usize,
    /// The files the delivery journal does not name.
    pub untracked: usize,
}

/// Verifies a delivery target.
///
/// The files the delivery journal names are read back from the target and
/// hashed against the digest the delivery recorded; every other file in the
/// target is hashed and reported as untracked. The report names the
/// destination kind, the share root, the filesystem type and the free
/// bytes, so an operator can tell a local folder from a network share
/// without leaving the tool.
///
/// The target must be present: a disconnected share is an error, never an
/// empty report.
pub fn verify_target(dest_root: &Path) -> R<TargetReport> {
    if !dest_root.is_dir() {
        return Err(format!(
            "The target {} is not a present folder.",
            dest_root.display()
        ));
    }
    let kind = classify(dest_root);
    let root = network_root(dest_root);
    let fstype = mount_fstype(dest_root);
    let free = free_bytes(dest_root).unwrap_or(0);
    let mut files = Vec::new();
    let mut verified = 0usize;
    let mut failed = 0usize;
    let mut untracked = 0usize;
    let mut named: Vec<String> = Vec::new();

    // The delivered files first: the journal names them, and the digest it
    // recorded is the truth the delivery proved.
    for (job, destination, digest, size) in journaled_files(dest_root)? {
        let path = PathBuf::from(&destination);
        let name = file_name_of(&path);
        named.push(name.clone());
        if !path.is_file() {
            failed += 1;
            files.push(TargetFile {
                name,
                size,
                digest: String::new(),
                job: Some(job),
                verified: false,
                note: "The target does not hold the delivered file.".to_owned(),
            });
            continue;
        }
        let meta = fs::metadata(&path).msg()?;
        let actual = crate::library_catalog::content_digest(&path)?;
        let matched = actual == digest;
        if matched {
            verified += 1;
        } else {
            failed += 1;
        }
        files.push(TargetFile {
            name,
            size: meta.len(),
            digest: actual,
            job: Some(job),
            verified: matched,
            note: if matched {
                "The bytes match the delivered digest.".to_owned()
            } else {
                "The bytes do not match the delivered digest.".to_owned()
            },
        });
    }

    // Then the rest of the target: every file in every folder of the target
    // is hashed so the report covers the whole target, not only the
    // deliveries the journal names. The staging folder holds the journal and
    // leftover parts, never delivered content, so it is left out.
    let mut pending = vec![(dest_root.to_path_buf(), String::new())];
    while let Some((folder, prefix)) = pending.pop() {
        for entry in fs::read_dir(&folder).msg()? {
            let entry = entry.msg()?;
            let name = entry.file_name().to_string_lossy().to_string();
            if prefix.is_empty() && name == STAGING_DIR {
                continue;
            }
            let file_type = entry.file_type().msg()?;
            let relative = if prefix.is_empty() {
                name
            } else {
                format!("{prefix}/{name}")
            };
            if file_type.is_dir() {
                pending.push((entry.path(), relative));
                continue;
            }
            if !file_type.is_file() || named.contains(&relative) {
                continue;
            }
            let meta = entry.metadata().msg()?;
            let digest = crate::library_catalog::content_digest(&entry.path())?;
            untracked += 1;
            files.push(TargetFile {
                name: relative,
                size: meta.len(),
                digest,
                job: None,
                verified: false,
                note: "The delivery journal does not name this file.".to_owned(),
            });
        }
    }
    files.sort_by(|a, b| a.name.cmp(&b.name));
    Ok(TargetReport {
        root: dest_root.display().to_string(),
        kind: kind.label().to_owned(),
        network_root: root,
        fstype,
        free_bytes: free,
        files,
        verified,
        failed,
        untracked,
    })
}

/// The delivered files the delivery journal under a target names: the job,
/// the destination path, the digest and the size the delivery recorded.
fn journaled_files(dest_root: &Path) -> R<Vec<(String, String, String, u64)>> {
    let journal = dest_root.join(STAGING_DIR).join(JOURNAL_NAME);
    if !journal.is_file() {
        return Ok(Vec::new());
    }
    let (records, _) = read_journal(&journal)?;
    Ok(job_views(&records)
        .into_iter()
        .filter(|view| view.state == State::Committed && !view.digest.is_empty())
        .map(|view| {
            (
                view.id,
                view.destination.display().to_string(),
                view.digest,
                view.size,
            )
        })
        .collect())
}

/// The plain file name of a path.
fn file_name_of(path: &Path) -> String {
    path.file_name()
        .map(|name| name.to_string_lossy().to_string())
        .unwrap_or_default()
}

// ---------------------------------------------------------------------------
// The destination write seam
// ---------------------------------------------------------------------------

/// The destination write seam. The production sink appends chunk bytes to
/// the staged file; a test sink injects transient failures at a chosen
/// offset to prove the resume path.
pub trait ChunkSink {
    /// Writes one chunk at its offset in the staged file.
    fn write_chunk(&mut self, offset: u64, bytes: &[u8]) -> io::Result<()>;
    /// Forces the written bytes to the destination device.
    fn sync(&mut self) -> io::Result<()>;
}

/// The production sink: the staged file on the destination filesystem.
pub struct FileSink {
    file: File,
}

impl FileSink {
    /// Opens the staged file for writing without truncating it, so a
    /// resumed job keeps its durable chunks.
    pub fn open(staging: &Path) -> io::Result<Self> {
        let file = OpenOptions::new().write(true).create(true).open(staging)?;
        Ok(Self { file })
    }
}

impl ChunkSink for FileSink {
    fn write_chunk(&mut self, offset: u64, bytes: &[u8]) -> io::Result<()> {
        self.file.seek(SeekFrom::Start(offset))?;
        self.file.write_all(bytes)
    }
    fn sync(&mut self) -> io::Result<()> {
        self.file.sync_all()
    }
}

// ---------------------------------------------------------------------------
// The delivery journal
// ---------------------------------------------------------------------------

/// The step labels the delivery journal uses.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum State {
    /// The plan was journaled; no byte has moved yet.
    Planned,
    /// One chunk was written, synced and its digest journaled.
    Chunk,
    /// The copy pass finished; the staged file holds the whole file.
    Staged,
    /// The staged bytes were re-read on the destination drive and match
    /// the source.
    Verified,
    /// The file is in place and the read-back proof passed.
    Committed,
    /// The job stopped with a reason recorded in the note.
    Failed,
}

impl State {
    fn label(self) -> &'static str {
        match self {
            Self::Planned => "planned",
            Self::Chunk => "chunk",
            Self::Staged => "staged",
            Self::Verified => "verified",
            Self::Committed => "committed",
            Self::Failed => "failed",
        }
    }
    fn parse(label: &str) -> Option<Self> {
        match label {
            "planned" => Some(Self::Planned),
            "chunk" => Some(Self::Chunk),
            "staged" => Some(Self::Staged),
            "verified" => Some(Self::Verified),
            "committed" => Some(Self::Committed),
            "failed" => Some(Self::Failed),
            _ => None,
        }
    }
}

/// One journal record. The planned record carries the full plan; a chunk
/// record carries one verified chunk; the state records carry a note.
#[derive(Clone, Debug)]
struct Record {
    job: String,
    state: State,
    at_ns: u64,
    source: Option<String>,
    staging: Option<String>,
    destination: Option<String>,
    size: Option<u64>,
    digest: Option<String>,
    chunk_bytes: Option<u64>,
    chunks: Option<u64>,
    index: Option<u64>,
    sha256: Option<String>,
    note: Option<String>,
}

impl Record {
    /// The journal line for this record, carrying only the fields the
    /// record's state uses.
    fn to_json(&self) -> J {
        let mut map = Map::new();
        map.insert("job".into(), json!(self.job));
        map.insert("state".into(), json!(self.state.label()));
        map.insert("at_ns".into(), json!(self.at_ns));
        if let Some(value) = &self.source {
            map.insert("source".into(), json!(value));
        }
        if let Some(value) = &self.staging {
            map.insert("staging".into(), json!(value));
        }
        if let Some(value) = &self.destination {
            map.insert("destination".into(), json!(value));
        }
        if let Some(value) = self.size {
            map.insert("size".into(), json!(value));
        }
        if let Some(value) = &self.digest {
            map.insert("digest".into(), json!(value));
        }
        if let Some(value) = self.chunk_bytes {
            map.insert("chunk_bytes".into(), json!(value));
        }
        if let Some(value) = self.chunks {
            map.insert("chunks".into(), json!(value));
        }
        if let Some(value) = self.index {
            map.insert("index".into(), json!(value));
        }
        if let Some(value) = &self.sha256 {
            map.insert("sha256".into(), json!(value));
        }
        if let Some(value) = &self.note {
            map.insert("note".into(), json!(value));
        }
        J::Object(map)
    }

    /// Reads a record from its parsed journal line.
    fn from_value(value: &J) -> Option<Self> {
        Some(Self {
            job: value.get("job")?.as_str()?.to_owned(),
            state: State::parse(value.get("state")?.as_str()?)?,
            at_ns: value.get("at_ns")?.as_u64()?,
            source: optional_string(value, "source")?,
            staging: optional_string(value, "staging")?,
            destination: optional_string(value, "destination")?,
            size: optional_u64(value, "size")?,
            digest: optional_string(value, "digest")?,
            chunk_bytes: optional_u64(value, "chunk_bytes")?,
            chunks: optional_u64(value, "chunks")?,
            index: optional_u64(value, "index")?,
            sha256: optional_string(value, "sha256")?,
            note: optional_string(value, "note")?,
        })
    }
}

fn optional_string(value: &J, key: &str) -> Option<Option<String>> {
    match value.get(key) {
        None | Some(J::Null) => Some(None),
        Some(J::String(text)) => Some(Some(text.clone())),
        _ => None,
    }
}

fn optional_u64(value: &J, key: &str) -> Option<Option<u64>> {
    match value.get(key) {
        None | Some(J::Null) => Some(None),
        Some(J::Number(number)) => number.as_u64().map(Some),
        _ => None,
    }
}

fn now_ns() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|elapsed| elapsed.as_nanos() as u64)
        .unwrap_or(0)
}

fn job_id() -> String {
    format!("delivery-{}-{}", now_ns(), std::process::id())
}

/// Appends one record to the journal and syncs it, so the record is durable
/// before the step it describes.
fn append_record(path: &Path, record: &Record) -> R<()> {
    let mut file = OpenOptions::new()
        .create(true)
        .append(true)
        .open(path)
        .msg()?;
    file.write_all(record.to_json().to_string().as_bytes())
        .msg()?;
    file.write_all(b"\n").msg()?;
    file.sync_all().msg()?;
    Ok(())
}

/// Reads a journal, stopping at the first line that is not a complete,
/// newline-terminated record. A torn last line means a record was
/// mid-write when the machine stopped; every record before it is intact.
/// The second value is the byte length of the confirmed prefix.
fn read_journal(path: &Path) -> R<(Vec<Record>, u64)> {
    let bytes = match fs::read(path) {
        Ok(bytes) => bytes,
        Err(e) if e.kind() == ErrorKind::NotFound => return Ok((Vec::new(), 0)),
        Err(e) => return Err(e.to_string()),
    };
    let mut records = Vec::new();
    let mut good = 0u64;
    let mut start = 0usize;
    while start < bytes.len() {
        let Some(offset) = bytes[start..].iter().position(|b| *b == b'\n') else {
            break;
        };
        let end = start + offset;
        let record = std::str::from_utf8(&bytes[start..end])
            .ok()
            .and_then(|line| serde_json::from_str::<J>(line).ok())
            .and_then(|value| Record::from_value(&value));
        let Some(record) = record else {
            break;
        };
        records.push(record);
        good = (end + 1) as u64;
        start = end + 1;
    }
    Ok((records, good))
}

/// Cuts a journal back to its confirmed prefix, dropping a torn tail.
fn truncate_journal(path: &Path, length: u64) -> R<()> {
    let file = OpenOptions::new().write(true).open(path).msg()?;
    file.set_len(length).msg()?;
    file.sync_all().msg()?;
    Ok(())
}

/// What the journal says about one job: its plan, the digests of the
/// chunks verified durably, in order, and the state it reached.
struct JobView {
    id: String,
    source: PathBuf,
    staging: PathBuf,
    destination: PathBuf,
    size: u64,
    digest: String,
    chunk_bytes: u64,
    chunks: u64,
    /// The digest of each chunk, contiguous from chunk zero. A chunk whose
    /// record is missing or out of order stops the run: the copy resumes
    /// at the first chunk without a durable record.
    recorded: Vec<String>,
    state: State,
    note: Option<String>,
}

/// Groups the journal records into one view per job, in first-seen order.
fn job_views(records: &[Record]) -> Vec<JobView> {
    let mut order: Vec<String> = Vec::new();
    let mut views: Vec<JobView> = Vec::new();
    for record in records {
        let position = match order.iter().position(|id| id == &record.job) {
            Some(position) => position,
            None => {
                order.push(record.job.clone());
                views.push(JobView {
                    id: record.job.clone(),
                    source: PathBuf::new(),
                    staging: PathBuf::new(),
                    destination: PathBuf::new(),
                    size: 0,
                    digest: String::new(),
                    chunk_bytes: 0,
                    chunks: 0,
                    recorded: Vec::new(),
                    state: State::Planned,
                    note: None,
                });
                views.len() - 1
            }
        };
        let view = &mut views[position];
        match record.state {
            State::Planned => {
                view.source = record
                    .source
                    .as_deref()
                    .map_or_else(PathBuf::new, PathBuf::from);
                view.staging = record
                    .staging
                    .as_deref()
                    .map_or_else(PathBuf::new, PathBuf::from);
                view.destination = record
                    .destination
                    .as_deref()
                    .map_or_else(PathBuf::new, PathBuf::from);
                view.size = record.size.unwrap_or(0);
                view.digest = record.digest.clone().unwrap_or_default();
                view.chunk_bytes = record.chunk_bytes.unwrap_or(0);
                view.chunks = record.chunks.unwrap_or(0);
                view.state = State::Planned;
            }
            State::Chunk => {
                if let (Some(index), Some(sha256)) = (record.index, record.sha256.clone()) {
                    // A chunk record continues the durable run only when it
                    // is the next chunk; a gap or a repeat is a torn or
                    // rewritten journal, and the run stops before it.
                    if index as usize == view.recorded.len() {
                        view.recorded.push(sha256);
                    }
                }
            }
            State::Staged | State::Verified | State::Committed | State::Failed => {
                view.state = record.state;
                view.note = record.note.clone();
            }
        }
    }
    views
}

fn planned_record(view: &JobView) -> Record {
    Record {
        job: view.id.clone(),
        state: State::Planned,
        at_ns: now_ns(),
        source: Some(view.source.display().to_string()),
        staging: Some(view.staging.display().to_string()),
        destination: Some(view.destination.display().to_string()),
        size: Some(view.size),
        digest: Some(view.digest.clone()),
        chunk_bytes: Some(view.chunk_bytes),
        chunks: Some(view.chunks),
        index: None,
        sha256: None,
        note: None,
    }
}

fn chunk_record(view: &JobView, index: u64, sha256: &str) -> Record {
    Record {
        job: view.id.clone(),
        state: State::Chunk,
        at_ns: now_ns(),
        source: None,
        staging: None,
        destination: None,
        size: None,
        digest: None,
        chunk_bytes: None,
        chunks: None,
        index: Some(index),
        sha256: Some(sha256.to_owned()),
        note: None,
    }
}

fn state_record(view: &JobView, state: State, note: Option<&str>) -> Record {
    Record {
        job: view.id.clone(),
        state,
        at_ns: now_ns(),
        source: None,
        staging: None,
        destination: None,
        size: None,
        digest: None,
        chunk_bytes: None,
        chunks: None,
        index: None,
        sha256: None,
        note: note.map(str::to_owned),
    }
}

// ---------------------------------------------------------------------------
// Failure classification and retry timing
// ---------------------------------------------------------------------------

/// Whether an error message names a transient destination fault: a dropped
/// connection, a stale network handle, a busy device. The numeric sets are
/// the product's established destination retry rule.
fn transient_message(message: &str) -> bool {
    let codes: &[i32] = if cfg!(windows) {
        &[
            32, 33, 53, 54, 55, 58, 59, 64, 67, 121, 1231, 1232, 1236, 1237,
        ]
    } else {
        &[11, 16, 100, 101, 103, 104, 107, 110, 112, 113, 116]
    };
    codes
        .iter()
        .any(|code| message.contains(&format!("(os error {code})")))
}

/// One failed delivery pass: the honest message and whether the fault looks
/// transient enough to retry.
#[derive(Debug)]
struct PassFailure {
    message: String,
    transient: bool,
}

impl PassFailure {
    /// An I/O failure: transient when the error names a transient
    /// destination fault.
    fn io(err: io::Error) -> Self {
        let message = err.to_string();
        let transient = transient_message(&message);
        Self { message, transient }
    }
    /// A product error message: transient when it names a transient
    /// destination fault.
    fn message(message: String) -> Self {
        let transient = transient_message(&message);
        Self { message, transient }
    }
    /// A failure no retry can fix.
    fn fixed(message: &str) -> Self {
        Self {
            message: message.to_owned(),
            transient: false,
        }
    }
}

/// The bounded backoff before retrying a failed attempt. It doubles per
/// attempt up to the cap, scaled by a deterministic jitter fraction derived
/// from the job id.
fn backoff_for(options: &DeliveryOptions, job: &str, attempt: u32) -> Duration {
    let doubling = 2u32.saturating_pow(attempt.saturating_sub(1));
    let base = options
        .retry_base
        .saturating_mul(doubling)
        .min(options.retry_cap);
    let fraction = 0.5 + hash_fraction(job, attempt) / 2.0;
    Duration::from_secs_f64(base.as_secs_f64() * fraction)
}

/// A deterministic fraction in [0, 1) derived from the job id and the
/// attempt number.
fn hash_fraction(job: &str, attempt: u32) -> f64 {
    let mut hash = Sha256::new();
    hash.update(job.as_bytes());
    hash.update([b':']);
    hash.update(attempt.to_be_bytes());
    let sum = hash.finalize();
    let mut bytes = [0u8; 8];
    bytes.copy_from_slice(&sum[..8]);
    u64::from_be_bytes(bytes) as f64 / u64::MAX as f64
}

// ---------------------------------------------------------------------------
// The delivery engine
// ---------------------------------------------------------------------------

/// One delivery engine with fixed options.
pub struct Delivery {
    options: DeliveryOptions,
}

impl Delivery {
    /// Builds an engine with the given options.
    pub fn new(options: DeliveryOptions) -> Self {
        Self { options }
    }

    /// Delivers one source file to a destination root and proves it.
    ///
    /// The destination folder must already be present; the bytes are copied
    /// in chunks into the staging directory inside it, verified against the
    /// source digest, moved into place by an atomic no-replace rename, and
    /// read back once more. A transient failure retries the job from its
    /// last durable chunk up to the attempt ceiling. The receipt exists only
    /// after the delivered bytes verified.
    pub fn deliver(&self, source: &Path, dest_root: &Path, file_name: &str) -> R<DeliveryReceipt> {
        let opener = |staging: &Path| {
            FileSink::open(staging).map(|sink| Box::new(sink) as Box<dyn ChunkSink>)
        };
        self.deliver_with_sink(source, dest_root, file_name, &opener)
    }

    /// Delivers one source file through a caller-provided write seam. The
    /// production entry point hands the seam the staged file sink; a test
    /// hands it a fault-injecting sink.
    pub fn deliver_with_sink(
        &self,
        source: &Path,
        dest_root: &Path,
        file_name: &str,
        opener: &dyn Fn(&Path) -> io::Result<Box<dyn ChunkSink>>,
    ) -> R<DeliveryReceipt> {
        let name = clean(file_name);
        if name.is_empty() || name != file_name {
            return Err("The file name is not a plain file name.".into());
        }
        if self.options.chunk_bytes == 0 {
            return Err("The copy chunk size must be at least one byte.".into());
        }
        let meta = fs::metadata(source).msg()?;
        if !meta.is_file() {
            return Err("The source is not a file.".into());
        }
        let size = meta.len();
        if !dest_root.is_dir() {
            return Err("The destination folder is not present.".into());
        }
        let kind = classify(dest_root);
        let network_root = network_root(dest_root);
        let digest = crate::library_catalog::content_digest(source)?;
        let destination = dest_root.join(&name);
        if destination.exists() && !destination.is_file() {
            return Err("The destination name is held by a folder.".into());
        }
        let job = job_id();
        let staging_dir = dest_root.join(STAGING_DIR);
        let staging = staging_dir.join(format!("{job}.part"));
        let journal = staging_dir.join(JOURNAL_NAME);
        let view = JobView {
            id: job,
            source: source.to_path_buf(),
            staging: staging.clone(),
            destination: destination.clone(),
            size,
            digest: digest.clone(),
            chunk_bytes: self.options.chunk_bytes as u64,
            chunks: chunk_count(size, self.options.chunk_bytes as u64),
            recorded: Vec::new(),
            state: State::Planned,
            note: None,
        };
        // The destination may already hold the identical bytes: prove them
        // and close the job without staging a copy.
        if destination.is_file() {
            let held = fs::metadata(&destination).msg()?;
            if held.len() == size && crate::library_catalog::content_digest(&destination)? == digest
            {
                fs::create_dir_all(&staging_dir).msg()?;
                append_record(&journal, &planned_record(&view))?;
                append_record(
                    &journal,
                    &state_record(
                        &view,
                        State::Committed,
                        Some("The destination already held the identical bytes."),
                    ),
                )?;
                return Ok(delivery_receipt(&view, &kind, network_root, 1, false));
            }
            fs::create_dir_all(&staging_dir).msg()?;
            append_record(&journal, &planned_record(&view))?;
            let _ = append_record(
                &journal,
                &state_record(
                    &view,
                    State::Failed,
                    Some("The destination already holds a different file of that name."),
                ),
            );
            return Err("The destination already holds a different file of that name.".into());
        }
        // The free-space preflight runs before the first byte moves and
        // before anything is promised in the journal.
        let free = free_bytes(dest_root)?;
        space_check(size, free, &self.options.space)?;
        fs::create_dir_all(&staging_dir).msg()?;
        append_record(&journal, &planned_record(&view))?;
        // The bounded attempt loop: a transient failure resumes the job
        // from its last durable chunk on the next attempt.
        let mut attempt = 0u32;
        loop {
            attempt += 1;
            match self.run_pass(&view, &journal, opener) {
                Ok(resumed_from) => {
                    return Ok(delivery_receipt(
                        &view,
                        &kind,
                        network_root,
                        attempt,
                        resumed_from > 0,
                    ));
                }
                Err(failure) => {
                    if failure.transient && attempt < self.options.max_attempts {
                        thread::sleep(backoff_for(&self.options, &view.id, attempt));
                        continue;
                    }
                    let _ = append_record(
                        &journal,
                        &state_record(&view, State::Failed, Some(&failure.message)),
                    );
                    return Err(failure.message);
                }
            }
        }
    }

    /// Recovers every delivery job the journal under a destination root
    /// holds. A torn last record is cut, and each job is resumed,
    /// confirmed, cleaned or reported lost according to what the
    /// destination drive actually holds. The journal is left consistent:
    /// every job that recovers to a new state gets its record appended.
    pub fn recover(&self, dest_root: &Path) -> R<Vec<RecoveryOutcome>> {
        let opener = |staging: &Path| {
            FileSink::open(staging).map(|sink| Box::new(sink) as Box<dyn ChunkSink>)
        };
        self.recover_with_sink(dest_root, &opener)
    }

    /// Recovers the journaled jobs through a caller-provided write seam.
    pub fn recover_with_sink(
        &self,
        dest_root: &Path,
        opener: &dyn Fn(&Path) -> io::Result<Box<dyn ChunkSink>>,
    ) -> R<Vec<RecoveryOutcome>> {
        let journal = dest_root.join(STAGING_DIR).join(JOURNAL_NAME);
        if !journal.is_file() {
            return Ok(Vec::new());
        }
        let (records, good) = read_journal(&journal)?;
        let total = fs::metadata(&journal).msg()?.len();
        if good < total {
            truncate_journal(&journal, good)?;
        }
        let views = job_views(&records);
        let mut outcomes = Vec::new();
        for view in &views {
            outcomes.push(self.recover_one(view, &journal, opener));
        }
        Ok(outcomes)
    }

    /// The chunk digests the journal holds for one job, contiguous from
    /// chunk zero.
    fn durable_chunks(&self, journal: &Path, job: &str) -> Result<Vec<String>, PassFailure> {
        let (records, _) = read_journal(journal).map_err(PassFailure::message)?;
        let views = job_views(&records);
        Ok(views
            .iter()
            .find(|view| view.id == job)
            .map(|view| view.recorded.clone())
            .unwrap_or_default())
    }

    /// Runs one delivery pass: resume from the durable checkpoint, copy the
    /// remaining chunks, verify the staged bytes against the journal, move
    /// the file into place and read it back. The returned count is the
    /// number of chunks already durable when the pass started; a count
    /// above zero means the pass resumed from a checkpoint.
    fn run_pass(
        &self,
        view: &JobView,
        journal: &Path,
        opener: &dyn Fn(&Path) -> io::Result<Box<dyn ChunkSink>>,
    ) -> Result<u64, PassFailure> {
        // The durable state comes from the journal, never from memory: a
        // pass that follows a crash must resume from what was synced.
        let durable = self.durable_chunks(journal, &view.id)?;
        let resumed_from = durable.len() as u64;
        let mut sink = opener(&view.staging).map_err(PassFailure::io)?;
        // The destination may already hold the delivered bytes: a pass
        // that follows a crash after the move must not restage them.
        if view.destination.is_file() {
            match committed_bytes(view) {
                Ok(true) => {
                    let _ = fs::remove_file(&view.staging);
                    append_record(journal, &state_record(view, State::Committed, None))
                        .map_err(PassFailure::message)?;
                    return Ok(resumed_from);
                }
                Ok(false) => {
                    return Err(PassFailure::fixed(
                        "The destination already holds a different file of that name.",
                    ));
                }
                Err(e) => return Err(PassFailure::message(e)),
            }
        }
        // Trim the staging file to the durable prefix. Bytes written past
        // the last durable chunk belong to a chunk that never finished.
        set_staging_len(&view.staging, resumed_from * view.chunk_bytes).map_err(PassFailure::io)?;
        // The copy pass: every chunk is hashed, written and synced before
        // its digest is journaled.
        let mut durable = durable;
        if resumed_from < view.chunks {
            let mut source_file = File::open(&view.source).map_err(PassFailure::io)?;
            source_file
                .seek(SeekFrom::Start(resumed_from * view.chunk_bytes))
                .map_err(PassFailure::io)?;
            for index in resumed_from..view.chunks {
                let offset = index * view.chunk_bytes;
                let length = chunk_length(view.size, index, view.chunk_bytes);
                let bytes =
                    read_at_most(&mut source_file, length as usize).map_err(PassFailure::io)?;
                if bytes.len() != length as usize {
                    return Err(PassFailure::fixed(
                        "The source is shorter than the plan: it changed during delivery.",
                    ));
                }
                let sha = format!("{:x}", Sha256::digest(&bytes));
                sink.write_chunk(offset, &bytes).map_err(PassFailure::io)?;
                if self.options.sync_each_chunk {
                    sink.sync().map_err(PassFailure::io)?;
                }
                durable.push(sha.clone());
                append_record(journal, &chunk_record(view, index, &sha))
                    .map_err(PassFailure::message)?;
            }
        }
        if !self.options.sync_each_chunk {
            sink.sync().map_err(PassFailure::io)?;
        }
        append_record(journal, &state_record(view, State::Staged, None))
            .map_err(PassFailure::message)?;
        // The verification pass: re-read the staged bytes on the
        // destination drive, compare every chunk against its journal
        // digest, and prove the whole file against the source digest.
        verify_staged(view, &durable, &mut *sink)?;
        append_record(journal, &state_record(view, State::Verified, None))
            .map_err(PassFailure::message)?;
        drop(sink);
        // The move into place: an atomic no-replace rename on the
        // destination filesystem.
        match publish_noreplace(&view.staging, &view.destination) {
            Ok(true) => {}
            Ok(false) => {
                // The name was taken between the plan and the move. A name
                // that vanished is a transient race the next attempt
                // re-publishes; a held name is proven or refused.
                if !view.destination.exists() {
                    return Err(PassFailure {
                        message: "The destination name was taken and released.".into(),
                        transient: true,
                    });
                }
                match committed_bytes(view) {
                    Ok(true) => {}
                    Ok(false) => {
                        return Err(PassFailure::fixed(
                            "The destination already holds a different file of that name.",
                        ));
                    }
                    Err(e) => return Err(PassFailure::message(e)),
                }
            }
            Err(e) => return Err(PassFailure::message(e)),
        }
        // The staged file is a remnant when the move did not happen; the
        // rename path moved it. Either way nothing is left behind.
        let _ = fs::remove_file(&view.staging);
        // The read-back proof: the delivered file is read from the
        // destination drive and re-hashed against the source. The job is
        // marked committed only after those bytes verify.
        readback_proof(&view.destination, view.size, &view.digest)?;
        append_record(journal, &state_record(view, State::Committed, None))
            .map_err(PassFailure::message)?;
        Ok(resumed_from)
    }

    /// Recovers one journaled job against what the destination drive
    /// actually holds.
    fn recover_one(
        &self,
        view: &JobView,
        journal: &Path,
        opener: &dyn Fn(&Path) -> io::Result<Box<dyn ChunkSink>>,
    ) -> RecoveryOutcome {
        let outcome = |action: RecoveryAction, note: &str| RecoveryOutcome {
            job: view.id.clone(),
            action,
            note: note.to_owned(),
        };
        match view.state {
            State::Committed => match committed_bytes(view) {
                Ok(true) => outcome(
                    RecoveryAction::Confirmed,
                    "The destination holds the delivered file.",
                ),
                Ok(false) => outcome(
                    RecoveryAction::Lost,
                    "The destination holds nothing that matches the committed job.",
                ),
                Err(e) => outcome(RecoveryAction::Lost, &e),
            },
            State::Failed => {
                let _ = fs::remove_file(&view.staging);
                outcome(
                    RecoveryAction::Cleaned,
                    view.note.as_deref().unwrap_or("The job failed."),
                )
            }
            State::Planned | State::Chunk | State::Staged | State::Verified => {
                if !view.source.is_file() {
                    return outcome(
                        RecoveryAction::Lost,
                        "The source is gone; the job cannot resume without its bytes.",
                    );
                }
                if view.destination.is_file() {
                    // The bytes may already have landed: prove them or
                    // refuse the job.
                    match committed_bytes(view) {
                        Ok(true) => {
                            let _ =
                                append_record(journal, &state_record(view, State::Committed, None));
                            let _ = fs::remove_file(&view.staging);
                            return outcome(
                                RecoveryAction::Confirmed,
                                "The destination holds the delivered file.",
                            );
                        }
                        Ok(false) => {
                            let _ = fs::remove_file(&view.staging);
                            return outcome(
                                RecoveryAction::Lost,
                                "The destination holds a different file of that name.",
                            );
                        }
                        Err(e) => {
                            let _ = fs::remove_file(&view.staging);
                            return outcome(RecoveryAction::Lost, &e);
                        }
                    }
                }
                // Finish the job from its durable checkpoint.
                match self.run_pass(view, journal, opener) {
                    Ok(_) => outcome(
                        RecoveryAction::Completed,
                        "The job was resumed and completed.",
                    ),
                    Err(failure) => {
                        let _ = append_record(
                            journal,
                            &state_record(view, State::Failed, Some(&failure.message)),
                        );
                        outcome(RecoveryAction::Lost, &failure.message)
                    }
                }
            }
        }
    }
}

/// Builds the receipt for a job.
fn delivery_receipt(
    view: &JobView,
    kind: &DestinationKind,
    network_root: Option<String>,
    attempts: u32,
    resumed: bool,
) -> DeliveryReceipt {
    DeliveryReceipt {
        job: view.id.clone(),
        source: view.source.display().to_string(),
        destination: view.destination.display().to_string(),
        kind: kind.label().to_owned(),
        network_root,
        size: view.size,
        digest: view.digest.clone(),
        chunks: view.chunks,
        attempts,
        resumed,
    }
}

/// Proves the destination holds a job's bytes: the file is present, its
/// size matches and its content digest matches the plan.
fn committed_bytes(view: &JobView) -> R<bool> {
    if !view.destination.is_file() {
        return Ok(false);
    }
    let held = fs::metadata(&view.destination).msg()?;
    if held.len() != view.size {
        return Ok(false);
    }
    Ok(crate::library_catalog::content_digest(&view.destination)? == view.digest)
}

/// Re-reads the staged bytes on the destination drive and proves them:
/// every chunk against its journal digest, repairing a mismatching chunk
/// from the source once, and the whole file against the source digest.
fn verify_staged(
    view: &JobView,
    durable: &[String],
    sink: &mut dyn ChunkSink,
) -> Result<(), PassFailure> {
    let mut staged = File::open(&view.staging).map_err(PassFailure::io)?;
    let mut digest = Sha256::new();
    for (index, expected) in durable.iter().enumerate() {
        let offset = index as u64 * view.chunk_bytes;
        let length = chunk_length(view.size, index as u64, view.chunk_bytes);
        staged
            .seek(SeekFrom::Start(offset))
            .map_err(PassFailure::io)?;
        let mut bytes = read_at_most(&mut staged, length as usize).map_err(PassFailure::io)?;
        if bytes.len() != length as usize {
            return Err(PassFailure::fixed(
                "The staged file is short at a chunk boundary.",
            ));
        }
        if format!("{:x}", Sha256::digest(&bytes)) != *expected {
            // The staged chunk no longer matches its journal digest. The
            // chunk is rewritten from the source once and re-read.
            repair_chunk(view, sink, index as u64)?;
            staged
                .seek(SeekFrom::Start(offset))
                .map_err(PassFailure::io)?;
            bytes = read_at_most(&mut staged, length as usize).map_err(PassFailure::io)?;
            if bytes.len() != length as usize
                || format!("{:x}", Sha256::digest(&bytes)) != *expected
            {
                return Err(PassFailure::fixed(&format!(
                    "Staged chunk {index} does not match the source after repair."
                )));
            }
        }
        digest.update(&bytes);
    }
    if format!("{:x}", digest.finalize()) != view.digest {
        return Err(PassFailure::fixed(
            "The staged bytes do not match the source digest.",
        ));
    }
    Ok(())
}

/// Rewrites one staged chunk from the source.
fn repair_chunk(view: &JobView, sink: &mut dyn ChunkSink, index: u64) -> Result<(), PassFailure> {
    let offset = index * view.chunk_bytes;
    let length = chunk_length(view.size, index, view.chunk_bytes);
    let mut source = File::open(&view.source).map_err(PassFailure::io)?;
    source
        .seek(SeekFrom::Start(offset))
        .map_err(PassFailure::io)?;
    let bytes = read_at_most(&mut source, length as usize).map_err(PassFailure::io)?;
    if bytes.len() != length as usize {
        return Err(PassFailure::fixed(
            "The source is shorter than the plan: it changed during delivery.",
        ));
    }
    sink.write_chunk(offset, &bytes).map_err(PassFailure::io)?;
    sink.sync().map_err(PassFailure::io)?;
    Ok(())
}

/// Reads the delivered file back from the destination drive and proves
/// its size and whole-file digest against the source.
fn readback_proof(path: &Path, size: u64, digest: &str) -> Result<(), PassFailure> {
    let held = fs::metadata(path).map_err(PassFailure::io)?;
    if held.len() != size {
        return Err(PassFailure::fixed(&format!(
            "The destination holds {} bytes after the move and the delivery planned {}.",
            held.len(),
            size
        )));
    }
    let back = crate::library_catalog::content_digest(path).map_err(PassFailure::message)?;
    if back != digest {
        return Err(PassFailure::fixed(
            "The delivered bytes do not match the source.",
        ));
    }
    Ok(())
}

/// Moves the staged file into place without replacing an existing file.
/// The result is false when the destination already held a file; the
/// caller then proves or refuses whatever is there.
fn publish_noreplace(part: &Path, end: &Path) -> R<bool> {
    #[cfg(target_os = "windows")]
    {
        match disc_os_ffi::fs::publish_no_replace(part, end) {
            Ok(()) => Ok(true),
            // The no-replace move fails when the destination holds a
            // file; report the held state and let the caller prove or
            // refuse it.
            Err(_) if end.exists() => Ok(false),
            Err(e) => Err(e),
        }
    }
    #[cfg(not(target_os = "windows"))]
    {
        match disc_os_ffi::fs::rename_noreplace(part, end) {
            Ok(true) => Ok(true),
            // The filesystem refused the no-replace move. When the
            // destination holds a file, report the held state; when it
            // holds nothing, fall back to a checked move.
            Ok(false) if end.exists() => Ok(false),
            Ok(false) => fs::rename(part, end)
                .map(|_| true)
                .map_err(|e| e.to_string()),
            // The name was taken between the plan and the move; the
            // caller proves or refuses whatever is there.
            Err(e) if e.contains("(os error 17)") => Ok(false),
            Err(e) => Err(e),
        }
    }
}

/// Trims or extends the staged file to an exact length, so a resumed copy
/// starts from a clean durable prefix.
fn set_staging_len(staging: &Path, length: u64) -> io::Result<()> {
    let file = OpenOptions::new().write(true).open(staging)?;
    file.set_len(length)?;
    file.sync_all()
}

/// The number of copy chunks a file of `size` bytes splits into.
fn chunk_count(size: u64, chunk_bytes: u64) -> u64 {
    if chunk_bytes == 0 {
        return 0;
    }
    size.div_ceil(chunk_bytes)
}

/// The length of chunk `index` of a file of `size` bytes.
fn chunk_length(size: u64, index: u64, chunk_bytes: u64) -> u64 {
    if chunk_bytes == 0 {
        return 0;
    }
    let offset = index * chunk_bytes;
    if offset >= size {
        return 0;
    }
    (size - offset).min(chunk_bytes)
}

/// Reads up to `length` bytes from a file, stopping short at end of file.
fn read_at_most(file: &mut File, length: usize) -> io::Result<Vec<u8>> {
    let mut buffer = vec![0u8; length];
    let mut filled = 0usize;
    while filled < length {
        let read = file.read(&mut buffer[filled..])?;
        if read == 0 {
            buffer.truncate(filled);
            break;
        }
        filled += read;
    }
    Ok(buffer)
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::Arc;

    /// A scratch directory unique to this process and test name, so
    /// concurrent runs never share a path.
    fn scratch(name: &str) -> PathBuf {
        let dir =
            std::env::temp_dir().join(format!("network-delivery-{}-{name}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    /// Writes a source file of the given bytes.
    fn write_source(dir: &Path, name: &str, bytes: &[u8]) -> PathBuf {
        let path = dir.join(name);
        fs::write(&path, bytes).unwrap();
        path
    }

    /// A destination root.
    fn dest_root(dir: &Path, name: &str) -> PathBuf {
        let dest = dir.join(name);
        fs::create_dir_all(&dest).unwrap();
        dest
    }

    /// Fast options: small chunks, no sleeping between attempts.
    fn fast_options() -> DeliveryOptions {
        DeliveryOptions {
            chunk_bytes: 64,
            retry_base: Duration::ZERO,
            ..DeliveryOptions::default()
        }
    }

    /// A sink that fails the first write at a chosen offset with a
    /// transient error, then behaves like the production sink.
    struct FlakySink {
        inner: FileSink,
        fail_at: u64,
        armed: Arc<AtomicBool>,
    }

    impl ChunkSink for FlakySink {
        fn write_chunk(&mut self, offset: u64, bytes: &[u8]) -> io::Result<()> {
            if self.armed.load(Ordering::SeqCst) && offset == self.fail_at {
                self.armed.store(false, Ordering::SeqCst);
                return Err(io::Error::from_raw_os_error(104));
            }
            self.inner.write_chunk(offset, bytes)
        }
        fn sync(&mut self) -> io::Result<()> {
            self.inner.sync()
        }
    }

    /// A sink that fails every write at a chosen offset, so the job cannot
    /// get past that chunk.
    struct StuckSink {
        inner: FileSink,
        fail_at: u64,
    }

    impl ChunkSink for StuckSink {
        fn write_chunk(&mut self, offset: u64, bytes: &[u8]) -> io::Result<()> {
            if offset == self.fail_at {
                return Err(io::Error::from_raw_os_error(116));
            }
            self.inner.write_chunk(offset, bytes)
        }
        fn sync(&mut self) -> io::Result<()> {
            self.inner.sync()
        }
    }

    /// Builds a job view for hand-built journals.
    fn hand_view(
        id: &str,
        source: &Path,
        staging: &Path,
        destination: &Path,
        size: u64,
        chunk_bytes: u64,
    ) -> JobView {
        JobView {
            id: id.to_owned(),
            source: source.to_path_buf(),
            staging: staging.to_path_buf(),
            destination: destination.to_path_buf(),
            size,
            digest: crate::library_catalog::content_digest(source).unwrap(),
            chunk_bytes,
            chunks: chunk_count(size, chunk_bytes),
            recorded: Vec::new(),
            state: State::Planned,
            note: None,
        }
    }

    #[test]
    fn a_delivery_is_proven_byte_for_byte() {
        let dir = scratch("byte-for-byte");
        let source = write_source(&dir, "source.bin", &[0xA5u8; 5000]);
        let dest = dest_root(&dir, "dest");
        let delivery = Delivery::new(fast_options());
        let receipt = delivery.deliver(&source, &dest, "rip.bin").unwrap();
        assert_eq!(receipt.size, 5000);
        assert_eq!(receipt.chunks, chunk_count(5000, 64));
        assert!(receipt.chunks > 2);
        assert_eq!(receipt.attempts, 1);
        assert!(!receipt.resumed);
        assert_eq!(receipt.kind, "local");
        assert_eq!(receipt.network_root, None);
        assert_eq!(
            receipt.digest,
            crate::library_catalog::content_digest(&source).unwrap()
        );
        let delivered = fs::read(dest.join("rip.bin")).unwrap();
        assert_eq!(delivered, vec![0xA5u8; 5000]);
        // The staged file is gone: the move into place carried it.
        let staging_dir = dest.join(STAGING_DIR);
        assert!(staging_dir.starts_with(&dest));
        assert!(fs::read_dir(&staging_dir)
            .unwrap()
            .filter_map(Result::ok)
            .all(|entry| entry.path() != staging_dir.join(format!("{}.part", receipt.job))));
        // The journal holds the committed record.
        let journal = staging_dir.join(JOURNAL_NAME);
        let (records, _) = read_journal(&journal).unwrap();
        assert!(records
            .iter()
            .any(|record| record.job == receipt.job && record.state == State::Committed));
    }

    #[test]
    fn an_empty_file_delivers() {
        let dir = scratch("empty");
        let source = write_source(&dir, "empty.bin", b"");
        let dest = dest_root(&dir, "dest");
        let delivery = Delivery::new(fast_options());
        let receipt = delivery.deliver(&source, &dest, "empty.bin").unwrap();
        assert_eq!(receipt.size, 0);
        assert_eq!(receipt.chunks, 0);
        assert_eq!(
            receipt.digest,
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );
        let held = fs::read(dest.join("empty.bin")).unwrap();
        assert!(held.is_empty());
    }

    #[test]
    fn a_file_smaller_than_one_chunk_delivers() {
        let dir = scratch("small");
        let source = write_source(&dir, "small.bin", b"short");
        let dest = dest_root(&dir, "dest");
        let delivery = Delivery::new(fast_options());
        let receipt = delivery.deliver(&source, &dest, "small.bin").unwrap();
        assert_eq!(receipt.size, 5);
        assert_eq!(receipt.chunks, 1);
        assert_eq!(fs::read(dest.join("small.bin")).unwrap(), b"short");
    }

    #[test]
    fn a_chunk_aligned_file_delivers() {
        let dir = scratch("aligned");
        let source = write_source(&dir, "aligned.bin", &[0x3C; 128]);
        let dest = dest_root(&dir, "dest");
        let delivery = Delivery::new(fast_options());
        let receipt = delivery.deliver(&source, &dest, "aligned.bin").unwrap();
        assert_eq!(receipt.chunks, 2);
        assert_eq!(fs::read(dest.join("aligned.bin")).unwrap(), vec![0x3C; 128]);
    }

    #[test]
    fn a_second_delivery_confirms_without_copying() {
        let dir = scratch("confirm");
        let source = write_source(&dir, "source.bin", &[0x7E; 200]);
        let dest = dest_root(&dir, "dest");
        let delivery = Delivery::new(fast_options());
        let first = delivery.deliver(&source, &dest, "rip.bin").unwrap();
        let second = delivery.deliver(&source, &dest, "rip.bin").unwrap();
        assert_eq!(second.digest, first.digest);
        assert_eq!(second.size, first.size);
        assert_eq!(second.attempts, 1);
        assert!(!second.resumed);
        assert_eq!(second.destination, first.destination);
        assert_eq!(fs::read(dest.join("rip.bin")).unwrap(), vec![0x7E; 200]);
        // Both jobs are committed in the journal.
        let journal = dest.join(STAGING_DIR).join(JOURNAL_NAME);
        let (records, _) = read_journal(&journal).unwrap();
        let committed = records
            .iter()
            .filter(|record| record.state == State::Committed)
            .count();
        assert_eq!(committed, 2);
    }

    #[test]
    fn a_different_file_at_the_destination_is_refused() {
        let dir = scratch("conflict");
        let source = write_source(&dir, "source.bin", &[0x11; 128]);
        let dest = dest_root(&dir, "dest");
        fs::write(dest.join("rip.bin"), &[0x22; 128]).unwrap();
        let delivery = Delivery::new(fast_options());
        let error = delivery.deliver(&source, &dest, "rip.bin").unwrap_err();
        assert!(error.contains("different file"), "{error}");
        // The held file is untouched.
        assert_eq!(fs::read(dest.join("rip.bin")).unwrap(), vec![0x22; 128]);
    }

    #[test]
    fn the_preflight_refuses_a_destination_that_cannot_hold_the_file() {
        // The arithmetic: the requirement is the size plus the reserve.
        let zero = SpacePolicy { reserve_bytes: 0 };
        assert!(space_check(100, 100, &zero).is_ok());
        assert!(space_check(101, 100, &zero).is_err());
        assert!(space_check(u64::MAX, 0, &SpacePolicy { reserve_bytes: 1 }).is_err());
        // The integration: a reserve larger than the volume refuses the
        // delivery before anything is staged or promised.
        let dir = scratch("preflight");
        let source = write_source(&dir, "source.bin", &[0x44; 128]);
        let dest = dest_root(&dir, "dest");
        let options = DeliveryOptions {
            space: SpacePolicy {
                reserve_bytes: u64::MAX / 2,
            },
            ..fast_options()
        };
        let delivery = Delivery::new(options);
        let error = delivery.deliver(&source, &dest, "rip.bin").unwrap_err();
        assert!(error.contains("free bytes"), "{error}");
        assert!(!dest.join(STAGING_DIR).exists());
        assert!(!dest.join("rip.bin").exists());
    }

    #[test]
    fn a_missing_destination_folder_is_an_error_and_is_never_created() {
        let dir = scratch("missing-dest");
        let source = write_source(&dir, "source.bin", &[0x55; 64]);
        let delivery = Delivery::new(fast_options());
        let error = delivery
            .deliver(&source, &dir.join("nowhere"), "rip.bin")
            .unwrap_err();
        assert!(error.contains("destination folder"), "{error}");
        assert!(!dir.join("nowhere").exists());
    }

    #[test]
    fn only_a_plain_file_name_is_accepted() {
        let dir = scratch("plain-name");
        let source = write_source(&dir, "source.bin", &[0x66; 64]);
        let dest = dest_root(&dir, "dest");
        let delivery = Delivery::new(fast_options());
        assert!(delivery.deliver(&source, &dest, "a/b").is_err());
        assert!(delivery.deliver(&source, &dest, "").is_err());
        assert!(delivery.deliver(&source, &dest, "..").is_err());
        assert!(delivery.deliver(&source, &dest, "  padded  ").is_err());
        // A directory source is not a file.
        assert!(delivery.deliver(&dest, &dest, "rip.bin").is_err());
    }

    #[test]
    fn a_transient_failure_resumes_from_the_durable_chunk() {
        let dir = scratch("transient-resume");
        let source = write_source(&dir, "source.bin", &[0x9C; 600]);
        let dest = dest_root(&dir, "dest");
        let armed = Arc::new(AtomicBool::new(true));
        let opener = {
            let armed = armed.clone();
            move |staging: &Path| {
                FileSink::open(staging).map(|sink| {
                    Box::new(FlakySink {
                        inner: sink,
                        fail_at: 64 * 3,
                        armed: armed.clone(),
                    }) as Box<dyn ChunkSink>
                })
            }
        };
        let delivery = Delivery::new(fast_options());
        let receipt = delivery
            .deliver_with_sink(&source, &dest, "rip.bin", &opener)
            .unwrap();
        // The first attempt died at chunk three; the second resumed from
        // the durable prefix and completed.
        assert_eq!(receipt.attempts, 2);
        assert!(receipt.resumed);
        assert_eq!(fs::read(dest.join("rip.bin")).unwrap(), vec![0x9C; 600]);
        let journal = dest.join(STAGING_DIR).join(JOURNAL_NAME);
        let (records, _) = read_journal(&journal).unwrap();
        let chunks = records
            .iter()
            .filter(|record| record.state == State::Chunk)
            .count();
        assert_eq!(chunks as u64, receipt.chunks);
    }

    #[test]
    fn an_exhausted_retry_fails_the_job_and_keeps_the_remnant() {
        let dir = scratch("exhausted");
        let source = write_source(&dir, "source.bin", &[0xAB; 400]);
        let dest = dest_root(&dir, "dest");
        let opener = |staging: &Path| {
            FileSink::open(staging).map(|sink| {
                Box::new(StuckSink {
                    inner: sink,
                    fail_at: 64 * 2,
                }) as Box<dyn ChunkSink>
            })
        };
        let options = DeliveryOptions {
            max_attempts: 2,
            ..fast_options()
        };
        let delivery = Delivery::new(options);
        let error = delivery
            .deliver_with_sink(&source, &dest, "rip.bin", &opener)
            .unwrap_err();
        assert!(error.contains("os error 116"), "{error}");
        // The job failed in the journal and the staged remnant is kept
        // for recovery.
        let journal = dest.join(STAGING_DIR).join(JOURNAL_NAME);
        let (records, _) = read_journal(&journal).unwrap();
        assert!(records.iter().any(|record| record.state == State::Failed));
        assert!(records
            .iter()
            .any(|record| record.job == receipt_job(&records) && record.state == State::Chunk));
        let staging_files: Vec<_> = fs::read_dir(dest.join(STAGING_DIR))
            .unwrap()
            .filter_map(Result::ok)
            .filter(|entry| entry.file_name().to_string_lossy().ends_with(".part"))
            .collect();
        assert_eq!(staging_files.len(), 1);
    }

    /// The single job id in a journal written by one delivery.
    fn receipt_job(records: &[Record]) -> String {
        records
            .iter()
            .find(|record| record.state == State::Planned)
            .map(|record| record.job.clone())
            .unwrap_or_default()
    }

    #[test]
    fn recovery_finishes_a_job_that_died_mid_copy() {
        let dir = scratch("recover-mid-copy");
        let source = write_source(&dir, "source.bin", &[0x5A; 300]);
        let dest = dest_root(&dir, "dest");
        let staging_dir = dest.join(STAGING_DIR);
        fs::create_dir_all(&staging_dir).unwrap();
        let staging = staging_dir.join("job-crash.part");
        let journal = staging_dir.join(JOURNAL_NAME);
        let view = hand_view(
            "job-crash",
            &source,
            &staging,
            &dest.join("rip.bin"),
            300,
            64,
        );
        assert_eq!(view.chunks, 5);
        append_record(&journal, &planned_record(&view)).unwrap();
        // A pass that dies at chunk two leaves the journal without a
        // failed record, exactly as a crash would.
        let delivery = Delivery::new(fast_options());
        let stuck = |staging: &Path| {
            FileSink::open(staging).map(|sink| {
                Box::new(StuckSink {
                    inner: sink,
                    fail_at: 64 * 2,
                }) as Box<dyn ChunkSink>
            })
        };
        let failure = delivery.run_pass(&view, &journal, &stuck).unwrap_err();
        assert!(failure.transient);
        // The journal holds the plan and two durable chunks.
        let (records, _) = read_journal(&journal).unwrap();
        let durable = records
            .iter()
            .filter(|record| record.state == State::Chunk)
            .count();
        assert_eq!(durable, 2);
        // A fresh engine with the production sink recovers the job.
        let opener = |staging: &Path| {
            FileSink::open(staging).map(|sink| Box::new(sink) as Box<dyn ChunkSink>)
        };
        let outcomes = delivery.recover_with_sink(&dest, &opener).unwrap();
        assert_eq!(outcomes.len(), 1);
        assert_eq!(outcomes[0].job, "job-crash");
        assert_eq!(outcomes[0].action, RecoveryAction::Completed);
        assert_eq!(fs::read(dest.join("rip.bin")).unwrap(), vec![0x5A; 300]);
        let (records, _) = read_journal(&journal).unwrap();
        assert!(records
            .iter()
            .any(|record| record.job == "job-crash" && record.state == State::Committed));
    }

    #[test]
    fn recovery_confirms_a_committed_job() {
        let dir = scratch("recover-confirmed");
        let source = write_source(&dir, "source.bin", &[0x83; 150]);
        let dest = dest_root(&dir, "dest");
        let delivery = Delivery::new(fast_options());
        let receipt = delivery.deliver(&source, &dest, "rip.bin").unwrap();
        let outcomes = delivery.recover(&dest).unwrap();
        assert_eq!(outcomes.len(), 1);
        assert_eq!(outcomes[0].job, receipt.job);
        assert_eq!(outcomes[0].action, RecoveryAction::Confirmed);
        assert_eq!(fs::read(dest.join("rip.bin")).unwrap(), vec![0x83; 150]);
    }

    #[test]
    fn recovery_cleans_a_failed_job() {
        let dir = scratch("recover-cleaned");
        let source = write_source(&dir, "source.bin", &[0x2D; 400]);
        let dest = dest_root(&dir, "dest");
        let opener = |staging: &Path| {
            FileSink::open(staging).map(|sink| {
                Box::new(StuckSink {
                    inner: sink,
                    fail_at: 64 * 3,
                }) as Box<dyn ChunkSink>
            })
        };
        let options = DeliveryOptions {
            max_attempts: 1,
            ..fast_options()
        };
        let delivery = Delivery::new(options);
        assert!(delivery
            .deliver_with_sink(&source, &dest, "rip.bin", &opener)
            .is_err());
        let staging_files = fs::read_dir(dest.join(STAGING_DIR))
            .unwrap()
            .filter_map(Result::ok)
            .filter(|entry| entry.file_name().to_string_lossy().ends_with(".part"))
            .count();
        assert_eq!(staging_files, 1);
        let outcomes = delivery.recover(&dest).unwrap();
        assert_eq!(outcomes.len(), 1);
        assert_eq!(outcomes[0].action, RecoveryAction::Cleaned);
        let staging_files = fs::read_dir(dest.join(STAGING_DIR))
            .unwrap()
            .filter_map(Result::ok)
            .filter(|entry| entry.file_name().to_string_lossy().ends_with(".part"))
            .count();
        assert_eq!(staging_files, 0);
    }

    #[test]
    fn recovery_reports_a_lost_job_when_the_source_is_gone() {
        let dir = scratch("recover-lost");
        let source = write_source(&dir, "source.bin", &[0x6B; 300]);
        let dest = dest_root(&dir, "dest");
        let staging_dir = dest.join(STAGING_DIR);
        fs::create_dir_all(&staging_dir).unwrap();
        let staging = staging_dir.join("job-gone.part");
        let journal = staging_dir.join(JOURNAL_NAME);
        let view = hand_view(
            "job-gone",
            &source,
            &staging,
            &dest.join("rip.bin"),
            300,
            64,
        );
        append_record(&journal, &planned_record(&view)).unwrap();
        // One durable chunk, then the source disappears.
        let bytes = fs::read(&source).unwrap();
        fs::write(&staging, &bytes[..64]).unwrap();
        append_record(
            &journal,
            &chunk_record(&view, 0, &format!("{:x}", Sha256::digest(&bytes[..64]))),
        )
        .unwrap();
        fs::remove_file(&source).unwrap();
        let delivery = Delivery::new(fast_options());
        let opener = |staging: &Path| {
            FileSink::open(staging).map(|sink| Box::new(sink) as Box<dyn ChunkSink>)
        };
        let outcomes = delivery.recover_with_sink(&dest, &opener).unwrap();
        assert_eq!(outcomes.len(), 1);
        assert_eq!(outcomes[0].action, RecoveryAction::Lost);
        assert!(
            outcomes[0].note.contains("source is gone"),
            "{}",
            outcomes[0].note
        );
    }

    #[test]
    fn a_torn_journal_tail_is_cut() {
        let dir = scratch("torn-tail");
        let source = write_source(&dir, "source.bin", &[0xF0; 130]);
        let dest = dest_root(&dir, "dest");
        let delivery = Delivery::new(fast_options());
        let receipt = delivery.deliver(&source, &dest, "rip.bin").unwrap();
        let journal = dest.join(STAGING_DIR).join(JOURNAL_NAME);
        // A record torn mid-write, as a crash would leave it.
        let mut torn = fs::read(&journal).unwrap();
        torn.extend_from_slice(b"{\"job\": \"torn\", \"state\": \"plan");
        fs::write(&journal, &torn).unwrap();
        let outcomes = delivery.recover(&dest).unwrap();
        assert_eq!(outcomes.len(), 1);
        assert_eq!(outcomes[0].job, receipt.job);
        assert_eq!(outcomes[0].action, RecoveryAction::Confirmed);
        // The torn line is gone from the journal.
        let tail = fs::read(&journal).unwrap();
        assert!(!tail.ends_with(b"plan"));
        let (records, _) = read_journal(&journal).unwrap();
        assert!(records.iter().all(|record| record.job == receipt.job));
    }

    #[test]
    fn recovery_proves_a_file_that_landed_without_its_last_record() {
        let dir = scratch("recover-cleared");
        let source = write_source(&dir, "source.bin", &[0x19; 200]);
        let dest = dest_root(&dir, "dest");
        let staging_dir = dest.join(STAGING_DIR);
        fs::create_dir_all(&staging_dir).unwrap();
        let staging = staging_dir.join("job-landed.part");
        let journal = staging_dir.join(JOURNAL_NAME);
        let view = hand_view(
            "job-landed",
            &source,
            &staging,
            &dest.join("rip.bin"),
            200,
            64,
        );
        // The copy and the verification were journaled; the move into
        // place happened but its committed record is gone.
        append_record(&journal, &planned_record(&view)).unwrap();
        let bytes = fs::read(&source).unwrap();
        for index in 0..view.chunks {
            let start = (index * 64) as usize;
            let end = (start + 64).min(bytes.len());
            append_record(
                &journal,
                &chunk_record(
                    &view,
                    index,
                    &format!("{:x}", Sha256::digest(&bytes[start..end])),
                ),
            )
            .unwrap();
        }
        append_record(&journal, &state_record(&view, State::Staged, None)).unwrap();
        append_record(&journal, &state_record(&view, State::Verified, None)).unwrap();
        fs::write(dest.join("rip.bin"), &bytes).unwrap();
        let delivery = Delivery::new(fast_options());
        let outcomes = delivery.recover(&dest).unwrap();
        assert_eq!(outcomes.len(), 1);
        assert_eq!(outcomes[0].action, RecoveryAction::Confirmed);
        let (records, _) = read_journal(&journal).unwrap();
        assert!(records
            .iter()
            .any(|record| record.job == "job-landed" && record.state == State::Committed));
    }

    #[test]
    fn network_mounts_are_classified_by_their_filesystem() {
        let mounts = "//server/share /mnt/nas nfs4 0 0\n\
                      /dev/sda / ext4 0 0\n\
                      //server/old /mnt/old cifs 0 0\n";
        assert_eq!(
            classify_mounts(Path::new("/mnt/nas/movies/a.mkv"), mounts),
            DestinationKind::Network
        );
        assert_eq!(
            classify_mounts(Path::new("/mnt/nas"), mounts),
            DestinationKind::Network
        );
        assert_eq!(
            classify_mounts(Path::new("/mnt/old/a.mkv"), mounts),
            DestinationKind::Network
        );
        assert_eq!(
            classify_mounts(Path::new("/home/user/a.mkv"), mounts),
            DestinationKind::Local
        );
        // The local root mount is not a network share even though a
        // network mount lives under it.
        assert_eq!(
            classify_mounts(Path::new("/mnt"), mounts),
            DestinationKind::Local
        );
        // An empty table classifies nothing as a network share.
        assert_eq!(
            classify_mounts(Path::new("/mnt/nas/a.mkv"), ""),
            DestinationKind::Local
        );
        // A local mount nested inside a network share classifies as local
        // and resolves no share root, because the deepest mount wins.
        let nested = "//server/share /mnt/nas nfs4 0 0\n\
                      /dev/sdb /mnt/nas/local ext4 0 0\n";
        assert_eq!(
            classify_mounts(Path::new("/mnt/nas/local/a.mkv"), nested),
            DestinationKind::Local
        );
        assert_eq!(
            network_root_with_mounts(Path::new("/mnt/nas/local/a.mkv"), nested),
            None
        );
        assert_eq!(
            classify_mounts(Path::new("/mnt/nas/other/a.mkv"), nested),
            DestinationKind::Network
        );
        // A UNC path is a network share on any platform.
        assert_eq!(
            classify(Path::new("\\\\server\\share\\a.mkv")),
            DestinationKind::Network
        );
        assert_eq!(DestinationKind::Network.label(), "network");
        assert_eq!(DestinationKind::Local.label(), "local");
    }

    #[test]
    fn the_network_root_is_the_mount_source() {
        let mounts = "//server/share /mnt/nas nfs4 0 0\n/dev/sda / ext4 0 0\n";
        assert_eq!(
            network_root_with_mounts(Path::new("/mnt/nas/a.mkv"), mounts),
            Some("//server/share".to_owned())
        );
        assert_eq!(
            network_root_with_mounts(Path::new("/home/a.mkv"), mounts),
            None
        );
        // A UNC path names its share root by shape.
        assert_eq!(
            unc_root("\\\\server\\share\\a.mkv"),
            Some("\\\\server\\share".to_owned())
        );
        assert_eq!(unc_root("\\\\server"), None);
        // A local destination resolves no share root.
        assert_eq!(network_root(Path::new("/")), None);
    }

    #[test]
    fn transient_errors_are_the_products_retry_set() {
        assert!(transient_message("Stale file handle (os error 116)."));
        assert!(transient_message("Connection reset (os error 104)."));
        assert!(transient_message("Resource busy (os error 16)."));
        assert!(transient_message("Host is unreachable (os error 113)."));
        assert!(!transient_message(
            "No such file or directory (os error 2)."
        ));
        assert!(!transient_message("No space left on device (os error 28)."));
        assert!(!transient_message("Permission denied."));
    }

    #[test]
    fn backoff_is_deterministic_and_capped() {
        let options = DeliveryOptions {
            retry_base: Duration::from_millis(100),
            retry_cap: Duration::from_millis(250),
            ..fast_options()
        };
        let first = backoff_for(&options, "job-1", 1);
        assert_eq!(first, backoff_for(&options, "job-1", 1));
        // Half to full of the capped base.
        assert!(first >= Duration::from_millis(50));
        assert!(first <= Duration::from_millis(250));
        let later = backoff_for(&options, "job-1", 4);
        assert!(later <= Duration::from_millis(250));
        // A zero base never sleeps.
        let zero = DeliveryOptions {
            retry_base: Duration::ZERO,
            ..fast_options()
        };
        assert_eq!(backoff_for(&zero, "job-1", 3), Duration::ZERO);
    }

    #[test]
    fn the_copy_plan_covers_the_file() {
        assert_eq!(chunk_count(0, 64), 0);
        assert_eq!(chunk_count(10, 64), 1);
        assert_eq!(chunk_count(64, 64), 1);
        assert_eq!(chunk_count(65, 64), 2);
        assert_eq!(chunk_count(300, 64), 5);
        assert_eq!(chunk_length(300, 0, 64), 64);
        assert_eq!(chunk_length(300, 4, 64), 44);
        assert_eq!(chunk_length(300, 5, 64), 0);
    }

    #[test]
    fn a_staged_chunk_that_corrupts_is_repaired_from_the_source() {
        let dir = scratch("repair");
        let source = write_source(&dir, "source.bin", &[0x11; 200]);
        let dest = dest_root(&dir, "dest");
        let staging = dir.join("staged.bin");
        let bytes = fs::read(&source).unwrap();
        fs::write(&staging, &bytes).unwrap();
        let view = hand_view(
            "job-repair",
            &source,
            &staging,
            &dest.join("rip.bin"),
            200,
            64,
        );
        let durable: Vec<String> = (0..view.chunks)
            .map(|index| {
                let start = (index * 64) as usize;
                let end = (start + 64).min(bytes.len());
                format!("{:x}", Sha256::digest(&bytes[start..end]))
            })
            .collect();
        // Corrupt one byte inside chunk one.
        {
            let mut staged = OpenOptions::new().write(true).open(&staging).unwrap();
            staged.seek(SeekFrom::Start(70)).unwrap();
            staged.write_all(&[0xFF]).unwrap();
        }
        let mut sink = FileSink::open(&staging).unwrap();
        verify_staged(&view, &durable, &mut sink).unwrap();
        assert_eq!(fs::read(&staging).unwrap(), bytes);
        // A wrong expectation cannot be repaired into agreement.
        let mut wrong = durable.clone();
        wrong[2] = "ff".repeat(32);
        {
            let mut staged = OpenOptions::new().write(true).open(&staging).unwrap();
            staged.seek(SeekFrom::Start(140)).unwrap();
            staged.write_all(&[0xEE]).unwrap();
        }
        let mut sink = FileSink::open(&staging).unwrap();
        let failure = verify_staged(&view, &wrong, &mut sink).unwrap_err();
        assert!(!failure.transient);
        assert!(
            failure.message.contains("after repair"),
            "{}",
            failure.message
        );
    }

    #[test]
    fn readback_proof_catches_a_tampered_destination() {
        let dir = scratch("readback");
        let source = write_source(&dir, "source.bin", &[0x0D; 100]);
        let path = dir.join("delivered.bin");
        fs::write(&path, &fs::read(&source).unwrap()).unwrap();
        let digest = crate::library_catalog::content_digest(&source).unwrap();
        readback_proof(&path, 100, &digest).unwrap();
        // A tampered byte fails the digest.
        {
            let mut file = OpenOptions::new().write(true).open(&path).unwrap();
            file.seek(SeekFrom::Start(50)).unwrap();
            file.write_all(&[0xEE]).unwrap();
        }
        let failure = readback_proof(&path, 100, &digest).unwrap_err();
        assert!(
            failure.message.contains("do not match"),
            "{}",
            failure.message
        );
        // A wrong size fails first.
        let failure = readback_proof(&path, 99, &digest).unwrap_err();
        assert!(failure.message.contains("planned"), "{}", failure.message);
    }

    #[test]
    fn the_module_starts_no_external_program_and_holds_no_unsafe() {
        let source = include_str!("network_delivery.rs");
        let product = source.split("#[cfg(test)]").next().unwrap();
        for needle in [
            "Command",
            "CommandExt",
            "process::Command",
            "unsafe {",
            "unsafe fn",
            "unsafe impl",
            "unsafe extern",
        ] {
            assert!(!product.contains(needle), "{needle} must not appear");
        }
    }
}
