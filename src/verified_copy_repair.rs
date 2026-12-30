//! Verified copy repair: the generalized "Match DVD folder" recovery.
//!
//! A damaged media file or disc folder is repaired from user-selected
//! candidate copies. Every candidate is scanned, judged against the intact
//! regions of the source to decide whether it carries the same source
//! content, and its agreeing sectors (or media segments) are verified before
//! any byte is written. A preview names every region that can be repaired,
//! from which copy, and with what proof; the repair then preserves the
//! original, refuses to overwrite a different file without an explicit
//! choice, and reports every region no verified copy can recover.

use std::collections::BTreeMap;
use std::fs::{self, File};
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;
use std::thread;

use serde_json::{json, Value};
use sha2::{Digest, Sha256};

use crate::media_pipeline::mpeg2::Mpeg2Reader;
use crate::memory_budget::{host_cpu_cores, ResourceMode};

pub type R<T> = Result<T, String>;

/// The registered operation name.
pub const OPERATION: &str = "verified_copy_repair";

/// The default comparison and repair sector: one DVD sector.
pub const DEFAULT_BLOCK_SIZE: u64 = 2048;
pub const MIN_BLOCK_SIZE: u64 = 512;
pub const MAX_BLOCK_SIZE: u64 = 64 * 1024 * 1024;
pub const DEFAULT_MIN_MATCH_PERCENT: u64 = 50;

/// What the operation does with the planned repair.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Action {
    Preview,
    Repair,
}

impl Action {
    pub fn parse(text: &str) -> R<Self> {
        match text.trim().to_ascii_lowercase().as_str() {
            "" | "preview" => Ok(Action::Preview),
            "repair" => Ok(Action::Repair),
            other => Err(format!("unknown action {other}. It reads preview, repair")),
        }
    }

    pub fn key(self) -> &'static str {
        match self {
            Action::Preview => "preview",
            Action::Repair => "repair",
        }
    }
}

/// Every runtime-configurable parameter of one repair run.
#[derive(Clone, Debug)]
pub struct Options {
    pub source: PathBuf,
    pub copies: Vec<PathBuf>,
    pub output: Option<PathBuf>,
    pub action: Action,
    pub workers: u64,
    pub block_size: u64,
    pub min_match_percent: u64,
    pub overwrite: bool,
    pub resource_mode: ResourceMode,
}

impl Default for Options {
    fn default() -> Self {
        Options {
            source: PathBuf::new(),
            copies: Vec::new(),
            output: None,
            action: Action::Preview,
            workers: 0,
            block_size: DEFAULT_BLOCK_SIZE,
            min_match_percent: DEFAULT_MIN_MATCH_PERCENT,
            overwrite: false,
            resource_mode: ResourceMode::Standard,
        }
    }
}

impl Options {
    /// Parse one operation request. Every field is optional except `source`
    /// and `copies`, and every field is configurable from the command line,
    /// the served RPC surface and the native GUI panel alike.
    pub fn parse(request: &Value) -> R<Self> {
        let mut options = Options::default();
        let source = require_text(request, "source")?;
        if source.trim().is_empty() {
            return Err("source is required".into());
        }
        options.source = PathBuf::from(source.trim());
        options.copies = parse_copies(request.get("copies"))?;
        if options.copies.is_empty() {
            return Err("copies must name at least one candidate copy".into());
        }
        if let Some(output) = optional_text(request, "output")? {
            if !output.trim().is_empty() {
                options.output = Some(PathBuf::from(output.trim()));
            }
        }
        if let Some(action) = optional_text(request, "action")? {
            options.action = Action::parse(&action)?;
        }
        if let Some(workers) = optional_u64(request, "workers")? {
            options.workers = workers;
        }
        if let Some(block) = optional_u64(request, "block_size")? {
            if block < MIN_BLOCK_SIZE || block > MAX_BLOCK_SIZE {
                return Err(format!(
                    "block_size must be between {MIN_BLOCK_SIZE} and {MAX_BLOCK_SIZE}, got {block}"
                ));
            }
            options.block_size = block;
        }
        if let Some(percent) = optional_u64(request, "min_match_percent")? {
            if percent < 1 || percent > 100 {
                return Err(format!(
                    "min_match_percent must be between 1 and 100, got {percent}"
                ));
            }
            options.min_match_percent = percent;
        }
        if let Some(overwrite) = optional_bool(request, "overwrite")? {
            options.overwrite = overwrite;
        }
        if let Some(mode) = optional_text(request, "resource_mode")? {
            match ResourceMode::parse_strict(&mode.trim()) {
                Some(mode) => options.resource_mode = mode,
                None => {
                    return Err(format!(
                        "unknown resource mode {mode}. It reads standard, performance, yolo"
                    ))
                }
            }
        }
        Ok(options)
    }

    /// The R16 worker count for this run: an explicit count is honoured
    /// (uncapped in YOLO, capped by the measured cores otherwise), and an
    /// unset count follows the resource mode.
    pub fn resolve_workers(&self) -> usize {
        let cores = host_cpu_cores();
        if self.workers > 0 {
            if self.resource_mode.is_yolo() {
                self.workers.max(1) as usize
            } else {
                self.workers.min(cores as u64).max(1) as usize
            }
        } else {
            match self.resource_mode {
                ResourceMode::Standard => (cores / 2).max(2).min(cores),
                ResourceMode::Performance => cores.saturating_sub(1).max(1),
                ResourceMode::Yolo => cores,
            }
        }
    }

    /// The default output: the source beside itself, suffixed `-repaired`.
    pub fn default_output(&self) -> PathBuf {
        let parent = self
            .source
            .parent()
            .filter(|parent| !parent.as_os_str().is_empty())
            .unwrap_or_else(|| Path::new("."));
        let name = self
            .source
            .file_name()
            .map(|name| name.to_string_lossy().into_owned())
            .unwrap_or_else(|| "source".into());
        let (stem, extension) = match name.split_once('.') {
            Some((stem, extension)) => (stem.to_owned(), format!(".{extension}")),
            None => (name, String::new()),
        };
        parent.join(format!("{stem}-repaired{extension}"))
    }
}

fn require_text(request: &Value, key: &str) -> R<String> {
    match request.get(key) {
        Some(Value::String(text)) => Ok(text.clone()),
        Some(Value::Null) | None => Err(format!("{key} is required")),
        Some(other) => Err(format!("{key} must be text, got {other}")),
    }
}

fn optional_text(request: &Value, key: &str) -> R<Option<String>> {
    match request.get(key) {
        Some(Value::String(text)) => Ok(Some(text.clone())),
        Some(Value::Null) | None => Ok(None),
        Some(other) => Err(format!("{} must be text, got {other}", key)),
    }
}

fn optional_u64(request: &Value, key: &str) -> R<Option<u64>> {
    match request.get(key) {
        Some(Value::Number(number)) => number
            .as_u64()
            .map(Some)
            .ok_or_else(|| format!("{key} must be a non-negative whole number, got {number}")),
        Some(Value::String(text)) if !text.trim().is_empty() => text
            .trim()
            .parse::<u64>()
            .map(Some)
            .map_err(|_| format!("{key} must be a whole number, got {text}")),
        Some(Value::Null) | None => Ok(None),
        Some(other) => Err(format!("{key} must be a whole number, got {other}")),
    }
}

fn optional_bool(request: &Value, key: &str) -> R<Option<bool>> {
    match request.get(key) {
        Some(Value::Bool(flag)) => Ok(Some(*flag)),
        Some(Value::Null) | None => Ok(None),
        Some(other) => Err(format!("{key} must be true or false, got {other}")),
    }
}

/// Normalize the `copies` field: one text path, a list of text paths, or the
/// GUI list rows (objects carrying one path column each).
fn parse_copies(value: Option<&Value>) -> R<Vec<PathBuf>> {
    let Some(value) = value else {
        return Ok(Vec::new());
    };
    let mut copies = Vec::new();
    match value {
        Value::String(text) => {
            if !text.trim().is_empty() {
                copies.push(PathBuf::from(text.trim()));
            }
        }
        Value::Array(items) => {
            for (index, item) in items.iter().enumerate() {
                match item {
                    Value::String(text) if !text.trim().is_empty() => {
                        copies.push(PathBuf::from(text.trim()));
                    }
                    Value::Object(row) => {
                        let text = row
                            .values()
                            .find_map(Value::as_str)
                            .map(str::trim)
                            .filter(|text| !text.is_empty())
                            .ok_or_else(|| format!("copies[{index}] must name a path"))?;
                        copies.push(PathBuf::from(text));
                    }
                    other => return Err(format!("copies[{index}] must name a path, got {other}")),
                }
            }
        }
        other => {
            return Err(format!(
                "copies must be a path or a list of paths, got {other}"
            ))
        }
    }
    let mut seen = std::collections::HashSet::new();
    let mut unique = Vec::new();
    for copy in copies {
        if seen.insert(copy.clone()) {
            unique.push(copy);
        }
    }
    Ok(unique)
}

fn sha256(bytes: &[u8]) -> [u8; 32] {
    let mut hasher = Sha256::new();
    hasher.update(bytes);
    hasher.finalize().into()
}

fn hex_to_digest(text: &str) -> Option<[u8; 32]> {
    let text = text.trim();
    if !text.chars().all(|c| c.is_ascii_hexdigit()) || text.len() != 64 {
        return None;
    }
    let mut digest = [0u8; 32];
    for (index, byte) in digest.iter_mut().enumerate() {
        *byte = u8::from_str_radix(&text[index * 2..index * 2 + 2], 16).ok()?;
    }
    Some(digest)
}

/// The block hashes of one file, the hash of the whole file, and its size.
/// The file is streamed, so a large optical volume never has to be resident
/// in memory just to be judged.
fn scan_file(path: &Path, block_size: usize) -> std::io::Result<(Vec<[u8; 32]>, [u8; 32], u64)> {
    let mut file = File::open(path)?;
    let mut whole = Sha256::new();
    let mut hashes = Vec::new();
    let mut block = vec![0u8; block_size];
    let mut chunk = vec![0u8; 1024 * 1024];
    let mut filled = 0usize;
    let mut size = 0u64;
    loop {
        let read = file.read(&mut chunk)?;
        if read == 0 {
            break;
        }
        whole.update(&chunk[..read]);
        size += read as u64;
        let mut offset = 0usize;
        while offset < read {
            let take = (block_size - filled).min(read - offset);
            block[filled..filled + take].copy_from_slice(&chunk[offset..offset + take]);
            filled += take;
            offset += take;
            if filled == block_size {
                let digest = sha256(&block);
                hashes.push(digest);
                filled = 0;
            }
        }
    }
    if filled > 0 {
        let digest = sha256(&block[..filled]);
        hashes.push(digest);
    }
    Ok((hashes, whole.finalize().into(), size))
}

/// The sidecar checksum of one file: `<file>.sha256` holding the hex digest,
/// optionally in `sha256sum` form (`HASH  name`).
fn read_sidecar(path: &Path) -> Option<[u8; 32]> {
    let sidecar = PathBuf::from(format!("{}.sha256", path.display()));
    let file = File::open(sidecar).ok()?;
    parse_sidecar_stream(file)
}

/// Parse a sidecar without retaining its contents. The digest occupies fixed
/// storage while UTF-8 validation continues through EOF to preserve the
/// previous `read_to_string` behavior for malformed optional sidecars.
fn parse_sidecar_stream(mut reader: impl Read) -> Option<[u8; 32]> {
    const BUFFER_BYTES: usize = 8 * 1024;
    let mut buffer = [0u8; BUFFER_BYTES + 4];
    let mut pending_bytes = 0usize;
    let mut digits = [0u8; 64];
    let mut digit_count = 0usize;

    loop {
        let read = loop {
            match reader.read(&mut buffer[pending_bytes..pending_bytes + BUFFER_BYTES]) {
                Ok(read) => break read,
                Err(error) if error.kind() == std::io::ErrorKind::Interrupted => continue,
                Err(_) => return None,
            }
        };
        if read == 0 {
            if pending_bytes != 0 || digit_count != digits.len() {
                return None;
            }
            return hex_to_digest(std::str::from_utf8(&digits).ok()?);
        }

        let available = pending_bytes + read;
        match std::str::from_utf8(&buffer[..available]) {
            Ok(text) => {
                collect_sidecar_digits(text, &mut digits, &mut digit_count);
                pending_bytes = 0;
            }
            Err(error) => {
                let valid_bytes = error.valid_up_to();
                let valid_text = std::str::from_utf8(&buffer[..valid_bytes]).ok()?;
                collect_sidecar_digits(valid_text, &mut digits, &mut digit_count);
                if error.error_len().is_some() {
                    return None;
                }
                pending_bytes = available - valid_bytes;
                if pending_bytes > 3 {
                    return None;
                }
                buffer.copy_within(valid_bytes..available, 0);
            }
        }
    }
}

fn collect_sidecar_digits(text: &str, digits: &mut [u8; 64], digit_count: &mut usize) {
    for byte in text.bytes() {
        if *digit_count < digits.len() && byte.is_ascii_hexdigit() {
            digits[*digit_count] = byte;
            *digit_count += 1;
        }
    }
}

/// Hash the named files in parallel, keeping the caller's order.
fn parallel_scan_files(
    paths: &[PathBuf],
    block_size: usize,
    workers: usize,
) -> Vec<Option<(Vec<[u8; 32]>, [u8; 32], u64)>> {
    let slots: Vec<Mutex<Option<(Vec<[u8; 32]>, [u8; 32], u64)>>> =
        (0..paths.len()).map(|_| Mutex::new(None)).collect();
    let next = AtomicUsize::new(0);
    thread::scope(|scope| {
        for _ in 0..workers.max(1).min(paths.len().max(1)) {
            scope.spawn(|| loop {
                let index = next.fetch_add(1, Ordering::SeqCst);
                if index >= paths.len() {
                    break;
                }
                let scanned = scan_file(&paths[index], block_size).ok();
                *slots[index].lock().unwrap() = scanned;
            });
        }
    });
    slots
        .into_iter()
        .map(|slot| {
            slot.into_inner()
                .unwrap_or_else(|poisoned| poisoned.into_inner())
        })
        .collect()
}

/// How one copy's region was proven to carry the source content.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Proof {
    /// The copy's whole file matches its `.sha256` sidecar.
    Sidecar,
    /// At least two verified same-content copies agree on this region.
    Consensus,
    /// One trusted same-content copy covers this region alone.
    Single,
}

impl Proof {
    fn rank(self) -> u8 {
        match self {
            Proof::Sidecar => 0,
            Proof::Consensus => 1,
            Proof::Single => 2,
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Proof::Sidecar => "sidecar",
            Proof::Consensus => "consensus",
            Proof::Single => "single",
        }
    }
}

/// One scanned candidate copy.
#[derive(Clone, Debug)]
pub struct Candidate {
    /// The path as the user named it.
    pub path: PathBuf,
    /// The file that was actually scanned, when a folder was resolved.
    pub resolved: Option<PathBuf>,
    pub exists: bool,
    pub is_dir: bool,
    pub size: u64,
    pub hashes: Vec<[u8; 32]>,
    pub sidecar: bool,
    pub same_content: bool,
    pub agreement_percent: f64,
    pub covered_blocks: usize,
    pub reason: String,
}

/// Judge one scanned file against the source's block hashes.
fn judge_scan(
    path: PathBuf,
    resolved: Option<PathBuf>,
    is_dir: bool,
    scanned: Option<(Vec<[u8; 32]>, [u8; 32], u64)>,
    sidecar: Option<[u8; 32]>,
    source_hashes: &[[u8; 32]],
    min_match_percent: u64,
) -> Candidate {
    let mut candidate = Candidate {
        path,
        resolved: resolved.clone(),
        exists: false,
        is_dir,
        size: 0,
        hashes: Vec::new(),
        sidecar: false,
        same_content: false,
        agreement_percent: 0.0,
        covered_blocks: 0,
        reason: String::new(),
    };
    let Some((hashes, whole, size)) = scanned else {
        candidate.reason = if is_dir {
            "the candidate copy is a folder; name the file inside it".into()
        } else if candidate.path.exists() {
            "the candidate copy cannot be read".into()
        } else {
            "the candidate copy does not exist".into()
        };
        return candidate;
    };
    candidate.exists = true;
    candidate.size = size;
    candidate.hashes = hashes;
    candidate.sidecar = sidecar.is_some_and(|expected| expected == whole);
    let overlap = source_hashes.len().min(candidate.hashes.len());
    candidate.covered_blocks = overlap;
    if overlap == 0 {
        candidate.reason = if candidate.hashes.is_empty() {
            "the candidate copy is empty".into()
        } else {
            "the candidate copy does not overlap the source".into()
        };
        return candidate;
    }
    let matches = source_hashes[..overlap]
        .iter()
        .zip(&candidate.hashes[..overlap])
        .filter(|(source, copy)| source == copy)
        .count();
    let percent = matches as f64 * 100.0 / overlap as f64;
    candidate.agreement_percent = percent;
    candidate.same_content = percent >= min_match_percent as f64;
    let coverage = if candidate.hashes.len() < source_hashes.len() {
        format!(
            "; the copy is truncated and covers {overlap} of {} regions",
            source_hashes.len()
        )
    } else {
        String::new()
    };
    candidate.reason = if candidate.same_content {
        format!("matches {percent:.1}% of the source regions{coverage}")
    } else {
        format!(
            "matches only {percent:.1}% of the source regions, so it is a different source{coverage}"
        )
    };
    candidate
}

/// Scan one candidate path, resolving a folder candidate to the file it is
/// named after and honouring its `.sha256` sidecar.
fn scan_candidate(
    path: &Path,
    source_file_name: Option<&str>,
    source_hashes: &[[u8; 32]],
    block_size: usize,
    min_match_percent: u64,
) -> Candidate {
    let is_dir = path.is_dir();
    let (scan_path, resolved) = match (is_dir, source_file_name) {
        (true, Some(name)) => {
            let inner = path.join(name);
            if inner.is_file() {
                (inner.clone(), Some(inner))
            } else {
                (path.to_path_buf(), None)
            }
        }
        _ => (path.to_path_buf(), None),
    };
    let scanned = scan_file(&scan_path, block_size).ok();
    let sidecar = if scanned.is_some() {
        read_sidecar(&scan_path)
    } else {
        None
    };
    judge_scan(
        path.to_path_buf(),
        resolved,
        is_dir,
        scanned,
        sidecar,
        source_hashes,
        min_match_percent,
    )
}

/// Scan the candidate copies of one file source in parallel.
fn scan_candidates(
    copies: &[PathBuf],
    source_file_name: Option<&str>,
    source_hashes: &[[u8; 32]],
    block_size: usize,
    min_match_percent: u64,
    workers: usize,
) -> Vec<Candidate> {
    let slots: Vec<Mutex<Option<Candidate>>> =
        (0..copies.len()).map(|_| Mutex::new(None)).collect();
    let next = AtomicUsize::new(0);
    thread::scope(|scope| {
        for _ in 0..workers.max(1).min(copies.len().max(1)) {
            scope.spawn(|| loop {
                let index = next.fetch_add(1, Ordering::SeqCst);
                if index >= copies.len() {
                    break;
                }
                let candidate = scan_candidate(
                    &copies[index],
                    source_file_name,
                    source_hashes,
                    block_size,
                    min_match_percent,
                );
                *slots[index].lock().unwrap() = Some(candidate);
            });
        }
    });
    slots
        .into_iter()
        .map(|slot| {
            slot.into_inner()
                .unwrap_or_else(|poisoned| poisoned.into_inner())
                .unwrap()
        })
        .collect()
}

/// The state of one source region after verification.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BlockState {
    Intact,
    Repaired,
    Unrecoverable,
}

impl BlockState {
    pub fn label(self) -> &'static str {
        match self {
            BlockState::Intact => "intact",
            BlockState::Repaired => "repaired",
            BlockState::Unrecoverable => "unrecoverable",
        }
    }
}

/// The verified verdict for one source region.
#[derive(Clone, Debug)]
pub struct Verdict {
    pub state: BlockState,
    pub from: Option<PathBuf>,
    pub proof: Option<Proof>,
    pub reason: String,
}

/// The plan for one file: every region's verdict and the counts, with the
/// verified copies alongside.
#[derive(Clone, Debug)]
pub struct FilePlan {
    pub size: u64,
    pub verdicts: Vec<Verdict>,
    pub bytes_recovered: u64,
    pub copies: Vec<Candidate>,
}

impl FilePlan {
    /// The per-state region counts: intact, repaired, unrecoverable.
    pub fn counts(&self) -> [u64; 3] {
        let mut counts = [0u64; 3];
        for verdict in &self.verdicts {
            counts[verdict.state as usize] += 1;
        }
        counts
    }
}

/// Keep the stronger donor for one region: proof rank first, then the user's
/// copy order, so the choice is deterministic.
fn consider_best<'a>(
    best: &mut Option<(u8, usize, &'a Candidate, Proof)>,
    rank: u8,
    order: usize,
    donor: &'a Candidate,
    proof: Proof,
) {
    let better = match best {
        Some((best_rank, best_order, _, _)) => (rank, order) < (*best_rank, *best_order),
        None => true,
    };
    if better {
        *best = Some((rank, order, donor, proof));
    }
}

/// Classify every source region against the verified same-content copies and
/// assemble the repaired bytes. The donor for each region is chosen by proof
/// strength, then by the user's copy order, so the result is deterministic.
fn plan_verdicts(
    source: &[u8],
    source_hashes: &[[u8; 32]],
    candidates: &[Candidate],
    block_size: usize,
) -> (Vec<Verdict>, Vec<u8>, u64) {
    let block_size = block_size.max(1);
    let mut verdicts = Vec::with_capacity(source_hashes.len());
    let mut repaired = source.to_vec();
    let mut bytes_recovered = 0u64;
    for (index, source_hash) in source_hashes.iter().enumerate() {
        let offset = index as u64 * block_size as u64;
        let covering: Vec<(usize, &Candidate)> = candidates
            .iter()
            .enumerate()
            .filter(|(_, candidate)| {
                candidate.exists && candidate.same_content && offset < candidate.size
            })
            .collect();
        if covering.is_empty() {
            verdicts.push(Verdict {
                state: BlockState::Unrecoverable,
                from: None,
                proof: None,
                reason: "no verified copy covers this region; the original bytes are kept".into(),
            });
            continue;
        }
        if let Some((_, candidate)) = covering
            .iter()
            .find(|(_, candidate)| candidate.hashes[index] == *source_hash)
        {
            verdicts.push(Verdict {
                state: BlockState::Intact,
                from: Some(candidate.path.clone()),
                proof: None,
                reason: format!("matches the verified copy {}", candidate.path.display()),
            });
            continue;
        }
        // The source region disagrees with every covering copy. Choose the
        // donor by proof: a sidecar-verified copy always, then a consensus
        // between two or more copies, then a lone trusted copy. Ties break
        // by the user's copy order, so the choice is deterministic.
        let mut best: Option<(u8, usize, &Candidate, Proof)> = None;
        let mut groups: BTreeMap<[u8; 32], Vec<(usize, &Candidate)>> = BTreeMap::new();
        for (order, candidate) in covering
            .iter()
            .filter(|(_, c)| c.hashes[index] != *source_hash)
        {
            groups
                .entry(candidate.hashes[index])
                .or_default()
                .push((*order, *candidate));
        }
        for (_, group) in &groups {
            if group.len() >= 2 {
                for (order, donor) in group {
                    let proof = if donor.sidecar {
                        Proof::Sidecar
                    } else {
                        Proof::Consensus
                    };
                    consider_best(&mut best, proof.rank(), *order, donor, proof);
                }
            }
        }
        for (order, donor) in &covering {
            if donor.sidecar && donor.hashes[index] != *source_hash {
                consider_best(
                    &mut best,
                    Proof::Sidecar.rank(),
                    *order,
                    donor,
                    Proof::Sidecar,
                );
            }
        }
        if covering.len() == 1 {
            let (order, donor) = covering[0];
            consider_best(&mut best, Proof::Single.rank(), order, donor, Proof::Single);
        }
        let Some((_, _, donor, proof)) = best else {
            verdicts.push(Verdict {
                state: BlockState::Unrecoverable,
                from: None,
                proof: None,
                reason: "the candidate copies disagree and none carries a verified value here"
                    .into(),
            });
            continue;
        };
        let donor_path = donor.resolved.clone().unwrap_or_else(|| donor.path.clone());
        let length = block_size.min((donor.size - offset) as usize);
        match read_block(&donor_path, offset, length) {
            Ok(bytes) => {
                let start = offset as usize;
                let end = (start + bytes.len()).min(repaired.len());
                repaired[start..end].copy_from_slice(&bytes[..end - start]);
                bytes_recovered += (end - start) as u64;
                let mut reason =
                    format!("restored from the verified copy {}", donor.path.display());
                if (end - start) < block_size {
                    reason.push_str(" (the copy is truncated here)");
                }
                verdicts.push(Verdict {
                    state: BlockState::Repaired,
                    from: Some(donor.path.clone()),
                    proof: Some(proof),
                    reason,
                });
            }
            Err(error) => verdicts.push(Verdict {
                state: BlockState::Unrecoverable,
                from: Some(donor.path.clone()),
                proof: None,
                reason: format!(
                    "the verified copy {} cannot be read here: {error}",
                    donor.path.display()
                ),
            }),
        }
    }
    (verdicts, repaired, bytes_recovered)
}

/// Read `length` bytes of one file at `offset`.
fn read_block(path: &Path, offset: u64, length: usize) -> std::io::Result<Vec<u8>> {
    let mut file = File::open(path)?;
    file.seek(SeekFrom::Start(offset))?;
    let mut bytes = vec![0u8; length];
    let mut filled = 0usize;
    while filled < length {
        let read = file.read(&mut bytes[filled..])?;
        if read == 0 {
            bytes.truncate(filled);
            break;
        }
        filled += read;
    }
    Ok(bytes)
}

/// Merge consecutive verdicts with the same state, donor and proof into the
/// regions the preview and the report present.
fn merged_regions(source_len: u64, verdicts: &[Verdict], block_size: usize) -> Vec<Value> {
    let block = block_size.max(1) as u64;
    let region_length = |index: usize| -> u64 {
        let offset = index as u64 * block;
        block.min(source_len.saturating_sub(offset))
    };
    let mut regions: Vec<Value> = Vec::new();
    for (index, verdict) in verdicts.iter().enumerate() {
        let length = region_length(index);
        let from = verdict
            .from
            .as_ref()
            .map(|path| path.to_string_lossy().into_owned());
        let proof = verdict.proof.map(|proof| proof.label().to_owned());
        let continues = regions.last().is_some_and(|last| {
            last["state"].as_str() == Some(verdict.state.label())
                && last["from"].as_str() == from.as_deref()
                && last["proof"].as_str() == proof.as_deref()
        });
        if continues {
            if let Some(last) = regions.last_mut() {
                let start = last["start"].as_u64().unwrap_or(0);
                let end = last["end"].as_u64().unwrap_or(start) + length;
                last["end"] = json!(end);
                last["length"] = json!(end - start);
            }
        } else {
            let start = index as u64 * block_size as u64;
            regions.push(json!({
                "start": start,
                "end": start + length,
                "length": length,
                "state": verdict.state.label(),
                "from": from,
                "proof": proof,
                "reason": verdict.reason,
            }));
        }
    }
    regions
}

/// The files one folder holds, as sorted relative paths.
fn folder_files(folder: &Path) -> std::io::Result<Vec<PathBuf>> {
    let mut out = Vec::new();
    let mut stack = vec![folder.to_path_buf()];
    while let Some(dir) = stack.pop() {
        let mut entries: Vec<_> = fs::read_dir(&dir)?.filter_map(|entry| entry.ok()).collect();
        entries.sort_by_key(|entry| entry.path());
        for entry in entries {
            let path = entry.path();
            let metadata = fs::symlink_metadata(&path)?;
            if metadata.is_dir() {
                stack.push(path);
            } else if metadata.is_file() {
                if let Ok(relative) = path.strip_prefix(folder) {
                    out.push(relative.to_path_buf());
                }
            }
        }
    }
    out.sort();
    Ok(out)
}

/// Resolve one candidate copy to the file that would supply one source file.
fn resolve_copy_file(source_file: &Path, candidate: &Path) -> Option<PathBuf> {
    if candidate.is_dir() {
        let resolved = candidate.join(source_file);
        resolved.is_file().then_some(resolved)
    } else if candidate.is_file() && candidate.file_name() == source_file.file_name() {
        Some(candidate.to_path_buf())
    } else {
        None
    }
}

/// The whole repair run: scan, verify, plan, optionally write, and report.
pub fn run(options: &Options) -> R<Value> {
    let workers = options.resolve_workers();
    let block_size = options.block_size as usize;
    let metadata = fs::symlink_metadata(&options.source).map_err(|error| {
        format!(
            "The source does not exist: {} ({error})",
            options.source.display()
        )
    })?;
    let is_dir = metadata.is_dir();
    let mut warnings = Vec::new();
    if options.copies.iter().any(|copy| copy == &options.source) {
        warnings.push("one candidate copy is the source itself".into());
    }
    let output = options
        .output
        .clone()
        .unwrap_or_else(|| options.default_output());

    let mut report = if is_dir {
        run_folder(options, &output, workers, block_size, &mut warnings)?
    } else {
        run_file(options, &output, workers, block_size, &mut warnings)?
    };

    report["operation"] = json!(OPERATION);
    report["action"] = json!(options.action.key());
    report["source"] = json!(options.source.to_string_lossy());
    report["kind"] = json!(if is_dir { "folder" } else { "file" });
    report["output"] = json!(output.to_string_lossy());
    report["block_size"] = json!(options.block_size);
    report["min_match_percent"] = json!(options.min_match_percent);
    report["workers"] = json!(workers);
    report["resource_mode"] = json!(options.resource_mode.key());
    report["preserved_original"] = json!(output != options.source);
    report["warnings"] = json!(warnings);
    Ok(report)
}

/// The single-file repair path.
fn run_file(
    options: &Options,
    output: &Path,
    workers: usize,
    block_size: usize,
    warnings: &mut Vec<String>,
) -> R<Value> {
    let source = fs::read(&options.source).map_err(|error| {
        format!(
            "The source cannot be read: {} ({error})",
            options.source.display()
        )
    })?;
    let source_hashes = source
        .chunks(block_size)
        .map(sha256)
        .collect::<Vec<[u8; 32]>>();
    if source_hashes.is_empty() {
        warnings.push("the source is empty; there is nothing to repair".into());
    }

    let scanned = scan_candidates(
        &options.copies,
        options.source.file_name().and_then(|name| name.to_str()),
        &source_hashes,
        block_size,
        options.min_match_percent,
        workers,
    );
    if scanned.iter().any(|candidate| candidate.resolved.is_some()) {
        warnings.push("a folder candidate was resolved to the file it is named after".into());
    }

    let (verdicts, repaired, bytes_recovered) =
        plan_verdicts(&source, &source_hashes, &scanned, block_size);
    let plan = FilePlan {
        size: source.len() as u64,
        verdicts,
        bytes_recovered,
        copies: scanned.clone(),
    };
    let counts = plan.counts();
    let verified = scanned.iter().any(|candidate| candidate.same_content);

    let media_source = verify_media(&options.source, &source);
    if !verified && options.action == Action::Repair {
        return Err(format!(
            "no candidate copy carries the same source content as {}; nothing is written",
            options.source.display()
        ));
    }
    let media = if options.action == Action::Repair {
        let written = write_file(
            output,
            &repaired,
            options.overwrite,
            output == &options.source,
        )?;
        let mut media = verify_media(output, &fs::read(output).unwrap_or_default());
        media["written"] = json!(written);
        media
    } else {
        let mut media = verify_media(output, &repaired);
        media["written"] = json!(false);
        media
    };

    let mut report = json!({
        "written": options.action == Action::Repair,
        "copies": plan.copies.iter().map(candidate_report).collect::<Vec<_>>(),
        "blocks": {
            "total": counts[0] + counts[1] + counts[2],
            "intact": counts[0],
            "repaired": counts[1],
            "unrecoverable": counts[2],
        },
        "bytes_recovered": plan.bytes_recovered,
        "regions": merged_regions(source.len() as u64, &plan.verdicts, block_size),
        "media": media,
        "media_source": media_source,
    });
    if !verified {
        report["note"] = json!(
            "no candidate copy carries the same source content; nothing can be verified, so nothing is written"
        );
    }
    Ok(report)
}

/// The disc-folder repair path: every file of the folder is repaired from the
/// verified copies that carry the same relative file.
fn run_folder(
    options: &Options,
    output: &Path,
    workers: usize,
    block_size: usize,
    warnings: &mut Vec<String>,
) -> R<Value> {
    let files = folder_files(&options.source)
        .map_err(|error| format!("The source folder cannot be listed: {error}"))?;
    if files.is_empty() {
        warnings.push("the source folder holds no files".into());
    }

    let mut file_reports = Vec::new();
    let mut totals = [0u64; 4];
    let mut bytes_recovered_total = 0u64;
    let mut files_repaired = 0u64;
    let mut written_any = false;
    let in_place = output == &options.source;
    for file in &files {
        let source_path = options.source.join(file);
        let source = fs::read(&source_path).map_err(|error| {
            format!(
                "The source file {} cannot be read: {error}",
                source_path.display()
            )
        })?;
        let source_hashes = source
            .chunks(block_size)
            .map(sha256)
            .collect::<Vec<[u8; 32]>>();

        // Resolve this file's copies, then hash every resolved file in
        // parallel. A folder candidate supplies its same-named relative; a
        // file candidate supplies only the file it is named after.
        let mut resolved_paths = Vec::new();
        let mut named_paths = Vec::new();
        for candidate in &options.copies {
            named_paths.push(candidate.clone());
            resolved_paths.push(resolve_copy_file(file, candidate));
        }
        let to_scan: Vec<PathBuf> = resolved_paths.iter().flatten().cloned().collect();
        let scans = parallel_scan_files(&to_scan, block_size, workers);
        let mut scan_cursor = 0usize;
        let mut candidates = Vec::new();
        for (named, resolved) in named_paths.iter().zip(&resolved_paths) {
            let scanned = match resolved {
                Some(_) => {
                    let scanned = scans[scan_cursor].clone();
                    scan_cursor += 1;
                    scanned
                }
                None => None,
            };
            let sidecar = resolved.as_deref().and_then(read_sidecar);
            let mut candidate = judge_scan(
                named.clone(),
                resolved.clone(),
                resolved.as_ref().is_some_and(|path| path.is_dir()),
                scanned,
                sidecar,
                &source_hashes,
                options.min_match_percent,
            );
            if resolved.is_none() {
                // Name why this copy cannot supply this file, honestly.
                candidate.reason = if named.is_dir() {
                    "the candidate folder does not hold this file".into()
                } else if named.is_file() {
                    "the candidate copy is named after a different file".into()
                } else {
                    "the candidate copy does not exist".into()
                };
            }
            candidates.push(candidate);
        }

        let (verdicts, repaired, bytes_recovered) =
            plan_verdicts(&source, &source_hashes, &candidates, block_size);
        let plan = FilePlan {
            size: source.len() as u64,
            verdicts,
            bytes_recovered,
            copies: candidates.clone(),
        };
        let counts = plan.counts();
        totals[0] += counts[0];
        totals[1] += counts[1];
        totals[2] += counts[2];
        totals[3] += source_hashes.len() as u64;
        bytes_recovered_total += bytes_recovered;
        if counts[1] > 0 {
            files_repaired += 1;
        }

        let target = output.join(file);
        if options.action == Action::Repair {
            let written = write_file(&target, &repaired, options.overwrite, in_place)?;
            written_any |= written;
        }

        file_reports.push(json!({
            "path": file.to_string_lossy(),
            "size": plan.size,
            "blocks": {
                "total": counts[0] + counts[1] + counts[2],
                "intact": counts[0],
                "repaired": counts[1],
                "unrecoverable": counts[2],
            },
            "bytes_recovered": plan.bytes_recovered,
            "copies": plan.copies.iter().map(candidate_report).collect::<Vec<_>>(),
            "regions": merged_regions(source.len() as u64, &plan.verdicts, block_size),
        }));
    }

    // Verify the first MPEG-2 file of the folder, honestly naming it.
    let media = {
        let is_mpeg2 = |path: &Path| {
            path.extension()
                .map(|extension| {
                    matches!(
                        extension.to_string_lossy().to_ascii_lowercase().as_str(),
                        "mpg" | "mpeg" | "m2v" | "m2p" | "mpv" | "vob" | "evo"
                    )
                })
                .unwrap_or(false)
        };
        match files.iter().find(|file| is_mpeg2(file)) {
            Some(file) => {
                let before = fs::read(options.source.join(file)).unwrap_or_default();
                let mut media = verify_media(file, &before);
                media["file"] = json!(file.to_string_lossy());
                if options.action == Action::Repair {
                    let target = output.join(file);
                    let after = fs::read(&target).unwrap_or_default();
                    let repaired_media = verify_media(&target, &after);
                    media["repaired_playable"] = json!(repaired_media["playable"]);
                    media["repaired_frames"] = json!(repaired_media["frames"]);
                }
                media
            }
            None => json!({
                "kind": "byte-level",
                "playable": null,
                "note": "the folder holds no MPEG-2 file the built-in decoder can verify",
            }),
        }
    };

    Ok(json!({
        "written": written_any,
        "files": file_reports,
        "files_repaired": files_repaired,
        "blocks": {
            "total": totals[3],
            "intact": totals[0],
            "repaired": totals[1],
            "unrecoverable": totals[2],
        },
        "bytes_recovered": bytes_recovered_total,
        "media": media,
    }))
}

/// The JSON report of one scanned candidate.
fn candidate_report(candidate: &Candidate) -> Value {
    json!({
        "path": candidate.path.to_string_lossy(),
        "exists": candidate.exists,
        "kind": if candidate.is_dir { "folder" } else { "file" },
        "size": candidate.size,
        "same_content": candidate.same_content,
        "agreement_percent": (candidate.agreement_percent * 10.0).round() / 10.0,
        "covered_blocks": candidate.covered_blocks,
        "sidecar_verified": candidate.sidecar,
        "reason": candidate.reason,
    })
}

/// Write the repaired bytes beside the original, preserving it. An existing
/// different file is only replaced when the caller made the explicit choice.
fn write_file(output: &Path, repaired: &[u8], overwrite: bool, in_place: bool) -> R<bool> {
    if let Ok(current) = fs::read(output) {
        if current == repaired {
            return Ok(false);
        }
        if in_place && !overwrite {
            return Err(format!(
                "repairing in place replaces the original {}; allow the overwrite to continue",
                output.display()
            ));
        }
        if !overwrite {
            return Err(format!(
                "the output {} already exists as a different file; choose another output or allow the overwrite",
                output.display()
            ));
        }
    } else if in_place && !overwrite {
        return Err(format!(
            "repairing in place replaces the original {}; allow the overwrite to continue",
            output.display()
        ));
    }
    if let Some(parent) = output.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)
                .map_err(|error| format!("the output folder cannot be created: {error}"))?;
        }
    }
    let temporary = PathBuf::from(format!("{}.part", output.display()));
    let mut file = File::create(&temporary)
        .map_err(|error| format!("the output cannot be written: {error}"))?;
    file.write_all(repaired)
        .map_err(|error| format!("the output cannot be written: {error}"))?;
    file.sync_all()
        .map_err(|error| format!("the output cannot be flushed: {error}"))?;
    drop(file);
    fs::rename(&temporary, output)
        .map_err(|error| format!("the output cannot be placed: {error}"))?;
    Ok(true)
}

/// Verify one file with the product's own resilient decoder when the built-in
/// decoder covers it: the frames that decode and the concealment the damage
/// forced are reported honestly instead of being guessed.
fn verify_media(path: &Path, bytes: &[u8]) -> Value {
    let extension = path
        .extension()
        .map(|extension| extension.to_string_lossy().to_ascii_lowercase())
        .unwrap_or_default();
    if !matches!(
        extension.as_str(),
        "mpg" | "mpeg" | "m2v" | "m2p" | "mpv" | "vob" | "evo"
    ) {
        return json!({
            "kind": "byte-level",
            "playable": null,
            "note": "the built-in decoder covers MPEG-2 video; this file is verified at the sector level only",
        });
    }
    let mut reader = Mpeg2Reader::resilient();
    reader.push(bytes);
    reader.finish();
    let mut frames = 0usize;
    let mut error = None;
    loop {
        match reader.next_pictures() {
            Ok(batch) if !batch.is_empty() => frames += batch.len(),
            Ok(_) => break,
            Err(text) => {
                error = Some(text);
                break;
            }
        }
    }
    let damage = reader.damage();
    let mut media = json!({
        "kind": "mpeg2",
        "playable": error.is_none() && frames > 0 && !damage.any(),
        "frames": frames,
        "concealed_macroblocks": damage.concealed_macroblocks,
        "damaged_pictures": damage.damaged_pictures,
        "inserted_pictures": damage.inserted_pictures,
        "skipped_packets": damage.skipped_packets,
        "resynced_packets": damage.resynced_packets,
    });
    if let Some(error) = error {
        media["error"] = json!(error);
    }
    media
}

/// The operation entry point: parse one request, run the repair, and answer
/// with the full report.
pub fn operation(request: &Value) -> R<Value> {
    let mut answer = crate::copy_repair::operation(request)?;
    if let Some(fields) = answer.as_object_mut() {
        fields.insert("operation".into(), json!(OPERATION));
    }
    Ok(answer)
}

#[cfg(test)]
mod tests;
