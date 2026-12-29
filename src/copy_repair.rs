//! Copy repair: generalized "Match DVD folder" recovery.
//!
//! A damaged media file or disc folder is repaired from user-selected
//! candidate copies. Every candidate is scanned, judged against the intact
//! regions of the source to decide whether it carries the same source
//! content, and its agreeing sectors (or media segments) are checked before
//! any byte is written. A preview names every region that can be repaired,
//! from which copy, and with what proof; the repair then preserves the
//! original, refuses to overwrite a different file without an explicit
//! choice, refuses a folder repair that fixes nothing, and reports every
//! region no candidate copy can recover.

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
use crate::memory_budget::{
    self, BudgetConfig, BudgetLease, BudgetPolicy, ResourceMode, UNBOUNDED_CEILING,
};

pub type R<T> = Result<T, String>;

/// The registered operation name.
pub const OPERATION: &str = "copy_repair";

/// The default comparison and repair sector: one DVD sector.
pub const DEFAULT_BLOCK_SIZE: u64 = 2048;
pub const MIN_BLOCK_SIZE: u64 = 512;
pub const DEFAULT_MIN_MATCH_PERCENT: u64 = 50;

const MIN_IO_CHUNK: usize = 512;
const STANDARD_IO_CHUNK: usize = 1024 * 1024;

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
    /// the served RPC surface and the UI panel alike.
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
            if block < MIN_BLOCK_SIZE {
                return Err(format!(
                    "block_size must be at least {MIN_BLOCK_SIZE}, got {block}"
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
            match ResourceMode::parse_strict(mode.trim()) {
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
        let cores = memory_budget::host_cpu_cores();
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
        Some(Value::Number(number)) => number.as_u64().map(Some).ok_or_else(|| {
            format!("{key} must be a non-negative whole number, got {number}")
        }),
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
        other => return Err(format!("copies must be a path or a list of paths, got {other}")),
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
    let text = text.trim().to_ascii_lowercase();
    if !text.chars().all(|c| c.is_ascii_hexdigit()) || text.len() != 64 {
        return None;
    }
    let mut digest = [0u8; 32];
    for (index, byte) in digest.iter_mut().enumerate() {
        *byte = u8::from_str_radix(&text[index * 2..index * 2 + 2], 16).ok()?;
    }
    Some(digest)
}

fn fallible_zero_vec(len: usize, label: &str) -> R<Vec<u8>> {
    let mut buf = Vec::new();
    buf.try_reserve_exact(len)
        .map_err(|_| format!("cannot allocate {len} bytes for {label}"))?;
    buf.resize(len, 0u8);
    Ok(buf)
}

fn budget_config_for(mode: ResourceMode) -> BudgetConfig {
    let mut config = memory_budget::effective_config();
    config.mode = mode;
    config
}

/// Size and reserve bounded host streaming buffers against the shared R16
/// memory budget. In YOLO mode software caps are lifted; in Standard and
/// Performance modes buffer sizes and worker counts stay within the active
/// headroom, failing truthfully when even one minimum buffer does not fit.
fn reserve_io_buffers(
    scope: &str,
    policy: &BudgetPolicy,
    requested_workers: usize,
    preferred_per_worker: usize,
) -> R<(BudgetLease, usize, usize)> {
    let workers = requested_workers.max(1);
    let preferred = preferred_per_worker.max(MIN_IO_CHUNK);
    if policy.mode.is_yolo() {
        let total = (workers as u64).saturating_mul(preferred as u64);
        let lease = BudgetLease::reserve(scope, total, true)?;
        return Ok((lease, workers, preferred));
    }

    let mut attempt_workers = workers;
    let mut attempt_chunk = preferred;
    for _ in 0..3 {
        let ceiling = policy.system_ceiling();
        let max_total = if ceiling == UNBOUNDED_CEILING {
            (attempt_workers as u64).saturating_mul(attempt_chunk as u64)
        } else {
            let ledger = memory_budget::shared_ledger()
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            let used = if policy.capacity.unified {
                ledger
                    .resident_total()
                    .saturating_add(ledger.dispatch_host_bytes())
            } else {
                ledger
                    .resident_system()
                    .saturating_add(ledger.dispatch_host_bytes())
            };
            ceiling.saturating_sub(used)
        };
        if max_total < MIN_IO_CHUNK as u64 {
            BudgetLease::reserve(scope, MIN_IO_CHUNK as u64, false)?;
        }
        attempt_workers = ((max_total / MIN_IO_CHUNK as u64) as usize)
            .min(workers)
            .max(1);
        attempt_chunk = ((max_total / attempt_workers as u64) as usize)
            .min(preferred)
            .max(MIN_IO_CHUNK);
        let total = (attempt_workers as u64).saturating_mul(attempt_chunk as u64);
        match BudgetLease::reserve(scope, total, false) {
            Ok(lease) => return Ok((lease, attempt_workers, attempt_chunk)),
            Err(err) if attempt_workers == 1 && attempt_chunk == MIN_IO_CHUNK => return Err(err),
            Err(_) => continue,
        }
    }
    let lease = BudgetLease::reserve(scope, MIN_IO_CHUNK as u64, false)?;
    Ok((lease, 1, MIN_IO_CHUNK))
}

#[derive(Debug)]
enum ScanError {
    Io(std::io::Error),
    Budget(String),
}

struct FileScan {
    hashes: Vec<[u8; 32]>,
    whole: Option<[u8; 32]>,
    size: u64,
    _lease: BudgetLease,
    #[allow(dead_code)]
    workers_used: usize,
}

/// Hash a contiguous range of blocks from `path` using a bounded streaming
/// buffer so arbitrary `block_size` values stay within the R16 memory budget.
fn hash_block_range(
    path: &Path,
    file_size: u64,
    block_size: u64,
    start_block: usize,
    out: &mut [[u8; 32]],
    chunk_bytes: usize,
    mut whole_hasher: Option<&mut Sha256>,
) -> Result<(), ScanError> {
    if out.is_empty() {
        return Ok(());
    }
    let mut file = File::open(path).map_err(ScanError::Io)?;
    let start_offset = (start_block as u64)
        .checked_mul(block_size)
        .ok_or_else(|| ScanError::Budget("block offset overflow".into()))?;
    if start_offset > 0 {
        file.seek(SeekFrom::Start(start_offset))
            .map_err(ScanError::Io)?;
    }
    let mut buf = fallible_zero_vec(chunk_bytes, "copy repair scan buffer")
        .map_err(ScanError::Budget)?;
    let mut buf_pos = 0usize;
    let mut buf_len = 0usize;

    for (local_index, slot) in out.iter_mut().enumerate() {
        let block_index = (start_block + local_index) as u64;
        let block_offset = block_index
            .checked_mul(block_size)
            .ok_or_else(|| ScanError::Budget("block offset overflow".into()))?;
        let mut remaining = block_size.min(file_size.saturating_sub(block_offset));
        let mut hasher = Sha256::new();
        while remaining > 0 {
            if buf_pos == buf_len {
                let read = file.read(&mut buf).map_err(ScanError::Io)?;
                if read == 0 {
                    return Err(ScanError::Io(std::io::Error::new(
                        std::io::ErrorKind::UnexpectedEof,
                        "file shrank while scanning",
                    )));
                }
                buf_pos = 0;
                buf_len = read;
            }
            let avail = (buf_len - buf_pos) as u64;
            let take = remaining.min(avail) as usize;
            let slice = &buf[buf_pos..buf_pos + take];
            hasher.update(slice);
            if let Some(whole) = whole_hasher.as_deref_mut() {
                whole.update(slice);
            }
            buf_pos += take;
            remaining -= take as u64;
        }
        *slot = hasher.finalize().into();
    }
    Ok(())
}

/// Compute the whole-file SHA-256 of `path` using a single bounded streaming
/// buffer reserved against the R16 memory budget.
fn hash_whole_file_streaming(path: &Path, policy: &BudgetPolicy) -> Result<[u8; 32], ScanError> {
    let preferred = memory_budget::delivery_chunk_bytes(policy, STANDARD_IO_CHUNK);
    let (_lease, _, chunk_bytes) =
        reserve_io_buffers("copy_repair.whole_hash", policy, 1, preferred)
            .map_err(ScanError::Budget)?;
    let mut file = File::open(path).map_err(ScanError::Io)?;
    let mut buf = fallible_zero_vec(chunk_bytes, "copy repair whole-file hash buffer")
        .map_err(ScanError::Budget)?;
    let mut hasher = Sha256::new();
    loop {
        let read = file.read(&mut buf).map_err(ScanError::Io)?;
        if read == 0 {
            break;
        }
        hasher.update(&buf[..read]);
    }
    Ok(hasher.finalize().into())
}

/// Scan the block hashes of one file across up to `workers` CPU threads,
/// keeping all resident allocations within the active R16 memory budget.
fn scan_file_parallel(
    path: &Path,
    block_size: u64,
    workers: usize,
    need_whole_hash: bool,
    policy: &BudgetPolicy,
) -> Result<FileScan, ScanError> {
    let block_size = block_size.max(1);
    let meta = fs::metadata(path).map_err(ScanError::Io)?;
    if !meta.is_file() {
        return Err(ScanError::Io(std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            "path is not a regular file",
        )));
    }
    // Verify readability before reserving budget entries.
    let _probe = File::open(path).map_err(ScanError::Io)?;
    drop(_probe);

    let size = meta.len();
    if size == 0 {
        return Ok(FileScan {
            hashes: Vec::new(),
            whole: need_whole_hash.then(|| sha256(&[])),
            size: 0,
            _lease: BudgetLease::empty(),
            workers_used: 0,
        });
    }

    let num_blocks_u64 = size.div_ceil(block_size);
    let num_blocks = usize::try_from(num_blocks_u64)
        .map_err(|_| ScanError::Budget("file block count overflows addressable memory".into()))?;
    let hashes_bytes = num_blocks_u64
        .checked_mul(32)
        .ok_or_else(|| ScanError::Budget("block hash table size overflow".into()))?;
    let hashes_lease =
        BudgetLease::reserve("copy_repair.hashes", hashes_bytes, policy.mode.is_yolo())
            .map_err(ScanError::Budget)?;

    let mut hashes: Vec<[u8; 32]> = Vec::new();
    hashes
        .try_reserve_exact(num_blocks)
        .map_err(|_| ScanError::Budget(format!("cannot allocate {hashes_bytes} bytes for block hashes")))?;
    hashes.resize(num_blocks, [0u8; 32]);

    let requested_workers = workers.max(1).min(num_blocks);
    let delivery = memory_budget::delivery_chunk_bytes(policy, STANDARD_IO_CHUNK);
    let max_blocks_per_worker = num_blocks.div_ceil(requested_workers) as u64;
    let max_bytes_per_worker = max_blocks_per_worker
        .saturating_mul(block_size)
        .min(size)
        .max(MIN_IO_CHUNK as u64);
    let preferred_chunk = delivery
        .min(usize::try_from(max_bytes_per_worker).unwrap_or(delivery))
        .max(MIN_IO_CHUNK);

    let (io_lease, effective_workers, chunk_bytes) = reserve_io_buffers(
        "copy_repair.scan_buffers",
        policy,
        requested_workers,
        preferred_chunk,
    )
    .map_err(ScanError::Budget)?;

    let whole = if effective_workers <= 1 {
        let mut whole_hasher = need_whole_hash.then(Sha256::new);
        hash_block_range(
            path,
            size,
            block_size,
            0,
            &mut hashes,
            chunk_bytes,
            whole_hasher.as_mut(),
        )?;
        drop(io_lease);
        whole_hasher.map(|h| h.finalize().into())
    } else {
        let base = num_blocks / effective_workers;
        let extra = num_blocks % effective_workers;
        let mut rest = hashes.as_mut_slice();
        let mut start_block = 0usize;
        let mut slices = Vec::with_capacity(effective_workers);
        for worker_idx in 0..effective_workers {
            let count = base + usize::from(worker_idx < extra);
            let (head, tail) = rest.split_at_mut(count);
            slices.push((start_block, head));
            start_block += count;
            rest = tail;
        }

        let first_error: Mutex<Option<ScanError>> = Mutex::new(None);
        thread::scope(|scope| {
            for (range_start, slice) in slices {
                let err_cell = &first_error;
                scope.spawn(move || {
                    if let Err(err) = hash_block_range(
                        path,
                        size,
                        block_size,
                        range_start,
                        slice,
                        chunk_bytes,
                        None,
                    ) {
                        let mut slot = err_cell.lock().unwrap_or_else(|e| e.into_inner());
                        if slot.is_none() {
                            *slot = Some(err);
                        }
                    }
                });
            }
        });
        drop(io_lease);
        if let Some(err) = first_error
            .into_inner()
            .unwrap_or_else(|e| e.into_inner())
        {
            return Err(err);
        }
        if need_whole_hash {
            Some(hash_whole_file_streaming(path, policy)?)
        } else {
            None
        }
    };

    Ok(FileScan {
        hashes,
        whole,
        size,
        _lease: hashes_lease,
        workers_used: effective_workers,
    })
}

/// The sidecar checksum of one file: `<file>.sha256` holding the hex digest,
/// optionally in `sha256sum` form (`HASH  name`).
fn read_sidecar(path: &Path) -> Option<[u8; 32]> {
    let sidecar = PathBuf::from(format!("{}.sha256", path.display()));
    let text = fs::read_to_string(sidecar).ok()?;
    let digits: String = text
        .trim()
        .chars()
        .filter(|c| c.is_ascii_hexdigit())
        .take(64)
        .collect();
    if digits.len() == 64 {
        hex_to_digest(&digits)
    } else {
        None
    }
}

/// Partition `total_workers` across `item_count` concurrent tasks so a single
/// donor uses all `total_workers` for block-parallel scanning while multiple
/// donors share the CPU budget without oversubscription.
fn block_workers_for_task(item_count: usize, total_workers: usize, task_index: usize) -> usize {
    let total_workers = total_workers.max(1);
    if item_count <= 1 {
        total_workers
    } else if item_count >= total_workers {
        1
    } else {
        total_workers / item_count + usize::from(task_index < total_workers % item_count)
    }
}

/// Hash the named files in parallel, keeping the caller's order. A single
/// file uses block-parallel scanning across all resolved workers; multiple
/// files share the worker budget without oversubscription.
fn parallel_scan_files(
    paths: &[PathBuf],
    need_whole_hashes: &[bool],
    block_size: u64,
    workers: usize,
    budget_config: BudgetConfig,
    policy: &BudgetPolicy,
) -> R<Vec<Option<FileScan>>> {
    if paths.is_empty() {
        return Ok(Vec::new());
    }
    if paths.len() == 1 {
        return match scan_file_parallel(
            &paths[0],
            block_size,
            workers,
            need_whole_hashes.first().copied().unwrap_or(false),
            policy,
        ) {
            Ok(scan) => Ok(vec![Some(scan)]),
            Err(ScanError::Io(_)) => Ok(vec![None]),
            Err(ScanError::Budget(err)) => Err(err),
        };
    }

    let outer_workers = workers.max(1).min(paths.len());
    let slots: Vec<Mutex<Option<Option<FileScan>>>> =
        (0..paths.len()).map(|_| Mutex::new(None)).collect();
    let budget_error: Mutex<Option<String>> = Mutex::new(None);

    if paths.len() < workers.max(1) {
        thread::scope(|scope| {
            for index in 0..paths.len() {
                let inner_workers = block_workers_for_task(paths.len(), workers, index);
                let path = &paths[index];
                let need_whole = need_whole_hashes.get(index).copied().unwrap_or(false);
                let slot = &slots[index];
                let err_cell = &budget_error;
                scope.spawn(move || {
                    let _guard = memory_budget::enter_local_config(budget_config);
                    match scan_file_parallel(path, block_size, inner_workers, need_whole, policy) {
                        Ok(scan) => *slot.lock().unwrap_or_else(|e| e.into_inner()) = Some(Some(scan)),
                        Err(ScanError::Io(_)) => {
                            *slot.lock().unwrap_or_else(|e| e.into_inner()) = Some(None)
                        }
                        Err(ScanError::Budget(err)) => {
                            let mut e = err_cell.lock().unwrap_or_else(|e| e.into_inner());
                            if e.is_none() {
                                *e = Some(err);
                            }
                        }
                    }
                });
            }
        });
    } else {
        let next = AtomicUsize::new(0);
        thread::scope(|scope| {
            for _ in 0..outer_workers {
                let next_ref = &next;
                let slots_ref = &slots;
                let err_cell = &budget_error;
                scope.spawn(move || {
                    let _guard = memory_budget::enter_local_config(budget_config);
                    loop {
                        if err_cell.lock().unwrap_or_else(|e| e.into_inner()).is_some() {
                            break;
                        }
                        let index = next_ref.fetch_add(1, Ordering::SeqCst);
                        if index >= paths.len() {
                            break;
                        }
                        let need_whole = need_whole_hashes.get(index).copied().unwrap_or(false);
                        match scan_file_parallel(&paths[index], block_size, 1, need_whole, policy) {
                            Ok(scan) => {
                                *slots_ref[index].lock().unwrap_or_else(|e| e.into_inner()) =
                                    Some(Some(scan))
                            }
                            Err(ScanError::Io(_)) => {
                                *slots_ref[index].lock().unwrap_or_else(|e| e.into_inner()) =
                                    Some(None)
                            }
                            Err(ScanError::Budget(err)) => {
                                let mut e = err_cell.lock().unwrap_or_else(|e| e.into_inner());
                                if e.is_none() {
                                    *e = Some(err);
                                }
                                break;
                            }
                        }
                    }
                });
            }
        });
    }

    if let Some(err) = budget_error
        .into_inner()
        .unwrap_or_else(|e| e.into_inner())
    {
        return Err(err);
    }

    Ok(slots
        .into_iter()
        .map(|slot| {
            slot.into_inner()
                .unwrap_or_else(|poisoned| poisoned.into_inner())
                .flatten()
        })
        .collect())
}

/// How one copy's region was proven to carry the source content.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Proof {
    /// The copy's whole file matches its `.sha256` sidecar.
    Sidecar,
    /// At least two same-content copies agree on this region.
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
    scanned: Option<FileScan>,
    sidecar: Option<[u8; 32]>,
    source_hashes: &[[u8; 32]],
    min_match_percent: u64,
) -> (Candidate, BudgetLease) {
    let mut candidate = Candidate {
        path,
        resolved,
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
    let Some(FileScan {
        hashes,
        whole,
        size,
        _lease: lease,
        ..
    }) = scanned
    else {
        candidate.reason = if is_dir {
            "the candidate copy is a folder; name the file inside it".into()
        } else if candidate.path.exists() {
            "the candidate copy cannot be read".into()
        } else {
            "the candidate copy does not exist".into()
        };
        return (candidate, BudgetLease::empty());
    };
    candidate.exists = true;
    candidate.size = size;
    candidate.hashes = hashes;
    candidate.sidecar = match (sidecar, whole) {
        (Some(expected), Some(actual)) => expected == actual,
        _ => false,
    };
    let overlap = source_hashes.len().min(candidate.hashes.len());
    candidate.covered_blocks = overlap;
    if overlap == 0 {
        candidate.reason = if candidate.hashes.is_empty() {
            "the candidate copy is empty".into()
        } else {
            "the candidate copy does not overlap the source".into()
        };
        return (candidate, lease);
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
    (candidate, lease)
}

/// Scan one candidate path, resolving a folder candidate to the file it is
/// named after and honouring its `.sha256` sidecar.
fn scan_candidate(
    path: &Path,
    source_file_name: Option<&str>,
    source_hashes: &[[u8; 32]],
    block_size: u64,
    min_match_percent: u64,
    workers: usize,
    policy: &BudgetPolicy,
) -> R<(Candidate, BudgetLease)> {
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
    let sidecar = if scan_path.is_file() {
        read_sidecar(&scan_path)
    } else {
        None
    };
    let scanned = match scan_file_parallel(&scan_path, block_size, workers, sidecar.is_some(), policy)
    {
        Ok(scan) => Some(scan),
        Err(ScanError::Io(_)) => None,
        Err(ScanError::Budget(err)) => return Err(err),
    };
    Ok(judge_scan(
        path.to_path_buf(),
        resolved,
        is_dir,
        scanned,
        sidecar,
        source_hashes,
        min_match_percent,
    ))
}

/// Scan the candidate copies of one file source in parallel. A single donor
/// runs a block-parallel scan across all `workers`; multiple donors share the
/// worker budget without oversubscription.
fn scan_candidates(
    copies: &[PathBuf],
    source_file_name: Option<&str>,
    source_hashes: &[[u8; 32]],
    block_size: u64,
    min_match_percent: u64,
    workers: usize,
    budget_config: BudgetConfig,
    policy: &BudgetPolicy,
) -> R<(Vec<Candidate>, Vec<BudgetLease>)> {
    if copies.is_empty() {
        return Ok((Vec::new(), Vec::new()));
    }
    if copies.len() == 1 {
        let (candidate, lease) = scan_candidate(
            &copies[0],
            source_file_name,
            source_hashes,
            block_size,
            min_match_percent,
            workers,
            policy,
        )?;
        return Ok((vec![candidate], vec![lease]));
    }

    let slots: Vec<Mutex<Option<(Candidate, BudgetLease)>>> =
        (0..copies.len()).map(|_| Mutex::new(None)).collect();
    let budget_error: Mutex<Option<String>> = Mutex::new(None);

    if copies.len() < workers.max(1) {
        thread::scope(|scope| {
            for index in 0..copies.len() {
                let inner_workers = block_workers_for_task(copies.len(), workers, index);
                let copy = &copies[index];
                let slot = &slots[index];
                let err_cell = &budget_error;
                scope.spawn(move || {
                    let _guard = memory_budget::enter_local_config(budget_config);
                    match scan_candidate(
                        copy,
                        source_file_name,
                        source_hashes,
                        block_size,
                        min_match_percent,
                        inner_workers,
                        policy,
                    ) {
                        Ok(result) => {
                            *slot.lock().unwrap_or_else(|e| e.into_inner()) = Some(result);
                        }
                        Err(err) => {
                            let mut e = err_cell.lock().unwrap_or_else(|e| e.into_inner());
                            if e.is_none() {
                                *e = Some(err);
                            }
                        }
                    }
                });
            }
        });
    } else {
        let next = AtomicUsize::new(0);
        thread::scope(|scope| {
            for _ in 0..workers.max(1).min(copies.len()) {
                let next_ref = &next;
                let slots_ref = &slots;
                let err_cell = &budget_error;
                scope.spawn(move || {
                    let _guard = memory_budget::enter_local_config(budget_config);
                    loop {
                        if err_cell.lock().unwrap_or_else(|e| e.into_inner()).is_some() {
                            break;
                        }
                        let index = next_ref.fetch_add(1, Ordering::SeqCst);
                        if index >= copies.len() {
                            break;
                        }
                        match scan_candidate(
                            &copies[index],
                            source_file_name,
                            source_hashes,
                            block_size,
                            min_match_percent,
                            1,
                            policy,
                        ) {
                            Ok(result) => {
                                *slots_ref[index].lock().unwrap_or_else(|e| e.into_inner()) =
                                    Some(result);
                            }
                            Err(err) => {
                                let mut e = err_cell.lock().unwrap_or_else(|e| e.into_inner());
                                if e.is_none() {
                                    *e = Some(err);
                                }
                                break;
                            }
                        }
                    }
                });
            }
        });
    }

    if let Some(err) = budget_error
        .into_inner()
        .unwrap_or_else(|e| e.into_inner())
    {
        return Err(err);
    }

    let mut candidates = Vec::with_capacity(copies.len());
    let mut leases = Vec::with_capacity(copies.len());
    for slot in slots {
        let (candidate, lease) = slot
            .into_inner()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .expect("candidate scan slot populated");
        candidates.push(candidate);
        leases.push(lease);
    }
    Ok((candidates, leases))
}

/// The state of one source region after comparison.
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

/// The verdict for one source region.
#[derive(Clone, Debug)]
pub struct Verdict {
    pub state: BlockState,
    pub from: Option<PathBuf>,
    pub proof: Option<Proof>,
    pub reason: String,
}

/// Where the bytes for one planned block come from during streaming output
/// or streaming media inspection.
#[derive(Clone, Debug)]
enum BlockSource {
    Source,
    Donor { path: PathBuf, donor_bytes: u64 },
}

/// The plan for one file: every region's verdict and the counts, with the
/// scanned copies alongside.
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

/// Classify every source region against the same-content copies without
/// holding whole media files in memory. The donor for each region is chosen
/// by proof strength, then by the user's copy order, so the result is
/// deterministic.
fn plan_verdicts(
    source_len: u64,
    source_hashes: &[[u8; 32]],
    candidates: &[Candidate],
    block_size: u64,
) -> (Vec<Verdict>, Vec<BlockSource>, u64) {
    let block_size = block_size.max(1);
    let mut verdicts = Vec::with_capacity(source_hashes.len());
    let mut sources = Vec::with_capacity(source_hashes.len());
    let mut bytes_recovered = 0u64;
    for (index, source_hash) in source_hashes.iter().enumerate() {
        let offset = (index as u64).saturating_mul(block_size);
        let block_len = block_size.min(source_len.saturating_sub(offset));
        let covering: Vec<(usize, &Candidate)> = candidates
            .iter()
            .enumerate()
            .filter(|(_, candidate)| {
                candidate.exists
                    && candidate.same_content
                    && offset < candidate.size
                    && index < candidate.hashes.len()
            })
            .collect();
        if covering.is_empty() {
            verdicts.push(Verdict {
                state: BlockState::Unrecoverable,
                from: None,
                proof: None,
                reason: "no matching copy covers this region; the original bytes are kept".into(),
            });
            sources.push(BlockSource::Source);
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
                reason: format!("matches the candidate copy {}", candidate.path.display()),
            });
            sources.push(BlockSource::Source);
            continue;
        }
        // The source region disagrees with every covering copy. Choose the
        // donor by proof: a sidecar-checked copy always, then a consensus
        // between two or more copies, then a lone same-content copy. Ties
        // break by the user's copy order, so the choice is deterministic.
        let mut best: Option<(u8, usize, &Candidate, Proof)> = None;
        let mut groups: BTreeMap<[u8; 32], Vec<(usize, &Candidate)>> = BTreeMap::new();
        for (order, candidate) in covering.iter().filter(|(_, c)| c.hashes[index] != *source_hash) {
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
                reason: "the candidate copies disagree and none carries a proven value here"
                    .into(),
            });
            sources.push(BlockSource::Source);
            continue;
        };
        let donor_path = donor.resolved.clone().unwrap_or_else(|| donor.path.clone());
        let donor_avail = block_len.min(donor.size.saturating_sub(offset));
        bytes_recovered = bytes_recovered.saturating_add(donor_avail);
        let mut reason = format!("restored from the candidate copy {}", donor.path.display());
        if donor_avail < block_len {
            reason.push_str(" (the copy is truncated here)");
        }
        verdicts.push(Verdict {
            state: BlockState::Repaired,
            from: Some(donor.path.clone()),
            proof: Some(proof),
            reason,
        });
        sources.push(BlockSource::Donor {
            path: donor_path,
            donor_bytes: donor_avail,
        });
    }
    (verdicts, sources, bytes_recovered)
}

/// Stream a bounded byte range `[offset, offset + len)` from `file` into
/// `sink`, reusing `buf`.
fn stream_file_slice(
    file: &mut File,
    pos: &mut u64,
    offset: u64,
    mut len: u64,
    buf: &mut [u8],
    sink: &mut impl FnMut(&[u8]) -> R<bool>,
) -> R<bool> {
    if len == 0 {
        return Ok(true);
    }
    if *pos != offset {
        file.seek(SeekFrom::Start(offset))
            .map_err(|error| format!("cannot seek media file: {error}"))?;
        *pos = offset;
    }
    while len > 0 {
        let want = len.min(buf.len() as u64) as usize;
        let read = file
            .read(&mut buf[..want])
            .map_err(|error| format!("cannot read media file: {error}"))?;
        if read == 0 {
            return Err("unexpected end of file while reading media bytes".into());
        }
        *pos += read as u64;
        len -= read as u64;
        if !sink(&buf[..read])? {
            return Ok(false);
        }
    }
    Ok(true)
}

/// Stream the planned repaired bytes of one file in bounded chunks without
/// ever materializing the whole source or repaired file in memory.
///
/// `sink` returns `Ok(true)` to continue streaming or `Ok(false)` to stop early.
fn stream_planned_bytes(
    source_path: &Path,
    source_len: u64,
    plan_sources: &[BlockSource],
    block_size: u64,
    chunk_bytes: usize,
    mut sink: impl FnMut(&[u8]) -> R<bool>,
) -> R<()> {
    if source_len == 0 {
        return Ok(());
    }
    let block_size = block_size.max(1);
    let mut source_file = File::open(source_path).map_err(|error| {
        format!(
            "The source cannot be read: {} ({error})",
            source_path.display()
        )
    })?;
    let mut source_pos = 0u64;
    let mut cached_donor: Option<(PathBuf, File, u64)> = None;
    let mut buf = fallible_zero_vec(chunk_bytes.max(MIN_IO_CHUNK), "copy repair stream buffer")?;

    for (index, block_source) in plan_sources.iter().enumerate() {
        let offset = (index as u64).saturating_mul(block_size);
        let block_len = block_size.min(source_len.saturating_sub(offset));
        if block_len == 0 {
            break;
        }
        match block_source {
            BlockSource::Source => {
                if !stream_file_slice(
                    &mut source_file,
                    &mut source_pos,
                    offset,
                    block_len,
                    &mut buf,
                    &mut sink,
                )? {
                    return Ok(());
                }
            }
            BlockSource::Donor { path, donor_bytes } => {
                let take_donor = (*donor_bytes).min(block_len);
                if take_donor > 0 {
                    let needs_open = cached_donor
                        .as_ref()
                        .map(|(open_path, _, _)| open_path != path)
                        .unwrap_or(true);
                    if needs_open {
                        let file = File::open(path).map_err(|error| {
                            format!(
                                "the candidate copy {} cannot be read: {error}",
                                path.display()
                            )
                        })?;
                        cached_donor = Some((path.clone(), file, 0));
                    }
                    let (_, donor_file, donor_pos) = cached_donor.as_mut().unwrap();
                    if !stream_file_slice(
                        donor_file,
                        donor_pos,
                        offset,
                        take_donor,
                        &mut buf,
                        &mut sink,
                    )? {
                        return Ok(());
                    }
                }
                let rem_source = block_len - take_donor;
                if rem_source > 0 {
                    if !stream_file_slice(
                        &mut source_file,
                        &mut source_pos,
                        offset + take_donor,
                        rem_source,
                        &mut buf,
                        &mut sink,
                    )? {
                        return Ok(());
                    }
                }
            }
        }
    }
    Ok(())
}

/// Stream-compare an existing `output` file against the planned repaired
/// stream without loading either file whole into memory.
fn output_matches_plan(
    output: &Path,
    source_path: &Path,
    source_len: u64,
    plan_sources: &[BlockSource],
    block_size: u64,
    policy: &BudgetPolicy,
) -> R<bool> {
    let Ok(meta) = fs::metadata(output) else {
        return Ok(false);
    };
    if !meta.is_file() || meta.len() != source_len {
        return Ok(false);
    }
    if source_len == 0 {
        return Ok(true);
    }
    let Ok(mut existing) = File::open(output) else {
        return Ok(false);
    };
    let preferred = memory_budget::delivery_chunk_bytes(policy, STANDARD_IO_CHUNK);
    let (_lease, _, chunk_bytes) =
        reserve_io_buffers("copy_repair.compare_buffers", policy, 2, preferred)?;
    let mut existing_buf = fallible_zero_vec(chunk_bytes, "copy repair comparison buffer")?;
    let mut identical = true;

    stream_planned_bytes(
        source_path,
        source_len,
        plan_sources,
        block_size,
        chunk_bytes,
        |planned| {
            let mut checked = 0usize;
            while checked < planned.len() {
                let want = (planned.len() - checked).min(existing_buf.len());
                let read = existing
                    .read(&mut existing_buf[..want])
                    .map_err(|error| format!("cannot compare existing output: {error}"))?;
                if read == 0 || existing_buf[..read] != planned[checked..checked + read] {
                    identical = false;
                    return Ok(false);
                }
                checked += read;
            }
            Ok(true)
        },
    )?;

    Ok(identical)
}

/// Check whether `output` needs writing and whether writing it is permitted
/// under `overwrite` and `in_place`. Returns `Ok(false)` when `output`
/// already holds the exact planned bytes.
fn check_write_target(
    output: &Path,
    source_path: &Path,
    source_len: u64,
    plan_sources: &[BlockSource],
    block_size: u64,
    overwrite: bool,
    in_place: bool,
    policy: &BudgetPolicy,
) -> R<bool> {
    if output.exists() {
        if output_matches_plan(output, source_path, source_len, plan_sources, block_size, policy)? {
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
    Ok(true)
}

/// Stream the planned repaired bytes into `<output>.part`, sync, and
/// atomically place it at `output`.
fn stream_write_planned(
    output: &Path,
    source_path: &Path,
    source_len: u64,
    plan_sources: &[BlockSource],
    block_size: u64,
    policy: &BudgetPolicy,
) -> R<()> {
    if let Some(parent) = output.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)
                .map_err(|error| format!("the output folder cannot be created: {error}"))?;
        }
    }
    let preferred = memory_budget::delivery_chunk_bytes(policy, STANDARD_IO_CHUNK);
    let (_lease, _, chunk_bytes) =
        reserve_io_buffers("copy_repair.write_buffer", policy, 1, preferred)?;

    let temporary = PathBuf::from(format!("{}.part", output.display()));
    let write_result = (|| -> R<()> {
        let mut file = File::create(&temporary)
            .map_err(|error| format!("the output cannot be written: {error}"))?;
        stream_planned_bytes(
            source_path,
            source_len,
            plan_sources,
            block_size,
            chunk_bytes,
            |slice| {
                file.write_all(slice)
                    .map_err(|error| format!("the output cannot be written: {error}"))?;
                Ok(true)
            },
        )?;
        file.sync_all()
            .map_err(|error| format!("the output cannot be flushed: {error}"))?;
        drop(file);
        fs::rename(&temporary, output)
            .map_err(|error| format!("the output cannot be placed: {error}"))?;
        Ok(())
    })();
    if write_result.is_err() {
        let _ = fs::remove_file(&temporary);
    }
    write_result
}

/// Write the repaired bytes beside the original, preserving it. Returns
/// `Ok(true)` iff bytes were actually written, or `Ok(false)` when `output`
/// already contains the exact repaired bytes.
fn write_repaired_file(
    output: &Path,
    source_path: &Path,
    source_len: u64,
    plan_sources: &[BlockSource],
    block_size: u64,
    overwrite: bool,
    in_place: bool,
    policy: &BudgetPolicy,
) -> R<bool> {
    if !check_write_target(
        output,
        source_path,
        source_len,
        plan_sources,
        block_size,
        overwrite,
        in_place,
        policy,
    )? {
        return Ok(false);
    }
    stream_write_planned(output, source_path, source_len, plan_sources, block_size, policy)?;
    Ok(true)
}

/// Merge consecutive verdicts with the same state, donor and proof into the
/// regions the preview and the report present.
fn merged_regions(source_len: u64, verdicts: &[Verdict], block_size: u64) -> Vec<Value> {
    let block = block_size.max(1);
    let region_length = |index: usize| -> u64 {
        let offset = (index as u64).saturating_mul(block);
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
            let start = (index as u64).saturating_mul(block);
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

/// The whole repair run: scan, judge, plan, optionally write, and report.
pub fn run(options: &Options) -> R<Value> {
    let budget_config = budget_config_for(options.resource_mode);
    let _budget_guard = memory_budget::enter_local_config(budget_config);
    let policy = memory_budget::shared_system_policy();

    let workers = options.resolve_workers();
    let block_size = options.block_size;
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
        run_folder(
            options,
            &output,
            workers,
            block_size,
            budget_config,
            &policy,
            &mut warnings,
        )?
    } else {
        run_file(
            options,
            &output,
            workers,
            block_size,
            budget_config,
            &policy,
            &mut warnings,
        )?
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
    block_size: u64,
    budget_config: BudgetConfig,
    policy: &BudgetPolicy,
    warnings: &mut Vec<String>,
) -> R<Value> {
    let source_scan = scan_file_parallel(&options.source, block_size, workers, false, policy)
        .map_err(|err| match err {
            ScanError::Io(error) => format!(
                "The source cannot be read: {} ({error})",
                options.source.display()
            ),
            ScanError::Budget(msg) => msg,
        })?;
    let source_len = source_scan.size;
    if source_scan.hashes.is_empty() {
        warnings.push("the source is empty; there is nothing to repair".into());
    }

    let (scanned, candidate_leases) = scan_candidates(
        &options.copies,
        options.source.file_name().and_then(|name| name.to_str()),
        &source_scan.hashes,
        block_size,
        options.min_match_percent,
        workers,
        budget_config,
        policy,
    )?;
    if scanned
        .iter()
        .any(|candidate| candidate.resolved.is_some())
    {
        warnings.push("a folder candidate was resolved to the file it is named after".into());
    }

    let (verdicts, plan_sources, bytes_recovered) =
        plan_verdicts(source_len, &source_scan.hashes, &scanned, block_size);
    let plan = FilePlan {
        size: source_len,
        verdicts,
        bytes_recovered,
        copies: scanned,
    };
    // Release block hash tables before streaming I/O and MPEG-2 inspection.
    drop(source_scan);
    drop(candidate_leases);

    let counts = plan.counts();
    let matched = plan.copies.iter().any(|candidate| candidate.same_content);

    let media_source = inspect_media_file(&options.source, &options.source, policy)?;
    if !matched && options.action == Action::Repair {
        return Err(format!(
            "no candidate copy carries the same source content as {}; nothing is written",
            options.source.display()
        ));
    }
    let (written, media) = if options.action == Action::Repair {
        let written = write_repaired_file(
            output,
            &options.source,
            source_len,
            &plan_sources,
            block_size,
            options.overwrite,
            output == &options.source,
            policy,
        )?;
        let mut media = inspect_media_file(output, output, policy)?;
        media["written"] = json!(written);
        (written, media)
    } else {
        let mut media = inspect_media_planned(
            output,
            &options.source,
            source_len,
            &plan_sources,
            block_size,
            policy,
        )?;
        media["written"] = json!(false);
        (false, media)
    };

    let mut report = json!({
        "written": written,
        "copies": plan.copies.iter().map(candidate_report).collect::<Vec<_>>(),
        "blocks": {
            "total": counts[0] + counts[1] + counts[2],
            "intact": counts[0],
            "repaired": counts[1],
            "unrecoverable": counts[2],
        },
        "bytes_recovered": plan.bytes_recovered,
        "regions": merged_regions(source_len, &plan.verdicts, block_size),
        "media": media,
        "media_source": media_source,
    });
    if !matched {
        report["note"] = json!(
            "no candidate copy carries the same source content; nothing can be matched, so nothing is written"
        );
    }
    Ok(report)
}

struct PlannedFolderFile {
    relative: PathBuf,
    source_path: PathBuf,
    source_len: u64,
    plan_sources: Vec<BlockSource>,
}

/// The disc-folder repair path: every file of the folder is planned first so
/// a folder repair that fixes nothing fails cleanly before writing anything.
fn run_folder(
    options: &Options,
    output: &Path,
    workers: usize,
    block_size: u64,
    budget_config: BudgetConfig,
    policy: &BudgetPolicy,
    warnings: &mut Vec<String>,
) -> R<Value> {
    let files = folder_files(&options.source)
        .map_err(|error| format!("The source folder cannot be listed: {error}"))?;
    if files.is_empty() {
        warnings.push("the source folder holds no files".into());
    }

    let mut file_reports = Vec::with_capacity(files.len());
    let mut planned_files = Vec::with_capacity(files.len());
    let mut totals = [0u64; 4];
    let mut bytes_recovered_total = 0u64;
    let mut files_repaired = 0u64;
    let mut any_same_content = false;

    for file in &files {
        let source_path = options.source.join(file);
        let source_scan = scan_file_parallel(&source_path, block_size, workers, false, policy)
            .map_err(|err| match err {
                ScanError::Io(error) => format!(
                    "The source file {} cannot be read: {error}",
                    source_path.display()
                ),
                ScanError::Budget(msg) => msg,
            })?;
        let source_len = source_scan.size;

        // Resolve this file's copies, then hash every resolved file in
        // parallel. A folder candidate supplies its same-named relative; a
        // file candidate supplies only the file it is named after.
        let mut resolved_paths = Vec::with_capacity(options.copies.len());
        let mut named_paths = Vec::with_capacity(options.copies.len());
        let mut to_scan = Vec::new();
        let mut need_whole = Vec::new();
        let mut sidecars = Vec::new();
        for candidate in &options.copies {
            named_paths.push(candidate.clone());
            let resolved = resolve_copy_file(file, candidate);
            if let Some(ref resolved_path) = resolved {
                let sidecar = read_sidecar(resolved_path);
                need_whole.push(sidecar.is_some());
                sidecars.push(sidecar);
                to_scan.push(resolved_path.clone());
            }
            resolved_paths.push(resolved);
        }

        let scans = parallel_scan_files(
            &to_scan,
            &need_whole,
            block_size,
            workers,
            budget_config,
            policy,
        )?;
        let mut scan_iter = scans.into_iter();
        let mut sidecar_iter = sidecars.into_iter();
        let mut candidates = Vec::with_capacity(named_paths.len());
        let mut candidate_leases = Vec::with_capacity(named_paths.len());
        for (named, resolved) in named_paths.iter().zip(&resolved_paths) {
            let (scanned, sidecar) = match resolved {
                Some(_) => (
                    scan_iter.next().flatten(),
                    sidecar_iter.next().flatten(),
                ),
                None => (None, None),
            };
            let (mut candidate, lease) = judge_scan(
                named.clone(),
                resolved.clone(),
                resolved.as_ref().is_some_and(|path| path.is_dir()),
                scanned,
                sidecar,
                &source_scan.hashes,
                options.min_match_percent,
            );
            if resolved.is_none() {
                candidate.reason = if named.is_dir() {
                    "the candidate folder does not hold this file".into()
                } else if named.is_file() {
                    "the candidate copy is named after a different file".into()
                } else {
                    "the candidate copy does not exist".into()
                };
            }
            if candidate.same_content {
                any_same_content = true;
            }
            candidates.push(candidate);
            candidate_leases.push(lease);
        }

        let (verdicts, plan_sources, bytes_recovered) =
            plan_verdicts(source_len, &source_scan.hashes, &candidates, block_size);
        let plan = FilePlan {
            size: source_len,
            verdicts,
            bytes_recovered,
            copies: candidates,
        };
        let block_count = source_scan.hashes.len() as u64;
        // Release this file's hash tables before advancing to the next file.
        drop(source_scan);
        drop(candidate_leases);

        let counts = plan.counts();
        totals[0] += counts[0];
        totals[1] += counts[1];
        totals[2] += counts[2];
        totals[3] += block_count;
        bytes_recovered_total = bytes_recovered_total.saturating_add(bytes_recovered);
        if counts[1] > 0 {
            files_repaired += 1;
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
            "regions": merged_regions(source_len, &plan.verdicts, block_size),
        }));

        planned_files.push(PlannedFolderFile {
            relative: file.clone(),
            source_path,
            source_len,
            plan_sources,
        });
    }

    let mut written_any = false;
    if options.action == Action::Repair {
        if files.is_empty() {
            return Err(format!(
                "the source folder {} holds no files; nothing is written",
                options.source.display()
            ));
        }
        if !any_same_content {
            return Err(format!(
                "no candidate copy carries the same source content as {}; nothing is written",
                options.source.display()
            ));
        }
        if totals[1] == 0 {
            if totals[2] > 0 {
                return Err(format!(
                    "no damaged region in {} can be repaired from the candidate copies; nothing is written",
                    options.source.display()
                ));
            }
            return Err(format!(
                "no damaged region in {} needed repair; nothing is written",
                options.source.display()
            ));
        }

        let in_place = output == &options.source;
        let mut to_write = Vec::with_capacity(planned_files.len());
        for planned in &planned_files {
            let target = output.join(&planned.relative);
            let needs_write = check_write_target(
                &target,
                &planned.source_path,
                planned.source_len,
                &planned.plan_sources,
                block_size,
                options.overwrite,
                in_place,
                policy,
            )?;
            if needs_write {
                to_write.push((target, planned));
            }
        }
        for (target, planned) in to_write {
            stream_write_planned(
                &target,
                &planned.source_path,
                planned.source_len,
                &planned.plan_sources,
                block_size,
                policy,
            )?;
            written_any = true;
        }
    }

    // Inspect the first MPEG-2 file of the folder, honestly naming it.
    let media = match files.iter().find(|file| is_mpeg2_path(file)) {
        Some(file) => {
            let source_file = options.source.join(file);
            let mut media = inspect_media_file(file, &source_file, policy)?;
            media["file"] = json!(file.to_string_lossy());
            if options.action == Action::Repair {
                let target = output.join(file);
                let repaired_media = inspect_media_file(&target, &target, policy)?;
                media["repaired_playable"] = json!(repaired_media["playable"]);
                media["repaired_frames"] = json!(repaired_media["frames"]);
            }
            media
        }
        None => json!({
            "kind": "byte-level",
            "playable": null,
            "note": "the folder holds no MPEG-2 file the built-in decoder can inspect",
        }),
    };

    let mut report = json!({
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
    });
    if !any_same_content {
        report["note"] = json!(
            "no candidate copy carries the same source content; nothing can be matched, so nothing is written"
        );
    }
    Ok(report)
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

fn is_mpeg2_path(path: &Path) -> bool {
    path.extension()
        .map(|extension| {
            matches!(
                extension.to_string_lossy().to_ascii_lowercase().as_str(),
                "mpg" | "mpeg" | "m2v" | "m2p" | "mpv" | "vob" | "evo"
            )
        })
        .unwrap_or(false)
}

struct Mpeg2Inspector {
    reader: Mpeg2Reader,
    lease: BudgetLease,
    yolo: bool,
    frames: usize,
    decode_error: Option<String>,
}

impl Mpeg2Inspector {
    fn new(yolo: bool) -> Self {
        Self {
            reader: Mpeg2Reader::resilient(),
            lease: BudgetLease::empty(),
            yolo,
            frames: 0,
            decode_error: None,
        }
    }

    fn push_chunk(&mut self, bytes: &[u8]) -> R<bool> {
        if self.decode_error.is_some() {
            return Ok(false);
        }
        let mut budget_error: Option<String> = None;
        let push_result = self.reader.try_push(bytes, |needed| {
            if let Err(err) = self
                .lease
                .resize("copy_repair.mpeg2_inspect", needed as u64, self.yolo)
            {
                budget_error = Some(err.clone());
                return Err(err);
            }
            Ok(())
        });
        if let Some(err) = budget_error {
            return Err(err);
        }
        if let Err(text) = push_result {
            self.decode_error = Some(text);
            return Ok(false);
        }
        loop {
            match self.reader.next_pictures() {
                Ok(batch) if !batch.is_empty() => self.frames += batch.len(),
                Ok(_) => break,
                Err(text) => {
                    self.decode_error = Some(text);
                    return Ok(false);
                }
            }
        }
        Ok(true)
    }

    fn finish(mut self) -> Value {
        if self.decode_error.is_none() {
            self.reader.finish();
            loop {
                match self.reader.next_pictures() {
                    Ok(batch) if !batch.is_empty() => self.frames += batch.len(),
                    Ok(_) => break,
                    Err(text) => {
                        self.decode_error = Some(text);
                        break;
                    }
                }
            }
        }
        let damage = self.reader.damage();
        let mut media = json!({
            "kind": "mpeg2",
            "playable": self.decode_error.is_none() && self.frames > 0 && !damage.any(),
            "frames": self.frames,
            "concealed_macroblocks": damage.concealed_macroblocks,
            "damaged_pictures": damage.damaged_pictures,
            "inserted_pictures": damage.inserted_pictures,
            "skipped_packets": damage.skipped_packets,
            "resynced_packets": damage.resynced_packets,
        });
        if let Some(error) = self.decode_error {
            media["error"] = json!(error);
        }
        media
    }
}

fn non_mpeg2_report() -> Value {
    json!({
        "kind": "byte-level",
        "playable": null,
        "note": "the built-in decoder covers MPEG-2 video; this file is checked at the sector level only",
    })
}

/// Inspect one media file on disk by streaming bounded chunks through the
/// built-in resilient MPEG-2 decoder.
fn inspect_media_file(ext_path: &Path, file_path: &Path, policy: &BudgetPolicy) -> R<Value> {
    if !is_mpeg2_path(ext_path) {
        return Ok(non_mpeg2_report());
    }
    let preferred = memory_budget::delivery_chunk_bytes(policy, STANDARD_IO_CHUNK);
    let (_lease, _, chunk_bytes) =
        reserve_io_buffers("copy_repair.inspect_buffer", policy, 1, preferred)?;
    let mut inspector = Mpeg2Inspector::new(policy.mode.is_yolo());
    if let Ok(mut file) = File::open(file_path) {
        let mut buf = fallible_zero_vec(chunk_bytes, "copy repair media inspection buffer")?;
        loop {
            let read = file
                .read(&mut buf)
                .map_err(|error| format!("cannot inspect media file: {error}"))?;
            if read == 0 {
                break;
            }
            if !inspector.push_chunk(&buf[..read])? {
                break;
            }
        }
    }
    Ok(inspector.finish())
}

/// Inspect the planned repaired stream during a preview by streaming bounded
/// chunks through the built-in resilient MPEG-2 decoder.
fn inspect_media_planned(
    ext_path: &Path,
    source_path: &Path,
    source_len: u64,
    plan_sources: &[BlockSource],
    block_size: u64,
    policy: &BudgetPolicy,
) -> R<Value> {
    if !is_mpeg2_path(ext_path) {
        return Ok(non_mpeg2_report());
    }
    let preferred = memory_budget::delivery_chunk_bytes(policy, STANDARD_IO_CHUNK);
    let (_lease, _, chunk_bytes) =
        reserve_io_buffers("copy_repair.inspect_buffer", policy, 1, preferred)?;
    let mut inspector = Mpeg2Inspector::new(policy.mode.is_yolo());
    stream_planned_bytes(
        source_path,
        source_len,
        plan_sources,
        block_size,
        chunk_bytes,
        |slice| inspector.push_chunk(slice),
    )?;
    Ok(inspector.finish())
}

/// The operation entry point: parse one request, run the repair, and answer
/// with the full report.
pub fn operation(request: &Value) -> R<Value> {
    let options = Options::parse(request)?;
    run(&options)
}

#[cfg(test)]
mod tests;
