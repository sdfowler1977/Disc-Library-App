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
    self, AccountedVec, BudgetConfig, BudgetLease, BudgetPolicy, ResourceMode, UNBOUNDED_CEILING,
};

pub type R<T> = Result<T, String>;

/// The registered operation name.
pub const OPERATION: &str = "copy_repair";

/// The default comparison and repair sector: one DVD/ISO 9660/UDF logical sector (2048 bytes).
pub const DEFAULT_BLOCK_SIZE: u64 = 2048;
/// One 512-byte storage sector: the smallest allowed comparison block.
pub const MIN_BLOCK_SIZE: u64 = 512;
/// Majority-agreement default (50%) for judging whether a candidate copy carries the same source.
pub const DEFAULT_MIN_MATCH_PERCENT: u64 = 50;

/// One 512-byte storage sector: minimum streaming I/O buffer size per worker.
const MIN_IO_CHUNK: usize = 512;
/// Preferred 1 MiB streaming buffer, scaled dynamically by `memory_budget::delivery_chunk_bytes`.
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

    /// The R16 worker count for this run: an explicit non-zero count is
    /// honoured verbatim without clamping to the host core count, and an
    /// unset count (zero) defaults from measured host parallelism
    /// (`std::thread::available_parallelism` via `memory_budget::host_cpu_cores`)
    /// according to the active resource mode.
    pub fn resolve_workers(&self) -> usize {
        if self.workers > 0 {
            return usize::try_from(self.workers).unwrap_or(usize::MAX).max(1);
        }
        let cores = memory_budget::host_cpu_cores();
        match self.resource_mode {
            // R16 Standard default (50% of measured capacity) and R4 multicore
            // baseline (at least 2 workers when >1 core is available, 1 on 1-core).
            ResourceMode::Standard => (cores / 2).max(2).min(cores),
            // R16 Performance default: scale toward measured usable host cores
            // while reserving one core for OS and UI responsiveness (at least 1).
            ResourceMode::Performance => cores.saturating_sub(1).max(1),
            // R16 YOLO default without an explicit count: all available host cores.
            ResourceMode::Yolo => cores,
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
        let first_error: Mutex<Option<ScanError>> = Mutex::new(None);
        thread::scope(|scope| {
            for worker_idx in 0..effective_workers {
                let count = base + usize::from(worker_idx < extra);
                let (slice, tail) = rest.split_at_mut(count);
                let range_start = start_block;
                start_block += count;
                rest = tail;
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
    let file = File::open(sidecar).ok()?;
    parse_sidecar_stream(file)
}

/// Parse the optional checksum with fixed storage while validating UTF-8 to
/// EOF, preserving the previous `read_to_string` behavior for invalid files.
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

/// The block table and its reservation travel together, including while a
/// scan waits in a worker slot. Drop the table before releasing the lease.
struct ScannedCandidate {
    candidate: Candidate,
    hash_lease: BudgetLease,
}

impl ScannedCandidate {
    fn discard_hashes(&mut self) {
        self.candidate.hashes = Vec::new();
        self.hash_lease.release();
    }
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
) -> ScannedCandidate {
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
        return ScannedCandidate {
            candidate,
            hash_lease: BudgetLease::empty(),
        };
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
        return ScannedCandidate {
            candidate,
            hash_lease: lease,
        };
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
    ScannedCandidate {
        candidate,
        hash_lease: lease,
    }
}

/// The file name to look up inside a donor, or the relative path for a
/// folder repair. Both paths use the same bounded worker and result storage.
#[derive(Clone, Copy)]
enum SourceName<'a> {
    File(Option<&'a str>),
    Relative(&'a Path),
}

fn candidate_path(path: &Path, member: Option<&Path>) -> R<PathBuf> {
    let bytes = path
        .as_os_str()
        .len()
        .checked_add(member.map_or(0, |p| p.as_os_str().len()))
        .and_then(|n| n.checked_add(usize::from(member.is_some())))
        .ok_or("candidate path size overflow")?;
    let mut result = PathBuf::new();
    result
        .try_reserve_exact(bytes)
        .map_err(|error| format!("cannot allocate candidate path: {error}"))?;
    result.push(path);
    if let Some(member) = member {
        result.push(member);
    }
    Ok(result)
}

fn scan_candidate(
    path: &Path,
    name: SourceName<'_>,
    source_hashes: &[[u8; 32]],
    block_size: u64,
    min_match_percent: u64,
    workers: usize,
    policy: &BudgetPolicy,
) -> R<ScannedCandidate> {
    let folder = path.is_dir();
    let resolved = match name {
        SourceName::File(Some(name)) if folder => {
            let inner = candidate_path(path, Some(Path::new(name)))?;
            inner.is_file().then_some(inner)
        }
        SourceName::File(_) => None,
        SourceName::Relative(file) if folder => {
            let inner = candidate_path(path, Some(file))?;
            inner.is_file().then_some(inner)
        }
        SourceName::Relative(file) if path.is_file() && path.file_name() == file.file_name() => {
            Some(candidate_path(path, None)?)
        }
        SourceName::Relative(_) => None,
    };
    let missing = matches!(name, SourceName::Relative(_)) && resolved.is_none();
    let scan_path = resolved.as_deref().unwrap_or(path);
    let sidecar = if !missing && scan_path.is_file() {
        read_sidecar(scan_path)
    } else {
        None
    };
    let scanned = if missing {
        None
    } else {
        match scan_file_parallel(scan_path, block_size, workers, sidecar.is_some(), policy) {
            Ok(scan) => Some(scan),
            Err(ScanError::Io(_)) => None,
            Err(ScanError::Budget(err)) => return Err(err),
        }
    };
    let mut result = judge_scan(
        candidate_path(path, None)?,
        resolved,
        folder && matches!(name, SourceName::File(_)),
        scanned,
        sidecar,
        source_hashes,
        min_match_percent,
    );
    if missing {
        result.candidate.reason = if folder {
            "the candidate folder does not hold this file".into()
        } else if path.is_file() {
            "the candidate copy is named after a different file".into()
        } else {
            "the candidate copy does not exist".into()
        };
    }
    Ok(result)
}

struct ScannedCopies {
    entries: AccountedVec<ScannedCandidate>,
    metadata: BudgetLease,
}

/// Keep the named and resolved paths and bounded agreement messages charged
/// independently of the block tables, which are released after classification.
fn scan_candidates(
    copies: &[PathBuf],
    name: SourceName<'_>,
    source_hashes: &[[u8; 32]],
    block_size: u64,
    min_match_percent: u64,
    workers: usize,
    budget_config: BudgetConfig,
    policy: &BudgetPolicy,
) -> R<ScannedCopies> {
    let yolo = policy.mode.is_yolo();
    let suffix = match name {
        SourceName::File(name) => name.map_or(0, str::len),
        SourceName::Relative(file) => file.as_os_str().len(),
    };
    let metadata = copies.iter().try_fold(0usize, |total, path| {
        let len = path.as_os_str().len();
        // The candidate can hold both its named and resolved path. The
        // longest agreement message contains two decimal block counts.
        total
            .checked_add(len)
            .and_then(|n| n.checked_add(len))
            .and_then(|n| n.checked_add(suffix))
            .and_then(|n| n.checked_add(1 + 256))
            .ok_or("candidate metadata size overflow")
    })?;
    let mut result = ScannedCopies {
        entries: AccountedVec::try_with_exact_capacity(
            copies.len(),
            "copy_repair.candidates",
            "candidate records",
            yolo,
        )?,
        metadata: BudgetLease::reserve("copy_repair.paths", metadata as u64, yolo)?,
    };
    let scan = |index: usize| {
        scan_candidate(
            &copies[index],
            name,
            source_hashes,
            block_size,
            min_match_percent,
            block_workers_for_task(copies.len(), workers, index),
            policy,
        )
    };
    if copies.len() <= 1 || workers <= 1 {
        for index in 0..copies.len() {
            result.entries.push(scan(index)?)?;
        }
        return Ok(result);
    }

    let mut slots = AccountedVec::try_with_exact_capacity(
        copies.len(),
        "copy_repair.scan_slots",
        "candidate scan slots",
        yolo,
    )?;
    for _ in copies {
        slots.push(Mutex::new(None))?;
    }
    let next = AtomicUsize::new(0);
    let error = Mutex::new(None);
    thread::scope(|scope| {
        for _ in 0..workers.min(copies.len()) {
            scope.spawn(|| {
                let _guard = memory_budget::enter_local_config(budget_config);
                loop {
                    if error.lock().unwrap_or_else(|e| e.into_inner()).is_some() {
                        break;
                    }
                    let index = next.fetch_add(1, Ordering::Relaxed);
                    let Some(slot) = slots.get(index) else { break };
                    match scan(index) {
                        Ok(copy) => *slot.lock().unwrap_or_else(|e| e.into_inner()) = Some(copy),
                        Err(err) => {
                            error
                                .lock()
                                .unwrap_or_else(|e| e.into_inner())
                                .get_or_insert(err);
                            break;
                        }
                    }
                }
            });
        }
    });
    if let Some(err) = error.into_inner().unwrap_or_else(|e| e.into_inner()) {
        return Err(err);
    }
    for slot in slots.iter_mut() {
        let copy = slot
            .get_mut()
            .unwrap_or_else(|e| e.into_inner())
            .take()
            .ok_or("candidate scan did not finish")?;
        result.entries.push(copy)?;
    }
    Ok(result)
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

/// One decision per contiguous region. Paths and explanations are expanded
/// only for the returned report. No block owns a copy of a donor path.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Decision {
    Intact(usize),
    Repaired(usize, Proof),
    Unrecoverable { disagreement: bool },
}

impl Decision {
    fn state(self) -> BlockState {
        match self {
            Self::Intact(_) => BlockState::Intact,
            Self::Repaired(..) => BlockState::Repaired,
            Self::Unrecoverable { .. } => BlockState::Unrecoverable,
        }
    }

    fn donor(self) -> Option<usize> {
        match self {
            Self::Intact(i) | Self::Repaired(i, _) => Some(i),
            Self::Unrecoverable { .. } => None,
        }
    }

    fn explanation(self, truncated: bool) -> (&'static str, &'static str) {
        match self {
            Self::Intact(_) => ("matches the candidate copy ", ""),
            Self::Repaired(..) => (
                "restored from the candidate copy ",
                if truncated {
                    " (the copy is truncated here)"
                } else {
                    ""
                },
            ),
            Self::Unrecoverable { disagreement: true } => (
                "the candidate copies disagree and none carries a proven value here",
                "",
            ),
            Self::Unrecoverable {
                disagreement: false,
            } => (
                "no matching copy covers this region; the original bytes are kept",
                "",
            ),
        }
    }

    fn proof(self) -> Option<Proof> {
        match self {
            Self::Repaired(_, proof) => Some(proof),
            _ => None,
        }
    }
}

struct Region {
    end: u64,
    decision: Decision,
}

struct RegionPlan {
    size: u64,
    counts: [u64; 3],
    bytes_recovered: u64,
    regions: AccountedVec<Region>,
    copies: ScannedCopies,
}

impl RegionPlan {
    fn copy(&self, i: usize) -> &Candidate {
        &self.copies.entries[i].candidate
    }

    fn matched(&self) -> bool {
        self.copies.entries.iter().any(|c| c.candidate.same_content)
    }
}

/// Reuse one candidate-index buffer across all blocks. In-place sorting
/// groups equal hashes without a new map or group vectors on each mismatch.
fn decide_block(
    index: usize,
    offset: u64,
    source_hash: &[u8; 32],
    copies: &[ScannedCandidate],
    order: &mut [usize],
) -> Decision {
    let mut count = 0;
    let mut verified = None;
    for (i, copy) in copies.iter().enumerate() {
        let c = &copy.candidate;
        if !c.same_content || offset >= c.size || index >= c.hashes.len() {
            continue;
        }
        if c.hashes[index] == *source_hash {
            return Decision::Intact(i);
        }
        if c.sidecar && verified.is_none() {
            verified = Some(i);
        }
        order[count] = i;
        count += 1;
    }
    if let Some(i) = verified {
        return Decision::Repaired(i, Proof::Sidecar);
    }
    match &mut order[..count] {
        [] => Decision::Unrecoverable {
            disagreement: false,
        },
        [i] => Decision::Repaired(*i, Proof::Single),
        group => {
            let hash = |i: usize| copies[i].candidate.hashes[index];
            group.sort_unstable_by_key(|&i| hash(i));
            // Minimize over all members of tied groups, preserving the
            // original copy order even when the sort permutes equal hashes.
            group
                .windows(2)
                .filter(|pair| hash(pair[0]) == hash(pair[1]))
                .map(|pair| pair[0].min(pair[1]))
                .min()
                .map(|i| Decision::Repaired(i, Proof::Consensus))
                .unwrap_or(Decision::Unrecoverable { disagreement: true })
        }
    }
}

/// Classify blocks while all scan tables are still charged. The resulting
/// region storage remains leased throughout comparison, preview and writing.
fn plan_verdicts(
    source: FileScan,
    mut copies: ScannedCopies,
    block_size: u64,
    policy: &BudgetPolicy,
) -> R<RegionPlan> {
    let block_size = block_size.max(1);
    let yolo = policy.mode.is_yolo();
    let mut order = AccountedVec::try_with_exact_capacity(
        copies.entries.len(),
        "copy_repair.groups",
        "candidate order",
        yolo,
    )?;
    order.resize_filled(copies.entries.len(), 0, "candidate order")?;
    let mut regions: AccountedVec<Region> = AccountedVec::new("copy_repair.regions", yolo);
    let mut counts = [0; 3];
    let mut bytes_recovered = 0;
    for (index, hash) in source.hashes.iter().enumerate() {
        let offset = index as u64 * block_size;
        let end = offset.saturating_add(block_size).min(source.size);
        let decision = decide_block(index, offset, hash, &copies.entries, &mut order);
        counts[decision.state() as usize] += 1;
        if let Decision::Repaired(i, _) = decision {
            bytes_recovered += end.min(copies.entries[i].candidate.size) - offset;
        }
        if let Some(last) = regions.last_mut() {
            if last.decision == decision
                || (last.decision.state() == BlockState::Unrecoverable
                    && decision.state() == BlockState::Unrecoverable)
            {
                last.end = end;
                continue;
            }
        }
        regions.push(Region { end, decision })?;
    }
    let mut retained = 0usize;
    for copy in copies.entries.iter_mut() {
        copy.discard_hashes();
        let c = &copy.candidate;
        retained = retained
            .checked_add(c.path.capacity())
            .and_then(|n| n.checked_add(c.resolved.as_ref().map_or(0, PathBuf::capacity)))
            .and_then(|n| n.checked_add(c.reason.capacity()))
            .ok_or("candidate metadata size overflow")?;
    }
    copies
        .metadata
        .resize("copy_repair.paths", retained as u64, yolo)?;
    Ok(RegionPlan {
        size: source.size,
        counts,
        bytes_recovered,
        regions,
        copies,
    })
}

/// Only changed byte ranges are needed after reporting. Borrow the original
/// path components so a folder can retain all its write decisions in one
/// charged buffer without keeping scan records or duplicating paths.
struct Replacement<'a> {
    start: u64,
    end: u64,
    donor: &'a Path,
    member: Option<&'a Path>,
}

struct StreamPlan<'a> {
    size: u64,
    replacements: &'a [Replacement<'a>],
}

impl RegionPlan {
    fn append_replacements<'a>(
        &self,
        options: &'a Options,
        file: &'a Path,
        replacements: &mut AccountedVec<Replacement<'a>>,
    ) -> R<std::ops::Range<usize>> {
        let first = replacements.len();
        let mut start = 0;
        for region in self.regions.iter() {
            if let Decision::Repaired(i, _) = region.decision {
                let copy = self.copy(i);
                let donor = options.copies[i].as_path();
                let nested = copy.resolved.as_deref().is_some_and(|path| path != donor);
                replacements.push(Replacement {
                    start,
                    end: region.end.min(copy.size),
                    donor,
                    member: nested.then_some(file),
                })?;
            }
            start = region.end;
        }
        Ok(first..replacements.len())
    }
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
    plan: &StreamPlan<'_>,
    chunk_bytes: usize,
    mut sink: impl FnMut(&[u8]) -> R<bool>,
) -> R<()> {
    if plan.size == 0 {
        return Ok(());
    }
    let mut source_file = File::open(source_path).map_err(|error| {
        format!(
            "The source cannot be read: {} ({error})",
            source_path.display()
        )
    })?;
    let mut source_pos = 0u64;
    let mut cached_donor: Option<(&Path, File, u64)> = None;
    let mut buf = fallible_zero_vec(chunk_bytes, "copy repair stream buffer")?;
    let mut offset = 0;
    for replacement in plan.replacements {
        if !stream_file_slice(
            &mut source_file,
            &mut source_pos,
            offset,
            replacement.start - offset,
            &mut buf,
            &mut sink,
        )? {
            return Ok(());
        }
        if cached_donor
            .as_ref()
            .is_none_or(|(path, _, _)| *path != replacement.donor)
        {
            let resolved = replacement
                .member
                .map(|name| candidate_path(replacement.donor, Some(name)))
                .transpose()?;
            let path = resolved.as_deref().unwrap_or(replacement.donor);
            let file = File::open(path).map_err(|error| {
                format!(
                    "the candidate copy {} cannot be read: {error}",
                    path.display()
                )
            })?;
            cached_donor = Some((replacement.donor, file, 0));
        }
        let (_, file, pos) = cached_donor.as_mut().unwrap();
        if !stream_file_slice(
            file,
            pos,
            replacement.start,
            replacement.end - replacement.start,
            &mut buf,
            &mut sink,
        )? {
            return Ok(());
        }
        offset = replacement.end;
    }
    // A truncated donor ends before its block does. All gaps and the final
    // suffix still come from the original.
    stream_file_slice(
        &mut source_file,
        &mut source_pos,
        offset,
        plan.size - offset,
        &mut buf,
        &mut sink,
    )?;
    Ok(())
}

/// Stream-compare an existing `output` file against the planned repaired
/// stream without loading either file whole into memory.
fn output_matches_plan(
    output: &Path,
    source_path: &Path,
    plan: &StreamPlan<'_>,
    policy: &BudgetPolicy,
) -> R<bool> {
    let Ok(meta) = fs::metadata(output) else {
        return Ok(false);
    };
    if !meta.is_file() || meta.len() != plan.size {
        return Ok(false);
    }
    if plan.size == 0 {
        return Ok(true);
    }
    let Ok(mut existing) = File::open(output) else {
        return Ok(false);
    };
    let preferred = memory_budget::delivery_chunk_bytes(policy, STANDARD_IO_CHUNK);
    // Both buffers are live even if only one worker fits the remaining budget.
    let (_lease, _, bytes) = reserve_io_buffers(
        "copy_repair.compare_buffers",
        policy,
        1,
        preferred.saturating_mul(2),
    )?;
    let chunk_bytes = bytes / 2;
    let mut existing_buf = fallible_zero_vec(chunk_bytes, "copy repair comparison buffer")?;
    let mut identical = true;

    stream_planned_bytes(source_path, plan, chunk_bytes, |planned| {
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
    })?;

    Ok(identical)
}

/// Check whether `output` needs writing and whether writing it is permitted
/// under `overwrite` and `in_place`. Returns `Ok(false)` when `output`
/// already holds the exact planned bytes.
fn check_write_target(
    output: &Path,
    source_path: &Path,
    plan: &StreamPlan<'_>,
    overwrite: bool,
    in_place: bool,
    policy: &BudgetPolicy,
) -> R<bool> {
    if output.exists() {
        if output_matches_plan(output, source_path, plan, policy)? {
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
    plan: &StreamPlan<'_>,
    policy: &BudgetPolicy,
) -> R<()> {
    let preferred = memory_budget::delivery_chunk_bytes(policy, STANDARD_IO_CHUNK);
    let (_lease, _, chunk_bytes) =
        reserve_io_buffers("copy_repair.write_buffer", policy, 1, preferred)?;
    if let Some(parent) = output.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)
                .map_err(|error| format!("the output folder cannot be created: {error}"))?;
        }
    }

    let temporary = PathBuf::from(format!("{}.part", output.display()));
    let write_result = (|| -> R<()> {
        let mut file = File::create(&temporary)
            .map_err(|error| format!("the output cannot be written: {error}"))?;
        stream_planned_bytes(source_path, plan, chunk_bytes, |slice| {
            file.write_all(slice)
                .map_err(|error| format!("the output cannot be written: {error}"))?;
            Ok(true)
        })?;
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
    plan: &StreamPlan<'_>,
    overwrite: bool,
    in_place: bool,
    policy: &BudgetPolicy,
) -> R<bool> {
    if !check_write_target(output, source_path, plan, overwrite, in_place, policy)? {
        return Ok(false);
    }
    stream_write_planned(output, source_path, plan, policy)?;
    Ok(true)
}

/// Each repeated report object fits one map node (at most eleven fields).
/// Charge the node's key/value capacity and header plus its array element.
/// Keys, labels, paths and explanations are additional allocations.
const REPORT_OBJECT: usize = 11 * std::mem::size_of::<(String, Value)>()
    + 2 * std::mem::size_of::<usize>()
    + std::mem::size_of::<Value>();

fn report_array(len: usize) -> R<Vec<Value>> {
    let mut values = Vec::new();
    values
        .try_reserve_exact(len)
        .map_err(|error| format!("cannot allocate copy repair report: {error}"))?;
    Ok(values)
}

fn report_text(parts: &[&str]) -> R<Value> {
    let len = parts
        .iter()
        .try_fold(0usize, |n, s| n.checked_add(s.len()))
        .ok_or("report text size overflow")?;
    let mut text = String::new();
    text.try_reserve_exact(len)
        .map_err(|error| format!("cannot allocate copy repair text: {error}"))?;
    for s in parts {
        text.push_str(s);
    }
    Ok(Value::String(text))
}

/// Reserve the entire variable-sized response before publication. The outer
/// run owns the lease so previous files still count during later scans, I/O,
/// and final assembly. Move arrays into the response without serializing a
/// second copy of their contents.
fn plan_report(
    plan: &RegionPlan,
    relative: Option<&Path>,
    block_size: u64,
    lease: &mut BudgetLease,
    policy: &BudgetPolicy,
) -> R<Value> {
    let mut bytes = 0usize;
    let mut charge = |amount: usize| -> R<()> {
        bytes = bytes
            .checked_add(amount)
            .ok_or("repair report size overflow")?;
        Ok(())
    };
    if let Some(file) = relative {
        // The file object and its block totals are both retained.
        charge(2 * REPORT_OBJECT + 96)?;
        charge(file.to_string_lossy().len())?;
    }
    for copy in plan.copies.entries.iter() {
        // Nine field names and the file/folder label.
        charge(REPORT_OBJECT + 96)?;
        charge(copy.candidate.path.to_string_lossy().len())?;
        charge(copy.candidate.reason.len())?;
    }
    for region in plan.regions.iter() {
        // Seven keys, labels and the explanation. Include the suffix even
        // if the truncated block follows a full block in this same run.
        let decision = region.decision;
        let truncated = decision
            .donor()
            .is_some_and(|i| plan.copy(i).size < region.end);
        let (prefix, suffix) = decision.explanation(truncated);
        charge(
            REPORT_OBJECT
                + 40
                + decision.state().label().len()
                + decision.proof().map_or(0, |p| p.label().len())
                + prefix.len()
                + suffix.len(),
        )?;
        if let Some(i) = region.decision.donor() {
            let len = plan.copy(i).path.to_string_lossy().len();
            charge(len)?;
            charge(len)?;
        }
    }
    let total = lease
        .reserved_bytes()
        .checked_add(bytes as u64)
        .ok_or("repair report size overflow")?;
    lease.resize("copy_repair.report", total, policy.mode.is_yolo())?;

    let mut copies = report_array(plan.copies.entries.len())?;
    for copy in plan.copies.entries.iter() {
        copies.push(candidate_report(&copy.candidate)?);
    }
    let mut regions = report_array(plan.regions.len())?;
    let mut start = 0u64;
    for region in plan.regions.iter() {
        let decision = region.decision;
        let path = decision
            .donor()
            .map(|i| plan.copy(i).path.to_string_lossy());
        let name = path.as_deref().unwrap_or_default();
        let first_end = region.end.min(start.saturating_add(block_size.max(1)));
        let truncated = decision
            .donor()
            .is_some_and(|i| plan.copy(i).size < first_end);
        let (prefix, suffix) = decision.explanation(truncated);
        let reason = report_text(&[prefix, name, suffix])?;
        let mut row = json!({
            "start": start,
            "end": region.end,
            "length": region.end - start,
            "state": decision.state().label(),
            "proof": decision.proof().map(Proof::label),
        });
        row["from"] = if path.is_some() {
            report_text(&[name])?
        } else {
            Value::Null
        };
        row["reason"] = reason;
        regions.push(row);
        start = region.end;
    }
    let [intact, repaired, unrecoverable] = plan.counts;
    let mut report = json!({
        "blocks": {
            "total": intact + repaired + unrecoverable,
            "intact": intact,
            "repaired": repaired,
            "unrecoverable": unrecoverable,
        },
        "bytes_recovered": plan.bytes_recovered,
    });
    if let Some(file) = relative {
        report["path"] = report_text(&[&file.to_string_lossy()])?;
        report["size"] = json!(plan.size);
    }
    report["copies"] = Value::Array(copies);
    report["regions"] = Value::Array(regions);
    Ok(report)
}

struct FolderFiles {
    paths: AccountedVec<PathBuf>,
    text: BudgetLease,
}

/// Stream directory entries and sort the resulting relative paths in place.
/// The stack and the retained inventory share the operation's ceiling.
fn folder_files(folder: &Path, policy: &BudgetPolicy) -> R<FolderFiles> {
    let yolo = policy.mode.is_yolo();
    let mut files = FolderFiles {
        paths: AccountedVec::new("copy_repair.files", yolo),
        text: BudgetLease::empty(),
    };
    let mut stack = AccountedVec::new("copy_repair.directories", yolo);
    let root = BudgetLease::reserve(
        "copy_repair.directory",
        folder.as_os_str().len() as u64,
        yolo,
    )?;
    stack.push((folder.to_path_buf(), root))?;
    let listing_error = |error| format!("The source folder cannot be listed: {error}");
    while let Some((dir, _directory)) = stack.pop() {
        for entry in fs::read_dir(&dir).map_err(listing_error)? {
            let entry = entry.map_err(listing_error)?;
            let kind = entry.file_type().map_err(listing_error)?;
            if kind.is_dir() {
                let path = entry.path();
                let lease =
                    BudgetLease::reserve("copy_repair.directory", path.capacity() as u64, yolo)?;
                stack.push((path, lease))?;
            } else if kind.is_file() {
                let path = entry.path();
                let relative = path.strip_prefix(folder).map_err(|e| e.to_string())?;
                let bytes = files
                    .text
                    .reserved_bytes()
                    .checked_add(relative.as_os_str().len() as u64)
                    .ok_or("folder path size overflow")?;
                files.text.resize("copy_repair.file_names", bytes, yolo)?;
                let mut name = PathBuf::new();
                name.try_reserve_exact(relative.as_os_str().len())
                    .map_err(|e| format!("cannot allocate folder path: {e}"))?;
                name.push(relative);
                files.paths.push(name)?;
            }
        }
    }
    files.paths.sort_unstable();
    Ok(files)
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

    let mut report_lease = BudgetLease::empty();
    let mut report = if is_dir {
        run_folder(
            options,
            &output,
            workers,
            block_size,
            budget_config,
            &policy,
            &mut report_lease,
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
            &mut report_lease,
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
    report_lease: &mut BudgetLease,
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
    if source_scan.hashes.is_empty() {
        warnings.push("the source is empty; there is nothing to repair".into());
    }

    let scanned = scan_candidates(
        &options.copies,
        SourceName::File(options.source.file_name().and_then(|name| name.to_str())),
        &source_scan.hashes,
        block_size,
        options.min_match_percent,
        workers,
        budget_config,
        policy,
    )?;
    if scanned
        .entries
        .iter()
        .any(|copy| copy.candidate.resolved.is_some())
    {
        warnings.push("a folder candidate was resolved to the file it is named after".into());
    }

    let plan = plan_verdicts(source_scan, scanned, block_size, policy)?;
    let matched = plan.matched();
    let media_source = inspect_media_file(&options.source, &options.source, policy)?;
    if !matched && options.action == Action::Repair {
        return Err(format!(
            "no candidate copy carries the same source content as {}; nothing is written",
            options.source.display()
        ));
    }
    let mut report = plan_report(&plan, None, block_size, report_lease, policy)?;
    let mut replacements = AccountedVec::new("copy_repair.replacements", policy.mode.is_yolo());
    let name = Path::new(options.source.file_name().unwrap_or_default());
    plan.append_replacements(options, name, &mut replacements)?;
    let size = plan.size;
    drop(plan);
    let plan = StreamPlan {
        size,
        replacements: &replacements,
    };
    let (written, media) = if options.action == Action::Repair {
        let written = write_repaired_file(
            output,
            &options.source,
            &plan,
            options.overwrite,
            output == &options.source,
            policy,
        )?;
        let mut media = inspect_media_file(output, output, policy)?;
        media["written"] = json!(written);
        (written, media)
    } else {
        let mut media = inspect_media_planned(output, &options.source, &plan, policy)?;
        media["written"] = json!(false);
        (false, media)
    };

    report["written"] = json!(written);
    report["media"] = media;
    report["media_source"] = media_source;
    if !matched {
        report["note"] = json!(
            "no candidate copy carries the same source content; nothing can be matched, so nothing is written"
        );
    }
    Ok(report)
}

struct PlannedFolderFile {
    size: u64,
    replacements: std::ops::Range<usize>,
    needs_write: bool,
}

impl PlannedFolderFile {
    fn stream<'a>(&self, replacements: &'a [Replacement<'a>]) -> StreamPlan<'a> {
        StreamPlan {
            size: self.size,
            replacements: &replacements[self.replacements.clone()],
        }
    }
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
    report_lease: &mut BudgetLease,
    warnings: &mut Vec<String>,
) -> R<Value> {
    let inventory = folder_files(&options.source, policy)?;
    let files = inventory.paths.as_slice();
    if files.is_empty() {
        warnings.push("the source folder holds no files".into());
    }

    let yolo = policy.mode.is_yolo();
    let array_bytes = files
        .len()
        .checked_mul(std::mem::size_of::<Value>())
        .ok_or("folder report size overflow")?;
    report_lease.resize("copy_repair.report", array_bytes as u64, yolo)?;
    let mut file_reports = report_array(files.len())?;
    let mut planned_files = AccountedVec::try_with_exact_capacity(
        if options.action == Action::Repair {
            files.len()
        } else {
            0
        },
        "copy_repair.folder_plans",
        "folder plans",
        yolo,
    )?;
    let mut replacements = AccountedVec::new("copy_repair.replacements", yolo);
    let mut totals = [0u64; 4];
    let mut bytes_recovered_total = 0u64;
    let mut files_repaired = 0u64;
    let mut any_same_content = false;

    for file in files {
        let source_path = options.source.join(file);
        let source_scan = scan_file_parallel(&source_path, block_size, workers, false, policy)
            .map_err(|err| match err {
                ScanError::Io(error) => format!(
                    "The source file {} cannot be read: {error}",
                    source_path.display()
                ),
                ScanError::Budget(msg) => msg,
            })?;
        let copies = scan_candidates(
            &options.copies,
            SourceName::Relative(file),
            &source_scan.hashes,
            block_size,
            options.min_match_percent,
            workers,
            budget_config,
            policy,
        )?;
        let plan = plan_verdicts(source_scan, copies, block_size, policy)?;
        any_same_content |= plan.matched();
        for (total, count) in totals[..3].iter_mut().zip(plan.counts) {
            *total += count;
        }
        totals[3] += plan.counts.iter().sum::<u64>();
        bytes_recovered_total = bytes_recovered_total.saturating_add(plan.bytes_recovered);
        if plan.counts[1] > 0 {
            files_repaired += 1;
        }
        file_reports.push(plan_report(
            &plan,
            Some(file),
            block_size,
            report_lease,
            policy,
        )?);
        if options.action == Action::Repair {
            planned_files.push(PlannedFolderFile {
                size: plan.size,
                replacements: plan.append_replacements(options, file, &mut replacements)?,
                needs_write: false,
            })?;
        }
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
        for (file, planned) in files.iter().zip(planned_files.iter_mut()) {
            planned.needs_write = check_write_target(
                &output.join(file),
                &options.source.join(file),
                &planned.stream(&replacements),
                options.overwrite,
                in_place,
                policy,
            )?;
        }
        for (file, planned) in files.iter().zip(planned_files.iter()) {
            if planned.needs_write {
                stream_write_planned(
                    &output.join(file),
                    &options.source.join(file),
                    &planned.stream(&replacements),
                    policy,
                )?;
                written_any = true;
            }
        }
    }
    drop(planned_files);
    drop(replacements);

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
    report["files"] = Value::Array(file_reports);
    if !any_same_content {
        report["note"] = json!(
            "no candidate copy carries the same source content; nothing can be matched, so nothing is written"
        );
    }
    Ok(report)
}

/// The JSON report of one scanned candidate.
fn candidate_report(candidate: &Candidate) -> R<Value> {
    let mut report = json!({
        "exists": candidate.exists,
        "kind": if candidate.is_dir { "folder" } else { "file" },
        "size": candidate.size,
        "same_content": candidate.same_content,
        "agreement_percent": (candidate.agreement_percent * 10.0).round() / 10.0,
        "covered_blocks": candidate.covered_blocks,
        "sidecar_verified": candidate.sidecar,
    });
    report["path"] = report_text(&[&candidate.path.to_string_lossy()])?;
    report["reason"] = report_text(&[&candidate.reason])?;
    Ok(report)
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
    plan: &StreamPlan<'_>,
    policy: &BudgetPolicy,
) -> R<Value> {
    if !is_mpeg2_path(ext_path) {
        return Ok(non_mpeg2_report());
    }
    let preferred = memory_budget::delivery_chunk_bytes(policy, STANDARD_IO_CHUNK);
    let (_lease, _, chunk_bytes) =
        reserve_io_buffers("copy_repair.inspect_buffer", policy, 1, preferred)?;
    let mut inspector = Mpeg2Inspector::new(policy.mode.is_yolo());
    stream_planned_bytes(source_path, plan, chunk_bytes, |slice| {
        inspector.push_chunk(slice)
    })?;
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
