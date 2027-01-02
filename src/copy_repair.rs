//! Copy repair: generalized "Match DVD folder" recovery.
//!
//! A damaged media file or disc folder is repaired from user-selected
//! candidate copies. Every candidate is scanned and judged before any byte is
//! written, and no differing block is ever overwritten without verifiable
//! proof:
//! - `source_digest`: whole-file 256-bit SHA-256 verification against an
//!   expected digest tied to the source (`expected_sha256` or
//!   `<source>.sha256`, per NIST FIPS 180-4). A candidate's own self-asserted
//!   `.sha256` file never grants repair authority.
//! - `consensus`: strict multi-copy majority voting where at least two
//!   distinct candidate files agree on the replacement block's SHA-256 digest
//!   and strictly outvote the source and every competing candidate value
//!   (Triple/N-Modular Redundancy majority voting, von Neumann 1956;
//!   Lyons & Vanderkulk 1962).
//! - `media_decode`: per-region verification through the built-in ISO/IEC
//!   13818-2 MPEG-2 resilient decoder proving the source is damaged and that
//!   each accepted replacement region strictly improves measured decode
//!   integrity with zero regressions.
//!
//! A preview names every region that can be repaired, from which copy, and
//! with what proof; the repair then preserves the original, refuses to
//! overwrite a different file without an explicit choice, refuses a file or
//! folder repair that verifies no repairable region, and reports every region
//! no candidate copy can prove.

use std::fs::{self, File};
use std::io::{BufRead, BufReader, Read, Seek, SeekFrom, Write};
#[cfg(unix)]
use std::os::unix::fs::MetadataExt;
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

/// The default comparison and repair block size: 2048 bytes, the optical disc
/// logical sector size defined by ECMA-119 (5th ed.) / ISO/IEC 9660:2023
/// §7.1.2.
pub const DEFAULT_BLOCK_SIZE: u64 = 2048;
/// The smallest allowed comparison block: 1 byte, the smallest positive
/// integer byte count that partitions a file (`ceil(size / block_size)`; a
/// zero-byte block size is mathematically undefined). There is no upper cap.
pub const MIN_BLOCK_SIZE: u64 = 1;
/// Minimum whole-number strict-majority overlap percentage (51%): the smallest
/// integer percentage strictly greater than 50% (`> 1/2`), per strict-majority
/// voting theory (von Neumann 1956; Lyons & Vanderkulk 1962, IBM J. Res. Dev.
/// 6(2), 200-209; Boyer & Moore 1991). Used only as a pre-filter when no
/// source SHA-256 digest matches; never sufficient by itself to authorize
/// writing any block.
pub const MIN_MATCH_PERCENT: u64 = 51;
/// Maximum percentage (100% = unity, ISO 80000-1 §6.5.5).
pub const MAX_MATCH_PERCENT: u64 = 100;
/// Default strict-majority overlap pre-filter (51%, smallest integer > 50%).
pub const DEFAULT_MIN_MATCH_PERCENT: u64 = MIN_MATCH_PERCENT;

/// Minimum non-zero streaming I/O buffer size per worker: 1 byte (smallest
/// positive byte buffer required for `Read::read` to make forward progress).
const MIN_IO_CHUNK: usize = MIN_BLOCK_SIZE as usize;
/// SHA-256 message digest width: 256 bits = 32 bytes = 64 hexadecimal digits
/// (NIST FIPS 180-4 §1, §6.2).
const SHA256_BYTES: usize = 32;
const SHA256_HEX_CHARS: usize = 64;
/// Maximum encoded length of one UTF-8 scalar value: 4 bytes
/// (RFC 3629 §3; The Unicode Standard §3.9).
const MAX_UTF8_CHAR_BYTES: usize = 4;
/// Base-10 digit count of `u64::MAX` (`18446744073709551615`, 20 digits).
const MAX_U64_DECIMAL_DIGITS: usize = 20;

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
    pub expected_sha256: Option<[u8; SHA256_BYTES]>,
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
            expected_sha256: None,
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
            if percent < MIN_MATCH_PERCENT || percent > MAX_MATCH_PERCENT {
                return Err(format!(
                    "min_match_percent must be between {MIN_MATCH_PERCENT} and {MAX_MATCH_PERCENT} (strict majority above 50%), got {percent}"
                ));
            }
            options.min_match_percent = percent;
        }
        if let Some(digest_text) = optional_text(request, "expected_sha256")? {
            let trimmed = digest_text.trim();
            if !trimmed.is_empty() {
                options.expected_sha256 = Some(hex_to_digest(trimmed).ok_or_else(|| {
                    format!(
                        "expected_sha256 must be a {SHA256_HEX_CHARS}-character hexadecimal SHA-256 digest"
                    )
                })?);
            }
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

fn sha256(bytes: &[u8]) -> [u8; SHA256_BYTES] {
    let mut hasher = Sha256::new();
    hasher.update(bytes);
    hasher.finalize().into()
}

fn hex_to_digest(text: &str) -> Option<[u8; SHA256_BYTES]> {
    let text = text.trim();
    if !text.chars().all(|c| c.is_ascii_hexdigit()) || text.len() != SHA256_HEX_CHARS {
        return None;
    }
    let mut digest = [0u8; SHA256_BYTES];
    for (index, byte) in digest.iter_mut().enumerate() {
        *byte = u8::from_str_radix(&text[index * 2..index * 2 + 2], 16).ok()?;
    }
    Some(digest)
}

/// Physical file identity used to prevent aliasing the source file or the same
/// candidate file across multiple paths, hard links, or symlinks to fabricate
/// consensus votes.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
enum FileIdentity {
    #[cfg(unix)]
    Unix {
        dev: u64,
        ino: u64,
    },
    #[cfg(windows)]
    Windows {
        volume: u32,
        index: u64,
    },
    Path(PathBuf),
}

fn file_identity(path: &Path) -> Option<FileIdentity> {
    #[cfg(unix)]
    {
        if let Ok(meta) = fs::metadata(path) {
            return Some(FileIdentity::Unix {
                dev: meta.dev(),
                ino: meta.ino(),
            });
        }
    }
    #[cfg(windows)]
    {
        use std::fs::OpenOptions;
        use std::os::windows::fs::OpenOptionsExt;
        // Win32 FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE (0x7)
        // and FILE_FLAG_BACKUP_SEMANTICS (0x0200_0000) allow a metadata-only
        // handle open (`access_mode(0)`) on both regular files and directories,
        // resolving symlinks and identifying hard links by volume serial and
        // 64-bit file index via `GetFileInformationByHandle`.
        const SHARE_ALL: u32 = 0x0000_0001 | 0x0000_0002 | 0x0000_0004;
        const FILE_FLAG_BACKUP_SEMANTICS: u32 = 0x0200_0000;
        if let Ok(file) = OpenOptions::new()
            .access_mode(0)
            .share_mode(SHARE_ALL)
            .custom_flags(FILE_FLAG_BACKUP_SEMANTICS)
            .open(path)
        {
            if let Some((volume, index)) = disc_os_ffi::fs::file_identity(&file) {
                return Some(FileIdentity::Windows { volume, index });
            }
        }
    }
    fs::canonicalize(path).ok().map(FileIdentity::Path)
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

fn preferred_io_chunk(policy: &BudgetPolicy) -> usize {
    policy.runtime_limits().io_chunk_bytes.max(MIN_IO_CHUNK)
}

/// Size and reserve bounded host streaming buffers against the shared R16
/// memory budget. `min_per_worker` is the minimum byte size per buffer
/// (`MIN_IO_CHUNK` = 1 byte for single-buffer streaming; 2 bytes for paired
/// comparison buffers split into two non-empty halves). In YOLO mode software
/// caps are lifted; in Standard and Performance modes buffer sizes and worker
/// counts stay within the active headroom, failing truthfully when even one
/// minimum buffer does not fit.
fn reserve_io_buffers(
    scope: &str,
    policy: &BudgetPolicy,
    requested_workers: usize,
    preferred_per_worker: usize,
    min_per_worker: usize,
) -> R<(BudgetLease, usize, usize)> {
    let min_chunk = min_per_worker.max(MIN_IO_CHUNK);
    let workers = requested_workers.max(1);
    let preferred = preferred_per_worker.max(min_chunk);
    if policy.mode.is_yolo() {
        let total = (workers as u64).saturating_mul(preferred as u64);
        let lease = BudgetLease::reserve(scope, total, true)?;
        return Ok((lease, workers, preferred));
    }

    let mut cap_workers = workers;
    let mut cap_chunk = preferred;
    loop {
        let ceiling = policy.system_ceiling();
        let max_total = if ceiling == UNBOUNDED_CEILING {
            (cap_workers as u64).saturating_mul(cap_chunk as u64)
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
        if max_total < min_chunk as u64 {
            BudgetLease::reserve(scope, min_chunk as u64, false)?;
        }
        let attempt_workers = ((max_total / min_chunk as u64) as usize)
            .min(cap_workers)
            .max(1);
        let attempt_chunk = ((max_total / attempt_workers as u64) as usize)
            .min(cap_chunk)
            .max(min_chunk);
        let total = (attempt_workers as u64).saturating_mul(attempt_chunk as u64);
        match BudgetLease::reserve(scope, total, false) {
            Ok(lease) => return Ok((lease, attempt_workers, attempt_chunk)),
            Err(err) if attempt_workers == 1 && attempt_chunk == min_chunk => return Err(err),
            Err(_) => {
                // Strictly shrink the attempted reservation so concurrent
                // ledger contention always terminates at or before (1, min_chunk).
                if attempt_chunk > min_chunk {
                    cap_workers = attempt_workers;
                    cap_chunk = (attempt_chunk / 2).max(min_chunk);
                } else {
                    cap_workers = (attempt_workers / 2).max(1);
                    cap_chunk = min_chunk;
                }
            }
        }
    }
}

#[derive(Debug)]
enum ScanError {
    Io(std::io::Error),
    Budget(String),
}

struct FileScan {
    hashes: Vec<[u8; SHA256_BYTES]>,
    whole: Option<[u8; SHA256_BYTES]>,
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
    out: &mut [[u8; SHA256_BYTES]],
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
    let mut buf =
        fallible_zero_vec(chunk_bytes, "copy repair scan buffer").map_err(ScanError::Budget)?;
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
fn hash_whole_file_streaming(
    path: &Path,
    policy: &BudgetPolicy,
) -> Result<[u8; SHA256_BYTES], ScanError> {
    let preferred = preferred_io_chunk(policy);
    let (_lease, _, chunk_bytes) =
        reserve_io_buffers("copy_repair.whole_hash", policy, 1, preferred, MIN_IO_CHUNK)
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
        .checked_mul(SHA256_BYTES as u64)
        .ok_or_else(|| ScanError::Budget("block hash table size overflow".into()))?;
    let hashes_lease =
        BudgetLease::reserve("copy_repair.hashes", hashes_bytes, policy.mode.is_yolo())
            .map_err(ScanError::Budget)?;

    let mut hashes: Vec<[u8; SHA256_BYTES]> = Vec::new();
    hashes.try_reserve_exact(num_blocks).map_err(|_| {
        ScanError::Budget(format!(
            "cannot allocate {hashes_bytes} bytes for block hashes"
        ))
    })?;
    hashes.resize(num_blocks, [0u8; SHA256_BYTES]);

    let requested_workers = workers.max(1).min(num_blocks);
    let delivery = preferred_io_chunk(policy);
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
        MIN_IO_CHUNK,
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
        if let Some(err) = first_error.into_inner().unwrap_or_else(|e| e.into_inner()) {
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

/// Read the source's optional SHA-256 sidecar checksum: `<source>.sha256`
/// holding the 64-character hex SHA-256 digest (NIST FIPS 180-4), optionally
/// in `sha256sum` form (`HASH  name`).
fn read_sidecar(path: &Path) -> Option<[u8; SHA256_BYTES]> {
    let sidecar = PathBuf::from(format!("{}.sha256", path.display()));
    let file = File::open(sidecar).ok()?;
    parse_sidecar_stream(file)
}

/// Parse the optional checksum with fixed storage (Rust standard library
/// `BufReader` plus a 4-byte UTF-8 maximum codepoint carry per RFC 3629 §3 /
/// The Unicode Standard §3.9) while validating UTF-8 to EOF.
fn parse_sidecar_stream(reader: impl Read) -> Option<[u8; SHA256_BYTES]> {
    let mut reader = BufReader::new(reader);
    let mut carry = [0u8; MAX_UTF8_CHAR_BYTES];
    let mut carry_len = 0usize;
    let mut digits = [0u8; SHA256_HEX_CHARS];
    let mut digit_count = 0usize;

    loop {
        let chunk = match reader.fill_buf() {
            Ok(chunk) => chunk,
            Err(error) if error.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(_) => return None,
        };
        if chunk.is_empty() {
            if carry_len != 0 || digit_count != digits.len() {
                return None;
            }
            return hex_to_digest(std::str::from_utf8(&digits).ok()?);
        }

        let consumed = chunk.len();
        let mut start = 0usize;
        if carry_len > 0 {
            let take = (MAX_UTF8_CHAR_BYTES - carry_len).min(chunk.len());
            carry[carry_len..carry_len + take].copy_from_slice(&chunk[..take]);
            let combined_len = carry_len + take;
            match std::str::from_utf8(&carry[..combined_len]) {
                Ok(text) => {
                    collect_sidecar_digits(text, &mut digits, &mut digit_count);
                    carry_len = 0;
                    start = take;
                }
                Err(error) => {
                    let valid_bytes = error.valid_up_to();
                    if valid_bytes > 0 {
                        let valid_text = std::str::from_utf8(&carry[..valid_bytes]).ok()?;
                        collect_sidecar_digits(valid_text, &mut digits, &mut digit_count);
                        start = valid_bytes.checked_sub(carry_len)?;
                        carry_len = 0;
                    } else if error.error_len().is_some() {
                        return None;
                    } else {
                        carry_len = combined_len;
                        if carry_len >= MAX_UTF8_CHAR_BYTES {
                            return None;
                        }
                        reader.consume(consumed);
                        continue;
                    }
                }
            }
        }

        let rest = &chunk[start..];
        match std::str::from_utf8(rest) {
            Ok(text) => {
                collect_sidecar_digits(text, &mut digits, &mut digit_count);
            }
            Err(error) => {
                let valid_bytes = error.valid_up_to();
                let valid_text = std::str::from_utf8(&rest[..valid_bytes]).ok()?;
                collect_sidecar_digits(valid_text, &mut digits, &mut digit_count);
                if error.error_len().is_some() {
                    return None;
                }
                let trailing = rest.len() - valid_bytes;
                if trailing >= MAX_UTF8_CHAR_BYTES {
                    return None;
                }
                carry[..trailing].copy_from_slice(&rest[valid_bytes..]);
                carry_len = trailing;
            }
        }

        reader.consume(consumed);
    }
}

fn collect_sidecar_digits(
    text: &str,
    digits: &mut [u8; SHA256_HEX_CHARS],
    digit_count: &mut usize,
) {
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

/// How one copy's region was proven to carry the valid source content.
///
/// No unverified single-copy difference is ever accepted.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Proof {
    /// The copy's whole file matches an expected SHA-256 digest tied to the
    /// source (`expected_sha256` or `<source>.sha256`, NIST FIPS 180-4).
    SourceDigest,
    /// At least two distinct same-content candidate files agree on this
    /// block's SHA-256 digest and strictly outvote the source and every
    /// competing value (Triple/N-Modular Redundancy majority voting,
    /// von Neumann 1956; Lyons & Vanderkulk 1962).
    Consensus,
    /// The built-in ISO/IEC 13818-2 MPEG-2 resilient decoder measured damage
    /// in the source and verified per-region that replacing this region
    /// strictly improves decoded media integrity with zero regressions.
    MediaDecode,
}

impl Proof {
    pub fn label(self) -> &'static str {
        match self {
            Proof::SourceDigest => "source_digest",
            Proof::Consensus => "consensus",
            Proof::MediaDecode => "media_decode",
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
    pub hashes: Vec<[u8; SHA256_BYTES]>,
    /// True only when the candidate's whole-file SHA-256 matches an expected
    /// digest tied to the source (`expected_sha256` or `<source>.sha256`).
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
    identity: Option<FileIdentity>,
    duplicate_of_earlier: bool,
}

impl ScannedCandidate {
    fn discard_hashes(&mut self) {
        self.candidate.hashes = Vec::new();
        self.hash_lease.release();
    }
}

/// Judge one scanned file against the source's block hashes and optional
/// source-tied expected SHA-256 digest.
fn judge_scan(
    path: PathBuf,
    resolved: Option<PathBuf>,
    is_dir: bool,
    scanned: Option<FileScan>,
    expected_source_digest: Option<[u8; SHA256_BYTES]>,
    source_hashes: &[[u8; SHA256_BYTES]],
    min_match_percent: u64,
    identity: Option<FileIdentity>,
    is_source_alias: bool,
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
            identity,
            duplicate_of_earlier: false,
        };
    };
    candidate.exists = true;
    candidate.size = size;
    candidate.hashes = hashes;
    if is_source_alias {
        candidate.reason = "the candidate copy is the same file as the source".into();
        return ScannedCandidate {
            candidate,
            hash_lease: lease,
            identity,
            duplicate_of_earlier: false,
        };
    }
    candidate.sidecar = match (expected_source_digest, whole) {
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
            identity,
            duplicate_of_earlier: false,
        };
    }
    let matches = source_hashes[..overlap]
        .iter()
        .zip(&candidate.hashes[..overlap])
        .filter(|(source, copy)| source == copy)
        .count();
    let percent = matches as f64 * 100.0 / overlap as f64;
    candidate.agreement_percent = percent;
    // Exact integer comparison against the strict-majority pre-filter
    // (`min_match_percent >= 51`, guaranteeing `matches * 2 > overlap`), or
    // cryptographic whole-file SHA-256 match against the source's expected
    // digest (NIST FIPS 180-4).
    let meets_overlap = (matches as u128).saturating_mul(MAX_MATCH_PERCENT as u128)
        >= (min_match_percent as u128).saturating_mul(overlap as u128);
    candidate.same_content = candidate.sidecar || meets_overlap;
    let coverage = if candidate.hashes.len() < source_hashes.len() {
        format!(
            "; the copy is truncated and covers {overlap} of {} regions",
            source_hashes.len()
        )
    } else {
        String::new()
    };
    candidate.reason = if candidate.sidecar {
        format!(
            "matches the source's expected SHA-256 digest ({percent:.1}% aligned overlap{coverage})"
        )
    } else if candidate.same_content {
        format!("matches {percent:.1}% of the source regions{coverage}")
    } else {
        format!(
            "matches only {percent:.1}% of the source regions, so it is a different source{coverage}"
        )
    };
    ScannedCandidate {
        candidate,
        hash_lease: lease,
        identity,
        duplicate_of_earlier: false,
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
    source_hashes: &[[u8; SHA256_BYTES]],
    source_identity: Option<&FileIdentity>,
    expected_source_digest: Option<[u8; SHA256_BYTES]>,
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
    let identity = if !missing && scan_path.is_file() {
        file_identity(scan_path)
    } else {
        None
    };
    let is_source_alias = matches!(
        (source_identity, identity.as_ref()),
        (Some(src), Some(cand)) if src == cand
    );
    let scanned = if missing {
        None
    } else {
        match scan_file_parallel(
            scan_path,
            block_size,
            workers,
            expected_source_digest.is_some() && !is_source_alias,
            policy,
        ) {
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
        expected_source_digest,
        source_hashes,
        min_match_percent,
        identity,
        is_source_alias,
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

/// Exact worst-case length of one candidate's formatted agreement/truncation
/// reason string, derived from the literal templates plus base-10 widths.
const MAX_CANDIDATE_REASON_BYTES: usize =
    "matches only 100.0% of the source regions, so it is a different source; the copy is truncated and covers  of  regions"
        .len()
        + 2 * MAX_U64_DECIMAL_DIGITS;

/// Keep the named and resolved paths and bounded agreement messages charged
/// independently of the block tables, which are released after classification.
fn scan_candidates(
    copies: &[PathBuf],
    name: SourceName<'_>,
    source_hashes: &[[u8; SHA256_BYTES]],
    source_identity: Option<&FileIdentity>,
    expected_source_digest: Option<[u8; SHA256_BYTES]>,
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
        // The candidate can hold both its named and resolved path (plus one
        // path separator) and its bounded agreement reason message.
        total
            .checked_add(len)
            .and_then(|n| n.checked_add(len))
            .and_then(|n| n.checked_add(suffix))
            .and_then(|n| n.checked_add(1 + MAX_CANDIDATE_REASON_BYTES))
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
            source_identity,
            expected_source_digest,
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
    } else {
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
                            Ok(copy) => {
                                *slot.lock().unwrap_or_else(|e| e.into_inner()) = Some(copy)
                            }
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
    }

    // Mark aliases to an earlier scanned physical file so duplicate paths or
    // symlinks to the same file cannot cast multiple consensus votes.
    let mut seen_identities = std::collections::HashSet::new();
    for entry in result.entries.iter_mut() {
        if let Some(identity) = entry.identity.clone() {
            if !seen_identities.insert(identity) {
                entry.duplicate_of_earlier = true;
            }
        }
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

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum UnrecoverableKind {
    Uncovered,
    Disagreement,
    UnprovenSingle(usize),
}

/// One decision per contiguous region. Paths and explanations are expanded
/// only for the returned report. No block owns a copy of a donor path.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Decision {
    Intact(usize),
    IntactSourceDigest,
    Repaired(usize, Proof),
    Unrecoverable(UnrecoverableKind),
}

impl Decision {
    fn state(self) -> BlockState {
        match self {
            Self::Intact(_) | Self::IntactSourceDigest => BlockState::Intact,
            Self::Repaired(..) => BlockState::Repaired,
            Self::Unrecoverable(_) => BlockState::Unrecoverable,
        }
    }

    fn donor(self) -> Option<usize> {
        match self {
            Self::Intact(i) | Self::Repaired(i, _) => Some(i),
            Self::IntactSourceDigest | Self::Unrecoverable(_) => None,
        }
    }

    fn explanation(self, truncated: bool) -> (&'static str, &'static str) {
        match self {
            Self::Intact(_) => ("matches the candidate copy ", ""),
            Self::IntactSourceDigest => ("matches the source's expected SHA-256 digest", ""),
            Self::Repaired(_, Proof::SourceDigest) => (
                "restored from the source-digest-verified copy ",
                if truncated {
                    " (the copy is truncated here)"
                } else {
                    ""
                },
            ),
            Self::Repaired(_, Proof::Consensus) => (
                "restored by multi-copy consensus from ",
                if truncated {
                    " (the copy is truncated here)"
                } else {
                    ""
                },
            ),
            Self::Repaired(_, Proof::MediaDecode) => (
                "restored and verified by MPEG-2 decode from ",
                if truncated {
                    " (the copy is truncated here)"
                } else {
                    ""
                },
            ),
            Self::Unrecoverable(UnrecoverableKind::Disagreement) => (
                "the candidate copies disagree and none carries a proven value here",
                "",
            ),
            Self::Unrecoverable(UnrecoverableKind::UnprovenSingle(_)) => (
                "only one candidate copy differs here and no source SHA-256 digest, multi-copy consensus, or media decode verification proves it is valid; the original bytes are kept",
                "",
            ),
            Self::Unrecoverable(UnrecoverableKind::Uncovered) => (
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
    source_verified_intact: bool,
}

impl RegionPlan {
    fn copy(&self, i: usize) -> &Candidate {
        &self.copies.entries[i].candidate
    }

    fn matched(&self) -> bool {
        self.copies.entries.iter().any(|c| c.candidate.same_content)
    }

    fn recompute_totals(&mut self, block_size: u64) {
        let block_size = block_size.max(1);
        let mut counts = [0u64; 3];
        let mut bytes_recovered = 0u64;
        let mut start = 0u64;
        for region in self.regions.iter() {
            let len = region.end.saturating_sub(start);
            let blocks = len.div_ceil(block_size);
            counts[region.decision.state() as usize] += blocks;
            if let Decision::Repaired(i, _) = region.decision {
                let covered_end = region.end.min(self.copy(i).size);
                bytes_recovered = bytes_recovered.saturating_add(covered_end.saturating_sub(start));
            }
            start = region.end;
        }
        self.counts = counts;
        self.bytes_recovered = bytes_recovered;
    }

    fn coalesce_regions(&mut self) {
        if self.regions.len() <= 1 {
            return;
        }
        let mut write = 0usize;
        for read in 1..self.regions.len() {
            let decision = self.regions[read].decision;
            let end = self.regions[read].end;
            if self.regions[write].decision == decision {
                self.regions[write].end = end;
            } else {
                write += 1;
                if write != read {
                    self.regions[write] = Region { end, decision };
                }
            }
        }
        while self.regions.len() > write + 1 {
            self.regions.pop();
        }
    }
}

/// Reuse one candidate-index buffer across all blocks. In-place sorting
/// groups equal hashes without a new map or group vectors on each mismatch.
///
/// No unverified single-copy difference is accepted as repaired here: a block
/// is repaired only by a source-tied SHA-256 digest match (`Proof::SourceDigest`)
/// or strict multi-copy majority consensus (`Proof::Consensus`). Single-copy
/// differences are marked `UnprovenSingle` and later promoted to
/// `Proof::MediaDecode` only if per-region MPEG-2 decode verification proves
/// a strict improvement with zero regressions.
fn decide_block(
    index: usize,
    offset: u64,
    source_hash: &[u8; SHA256_BYTES],
    source_verified_intact: bool,
    copies: &[ScannedCandidate],
    order: &mut [usize],
) -> Decision {
    if source_verified_intact {
        return Decision::IntactSourceDigest;
    }
    let mut count = 0usize;
    let mut source_votes = 1usize;
    let mut first_intact = None;
    let mut verified_source_digest = None;
    for (i, copy) in copies.iter().enumerate() {
        let c = &copy.candidate;
        if !c.same_content
            || copy.duplicate_of_earlier
            || offset >= c.size
            || index >= c.hashes.len()
        {
            continue;
        }
        if c.hashes[index] == *source_hash {
            source_votes += 1;
            if first_intact.is_none() {
                first_intact = Some(i);
            }
            if c.sidecar {
                return Decision::Intact(i);
            }
            continue;
        }
        if c.sidecar && verified_source_digest.is_none() {
            verified_source_digest = Some(i);
        }
        order[count] = i;
        count += 1;
    }
    if let Some(i) = verified_source_digest {
        return Decision::Repaired(i, Proof::SourceDigest);
    }
    if count >= 2 {
        let group = &mut order[..count];
        let hash = |i: usize| copies[i].candidate.hashes[index];
        group.sort_unstable_by_key(|&i| hash(i));
        let mut best_count = 0usize;
        let mut best_first = usize::MAX;
        let mut second_count = 0usize;
        let mut pos = 0usize;
        while pos < group.len() {
            let target = hash(group[pos]);
            let mut run_end = pos + 1;
            let mut min_idx = group[pos];
            while run_end < group.len() && hash(group[run_end]) == target {
                min_idx = min_idx.min(group[run_end]);
                run_end += 1;
            }
            let run_len = run_end - pos;
            if run_len > best_count {
                second_count = best_count;
                best_count = run_len;
                best_first = min_idx;
            } else if run_len > second_count {
                second_count = run_len;
            }
            pos = run_end;
        }
        if best_count >= 2 && best_count > source_votes && best_count > second_count {
            return Decision::Repaired(best_first, Proof::Consensus);
        }
    }
    if let Some(i) = first_intact {
        return Decision::Intact(i);
    }
    match count {
        0 => Decision::Unrecoverable(UnrecoverableKind::Uncovered),
        1 => Decision::Unrecoverable(UnrecoverableKind::UnprovenSingle(order[0])),
        _ => Decision::Unrecoverable(UnrecoverableKind::Disagreement),
    }
}

/// Classify blocks while all scan tables are still charged. The resulting
/// region storage remains leased throughout comparison, preview and writing.
fn plan_verdicts(
    source: FileScan,
    mut copies: ScannedCopies,
    expected_source_digest: Option<[u8; SHA256_BYTES]>,
    block_size: u64,
    policy: &BudgetPolicy,
) -> R<RegionPlan> {
    let block_size = block_size.max(1);
    let yolo = policy.mode.is_yolo();
    let source_verified_intact =
        expected_source_digest.is_some() && source.whole == expected_source_digest;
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
        let decision = decide_block(
            index,
            offset,
            hash,
            source_verified_intact,
            &copies.entries,
            &mut order,
        );
        counts[decision.state() as usize] += 1;
        if let Decision::Repaired(i, _) = decision {
            bytes_recovered += end.min(copies.entries[i].candidate.size) - offset;
        }
        if let Some(last) = regions.last_mut() {
            if last.decision == decision {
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
        source_verified_intact,
    })
}

/// Compare `[offset, offset + len)` of two files on disk using bounded R16
/// streaming buffers derived from `BudgetPolicy::runtime_limits().io_chunk_bytes`.
/// Used only for the single partial boundary block of a truncated candidate
/// copy (`offset < copy.size < block_end`) to check whether the covered prefix
/// already matches the source verbatim.
fn file_prefix_matches(
    source_path: &Path,
    copy_path: &Path,
    offset: u64,
    mut len: u64,
    policy: &BudgetPolicy,
) -> R<bool> {
    if len == 0 {
        return Ok(true);
    }
    let (Ok(mut src), Ok(mut dst)) = (File::open(source_path), File::open(copy_path)) else {
        return Ok(false);
    };
    if src.seek(SeekFrom::Start(offset)).is_err() || dst.seek(SeekFrom::Start(offset)).is_err() {
        return Ok(false);
    }
    let preferred = preferred_io_chunk(policy)
        .min(usize::try_from(len).unwrap_or(usize::MAX))
        .max(MIN_IO_CHUNK);
    let (_lease, _, bytes) = reserve_io_buffers(
        "copy_repair.prefix_compare",
        policy,
        1,
        preferred.saturating_mul(2),
        2,
    )?;
    let chunk_bytes = bytes / 2;
    let mut a = fallible_zero_vec(chunk_bytes, "copy repair prefix compare buffer A")?;
    let mut b = fallible_zero_vec(chunk_bytes, "copy repair prefix compare buffer B")?;
    while len > 0 {
        let want = len.min(chunk_bytes as u64) as usize;
        if src.read_exact(&mut a[..want]).is_err() || dst.read_exact(&mut b[..want]).is_err() {
            return Ok(false);
        }
        if a[..want] != b[..want] {
            return Ok(false);
        }
        len -= want as u64;
    }
    Ok(true)
}

/// For MPEG-2 streams, verify single-copy differing regions per-region through
/// the built-in ISO/IEC 13818-2 resilient decoder. A region is promoted to
/// `Proof::MediaDecode` if and only if replacing it strictly improves measured
/// MPEG-2 decode integrity with zero regressions, and leave-one-out pruning
/// rejects any corrupt or unnecessary region attempting to piggyback on a
/// valid repair.
fn verify_mpeg2_single_regions(
    source_path: &Path,
    options: &Options,
    file_member: &Path,
    plan: &mut RegionPlan,
    block_size: u64,
    policy: &BudgetPolicy,
) -> R<()> {
    if plan.source_verified_intact || !is_mpeg2_path(source_path) {
        return Ok(());
    }

    // First, reclassify any partial boundary block of a truncated candidate
    // where the covered prefix `[start..copy.size]` already equals `source`
    // byte-for-byte: the candidate introduces zero change there and the
    // remaining suffix `[copy.size..region.end]` is uncovered.
    let mut start = 0u64;
    let mut reclassified = false;
    for idx in 0..plan.regions.len() {
        let end = plan.regions[idx].end;
        if let Decision::Unrecoverable(UnrecoverableKind::UnprovenSingle(cand_idx)) =
            plan.regions[idx].decision
        {
            let copy_size = plan.copy(cand_idx).size;
            if copy_size < end && copy_size > start {
                let donor = options.copies[cand_idx].as_path();
                let copy_path = plan.copy(cand_idx).resolved.as_deref().unwrap_or(donor);
                if file_prefix_matches(source_path, copy_path, start, copy_size - start, policy)? {
                    plan.regions[idx].decision =
                        Decision::Unrecoverable(UnrecoverableKind::Uncovered);
                    reclassified = true;
                }
            }
        }
        start = end;
    }
    if reclassified {
        plan.coalesce_regions();
    }

    let pending: Vec<usize> = plan
        .regions
        .iter()
        .enumerate()
        .filter_map(|(idx, region)| match region.decision {
            Decision::Unrecoverable(UnrecoverableKind::UnprovenSingle(_)) => Some(idx),
            _ => None,
        })
        .collect();
    if pending.is_empty() {
        return Ok(());
    }

    let build_replacements = |plan: &RegionPlan, included: &[bool]| -> Vec<Replacement<'_>> {
        let mut out = Vec::new();
        let mut start = 0u64;
        for (idx, region) in plan.regions.iter().enumerate() {
            let donor_idx = match region.decision {
                Decision::Repaired(i, _) => Some(i),
                Decision::Unrecoverable(UnrecoverableKind::UnprovenSingle(i)) if included[idx] => {
                    Some(i)
                }
                _ => None,
            };
            if let Some(i) = donor_idx {
                let copy = plan.copy(i);
                let donor = options.copies[i].as_path();
                let nested = copy.resolved.as_deref().is_some_and(|path| path != donor);
                out.push(Replacement {
                    start,
                    end: region.end.min(copy.size),
                    donor,
                    member: nested.then_some(file_member),
                });
            }
            start = region.end;
        }
        out
    };

    let measure = |included: &[bool]| -> R<Mpeg2Metrics> {
        let reps = build_replacements(plan, included);
        let stream = StreamPlan {
            size: plan.size,
            replacements: &reps,
        };
        inspect_media_metrics_planned(source_path, &stream, policy)
    };

    let mut accepted = vec![false; plan.regions.len()];
    let baseline = measure(&accepted)?;
    if baseline.is_cleanly_playable() {
        return Ok(());
    }

    if pending.len() == 1 {
        accepted[pending[0]] = true;
        let single_metrics = measure(&accepted)?;
        if !single_metrics.strictly_improves_over(&baseline) {
            return Ok(());
        }
    } else {
        // Pass 1: greedy per-region verification so independent good repairs
        // are accepted even when another region in the same candidate is
        // corrupt and must be rejected.
        let mut current = baseline;
        let mut remaining = Vec::new();
        for &idx in &pending {
            accepted[idx] = true;
            let trial = measure(&accepted)?;
            if trial.strictly_improves_over(&current) {
                current = trial;
            } else {
                accepted[idx] = false;
                remaining.push(idx);
            }
        }
        // Pass 2: if a coupled damaged GOP spans multiple regions that only
        // improve decode together, test their union and run leave-one-out
        // pruning so every kept region is strictly necessary.
        if remaining.len() >= 2 && !current.is_cleanly_playable() {
            let mut trial_set = accepted.clone();
            for &idx in &remaining {
                trial_set[idx] = true;
            }
            let coupled = measure(&trial_set)?;
            if coupled.strictly_improves_over(&current) {
                let mut best = coupled;
                for &idx in &remaining {
                    trial_set[idx] = false;
                    let without = measure(&trial_set)?;
                    if without.is_at_least_as_good_as(&best) {
                        best = without;
                    } else {
                        trial_set[idx] = true;
                    }
                }
                accepted = trial_set;
            }
        }
    }

    let mut promoted = false;
    for (idx, &keep) in accepted.iter().enumerate() {
        if keep {
            if let Decision::Unrecoverable(UnrecoverableKind::UnprovenSingle(cand_idx)) =
                plan.regions[idx].decision
            {
                plan.regions[idx].decision = Decision::Repaired(cand_idx, Proof::MediaDecode);
                promoted = true;
            }
        }
    }
    if promoted {
        plan.coalesce_regions();
        plan.recompute_totals(block_size);
    }
    Ok(())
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
    let preferred = preferred_io_chunk(policy);
    // Both buffers are live even if only one worker fits the remaining budget.
    let (_lease, _, bytes) = reserve_io_buffers(
        "copy_repair.compare_buffers",
        policy,
        1,
        preferred.saturating_mul(2),
        2,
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
    let preferred = preferred_io_chunk(policy);
    let (_lease, _, chunk_bytes) = reserve_io_buffers(
        "copy_repair.write_buffer",
        policy,
        1,
        preferred,
        MIN_IO_CHUNK,
    )?;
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

const fn total_key_bytes(keys: &[&str]) -> usize {
    let mut sum = 0usize;
    let mut i = 0usize;
    while i < keys.len() {
        sum += keys[i].len();
        i += 1;
    }
    sum
}

/// Exact key-string byte totals for the serialized JSON report objects.
const FILE_REPORT_KEY_BYTES: usize = total_key_bytes(&[
    "path",
    "size",
    "blocks",
    "total",
    "intact",
    "repaired",
    "unrecoverable",
    "bytes_recovered",
    "copies",
    "regions",
]);
const CANDIDATE_REPORT_KEY_BYTES: usize = total_key_bytes(&[
    "path",
    "exists",
    "kind",
    "folder",
    "size",
    "same_content",
    "agreement_percent",
    "covered_blocks",
    "sidecar_verified",
    "reason",
]);
const REGION_REPORT_KEY_BYTES: usize =
    total_key_bytes(&["start", "end", "length", "state", "proof", "from", "reason"]);

/// Each repeated report object fits one `serde_json::Map` node (at most 11
/// entries per `BTreeMap` leaf node in Rust's standard library). Charge the
/// node's key/value capacity and header plus its array element. Keys, labels,
/// paths, and explanations are accounted explicitly below.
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
        // The file object and its nested `blocks` object are both retained.
        charge(2 * REPORT_OBJECT + FILE_REPORT_KEY_BYTES)?;
        charge(file.to_string_lossy().len())?;
    }
    for copy in plan.copies.entries.iter() {
        charge(REPORT_OBJECT + CANDIDATE_REPORT_KEY_BYTES)?;
        charge(copy.candidate.path.to_string_lossy().len())?;
        charge(copy.candidate.reason.len())?;
    }
    for region in plan.regions.iter() {
        // Keys, labels and the explanation. Include the suffix even if the
        // truncated block follows a full block in this same run.
        let decision = region.decision;
        let truncated = decision
            .donor()
            .is_some_and(|i| plan.copy(i).size < region.end);
        let (prefix, suffix) = decision.explanation(truncated);
        charge(
            REPORT_OBJECT
                + REGION_REPORT_KEY_BYTES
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
    if is_dir && options.expected_sha256.is_some() {
        return Err(
            "expected_sha256 applies to a single source file; for a folder repair place per-file <file>.sha256 sidecars beside the source files"
                .into(),
        );
    }
    let mut warnings = Vec::new();
    let source_id = file_identity(&options.source);
    if options.copies.iter().any(|copy| {
        copy == &options.source
            || matches!((source_id.as_ref(), file_identity(copy).as_ref()), (Some(a), Some(b)) if a == b)
    }) {
        warnings.push("one candidate copy is the source itself".into());
    }
    let output = options
        .output
        .clone()
        .unwrap_or_else(|| options.default_output());
    let output_same_as_source = output == options.source
        || matches!(
            (source_id.as_ref(), file_identity(&output).as_ref()),
            (Some(a), Some(b)) if a == b
        );

    let mut report_lease = BudgetLease::empty();
    let mut report = if is_dir {
        run_folder(
            options,
            &output,
            output_same_as_source,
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
            output_same_as_source,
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
    report["preserved_original"] = json!(!output_same_as_source);
    report["warnings"] = json!(warnings);
    Ok(report)
}

/// The single-file repair path.
fn run_file(
    options: &Options,
    output: &Path,
    in_place: bool,
    workers: usize,
    block_size: u64,
    budget_config: BudgetConfig,
    policy: &BudgetPolicy,
    report_lease: &mut BudgetLease,
    warnings: &mut Vec<String>,
) -> R<Value> {
    let expected_source_digest = options
        .expected_sha256
        .or_else(|| read_sidecar(&options.source));
    let source_identity = file_identity(&options.source);
    let source_scan = scan_file_parallel(
        &options.source,
        block_size,
        workers,
        expected_source_digest.is_some(),
        policy,
    )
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
        source_identity.as_ref(),
        expected_source_digest,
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

    let mut plan = plan_verdicts(
        source_scan,
        scanned,
        expected_source_digest,
        block_size,
        policy,
    )?;
    let name = Path::new(options.source.file_name().unwrap_or_default());
    verify_mpeg2_single_regions(
        &options.source,
        options,
        name,
        &mut plan,
        block_size,
        policy,
    )?;
    let matched = plan.matched();
    let media_source = inspect_media_file(&options.source, &options.source, policy)?;
    if options.action == Action::Repair {
        if !matched && !plan.source_verified_intact {
            return Err(format!(
                "no candidate copy carries the same source content as {}; nothing is written",
                options.source.display()
            ));
        }
        if plan.counts[1] == 0 {
            if plan.counts[2] > 0 {
                return Err(format!(
                    "no damaged region in {} can be verified and repaired from the candidate copies; nothing is written",
                    options.source.display()
                ));
            }
            return Err(format!(
                "no damaged region in {} needed repair; nothing is written",
                options.source.display()
            ));
        }
    }
    let mut report = plan_report(&plan, None, block_size, report_lease, policy)?;
    let mut replacements = AccountedVec::new("copy_repair.replacements", policy.mode.is_yolo());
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
            in_place,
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
    in_place: bool,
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
        let expected_source_digest = read_sidecar(&source_path);
        let source_identity = file_identity(&source_path);
        let source_scan = scan_file_parallel(
            &source_path,
            block_size,
            workers,
            expected_source_digest.is_some(),
            policy,
        )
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
            source_identity.as_ref(),
            expected_source_digest,
            block_size,
            options.min_match_percent,
            workers,
            budget_config,
            policy,
        )?;
        let mut plan = plan_verdicts(
            source_scan,
            copies,
            expected_source_digest,
            block_size,
            policy,
        )?;
        verify_mpeg2_single_regions(&source_path, options, file, &mut plan, block_size, policy)?;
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
        "agreement_percent": candidate.agreement_percent,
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

#[derive(Clone, Debug, PartialEq, Eq)]
struct Mpeg2Metrics {
    decode_error: bool,
    frames: u64,
    concealed_macroblocks: u64,
    damaged_pictures: u64,
    inserted_pictures: u64,
    skipped_packets: u64,
    resynced_packets: u64,
}

impl Mpeg2Metrics {
    fn total_damage(&self) -> u64 {
        self.concealed_macroblocks
            .saturating_add(self.damaged_pictures)
            .saturating_add(self.inserted_pictures)
            .saturating_add(self.skipped_packets)
            .saturating_add(self.resynced_packets)
    }

    fn clean_frames(&self) -> u64 {
        self.frames
            .saturating_sub(self.damaged_pictures)
            .saturating_sub(self.inserted_pictures)
    }

    fn is_cleanly_playable(&self) -> bool {
        !self.decode_error && self.frames > 0 && self.total_damage() == 0
    }

    /// True iff `self` decodes valid MPEG-2 video and strictly improves
    /// measured decode integrity over `before` with zero regressions.
    fn strictly_improves_over(&self, before: &Self) -> bool {
        if before.is_cleanly_playable() || self.frames == 0 {
            return false;
        }
        if self.is_cleanly_playable() {
            return true;
        }
        if self.decode_error && !before.decode_error {
            return false;
        }
        let after_clean = self.clean_frames();
        let before_clean = before.clean_frames();
        let after_damage = self.total_damage();
        let before_damage = before.total_damage();
        if self.frames < before.frames || after_clean < before_clean {
            return false;
        }
        if !self.decode_error && before.decode_error && after_damage <= before_damage {
            return true;
        }
        (after_clean > before_clean && after_damage <= before_damage)
            || (after_damage < before_damage)
            || (self.frames > before.frames && after_damage <= before_damage)
    }

    fn is_at_least_as_good_as(&self, other: &Self) -> bool {
        if other.is_cleanly_playable() {
            return self.is_cleanly_playable();
        }
        if self.is_cleanly_playable() {
            return true;
        }
        (!self.decode_error || other.decode_error)
            && self.frames >= other.frames
            && self.clean_frames() >= other.clean_frames()
            && self.total_damage() <= other.total_damage()
    }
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
            if let Err(err) =
                self.lease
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

    fn finish_metrics(mut self) -> (Mpeg2Metrics, Option<String>) {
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
        let metrics = Mpeg2Metrics {
            decode_error: self.decode_error.is_some(),
            frames: self.frames as u64,
            concealed_macroblocks: damage.concealed_macroblocks,
            damaged_pictures: damage.damaged_pictures,
            inserted_pictures: damage.inserted_pictures,
            skipped_packets: damage.skipped_packets,
            resynced_packets: damage.resynced_packets,
        };
        (metrics, self.decode_error)
    }

    fn finish(self) -> Value {
        let (metrics, decode_error) = self.finish_metrics();
        let mut media = json!({
            "kind": "mpeg2",
            "playable": metrics.is_cleanly_playable(),
            "frames": metrics.frames,
            "concealed_macroblocks": metrics.concealed_macroblocks,
            "damaged_pictures": metrics.damaged_pictures,
            "inserted_pictures": metrics.inserted_pictures,
            "skipped_packets": metrics.skipped_packets,
            "resynced_packets": metrics.resynced_packets,
        });
        if let Some(error) = decode_error {
            media["error"] = json!(error);
        }
        media
    }
}

fn non_mpeg2_report() -> Value {
    json!({
        "kind": "byte-level",
        "playable": null,
        "note": "the built-in decoder covers MPEG-2 video; this file is checked at the comparison block level only",
    })
}

/// Inspect one media file on disk by streaming bounded chunks through the
/// built-in resilient MPEG-2 decoder.
fn inspect_media_file(ext_path: &Path, file_path: &Path, policy: &BudgetPolicy) -> R<Value> {
    if !is_mpeg2_path(ext_path) {
        return Ok(non_mpeg2_report());
    }
    let preferred = preferred_io_chunk(policy);
    let (_lease, _, chunk_bytes) = reserve_io_buffers(
        "copy_repair.inspect_buffer",
        policy,
        1,
        preferred,
        MIN_IO_CHUNK,
    )?;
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
    let preferred = preferred_io_chunk(policy);
    let (_lease, _, chunk_bytes) = reserve_io_buffers(
        "copy_repair.inspect_buffer",
        policy,
        1,
        preferred,
        MIN_IO_CHUNK,
    )?;
    let mut inspector = Mpeg2Inspector::new(policy.mode.is_yolo());
    stream_planned_bytes(source_path, plan, chunk_bytes, |slice| {
        inspector.push_chunk(slice)
    })?;
    Ok(inspector.finish())
}

fn inspect_media_metrics_planned(
    source_path: &Path,
    plan: &StreamPlan<'_>,
    policy: &BudgetPolicy,
) -> R<Mpeg2Metrics> {
    let preferred = preferred_io_chunk(policy);
    let (_lease, _, chunk_bytes) = reserve_io_buffers(
        "copy_repair.inspect_buffer",
        policy,
        1,
        preferred,
        MIN_IO_CHUNK,
    )?;
    let mut inspector = Mpeg2Inspector::new(policy.mode.is_yolo());
    stream_planned_bytes(source_path, plan, chunk_bytes, |slice| {
        inspector.push_chunk(slice)
    })?;
    Ok(inspector.finish_metrics().0)
}

/// The operation entry point: parse one request, run the repair, and answer
/// with the full report.
pub fn operation(request: &Value) -> R<Value> {
    let options = Options::parse(request)?;
    run(&options)
}

#[cfg(test)]
mod tests;
