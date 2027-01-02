//! Completion actions for the watch-folder conversion queue.
//!
//! When the conversion queue reaches a terminal state the user may have asked
//! for the computer to sleep or shut down after a countdown. The policy is an
//! explicit opt-in: the built-in default power action is `none`, which adds
//! nothing to queue responses, files or receipts. Everything else is durable
//! and crash-safe:
//!
//! - `<data home>/queue-completion/pending.json` is the active countdown
//!   notice (id, power, countdown length, deadline, phase).
//! - `owner.lock` is held by the one live countdown for its whole duration; a
//!   crashed owner releases it, leaving a stale notice that `cancel` reaps.
//! - `state.lock` serializes the short state transactions (claim, cancel,
//!   finish) so two processes never interleave them.
//! - `receipts.jsonl` is an append-only log: skipped_failed_jobs, cancelled,
//!   issued and failed receipts.
//!
//! The `backend` policy field selects the OS action backend: `os` calls
//! [`disc_os_ffi::power::request_power`], `simulated` records the request
//! without touching the machine, so tests never sleep or shut the computer
//! down.

use std::{
    collections::BTreeMap,
    fs,
    io::{BufRead, BufReader, Read, Seek, SeekFrom, Write},
    path::PathBuf,
    sync::atomic::{AtomicBool, Ordering},
    thread,
    time::{Duration, SystemTime, UNIX_EPOCH},
};

use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use crate::disc::R;
use crate::settings_registry::SettingValue;

pub const OPERATION: &str = "conversion_queue_completion_actions";

const STORE_DIR: &str = "queue-completion";
const PENDING_FILE: &str = "pending.json";
const STATE_LOCK: &str = "state.lock";
const OWNER_LOCK: &str = "owner.lock";
const RECEIPTS_FILE: &str = "receipts.jsonl";

/// Default countdown before issuing an OS power request: 60 seconds, matching
/// the `+1` minute default delay of the POSIX/Linux `shutdown(8)` manual
/// specification ("If no time argument is specified, `+1` is implied") and the
/// `conversion_queue_completion_actions` default in `src/settings_registry.rs`.
/// This is a user-configurable default, not a bound.
const DEFAULT_COUNTDOWN_SECONDS: u64 = 60;

/// Polling slice while waiting out a countdown so cancellation notices and
/// stop flags are observed promptly: 200 ms, matching the conversion queue's
/// filesystem signal polling interval in `src/queue.rs` (`Job::check`,
/// `Duration::from_millis(200)`) and `src/radio_catalog/scheduler.rs`.
const COUNTDOWN_STEP: Duration = Duration::from_millis(200);

/// Milliseconds per second per the International System of Units (BIPM SI
/// Brochure, 1 s = 1,000 ms).
const MILLIS_PER_SECOND: u64 = 1_000;

/// Number of concurrent resident memory pools active while streaming receipt
/// history: (1) the scratch I/O chunk buffer and (2) the accumulated parsed
/// receipt page. Used to split a tight active R16 memory ceiling evenly so the
/// scratch I/O buffer never crowds out parsed receipt output.
const STREAM_MEMORY_POOLS: u64 = 2;

const POLICY_FIELDS: [&str; 4] = ["power", "countdown_seconds", "failed_jobs", "backend"];

const PHASE_COUNTING: &str = "counting";
const PHASE_ISSUING: &str = "issuing";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Power {
    None,
    Sleep,
    Shutdown,
}

impl Power {
    fn name(self) -> &'static str {
        match self {
            Power::None => "none",
            Power::Sleep => "sleep",
            Power::Shutdown => "shutdown",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FailedJobs {
    Skip,
    Proceed,
}

impl FailedJobs {
    fn name(self) -> &'static str {
        match self {
            FailedJobs::Skip => "skip",
            FailedJobs::Proceed => "proceed",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Backend {
    Os,
    Simulated,
}

impl Backend {
    fn name(self) -> &'static str {
        match self {
            Backend::Os => "os",
            Backend::Simulated => "simulated",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Policy {
    pub power: Power,
    pub countdown_seconds: u64,
    pub failed_jobs: FailedJobs,
    pub backend: Backend,
}

impl Default for Policy {
    fn default() -> Self {
        Self {
            power: Power::None,
            countdown_seconds: DEFAULT_COUNTDOWN_SECONDS,
            failed_jobs: FailedJobs::Skip,
            backend: Backend::Os,
        }
    }
}

impl Policy {
    fn json(self) -> Value {
        json!({
            "power": self.power.name(),
            "countdown_seconds": self.countdown_seconds,
            "failed_jobs": self.failed_jobs.name(),
            "backend": self.backend.name(),
        })
    }
}

fn describe(value: &Value) -> String {
    match value {
        Value::String(text) => format!("\"{text}\""),
        other => other.to_string(),
    }
}

fn parse_power(value: &Value) -> R<Power> {
    match value.as_str() {
        Some("none") => Ok(Power::None),
        Some("sleep") => Ok(Power::Sleep),
        Some("shutdown") => Ok(Power::Shutdown),
        _ => Err(format!(
            "The completion power action must be none, sleep or shutdown, not {}",
            describe(value)
        )),
    }
}

fn parse_countdown(value: &Value) -> R<u64> {
    match value.as_u64() {
        Some(seconds) => Ok(seconds),
        None => Err(format!(
            "The completion countdown must be a non-negative whole number of seconds, not {}",
            describe(value)
        )),
    }
}

fn parse_failed_jobs(value: &Value) -> R<FailedJobs> {
    match value.as_str() {
        Some("skip") => Ok(FailedJobs::Skip),
        Some("proceed") => Ok(FailedJobs::Proceed),
        _ => Err(format!(
            "The failed-jobs policy must be skip or proceed, not {}",
            describe(value)
        )),
    }
}

fn parse_backend(value: &Value) -> R<Backend> {
    match value.as_str() {
        Some("os") => Ok(Backend::Os),
        Some("simulated") => Ok(Backend::Simulated),
        _ => Err(format!(
            "The completion backend must be os or simulated, not {}",
            describe(value)
        )),
    }
}

/// The effective policy of a merged request document. The merge always
/// supplies the four policy fields (built-in defaults first, saved settings
/// next, explicit request fields last), but absent keys fall back to the
/// defaults so a partial document is still honoured.
pub fn policy_from_request(fields: &Value) -> R<Policy> {
    let defaults = Policy::default();
    Ok(Policy {
        power: match fields.get("power") {
            Some(value) => parse_power(value)?,
            None => defaults.power,
        },
        countdown_seconds: match fields.get("countdown_seconds") {
            Some(value) => parse_countdown(value)?,
            None => defaults.countdown_seconds,
        },
        failed_jobs: match fields.get("failed_jobs") {
            Some(value) => parse_failed_jobs(value)?,
            None => defaults.failed_jobs,
        },
        backend: match fields.get("backend") {
            Some(value) => parse_backend(value)?,
            None => defaults.backend,
        },
    })
}

/// Validate a saved settings document for this operation: only the four
/// policy fields may be saved, and each must carry a valid value. Request
/// fields such as action and id are refused by the generic saved-default
/// rules before this runs.
pub fn validate_defaults(document: &Value) -> R<()> {
    let Some(fields) = document.as_object() else {
        return Err("The completion policy must be a JSON object".into());
    };
    for key in fields.keys() {
        if !POLICY_FIELDS.contains(&key.as_str()) {
            return Err(format!(
                "Only power, countdown_seconds, failed_jobs and backend are saved as completion defaults, not \"{key}\""
            ));
        }
    }
    if let Some(value) = fields.get("power") {
        parse_power(value)?;
    }
    if let Some(value) = fields.get("countdown_seconds") {
        parse_countdown(value)?;
    }
    if let Some(value) = fields.get("failed_jobs") {
        parse_failed_jobs(value)?;
    }
    if let Some(value) = fields.get("backend") {
        parse_backend(value)?;
    }
    Ok(())
}

/// Refusal diagnostics for a rejected request: every field the request
/// carries must name a real action and a valid value.
pub fn validate_request_fields(request: &Value) -> R<()> {
    let Some(fields) = request.as_object() else {
        return Ok(());
    };
    if let Some(action) = fields.get("action") {
        match action.as_str() {
            Some("status" | "configure" | "start" | "cancel") => {}
            _ => {
                return Err(format!(
                    "Unknown conversion queue completion action {}; use status, configure, start or cancel",
                    describe(action)
                ))
            }
        }
    }
    for (key, value) in fields {
        match key.as_str() {
            "power" => {
                parse_power(value)?;
            }
            "countdown_seconds" => {
                parse_countdown(value)?;
            }
            "failed_jobs" => {
                parse_failed_jobs(value)?;
            }
            "backend" => {
                parse_backend(value)?;
            }
            "id" => {
                if value.as_u64().is_none() {
                    return Err(format!(
                        "The completion request id must be a whole number, not {}",
                        describe(value)
                    ));
                }
            }
            "offset" => {
                if !value.is_null() && value.as_u64().is_none() {
                    return Err(format!(
                        "The completion receipt offset must be a non-negative whole number, not {}",
                        describe(value)
                    ));
                }
            }
            "limit" => {
                if !value.is_null() && value.as_u64().is_none() {
                    return Err(format!(
                        "The completion receipt limit must be a non-negative whole number, not {}",
                        describe(value)
                    ));
                }
            }
            _ => {}
        }
    }
    Ok(())
}

fn now_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| u64::try_from(d.as_millis()).unwrap_or(u64::MAX))
        .unwrap_or(0)
}

/// Compute the epoch-millisecond deadline for a countdown, saturating only at
/// the `u64::MAX` representational ceiling of millisecond timestamps.
fn deadline_from(started_ms: u64, countdown_seconds: u64) -> u64 {
    started_ms.saturating_add(countdown_seconds.saturating_mul(MILLIS_PER_SECOND))
}

/// Estimate the resident heap and stack footprint of one parsed JSON receipt
/// value using Rust's exact `size_of` and collection capacities so R16 memory
/// reservations account for parsed in-memory structures rather than raw line
/// lengths alone.
fn value_memory_bytes(value: &Value) -> u64 {
    let base = std::mem::size_of::<Value>() as u64;
    match value {
        Value::Null | Value::Bool(_) | Value::Number(_) => base,
        Value::String(text) => base.saturating_add(text.capacity() as u64),
        Value::Array(items) => items.iter().fold(
            base.saturating_add((items.capacity() * std::mem::size_of::<Value>()) as u64),
            |acc, item| acc.saturating_add(value_memory_bytes(item)),
        ),
        Value::Object(map) => map.iter().fold(base, |acc, (key, val)| {
            acc.saturating_add(std::mem::size_of::<String>() as u64)
                .saturating_add(key.capacity() as u64)
                .saturating_add(value_memory_bytes(val))
        }),
    }
}

/// Remaining host memory headroom under the active R16 `BudgetPolicy`,
/// accounting for resident modules and concurrent dispatch reservations
/// without probing GPU/NPU drivers.
fn current_host_headroom(policy: &crate::memory_budget::BudgetPolicy) -> u64 {
    let ceiling = policy.system_ceiling();
    if policy.mode.is_yolo() || ceiling == crate::memory_budget::UNBOUNDED_CEILING {
        return crate::memory_budget::UNBOUNDED_CEILING;
    }
    let status = crate::memory_budget::cached_shared_status();
    let resident_host = status.resident_system.saturating_add(if status.unified {
        status.resident_accelerator
    } else {
        0
    });
    let used = resident_host.saturating_add(crate::memory_budget::shared_reserved_host_bytes());
    ceiling.saturating_sub(used)
}

/// Choose a streaming I/O chunk size derived from the active R16
/// `memory_budget::BudgetPolicy` (`runtime_limits().io_chunk_bytes` and
/// remaining `system_ceiling()` headroom), never exceeding `file_len` or
/// crowding out the parsed receipt page when a tight memory ceiling is
/// configured.
fn streaming_chunk_bytes(
    policy: &crate::memory_budget::BudgetPolicy,
    headroom: u64,
    file_len: u64,
) -> usize {
    let io_chunk = policy.runtime_limits().io_chunk_bytes as u64;
    let window = if policy.mode.is_yolo() || headroom == crate::memory_budget::UNBOUNDED_CEILING {
        io_chunk
    } else {
        io_chunk.min((headroom / STREAM_MEMORY_POOLS).max(1))
    };
    file_len.min(window).max(1) as usize
}

/// Stream non-empty lines from the end of a file backward in fixed-size chunks
/// so newest-first receipt pagination never loads the whole log into memory.
struct RevLineReader {
    file: fs::File,
    pos: u64,
    chunk: Vec<u8>,
    chunk_start: usize,
    chunk_end: usize,
    pending_rev: Vec<u8>,
    line_cap: u64,
    mode_label: &'static str,
}

impl RevLineReader {
    fn new(
        file: fs::File,
        file_len: u64,
        chunk_size: usize,
        line_cap: u64,
        mode_label: &'static str,
    ) -> Self {
        Self {
            file,
            pos: file_len,
            chunk: vec![0u8; chunk_size],
            chunk_start: 0,
            chunk_end: 0,
            pending_rev: Vec::new(),
            line_cap,
            mode_label,
        }
    }

    fn finish_pending_line(&mut self, out: &mut Vec<u8>) -> bool {
        out.clear();
        if self.pending_rev.is_empty() {
            return false;
        }
        if self.pending_rev.iter().all(|b| b.is_ascii_whitespace()) {
            self.pending_rev.clear();
            return false;
        }
        out.extend(self.pending_rev.iter().rev().copied());
        self.pending_rev.clear();
        true
    }

    /// Read the next non-empty line in reverse (newest-first) order into `out`.
    /// Returns `Ok(false)` once the beginning of the file is reached.
    fn next_line(&mut self, out: &mut Vec<u8>) -> R<bool> {
        loop {
            while self.chunk_end > self.chunk_start {
                self.chunk_end -= 1;
                let byte = self.chunk[self.chunk_end];
                if byte == b'\n' {
                    if self.finish_pending_line(out) {
                        return Ok(true);
                    }
                } else {
                    if (self.pending_rev.len() as u64) >= self.line_cap {
                        return Err(format!(
                            "Receipt line exceeds the active memory budget ({} bytes in {} mode)",
                            self.line_cap, self.mode_label
                        ));
                    }
                    self.pending_rev.push(byte);
                }
            }
            if self.pos == 0 {
                return Ok(self.finish_pending_line(out));
            }
            let to_read = self.pos.min(self.chunk.len() as u64) as usize;
            self.pos -= to_read as u64;
            self.file
                .seek(SeekFrom::Start(self.pos))
                .map_err(|e| format!("Seek receipts: {e}"))?;
            self.file
                .read_exact(&mut self.chunk[..to_read])
                .map_err(|e| format!("Read receipts: {e}"))?;
            self.chunk_start = 0;
            self.chunk_end = to_read;
        }
    }
}

struct ReceiptPage {
    receipts: Vec<Value>,
    offset: u64,
    limit: Option<u64>,
    has_more: bool,
    next_offset: Option<u64>,
    memory_limited: bool,
    receipt_error: Option<String>,
}

impl ReceiptPage {
    fn empty(offset: u64, limit: Option<u64>) -> Self {
        Self {
            receipts: Vec::new(),
            offset,
            limit,
            has_more: false,
            next_offset: None,
            memory_limited: false,
            receipt_error: None,
        }
    }

    fn with_error(offset: u64, limit: Option<u64>, error: String) -> Self {
        Self {
            receipt_error: Some(error),
            ..Self::empty(offset, limit)
        }
    }
}

#[derive(Debug, Deserialize, Serialize)]
struct Notice {
    id: u64,
    power: String,
    countdown_seconds: u64,
    started_ms: u64,
    deadline_ms: u64,
    phase: String,
    #[serde(default)]
    counts: BTreeMap<String, usize>,
}

impl Notice {
    fn json(&self) -> Value {
        json!({
            "id": self.id,
            "power": self.power,
            "countdown_seconds": self.countdown_seconds,
            "started_ms": self.started_ms,
            "deadline_ms": self.deadline_ms,
            "phase": self.phase,
            "counts": self.counts,
        })
    }
}

/// The durable store of one completion-queue data home. Every public entry
/// point resolves the home directory; the internals take the store directly
/// so unit tests can drive them against a temporary directory.
pub struct Store {
    dir: PathBuf,
}

impl Store {
    fn home() -> R<Self> {
        Ok(Self {
            dir: crate::queue::home().join(STORE_DIR),
        })
    }

    #[cfg(test)]
    fn at(dir: PathBuf) -> Self {
        Self { dir }
    }

    fn pending_path(&self) -> PathBuf {
        self.dir.join(PENDING_FILE)
    }

    fn receipts_path(&self) -> PathBuf {
        self.dir.join(RECEIPTS_FILE)
    }

    fn open_lock(&self, name: &str) -> R<fs::File> {
        fs::create_dir_all(&self.dir).map_err(|e| format!("Create {}: {e}", self.dir.display()))?;
        let path = self.dir.join(name);
        fs::OpenOptions::new()
            .create(true)
            .write(true)
            .open(&path)
            .map_err(|e| format!("Open {}: {e}", path.display()))
    }

    fn read_pending(&self) -> R<Option<Notice>> {
        match fs::read(self.pending_path()) {
            Ok(bytes) => {
                let notice: Notice = serde_json::from_slice(&bytes)
                    .map_err(|e| format!("Read {}: {e}", self.pending_path().display()))?;
                Ok(Some(notice))
            }
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(None),
            Err(e) => Err(format!("Read {}: {e}", self.pending_path().display())),
        }
    }

    fn write_pending(&self, notice: &Notice) -> R<()> {
        let bytes = serde_json::to_vec_pretty(notice).map_err(|e| e.to_string())?;
        fs::write(self.pending_path(), bytes)
            .map_err(|e| format!("Write {}: {e}", self.pending_path().display()))
    }

    fn remove_pending(&self) -> R<bool> {
        match fs::remove_file(self.pending_path()) {
            Ok(()) => Ok(true),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(false),
            Err(e) => Err(format!("Remove {}: {e}", self.pending_path().display())),
        }
    }

    /// One short transaction under the state lock.
    fn with_state<T>(&self, run: impl FnOnce() -> R<T>) -> R<T> {
        let file = self.open_lock(STATE_LOCK)?;
        let _guard = file
            .lock()
            .map_err(|e| format!("Lock {}: {e}", self.dir.join(STATE_LOCK).display()))?;
        run()
    }

    fn append_receipt(&self, receipt: &Value) -> R<()> {
        fs::create_dir_all(&self.dir).map_err(|e| format!("Create {}: {e}", self.dir.display()))?;
        let line = serde_json::to_string(receipt).map_err(|e| e.to_string())?;
        let mut file = fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(self.receipts_path())
            .map_err(|e| format!("Open {}: {e}", self.receipts_path().display()))?;
        writeln!(file, "{line}")
            .map_err(|e| format!("Append {}: {e}", self.receipts_path().display()))
    }

    /// Record a descriptive completion receipt without ever letting a
    /// bookkeeping write failure hide or overwrite the actual conversion or
    /// completion outcome. Any failure is attached as a scoped `receipt_error`.
    fn record_receipt(&self, receipt: &Value, result: &mut Value) {
        if let Err(error) = self.append_receipt(receipt) {
            if let Some(map) = result.as_object_mut() {
                map.insert("receipt_error".into(), json!(error));
            }
        }
    }

    /// Stream one newest-first page of receipts from `receipts.jsonl` without
    /// loading the entire file into memory, without deleting receipts, and
    /// strictly honoring the active R16 memory budget (`Standard`,
    /// `Performance`, or `YOLO`).
    fn receipts_page(&self, offset: u64, limit: Option<u64>) -> ReceiptPage {
        let path = self.receipts_path();
        let file = match fs::File::open(&path) {
            Ok(file) => file,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                return ReceiptPage::empty(offset, limit);
            }
            Err(e) => {
                return ReceiptPage::with_error(
                    offset,
                    limit,
                    format!("Open {}: {e}", path.display()),
                );
            }
        };
        let file_len = match file.metadata() {
            Ok(meta) => {
                if !meta.is_file() {
                    return ReceiptPage::with_error(
                        offset,
                        limit,
                        format!("Open {}: path is not a regular file", path.display()),
                    );
                }
                meta.len()
            }
            Err(e) => {
                return ReceiptPage::with_error(
                    offset,
                    limit,
                    format!("Read {}: {e}", path.display()),
                );
            }
        };
        if file_len == 0 {
            return ReceiptPage::empty(offset, limit);
        }

        let policy = crate::memory_budget::shared_system_policy();
        let headroom = current_host_headroom(&policy);
        let chunk_size = streaming_chunk_bytes(&policy, headroom, file_len);
        let mut lease =
            match crate::memory_budget::reserve_dispatch(&policy, chunk_size as u64, None) {
                Ok(lease) => lease,
                Err(error) => {
                    return ReceiptPage {
                        receipts: Vec::new(),
                        offset,
                        limit,
                        has_more: true,
                        next_offset: None,
                        memory_limited: true,
                        receipt_error: Some(format!("Read {}: {error}", path.display())),
                    };
                }
            };

        let line_cap =
            if policy.mode.is_yolo() || headroom == crate::memory_budget::UNBOUNDED_CEILING {
                u64::MAX
            } else {
                headroom.saturating_sub(chunk_size as u64).max(1)
            };
        let mut reader =
            RevLineReader::new(file, file_len, chunk_size, line_cap, policy.mode.label());
        let mut line = Vec::new();
        let mut skipped = 0u64;
        let mut receipts = Vec::new();
        let mut has_more = false;
        let mut memory_limited = false;
        let mut receipt_error = None;

        loop {
            match reader.next_line(&mut line) {
                Ok(false) => break,
                Ok(true) => {}
                Err(error) => {
                    receipt_error = Some(format!("Read {}: {error}", path.display()));
                    if error.contains("memory budget") {
                        memory_limited = true;
                        has_more = true;
                    }
                    break;
                }
            }
            if skipped < offset {
                skipped += 1;
                continue;
            }
            if let Some(max_items) = limit {
                if (receipts.len() as u64) >= max_items {
                    has_more = true;
                    break;
                }
            }
            let value: Value = match serde_json::from_slice(&line) {
                Ok(value) => value,
                Err(e) => {
                    receipt_error = Some(format!("Read {}: {e}", path.display()));
                    break;
                }
            };
            let item_bytes = value_memory_bytes(&value);
            if let Err(error) = lease.reserve_more_host(&policy, item_bytes) {
                memory_limited = true;
                has_more = true;
                if receipts.is_empty() {
                    receipt_error = Some(format!(
                        "Receipt at offset {offset} exceeds the active memory budget: {error}"
                    ));
                }
                break;
            }
            receipts.push(value);
        }

        let next_offset = if has_more && !receipts.is_empty() {
            Some(offset.saturating_add(receipts.len() as u64))
        } else {
            None
        };
        drop(lease);
        ReceiptPage {
            receipts,
            offset,
            limit,
            has_more,
            next_offset,
            memory_limited,
            receipt_error,
        }
    }

    #[cfg(test)]
    fn receipts(&self) -> R<Vec<Value>> {
        let page = self.receipts_page(0, None);
        if let Some(error) = page.receipt_error {
            return Err(error);
        }
        Ok(page.receipts)
    }

    /// The highest id already used by a notice or a receipt, plus one, so ids
    /// stay unique across crashes and concurrent processes. Streams
    /// `receipts.jsonl` in O(1) memory bounded by the active R16 policy.
    fn next_id(&self) -> R<u64> {
        let mut highest = 0u64;
        if let Some(notice) = self.read_pending()? {
            highest = highest.max(notice.id);
        }
        let Ok(file) = fs::File::open(self.receipts_path()) else {
            return Ok(highest.saturating_add(1));
        };
        let Ok(meta) = file.metadata() else {
            return Ok(highest.saturating_add(1));
        };
        if !meta.is_file() {
            return Ok(highest.saturating_add(1));
        }
        let file_len = meta.len();
        if file_len == 0 {
            return Ok(highest.saturating_add(1));
        }
        let policy = crate::memory_budget::shared_system_policy();
        let headroom = current_host_headroom(&policy);
        let buf_cap = streaming_chunk_bytes(&policy, headroom, file_len);
        let line_cap =
            if policy.mode.is_yolo() || headroom == crate::memory_budget::UNBOUNDED_CEILING {
                u64::MAX
            } else {
                headroom.saturating_sub(buf_cap as u64).max(1)
            };
        let mut reader = BufReader::with_capacity(buf_cap, file);
        let mut line = Vec::new();
        loop {
            line.clear();
            let read = match reader.by_ref().take(line_cap).read_until(b'\n', &mut line) {
                Ok(n) => n,
                Err(_) => break,
            };
            if read == 0 {
                break;
            }
            if line.ends_with(b"\n") || (read as u64) < line_cap {
                if let Ok(value) = serde_json::from_slice::<Value>(&line) {
                    if let Some(id) = value.get("id").and_then(Value::as_u64) {
                        highest = highest.max(id);
                    }
                }
            } else {
                // Line exceeded `line_cap` without a newline; discard the tail
                // in O(1) memory using the reader's internal buffer.
                loop {
                    match reader.fill_buf() {
                        Ok([]) | Err(_) => break,
                        Ok(avail) => {
                            if let Some(pos) = avail.iter().position(|&b| b == b'\n') {
                                reader.consume(pos + 1);
                                break;
                            }
                            let len = avail.len();
                            reader.consume(len);
                        }
                    }
                }
            }
        }
        Ok(highest.saturating_add(1))
    }

    fn start_countdown(
        &self,
        notice: &Notice,
        backend: Backend,
        cancel: Option<&AtomicBool>,
    ) -> R<Value> {
        let owner = self.open_lock(OWNER_LOCK)?;
        match owner.try_lock() {
            Ok(()) => {}
            Err(fs::TryLockError::WouldBlock) => {
                let pending = self.read_pending()?;
                return Ok(json!({
                    "id": pending.as_ref().map_or(0, |notice| notice.id),
                    "outcome": "already_running",
                }));
            }
            Err(fs::TryLockError::Error(e)) => return Err(format!("lock owner: {e}")),
        }
        // The owner lock is held for the whole countdown; the notice is the
        // durable record of it.
        self.write_pending(notice)?;
        let result = self.countdown(notice, backend, cancel);
        drop(owner);
        result
    }

    /// Wait out the countdown, then issue the power request. The caller holds
    /// the owner lock; a cancellation removes the notice (or sets the stop
    /// flag) and this loop observes it within one step.
    fn countdown(
        &self,
        notice: &Notice,
        backend: Backend,
        cancel: Option<&AtomicBool>,
    ) -> R<Value> {
        let mut cancelled = false;
        loop {
            if cancel.is_some_and(|flag| flag.load(Ordering::Relaxed)) {
                cancelled = true;
                break;
            }
            let now = now_ms();
            if now >= notice.deadline_ms {
                break;
            }
            if !self.pending_path().exists() {
                cancelled = true;
                break;
            }
            // `now < notice.deadline_ms` is guaranteed above, so `remaining >= 1`.
            // Sleep until the earlier of the next poll slice or the deadline.
            let remaining = notice.deadline_ms - now;
            thread::sleep(COUNTDOWN_STEP.min(Duration::from_millis(remaining)));
        }

        if cancelled {
            self.with_state(|| self.remove_pending().map(|_| ()))?;
            let mut result = json!({
                "id": notice.id,
                "power": notice.power,
                "outcome": "cancelled",
                "backend": backend.name(),
                "deadline_ms": notice.deadline_ms,
            });
            self.record_receipt(
                &json!({
                    "receipt": "cancelled",
                    "id": notice.id,
                    "power": notice.power,
                    "backend": backend.name(),
                    "by": "owner",
                    "at_ms": now_ms(),
                    "counts": notice.counts,
                }),
                &mut result,
            );
            return Ok(result);
        }

        // The deadline passed. Claim the notice under the state lock and move
        // it to the issuing phase, so a concurrent cancel either reaped it
        // first (reported as cancelled) or finds the request already issued.
        let claimed = self.with_state(|| {
            let pending = self.read_pending()?;
            let Some(mut pending) = pending else {
                return Ok(None);
            };
            pending.phase = PHASE_ISSUING.to_owned();
            self.write_pending(&pending)?;
            Ok(Some(pending))
        })?;
        let outcome = match claimed {
            None => {
                let mut result = json!({
                    "id": notice.id,
                    "power": notice.power,
                    "outcome": "cancelled",
                    "backend": backend.name(),
                    "deadline_ms": notice.deadline_ms,
                });
                self.record_receipt(
                    &json!({
                        "receipt": "cancelled",
                        "id": notice.id,
                        "power": notice.power,
                        "backend": backend.name(),
                        "by": "owner",
                        "at_ms": now_ms(),
                        "counts": notice.counts,
                    }),
                    &mut result,
                );
                result
            }
            Some(notice) => {
                let issued = match backend {
                    Backend::Simulated => Ok(()),
                    Backend::Os => disc_os_ffi::power::request_power_cancellable(
                        notice.power == "sleep",
                        &|| cancel.is_some_and(|flag| flag.load(Ordering::Acquire)),
                    ),
                };
                let (outcome, error) = match issued {
                    Ok(()) => ("issued", None),
                    Err(e) => ("failed", Some(e)),
                };
                self.with_state(|| self.remove_pending())?;
                let mut result = json!({
                    "id": notice.id,
                    "power": notice.power,
                    "outcome": outcome,
                    "backend": backend.name(),
                    "deadline_ms": notice.deadline_ms,
                });
                if let (Some(error), Some(map)) = (error.as_deref(), result.as_object_mut()) {
                    map.insert("error".into(), json!(error));
                }
                self.record_receipt(
                    &json!({
                        "receipt": outcome,
                        "id": notice.id,
                        "power": notice.power,
                        "backend": backend.name(),
                        "error": error,
                        "by": "owner",
                        "at_ms": now_ms(),
                        "counts": notice.counts,
                    }),
                    &mut result,
                );
                result
            }
        };
        Ok(outcome)
    }

    fn cancel_notice(&self, wanted: Option<u64>) -> R<Value> {
        let notice = self.with_state(|| {
            let pending = self.read_pending()?;
            let Some(notice) = pending else {
                return Err("No completion countdown is pending".into());
            };
            if let Some(wanted) = wanted {
                if wanted != notice.id {
                    return Err(format!(
                        "The pending completion countdown is id {}, not {wanted}",
                        notice.id
                    ));
                }
            }
            if notice.phase == PHASE_ISSUING {
                return Err(format!(
                    "The completion countdown already issued its {} request; the operating system is handling it",
                    notice.power
                ));
            }
            self.remove_pending()?;
            Ok(notice)
        })?;
        let mut result = json!({
            "action": "cancel",
            "id": notice.id,
            "power": notice.power,
            "outcome": "cancelled",
        });
        // A live owner records its own cancellation when it observes the
        // removed notice; a stale (crashed) owner leaves the lock free, and
        // this request then records the cancellation itself.
        let owner = self.open_lock(OWNER_LOCK)?;
        match owner.try_lock() {
            Ok(()) => {
                self.record_receipt(
                    &json!({
                        "receipt": "cancelled",
                        "id": notice.id,
                        "power": notice.power,
                        "by": "request",
                        "at_ms": now_ms(),
                        "counts": notice.counts,
                    }),
                    &mut result,
                );
                drop(owner);
            }
            Err(fs::TryLockError::WouldBlock) => {}
            Err(fs::TryLockError::Error(e)) => return Err(format!("lock owner: {e}")),
        }
        Ok(result)
    }
}

fn counts_json(counts: &BTreeMap<&'static str, usize>) -> BTreeMap<String, usize> {
    counts
        .iter()
        .map(|(key, value)| ((*key).to_owned(), *value))
        .collect()
}

/// The saved completion policy of this data home.
fn saved_policy() -> R<Policy> {
    let settings = crate::engine_cli::runtime_settings()?;
    let text = settings.get_text(OPERATION).map_err(|e| e.to_string())?;
    let value: Value = serde_json::from_str(&text)
        .map_err(|e| format!("The saved completion policy is not valid JSON: {e}"))?;
    policy_from_request(&value)
}

fn save_policy(policy: &Policy) -> R<()> {
    let mut settings = crate::engine_cli::runtime_settings()?;
    settings
        .set_user(OPERATION, SettingValue::Text(policy.json().to_string()))
        .map_err(|e| e.to_string())?;
    settings
        .save_file(&crate::queue::home().join("studio.json"))
        .map_err(|e| e.to_string())
}

/// Evaluate the completion policy after the conversion queue reached a terminal
/// state. Returns `None` while the saved power action is `none`, so the queue
/// behaviour is unchanged; otherwise the observable outcome:
/// `queue_not_complete`, `skipped_failed_jobs`, an `already_running`
/// countdown, or the finished countdown result.
pub fn after_queue(
    counts: &BTreeMap<&'static str, usize>,
    cancel: Option<&AtomicBool>,
) -> R<Option<Value>> {
    let store = Store::home()?;
    let policy = saved_policy()?;
    if policy.power == Power::None {
        return Ok(None);
    }
    let _ = crate::engine_cli::sync_memory_budget_settings();
    let queued = counts.get("queued").copied().unwrap_or(0);
    let running = counts.get("running").copied().unwrap_or(0);
    let failed = counts.get("failed").copied().unwrap_or(0);
    if queued + running > 0 {
        return Ok(Some(json!({
            "outcome": "queue_not_complete",
            "queued": queued,
            "running": running,
            "failed": failed,
        })));
    }
    if failed > 0 && policy.failed_jobs == FailedJobs::Skip {
        let mut result = json!({
            "outcome": "skipped_failed_jobs",
            "failed": failed,
        });
        store.record_receipt(
            &json!({
                "receipt": "skipped_failed_jobs",
                "failed": failed,
                "by": "queue",
                "at_ms": now_ms(),
                "counts": counts_json(counts),
            }),
            &mut result,
        );
        return Ok(Some(result));
    }
    let id = store.next_id()?;
    let started = now_ms();
    let notice = Notice {
        id,
        power: policy.power.name().to_owned(),
        countdown_seconds: policy.countdown_seconds,
        started_ms: started,
        deadline_ms: deadline_from(started, policy.countdown_seconds),
        phase: PHASE_COUNTING.to_owned(),
        counts: counts_json(counts),
    };
    store
        .start_countdown(&notice, policy.backend, cancel)
        .map(Some)
}

/// One operation request: status (the default), configure, start or cancel.
pub fn operation(request: &Value, cancel: Option<&AtomicBool>) -> R<Value> {
    let store = Store::home()?;
    let policy = saved_policy()?;
    operation_in(&store, request, cancel, &policy)
}

fn operation_in(
    store: &Store,
    request: &Value,
    cancel: Option<&AtomicBool>,
    saved: &Policy,
) -> R<Value> {
    let action = request
        .get("action")
        .and_then(Value::as_str)
        .unwrap_or("status")
        .trim();
    match action {
        "" | "status" => {
            let offset = match request.get("offset") {
                Some(value) if !value.is_null() => value.as_u64().ok_or_else(|| {
                    format!(
                        "The completion receipt offset must be a non-negative whole number, not {}",
                        describe(value)
                    )
                })?,
                _ => 0,
            };
            let limit = match request.get("limit") {
                Some(value) if !value.is_null() => {
                    let count = value.as_u64().ok_or_else(|| {
                        format!(
                            "The completion receipt limit must be a non-negative whole number, not {}",
                            describe(value)
                        )
                    })?;
                    (count > 0).then_some(count)
                }
                _ => None,
            };
            let pending = store.read_pending()?;
            let page = store.receipts_page(offset, limit);
            let returned = page.receipts.len();
            let mut response = json!({
                "action": "status",
                "policy": saved.json(),
                "pending": pending.as_ref().map(Notice::json).unwrap_or(Value::Null),
                "receipts": page.receipts,
                "offset": page.offset,
                "limit": page.limit,
                "returned": returned,
                "has_more": page.has_more,
                "next_offset": page.next_offset,
                "memory_limited": page.memory_limited,
            });
            if let Some(error) = page.receipt_error {
                response["receipt_error"] = json!(error);
            }
            Ok(response)
        }
        "configure" => {
            // The merge supplies the saved policy plus the explicit request
            // fields, so this is a patch: absent fields keep their current
            // effective values.
            let configured = policy_from_request(request)?;
            save_policy(&configured)?;
            Ok(json!({
                "action": "configure",
                "policy": configured.json(),
            }))
        }
        "start" => {
            let policy = policy_from_request(request)?;
            if policy.power == Power::None {
                return Err(
                    "Configure a power action (sleep or shutdown) before starting the completion countdown".into(),
                );
            }
            let id = store.next_id()?;
            let started = now_ms();
            let notice = Notice {
                id,
                power: policy.power.name().to_owned(),
                countdown_seconds: policy.countdown_seconds,
                started_ms: started,
                deadline_ms: deadline_from(started, policy.countdown_seconds),
                phase: PHASE_COUNTING.to_owned(),
                counts: BTreeMap::new(),
            };
            let mut outcome = store.start_countdown(&notice, policy.backend, cancel)?;
            if let Some(map) = outcome.as_object_mut() {
                map.insert("action".into(), json!("start"));
            }
            Ok(outcome)
        }
        "cancel" => {
            let wanted = match request.get("id") {
                Some(value) if !value.is_null() => Some(
                    value.as_u64().ok_or_else(|| {
                        format!(
                            "The completion request id must be a whole number, not {}",
                            describe(value)
                        )
                    })?,
                ),
                _ => None,
            };
            store.cancel_notice(wanted)
        }
        other => Err(format!(
            "Unknown conversion queue completion action \"{other}\"; use status, configure, start or cancel"
        )),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn temp_store(tag: &str) -> (Store, PathBuf) {
        let dir = std::env::temp_dir().join(format!(
            "disc-queue-completion-{tag}-{}-{}",
            std::process::id(),
            now_ms()
        ));
        fs::create_dir_all(&dir).expect("create the test store");
        (Store::at(dir.clone()), dir)
    }

    fn start_request(power: &str, countdown: u64, backend: &str) -> Value {
        json!({
            "action": "start",
            "power": power,
            "countdown_seconds": countdown,
            "failed_jobs": "skip",
            "backend": backend,
        })
    }

    fn sleep_store(tag: &str) -> (Store, PathBuf, Value) {
        let (store, dir) = temp_store(tag);
        let request = start_request("sleep", 3_600, "simulated");
        (store, dir, request)
    }

    fn wait_for_notice(store: &Store) {
        let deadline = std::time::Instant::now() + Duration::from_secs(5);
        while !store.pending_path().exists() {
            assert!(
                std::time::Instant::now() < deadline,
                "the countdown never posted its notice"
            );
            thread::sleep(Duration::from_millis(20));
        }
    }

    #[test]
    fn policy_defaults_are_silent_and_strict() {
        let policy = Policy::default();
        assert_eq!(policy.power, Power::None);
        assert_eq!(policy.countdown_seconds, 60);
        assert_eq!(policy.failed_jobs, FailedJobs::Skip);
        assert_eq!(policy.backend, Backend::Os);

        let merged = policy_from_request(&json!({})).unwrap();
        assert_eq!(merged, policy);

        let full = json!({
            "power": "shutdown",
            "countdown_seconds": 5,
            "failed_jobs": "proceed",
            "backend": "simulated",
        });
        let parsed = policy_from_request(&full).unwrap();
        assert_eq!(parsed.power, Power::Shutdown);
        assert_eq!(parsed.countdown_seconds, 5);
        assert_eq!(parsed.failed_jobs, FailedJobs::Proceed);
        assert_eq!(parsed.backend, Backend::Simulated);

        for bad in [
            json!({"power": "hibernate"}),
            json!({"power": 3}),
            json!({"countdown_seconds": -1}),
            json!({"countdown_seconds": "soon"}),
            json!({"failed_jobs": "retry"}),
            json!({"backend": "manual"}),
        ] {
            assert!(policy_from_request(&bad).is_err(), "{bad} must be refused");
        }

        // No artificial upper cap on countdown_seconds: values above 86,400
        // and up to u64::MAX are accepted cleanly without overflow.
        for accepted in [0u64, 60, 86_400, 86_401, 1_000_000, u64::MAX] {
            let parsed = policy_from_request(&json!({"countdown_seconds": accepted})).unwrap();
            assert_eq!(parsed.countdown_seconds, accepted);
            let deadline = deadline_from(1_700_000_000_000, accepted);
            assert!(deadline >= 1_700_000_000_000);
        }
    }

    #[test]
    fn saved_documents_take_only_policy_fields() {
        validate_defaults(&json!({})).unwrap();
        validate_defaults(
            &json!({"power": "sleep", "countdown_seconds": 30, "failed_jobs": "proceed", "backend": "simulated"}),
        )
        .unwrap();
        validate_defaults(&json!({"power": "none"})).unwrap();
        for bad in [
            json!({"power": "hover"}),
            json!({"countdown_seconds": -5}),
            json!({"failed_jobs": "drop"}),
            json!({"backend": 1}),
            json!({"action": "configure"}),
            json!({"id": 1}),
            json!({"queue": "/tmp/x.json"}),
            json!([]),
        ] {
            assert!(validate_defaults(&bad).is_err(), "{bad} must be refused");
        }
    }

    #[test]
    fn request_fields_name_honest_refusals() {
        assert!(validate_request_fields(&json!({"action": "status"})).is_ok());
        assert!(
            validate_request_fields(&json!({"action": "status", "offset": 0, "limit": 25})).is_ok()
        );
        assert!(validate_request_fields(&json!({"action": "configure", "power": "sleep"})).is_ok());
        assert!(validate_request_fields(&json!({"action": "cancel", "id": 4})).is_ok());
        assert!(validate_request_fields(&json!({"action": "bogus"})).is_err());
        assert!(validate_request_fields(&json!({"power": "hover"})).is_err());
        assert!(validate_request_fields(&json!({"countdown_seconds": -1})).is_err());
        assert!(validate_request_fields(&json!({"id": "seven"})).is_err());
        assert!(validate_request_fields(&json!({"offset": -1})).is_err());
        assert!(validate_request_fields(&json!({"limit": "ten"})).is_err());
        assert!(validate_defaults(&json!({"offset": 0})).is_err());
        assert!(validate_defaults(&json!({"limit": 10})).is_err());
    }

    #[test]
    fn an_immediate_countdown_issues_and_receipts() {
        let _budget_lock = crate::memory_budget::shared_budget_test_lock();
        let (store, dir) = temp_store("immediate");
        let outcome = operation_in(
            &store,
            &start_request("shutdown", 0, "simulated"),
            None,
            &Policy::default(),
        )
        .unwrap();
        assert_eq!(outcome["action"], "start");
        assert_eq!(outcome["outcome"], "issued");
        assert_eq!(outcome["power"], "shutdown");
        assert_eq!(outcome["backend"], "simulated");
        let id = outcome["id"].as_u64().unwrap();
        assert!(id >= 1);
        assert!(
            !store.pending_path().exists(),
            "a finished countdown leaves no pending notice"
        );
        let receipts = store.receipts().unwrap();
        assert_eq!(receipts.len(), 1);
        assert_eq!(receipts[0]["receipt"], "issued");
        assert_eq!(receipts[0]["id"], id);
        assert_eq!(receipts[0]["backend"], "simulated");
        fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn start_refuses_while_the_power_action_is_none() {
        let (store, dir) = temp_store("none-start");
        let error = operation_in(
            &store,
            &json!({"action": "start"}),
            None,
            &Policy::default(),
        )
        .unwrap_err();
        assert!(
            error.contains("Configure a power action"),
            "the refusal must name the fix: {error}"
        );
        assert!(
            !store.receipts_path().exists(),
            "a refused start writes nothing"
        );
        fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn a_removed_notice_cancels_the_countdown_and_receipts() {
        let _budget_lock = crate::memory_budget::shared_budget_test_lock();
        let (store, dir, request) = sleep_store("cancel-notice");
        let store2 = Store::at(dir.clone());
        let handle = thread::spawn(move || {
            operation_in(&store2, &request, None, &Policy::default()).unwrap()
        });
        wait_for_notice(&store);
        let cancelled = store.cancel_notice(None).unwrap();
        assert_eq!(cancelled["action"], "cancel");
        assert_eq!(cancelled["outcome"], "cancelled");
        let outcome = handle.join().unwrap();
        assert_eq!(outcome["action"], "start");
        assert_eq!(outcome["outcome"], "cancelled");
        assert_eq!(outcome["id"], cancelled["id"]);
        assert!(!store.pending_path().exists());
        let receipts = store.receipts().unwrap();
        assert_eq!(receipts.len(), 1);
        assert_eq!(receipts[0]["receipt"], "cancelled");
        assert_eq!(receipts[0]["by"], "owner");
        assert_eq!(receipts[0]["id"], cancelled["id"]);
        fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn a_stop_flag_cancels_the_countdown() {
        let _budget_lock = crate::memory_budget::shared_budget_test_lock();
        let (store, dir, request) = sleep_store("cancel-flag");
        let flag = std::sync::Arc::new(AtomicBool::new(false));
        let store2 = Store::at(dir.clone());
        let cancel = std::sync::Arc::clone(&flag);
        let handle = thread::spawn(move || {
            operation_in(&store2, &request, Some(cancel.as_ref()), &Policy::default()).unwrap()
        });
        wait_for_notice(&store);
        flag.store(true, Ordering::Relaxed);
        let outcome = handle.join().unwrap();
        assert_eq!(outcome["outcome"], "cancelled");
        let receipts = store.receipts().unwrap();
        assert_eq!(receipts[0]["receipt"], "cancelled");
        assert_eq!(receipts[0]["by"], "owner");
        // The cancel action must then find nothing pending.
        assert!(store
            .cancel_notice(None)
            .unwrap_err()
            .contains("No completion countdown"));
        fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn cancel_reaps_a_stale_notice_and_receipts_it() {
        let _budget_lock = crate::memory_budget::shared_budget_test_lock();
        let (store, dir) = temp_store("stale");
        let stale = Notice {
            id: 7,
            power: "sleep".to_owned(),
            countdown_seconds: 60,
            started_ms: 1,
            deadline_ms: 2,
            phase: PHASE_COUNTING.to_owned(),
            counts: BTreeMap::new(),
        };
        store.write_pending(&stale).unwrap();
        // No live owner holds the countdown: the request reaps and receipts.
        let cancelled = store.cancel_notice(Some(7)).unwrap();
        assert_eq!(cancelled["outcome"], "cancelled");
        assert!(!store.pending_path().exists());
        let receipts = store.receipts().unwrap();
        assert_eq!(receipts.len(), 1);
        assert_eq!(receipts[0]["receipt"], "cancelled");
        assert_eq!(receipts[0]["by"], "request");
        assert_eq!(receipts[0]["id"], 7);
        // Ids continue past the stale notice.
        assert_eq!(store.next_id().unwrap(), 8);
        fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn cancel_names_the_pending_id_when_it_disagrees() {
        let (store, dir) = temp_store("cancel-id");
        let notice = Notice {
            id: 3,
            power: "shutdown".to_owned(),
            countdown_seconds: 60,
            started_ms: 1,
            deadline_ms: 2,
            phase: PHASE_COUNTING.to_owned(),
            counts: BTreeMap::new(),
        };
        store.write_pending(&notice).unwrap();
        let error = store.cancel_notice(Some(9)).unwrap_err();
        assert!(
            error.contains("id 3, not 9"),
            "the refusal must name both ids: {error}"
        );
        assert!(
            store.pending_path().exists(),
            "a refused cancel keeps the notice"
        );
        fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn a_second_countdown_reports_the_running_one() {
        let (store, dir, request) = sleep_store("already");
        let store2 = Store::at(dir.clone());
        let owner_request = request.clone();
        let handle = thread::spawn(move || {
            operation_in(&store2, &owner_request, None, &Policy::default()).unwrap()
        });
        wait_for_notice(&store);
        let first = store.read_pending().unwrap().unwrap();
        let second = operation_in(&store, &request, None, &Policy::default()).unwrap();
        assert_eq!(second["outcome"], "already_running");
        assert_eq!(second["id"], first.id);
        store.cancel_notice(None).unwrap();
        handle.join().unwrap();
        fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn status_reports_policy_pending_and_receipt_history() {
        let _budget_lock = crate::memory_budget::shared_budget_test_lock();
        let (store, dir) = temp_store("status");
        let saved = Policy {
            power: Power::Sleep,
            countdown_seconds: 0,
            failed_jobs: FailedJobs::Proceed,
            backend: Backend::Simulated,
        };
        operation_in(
            &store,
            &start_request("sleep", 0, "simulated"),
            None,
            &saved,
        )
        .unwrap();
        let status = operation_in(&store, &json!({"action": "status"}), None, &saved).unwrap();
        assert_eq!(status["action"], "status");
        assert_eq!(status["policy"]["power"], "sleep");
        assert_eq!(status["policy"]["countdown_seconds"], 0);
        assert_eq!(status["policy"]["failed_jobs"], "proceed");
        assert_eq!(status["policy"]["backend"], "simulated");
        assert!(status["pending"].is_null());
        let receipts = status["receipts"].as_array().unwrap();
        assert_eq!(receipts.len(), 1);
        assert_eq!(receipts[0]["receipt"], "issued");
        fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn an_unknown_action_is_refused_by_name() {
        let (store, dir) = temp_store("unknown");
        let error = operation_in(
            &store,
            &json!({"action": "reboot"}),
            None,
            &Policy::default(),
        )
        .unwrap_err();
        assert!(
            error.contains("reboot") && error.contains("status, configure, start or cancel"),
            "the refusal must name the action and the valid ones: {error}"
        );
        fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn the_simulated_backend_never_reaches_the_operating_system() {
        let _budget_lock = crate::memory_budget::shared_budget_test_lock();
        // The os backend would call disc_os_ffi::power::request_power; a test
        // machine without a session bus or a power daemon would fail there.
        // The simulated backend must issue without it, and the receipt must
        // name the backend so the record is honest.
        let (store, dir) = temp_store("backend");
        operation_in(
            &store,
            &start_request("shutdown", 0, "simulated"),
            None,
            &Policy::default(),
        )
        .unwrap();
        let receipts = store.receipts().unwrap();
        assert_eq!(receipts[0]["backend"], "simulated");
        assert_eq!(receipts[0]["receipt"], "issued");
        fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn countdown_accepts_values_above_86400_without_overflow() {
        for seconds in [86_401u64, u64::MAX] {
            let (store, dir) = temp_store(&format!("large-{seconds}"));
            let request = start_request("sleep", seconds, "simulated");
            let store2 = Store::at(dir.clone());
            let handle = thread::spawn(move || {
                operation_in(&store2, &request, None, &Policy::default()).unwrap()
            });
            wait_for_notice(&store);
            let pending = store.read_pending().unwrap().unwrap();
            assert_eq!(pending.countdown_seconds, seconds);
            assert!(pending.deadline_ms > pending.started_ms);
            store.cancel_notice(Some(pending.id)).unwrap();
            let outcome = handle.join().unwrap();
            assert_eq!(outcome["outcome"], "cancelled");
            assert_eq!(outcome["id"], pending.id);
            fs::remove_dir_all(&dir).ok();
        }
    }

    #[test]
    fn status_returns_all_receipts_without_truncation() {
        let _budget_lock = crate::memory_budget::shared_budget_test_lock();
        let (store, dir) = temp_store("all-receipts");
        let saved = Policy {
            power: Power::Sleep,
            countdown_seconds: 0,
            failed_jobs: FailedJobs::Proceed,
            backend: Backend::Simulated,
        };
        for _ in 0..25 {
            let outcome = operation_in(
                &store,
                &start_request("sleep", 0, "simulated"),
                None,
                &saved,
            )
            .unwrap();
            assert_eq!(outcome["outcome"], "issued");
        }
        let status = operation_in(&store, &json!({"action": "status"}), None, &saved).unwrap();
        let receipts = status["receipts"].as_array().unwrap();
        assert_eq!(receipts.len(), 25, "status must return every receipt");
        assert_eq!(receipts[0]["id"], 25, "newest receipt comes first");
        assert_eq!(receipts[24]["id"], 1, "oldest receipt is preserved");
        assert_eq!(status["offset"], 0);
        assert!(status["limit"].is_null());
        assert_eq!(status["returned"], 25);
        assert_eq!(status["has_more"], false);
        assert!(status["next_offset"].is_null());
        assert_eq!(status["memory_limited"], false);
        fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn receipt_write_failure_preserves_completion_cancel_and_status_results() {
        let _budget_lock = crate::memory_budget::shared_budget_test_lock();
        let (store, dir) = temp_store("receipt-err");
        // Block `receipts.jsonl` with a directory so opening for append or read fails.
        fs::create_dir_all(store.receipts_path()).unwrap();

        let saved = Policy {
            power: Power::Sleep,
            countdown_seconds: 0,
            failed_jobs: FailedJobs::Proceed,
            backend: Backend::Simulated,
        };
        let issued = operation_in(
            &store,
            &start_request("sleep", 0, "simulated"),
            None,
            &saved,
        )
        .unwrap();
        assert_eq!(issued["action"], "start");
        assert_eq!(issued["outcome"], "issued");
        assert_eq!(issued["power"], "sleep");
        assert_eq!(issued["backend"], "simulated");
        assert!(
            issued["receipt_error"]
                .as_str()
                .is_some_and(|msg| msg.contains("receipts.jsonl")),
            "expected scoped receipt_error: {issued}"
        );
        assert!(!store.pending_path().exists());

        // Write a stale pending notice; status and cancel must still report
        // truthful operational state alongside the scoped receipt error.
        let stale = Notice {
            id: 7,
            power: "sleep".to_owned(),
            countdown_seconds: 60,
            started_ms: 1,
            deadline_ms: 2,
            phase: PHASE_COUNTING.to_owned(),
            counts: BTreeMap::new(),
        };
        store.write_pending(&stale).unwrap();
        let status = operation_in(&store, &json!({"action": "status"}), None, &saved).unwrap();
        assert_eq!(status["policy"]["power"], "sleep");
        assert_eq!(status["pending"]["id"], 7);
        assert_eq!(status["receipts"].as_array().unwrap().len(), 0);
        assert!(
            status["receipt_error"].as_str().is_some(),
            "status must report scoped receipt_error when receipts.jsonl cannot be opened: {status}"
        );

        let cancelled = store.cancel_notice(Some(7)).unwrap();
        assert_eq!(cancelled["outcome"], "cancelled");
        assert_eq!(cancelled["id"], 7);
        assert!(!store.pending_path().exists());
        assert!(
            cancelled["receipt_error"].as_str().is_some(),
            "cancel must report scoped receipt_error while preserving cancellation: {cancelled}"
        );
        fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn receipt_pagination_streams_newest_first_without_deleting_receipts() {
        let _budget_lock = crate::memory_budget::shared_budget_test_lock();
        let (store, dir) = temp_store("paginate");
        let saved = Policy {
            power: Power::Sleep,
            countdown_seconds: 0,
            failed_jobs: FailedJobs::Proceed,
            backend: Backend::Simulated,
        };
        let mut lines = String::new();
        for id in 1..=60u64 {
            let entry = json!({
                "receipt": "issued",
                "id": id,
                "power": "sleep",
                "backend": "simulated",
                "by": "owner",
                "at_ms": 1_700_000_000_000u64 + id,
                "counts": {"completed": 1, "failed": 0},
            });
            lines.push_str(&entry.to_string());
            lines.push('\n');
        }
        fs::write(store.receipts_path(), &lines).unwrap();
        assert_eq!(store.next_id().unwrap(), 61);

        let mut seen = Vec::new();
        let mut offset = 0u64;
        loop {
            let status = operation_in(
                &store,
                &json!({"action": "status", "offset": offset, "limit": 17}),
                None,
                &saved,
            )
            .unwrap();
            assert_eq!(status["offset"], offset);
            assert_eq!(status["limit"], 17);
            assert_eq!(status["memory_limited"], false);
            assert!(status.get("receipt_error").is_none());
            let page = status["receipts"].as_array().unwrap();
            assert_eq!(status["returned"], page.len());
            for item in page {
                seen.push(item["id"].as_u64().unwrap());
            }
            if status["has_more"] == json!(true) {
                let next = status["next_offset"].as_u64().unwrap();
                assert_eq!(next, offset + page.len() as u64);
                offset = next;
            } else {
                assert!(status["next_offset"].is_null());
                break;
            }
        }
        let expected: Vec<u64> = (1..=60).rev().collect();
        assert_eq!(
            seen, expected,
            "paginated walk must match exact newest-first order"
        );

        // Offset past the end yields an empty page without error.
        let past_end = operation_in(
            &store,
            &json!({"action": "status", "offset": 999, "limit": 10}),
            None,
            &saved,
        )
        .unwrap();
        assert_eq!(past_end["receipts"].as_array().unwrap().len(), 0);
        assert_eq!(past_end["has_more"], false);
        assert!(past_end["next_offset"].is_null());

        // `limit: 0` imposes no count cap.
        let all = operation_in(
            &store,
            &json!({"action": "status", "offset": 0, "limit": 0}),
            None,
            &saved,
        )
        .unwrap();
        assert_eq!(all["receipts"].as_array().unwrap().len(), 60);
        assert!(all["limit"].is_null());
        assert_eq!(all["has_more"], false);

        // Receipts on disk are never deleted or truncated.
        let on_disk = fs::read_to_string(store.receipts_path()).unwrap();
        assert_eq!(on_disk.lines().count(), 60);
        fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn receipt_streaming_enforces_standard_memory_ceiling_and_yolo_lifts_it() {
        use crate::memory_budget::{BudgetConfig, Ceiling, ResourceMode};
        let _budget_lock = crate::memory_budget::shared_budget_test_lock();
        let (store, dir) = temp_store("r16-ceiling");
        let saved = Policy {
            power: Power::Sleep,
            countdown_seconds: 0,
            failed_jobs: FailedJobs::Proceed,
            backend: Backend::Simulated,
        };
        let mut lines = String::new();
        for id in 1..=100u64 {
            let entry = json!({
                "receipt": "issued",
                "id": id,
                "power": "sleep",
                "backend": "simulated",
                "by": "owner",
                "at_ms": 1_700_000_000_000u64 + id,
                "counts": {"completed": 1, "failed": 0, "queued": 0, "running": 0, "cancelled": 0},
            });
            lines.push_str(&entry.to_string());
            lines.push('\n');
        }
        fs::write(store.receipts_path(), &lines).unwrap();

        let baseline_reserved = crate::memory_budget::shared_dispatch_host_bytes();
        let status_now = crate::memory_budget::cached_shared_status();
        let baseline_host = status_now
            .resident_system
            .saturating_add(if status_now.unified {
                status_now.resident_accelerator
            } else {
                0
            })
            .saturating_add(baseline_reserved);
        {
            let _guard = crate::memory_budget::enter_local_config(BudgetConfig {
                mode: ResourceMode::Standard,
                ceiling: Ceiling::Bytes(baseline_host + 8_192),
                reserve: None,
            });
            // `next_id` streams under the tight Standard-mode ceiling.
            assert_eq!(store.next_id().unwrap(), 101);

            let mut seen = Vec::new();
            let mut offset = 0u64;
            let mut pages = 0usize;
            loop {
                let status = operation_in(
                    &store,
                    &json!({"action": "status", "offset": offset}),
                    None,
                    &saved,
                )
                .unwrap();
                assert!(
                    status.get("receipt_error").is_none(),
                    "tight ceiling must paginate cleanly without error: {status}"
                );
                let page = status["receipts"].as_array().unwrap();
                assert!(
                    !page.is_empty(),
                    "every page under 8 KiB must advance: {status}"
                );
                if pages == 0 {
                    assert_eq!(
                        status["memory_limited"], true,
                        "first page must stop at 8 KiB ceiling: {status}"
                    );
                    assert_eq!(status["has_more"], true);
                    assert!(
                        page.len() < 100,
                        "first page must stay bounded under 8 KiB: got {}",
                        page.len()
                    );
                }
                pages += 1;
                for item in page {
                    seen.push(item["id"].as_u64().unwrap());
                }
                assert_eq!(
                    crate::memory_budget::shared_dispatch_host_bytes(),
                    baseline_reserved,
                    "dispatch lease must be released after status returns"
                );
                if status["has_more"] == json!(true) {
                    offset = status["next_offset"].as_u64().unwrap();
                } else {
                    assert!(status["next_offset"].is_null());
                    break;
                }
            }
            assert!(
                pages > 1,
                "expected multiple memory-bounded pages, got {pages}"
            );
            let expected: Vec<u64> = (1..=100).rev().collect();
            assert_eq!(
                seen, expected,
                "all 100 receipts must be reachable in newest-first order"
            );
        }

        // Under YOLO mode software ceilings are lifted and all 100 receipts return in one page.
        {
            let _guard = crate::memory_budget::enter_local_config(BudgetConfig {
                mode: ResourceMode::Yolo,
                ceiling: Ceiling::Bytes(baseline_host + 8_192),
                reserve: None,
            });
            let status = operation_in(&store, &json!({"action": "status"}), None, &saved).unwrap();
            assert_eq!(status["memory_limited"], false);
            assert_eq!(status["has_more"], false);
            assert_eq!(status["receipts"].as_array().unwrap().len(), 100);
        }

        // An impossibly tiny ceiling reports a truthful scoped receipt_error instead of stalling.
        {
            let _guard = crate::memory_budget::enter_local_config(BudgetConfig {
                mode: ResourceMode::Standard,
                ceiling: Ceiling::Bytes(baseline_host + 64),
                reserve: None,
            });
            let status = operation_in(&store, &json!({"action": "status"}), None, &saved).unwrap();
            assert_eq!(status["policy"]["power"], "sleep");
            assert_eq!(status["memory_limited"], true);
            assert!(status["next_offset"].is_null());
            assert!(status["receipt_error"].as_str().is_some());
        }

        // No receipts were deleted.
        let on_disk = fs::read_to_string(store.receipts_path()).unwrap();
        assert_eq!(on_disk.lines().count(), 100);
        fs::remove_dir_all(&dir).ok();
    }
}
