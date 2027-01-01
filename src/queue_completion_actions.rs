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
    io::Write,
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

    /// All recorded receipts, newest first, without truncation.
    fn receipts(&self) -> R<Vec<Value>> {
        match fs::read_to_string(self.receipts_path()) {
            Ok(text) => {
                let mut parsed = Vec::new();
                for line in text.lines().rev() {
                    if line.trim().is_empty() {
                        continue;
                    }
                    let value: Value = serde_json::from_str(line)
                        .map_err(|e| format!("Read {}: {e}", self.receipts_path().display()))?;
                    parsed.push(value);
                }
                Ok(parsed)
            }
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(Vec::new()),
            Err(e) => Err(format!("Read {}: {e}", self.receipts_path().display())),
        }
    }

    /// The highest id already used by a notice or a receipt, plus one, so ids
    /// stay unique across crashes and concurrent processes.
    fn next_id(&self) -> R<u64> {
        let mut highest = 0u64;
        if let Some(notice) = self.read_pending()? {
            highest = highest.max(notice.id);
        }
        if let Ok(text) = fs::read_to_string(self.receipts_path()) {
            for line in text.lines() {
                if let Ok(value) = serde_json::from_str::<Value>(line) {
                    if let Some(id) = value.get("id").and_then(Value::as_u64) {
                        highest = highest.max(id);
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
            self.append_receipt(&json!({
                "receipt": "cancelled",
                "id": notice.id,
                "power": notice.power,
                "backend": backend.name(),
                "by": "owner",
                "at_ms": now_ms(),
                "counts": notice.counts,
            }))?;
            return Ok(json!({
                "id": notice.id,
                "power": notice.power,
                "outcome": "cancelled",
                "backend": backend.name(),
                "deadline_ms": notice.deadline_ms,
            }));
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
                self.append_receipt(&json!({
                    "receipt": "cancelled",
                    "id": notice.id,
                    "power": notice.power,
                    "backend": backend.name(),
                    "by": "owner",
                    "at_ms": now_ms(),
                    "counts": notice.counts,
                }))?;
                json!({
                    "id": notice.id,
                    "power": notice.power,
                    "outcome": "cancelled",
                    "backend": backend.name(),
                    "deadline_ms": notice.deadline_ms,
                })
            }
            Some(notice) => {
                let issued = match backend {
                    Backend::Simulated => Ok(()),
                    Backend::Os => disc_os_ffi::power::request_power(notice.power == "sleep"),
                };
                let (outcome, error) = match issued {
                    Ok(()) => ("issued", None),
                    Err(e) => ("failed", Some(e)),
                };
                self.with_state(|| self.remove_pending())?;
                self.append_receipt(&json!({
                    "receipt": outcome,
                    "id": notice.id,
                    "power": notice.power,
                    "backend": backend.name(),
                    "error": error,
                    "by": "owner",
                    "at_ms": now_ms(),
                    "counts": notice.counts,
                }))?;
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
        // A live owner records its own cancellation when it observes the
        // removed notice; a stale (crashed) owner leaves the lock free, and
        // this request then records the cancellation itself.
        let owner = self.open_lock(OWNER_LOCK)?;
        match owner.try_lock() {
            Ok(()) => {
                self.append_receipt(&json!({
                    "receipt": "cancelled",
                    "id": notice.id,
                    "power": notice.power,
                    "by": "request",
                    "at_ms": now_ms(),
                    "counts": notice.counts,
                }))?;
                drop(owner);
            }
            Err(fs::TryLockError::WouldBlock) => {}
            Err(fs::TryLockError::Error(e)) => return Err(format!("lock owner: {e}")),
        }
        Ok(json!({
            "action": "cancel",
            "id": notice.id,
            "power": notice.power,
            "outcome": "cancelled",
        }))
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

/// Evaluate the completion gate after the conversion queue reached a terminal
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
        store.append_receipt(&json!({
            "receipt": "skipped_failed_jobs",
            "failed": failed,
            "by": "queue",
            "at_ms": now_ms(),
            "counts": counts_json(counts),
        }))?;
        return Ok(Some(json!({
            "outcome": "skipped_failed_jobs",
            "failed": failed,
        })));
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
            let pending = store.read_pending()?;
            let receipts = store.receipts()?;
            Ok(json!({
                "action": "status",
                "policy": saved.json(),
                "pending": pending.as_ref().map(Notice::json).unwrap_or(Value::Null),
                "receipts": receipts,
            }))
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
        validate_request_fields(&json!({"action": "status"})).unwrap();
        validate_request_fields(&json!({"action": "configure", "power": "sleep"})).unwrap();
        validate_request_fields(&json!({"action": "cancel", "id": 4})).unwrap();
        assert!(validate_request_fields(&json!({"action": "bogus"})).is_err());
        assert!(validate_request_fields(&json!({"power": "hover"})).is_err());
        assert!(validate_request_fields(&json!({"countdown_seconds": -1})).is_err());
        assert!(validate_request_fields(&json!({"id": "seven"})).is_err());
    }

    #[test]
    fn an_immediate_countdown_issues_and_receipts() {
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
        fs::remove_dir_all(&dir).ok();
    }
}
