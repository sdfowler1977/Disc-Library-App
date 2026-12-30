//! Durable scheduled and immediate catalog recording jobs with cross-process locking and crash recovery.
use super::*;
use crate::settings_registry::SettingsRegistry;
use crate::stream_ingest::RadioStationCatalog;
use recording::Output;
use std::sync::{
    atomic::{AtomicBool, Ordering},
    Arc,
};

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) struct Job {
    pub id: u64,
    pub entry: Entry,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub episode: Option<Entry>,
    pub start: u64,
    pub duration: u64,
    pub folder: PathBuf,
    pub repeat_seconds: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub timeout_ms: Option<u64>,
    pub state: String,
    pub attempt: String,
    pub error: String,
    pub output: Option<Output>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub staged: Option<Output>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub completion: Option<Value>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub completion_progress: Option<Value>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub completion_result: Option<Value>,
}

impl Job {
    fn needs_completion(&self) -> bool {
        self.completion.is_some()
            && self.completion_result.is_none()
            && self.output.is_some()
            && matches!(self.state.as_str(), "completing" | "completed")
    }

    fn due(&self, time: u64) -> bool {
        self.state == "completing"
            || self.needs_completion()
            || (matches!(
                self.state.as_str(),
                "scheduled" | "recording" | "publishing"
            ) && self.start <= time)
    }

    pub(super) fn temporary(&self) -> PathBuf {
        self.folder.join(format!("Recording__{}.part", self.attempt))
    }

    fn end(&self) -> u64 {
        self.start.saturating_add(self.duration)
    }

    fn successor(&self, time: u64) -> R<Option<Self>> {
        if self.repeat_seconds == 0 {
            return Ok(None);
        }
        let intervals = (time.saturating_sub(self.start) / self.repeat_seconds).max(1);
        let mut start = self
            .start
            .saturating_add(intervals.saturating_mul(self.repeat_seconds));
        if start.saturating_add(self.duration) <= time {
            start = start.saturating_add(self.repeat_seconds);
        }
        start
            .checked_add(self.duration)
            .ok_or("Schedule timestamp overflow")?;
        Ok(Some(Self {
            start,
            state: "scheduled".into(),
            error: String::new(),
            attempt: String::new(),
            output: None,
            staged: None,
            completion_progress: None,
            completion_result: None,
            episode: None,
            ..self.clone()
        }))
    }
}

fn finish(
    data: &mut RadioStationCatalog,
    index: usize,
    state: &str,
    error: String,
    output: Option<Output>,
) -> R<Job> {
    let job = &mut data.jobs[index];
    job.state = state.into();
    job.error = error;
    job.output = output;
    job.staged = None;
    let result = job.clone();
    if let Some(mut next) = job.successor(now())? {
        next.id = next_catalog_id(data)?;
        data.jobs.push(next);
    }
    Ok(result)
}

struct Claim {
    store: Store,
    job: Job,
    resumed_completion: bool,
    // Advisory ownership is released by the OS even on abnormal process exit.
    _lock: File,
}

fn ownership(store: &Store, id: u64) -> R<Option<File>> {
    let dir = store.lock_dir();
    fs::create_dir_all(&dir).map_err(err)?;
    let lock = File::options()
        .read(true)
        .write(true)
        .create(true)
        .truncate(false)
        .open(dir.join(format!("radio-catalog-job-{id}.lock")))
        .map_err(err)?;
    match lock.try_lock() {
        Ok(()) => Ok(Some(lock)),
        Err(std::fs::TryLockError::WouldBlock) => Ok(None),
        Err(e) => Err(err(e)),
    }
}

fn claim(store: &Store, id: u64) -> R<Option<Claim>> {
    let Some(lock) = ownership(store, id)? else {
        return Ok(None);
    };
    store.update(|data| {
        let index = data
            .jobs
            .iter()
            .position(|j| j.id == id)
            .ok_or("Missing recording")?;
        let job = &mut data.jobs[index];
        if !job.due(now()) {
            return Ok(None);
        }
        let mut resumed_completion = false;
        if job.state == "publishing" {
            // Bytes are already durable on disk; finish publication without re-fetching.
        } else if job.state == "completing" || job.needs_completion() {
            // Publication already committed; resume pending completion actions
            // without re-recording or marking the job missed.
            resumed_completion = true;
            job.state = "completing".into();
            if job.attempt.is_empty() {
                job.attempt = fresh_attempt_token();
            }
        } else if job.end() <= now() {
            finish(
                data,
                index,
                "missed",
                "Recording window has elapsed".into(),
                None,
            )?;
        } else {
            job.state = "recording".into();
            job.attempt = fresh_attempt_token();
        }
        Ok(Some(Claim {
            store: store.clone(),
            job: data.jobs[index].clone(),
            resumed_completion,
            _lock: lock,
        }))
    })
}

impl Claim {
    /// The publisher's first playable enclosure is the current episode. Keep
    /// the feed as the recurring source and pin the selected episode per run.
    fn recording_source(&self, timeout: Duration) -> R<Option<Job>> {
        let job = &self.job;
        if job.entry.kind != "feed" {
            return Ok(Some(job.clone()));
        }
        let rows = feed_rows(&job.entry, timeout)?;
        let first = rows
            .iter()
            .find(|e| e.kind == "episode")
            .cloned()
            .ok_or("Feed has no episodes")?;
        self.store.update(|data| {
            let i = data
                .jobs
                .iter()
                .position(|j| j.id == job.id && j.attempt == job.attempt && j.state == "recording")
                .ok_or("Recording cancelled")?;
            merge_catalog_entries(data, rows, false)?;
            let episode = data
                .entries
                .iter()
                .find(|e| {
                    e.feed == first.feed
                        && ((!first.guid.is_empty() && e.guid == first.guid) || e.url == first.url)
                })
                .map(entry_from_catalog)
                .ok_or("Episode is missing after refresh")?;
            let duplicate = data.jobs.iter().any(|j| {
                j.id != job.id
                    && j.episode.as_ref().unwrap_or(&j.entry).id == episode.id
                    && (matches!(j.state.as_str(), "recording" | "publishing" | "completing")
                        || j.output.as_ref().is_some_and(|o| o.path.is_file()))
            });
            data.jobs[i].episode = Some(episode.clone());
            Ok((!duplicate).then(|| Job {
                entry: episode,
                ..job.clone()
            }))
        })
    }

    fn publish(&self, job: &Job) -> R<Job> {
        let temp = job.temporary();
        let output = job.staged.clone().ok_or("Missing staged recording")?;
        if job.attempt.is_empty()
            || !job
                .attempt
                .bytes()
                .all(|c| c.is_ascii_alphanumeric() || c == b'-')
            || output.path.parent() != Some(job.folder.as_path())
        {
            return Err("Invalid recording publication path".into());
        }
        let publish = (|| -> R<()> {
            if fs::metadata(&temp).map_err(err)?.len() != output.bytes || output.bytes == 0 {
                return Err("Staged recording length changed".into());
            }
            match fs::hard_link(&temp, &output.path) {
                Ok(()) => Ok(()),
                Err(e)
                    if e.kind() == std::io::ErrorKind::AlreadyExists
                        && self.job.state == "publishing" =>
                {
                    if file_sha256_hex(&temp)? != file_sha256_hex(&output.path)? {
                        Err("Another file occupies the recording path".into())
                    } else {
                        Ok(())
                    }
                }
                Err(e) => Err(err(e)),
            }
        })();
        let result = self.store.update(|data| {
            let i = data
                .jobs
                .iter()
                .position(|j| j.id == job.id && j.state == "publishing" && j.attempt == job.attempt)
                .ok_or("Recording ownership changed")?;
            match publish {
                Ok(()) => {
                    let next_state = if data.jobs[i].completion.is_some() {
                        "completing"
                    } else {
                        "completed"
                    };
                    finish(data, i, next_state, String::new(), Some(output))
                }
                Err(e) => finish(
                    data,
                    i,
                    "failed",
                    format!("Publish failed: {e}. Staged at {}", temp.display()),
                    None,
                ),
            }
        })?;
        if matches!(result.state.as_str(), "completed" | "completing") {
            let _ = fs::remove_file(temp);
        }
        Ok(result)
    }

    fn execute(self, shutdown: &AtomicBool, timeout: Duration, background: bool) -> R<Job> {
        let mut published = self.record_and_publish(shutdown, timeout, background)?;
        if published.state != "completing" && !published.needs_completion() {
            return Ok(published);
        }
        let (Some(plan), Some(media)) = (&published.completion, &published.output) else {
            published.state = "completed".into();
            published.completion_progress = None;
            if published.completion.is_some() && published.completion_result.is_none() {
                published.completion_result = Some(json!({
                    "state": "failed",
                    "error": "Published media output is missing",
                }));
            }
            self.store.update(|data| {
                let job = data
                    .jobs
                    .iter_mut()
                    .find(|j| j.id == published.id && j.attempt == published.attempt)
                    .ok_or("Recording ownership changed")?;
                job.state = "completed".into();
                job.completion_progress = None;
                job.completion_result = published.completion_result.clone();
                Ok(())
            })?;
            return Ok(published);
        };
        // Publication has committed and released the catalog lock. Keep only
        // this job's lease while processing, checkpoint finished steps so
        // interruptions resume without re-recording, never replay a power
        // request on restart, and never convert a failed follow-up into a
        // failed capture.
        let mut progress = published
            .completion_progress
            .clone()
            .filter(|v| v.is_object())
            .unwrap_or_else(|| json!({}));
        let job_id = published.id;
        let job_attempt = published.attempt.clone();
        let store = &self.store;
        let mut checkpoint = |state: &Value| -> R<()> {
            store.update(|data| {
                let job = data
                    .jobs
                    .iter_mut()
                    .find(|j| j.id == job_id && j.attempt == job_attempt)
                    .ok_or("Recording ownership changed")?;
                job.completion_progress = Some(state.clone());
                Ok(())
            })
        };
        let outcome = (|| {
            if self.store.path() != Store::from_request(None).path() {
                return Err("Completion actions require the app catalog".to_string());
            }
            let actions = crate::stream_ingest::RECORDING_ACTIONS
                .get()
                .ok_or("Recording actions are unavailable in this host")?;
            (actions.finish)(
                plan,
                &media.path,
                &mut progress,
                &mut checkpoint,
                self.resumed_completion,
                shutdown,
            )
        })();
        if outcome.is_err() && background && shutdown.load(Ordering::Acquire) {
            // Graceful background service stop: keep state as "completing" with
            // any completed-step checkpoints persisted so the next startup resumes.
            published.completion_progress = progress
                .as_object()
                .is_some_and(|m| !m.is_empty())
                .then_some(progress);
            return Ok(published);
        }
        let result = outcome.unwrap_or_else(|error| {
            let state = if shutdown.load(Ordering::Acquire) {
                "cancelled"
            } else {
                "failed"
            };
            json!({"state": state, "error": error})
        });
        published.state = "completed".into();
        published.completion_progress = None;
        published.completion_result = Some(result);
        self.store.update(|data| {
            let job = data
                .jobs
                .iter_mut()
                .find(|j| j.id == published.id && j.attempt == published.attempt)
                .ok_or("Recording ownership changed")?;
            job.state = "completed".into();
            job.completion_progress = None;
            job.completion_result = published.completion_result.clone();
            Ok(())
        })?;
        Ok(published)
    }

    fn record_and_publish(&self, shutdown: &AtomicBool, timeout: Duration, background: bool) -> R<Job> {
        let job = &self.job;
        if job.state == "completing" {
            return Ok(job.clone());
        }
        if job.state == "publishing" {
            return self.publish(job);
        }
        if job.state == "missed" {
            return Ok(job.clone());
        }
        let mut last_check = Instant::now();
        let mut modified = None;
        let result = self.recording_source(timeout).and_then(|source| {
            let Some(source) = source else {
                return Ok(None);
            };
            recording::record(&source, timeout, || {
                if shutdown.load(Ordering::Relaxed) {
                    return Err("Scheduler stopped".into());
                }
                if last_check.elapsed() >= Duration::from_millis(200) {
                    last_check = Instant::now();
                    let stamp = fs::metadata(self.store.path())
                        .and_then(|m| m.modified())
                        .ok();
                    if modified != stamp || stamp.is_none() {
                        modified = stamp;
                        if !self.store.read()?.jobs.iter().any(|j| {
                            j.id == job.id && j.attempt == job.attempt && j.state == "recording"
                        }) {
                            return Err("Recording cancelled".into());
                        }
                    }
                }
                Ok(now() >= job.end())
            })
            .map(Some)
        });
        let update = self.store.update(|data| {
            let i = data
                .jobs
                .iter()
                .position(|j| j.id == job.id)
                .ok_or("Missing recording")?;
            let current = &data.jobs[i];
            if current.state != "recording" || current.attempt != job.attempt {
                return Ok(current.clone());
            }
            if shutdown.load(Ordering::Relaxed) {
                // A service stop can resume later. A cancelled foreground
                // request must not re-arm its actions on the next tick.
                data.jobs[i].state = if background { "scheduled" } else { "cancelled" }.into();
                return Ok(data.jobs[i].clone());
            }
            match result {
                Ok(None) => finish(data, i, "unchanged", String::new(), None),
                Ok(Some(output)) => {
                    data.jobs[i].state = "publishing".into();
                    data.jobs[i].staged = Some(output);
                    Ok(data.jobs[i].clone())
                }
                Err(mut e) => {
                    if job.temporary().is_file() {
                        e.push_str(&format!(". Partial file: {}", job.temporary().display()));
                    }
                    finish(data, i, "failed", e, None)
                }
            }
        })?;
        if update.state == "publishing" {
            self.publish(&update)
        } else {
            Ok(update)
        }
    }
}

fn due(store: &Store) -> R<Vec<u64>> {
    let mut jobs = store.read()?.jobs;
    jobs.sort_by_key(|j| (j.start, j.id));
    let time = now();
    Ok(jobs
        .into_iter()
        .filter(|j| j.due(time))
        .map(|j| j.id)
        .collect())
}

pub(super) fn operation(
    store: &Store,
    req: &Request,
    reg: &SettingsRegistry,
    cancel: &AtomicBool,
) -> R<Value> {
    match req.action.as_str() {
        "jobs" => {
            let data = store.read()?;
            let jobs = data
                .jobs
                .iter()
                .rev()
                .filter(|j| req.numeric_id().is_none_or(|id| id == j.id))
                .collect::<Vec<_>>();
            let count = jobs.len();
            let rows = jobs
                .into_iter()
                .skip(req.offset)
                .take(req.limit.unwrap_or(100))
                .collect::<Vec<_>>();
            let timeout_ms = resolve_timeout(req.timeout_ms, reg)?.as_millis() as u64;
            Ok(json!({
                "total": count,
                "jobs": rows,
                "scheduler_enabled": reg.get_bool("radio.scheduler_enabled").unwrap_or(true),
                "transport_timeout_ms": timeout_ms,
                "catalog_path": store.path().display().to_string(),
            }))
        }
        "cancel" | "retry" => store.update(|data| {
            let id = req.require_numeric_id()?;
            let job = data
                .jobs
                .iter_mut()
                .find(|j| j.id == id)
                .ok_or("No such recording")?;
            if req.action == "cancel" {
                if !matches!(job.state.as_str(), "scheduled" | "recording") {
                    return Err("Recording is no longer active".into());
                }
                job.state = "cancelled".into();
            } else {
                if !matches!(job.state.as_str(), "failed" | "missed" | "cancelled") {
                    return Err("Recording cannot be retried".into());
                }
                job.state = "scheduled".into();
                job.start = req.start.unwrap_or_else(now);
                job.start
                    .checked_add(job.duration)
                    .ok_or("Schedule timestamp overflow")?;
                job.repeat_seconds = 0;
                job.error.clear();
                job.completion_progress = None;
                job.completion_result = None;
            }
            Ok(json!({"job": job}))
        }),
        "run_due" => {
            let mut results = Vec::new();
            let limit = req.workers.filter(|&n| n > 0).unwrap_or_else(workers);
            for batch in due(store)?.chunks(limit) {
                thread::scope(|scope| -> R<()> {
                    let mut handles = Vec::new();
                    for &id in batch {
                        if cancel.load(Ordering::Acquire) {
                            return Err("Recording queue cancelled".into());
                        }
                        if let Some(task) = claim(store, id)? {
                            let task_timeout =
                                resolve_timeout(req.timeout_ms.or(task.job.timeout_ms), reg)?;
                            handles.push(thread::Builder::new()
                                .spawn_scoped(scope, move || task.execute(cancel, task_timeout, false))
                                .map_err(err)?);
                        }
                    }
                    for h in handles {
                        results.push(h.join().map_err(|_| "Recording worker stopped")??);
                    }
                    Ok(())
                })?;
            }
            let failures = results
                .iter()
                .filter(|j| matches!(j.state.as_str(), "failed" | "missed"))
                .count();
            let action_failures = results.iter().filter(|j|
                j.completion_result.as_ref().is_some_and(|r| r["state"] == "failed")).count();
            Ok(json!({"jobs": results, "failed": failures, "completion_failures": action_failures, "workers":limit}))
        }
        _ => {
            let entry = req.target(store)?;
            let default_dur = reg
                .get_int("radio.duration_seconds")
                .map(|v| v.max(1) as u64)
                .unwrap_or(3600);
            let duration = req.duration.unwrap_or(default_dur);
            let repeat_seconds = req.repeat_seconds.unwrap_or_default();
            if duration == 0 || (repeat_seconds != 0 && repeat_seconds < duration) {
                return Err(
                    "Use a positive duration and a repeat interval at least as long".into(),
                );
            }
            let start = req.start.unwrap_or_else(now);
            if req.action == "record" && start > now() {
                return Err("Use schedule for a future recording".into());
            }
            if start
                .checked_add(duration)
                .ok_or("Schedule timestamp overflow")?
                <= now()
            {
                return Err("Recording window has elapsed".into());
            }
            if repeat_seconds > 0 {
                start
                    .checked_add(repeat_seconds)
                    .and_then(|s| s.checked_add(duration))
                    .ok_or("Repeat timestamp overflow")?;
            }
            let configured_folder = reg.get_text("radio.recording_folder").unwrap_or_default();
            let folder = req
                .folder
                .clone()
                .unwrap_or_else(|| PathBuf::from(configured_folder));
            let folder = if folder.as_os_str().is_empty() {
                store.default_recordings_dir()
            } else {
                std::path::absolute(folder).map_err(err)?
            };
            let (job, immediate) = store.update(|data| {
                if data.jobs.iter().any(|j| {
                    j.entry.url == entry.url
                        && j.start == start
                        && matches!(
                            j.state.as_str(),
                            "scheduled" | "recording" | "publishing" | "completing"
                        )
                }) {
                    return Err("This source is already scheduled at that time".into());
                }
                let mut job = Job {
                    id: next_catalog_id(data)?,
                    entry,
                    episode: None,
                    start,
                    duration,
                    folder,
                    repeat_seconds,
                    timeout_ms: req.timeout_ms,
                    state: "scheduled".into(),
                    attempt: String::new(),
                    error: String::new(),
                    output: None,
                    staged: None,
                    completion: req.completion.clone(),
                    completion_progress: None,
                    completion_result: None,
                };
                let immediate = if req.action == "record" {
                    let lock = ownership(store, job.id)?.ok_or("Recording already claimed")?;
                    job.state = "recording".into();
                    job.attempt = fresh_attempt_token();
                    Some(Claim {
                        store: store.clone(),
                        job: job.clone(),
                        resumed_completion: false,
                        _lock: lock,
                    })
                } else {
                    None
                };
                data.jobs.push(job.clone());
                Ok((job, immediate))
            })?;
            if let Some(task) = immediate {
                let timeout = resolve_timeout(req.timeout_ms, reg)?;
                let result = task.execute(cancel, timeout, false)?;
                if !matches!(result.state.as_str(), "completed" | "unchanged") {
                    return Err(format!(
                        "Recording {} {}: {}",
                        job.id, result.state, result.error
                    ));
                }
                return Ok(json!({"job": result}));
            }
            Ok(json!({"job": job}))
        }
    }
}

/// Non-blocking scheduler tick called by `stream_ingest::StreamSchedulerWorker`
/// so catalog recordings share the single unified background scheduler without
/// spawning a duplicate daemon thread.
pub(crate) fn poll_due_jobs(
    data_dir: &Path,
    pending: &mut Vec<thread::JoinHandle<R<Job>>>,
    shutdown: &Arc<AtomicBool>,
) -> R<(usize, usize, usize, bool)> {
    for index in (0..pending.len()).rev() {
        if pending[index].is_finished() {
            let _ = pending.swap_remove(index).join();
        }
    }
    let store = Store::for_data_dir(data_dir);
    if !store.path().is_file() {
        return Ok((0, 0, 0, false));
    }
    let data = store.read()?;
    let pending_count = data
        .jobs
        .iter()
        .filter(|j| {
            matches!(
                j.state.as_str(),
                "scheduled" | "recording" | "publishing" | "completing"
            ) || j.needs_completion()
        })
        .count();
    let completed_count = data
        .jobs
        .iter()
        .filter(|j| j.state == "completed" && !j.needs_completion())
        .count();
    let failed_count = data
        .jobs
        .iter()
        .filter(|j| matches!(j.state.as_str(), "failed" | "missed"))
        .count();

    let mut active: Vec<&Job> = data
        .jobs
        .iter()
        .filter(|j| {
            matches!(
                j.state.as_str(),
                "scheduled" | "recording" | "publishing" | "completing"
            ) || j.needs_completion()
        })
        .collect();
    active.sort_by_key(|j| (j.start, j.id));
    let time = now();
    let due_ids: Vec<u64> = active
        .iter()
        .filter(|j| j.due(time))
        .map(|j| j.id)
        .collect();
    let has_active = !active.is_empty();
    if due_ids.is_empty() {
        return Ok((pending_count, completed_count, failed_count, has_active));
    }
    let reg = crate::stream_ingest::load_radio_podcast_settings();
    if !reg.get_bool("radio.scheduler_enabled").unwrap_or(true) {
        return Ok((pending_count, completed_count, failed_count, has_active));
    }
    let limit = workers();
    for id in due_ids {
        if pending.len() >= limit {
            break;
        }
        if let Some(task) = claim(&store, id)? {
            let signal = shutdown.clone();
            let task_timeout = resolve_timeout(task.job.timeout_ms, &reg)
                .unwrap_or_else(|_| Duration::from_millis(transport::DEFAULT_TIMEOUT_MS));
            pending.push(
                thread::Builder::new()
                    .name("radio-catalog-rec".into())
                    .spawn(move || task.execute(&signal, task_timeout, true))
                    .map_err(err)?,
            );
        }
    }
    Ok((pending_count, completed_count, failed_count, has_active))
}
