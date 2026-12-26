use super::*;
use recording::Output;
use std::sync::{
    atomic::{AtomicBool, Ordering},
    Arc,
};

#[derive(Clone, Serialize, Deserialize)]
pub(super) struct Job {
    pub id: u64,
    pub entry: Entry,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    episode: Option<Entry>,
    pub start: u64,
    pub duration: u64,
    pub folder: PathBuf,
    repeat_seconds: u64,
    state: String,
    attempt: String,
    error: String,
    output: Option<Output>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    staged: Option<Output>,
}

impl Job {
    fn due(&self, time: u64) -> bool {
        matches!(
            self.state.as_str(),
            "scheduled" | "recording" | "publishing"
        ) && self.start <= time
    }
    pub(super) fn temporary(&self) -> PathBuf {
        self.folder
            .join(format!("Recording-{}-{}.part", self.id, self.attempt))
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
            episode: None,
            ..self.clone()
        }))
    }
}

fn finish(
    data: &mut Catalog,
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
        next.id = data.id()?;
        data.jobs.push(next);
    }
    Ok(result)
}

struct Claim {
    store: Store,
    job: Job,
    // Advisory ownership is released by the OS even on abnormal process exit.
    _lock: File,
}

fn ownership(store: &Store, id: u64) -> R<Option<File>> {
    let lock = File::options()
        .read(true)
        .write(true)
        .create(true)
        .truncate(false)
        .open(store.0.join(format!("recording-{id}.lock")))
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
        if job.state == "publishing" {
            // The bytes are already durable. Finish publication without reacquiring media.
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
            job.attempt = crate::queue::id();
        }
        Ok(Some(Claim {
            store: store.clone(),
            job: data.jobs[index].clone(),
            _lock: lock,
        }))
    })
}

impl Claim {
    /// The publisher's first playable enclosure is the current episode. Keep
    /// the feed as the recurring source and pin the selected episode per run.
    fn recording_source(&self) -> R<Option<Job>> {
        let job = &self.job;
        if job.entry.kind != "feed" {
            return Ok(Some(job.clone()));
        }
        let rows = feed_rows(&job.entry)?;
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
            data.merge(rows, false)?;
            let episode = data
                .entries
                .iter()
                .find(|e| {
                    e.feed == first.feed
                        && ((!first.guid.is_empty() && e.guid == first.guid) || e.url == first.url)
                })
                .cloned()
                .ok_or("Episode is missing after refresh")?;
            let duplicate = data.jobs.iter().any(|j| {
                j.id != job.id
                    && j.episode.as_ref().unwrap_or(&j.entry).id == episode.id
                    && (matches!(j.state.as_str(), "recording" | "publishing")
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
        if !job.attempt.bytes().all(|c| c.is_ascii_digit() || c == b'-')
            || output.path.parent() != Some(job.folder.as_path())
        {
            return Err("Invalid recording publication path".into());
        }
        let publish = (|| -> R<()> {
            if fs::metadata(&temp).map_err(err)?.len() != output.bytes || output.bytes == 0 {
                return Err("Staged recording length changed".into());
            }
            // Keep the staging link until the final catalog write succeeds. A
            // restart between link and commit can verify and finish the same copy.
            match fs::hard_link(&temp, &output.path) {
                Ok(()) => Ok(()),
                Err(e)
                    if e.kind() == std::io::ErrorKind::AlreadyExists
                        && self.job.state == "publishing" =>
                {
                    if crate::net::digest(&temp)? != crate::net::digest(&output.path)? {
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
                Ok(()) => finish(data, i, "completed", String::new(), Some(output)),
                Err(e) => finish(
                    data,
                    i,
                    "failed",
                    format!("Publish failed: {e}. Staged at {}", temp.display()),
                    None,
                ),
            }
        })?;
        if result.state == "completed" {
            let _ = fs::remove_file(temp);
        }
        Ok(result)
    }

    fn execute(self, shutdown: &AtomicBool) -> R<Job> {
        let job = &self.job;
        if job.state == "publishing" {
            return self.publish(job);
        }
        if job.state == "missed" {
            return Ok(job.clone());
        }
        let mut last_check = Instant::now();
        let mut modified = None;
        let result = self.recording_source().and_then(|source| {
            let Some(source) = source else {
                return Ok(None);
            };
            recording::record(&source, || {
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
                data.jobs[i].state = "scheduled".into();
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

pub(super) fn operation(store: &Store, req: &Request) -> R<Value> {
    match req.action.as_str() {
        "jobs" => {
            let data = store.read()?;
            let jobs = data
                .jobs
                .iter()
                .rev()
                .filter(|j| req.id.is_none_or(|id| id == j.id))
                .collect::<Vec<_>>();
            let count = jobs.len();
            let rows = jobs
                .into_iter()
                .skip(req.offset)
                .take(req.limit.unwrap_or(100))
                .collect::<Vec<_>>();
            let settings = crate::engine_cli::runtime_settings()?;
            Ok(
                json!({"total":count,"jobs":rows,"scheduler_enabled":settings.get_bool("radio.scheduler_enabled").map_err(err)?}),
            )
        }
        "cancel" | "retry" => store.update(|data| {
            let id = req.id()?;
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
            }
            Ok(json!({"job":job}))
        }),
        "run_due" => {
            let mut results = Vec::new();
            for batch in due(store)?.chunks(workers()) {
                thread::scope(|scope| -> R<()> {
                    let mut handles = Vec::new();
                    for &id in batch {
                        if let Some(task) = claim(store, id)? {
                            handles
                                .push(scope.spawn(move || task.execute(&AtomicBool::new(false))));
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
            Ok(json!({"jobs":results,"failed":failures}))
        }
        _ => {
            let entry = req.target(store)?;
            let settings = crate::engine_cli::runtime_settings()?;
            let duration = req
                .duration
                .unwrap_or(settings.get_int("radio.duration_seconds").map_err(err)? as u64);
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
            let folder = req.folder.clone().unwrap_or(PathBuf::from(
                settings.get_text("radio.recording_folder").map_err(err)?,
            ));
            let folder = if folder.as_os_str().is_empty() {
                store.0.join("Recordings")
            } else {
                std::path::absolute(folder).map_err(err)?
            };
            let (job, immediate) = store.update(|data| {
                if data.jobs.iter().any(|j| {
                    j.entry.url == entry.url
                        && j.start == start
                        && matches!(j.state.as_str(), "scheduled" | "recording" | "publishing")
                }) {
                    return Err("This source is already scheduled at that time".into());
                }
                let mut job = Job {
                    id: data.id()?,
                    entry,
                    episode: None,
                    start,
                    duration,
                    folder,
                    repeat_seconds,
                    state: "scheduled".into(),
                    attempt: String::new(),
                    error: String::new(),
                    output: None,
                    staged: None,
                };
                let immediate = if req.action == "record" {
                    let lock = ownership(store, job.id)?.ok_or("Recording already claimed")?;
                    job.state = "recording".into();
                    job.attempt = crate::queue::id();
                    Some(Claim {
                        store: store.clone(),
                        job: job.clone(),
                        _lock: lock,
                    })
                } else {
                    None
                };
                data.jobs.push(job.clone());
                Ok((job, immediate))
            })?;
            if let Some(task) = immediate {
                let result = task.execute(&AtomicBool::new(false))?;
                if !matches!(result.state.as_str(), "completed" | "unchanged") {
                    return Err(format!(
                        "Recording {} {}: {}",
                        job.id, result.state, result.error
                    ));
                }
                return Ok(json!({"job":result}));
            }
            Ok(json!({"job":job}))
        }
    }
}

/// Poll only while the desktop or serving process is alive. One-shot commands
/// use the same claim and publication path without starting a daemon.
pub(crate) struct Worker {
    stop: Arc<AtomicBool>,
    handle: Option<thread::JoinHandle<()>>,
}
impl Worker {
    pub(crate) fn start() -> Self {
        let stop = Arc::new(AtomicBool::new(false));
        let shutdown = stop.clone();
        let handle = thread::spawn(move || {
            let store = Store::current();
            let mut pending = Vec::<thread::JoinHandle<R<Job>>>::new();
            let mut previous = String::new();
            let mut stamp = None;
            let mut wake = 0;
            while !shutdown.load(Ordering::Relaxed) {
                let poll = (|| -> R<()> {
                    for index in (0..pending.len()).rev() {
                        if pending[index].is_finished() {
                            pending
                                .swap_remove(index)
                                .join()
                                .map_err(|_| "Recording thread stopped")??;
                        }
                    }
                    let modified = match fs::metadata(store.path()) {
                        Ok(meta) => meta.modified().ok(),
                        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(()),
                        Err(e) => return Err(err(e)),
                    };
                    if modified.is_some() && stamp == modified && now() < wake {
                        return Ok(());
                    }
                    let mut jobs = store.read()?.jobs;
                    jobs.retain(|j| {
                        matches!(j.state.as_str(), "scheduled" | "recording" | "publishing")
                    });
                    jobs.sort_by_key(|j| (j.start, j.id));
                    stamp = modified;
                    wake = jobs.first().map_or(u64::MAX, |j| j.start);
                    let time = now();
                    let jobs = jobs
                        .into_iter()
                        .filter(|j| j.due(time))
                        .map(|j| j.id)
                        .collect::<Vec<_>>();
                    if jobs.is_empty()
                        || !crate::engine_cli::runtime_settings()?
                            .get_bool("radio.scheduler_enabled")
                            .map_err(err)?
                    {
                        return Ok(());
                    }
                    crate::engine_cli::sync_memory_budget_settings()?;
                    let limit = workers();
                    for id in jobs {
                        if pending.len() >= limit {
                            break;
                        }
                        if let Some(task) = claim(&store, id)? {
                            let signal = shutdown.clone();
                            pending.push(
                                thread::Builder::new()
                                    .spawn(move || task.execute(&signal))
                                    .map_err(err)?,
                            );
                        }
                    }
                    Ok(())
                })();
                let message = poll.err().unwrap_or_default();
                if !message.is_empty() && message != previous {
                    eprintln!("Radio scheduler: {message}");
                }
                previous = message;
                thread::park_timeout(Duration::from_secs(1));
            }
            for task in pending {
                let _ = task.join();
            }
        });
        Self {
            stop,
            handle: Some(handle),
        }
    }
}
impl Drop for Worker {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
        if let Some(handle) = self.handle.take() {
            handle.thread().unpark();
            let _ = handle.join();
        }
    }
}
