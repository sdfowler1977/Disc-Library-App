use crate::{disc::*, media};
use std::{
    collections::{HashMap, VecDeque},
    fs::{self, File},
    io::{Read, Write},
    path::{Path, PathBuf},
    sync::{
        atomic::{AtomicBool, AtomicU64, Ordering},
        mpsc::Sender,
        Arc, Condvar, Mutex, MutexGuard, OnceLock, TryLockError, Weak,
    },
    thread,
    time::{Duration, Instant, SystemTime},
};
pub fn home() -> PathBuf {
    crate::overrides::data_home()
}
pub fn id() -> String {
    format!(
        "{}-{}",
        SystemTime::now()
            .duration_since(SystemTime::UNIX_EPOCH)
            .unwrap_or_default()
            .as_nanos(),
        std::process::id()
    )
}
static NEXT_SAVE_SEQ: AtomicU64 = AtomicU64::new(0);

/// A physical drive is exclusive while it is being read or ejected. Locks
/// are keyed by device path, so distinct drives can make progress together.
pub(crate) fn reader_lock(drive: &Drive) -> Arc<Mutex<()>> {
    static LOCKS: OnceLock<Mutex<HashMap<String, Weak<Mutex<()>>>>> = OnceLock::new();
    let path = drive
        .root
        .canonicalize()
        .unwrap_or_else(|_| drive.root.clone())
        .to_string_lossy()
        .into_owned();
    let key = if cfg!(windows) {
        path.to_lowercase()
    } else {
        path
    };
    let mut locks = LOCKS
        .get_or_init(|| Mutex::new(HashMap::new()))
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    if let Some(lock) = locks.get(&key).and_then(Weak::upgrade) {
        return lock;
    }
    let lock = Arc::new(Mutex::new(()));
    locks.insert(key, Arc::downgrade(&lock));
    lock
}

/// Wait for a physical drive without pinning a worker slot and remain
/// cancellable while another task is using that device.
pub(crate) fn lock_reader<'a>(lock: &'a Mutex<()>, stop: &AtomicBool) -> R<MutexGuard<'a, ()>> {
    loop {
        if stop.load(Ordering::Acquire) {
            return Err("Drive worker interrupted".into());
        }
        match lock.try_lock() {
            Ok(guard) => return Ok(guard),
            Err(TryLockError::Poisoned(_)) => return Err("Drive worker interrupted".into()),
            Err(TryLockError::WouldBlock) => thread::sleep(Duration::from_millis(100)),
        }
    }
}

/// Acquire a physical drive lock for a worker job while preserving its
/// scheduler permit across all active work. If the drive is already busy, the
/// worker slot is released only while blocked waiting on the drive lock and
/// reacquired for the same batch before returning.
pub(crate) fn lock_reader_with_permit<'a>(
    lock: &'a Mutex<()>,
    stop: &AtomicBool,
    scheduler: &Arc<JobScheduler>,
    permit: &mut Option<JobPermit>,
) -> R<MutexGuard<'a, ()>> {
    if stop.load(Ordering::Acquire) {
        return Err("Drive worker interrupted".into());
    }
    match lock.try_lock() {
        Ok(guard) => return Ok(guard),
        Err(TryLockError::Poisoned(_)) => return Err("Drive worker interrupted".into()),
        Err(TryLockError::WouldBlock) => {}
    }
    let batch_id = permit.as_ref().and_then(JobPermit::batch_id);
    drop(permit.take());
    let guard = lock_reader(lock, stop)?;
    let reacquired = scheduler
        .acquire_worker(stop, batch_id)
        .ok_or("Stopped before a disc worker became available")?;
    *permit = Some(reacquired);
    Ok(guard)
}

fn lock_reader_for_job<'a>(
    lock: &'a Mutex<()>,
    stop: &AtomicBool,
    worker_slot: Option<(&Arc<JobScheduler>, &mut Option<JobPermit>)>,
) -> R<MutexGuard<'a, ()>> {
    match worker_slot {
        Some((scheduler, permit)) => lock_reader_with_permit(lock, stop, scheduler, permit),
        None => lock_reader(lock, stop),
    }
}

struct BatchState {
    active: usize,
    limit: usize,
    released: bool,
}

struct QueuedTask {
    batch_id: Option<u64>,
    stop: Arc<AtomicBool>,
    run: Box<dyn FnOnce(JobPermit) + Send + 'static>,
    on_stopped: Box<dyn FnOnce() + Send + 'static>,
    on_error: Box<dyn FnOnce(String) + Send + 'static>,
}

struct SchedulerState {
    active: usize,
    unbatched_active: usize,
    live_threads: usize,
    spawned_threads: usize,
    peak_live_threads: usize,
    peak_active: usize,
    queue: VecDeque<QueuedTask>,
    next_batch_id: u64,
    batches: HashMap<u64, BatchState>,
}

impl SchedulerState {
    fn batch_allows(&self, batch_id: Option<u64>) -> bool {
        match batch_id {
            None => true,
            Some(id) => self
                .batches
                .get(&id)
                .map_or(true, |batch| batch.active < batch.limit),
        }
    }

    fn total_batch_limit(&self) -> usize {
        self.batches
            .values()
            .fold(0usize, |acc, batch| acc.saturating_add(batch.limit))
    }

    fn has_queued_for_batch(&self, id: u64) -> bool {
        self.queue.iter().any(|task| task.batch_id == Some(id))
    }

    fn increment_active(&mut self, batch_id: Option<u64>) {
        self.active += 1;
        if batch_id.is_none() {
            self.unbatched_active += 1;
        }
        self.peak_active = self.peak_active.max(self.active);
        if let Some(id) = batch_id {
            if let Some(batch) = self.batches.get_mut(&id) {
                batch.active += 1;
            }
        }
    }

    fn decrement_active(&mut self, batch_id: Option<u64>) {
        self.active = self.active.saturating_sub(1);
        if batch_id.is_none() {
            self.unbatched_active = self.unbatched_active.saturating_sub(1);
        }
        if let Some(id) = batch_id {
            let queued = self.has_queued_for_batch(id);
            let remove = if let Some(batch) = self.batches.get_mut(&id) {
                batch.active = batch.active.saturating_sub(1);
                batch.released && batch.active == 0 && !queued
            } else {
                false
            };
            if remove {
                self.batches.remove(&id);
            }
        }
    }

    fn cleanup_released_batches(&mut self) {
        let removable: Vec<u64> = self
            .batches
            .iter()
            .filter_map(|(&id, batch)| {
                (batch.released && batch.active == 0 && !self.has_queued_for_batch(id))
                    .then_some(id)
            })
            .collect();
        for id in removable {
            self.batches.remove(&id);
        }
    }

    fn drain_stopped(&mut self) -> Vec<Box<dyn FnOnce() + Send + 'static>> {
        let mut stopped = Vec::new();
        let mut idx = 0;
        while idx < self.queue.len() {
            if self.queue[idx].stop.load(Ordering::Acquire) {
                let task = self.queue.remove(idx).expect("queued task at valid index");
                stopped.push(task.on_stopped);
            } else {
                idx += 1;
            }
        }
        if !stopped.is_empty() {
            self.cleanup_released_batches();
        }
        stopped
    }
}

/// A worker pool for independent disc jobs.
///
/// Pools created with `JobScheduler::new(limit)` enforce a fixed pool bound
/// across all permits and worker threads. The default pool created with
/// `JobScheduler::unbounded(unbatched_limit)` bounds unbatched default work
/// while honouring every explicit batch's requested worker count without
/// clamping it to host CPU parallelism. No worker thread is ever spawned
/// before acquiring a permit.
pub(crate) struct JobScheduler {
    limit: Option<usize>,
    unbatched_limit: usize,
    state: Mutex<SchedulerState>,
    available: Condvar,
}

pub(crate) struct BatchHandle {
    scheduler: Arc<JobScheduler>,
    id: u64,
    limit: usize,
}

impl BatchHandle {
    pub(crate) fn id(&self) -> u64 {
        self.id
    }

    #[allow(dead_code)]
    pub(crate) fn limit(&self) -> usize {
        self.limit
    }
}

impl Drop for BatchHandle {
    fn drop(&mut self) {
        let mut state = self
            .scheduler
            .state
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let queued = state.has_queued_for_batch(self.id);
        let remove = if let Some(batch) = state.batches.get_mut(&self.id) {
            batch.released = true;
            batch.active == 0 && !queued
        } else {
            false
        };
        if remove {
            state.batches.remove(&self.id);
        }
    }
}

struct WorkerThreadGuard {
    scheduler: Arc<JobScheduler>,
    dispatch_on_drop: bool,
}

impl Drop for WorkerThreadGuard {
    fn drop(&mut self) {
        {
            let mut state = self
                .scheduler
                .state
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            state.live_threads = state.live_threads.saturating_sub(1);
            self.scheduler.available.notify_all();
        }
        if self.dispatch_on_drop {
            self.scheduler.dispatch_available();
        }
    }
}

impl JobScheduler {
    fn with_limits(limit: Option<usize>, unbatched_limit: usize) -> R<Arc<Self>> {
        if limit == Some(0) || unbatched_limit == 0 {
            return Err("Disc worker count must be positive".into());
        }
        Ok(Arc::new(Self {
            limit,
            unbatched_limit,
            state: Mutex::new(SchedulerState {
                active: 0,
                unbatched_active: 0,
                live_threads: 0,
                spawned_threads: 0,
                peak_live_threads: 0,
                peak_active: 0,
                queue: VecDeque::new(),
                next_batch_id: 1,
                batches: HashMap::new(),
            }),
            available: Condvar::new(),
        }))
    }

    pub(crate) fn new(limit: usize) -> R<Arc<Self>> {
        Self::with_limits(Some(limit), limit)
    }

    pub(crate) fn unbounded(unbatched_limit: usize) -> R<Arc<Self>> {
        Self::with_limits(None, unbatched_limit)
    }

    #[allow(dead_code)]
    pub(crate) fn limit(&self) -> Option<usize> {
        self.limit
    }

    fn can_activate(&self, state: &SchedulerState, batch_id: Option<u64>) -> bool {
        if !state.batch_allows(batch_id) {
            return false;
        }
        match self.limit {
            Some(limit) => state.active < limit,
            None => match batch_id {
                Some(_) => true,
                None => state.unbatched_active < self.unbatched_limit,
            },
        }
    }

    fn can_spawn_thread(&self, state: &SchedulerState, batch_id: Option<u64>) -> bool {
        if !self.can_activate(state, batch_id) {
            return false;
        }
        match self.limit {
            Some(limit) => state.live_threads < limit,
            None => {
                let cap = self
                    .unbatched_limit
                    .saturating_add(state.total_batch_limit());
                state.live_threads < cap
            }
        }
    }

    pub(crate) fn register_batch(self: &Arc<Self>, requested: usize) -> BatchHandle {
        let effective = match self.limit {
            Some(limit) => requested.max(1).min(limit),
            None => requested.max(1),
        };
        let mut state = self
            .state
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let id = state.next_batch_id;
        state.next_batch_id = state.next_batch_id.wrapping_add(1).max(1);
        state.batches.insert(
            id,
            BatchState {
                active: 0,
                limit: effective,
                released: false,
            },
        );
        BatchHandle {
            scheduler: Arc::clone(self),
            id,
            limit: effective,
        }
    }

    #[cfg(test)]
    pub(crate) fn acquire(self: &Arc<Self>, stop: &AtomicBool) -> Option<JobPermit> {
        self.acquire_inner(stop, None, false)
    }

    pub(crate) fn acquire_worker(
        self: &Arc<Self>,
        stop: &AtomicBool,
        batch_id: Option<u64>,
    ) -> Option<JobPermit> {
        self.acquire_inner(stop, batch_id, true)
    }

    fn acquire_inner(
        self: &Arc<Self>,
        stop: &AtomicBool,
        batch_id: Option<u64>,
        from_worker: bool,
    ) -> Option<JobPermit> {
        let mut state = self
            .state
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        loop {
            if stop.load(Ordering::Acquire) {
                return None;
            }
            if self.can_activate(&state, batch_id) {
                state.increment_active(batch_id);
                return Some(JobPermit {
                    scheduler: Arc::clone(self),
                    batch_id,
                    from_worker,
                });
            }
            let waited = self
                .available
                .wait_timeout(state, Duration::from_millis(100));
            state = match waited {
                Ok((guard, _)) => guard,
                Err(poisoned) => poisoned.into_inner().0,
            };
        }
    }

    pub(crate) fn drain_stopped(&self) {
        let stopped = {
            let mut state = self
                .state
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            state.drain_stopped()
        };
        for callback in stopped {
            callback();
        }
    }

    fn try_take_next_task(self: &Arc<Self>) -> Option<(QueuedTask, JobPermit)> {
        let (stopped, next) = {
            let mut state = self
                .state
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            let stopped = state.drain_stopped();
            let found = state
                .queue
                .iter()
                .position(|task| self.can_activate(&state, task.batch_id));
            let next = found.map(|idx| {
                let task = state.queue.remove(idx).expect("runnable queued task");
                state.increment_active(task.batch_id);
                let permit = JobPermit {
                    scheduler: Arc::clone(self),
                    batch_id: task.batch_id,
                    from_worker: true,
                };
                (task, permit)
            });
            (stopped, next)
        };
        for callback in stopped {
            callback();
        }
        next
    }

    fn spawn_worker_with_permit(
        self: &Arc<Self>,
        first_task: QueuedTask,
        first_permit: JobPermit,
        mut thread_guard: WorkerThreadGuard,
    ) -> R<()> {
        let scheduler = Arc::clone(self);
        let QueuedTask {
            run: first_run,
            on_error,
            ..
        } = first_task;
        match thread::Builder::new()
            .name("disc-worker".into())
            .spawn(move || {
                thread_guard.dispatch_on_drop = true;
                let _guard = thread_guard;
                first_run(first_permit);
                while let Some((task, permit)) = scheduler.try_take_next_task() {
                    (task.run)(permit);
                }
            }) {
            Ok(_) => Ok(()),
            Err(error) => {
                let msg = error.to_string();
                on_error(msg.clone());
                Err(msg)
            }
        }
    }

    fn dispatch_available(self: &Arc<Self>) {
        loop {
            let (stopped, candidate) = {
                let mut state = self
                    .state
                    .lock()
                    .unwrap_or_else(|poisoned| poisoned.into_inner());
                let stopped = state.drain_stopped();
                let found = state
                    .queue
                    .iter()
                    .position(|task| self.can_spawn_thread(&state, task.batch_id));
                let candidate = found.map(|idx| {
                    let task = state.queue.remove(idx).expect("runnable queued task");
                    state.increment_active(task.batch_id);
                    state.live_threads += 1;
                    state.spawned_threads += 1;
                    state.peak_live_threads = state.peak_live_threads.max(state.live_threads);
                    let permit = JobPermit {
                        scheduler: Arc::clone(self),
                        batch_id: task.batch_id,
                        from_worker: true,
                    };
                    let guard = WorkerThreadGuard {
                        scheduler: Arc::clone(self),
                        dispatch_on_drop: false,
                    };
                    (task, permit, guard)
                });
                (stopped, candidate)
            };
            for callback in stopped {
                callback();
            }
            let Some((task, permit, guard)) = candidate else {
                break;
            };
            if self.spawn_worker_with_permit(task, permit, guard).is_err() {
                break;
            }
        }
    }

    pub(crate) fn submit_task(
        self: &Arc<Self>,
        batch_id: Option<u64>,
        stop: Arc<AtomicBool>,
        run: impl FnOnce(JobPermit) + Send + 'static,
        on_stopped: impl FnOnce() + Send + 'static,
        on_error: impl FnOnce(String) + Send + 'static,
    ) -> R<()> {
        if stop.load(Ordering::Acquire) {
            on_stopped();
            return Ok(());
        }
        let task = QueuedTask {
            batch_id,
            stop,
            run: Box::new(run),
            on_stopped: Box::new(on_stopped),
            on_error: Box::new(on_error),
        };
        let immediate = {
            let mut state = self
                .state
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            if self.can_spawn_thread(&state, batch_id) {
                state.increment_active(batch_id);
                state.live_threads += 1;
                state.spawned_threads += 1;
                state.peak_live_threads = state.peak_live_threads.max(state.live_threads);
                let permit = JobPermit {
                    scheduler: Arc::clone(self),
                    batch_id,
                    from_worker: true,
                };
                let guard = WorkerThreadGuard {
                    scheduler: Arc::clone(self),
                    dispatch_on_drop: false,
                };
                Some((task, permit, guard))
            } else {
                state.queue.push_back(task);
                None
            }
        };
        if let Some((task, permit, guard)) = immediate {
            self.spawn_worker_with_permit(task, permit, guard)?;
        }
        Ok(())
    }

    #[cfg(test)]
    pub(crate) fn stats(&self) -> (usize, usize, usize, usize, usize) {
        let state = self
            .state
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        (
            state.live_threads,
            state.spawned_threads,
            state.peak_live_threads,
            state.peak_active,
            state.queue.len(),
        )
    }
}

pub(crate) struct JobPermit {
    scheduler: Arc<JobScheduler>,
    batch_id: Option<u64>,
    from_worker: bool,
}

impl JobPermit {
    pub(crate) fn batch_id(&self) -> Option<u64> {
        self.batch_id
    }
}

impl Drop for JobPermit {
    fn drop(&mut self) {
        {
            let mut state = self
                .scheduler
                .state
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            state.decrement_active(self.batch_id);
            self.scheduler.available.notify_all();
        }
        if !self.from_worker {
            self.scheduler.dispatch_available();
        }
    }
}

pub(crate) fn default_job_scheduler() -> Arc<JobScheduler> {
    static SCHEDULER: OnceLock<Arc<JobScheduler>> = OnceLock::new();
    Arc::clone(SCHEDULER.get_or_init(|| {
        let workers = thread::available_parallelism()
            .map(usize::from)
            .unwrap_or(1)
            .max(1);
        JobScheduler::unbounded(workers).expect("the detected worker count is positive")
    }))
}

pub fn save(path: &Path, data: &str) -> R<()> {
    let (tmp, mut f) = (|| -> std::io::Result<(PathBuf, File)> {
        for attempt in 0..1024u32 {
            let seq = NEXT_SAVE_SEQ.fetch_add(1, Ordering::Relaxed);
            let candidate = path.with_extension(format!("{}.{seq}.{attempt}.tmp", id()));
            match File::create_new(&candidate) {
                Ok(file) => return Ok((candidate, file)),
                Err(err) if err.kind() == std::io::ErrorKind::AlreadyExists => continue,
                Err(err) => return Err(err),
            }
        }
        Err(std::io::Error::new(
            std::io::ErrorKind::AlreadyExists,
            "exhausted temporary save file attempts",
        ))
    })()
    .msg()?;
    if let Err(err) = f.write_all(data.as_bytes()).and_then(|_| f.sync_all()) {
        drop(f);
        let _ = fs::remove_file(&tmp);
        return Err(err.to_string());
    }
    drop(f);
    if let Err(err) = fs::rename(&tmp, path) {
        let _ = fs::remove_file(&tmp);
        return Err(err.to_string());
    }
    Ok(())
}
#[derive(Clone, PartialEq, Debug)]
pub struct Config {
    pub dest: String,
    pub height: u32,
    pub auto: bool,
    pub eject: bool,
    pub hw: bool,
    pub detail: bool,
    pub watch: String,
    pub ai: String,
    pub remote: bool,
    pub mcp: bool,
    pub share: bool,
    pub advertise: bool,
    pub device: String,
    pub queen: bool,
    pub quality: crate::quality::Quality,
    pub extra: crate::overrides::ExtraSettings,
}
impl Config {
    pub fn load() -> Self {
        let s = fs::read_to_string(home().join("settings")).unwrap_or_default();
        let mut l = s.lines();
        let mut next = || l.next().unwrap_or("").to_owned();
        Self {
            dest: next(),
            // Any saved target size is honoured. The 1080 default is a starting
            // point for a missing or unreadable row, not an override of a saved one.
            height: {
                let raw = next();
                if raw.trim().is_empty() {
                    1080
                } else {
                    raw.trim().parse().unwrap_or(1080)
                }
            },
            auto: next() == "true",
            // Baseline default: Eject after reading / saving is Off until saved On.
            eject: next() == "true",
            hw: next() != "false",
            detail: next() == "true",
            watch: next(),
            ai: next(),
            remote: next() == "true",
            mcp: next() == "true",
            share: next() == "true",
            advertise: next() == "true",
            // auto, cpu and any discovered device id are preserved. The cpu
            // default is a starting point for a missing row, not a fallback
            // that rewrites a saved device.
            device: {
                let raw = next();
                crate::queue_device::saved_device(&raw).to_owned()
            },
            queen: next() == "true",
            quality: crate::quality::Quality::parse(&next(), &next()).unwrap_or_default(),
            extra: {
                let mut ex = crate::overrides::ExtraSettings::default();
                ex.load_from_lines(l);
                ex
            },
        }
    }
    pub fn data(&self) -> String {
        format!(
            "{}\n{}\n{}\n{}\n{}\n{}\n{}\n{}\n{}\n{}\n{}\n{}\n{}\n{}\n{}\n{}\n",
            self.dest,
            self.height,
            self.auto,
            self.eject,
            self.hw,
            self.detail,
            self.watch,
            self.ai,
            self.remote,
            self.mcp,
            self.share,
            self.advertise,
            self.device,
            self.queen,
            self.quality.rate(),
            self.quality.texture()
        ) + &self.extra.serialize_lines()
    }
    pub fn validate(&self) -> R<()> {
        if self.queen && (!matches!(self.height, 1080 | 2160) || self.remote || self.detail) {
            return Err("Choose 1080p or 4K for the AI DVD mode and disable other enhancement modes.".into());
        }
        if self.dest.is_empty() || !Path::new(&self.dest).is_absolute() {
            return Err("Choose a movie folder first".into());
        }
        if self.remote && (self.ai.is_empty() || self.height == 0) {
            return Err("Choose an AI exchange folder and a target size".into());
        }
        for (a, b) in [
            (&self.dest, &self.watch),
            (&self.dest, &self.ai),
            (&self.ai, &self.watch),
        ] {
            if !a.is_empty() && a.eq_ignore_ascii_case(b) {
                return Err("Use separate movie, intake and AI folders".into());
            }
        }
        Ok(())
    }
}
pub fn lookup(label: &str) -> String {
    let ex = Config::load().extra;
    let titles_path = crate::overrides::resolve_titles_tsv(&home(), &ex).value;
    let custom = fs::read_to_string(titles_path).unwrap_or_default();
    let cat_override = crate::overrides::resolve_catalog_overrides(&home(), &ex).value;
    let cat_text = if cat_override.is_empty() {
        String::new()
    } else {
        fs::read_to_string(&cat_override).unwrap_or_default()
    };
    for row in custom
        .lines()
        .rev()
        .chain(cat_text.lines())
        .chain(include_str!("../catalog.tsv").lines())
    {
        if let Some((k, v)) = row.split_once('\t') {
            if k.eq_ignore_ascii_case(label) {
                return clean(v);
            }
        }
    }
    guess(label)
}
/// Resolves a usable title for a mounted drive. A recognized label wins; a
/// generic or empty label uses the disc's own DVD-Text name; a disc that
/// states no usable name gets a stable serial-qualified working title so an
/// automatic job can start without stopping at Review.
pub(crate) fn drive_title(root: &Path, label: &str, drive: &Drive) -> String {
    let named = lookup(label);
    if !named.is_empty() {
        return named;
    }
    if drive.kind == "DVD" {
        if let Some(names) = crate::disc_optical::ifo::read_dvd_text_names(root) {
            for text in names.disc.into_iter().chain(names.titles.into_iter().flatten()) {
                let title = clean(&text);
                if !title.is_empty() && !crate::disc_identity::reads_generic(&title) {
                    return title;
                }
            }
        }
    }
    drive_fallback_title(drive)
}
fn drive_fallback_title(drive: &Drive) -> String {
    let serial = drive.key.split('-').next().unwrap_or("").trim();
    let serial: String = serial
        .chars()
        .filter(|c| c.is_ascii_alphanumeric())
        .take(12)
        .collect();
    let medium = if drive.kind == "DVD" { "DVD" } else { "disc" };
    if serial.is_empty() {
        format!("Untitled {medium}")
    } else {
        format!("Untitled {medium} {serial}")
    }
}
pub fn remember(label: &str, title: &str) {
    if !label.is_empty()
        && !guess(label).is_empty()
        && !label.contains(['\n', '\t', '\r'])
        && lookup(label) != title
    {
        if let Ok(mut f) = File::options()
            .append(true)
            .create(true)
            .open(home().join("titles.tsv"))
        {
            let _ = writeln!(f, "{label}\t{title}");
        }
    }
}
/// How a job should resolve a destination filename collision when the movie
/// already exists in the destination library folder.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum DuplicateResolution {
    /// Notify `"Duplicate"` with an existing-file quality/sync diagnostic so
    /// the user can choose Replace original, Save side-by-side, or Resync.
    #[default]
    Prompt,
    /// Save the new copy beside the original using a clean suffix such as
    /// `<Title> (AI 1080p).mp4` or `<Title> (Copy 2).mp4` for side-by-side comparison.
    SaveSideBySide,
    /// Atomically replace the existing file ONLY after the new encode passes
    /// 100% frame decode, audio verification, and byte-for-byte copy checks.
    ReplaceExisting,
}

/// Fast pure-Rust inspection of an existing movie file in the destination folder
/// used to guide automatic or one-click duplicate resolution.
#[derive(Clone, Debug, Default)]
pub struct ExistingCopyAudit {
    #[allow(dead_code)]
    pub path: PathBuf,
    pub is_dir: bool,
    pub size_bytes: u64,
    pub height: u32,
    pub video_kbps: u64,
    pub audio_delta_ms: Option<i64>,
    pub speed_drift: bool,
    pub probe_ok: bool,
    pub has_audio: bool,
    /// Present when the existing copy has an objective defect (sync mismatch,
    /// corrupt/missing audio) or is lower quality than the requested target.
    pub upgrade_or_defect_reason: Option<String>,
}

impl ExistingCopyAudit {
    pub fn duplicate_message(&self) -> String {
        if self.is_dir {
            return "Existing title or folder preserved. Rename or Save side-by-side to keep both.".into();
        }
        if let Some(reason) = &self.upgrade_or_defect_reason {
            return format!(
                "Existing copy ({reason}) — click to Replace original, Save side-by-side, or Resync audio."
            );
        }
        let gb = self.size_bytes as f64 / 1e9;
        if self.height > 0 {
            format!(
                "Existing copy ({}p, {gb:.1} GB, synced) — click to Replace original or Save side-by-side.",
                self.height
            )
        } else {
            "Existing title preserved — click to Replace original or Save side-by-side.".into()
        }
    }
}

/// Read the user's configured `disc.duplicate_policy` from `studio.json`.
pub(crate) fn configured_duplicate_policy() -> String {
    fs::read_to_string(home().join("studio.json"))
        .ok()
        .and_then(|raw| crate::settings_registry::SettingsRegistry::from_json(&raw).ok())
        .and_then(|r| r.get_text("disc.duplicate_policy").ok())
        .unwrap_or_else(|| "ask".to_owned())
}

/// Find the existing conflicting file or collection folder for `name` inside `root`.
pub(crate) fn find_existing_copy(root: &Path, name: &str) -> R<Option<PathBuf>> {
    if !root.is_dir() || name.is_empty() {
        return Ok(None);
    }
    let want = name.to_lowercase();
    for x in fs::read_dir(root).msg()? {
        let entry = x.msg()?;
        let p = entry.path();
        let same = |s: &std::ffi::OsStr| s.to_string_lossy().to_lowercase() == want;
        if entry.file_type().msg()?.is_dir() && crate::library::folder(&p) {
            if crate::library::collection_conflict(&p, name)? {
                return Ok(Some(p));
            }
            continue;
        }
        if p.file_name().is_some_and(same) || p.file_stem().is_some_and(same) {
            return Ok(Some(p));
        }
    }
    Ok(None)
}

/// Fast pure-Rust quality & A/V sync audit of an existing destination copy.
pub(crate) fn audit_existing_copy(path: &Path, cfg: &Config) -> ExistingCopyAudit {
    let mut audit = ExistingCopyAudit {
        path: path.to_path_buf(),
        is_dir: path.is_dir(),
        size_bytes: path.metadata().map(|m| m.len()).unwrap_or(0),
        ..Default::default()
    };
    if audit.is_dir {
        return audit;
    }
    let ext = path
        .extension()
        .and_then(|e| e.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    let mut duration_ms = 0u64;
    if matches!(ext.as_str(), "mp4" | "m4v" | "mov") {
        if let Ok(diag) = crate::media_pipeline::audio_sync::analyze_mp4_sync(path) {
            audit.probe_ok = true;
            duration_ms = diag.video_duration_ms;
            audit.speed_drift = diag.suggested_speed_ratio.is_some();
            if let Some(first_a) = diag.audio_tracks.first() {
                audit.has_audio = true;
                audit.audio_delta_ms = Some(first_a.delta_vs_video_ms);
            }
        }
    }
    if let Ok(info) = media::probe(path) {
        audit.probe_ok = true;
        audit.height = info.size.1;
        if info.audio != 0 {
            audit.has_audio = true;
        }
        if duration_ms == 0 && info.ticks > 0 {
            duration_ms = info.ticks as u64 / 10_000;
        }
    }
    if duration_ms > 1000 && audit.size_bytes > 0 {
        audit.video_kbps = (audit.size_bytes.saturating_mul(8)) / duration_ms;
    }
    let target_h = cfg.height;
    audit.upgrade_or_defect_reason = if !audit.probe_ok {
        Some("unreadable or incomplete file".into())
    } else if !audit.has_audio {
        Some("missing audio track".into())
    } else if audit.speed_drift {
        Some("audio/video clock speed drift".into())
    } else if let Some(delta) = audit.audio_delta_ms.filter(|d| d.abs() > 250) {
        Some(format!("audio/video off by {:+} ms", delta))
    } else if target_h >= 720 && audit.height > 0 && audit.height + 100 < target_h {
        Some(format!("{}p vs {}p AI target", audit.height, target_h))
    } else if cfg.queen && audit.height >= 720 && audit.video_kbps > 0 && audit.video_kbps < 4_500 {
        Some(format!(
            "low-bitrate {}p ({:.1} Mbps, likely pre-AI)",
            audit.height,
            audit.video_kbps as f64 / 1000.0
        ))
    } else {
        None
    };
    audit
}

/// Choose a clean, non-colliding side-by-side title in `root` so both copies
/// can be compared directly in the library.
pub(crate) fn unique_side_by_side_title(root: &Path, base_name: &str, cfg: &Config) -> R<String> {
    let base = clean(base_name);
    if base.is_empty() {
        return Err("Enter a valid movie title".into());
    }
    let preferred_tag = if cfg.queen || cfg.detail {
        match cfg.height {
            h if h >= 2160 => "AI 4K",
            h if h >= 1440 => "AI 2K",
            h if h >= 1080 => "AI 1080p",
            _ => "AI",
        }
    } else {
        "New"
    };
    let first = format!("{base} ({preferred_tag})");
    if find_existing_copy(root, &first)?.is_none() {
        return Ok(first);
    }
    let mut n = 2u128;
    loop {
        let candidate = format!("{base} (Copy {n})");
        if find_existing_copy(root, &candidate)?.is_none() {
            return Ok(candidate);
        }
        n = n
            .checked_add(1)
            .ok_or("Could not allocate another side-by-side title")?;
    }
}

#[derive(Clone, Debug, Default)]
pub struct Job {
    pub id: String,
    pub name: String,
    pub label: String,
    pub source: PathBuf,
    pub drive: Option<Drive>,
    pub options: Vec<Title>,
    pub pick: usize,
    pub phase: String,
    pub note: String,
    pub pct: f32,
    pub ready: PathBuf,
    pub saved: PathBuf,
    pub stop: Arc<AtomicBool>,
    pub paused: Arc<AtomicBool>,
    pub manual: Arc<AtomicBool>,
    pub trigger: &'static str,
    pub attempt: String,
    pub external: bool,
    pub worker: String,
    pub expected: u64,
    pub remote_id: String,
    pub donor: Option<PathBuf>,
    pub program: Option<(usize,usize)>,
    pub duplicate_resolution: DuplicateResolution,
    /// Bonus extras found on the job's disc, waiting for the user's review.
    pub extras: Vec<crate::bonus_extras::Extra>,
    /// Per-title failure details from the most recent bonus extras export attempt.
    pub extras_failed: Vec<crate::bonus_extras::FailedExtra>,
}
impl Job {
    pub fn new(mut p: PathBuf, mut d: Option<Drive>) -> Self {
        if d.is_none() {
            if let Some(drive) = crate::disc::drive_for_path(&p) {
                if p.is_dir() {
                    p = drive.root.clone();
                }
                d = Some(drive);
            }
        }
        let label = if let Some(x) = &d {
            x.label.clone()
        } else {
            let file = p.file_name().unwrap_or_default();
            Path::new(file)
                .file_stem()
                .unwrap_or_default()
                .to_string_lossy()
                .into_owned()
        };
        let name = if let Some(drive) = d.as_ref() {
            let named = lookup(&label);
            if (drive.key == "abed7703-ALICE_IN_WONDERLAND"
                || (cfg!(target_os = "linux") && drive.label == "ALICE_IN_WONDERLAND"))
                && named == guess(&label)
            {
                "Alice in Wonderland (1951)".into()
            } else if !named.is_empty() {
                named
            } else {
                let reader = reader_lock(drive);
                let title = match reader.try_lock() {
                    Ok(_permit) => drive_title(&p, &label, drive),
                    Err(_) => drive_fallback_title(drive),
                };
                title
            }
        } else {
            lookup(&label)
        };
        Self {
            id: id(),
            name,
            label,
            source: p,
            drive: d,
            phase: "Scanning".into(),
            ..Default::default()
        }
    }
    // A failed automatic menu attempt can be superseded by a later save.
    // Keep the original job details. Never dismiss a failed edition, a
    // partially read movie, or a failure on a different volume.
    pub fn resolved_menu<'a>(&self, jobs: &'a [Job]) -> Option<&'a Job> {
        if self.phase != "Needs selection" && (self.phase != "Attention" || !(self.note.starts_with("Menu action did not open")
            || self.note.starts_with("Play did not select a feature"))) { return None; }
        let disc = self.drive.as_ref()?;
        if disc.key.is_empty() || disc.kind != "DVD" { return None; }
        let stamp = |id: &str| id.split('-').next()?.parse::<u128>().ok();
        let failed = stamp(&self.id)?;
        jobs.iter().find(|j| j.phase == "Saved" && stamp(&j.id).is_some_and(|t| t > failed)
            && j.drive.as_ref().is_some_and(|d| d.key == disc.key && d.kind == disc.kind))
    }
    pub fn needs_review(&self, jobs: &[Job]) -> bool {
        !self.active()
            && !matches!(
                self.phase.as_str(),
                "Saved" | "Archived" | "Bonus disc" | "Skipped"
            )
            && self.resolved_menu(jobs).is_none()
    }
    pub fn active(&self) -> bool {
        matches!(
            self.phase.as_str(),
            "Scanning"
                | "Reading"
                | "Recovering"
                | "Selecting"
                | "DVD menu"
                | "Queued"
                | "Converting"
                | "Verifying"
                | "Saving"
                | "Sending"
                | "Checking"
                | "Waiting"
        )
    }
    pub fn local(&self) -> PathBuf {
        let root=home().join("cache").join(&self.id);
        if let Some((i,_))=self.program{root.join("programs").join(i.to_string())}else{root}
    }
    pub fn title(&self) -> String {
        if self.name.is_empty() {
            if self.label.is_empty() {
                "Untitled".into()
            } else {
                self.label.clone()
            }
        } else {
            self.name.clone()
        }
    }
    pub fn playable(&self) -> PathBuf {
        if let Some(p)=self.recovery_preview(){return p}
        if !self.saved.as_os_str().is_empty() {
            return self.saved.clone();
        }
        if !self.ready.as_os_str().is_empty() {
            return self.ready.clone();
        }
        self.options
            .get(self.pick)
            .and_then(|t| t.parts.first())
            .map(|s| s.path.clone())
            .unwrap_or_else(|| self.source.clone())
    }
    fn check(&self) -> R<()> {
        while !self.stop.load(Ordering::Relaxed) {
            if !self.worker.is_empty() {
                if self.signal("stop").exists() {return Err("Stopped by user".into())}
                if self.signal("pause").exists() {
                    thread::sleep(Duration::from_millis(200));
                    continue;
                }
            }
            if !self.paused.load(Ordering::Relaxed) {break;}
            thread::sleep(Duration::from_millis(100))
        }
        if self.stop.load(Ordering::Relaxed) {
            Err("Stopped by user".into())
        } else {
            Ok(())
        }
    }
    pub fn persist(&self) -> R<()> {
        let dir = self.local();
        if self.phase != "Saved" && saved_job(&dir).is_some() {
            return Err("This job was already saved. Refreshing the queue.".into());
        }
        fs::create_dir_all(&dir).msg()?;
        let extras = if self.extras.is_empty() {
            String::new()
        } else {
            serde_json::to_string(&self.extras).map_err(|e| e.to_string())?
        };
        let extras_failed = if self.extras_failed.is_empty() {
            String::new()
        } else {
            serde_json::to_string(&self.extras_failed).map_err(|e| e.to_string())?
        };
        save(
            &dir.join("job"),
            &format!(
                "{}\n{}\n{}\n{}\n{}\n{}\n{}\n{}\n{}\n{}\n{}\n{}\n{}\n{}\n{}\n",
                self.name,
                self.label,
                self.source.display(),
                self.ready.display(),
                self.saved.display(),
                self.phase,
                self.note.replace(['\r', '\n'], " "),
                self.expected,
                self.remote_id,
                self.pick,
                self.drive.as_ref().map(|x| x.key.as_str()).unwrap_or(""),
                self.drive.as_ref().map(|x| x.kind.as_str()).unwrap_or(""),
                self.donor
                    .as_ref()
                    .map(|x| x.display().to_string())
                    .unwrap_or_default(),
                extras,
                extras_failed
            ),
        )
    }
    fn event(&mut self, tx: &Sender<Job>, phase: &str, pct: f32, note: &str) {
        let transition = phase != self.phase;
        if transition {crate::reliability::phase(self,phase,note);}
        self.phase = phase.into();
        self.pct = pct;
        self.note = note.into();
        if let Some((idx,total))=self.program{
            if self.active(){
                let mut progress=self.clone();
                progress.note=format!("{idx}/{total}  ·  {}  ·  {note}",self.name);
                progress.program=None;
                progress.publish_status(transition);
                let _=tx.send(progress);
            }
            return;
        }
        self.publish_status(transition);
        crate::reliability::progress(self,transition);
        if transition && self.drive.is_some() && !self.id.is_empty() {
            // Append small stage records separately from the current job.
            // A subsequent retry must not erase the previous failure.
            let record = serde_json::json!({
                "phase": phase, "message": note,
                "time": SystemTime::now().duration_since(SystemTime::UNIX_EPOCH).unwrap_or_default().as_secs()
            });
            if let Ok(mut history) = fs::OpenOptions::new().create(true).append(true)
                .open(self.local().join("stages.jsonl")) {
                let _ = writeln!(history, "{record}");
            }
        }
        let _ = tx.send(self.clone());
    }
    fn notify_outcome(&self) {
        use disc_library::job_notifications::{finished, Event, Kind};
        // A review, cancellation, duplicate or bonus disc is not a failed
        // conversion. The parent owns the single result for multi-title jobs.
        let event = match self.phase.as_str() {
            "Saved" | "Archived" => Event::Success,
            "Attention" | "Needs file" | "Needs selection" => Event::Failure,
            _ => return,
        };
        let kind = if self.drive.is_some() || self.source.is_dir() {
            Kind::Disc
        } else {
            Kind::Conversion
        };
        finished(kind, event, &self.title(), Some(&self.id), &self.phase);
    }
    pub fn spawn(mut self, tx: Sender<Job>, cfg: Config, approve: bool) {
        let mut fallback = self.clone();
        if let Err(error) =
            self.spawn_with_scheduler(tx.clone(), cfg, approve, default_job_scheduler())
        {
            fallback.phase = "Attention".into();
            fallback.note = format!("Cannot start disc worker: {error}");
            let _ = tx.send(fallback);
        }
    }

    pub(crate) fn spawn_with_scheduler(
        self,
        tx: Sender<Job>,
        cfg: Config,
        approve: bool,
        scheduler: Arc<JobScheduler>,
    ) -> R<()> {
        self.spawn_in_batch(tx, cfg, approve, scheduler, None)
    }

    pub(crate) fn spawn_in_batch(
        self,
        tx: Sender<Job>,
        cfg: Config,
        approve: bool,
        scheduler: Arc<JobScheduler>,
        batch_id: Option<u64>,
    ) -> R<()> {
        let stop = Arc::clone(&self.stop);
        let mut stopped_job = self.clone();
        let stopped_tx = tx.clone();
        let mut error_job = self.clone();
        let error_tx = tx.clone();
        let run_scheduler = Arc::clone(&scheduler);
        let mut job = self;
        scheduler.submit_task(
            batch_id,
            stop,
            move |permit| {
                if job.stop.load(Ordering::Acquire) {
                    job.event(
                        &tx,
                        "Stopped",
                        0.,
                        "Stopped before a worker became available",
                    );
                    let _ = job.persist();
                    return;
                }
                let _owner = match job.own_job() {
                    Ok(v) => v,
                    Err(e) => {
                        job.phase = "Attention".into();
                        job.note = e;
                        let _ = tx.send(background_job(&job.local()).unwrap_or(job));
                        return;
                    }
                };
                // A completed recovery may have been published between opening
                // the job dialog and clicking Retry. Never overwrite that receipt.
                if let Some(done) = saved_job(&job.local()) {
                    let _ = tx.send(done);
                    return;
                }
                crate::reliability::begin(&mut job, &cfg, approve);
                // Record the attempt before any drive, network, or engine access.
                if let Err(e) = job.persist() {
                    job.event(
                        &tx,
                        "Attention",
                        0.,
                        &format!("Cannot write local job history. {e}"),
                    );
                    crate::reliability::finish(&job);
                    drop(_owner);
                    job.notify_outcome();
                    return;
                }
                let outcome = job.run(&tx, &cfg, approve, &run_scheduler, permit);
                if let Err(e) = outcome {
                    let phase = if job.check().is_err() || e == "DVD menu cancelled" {
                        "Stopped"
                    } else if e.contains("-2147286263") || e.contains("Protected") {
                        "Needs file"
                    } else if e.ends_with("Choose DVD menu to select Play manually.") {
                        "Needs selection"
                    } else if e.starts_with("Existing") {
                        "Duplicate"
                    } else {
                        "Attention"
                    };
                    let msg = if phase == "Needs file" {
                        "Encrypted disc. Pair a playable video file or use the intake folder."
                    } else {
                        &e
                    };
                    let idle;
                    let msg = if phase == "Attention"
                        && msg.starts_with("Incomplete DVD")
                        && job.recovery_preview_path().is_some()
                    {
                        idle = format!("{msg} Safe to eject.");
                        &idle
                    } else {
                        msg
                    };
                    job.event(&tx, phase, 0.0, msg)
                }
                let _ = job.persist();
                if job.drive.is_some() {
                    crate::reliability::finish(&job);
                }
                drop(_owner);
                job.notify_outcome();
            },
            move || {
                stopped_job.event(
                    &stopped_tx,
                    "Stopped",
                    0.,
                    "Stopped before a worker became available",
                );
                let _ = stopped_job.persist();
            },
            move |error| {
                error_job.phase = "Attention".into();
                error_job.note = format!("Cannot start disc worker: {error}");
                let _ = error_tx.send(error_job);
            },
        )
    }
    fn export_bonus_disc_extras(
        &mut self,
        tx: &Sender<Job>,
        cfg: &Config,
        d: &Drive,
        scan: &crate::bonus_extras::Scan,
    ) -> R<()> {
        self.event(tx, "Bonus extras", 0.05, "Saving the bonus extras from this disc");
        let scratch = self.local().join("extras");
        let options = crate::bonus_extras::ExportOptions {
            movie: crate::bonus_extras::movie_name_from_label(&d.label),
            folder: crate::bonus_extras::configured_folder(),
            name_template: crate::bonus_extras::configured_name_template(),
            container: "auto".into(),
            height: 0,
            replace: false,
            titles: vec![],
        };
        let result = crate::bonus_extras::export_disc(
            &d.root,
            Path::new(&cfg.dest),
            &scratch,
            scan,
            &options,
            |f, stage| {
                self.event(tx, "Bonus extras", f, stage);
                Ok(())
            },
        );
        let _ = fs::remove_dir_all(&scratch);
        let report = result?;
        if report.saved.is_empty() {
            return Err("No bonus extras were saved".into());
        }
        let mut note = format!("{} bonus extras saved", report.saved.len());
        if report.duplicates_skipped > 0 {
            note.push_str(&format!(" · {} duplicate skipped", report.duplicates_skipped));
        }
        for s in &report.saved {
            if let Ok(Some(p)) = crate::library::on_save(Path::new(&cfg.dest), &s.path) {
                let _ = p;
            }
        }
        self.saved = report.saved.first().map(|s| s.path.clone()).unwrap_or_default();
        if !report.failed.is_empty() {
            self.extras =
                crate::bonus_extras::retain_failed_extras(&scan.extras, &report.failed);
            self.extras_failed = report.failed.clone();
            note.push_str(&format!(
                " · {} failed: {}",
                report.failed.len(),
                crate::bonus_extras::format_failed_extras(&report.failed)
            ));
            self.event(tx, "Extras review", 0.5, &note);
        } else {
            self.extras.clear();
            self.extras_failed.clear();
            self.event(tx, "Saved", 1., &note);
        }
        Ok(())
    }
    fn run(
        &mut self,
        tx: &Sender<Job>,
        cfg: &Config,
        approve: bool,
        scheduler: &Arc<JobScheduler>,
        permit: JobPermit,
    ) -> R<()> {
        let mut permit = Some(permit);
        self.check()?;
        if self.drive.is_none() && self.ready.as_os_str().is_empty() {
            if let Some(drive) = crate::disc::drive_for_path(&self.source) {
                if self.source.is_dir() {
                    self.source = drive.root.clone();
                }
                self.drive = Some(drive);
            }
        }
        if let Some(d)=self.drive.clone().filter(|d|self.ready.as_os_str().is_empty() && self.donor.is_none() && sound_pending(d)){
            return self.restore_sound(tx,cfg,&d,Some((scheduler,&mut permit)));
        }
        if self.trigger=="auto" && !self.manual.load(Ordering::Relaxed) && self.donor.is_none()
            && self.ready.as_os_str().is_empty() {
            if let Some(d) = self.drive.clone() {
                let reader = reader_lock(&d);
                let _reader = lock_reader_with_permit(&reader, &self.stop, scheduler, &mut permit)?;
                let bonus = crate::playback::bonus_disc(&d);
                drop(_reader);
                if bonus {
                    self.check()?;
                    if !self.manual.load(Ordering::Relaxed) && drives().contains(&d) {
                        let policy = crate::bonus_extras::configured_policy();
                        let scan = if policy == "skip" {
                            None
                        } else {
                            Some(crate::bonus_extras::scan_disc(&d.root, Some(&d.label))?)
                                .filter(|s| !s.extras.is_empty())
                        };
                        match scan {
                            Some(scan) if policy == "auto" => {
                                self.export_bonus_disc_extras(tx, cfg, &d, &scan)?;
                            }
                            Some(scan) => {
                                self.extras = scan.extras;
                                let n = self.extras.len();
                                self.event(
                                    tx,
                                    "Extras review",
                                    0.5,
                                    &format!("{n} bonus extras found. Review them before saving."),
                                );
                            }
                            None => {
                                let mut note =
                                    "Insert the movie disc. This DVD contains special features.";
                                if cfg.eject {
                                    let result = release_disc(&d);
                                    crate::reliability::step(self, result, "");
                                    if matches!(result, "eject_busy" | "eject_failed") {
                                        note = "Bonus DVD. Eject it and insert the movie disc.";
                                    }
                                }
                                self.event(tx, "Bonus disc", 0., note);
                            }
                        }
                        return Ok(());
                    }
                }
            }
        }
        if let Some(folder)=self.donor.take(){
            self.repair_from_folder_with_slot(tx,cfg,&folder,Some((scheduler,&mut permit)))?;
            if cfg.queen {
                let drive=self.drive.as_ref().ok_or("Missing original disc identity")?;
                if self.reusable_dvd(cfg,drive).is_none(){return Err("Repaired source did not match job settings".into())}
            }
        }
        if cfg.queen && self.drive.as_ref().is_some_and(|d|d.kind=="DVD") && self.ready.as_os_str().is_empty() {
            return self.queen_dvd_with_slot(tx, cfg, Some((scheduler, &mut permit)));
        }
        if self.ready.as_os_str().is_empty() {
            if let Some(d) = &self.drive {
                if !drives().contains(d) {
                    return Err("Reinsert the original disc to continue".into());
                }
            }
            let disc_image = self.source.is_file()
                && matches!(
                    self.source
                        .extension()
                        .and_then(|ext| ext.to_str())
                        .unwrap_or_default()
                        .to_ascii_lowercase()
                        .as_str(),
                    "iso" | "img" | "udf" | "iso9660"
                );
            let source_root = if disc_image {
                let staged = self.local().join("disc-image");
                if !staged.join("VIDEO_TS").is_dir() && !staged.join("BDMV").is_dir() {
                    crate::watch_folder_convert_live::stage_disc_image(&self.source, &staged)?;
                }
                staged
            } else if self.source.is_dir()
                && self.source.file_name().is_some_and(|name| {
                    name.to_string_lossy().eq_ignore_ascii_case("VIDEO_TS")
                        || name.to_string_lossy().eq_ignore_ascii_case("BDMV")
                })
            {
                self.source
                    .parent()
                    .map(Path::to_path_buf)
                    .unwrap_or_else(|| self.source.clone())
            } else if self.source.is_dir()
                && self.source.file_name().is_some_and(|name| {
                    let s = name.to_string_lossy();
                    s.eq_ignore_ascii_case("PLAYLIST")
                        || s.eq_ignore_ascii_case("CLIPINF")
                        || s.eq_ignore_ascii_case("STREAM")
                })
                && self.source.parent().and_then(Path::file_name).is_some_and(|name| {
                    name.to_string_lossy().eq_ignore_ascii_case("BDMV")
                })
            {
                self.source
                    .parent()
                    .and_then(Path::parent)
                    .map(Path::to_path_buf)
                    .unwrap_or_else(|| self.source.clone())
            } else {
                self.source.clone()
            };
            if self.options.is_empty() {
                let reader = self.drive.as_ref().map(reader_lock);
                // Hold the drive reader across the scan while retaining the
                // batch worker permit (yielding only while waiting on a busy drive).
                let _scan_guard = match reader.as_ref() {
                    Some(lock) => {
                        Some(lock_reader_with_permit(lock, &self.stop, scheduler, &mut permit)?)
                    }
                    None => None,
                };
                self.check()?;
                if let Some(drive) = &self.drive {
                    if !drives().contains(drive) {
                        return Err("Reinsert the original disc to continue".into());
                    }
                }
                self.options = scan(&source_root)?;
            }
            let is_disc = disc_image || self.source.is_dir();
            if !approve && (self.name.is_empty() || is_disc && review(&self.options)) {
                self.event(
                    tx,
                    "Review",
                    0.0,
                    "Confirm the movie name and feature before encoding",
                );
                return Ok(());
            }
            let t = self
                .options
                .get(self.pick)
                .ok_or("Select a feature")?
                .clone();
            if self.expected == 0 || is_disc {
                self.expected = t.secs
            }
            if t.ext == "m2ts" && t.parts.len() > 1 {
                return Err(
                    "Multi-clip playlist needs a joined source. Pair a playable file.".into(),
                );
            }
            self.name = clean(&self.name);
            if self.name.is_empty() {
                return Err("Enter a valid movie title".into());
            }
            cfg.validate()?;
            self.check_destination(tx,cfg)?;
            if is_disc {
                self.event(tx, "Queued", 0.0, "Waiting for the disc reader");
                let drive_lock = self.drive.as_ref().map(reader_lock);
                let _permit = match drive_lock.as_ref() {
                    Some(lock) => {
                        Some(lock_reader_with_permit(lock, &self.stop, scheduler, &mut permit)?)
                    }
                    None => None,
                };
                self.check()?;
                if let Some(d) = &self.drive {
                    if !drives().contains(d) {
                        return Err("Reinsert the original disc".into());
                    }
                }
                fs::create_dir_all(self.local()).msg()?;
                reserve(&self.local(), t.len())?;
                let p = self.local().join(format!("source-{}.{}", id(), t.ext));
                self.event(tx, "Reading", 0.0, &t.summary());
                let mut last = Instant::now();
                let pending=t.ext=="vob" && self.local().join("recovery").is_dir();
                if pending {
                    self.standard_recovery(tx,&t,&p)?;
                } else if let Err(e) = stage(&t, &p, |f, n| {
                    self.check()?;
                    if last.elapsed().as_millis() > 200 {
                        self.event(tx, "Reading", f, &n);
                        last = Instant::now()
                    }
                    Ok(())
                }) {
                    if t.ext=="vob" && e.starts_with("Read failed") {
                        self.check()?;
                        if self.drive.as_ref().is_some_and(|d|!drives().contains(d)){return Err("Disc changed during recovery".into())}
                        let prefix=self.local().join("prefix-current.part");
                        let key=self.drive.as_ref().map(|d|d.key.as_str()).unwrap_or("folder");
                        save(&self.local().join("prefix.id"),&recovery::fingerprint(&t,key)?)?;
                        fs::rename(&p,&prefix).msg()?;
                        self.standard_recovery(tx,&t,&p)?;
                        let _=fs::remove_file(prefix);
                    } else {
                        let _ = fs::remove_file(&p);
                        return Err(e);
                    }
                }
                self.ready = p;
                self.persist()?;
            } else {
                self.ready = self.source.clone()
            }
        }
        self.check()?;
        cfg.validate()?;
        self.name = clean(&self.name);
        if self.name.is_empty() {
            return Err("Enter a movie name".into());
        }
        self.check_destination(tx,cfg)?;
        self.persist()?;
        let dir = self.local();
        let guided = self.trigger == "guided_digitize";
        let steps = if guided {
            serde_json::Value::Null
        } else {
            crate::planner::pipeline_steps(None)?
        };
        let editing = steps.as_array().is_some_and(|s| !s.is_empty());
        if !guided && !editing && self.preserve_source(tx,cfg,&dir)? {
            self.clean_recovery();
            if self.source!=self.ready && self.ready.parent()==Some(&dir) &&
                self.ready.file_name().is_some_and(|n|n.to_string_lossy().starts_with("source-")){
                let _=fs::remove_file(&self.ready);
            }
            return Ok(())
        }
        let mut local = dir.join(format!("render-{}.mp4", id()));
        let stamp = self.ready.metadata().msg()?;
        let key = format!(
            "{}-{:?}-{}-{}-{}-{}-{:?}-{}",
            stamp.len(),
            stamp.modified().ok(),
            cfg.height,
            cfg.hw,
            cfg.detail,
            cfg.remote,
            cfg.quality,
            self.ready.display()
        );
        let receipt = dir.join("verified");
        let cache = fs::read_to_string(&receipt).unwrap_or_default();
        let mut rows = cache.lines();
        let match_key = rows.next() == Some(key.as_str());
        let name = rows.next().unwrap_or("");
        let cached = dir.join(name);
        let resume = !editing && match_key
            && name.starts_with("render-")
            && name.ends_with(".mp4")
            && name
                .chars()
                .all(|x| x.is_ascii_alphanumeric() || x == '.' || x == '-')
            && cached.is_file()
            && cached.metadata().msg()?.len().to_string() == rows.next().unwrap_or("")
            && media::probe(&cached).is_ok();
        if resume {
            local = cached;
        }
        let mut info = media::probe(&self.ready)?;
        if self.expected > 0
            && info.ticks > 0
            && (self.expected as f64 - info.ticks as f64 / 1e7).abs()
                > 5.0f64.max(self.expected as f64 * 0.02)
        {
            return Err(
                "Runtime differs from the selected feature. Check the file or add separately."
                    .into(),
            );
        }
        let edited = if editing {
            fs::create_dir_all(&dir).msg()?;
            let working = crate::unified_pipeline::Intermediate::new(&local)?;
            let path = working.path("mp4");
            self.event(tx, "Editing", 0.0, "Processing media operations");
            crate::unified_pipeline::studio(&self.ready, &path, &steps)?;
            self.check()?;
            info = media::probe(&path)?;
            Some(working)
        } else { None };
        let effective_height = effective_target_height(&info, cfg.height);
        let h = if cfg.remote { 0 } else { effective_height };
        self.event(
            tx,
            "Queued",
            0.0,
            "Ready for the encoder. The disc is no longer needed.",
        );
        let note = if resume {
            rows.next().unwrap_or("Verified MP4").to_owned()
        } else {
            let _permit = EncodePermit::acquire();
            self.check()?;
            let target = media::target(&info, h)?;
            let plan = crate::hw_encoder_tuning::plan(crate::hw_encoder_tuning::PlanRequest {
                platform: crate::hw_encoder_tuning::EncoderPlatform::host(),
                format: crate::hw_encoder_tuning::PictureFormat::from_rational(
                    target.0,
                    target.1,
                    info.fps.0,
                    info.fps.1,
                ),
                step: crate::hw_encoder_tuning::RateStep::from_index(cfg.quality.rate_id)
                    .unwrap_or_default(),
                hardware_preferred: cfg.hw,
                software_bitrate_kbps: cfg.quality.kbps(target.1, false),
                capabilities: &crate::hw_encoder_tuning::HardwareCapabilities::for_platform(
                    crate::hw_encoder_tuning::EncoderPlatform::host(),
                ),
            });
            reserve(
                &dir,
                (info.ticks / 10_000_000 + 1)
                    .saturating_mul(plan.reservation_bitrate_kbps() as u64 * 140 + 100_000),
            )?;
            let mut note = String::new();
            let input = edited.as_ref().map_or_else(|| self.ready.clone(), |file| file.path("mp4"));
            let in_process_source = matches!(
                crate::media_pipeline::source::detect(&input),
                Ok(
                    crate::media_pipeline::source::SourceKind::ProgramStream
                        | crate::media_pipeline::source::SourceKind::Mpeg2Elementary
                )
            );
            let multi_track_in_process = !cfg.remote && in_process_preserves_multitrack(&input);
            let in_process = guided
                || cfg!(not(windows))
                || in_process_source
                || (!cfg.remote && (cfg.quality.cleanup() || multi_track_in_process));
            for attempt in plan.attempts() {
                let hw = attempt.hardware;
                let label = if in_process {
                    "In-process encoder"
                } else if hw {
                    "Hardware preferred"
                } else {
                    "Software encoder"
                };
                let mut last = Instant::now();
                self.event(tx, "Converting", 0.0, label);
                let mut notify = |f| {
                    self.check()?;
                    if last.elapsed().as_millis() > 180 {
                        self.event(tx, "Converting", f, label);
                        last = Instant::now()
                    }
                    Ok(())
                };
                let result = if guided {
                    crate::quality::encode_using(
                        &input, &local, &info, effective_height, cfg.quality, cfg.detail,
                        None, &mut notify, crate::guided::encode_dvd,
                    )
                } else if !cfg.remote && (cfg.quality.cleanup() || multi_track_in_process) {
                    crate::quality::encode(
                        &input,
                        &local,
                        &info,
                        effective_height,
                        cfg.quality,
                        cfg.detail,
                        &mut notify,
                    )
                } else {
                    media::encode(
                        &input,
                        &local,
                        h,
                        hw,
                        cfg.detail && !cfg.remote,
                        if cfg.remote {
                            Default::default()
                        } else {
                            cfg.quality
                        },
                        &mut notify,
                    )
                };
                match result {
                    Ok(desc) => {
                        note = desc;
                        break;
                    }
                    Err(e) => {
                        let _ = fs::remove_file(&local);
                        self.check()?;
                        if in_process || !hw {
                            return Err(e);
                        }
                    }
                }
            }
            if !editing { save(
                &receipt,
                &format!(
                    "{}\n{}\n{}\n{}",
                    key,
                    local.file_name().unwrap().to_string_lossy(),
                    local.metadata().msg()?.len(),
                    note
                ),
            )?; }
            note
        };
        self.check()?;
        let mut src = local.clone();
        let mut msg = note;
        // Honour user's selected Disc Format = MKV for local File Library / converted renders too.
        let mut converted_mkv: Option<PathBuf> = None;
        if !cfg.remote && configured_output_container() == "mkv" {
            let mkv_local = dir.join(format!("render-{}.mkv", id()));
            let title_name = self.name.clone();
            let mut mkv_progress = |f: f32| -> R<()> {
                self.check()?;
                self.event(tx, "Converting", f, "Packaging converted video into MKV");
                Ok(())
            };
            let mut remux_req = crate::media_pipeline::EncodeRequest {
                source: &local,
                output: &mkv_local,
                height: 0,
                bitrate_kbps: 0,
                tags: crate::media_pipeline::MediaTags {
                    title: title_name,
                    ..Default::default()
                },
                chapters: Vec::new(),
                cleanup: Default::default(),
                deinterlace: None,
                resampler: crate::media_pipeline::scale::Resampler::Lanczos,
                frame_rate: None,
                target: None,
                pad: None,
                detail: false,
                grain: None,
                audio_stream: None,
                audio_out: None,
                neural: None,
                reframe: None,
                progress: &mut mkv_progress,
            };
            crate::media_pipeline::remux(&mut remux_req)?;
            src = mkv_local.clone();
            converted_mkv = Some(mkv_local);
            msg = format!("{msg}  ·  MKV");
        }
        if cfg.remote {
            let expected = media::target(&info, effective_height)?;
            if cfg.ai == "@paired" {
                let peer = crate::net::Client::load(&home().join("worker.peer"))?;
                let pause = self.paused.clone();
                let stop = self.stop.clone();
                src = dir.join(format!(
                    "remote-{}-{}.mp4",
                    cfg.height,
                    cfg.device.replace(':', "-")
                ));
                peer.render(
                    &local,
                    &src,
                    expected,
                    "realesrgan",
                    &cfg.device,
                    (cfg.quality!=Default::default()).then_some((cfg.quality.rate(),cfg.quality.texture())),
                    |phase, f, n| {
                        if phase != "Waiting" {
                            self.check()?
                        }
                        self.event(tx, phase, f, n);
                        Ok(())
                    },
                    &pause,
                    &stop,
                )?;
            } else {
                let root = PathBuf::from(&cfg.ai);
                if !root.is_dir() {
                    return Err("AI exchange folder is offline".into());
                }
                self.remote_id = id();
                let job = root.join(&self.remote_id);
                fs::create_dir(&job).msg()?;

                transfer(&local, &job.join("input.mp4"), |f| {
                    self.check()?;
                    self.event(tx, "Sending", f, "Preparing AI request");
                    Ok(())
                })?;
                save(&job.join("request.json"),&format!("{{\"schema\":1,\"width\":{},\"height\":{},\"input\":\"input.mp4\",\"output\":\"result.mp4\"}}",expected.0,expected.1))?;
                self.event(
                    tx,
                    "Waiting",
                    0.0,
                    "AI worker requested. Use Details to stop.",
                );
                self.persist()?;
                while !job.join("complete").is_file() {
                    if let Err(e) = self.check() {
                        let _ = File::create_new(job.join("cancel"));
                        return Err(e);
                    }
                    if job.join("failed").exists() {
                        return Err("AI worker reported a failure. Check its log.".into());
                    }
                    thread::sleep(Duration::from_secs(2))
                }
                src = job.join("result.mp4");
                if src.symlink_metadata().msg()?.file_type().is_symlink() {
                    return Err("Invalid AI result link".into());
                }
            }
            let out = media::probe(&src)?;
            let base = media::probe(&local)?;
            if out.size != expected
                || out.video != 0x34363248
                || out.audio != 0x1610
                || out.ticks.abs_diff(base.ticks) > 15_000_000
            {
                return Err("AI result failed size, format or duration checks".into());
            }
            msg = format!(
                "{} × {}   ·   External AI   ·   H.264 / AAC",
                out.size.0, out.size.1
            )
        }
        self.check()?;
        self.deliver(tx, cfg, &src, &msg)?;
        self.clean_recovery();
        if self.source != self.ready
            && self.ready.parent() == Some(&dir)
            && self
                .ready
                .file_name()
                .is_some_and(|s| s.to_string_lossy().starts_with("source-"))
        {
            let _ = fs::remove_file(&self.ready);
        }
        if cfg.remote && cfg.ai == "@paired" && src.parent() == Some(&dir) {
            let _ = fs::remove_file(&src);
            let _ = fs::remove_file(src.with_extension("transfer"));
        }
        if let Some(mkv_path) = converted_mkv {
            let _ = fs::remove_file(mkv_path);
        }
        let _ = fs::remove_file(local);
        if !editing { let _ = fs::remove_file(receipt); }
        Ok(())
    }
    pub(crate) fn deliver(
        &mut self,
        tx: &Sender<Job>,
        cfg: &Config,
        src: &Path,
        msg: &str,
    ) -> R<()> {
        for n in 0..=3 {
            self.check()?;
            match self.deliver_once(tx,cfg,src,msg) {
                Err(e) if n<3 && self.drive.is_some() && self.saved.as_os_str().is_empty() && temporary_destination(&e) => {
                    self.wait_destination(tx,n,&e)?;
                }
                result=>return result
            }
        }
        unreachable!()
    }
    fn deliver_once(&mut self, tx:&Sender<Job>,cfg:&Config,src:&Path,msg:&str)->R<()>{
        let ext = src
            .extension()
            .and_then(|e| e.to_str())
            .filter(|e| e.eq_ignore_ascii_case("mkv") || e.eq_ignore_ascii_case("mp4"))
            .map(|e| e.to_ascii_lowercase())
            .unwrap_or_else(|| "mp4".to_owned());
        let (end, replace_existing) =
            preflight_for_job(cfg, &self.name, &ext, self.duplicate_resolution)?;
        let part = end.with_file_name(format!(".disc-{}.part", id()));
        let mut last = Instant::now();
        self.event(tx, "Saving", 0.0, "Copying to the movie folder");
        transfer(src, &part, |f| {
            self.check()?;
            if last.elapsed().as_millis() > 150 {
                if f < 0.5 {
                    self.event(tx, "Saving", 2.0 * f, "Copying to the movie folder")
                } else {
                    self.event(tx, "Verifying", 2.0 * f - 1.0, "Comparing every byte")
                };
                last = Instant::now()
            }
            Ok(())
        })?;
        // Replace an existing copy ONLY AFTER the new verified file has been
        // transferred and byte-checked cleanly into `.part`. Stage the old
        // copy into a temporary backup on the same volume so any publish error
        // restores the original immediately with zero data loss.
        let mut replaced_old = false;
        if let Some(old_path) = replace_existing {
            if let Err(e) = self.check() {
                let _ = fs::remove_file(&part);
                return Err(e);
            }
            let backup = old_path.with_file_name(format!(".disc-replaced-{}.bak", id()));
            if let Err(e) = fs::rename(&old_path, &backup).msg() {
                let _ = fs::remove_file(&part);
                return Err(format!("Cannot stage previous copy for replacement: {e}"));
            }
            if let Err(e) = publish(&part, &end) {
                let _ = fs::rename(&backup, &old_path);
                let _ = fs::remove_file(&part);
                return Err(e);
            }
            let _ = fs::remove_file(&backup);
            replaced_old = true;
        } else if let Err(e) = self.check().and_then(|_| publish(&part, &end)) {
            let _ = fs::remove_file(&part);
            return Err(e);
        }
        self.saved = end;
        let mut note = if replaced_old {
            format!("{msg} · Replaced previous copy")
        } else {
            msg.to_owned()
        };
        if self.trigger!="episode" {
            match crate::library::on_save(Path::new(&cfg.dest),&self.saved){
                Ok(Some(p))=>self.saved=p,
                Ok(None)=>(),
                Err(e)=>{note.push_str(" · Library review needed");crate::reliability::step(self,"organize_pending",&e);}
            }
        }
        // The same disc may carry bonus material. Offer it while the tray is
        // still open: save it automatically, or hand the decision to the user.
        if self.trigger!="episode" && self.extras.is_empty() {
            if let Some(d)=self.drive.clone().filter(|d|d.kind=="DVD") {
                if let Ok(scan)=crate::bonus_extras::scan_disc(&d.root,Some(&d.label)) {
                    if !scan.extras.is_empty() {
                        match crate::bonus_extras::configured_policy().as_str() {
                            "auto" => {
                                let movie=if self.name.trim().is_empty() {
                                    crate::bonus_extras::movie_name_from_label(&self.label)
                                } else {
                                    self.name.clone()
                                };
                                let output=self.saved.parent().unwrap_or(Path::new(&cfg.dest)).to_path_buf();
                                let scratch=self.local().join("extras");
                                let options=crate::bonus_extras::ExportOptions{
                                    movie,
                                    folder:crate::bonus_extras::configured_folder(),
                                    name_template:crate::bonus_extras::configured_name_template(),
                                    container:"auto".into(),
                                    height:0,
                                    replace:false,
                                    titles:vec![],
                                };
                                match crate::bonus_extras::export_disc(&d.root,&output,&scratch,&scan,&options,|_,_|Ok(())) {
                                    Ok(report)=>{
                                        for s in &report.saved {
                                            if let Ok(Some(p))=crate::library::on_save(&output,&s.path) {let _=p;}
                                        }
                                        let _=fs::remove_dir_all(&scratch);
                                        if !report.saved.is_empty() {
                                            note.push_str(&format!(" · {} bonus extras saved",report.saved.len()));
                                        }
                                        if !report.failed.is_empty() {
                                            self.extras=crate::bonus_extras::retain_failed_extras(&scan.extras,&report.failed);
                                            self.extras_failed=report.failed.clone();
                                            note.push_str(&format!(
                                                " · {} failed: {}",
                                                report.failed.len(),
                                                crate::bonus_extras::format_failed_extras(&report.failed)
                                            ));
                                        }
                                    }
                                    Err(e)=>{
                                        let _=fs::remove_dir_all(&scratch);
                                        self.extras=scan.extras;
                                        note.push_str(&format!(" · Bonus extras failed: {e}"));
                                    }
                                }
                            }
                            "review" => {
                                self.extras=scan.extras;
                            }
                            _ => {}
                        }
                    }
                }
            }
        }
        if let Some(d)=self.drive.clone().filter(|_|cfg.eject) {
            // Record publication before invoking an OS tray command. An
            // interruption during ejection must never resubmit the movie.
            let mut receipt=self.clone();
            receipt.phase="Saved".into();
            receipt.note=msg.to_owned();
            receipt.persist()?;
            // Keep this drive occupied until the verified save and tray check
            // are both finished. The next insertion must get its own job: the
            // worker permit stays held by the running job until it returns.
            self.event(tx,"Saving",1.,"Movie verified · Ejecting the original disc");
            let result=release_disc(&d);
            crate::reliability::step(self,result,"");
            if matches!(result,"eject_failed"|"eject_busy"){
                note.push_str(" · Saved. Please check the drive tray.");
            }
        }
        self.event(tx, "Saved", 1.0, &note);
        self.persist()?;
        Ok(())
    }
}
#[path="recovery.rs"]
mod recovery;
pub(crate) use recovery::{check_sector_receipt,verify_sector_bytes};
include!("dvd_queue.rs");
include!("english_repair.rs");
#[cfg(test)]
#[path="english_repair_tests.rs"]
mod english_repair_tests;
include!("batch.rs");
include!("preserve.rs");
#[cfg(test)]
#[path="library_tests.rs"]
mod library_tests;
#[path="chapter_rescue.rs"]
mod chapter_rescue;
pub use chapter_rescue::resume_chapters;
include!("job_status.rs");
fn read_job(dir: &Path) -> Option<Job> {
    let key = dir.file_name()?.to_str()?.to_string();
    if key.is_empty() || !key.bytes().all(|b| b.is_ascii_digit() || b == b'-') {
        return None;
    }
    let data = fs::read_to_string(dir.join("job")).ok()?;
    let mut l = data.lines();
    let mut next = || l.next().unwrap_or("").to_string();
    let mut j = Job {
        id: key,
        name: next(),
        label: next(),
        source: next().into(),
        ready: next().into(),
        saved: next().into(),
        phase: next(),
        note: next(),
        expected: next().parse().unwrap_or(0),
        remote_id: next(),
        pick: next().parse().unwrap_or_default(),
        ..Default::default()
    };
    let disc_key = next();
    let disc_kind = next();
    if !disc_key.is_empty() {
        j.drive = Some(Drive {
            root: j.source.clone(),
            label: j.label.clone(),
            key: disc_key,
            kind: disc_kind,
        });
    }
    let donor = next();
    if !donor.is_empty() {
        j.donor = Some(donor.into());
    }
    let extras_raw = next();
    if !extras_raw.trim().is_empty() {
        if let Ok(extras) = serde_json::from_str::<Vec<crate::bonus_extras::Extra>>(&extras_raw) {
            j.extras = extras;
        }
    }
    let extras_failed_raw = next();
    if !extras_failed_raw.trim().is_empty() {
        if let Ok(failed) =
            serde_json::from_str::<Vec<crate::bonus_extras::FailedExtra>>(&extras_failed_raw)
        {
            j.extras_failed = failed;
        }
    }
    if j.phase.is_empty() { return None; }
    if j.phase == "Saved" {
        if !j.saved.is_absolute() { return None; }
        j.pct = 1.0;
    }
    Some(j)
}
pub(crate) fn moved(from:&Path,to:&Path){
    if let Ok(entries)=fs::read_dir(home().join("cache")){
        for entry in entries.flatten(){
            if let Some(mut j)=saved_job(&entry.path()).filter(|j| j.saved==from){
                j.saved=to.into();
                if let Err(e)=j.persist(){eprintln!("Updating movie history: {e}")}
            }
            relocate_batch(&entry.path(),from,to);
        }
    }
}
fn saved_job(dir: &Path) -> Option<Job> {
    read_job(dir).filter(|j| j.phase == "Saved")
}

/// The cache folder of one movie job.
pub fn job_folder(id: &str) -> PathBuf {
    home().join("cache").join(id)
}

/// Load one movie job from its cache folder.
pub fn load_job(id: &str) -> R<Job> {
    read_job(&job_folder(id)).ok_or_else(|| format!("No movie job {id:?}"))
}
// Reconcile successful saves from another worker without resetting live jobs,
// in-memory review choices or the pause/cancel flags of a running conversion.
pub fn sync_saved(jobs:&mut Vec<Job>)->bool {
    let mut changed=false;
    let known: std::collections::HashMap<_,_> = jobs.iter().enumerate()
        .map(|(i,j)| (j.id.clone(),i)).collect();
    let Ok(entries)=fs::read_dir(home().join("cache")) else {return false;};
    for entry in entries.flatten(){
        let key=entry.file_name();
        let Some(id)=key.to_str() else {continue};
        let previous=known.get(id).copied();
        if previous.is_some_and(|i| jobs[i].active() && !jobs[i].external){continue;}
        if let Some(i)=previous.filter(|&i|jobs[i].phase=="Saved"){
            if let Some(sample)=saved_job(&entry.path()).filter(|j|j.saved!=jobs[i].saved){
                jobs[i].saved=sample.saved;changed=true;
            }
            continue;
        }
        let dir=entry.path();
        let result=saved_job(&dir).or_else(||background_job(&dir)).or_else(||{
            if !previous.is_some_and(|i|jobs[i].external){return None;}
            let mut stopped=read_job(&dir)?;
            if stopped.active(){stopped.phase="Stopped".into();stopped.note="Background worker exited. Retry to resume.".into();}
            Some(stopped)
        });
        if let Some(done)=result {
            if let Some(i)=previous{
                if jobs[i].external && done.external && jobs[i].phase==done.phase && jobs[i].note==done.note
                    && jobs[i].pct==done.pct && jobs[i].worker==done.worker && jobs[i].paused.load(Ordering::Relaxed)==done.paused.load(Ordering::Relaxed) { continue; }
                jobs[i]=done;
            }else{jobs.push(done);}
            changed=true;
        }
    }
    changed
}
pub fn history() -> Vec<Job> {
    let mut out = vec![];
    if let Ok(entries) = fs::read_dir(home().join("cache")) {
        for entry in entries.flatten() {
            if let Some(mut j) = read_job(&entry.path()) {
                if j.phase!="Saved" {
                    if let Some(active)=background_job(&entry.path()){out.push(active);continue;}
                }
                if j.active() {
                    j.phase = "Stopped".into();
                    j.note = "Interrupted. Retry to resume from the last complete step.".into()
                }
                if matches!(j.phase.as_str(), "Attention" | "Needs selection" | "Stopped")
                    && (j.note == "Reinsert the original DVD" || j.note == "Stopped by user"
                        || j.note.starts_with("Title duration mismatch"))
                {
                    if let Some(reason) = j.drive.as_ref().and_then(|d| last_read_problem(&entry.path(), d)) {
                        j.note = reason;
                    }
                }
                out.push(j)
            }
        }
    }
    out.sort_by(|a, b| b.id.cmp(&a.id));
    out
}

fn is_saved_video_file(path: &Path) -> bool {
    path.extension()
        .and_then(|e| e.to_str())
        .is_some_and(|ext| {
            matches!(
                ext.to_ascii_lowercase().as_str(),
                "mp4" | "mkv" | "m4v" | "mov" | "ts" | "m2ts" | "avi" | "webm"
            )
        })
}

fn normalize_media_key(path: &Path) -> String {
    let raw = path.to_string_lossy().replace('\\', "/");
    if cfg!(windows) {
        raw.to_ascii_lowercase()
    } else {
        raw
    }
}

fn scan_media_files_recursive(dir: &Path, depth: usize, out: &mut Vec<PathBuf>) {
    let Ok(entries) = fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        let Ok(ft) = entry.file_type() else {
            continue;
        };
        if ft.is_file() && is_saved_video_file(&path) {
            out.push(path);
        } else if ft.is_dir() && depth < 2 && crate::library::folder(&path) {
            scan_media_files_recursive(&path, depth + 1, out);
        }
    }
}

fn folder_job_id(path: &Path) -> String {
    use sha2::{Digest, Sha256};
    let digest = Sha256::digest(normalize_media_key(path).as_bytes());
    let mut hex = String::with_capacity(23);
    hex.push_str("folder:");
    for b in &digest[..8] {
        use std::fmt::Write;
        let _ = write!(&mut hex, "{b:02x}");
    }
    hex
}

fn remove_cached_job_dir(id: &str) {
    if id.is_empty() || id.starts_with("folder:") {
        return;
    }
    if !id.bytes().all(|b| b.is_ascii_digit() || b == b'-') {
        return;
    }
    let _ = fs::remove_dir_all(home().join("cache").join(id));
}

/// Reconcile the `Saved` list with what actually exists on disk in the
/// configured Movies and TV folders.
///
/// - Any `Saved` job whose output file was deleted from disk is pruned (and its
///   stale cache directory removed so it never comes back on restart and
///   reinserting the disc can re-import it).
/// - Any video file present in the Movies or TV folder that has no matching
///   `Saved` job is populated as a folder-backed `Saved` entry.
/// - If neither configured folder is currently mounted/accessible, returns
///   `false` without discarding entries.
pub fn sync_folder_saved(jobs: &mut Vec<Job>, dest: &Path) -> bool {
    if dest.as_os_str().is_empty() {
        return false;
    }
    let shelves = crate::library::Settings::load(dest);
    let movies_ok = shelves.movies.is_dir();
    let tv_ok = shelves.tv.is_dir();
    if !movies_ok && !tv_ok {
        return false;
    }
    let mut changed = false;

    // 1. Prune Saved jobs whose delivered files no longer exist on disk.
    let mut stale_ids = Vec::new();
    jobs.retain(|j| {
        if j.phase != "Saved" {
            return true;
        }
        let exists = if j.id.starts_with("folder:") {
            j.saved.is_file()
        } else {
            j.saved.is_file() || j.completed_here(&shelves)
        };
        if !exists {
            stale_ids.push(j.id.clone());
            changed = true;
            false
        } else {
            true
        }
    });
    for id in stale_ids {
        remove_cached_job_dir(&id);
    }

    // 2. Scan configured Movies and TV folders for live video files.
    let mut folder_files: Vec<(PathBuf, bool)> = Vec::new();
    if movies_ok {
        let mut found = Vec::new();
        scan_media_files_recursive(&shelves.movies, 0, &mut found);
        for p in found {
            folder_files.push((p, false));
        }
    }
    if tv_ok && normalize_media_key(&shelves.tv) != normalize_media_key(&shelves.movies) {
        let mut found = Vec::new();
        scan_media_files_recursive(&shelves.tv, 0, &mut found);
        for p in found {
            folder_files.push((p, true));
        }
    }
    folder_files.sort_by(|a, b| {
        let ma = fs::metadata(&a.0).and_then(|m| m.modified()).ok();
        let mb = fs::metadata(&b.0).and_then(|m| m.modified()).ok();
        mb.cmp(&ma).then_with(|| a.0.cmp(&b.0))
    });

    // Deduplicate existing Saved entries pointing to the same file path,
    // preferring richer cached jobs over folder-only placeholders.
    let mut seen_paths: std::collections::HashSet<String> = std::collections::HashSet::new();
    for j in jobs.iter().filter(|j| j.phase == "Saved" && !j.id.starts_with("folder:")) {
        if !j.saved.as_os_str().is_empty() {
            seen_paths.insert(normalize_media_key(&j.saved));
        }
    }
    jobs.retain(|j| {
        if j.phase != "Saved" || !j.id.starts_with("folder:") {
            return true;
        }
        let key = normalize_media_key(&j.saved);
        if seen_paths.insert(key) {
            true
        } else {
            changed = true;
            false
        }
    });

    // 3. Add folder-backed Saved entries for video files not already tracked.
    for (path, in_tv) in folder_files {
        let key = normalize_media_key(&path);
        if !seen_paths.insert(key) {
            continue;
        }
        let stem = path
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("Movie")
            .to_string();
        let note = if in_tv {
            "In TV folder"
        } else {
            "In movie folder"
        };
        jobs.push(Job {
            id: folder_job_id(&path),
            name: stem.clone(),
            label: stem,
            source: path.clone(),
            saved: path,
            phase: "Saved".into(),
            note: note.into(),
            pct: 1.0,
            ..Default::default()
        });
        changed = true;
    }
    changed
}

/// Remove a single non-active job from the queue and its cache directory.
/// When `delete_file` is true and the delivered output file exists, also
/// deletes the video file from disk so unwanted rips can be removed directly.
pub fn remove_job_entry(jobs: &mut Vec<Job>, id: &str, delete_file: bool) -> R<String> {
    let Some(pos) = jobs.iter().position(|j| j.id == id) else {
        return Err("Job not found".into());
    };
    if jobs[pos].active() {
        return Err("Stop the active job before removing it.".into());
    }
    let title = jobs[pos].title();
    let saved_path = jobs[pos].saved.clone();
    let is_folder_only = jobs[pos].id.starts_with("folder:");
    if delete_file {
        if saved_path.is_file() {
            fs::remove_file(&saved_path).msg()?;
        }
    } else if is_folder_only && saved_path.is_file() {
        return Err(
            "This movie is in your folder. Choose Delete file to remove it from disk.".into(),
        );
    }
    let removed = jobs.remove(pos);
    remove_cached_job_dir(&removed.id);
    Ok(title)
}

/// Clear all finished/stopped/archived/review cached jobs from the queue and
/// cache directory without deleting any saved video files from the Movies or TV
/// folders, then resync `Saved` with what actually exists in those folders.
pub fn clear_finished_jobs(jobs: &mut Vec<Job>, dest: &Path) -> R<usize> {
    let mut removed_ids = Vec::new();
    jobs.retain(|j| {
        if j.active() || j.id.starts_with("folder:") {
            true
        } else {
            removed_ids.push(j.id.clone());
            false
        }
    });
    let count = removed_ids.len();
    for id in removed_ids {
        remove_cached_job_dir(&id);
    }
    let _ = sync_folder_saved(jobs, dest);
    Ok(count)
}
fn preflight(c: &Config, name: &str) -> R<PathBuf> {
    preflight_with_ext(c, name, "mp4")
}
fn preflight_with_ext(c: &Config, name: &str, ext: &str) -> R<PathBuf> {
    preflight_for_job(c, name, ext, DuplicateResolution::Prompt).map(|(p, _)| p)
}
fn preflight_for_job(
    c: &Config,
    name: &str,
    ext: &str,
    mode: DuplicateResolution,
) -> R<(PathBuf, Option<PathBuf>)> {
    let root = Path::new(&c.dest);
    if !root.is_dir() {
        return Err("Movie folder unavailable. Reconnect or change it in Settings.".into());
    }
    if name.is_empty() || clean(name) != name {
        return Err("Enter a valid movie title".into());
    }
    if let Some(existing) = find_existing_copy(root, name)? {
        match mode {
            DuplicateResolution::ReplaceExisting => {
                if existing.is_dir() {
                    return Err("Existing folder preserved. Rename or Save side-by-side to keep both.".into());
                }
                return Ok((root.join(format!("{name}.{ext}")), Some(existing)));
            }
            DuplicateResolution::SaveSideBySide => {
                let alt = unique_side_by_side_title(root, name, c)?;
                return Ok((root.join(format!("{alt}.{ext}")), None));
            }
            DuplicateResolution::Prompt => {
                let audit = audit_existing_copy(&existing, c);
                return Err(audit.duplicate_message());
            }
        }
    }
    Ok((root.join(format!("{name}.{ext}")), None))
}
fn transfer(src: &Path, dst: &Path, f: impl FnMut(f32) -> R<()>) -> R<()> {
    let a = File::open(src).msg()?;
    let len = a.metadata().msg()?.len();
    if let Some(dir) = dst.parent() {
        reserve(dir, len)?
    }
    if len == 0 {
        return Err("No movie data".into());
    }
    let b = File::create_new(dst).msg()?;
    // Only clean up a file created by this transfer, including on cancellation.
    let result = copy_and_verify(src, dst, a, b, len, f);
    if result.is_err() {
        let _ = fs::remove_file(dst);
    }
    result
}
fn copy_and_verify(
    src: &Path, dst: &Path, mut a: File, mut b: File, len: u64,
    mut f: impl FnMut(f32) -> R<()>,
) -> R<()> {
    let mut block = vec![0; 2 * 1024 * 1024];
    let mut other = block.clone();
    let mut done = 0u64;
    loop {
        let n = a.read(&mut block).msg()?;
        if n == 0 {
            break;
        }
        b.write_all(&block[..n]).msg()?;
        done += n as u64;
        f(done as f32 / len as f32 * 0.5)?
    }
    b.sync_all().msg()?;
    drop(b);
    let mut b = File::open(dst).msg()?;
    if b.metadata().msg()?.len() != len {
        return Err("Size mismatch".into());
    }
    let mut a = File::open(src).msg()?;
    done = 0;
    while done < len {
        let n = (len - done).min(block.len() as u64) as usize;
        a.read_exact(&mut block[..n]).msg()?;
        b.read_exact(&mut other[..n]).msg()?;
        if block[..n] != other[..n] {
            return Err("Copy verification failed".into());
        }
        done += n as u64;
        f(0.5 + done as f32 / len as f32 * 0.5)?
    }
    Ok(())
}

#[cfg(target_os="linux")]
include!("linux_fs.rs");
#[cfg(windows)]
pub(crate) fn publish(part: &Path, end: &Path) -> R<()> {
    disc_os_ffi::fs::publish_no_replace(part, end)
}
#[cfg(windows)]
fn reserve(path: &Path, n: u64) -> R<()> {
    if let Some(avail) = disc_os_ffi::fs::available_disk_bytes(path) {
        if avail < n.saturating_add(32 * 1024 * 1024) {
            return Err(format!(
                "Low space. Need {:.1} GB on {}",
                n as f64 / 1e9,
                path.display()
            ));
        }
    }
    Ok(())
}

#[cfg(test)]
mod movie_delivery_tests {
    use super::*;

    #[test]
    #[ignore = "Needs a dedicated temporary DISC_LIBRARY_DATA"]
    fn flat_library_and_history_preserve_existing_movies() {
        assert!(std::env::var_os("DISC_LIBRARY_DATA").is_some());
        let root = home().join(id());
        fs::create_dir_all(&root).unwrap();
        let cfg = Config { dest: root.display().to_string(), ..Config::load() };
        let src = home().join(format!("{}.mp4", id()));
        fs::write(&src, b"complete movie").unwrap();
        let mut j = Job::new(src.clone(), None);
        j.name = "Sample (2009)".into();
        let (tx, _rx) = std::sync::mpsc::channel();
        j.deliver(&tx, &cfg, &src, "ok").unwrap();
        let file = root.join("Sample (2009).mp4");
        assert_eq!(j.saved, file);
        assert_eq!(saved_job(&j.local()).unwrap().saved, file);
        fs::remove_file(j.local().join("job")).unwrap();
        fs::remove_dir(j.local()).unwrap();
        assert_eq!(fs::read_dir(&root).unwrap().count(), 1);
        assert!(preflight(&cfg, "sample (2009)").is_err());
        assert!(preflight(&cfg, "../Escape").is_err());
        let part = root.join(".competing.part");
        fs::write(&part, "another job").unwrap();
        assert!(publish(&part, &file).is_err());
        assert_eq!(fs::read(&file).unwrap(), b"complete movie");
        fs::create_dir(root.join("Legacy")).unwrap();
        assert!(preflight(&cfg, "Legacy").is_err());
    }

    #[test]
    fn duplicate_resolution_supports_audit_side_by_side_and_atomic_replace() {
        let dir = std::env::temp_dir().join(format!(
            "disc-dup-res-{}-{}",
            std::process::id(),
            SystemTime::now()
                .duration_since(SystemTime::UNIX_EPOCH)
                .map(|d| d.as_nanos())
                .unwrap_or(0)
        ));
        let root = dir.join("Movies");
        fs::create_dir_all(&root).unwrap();
        let cfg = Config {
            dest: root.display().to_string(),
            height: 1080,
            queen: true,
            ..Config::load()
        };

        // Create an existing broken/unreadable copy on disk.
        let existing = root.join("Book Of Life.mp4");
        fs::write(&existing, b"old-broken-copy").unwrap();

        // 1. Default Prompt rejects with "Existing ..." diagnostic noting the defect.
        let err = preflight_for_job(&cfg, "Book Of Life", "mp4", DuplicateResolution::Prompt)
            .unwrap_err();
        assert!(err.starts_with("Existing"), "got: {err}");
        assert!(
            err.contains("Replace original") && err.contains("Save side-by-side"),
            "diagnostic must guide resolution: {err}"
        );

        // 2. SaveSideBySide picks clean "(AI 1080p)" and then "(Copy 2)" without touching original.
        let (s1, rep1) =
            preflight_for_job(&cfg, "Book Of Life", "mp4", DuplicateResolution::SaveSideBySide)
                .unwrap();
        assert_eq!(rep1, None);
        assert_eq!(s1, root.join("Book Of Life (AI 1080p).mp4"));
        fs::write(&s1, b"ai-copy").unwrap();
        let (s2, _) =
            preflight_for_job(&cfg, "Book Of Life", "mp4", DuplicateResolution::SaveSideBySide)
                .unwrap();
        assert_eq!(s2, root.join("Book Of Life (Copy 2).mp4"));

        // 3. ReplaceExisting returns the exact target + old file and delivers atomically.
        let new_src = dir.join("verified.mp4");
        fs::write(&new_src, b"new-verified-1080p-movie").unwrap();
        let mut job = Job::new(new_src.clone(), None);
        job.name = "Book Of Life".into();
        job.duplicate_resolution = DuplicateResolution::ReplaceExisting;
        let (tx, _rx) = std::sync::mpsc::channel();
        job.deliver(&tx, &cfg, &new_src, "16:9 · 1080p · AI").unwrap();
        assert_eq!(job.saved, existing);
        assert_eq!(fs::read(&existing).unwrap(), b"new-verified-1080p-movie");
        assert!(job.note.contains("Replaced previous copy"));
        // Side-by-side file remained completely untouched.
        assert_eq!(fs::read(&s1).unwrap(), b"ai-copy");
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn later_save_resolves_only_an_earlier_menu_failure_on_the_same_disc() {
        let mut failed = Job { id:"1-1".into(), phase:"Attention".into(),
            note:"Menu action did not open a feature".into(),
            drive:Some(Drive{kind:"DVD".into(),key:"disc-1".into(), ..Default::default()}),
            ..Default::default() };
        let saved = Job { id:"2-1".into(),phase:"Saved".into(),..failed.clone() };
        let jobs = [saved];
        assert!(!failed.needs_review(&jobs));
        failed.id="3-1".into();
        assert!(failed.needs_review(&jobs));
        failed.id="1-1".into();
        failed.drive.as_mut().unwrap().key="disc-2".into();
        assert!(failed.needs_review(&jobs));
        failed.drive.as_mut().unwrap().key="disc-1".into();
        failed.note="DVD read failed".into();
        assert!(failed.needs_review(&jobs));
    }

    #[test]
    fn interrupted_copy_only_removes_its_own_partial_file() {
        let dir = std::env::temp_dir().join(id());
        fs::create_dir(&dir).unwrap();
        let src = dir.join("movie");
        let part = dir.join(".partial");
        fs::write(&src, "source").unwrap();
        assert!(transfer(&src, &part, |_| Err("cancel".into())).is_err());
        assert!(!part.exists());
        fs::write(&part, "other job").unwrap();
        assert!(transfer(&src, &part, |_| Ok(())).is_err());
        assert_eq!(fs::read(&part).unwrap(), b"other job");
        fs::remove_file(&part).unwrap();
        fs::remove_file(&src).unwrap();
        fs::remove_dir(dir).unwrap();
    }
}

fn sequential_mode() -> bool {
    crate::overrides::resolve_sequential(&Config::load().extra).value
}

fn parallel_encode_slots() -> usize {
    let extra = Config::load().extra;
    if crate::overrides::resolve_sequential(&extra).value {
        return 1;
    }
    let _ = crate::engine_cli::sync_memory_budget_settings();
    let resolved = crate::overrides::resolve_parallel_encodes(&extra);
    if resolved.source == crate::overrides::OverrideSource::Default
        && crate::memory_budget::shared_config().mode.is_yolo()
    {
        return crate::memory_budget::shared_system_policy()
            .runtime_limits()
            .parallel_encodes
            .max(1);
    }
    // compute.parallel_encodes is a runtime setting: the default of two is the
    // starting point, any value >= 1 is honoured, and no ceiling clamps it.
    resolved.value as usize
}

struct EncodePermit;
impl EncodePermit {
    fn gate() -> &'static (Mutex<usize>, std::sync::Condvar) {
        static GATE: std::sync::OnceLock<(Mutex<usize>, std::sync::Condvar)> =
            std::sync::OnceLock::new();
        GATE.get_or_init(|| (Mutex::new(0), std::sync::Condvar::new()))
    }
    fn acquire() -> Self {
        let (lock, cv) = Self::gate();
        let limit = parallel_encode_slots();
        let mut active = lock.lock().unwrap_or_else(|e| e.into_inner());
        while *active >= limit {
            active = cv.wait(active).unwrap_or_else(|e| e.into_inner());
        }
        *active += 1;
        Self
    }
}
impl Drop for EncodePermit {
    fn drop(&mut self) {
        let (lock, cv) = Self::gate();
        let mut active = lock.lock().unwrap_or_else(|e| e.into_inner());
        *active = active.saturating_sub(1);
        cv.notify_one();
    }
}

#[cfg(test)]
fn write_compute_settings(dir: &Path, extra_row: &str) {
    fs::write(
        dir.join("settings"),
        format!(
            "\n1080\nfalse\nfalse\ntrue\nfalse\n\n\nfalse\nfalse\nfalse\nfalse\ncpu\nfalse\nnormal\noff\n{extra_row}"
        ),
    )
    .unwrap();
}

#[test]
fn parallel_encode_permit_allows_bounded_concurrency() {
    let _lock = crate::overrides::test_env_lock();
    let _budget_lock = crate::memory_budget::shared_budget_test_lock();
    crate::overrides::clear_cli_overrides();
    std::env::remove_var("DISC_SEQUENTIAL");
    std::env::remove_var("DISC_PARALLEL_ENCODES");
    let data = crate::overrides::TestDataDir::new("encode-slots");

    // Without a compute.parallel_encodes row the default of two encodes is
    // the starting point.
    assert_eq!(parallel_encode_slots(), 2);

    // A saved value above the old cap of two is honoured: the cap is gone.
    write_compute_settings(&data.path, "compute.parallel_encodes=5\n");
    assert_eq!(parallel_encode_slots(), 5);

    // Zero cannot mean no encodes: the genuine floor of one applies.
    write_compute_settings(&data.path, "compute.parallel_encodes=0\n");
    assert_eq!(parallel_encode_slots(), 1);

    // The permit gate follows the configured count.
    write_compute_settings(&data.path, "compute.parallel_encodes=5\n");
    let p1 = EncodePermit::acquire();
    assert_eq!(parallel_encode_slots(), 5);
    drop(p1);
}

#[test]
fn yolo_mode_lifts_default_parallel_encode_slots_to_host_cores() {
    let _lock = crate::overrides::test_env_lock();
    let _budget_lock = crate::memory_budget::shared_budget_test_lock();
    crate::overrides::clear_cli_overrides();
    std::env::remove_var("DISC_SEQUENTIAL");
    std::env::remove_var("DISC_PARALLEL_ENCODES");
    let data = crate::overrides::TestDataDir::new("encode-slots-yolo");
    let saved = crate::memory_budget::shared_config();
    struct Restore(crate::memory_budget::BudgetConfig);
    impl Drop for Restore {
        fn drop(&mut self) {
            crate::memory_budget::apply_shared_config(self.0);
        }
    }
    let _restore = Restore(saved);

    fs::write(
        data.path.join("studio.json"),
        r#"{"overrides":{"memory_budget.mode":"standard"}}"#,
    )
    .unwrap();
    assert_eq!(parallel_encode_slots(), 2);

    fs::write(
        data.path.join("studio.json"),
        r#"{"overrides":{"memory_budget.mode":"yolo"}}"#,
    )
    .unwrap();
    assert_eq!(parallel_encode_slots(), crate::memory_budget::host_cpu_cores());

    fs::write(
        data.path.join("studio.json"),
        r#"{"overrides":{"memory_budget.mode":"standard"}}"#,
    )
    .unwrap();
    assert_eq!(parallel_encode_slots(), 2);
}

/// Treat the configured output height (e.g. 1080p or 4K) as a minimum floor,
/// never a downscale cap: if scaling to `requested_height` would shrink either
/// stored pixel dimension below the source (or keep both identical), return `0`
/// so the pipeline keeps the source's native dimensions untouched (preserving
/// 1080p, 2K DCI 2048×1080, 1440p, 4K UHD/DCI, and 8K at full resolution).
/// True when the source carries multiple audio tracks that the in-process
/// pure-Rust encoder can preserve intact, whereas the single-stream platform
/// encoder on Windows would drop additional audio tracks.
pub(crate) fn in_process_preserves_multitrack(path: &Path) -> bool {
    match crate::media_pipeline::source::detect(path) {
        Ok(crate::media_pipeline::source::SourceKind::Mp4) => {
            crate::media_pipeline::mp4::read_tracks(path).is_ok_and(|tracks| {
                let video_ok = tracks.iter().any(|t| {
                    t.is_video() && matches!(t.codec.as_str(), "avc1" | "avc3" | "av01")
                });
                let audio_tracks: Vec<_> = tracks.iter().filter(|t| t.is_audio()).collect();
                let audio_ok = audio_tracks.iter().all(|t| {
                    t.is_ac3
                        || t.codec == "mp4a"
                        || matches!(t.codec.as_str(), ".mp2" | ".mp3")
                });
                video_ok && audio_tracks.len() > 1 && audio_ok
            })
        }
        Ok(crate::media_pipeline::source::SourceKind::Matroska) => {
            crate::media_pipeline::profile::profile(path).is_ok_and(|prof| {
                prof.audio_tracks > 1 && matches!(prof.video.as_str(), "h264" | "mpeg2video")
            })
        }
        _ => false,
    }
}

pub(crate) fn effective_target_height(info: &media::Info, requested_height: u32) -> u32 {
    if requested_height == 0 {
        return 0;
    }
    match media::target(info, requested_height) {
        Ok((tw, th)) => {
            let (sw, sh) = (info.size.0 & !1, info.size.1 & !1);
            if tw < sw || th < sh || (tw == sw && th == sh) {
                0
            } else {
                requested_height
            }
        }
        Err(_) => requested_height,
    }
}

#[cfg(test)]
mod settings_passthrough_tests {
    use super::*;

    fn write_settings(dir: &Path, height: &str, device: &str) {
        // The 16-row base layout: dest, height, auto, eject, hw, detail,
        // watch, ai, remote, mcp, share, advertise, device, queen, rate, texture.
        fs::write(
            dir.join("settings"),
            format!(
                "movies\n{height}\nfalse\nfalse\ntrue\nfalse\n\n\nfalse\nfalse\nfalse\nfalse\n{device}\nfalse\nnormal\noff\n"
            ),
        )
        .unwrap();
    }

    #[test]
    fn saved_height_and_device_pass_through_unchanged() {
        let _lock = crate::overrides::test_env_lock();
        let data = crate::overrides::TestDataDir::new("settings-passthrough");

        // A saved 1440p target is a saved choice: the old load silently
        // overrode anything but 0 or 2160 to 1080.
        write_settings(&data.path, "1440", "cuda:2");
        let cfg = Config::load();
        assert_eq!(cfg.height, 1440);
        assert_eq!(cfg.device, "cuda:2");

        // auto and any discovered device id are preserved as well.
        write_settings(&data.path, "2160", "auto");
        let cfg = Config::load();
        assert_eq!(cfg.height, 2160);
        assert_eq!(cfg.device, "auto");

        // The saved values survive a save and load round trip.
        write_settings(&data.path, "1440", "cuda:2");
        let saved = Config::load().data();
        let other = crate::overrides::TestDataDir::new("settings-roundtrip");
        fs::write(other.path.join("settings"), &saved).unwrap();
        let cfg = Config::load();
        assert_eq!(cfg.height, 1440);
        assert_eq!(cfg.device, "cuda:2");
    }

    #[test]
    fn missing_rows_keep_the_0_4_41_defaults() {
        let _lock = crate::overrides::test_env_lock();
        let data = crate::overrides::TestDataDir::new("settings-defaults");

        // A missing or unreadable row falls back to the default starting
        // point; that is the only place 1080 and cpu come from now.
        write_settings(&data.path, "not-a-size", "");
        let cfg = Config::load();
        assert_eq!(cfg.height, 1080);
        assert_eq!(cfg.device, "cpu");
    }
}

#[cfg(test)]
mod eject_path_tests {
    use super::*;

    fn settings_with_eject(dir: &Path, eject: &str) {
        fs::write(
            dir.join("settings"),
            format!("movies\n1080\ntrue\n{eject}\ntrue\nfalse\n"),
        )
        .unwrap();
    }

    #[test]
    fn missing_settings_keep_eject_default_off() {
        let _lock = crate::overrides::test_env_lock();
        let dir = crate::overrides::TestDataDir::new("eject-default");
        assert!(!dir.path.join("settings").exists());
        assert!(!Config::load().eject, "default for a missing settings file is eject Off");
        settings_with_eject(&dir.path, "false");
        assert!(!Config::load().eject, "an explicit saved choice is kept");
        settings_with_eject(&dir.path, "true");
        assert!(Config::load().eject);
    }

    fn source(name: &str) -> String {
        let p = Path::new(env!("CARGO_MANIFEST_DIR")).join("src").join(name);
        fs::read_to_string(p).unwrap().replace("\r\n", "\n")
    }

    /// Text between two markers.
    fn between<'a>(src: &'a str, from: &str, to: &str) -> &'a str {
        let start = src.find(from).unwrap_or_else(|| panic!("missing {from}"));
        let rest = &src[start..];
        let end = rest.find(to).unwrap_or_else(|| panic!("missing {to}"));
        &rest[..end]
    }

    /// Text of a function body starting at the given signature.
    fn body<'a>(src: &'a str, sig: &str) -> &'a str {
        let start = src.find(sig).unwrap_or_else(|| panic!("missing {sig}"));
        let rest = &src[start..];
        let end = rest[sig.len()..]
            .find("\n}\n")
            .or_else(|| rest[sig.len()..].find("\n },\n"))
            .map(|e| e + sig.len() + 1)
            .unwrap_or(rest.len());
        &rest[..end]
    }

    #[test]
    fn headless_queen_dvd_path_keeps_auto_eject_unless_no_eject() {
        let cmd = source("command.rs");
        let arm = between(&cmd, "\"--queen-dvd\"=>{", "\"--drives\"=>");
        assert!(arm.contains("Config::load()"));
        assert!(arm.contains("j.spawn(tx,cfg,false)"));
        assert!(arm.contains("if a.iter().any(|s|s==\"--no-eject\"){cfg.eject=false;}"));
        assert_eq!(arm.matches("cfg.eject=false").count(), 1);
        let retry = between(&cmd, "\"--retry-disc\"=>{", "\"--library-scan\"=>");
        assert!(retry.contains("Config::load()"));
        assert!(!retry.contains("eject=false"));
    }

    #[test]
    fn gui_worker_and_mcp_paths_use_saved_config_without_disabling_eject() {
        let bridge = source("bridge.rs");
        assert!(bridge.contains("job.spawn(tx, c, approved)"));
        assert!(!bridge.contains("c.eject=false") && !bridge.contains("c.eject = false"));
        let ui = source("ui.rs");
        assert!(!ui.contains("cfg.eject=false") && !ui.contains("cfg.eject = false"));
        for f in ["dvd_queue.rs", "queue.rs"] {
            let s = source(f);
            let s = s.split("mod eject_path_tests").next().unwrap().to_string();
            assert!(!s.contains("cfg.eject=false") && !s.contains("cfg.eject = false"), "{f}");
        }
    }

    #[test]
    fn completed_save_runs_the_eject_step_for_every_disc_job() {
        let q = source("queue.rs");
        let deliver = body(&q, "fn deliver_once(");
        assert!(deliver.contains("if let Some(d)=self.drive.clone().filter(|_|cfg.eject) {"));
        assert!(deliver.contains("Movie verified · Ejecting the original disc"));
        assert!(deliver.contains("let result=release_disc(&d);"));
        let batch = source("batch.rs");
        assert!(batch.contains("if cfg.eject {"));
        assert!(batch.contains("All programs verified · Ejecting disc"));
        // Every completed DVD save path goes through deliver.
        let dvd = source("dvd_queue.rs");
        assert!(dvd.contains("self.deliver("));
        let preserve = source("preserve.rs");
        assert!(preserve.contains("self.deliver(tx, cfg, output, &label)"));
    }
}


#[cfg(test)]
mod settings_default_tests {
    use super::*;

    /// Every persisted setting of the inventory (the 67-row baseline plus the
    /// upscaling and capture rows), with the default the GUI shows when the
    /// settings file or the line is missing.
    fn assert_baseline_defaults(c: &Config, case: &str) {
        let mut checked = Vec::new();
        macro_rules! row {
            ($n:expr, $ok:expr) => {{
                assert!($ok, "{case}: inventory row {} differs from the baseline default", $n);
                checked.push($n);
            }};
        }
        row!(1, c.dest.is_empty());
        row!(2, c.height == 1080);
        row!(4, !c.auto);
        row!(5, !c.eject);
        row!(6, c.hw);
        row!(7, !c.detail && !c.remote && !c.queen);
        row!(11, c.quality.rate() == "normal");
        row!(12, c.quality.texture() == "off");
        row!(14, c.watch.is_empty());
        row!(17, c.ai.is_empty());
        row!(20, c.device == "cpu");
        row!(21, !c.mcp);
        row!(22, !c.share);
        row!(23, !c.advertise);
        let ex = &c.extra;
        row!(50, ex.data_dir.is_empty());
        row!(51, ex.ffmpeg_path.is_empty());
        row!(52, ex.vlc_path.is_empty());
        row!(53, ex.ffprobe_path.is_empty());
        row!(54, ex.planner_runner.is_empty() && ex.planner_home.is_empty());
        row!(55, ex.planner_peer.is_empty());
        row!(56, !ex.sequential);
        row!(57, !ex.force_software);
        row!(58, ex.play_up.is_none());
        row!(59, ex.mount_roots.is_empty());
        row!(60, ex.search_peer.is_empty());
        row!(61, ex.titles_tsv.is_empty());
        row!(62, ex.catalog_overrides.is_empty() && ex.specials_overrides.is_empty());
        row!(63, ex.node_home.is_empty() && ex.node_weights.is_empty() && ex.node_ip.is_empty() && !ex.node_advertise);
        row!(64, ex.serve_port.is_none());
        row!(65, ex.import_source.is_empty());
        row!(66, ex.queen_dvd_source.is_empty());
        row!(67, !ex.library_scan_queen);
        row!(68, ex.upscale_ai_backend.is_empty());
        row!(69, !ex.upscale_denoise);
        row!(70, ex.upscale_sharpen);
        row!(71, ex.capture_mode.is_empty());
        row!(72, ex.capture_scene.is_empty());
        row!(73, ex.capture_layers.is_empty());
        row!(74, ex.capture_stream.is_empty());
        row!(75, !ex.capture_camera_fx);
        row!(76, !ex.capture_mic_fx);
        row!(77, ex.capture_card.is_empty());
        row!(78, ex.capture_encoder_tune.is_empty());
        row!(79, !ex.ai_assist);
        row!(80, !ex.capture_auto_record);
        row!(81, ex.capture_video_bitrate_kbps.is_empty());
        row!(82, ex.capture_fps.is_empty());
        row!(83, ex.capture_rate_control.is_empty());
        row!(84, ex.capture_codec.is_empty());
        row!(85, ex.capture_keyframes.is_empty());
        row!(86, ex.capture_bframes.is_empty());
        row!(87, ex.capture_lookahead.is_empty());
        row!(88, ex.capture_timing.is_empty());
        row!(89, ex.capture_container.is_empty());
        row!(90, ex.capture_audio_tracks.is_empty());
        row!(91, ex.capture_audio_hz.is_empty());
        row!(92, ex.capture_audio_channels.is_empty());
        row!(93, ex.capture_audio_bitrate_kbps.is_empty());
        assert_eq!(checked.len(), 58, "{case}");
    }

    #[test]
    fn missing_settings_file_resolves_to_0_4_41_defaults() {
        let _lock = crate::overrides::test_env_lock();
        let dir = crate::overrides::TestDataDir::new("defaults-missing-file");
        assert!(!dir.path.join("settings").exists());
        assert_baseline_defaults(&Config::load(), "missing settings file");
    }

    #[test]
    fn missing_settings_lines_resolve_to_0_4_41_defaults() {
        let _lock = crate::overrides::test_env_lock();
        let dir = crate::overrides::TestDataDir::new("defaults-missing-lines");
        // Only the movie folder line is present; every later line is missing.
        fs::write(dir.path.join("settings"), "movies\n").unwrap();
        let c = Config::load();
        assert_eq!(c.dest, "movies");
        let mut c2 = c.clone();
        c2.dest.clear();
        assert_baseline_defaults(&c2, "missing settings lines");
        // Blank lines are missing values too.
        fs::write(dir.path.join("settings"), "\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n").unwrap();
        assert_baseline_defaults(&Config::load(), "blank settings lines");
    }

    #[test]
    fn saved_eject_choice_is_kept() {
        let _lock = crate::overrides::test_env_lock();
        let dir = crate::overrides::TestDataDir::new("defaults-saved-eject");
        fs::write(dir.path.join("settings"), "movies\n1080\ntrue\ntrue\ntrue\nfalse\n").unwrap();
        assert!(Config::load().eject);
        fs::write(dir.path.join("settings"), "movies\n1080\ntrue\nfalse\ntrue\nfalse\n").unwrap();
        assert!(!Config::load().eject);
    }

    #[test]
    fn every_setting_survives_a_save_and_load_roundtrip() {
        let _lock = crate::overrides::test_env_lock();
        let dir = crate::overrides::TestDataDir::new("defaults-roundtrip");
        let mut c = Config::load();
        c.dest = "/movies".into();
        c.height = 2160;
        c.auto = true;
        c.eject = true;
        c.hw = false;
        c.detail = true;
        c.watch = "/intake".into();
        c.ai = "/ai-exchange".into();
        c.remote = true;
        c.mcp = true;
        c.share = true;
        c.advertise = true;
        c.device = "cuda:1".into();
        c.queen = true;
        c.quality = crate::quality::Quality::parse("maximum", "balanced").unwrap();
        c.extra.capture_mode = "advanced".into();
        c.extra.capture_scene = "Main scene".into();
        c.extra.capture_layers = "Screen;Audio;Camera".into();
        c.extra.capture_stream = "rtmp://example.live/app/key".into();
        c.extra.capture_camera_fx = true;
        c.extra.capture_mic_fx = true;
        c.extra.capture_card = "Capture card 1".into();
        c.extra.capture_encoder_tune = "quality".into();
        c.extra.ai_assist = true;
        c.extra.capture_auto_record = true;
        c.extra.capture_video_bitrate_kbps = "250000".into();
        c.extra.capture_fps = "240".into();
        c.extra.capture_rate_control = "cqp".into();
        c.extra.capture_codec = "hevc".into();
        c.extra.capture_keyframes = "300".into();
        c.extra.capture_bframes = "4".into();
        c.extra.capture_lookahead = "8".into();
        c.extra.capture_timing = "cfr".into();
        c.extra.capture_container = "mp4".into();
        c.extra.capture_audio_tracks = "aac:48000:2:16:192;pcm:48000:2:16:0".into();
        c.extra.capture_audio_hz = "48000".into();
        c.extra.capture_audio_channels = "2".into();
        c.extra.capture_audio_bitrate_kbps = "256".into();
        fs::write(dir.path.join("settings"), c.data()).unwrap();
        assert_eq!(
            Config::load(),
            c,
            "every saved setting must load back unchanged"
        );
    }

    #[test]
    fn sync_folder_saved_prunes_deleted_movies_and_populates_from_folder() {
        let _env_lock = crate::overrides::test_env_lock();
        let _data = crate::overrides::TestDataDir::new("folder-saved-sync");
        let movies = home().join("Movies");
        fs::create_dir_all(&movies).unwrap();
        let existing = movies.join("Alice in Wonderland (1951).mp4");
        fs::write(&existing, b"mp4").unwrap();
        let deleted = movies.join("Frosty the Snowman.mp4");

        // Create a stale Saved job pointing to a deleted file.
        let mut stale = Job::new(deleted.clone(), None);
        stale.id = "1797438568707455000-21252".into();
        stale.name = "Frosty the Snowman".into();
        stale.saved = deleted;
        stale.phase = "Saved".into();
        stale.persist().unwrap();
        assert!(home().join("cache").join(&stale.id).is_dir());

        let mut jobs = vec![stale.clone()];
        assert!(sync_folder_saved(&mut jobs, &movies));
        assert!(
            !jobs.iter().any(|j| j.name.contains("Frosty")),
            "deleted movie must be pruned from Saved list"
        );
        assert!(
            !home().join("cache").join(&stale.id).exists(),
            "stale cache directory for deleted movie must be cleaned"
        );
        let alice = jobs
            .iter()
            .find(|j| j.saved == existing)
            .expect("existing movie in folder must populate Saved list");
        assert_eq!(alice.phase, "Saved");
        assert_eq!(alice.name, "Alice in Wonderland (1951)");

        // Deleting Alice via remove_job_entry(delete_file=true) removes both file and list entry.
        let alice_id = alice.id.clone();
        remove_job_entry(&mut jobs, &alice_id, true).unwrap();
        assert!(!existing.exists());
        assert!(jobs.is_empty());
    }

    #[test]
    fn clear_finished_jobs_clears_cache_history_but_preserves_folder_movies() {
        let _env_lock = crate::overrides::test_env_lock();
        let _data = crate::overrides::TestDataDir::new("clear-finished");
        let movies = home().join("Movies");
        fs::create_dir_all(&movies).unwrap();
        let kept = movies.join("Blade II (2002).mp4");
        fs::write(&kept, b"mp4").unwrap();

        let mut done = Job::new(kept.clone(), None);
        done.id = "1797433658832466100-24720".into();
        done.name = "Blade II (2002)".into();
        done.saved = kept.clone();
        done.phase = "Saved".into();
        done.persist().unwrap();

        let mut failed = Job::new(movies.join("Old.iso"), None);
        failed.id = "1797433658832466101-24720".into();
        failed.name = "Old".into();
        failed.phase = "Attention".into();
        failed.persist().unwrap();

        let mut jobs = vec![done.clone(), failed.clone()];
        let cleared = clear_finished_jobs(&mut jobs, &movies).unwrap();
        assert_eq!(cleared, 2);
        assert!(!home().join("cache").join(&done.id).exists());
        assert!(!home().join("cache").join(&failed.id).exists());
        assert!(kept.is_file(), "clear_finished_jobs must never delete movie files");
        assert_eq!(jobs.len(), 1);
        assert_eq!(jobs[0].saved, kept);
        assert!(jobs[0].id.starts_with("folder:"));
    }

    #[test]
    fn effective_target_height_never_downgrades_high_res_sources() {
        let mk = |w, h, par| media::Info {
            size: (w, h),
            par,
            fps: (24000, 1001),
            ticks: 10_000_000,
            video: crate::media_pipeline::source::VIDEO_H264,
            audio: crate::media_pipeline::source::AUDIO_AAC,
        };
        // SD / 720p sources still upscale to 1080p.
        assert_eq!(effective_target_height(&mk(720, 480, (32, 27)), 1080), 1080);
        assert_eq!(effective_target_height(&mk(1280, 720, (1, 1)), 1080), 1080);
        // 1080p, 1080p CinemaScope, 2K DCI, 2K CinemaScope, 1440p, 4K, and 8K stay native at 1080p target.
        for (w, h) in [
            (1920, 1080),
            (1920, 804),
            (2048, 1080),
            (2048, 858),
            (2560, 1440),
            (3840, 2160),
            (3840, 1600),
            (4096, 2160),
            (7680, 4320),
        ] {
            let info = mk(w, h, (1, 1));
            let eff = effective_target_height(&info, 1080);
            assert_eq!(eff, 0, "{w}x{h} must never downgrade when target=1080");
            assert_eq!(media::target(&info, eff).unwrap(), (w & !1, h & !1));
        }
        // 4K DCI and 8K stay native even when target=2160 (4K).
        assert_eq!(effective_target_height(&mk(4096, 2160, (1, 1)), 2160), 0);
        assert_eq!(effective_target_height(&mk(7680, 4320, (1, 1)), 2160), 0);
        // 1080p, 2K DCI, and 1440p upscale to 4K when target=2160.
        assert_eq!(effective_target_height(&mk(1920, 1080, (1, 1)), 2160), 2160);
        assert_eq!(effective_target_height(&mk(2048, 1080, (1, 1)), 2160), 2160);
        assert_eq!(effective_target_height(&mk(2560, 1440, (1, 1)), 2160), 2160);
        // Anamorphic 1440x1080 (PAR 4:3 -> display 1920x1080) expands cleanly to 1920x1080.
        assert_eq!(effective_target_height(&mk(1440, 1080, (4, 3)), 1080), 1080);
    }

    #[test]
    fn bonus_disc_auto_export_cleans_scratch_when_every_title_fails() {
        let _env_lock = crate::overrides::test_env_lock();
        let data = crate::overrides::TestDataDir::new("bonus-queue-scratch");
        let disc = data.path.join("disc");
        let video_ts = disc.join("VIDEO_TS");
        fs::create_dir_all(&video_ts).unwrap();
        let spec = crate::disc_optical::ifo::VtsSpec {
            vts_number: 1,
            aspect: crate::disc_optical::ifo::AspectRatio::Ratio4x3,
            angles: 1,
            audio_tracks: vec![],
            pgcs: vec![crate::disc_optical::ifo::PgcSpec {
                chapters: 1,
                cells: vec![crate::disc_optical::ifo::CellSpec {
                    vob_id: 1,
                    cell_id: 1,
                    first_sector: 0,
                    last_sector: 9,
                    duration_secs: 1,
                }],
                vm_commands: vec![],
            }],
        };
        fs::write(
            video_ts.join("VIDEO_TS.IFO"),
            crate::disc_optical::ifo::build_vmg_ifo(std::slice::from_ref(&spec), &[]),
        )
        .unwrap();
        fs::write(
            video_ts.join("VTS_01_0.IFO"),
            crate::disc_optical::ifo::build_vts_ifo(&spec),
        )
        .unwrap();
        // No VTS_01_1.VOB: scan succeeds, export creates scratch and fails.
        let drive = Drive {
            root: disc.clone(),
            key: "bonus-test".into(),
            label: "SAMPLE_BONUS".into(),
            kind: "DVD".into(),
        };
        let scan = crate::bonus_extras::scan_disc(&disc, Some(&drive.label)).unwrap();
        assert_eq!(scan.extras.len(), 1);
        let mut job = Job::new(disc.clone(), Some(drive.clone()));
        let mut cfg = Config::load();
        cfg.dest = data.path.join("out").display().to_string();
        let (tx, _rx) = std::sync::mpsc::channel();
        let err = job
            .export_bonus_disc_extras(&tx, &cfg, &drive, &scan)
            .unwrap_err();
        assert!(
            err.contains("No bonus extra could be exported"),
            "unexpected error: {err}"
        );
        assert!(
            !job.local().join("extras").exists(),
            "queue bonus export left scratch behind on error"
        );
    }

    #[test]
    fn job_persist_and_read_job_round_trip_bonus_extras() {
        let _env_lock = crate::overrides::test_env_lock();
        let data = crate::overrides::TestDataDir::new("bonus-extras-persist");
        let disc = data.path.join("disc");
        fs::create_dir_all(&disc).unwrap();

        let expected = vec![
            crate::bonus_extras::Extra {
                title: 2,
                set: 1,
                pgc: 2,
                label: "TRAILER".into(),
                kind: "trailer".into(),
                secs: 120,
                source: "bonus_disc".into(),
            },
            crate::bonus_extras::Extra {
                title: 3,
                set: 2,
                pgc: 1,
                label: "Behind the Scenes: Part 1".into(),
                kind: "behind_the_scenes".into(),
                secs: 645,
                source: "bonus_disc".into(),
            },
        ];

        let expected_failed = vec![crate::bonus_extras::FailedExtra {
            title: 3,
            kind: "behind_the_scenes".into(),
            error: "VOB sector read truncated".into(),
        }];

        // With an optical drive attached (typical Extras review job).
        let drive = Drive {
            root: disc.clone(),
            key: "bonus-persist-key".into(),
            label: "SAMPLE_BONUS".into(),
            kind: "DVD".into(),
        };
        let mut with_drive = Job::new(disc.clone(), Some(drive));
        with_drive.phase = "Extras review".into();
        with_drive.note = "1 bonus extras saved · 1 failed: Title 3 (Behind the Scenes): VOB sector read truncated".into();
        with_drive.extras = expected.clone();
        with_drive.extras_failed = expected_failed.clone();
        with_drive.persist().unwrap();

        let restored = read_job(&with_drive.local()).expect("persisted Extras review job reads back");
        assert_eq!(restored.phase, "Extras review");
        assert_eq!(restored.extras, expected);
        assert_eq!(restored.extras_failed, expected_failed);
        assert!(restored.drive.is_some());
        assert!(
            history()
                .iter()
                .any(|j| j.id == with_drive.id
                    && j.phase == "Extras review"
                    && j.extras == expected
                    && j.extras_failed == expected_failed),
            "history() must restore persisted Job.extras and Job.extras_failed"
        );

        // Without an optical drive (ensures empty drive lines do not shift the extras lines).
        let mut without_drive = Job::new(disc.clone(), None);
        without_drive.phase = "Extras review".into();
        without_drive.extras = expected.clone();
        without_drive.extras_failed = expected_failed.clone();
        without_drive.persist().unwrap();
        let restored_no_drive =
            read_job(&without_drive.local()).expect("persisted job without drive reads back");
        assert!(restored_no_drive.drive.is_none());
        assert_eq!(restored_no_drive.extras, expected);
        assert_eq!(restored_no_drive.extras_failed, expected_failed);

        // Clearing extras and failures and persisting again clears them on disk too.
        with_drive.extras.clear();
        with_drive.extras_failed.clear();
        with_drive.phase = "Bonus disc".into();
        with_drive.note = "Bonus extras skipped.".into();
        with_drive.persist().unwrap();
        let cleared = read_job(&with_drive.local()).expect("cleared job reads back");
        assert_eq!(cleared.phase, "Bonus disc");
        assert!(cleared.extras.is_empty());
        assert!(cleared.extras_failed.is_empty());

        // Legacy 12-line job files without extras lines continue to load cleanly.
        let legacy_dir = home().join("cache").join("999999999-1");
        fs::create_dir_all(&legacy_dir).unwrap();
        fs::write(
            legacy_dir.join("job"),
            "Sample\nSAMPLE\n/disc\n\n\nExtras review\nOld format\n0\n\n0\nkey1\nDVD\n",
        )
        .unwrap();
        let legacy = read_job(&legacy_dir).expect("legacy 12-line job file reads back");
        assert_eq!(legacy.phase, "Extras review");
        assert!(legacy.extras.is_empty());
        assert!(legacy.extras_failed.is_empty());
    }
}
