//! Shared multicore worker scheduler for web-page source refreshes,
//! multi-pass rendering, and concurrent sub-resource fetching/decoding.
//!
//! All web-page work in the process shares this scheduler so Studio scenes
//! with many web-page layers never spawn an unbounded thread per source.
//! Concurrency follows the active R16 resource mode (`Standard` proportional
//! multicore baseline, `Performance` full usable host cores, `YOLO` uncapped)
//! and honors runtime `web_page.max_workers` overrides in Standard/Performance.

use std::any::Any;
use std::cell::Cell;
use std::collections::VecDeque;
use std::panic::{catch_unwind, resume_unwind, AssertUnwindSafe};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::mpsc::{self, Receiver};
use std::sync::{Arc, Condvar, Mutex, OnceLock};
use std::thread;
use std::time::Duration;

use crate::memory_budget::{BudgetPolicy, ResourceMode};

const WORKER_IDLE_TIMEOUT: Duration = Duration::from_secs(5);

static NEXT_BATCH_ID: AtomicU64 = AtomicU64::new(1);

thread_local! {
    static IN_WEB_PAGE_WORKER: Cell<bool> = const { Cell::new(false) };
}

/// Measured live statistics from the shared web-page scheduler.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SchedulerStats {
    pub live_workers: usize,
    pub active_jobs: usize,
    pub queued_jobs: usize,
    pub spawned_workers: u64,
    pub submitted_jobs: u64,
    pub completed_jobs: u64,
    pub peak_concurrency: usize,
}

/// Compute the measured usable host CPU topology worker ceiling for the active
/// resource mode (`Standard` = proportional 50% baseline with multicore floor
/// up to host cores, `Performance` = full usable host cores, `YOLO` = uncapped).
pub fn topology_worker_ceiling(policy: &BudgetPolicy) -> Option<usize> {
    let cores = crate::memory_budget::host_cpu_cores().max(1);
    match policy.mode {
        ResourceMode::Yolo => None,
        ResourceMode::Standard => Some((cores / 2).max(2).min(cores).max(1)),
        ResourceMode::Performance => Some(cores),
    }
}

/// Compute the effective worker concurrency ceiling for the active resource
/// mode and runtime `web_page.max_workers` setting (`0` = automatic).
///
/// Standard and Performance modes are always bounded against the measured
/// usable host CPU topology so a large configured override cannot oversubscribe
/// worker threads or queues. Only YOLO mode lifts all software thread caps
/// (`None`).
pub fn effective_worker_limit(configured_workers: u64, policy: &BudgetPolicy) -> Option<usize> {
    let ceiling = topology_worker_ceiling(policy)?;
    if configured_workers > 0 {
        let requested = usize::try_from(configured_workers)
            .unwrap_or(usize::MAX)
            .max(1);
        Some(requested.min(ceiling))
    } else {
        Some(ceiling)
    }
}

struct ScheduledTask {
    budget: Option<crate::memory_budget::BudgetConfig>,
    batch_id: Option<u64>,
    limit: Option<usize>,
    run: Box<dyn FnOnce() + Send + 'static>,
}

#[derive(Default)]
struct SchedulerInner {
    queue: VecDeque<ScheduledTask>,
    active_jobs: usize,
    idle_workers: usize,
    live_workers: usize,
    spawned_workers: u64,
    submitted_jobs: u64,
    completed_jobs: u64,
    peak_concurrency: usize,
}

impl SchedulerInner {
    fn pop_runnable(&mut self) -> Option<ScheduledTask> {
        let active = self.active_jobs;
        let idx = self.queue.iter().position(|task| match task.limit {
            None => true,
            Some(max) => active < max.max(1),
        })?;
        self.queue.remove(idx)
    }

    fn has_runnable(&self) -> bool {
        let active = self.active_jobs;
        self.queue.iter().any(|task| match task.limit {
            None => true,
            Some(max) => active < max.max(1),
        })
    }

    fn desired_live_workers(&self) -> usize {
        let mut uncapped_queued = 0usize;
        let mut max_capped_target = 0usize;
        let mut capped_queued = 0usize;
        for task in &self.queue {
            match task.limit {
                None => uncapped_queued += 1,
                Some(max) => {
                    capped_queued += 1;
                    max_capped_target = max_capped_target.max(max.max(1));
                }
            }
        }
        let for_capped = if capped_queued > 0 {
            (self.active_jobs + capped_queued).min(max_capped_target)
        } else {
            0
        };
        let for_uncapped = if uncapped_queued > 0 {
            self.active_jobs + uncapped_queued
        } else {
            0
        };
        for_capped.max(for_uncapped)
    }
}

struct SharedWebPageScheduler {
    inner: Mutex<SchedulerInner>,
    ready: Condvar,
}

impl SharedWebPageScheduler {
    fn new() -> Arc<Self> {
        Arc::new(Self {
            inner: Mutex::new(SchedulerInner::default()),
            ready: Condvar::new(),
        })
    }

    fn spawn_workers(self: &Arc<Self>, count: usize) {
        for _ in 0..count {
            let pool = Arc::clone(self);
            let builder = thread::Builder::new().name("web-page-worker".into());
            if builder.spawn(move || pool.worker_loop()).is_err() {
                let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
                inner.live_workers = inner.live_workers.saturating_sub(1);
                self.ready.notify_all();
            }
        }
    }

    fn enqueue(
        self: &Arc<Self>,
        batch_id: Option<u64>,
        limit: Option<usize>,
        run: Box<dyn FnOnce() + Send + 'static>,
    ) {
        let spawn_count = {
            let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
            inner.submitted_jobs = inner.submitted_jobs.saturating_add(1);
            inner.queue.push_back(ScheduledTask {
                budget: crate::memory_budget::local_config(),
                batch_id,
                limit,
                run,
            });
            let target_live = inner.desired_live_workers();
            let to_spawn = target_live.saturating_sub(inner.live_workers);
            if to_spawn > 0 {
                inner.live_workers += to_spawn;
                inner.spawned_workers = inner.spawned_workers.saturating_add(to_spawn as u64);
            }
            self.ready.notify_one();
            to_spawn
        };
        if spawn_count > 0 {
            self.spawn_workers(spawn_count);
        }
    }

    /// Atomically enqueue up to `max_helpers` batch helpers. When invoked from
    /// inside an existing pool worker (`in_worker == true`), only spare worker
    /// capacity (when no top-level jobs are waiting) is enlisted so nested
    /// `run_batch` calls never starve the pool, pile up ghost helpers, or
    /// deadlock when concurrent refreshes saturate `limit`.
    fn enqueue_batch_helpers<F>(
        self: &Arc<Self>,
        batch_id: u64,
        limit: Option<usize>,
        max_helpers: usize,
        in_worker: bool,
        mut make_helper: F,
    ) -> usize
    where
        F: FnMut() -> Box<dyn FnOnce() + Send + 'static>,
    {
        if max_helpers == 0 {
            return 0;
        }
        let (enqueued, spawn_count) = {
            let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
            let allowed = if in_worker {
                if !inner.queue.is_empty() {
                    0
                } else {
                    match limit {
                        None => max_helpers,
                        Some(max) => max.max(1).saturating_sub(inner.active_jobs).min(max_helpers),
                    }
                }
            } else {
                max_helpers
            };
            if allowed == 0 {
                return 0;
            }
            for _ in 0..allowed {
                inner.submitted_jobs = inner.submitted_jobs.saturating_add(1);
                inner.queue.push_back(ScheduledTask {
                    budget: crate::memory_budget::local_config(),
                    batch_id: Some(batch_id),
                    limit,
                    run: make_helper(),
                });
            }
            let target_live = inner.desired_live_workers();
            let to_spawn = target_live.saturating_sub(inner.live_workers);
            if to_spawn > 0 {
                inner.live_workers += to_spawn;
                inner.spawned_workers = inner.spawned_workers.saturating_add(to_spawn as u64);
            }
            if allowed == 1 {
                self.ready.notify_one();
            } else {
                self.ready.notify_all();
            }
            (allowed, to_spawn)
        };
        if spawn_count > 0 {
            self.spawn_workers(spawn_count);
        }
        enqueued
    }

    /// Remove any unstarted helper tasks for a completed batch so stale
    /// closures never accumulate in the global scheduler queue.
    fn cancel_batch(&self, batch_id: u64) {
        let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        inner.queue.retain(|task| task.batch_id != Some(batch_id));
    }

    /// Account for items completed directly by the calling thread participating
    /// in a `run_batch` execution when fast work completes before helper threads
    /// wake up.
    fn record_caller_batch(&self, completed: u64) {
        if completed == 0 {
            return;
        }
        let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        inner.submitted_jobs = inner.submitted_jobs.saturating_add(completed);
        inner.completed_jobs = inner.completed_jobs.saturating_add(completed);
    }

    fn worker_loop(self: Arc<Self>) {
        IN_WEB_PAGE_WORKER.with(|flag| flag.set(true));
        loop {
            let task = {
                let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
                loop {
                    if let Some(task) = inner.pop_runnable() {
                        inner.active_jobs += 1;
                        if inner.active_jobs > inner.peak_concurrency {
                            inner.peak_concurrency = inner.active_jobs;
                        }
                        break Some(task);
                    }
                    inner.idle_workers += 1;
                    let (guard, timeout) = self
                        .ready
                        .wait_timeout(inner, WORKER_IDLE_TIMEOUT)
                        .unwrap_or_else(|e| e.into_inner());
                    inner = guard;
                    inner.idle_workers = inner.idle_workers.saturating_sub(1);
                    if let Some(task) = inner.pop_runnable() {
                        inner.active_jobs += 1;
                        if inner.active_jobs > inner.peak_concurrency {
                            inner.peak_concurrency = inner.active_jobs;
                        }
                        break Some(task);
                    }
                    if timeout.timed_out() && inner.queue.is_empty() {
                        inner.live_workers = inner.live_workers.saturating_sub(1);
                        break None;
                    }
                }
            };
            let Some(task) = task else {
                break;
            };
            // A refresh and its nested resource jobs share the submitting
            // request budget. Restore the worker before it serves another page.
            {
                let _budget = task.budget.map(crate::memory_budget::enter_local_config);
                let _ = catch_unwind(AssertUnwindSafe(task.run));
            }
            let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
            inner.active_jobs = inner.active_jobs.saturating_sub(1);
            inner.completed_jobs = inner.completed_jobs.saturating_add(1);
            if inner.has_runnable() {
                self.ready.notify_all();
            }
        }
        IN_WEB_PAGE_WORKER.with(|flag| flag.set(false));
    }

    fn stats(&self) -> SchedulerStats {
        let inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        SchedulerStats {
            live_workers: inner.live_workers,
            active_jobs: inner.active_jobs,
            queued_jobs: inner.queue.len(),
            spawned_workers: inner.spawned_workers,
            submitted_jobs: inner.submitted_jobs,
            completed_jobs: inner.completed_jobs,
            peak_concurrency: inner.peak_concurrency,
        }
    }
}

fn global_scheduler() -> &'static Arc<SharedWebPageScheduler> {
    static SCHEDULER: OnceLock<Arc<SharedWebPageScheduler>> = OnceLock::new();
    SCHEDULER.get_or_init(SharedWebPageScheduler::new)
}

/// Snapshot current live metrics of the process-wide shared web-page scheduler.
pub fn stats() -> SchedulerStats {
    global_scheduler().stats()
}

/// Submit an asynchronous background job (such as a Studio `WebPageFrameSource`
/// refresh) to the shared multicore scheduler, returning a channel receiver for
/// the completed result.
pub fn submit_background<T, F>(limit: Option<usize>, task: F) -> Receiver<T>
where
    T: Send + 'static,
    F: FnOnce() -> T + Send + 'static,
{
    let (tx, rx) = mpsc::sync_channel(1);
    global_scheduler().enqueue(
        None,
        limit,
        Box::new(move || {
            let value = task();
            let _ = tx.send(value);
        }),
    );
    rx
}

/// Execute a batch of independent items concurrently on the shared scheduler
/// while preserving deterministic input-order output assembly.
///
/// The calling thread participates in the shared work queue and nested calls
/// from pool workers only enlist currently idle spare capacity, purging any
/// unstarted helpers on completion and guarding against helper panics. This
/// guarantees nested batches (e.g., sub-resource fetches inside concurrent
/// Studio background refreshes) can never deadlock.
pub fn run_batch<T, O, F>(limit: Option<usize>, items: Vec<T>, work: F) -> Vec<O>
where
    T: Send + 'static,
    O: Send + 'static,
    F: Fn(T) -> O + Send + Sync + 'static,
{
    let total = items.len();
    if total == 0 {
        return Vec::new();
    }
    if total == 1 || limit == Some(1) {
        return items.into_iter().map(work).collect();
    }

    let max_helpers = match limit {
        None => total.saturating_sub(1),
        Some(max) => max.saturating_sub(1).min(total.saturating_sub(1)),
    };
    if max_helpers == 0 {
        return items.into_iter().map(work).collect();
    }

    struct BatchState<T, O> {
        queue: VecDeque<(usize, T)>,
        results: Vec<Option<O>>,
        in_flight: usize,
        remaining: usize,
        panic: Option<Box<dyn Any + Send>>,
    }

    struct BatchCleanup<'a> {
        scheduler: &'a SharedWebPageScheduler,
        batch_id: u64,
        done: Arc<AtomicBool>,
    }

    impl Drop for BatchCleanup<'_> {
        fn drop(&mut self) {
            self.done.store(true, Ordering::Release);
            self.scheduler.cancel_batch(self.batch_id);
        }
    }

    let in_worker = IN_WEB_PAGE_WORKER.with(|flag| flag.get());
    let batch_id = NEXT_BATCH_ID.fetch_add(1, Ordering::Relaxed);
    let state = Arc::new((
        Mutex::new(BatchState {
            queue: items.into_iter().enumerate().collect(),
            results: (0..total).map(|_| None).collect(),
            in_flight: 0,
            remaining: total,
            panic: None,
        }),
        Condvar::new(),
    ));
    let work = Arc::new(work);
    let done = Arc::new(AtomicBool::new(false));
    let scheduler = global_scheduler();

    let _cleanup = BatchCleanup {
        scheduler,
        batch_id,
        done: Arc::clone(&done),
    };

    let enqueued = scheduler.enqueue_batch_helpers(batch_id, limit, max_helpers, in_worker, || {
        let state = Arc::clone(&state);
        let work = Arc::clone(&work);
        let done = Arc::clone(&done);
        Box::new(move || {
            while !done.load(Ordering::Acquire) {
                let next = {
                    let mut guard = state.0.lock().unwrap_or_else(|e| e.into_inner());
                    if guard.panic.is_some() {
                        None
                    } else {
                        match guard.queue.pop_front() {
                            Some(item) => {
                                guard.in_flight += 1;
                                Some(item)
                            }
                            None => None,
                        }
                    }
                };
                let Some((idx, item)) = next else {
                    break;
                };
                let outcome = catch_unwind(AssertUnwindSafe(|| work(item)));
                let mut guard = state.0.lock().unwrap_or_else(|e| e.into_inner());
                match outcome {
                    Ok(output) => {
                        guard.results[idx] = Some(output);
                    }
                    Err(payload) => {
                        if guard.panic.is_none() {
                            guard.panic = Some(payload);
                        }
                        done.store(true, Ordering::Release);
                    }
                }
                guard.in_flight = guard.in_flight.saturating_sub(1);
                guard.remaining = guard.remaining.saturating_sub(1);
                if guard.remaining == 0 || (guard.panic.is_some() && guard.in_flight == 0) {
                    done.store(true, Ordering::Release);
                    state.1.notify_all();
                }
            }
        })
    });

    // Calling thread participates in draining the batch queue so nested batches
    // always make forward progress even when zero helpers were enlisted.
    let mut caller_completed = 0u64;
    loop {
        let next = {
            let mut guard = state.0.lock().unwrap_or_else(|e| e.into_inner());
            if guard.panic.is_some() {
                None
            } else {
                guard.queue.pop_front()
            }
        };
        let Some((idx, item)) = next else {
            break;
        };
        let outcome = catch_unwind(AssertUnwindSafe(|| work(item)));
        caller_completed = caller_completed.saturating_add(1);
        let mut guard = state.0.lock().unwrap_or_else(|e| e.into_inner());
        match outcome {
            Ok(output) => {
                guard.results[idx] = Some(output);
            }
            Err(payload) => {
                if guard.panic.is_none() {
                    guard.panic = Some(payload);
                }
                done.store(true, Ordering::Release);
            }
        }
        guard.remaining = guard.remaining.saturating_sub(1);
        if guard.remaining == 0 || (guard.panic.is_some() && guard.in_flight == 0) {
            done.store(true, Ordering::Release);
            state.1.notify_all();
        }
    }
    scheduler.record_caller_batch(caller_completed);

    // Wait for any helper still running an item it already popped.
    let mut guard = state.0.lock().unwrap_or_else(|e| e.into_inner());
    if enqueued > 0 {
        while (guard.remaining > 0 && guard.panic.is_none()) || guard.in_flight > 0 {
            guard = state.1.wait(guard).unwrap_or_else(|e| e.into_inner());
        }
    }
    if let Some(payload) = guard.panic.take() {
        drop(guard);
        resume_unwind(payload);
    }
    guard
        .results
        .drain(..)
        .map(|slot| slot.expect("every scheduled batch item produced a result"))
        .collect()
}
