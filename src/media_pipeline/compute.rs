//! Bounded multicore scheduling for the media pipeline.
//!
//! The pipeline spreads independent per-block work (motion search, macroblock
//! transforms) across the available CPU cores while keeping the output order
//! deterministic, and records what it did in an execution receipt.

// Parts of this module are building blocks of the engine. The paths that
// do not reach them yet are still being moved over, so the unused parts
// stay quiet rather than hiding the ones that matter.
#![allow(dead_code)]

use super::types::{ExecReceipt, MemoryPolicy};
use std::cell::{Cell, UnsafeCell};
use std::collections::VecDeque;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock, TryLockError};
use std::time::Instant;

// True while this thread is executing a pool job's closure. The pool holds a
// single job slot and keeps `submit_lock` for the whole job, so a nested
// `parallel_for`/`parallel_map` submitted from inside a job would block on
// that lock while the outer barrier waits for the very worker that is
// blocked. A nested job therefore runs inline on the calling thread instead
// of re-entering the pool, which also keeps tracks x channels work from
// oversubscribing the cores.
thread_local! {
    static NESTED_JOB: Cell<bool> = Cell::new(false);
}

/// Marks the current thread as inside a pool job for the guard's lifetime,
/// restoring the prior flag on drop so nested entries never clear an outer
/// guard early.
struct NestedJobGuard(bool);

impl NestedJobGuard {
    fn enter() -> Self {
        let prev = NESTED_JOB.with(|nested| {
            let was = nested.get();
            nested.set(true);
            was
        });
        Self(prev)
    }
}

impl Drop for NestedJobGuard {
    fn drop(&mut self) {
        NESTED_JOB.with(|nested| nested.set(self.0));
    }
}

/// Memory ceiling derived from the machine and the active policy.
#[derive(Debug, Clone)]
pub struct MemoryBudget {
    pub policy: MemoryPolicy,
    pub total_system_bytes: u64,
    pub unified_memory: bool,
    pub resident_ceiling_bytes: u64,
}

impl MemoryBudget {
    /// Default OS, driver, and safety reservation kept back in Performance mode (2 GiB).
    pub const PERFORMANCE_RESERVE_BYTES: u64 = 2 * 1024 * 1024 * 1024;

    pub fn compute(total_system_bytes: u64, unified_memory: bool, policy: MemoryPolicy) -> Self {
        let ceiling = match policy {
            MemoryPolicy::Standard => total_system_bytes / 2,
            MemoryPolicy::Performance => total_system_bytes
                .saturating_sub(Self::PERFORMANCE_RESERVE_BYTES)
                .max(total_system_bytes / 2),
            MemoryPolicy::Yolo => u64::MAX,
        };
        Self {
            policy,
            total_system_bytes,
            unified_memory,
            resident_ceiling_bytes: ceiling,
        }
    }

    pub fn allows(&self, requested_bytes: u64) -> bool {
        requested_bytes <= self.resident_ceiling_bytes
    }
}

/// The devices and worker count the pipeline may use.
#[derive(Debug, Clone)]
pub struct ComputeTopology {
    pub cpu_cores: usize,
    pub default_workers: usize,
    pub memory: MemoryBudget,
    pub accelerators_enabled: bool,
}

impl ComputeTopology {
    pub fn discover(policy: MemoryPolicy, accelerators_enabled: bool) -> Self {
        let total_mem = detect_total_memory_bytes();
        Self::discover_with_memory(total_mem, None, policy, accelerators_enabled)
    }

    /// Discover compute topology with explicit measured host system memory and
    /// optional configured resident ceiling override (honoring R16 Standard,
    /// Performance, and YOLO budgets).
    pub fn discover_with_memory(
        total_mem_bytes: u64,
        ceiling_override: Option<u64>,
        policy: MemoryPolicy,
        accelerators_enabled: bool,
    ) -> Self {
        let cpu_cores = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1)
            .max(1);
        let total_mem = if total_mem_bytes > 0 {
            total_mem_bytes
        } else {
            detect_total_memory_bytes()
        };
        // CPU architecture does not establish the physical backing of an
        // accelerator heap. Callers with measured topology may set this flag
        // from that report; discovery without one must leave it unknown.
        let mut memory = MemoryBudget::compute(total_mem, false, policy);
        if policy != MemoryPolicy::Yolo {
            if let Some(ceiling) = ceiling_override {
                memory.resident_ceiling_bytes = ceiling;
            }
        }
        Self {
            cpu_cores,
            default_workers: cpu_cores,
            memory,
            accelerators_enabled,
        }
    }

    pub fn active_workers(&self, work_items: usize) -> usize {
        if work_items <= 1 || self.cpu_cores <= 1 {
            1
        } else {
            self.default_workers.min(work_items).max(1)
        }
    }

    /// Resolve the worker count for `work_items` independent tasks under the
    /// active resource policy and optional runtime `requested_workers` setting
    /// (`0` = automatic multicore default).
    ///
    /// - Single-item or empty batches use at most 1 worker.
    /// - Automatic (`requested_workers == 0`):
    ///   - `Standard`: half of available CPU cores, minimum 2 whenever more
    ///     than one core is available, bounded by `cpu_cores`.
    ///   - `Performance` / `Yolo`: all available CPU cores.
    /// - Explicit (`requested_workers > 0`):
    ///   - `Standard` / `Performance`: honors the configured worker count up
    ///     to `cpu_cores` to avoid oversubscription.
    ///   - `Yolo`: uncapped (lifts the `cpu_cores` ceiling), bounded only by
    ///     `work_items`.
    pub fn resolve_workers(&self, requested_workers: usize, work_items: usize) -> usize {
        if work_items <= 1 {
            return work_items;
        }
        let cores = self.cpu_cores.max(1);
        let target = if requested_workers == 0 {
            match self.memory.policy {
                MemoryPolicy::Standard => {
                    if cores <= 1 {
                        1
                    } else {
                        (cores / 2).max(2).min(cores)
                    }
                }
                MemoryPolicy::Performance | MemoryPolicy::Yolo => cores,
            }
        } else {
            match self.memory.policy {
                MemoryPolicy::Yolo => requested_workers,
                MemoryPolicy::Standard | MemoryPolicy::Performance => requested_workers.min(cores),
            }
        };
        target.min(work_items).max(1)
    }
}

fn detect_total_memory_bytes() -> u64 {
    #[cfg(windows)]
    {
        if let Some((total, _avail)) = disc_os_ffi::fs::system_memory_bytes() {
            if total > 0 {
                return total;
            }
        }
    }
    #[cfg(target_os = "linux")]
    {
        if let Ok(text) = std::fs::read_to_string("/proc/meminfo") {
            for line in text.lines() {
                if let Some(rest) = line.strip_prefix("MemTotal:") {
                    if let Some(kb_str) = rest.split_whitespace().next() {
                        if let Ok(kb) = kb_str.parse::<u64>() {
                            return kb.saturating_mul(1024);
                        }
                    }
                }
            }
        }
    }
    32u64 * 1024 * 1024 * 1024
}

/// The shared worker pool.
///
/// The pool keeps one OS thread per core apart from the calling thread alive
/// for the life of the process. Submitting a job only wakes the workers, so a
/// picture does not pay for creating a dozen threads at every stage.
struct JobCtx {
    f: &'static (dyn Fn(usize) + Sync),
    next: AtomicUsize,
    tasks: usize,
    /// Maximum number of threads (caller `worker_id = 0` plus pool workers
    /// `1..active_workers`) allowed to execute tasks for this job.
    active_workers: usize,
    /// When there are no more tasks than active threads each thread takes
    /// exactly one task by id, so a delayed thread can never make a fast one
    /// run two slices back to back.
    static_dispatch: bool,
    /// Captures the first task panic payload so workers unwind cleanly without
    /// leaving `remaining > 0` and deadlocking `wait_done()`.
    panic: Mutex<Option<Box<dyn std::any::Any + Send>>>,
    /// Number of distinct OS threads (caller + pool workers) that executed at
    /// least one task in this dispatch.
    participated: AtomicUsize,
}

struct BudgetState {
    active: usize,
    next_ticket: u64,
    waiters: VecDeque<u64>,
}

/// Process-wide CPU worker coordinator shared by `parallel_for`,
/// `parallel_map`, and `parallel_map_scheduled`.
///
/// Default Standard/Performance batches and shared-pool jobs acquire bounded
/// slots from this coordinator in FIFO order so concurrent batches across the
/// process cannot oversubscribe the host CPU cores or starve full-core
/// Performance batches. Explicit user worker overrides reserve their workers
/// immediately without blocking so caller-requested worker counts are
/// preserved while still keeping concurrent default batches coordinated around
/// them. Uncapped YOLO mode bypasses this coordinator completely.
struct ComputeBudget {
    capacity: usize,
    state: Mutex<BudgetState>,
    cv: Condvar,
}

struct BudgetGuard {
    budget: &'static ComputeBudget,
    slots: usize,
}

impl BudgetGuard {
    fn slots(&self) -> usize {
        self.slots
    }
}

impl Drop for BudgetGuard {
    fn drop(&mut self) {
        self.budget.release(self.slots);
    }
}

impl ComputeBudget {
    fn new(capacity: usize) -> Self {
        Self {
            capacity: capacity.max(1),
            state: Mutex::new(BudgetState {
                active: 0,
                next_ticket: 0,
                waiters: VecDeque::new(),
            }),
            cv: Condvar::new(),
        }
    }

    fn acquire_bounded(&'static self, desired: usize) -> BudgetGuard {
        let needed = desired.clamp(1, self.capacity);
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if state.waiters.is_empty() && state.active.saturating_add(needed) <= self.capacity {
            state.active += needed;
            return BudgetGuard {
                budget: self,
                slots: needed,
            };
        }
        let ticket = state.next_ticket;
        state.next_ticket = state.next_ticket.wrapping_add(1);
        state.waiters.push_back(ticket);
        while state.waiters.front().copied() != Some(ticket)
            || state.active.saturating_add(needed) > self.capacity
        {
            state = self.cv.wait(state).unwrap_or_else(|e| e.into_inner());
        }
        state.waiters.pop_front();
        state.active += needed;
        if !state.waiters.is_empty() {
            self.cv.notify_all();
        }
        BudgetGuard {
            budget: self,
            slots: needed,
        }
    }

    fn reserve_override(&'static self, slots: usize) -> BudgetGuard {
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        state.active = state.active.saturating_add(slots);
        BudgetGuard {
            budget: self,
            slots,
        }
    }

    fn release(&self, slots: usize) {
        if slots == 0 {
            return;
        }
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        state.active = state.active.saturating_sub(slots);
        self.cv.notify_all();
    }
}

fn compute_budget() -> &'static ComputeBudget {
    static BUDGET: OnceLock<ComputeBudget> = OnceLock::new();
    BUDGET.get_or_init(|| {
        let cores = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1)
            .max(1);
        ComputeBudget::new(cores)
    })
}

struct FinishGuard<'a>(&'a ThreadPool);

impl Drop for FinishGuard<'_> {
    fn drop(&mut self) {
        self.0.finish();
    }
}

fn record_panic(ctx: &JobCtx, payload: Box<dyn std::any::Any + Send>) {
    let mut slot = ctx.panic.lock().unwrap_or_else(|e| e.into_inner());
    if slot.is_none() {
        *slot = Some(payload);
    }
}

/// How many pause instructions a worker spins before parking. The media
/// pipeline dispatches dozens of short jobs back to back per frame, so
/// keeping workers hot between dispatches avoids the OS wake-up latency that
/// used to dominate every stage.
const SPIN_LIMIT: u32 = 60_000;

struct ThreadPool {
    /// Serialises submissions. Production dispatches from the pipeline
    /// thread only, but tests and any future caller may submit from several
    /// threads; the job slot below is single-occupancy.
    submit_lock: Mutex<()>,
    generation: AtomicU64,
    ctx: AtomicUsize,
    remaining: AtomicUsize,
    sleep_lock: Mutex<()>,
    sleep_cv: Condvar,
    done_lock: Mutex<()>,
    done_cv: Condvar,
    sleepers: AtomicUsize,
    done_waiting: AtomicUsize,
    workers: usize,
}

impl ThreadPool {
    fn empty(workers: usize) -> Arc<Self> {
        Arc::new(Self {
            submit_lock: Mutex::new(()),
            generation: AtomicU64::new(0),
            ctx: AtomicUsize::new(0),
            remaining: AtomicUsize::new(0),
            sleep_lock: Mutex::new(()),
            sleep_cv: Condvar::new(),
            done_lock: Mutex::new(()),
            done_cv: Condvar::new(),
            sleepers: AtomicUsize::new(0),
            done_waiting: AtomicUsize::new(0),
            workers,
        })
    }

    fn new(workers: usize) -> Arc<Self> {
        let pool = Self::empty(workers);
        for index in 0..workers {
            let worker_pool = Arc::clone(&pool);
            std::thread::Builder::new()
                .name("disc-worker".to_string())
                .spawn(move || worker_loop(worker_pool, index + 1))
                .expect("worker thread");
        }
        pool
    }

    #[inline]
    fn finish(&self) {
        if self.remaining.fetch_sub(1, Ordering::AcqRel) == 1
            && self.done_waiting.load(Ordering::SeqCst) > 0
        {
            let _guard = self.done_lock.lock().expect("done lock");
            self.done_cv.notify_all();
        }
    }

    fn wait_done(&self) {
        let start = Instant::now();
        let mut spins = 0u32;
        while self.remaining.load(Ordering::Acquire) != 0 {
            if spins & 0x3FF == 0 && start.elapsed() >= std::time::Duration::from_micros(120) {
                let guard = self.done_lock.lock().expect("done lock");
                if self.remaining.load(Ordering::SeqCst) == 0 {
                    break;
                }
                self.done_waiting.fetch_add(1, Ordering::SeqCst);
                if self.remaining.load(Ordering::SeqCst) != 0 {
                    let _ = self
                        .done_cv
                        .wait_timeout(guard, std::time::Duration::from_micros(1000))
                        .expect("done wait");
                }
                self.done_waiting.fetch_sub(1, Ordering::SeqCst);
                spins = 0;
                continue;
            }
            std::hint::spin_loop();
            spins = spins.wrapping_add(1);
        }
    }

    fn run_locked<F: Fn(usize) + Sync>(
        &self,
        tasks: usize,
        active_workers: usize,
        f: F,
    ) -> (Option<Box<dyn std::any::Any + Send>>, usize) {
        let active_workers = active_workers.clamp(1, self.workers + 1);
        let static_dispatch = tasks <= active_workers;
        let ctx = JobCtx {
            f: unsafe {
                std::mem::transmute::<&(dyn Fn(usize) + Sync), &'static (dyn Fn(usize) + Sync)>(&f)
            },
            next: AtomicUsize::new(0),
            tasks,
            active_workers,
            static_dispatch,
            panic: Mutex::new(None),
            participated: AtomicUsize::new(0),
        };
        self.ctx
            .store((&ctx as *const JobCtx) as usize, Ordering::Release);
        self.remaining.store(self.workers + 1, Ordering::Release);
        let next_generation = self.generation.load(Ordering::Relaxed).wrapping_add(1);
        self.generation.store(next_generation, Ordering::SeqCst);
        if self.sleepers.load(Ordering::SeqCst) > 0 {
            let _guard = self.sleep_lock.lock().unwrap_or_else(|e| e.into_inner());
            self.sleep_cv.notify_all();
        }
        {
            let _finish_guard = FinishGuard(self);
            let _nested = NestedJobGuard::enter();
            let run_result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                if static_dispatch {
                    ctx.participated.fetch_add(1, Ordering::Relaxed);
                    f(0);
                } else {
                    let mut ran_any = false;
                    loop {
                        let index = ctx.next.fetch_add(1, Ordering::Relaxed);
                        if index >= tasks {
                            break;
                        }
                        if !ran_any {
                            ran_any = true;
                            ctx.participated.fetch_add(1, Ordering::Relaxed);
                        }
                        f(index);
                    }
                }
            }));
            if let Err(payload) = run_result {
                record_panic(&ctx, payload);
            }
        }
        self.wait_done();
        let panic_payload = ctx.panic.lock().unwrap_or_else(|e| e.into_inner()).take();
        let participated = ctx.participated.load(Ordering::Acquire).max(1);
        (panic_payload, participated)
    }

    fn run<F: Fn(usize) + Sync>(&self, tasks: usize, f: F) {
        let _ = self.run_measured(tasks, f);
    }

    fn run_measured<F: Fn(usize) + Sync>(&self, tasks: usize, f: F) -> usize {
        if tasks == 0 {
            return 0;
        }
        if NESTED_JOB.with(|nested| nested.get()) {
            for index in 0..tasks {
                f(index);
            }
            return 1;
        }
        if self.workers == 0 || tasks == 1 {
            let _budget_guard = compute_budget().acquire_bounded(1);
            let _nested = NestedJobGuard::enter();
            for index in 0..tasks {
                f(index);
            }
            return 1;
        }
        let desired = tasks.min(self.workers + 1);
        let budget_guard = compute_budget().acquire_bounded(desired);
        let active_workers = budget_guard.slots();
        let (panic_payload, participated) = if active_workers <= 1 {
            let _nested = NestedJobGuard::enter();
            let payload = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                for index in 0..tasks {
                    f(index);
                }
            }))
            .err();
            (payload, 1)
        } else {
            let submit = self.submit_lock.lock().unwrap_or_else(|e| e.into_inner());
            let outcome = self.run_locked(tasks, active_workers, f);
            drop(submit);
            outcome
        };
        drop(budget_guard);
        if let Some(payload) = panic_payload {
            std::panic::resume_unwind(payload);
        }
        participated
    }

    /// Submit a job to the shared pool only if it is immediately available,
    /// without blocking on `submit_lock`. Callers that already coordinated via
    /// `compute_budget()` (or uncapped YOLO callers) use this to reuse warm
    /// pool threads when idle and fall back to scoped workers when busy.
    fn try_run<F: Fn(usize) + Sync>(&self, tasks: usize, active_workers: usize, f: &F) -> bool {
        if self.workers == 0 || tasks == 0 || active_workers <= 1 {
            return false;
        }
        let submit = match self.submit_lock.try_lock() {
            Ok(guard) => guard,
            Err(TryLockError::Poisoned(err)) => err.into_inner(),
            Err(TryLockError::WouldBlock) => return false,
        };
        let (panic_payload, _) = self.run_locked(tasks, active_workers, |idx| f(idx));
        drop(submit);
        if let Some(payload) = panic_payload {
            std::panic::resume_unwind(payload);
        }
        true
    }
}

fn worker_loop(pool: Arc<ThreadPool>, worker_id: usize) {
    const HOT_SPIN: std::time::Duration = std::time::Duration::from_micros(120);
    let mut seen_generation = 0u64;
    loop {
        let mut generation = pool.generation.load(Ordering::Acquire);
        if generation == seen_generation {
            let start = Instant::now();
            let mut spins = 0u32;
            while generation == seen_generation {
                if spins & 0x3FF == 0 && start.elapsed() >= HOT_SPIN {
                    let mut guard = pool.sleep_lock.lock().unwrap_or_else(|e| e.into_inner());
                    generation = pool.generation.load(Ordering::SeqCst);
                    if generation == seen_generation {
                        pool.sleepers.fetch_add(1, Ordering::SeqCst);
                        if pool.generation.load(Ordering::SeqCst) == seen_generation {
                            guard = pool
                                .sleep_cv
                                .wait(guard)
                                .unwrap_or_else(|e| e.into_inner());
                        }
                        pool.sleepers.fetch_sub(1, Ordering::SeqCst);
                        generation = pool.generation.load(Ordering::Acquire);
                    }
                    spins = 0;
                    continue;
                }
                std::hint::spin_loop();
                spins = spins.wrapping_add(1);
                generation = pool.generation.load(Ordering::Acquire);
            }
        }
        seen_generation = generation;
        let ctx_ptr = pool.ctx.load(Ordering::Acquire);
        // A conversion owns a finite pool. Its owner publishes an empty
        // generation after the last completed barrier and joins the threads.
        if ctx_ptr == 0 {
            return;
        }
        let ctx = unsafe { &*(ctx_ptr as *const JobCtx) };
        let _finish_guard = FinishGuard(&pool);
        let _nested = NestedJobGuard::enter();
        let run_result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            if worker_id < ctx.active_workers {
                if ctx.static_dispatch {
                    if worker_id < ctx.tasks {
                        ctx.participated.fetch_add(1, Ordering::Relaxed);
                        (ctx.f)(worker_id);
                    }
                } else {
                    let mut ran_any = false;
                    loop {
                        let index = ctx.next.fetch_add(1, Ordering::Relaxed);
                        if index >= ctx.tasks {
                            break;
                        }
                        if !ran_any {
                            ran_any = true;
                            ctx.participated.fetch_add(1, Ordering::Relaxed);
                        }
                        (ctx.f)(index);
                    }
                }
            }
        }));
        if let Err(payload) = run_result {
            record_panic(ctx, payload);
        }
    }
}

fn standard_pool() -> &'static ThreadPool {
    static POOL: OnceLock<Arc<ThreadPool>> = OnceLock::new();
    POOL.get_or_init(|| {
        let cores = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1)
            .max(1);
        // In Standard and Performance modes, the calling thread joins every
        // job and the pipeline keeps one producer thread decoding the next
        // picture, so on 3+ core hosts we reserve one slot to avoid barrier
        // stalls while guaranteeing at least 2 participating threads on every
        // multicore host (R4).
        let background_workers = match cores {
            0 | 1 => 0,
            2 => 1,
            n => n - 2,
        };
        ThreadPool::new(background_workers)
    })
}

fn yolo_pool() -> &'static ThreadPool {
    static YOLO_POOL: OnceLock<Arc<ThreadPool>> = OnceLock::new();
    YOLO_POOL.get_or_init(|| {
        let cores = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1)
            .max(1);
        // R16 YOLO mode lifts software thread throttling so the calling thread
        // plus `cores - 1` background workers saturate all available CPU cores.
        let bg_workers = cores.saturating_sub(1);
        ThreadPool::new(bg_workers)
    })
}

fn active_pool() -> &'static ThreadPool {
    if disc_library::memory_budget::local_config().is_some() {
        if disc_library::memory_budget::shared_mode().is_yolo() {
            yolo_pool()
        } else {
            standard_pool()
        }
    } else if disc_os_ffi::compute::is_yolo_compute_mode()
        || disc_library::memory_budget::shared_mode().is_yolo()
    {
        yolo_pool()
    } else {
        standard_pool()
    }
}

/// Total number of worker threads participating in a top-level [`parallel_for`]
/// dispatch (the calling thread plus the background pool workers). In YOLO
/// mode this spans all available CPU cores.
pub fn pool_workers() -> usize {
    active_pool().workers + 1
}

/// A raw pointer that can be shared with pool workers when each worker
/// writes a disjoint region.
#[derive(Clone, Copy)]
pub struct SyncPtr<T>(pub *mut T);
unsafe impl<T> Send for SyncPtr<T> {}
unsafe impl<T> Sync for SyncPtr<T> {}

impl<T> SyncPtr<T> {
    /// Offset the pointer. A method call keeps closures capturing the whole
    /// wrapper, which is `Sync`, instead of the bare raw pointer field.
    #[inline]
    pub unsafe fn offset(&self, count: usize) -> *mut T {
        self.0.add(count)
    }
}

/// Reuse the media worker implementation without occupying the shared pool
/// or creating threads on every block, frame, and transform. A failed spawn
/// tears down the partial pool before the caller takes over the work.
struct ConversionPool {
    pool: Arc<ThreadPool>,
    threads: Vec<std::thread::JoinHandle<()>>,
}

impl ConversionPool {
    fn start(workers: usize) -> Option<Self> {
        let mut threads = Vec::new();
        threads.try_reserve_exact(workers).ok()?;
        let mut group = Self {
            pool: ThreadPool::empty(workers),
            threads,
        };
        group.threads.try_reserve_exact(workers).ok()?;
        for lane in 1..=workers {
            let pool = group.pool.clone();
            let thread = std::thread::Builder::new()
                .name("conversion".into())
                .spawn(move || worker_loop(pool, lane))
                .ok()?;
            group.threads.push(thread);
        }
        Some(group)
    }
}

impl Drop for ConversionPool {
    fn drop(&mut self) {
        {
            let _guard = self.pool.sleep_lock.lock().unwrap_or_else(|e| e.into_inner());
            self.pool.ctx.store(0, Ordering::Release);
            self.pool.generation.fetch_add(1, Ordering::SeqCst);
            self.pool.sleep_cv.notify_all();
        }
        for thread in self.threads.drain(..) {
            let _ = thread.join();
        }
    }
}

/// A conversion can schedule the same logical work (including exactly the
/// same codec slice boundaries) with fewer active CPUs. The scope belongs to
/// the calling job. Capture, disc and unrelated threads keep their own pool.
#[derive(Clone)]
pub struct ConversionSchedule {
    pub workers: usize,
    pub io_bytes: usize,
    pub device_slots: usize,
    pub device_start: usize,
    pub memory_bytes: u64,
    pub tile_devices: Arc<OnceLock<Vec<String>>>,
    pool: Arc<OnceLock<Option<ConversionPool>>>,
    participants: Arc<AtomicUsize>,
    largest_transfer: Arc<AtomicUsize>,
}

thread_local! {
    static CONVERSION: std::cell::RefCell<Option<ConversionSchedule>> = const { std::cell::RefCell::new(None) };
}

impl ConversionSchedule {
    pub fn new(workers: usize, io_bytes: usize) -> Self {
        Self {
            workers: workers.max(1),
            io_bytes: io_bytes.max(1),
            device_slots: workers.max(1),
            device_start: 0,
            memory_bytes: u64::MAX,
            tile_devices: Arc::default(),
            pool: Arc::default(),
            participants: Arc::default(),
            largest_transfer: Arc::default(),
        }
    }

    pub fn current() -> Option<Self> {
        CONVERSION.with_borrow(Clone::clone)
    }

    pub fn run<T>(&self, work: impl FnOnce() -> T) -> T {
        struct Reset(Option<ConversionSchedule>);
        impl Drop for Reset {
            fn drop(&mut self) {
                CONVERSION.set(self.0.take());
            }
        }
        let _reset = Reset(CONVERSION.replace(Some(self.clone())));
        work()
    }

    /// An explicit worker request must be satisfiable before starting a render.
    /// Automatic jobs can still use the dispatcher's ordinary CPU fallback.
    pub fn prepare_workers(&self) -> Result<(), String> {
        if self.workers > 1 && self.pool.get_or_init(|| ConversionPool::start(self.workers - 1)).is_none() {
            return Err(format!("Could not start the requested pool of {} workers", self.workers));
        }
        Ok(())
    }

    pub fn observed_workers(&self) -> usize {
        self.participants.load(Ordering::Relaxed)
    }

    /// True once this schedule has initialized its worker pool.
    pub fn has_started_pool(&self) -> bool {
        self.pool.get().is_some_and(Option::is_some)
    }

    /// Number of background worker threads currently owned by this schedule.
    pub fn started_pool_threads(&self) -> usize {
        self.pool
            .get()
            .and_then(Option::as_ref)
            .map_or(0, |group| group.threads.len())
    }

    /// Record worker participation measured on a scoped task-sized schedule.
    pub fn record_participants(&self, participated: usize) {
        self.participants.fetch_max(participated, Ordering::Relaxed);
    }

    /// Jobs that require the requested pool size can report a resource
    /// failure instead of silently running the entire job on one thread.
    pub(crate) fn require_workers(&self) -> Result<(), String> {
        if self.workers > 1
            && self.pool.get_or_init(|| ConversionPool::start(self.workers - 1)).is_none()
        {
            return Err(format!("Could not start {} processing workers", self.workers));
        }
        Ok(())
    }

    pub fn observed_transfer(&self) -> usize {
        self.largest_transfer.load(Ordering::Relaxed)
    }

    pub fn record_transfer(&self, bytes: usize) {
        self.largest_transfer.fetch_max(bytes, Ordering::Relaxed);
    }

    /// Partition only the compatible devices already selected by the model
    /// backend. A single explicitly selected device stays pinned.
    pub fn assign_devices<T>(&self, devices: &mut Vec<T>) {
        if devices.len() > 1 {
            let offset = self.device_start % devices.len();
            devices.rotate_left(offset);
            devices.truncate(self.device_slots);
        }
    }

    pub fn tile_device(&self, stripe: usize) -> Option<String> {
        let devices = self.tile_devices.get()?;
        (!devices.is_empty()).then(|| devices[stripe % devices.len()].clone())
    }

    /// Run one window, collecting each result at its logical index.
    pub fn ordered<T: Send + Sync>(&self, tasks: usize, f: impl Fn(usize) -> T + Sync) -> Vec<T> {
        self.ordered_measured(tasks, f).0
    }

    /// Run one window, collecting each result at its logical index and
    /// returning the measured number of OS threads that executed work.
    pub fn ordered_measured<T: Send + Sync>(
        &self,
        tasks: usize,
        f: impl Fn(usize) -> T + Sync,
    ) -> (Vec<T>, usize) {
        if tasks == 0 {
            return (Vec::new(), 0);
        }
        let slots: Vec<OnceLock<T>> = (0..tasks).map(|_| OnceLock::new()).collect();
        let work = |i: usize| {
            slots[i].get_or_init(|| f(i));
        };
        let participated = if NESTED_JOB.with(Cell::get) {
            (0..tasks).for_each(work);
            1
        } else {
            self.dispatch(tasks, work)
        };
        let values = slots
            .into_iter()
            .map(|slot| slot.into_inner().expect("completed stripe"))
            .collect();
        (values, participated)
    }

    fn dispatch(&self, tasks: usize, f: impl Fn(usize) + Sync) -> usize {
        let width = self.workers.min(tasks);
        if width == 0 {
            return 0;
        }
        if width == 1 {
            let _nested = NestedJobGuard::enter();
            (0..tasks).for_each(f);
            self.participants.fetch_max(1, Ordering::Relaxed);
            return 1;
        }
        let group = self
            .pool
            .get_or_init(|| ConversionPool::start(self.workers - 1));
        if let Some(group) = group {
            let submit = group
                .pool
                .submit_lock
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            let (panic_payload, participated) = group.pool.run_locked(width, width, |lane| {
                self.run(|| {
                    for index in (lane..tasks).step_by(width) {
                        f(index);
                    }
                })
            });
            drop(submit);
            if let Some(payload) = panic_payload {
                std::panic::resume_unwind(payload);
            }
            self.participants.fetch_max(participated, Ordering::Relaxed);
            participated
        } else {
            let _nested = NestedJobGuard::enter();
            (0..tasks).for_each(f);
            self.participants.fetch_max(1, Ordering::Relaxed);
            1
        }
    }
}

/// Maximum number of threads that will participate in a `parallel_for`
/// dispatch from the current thread (1 when nested or single-core).
pub fn active_pool_threads(tasks: usize) -> usize {
    if tasks == 0 {
        return 0;
    }
    if tasks == 1 || NESTED_JOB.with(|nested| nested.get()) {
        return 1;
    }
    if let Some(schedule) = ConversionSchedule::current() {
        return tasks.min(schedule.workers.max(1));
    }
    let p = active_pool();
    if p.workers == 0 {
        1
    } else {
        tasks.min(p.workers + 1)
    }
}

/// Run `tasks` independent indexed jobs across the worker pool.
pub fn parallel_for<F: Fn(usize) + Sync>(tasks: usize, f: F) {
    let _ = parallel_for_measured(tasks, f);
}

/// Run `tasks` independent indexed jobs across the worker pool and return the
/// measured number of distinct OS threads that executed at least one task.
pub fn parallel_for_measured<F: Fn(usize) + Sync>(tasks: usize, f: F) -> usize {
    if tasks == 0 {
        return 0;
    }
    if NESTED_JOB.with(Cell::get) {
        (0..tasks).for_each(f);
        return 1;
    }
    if let Some(schedule) = ConversionSchedule::current() {
        return schedule.dispatch(tasks, f);
    }
    active_pool().run_measured(tasks, f)
}

/// Bounded multicore parallel map preserving deterministic output order.
pub fn parallel_map<T, R, F>(
    topology: &ComputeTopology,
    operation: &str,
    items: &[T],
    f: F,
) -> (Vec<R>, ExecReceipt)
where
    T: Sync,
    R: Send,
    F: Fn(&T) -> R + Sync,
{
    let start = Instant::now();
    let workers = topology.active_workers(items.len());
    let (results, actual_threads) = if items.is_empty() {
        (Vec::new(), 0)
    } else if workers <= 1 || items.len() <= 1 {
        let _budget_guard = if !NESTED_JOB.with(|nested| nested.get())
            && topology.memory.policy != MemoryPolicy::Yolo
        {
            Some(compute_budget().acquire_bounded(1))
        } else {
            None
        };
        let _nested = NestedJobGuard::enter();
        (items.iter().map(&f).collect(), 1)
    } else {
        struct ResultCell<T>(UnsafeCell<Vec<T>>);
        unsafe impl<T> Sync for ResultCell<T> {}
        impl<T> ResultCell<T> {
            fn new() -> Self {
                Self(UnsafeCell::new(Vec::new()))
            }
            unsafe fn set(&self, value: Vec<T>) {
                *self.0.get() = value;
            }
            fn take(self) -> Vec<T> {
                self.0.into_inner()
            }
        }
        let cells: Vec<ResultCell<R>> = (0..workers).map(|_| ResultCell::new()).collect();
        let chunk_size = items.len().div_ceil(workers);
        let used = parallel_for_measured(workers, |worker| {
            let offset = worker * chunk_size;
            let values = if offset < items.len() {
                let end = (offset + chunk_size).min(items.len());
                items[offset..end].iter().map(&f).collect::<Vec<R>>()
            } else {
                Vec::new()
            };
            unsafe {
                cells[worker].set(values);
            }
        });
        let mut out = Vec::with_capacity(items.len());
        for cell in cells {
            out.extend(cell.take());
        }
        (out, used)
    };
    let receipt = ExecReceipt {
        operation: operation.to_string(),
        device_id: "cpu:0".to_string(),
        engine: if actual_threads > 1 {
            "cpu-multicore".to_string()
        } else {
            "cpu-single".to_string()
        },
        threads: actual_threads.max(1),
        bytes_processed: (std::mem::size_of_val(items)) as u64,
        host_device_transfers: 0,
        fallback_used: !topology.accelerators_enabled,
        fallback_reason: if topology.accelerators_enabled {
            None
        } else {
            Some("accelerators disabled by policy".to_string())
        },
        elapsed_us: start.elapsed().as_micros() as u64,
    };
    (results, receipt)
}

/// Multicore parallel map with runtime-configurable workers, dynamic
/// work-stealing dispatch, deterministic input-order result assembly,
/// and uncapped YOLO concurrency.
pub fn parallel_map_scheduled<T, R, F>(
    topology: &ComputeTopology,
    operation: &str,
    requested_workers: usize,
    items: &[T],
    f: F,
) -> (Vec<R>, ExecReceipt)
where
    T: Sync,
    R: Send,
    F: Fn(&T) -> R + Sync,
{
    let workers = topology.resolve_workers(requested_workers, items.len());
    parallel_map_workers(topology, operation, workers, requested_workers != 0, items, f)
}

/// Execute a batch with a caller-resolved memory and worker budget. Explicit
/// counts reserve their slots even when they exceed the detected CPU count.
pub fn parallel_map_workers<T, R, F>(
    topology: &ComputeTopology,
    operation: &str,
    workers: usize,
    explicit: bool,
    items: &[T],
    f: F,
) -> (Vec<R>, ExecReceipt)
where
    T: Sync,
    R: Send,
    F: Fn(&T) -> R + Sync,
{
    let start = Instant::now();
    if items.is_empty() {
        return (
            Vec::new(),
            ExecReceipt {
                operation: operation.to_string(),
                device_id: "cpu:0".to_string(),
                engine: "cpu-multicore".to_string(),
                threads: 0,
                bytes_processed: 0,
                host_device_transfers: 0,
                fallback_used: !topology.accelerators_enabled,
                fallback_reason: if topology.accelerators_enabled {
                    None
                } else {
                    Some("accelerators disabled by policy".to_string())
                },
                elapsed_us: start.elapsed().as_micros() as u64,
            },
        );
    }
    let nested = NESTED_JOB.with(|flag| flag.get());
    let target_workers = if nested {
        1
    } else {
        workers.min(items.len()).max(1)
    };
    let (results, actual_workers) = if nested {
        (items.iter().map(&f).collect(), 1)
    } else {
        // Coordinate all non-YOLO batches (including single-worker and
        // single-item batches) across the process via the shared compute
        // budget so concurrent batches and shared-pool stages never
        // oversubscribe the host CPU cores. Explicit user worker overrides
        // preserve their requested concurrency while accounting for their
        // active workers; YOLO mode remains completely uncapped.
        let (_budget_guard, active_workers) = match (topology.memory.policy, explicit) {
            (MemoryPolicy::Yolo, _) => (None, target_workers),
            (_, false) => {
                let guard = compute_budget().acquire_bounded(target_workers);
                let slots = guard.slots();
                (Some(guard), slots)
            }
            (_, _) => {
                let guard = compute_budget().reserve_override(target_workers);
                (Some(guard), target_workers)
            }
        };

        if active_workers <= 1 || items.len() <= 1 {
            let _nested = NestedJobGuard::enter();
            (items.iter().map(&f).collect(), 1)
        } else {
            struct Slot<T>(UnsafeCell<Option<T>>);
            unsafe impl<T: Send> Sync for Slot<T> {}
            impl<T> Slot<T> {
                fn new() -> Self {
                    Self(UnsafeCell::new(None))
                }
                unsafe fn write(&self, value: T) {
                    *self.0.get() = Some(value);
                }
                fn into_inner(self) -> Option<T> {
                    self.0.into_inner()
                }
            }

            let slots: Vec<Slot<R>> = (0..items.len()).map(|_| Slot::new()).collect();
            let next = AtomicUsize::new(0);
            let drain = || {
                loop {
                    if next.load(Ordering::Relaxed) >= items.len() {
                        break;
                    }
                    let idx = next.fetch_add(1, Ordering::Relaxed);
                    if idx >= items.len() {
                        break;
                    }
                    let value = f(&items[idx]);
                    // Safety: `AtomicUsize::fetch_add` hands each `idx < items.len()`
                    // to at most one worker, so every slot is written exclusively once.
                    unsafe {
                        slots[idx].write(value);
                    }
                }
            };

            let shared_pool = if topology.memory.policy == MemoryPolicy::Yolo {
                yolo_pool()
            } else {
                standard_pool()
            };
            let pool_capacity = shared_pool.workers + 1;
            let drain_task = |_| drain();
            let launched_workers = if active_workers <= pool_capacity
                && shared_pool.try_run(active_workers, active_workers, &drain_task)
            {
                active_workers
            } else {
                let mut spawned = 0usize;
                std::thread::scope(|scope| {
                    let drain_ref = &drain;
                    let mut handles = Vec::with_capacity(active_workers.saturating_sub(1));
                    for _ in 1..active_workers {
                        match std::thread::Builder::new()
                            .name("disc-compute-worker".to_string())
                            .spawn_scoped(scope, move || {
                                let _nested = NestedJobGuard::enter();
                                drain_ref();
                            }) {
                            Ok(handle) => handles.push(handle),
                            Err(_) => break,
                        }
                    }
                    spawned = handles.len();
                    let _nested = NestedJobGuard::enter();
                    drain_ref();
                    for handle in handles {
                        if let Err(payload) = handle.join() {
                            std::panic::resume_unwind(payload);
                        }
                    }
                });
                spawned + 1
            };

            let out = slots
                .into_iter()
                .map(|slot| slot.into_inner().expect("scheduled item result"))
                .collect();
            (out, launched_workers)
        }
    };
    let receipt = ExecReceipt {
        operation: operation.to_string(),
        device_id: "cpu:0".to_string(),
        engine: "cpu-multicore".to_string(),
        threads: actual_workers,
        bytes_processed: (std::mem::size_of_val(items)) as u64,
        host_device_transfers: 0,
        fallback_used: !topology.accelerators_enabled,
        fallback_reason: if topology.accelerators_enabled {
            None
        } else {
            Some("accelerators disabled by policy".to_string())
        },
        elapsed_us: start.elapsed().as_micros() as u64,
    };
    (results, receipt)
}

/// Measured R16 memory-admission outcome for a scheduled batch.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MemoryAdmissionReceipt {
    pub policy: MemoryPolicy,
    pub resident_ceiling_bytes: u64,
    pub per_worker_bytes: u64,
    pub retained_bytes: u64,
    pub admitted_bytes: u64,
    pub workers_admitted: usize,
    pub explicit_workers: bool,
}

/// Multicore parallel map with explicit R16 resident-memory admission.
///
/// - In `Standard` and `Performance` modes, checks both `topology.memory.resident_ceiling_bytes`
///   and the live shared `memory_budget` ledger before dispatching any worker.
///   - Automatic worker counts (`requested_workers == 0`) start from the policy default
///     and smoothly scale down to fit available resident-memory headroom; if even one worker
///     plus `retained_bytes` exceeds the ceiling, returns a scoped `Err` before spawning work.
///   - Explicit user-requested worker counts (`requested_workers > 0`) are honored without
///     clamping to `cpu_cores`; if the requested workers' memory working set exceeds the active
///     non-YOLO ceiling, returns a scoped `Err` rather than silently clamping or oversubscribing.
/// - In `Yolo` mode, lifts all software memory and worker caps, honors explicit worker counts,
///   and uses all available CPU cores when `requested_workers == 0`.
pub fn parallel_map_admitted<T, R, F>(
    topology: &ComputeTopology,
    operation: &str,
    requested_workers: usize,
    per_worker_bytes: u64,
    retained_bytes: u64,
    items: &[T],
    f: F,
) -> Result<(Vec<R>, ExecReceipt, MemoryAdmissionReceipt), String>
where
    T: Sync,
    R: Send,
    F: Fn(&T) -> R + Sync,
{
    let explicit = requested_workers != 0;
    let per_worker = per_worker_bytes.max(1);
    let policy = topology.memory.policy;
    let is_yolo = policy == MemoryPolicy::Yolo
        || disc_library::memory_budget::effective_config().mode.is_yolo();

    if items.is_empty() {
        let (out, receipt) = parallel_map_workers(topology, operation, 0, explicit, items, f);
        return Ok((
            out,
            receipt,
            MemoryAdmissionReceipt {
                policy,
                resident_ceiling_bytes: if is_yolo {
                    u64::MAX
                } else {
                    topology.memory.resident_ceiling_bytes
                },
                per_worker_bytes: per_worker,
                retained_bytes,
                admitted_bytes: retained_bytes,
                workers_admitted: 0,
                explicit_workers: explicit,
            },
        ));
    }

    let desired_workers = if explicit {
        requested_workers.min(items.len()).max(1)
    } else {
        topology.resolve_workers(0, items.len()).max(1)
    };

    let (admitted_workers, admitted_bytes, _retained_lease, _worker_lease, ceiling) = if is_yolo {
        let needed = retained_bytes.saturating_add(per_worker.saturating_mul(desired_workers as u64));
        let lease = disc_library::memory_budget::record_host_memory(needed);
        (
            desired_workers,
            needed,
            lease,
            disc_library::memory_budget::HostMemoryLease::empty(),
            u64::MAX,
        )
    } else {
        let topology_ceiling = topology.memory.resident_ceiling_bytes;
        let min_workers = if explicit { desired_workers } else { 1 };
        let min_total = retained_bytes
            .checked_add(
                per_worker
                    .checked_mul(min_workers as u64)
                    .ok_or_else(|| format!("{operation}: working-set memory estimate overflows u64"))?,
            )
            .ok_or_else(|| format!("{operation}: total memory estimate overflows u64"))?;
        if min_total > topology_ceiling {
            return Err(format!(
                "{operation}: requires {min_total} bytes ({min_workers} worker(s) x {per_worker} bytes + {retained_bytes} retained bytes), exceeding resident memory ceiling of {topology_ceiling} bytes in {} mode",
                match policy {
                    MemoryPolicy::Standard => "standard",
                    MemoryPolicy::Performance => "performance",
                    MemoryPolicy::Yolo => "yolo",
                }
            ));
        }

        // First cap desired workers against topology_ceiling, then reserve atomically
        // against the process-wide R16 memory ledger.
        let topo_max_workers = if explicit {
            desired_workers
        } else {
            let avail_for_workers = topology_ceiling.saturating_sub(retained_bytes);
            let fit = (avail_for_workers / per_worker) as usize;
            fit.clamp(1, desired_workers)
        };

        let retained_lease = disc_library::memory_budget::reserve_host_memory(retained_bytes, 0)
            .map_err(|error| format!("{operation}: {error}"))?;
        let preferred_worker_bytes = per_worker
            .checked_mul(topo_max_workers as u64)
            .ok_or_else(|| format!("{operation}: worker memory estimate overflows u64"))?;
        let min_worker_bytes = per_worker
            .checked_mul(min_workers as u64)
            .ok_or_else(|| format!("{operation}: minimum worker memory estimate overflows u64"))?;
        let (worker_lease, granted_worker_bytes) =
            disc_library::memory_budget::reserve_host_chunk(
                preferred_worker_bytes,
                min_worker_bytes,
                per_worker,
                0,
            )
            .map_err(|error| format!("{operation}: {error}"))?;

        let admitted_workers = ((granted_worker_bytes / per_worker) as usize)
            .clamp(min_workers, topo_max_workers);
        let admitted_bytes = retained_bytes.saturating_add(granted_worker_bytes);
        (
            admitted_workers,
            admitted_bytes,
            retained_lease,
            worker_lease,
            topology_ceiling,
        )
    };

    let (results, receipt) =
        parallel_map_workers(topology, operation, admitted_workers, explicit, items, f);

    let admission = MemoryAdmissionReceipt {
        policy,
        resident_ceiling_bytes: ceiling,
        per_worker_bytes: per_worker,
        retained_bytes,
        admitted_bytes,
        workers_admitted: admitted_workers,
        explicit_workers: explicit,
    };
    Ok((results, receipt, admission))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicUsize;

    #[test]
    fn discovery_does_not_infer_shared_backing_from_cpu_architecture() {
        let topology = ComputeTopology::discover_with_memory(
            32 << 30,
            Some(12 << 30),
            MemoryPolicy::Performance,
            true,
        );
        assert!(!topology.memory.unified_memory);
        assert_eq!(topology.memory.total_system_bytes, 32 << 30);
        assert_eq!(topology.memory.resident_ceiling_bytes, 12 << 30);
    }

    #[test]
    fn parallel_for_recovers_after_task_panic() {
        let caught = std::panic::catch_unwind(|| {
            parallel_for(8, |index| {
                if index == 3 {
                    panic!("simulated worker panic");
                }
            });
        });
        assert!(caught.is_err(), "panic from worker must propagate to caller");

        // Subsequent jobs on the same shared pool must still complete cleanly
        // without deadlocking.
        let sum = AtomicUsize::new(0);
        parallel_for(16, |index| {
            sum.fetch_add(index + 1, Ordering::Relaxed);
        });
        assert_eq!(sum.load(Ordering::Relaxed), (16 * 17) / 2);
    }

    #[test]
    fn nested_parallel_jobs_run_inline_without_deadlock() {
        // A job submitted from inside another job must not re-enter the pool's
        // single job slot: the outer barrier holds `submit_lock` while it waits
        // for the worker that would submit the inner job, so the inner job runs
        // inline instead. The tracks x channels audio operations rely on this.
        let outer = AtomicUsize::new(0);
        let inner = AtomicUsize::new(0);
        parallel_for(3, |track| {
            outer.fetch_add(1, Ordering::Relaxed);
            parallel_for(2, |channel| {
                inner.fetch_add(track * 2 + channel + 1, Ordering::Relaxed);
            });
        });
        assert_eq!(outer.load(Ordering::Relaxed), 3);
        assert_eq!(inner.load(Ordering::Relaxed), (1 + 2) + (3 + 4) + (5 + 6));
    }

    #[test]
    fn resolve_workers_honors_standard_performance_and_uncapped_yolo() {
        let mk = |cores: usize, policy: MemoryPolicy| ComputeTopology {
            cpu_cores: cores,
            default_workers: cores,
            memory: MemoryBudget::compute(32 << 30, false, policy),
            accelerators_enabled: true,
        };
        assert_eq!(mk(1, MemoryPolicy::Standard).resolve_workers(0, 8), 1);
        assert_eq!(mk(2, MemoryPolicy::Standard).resolve_workers(0, 8), 2);
        assert_eq!(mk(8, MemoryPolicy::Standard).resolve_workers(0, 8), 4);
        assert_eq!(mk(8, MemoryPolicy::Performance).resolve_workers(0, 8), 8);
        assert_eq!(mk(8, MemoryPolicy::Yolo).resolve_workers(0, 8), 8);
        assert_eq!(mk(8, MemoryPolicy::Standard).resolve_workers(1, 8), 1);
        assert_eq!(mk(8, MemoryPolicy::Standard).resolve_workers(16, 16), 8);
        assert_eq!(mk(8, MemoryPolicy::Performance).resolve_workers(16, 16), 8);
        assert_eq!(mk(8, MemoryPolicy::Yolo).resolve_workers(16, 16), 16);
        assert_eq!(mk(8, MemoryPolicy::Yolo).resolve_workers(16, 10), 10);
        assert_eq!(mk(8, MemoryPolicy::Yolo).resolve_workers(16, 1), 1);
        assert_eq!(mk(8, MemoryPolicy::Yolo).resolve_workers(16, 0), 0);
    }

    #[test]
    fn target_quality_explicit_workers_outnumber_automatic_slots() {
        for policy in [MemoryPolicy::Standard, MemoryPolicy::Performance, MemoryPolicy::Yolo] {
            let topo = ComputeTopology {
                cpu_cores: 1, default_workers: 1,
                memory: MemoryBudget::compute(32 << 30, false, policy),
                accelerators_enabled: false,
            };
            let (items, receipt) = parallel_map_workers(&topo, "quantizers", 3, true,
                &[1, 2, 3], |&n| n * 2);
            assert_eq!(items, [2, 4, 6]);
            assert_eq!(receipt.threads, 3);
        }
    }

    #[test]
    fn parallel_map_scheduled_executes_concurrently_preserves_order_and_lifts_yolo_cap() {
        use std::sync::Barrier;

        // 1. Uncapped YOLO mode runs 6 workers simultaneously even when
        //    topology reports only 2 CPU cores, proving real parallel execution
        //    without artificial thread caps.
        let yolo_topo = ComputeTopology {
            cpu_cores: 2,
            default_workers: 2,
            memory: MemoryBudget::compute(32 << 30, false, MemoryPolicy::Yolo),
            accelerators_enabled: true,
        };
        let barrier = Barrier::new(6);
        let items: Vec<usize> = (0..6).collect();
        let (out, receipt) = parallel_map_scheduled(&yolo_topo, "yolo_batch", 6, &items, |&item| {
            barrier.wait();
            // Reverse sleep skews completion order to prove output assembly
            // preserves exact input ordering regardless of finish timing.
            std::thread::sleep(std::time::Duration::from_millis(((6 - item) * 3) as u64));
            item * 10 + 1
        });
        assert_eq!(receipt.threads, 6);
        assert_eq!(out, vec![1, 11, 21, 31, 41, 51]);

        // 2. Standard mode respects explicit workers=1 and bounds explicit
        //    workers above cpu_cores to protect against oversubscription.
        let std_topo = ComputeTopology {
            cpu_cores: 2,
            default_workers: 2,
            memory: MemoryBudget::compute(32 << 30, false, MemoryPolicy::Standard),
            accelerators_enabled: true,
        };
        let (serial_out, serial_receipt) =
            parallel_map_scheduled(&std_topo, "serial_batch", 1, &items, |&item| item + 100);
        assert_eq!(serial_receipt.threads, 1);
        assert_eq!(serial_out, vec![100, 101, 102, 103, 104, 105]);

        let bounded_barrier = Barrier::new(2);
        let two_items = vec![0usize, 1];
        let (bounded_out, bounded_receipt) =
            parallel_map_scheduled(&std_topo, "bounded_batch", 6, &two_items, |&item| {
                bounded_barrier.wait();
                item * 2
            });
        assert_eq!(bounded_receipt.threads, 2);
        assert_eq!(bounded_out, vec![0, 2]);
    }

    #[test]
    fn concurrent_default_standard_and_performance_batches_coordinate_without_oversubscription() {
        use std::sync::Barrier;

        let host_cores = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1)
            .max(1);
        let items: Vec<usize> = (0..(host_cores * 2).max(4)).collect();
        let perf_topo = ComputeTopology {
            cpu_cores: host_cores,
            default_workers: host_cores,
            memory: MemoryBudget::compute(32 << 30, false, MemoryPolicy::Performance),
            accelerators_enabled: true,
        };
        let std_topo = ComputeTopology {
            cpu_cores: host_cores,
            default_workers: host_cores,
            memory: MemoryBudget::compute(32 << 30, false, MemoryPolicy::Standard),
            accelerators_enabled: true,
        };

        // 1. Three concurrent default Performance full-core batches must never
        //    oversubscribe host_cores across the process.
        let in_flight = Arc::new(AtomicUsize::new(0));
        let peak_in_flight = Arc::new(AtomicUsize::new(0));
        let start_barrier = Arc::new(Barrier::new(3));
        std::thread::scope(|scope| {
            let mut handles = Vec::new();
            for batch_id in 0..3usize {
                let topo = perf_topo.clone();
                let batch_items = items.clone();
                let in_flight = Arc::clone(&in_flight);
                let peak_in_flight = Arc::clone(&peak_in_flight);
                let start_barrier = Arc::clone(&start_barrier);
                handles.push(scope.spawn(move || {
                    start_barrier.wait();
                    let (out, receipt) = parallel_map_scheduled(
                        &topo,
                        "concurrent_default_perf",
                        0,
                        &batch_items,
                        |&item| {
                            let active = in_flight.fetch_add(1, Ordering::SeqCst) + 1;
                            peak_in_flight.fetch_max(active, Ordering::SeqCst);
                            std::thread::sleep(std::time::Duration::from_millis(12));
                            in_flight.fetch_sub(1, Ordering::SeqCst);
                            batch_id * 1_000 + item
                        },
                    );
                    assert!(receipt.threads >= 1 && receipt.threads <= host_cores);
                    let expected: Vec<usize> = batch_items
                        .iter()
                        .map(|&item| batch_id * 1_000 + item)
                        .collect();
                    assert_eq!(out, expected);
                }));
            }
            for handle in handles {
                handle.join().expect("concurrent perf batch completes");
            }
        });
        assert_eq!(in_flight.load(Ordering::SeqCst), 0);
        let peak_perf = peak_in_flight.load(Ordering::SeqCst);
        assert!(
            peak_perf <= host_cores,
            "concurrent default Performance batches oversubscribed host cores: peak={peak_perf}, host_cores={host_cores}"
        );
        if host_cores > 1 {
            assert!(
                peak_perf >= 2,
                "expected multicore execution across concurrent batches, got peak={peak_perf}"
            );
        }

        // 2. Mixed concurrent default Standard batch, default Performance batch,
        //    and shared-pool parallel_for must coordinate without oversubscription.
        let mixed_in_flight = Arc::new(AtomicUsize::new(0));
        let mixed_peak = Arc::new(AtomicUsize::new(0));
        let mixed_barrier = Arc::new(Barrier::new(3));
        std::thread::scope(|scope| {
            let b1 = Arc::clone(&mixed_barrier);
            let f1 = Arc::clone(&mixed_in_flight);
            let p1 = Arc::clone(&mixed_peak);
            let t_pool = scope.spawn(move || {
                b1.wait();
                parallel_for((host_cores * 2).max(4), |_| {
                    let active = f1.fetch_add(1, Ordering::SeqCst) + 1;
                    p1.fetch_max(active, Ordering::SeqCst);
                    std::thread::sleep(std::time::Duration::from_millis(12));
                    f1.fetch_sub(1, Ordering::SeqCst);
                });
            });

            let b2 = Arc::clone(&mixed_barrier);
            let f2 = Arc::clone(&mixed_in_flight);
            let p2 = Arc::clone(&mixed_peak);
            let topo_std = std_topo.clone();
            let items_std = items.clone();
            let t_std = scope.spawn(move || {
                b2.wait();
                let (out, _receipt) = parallel_map_scheduled(
                    &topo_std,
                    "concurrent_default_std",
                    0,
                    &items_std,
                    |&item| {
                        let active = f2.fetch_add(1, Ordering::SeqCst) + 1;
                        p2.fetch_max(active, Ordering::SeqCst);
                        std::thread::sleep(std::time::Duration::from_millis(12));
                        f2.fetch_sub(1, Ordering::SeqCst);
                        item + 10
                    },
                );
                let expected: Vec<usize> = items_std.iter().map(|&i| i + 10).collect();
                assert_eq!(out, expected);
            });

            let b3 = Arc::clone(&mixed_barrier);
            let f3 = Arc::clone(&mixed_in_flight);
            let p3 = Arc::clone(&mixed_peak);
            let topo_perf = perf_topo.clone();
            let items_perf = items.clone();
            let t_perf = scope.spawn(move || {
                b3.wait();
                let (out, _receipt) = parallel_map_scheduled(
                    &topo_perf,
                    "concurrent_default_perf_mixed",
                    0,
                    &items_perf,
                    |&item| {
                        let active = f3.fetch_add(1, Ordering::SeqCst) + 1;
                        p3.fetch_max(active, Ordering::SeqCst);
                        std::thread::sleep(std::time::Duration::from_millis(12));
                        f3.fetch_sub(1, Ordering::SeqCst);
                        item + 20
                    },
                );
                let expected: Vec<usize> = items_perf.iter().map(|&i| i + 20).collect();
                assert_eq!(out, expected);
            });

            t_pool.join().expect("pool job completes");
            t_std.join().expect("std batch completes");
            t_perf.join().expect("perf batch completes");
        });
        assert_eq!(mixed_in_flight.load(Ordering::SeqCst), 0);
        let peak_mixed = mixed_peak.load(Ordering::SeqCst);
        assert!(
            peak_mixed <= host_cores,
            "mixed concurrent Standard/Performance/pool batches oversubscribed host cores: peak={peak_mixed}, host_cores={host_cores}"
        );

        // 3. Nested parallel_map_scheduled and parallel_for inside a default
        //    Performance batch must run inline without deadlock.
        let nested_items: Vec<usize> = (0..host_cores.max(2)).collect();
        let (nested_out, _receipt) = parallel_map_scheduled(
            &perf_topo,
            "outer_default_perf",
            0,
            &nested_items,
            |&outer| {
                let inner_src = [outer, outer + 1, outer + 2];
                let (inner_vals, inner_receipt) = parallel_map_scheduled(
                    &perf_topo,
                    "inner_default_perf",
                    0,
                    &inner_src,
                    |&v| v * 2,
                );
                assert_eq!(inner_receipt.threads, 1);
                let acc = AtomicUsize::new(0);
                parallel_for(3, |k| {
                    acc.fetch_add(inner_vals[k], Ordering::Relaxed);
                });
                acc.load(Ordering::Relaxed)
            },
        );
        let expected_nested: Vec<usize> = nested_items
            .iter()
            .map(|&o| o * 2 + (o + 1) * 2 + (o + 2) * 2)
            .collect();
        assert_eq!(nested_out, expected_nested);

        // 4. Panic inside a coordinated default Performance batch must release
        //    all permits cleanly so subsequent batches still complete.
        let panicked = std::panic::catch_unwind(|| {
            let _ = parallel_map_scheduled(&perf_topo, "panic_perf", 0, &items, |&item| {
                if item == 1 {
                    panic!("simulated coordinated batch panic");
                }
                item
            });
        });
        assert!(panicked.is_err());

        let (recovered, recovered_receipt) =
            parallel_map_scheduled(&perf_topo, "post_panic_perf", 0, &items, |&item| item + 1);
        assert!(recovered_receipt.threads >= 1 && recovered_receipt.threads <= host_cores);
        let expected_recovered: Vec<usize> = items.iter().map(|&i| i + 1).collect();
        assert_eq!(recovered, expected_recovered);

        // 5. Three concurrent default Standard batches must never oversubscribe
        //    host_cores across the process.
        let std_in_flight = Arc::new(AtomicUsize::new(0));
        let std_peak = Arc::new(AtomicUsize::new(0));
        let std_start = Arc::new(Barrier::new(3));
        std::thread::scope(|scope| {
            let mut handles = Vec::new();
            for batch_id in 0..3usize {
                let topo = std_topo.clone();
                let batch_items = items.clone();
                let std_in_flight = Arc::clone(&std_in_flight);
                let std_peak = Arc::clone(&std_peak);
                let std_start = Arc::clone(&std_start);
                handles.push(scope.spawn(move || {
                    std_start.wait();
                    let (out, receipt) = parallel_map_scheduled(
                        &topo,
                        "concurrent_default_std_only",
                        0,
                        &batch_items,
                        |&item| {
                            let active = std_in_flight.fetch_add(1, Ordering::SeqCst) + 1;
                            std_peak.fetch_max(active, Ordering::SeqCst);
                            std::thread::sleep(std::time::Duration::from_millis(12));
                            std_in_flight.fetch_sub(1, Ordering::SeqCst);
                            batch_id * 10_000 + item
                        },
                    );
                    assert!(receipt.threads >= 1 && receipt.threads <= host_cores);
                    let expected: Vec<usize> = batch_items
                        .iter()
                        .map(|&item| batch_id * 10_000 + item)
                        .collect();
                    assert_eq!(out, expected);
                }));
            }
            for handle in handles {
                handle.join().expect("concurrent std batch completes");
            }
        });
        assert_eq!(std_in_flight.load(Ordering::SeqCst), 0);
        let peak_std = std_peak.load(Ordering::SeqCst);
        assert!(
            peak_std <= host_cores,
            "concurrent default Standard batches oversubscribed host cores: peak={peak_std}, host_cores={host_cores}"
        );

        // 6. Explicit user worker override in Standard/Performance preserves the
        //    exact requested worker count (up to cpu_cores) while keeping
        //    concurrent default batches coordinated around it.
        let override_items: Vec<usize> = (0..host_cores.max(2)).collect();
        let override_barrier = Barrier::new(host_cores);
        let (override_out, override_receipt) = parallel_map_scheduled(
            &std_topo,
            "explicit_full_core_override",
            host_cores,
            &override_items,
            |&item| {
                override_barrier.wait();
                item * 3
            },
        );
        assert_eq!(override_receipt.threads, host_cores);
        let expected_override: Vec<usize> = override_items.iter().map(|&i| i * 3).collect();
        assert_eq!(override_out, expected_override);

        // An explicit full-core override running concurrently with a default
        // Performance batch keeps the default batch coordinated instead of
        // piling extra default workers on top of the active override.
        let ov_in_flight = Arc::new(AtomicUsize::new(0));
        let ov_peak = Arc::new(AtomicUsize::new(0));
        let ov_ready = Arc::new(Barrier::new(2));
        std::thread::scope(|scope| {
            let f1 = Arc::clone(&ov_in_flight);
            let p1 = Arc::clone(&ov_peak);
            let ready1 = Arc::clone(&ov_ready);
            let topo_ov = std_topo.clone();
            let items_ov = items.clone();
            let t_override = scope.spawn(move || {
                let first_notified = std::sync::atomic::AtomicBool::new(false);
                let (out, receipt) = parallel_map_scheduled(
                    &topo_ov,
                    "explicit_override_with_default_peer",
                    host_cores,
                    &items_ov,
                    |&item| {
                        let active = f1.fetch_add(1, Ordering::SeqCst) + 1;
                        p1.fetch_max(active, Ordering::SeqCst);
                        if !first_notified.swap(true, Ordering::SeqCst) {
                            ready1.wait();
                        }
                        std::thread::sleep(std::time::Duration::from_millis(12));
                        f1.fetch_sub(1, Ordering::SeqCst);
                        item + 50
                    },
                );
                assert_eq!(receipt.threads, host_cores);
                assert_eq!(out, items_ov.iter().map(|&i| i + 50).collect::<Vec<_>>());
            });

            let f2 = Arc::clone(&ov_in_flight);
            let p2 = Arc::clone(&ov_peak);
            let ready2 = Arc::clone(&ov_ready);
            let topo_def = perf_topo.clone();
            let items_def = items.clone();
            let t_default = scope.spawn(move || {
                ready2.wait();
                let (out, receipt) = parallel_map_scheduled(
                    &topo_def,
                    "default_perf_peer_of_override",
                    0,
                    &items_def,
                    |&item| {
                        let active = f2.fetch_add(1, Ordering::SeqCst) + 1;
                        p2.fetch_max(active, Ordering::SeqCst);
                        std::thread::sleep(std::time::Duration::from_millis(8));
                        f2.fetch_sub(1, Ordering::SeqCst);
                        item + 60
                    },
                );
                assert_eq!(receipt.threads, host_cores);
                assert_eq!(out, items_def.iter().map(|&i| i + 60).collect::<Vec<_>>());
            });

            t_override.join().expect("override batch completes");
            t_default.join().expect("default peer completes");
        });
        assert_eq!(ov_in_flight.load(Ordering::SeqCst), 0);
        let peak_ov = ov_peak.load(Ordering::SeqCst);
        assert!(
            peak_ov <= host_cores,
            "default batch oversubscribed on top of explicit override: peak={peak_ov}, host_cores={host_cores}"
        );

        // 7. Uncapped YOLO mode runs above host_cores without being throttled by
        //    the Standard/Performance compute budget.
        let yolo_workers = host_cores.saturating_add(4).max(6);
        let yolo_topo = ComputeTopology {
            cpu_cores: host_cores,
            default_workers: host_cores,
            memory: MemoryBudget::compute(32 << 30, false, MemoryPolicy::Yolo),
            accelerators_enabled: true,
        };
        let yolo_items: Vec<usize> = (0..yolo_workers).collect();
        let yolo_barrier = Barrier::new(yolo_workers);
        let (yolo_out, yolo_receipt) = parallel_map_scheduled(
            &yolo_topo,
            "uncapped_yolo_batch",
            yolo_workers,
            &yolo_items,
            |&item| {
                yolo_barrier.wait();
                item + 100
            },
        );
        assert_eq!(yolo_receipt.threads, yolo_workers);
        let expected_yolo: Vec<usize> = yolo_items.iter().map(|&i| i + 100).collect();
        assert_eq!(yolo_out, expected_yolo);
    }

    #[test]
    fn non_yolo_single_worker_batches_coordinate_without_deadlock_while_preserving_overrides_and_yolo() {
        use std::sync::atomic::AtomicBool;
        use std::sync::Barrier;

        let host_cores = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1)
            .max(1);
        let perf_topo = ComputeTopology {
            cpu_cores: host_cores,
            default_workers: host_cores,
            memory: MemoryBudget::compute(32 << 30, false, MemoryPolicy::Performance),
            accelerators_enabled: true,
        };
        let std_topo = ComputeTopology {
            cpu_cores: host_cores,
            default_workers: host_cores,
            memory: MemoryBudget::compute(32 << 30, false, MemoryPolicy::Standard),
            accelerators_enabled: true,
        };
        let yolo_topo = ComputeTopology {
            cpu_cores: host_cores,
            default_workers: host_cores,
            memory: MemoryBudget::compute(32 << 30, false, MemoryPolicy::Yolo),
            accelerators_enabled: true,
        };

        // 1. Concurrent non-YOLO single-item default batches (target_workers == 1)
        //    running alongside a full-core Performance batch must participate in
        //    the shared CPU budget and never oversubscribe host_cores.
        let in_flight = Arc::new(AtomicUsize::new(0));
        let peak_in_flight = Arc::new(AtomicUsize::new(0));
        let full_items: Vec<usize> = (0..(host_cores * 2).max(4)).collect();
        let single_batches = host_cores.saturating_add(4);
        let ready = Arc::new(Barrier::new(1 + single_batches));

        std::thread::scope(|scope| {
            let f_full = Arc::clone(&in_flight);
            let p_full = Arc::clone(&peak_in_flight);
            let r_full = Arc::clone(&ready);
            let full_notified = Arc::new(AtomicBool::new(false));
            let topo_full = perf_topo.clone();
            let items_full = full_items.clone();
            let t_full = scope.spawn(move || {
                let (out, receipt) = parallel_map_scheduled(
                    &topo_full,
                    "full_core_peer",
                    0,
                    &items_full,
                    |&item| {
                        let active = f_full.fetch_add(1, Ordering::SeqCst) + 1;
                        p_full.fetch_max(active, Ordering::SeqCst);
                        if !full_notified.swap(true, Ordering::SeqCst) {
                            r_full.wait();
                        }
                        std::thread::sleep(std::time::Duration::from_millis(12));
                        f_full.fetch_sub(1, Ordering::SeqCst);
                        item * 2
                    },
                );
                assert!(receipt.threads >= 1 && receipt.threads <= host_cores);
                assert_eq!(out, items_full.iter().map(|&i| i * 2).collect::<Vec<_>>());
            });

            let mut single_handles = Vec::with_capacity(single_batches);
            for idx in 0..single_batches {
                let f_s = Arc::clone(&in_flight);
                let p_s = Arc::clone(&peak_in_flight);
                let r_s = Arc::clone(&ready);
                let topo_s = if idx % 2 == 0 {
                    std_topo.clone()
                } else {
                    perf_topo.clone()
                };
                single_handles.push(scope.spawn(move || {
                    r_s.wait();
                    let single = [idx];
                    let (out, receipt) = parallel_map_scheduled(
                        &topo_s,
                        "single_item_coordinated",
                        0,
                        &single,
                        |&v| {
                            let active = f_s.fetch_add(1, Ordering::SeqCst) + 1;
                            p_s.fetch_max(active, Ordering::SeqCst);
                            std::thread::sleep(std::time::Duration::from_millis(10));
                            f_s.fetch_sub(1, Ordering::SeqCst);
                            v + 7
                        },
                    );
                    assert_eq!(receipt.threads, 1);
                    assert_eq!(out, vec![idx + 7]);
                }));
            }

            t_full.join().expect("full-core peer completes");
            for handle in single_handles {
                handle.join().expect("single-item batch completes");
            }
        });

        assert_eq!(in_flight.load(Ordering::SeqCst), 0);
        let peak = peak_in_flight.load(Ordering::SeqCst);
        assert!(
            peak <= host_cores,
            "non-YOLO single-worker batches oversubscribed host_cores: peak={peak}, host_cores={host_cores}"
        );

        // 2. Nested parallel_map_scheduled and parallel_for inside a single-worker
        //    coordinated batch (both default single-item and explicit workers=1)
        //    must run inline without deadlocking.
        let (nested_single, nested_single_receipt) = parallel_map_scheduled(
            &std_topo,
            "outer_single_item",
            0,
            &[10usize],
            |&v| {
                let (inner, inner_r) = parallel_map_scheduled(
                    &perf_topo,
                    "inner_from_single",
                    0,
                    &[v, v + 1, v + 2],
                    |&x| x * 3,
                );
                assert_eq!(inner_r.threads, 1);
                let sum = AtomicUsize::new(0);
                parallel_for(inner.len(), |i| {
                    sum.fetch_add(inner[i], Ordering::Relaxed);
                });
                sum.load(Ordering::Relaxed)
            },
        );
        assert_eq!(nested_single_receipt.threads, 1);
        assert_eq!(nested_single, vec![30 + 33 + 36]);

        let (nested_explicit, nested_explicit_receipt) = parallel_map_scheduled(
            &std_topo,
            "outer_explicit_one",
            1,
            &[1usize, 2, 3],
            |&v| {
                let (inner, inner_r) = parallel_map_scheduled(
                    &std_topo,
                    "inner_single_from_explicit",
                    0,
                    &[v],
                    |&x| x * 10,
                );
                assert_eq!(inner_r.threads, 1);
                inner[0]
            },
        );
        assert_eq!(nested_explicit_receipt.threads, 1);
        assert_eq!(nested_explicit, vec![10, 20, 30]);

        // 3. Panic inside a coordinated single-worker batch releases its budget
        //    slot cleanly so subsequent full-core batches do not deadlock.
        let caught = std::panic::catch_unwind(|| {
            let _ = parallel_map_scheduled(&std_topo, "panic_single", 0, &[42usize], |_| {
                panic!("simulated single-worker panic");
            });
        });
        assert!(caught.is_err());
        let (post_panic, post_receipt) =
            parallel_map_scheduled(&perf_topo, "post_single_panic", 0, &full_items, |&v| v + 1);
        assert!(post_receipt.threads >= 1 && post_receipt.threads <= host_cores);
        assert_eq!(
            post_panic,
            full_items.iter().map(|&v| v + 1).collect::<Vec<_>>()
        );

        // 4. Explicit user-selected workers=1 runs without blocking while
        //    accounting for its worker so a concurrent default Performance
        //    batch does not oversubscribe host_cores.
        let ov_in_flight = Arc::new(AtomicUsize::new(0));
        let ov_peak = Arc::new(AtomicUsize::new(0));
        let ov_ready = Arc::new(Barrier::new(2));
        std::thread::scope(|scope| {
            let f1 = Arc::clone(&ov_in_flight);
            let p1 = Arc::clone(&ov_peak);
            let r1 = Arc::clone(&ov_ready);
            let topo_ov = std_topo.clone();
            let t_explicit = scope.spawn(move || {
                let first = AtomicBool::new(false);
                let (out, receipt) = parallel_map_scheduled(
                    &topo_ov,
                    "explicit_one_override",
                    1,
                    &[0usize, 1, 2],
                    |&v| {
                        let active = f1.fetch_add(1, Ordering::SeqCst) + 1;
                        p1.fetch_max(active, Ordering::SeqCst);
                        if !first.swap(true, Ordering::SeqCst) {
                            r1.wait();
                        }
                        std::thread::sleep(std::time::Duration::from_millis(12));
                        f1.fetch_sub(1, Ordering::SeqCst);
                        v + 100
                    },
                );
                assert_eq!(receipt.threads, 1);
                assert_eq!(out, vec![100, 101, 102]);
            });

            let f2 = Arc::clone(&ov_in_flight);
            let p2 = Arc::clone(&ov_peak);
            let r2 = Arc::clone(&ov_ready);
            let topo_def = perf_topo.clone();
            let items_def = full_items.clone();
            let t_default = scope.spawn(move || {
                r2.wait();
                let (out, _receipt) = parallel_map_scheduled(
                    &topo_def,
                    "default_perf_with_explicit_one",
                    0,
                    &items_def,
                    |&v| {
                        let active = f2.fetch_add(1, Ordering::SeqCst) + 1;
                        p2.fetch_max(active, Ordering::SeqCst);
                        std::thread::sleep(std::time::Duration::from_millis(8));
                        f2.fetch_sub(1, Ordering::SeqCst);
                        v + 200
                    },
                );
                assert_eq!(out, items_def.iter().map(|&v| v + 200).collect::<Vec<_>>());
            });

            t_explicit.join().expect("explicit workers=1 completes");
            t_default.join().expect("default peer completes");
        });
        assert_eq!(ov_in_flight.load(Ordering::SeqCst), 0);
        let peak_ov = ov_peak.load(Ordering::SeqCst);
        assert!(
            peak_ov <= host_cores,
            "default batch oversubscribed on top of explicit workers=1: peak={peak_ov}, host_cores={host_cores}"
        );

        // 5. Uncapped YOLO single-item batch bypasses the non-YOLO coordinator:
        //    it runs concurrently and releases the barrier held by a full-core
        //    Performance batch without deadlocking.
        let yolo_sync = Arc::new(Barrier::new(2));
        let full_started = Arc::new(Barrier::new(2));
        std::thread::scope(|scope| {
            let sync1 = Arc::clone(&yolo_sync);
            let started1 = Arc::clone(&full_started);
            let topo_perf = perf_topo.clone();
            let items_perf: Vec<usize> = (0..host_cores.max(2)).collect();
            let first = Arc::new(AtomicBool::new(false));
            let t_perf = scope.spawn(move || {
                let (out, _receipt) = parallel_map_scheduled(
                    &topo_perf,
                    "full_core_holding_budget",
                    0,
                    &items_perf,
                    |&v| {
                        if !first.swap(true, Ordering::SeqCst) {
                            started1.wait();
                            sync1.wait();
                        }
                        v + 1
                    },
                );
                assert_eq!(out, items_perf.iter().map(|&v| v + 1).collect::<Vec<_>>());
            });

            let sync2 = Arc::clone(&yolo_sync);
            let started2 = Arc::clone(&full_started);
            let topo_y = yolo_topo.clone();
            let t_yolo = scope.spawn(move || {
                started2.wait();
                let (out, receipt) = parallel_map_scheduled(
                    &topo_y,
                    "uncapped_yolo_single_item",
                    0,
                    &[99usize],
                    |&v| {
                        sync2.wait();
                        v * 2
                    },
                );
                assert_eq!(receipt.threads, 1);
                assert_eq!(out, vec![198]);
            });

            t_perf.join().expect("full-core perf batch completes");
            t_yolo.join().expect("YOLO single-item batch bypasses coordinator");
        });
    }

    #[test]
    fn yolo_compute_pool_uses_all_available_cpu_cores() {
        use disc_os_ffi::compute::{set_shared_memory_mode, shared_memory_mode, ComputeMemoryMode};
        struct ModeRestore(ComputeMemoryMode);
        impl Drop for ModeRestore {
            fn drop(&mut self) {
                set_shared_memory_mode(self.0);
            }
        }
        let _restore = ModeRestore(shared_memory_mode());
        let cores = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1)
            .max(1);

        set_shared_memory_mode(ComputeMemoryMode::Yolo);
        assert_eq!(
            pool_workers(),
            cores,
            "YOLO compute pool must expose all {cores} logical CPU cores"
        );
        let seen = Mutex::new(Vec::<std::thread::ThreadId>::with_capacity(cores));
        parallel_for(cores, |_| {
            let tid = std::thread::current().id();
            let mut guard = seen.lock().unwrap();
            if !guard.contains(&tid) {
                guard.push(tid);
            }
        });
        assert_eq!(
            seen.into_inner().unwrap().len(),
            cores,
            "YOLO parallel_for must execute across all {cores} distinct CPU worker threads"
        );

        set_shared_memory_mode(ComputeMemoryMode::Standard);
        let expected_standard = if cores <= 1 {
            1
        } else {
            cores.saturating_sub(2).max(1) + 1
        };
        assert_eq!(pool_workers(), expected_standard);
    }
}
