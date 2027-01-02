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
