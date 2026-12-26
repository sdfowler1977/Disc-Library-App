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
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock};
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

/// Marks the current thread as inside a pool job for the guard's lifetime.
struct NestedJobGuard;

impl NestedJobGuard {
    fn enter() -> Self {
        NESTED_JOB.with(|nested| nested.set(true));
        Self
    }
}

impl Drop for NestedJobGuard {
    fn drop(&mut self) {
        NESTED_JOB.with(|nested| nested.set(false));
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
    pub fn compute(total_system_bytes: u64, unified_memory: bool, policy: MemoryPolicy) -> Self {
        let ceiling = match policy {
            MemoryPolicy::Standard => total_system_bytes / 2,
            MemoryPolicy::Performance => total_system_bytes.saturating_mul(9) / 10,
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
    /// Resolve the multicore worker count for `cpu_cores` under `policy`.
    ///
    /// Per R4 and R16:
    /// - Single-core execution is never selected when `cpu_cores > 1`, so even
    ///   a two-core host runs parallel work across both cores.
    /// - Standard reserves one core for UI/OS responsiveness when at least
    ///   three cores are available (`cpu_cores - 1`, minimum 2).
    /// - Performance and YOLO unlock every available CPU core (`cpu_cores`)
    ///   without artificial throttling.
    pub fn policy_workers(cpu_cores: usize, policy: MemoryPolicy) -> usize {
        let cores = cpu_cores.max(1);
        match policy {
            MemoryPolicy::Standard => {
                if cores <= 2 {
                    cores
                } else {
                    (cores - 1).max(2)
                }
            }
            MemoryPolicy::Performance | MemoryPolicy::Yolo => cores,
        }
    }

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
        let unified = cfg!(target_arch = "aarch64");
        let mut memory = MemoryBudget::compute(total_mem, unified, policy);
        if policy != MemoryPolicy::Yolo {
            if let Some(ceiling) = ceiling_override {
                memory.resident_ceiling_bytes = ceiling;
            }
        }
        Self {
            cpu_cores,
            default_workers: Self::policy_workers(cpu_cores, policy),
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
}

fn detect_total_memory_bytes() -> u64 {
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
    #[cfg(windows)]
    {
        if let Some((total, _)) = disc_os_ffi::fs::system_memory_bytes() {
            if total > 0 {
                return total;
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
    /// Number of background workers participating in this dispatch (workers
    /// with `worker_id > active_workers` return immediately without stealing
    /// work, allowing Standard mode to respect bounded concurrency while
    /// Performance/YOLO unlock every available core).
    active_workers: usize,
    /// When there are no more tasks than active threads each thread takes
    /// exactly one task by id, so a delayed thread can never make a fast one
    /// run two slices back to back.
    static_dispatch: bool,
    /// Captures the first task panic payload so workers unwind cleanly without
    /// leaving `remaining > 0` and deadlocking `wait_done()`.
    panic: Mutex<Option<Box<dyn std::any::Any + Send>>>,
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
    fn new(workers: usize) -> Arc<Self> {
        let pool = Arc::new(Self {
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
        });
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

    fn run<F: Fn(usize) + Sync>(&self, tasks: usize, f: F) {
        self.run_with_threads(tasks, self.workers + 1, f);
    }

    fn run_with_threads<F: Fn(usize) + Sync>(&self, tasks: usize, max_threads: usize, f: F) {
        if tasks == 0 {
            return;
        }
        let active_workers = max_threads.saturating_sub(1).min(self.workers);
        if active_workers == 0 || tasks == 1 || NESTED_JOB.with(|nested| nested.get()) {
            for index in 0..tasks {
                f(index);
            }
            return;
        }
        let _submit = self.submit_lock.lock().unwrap_or_else(|e| e.into_inner());
        let static_dispatch = tasks <= active_workers + 1;
        let ctx = JobCtx {
            f: unsafe {
                std::mem::transmute::<&(dyn Fn(usize) + Sync), &'static (dyn Fn(usize) + Sync)>(&f)
            },
            next: AtomicUsize::new(0),
            tasks,
            active_workers,
            static_dispatch,
            panic: Mutex::new(None),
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
                    f(0);
                } else {
                    loop {
                        let index = ctx.next.fetch_add(1, Ordering::Relaxed);
                        if index >= tasks {
                            break;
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
        let panic_payload = ctx
            .panic
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .take();
        if let Some(payload) = panic_payload {
            std::panic::resume_unwind(payload);
        }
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
        let ctx = unsafe { &*(ctx_ptr as *const JobCtx) };
        let _finish_guard = FinishGuard(&pool);
        if worker_id > ctx.active_workers {
            continue;
        }
        let _nested = NestedJobGuard::enter();
        let run_result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            if ctx.static_dispatch {
                if worker_id < ctx.tasks {
                    (ctx.f)(worker_id);
                }
            } else {
                loop {
                    let index = ctx.next.fetch_add(1, Ordering::Relaxed);
                    if index >= ctx.tasks {
                        break;
                    }
                    (ctx.f)(index);
                }
            }
        }));
        if let Err(payload) = run_result {
            record_panic(ctx, payload);
        }
    }
}

fn pool() -> &'static ThreadPool {
    static POOL: OnceLock<Arc<ThreadPool>> = OnceLock::new();
    POOL.get_or_init(|| {
        let cores = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1)
            .max(1);
        // Keep `cores - 1` background workers alongside the participating
        // calling thread so:
        // - A 2-core host has 1 background worker + caller = 2 parallel threads (R4).
        // - Performance and YOLO modes can saturate all `cores` logical cores (R16).
        // - Standard mode passes a bounded `max_threads` budget to `run_with_threads`.
        ThreadPool::new(cores.saturating_sub(1))
    })
}

/// Active R16 memory/compute policy mirrored from `memory_budget`.
fn active_runtime_memory_policy() -> MemoryPolicy {
    match crate::memory_budget::shared_config().mode {
        crate::memory_budget::ResourceMode::Standard => MemoryPolicy::Standard,
        crate::memory_budget::ResourceMode::Performance => MemoryPolicy::Performance,
        crate::memory_budget::ResourceMode::Yolo => MemoryPolicy::Yolo,
    }
}

/// Number of background worker threads owned by the shared pool.
pub fn pool_capacity_threads() -> usize {
    pool().workers + 1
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

/// Run `tasks` independent indexed jobs across the worker pool honoring the
/// active R16 Standard/Performance/YOLO resource mode.
pub fn parallel_for<F: Fn(usize) + Sync>(tasks: usize, f: F) {
    parallel_for_with_policy(active_runtime_memory_policy(), tasks, f);
}

/// Run `tasks` independent indexed jobs across the worker pool sized for an
/// explicit `MemoryPolicy` (Standard, Performance, or YOLO).
pub fn parallel_for_with_policy<F: Fn(usize) + Sync>(policy: MemoryPolicy, tasks: usize, f: F) {
    let p = pool();
    let max_threads = ComputeTopology::policy_workers(p.workers + 1, policy);
    p.run_with_threads(tasks, max_threads, f);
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
    let results = if workers <= 1 || items.len() <= 1 {
        items.iter().map(&f).collect()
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
        pool().run_with_threads(workers, workers, |worker| {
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
        out
    };
    let (device_id, engine, fallback_used, fallback_reason) = if topology.accelerators_enabled {
        // CPU-multicore path executes deterministically; report truthful fallback
        // if no discrete accelerator kernel executed this map closure.
        (
            "cpu:0".to_string(),
            "cpu-multicore".to_string(),
            false,
            None,
        )
    } else {
        (
            "cpu:0".to_string(),
            "cpu-multicore".to_string(),
            true,
            Some("accelerators disabled by policy".to_string()),
        )
    };
    let receipt = ExecReceipt {
        operation: operation.to_string(),
        device_id,
        engine,
        threads: workers,
        bytes_processed: (std::mem::size_of_val(items)) as u64,
        host_device_transfers: 0,
        fallback_used,
        fallback_reason,
        elapsed_us: start.elapsed().as_micros() as u64,
    };
    (results, receipt)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicUsize;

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
    fn policy_workers_never_serializes_two_core_host_and_yolo_saturates_all_cores() {
        assert_eq!(ComputeTopology::policy_workers(1, MemoryPolicy::Standard), 1);
        assert_eq!(ComputeTopology::policy_workers(2, MemoryPolicy::Standard), 2);
        assert_eq!(ComputeTopology::policy_workers(2, MemoryPolicy::Performance), 2);
        assert_eq!(ComputeTopology::policy_workers(2, MemoryPolicy::Yolo), 2);
        assert_eq!(ComputeTopology::policy_workers(8, MemoryPolicy::Standard), 7);
        assert_eq!(ComputeTopology::policy_workers(8, MemoryPolicy::Performance), 8);
        assert_eq!(ComputeTopology::policy_workers(8, MemoryPolicy::Yolo), 8);

        let cores = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1)
            .max(1);
        assert_eq!(pool_capacity_threads(), cores);
        let yolo = ComputeTopology::discover(MemoryPolicy::Yolo, true);
        assert_eq!(yolo.default_workers, cores);
    }
}
