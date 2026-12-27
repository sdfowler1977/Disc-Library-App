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
    /// When there are no more tasks than threads each thread takes exactly
    /// one task by id, so a delayed thread can never make a fast one run two
    /// slices back to back.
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
        if tasks == 0 {
            return;
        }
        if self.workers == 0 || tasks == 1 || NESTED_JOB.with(|nested| nested.get()) {
            for index in 0..tasks {
                f(index);
            }
            return;
        }
        let _submit = self.submit_lock.lock().unwrap_or_else(|e| e.into_inner());
        let static_dispatch = tasks <= self.workers + 1;
        let ctx = JobCtx {
            f: unsafe {
                std::mem::transmute::<&(dyn Fn(usize) + Sync), &'static (dyn Fn(usize) + Sync)>(&f)
            },
            next: AtomicUsize::new(0),
            tasks,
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
        // The calling thread joins every job and the pipeline keeps one
        // producer thread decoding the next picture, so one worker slot per
        // core would oversubscribe the machine and a preempted worker would
        // stall the barrier for a full scheduler quantum.
        ThreadPool::new(cores.saturating_sub(2))
    })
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

/// Run `tasks` independent indexed jobs across the worker pool.
pub fn parallel_for<F: Fn(usize) + Sync>(tasks: usize, f: F) {
    pool().run(tasks, f);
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
        parallel_for(workers, |worker| {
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
    let receipt = ExecReceipt {
        operation: operation.to_string(),
        device_id: "cpu:0".to_string(),
        engine: "cpu-multicore".to_string(),
        threads: workers,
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
        topology.resolve_workers(requested_workers, items.len())
    };
    let (results, actual_workers) = if target_workers <= 1 || items.len() <= 1 {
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

        let shared_pool = pool();
        let pool_capacity = shared_pool.workers + 1;
        let launched_workers = if target_workers <= pool_capacity {
            shared_pool.run(target_workers, |_| drain());
            target_workers
        } else {
            let mut spawned = 0usize;
            std::thread::scope(|scope| {
                let drain_ref = &drain;
                let mut handles = Vec::with_capacity(target_workers.saturating_sub(1));
                for _ in 1..target_workers {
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
}
