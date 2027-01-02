//! Cross-process NPU session serialization, bounded contention retry policy,
//! and shutdown-cancellable in-flight driver execution.
//!
//! A system exposes a single NPU DSP queue domain. Concurrent processes opening
//! NPU contexts and calling `QnnGraph_execute` simultaneously collide on DSP
//! RPC skel `dspqueue` import (`graphExecute=0x178f`,
//! `"Unable to import dspqueue on skel"`). On Windows this module serializes
//! every NPU session from before library/device/context/graph preparation
//! through teardown using the named kernel mutex `Local\DiscLibraryNpuMutex`
//! with a bounded wait, and retries transient contention errors with bounded
//! exponential backoff before any fallback is allowed. On Unix it provides an
//! equivalent cross-process OS `flock(2)` lock so multi-process contention and
//! shutdown release invariants are enforced and tested natively without real
//! GPUs or NPUs.
//!
//! Shutdown safety:
//! - Waiting for `Local\DiscLibraryNpuMutex` or sleeping between contention
//!   retries wakes immediately when process shutdown or cancellation is
//!   requested (`WaitForMultipleObjects` on Windows, `poll(2)` on the
//!   async-signal-safe shutdown self-pipe on Unix).
//! - Blocking NPU driver calls run on a dedicated session worker thread while
//!   the caller thread retains `!Send` ownership of `NpuSessionLock` and
//!   `StdoutSilence`. If shutdown arrives while a driver call is in flight,
//!   the caller signals cooperative cancellation, waits up to
//!   [`NPU_SHUTDOWN_GRACE_MS`], detaches the blocked worker if it does not
//!   return in time (all buffers passed to the worker are owned, preventing
//!   use-after-free), and immediately releases `StdoutSilence` and
//!   `Local\DiscLibraryNpuMutex` so the process exits cleanly and another
//!   process can acquire the mutex.
//!
//! Lock ordering invariant across the compute crate:
//! `NpuSessionLock` MUST always be acquired before `StdoutSilence` (and
//! `StdoutSilence` MUST never be held while waiting on `NpuSessionLock`).

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{mpsc, Arc, Mutex};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

/// Windows named kernel mutex serializing NPU sessions across
/// processes in the active logon session.
pub const NPU_MUTEX_NAME: &str = "Local\\DiscLibraryNpuMutex";

/// Bounded wait duration for acquiring `NPU_MUTEX_NAME`, in milliseconds.
/// Long enough for 16+ concurrent probe/benchmark processes to queue fairly in
/// FIFO order while guaranteeing a wedged external holder cannot hang forever.
pub const NPU_WAIT_TIMEOUT_MS: u32 = 30_000;

/// Bounded grace duration (in milliseconds) to let an in-flight NPU driver
/// call finish or unwind cleanly after shutdown is requested before detaching
/// the blocked worker thread and releasing `NPU_MUTEX_NAME`.
///
/// Exact reference value: Microsoft Windows WDDM Timeout Detection and
/// Recovery default preemption threshold (`TdrDelay = 2` seconds = 2,000 ms;
/// Microsoft Learn, *TDR Registry Keys*), which also preserves 3,000 ms of
/// headroom inside the 5,000 ms Windows `HandlerRoutine`
/// `CTRL_CLOSE_EVENT`/`CTRL_SHUTDOWN_EVENT` exit deadline.
pub const NPU_SHUTDOWN_GRACE_MS: u64 = 2_000;

/// Maximum number of retry attempts after an initial transient NPU contention
/// failure (`NPU_MAX_RETRIES + 1` total attempts).
#[cfg(any(windows, test))]
pub(crate) const NPU_MAX_RETRIES: usize = 6;

/// Progressive base backoff schedule (in milliseconds) between contention
/// retries. Total base sleep across all 6 retries is 1,575 ms.
pub(crate) const NPU_BACKOFF_MS: [u64; 6] = [25, 50, 100, 200, 400, 800];

/// Win32 `WaitForSingleObject` / `WaitForMultipleObjects` return codes
/// (Microsoft Win32 SDK `<winbase.h>`).
#[cfg(any(windows, test))]
pub(crate) const WAIT_OBJECT_0: u32 = 0x0000_0000;
#[cfg(any(windows, test))]
pub(crate) const WAIT_ABANDONED: u32 = 0x0000_0080;
#[cfg(any(windows, test))]
pub(crate) const WAIT_TIMEOUT: u32 = 0x0000_0102;
#[cfg(any(windows, test))]
pub(crate) const WAIT_FAILED: u32 = 0xFFFF_FFFF;

static NPU_DRIVER_DETACHED: AtomicBool = AtomicBool::new(false);

/// Returns `true` when an in-flight NPU driver worker thread had to be
/// detached during process shutdown because it remained blocked past the
/// shutdown grace deadline.
pub fn has_detached_npu_driver() -> bool {
    NPU_DRIVER_DETACHED.load(Ordering::Acquire)
}

/// Complete process exit safely after all product cleanup hooks have finished
/// when an NPU driver worker thread had to be detached during shutdown.
///
/// On Windows, calling normal `ExitProcess` while a detached worker thread is
/// wedged inside `QnnHtp.dll` can deadlock in `DllMain(DLL_PROCESS_DETACH)`.
/// Calling `TerminateProcess(GetCurrentProcess(), code)` after flushing stdio
/// exits cleanly without hanging. When no NPU driver thread was detached, this
/// function is a no-op and the process returns from `main()` normally.
pub fn finish_process_exit_if_npu_detached(code: i32) {
    if !has_detached_npu_driver() {
        return;
    }
    use std::io::Write;
    let _ = std::io::stdout().flush();
    let _ = std::io::stderr().flush();
    #[cfg(windows)]
    {
        #[link(name = "kernel32")]
        extern "system" {
            fn GetCurrentProcess() -> *mut core::ffi::c_void;
            fn TerminateProcess(process: *mut core::ffi::c_void, exit_code: u32) -> i32;
        }
        // SAFETY: `GetCurrentProcess()` returns the pseudo-handle for the
        // current process; all application cleanup and stdio flushes have
        // already completed before terminating.
        unsafe {
            let _ = TerminateProcess(GetCurrentProcess(), code as u32);
        }
    }
    #[cfg(not(windows))]
    {
        std::process::exit(code);
    }
}

/// Classification of an NPU session or execution error.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum NpuFailureKind {
    /// Transient contention with another NPU consumer (e.g. `0x178f` /
    /// `Unable to import dspqueue on skel`, execution contention, or bounded
    /// mutex wait timeout). Eligible for bounded retry and reported as
    /// contention rather than hardware absence if retries/wait are exhausted.
    Contention,
    /// Process shutdown or explicit cancellation aborted an NPU mutex wait,
    /// retry backoff, or in-flight NPU driver call. Must never be retried or
    /// cached as permanent hardware absence.
    Shutdown,
    /// Permanent or non-contention failure (unsupported hardware, missing DLL,
    /// invalid dimensions, verification numerical mismatch, etc.).
    Permanent,
}

/// Returns `true` when a QNN numeric status code indicates transient HTP/CDSP
/// resource or execution contention.
#[cfg(any(windows, test))]
pub(crate) fn is_contention_status(code: u64) -> bool {
    matches!(
        code,
        // NPU graph execution aborted / dspqueue skel import contention
        0x178f
            // QNN_GRAPH_ERROR_TIMED_OUT
            | 0x178e
            // QNN_COMMON_ERROR_SYSTEM_COMMUNICATION (DSP RPC skel transport)
            | 0x03e9
            // QNN_COMMON_ERROR_RESOURCE_UNAVAILABLE
            | 0x03f3
    )
}

/// Classify an NPU error string into shutdown/cancellation, transient
/// contention, or permanent error.
pub(crate) fn classify_npu_error(message: &str) -> NpuFailureKind {
    let lower = message.to_ascii_lowercase();
    if lower.contains("npu shutdown")
        || lower.contains("npu call cancelled")
        || lower.contains("npu operation cancelled")
        || lower.contains("aborted due to process shutdown")
    {
        return NpuFailureKind::Shutdown;
    }
    let matches_contention = lower.contains("0x178f")
        || lower.contains("0x178e")
        || lower.contains("0x3f3")
        || lower.contains("0x03f3")
        || lower.contains("0x3e9")
        || lower.contains("0x03e9")
        || lower.contains("unable to import dspqueue on skel")
        || lower.contains("failed in execution")
        || lower.contains("npu contention")
        || lower.contains("timed out waiting")
        || lower.contains("resource unavailable")
        || (lower.contains("dspqueue")
            && (lower.contains("err")
                || lower.contains("fail")
                || lower.contains("busy")
                || lower.contains("timeout")));
    if matches_contention {
        NpuFailureKind::Contention
    } else {
        NpuFailureKind::Permanent
    }
}

/// Returns `true` if `message` represents an NPU contention error rather than
/// shutdown cancellation, hardware absence, or permanent incompatibility.
pub fn is_npu_contention_error(message: &str) -> bool {
    classify_npu_error(message) == NpuFailureKind::Contention
}

/// Returns `true` if `message` represents an NPU operation aborted due to
/// process shutdown or explicit cancellation.
pub fn is_npu_shutdown_error(message: &str) -> bool {
    classify_npu_error(message) == NpuFailureKind::Shutdown
}

/// Compute a deterministic, bounded backoff delay (in milliseconds) for
/// `retry_index` with small per-process jitter to prevent lockstep retries.
#[cfg(any(windows, test))]
pub(crate) fn backoff_delay_ms(retry_index: usize, pid: u32) -> u64 {
    let base = NPU_BACKOFF_MS[retry_index.min(NPU_BACKOFF_MS.len() - 1)];
    let jitter = (pid
        .wrapping_mul(31)
        .wrapping_add((retry_index as u32).wrapping_mul(7))
        % 16) as u64;
    base + jitter
}


/// Execute `attempt` with bounded retries and backoff whenever it fails with a
/// transient NPU contention error, aborting immediately whenever
/// `is_cancelled()` becomes `true` (before any attempt, on a shutdown error, or
/// during backoff sleep).
#[cfg(any(windows, test))]
pub(crate) fn retry_on_contention_cancellable<T, C, F, S>(
    max_retries: usize,
    pid: u32,
    mut is_cancelled: C,
    mut sleep_ms: S,
    mut attempt: F,
) -> Result<T, String>
where
    C: FnMut() -> bool,
    F: FnMut() -> Result<T, String>,
    S: FnMut(u64),
{
    let total_attempts = max_retries.saturating_add(1);
    for idx in 0..total_attempts {
        if is_cancelled() {
            return Err("NPU shutdown requested; aborted NPU execution".into());
        }
        match attempt() {
            Ok(value) => return Ok(value),
            Err(error) => {
                if classify_npu_error(&error) != NpuFailureKind::Contention {
                    return Err(error);
                }
                if is_cancelled() {
                    return Err(format!("NPU shutdown requested during retry: {error}"));
                }
                if idx + 1 < total_attempts {
                    sleep_ms(backoff_delay_ms(idx, pid));
                    if is_cancelled() {
                        return Err(format!(
                            "NPU shutdown requested during contention backoff: {error}"
                        ));
                    }
                } else {
                    return Err(format!(
                        "NPU contention after {total_attempts} attempts: {error}"
                    ));
                }
            }
        }
    }
    unreachable!("total_attempts is always >= 1")
}

/// Interpreted result of Win32 `WaitForSingleObject` / `WaitForMultipleObjects`
/// on the named NPU mutex and optional shutdown/cancellation events.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[cfg_attr(not(windows), allow(dead_code))]
pub(crate) enum WaitOutcome {
    /// Calling thread now owns the mutex and MUST call `ReleaseMutex` on drop.
    /// `abandoned` is `true` when `WAIT_ABANDONED` indicates a prior holder
    /// terminated without releasing; Windows still grants full ownership.
    Acquired { abandoned: bool },
    /// Process shutdown or explicit cancellation fired before ownership was
    /// acquired; calling thread does NOT own the mutex and MUST NOT call
    /// `ReleaseMutex`.
    Cancelled,
    /// Wait bound expired; calling thread does NOT own the mutex and MUST NOT
    /// call `ReleaseMutex`.
    TimedOut,
    /// OS wait call failed; calling thread does NOT own the mutex.
    Failed(u32),
}


/// Interpret the return code of Win32 `WaitForMultipleObjects` where
/// `mutex_index` is the slot of `Local\DiscLibraryNpuMutex` and every lower
/// index is a shutdown or cancellation event handle.
#[cfg(any(windows, test))]
pub(crate) fn interpret_multi_wait_result(
    wait_code: u32,
    mutex_index: u32,
    last_error: u32,
) -> WaitOutcome {
    if wait_code == WAIT_TIMEOUT {
        return WaitOutcome::TimedOut;
    }
    if wait_code == WAIT_FAILED {
        return WaitOutcome::Failed(last_error);
    }
    if wait_code == WAIT_OBJECT_0 + mutex_index {
        return WaitOutcome::Acquired { abandoned: false };
    }
    if wait_code == WAIT_ABANDONED + mutex_index {
        return WaitOutcome::Acquired { abandoned: true };
    }
    if wait_code >= WAIT_OBJECT_0 && wait_code < WAIT_OBJECT_0 + mutex_index {
        return WaitOutcome::Cancelled;
    }
    WaitOutcome::Failed(wait_code)
}

pub(crate) fn wait_outcome_to_result(
    outcome: WaitOutcome,
    timeout_ms: u32,
) -> Result<bool, String> {
    match outcome {
        WaitOutcome::Acquired { abandoned } => Ok(abandoned),
        WaitOutcome::Cancelled => Err(format!("NPU shutdown: aborted wait for {NPU_MUTEX_NAME}")),
        WaitOutcome::TimedOut => Err(format!(
            "NPU contention: timed out waiting {timeout_ms} ms for {NPU_MUTEX_NAME}"
        )),
        WaitOutcome::Failed(code) => Err(format!(
            "WaitForSingleObject({NPU_MUTEX_NAME}) failed: {code}"
        )),
    }
}

#[cfg(any(windows, test))]
pub(crate) fn encode_mutex_name_utf16(name: &str) -> Vec<u16> {
    name.encode_utf16().chain([0]).collect()
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum WaitAnyOutcome {
    Primary,
    Cancelled,
    TimedOut,
}

#[cfg(unix)]
mod os_wake {
    use super::WaitAnyOutcome;
    use std::ffi::{c_int, c_short, c_void};
    use std::time::{Duration, Instant};

    /// POSIX `<fcntl.h>` commands and flags.
    const F_GETFD: c_int = 1;
    const F_SETFD: c_int = 2;
    const FD_CLOEXEC: c_int = 1;
    const F_GETFL: c_int = 3;
    const F_SETFL: c_int = 4;
    /// Linux/POSIX `<fcntl.h>` non-blocking flag (`O_NONBLOCK = 0o4000` on Linux x86_64/aarch64).
    #[cfg(target_os = "linux")]
    const O_NONBLOCK: c_int = 0o4000;
    #[cfg(not(target_os = "linux"))]
    const O_NONBLOCK: c_int = 0x0004;
    /// POSIX `<poll.h>` readable event mask (`POLLIN = 0x0001`).
    const POLLIN: c_short = 0x0001;

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct PollFd {
        fd: c_int,
        events: c_short,
        revents: c_short,
    }

    extern "C" {
        fn pipe(fds: *mut c_int) -> c_int;
        fn fcntl(fd: c_int, cmd: c_int, ...) -> c_int;
        fn read(fd: c_int, buf: *mut c_void, count: usize) -> isize;
        fn write(fd: c_int, buf: *const c_void, count: usize) -> isize;
        fn close(fd: c_int) -> c_int;
        fn poll(fds: *mut PollFd, nfds: usize, timeout: c_int) -> c_int;
    }

    pub(super) struct OsWakeSignal {
        read_fd: c_int,
        write_fd: c_int,
    }

    // SAFETY: POSIX pipe file descriptors are thread-safe OS handles owned by
    // this struct and closed once on Drop.
    unsafe impl Send for OsWakeSignal {}
    unsafe impl Sync for OsWakeSignal {}

    impl OsWakeSignal {
        pub(super) fn new() -> Result<Self, String> {
            let mut fds = [-1 as c_int; 2];
            // SAFETY: `fds` is a valid 2-element writable array for `pipe(2)`.
            if unsafe { pipe(fds.as_mut_ptr()) } != 0 {
                return Err(format!(
                    "pipe() for NPU wake signal failed: {}",
                    std::io::Error::last_os_error()
                ));
            }
            for fd in fds {
                // SAFETY: each descriptor is valid and open.
                unsafe {
                    let fd_flags = fcntl(fd, F_GETFD);
                    if fd_flags >= 0 {
                        let _ = fcntl(fd, F_SETFD, fd_flags | FD_CLOEXEC);
                    }
                    let fl_flags = fcntl(fd, F_GETFL);
                    if fl_flags >= 0 {
                        let _ = fcntl(fd, F_SETFL, fl_flags | O_NONBLOCK);
                    }
                }
            }
            Ok(Self {
                read_fd: fds[0],
                write_fd: fds[1],
            })
        }

        pub(super) fn signal(&self) {
            let byte: u8 = 1;
            // SAFETY: `write_fd` is a live non-blocking pipe descriptor.
            unsafe {
                let _ = write(self.write_fd, (&byte as *const u8).cast(), 1);
            }
        }

        pub(super) fn reset(&self) {
            let mut byte = [0u8; 1];
            loop {
                // SAFETY: `read_fd` is a live non-blocking pipe descriptor.
                let n = unsafe { read(self.read_fd, byte.as_mut_ptr().cast(), 1) };
                if n <= 0 {
                    break;
                }
            }
        }

        pub(super) fn raw_wait_fd(&self) -> c_int {
            self.read_fd
        }
    }

    impl Drop for OsWakeSignal {
        fn drop(&mut self) {
            // SAFETY: owned descriptors closed once on Drop.
            unsafe {
                if self.read_fd >= 0 {
                    let _ = close(self.read_fd);
                }
                if self.write_fd >= 0 {
                    let _ = close(self.write_fd);
                }
            }
        }
    }

    pub(super) fn wait_any(
        primary: &OsWakeSignal,
        observe_process_shutdown: bool,
        cancel_signal: Option<&OsWakeSignal>,
        is_cancelled: impl Fn() -> bool,
        timeout: Option<Duration>,
    ) -> WaitAnyOutcome {
        let deadline = timeout.map(|d| Instant::now() + d);
        loop {
            let mut fds = [PollFd {
                fd: -1,
                events: 0,
                revents: 0,
            }; 3];
            let mut count = 0usize;
            fds[count] = PollFd {
                fd: primary.raw_wait_fd(),
                events: POLLIN,
                revents: 0,
            };
            count += 1;
            let cancel_idx = if let Some(sig) = cancel_signal {
                let idx = count;
                fds[count] = PollFd {
                    fd: sig.raw_wait_fd(),
                    events: POLLIN,
                    revents: 0,
                };
                count += 1;
                Some(idx)
            } else {
                None
            };
            let shutdown_idx = if observe_process_shutdown {
                if let Some(sfd) = crate::fs::shutdown_poll_fd() {
                    let idx = count;
                    fds[count] = PollFd {
                        fd: sfd,
                        events: POLLIN,
                        revents: 0,
                    };
                    count += 1;
                    Some(idx)
                } else {
                    None
                }
            } else {
                None
            };

            // Check primary completion first (non-blocking peek) before
            // reporting cancellation so an already-finished call is observed.
            let mut probe = PollFd {
                fd: primary.raw_wait_fd(),
                events: POLLIN,
                revents: 0,
            };
            // SAFETY: `probe` is a valid single-element `pollfd` slice.
            if unsafe { poll(&mut probe, 1, 0) } > 0 && (probe.revents & POLLIN) != 0 {
                return WaitAnyOutcome::Primary;
            }
            if is_cancelled() {
                return WaitAnyOutcome::Cancelled;
            }

            let timeout_ms: c_int = match deadline {
                None => -1,
                Some(dl) => {
                    let remaining = dl.saturating_duration_since(Instant::now());
                    if remaining.is_zero() {
                        return WaitAnyOutcome::TimedOut;
                    }
                    // POSIX `poll(2)` accepts `int timeout >= 0` (`0..=i32::MAX` ms).
                    i32::try_from(remaining.as_millis()).unwrap_or(i32::MAX)
                }
            };

            // SAFETY: `fds[..count]` holds `count` valid open descriptors.
            let rc = unsafe { poll(fds.as_mut_ptr(), count, timeout_ms) };
            if rc > 0 {
                if (fds[0].revents & POLLIN) != 0 {
                    return WaitAnyOutcome::Primary;
                }
                if cancel_idx.is_some_and(|i| (fds[i].revents & POLLIN) != 0)
                    || shutdown_idx.is_some_and(|i| (fds[i].revents & POLLIN) != 0)
                    || is_cancelled()
                {
                    return WaitAnyOutcome::Cancelled;
                }
            } else if rc == 0 {
                return WaitAnyOutcome::TimedOut;
            } else if std::io::Error::last_os_error().kind() != std::io::ErrorKind::Interrupted {
                return if is_cancelled() {
                    WaitAnyOutcome::Cancelled
                } else {
                    WaitAnyOutcome::TimedOut
                };
            }
        }
    }

    pub(super) fn wait_cancel_timeout(
        observe_process_shutdown: bool,
        cancel_signal: Option<&OsWakeSignal>,
        is_cancelled: impl Fn() -> bool,
        timeout: Duration,
    ) -> bool {
        if is_cancelled() {
            return true;
        }
        let deadline = Instant::now() + timeout;
        loop {
            if is_cancelled() {
                return true;
            }
            let remaining = deadline.saturating_duration_since(Instant::now());
            if remaining.is_zero() {
                return is_cancelled();
            }
            let mut fds = [PollFd {
                fd: -1,
                events: 0,
                revents: 0,
            }; 2];
            let mut count = 0usize;
            if let Some(sig) = cancel_signal {
                fds[count] = PollFd {
                    fd: sig.raw_wait_fd(),
                    events: POLLIN,
                    revents: 0,
                };
                count += 1;
            }
            if observe_process_shutdown {
                if let Some(sfd) = crate::fs::shutdown_poll_fd() {
                    fds[count] = PollFd {
                        fd: sfd,
                        events: POLLIN,
                        revents: 0,
                    };
                    count += 1;
                }
            }
            if count == 0 {
                std::thread::sleep(remaining);
                return is_cancelled();
            }
            // POSIX `poll(2)` accepts finite non-negative `int timeout` in
            // `0..=i32::MAX` ms (negative values request an infinite wait).
            let timeout_ms = i32::try_from(remaining.as_millis()).unwrap_or(i32::MAX);
            // SAFETY: `fds[..count]` holds `count` valid open descriptors.
            let rc = unsafe { poll(fds.as_mut_ptr(), count, timeout_ms) };
            if rc > 0 || is_cancelled() {
                return is_cancelled();
            }
            if rc == 0 {
                return is_cancelled();
            }
            if std::io::Error::last_os_error().kind() != std::io::ErrorKind::Interrupted {
                return is_cancelled();
            }
        }
    }
}

#[cfg(windows)]
mod os_wake {
    use super::{WaitAnyOutcome, WAIT_OBJECT_0, WAIT_TIMEOUT};
    use crate::win_kernel::CloseHandle;
    use std::ffi::c_void;
    use std::ptr::{null, null_mut};
    use std::time::Duration;

    /// Win32 `INFINITE` sentinel (`0xFFFF_FFFF`) from `<winbase.h>`.
    const WIN32_INFINITE: u32 = 0xFFFF_FFFF;

    #[link(name = "kernel32")]
    extern "system" {
        fn CreateEventW(
            attrs: *mut c_void,
            manual_reset: i32,
            initial_state: i32,
            name: *const u16,
        ) -> *mut c_void;
        fn SetEvent(handle: *mut c_void) -> i32;
        fn ResetEvent(handle: *mut c_void) -> i32;
        fn WaitForMultipleObjects(
            count: u32,
            handles: *const *mut c_void,
            wait_all: i32,
            millis: u32,
        ) -> u32;
    }

    pub(super) struct OsWakeSignal {
        handle: *mut c_void,
    }

    // SAFETY: Win32 manual-reset Event handles are thread-safe kernel objects
    // owned exclusively by this struct and closed once on Drop.
    unsafe impl Send for OsWakeSignal {}
    unsafe impl Sync for OsWakeSignal {}

    impl OsWakeSignal {
        pub(super) fn new() -> Result<Self, String> {
            // SAFETY: anonymous manual-reset event with default security attributes.
            let handle = unsafe { CreateEventW(null_mut(), 1, 0, null()) };
            if handle.is_null() {
                return Err("CreateEventW for NPU wake signal failed".into());
            }
            Ok(Self { handle })
        }

        pub(super) fn signal(&self) {
            // SAFETY: `self.handle` is a valid owned Win32 Event handle.
            unsafe {
                let _ = SetEvent(self.handle);
            }
        }

        pub(super) fn reset(&self) {
            // SAFETY: `self.handle` is a valid owned Win32 Event handle.
            unsafe {
                let _ = ResetEvent(self.handle);
            }
        }

        pub(super) fn raw_handle(&self) -> *mut c_void {
            self.handle
        }
    }

    impl Drop for OsWakeSignal {
        fn drop(&mut self) {
            if !self.handle.is_null() {
                // SAFETY: `self.handle` is owned here and closed once.
                unsafe {
                    let _ = CloseHandle(self.handle);
                }
                self.handle = null_mut();
            }
        }
    }

    pub(super) fn wait_any(
        primary: &OsWakeSignal,
        observe_process_shutdown: bool,
        cancel_signal: Option<&OsWakeSignal>,
        is_cancelled: impl Fn() -> bool,
        timeout: Option<Duration>,
    ) -> WaitAnyOutcome {
        let mut handles: [*mut c_void; 3] = [null_mut(); 3];
        let mut count = 0u32;
        // Put `primary` at index 0 so Win32 `WaitForMultipleObjects` prefers
        // an already-completed call over a simultaneous shutdown signal.
        handles[count as usize] = primary.raw_handle();
        count += 1;
        if let Some(sig) = cancel_signal {
            handles[count as usize] = sig.raw_handle();
            count += 1;
        }
        if observe_process_shutdown {
            if let Some(ev) = crate::fs::shutdown_event_handle() {
                handles[count as usize] = ev;
                count += 1;
            }
        }
        // Win32 `WaitForMultipleObjects` reserves `INFINITE` (`0xFFFF_FFFF`)
        // for unbounded waits; finite waits stay within `0..=(INFINITE - 1)`.
        let millis = match timeout {
            None => WIN32_INFINITE,
            Some(d) => u32::try_from(d.as_millis())
                .map(|ms| ms.min(WIN32_INFINITE - 1))
                .unwrap_or(WIN32_INFINITE - 1),
        };
        // SAFETY: `handles[..count]` contains valid live Win32 Event handles.
        let code = unsafe { WaitForMultipleObjects(count, handles.as_ptr(), 0, millis) };
        if code == WAIT_OBJECT_0 {
            WaitAnyOutcome::Primary
        } else if code == WAIT_TIMEOUT {
            WaitAnyOutcome::TimedOut
        } else if code > WAIT_OBJECT_0 && code < WAIT_OBJECT_0 + count {
            WaitAnyOutcome::Cancelled
        } else if is_cancelled() {
            WaitAnyOutcome::Cancelled
        } else {
            WaitAnyOutcome::TimedOut
        }
    }
}

#[cfg(not(any(unix, windows)))]
mod os_wake {
    use super::WaitAnyOutcome;
    use std::sync::{Condvar, Mutex};
    use std::time::{Duration, Instant};

    pub(super) struct OsWakeSignal {
        state: Mutex<bool>,
        cvar: Condvar,
    }

    impl OsWakeSignal {
        pub(super) fn new() -> Result<Self, String> {
            Ok(Self {
                state: Mutex::new(false),
                cvar: Condvar::new(),
            })
        }

        pub(super) fn signal(&self) {
            let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
            *st = true;
            self.cvar.notify_all();
        }

        pub(super) fn reset(&self) {
            let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
            *st = false;
        }
    }

    pub(super) fn wait_any(
        primary: &OsWakeSignal,
        _observe_process_shutdown: bool,
        _cancel_signal: Option<&OsWakeSignal>,
        is_cancelled: impl Fn() -> bool,
        timeout: Option<Duration>,
    ) -> WaitAnyOutcome {
        let deadline = timeout.map(|d| Instant::now() + d);
        let mut st = primary.state.lock().unwrap_or_else(|e| e.into_inner());
        loop {
            if *st {
                return WaitAnyOutcome::Primary;
            }
            if is_cancelled() {
                return WaitAnyOutcome::Cancelled;
            }
            // Reuse the existing `NPU_BACKOFF_MS[0]` (25 ms) base contention
            // step on platforms without OS-multiplexed event/pipe handles.
            let step = match deadline {
                Some(dl) => {
                    let rem = dl.saturating_duration_since(Instant::now());
                    if rem.is_zero() {
                        return WaitAnyOutcome::TimedOut;
                    }
                    rem.min(Duration::from_millis(super::NPU_BACKOFF_MS[0]))
                }
                None => Duration::from_millis(super::NPU_BACKOFF_MS[0]),
            };
            let (next, _) = primary
                .cvar
                .wait_timeout(st, step)
                .unwrap_or_else(|e| e.into_inner());
            st = next;
        }
    }
}

struct CancelTokenInner {
    cancelled: AtomicBool,
    observe_process_shutdown: bool,
    wake: os_wake::OsWakeSignal,
}

/// Cooperative cancellation token for NPU lock waits and in-flight NPU calls.
///
/// Use [`NpuCancelToken::process`] for production code (observes both explicit
/// cancellation and process-wide shutdown signals) and
/// [`NpuCancelToken::isolated`] in parallel unit tests so cancelling one test
/// never mutates global process shutdown state.
#[derive(Clone)]
pub struct NpuCancelToken {
    inner: Arc<CancelTokenInner>,
}

impl NpuCancelToken {
    /// Create a cancellation token linked to process-wide shutdown signals
    /// (`SIGINT`/`SIGTERM` on Unix, console ctrl events on Windows, and
    /// `crate::fs::request_shutdown()`).
    pub fn process() -> Result<Self, String> {
        Ok(Self {
            inner: Arc::new(CancelTokenInner {
                cancelled: AtomicBool::new(false),
                observe_process_shutdown: true,
                wake: os_wake::OsWakeSignal::new()?,
            }),
        })
    }

    /// Create an isolated cancellation token that responds only to explicit
    /// `.cancel()` calls without reading global process shutdown state.
    pub fn isolated() -> Result<Self, String> {
        Ok(Self {
            inner: Arc::new(CancelTokenInner {
                cancelled: AtomicBool::new(false),
                observe_process_shutdown: false,
                wake: os_wake::OsWakeSignal::new()?,
            }),
        })
    }

    /// Trigger cancellation and wake all blocked waiters immediately.
    pub fn cancel(&self) {
        self.inner.cancelled.store(true, Ordering::SeqCst);
        self.inner.wake.signal();
    }

    /// Returns `true` if this token was cancelled (or if process shutdown was
    /// requested for process-linked tokens).
    pub fn is_cancelled(&self) -> bool {
        self.inner.cancelled.load(Ordering::Acquire)
            || (self.inner.observe_process_shutdown && crate::fs::shutdown_requested())
    }

    pub(crate) fn observes_process_shutdown(&self) -> bool {
        self.inner.observe_process_shutdown
    }

    fn wake_signal(&self) -> &os_wake::OsWakeSignal {
        &self.inner.wake
    }
}

fn token_or_process_cancelled(cancel: Option<&NpuCancelToken>) -> bool {
    match cancel {
        Some(tok) => tok.is_cancelled(),
        None => crate::fs::shutdown_requested(),
    }
}

fn token_observes_process_shutdown(cancel: Option<&NpuCancelToken>) -> bool {
    match cancel {
        Some(tok) => tok.observes_process_shutdown(),
        None => true,
    }
}

#[cfg(unix)]
pub use unix_lock::NpuSessionLock;
#[cfg(windows)]
pub use win32::NpuSessionLock;

#[cfg(windows)]
mod win32 {
    use super::{
        encode_mutex_name_utf16, interpret_multi_wait_result, token_observes_process_shutdown,
        token_or_process_cancelled, wait_outcome_to_result, NpuCancelToken, NPU_MUTEX_NAME,
        NPU_WAIT_TIMEOUT_MS,
    };
    use crate::win_kernel::CloseHandle;
    use std::ffi::c_void;
    use std::marker::PhantomData;
    use std::ptr::null_mut;

    type Handle = *mut c_void;

    #[link(name = "kernel32")]
    extern "system" {
        fn CreateMutexW(
            mutex_attributes: *mut c_void,
            initial_owner: i32,
            name: *const u16,
        ) -> Handle;
        fn WaitForMultipleObjects(
            count: u32,
            handles: *const Handle,
            wait_all: i32,
            millis: u32,
        ) -> u32;
        fn ReleaseMutex(handle: Handle) -> i32;
        fn GetLastError() -> u32;
    }

    /// Cross-process RAII ownership guard for `Local\DiscLibraryNpuMutex`.
    ///
    /// `!Send` ensures `ReleaseMutex` is always invoked on the exact thread
    /// that acquired ownership via `WaitForMultipleObjects`, as required by Win32.
    pub struct NpuSessionLock {
        handle: Handle,
        abandoned: bool,
        _not_send: PhantomData<*mut ()>,
    }

    impl NpuSessionLock {
        /// Acquire cross-process NPU ownership using the default bounded wait
        /// (`NPU_WAIT_TIMEOUT_MS`), aborting immediately on process shutdown.
        pub fn acquire() -> Result<Self, String> {
            Self::acquire_with_cancel(NPU_WAIT_TIMEOUT_MS, None)
        }

        /// Acquire cross-process NPU ownership with an explicit bounded wait
        /// in milliseconds, aborting immediately on process shutdown.
        pub fn acquire_with_timeout(timeout_ms: u32) -> Result<Self, String> {
            Self::acquire_with_cancel(timeout_ms, None)
        }

        /// Acquire cross-process NPU ownership with an explicit timeout and
        /// optional cancellation token.
        pub fn acquire_with_cancel(
            timeout_ms: u32,
            cancel: Option<&NpuCancelToken>,
        ) -> Result<Self, String> {
            Self::acquire_named(NPU_MUTEX_NAME, timeout_ms, cancel)
        }

        /// Acquire a named Win32 cross-process mutex with shutdown and
        /// cancellation interruption.
        pub fn acquire_named(
            name: &str,
            timeout_ms: u32,
            cancel: Option<&NpuCancelToken>,
        ) -> Result<Self, String> {
            if token_or_process_cancelled(cancel) {
                return Err(format!("NPU shutdown: aborted wait for {name}"));
            }
            let name_wide = encode_mutex_name_utf16(name);
            // SAFETY: `name_wide` is NUL-terminated UTF-16; default security
            // attributes (null) and `initial_owner = FALSE (0)` create or open
            // the session-local named mutex without claiming ownership yet.
            let handle = unsafe { CreateMutexW(null_mut(), 0, name_wide.as_ptr()) };
            if handle.is_null() {
                // SAFETY: `GetLastError` reads the calling thread's error slot.
                let err = unsafe { GetLastError() };
                return Err(format!("CreateMutexW({name}) failed: {err}"));
            }
            let mut wait_handles: [Handle; 3] = [null_mut(); 3];
            let mut count = 0u32;
            if token_observes_process_shutdown(cancel) {
                if let Some(ev) = crate::fs::shutdown_event_handle() {
                    wait_handles[count as usize] = ev;
                    count += 1;
                }
            }
            if let Some(tok) = cancel {
                wait_handles[count as usize] = tok.wake_signal().raw_handle();
                count += 1;
            }
            let mutex_index = count;
            wait_handles[count as usize] = handle;
            count += 1;

            // SAFETY: `wait_handles[..count]` holds live kernel handles;
            // `handle` is owned here and closed on error or Drop.
            let wait_code =
                unsafe { WaitForMultipleObjects(count, wait_handles.as_ptr(), 0, timeout_ms) };
            // SAFETY: `GetLastError` reads the calling thread's error slot.
            let last_error = unsafe { GetLastError() };
            let outcome = interpret_multi_wait_result(wait_code, mutex_index, last_error);
            match wait_outcome_to_result(outcome, timeout_ms) {
                Ok(abandoned) => Ok(Self {
                    handle,
                    abandoned,
                    _not_send: PhantomData,
                }),
                Err(message) => {
                    // Ownership was NOT acquired; close the handle without
                    // calling ReleaseMutex.
                    // SAFETY: `handle` is owned here and closed exactly once.
                    unsafe {
                        let _ = CloseHandle(handle);
                    }
                    Err(message)
                }
            }
        }

        /// Returns `true` if ownership was recovered from a terminated holder
        /// (`WAIT_ABANDONED`).
        pub fn was_abandoned(&self) -> bool {
            self.abandoned
        }
    }

    impl Drop for NpuSessionLock {
        fn drop(&mut self) {
            if !self.handle.is_null() {
                // SAFETY: this thread acquired ownership via WaitForMultipleObjects
                // (WAIT_OBJECT_0 or WAIT_ABANDONED) and `!Send` keeps Drop on
                // the owning thread; release then close the handle once.
                unsafe {
                    let _ = ReleaseMutex(self.handle);
                    let _ = CloseHandle(self.handle);
                }
                self.handle = null_mut();
            }
        }
    }
}

#[cfg(unix)]
mod unix_lock {
    use super::{
        os_wake, token_observes_process_shutdown, token_or_process_cancelled,
        wait_outcome_to_result, NpuCancelToken, WaitOutcome, NPU_BACKOFF_MS, NPU_MUTEX_NAME,
        NPU_WAIT_TIMEOUT_MS,
    };
    use std::ffi::c_int;
    use std::fs::{File, OpenOptions};
    use std::marker::PhantomData;
    use std::os::unix::io::AsRawFd;
    use std::path::{Path, PathBuf};
    use std::time::{Duration, Instant};

    /// BSD / Linux `<sys/file.h>` `flock(2)` operation constants.
    const LOCK_EX: c_int = 2;
    const LOCK_NB: c_int = 4;
    const LOCK_UN: c_int = 8;

    extern "C" {
        fn flock(fd: c_int, operation: c_int) -> c_int;
    }

    /// Default per-host Unix lock file backing `DiscLibraryNpuMutex` inside the
    /// active temporary directory (`TMPDIR` / `std::env::temp_dir()`).
    pub fn default_unix_lock_path() -> PathBuf {
        std::env::temp_dir().join("DiscLibraryNpuMutex.lock")
    }

    /// Cross-process RAII ownership guard for `DiscLibraryNpuMutex` on Unix,
    /// backed by OS `flock(2)` per-open-file-description locking (mutually
    /// excluding both threads in the same process and separate OS processes,
    /// and automatically released by the kernel if a holder terminates).
    pub struct NpuSessionLock {
        file: File,
        _not_send: PhantomData<*mut ()>,
    }

    impl NpuSessionLock {
        /// Acquire cross-process NPU ownership using the default bounded wait
        /// (`NPU_WAIT_TIMEOUT_MS`), aborting immediately on process shutdown.
        pub fn acquire() -> Result<Self, String> {
            Self::acquire_with_cancel(NPU_WAIT_TIMEOUT_MS, None)
        }

        /// Acquire cross-process NPU ownership with an explicit bounded wait
        /// in milliseconds, aborting immediately on process shutdown.
        pub fn acquire_with_timeout(timeout_ms: u32) -> Result<Self, String> {
            Self::acquire_with_cancel(timeout_ms, None)
        }

        /// Acquire cross-process NPU ownership with an explicit timeout and
        /// optional cancellation token.
        pub fn acquire_with_cancel(
            timeout_ms: u32,
            cancel: Option<&NpuCancelToken>,
        ) -> Result<Self, String> {
            Self::acquire_at_path(&default_unix_lock_path(), timeout_ms, cancel)
        }

        /// Acquire cross-process NPU ownership on an explicit lock-file path
        /// (used by isolated multi-process tests so parallel tests never
        /// contend with unrelated sessions).
        pub fn acquire_at_path(
            path: &Path,
            timeout_ms: u32,
            cancel: Option<&NpuCancelToken>,
        ) -> Result<Self, String> {
            if token_or_process_cancelled(cancel) {
                return Err(format!("NPU shutdown: aborted wait for {NPU_MUTEX_NAME}"));
            }
            if let Some(parent) = path.parent() {
                if !parent.as_os_str().is_empty() {
                    let _ = std::fs::create_dir_all(parent);
                }
            }
            let file = OpenOptions::new()
                .read(true)
                .write(true)
                .create(true)
                .truncate(false)
                .open(path)
                .map_err(|e| format!("open({}): {e}", path.display()))?;
            let fd = file.as_raw_fd();
            let deadline = Instant::now() + Duration::from_millis(u64::from(timeout_ms));
            let observe_shutdown = token_observes_process_shutdown(cancel);
            let cancel_sig = cancel.map(NpuCancelToken::wake_signal);
            // Reuse the existing `NPU_BACKOFF_MS[0]` (25 ms) base contention
            // step between non-blocking `flock(2)` re-checks while waking in
            // 0 ms on shutdown or cancellation via `poll(2)`.
            let retry_step = Duration::from_millis(NPU_BACKOFF_MS[0]);

            loop {
                if token_or_process_cancelled(cancel) {
                    return Err(format!("NPU shutdown: aborted wait for {NPU_MUTEX_NAME}"));
                }
                // SAFETY: `fd` is an open file descriptor owned by `file`.
                let rc = unsafe { flock(fd, LOCK_EX | LOCK_NB) };
                if rc == 0 {
                    return Ok(Self {
                        file,
                        _not_send: PhantomData,
                    });
                }
                let err = std::io::Error::last_os_error();
                if err.kind() == std::io::ErrorKind::Interrupted {
                    continue;
                }
                if err.kind() != std::io::ErrorKind::WouldBlock {
                    return Err(format!("flock({NPU_MUTEX_NAME}) failed: {err}"));
                }
                let remaining = deadline.saturating_duration_since(Instant::now());
                if remaining.is_zero() {
                    return wait_outcome_to_result(WaitOutcome::TimedOut, timeout_ms)
                        .map(|_| unreachable!());
                }
                let step = remaining.min(retry_step);
                if os_wake::wait_cancel_timeout(
                    observe_shutdown,
                    cancel_sig,
                    || token_or_process_cancelled(cancel),
                    step,
                ) {
                    return Err(format!("NPU shutdown: aborted wait for {NPU_MUTEX_NAME}"));
                }
            }
        }

        /// Unix `flock(2)` releases locks transparently when a prior holder
        /// exits without an abandoned-state flag.
        pub fn was_abandoned(&self) -> bool {
            false
        }
    }

    impl Drop for NpuSessionLock {
        fn drop(&mut self) {
            // SAFETY: `self.file` holds an active `LOCK_EX` flock; release it
            // explicitly before closing the descriptor.
            unsafe {
                let _ = flock(self.file.as_raw_fd(), LOCK_UN);
            }
        }
    }
}

enum WorkerCommand<Req> {
    Call(Req),
    Close,
}

struct WorkerChannel<Req, Resp> {
    cmd_tx: mpsc::Sender<WorkerCommand<Req>>,
    done_signal: Arc<os_wake::OsWakeSignal>,
    open_slot: Arc<Mutex<Option<Result<(), String>>>>,
    call_slot: Arc<Mutex<Option<Result<Resp, String>>>>,
    close_slot: Arc<Mutex<Option<Result<String, String>>>>,
    worker_cancel: Arc<AtomicBool>,
    join: Option<JoinHandle<()>>,
}

/// Bounded, shutdown-cancellable NPU session runner.
///
/// The caller thread (`!Send`) owns [`NpuSessionLock`] (`Local\DiscLibraryNpuMutex`)
/// and optional [`super::StdoutSilence`], while all blocking NPU driver calls
/// (`open`, `call`, and `close`) execute sequentially on a dedicated worker
/// thread that owns the `!Send` driver state `S`.
///
/// When shutdown or cancellation arrives while any driver call is in flight:
/// 1. The caller wakes immediately (0 ms OS event/pipe wakeup) and sets the
///    worker's cooperative `AtomicBool` cancel flag.
/// 2. The caller waits up to `shutdown_grace` (default [`NPU_SHUTDOWN_GRACE_MS`])
///    for the worker to finish cleanly.
/// 3. If the driver remains blocked past `shutdown_grace`, the caller detaches
///    the worker thread (which owns all input/output buffers — zero
///    use-after-free), records `NPU_DRIVER_DETACHED` for process-linked
///    sessions, and immediately releases `StdoutSilence` and `NpuSessionLock`
///    so the process can exit and another process can acquire
///    `Local\DiscLibraryNpuMutex`.
pub struct NpuBoundedSession<Req: Send + 'static, Resp: Send + 'static> {
    worker: Option<WorkerChannel<Req, Resp>>,
    cancel_token: Option<NpuCancelToken>,
    shutdown_grace: Duration,
    track_global_detach: bool,
    detached: bool,
    // Field drop order enforces strict reverse lock release:
    // `Drop::drop` runs first (closing/detaching `worker`), then
    // `stdout_silence` restores stdout, then `npu_lock` releases
    // `Local\DiscLibraryNpuMutex`.
    stdout_silence: Option<super::StdoutSilence>,
    npu_lock: Option<NpuSessionLock>,
}

impl<Req: Send + 'static, Resp: Send + 'static> NpuBoundedSession<Req, Resp> {
    /// Open a bounded NPU session using an already-acquired `npu_lock` and
    /// optional `stdout_silence` (strict lock order: `npu_lock` acquired first,
    /// `stdout_silence` second).
    #[allow(clippy::too_many_arguments)]
    pub fn open_with_lock<S, OpenFn, HandleFn, CloseFn>(
        npu_lock: NpuSessionLock,
        stdout_silence: Option<super::StdoutSilence>,
        cancel_token: Option<NpuCancelToken>,
        shutdown_grace: Duration,
        track_global_detach: bool,
        open_fn: OpenFn,
        mut handle_fn: HandleFn,
        close_fn: CloseFn,
    ) -> Result<Self, String>
    where
        S: 'static,
        OpenFn: FnOnce(bool, &Arc<AtomicBool>) -> Result<S, String> + Send + 'static,
        HandleFn: FnMut(&mut S, Req, &Arc<AtomicBool>) -> Result<Resp, String> + Send + 'static,
        CloseFn: FnOnce(S, &Arc<AtomicBool>) -> Result<String, String> + Send + 'static,
    {
        if token_or_process_cancelled(cancel_token.as_ref()) {
            drop(stdout_silence);
            drop(npu_lock);
            return Err(format!(
                "NPU shutdown: aborted session open before entering driver; released {NPU_MUTEX_NAME}"
            ));
        }
        if track_global_detach && has_detached_npu_driver() {
            drop(stdout_silence);
            drop(npu_lock);
            return Err(format!(
                "NPU shutdown: previous in-flight NPU driver worker was detached during shutdown; released {NPU_MUTEX_NAME}"
            ));
        }

        let was_abandoned = npu_lock.was_abandoned();
        let done_signal = Arc::new(os_wake::OsWakeSignal::new()?);
        let open_slot: Arc<Mutex<Option<Result<(), String>>>> = Arc::new(Mutex::new(None));
        let call_slot: Arc<Mutex<Option<Result<Resp, String>>>> = Arc::new(Mutex::new(None));
        let close_slot: Arc<Mutex<Option<Result<String, String>>>> = Arc::new(Mutex::new(None));
        let worker_cancel = Arc::new(AtomicBool::new(false));
        let (cmd_tx, cmd_rx) = mpsc::channel::<WorkerCommand<Req>>();

        let w_done = Arc::clone(&done_signal);
        let w_open = Arc::clone(&open_slot);
        let w_call = Arc::clone(&call_slot);
        let w_close = Arc::clone(&close_slot);
        let w_cancel = Arc::clone(&worker_cancel);

        let join = std::thread::Builder::new()
            .name("npu-driver-session".into())
            .spawn(move || {
                let opened = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    open_fn(was_abandoned, &w_cancel)
                }));
                let mut state = match opened {
                    Ok(Ok(s)) => {
                        *w_open.lock().unwrap_or_else(|e| e.into_inner()) = Some(Ok(()));
                        w_done.signal();
                        s
                    }
                    Ok(Err(err)) => {
                        *w_open.lock().unwrap_or_else(|e| e.into_inner()) = Some(Err(err));
                        w_done.signal();
                        return;
                    }
                    Err(_) => {
                        *w_open.lock().unwrap_or_else(|e| e.into_inner()) =
                            Some(Err("NPU driver session open panicked".into()));
                        w_done.signal();
                        return;
                    }
                };

                while let Ok(cmd) = cmd_rx.recv() {
                    match cmd {
                        WorkerCommand::Call(req) => {
                            let res =
                                std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                                    handle_fn(&mut state, req, &w_cancel)
                                }));
                            let reply = match res {
                                Ok(r) => r,
                                Err(_) => Err("NPU driver call panicked".into()),
                            };
                            *w_call.lock().unwrap_or_else(|e| e.into_inner()) = Some(reply);
                            w_done.signal();
                        }
                        WorkerCommand::Close => {
                            let res =
                                std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                                    close_fn(state, &w_cancel)
                                }));
                            let reply = match res {
                                Ok(r) => r,
                                Err(_) => Err("NPU driver teardown panicked".into()),
                            };
                            *w_close.lock().unwrap_or_else(|e| e.into_inner()) = Some(reply);
                            w_done.signal();
                            return;
                        }
                    }
                }
                // Channel closed without explicit `Close`: drop `state` on the
                // worker thread and signal completion.
                let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    let _ = close_fn(state, &w_cancel);
                }));
                w_done.signal();
            })
            .map_err(|e| format!("failed to spawn NPU driver worker thread: {e}"))?;

        let mut session = Self {
            worker: Some(WorkerChannel {
                cmd_tx,
                done_signal,
                open_slot,
                call_slot,
                close_slot,
                worker_cancel,
                join: Some(join),
            }),
            cancel_token,
            shutdown_grace,
            track_global_detach,
            detached: false,
            stdout_silence,
            npu_lock: Some(npu_lock),
        };

        let wait_outcome = session.wait_for_worker_event(None);
        match wait_outcome {
            WaitAnyOutcome::Primary => {
                let res = session
                    .worker
                    .as_ref()
                    .and_then(|w| w.open_slot.lock().unwrap_or_else(|e| e.into_inner()).take())
                    .unwrap_or_else(|| Err("NPU driver open produced no result".into()));
                match res {
                    Ok(()) => Ok(session),
                    Err(err) => {
                        session.join_exited_worker();
                        session.release_locks();
                        Err(err)
                    }
                }
            }
            WaitAnyOutcome::Cancelled | WaitAnyOutcome::TimedOut => {
                let grace_ms = session.shutdown_grace.as_millis();
                let detached = session.abort_in_flight_on_shutdown(true);
                session.release_locks();
                if detached {
                    Err(format!(
                        "NPU shutdown: in-flight NPU session open exceeded {grace_ms} ms shutdown grace; detached blocked driver worker and released {NPU_MUTEX_NAME}"
                    ))
                } else {
                    Err(format!(
                        "NPU shutdown: in-flight NPU session open cancelled cleanly and released {NPU_MUTEX_NAME}"
                    ))
                }
            }
        }
    }

    /// Execute one driver request on the dedicated worker thread, remaining
    /// cancellable and bounded by `shutdown_grace` if shutdown arrives.
    pub fn call(&mut self, req: Req) -> Result<Resp, String> {
        if self.worker.is_none() || self.npu_lock.is_none() {
            return Err("NPU shutdown: session is no longer active".into());
        }
        if token_or_process_cancelled(self.cancel_token.as_ref()) {
            let _ = self.close_or_detach_inner();
            self.release_locks();
            return Err(format!(
                "NPU shutdown: aborted NPU call before dispatch and released {NPU_MUTEX_NAME}"
            ));
        }

        {
            let worker = self.worker.as_ref().expect("worker checked above");
            worker.done_signal.reset();
            *worker.call_slot.lock().unwrap_or_else(|e| e.into_inner()) = None;
            if worker.cmd_tx.send(WorkerCommand::Call(req)).is_err() {
                self.join_exited_worker();
                self.release_locks();
                return Err("NPU driver worker exited unexpectedly".into());
            }
        }

        match self.wait_for_worker_event(None) {
            WaitAnyOutcome::Primary => {
                let res = self
                    .worker
                    .as_ref()
                    .and_then(|w| w.call_slot.lock().unwrap_or_else(|e| e.into_inner()).take())
                    .unwrap_or_else(|| Err("NPU driver call produced no result".into()));
                res
            }
            WaitAnyOutcome::Cancelled | WaitAnyOutcome::TimedOut => {
                let grace_ms = self.shutdown_grace.as_millis();
                let detached = self.abort_in_flight_on_shutdown(false);
                self.release_locks();
                if detached {
                    Err(format!(
                        "NPU shutdown: in-flight NPU call exceeded {grace_ms} ms shutdown grace; detached blocked driver worker and released {NPU_MUTEX_NAME}"
                    ))
                } else {
                    Err(format!(
                        "NPU shutdown: in-flight NPU call cancelled cleanly and released {NPU_MUTEX_NAME}"
                    ))
                }
            }
        }
    }

    /// Tear down the session cleanly (or bound teardown during shutdown) and
    /// release `StdoutSilence` and `NpuSessionLock` immediately.
    pub fn close(mut self) -> Result<String, String> {
        let result = self.close_or_detach_inner();
        self.release_locks();
        result
    }

    /// Returns `true` if a wedged driver worker had to be detached during
    /// shutdown.
    pub fn was_detached(&self) -> bool {
        self.detached
    }

    fn wait_for_worker_event(&self, timeout: Option<Duration>) -> WaitAnyOutcome {
        let Some(worker) = self.worker.as_ref() else {
            return WaitAnyOutcome::Cancelled;
        };
        let observe_shutdown = token_observes_process_shutdown(self.cancel_token.as_ref());
        let cancel_sig = self.cancel_token.as_ref().map(NpuCancelToken::wake_signal);
        os_wake::wait_any(
            &worker.done_signal,
            observe_shutdown,
            cancel_sig,
            || token_or_process_cancelled(self.cancel_token.as_ref()),
            timeout,
        )
    }

    fn wait_primary_only(&self, timeout: Duration) -> bool {
        let Some(worker) = self.worker.as_ref() else {
            return true;
        };
        os_wake::wait_any(&worker.done_signal, false, None, || false, Some(timeout))
            == WaitAnyOutcome::Primary
    }

    fn abort_in_flight_on_shutdown(&mut self, was_opening: bool) -> bool {
        let Some(worker) = self.worker.as_ref() else {
            return self.detached;
        };
        worker.worker_cancel.store(true, Ordering::SeqCst);
        let deadline = Instant::now() + self.shutdown_grace;
        let finished_in_grace = self.wait_primary_only(self.shutdown_grace);
        if !finished_in_grace {
            // Worker is wedged in the NPU driver past the shutdown grace
            // deadline; detach it without blocking. Owned buffers remain alive
            // on the worker thread's stack/heap.
            self.detach_worker();
            return true;
        }
        // Worker finished the in-flight call within the shutdown grace window.
        // If `open` failed, the worker already exited; otherwise ask it to
        // close handles within the remaining grace budget.
        let open_failed = was_opening
            && self
                .worker
                .as_ref()
                .and_then(|w| {
                    w.open_slot
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .as_ref()
                        .map(Result::is_err)
                })
                .unwrap_or(false);
        if open_failed {
            self.join_exited_worker();
            return false;
        }
        let remaining = deadline.saturating_duration_since(Instant::now());
        self.close_within_budget(remaining)
    }

    fn close_within_budget(&mut self, budget: Duration) -> bool {
        let Some(worker) = self.worker.as_ref() else {
            return self.detached;
        };
        worker.worker_cancel.store(true, Ordering::SeqCst);
        worker.done_signal.reset();
        let _ = worker.cmd_tx.send(WorkerCommand::Close);
        if self.wait_primary_only(budget) {
            self.join_exited_worker();
            false
        } else {
            self.detach_worker();
            true
        }
    }

    fn close_or_detach_inner(&mut self) -> Result<String, String> {
        let Some(worker) = self.worker.as_ref() else {
            return Ok(String::new());
        };
        let shutting_down = token_or_process_cancelled(self.cancel_token.as_ref());
        if shutting_down {
            worker.worker_cancel.store(true, Ordering::SeqCst);
        }
        worker.done_signal.reset();
        *worker.close_slot.lock().unwrap_or_else(|e| e.into_inner()) = None;
        if worker.cmd_tx.send(WorkerCommand::Close).is_err() {
            self.join_exited_worker();
            return Ok(String::new());
        }
        if shutting_down {
            if self.wait_primary_only(self.shutdown_grace) {
                let res = self
                    .worker
                    .as_ref()
                    .and_then(|w| {
                        w.close_slot
                            .lock()
                            .unwrap_or_else(|e| e.into_inner())
                            .take()
                    })
                    .unwrap_or_else(|| Ok(String::new()));
                self.join_exited_worker();
                return res;
            }
            let grace_ms = self.shutdown_grace.as_millis();
            self.detach_worker();
            return Err(format!(
                "NPU shutdown: teardown exceeded {grace_ms} ms shutdown grace; detached blocked driver worker and released {NPU_MUTEX_NAME}"
            ));
        }

        match self.wait_for_worker_event(None) {
            WaitAnyOutcome::Primary => {
                let res = self
                    .worker
                    .as_ref()
                    .and_then(|w| {
                        w.close_slot
                            .lock()
                            .unwrap_or_else(|e| e.into_inner())
                            .take()
                    })
                    .unwrap_or_else(|| Ok(String::new()));
                self.join_exited_worker();
                res
            }
            WaitAnyOutcome::Cancelled | WaitAnyOutcome::TimedOut => {
                if let Some(worker) = self.worker.as_ref() {
                    worker.worker_cancel.store(true, Ordering::SeqCst);
                }
                if self.wait_primary_only(self.shutdown_grace) {
                    let res = self
                        .worker
                        .as_ref()
                        .and_then(|w| {
                            w.close_slot
                                .lock()
                                .unwrap_or_else(|e| e.into_inner())
                                .take()
                        })
                        .unwrap_or_else(|| Ok(String::new()));
                    self.join_exited_worker();
                    res
                } else {
                    let grace_ms = self.shutdown_grace.as_millis();
                    self.detach_worker();
                    Err(format!(
                        "NPU shutdown: teardown exceeded {grace_ms} ms shutdown grace; detached blocked driver worker and released {NPU_MUTEX_NAME}"
                    ))
                }
            }
        }
    }

    fn join_exited_worker(&mut self) {
        if let Some(mut worker) = self.worker.take() {
            drop(worker.cmd_tx);
            if let Some(handle) = worker.join.take() {
                let _ = handle.join();
            }
        }
    }

    fn detach_worker(&mut self) {
        self.detached = true;
        if self.track_global_detach {
            NPU_DRIVER_DETACHED.store(true, Ordering::Release);
        }
        if let Some(mut worker) = self.worker.take() {
            // Drop the JoinHandle without joining so the caller unblocks
            // immediately and can release `StdoutSilence` and `NpuSessionLock`.
            let _ = worker.join.take();
        }
    }

    fn release_locks(&mut self) {
        // Strict reverse lock order: restore stdout BEFORE releasing the
        // cross-process NPU mutex.
        let _ = self.stdout_silence.take();
        let _ = self.npu_lock.take();
    }
}

impl<Req: Send + 'static, Resp: Send + 'static> Drop for NpuBoundedSession<Req, Resp> {
    fn drop(&mut self) {
        if self.worker.is_some() {
            let _ = self.close_or_detach_inner();
        }
        self.release_locks();
    }
}

