//! Cross-process Hexagon HTP session serialization and bounded contention
//! retry policy.
//!
//! A system exposes a single Hexagon HTP DSP queue domain. Concurrent
//! processes opening HTP contexts and calling `QnnGraph_execute` simultaneously
//! collide on FastRPC skel `dspqueue` import (`graphExecute=0x178f`,
//! `"Unable to import dspqueue on skel"`). On Windows this module serializes
//! every HTP session from before library/device/context/graph preparation
//! through teardown using the named kernel mutex
//! `Local\DiscLibraryHexagonHtpMutex` with a bounded wait, and retries
//! transient contention errors with bounded exponential backoff before any
//! fallback is allowed.
//!
//! Lock ordering invariant across the compute crate:
//! `HtpSessionLock` MUST always be acquired before `StdoutSilence` (and
//! `StdoutSilence` MUST never be held while waiting on `HtpSessionLock`).

/// Windows named kernel mutex serializing Hexagon HTP sessions across
/// processes in the active logon session.
#[cfg(any(windows, test))]
pub(crate) const HTP_MUTEX_NAME: &str = "Local\\DiscLibraryHexagonHtpMutex";

/// Bounded wait duration for acquiring `HTP_MUTEX_NAME`, in milliseconds.
/// Long enough for 16+ concurrent probe/benchmark processes to queue fairly in
/// FIFO order while guaranteeing a wedged external holder cannot hang forever.
#[cfg(any(windows, test))]
pub(crate) const HTP_WAIT_TIMEOUT_MS: u32 = 30_000;

/// Maximum number of retry attempts after an initial transient HTP contention
/// failure (`HTP_MAX_RETRIES + 1` total attempts).
#[cfg(any(windows, test))]
pub(crate) const HTP_MAX_RETRIES: usize = 6;

/// Progressive base backoff schedule (in milliseconds) between contention
/// retries. Total base sleep across all 6 retries is 1,575 ms.
#[cfg(any(windows, test))]
pub(crate) const HTP_BACKOFF_MS: [u64; HTP_MAX_RETRIES] = [25, 50, 100, 200, 400, 800];

/// Win32 `WaitForSingleObject` return codes.
#[cfg(any(windows, test))]
pub(crate) const WAIT_OBJECT_0: u32 = 0x0000_0000;
#[cfg(any(windows, test))]
pub(crate) const WAIT_ABANDONED: u32 = 0x0000_0080;
#[cfg(any(windows, test))]
pub(crate) const WAIT_TIMEOUT: u32 = 0x0000_0102;
#[cfg(any(windows, test))]
pub(crate) const WAIT_FAILED: u32 = 0xFFFF_FFFF;

/// Classification of an HTP session or execution error.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum HtpFailureKind {
    /// Transient contention with another HTP consumer (e.g. `0x178f` /
    /// `Unable to import dspqueue on skel`, execution contention, or bounded
    /// mutex wait timeout). Eligible for bounded retry and reported as
    /// contention rather than hardware absence if retries/wait are exhausted.
    Contention,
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
        // QNN HTP graph execution aborted / dspqueue skel import contention
        0x178f
            // QNN_GRAPH_ERROR_TIMED_OUT
            | 0x178e
            // QNN_COMMON_ERROR_SYSTEM_COMMUNICATION (FastRPC skel transport)
            | 0x03e9
            // QNN_COMMON_ERROR_RESOURCE_UNAVAILABLE
            | 0x03f3
    )
}

/// Classify an HTP error string into transient contention vs permanent error.
pub(crate) fn classify_htp_error(message: &str) -> HtpFailureKind {
    let lower = message.to_ascii_lowercase();
    let matches_contention = lower.contains("0x178f")
        || lower.contains("0x178e")
        || lower.contains("0x3f3")
        || lower.contains("0x03f3")
        || lower.contains("0x3e9")
        || lower.contains("0x03e9")
        || lower.contains("unable to import dspqueue on skel")
        || lower.contains("failed in execution")
        || lower.contains("htp contention")
        || lower.contains("timed out waiting")
        || lower.contains("resource unavailable")
        || (lower.contains("dspqueue")
            && (lower.contains("err")
                || lower.contains("fail")
                || lower.contains("busy")
                || lower.contains("timeout")));
    if matches_contention {
        HtpFailureKind::Contention
    } else {
        HtpFailureKind::Permanent
    }
}

/// Returns `true` if `message` represents an HTP contention error rather than
/// hardware absence or permanent incompatibility.
pub fn is_htp_contention_error(message: &str) -> bool {
    classify_htp_error(message) == HtpFailureKind::Contention
}

/// Compute a deterministic, bounded backoff delay (in milliseconds) for
/// `retry_index` with small per-process jitter to prevent lockstep retries.
#[cfg(any(windows, test))]
pub(crate) fn backoff_delay_ms(retry_index: usize, pid: u32) -> u64 {
    let base = HTP_BACKOFF_MS[retry_index.min(HTP_BACKOFF_MS.len() - 1)];
    let jitter = (pid
        .wrapping_mul(31)
        .wrapping_add((retry_index as u32).wrapping_mul(7))
        % 16) as u64;
    base + jitter
}

/// Execute `attempt` with bounded retries and backoff whenever it fails with a
/// transient HTP contention error. Permanent failures return immediately with
/// zero retries.
#[cfg(any(windows, test))]
pub(crate) fn retry_on_contention<T, F, S>(
    max_retries: usize,
    pid: u32,
    mut sleep_ms: S,
    mut attempt: F,
) -> Result<T, String>
where
    F: FnMut() -> Result<T, String>,
    S: FnMut(u64),
{
    let total_attempts = max_retries.saturating_add(1);
    for idx in 0..total_attempts {
        match attempt() {
            Ok(value) => return Ok(value),
            Err(error) => {
                if classify_htp_error(&error) != HtpFailureKind::Contention {
                    return Err(error);
                }
                if idx + 1 < total_attempts {
                    sleep_ms(backoff_delay_ms(idx, pid));
                } else {
                    return Err(format!(
                        "HTP contention after {total_attempts} attempts: {error}"
                    ));
                }
            }
        }
    }
    unreachable!("total_attempts is always >= 1")
}

/// Interpreted result of Win32 `WaitForSingleObject` on the named HTP mutex.
#[cfg(any(windows, test))]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum WaitOutcome {
    /// Calling thread now owns the mutex and MUST call `ReleaseMutex` on drop.
    /// `abandoned` is `true` when `WAIT_ABANDONED` indicates a prior holder
    /// terminated without releasing; Windows still grants full ownership.
    Acquired { abandoned: bool },
    /// Wait bound expired; calling thread does NOT own the mutex and MUST NOT
    /// call `ReleaseMutex`.
    TimedOut,
    /// OS wait call failed; calling thread does NOT own the mutex.
    Failed(u32),
}

#[cfg(any(windows, test))]
pub(crate) fn interpret_wait_result(wait_code: u32, last_error: u32) -> WaitOutcome {
    match wait_code {
        WAIT_OBJECT_0 => WaitOutcome::Acquired { abandoned: false },
        WAIT_ABANDONED => WaitOutcome::Acquired { abandoned: true },
        WAIT_TIMEOUT => WaitOutcome::TimedOut,
        WAIT_FAILED => WaitOutcome::Failed(last_error),
        other => WaitOutcome::Failed(other),
    }
}

#[cfg(any(windows, test))]
pub(crate) fn wait_outcome_to_result(outcome: WaitOutcome, timeout_ms: u32) -> Result<bool, String> {
    match outcome {
        WaitOutcome::Acquired { abandoned } => Ok(abandoned),
        WaitOutcome::TimedOut => Err(format!(
            "HTP contention: timed out waiting {timeout_ms} ms for {HTP_MUTEX_NAME}"
        )),
        WaitOutcome::Failed(code) => Err(format!(
            "WaitForSingleObject({HTP_MUTEX_NAME}) failed: {code}"
        )),
    }
}

#[cfg(any(windows, test))]
pub(crate) fn encode_mutex_name_utf16(name: &str) -> Vec<u16> {
    name.encode_utf16().chain([0]).collect()
}

#[cfg(windows)]
pub(crate) use win32::HtpSessionLock;

#[cfg(windows)]
mod win32 {
    use super::{
        encode_mutex_name_utf16, interpret_wait_result, wait_outcome_to_result, HTP_MUTEX_NAME,
        HTP_WAIT_TIMEOUT_MS,
    };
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
        fn WaitForSingleObject(handle: Handle, millis: u32) -> u32;
        fn ReleaseMutex(handle: Handle) -> i32;
        fn CloseHandle(handle: Handle) -> i32;
        fn GetLastError() -> u32;
    }

    /// Cross-process RAII ownership guard for `Local\DiscLibraryHexagonHtpMutex`.
    ///
    /// `!Send` ensures `ReleaseMutex` is always invoked on the exact thread
    /// that acquired ownership via `WaitForSingleObject`, as required by Win32.
    pub(crate) struct HtpSessionLock {
        handle: Handle,
        abandoned: bool,
        _not_send: PhantomData<*mut ()>,
    }

    impl HtpSessionLock {
        /// Acquire cross-process HTP ownership using the default bounded wait
        /// (`HTP_WAIT_TIMEOUT_MS`).
        pub(crate) fn acquire() -> Result<Self, String> {
            Self::acquire_with_timeout(HTP_WAIT_TIMEOUT_MS)
        }

        /// Acquire cross-process HTP ownership with an explicit bounded wait
        /// in milliseconds.
        pub(crate) fn acquire_with_timeout(timeout_ms: u32) -> Result<Self, String> {
            let name_wide = encode_mutex_name_utf16(HTP_MUTEX_NAME);
            // SAFETY: `name_wide` is NUL-terminated UTF-16; default security
            // attributes (null) and `initial_owner = FALSE (0)` create or open
            // the session-local named mutex without claiming ownership yet.
            let handle = unsafe { CreateMutexW(null_mut(), 0, name_wide.as_ptr()) };
            if handle.is_null() {
                // SAFETY: `GetLastError` reads the calling thread's error slot.
                let err = unsafe { GetLastError() };
                return Err(format!("CreateMutexW({HTP_MUTEX_NAME}) failed: {err}"));
            }
            // SAFETY: `handle` is a valid owned mutex handle returned above.
            let wait_code = unsafe { WaitForSingleObject(handle, timeout_ms) };
            // SAFETY: `GetLastError` reads the calling thread's error slot.
            let last_error = unsafe { GetLastError() };
            let outcome = interpret_wait_result(wait_code, last_error);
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
        pub(crate) fn was_abandoned(&self) -> bool {
            self.abandoned
        }
    }

    impl Drop for HtpSessionLock {
        fn drop(&mut self) {
            if !self.handle.is_null() {
                // SAFETY: this thread acquired ownership via WaitForSingleObject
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

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::{Arc, Condvar, Mutex};
    use std::time::{Duration, Instant};

    /// Pure-Rust bounded-wait mutex test double mirroring Win32 named-mutex
    /// semantics (normal acquisition, abandoned recovery, bounded timeout, and
    /// release-on-drop) so contention and lock-ordering invariants are verified
    /// deterministically on Linux as well as Windows.
    struct TestBoundedMutex {
        state: Mutex<TestMutexState>,
        cvar: Condvar,
    }

    struct TestMutexState {
        held: bool,
        abandoned: bool,
    }

    struct TestGuard<'a> {
        owner: &'a TestBoundedMutex,
        abandoned: bool,
        simulate_crash: bool,
    }

    impl TestBoundedMutex {
        fn new() -> Self {
            Self {
                state: Mutex::new(TestMutexState {
                    held: false,
                    abandoned: false,
                }),
                cvar: Condvar::new(),
            }
        }

        fn acquire(&self, timeout: Duration) -> Result<TestGuard<'_>, String> {
            let deadline = Instant::now() + timeout;
            let mut st = self.state.lock().unwrap();
            while st.held {
                let remaining = deadline.saturating_duration_since(Instant::now());
                if remaining.is_zero() {
                    return wait_outcome_to_result(
                        interpret_wait_result(WAIT_TIMEOUT, 0),
                        timeout.as_millis() as u32,
                    )
                    .map(|_| unreachable!());
                }
                let (next, wait) = self.cvar.wait_timeout(st, remaining).unwrap();
                st = next;
                if wait.timed_out() && st.held {
                    return wait_outcome_to_result(
                        interpret_wait_result(WAIT_TIMEOUT, 0),
                        timeout.as_millis() as u32,
                    )
                    .map(|_| unreachable!());
                }
            }
            let code = if st.abandoned {
                st.abandoned = false;
                WAIT_ABANDONED
            } else {
                WAIT_OBJECT_0
            };
            st.held = true;
            let abandoned = wait_outcome_to_result(
                interpret_wait_result(code, 0),
                timeout.as_millis() as u32,
            )?;
            Ok(TestGuard {
                owner: self,
                abandoned,
                simulate_crash: false,
            })
        }
    }

    impl Drop for TestGuard<'_> {
        fn drop(&mut self) {
            let mut st = self.owner.state.lock().unwrap();
            st.held = false;
            if self.simulate_crash {
                st.abandoned = true;
            }
            self.owner.cvar.notify_one();
        }
    }

    #[test]
    fn mutex_name_and_utf16_encoding_match_contract() {
        assert_eq!(HTP_MUTEX_NAME, "Local\\DiscLibraryHexagonHtpMutex");
        assert!(HTP_WAIT_TIMEOUT_MS >= 10_000 && HTP_WAIT_TIMEOUT_MS <= 60_000);
        let wide = encode_mutex_name_utf16(HTP_MUTEX_NAME);
        assert_eq!(*wide.last().unwrap(), 0);
        assert_eq!(
            String::from_utf16(&wide[..wide.len() - 1]).unwrap(),
            HTP_MUTEX_NAME
        );
    }

    #[test]
    fn wait_result_interpreter_handles_normal_abandoned_timeout_and_error() {
        assert_eq!(
            interpret_wait_result(WAIT_OBJECT_0, 0),
            WaitOutcome::Acquired { abandoned: false }
        );
        assert_eq!(
            wait_outcome_to_result(interpret_wait_result(WAIT_OBJECT_0, 0), 30_000),
            Ok(false)
        );

        assert_eq!(
            interpret_wait_result(WAIT_ABANDONED, 0),
            WaitOutcome::Acquired { abandoned: true }
        );
        assert_eq!(
            wait_outcome_to_result(interpret_wait_result(WAIT_ABANDONED, 0), 30_000),
            Ok(true)
        );

        assert_eq!(
            interpret_wait_result(WAIT_TIMEOUT, 0),
            WaitOutcome::TimedOut
        );
        let timeout_err =
            wait_outcome_to_result(interpret_wait_result(WAIT_TIMEOUT, 0), 500).unwrap_err();
        assert!(is_htp_contention_error(&timeout_err), "{timeout_err}");
        assert!(timeout_err.contains("500 ms"), "{timeout_err}");
        assert!(timeout_err.contains(HTP_MUTEX_NAME), "{timeout_err}");

        assert_eq!(
            interpret_wait_result(WAIT_FAILED, 6),
            WaitOutcome::Failed(6)
        );
        let failed_err =
            wait_outcome_to_result(interpret_wait_result(WAIT_FAILED, 6), 500).unwrap_err();
        assert!(!is_htp_contention_error(&failed_err), "{failed_err}");
        assert!(failed_err.contains("6"), "{failed_err}");
    }

    #[test]
    fn contention_classification_matches_dspqueue_0x178f_and_excludes_permanent_errors() {
        assert!(is_contention_status(0x178f));
        assert!(is_contention_status(0x178e));
        assert!(is_contention_status(0x03e9));
        assert!(is_contention_status(0x03f3));
        assert!(!is_contention_status(0));
        assert!(!is_contention_status(0x1774));
        assert!(!is_contention_status(0x03ee));

        for transient in [
            "device bicubic probe failed: package=QnnHtp.dll; graphExecute=0x178f; graphExecute failed with 0x178f",
            "queueMapping: Unable to import dspqueue on skel for priority 0 err = -1 res 1",
            "Graph tile failed in execution with err 6031",
            "HTP contention: timed out waiting 30000 ms for Local\\DiscLibraryHexagonHtpMutex",
            "deviceCreate=0x3f3; deviceCreate failed with 0x3f3",
            "backendCreate=0x3e9; QNN resource unavailable",
            "dspqueue error while queueing execution",
        ] {
            assert_eq!(
                classify_htp_error(transient),
                HtpFailureKind::Contention,
                "expected Contention for: {transient}"
            );
            assert!(is_htp_contention_error(transient));
        }

        for permanent in [
            "NPU unavailable",
            "QNN execution provider unavailable: LoadLibraryExW failed: 126",
            "device returned incorrect denoise impulse response",
            "device bicubic impulse phases failed",
            "invalid NHWC convolution dimensions",
            "graphExecute produced nonfinite FP16 at index 3: 0x7d01",
            "no HTP provider with core API major 2",
            "graphFinalize=0x1774; graphFinalize failed with 0x1774",
        ] {
            assert_eq!(
                classify_htp_error(permanent),
                HtpFailureKind::Permanent,
                "expected Permanent for: {permanent}"
            );
            assert!(!is_htp_contention_error(permanent));
        }
    }

    #[test]
    fn retry_on_contention_recovers_after_transient_0x178f_and_stops_on_permanent() {
        // 1. Transient 0x178f on first two attempts, succeeds on third.
        let mut attempts = 0usize;
        let mut sleeps = Vec::new();
        let value = retry_on_contention(
            HTP_MAX_RETRIES,
            1234,
            |ms| sleeps.push(ms),
            || {
                attempts += 1;
                if attempts <= 2 {
                    Err("graphExecute=0x178f; graphExecute failed with 0x178f".into())
                } else {
                    Ok("verified-htp-output")
                }
            },
        )
        .unwrap();
        assert_eq!(value, "verified-htp-output");
        assert_eq!(attempts, 3);
        assert_eq!(sleeps.len(), 2);
        assert_eq!(sleeps[0], backoff_delay_ms(0, 1234));
        assert_eq!(sleeps[1], backoff_delay_ms(1, 1234));
        assert!(sleeps[1] > sleeps[0]);

        // 2. Permanent error does not retry and sleeps zero times.
        let mut perm_attempts = 0usize;
        let mut perm_sleeps = Vec::new();
        let err = retry_on_contention::<(), _, _>(
            HTP_MAX_RETRIES,
            1234,
            |ms| perm_sleeps.push(ms),
            || {
                perm_attempts += 1;
                Err("device bicubic impulse phases failed".into())
            },
        )
        .unwrap_err();
        assert_eq!(perm_attempts, 1);
        assert!(perm_sleeps.is_empty());
        assert_eq!(err, "device bicubic impulse phases failed");

        // 3. Exhausted contention retries report exact attempt count and stay classified as contention.
        let mut exhausted_attempts = 0usize;
        let mut exhausted_sleeps = Vec::new();
        let err = retry_on_contention::<(), _, _>(
            HTP_MAX_RETRIES,
            42,
            |ms| exhausted_sleeps.push(ms),
            || {
                exhausted_attempts += 1;
                Err("queueMapping: Unable to import dspqueue on skel for priority 0".into())
            },
        )
        .unwrap_err();
        assert_eq!(exhausted_attempts, HTP_MAX_RETRIES + 1);
        assert_eq!(exhausted_sleeps.len(), HTP_MAX_RETRIES);
        assert!(err.contains("HTP contention after 7 attempts"), "{err}");
        assert!(is_htp_contention_error(&err), "{err}");
    }

    #[test]
    fn bounded_mutex_serializes_concurrent_sessions_handles_abandoned_and_times_out() {
        let mutex = Arc::new(TestBoundedMutex::new());

        // 1. Abandoned ownership is recovered cleanly as valid ownership.
        {
            let mut g = mutex.acquire(Duration::from_millis(200)).unwrap();
            assert!(!g.abandoned);
            g.simulate_crash = true;
        }
        {
            let g = mutex.acquire(Duration::from_millis(200)).unwrap();
            assert!(g.abandoned, "WAIT_ABANDONED must be treated as ownership");
        }
        {
            let g = mutex.acquire(Duration::from_millis(200)).unwrap();
            assert!(!g.abandoned, "normal release clears abandoned state");
        }

        // 2. Bounded timeout returns contention error without deadlocking.
        {
            let _held = mutex.acquire(Duration::from_millis(200)).unwrap();
            let other = Arc::clone(&mutex);
            let err = std::thread::spawn(move || other.acquire(Duration::from_millis(30)).err())
                .join()
                .unwrap()
                .expect("contended acquire must time out");
            assert!(is_htp_contention_error(&err), "{err}");
        }

        // 3. 16 concurrent threads serialize strictly (max concurrency == 1)
        //    and compose with StdoutSilence in fixed lock order without deadlock.
        let active = Arc::new(AtomicUsize::new(0));
        let peak = Arc::new(AtomicUsize::new(0));
        let completed = Arc::new(AtomicUsize::new(0));
        std::thread::scope(|scope| {
            for _ in 0..16 {
                let mutex = Arc::clone(&mutex);
                let active = Arc::clone(&active);
                let peak = Arc::clone(&peak);
                let completed = Arc::clone(&completed);
                scope.spawn(move || {
                    for _ in 0..4 {
                        let _htp = mutex.acquire(Duration::from_secs(5)).unwrap();
                        let _silence = crate::compute::StdoutSilence::enter_for(Some("verbose"));
                        let cur = active.fetch_add(1, Ordering::SeqCst) + 1;
                        peak.fetch_max(cur, Ordering::SeqCst);
                        std::thread::sleep(Duration::from_millis(1));
                        active.fetch_sub(1, Ordering::SeqCst);
                        completed.fetch_add(1, Ordering::SeqCst);
                    }
                });
            }
        });
        assert_eq!(peak.load(Ordering::SeqCst), 1, "HTP sessions must never overlap");
        assert_eq!(completed.load(Ordering::SeqCst), 64);
    }
}
