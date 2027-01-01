//! Optional CDSP transport. All reported states come from the installed driver.
//!
//! Probing `libcdsprpc.dll` on Windows runs `LoadLibraryExW`, which acquires
//! the process-wide Windows loader lock (`LdrpLoaderLock`). If the installed
//! DSP driver wedges during library load, an in-process thread cannot be
//! safely abandoned without deadlocking the entire process. Probing therefore
//! runs in an isolated child worker process bounded by [`PROBE_TIMEOUT`],
//! coordinated through single-flight deduplication and a post-failure cooldown
//! ([`PROBE_FAILURE_COOLDOWN`]) so repeated probes never accumulate blocked
//! work and recover automatically once the driver becomes healthy.

#[cfg(any(windows, test))]
use std::collections::hash_map::DefaultHasher;
#[cfg(any(windows, test))]
use std::hash::{Hash, Hasher};
use std::path::Path;
#[cfg(any(windows, test))]
use std::path::PathBuf;
use std::process::{Child, Command, ExitStatus, Stdio};
#[cfg(any(windows, test))]
use std::sync::atomic::AtomicU64;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Condvar, Mutex};
use std::time::{Duration, Instant};

/// Published DSP RPC `remote.h` assigns unsigned-module control request 2.
pub const CDSP_UNSIGNED_MODULE_REQUEST: u32 = 2;

/// Bounded timeout for one isolated DSP probe worker process (`10` seconds).
///
/// Reference: Linux kernel FastRPC DSP driver (`drivers/misc/fastrpc.c`,
/// `fastrpc_wait_for_response`: `wait_for_completion_timeout(&ctx->work, 10 * HZ)`
/// = `10` seconds for DSP invocation completion).
pub const PROBE_TIMEOUT: Duration = Duration::from_secs(10);

/// Cooldown after a timed-out or failing DSP probe before another automatic
/// probe runs for the same driver fingerprint (`60` seconds).
///
/// Reference: WDDM Timeout Detection and Recovery `TdrLimitTime` default
/// (`60` seconds, `HKEY_LOCAL_MACHINE\System\CurrentControlSet\Control\GraphicsDrivers\TdrLimitTime`),
/// the OS driver-recovery window limiting repeated retries against a hung
/// accelerator driver.
pub const PROBE_FAILURE_COOLDOWN: Duration = Duration::from_secs(60);

/// Internal CLI argument identifying an isolated DSP probe worker process.
pub const PROBE_WORKER_ARG: &str = "--disc-signal-probe-worker";

/// Optional sub-mode argument verifying only `libcdsprpc.dll` load health
/// inside the isolated worker process without running the unsigned DSP skeleton.
pub const PROBE_LIBRARY_ONLY_ARG: &str = "--library-only";

const REPORT_HEADER: &str = "DISC_SIGNAL_PROBE_REPORT";
const REPORT_FOOTER: &str = "END_DISC_SIGNAL_PROBE_REPORT";
#[cfg(not(windows))]
const NON_WINDOWS_REASON: &str = "CDSP RPC requires an installed Windows CDSP driver";

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Report {
    pub request: u32,
    pub file: Result<String, String>,
    pub library: Result<String, String>,
    pub shell: Result<String, String>,
    pub session: Result<String, String>,
    pub queue: Result<String, String>,
    pub transport: Result<String, String>,
    pub unsigned: Result<String, String>,
}

impl Report {
    /// Construct a scoped unavailable report where every stage reports `reason`.
    pub fn unavailable(reason: String) -> Self {
        Self {
            request: CDSP_UNSIGNED_MODULE_REQUEST,
            file: Err(reason.clone()),
            library: Err(reason.clone()),
            shell: Err(reason.clone()),
            session: Err(reason.clone()),
            queue: Err(reason.clone()),
            transport: Err(reason.clone()),
            unsigned: Err(reason),
        }
    }

    /// Construct a scoped unavailable report preserving pre-load `file` and
    /// `shell` filesystem checks while reporting `reason` for library load and
    /// downstream DSP execution stages.
    pub fn load_unavailable(
        file: Result<String, String>,
        shell: Result<String, String>,
        reason: String,
    ) -> Self {
        Self {
            request: CDSP_UNSIGNED_MODULE_REQUEST,
            file,
            library: Err(reason.clone()),
            shell,
            session: Err(reason.clone()),
            queue: Err(reason.clone()),
            transport: Err(reason.clone()),
            unsigned: Err(reason),
        }
    }
}

/// Passive snapshot of the latest published DSP probe state.
#[derive(Clone, Debug)]
pub struct ProbeSnapshot {
    pub report: Option<Report>,
    pub age: Option<Duration>,
    pub source: &'static str,
    pub refresh_error: Option<String>,
    pub refreshing: bool,
}

/// Timing configuration for [`ProbeCoordinator`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ProbeConfig {
    pub timeout: Duration,
    pub failure_cooldown: Duration,
}

impl Default for ProbeConfig {
    fn default() -> Self {
        Self {
            timeout: PROBE_TIMEOUT,
            failure_cooldown: PROBE_FAILURE_COOLDOWN,
        }
    }
}

struct ProbeState {
    in_flight: bool,
    generation: u64,
    report: Option<Report>,
    published_at: Option<Instant>,
    retry_after: Option<Instant>,
    refresh_error: Option<String>,
    fingerprint: Option<u64>,
}

impl ProbeState {
    const fn empty() -> Self {
        Self {
            in_flight: false,
            generation: 0,
            report: None,
            published_at: None,
            retry_after: None,
            refresh_error: None,
            fingerprint: None,
        }
    }
}

/// Single-flight, cooldown-bounded coordinator for isolated DSP probes.
///
/// Guarantees that concurrent callers share one in-flight isolated worker,
/// sequential callers within `failure_cooldown` reuse the scoped failure
/// report without accumulating blocked workers, and recovery runs automatically
/// once the driver fingerprint changes, the cooldown expires, or an explicit
/// refresh is requested.
pub struct ProbeCoordinator {
    state: Mutex<ProbeState>,
    cvar: Condvar,
}

impl ProbeCoordinator {
    pub const fn new() -> Self {
        Self {
            state: Mutex::new(ProbeState::empty()),
            cvar: Condvar::new(),
        }
    }

    pub fn snapshot(&self) -> ProbeSnapshot {
        let guard = self
            .state
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        ProbeSnapshot {
            report: guard.report.clone(),
            age: guard.published_at.map(|at| at.elapsed()),
            source: "signal probe",
            refresh_error: guard.refresh_error.clone(),
            refreshing: guard.in_flight,
        }
    }

    pub fn cached_report(&self) -> Option<Report> {
        let guard = self
            .state
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        guard.report.clone()
    }

    pub fn reset(&self) {
        let mut guard = self
            .state
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        *guard = ProbeState::empty();
        self.cvar.notify_all();
    }

    pub fn probe_with<F>(
        &self,
        config: ProbeConfig,
        fingerprint: u64,
        force_refresh: bool,
        run: F,
    ) -> Report
    where
        F: FnOnce(Duration) -> Report,
    {
        let mut guard = self
            .state
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        loop {
            if !force_refresh {
                if let Some(ref report) = guard.report {
                    if guard.fingerprint == Some(fingerprint) {
                        if report.unsigned.is_ok() {
                            return report.clone();
                        }
                        if guard
                            .retry_after
                            .is_some_and(|until| Instant::now() < until)
                        {
                            return report.clone();
                        }
                    }
                }
            }

            if guard.in_flight {
                let start_gen = guard.generation;
                while guard.in_flight && guard.generation == start_gen {
                    guard = self
                        .cvar
                        .wait(guard)
                        .unwrap_or_else(|poisoned| poisoned.into_inner());
                }
                if let Some(ref report) = guard.report {
                    return report.clone();
                }
                continue;
            }

            guard.in_flight = true;
            drop(guard);

            struct PanicCleanup<'a> {
                coord: &'a ProbeCoordinator,
                committed: bool,
            }
            impl Drop for PanicCleanup<'_> {
                fn drop(&mut self) {
                    if !self.committed {
                        let mut state = self
                            .coord
                            .state
                            .lock()
                            .unwrap_or_else(|poisoned| poisoned.into_inner());
                        state.in_flight = false;
                        state.generation = state.generation.wrapping_add(1);
                        state.refresh_error =
                            Some("CDSP isolated probe panicked; DSP unavailable".to_string());
                        self.coord.cvar.notify_all();
                    }
                }
            }

            let mut cleanup = PanicCleanup {
                coord: self,
                committed: false,
            };
            let report = run(config.timeout);

            let mut state = self
                .state
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            let now = Instant::now();
            state.in_flight = false;
            state.generation = state.generation.wrapping_add(1);
            state.published_at = Some(now);
            state.fingerprint = Some(fingerprint);
            if report.unsigned.is_ok() {
                state.retry_after = None;
                state.refresh_error = None;
            } else {
                state.retry_after = Some(now + config.failure_cooldown);
                state.refresh_error = report.unsigned.as_ref().err().cloned();
            }
            state.report = Some(report.clone());
            cleanup.committed = true;
            self.cvar.notify_all();
            return report;
        }
    }
}

impl Default for ProbeCoordinator {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(any(windows, test))]
struct LibraryPreflightState {
    in_flight: bool,
    generation: u64,
    result: Option<Result<(), String>>,
    retry_after: Option<Instant>,
    fingerprint: Option<u64>,
}

#[cfg(any(windows, test))]
impl LibraryPreflightState {
    const fn empty() -> Self {
        Self {
            in_flight: false,
            generation: 0,
            result: None,
            retry_after: None,
            fingerprint: None,
        }
    }
}

/// Single-flight, cooldown-bounded coordinator for verifying that
/// `libcdsprpc.dll` loads cleanly in an isolated child worker before any
/// in-process `LoadLibraryExW` call (including NPU provider loading).
#[cfg(any(windows, test))]
struct LibraryPreflightCoordinator {
    state: Mutex<LibraryPreflightState>,
    cvar: Condvar,
}

#[cfg(any(windows, test))]
impl LibraryPreflightCoordinator {
    const fn new() -> Self {
        Self {
            state: Mutex::new(LibraryPreflightState::empty()),
            cvar: Condvar::new(),
        }
    }

    #[cfg(windows)]
    fn record(&self, fingerprint: u64, result: Result<(), String>, cooldown: Duration) {
        let mut guard = self
            .state
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let now = Instant::now();
        guard.fingerprint = Some(fingerprint);
        guard.retry_after = if result.is_ok() {
            None
        } else {
            Some(now + cooldown)
        };
        guard.result = Some(result);
        guard.generation = guard.generation.wrapping_add(1);
        self.cvar.notify_all();
    }

    fn verify_with<F>(&self, config: ProbeConfig, fingerprint: u64, run: F) -> Result<(), String>
    where
        F: FnOnce(Duration) -> Result<(), String>,
    {
        let mut guard = self
            .state
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        loop {
            if let Some(ref cached) = guard.result {
                if guard.fingerprint == Some(fingerprint) {
                    if cached.is_ok() {
                        return Ok(());
                    }
                    if guard
                        .retry_after
                        .is_some_and(|until| Instant::now() < until)
                    {
                        return cached.clone();
                    }
                }
            }

            if guard.in_flight {
                let start_gen = guard.generation;
                while guard.in_flight && guard.generation == start_gen {
                    guard = self
                        .cvar
                        .wait(guard)
                        .unwrap_or_else(|poisoned| poisoned.into_inner());
                }
                if let Some(ref cached) = guard.result {
                    return cached.clone();
                }
                continue;
            }

            guard.in_flight = true;
            drop(guard);

            struct PanicCleanup<'a> {
                coord: &'a LibraryPreflightCoordinator,
                committed: bool,
            }
            impl Drop for PanicCleanup<'_> {
                fn drop(&mut self) {
                    if !self.committed {
                        let mut state = self
                            .coord
                            .state
                            .lock()
                            .unwrap_or_else(|poisoned| poisoned.into_inner());
                        state.in_flight = false;
                        state.generation = state.generation.wrapping_add(1);
                        self.coord.cvar.notify_all();
                    }
                }
            }

            let mut cleanup = PanicCleanup {
                coord: self,
                committed: false,
            };
            let outcome = run(config.timeout);

            let mut state = self
                .state
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            let now = Instant::now();
            state.in_flight = false;
            state.generation = state.generation.wrapping_add(1);
            state.fingerprint = Some(fingerprint);
            state.retry_after = if outcome.is_ok() {
                None
            } else {
                Some(now + config.failure_cooldown)
            };
            state.result = Some(outcome.clone());
            cleanup.committed = true;
            self.cvar.notify_all();
            return outcome;
        }
    }
}

static SIGNAL_PROBE: ProbeCoordinator = ProbeCoordinator::new();
#[cfg(windows)]
static LIBRARY_PREFLIGHT: LibraryPreflightCoordinator = LibraryPreflightCoordinator::new();
static REFRESH_THREAD_ACTIVE: AtomicBool = AtomicBool::new(false);
#[cfg(any(windows, test))]
static TEMP_FILE_SEQ: AtomicU64 = AtomicU64::new(0);

fn encode_hex(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        out.push(HEX[(b >> 4) as usize] as char);
        out.push(HEX[(b & 0x0f) as usize] as char);
    }
    out
}

fn decode_hex_nibble(byte: u8) -> Result<u8, String> {
    match byte {
        b'0'..=b'9' => Ok(byte - b'0'),
        b'a'..=b'f' => Ok(byte - b'a' + 10),
        b'A'..=b'F' => Ok(byte - b'A' + 10),
        _ => Err("invalid hex digit in isolated probe report".to_string()),
    }
}

fn decode_hex(text: &str) -> Result<Vec<u8>, String> {
    let bytes = text.as_bytes();
    if bytes.len() % 2 != 0 {
        return Err("odd hex length in isolated probe report".to_string());
    }
    let mut out = Vec::with_capacity(bytes.len() / 2);
    for pair in bytes.chunks_exact(2) {
        let hi = decode_hex_nibble(pair[0])?;
        let lo = decode_hex_nibble(pair[1])?;
        out.push((hi << 4) | lo);
    }
    Ok(out)
}

fn encode_result_field(value: &Result<String, String>) -> String {
    match value {
        Ok(text) => format!("ok:{}", encode_hex(text.as_bytes())),
        Err(text) => format!("err:{}", encode_hex(text.as_bytes())),
    }
}

fn decode_result_field(raw: &str) -> Result<Result<String, String>, String> {
    let (tag, payload) = raw
        .split_once(':')
        .ok_or_else(|| "missing result tag in isolated probe report".to_string())?;
    let decoded = decode_hex(payload)?;
    let text = String::from_utf8(decoded)
        .map_err(|_| "invalid UTF-8 in isolated probe report".to_string())?;
    match tag {
        "ok" => Ok(Ok(text)),
        "err" => Ok(Err(text)),
        _ => Err("unknown result tag in isolated probe report".to_string()),
    }
}

/// Encode a [`Report`] into the deterministic text wire format exchanged
/// between the isolated probe worker and its parent process.
pub fn encode_report(report: &Report) -> String {
    format!(
        "{REPORT_HEADER}\nrequest={}\nfile={}\nlibrary={}\nshell={}\nsession={}\nqueue={}\ntransport={}\nunsigned={}\n{REPORT_FOOTER}\n",
        report.request,
        encode_result_field(&report.file),
        encode_result_field(&report.library),
        encode_result_field(&report.shell),
        encode_result_field(&report.session),
        encode_result_field(&report.queue),
        encode_result_field(&report.transport),
        encode_result_field(&report.unsigned),
    )
}

/// Decode a [`Report`] produced by [`encode_report`].
pub fn decode_report(text: &str) -> Result<Report, String> {
    let mut lines = text.lines();
    if lines.next() != Some(REPORT_HEADER) {
        return Err("missing header in isolated probe report".to_string());
    }
    let mut request: Option<u32> = None;
    let mut file: Option<Result<String, String>> = None;
    let mut library: Option<Result<String, String>> = None;
    let mut shell: Option<Result<String, String>> = None;
    let mut session: Option<Result<String, String>> = None;
    let mut queue: Option<Result<String, String>> = None;
    let mut transport: Option<Result<String, String>> = None;
    let mut unsigned: Option<Result<String, String>> = None;
    let mut saw_footer = false;
    for line in lines {
        if line == REPORT_FOOTER {
            saw_footer = true;
            break;
        }
        let (key, val) = line
            .split_once('=')
            .ok_or_else(|| "malformed line in isolated probe report".to_string())?;
        match key {
            "request" => {
                request = Some(
                    val.parse::<u32>()
                        .map_err(|_| "invalid request id in isolated probe report".to_string())?,
                );
            }
            "file" => file = Some(decode_result_field(val)?),
            "library" => library = Some(decode_result_field(val)?),
            "shell" => shell = Some(decode_result_field(val)?),
            "session" => session = Some(decode_result_field(val)?),
            "queue" => queue = Some(decode_result_field(val)?),
            "transport" => transport = Some(decode_result_field(val)?),
            "unsigned" => unsigned = Some(decode_result_field(val)?),
            _ => return Err(format!("unknown field {key:?} in isolated probe report")),
        }
    }
    if !saw_footer {
        return Err("truncated isolated probe report".to_string());
    }
    Ok(Report {
        request: request.ok_or("missing request in isolated probe report")?,
        file: file.ok_or("missing file in isolated probe report")?,
        library: library.ok_or("missing library in isolated probe report")?,
        shell: shell.ok_or("missing shell in isolated probe report")?,
        session: session.ok_or("missing session in isolated probe report")?,
        queue: queue.ok_or("missing queue in isolated probe report")?,
        transport: transport.ok_or("missing transport in isolated probe report")?,
        unsigned: unsigned.ok_or("missing unsigned in isolated probe report")?,
    })
}

fn encode_library_result(res: &Result<(), String>) -> String {
    match res {
        Ok(()) => format!("{REPORT_HEADER}\nlibrary=ok\n{REPORT_FOOTER}\n"),
        Err(err) => format!(
            "{REPORT_HEADER}\nlibrary=err:{}\n{REPORT_FOOTER}\n",
            encode_hex(err.as_bytes())
        ),
    }
}

#[cfg(any(windows, test))]
fn decode_library_result(text: &str) -> Result<Result<(), String>, String> {
    let mut lines = text.lines();
    if lines.next() != Some(REPORT_HEADER) {
        return Err("missing header in isolated library probe".to_string());
    }
    let line = lines
        .next()
        .ok_or_else(|| "missing library status in isolated library probe".to_string())?;
    let footer = lines
        .next()
        .ok_or_else(|| "truncated isolated library probe".to_string())?;
    if footer != REPORT_FOOTER {
        return Err("invalid footer in isolated library probe".to_string());
    }
    if line == "library=ok" {
        return Ok(Ok(()));
    }
    let payload = line
        .strip_prefix("library=err:")
        .ok_or_else(|| "malformed library status in isolated library probe".to_string())?;
    let bytes = decode_hex(payload)?;
    let reason = String::from_utf8(bytes)
        .map_err(|_| "invalid UTF-8 in isolated library probe".to_string())?;
    Ok(Err(reason))
}

#[cfg(any(windows, test))]
struct TempResultFile {
    path: PathBuf,
}

#[cfg(any(windows, test))]
impl TempResultFile {
    fn new(tag: &str) -> Self {
        let seq = TEMP_FILE_SEQ.fetch_add(1, Ordering::Relaxed);
        let pid = std::process::id();
        let path = std::env::temp_dir().join(format!("disc-signal-{tag}-{pid}-{seq}.txt"));
        Self { path }
    }

    fn path(&self) -> &Path {
        &self.path
    }
}

#[cfg(any(windows, test))]
impl Drop for TempResultFile {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.path);
    }
}

#[cfg(windows)]
fn wait_child_bounded(child: &mut Child, timeout: Duration) -> Result<Option<ExitStatus>, String> {
    use std::ffi::c_void;
    use std::os::windows::io::AsRawHandle;

    // Published OS kernel `WaitForSingleObject` return codes (`winbase.h` /
    // `winerror.h`) and finite wait ceiling: `INFINITE` is `0xFFFF_FFFF`
    // (`u32::MAX`), so `u32::MAX - 1` (`0xFFFF_FFFE` ms) is the largest finite
    // millisecond timeout accepted by `WaitForSingleObject`.
    const WAIT_OBJECT_0: u32 = 0x0000_0000;
    const WAIT_TIMEOUT: u32 = 0x0000_0102;
    const MAX_FINITE_WAIT_MS: u32 = u32::MAX - 1;

    #[link(name = "kernel32")]
    extern "system" {
        fn WaitForSingleObject(handle: *mut c_void, millis: u32) -> u32;
    }

    let millis = u32::try_from(timeout.as_millis()).unwrap_or(MAX_FINITE_WAIT_MS);
    let wait_ms = if millis == u32::MAX {
        MAX_FINITE_WAIT_MS
    } else {
        millis
    };
    // SAFETY: `child.as_raw_handle()` is a live process handle owned by `child`
    // for the duration of this call.
    let code = unsafe { WaitForSingleObject(child.as_raw_handle().cast(), wait_ms) };
    match code {
        WAIT_OBJECT_0 => child
            .wait()
            .map(Some)
            .map_err(|err| format!("failed to collect isolated DSP probe worker status: {err}")),
        WAIT_TIMEOUT => Ok(None),
        other => Err(format!(
            "WaitForSingleObject on isolated DSP probe worker failed: {other:#x}"
        )),
    }
}

#[cfg(unix)]
fn wait_child_bounded(child: &mut Child, timeout: Duration) -> Result<Option<ExitStatus>, String> {
    use std::io::Read;
    use std::os::unix::io::AsRawFd;

    #[repr(C)]
    struct PollFd {
        fd: i32,
        events: i16,
        revents: i16,
    }

    // POSIX <poll.h> event masks.
    const POLLIN: i16 = 0x0001;
    const POLLERR: i16 = 0x0008;
    const POLLHUP: i16 = 0x0010;
    const POLLNVAL: i16 = 0x0020;

    #[allow(clashing_extern_declarations)]
    extern "C" {
        fn poll(fds: *mut PollFd, nfds: usize, timeout: i32) -> i32;
        #[cfg(target_os = "linux")]
        fn syscall(number: i64, ...) -> i64;
        #[cfg(target_os = "linux")]
        fn close(fd: i32) -> i32;
    }

    let deadline = Instant::now() + timeout;

    #[cfg(target_os = "linux")]
    {
        // Linux generic syscall table (<asm-generic/unistd.h>): SYS_pidfd_open = 434.
        const SYS_PIDFD_OPEN: i64 = 434;
        let pid = child.id() as i64;
        // SAFETY: `pidfd_open(pid, 0)` returns a new file descriptor or -1 on error.
        let pidfd = unsafe { syscall(SYS_PIDFD_OPEN, pid, 0i64) };
        if pidfd >= 0 {
            struct FdGuard(i32);
            impl Drop for FdGuard {
                fn drop(&mut self) {
                    // SAFETY: `self.0` is an owned file descriptor returned by `pidfd_open`.
                    unsafe {
                        let _ = close(self.0);
                    }
                }
            }
            let _fd_guard = FdGuard(pidfd as i32);
            loop {
                let remaining = deadline.saturating_duration_since(Instant::now());
                if remaining.is_zero() {
                    return child.try_wait().map_err(|err| {
                        format!("failed to check isolated DSP probe worker status: {err}")
                    });
                }
                // POSIX `poll(2)` accepts `int` milliseconds (`0..=i32::MAX`);
                // `1` is the smallest positive millisecond wait distinct from immediate poll `0`.
                let wait_ms = i32::try_from(remaining.as_millis().max(1)).unwrap_or(i32::MAX);
                let mut pfd = PollFd {
                    fd: pidfd as i32,
                    events: POLLIN,
                    revents: 0,
                };
                // SAFETY: `pfd` points to a single valid `PollFd` entry.
                let rc = unsafe { poll(&mut pfd, 1, wait_ms) };
                if rc > 0 {
                    return child.wait().map(Some).map_err(|err| {
                        format!("failed to collect isolated DSP probe worker status: {err}")
                    });
                }
                if rc == 0 {
                    return child.try_wait().map_err(|err| {
                        format!("failed to check isolated DSP probe worker status: {err}")
                    });
                }
                let err = std::io::Error::last_os_error();
                if err.kind() == std::io::ErrorKind::Interrupted {
                    continue;
                }
                return Err(format!("poll on isolated DSP probe worker failed: {err}"));
            }
        }
    }

    // Fallback for non-Linux Unix or kernels without pidfd_open: monitor the
    // child's exit-sentinel stdout pipe via POSIX poll(2).
    // Buffer size matches Linux/POSIX PIPE_BUF (4096 bytes, <linux/limits.h>).
    const POSIX_PIPE_BUF: usize = 4096;
    let mut sentinel = child.stdout.take();
    if let Some(ref mut pipe) = sentinel {
        let fd = pipe.as_raw_fd();
        let mut drain = [0u8; POSIX_PIPE_BUF];
        loop {
            if let Some(status) = child
                .try_wait()
                .map_err(|err| format!("failed to check isolated DSP probe worker status: {err}"))?
            {
                return Ok(Some(status));
            }
            let remaining = deadline.saturating_duration_since(Instant::now());
            if remaining.is_zero() {
                return Ok(None);
            }
            // POSIX `poll(2)` accepts `int` milliseconds (`0..=i32::MAX`);
            // `1` is the smallest positive millisecond wait distinct from immediate poll `0`.
            let wait_ms = i32::try_from(remaining.as_millis().max(1)).unwrap_or(i32::MAX);
            let mut pfd = PollFd {
                fd,
                events: POLLIN,
                revents: 0,
            };
            // SAFETY: `pfd` points to a single valid `PollFd` entry for `pipe`.
            let rc = unsafe { poll(&mut pfd, 1, wait_ms) };
            if rc == 0 {
                return child.try_wait().map_err(|err| {
                    format!("failed to check isolated DSP probe worker status: {err}")
                });
            }
            if rc < 0 {
                let err = std::io::Error::last_os_error();
                if err.kind() == std::io::ErrorKind::Interrupted {
                    continue;
                }
                return Err(format!(
                    "poll on isolated DSP probe sentinel pipe failed: {err}"
                ));
            }
            if (pfd.revents & POLLIN) != 0 {
                match pipe.read(&mut drain) {
                    Ok(0) => {
                        if let Some(status) = child.try_wait().map_err(|err| {
                            format!("failed to check isolated DSP probe worker status: {err}")
                        })? {
                            return Ok(Some(status));
                        }
                        break;
                    }
                    Ok(_) => continue,
                    Err(err) if err.kind() == std::io::ErrorKind::Interrupted => continue,
                    Err(_) => break,
                }
            }
            if (pfd.revents & (POLLHUP | POLLERR | POLLNVAL)) != 0 {
                if let Some(status) = child.try_wait().map_err(|err| {
                    format!("failed to check isolated DSP probe worker status: {err}")
                })? {
                    return Ok(Some(status));
                }
                break;
            }
        }
    }
    child
        .try_wait()
        .map_err(|err| format!("failed to check isolated DSP probe worker status: {err}"))
}

fn terminate_and_reap(child: &mut Child) {
    let _ = child.kill();
    let _ = child.wait();
}

fn spawn_and_wait_with<W>(
    cmd: &mut Command,
    timeout: Duration,
    label: &str,
    wait: W,
) -> Result<ExitStatus, String>
where
    W: FnOnce(&mut Child, Duration) -> Result<Option<ExitStatus>, String>,
{
    cmd.stdin(Stdio::null()).stderr(Stdio::null());
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        // Published OS process creation flag `CREATE_NO_WINDOW` (`0x0800_0000`, `winbase.h`).
        const CREATE_NO_WINDOW: u32 = 0x0800_0000;
        cmd.stdout(Stdio::null()).creation_flags(CREATE_NO_WINDOW);
    }
    #[cfg(unix)]
    {
        cmd.stdout(Stdio::piped());
    }
    let mut child = cmd
        .spawn()
        .map_err(|err| format!("failed to launch isolated {label} worker: {err}"))?;

    struct ChildCleanupGuard<'a> {
        child: &'a mut Child,
        reaped: bool,
    }
    impl Drop for ChildCleanupGuard<'_> {
        fn drop(&mut self) {
            if !self.reaped {
                terminate_and_reap(self.child);
            }
        }
    }

    let mut guard = ChildCleanupGuard {
        child: &mut child,
        reaped: false,
    };
    match wait(guard.child, timeout) {
        Ok(Some(status)) => {
            guard.reaped = true;
            Ok(status)
        }
        Ok(None) => {
            drop(guard);
            Err(format!(
                "CDSP {label} timed out after {} ms in isolated worker; DSP unavailable",
                timeout.as_millis()
            ))
        }
        Err(err) => {
            drop(guard);
            Err(format!(
                "CDSP {label} wait failed in isolated worker ({err}); DSP unavailable"
            ))
        }
    }
}

fn spawn_and_wait_isolated(
    cmd: &mut Command,
    timeout: Duration,
    label: &str,
) -> Result<ExitStatus, String> {
    spawn_and_wait_with(cmd, timeout, label, wait_child_bounded)
}

/// Run an isolated child process that writes an encoded [`Report`] to
/// `result_path`, terminating and reaping the child if `timeout` elapses.
pub fn run_isolated_child_probe(
    cmd: &mut Command,
    result_path: &Path,
    timeout: Duration,
) -> Result<Report, String> {
    let status = spawn_and_wait_isolated(cmd, timeout, "driver probe")?;
    if !status.success() {
        return Err(format!(
            "CDSP isolated probe worker exited abnormally ({status}); DSP unavailable"
        ));
    }
    let raw = std::fs::read_to_string(result_path).map_err(|err| {
        format!("CDSP isolated probe worker produced no readable report ({err}); DSP unavailable")
    })?;
    decode_report(&raw).map_err(|err| {
        format!("CDSP isolated probe worker produced an invalid report ({err}); DSP unavailable")
    })
}

#[cfg(any(windows, test))]
fn run_isolated_library_probe(
    cmd: &mut Command,
    result_path: &Path,
    timeout: Duration,
) -> Result<(), String> {
    let status = spawn_and_wait_isolated(cmd, timeout, "driver library load")?;
    if !status.success() {
        return Err(format!(
            "CDSP isolated library probe worker exited abnormally ({status}); DSP unavailable"
        ));
    }
    let raw = std::fs::read_to_string(result_path).map_err(|err| {
        format!(
            "CDSP isolated library probe worker produced no readable status ({err}); DSP unavailable"
        )
    })?;
    decode_library_result(&raw).map_err(|err| {
        format!(
            "CDSP isolated library probe worker produced an invalid status ({err}); DSP unavailable"
        )
    })?
}

#[cfg(any(windows, test))]
fn is_worker_binary_name(path: &Path) -> bool {
    path.file_stem()
        .and_then(|s| s.to_str())
        .is_some_and(|stem| {
            stem.eq_ignore_ascii_case("disc-library") || stem.eq_ignore_ascii_case("disc-node")
        })
}

#[cfg(windows)]
fn find_probe_worker_exe() -> Result<PathBuf, String> {
    let current = std::env::current_exe()
        .map_err(|err| format!("CDSP isolated probe executable path unavailable: {err}"))?;
    if is_worker_binary_name(&current) {
        return Ok(current);
    }
    let dir = current
        .parent()
        .ok_or_else(|| "CDSP isolated probe executable directory unavailable".to_string())?;
    let mut search_dirs = vec![dir];
    if dir.file_name().is_some_and(|name| name == "deps") {
        if let Some(parent) = dir.parent() {
            search_dirs.push(parent);
        }
    }
    for candidate_dir in search_dirs {
        for exe_name in ["disc-library.exe", "disc-node.exe"] {
            let candidate = candidate_dir.join(exe_name);
            if candidate.is_file() {
                return Ok(candidate);
            }
        }
    }
    Err("CDSP isolated probe worker executable unavailable beside current binary".to_string())
}

#[cfg(any(windows, test))]
fn hash_path_metadata(path: &Path) -> u64 {
    let mut hasher = DefaultHasher::new();
    path.hash(&mut hasher);
    if let Ok(meta) = std::fs::metadata(path) {
        meta.len().hash(&mut hasher);
        if let Ok(modified) = meta.modified() {
            if let Ok(since_epoch) = modified.duration_since(std::time::UNIX_EPOCH) {
                since_epoch.as_secs().hash(&mut hasher);
                since_epoch.subsec_nanos().hash(&mut hasher);
            }
        }
    }
    hasher.finish()
}

/// Entry point invoked near the top of `disc-library` and `disc-node` `main()`
/// to service an isolated DSP probe worker request and exit immediately without
/// initializing UI, audio, or unrelated runtime subsystems.
pub fn maybe_run_probe_worker(args: &[String]) -> Option<i32> {
    if args.get(1).map(String::as_str) != Some(PROBE_WORKER_ARG) {
        return None;
    }
    if args.get(2).map(String::as_str) == Some(PROBE_LIBRARY_ONLY_ARG) {
        let (Some(dll_path), Some(out_path)) = (args.get(3), args.get(4)) else {
            return Some(2);
        };
        let outcome = {
            #[cfg(windows)]
            {
                windows_driver::probe_library_direct(Path::new(dll_path))
            }
            #[cfg(not(windows))]
            {
                let _ = dll_path;
                Err(NON_WINDOWS_REASON.to_string())
            }
        };
        return match std::fs::write(out_path, encode_library_result(&outcome)) {
            Ok(()) => Some(0),
            Err(_) => Some(1),
        };
    }
    let Some(out_path) = args.get(2) else {
        return Some(2);
    };
    let report = {
        #[cfg(windows)]
        {
            windows_driver::probe_direct()
        }
        #[cfg(not(windows))]
        {
            Report::unavailable(NON_WINDOWS_REASON.to_string())
        }
    };
    match std::fs::write(out_path, encode_report(&report)) {
        Ok(()) => Some(0),
        Err(_) => Some(1),
    }
}

fn probe_with_mode(force_refresh: bool) -> Report {
    #[cfg(windows)]
    {
        windows_driver::probe_isolated(force_refresh)
    }
    #[cfg(not(windows))]
    {
        let _ = force_refresh;
        let report = Report::unavailable(NON_WINDOWS_REASON.to_string());
        SIGNAL_PROBE.probe_with(ProbeConfig::default(), 0, false, |_| report)
    }
}

/// Probe optional CDSP hardware in an isolated, time-bounded worker process.
///
/// Concurrent callers share one in-flight worker, repeated calls within the
/// post-failure cooldown return the cached scoped error without spawning new
/// blocked workers, and recovery runs automatically when the driver changes or
/// the cooldown elapses.
pub fn probe() -> Report {
    probe_with_mode(false)
}

/// Force a fresh single-flight isolated DSP probe refresh, updating the
/// published snapshot so callers observe recovery after a driver becomes healthy.
pub fn refresh_probe() -> Report {
    probe_with_mode(true)
}

/// Passive, non-blocking read of the most recently published DSP probe report.
pub fn cached_probe() -> Option<Report> {
    SIGNAL_PROBE.cached_report()
}

/// Passive, non-blocking snapshot of the latest DSP probe state.
pub fn probe_snapshot() -> ProbeSnapshot {
    SIGNAL_PROBE.snapshot()
}

/// Schedule at most one bounded background thread to refresh the DSP probe
/// snapshot. Returns `Ok(false)` when a refresh is already active.
pub fn request_probe_refresh() -> Result<bool, String> {
    if REFRESH_THREAD_ACTIVE.swap(true, Ordering::AcqRel) {
        return Ok(false);
    }
    match std::thread::Builder::new()
        .name("signal-probe".into())
        .spawn(|| {
            let _ = std::panic::catch_unwind(refresh_probe);
            REFRESH_THREAD_ACTIVE.store(false, Ordering::Release);
        }) {
        Ok(_) => Ok(true),
        Err(err) => {
            REFRESH_THREAD_ACTIVE.store(false, Ordering::Release);
            Err(err.to_string())
        }
    }
}

pub fn dispatch(
    pixels: &[f32],
    width: usize,
    height: usize,
    scale: usize,
) -> Result<Vec<f32>, String> {
    #[cfg(windows)]
    {
        windows_driver::dispatch(pixels, width, height, scale)
    }
    #[cfg(not(windows))]
    {
        let _ = (pixels, width, height, scale);
        Err(NON_WINDOWS_REASON.to_string())
    }
}

pub fn convolve(
    pixels: &[f32],
    width: usize,
    height: usize,
    input_channels: usize,
    output_channels: usize,
    weights: &[f32],
) -> Result<Vec<f32>, String> {
    #[cfg(windows)]
    {
        windows_driver::convolve(
            pixels,
            width,
            height,
            input_channels,
            output_channels,
            weights,
        )
    }
    #[cfg(not(windows))]
    {
        let _ = (
            pixels,
            width,
            height,
            input_channels,
            output_channels,
            weights,
        );
        Err(NON_WINDOWS_REASON.to_string())
    }
}

#[cfg(windows)]
mod windows_driver {
    use super::{
        find_probe_worker_exe, hash_path_metadata, run_isolated_child_probe,
        run_isolated_library_probe, ProbeConfig, Report, TempResultFile,
        CDSP_UNSIGNED_MODULE_REQUEST, LIBRARY_PREFLIGHT, PROBE_LIBRARY_ONLY_ARG, PROBE_WORKER_ARG,
        SIGNAL_PROBE,
    };
    use std::cell::Cell;
    use std::ffi::{c_void, CStr};
    use std::os::windows::ffi::OsStrExt;
    use std::path::{Path, PathBuf};
    use std::process::Command;
    use std::ptr::{null, null_mut};
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::Mutex;

    // A failed unmap leaves ownership with the driver. Retire that mapping and
    // stop new DSP submissions so retained resources cannot accumulate.
    static RETIRED: AtomicBool = AtomicBool::new(false);
    static DSP_LOCK: Mutex<()> = Mutex::new(());
    static CACHED_DRIVER_PACKAGE: Mutex<Option<PathBuf>> = Mutex::new(None);

    type Handle = *mut c_void;
    const PRESENT: u32 = 2;
    const ALL_CLASSES: u32 = 4;
    const HARDWARE_ID: u32 = 1;
    const GLOBAL: u32 = 1;
    const DRIVER_KEY: u32 = 2;
    const KEY_READ: u32 = 0x20019;
    // Published DSP RPC remote.h assigns unsigned-module control request 2.
    // Request 8 is PD dump in current headers; no verified OEM override exists.
    const UNSIGNED_MODULE: u32 = CDSP_UNSIGNED_MODULE_REQUEST;
    const CDSP: i32 = 3;
    const FASTRPC_MAP_STATIC: i32 = 0;

    #[repr(C)]
    struct DeviceInfo {
        size: u32,
        class: [u8; 16],
        instance: u32,
        reserved: usize,
    }
    #[repr(C)]
    struct UnsignedRequest {
        domain: i32,
        enable: i32,
    }

    #[link(name = "setupapi")]
    extern "system" {
        fn SetupDiGetClassDevsW(
            class: *const c_void,
            enumerator: *const u16,
            parent: Handle,
            flags: u32,
        ) -> Handle;
        fn SetupDiEnumDeviceInfo(set: Handle, index: u32, info: *mut DeviceInfo) -> i32;
        fn SetupDiGetDeviceRegistryPropertyW(
            set: Handle,
            info: *const DeviceInfo,
            property: u32,
            kind: *mut u32,
            buffer: *mut u8,
            capacity: u32,
            needed: *mut u32,
        ) -> i32;
        fn SetupDiOpenDevRegKey(
            set: Handle,
            info: *const DeviceInfo,
            scope: u32,
            profile: u32,
            kind: u32,
            access: u32,
        ) -> Handle;
        fn SetupDiDestroyDeviceInfoList(set: Handle) -> i32;
        fn SetupGetInfDriverStoreLocationW(
            inf: *const u16,
            alternate: *const c_void,
            locale: *const u16,
            out: *mut u16,
            capacity: u32,
            needed: *mut u32,
        ) -> i32;
    }
    #[link(name = "advapi32")]
    extern "system" {
        fn RegQueryValueExW(
            key: Handle,
            name: *const u16,
            reserved: *mut u32,
            kind: *mut u32,
            data: *mut u8,
            size: *mut u32,
        ) -> i32;
        fn RegCloseKey(key: Handle) -> i32;
    }
    #[link(name = "kernel32")]
    extern "system" {
        fn LoadLibraryExW(path: *const u16, file: Handle, flags: u32) -> Handle;
        fn GetProcAddress(module: Handle, name: *const u8) -> *mut c_void;
        fn FreeLibrary(module: Handle) -> i32;
    }

    fn wide(value: &std::ffi::OsStr) -> Vec<u16> {
        value.encode_wide().chain([0]).collect()
    }
    fn key_value(key: Handle, name: &str) -> Option<String> {
        let name = wide(std::ffi::OsStr::new(name));
        let mut bytes = 0u32;
        // SAFETY: the first call requests only the required byte count.
        if unsafe {
            RegQueryValueExW(
                key,
                name.as_ptr(),
                null_mut(),
                null_mut(),
                null_mut(),
                &mut bytes,
            )
        } != 0
            || bytes < 2
            || bytes % 2 != 0
        {
            return None;
        }
        let mut data = Vec::<u16>::new();
        data.try_reserve_exact((bytes / 2) as usize).ok()?;
        data.resize((bytes / 2) as usize, 0);
        // SAFETY: data and bytes describe the full writable UTF-16 buffer.
        if unsafe {
            RegQueryValueExW(
                key,
                name.as_ptr(),
                null_mut(),
                null_mut(),
                data.as_mut_ptr().cast(),
                &mut bytes,
            )
        } != 0
        {
            return None;
        }
        let len = data.iter().position(|&x| x == 0)?;
        String::from_utf16(&data[..len]).ok()
    }
    fn driver_package() -> Result<PathBuf, String> {
        {
            let guard = CACHED_DRIVER_PACKAGE
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            if let Some(cached) = guard.as_ref() {
                if cached.join("libcdsprpc.dll").is_file() {
                    return Ok(cached.clone());
                }
            }
        }
        // SAFETY: SetupAPI owns the device-set handle until DestroyDeviceInfoList.
        let set =
            unsafe { SetupDiGetClassDevsW(null(), null(), null_mut(), PRESENT | ALL_CLASSES) };
        if set == (-1isize as Handle) {
            return Err("SetupAPI device enumeration failed".into());
        }
        let mut found = None;
        let mut index = 0u32;
        loop {
            let mut info = DeviceInfo {
                size: std::mem::size_of::<DeviceInfo>() as u32,
                class: [0; 16],
                instance: 0,
                reserved: 0,
            };
            // SAFETY: info has the documented SP_DEVINFO_DATA layout and size.
            if unsafe { SetupDiEnumDeviceInfo(set, index, &mut info) } == 0 {
                break;
            }
            let mut needed = 0u32;
            // SAFETY: the first call requests only the required byte count.
            unsafe {
                SetupDiGetDeviceRegistryPropertyW(
                    set,
                    &info,
                    HARDWARE_ID,
                    null_mut(),
                    null_mut(),
                    0,
                    &mut needed,
                );
            }
            if needed < 2 || needed % 2 != 0 {
                index = match index.checked_add(1) {
                    Some(n) => n,
                    None => break,
                };
                continue;
            }
            let mut ids = Vec::<u16>::new();
            if ids.try_reserve_exact((needed / 2) as usize).is_err() {
                break;
            }
            ids.resize((needed / 2) as usize, 0);
            // SAFETY: writable buffer and byte capacity agree.
            let ok = unsafe {
                SetupDiGetDeviceRegistryPropertyW(
                    set,
                    &info,
                    HARDWARE_ID,
                    null_mut(),
                    ids.as_mut_ptr().cast(),
                    needed,
                    null_mut(),
                )
            };
            if ok == 0 {
                index = match index.checked_add(1) {
                    Some(n) => n,
                    None => break,
                };
                continue;
            }
            let hardware = String::from_utf16_lossy(&ids).to_ascii_uppercase();
            let cdsp_8380 =
                hardware.contains("ACPI\\QCOM0D0A") || hardware.contains("ACPI\\VEN_QCOM&DEV_0D0A");
            let other_device =
                hardware.contains("ACPI\\QCOM0C5C") || hardware.contains("ACPI\\VEN_QCOM&DEV_0C5C");
            if !cdsp_8380 && !other_device {
                index = match index.checked_add(1) {
                    Some(n) => n,
                    None => break,
                };
                continue;
            }
            // SAFETY: the returned key belongs to this device and is closed below.
            let key = unsafe { SetupDiOpenDevRegKey(set, &info, GLOBAL, 0, DRIVER_KEY, KEY_READ) };
            if key == (-1isize as Handle) {
                index = match index.checked_add(1) {
                    Some(n) => n,
                    None => break,
                };
                continue;
            }
            let inf = key_value(key, "InfPath");
            unsafe {
                RegCloseKey(key);
            }
            let Some(inf) = inf else {
                index = match index.checked_add(1) {
                    Some(n) => n,
                    None => break,
                };
                continue;
            };
            let inf = wide(std::ffi::OsStr::new(&inf));
            let mut required = 0u32;
            // SAFETY: the first call requests only the required character count.
            unsafe {
                SetupGetInfDriverStoreLocationW(
                    inf.as_ptr(),
                    null(),
                    null(),
                    null_mut(),
                    0,
                    &mut required,
                );
            }
            if required == 0 {
                index = match index.checked_add(1) {
                    Some(n) => n,
                    None => break,
                };
                continue;
            }
            let mut location = Vec::<u16>::new();
            if location.try_reserve_exact(required as usize).is_err() {
                break;
            }
            location.resize(required as usize, 0);
            // SAFETY: SetupAPI receives valid UTF-16 buffers and no optional platform override.
            let ok = unsafe {
                SetupGetInfDriverStoreLocationW(
                    inf.as_ptr(),
                    null(),
                    null(),
                    location.as_mut_ptr(),
                    required,
                    null_mut(),
                )
            };
            if ok == 0 {
                index = match index.checked_add(1) {
                    Some(n) => n,
                    None => break,
                };
                continue;
            }
            let len = location.iter().position(|&x| x == 0).unwrap_or(0);
            let path = PathBuf::from(String::from_utf16_lossy(&location[..len]));
            // The hardware ID above and SetupAPI establish the driver store
            // location. Package filenames vary between hardware revisions.
            if !path.parent().is_some_and(|dir| {
                dir.is_absolute()
                    && (!cdsp_8380
                        || path
                            .file_name()
                            .and_then(|name| name.to_str())
                            .is_some_and(|name| name.eq_ignore_ascii_case("qcnspmcdm8380.inf")))
                    && dir.file_name().is_some_and(|name| {
                        let name = name.to_string_lossy().to_ascii_lowercase();
                        if cdsp_8380 {
                            name.starts_with("qcnspmcdm8380.inf_")
                        } else {
                            name.starts_with("qcnspmcdm")
                        }
                    })
                    && dir.join("libcdsprpc.dll").is_file()
            }) {
                index = match index.checked_add(1) {
                    Some(n) => n,
                    None => break,
                };
                continue;
            }
            if cdsp_8380 {
                found = path.parent().map(Path::to_path_buf);
                break;
            }
            if found.is_none() {
                found = path.parent().map(Path::to_path_buf);
            }
        }
        unsafe {
            SetupDiDestroyDeviceInfoList(set);
        }
        let dir = found
            .ok_or_else(|| "matching installed CDSP driver package unavailable".to_string())?;
        let mut guard = CACHED_DRIVER_PACKAGE
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        *guard = Some(dir.clone());
        Ok(dir)
    }
    fn shell_path(root: &Path) -> Result<PathBuf, String> {
        let direct = root.join("CDSP").join("fastrpc_shell_unsigned_3");
        if direct.is_file() {
            return Ok(direct);
        }
        let name = root
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or_default()
            .to_ascii_lowercase();
        let suffix = name
            .strip_prefix("qcnspmcdm")
            .and_then(|s| s.split_once(".inf_"))
            .ok_or("unrecognized installed CDSP package")?;
        let arch = suffix.1.split('_').next().unwrap_or_default();
        if suffix.0.is_empty() || arch.is_empty() || !suffix.0.bytes().all(|b| b.is_ascii_digit()) {
            return Err("unrecognized installed CDSP package".into());
        }
        let mut candidates = Vec::new();
        for entry in std::fs::read_dir(root.parent().ok_or("CDSP store directory unavailable")?)
            .map_err(|e| e.to_string())?
            .flatten()
        {
            let name = entry.file_name().to_string_lossy().to_ascii_lowercase();
            let rank = ["qcnspmcdm_ext_cdsp", "qcsubsys_ext_cdsp"]
                .iter()
                .position(|prefix| name.starts_with(&format!("{prefix}{}.inf_{arch}_", suffix.0)));
            if let Some(rank) = rank {
                let shell = entry.path().join("CDSP").join("fastrpc_shell_unsigned_3");
                if shell.is_file() {
                    candidates.push((rank, shell));
                }
            }
        }
        candidates.sort();
        candidates
            .into_iter()
            .next()
            .map(|(_, path)| path)
            .ok_or_else(|| "matching installed CDSP shell unavailable".into())
    }
    struct SearchPath {
        adsp: Option<std::ffi::OsString>,
        cdsp: Option<std::ffi::OsString>,
    }
    impl SearchPath {
        fn install(root: &Path) -> Result<Self, String> {
            let shell = shell_path(root)?;
            let module = std::env::current_exe().map_err(|e| e.to_string())?;
            let dir = module.parent().ok_or("executable directory unavailable")?;
            let dir = std::iter::once(dir)
                .chain(
                    dir.parent()
                        .filter(|_| dir.file_name().is_some_and(|n| n == "deps")),
                )
                .find(|p| {
                    let Ok(parent) = p.canonicalize() else {
                        return false;
                    };
                    ["libdisc_signal.so", "libdisc_signal.cat"]
                        .iter()
                        .all(|name| {
                            let file = p.join(name);
                            file.is_file()
                                && file
                                    .canonicalize()
                                    .ok()
                                    .and_then(|path| path.parent().map(Path::to_path_buf))
                                    == Some(parent.clone())
                        })
                })
                .ok_or("signed CDSP module and catalog unavailable")?;
            let path = std::env::join_paths([
                dir,
                shell.parent().ok_or("CDSP shell directory unavailable")?,
            ])
            .map_err(|e| e.to_string())?;
            let previous = Self {
                adsp: std::env::var_os("ADSP_LIBRARY_PATH"),
                cdsp: std::env::var_os("CDSP_LIBRARY_PATH"),
            };
            std::env::set_var("ADSP_LIBRARY_PATH", &path);
            std::env::set_var("CDSP_LIBRARY_PATH", &path);
            if std::env::var_os("ADSP_LIBRARY_PATH").as_ref() != Some(&path)
                || std::env::var_os("CDSP_LIBRARY_PATH").as_ref() != Some(&path)
            {
                return Err("CDSP search path unavailable".into());
            }
            Ok(previous)
        }
    }
    impl Drop for SearchPath {
        fn drop(&mut self) {
            if let Some(old) = &self.adsp {
                std::env::set_var("ADSP_LIBRARY_PATH", old);
            } else {
                std::env::remove_var("ADSP_LIBRARY_PATH");
            }
            if let Some(old) = &self.cdsp {
                std::env::set_var("CDSP_LIBRARY_PATH", old);
            } else {
                std::env::remove_var("CDSP_LIBRARY_PATH");
            }
        }
    }
    struct Library(Handle, Cell<bool>);
    impl Drop for Library {
        fn drop(&mut self) {
            if !self.1.get() {
                unsafe {
                    FreeLibrary(self.0);
                }
            }
        }
    }
    impl Library {
        fn open(path: &Path) -> Result<Self, String> {
            let path = wide(path.as_os_str());
            // SAFETY: fully qualified package path; search dependencies only beside it and system directories.
            let handle =
                unsafe { LoadLibraryExW(path.as_ptr(), null_mut(), 0x00000100 | 0x00000800) };
            if handle.is_null() {
                Err(format!(
                    "installed libcdsprpc.dll could not load: {}",
                    std::io::Error::last_os_error()
                ))
            } else {
                // This export distinguishes the CDSP transport from the ADSP-only
                // sibling package. A matching filename alone is insufficient.
                if unsafe { GetProcAddress(handle, c"IsQcnspmcdmDll".as_ptr().cast()) }.is_null() {
                    let error = std::io::Error::last_os_error();
                    unsafe {
                        FreeLibrary(handle);
                    }
                    return Err(format!(
                        "installed library is not a CDSP transport: {error}"
                    ));
                }
                Ok(Self(handle, Cell::new(false)))
            }
        }
        fn retain(&self) {
            self.1.set(true);
            RETIRED.store(true, Ordering::Release);
        }
        unsafe fn symbol<T: Copy>(&self, name: &'static CStr) -> Result<T, String> {
            let ptr = GetProcAddress(self.0, name.as_ptr().cast());
            if ptr.is_null() {
                return Err(format!(
                    "OEM DSP RPC export {} missing",
                    name.to_string_lossy()
                ));
            }
            Ok(std::mem::transmute_copy(&ptr))
        }
    }
    pub(crate) struct VerifiedCdspLibrary {
        _library: Library,
    }
    pub(crate) fn resolve_cdsp_dll_path() -> Result<PathBuf, String> {
        let root = driver_package()?;
        Ok(root.join("libcdsprpc.dll"))
    }
    pub(crate) fn probe_library_direct(dll_path: &Path) -> Result<(), String> {
        Library::open(dll_path).map(|_| ())
    }
    fn verify_cdsp_library_isolated(dll_path: &Path) -> Result<(), String> {
        let fingerprint = hash_path_metadata(dll_path);
        let config = ProbeConfig::default();
        LIBRARY_PREFLIGHT.verify_with(config, fingerprint, |timeout| {
            let worker = find_probe_worker_exe()?;
            let result_file = TempResultFile::new("lib");
            let mut cmd = Command::new(&worker);
            cmd.arg(PROBE_WORKER_ARG)
                .arg(PROBE_LIBRARY_ONLY_ARG)
                .arg(dll_path)
                .arg(result_file.path());
            run_isolated_library_probe(&mut cmd, result_file.path(), timeout)
        })
    }
    pub(crate) fn open_verified_cdsp_library(
        dll_path: &Path,
    ) -> Result<VerifiedCdspLibrary, String> {
        verify_cdsp_library_isolated(dll_path)?;
        let _guard = DSP_LOCK
            .lock()
            .map_err(|_| "CDSP dispatch lock poisoned".to_string())?;
        match Library::open(dll_path) {
            Ok(library) => Ok(VerifiedCdspLibrary { _library: library }),
            Err(err) => {
                let mut cached = CACHED_DRIVER_PACKAGE
                    .lock()
                    .unwrap_or_else(|poisoned| poisoned.into_inner());
                *cached = None;
                Err(err)
            }
        }
    }
    type SessionControl = unsafe extern "C" fn(u32, *mut c_void, u32) -> i32;
    type RpcmemInit = unsafe extern "C" fn();
    type RpcmemAlloc = unsafe extern "C" fn(i32, u32, i32) -> *mut c_void;
    type RpcmemFree = unsafe extern "C" fn(*mut c_void);
    type RpcmemFd = unsafe extern "C" fn(*mut c_void) -> i32;
    type FastMap = unsafe extern "C" fn(i32, i32, *mut c_void, i32, usize, i32) -> i32;
    type FastUnmap = unsafe extern "C" fn(i32, i32, *mut c_void, usize) -> i32;
    type RemoteOpen = unsafe extern "C" fn(*const u8, *mut u64) -> i32;
    type RemoteInvoke = unsafe extern "C" fn(u64, u32, *mut RemoteArg) -> i32;
    type RemoteClose = unsafe extern "C" fn(u64) -> i32;
    type QueueCreate = unsafe extern "C" fn(
        i32,
        u32,
        u32,
        u32,
        *const c_void,
        *const c_void,
        *mut c_void,
        *mut Handle,
    ) -> i32;
    type QueueClose = unsafe extern "C" fn(Handle) -> i32;
    type QueueExport = unsafe extern "C" fn(Handle, *mut u64) -> i32;
    type QueueWrite =
        unsafe extern "C" fn(Handle, u32, u32, *mut c_void, u32, *const u8, u32) -> i32;
    type QueueRead = unsafe extern "C" fn(
        Handle,
        *mut u32,
        u32,
        *mut u32,
        *mut c_void,
        u32,
        *mut u32,
        *mut u8,
        u32,
    ) -> i32;
    #[repr(C)]
    #[derive(Clone, Copy)]
    struct RemoteArg {
        pointer: *mut c_void,
        bytes: usize,
    }
    #[repr(C)]
    struct Request {
        width: u32,
        height: u32,
        scale: u32,
        reserved: u32,
    }
    struct Shared<'a> {
        ptr: *mut c_void,
        fd: i32,
        bytes: usize,
        free: RpcmemFree,
        unmap: FastUnmap,
        lib: &'a Library,
    }
    impl Shared<'_> {
        fn retire(mut self) {
            self.lib.retain();
            self.ptr = null_mut();
        }
        fn finish(mut self) -> Result<(), String> {
            // SAFETY: this mapping belongs to this live OEM library.
            let code = unsafe { (self.unmap)(CDSP, self.fd, self.ptr, self.bytes) };
            if code == 0 {
                unsafe {
                    (self.free)(self.ptr);
                }
            } else {
                self.lib.retain();
            }
            self.ptr = null_mut();
            if code != 0 {
                Err(format!("OEM fastrpc_munmap failed: {code:#x}"))
            } else {
                Ok(())
            }
        }
    }
    impl Drop for Shared<'_> {
        fn drop(&mut self) {
            if self.ptr.is_null() {
                return;
            }
            // SAFETY: this allocation and map belong to this live OEM library.
            let code = unsafe { (self.unmap)(CDSP, self.fd, self.ptr, self.bytes) };
            if code == 0 {
                unsafe {
                    (self.free)(self.ptr);
                }
            } else {
                self.lib.retain();
            }
        }
    }
    fn shared<'a>(library: &'a Library, bytes: usize) -> Result<Shared<'a>, String> {
        if bytes == 0 || bytes > i32::MAX as usize {
            return Err("CDSP buffer size unsupported".into());
        }
        // SAFETY: symbol ABIs are fixed by DSP RPC headers; library outlives Shared.
        let alloc: RpcmemAlloc = unsafe { library.symbol(c"rpcmem_alloc")? };
        let free: RpcmemFree = unsafe { library.symbol(c"rpcmem_free")? };
        let to_fd: RpcmemFd = unsafe { library.symbol(c"rpcmem_to_fd")? };
        let mmap: FastMap = unsafe { library.symbol(c"fastrpc_mmap")? };
        let munmap: FastUnmap = unsafe { library.symbol(c"fastrpc_munmap")? };
        // System heap and default flags are DSP RPC's published constants.
        let ptr = unsafe { alloc(25, 1, bytes as i32) };
        if ptr.is_null() {
            return Err("OEM rpcmem allocation failed".into());
        }
        let fd = unsafe { to_fd(ptr) };
        if fd < 0 {
            unsafe {
                free(ptr);
            }
            return Err("OEM rpcmem_to_fd failed".into());
        }
        // The skeleton consumes remote_arg buffer pointers, so use static
        // mapping with driver-managed cache handling. FASTRPC_MAP_FD would
        // require explicit DSP-side map ownership and cache maintenance.
        let code = unsafe { mmap(CDSP, fd, ptr, 0, bytes, FASTRPC_MAP_STATIC) };
        if code != 0 {
            unsafe {
                free(ptr);
            }
            return Err(format!("OEM fastrpc_mmap failed: {code:#x}"));
        }
        Ok(Shared {
            ptr,
            fd,
            bytes,
            free,
            unmap: munmap,
            lib: library,
        })
    }
    fn session(library: &Library) -> Result<(), String> {
        // SAFETY: signatures match the OEM DSP RPC C ABI; symbol lifetime is bounded by library.
        let init: RpcmemInit = unsafe { library.symbol(c"rpcmem_init")? };
        let control: SessionControl = unsafe { library.symbol(c"remote_session_control")? };
        unsafe {
            init();
        }
        let mut request = UnsignedRequest {
            domain: CDSP,
            enable: 1,
        };
        let code = unsafe {
            control(
                UNSIGNED_MODULE,
                (&mut request as *mut UnsignedRequest).cast(),
                std::mem::size_of::<UnsignedRequest>() as u32,
            )
        };
        if code != 0 {
            return Err(format!("OEM unsigned CDSP request failed: {code:#x}"));
        }
        Ok(())
    }
    fn try_queue(
        library: &Library,
        invoke: RemoteInvoke,
        handle: u64,
        request: &Request,
        input: &Shared<'_>,
        output: &Shared<'_>,
        invoked: &mut bool,
    ) -> Result<(), String> {
        // Queue exports are optional in the OEM DLL. A missing export leaves the
        // synchronous mapped invocation available for this operation.
        let create: QueueCreate = unsafe { library.symbol(c"dspqueue_create")? };
        let close: QueueClose = unsafe { library.symbol(c"dspqueue_close")? };
        let export: QueueExport = unsafe { library.symbol(c"dspqueue_export")? };
        let write: QueueWrite = unsafe { library.symbol(c"dspqueue_write")? };
        let read: QueueRead = unsafe { library.symbol(c"dspqueue_read")? };
        let mut queue = null_mut();
        // Zero sizes request OS defaults; no callbacks means bounded reads are valid.
        let code = unsafe { create(CDSP, 0, 0, 0, null(), null(), null_mut(), &mut queue) };
        if code != 0 || queue.is_null() {
            return Err(format!("OEM queue creation failed: {code:#x}"));
        }
        struct Queue<'a> {
            value: Handle,
            close: QueueClose,
            lib: &'a Library,
        }
        impl Queue<'_> {
            fn retire(mut self) {
                self.lib.retain();
                self.value = null_mut();
            }
            fn finish(mut self) -> Result<(), String> {
                let code = unsafe { (self.close)(self.value) };
                self.value = null_mut();
                if code != 0 {
                    self.lib.retain();
                }
                if code != 0 {
                    Err(format!("OEM queue close failed: {code:#x}"))
                } else {
                    Ok(())
                }
            }
        }
        impl Drop for Queue<'_> {
            fn drop(&mut self) {
                if !self.value.is_null() {
                    let code = unsafe { (self.close)(self.value) };
                    if code != 0 {
                        self.lib.retain();
                    }
                }
            }
        }
        let queue = Queue {
            value: queue,
            close,
            lib: library,
        };
        let mut id = 0u64;
        let code = unsafe { export(queue.value, &mut id) };
        if code != 0 {
            return Err(format!("OEM queue export failed: {code:#x}"));
        }
        let request_bytes = [
            request.width.to_le_bytes(),
            request.height.to_le_bytes(),
            request.scale.to_le_bytes(),
            request.reserved.to_le_bytes(),
        ]
        .concat();
        let code = unsafe {
            write(
                queue.value,
                1,
                0,
                null_mut(),
                request_bytes.len() as u32,
                request_bytes.as_ptr(),
                1_000_000,
            )
        };
        if code != 0 {
            return Err(format!("OEM queue request failed: {code:#x}"));
        }
        let mut args = [
            RemoteArg {
                pointer: (&id as *const u64).cast_mut().cast(),
                bytes: 8,
            },
            RemoteArg {
                pointer: input.ptr,
                bytes: input.bytes,
            },
            RemoteArg {
                pointer: output.ptr,
                bytes: output.bytes,
            },
        ];
        *invoked = true;
        let code = unsafe { invoke(handle, 0x0302_0100, args.as_mut_ptr()) };
        if code != 0 {
            queue.retire();
            return Err(format!("CDSP queue invocation failed: {code:#x}"));
        }
        let mut flags = 0u32;
        let mut buffers = 0u32;
        let mut length = 0u32;
        let mut status = [0u8; 4];
        let code = unsafe {
            read(
                queue.value,
                &mut flags,
                0,
                &mut buffers,
                null_mut(),
                4,
                &mut length,
                status.as_mut_ptr(),
                1_000_000,
            )
        };
        if code != 0 || flags & 1 == 0 || buffers != 0 || length != 4 {
            queue.retire();
            return Err(format!("CDSP queue response invalid: {code:#x}"));
        }
        let status = i32::from_le_bytes(status);
        if status != 0 {
            queue.retire();
            return Err(format!("CDSP queue worker failed: {status:#x}"));
        }
        queue.finish()
    }
    pub(crate) fn probe_isolated(force_refresh: bool) -> Report {
        let package = match driver_package() {
            Ok(value) => value,
            Err(err) => {
                return SIGNAL_PROBE.probe_with(ProbeConfig::default(), 0, force_refresh, |_| {
                    Report::unavailable(err.clone())
                });
            }
        };
        let path = package.join("libcdsprpc.dll");
        let file = if path.is_file() {
            Ok(path.display().to_string())
        } else {
            Err("installed CDSP library file missing".into())
        };
        let shell = if shell_path(&package).is_ok() {
            Ok("installed CDSP unsigned shell present".into())
        } else {
            Err("installed CDSP unsigned shell unavailable".into())
        };
        let lib_fingerprint = hash_path_metadata(&path);
        let config = ProbeConfig::default();
        SIGNAL_PROBE.probe_with(config, lib_fingerprint, force_refresh, |timeout| {
            let worker = match find_probe_worker_exe() {
                Ok(exe) => exe,
                Err(err) => {
                    let report = Report::load_unavailable(file.clone(), shell.clone(), err.clone());
                    LIBRARY_PREFLIGHT.record(lib_fingerprint, Err(err), config.failure_cooldown);
                    return report;
                }
            };
            let result_file = TempResultFile::new("probe");
            let mut cmd = Command::new(&worker);
            cmd.arg(PROBE_WORKER_ARG).arg(result_file.path());
            let report = match run_isolated_child_probe(&mut cmd, result_file.path(), timeout) {
                Ok(report) => report,
                Err(err) => Report::load_unavailable(file.clone(), shell.clone(), err),
            };
            // Share library load health with `open_verified_cdsp_library` when a
            // fresh probe ran so a subsequent NPU check on the same wedged DLL
            // fails immediately instead of incurring a second timeout, and a
            // healthy DLL avoids a redundant spawn.
            let lib_status = match &report.library {
                Ok(_) => Ok(()),
                Err(err) => Err(err.clone()),
            };
            LIBRARY_PREFLIGHT.record(lib_fingerprint, lib_status, config.failure_cooldown);
            report
        })
    }
    pub(crate) fn probe_direct() -> Report {
        let package = match driver_package() {
            Ok(value) => value,
            Err(err) => {
                return Report {
                    request: UNSIGNED_MODULE,
                    file: Err(err.clone()),
                    library: Err(err.clone()),
                    shell: Err(err.clone()),
                    session: Err(err.clone()),
                    queue: Err(err.clone()),
                    transport: Err(err.clone()),
                    unsigned: Err(err),
                }
            }
        };
        let path = package.join("libcdsprpc.dll");
        let file = if path.is_file() {
            Ok(path.display().to_string())
        } else {
            Err("installed CDSP library file missing".into())
        };
        let shell = if shell_path(&package).is_ok() {
            Ok("installed CDSP unsigned shell present".into())
        } else {
            Err("installed CDSP unsigned shell unavailable".into())
        };
        let library = match Library::open(&path) {
            Ok(value) => value,
            Err(err) => {
                return Report {
                    request: UNSIGNED_MODULE,
                    file,
                    library: Err(err.clone()),
                    shell,
                    session: Err(err.clone()),
                    queue: Err(err.clone()),
                    transport: Err(err.clone()),
                    unsigned: Err(err),
                }
            }
        };
        let session = DSP_LOCK
            .lock()
            .map_err(|_| "CDSP dispatch lock poisoned".to_string())
            .and_then(|_guard| {
                if RETIRED.load(Ordering::Acquire) {
                    Err("CDSP ownership unresolved; DSP submissions retired".into())
                } else {
                    let _search = SearchPath::install(&package)?;
                    session(&library)
                }
            })
            .map(|_| "OEM unsigned CDSP request accepted".to_string());
        let attempt = match &session {
            Ok(_) => dispatch_inner(
                &[0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0],
                3,
                3,
                1,
                Some(&library),
            ),
            Err(err) => Err(err.clone()),
        };
        let transport = attempt
            .as_ref()
            .map(|(_, name, _)| (*name).to_string())
            .map_err(Clone::clone);
        let queue = attempt
            .as_ref()
            .map(|(_, name, reason)| {
                if *name == "queue" {
                    Ok("DSP queue request and completion verified".to_string())
                } else {
                    Err(reason
                        .clone()
                        .unwrap_or_else(|| "DSP queue was not selected".into()))
                }
            })
            .unwrap_or_else(|err| Err(err.clone()));
        let unsigned = attempt.and_then(|(values, _, _)| {
            if values.len() == 9
                && (values[4] - 0.5625).abs() <= 0.002
                && (values[0] - 0.015625).abs() <= 0.002
                && (values[1] - 0.09375).abs() <= 0.002
            {
                Ok("OEM CDSP skeleton returned verified probe output".into())
            } else {
                Err("CDSP probe output did not match the expected operation".into())
            }
        });
        Report {
            request: UNSIGNED_MODULE,
            file,
            library: Ok(path.display().to_string()),
            shell,
            session,
            queue,
            transport,
            unsigned,
        }
    }
    /// FP32 CHW/OIHW signed convolution; the DSP returns raw accumulations.
    pub fn convolve(
        pixels: &[f32],
        width: usize,
        height: usize,
        input_channels: usize,
        output_channels: usize,
        weights: &[f32],
    ) -> Result<Vec<f32>, String> {
        let count = width
            .checked_mul(height)
            .ok_or("CDSP dimensions overflow")?;
        let input_count = count
            .checked_mul(input_channels)
            .ok_or("CDSP input count overflow")?;
        let output_count = count
            .checked_mul(output_channels)
            .ok_or("CDSP output count overflow")?;
        let weight_count = input_channels
            .checked_mul(output_channels)
            .and_then(|n| n.checked_mul(9))
            .ok_or("CDSP weight count overflow")?;
        if count == 0
            || input_channels == 0
            || output_channels == 0
            || width > u32::MAX as usize
            || height > u32::MAX as usize
            || input_channels > u32::MAX as usize
            || output_channels > u32::MAX as usize
            || pixels.len() != input_count
            || weights.len() != weight_count
            || pixels.iter().chain(weights).any(|v| !v.is_finite())
        {
            return Err("CDSP convolution input invalid".into());
        }
        let input_bytes = input_count
            .checked_mul(4)
            .ok_or("CDSP input bytes overflow")?;
        let output_bytes = output_count
            .checked_mul(4)
            .ok_or("CDSP output bytes overflow")?;
        let weight_bytes = weight_count
            .checked_mul(4)
            .ok_or("CDSP weight bytes overflow")?;
        if [input_bytes, output_bytes, weight_bytes]
            .iter()
            .any(|&n| n > i32::MAX as usize)
        {
            return Err("CDSP convolution buffer exceeds DSP RPC ABI".into());
        }
        let package = driver_package()?;
        shell_path(&package)?;
        let dll_path = package.join("libcdsprpc.dll");
        verify_cdsp_library_isolated(&dll_path)?;
        let _guard = DSP_LOCK
            .lock()
            .map_err(|_| "CDSP dispatch lock poisoned".to_string())?;
        if RETIRED.load(Ordering::Acquire) {
            return Err("CDSP mapping ownership unresolved; DSP submissions retired".into());
        }
        let own_dir = std::env::current_exe()
            .map_err(|err| format!("product executable path unavailable: {err}"))?
            .parent()
            .ok_or("product executable directory unavailable")?
            .to_path_buf();
        let has_skeleton = own_dir.join("libdisc_signal.so").is_file()
            || (own_dir.file_name().is_some_and(|n| n == "deps")
                && own_dir
                    .parent()
                    .is_some_and(|p| p.join("libdisc_signal.so").is_file()));
        if !has_skeleton {
            return Err("product CDSP skeleton is not installed beside the executable".into());
        }
        let _search = SearchPath::install(&package)?;
        let library = Library::open(&package.join("libcdsprpc.dll"))?;
        session(&library)?;
        // SAFETY: signatures follow the installed DSP RPC ABI; library outlives the handle.
        let open: RemoteOpen = unsafe { library.symbol(c"remote_handle64_open")? };
        let invoke: RemoteInvoke = unsafe { library.symbol(c"remote_handle64_invoke")? };
        let close: RemoteClose = unsafe { library.symbol(c"remote_handle64_close")? };
        let uri = b"file:///libdisc_signal.so?disc_signal_skel_handle_invoke&_modver=1.0&_dom=cdsp&_session=0\0";
        let mut handle = 0u64;
        let code = unsafe { open(uri.as_ptr(), &mut handle) };
        if code != 0 || handle == 0 {
            return Err(format!("OEM CDSP skeleton open failed: {code:#x}"));
        }
        struct HandleGuard<'a> {
            value: u64,
            close: RemoteClose,
            lib: &'a Library,
        }
        impl Drop for HandleGuard<'_> {
            fn drop(&mut self) {
                if self.value != 0 && unsafe { (self.close)(self.value) } != 0 {
                    self.lib.retain();
                }
            }
        }
        let mut handle = HandleGuard {
            value: handle,
            close,
            lib: &library,
        };
        let input = shared(&library, input_bytes)?;
        let kernel = shared(&library, weight_bytes)?;
        let output = shared(&library, output_bytes)?;
        // SAFETY: mapped allocations have the exact lengths checked above.
        unsafe {
            std::slice::from_raw_parts_mut(input.ptr.cast::<f32>(), input_count)
                .copy_from_slice(pixels);
            std::slice::from_raw_parts_mut(kernel.ptr.cast::<f32>(), weight_count)
                .copy_from_slice(weights);
            std::slice::from_raw_parts_mut(output.ptr.cast::<f32>(), output_count).fill(f32::NAN);
        }
        let request = Request {
            width: width as u32,
            height: height as u32,
            scale: input_channels as u32,
            reserved: output_channels as u32,
        };
        let mut args = [
            RemoteArg {
                pointer: (&request as *const Request).cast_mut().cast(),
                bytes: std::mem::size_of::<Request>(),
            },
            RemoteArg {
                pointer: input.ptr,
                bytes: input.bytes,
            },
            RemoteArg {
                pointer: kernel.ptr,
                bytes: kernel.bytes,
            },
            RemoteArg {
                pointer: output.ptr,
                bytes: output.bytes,
            },
        ];
        let code = unsafe { invoke(handle.value, 0x0403_0100, args.as_mut_ptr()) };
        if code != 0 {
            output.retire();
            kernel.retire();
            input.retire();
            library.retain();
            handle.value = 0;
            return Err(format!("OEM CDSP convolution invocation failed: {code:#x}"));
        }
        let result =
            unsafe { std::slice::from_raw_parts(output.ptr.cast::<f32>(), output_count) }.to_vec();
        output.finish()?;
        kernel.finish()?;
        input.finish()?;
        let code = unsafe { close(handle.value) };
        handle.value = 0;
        if code != 0 {
            library.retain();
            return Err(format!("OEM CDSP handle close failed: {code:#x}"));
        }
        if result.iter().any(|v| !v.is_finite()) {
            return Err("CDSP convolution returned invalid output".into());
        }
        Ok(result)
    }
    pub fn dispatch(
        pixels: &[f32],
        width: usize,
        height: usize,
        scale: usize,
    ) -> Result<Vec<f32>, String> {
        if scale == 2 {
            return bicubic_dispatch(pixels, width, height);
        }
        dispatch_inner(pixels, width, height, scale, None).map(|(values, _, _)| values)
    }

    fn bicubic_dispatch(pixels: &[f32], width: usize, height: usize) -> Result<Vec<f32>, String> {
        let area = width.checked_mul(height).ok_or("CDSP tile overflow")?;
        if width == 0
            || height == 0
            || pixels.len() != area
            || pixels.iter().any(|v| !v.is_finite())
        {
            return Err("CDSP bicubic input invalid".into());
        }
        let pw = width.checked_add(4).ok_or("CDSP padded width overflow")?;
        let ph = height.checked_add(4).ok_or("CDSP padded height overflow")?;
        let plane = pw.checked_mul(ph).ok_or("CDSP padded area overflow")?;
        let size = plane.checked_mul(4).ok_or("CDSP input channels overflow")?;
        let mut input = Vec::new();
        input
            .try_reserve_exact(size)
            .map_err(|_| "CDSP input allocation failed")?;
        for channel in 0..4 {
            let sx = if channel & 1 == 0 { -1isize } else { 1 };
            let sy = if channel & 2 == 0 { -1isize } else { 1 };
            for y in 0..ph {
                let iy = (y as isize - 2 + sy).clamp(0, height as isize - 1) as usize;
                for x in 0..pw {
                    let ix = (x as isize - 2 + sx).clamp(0, width as isize - 1) as usize;
                    input.push(pixels[iy * width + ix]);
                }
            }
        }
        let mut weights = vec![0.0f32; 4 * 4 * 9];
        for phase in 0..4 {
            let wx = crate::compute::interpolation::phase_weights((phase & 1) as u32, 2);
            let wy = crate::compute::interpolation::phase_weights((phase >> 1) as u32, 2);
            for dy in -2..=2 {
                for dx in -2..=2 {
                    let channel = usize::from(dx > 0) | (usize::from(dy > 0) << 1);
                    let kx = (dx - if dx > 0 { 1 } else { -1 } + 1) as usize;
                    let ky = (dy - if dy > 0 { 1 } else { -1 } + 1) as usize;
                    weights[((phase * 4 + channel) * 3 + ky) * 3 + kx] =
                        wy[(dy + 2) as usize] * wx[(dx + 2) as usize];
                }
            }
        }
        let planes = convolve(&input, pw, ph, 4, 4, &weights)?;
        let ow = width.checked_mul(2).ok_or("CDSP output width overflow")?;
        let oh = height.checked_mul(2).ok_or("CDSP output height overflow")?;
        let mut output = Vec::new();
        output
            .try_reserve_exact(ow.checked_mul(oh).ok_or("CDSP output area overflow")?)
            .map_err(|_| "CDSP output allocation failed")?;
        for y in 0..oh {
            for x in 0..ow {
                let phase = (y & 1) * 2 + (x & 1);
                let index = phase * plane + (y / 2 + 2) * pw + x / 2 + 2;
                output.push(planes[index]);
            }
        }
        Ok(output)
    }
    fn dispatch_inner(
        pixels: &[f32],
        width: usize,
        height: usize,
        scale: usize,
        prepared: Option<&Library>,
    ) -> Result<(Vec<f32>, &'static str, Option<String>), String> {
        let count = width
            .checked_mul(height)
            .ok_or("CDSP input dimensions overflow")?;
        let out_count = count
            .checked_mul(scale)
            .and_then(|n| n.checked_mul(scale))
            .ok_or("CDSP output dimensions overflow")?;
        let input_bytes = count
            .checked_mul(2)
            .ok_or("CDSP input byte count overflow")?;
        let output_bytes = out_count
            .checked_mul(2)
            .ok_or("CDSP output byte count overflow")?;
        if ![1, 2].contains(&scale)
            || count == 0
            || pixels.len() != count
            || width > u32::MAX as usize
            || height > u32::MAX as usize
            || pixels
                .iter()
                .any(|p| !p.is_finite() || !(0.0..=1.0).contains(p))
        {
            return Err("CDSP input dimensions or pixels invalid".into());
        }
        let package = driver_package()?;
        shell_path(&package)?;
        let dll_path = package.join("libcdsprpc.dll");
        if prepared.is_none() {
            verify_cdsp_library_isolated(&dll_path)?;
        }
        let _guard = DSP_LOCK
            .lock()
            .map_err(|_| "CDSP dispatch lock poisoned".to_string())?;
        if RETIRED.load(Ordering::Acquire) {
            return Err(
                "CDSP mapping or queue ownership unresolved; DSP submissions retired".into(),
            );
        }
        let own_dir = std::env::current_exe()
            .map_err(|err| format!("product executable path unavailable: {err}"))?
            .parent()
            .ok_or("product executable directory unavailable")?
            .to_path_buf();
        let skeleton = if own_dir.join("libdisc_signal.so").is_file() {
            own_dir.join("libdisc_signal.so")
        } else if own_dir.file_name().is_some_and(|n| n == "deps") {
            own_dir
                .parent()
                .map(|p| p.join("libdisc_signal.so"))
                .unwrap_or_else(|| own_dir.join("libdisc_signal.so"))
        } else {
            own_dir.join("libdisc_signal.so")
        };
        if !skeleton.is_file() || !skeleton.with_extension("cat").is_file() {
            return Err("product CDSP skeleton is not installed beside the executable".into());
        }
        let _search = SearchPath::install(&package)?;
        let owned = if prepared.is_none() {
            Some(Library::open(&package.join("libcdsprpc.dll"))?)
        } else {
            None
        };
        let library = prepared
            .or(owned.as_ref())
            .ok_or("CDSP library unavailable")?;
        if prepared.is_none() {
            session(library)?;
        }
        // SAFETY: signatures follow remote.h; the OEM library stays loaded through close.
        let open: RemoteOpen = unsafe { library.symbol(c"remote_handle64_open")? };
        let invoke: RemoteInvoke = unsafe { library.symbol(c"remote_handle64_invoke")? };
        let close: RemoteClose = unsafe { library.symbol(c"remote_handle64_close")? };
        let uri = b"file:///libdisc_signal.so?disc_signal_skel_handle_invoke&_modver=1.0&_dom=cdsp&_session=0\0";
        let mut handle = 0u64;
        let code = unsafe { open(uri.as_ptr(), &mut handle) };
        if code != 0 || handle == 0 {
            return Err(format!("OEM CDSP skeleton open failed: {code:#x}"));
        }
        struct OpenHandle<'a> {
            value: u64,
            close: RemoteClose,
            lib: &'a Library,
        }
        impl OpenHandle<'_> {
            fn retire(mut self) {
                self.lib.retain();
                self.value = 0;
            }
            fn finish(mut self) -> Result<(), String> {
                let code = unsafe { (self.close)(self.value) };
                self.value = 0;
                if code != 0 {
                    self.lib.retain();
                }
                if code != 0 {
                    Err(format!("OEM CDSP handle close failed: {code:#x}"))
                } else {
                    Ok(())
                }
            }
        }
        impl Drop for OpenHandle<'_> {
            fn drop(&mut self) {
                if self.value != 0 {
                    let code = unsafe { (self.close)(self.value) };
                    if code != 0 {
                        self.lib.retain();
                    }
                }
            }
        }
        let open_handle = OpenHandle {
            value: handle,
            close,
            lib: library,
        };
        let input = shared(&library, input_bytes)?;
        let output = shared(&library, output_bytes)?;
        let request = Request {
            width: width as u32,
            height: height as u32,
            scale: scale as u32,
            reserved: 0,
        };
        // SAFETY: both rpcmem allocations are aligned, mapped, and sized for these slices.
        unsafe {
            let values = std::slice::from_raw_parts_mut(input.ptr.cast::<u16>(), count);
            for (dst, src) in values.iter_mut().zip(pixels) {
                *dst = crate::compute::half::to_f16(*src);
            }
            std::slice::from_raw_parts_mut(output.ptr.cast::<u16>(), out_count).fill(0x7e00);
        }
        let mut args = [
            RemoteArg {
                pointer: (&request as *const Request).cast_mut().cast(),
                bytes: std::mem::size_of::<Request>(),
            },
            RemoteArg {
                pointer: input.ptr,
                bytes: input.bytes,
            },
            RemoteArg {
                pointer: output.ptr,
                bytes: output.bytes,
            },
        ];
        let mut queue_invoked = false;
        let queue_result = try_queue(
            &library,
            invoke,
            handle,
            &request,
            &input,
            &output,
            &mut queue_invoked,
        );
        if let Err(err) = &queue_result {
            if queue_invoked || RETIRED.load(Ordering::Acquire) {
                output.retire();
                input.retire();
                open_handle.retire();
                return Err(format!(
                    "CDSP queue execution uncertain; synchronous retry suppressed: {err}"
                ));
            }
        }
        if queue_result.is_err() {
            let code = unsafe { invoke(handle, 0x0202_0100, args.as_mut_ptr()) };
            if code != 0 {
                output.retire();
                input.retire();
                open_handle.retire();
                return Err(format!("OEM CDSP invocation failed: {code:#x}"));
            }
        }
        // SAFETY: synchronous DSP RPC invocation has completed and output remains allocated.
        let result = unsafe { std::slice::from_raw_parts(output.ptr.cast::<u16>(), out_count) }
            .iter()
            .map(|&x| crate::compute::half::from_f16(x))
            .collect::<Vec<_>>();
        output.finish()?;
        input.finish()?;
        open_handle.finish()?;
        if result
            .iter()
            .any(|x| !x.is_finite() || !(0.0..=1.0).contains(x))
        {
            return Err("CDSP returned invalid output".into());
        }
        let (mode, fallback) = match queue_result {
            Ok(()) => ("queue", None),
            Err(err) => ("synchronous", Some(err)),
        };
        Ok((result, mode, fallback))
    }
}

#[cfg(windows)]
pub(crate) use windows_driver::{
    open_verified_cdsp_library, resolve_cdsp_dll_path, VerifiedCdspLibrary,
};

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicUsize;
    use std::sync::Arc;

    const WORKER_MODE_ENV: &str = "DISC_TEST_SIGNAL_WORKER_MODE";
    const WORKER_OUT_ENV: &str = "DISC_TEST_SIGNAL_WORKER_OUT";
    const WORKER_PID_ENV: &str = "DISC_TEST_SIGNAL_WORKER_PID";

    fn healthy_simulated_report() -> Report {
        Report {
            request: CDSP_UNSIGNED_MODULE_REQUEST,
            file: Ok("simulated/libcdsprpc.dll".to_string()),
            library: Ok("simulated/libcdsprpc.dll".to_string()),
            shell: Ok("installed CDSP unsigned shell present".to_string()),
            session: Ok("OEM unsigned CDSP request accepted".to_string()),
            queue: Ok("DSP queue request and completion verified".to_string()),
            transport: Ok("queue".to_string()),
            unsigned: Ok("OEM CDSP skeleton returned verified probe output".to_string()),
        }
    }

    fn worker_command(mode: &str, out_path: &Path, pid_file: Option<&Path>) -> Command {
        let exe = std::env::current_exe().expect("test binary path");
        let mut cmd = Command::new(exe);
        cmd.arg("--exact")
            .arg("signal::tests::simulated_signal_worker_child_entry")
            .arg("--nocapture")
            .env(WORKER_MODE_ENV, mode)
            .env(WORKER_OUT_ENV, out_path);
        if let Some(pid_path) = pid_file {
            cmd.env(WORKER_PID_ENV, pid_path);
        } else {
            cmd.env_remove(WORKER_PID_ENV);
        }
        cmd
    }

    #[test]
    fn simulated_signal_worker_child_entry() {
        let Ok(mode) = std::env::var(WORKER_MODE_ENV) else {
            return;
        };
        if let Ok(pid_path) = std::env::var(WORKER_PID_ENV) {
            let _ = std::fs::write(pid_path, std::process::id().to_string());
        }
        let out_path = std::env::var(WORKER_OUT_ENV).expect("worker output path");
        match mode.as_str() {
            "hang" | "lib_hang" => {
                // Simulate a wedged LoadLibraryExW holding the loader lock forever.
                loop {
                    std::thread::park();
                }
            }
            "healthy" => {
                std::fs::write(out_path, encode_report(&healthy_simulated_report()))
                    .expect("write simulated healthy report");
            }
            "lib_healthy" => {
                std::fs::write(out_path, encode_library_result(&Ok(())))
                    .expect("write simulated healthy library status");
            }
            "crash" => {
                std::process::exit(99);
            }
            other => panic!("unexpected simulated worker mode: {other}"),
        }
    }

    #[test]
    fn report_wire_format_round_trips_ok_and_err_payloads() {
        let sample = Report {
            request: CDSP_UNSIGNED_MODULE_REQUEST,
            file: Ok("C:\\DriverStore\\libcdsprpc.dll".to_string()),
            library: Err("timed out\nwith newline & unicode ✓".to_string()),
            shell: Ok("shell:present=true".to_string()),
            session: Err("session unavailable".to_string()),
            queue: Err("queue unavailable".to_string()),
            transport: Ok("synchronous".to_string()),
            unsigned: Err("CDSP driver probe timed out".to_string()),
        };
        let encoded = encode_report(&sample);
        assert_eq!(decode_report(&encoded).unwrap(), sample);
    }

    #[test]
    fn library_wire_format_round_trips_ok_and_err() {
        assert_eq!(
            decode_library_result(&encode_library_result(&Ok(()))).unwrap(),
            Ok(())
        );
        let err = Err("load failed: 0x7e\nline2".to_string());
        assert_eq!(
            decode_library_result(&encode_library_result(&err)).unwrap(),
            err
        );
    }

    #[test]
    fn isolated_child_probe_times_out_kills_and_reaps_hanging_loader() {
        let pid_file = TempResultFile::new("hang-pid");
        let result_file = TempResultFile::new("hang-out");
        let timeout = Duration::from_millis(200);
        let started = Instant::now();
        let mut cmd = worker_command("hang", result_file.path(), Some(pid_file.path()));
        let err = run_isolated_child_probe(&mut cmd, result_file.path(), timeout)
            .expect_err("hanging child loader must time out");
        let elapsed = started.elapsed();
        assert!(
            elapsed < Duration::from_secs(5),
            "hanging loader probe did not return in bounded time: {elapsed:?}"
        );
        assert!(
            err.contains("timed out") && err.contains("DSP unavailable"),
            "unexpected timeout error: {err}"
        );
        // If the child had time to write its PID before kill, verify it is gone (reaped).
        #[cfg(unix)]
        if let Ok(text) = std::fs::read_to_string(pid_file.path()) {
            if let Ok(pid) = text.trim().parse::<i32>() {
                extern "C" {
                    fn kill(pid: i32, sig: i32) -> i32;
                }
                // SAFETY: `kill(pid, 0)` only checks process existence without sending a signal.
                let rc = unsafe { kill(pid, 0) };
                assert_ne!(
                    rc, 0,
                    "hung isolated worker pid {pid} survived timeout kill"
                );
            }
        }
    }

    #[test]
    fn concurrent_and_repeated_probes_do_not_accumulate_blocked_workers() {
        let coord = Arc::new(ProbeCoordinator::new());
        let spawns = Arc::new(AtomicUsize::new(0));
        let config = ProbeConfig {
            timeout: Duration::from_millis(200),
            failure_cooldown: Duration::from_secs(10),
        };

        let started = Instant::now();
        let mut handles = Vec::new();
        for _ in 0..8 {
            let coord = Arc::clone(&coord);
            let spawns = Arc::clone(&spawns);
            handles.push(std::thread::spawn(move || {
                coord.probe_with(config, 1, false, |timeout| {
                    spawns.fetch_add(1, Ordering::SeqCst);
                    let result_file = TempResultFile::new("conc-hang");
                    let mut cmd = worker_command("hang", result_file.path(), None);
                    match run_isolated_child_probe(&mut cmd, result_file.path(), timeout) {
                        Ok(report) => report,
                        Err(err) => Report::unavailable(err),
                    }
                })
            }));
        }
        for handle in handles {
            let report = handle.join().expect("caller thread joined");
            let reason = report
                .unsigned
                .expect_err("hung driver must be unavailable");
            assert!(reason.contains("timed out"), "{reason}");
        }
        assert_eq!(
            spawns.load(Ordering::SeqCst),
            1,
            "8 concurrent callers must share exactly one isolated worker"
        );

        // Repeated sequential probes during cooldown reuse the scoped failure
        // immediately without spawning additional hanging workers.
        let seq_started = Instant::now();
        for _ in 0..10 {
            let report = coord.probe_with(config, 1, false, |timeout| {
                spawns.fetch_add(1, Ordering::SeqCst);
                let result_file = TempResultFile::new("seq-hang");
                let mut cmd = worker_command("hang", result_file.path(), None);
                match run_isolated_child_probe(&mut cmd, result_file.path(), timeout) {
                    Ok(report) => report,
                    Err(err) => Report::unavailable(err),
                }
            });
            assert!(report.unsigned.is_err());
        }
        assert_eq!(
            spawns.load(Ordering::SeqCst),
            1,
            "repeated sequential probes within cooldown must not spawn extra workers"
        );
        assert!(
            seq_started.elapsed() < Duration::from_millis(100),
            "cooldown cache hit should return immediately, took {:?}",
            seq_started.elapsed()
        );
        assert!(
            started.elapsed() < Duration::from_secs(5),
            "combined concurrent + repeated probes exceeded bound: {:?}",
            started.elapsed()
        );
    }

    #[test]
    fn isolated_child_probe_uses_healthy_simulated_driver_and_recovers_from_hang() {
        let coord = ProbeCoordinator::new();
        let spawns = AtomicUsize::new(0);
        let config = ProbeConfig {
            timeout: Duration::from_millis(200),
            failure_cooldown: Duration::from_millis(80),
        };

        // 1. Driver initially hangs -> bounded scoped unavailable error.
        let wedged = coord.probe_with(config, 10, false, |timeout| {
            spawns.fetch_add(1, Ordering::SeqCst);
            let result_file = TempResultFile::new("rec-hang");
            let mut cmd = worker_command("hang", result_file.path(), None);
            match run_isolated_child_probe(&mut cmd, result_file.path(), timeout) {
                Ok(report) => report,
                Err(err) => Report::unavailable(err),
            }
        });
        assert!(wedged
            .unsigned
            .as_ref()
            .err()
            .is_some_and(|e| e.contains("timed out")));
        assert!(coord.snapshot().refresh_error.is_some());

        // 2. Driver recovers and cooldown elapses -> next probe succeeds.
        std::thread::sleep(Duration::from_millis(100));
        let recovered = coord.probe_with(config, 10, false, |timeout| {
            spawns.fetch_add(1, Ordering::SeqCst);
            let result_file = TempResultFile::new("rec-healthy");
            let mut cmd = worker_command("healthy", result_file.path(), None);
            match run_isolated_child_probe(&mut cmd, result_file.path(), timeout) {
                Ok(report) => report,
                Err(err) => Report::unavailable(err),
            }
        });
        assert!(recovered.unsigned.is_ok(), "{recovered:?}");
        assert!(recovered.transport.is_ok(), "{recovered:?}");
        assert!(coord.snapshot().refresh_error.is_none());
        assert_eq!(spawns.load(Ordering::SeqCst), 2);

        // 3. Subsequent probe with same healthy fingerprint reuses verified cache.
        let cached = coord.probe_with(config, 10, false, |_| {
            spawns.fetch_add(1, Ordering::SeqCst);
            unreachable!("healthy cache should be reused")
        });
        assert_eq!(cached, recovered);
        assert_eq!(spawns.load(Ordering::SeqCst), 2);
    }

    #[test]
    fn isolated_child_probe_reports_abnormal_worker_exit_with_scoped_reason() {
        let result_file = TempResultFile::new("crash-out");
        let mut cmd = worker_command("crash", result_file.path(), None);
        let err = run_isolated_child_probe(&mut cmd, result_file.path(), Duration::from_secs(5))
            .expect_err("crashing worker must report scoped error");
        assert!(
            err.contains("exited abnormally") && err.contains("DSP unavailable"),
            "{err}"
        );
    }

    #[test]
    fn probe_config_defaults_match_cited_constants() {
        let defaults = ProbeConfig::default();
        assert_eq!(defaults.timeout, PROBE_TIMEOUT);
        assert_eq!(defaults.failure_cooldown, PROBE_FAILURE_COOLDOWN);
        assert_eq!(PROBE_TIMEOUT, Duration::from_secs(10));
        assert_eq!(PROBE_FAILURE_COOLDOWN, Duration::from_secs(60));
    }

    #[test]
    fn spawn_and_wait_error_terminates_and_reaps_worker() {
        let pid_file = TempResultFile::new("wait-err-pid");
        let result_file = TempResultFile::new("wait-err-out");
        let mut cmd = worker_command("hang", result_file.path(), Some(pid_file.path()));
        let pid_path = pid_file.path().to_path_buf();
        let mut observed_pid: Option<u32> = None;

        let err = spawn_and_wait_with(
            &mut cmd,
            Duration::from_secs(5),
            "driver probe",
            |child, _| {
                observed_pid = Some(child.id());
                // Wait briefly until the child actually starts and writes its PID
                // (or up to 2 s) so we verify termination of a live parked process.
                let wait_start = Instant::now();
                while wait_start.elapsed() < Duration::from_secs(2) {
                    if pid_path.is_file() {
                        break;
                    }
                    std::thread::sleep(Duration::from_millis(10));
                }
                Err("simulated wait syscall failure".to_string())
            },
        )
        .expect_err("wait error must return scoped failure");

        assert!(
            err.contains("wait failed")
                && err.contains("simulated wait syscall failure")
                && err.contains("DSP unavailable"),
            "unexpected wait error message: {err}"
        );

        #[cfg(unix)]
        {
            let pid = std::fs::read_to_string(pid_file.path())
                .ok()
                .and_then(|text| text.trim().parse::<i32>().ok())
                .or_else(|| observed_pid.map(|p| p as i32))
                .expect("child pid recorded");
            extern "C" {
                fn kill(pid: i32, sig: i32) -> i32;
            }
            // SAFETY: `kill(pid, 0)` only checks process table existence without sending a signal.
            // A zombie still returns `0`; only a terminated AND reaped process returns `-1` (`ESRCH`).
            let rc = unsafe { kill(pid, 0) };
            let os_err = std::io::Error::last_os_error();
            assert_eq!(
                rc, -1,
                "worker pid {pid} survived or remained un-reaped after wait error"
            );
            assert_eq!(
                os_err.raw_os_error(),
                Some(3),
                "expected ESRCH (3) proving child pid {pid} was terminated and reaped, got {os_err:?}"
            );
        }
    }

    #[test]
    fn maybe_run_probe_worker_handles_report_library_only_and_missing_args() {
        assert_eq!(
            maybe_run_probe_worker(&["disc-library".to_string(), "--version".to_string()]),
            None
        );
        assert_eq!(
            maybe_run_probe_worker(&["disc-library".to_string(), PROBE_WORKER_ARG.to_string()]),
            Some(2)
        );
        assert_eq!(
            maybe_run_probe_worker(&[
                "disc-library".to_string(),
                PROBE_WORKER_ARG.to_string(),
                PROBE_LIBRARY_ONLY_ARG.to_string(),
                "missing_out.dll".to_string(),
            ]),
            Some(2)
        );

        let report_file = TempResultFile::new("worker-report");
        let code = maybe_run_probe_worker(&[
            "disc-library".to_string(),
            PROBE_WORKER_ARG.to_string(),
            report_file.path().display().to_string(),
        ]);
        assert_eq!(code, Some(0));
        let decoded = decode_report(&std::fs::read_to_string(report_file.path()).unwrap())
            .expect("worker must emit valid wire report");
        assert_eq!(decoded.request, CDSP_UNSIGNED_MODULE_REQUEST);
        #[cfg(not(windows))]
        assert_eq!(decoded.unsigned, Err(NON_WINDOWS_REASON.to_string()));

        let lib_file = TempResultFile::new("worker-lib");
        let lib_code = maybe_run_probe_worker(&[
            "disc-library".to_string(),
            PROBE_WORKER_ARG.to_string(),
            PROBE_LIBRARY_ONLY_ARG.to_string(),
            "nonexistent_libcdsprpc.dll".to_string(),
            lib_file.path().display().to_string(),
        ]);
        assert_eq!(lib_code, Some(0));
        let lib_decoded = decode_library_result(&std::fs::read_to_string(lib_file.path()).unwrap())
            .expect("worker must emit valid library status");
        assert!(lib_decoded.is_err());
    }

    #[test]
    fn worker_binary_name_matches_product_executables() {
        assert!(is_worker_binary_name(Path::new("disc-library.exe")));
        assert!(is_worker_binary_name(Path::new("DISC-NODE.EXE")));
        assert!(is_worker_binary_name(Path::new("/usr/bin/disc-library")));
        assert!(is_worker_binary_name(Path::new("/usr/bin/DISC-NODE")));
        #[cfg(windows)]
        assert!(is_worker_binary_name(Path::new("C:\\bin\\DISC-NODE.EXE")));
        assert!(!is_worker_binary_name(Path::new("disc-client.exe")));
        assert!(!is_worker_binary_name(Path::new(
            "dsp_probe_timeout-1234.exe"
        )));
    }

    #[test]
    fn library_preflight_isolates_hanging_load_and_recovers_when_healthy() {
        let preflight = LibraryPreflightCoordinator::new();
        let config = ProbeConfig {
            timeout: Duration::from_millis(200),
            failure_cooldown: Duration::from_millis(80),
        };
        let err = preflight
            .verify_with(config, 42, |timeout| {
                let result_file = TempResultFile::new("lib-hang");
                let mut cmd = worker_command("lib_hang", result_file.path(), None);
                run_isolated_library_probe(&mut cmd, result_file.path(), timeout)
            })
            .expect_err("hanging library load must time out");
        assert!(err.contains("timed out"), "{err}");

        // Within cooldown, cached failure returns without re-spawning.
        let cached_err = preflight
            .verify_with(config, 42, |_| unreachable!("cooldown must hold"))
            .expect_err("cached failure expected");
        assert_eq!(cached_err, err);

        // After fingerprint change (or cooldown), healthy library preflight succeeds.
        preflight
            .verify_with(config, 43, |timeout| {
                let result_file = TempResultFile::new("lib-healthy");
                let mut cmd = worker_command("lib_healthy", result_file.path(), None);
                run_isolated_library_probe(&mut cmd, result_file.path(), timeout)
            })
            .expect("healthy library preflight must recover");

        // Verify metadata hashing helper handles nonexistent and real files deterministically.
        let temp = TempResultFile::new("hash-meta");
        std::fs::write(temp.path(), b"stub").unwrap();
        assert_eq!(
            hash_path_metadata(temp.path()),
            hash_path_metadata(temp.path())
        );
    }
}
