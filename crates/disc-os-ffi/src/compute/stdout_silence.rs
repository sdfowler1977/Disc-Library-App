//! Process-synchronized RAII guard silencing native C and OS stdout during QNN
//! library initialization, HTP graph preparation, finalization, and execution.
//!
//! Qualcomm's `QnnHtpPrepare` library writes multi-kilobyte graph-preparation
//! stage summaries directly to C `stdout` (CRT `FILE*` / descriptor 1 / Win32
//! `STD_OUTPUT_HANDLE`), bypassing `QnnLog_create`. Holding [`StdoutSilence`]
//! redirects descriptor 1 and (on Windows) `STD_OUTPUT_HANDLE` to the null
//! device under a process-wide lock, flushes any buffered C `stdout` bytes into
//! the null sink before restoration, and restores the original descriptor and
//! handle unconditionally in [`Drop`] across early returns, errors, and panics.
//!
//! Setting `DISC_LIBRARY_QNN_LOG=verbose` bypasses silencing so native stage
//! traces remain visible during explicit diagnostic sessions.

use std::marker::PhantomData;
use std::sync::{Condvar, Mutex};
use std::thread::ThreadId;

struct RedirectState {
    owner: Option<ThreadId>,
    depth: usize,
    saved: Option<os::SavedStdout>,
}

static REDIRECT: (Mutex<RedirectState>, Condvar) = (
    Mutex::new(RedirectState {
        owner: None,
        depth: 0,
        saved: None,
    }),
    Condvar::new(),
);

/// RAII scope guard that redirects native C/OS stdout to the null sink unless
/// verbose QNN diagnostics (`DISC_LIBRARY_QNN_LOG=verbose`) are enabled.
///
/// The guard is process-synchronized across threads and reentrant on the
/// owning thread, so holding an outer guard across an entire HTP verification
/// or prepare/finalize/execute sequence incurs a single OS descriptor redirect
/// even when inner QNN helpers also acquire a guard.
pub struct StdoutSilence {
    active: bool,
    // Holds Rust's process-wide reentrant stdout lock while FD 1 is redirected
    // so unrelated threads calling `println!` / `std::io::stdout()` wait until
    // FD 1 is restored instead of losing output to the null sink. Rust drops
    // struct fields strictly after `Drop::drop`, so FD 1 is always restored
    // before the stdout lock is released.
    _stdout_lock: Option<std::io::StdoutLock<'static>>,
    _not_send: PhantomData<*mut ()>,
}

impl StdoutSilence {
    /// Enter a stdout-silenced scope governed by `DISC_LIBRARY_QNN_LOG`.
    pub fn enter() -> Self {
        let env_value = std::env::var(super::QNN_LOG_ENV).ok();
        Self::enter_for(env_value.as_deref())
    }

    /// Enter a stdout-silenced scope for an explicit `DISC_LIBRARY_QNN_LOG`
    /// value (`Some("verbose")` bypasses silencing; all other values silence).
    pub fn enter_for(log_env: Option<&str>) -> Self {
        if !super::qnn_stdout_silence_for(log_env) {
            return Self {
                active: false,
                _stdout_lock: None,
                _not_send: PhantomData,
            };
        }
        let stdout_lock = std::io::stdout().lock();
        let current = std::thread::current().id();
        let (lock, cvar) = &REDIRECT;
        let mut state = lock.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
        while state.owner.is_some_and(|owner| owner != current) {
            state = cvar
                .wait(state)
                .unwrap_or_else(|poisoned| poisoned.into_inner());
        }
        if state.depth == 0 {
            state.saved = Some(os::redirect_to_null());
            state.owner = Some(current);
            state.depth = 1;
        } else {
            state.depth += 1;
        }
        drop(state);
        Self {
            active: true,
            _stdout_lock: Some(stdout_lock),
            _not_send: PhantomData,
        }
    }
}

impl Drop for StdoutSilence {
    fn drop(&mut self) {
        if !self.active {
            return;
        }
        let (lock, cvar) = &REDIRECT;
        let mut state = lock.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
        state.depth = state.depth.saturating_sub(1);
        if state.depth == 0 {
            if let Some(saved) = state.saved.take() {
                os::restore_stdout(saved);
            }
            state.owner = None;
            cvar.notify_all();
        }
    }
}

#[cfg(windows)]
mod os {
    use std::ffi::{c_char, c_void};
    use std::io::Write;
    use std::ptr::null_mut;
    use std::sync::OnceLock;

    type Handle = isize;

    const _: () = assert!(std::mem::size_of::<*mut c_void>() == std::mem::size_of::<Handle>());

    const STD_OUTPUT_HANDLE: u32 = (-11i32) as u32;
    const INVALID_HANDLE_RAW: Handle = -1;
    const GENERIC_WRITE: u32 = 0x4000_0000;
    const FILE_SHARE_READ: u32 = 0x0000_0001;
    const FILE_SHARE_WRITE: u32 = 0x0000_0002;
    const OPEN_EXISTING: u32 = 3;
    const FILE_ATTRIBUTE_NORMAL: u32 = 0x0000_0080;
    const O_WRONLY: i32 = 0x0001;
    const O_NOINHERIT: i32 = 0x0080;

    #[link(name = "kernel32")]
    extern "system" {
        fn GetStdHandle(std_handle: u32) -> Handle;
        fn SetStdHandle(std_handle: u32, handle: Handle) -> i32;
        fn CreateFileW(
            file_name: *const u16,
            desired_access: u32,
            share_mode: u32,
            security_attributes: *mut c_void,
            creation_disposition: u32,
            flags_and_attributes: u32,
            template_file: Handle,
        ) -> Handle;
    }

    extern "C" {
        fn fflush(stream: *mut c_void) -> i32;
        fn _dup(fd: i32) -> i32;
        fn _dup2(src_fd: i32, dst_fd: i32) -> i32;
        fn _open(filename: *const c_char, oflag: i32, ...) -> i32;
        fn _close(fd: i32) -> i32;
        fn _get_osfhandle(fd: i32) -> isize;
    }

    #[derive(Clone, Copy)]
    enum SavedStdHandle {
        /// `STD_OUTPUT_HANDLE` originally shared CRT FD 1's underlying handle,
        /// which `_dup2(nul_fd, 1)` closed and replaced; on Drop, set
        /// `STD_OUTPUT_HANDLE` to the fresh live handle `_dup2(saved_fd, 1)`
        /// installed on CRT FD 1.
        SharedWithFd1,
        /// `STD_OUTPUT_HANDLE` was `NULL`, `INVALID_HANDLE_VALUE` (e.g. GUI
        /// subsystem), or an independent handle not closed by `_dup2`; restore
        /// its exact value verbatim.
        Verbatim(isize),
        /// `STD_OUTPUT_HANDLE` was left untouched because `NUL` could not open.
        Unchanged,
    }

    pub(super) struct SavedStdout {
        saved_fd: i32,
        nul_fd: i32,
        fd_redirected: bool,
        std_handle: SavedStdHandle,
    }

    fn is_valid_raw_handle(raw: isize) -> bool {
        raw != 0 && raw != INVALID_HANDLE_RAW
    }

    /// Process-lifetime Win32 `NUL` handle so any DLL dynamically loaded while
    /// stdout is silenced receives a permanently valid `NUL` sink even if its
    /// runtime caches `GetStdHandle(STD_OUTPUT_HANDLE)`.
    fn persistent_nul_handle() -> Handle {
        static NUL_HANDLE: OnceLock<Handle> = OnceLock::new();
        *NUL_HANDLE.get_or_init(|| {
            let nul_wide: [u16; 4] = [b'N' as u16, b'U' as u16, b'L' as u16, 0];
            // SAFETY: `nul_wide` is a NUL-terminated UTF-16 device path ("NUL"),
            // non-inheritable (null security attributes), opened write-shared.
            unsafe {
                CreateFileW(
                    nul_wide.as_ptr(),
                    GENERIC_WRITE,
                    FILE_SHARE_READ | FILE_SHARE_WRITE,
                    null_mut(),
                    OPEN_EXISTING,
                    FILE_ATTRIBUTE_NORMAL,
                    0,
                )
            }
        })
    }

    pub(super) fn redirect_to_null() -> SavedStdout {
        let _ = std::io::stdout().flush();
        // SAFETY: `fflush(NULL)` flushes all open C runtime output streams
        // (including `stdout`) before descriptor 1 is redirected.
        unsafe {
            let _ = fflush(null_mut());
        }

        // SAFETY: `GetStdHandle` and `_get_osfhandle(1)` query the current
        // Win32 standard output handle and CRT descriptor 1 handle without
        // mutating state; UCRT initializes FD 1 even in GUI subsystem apps.
        let orig_std_raw = unsafe { GetStdHandle(STD_OUTPUT_HANDLE) };
        let orig_fd1_raw = unsafe { _get_osfhandle(1) };

        // Save CRT FD 1 only when it currently backs a real OS handle (>= 0).
        // In GUI subsystem apps without a console, `_get_osfhandle(1)` is -2
        // (`_NO_CONSOLE_FILENO`) or -1; skipping `_dup(1)` avoids duplicating
        // a sentinel handle while still allowing FD 1 to route to NUL.
        let saved_fd = if orig_fd1_raw >= 0 {
            // SAFETY: FD 1 holds a live OS handle, so `_dup(1)` safely duplicates it.
            unsafe { _dup(1) }
        } else {
            -1
        };

        // SAFETY: `c"NUL"` is a static NUL-terminated device name; `_O_NOINHERIT`
        // prevents child processes from inheriting the temporary descriptor.
        let nul_fd = unsafe { _open(c"NUL".as_ptr(), O_WRONLY | O_NOINHERIT, 0) };

        let can_redirect_fd1 = nul_fd >= 0 && (orig_fd1_raw < 0 || saved_fd >= 0);
        let fd_redirected = if can_redirect_fd1 {
            // SAFETY: `nul_fd` is a valid open CRT descriptor and destination 1 is stdout.
            unsafe { _dup2(nul_fd, 1) == 0 }
        } else {
            false
        };

        let nul_handle_raw = persistent_nul_handle();
        let std_handle = if is_valid_raw_handle(nul_handle_raw) {
            let mode = if fd_redirected && saved_fd >= 0 && orig_std_raw == orig_fd1_raw {
                SavedStdHandle::SharedWithFd1
            } else {
                SavedStdHandle::Verbatim(orig_std_raw)
            };
            // SAFETY: `nul_handle_raw` is a live Win32 handle to the NUL device.
            unsafe {
                let _ = SetStdHandle(STD_OUTPUT_HANDLE, nul_handle_raw as Handle);
            }
            mode
        } else if fd_redirected && saved_fd >= 0 && orig_std_raw == orig_fd1_raw {
            SavedStdHandle::SharedWithFd1
        } else {
            SavedStdHandle::Unchanged
        };

        SavedStdout {
            saved_fd,
            nul_fd,
            fd_redirected,
            std_handle,
        }
    }

    pub(super) fn restore_stdout(saved: SavedStdout) {
        let _ = std::io::stdout().flush();
        // Flush any buffered C `FILE* stdout` bytes written by QNN/HTP while
        // FD 1 still points to NUL so zero trace bytes leak after restoration.
        // SAFETY: `fflush(NULL)` flushes all open C runtime output streams.
        unsafe {
            let _ = fflush(null_mut());
        }

        if saved.saved_fd >= 0 {
            if saved.fd_redirected {
                // SAFETY: `saved.saved_fd` is the live duplicate created by `_dup(1)`.
                unsafe {
                    let _ = _dup2(saved.saved_fd, 1);
                }
            }
            // SAFETY: `saved.saved_fd` is owned exclusively by `SavedStdout` and closed once.
            unsafe {
                let _ = _close(saved.saved_fd);
            }
        }

        if saved.nul_fd >= 0 {
            // SAFETY: `saved.nul_fd` is owned exclusively by `SavedStdout` and closed once.
            unsafe {
                let _ = _close(saved.nul_fd);
            }
        }

        match saved.std_handle {
            SavedStdHandle::SharedWithFd1 => {
                // SAFETY: `_dup2(saved_fd, 1)` installed a fresh live OS handle on FD 1.
                let restored_raw = unsafe { _get_osfhandle(1) };
                if restored_raw >= 0 {
                    // SAFETY: `restored_raw` is the live Win32 handle backing restored FD 1.
                    unsafe {
                        let _ = SetStdHandle(STD_OUTPUT_HANDLE, restored_raw as Handle);
                    }
                }
            }
            SavedStdHandle::Verbatim(raw) => {
                // SAFETY: `raw` is the original handle value (`NULL`, `INVALID_HANDLE_VALUE`,
                // or an independent handle not closed by `_dup2`).
                unsafe {
                    let _ = SetStdHandle(STD_OUTPUT_HANDLE, raw as Handle);
                }
            }
            SavedStdHandle::Unchanged => {}
        }
    }
}

#[cfg(unix)]
mod os {
    use std::ffi::{c_char, c_void};
    use std::io::Write;
    use std::ptr::null_mut;

    const STDOUT_FD: i32 = 1;
    const O_WRONLY: i32 = 1;
    const F_SETFD: i32 = 2;
    const FD_CLOEXEC: i32 = 1;

    extern "C" {
        fn fflush(stream: *mut c_void) -> i32;
        fn dup(oldfd: i32) -> i32;
        fn dup2(oldfd: i32, newfd: i32) -> i32;
        fn open(path: *const c_char, oflag: i32, ...) -> i32;
        fn close(fd: i32) -> i32;
        fn fcntl(fd: i32, cmd: i32, ...) -> i32;
    }

    pub(super) struct SavedStdout {
        saved_fd: i32,
        redirected: bool,
        was_closed: bool,
    }

    pub(super) fn redirect_to_null() -> SavedStdout {
        let _ = std::io::stdout().flush();
        // SAFETY: `fflush(NULL)` flushes all open C runtime output streams
        // before descriptor 1 is redirected to `/dev/null`.
        unsafe {
            let _ = fflush(null_mut());
        }

        // SAFETY: `dup(1)` duplicates descriptor 1 if open or returns -1 (EBADF)
        // without failing the caller when descriptor 1 is closed.
        let saved_fd = unsafe { dup(STDOUT_FD) };
        if saved_fd >= 0 {
            // SAFETY: `saved_fd` is a valid open descriptor; `FD_CLOEXEC`
            // keeps the saved stdout pipe/tty private to this process.
            unsafe {
                let _ = fcntl(saved_fd, F_SETFD, FD_CLOEXEC);
            }
        }

        // SAFETY: `c"/dev/null"` is a static NUL-terminated path opened write-only.
        let nul_fd = unsafe { open(c"/dev/null".as_ptr(), O_WRONLY, 0) };
        if nul_fd < 0 {
            if saved_fd >= 0 {
                // SAFETY: `saved_fd` was opened by `dup` above and is closed once.
                unsafe {
                    let _ = close(saved_fd);
                }
            }
            return SavedStdout {
                saved_fd: -1,
                redirected: false,
                was_closed: false,
            };
        }

        let was_closed = saved_fd < 0;
        let redirected = if nul_fd == STDOUT_FD {
            true
        } else {
            // SAFETY: `nul_fd` is a valid open descriptor for `/dev/null`.
            let ok = unsafe { dup2(nul_fd, STDOUT_FD) >= 0 };
            // SAFETY: `nul_fd != STDOUT_FD` is owned locally and closed once.
            unsafe {
                let _ = close(nul_fd);
            }
            ok
        };

        SavedStdout {
            saved_fd,
            redirected,
            was_closed,
        }
    }

    pub(super) fn restore_stdout(saved: SavedStdout) {
        let _ = std::io::stdout().flush();
        // Flush any buffered C `FILE* stdout` bytes while descriptor 1 still
        // points to `/dev/null` so nothing leaks after descriptor restoration.
        // SAFETY: `fflush(NULL)` flushes all open C runtime output streams.
        unsafe {
            let _ = fflush(null_mut());
        }

        if saved.saved_fd >= 0 {
            if saved.redirected {
                // SAFETY: `saved.saved_fd` is the live duplicate of original FD 1.
                unsafe {
                    let _ = dup2(saved.saved_fd, STDOUT_FD);
                }
            }
            // SAFETY: `saved.saved_fd` is owned exclusively by `SavedStdout` and closed once.
            unsafe {
                let _ = close(saved.saved_fd);
            }
        } else if saved.was_closed && saved.redirected {
            // Descriptor 1 was originally closed before entering the guard;
            // close the `/dev/null` placeholder to restore the original state.
            // SAFETY: descriptor 1 holds the `/dev/null` descriptor installed above.
            unsafe {
                let _ = close(STDOUT_FD);
            }
        }
    }
}

#[cfg(not(any(windows, unix)))]
mod os {
    pub(super) struct SavedStdout;

    pub(super) fn redirect_to_null() -> SavedStdout {
        SavedStdout
    }

    pub(super) fn restore_stdout(_saved: SavedStdout) {}
}

