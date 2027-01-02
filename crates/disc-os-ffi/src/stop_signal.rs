//! A cooperative interrupt flag shared by the product's recording loops.
//!
//! SIGINT/SIGTERM on Unix and Ctrl+C/Ctrl+Break on Windows set the flag; the
//! recording loop polls it, stops the capture, restores the speaker mute it
//! owns, flushes the file, and re-raises the signal with the disposition that
//! was in place before the guard installed. The flag is never cleared while
//! the process lives: an interrupt asked for once stops every recording that
//! is still running and ends the process the way the application would have.

use std::sync::atomic::{AtomicBool, Ordering};

static STOPPED: AtomicBool = AtomicBool::new(false);

/// Whether an interrupt has been requested since the process started.
pub fn stop_requested() -> bool {
    STOPPED.load(Ordering::Acquire)
}

/// The signal number the interrupt arrived on, or zero when none has. Set by
/// the platform handler before the flag, so the recording loop can re-raise
/// exactly the signal the user sent.
#[cfg(unix)]
pub fn stop_signal() -> u32 {
    STOP_SIGNO.load(Ordering::Relaxed)
}

#[cfg(windows)]
pub fn stop_signal() -> u32 {
    STOP_SIGNAL.load(Ordering::Relaxed)
}

#[cfg(unix)]
static STOP_SIGNO: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);

#[cfg(windows)]
static STOP_SIGNAL: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);

/// A guard that owns the process-wide interrupt handler for one recording.
///
/// Installing copies the disposition found in place, keeps the prior signal
/// mask, and restores that exact disposition when the guard drops. The
/// handler itself only records the signal number and sets the flag; every
/// decision is made by the recording loop that polls it.
pub struct StopSignalGuard {
    #[cfg(unix)]
    saved: Vec<SavedAction>,
    #[cfg(windows)]
    installed: bool,
}

#[cfg(unix)]
struct SavedAction {
    signo: i32,
    action: SigAction,
}

/// The glibc `struct sigaction` on x86_64: the handler at offset 0, a
/// 128-byte signal mask at offset 8, the flags at offset 136 and the
/// restorer pointer at offset 144. The kernel's own layout (flags at offset
/// 8) is not what the libc call expects, so the fields are spelled out here
/// instead of guessed from the syscall struct.
#[cfg(unix)]
#[repr(C)]
struct SigAction {
    handler: usize,
    mask: [u64; 16],
    flags: i32,
    _pad: i32,
    restorer: usize,
}

#[cfg(unix)]
const SIGINT: i32 = 2;
#[cfg(unix)]
const SIGTERM: i32 = 15;

#[cfg(unix)]
extern "C" {
    fn sigaction(signum: i32, act: *const SigAction, old: *mut SigAction) -> i32;
    fn kill(pid: i32, sig: i32) -> i32;
    fn getpid() -> i32;
}

#[cfg(unix)]
unsafe extern "C" fn record_stop(sig: i32) {
    STOP_SIGNO.store(sig as u32, Ordering::Relaxed);
    STOPPED.store(true, Ordering::Release);
}

#[cfg(unix)]
impl StopSignalGuard {
    /// Installs the interrupt handler for SIGINT and SIGTERM, saving each
    /// prior disposition. SAFETY: the handler address and the saved-action
    /// buffers outlive every signal delivery because the guard owns them for
    /// the whole recording, and the handler only touches two atomics.
    pub fn install() -> Self {
        let mut saved = Vec::new();
        for signo in [SIGINT, SIGTERM] {
            let mut prior = SigAction {
                handler: 0,
                mask: [0; 16],
                flags: 0,
                _pad: 0,
                restorer: 0,
            };
            let rc = unsafe { sigaction(signo, std::ptr::null(), &mut prior) };
            if rc != 0 {
                continue;
            }
            let action = SigAction {
                handler: record_stop as *const () as usize,
                mask: prior.mask,
                // Keep the prior flags (such as SA_RESTART) while clearing
                // SA_RESETHAND (which would reset to SIG_DFL on first delivery)
                // and SA_SIGINFO (record_stop uses the single-argument handler
                // signature).
                flags: prior.flags & !((0x8000_0000u32 | 0x0000_0004u32) as i32),
                _pad: 0,
                restorer: prior.restorer,
            };
            let mut replaced = SigAction {
                handler: 0,
                mask: [0; 16],
                flags: 0,
                _pad: 0,
                restorer: 0,
            };
            let rc = unsafe { sigaction(signo, &action, &mut replaced) };
            if rc == 0 {
                saved.push(SavedAction {
                    signo,
                    action: replaced,
                });
            }
        }
        Self { saved }
    }

    /// Restores every saved disposition. SAFETY: the saved actions describe
    /// dispositions the process really had, and no handler runs between the
    /// restore and the caller's next step because the flag already told the
    /// recording loop to stop.
    fn restore(&mut self) {
        for entry in self.saved.drain(..) {
            unsafe {
                sigaction(entry.signo, &entry.action, std::ptr::null_mut());
            }
        }
    }
}

#[cfg(unix)]
impl Drop for StopSignalGuard {
    fn drop(&mut self) {
        self.restore();
    }
}

/// Re-raises the interrupt signal with the disposition that was in place
/// before the guard installed, so the process ends the way the application
/// would have ended it. SAFETY: `kill` with the process's own pid only
/// delivers a signal; the handler table was already restored by the guard's
/// drop before this runs.
pub fn reraise_stop() {
    #[cfg(unix)]
    {
        if stop_requested() {
            let sig = STOP_SIGNO.load(Ordering::Relaxed);
            if sig != 0 {
                unsafe {
                    kill(getpid(), sig as i32);
                }
            }
        }
    }
    #[cfg(windows)]
    {
        // The recording handler consumed this event before the server or
        // UI handler could see it. Forward it after every encoder drained.
        if stop_requested() {
            crate::fs::request_shutdown();
        }
    }
}

#[cfg(windows)]
type ConsoleHandler = unsafe extern "system" fn(u32) -> i32;

#[cfg(windows)]
extern "system" {
    fn SetConsoleCtrlHandler(handler: ConsoleHandler, add: i32) -> i32;
}

#[cfg(windows)]
const CTRL_C_EVENT: u32 = 0;
#[cfg(windows)]
const CTRL_BREAK_EVENT: u32 = 1;
#[cfg(windows)]
const CTRL_CLOSE_EVENT: u32 = 2;
#[cfg(windows)]
const CTRL_LOGOFF_EVENT: u32 = 5;
#[cfg(windows)]
const CTRL_SHUTDOWN_EVENT: u32 = 6;

#[cfg(windows)]
unsafe extern "system" fn record_stop(ctrl: u32) -> i32 {
    if matches!(
        ctrl,
        CTRL_C_EVENT | CTRL_BREAK_EVENT | CTRL_CLOSE_EVENT | CTRL_LOGOFF_EVENT
            | CTRL_SHUTDOWN_EVENT
    ) {
        STOP_SIGNAL.store(ctrl, Ordering::Relaxed);
        STOPPED.store(true, Ordering::Relaxed);
        1
    } else {
        0
    }
}

#[cfg(windows)]
impl StopSignalGuard {
    /// Installs the console interrupt handler. The console handler list is a
    /// stack: removing this entry on drop restores whatever handler the
    /// application had installed before.
    pub fn install() -> Self {
        let installed = unsafe { SetConsoleCtrlHandler(record_stop, 1) != 0 };
        Self { installed }
    }
}

#[cfg(windows)]
impl Drop for StopSignalGuard {
    fn drop(&mut self) {
        if self.installed {
            unsafe {
                SetConsoleCtrlHandler(record_stop, 0);
            }
        }
    }
}

