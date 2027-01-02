//! A cooperative interrupt flag shared by the product's recording loops.
//!
//! SIGINT/SIGTERM on Unix and Ctrl+C/Ctrl+Break on Windows set the flag; the
//! recording loop polls it, stops the capture, restores the speaker mute it
//! owns, flushes the file, and re-raises the signal with the disposition that
//! was in place before the guard installed. The flag is never cleared while
//! the process lives: an interrupt asked for once stops every recording that
//! is still running and ends the process the way the application would have.
//!
//! # Unix signal widths
//!
//! The Unix half calls `sigaction` directly, so every width it depends on is
//! pinned to the value the platform publishes:
//!
//! | Width | Value | Reference |
//! |---|---|---|
//! | Kernel signal set | 1 word = 8 bytes = 64 signals | `_NSIG` = 64 and `_NSIG_WORDS` = `_NSIG / _NSIG_BPW` = 1 in `include/uapi/asm-generic/signal.h`; glibc passes `_NSIG / 8` = 8 bytes to `rt_sigaction`. MIPS: `_NSIG` = 128 and `_NSIG_WORDS` = 2 in `arch/mips/include/uapi/asm/signal.h`, so 2 words = 16 bytes |
//! | C library signal set | 16 words = 128 bytes | `_SIGSET_NWORDS` = 1024 / (8 * `sizeof(unsigned long int)`) = 16 in `bits/types/__sigset_t.h` |
//! | `struct sigaction` | 152 bytes: handler at 0, mask at 8, flags at 136, restorer at 144 | field order from glibc `bits/sigaction.h`, LP64 x86-64 offsets |
//! | `SA_SIGINFO` | `0x00000004` | `include/uapi/asm-generic/signal-defs.h` |
//! | `SA_RESETHAND` | `0x80000000` | `include/uapi/asm-generic/signal-defs.h` |
//! | `SA_RESTART` | `0x10000000` | `include/uapi/asm-generic/signal-defs.h` |
//! | `SA_RESTORER` | `0x04000000` | `arch/x86/include/uapi/asm/signal.h` |
//! | `SIG_UNBLOCK` | 1 | glibc `bits/sigaction.h`, where `SIG_BLOCK` = 0 and `SIG_SETMASK` = 2 |
//! | `SIG_DFL` / `SIG_IGN` | 0 / 1 | glibc `bits/signum-generic.h` |
//! | `SIGINT` / `SIGTERM` | 2 / 15 | `include/uapi/asm-generic/signal.h` |
//! | Signal numbers | one-based, so signal `n` is bit `n - 1` | glibc `bits/sigset.h` |
//!
//! The kernel fills in one word of the mask on x86-64 and AArch64 (two on
//! MIPS) and leaves the rest of the C library's 16-word signal set
//! untouched, so the guard clears them before it compares a disposition or
//! installs one.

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
/// restorer pointer at offset 144, 152 bytes in all. The field order comes
/// from glibc `bits/sigaction.h` (handler, `__sigset_t` mask, flags,
/// restorer) and the offsets follow from that order under the LP64 x86-64
/// layout, with the 128-byte `__sigset_t` of `bits/types/__sigset_t.h` at
/// offset 8. The kernel's own layout (flags at offset 8) is not what the
/// libc call expects, so the fields are spelled out here instead of guessed
/// from the syscall struct.
#[cfg(unix)]
#[repr(C)]
struct SigAction {
    handler: usize,
    mask: [u64; 16],
    flags: i32,
    _pad: i32,
    restorer: usize,
}

/// The number of signal-mask words the Linux kernel transfers in a
/// `sigaction` call.
///
/// `rt_sigaction` moves `sigsetsize` bytes of the mask and glibc passes
/// `__NSIG / 8` bytes. The kernel's own `_NSIG_WORDS` says how many words
/// that is: `include/uapi/asm-generic/signal.h` defines `_NSIG` as 64 and
/// `_NSIG_WORDS` as `_NSIG / _NSIG_BPW` = 64 / 64 = 1 word, which covers
/// x86-64 and AArch64 and moves 8 bytes. `arch/mips/include/uapi/asm/signal.h`
/// defines `_NSIG` as 128 and `_NSIG_WORDS` as `_NSIG / _NSIG_BPW` = 128 / 64
/// = 2 words, which moves 16 bytes. Only that many words of the C library's
/// 16-word `sigset_t` hold kernel state.
#[cfg(unix)]
const KERNEL_MASK_WORDS: usize = if cfg!(any(target_arch = "mips", target_arch = "mips64")) {
    2
} else {
    1
};

#[cfg(unix)]
impl SigAction {
    /// Clears the signal-mask words the kernel never wrote.
    ///
    /// `rt_sigaction` moves `sigsetsize` bytes of the mask, which is 8 bytes
    /// (one word, 64 signals) on x86-64 and AArch64 Linux. glibc copies its
    /// whole `sigset_t` into the caller's structure; that type is
    /// `_SIGSET_NWORDS` = 1024 / (8 * `sizeof(unsigned long int)`) = 16
    /// words = 128 bytes, in `bits/types/__sigset_t.h`. The words glibc did
    /// not receive from the kernel stay as they were on its stack. Keeping
    /// those bytes would carry uninitialised memory into the next
    /// `sigaction` call and would make two queries of one disposition
    /// compare unequal.
    fn clear_kernel_undefined_mask(&mut self) {
        for word in &mut self.mask[KERNEL_MASK_WORDS..] {
            *word = 0;
        }
    }

    /// Reads the disposition the process currently has for `signo`.
    ///
    /// The query goes through the C library, which copies its whole 16-word
    /// `sigset_t` into the caller's structure even though the kernel filled
    /// in only the first `KERNEL_MASK_WORDS` words of it. The words beyond
    /// that are the library's own stack residue, so they are cleared before
    /// the disposition is returned: a disposition the product compares or
    /// installs must never carry bytes the kernel never defined. `None`
    /// means the query failed.
    fn read(signo: i32) -> Option<SigAction> {
        let mut act = SigAction {
            handler: 0,
            mask: [0; 16],
            flags: 0,
            _pad: 0,
            restorer: 0,
        };
        let rc = unsafe { sigaction(signo, std::ptr::null(), &mut act) };
        if rc != 0 {
            return None;
        }
        act.clear_kernel_undefined_mask();
        Some(act)
    }
}

// The C library's `signal`. The handler argument is a pointer, so the
// `SIG_DFL` and `SIG_IGN` sentinels travel as plain integers. Declared once
// for the crate so the shutdown handler and the stop-signal guard share a
// single binding.
#[cfg(unix)]
extern "C" {
    pub(crate) fn signal(signum: i32, handler: usize) -> usize;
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

/// The address of the interrupt handler, captured the first time it is
/// needed. A function can exist as more than one copy in a program, so the
/// guard installs the captured address and reports that same address instead
/// of the address of whichever copy its own code happened to refer to.
#[cfg(unix)]
static HANDLER_ADDRESS: std::sync::OnceLock<usize> = std::sync::OnceLock::new();

/// The address of the interrupt handler the guard installs. A caller can
/// compare it with the handler of a disposition it queries to tell whether
/// that disposition is the product's own interrupt handler.
#[cfg(unix)]
pub fn handler_address() -> usize {
    *HANDLER_ADDRESS.get_or_init(|| record_stop as *const () as usize)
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
            let Some(prior) = SigAction::read(signo) else {
                continue;
            };
            let action = SigAction {
                handler: handler_address(),
                mask: prior.mask,
                // Keep the prior flags (such as SA_RESTART = 0x10000000 in
                // `include/uapi/asm-generic/signal-defs.h`) while clearing
                // SA_RESETHAND = 0x80000000 (which would reset to SIG_DFL on
                // first delivery) and SA_SIGINFO = 0x00000004 (record_stop uses
                // the single-argument handler signature). Both values are in
                // the same header.
                flags: prior.flags & !((0x8000_0000u32 | 0x0000_0004u32) as i32),
                _pad: 0,
                // glibc always sets SA_RESTORER = 0x04000000 (in
                // `arch/x86/include/uapi/asm/signal.h`) and its own
                // `__restore_rt`, so the restorer that belongs with the
                // disposition is the one the query returned.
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
                replaced.clear_kernel_undefined_mask();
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

