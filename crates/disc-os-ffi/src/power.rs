//! Cross-platform OS power request adapters (orderly sleep and shutdown).
//! Requests respect OS authorization, application save prompts, and active
//! inhibitors without forcing applications closed or invoking external tools.

#[cfg(any(target_os = "macos", test))]
mod macos_abi {
    use std::ffi::{c_long, c_void};
    use std::sync::mpsc;
    use std::time::{Duration, Instant};

    pub(super) const K_CORE_EVENT_CLASS: u32 = u32::from_be_bytes(*b"aevt");
    pub(super) const K_AE_SLEEP: u32 = u32::from_be_bytes(*b"slep");
    pub(super) const K_AE_SHUT_DOWN: u32 = u32::from_be_bytes(*b"shut");
    pub(super) const TYPE_PROCESS_SERIAL_NUMBER: u32 = u32::from_be_bytes(*b"psn ");
    pub(super) const K_SYSTEM_PROCESS: u32 = 2;
    pub(super) const K_AUTO_GENERATE_RETURN_ID: i16 = -1;
    pub(super) const K_ANY_TRANSACTION_ID: i32 = 0;
    pub(super) const K_AE_WAIT_REPLY: i32 = 0x0000_0003;
    /// `<AE/AppleEvents.h>` defines Apple Event timeouts in 1/60th-second ticks.
    /// Never pass `kAEDefaultTimeout` (`-1`) or `kNoTimeOut` (`-2`), which can
    /// block the completion worker indefinitely on an unresponsive session manager.
    pub(super) const K_AE_TICKS_PER_SECOND: c_long = 60;
    pub(super) const POWER_DISPATCH_TIMEOUT_SECS: u64 = 15;
    pub(super) const K_AE_SEND_TIMEOUT_TICKS: c_long =
        (POWER_DISPATCH_TIMEOUT_SECS as c_long) * K_AE_TICKS_PER_SECOND;
    /// `<MacErrors.h>` `errAETimeout = -1712`.
    pub(super) const ERR_AE_TIMEOUT: i32 = -1712;
    pub(super) const POWER_DISPATCH_TIMEOUT: Duration =
        Duration::from_secs(POWER_DISPATCH_TIMEOUT_SECS);
    pub(super) const CANCEL_POLL_INTERVAL: Duration = Duration::from_millis(50);

    #[repr(C)]
    #[derive(Clone, Copy, Debug, Eq, PartialEq)]
    pub(super) struct ProcessSerialNumber {
        pub high_long_of_psn: u32,
        pub low_long_of_psn: u32,
    }

    impl ProcessSerialNumber {
        pub(super) const SYSTEM_PROCESS: Self = Self {
            high_long_of_psn: 0,
            low_long_of_psn: K_SYSTEM_PROCESS,
        };
    }

    /// Binary-compatible with `AEDesc` (`#pragma pack(push, 2)` in `<AE/AEDataModel.h>`):
    /// a 4-byte descriptor type immediately followed by an opaque handle (12 bytes on 64-bit).
    #[repr(C, packed(2))]
    #[derive(Clone, Copy, Debug)]
    pub(super) struct AeDesc {
        pub descriptor_type: u32,
        pub data_handle: *mut c_void,
    }

    impl AeDesc {
        pub(super) const NULL: Self = Self {
            descriptor_type: 0,
            data_handle: std::ptr::null_mut(),
        };
    }

    pub(super) fn power_event_id(sleep: bool) -> u32 {
        if sleep {
            K_AE_SLEEP
        } else {
            K_AE_SHUT_DOWN
        }
    }

    pub(super) fn check_os_err(stage: &str, err: i16) -> Result<(), String> {
        if err == 0 {
            Ok(())
        } else {
            Err(format!("OS power request failed during {stage} (code {err})"))
        }
    }

    pub(super) fn check_os_status(stage: &str, status: i32) -> Result<(), String> {
        if status == 0 {
            Ok(())
        } else if status == ERR_AE_TIMEOUT {
            Err(format!(
                "OS power request timed out during {stage} (status {status})"
            ))
        } else {
            Err(format!(
                "OS power request refused during {stage} (status {status})"
            ))
        }
    }

    /// Run a potentially blocking OS power call with a hard wall-clock bound
    /// and periodic cancellation polling so the caller never hangs indefinitely
    /// if the session manager fails to reply.
    pub(super) fn run_bounded_cancellable<F>(
        timeout: Duration,
        poll_interval: Duration,
        cancelled: &dyn Fn() -> bool,
        op: F,
    ) -> Result<(), String>
    where
        F: FnOnce() -> Result<(), String> + Send + 'static,
    {
        if cancelled() {
            return Err("OS power request cancelled".to_owned());
        }
        let (tx, rx) = mpsc::sync_channel::<Result<(), String>>(1);
        std::thread::Builder::new()
            .name("disc-power-dispatch".to_owned())
            .spawn(move || {
                let _ = tx.send(op());
            })
            .map_err(|e| format!("Could not start OS power dispatch thread: {e}"))?;

        let started = Instant::now();
        let step = poll_interval.max(Duration::from_millis(1));
        loop {
            if cancelled() {
                return Err("OS power request cancelled".to_owned());
            }
            let elapsed = started.elapsed();
            if elapsed >= timeout {
                return Err(format!(
                    "OS power request timed out after {} ms",
                    timeout.as_millis()
                ));
            }
            let slice = timeout.saturating_sub(elapsed).min(step);
            match rx.recv_timeout(slice) {
                Ok(result) => return result,
                Err(mpsc::RecvTimeoutError::Timeout) => continue,
                Err(mpsc::RecvTimeoutError::Disconnected) => {
                    return Err("OS power dispatch worker terminated unexpectedly".to_owned());
                }
            }
        }
    }
}

#[cfg(target_os = "macos")]
mod macos_impl {
    use super::macos_abi::*;
    use std::ffi::{c_long, c_void};
    use std::time::Instant;

    #[link(name = "CoreServices", kind = "framework")]
    extern "C" {
        fn AECreateDesc(
            type_code: u32,
            data_ptr: *const c_void,
            data_size: c_long,
            result: *mut AeDesc,
        ) -> i16;
        fn AECreateAppleEvent(
            event_class: u32,
            event_id: u32,
            target: *const AeDesc,
            return_id: i16,
            transaction_id: i32,
            result: *mut AeDesc,
        ) -> i16;
        fn AESendMessage(
            event: *const AeDesc,
            reply: *mut AeDesc,
            send_mode: i32,
            timeout_in_ticks: c_long,
        ) -> i32;
        fn AEDisposeDesc(desc: *mut AeDesc) -> i16;
    }

    #[link(name = "IOKit", kind = "framework")]
    extern "C" {
        fn IOPMFindPowerManagement(master_device_port: u32) -> u32;
        fn IOPMSleepSystem(connect: u32) -> i32;
        fn IOServiceClose(connect: u32) -> i32;
    }

    struct OwnedDesc(AeDesc);

    impl OwnedDesc {
        fn empty() -> Self {
            Self(AeDesc::NULL)
        }

        fn as_ptr(&self) -> *const AeDesc {
            &self.0
        }

        fn as_mut_ptr(&mut self) -> *mut AeDesc {
            &mut self.0
        }
    }

    impl Drop for OwnedDesc {
        fn drop(&mut self) {
            let desc_type = self.0.descriptor_type;
            let handle = self.0.data_handle;
            if desc_type != 0 || !handle.is_null() {
                // SAFETY: `self.0` was initialized by an AE creation or send call
                // and is disposed exactly once when dropped.
                unsafe {
                    let _ = AEDisposeDesc(&mut self.0);
                }
            }
        }
    }

    fn send_session_event(sleep: bool) -> Result<(), String> {
        let psn = ProcessSerialNumber::SYSTEM_PROCESS;
        let mut target = OwnedDesc::empty();
        // SAFETY: `psn` is initialized and live for the duration of `AECreateDesc`;
        // `target` owns the resulting descriptor and disposes it on drop.
        let err = unsafe {
            AECreateDesc(
                TYPE_PROCESS_SERIAL_NUMBER,
                (&psn as *const ProcessSerialNumber).cast::<c_void>(),
                std::mem::size_of::<ProcessSerialNumber>() as c_long,
                target.as_mut_ptr(),
            )
        };
        check_os_err("target creation", err)?;

        let mut event = OwnedDesc::empty();
        // SAFETY: `target` holds an initialized descriptor across the call;
        // `event` owns the resulting descriptor and disposes it on drop.
        let err = unsafe {
            AECreateAppleEvent(
                K_CORE_EVENT_CLASS,
                power_event_id(sleep),
                target.as_ptr(),
                K_AUTO_GENERATE_RETURN_ID,
                K_ANY_TRANSACTION_ID,
                event.as_mut_ptr(),
            )
        };
        check_os_err("event creation", err)?;

        let mut reply = OwnedDesc::empty();
        // SAFETY: `event` is initialized and `reply` is writable and owned for cleanup.
        // `K_AE_SEND_TIMEOUT_TICKS` enforces a finite OS-level reply timeout.
        let status = unsafe {
            AESendMessage(
                event.as_ptr(),
                reply.as_mut_ptr(),
                K_AE_WAIT_REPLY,
                K_AE_SEND_TIMEOUT_TICKS,
            )
        };
        check_os_status("session manager dispatch", status)
    }

    fn request_iokit_sleep() -> Result<(), String> {
        // SAFETY: `0` selects the default power management master port, and any
        // nonzero handle is closed before returning.
        unsafe {
            let root_port = IOPMFindPowerManagement(0);
            if root_port == 0 {
                return Err("OS power management service is unavailable".to_owned());
            }
            let status = IOPMSleepSystem(root_port);
            let _ = IOServiceClose(root_port);
            check_os_status("power management sleep", status)
        }
    }

    /// Request an orderly sleep or shutdown through the OS session manager
    /// within a bounded timeout and responsive to cancellation, falling back
    /// to the OS power management framework for headless sleep only if the
    /// request was not cancelled and time budget remains.
    pub(super) fn request_power_cancellable(
        sleep: bool,
        cancelled: &dyn Fn() -> bool,
    ) -> Result<(), String> {
        let started = Instant::now();
        match run_bounded_cancellable(
            POWER_DISPATCH_TIMEOUT,
            CANCEL_POLL_INTERVAL,
            cancelled,
            move || send_session_event(sleep),
        ) {
            Ok(()) => Ok(()),
            Err(session_err) if sleep && !cancelled() => {
                let remaining = POWER_DISPATCH_TIMEOUT.saturating_sub(started.elapsed());
                if remaining.is_zero() {
                    return Err(session_err);
                }
                run_bounded_cancellable(remaining, CANCEL_POLL_INTERVAL, cancelled, request_iokit_sleep)
                    .map_err(|pm_err| format!("{session_err}; {pm_err}"))
            }
            Err(err) => Err(err),
        }
    }
}

/// Request an orderly OS sleep (`sleep == true`) or shutdown (`sleep == false`)
/// with bounded waiting and responsiveness to `cancelled`.
pub fn request_power_cancellable(
    sleep: bool,
    cancelled: &dyn Fn() -> bool,
) -> Result<(), String> {
    if cancelled() {
        return Err("OS power request cancelled".to_owned());
    }
    #[cfg(windows)]
    {
        crate::platform_win::request_power(sleep)
    }
    #[cfg(target_os = "linux")]
    {
        crate::wayland_pipewire::request_power(sleep)
    }
    #[cfg(target_os = "macos")]
    {
        macos_impl::request_power_cancellable(sleep, cancelled)
    }
    #[cfg(not(any(windows, target_os = "linux", target_os = "macos")))]
    {
        let _ = sleep;
        Err("OS power requests are unsupported on this platform".to_owned())
    }
}

/// Request an orderly OS sleep (`sleep == true`) or shutdown (`sleep == false`).
pub fn request_power(sleep: bool) -> Result<(), String> {
    request_power_cancellable(sleep, &|| false)
}

#[cfg(test)]
mod tests {
    use super::macos_abi::*;
    use std::ffi::c_void;
    use std::mem::{align_of, size_of};
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::{mpsc, Arc};
    use std::time::{Duration, Instant};

    #[test]
    fn macos_power_event_abi_layout_and_constants_match_os_headers() {
        assert_eq!(size_of::<ProcessSerialNumber>(), 8);
        assert_eq!(
            ProcessSerialNumber::SYSTEM_PROCESS,
            ProcessSerialNumber {
                high_long_of_psn: 0,
                low_long_of_psn: 2,
            }
        );
        // `#pragma pack(push, 2)` removes the 4-byte padding before the 8-byte handle on 64-bit.
        assert_eq!(size_of::<AeDesc>(), 4 + size_of::<*mut c_void>());
        assert_eq!(align_of::<AeDesc>(), 2);
        assert_eq!(K_CORE_EVENT_CLASS, 0x6165_7674);
        assert_eq!(TYPE_PROCESS_SERIAL_NUMBER, 0x7073_6e20);
        assert_eq!(power_event_id(true), 0x736c_6570);
        assert_eq!(power_event_id(false), 0x7368_7574);
        assert_eq!(K_AUTO_GENERATE_RETURN_ID, -1);
        assert_eq!(K_ANY_TRANSACTION_ID, 0);
        assert_eq!(K_AE_WAIT_REPLY, 3);
        assert_eq!(K_AE_TICKS_PER_SECOND, 60);
        assert_eq!(K_AE_SEND_TIMEOUT_TICKS, 900);
        assert!(K_AE_SEND_TIMEOUT_TICKS > 0);
        assert_eq!(ERR_AE_TIMEOUT, -1712);
        let null_desc = AeDesc::NULL;
        let desc_type = null_desc.descriptor_type;
        let handle = null_desc.data_handle;
        assert_eq!(desc_type, 0);
        assert!(handle.is_null());
    }

    #[test]
    fn macos_power_status_helpers_propagate_os_refusals_and_timeouts() {
        assert!(check_os_err("target creation", 0).is_ok());
        assert_eq!(
            check_os_err("target creation", -50).unwrap_err(),
            "OS power request failed during target creation (code -50)"
        );
        assert!(check_os_status("session manager dispatch", 0).is_ok());
        assert_eq!(
            check_os_status("session manager dispatch", -1743).unwrap_err(),
            "OS power request refused during session manager dispatch (status -1743)"
        );
        assert_eq!(
            check_os_status("session manager dispatch", ERR_AE_TIMEOUT).unwrap_err(),
            "OS power request timed out during session manager dispatch (status -1712)"
        );
    }

    #[test]
    fn bounded_cancellable_dispatch_enforces_timeout_and_cancellation() {
        // Pre-cancelled requests never execute the OS operation.
        let ran = Arc::new(AtomicBool::new(false));
        let ran_clone = Arc::clone(&ran);
        let err = run_bounded_cancellable(
            Duration::from_secs(5),
            Duration::from_millis(10),
            &|| true,
            move || {
                ran_clone.store(true, Ordering::Release);
                Ok(())
            },
        )
        .unwrap_err();
        assert!(err.contains("cancelled"), "{err}");
        assert!(!ran.load(Ordering::Acquire));

        // Immediate completion propagates Ok / Err.
        assert!(run_bounded_cancellable(
            Duration::from_secs(5),
            Duration::from_millis(10),
            &|| false,
            || Ok(()),
        )
        .is_ok());
        assert_eq!(
            run_bounded_cancellable(
                Duration::from_secs(5),
                Duration::from_millis(10),
                &|| false,
                || Err("refused".to_owned()),
            )
            .unwrap_err(),
            "refused"
        );

        // Stalled operation times out promptly.
        let (release_tx, release_rx) = mpsc::channel::<()>();
        let started = Instant::now();
        let timeout_err = run_bounded_cancellable(
            Duration::from_millis(120),
            Duration::from_millis(15),
            &|| false,
            move || {
                let _ = release_rx.recv_timeout(Duration::from_secs(5));
                Ok(())
            },
        )
        .unwrap_err();
        let _ = release_tx.send(());
        assert!(timeout_err.contains("timed out"), "{timeout_err}");
        assert!(started.elapsed() < Duration::from_secs(2));

        // Mid-flight cancellation returns well before the timeout ceiling.
        let (release_tx, release_rx) = mpsc::channel::<()>();
        let cancel_flag = Arc::new(AtomicBool::new(false));
        let flipper = Arc::clone(&cancel_flag);
        std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(50));
            flipper.store(true, Ordering::Release);
        });
        let started = Instant::now();
        let cancel_err = run_bounded_cancellable(
            Duration::from_secs(10),
            Duration::from_millis(15),
            &|| cancel_flag.load(Ordering::Acquire),
            move || {
                let _ = release_rx.recv_timeout(Duration::from_secs(5));
                Ok(())
            },
        )
        .unwrap_err();
        let _ = release_tx.send(());
        assert!(cancel_err.contains("cancelled"), "{cancel_err}");
        assert!(started.elapsed() < Duration::from_secs(2));
    }

    #[test]
    fn request_power_symbol_has_uniform_cross_platform_signature() {
        let _fn_ptr: fn(bool) -> Result<(), String> = super::request_power;
        let _cancellable_ptr: fn(bool, &dyn Fn() -> bool) -> Result<(), String> =
            super::request_power_cancellable;
        assert!(super::request_power_cancellable(true, &|| true)
            .unwrap_err()
            .contains("cancelled"));
    }
}
