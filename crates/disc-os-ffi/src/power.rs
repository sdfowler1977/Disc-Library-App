//! Cross-platform OS power request adapters (orderly sleep and shutdown).
//! Requests respect OS authorization, application save prompts, and active
//! inhibitors without forcing applications closed or invoking external tools.

#[cfg(any(target_os = "macos", test))]
mod macos_abi {
    use std::ffi::{c_long, c_void};

    pub(super) const K_CORE_EVENT_CLASS: u32 = u32::from_be_bytes(*b"aevt");
    pub(super) const K_AE_SLEEP: u32 = u32::from_be_bytes(*b"slep");
    pub(super) const K_AE_SHUT_DOWN: u32 = u32::from_be_bytes(*b"shut");
    pub(super) const TYPE_PROCESS_SERIAL_NUMBER: u32 = u32::from_be_bytes(*b"psn ");
    pub(super) const K_SYSTEM_PROCESS: u32 = 2;
    pub(super) const K_AUTO_GENERATE_RETURN_ID: i16 = -1;
    pub(super) const K_ANY_TRANSACTION_ID: i32 = 0;
    pub(super) const K_AE_WAIT_REPLY: i32 = 0x0000_0003;
    pub(super) const K_AE_DEFAULT_TIMEOUT: c_long = -1;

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
        } else {
            Err(format!(
                "OS power request refused during {stage} (status {status})"
            ))
        }
    }
}

#[cfg(target_os = "macos")]
mod macos_impl {
    use super::macos_abi::*;
    use std::ffi::{c_long, c_void};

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
        let status = unsafe {
            AESendMessage(
                event.as_ptr(),
                reply.as_mut_ptr(),
                K_AE_WAIT_REPLY,
                K_AE_DEFAULT_TIMEOUT,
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

    /// Request an orderly sleep or shutdown through the OS session manager,
    /// falling back to the OS power management framework for headless sleep.
    pub(super) fn request_power(sleep: bool) -> Result<(), String> {
        match send_session_event(sleep) {
            Ok(()) => Ok(()),
            Err(session_err) if sleep => {
                request_iokit_sleep().map_err(|pm_err| format!("{session_err}; {pm_err}"))
            }
            Err(err) => Err(err),
        }
    }
}

/// Request an orderly OS sleep (`sleep == true`) or shutdown (`sleep == false`).
pub fn request_power(sleep: bool) -> Result<(), String> {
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
        macos_impl::request_power(sleep)
    }
    #[cfg(not(any(windows, target_os = "linux", target_os = "macos")))]
    {
        let _ = sleep;
        Err("OS power requests are unsupported on this platform".to_owned())
    }
}

#[cfg(test)]
mod tests {
    use super::macos_abi::*;
    use std::ffi::c_void;
    use std::mem::{align_of, size_of};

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
        assert_eq!(K_AE_DEFAULT_TIMEOUT, -1);
        let null_desc = AeDesc::NULL;
        let desc_type = null_desc.descriptor_type;
        let handle = null_desc.data_handle;
        assert_eq!(desc_type, 0);
        assert!(handle.is_null());
    }

    #[test]
    fn macos_power_status_helpers_propagate_os_refusals() {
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
    }

    #[test]
    fn request_power_symbol_has_uniform_cross_platform_signature() {
        let _fn_ptr: fn(bool) -> Result<(), String> = super::request_power;
    }
}
