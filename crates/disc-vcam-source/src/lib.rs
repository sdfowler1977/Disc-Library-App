//! Pure-Rust Windows Media Foundation Virtual Camera In-Process COM Server DLL
//! (`disc_vcam_source.dll`).
//!
//! Exports standard Win32 COM entry points (`DllGetClassObject`,
//! `DllCanUnloadNow`, `DllRegisterServer`, `DllUnregisterServer`) delegating
//! directly to `disc_os_ffi::vcam_com` with zero third-party binaries or C++ runtime.

#[cfg(windows)]
mod win_exports {
    use disc_os_ffi::vcam_com::{
        dll_can_unload_now, dll_get_class_object, register_vcam_com_server,
        unregister_vcam_com_server, ComGuid,
    };
    use std::ffi::c_void;
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicIsize, Ordering};

    static MODULE_HANDLE: AtomicIsize = AtomicIsize::new(0);

    #[link(name = "kernel32")]
    extern "system" {
        fn GetModuleFileNameW(module: isize, buf: *mut u16, size: u32) -> u32;
    }

    #[no_mangle]
    pub extern "system" fn DllMain(module: isize, reason: u32, _reserved: *mut c_void) -> i32 {
        if reason == 1 {
            // DLL_PROCESS_ATTACH
            MODULE_HANDLE.store(module, Ordering::Release);
        }
        1
    }

    #[no_mangle]
    pub unsafe extern "system" fn DllGetClassObject(
        rclsid: *const ComGuid,
        riid: *const ComGuid,
        ppv: *mut *mut c_void,
    ) -> i32 {
        dll_get_class_object(rclsid, riid, ppv)
    }

    #[no_mangle]
    pub extern "system" fn DllCanUnloadNow() -> i32 {
        dll_can_unload_now()
    }

    #[no_mangle]
    pub extern "system" fn DllRegisterServer() -> i32 {
        let mut buf = vec![0u16; 1024];
        let len = unsafe {
            GetModuleFileNameW(
                MODULE_HANDLE.load(Ordering::Acquire),
                buf.as_mut_ptr(),
                buf.len() as u32,
            ) as usize
        };
        if len == 0 {
            return -2147467259i32; // E_FAIL
        }
        let path = PathBuf::from(String::from_utf16_lossy(&buf[..len]));
        if register_vcam_com_server(&path).is_ok() {
            0 // S_OK
        } else {
            -2147467259i32
        }
    }

    #[no_mangle]
    pub extern "system" fn DllUnregisterServer() -> i32 {
        if unregister_vcam_com_server().is_ok() {
            0
        } else {
            -2147467259i32
        }
    }
}
