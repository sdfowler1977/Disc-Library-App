//! Optional CDSP transport. All reported states come from the installed driver.

#[derive(Clone, Debug)]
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

#[cfg(not(windows))]
pub fn probe() -> Report {
    let reason = "CDSP RPC requires an installed Windows CDSP driver".to_string();
    Report {
        request: 2,
        file: Err(reason.clone()),
        library: Err(reason.clone()),
        shell: Err(reason.clone()),
        session: Err(reason.clone()),
        queue: Err(reason.clone()),
        transport: Err(reason.clone()),
        unsigned: Err(reason),
    }
}

#[cfg(not(windows))]
pub fn dispatch(_: &[f32], _: usize, _: usize, _: usize) -> Result<Vec<f32>, String> {
    Err("CDSP RPC requires an installed Windows CDSP driver".to_string())
}

#[cfg(windows)]
mod windows_driver {
    use super::Report;
    use std::cell::Cell;
    use std::ffi::{c_void, CStr};
    use std::os::windows::ffi::OsStrExt;
    use std::path::{Path, PathBuf};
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
    const UNSIGNED_MODULE: u32 = 2;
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
    pub(crate) fn open_verified_cdsp_library(
        dll_path: &Path,
    ) -> Result<VerifiedCdspLibrary, String> {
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
    pub fn probe() -> Report {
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
        let _guard = DSP_LOCK
            .lock()
            .map_err(|_| "CDSP dispatch lock poisoned".to_string())?;
        if RETIRED.load(Ordering::Acquire) {
            return Err("CDSP mapping ownership unresolved; DSP submissions retired".into());
        }
        let package = driver_package()?;
        shell_path(&package)?;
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
        let _guard = DSP_LOCK
            .lock()
            .map_err(|_| "CDSP dispatch lock poisoned".to_string())?;
        if RETIRED.load(Ordering::Acquire) {
            return Err(
                "CDSP mapping or queue ownership unresolved; DSP submissions retired".into(),
            );
        }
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

#[cfg(not(windows))]
pub fn convolve(
    _: &[f32],
    _: usize,
    _: usize,
    _: usize,
    _: usize,
    _: &[f32],
) -> Result<Vec<f32>, String> {
    Err("CDSP RPC requires an installed Windows CDSP driver".into())
}

#[cfg(windows)]
pub use windows_driver::{convolve, dispatch, probe};
#[cfg(windows)]
pub(crate) use windows_driver::{
    open_verified_cdsp_library, resolve_cdsp_dll_path, VerifiedCdspLibrary,
};
