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
    let reason = "CDSP FastRPC requires an installed Windows CDSP driver".to_string();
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
    Err("CDSP FastRPC requires an installed Windows CDSP driver".to_string())
}

// Match only companion packages for the active chip and host architecture.
// The trailing DriverStore digest identifies a package, not a device family.
#[cfg(any(windows, test))]
fn extension_priority(base: &str, candidate: &str) -> Option<u8> {
    let base = base.to_ascii_lowercase();
    let suffix = base
        .strip_prefix("qcnspmcdm")
        .or_else(|| base.strip_prefix("qcadsprpc"))?;
    let (chip, arch_hash) = suffix.split_once(".inf_")?;
    let (arch, _) = arch_hash.split_once('_')?;
    if chip.is_empty() || arch.is_empty() || !chip.bytes().all(|c| c.is_ascii_digit()) {
        return None;
    }
    let candidate = candidate.to_ascii_lowercase();
    ["qcnspmcdm_ext_cdsp", "qcsubsys_ext_cdsp"]
        .iter()
        .position(|prefix| candidate.starts_with(&format!("{prefix}{chip}.inf_{arch}_")))
        .map(|index| index as u8)
}

#[cfg(any(windows, test))]
fn rpc_service(name: &str) -> bool {
    name.to_ascii_lowercase()
        .strip_prefix("qcadsprpc")
        .is_some_and(|suffix| suffix.bytes().all(|c| c.is_ascii_digit()))
}

#[cfg(test)]
#[test]
fn companion_packages_match_device_and_architecture() {
    assert!(rpc_service("qcadsprpc"));
    assert!(rpc_service("QcAdspRpc8380"));
    assert!(!rpc_service("qcadsprpcd8380"));
    for base in [
        "qcnspmcdm8380.inf_arm64_c809f269422b44fd",
        "qcadsprpc8380.inf_arm64_c177c9ef6a2f6580",
    ] {
        assert_eq!(
            extension_priority(base, "qcnspmcdm_ext_cdsp8380.inf_arm64_f1b8ece7c9c58086"),
            Some(0)
        );
        assert_eq!(
            extension_priority(base, "qcsubsys_ext_cdsp8380.inf_arm64_9ed31fd1359980a9"),
            Some(1)
        );
        assert_eq!(
            extension_priority(base, "surfacepro_ext_adsp8380.inf_arm64_3cc952aaca3564ae"),
            None
        );
        assert_eq!(
            extension_priority(base, "qcsubsys_ext_cdsp8380.inf_amd64_other"),
            None
        );
        assert_eq!(
            extension_priority(base, "qcsubsys_ext_cdsp83800.inf_arm64_other"),
            None
        );
    }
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

    type Handle = *mut c_void;
    const PRESENT: u32 = 2;
    const ALL_CLASSES: u32 = 4;
    const HARDWARE_ID: u32 = 1;
    const GLOBAL: u32 = 1;
    const DRIVER_KEY: u32 = 2;
    const KEY_READ: u32 = 0x20019;
    // Published FastRPC remote.h assigns unsigned-module control request 2.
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
    fn property(set: Handle, info: &DeviceInfo, property: u32) -> Option<String> {
        let mut bytes = 0;
        // SAFETY: SetupAPI measures the byte count before filling the UTF-16 property.
        unsafe {
            SetupDiGetDeviceRegistryPropertyW(
                set,
                info,
                property,
                null_mut(),
                null_mut(),
                0,
                &mut bytes,
            );
        }
        if bytes < 2 || bytes % 2 != 0 {
            return None;
        }
        let mut data = Vec::<u16>::new();
        data.try_reserve_exact((bytes / 2) as usize).ok()?;
        data.resize((bytes / 2) as usize, 0);
        // SAFETY: the allocation spans exactly the reported buffer size.
        if unsafe {
            SetupDiGetDeviceRegistryPropertyW(
                set,
                info,
                property,
                null_mut(),
                data.as_mut_ptr().cast(),
                bytes,
                null_mut(),
            )
        } == 0
        {
            return None;
        }
        Some(
            String::from_utf16_lossy(&data)
                .trim_end_matches('\0')
                .to_owned(),
        )
    }

    struct Installation {
        roots: Vec<(bool, PathBuf)>,
        neural: Vec<String>,
    }

    struct Package {
        library: PathBuf,
        shell: PathBuf,
    }

    // A device's active INF (or its registered user-mode driver) anchors
    // discovery. Extension INFs are siblings, not children of the base INF.
    fn installation() -> Result<Installation, String> {
        // SAFETY: SetupAPI owns the device-set handle until DestroyDeviceInfoList.
        let set =
            unsafe { SetupDiGetClassDevsW(null(), null(), null_mut(), PRESENT | ALL_CLASSES) };
        if set == (-1isize as Handle) {
            return Err("SetupAPI device enumeration failed".into());
        }
        let mut roots = Vec::new();
        let mut neural = Vec::new();
        for index in 0..=u32::MAX {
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
            let hardware = property(set, &info, HARDWARE_ID)
                .unwrap_or_default()
                .to_ascii_uppercase();
            let primary = hardware.split('\0').any(|id| {
                [
                    "ACPI\\QCOM0D0A",
                    "ACPI\\QCOM0C5C",
                    "ACPI\\VEN_QCOM&DEV_0D0A",
                    "ACPI\\VEN_QCOM&DEV_0C5C",
                ]
                .iter()
                .any(|prefix| id.starts_with(prefix))
            });
            // SPDRP_SERVICE identifies the separate present FastRPC node.
            let rpc = property(set, &info, 4).is_some_and(|s| super::rpc_service(&s));
            if primary && hardware.contains("0D0A") {
                let description = property(set, &info, 0).unwrap_or_else(|| "ACPI QCOM0D0A".into());
                neural.push(description);
            }
            if !primary && !rpc {
                continue;
            }
            // SAFETY: the returned key belongs to this device and is closed below.
            let key = unsafe { SetupDiOpenDevRegKey(set, &info, GLOBAL, 0, DRIVER_KEY, KEY_READ) };
            if key == (-1isize as Handle) {
                continue;
            }
            let inf = key_value(key, "InfPath");
            if primary {
                if let Some(path) = key_value(key, "UserModeDriverName").map(PathBuf::from) {
                    if path.is_absolute() && path.is_file() {
                        if let Some(root) = path.parent() {
                            roots.push((false, root.to_owned()));
                        }
                    }
                }
            }
            unsafe {
                RegCloseKey(key);
            }
            let Some(inf) = inf else {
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
                continue;
            }
            let len = location.iter().position(|&x| x == 0).unwrap_or(0);
            let path = PathBuf::from(String::from_utf16_lossy(&location[..len]));
            if let Some(root) = path.parent().filter(|p| p.is_absolute()) {
                roots.push((!primary, root.to_owned()));
            }
        }
        unsafe {
            SetupDiDestroyDeviceInfoList(set);
        }
        roots.sort();
        roots.dedup();
        Ok(Installation { roots, neural })
    }

    pub(crate) fn neural_devices() -> Vec<String> {
        installation().map(|info| info.neural).unwrap_or_default()
    }

    fn packages() -> Result<Vec<Package>, String> {
        let roots = installation()?.roots;
        if roots.is_empty() {
            return Err("no present CDSP or FastRPC device with an installed driver".into());
        }
        let mut candidates = Vec::new();
        let mut library_found = false;
        for (_, root) in &roots {
            let library = root.join("libcdsprpc.dll");
            if !library.is_file() {
                continue;
            }
            library_found = true;
            let mut shells = Vec::new();
            let shell = root.join("CDSP").join("fastrpc_shell_unsigned_3");
            if shell.is_file() {
                candidates.push(Package {
                    library: library.clone(),
                    shell,
                });
            }
            let Some(store) = root.parent() else { continue };
            let Some(name) = root.file_name().and_then(|x| x.to_str()) else {
                continue;
            };
            let Ok(entries) = std::fs::read_dir(store) else {
                continue;
            };
            for entry in entries.flatten() {
                let Some(priority) =
                    super::extension_priority(name, &entry.file_name().to_string_lossy())
                else {
                    continue;
                };
                if !entry.file_type().is_ok_and(|kind| kind.is_dir()) {
                    continue;
                }
                let shell = entry.path().join("CDSP").join("fastrpc_shell_unsigned_3");
                if shell.is_file() {
                    shells.push((priority, shell));
                }
            }
            shells.sort_by_key(|(priority, path)| {
                (
                    *priority,
                    std::cmp::Reverse(path.metadata().and_then(|m| m.modified()).ok()),
                    path.clone(),
                )
            });
            candidates.extend(shells.into_iter().map(|(_, shell)| Package {
                library: library.clone(),
                shell,
            }));
        }
        if !library_found {
            return Err("active CDSP and FastRPC packages lack libcdsprpc.dll".into());
        }
        if candidates.is_empty() {
            return Err("no matching CDSP unsigned shell in base or extension packages".into());
        }
        Ok(candidates)
    }

    // FastRPC resolves the basename in the URI in the host process. Keep the
    // product module and extension shell visible through remote_handle64_close.
    // The Windows environment is process-wide, so all sessions hold DSP_LOCK.
    struct SearchPath(Option<std::ffi::OsString>);
    impl SearchPath {
        fn install(shell: &Path) -> Result<Self, String> {
            let exe = std::env::current_exe().map_err(|err| err.to_string())?;
            let dir = exe.parent().ok_or("missing executable directory")?;
            let dir = std::iter::once(dir)
                .chain(
                    dir.parent()
                        .filter(|_| dir.file_name().is_some_and(|n| n == "deps")),
                )
                .find(|p| p.join("disc_signal.so").is_file())
                .ok_or("disc_signal.so missing beside the executable")?;
            let shell = shell.parent().ok_or("missing CDSP shell directory")?;
            let path = std::env::join_paths([dir, shell]).map_err(|e| e.to_string())?;
            let previous = std::env::var_os("ADSP_LIBRARY_PATH");
            let restore = Self(previous);
            std::env::set_var("ADSP_LIBRARY_PATH", &path);
            if std::env::var_os("ADSP_LIBRARY_PATH").as_ref() != Some(&path) {
                return Err("FastRPC search path unavailable".into());
            }
            Ok(restore)
        }
    }
    impl Drop for SearchPath {
        fn drop(&mut self) {
            if let Some(old) = &self.0 {
                std::env::set_var("ADSP_LIBRARY_PATH", old);
            } else {
                std::env::remove_var("ADSP_LIBRARY_PATH");
            }
        }
    }
    struct Library {
        module: Handle,
        retained: Cell<bool>,
        _search: SearchPath,
    }
    impl Drop for Library {
        fn drop(&mut self) {
            if !self.retained.get() {
                unsafe {
                    FreeLibrary(self.module);
                }
            }
        }
    }
    impl Library {
        fn open(package: &Package) -> Result<Self, String> {
            let search = SearchPath::install(&package.shell)?;
            let path = wide(package.library.as_os_str());
            // SAFETY: fully qualified package path; search dependencies only beside it and system directories.
            let handle =
                unsafe { LoadLibraryExW(path.as_ptr(), null_mut(), 0x00000100 | 0x00000800) };
            if handle.is_null() {
                Err(format!(
                    "libcdsprpc.dll load failed: {}",
                    std::io::Error::last_os_error()
                ))
            } else {
                Ok(Self {
                    module: handle,
                    retained: Cell::new(false),
                    _search: search,
                })
            }
        }
        fn retain(&self) {
            self.retained.set(true);
            RETIRED.store(true, Ordering::Release);
        }
        unsafe fn symbol<T: Copy>(&self, name: &'static CStr) -> Result<T, String> {
            let ptr = GetProcAddress(self.module, name.as_ptr().cast());
            if ptr.is_null() {
                return Err(format!(
                    "OEM FastRPC export {} missing",
                    name.to_string_lossy()
                ));
            }
            Ok(std::mem::transmute_copy(&ptr))
        }
    }
    type SessionControl = unsafe extern "C" fn(u32, *mut c_void, u32) -> i32;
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
    // remote_arg also accepts ordinary synchronous buffers. Some Windows
    // transports omit the optional explicit map or rpcmem exports entirely.
    struct Shared<'a> {
        ptr: *mut c_void,
        bytes: usize,
        mapping: Option<Mapping<'a>>,
        storage: Vec<u32>,
    }
    impl Shared<'_> {
        fn retire(self) {
            if let Some(mapping) = self.mapping {
                mapping.retire();
            } else {
                // The caller retires the handle and library as well.
                std::mem::forget(self.storage);
            }
        }
        fn finish(self) -> Result<(), String> {
            self.mapping.map_or(Ok(()), Mapping::finish)
        }
    }
    fn shared(library: &Library, bytes: usize) -> Result<Shared<'_>, String> {
        if bytes == 0 || bytes > i32::MAX as usize {
            return Err("CDSP buffer size exceeds the FastRPC ABI".into());
        }
        match mapped(library, bytes) {
            Ok(mapping) => Ok(Shared {
                ptr: mapping.ptr,
                bytes,
                mapping: Some(mapping),
                storage: Vec::new(),
            }),
            Err(reason) => {
                let words = bytes.div_ceil(4);
                let mut storage = Vec::<u32>::new();
                storage
                    .try_reserve_exact(words)
                    .map_err(|e| format!("{reason}; synchronous buffer allocation failed: {e}"))?;
                storage.resize(words, 0);
                Ok(Shared {
                    ptr: storage.as_mut_ptr().cast(),
                    bytes,
                    mapping: None,
                    storage,
                })
            }
        }
    }
    struct Mapping<'a> {
        ptr: *mut c_void,
        fd: i32,
        bytes: usize,
        free: RpcmemFree,
        unmap: FastUnmap,
        lib: &'a Library,
    }
    impl Mapping<'_> {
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
    impl Drop for Mapping<'_> {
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
    fn mapped<'a>(library: &'a Library, bytes: usize) -> Result<Mapping<'a>, String> {
        if bytes == 0 || bytes > i32::MAX as usize {
            return Err("CDSP buffer size unsupported".into());
        }
        // SAFETY: symbol ABIs are fixed by FastRPC headers; library outlives Shared.
        let alloc: RpcmemAlloc = unsafe { library.symbol(c"rpcmem_alloc")? };
        let free: RpcmemFree = unsafe { library.symbol(c"rpcmem_free")? };
        let to_fd: RpcmemFd = unsafe { library.symbol(c"rpcmem_to_fd")? };
        let mmap: FastMap = unsafe { library.symbol(c"fastrpc_mmap")? };
        let munmap: FastUnmap = unsafe { library.symbol(c"fastrpc_munmap")? };
        // System heap and default flags are FastRPC's published constants.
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
        Ok(Mapping {
            ptr,
            fd,
            bytes,
            free,
            unmap: munmap,
            lib: library,
        })
    }
    fn session(library: &Library) -> Result<(), String> {
        // SAFETY: signatures match the OEM FastRPC C ABI; symbol lifetime is bounded by library.
        // The dynamically loaded transport owns RPCMEM initialization.
        let control: SessionControl = unsafe { library.symbol(c"remote_session_control")? };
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
        if input.mapping.is_none() || output.mapping.is_none() {
            return Err("synchronous FastRPC buffers selected".into());
        }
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
    static VERIFIED: std::sync::OnceLock<Result<(Package, Report), Report>> =
        std::sync::OnceLock::new();

    fn unavailable(err: String) -> Report {
        Report {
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

    fn discover() -> Result<(Package, Report), Report> {
        let _guard = DSP_LOCK
            .lock()
            .map_err(|_| unavailable("CDSP dispatch lock poisoned".into()))?;
        let mut failures = Vec::new();
        let mut last = None;
        for package in packages().map_err(unavailable)? {
            if RETIRED.load(Ordering::Acquire) {
                break;
            }
            let report = probe_package(&package);
            match &report.unsigned {
                Ok(_) => return Ok((package, report)),
                Err(error) => failures.push(format!(
                    "{} with {}: {error}",
                    package.library.display(),
                    package.shell.display()
                )),
            }
            last = Some(report);
        }
        let mut report = last.unwrap_or_else(|| unavailable("CDSP submissions retired".into()));
        if !failures.is_empty() {
            report.unsigned = Err(failures.join(" | "));
        }
        Err(report)
    }

    pub fn probe() -> Report {
        match VERIFIED.get_or_init(discover) {
            Ok((_, report)) | Err(report) => report.clone(),
        }
    }

    fn driver_package() -> Result<&'static Package, String> {
        match VERIFIED.get_or_init(discover) {
            Ok((package, _)) => Ok(package),
            Err(report) => Err(report.unsigned.clone().unwrap_err()),
        }
    }

    fn probe_package(package: &Package) -> Report {
        let path = &package.library;
        let file = Ok(path.display().to_string());
        let shell = Ok(package.shell.display().to_string());
        let library = match Library::open(package) {
            Ok(value) => value,
            Err(err) => {
                return Report {
                    file,
                    shell,
                    ..unavailable(err)
                }
            }
        };
        let session = session(&library).map(|_| "OEM unsigned CDSP request accepted".to_string());
        let attempt = match &session {
            Ok(_) => dispatch_inner(
                &[0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0],
                3,
                3,
                1,
                &library,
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
            return Err("CDSP convolution buffer exceeds FastRPC ABI".into());
        }
        let package = driver_package()?;
        let _guard = DSP_LOCK
            .lock()
            .map_err(|_| "CDSP dispatch lock poisoned".to_string())?;
        if RETIRED.load(Ordering::Acquire) {
            return Err("CDSP mapping ownership unresolved; DSP submissions retired".into());
        }
        let library = Library::open(package)?;
        session(&library)?;
        // SAFETY: signatures follow the installed FastRPC ABI; library outlives the handle.
        let open: RemoteOpen = unsafe { library.symbol(c"remote_handle64_open")? };
        let invoke: RemoteInvoke = unsafe { library.symbol(c"remote_handle64_invoke")? };
        let close: RemoteClose = unsafe { library.symbol(c"remote_handle64_close")? };
        let uri = b"file:///disc_signal.so?disc_signal_skel_handle_invoke&_modver=1.0&_dom=cdsp\0";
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
        // SAFETY: allocations have the exact lengths checked above.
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
            return crate::compute::interpolation::bicubic(pixels, width, height, convolve);
        }
        let package = driver_package()?;
        let _guard = DSP_LOCK
            .lock()
            .map_err(|_| "CDSP dispatch lock poisoned".to_string())?;
        if RETIRED.load(Ordering::Acquire) {
            return Err("CDSP submissions retired".into());
        }
        let library = Library::open(package)?;
        session(&library)?;
        dispatch_inner(pixels, width, height, scale, &library).map(|(values, _, _)| values)
    }

    fn dispatch_inner(
        pixels: &[f32],
        width: usize,
        height: usize,
        scale: usize,
        library: &Library,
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
        // SAFETY: signatures follow remote.h; the OEM library stays loaded through close.
        let open: RemoteOpen = unsafe { library.symbol(c"remote_handle64_open")? };
        let invoke: RemoteInvoke = unsafe { library.symbol(c"remote_handle64_invoke")? };
        let close: RemoteClose = unsafe { library.symbol(c"remote_handle64_close")? };
        let uri = b"file:///disc_signal.so?disc_signal_skel_handle_invoke&_modver=1.0&_dom=cdsp\0";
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
        // SAFETY: both buffer allocations are aligned and sized for these slices.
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
        // SAFETY: synchronous FastRPC invocation has completed and output remains allocated.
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
    Err("CDSP FastRPC requires an installed Windows CDSP driver".into())
}

#[cfg(windows)]
pub(crate) use windows_driver::neural_devices;
#[cfg(windows)]
pub use windows_driver::{convolve, dispatch, probe};
