//! Session-scoped Media Foundation camera and double-buffered BGRA feed.
//! An IPC publication can succeed even when the OS camera is unavailable.
//! Only the registered product provider participates in device activation.

pub const VCAM_MAGIC: u32 = u32::from_le_bytes(*b"DLVC");
pub const VCAM_VERSION: u32 = 1;
pub const VCAM_DEFAULT_MAPPING: &str = "Local\\DiscLibraryVirtualCamera_v1";
/// Cross-session feed identifier used when the camera provider is registered
/// under HKLM for Windows Camera Frame Server (Session 0, Local Service).
/// Uses a session-global named pipe rendezvous plus a delete-on-close
/// file-backed shared-memory buffer so an ordinary non-admin Studio process
/// can publish frames without `SeCreateGlobalPrivilege`.
pub const VCAM_SERVICE_MAPPING: &str = "\\\\.\\pipe\\DiscLibraryProgramCamera";

/// Fixed 64-byte shared-memory header preceding the two double-buffered BGRA
/// frame slots (`slot[0]`, `slot[1]`) inside the Win32 file mapping.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VcamSharedHeader {
    pub magic: u32,
    pub version: u32,
    /// Monotonic frame sequence counter; writers bump `seq` to odd while writing
    /// and to the next even number once `active_slot` is ready.
    pub seq: u64,
    pub active_slot: u32,
    pub width: u32,
    pub height: u32,
    pub fps: u32,
    pub stride: u32,
    pub pts_ms: u64,
    pub frame_bytes: u32,
    pub pixel_format: u32, // 0 = BGRA8 top-down
    pub slot_capacity: u32,
    pub _reserved: u32,
}

/// Capabilities reported by probing the host Windows Virtual Camera runtime.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WindowsVirtualCameraCapabilities {
    pub mf_virtual_camera_api_present: bool,
    pub software_camera_supported: bool,
    pub registered_source_clsid: Option<String>,
    pub registered_provider_dll: Option<String>,
    pub shared_mapping_name: String,
}

/// Bounded retry policy for Windows `IMFVirtualCamera` activation so a failed
/// first activation (for example while Frame Server is starting up or busy) is
/// retried on subsequent frames without spamming COM on every video tick.
#[derive(Clone, Debug)]
pub(crate) struct ActivationRetry {
    last_attempt: Option<std::time::Instant>,
    failures: u32,
    initial_interval: std::time::Duration,
    max_interval: std::time::Duration,
}

impl Default for ActivationRetry {
    fn default() -> Self {
        Self::new(
            std::time::Duration::from_millis(250),
            std::time::Duration::from_secs(2),
        )
    }
}

impl ActivationRetry {
    pub(crate) fn new(
        initial_interval: std::time::Duration,
        max_interval: std::time::Duration,
    ) -> Self {
        Self {
            last_attempt: None,
            failures: 0,
            initial_interval,
            max_interval: max_interval.max(initial_interval),
        }
    }

    pub(crate) fn current_interval(&self) -> std::time::Duration {
        if self.failures == 0 {
            return std::time::Duration::ZERO;
        }
        let shift = (self.failures - 1).min(10);
        let factor = 1u32 << shift;
        self.initial_interval
            .saturating_mul(factor)
            .min(self.max_interval)
    }

    pub(crate) fn should_attempt(&self, now: std::time::Instant) -> bool {
        match self.last_attempt {
            None => true,
            Some(prev) => now.saturating_duration_since(prev) >= self.current_interval(),
        }
    }

    pub(crate) fn record_failure(&mut self, now: std::time::Instant) {
        self.last_attempt = Some(now);
        self.failures = self.failures.saturating_add(1);
    }

    pub(crate) fn record_success(&mut self) {
        self.last_attempt = None;
        self.failures = 0;
    }
}

#[cfg(windows)]
mod win_impl {
    use super::*;
    use std::ffi::c_void;
    use std::ptr::{null, null_mut};
    use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};

    type P = *mut c_void;

    const PAGE_READONLY: u32 = 0x02;
    const PAGE_READWRITE: u32 = 0x04;
    const FILE_MAP_ALL_ACCESS: u32 = 0x000F_001F;
    const FILE_MAP_READ: u32 = 0x0004;
    const INVALID_HANDLE: P = (-1isize) as P;

    const GENERIC_READ: u32 = 0x8000_0000;
    const GENERIC_WRITE: u32 = 0x4000_0000;
    const FILE_SHARE_READ: u32 = 0x0000_0001;
    const FILE_SHARE_WRITE: u32 = 0x0000_0002;
    const FILE_SHARE_DELETE: u32 = 0x0000_0004;
    const CREATE_NEW: u32 = 1;
    const OPEN_EXISTING: u32 = 3;
    const FILE_ATTRIBUTE_DIRECTORY: u32 = 0x0000_0010;
    const FILE_ATTRIBUTE_NORMAL: u32 = 0x0000_0080;
    const FILE_ATTRIBUTE_TEMPORARY: u32 = 0x0000_0100;
    const FILE_ATTRIBUTE_REPARSE_POINT: u32 = 0x0000_0400;
    const FILE_ATTRIBUTE_NOT_CONTENT_INDEXED: u32 = 0x0000_2000;
    const FILE_FLAG_OPEN_REPARSE_POINT: u32 = 0x0020_0000;
    const FILE_FLAG_DELETE_ON_CLOSE: u32 = 0x0400_0000;
    const FILE_FLAG_OVERLAPPED: u32 = 0x4000_0000;
    const FILE_FLAG_FIRST_PIPE_INSTANCE: u32 = 0x0008_0000;
    const FILE_TYPE_DISK: u32 = 0x0001;

    const PIPE_ACCESS_DUPLEX: u32 = 0x0000_0003;
    const PIPE_TYPE_BYTE: u32 = 0x0000_0000;
    const PIPE_READMODE_BYTE: u32 = 0x0000_0000;
    const PIPE_WAIT: u32 = 0x0000_0000;
    const PIPE_REJECT_REMOTE_CLIENTS: u32 = 0x0000_0008;

    const ERROR_FILE_NOT_FOUND: u32 = 2;
    const ERROR_ACCESS_DENIED: u32 = 5;
    const ERROR_FILE_EXISTS: u32 = 80;
    const ERROR_BROKEN_PIPE: u32 = 109;
    const ERROR_ALREADY_EXISTS: u32 = 183;
    const ERROR_PIPE_BUSY: u32 = 231;
    const ERROR_PIPE_CONNECTED: u32 = 535;
    const ERROR_IO_PENDING: u32 = 997;

    const WAIT_OBJECT_0: u32 = 0x0000_0000;
    const INFINITE: u32 = 0xFFFF_FFFF;
    const SE_FILE_OBJECT: u32 = 1;
    const DACL_SECURITY_INFORMATION: u32 = 0x0000_0004;
    const PROTECTED_DACL_SECURITY_INFORMATION: u32 = 0x8000_0000;

    /// Owner writes. Only Local Service (Frame Server) and System also get read access.
    const SERVICE_FEED_SDDL: &str = "D:P(A;;GA;;;OW)(A;;GR;;;LS)(A;;GR;;;SY)";
    /// Staging directory under ProgramData: System/Admins full, Local Service read/traverse,
    /// Creator Owner full on own files, Authenticated Users add-file + traverse only.
    const SERVICE_STAGING_DIR_SDDL: &str =
        "D:P(A;OICI;GA;;;SY)(A;OICI;GA;;;BA)(A;OICI;GRGX;;;LS)(A;OICIIO;GA;;;CO)(A;;0x00100022;;;AU)";

    const PIPE_PREFIX: &str = "\\\\.\\pipe\\";
    const PIPE_HEADER: &str = "DLVC1\n";

    static FILE_NONCE: AtomicU64 = AtomicU64::new(1);

    #[repr(C)]
    struct SecurityAttributes {
        length: u32,
        descriptor: P,
        inherit: i32,
    }

    #[repr(C)]
    struct Overlapped {
        internal: usize,
        internal_high: usize,
        offset: u32,
        offset_high: u32,
        h_event: P,
    }

    #[repr(C)]
    struct ByHandleFileInformation {
        file_attributes: u32,
        creation_time: [u32; 2],
        last_access_time: [u32; 2],
        last_write_time: [u32; 2],
        volume_serial_number: u32,
        file_size_high: u32,
        file_size_low: u32,
        number_of_links: u32,
        file_index_high: u32,
        file_index_low: u32,
    }

    #[link(name = "advapi32")]
    extern "system" {
        fn ConvertStringSecurityDescriptorToSecurityDescriptorW(
            text: *const u16,
            revision: u32,
            descriptor: *mut P,
            size: *mut u32,
        ) -> i32;
        fn GetSecurityDescriptorDacl(
            descriptor: P,
            present: *mut i32,
            dacl: *mut P,
            defaulted: *mut i32,
        ) -> i32;
        fn SetNamedSecurityInfoW(
            object_name: *const u16,
            object_type: u32,
            security_info: u32,
            owner: P,
            group: P,
            dacl: P,
            sacl: P,
        ) -> u32;
    }

    #[link(name = "kernel32")]
    extern "system" {
        fn LocalFree(p: P) -> P;
        fn GetLastError() -> u32;
        fn CreateDirectoryW(path: *const u16, attrs: P) -> i32;
        fn CreateFileW(
            name: *const u16,
            access: u32,
            share_mode: u32,
            attrs: P,
            creation: u32,
            flags: u32,
            template: isize,
        ) -> isize;
        fn GetFileAttributesW(name: *const u16) -> u32;
        fn GetFileType(file: P) -> u32;
        #[allow(clashing_extern_declarations)]
        #[link_name = "GetFileInformationByHandle"]
        fn get_file_information_by_handle(file: isize, info: *mut ByHandleFileInformation) -> i32;
        fn CreateNamedPipeW(
            name: *const u16,
            open_mode: u32,
            pipe_mode: u32,
            max_instances: u32,
            out_buf: u32,
            in_buf: u32,
            default_timeout: u32,
            attrs: P,
        ) -> P;
        fn ConnectNamedPipe(pipe: P, overlapped: *mut Overlapped) -> i32;
        fn DisconnectNamedPipe(pipe: P) -> i32;
        fn WaitNamedPipeW(name: *const u16, timeout: u32) -> i32;
        fn WriteFile(
            file: P,
            buf: *const u8,
            len: u32,
            written: *mut u32,
            overlapped: *mut Overlapped,
        ) -> i32;
        fn ReadFile(file: isize, buf: *mut u8, len: u32, read: *mut u32, overlapped: P) -> i32;
        fn CreateFileMappingW(
            file: P,
            attrs: P,
            protect: u32,
            max_high: u32,
            max_low: u32,
            name: *const u16,
        ) -> P;
        fn OpenFileMappingW(access: u32, inherit: i32, name: *const u16) -> P;
        fn MapViewOfFile(mapping: P, access: u32, off_high: u32, off_low: u32, bytes: usize) -> P;
        fn UnmapViewOfFile(base: P) -> i32;
        fn CreateEventW(attrs: P, manual_reset: i32, init_state: i32, name: *const u16) -> P;
        fn SetEvent(handle: P) -> i32;
        fn ResetEvent(handle: P) -> i32;
        fn WaitForSingleObject(handle: P, millis: u32) -> u32;
        fn WaitForMultipleObjects(count: u32, handles: *const P, wait_all: i32, millis: u32)
            -> u32;
        fn GetOverlappedResult(
            file: P,
            overlapped: *mut Overlapped,
            transferred: *mut u32,
            wait: i32,
        ) -> i32;
        fn CancelIoEx(file: P, overlapped: *mut Overlapped) -> i32;
        fn LoadLibraryW(name: *const u16) -> P;
        fn GetProcAddress(module: P, proc_name: *const u8) -> P;
        fn FreeLibrary(module: P) -> i32;
    }
    use crate::win_kernel::CloseHandle;

    struct OwnedSecurityDescriptor {
        attrs: SecurityAttributes,
    }

    impl OwnedSecurityDescriptor {
        fn from_sddl(sddl: &str) -> Result<Self, String> {
            let sddl_w = wide(sddl);
            let mut attrs = SecurityAttributes {
                length: std::mem::size_of::<SecurityAttributes>() as u32,
                descriptor: null_mut(),
                inherit: 0,
            };
            // SAFETY: `descriptor` is freed in `Drop` via `LocalFree`.
            if unsafe {
                ConvertStringSecurityDescriptorToSecurityDescriptorW(
                    sddl_w.as_ptr(),
                    1,
                    &mut attrs.descriptor,
                    null_mut(),
                )
            } == 0
            {
                return Err(format!(
                    "Camera access control failed. {}",
                    std::io::Error::last_os_error()
                ));
            }
            Ok(Self { attrs })
        }

        fn as_mut_ptr(&mut self) -> P {
            std::ptr::addr_of_mut!(self.attrs).cast()
        }
    }

    impl Drop for OwnedSecurityDescriptor {
        fn drop(&mut self) {
            if !self.attrs.descriptor.is_null() {
                unsafe { LocalFree(self.attrs.descriptor) };
            }
        }
    }

    fn machine_staging_dir() -> Option<std::path::PathBuf> {
        let base =
            std::env::var_os("ProgramData").or_else(|| std::env::var_os("ALLUSERSPROFILE"))?;
        Some(
            std::path::PathBuf::from(base)
                .join("DiscLibrary")
                .join("ProgramCamera"),
        )
    }

    fn is_usable_staging_dir(dir: &std::path::Path) -> bool {
        let path_w = wide(&dir.to_string_lossy());
        let attrs = unsafe { GetFileAttributesW(path_w.as_ptr()) };
        attrs != u32::MAX
            && (attrs & FILE_ATTRIBUTE_DIRECTORY) != 0
            && (attrs & FILE_ATTRIBUTE_REPARSE_POINT) == 0
    }

    /// Provision the `%ProgramData%\DiscLibrary\ProgramCamera` staging directory
    /// with a protected ACL allowing non-admin users to create uniquely named
    /// delete-on-close camera feed buffers readable by Local Service (Frame Server).
    pub(crate) fn provision_machine_staging_dir() -> Result<(), String> {
        let Some(dir) = machine_staging_dir() else {
            return Ok(());
        };
        if let Some(parent) = dir.parent() {
            let parent_w = wide(&parent.to_string_lossy());
            let _ = unsafe { CreateDirectoryW(parent_w.as_ptr(), null_mut()) };
        }
        let dir_w = wide(&dir.to_string_lossy());
        let created = unsafe { CreateDirectoryW(dir_w.as_ptr(), null_mut()) };
        if created == 0 {
            let err = unsafe { GetLastError() };
            if err != ERROR_ALREADY_EXISTS {
                return Err(format!(
                    "Camera staging directory creation failed (win32={err})"
                ));
            }
        }
        if !is_usable_staging_dir(&dir) {
            return Err("Camera staging directory is invalid or a reparse point".into());
        }
        let sd = OwnedSecurityDescriptor::from_sddl(SERVICE_STAGING_DIR_SDDL)?;
        let mut present = 0i32;
        let mut defaulted = 0i32;
        let mut dacl: P = null_mut();
        if unsafe {
            GetSecurityDescriptorDacl(sd.attrs.descriptor, &mut present, &mut dacl, &mut defaulted)
        } == 0
            || present == 0
            || dacl.is_null()
        {
            return Err("Camera staging directory DACL unavailable".into());
        }
        let st = unsafe {
            SetNamedSecurityInfoW(
                dir_w.as_ptr(),
                SE_FILE_OBJECT,
                DACL_SECURITY_INFORMATION | PROTECTED_DACL_SECURITY_INFORMATION,
                null_mut(),
                null_mut(),
                dacl,
                null_mut(),
            )
        };
        if st != 0 {
            return Err(format!("Camera staging directory ACL failed (win32={st})"));
        }
        Ok(())
    }

    fn pipe_name_for_global(name: &str) -> Option<String> {
        let leaf = name.strip_prefix("Global\\")?;
        if leaf.is_empty() || leaf.contains('\\') || leaf.contains('/') {
            return None;
        }
        Some(format!("{PIPE_PREFIX}{leaf}"))
    }

    fn is_valid_local_backing_path(path: &str) -> bool {
        if path.is_empty() || path.contains('\0') || path.contains('\r') || path.contains('\n') {
            return false;
        }
        let rest = path.strip_prefix("\\\\?\\").unwrap_or(path);
        if rest.starts_with("\\\\") {
            return false;
        }
        let bytes = rest.as_bytes();
        bytes.len() >= 4 && bytes[0].is_ascii_alphabetic() && bytes[1] == b':' && bytes[2] == b'\\'
    }

    fn create_backing_file(total_bytes: usize) -> Result<(P, P, std::path::PathBuf), String> {
        let mut sd = OwnedSecurityDescriptor::from_sddl(SERVICE_FEED_SDDL)?;
        let mut candidates = Vec::new();
        if let Some(dir) = machine_staging_dir() {
            if is_usable_staging_dir(&dir) {
                candidates.push(dir);
            }
        }
        candidates.push(std::env::temp_dir());

        let pid = std::process::id();
        let mut last_err = String::from("No writable camera backing directory");
        for dir in candidates {
            for _ in 0..8 {
                let seq = FILE_NONCE.fetch_add(1, Ordering::Relaxed);
                let nanos = std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH)
                    .map(|d| d.as_nanos())
                    .unwrap_or(0);
                let path = dir.join(format!("disc_vcam_{pid}_{seq}_{nanos:x}.shm"));
                let path_w = wide(&path.to_string_lossy());
                // SAFETY: `path_w` is NUL-terminated UTF-16 and `sd` remains live during the call.
                let file = unsafe {
                    CreateFileW(
                        path_w.as_ptr(),
                        GENERIC_READ | GENERIC_WRITE,
                        FILE_SHARE_READ | FILE_SHARE_DELETE,
                        sd.as_mut_ptr(),
                        CREATE_NEW,
                        FILE_ATTRIBUTE_TEMPORARY
                            | FILE_ATTRIBUTE_NOT_CONTENT_INDEXED
                            | FILE_FLAG_DELETE_ON_CLOSE,
                        0,
                    )
                } as P;
                if file == INVALID_HANDLE {
                    let err = unsafe { GetLastError() };
                    if err == ERROR_FILE_EXISTS || err == ERROR_ALREADY_EXISTS {
                        continue;
                    }
                    last_err = format!("CreateFileW({}) failed (win32={err})", path.display());
                    break;
                }
                // Unnamed file-backed section requires zero `SeCreateGlobalPrivilege`.
                let mapping = unsafe {
                    CreateFileMappingW(
                        file,
                        null_mut(),
                        PAGE_READWRITE,
                        (total_bytes >> 32) as u32,
                        (total_bytes & 0xFFFF_FFFF) as u32,
                        null(),
                    )
                };
                if mapping.is_null() {
                    let err = std::io::Error::last_os_error();
                    unsafe { CloseHandle(file) };
                    return Err(format!("CreateFileMappingW(backing file) failed. {err}"));
                }
                return Ok((file, mapping, path));
            }
        }
        Err(last_err)
    }

    fn wait_overlapped(
        pipe: P,
        ov: &mut Overlapped,
        stop_event: P,
        io_event: P,
        timeout_ms: u32,
    ) -> Result<u32, u32> {
        let handles = [stop_event, io_event];
        let waited = unsafe { WaitForMultipleObjects(2, handles.as_ptr(), 0, timeout_ms) };
        if waited == WAIT_OBJECT_0 + 1 {
            let mut transferred = 0u32;
            if unsafe { GetOverlappedResult(pipe, ov, &mut transferred, 0) } != 0 {
                return Ok(transferred);
            }
            return Err(unsafe { GetLastError() });
        }
        // Always cancel and wait for completion before `ov` leaves the stack.
        unsafe {
            let _ = CancelIoEx(pipe, ov);
            let mut transferred = 0u32;
            let _ = GetOverlappedResult(pipe, ov, &mut transferred, 1);
        }
        Err(if waited == WAIT_OBJECT_0 { 0 } else { 1460 })
    }

    struct PipeRendezvous {
        stop_event: P,
        thread: Option<std::thread::JoinHandle<()>>,
    }

    // SAFETY: `stop_event` is an owned Win32 event handle synchronized across Drop and the listener thread.
    unsafe impl Send for PipeRendezvous {}

    impl PipeRendezvous {
        fn start(pipe_name: &str, backing_path: &std::path::Path) -> Result<Self, String> {
            let mut sd = OwnedSecurityDescriptor::from_sddl(SERVICE_FEED_SDDL)?;
            let pipe_w = wide(pipe_name);
            // MaxInstances = 1 + FILE_FLAG_FIRST_PIPE_INSTANCE enforces strict single-producer
            // ownership and blocks second-server pipe squatting across all sessions.
            let pipe = unsafe {
                CreateNamedPipeW(
                    pipe_w.as_ptr(),
                    PIPE_ACCESS_DUPLEX | FILE_FLAG_FIRST_PIPE_INSTANCE | FILE_FLAG_OVERLAPPED,
                    PIPE_TYPE_BYTE | PIPE_READMODE_BYTE | PIPE_WAIT | PIPE_REJECT_REMOTE_CLIENTS,
                    1,
                    1024,
                    64,
                    0,
                    sd.as_mut_ptr(),
                )
            };
            if pipe == INVALID_HANDLE {
                let err = unsafe { GetLastError() };
                if err == ERROR_PIPE_BUSY {
                    return Err("Camera feed is already in use".into());
                }
                if err == ERROR_ACCESS_DENIED {
                    // `FILE_FLAG_FIRST_PIPE_INSTANCE` reports ERROR_ACCESS_DENIED when
                    // another producer already owns this pipe name.
                    let busy = unsafe { WaitNamedPipeW(pipe_w.as_ptr(), 0) } != 0
                        || unsafe { GetLastError() } != ERROR_FILE_NOT_FOUND;
                    if busy {
                        return Err("Camera feed is already in use".into());
                    }
                }
                return Err(format!(
                    "Camera rendezvous pipe {pipe_name} failed (win32={err})"
                ));
            }

            let stop_event = unsafe { CreateEventW(null_mut(), 1, 0, null()) };
            let io_event = unsafe { CreateEventW(null_mut(), 1, 0, null()) };
            if stop_event.is_null() || io_event.is_null() {
                if !stop_event.is_null() {
                    unsafe { CloseHandle(stop_event) };
                }
                if !io_event.is_null() {
                    unsafe { CloseHandle(io_event) };
                }
                unsafe { CloseHandle(pipe) };
                return Err("Camera rendezvous event creation failed".into());
            }

            let payload = format!("{PIPE_HEADER}{}\n", backing_path.to_string_lossy()).into_bytes();
            let pipe_raw = pipe as usize;
            let stop_raw = stop_event as usize;
            let io_raw = io_event as usize;

            let thread = std::thread::Builder::new()
                .name("vcam-pipe".into())
                .spawn(move || {
                    let pipe = pipe_raw as P;
                    let stop = stop_raw as P;
                    let io = io_raw as P;
                    loop {
                        if unsafe { WaitForSingleObject(stop, 0) } == WAIT_OBJECT_0 {
                            break;
                        }
                        unsafe { ResetEvent(io) };
                        let mut ov = Overlapped {
                            internal: 0,
                            internal_high: 0,
                            offset: 0,
                            offset_high: 0,
                            h_event: io,
                        };
                        let connected = if unsafe { ConnectNamedPipe(pipe, &mut ov) } != 0 {
                            true
                        } else {
                            match unsafe { GetLastError() } {
                                ERROR_PIPE_CONNECTED => true,
                                ERROR_IO_PENDING => {
                                    wait_overlapped(pipe, &mut ov, stop, io, INFINITE).is_ok()
                                }
                                _ => break,
                            }
                        };
                        if !connected {
                            if unsafe { WaitForSingleObject(stop, 0) } == WAIT_OBJECT_0 {
                                break;
                            }
                            continue;
                        }

                        // Deliver the backing file path to the connecting read-only client.
                        unsafe { ResetEvent(io) };
                        let mut wov = Overlapped {
                            internal: 0,
                            internal_high: 0,
                            offset: 0,
                            offset_high: 0,
                            h_event: io,
                        };
                        let mut written = 0u32;
                        let wok = unsafe {
                            WriteFile(
                                pipe,
                                payload.as_ptr(),
                                payload.len() as u32,
                                &mut written,
                                &mut wov,
                            )
                        };
                        let write_ok = if wok != 0 {
                            true
                        } else if unsafe { GetLastError() } == ERROR_IO_PENDING {
                            wait_overlapped(pipe, &mut wov, stop, io, 500).is_ok()
                        } else {
                            false
                        };

                        // Wait briefly for the client to finish reading and close its pipe handle
                        // (which completes our overlapped read with ERROR_BROKEN_PIPE) so
                        // `DisconnectNamedPipe` never discards unread bytes.
                        if write_ok {
                            unsafe { ResetEvent(io) };
                            let mut rov = Overlapped {
                                internal: 0,
                                internal_high: 0,
                                offset: 0,
                                offset_high: 0,
                                h_event: io,
                            };
                            let mut ack = [0u8; 1];
                            let mut got = 0u32;
                            let rok = unsafe {
                                ReadFile(
                                    pipe as isize,
                                    ack.as_mut_ptr(),
                                    1,
                                    &mut got,
                                    std::ptr::addr_of_mut!(rov).cast(),
                                )
                            };
                            if rok == 0 && unsafe { GetLastError() } == ERROR_IO_PENDING {
                                let _ = wait_overlapped(pipe, &mut rov, stop, io, 500);
                            }
                        }

                        unsafe { DisconnectNamedPipe(pipe) };
                    }
                    unsafe {
                        CloseHandle(pipe);
                        CloseHandle(io);
                    }
                })
                .map_err(|e| {
                    unsafe {
                        CloseHandle(pipe);
                        CloseHandle(io_event);
                        CloseHandle(stop_event);
                    }
                    format!("Camera rendezvous thread failed. {e}")
                })?;

            Ok(Self {
                stop_event,
                thread: Some(thread),
            })
        }
    }

    impl Drop for PipeRendezvous {
        fn drop(&mut self) {
            if !self.stop_event.is_null() {
                unsafe { SetEvent(self.stop_event) };
            }
            if let Some(handle) = self.thread.take() {
                let _ = handle.join();
            }
            if !self.stop_event.is_null() {
                unsafe { CloseHandle(self.stop_event) };
                self.stop_event = null_mut();
            }
        }
    }

    type MfIsVirtualCameraTypeSupportedFn = unsafe extern "system" fn(i32, *mut i32) -> i32;
    type MfCreateVirtualCameraFn = unsafe extern "system" fn(
        i32,
        i32,
        i32,
        *const u16,
        *const u16,
        *const u8,
        u32,
        *mut P,
    ) -> i32;

    fn wide(s: &str) -> Vec<u16> {
        s.encode_utf16().chain([0]).collect()
    }

    /// Probe Windows 11 `mfsensorgroup.dll` virtual camera support and optional
    /// user-registered Media Source CLSID (`DISC_LIBRARY_VCAM_CLSID`).
    pub fn probe_windows_virtual_camera() -> WindowsVirtualCameraCapabilities {
        let dll = wide("mfsensorgroup.dll");
        // SAFETY: `dll` is a NUL-terminated UTF-16 DLL name.
        let module = unsafe { LoadLibraryW(dll.as_ptr()) };
        let (api_present, sw_supported) = if !module.is_null() {
            // SAFETY: valid loaded module handle and NUL-terminated ASCII symbol names.
            let is_sup_sym =
                unsafe { GetProcAddress(module, b"MFIsVirtualCameraTypeSupported\0".as_ptr()) };
            let create_sym = unsafe { GetProcAddress(module, b"MFCreateVirtualCamera\0".as_ptr()) };
            let mut supported_flag: i32 = 0;
            if !is_sup_sym.is_null() {
                unsafe {
                    let f: MfIsVirtualCameraTypeSupportedFn = std::mem::transmute(is_sup_sym);
                    let _ = f(0, &mut supported_flag);
                }
            }
            unsafe { FreeLibrary(module) };
            (!create_sym.is_null(), supported_flag != 0)
        } else {
            (false, false)
        };
        let service = crate::vcam_com::service_provider();
        let mapping = if service.is_some() {
            VCAM_SERVICE_MAPPING
        } else {
            VCAM_DEFAULT_MAPPING
        };
        let registered_provider_dll = service.or_else(crate::vcam_com::registered_vcam_dll_path);
        let registered_source_clsid = std::env::var("DISC_LIBRARY_VCAM_CLSID")
            .ok()
            .map(|s| s.trim().to_owned())
            .filter(|s| s.starts_with('{') && s.ends_with('}'))
            .or_else(|| {
                registered_provider_dll
                    .as_ref()
                    .map(|_| crate::vcam_com::VCAM_PROVIDER_CLSID_STR.to_owned())
            });
        WindowsVirtualCameraCapabilities {
            mf_virtual_camera_api_present: api_present,
            software_camera_supported: sw_supported,
            registered_source_clsid,
            registered_provider_dll,
            shared_mapping_name: mapping.to_owned(),
        }
    }

    struct MfVirtualCameraHandle {
        module: P,
        vcam: P,
    }

    impl MfVirtualCameraHandle {
        fn try_start(friendly_name: &str, clsid: &str) -> Result<Self, String> {
            let dll = wide("mfsensorgroup.dll");
            let module = unsafe { LoadLibraryW(dll.as_ptr()) };
            if module.is_null() {
                return Err("camera service API could not load".into());
            }
            let create_sym = unsafe { GetProcAddress(module, b"MFCreateVirtualCamera\0".as_ptr()) };
            if create_sym.is_null() {
                unsafe { FreeLibrary(module) };
                return Err("device creation API is unavailable".into());
            }
            let fname_w = wide(friendly_name);
            let clsid_w = wide(clsid);
            let mut vcam: P = null_mut();
            let hr = unsafe {
                let create: MfCreateVirtualCameraFn = std::mem::transmute(create_sym);
                create(
                    0, // MFVirtualCameraType_SoftwareCameraSource
                    0, // MFVirtualCameraLifetime_Session
                    0, // MFVirtualCameraAccess_CurrentUser
                    fname_w.as_ptr(),
                    clsid_w.as_ptr(),
                    null(),
                    0,
                    &mut vcam,
                )
            };
            if hr < 0 || vcam.is_null() {
                unsafe { FreeLibrary(module) };
                return Err(format!("creation failed (0x{hr:08X})"));
            }
            // IMFVirtualCamera::Start is vtable slot 36.
            let start_hr = unsafe {
                let tbl = *vcam.cast::<*const P>();
                let start: unsafe extern "system" fn(P, P) -> i32 =
                    std::mem::transmute(*tbl.add(36));
                start(vcam, null_mut())
            };
            if start_hr < 0 {
                unsafe {
                    let tbl = *vcam.cast::<*const P>();
                    let rel: unsafe extern "system" fn(P) -> u32 = std::mem::transmute(*tbl.add(2));
                    rel(vcam);
                    FreeLibrary(module);
                }
                return Err(format!("start failed (0x{start_hr:08X})"));
            }
            let handle = Self { module, vcam };
            // A registered device with an inaccessible provider cannot supply samples.
            // SAFETY: GetMediaSource (39) returns an owned IMFMediaSource reference.
            unsafe {
                let tbl = *vcam.cast::<*const P>();
                let get: unsafe extern "system" fn(P, *mut P) -> i32 =
                    std::mem::transmute(*tbl.add(39));
                let mut source: P = null_mut();
                let hr = get(vcam, &mut source);
                if hr < 0 || source.is_null() {
                    return Err(format!("media source activation failed (0x{hr:08X})"));
                }
                let release: unsafe extern "system" fn(P) -> u32 =
                    std::mem::transmute(*(*source.cast::<*const P>()).add(2));
                release(source);
            }
            Ok(handle)
        }
    }

    impl Drop for MfVirtualCameraHandle {
        fn drop(&mut self) {
            if !self.vcam.is_null() {
                // SAFETY: Stop (37), Remove (38), Shutdown (43), Release (2) on live IMFVirtualCamera.
                unsafe {
                    let tbl = *self.vcam.cast::<*const P>();
                    let stop: unsafe extern "system" fn(P) -> i32 =
                        std::mem::transmute(*tbl.add(37));
                    let remove: unsafe extern "system" fn(P) -> i32 =
                        std::mem::transmute(*tbl.add(38));
                    let shutdown: unsafe extern "system" fn(P) -> i32 =
                        std::mem::transmute(*tbl.add(43));
                    let release: unsafe extern "system" fn(P) -> u32 =
                        std::mem::transmute(*tbl.add(2));
                    let _ = stop(self.vcam);
                    let _ = remove(self.vcam);
                    let _ = shutdown(self.vcam);
                    release(self.vcam);
                }
            }
            if !self.module.is_null() {
                unsafe { FreeLibrary(self.module) };
            }
        }
    }

    /// Live Windows Virtual Camera producer publishing double-buffered BGRA frames
    /// to named Win32 shared memory (or cross-session file-backed shared memory with
    /// a named-pipe rendezvous) and optionally driving Windows 11 `IMFVirtualCamera`.
    pub struct WindowsVirtualCamera {
        backing_file: P,
        mapping: P,
        event: P,
        view: P,
        pipe_rendezvous: Option<PipeRendezvous>,
        slot_capacity: usize,
        seq: u64,
        mapping_name: String,
        caps: WindowsVirtualCameraCapabilities,
        mf_vcam: Option<MfVirtualCameraHandle>,
        activation_error: Option<String>,
        activation_retry: ActivationRetry,
    }

    // SAFETY: Win32 handles, mapped view, and rendezvous thread are exclusively owned by `Self`.
    unsafe impl Send for WindowsVirtualCamera {}

    impl WindowsVirtualCamera {
        /// Open the active Windows Virtual Camera IPC sink (`VCAM_SERVICE_MAPPING` when
        /// installed machine-wide for Frame Server, otherwise `Local\DiscLibraryVirtualCamera_v1`).
        pub fn open(max_width: u32, max_height: u32) -> Result<Self, String> {
            let name = probe_windows_virtual_camera().shared_mapping_name;
            Self::open_named(&name, max_width, max_height)
        }

        /// Open a named Windows Virtual Camera shared-memory IPC sink (useful for isolated tests).
        pub fn open_named(
            mapping_name: &str,
            max_width: u32,
            max_height: u32,
        ) -> Result<Self, String> {
            let slot_capacity = max_width
                .max(64)
                .checked_mul(max_height.max(64))
                .and_then(|n| n.checked_mul(4))
                .ok_or("Camera frame exceeds the IPC format")?
                as usize;
            let total_bytes = slot_capacity
                .checked_mul(2)
                .and_then(|n| n.checked_add(std::mem::size_of::<VcamSharedHeader>()))
                .ok_or("Camera mapping exceeds address space")?;

            if mapping_name.starts_with(PIPE_PREFIX) {
                return Self::open_pipe_backed(mapping_name, slot_capacity, total_bytes);
            }

            let map_w = wide(mapping_name);
            let evt_w = wide(&format!("{mapping_name}_Event"));

            let mut sd = if mapping_name.starts_with("Global\\") {
                Some(OwnedSecurityDescriptor::from_sddl(SERVICE_FEED_SDDL)?)
            } else {
                None
            };
            let security = sd.as_mut().map_or(null_mut(), |s| s.as_mut_ptr());
            // SAFETY: INVALID_HANDLE allocates pagefile-backed named shared memory.
            let mapping = unsafe {
                CreateFileMappingW(
                    INVALID_HANDLE,
                    security,
                    PAGE_READWRITE,
                    (total_bytes >> 32) as u32,
                    (total_bytes & 0xFFFF_FFFF) as u32,
                    map_w.as_ptr(),
                )
            };
            let error = std::io::Error::last_os_error();
            drop(sd);
            if mapping.is_null() {
                if error.raw_os_error() == Some(ERROR_ACCESS_DENIED as i32) {
                    if let Some(pipe_name) = pipe_name_for_global(mapping_name) {
                        return Self::open_pipe_backed(&pipe_name, slot_capacity, total_bytes);
                    }
                }
                return Err(format!("Camera mapping {mapping_name} failed. {error}"));
            }
            if error.raw_os_error() == Some(ERROR_ALREADY_EXISTS as i32) {
                unsafe { CloseHandle(mapping) };
                return Err("Camera feed is already in use".into());
            }
            let view = unsafe { MapViewOfFile(mapping, FILE_MAP_ALL_ACCESS, 0, 0, total_bytes) };
            if view.is_null() {
                unsafe { CloseHandle(mapping) };
                return Err(format!("MapViewOfFile({mapping_name}) failed"));
            }
            let event = unsafe { CreateEventW(null_mut(), 0, 0, evt_w.as_ptr()) };
            Self::init_shared_header(view, slot_capacity);

            Self::finish_open(
                null_mut(),
                mapping,
                event,
                view,
                None,
                slot_capacity,
                mapping_name,
            )
        }

        fn open_pipe_backed(
            pipe_name: &str,
            slot_capacity: usize,
            total_bytes: usize,
        ) -> Result<Self, String> {
            let (backing_file, mapping, backing_path) = create_backing_file(total_bytes)?;
            let view = unsafe { MapViewOfFile(mapping, FILE_MAP_ALL_ACCESS, 0, 0, total_bytes) };
            if view.is_null() {
                unsafe {
                    CloseHandle(mapping);
                    CloseHandle(backing_file);
                }
                return Err(format!("MapViewOfFile({pipe_name}) failed"));
            }
            // Initialize header once before advertising the backing file on the pipe.
            Self::init_shared_header(view, slot_capacity);

            let rendezvous = match PipeRendezvous::start(pipe_name, &backing_path) {
                Ok(r) => r,
                Err(e) => {
                    unsafe {
                        UnmapViewOfFile(view);
                        CloseHandle(mapping);
                        CloseHandle(backing_file);
                    }
                    return Err(e);
                }
            };

            Self::finish_open(
                backing_file,
                mapping,
                null_mut(),
                view,
                Some(rendezvous),
                slot_capacity,
                pipe_name,
            )
        }

        fn init_shared_header(view: P, slot_capacity: usize) {
            let hdr = VcamSharedHeader {
                magic: VCAM_MAGIC,
                version: VCAM_VERSION,
                seq: 0,
                active_slot: 0,
                width: 0,
                height: 0,
                fps: 30,
                stride: 0,
                pts_ms: 0,
                frame_bytes: 0,
                pixel_format: 0,
                slot_capacity: slot_capacity as u32,
                _reserved: 0,
            };
            // SAFETY: `view` points to at least `size_of::<VcamSharedHeader>() + 2 * slot_capacity` bytes.
            unsafe {
                std::ptr::write(view as *mut VcamSharedHeader, hdr);
            }
        }

        fn finish_open(
            backing_file: P,
            mapping: P,
            event: P,
            view: P,
            pipe_rendezvous: Option<PipeRendezvous>,
            slot_capacity: usize,
            mapping_name: &str,
        ) -> Result<Self, String> {
            // The media source negotiates dimensions from the first published
            // header. Starting before then would pin the fallback dimensions.
            let caps = probe_windows_virtual_camera();
            let mf_vcam = None;

            Ok(Self {
                backing_file,
                mapping,
                event,
                view,
                pipe_rendezvous,
                slot_capacity,
                seq: 0,
                mapping_name: mapping_name.to_owned(),
                caps,
                mf_vcam,
                activation_error: None,
                activation_retry: ActivationRetry::default(),
            })
        }

        /// Publish one top-down BGRA frame (`width * height * 4` bytes) into the
        /// inactive double-buffer slot and flip the sequence counter + wake event.
        pub fn publish_bgra(
            &mut self,
            width: u32,
            height: u32,
            fps: u32,
            pts_ms: u64,
            bgra: &[u8],
        ) -> Result<(), String> {
            let need = (width as usize)
                .saturating_mul(height as usize)
                .saturating_mul(4);
            if fps == 0 {
                return Err("Virtual camera frame rate must be positive".into());
            }
            if need == 0 || bgra.len() != need || need > self.slot_capacity {
                return Err(format!(
                    "Virtual camera frame {width}x{height} needs {need} bytes, received {} with slot capacity {}",
                    bgra.len(), self.slot_capacity
                ));
            }
            let next_slot = ((self.seq / 2) & 1) as usize;
            let hdr_size = std::mem::size_of::<VcamSharedHeader>();
            let slot_offset = hdr_size + next_slot * self.slot_capacity;

            // SAFETY: `self.view` holds header + 2 slots of `slot_capacity` bytes.
            unsafe {
                let dst = (self.view as *mut u8).add(slot_offset);
                std::ptr::copy_nonoverlapping(bgra.as_ptr(), dst, need);

                let hdr = &mut *(self.view as *mut VcamSharedHeader);
                let seq_atomic = &*(std::ptr::addr_of!(hdr.seq) as *const AtomicU64);
                let slot_atomic = &*(std::ptr::addr_of!(hdr.active_slot) as *const AtomicU32);
                self.seq = self.seq.wrapping_add(1);
                // Also order subsequent metadata writes after the odd marker
                // on weakly ordered processors.
                seq_atomic.swap(self.seq, Ordering::AcqRel);
                hdr.width = width;
                hdr.height = height;
                hdr.fps = fps;
                hdr.stride = width * 4;
                hdr.pts_ms = pts_ms;
                hdr.frame_bytes = need as u32;
                slot_atomic.store(next_slot as u32, Ordering::Release);
                self.seq = self.seq.wrapping_add(1);
                seq_atomic.store(self.seq, Ordering::Release); // even = stable frame ready
            }
            if self.mf_vcam.is_none() && self.mapping_name == self.caps.shared_mapping_name {
                if width % 2 != 0 || height % 2 != 0 {
                    self.activation_error = Some("NV12 output requires even dimensions".into());
                } else if self.caps.mf_virtual_camera_api_present
                    && self.caps.software_camera_supported
                    && self
                        .caps
                        .registered_provider_dll
                        .as_deref()
                        .is_some_and(|p| std::path::Path::new(p).is_file())
                {
                    let now = std::time::Instant::now();
                    if self.activation_retry.should_attempt(now) {
                        match MfVirtualCameraHandle::try_start(
                            "Studio Program",
                            crate::vcam_com::VCAM_PROVIDER_CLSID_STR,
                        ) {
                            Ok(device) => {
                                self.mf_vcam = Some(device);
                                self.activation_error = None;
                                self.activation_retry.record_success();
                            }
                            Err(error) => {
                                self.activation_error = Some(
                                    if self.mapping_name == VCAM_DEFAULT_MAPPING {
                                        format!("{error}. Frame Server has no machine-wide camera provider")
                                    } else {
                                        error
                                    },
                                );
                                self.activation_retry.record_failure(now);
                            }
                        }
                    }
                }
            }
            if !self.event.is_null() {
                // SAFETY: `self.event` is a valid Win32 event handle.
                unsafe { SetEvent(self.event) };
            }
            Ok(())
        }

        pub fn device_active(&self) -> bool {
            self.mf_vcam.is_some()
        }

        pub fn status_label(&self) -> String {
            if self.mf_vcam.is_some() {
                format!(
                    "Windows 11 IMFVirtualCamera + IPC active ({})",
                    self.mapping_name
                )
            } else if self.caps.mf_virtual_camera_api_present && self.caps.software_camera_supported
            {
                format!(
                    "Camera unavailable. Windows Virtual Camera {}. Internal feed only.",
                    self.activation_error
                        .as_deref()
                        .unwrap_or("provider is not installed for this feed")
                )
            } else {
                "Camera unavailable. Windows Virtual Camera API unsupported. Internal feed only."
                    .into()
            }
        }
    }

    impl Drop for WindowsVirtualCamera {
        fn drop(&mut self) {
            self.mf_vcam = None;
            self.pipe_rendezvous = None;
            if !self.view.is_null() {
                unsafe { UnmapViewOfFile(self.view) };
            }
            if !self.event.is_null() {
                unsafe { CloseHandle(self.event) };
            }
            if !self.mapping.is_null() {
                unsafe { CloseHandle(self.mapping) };
            }
            if !self.backing_file.is_null() {
                unsafe { CloseHandle(self.backing_file) };
            }
        }
    }

    /// Read-only consumer of a live [`WindowsVirtualCamera`] shared-memory stream.
    pub struct WindowsVirtualCameraReader {
        mapping: P,
        view: P,
        slot_capacity: usize,
    }

    impl WindowsVirtualCameraReader {
        pub fn open_named(mapping_name: &str) -> Result<Self, String> {
            if mapping_name.starts_with(PIPE_PREFIX) {
                return Self::open_pipe_backed(mapping_name);
            }
            let map_w = wide(mapping_name);
            let mapping = unsafe { OpenFileMappingW(FILE_MAP_READ, 0, map_w.as_ptr()) };
            if mapping.is_null() {
                if let Some(pipe_name) = pipe_name_for_global(mapping_name) {
                    if let Ok(reader) = Self::open_pipe_backed(&pipe_name) {
                        return Ok(reader);
                    }
                }
                return Err(format!("OpenFileMappingW({mapping_name}) failed"));
            }
            Self::map_readonly_section(mapping, None)
        }

        fn open_pipe_backed(pipe_name: &str) -> Result<Self, String> {
            let pipe_w = wide(pipe_name);
            let mut pipe = INVALID_HANDLE;
            for _ in 0..5 {
                pipe = unsafe {
                    CreateFileW(
                        pipe_w.as_ptr(),
                        GENERIC_READ,
                        0,
                        null_mut(),
                        OPEN_EXISTING,
                        0,
                        0,
                    )
                } as P;
                if pipe != INVALID_HANDLE {
                    break;
                }
                let err = unsafe { GetLastError() };
                if err == ERROR_PIPE_BUSY {
                    let _ = unsafe { WaitNamedPipeW(pipe_w.as_ptr(), 500) };
                    continue;
                }
                return Err(format!(
                    "Open camera rendezvous pipe({pipe_name}) failed (win32={err})"
                ));
            }
            if pipe == INVALID_HANDLE {
                return Err(format!("Camera rendezvous pipe({pipe_name}) busy"));
            }

            let mut buf = Vec::with_capacity(512);
            let mut chunk = [0u8; 512];
            while buf.len() < 4096 {
                let mut got = 0u32;
                let ok = unsafe {
                    ReadFile(
                        pipe as isize,
                        chunk.as_mut_ptr(),
                        chunk.len() as u32,
                        &mut got,
                        null_mut(),
                    )
                };
                if ok == 0 {
                    let err = unsafe { GetLastError() };
                    if err == ERROR_BROKEN_PIPE {
                        break;
                    }
                    unsafe { CloseHandle(pipe) };
                    return Err(format!(
                        "Read camera rendezvous pipe({pipe_name}) failed (win32={err})"
                    ));
                }
                if got == 0 {
                    break;
                }
                buf.extend_from_slice(&chunk[..got as usize]);
                if let Some(rest) = buf.strip_prefix(PIPE_HEADER.as_bytes()) {
                    if rest.contains(&b'\n') {
                        break;
                    }
                }
            }
            unsafe { CloseHandle(pipe) };

            let text = std::str::from_utf8(&buf)
                .map_err(|_| "Invalid camera rendezvous payload".to_owned())?;
            let path = text
                .strip_prefix(PIPE_HEADER)
                .and_then(|rest| rest.split('\n').next())
                .ok_or_else(|| "Malformed camera rendezvous payload".to_owned())?;
            if !is_valid_local_backing_path(path) {
                return Err("Rejected non-local camera backing path".into());
            }

            let path_w = wide(path);
            let file = unsafe {
                CreateFileW(
                    path_w.as_ptr(),
                    GENERIC_READ,
                    FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                    null_mut(),
                    OPEN_EXISTING,
                    FILE_ATTRIBUTE_NORMAL | FILE_FLAG_OPEN_REPARSE_POINT,
                    0,
                )
            } as P;
            if file == INVALID_HANDLE {
                let err = unsafe { GetLastError() };
                return Err(format!("Open camera backing file failed (win32={err})"));
            }
            if unsafe { GetFileType(file) } != FILE_TYPE_DISK {
                unsafe { CloseHandle(file) };
                return Err("Camera backing handle is not a disk file".into());
            }
            let mut info = ByHandleFileInformation {
                file_attributes: 0,
                creation_time: [0; 2],
                last_access_time: [0; 2],
                last_write_time: [0; 2],
                volume_serial_number: 0,
                file_size_high: 0,
                file_size_low: 0,
                number_of_links: 0,
                file_index_high: 0,
                file_index_low: 0,
            };
            if unsafe { get_file_information_by_handle(file as isize, &mut info) } == 0
                || (info.file_attributes
                    & (FILE_ATTRIBUTE_REPARSE_POINT | FILE_ATTRIBUTE_DIRECTORY))
                    != 0
            {
                unsafe { CloseHandle(file) };
                return Err("Camera backing file failed safety validation".into());
            }
            let file_size = (u64::from(info.file_size_high) << 32) | u64::from(info.file_size_low);
            if file_size < std::mem::size_of::<VcamSharedHeader>() as u64 {
                unsafe { CloseHandle(file) };
                return Err("Camera backing file is smaller than header".into());
            }
            let mapping =
                unsafe { CreateFileMappingW(file, null_mut(), PAGE_READONLY, 0, 0, null()) };
            unsafe { CloseHandle(file) };
            if mapping.is_null() {
                return Err("CreateFileMappingW(readonly backing file) failed".into());
            }
            Self::map_readonly_section(mapping, Some(file_size))
        }

        fn map_readonly_section(mapping: P, max_file_size: Option<u64>) -> Result<Self, String> {
            let hdr_view = unsafe {
                MapViewOfFile(
                    mapping,
                    FILE_MAP_READ,
                    0,
                    0,
                    std::mem::size_of::<VcamSharedHeader>(),
                )
            };
            if hdr_view.is_null() {
                unsafe { CloseHandle(mapping) };
                return Err("MapViewOfFile header failed".into());
            }
            let hdr = unsafe { std::ptr::read(hdr_view as *const VcamSharedHeader) };
            unsafe { UnmapViewOfFile(hdr_view) };
            if hdr.magic != VCAM_MAGIC || hdr.version != VCAM_VERSION || hdr.slot_capacity == 0 {
                unsafe { CloseHandle(mapping) };
                return Err("Invalid Windows Virtual Camera shared header".into());
            }
            let total = (hdr.slot_capacity as usize)
                .checked_mul(2)
                .and_then(|n| n.checked_add(std::mem::size_of::<VcamSharedHeader>()))
                .ok_or_else(|| {
                    unsafe { CloseHandle(mapping) };
                    "Windows Virtual Camera shared header size overflow".to_owned()
                })?;
            if let Some(limit) = max_file_size {
                if (total as u64) > limit {
                    unsafe { CloseHandle(mapping) };
                    return Err("Camera backing file is smaller than declared ring".into());
                }
            }
            let view = unsafe { MapViewOfFile(mapping, FILE_MAP_READ, 0, 0, total) };
            if view.is_null() {
                unsafe { CloseHandle(mapping) };
                return Err("MapViewOfFile full buffer failed".into());
            }
            Ok(Self {
                mapping,
                view,
                slot_capacity: hdr.slot_capacity as usize,
            })
        }

        pub fn read_latest(&self) -> Option<(u32, u32, u64, Vec<u8>)> {
            self.read_latest_frame()
                .map(|(hdr, out)| (hdr.width, hdr.height, hdr.pts_ms, out))
        }

        pub fn read_latest_frame(&self) -> Option<(VcamSharedHeader, Vec<u8>)> {
            for _ in 0..8 {
                let hdr_ref = unsafe { &*(self.view as *const VcamSharedHeader) };
                let seq_atomic = unsafe { &*(std::ptr::addr_of!(hdr_ref.seq) as *const AtomicU64) };
                let s1 = seq_atomic.load(Ordering::Acquire);
                if s1 == 0 || (s1 & 1) == 1 {
                    continue;
                }
                let hdr = *hdr_ref;
                let slot = (hdr.active_slot as usize) & 1;
                let bytes = hdr.frame_bytes as usize;
                if bytes == 0
                    || bytes > self.slot_capacity
                    || hdr.width.checked_mul(4)? != hdr.stride
                    || hdr.stride.checked_mul(hdr.height)? != hdr.frame_bytes
                {
                    return None;
                }
                let off = std::mem::size_of::<VcamSharedHeader>() + slot * self.slot_capacity;
                let mut out = Vec::new();
                out.try_reserve_exact(bytes).ok()?;
                unsafe {
                    let src = (self.view as *const u8).add(off);
                    std::ptr::copy_nonoverlapping(src, out.as_mut_ptr(), bytes);
                    out.set_len(bytes);
                }
                std::sync::atomic::fence(Ordering::Acquire);
                let s2 = seq_atomic.load(Ordering::Acquire);
                if s1 == s2 {
                    return Some((hdr, out));
                }
            }
            None
        }
    }

    #[cfg(test)]
    pub(super) fn check_local_backing_path(path: &str) -> bool {
        is_valid_local_backing_path(path)
    }

    impl Drop for WindowsVirtualCameraReader {
        fn drop(&mut self) {
            if !self.view.is_null() {
                unsafe { UnmapViewOfFile(self.view) };
            }
            if !self.mapping.is_null() {
                unsafe { CloseHandle(self.mapping) };
            }
        }
    }
}

#[cfg(windows)]
pub use win_impl::{
    probe_windows_virtual_camera, WindowsVirtualCamera, WindowsVirtualCameraReader,
};

#[cfg(windows)]
pub(crate) use win_impl::provision_machine_staging_dir;

#[cfg(not(windows))]
pub fn probe_windows_virtual_camera() -> WindowsVirtualCameraCapabilities {
    WindowsVirtualCameraCapabilities {
        mf_virtual_camera_api_present: false,
        software_camera_supported: false,
        registered_source_clsid: None,
        registered_provider_dll: None,
        shared_mapping_name: VCAM_DEFAULT_MAPPING.to_owned(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn vcam_shared_header_layout_is_64_bytes() {
        assert_eq!(std::mem::size_of::<VcamSharedHeader>(), 64);
        assert_eq!(VCAM_MAGIC, u32::from_le_bytes(*b"DLVC"));
    }

    #[test]
    fn activation_retry_retries_after_first_failure_with_bounded_backoff() {
        use std::time::{Duration, Instant};

        let mut retry =
            ActivationRetry::new(Duration::from_millis(100), Duration::from_millis(400));
        let t0 = Instant::now();
        // First activation attempt happens immediately.
        assert!(retry.should_attempt(t0));
        retry.record_failure(t0);

        // Immediately after failure, retry waits for the cooldown interval.
        assert!(!retry.should_attempt(t0 + Duration::from_millis(50)));
        // Once the initial interval elapses, a failed first activation IS retried.
        assert!(retry.should_attempt(t0 + Duration::from_millis(100)));

        // Second failure backs off to 200ms, third to 400ms, fourth stays capped at 400ms.
        let t1 = t0 + Duration::from_millis(100);
        retry.record_failure(t1);
        assert!(!retry.should_attempt(t1 + Duration::from_millis(199)));
        assert!(retry.should_attempt(t1 + Duration::from_millis(200)));

        let t2 = t1 + Duration::from_millis(200);
        retry.record_failure(t2);
        assert_eq!(retry.current_interval(), Duration::from_millis(400));

        let t3 = t2 + Duration::from_millis(400);
        retry.record_failure(t3);
        assert_eq!(retry.current_interval(), Duration::from_millis(400));

        // Success clears failure history so any future reopen starts fresh.
        retry.record_success();
        assert!(retry.should_attempt(t3));
        assert_eq!(retry.current_interval(), Duration::ZERO);
    }

    #[cfg(windows)]
    #[test]
    fn windows_virtual_camera_ipc_publishes_and_reads_live_frames() {
        let caps = probe_windows_virtual_camera();
        eprintln!("[WIN VCAM PROBE] {:?}", caps);
        let name = format!("Local\\DiscLibVcamTest_{}", std::process::id());
        let mut producer = WindowsVirtualCamera::open_named(&name, 320, 180).unwrap();
        let reader = WindowsVirtualCameraReader::open_named(&name).unwrap();
        assert!(reader.read_latest().is_none(), "no frame published yet");

        let mut frame = vec![0u8; 320 * 180 * 4];
        assert!(producer.publish_bgra(320, 180, 0, 0, &frame).is_err());
        assert!(producer.publish_bgra(318, 180, 60, 0, &frame).is_err());
        assert!(reader.read_latest().is_none());
        for (i, px) in frame.chunks_exact_mut(4).enumerate() {
            px[0] = (i % 251) as u8;
            px[1] = 128;
            px[2] = 240;
            px[3] = 255;
        }
        producer.publish_bgra(320, 180, 60, 1_234, &frame).unwrap();
        let (w, h, pts, got) = reader
            .read_latest()
            .expect("reader must observe live frame");
        assert_eq!((w, h, pts), (320, 180, 1_234));
        assert_eq!(got, frame);
        assert!(producer.status_label().contains("Windows Virtual Camera"));
    }

    #[cfg(windows)]
    #[test]
    fn windows_virtual_camera_service_pipe_works_without_global_privilege() {
        assert!(VCAM_SERVICE_MAPPING.starts_with("\\\\.\\pipe\\"));
        let pipe = format!("\\\\.\\pipe\\DiscLibVcamServiceTest_{}", std::process::id());
        let mut producer = WindowsVirtualCamera::open_named(&pipe, 320, 180)
            .expect("ordinary desktop process must open cross-session service feed");

        // Second producer on the same pipe must fail cleanly as already in use.
        let dup = WindowsVirtualCamera::open_named(&pipe, 320, 180);
        assert!(
            dup.is_err(),
            "second producer must not acquire an in-use service pipe"
        );
        assert!(
            dup.err().unwrap().contains("already in use"),
            "duplicate producer must report feed already in use"
        );

        // Multiple readers (e.g. Frame Server probe + stream reader) must connect cleanly.
        let reader1 = WindowsVirtualCameraReader::open_named(&pipe).unwrap();
        let reader2 = WindowsVirtualCameraReader::open_named(&pipe).unwrap();
        assert!(reader1.read_latest().is_none());
        assert!(reader2.read_latest().is_none());

        let frame1 = vec![0x3Au8; 320 * 180 * 4];
        producer.publish_bgra(320, 180, 60, 100, &frame1).unwrap();
        assert_eq!(
            reader1.read_latest().unwrap(),
            (320, 180, 100, frame1.clone())
        );
        assert_eq!(reader2.read_latest().unwrap(), (320, 180, 100, frame1));

        let frame2 = vec![0xC5u8; 320 * 180 * 4];
        producer.publish_bgra(320, 180, 60, 200, &frame2).unwrap();
        assert_eq!(
            reader1.read_latest().unwrap(),
            (320, 180, 200, frame2.clone())
        );
        assert_eq!(reader2.read_latest().unwrap(), (320, 180, 200, frame2));

        // Dropping the producer closes the rendezvous pipe even while an old reader
        // keeps its mapping alive, and an immediate resize/reopen must succeed with
        // no STATUS_DELETE_PENDING collision.
        drop(producer);
        assert!(WindowsVirtualCameraReader::open_named(&pipe).is_err());

        let mut resized = WindowsVirtualCamera::open_named(&pipe, 160, 120)
            .expect("reopen after resize must succeed while old reader is still open");
        let reader3 = WindowsVirtualCameraReader::open_named(&pipe).unwrap();
        let frame3 = vec![0x77u8; 160 * 120 * 4];
        resized.publish_bgra(160, 120, 30, 300, &frame3).unwrap();
        assert_eq!(reader3.read_latest().unwrap(), (160, 120, 300, frame3));

        drop(reader1);
        drop(reader2);
        drop(reader3);
        drop(resized);
    }

    #[cfg(windows)]
    #[test]
    fn windows_virtual_camera_global_name_bridges_for_non_admin_process() {
        let name = format!("Global\\DiscLibVcamGlobalBridge_{}", std::process::id());
        let mut producer = WindowsVirtualCamera::open_named(&name, 128, 96)
            .expect("Global\\ feed name must bridge cleanly without SeCreateGlobalPrivilege");
        let reader = WindowsVirtualCameraReader::open_named(&name)
            .expect("reader must open bridged Global\\ feed");
        let frame = vec![0x99u8; 128 * 96 * 4];
        producer.publish_bgra(128, 96, 30, 42, &frame).unwrap();
        assert_eq!(reader.read_latest().unwrap(), (128, 96, 42, frame));
    }

    #[cfg(windows)]
    #[test]
    fn windows_virtual_camera_rejects_non_local_backing_paths() {
        assert!(win_impl::check_local_backing_path(
            "C:\\ProgramData\\DiscLibrary\\ProgramCamera\\disc_vcam_1.shm"
        ));
        assert!(win_impl::check_local_backing_path(
            "\\\\?\\C:\\Users\\demo\\AppData\\Local\\Temp\\disc_vcam_1.shm"
        ));
        assert!(!win_impl::check_local_backing_path(
            "\\\\attacker\\share\\feed.shm"
        ));
        assert!(!win_impl::check_local_backing_path("\\\\.\\pipe\\other"));
        assert!(!win_impl::check_local_backing_path("relative\\feed.shm"));
        assert!(!win_impl::check_local_backing_path(
            "C:\\temp\\bad\npath.shm"
        ));
    }
}
