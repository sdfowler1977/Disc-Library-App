//! Thin safe wrappers for OS filesystem, network share, shell-open, and process-group calls.

use std::path::Path;
#[cfg(windows)]
use std::path::PathBuf;

/// Atomically publish part to end without replacing an existing file.
#[cfg(windows)]
pub fn publish_no_replace(part: &Path, end: &Path) -> Result<(), String> {
    use std::os::windows::ffi::OsStrExt;
    #[link(name = "kernel32")]
    extern "system" {
        fn MoveFileW(a: *const u16, b: *const u16) -> i32;
    }
    let w = |p: &Path| p.as_os_str().encode_wide().chain([0]).collect::<Vec<_>>();
    let a = w(part);
    let b = w(end);
    // SAFETY: a and b are NUL-terminated UTF-16 buffers valid for the duration of MoveFileW.
    if unsafe { MoveFileW(a.as_ptr(), b.as_ptr()) } == 0 {
        return Err(std::io::Error::last_os_error().to_string());
    }
    Ok(())
}

/// Atomically publish part to end without replacing an existing file (Linux).
#[cfg(target_os = "linux")]
pub fn rename_noreplace(part: &Path, end: &Path) -> Result<bool, String> {
    use std::{ffi::CString, os::unix::ffi::OsStrExt};
    extern "C" {
        fn renameat2(d1: i32, a: *const std::ffi::c_char, d2: i32, b: *const std::ffi::c_char, flags: u32) -> i32;
    }
    let a = CString::new(part.as_os_str().as_bytes()).map_err(|e| e.to_string())?;
    let b = CString::new(end.as_os_str().as_bytes()).map_err(|e| e.to_string())?;
    // SAFETY: a and b are valid NUL-terminated C strings; AT_FDCWD (-100) and RENAME_NOREPLACE (1) are valid constants.
    if unsafe { renameat2(-100, a.as_ptr(), -100, b.as_ptr(), 1) } == 0 {
        return Ok(true);
    }
    let err = std::io::Error::last_os_error();
    if matches!(err.raw_os_error(), Some(22 | 38 | 95)) {
        return Ok(false);
    }
    Err(err.to_string())
}

/// Query free bytes available to the caller on the volume containing path.
#[cfg(windows)]
pub fn available_disk_bytes(path: &Path) -> Option<u64> {
    use std::os::windows::ffi::OsStrExt;
    #[link(name = "kernel32")]
    extern "system" {
        fn GetDiskFreeSpaceExW(p: *const u16, a: *mut u64, t: usize, f: usize) -> i32;
    }
    let w = path
        .as_os_str()
        .encode_wide()
        .chain([0])
        .collect::<Vec<_>>();
    let mut avail = 0u64;
    // SAFETY: w is a NUL-terminated UTF-16 path and avail is a valid writable u64 out-pointer.
    if unsafe { GetDiskFreeSpaceExW(w.as_ptr(), &mut avail, 0, 0) } != 0 {
        Some(avail)
    } else {
        None
    }
}

/// Query free bytes available to unprivileged users on the filesystem containing path (Linux).
#[cfg(target_os = "linux")]
pub fn available_disk_bytes(path: &Path) -> Result<u64, String> {
    use std::{ffi::CString, os::unix::ffi::OsStrExt};
    #[repr(C)]
    struct Stats {
        size: u64,
        frag: u64,
        blocks: u64,
        free: u64,
        avail: u64,
        rest: [u64; 24],
    }
    extern "C" {
        fn statvfs(p: *const std::ffi::c_char, b: *mut Stats) -> i32;
    }
    let path_c = CString::new(path.as_os_str().as_bytes()).map_err(|e| e.to_string())?;
    // SAFETY: Stats is a plain-old-data C struct whose all-zero bit pattern is valid.
    let mut stats: Stats = unsafe { std::mem::zeroed() };
    // SAFETY: path_c is a valid NUL-terminated C string and stats is a writable statvfs buffer.
    if unsafe { statvfs(path_c.as_ptr(), &mut stats) } != 0 {
        return Err(std::io::Error::last_os_error().to_string());
    }
    Ok(stats.avail.saturating_mul(stats.frag))
}

/// Resolve a Windows mapped drive letter (e.g. b'M') to its UNC share root.
#[cfg(windows)]
pub fn mapped_network_share(letter: u8) -> Option<PathBuf> {
    use std::os::windows::ffi::OsStringExt;
    let name = [letter as u16, b':' as u16, 0];
    let mut buf = vec![0u16; 32768];
    let mut size = buf.len() as u32;
    #[link(name = "mpr")]
    extern "system" {
        fn WNetGetConnectionW(local: *const u16, remote: *mut u16, len: *mut u32) -> u32;
    }
    // SAFETY: name is NUL-terminated UTF-16, buf has capacity size u16 elements, and size is a valid in/out pointer.
    if unsafe { WNetGetConnectionW(name.as_ptr(), buf.as_mut_ptr(), &mut size) } != 0 {
        return None;
    }
    let len = buf.iter().position(|v| *v == 0)?;
    Some(PathBuf::from(std::ffi::OsString::from_wide(&buf[..len])))
}

/// Open a folder in Windows Explorer via ShellExecuteW.
#[cfg(windows)]
pub fn shell_open_folder(hwnd: isize, path: &Path) -> Result<(), String> {
    use std::os::windows::ffi::OsStrExt;
    #[link(name = "shell32")]
    extern "system" {
        fn ShellExecuteW(
            w: isize,
            op: isize,
            file: *const u16,
            p: isize,
            dir: isize,
            how: i32,
        ) -> isize;
    }
    let w: Vec<u16> = path.as_os_str().encode_wide().chain([0]).collect();
    // SAFETY: w is a NUL-terminated UTF-16 path; null verb/params/dir and SW_SHOWNORMAL (1) are valid.
    if unsafe { ShellExecuteW(hwnd, 0, w.as_ptr(), 0, 0, 1) } <= 32 {
        return Err("Cannot open folder".into());
    }
    Ok(())
}

/// Open a folder on Linux natively via the Freedesktop D-Bus
/// `org.freedesktop.FileManager1.ShowFolders` protocol over the session Unix
/// socket, without spawning any external desktop utility (`xdg-open`).
#[cfg(target_os = "linux")]
pub fn shell_open_folder(path: &Path) -> Result<(), String> {
    use std::io::{Read, Write};
    use std::os::unix::ffi::OsStrExt;
    use std::os::unix::net::UnixStream;
    use std::time::Duration;

    fn percent_encode_file_uri(path: &Path) -> String {
        let mut out = String::from("file://");
        for &b in path.as_os_str().as_bytes() {
            if b.is_ascii_alphanumeric() || matches!(b, b'/' | b'-' | b'_' | b'.' | b'~') {
                out.push(b as char);
            } else {
                out.push_str(&format!("%{b:02X}"));
            }
        }
        out
    }

    fn pad_to(buf: &mut Vec<u8>, align: usize) {
        while buf.len() % align != 0 {
            buf.push(0);
        }
    }

    fn push_dbus_string(buf: &mut Vec<u8>, s: &str) {
        pad_to(buf, 4);
        buf.extend_from_slice(&(s.len() as u32).to_le_bytes());
        buf.extend_from_slice(s.as_bytes());
        buf.push(0);
    }

    fn push_header_field(fields: &mut Vec<u8>, code: u8, sig: &str, value: &str) {
        pad_to(fields, 8);
        fields.push(code);
        fields.push(sig.len() as u8);
        fields.extend_from_slice(sig.as_bytes());
        fields.push(0);
        if sig == "g" {
            fields.push(value.len() as u8);
            fields.extend_from_slice(value.as_bytes());
            fields.push(0);
        } else {
            push_dbus_string(fields, value);
        }
    }

    fn build_method_call(
        serial: u32,
        dest: &str,
        obj_path: &str,
        iface: &str,
        member: &str,
        sig: Option<&str>,
        body: &[u8],
    ) -> Vec<u8> {
        let mut fields = Vec::new();
        push_header_field(&mut fields, 1, "o", obj_path);
        push_header_field(&mut fields, 2, "s", iface);
        push_header_field(&mut fields, 3, "s", member);
        push_header_field(&mut fields, 6, "s", dest);
        if let Some(s) = sig {
            push_header_field(&mut fields, 8, "g", s);
        }
        let mut msg = Vec::with_capacity(64 + fields.len() + body.len());
        msg.push(b'l'); // little-endian
        msg.push(1); // METHOD_CALL
        msg.push(0); // flags
        msg.push(1); // protocol version 1
        msg.extend_from_slice(&(body.len() as u32).to_le_bytes());
        msg.extend_from_slice(&serial.to_le_bytes());
        msg.extend_from_slice(&(fields.len() as u32).to_le_bytes());
        msg.extend_from_slice(&fields);
        pad_to(&mut msg, 8);
        msg.extend_from_slice(body);
        msg
    }

    let addr = std::env::var("DBUS_SESSION_BUS_ADDRESS")
        .ok()
        .or_else(|| {
            std::env::var("XDG_RUNTIME_DIR")
                .ok()
                .map(|dir| format!("unix:path={dir}/bus"))
        })
        .ok_or_else(|| "Cannot open folder: no Linux desktop session bus is available".to_owned())?;
    let sock_path = addr
        .split(';')
        .find_map(|entry| {
            let rest = entry.strip_prefix("unix:")?;
            rest.split(',').find_map(|kv| kv.strip_prefix("path="))
        })
        .ok_or_else(|| "Cannot open folder: unsupported session bus address".to_owned())?;

    let mut stream = UnixStream::connect(sock_path)
        .map_err(|e| format!("Cannot reach desktop file manager session bus: {e}"))?;
    let _ = stream.set_read_timeout(Some(Duration::from_secs(2)));
    let _ = stream.set_write_timeout(Some(Duration::from_secs(2)));

    // D-Bus SASL EXTERNAL authentication with current effective UID.
    extern "C" {
        fn geteuid() -> u32;
    }
    // SAFETY: geteuid(2) takes no arguments and always succeeds.
    let uid_str = unsafe { geteuid() }.to_string();
    let uid_hex: String = uid_str.bytes().map(|b| format!("{b:02x}")).collect();
    let auth = format!("\0AUTH EXTERNAL {uid_hex}\r\n");
    stream
        .write_all(auth.as_bytes())
        .map_err(|e| format!("D-Bus auth write failed: {e}"))?;
    let mut reply = [0u8; 256];
    let n = stream
        .read(&mut reply)
        .map_err(|e| format!("D-Bus auth read failed: {e}"))?;
    if !reply[..n].starts_with(b"OK ") {
        return Err("Desktop session bus rejected authentication".into());
    }
    stream
        .write_all(b"BEGIN\r\n")
        .map_err(|e| format!("D-Bus BEGIN failed: {e}"))?;

    // 1. org.freedesktop.DBus.Hello
    let hello = build_method_call(
        1,
        "org.freedesktop.DBus",
        "/org/freedesktop/DBus",
        "org.freedesktop.DBus",
        "Hello",
        None,
        &[],
    );
    stream
        .write_all(&hello)
        .map_err(|e| format!("D-Bus Hello failed: {e}"))?;
    let _ = stream.read(&mut reply);

    // 2. org.freedesktop.FileManager1.ShowFolders(as uris, s startup_id)
    let uri = percent_encode_file_uri(path);
    let mut arr = Vec::new();
    push_dbus_string(&mut arr, &uri);
    let mut body = Vec::new();
    body.extend_from_slice(&(arr.len() as u32).to_le_bytes());
    body.extend_from_slice(&arr);
    push_dbus_string(&mut body, "");
    let show = build_method_call(
        2,
        "org.freedesktop.FileManager1",
        "/org/freedesktop/FileManager1",
        "org.freedesktop.FileManager1",
        "ShowFolders",
        Some("ass"),
        &body,
    );
    stream
        .write_all(&show)
        .map_err(|e| format!("D-Bus ShowFolders failed: {e}"))?;
    let _ = stream.flush();
    Ok(())
}

/// Send SIGKILL to a Unix process group (-pgid).
#[cfg(unix)]
pub fn kill_process_group(pgid: u32) {
    extern "C" {
        fn kill(pid: i32, signal: i32) -> i32;
    }
    // SAFETY: POSIX kill(2) with a negative pid targets that process group; return value is intentionally ignored on teardown.
    unsafe {
        kill(-(pgid as i32), 9);
    }
}

static SHUTDOWN_REQUESTED: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);

/// Whether the process has received a termination signal (SIGINT/SIGTERM or Windows console ctrl event).
pub fn shutdown_requested() -> bool {
    SHUTDOWN_REQUESTED.load(std::sync::atomic::Ordering::SeqCst)
}

#[cfg(unix)]
extern "C" fn handle_unix_shutdown_signal(_sig: i32) {
    SHUTDOWN_REQUESTED.store(true, std::sync::atomic::Ordering::SeqCst);
}

/// Install a process-wide async-signal-safe termination handler for SIGINT and SIGTERM
/// so long-running modes (`--serve`, GUI) can run clean exit hooks (such as saving
/// projector layouts) before terminating.
#[cfg(unix)]
pub fn install_shutdown_handler() {
    use std::sync::Once;
    static INSTALLED: Once = Once::new();
    INSTALLED.call_once(|| {
        extern "C" {
            fn signal(sig: i32, handler: extern "C" fn(i32)) -> usize;
        }
        const SIGINT: i32 = 2;
        const SIGTERM: i32 = 15;
        // SAFETY: handle_unix_shutdown_signal only executes an async-signal-safe atomic store.
        unsafe {
            signal(SIGINT, handle_unix_shutdown_signal);
            signal(SIGTERM, handle_unix_shutdown_signal);
        }
    });
}

#[cfg(windows)]
unsafe extern "system" fn handle_win_ctrl_event(_ctrl_type: u32) -> i32 {
    SHUTDOWN_REQUESTED.store(true, std::sync::atomic::Ordering::SeqCst);
    1
}

/// Install a Windows console control handler for CTRL_C / CTRL_CLOSE / CTRL_SHUTDOWN.
#[cfg(windows)]
pub fn install_shutdown_handler() {
    use std::sync::Once;
    static INSTALLED: Once = Once::new();
    INSTALLED.call_once(|| {
        #[link(name = "kernel32")]
        extern "system" {
            fn SetConsoleCtrlHandler(
                handler: unsafe extern "system" fn(u32) -> i32,
                add: i32,
            ) -> i32;
        }
        // SAFETY: handle_win_ctrl_event only sets an atomic boolean and returns TRUE (1).
        unsafe {
            SetConsoleCtrlHandler(handle_win_ctrl_event, 1);
        }
    });
}

#[cfg(not(any(unix, windows)))]
pub fn install_shutdown_handler() {}

/// Return `(total_physical_bytes, available_physical_bytes)` on Windows via GlobalMemoryStatusEx.
#[cfg(windows)]
pub fn system_memory_bytes() -> Option<(u64, u64)> {
    #[repr(C)]
    #[derive(Default)]
    struct MemoryStatusEx {
        length: u32,
        memory_load: u32,
        total_phys: u64,
        avail_phys: u64,
        total_pagefile: u64,
        avail_pagefile: u64,
        total_virtual: u64,
        avail_virtual: u64,
        avail_extended: u64,
    }
    #[link(name = "kernel32")]
    extern "system" {
        fn GlobalMemoryStatusEx(status: *mut MemoryStatusEx) -> i32;
    }
    let mut status = MemoryStatusEx {
        length: std::mem::size_of::<MemoryStatusEx>() as u32,
        ..Default::default()
    };
    // SAFETY: status is a valid writable MemoryStatusEx with length initialized to size_of::<MemoryStatusEx>().
    let ok = unsafe { GlobalMemoryStatusEx(&mut status) };
    if ok == 0 {
        return None;
    }
    Some((status.total_phys, status.avail_phys))
}

#[cfg(not(windows))]
pub fn system_memory_bytes() -> Option<(u64, u64)> {
    None
}

/// Bind a spawned worker child PID to a process-owned Windows Job Object with
/// `JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE` so closing, restarting, or crashing the
/// parent app automatically terminates every child worker with zero orphans.
#[cfg(windows)]
pub fn bind_child_to_parent_job(pid: u32) {
    use core::ffi::c_void;
    use core::ptr::{null, null_mut};
    use std::sync::OnceLock;

    #[repr(C)]
    #[derive(Default)]
    struct BasicLimitInfo {
        per_process_user_time: i64,
        per_job_user_time: i64,
        limit_flags: u32,
        min_working_set: usize,
        max_working_set: usize,
        active_process_limit: u32,
        affinity: usize,
        priority_class: u32,
        scheduling_class: u32,
    }
    #[repr(C)]
    #[derive(Default)]
    struct IoCounters {
        read_ops: u64,
        write_ops: u64,
        other_ops: u64,
        read_bytes: u64,
        write_bytes: u64,
        other_bytes: u64,
    }
    #[repr(C)]
    #[derive(Default)]
    struct ExtendedLimitInfo {
        basic: BasicLimitInfo,
        io: IoCounters,
        process_memory_limit: usize,
        job_memory_limit: usize,
        peak_process_memory_used: usize,
        peak_job_memory_used: usize,
    }
    #[cfg(target_pointer_width = "64")]
    const _: () = assert!(core::mem::size_of::<ExtendedLimitInfo>() == 144);

    #[link(name = "kernel32")]
    extern "system" {
        fn CreateJobObjectW(attrs: *mut c_void, name: *const u16) -> *mut c_void;
        fn SetInformationJobObject(
            job: *mut c_void,
            class: u32,
            info: *const c_void,
            len: u32,
        ) -> i32;
        fn OpenProcess(access: u32, inherit: i32, pid: u32) -> *mut c_void;
        fn AssignProcessToJobObject(job: *mut c_void, process: *mut c_void) -> i32;
        fn CloseHandle(handle: *mut c_void) -> i32;
    }

    static JOB_HANDLE: OnceLock<usize> = OnceLock::new();
    let job = *JOB_HANDLE.get_or_init(|| {
        // SAFETY: CreateJobObjectW creates an unnamed kernel job object owned
        // for the lifetime of this process; closing the process automatically
        // closes this handle and kills all assigned children.
        let h = unsafe { CreateJobObjectW(null_mut(), null()) };
        if h.is_null() {
            return 0;
        }
        let mut info = ExtendedLimitInfo::default();
        info.basic.limit_flags = 0x2000; // JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
        // SAFETY: JobObjectExtendedLimitInformation (9) matches ExtendedLimitInfo.
        let ok = unsafe {
            SetInformationJobObject(
                h,
                9,
                (&info as *const ExtendedLimitInfo).cast(),
                core::mem::size_of::<ExtendedLimitInfo>() as u32,
            )
        };
        if ok == 0 {
            unsafe {
                CloseHandle(h);
            }
            return 0;
        }
        h as usize
    });
    if job == 0 {
        return;
    }
    // PROCESS_TERMINATE (0x0001) | PROCESS_SET_QUOTA (0x0100)
    let proc_handle = unsafe { OpenProcess(0x0101, 0, pid) };
    if !proc_handle.is_null() {
        unsafe {
            let _ = AssignProcessToJobObject(job as *mut c_void, proc_handle);
            CloseHandle(proc_handle);
        }
    }
}

#[cfg(not(windows))]
pub fn bind_child_to_parent_job(_pid: u32) {}

/// Terminate a stale worker PID recorded in a job lockfile ONLY if that PID is
/// still running the same executable image as the current process (preventing
/// PID-reuse collateral kills while eliminating orphan worker collisions).
#[cfg(windows)]
pub fn terminate_stale_worker_pid(pid: u32) {
    use core::ffi::c_void;
    use std::ffi::OsString;
    use std::os::windows::ffi::OsStringExt;

    if pid == 0 || pid == std::process::id() {
        return;
    }
    let Some(my_name) = std::env::current_exe()
        .ok()
        .and_then(|p| p.file_name().map(|n| n.to_os_string()))
    else {
        return;
    };
    #[link(name = "kernel32")]
    extern "system" {
        fn OpenProcess(access: u32, inherit: i32, pid: u32) -> *mut c_void;
        fn QueryFullProcessImageNameW(
            process: *mut c_void,
            flags: u32,
            name: *mut u16,
            size: *mut u32,
        ) -> i32;
        fn TerminateProcess(process: *mut c_void, exit_code: u32) -> i32;
        fn WaitForSingleObject(handle: *mut c_void, millis: u32) -> u32;
        fn CloseHandle(handle: *mut c_void) -> i32;
    }
    // PROCESS_TERMINATE (0x0001) | SYNCHRONIZE (0x0010_0000) | PROCESS_QUERY_LIMITED_INFORMATION (0x1000)
    let handle = unsafe { OpenProcess(0x0010_1001, 0, pid) };
    if handle.is_null() {
        return;
    }
    let mut buf = vec![0u16; 1024];
    let mut len = buf.len() as u32;
    let queried = unsafe { QueryFullProcessImageNameW(handle, 0, buf.as_mut_ptr(), &mut len) };
    if queried != 0 && (len as usize) <= buf.len() {
        let image = PathBuf::from(OsString::from_wide(&buf[..len as usize]));
        let same_exe = image
            .file_name()
            .is_some_and(|n| n.eq_ignore_ascii_case(&my_name));
        if same_exe {
            unsafe {
                let _ = TerminateProcess(handle, 1);
                let _ = WaitForSingleObject(handle, 5_000);
            }
        }
    }
    unsafe {
        CloseHandle(handle);
    }
}

#[cfg(not(windows))]
pub fn terminate_stale_worker_pid(_pid: u32) {}
