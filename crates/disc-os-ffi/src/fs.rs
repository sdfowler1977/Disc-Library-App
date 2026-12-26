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

/// Open a folder in the user's file manager on Linux using the native
/// Freedesktop Session D-Bus Unix domain socket (`org.freedesktop.FileManager1.ShowFolders`),
/// without spawning any external helper program (`xdg-open`).
#[cfg(target_os = "linux")]
pub fn shell_open_folder_linux(path: &Path) -> Result<(), String> {
    use std::io::{Read, Write};
    use std::os::unix::net::UnixStream;
    use std::time::Duration;

    let canonical = path
        .canonicalize()
        .map_err(|e| format!("Cannot resolve folder {}: {e}", path.display()))?;
    let uri = format!("file://{}", percent_encode_file_uri(&canonical));
    let bus_path = resolve_dbus_session_socket()?;
    let mut stream = UnixStream::connect(&bus_path)
        .map_err(|e| format!("Cannot connect to session D-Bus at {}: {e}", bus_path.display()))?;
    let _ = stream.set_read_timeout(Some(Duration::from_secs(3)));
    let _ = stream.set_write_timeout(Some(Duration::from_secs(3)));

    // 1. SASL EXTERNAL authentication using effective UID.
    extern "C" {
        fn geteuid() -> u32;
    }
    // SAFETY: geteuid() has no preconditions and returns the caller's UID.
    let uid_str = unsafe { geteuid() }.to_string();
    let uid_hex: String = uid_str.bytes().map(|b| format!("{b:02x}")).collect();
    let auth = format!("\0AUTH EXTERNAL {uid_hex}\r\n");
    stream
        .write_all(auth.as_bytes())
        .map_err(|e| format!("D-Bus auth write failed: {e}"))?;
    let mut line = Vec::new();
    let mut byte = [0u8; 1];
    while line.len() < 256 {
        stream
            .read_exact(&mut byte)
            .map_err(|e| format!("D-Bus auth read failed: {e}"))?;
        line.push(byte[0]);
        if line.ends_with(b"\r\n") {
            break;
        }
    }
    if !line.starts_with(b"OK ") {
        return Err("Session D-Bus authentication was declined".into());
    }
    stream
        .write_all(b"BEGIN\r\n")
        .map_err(|e| format!("D-Bus BEGIN failed: {e}"))?;

    // 2. Call org.freedesktop.DBus.Hello (serial 1).
    let hello = build_dbus_method_call(
        1,
        "/org/freedesktop/DBus",
        "org.freedesktop.DBus",
        "Hello",
        "org.freedesktop.DBus",
        "",
        &[],
    );
    stream
        .write_all(&hello)
        .map_err(|e| format!("D-Bus Hello failed: {e}"))?;
    let _ = read_dbus_message(&mut stream);

    // 3. Call org.freedesktop.FileManager1.ShowFolders([uri], "") (serial 2).
    let mut body = Vec::new();
    let mut arr = Vec::new();
    push_dbus_string(&mut arr, &uri);
    body.extend_from_slice(&(arr.len() as u32).to_le_bytes());
    body.extend_from_slice(&arr);
    push_dbus_string(&mut body, "");
    let show = build_dbus_method_call(
        2,
        "/org/freedesktop/FileManager1",
        "org.freedesktop.FileManager1",
        "ShowFolders",
        "org.freedesktop.FileManager1",
        "ass",
        &body,
    );
    stream
        .write_all(&show)
        .map_err(|e| format!("D-Bus ShowFolders write failed: {e}"))?;
    let reply_type = read_dbus_message(&mut stream)?;
    if reply_type == 3 {
        return Err("Desktop file manager service did not accept ShowFolders".into());
    }
    Ok(())
}

#[cfg(target_os = "linux")]
fn resolve_dbus_session_socket() -> Result<std::path::PathBuf, String> {
    if let Ok(addr) = std::env::var("DBUS_SESSION_BUS_ADDRESS") {
        for part in addr.split(';') {
            if let Some(rest) = part.strip_prefix("unix:") {
                for kv in rest.split(',') {
                    if let Some(p) = kv.strip_prefix("path=") {
                        let candidate = std::path::PathBuf::from(p);
                        if candidate.exists() {
                            return Ok(candidate);
                        }
                    }
                }
            }
        }
    }
    if let Ok(runtime) = std::env::var("XDG_RUNTIME_DIR") {
        let candidate = std::path::PathBuf::from(runtime).join("bus");
        if candidate.exists() {
            return Ok(candidate);
        }
    }
    extern "C" {
        fn geteuid() -> u32;
    }
    // SAFETY: geteuid() has no preconditions.
    let uid = unsafe { geteuid() };
    let fallback = std::path::PathBuf::from(format!("/run/user/{uid}/bus"));
    if fallback.exists() {
        Ok(fallback)
    } else {
        Err("No active Linux session D-Bus socket is available to open folders".into())
    }
}

#[cfg(target_os = "linux")]
fn percent_encode_file_uri(path: &Path) -> String {
    use std::os::unix::ffi::OsStrExt;
    let mut out = String::new();
    for &b in path.as_os_str().as_bytes() {
        if b.is_ascii_alphanumeric() || matches!(b, b'/' | b'-' | b'_' | b'.' | b'~') {
            out.push(b as char);
        } else {
            out.push_str(&format!("%{b:02X}"));
        }
    }
    out
}

#[cfg(target_os = "linux")]
fn pad_to(buf: &mut Vec<u8>, align: usize) {
    while buf.len() % align != 0 {
        buf.push(0);
    }
}

#[cfg(target_os = "linux")]
fn push_dbus_string(buf: &mut Vec<u8>, s: &str) {
    pad_to(buf, 4);
    buf.extend_from_slice(&(s.len() as u32).to_le_bytes());
    buf.extend_from_slice(s.as_bytes());
    buf.push(0);
}

#[cfg(target_os = "linux")]
fn push_dbus_header_field(fields: &mut Vec<u8>, code: u8, sig: u8, value: &str) {
    pad_to(fields, 8);
    fields.push(code);
    fields.push(1); // signature length
    fields.push(sig);
    fields.push(0);
    if sig == b'g' {
        fields.push(value.len() as u8);
        fields.extend_from_slice(value.as_bytes());
        fields.push(0);
    } else {
        push_dbus_string(fields, value);
    }
}

#[cfg(target_os = "linux")]
fn build_dbus_method_call(
    serial: u32,
    path: &str,
    interface: &str,
    member: &str,
    destination: &str,
    signature: &str,
    body: &[u8],
) -> Vec<u8> {
    let mut fields = Vec::new();
    push_dbus_header_field(&mut fields, 1, b'o', path);
    push_dbus_header_field(&mut fields, 2, b's', interface);
    push_dbus_header_field(&mut fields, 3, b's', member);
    push_dbus_header_field(&mut fields, 6, b's', destination);
    if !signature.is_empty() {
        push_dbus_header_field(&mut fields, 8, b'g', signature);
    }
    let mut msg = Vec::with_capacity(16 + fields.len() + 8 + body.len());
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

#[cfg(target_os = "linux")]
fn read_dbus_message(stream: &mut std::os::unix::net::UnixStream) -> Result<u8, String> {
    use std::io::Read;
    let mut hdr = [0u8; 16];
    stream
        .read_exact(&mut hdr)
        .map_err(|e| format!("D-Bus reply header failed: {e}"))?;
    let msg_type = hdr[1];
    let body_len = u32::from_le_bytes([hdr[4], hdr[5], hdr[6], hdr[7]]) as usize;
    let fields_len = u32::from_le_bytes([hdr[12], hdr[13], hdr[14], hdr[15]]) as usize;
    let padded_fields = (fields_len + 7) & !7;
    let total = padded_fields.saturating_add(body_len).min(1024 * 1024);
    let mut discard = vec![0u8; total];
    stream
        .read_exact(&mut discard)
        .map_err(|e| format!("D-Bus reply body failed: {e}"))?;
    Ok(msg_type)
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

/// Terminate a child process and all of its descendants natively using the
/// Win32 Toolhelp snapshot and `TerminateProcess` APIs, without spawning
/// external `taskkill.exe`.
#[cfg(windows)]
pub fn terminate_process_tree(root_pid: u32) {
    use core::ffi::c_void;

    if root_pid == 0 || root_pid == std::process::id() {
        return;
    }

    #[repr(C)]
    struct ProcessEntry32W {
        dw_size: u32,
        cnt_usage: u32,
        th32_process_id: u32,
        th32_default_heap_id: usize,
        th32_module_id: u32,
        cnt_threads: u32,
        th32_parent_process_id: u32,
        pc_pri_class_base: i32,
        dw_flags: u32,
        sz_exe_file: [u16; 260],
    }

    #[link(name = "kernel32")]
    extern "system" {
        fn CreateToolhelp32Snapshot(flags: u32, pid: u32) -> *mut c_void;
        fn Process32FirstW(snapshot: *mut c_void, entry: *mut ProcessEntry32W) -> i32;
        fn Process32NextW(snapshot: *mut c_void, entry: *mut ProcessEntry32W) -> i32;
        fn OpenProcess(access: u32, inherit: i32, pid: u32) -> *mut c_void;
        fn TerminateProcess(process: *mut c_void, exit_code: u32) -> i32;
        fn CloseHandle(handle: *mut c_void) -> i32;
    }

    const TH32CS_SNAPPROCESS: u32 = 0x0000_0002;
    const INVALID_HANDLE_VALUE: isize = -1;
    const PROCESS_TERMINATE: u32 = 0x0001;

    let mut pairs: Vec<(u32, u32)> = Vec::new();
    // SAFETY: CreateToolhelp32Snapshot takes bitflag + 0 and returns a valid handle or INVALID_HANDLE_VALUE.
    let snap = unsafe { CreateToolhelp32Snapshot(TH32CS_SNAPPROCESS, 0) };
    if !snap.is_null() && (snap as isize) != INVALID_HANDLE_VALUE {
        // SAFETY: ProcessEntry32W is POD and dw_size is set to its exact byte size.
        let mut entry: ProcessEntry32W = unsafe { core::mem::zeroed() };
        entry.dw_size = core::mem::size_of::<ProcessEntry32W>() as u32;
        if unsafe { Process32FirstW(snap, &mut entry) } != 0 {
            loop {
                pairs.push((entry.th32_process_id, entry.th32_parent_process_id));
                if unsafe { Process32NextW(snap, &mut entry) } == 0 {
                    break;
                }
            }
        }
        unsafe {
            CloseHandle(snap);
        }
    }

    // BFS from root_pid to discover all descendants, then terminate bottom-up.
    let mut tree = vec![root_pid];
    let mut cursor = 0usize;
    let self_pid = std::process::id();
    while cursor < tree.len() {
        let parent = tree[cursor];
        cursor += 1;
        for &(pid, ppid) in &pairs {
            if ppid == parent && pid != 0 && pid != self_pid && !tree.contains(&pid) {
                tree.push(pid);
            }
        }
    }

    for &pid in tree.iter().rev() {
        // SAFETY: OpenProcess/TerminateProcess/CloseHandle are standard Win32 calls.
        let h = unsafe { OpenProcess(PROCESS_TERMINATE, 0, pid) };
        if !h.is_null() {
            unsafe {
                let _ = TerminateProcess(h, 1);
                CloseHandle(h);
            }
        }
    }
}

#[cfg(not(windows))]
pub fn terminate_process_tree(root_pid: u32) {
    #[cfg(unix)]
    kill_process_group(root_pid);
    #[cfg(not(unix))]
    let _ = root_pid;
}
