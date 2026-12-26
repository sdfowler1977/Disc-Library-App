//! Thin safe wrappers for OS filesystem, network share, shell-open, and process-group calls.

use std::path::Path;
#[cfg(any(windows, target_os = "linux"))]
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

/// Open a folder in the desktop environment's default file manager (Linux).
///
/// The XDG MIME defaults chain is resolved natively — `mimeapps.list` in the
/// config directories, then `mimeinfo.cache` in the data directories — and the
/// winning `.desktop` file's `Exec=` line is parsed and spawned directly, so
/// no helper program is invoked at runtime.
#[cfg(target_os = "linux")]
pub fn shell_open_folder(_hwnd: isize, path: &Path) -> Result<(), String> {
    let program = xdg_folder_handler().ok_or("Cannot open folder")?;
    let mut child = std::process::Command::new(&program)
        .arg(path)
        .spawn()
        .map_err(|e| format!("Cannot open folder: {e}"))?;
    std::thread::spawn(move || {
        let _ = child.wait();
    });
    Ok(())
}

/// Eject an optical drive's tray by ioctl (Linux). `CDROMEJECT` is
/// `_IO(0x53, 9)` = `0x5309` on every Linux architecture this product targets.
#[cfg(target_os = "linux")]
pub fn eject_tray(dev: &Path) -> Result<(), String> {
    use std::os::unix::{fs::OpenOptionsExt, io::AsRawFd};

    extern "C" {
        fn ioctl(fd: std::ffi::c_int, request: std::ffi::c_ulong, ...) -> std::ffi::c_int;
    }

    let file = std::fs::OpenOptions::new()
        .read(true)
        // O_NONBLOCK (0o2000): an empty or unready drive must not block the open.
        .custom_flags(0o2000)
        .open(dev)
        .map_err(|e| e.to_string())?;
    // SAFETY: file owns a valid device descriptor; CDROMEJECT (0x5309) takes no argument.
    if unsafe { ioctl(file.as_raw_fd(), 0x5309) } != 0 {
        return Err(std::io::Error::last_os_error().to_string());
    }
    Ok(())
}

/// `$XDG_CONFIG_HOME` (default `~/.config`) followed by each `$XDG_CONFIG_DIRS` entry.
#[cfg(target_os = "linux")]
fn xdg_config_dirs() -> Vec<PathBuf> {
    let mut dirs: Vec<PathBuf> = Vec::new();
    if let Some(dir) = std::env::var_os("XDG_CONFIG_HOME") {
        dirs.push(PathBuf::from(dir));
    } else if let Some(home) = std::env::var_os("HOME") {
        dirs.push(PathBuf::from(home).join(".config"));
    }
    let system =
        std::env::var_os("XDG_CONFIG_DIRS").unwrap_or_else(|| std::ffi::OsString::from("/etc/xdg"));
    dirs.extend(std::env::split_paths(&system));
    dirs
}

/// `$XDG_DATA_HOME` (default `~/.local/share`) followed by each `$XDG_DATA_DIRS` entry.
#[cfg(target_os = "linux")]
fn xdg_data_dirs() -> Vec<PathBuf> {
    let mut dirs: Vec<PathBuf> = Vec::new();
    if let Some(dir) = std::env::var_os("XDG_DATA_HOME") {
        dirs.push(PathBuf::from(dir));
    } else if let Some(home) = std::env::var_os("HOME") {
        dirs.push(PathBuf::from(home).join(".local/share"));
    }
    let system = std::env::var_os("XDG_DATA_DIRS").unwrap_or_else(|| {
        std::ffi::OsString::from("/usr/local/share:/usr/share")
    });
    dirs.extend(std::env::split_paths(&system));
    dirs
}

/// The program of the desktop environment's default handler for folders.
#[cfg(target_os = "linux")]
fn xdg_folder_handler() -> Option<PathBuf> {
    let mut ids = mimeapps_default_ids();
    if ids.is_empty() {
        ids = mimeinfo_cache_default_ids();
    }
    desktop_program(&ids)
}

/// Handler ids assigned to `inode/directory` by any `mimeapps.list`.
#[cfg(target_os = "linux")]
fn mimeapps_default_ids() -> Vec<String> {
    for dir in xdg_config_dirs() {
        let Ok(text) = std::fs::read_to_string(dir.join("mimeapps.list")) else {
            continue;
        };
        let mut defaults: Vec<String> = Vec::new();
        let mut added: Vec<String> = Vec::new();
        let mut section = String::new();
        for line in text.lines() {
            let line = line.trim();
            if let Some(rest) = line.strip_prefix('[') {
                section = rest.trim_end_matches(']').to_string();
                continue;
            }
            let Some((key, value)) = line.split_once('=') else {
                continue;
            };
            if key.trim() != "inode/directory" {
                continue;
            }
            let ids = mime_ids(value);
            match section.as_str() {
                "Default Applications" => defaults.extend(ids),
                "Added Associations" => added.extend(ids),
                _ => {}
            }
        }
        if !defaults.is_empty() {
            return defaults;
        }
        if !added.is_empty() {
            return added;
        }
    }
    Vec::new()
}

/// Handler ids assigned to `inode/directory` by any `mimeinfo.cache`.
#[cfg(target_os = "linux")]
fn mimeinfo_cache_default_ids() -> Vec<String> {
    for dir in xdg_data_dirs() {
        let Ok(text) = std::fs::read_to_string(dir.join("mimeinfo.cache")) else {
            continue;
        };
        for line in text.lines() {
            let line = line.trim();
            if let Some((key, value)) = line.split_once('=') {
                if key.trim() == "inode/directory" {
                    let ids = mime_ids(value);
                    if !ids.is_empty() {
                        return ids;
                    }
                }
            }
        }
    }
    Vec::new()
}

/// Split a semicolon-separated desktop-id list into trimmed non-empty ids.
#[cfg(target_os = "linux")]
fn mime_ids(value: &str) -> Vec<String> {
    value
        .split(';')
        .map(str::trim)
        .filter(|id| !id.is_empty())
        .map(str::to_string)
        .collect()
}

/// Resolve the first id whose `.desktop` file names an executable program.
#[cfg(target_os = "linux")]
fn desktop_program(ids: &[String]) -> Option<PathBuf> {
    let data_dirs = xdg_data_dirs();
    for id in ids {
        let name = if id.ends_with(".desktop") {
            id.clone()
        } else {
            format!("{id}.desktop")
        };
        for dir in &data_dirs {
            if let Some(program) = desktop_exec_program(&dir.join("applications").join(&name)) {
                return Some(program);
            }
        }
    }
    None
}

/// Read one `.desktop` file and resolve its `Exec=` program to an existing executable.
#[cfg(target_os = "linux")]
fn desktop_exec_program(file: &Path) -> Option<PathBuf> {
    let text = std::fs::read_to_string(file).ok()?;
    let exec = text
        .lines()
        .map(str::trim)
        .find_map(|line| line.strip_prefix("Exec="))?;
    resolve_executable(&desktop_exec_token(exec)?)
}

/// Extract the program token from an `Exec` value, undoing desktop-entry
/// escapes and ignoring `%`-prefixed field codes.
#[cfg(target_os = "linux")]
fn desktop_exec_token(exec: &str) -> Option<String> {
    let exec = exec.trim_start();
    let token = if let Some(rest) = exec.strip_prefix('"') {
        rest.get(..rest.find('"')?)?.to_string()
    } else {
        exec.split_whitespace().next()?.to_string()
    };
    let program = unescape_exec(&token);
    if program.is_empty() || program.starts_with('%') {
        return exec
            .split_whitespace()
            .find(|candidate| !candidate.starts_with('%'))
            .map(|candidate| unescape_exec(candidate));
    }
    Some(program)
}

/// Undo desktop-entry backslash escapes (`\s`, `\\`, `\n`, ...) in one token.
#[cfg(target_os = "linux")]
fn unescape_exec(token: &str) -> String {
    let mut out = String::with_capacity(token.len());
    let mut chars = token.chars();
    while let Some(c) = chars.next() {
        if c != '\\' {
            out.push(c);
            continue;
        }
        match chars.next() {
            Some('s') => out.push(' '),
            Some('n') => out.push('\n'),
            Some('t') => out.push('\t'),
            Some('r') => out.push('\r'),
            Some('f') => out.push('\u{c}'),
            Some('v') => out.push('\u{b}'),
            Some('b') => out.push('\u{8}'),
            Some('\\') => out.push('\\'),
            Some(other) => out.push(other),
            None => {}
        }
    }
    out
}

/// Resolve a program name to an existing executable file, searching `PATH` when bare.
#[cfg(target_os = "linux")]
fn resolve_executable(program: &str) -> Option<PathBuf> {
    use std::os::unix::fs::PermissionsExt;
    let executable = |candidate: &Path| {
        std::fs::metadata(candidate)
            .map(|m| m.is_file() && m.permissions().mode() & 0o111 != 0)
            .unwrap_or(false)
    };
    if program.contains('/') {
        let candidate = PathBuf::from(program);
        return executable(&candidate).then_some(candidate);
    }
    let path = std::env::var_os("PATH")?;
    std::env::split_paths(&path)
        .map(|dir| dir.join(program))
        .find(|candidate| executable(candidate))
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

/// Terminate a spawned child and its whole process subtree (Windows).
///
/// Replaces the former `taskkill.exe /PID n /T /F` subprocess call with a
/// native Toolhelp32 snapshot walk and `TerminateProcess` over every process
/// in the tree rooted at `root_pid`.
#[cfg(windows)]
pub fn kill_process_group(root_pid: u32) {
    use core::ffi::c_void;

    #[repr(C)]
    struct ProcessEntry32W {
        size: u32,
        usage: u32,
        pid: u32,
        default_heap: usize,
        module: u32,
        parent_pid: u32,
        thread_count: u32,
        executable: [u16; 260],
        threads: u32,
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

    let mut processes: Vec<(u32, u32)> = Vec::new();
    // SAFETY: TH32CS_SNAPPROCESS (2) snapshots every process; the snapshot handle is owned by this scope.
    let snapshot = unsafe { CreateToolhelp32Snapshot(2, 0) };
    if snapshot.is_null() || snapshot as isize == -1 {
        return;
    }
    let mut entry = ProcessEntry32W {
        size: std::mem::size_of::<ProcessEntry32W>() as u32,
        usage: 0,
        pid: 0,
        default_heap: 0,
        module: 0,
        parent_pid: 0,
        thread_count: 0,
        executable: [0; 260],
        threads: 0,
    };
    // SAFETY: entry is a writable PROCESSENTRY32W with dwSize set and a valid snapshot cursor.
    let mut ok = unsafe { Process32FirstW(snapshot, &mut entry) };
    while ok != 0 {
        processes.push((entry.pid, entry.parent_pid));
        // SAFETY: the snapshot advances the same cursor; entry stays valid.
        ok = unsafe { Process32NextW(snapshot, &mut entry) };
    }
    unsafe {
        CloseHandle(snapshot);
    }
    let mut queue = vec![root_pid];
    let mut seen: std::collections::HashSet<u32> = std::collections::HashSet::new();
    while let Some(pid) = queue.pop() {
        if !seen.insert(pid) {
            continue;
        }
        // SAFETY: PROCESS_TERMINATE (0x0001) opens the process for termination; a null handle means it already exited.
        let handle = unsafe { OpenProcess(0x0001, 0, pid) };
        if !handle.is_null() {
            unsafe {
                let _ = TerminateProcess(handle, 1);
                CloseHandle(handle);
            }
        }
        for &(child, parent) in &processes {
            if parent == pid {
                queue.push(child);
            }
        }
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
