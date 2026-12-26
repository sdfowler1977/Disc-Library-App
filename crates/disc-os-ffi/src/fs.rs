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

/// Measure live OS process memory residency `(working_set_bytes, peak_working_set_bytes)`.
/// Uses `K32GetProcessMemoryInfo` on Windows and `/proc/self/status` on Linux.
#[cfg(windows)]
pub fn process_memory_usage() -> Option<(u64, u64)> {
    use core::ffi::c_void;
    #[repr(C)]
    #[derive(Default)]
    struct ProcessMemoryCounters {
        cb: u32,
        page_fault_count: u32,
        peak_working_set_size: usize,
        working_set_size: usize,
        quota_peak_paged_pool_usage: usize,
        quota_paged_pool_usage: usize,
        quota_peak_non_paged_pool_usage: usize,
        quota_non_paged_pool_usage: usize,
        pagefile_usage: usize,
        peak_pagefile_usage: usize,
    }
    #[cfg(target_pointer_width = "64")]
    const _: () = assert!(core::mem::size_of::<ProcessMemoryCounters>() == 72);

    #[link(name = "kernel32")]
    extern "system" {
        fn GetCurrentProcess() -> *mut c_void;
        fn K32GetProcessMemoryInfo(
            process: *mut c_void,
            counters: *mut ProcessMemoryCounters,
            cb: u32,
        ) -> i32;
    }

    let mut pmc = ProcessMemoryCounters {
        cb: core::mem::size_of::<ProcessMemoryCounters>() as u32,
        ..ProcessMemoryCounters::default()
    };
    // SAFETY: GetCurrentProcess returns the valid pseudo-handle for this
    // process and `pmc` matches PROCESS_MEMORY_COUNTERS with exact `cb`.
    let ok = unsafe { K32GetProcessMemoryInfo(GetCurrentProcess(), &mut pmc, pmc.cb) };
    if ok != 0 {
        Some((
            pmc.working_set_size as u64,
            pmc.peak_working_set_size as u64,
        ))
    } else {
        None
    }
}

#[cfg(target_os = "linux")]
pub fn process_memory_usage() -> Option<(u64, u64)> {
    let text = std::fs::read_to_string("/proc/self/status").ok()?;
    let mut rss = None;
    let mut hwm = None;
    for line in text.lines() {
        if let Some(rest) = line.strip_prefix("VmRSS:") {
            rss = rest
                .split_whitespace()
                .next()
                .and_then(|n| n.parse::<u64>().ok())
                .map(|kb| kb.saturating_mul(1024));
        } else if let Some(rest) = line.strip_prefix("VmHWM:") {
            hwm = rest
                .split_whitespace()
                .next()
                .and_then(|n| n.parse::<u64>().ok())
                .map(|kb| kb.saturating_mul(1024));
        }
    }
    rss.map(|cur| (cur, hwm.unwrap_or(cur).max(cur)))
}

#[cfg(not(any(windows, target_os = "linux")))]
pub fn process_memory_usage() -> Option<(u64, u64)> {
    None
}

/// Measured CPU cache domain descriptor reported by the operating system.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CpuCacheDomain {
    pub level: u8,
    pub kind: String,
    pub size_bytes: u64,
    pub line_size_bytes: u32,
    pub count: u32,
}

/// Measured host CPU, NUMA, cache-coherency, memory, and fabric topology.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HostComputeTopology {
    pub numa_node_count: u32,
    pub logical_processors: u32,
    pub fabric: String,
    pub cache_domains: Vec<CpuCacheDomain>,
    pub total_system_memory_bytes: Option<u64>,
    pub available_system_memory_bytes: Option<u64>,
}

/// Query measured host NUMA node count, CPU cache hierarchy, and system memory
/// backing directly through OS interfaces without external SDKs.
pub fn host_compute_topology() -> HostComputeTopology {
    let logical_processors = std::thread::available_parallelism()
        .map(|n| n.get() as u32)
        .unwrap_or(1)
        .max(1);
    let numa_node_count = query_numa_node_count().max(1);
    let fabric = if numa_node_count > 1 {
        "multi-node-numa".to_owned()
    } else {
        "single-node-numa".to_owned()
    };
    let cache_domains = query_cpu_cache_domains();
    let (total_system_memory_bytes, available_system_memory_bytes) =
        query_host_memory_bytes().map_or((None, None), |(t, a)| (Some(t), Some(a)));
    HostComputeTopology {
        numa_node_count,
        logical_processors,
        fabric,
        cache_domains,
        total_system_memory_bytes,
        available_system_memory_bytes,
    }
}

fn query_host_memory_bytes() -> Option<(u64, u64)> {
    #[cfg(windows)]
    {
        system_memory_bytes()
    }
    #[cfg(target_os = "linux")]
    {
        let text = std::fs::read_to_string("/proc/meminfo").ok()?;
        let mut total = None;
        let mut avail = None;
        for line in text.lines() {
            if let Some(rest) = line.strip_prefix("MemTotal:") {
                total = rest
                    .split_whitespace()
                    .next()
                    .and_then(|s| s.parse::<u64>().ok())
                    .map(|kb| kb.saturating_mul(1024));
            } else if let Some(rest) = line.strip_prefix("MemAvailable:") {
                avail = rest
                    .split_whitespace()
                    .next()
                    .and_then(|s| s.parse::<u64>().ok())
                    .map(|kb| kb.saturating_mul(1024));
            }
        }
        let t = total?;
        Some((t, avail.unwrap_or(0)))
    }
    #[cfg(not(any(windows, target_os = "linux")))]
    {
        None
    }
}

#[cfg(windows)]
fn query_numa_node_count() -> u32 {
    #[link(name = "kernel32")]
    extern "system" {
        fn GetNumaHighestNodeNumber(highest: *mut u32) -> i32;
    }
    let mut highest = 0u32;
    // SAFETY: `highest` is a valid writable u32 out-parameter.
    if unsafe { GetNumaHighestNodeNumber(&mut highest) } != 0 {
        highest.saturating_add(1)
    } else {
        1
    }
}

#[cfg(target_os = "linux")]
fn query_numa_node_count() -> u32 {
    let Ok(entries) = std::fs::read_dir("/sys/devices/system/node") else {
        return 1;
    };
    let count = entries
        .flatten()
        .filter(|e| {
            let name = e.file_name();
            let s = name.to_string_lossy();
            s.strip_prefix("node")
                .is_some_and(|rest| !rest.is_empty() && rest.bytes().all(|b| b.is_ascii_digit()))
        })
        .count();
    (count as u32).max(1)
}

#[cfg(not(any(windows, target_os = "linux")))]
fn query_numa_node_count() -> u32 {
    1
}

#[cfg(windows)]
fn query_cpu_cache_domains() -> Vec<CpuCacheDomain> {
    use core::ffi::c_void;
    use std::collections::BTreeMap;

    const RELATION_CACHE: u32 = 2;
    #[link(name = "kernel32")]
    extern "system" {
        fn GetLogicalProcessorInformationEx(
            relationship: u32,
            buffer: *mut c_void,
            returned_length: *mut u32,
        ) -> i32;
    }

    let mut needed = 0u32;
    // SAFETY: passing null buffer with zero length queries the required byte length.
    unsafe {
        let _ = GetLogicalProcessorInformationEx(RELATION_CACHE, core::ptr::null_mut(), &mut needed);
    }
    if needed == 0 || needed > 4 * 1024 * 1024 {
        return Vec::new();
    }
    let mut buf = vec![0u8; needed as usize];
    // SAFETY: `buf` has capacity `needed` bytes and `needed` is updated with bytes written.
    let ok = unsafe {
        GetLogicalProcessorInformationEx(RELATION_CACHE, buf.as_mut_ptr().cast(), &mut needed)
    };
    if ok == 0 {
        return Vec::new();
    }
    let limit = (needed as usize).min(buf.len());
    let mut grouped: BTreeMap<(u8, &'static str, u64, u32), u32> = BTreeMap::new();
    let mut off = 0usize;
    while off + 24 <= limit {
        let rel = u32::from_le_bytes([buf[off], buf[off + 1], buf[off + 2], buf[off + 3]]);
        let size = u32::from_le_bytes([buf[off + 4], buf[off + 5], buf[off + 6], buf[off + 7]]) as usize;
        if size < 24 || off + size > limit {
            break;
        }
        if rel == RELATION_CACHE {
            let level = buf[off + 8];
            let line_size = u16::from_le_bytes([buf[off + 10], buf[off + 11]]) as u32;
            let cache_size = u32::from_le_bytes([
                buf[off + 12],
                buf[off + 13],
                buf[off + 14],
                buf[off + 15],
            ]) as u64;
            let kind_code = u32::from_le_bytes([
                buf[off + 16],
                buf[off + 17],
                buf[off + 18],
                buf[off + 19],
            ]);
            let kind = match kind_code {
                0 => "unified",
                1 => "instruction",
                2 => "data",
                3 => "trace",
                _ => "other",
            };
            if level > 0 && cache_size > 0 {
                *grouped.entry((level, kind, cache_size, line_size)).or_insert(0) += 1;
            }
        }
        off += size;
    }
    grouped
        .into_iter()
        .map(|((level, kind, size_bytes, line_size_bytes), count)| CpuCacheDomain {
            level,
            kind: kind.to_owned(),
            size_bytes,
            line_size_bytes,
            count,
        })
        .collect()
}

#[cfg(target_os = "linux")]
fn query_cpu_cache_domains() -> Vec<CpuCacheDomain> {
    use std::collections::BTreeMap;
    let Ok(entries) = std::fs::read_dir("/sys/devices/system/cpu/cpu0/cache") else {
        return Vec::new();
    };
    let mut out: BTreeMap<(u8, String, u64, u32), u32> = BTreeMap::new();
    for entry in entries.flatten() {
        let p = entry.path();
        let Ok(level_s) = std::fs::read_to_string(p.join("level")) else {
            continue;
        };
        let Ok(level) = level_s.trim().parse::<u8>() else {
            continue;
        };
        let kind = std::fs::read_to_string(p.join("type"))
            .unwrap_or_else(|_| "unified".into())
            .trim()
            .to_ascii_lowercase();
        let size_s = std::fs::read_to_string(p.join("size")).unwrap_or_default();
        let size_bytes = parse_sysfs_cache_size(size_s.trim()).unwrap_or(0);
        let line_size_bytes = std::fs::read_to_string(p.join("coherency_line_size"))
            .ok()
            .and_then(|s| s.trim().parse::<u32>().ok())
            .unwrap_or(64);
        if level > 0 && size_bytes > 0 {
            *out.entry((level, kind, size_bytes, line_size_bytes)).or_insert(0) += 1;
        }
    }
    out.into_iter()
        .map(|((level, kind, size_bytes, line_size_bytes), count)| CpuCacheDomain {
            level,
            kind,
            size_bytes,
            line_size_bytes,
            count,
        })
        .collect()
}

#[cfg(target_os = "linux")]
fn parse_sysfs_cache_size(raw: &str) -> Option<u64> {
    if let Some(num) = raw.strip_suffix('K').or_else(|| raw.strip_suffix('k')) {
        num.trim().parse::<u64>().ok().map(|v| v.saturating_mul(1024))
    } else if let Some(num) = raw.strip_suffix('M').or_else(|| raw.strip_suffix('m')) {
        num.trim()
            .parse::<u64>()
            .ok()
            .map(|v| v.saturating_mul(1024 * 1024))
    } else {
        raw.trim().parse::<u64>().ok()
    }
}

#[cfg(not(any(windows, target_os = "linux")))]
fn query_cpu_cache_domains() -> Vec<CpuCacheDomain> {
    Vec::new()
}
