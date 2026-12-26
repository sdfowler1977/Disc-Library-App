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

/// Pure-Rust D-Bus session wire-protocol helpers for Linux desktop folder opening
/// over kernel Unix domain sockets (`org.freedesktop.FileManager1.ShowFolders`),
/// with zero `dlopen` external shared libraries and zero subprocesses (R1 compliant).
#[cfg(any(target_os = "linux", test))]
mod linux_dbus {
    #[derive(Clone, Debug, PartialEq, Eq)]
    pub(crate) enum DbusUnixTarget {
        Path(String),
        Abstract(String),
    }

    fn percent_decode(raw: &str) -> String {
        let bytes = raw.as_bytes();
        let mut out = Vec::with_capacity(bytes.len());
        let mut i = 0usize;
        while i < bytes.len() {
            if bytes[i] == b'%' && i + 2 < bytes.len() {
                let hex = |b: u8| -> Option<u8> {
                    match b {
                        b'0'..=b'9' => Some(b - b'0'),
                        b'a'..=b'f' => Some(b - b'a' + 10),
                        b'A'..=b'F' => Some(b - b'A' + 10),
                        _ => None,
                    }
                };
                if let (Some(hi), Some(lo)) = (hex(bytes[i + 1]), hex(bytes[i + 2])) {
                    out.push((hi << 4) | lo);
                    i += 3;
                    continue;
                }
            }
            out.push(bytes[i]);
            i += 1;
        }
        String::from_utf8_lossy(&out).into_owned()
    }

    pub(crate) fn parse_session_address(addr: &str) -> Option<DbusUnixTarget> {
        for entry in addr.split(';') {
            let Some(rest) = entry.trim().strip_prefix("unix:") else {
                continue;
            };
            for kv in rest.split(',') {
                if let Some(p) = kv.strip_prefix("path=") {
                    let decoded = percent_decode(p);
                    if !decoded.is_empty() {
                        return Some(DbusUnixTarget::Path(decoded));
                    }
                } else if let Some(a) = kv.strip_prefix("abstract=") {
                    let decoded = percent_decode(a);
                    if !decoded.is_empty() {
                        return Some(DbusUnixTarget::Abstract(decoded));
                    }
                }
            }
        }
        None
    }

    pub(crate) fn encode_file_uri(bytes: &[u8]) -> String {
        let mut uri = String::from("file://");
        for &b in bytes {
            let safe =
                b.is_ascii_alphanumeric() || matches!(b, b'/' | b'-' | b'_' | b'.' | b'~');
            if safe {
                uri.push(b as char);
            } else {
                uri.push_str(&format!("%{b:02X}"));
            }
        }
        uri
    }

    pub(crate) fn encode_external_auth(uid: u32) -> Vec<u8> {
        let uid_ascii = uid.to_string();
        let mut hex = String::with_capacity(uid_ascii.len() * 2);
        for b in uid_ascii.as_bytes() {
            hex.push_str(&format!("{b:02x}"));
        }
        let mut out = Vec::with_capacity(1 + 14 + hex.len() + 2);
        out.push(0u8); // mandatory Unix socket credentials byte
        out.extend_from_slice(b"AUTH EXTERNAL ");
        out.extend_from_slice(hex.as_bytes());
        out.extend_from_slice(b"\r\n");
        out
    }

    fn pad_to(buf: &mut Vec<u8>, align: usize) {
        let rem = buf.len() % align;
        if rem != 0 {
            buf.resize(buf.len() + (align - rem), 0);
        }
    }

    fn push_dbus_string(buf: &mut Vec<u8>, s: &str) {
        pad_to(buf, 4);
        buf.extend_from_slice(&(s.len() as u32).to_le_bytes());
        buf.extend_from_slice(s.as_bytes());
        buf.push(0);
    }

    fn push_header_field_str(fields: &mut Vec<u8>, code: u8, sig_char: u8, value: &str) {
        pad_to(fields, 8);
        fields.push(code);
        fields.push(1); // variant signature length
        fields.push(sig_char);
        fields.push(0); // NUL terminator for variant signature
        push_dbus_string(fields, value);
    }

    fn push_header_field_sig(fields: &mut Vec<u8>, signature: &str) {
        pad_to(fields, 8);
        fields.push(8); // FIELD_SIGNATURE
        fields.push(1);
        fields.push(b'g');
        fields.push(0);
        fields.push(signature.len() as u8);
        fields.extend_from_slice(signature.as_bytes());
        fields.push(0);
    }

    pub(crate) fn build_method_call(
        serial: u32,
        path: &str,
        interface: &str,
        member: &str,
        destination: &str,
        signature: Option<&str>,
        body: &[u8],
    ) -> Vec<u8> {
        let mut fields = Vec::new();
        push_header_field_str(&mut fields, 1, b'o', path);
        push_header_field_str(&mut fields, 2, b's', interface);
        push_header_field_str(&mut fields, 3, b's', member);
        push_header_field_str(&mut fields, 6, b's', destination);
        if let Some(sig) = signature {
            push_header_field_sig(&mut fields, sig);
        }

        let mut msg = Vec::with_capacity(16 + fields.len() + 8 + body.len());
        msg.push(b'l'); // little-endian
        msg.push(1); // METHOD_CALL
        msg.push(0); // flags
        msg.push(1); // D-Bus protocol major version 1
        msg.extend_from_slice(&(body.len() as u32).to_le_bytes());
        msg.extend_from_slice(&serial.to_le_bytes());
        msg.extend_from_slice(&(fields.len() as u32).to_le_bytes());
        msg.extend_from_slice(&fields);
        pad_to(&mut msg, 8);
        msg.extend_from_slice(body);
        msg
    }

    pub(crate) fn build_hello_message(serial: u32) -> Vec<u8> {
        build_method_call(
            serial,
            "/org/freedesktop/DBus",
            "org.freedesktop.DBus",
            "Hello",
            "org.freedesktop.DBus",
            None,
            &[],
        )
    }

    pub(crate) fn build_show_folders_message(serial: u32, uri: &str) -> Vec<u8> {
        let mut elem_buf = Vec::new();
        push_dbus_string(&mut elem_buf, uri);
        let mut body = Vec::new();
        body.extend_from_slice(&(elem_buf.len() as u32).to_le_bytes());
        body.extend_from_slice(&elem_buf);
        // Second argument: startup_id (`""`).
        push_dbus_string(&mut body, "");
        build_method_call(
            serial,
            "/org/freedesktop/FileManager1",
            "org.freedesktop.FileManager1",
            "ShowFolders",
            "org.freedesktop.FileManager1",
            Some("ass"),
            &body,
        )
    }

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub(crate) struct ReplyHeader {
        pub msg_type: u8,
        pub body_len: usize,
        pub fields_len: usize,
        pub little_endian: bool,
    }

    pub(crate) fn parse_fixed_header(hdr: &[u8; 16]) -> Result<ReplyHeader, String> {
        let little_endian = match hdr[0] {
            b'l' => true,
            b'B' => false,
            other => return Err(format!("Invalid D-Bus endianness byte {other:#x}")),
        };
        let rd_u32 = |off: usize| -> u32 {
            let b = [hdr[off], hdr[off + 1], hdr[off + 2], hdr[off + 3]];
            if little_endian {
                u32::from_le_bytes(b)
            } else {
                u32::from_be_bytes(b)
            }
        };
        Ok(ReplyHeader {
            msg_type: hdr[1],
            body_len: rd_u32(4) as usize,
            fields_len: rd_u32(12) as usize,
            little_endian,
        })
    }

    pub(crate) fn extract_reply_serial(fields: &[u8], little_endian: bool) -> Option<u32> {
        let mut pos = 0usize;
        let rd_u32 = |s: &[u8], off: usize| -> Option<u32> {
            let b: [u8; 4] = s.get(off..off + 4)?.try_into().ok()?;
            Some(if little_endian {
                u32::from_le_bytes(b)
            } else {
                u32::from_be_bytes(b)
            })
        };
        while pos < fields.len() {
            let align = pos % 8;
            if align != 0 {
                pos += 8 - align;
            }
            if pos + 4 > fields.len() {
                break;
            }
            let code = fields[pos];
            let sig_len = fields[pos + 1] as usize;
            let sig_start = pos + 2;
            let sig_end = sig_start + sig_len;
            if sig_end >= fields.len() {
                break;
            }
            let sig = &fields[sig_start..sig_end];
            pos = sig_end + 1; // skip NUL after signature
            match sig {
                b"u" => {
                    let rem = pos % 4;
                    if rem != 0 {
                        pos += 4 - rem;
                    }
                    let val = rd_u32(fields, pos)?;
                    if code == 5 {
                        return Some(val);
                    }
                    pos += 4;
                }
                b"s" | b"o" => {
                    let rem = pos % 4;
                    if rem != 0 {
                        pos += 4 - rem;
                    }
                    let slen = rd_u32(fields, pos)? as usize;
                    pos = pos.checked_add(4)?.checked_add(slen)?.checked_add(1)?;
                }
                b"g" => {
                    let glen = *fields.get(pos)? as usize;
                    pos = pos.checked_add(1)?.checked_add(glen)?.checked_add(1)?;
                }
                b"y" => pos += 1,
                _ => break,
            }
        }
        None
    }
}

/// Open a folder on Linux using pure-Rust D-Bus wire protocol directly over the
/// session Unix domain socket (`org.freedesktop.FileManager1.ShowFolders`), with
/// zero external libraries (`dlopen`) and zero external subprocesses (R1 compliant).
#[cfg(target_os = "linux")]
pub fn shell_open_folder(_hwnd: isize, path: &Path) -> Result<(), String> {
    use linux_dbus::{
        build_hello_message, build_show_folders_message, encode_external_auth, encode_file_uri,
        extract_reply_serial, parse_fixed_header, parse_session_address, DbusUnixTarget,
    };
    use std::io::{BufRead, BufReader, Read, Write};
    use std::os::linux::net::SocketAddrExt;
    use std::os::unix::ffi::OsStrExt;
    use std::os::unix::net::{SocketAddr, UnixStream};
    use std::time::Duration;

    let canonical = path.canonicalize().map_err(|e| e.to_string())?;
    let uri = encode_file_uri(canonical.as_os_str().as_bytes());

    let target = std::env::var("DBUS_SESSION_BUS_ADDRESS")
        .ok()
        .and_then(|v| parse_session_address(&v))
        .or_else(|| {
            std::env::var("XDG_RUNTIME_DIR")
                .ok()
                .map(|d| DbusUnixTarget::Path(format!("{}/bus", d.trim_end_matches('/'))))
        })
        .ok_or_else(|| {
            "Cannot open folder: desktop session D-Bus address is unavailable".to_owned()
        })?;

    let mut stream = match target {
        DbusUnixTarget::Path(p) => UnixStream::connect(&p),
        DbusUnixTarget::Abstract(name) => {
            let addr = SocketAddr::from_abstract_name(name.as_bytes())
                .map_err(|e| format!("Cannot open folder: invalid abstract bus address: {e}"))?;
            UnixStream::connect_addr(&addr)
        }
    }
    .map_err(|e| format!("Cannot open folder: session D-Bus unavailable ({e})"))?;

    let _ = stream.set_read_timeout(Some(Duration::from_secs(5)));
    let _ = stream.set_write_timeout(Some(Duration::from_secs(5)));

    let uid = std::fs::read_to_string("/proc/self/status")
        .ok()
        .and_then(|s| {
            s.lines()
                .find_map(|l| l.strip_prefix("Uid:"))
                .and_then(|v| v.split_whitespace().next())
                .and_then(|n| n.parse::<u32>().ok())
        })
        .unwrap_or_else(|| {
            extern "C" {
                fn getuid() -> u32;
            }
            // SAFETY: POSIX getuid(2) takes no arguments and always succeeds.
            unsafe { getuid() }
        });

    let auth = encode_external_auth(uid);
    stream
        .write_all(&auth)
        .map_err(|e| format!("Cannot open folder: D-Bus auth send failed ({e})"))?;
    let mut reader = BufReader::new(
        stream
            .try_clone()
            .map_err(|e| format!("Cannot open folder: socket clone failed ({e})"))?,
    );
    let mut line = String::new();
    reader
        .read_line(&mut line)
        .map_err(|e| format!("Cannot open folder: D-Bus auth reply failed ({e})"))?;
    if !line.starts_with("OK ") {
        return Err(format!(
            "Cannot open folder: D-Bus authentication refused ({})",
            line.trim()
        ));
    }
    stream
        .write_all(b"BEGIN\r\n")
        .map_err(|e| format!("Cannot open folder: D-Bus BEGIN failed ({e})"))?;

    let read_reply_for = |reader: &mut BufReader<UnixStream>, expected_serial: u32| -> Result<(), String> {
        for _ in 0..16 {
            let mut fixed = [0u8; 16];
            reader
                .read_exact(&mut fixed)
                .map_err(|e| format!("Cannot open folder: D-Bus reply header failed ({e})"))?;
            let hdr = parse_fixed_header(&fixed)?;
            if hdr.fields_len > 1_048_576 || hdr.body_len > 1_048_576 {
                return Err("Cannot open folder: oversized D-Bus reply".into());
            }
            let padded_fields = (hdr.fields_len + 7) & !7;
            let mut fields = vec![0u8; padded_fields];
            if padded_fields > 0 {
                reader
                    .read_exact(&mut fields)
                    .map_err(|e| format!("Cannot open folder: D-Bus header fields failed ({e})"))?;
            }
            let mut body = vec![0u8; hdr.body_len];
            if hdr.body_len > 0 {
                reader
                    .read_exact(&mut body)
                    .map_err(|e| format!("Cannot open folder: D-Bus reply body failed ({e})"))?;
            }
            let reply_serial = extract_reply_serial(&fields[..hdr.fields_len], hdr.little_endian);
            if reply_serial != Some(expected_serial) {
                continue;
            }
            return match hdr.msg_type {
                2 => Ok(()), // METHOD_RETURN
                3 => Err("Cannot open folder: desktop FileManager1 service returned an error".into()),
                other => Err(format!("Cannot open folder: unexpected D-Bus reply type {other}")),
            };
        }
        Err("Cannot open folder: timed out waiting for desktop FileManager1 reply".into())
    };

    let hello = build_hello_message(1);
    stream
        .write_all(&hello)
        .map_err(|e| format!("Cannot open folder: D-Bus Hello failed ({e})"))?;
    read_reply_for(&mut reader, 1)?;

    let show = build_show_folders_message(2, &uri);
    stream
        .write_all(&show)
        .map_err(|e| format!("Cannot open folder: FileManager1 ShowFolders send failed ({e})"))?;
    read_reply_for(&mut reader, 2)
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

#[cfg(test)]
mod dbus_tests {
    use super::linux_dbus::*;

    #[test]
    fn dbus_session_address_parser_handles_path_and_abstract() {
        assert_eq!(
            parse_session_address("unix:path=/run/user/1000/bus"),
            Some(DbusUnixTarget::Path("/run/user/1000/bus".to_owned()))
        );
        assert_eq!(
            parse_session_address("unix:path=/tmp/my%20bus/sock,guid=1234"),
            Some(DbusUnixTarget::Path("/tmp/my bus/sock".to_owned()))
        );
        assert_eq!(
            parse_session_address("unix:abstract=/tmp/dbus-abc,guid=deadbeef"),
            Some(DbusUnixTarget::Abstract("/tmp/dbus-abc".to_owned()))
        );
        assert_eq!(parse_session_address("tcp:host=127.0.0.1,port=1234"), None);
    }

    #[test]
    fn dbus_messages_follow_wire_alignment_and_external_auth() {
        let auth = encode_external_auth(1000);
        assert_eq!(auth, b"\0AUTH EXTERNAL 31303030\r\n");

        let uri = encode_file_uri(b"/home/user/My Movies");
        assert_eq!(uri, "file:///home/user/My%20Movies");

        let hello = build_hello_message(1);
        let hdr = parse_fixed_header(&hello[..16].try_into().unwrap()).unwrap();
        assert!(hdr.little_endian);
        assert_eq!(hdr.msg_type, 1);
        assert_eq!(hdr.body_len, 0);
        assert_eq!(hello.len(), 16 + ((hdr.fields_len + 7) & !7));

        let show = build_show_folders_message(2, &uri);
        let shdr = parse_fixed_header(&show[..16].try_into().unwrap()).unwrap();
        assert_eq!(shdr.msg_type, 1);
        assert!(shdr.body_len > uri.len());
        let header_end = 16 + ((shdr.fields_len + 7) & !7);
        assert_eq!(header_end % 8, 0);
        assert_eq!(show.len(), header_end + shdr.body_len);

        // Synthetic METHOD_RETURN header fields containing REPLY_SERIAL (code 5, 'u') = 2.
        let mut fields = vec![5u8, 1, b'u', 0];
        fields.extend_from_slice(&2u32.to_le_bytes());
        assert_eq!(extract_reply_serial(&fields, true), Some(2));
    }
}
