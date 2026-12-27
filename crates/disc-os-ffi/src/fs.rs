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

/// Open a folder in the desktop environment's default file manager (Linux).
///
/// The XDG MIME defaults chain is resolved natively — `mimeapps.list` in the
/// config directories, then `mimeinfo.cache` in the data directories — and the
/// winning `.desktop` file's `Exec=` line is parsed and spawned directly, so
/// no helper program is invoked at runtime.
#[cfg(target_os = "linux")]
pub fn shell_open_folder(_hwnd: isize, path: &Path) -> Result<(), String> {
    if shell_open_folder_linux(path).is_ok() { return Ok(()); }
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

/// Win32 `PROCESSENTRY32W` (`<tlhelp32.h>`) used by `Process32FirstW` / `Process32NextW`.
#[cfg(windows)]
#[repr(C)]
#[allow(non_snake_case)]
pub struct PROCESSENTRY32W {
    pub dwSize: u32,
    pub cntUsage: u32,
    pub th32ProcessID: u32,
    pub th32DefaultHeapID: usize,
    pub th32ModuleID: u32,
    pub cntThreads: u32,
    pub th32ParentProcessID: u32,
    pub pcPriClassBase: i32,
    pub dwFlags: u32,
    pub szExeFile: [u16; 260],
}

#[cfg(all(windows, target_pointer_width = "64"))]
const _: () = {
    assert!(core::mem::size_of::<PROCESSENTRY32W>() == 568);
    assert!(core::mem::offset_of!(PROCESSENTRY32W, dwSize) == 0);
    assert!(core::mem::offset_of!(PROCESSENTRY32W, cntUsage) == 4);
    assert!(core::mem::offset_of!(PROCESSENTRY32W, th32ProcessID) == 8);
    assert!(core::mem::offset_of!(PROCESSENTRY32W, th32DefaultHeapID) == 16);
    assert!(core::mem::offset_of!(PROCESSENTRY32W, th32ModuleID) == 24);
    assert!(core::mem::offset_of!(PROCESSENTRY32W, cntThreads) == 28);
    assert!(core::mem::offset_of!(PROCESSENTRY32W, th32ParentProcessID) == 32);
    assert!(core::mem::offset_of!(PROCESSENTRY32W, pcPriClassBase) == 36);
    assert!(core::mem::offset_of!(PROCESSENTRY32W, dwFlags) == 40);
    assert!(core::mem::offset_of!(PROCESSENTRY32W, szExeFile) == 44);
};

#[cfg(all(windows, target_pointer_width = "32"))]
const _: () = {
    assert!(core::mem::size_of::<PROCESSENTRY32W>() == 556);
    assert!(core::mem::offset_of!(PROCESSENTRY32W, dwSize) == 0);
    assert!(core::mem::offset_of!(PROCESSENTRY32W, th32ProcessID) == 8);
    assert!(core::mem::offset_of!(PROCESSENTRY32W, th32DefaultHeapID) == 12);
    assert!(core::mem::offset_of!(PROCESSENTRY32W, th32ModuleID) == 16);
    assert!(core::mem::offset_of!(PROCESSENTRY32W, cntThreads) == 20);
    assert!(core::mem::offset_of!(PROCESSENTRY32W, th32ParentProcessID) == 24);
    assert!(core::mem::offset_of!(PROCESSENTRY32W, pcPriClassBase) == 28);
    assert!(core::mem::offset_of!(PROCESSENTRY32W, dwFlags) == 32);
    assert!(core::mem::offset_of!(PROCESSENTRY32W, szExeFile) == 36);
};

/// Snapshot all active Windows `(pid, parent_pid)` pairs via Toolhelp32.
#[cfg(windows)]
fn snapshot_process_parents() -> Result<Vec<(u32, u32)>, String> {
    use core::ffi::c_void;
    use crate::win_kernel::CloseHandle;

    #[link(name = "kernel32")]
    extern "system" {
        fn CreateToolhelp32Snapshot(flags: u32, pid: u32) -> *mut c_void;
        fn Process32FirstW(snapshot: *mut c_void, entry: *mut PROCESSENTRY32W) -> i32;
        fn Process32NextW(snapshot: *mut c_void, entry: *mut PROCESSENTRY32W) -> i32;
    }

    // SAFETY: TH32CS_SNAPPROCESS (2) snapshots every process; the snapshot handle is closed on every exit path.
    let snapshot = unsafe { CreateToolhelp32Snapshot(2, 0) };
    if snapshot.is_null() || snapshot as isize == -1 {
        return Err(std::io::Error::last_os_error().to_string());
    }

    let mut entry = PROCESSENTRY32W {
        dwSize: core::mem::size_of::<PROCESSENTRY32W>() as u32,
        cntUsage: 0,
        th32ProcessID: 0,
        th32DefaultHeapID: 0,
        th32ModuleID: 0,
        cntThreads: 0,
        th32ParentProcessID: 0,
        pcPriClassBase: 0,
        dwFlags: 0,
        szExeFile: [0; 260],
    };

    let mut processes = Vec::new();
    // SAFETY: entry is a writable PROCESSENTRY32W with dwSize set and snapshot is a valid Toolhelp32 handle.
    let mut ok = unsafe { Process32FirstW(snapshot, &mut entry) };
    if ok == 0 {
        let err = std::io::Error::last_os_error().to_string();
        unsafe {
            CloseHandle(snapshot);
        }
        return Err(err);
    }
    while ok != 0 {
        processes.push((entry.th32ProcessID, entry.th32ParentProcessID));
        // SAFETY: the snapshot advances the same cursor; entry stays valid.
        ok = unsafe { Process32NextW(snapshot, &mut entry) };
    }
    unsafe {
        CloseHandle(snapshot);
    }
    Ok(processes)
}

/// Terminate a spawned child and its whole process subtree (Windows).
///
/// Replaces the former `taskkill.exe /PID n /T /F` subprocess call with a
/// native Toolhelp32 snapshot walk and `TerminateProcess` over every process
/// in the tree rooted at `root_pid`.
#[cfg(windows)]
pub fn kill_process_group(root_pid: u32) {
    use core::ffi::c_void;
    use crate::win_kernel::CloseHandle;
    use std::time::{Duration, Instant};

    if root_pid == 0 {
        return;
    }
    let self_pid = std::process::id();

    #[link(name = "kernel32")]
    extern "system" {
        fn OpenProcess(access: u32, inherit: i32, pid: u32) -> *mut c_void;
        fn TerminateProcess(process: *mut c_void, exit_code: u32) -> i32;
        fn WaitForSingleObject(handle: *mut c_void, millis: u32) -> u32;
    }

    let terminate_wave = |mut queue: Vec<u32>,
                          processes: &[(u32, u32)],
                          seen: &mut std::collections::HashSet<u32>,
                          sync_handles: &mut Vec<*mut c_void>| {
        while let Some(pid) = queue.pop() {
            if pid == 0 || pid == self_pid || !seen.insert(pid) {
                continue;
            }
            // SAFETY: PROCESS_TERMINATE | SYNCHRONIZE (0x0010_0001) opens the process for
            // termination and exit wait; fall back to PROCESS_TERMINATE (0x0001) if needed.
            let handle = unsafe { OpenProcess(0x0010_0001, 0, pid) };
            if !handle.is_null() {
                unsafe {
                    let _ = TerminateProcess(handle, 1);
                }
                sync_handles.push(handle);
            } else {
                let term_only = unsafe { OpenProcess(0x0001, 0, pid) };
                if !term_only.is_null() {
                    unsafe {
                        let _ = TerminateProcess(term_only, 1);
                        CloseHandle(term_only);
                    }
                }
            }
            for &(child, parent) in processes {
                if parent == pid && child != 0 {
                    queue.push(child);
                }
            }
        }
    };

    let mut seen: std::collections::HashSet<u32> = std::collections::HashSet::new();
    let mut sync_handles: Vec<*mut c_void> = Vec::new();
    let processes = snapshot_process_parents().unwrap_or_default();
    terminate_wave(vec![root_pid], &processes, &mut seen, &mut sync_handles);

    // Follow-up sweep for any descendant spawned between the initial snapshot and TerminateProcess.
    if let Ok(after) = snapshot_process_parents() {
        let late_roots: Vec<u32> = after
            .iter()
            .filter_map(|&(child, parent)| {
                (child != 0 && !seen.contains(&child) && seen.contains(&parent)).then_some(child)
            })
            .collect();
        if !late_roots.is_empty() {
            terminate_wave(late_roots, &after, &mut seen, &mut sync_handles);
        }
    }

    let deadline = Instant::now() + Duration::from_secs(2);
    for handle in sync_handles {
        let remaining_ms = deadline
            .saturating_duration_since(Instant::now())
            .as_millis()
            .min(u32::MAX as u128) as u32;
        // SAFETY: each handle in sync_handles was opened with SYNCHRONIZE and is closed exactly once here.
        unsafe {
            let _ = WaitForSingleObject(handle, remaining_ms);
            CloseHandle(handle);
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
pub(crate) fn request_shutdown() {
    SHUTDOWN_REQUESTED.store(true, std::sync::atomic::Ordering::SeqCst);
}

#[cfg(windows)]
unsafe extern "system" fn handle_win_ctrl_event(_ctrl_type: u32) -> i32 {
    request_shutdown();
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
    }
    use crate::win_kernel::CloseHandle;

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
    }
    use crate::win_kernel::CloseHandle;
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
#[cfg(all(test, windows))]
mod tests {
    use super::*;
    use core::ffi::c_void;
    use std::io::{BufRead, BufReader, Write};
    use std::process::{Child, Command, Stdio};
    use std::time::Duration;

    const TREE_ROLE_ENV: &str = "DISC_OS_FFI_TREE_TEST_ROLE";

    #[test]
    fn process_entry_32w_matches_win32_layout_and_snapshots_current_process() {
        #[cfg(target_pointer_width = "64")]
        {
            assert_eq!(core::mem::size_of::<PROCESSENTRY32W>(), 568);
            assert_eq!(core::mem::offset_of!(PROCESSENTRY32W, dwSize), 0);
            assert_eq!(core::mem::offset_of!(PROCESSENTRY32W, th32ProcessID), 8);
            assert_eq!(core::mem::offset_of!(PROCESSENTRY32W, th32DefaultHeapID), 16);
            assert_eq!(core::mem::offset_of!(PROCESSENTRY32W, th32ModuleID), 24);
            assert_eq!(core::mem::offset_of!(PROCESSENTRY32W, cntThreads), 28);
            assert_eq!(core::mem::offset_of!(PROCESSENTRY32W, th32ParentProcessID), 32);
            assert_eq!(core::mem::offset_of!(PROCESSENTRY32W, pcPriClassBase), 36);
            assert_eq!(core::mem::offset_of!(PROCESSENTRY32W, dwFlags), 40);
            assert_eq!(core::mem::offset_of!(PROCESSENTRY32W, szExeFile), 44);
        }
        #[cfg(target_pointer_width = "32")]
        {
            assert_eq!(core::mem::size_of::<PROCESSENTRY32W>(), 556);
        }

        let processes =
            snapshot_process_parents().expect("Process32FirstW must succeed with Win32 layout");
        let self_pid = std::process::id();
        assert!(
            processes.iter().any(|&(pid, _)| pid == self_pid),
            "current process {self_pid} missing from Toolhelp32 snapshot"
        );
    }

    #[test]
    fn process_tree_test_helper() {
        let Ok(role) = std::env::var(TREE_ROLE_ENV) else {
            return;
        };
        match role.as_str() {
            "grandchild" => {
                std::thread::sleep(Duration::from_secs(60));
            }
            "parent" => {
                let exe = std::env::current_exe().expect("current_exe");
                let mut grandchild = Command::new(exe)
                    .args(["--exact", "fs::tests::process_tree_test_helper"])
                    .env(TREE_ROLE_ENV, "grandchild")
                    .stdin(Stdio::null())
                    .stdout(Stdio::null())
                    .stderr(Stdio::null())
                    .spawn()
                    .expect("spawn grandchild helper");
                println!("GRANDCHILD_PID={}", grandchild.id());
                let _ = std::io::stdout().flush();
                std::thread::sleep(Duration::from_secs(60));
                let _ = grandchild.kill();
                let _ = grandchild.wait();
            }
            _ => {}
        }
    }

    #[test]
    fn kill_process_group_terminates_child_and_descendant_processes() {
        use crate::win_kernel::CloseHandle;

        #[link(name = "kernel32")]
        extern "system" {
            fn OpenProcess(access: u32, inherit: i32, pid: u32) -> *mut c_void;
            fn TerminateProcess(process: *mut c_void, exit_code: u32) -> i32;
            fn WaitForSingleObject(handle: *mut c_void, millis: u32) -> u32;
        }

        struct CleanupGuard {
            parent: Option<Child>,
            grandchild_handle: *mut c_void,
        }

        impl Drop for CleanupGuard {
            fn drop(&mut self) {
                if !self.grandchild_handle.is_null() {
                    unsafe {
                        let _ = TerminateProcess(self.grandchild_handle, 1);
                        let _ = WaitForSingleObject(self.grandchild_handle, 2_000);
                        CloseHandle(self.grandchild_handle);
                    }
                    self.grandchild_handle = core::ptr::null_mut();
                }
                if let Some(mut parent) = self.parent.take() {
                    let _ = parent.kill();
                    let _ = parent.wait();
                }
            }
        }

        // Guard against PID 0 traversal regressions.
        kill_process_group(0);

        let exe = std::env::current_exe().expect("current_exe");
        let parent = Command::new(exe)
            .args([
                "--exact",
                "fs::tests::process_tree_test_helper",
                "--nocapture",
            ])
            .env(TREE_ROLE_ENV, "parent")
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .spawn()
            .expect("spawn parent helper");

        let mut guard = CleanupGuard {
            parent: Some(parent),
            grandchild_handle: core::ptr::null_mut(),
        };
        let parent_pid = guard.parent.as_ref().unwrap().id();
        let stdout = guard.parent.as_mut().unwrap().stdout.take().expect("piped stdout");
        let mut reader = BufReader::new(stdout);
        let mut grandchild_pid = None;
        let mut line = String::new();
        while reader.read_line(&mut line).expect("read helper stdout") > 0 {
            if let Some(rest) = line.trim().strip_prefix("GRANDCHILD_PID=") {
                grandchild_pid = Some(rest.parse::<u32>().expect("valid grandchild pid"));
                break;
            }
            line.clear();
        }
        let grandchild_pid = grandchild_pid.expect("parent helper must report GRANDCHILD_PID");

        // Open a kernel handle before termination so PID reuse cannot alias the grandchild.
        // PROCESS_TERMINATE (0x0001) | SYNCHRONIZE (0x0010_0000) | PROCESS_QUERY_LIMITED_INFORMATION (0x1000)
        let grandchild_handle = unsafe { OpenProcess(0x0010_1001, 0, grandchild_pid) };
        assert!(
            !grandchild_handle.is_null(),
            "grandchild process {grandchild_pid} must be alive before kill_process_group"
        );
        guard.grandchild_handle = grandchild_handle;

        // Verify Toolhelp32 reports exact parent->child->grandchild links (confirming th32ParentProcessID offset).
        let processes = snapshot_process_parents().expect("Toolhelp32 snapshot");
        assert!(
            processes.contains(&(parent_pid, std::process::id())),
            "parent {parent_pid} missing expected parent {} in snapshot",
            std::process::id()
        );
        assert!(
            processes.contains(&(grandchild_pid, parent_pid)),
            "grandchild {grandchild_pid} missing expected parent {parent_pid} in snapshot"
        );

        // Both processes are alive prior to teardown.
        assert!(
            guard
                .parent
                .as_mut()
                .unwrap()
                .try_wait()
                .expect("try_wait parent")
                .is_none(),
            "parent process exited unexpectedly before kill_process_group"
        );
        const WAIT_OBJECT_0: u32 = 0;
        const WAIT_TIMEOUT: u32 = 258;
        assert_eq!(
            unsafe { WaitForSingleObject(guard.grandchild_handle, 0) },
            WAIT_TIMEOUT,
            "grandchild process exited unexpectedly before kill_process_group"
        );

        kill_process_group(parent_pid);

        // Descendant must be terminated by kill_process_group, not left alive.
        assert_eq!(
            unsafe { WaitForSingleObject(guard.grandchild_handle, 5_000) },
            WAIT_OBJECT_0,
            "grandchild process {grandchild_pid} remained alive after kill_process_group({parent_pid})"
        );
        let parent_status = guard
            .parent
            .as_mut()
            .unwrap()
            .wait()
            .expect("wait parent");
        assert!(
            !parent_status.success(),
            "parent process should have been terminated, got {parent_status}"
        );
    }
}
