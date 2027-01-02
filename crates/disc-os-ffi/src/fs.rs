//! Thin safe wrappers for OS filesystem, network share, shell-open, and process-group calls.

use std::path::Path;
/// Stable Windows file identity from an open handle, independent of path reuse.
#[cfg(windows)]
pub fn file_identity(file: &std::fs::File) -> Option<(u32, u64)> {
    use crate::win_kernel::{ByHandleFileInformation, GetFileInformationByHandle};
    use std::os::windows::io::AsRawHandle;

    let mut info = ByHandleFileInformation::zeroed();
    // SAFETY: the file remains open and `info` is a valid writable Win32 structure.
    if unsafe { GetFileInformationByHandle(file.as_raw_handle(), &mut info) } == 0 {
        return None;
    }
    Some((
        info.volume_serial_number,
        (u64::from(info.file_index_high) << 32) | u64::from(info.file_index_low),
    ))
}
#[cfg(any(windows, target_os = "linux"))]
use std::path::PathBuf;

/// Create a new output without following links in any component. The caller
/// chooses the output directory, but may not traverse out of it with "..".
pub fn create_exclusive_output(path: &Path) -> std::io::Result<std::fs::File> {
    use std::path::Component;
    if path.file_name().is_none() || path.components().any(|c| c == Component::ParentDir) {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidInput, "invalid output path or parent traversal",
        ));
    }
    create_output_at(path)
}

#[cfg(target_os = "linux")]
fn create_output_at(path: &Path) -> std::io::Result<std::fs::File> {
    use std::ffi::{c_char, c_int, CString};
    use std::fs::File;
    use std::io;
    use std::os::unix::{ffi::OsStrExt, io::{AsRawFd, FromRawFd}};
    use std::path::Component;

    extern "C" {
        fn openat(dir: c_int, name: *const c_char, flags: c_int, ...) -> c_int;
    }
    const AT_FDCWD: c_int = -100;
    const O_PATH: c_int = 0o10000000;
    const O_CLOEXEC: c_int = 0o2000000;
    const NEW_FILE: c_int = 0o1 | 0o100 | 0o200; // O_WRONLY | O_CREAT | O_EXCL
    #[cfg(target_arch = "aarch64")]
    const O_NOFOLLOW: c_int = 0o100000;
    #[cfg(not(target_arch = "aarch64"))]
    const O_NOFOLLOW: c_int = 0o400000;
    // Hold each parent descriptor until its child is open. A rename during
    // the walk cannot redirect a subsequent lookup through a replacement.
    let mut parent: Option<File> = None;
    let mut parts = path.components().peekable();
    while let Some(part) = parts.next() {
        if part == Component::CurDir {
            continue;
        }
        let dir = parent.as_ref().map_or(AT_FDCWD, AsRawFd::as_raw_fd);
        let name = CString::new(part.as_os_str().as_bytes())?;
        let leaf = parts.peek().is_none();
        let flags = O_CLOEXEC | O_NOFOLLOW | if leaf { NEW_FILE } else { O_PATH };
        // SAFETY: dir is a live descriptor or AT_FDCWD, name is terminated
        // and the creation mode is passed with the required promoted type.
        let fd = unsafe { openat(dir, name.as_ptr(), flags, 0o600u32) };
        if fd < 0 {
            return Err(io::Error::last_os_error());
        }
        // SAFETY: a successful openat transfers a fresh descriptor to us.
        let file = unsafe { File::from_raw_fd(fd) };
        if leaf {
            return Ok(file);
        }
        if !file.metadata()?.is_dir() {
            return Err(io::Error::new(io::ErrorKind::InvalidInput, "linked or invalid output directory"));
        }
        parent = Some(file);
    }
    Err(io::Error::new(io::ErrorKind::InvalidInput, "missing output filename"))
}

#[cfg(windows)]
fn create_output_at(path: &Path) -> std::io::Result<std::fs::File> {
    use std::fs::OpenOptions;
    use std::io;
    use std::os::windows::fs::{MetadataExt, OpenOptionsExt};
    use std::path::{Component, Prefix};
    let invalid = || io::Error::new(io::ErrorKind::InvalidInput, "invalid or linked output path");
    for part in path.components() {
        match part {
            Component::Prefix(p) if !matches!(p.kind(), Prefix::Disk(_) | Prefix::UNC(..)) => return Err(invalid()),
            Component::Normal(name) if name.to_string_lossy().contains(':') => return Err(invalid()),
            _ => {}
        }
    }
    let path = std::path::absolute(path)?;
    // Open the reparse points themselves, holding all directories without
    // FILE_SHARE_DELETE until the exclusive leaf creation finishes.
    let mut held = Vec::new();
    for dir in path.ancestors().skip(1).collect::<Vec<_>>().into_iter().rev() {
        if !dir.has_root() {
            continue;
        }
        let entry = OpenOptions::new().access_mode(0x80).share_mode(3)
            .custom_flags(0x02000000 | 0x00200000).open(dir)?;
        let meta = entry.metadata()?;
        if !meta.is_dir() || meta.file_attributes() & 0x400 != 0 {
            return Err(invalid());
        }
        held.push(entry);
    }
    OpenOptions::new().write(true).create_new(true).open(path)
}

#[cfg(not(any(windows, target_os = "linux")))]
fn create_output_at(_path: &Path) -> std::io::Result<std::fs::File> {
    Err(std::io::Error::new(std::io::ErrorKind::Unsupported, "exclusive output unavailable"))
}

/// Atomically publish part to end without replacing an existing file.
#[cfg(windows)]
pub fn publish_no_replace(part: &Path, end: &Path) -> Result<(), String> {
    atomic_move_no_replace(part, end).map_err(|e| e.to_string())
}

/// Set or clear the Windows hidden attribute (`FILE_ATTRIBUTE_HIDDEN`) on a file or directory.
#[cfg(windows)]
pub fn set_hidden_attribute(path: &Path, hidden: bool) -> Result<(), String> {
    use std::os::windows::ffi::OsStrExt;
    const INVALID_FILE_ATTRIBUTES: u32 = u32::MAX;
    const FILE_ATTRIBUTE_HIDDEN: u32 = 0x2;
    const FILE_ATTRIBUTE_NORMAL: u32 = 0x80;
    #[link(name = "kernel32")]
    extern "system" {
        fn GetFileAttributesW(name: *const u16) -> u32;
        fn SetFileAttributesW(name: *const u16, attrs: u32) -> i32;
    }
    let wide: Vec<u16> = path.as_os_str().encode_wide().chain([0]).collect();
    // SAFETY: wide is a NUL-terminated UTF-16 buffer valid for the duration of both calls.
    let current = unsafe { GetFileAttributesW(wide.as_ptr()) };
    if current == INVALID_FILE_ATTRIBUTES {
        return Err(std::io::Error::last_os_error().to_string());
    }
    let updated = if hidden {
        current | FILE_ATTRIBUTE_HIDDEN
    } else {
        let cleared = current & !FILE_ATTRIBUTE_HIDDEN;
        if cleared == 0 {
            FILE_ATTRIBUTE_NORMAL
        } else {
            cleared
        }
    };
    if unsafe { SetFileAttributesW(wide.as_ptr(), updated) } == 0 {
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

/// True when two existing paths refer to the exact same underlying file
/// (including hard links and equivalent volume/inode identities).
#[cfg(windows)]
pub fn same_file_identity(left: &Path, right: &Path) -> bool {
    crate::optical_burn::same_file_identity(left, right)
}

/// True when two existing paths refer to the exact same underlying file
/// (same device and inode).
#[cfg(unix)]
pub fn same_file_identity(left: &Path, right: &Path) -> bool {
    use std::os::unix::fs::MetadataExt;
    match (std::fs::metadata(left), std::fs::metadata(right)) {
        (Ok(a), Ok(b)) => a.dev() == b.dev() && a.ino() == b.ino(),
        _ => false,
    }
}

/// Atomically move `part` to `end` without replacing an existing file,
/// preserving structured `std::io::Error` kinds (`AlreadyExists` when `end`
/// exists, `Unsupported` when the target kernel or filesystem does not
/// support atomic no-replace moves).
#[cfg(windows)]
pub fn atomic_move_no_replace(part: &Path, end: &Path) -> std::io::Result<()> {
    use std::os::windows::ffi::OsStrExt;
    #[link(name = "kernel32")]
    extern "system" {
        fn MoveFileW(a: *const u16, b: *const u16) -> i32;
    }
    // MoveFileW does not automatically extend long paths like std::fs does.
    // Resolve just the existing parent to a verbatim local or UNC path. The
    // leaf may not exist yet, or may itself be a link that must not be followed.
    let wide = |p: &Path| -> std::io::Result<Vec<u16>> {
        let name = p.file_name().ok_or(std::io::ErrorKind::InvalidInput)?;
        let parent = p.parent().filter(|p| !p.as_os_str().is_empty()).unwrap_or(Path::new("."));
        let path = parent.canonicalize()?.join(name);
        let mut units: Vec<u16> = path.as_os_str().encode_wide().collect();
        if units.contains(&0) {
            return Err(std::io::ErrorKind::InvalidInput.into());
        }
        units.push(0);
        Ok(units)
    };
    let a = wide(part)?;
    let b = wide(end)?;
    // SAFETY: a and b are NUL-terminated UTF-16 buffers valid for the duration of MoveFileW.
    if unsafe { MoveFileW(a.as_ptr(), b.as_ptr()) } == 0 {
        return Err(std::io::Error::last_os_error());
    }
    Ok(())
}

/// Atomically move `part` to `end` without replacing an existing file (Linux).
///
/// Uses `renameat2(AT_FDCWD, part, AT_FDCWD, end, RENAME_NOREPLACE)`, which
/// works atomically even on filesystems without hard-link support (such as
/// FAT32/exFAT). Returns `ErrorKind::AlreadyExists` if `end` already exists
/// and `ErrorKind::Unsupported` if the kernel or filesystem rejects
/// `RENAME_NOREPLACE`.
#[cfg(target_os = "linux")]
pub fn atomic_move_no_replace(part: &Path, end: &Path) -> std::io::Result<()> {
    use std::{ffi::CString, os::unix::ffi::OsStrExt};
    extern "C" {
        fn renameat2(
            d1: i32,
            a: *const std::ffi::c_char,
            d2: i32,
            b: *const std::ffi::c_char,
            flags: u32,
        ) -> i32;
    }
    let a = CString::new(part.as_os_str().as_bytes())
        .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidInput, e))?;
    let b = CString::new(end.as_os_str().as_bytes())
        .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidInput, e))?;
    // SAFETY: a and b are valid NUL-terminated C strings; AT_FDCWD (-100) and RENAME_NOREPLACE (1) are valid constants.
    if unsafe { renameat2(-100, a.as_ptr(), -100, b.as_ptr(), 1) } == 0 {
        return Ok(());
    }
    let err = std::io::Error::last_os_error();
    if matches!(err.raw_os_error(), Some(22 | 38 | 95)) {
        return Err(std::io::Error::new(std::io::ErrorKind::Unsupported, err));
    }
    Err(err)
}

/// Atomically move `part` to `end` without replacing an existing file (macOS).
#[cfg(target_os = "macos")]
pub fn atomic_move_no_replace(part: &Path, end: &Path) -> std::io::Result<()> {
    use std::{ffi::CString, os::unix::ffi::OsStrExt};
    const RENAME_EXCL: u32 = 0x0000_0004;
    extern "C" {
        fn renamex_np(
            from: *const std::ffi::c_char,
            to: *const std::ffi::c_char,
            flags: u32,
        ) -> i32;
    }
    let a = CString::new(part.as_os_str().as_bytes())
        .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidInput, e))?;
    let b = CString::new(end.as_os_str().as_bytes())
        .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidInput, e))?;
    // SAFETY: a and b are valid NUL-terminated C strings; RENAME_EXCL (0x4) is a valid macOS renamex_np flag.
    if unsafe { renamex_np(a.as_ptr(), b.as_ptr(), RENAME_EXCL) } == 0 {
        return Ok(());
    }
    let err = std::io::Error::last_os_error();
    if matches!(err.raw_os_error(), Some(22 | 45 | 78)) {
        return Err(std::io::Error::new(std::io::ErrorKind::Unsupported, err));
    }
    Err(err)
}

/// Fallback declaration for other targets without a platform atomic no-replace move.
#[cfg(not(any(windows, target_os = "linux", target_os = "macos")))]
pub fn atomic_move_no_replace(_part: &Path, _end: &Path) -> std::io::Result<()> {
    Err(std::io::Error::new(
        std::io::ErrorKind::Unsupported,
        "atomic no-replace move is unsupported on this platform",
    ))
}

/// Query the operating system for whether `dir` treats file names as
/// case-sensitive.
///
/// Returns `Ok(Some(true))` when the directory distinguishes case,
/// `Ok(Some(false))` when it compares file names case-insensitively, and
/// `Ok(None)` when the platform or filesystem does not expose a direct
/// per-directory case-sensitivity attribute.
#[cfg(windows)]
pub fn directory_is_case_sensitive(dir: &Path) -> std::io::Result<Option<bool>> {
    use std::os::windows::ffi::OsStrExt;
    use crate::win_kernel::CloseHandle;

    const FILE_READ_ATTRIBUTES: u32 = 0x0080;
    const FILE_SHARE_READ: u32 = 0x0000_0001;
    const FILE_SHARE_WRITE: u32 = 0x0000_0002;
    const FILE_SHARE_DELETE: u32 = 0x0000_0004;
    const OPEN_EXISTING: u32 = 3;
    const FILE_FLAG_BACKUP_SEMANTICS: u32 = 0x0200_0000;
    const FILE_CASE_SENSITIVE_INFO: i32 = 23;
    const FILE_CS_FLAG_CASE_SENSITIVE_DIR: u32 = 0x0000_0001;
    const INVALID_HANDLE_VALUE: isize = -1;

    #[repr(C)]
    struct FileCaseSensitiveInfo {
        flags: u32,
    }

    #[link(name = "kernel32")]
    extern "system" {
        fn CreateFileW(
            file_name: *const u16,
            desired_access: u32,
            share_mode: u32,
            security_attributes: *mut core::ffi::c_void,
            creation_disposition: u32,
            flags_and_attributes: u32,
            template_file: isize,
        ) -> isize;

        fn GetFileInformationByHandleEx(
            file: *mut core::ffi::c_void,
            file_information_class: i32,
            file_information: *mut core::ffi::c_void,
            buffer_size: u32,
        ) -> i32;
    }

    let canonical = dir.canonicalize()?;
    let mut wide: Vec<u16> = canonical.as_os_str().encode_wide().collect();
    if wide.contains(&0) {
        return Err(std::io::ErrorKind::InvalidInput.into());
    }
    wide.push(0);

    // SAFETY: `wide` is a NUL-terminated UTF-16 path; the returned handle is
    // closed unconditionally below when valid.
    let handle = unsafe {
        CreateFileW(
            wide.as_ptr(),
            FILE_READ_ATTRIBUTES,
            FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
            core::ptr::null_mut(),
            OPEN_EXISTING,
            FILE_FLAG_BACKUP_SEMANTICS,
            0,
        )
    };
    if handle == 0 || handle == INVALID_HANDLE_VALUE {
        return Err(std::io::Error::last_os_error());
    }

    let handle_ptr = handle as *mut core::ffi::c_void;
    let mut info = FileCaseSensitiveInfo { flags: 0 };
    // SAFETY: `handle_ptr` is an open directory handle and `info` has size 4
    // bytes matching `FILE_CASE_SENSITIVE_INFO`.
    let ok = unsafe {
        GetFileInformationByHandleEx(
            handle_ptr,
            FILE_CASE_SENSITIVE_INFO,
            (&mut info as *mut FileCaseSensitiveInfo).cast::<core::ffi::c_void>(),
            core::mem::size_of::<FileCaseSensitiveInfo>() as u32,
        )
    };
    // SAFETY: `handle_ptr` was returned by `CreateFileW` above and is closed once.
    unsafe {
        let _ = CloseHandle(handle_ptr);
    }
    if ok != 0 {
        return Ok(Some((info.flags & FILE_CS_FLAG_CASE_SENSITIVE_DIR) != 0));
    }
    Ok(None)
}

/// Query the operating system for whether `dir` treats file names as
/// case-sensitive (macOS).
#[cfg(target_os = "macos")]
pub fn directory_is_case_sensitive(dir: &Path) -> std::io::Result<Option<bool>> {
    use std::{ffi::CString, os::unix::ffi::OsStrExt};
    const PC_CASE_SENSITIVE: i32 = 11;
    extern "C" {
        fn pathconf(path: *const std::ffi::c_char, name: i32) -> std::ffi::c_long;
    }
    let c_path = CString::new(dir.as_os_str().as_bytes())
        .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidInput, e))?;
    // SAFETY: `c_path` is a valid NUL-terminated path string.
    let value = unsafe { pathconf(c_path.as_ptr(), PC_CASE_SENSITIVE) };
    if value < 0 {
        Ok(None)
    } else {
        Ok(Some(value != 0))
    }
}

/// Query the operating system for whether `dir` treats file names as
/// case-sensitive (platforms without a direct per-directory attribute query).
#[cfg(not(any(windows, target_os = "macos")))]
pub fn directory_is_case_sensitive(_dir: &Path) -> std::io::Result<Option<bool>> {
    Ok(None)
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

/// Open only directories through the desktop's folder API.
#[cfg(windows)]
pub fn shell_open_folder(_hwnd: isize, path: &Path) -> Result<(), String> {
    use std::{ffi::c_void, os::windows::ffi::OsStrExt};
    #[link(name = "shell32")]
    extern "system" {
        fn ILCreateFromPathW(path: *const u16) -> *mut c_void;
        fn ILFree(item: *mut c_void);
        fn SHOpenFolderAndSelectItems(folder: *const c_void, count: u32,
            children: *const *const c_void, flags: u32) -> i32;
    }
    if !path.is_dir() {
        return Err("Expected a directory".into());
    }
    let wide: Vec<u16> = path.as_os_str().encode_wide().chain([0]).collect();
    // SAFETY: wide is terminated and the absolute item list remains alive
    // throughout the synchronous call. Zero children opens the folder itself.
    unsafe {
        let item = ILCreateFromPathW(wide.as_ptr());
        if item.is_null() { return Err("Cannot resolve folder".into()); }
        let result = SHOpenFolderAndSelectItems(item, 0, std::ptr::null(), 0);
        ILFree(item);
        if result < 0 { return Err(format!("Cannot open folder ({result:#x})")); }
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

    pub(crate) fn notification(title: &str, message: &str, sound: bool) -> Vec<u8> {
        let mut body = Vec::new();
        push_dbus_string(&mut body, "Disc Library");
        body.extend_from_slice(&0u32.to_le_bytes()); // new notification
        push_dbus_string(&mut body, "");
        push_dbus_string(&mut body, title);
        push_dbus_string(&mut body, message);
        pad_to(&mut body, 4);
        body.extend_from_slice(&0u32.to_le_bytes()); // no actions

        // The length of a{sv} excludes the padding before its first entry.
        let size = body.len();
        body.extend_from_slice(&0u32.to_le_bytes());
        pad_to(&mut body, 8);
        let start = body.len();
        if sound {
            push_dbus_string(&mut body, "sound-name");
            body.extend_from_slice(&[1, b's', 0]);
            push_dbus_string(&mut body, "complete");
        } else {
            push_dbus_string(&mut body, "suppress-sound");
            body.extend_from_slice(&[1, b'b', 0]);
            pad_to(&mut body, 4);
            body.extend_from_slice(&1u32.to_le_bytes());
        }
        let length = (body.len() - start) as u32;
        body[size..size + 4].copy_from_slice(&length.to_le_bytes());
        pad_to(&mut body, 4);
        body.extend_from_slice(&(-1i32).to_le_bytes()); // desktop's expiry policy
        const SERVICE: &str = "org.freedesktop.Notifications";
        build_method_call(2, "/org/freedesktop/Notifications", SERVICE, "Notify",
            SERVICE, Some("susssasa{sv}i"), &body)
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
    use std::os::unix::ffi::OsStrExt;
    let canonical = path.canonicalize().map_err(|e| e.to_string())?;
    let uri = linux_dbus::encode_file_uri(canonical.as_os_str().as_bytes());
    desktop_request(&linux_dbus::build_show_folders_message(2, &uri), std::time::Duration::from_secs(5))
        .map(|_| ())
        .map_err(|e| format!("Cannot open folder: {e}"))
}

#[cfg(target_os = "linux")]
pub(crate) fn desktop_notification(title: &str, message: &str, sound: bool, timeout: std::time::Duration) -> Result<(), String> {
    let reply = desktop_request(&linux_dbus::notification(title, message, sound), timeout)?;
    // Notify returns the server-assigned nonzero uint32 identifier.
    if reply.len() != 4 || reply == [0; 4] {
        return Err("Missing desktop notification identifier".into());
    }
    Ok(())
}

#[cfg(target_os = "linux")]
fn desktop_request(request: &[u8], timeout: std::time::Duration) -> Result<Vec<u8>, String> {
    use linux_dbus::{
        build_hello_message, encode_external_auth,
        extract_reply_serial, parse_fixed_header, parse_session_address, DbusUnixTarget,
    };
    use std::io::{BufRead, BufReader, Read, Write};
    use std::os::linux::net::SocketAddrExt;
    use std::os::unix::net::{SocketAddr, UnixStream};
    let target = std::env::var("DBUS_SESSION_BUS_ADDRESS")
        .ok()
        .and_then(|v| parse_session_address(&v))
        .or_else(|| {
            std::env::var("XDG_RUNTIME_DIR")
                .ok()
                .map(|d| DbusUnixTarget::Path(format!("{}/bus", d.trim_end_matches('/'))))
        })
        .ok_or_else(|| {
            "desktop session D-Bus address is unavailable".to_owned()
        })?;

    let mut stream = match target {
        DbusUnixTarget::Path(p) => UnixStream::connect(&p),
        DbusUnixTarget::Abstract(name) => {
            let addr = SocketAddr::from_abstract_name(name.as_bytes())
                .map_err(|e| format!("invalid abstract bus address: {e}"))?;
            UnixStream::connect_addr(&addr)
        }
    }
    .map_err(|e| format!("session D-Bus unavailable ({e})"))?;

    let started = std::time::Instant::now();
    stream.set_read_timeout(Some(timeout)).map_err(|e| e.to_string())?;
    stream.set_write_timeout(Some(timeout)).map_err(|e| e.to_string())?;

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
        .map_err(|e| format!("D-Bus auth send failed ({e})"))?;
    let mut reader = BufReader::new(
        stream
            .try_clone()
            .map_err(|e| format!("socket clone failed ({e})"))?,
    );
    let mut line = String::new();
    reader
        .read_line(&mut line)
        .map_err(|e| format!("D-Bus auth reply failed ({e})"))?;
    if !line.starts_with("OK ") {
        return Err(format!(
            "D-Bus authentication refused ({})",
            line.trim()
        ));
    }
    stream
        .write_all(b"BEGIN\r\n")
        .map_err(|e| format!("D-Bus BEGIN failed ({e})"))?;

    let read_reply_for = |reader: &mut BufReader<UnixStream>, expected_serial: u32| -> Result<Vec<u8>, String> {
        while started.elapsed() < timeout {
            reader.get_ref().set_read_timeout(Some(timeout.saturating_sub(started.elapsed()))).map_err(|e| e.to_string())?;
            let mut fixed = [0u8; 16];
            reader
                .read_exact(&mut fixed)
                .map_err(|e| format!("D-Bus reply header failed ({e})"))?;
            let hdr = parse_fixed_header(&fixed)?;
            if hdr.fields_len > 1_048_576 || hdr.body_len > 1_048_576 {
                return Err("oversized D-Bus reply".into());
            }
            let padded_fields = (hdr.fields_len + 7) & !7;
            let mut fields = vec![0u8; padded_fields];
            if padded_fields > 0 {
                reader
                    .read_exact(&mut fields)
                    .map_err(|e| format!("D-Bus header fields failed ({e})"))?;
            }
            let mut body = vec![0u8; hdr.body_len];
            if hdr.body_len > 0 {
                reader
                    .read_exact(&mut body)
                    .map_err(|e| format!("D-Bus reply body failed ({e})"))?;
            }
            let reply_serial = extract_reply_serial(&fields[..hdr.fields_len], hdr.little_endian);
            if reply_serial != Some(expected_serial) {
                continue;
            }
            return match hdr.msg_type {
                2 => Ok(body), // METHOD_RETURN
                3 => Err("desktop service returned an error".into()),
                other => Err(format!("unexpected D-Bus reply type {other}")),
            };
        }
        Err("timed out waiting for desktop reply".into())
    };

    let hello = build_hello_message(1);
    stream
        .write_all(&hello)
        .map_err(|e| format!("D-Bus Hello failed ({e})"))?;
    read_reply_for(&mut reader, 1)?;

    stream
        .write_all(request)
        .map_err(|e| format!("desktop request failed ({e})"))?;
    read_reply_for(&mut reader, 2)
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
mod shutdown_wait {
    use super::SHUTDOWN_REQUESTED;
    use std::ffi::{c_int, c_short, c_void};
    use std::sync::atomic::{AtomicI32, Ordering};
    use std::sync::Once;
    use std::time::{Duration, Instant};

    /// POSIX `<fcntl.h>` file descriptor/status flag commands.
    const F_GETFD: c_int = 1;
    const F_SETFD: c_int = 2;
    const FD_CLOEXEC: c_int = 1;
    const F_GETFL: c_int = 3;
    const F_SETFL: c_int = 4;
    /// Linux/POSIX `<fcntl.h>` non-blocking flag (`O_NONBLOCK = 0o4000` on Linux x86_64/aarch64).
    #[cfg(target_os = "linux")]
    const O_NONBLOCK: c_int = 0o4000;
    #[cfg(not(target_os = "linux"))]
    const O_NONBLOCK: c_int = 0x0004;
    /// POSIX `<poll.h>` readable event mask (`POLLIN = 0x0001`).
    const POLLIN: c_short = 0x0001;

    #[repr(C)]
    struct PollFd {
        fd: c_int,
        events: c_short,
        revents: c_short,
    }

    extern "C" {
        fn pipe(fds: *mut c_int) -> c_int;
        fn fcntl(fd: c_int, cmd: c_int, ...) -> c_int;
        fn write(fd: c_int, buf: *const c_void, count: usize) -> isize;
        fn poll(fds: *mut PollFd, nfds: usize, timeout: c_int) -> c_int;
    }

    static PIPE_INIT: Once = Once::new();
    static PIPE_READ: AtomicI32 = AtomicI32::new(-1);
    static PIPE_WRITE: AtomicI32 = AtomicI32::new(-1);

    pub(super) fn ensure_pipe() -> Option<c_int> {
        PIPE_INIT.call_once(|| {
            let mut fds = [-1 as c_int; 2];
            // SAFETY: `fds` is a writable 2-element array for `pipe(2)`.
            if unsafe { pipe(fds.as_mut_ptr()) } == 0 {
                for fd in fds {
                    // SAFETY: each descriptor is open and valid; set FD_CLOEXEC and O_NONBLOCK.
                    unsafe {
                        let fd_flags = fcntl(fd, F_GETFD);
                        if fd_flags >= 0 {
                            let _ = fcntl(fd, F_SETFD, fd_flags | FD_CLOEXEC);
                        }
                        let fl_flags = fcntl(fd, F_GETFL);
                        if fl_flags >= 0 {
                            let _ = fcntl(fd, F_SETFL, fl_flags | O_NONBLOCK);
                        }
                    }
                }
                PIPE_READ.store(fds[0], Ordering::Release);
                PIPE_WRITE.store(fds[1], Ordering::Release);
                if SHUTDOWN_REQUESTED.load(Ordering::SeqCst) {
                    signal_async_safe();
                }
            }
        });
        let rfd = PIPE_READ.load(Ordering::Acquire);
        (rfd >= 0).then_some(rfd)
    }

    /// Async-signal-safe wakeup: writes one byte to the non-blocking self-pipe.
    /// `write(2)` is POSIX.1-2008 async-signal-safe.
    pub(super) fn signal_async_safe() {
        let wfd = PIPE_WRITE.load(Ordering::Acquire);
        if wfd >= 0 {
            let byte: u8 = 1;
            // SAFETY: `wfd` is a process-lifetime non-blocking pipe write descriptor
            // and `byte` is a valid 1-byte buffer.
            unsafe {
                let _ = write(wfd, (&byte as *const u8).cast(), 1);
            }
        }
    }

    pub(super) fn wait_timeout(duration: Duration) -> bool {
        if SHUTDOWN_REQUESTED.load(Ordering::SeqCst) {
            return true;
        }
        let Some(rfd) = ensure_pipe() else {
            if !duration.is_zero() {
                std::thread::sleep(duration);
            }
            return SHUTDOWN_REQUESTED.load(Ordering::SeqCst);
        };
        let deadline = Instant::now() + duration;
        loop {
            if SHUTDOWN_REQUESTED.load(Ordering::SeqCst) {
                return true;
            }
            let remaining = deadline.saturating_duration_since(Instant::now());
            if remaining.is_zero() {
                return SHUTDOWN_REQUESTED.load(Ordering::SeqCst);
            }
            // POSIX `poll(2)` accepts `int timeout >= 0` (`0..=i32::MAX` ms);
            // negative values request an infinite wait.
            let timeout_ms = i32::try_from(remaining.as_millis()).unwrap_or(i32::MAX);
            let mut pfd = PollFd {
                fd: rfd,
                events: POLLIN,
                revents: 0,
            };
            // SAFETY: `pfd` is a single valid `pollfd` entry for `poll(2)`.
            let rc = unsafe { poll(&mut pfd, 1, timeout_ms) };
            if rc > 0 || SHUTDOWN_REQUESTED.load(Ordering::SeqCst) {
                return SHUTDOWN_REQUESTED.load(Ordering::SeqCst);
            }
            if rc == 0 {
                return SHUTDOWN_REQUESTED.load(Ordering::SeqCst);
            }
            if std::io::Error::last_os_error().kind() != std::io::ErrorKind::Interrupted {
                return SHUTDOWN_REQUESTED.load(Ordering::SeqCst);
            }
        }
    }
}

#[cfg(unix)]
extern "C" fn handle_unix_shutdown_signal(_sig: i32) {
    SHUTDOWN_REQUESTED.store(true, std::sync::atomic::Ordering::SeqCst);
    shutdown_wait::signal_async_safe();
}

/// Request process-wide cooperative shutdown and wake any threads waiting on
/// shutdown-aware synchronization primitives (such as NPU mutex acquisition or
/// in-flight NPU driver waits).
#[cfg(unix)]
pub fn request_shutdown() {
    SHUTDOWN_REQUESTED.store(true, std::sync::atomic::Ordering::SeqCst);
    let _ = shutdown_wait::ensure_pipe();
    shutdown_wait::signal_async_safe();
}

/// Returns the non-blocking read descriptor of the process shutdown self-pipe
/// for multiplexing with `poll(2)`.
#[cfg(unix)]
pub(crate) fn shutdown_poll_fd() -> Option<std::ffi::c_int> {
    shutdown_wait::ensure_pipe()
}

/// Install a process-wide async-signal-safe termination handler for SIGINT and SIGTERM
/// so long-running modes (`--serve`, GUI) can run clean exit hooks (such as saving
/// projector layouts) before terminating.
#[cfg(unix)]
pub fn install_shutdown_handler() {
    use std::sync::Once;
    static INSTALLED: Once = Once::new();
    INSTALLED.call_once(|| {
        let _ = shutdown_wait::ensure_pipe();
        use crate::stop_signal::signal;
        const SIGINT: i32 = 2;
        const SIGTERM: i32 = 15;
        // SAFETY: handle_unix_shutdown_signal only executes an async-signal-safe
        // atomic store and non-blocking `write(2)` to the shutdown self-pipe.
        unsafe {
            signal(
                SIGINT,
                handle_unix_shutdown_signal as extern "C" fn(i32) as *const () as usize,
            );
            signal(
                SIGTERM,
                handle_unix_shutdown_signal as extern "C" fn(i32) as *const () as usize,
            );
        }
    });
}

#[cfg(windows)]
mod shutdown_wait {
    use super::SHUTDOWN_REQUESTED;
    use std::ffi::c_void;
    use std::ptr::{null, null_mut};
    use std::sync::atomic::Ordering;
    use std::sync::OnceLock;
    use std::time::Duration;

    /// Win32 `INFINITE` sentinel (`0xFFFF_FFFF`) from `<winbase.h>`.
    const WIN32_INFINITE: u32 = 0xFFFF_FFFF;

    #[link(name = "kernel32")]
    extern "system" {
        fn CreateEventW(
            attrs: *mut c_void,
            manual_reset: i32,
            initial_state: i32,
            name: *const u16,
        ) -> *mut c_void;
        fn SetEvent(handle: *mut c_void) -> i32;
        fn WaitForSingleObject(handle: *mut c_void, millis: u32) -> u32;
    }

    struct ShutdownEvent(*mut c_void);
    // SAFETY: Win32 kernel event handles are thread-safe and live for process lifetime.
    unsafe impl Send for ShutdownEvent {}
    unsafe impl Sync for ShutdownEvent {}

    static EVENT: OnceLock<ShutdownEvent> = OnceLock::new();

    pub(super) fn event_handle() -> Option<*mut c_void> {
        let handle = EVENT
            .get_or_init(|| {
                let initial = i32::from(SHUTDOWN_REQUESTED.load(Ordering::SeqCst));
                // SAFETY: manual-reset anonymous event with default security attributes.
                let raw = unsafe { CreateEventW(null_mut(), 1, initial, null()) };
                ShutdownEvent(raw)
            })
            .0;
        if handle.is_null() {
            return None;
        }
        if SHUTDOWN_REQUESTED.load(Ordering::SeqCst) {
            // SAFETY: `handle` is a live process-lifetime Win32 event handle.
            unsafe {
                let _ = SetEvent(handle);
            }
        }
        Some(handle)
    }

    pub(super) fn signal() {
        if let Some(ev) = EVENT.get() {
            if !ev.0.is_null() {
                // SAFETY: `ev.0` is a live process-lifetime Win32 event handle.
                unsafe {
                    let _ = SetEvent(ev.0);
                }
            }
        }
    }

    pub(super) fn wait_timeout(duration: Duration) -> bool {
        if SHUTDOWN_REQUESTED.load(Ordering::SeqCst) {
            return true;
        }
        if let Some(handle) = event_handle() {
            // Stay strictly below Win32 `INFINITE` (`0xFFFF_FFFF`) for bounded waits.
            let millis = u32::try_from(duration.as_millis())
                .map(|ms| ms.min(WIN32_INFINITE - 1))
                .unwrap_or(WIN32_INFINITE - 1);
            // SAFETY: `handle` is a live process-lifetime Win32 event handle.
            unsafe {
                let _ = WaitForSingleObject(handle, millis);
            }
        } else if !duration.is_zero() {
            std::thread::sleep(duration);
        }
        SHUTDOWN_REQUESTED.load(Ordering::SeqCst)
    }
}

/// Request process-wide cooperative shutdown and wake any threads waiting on
/// shutdown-aware synchronization primitives.
#[cfg(windows)]
pub fn request_shutdown() {
    SHUTDOWN_REQUESTED.store(true, std::sync::atomic::Ordering::SeqCst);
    shutdown_wait::signal();
}

/// Returns the manual-reset Win32 Event handle signaled when process shutdown
/// is requested, suitable for `WaitForMultipleObjects`.
#[cfg(windows)]
pub(crate) fn shutdown_event_handle() -> Option<*mut core::ffi::c_void> {
    shutdown_wait::event_handle()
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
        let _ = shutdown_wait::event_handle();
        #[link(name = "kernel32")]
        extern "system" {
            fn SetConsoleCtrlHandler(
                handler: unsafe extern "system" fn(u32) -> i32,
                add: i32,
            ) -> i32;
        }
        // SAFETY: handle_win_ctrl_event sets an atomic boolean, signals the
        // manual-reset shutdown event, and returns TRUE (1).
        unsafe {
            SetConsoleCtrlHandler(handle_win_ctrl_event, 1);
        }
    });
}

#[cfg(not(any(unix, windows)))]
pub fn request_shutdown() {
    SHUTDOWN_REQUESTED.store(true, std::sync::atomic::Ordering::SeqCst);
}

#[cfg(not(any(unix, windows)))]
pub fn install_shutdown_handler() {}

/// Sleep for up to `duration`, waking immediately if process shutdown is
/// requested. Returns `true` if shutdown has been requested.
pub fn wait_for_shutdown_timeout(duration: std::time::Duration) -> bool {
    #[cfg(any(unix, windows))]
    {
        shutdown_wait::wait_timeout(duration)
    }
    #[cfg(not(any(unix, windows)))]
    {
        if shutdown_requested() {
            return true;
        }
        if !duration.is_zero() {
            std::thread::sleep(duration);
        }
        shutdown_requested()
    }
}

/// Extract a NUL-terminated UTF-16 drive prefix (`[drive, ':', 0]`) from a
/// Windows directory path such as `C:\Windows`.
#[cfg(any(windows, test))]
fn windows_drive_prefix_utf16(win_dir: &[u16]) -> Option<[u16; 3]> {
    if win_dir.len() < 2 || win_dir[1] != u16::from(b':') {
        return None;
    }
    let drive = win_dir[0];
    if (u16::from(b'A')..=u16::from(b'Z')).contains(&drive)
        || (u16::from(b'a')..=u16::from(b'z')).contains(&drive)
    {
        Some([drive, u16::from(b':'), 0])
    } else {
        None
    }
}

/// Ensure baseline Windows system environment variables (`SystemRoot`,
/// `WINDIR`, and `SystemDrive`) are populated from the Windows kernel
/// directory when this process was launched with a stripped environment
/// (for example `Command::env_clear()`).
///
/// Win32 networking (`ws2_32.dll` / Winsock2) expands `%SystemRoot%\system32\...`
/// from registry protocol-provider paths via `ExpandEnvironmentStringsW`; when
/// `SystemRoot` is absent, socket creation fails with `WSAEPROVIDERFAILEDINIT`
/// (10106) and headless `--serve` exits before printing its endpoint banner.
#[cfg(windows)]
pub fn ensure_system_env() {
    #[link(name = "kernel32")]
    extern "system" {
        fn GetSystemWindowsDirectoryW(lp_buffer: *mut u16, u_size: u32) -> u32;
        fn GetWindowsDirectoryW(lp_buffer: *mut u16, u_size: u32) -> u32;
        fn GetEnvironmentVariableW(
            lp_name: *const u16,
            lp_buffer: *mut u16,
            n_size: u32,
        ) -> u32;
        fn SetEnvironmentVariableW(lp_name: *const u16, lp_value: *const u16) -> i32;
    }

    fn to_wide(s: &str) -> Vec<u16> {
        s.encode_utf16().chain(std::iter::once(0)).collect()
    }

    fn env_is_set(name_w: &[u16]) -> bool {
        let mut probe = [0u16; 32];
        // SAFETY: `name_w` is NUL-terminated UTF-16 and `probe` holds 32 elements.
        let len = unsafe {
            GetEnvironmentVariableW(name_w.as_ptr(), probe.as_mut_ptr(), probe.len() as u32)
        } as usize;
        if len == 0 {
            return false;
        }
        if len >= probe.len() {
            return true;
        }
        probe[..len]
            .iter()
            .any(|&ch| ch != u16::from(b' ') && ch != u16::from(b'\t'))
    }

    fn query_windows_dir() -> Option<Vec<u16>> {
        fn query_with(f: unsafe extern "system" fn(*mut u16, u32) -> u32) -> Option<Vec<u16>> {
            let mut buf = vec![0u16; 260];
            // SAFETY: `buf` is a writable UTF-16 buffer of `buf.len()` elements.
            let mut len = unsafe { f(buf.as_mut_ptr(), buf.len() as u32) } as usize;
            if len == 0 {
                return None;
            }
            if len >= buf.len() {
                buf.resize(len + 1, 0);
                // SAFETY: `buf` was resized to at least `len + 1` elements.
                len = unsafe { f(buf.as_mut_ptr(), buf.len() as u32) } as usize;
                if len == 0 || len >= buf.len() {
                    return None;
                }
            }
            buf.truncate(len);
            buf.push(0);
            Some(buf)
        }
        query_with(GetSystemWindowsDirectoryW).or_else(|| query_with(GetWindowsDirectoryW))
    }

    let system_root_key = to_wide("SystemRoot");
    let windir_key = to_wide("WINDIR");
    let system_drive_key = to_wide("SystemDrive");
    let need_system_root = !env_is_set(&system_root_key);
    let need_windir = !env_is_set(&windir_key);
    let need_system_drive = !env_is_set(&system_drive_key);
    if !need_system_root && !need_windir && !need_system_drive {
        return;
    }
    let Some(win_dir_w) = query_windows_dir() else {
        return;
    };
    if need_system_root {
        // SAFETY: Both pointers are valid NUL-terminated UTF-16 strings.
        unsafe {
            let _ = SetEnvironmentVariableW(system_root_key.as_ptr(), win_dir_w.as_ptr());
        }
    }
    if need_windir {
        // SAFETY: Both pointers are valid NUL-terminated UTF-16 strings.
        unsafe {
            let _ = SetEnvironmentVariableW(windir_key.as_ptr(), win_dir_w.as_ptr());
        }
    }
    if need_system_drive {
        if let Some(drive_w) = windows_drive_prefix_utf16(&win_dir_w) {
            // SAFETY: Both pointers are valid NUL-terminated UTF-16 strings.
            unsafe {
                let _ = SetEnvironmentVariableW(system_drive_key.as_ptr(), drive_w.as_ptr());
            }
        }
    }
}

/// No-op outside Windows; POSIX socket APIs do not expand `%SystemRoot%`.
#[cfg(not(windows))]
pub fn ensure_system_env() {}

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

#[cfg(test)]
mod dbus_tests {
    #[test]
    fn job_notifications_encode_sound_hints_and_aligned_empty_actions() {
        for (sound, hint) in [(true, "sound-name"), (false, "suppress-sound")] {
            let msg = notification("Conversion finished", "Title &amp; chapter", sound);
            let header = parse_fixed_header(&msg[..16].try_into().unwrap()).unwrap();
            let start = 16 + (header.fields_len + 7) / 8 * 8;
            let body = &msg[start..];
            assert_eq!(header.body_len, body.len());
            assert!(msg.windows(13).any(|w|w==b"susssasa{sv}i"));
            assert!(body.windows(hint.len()).any(|w| w == hint.as_bytes()));
            let read = |i| u32::from_le_bytes(body[i..i+4].try_into().unwrap()) as usize;
            let after_string = |i| (i + 5 + read(i) + 3) & !3;
            let mut at = after_string(0);
            assert_eq!(read(at), 0);
            at += 4;
            for _ in 0..3 { at = after_string(at); }
            assert_eq!(read(at), 0);
            let bytes = read(at + 4);
            let first = (at + 15) & !7;
            assert_eq!((first + bytes + 3) & !3, body.len() - 4);
            assert_eq!(read(first), hint.len());
            if sound {
                assert!(body.windows(8).any(|w|w==b"complete"));
            } else {
                assert_eq!(read(body.len() - 8), 1);
            }
        }
    }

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

#[cfg(test)]
mod atomic_move_tests {
    use super::atomic_move_no_replace;

    #[test]
    fn atomic_move_no_replace_moves_atomically_and_refuses_overwrite() {
        let dir = std::env::temp_dir().join(format!(
            "disc-os-ffi-atomic-move-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir_all(&dir).expect("create temp test dir");
        let staging_a = dir.join(".clip.staging-a.tmp");
        let dest = dir.join("clip.dclip");
        std::fs::write(&staging_a, b"DLC1-complete-payload").expect("write staging A");

        atomic_move_no_replace(&staging_a, &dest).expect("atomic move into free destination");
        assert!(!staging_a.exists(), "staging file must be moved away");
        assert_eq!(
            std::fs::read(&dest).expect("read destination"),
            b"DLC1-complete-payload"
        );

        let staging_b = dir.join(".clip.staging-b.tmp");
        std::fs::write(&staging_b, b"DLC1-replacement-attempt").expect("write staging B");
        let err = atomic_move_no_replace(&staging_b, &dest)
            .expect_err("atomic move must refuse overwriting existing destination");
        assert_eq!(err.kind(), std::io::ErrorKind::AlreadyExists);
        assert_eq!(
            std::fs::read(&dest).expect("existing destination must remain intact"),
            b"DLC1-complete-payload"
        );
        assert!(
            staging_b.exists(),
            "failed atomic move leaves staging file for caller cleanup"
        );

        let _ = std::fs::remove_dir_all(&dir);
    }
}

#[cfg(test)]
mod system_env_tests {
    use super::{ensure_system_env, windows_drive_prefix_utf16};

    fn wide(s: &str) -> Vec<u16> {
        s.encode_utf16().chain(std::iter::once(0)).collect()
    }

    #[test]
    fn windows_drive_prefix_extracts_ascii_drive_and_rejects_other_paths() {
        assert_eq!(
            windows_drive_prefix_utf16(&wide(r"C:\Windows")),
            Some([u16::from(b'C'), u16::from(b':'), 0])
        );
        assert_eq!(
            windows_drive_prefix_utf16(&wide(r"d:\WinNT")),
            Some([u16::from(b'd'), u16::from(b':'), 0])
        );
        assert_eq!(windows_drive_prefix_utf16(&wide(r"\\server\share")), None);
        assert_eq!(windows_drive_prefix_utf16(&wide("/usr/bin")), None);
        assert_eq!(windows_drive_prefix_utf16(&wide("")), None);
        assert_eq!(windows_drive_prefix_utf16(&wide("1:\\Windows")), None);
    }

    #[test]
    fn ensure_system_env_is_safe_and_idempotent() {
        ensure_system_env();
        ensure_system_env();
        #[cfg(windows)]
        {
            for key in ["SystemRoot", "WINDIR", "SystemDrive"] {
                let val = std::env::var_os(key).unwrap_or_default();
                assert!(!val.is_empty(), "{key} must be populated after ensure_system_env");
            }
            let listener = std::net::TcpListener::bind("127.0.0.1:0")
                .expect("loopback socket binds once system environment is populated");
            assert_ne!(listener.local_addr().unwrap().port(), 0);
        }
    }
}
