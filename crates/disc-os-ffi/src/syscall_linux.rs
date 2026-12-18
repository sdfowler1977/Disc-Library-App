//! Thin safe wrapper for the Linux renameat2 syscall used by the stand-alone worker.
//! src/worker.rs is built with `rustc src/worker.rs`, so it includes this file by path.

use std::path::Path;

/// Atomically publish `part` as `end` without replacing an existing `end`
/// (renameat2 with AT_FDCWD and RENAME_NOREPLACE, syscall 316).
#[cfg(target_os = "linux")]
pub fn rename_noreplace_syscall(part: &Path, end: &Path) -> std::io::Result<()> {
    use std::ffi::CString;
    use std::os::unix::ffi::OsStrExt;
    extern "C" {
        fn syscall(n: i64, ...) -> i64;
    }
    let a = CString::new(part.as_os_str().as_bytes())
        .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidInput, e.to_string()))?;
    let b = CString::new(end.as_os_str().as_bytes())
        .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidInput, e.to_string()))?;
    // SAFETY: a and b are valid NUL-terminated C strings that stay alive for the call;
    // syscall 316 is renameat2 on the supported Linux targets and takes two dir fds, two path pointers and flags.
    if unsafe { syscall(316, -100i64, a.as_ptr(), -100i64, b.as_ptr(), 1i64) } != 0 {
        return Err(std::io::Error::last_os_error());
    }
    Ok(())
}
