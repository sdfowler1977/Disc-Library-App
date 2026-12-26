//! Thin safe wrappers for Windows optical drive enumeration and MCI eject.

#[cfg(windows)]
pub struct OpticalDriveInfo {
    pub root: std::path::PathBuf,
    pub mounted: bool,
    pub label: String,
    pub serial: u32,
}

#[cfg(windows)]
pub fn enumerate_optical_drives() -> Vec<OpticalDriveInfo> {
    #[link(name = "kernel32")]
    extern "system" {
        fn GetLogicalDrives() -> u32;
        fn GetDriveTypeW(p: *const u16) -> u32;
        fn GetVolumeInformationW(
            p: *const u16,
            l: *mut u16,
            n: u32,
            s: *mut u32,
            m: usize,
            f: usize,
            a: usize,
            b: u32,
        ) -> i32;
        fn SetThreadErrorMode(m: u32, p: *mut u32) -> i32;
    }
    let mut out = Vec::new();
    let mut old = 0u32;
    // SAFETY: SEM_FAILCRITICALERRORS (1) suppresses missing-media dialogs for this thread; old receives the prior mode.
    unsafe { SetThreadErrorMode(1, &mut old) };
    // SAFETY: GetLogicalDrives takes no pointers and returns a bitmask of drive letters.
    let mask = unsafe { GetLogicalDrives() };
    for i in 0..26 {
        if mask & (1 << i) == 0 {
            continue;
        }
        let w = [65 + i, 58, 92, 0].map(|x| x as u16);
        // SAFETY: w is a NUL-terminated UTF-16 root path like "D:\".
        if unsafe { GetDriveTypeW(w.as_ptr()) } != 5 {
            continue;
        }
        let root: std::path::PathBuf = String::from_utf16_lossy(&w[..3]).into();
        let mut l = [0u16; 261];
        let mut serial = 0u32;
        // SAFETY: w is NUL-terminated, l has length 261, serial is a valid out-pointer, and 0 passes NULL for unused optional outputs.
        let mounted =
            unsafe { GetVolumeInformationW(w.as_ptr(), l.as_mut_ptr(), 261, &mut serial, 0, 0, 0, 0) }
                != 0;
        let label = if mounted {
            String::from_utf16_lossy(&l[..l.iter().position(|&c| c == 0).unwrap_or(260)])
        } else {
            String::new()
        };
        out.push(OpticalDriveInfo {
            root,
            mounted,
            label,
            serial,
        });
    }
    // SAFETY: Restores the previous thread error mode saved above.
    unsafe { SetThreadErrorMode(old, std::ptr::null_mut()) };
    out
}

#[cfg(windows)]
pub fn mci_send_string(command: &str) -> u32 {
    #[link(name = "winmm")]
    extern "system" {
        fn mciSendStringW(c: *const u16, a: usize, b: u32, w: usize) -> u32;
    }
    let w: Vec<u16> = command.encode_utf16().chain([0]).collect();
    // SAFETY: w is a NUL-terminated UTF-16 command string and return buffer length is 0 (NULL buffer).
    unsafe { mciSendStringW(w.as_ptr(), 0, 0, 0) }
}

/// Eject a Linux optical drive natively via kernel `umount2` and CD-ROM ioctls
/// (`CDROM_LOCKDOOR` unlock + `CDROMEJECT`), without spawning external `eject`.
#[cfg(target_os = "linux")]
pub fn eject_optical_device(dev: &std::path::Path, mount_root: &std::path::Path) -> Result<(), String> {
    use std::ffi::CString;
    use std::os::unix::ffi::OsStrExt;

    extern "C" {
        fn open(path: *const std::ffi::c_char, oflag: std::ffi::c_int, ...) -> std::ffi::c_int;
        fn close(fd: std::ffi::c_int) -> std::ffi::c_int;
        fn ioctl(fd: std::ffi::c_int, request: std::ffi::c_ulong, ...) -> std::ffi::c_int;
        fn umount2(target: *const std::ffi::c_char, flags: std::ffi::c_int) -> std::ffi::c_int;
    }

    const O_RDONLY: std::ffi::c_int = 0;
    const O_NONBLOCK: std::ffi::c_int = 0o4000;
    const CDROMEJECT: std::ffi::c_ulong = 0x5309;
    const CDROM_LOCKDOOR: std::ffi::c_ulong = 0x5329;

    if !mount_root.as_os_str().is_empty() {
        if let Ok(mnt) = CString::new(mount_root.as_os_str().as_bytes()) {
            // SAFETY: mnt is a valid NUL-terminated C string; best-effort unmount before tray eject.
            unsafe {
                let _ = umount2(mnt.as_ptr(), 0);
            }
        }
    }

    let dev_c = CString::new(dev.as_os_str().as_bytes())
        .map_err(|_| "Invalid optical device path".to_owned())?;
    // SAFETY: dev_c is a valid NUL-terminated C string opened read-only non-blocking for CD-ROM ioctl.
    let fd = unsafe { open(dev_c.as_ptr(), O_RDONLY | O_NONBLOCK) };
    if fd < 0 {
        return Err(format!(
            "Cannot open optical device {}: {}",
            dev.display(),
            std::io::Error::last_os_error()
        ));
    }
    // SAFETY: fd is an open file descriptor; CDROM_LOCKDOOR(0) unlocks the tray and CDROMEJECT opens it.
    unsafe {
        let _ = ioctl(fd, CDROM_LOCKDOOR, 0usize);
    }
    let rc = unsafe { ioctl(fd, CDROMEJECT, 0usize) };
    let err = std::io::Error::last_os_error();
    unsafe {
        close(fd);
    }
    if rc == 0 {
        Ok(())
    } else {
        Err(format!("Please eject manually ({err})"))
    }
}
