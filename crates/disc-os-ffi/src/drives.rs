//! Thin safe wrappers for optical drive enumeration and native OS tray eject.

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

/// Eject a Linux optical drive directly via kernel `umount2` + `CDROM_LOCKDOOR` / `CDROMEJECT`
/// ioctls with zero external `eject` subprocess.
#[cfg(target_os = "linux")]
pub fn linux_eject_optical(dev: &std::path::Path, mount_root: Option<&std::path::Path>) -> Result<(), String> {
    use std::ffi::{c_char, c_int, c_ulong, CString};
    use std::os::unix::ffi::OsStrExt;
    use std::os::unix::fs::OpenOptionsExt;
    use std::os::unix::io::AsRawFd;

    const MNT_DETACH: c_int = 2;
    const O_NONBLOCK: c_int = 0x800;
    const CDROMEJECT: c_ulong = 0x5309;
    const CDROM_LOCKDOOR: c_ulong = 0x5329;

    extern "C" {
        fn umount2(target: *const c_char, flags: c_int) -> c_int;
        fn ioctl(fd: c_int, request: c_ulong, ...) -> c_int;
    }

    if let Some(root) = mount_root {
        if let Ok(root_c) = CString::new(root.as_os_str().as_bytes()) {
            // SAFETY: `root_c` is NUL-terminated; MNT_DETACH detaches an active mount cleanly.
            // Ignore errors if already unmounted or unprivileged (CDROMEJECT may still succeed).
            let _ = unsafe { umount2(root_c.as_ptr(), MNT_DETACH) };
        }
    }

    let file = std::fs::OpenOptions::new()
        .read(true)
        .custom_flags(O_NONBLOCK)
        .open(dev)
        .map_err(|_| "Please eject manually".to_owned())?;
    let fd = file.as_raw_fd();
    // SAFETY: `fd` is an open Linux optical block device descriptor; CDROM_LOCKDOOR(0) unlocks the tray
    // and CDROMEJECT triggers hardware tray eject directly in the kernel driver.
    unsafe {
        let _ = ioctl(fd, CDROM_LOCKDOOR, 0 as c_int);
        if ioctl(fd, CDROMEJECT, 0 as c_int) == 0 {
            return Ok(());
        }
    }
    Err("Please eject manually".into())
}

/// Eject an optical device through the Linux kernel without an external process.
#[cfg(target_os = "linux")]
pub fn eject_optical_device(
    dev: &std::path::Path,
    mount_point: Option<&std::path::Path>,
) -> Result<(), String> {
    linux_eject_optical(dev, mount_point)
}
