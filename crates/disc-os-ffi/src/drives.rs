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

/// Eject a Linux optical drive natively via kernel syscalls (`umount2`,
/// `CDROM_LOCKDOOR`, `CDROMEJECT`, and `CDROM_SEND_PACKET` SCSI `START STOP UNIT`)
/// with zero external `eject` binary dependency.
#[cfg(target_os = "linux")]
pub fn eject_optical_drive(
    device: &std::path::Path,
    mount_root: &std::path::Path,
) -> Result<(), String> {
    use std::ffi::{c_char, c_int, c_uchar, c_uint, c_ulong, c_void, CString};
    use std::os::unix::ffi::OsStrExt;

    const O_RDONLY: c_int = 0;
    const O_NONBLOCK: c_int = 0o4000;
    const MNT_DETACH: c_int = 2;
    const CDROMEJECT: c_ulong = 0x5309;
    const CDROM_LOCKDOOR: c_ulong = 0x5329;
    const CDROM_SEND_PACKET: c_ulong = 0x5393;
    const CGC_DATA_NONE: c_uchar = 3;

    #[repr(C)]
    struct CdromGenericCommand {
        cmd: [c_uchar; 12],
        buffer: *mut c_uchar,
        buflen: c_uint,
        stat: c_int,
        sense: *mut c_void,
        data_direction: c_uchar,
        quiet: c_int,
        timeout: c_int,
        reserved: [*mut c_void; 1],
    }

    extern "C" {
        fn open(path: *const c_char, flags: c_int, ...) -> c_int;
        fn close(fd: c_int) -> c_int;
        fn ioctl(fd: c_int, request: c_ulong, ...) -> c_int;
        fn umount2(target: *const c_char, flags: c_int) -> c_int;
    }

    if let Ok(mount_c) = CString::new(mount_root.as_os_str().as_bytes()) {
        // Best-effort lazy unmount before opening the block device to eject.
        // SAFETY: mount_c is a valid NUL-terminated path; MNT_DETACH is a valid flag.
        unsafe {
            let _ = umount2(mount_c.as_ptr(), MNT_DETACH);
        }
    }

    let dev_c = CString::new(device.as_os_str().as_bytes())
        .map_err(|_| "Invalid optical device path".to_owned())?;
    // SAFETY: dev_c is a valid NUL-terminated device path; O_RDONLY | O_NONBLOCK requires no mode argument.
    let fd = unsafe { open(dev_c.as_ptr(), O_RDONLY | O_NONBLOCK) };
    if fd < 0 {
        return Err("Please eject manually".into());
    }

    // SAFETY: fd is a live optical block device descriptor; CDROM_LOCKDOOR(0) and CDROMEJECT(0) take scalar args.
    let ejected = unsafe {
        let _ = ioctl(fd, CDROM_LOCKDOOR, 0 as c_int);
        if ioctl(fd, CDROMEJECT, 0 as c_int) == 0 {
            true
        } else {
            // SCSI MMC START STOP UNIT (0x1B): LoEj=1, Start=0 -> eject tray.
            let mut cgc = CdromGenericCommand {
                cmd: [0x1B, 0, 0, 0, 0x02, 0, 0, 0, 0, 0, 0, 0],
                buffer: std::ptr::null_mut(),
                buflen: 0,
                stat: 0,
                sense: std::ptr::null_mut(),
                data_direction: CGC_DATA_NONE,
                quiet: 1,
                timeout: 10_000,
                reserved: [std::ptr::null_mut()],
            };
            ioctl(fd, CDROM_SEND_PACKET, &mut cgc as *mut CdromGenericCommand) == 0
        }
    };
    // SAFETY: fd was opened above and is closed exactly once.
    unsafe {
        let _ = close(fd);
    }
    if ejected {
        Ok(())
    } else {
        Err("Please eject manually".into())
    }
}
