//! Thin safe wrappers for native optical drive enumeration and tray eject
//! (Windows MCI / kernel32; Linux kernel `CDROMEJECT` + `SG_IO` ioctls).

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

/// One removable or network volume discovered through the Win32 drive-type API.
#[cfg(windows)]
pub struct TransferDriveInfo {
    pub root: std::path::PathBuf,
    pub kind: &'static str,
    pub filesystem: String,
    pub device: String,
}

/// Enumerate connected removable (`DRIVE_REMOVABLE = 2`) and network
/// (`DRIVE_REMOTE = 4`) drives on Windows using `GetLogicalDrives` and
/// `GetDriveTypeW` (Microsoft Win32 FileAPI specification), excluding fixed
/// system volumes (`DRIVE_FIXED = 3`), optical drives (`DRIVE_CDROM = 5`),
/// and RAM disks (`DRIVE_RAMDISK = 6`).
#[cfg(windows)]
pub fn enumerate_transfer_drives() -> Vec<TransferDriveInfo> {
    const DRIVE_REMOVABLE: u32 = 2;
    const DRIVE_REMOTE: u32 = 4;
    #[link(name = "kernel32")]
    extern "system" {
        fn GetLogicalDrives() -> u32;
        fn GetDriveTypeW(p: *const u16) -> u32;
        fn GetVolumeInformationW(
            p: *const u16,
            l: *mut u16,
            n: u32,
            s: *mut u32,
            m: *mut u32,
            f: *mut u32,
            fs_buf: *mut u16,
            fs_len: u32,
        ) -> i32;
        fn SetThreadErrorMode(m: u32, p: *mut u32) -> i32;
    }
    let mut out = Vec::new();
    let mut old = 0u32;
    // SAFETY: SEM_FAILCRITICALERRORS (1) prevents modal dialogs for empty removable readers.
    unsafe { SetThreadErrorMode(1, &mut old) };
    // SAFETY: GetLogicalDrives takes no pointers and returns a 26-bit drive letter bitmask (A-Z).
    let mask = unsafe { GetLogicalDrives() };
    for i in 0..26u16 {
        if mask & (1u32 << i) == 0 {
            continue;
        }
        let w = [65 + i, 58, 92, 0];
        // SAFETY: w is a NUL-terminated UTF-16 drive root such as "E:\".
        let drive_type = unsafe { GetDriveTypeW(w.as_ptr()) };
        let kind = match drive_type {
            DRIVE_REMOVABLE => "removable",
            DRIVE_REMOTE => "network",
            _ => continue,
        };
        let mut fs_buf = [0u16; 261];
        // SAFETY: w is NUL-terminated; optional pointers are null; fs_buf holds 261 UTF-16 units (MAX_PATH + 1).
        let mounted = unsafe {
            GetVolumeInformationW(
                w.as_ptr(),
                std::ptr::null_mut(),
                0,
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                fs_buf.as_mut_ptr(),
                fs_buf.len() as u32,
            )
        } != 0;
        if !mounted {
            continue;
        }
        let fs_len = fs_buf.iter().position(|&c| c == 0).unwrap_or(fs_buf.len());
        let filesystem = String::from_utf16_lossy(&fs_buf[..fs_len]).to_ascii_lowercase();
        let root_str = String::from_utf16_lossy(&w[..3]);
        out.push(TransferDriveInfo {
            root: std::path::PathBuf::from(&root_str),
            kind,
            filesystem,
            device: root_str,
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
    eject_optical_device(dev, mount_root)
}

/// Eject an optical device through the Linux kernel without an external process.
#[cfg(target_os = "linux")]
pub fn eject_optical_device(
    device: &std::path::Path,
    mount_point: Option<&std::path::Path>,
) -> Result<(), String> {
    use std::ffi::{c_char, c_int, c_uchar, c_uint, c_ulong, c_ushort, c_void, CString};
    use std::fs::OpenOptions;
    use std::os::fd::AsRawFd;
    use std::os::unix::ffi::OsStrExt;
    use std::os::unix::fs::OpenOptionsExt;

    const O_NONBLOCK: c_int = 0o4000;
    const CDROMEJECT: c_ulong = 0x5309;
    const CDROM_LOCKDOOR: c_ulong = 0x5329;
    const SG_IO: c_ulong = 0x2285;
    const SG_DXFER_NONE: c_int = -1;

    #[repr(C)]
    struct SgIoHdr {
        interface_id: c_int,
        dxfer_direction: c_int,
        cmd_len: c_uchar,
        mx_sb_len: c_uchar,
        iovec_count: c_ushort,
        dxfer_len: c_uint,
        dxferp: *mut c_void,
        cmdp: *mut c_uchar,
        sbp: *mut c_uchar,
        timeout: c_uint,
        flags: c_uint,
        pack_id: c_int,
        usr_ptr: *mut c_void,
        status: c_uchar,
        masked_status: c_uchar,
        msg_status: c_uchar,
        sb_len_wr: c_uchar,
        host_status: c_ushort,
        driver_status: c_ushort,
        resid: c_int,
        duration: c_uint,
        info: c_uint,
    }

    #[link(name = "c")]
    extern "C" {
        fn ioctl(fd: c_int, request: c_ulong, ...) -> c_int;
        fn umount2(target: *const c_char, flags: c_int) -> c_int;
    }

    // Best-effort kernel unmount if caller provided a mounted volume path.
    if let Some(mp) = mount_point {
        if let Ok(c_mp) = CString::new(mp.as_os_str().as_bytes()) {
            // SAFETY: `c_mp` is a valid NUL-terminated path string.
            let _ = unsafe { umount2(c_mp.as_ptr(), 0) };
        }
    }

    let file = OpenOptions::new()
        .read(true)
        .custom_flags(O_NONBLOCK)
        .open(device)
        .map_err(|e| format!("Cannot open optical device {}: {e}", device.display()))?;
    let fd = file.as_raw_fd();

    // 1. Unlock the drive door and issue standard kernel CDROMEJECT.
    // SAFETY: `fd` is an open Linux optical block device descriptor.
    unsafe {
        let _ = ioctl(fd, CDROM_LOCKDOOR, 0 as c_ulong);
        if ioctl(fd, CDROMEJECT, 0 as c_ulong) == 0 {
            return Ok(());
        }
    }

    // 2. Fallback: direct SCSI MMC via SG_IO (PREVENT ALLOW MEDIUM REMOVAL + START STOP UNIT LoEj=1).
    let send_scsi = |cdb: &mut [u8; 6]| -> Result<(), String> {
        let mut sense = [0u8; 32];
        let mut hdr = SgIoHdr {
            interface_id: b'S' as c_int,
            dxfer_direction: SG_DXFER_NONE,
            cmd_len: 6,
            mx_sb_len: sense.len() as c_uchar,
            iovec_count: 0,
            dxfer_len: 0,
            dxferp: std::ptr::null_mut(),
            cmdp: cdb.as_mut_ptr(),
            sbp: sense.as_mut_ptr(),
            timeout: 10_000,
            flags: 0,
            pack_id: 0,
            usr_ptr: std::ptr::null_mut(),
            status: 0,
            masked_status: 0,
            msg_status: 0,
            sb_len_wr: 0,
            host_status: 0,
            driver_status: 0,
            resid: 0,
            duration: 0,
            info: 0,
        };
        // SAFETY: `fd` is an open optical block device fd and `hdr` pointers stay valid during `ioctl`.
        let rc = unsafe { ioctl(fd, SG_IO, &mut hdr as *mut SgIoHdr) };
        if rc < 0 {
            return Err(format!("SG_IO ioctl failed: {}", std::io::Error::last_os_error()));
        }
        if hdr.status != 0 || hdr.host_status != 0 || hdr.driver_status != 0 {
            return Err(format!(
                "SCSI eject command rejected (status=0x{:02X}, host=0x{:04X}, driver=0x{:04X})",
                hdr.status, hdr.host_status, hdr.driver_status
            ));
        }
        Ok(())
    };

    let mut allow_removal = [0x1E, 0, 0, 0, 0, 0];
    let _ = send_scsi(&mut allow_removal);
    let mut start_stop_eject = [0x1B, 0, 0, 0, 0x02, 0];
    send_scsi(&mut start_stop_eject)
        .map_err(|e| format!("Please eject manually ({e})"))
}
