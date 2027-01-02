//! Thin safe wrappers for native optical drive enumeration, connected transfer
//! destination discovery, and tray eject (Windows Win32 Volume Management /
//! WNet / Storage / MCI / kernel32; Linux kernel `CDROMEJECT` + `SG_IO` ioctls).

#[cfg(windows)]
mod win_api {
    /// Win32 `INVALID_HANDLE_VALUE` (`handleapi.h`).
    pub const INVALID_HANDLE_VALUE: isize = -1;
    /// Win32 `NO_ERROR` (`winerror.h`).
    pub const NO_ERROR: u32 = 0;
    /// Win32 `ERROR_MORE_DATA` (`winerror.h`).
    pub const ERROR_MORE_DATA: u32 = 234;
    /// Win32 `ERROR_NO_MORE_ITEMS` (`winerror.h`).
    pub const ERROR_NO_MORE_ITEMS: u32 = 259;

    /// Win32 `GetDriveTypeW` constants (`fileapi.h`).
    pub const DRIVE_REMOVABLE: u32 = 2;
    pub const DRIVE_FIXED: u32 = 3;
    pub const DRIVE_REMOTE: u32 = 4;
    pub const DRIVE_CDROM: u32 = 5;

    /// Win32 `SetThreadErrorMode` flag `SEM_FAILCRITICALERRORS` (`errhandlingapi.h`).
    pub const SEM_FAILCRITICALERRORS: u32 = 1;

    /// Win32 `MAX_PATH + 1` (261 UTF-16 code units; Microsoft Learn —
    /// `GetVolumeInformationW` / `FindFirstVolumeW` / Maximum File Path Limitation).
    pub const WIN32_VOLUME_NAME_BUF_LEN: usize = 261;

    /// Win32 `CreateFileW` sharing/disposition constants (`fileapi.h` / `winnt.h`).
    pub const FILE_SHARE_READ: u32 = 0x0000_0001;
    pub const FILE_SHARE_WRITE: u32 = 0x0000_0002;
    pub const OPEN_EXISTING: u32 = 3;

    /// Win32 `IOCTL_STORAGE_QUERY_PROPERTY` (`winioctl.h`:
    /// `CTL_CODE(IOCTL_STORAGE_BASE=0x2d, 0x0500, METHOD_BUFFERED=0, FILE_ANY_ACCESS=0)`).
    pub const IOCTL_STORAGE_QUERY_PROPERTY: u32 = 0x002D_1400;

    /// Win32 `STORAGE_BUS_TYPE` constants for removable/portable buses (`winioctl.h`).
    pub const BUS_TYPE_1394: u32 = 4;
    pub const BUS_TYPE_USB: u32 = 7;
    pub const BUS_TYPE_SD: u32 = 12;
    pub const BUS_TYPE_MMC: u32 = 13;

    /// Win32 WNet enumeration constants (`winnetwk.h`).
    pub const RESOURCE_CONNECTED: u32 = 0x0000_0001;
    pub const RESOURCETYPE_DISK: u32 = 0x0000_0001;

    /// Initial buffer size for `WNetEnumResourceW` matching Microsoft Learn's
    /// WNet enumeration reference (16 KiB; grown dynamically on `ERROR_MORE_DATA`).
    pub const WNET_INITIAL_BUFFER_BYTES: usize = 16 * 1024;

    #[repr(C)]
    pub struct StoragePropertyQuery {
        pub property_id: u32,
        pub query_type: u32,
        pub additional_parameters: [u8; 1],
    }

    #[repr(C)]
    pub struct StorageDeviceDescriptor {
        pub version: u32,
        pub size: u32,
        pub device_type: u8,
        pub device_type_modifier: u8,
        pub removable_media: u8,
        pub command_queueing: u8,
        pub vendor_id_offset: u32,
        pub product_id_offset: u32,
        pub product_revision_offset: u32,
        pub serial_number_offset: u32,
        pub bus_type: u32,
        pub raw_properties_length: u32,
        pub raw_device_properties: [u8; 1],
    }

    #[repr(C)]
    pub struct NetResourceW {
        pub dw_scope: u32,
        pub dw_type: u32,
        pub dw_display_type: u32,
        pub dw_usage: u32,
        pub lp_local_name: *mut u16,
        pub lp_remote_name: *mut u16,
        pub lp_comment: *mut u16,
        pub lp_provider: *mut u16,
    }

    #[link(name = "kernel32")]
    extern "system" {
        pub fn GetLastError() -> u32;
        pub fn GetLogicalDrives() -> u32;
        pub fn GetDriveTypeW(lp_root_path_name: *const u16) -> u32;
        pub fn GetVolumeInformationW(
            lp_root_path_name: *const u16,
            lp_volume_name_buffer: *mut u16,
            n_volume_name_size: u32,
            lp_volume_serial_number: *mut u32,
            lp_maximum_component_length: *mut u32,
            lp_file_system_flags: *mut u32,
            lp_file_system_name_buffer: *mut u16,
            n_file_system_name_size: u32,
        ) -> i32;
        pub fn FindFirstVolumeW(lpsz_volume_name: *mut u16, cch_buffer_length: u32) -> isize;
        pub fn FindNextVolumeW(
            h_find_volume: isize,
            lpsz_volume_name: *mut u16,
            cch_buffer_length: u32,
        ) -> i32;
        pub fn FindVolumeClose(h_find_volume: isize) -> i32;
        pub fn GetVolumePathNamesForVolumeNameW(
            lpsz_volume_name: *const u16,
            lpsz_volume_path_names: *mut u16,
            cch_buffer_length: u32,
            lpcch_return_length: *mut u32,
        ) -> i32;
        pub fn CreateFileW(
            lp_file_name: *const u16,
            dw_desired_access: u32,
            dw_share_mode: u32,
            lp_security_attributes: *mut core::ffi::c_void,
            dw_creation_disposition: u32,
            dw_flags_and_attributes: u32,
            h_template_file: isize,
        ) -> isize;
        pub fn DeviceIoControl(
            h_device: isize,
            dw_io_control_code: u32,
            lp_in_buffer: *const u8,
            n_in_buffer_size: u32,
            lp_out_buffer: *mut u8,
            n_out_buffer_size: u32,
            lp_bytes_returned: *mut u32,
            lp_overlapped: *mut core::ffi::c_void,
        ) -> i32;
        pub fn CloseHandle(handle: *mut core::ffi::c_void) -> i32;
        pub fn SetThreadErrorMode(dw_new_mode: u32, lp_old_mode: *mut u32) -> i32;
    }

    #[link(name = "mpr")]
    extern "system" {
        pub fn WNetOpenEnumW(
            dw_scope: u32,
            dw_type: u32,
            dw_usage: u32,
            lp_net_resource: *mut NetResourceW,
            lph_enum: *mut isize,
        ) -> u32;
        pub fn WNetEnumResourceW(
            h_enum: isize,
            lpc_count: *mut u32,
            lp_buffer: *mut u8,
            lp_buffer_size: *mut u32,
        ) -> u32;
        pub fn WNetCloseEnum(h_enum: isize) -> u32;
    }
}

#[cfg(windows)]
pub struct OpticalDriveInfo {
    pub root: std::path::PathBuf,
    pub mounted: bool,
    pub label: String,
    pub serial: u32,
}

#[cfg(windows)]
pub fn enumerate_optical_drives() -> Vec<OpticalDriveInfo> {
    let mut out = Vec::new();
    let mut old = 0u32;
    // SAFETY: SEM_FAILCRITICALERRORS suppresses missing-media dialogs for this thread; old receives the prior mode.
    unsafe { win_api::SetThreadErrorMode(win_api::SEM_FAILCRITICALERRORS, &mut old) };
    // SAFETY: GetLogicalDrives takes no pointers and returns a 26-bit drive letter bitmask (A-Z).
    let mask = unsafe { win_api::GetLogicalDrives() };
    for i in 0..26u16 {
        if mask & (1u32 << i) == 0 {
            continue;
        }
        let w = [65 + i, 58, 92, 0];
        // SAFETY: w is a NUL-terminated UTF-16 root path like "D:\".
        if unsafe { win_api::GetDriveTypeW(w.as_ptr()) } != win_api::DRIVE_CDROM {
            continue;
        }
        let root: std::path::PathBuf = String::from_utf16_lossy(&w[..3]).into();
        let mut l = [0u16; win_api::WIN32_VOLUME_NAME_BUF_LEN];
        let mut serial = 0u32;
        // SAFETY: w is NUL-terminated, l has length MAX_PATH + 1 (261), serial is a valid out-pointer, and unused optional pointers are null.
        let mounted = unsafe {
            win_api::GetVolumeInformationW(
                w.as_ptr(),
                l.as_mut_ptr(),
                l.len() as u32,
                &mut serial,
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                0,
            )
        } != 0;
        let label = if mounted {
            String::from_utf16_lossy(
                &l[..l
                    .iter()
                    .position(|&c| c == 0)
                    .unwrap_or(win_api::WIN32_VOLUME_NAME_BUF_LEN - 1)],
            )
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
    unsafe { win_api::SetThreadErrorMode(old, std::ptr::null_mut()) };
    out
}

/// One removable or network destination discovered through Windows Volume
/// Management (`FindFirstVolumeW` / `GetVolumePathNamesForVolumeNameW`),
/// `GetLogicalDrives` + `GetDriveTypeW`, and WNet (`WNetOpenEnumW` /
/// `WNetEnumResourceW`).
#[cfg(windows)]
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TransferDriveInfo {
    pub root: std::path::PathBuf,
    pub kind: &'static str,
    pub filesystem: String,
    pub device: String,
}

/// Splits a Win32 double-NUL-terminated UTF-16 multi-string (such as the
/// mount-point list returned by `GetVolumePathNamesForVolumeNameW`) into
/// individual Rust strings.
#[cfg(any(windows, test))]
fn parse_utf16_multi_string(buf: &[u16]) -> Vec<String> {
    let mut out = Vec::new();
    let mut start = 0usize;
    while start < buf.len() {
        let end = buf[start..]
            .iter()
            .position(|&c| c == 0)
            .map(|rel| start + rel)
            .unwrap_or(buf.len());
        if end == start {
            break;
        }
        out.push(String::from_utf16_lossy(&buf[start..end]));
        start = end + 1;
    }
    out
}

/// Normalizes a Windows volume root or UNC share path (`E:`, `E:\`,
/// `C:\Mounts\USB`, or `\\server\share`) to the trailing-backslash form
/// required by `GetVolumeInformationW`.
#[cfg(any(windows, test))]
fn normalize_windows_volume_root(path: &str) -> String {
    let trimmed = path.trim();
    if trimmed.is_empty() {
        return String::new();
    }
    if trimmed.ends_with('\\') {
        trimmed.to_owned()
    } else {
        format!("{trimmed}\\")
    }
}

/// Returns true for non-storage administrative IPC shares (`\\server\IPC$`).
#[cfg(any(windows, test))]
fn is_ipc_share(remote_name: &str) -> bool {
    let trimmed = remote_name.trim().trim_end_matches('\\');
    trimmed
        .rsplit('\\')
        .next()
        .is_some_and(|share| share.eq_ignore_ascii_case("IPC$"))
}

/// Canonical case-insensitive deduplication key for Windows mount points and
/// UNC shares (ignoring trailing path separators except on bare drive roots).
#[cfg(any(windows, test))]
fn dedup_windows_path_key(path: &str) -> String {
    let trimmed = path.trim();
    let stripped = trimmed.trim_end_matches('\\');
    if stripped.len() == 2 && stripped.as_bytes()[1] == b':' {
        format!("{}\\", stripped.to_ascii_lowercase())
    } else {
        stripped.to_ascii_lowercase()
    }
}

#[cfg(windows)]
fn read_wide_ptr(ptr: *const u16) -> Option<String> {
    if ptr.is_null() {
        return None;
    }
    let mut len = 0usize;
    // SAFETY: Caller passes a valid Win32 NUL-terminated UTF-16 string pointer.
    unsafe {
        while *ptr.add(len) != 0 {
            len += 1;
        }
        let slice = std::slice::from_raw_parts(ptr, len);
        let text = String::from_utf16_lossy(slice);
        if text.is_empty() {
            None
        } else {
            Some(text)
        }
    }
}

/// Queries the filesystem name for a Windows volume root, folder mount point,
/// or UNC share root (`\\server\share\`) via `GetVolumeInformationW`.
/// Returns `None` when the volume has no mounted media or is inaccessible.
#[cfg(windows)]
fn query_volume_filesystem(root: &str) -> Option<String> {
    let normalized = normalize_windows_volume_root(root);
    if normalized.is_empty() {
        return None;
    }
    let wide: Vec<u16> = normalized.encode_utf16().chain([0]).collect();
    let mut fs_buf = [0u16; win_api::WIN32_VOLUME_NAME_BUF_LEN];
    // SAFETY: wide is NUL-terminated; fs_buf has length MAX_PATH + 1 (261); unused optional pointers are null.
    let ok = unsafe {
        win_api::GetVolumeInformationW(
            wide.as_ptr(),
            std::ptr::null_mut(),
            0,
            std::ptr::null_mut(),
            std::ptr::null_mut(),
            std::ptr::null_mut(),
            fs_buf.as_mut_ptr(),
            fs_buf.len() as u32,
        )
    } != 0;
    if !ok {
        return None;
    }
    let fs_len = fs_buf.iter().position(|&c| c == 0).unwrap_or(fs_buf.len());
    Some(String::from_utf16_lossy(&fs_buf[..fs_len]).to_ascii_lowercase())
}

/// Queries `IOCTL_STORAGE_QUERY_PROPERTY` (`StorageDeviceProperty`) on a volume
/// GUID path (`\\?\Volume{GUID}\`) without requiring administrator privileges
/// (`dwDesiredAccess = 0`) to identify external USB, IEEE 1394, SD, or MMC
/// storage devices that Windows reports as `DRIVE_FIXED`.
#[cfg(windows)]
fn is_external_portable_storage_bus(volume_guid_path: &str) -> bool {
    let device_path = volume_guid_path.trim_end_matches('\\');
    if device_path.is_empty() {
        return false;
    }
    let wide: Vec<u16> = device_path.encode_utf16().chain([0]).collect();
    // SAFETY: wide is NUL-terminated; dwDesiredAccess = 0 performs metadata-only open without elevation.
    let handle = unsafe {
        win_api::CreateFileW(
            wide.as_ptr(),
            0,
            win_api::FILE_SHARE_READ | win_api::FILE_SHARE_WRITE,
            std::ptr::null_mut(),
            win_api::OPEN_EXISTING,
            0,
            0,
        )
    };
    if handle == win_api::INVALID_HANDLE_VALUE || handle == 0 {
        return false;
    }
    let query = win_api::StoragePropertyQuery {
        property_id: 0, // StorageDeviceProperty
        query_type: 0,  // PropertyStandardQuery
        additional_parameters: [0],
    };
    let mut desc: win_api::StorageDeviceDescriptor = unsafe { std::mem::zeroed() };
    let mut returned = 0u32;
    // SAFETY: handle is valid; query and desc are properly sized repr(C) structs matching winioctl.h.
    let ok = unsafe {
        win_api::DeviceIoControl(
            handle,
            win_api::IOCTL_STORAGE_QUERY_PROPERTY,
            (&query as *const win_api::StoragePropertyQuery).cast::<u8>(),
            std::mem::size_of::<win_api::StoragePropertyQuery>() as u32,
            (&mut desc as *mut win_api::StorageDeviceDescriptor).cast::<u8>(),
            std::mem::size_of::<win_api::StorageDeviceDescriptor>() as u32,
            &mut returned,
            std::ptr::null_mut(),
        )
    } != 0;
    // SAFETY: handle was returned by CreateFileW and is closed once here.
    unsafe { win_api::CloseHandle(handle as *mut core::ffi::c_void) };
    if !ok || (returned as usize) < std::mem::size_of::<win_api::StorageDeviceDescriptor>() {
        return false;
    }
    desc.removable_media != 0
        || matches!(
            desc.bus_type,
            win_api::BUS_TYPE_USB
                | win_api::BUS_TYPE_1394
                | win_api::BUS_TYPE_SD
                | win_api::BUS_TYPE_MMC
        )
}

/// Returns the mount points (both drive letters such as `E:\` and folder-mounted
/// paths such as `C:\Mounts\USB\`) for one Win32 volume GUID path, dynamically
/// growing the buffer on `ERROR_MORE_DATA` with no fixed path-length cap.
#[cfg(windows)]
fn volume_mount_points(volume_guid_wide: &[u16]) -> Vec<String> {
    let mut buf = vec![0u16; win_api::WIN32_VOLUME_NAME_BUF_LEN];
    loop {
        let mut returned = 0u32;
        // SAFETY: volume_guid_wide is NUL-terminated; buf has length buf.len().
        let ok = unsafe {
            win_api::GetVolumePathNamesForVolumeNameW(
                volume_guid_wide.as_ptr(),
                buf.as_mut_ptr(),
                buf.len() as u32,
                &mut returned,
            )
        } != 0;
        if ok {
            return parse_utf16_multi_string(&buf);
        }
        // SAFETY: GetLastError takes no pointers.
        if unsafe { win_api::GetLastError() } == win_api::ERROR_MORE_DATA
            && (returned as usize) > buf.len()
        {
            buf.resize(returned as usize, 0);
            continue;
        }
        return Vec::new();
    }
}

/// Returns the normalized Windows system drive root (e.g. `c:\`) so the OS
/// system volume is never offered as a portable destination even if booted from USB.
#[cfg(windows)]
fn windows_system_drive_key() -> Option<String> {
    std::env::var_os("SystemDrive")
        .and_then(|v| v.into_string().ok())
        .map(|s| dedup_windows_path_key(&s))
        .filter(|s| !s.is_empty())
}

/// Enumerates connected removable, folder-mounted removable/portable, mapped
/// network, and unmapped connected UNC share destinations on Windows:
///
/// 1. Win32 Volume Management (`FindFirstVolumeW` / `FindNextVolumeW` /
///    `GetVolumePathNamesForVolumeNameW` + `GetDriveTypeW` +
///    `IOCTL_STORAGE_QUERY_PROPERTY`): discovers both drive-letter roots
///    (`E:\`) and directory-mounted volumes (`C:\Mounts\USB\`) on removable or
///    external USB/1394/SD/MMC storage while excluding fixed OS volumes,
///    optical drives (`DRIVE_CDROM = 5`), and RAM disks (`DRIVE_RAMDISK = 6`).
/// 2. Win32 `GetLogicalDrives` + `GetDriveTypeW`: discovers mapped network
///    drives (`DRIVE_REMOTE = 4`) and removable drive letters
///    (`DRIVE_REMOVABLE = 2`).
/// 3. Win32 WNet (`WNetOpenEnumW` / `WNetEnumResourceW` with
///    `RESOURCE_CONNECTED` and `RESOURCETYPE_DISK`): discovers connected mapped
///    network drives and unmapped UNC shares (`\\server\share`) that have no
///    drive letter.
#[cfg(windows)]
pub fn enumerate_transfer_drives() -> Vec<TransferDriveInfo> {
    let mut out = Vec::new();
    let mut seen = std::collections::BTreeSet::new();
    let system_drive = windows_system_drive_key();
    let mut old = 0u32;
    // SAFETY: SEM_FAILCRITICALERRORS prevents modal dialogs for empty removable readers.
    unsafe { win_api::SetThreadErrorMode(win_api::SEM_FAILCRITICALERRORS, &mut old) };

    let mut push_unique = |root: String, kind: &'static str, filesystem: String, device: String| {
        let key = dedup_windows_path_key(&root);
        if key.is_empty() || !seen.insert(key) {
            return;
        }
        out.push(TransferDriveInfo {
            root: std::path::PathBuf::from(root),
            kind,
            filesystem,
            device,
        });
    };

    // 1. Enumerate local volumes and all of their mount points (drive letters
    //    AND folder-mounted volumes without drive letters).
    let mut vol_buf = [0u16; win_api::WIN32_VOLUME_NAME_BUF_LEN];
    // SAFETY: vol_buf has length MAX_PATH + 1 (261) per FindFirstVolumeW docs.
    let find_handle =
        unsafe { win_api::FindFirstVolumeW(vol_buf.as_mut_ptr(), vol_buf.len() as u32) };
    if find_handle != win_api::INVALID_HANDLE_VALUE {
        loop {
            let vol_len = vol_buf
                .iter()
                .position(|&c| c == 0)
                .unwrap_or(vol_buf.len());
            let vol_guid = String::from_utf16_lossy(&vol_buf[..vol_len]);
            // SAFETY: vol_buf holds a NUL-terminated volume GUID path `\\?\Volume{...}\`.
            let drive_type = unsafe { win_api::GetDriveTypeW(vol_buf.as_ptr()) };
            let is_transfer_volume = match drive_type {
                win_api::DRIVE_REMOVABLE => true,
                win_api::DRIVE_FIXED => is_external_portable_storage_bus(&vol_guid),
                _ => false,
            };
            if is_transfer_volume {
                let mounts = volume_mount_points(&vol_buf[..=vol_len.min(vol_buf.len() - 1)]);
                let volume_has_system_drive = system_drive.as_deref().is_some_and(|sys| {
                    mounts
                        .iter()
                        .any(|mount| dedup_windows_path_key(mount) == sys)
                });
                if !volume_has_system_drive {
                    if let Some(filesystem) = query_volume_filesystem(&vol_guid) {
                        for mount in mounts {
                            push_unique(mount, "removable", filesystem.clone(), vol_guid.clone());
                        }
                    }
                }
            }
            // SAFETY: find_handle is a valid volume search handle; vol_buf has length 261.
            let more = unsafe {
                win_api::FindNextVolumeW(find_handle, vol_buf.as_mut_ptr(), vol_buf.len() as u32)
            };
            if more == 0 {
                break;
            }
        }
        // SAFETY: Closes the handle opened by FindFirstVolumeW.
        unsafe { win_api::FindVolumeClose(find_handle) };
    }

    // 2. Enumerate drive-letter roots for removable and mapped network drives
    //    (handles mapped network drives not exposed by FindFirstVolumeW).
    // SAFETY: GetLogicalDrives takes no pointers and returns a 26-bit drive letter bitmask (A-Z).
    let mask = unsafe { win_api::GetLogicalDrives() };
    for i in 0..26u16 {
        if mask & (1u32 << i) == 0 {
            continue;
        }
        let w = [65 + i, 58, 92, 0];
        // SAFETY: w is a NUL-terminated UTF-16 drive root such as "E:\".
        let drive_type = unsafe { win_api::GetDriveTypeW(w.as_ptr()) };
        let kind = match drive_type {
            win_api::DRIVE_REMOVABLE => "removable",
            win_api::DRIVE_REMOTE => "network",
            _ => continue,
        };
        let root_str = String::from_utf16_lossy(&w[..3]);
        if let Some(filesystem) = query_volume_filesystem(&root_str) {
            push_unique(root_str.clone(), kind, filesystem, root_str);
        }
    }

    // 3. Enumerate connected WNet disk resources (both mapped network drives
    //    and unmapped connected UNC shares such as `\\server\share`).
    let mut net_enum: isize = 0;
    // SAFETY: net_enum receives the WNet enumeration handle for connected disk resources.
    let open_rc = unsafe {
        win_api::WNetOpenEnumW(
            win_api::RESOURCE_CONNECTED,
            win_api::RESOURCETYPE_DISK,
            0,
            std::ptr::null_mut(),
            &mut net_enum,
        )
    };
    if open_rc == win_api::NO_ERROR {
        let mut buf = vec![0u8; win_api::WNET_INITIAL_BUFFER_BYTES];
        loop {
            let mut count = u32::MAX;
            let mut buf_size = buf.len() as u32;
            // SAFETY: net_enum is valid; buf has buf_size bytes aligned for NetResourceW via resize below.
            let rc = unsafe {
                win_api::WNetEnumResourceW(net_enum, &mut count, buf.as_mut_ptr(), &mut buf_size)
            };
            if rc == win_api::ERROR_MORE_DATA && (buf_size as usize) > buf.len() {
                buf.resize(buf_size as usize, 0);
                continue;
            }
            if rc == win_api::ERROR_NO_MORE_ITEMS || rc != win_api::NO_ERROR {
                break;
            }
            let entry_size = std::mem::size_of::<win_api::NetResourceW>();
            let max_entries = buf.len() / entry_size;
            let actual = (count as usize).min(max_entries);
            for idx in 0..actual {
                // SAFETY: WNetEnumResourceW wrote `actual` NetResourceW records at the start of `buf`.
                let res = unsafe {
                    std::ptr::read_unaligned(
                        buf.as_ptr().add(idx * entry_size) as *const win_api::NetResourceW
                    )
                };
                if res.dw_type != win_api::RESOURCETYPE_DISK {
                    continue;
                }
                let local = read_wide_ptr(res.lp_local_name);
                let remote = read_wide_ptr(res.lp_remote_name);
                let Some(remote_name) = remote else {
                    continue;
                };
                if is_ipc_share(&remote_name) {
                    continue;
                }
                let root_str = match local {
                    Some(drive) => normalize_windows_volume_root(&drive),
                    None => remote_name.clone(),
                };
                if let Some(filesystem) = query_volume_filesystem(&root_str) {
                    push_unique(root_str, "network", filesystem, remote_name);
                }
            }
            if count == 0 {
                break;
            }
        }
        // SAFETY: Closes the handle opened by WNetOpenEnumW.
        unsafe { win_api::WNetCloseEnum(net_enum) };
    }

    // SAFETY: Restores the previous thread error mode saved above.
    unsafe { win_api::SetThreadErrorMode(old, std::ptr::null_mut()) };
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
pub fn linux_eject_optical(
    dev: &std::path::Path,
    mount_root: Option<&std::path::Path>,
) -> Result<(), String> {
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
            return Err(format!(
                "SG_IO ioctl failed: {}",
                std::io::Error::last_os_error()
            ));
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
    send_scsi(&mut start_stop_eject).map_err(|e| format!("Please eject manually ({e})"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_utf16_multi_string_handles_drive_letters_and_folder_mounts() {
        let mut raw: Vec<u16> = Vec::new();
        raw.extend("E:\\".encode_utf16());
        raw.push(0);
        raw.extend("C:\\Mounts\\USB_Card\\".encode_utf16());
        raw.push(0);
        raw.push(0);
        assert_eq!(
            parse_utf16_multi_string(&raw),
            vec!["E:\\".to_owned(), "C:\\Mounts\\USB_Card\\".to_owned()]
        );
        assert!(parse_utf16_multi_string(&[0, 0]).is_empty());
    }

    #[test]
    fn normalize_and_dedup_cover_drive_letters_folder_mounts_and_unc_shares() {
        assert_eq!(normalize_windows_volume_root("E:"), "E:\\");
        assert_eq!(normalize_windows_volume_root("E:\\"), "E:\\");
        assert_eq!(
            normalize_windows_volume_root("C:\\Mounts\\USB"),
            "C:\\Mounts\\USB\\"
        );
        assert_eq!(
            normalize_windows_volume_root("\\\\nas\\media"),
            "\\\\nas\\media\\"
        );

        assert!(is_ipc_share("\\\\nas\\IPC$"));
        assert!(is_ipc_share("\\\\nas\\ipc$\\"));
        assert!(!is_ipc_share("\\\\nas\\media"));

        assert_eq!(dedup_windows_path_key("E:"), dedup_windows_path_key("e:\\"));
        assert_eq!(
            dedup_windows_path_key("C:\\Mounts\\USB\\"),
            dedup_windows_path_key("c:\\mounts\\usb")
        );
        assert_eq!(
            dedup_windows_path_key("\\\\NAS\\Media\\"),
            dedup_windows_path_key("\\\\nas\\media")
        );
    }

    #[cfg(windows)]
    #[test]
    fn enumerate_transfer_drives_excludes_windows_system_drive() {
        let drives = enumerate_transfer_drives();
        if let Some(sys) = windows_system_drive_key() {
            for drive in &drives {
                let key = dedup_windows_path_key(&drive.root.to_string_lossy());
                assert_ne!(
                    key, sys,
                    "system drive must not be classified as a portable transfer destination"
                );
            }
        }
    }
}
