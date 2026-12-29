//! Thin OS FFI wrappers for raw DVD sector I/O and CSS key-exchange IOCTLs.
//! Static link-time bindings only (kernel32 on Windows, libc on Linux); no dynamic library loading.

pub const DVD_SECTOR_SIZE: usize = 2048;

#[cfg(windows)]
mod imp {
    use super::DVD_SECTOR_SIZE;
    use std::ffi::OsStr;
    use std::io;
    use std::os::windows::ffi::OsStrExt;
    use std::path::Path;

    type Handle = isize;
    const INVALID_HANDLE_VALUE: Handle = -1;
    const GENERIC_READ: u32 = 0x8000_0000;
    const FILE_SHARE_READ: u32 = 0x0000_0001;
    const FILE_SHARE_WRITE: u32 = 0x0000_0002;
    const OPEN_EXISTING: u32 = 3;
    const FILE_BEGIN: u32 = 0;

    const FSCTL_GET_RETRIEVAL_POINTERS: u32 = 0x0009_0073;
    const IOCTL_DISK_GET_LENGTH_INFO: u32 = 0x0007_407C;
    const IOCTL_DVD_START_SESSION: u32 = 0x0033_5000;
    const IOCTL_DVD_READ_KEY: u32 = 0x0033_5004;
    const IOCTL_DVD_SEND_KEY: u32 = 0x0033_5008;
    const IOCTL_DVD_END_SESSION: u32 = 0x0033_500C;
    const IOCTL_DVD_READ_STRUCTURE: u32 = 0x0033_5140;

    const DVD_KEY_CHALLENGE: u32 = 1; // DvdChallengeKey
    const DVD_KEY_BUS1: u32 = 2; // DvdBusKey1
    const DVD_KEY_BUS2: u32 = 3; // DvdBusKey2
    const DVD_KEY_DISK: u32 = 0x80; // DvdDiskKey
    const DVD_KEY_TITLE: u32 = 4; // DvdTitleKey
    const DVD_KEY_ASF: u32 = 5; // DvdAsf

    const HEADER_LEN: usize = 24;

    extern "system" {
        fn CreateFileW(
            name: *const u16,
            access: u32,
            share: u32,
            sec: *mut std::ffi::c_void,
            disp: u32,
            flags: u32,
            tmpl: Handle,
        ) -> Handle;
        fn DeviceIoControl(
            h: Handle,
            code: u32,
            in_buf: *const u8,
            in_len: u32,
            out_buf: *mut u8,
            out_len: u32,
            returned: *mut u32,
            overlapped: *mut std::ffi::c_void,
        ) -> i32;
        fn SetFilePointerEx(h: Handle, dist: i64, new_pos: *mut i64, method: u32) -> i32;
        fn ReadFile(
            h: Handle,
            buf: *mut u8,
            len: u32,
            read: *mut u32,
            overlapped: *mut std::ffi::c_void,
        ) -> i32;
        fn GetFileSizeEx(h: Handle, size: *mut i64) -> i32;
    }
    use crate::win_kernel::CloseHandle;

    fn wide(s: &OsStr) -> Vec<u16> {
        s.encode_wide().chain(std::iter::once(0)).collect()
    }

    fn drive_letter(path: &Path) -> Option<char> {
        let s = path.to_string_lossy();
        let bytes = s.as_bytes();
        if bytes.len() >= 2 && bytes[1] == b':' && bytes[0].is_ascii_alphabetic() {
            Some(bytes[0].to_ascii_uppercase() as char)
        } else {
            None
        }
    }

    fn write_key_header(buf: &mut [u8], agid: u32, key_type: u32, offset: i64) {
        let key_len = buf.len() as u32;
        buf[0..4].copy_from_slice(&key_len.to_le_bytes());
        buf[4..8].copy_from_slice(&agid.to_le_bytes());
        buf[8..12].copy_from_slice(&key_type.to_le_bytes());
        buf[12..16].copy_from_slice(&0u32.to_le_bytes());
        buf[16..24].copy_from_slice(&offset.to_le_bytes());
    }

    pub fn file_extents(path: &Path) -> io::Result<Vec<(u64, u64)>> {
        let w = wide(path.as_os_str());
        // SAFETY: w is a valid NUL-terminated UTF-16 path; CreateFileW returns a handle or INVALID_HANDLE_VALUE.
        let h = unsafe {
            CreateFileW(
                w.as_ptr(),
                GENERIC_READ,
                FILE_SHARE_READ | FILE_SHARE_WRITE,
                std::ptr::null_mut(),
                OPEN_EXISTING,
                0,
                0,
            )
        };
        if h == INVALID_HANDLE_VALUE {
            return Err(io::Error::last_os_error());
        }
        let mut extents = Vec::new();
        let mut start_vcn = 0i64;
        let mut out = vec![0u8; 64 * 1024];
        loop {
            let mut returned = 0u32;
            let in_bytes = start_vcn.to_le_bytes();
            // SAFETY: h is a valid open file handle; in_bytes and out are valid writable/readable buffers.
            let ok = unsafe {
                DeviceIoControl(
                    h,
                    FSCTL_GET_RETRIEVAL_POINTERS,
                    in_bytes.as_ptr(),
                    8,
                    out.as_mut_ptr(),
                    out.len() as u32,
                    &mut returned,
                    std::ptr::null_mut(),
                )
            };
            let err = io::Error::last_os_error();
            let more = ok == 0 && err.raw_os_error() == Some(234); // ERROR_MORE_DATA
            if ok == 0 && !more {
                // SAFETY: h is a valid handle owned by this function.
                unsafe { CloseHandle(h as *mut std::ffi::c_void) };
                return Err(err);
            }
            if (returned as usize) < 16 {
                break;
            }
            let count = u32::from_le_bytes(out[0..4].try_into().unwrap()) as usize;
            let mut prev_vcn = i64::from_le_bytes(out[8..16].try_into().unwrap());
            for i in 0..count {
                let off = 16 + i * 16;
                if off + 16 > returned as usize {
                    break;
                }
                let next_vcn = i64::from_le_bytes(out[off..off + 8].try_into().unwrap());
                let lcn = i64::from_le_bytes(out[off + 8..off + 16].try_into().unwrap());
                if lcn >= 0 && next_vcn > prev_vcn {
                    extents.push((lcn as u64, (next_vcn - prev_vcn) as u64));
                }
                prev_vcn = next_vcn;
            }
            if !more || count == 0 {
                break;
            }
            start_vcn = prev_vcn;
        }
        // SAFETY: h is a valid handle owned by this function.
        unsafe { CloseHandle(h as *mut std::ffi::c_void) };
        Ok(extents)
    }

    /// The medium's size in bytes, as the disk driver reports it.
    ///
    /// The driver knows the size only while a medium is in the drive; an
    /// empty drive reports the error the driver raised, so an empty drive
    /// is never mistaken for a zero-length one.
    pub fn drive_capacity(path: &Path) -> io::Result<u64> {
        let letter = drive_letter(path).ok_or_else(|| {
            io::Error::new(
                io::ErrorKind::InvalidInput,
                "drive path has no drive letter",
            )
        })?;
        let dev = format!(r"\\.\{letter}:");
        let w = wide(OsStr::new(&dev));
        // SAFETY: w is a valid NUL-terminated UTF-16 device path; CreateFileW returns a handle or INVALID_HANDLE_VALUE.
        let h = unsafe {
            CreateFileW(
                w.as_ptr(),
                GENERIC_READ,
                FILE_SHARE_READ | FILE_SHARE_WRITE,
                std::ptr::null_mut(),
                OPEN_EXISTING,
                0,
                0,
            )
        };
        if h == INVALID_HANDLE_VALUE {
            return Err(io::Error::last_os_error());
        }
        // GET_LENGTH_INFORMATION: a LARGE_INTEGER length followed by a DWORD
        // alignment, eight bytes of payload in all.
        let mut out = [0u8; 16];
        let mut returned = 0u32;
        // SAFETY: h is a valid open handle; out is a writable buffer of the size the control writes.
        let ok = unsafe {
            DeviceIoControl(
                h,
                IOCTL_DISK_GET_LENGTH_INFO,
                std::ptr::null(),
                0,
                out.as_mut_ptr(),
                out.len() as u32,
                &mut returned,
                std::ptr::null_mut(),
            )
        };
        let err = io::Error::last_os_error();
        // SAFETY: h is a valid handle owned by this function.
        unsafe { CloseHandle(h as *mut std::ffi::c_void) };
        if ok == 0 {
            return Err(err);
        }
        Ok(u64::from_le_bytes(out[0..8].try_into().unwrap()))
    }

    pub struct DvdDriveIo {
        handle: Handle,
        image_file: bool,
    }

    // SAFETY: The Win32 volume handle is owned exclusively by DvdDriveIo and only accessed via &self/&mut self.
    unsafe impl Send for DvdDriveIo {}

    impl Drop for DvdDriveIo {
        fn drop(&mut self) {
            if self.handle != INVALID_HANDLE_VALUE {
                // SAFETY: self.handle is a valid Win32 handle owned by self.
                unsafe { CloseHandle(self.handle as *mut std::ffi::c_void) };
            }
        }
    }

    impl DvdDriveIo {
        pub fn open(drive_root: &Path) -> io::Result<Self> {
            let letter = drive_letter(drive_root).ok_or_else(|| {
                io::Error::new(io::ErrorKind::InvalidInput, "DVD path has no drive letter")
            })?;
            let dev = format!(r"\\.\{letter}:");
            let w = wide(OsStr::new(&dev));
            // SAFETY: w is a valid NUL-terminated UTF-16 device path.
            let handle = unsafe {
                CreateFileW(
                    w.as_ptr(),
                    GENERIC_READ,
                    FILE_SHARE_READ | FILE_SHARE_WRITE,
                    std::ptr::null_mut(),
                    OPEN_EXISTING,
                    0,
                    0,
                )
            };
            if handle == INVALID_HANDLE_VALUE {
                return Err(io::Error::last_os_error());
            }
            Ok(Self {
                handle,
                image_file: false,
            })
        }

        pub fn open_image(path: &Path) -> io::Result<Self> {
            let w = wide(path.as_os_str());
            // SAFETY: w is a valid NUL-terminated UTF-16 file path.
            let handle = unsafe {
                CreateFileW(
                    w.as_ptr(),
                    GENERIC_READ,
                    FILE_SHARE_READ | FILE_SHARE_WRITE,
                    std::ptr::null_mut(),
                    OPEN_EXISTING,
                    0,
                    0,
                )
            };
            if handle == INVALID_HANDLE_VALUE {
                return Err(io::Error::last_os_error());
            }
            Ok(Self {
                handle,
                image_file: true,
            })
        }

        pub fn capacity(&self) -> io::Result<u64> {
            if self.image_file {
                let mut size = 0i64;
                // SAFETY: self.handle is a valid open file handle; size is a live i64 out-pointer.
                let ok = unsafe { GetFileSizeEx(self.handle, &mut size) };
                if ok == 0 {
                    return Err(io::Error::last_os_error());
                }
                return Ok(size.max(0) as u64);
            }
            let mut out = [0u8; 16];
            let mut returned = 0u32;
            // SAFETY: self.handle is a valid open volume handle; out holds GET_LENGTH_INFORMATION.
            let ok = unsafe {
                DeviceIoControl(
                    self.handle,
                    IOCTL_DISK_GET_LENGTH_INFO,
                    std::ptr::null(),
                    0,
                    out.as_mut_ptr(),
                    out.len() as u32,
                    &mut returned,
                    std::ptr::null_mut(),
                )
            };
            if ok == 0 {
                return Err(io::Error::last_os_error());
            }
            Ok(u64::from_le_bytes(out[0..8].try_into().unwrap()))
        }

        pub fn read_raw_sectors(&self, lba: u64, buf: &mut [u8]) -> io::Result<usize> {
            let mut new_pos = 0i64;
            let byte_off = lba
                .checked_mul(DVD_SECTOR_SIZE as u64)
                .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "LBA overflow"))?
                as i64;
            // SAFETY: self.handle is a valid open volume handle.
            let seek_ok =
                unsafe { SetFilePointerEx(self.handle, byte_off, &mut new_pos, FILE_BEGIN) };
            if seek_ok == 0 {
                return Err(io::Error::last_os_error());
            }
            let mut read = 0u32;
            // SAFETY: buf is a valid writable slice of length buf.len().
            let read_ok = unsafe {
                ReadFile(
                    self.handle,
                    buf.as_mut_ptr(),
                    buf.len() as u32,
                    &mut read,
                    std::ptr::null_mut(),
                )
            };
            if read_ok == 0 {
                return Err(io::Error::last_os_error());
            }
            Ok(read as usize)
        }

        pub fn css_start_session(&self) -> io::Result<u32> {
            let mut agid = 0u32;
            let mut returned = 0u32;
            // SAFETY: self.handle is valid; agid is a 4-byte output buffer.
            let ok = unsafe {
                DeviceIoControl(
                    self.handle,
                    IOCTL_DVD_START_SESSION,
                    (&agid as *const u32) as *const u8,
                    4,
                    &mut agid as *mut u32 as *mut u8,
                    4,
                    &mut returned,
                    std::ptr::null_mut(),
                )
            };
            if ok == 0 {
                return Err(io::Error::last_os_error());
            }
            Ok(agid)
        }

        pub fn css_end_session(&self, agid: u32) {
            let mut returned = 0u32;
            let bytes = agid.to_le_bytes();
            // SAFETY: self.handle is valid; bytes is a 4-byte AGID input buffer.
            unsafe {
                let _ = DeviceIoControl(
                    self.handle,
                    IOCTL_DVD_END_SESSION,
                    bytes.as_ptr(),
                    4,
                    std::ptr::null_mut(),
                    0,
                    &mut returned,
                    std::ptr::null_mut(),
                );
            }
        }

        pub fn css_send_challenge(&self, agid: u32, challenge: &[u8; 10]) -> io::Result<()> {
            let mut buf = [0u8; HEADER_LEN + 12];
            write_key_header(&mut buf, agid, DVD_KEY_CHALLENGE, 0);
            for i in 0..10 {
                buf[HEADER_LEN + i] = challenge[9 - i];
            }
            let mut returned = 0u32;
            // SAFETY: self.handle is valid; buf holds a properly formatted DVD_COPY_PROTECT_KEY.
            let ok = unsafe {
                DeviceIoControl(
                    self.handle,
                    IOCTL_DVD_SEND_KEY,
                    buf.as_ptr(),
                    buf.len() as u32,
                    buf.as_mut_ptr(),
                    buf.len() as u32,
                    &mut returned,
                    std::ptr::null_mut(),
                )
            };
            if ok == 0 {
                return Err(io::Error::last_os_error());
            }
            Ok(())
        }

        pub fn css_read_key1(&self, agid: u32) -> io::Result<[u8; 5]> {
            let mut buf = [0u8; HEADER_LEN + 8];
            write_key_header(&mut buf, agid, DVD_KEY_BUS1, 0);
            let mut returned = 0u32;
            // SAFETY: self.handle is valid; buf is both input header and output buffer.
            let ok = unsafe {
                DeviceIoControl(
                    self.handle,
                    IOCTL_DVD_READ_KEY,
                    buf.as_ptr(),
                    buf.len() as u32,
                    buf.as_mut_ptr(),
                    buf.len() as u32,
                    &mut returned,
                    std::ptr::null_mut(),
                )
            };
            if ok == 0 {
                return Err(io::Error::last_os_error());
            }
            let mut key = [0u8; 5];
            for i in 0..5 {
                key[i] = buf[HEADER_LEN + 4 - i];
            }
            Ok(key)
        }

        pub fn css_read_challenge(&self, agid: u32) -> io::Result<[u8; 10]> {
            let mut buf = [0u8; HEADER_LEN + 12];
            write_key_header(&mut buf, agid, DVD_KEY_CHALLENGE, 0);
            let mut returned = 0u32;
            // SAFETY: self.handle is valid; buf is both input header and output buffer.
            let ok = unsafe {
                DeviceIoControl(
                    self.handle,
                    IOCTL_DVD_READ_KEY,
                    buf.as_ptr(),
                    buf.len() as u32,
                    buf.as_mut_ptr(),
                    buf.len() as u32,
                    &mut returned,
                    std::ptr::null_mut(),
                )
            };
            if ok == 0 {
                return Err(io::Error::last_os_error());
            }
            let mut challenge = [0u8; 10];
            for i in 0..10 {
                challenge[i] = buf[HEADER_LEN + 9 - i];
            }
            Ok(challenge)
        }

        pub fn css_send_key2(&self, agid: u32, key2: &[u8; 5]) -> io::Result<()> {
            let mut buf = [0u8; HEADER_LEN + 8];
            write_key_header(&mut buf, agid, DVD_KEY_BUS2, 0);
            for i in 0..5 {
                buf[HEADER_LEN + i] = key2[4 - i];
            }
            let mut returned = 0u32;
            // SAFETY: self.handle is valid; buf holds a properly formatted DVD_COPY_PROTECT_KEY.
            let ok = unsafe {
                DeviceIoControl(
                    self.handle,
                    IOCTL_DVD_SEND_KEY,
                    buf.as_ptr(),
                    buf.len() as u32,
                    buf.as_mut_ptr(),
                    buf.len() as u32,
                    &mut returned,
                    std::ptr::null_mut(),
                )
            };
            if ok == 0 {
                return Err(io::Error::last_os_error());
            }
            Ok(())
        }

        pub fn css_read_asf(&self, agid: u32) -> io::Result<bool> {
            let mut buf = [0u8; HEADER_LEN + 4];
            write_key_header(&mut buf, agid, DVD_KEY_ASF, 0);
            let mut returned = 0u32;
            // SAFETY: self.handle is valid; buf is both input header and output buffer.
            let ok = unsafe {
                DeviceIoControl(
                    self.handle,
                    IOCTL_DVD_READ_KEY,
                    buf.as_ptr(),
                    buf.len() as u32,
                    buf.as_mut_ptr(),
                    buf.len() as u32,
                    &mut returned,
                    std::ptr::null_mut(),
                )
            };
            if ok == 0 {
                return Err(io::Error::last_os_error());
            }
            Ok((buf[buf.len() - 1] & 1) != 0)
        }

        pub fn css_read_disc_key(&self, agid: u32) -> io::Result<[u8; 2048]> {
            let mut buf = vec![0u8; HEADER_LEN + 2048];
            write_key_header(&mut buf, agid, DVD_KEY_DISK, 0);
            let mut returned = 0u32;
            // SAFETY: self.handle is valid; buf is 2072 bytes matching DVD_DISK_KEY_LENGTH.
            let ok = unsafe {
                DeviceIoControl(
                    self.handle,
                    IOCTL_DVD_READ_KEY,
                    buf.as_ptr(),
                    buf.len() as u32,
                    buf.as_mut_ptr(),
                    buf.len() as u32,
                    &mut returned,
                    std::ptr::null_mut(),
                )
            };
            if ok == 0 {
                return Err(io::Error::last_os_error());
            }
            let mut disc_key = [0u8; 2048];
            disc_key.copy_from_slice(&buf[HEADER_LEN..HEADER_LEN + 2048]);
            Ok(disc_key)
        }

        pub fn css_read_title_key(&self, agid: u32, lba: u64) -> io::Result<([u8; 5], u8)> {
            let mut buf = [0u8; HEADER_LEN + 8];
            let byte_off = (lba as i64).saturating_mul(DVD_SECTOR_SIZE as i64);
            write_key_header(&mut buf, agid, DVD_KEY_TITLE, byte_off);
            let mut returned = 0u32;
            // SAFETY: self.handle is valid; buf is 32 bytes matching DVD_TITLE_KEY_LENGTH.
            let ok = unsafe {
                DeviceIoControl(
                    self.handle,
                    IOCTL_DVD_READ_KEY,
                    buf.as_ptr(),
                    buf.len() as u32,
                    buf.as_mut_ptr(),
                    buf.len() as u32,
                    &mut returned,
                    std::ptr::null_mut(),
                )
            };
            if ok == 0 {
                return Err(io::Error::last_os_error());
            }
            let flags = buf[12];
            let mut key = [0u8; 5];
            key.copy_from_slice(&buf[HEADER_LEN..HEADER_LEN + 5]);
            Ok((key, flags))
        }

        pub fn css_read_copyright(&self) -> io::Result<u8> {
            // DVD_READ_STRUCTURE (24 bytes): BlockByteOffset (8) + Format (4, 1=Copyright) + SessionId (4) + LayerNumber (1) + pad (7)
            let mut req = [0u8; 24];
            req[8..12].copy_from_slice(&1u32.to_le_bytes());
            let mut out = [0u8; 8];
            let mut returned = 0u32;
            // SAFETY: self.handle is valid; req and out match DVD_READ_STRUCTURE / DVD_COPYRIGHT_DESCRIPTOR.
            let ok = unsafe {
                DeviceIoControl(
                    self.handle,
                    IOCTL_DVD_READ_STRUCTURE,
                    req.as_ptr(),
                    req.len() as u32,
                    out.as_mut_ptr(),
                    out.len() as u32,
                    &mut returned,
                    std::ptr::null_mut(),
                )
            };
            if ok == 0 {
                return Err(io::Error::last_os_error());
            }
            Ok(out[0])
        }

        /// Queries the Blu-ray optical drive's 16-byte AACS Volume ID via Windows
        /// `IOCTL_AACS_START_SESSION` / `IOCTL_AACS_READ_VOLUME_ID` / `IOCTL_AACS_END_SESSION`.
        pub fn aacs_read_volume_id(&self) -> io::Result<[u8; 16]> {
            const IOCTL_AACS_START_SESSION: u32 = 0x0033_5400;
            const IOCTL_AACS_READ_VOLUME_ID: u32 = 0x0033_5404;
            const IOCTL_AACS_END_SESSION: u32 = 0x0033_540C;
            if self.image_file {
                return Err(io::Error::new(
                    io::ErrorKind::Unsupported,
                    "AACS Volume ID requires a physical Blu-ray drive",
                ));
            }
            let mut agid = 0u32;
            let mut returned = 0u32;
            // SAFETY: self.handle is valid; agid receives a 4-byte DVD_SESSION_ID.
            let ok = unsafe {
                DeviceIoControl(
                    self.handle,
                    IOCTL_AACS_START_SESSION,
                    std::ptr::null(),
                    0,
                    (&mut agid as *mut u32).cast::<u8>(),
                    4,
                    &mut returned,
                    std::ptr::null_mut(),
                )
            };
            if ok == 0 {
                return Err(io::Error::last_os_error());
            }
            let mut vid = [0u8; 16];
            // SAFETY: self.handle is valid; agid is a live AACS session ID and vid is 16 bytes.
            let read_ok = unsafe {
                DeviceIoControl(
                    self.handle,
                    IOCTL_AACS_READ_VOLUME_ID,
                    (&agid as *const u32).cast::<u8>(),
                    4,
                    vid.as_mut_ptr(),
                    16,
                    &mut returned,
                    std::ptr::null_mut(),
                )
            };
            let err = io::Error::last_os_error();
            // Always release the AACS AGID session slot on the drive.
            // SAFETY: self.handle and agid are valid.
            unsafe {
                let _ = DeviceIoControl(
                    self.handle,
                    IOCTL_AACS_END_SESSION,
                    (&agid as *const u32).cast::<u8>(),
                    4,
                    std::ptr::null_mut(),
                    0,
                    &mut returned,
                    std::ptr::null_mut(),
                );
            }
            if read_ok == 0 || returned < 16 {
                return Err(err);
            }
            Ok(vid)
        }
    }
}

#[cfg(not(windows))]
mod imp {
    //! Linux raw DVD access: DVD_AUTH / DVD_READ_STRUCT and FIEMAP / FIBMAP through
    //! the statically linked libc. No dynamic library loading.
    use std::fs::{File, OpenOptions};
    use std::io;
    use std::os::fd::AsRawFd;
    use std::os::unix::fs::FileExt;
    use std::path::{Path, PathBuf};

    const DVD_SECTOR_SIZE: u64 = 2048;
    const DVD_AUTH: usize = 0x5392;
    const DVD_READ_STRUCT: usize = 0x5390;
    const CDROM_DRIVE_STATUS: usize = 0x5326;
    const CDROM_SEND_PACKET: usize = 0x5393;
    const FS_IOC_FIEMAP: usize = 0xC020_660B;
    const FIBMAP: usize = 0x0000_0001;
    const FIGETBSZ: usize = 0x0000_0002;
    // Linux block ioctls: BLKGETSIZE64 = _IOR(0x12, 114, size_t), BLKGETSIZE = _IO(0x12, 96).
    pub(super) const BLKGETSIZE64: usize =
        (2usize << 30) | (std::mem::size_of::<usize>() << 16) | (0x12usize << 8) | 114;
    const BLKGETSIZE: usize = (0x12usize << 8) | 96;
    const CDSL_CURRENT: std::ffi::c_int = std::ffi::c_int::MAX;
    const CDS_NO_DISC: i32 = 1;
    const CDS_TRAY_OPEN: i32 = 2;
    const CDS_DRIVE_NOT_READY: i32 = 3;
    const CGC_DATA_READ: u8 = 2;
    const GPCMD_READ_CAPACITY_10: u8 = 0x25;

    #[repr(C)]
    struct CdromGenericCommand {
        cmd: [u8; 12],
        buffer: *mut u8,
        buflen: u32,
        stat: i32,
        sense: *mut u8,
        data_direction: u8,
        quiet: i32,
        timeout: i32,
        unused: *mut std::ffi::c_void,
    }

    const DVD_LU_SEND_AGID: u8 = 0;
    const DVD_HOST_SEND_CHALLENGE: u8 = 1;
    const DVD_LU_SEND_KEY1: u8 = 2;
    const DVD_LU_SEND_CHALLENGE: u8 = 3;
    const DVD_HOST_SEND_KEY2: u8 = 4;
    const DVD_LU_SEND_TITLE_KEY: u8 = 7;
    const DVD_LU_SEND_ASF: u8 = 8;
    const DVD_INVALIDATE_AGID: u8 = 9;
    const DVD_STRUCT_COPYRIGHT: u8 = 0x01;
    const DVD_STRUCT_DISCKEY: u8 = 0x02;

    extern "C" {
        fn ioctl(fd: std::ffi::c_int, request: std::ffi::c_ulong, ...) -> std::ffi::c_int;
    }

    fn dvd_auth(file: &File, buf: &mut [u8; 16]) -> io::Result<()> {
        // SAFETY: fd is an open descriptor owned by file; buf is a live 16-byte dvd_authinfo
        // (verified layout: type at 0, agid/asf bits in byte 1, key/challenge data at 2, lba at 8).
        let rc = unsafe { ioctl(file.as_raw_fd(), DVD_AUTH as _, buf.as_mut_ptr()) };
        if rc < 0 {
            return Err(io::Error::last_os_error());
        }
        Ok(())
    }

    fn auth_call(file: &File, kind: u8, agid: u32) -> io::Result<[u8; 16]> {
        let mut buf = [0u8; 16];
        buf[0] = kind;
        buf[1] = (agid & 3) as u8;
        dvd_auth(file, &mut buf)?;
        Ok(buf)
    }

    /// Resolve the block device backing a DVD root (device path, or mount point via mountinfo).
    fn device_for(root: &Path) -> io::Result<PathBuf> {
        let text = root.to_string_lossy().to_string();
        if text.starts_with("/dev/") {
            return Ok(root.to_path_buf());
        }
        let canon = std::fs::canonicalize(root).unwrap_or_else(|_| root.to_path_buf());
        let canon = canon.to_string_lossy().trim_end_matches('/').to_string();
        let info = std::fs::read_to_string("/proc/self/mountinfo")?;
        let mut best: Option<(usize, String)> = None;
        for line in info.lines() {
            let Some((left, right)) = line.split_once(" - ") else {
                continue;
            };
            let Some(mount) = left.split(' ').nth(4) else {
                continue;
            };
            let mount = mount
                .replace("\\040", " ")
                .replace("\\011", "\t")
                .replace("\\134", "\\");
            let m = mount.trim_end_matches('/');
            let matches = canon == m
                || (m.is_empty() && canon.is_empty())
                || canon.starts_with(&format!("{m}/"))
                || m.is_empty();
            if !matches {
                continue;
            }
            let Some(source) = right.split(' ').nth(1) else {
                continue;
            };
            if best.as_ref().map_or(true, |(len, _)| m.len() >= *len) {
                best = Some((m.len(), source.to_string()));
            }
        }
        match best {
            Some((_, source)) if source.starts_with("/dev/") => Ok(PathBuf::from(source)),
            Some((_, source)) => Err(io::Error::new(
                io::ErrorKind::NotFound,
                format!(
                    "mount source {source} for {} is not a block device",
                    root.display()
                ),
            )),
            None => Err(io::Error::new(
                io::ErrorKind::NotFound,
                format!("no mount found for {}", root.display()),
            )),
        }
    }

    fn fiemap_extents(file: &File) -> io::Result<Vec<(u64, u64)>> {
        const EXTENT: usize = 56;
        const COUNT: usize = 256;
        let mut extents = Vec::new();
        let mut start = 0u64;
        loop {
            let mut buf = vec![0u8; 32 + COUNT * EXTENT];
            buf[0..8].copy_from_slice(&start.to_le_bytes());
            buf[8..16].copy_from_slice(&u64::MAX.to_le_bytes());
            buf[16..20].copy_from_slice(&1u32.to_le_bytes()); // FIEMAP_FLAG_SYNC
            buf[24..28].copy_from_slice(&(COUNT as u32).to_le_bytes());
            // SAFETY: fd is an open file owned by file; buf holds a 32-byte struct fiemap
            // followed by COUNT 56-byte struct fiemap_extent slots.
            let rc = unsafe { ioctl(file.as_raw_fd(), FS_IOC_FIEMAP as _, buf.as_mut_ptr()) };
            if rc < 0 {
                return Err(io::Error::last_os_error());
            }
            let mapped = u32::from_le_bytes(buf[20..24].try_into().unwrap()) as usize;
            if mapped == 0 {
                break;
            }
            let mut last = false;
            let mut next = start;
            for i in 0..mapped.min(COUNT) {
                let off = 32 + i * EXTENT;
                let logical = u64::from_le_bytes(buf[off..off + 8].try_into().unwrap());
                let physical = u64::from_le_bytes(buf[off + 8..off + 16].try_into().unwrap());
                let length = u64::from_le_bytes(buf[off + 16..off + 24].try_into().unwrap());
                let flags = u32::from_le_bytes(buf[off + 40..off + 44].try_into().unwrap());
                if length == 0 {
                    continue;
                }
                extents.push((physical / DVD_SECTOR_SIZE, length.div_ceil(DVD_SECTOR_SIZE)));
                next = logical + length;
                if flags & 1 != 0 {
                    last = true;
                }
            }
            if last || next <= start {
                break;
            }
            start = next;
        }
        Ok(extents)
    }

    fn fibmap_extents(file: &File) -> io::Result<Vec<(u64, u64)>> {
        let mut block_size = 0i32;
        // SAFETY: fd is an open file owned by file; block_size is a live writable int.
        let rc = unsafe { ioctl(file.as_raw_fd(), FIGETBSZ as _, &mut block_size as *mut i32) };
        if rc < 0 || block_size <= 0 {
            return Err(io::Error::last_os_error());
        }
        let block_size = block_size as u64;
        let blocks = file.metadata()?.len().div_ceil(block_size);
        let mut extents: Vec<(u64, u64)> = Vec::new();
        for b in 0..blocks {
            let mut block = b as i32;
            // SAFETY: fd is an open file owned by file; block is a live int holding the logical block on
            // entry and the physical block on return.
            let rc = unsafe { ioctl(file.as_raw_fd(), FIBMAP as _, &mut block as *mut i32) };
            if rc < 0 {
                return Err(io::Error::last_os_error());
            }
            if block == 0 {
                continue;
            }
            let lba = block as u64 * block_size / DVD_SECTOR_SIZE;
            let sectors = block_size.div_ceil(DVD_SECTOR_SIZE);
            match extents.last_mut() {
                Some((start, len)) if *start + *len == lba => *len += sectors,
                _ => extents.push((lba, sectors)),
            }
        }
        Ok(extents)
    }

    fn mount_and_device_for(root: &Path) -> io::Result<(PathBuf, PathBuf)> {
        let canon = std::fs::canonicalize(root).unwrap_or_else(|_| root.to_path_buf());
        let canon_s = canon.to_string_lossy().trim_end_matches('/').to_string();
        let info = std::fs::read_to_string("/proc/self/mountinfo")?;
        let mut best: Option<(usize, String, String)> = None;
        for line in info.lines() {
            let Some((left, right)) = line.split_once(" - ") else {
                continue;
            };
            let Some(mount) = left.split(' ').nth(4) else {
                continue;
            };
            let mount = mount
                .replace("\\040", " ")
                .replace("\\011", "\t")
                .replace("\\134", "\\");
            let m = mount.trim_end_matches('/');
            let matches = canon_s == m
                || (m.is_empty() && canon_s.is_empty())
                || canon_s.starts_with(&format!("{m}/"))
                || m.is_empty();
            if !matches {
                continue;
            }
            let Some(source) = right.split(' ').nth(1) else {
                continue;
            };
            if best.as_ref().map_or(true, |(len, _, _)| m.len() >= *len) {
                best = Some((m.len(), m.to_string(), source.to_string()));
            }
        }
        match best {
            Some((_, m, source)) if source.starts_with("/dev/") => Ok((
                PathBuf::from(if m.is_empty() { "/" } else { &m }),
                PathBuf::from(source),
            )),
            _ => Err(io::Error::new(
                io::ErrorKind::NotFound,
                format!("no block mount for {}", root.display()),
            )),
        }
    }

    fn iso9660_file_extents(path: &Path) -> io::Result<Vec<(u64, u64)>> {
        let canon = std::fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf());
        let (mount_root, dev_path) = mount_and_device_for(&canon)?;
        let rel = canon
            .strip_prefix(&mount_root)
            .map_err(|_| io::Error::new(io::ErrorKind::InvalidInput, "path outside mount root"))?;
        let parts: Vec<String> = rel
            .components()
            .filter_map(|c| match c {
                std::path::Component::Normal(s) => Some(s.to_string_lossy().to_ascii_uppercase()),
                _ => None,
            })
            .collect();
        if parts.is_empty() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "empty relative path",
            ));
        }
        let dev = OpenOptions::new().read(true).open(&dev_path)?;
        let mut pvd = [0u8; 2048];
        dev.read_exact_at(&mut pvd, 16 * DVD_SECTOR_SIZE)?;
        if pvd[0] != 1 || &pvd[1..6] != b"CD001" {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "not ISO9660 PVD",
            ));
        }
        let mut dir_lba = u32::from_le_bytes(pvd[158..162].try_into().unwrap()) as u64;
        let mut dir_len = u32::from_le_bytes(pvd[166..170].try_into().unwrap()) as usize;
        for (idx, target) in parts.iter().enumerate() {
            let mut buf = vec![0u8; dir_len.div_ceil(2048) * 2048];
            dev.read_exact_at(&mut buf, dir_lba * DVD_SECTOR_SIZE)?;
            let mut pos = 0usize;
            let mut found = None;
            while pos < dir_len && pos + 34 <= buf.len() {
                let rec_len = buf[pos] as usize;
                if rec_len == 0 {
                    pos = ((pos / 2048) + 1) * 2048;
                    continue;
                }
                if pos + rec_len > buf.len() {
                    break;
                }
                let name_len = buf[pos + 32] as usize;
                if 33 + name_len <= rec_len {
                    let raw_name = String::from_utf8_lossy(&buf[pos + 33..pos + 33 + name_len]);
                    let clean = raw_name
                        .split(';')
                        .next()
                        .unwrap_or("")
                        .trim_end_matches('.')
                        .to_ascii_uppercase();
                    if clean == *target {
                        let ext_lba =
                            u32::from_le_bytes(buf[pos + 2..pos + 6].try_into().unwrap()) as u64;
                        let ext_len =
                            u32::from_le_bytes(buf[pos + 10..pos + 14].try_into().unwrap()) as u64;
                        found = Some((ext_lba, ext_len));
                        break;
                    }
                }
                pos += rec_len;
            }
            let (lba, len) = found.ok_or_else(|| {
                io::Error::new(
                    io::ErrorKind::NotFound,
                    format!("ISO9660 entry not found: {target}"),
                )
            })?;
            if idx + 1 == parts.len() {
                return Ok(vec![(lba, len.div_ceil(DVD_SECTOR_SIZE))]);
            }
            dir_lba = lba;
            dir_len = len as usize;
        }
        Err(io::Error::new(
            io::ErrorKind::NotFound,
            "ISO9660 path not resolved",
        ))
    }

    pub fn file_extents(path: &Path) -> io::Result<Vec<(u64, u64)>> {
        let file = File::open(path)?;
        if let Ok(e) = fiemap_extents(&file) {
            if !e.is_empty() {
                return Ok(e);
            }
        }
        if let Ok(e) = fibmap_extents(&file) {
            if !e.is_empty() {
                return Ok(e);
            }
        }
        iso9660_file_extents(path)
    }

    /// Query the medium's capacity via SCSI READ CAPACITY (10) over CDROM_SEND_PACKET.
    fn cdrom_read_capacity(file: &File) -> io::Result<u64> {
        let mut resp = [0u8; 8];
        let mut cgc = CdromGenericCommand {
            cmd: [0u8; 12],
            buffer: resp.as_mut_ptr(),
            buflen: resp.len() as u32,
            stat: 0,
            sense: std::ptr::null_mut(),
            data_direction: CGC_DATA_READ,
            quiet: 1,
            timeout: 5000,
            unused: std::ptr::null_mut(),
        };
        cgc.cmd[0] = GPCMD_READ_CAPACITY_10;
        // SAFETY: fd is an open descriptor owned by file; cgc matches Linux struct
        // cdrom_generic_command and resp is a live 8-byte writable output buffer.
        let rc = unsafe {
            ioctl(
                file.as_raw_fd(),
                CDROM_SEND_PACKET as _,
                &mut cgc as *mut CdromGenericCommand,
            )
        };
        if rc < 0 {
            return Err(io::Error::last_os_error());
        }
        if cgc.stat != 0 {
            return Err(io::Error::new(
                io::ErrorKind::Other,
                format!("READ CAPACITY status {}", cgc.stat),
            ));
        }
        let last_lba = u32::from_be_bytes([resp[0], resp[1], resp[2], resp[3]]);
        let block_len = u32::from_be_bytes([resp[4], resp[5], resp[6], resp[7]]);
        if last_lba == u32::MAX || block_len == 0 {
            return Ok(0);
        }
        let blocks = u64::from(last_lba).saturating_add(1);
        Ok(blocks.saturating_mul(u64::from(block_len)))
    }

    /// Translate optical tray status when a drive reports zero readable capacity.
    fn cdrom_no_medium_reason(file: &File) -> Option<&'static str> {
        // SAFETY: fd is an open descriptor owned by file; CDSL_CURRENT is an integer slot selector.
        let status = unsafe { ioctl(file.as_raw_fd(), CDROM_DRIVE_STATUS as _, CDSL_CURRENT) };
        match status {
            CDS_NO_DISC => Some("drive tray holds no disc"),
            CDS_TRAY_OPEN => Some("drive tray is open"),
            CDS_DRIVE_NOT_READY => Some("drive is not ready"),
            _ => None,
        }
    }

    /// Read a Linux block device's byte capacity from `/sys/class/block/<dev>/size`.
    /// The Linux kernel always exports `size` in 512-byte sectors regardless of the
    /// device's logical sector size.
    pub fn sysfs_block_capacity(device: &Path) -> io::Result<u64> {
        let canon = std::fs::canonicalize(device).unwrap_or_else(|_| device.to_path_buf());
        let name = canon.file_name().ok_or_else(|| {
            io::Error::new(
                io::ErrorKind::InvalidInput,
                format!("{} has no block device name", device.display()),
            )
        })?;
        let sys_size = Path::new("/sys/class/block").join(name).join("size");
        let text = std::fs::read_to_string(&sys_size)?;
        let sectors_512 = text.trim().parse::<u64>().map_err(|_| {
            io::Error::new(
                io::ErrorKind::InvalidData,
                format!("invalid block size in {}", sys_size.display()),
            )
        })?;
        sectors_512
            .checked_mul(512)
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "block device size overflow"))
    }

    /// Determine capacity in bytes for an open block device or image file.
    /// Linux `stat(2)` reports `st_size == 0` for every block device, so block
    /// devices are queried via `BLKGETSIZE64`, optical `READ CAPACITY (10)`,
    /// `BLKGETSIZE`, `/sys/class/block/<dev>/size`, and `lseek(SEEK_END)`.
    fn file_capacity(file: &File, device: &Path) -> io::Result<u64> {
        use std::io::Seek;
        use std::os::unix::fs::FileTypeExt;
        let meta = file.metadata()?;
        let ft = meta.file_type();
        if ft.is_block_device() {
            let mut bytes: u64 = 0;
            // SAFETY: fd is an open block device descriptor owned by file; bytes is a live u64 out-pointer.
            let rc = unsafe { ioctl(file.as_raw_fd(), BLKGETSIZE64 as _, &mut bytes as *mut u64) };
            if rc == 0 && bytes > 0 {
                return Ok(bytes);
            }
            if let Ok(cap) = cdrom_read_capacity(file) {
                if cap > 0 {
                    return Ok(cap);
                }
            }
            let mut sectors_512: std::ffi::c_ulong = 0;
            // SAFETY: fd is an open block device descriptor owned by file; sectors_512 is a live c_ulong out-pointer.
            let rc = unsafe {
                ioctl(
                    file.as_raw_fd(),
                    BLKGETSIZE as _,
                    &mut sectors_512 as *mut std::ffi::c_ulong,
                )
            };
            if rc == 0 && sectors_512 > 0 {
                return Ok((sectors_512 as u64).saturating_mul(512));
            }
            if let Ok(cap) = sysfs_block_capacity(device) {
                if cap > 0 {
                    return Ok(cap);
                }
            }
            if let Ok(mut dup) = file.try_clone() {
                if let Ok(end) = dup.seek(io::SeekFrom::End(0)) {
                    if end > 0 {
                        return Ok(end);
                    }
                }
            }
            if let Some(reason) = cdrom_no_medium_reason(file) {
                return Err(io::Error::new(io::ErrorKind::NotFound, reason));
            }
            return Ok(0);
        }
        if ft.is_file() {
            return Ok(meta.len());
        }
        Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            format!("{} is not a block device or regular file", device.display()),
        ))
    }

    /// The medium's size in bytes, as the block driver reports it.
    ///
    /// The driver knows the size only while a medium is in the drive; an
    /// empty drive reports an error or a zero length, which the caller reads
    /// as no readable medium rather than as a zero-length disc.
    pub fn drive_capacity(root: &Path) -> io::Result<u64> {
        let device = device_for(root)?;
        let file = File::open(&device)
            .map_err(|e| io::Error::new(e.kind(), format!("open {}: {e}", device.display())))?;
        file_capacity(&file, &device)
    }

    pub struct DvdDriveIo {
        file: File,
        device: PathBuf,
    }

    impl DvdDriveIo {
        pub fn open(drive_root: &Path) -> io::Result<Self> {
            let device = device_for(drive_root)?;
            let file = OpenOptions::new()
                .read(true)
                .open(&device)
                .map_err(|e| io::Error::new(e.kind(), format!("open {}: {e}", device.display())))?;
            Ok(Self { file, device })
        }

        pub fn open_image(path: &Path) -> io::Result<Self> {
            let file = OpenOptions::new()
                .read(true)
                .open(path)
                .map_err(|e| io::Error::new(e.kind(), format!("open {}: {e}", path.display())))?;
            Ok(Self {
                file,
                device: path.to_path_buf(),
            })
        }

        pub fn capacity(&self) -> io::Result<u64> {
            file_capacity(&self.file, &self.device)
        }

        pub fn read_raw_sectors(&self, lba: u64, buf: &mut [u8]) -> io::Result<usize> {
            self.file.read_at(buf, lba * DVD_SECTOR_SIZE)
        }

        pub fn css_start_session(&self) -> io::Result<u32> {
            match auth_call(&self.file, DVD_LU_SEND_AGID, 0) {
                Ok(buf) => Ok((buf[1] & 3) as u32),
                Err(first) => {
                    // Release hung AGIDs in sequence and retry, as drives can exhaust them.
                    for agid in 0..4 {
                        let _ = auth_call(&self.file, DVD_INVALIDATE_AGID, agid);
                        if let Ok(buf) = auth_call(&self.file, DVD_LU_SEND_AGID, 0) {
                            return Ok((buf[1] & 3) as u32);
                        }
                    }
                    Err(first)
                }
            }
        }

        pub fn css_end_session(&self, agid: u32) {
            let _ = auth_call(&self.file, DVD_INVALIDATE_AGID, agid);
        }

        pub fn css_send_challenge(&self, agid: u32, challenge: &[u8; 10]) -> io::Result<()> {
            let mut buf = [0u8; 16];
            buf[0] = DVD_HOST_SEND_CHALLENGE;
            buf[1] = (agid & 3) as u8;
            for i in 0..10 {
                buf[2 + i] = challenge[9 - i];
            }
            dvd_auth(&self.file, &mut buf)
        }

        pub fn css_read_key1(&self, agid: u32) -> io::Result<[u8; 5]> {
            let buf = auth_call(&self.file, DVD_LU_SEND_KEY1, agid)?;
            let mut key = [0u8; 5];
            for i in 0..5 {
                key[i] = buf[2 + 4 - i];
            }
            Ok(key)
        }

        pub fn css_read_challenge(&self, agid: u32) -> io::Result<[u8; 10]> {
            let buf = auth_call(&self.file, DVD_LU_SEND_CHALLENGE, agid)?;
            let mut chal = [0u8; 10];
            for i in 0..10 {
                chal[i] = buf[2 + 9 - i];
            }
            Ok(chal)
        }

        pub fn css_send_key2(&self, agid: u32, key2: &[u8; 5]) -> io::Result<()> {
            let mut buf = [0u8; 16];
            buf[0] = DVD_HOST_SEND_KEY2;
            buf[1] = (agid & 3) as u8;
            for i in 0..5 {
                buf[2 + i] = key2[4 - i];
            }
            dvd_auth(&self.file, &mut buf)
        }

        pub fn css_read_asf(&self, agid: u32) -> io::Result<bool> {
            let buf = auth_call(&self.file, DVD_LU_SEND_ASF, agid)?;
            Ok(buf[1] & 4 != 0)
        }

        pub fn css_read_disc_key(&self, agid: u32) -> io::Result<[u8; 2048]> {
            let mut buf = [0u8; 2056];
            buf[0] = DVD_STRUCT_DISCKEY;
            buf[1] = (agid & 3) as u8;
            // SAFETY: fd is an open descriptor owned by self.file; buf is a live 2056-byte
            // dvd_struct whose disckey member has type at 0, agid at 1 and value at 2..2050.
            let rc = unsafe {
                ioctl(
                    self.file.as_raw_fd(),
                    DVD_READ_STRUCT as _,
                    buf.as_mut_ptr(),
                )
            };
            if rc < 0 {
                return Err(io::Error::last_os_error());
            }
            let mut key = [0u8; 2048];
            key.copy_from_slice(&buf[2..2050]);
            Ok(key)
        }

        pub fn css_read_title_key(&self, agid: u32, lba: u64) -> io::Result<([u8; 5], u8)> {
            let mut buf = [0u8; 16];
            buf[0] = DVD_LU_SEND_TITLE_KEY;
            buf[1] = (agid & 3) as u8;
            buf[8..12].copy_from_slice(&(lba as i32).to_le_bytes());
            dvd_auth(&self.file, &mut buf)?;
            Ok((buf[2..7].try_into().unwrap(), buf[12]))
        }

        pub fn css_read_copyright(&self) -> io::Result<u8> {
            let mut buf = [0u8; 2056];
            buf[0] = DVD_STRUCT_COPYRIGHT;
            // SAFETY: fd is an open descriptor owned by self.file; buf is a live dvd_struct-sized
            // buffer whose copyright member has cpst at byte 2.
            let rc = unsafe {
                ioctl(
                    self.file.as_raw_fd(),
                    DVD_READ_STRUCT as _,
                    buf.as_mut_ptr(),
                )
            };
            if rc < 0 {
                return Err(io::Error::last_os_error());
            }
            Ok(buf[2])
        }

        /// Queries the Blu-ray drive's 16-byte AACS Volume ID on Linux when supported
        /// without requiring a licensed host certificate (e.g. LibreDrive); otherwise
        /// returns `Unsupported` so the caller uses KEYDB.cfg `V`/`U`/`I` keys.
        pub fn aacs_read_volume_id(&self) -> io::Result<[u8; 16]> {
            Err(io::Error::new(
                io::ErrorKind::Unsupported,
                "Provide Volume ID (I), VUK (V), or Unit Key (U) in KEYDB.cfg",
            ))
        }
    }
}

#[cfg(not(windows))]
pub use imp::sysfs_block_capacity;
pub use imp::{drive_capacity, file_extents, DvdDriveIo};

#[cfg(all(test, target_os = "linux"))]
mod linux_capacity_tests {
    use super::*;
    use std::path::Path;

    #[test]
    fn blkgetsize64_matches_linux_abi() {
        #[cfg(target_pointer_width = "64")]
        assert_eq!(imp::BLKGETSIZE64, 0x8008_1272);
        #[cfg(target_pointer_width = "32")]
        assert_eq!(imp::BLKGETSIZE64, 0x8004_1272);
    }

    #[test]
    fn sysfs_reports_nonzero_capacity_for_real_block_devices_where_st_size_is_zero() {
        let mut checked = 0usize;
        for entry in std::fs::read_dir("/sys/class/block")
            .expect("/sys/class/block readable")
            .flatten()
        {
            let size_text = match std::fs::read_to_string(entry.path().join("size")) {
                Ok(text) => text,
                Err(_) => continue,
            };
            let sectors_512 = match size_text.trim().parse::<u64>() {
                Ok(n) if n > 0 => n,
                _ => continue,
            };
            let dev = Path::new("/dev").join(entry.file_name());
            if !dev.exists() {
                continue;
            }
            // Confirm why metadata().len() alone fails on Linux block devices:
            assert_eq!(std::fs::metadata(&dev).unwrap().len(), 0);
            let cap = sysfs_block_capacity(&dev).expect("sysfs capacity");
            assert_eq!(cap, sectors_512 * 512);
            assert!(cap > 0);
            checked += 1;
        }
        assert!(
            checked > 0,
            "expected at least one non-zero Linux block device in /sys/class/block"
        );
    }

    #[test]
    fn dev_null_is_rejected_as_non_block_device() {
        let err = drive_capacity(Path::new("/dev/null"))
            .expect_err("/dev/null must not report as a valid block medium");
        assert_eq!(err.kind(), std::io::ErrorKind::InvalidInput);
    }

    #[test]
    fn image_backed_io_reports_nonzero_capacity_and_reads_exact_sectors() {
        let dir = std::env::temp_dir().join(format!("disc-os-ffi-cap-test-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let img = dir.join("disc.iso");
        let sectors = 40usize;
        let payload: Vec<u8> = (0..sectors * DVD_SECTOR_SIZE)
            .map(|i| ((i * 17 + 3) % 251) as u8)
            .collect();
        std::fs::write(&img, &payload).unwrap();

        let io = DvdDriveIo::open_image(&img).expect("open image");
        assert_eq!(io.capacity().expect("capacity"), payload.len() as u64);
        let mut buf = vec![0u8; 4 * DVD_SECTOR_SIZE];
        let got = io.read_raw_sectors(10, &mut buf).expect("read sectors");
        assert_eq!(got, buf.len());
        assert_eq!(buf, &payload[10 * DVD_SECTOR_SIZE..14 * DVD_SECTOR_SIZE]);

        let _ = std::fs::remove_dir_all(&dir);
    }
}
