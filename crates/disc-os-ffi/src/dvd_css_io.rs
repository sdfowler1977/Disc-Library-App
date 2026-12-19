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
    const IOCTL_DVD_START_SESSION: u32 = 0x0033_0400;
    const IOCTL_DVD_READ_KEY: u32 = 0x0033_0404;
    const IOCTL_DVD_SEND_KEY: u32 = 0x0033_0408;
    const IOCTL_DVD_END_SESSION: u32 = 0x0033_040C;
    const IOCTL_DVD_READ_STRUCTURE: u32 = 0x0033_0450;

    const DVD_KEY_CHALLENGE: u32 = 0;
    const DVD_KEY_BUS1: u32 = 1;
    const DVD_KEY_BUS2: u32 = 2;
    const DVD_KEY_DISK: u32 = 3;
    const DVD_KEY_TITLE: u32 = 4;
    const DVD_KEY_ASF: u32 = 5;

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
        fn CloseHandle(h: Handle) -> i32;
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
    }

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
                unsafe { CloseHandle(h) };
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
        unsafe { CloseHandle(h) };
        Ok(extents)
    }

    pub struct DvdDriveIo {
        handle: Handle,
    }

    // SAFETY: The Win32 volume handle is owned exclusively by DvdDriveIo and only accessed via &self/&mut self.
    unsafe impl Send for DvdDriveIo {}

    impl Drop for DvdDriveIo {
        fn drop(&mut self) {
            if self.handle != INVALID_HANDLE_VALUE {
                // SAFETY: self.handle is a valid Win32 handle owned by self.
                unsafe { CloseHandle(self.handle) };
            }
        }
    }

    impl DvdDriveIo {
        pub fn open(drive_root: &Path) -> io::Result<Self> {
            let letter = drive_letter(drive_root).ok_or_else(|| {
                io::Error::new(io::ErrorKind::InvalidInput, "DVD path has no drive letter")
            })?;
            let dev = format!(r"\.{letter}:");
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
            Ok(Self { handle })
        }

        pub fn read_raw_sectors(&self, lba: u64, buf: &mut [u8]) -> io::Result<usize> {
            let mut new_pos = 0i64;
            let byte_off = lba
                .checked_mul(DVD_SECTOR_SIZE as u64)
                .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "LBA overflow"))?
                as i64;
            // SAFETY: self.handle is a valid open volume handle.
            let seek_ok = unsafe { SetFilePointerEx(self.handle, byte_off, &mut new_pos, FILE_BEGIN) };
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
                    std::ptr::null(),
                    0,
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
                    std::ptr::null_mut(),
                    0,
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
                    std::ptr::null_mut(),
                    0,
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
            Ok((buf[HEADER_LEN] & 1) != 0)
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
    }
}

#[cfg(not(windows))]
mod imp {
    use std::io;
    use std::path::Path;

    pub fn file_extents(_path: &Path) -> io::Result<Vec<(u64, u64)>> {
        Err(io::Error::new(
            io::ErrorKind::Unsupported,
            "raw file extent lookup is Windows-specific",
        ))
    }

    pub struct DvdDriveIo;

    impl DvdDriveIo {
        pub fn open(_drive_root: &Path) -> io::Result<Self> {
            Err(io::Error::new(
                io::ErrorKind::Unsupported,
                "raw DVD IOCTL access unavailable on this target",
            ))
        }
        pub fn read_raw_sectors(&self, _lba: u64, _buf: &mut [u8]) -> io::Result<usize> {
            Err(io::Error::new(io::ErrorKind::Unsupported, "unsupported"))
        }
        pub fn css_start_session(&self) -> io::Result<u32> {
            Err(io::Error::new(io::ErrorKind::Unsupported, "unsupported"))
        }
        pub fn css_end_session(&self, _agid: u32) {}
        pub fn css_send_challenge(&self, _agid: u32, _challenge: &[u8; 10]) -> io::Result<()> {
            Err(io::Error::new(io::ErrorKind::Unsupported, "unsupported"))
        }
        pub fn css_read_key1(&self, _agid: u32) -> io::Result<[u8; 5]> {
            Err(io::Error::new(io::ErrorKind::Unsupported, "unsupported"))
        }
        pub fn css_read_challenge(&self, _agid: u32) -> io::Result<[u8; 10]> {
            Err(io::Error::new(io::ErrorKind::Unsupported, "unsupported"))
        }
        pub fn css_send_key2(&self, _agid: u32, _key2: &[u8; 5]) -> io::Result<()> {
            Err(io::Error::new(io::ErrorKind::Unsupported, "unsupported"))
        }
        pub fn css_read_asf(&self, _agid: u32) -> io::Result<bool> {
            Err(io::Error::new(io::ErrorKind::Unsupported, "unsupported"))
        }
        pub fn css_read_disc_key(&self, _agid: u32) -> io::Result<[u8; 2048]> {
            Err(io::Error::new(io::ErrorKind::Unsupported, "unsupported"))
        }
        pub fn css_read_title_key(&self, _agid: u32, _lba: u64) -> io::Result<([u8; 5], u8)> {
            Err(io::Error::new(io::ErrorKind::Unsupported, "unsupported"))
        }
        pub fn css_read_copyright(&self) -> io::Result<u8> {
            Err(io::Error::new(io::ErrorKind::Unsupported, "unsupported"))
        }
    }
}

pub use imp::{file_extents, DvdDriveIo};
