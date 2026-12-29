//! V4L2 video output. Require the driver to accept the exact memory layout.
use std::{
    fs::{File, OpenOptions},
    os::{fd::AsRawFd, unix::fs::OpenOptionsExt},
    path::Path,
};

#[repr(C, align(8))]
struct Format {
    kind: u32,
    padding: u32,
    // v4l2_format.fmt.raw_data, aligned for the union on 64-bit targets.
    fields: [u32; 50],
}

extern "C" {
    fn ioctl(fd: std::ffi::c_int, request: std::ffi::c_ulong, ...) -> std::ffi::c_int;
}

pub fn open(path: &Path, width: u32, height: u32) -> Result<File, String> {
    let stride = width.checked_mul(4).ok_or("Camera stride overflow")?;
    let bytes = stride.checked_mul(height).ok_or("Camera size overflow")?;
    let mut format = Format {
        kind: 2,
        padding: 0,
        fields: [0; 50],
    };
    let bgra = u32::from_le_bytes(*b"BGR4");
    format.fields[..7].copy_from_slice(&[width, height, bgra, 1, stride, bytes, 8]);
    let file = OpenOptions::new()
        .write(true)
        .custom_flags(0x800)
        .open(path)
        .map_err(|e| e.to_string())?;
    // SAFETY: VIDIOC_S_FMT receives a writable v4l2_format for the duration of the call.
    if unsafe { ioctl(file.as_raw_fd(), 0xc0d05605, &mut format) } < 0 {
        return Err(std::io::Error::last_os_error().to_string());
    }
    if format.fields[..3] != [width, height, bgra]
        || format.fields[4] != stride
        || format.fields[5] != bytes
    {
        return Err("Video output declined packed BGRA at the program size".into());
    }
    Ok(file)
}
