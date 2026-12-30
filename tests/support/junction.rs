use std::{
    fs::{self, OpenOptions},
    os::windows::{ffi::OsStrExt, fs::OpenOptionsExt, io::AsRawHandle},
    path::Path,
};

/// Build a mount-point reparse buffer directly so the junction case also
/// exercises hosts without the symbolic-link creation privilege.
pub fn create(link: &Path, target: &Path) {
    #[link(name = "kernel32")]
    extern "system" {
        fn DeviceIoControl(
            handle: *mut std::ffi::c_void,
            code: u32,
            input: *const u8,
            input_len: u32,
            output: *mut u8,
            output_len: u32,
            returned: *mut u32,
            overlapped: *mut std::ffi::c_void,
        ) -> i32;
    }
    let full = fs::canonicalize(target).unwrap();
    let name = full.as_os_str().encode_wide().collect::<Vec<_>>();
    assert_eq!(&name[..4], &[92, 92, 63, 92]);
    let substitute: Vec<_> = [92, 63, 63, 92]
        .into_iter()
        .chain(name[4..].iter().copied())
        .collect();
    let display = &name[4..];
    let n = u16::try_from(substitute.len() * 2).unwrap();
    let m = u16::try_from(display.len() * 2).unwrap();
    let mut data = 0xa0000003u32.to_le_bytes().to_vec();
    for v in [n + m + 12, 0, 0, n, n + 2, m] {
        data.extend(v.to_le_bytes());
    }
    for &v in substitute
        .iter()
        .chain([0].iter())
        .chain(display)
        .chain([0].iter())
    {
        data.extend(v.to_le_bytes());
    }
    fs::create_dir(link).unwrap();
    let file = OpenOptions::new()
        .write(true)
        .custom_flags(0x02200000)
        .open(link)
        .unwrap();
    let mut returned = 0;
    // SAFETY: The handle stays open for this synchronous call and data owns
    // the complete FSCTL_SET_REPARSE_POINT input, including both terminators.
    let result = unsafe {
        DeviceIoControl(
            file.as_raw_handle(),
            0x900a4,
            data.as_ptr(),
            data.len() as u32,
            std::ptr::null_mut(),
            0,
            &mut returned,
            std::ptr::null_mut(),
        )
    };
    assert_ne!(result, 0, "{}", std::io::Error::last_os_error());
}
