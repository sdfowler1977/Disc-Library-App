// Never replace a movie if another writer publishes between verification and rename.
pub(crate) fn publish(part: &Path, end: &Path) -> R<()> {
    use std::{ffi::CString, os::unix::ffi::OsStrExt};
    unsafe extern "C" {
        fn renameat2(d1: i32, a: *const i8, d2: i32, b: *const i8, flags: u32) -> i32;
    }
    let path = |p: &Path| CString::new(p.as_os_str().as_bytes()).map_err(|e| e.to_string());
    if unsafe { renameat2(-100, path(part)?.as_ptr(), -100, path(end)?.as_ptr(), 1) } == 0 {
        return Ok(());
    }
    let err = std::io::Error::last_os_error();
    if !matches!(err.raw_os_error(), Some(22 | 38 | 95)) {
        return Err(err.to_string());
    }
    fs::hard_link(part, end).msg()?;
    if let Err(e)=fs::remove_file(part){
        let _=fs::remove_file(end);
        return Err(e.to_string())
    }
    Ok(())
}
fn reserve(path: &Path, n: u64) -> R<()> {
    use std::{ffi::CString, os::unix::ffi::OsStrExt};
    #[repr(C)]
    struct Stats {
        size: u64,
        frag: u64,
        blocks: u64,
        free: u64,
        avail: u64,
        rest: [u64; 24],
    }
    unsafe extern "C" {
        fn statvfs(p: *const i8, b: *mut Stats) -> i32;
    }
    let path_c = CString::new(path.as_os_str().as_bytes()).map_err(|e| e.to_string())?;
    let mut stats: Stats = unsafe { std::mem::zeroed() };
    if unsafe { statvfs(path_c.as_ptr(), &mut stats) } != 0 {
        return Err(std::io::Error::last_os_error().to_string());
    }
    if stats.avail.saturating_mul(stats.frag) < n.saturating_add(32 * 1024 * 1024) {
        return Err(format!(
            "Low space. Need {:.1} GB on {}",
            n as f64 / 1e9,
            path.display()
        ));
    }
    Ok(())
}
#[test]
fn publish_does_not_replace() {
    let d = std::env::temp_dir().join(id());
    fs::create_dir(&d).unwrap();
    let (part, end) = (d.join("part"), d.join("final"));
    fs::write(&part, "new").unwrap();
    fs::write(&end, "old").unwrap();
    assert!(publish(&part, &end).is_err());
    assert_eq!(fs::read_to_string(&end).unwrap(), "old");
    fs::remove_file(&end).unwrap();
    publish(&part, &end).unwrap();
    assert_eq!(fs::read_to_string(&end).unwrap(), "new");
    fs::remove_dir_all(d).unwrap();
}
