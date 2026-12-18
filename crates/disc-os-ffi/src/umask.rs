#[cfg(target_os="linux")]
unsafe {
    extern "C" {
        fn umask(m: u32) -> u32;
    }
    umask(0o077);
}
