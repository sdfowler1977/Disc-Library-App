//! Process umask wrapper (Linux).

#[cfg(target_os = "linux")]
pub fn set_umask(mask: u32) -> u32 {
    extern "C" {
        fn umask(m: u32) -> u32;
    }
    // SAFETY: POSIX umask(2) accepts any mode_t bitmask and cannot fail.
    unsafe { umask(mask) }
}

#[cfg(not(target_os = "linux"))]
pub fn set_umask(_mask: u32) -> u32 {
    0
}
