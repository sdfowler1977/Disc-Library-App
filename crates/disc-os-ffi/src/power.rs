//! Orderly power requests for the operating system: suspend or power off.
//!
//! The conversion queue's completion actions ask for these once a countdown
//! ends. Every platform implementation is a pure FFI or wire-protocol call;
//! no external process is spawned.

#[cfg(windows)]
pub fn request_power(sleep: bool) -> Result<(), String> {
    crate::platform_win::request_power(sleep)
}

#[cfg(target_os = "linux")]
pub fn request_power(sleep: bool) -> Result<(), String> {
    crate::wayland_pipewire::request_power(sleep)
}

#[cfg(not(any(windows, target_os = "linux")))]
pub fn request_power(_sleep: bool) -> Result<(), String> {
    Err("OS power requests are unsupported on this platform".into())
}
