//! Thin safe wrappers over OS FFI calls. All unsafe blocks in this repository
//! are isolated in this crate with explicit SAFETY invariants.

pub mod accel;
#[cfg(target_os = "windows")]
pub mod audio_windows;
#[cfg(target_os = "linux")]
pub mod audio_linux;
pub mod capture_devices;
pub mod compute;
pub mod drives;
pub mod encode_settings;
pub mod dvd_css_io;
pub mod fs;
pub mod signal;
pub mod tls_http;
pub mod tray_win;
pub mod umask;
#[cfg(windows)]
pub mod platform_win;
#[cfg(target_os = "linux")]
pub mod platform_linux;

#[cfg(windows)]
pub mod media_mf;
#[cfg(target_os = "linux")]
pub mod media_linux;
#[cfg(windows)]
pub mod capture_win;
