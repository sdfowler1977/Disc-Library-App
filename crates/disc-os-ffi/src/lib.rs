//! Thin safe wrappers over OS FFI calls. All unsafe blocks in this repository
//! are isolated in this crate with explicit SAFETY invariants.

pub mod accel;
pub mod capture_devices;
pub mod cdda;
pub mod compute;
pub mod drives;
pub mod encode_settings;
pub mod dvd_css_io;
pub mod fs;
pub mod pipewire_audio;
#[cfg(any(windows, test))]
pub mod audio_sessions;
#[cfg(target_os = "linux")]
pub mod window_inventory;
pub mod optical_burn;
pub mod pure_tls;
pub mod signal;
pub mod simd_kernels;
pub mod stop_signal;
pub mod tls_http;
#[cfg(target_os = "linux")]
pub(crate) mod tls_rust;
pub mod tray_win;
pub mod umask;
#[cfg(windows)]
pub mod platform_win;
#[cfg(target_os = "linux")]
pub mod platform_linux;
#[cfg(target_os = "linux")]
pub mod wayland_client;

pub mod audio_linux;
pub mod audio_out;
pub mod h264_annexb;
pub mod midi;
pub mod vcam_com;
pub mod vcam_win;
pub mod wayland_pipewire;
#[cfg(windows)]
pub mod media_mf;
#[cfg(target_os = "linux")]
pub mod media_linux;
pub mod vulkan_video;
#[cfg(windows)]
pub mod capture_win;

/// Canonical Windows kernel32 handle-close declaration shared across all
/// Windows FFI modules in this crate so `CloseHandle` has a single extern
/// signature everywhere.
#[cfg(windows)]
pub(crate) mod win_kernel {
    #[link(name = "kernel32")]
    extern "system" {
        pub(crate) fn CloseHandle(handle: *mut core::ffi::c_void) -> i32;
    }
}
