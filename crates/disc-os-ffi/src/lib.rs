//! Thin safe wrappers over OS FFI calls. All unsafe blocks in this repository
//! are isolated in this crate with explicit SAFETY invariants.

pub mod accel;
pub mod capture_devices;
pub mod cdda;
pub mod compute;
pub mod cpu_load;
pub mod video_decode;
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
pub mod power;
pub mod pure_tls;
pub mod signal;
pub mod simd;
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
pub mod x11_wire;
#[cfg(target_os = "linux")]
pub mod wayland_client;

#[cfg(target_os = "linux")]
pub mod audio_desktop;
pub mod audio_linux;
pub mod audio_out;
pub mod h264_annexb;
pub mod midi;
pub mod notifications;
pub mod vcam_com;
pub mod vcam_win;
#[cfg(target_os = "linux")]
pub mod camera_output;
pub mod v4l2_sdi;
pub mod wayland_pipewire;
#[cfg(windows)]
pub mod media_mf;
#[cfg(target_os = "linux")]
pub mod media_linux;
pub mod vulkan_video;
#[cfg(windows)]
pub mod capture_win;

/// Canonical Windows kernel32 declarations shared across all Windows FFI
/// modules in this crate so `CloseHandle` and `GetFileInformationByHandle`
/// each have a single extern signature everywhere.
#[cfg(windows)]
pub(crate) mod win_kernel {
    #[repr(C)]
    #[derive(Clone, Copy)]
    pub(crate) struct FileTime {
        pub(crate) low: u32,
        pub(crate) high: u32,
    }

    #[repr(C)]
    pub(crate) struct ByHandleFileInformation {
        pub(crate) file_attributes: u32,
        pub(crate) creation_time: FileTime,
        pub(crate) last_access_time: FileTime,
        pub(crate) last_write_time: FileTime,
        pub(crate) volume_serial_number: u32,
        pub(crate) file_size_high: u32,
        pub(crate) file_size_low: u32,
        pub(crate) number_of_links: u32,
        pub(crate) file_index_high: u32,
        pub(crate) file_index_low: u32,
    }

    impl ByHandleFileInformation {
        pub(crate) const fn zeroed() -> Self {
            Self {
                file_attributes: 0,
                creation_time: FileTime { low: 0, high: 0 },
                last_access_time: FileTime { low: 0, high: 0 },
                last_write_time: FileTime { low: 0, high: 0 },
                volume_serial_number: 0,
                file_size_high: 0,
                file_size_low: 0,
                number_of_links: 0,
                file_index_high: 0,
                file_index_low: 0,
            }
        }
    }

    #[link(name = "kernel32")]
    extern "system" {
        pub(crate) fn CloseHandle(handle: *mut core::ffi::c_void) -> i32;
        pub(crate) fn GetFileInformationByHandle(
            handle: *mut core::ffi::c_void,
            info: *mut ByHandleFileInformation,
        ) -> i32;
    }
}

/// Canonical Windows dwmapi declarations shared across all Windows FFI
/// modules in this crate so `DwmGetWindowAttribute` has a single extern
/// signature everywhere.
#[cfg(windows)]
pub(crate) mod win_dwm {
    #[link(name = "dwmapi")]
    extern "system" {
        pub(crate) fn DwmGetWindowAttribute(
            hwnd: isize,
            dw_attribute: u32,
            pv_attribute: *mut core::ffi::c_void,
            cb_attribute: u32,
        ) -> i32;
    }
}
