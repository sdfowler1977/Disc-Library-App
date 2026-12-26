//! Safe optional audio plugin dynamic-library loader (CLAP C-ABI and
//! deterministic native C-ABI audio DSP modules).
//!
//! The baseline audio mixer has zero external plugin dependency: plugins are
//! loaded ONLY when the user explicitly supplies a local library path. Paths
//! are validated strictly (no parent traversal, no symlinks, regular file
//! only) before dynamic loading, and library handles are always freed on drop.

use std::ffi::{c_char, c_void, CStr};
use std::path::Path;

/// Detected C-ABI format exported by a user-supplied audio plugin library.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ExternalPluginAbi {
    /// Open CLAP (`clap_entry` symbol) audio plugin library.
    Clap,
    /// Product native C-ABI (`disc_audio_plugin_descriptor` symbol).
    NativeAudioAbi,
}

impl ExternalPluginAbi {
    pub const fn key(self) -> &'static str {
        match self {
            Self::Clap => "clap",
            Self::NativeAudioAbi => "native_audio_abi",
        }
    }
}

/// Safe descriptor metadata read from a loaded external audio plugin binary.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LoadedPluginInfo {
    pub abi: ExternalPluginAbi,
    pub id: String,
    pub name: String,
    pub latency_frames: usize,
    pub supports_f64: bool,
}

/// Native deterministic C-ABI descriptor struct layout for optional local DSP
/// modules exporting `disc_audio_plugin_descriptor`.
#[repr(C)]
pub struct NativeAudioPluginDescriptor {
    pub struct_size: u32,
    pub latency_frames: u32,
    pub id: *const c_char,
    pub name: *const c_char,
    pub process_f64: Option<
        unsafe extern "C" fn(
            channels: u32,
            frames: u32,
            sample_rate: u32,
            interleaved_io: *mut f64,
            param_count: u32,
            param_values: *const f64,
        ) -> i32,
    >,
}

/// Minimal CLAP `clap_plugin_entry` header layout per the published CLAP C-ABI.
#[repr(C)]
struct ClapPluginEntry {
    clap_version_major: u32,
    clap_version_minor: u32,
    clap_version_revision: u32,
    init: Option<unsafe extern "C" fn(*const c_char) -> bool>,
    deinit: Option<unsafe extern "C" fn()>,
    get_factory: Option<unsafe extern "C" fn(*const c_char) -> *const c_void>,
}

/// Validate a user-supplied plugin library path before loading.
pub fn validate_plugin_path(path: &Path) -> Result<(), String> {
    if path.as_os_str().is_empty() {
        return Err("Plugin path must not be empty".into());
    }
    if path
        .components()
        .any(|c| matches!(c, std::path::Component::ParentDir))
    {
        return Err(format!(
            "Plugin path {} must not contain '..' segments",
            path.display()
        ));
    }
    let meta = std::fs::symlink_metadata(path)
        .map_err(|e| format!("Plugin library {} is inaccessible: {e}", path.display()))?;
    if meta.file_type().is_symlink() {
        return Err(format!(
            "Refusing symlink plugin path {}",
            path.display()
        ));
    }
    if !meta.is_file() {
        return Err(format!(
            "Plugin path {} must refer to a regular library file",
            path.display()
        ));
    }
    Ok(())
}

/// Handle to a validated, loaded user-supplied external audio plugin library.
pub struct LoadedAudioPlugin {
    handle: *mut c_void,
    info: LoadedPluginInfo,
    native_process: Option<
        unsafe extern "C" fn(u32, u32, u32, *mut f64, u32, *const f64) -> i32,
    >,
    clap_deinit: Option<unsafe extern "C" fn()>,
}

// SAFETY: Loaded library handle and function pointers are immutable after load;
// callers invoke `process_interleaved_f64` under exclusive `&mut self` ownership.
unsafe impl Send for LoadedAudioPlugin {}

impl LoadedAudioPlugin {
    /// Load and inspect a user-supplied CLAP or native C-ABI audio plugin file.
    pub fn load(path: &Path) -> Result<Self, String> {
        validate_plugin_path(path)?;
        let handle = os_load_library(path)?;

        // 1. Try deterministic native C-ABI (`disc_audio_plugin_descriptor`).
        if let Some(sym) = os_get_symbol(handle, "disc_audio_plugin_descriptor") {
            // SAFETY: Symbol conforms to `extern "C" fn() -> *const NativeAudioPluginDescriptor`.
            let get_desc: unsafe extern "C" fn() -> *const NativeAudioPluginDescriptor =
                unsafe { std::mem::transmute(sym) };
            let desc_ptr = unsafe { get_desc() };
            if desc_ptr.is_null() {
                os_free_library(handle);
                return Err("Native audio plugin descriptor returned null".into());
            }
            // SAFETY: desc_ptr is non-null and points to a static plugin descriptor.
            let desc = unsafe { &*desc_ptr };
            let min_size = std::mem::size_of::<NativeAudioPluginDescriptor>() as u32;
            if desc.struct_size < min_size {
                os_free_library(handle);
                return Err("Native audio plugin descriptor size mismatch".into());
            }
            let id = if desc.id.is_null() {
                path.file_stem()
                    .unwrap_or_default()
                    .to_string_lossy()
                    .into_owned()
            } else {
                // SAFETY: Plugin descriptor provides NUL-terminated C string.
                unsafe { CStr::from_ptr(desc.id) }
                    .to_string_lossy()
                    .into_owned()
            };
            let name = if desc.name.is_null() {
                id.clone()
            } else {
                // SAFETY: Plugin descriptor provides NUL-terminated C string.
                unsafe { CStr::from_ptr(desc.name) }
                    .to_string_lossy()
                    .into_owned()
            };
            return Ok(Self {
                handle,
                info: LoadedPluginInfo {
                    abi: ExternalPluginAbi::NativeAudioAbi,
                    id,
                    name,
                    latency_frames: desc.latency_frames as usize,
                    supports_f64: desc.process_f64.is_some(),
                },
                native_process: desc.process_f64,
                clap_deinit: None,
            });
        }

        // 2. Try open CLAP C-ABI (`clap_entry`).
        if let Some(sym) = os_get_symbol(handle, "clap_entry") {
            let entry_ptr = sym as *const ClapPluginEntry;
            // SAFETY: `clap_entry` is a static `clap_plugin_entry` symbol.
            let entry = unsafe { &*entry_ptr };
            let path_c = std::ffi::CString::new(path.to_string_lossy().as_bytes())
                .map_err(|_| "Plugin path contains NUL byte".to_owned())?;
            if let Some(init_fn) = entry.init {
                // SAFETY: `path_c` is NUL-terminated UTF-8 path string.
                if !unsafe { init_fn(path_c.as_ptr()) } {
                    os_free_library(handle);
                    return Err("CLAP plugin entry init() returned false".into());
                }
            }
            let stem = path
                .file_stem()
                .unwrap_or_default()
                .to_string_lossy()
                .into_owned();
            return Ok(Self {
                handle,
                info: LoadedPluginInfo {
                    abi: ExternalPluginAbi::Clap,
                    id: format!("clap:{stem}"),
                    name: stem,
                    latency_frames: 0,
                    supports_f64: false,
                },
                native_process: None,
                clap_deinit: entry.deinit,
            });
        }

        os_free_library(handle);
        Err(format!(
            "Library {} exports neither `disc_audio_plugin_descriptor` nor `clap_entry`",
            path.display()
        ))
    }

    /// Metadata reported by the loaded plugin.
    pub fn info(&self) -> &LoadedPluginInfo {
        &self.info
    }

    /// Process an interleaved f64 audio block through the plugin when it
    /// implements direct f64 processing.
    pub fn process_interleaved_f64(
        &mut self,
        channels: usize,
        sample_rate: u32,
        interleaved: &mut [f64],
        params: &[f64],
    ) -> Result<(), String> {
        let Some(proc_fn) = self.native_process else {
            return Err(format!(
                "Loaded {} plugin {:?} exposes descriptor discovery only (no direct f64 process callback)",
                self.info.abi.key(),
                self.info.name
            ));
        };
        if channels == 0 || interleaved.len() % channels != 0 {
            return Err("Invalid channel alignment for plugin buffer".into());
        }
        let frames = interleaved.len() / channels;
        // SAFETY: Buffer lengths and parameter slice pointers match the C-ABI arguments.
        let rc = unsafe {
            proc_fn(
                channels as u32,
                frames as u32,
                sample_rate,
                interleaved.as_mut_ptr(),
                params.len() as u32,
                params.as_ptr(),
            )
        };
        if rc != 0 {
            return Err(format!("Plugin {:?} process callback failed with code {rc}", self.info.name));
        }
        Ok(())
    }
}

impl Drop for LoadedAudioPlugin {
    fn drop(&mut self) {
        if let Some(deinit) = self.clap_deinit {
            // SAFETY: Matches earlier successful CLAP entry init().
            unsafe { deinit() };
        }
        if !self.handle.is_null() {
            os_free_library(self.handle);
        }
    }
}

#[cfg(windows)]
fn os_load_library(path: &Path) -> Result<*mut c_void, String> {
    use std::os::windows::ffi::OsStrExt;
    #[link(name = "kernel32")]
    extern "system" {
        fn LoadLibraryExW(name: *const u16, file: *mut c_void, flags: u32) -> *mut c_void;
    }
    const LOAD_WITH_ALTERED_SEARCH_PATH: u32 = 0x0000_0008;
    let wide: Vec<u16> = path.as_os_str().encode_wide().chain([0]).collect();
    // SAFETY: `wide` is a NUL-terminated UTF-16 path string.
    let h = unsafe { LoadLibraryExW(wide.as_ptr(), std::ptr::null_mut(), LOAD_WITH_ALTERED_SEARCH_PATH) };
    if h.is_null() {
        Err(format!("Unable to load audio plugin library {}", path.display()))
    } else {
        Ok(h)
    }
}

#[cfg(windows)]
fn os_get_symbol(handle: *mut c_void, name: &str) -> Option<*mut c_void> {
    #[link(name = "kernel32")]
    extern "system" {
        fn GetProcAddress(module: *mut c_void, name: *const u8) -> *mut c_void;
    }
    let c = std::ffi::CString::new(name).ok()?;
    // SAFETY: `handle` is a live module handle and `c` is NUL-terminated ASCII.
    let p = unsafe { GetProcAddress(handle, c.as_ptr().cast()) };
    (!p.is_null()).then_some(p)
}

#[cfg(windows)]
fn os_free_library(handle: *mut c_void) {
    #[link(name = "kernel32")]
    extern "system" {
        fn FreeLibrary(module: *mut c_void) -> i32;
    }
    // SAFETY: `handle` came from `LoadLibraryExW` and is freed once.
    unsafe {
        let _ = FreeLibrary(handle);
    }
}

#[cfg(unix)]
fn os_load_library(path: &Path) -> Result<*mut c_void, String> {
    #[link(name = "dl")]
    extern "C" {
        fn dlopen(name: *const c_char, flags: i32) -> *mut c_void;
    }
    let c = std::ffi::CString::new(path.to_string_lossy().as_bytes())
        .map_err(|_| "Plugin path contains NUL byte".to_owned())?;
    // SAFETY: `c` is NUL-terminated; RTLD_NOW | RTLD_LOCAL (2).
    let h = unsafe { dlopen(c.as_ptr(), 2) };
    if h.is_null() {
        Err(format!("Unable to load audio plugin library {}", path.display()))
    } else {
        Ok(h)
    }
}

#[cfg(unix)]
fn os_get_symbol(handle: *mut c_void, name: &str) -> Option<*mut c_void> {
    #[link(name = "dl")]
    extern "C" {
        fn dlsym(module: *mut c_void, name: *const c_char) -> *mut c_void;
    }
    let c = std::ffi::CString::new(name).ok()?;
    // SAFETY: `handle` came from `dlopen` and `c` is NUL-terminated.
    let p = unsafe { dlsym(handle, c.as_ptr()) };
    (!p.is_null()).then_some(p)
}

#[cfg(unix)]
fn os_free_library(handle: *mut c_void) {
    #[link(name = "dl")]
    extern "C" {
        fn dlclose(module: *mut c_void) -> i32;
    }
    // SAFETY: `handle` came from `dlopen` and is closed once.
    unsafe {
        let _ = dlclose(handle);
    }
}

#[cfg(not(any(windows, unix)))]
fn os_load_library(path: &Path) -> Result<*mut c_void, String> {
    Err(format!("Dynamic plugin loading is unsupported on this OS for {}", path.display()))
}

#[cfg(not(any(windows, unix)))]
fn os_get_symbol(_handle: *mut c_void, _name: &str) -> Option<*mut c_void> {
    None
}

#[cfg(not(any(windows, unix)))]
fn os_free_library(_handle: *mut c_void) {}
