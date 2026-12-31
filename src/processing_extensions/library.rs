//! Loading a user-installed extension library through the operating system's
//! own dynamic loader.
//!
//! The loader is reached directly through the platform's exported symbols, so
//! the product carries no plugin framework and no scripting runtime. A library
//! stays mapped for the lifetime of the worker process that loaded it; that
//! worker is thrown away when the extension faults, which releases the mapping
//! with it.

use super::abi::{ExtensionTable, ENTRY_SYMBOL};
use std::path::Path;

/// The library file names this platform loads, in preference order.
pub fn library_suffixes() -> &'static [&'static str] {
    if cfg!(windows) {
        &["dll"]
    } else if cfg!(target_os = "macos") {
        &["dylib", "so"]
    } else {
        &["so", "dylib"]
    }
}

/// Reports whether `path` names a shared library this platform can load.
pub fn is_library(path: &Path) -> bool {
    path.extension()
        .and_then(|extension| extension.to_str())
        .is_some_and(|extension| {
            library_suffixes()
                .iter()
                .any(|suffix| extension.eq_ignore_ascii_case(suffix))
        })
}

/// Resolves the extension table a user-installed library exports.
///
/// # Safety
/// The table stays valid while the calling process lives, because the library
/// is never unmapped.
pub unsafe fn load_table(path: &Path) -> Result<ExtensionTable, String> {
    let handle = load_library(path)?;
    // SAFETY: `handle` addresses a table the still-mapped library exported,
    // and the module is never unmapped inside this process.
    unsafe { ExtensionTable::read(handle as *const super::abi::DiscExtensionAbi) }.ok_or_else(|| {
        format!(
            "{} was built for extension ABI version {} instead of {}",
            path.display(),
            // SAFETY: the module is mapped and the entry point resolved, so the
            // header it exported is readable.
            unsafe { std::ptr::read_unaligned(handle as *const u32) },
            super::abi::ABI_VERSION
        )
    })
}

#[cfg(windows)]
unsafe fn load_library(path: &Path) -> Result<*mut std::ffi::c_void, String> {
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn LoadLibraryW(name: *const u16) -> *mut std::ffi::c_void;
        fn GetProcAddress(module: *mut std::ffi::c_void, name: *const u8) -> *mut std::ffi::c_void;
    }
    let wide: Vec<u16> = path
        .to_str()
        .ok_or_else(|| "The extension path is not valid UTF-8".to_string())?
        .encode_utf16()
        .chain([0])
        .collect();
    // SAFETY: `wide` is a NUL-terminated UTF-16 library name.
    let module = unsafe { LoadLibraryW(wide.as_ptr()) };
    if module.is_null() {
        return Err(format!(
            "The operating system refused to load {}",
            path.display()
        ));
    }
    // SAFETY: `module` is a live library and `ENTRY_SYMBOL` is NUL-terminated ASCII.
    let symbol = unsafe { GetProcAddress(module, ENTRY_SYMBOL.as_ptr()) };
    if symbol.is_null() {
        return Err(format!(
            "{} does not export the extension entry point",
            path.display()
        ));
    }
    Ok(symbol)
}

#[cfg(not(windows))]
unsafe fn load_library(path: &Path) -> Result<*mut std::ffi::c_void, String> {
    use std::ffi::CString;
    use std::os::raw::{c_char, c_int};

    #[link(name = "dl")]
    unsafe extern "C" {
        fn dlopen(path: *const c_char, flags: c_int) -> *mut std::ffi::c_void;
        fn dlsym(handle: *mut std::ffi::c_void, name: *const u8) -> *mut std::ffi::c_void;
    }

    let name = CString::new(path.to_string_lossy().as_bytes())
        .map_err(|_| "The extension path carries an interior NUL".to_string())?;
    // RTLD_NOW reports a missing dependency here instead of at the first call.
    // SAFETY: `name` is a NUL-terminated C string.
    let handle = unsafe { dlopen(name.as_ptr(), 2) };
    if handle.is_null() {
        return Err(format!(
            "The operating system refused to load {}",
            path.display()
        ));
    }
    // SAFETY: `handle` came from `dlopen` and `ENTRY_SYMBOL` is NUL-terminated.
    let symbol = unsafe { dlsym(handle, ENTRY_SYMBOL.as_ptr()) };
    if symbol.is_null() {
        return Err(format!(
            "{} does not export the extension entry point",
            path.display()
        ));
    }
    Ok(symbol)
}