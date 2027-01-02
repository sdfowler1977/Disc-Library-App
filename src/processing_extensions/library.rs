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
/// The documented contract exports `disc_extension_entry` as a C function
/// returning a pointer to a [`super::abi::DiscExtensionAbi`] table. For
/// compatibility with existing libraries that exported `disc_extension_entry`
/// directly as a table symbol, that shape is also recognised without calling
/// non-executable data.
///
/// # Safety
/// The table stays valid while the calling process lives, because the library
/// is never unmapped.
pub unsafe fn load_table(path: &Path) -> Result<ExtensionTable, String> {
    let symbol = unsafe { load_library(path)? };
    let table = unsafe { resolve_table_ptr(path, symbol)? };
    // SAFETY: `table` addresses a live table inside the still-mapped library,
    // and the module is never unmapped inside this process.
    unsafe { ExtensionTable::read(table) }.ok_or_else(|| {
        format!(
            "{} was built for extension ABI version {} instead of {}",
            path.display(),
            // SAFETY: the module is mapped and the table pointer is non-null,
            // so the leading ABI version word is readable.
            unsafe { std::ptr::read_unaligned(table as *const u32) },
            super::abi::ABI_VERSION
        )
    })
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum SymbolKind {
    Function,
    Table,
}

#[cfg(all(target_os = "linux", target_env = "gnu"))]
unsafe fn elf_symbol_kind(symbol: *const std::ffi::c_void) -> Option<SymbolKind> {
    use std::ffi::c_void;
    use std::os::raw::{c_char, c_int};

    const RTLD_DL_SYMENT: c_int = 1;
    const STT_OBJECT: u8 = 1;
    const STT_FUNC: u8 = 2;

    #[repr(C)]
    struct DlInfo {
        dli_fname: *const c_char,
        dli_fbase: *mut c_void,
        dli_sname: *const c_char,
        dli_saddr: *mut c_void,
    }

    #[cfg(target_pointer_width = "64")]
    #[repr(C)]
    struct ElfSym {
        st_name: u32,
        st_info: u8,
        st_other: u8,
        st_shndx: u16,
        st_value: u64,
        st_size: u64,
    }

    #[cfg(target_pointer_width = "32")]
    #[repr(C)]
    struct ElfSym {
        st_name: u32,
        st_value: u32,
        st_size: u32,
        st_info: u8,
        st_other: u8,
        st_shndx: u16,
    }

    #[link(name = "dl")]
    unsafe extern "C" {
        fn dladdr1(
            addr: *const c_void,
            info: *mut DlInfo,
            extra_info: *mut *mut c_void,
            flags: c_int,
        ) -> c_int;
    }

    let mut info = DlInfo {
        dli_fname: std::ptr::null(),
        dli_fbase: std::ptr::null_mut(),
        dli_sname: std::ptr::null(),
        dli_saddr: std::ptr::null_mut(),
    };
    let mut extra: *mut c_void = std::ptr::null_mut();
    // SAFETY: `symbol` is a resolved symbol address and `info`/`extra` are writable.
    let ok = unsafe { dladdr1(symbol, &mut info, &mut extra, RTLD_DL_SYMENT) };
    if ok == 0 || extra.is_null() || info.dli_saddr as *const c_void != symbol {
        return None;
    }
    // SAFETY: `RTLD_DL_SYMENT` stores a pointer to the matching `ElfNN_Sym`.
    let sym = unsafe { &*(extra as *const ElfSym) };
    match sym.st_info & 0x0f {
        STT_FUNC => Some(SymbolKind::Function),
        STT_OBJECT => Some(SymbolKind::Table),
        _ => None,
    }
}

#[cfg(not(all(target_os = "linux", target_env = "gnu")))]
unsafe fn elf_symbol_kind(_symbol: *const std::ffi::c_void) -> Option<SymbolKind> {
    None
}

/// Reports whether `symbol` points directly at a `DiscExtensionAbi` struct
/// rather than the documented entry-point function.
unsafe fn looks_like_direct_table(symbol: *const std::ffi::c_void) -> bool {
    let base = symbol as *const u8;
    // SAFETY: `symbol` is a non-null resolved symbol inside a mapped library.
    let abi_version = unsafe { std::ptr::read_unaligned(base as *const u32) };
    let table_size = unsafe { std::ptr::read_unaligned(base.add(4) as *const u32) };
    let kind = unsafe { std::ptr::read_unaligned(base.add(8) as *const u32) };
    if !(1..=64).contains(&abi_version)
        || !(12..=4096).contains(&table_size)
        || kind > 2
    {
        return false;
    }
    let reserved_end = usize::try_from(table_size).unwrap_or(0).min(32);
    for offset in 12..reserved_end {
        // SAFETY: `offset < table_size` within the exported table header.
        if unsafe { *base.add(offset) } != 0 {
            return false;
        }
    }
    true
}

unsafe fn resolve_table_ptr(
    path: &Path,
    symbol: *mut std::ffi::c_void,
) -> Result<*const super::abi::DiscExtensionAbi, String> {
    let kind = match unsafe { elf_symbol_kind(symbol as *const std::ffi::c_void) } {
        Some(kind) => kind,
        None => {
            if unsafe { looks_like_direct_table(symbol as *const std::ffi::c_void) } {
                SymbolKind::Table
            } else {
                SymbolKind::Function
            }
        }
    };
    match kind {
        SymbolKind::Table => Ok(symbol as *const super::abi::DiscExtensionAbi),
        SymbolKind::Function => {
            type EntryFn = unsafe extern "C" fn() -> *const super::abi::DiscExtensionAbi;
            // SAFETY: `symbol` resolves to the documented `disc_extension_entry` function.
            let entry_fn: EntryFn = unsafe { std::mem::transmute(symbol) };
            let table = unsafe { entry_fn() };
            if table.is_null() {
                return Err(format!(
                    "{} returned a null extension table",
                    path.display()
                ));
            }
            Ok(table)
        }
    }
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
    use std::ffi::{CStr, CString};
    use std::os::raw::{c_char, c_int};

    #[link(name = "dl")]
    unsafe extern "C" {
        fn dlopen(path: *const c_char, flags: c_int) -> *mut std::ffi::c_void;
        fn dlsym(handle: *mut std::ffi::c_void, name: *const u8) -> *mut std::ffi::c_void;
        fn dlerror() -> *const c_char;
    }

    let name = CString::new(path.to_string_lossy().as_bytes())
        .map_err(|_| "The extension path carries an interior NUL".to_string())?;
    // RTLD_NOW reports a missing dependency here instead of at the first call.
    // SAFETY: `name` is a NUL-terminated C string.
    let handle = unsafe { dlopen(name.as_ptr(), 2) };
    if handle.is_null() {
        // SAFETY: `dlerror` returns NULL or a NUL-terminated diagnostic string.
        let detail = unsafe { dlerror() };
        if !detail.is_null() {
            let reason = unsafe { CStr::from_ptr(detail) }.to_string_lossy();
            if !reason.is_empty() {
                return Err(format!(
                    "The operating system refused to load {}: {reason}",
                    path.display()
                ));
            }
        }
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