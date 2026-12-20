//! Resolve an installed Windows QNN execution provider from its package family.

use std::ffi::{c_void, OsStr, OsString};
use std::os::windows::ffi::{OsStrExt, OsStringExt};
use std::path::{Path, PathBuf};
use std::ptr::null_mut;

type Handle = *mut c_void;
const INSUFFICIENT_BUFFER: u32 = 122;
const PACKAGE_FILTER_HEAD: u32 = 0x10;
const PACKAGE_FILTER_DIRECT: u32 = 0x20;
const PACKAGE_FILTER_RESOURCE: u32 = 0x40;
const PACKAGE_FILTER_OPTIONAL: u32 = 0x20000;
const PACKAGE_FILTERS: u32 =
    PACKAGE_FILTER_HEAD | PACKAGE_FILTER_DIRECT | PACKAGE_FILTER_RESOURCE | PACKAGE_FILTER_OPTIONAL;
const LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR: u32 = 0x100;
const LOAD_LIBRARY_SEARCH_DEFAULT_DIRS: u32 = 0x1000;
const FAMILIES: [&str; 3] = [
    "Microsoft.WinML.Qualcomm.QNN.EP.Framework.2_8wekyb3d8bbwe",
    "WindowsWorkload.EP.Qualcomm.QNN.Framework.1.8_8wekyb3d8bbwe",
    "WindowsWorkload.EP.Qualcomm.QNN.1.8_8wekyb3d8bbwe",
];

#[link(name = "kernel32")]
extern "system" {
    fn FindPackagesByPackageFamily(
        family: *const u16,
        filters: u32,
        count: *mut u32,
        names: *mut *mut u16,
        buffer_length: *mut u32,
        buffer: *mut u16,
        package_properties: *mut u32,
    ) -> u32;
    fn GetPackagePathByFullName(name: *const u16, length: *mut u32, path: *mut u16) -> u32;
    fn LoadLibraryExW(path: *const u16, file: Handle, flags: u32) -> Handle;
    fn GetProcAddress(module: Handle, name: *const u8) -> *mut c_void;
    fn FreeLibrary(module: Handle) -> i32;
    fn GetLastError() -> u32;
}

pub(super) struct Library {
    module: Handle,
    _cdsp: crate::signal::VerifiedCdspLibrary,
    pub(super) providers: *mut c_void,
    pub(super) path: String,
}

impl Drop for Library {
    fn drop(&mut self) {
        // SAFETY: module is the unique successful LoadLibraryExW result owned here.
        unsafe { FreeLibrary(self.module) };
    }
}

fn wide(value: &OsStr) -> Vec<u16> {
    value.encode_wide().chain([0]).collect()
}

fn package_names(family: &str) -> Result<Vec<OsString>, String> {
    let family_wide = wide(OsStr::new(family));
    let mut count = 0;
    let mut length = 0;
    // SAFETY: this sizing call writes only the two size outputs.
    let status = unsafe {
        FindPackagesByPackageFamily(
            family_wide.as_ptr(),
            PACKAGE_FILTERS,
            &mut count,
            null_mut(),
            &mut length,
            null_mut(),
            null_mut(),
        )
    };
    if status == 0 && count == 0 {
        return Ok(Vec::new());
    }
    if status != INSUFFICIENT_BUFFER && status != 0 {
        return Err(format!(
            "FindPackagesByPackageFamily({family}) sizing failed: {status}"
        ));
    }
    if count == 0 || length == 0 {
        return Ok(Vec::new());
    }
    // The package set can change between calls. Retry sizing when Windows
    // reports a larger buffer, without imposing an arbitrary package cap.
    loop {
        let mut pointers = Vec::<*mut u16>::new();
        pointers
            .try_reserve_exact(count as usize)
            .map_err(|e| format!("package pointer allocation failed: {e}"))?;
        pointers.resize(count as usize, null_mut());
        let mut chars = Vec::<u16>::new();
        chars
            .try_reserve_exact(length as usize)
            .map_err(|e| format!("package name allocation failed: {e}"))?;
        chars.resize(length as usize, 0);
        // SAFETY: the pointer and UTF-16 arrays match the in/out capacities.
        let result = unsafe {
            FindPackagesByPackageFamily(
                family_wide.as_ptr(),
                PACKAGE_FILTERS,
                &mut count,
                pointers.as_mut_ptr(),
                &mut length,
                chars.as_mut_ptr(),
                null_mut(),
            )
        };
        if result == INSUFFICIENT_BUFFER {
            if count as usize <= pointers.len() && length as usize <= chars.len() {
                return Err(format!("FindPackagesByPackageFamily({family}) reported insufficient buffers without larger sizes"));
            }
            continue;
        }
        if result != 0 {
            return Err(format!(
                "FindPackagesByPackageFamily({family}) failed: {result}"
            ));
        }
        let start = chars.as_ptr() as usize;
        let end = start + chars.len() * std::mem::size_of::<u16>();
        let mut names = Vec::new();
        for pointer in pointers.into_iter().take(count as usize) {
            let address = pointer as usize;
            if address < start || address >= end || (address - start) % 2 != 0 {
                return Err(format!(
                    "FindPackagesByPackageFamily({family}) returned an invalid name pointer"
                ));
            }
            let offset = (address - start) / 2;
            let terminator = chars[offset..]
                .iter()
                .position(|&c| c == 0)
                .ok_or_else(|| {
                    format!("FindPackagesByPackageFamily({family}) returned an unterminated name")
                })?;
            names.push(OsString::from_wide(&chars[offset..offset + terminator]));
        }
        return Ok(names);
    }
}

fn package_path(name: &OsStr) -> Result<PathBuf, String> {
    let full_name = wide(name);
    let mut length = 0;
    // SAFETY: sizing call has a valid package name and length output.
    let status = unsafe { GetPackagePathByFullName(full_name.as_ptr(), &mut length, null_mut()) };
    if status != INSUFFICIENT_BUFFER && status != 0 {
        return Err(format!(
            "GetPackagePathByFullName({}) sizing failed: {status}",
            name.to_string_lossy()
        ));
    }
    if length == 0 {
        return Err(format!(
            "GetPackagePathByFullName({}) returned an empty path",
            name.to_string_lossy()
        ));
    }
    loop {
        let mut chars = Vec::<u16>::new();
        chars
            .try_reserve_exact(length as usize)
            .map_err(|e| format!("package path allocation failed: {e}"))?;
        chars.resize(length as usize, 0);
        // SAFETY: chars is writable for length UTF-16 code units.
        let result = unsafe {
            GetPackagePathByFullName(full_name.as_ptr(), &mut length, chars.as_mut_ptr())
        };
        if result == INSUFFICIENT_BUFFER {
            if length as usize <= chars.len() {
                return Err(format!("GetPackagePathByFullName({}) reported insufficient buffer without a larger size", name.to_string_lossy()));
            }
            continue;
        }
        if result != 0 {
            return Err(format!(
                "GetPackagePathByFullName({}) failed: {result}",
                name.to_string_lossy()
            ));
        }
        let end = chars.iter().position(|&c| c == 0).unwrap_or(chars.len());
        return Ok(PathBuf::from(OsString::from_wide(&chars[..end])));
    }
}

fn open(path: &Path) -> Result<Library, String> {
    if !path.is_absolute() {
        return Err(format!(
            "QNN provider path is not absolute: {}",
            path.display()
        ));
    }
    let cdsp = crate::signal::verified_cdsp_library()
        .map_err(|error| format!("CDSP transport unavailable for {}: {error}", path.display()))?;
    let name = wide(path.as_os_str());
    // SAFETY: the absolute, terminated path is valid for this call. The flags
    // confine dependency resolution to the DLL directory and system defaults.
    let module = unsafe {
        LoadLibraryExW(
            name.as_ptr(),
            null_mut(),
            LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_DEFAULT_DIRS,
        )
    };
    if module.is_null() {
        return Err(format!(
            "LoadLibraryExW({}) failed: {}",
            path.display(),
            unsafe { GetLastError() }
        ));
    }
    // SAFETY: module remains loaded while the symbol is used.
    let providers = unsafe { GetProcAddress(module, b"QnnInterface_getProviders\0".as_ptr()) };
    if providers.is_null() {
        let error = unsafe { GetLastError() };
        unsafe { FreeLibrary(module) };
        return Err(format!(
            "GetProcAddress(QnnInterface_getProviders, {}) failed: {error}",
            path.display()
        ));
    }
    Ok(Library {
        module,
        _cdsp: cdsp,
        providers,
        path: path.display().to_string(),
    })
}

pub(super) fn load() -> Result<Library, String> {
    let mut failures = Vec::new();
    for family in FAMILIES {
        let names = match package_names(family) {
            Ok(names) => names,
            Err(error) => {
                failures.push(error);
                continue;
            }
        };
        for name in names {
            match package_path(&name) {
                Ok(root) => {
                    let dll = root.join("ExecutionProvider").join("QnnHtp.dll");
                    match open(&dll) {
                        Ok(library) => return Ok(library),
                        Err(error) => failures.push(error),
                    }
                }
                Err(error) => failures.push(error),
            }
        }
    }
    if failures.is_empty() {
        Err(format!(
            "QNN execution provider package unavailable; searched: {}",
            FAMILIES.join(", ")
        ))
    } else {
        Err(format!(
            "QNN execution provider unavailable: {}",
            failures.join("; ")
        ))
    }
}
