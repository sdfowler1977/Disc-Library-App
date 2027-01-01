//! Resolve an installed Windows QNN execution provider from the OS package
//! store. Package discovery is dynamic: installed Appx entries are matched
//! by name in both Windows package stores, ordered by their parsed package
//! versions, and the provider DLL is probed inside each resolved package
//! root. No package name or version string is hardcoded, so a newer QNN EP
//! release is discovered and tried first without a source change.

use std::path::{Path, PathBuf};

use std::ffi::c_void;
#[cfg(windows)]
use std::ffi::{OsStr, OsString};
#[cfg(windows)]
use std::os::windows::ffi::{OsStrExt, OsStringExt};
#[cfg(windows)]
use std::ptr::null_mut;
#[cfg(windows)]
use std::sync::Mutex;
#[cfg(windows)]
use std::time::SystemTime;

type Handle = *mut c_void;

/// The package match is a case-insensitive vendor and technology token
/// pair: a Qualcomm QNN execution provider package. Package full names
/// differ in case across Windows releases, and a version token inside the
/// name is never part of the match, so newer releases are discovered.
fn is_qnn_family(name: &str) -> bool {
    let lower = name.to_ascii_lowercase();
    lower.contains("qualcomm") && lower.contains("qnn")
}

/// The family portion of a package full name. The documented full-name
/// shape is `Name_Version_Architecture_...`, so the family is everything
/// before the first underscore.
fn family_of(full_name: &str) -> Option<&str> {
    full_name
        .split_once('_')
        .map(|(family, _)| family)
        .filter(|family| !family.is_empty())
}

/// The version components of a package full name, taken from the segment
/// after the first underscore (`Name_2.0.0.0_x64__...`). Returns None when
/// the name carries no parseable all-numeric version segment.
fn version_of(full_name: &str) -> Option<Vec<u32>> {
    let (_, rest) = full_name.split_once('_')?;
    let version = rest.split('_').next()?;
    version
        .split('.')
        .map(|component| component.parse::<u32>().ok())
        .collect()
}

/// Order discovered package full names so the newest package version is
/// tried first: version components descending, then the full name ascending
/// for a deterministic tie. Names without a parseable version sort last.
fn order_packages(names: Vec<String>) -> Vec<String> {
    let mut keyed: Vec<(Option<Vec<u32>>, String)> = names
        .into_iter()
        .map(|name| (version_of(&name), name))
        .collect();
    keyed.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
    keyed.into_iter().map(|(_, name)| name).collect()
}

/// The provider DLL locations probed inside a package root: the
/// ExecutionProvider directory the QNN EP packages ship, then the package
/// root itself.
fn dll_candidates(root: &Path) -> Vec<PathBuf> {
    vec![
        root.join("ExecutionProvider").join("QnnHtp.dll"),
        root.join("QnnHtp.dll"),
    ]
}

#[cfg(windows)]
const INSUFFICIENT_BUFFER: u32 = 122;
#[cfg(windows)]
const PACKAGE_FILTER_HEAD: u32 = 0x10;
#[cfg(windows)]
const PACKAGE_FILTER_DIRECT: u32 = 0x20;
#[cfg(windows)]
const PACKAGE_FILTER_RESOURCE: u32 = 0x40;
#[cfg(windows)]
const PACKAGE_FILTER_OPTIONAL: u32 = 0x20000;
#[cfg(windows)]
const PACKAGE_FILTERS: u32 =
    PACKAGE_FILTER_HEAD | PACKAGE_FILTER_DIRECT | PACKAGE_FILTER_RESOURCE | PACKAGE_FILTER_OPTIONAL;
#[cfg(windows)]
const LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR: u32 = 0x100;
#[cfg(windows)]
const LOAD_LIBRARY_SEARCH_DEFAULT_DIRS: u32 = 0x1000;
#[cfg(windows)]
const ERROR_SUCCESS: i32 = 0;
#[cfg(windows)]
const ERROR_MORE_DATA: i32 = 234;
#[cfg(windows)]
const REG_SZ: u32 = 1;
#[cfg(windows)]
const REG_EXPAND_SZ: u32 = 2;
const HKCU: Handle = (i32::MIN + 1) as Handle;
const HKLM: Handle = (i32::MIN + 2) as Handle;
#[cfg(windows)]
const KEY_READ: u32 = 0x0002_0019;
#[cfg(windows)]
const USER_REPOSITORY_PACKAGES_KEY: &str =
    "SOFTWARE\\Classes\\Local Settings\\Software\\Microsoft\\Windows\\CurrentVersion\\AppModel\\Repository\\Packages";
#[cfg(windows)]
const APPX_APPLICATIONS_KEY: &str =
    "SOFTWARE\\Microsoft\\Windows\\CurrentVersion\\Appx\\AppxAllUserStore\\Applications";
#[cfg(windows)]
const REPOSITORY_PACKAGES_KEY: &str =
    "SOFTWARE\\Microsoft\\Windows\\CurrentVersion\\AppModel\\Repository\\Packages";

#[cfg(windows)]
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
    fn ExpandEnvironmentStringsW(source: *const u16, destination: *mut u16, size: u32) -> u32;
}

#[cfg(windows)]
#[link(name = "advapi32")]
extern "system" {
    // The registry calls return LONG; the signatures match the crate's
    // existing declarations of the shared symbols in signal.rs and
    // capture_devices.rs.
    fn RegOpenKeyExW(
        key: Handle,
        sub_key: *const u16,
        options: u32,
        access: u32,
        result: *mut Handle,
    ) -> i32;
    fn RegCloseKey(key: Handle) -> i32;
    fn RegQueryInfoKeyW(
        key: Handle,
        class: *mut u16,
        class_size: *mut u32,
        reserved: *mut u32,
        sub_keys: *mut u32,
        max_sub_key_len: *mut u32,
        max_class_len: *mut u32,
        values: *mut u32,
        max_value_name_len: *mut u32,
        max_value_len: *mut u32,
        security: *mut u32,
        last_write: *mut u64,
    ) -> i32;
    fn RegEnumKeyExW(
        key: Handle,
        index: u32,
        name: *mut u16,
        name_size: *mut u32,
        reserved: *mut u32,
        class: *mut u16,
        class_size: *mut u32,
        last_write: *mut u64,
    ) -> i32;
    fn RegQueryValueExW(
        key: Handle,
        name: *const u16,
        reserved: *mut u32,
        data_type: *mut u32,
        data: *mut u8,
        data_size: *mut u32,
    ) -> i32;
}

#[cfg(windows)]
pub(super) struct Library {
    module: Handle,
    _cdsp: crate::signal::VerifiedCdspLibrary,
    pub(super) providers: *mut c_void,
    pub(super) path: String,
}

#[cfg(windows)]
impl Drop for Library {
    fn drop(&mut self) {
        // SAFETY: module is the unique successful LoadLibraryExW result owned here.
        unsafe { FreeLibrary(self.module) };
    }
}

#[cfg(windows)]
fn wide(value: &OsStr) -> Vec<u16> {
    value.encode_wide().chain([0]).collect()
}

/// One registry subkey name of an open key. Under both Windows package
/// stores the subkey names are the installed Appx package full names.
#[cfg(windows)]
fn registry_subkey_name(key: Handle, index: u32) -> Result<String, String> {
    let mut chars = vec![0u16; 256];
    loop {
        let mut size = chars.len() as u32;
        // SAFETY: chars is writable for size UTF-16 code units and the call
        // updates size in place with the written character count.
        let status = unsafe {
            RegEnumKeyExW(
                key,
                index,
                chars.as_mut_ptr(),
                &mut size,
                null_mut(),
                null_mut(),
                null_mut(),
                null_mut(),
            )
        };
        if status == ERROR_SUCCESS {
            let end = (size as usize).min(chars.len());
            return Ok(String::from_utf16_lossy(&chars[..end]));
        }
        if status == ERROR_MORE_DATA {
            // The reported size may or may not count the terminator; one
            // extra unit keeps the retry bounded on either convention.
            let required = size as usize + 1;
            if required <= chars.len() {
                return Err(
                    "RegEnumKeyExW reported an insufficient buffer without a larger size"
                        .to_string(),
                );
            }
            chars.resize(required, 0);
            continue;
        }
        return Err(format!("RegEnumKeyExW({index}) failed: {status}"));
    }
}

/// The subkey names of one registry key under the given hive.
#[cfg(windows)]
fn registry_subkeys(hive: Handle, root: &str) -> Result<Vec<String>, String> {
    let root_wide = wide(OsStr::new(root));
    let mut key = null_mut();
    // SAFETY: `hive` is a valid predefined registry root pseudo-handle and
    // `root_wide` is a NUL-terminated wide subkey name; RegOpenKeyExW writes
    // the output handle only on success.
    let opened = unsafe { RegOpenKeyExW(hive, root_wide.as_ptr(), 0, KEY_READ, &mut key) };
    if opened != ERROR_SUCCESS {
        return Err(format!("RegOpenKeyExW({root}) failed: {opened}"));
    }
    let mut count = 0;
    // SAFETY: key is the handle opened above; every output pointer is
    // either null or writable and only the subkey count is consumed here.
    let status = unsafe {
        RegQueryInfoKeyW(
            key,
            null_mut(),
            null_mut(),
            null_mut(),
            &mut count,
            null_mut(),
            null_mut(),
            null_mut(),
            null_mut(),
            null_mut(),
            null_mut(),
            null_mut(),
        )
    };
    if status != ERROR_SUCCESS {
        // SAFETY: key was opened above and is closed exactly once.
        unsafe { RegCloseKey(key) };
        return Err(format!("RegQueryInfoKeyW({root}) failed: {status}"));
    }
    let mut names = Vec::new();
    for index in 0..count {
        match registry_subkey_name(key, index) {
            Ok(name) => names.push(name),
            Err(error) => {
                // SAFETY: key is closed before the error propagates.
                unsafe { RegCloseKey(key) };
                return Err(error);
            }
        }
    }
    // SAFETY: key was opened above and is closed exactly once.
    unsafe { RegCloseKey(key) };
    Ok(names)
}

/// Every installed Appx package full name in the Windows package stores
/// whose name matches a Qualcomm QNN execution provider family: the current-user
/// WinML AppModel repository (where modern Windows ML QNN EP v2+ packages with
/// v73/v79/v81+ stubs register), the per-user/all-user Appx store, and the
/// machine-wide AppModel repository. Entries are deduplicated across all stores.
#[cfg(windows)]
fn registry_packages() -> (Vec<String>, Vec<String>) {
    let mut names = Vec::new();
    let mut errors = Vec::new();
    for (hive, root) in [
        (HKCU, USER_REPOSITORY_PACKAGES_KEY),
        (HKLM, APPX_APPLICATIONS_KEY),
        (HKLM, REPOSITORY_PACKAGES_KEY),
    ] {
        match registry_subkeys(hive, root) {
            Ok(subkeys) => {
                for name in subkeys {
                    if is_qnn_family(&name) && !names.contains(&name) {
                        names.push(name);
                    }
                }
            }
            Err(error) => errors.push(error),
        }
    }
    (names, errors)
}

#[cfg(windows)]
fn registry_string_value(hive: Handle, sub_key: &str, value: &str) -> Result<PathBuf, String> {
    let sub_wide = wide(OsStr::new(sub_key));
    let mut key = null_mut();
    // SAFETY: `hive` is a valid predefined registry root pseudo-handle and
    // `sub_wide` is a NUL-terminated wide subkey name; RegOpenKeyExW writes
    // the output handle only on success.
    let opened = unsafe { RegOpenKeyExW(hive, sub_wide.as_ptr(), 0, KEY_READ, &mut key) };
    if opened != ERROR_SUCCESS {
        return Err(format!("RegOpenKeyExW({sub_key}) failed: {opened}"));
    }
    let value_name = wide(OsStr::new(value));
    let mut data_type = 0;
    let mut size = 0;
    // SAFETY: key is the handle opened above; the sizing call writes only
    // the two outputs.
    let status = unsafe {
        RegQueryValueExW(
            key,
            value_name.as_ptr(),
            null_mut(),
            &mut data_type,
            null_mut(),
            &mut size,
        )
    };
    if status != ERROR_SUCCESS || size == 0 {
        // SAFETY: key is closed exactly once on every exit path.
        unsafe { RegCloseKey(key) };
        return Err(format!("{value} of {sub_key} unavailable: {status}"));
    }
    if data_type != REG_SZ && data_type != REG_EXPAND_SZ {
        // SAFETY: key is closed exactly once on every exit path.
        unsafe { RegCloseKey(key) };
        return Err(format!(
            "{value} of {sub_key} has unexpected type {data_type}"
        ));
    }
    let mut chars = vec![0u16; size as usize / 2 + 1];
    // SAFETY: key, value_name and chars are the buffers the sizing call
    // described; data_size is updated in place with the written bytes.
    let status = unsafe {
        RegQueryValueExW(
            key,
            value_name.as_ptr(),
            null_mut(),
            &mut data_type,
            chars.as_mut_ptr().cast::<u8>(),
            &mut size,
        )
    };
    // SAFETY: key is closed exactly once on every exit path.
    unsafe { RegCloseKey(key) };
    if status != ERROR_SUCCESS {
        return Err(format!("{value} read of {sub_key} failed: {status}"));
    }
    let mut text = String::from_utf16_lossy(&chars[..(size as usize) / 2])
        .trim_end_matches('\0')
        .to_string();
    // A REG_EXPAND_SZ value may still carry percent-form environment
    // references; expand them so the root is a real absolute path.
    if text.contains('%') {
        let source = wide(OsStr::new(&text));
        let mut expanded = vec![0u16; source.len() * 2];
        let mut written = 0;
        for _ in 0..2 {
            // SAFETY: source and expanded are wide buffers sized from the
            // source length; the call reports the required size when
            // expanded is too small and writes at most that many units.
            written = unsafe {
                ExpandEnvironmentStringsW(
                    source.as_ptr(),
                    expanded.as_mut_ptr(),
                    expanded.len() as u32,
                )
            };
            if written == 0 || (written as usize) <= expanded.len() {
                break;
            }
            expanded.resize(written as usize, 0);
        }
        if written > 1 && (written as usize) <= expanded.len() {
            text = String::from_utf16_lossy(&expanded[..written as usize - 1]);
        }
    }
    Ok(PathBuf::from(text))
}

/// Read the package root path recorded by either the current-user WinML
/// AppModel repository (`PackageRootFolder` / `InstallLocation`) or the
/// machine AppModel repository (`InstallLocation`). Used when
/// `GetPackagePathByFullName` cannot resolve a registered package.
#[cfg(windows)]
fn registry_install_location(full_name: &str) -> Result<PathBuf, String> {
    let user_key = format!("{USER_REPOSITORY_PACKAGES_KEY}\\{full_name}");
    if let Ok(path) = registry_string_value(HKCU, &user_key, "PackageRootFolder")
        .or_else(|_| registry_string_value(HKCU, &user_key, "InstallLocation"))
    {
        return Ok(path);
    }
    let machine_key = format!("{REPOSITORY_PACKAGES_KEY}\\{full_name}");
    registry_string_value(HKLM, &machine_key, "InstallLocation")
}

/// The installed package full names of one family. FindPackagesByPackageFamily
/// is used only for family names the OS package stores discovered; nothing
/// is pinned in source.
#[cfg(windows)]
fn package_names(family: &str) -> Result<Vec<String>, String> {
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
                    format!(
                        "FindPackagesByPackageFamily({family}) returned an unterminated name"
                    )
                })?;
            names.push(String::from_utf16_lossy(&chars[offset..offset + terminator]));
        }
        return Ok(names);
    }
}

/// The absolute package root of an installed package full name.
#[cfg(windows)]
fn package_path(name: &str) -> Result<PathBuf, String> {
    let full_name = wide(OsStr::new(name));
    let mut length = 0;
    // SAFETY: sizing call has a valid package name and length output.
    let status = unsafe { GetPackagePathByFullName(full_name.as_ptr(), &mut length, null_mut()) };
    if status != INSUFFICIENT_BUFFER && status != 0 {
        return Err(format!(
            "GetPackagePathByFullName({name}) sizing failed: {status}"
        ));
    }
    if length == 0 {
        return Err(format!(
            "GetPackagePathByFullName({name}) returned an empty path"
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
                return Err(format!(
                    "GetPackagePathByFullName({name}) reported insufficient buffer without a larger size"
                ));
            }
            continue;
        }
        if result != 0 {
            return Err(format!(
                "GetPackagePathByFullName({name}) failed: {result}"
            ));
        }
        let end = chars.iter().position(|&c| c == 0).unwrap_or(chars.len());
        return Ok(PathBuf::from(OsString::from_wide(&chars[..end])));
    }
}

/// Discover every installed Qualcomm QNN execution provider package,
/// newest package version first. The installed package stores are the
/// primary source; for every family found there, the package manager is
/// then queried for the complete package set of that family, so a package
/// the registry stores have not caught up with still resolves.
#[cfg(windows)]
fn discover(failures: &mut Vec<String>) -> Result<Vec<String>, String> {
    let (mut names, mut discovery_failures) = registry_packages();
    failures.append(&mut discovery_failures);
    let mut families: Vec<String> = Vec::new();
    for name in &names {
        if let Some(family) = family_of(name) {
            if !families.iter().any(|known| known == family) {
                families.push(family.to_string());
            }
        }
    }
    for family in &families {
        match package_names(family) {
            Ok(found) => {
                for name in found {
                    if !names.contains(&name) {
                        names.push(name);
                    }
                }
            }
            Err(error) => failures.push(error),
        }
    }
    Ok(order_packages(names))
}

#[cfg(windows)]
type FileStamp = (u64, Option<SystemTime>);

#[cfg(windows)]
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct ProviderFingerprint {
    user_repo_store: Option<(u32, u64)>,
    appx_store: Option<(u32, u64)>,
    repo_store: Option<(u32, u64)>,
    qnn_dll: Option<(PathBuf, Option<FileStamp>)>,
    cdsp_dll: Option<(PathBuf, Option<FileStamp>)>,
}

#[cfg(windows)]
#[derive(Clone)]
struct CachedWinner {
    qnn_dll: PathBuf,
    cdsp_dll: PathBuf,
    user_repo_store: Option<(u32, u64)>,
    appx_store: Option<(u32, u64)>,
    repo_store: Option<(u32, u64)>,
    qnn_stamp: FileStamp,
    cdsp_stamp: FileStamp,
}

#[cfg(windows)]
#[derive(Clone)]
pub(super) enum PreparedProvider {
    Cached {
        qnn_dll: PathBuf,
        cdsp_dll: PathBuf,
    },
    Discovered {
        cdsp_dll: Result<PathBuf, String>,
        candidates: Vec<PathBuf>,
        failures: Vec<String>,
        user_repo_store: Option<(u32, u64)>,
        appx_store: Option<(u32, u64)>,
        repo_store: Option<(u32, u64)>,
    },
}

#[cfg(windows)]
static RESOLVED_PACKAGE: Mutex<Option<CachedWinner>> = Mutex::new(None);

#[cfg(windows)]
fn file_stamp(path: &Path) -> Option<FileStamp> {
    std::fs::metadata(path)
        .ok()
        .filter(|m| m.is_file())
        .map(|m| (m.len(), m.modified().ok()))
}

#[cfg(windows)]
fn registry_key_stamp(hive: Handle, root: &str) -> Option<(u32, u64)> {
    let root_wide = wide(OsStr::new(root));
    let mut key = null_mut();
    // SAFETY: `hive` is a valid predefined registry root pseudo-handle and
    // `root_wide` is a NUL-terminated wide subkey name; RegOpenKeyExW writes
    // `key` on success.
    let opened = unsafe { RegOpenKeyExW(hive, root_wide.as_ptr(), 0, KEY_READ, &mut key) };
    if opened != ERROR_SUCCESS {
        return None;
    }
    let mut count = 0u32;
    let mut last_write = 0u64;
    // SAFETY: `key` was opened above; output slots are valid stack pointers.
    let status = unsafe {
        RegQueryInfoKeyW(
            key,
            null_mut(),
            null_mut(),
            null_mut(),
            &mut count,
            null_mut(),
            null_mut(),
            null_mut(),
            null_mut(),
            null_mut(),
            null_mut(),
            &mut last_write,
        )
    };
    // SAFETY: `key` is closed exactly once.
    unsafe { RegCloseKey(key) };
    (status == ERROR_SUCCESS).then_some((count, last_write))
}

#[cfg(windows)]
pub(super) fn current_fingerprint() -> ProviderFingerprint {
    let user_repo_store = registry_key_stamp(HKCU, USER_REPOSITORY_PACKAGES_KEY);
    let appx_store = registry_key_stamp(HKLM, APPX_APPLICATIONS_KEY);
    let repo_store = registry_key_stamp(HKLM, REPOSITORY_PACKAGES_KEY);
    let cached = RESOLVED_PACKAGE
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
        .clone();
    match cached {
        Some(winner) => ProviderFingerprint {
            user_repo_store,
            appx_store,
            repo_store,
            qnn_dll: Some((winner.qnn_dll.clone(), file_stamp(&winner.qnn_dll))),
            cdsp_dll: Some((winner.cdsp_dll.clone(), file_stamp(&winner.cdsp_dll))),
        },
        None => ProviderFingerprint {
            user_repo_store,
            appx_store,
            repo_store,
            qnn_dll: None,
            cdsp_dll: None,
        },
    }
}

/// Map one candidate provider DLL and verify the CDSP transport it needs.
#[cfg(windows)]
fn open_with_cdsp(path: &Path, cdsp_dll: &Path) -> Result<Library, String> {
    if !path.is_absolute() {
        return Err(format!(
            "QNN provider path is not absolute: {}",
            path.display()
        ));
    }
    let cdsp = crate::signal::open_verified_cdsp_library(cdsp_dll).map_err(|error| {
        format!("CDSP transport unavailable for {}: {error}", path.display())
    })?;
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

/// Discover or validate cached QNN provider and CDSP transport paths outside
/// `NpuSessionLock` and `StdoutSilence` so registry/SetupAPI enumeration never
/// extends the cross-process NPU mutex critical section.
#[cfg(windows)]
pub(super) fn prepare() -> Result<PreparedProvider, String> {
    let user_repo_store = registry_key_stamp(HKCU, USER_REPOSITORY_PACKAGES_KEY);
    let appx_store = registry_key_stamp(HKLM, APPX_APPLICATIONS_KEY);
    let repo_store = registry_key_stamp(HKLM, REPOSITORY_PACKAGES_KEY);
    {
        let guard = RESOLVED_PACKAGE
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        if let Some(winner) = guard.as_ref() {
            if winner.user_repo_store == user_repo_store
                && winner.appx_store == appx_store
                && winner.repo_store == repo_store
                && file_stamp(&winner.qnn_dll) == Some(winner.qnn_stamp)
                && file_stamp(&winner.cdsp_dll) == Some(winner.cdsp_stamp)
            {
                return Ok(PreparedProvider::Cached {
                    qnn_dll: winner.qnn_dll.clone(),
                    cdsp_dll: winner.cdsp_dll.clone(),
                });
            }
        }
    }
    prepare_uncached(user_repo_store, appx_store, repo_store)
}

#[cfg(windows)]
fn prepare_uncached(
    user_repo_store: Option<(u32, u64)>,
    appx_store: Option<(u32, u64)>,
    repo_store: Option<(u32, u64)>,
) -> Result<PreparedProvider, String> {
    let mut failures = Vec::new();
    let discovered = match discover(&mut failures) {
        Ok(names) => names,
        Err(error) => {
            failures.push(error);
            Vec::new()
        }
    };
    let mut candidates = Vec::new();
    for name in &discovered {
        let root = match package_path(name).or_else(|primary| {
            registry_install_location(name).map_err(|fallback| format!("{primary}; {fallback}"))
        }) {
            Ok(root) => root,
            Err(error) => {
                failures.push(error);
                continue;
            }
        };
        for candidate in dll_candidates(&root) {
            if !candidates.contains(&candidate) {
                candidates.push(candidate);
            }
        }
    }
    if candidates.is_empty() {
        return if failures.is_empty() {
            Err(format!(
                "no Qualcomm QNN execution provider packages discovered in the {USER_REPOSITORY_PACKAGES_KEY}, {APPX_APPLICATIONS_KEY}, and {REPOSITORY_PACKAGES_KEY} package stores"
            ))
        } else {
            Err(format!(
                "QNN execution provider unavailable: {}",
                failures.join("; ")
            ))
        };
    }
    let cdsp_dll = crate::signal::resolve_cdsp_dll_path();
    Ok(PreparedProvider::Discovered {
        cdsp_dll,
        candidates,
        failures,
        user_repo_store,
        appx_store,
        repo_store,
    })
}

/// Load the prepared QNN execution provider DLL inside an active
/// `NpuSessionLock` + `StdoutSilence` guard.
#[cfg(windows)]
pub(super) fn load_prepared(prepared: &PreparedProvider) -> Result<Library, String> {
    let _stdout_silence = super::StdoutSilence::enter();
    load_prepared_in_silenced_session(prepared)
}

/// Load the prepared QNN execution provider DLL on a dedicated NPU worker
/// thread while the session owner thread already holds `NpuSessionLock` and
/// `StdoutSilence` (avoiding re-entering `StdoutSilence` from the worker
/// thread, which would deadlock against the owner's `StdoutLock`).
#[cfg(windows)]
pub(super) fn load_prepared_in_silenced_session(
    prepared: &PreparedProvider,
) -> Result<Library, String> {
    match prepared {
        PreparedProvider::Cached { qnn_dll, cdsp_dll } => {
            if let Ok(library) = open_with_cdsp(qnn_dll, cdsp_dll) {
                return Ok(library);
            }
            {
                let mut guard = RESOLVED_PACKAGE
                    .lock()
                    .unwrap_or_else(|poisoned| poisoned.into_inner());
                *guard = None;
            }
            let user_repo_store = registry_key_stamp(HKCU, USER_REPOSITORY_PACKAGES_KEY);
            let appx_store = registry_key_stamp(HKLM, APPX_APPLICATIONS_KEY);
            let repo_store = registry_key_stamp(HKLM, REPOSITORY_PACKAGES_KEY);
            let fresh = prepare_uncached(user_repo_store, appx_store, repo_store)?;
            load_discovered(&fresh)
        }
        PreparedProvider::Discovered { .. } => load_discovered(prepared),
    }
}

#[cfg(windows)]
fn load_discovered(prepared: &PreparedProvider) -> Result<Library, String> {
    let PreparedProvider::Discovered {
        cdsp_dll,
        candidates,
        failures: initial_failures,
        user_repo_store,
        appx_store,
        repo_store,
    } = prepared
    else {
        return Err("expected discovered QNN provider list".into());
    };
    let mut failures = initial_failures.clone();
    let cdsp_path = match cdsp_dll {
        Ok(path) => path,
        Err(error) => {
            for candidate in candidates {
                failures.push(format!(
                    "CDSP transport unavailable for {}: {error}",
                    candidate.display()
                ));
            }
            return Err(format!(
                "QNN execution provider unavailable: {}",
                failures.join("; ")
            ));
        }
    };
    for candidate in candidates {
        match open_with_cdsp(candidate, cdsp_path) {
            Ok(library) => {
                if let (Some(qnn_stamp), Some(cdsp_stamp)) =
                    (file_stamp(candidate), file_stamp(cdsp_path))
                {
                    let mut guard = RESOLVED_PACKAGE
                        .lock()
                        .unwrap_or_else(|poisoned| poisoned.into_inner());
                    *guard = Some(CachedWinner {
                        qnn_dll: candidate.clone(),
                        cdsp_dll: cdsp_path.clone(),
                        user_repo_store: *user_repo_store,
                        appx_store: *appx_store,
                        repo_store: *repo_store,
                        qnn_stamp,
                        cdsp_stamp,
                    });
                }
                return Ok(library);
            }
            Err(error) => failures.push(error),
        }
    }
    if failures.is_empty() {
        Err(format!(
            "no Qualcomm QNN execution provider packages discovered in the {APPX_APPLICATIONS_KEY} and {REPOSITORY_PACKAGES_KEY} package stores"
        ))
    } else {
        Err(format!(
            "QNN execution provider unavailable: {}",
            failures.join("; ")
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[cfg(windows)]
    #[ignore = "inspects live Windows QNN WinML package discovery without acquiring NPU device"]
    fn live_windows_discovers_newest_winml_qnn_package_and_provider_version() {
        let prepared = prepare().expect("prepare failed");
        let PreparedProvider::Discovered {
            candidates,
            cdsp_dll,
            ..
        } = prepared
        else {
            panic!("expected fresh Discovered provider list");
        };
        assert!(!candidates.is_empty(), "no QnnHtp.dll candidates found");
        eprintln!("[LIVE WINML QNN CANDIDATES]");
        for (i, c) in candidates.iter().enumerate() {
            eprintln!("  [{i}] {}", c.display());
        }
        let cdsp = cdsp_dll.expect("cdsp dll missing");
        let lib = open_with_cdsp(&candidates[0], &cdsp).expect("open_with_cdsp failed on #1 candidate");
        type GetProviders =
            unsafe extern "C" fn(*mut *const *const std::ffi::c_void, *mut u32) -> u64;
        let get: GetProviders = unsafe { std::mem::transmute(lib.providers) };
        let mut table: *const *const std::ffi::c_void = std::ptr::null();
        let mut count: u32 = 0;
        let status = unsafe { get(&mut table, &mut count) };
        assert_eq!(status, 0, "QnnInterface_getProviders failed: {status:#x}");
        assert!(count > 0 && !table.is_null());
        #[repr(C)]
        struct RawProvider {
            backend_id: u32,
            _name: *const i8,
            versions: [u32; 6],
        }
        let mut cands = Vec::new();
        for i in 0..count as usize {
            let p = unsafe { *table.add(i) };
            if !p.is_null() {
                let raw = unsafe { &*(p as *const RawProvider) };
                cands.push(super::super::npu_provider::Candidate {
                    index: i,
                    header: super::super::npu_provider::Header {
                        backend_id: raw.backend_id,
                        versions: raw.versions,
                    },
                });
            }
        }
        let winner = super::super::npu_provider::negotiate(&cands, count)
            .expect("no compatible NPU provider negotiated");
        let v = cands.iter().find(|c| c.index == winner).unwrap().header.versions;
        eprintln!(
            "[LIVE WINML QNN LOADED] path={} core={}.{}.{} backend={}.{}.{} (providers={count})",
            lib.path, v[0], v[1], v[2], v[3], v[4], v[5]
        );
    }

    #[test]
    fn package_names_match_qualcomm_qnn_families() {
        assert!(is_qnn_family(
            "WindowsWorkload.EP.Qualcomm.QNN.1.8_8wekyb3d8bbwe"
        ));
        assert!(is_qnn_family(
            "Microsoft.WinML.Qualcomm.QNN.EP.Framework.2_8wekyb3d8bbwe"
        ));
        assert_eq!(
            order_packages(vec![
                "WindowsWorkload.EP.Qualcomm.QNN.Framework.1.8_1.8.46.0_arm64__8wekyb3d8bbwe"
                    .to_string(),
                "Microsoft.WinML.Qualcomm.QNN.EP.Framework.2_2.2510.57.0_arm64__8wekyb3d8bbwe"
                    .to_string(),
            ])[0],
            "Microsoft.WinML.Qualcomm.QNN.EP.Framework.2_2.2510.57.0_arm64__8wekyb3d8bbwe"
        );
        assert!(is_qnn_family(
            "windowsworkload.ep.qualcomm.qnn.3.1_x64__8wekyb3d8bbwe"
        ));
        assert!(!is_qnn_family(
            "Microsoft.WindowsCalculator_11.0.0.0_x64__8wekyb3d8bbwe"
        ));
        assert!(!is_qnn_family(
            "QualcommAdreno.OpenGL.OpenCL_2.1.0.0_x64__8wekyb3d8bbwe"
        ));
        assert!(!is_qnn_family(
            "WindowsWorkload.EP.MediaFoundation.QNNOnly_1.0.0.0_x64__8wekyb3d8bbwe"
        ));
    }

    #[test]
    fn family_is_the_name_prefix_before_the_first_underscore() {
        assert_eq!(
            family_of("WindowsWorkload.EP.Qualcomm.QNN.1.8_2.0.0.0_x64__8wekyb3d8bbwe"),
            Some("WindowsWorkload.EP.Qualcomm.QNN.1.8")
        );
        assert_eq!(family_of("NoUnderscoreHere"), None);
        assert_eq!(family_of("_2.0.0.0_x64__8wekyb3d8bbwe"), None);
    }

    #[test]
    fn version_components_parse_from_the_package_full_name() {
        assert_eq!(
            version_of("WindowsWorkload.EP.Qualcomm.QNN.1.8_1.8.0.0_x64__8wekyb3d8bbwe"),
            Some(vec![1, 8, 0, 0])
        );
        assert_eq!(
            version_of("WindowsWorkload.EP.Qualcomm.QNN.2.0_2.0.0.0_x64__8wekyb3d8bbwe"),
            Some(vec![2, 0, 0, 0])
        );
        assert_eq!(
            version_of("WindowsWorkload.EP.Qualcomm.QNN.2.5_2.5.1.0_x64__8wekyb3d8bbwe"),
            Some(vec![2, 5, 1, 0])
        );
        assert_eq!(
            version_of("WindowsWorkload.EP.Qualcomm.QNN.3.1_3.1.0.0_x64__8wekyb3d8bbwe"),
            Some(vec![3, 1, 0, 0])
        );
        assert_eq!(
            version_of("WindowsWorkload.EP.Qualcomm.QNN.1.8_x64__8wekyb3d8bbwe"),
            None
        );
        assert_eq!(version_of("NoUnderscore"), None);
    }

    #[test]
    fn newer_versions_are_tried_first() {
        let ordered = order_packages(vec![
            "WindowsWorkload.EP.Qualcomm.QNN.1.8_1.8.0.0_x64__8wekyb3d8bbwe".to_string(),
            "WindowsWorkload.EP.Qualcomm.QNN.2.0_2.0.0.0_x64__8wekyb3d8bbwe".to_string(),
            "WindowsWorkload.EP.Qualcomm.QNN.2.5_2.5.0.0_x64__8wekyb3d8bbwe".to_string(),
            "WindowsWorkload.EP.Qualcomm.QNN.3.1_3.1.0.0_x64__8wekyb3d8bbwe".to_string(),
        ]);
        assert_eq!(
            ordered,
            vec![
                "WindowsWorkload.EP.Qualcomm.QNN.3.1_3.1.0.0_x64__8wekyb3d8bbwe",
                "WindowsWorkload.EP.Qualcomm.QNN.2.5_2.5.0.0_x64__8wekyb3d8bbwe",
                "WindowsWorkload.EP.Qualcomm.QNN.2.0_2.0.0.0_x64__8wekyb3d8bbwe",
                "WindowsWorkload.EP.Qualcomm.QNN.1.8_1.8.0.0_x64__8wekyb3d8bbwe",
            ]
        );
    }

    #[test]
    fn unversioned_packages_sort_last() {
        let ordered = order_packages(vec![
            "WindowsWorkload.EP.Qualcomm.QNN.1.8_1.8.0.0_x64__8wekyb3d8bbwe".to_string(),
            "WindowsWorkload.EP.Qualcomm.QNN.2.0_x64__8wekyb3d8bbwe".to_string(),
        ]);
        assert_eq!(
            ordered[0],
            "WindowsWorkload.EP.Qualcomm.QNN.1.8_1.8.0.0_x64__8wekyb3d8bbwe"
        );
        assert_eq!(
            ordered[1],
            "WindowsWorkload.EP.Qualcomm.QNN.2.0_x64__8wekyb3d8bbwe"
        );
    }

    #[test]
    fn equal_versions_tie_break_by_name() {
        let ordered = order_packages(vec![
            "WindowsWorkload.EP.Qualcomm.QNN.2.0_2.0.0.0_x64__8wekyb3d8bbwe".to_string(),
            "WindowsWorkload.EP.Qualcomm.QNN.1.8_2.0.0.0_x64__8wekyb3d8bbwe".to_string(),
        ]);
        assert_eq!(
            ordered[0],
            "WindowsWorkload.EP.Qualcomm.QNN.1.8_2.0.0.0_x64__8wekyb3d8bbwe"
        );
        assert_eq!(
            ordered[1],
            "WindowsWorkload.EP.Qualcomm.QNN.2.0_2.0.0.0_x64__8wekyb3d8bbwe"
        );
    }

    #[test]
    fn the_win32_pseudo_handles_have_the_documented_values() {
        // Win32 passes registry keys and module handles as pointer-sized
        // values, and the HKLM pseudo-handle is the documented
        // HKEY_LOCAL_MACHINE value 0x80000002; the cast must survive on
        // every pointer width.
        assert_eq!(
            std::mem::size_of::<Handle>(),
            std::mem::size_of::<*mut std::ffi::c_void>()
        );
        assert_eq!((HKLM as usize) as u32, 0x8000_0002);
    }

    #[test]
    fn provider_dll_candidates_probe_the_execution_provider_directory_first() {
        let root = Path::new("package-root");
        let candidates = dll_candidates(root);
        assert_eq!(candidates.len(), 2);
        assert_eq!(
            candidates[0],
            root.join("ExecutionProvider").join("QnnHtp.dll")
        );
        assert_eq!(candidates[1], root.join("QnnHtp.dll"));
        let file = candidates[0]
            .file_name()
            .unwrap()
            .to_string_lossy()
            .into_owned();
        assert_eq!(file, "QnnHtp.dll");
        let directory = candidates[0]
            .parent()
            .unwrap()
            .file_name()
            .unwrap()
            .to_string_lossy()
            .into_owned();
        assert_eq!(directory, "ExecutionProvider");
    }
}