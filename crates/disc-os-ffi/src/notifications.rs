//! Local wall clock and desktop submission. No process or network transport.
use std::time::Duration;

#[derive(Clone, Copy)]
pub struct LocalTime {
    pub year: i32,
    pub month: u16,
    pub day: u16,
    pub hour: u16,
    pub minute: u16,
}

#[cfg(target_os = "linux")]
pub fn local_time() -> Option<LocalTime> {
    // struct tm on the supported 64-bit Linux ABIs, including the zone fields.
    #[repr(C)]
    struct Calendar {
        sec: i32,
        min: i32,
        hour: i32,
        day: i32,
        month: i32,
        year: i32,
        weekday: i32,
        yearday: i32,
        daylight: i32,
        offset: std::ffi::c_long,
        zone: *const std::ffi::c_char,
    }
    extern "C" {
        fn localtime_r(seconds: *const i64, calendar: *mut Calendar) -> *mut Calendar;
    }
    let now = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .ok()?
        .as_secs() as i64;
    let mut calendar = std::mem::MaybeUninit::uninit();
    // SAFETY: time_t is 64 bits on the target ABIs. The OS writes a complete
    // calendar into our storage on success. We never dereference the zone.
    let t = unsafe {
        if localtime_r(&now, calendar.as_mut_ptr()).is_null() {
            return None;
        }
        calendar.assume_init()
    };
    Some(LocalTime {
        year: t.year + 1900,
        month: (t.month + 1) as u16,
        day: t.day as u16,
        hour: t.hour as u16,
        minute: t.min as u16,
    })
}

#[cfg(windows)]
pub fn local_time() -> Option<LocalTime> {
    #[link(name = "kernel32")]
    extern "system" {
        fn GetLocalTime(time: *mut [u16; 8]);
    }
    let mut time = [0; 8];
    // SAFETY: SYSTEMTIME is eight contiguous WORDs and the pointer is writable.
    unsafe { GetLocalTime(&mut time) };
    Some(LocalTime {
        year: i32::from(time[0]),
        month: time[1],
        day: time[3],
        hour: time[4],
        minute: time[5],
    })
}

#[cfg(not(any(windows, target_os = "linux")))]
pub fn local_time() -> Option<LocalTime> {
    None
}

fn escaped(text: &str) -> String {
    text.replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ShortcutPolicy {
    /// Initial UTF-16 capacity for path-only links. Zero selects automatic sizing.
    pub path_units: u64,
    /// Additional writes after a failed first attempt.
    pub retries: u64,
    pub retry_delay_ms: u64,
}

impl Default for ShortcutPolicy {
    fn default() -> Self {
        Self {
            path_units: 0,
            retries: 2,
            retry_delay_ms: 25,
        }
    }
}

#[cfg(any(windows, test))]
impl ShortcutPolicy {
    fn read_path(
        self,
        automatic_units: usize,
        mut get_path: impl FnMut(&mut [u16], i32) -> i32,
    ) -> Result<String, String> {
        // GetPath takes a signed character count including the terminator.
        // A hint outside that ABI cannot be passed to the shell. Size from
        // the current path instead, and grow whenever the result may be cut.
        let mut units = match i32::try_from(self.path_units) {
            Ok(n) if n > 0 => n,
            _ => i32::try_from(automatic_units).map_err(|_| "Shortcut path length overflow")?,
        }
        .max(2);
        let mut buffer = Vec::new();
        loop {
            let size = units as usize;
            buffer.clear();
            buffer
                .try_reserve_exact(size)
                .map_err(|e| format!("Shortcut path allocation failed: {e}"))?;
            buffer.resize(size, u16::MAX);
            let hr = get_path(&mut buffer, units);
            match hr {
                0 => match buffer.iter().position(|&unit| unit == 0) {
                    Some(0) => return Err("Start menu shortcut target is empty".into()),
                    Some(end) if end + 1 < size => {
                        return String::from_utf16(&buffer[..end])
                            .map_err(|_| "Invalid shortcut target text".into());
                    }
                    // A full buffer can be an exact fit or a truncated path.
                    _ => {}
                },
                // HRESULT_FROM_WIN32(ERROR_INSUFFICIENT_BUFFER / ERROR_MORE_DATA)
                h if matches!(h as u32, 0x8007007a | 0x800700ea) => {}
                _ => {
                    return Err(format!(
                        "Start menu shortcut target missing (HRESULT 0x{:08x})",
                        hr as u32
                    ))
                }
            }
            let next = units.saturating_mul(2);
            if next == units {
                return Err("Shortcut target exceeds the shell character count".into());
            }
            units = next;
        }
    }

    fn write<T>(
        self,
        mut attempt: impl FnMut() -> Result<T, String>,
        mut wait: impl FnMut(Duration),
    ) -> Result<T, String> {
        let mut remaining = self.retries;
        loop {
            match attempt() {
                Err(_) if remaining > 0 => {
                    remaining -= 1;
                    if self.retry_delay_ms != 0 {
                        wait(Duration::from_millis(self.retry_delay_ms));
                    }
                }
                result => return result,
            }
        }
    }
}

#[cfg(test)]
mod shortcut_tests {
    use super::*;

    #[test]
    fn full_and_unterminated_paths_grow_past_the_initial_hint() {
        let path = format!(r"C:\{}\Library.exe", "映像🎞".repeat(1600));
        let mut encoded: Vec<_> = path.encode_utf16().collect();
        encoded.push(0);
        for (hint, first) in [
            (0, 41),
            (5, 5),
            (encoded.len() as u64, encoded.len()),
            (u64::MAX, 41),
        ] {
            let policy = ShortcutPolicy {
                path_units: hint,
                ..Default::default()
            };
            let mut calls = Vec::new();
            let actual = policy
                .read_path(41, |buf, count| {
                    assert_eq!(buf.len(), count as usize);
                    calls.push(buf.len());
                    let copied = buf.len().min(encoded.len());
                    buf[..copied].copy_from_slice(&encoded[..copied]);
                    if calls.len() % 2 == 0 {
                        buf[copied - 1] = 0;
                    }
                    0
                })
                .unwrap();
            assert_eq!(actual, path);
            assert_eq!(calls[0], first);
            assert!(calls.last().unwrap() > &encoded.len());
        }
    }

    #[test]
    fn only_buffer_shortages_retry_path_errors() {
        let policy = ShortcutPolicy::default();
        let mut calls = 0;
        let path = policy
            .read_path(8, |buf, _| {
                calls += 1;
                match calls {
                    1 => 0x8007007au32 as i32,
                    2 => 0x800700eau32 as i32,
                    _ => {
                        buf[..2].copy_from_slice(&[b'X' as u16, 0]);
                        0
                    }
                }
            })
            .unwrap();
        assert_eq!(path, "X");
        for hr in [1, 0x80070005u32 as i32, 0] {
            let mut calls = 0;
            assert!(policy
                .read_path(8, |buf, _| {
                    calls += 1;
                    buf[0] = 0;
                    hr
                })
                .is_err());
            assert_eq!(calls, 1);
        }
    }

    #[test]
    fn retries_wait_only_between_attempts_and_stop_at_success() {
        let policy = ShortcutPolicy {
            retries: u64::MAX,
            retry_delay_ms: 173,
            ..Default::default()
        };
        let mut calls = 0;
        let mut waits = Vec::new();
        let result = policy.write(
            || {
                calls += 1;
                if calls < 7 {
                    Err("busy".into())
                } else {
                    Ok(())
                }
            },
            |delay| waits.push(delay),
        );
        assert_eq!(result, Ok(()));
        assert_eq!(calls, 7);
        assert_eq!(waits, vec![Duration::from_millis(173); 6]);
    }

    #[test]
    fn write_exhaustion_reports_the_last_error_without_a_final_delay() {
        for (retries, retry_delay_ms) in [(0, 100), (5, 0), (4, u64::MAX)] {
            let policy = ShortcutPolicy {
                retries,
                retry_delay_ms,
                ..Default::default()
            };
            let mut calls = 0;
            let mut waits = Vec::new();
            let result = policy.write::<()>(
                || {
                    calls += 1;
                    Err(format!("failure {calls}"))
                },
                |delay| waits.push(delay),
            );
            assert_eq!(calls, retries + 1);
            assert_eq!(result, Err(format!("failure {calls}")));
            let count = if retry_delay_ms == 0 {
                0
            } else {
                retries as usize
            };
            assert_eq!(waits, vec![Duration::from_millis(retry_delay_ms); count]);
        }
    }
}

/// Success means accepted by the local service. Display and playback remain
/// subject to the desktop's focus, accessibility and audio preferences.
pub fn submit(title: &str, body: &str, sound: bool, bus_timeout: Duration) -> Result<(), String> {
    submit_with_policy(title, body, sound, bus_timeout, ShortcutPolicy::default())
}

pub fn submit_with_policy(
    title: &str,
    body: &str,
    sound: bool,
    bus_timeout: Duration,
    shortcut: ShortcutPolicy,
) -> Result<(), String> {
    #[cfg(not(windows))]
    let _ = shortcut;
    #[cfg(target_os = "linux")]
    return crate::fs::desktop_notification(title, &escaped(body), sound, bus_timeout);
    #[cfg(windows)]
    {
        let _ = bus_timeout;
        toast::submit(title, body, sound, shortcut)
    }
    #[cfg(not(any(windows, target_os = "linux")))]
    Err("Desktop notifications are unavailable".into())
}

#[cfg(windows)]
pub const WINDOWS_APP_USER_MODEL_ID: &str = "DiscLibrary.Desktop";

#[cfg(windows)]
pub const WINDOWS_SHORTCUT_FILE_NAME: &str = "Disc Library.lnk";

#[cfg(windows)]
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WindowsShortcutInfo {
    pub target: String,
    pub app_user_model_id: Option<String>,
}

#[cfg(windows)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WindowsNotificationSetting {
    Enabled,
    DisabledForApplication,
    DisabledForUser,
    DisabledByGroupPolicy,
    DisabledByManifest,
    Unknown(i32),
}

#[cfg(windows)]
pub fn windows_shortcut_path() -> Result<std::path::PathBuf, String> {
    toast::shortcut_path()
}

#[cfg(windows)]
pub fn ensure_windows_shortcut() -> Result<std::path::PathBuf, String> {
    toast::ensure_runtime_shortcut(ShortcutPolicy::default())
}

#[cfg(windows)]
pub fn verify_windows_shortcut(path: &std::path::Path) -> Result<WindowsShortcutInfo, String> {
    toast::verify_shortcut(path, ShortcutPolicy::default())
}

#[cfg(windows)]
pub fn windows_toast_setting() -> Result<WindowsNotificationSetting, String> {
    toast::notification_setting()
}

#[cfg(windows)]
pub fn windows_toast_history() -> Result<Vec<String>, String> {
    toast::delivered_history()
}

#[cfg(windows)]
pub fn clear_windows_toast_history() -> Result<(), String> {
    toast::clear_delivered_history()
}

#[cfg(windows)]
mod toast {
    use super::{
        ShortcutPolicy, WindowsNotificationSetting, WindowsShortcutInfo,
        WINDOWS_APP_USER_MODEL_ID as ID, WINDOWS_SHORTCUT_FILE_NAME as SHORTCUT_FILE_NAME,
    };
    use crate::capture_win::{
        ck, g, vcall, winrt_factory, CoTaskMemFree, Com, WindowsCreateString, WindowsDeleteString,
        G, P,
    };
    use crate::media_mf::{PropVariant, PropVariantClear};
    use std::path::{Path, PathBuf};
    use std::ptr::{null, null_mut};
    use std::sync::Mutex;

    const DISPLAY_NAME: &str = "Disc Library";

    const FOLDERID_PROGRAMS: G = g(0xa77f5d77_2e2b_44c3_a6a2_aba601054a51);
    const CLSID_SHELL_LINK: G = g(0x00021401_0000_0000_c000_000000000046);
    const IID_ISHELL_LINK_W: G = g(0x000214f9_0000_0000_c000_000000000046);
    const IID_IPERSIST_FILE: G = g(0x0000010b_0000_0000_c000_000000000046);
    const IID_IPROPERTY_STORE: G = g(0x886d8eeb_8cf2_4446_8d02_cdba1dbdcf99);

    const XML: G = g(0xf7f3a506_1e87_42d6_bcfb_b8c809fa5494);
    const XML_IO: G = g(0x6cd0e74e_ee65_4489_9ebf_ca43e87ba637);
    const XML_SERIALIZER: G = g(0x5cc5b382_e6dd_4991_abef_06d8d2e7bd0c);
    const FACTORY: G = g(0x04124b20_82c6_4229_b109_fd9ed4662b53);
    const MANAGER: G = g(0x50ac103f_d235_4598_bbef_98fe4d1a3ad4);
    const MANAGER2: G = g(0x7ab93c52_0e48_4750_ba9d_1a4113981847);
    const HISTORY2: G = g(0x3bc3d253_2f31_4092_9129_8ad5abf067da);
    const MIRRORING: G = g(0x31e8aed8_8141_4f99_bc0a_c4ed21297d77);

    const CLSCTX_INPROC_SERVER: u32 = 1;
    const STGM_READ: u32 = 0;
    const VT_LPWSTR: u16 = 31;
    const SHCNE_CREATE: i32 = 0x0000_0002;
    const SHCNE_UPDATEITEM: i32 = 0x0000_2000;
    const SHCNF_PATHW: u32 = 0x0005;
    const SHCNF_FLUSH: u32 = 0x1000;

    #[repr(C)]
    struct PropertyKey {
        fmtid: G,
        pid: u32,
    }

    // System.AppUserModel.ID: {9F4C2855-9F79-4B39-A8D0-E1D42DE1D5F3}, pid 5
    const PKEY_APP_USER_MODEL_ID: PropertyKey = PropertyKey {
        fmtid: g(0x9f4c2855_9f79_4b39_a8d0_e1d42de1d5f3),
        pid: 5,
    };

    static SHORTCUT_LOCK: Mutex<()> = Mutex::new(());

    #[link(name = "advapi32")]
    extern "system" {
        fn RegSetKeyValueW(
            key: isize,
            sub: *const u16,
            name: *const u16,
            kind: u32,
            data: *const u8,
            bytes: u32,
        ) -> i32;
    }
    #[link(name = "ole32")]
    extern "system" {
        fn CoCreateInstance(c: *const u8, u: isize, f: u32, i: *const u8, o: *mut isize) -> i32;
    }
    #[link(name = "shell32")]
    extern "system" {
        fn SHGetKnownFolderPath(
            rfid: *const G,
            flags: u32,
            token: P,
            out: *mut *mut u16,
        ) -> i32;
        fn SHGetNameFromIDList(item: P, form: u32, name: *mut *mut u16) -> i32;
        fn SHChangeNotify(
            event_id: i32,
            flags: u32,
            item1: *const u16,
            item2: *const u16,
        );
        fn SetCurrentProcessExplicitAppUserModelID(app_id: *const u16) -> i32;
    }
    #[link(name = "runtimeobject")]
    extern "system" {
        fn RoInitialize(model: u32) -> i32;
        fn RoUninitialize();
        fn RoActivateInstance(class: P, instance: *mut P) -> i32;
        fn WindowsGetStringRawBuffer(string: P, length: *mut u32) -> *const u16;
    }

    struct Apartment;
    impl Apartment {
        fn enter() -> Result<Self, String> {
            // SAFETY: MTA on worker threads, retry STA if the UI owns this thread.
            let hr = unsafe { RoInitialize(1) };
            let hr = if hr == 0x80010106u32 as i32 {
                unsafe { RoInitialize(0) }
            } else {
                hr
            };
            ck(hr, "Notification runtime")?;
            Ok(Self)
        }
    }
    impl Drop for Apartment {
        fn drop(&mut self) {
            // SAFETY: balanced with a successful RoInitialize on this thread.
            unsafe { RoUninitialize() };
        }
    }

    struct OwnedPropVariant(PropVariant);
    impl Default for OwnedPropVariant {
        fn default() -> Self {
            Self(PropVariant::default())
        }
    }
    impl Drop for OwnedPropVariant {
        fn drop(&mut self) {
            // SAFETY: self.0 was populated by IPropertyStore::GetValue (or zero-initialized).
            unsafe {
                PropVariantClear(&mut self.0);
            }
        }
    }

    struct Text(P);
    impl Text {
        fn new(value: &str) -> Result<Self, String> {
            let units: Vec<u16> = value.encode_utf16().collect();
            let len = units.len().try_into().map_err(|_| "Message too long")?;
            let mut handle = null_mut();
            // SAFETY: the OS copies len UTF-16 units and returns an owned HSTRING.
            ck(
                unsafe { WindowsCreateString(units.as_ptr(), len, &mut handle) },
                "Notification text",
            )?;
            Ok(Self(handle))
        }

        fn to_string(&self) -> String {
            if self.0.is_null() {
                return String::new();
            }
            let mut len = 0u32;
            // SAFETY: self.0 is a live HSTRING; raw buffer remains valid while self lives.
            let ptr = unsafe { WindowsGetStringRawBuffer(self.0, &mut len) };
            if ptr.is_null() || len == 0 {
                return String::new();
            }
            // SAFETY: Windows guarantees len UTF-16 code units at ptr.
            let slice = unsafe { std::slice::from_raw_parts(ptr, len as usize) };
            String::from_utf16_lossy(slice)
        }
    }
    impl Drop for Text {
        fn drop(&mut self) {
            if !self.0.is_null() {
                // SAFETY: Text owns this string handle.
                unsafe { WindowsDeleteString(self.0) };
            }
        }
    }

    fn wide(value: &str) -> Vec<u16> {
        value.encode_utf16().chain([0]).collect()
    }

    fn wide_os(path: &Path) -> Vec<u16> {
        use std::os::windows::ffi::OsStrExt;
        path.as_os_str().encode_wide().chain([0]).collect()
    }

    fn read_wide_z(ptr: *const u16) -> String {
        if ptr.is_null() {
            return String::new();
        }
        let mut len = 0usize;
        // SAFETY: ptr is a NUL-terminated UTF-16 string returned by a Windows API.
        unsafe {
            while *ptr.add(len) != 0 {
                len += 1;
            }
            String::from_utf16_lossy(std::slice::from_raw_parts(ptr, len))
        }
    }

    fn normalize_win_path(path: &Path) -> String {
        let raw = path.to_string_lossy();
        let stripped = if let Some(unc) = raw.strip_prefix(r"\\?\UNC\") {
            format!(r"\\{unc}")
        } else if let Some(rest) = raw.strip_prefix(r"\\?\") {
            rest.to_owned()
        } else {
            raw.into_owned()
        };
        stripped.replace('/', "\\")
    }

    fn same_windows_path(actual: &str, expected: &Path) -> bool {
        let a = normalize_win_path(Path::new(actual));
        let b = normalize_win_path(expected);
        if a.eq_ignore_ascii_case(&b) {
            return true;
        }
        match (std::fs::canonicalize(&a), std::fs::canonicalize(&b)) {
            (Ok(ca), Ok(cb)) => normalize_win_path(&ca).eq_ignore_ascii_case(&normalize_win_path(&cb)),
            _ => false,
        }
    }

    fn interface(object: &Com, iid: &G) -> Result<Com, String> {
        let mut result = Com::default();
        // IUnknown::QueryInterface, slot 0 on every live COM/WinRT object.
        ck(
            vcall!(object, 0, *const G => iid, *mut P => &mut result.0),
            "Notification interface",
        )?;
        Ok(result)
    }

    fn create_shell_link() -> Result<Com, String> {
        let mut raw: isize = 0;
        // SAFETY: valid CLSID_ShellLink / IID_IShellLinkW pointers and initialized COM apartment.
        ck(
            unsafe {
                CoCreateInstance(
                    &CLSID_SHELL_LINK as *const G as *const u8,
                    0,
                    CLSCTX_INPROC_SERVER,
                    &IID_ISHELL_LINK_W as *const G as *const u8,
                    &mut raw,
                )
            },
            "ShellLink creation",
        )?;
        Ok(Com(raw as P))
    }

    fn programs_dir() -> Result<PathBuf, String> {
        let mut ptr: *mut u16 = null_mut();
        // SAFETY: FOLDERID_PROGRAMS is a valid KNOWNFOLDERID; out pointer is freed with CoTaskMemFree.
        let hr = unsafe { SHGetKnownFolderPath(&FOLDERID_PROGRAMS, 0, null_mut(), &mut ptr) };
        if hr < 0 || ptr.is_null() {
            if !ptr.is_null() {
                unsafe { CoTaskMemFree(ptr) };
            }
            return Err(format!(
                "Start Menu Programs folder unavailable (HRESULT 0x{:08x})",
                hr as u32
            ));
        }
        let dir = PathBuf::from(read_wide_z(ptr));
        // SAFETY: ptr was allocated by SHGetKnownFolderPath via CoTaskMemAlloc.
        unsafe { CoTaskMemFree(ptr) };
        if dir.as_os_str().is_empty() {
            return Err("Start Menu Programs folder path is empty".into());
        }
        Ok(dir)
    }

    pub(super) fn shortcut_path() -> Result<PathBuf, String> {
        Ok(programs_dir()?.join(SHORTCUT_FILE_NAME))
    }

    fn shell_target(link: &Com) -> Option<String> {
        // IShellLinkW::GetIDList (slot 4) and SHGetNameFromIDList return
        // shell-allocated objects, so the full path needs no caller-sized buffer.
        const SIGDN_FILESYSPATH: u32 = 0x80058000;
        let mut item = null_mut();
        let hr = vcall!(link, 4, *mut P => &mut item);
        let mut name = null_mut();
        // SAFETY: the shell owns the format of the returned item list. Both
        // outputs use the task allocator, including on early failure.
        unsafe {
            let found = hr == 0
                && !item.is_null()
                && SHGetNameFromIDList(item, SIGDN_FILESYSPATH, &mut name) == 0
                && !name.is_null();
            let path = found.then(|| read_wide_z(name));
            CoTaskMemFree(name);
            CoTaskMemFree(item.cast());
            path.filter(|s| !s.is_empty())
        }
    }

    fn path_only_target(
        link: &Com,
        automatic_units: usize,
        policy: ShortcutPolicy,
    ) -> Result<String, String> {
        // IShellLinkW::GetPath (slot 3) writes up to count UTF-16 units.
        policy.read_path(automatic_units, |buf, count| {
            vcall!(link, 3, *mut u16 => buf.as_mut_ptr(), i32 => count,
                P => null_mut(), u32 => 0)
        })
    }

    fn read_shortcut_in_apartment(
        path: &Path,
        policy: ShortcutPolicy,
    ) -> Result<WindowsShortcutInfo, String> {
        let meta = std::fs::symlink_metadata(path)
            .map_err(|e| format!("Start menu shortcut missing: {e}"))?;
        if !meta.is_file() {
            return Err("Start menu shortcut path is not a regular file".into());
        }
        let link = create_shell_link()?;
        let persist = interface(&link, &IID_IPERSIST_FILE)?;
        let wide_path = wide_os(path);
        // IPersistFile::Load is vtable slot 5.
        ck(
            vcall!(persist, 5, *const u16 => wide_path.as_ptr(), u32 => STGM_READ),
            "Load start menu shortcut",
        )?;

        let target = match shell_target(&link) {
            Some(target) => target,
            None => path_only_target(&link, wide_path.len(), policy)?,
        };

        let store = interface(&link, &IID_IPROPERTY_STORE)?;
        let mut prop = OwnedPropVariant::default();
        // IPropertyStore::GetValue is vtable slot 5.
        ck(
            vcall!(
                store,
                5,
                *const PropertyKey => &PKEY_APP_USER_MODEL_ID,
                *mut PropVariant => &mut prop.0
            ),
            "Read shortcut AppUserModelID",
        )?;
        let app_user_model_id = if prop.0.vt == VT_LPWSTR && prop.0.value != 0 {
            let text = read_wide_z(prop.0.value as *const u16);
            if text.is_empty() {
                None
            } else {
                Some(text)
            }
        } else {
            None
        };
        Ok(WindowsShortcutInfo {
            target,
            app_user_model_id,
        })
    }

    fn write_shortcut_in_apartment(
        shortcut_path: &Path,
        target_exe: &Path,
        app_id: &str,
    ) -> Result<(), String> {
        let normalized_target = normalize_win_path(target_exe);
        let wide_target = wide(&normalized_target);
        let wide_empty = wide("");
        let wide_desc = wide(DISPLAY_NAME);
        let wide_aumid = wide(app_id);
        let wide_shortcut = wide_os(shortcut_path);

        let link = create_shell_link()?;
        // IShellLinkW::SetPath is vtable slot 20.
        ck(
            vcall!(link, 20, *const u16 => wide_target.as_ptr()),
            "Set shortcut target",
        )?;
        // IShellLinkW::SetArguments is vtable slot 11.
        ck(
            vcall!(link, 11, *const u16 => wide_empty.as_ptr()),
            "Set shortcut arguments",
        )?;
        // IShellLinkW::SetDescription is vtable slot 7.
        ck(
            vcall!(link, 7, *const u16 => wide_desc.as_ptr()),
            "Set shortcut description",
        )?;
        if let Some(parent) = Path::new(&normalized_target).parent() {
            let wide_dir = wide_os(parent);
            // IShellLinkW::SetWorkingDirectory is vtable slot 9.
            ck(
                vcall!(link, 9, *const u16 => wide_dir.as_ptr()),
                "Set shortcut working directory",
            )?;
        }

        let store = interface(&link, &IID_IPROPERTY_STORE)?;
        let mut prop = PropVariant::default();
        prop.vt = VT_LPWSTR;
        prop.value = wide_aumid.as_ptr() as u64;
        // IPropertyStore::SetValue is vtable slot 6. SetValue copies the borrowed
        // UTF-16 string from prop, so we must NOT call PropVariantClear on prop.
        ck(
            vcall!(
                store,
                6,
                *const PropertyKey => &PKEY_APP_USER_MODEL_ID,
                *const PropVariant => &prop
            ),
            "Set shortcut AppUserModelID",
        )?;
        // IPropertyStore::Commit is vtable slot 7.
        ck(vcall!(store, 7), "Commit shortcut properties")?;

        let persist = interface(&link, &IID_IPERSIST_FILE)?;
        // IPersistFile::Save is vtable slot 6.
        ck(
            vcall!(persist, 6, *const u16 => wide_shortcut.as_ptr(), i32 => 1),
            "Save start menu shortcut",
        )?;
        Ok(())
    }

    fn shortcut_matches(info: &WindowsShortcutInfo, target_exe: &Path, app_id: &str) -> bool {
        info.app_user_model_id.as_deref() == Some(app_id)
            && !info.target.is_empty()
            && same_windows_path(&info.target, target_exe)
    }

    fn ensure_shortcut_in_dir(
        dir: &Path,
        target_exe: &Path,
        notify_shell: bool,
        policy: ShortcutPolicy,
    ) -> Result<PathBuf, String> {
        let normalized_target = PathBuf::from(normalize_win_path(target_exe));
        if !normalized_target.is_file() {
            return Err("Notification executable path does not exist".into());
        }
        let target_exe = normalized_target.as_path();
        let shortcut = dir.join(SHORTCUT_FILE_NAME);

        if let Ok(meta) = std::fs::symlink_metadata(dir) {
            if !meta.is_dir() {
                return Err("Start menu folder path is not a directory".into());
            }
        } else {
            std::fs::create_dir_all(dir)
                .map_err(|e| format!("Create start menu folder: {e}"))?;
        }

        enum Update {
            Blocked,
            Current,
            Written(i32),
        }
        // A failed write drops the lock before any wait. Another job may have
        // repaired the link in the meantime. Keep successful writes locked
        // through verification and never retry a non-file destination.
        let (_guard, update) = policy.write(
            || {
                let guard = SHORTCUT_LOCK.lock().unwrap_or_else(|e| e.into_inner());
                let event = if let Ok(meta) = std::fs::symlink_metadata(&shortcut) {
                    if !meta.is_file() {
                        return Ok((guard, Update::Blocked));
                    }
                    if read_shortcut_in_apartment(&shortcut, policy)
                        .is_ok_and(|info| shortcut_matches(&info, target_exe, ID))
                    {
                        return Ok((guard, Update::Current));
                    }
                    SHCNE_UPDATEITEM
                } else {
                    SHCNE_CREATE
                };
                write_shortcut_in_apartment(&shortcut, target_exe, ID)?;
                Ok((guard, Update::Written(event)))
            },
            std::thread::sleep,
        )?;
        let event = match update {
            Update::Blocked => return Err("Start menu shortcut path is not a regular file".into()),
            Update::Current => return Ok(shortcut),
            Update::Written(event) => event,
        };

        if notify_shell {
            let wide_shortcut = wide_os(&shortcut);
            // SAFETY: wide_shortcut is a NUL-terminated UTF-16 path.
            unsafe {
                SHChangeNotify(event, SHCNF_PATHW | SHCNF_FLUSH, wide_shortcut.as_ptr(), null());
            }
        }

        // Re-open the saved shortcut from disk with a fresh COM object and verify
        // both its System.AppUserModel.ID property and target executable path.
        let verified = read_shortcut_in_apartment(&shortcut, policy)?;
        if !shortcut_matches(&verified, target_exe, ID) {
            return Err(format!(
                "Start menu shortcut verification failed (aumid={:?}, target={:?})",
                verified.app_user_model_id, verified.target
            ));
        }
        Ok(shortcut)
    }

    pub(super) fn ensure_runtime_shortcut(policy: ShortcutPolicy) -> Result<PathBuf, String> {
        let _apartment = Apartment::enter()?;
        runtime_shortcut_in_apartment(policy)
    }

    fn runtime_shortcut_in_apartment(policy: ShortcutPolicy) -> Result<PathBuf, String> {
        let dir = programs_dir()?;
        let exe = std::env::current_exe()
            .map_err(|e| format!("Current executable path unavailable: {e}"))?;
        ensure_shortcut_in_dir(&dir, &exe, true, policy)
    }

    pub(super) fn verify_shortcut(
        path: &Path,
        policy: ShortcutPolicy,
    ) -> Result<WindowsShortcutInfo, String> {
        let _apartment = Apartment::enter()?;
        read_shortcut_in_apartment(path, policy)
    }

    fn read_notifier_setting(notifier: &Com) -> Result<WindowsNotificationSetting, String> {
        let mut setting = -1i32;
        // IToastNotifier::get_Setting is vtable slot 8.
        ck(
            vcall!(notifier, 8, *mut i32 => &mut setting),
            "Notification setting",
        )?;
        Ok(match setting {
            0 => WindowsNotificationSetting::Enabled,
            1 => WindowsNotificationSetting::DisabledForApplication,
            2 => WindowsNotificationSetting::DisabledForUser,
            3 => WindowsNotificationSetting::DisabledByGroupPolicy,
            4 => WindowsNotificationSetting::DisabledByManifest,
            other => WindowsNotificationSetting::Unknown(other),
        })
    }

    pub(super) fn notification_setting() -> Result<WindowsNotificationSetting, String> {
        let _apartment = Apartment::enter()?;
        let manager = winrt_factory(
            "Windows.UI.Notifications.ToastNotificationManager",
            &MANAGER,
        )?;
        let app = Text::new(ID)?;
        let mut notifier = Com::default();
        ck(
            vcall!(manager, 7, P => app.0, *mut P => &mut notifier.0),
            "Notification service",
        )?;
        read_notifier_setting(&notifier)
    }

    pub(super) fn delivered_history() -> Result<Vec<String>, String> {
        let _apartment = Apartment::enter()?;
        let manager2 = winrt_factory(
            "Windows.UI.Notifications.ToastNotificationManager",
            &MANAGER2,
        )?;
        let mut history = Com::default();
        // IToastNotificationManagerStatics2::get_History is vtable slot 6.
        ck(
            vcall!(manager2, 6, *mut P => &mut history.0),
            "Notification history",
        )?;
        let history2 = interface(&history, &HISTORY2)?;
        let app = Text::new(ID)?;
        let mut list = Com::default();
        // IToastNotificationHistory2::GetHistoryWithId is vtable slot 7.
        ck(
            vcall!(history2, 7, P => app.0, *mut P => &mut list.0),
            "Read notification history",
        )?;
        let mut size = 0u32;
        // IVectorView<ToastNotification>::get_Size is vtable slot 7.
        ck(vcall!(list, 7, *mut u32 => &mut size), "History size")?;
        let mut xmls = Vec::with_capacity(size as usize);
        for index in 0..size {
            let mut item = Com::default();
            // IVectorView<ToastNotification>::GetAt is vtable slot 6.
            ck(
                vcall!(list, 6, u32 => index, *mut P => &mut item.0),
                "History item",
            )?;
            let mut doc = Com::default();
            // IToastNotification::get_Content is vtable slot 6.
            ck(vcall!(item, 6, *mut P => &mut doc.0), "Toast XML")?;
            let serializer = interface(&doc, &XML_SERIALIZER)?;
            let mut raw = null_mut();
            // IXmlNodeSerializer::GetXml is vtable slot 6.
            ck(
                vcall!(serializer, 6, *mut P => &mut raw),
                "Serialize toast XML",
            )?;
            xmls.push(Text(raw).to_string());
        }
        Ok(xmls)
    }

    pub(super) fn clear_delivered_history() -> Result<(), String> {
        let _apartment = Apartment::enter()?;
        let manager2 = winrt_factory(
            "Windows.UI.Notifications.ToastNotificationManager",
            &MANAGER2,
        )?;
        let mut history = Com::default();
        // IToastNotificationManagerStatics2::get_History is vtable slot 6.
        ck(
            vcall!(manager2, 6, *mut P => &mut history.0),
            "Notification history",
        )?;
        let app = Text::new(ID)?;
        // IToastNotificationHistory::ClearWithId is vtable slot 12.
        ck(
            vcall!(history, 12, P => app.0),
            "Clear notification history",
        )
    }

    pub(super) fn submit(
        title: &str,
        body: &str,
        sound: bool,
        policy: ShortcutPolicy,
    ) -> Result<(), String> {
        // Create and verify our per-user Start Menu shortcut carrying
        // System.AppUserModel.ID before attempting desktop toast delivery.
        let _apartment = Apartment::enter()?;
        runtime_shortcut_in_apartment(policy)?;

        // Bind the current process to our AUMID (best-effort; may return E_FAIL
        // if the process taskbar identity was already locked earlier).
        let wide_id = wide(ID);
        // SAFETY: wide_id is a NUL-terminated UTF-16 AUMID string.
        unsafe {
            let _ = SetCurrentProcessExplicitAppUserModelID(wide_id.as_ptr());
        }

        // Non-packaged installations also register a local display name under
        // HKCU\Software\Classes\AppUserModelId, leaving system notification
        // permissions untouched.
        let key = wide(&format!(r"Software\Classes\AppUserModelId\{ID}"));
        let label = wide(DISPLAY_NAME);
        // SAFETY: HKEY_CURRENT_USER, terminated names and REG_SZ including NUL.
        let status = unsafe {
            RegSetKeyValueW(
                -2147483647,
                key.as_ptr(),
                wide("DisplayName").as_ptr(),
                1,
                label.as_ptr().cast(),
                (label.len() * 2) as u32,
            )
        };
        if status != 0 {
            return Err(format!("Notification registration error {status}"));
        }

        let class = Text::new("Windows.Data.Xml.Dom.XmlDocument")?;
        let mut document = Com::default();
        // SAFETY: class is a valid HSTRING, document owns the returned IInspectable.
        ck(
            unsafe { RoActivateInstance(class.0, &mut document.0) },
            "Toast document",
        )?;
        let loader = interface(&document, &XML_IO)?;
        let xml = interface(&document, &XML)?;
        let audio = if sound {
            ""
        } else {
            r#"<audio silent="true"/>"#
        };
        let content = Text::new(&format!(
            r#"<toast><visual><binding template="ToastGeneric"><text>{}</text><text>{}</text></binding></visual>{audio}</toast>"#,
            super::escaped(title),
            super::escaped(body)
        ))?;
        // IXmlDocumentIO::LoadXml follows the six IInspectable slots.
        ck(vcall!(loader, 6, P => content.0), "Toast content")?;
        let factory = winrt_factory("Windows.UI.Notifications.ToastNotification", &FACTORY)?;
        let mut toast = Com::default();
        // IToastNotificationFactory::CreateToastNotification takes IXmlDocument.
        ck(
            vcall!(factory, 6, P => xml.0, *mut P => &mut toast.0),
            "Toast creation",
        )?;
        let local = interface(&toast, &MIRRORING)?;
        // IToastNotification3::put_NotificationMirroring(Disabled).
        ck(vcall!(local, 7, i32 => 1), "Local notification")?;
        let manager = winrt_factory(
            "Windows.UI.Notifications.ToastNotificationManager",
            &MANAGER,
        )?;
        let app = Text::new(ID)?;
        let mut notifier = Com::default();
        // IToastNotificationManagerStatics::CreateToastNotifierWithId and
        // IToastNotifier::Show both return HRESULT and borrow their inputs.
        ck(
            vcall!(manager, 7, P => app.0, *mut P => &mut notifier.0),
            "Notification service",
        )?;
        if read_notifier_setting(&notifier)? == WindowsNotificationSetting::DisabledByManifest {
            return Err("Desktop notification identity was rejected by Windows".into());
        }
        ck(vcall!(notifier, 6, P => toast.0), "Desktop notification")
    }

    #[cfg(test)]
    mod tests {
        use super::*;
        use std::time::{SystemTime, UNIX_EPOCH};

        struct TempDir(PathBuf);
        impl TempDir {
            fn new(label: &str) -> Self {
                let stamp = SystemTime::now()
                    .duration_since(UNIX_EPOCH)
                    .unwrap()
                    .as_nanos();
                let dir = std::env::temp_dir().join(format!(
                    "disc-notify-shortcut-{label}-{}-{stamp}",
                    std::process::id()
                ));
                std::fs::create_dir_all(&dir).unwrap();
                Self(dir)
            }
        }
        impl Drop for TempDir {
            fn drop(&mut self) {
                let _ = std::fs::remove_dir_all(&self.0);
            }
        }

        #[test]
        fn windows_shortcut_creates_verifies_and_repairs_aumid_and_target() {
            let _apartment = Apartment::enter().unwrap();
            let root = TempDir::new("repair");
            let policy = ShortcutPolicy {
                path_units: 8,
                retries: 6,
                retry_delay_ms: 0,
            };
            let programs = root.0.join("Start Menu").join("Programs");
            let exe = std::env::current_exe().unwrap();

            // 1. Fresh creation inside a not-yet-existing Programs directory.
            let shortcut = ensure_shortcut_in_dir(&programs, &exe, false, policy).unwrap();
            assert_eq!(shortcut, programs.join(SHORTCUT_FILE_NAME));
            let info = verify_shortcut(&shortcut, policy).unwrap();
            assert_eq!(info.app_user_model_id.as_deref(), Some(ID));
            assert!(same_windows_path(&info.target, &exe));

            // 2. Idempotent second check does not fail and preserves properties.
            let again = ensure_shortcut_in_dir(&programs, &exe, false, policy).unwrap();
            assert_eq!(again, shortcut);

            // 2b. Repair a shortcut that points to the right executable but lacks
            // System.AppUserModel.ID entirely (e.g. a legacy Start menu shortcut).
            {
                let _apt = Apartment::enter().unwrap();
                let link = create_shell_link().unwrap();
                let wide_target = wide(&normalize_win_path(&exe));
                ck(vcall!(link, 20, *const u16 => wide_target.as_ptr()), "SetPath").unwrap();
                // Exercise the path-only reader even when the shell also
                // supplies an item list for this executable.
                let path = path_only_target(&link, wide_target.len(), policy).unwrap();
                assert!(same_windows_path(&path, &exe));
                let persist = interface(&link, &IID_IPERSIST_FILE).unwrap();
                let wide_sc = wide_os(&shortcut);
                ck(vcall!(persist, 6, *const u16 => wide_sc.as_ptr(), i32 => 1), "Save").unwrap();
            }
            let legacy = verify_shortcut(&shortcut, policy).unwrap();
            assert_eq!(legacy.app_user_model_id, None);
            assert!(same_windows_path(&legacy.target, &exe));
            ensure_shortcut_in_dir(&programs, &exe, false, policy).unwrap();
            let upgraded = verify_shortcut(&shortcut, policy).unwrap();
            assert_eq!(upgraded.app_user_model_id.as_deref(), Some(ID));
            assert!(same_windows_path(&upgraded.target, &exe));

            // 3. Repair a shortcut whose System.AppUserModel.ID is wrong.
            {
                let _apt = Apartment::enter().unwrap();
                write_shortcut_in_apartment(&shortcut, &exe, "Wrong.AppId").unwrap();
            }
            let wrong = verify_shortcut(&shortcut, policy).unwrap();
            assert_eq!(wrong.app_user_model_id.as_deref(), Some("Wrong.AppId"));
            ensure_shortcut_in_dir(&programs, &exe, false, policy).unwrap();
            let fixed = verify_shortcut(&shortcut, policy).unwrap();
            assert_eq!(fixed.app_user_model_id.as_deref(), Some(ID));

            // 4. Repair a shortcut whose target points to a different file.
            let other_exe = root.0.join("other-disc-library.exe");
            std::fs::write(&other_exe, b"MZ").unwrap();
            {
                let _apt = Apartment::enter().unwrap();
                write_shortcut_in_apartment(&shortcut, &other_exe, ID).unwrap();
            }
            let stale = verify_shortcut(&shortcut, policy).unwrap();
            assert!(same_windows_path(&stale.target, &other_exe));
            ensure_shortcut_in_dir(&programs, &exe, false, policy).unwrap();
            let updated = verify_shortcut(&shortcut, policy).unwrap();
            assert_eq!(updated.app_user_model_id.as_deref(), Some(ID));
            assert!(same_windows_path(&updated.target, &exe));

            // 5. Repair a corrupted shortcut file on disk.
            std::fs::write(&shortcut, b"not-a-valid-lnk").unwrap();
            assert!(verify_shortcut(&shortcut, policy).is_err());
            ensure_shortcut_in_dir(&programs, &exe, false, policy).unwrap();
            let rebuilt = verify_shortcut(&shortcut, policy).unwrap();
            assert_eq!(rebuilt.app_user_model_id.as_deref(), Some(ID));
            assert!(same_windows_path(&rebuilt.target, &exe));
        }

        #[test]
        fn windows_shortcut_works_on_sta_and_mta_threads_and_rejects_blocked_paths() {
            let _apartment = Apartment::enter().unwrap();
            let root = TempDir::new("apartments");
            let policy = ShortcutPolicy::default();
            let exe = std::env::current_exe().unwrap();

            // STA thread verification.
            let sta_dir = root.0.join("sta");
            let sta_exe = exe.clone();
            std::thread::spawn(move || {
                // Pre-initialize STA on this thread so Apartment::enter exercises
                // the RPC_E_CHANGED_MODE -> RO_INIT_SINGLETHREADED fallback.
                let hr = unsafe { RoInitialize(0) };
                ck(hr, "STA init").unwrap();
                let _sta_guard = Apartment;
                let _apartment = Apartment::enter().unwrap();
                let shortcut = ensure_shortcut_in_dir(&sta_dir, &sta_exe, false, policy).unwrap();
                let info = verify_shortcut(&shortcut, policy).unwrap();
                assert_eq!(info.app_user_model_id.as_deref(), Some(ID));
                assert!(same_windows_path(&info.target, &sta_exe));
            })
            .join()
            .unwrap();

            // Scoped failure when the Programs folder path is blocked by a regular file.
            let blocked_dir = root.0.join("blocked-programs");
            std::fs::write(&blocked_dir, b"file-not-dir").unwrap();
            assert!(ensure_shortcut_in_dir(&blocked_dir, &exe, false, policy).is_err());

            // Scoped failure when the shortcut path itself is a directory.
            let bad_dir = root.0.join("dir-at-lnk");
            std::fs::create_dir_all(bad_dir.join(SHORTCUT_FILE_NAME)).unwrap();
            assert!(ensure_shortcut_in_dir(&bad_dir, &exe, false, policy).is_err());

            // Scoped failure when target executable does not exist.
            let missing_exe = root.0.join("nonexistent.exe");
            assert!(
                ensure_shortcut_in_dir(&root.0.join("ok"), &missing_exe, false, policy).is_err()
            );
        }
    }
}
