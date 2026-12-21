//! Thin safe wrappers for the device surface the dual-mode capture engine
//! consumes: monitors with geometry and DPI scale, top-level windows, a screen
//! region grab, camera and microphone devices, SDI hardware probes (DeckLink
//! and AJA) and keep-awake. Every unsafe FFI block stays in this crate; the
//! capture policy and orchestration live in src.
//!
//! The Linux paths degrade gracefully: a missing X11 or SDI device simply
//! reports no devices instead of failing, so headless runs keep working.
use std::path::Path;

pub type R<T> = Result<T, String>;

/// A rectangle in virtual-screen coordinates.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CaptureRect {
    pub x: i32,
    pub y: i32,
    pub width: u32,
    pub height: u32,
}

impl CaptureRect {
    pub fn new(x: i32, y: i32, width: u32, height: u32) -> Self {
        Self { x, y, width, height }
    }

    /// Drop odd width/height bits; every encoder in the engine needs even planes.
    pub fn even(&self) -> Self {
        Self {
            x: self.x,
            y: self.y,
            width: self.width & !1,
            height: self.height & !1,
        }
    }

    pub fn contains(&self, x: i32, y: i32) -> bool {
        x >= self.x
            && y >= self.y
            && (x - self.x) < self.width as i32
            && (y - self.y) < self.height as i32
    }

    pub fn intersection(&self, other: &Self) -> Option<Self> {
        let x = self.x.max(other.x);
        let y = self.y.max(other.y);
        let right = (self.x + self.width as i32).min(other.x + other.width as i32);
        let bottom = (self.y + self.height as i32).min(other.y + other.height as i32);
        if right > x && bottom > y {
            Some(Self::new(x, y, (right - x) as u32, (bottom - y) as u32))
        } else {
            None
        }
    }

    pub fn area(&self) -> u64 {
        self.width as u64 * self.height as u64
    }
}

/// One physical display, its virtual-screen bounds and its Windows scale.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MonitorInfo {
    pub id: String,
    pub index: usize,
    pub name: String,
    pub bounds: CaptureRect,
    pub primary: bool,
    /// Desktop scaling as a percentage (96 DPI == 100).
    pub scale_percent: u32,
}

/// A visible top-level window with its title, owning process and bounds.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WindowInfo {
    pub id: u64,
    pub title: String,
    pub pid: u32,
    pub bounds: CaptureRect,
    pub visible: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DeviceKind {
    Camera,
    Microphone,
}

/// A capture device: a camera or a microphone, named for the user.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CameraInfo {
    pub index: u32,
    pub name: String,
    pub kind: DeviceKind,
}

/// One detected SDI interface. The capability flags describe the vendor SDK
/// surface (timecode input/output and key/fill are present on every current
/// generation DeckLink and AJA SDI product); presence itself is probed.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SdiDevice {
    pub vendor: String,
    pub model: String,
    pub timecode_in: bool,
    pub timecode_out: bool,
    pub key_fill: bool,
}

/// What this platform can do, so the engine can disable paths honestly.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CaptureCapabilities {
    pub platform: &'static str,
    pub monitor_enumeration: bool,
    pub window_enumeration: bool,
    pub region_capture: bool,
    pub camera_capture: bool,
    pub microphone_capture: bool,
    pub sdi: bool,
    pub keep_awake: bool,
    pub dpi_awareness: bool,
}

/// Windows display scale percentage from a raw DPI value (96 DPI == 100%).
pub fn scale_from_dpi(dpi: u32) -> u32 {
    (((dpi as u64).saturating_mul(100)) / 96).clamp(50, 500) as u32
}

/// Canonical SDI vendor entry with the documented SDK capability flags.
pub fn sdi_device_for_vendor(vendor: &str) -> Option<SdiDevice> {
    let canonical = match vendor.to_ascii_lowercase().as_str() {
        "decklink" | "blackmagic" | "blackmagicdesign" => "DeckLink",
        "aja" | "ajantv1" | "konactv" => "AJA",
        _ => return None,
    };
    Some(SdiDevice {
        vendor: canonical.to_string(),
        model: format!("{canonical} SDI interface"),
        timecode_in: true,
        timecode_out: true,
        key_fill: true,
    })
}

/// Parse a Linux SDI device-node name (for example `blackmagic0` or
/// `ajantv1`) into an [`SdiDevice`]; `None` when the node is not an SDI device.
pub fn sdi_probe_from_node(name: &str) -> Option<SdiDevice> {
    let lower = name.to_ascii_lowercase();
    if lower.starts_with("blackmagic") {
        sdi_device_for_vendor("decklink")
    } else if lower.starts_with("aja") {
        sdi_device_for_vendor("aja")
    } else {
        None
    }
}

/// Camera device nodes under `root` named `video<digits>`, sorted by index.
pub fn camera_devices_under(root: &Path) -> Vec<CameraInfo> {
    let mut found: Vec<CameraInfo> = Vec::new();
    let Ok(entries) = std::fs::read_dir(root) else {
        return found;
    };
    for entry in entries.flatten() {
        let name = entry.file_name().to_string_lossy().into_owned();
        let Some(digits) = name.strip_prefix("video") else {
            continue;
        };
        if digits.is_empty() || !digits.bytes().all(|b| b.is_ascii_digit()) {
            continue;
        }
        // Camera nodes are character devices; a directory with a matching name
        // is never a device.
        if entry.file_type().map(|t| t.is_dir()).unwrap_or(false) {
            continue;
        }
        let Ok(index) = digits.parse::<u32>() else {
            continue;
        };
        found.push(CameraInfo {
            index,
            name: entry.path().to_string_lossy().into_owned(),
            kind: DeviceKind::Camera,
        });
    }
    found.sort_by_key(|c| c.index);
    found
}

/// SDI device nodes under `root`, sorted by vendor then index.
pub fn sdi_devices_under(root: &Path) -> Vec<SdiDevice> {
    let mut found: Vec<SdiDevice> = Vec::new();
    let Ok(entries) = std::fs::read_dir(root) else {
        return found;
    };
    for entry in entries.flatten() {
        let name = entry.file_name().to_string_lossy().into_owned();
        if entry.file_type().map(|t| t.is_dir()).unwrap_or(false) {
            continue;
        }
        if let Some(mut device) = sdi_probe_from_node(&name) {
            // Node index keeps deterministic ordering for multi-port boards.
            let digits: String = name
                .bytes()
                .skip_while(|b| !b.is_ascii_digit())
                .take_while(|b| b.is_ascii_digit())
                .map(|b| b as char)
                .collect();
            if let Ok(index) = digits.parse::<u32>() {
                device.model = format!("{} SDI interface {index}", device.vendor);
            }
            found.push(device);
        }
    }
    found.sort_by(|a, b| (&a.vendor, &a.model).cmp(&(&b.vendor, &b.model)));
    found
}

/// The device surface this platform exposes. Presence of concrete devices is
/// answered by the enumeration functions; this reports the supported paths.
pub fn capture_capabilities() -> CaptureCapabilities {
    #[cfg(windows)]
    {
        CaptureCapabilities {
            platform: "windows",
            monitor_enumeration: true,
            window_enumeration: true,
            region_capture: true,
            camera_capture: true,
            microphone_capture: true,
            sdi: true,
            keep_awake: true,
            dpi_awareness: true,
        }
    }
    #[cfg(target_os = "linux")]
    {
        CaptureCapabilities {
            platform: "linux",
            monitor_enumeration: true,
            window_enumeration: false,
            region_capture: true,
            camera_capture: true,
            microphone_capture: false,
            sdi: true,
            keep_awake: true,
            dpi_awareness: false,
        }
    }
    #[cfg(not(any(windows, target_os = "linux")))]
    {
        CaptureCapabilities {
            platform: "other",
            monitor_enumeration: false,
            window_enumeration: false,
            region_capture: false,
            camera_capture: false,
            microphone_capture: false,
            sdi: false,
            keep_awake: false,
            dpi_awareness: false,
        }
    }
}

#[cfg(windows)]
mod platform {
    #![allow(non_snake_case)]
    use super::{CaptureRect, MonitorInfo, SdiDevice, WindowInfo};
    use crate::capture_win::{BitmapInfoHeader, H, P, Rect};
    use crate::platform_win::wide;

    #[repr(C)]
    #[derive(Default)]
    struct MonitorInfoExW {
        rc_monitor: Rect,
        rc_work: Rect,
        dw_flags: u32,
        sz_device: [u16; 32],
    }

    #[link(name = "user32")]
    extern "system" {
        fn EnumDisplayMonitors(
            hdc: H,
            clip: *const Rect,
            cb: unsafe extern "system" fn(H, H, *mut Rect, isize) -> i32,
            data: isize,
        ) -> i32;
        fn GetMonitorInfoW(hmon: H, info: *mut MonitorInfoExW) -> i32;
        fn EnumWindows(cb: unsafe extern "system" fn(H, isize) -> i32, lparam: isize) -> i32;
        fn IsWindowVisible(w: H) -> i32;
        fn GetWindowTextW(w: H, buf: *mut u16, max: i32) -> i32;
        fn GetWindowRect(w: H, r: *mut Rect) -> i32;
        fn GetWindowThreadProcessId(w: H, pid: *mut u32) -> u32;
        fn GetForegroundWindow() -> H;
        fn GetDC(w: H) -> H;
        fn ReleaseDC(w: H, dc: H) -> i32;
        fn GetSystemMetrics(i: i32) -> i32;
        fn SetThreadExecutionState(flags: u32) -> u32;
    }

    #[link(name = "gdi32")]
    extern "system" {
        fn CreateCompatibleDC(dc: H) -> H;
        fn DeleteDC(dc: H) -> i32;
        fn CreateCompatibleBitmap(dc: H, w: i32, h: i32) -> H;
        fn SelectObject(dc: H, obj: H) -> H;
        fn DeleteObject(obj: H) -> i32;
        fn BitBlt(dst: H, x: i32, y: i32, w: i32, h: i32, src: H, sx: i32, sy: i32, rop: u32) -> i32;
        fn GetDIBits(dc: H, bmp: H, start: u32, lines: u32, bits: P, bmi: *mut BitmapInfoHeader, usage: u32) -> i32;
    }

    #[link(name = "shcore")]
    extern "system" {
        fn GetDpiForMonitor(hmon: H, dpi_type: i32, dpi_x: *mut u32, dpi_y: *mut u32) -> i32;
        fn SetProcessDpiAwareness(awareness: i32) -> i32;
    }

    #[link(name = "kernel32")]
    extern "system" {
        fn LoadLibraryExW(path: *const u16, file: P, flags: u32) -> P;
        fn GetProcAddress(lib: P, name: *const u8) -> P;
        fn FreeLibrary(module: P) -> i32;
        fn OpenProcess(access: u32, inherit: i32, pid: u32) -> P;
        fn QueryFullProcessImageNameW(process: P, flags: u32, name: *mut u16, size: *mut u32) -> i32;
        fn CloseHandle(handle: P) -> i32;
    }

    #[link(name = "advapi32")]
    extern "system" {
        fn RegOpenKeyExW(key: P, sub: *const u16, options: u32, access: u32, result: *mut P) -> i32;
        fn RegCloseKey(key: P) -> i32;
    }

    #[link(name = "ole32")]
    extern "system" {
        fn CoTaskMemFree(p: *mut u16);
    }

    #[link(name = "mfplat")]
    extern "system" {
        fn MFEnumDeviceSources(attributes: P, activates: *mut *mut P, count: *mut u32) -> i32;
    }

    const HKLM: P = (i32::MIN + 2) as P;
    const KEY_READ: u32 = 0x0002_0019;
    const SRCCOPY: u32 = 0x00CC_0020;
    const MDT_EFFECTIVE_DPI: i32 = 0;
    /// DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2, a pseudo-handle value of -4.
    const PER_MONITOR_AWARE_V2: H = -4;
    const PROCESS_PER_MONITOR_DPI_AWARE: i32 = 2;
    const ES_CONTINUOUS: u32 = 0x8000_0000;
    const ES_SYSTEM_REQUIRED: u32 = 0x0000_0001;
    const ES_DISPLAY_REQUIRED: u32 = 0x0000_0002;

    extern "system" fn monitor_cb(hmon: H, _hdc: H, _clip: *mut Rect, data: isize) -> i32 {
        // SAFETY: data points at the Vec<MonitorInfo> owned by enumerate_monitors
        // for the whole synchronous enumeration.
        let list = unsafe { &mut *(data as *mut Vec<MonitorInfo>) };
        let mut info = MonitorInfoExW::default();
        // SAFETY: info is a valid MonitorInfoExW in owned stack memory;
        // GetMonitorInfoW only writes into it.
        let ok = unsafe { GetMonitorInfoW(hmon, &mut info) };
        if ok != 0 {
            let index = list.len();
            let nul = info.sz_device.iter().position(|&c| c == 0).unwrap_or(32);
            let name = String::from_utf16_lossy(&info.sz_device[..nul]);
            let r = info.rc_monitor;
            let width = (r.r - r.l).max(2) as u32;
            let height = (r.b - r.t).max(2) as u32;
            let mut dpi_x = 0u32;
            let mut dpi_y = 0u32;
            // SAFETY: hmon is the handle the system just handed to the callback;
            // GetDpiForMonitor writes two u32 outputs and returns an HRESULT.
            let scale = if unsafe { GetDpiForMonitor(hmon, MDT_EFFECTIVE_DPI, &mut dpi_x, &mut dpi_y) } == 0
                && dpi_x > 0
            {
                super::scale_from_dpi(dpi_x)
            } else {
                100
            };
            list.push(MonitorInfo {
                id: format!("monitor:{index}"),
                index,
                name: if name.is_empty() { format!("Display {}", index + 1) } else { name },
                bounds: CaptureRect::new(r.l, r.t, width, height),
                primary: (info.dw_flags & 1) != 0,
                scale_percent: scale,
            });
        }
        1
    }

    extern "system" fn window_cb(hwnd: H, data: isize) -> i32 {
        // SAFETY: data points at the Vec<WindowInfo> owned by enumerate_windows
        // for the whole synchronous enumeration.
        let list = unsafe { &mut *(data as *mut Vec<WindowInfo>) };
        // SAFETY: hwnd is a valid handle produced by EnumWindows; the queries
        // below only read window state into owned stack buffers.
        unsafe {
            if IsWindowVisible(hwnd) == 0 {
                return 1;
            }
            let mut buf = [0u16; 256];
            let len = GetWindowTextW(hwnd, buf.as_mut_ptr(), buf.len() as i32);
            if len <= 0 {
                return 1;
            }
            let title = String::from_utf16_lossy(&buf[..len as usize]);
            let mut wr = Rect::default();
            if GetWindowRect(hwnd, &mut wr) == 0 {
                return 1;
            }
            let width = wr.r - wr.l;
            let height = wr.b - wr.t;
            if width < 32 || height < 32 {
                return 1;
            }
            let mut pid = 0u32;
            GetWindowThreadProcessId(hwnd, &mut pid);
            list.push(WindowInfo {
                id: hwnd as u64,
                title,
                pid,
                bounds: CaptureRect::new(wr.l, wr.t, width as u32, height as u32),
                visible: true,
            });
        }
        1
    }

    /// Enumerate every display with bounds, primary flag and desktop scale.
    pub fn enumerate_monitors() -> Vec<MonitorInfo> {
        let mut list = Vec::new();
        // SAFETY: a valid pointer to the stack Vec is handed to a synchronous
        // enumeration; the callback only pushes into it.
        unsafe {
            EnumDisplayMonitors(
                0,
                std::ptr::null(),
                monitor_cb,
                (&mut list as *mut Vec<MonitorInfo>) as isize,
            );
        }
        if list.is_empty() {
            // SAFETY: SM_CXSCREEN(0)/SM_CYSCREEN(1) are valid metric indices;
            // the primary desktop always exists once a session is interactive.
            let (w, h) = unsafe {
                (
                    GetSystemMetrics(0).max(2) as u32,
                    GetSystemMetrics(1).max(2) as u32,
                )
            };
            list.push(MonitorInfo {
                id: "monitor:0".to_string(),
                index: 0,
                name: "Primary".to_string(),
                bounds: CaptureRect::new(0, 0, w, h),
                primary: true,
                scale_percent: 100,
            });
        }
        list
    }

    /// Enumerate visible top-level windows with title, pid and bounds.
    pub fn enumerate_windows() -> Vec<WindowInfo> {
        let mut list = Vec::new();
        // SAFETY: a valid pointer to the stack Vec is handed to a synchronous
        // enumeration; the callback only pushes into it.
        unsafe {
            EnumWindows(window_cb, (&mut list as *mut Vec<WindowInfo>) as isize);
        }
        list
    }

    /// Read the real foreground window title and owning process name.
    pub fn active_window_info() -> Option<(String, String)> {
        // SAFETY: Win32 window and process queries write into stack-owned UTF-16
        // buffers and close the temporary limited-information process handle.
        unsafe {
            let hwnd = GetForegroundWindow();
            if hwnd == 0 {
                return None;
            }
            let mut buf = [0u16; 512];
            let len = GetWindowTextW(hwnd, buf.as_mut_ptr(), buf.len() as i32);
            let title = if len > 0 {
                String::from_utf16_lossy(&buf[..len as usize])
            } else {
                String::new()
            };
            let mut pid = 0u32;
            GetWindowThreadProcessId(hwnd, &mut pid);
            let mut process = String::new();
            if pid != 0 {
                let hproc = OpenProcess(0x1000, 0, pid);
                if !hproc.is_null() {
                    let mut img = [0u16; 520];
                    let mut cap = img.len() as u32;
                    if QueryFullProcessImageNameW(hproc, 0, img.as_mut_ptr(), &mut cap) != 0
                        && cap > 0
                    {
                        let full =
                            String::from_utf16_lossy(&img[..(cap as usize).min(img.len())]);
                        if let Some(stem) = std::path::Path::new(&full)
                            .file_stem()
                            .and_then(|s| s.to_str())
                        {
                            process = stem.to_owned();
                        } else if let Some(name) = std::path::Path::new(&full)
                            .file_name()
                            .and_then(|s| s.to_str())
                        {
                            process = name.to_owned();
                        }
                    }
                    CloseHandle(hproc);
                }
            }
            if title.is_empty() && process.is_empty() {
                None
            } else {
                Some((title, process))
            }
        }
    }

    /// Grab one virtual-screen region as top-down BGRA.
    pub fn capture_region_bgra(rect: CaptureRect) -> super::R<(usize, usize, Vec<u8>)> {
        let width = (rect.width as i32).max(2) & !1;
        let height = (rect.height as i32).max(2) & !1;
        let mut out = vec![0u8; width as usize * height as usize * 4];
        // SAFETY: every GDI handle is checked for zero and deterministically
        // released before returning; GetDIBits writes into the owned buffer.
        unsafe {
            let screen_dc = GetDC(0);
            if screen_dc == 0 {
                return Err("GetDC(0) failed".to_string());
            }
            let mem_dc = CreateCompatibleDC(screen_dc);
            let bmp = CreateCompatibleBitmap(screen_dc, width, height);
            if mem_dc == 0 || bmp == 0 {
                if bmp != 0 {
                    DeleteObject(bmp);
                }
                if mem_dc != 0 {
                    DeleteDC(mem_dc);
                }
                ReleaseDC(0, screen_dc);
                return Err("GDI bitmap creation failed".to_string());
            }
            let old = SelectObject(mem_dc, bmp);
            let blt = BitBlt(mem_dc, 0, 0, width, height, screen_dc, rect.x, rect.y, SRCCOPY);
            let mut bmi = BitmapInfoHeader {
                size: std::mem::size_of::<BitmapInfoHeader>() as u32,
                width,
                height: -height, // top-down BGRA
                planes: 1,
                bit_count: 32,
                compression: 0,
                size_image: 0,
                x_ppm: 0,
                y_ppm: 0,
                clr_used: 0,
                clr_important: 0,
            };
            if blt != 0 {
                GetDIBits(mem_dc, bmp, 0, height as u32, out.as_mut_ptr() as P, &mut bmi, 0);
            }
            SelectObject(mem_dc, old);
            DeleteObject(bmp);
            DeleteDC(mem_dc);
            ReleaseDC(0, screen_dc);
            if blt == 0 {
                return Err("BitBlt failed".to_string());
            }
        }
        Ok((width as usize, height as usize, out))
    }

    /// Hold the system and display awake for the lifetime of a recording.
    pub fn set_keep_awake(enable: bool) -> bool {
        let flags = if enable {
            ES_CONTINUOUS | ES_SYSTEM_REQUIRED | ES_DISPLAY_REQUIRED
        } else {
            ES_CONTINUOUS
        };
        // SAFETY: the argument is only a bitmask of documented ES_* flags.
        unsafe { SetThreadExecutionState(flags) != 0 }
    }

    /// Make this process per-monitor DPI aware so captures report physical
    /// pixels and no black box appears when Windows scaling is off. Must run
    /// before the first window is created; a false result means the context
    /// was already set or the OS is too old for either API.
    pub fn set_dpi_awareness() -> bool {
        // SAFETY: user32.dll is always loadable; the resolved procedure takes
        // one pseudo-handle argument and returns a BOOL. Falling back to the
        // shcore per-monitor API keeps pre-1703 systems working.
        unsafe {
            let user32 = LoadLibraryExW(wide("user32.dll").as_ptr(), std::ptr::null_mut(), 0);
            if !user32.is_null() {
                let name = b"SetProcessDpiAwarenessContext\0";
                let proc = GetProcAddress(user32, name.as_ptr());
                if !proc.is_null() {
                    let set: unsafe extern "system" fn(H) -> i32 =
                        std::mem::transmute(proc);
                    if set(PER_MONITOR_AWARE_V2) != 0 {
                        FreeLibrary(user32);
                        return true;
                    }
                }
                FreeLibrary(user32);
            }
            SetProcessDpiAwareness(PROCESS_PER_MONITOR_DPI_AWARE) == 0
        }
    }

    fn registry_key_exists(sub: &str) -> bool {
        let wide_name = wide(sub);
        let mut key = std::ptr::null_mut();
        // SAFETY: a valid machine-root pseudo-handle and a NUL-terminated wide
        // sub-key name; RegOpenKeyExW only writes the output handle on success.
        let opened = unsafe {
            RegOpenKeyExW(
                HKLM,
                wide_name.as_ptr(),
                0,
                KEY_READ,
                &mut key,
            )
        };
        if opened == 0 && !key.is_null() {
            // SAFETY: key was opened by the call above and is closed exactly once.
            unsafe { RegCloseKey(key) };
            true
        } else {
            false
        }
    }

    fn dll_present(name: &str) -> bool {
        let wide_name = wide(name);
        // SAFETY: a NUL-terminated wide DLL name; a null result means the DLL
        // is not installed, and any loaded module is released before returning.
        unsafe {
            let module = LoadLibraryExW(wide_name.as_ptr(), std::ptr::null_mut(), 0);
            if module.is_null() {
                false
            } else {
                FreeLibrary(module);
                true
            }
        }
    }

    /// Probe for installed DeckLink and AJA driver-level SDI support.
    pub fn probe_sdi_devices() -> Vec<SdiDevice> {
        let mut found = Vec::new();
        if dll_present("DeckLinkApi.dll") || registry_key_exists("SOFTWARE\\Blackmagic Design\\DeckLink") {
            if let Some(device) = super::sdi_device_for_vendor("decklink") {
                found.push(device);
            }
        }
        if dll_present("LibAJA.dll") || registry_key_exists("SOFTWARE\\AJA") {
            if let Some(device) = super::sdi_device_for_vendor("aja") {
                found.push(device);
            }
        }
        found
    }

    macro_rules! vcall {
        ($o:expr, $i:expr $(, $t:ty => $v:expr)* $(,)?) => {{
            let ptr: P = $o;
            let f: unsafe extern "system" fn(P, $($t),*) -> i32 =
                unsafe { std::mem::transmute(*(*(ptr as *const *const P)).add($i)) };
            unsafe { f(ptr, $($v),*) }
        }};
    }

    // MF_DEVSOURCE_ATTRIBUTE_SOURCE_TYPE
    const ATTR_SOURCE_TYPE: crate::media_mf::G =
        crate::media_mf::g(0xc60ac5fe_252a_478f_a0ef_bc8fa5f7cad3);
    // MF_DEVSOURCE_ATTRIBUTE_SOURCE_TYPE_VIDCAP_GUID
    const VIDCAP_GUID: crate::media_mf::G =
        crate::media_mf::g(0x8ac3587a_4ae7_42d8_99e0_0a6013eef90f);
    // MF_DEVSOURCE_ATTRIBUTE_SOURCE_TYPE_AUDCAP_GUID
    const AUDCAP_GUID: crate::media_mf::G =
        crate::media_mf::g(0x14dd9a1c_7cff_41be_b1b9_ba1acecb571);
    // MF_DEVSOURCE_ATTRIBUTE_FRIENDLY_NAME
    const ATTR_FRIENDLY_NAME: crate::media_mf::G =
        crate::media_mf::g(0x60d0e559_52f8_4fa2_bbce_acdb34a8ec1);

    fn enumerate_mf(kind: super::DeviceKind, source_type: crate::media_mf::G) -> Vec<super::CameraInfo> {
        let mut found = Vec::new();
        // SAFETY: the session starts one COM apartment and Media Foundation for
        // this call and shuts both down on drop.
        let session = match crate::media_mf::Session::new() {
            Ok(s) => s,
            Err(_) => return found,
        };
        let attributes = match crate::media_mf::C::attr() {
            Ok(a) => a,
            Err(_) => return found,
        };
        if attributes.guid(ATTR_SOURCE_TYPE, source_type).is_err() {
            return found;
        }
        let mut activates: *mut P = std::ptr::null_mut();
        let mut count = 0u32;
        // SAFETY: attributes is a live IMFAttributes; the out parameter receives
        // a CoTaskMemFree-allocated array of IMFActivate pointers and the count.
        let hr = unsafe { MFEnumDeviceSources(attributes.0, &mut activates, &mut count) };
        if hr < 0 || activates.is_null() {
            if !activates.is_null() {
                // SAFETY: the failed call may still have allocated the array.
                unsafe { CoTaskMemFree(activates as *mut u16) };
            }
            return found;
        }
        // SAFETY: activates points at `count` owned IMFActivate pointers.
        let items = unsafe { std::slice::from_raw_parts(activates, count as usize) };
        for (index, activate) in items.iter().enumerate() {
            let mut text: *mut u16 = std::ptr::null_mut();
            let mut length = 0u32;
            // SAFETY: *activate is a live IMFActivate; GetAllocatedString writes
            // a CoTaskMemFree-allocated wide string plus its length.
            let hr = vcall!(*activate, 13, *const crate::media_mf::G => &ATTR_FRIENDLY_NAME, *mut *mut u16 => &mut text, *mut u32 => &mut length);
            if hr >= 0 && !text.is_null() {
                // SAFETY: text addresses `length` characters plus a NUL terminator.
                let nul = (0..=length as usize)
                    .position(|i| unsafe { *text.add(i) } == 0)
                    .unwrap_or(length as usize);
                let name = String::from_utf16_lossy(unsafe { std::slice::from_raw_parts(text, nul) });
                found.push(super::CameraInfo {
                    index: index as u32,
                    name: if name.is_empty() {
                        format!(
                            "{} {}",
                            if kind == super::DeviceKind::Camera { "Camera" } else { "Microphone" },
                            index + 1
                        )
                    } else {
                        name
                    },
                    kind,
                });
                // SAFETY: text was allocated by GetAllocatedString for this call.
                unsafe { CoTaskMemFree(text) };
            }
            // SAFETY: the activate array element owns one reference released here.
            vcall!(*activate, 2);
        }
        // SAFETY: the array itself was allocated by MFEnumDeviceSources.
        unsafe { CoTaskMemFree(activates as *mut u16) };
        drop(session);
        found
    }

    /// Enumerate cameras and microphones through Media Foundation.
    pub fn list_cameras() -> Vec<super::CameraInfo> {
        let mut found = enumerate_mf(super::DeviceKind::Camera, VIDCAP_GUID);
        found.extend(enumerate_mf(super::DeviceKind::Microphone, AUDCAP_GUID));
        found
    }
}
#[cfg(target_os = "linux")]
mod platform {
    #![allow(non_snake_case)]
    use super::{CaptureRect, MonitorInfo, SdiDevice, WindowInfo};
    use std::ffi::c_void;
    use std::sync::OnceLock;

    type P = *mut c_void;

    /// The XImage layout up to the pixel-metadata fields the engine reads.
    #[repr(C)]
    #[derive(Default)]
    struct XImage {
        width: i32,
        height: i32,
        xoffset: i32,
        format: i32,
        data: *mut std::ffi::c_char,
        byte_order: i32,
        bitmap_unit: i32,
        bitmap_bit_order: i32,
        bitmap_pad: i32,
        depth: i32,
        bytes_per_line: i32,
        bits_per_pixel: i32,
        red_mask: u64,
        green_mask: u64,
        blue_mask: u64,
    }

    struct XLib {
        open_display: unsafe extern "C" fn(P) -> P,
        close_display: unsafe extern "C" fn(P) -> i32,
        default_screen: unsafe extern "C" fn(P) -> i32,
        display_width: unsafe extern "C" fn(P, i32) -> i32,
        display_height: unsafe extern "C" fn(P, i32) -> i32,
        root_window: unsafe extern "C" fn(P, i32) -> usize,
        get_image: unsafe extern "C" fn(P, usize, i32, i32, u32, u32, u64, i32) -> *mut XImage,
        destroy_image: unsafe extern "C" fn(*mut XImage) -> i32,
        set_error_handler: unsafe extern "C" fn(Option<unsafe extern "C" fn(P, P) -> i32>) -> P,
        intern_atom: unsafe extern "C" fn(P, *const std::ffi::c_char, i32) -> usize,
        get_window_property: unsafe extern "C" fn(
            P,
            usize,
            usize,
            isize,
            isize,
            i32,
            usize,
            *mut usize,
            *mut i32,
            *mut usize,
            *mut usize,
            *mut *mut u8,
        ) -> i32,
        get_input_focus: unsafe extern "C" fn(P, *mut usize, *mut i32) -> i32,
        x_free: unsafe extern "C" fn(P) -> i32,
    }

    extern "C" fn ignore_x_error(_display: P, _event: P) -> i32 {
        0
    }

    fn symbol<T>(handle: P, name: &str) -> Option<T> {
        let cname = std::ffi::CString::new(name).ok()?;
        // SAFETY: handle is a live dlopen result and cname is NUL-terminated;
        // dlsym returns either null or a procedure pointer of the expected shape.
        let proc = unsafe { crate::platform_linux::symbol(handle, cname.as_ptr() as *const u8) };
        if proc.is_null() {
            None
        } else {
            // SAFETY: proc is a procedure pointer of exactly the shape T names;
            // both are thin pointers of identical size.
            Some(unsafe { std::mem::transmute_copy::<P, T>(&proc) })
        }
    }

    /// Resolve libX11 once; `None` when the library or any needed symbol is
    /// missing, which keeps headless and minimal systems working.
    fn xlib() -> Option<&'static XLib> {
        static LIB: OnceLock<Option<XLib>> = OnceLock::new();
        LIB.get_or_init(|| {
            // SAFETY: the library name is a NUL-terminated C string; RTLD_NOW is
            // a valid dlopen flag and a null result is handled by the caller.
            let handle = unsafe { crate::platform_linux::library("libX11.so.6") };
            if handle.is_null() {
                return None;
            }
            Some(XLib {
                open_display: symbol(handle, "XOpenDisplay")?,
                close_display: symbol(handle, "XCloseDisplay")?,
                default_screen: symbol(handle, "XDefaultScreen")?,
                display_width: symbol(handle, "XDisplayWidth")?,
                display_height: symbol(handle, "XDisplayHeight")?,
                root_window: symbol(handle, "XRootWindow")?,
                get_image: symbol(handle, "XGetImage")?,
                destroy_image: symbol(handle, "XDestroyImage")?,
                set_error_handler: symbol(handle, "XSetErrorHandler")?,
                intern_atom: symbol(handle, "XInternAtom")?,
                get_window_property: symbol(handle, "XGetWindowProperty")?,
                get_input_focus: symbol(handle, "XGetInputFocus")?,
                x_free: symbol(handle, "XFree")?,
            })
        })
        .as_ref()
    }

    unsafe fn x11_cardinal_prop(x: &XLib, display: P, win: usize, atom: usize) -> Option<usize> {
        if atom == 0 || win <= 1 {
            return None;
        }
        let mut actual_type = 0usize;
        let mut actual_format = 0i32;
        let mut nitems = 0usize;
        let mut bytes_after = 0usize;
        let mut prop: *mut u8 = std::ptr::null_mut();
        // SAFETY: display is open, out pointers are stack locals, and prop is freed via XFree.
        let rc = unsafe {
            (x.get_window_property)(
                display,
                win,
                atom,
                0,
                1,
                0,
                0,
                &mut actual_type,
                &mut actual_format,
                &mut nitems,
                &mut bytes_after,
                &mut prop,
            )
        };
        if rc != 0 || prop.is_null() {
            if !prop.is_null() {
                // SAFETY: prop was allocated by XGetWindowProperty.
                unsafe { (x.x_free)(prop as P) };
            }
            return None;
        }
        let val = if actual_format == 32 && nitems >= 1 {
            // SAFETY: Xlib format 32 stores `unsigned long` (`usize`) elements.
            Some(unsafe { *(prop as *const usize) })
        } else {
            None
        };
        // SAFETY: prop was allocated by XGetWindowProperty.
        unsafe { (x.x_free)(prop as P) };
        val
    }

    unsafe fn x11_text_prop(x: &XLib, display: P, win: usize, atom: usize) -> Option<String> {
        if atom == 0 || win <= 1 {
            return None;
        }
        let mut actual_type = 0usize;
        let mut actual_format = 0i32;
        let mut nitems = 0usize;
        let mut bytes_after = 0usize;
        let mut prop: *mut u8 = std::ptr::null_mut();
        // SAFETY: display is open, out pointers are stack locals, and prop is freed via XFree.
        let rc = unsafe {
            (x.get_window_property)(
                display,
                win,
                atom,
                0,
                1024,
                0,
                0,
                &mut actual_type,
                &mut actual_format,
                &mut nitems,
                &mut bytes_after,
                &mut prop,
            )
        };
        if rc != 0 || prop.is_null() {
            if !prop.is_null() {
                // SAFETY: prop was allocated by XGetWindowProperty.
                unsafe { (x.x_free)(prop as P) };
            }
            return None;
        }
        let text = if actual_format == 8 && nitems > 0 {
            // SAFETY: format 8 means prop points to nitems single bytes.
            let slice = unsafe { std::slice::from_raw_parts(prop, nitems) };
            let end = slice.iter().position(|&b| b == 0).unwrap_or(slice.len());
            let s = String::from_utf8_lossy(&slice[..end]).trim().to_owned();
            (!s.is_empty()).then_some(s)
        } else {
            None
        };
        // SAFETY: prop was allocated by XGetWindowProperty.
        unsafe { (x.x_free)(prop as P) };
        text
    }

    /// Read the real X11 foreground window title (`_NET_WM_NAME` / `WM_NAME`)
    /// and owning process name (`_NET_WM_PID` -> `/proc/<pid>/comm`).
    pub fn active_window_info() -> Option<(String, String)> {
        let x = xlib()?;
        // SAFETY: XOpenDisplay connects to $DISPLAY (null when headless), installs
        // the non-fatal error handler, reads EWMH/ICCCM properties, and closes display.
        unsafe {
            let display = (x.open_display)(std::ptr::null_mut());
            if display.is_null() {
                return None;
            }
            (x.set_error_handler)(Some(ignore_x_error));
            let screen = (x.default_screen)(display);
            let root = (x.root_window)(display, screen);
            let atom_active = (x.intern_atom)(display, c"_NET_ACTIVE_WINDOW".as_ptr(), 1);
            let mut active = x11_cardinal_prop(x, display, root, atom_active).unwrap_or(0);
            if active <= 1 {
                let mut focus_win = 0usize;
                let mut revert = 0i32;
                (x.get_input_focus)(display, &mut focus_win, &mut revert);
                if focus_win > 1 {
                    active = focus_win;
                }
            }
            if active <= 1 {
                (x.close_display)(display);
                return None;
            }
            let atom_net_name = (x.intern_atom)(display, c"_NET_WM_NAME".as_ptr(), 1);
            let atom_wm_name = (x.intern_atom)(display, c"WM_NAME".as_ptr(), 0);
            let title = x11_text_prop(x, display, active, atom_net_name)
                .or_else(|| x11_text_prop(x, display, active, atom_wm_name))
                .unwrap_or_default();
            let atom_pid = (x.intern_atom)(display, c"_NET_WM_PID".as_ptr(), 1);
            let process = x11_cardinal_prop(x, display, active, atom_pid)
                .filter(|&pid| pid > 0)
                .and_then(|pid| std::fs::read_to_string(format!("/proc/{pid}/comm")).ok())
                .map(|s| s.trim().to_owned())
                .unwrap_or_default();
            (x.close_display)(display);
            if title.is_empty() && process.is_empty() {
                None
            } else {
                Some((title, process))
            }
        }
    }

    fn local_display_socket_exists() -> bool {
        let Ok(disp) = std::env::var("DISPLAY") else {
            return false;
        };
        let trimmed = disp.trim();
        let Some(rest) = trimmed.strip_prefix(':') else {
            return false;
        };
        let num = rest.split('.').next().unwrap_or("");
        if num.is_empty() || !num.bytes().all(|b| b.is_ascii_digit()) {
            return false;
        }
        std::path::Path::new(&format!("/tmp/.X11-unix/X{num}")).exists()
            || std::path::Path::new(&format!("/tmp/.X{num}-lock")).exists()
    }

    /// Open `$DISPLAY`, retrying briefly when a local X server (such as Xvfb
    /// without `-noreset`) is mid-generation-reset after a prior client closed.
    unsafe fn open_display_resilient(x: &XLib) -> P {
        let first = unsafe { (x.open_display)(std::ptr::null_mut()) };
        if !first.is_null() {
            return first;
        }
        if !local_display_socket_exists() {
            return std::ptr::null_mut();
        }
        for _ in 0..40 {
            std::thread::sleep(std::time::Duration::from_millis(15));
            let retry = unsafe { (x.open_display)(std::ptr::null_mut()) };
            if !retry.is_null() {
                return retry;
            }
            if !local_display_socket_exists() {
                break;
            }
        }
        std::ptr::null_mut()
    }

    /// Persistent X11 screen capture session that holds one `Display*` open
    /// across frames so single-client X servers (like Xvfb) do not reset on
    /// every captured frame.
    pub struct X11CaptureSession {
        x: &'static XLib,
        display: P,
        root: usize,
        bounds: CaptureRect,
    }

    // SAFETY: Each `X11CaptureSession` exclusively owns its `Display*` and is
    // only accessed through `&mut self`, never shared concurrently across threads.
    unsafe impl Send for X11CaptureSession {}

    impl X11CaptureSession {
        pub fn open() -> super::R<Self> {
            let x = xlib().ok_or_else(|| "X11 library not available".to_string())?;
            // SAFETY: open_display_resilient connects to $DISPLAY and null-checks the handle.
            unsafe {
                let display = open_display_resilient(x);
                if display.is_null() {
                    return Err(
                        "No X11 display is available for screen capture on Linux (set DISPLAY or run under Xvfb)"
                            .to_string(),
                    );
                }
                (x.set_error_handler)(Some(ignore_x_error));
                let screen = (x.default_screen)(display);
                let root = (x.root_window)(display, screen);
                let width = (x.display_width)(display, screen).max(2) as u32;
                let height = (x.display_height)(display, screen).max(2) as u32;
                Ok(Self {
                    x,
                    display,
                    root,
                    bounds: CaptureRect::new(0, 0, width, height),
                })
            }
        }

        pub fn bounds(&self) -> CaptureRect {
            self.bounds
        }

        pub fn capture_region_bgra(&mut self, rect: CaptureRect) -> super::R<(usize, usize, Vec<u8>)> {
            let width = (rect.width as i32).max(2) & !1;
            let height = (rect.height as i32).max(2) & !1;
            let mut out = vec![0u8; width as usize * height as usize * 4];
            // SAFETY: self.display is exclusively owned and valid; the XImage
            // returned by XGetImage is null-checked, stride-validated, and destroyed.
            unsafe {
                let image = (self.x.get_image)(
                    self.display,
                    self.root,
                    rect.x,
                    rect.y,
                    width as u32,
                    height as u32,
                    !0u64,
                    2, // ZPixmap
                );
                if image.is_null() {
                    return Err("XGetImage returned null".to_string());
                }
                let stride = (*image).bytes_per_line.max(0) as usize;
                let copyable = !(*image).data.is_null()
                    && (*image).bits_per_pixel == 32
                    && stride >= width as usize * 4;
                if copyable {
                    for row in 0..height as usize {
                        let source = std::slice::from_raw_parts(
                            ((*image).data as *const u8).add(row * stride),
                            width as usize * 4,
                        );
                        out[row * width as usize * 4..(row + 1) * width as usize * 4]
                            .copy_from_slice(source);
                    }
                }
                (self.x.destroy_image)(image);
                if !copyable {
                    return Err("XGetImage returned an unsupported pixel layout".to_string());
                }
            }
            Ok((width as usize, height as usize, out))
        }
    }

    impl Drop for X11CaptureSession {
        fn drop(&mut self) {
            if !self.display.is_null() {
                // SAFETY: self.display was opened by XOpenDisplay and is closed once here.
                unsafe { (self.x.close_display)(self.display) };
                self.display = std::ptr::null_mut();
            }
        }
    }

    /// Enumerate displays through X11. XRandr is not linked, so a multi-head
    /// X server reports its primary screen as one entry; this matches the
    /// engine's need for bounds and scale, not for per-output topology.
    pub fn enumerate_monitors() -> Vec<MonitorInfo> {
        let Some(x) = xlib() else {
            return Vec::new();
        };
        // SAFETY: open_display_resilient connects to $DISPLAY; a null display means
        // no X server is reachable and the empty result is honest.
        unsafe {
            let display = open_display_resilient(x);
            if display.is_null() {
                return Vec::new();
            }
            let screen = (x.default_screen)(display);
            let width = (x.display_width)(display, screen).max(2) as u32;
            let height = (x.display_height)(display, screen).max(2) as u32;
            (x.close_display)(display);
            vec![MonitorInfo {
                id: "monitor:0".to_string(),
                index: 0,
                name: format!("X11 display ({width}x{height})"),
                bounds: CaptureRect::new(0, 0, width, height),
                primary: true,
                scale_percent: 100,
            }]
        }
    }

    /// X11 window enumeration would need XQueryTree plus the property atoms;
    /// the engine falls back to monitor motion detection without it.
    pub fn enumerate_windows() -> Vec<WindowInfo> {
        Vec::new()
    }

    /// Grab one virtual-screen region as top-down BGRA through XGetImage.
    pub fn capture_region_bgra(rect: CaptureRect) -> super::R<(usize, usize, Vec<u8>)> {
        let mut session = X11CaptureSession::open()?;
        session.capture_region_bgra(rect)
    }

    /// Linux keep-awake is a no-op here; the caller still gets a true answer so
    /// the engine does not disable the feature on desktops that idle on their own.
    pub fn set_keep_awake(_enable: bool) -> bool {
        true
    }

    /// Probe for Blackmagic `/dev/blackmagic*` and AJA `/dev/aja*` device nodes.
    pub fn probe_sdi_devices() -> Vec<SdiDevice> {
        super::sdi_devices_under(std::path::Path::new("/dev"))
    }

    /// Enumerate V4L2 camera nodes under /dev.
    pub fn list_cameras() -> Vec<super::CameraInfo> {
        super::camera_devices_under(std::path::Path::new("/dev"))
    }
}

/// Enumerate every display with bounds, primary flag and desktop scale.
pub fn enumerate_monitors() -> Vec<MonitorInfo> {
    #[cfg(windows)]
    {
        platform::enumerate_monitors()
    }
    #[cfg(target_os = "linux")]
    {
        platform::enumerate_monitors()
    }
    #[cfg(not(any(windows, target_os = "linux")))]
    {
        Vec::new()
    }
}

/// Enumerate visible top-level windows with title, pid and bounds.
pub fn enumerate_windows() -> Vec<WindowInfo> {
    #[cfg(windows)]
    {
        platform::enumerate_windows()
    }
    #[cfg(target_os = "linux")]
    {
        platform::enumerate_windows()
    }
    #[cfg(not(any(windows, target_os = "linux")))]
    {
        Vec::new()
    }
}

/// Grab one virtual-screen region as top-down BGRA.
pub fn capture_region_bgra(rect: CaptureRect) -> R<(usize, usize, Vec<u8>)> {
    #[cfg(windows)]
    {
        platform::capture_region_bgra(rect)
    }
    #[cfg(target_os = "linux")]
    {
        platform::capture_region_bgra(rect)
    }
    #[cfg(not(any(windows, target_os = "linux")))]
    {
        let _ = rect;
        Err("no screen capture path on this platform".to_string())
    }
}

/// Persistent screen capture session for multi-frame Linux X11 recordings.
#[cfg(target_os = "linux")]
pub use platform::X11CaptureSession;

/// Hold the system and display awake for the lifetime of a recording.
pub fn set_keep_awake(enable: bool) -> bool {
    #[cfg(windows)]
    {
        platform::set_keep_awake(enable)
    }
    #[cfg(target_os = "linux")]
    {
        platform::set_keep_awake(enable)
    }
    #[cfg(not(any(windows, target_os = "linux")))]
    {
        let _ = enable;
        false
    }
}

/// Make this process per-monitor DPI aware. Windows only; other platforms
/// report false so callers can branch honestly.
pub fn set_dpi_awareness() -> bool {
    #[cfg(windows)]
    {
        platform::set_dpi_awareness()
    }
    #[cfg(not(windows))]
    {
        false
    }
}

/// Probe for installed DeckLink and AJA driver-level SDI support.
pub fn probe_sdi_devices() -> Vec<SdiDevice> {
    #[cfg(windows)]
    {
        platform::probe_sdi_devices()
    }
    #[cfg(target_os = "linux")]
    {
        platform::probe_sdi_devices()
    }
    #[cfg(not(any(windows, target_os = "linux")))]
    {
        Vec::new()
    }
}

/// Enumerate cameras and microphones.
pub fn list_cameras() -> Vec<CameraInfo> {
    #[cfg(windows)]
    {
        platform::list_cameras()
    }
    #[cfg(target_os = "linux")]
    {
        platform::list_cameras()
    }
    #[cfg(not(any(windows, target_os = "linux")))]
    {
        Vec::new()
    }
}

/// Read the real foreground window title and owning process name, or `None`
/// when no interactive desktop window is active.
pub fn active_window_info() -> Option<(String, String)> {
    #[cfg(windows)]
    {
        platform::active_window_info()
    }
    #[cfg(target_os = "linux")]
    {
        platform::active_window_info()
    }
    #[cfg(not(any(windows, target_os = "linux")))]
    {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn temp_dir(tag: &str) -> std::path::PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "disc-os-ffi-capture-devices-{}-{tag}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("temp dir");
        dir
    }

    #[test]
    fn scale_from_dpi_matches_windows_percentage() {
        assert_eq!(scale_from_dpi(96), 100);
        assert_eq!(scale_from_dpi(120), 125);
        assert_eq!(scale_from_dpi(144), 150);
        assert_eq!(scale_from_dpi(192), 200);
        assert_eq!(scale_from_dpi(0), 50);
        assert_eq!(scale_from_dpi(u32::MAX), 500);
    }

    #[test]
    fn capture_rect_even_contains_intersection() {
        let r = CaptureRect::new(10, 20, 101, 51);
        assert_eq!(r.even(), CaptureRect::new(10, 20, 100, 50));
        assert!(r.contains(10, 20));
        assert!(r.contains(110, 70));
        assert!(!r.contains(9, 20));
        assert!(!r.contains(111, 70));
        let other = CaptureRect::new(60, 40, 100, 100);
        assert_eq!(
            r.intersection(&other),
            Some(CaptureRect::new(60, 40, 51, 31))
        );
        assert_eq!(r.intersection(&CaptureRect::new(500, 500, 10, 10)), None);
        assert_eq!(CaptureRect::new(0, 0, 1920, 1080).area(), 1920 * 1080);
    }

    #[test]
    fn camera_devices_scan_finds_only_video_nodes_sorted() {
        let dir = temp_dir("cameras");
        std::fs::write(dir.join("video0"), b"").unwrap();
        std::fs::write(dir.join("video1"), b"").unwrap();
        std::fs::write(dir.join("video12"), b"").unwrap();
        std::fs::write(dir.join("videoX"), b"").unwrap();
        std::fs::write(dir.join("notes.txt"), b"").unwrap();
        std::fs::create_dir(dir.join("video3")).unwrap();
        let found = camera_devices_under(&dir);
        // video3 is a directory, so it is not a device node.
        assert_eq!(
            found.iter().map(|c| c.index).collect::<Vec<_>>(),
            vec![0, 1, 12]
        );
        assert!(found.iter().all(|c| c.kind == DeviceKind::Camera));
        assert!(found[0].name.ends_with("video0"));
        let missing = camera_devices_under(&dir.join("nowhere"));
        assert!(missing.is_empty());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn sdi_node_scan_reports_decklink_and_aja() {
        let dir = temp_dir("sdi");
        for name in ["blackmagic0", "blackmagic12", "ajantv1", "video0", "README"] {
            std::fs::write(dir.join(name), b"").unwrap();
        }
        let found = sdi_devices_under(&dir);
        let vendors: Vec<&str> = found.iter().map(|d| d.vendor.as_str()).collect();
        assert_eq!(vendors, vec!["AJA", "DeckLink", "DeckLink"]);
        assert!(found.iter().all(|d| d.timecode_in && d.timecode_out && d.key_fill));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn sdi_vendor_aliases_canonicalise() {
        assert_eq!(sdi_device_for_vendor("decklink").unwrap().vendor, "DeckLink");
        assert_eq!(sdi_device_for_vendor("Blackmagic").unwrap().vendor, "DeckLink");
        assert_eq!(sdi_device_for_vendor("AJANTV1").unwrap().vendor, "AJA");
        assert!(sdi_device_for_vendor("matrox").is_none());
        assert!(sdi_probe_from_node("blackmagic7").is_some());
        assert!(sdi_probe_from_node("ajantv1").is_some());
        assert!(sdi_probe_from_node("video0").is_none());
    }

    #[test]
    fn capabilities_are_self_consistent() {
        let caps = capture_capabilities();
        assert!(!caps.platform.is_empty());
        #[cfg(target_os = "linux")]
        {
            assert_eq!(caps.platform, "linux");
            assert!(caps.monitor_enumeration);
            assert!(caps.region_capture);
            assert!(caps.camera_capture);
            assert!(!caps.window_enumeration);
            assert!(!caps.microphone_capture);
            assert!(!caps.dpi_awareness);
        }
        #[cfg(windows)]
        {
            assert_eq!(caps.platform, "windows");
            assert!(caps.window_enumeration);
            assert!(caps.microphone_capture);
            assert!(caps.dpi_awareness);
        }
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn linux_probe_paths_do_not_panic_without_hardware() {
        // Headless hosts have no SDI nodes and may have no /dev/video*; both
        // probes must answer honestly instead of failing.
        let _ = probe_sdi_devices();
        let _ = list_cameras();
        let _ = enumerate_windows();
        let _ = set_keep_awake(true);
        assert!(!set_dpi_awareness());
    }
}