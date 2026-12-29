//! End-to-end tests for runtime-selectable window capture methods and cursor
//! capture on/off across core FFI, settings registry, CLI, and live RPC/MCP.

use disc_library::settings_registry::{Origin, SettingValue, SettingsRegistry};
use disc_os_ffi::capture_devices::{
    alpha_blend_argb_cursor_onto_bgra, dispatch_capture_with_fallbacks,
    validate_wgc_cursor_capability, WindowCaptureMethod,
};
use disc_os_ffi::wayland_pipewire::{
    portal_cursor_mode, PORTAL_CURSOR_MODE_EMBEDDED, PORTAL_CURSOR_MODE_HIDDEN,
};
use serde_json::{json, Value};
use std::{
    fs,
    io::{BufRead, BufReader, Read, Write},
    net::{TcpListener, TcpStream},
    path::{Path, PathBuf},
    process::{Child, Command, Stdio},
    time::{Duration, SystemTime},
};

fn scratch(name: &str) -> PathBuf {
    let root = std::env::temp_dir().join(format!(
        "disc-library-o5-{name}-{}-{}",
        std::process::id(),
        SystemTime::now()
            .duration_since(SystemTime::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    fs::create_dir_all(&root).unwrap();
    root
}

fn cli(data: &Path, args: &[&str]) -> std::process::Output {
    Command::new(env!("CARGO_BIN_EXE_disc-library"))
        .env("DISC_LIBRARY_DATA", data)
        .args(args)
        .output()
        .expect("disc-library binary spawns")
}

fn free_port() -> u16 {
    TcpListener::bind("127.0.0.1:0")
        .expect("bind loopback")
        .local_addr()
        .unwrap()
        .port()
}

struct McpServer {
    port: u16,
    key: String,
    child: Child,
}

impl McpServer {
    fn start(data: &Path) -> Self {
        let settings =
            "\n1080\nfalse\nfalse\ntrue\nfalse\n\n\nfalse\ntrue\nfalse\nfalse\ncpu\nfalse\n\n";
        fs::write(data.join("settings"), settings).unwrap();
        let port = free_port();
        let mut child = Command::new(env!("CARGO_BIN_EXE_disc-library"))
            .env("DISC_LIBRARY_DATA", data)
            .args(["--serve", &port.to_string()])
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .expect("spawn --serve");
        let mut stdout = BufReader::new(child.stdout.take().unwrap());
        let mut line = String::new();
        stdout.read_line(&mut line).unwrap();
        assert!(
            line.trim().starts_with("http://127.0.0.1:"),
            "unexpected server startup line: {line:?}"
        );
        let key = fs::read_to_string(data.join("server.key"))
            .unwrap()
            .trim()
            .to_owned();
        Self { port, key, child }
    }

    fn call_tool(&self, name: &str, arguments: Value) -> (u16, Value) {
        let body = json!({
            "jsonrpc": "2.0",
            "id": 1,
            "method": "tools/call",
            "params": {
                "name": name,
                "arguments": arguments
            }
        })
        .to_string();
        let mut stream = TcpStream::connect(("127.0.0.1", self.port)).unwrap();
        stream
            .set_read_timeout(Some(Duration::from_secs(60)))
            .unwrap();
        let req = format!(
            "POST /mcp HTTP/1.1\r\nHost: 127.0.0.1:{}\r\nAuthorization: Bearer {}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
            self.port,
            self.key,
            body.len(),
            body
        );
        stream.write_all(req.as_bytes()).unwrap();
        let mut raw = Vec::new();
        stream.read_to_end(&mut raw).unwrap();
        let text = String::from_utf8_lossy(&raw);
        let (head, payload) = text.split_once("\r\n\r\n").unwrap_or((&text, ""));
        let status = head
            .lines()
            .next()
            .and_then(|l| l.split_whitespace().nth(1))
            .and_then(|s| s.parse::<u16>().ok())
            .unwrap_or(0);
        let val: Value = serde_json::from_str(payload).unwrap_or(Value::Null);
        (status, val)
    }

    fn tool_json(&self, name: &str, arguments: Value) -> Result<Value, String> {
        let (status, resp) = self.call_tool(name, arguments);
        if status != 200 {
            return Err(format!("HTTP {status}: {resp}"));
        }
        if let Some(err) = resp.get("error") {
            return Err(format!("JSON-RPC error: {err}"));
        }
        let result = &resp["result"];
        let text = result["content"][0]["text"].as_str().unwrap_or("");
        if result["isError"].as_bool().unwrap_or(false) {
            return Err(text.to_owned());
        }
        serde_json::from_str(text).map_err(|e| format!("non-JSON tool output ({e}): {text}"))
    }
}

impl Drop for McpServer {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

#[test]
fn capture_method_enum_portal_cursor_mode_and_xfixes_blend_are_exact() {
    for method in WindowCaptureMethod::ALL {
        assert_eq!(WindowCaptureMethod::parse(method.as_str()).unwrap(), method);
        assert!(!method.label().is_empty());
    }
    assert_eq!(
        WindowCaptureMethod::parse("gdi").unwrap(),
        WindowCaptureMethod::BitBlt
    );
    assert_eq!(
        WindowCaptureMethod::parse("dxgi").unwrap(),
        WindowCaptureMethod::DxgiDwm
    );
    assert_eq!(
        WindowCaptureMethod::parse("wayland").unwrap(),
        WindowCaptureMethod::WaylandPipeWire
    );
    assert!(WindowCaptureMethod::parse("not_a_real_method").is_err());

    // Wayland portal ScreenCast cursor_mode values (1 = Hidden, 2 = Embedded).
    assert_eq!(portal_cursor_mode(true), PORTAL_CURSOR_MODE_EMBEDDED);
    assert_eq!(portal_cursor_mode(false), PORTAL_CURSOR_MODE_HIDDEN);

    // X11 XFixes premultiplied ARGB cursor alpha blending modifies exact target pixels.
    let (fw, fh) = (32usize, 32usize);
    let mut bgra = vec![0u8; fw * fh * 4];
    for px in bgra.chunks_exact_mut(4) {
        px.copy_from_slice(&[200, 50, 20, 255]); // solid blue
    }
    let baseline = bgra.clone();
    // 4x4 opaque white cursor at (10, 12).
    let cursor_argb = vec![0xFFFF_FFFFu32; 4 * 4];
    assert!(alpha_blend_argb_cursor_onto_bgra(
        &mut bgra,
        fw,
        fh,
        &cursor_argb,
        4,
        4,
        10,
        12,
    ));
    let mut changed = 0usize;
    for (a, b) in bgra.chunks_exact(4).zip(baseline.chunks_exact(4)) {
        if a != b {
            changed += 1;
        }
    }
    assert_eq!(changed, 16, "exactly the 4x4 cursor pixels must change");
    let center = (13 * fw + 11) * 4;
    assert_eq!(&bgra[center..center + 4], &[255, 255, 255, 255]);
    assert_eq!(&bgra[0..4], &[200, 50, 20, 255]);
}

#[test]
fn settings_registry_validates_audits_and_persists_method_and_cursor() {
    let mut reg = SettingsRegistry::new();
    assert!(
        reg.audit().is_empty(),
        "registry must remain audit-clean: {:?}",
        reg.audit()
    );
    assert_eq!(reg.get_text("capture.window_method").unwrap(), "auto");
    assert!(reg.get_bool("capture.capture_cursor").unwrap());

    for method in WindowCaptureMethod::ALL_NAMES {
        reg.set_user(
            "capture.window_method",
            SettingValue::Text((*method).to_owned()),
        )
        .unwrap();
        assert_eq!(reg.get_text("capture.window_method").unwrap(), *method);
    }
    assert!(reg
        .set_user(
            "capture.window_method",
            SettingValue::Text("invalid_backend".into())
        )
        .is_err());

    reg.set_user("capture.capture_cursor", SettingValue::Bool(false))
        .unwrap();
    assert!(!reg.get_bool("capture.capture_cursor").unwrap());
    reg.set_profile("capture.window_method", SettingValue::Text("bitblt".into()))
        .unwrap();
    reg.clear_layer(Origin::UserOverride, "capture.window_method");
    assert_eq!(reg.get_text("capture.window_method").unwrap(), "bitblt");
    assert!(reg.audit().is_empty());
}

#[test]
fn inapplicable_method_target_resolution_and_dispatch_metadata_are_truthful() {
    // PrintWindow is inapplicable to displays/regions and must report BitBlt + fallback.
    let (win_eff, win_reason) = WindowCaptureMethod::PrintWindow.resolve_for_target(true);
    assert_eq!(win_eff, WindowCaptureMethod::PrintWindow);
    assert_eq!(win_reason, None);

    let (disp_eff, disp_reason) = WindowCaptureMethod::PrintWindow.resolve_for_target(false);
    assert_eq!(disp_eff, WindowCaptureMethod::BitBlt);
    let disp_reason = disp_reason.expect("PrintWindow on display must produce fallback_reason");
    assert!(disp_reason.contains("print_window") && disp_reason.contains("bitblt"));

    // X11Composite is inapplicable to displays/regions and must report X11XImage + fallback.
    let (xwin_eff, xwin_reason) = WindowCaptureMethod::X11Composite.resolve_for_target(true);
    assert_eq!(xwin_eff, WindowCaptureMethod::X11Composite);
    assert_eq!(xwin_reason, None);

    let (xdisp_eff, xdisp_reason) = WindowCaptureMethod::X11Composite.resolve_for_target(false);
    assert_eq!(xdisp_eff, WindowCaptureMethod::X11XImage);
    let xdisp_reason = xdisp_reason.expect("X11Composite on display must produce fallback_reason");
    assert!(xdisp_reason.contains("x11_composite") && xdisp_reason.contains("x11_ximage"));

    // Dispatch on Windows display handle with PrintWindow must execute BitBlt (never PrintWindow)
    // and report BitBlt with a non-empty fallback_reason.
    let mut ran = Vec::new();
    let (_, used, reason) = dispatch_capture_with_fallbacks(
        WindowCaptureMethod::PrintWindow,
        false,
        &[
            WindowCaptureMethod::Wgc,
            WindowCaptureMethod::DxgiDwm,
            WindowCaptureMethod::BitBlt,
        ],
        |m| {
            ran.push(m);
            Ok(())
        },
    )
    .expect("PrintWindow on display dispatches via BitBlt fallback");
    assert_eq!(ran, vec![WindowCaptureMethod::BitBlt]);
    assert_eq!(used, WindowCaptureMethod::BitBlt);
    assert!(reason.as_deref().unwrap_or("").contains("print_window"));

    // Dispatch on Windows window handle when PrintWindow itself returns an error must NOT claim
    // PrintWindow; it must fall back and report the actual backend + fallback_reason.
    let mut win_ran = Vec::new();
    let (_, win_used, win_fb) = dispatch_capture_with_fallbacks(
        WindowCaptureMethod::PrintWindow,
        true,
        &[
            WindowCaptureMethod::Wgc,
            WindowCaptureMethod::DxgiDwm,
            WindowCaptureMethod::PrintWindow,
            WindowCaptureMethod::BitBlt,
        ],
        |m| {
            win_ran.push(m);
            match m {
                WindowCaptureMethod::PrintWindow => Err("PrintWindow returned 0".into()),
                WindowCaptureMethod::Wgc | WindowCaptureMethod::DxgiDwm => {
                    Err("unavailable in test".into())
                }
                WindowCaptureMethod::BitBlt => Ok(()),
                _ => Err("unsupported".into()),
            }
        },
    )
    .expect("failing PrintWindow on window falls back to BitBlt");
    assert_eq!(win_used, WindowCaptureMethod::BitBlt);
    assert!(win_ran.contains(&WindowCaptureMethod::PrintWindow));
    assert!(win_ran.contains(&WindowCaptureMethod::BitBlt));
    let win_fb = win_fb.expect("PrintWindow failure must report fallback_reason");
    assert!(win_fb.contains("print_window") && win_fb.contains("bitblt"));

    // Dispatch on Linux display region with X11Composite must execute X11XImage and report fallback.
    let mut linux_ran = Vec::new();
    let (_, linux_used, linux_fb) = dispatch_capture_with_fallbacks(
        WindowCaptureMethod::X11Composite,
        false,
        &[
            WindowCaptureMethod::WaylandPipeWire,
            WindowCaptureMethod::X11XImage,
        ],
        |m| {
            linux_ran.push(m);
            Ok(())
        },
    )
    .expect("X11Composite on display dispatches via X11XImage fallback");
    assert_eq!(linux_ran, vec![WindowCaptureMethod::X11XImage]);
    assert_eq!(linux_used, WindowCaptureMethod::X11XImage);
    assert!(linux_fb.as_deref().unwrap_or("").contains("x11_composite"));
}

#[test]
fn wgc_cursor_off_without_session2_refuses_wgc_and_falls_back_to_cursor_excluding_backend() {
    // Cursor-off without IGraphicsCaptureSession2 must be refused so WGC never leaks the pointer.
    let err = validate_wgc_cursor_capability(false, false)
        .expect_err("WGC must refuse cursor-off when IGraphicsCaptureSession2 is unavailable");
    assert!(err.contains("IGraphicsCaptureSession2"));

    // Cursor-off WITH IGraphicsCaptureSession2, and cursor-on in either case, are permitted.
    validate_wgc_cursor_capability(false, true).unwrap();
    validate_wgc_cursor_capability(true, false).unwrap();
    validate_wgc_cursor_capability(true, true).unwrap();

    // When WGC refuses cursor-off due to missing IGraphicsCaptureSession2, explicit WGC falls back
    // to a cursor-excluding backend and reports the truthful backend + fallback_reason.
    let mut attempted = Vec::new();
    let (cursor_in_frame, used, fallback_reason) = dispatch_capture_with_fallbacks(
        WindowCaptureMethod::Wgc,
        true,
        &[
            WindowCaptureMethod::Wgc,
            WindowCaptureMethod::DxgiDwm,
            WindowCaptureMethod::PrintWindow,
            WindowCaptureMethod::BitBlt,
        ],
        |m| {
            attempted.push(m);
            match m {
                WindowCaptureMethod::Wgc => {
                    validate_wgc_cursor_capability(false, false)?;
                    Ok(true)
                }
                WindowCaptureMethod::DxgiDwm => Err("DXGI unavailable".into()),
                WindowCaptureMethod::PrintWindow => Ok(false),
                WindowCaptureMethod::BitBlt => Ok(false),
                _ => Err("unsupported".into()),
            }
        },
    )
    .expect("WGC cursor-off refusal must fall back cleanly to PrintWindow");
    assert!(!cursor_in_frame, "fallback backend must exclude the cursor");
    assert_eq!(used, WindowCaptureMethod::PrintWindow);
    assert_eq!(
        attempted,
        vec![
            WindowCaptureMethod::Wgc,
            WindowCaptureMethod::DxgiDwm,
            WindowCaptureMethod::PrintWindow,
        ]
    );
    let fb = fallback_reason.expect("fallback from WGC must carry fallback_reason");
    assert!(
        fb.contains("wgc")
            && fb.contains("IGraphicsCaptureSession2")
            && fb.contains("print_window")
    );

    // Under Auto with cursor-off and missing IGraphicsCaptureSession2, WGC is skipped and the
    // cursor-excluding backend executes directly with no misleading WGC claim.
    let (auto_cursor, auto_used, auto_fb) = dispatch_capture_with_fallbacks(
        WindowCaptureMethod::Auto,
        false,
        &[
            WindowCaptureMethod::Wgc,
            WindowCaptureMethod::DxgiDwm,
            WindowCaptureMethod::BitBlt,
        ],
        |m| match m {
            WindowCaptureMethod::Wgc => {
                validate_wgc_cursor_capability(false, false)?;
                Ok(true)
            }
            WindowCaptureMethod::DxgiDwm => Err("DXGI unavailable".into()),
            WindowCaptureMethod::BitBlt => Ok(false),
            _ => Err("unsupported".into()),
        },
    )
    .expect("Auto cursor-off skips WGC without session2 and runs BitBlt");
    assert!(!auto_cursor);
    assert_eq!(auto_used, WindowCaptureMethod::BitBlt);
    assert_eq!(auto_fb, None);
}

#[cfg(windows)]
mod real_window_windows {
    use super::*;
    use disc_os_ffi::capture_devices::{
        capture_window_bgra_with_options, CaptureRect, WindowCaptureMethod, WindowCaptureOptions,
    };
    use disc_os_ffi::capture_win::WgcSession;
    use std::ffi::c_void;
    use std::ptr::{null, null_mut};

    type H = isize;
    type P = *mut c_void;

    #[repr(C)]
    struct WndClassW {
        style: u32,
        lpfn_wnd_proc: unsafe extern "system" fn(H, u32, usize, isize) -> isize,
        cb_cls_extra: i32,
        cb_wnd_extra: i32,
        h_instance: H,
        h_icon: H,
        h_cursor: H,
        hbr_background: H,
        lpsz_menu_name: *const u16,
        lpsz_class_name: *const u16,
    }

    #[repr(C)]
    #[derive(Default)]
    struct Point {
        x: i32,
        y: i32,
    }

    #[repr(C)]
    #[derive(Default)]
    struct Msg {
        hwnd: H,
        message: u32,
        w_param: usize,
        l_param: isize,
        time: u32,
        pt: Point,
        l_private: u32,
    }

    #[repr(C)]
    #[derive(Default)]
    struct Rect {
        left: i32,
        top: i32,
        right: i32,
        bottom: i32,
    }

    #[repr(C)]
    struct PaintStruct {
        hdc: H,
        f_erase: i32,
        rc_paint: Rect,
        f_restore: i32,
        f_inc_update: i32,
        rgb_reserved: [u8; 32],
    }

    #[link(name = "user32")]
    extern "system" {
        fn RegisterClassW(wc: *const WndClassW) -> u16;
        fn UnregisterClassW(name: *const u16, h_inst: H) -> i32;
        fn CreateWindowExW(
            ex_style: u32,
            class_name: *const u16,
            window_name: *const u16,
            style: u32,
            x: i32,
            y: i32,
            w: i32,
            h: i32,
            parent: H,
            menu: H,
            inst: H,
            param: P,
        ) -> H;
        fn DestroyWindow(hwnd: H) -> i32;
        fn ShowWindow(hwnd: H, cmd: i32) -> i32;
        fn UpdateWindow(hwnd: H) -> i32;
        fn InvalidateRect(hwnd: H, rect: *const Rect, erase: i32) -> i32;
        fn SetWindowPos(
            hwnd: H,
            insert_after: H,
            x: i32,
            y: i32,
            cx: i32,
            cy: i32,
            flags: u32,
        ) -> i32;
        fn GetWindowRect(hwnd: H, r: *mut Rect) -> i32;
        fn DefWindowProcW(hwnd: H, msg: u32, w: usize, l: isize) -> isize;
        fn PeekMessageW(msg: *mut Msg, hwnd: H, min: u32, max: u32, remove: u32) -> i32;
        fn TranslateMessage(msg: *const Msg) -> i32;
        fn DispatchMessageW(msg: *const Msg) -> isize;
        fn BeginPaint(hwnd: H, ps: *mut PaintStruct) -> H;
        fn EndPaint(hwnd: H, ps: *const PaintStruct) -> i32;
        fn FillRect(hdc: H, lprc: *const Rect, hbr: H) -> i32;
        fn LoadCursorW(inst: H, name: usize) -> H;
        fn SetCursor(hcursor: H) -> H;
        fn ShowCursor(show: i32) -> i32;
        fn mouse_event(flags: u32, dx: u32, dy: u32, data: u32, extra: usize);
        fn SetCursorPos(x: i32, y: i32) -> i32;
        fn GetCursorPos(pt: *mut Point) -> i32;
    }

    #[link(name = "gdi32")]
    extern "system" {
        fn CreateSolidBrush(color: u32) -> H;
        fn DeleteObject(obj: H) -> i32;
    }

    #[link(name = "kernel32")]
    extern "system" {
        fn GetModuleHandleW(name: *const u16) -> H;
    }

    const WM_PAINT: u32 = 0x000F;
    const WS_OVERLAPPEDWINDOW: u32 = 0x00CF_0000;
    const WS_VISIBLE: u32 = 0x1000_0000;
    const WS_EX_TOPMOST: u32 = 0x0000_0008;
    const SW_SHOW: i32 = 5;
    const HWND_TOPMOST: H = -1;
    const SWP_NOMOVE: u32 = 0x0002;
    const SWP_NOSIZE: u32 = 0x0001;
    const SWP_SHOWWINDOW: u32 = 0x0040;
    const IDC_ARROW: usize = 32512;
    // Solid royal blue (COLORREF = 0x00BBGGRR: B=220, G=60, R=20)
    const FILL_COLORREF: u32 = (220 << 16) | (60 << 8) | 20;

    unsafe extern "system" fn test_wnd_proc(
        hwnd: H,
        msg: u32,
        w_param: usize,
        l_param: isize,
    ) -> isize {
        if msg == WM_PAINT {
            let mut ps: PaintStruct = std::mem::zeroed();
            let hdc = BeginPaint(hwnd, &mut ps);
            let brush = CreateSolidBrush(FILL_COLORREF);
            FillRect(hdc, &ps.rc_paint, brush);
            DeleteObject(brush);
            EndPaint(hwnd, &ps);
            return 0;
        }
        DefWindowProcW(hwnd, msg, w_param, l_param)
    }

    fn wide(s: &str) -> Vec<u16> {
        s.encode_utf16().chain(std::iter::once(0)).collect()
    }

    static REAL_WINDOW_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

    struct RealTestWindow {
        _lock: std::sync::MutexGuard<'static, ()>,
        hwnd: H,
        class_name: Vec<u16>,
        h_inst: H,
        brush: H,
        orig_cursor: Point,
        bounds: CaptureRect,
    }

    impl RealTestWindow {
        fn create(tag: &str) -> Self {
            let lock = REAL_WINDOW_LOCK
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            let _ = disc_os_ffi::capture_devices::set_dpi_awareness();
            unsafe {
                let mut orig_cursor = Point::default();
                let have_cursor = GetCursorPos(&mut orig_cursor) != 0;

                let (win_w, win_h) = (420i32, 320i32);
                let (mut wx, mut wy) = if have_cursor {
                    (orig_cursor.x - win_w / 2, orig_cursor.y - win_h / 2)
                } else {
                    (120, 120)
                };
                if let Some(mon) = disc_os_ffi::capture_devices::enumerate_monitors()
                    .into_iter()
                    .find(|m| !have_cursor || m.bounds.contains(orig_cursor.x, orig_cursor.y))
                {
                    let min_x = mon.bounds.x;
                    let min_y = mon.bounds.y;
                    let max_x = (mon.bounds.x + mon.bounds.width as i32 - win_w).max(min_x);
                    let max_y = (mon.bounds.y + mon.bounds.height as i32 - win_h).max(min_y);
                    wx = wx.clamp(min_x, max_x);
                    wy = wy.clamp(min_y, max_y);
                }

                let h_inst = GetModuleHandleW(null());
                let class_name = wide(&format!(
                    "DiscLibraryO5TestWnd_{}_{tag}",
                    std::process::id()
                ));
                let title = wide(&format!("Disc Library O5 Test {tag}"));
                let brush = CreateSolidBrush(FILL_COLORREF);
                let cursor = LoadCursorW(0, IDC_ARROW);
                let wc = WndClassW {
                    style: 0x0003,
                    lpfn_wnd_proc: test_wnd_proc,
                    cb_cls_extra: 0,
                    cb_wnd_extra: 0,
                    h_instance: h_inst,
                    h_icon: 0,
                    h_cursor: cursor,
                    hbr_background: brush,
                    lpsz_menu_name: null(),
                    lpsz_class_name: class_name.as_ptr(),
                };
                let atom = RegisterClassW(&wc);
                assert!(atom != 0, "RegisterClassW failed");
                let hwnd = CreateWindowExW(
                    WS_EX_TOPMOST,
                    class_name.as_ptr(),
                    title.as_ptr(),
                    WS_OVERLAPPEDWINDOW | WS_VISIBLE,
                    wx,
                    wy,
                    win_w,
                    win_h,
                    0,
                    0,
                    h_inst,
                    null_mut(),
                );
                assert!(hwnd != 0, "CreateWindowExW failed");
                ShowWindow(hwnd, SW_SHOW);
                SetWindowPos(
                    hwnd,
                    HWND_TOPMOST,
                    0,
                    0,
                    0,
                    0,
                    SWP_NOMOVE | SWP_NOSIZE | SWP_SHOWWINDOW,
                );
                UpdateWindow(hwnd);
                let mut wnd = Self {
                    _lock: lock,
                    hwnd,
                    class_name,
                    h_inst,
                    brush,
                    orig_cursor,
                    bounds: CaptureRect::default(),
                };
                wnd.pump(120);
                let mut r = Rect::default();
                assert!(GetWindowRect(hwnd, &mut r) != 0);
                wnd.bounds = CaptureRect::new(
                    r.left,
                    r.top,
                    (r.right - r.left).max(2) as u32,
                    (r.bottom - r.top).max(2) as u32,
                );
                wnd
            }
        }

        fn pump(&self, duration_ms: u64) {
            let deadline = std::time::Instant::now() + Duration::from_millis(duration_ms);
            unsafe {
                let mut msg = Msg::default();
                while std::time::Instant::now() < deadline {
                    while PeekMessageW(&mut msg, 0, 0, 0, 1) != 0 {
                        TranslateMessage(&msg);
                        DispatchMessageW(&msg);
                    }
                    std::thread::sleep(Duration::from_millis(5));
                }
            }
        }

        fn place_cursor_inside_center(&self) {
            let cx = self.bounds.x + (self.bounds.width as i32) / 2;
            let cy = self.bounds.y + (self.bounds.height as i32) / 2;
            unsafe {
                let arrow = LoadCursorW(0, IDC_ARROW);
                let _ = SetCursor(arrow);
                while ShowCursor(1) < 0 {}
                let _ = SetCursorPos(cx - 1, cy - 1);
                // Emit a real 1px relative mouse move so Windows un-hides any
                // vanished cursor (e.g. SPI_GETMOUSEVANISH) and DWM composites it.
                mouse_event(0x0001, 1, 1, 0, 0);
                let _ = SetCursorPos(cx, cy);
                let _ = InvalidateRect(self.hwnd, null(), 1);
                let _ = UpdateWindow(self.hwnd);
            }
            self.pump(80);
        }
    }

    impl Drop for RealTestWindow {
        fn drop(&mut self) {
            unsafe {
                let _ = SetCursorPos(self.orig_cursor.x, self.orig_cursor.y);
                let _ = DestroyWindow(self.hwnd);
                let _ = UnregisterClassW(self.class_name.as_ptr(), self.h_inst);
                let _ = DeleteObject(self.brush);
            }
        }
    }

    fn count_differing_pixels(a: &[u8], b: &[u8], threshold: i32) -> usize {
        a.chunks_exact(4)
            .zip(b.chunks_exact(4))
            .filter(|(pa, pb)| {
                (i32::from(pa[0]) - i32::from(pb[0])).abs() > threshold
                    || (i32::from(pa[1]) - i32::from(pb[1])).abs() > threshold
                    || (i32::from(pa[2]) - i32::from(pb[2])).abs() > threshold
            })
            .count()
    }

    fn count_blue_pixels(bgra: &[u8]) -> usize {
        bgra.chunks_exact(4)
            .filter(|p| p[0] > 170 && p[1] < 110 && p[2] < 80)
            .count()
    }

    #[test]
    fn real_window_honors_every_capture_method_and_cursor_on_off() {
        let wnd = RealTestWindow::create("methods");
        wnd.place_cursor_inside_center();
        let win_id = wnd.hwnd as u64;

        // Verify WGC, BitBlt, and PrintWindow each run natively on this real window
        // AND toggling capture_cursor on vs off visibly changes the captured pixels!
        let required_methods = if WgcSession::is_supported() {
            vec![
                WindowCaptureMethod::Wgc,
                WindowCaptureMethod::BitBlt,
                WindowCaptureMethod::PrintWindow,
            ]
        } else {
            vec![
                WindowCaptureMethod::BitBlt,
                WindowCaptureMethod::PrintWindow,
            ]
        };

        for method in required_methods {
            wnd.place_cursor_inside_center();
            let with_cursor = capture_window_bgra_with_options(
                win_id,
                None,
                WindowCaptureOptions {
                    method,
                    capture_cursor: true,
                },
            )
            .unwrap_or_else(|e| panic!("method {:?} (cursor=on) failed: {e}", method));
            assert_eq!(
                with_cursor.method_used, method,
                "requested {:?} must execute directly without fallback (fallback={:?})",
                method, with_cursor.fallback_reason
            );
            assert_eq!(with_cursor.fallback_reason, None);
            assert!(
                count_blue_pixels(&with_cursor.bgra) > 10_000,
                "method {:?} must capture the real royal-blue test window content",
                method
            );

            wnd.place_cursor_inside_center();
            let without_cursor = capture_window_bgra_with_options(
                win_id,
                None,
                WindowCaptureOptions {
                    method,
                    capture_cursor: false,
                },
            )
            .unwrap_or_else(|e| panic!("method {:?} (cursor=off) failed: {e}", method));
            assert_eq!(without_cursor.method_used, method);
            assert_eq!(without_cursor.fallback_reason, None);
            assert_eq!(
                (with_cursor.width, with_cursor.height),
                (without_cursor.width, without_cursor.height)
            );

            let diff = count_differing_pixels(&with_cursor.bgra, &without_cursor.bgra, 25);
            assert!(
                diff >= 20,
                "method {:?}: enabling vs disabling cursor must visibly change pixels (only {diff} pixels differed)",
                method
            );
        }

        // Verify DXGI/DWM path runs (or reports truthful fallback if Session 0 / RDP blocks duplication)
        // and when DXGI/DWM succeeds directly, cursor on vs off visibly changes pixels.
        wnd.place_cursor_inside_center();
        let dxgi_on = capture_window_bgra_with_options(
            win_id,
            None,
            WindowCaptureOptions {
                method: WindowCaptureMethod::DxgiDwm,
                capture_cursor: true,
            },
        )
        .expect("dxgi_dwm capture with fallback must succeed");
        let dxgi_off = capture_window_bgra_with_options(
            win_id,
            None,
            WindowCaptureOptions {
                method: WindowCaptureMethod::DxgiDwm,
                capture_cursor: false,
            },
        )
        .expect("dxgi_dwm capture (cursor=off) must succeed");
        let dxgi_diff = count_differing_pixels(&dxgi_on.bgra, &dxgi_off.bgra, 25);
        assert!(
            dxgi_diff >= 20,
            "dxgi_dwm (used {:?}, fallback={:?}): cursor on vs off must change pixels (diff={dxgi_diff})",
            dxgi_on.method_used,
            dxgi_on.fallback_reason
        );

        // Verify Automatic default chooses WGC when supported (no fallback reason)
        // and requesting a non-Windows method falls back cleanly with a truthful reason.
        let auto_frame = capture_window_bgra_with_options(
            win_id,
            None,
            WindowCaptureOptions {
                method: WindowCaptureMethod::Auto,
                capture_cursor: true,
            },
        )
        .expect("auto capture succeeds");
        assert_eq!(auto_frame.fallback_reason, None);
        if WgcSession::is_supported() {
            assert_eq!(auto_frame.method_used, WindowCaptureMethod::Wgc);
        }
        let fallback_frame = capture_window_bgra_with_options(
            win_id,
            None,
            WindowCaptureOptions {
                method: WindowCaptureMethod::WaylandPipeWire,
                capture_cursor: false,
            },
        )
        .expect("non-native method falls back cleanly on Windows");
        assert!(
            fallback_frame.fallback_reason.is_some(),
            "fallback from WaylandPipeWire on Windows must record fallback_reason"
        );
        assert!(fallback_frame.method_used.is_supported_on_platform());
    }

    #[test]
    fn cli_and_mcp_capture_real_window_with_method_choice_and_cursor_pixel_diff() {
        let data = scratch("cli-mcp");
        let wnd = RealTestWindow::create("climcp");
        wnd.place_cursor_inside_center();
        let win_spec = format!("window:{}", wnd.hwnd as u64);

        // 1. CLI settings persistence & validation
        let set_out = cli(
            &data,
            &[
                "--capture-window-method",
                "print_window",
                "--capture-cursor",
                "false",
            ],
        );
        assert!(
            set_out.status.success(),
            "CLI set failed: {}",
            String::from_utf8_lossy(&set_out.stderr)
        );
        let get_out = cli(&data, &["--capture-settings", "--json"]);
        assert!(get_out.status.success());
        let saved: Value =
            serde_json::from_slice(&get_out.stdout).expect("valid capture-settings JSON");
        assert_eq!(saved["window_method"], "print_window");
        assert_eq!(saved["capture_cursor"], false);
        assert!(saved["available_window_methods"]
            .as_array()
            .unwrap()
            .iter()
            .any(|v| v == "wgc"));

        // Invalid CLI values are refused without mutating studio.json.
        let bad_method = cli(&data, &["--capture-window-method", "bogus_method"]);
        assert!(!bad_method.status.success());
        let bad_cursor = cli(&data, &["--capture-cursor", "maybe"]);
        assert!(!bad_cursor.status.success());
        let after_bad: Value =
            serde_json::from_slice(&cli(&data, &["--capture-settings"]).stdout).unwrap();
        assert_eq!(after_bad["window_method"], "print_window");
        assert_eq!(after_bad["capture_cursor"], false);

        // 2. CLI real-window capture with BMP output (lossless, easy pixel verify):
        //    cursor=on vs cursor=off on bitblt and wgc (if supported).
        let bmp_on = data.join("cli_bitblt_on.bmp");
        let bmp_off = data.join("cli_bitblt_off.bmp");
        wnd.place_cursor_inside_center();
        let cap_on = cli(
            &data,
            &[
                "--capture-display",
                &win_spec,
                "--out",
                bmp_on.to_str().unwrap(),
                "--window-method",
                "bitblt",
                "--capture-cursor",
                "true",
                "--json",
            ],
        );
        assert!(
            cap_on.status.success(),
            "CLI capture on failed: {}",
            String::from_utf8_lossy(&cap_on.stderr)
        );
        let cap_on_json: Value = serde_json::from_slice(&cap_on.stdout).unwrap();
        assert_eq!(cap_on_json["method_used"], "bitblt");
        assert_eq!(cap_on_json["capture_cursor"], true);

        wnd.place_cursor_inside_center();
        let cap_off = cli(
            &data,
            &[
                "--capture-display",
                &win_spec,
                "--out",
                bmp_off.to_str().unwrap(),
                "--window-method",
                "bitblt",
                "--capture-cursor",
                "false",
                "--json",
            ],
        );
        assert!(
            cap_off.status.success(),
            "CLI capture off failed: {}",
            String::from_utf8_lossy(&cap_off.stderr)
        );
        let cap_off_json: Value = serde_json::from_slice(&cap_off.stdout).unwrap();
        assert_eq!(cap_off_json["method_used"], "bitblt");
        assert_eq!(cap_off_json["capture_cursor"], false);

        let bytes_on = fs::read(&bmp_on).unwrap();
        let bytes_off = fs::read(&bmp_off).unwrap();
        assert_eq!(&bytes_on[..2], b"BM");
        assert_eq!(bytes_on.len(), bytes_off.len());
        let diff_bytes = bytes_on[54..]
            .iter()
            .zip(bytes_off[54..].iter())
            .filter(|(a, b)| (i32::from(**a) - i32::from(**b)).abs() > 25)
            .count();
        assert!(
            diff_bytes >= 60,
            "CLI BMP captures with cursor on vs off must differ visibly (diff_bytes={diff_bytes})"
        );

        // 3. Live MCP/RPC server end-to-end: settings_set, capture_settings,
        //    capture_select_source, capture_display (WGC if supported, else print_window),
        //    and scoped-failure isolation.
        let server = McpServer::start(&data);
        let chosen_rpc_method = if WgcSession::is_supported() {
            "wgc"
        } else {
            "print_window"
        };
        let sel_resp = server
            .tool_json(
                "capture_select_source",
                json!({
                    "source": win_spec,
                    "window_method": chosen_rpc_method,
                    "capture_cursor": true
                }),
            )
            .expect("capture_select_source succeeds");
        assert_eq!(sel_resp["window_method"], chosen_rpc_method);
        assert_eq!(sel_resp["capture_cursor"], true);

        // Scoped failure: invalid window_method fails locally without breaking subsequent calls.
        assert!(server
            .tool_json(
                "settings_set",
                json!({"key": "capture.window_method", "value": "invalid_xyz"})
            )
            .is_err());
        let still_ok = server
            .tool_json("capture_settings", json!({}))
            .expect("server stays healthy after scoped failure");
        assert_eq!(still_ok["window_method"], chosen_rpc_method);
        assert_eq!(still_ok["capture_cursor"], true);

        let rpc_on = data.join("rpc_on.bmp");
        let rpc_off = data.join("rpc_off.bmp");
        wnd.place_cursor_inside_center();
        let r_on = server
            .tool_json(
                "capture_display",
                json!({
                    "out": rpc_on.to_str().unwrap(),
                    "source": win_spec,
                    "window_method": chosen_rpc_method,
                    "capture_cursor": true
                }),
            )
            .expect("RPC capture_display (cursor=true) succeeds");
        assert_eq!(r_on["method_used"], chosen_rpc_method);
        assert_eq!(r_on["capture_cursor"], true);

        wnd.place_cursor_inside_center();
        let r_off = server
            .tool_json(
                "capture_display",
                json!({
                    "out": rpc_off.to_str().unwrap(),
                    "source": win_spec,
                    "window_method": chosen_rpc_method,
                    "capture_cursor": false
                }),
            )
            .expect("RPC capture_display (cursor=false) succeeds");
        assert_eq!(r_off["method_used"], chosen_rpc_method);
        assert_eq!(r_off["capture_cursor"], false);

        let rb_on = fs::read(&rpc_on).unwrap();
        let rb_off = fs::read(&rpc_off).unwrap();
        assert_eq!(&rb_on[..2], b"BM");
        assert_eq!(rb_on.len(), rb_off.len());
        let rpc_diff_bytes = rb_on[54..]
            .iter()
            .zip(rb_off[54..].iter())
            .filter(|(a, b)| (i32::from(**a) - i32::from(**b)).abs() > 25)
            .count();
        assert!(
            rpc_diff_bytes >= 60,
            "RPC BMP captures ({chosen_rpc_method}) with cursor on vs off must differ visibly (diff={rpc_diff_bytes})"
        );

        drop(server);
        let _ = fs::remove_dir_all(&data);
    }

    #[test]
    fn display_and_region_print_window_report_bitblt_fallback_in_ffi_cli_and_mcp() {
        use disc_os_ffi::capture_devices::capture_region_bgra_with_options;
        use disc_os_ffi::capture_win::capture_window_bgra_with_options as win_capture_raw;

        let data = scratch("disp-region-fb");
        let wnd = RealTestWindow::create("dispfb");
        wnd.place_cursor_inside_center();

        // 1. Direct FFI display handle (hwnd = 0) with PrintWindow must execute BitBlt
        //    and report method_used = BitBlt + fallback_reason (never PrintWindow).
        let mut disp_buf = vec![0u8; 64 * 64 * 4];
        let (disp_used, disp_fb) = win_capture_raw(
            0,
            64,
            64,
            &mut disp_buf,
            WindowCaptureOptions {
                method: WindowCaptureMethod::PrintWindow,
                capture_cursor: false,
            },
        )
        .expect("PrintWindow on display handle must fall back to BitBlt");
        assert_eq!(disp_used, WindowCaptureMethod::BitBlt);
        let disp_fb = disp_fb.expect("PrintWindow on display handle must report fallback_reason");
        assert!(
            disp_fb.contains("print_window") && disp_fb.contains("bitblt"),
            "unexpected display fallback_reason: {disp_fb}"
        );

        // 2. Direct FFI region capture over the real test window with PrintWindow must
        //    report BitBlt + fallback_reason AND visibly toggle cursor on vs off.
        let region_rect = wnd.bounds.even();
        wnd.place_cursor_inside_center();
        let reg_on = capture_region_bgra_with_options(
            region_rect,
            WindowCaptureOptions {
                method: WindowCaptureMethod::PrintWindow,
                capture_cursor: true,
            },
        )
        .expect("region capture (PrintWindow, cursor=true) succeeds via BitBlt");
        assert_eq!(reg_on.method_used, WindowCaptureMethod::BitBlt);
        assert!(
            reg_on
                .fallback_reason
                .as_deref()
                .unwrap_or("")
                .contains("print_window"),
            "region PrintWindow must report fallback_reason: {:?}",
            reg_on.fallback_reason
        );

        wnd.place_cursor_inside_center();
        let reg_off = capture_region_bgra_with_options(
            region_rect,
            WindowCaptureOptions {
                method: WindowCaptureMethod::PrintWindow,
                capture_cursor: false,
            },
        )
        .expect("region capture (PrintWindow, cursor=false) succeeds via BitBlt");
        assert_eq!(reg_off.method_used, WindowCaptureMethod::BitBlt);
        assert!(reg_off.fallback_reason.is_some());
        let reg_diff = count_differing_pixels(&reg_on.bgra, &reg_off.bgra, 25);
        assert!(
            reg_diff >= 20,
            "region BitBlt fallback must visibly change pixels for cursor on vs off (diff={reg_diff})"
        );

        // 3. CLI display/region capture with PrintWindow reports method_requested=print_window,
        //    method_used=bitblt, and non-null fallback_reason in both JSON and text output.
        let region_arg = format!(
            "{},{},{},{}",
            region_rect.x.max(0),
            region_rect.y.max(0),
            region_rect.width,
            region_rect.height
        );
        let cli_json_bmp = data.join("disp_printwin_json.bmp");
        let cli_json_out = cli(
            &data,
            &[
                "--capture-display",
                "primary",
                "--region",
                &region_arg,
                "--window-method",
                "print_window",
                "--capture-cursor",
                "false",
                "--out",
                cli_json_bmp.to_str().unwrap(),
                "--json",
            ],
        );
        assert!(
            cli_json_out.status.success(),
            "CLI display PrintWindow JSON failed: {}",
            String::from_utf8_lossy(&cli_json_out.stderr)
        );
        let cli_json: Value = serde_json::from_slice(&cli_json_out.stdout).unwrap();
        assert_eq!(cli_json["method_requested"], "print_window");
        assert_eq!(cli_json["method_used"], "bitblt");
        assert_eq!(cli_json["capture_cursor"], false);
        assert!(
            cli_json["fallback_reason"]
                .as_str()
                .unwrap_or("")
                .contains("print_window"),
            "CLI JSON must include fallback_reason: {cli_json}"
        );

        let cli_txt_bmp = data.join("disp_printwin_txt.bmp");
        let cli_txt_out = cli(
            &data,
            &[
                "--capture-display",
                "primary",
                "--region",
                &region_arg,
                "--window-method",
                "print_window",
                "--capture-cursor",
                "false",
                "--out",
                cli_txt_bmp.to_str().unwrap(),
            ],
        );
        assert!(cli_txt_out.status.success());
        let cli_txt = String::from_utf8_lossy(&cli_txt_out.stdout);
        assert!(
            cli_txt.contains("method=bitblt") && cli_txt.contains("fallback:"),
            "CLI plain text must report actual backend and fallback: {cli_txt}"
        );

        // 4. MCP capture_select_source + capture_display on display target with PrintWindow
        //    must report effective_window_method=bitblt, method_used=bitblt, and fallback_reason,
        //    and a scoped capture_display failure must not break subsequent captures.
        let server = McpServer::start(&data);
        let sel = server
            .tool_json(
                "capture_select_source",
                json!({
                    "source": "primary",
                    "window_method": "print_window",
                    "capture_cursor": false
                }),
            )
            .expect("MCP capture_select_source(primary, print_window) succeeds");
        assert_eq!(sel["window_method"], "print_window");
        assert_eq!(sel["effective_window_method"], "bitblt");
        assert!(sel["window_method_fallback_reason"]
            .as_str()
            .unwrap_or("")
            .contains("print_window"));

        let st = server
            .tool_json("studio_status", json!({}))
            .expect("MCP studio_status succeeds");
        assert_eq!(st["capture_settings"]["window_method"], "print_window");
        assert_eq!(st["capture_settings"]["effective_window_method"], "bitblt");
        assert!(st["capture_settings"]["window_method_fallback_reason"]
            .as_str()
            .unwrap_or("")
            .contains("print_window"));

        let mcp_bmp = data.join("mcp_disp_printwin.bmp");
        let mcp_res = server
            .tool_json(
                "capture_display",
                json!({
                    "out": mcp_bmp.to_str().unwrap(),
                    "source": "primary",
                    "region": region_arg,
                    "window_method": "print_window",
                    "capture_cursor": false
                }),
            )
            .expect("MCP capture_display(primary, print_window) succeeds via BitBlt");
        assert_eq!(mcp_res["method_requested"], "print_window");
        assert_eq!(mcp_res["method_used"], "bitblt");
        assert_eq!(mcp_res["capture_cursor"], false);
        assert!(mcp_res["fallback_reason"]
            .as_str()
            .unwrap_or("")
            .contains("print_window"));

        // Scoped capture_display failure (invalid window_method) stays local; next capture works.
        let bad_bmp = data.join("mcp_bad.bmp");
        assert!(server
            .tool_json(
                "capture_display",
                json!({
                    "out": bad_bmp.to_str().unwrap(),
                    "source": "primary",
                    "window_method": "nonexistent_backend"
                }),
            )
            .is_err());
        assert!(!bad_bmp.exists());

        let after_bmp = data.join("mcp_after_scoped_err.bmp");
        let after_res = server
            .tool_json(
                "capture_display",
                json!({
                    "out": after_bmp.to_str().unwrap(),
                    "source": "primary",
                    "region": region_arg,
                    "window_method": "bitblt",
                    "capture_cursor": true
                }),
            )
            .expect("MCP capture_display recovers immediately after scoped failure");
        assert_eq!(after_res["method_used"], "bitblt");
        assert!(after_bmp.exists());

        drop(server);
        let _ = fs::remove_dir_all(&data);
    }
}

#[cfg(target_os = "linux")]
#[test]
fn linux_display_and_region_x11_composite_reports_x11_ximage_fallback() {
    use disc_os_ffi::capture_devices::{
        capture_region_bgra_with_options, CaptureRect, LinuxDisplaySession, WindowCaptureOptions,
    };

    let options = WindowCaptureOptions {
        method: WindowCaptureMethod::X11Composite,
        capture_cursor: false,
    };
    let Ok(session) = LinuxDisplaySession::open_with_options(options) else {
        // Headless CI without X11/Xvfb: dispatch/resolution logic is already covered by
        // `inapplicable_method_target_resolution_and_dispatch_metadata_are_truthful`.
        return;
    };
    assert_eq!(
        session.method_used(),
        WindowCaptureMethod::X11XImage,
        "LinuxDisplaySession must never claim X11Composite for display-region capture"
    );
    assert_eq!(session.backend_label(), "X11");
    assert!(
        session
            .fallback_reason()
            .unwrap_or("")
            .contains("x11_composite"),
        "LinuxDisplaySession must explain fallback from x11_composite: {:?}",
        session.fallback_reason()
    );

    let bounds = session.bounds();
    let rect = CaptureRect::new(
        bounds.x,
        bounds.y,
        bounds.width.min(64).max(2),
        bounds.height.min(64).max(2),
    )
    .even();
    let frame = capture_region_bgra_with_options(rect, options)
        .expect("Linux region capture with X11Composite falls back to X11XImage");
    assert_eq!(frame.method_used, WindowCaptureMethod::X11XImage);
    assert!(
        frame
            .fallback_reason
            .as_deref()
            .unwrap_or("")
            .contains("x11_composite"),
        "region capture must report x11_composite fallback: {:?}",
        frame.fallback_reason
    );
}
