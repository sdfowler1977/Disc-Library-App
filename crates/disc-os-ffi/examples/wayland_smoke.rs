//! End-to-end smoke test for the Wayland client FFI against a live compositor.
//!
//! Spawns the `wld` test compositor, connects through `disc_os_ffi::
//! wayland_client`, binds every advertised global, creates an xdg toplevel with
//! an shm buffer, and asserts the compositor's asynchronous events (ping,
//! xdg/toplevel configure, fractional scale, output, keymap) all reach the
//! hand-written listener tables. Run with:
//!
//!   cd crates/disc-os-ffi && cargo run --example wayland_smoke -- <path-to-wld>
//!
//! Skips cleanly when the compositor binary is not provided.
#![cfg(target_os = "linux")]
use disc_os_ffi::wayland_client as wl;
use std::ffi::{c_char, c_void};
use std::io::{BufRead, BufReader};
use std::process::{Command, Stdio};
use std::time::Duration;

#[derive(Default)]
struct Smoke {
    // registry findings: (name, version), zero when absent
    compositor: (u32, u32),
    shm: (u32, u32),
    seat: (u32, u32),
    output: (u32, u32),
    wm_base: (u32, u32),
    frac: (u32, u32),
    viewporter: (u32, u32),
    // event observations
    got_ping: bool,
    ponged: bool,
    got_xdg_configure: bool,
    got_toplevel_configure: bool,
    toplevel_w: i32,
    toplevel_h: i32,
    got_close: bool,
    got_preferred_scale: bool,
    preferred_scale: u32,
    got_output_geometry: bool,
    got_output_mode: bool,
    got_output_scale: bool,
    got_output_done: bool,
    got_keymap: bool,
    keymap_bytes: usize,
    got_kb_enter: bool,
    got_pointer_enter: bool,
    got_pointer_frame: bool,
}

unsafe extern "C" fn on_global(
    data: wl::P,
    _registry: wl::P,
    name: u32,
    interface: *const c_char,
    version: u32,
) {
    let s = &mut *(data as *mut Smoke);
    if interface.is_null() {
        return;
    }
    let n = std::ffi::CStr::from_ptr(interface)
        .to_string_lossy()
        .into_owned();
    match n.as_str() {
        "wl_compositor" => s.compositor = (name, version),
        "wl_shm" => s.shm = (name, version),
        "wl_seat" => s.seat = (name, version),
        "wl_output" => s.output = (name, version),
        "xdg_wm_base" => s.wm_base = (name, version),
        "wp_fractional_scale_manager_v1" => s.frac = (name, version),
        "wp_viewporter" => s.viewporter = (name, version),
        _ => {}
    }
}

unsafe extern "C" fn on_ping(data: wl::P, wm: wl::P, serial: u32) {
    let s = &mut *(data as *mut Smoke);
    s.got_ping = true;
    let mut pong = [wl::WlArgument { u: serial }];
    wl::marshal(wm, 3, std::ptr::null(), 1, 0, pong.as_mut_ptr());
    s.ponged = true;
}

unsafe extern "C" fn on_xdg_configure(data: wl::P, xs: wl::P, serial: u32) {
    let s = &mut *(data as *mut Smoke);
    s.got_xdg_configure = true;
    let mut ack = [wl::WlArgument { u: serial }];
    wl::marshal(xs, 4, std::ptr::null(), 1, 0, ack.as_mut_ptr());
}

unsafe extern "C" fn on_toplevel_configure(
    data: wl::P,
    _tl: wl::P,
    w: i32,
    h: i32,
    _states: *mut wl::WlArray,
) {
    let s = &mut *(data as *mut Smoke);
    s.got_toplevel_configure = true;
    s.toplevel_w = w;
    s.toplevel_h = h;
}

unsafe extern "C" fn on_toplevel_close(data: wl::P, _tl: wl::P) {
    let s = &mut *(data as *mut Smoke);
    s.got_close = true;
}

unsafe extern "C" fn on_preferred_scale(data: wl::P, _fs: wl::P, scale: u32) {
    let s = &mut *(data as *mut Smoke);
    s.got_preferred_scale = true;
    s.preferred_scale = scale;
}

unsafe extern "C" fn on_output_geometry(
    data: wl::P,
    _o: wl::P,
    _x: i32,
    _y: i32,
    _pw: i32,
    _ph: i32,
    _sub: i32,
    _make: *const c_char,
    _model: *const c_char,
    _transform: i32,
) {
    let s = &mut *(data as *mut Smoke);
    s.got_output_geometry = true;
}

unsafe extern "C" fn on_output_mode(
    data: wl::P,
    _o: wl::P,
    _flags: u32,
    _w: i32,
    _h: i32,
    _refresh: i32,
) {
    let s = &mut *(data as *mut Smoke);
    s.got_output_mode = true;
}

unsafe extern "C" fn on_output_scale(data: wl::P, _o: wl::P, _scale: i32) {
    let s = &mut *(data as *mut Smoke);
    s.got_output_scale = true;
}

unsafe extern "C" fn on_output_done(data: wl::P, _o: wl::P) {
    let s = &mut *(data as *mut Smoke);
    s.got_output_done = true;
}

unsafe extern "C" fn on_keymap(data: wl::P, _kb: wl::P, _format: u32, fd: i32, size: u32) {
    let s = &mut *(data as *mut Smoke);
    s.got_keymap = true;
    // Drain the keymap descriptor to prove the fd is live and readable.
    let mut buf = vec![0u8; size as usize];
    let n = wl::read_fd(fd, &mut buf);
    s.keymap_bytes = if n > 0 { n as usize } else { 0 };
}

unsafe extern "C" fn on_kb_enter(
    data: wl::P,
    _kb: wl::P,
    _serial: u32,
    _surface: wl::P,
    _keys: *mut wl::WlArray,
) {
    let s = &mut *(data as *mut Smoke);
    s.got_kb_enter = true;
}

unsafe extern "C" fn on_pointer_enter(
    data: wl::P,
    _ptr: wl::P,
    _serial: u32,
    _surface: wl::P,
    _fx: i32,
    _fy: i32,
) {
    let s = &mut *(data as *mut Smoke);
    s.got_pointer_enter = true;
}

unsafe extern "C" fn on_pointer_frame(data: wl::P, _ptr: wl::P) {
    let s = &mut *(data as *mut Smoke);
    s.got_pointer_frame = true;
}

fn bind(data: wl::P, iface: *const wl::WlInterface, version: u32, name: u32) -> wl::P {
    wl::bind_global(data, name, iface, version)
}

fn main() {
    let wld = match std::env::args().nth(1) {
        Some(p) => p,
        None => {
            eprintln!("usage: wayland_smoke <path-to-wld>");
            std::process::exit(0);
        }
    };
    if !std::path::Path::new(&wld).exists() {
        eprintln!("wld binary not found at {wld}; skipping");
        std::process::exit(0);
    }

    let mut child = Command::new(&wld)
        .arg("--seconds")
        .arg("8")
        .stdout(Stdio::piped())
        .spawn()
        .expect("spawn wld");
    let stdout = child.stdout.take().unwrap();
    let mut reader = BufReader::new(stdout);
    let mut line = String::new();
    reader.read_line(&mut line).expect("read wld banner");
    let socket = line
        .split("socket=")
        .nth(1)
        .and_then(|s| s.split_whitespace().next())
        .expect("parse socket")
        .to_string();
    std::env::set_var("WAYLAND_DISPLAY", &socket);
    eprintln!("wld socket={socket}");

    // 1. Probe.
    let probe = wl::probe();
    assert!(probe.display, "compositor did not advertise wl_compositor");
    assert!(probe.xdg, "compositor did not advertise xdg_wm_base");

    // 2. Connect and scan the registry.
    let display = wl::connect(None);
    assert!(!display.is_null(), "connect failed");
    let registry = wl::display_get_registry(display);
    assert!(!registry.is_null(), "get_registry failed");
    let mut smoke = Smoke::default();
    let reg_listener = wl::WlRegistryListener {
        global: Some(on_global),
        global_remove: None,
    };
    wl::add_listener(
        registry,
        &reg_listener as *const wl::WlRegistryListener as *const c_void,
        &mut smoke as *mut Smoke as wl::P,
    );
    assert!(wl::roundtrip(display) >= 0, "registry roundtrip failed");
    assert_ne!(smoke.compositor.0, 0, "wl_compositor global missing");
    assert_ne!(smoke.shm.0, 0, "wl_shm global missing");
    assert_ne!(smoke.seat.0, 0, "wl_seat global missing");
    assert_ne!(smoke.output.0, 0, "wl_output global missing");
    assert_ne!(smoke.wm_base.0, 0, "xdg_wm_base global missing");
    assert_ne!(smoke.frac.0, 0, "fractional-scale manager missing");
    assert_ne!(smoke.viewporter.0, 0, "viewporter missing");

    // 3. Bind every global.
    let comp = wl::core_interface("compositor").unwrap();
    let compositor = bind(
        registry,
        comp,
        smoke.compositor.1.min(6),
        smoke.compositor.0,
    );
    let shm = wl::core_interface("shm").unwrap();
    let shm_obj = bind(registry, shm, smoke.shm.1.min(1), smoke.shm.0);
    let seat = wl::core_interface("seat").unwrap();
    let seat_obj = bind(registry, seat, smoke.seat.1.min(9), smoke.seat.0);
    let output = wl::core_interface("output").unwrap();
    let output_obj = bind(registry, output, smoke.output.1.min(4), smoke.output.0);
    let wm_iface = wl::interface_for_global("xdg_wm_base").unwrap();
    let wm_base = bind(registry, wm_iface, smoke.wm_base.1.min(7), smoke.wm_base.0);
    let frac_iface = wl::interface_for_global("wp_fractional_scale_manager_v1").unwrap();
    let frac_mgr = bind(registry, frac_iface, smoke.frac.1.min(1), smoke.frac.0);
    let vp_iface = wl::interface_for_global("wp_viewporter").unwrap();
    let viewporter = bind(
        registry,
        vp_iface,
        smoke.viewporter.1.min(1),
        smoke.viewporter.0,
    );
    assert!(
        !compositor.is_null()
            && !shm_obj.is_null()
            && !seat_obj.is_null()
            && !output_obj.is_null()
            && !wm_base.is_null()
            && !frac_mgr.is_null()
            && !viewporter.is_null(),
        "a global failed to bind"
    );

    // 4. Create a surface and give it an xdg toplevel role.
    let surf_iface = wl::core_interface("surface").unwrap();
    let mut surf_args = [wl::WlArgument { n: 0 }];
    let surface = wl::marshal(compositor, 0, surf_iface, 6, 0, surf_args.as_mut_ptr());
    assert!(!surface.is_null(), "create_surface failed");

    let xs_iface = wl::xdg_surface_interface();
    let mut args = [wl::WlArgument { n: 0 }, wl::WlArgument { o: surface }];
    let xdg_surface = wl::marshal(wm_base, 2, xs_iface, 1, 0, args.as_mut_ptr());
    assert!(!xdg_surface.is_null(), "get_xdg_surface failed");

    let tl_iface = wl::xdg_toplevel_interface();
    let mut tl_args = [wl::WlArgument { n: 0 }];
    let toplevel = wl::marshal(xdg_surface, 1, tl_iface, 1, 0, tl_args.as_mut_ptr());
    assert!(!toplevel.is_null(), "get_toplevel failed");

    let title = std::ffi::CString::new("disc-library wayland smoke").unwrap();
    let mut title_args = [wl::WlArgument { s: title.as_ptr() }];
    wl::marshal(toplevel, 2, std::ptr::null(), 1, 0, title_args.as_mut_ptr());

    // 5. Attach listeners for the toplevel's events.
    let tl_listener = wl::WlXdgToplevelListener {
        configure: Some(on_toplevel_configure),
        close: Some(on_toplevel_close),
        configure_bounds: None,
        wm_capabilities: None,
    };
    wl::add_listener(
        toplevel,
        &tl_listener as *const wl::WlXdgToplevelListener as *const c_void,
        &mut smoke as *mut Smoke as wl::P,
    );
    let xs_listener = wl::WlXdgSurfaceListener {
        configure: Some(on_xdg_configure),
    };
    wl::add_listener(
        xdg_surface,
        &xs_listener as *const wl::WlXdgSurfaceListener as *const c_void,
        &mut smoke as *mut Smoke as wl::P,
    );
    let wm_listener = wl::WlXdgWmBaseListener {
        ping: Some(on_ping),
    };
    wl::add_listener(
        wm_base,
        &wm_listener as *const wl::WlXdgWmBaseListener as *const c_void,
        &mut smoke as *mut Smoke as wl::P,
    );
    let out_listener = wl::WlOutputListener {
        geometry: Some(on_output_geometry),
        mode: Some(on_output_mode),
        done: Some(on_output_done),
        scale: Some(on_output_scale),
        name: None,
        description: None,
    };
    wl::add_listener(
        output_obj,
        &out_listener as *const wl::WlOutputListener as *const c_void,
        &mut smoke as *mut Smoke as wl::P,
    );

    // 6. Fractional scale on the surface.
    let fs_iface = wl::fractional_scale_interface();
    let mut fs_args = [wl::WlArgument { n: 0 }, wl::WlArgument { o: surface }];
    let frac_obj = wl::marshal(frac_mgr, 1, fs_iface, 1, 0, fs_args.as_mut_ptr());
    assert!(!frac_obj.is_null(), "get_fractional_scale failed");
    let fs_listener = wl::WlFractionalScaleListener {
        preferred_scale: Some(on_preferred_scale),
    };
    wl::add_listener(
        frac_obj,
        &fs_listener as *const wl::WlFractionalScaleListener as *const c_void,
        &mut smoke as *mut Smoke as wl::P,
    );

    // 7. An shm pool and a 4x4 buffer attached to the surface.
    let w = 4u32;
    let h = 4u32;
    let stride = (w * 4) as i32;
    let size = stride * (h as i32);
    let fd = wl::memfd("smoke");
    assert!(fd >= 0, "memfd failed");
    assert_eq!(wl::set_fd_size(fd, size as i64), 0, "ftruncate failed");
    let pool_iface = wl::core_interface("shm_pool").unwrap();
    let mut pool_args = [
        wl::WlArgument { n: 0 },
        wl::WlArgument { h: fd },
        wl::WlArgument { i: size },
    ];
    let pool = wl::marshal(shm_obj, 0, pool_iface, 1, 0, pool_args.as_mut_ptr());
    assert!(!pool.is_null(), "create_pool failed");
    let buf_iface = wl::core_interface("buffer").unwrap();
    let mut buf_args = [
        wl::WlArgument { n: 0 },
        wl::WlArgument { i: 0 },
        wl::WlArgument { i: w as i32 },
        wl::WlArgument { i: h as i32 },
        wl::WlArgument { i: stride },
        wl::WlArgument {
            u: wl::WL_SHM_FORMAT_ARGB8888,
        },
    ];
    let buffer = wl::marshal(pool, 0, buf_iface, 1, 0, buf_args.as_mut_ptr());
    assert!(!buffer.is_null(), "create_buffer failed");
    // Fill the mapped buffer so the pixel data is real, then attach + commit.
    let mapped = wl::map_fd(fd, size as usize);
    assert!(!mapped.is_null(), "mmap failed");
    // SAFETY: mapped points at w*h pixels of shared memory for the buffer.
    unsafe {
        std::slice::from_raw_parts_mut(mapped as *mut u32, (w * h) as usize).fill(0xFF33_6600);
    }
    wl::marshal(surface, 6, std::ptr::null(), 1, 0, std::ptr::null_mut());
    assert!(wl::roundtrip(display) >= 0, "initial commit failed");
    while !smoke.got_xdg_configure {
        assert!(wl::dispatch(display) >= 0, "initial configure failed");
    }
    let mut attach_args = [
        wl::WlArgument { o: buffer },
        wl::WlArgument { i: 0 },
        wl::WlArgument { i: 0 },
    ];
    wl::marshal(surface, 1, std::ptr::null(), 1, 0, attach_args.as_mut_ptr());
    // Damage the full buffer so real compositors repaint; a compositor whose
    // surface lacks the request slot must still survive the request.
    let mut damage_args = [
        wl::WlArgument { i: 0 },
        wl::WlArgument { i: 0 },
        wl::WlArgument { i: w as i32 },
        wl::WlArgument { i: h as i32 },
    ];
    wl::marshal(surface, 2, std::ptr::null(), 1, 0, damage_args.as_mut_ptr());
    wl::marshal(surface, 6, std::ptr::null(), 1, 0, std::ptr::null_mut());

    // 8. Keyboard and pointer from the seat.
    let kb_iface = wl::core_interface("keyboard").unwrap();
    let mut kb_args = [wl::WlArgument { n: 0 }];
    let keyboard = wl::marshal(
        seat_obj,
        1,
        kb_iface,
        smoke.seat.1.min(9),
        0,
        kb_args.as_mut_ptr(),
    );
    assert!(!keyboard.is_null(), "get_keyboard failed");
    let kb_listener = wl::WlKeyboardListener {
        keymap: Some(on_keymap),
        enter: Some(on_kb_enter),
        leave: None,
        key: None,
        modifiers: None,
        repeat_info: None,
    };
    wl::add_listener(
        keyboard,
        &kb_listener as *const wl::WlKeyboardListener as *const c_void,
        &mut smoke as *mut Smoke as wl::P,
    );
    let ptr_iface = wl::core_interface("pointer").unwrap();
    let mut ptr_args = [wl::WlArgument { n: 0 }];
    let pointer = wl::marshal(
        seat_obj,
        0,
        ptr_iface,
        smoke.seat.1.min(9),
        0,
        ptr_args.as_mut_ptr(),
    );
    assert!(!pointer.is_null(), "get_pointer failed");
    let ptr_listener = wl::WlPointerListener {
        enter: Some(on_pointer_enter),
        leave: None,
        motion: None,
        button: None,
        axis: None,
        frame: Some(on_pointer_frame),
        axis_source: None,
        axis_stop: None,
        axis_discrete: None,
        axis_value120: None,
        axis_relative_direction: None,
    };
    wl::add_listener(
        pointer,
        &ptr_listener as *const wl::WlPointerListener as *const c_void,
        &mut smoke as *mut Smoke as wl::P,
    );

    // 9. Let the compositor deliver its events; answer ping and ack configure.
    for i in 0..6 {
        let f = wl::flush(display);
        let r = wl::roundtrip(display);
        eprintln!(
            "iter {i}: flush={f} roundtrip={r} error={}",
            wl::display_error(display)
        );
        assert!(r >= 0, "presentation roundtrip failed");
        std::thread::sleep(Duration::from_millis(150));
    }
    wl::flush(display);
    wl::dispatch_pending(display);
    eprintln!(
        "wld status: {:?} error: {}",
        child.try_wait().ok().flatten(),
        wl::display_error(display)
    );

    // 10. Assertions.
    eprintln!(
        "events: ping={} pong={} xdg_cfg={} tl_cfg={} close={} frac={} geom={} mode={} scale={} done={} keymap={} kb_enter={} ptr_enter={} frame={}",
        smoke.got_ping,
        smoke.ponged,
        smoke.got_xdg_configure,
        smoke.got_toplevel_configure,
        smoke.got_close,
        smoke.got_preferred_scale,
        smoke.got_output_geometry,
        smoke.got_output_mode,
        smoke.got_output_scale,
        smoke.got_output_done,
        smoke.got_keymap,
        smoke.got_kb_enter,
        smoke.got_pointer_enter,
        smoke.got_pointer_frame
    );
    assert!(smoke.got_ping, "no xdg_wm_base.ping received");
    assert!(smoke.ponged, "never answered the compositor ping");
    assert!(smoke.got_xdg_configure, "no xdg configure");
    assert!(
        smoke.got_toplevel_configure,
        "no xdg_toplevel.configure received"
    );
    assert_eq!(smoke.toplevel_w, 800, "unexpected toplevel width");
    assert_eq!(smoke.toplevel_h, 600, "unexpected toplevel height");
    assert!(smoke.got_preferred_scale, "no preferred_scale received");
    assert_eq!(smoke.preferred_scale, 120, "unexpected preferred_scale");
    assert!(smoke.got_output_geometry, "no output geometry");
    assert!(smoke.got_output_mode, "no output mode");
    assert!(smoke.got_output_scale, "no output scale");
    assert!(smoke.got_output_done, "no output done");
    assert!(smoke.got_keymap, "no keyboard keymap");
    assert!(smoke.keymap_bytes > 0, "keymap fd read returned no bytes");
    assert!(smoke.got_kb_enter, "no keyboard enter");
    assert!(smoke.got_pointer_enter, "no pointer enter");
    assert!(smoke.got_pointer_frame, "no pointer frame");

    // 11. Desktop DPI reflects the compositor scale (wld reports scale 1).
    let dpi = wl::desktop_dpi_x1000();
    assert!(dpi.is_some(), "desktop_dpi_x1000 returned None");
    let dpi = dpi.unwrap();
    assert!(dpi >= 48_000 && dpi <= 384_000, "dpi out of range: {dpi}");

    // Cleanup.
    wl::destroy_objects(
        display,
        &[
            (frac_obj, 0),
            (toplevel, 0),
            (xdg_surface, 0),
            (surface, 0),
            (buffer, 0),
            (pool, 1),
        ],
    );
    assert!(wl::roundtrip(display) >= 0, "window destruction failed");
    wl::unmap_fd(mapped, size as usize);
    wl::close_fd(fd);
    wl::destroy_proxy(pointer);
    wl::destroy_proxy(keyboard);
    wl::destroy_proxy(viewporter);
    wl::destroy_proxy(frac_mgr);
    wl::destroy_proxy(wm_base);
    wl::destroy_proxy(output_obj);
    wl::destroy_proxy(seat_obj);
    wl::destroy_proxy(shm_obj);
    wl::destroy_proxy(compositor);
    wl::destroy_proxy(registry);
    wl::disconnect(display);
    let _ = child.wait();

    println!("wayland_smoke: all assertions passed");
}
