//! Integration tests for Linux X11 FFI bindings (`XGetWindowProperty`, `XCreateBitmapFromData`).

#[cfg(target_os = "linux")]
#[test]
fn safe_xgetwindowproperty_and_blank_cursor_work_against_live_xvfb() {
    use disc_os_ffi::platform_linux as x11;
    use std::ffi::c_ulong;

    let base = 7450u32 + (std::process::id() % 200);
    let mut xvfb = None;
    let mut disp_num = 0u32;
    let mut disp_str = String::new();
    for off in 0..20u32 {
        let num = base + off;
        let sock = format!("/tmp/.X11-unix/X{num}");
        let lock = format!("/tmp/.X{num}-lock");
        if std::path::Path::new(&sock).exists() || std::path::Path::new(&lock).exists() {
            continue;
        }
        let d = format!(":{num}");
        if let Ok(mut child) = std::process::Command::new("Xvfb")
            .args([&d, "-screen", "0", "320x240x24", "-nolisten", "tcp"])
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::null())
            .spawn()
        {
            let mut ok = false;
            for _ in 0..40 {
                if std::path::Path::new(&sock).exists() {
                    ok = true;
                    break;
                }
                if child.try_wait().ok().flatten().is_some() {
                    break;
                }
                std::thread::sleep(std::time::Duration::from_millis(30));
            }
            if ok {
                disp_num = num;
                disp_str = d;
                xvfb = Some(child);
                break;
            }
            let _ = child.kill();
            let _ = child.wait();
        }
    }
    let Some(mut child) = xvfb else {
        return;
    };
    x11::init_threads();
    let cs_disp = x11::make_cstring(&disp_str);
    let display = x11::safe_XOpenDisplay(cs_disp.as_ptr() as x11::P);
    assert!(!display.is_null(), "XOpenDisplay failed on {disp_str}");
    let root = x11::safe_XDefaultRootWindow(display);
    let win = x11::safe_XCreateSimpleWindow(display, root, 0, 0, 64, 64, 0, 0, 0);
    assert_ne!(win, 0);

    // XCreateBitmapFromData (5 args) + XCreatePixmapCursor produces a real blank cursor with zero X11 error.
    let (cursor, had_err) =
        x11::safe_with_nonfatal_xerror(display, || x11::safe_XCreateBlankCursor(display, root));
    assert!(
        !had_err,
        "safe_XCreateBlankCursor triggered an X11 protocol error"
    );
    assert_ne!(cursor, 0, "safe_XCreateBlankCursor returned 0");
    x11::safe_XFreeCursor(display, cursor);

    // XGetWindowProperty reads back a 32-bit ATOM property with correct argument order.
    let prop = x11::safe_XInternAtom(display, c"_NET_WM_STATE".as_ptr(), 0);
    let atom_type = x11::safe_XInternAtom(display, c"ATOM".as_ptr(), 0);
    let above = x11::safe_XInternAtom(display, c"_NET_WM_STATE_ABOVE".as_ptr(), 0);
    let vals: [c_ulong; 1] = [above as c_ulong];
    x11::safe_XChangeProperty(
        display,
        win,
        prop,
        atom_type,
        32,
        0,
        vals.as_ptr() as *const u8,
        1,
    );
    x11::safe_XSync(display, 0);
    let read_back = x11::safe_XGetWindowProperty(display, win, prop, 0, 16, 0, atom_type)
        .expect("safe_XGetWindowProperty returned None");
    assert_eq!(read_back.kind, atom_type);
    assert_eq!(read_back.format, 32);
    assert_eq!(read_back.atoms, vec![above]);

    // XMapWindow + XPutImage + safe_read_drawable_rgb reads exact RGB pixels natively without external tools.
    x11::safe_XMapWindow(display, win);
    x11::safe_XSync(display, 0);
    let screen = x11::safe_XDefaultScreen(display);
    let visual = x11::safe_XDefaultVisual(display, screen);
    let depth = x11::safe_XDefaultDepth(display, screen).max(24) as u32;
    let gc = x11::safe_XDefaultGC(display, screen);
    let (rm, gm, bm) = x11::visual_rgb_masks(visual);
    let pixel = (220u32 << rm.trailing_zeros())
        | (40u32 << gm.trailing_zeros())
        | (180u32 << bm.trailing_zeros());
    let mut pixels = vec![pixel; 16 * 16];
    let img = x11::safe_XCreateImage(
        display,
        visual,
        depth,
        2,
        0,
        pixels.as_mut_ptr() as x11::P,
        16,
        16,
        32,
        16 * 4,
    );
    assert!(!img.is_null(), "XCreateImage failed");
    x11::safe_XPutImage(display, win, gc, img, 0, 0, 0, 0, 16, 16);
    x11::ximage_detach_data(img);
    x11::safe_XDestroyImage(img);
    x11::safe_XSync(display, 0);
    let grabbed = x11::safe_read_drawable_rgb(display, win, 4, 4, 4, 4)
        .expect("safe_read_drawable_rgb must read mapped window pixels");
    assert_eq!(grabbed.len(), 16);
    assert!(
        grabbed.iter().all(|px| *px == [220, 40, 180]),
        "unexpected XGetImage pixels: {:?}",
        &grabbed[..4]
    );

    x11::safe_XDestroyWindow(display, win);
    x11::safe_XCloseDisplay(display);
    let _ = child.kill();
    let _ = child.wait();
    let _ = std::fs::remove_file(format!("/tmp/.X{disp_num}-lock"));
    let _ = std::fs::remove_file(format!("/tmp/.X11-unix/X{disp_num}"));
}
