use std::ffi::c_char;
use wl::{WlArgument as Arg, P};

fn request(p: P, op: u32, args: &mut [Arg]) {
    if !p.is_null() {
        wl::marshal(p, op, null_mut(), 1, 0, args.as_mut_ptr());
    }
}
fn dispose(p: P) {
    if !p.is_null() {
        wl::marshal(p, 0, null_mut(), 1, 1, null_mut());
    }
}
fn listen<T>(p: P, listener: &'static T) {
    wl::add_listener(p, std::ptr::from_ref(listener).cast(), cell_ptr());
}

#[repr(C)]
struct LogicalListener(
    extern "C" fn(P, P, i32, i32),
    extern "C" fn(P, P, i32, i32),
    extern "C" fn(P, P),
    unsafe extern "C" fn(P, P, *const c_char),
    unsafe extern "C" fn(P, P, *const c_char),
);
extern "C" fn position(_: P, p: P, x: i32, y: i32) {
    state(|s| {
        if let Some(o) = s.outputs.iter_mut().find(|o| o.logical == p) {
            o.position = (x, y)
        }
    });
}
extern "C" fn dimensions(_: P, p: P, w: i32, h: i32) {
    state(|s| {
        if let Some(o) = s.outputs.iter_mut().find(|o| o.logical == p) {
            o.size = (w.max(0) as u32, h.max(0) as u32);
            s.update_bounds();
        }
    });
}
extern "C" fn logical_done(_: P, _: P) {}
static LOGICAL: LogicalListener = LogicalListener(
    position,
    dimensions,
    logical_done,
    on_output_ignore_s,
    on_output_ignore_s,
);
impl Output {
    fn bind(&mut self, m: P) {
        if m.is_null() || !self.logical.is_null() {
            return;
        }
        let mut args = [Arg { n: 0 }, Arg { o: self.proxy }];
        self.logical = wl::marshal(
            m,
            1,
            wl::zxdg_output_v1(),
            wl::proxy_version(m) as u32,
            0,
            args.as_mut_ptr(),
        );
        listen(self.logical, &LOGICAL);
    }
    fn bounds(&self) -> (u32, u32) {
        if self.size.0 > 0 && self.size.1 > 0 {
            return self.size;
        }
        let (w, h) = self.mode;
        let (w, h) = if self.rotated { (h, w) } else { (w, h) };
        (w / self.scale.max(1), h / self.scale.max(1))
    }
}
impl Win {
    fn screen(&self, outputs: &[Output]) -> (u32, u32) {
        if self.bounds.0 > 0 && self.bounds.1 > 0 {
            return self.bounds;
        }
        self.entered
            .iter()
            .rev()
            .find_map(|p| outputs.iter().find(|o| o.proxy == *p))
            .map(Output::bounds)
            .unwrap_or_default()
    }
}
fn membership(surface: P, output: P, enter: bool) {
    state(|s| {
        if let Some(w) = s.wins.iter_mut().find(|w| w.surface == surface) {
            w.entered.retain(|p| *p != output);
            if enter {
                w.entered.push(output)
            }
            s.update_bounds();
        }
    });
}
impl WState {
    fn update_bounds(&mut self) {
        let ctx = scale_ctx(self);
        for w in &mut self.wins {
            let scale = self
                .outputs
                .iter()
                .filter(|o| w.entered.contains(&o.proxy))
                .map(|o| o.scale.saturating_mul(120))
                .max()
                .unwrap_or_default();
            if w.output_scale != scale {
                w.output_scale = scale;
                if w.configured && !w.closed && w.integer_scale == 0 && w.preferred_scale_120 == 0 {
                    alloc_buffers(w, ctx);
                }
            }
        }
        (self.screen_w, self.screen_h) = self
            .wins
            .iter()
            .find(|w| w.hwnd == self.kbd_hwnd)
            .map(|w| w.screen(&self.outputs))
            .filter(|b| b.0 > 0)
            .or_else(|| self.outputs.first().map(Output::bounds))
            .unwrap_or_default();
    }
    fn remove_global(&mut self, name: u32) {
        if self.shortcuts.name == name {
            self.shortcuts.clear();
            dispose(self.shortcuts.manager);
            self.shortcuts = Default::default();
        }
        if let Some(i) = self.outputs.iter().position(|o| o.name == name) {
            let o = self.outputs.remove(i);
            for w in &mut self.wins {
                w.entered.retain(|p| *p != o.proxy)
            }
            dispose(o.logical);
            if !o.proxy.is_null() {
                if wl::proxy_version(o.proxy) >= 3 {
                    dispose(o.proxy)
                } else {
                    wl::destroy_proxy(o.proxy)
                }
            }
            self.update_bounds();
        }
    }
}

#[derive(Default)]
struct Shortcuts {
    manager: P,
    name: u32,
    keys: Vec<Binding>,
}
struct Binding {
    p: P,
    message: Msg,
    bound: bool,
    held: bool,
}
impl Shortcuts {
    fn init(&mut self, p: P, name: u32) {
        self.manager = p;
        self.name = name;
        request(
            p,
            1,
            &mut [Arg {
                s: c"disc-library".as_ptr(),
            }],
        );
    }
    fn clear(&mut self) {
        for b in self.keys.drain(..) {
            dispose(b.p)
        }
    }
}
#[repr(C)]
struct HotListener(
    extern "C" fn(P, P),
    extern "C" fn(P, P, u32, *const c_char),
    extern "C" fn(P, P, *const c_char),
    extern "C" fn(P, P, u32, u32),
    extern "C" fn(P, P, u32, u32),
);
extern "C" fn bound(_: P, p: P) {
    state(|s| {
        if let Some(b) = s.shortcuts.keys.iter_mut().find(|b| b.p == p) {
            b.bound = true
        }
    });
}
extern "C" fn denied(_: P, p: P, _: u32, _: *const c_char) {
    unregister(p)
}
extern "C" fn revoked(_: P, p: P, _: *const c_char) {
    unregister(p)
}
fn unregister(p: P) {
    state(|s| {
        if let Some(i) = s.shortcuts.keys.iter().position(|b| b.p == p) {
            let b = s.shortcuts.keys.remove(i);
            if b.bound {
                s.pending.push_back(Msg {
                    id: 0x8002,
                    ..b.message
                })
            }
            dispose(p);
        }
    });
}
extern "C" fn triggered(_: P, p: P, _: u32, _: u32) {
    state(|s| {
        if let Some(b) = s
            .shortcuts
            .keys
            .iter_mut()
            .find(|b| b.p == p && b.bound && !b.held)
        {
            b.held = true;
            s.pending.push_back(b.message);
        }
    });
}
extern "C" fn released(_: P, p: P, _: u32, _: u32) {
    state(|s| {
        if let Some(b) = s.shortcuts.keys.iter_mut().find(|b| b.p == p) {
            b.held = false
        }
    });
}
static HOT: HotListener = HotListener(bound, denied, revoked, triggered, released);
pub(crate) fn sync_global_hotkeys(
    hwnd: H,
    strokes: &[disc_library::hotkey_macros::KeyStroke],
    enabled: bool,
) -> usize {
    use disc_library::hotkey_macros::Modifier::*;
    let d = state(|s| {
        let h = &mut s.shortcuts;
        h.clear();
        if !enabled || h.manager.is_null() {
            return null_mut();
        }
        for stroke in strokes {
            let Some(sym) = super::x11::key_token_to_x11_keysym(stroke.key()) else {
                continue;
            };
            let wp = super::x11::keysym_to_vk(sym as u32);
            if wp == 0 {
                continue;
            }
            let mut mask = 0;
            let mut mods = 0usize;
            for m in stroke.modifiers() {
                let (wire, local) = match m {
                    Shift => (1, 4),
                    Control => (2, 2),
                    Alt => (4, 1),
                    Super => (8, 8),
                };
                mask |= wire;
                mods |= local;
            }
            let p = wl::marshal(h.manager, 2, wl::xx_hotkey_v1(), 1, 0, &mut Arg { n: 0 });
            listen(p, &HOT);
            h.keys.push(Binding {
                p,
                bound: false,
                held: false,
                message: Msg {
                    hwnd,
                    id: 0x0312,
                    wp,
                    lp: (mods | (wp << 16)) as isize,
                },
            });
            request(p, 3, &mut [Arg { u: sym as u32 }, Arg { u: mask }]);
            request(p, 5, &mut []);
        }
        s.d
    });
    if d.is_null() || wl::roundtrip(d) < 0 {
        return 0;
    }
    state(|s| s.shortcuts.keys.iter().filter(|b| b.bound).count())
}

#[derive(Default)]
struct Input {
    manager: P,
    p: P,
    state: disc_library::text_input::TextInputState,
    sent_ops: Vec<disc_library::text_input::TextInputOp>,
}
impl Input {
    fn bind(&mut self, seat: P) {
        if self.manager.is_null() || seat.is_null() || !self.p.is_null() {
            return;
        }
        let mut args = [Arg { n: 0 }, Arg { o: seat }];
        self.p = wl::marshal(
            self.manager,
            1,
            wl::zwp_text_input_v3(),
            1,
            0,
            args.as_mut_ptr(),
        );
        listen(self.p, &INPUT);
    }
}
fn apply_ime_sync(s: &mut WState, sync: disc_library::text_input::TextInputSync) -> (bool, bool) {
    use disc_library::text_input::TextInputOp;
    if sync.reset_compose {
        s.compose.reset();
    }
    if let Some(hwnd) = sync.clear_window_events {
        s.pending
            .retain(|msg| !(msg.hwnd == hwnd && msg.id == 0x8001));
    }
    let sent_any = !sync.ops.is_empty();
    for op in sync.ops {
        if s.d.is_null() {
            s.ime.sent_ops.push(op.clone());
        }
        match op {
            TextInputOp::Enable => request(s.ime.p, 1, &mut []),
            TextInputOp::Disable => request(s.ime.p, 2, &mut []),
            TextInputOp::SetSurroundingText(surrounding) => {
                let c_text =
                    std::ffi::CString::new(surrounding.text.as_str()).unwrap_or_else(|_| {
                        std::ffi::CString::new(surrounding.text.replace('\0', " "))
                            .expect("sanitized surrounding text without NUL")
                    });
                request(
                    s.ime.p,
                    3,
                    &mut [
                        Arg { s: c_text.as_ptr() },
                        Arg {
                            i: surrounding.cursor,
                        },
                        Arg {
                            i: surrounding.anchor,
                        },
                    ],
                );
            }
            TextInputOp::SetCursorRectangle([x, y, w, h]) => request(
                s.ime.p,
                6,
                &mut [Arg { i: x }, Arg { i: y }, Arg { i: w }, Arg { i: h }],
            ),
            TextInputOp::Commit => request(s.ime.p, 7, &mut []),
        }
    }
    (sent_any, sync.preedit_changed)
}
#[repr(C)]
struct InputListener(
    extern "C" fn(P, P, P),
    extern "C" fn(P, P, P),
    extern "C" fn(P, P, *const c_char, i32, i32),
    extern "C" fn(P, P, *const c_char),
    extern "C" fn(P, P, u32, u32),
    extern "C" fn(P, P, u32),
);
extern "C" fn input_enter(_: P, _: P, surface: P) {
    let (d, sent_any) = state(|s| {
        let hwnd = s
            .wins
            .iter()
            .find(|w| w.surface == surface && !w.closed)
            .map_or(0, |w| w.hwnd);
        let sync = s.ime.state.enter(hwnd);
        let (sent_any, _) = apply_ime_sync(s, sync);
        (s.d, sent_any)
    });
    if sent_any && !d.is_null() {
        wl::flush(d);
    }
}
extern "C" fn input_leave(_: P, _: P, _: P) {
    state(|s| {
        let sync = s.ime.state.leave();
        apply_ime_sync(s, sync);
    });
}
extern "C" fn preview(_: P, _: P, text: *const c_char, start: i32, end: i32) {
    state(|s| s.ime.state.set_preview(wl::c_to_string(text), start, end));
}
extern "C" fn commit_text(_: P, _: P, text: *const c_char) {
    state(|s| s.ime.state.set_commit(wl::c_to_string(text)));
}
extern "C" fn delete_text(_: P, _: P, before: u32, after: u32) {
    state(|s| s.ime.state.set_delete(before, after));
}
extern "C" fn input_done(_: P, _: P, _: u32) {
    state(|s| {
        let Some((hwnd, before, after)) = s.ime.state.done() else {
            return;
        };
        s.compose.reset();
        s.pending.push_back(Msg {
            hwnd,
            id: 0x8001,
            wp: before as usize,
            lp: after as isize,
        });
    });
}
pub fn take_commit(hwnd: H) -> Option<String> {
    state(|s| s.ime.state.take_commit(hwnd))
}
static INPUT: InputListener = InputListener(
    input_enter,
    input_leave,
    preview,
    commit_text,
    delete_text,
    input_done,
);
pub fn editing(
    hwnd: H,
    field: Option<&str>,
    surrounding: Option<disc_library::text_input::SurroundingText>,
) -> bool {
    let (d, sent_any, preedit_changed) = state(|s| {
        let sync = s.ime.state.set_editing(hwnd, field, surrounding);
        let (sent_any, preedit_changed) = apply_ime_sync(s, sync);
        (s.d, sent_any, preedit_changed)
    });
    if sent_any && !d.is_null() {
        wl::flush(d);
    }
    preedit_changed
}
pub fn set_cursor_rectangle(hwnd: H, px_rect: Option<[i32; 4]>) {
    let (d, sent_any) = state(|s| {
        let surf_rect = px_rect.and_then(|rect| {
            let win = s.wins.iter().find(|w| w.hwnd == hwnd && !w.closed)?;
            disc_library::text_input::buffer_rect_to_surface(
                rect,
                (win.buf_w, win.buf_h),
                (win.surf_w, win.surf_h),
            )
        });
        let sync = s.ime.state.set_cursor_rect(hwnd, surf_rect);
        let (sent_any, _) = apply_ime_sync(s, sync);
        (s.d, sent_any)
    });
    if sent_any && !d.is_null() {
        wl::flush(d);
    }
}
pub fn preedit(hwnd: H) -> String {
    state(|s| s.ime.state.preedit_for(hwnd))
}

#[doc(hidden)]
pub fn test_text_input_batch(hwnd: H, before: u32, after: u32, commit: &str) -> Option<Msg> {
    let c_commit = std::ffi::CString::new(commit).expect("commit text without NUL");
    let p = null_mut();
    state(|s| {
        s.ime = Input::default();
        s.pending.clear();
        s.ime.state.enabled = true;
        s.ime.state.focus = hwnd;
    });
    delete_text(p, p, before, after);
    commit_text(p, p, c_commit.as_ptr());
    input_done(p, p, 1);
    state(|s| s.pending.pop_front())
}

#[doc(hidden)]
pub fn test_prepare_text_input_window(hwnd: H) {
    let p = null_mut();
    let surf = std::ptr::dangling_mut::<u8>().cast();
    state(|s| {
        s.ime = Input::default();
        s.pending.clear();
        s.wins.clear();
        let mut win = Win::new(hwnd);
        win.surface = surf;
        win.surf_w = 1280;
        win.surf_h = 750;
        win.buf_w = 1280;
        win.buf_h = 750;
        s.wins.push(win);
    });
    input_enter(p, p, surf);
}

#[doc(hidden)]
pub fn test_dispatch_active_text_input_batch(before: u32, after: u32, commit: &str) -> Option<Msg> {
    let c_commit = std::ffi::CString::new(commit).expect("commit text without NUL");
    let p = null_mut();
    delete_text(p, p, before, after);
    commit_text(p, p, c_commit.as_ptr());
    input_done(p, p, 1);
    state(|s| s.pending.pop_front())
}

#[doc(hidden)]
pub fn test_take_sent_ops() -> Vec<disc_library::text_input::TextInputOp> {
    state(|s| std::mem::take(&mut s.ime.sent_ops))
}

#[doc(hidden)]
pub fn test_reset_text_input_window() {
    state(|s| {
        s.wins.clear();
        s.pending.clear();
        s.ime = Input::default();
    });
}

#[cfg(test)]
mod wayland_input_tests {
    use super::*;

    fn socket_test_path(path: &std::path::Path) -> (std::path::PathBuf, Option<std::fs::File>) {
        use std::os::fd::AsRawFd;
        use std::os::unix::net::SocketAddr;

        if SocketAddr::from_pathname(path).is_ok() {
            return (path.to_path_buf(), None);
        }

        let parent = path.parent().expect("socket path has a parent directory");
        let directory = std::fs::File::open(parent).expect("open mock socket directory");
        let name = path.file_name().expect("socket path has a file name");
        let short_path = format!(
            "/proc/self/fd/{}/{}",
            directory.as_raw_fd(),
            name.to_string_lossy()
        )
        .into();
        (short_path, Some(directory))
    }

    struct TempDirectory(std::path::PathBuf);
    impl Drop for TempDirectory {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    #[test]
    fn wayland_socket_test_handles_deep_temp_directories() {
        use std::os::unix::net::{SocketAddr, UnixListener, UnixStream};

        let root = TempDirectory(std::env::temp_dir().join(format!(
            "dlw-path-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|duration| duration.as_nanos())
                .unwrap_or(0)
        )));
        let parent = root.0.join("a".repeat(70)).join("b".repeat(70));
        std::fs::create_dir_all(&parent).expect("create deep mock socket directory");
        let original_path = parent.join("input.sock");
        assert!(SocketAddr::from_pathname(&original_path).is_err());

        let (socket_path, directory_handle) = socket_test_path(&original_path);
        assert!(
            socket_path.to_string_lossy().starts_with("/proc/self/fd/"),
            "deep paths use an open directory handle: {}",
            socket_path.display()
        );
        assert!(SocketAddr::from_pathname(&socket_path).is_ok());

        let listener = UnixListener::bind(&socket_path).expect("bind deep-path mock socket");
        let client = UnixStream::connect(&socket_path).expect("connect to deep-path mock socket");
        let (server, _) = listener.accept().expect("accept deep-path mock socket");
        drop(server);
        drop(client);
        drop(listener);
        drop(directory_handle);
    }

    #[test]
    fn output_removal_keeps_other_surface_scale_and_logical_size() {
        let mut s = WState::new();
        let second = std::ptr::dangling_mut::<u8>().cast();
        s.outputs = vec![
            Output {
                name: 10,
                mode: (3840, 2160),
                scale: 2,
                ..Default::default()
            },
            Output {
                name: 11,
                proxy: second,
                mode: (2560, 1440),
                size: (2048, 1152),
                scale: 1,
                ..Default::default()
            },
        ];
        let mut first = Win::new(1);
        first.entered.push(null_mut());
        let mut other = Win::new(2);
        other.entered.push(second);
        s.wins = vec![first, other];
        s.update_bounds();
        assert_eq!(s.wins[0].output_scale, 240);
        assert_eq!(s.wins[1].output_scale, 120);
        s.remove_global(10);
        assert!(s.wins[0].entered.is_empty());
        assert_eq!(s.wins[1].screen(&s.outputs), (2048, 1152));
        assert_eq!((s.screen_w, s.screen_h), (2048, 1152));
    }
    #[test]
    fn composition_uses_locale_table() {
        let ctx = wl::safe_xkb_context_new(0);
        let mut compose = wl::Compose::new(ctx);
        // Dead acute, then e. Use a live state for the fallback path.
        let map = wl::safe_xkb_keymap_new_from_buffer(
            ctx,
            br#"xkb_keymap {
 xkb_keycodes { minimum = 8; maximum = 255; <AD03> = 26; };
 xkb_types { type "ONE_LEVEL" { modifiers = None; map[None] = Level1; }; };
 xkb_compatibility {};
 xkb_symbols { key <AD03> { [ e ] }; };
 };"#,
        );
        assert!(!map.is_null());
        let st = wl::safe_xkb_state_new(map);
        assert_eq!(compose.text(st, 26, 0xfe51), "");
        assert_eq!(compose.text(st, 26, 101), "é");
        assert_eq!(compose.text(st, 26, 101), "e");
        wl::safe_xkb_state_unref(st);
        wl::safe_xkb_keymap_unref(map);
        wl::safe_xkb_context_unref(ctx);
    }
    #[test]
    fn input_batch_is_atomic_and_leave_discards_stale_text() {
        let p = null_mut();
        state(|s| {
            s.ime = Input::default();
            s.pending.clear();
            s.ime.state.enabled = true;
            s.ime.state.focus = 9
        });
        preview(p, p, c"かな".as_ptr(), 0, 3);
        delete_text(p, p, 3, 0);
        commit_text(p, p, c"日本🍃é".as_ptr());
        state(|s| assert!(s.pending.is_empty()));
        input_done(p, p, 1);
        assert_eq!(preedit(9), "[か]な");
        input_leave(p, p, p);
        commit_text(p, p, c"stale".as_ptr());
        input_done(p, p, 2);
        state(|s| {
            assert_eq!(s.pending.pop_front().unwrap().wp, 3);
            assert!(s.pending.is_empty());
        });
        assert_eq!(take_commit(9).as_deref(), Some("日本🍃é"));
        assert!(take_commit(9).is_none());
    }
    #[test]
    fn delete_surrounding_batches_preserve_combined_backward_and_forward_lengths() {
        let p = null_mut();
        state(|s| {
            s.ime = Input::default();
            s.pending.clear();
            s.ime.state.enabled = true;
            s.ime.state.focus = 14;
        });

        // Combined backward + forward deletion
        delete_text(p, p, 4, 3);
        commit_text(p, p, c"語".as_ptr());
        input_done(p, p, 1);

        // Backward-only deletion
        delete_text(p, p, 2, 0);
        commit_text(p, p, c"é".as_ptr());
        input_done(p, p, 2);

        // Forward-only deletion with empty commit
        delete_text(p, p, 0, 5);
        input_done(p, p, 3);

        // Double-buffered delete lengths must reset to (0, 0) after done.
        commit_text(p, p, c"!".as_ptr());
        input_done(p, p, 4);

        let msgs: Vec<Msg> = state(|s| s.pending.drain(..).collect());
        assert_eq!(msgs.len(), 4);
        assert_eq!((msgs[0].id, msgs[0].wp, msgs[0].lp), (0x8001, 4, 3));
        assert_eq!((msgs[1].id, msgs[1].wp, msgs[1].lp), (0x8001, 2, 0));
        assert_eq!((msgs[2].id, msgs[2].wp, msgs[2].lp), (0x8001, 0, 5));
        assert_eq!((msgs[3].id, msgs[3].wp, msgs[3].lp), (0x8001, 0, 0));
        assert_eq!(take_commit(14).as_deref(), Some("語"));
        assert_eq!(take_commit(14).as_deref(), Some("é"));
        assert_eq!(take_commit(14).as_deref(), Some(""));
        assert_eq!(take_commit(14).as_deref(), Some("!"));
        assert!(take_commit(14).is_none());
    }
    #[test]
    fn switching_fields_in_same_window_resets_text_input_and_updates_cursor_rect() {
        use disc_library::text_input::{SurroundingText, TextInputOp};
        let p = null_mut();
        let surf = std::ptr::dangling_mut::<u8>().cast();
        state(|s| {
            s.ime = Input::default();
            s.pending.clear();
            s.wins.clear();
            let mut win = Win::new(12);
            win.surface = surf;
            win.surf_w = 1000;
            win.surf_h = 700;
            win.buf_w = 1500;
            win.buf_h = 1050;
            s.wins.push(win);
        });
        input_enter(p, p, surf);
        let search_initial = SurroundingText::from_utf8("audio", 5, 5);
        assert!(!editing(
            12,
            Some("settings:json:@search"),
            Some(search_initial.clone()),
        ));
        set_cursor_rectangle(12, Some([150, 300, 3, 39]));
        let search_selected = SurroundingText::from_utf8("audio", 5, 0);
        assert!(!editing(
            12,
            Some("settings:json:@search"),
            Some(search_selected.clone()),
        ));
        preview(p, p, c"かな".as_ptr(), 0, 3);
        commit_text(p, p, c"stale".as_ptr());
        input_done(p, p, 1);
        assert_eq!(preedit(12), "[か]な");

        // Moving to another field in the same window must clear preedit, drop stale
        // queued events/commits, and disable/commit then enable/set_surrounding_text/commit.
        let region_initial = SurroundingText::from_utf8("0,0,1920,1080", 13, 13);
        assert!(editing(
            12,
            Some("settings:json:capture.region"),
            Some(region_initial.clone()),
        ));
        assert!(preedit(12).is_empty());
        assert!(take_commit(12).is_none());
        state(|s| assert!(s.pending.is_empty()));

        set_cursor_rectangle(12, Some([300, 450, 3, 39]));
        // Identical rectangle should not re-commit.
        set_cursor_rectangle(12, Some([300, 450, 3, 39]));

        state(|s| {
            assert_eq!(
                s.ime.sent_ops,
                vec![
                    TextInputOp::Enable,
                    TextInputOp::SetSurroundingText(search_initial),
                    TextInputOp::Commit,
                    TextInputOp::SetCursorRectangle([100, 200, 2, 26]),
                    TextInputOp::Commit,
                    TextInputOp::SetSurroundingText(search_selected),
                    TextInputOp::Commit,
                    TextInputOp::Disable,
                    TextInputOp::Commit,
                    TextInputOp::Enable,
                    TextInputOp::SetSurroundingText(region_initial),
                    TextInputOp::Commit,
                    TextInputOp::SetCursorRectangle([200, 300, 2, 26]),
                    TextInputOp::Commit,
                ]
            );
            s.wins.clear();
            s.ime = Input::default();
        });
    }
    #[test]
    fn shortcut_requires_grant_and_release_and_stops_on_revocation() {
        let p = null_mut();
        state(|s| {
            s.shortcuts.keys.push(Binding {
                p,
                bound: false,
                held: false,
                message: Msg {
                    id: 0x0312,
                    ..Default::default()
                },
            })
        });
        triggered(p, p, 0, 0);
        bound(p, p);
        triggered(p, p, 1, 1);
        triggered(p, p, 2, 2);
        released(p, p, 3, 3);
        triggered(p, p, 4, 4);
        revoked(p, p, c"withdrawn".as_ptr());
        triggered(p, p, 5, 5);
        state(|s| {
            assert_eq!(
                s.pending.drain(..).map(|m| m.id).collect::<Vec<_>>(),
                [0x312, 0x312, 0x8002]
            )
        });
    }

    #[test]
    fn wayland_wire_transmits_set_surrounding_text_and_applies_combined_delete_insert() {
        use disc_library::text_input::{apply_surrounding_text_edit, SurroundingText, TextInputOp};
        use std::io::{Read, Write};
        use std::os::unix::net::{UnixListener, UnixStream};
        use std::sync::{Arc, Mutex};

        fn push_u32(buf: &mut Vec<u8>, v: u32) {
            buf.extend_from_slice(&v.to_ne_bytes());
        }
        fn push_str(buf: &mut Vec<u8>, s: &str) {
            let len = (s.len() + 1) as u32;
            push_u32(buf, len);
            buf.extend_from_slice(s.as_bytes());
            buf.push(0);
            while buf.len() % 4 != 0 {
                buf.push(0);
            }
        }
        fn write_msg(stream: &mut UnixStream, obj_id: u32, opcode: u16, payload: &[u8]) {
            let size = (8 + payload.len()) as u32;
            let mut pkt = Vec::with_capacity(size as usize);
            push_u32(&mut pkt, obj_id);
            push_u32(&mut pkt, (size << 16) | (opcode as u32));
            pkt.extend_from_slice(payload);
            stream.write_all(&pkt).unwrap();
            stream.flush().unwrap();
        }
        fn read_msg(stream: &mut UnixStream) -> Option<(u32, u16, Vec<u8>)> {
            let mut hdr = [0u8; 8];
            if stream.read_exact(&mut hdr).is_err() {
                return None;
            }
            let obj_id = u32::from_ne_bytes(hdr[0..4].try_into().unwrap());
            let word = u32::from_ne_bytes(hdr[4..8].try_into().unwrap());
            let size = (word >> 16) as usize;
            let opcode = (word & 0xffff) as u16;
            let mut payload = vec![0u8; size.saturating_sub(8)];
            if !payload.is_empty() && stream.read_exact(&mut payload).is_err() {
                return None;
            }
            Some((obj_id, opcode, payload))
        }
        fn read_u32(payload: &[u8], off: &mut usize) -> u32 {
            let v = u32::from_ne_bytes(payload[*off..*off + 4].try_into().unwrap());
            *off += 4;
            v
        }
        fn read_i32(payload: &[u8], off: &mut usize) -> i32 {
            let v = i32::from_ne_bytes(payload[*off..*off + 4].try_into().unwrap());
            *off += 4;
            v
        }
        fn read_str(payload: &[u8], off: &mut usize) -> String {
            let len = read_u32(payload, off) as usize;
            let raw = &payload[*off..*off + len.saturating_sub(1)];
            let s = String::from_utf8(raw.to_vec()).unwrap();
            *off += (len + 3) & !3;
            s
        }

        // Keep the unique mock socket name short and use an open directory
        // handle when the temp root makes the full path too long.
        struct TempSock(std::path::PathBuf);
        impl Drop for TempSock {
            fn drop(&mut self) {
                let _ = std::fs::remove_file(&self.0);
            }
        }
        let dir = TempDirectory(std::env::temp_dir().join(format!(
            "disc-library-wayland-wire-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|duration| duration.as_nanos())
                .unwrap_or(0)
        )));
        std::fs::create_dir_all(&dir.0).expect("create mock wayland socket dir");
        let sock = TempSock(dir.0.join(format!(
            "dlw{}{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|duration| duration.as_nanos() % 1_000_000)
                .unwrap_or(0)
        )));
        let (sock_path, _socket_dir) = socket_test_path(&sock.0);
        let listener = UnixListener::bind(&sock_path).expect("bind mock wayland socket");

        let received: Arc<Mutex<Vec<TextInputOp>>> = Arc::new(Mutex::new(Vec::new()));
        let received_srv = Arc::clone(&received);
        let (ime_cmd_tx, ime_cmd_rx) = std::sync::mpsc::channel::<(u32, u32, String, u32)>();

        let server = std::thread::spawn(move || {
            let (mut stream, _) = listener.accept().expect("accept wayland client");
            let mut registry_id = 0u32;
            let mut compositor_id = 0u32;
            let mut ti_mgr_id = 0u32;
            let mut surface_id = 0u32;
            let mut ti_id = 0u32;
            let mut sent_globals = false;
            let mut sent_enter = false;

            while let Some((obj_id, opcode, payload)) = read_msg(&mut stream) {
                let mut off = 0usize;
                if obj_id == 1 && opcode == 1 {
                    // wl_display.get_registry(new_id)
                    registry_id = read_u32(&payload, &mut off);
                } else if obj_id == 1 && opcode == 0 {
                    // wl_display.sync(callback)
                    let cb_id = read_u32(&payload, &mut off);
                    if registry_id != 0 && !sent_globals {
                        for (name, iface, ver) in [
                            (1u32, "wl_compositor", 4u32),
                            (2u32, "wl_seat", 5u32),
                            (3u32, "zwp_text_input_manager_v3", 1u32),
                        ] {
                            let mut p = Vec::new();
                            push_u32(&mut p, name);
                            push_str(&mut p, iface);
                            push_u32(&mut p, ver);
                            write_msg(&mut stream, registry_id, 0, &p);
                        }
                        sent_globals = true;
                    }
                    if ti_id != 0 && surface_id != 0 && !sent_enter {
                        let mut p = Vec::new();
                        push_u32(&mut p, surface_id);
                        write_msg(&mut stream, ti_id, 0, &p); // zwp_text_input_v3.enter
                        sent_enter = true;
                    }
                    while let Ok((before, after, commit, serial)) = ime_cmd_rx.try_recv() {
                        if ti_id != 0 {
                            let mut del = Vec::new();
                            push_u32(&mut del, before);
                            push_u32(&mut del, after);
                            write_msg(&mut stream, ti_id, 4, &del); // delete_surrounding_text
                            let mut com = Vec::new();
                            push_str(&mut com, &commit);
                            write_msg(&mut stream, ti_id, 3, &com); // commit_string
                            let mut done = Vec::new();
                            push_u32(&mut done, serial);
                            write_msg(&mut stream, ti_id, 5, &done); // done
                        }
                    }
                    let mut done = Vec::new();
                    push_u32(&mut done, 0);
                    write_msg(&mut stream, cb_id, 0, &done); // wl_callback.done
                    let mut del = Vec::new();
                    push_u32(&mut del, cb_id);
                    write_msg(&mut stream, 1, 1, &del); // wl_display.delete_id
                } else if obj_id == registry_id && opcode == 0 {
                    // wl_registry.bind(name, iface, version, new_id)
                    let name = read_u32(&payload, &mut off);
                    let _iface = read_str(&payload, &mut off);
                    let _ver = read_u32(&payload, &mut off);
                    let new_id = read_u32(&payload, &mut off);
                    match name {
                        1 => compositor_id = new_id,
                        3 => ti_mgr_id = new_id,
                        _ => {}
                    }
                } else if compositor_id != 0 && obj_id == compositor_id && opcode == 0 {
                    // wl_compositor.create_surface(new_id)
                    surface_id = read_u32(&payload, &mut off);
                } else if ti_mgr_id != 0 && obj_id == ti_mgr_id && opcode == 1 {
                    // zwp_text_input_manager_v3.get_text_input(new_id, seat)
                    ti_id = read_u32(&payload, &mut off);
                } else if ti_id != 0 && obj_id == ti_id {
                    let wire_op = match opcode {
                        1 => Some(TextInputOp::Enable),
                        2 => Some(TextInputOp::Disable),
                        3 => {
                            let text = read_str(&payload, &mut off);
                            let cursor = read_i32(&payload, &mut off);
                            let anchor = read_i32(&payload, &mut off);
                            Some(TextInputOp::SetSurroundingText(SurroundingText {
                                text,
                                cursor,
                                anchor,
                            }))
                        }
                        6 => {
                            let x = read_i32(&payload, &mut off);
                            let y = read_i32(&payload, &mut off);
                            let w = read_i32(&payload, &mut off);
                            let h = read_i32(&payload, &mut off);
                            Some(TextInputOp::SetCursorRectangle([x, y, w, h]))
                        }
                        7 => Some(TextInputOp::Commit),
                        _ => None,
                    };
                    if let Some(op) = wire_op {
                        received_srv.lock().unwrap().push(op);
                    }
                }
            }
        });

        let d = wl::connect(Some(sock_path.to_str().unwrap()));
        assert!(
            !d.is_null(),
            "libwayland-client must connect to mock server"
        );
        let reg = wl::display_get_registry(d);
        assert!(!reg.is_null());
        wl::add_listener(
            reg,
            &REGISTRY_LISTENER as *const wl::WlRegistryListener as *const c_void,
            cell_ptr(),
        );
        state(|s| {
            *s = WState::new();
            s.d = d;
            s.registry = reg;
        });
        assert!(wl::roundtrip(d) >= 0);

        let hwnd: H = 55;
        let surf = state(|s| {
            assert!(!s.compositor.is_null(), "wl_compositor must be bound");
            assert!(!s.ime.p.is_null(), "zwp_text_input_v3 proxy must be bound");
            let surf_iface = wl::core_interface("surface").unwrap();
            let mut args = [Arg { n: 0 }];
            let surf = wl::marshal(s.compositor, 0, surf_iface, 4, 0, args.as_mut_ptr());
            assert!(!surf.is_null());
            let mut win = Win::new(hwnd);
            win.surface = surf;
            win.surf_w = 1000;
            win.surf_h = 700;
            win.buf_w = 1000;
            win.buf_h = 700;
            s.wins.push(win);
            surf
        });
        // Deliver zwp_text_input_v3.enter(surface).
        assert!(wl::roundtrip(d) >= 0);

        // 1. Enable input on a field with multi-byte UTF-8 text.
        let s_initial = SurroundingText::from_utf8("aé🍃日z", 11, 11);
        editing(hwnd, Some("op:convert:source"), Some(s_initial.clone()));
        assert!(wl::roundtrip(d) >= 0);

        // 2. Move cursor to byte 7 ("aé🍃|日z").
        let s_mid = SurroundingText::from_utf8("aé🍃日z", 7, 7);
        editing(hwnd, Some("op:convert:source"), Some(s_mid.clone()));
        assert!(wl::roundtrip(d) >= 0);

        // 3. Change selection anchor (select-all: cursor=11, anchor=0).
        let s_sel = SurroundingText::from_utf8("aé🍃日z", 11, 0);
        editing(hwnd, Some("op:convert:source"), Some(s_sel.clone()));
        assert!(wl::roundtrip(d) >= 0);

        // 4. Server sends real wire delete_surrounding_text(4, 3) + commit_string("本") + done(1).
        ime_cmd_tx.send((4, 3, "本".into(), 1)).unwrap();
        assert!(wl::roundtrip(d) >= 0);
        let msg = state(|s| s.pending.pop_front()).expect("wire done must queue 0x8001");
        assert_eq!((msg.hwnd, msg.id, msg.wp, msg.lp), (hwnd, 0x8001, 4, 3));
        let commit = take_commit(hwnd).expect("wire commit_string must be queued");
        assert_eq!(commit, "本");
        let (after_text, after_cursor) =
            apply_surrounding_text_edit("aé🍃日z", 7, msg.wp, msg.lp as usize, &commit);
        assert_eq!(after_text, "aé本z");
        assert_eq!(after_cursor, 6);
        let s_after = SurroundingText::from_utf8(&after_text, after_cursor, after_cursor);
        editing(hwnd, Some("op:convert:source"), Some(s_after.clone()));
        assert!(wl::roundtrip(d) >= 0);

        // 5. Switch to another field in the same window, then unfocus.
        let s_other = SurroundingText::from_utf8("out.mp4", 7, 7);
        editing(hwnd, Some("op:convert:output"), Some(s_other.clone()));
        editing(hwnd, None, None);
        assert!(wl::roundtrip(d) >= 0);
        assert_eq!(wl::display_error(d), 0);

        // Clean up Wayland proxies and close socket so the server thread exits cleanly.
        let (ime_p, ime_mgr, seat, comp) = state(|s| {
            let out = (s.ime.p, s.ime.manager, s.seat, s.compositor);
            *s = WState::new();
            out
        });
        if !ime_p.is_null() {
            dispose(ime_p);
        }
        if !ime_mgr.is_null() {
            dispose(ime_mgr);
        }
        if !surf.is_null() {
            wl::destroy_proxy(surf);
        }
        if !seat.is_null() {
            wl::destroy_proxy(seat);
        }
        if !comp.is_null() {
            wl::destroy_proxy(comp);
        }
        wl::destroy_proxy(reg);
        wl::flush(d);
        wl::disconnect(d);
        server.join().expect("mock wayland server thread joined");

        let wire_ops = received.lock().unwrap().clone();
        assert_eq!(
            wire_ops,
            vec![
                TextInputOp::Enable,
                TextInputOp::SetSurroundingText(s_initial),
                TextInputOp::Commit,
                TextInputOp::SetSurroundingText(s_mid),
                TextInputOp::Commit,
                TextInputOp::SetSurroundingText(s_sel),
                TextInputOp::Commit,
                TextInputOp::SetSurroundingText(s_after),
                TextInputOp::Commit,
                TextInputOp::Disable,
                TextInputOp::Commit,
                TextInputOp::Enable,
                TextInputOp::SetSurroundingText(s_other),
                TextInputOp::Commit,
                TextInputOp::Disable,
                TextInputOp::Commit,
            ]
        );
    }
}
