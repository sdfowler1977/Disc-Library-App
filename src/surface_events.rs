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
    #[cfg(test)]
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
        #[cfg(test)]
        s.ime.sent_ops.push(op);
        match op {
            TextInputOp::Enable => request(s.ime.p, 1, &mut []),
            TextInputOp::Disable => request(s.ime.p, 2, &mut []),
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
    state(|s| {
        let hwnd = s
            .wins
            .iter()
            .find(|w| w.surface == surface && !w.closed)
            .map_or(0, |w| w.hwnd);
        let sync = s.ime.state.enter(hwnd);
        apply_ime_sync(s, sync);
    });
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
pub(crate) fn take_commit(hwnd: H) -> Option<String> {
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
pub(crate) fn editing(hwnd: H, field: Option<&str>) -> bool {
    let (d, sent_any, preedit_changed) = state(|s| {
        let sync = s.ime.state.set_editing(hwnd, field);
        let (sent_any, preedit_changed) = apply_ime_sync(s, sync);
        (s.d, sent_any, preedit_changed)
    });
    if sent_any && !d.is_null() {
        wl::flush(d);
    }
    preedit_changed
}
pub(crate) fn set_cursor_rectangle(hwnd: H, px_rect: Option<[i32; 4]>) {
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
pub(crate) fn preedit(hwnd: H) -> String {
    state(|s| s.ime.state.preedit_for(hwnd))
}

#[cfg(test)]
pub(crate) fn test_text_input_batch(hwnd: H, before: u32, after: u32, commit: &str) -> Option<Msg> {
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

#[cfg(test)]
mod wayland_input_tests {
    use super::*;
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
        use disc_library::text_input::TextInputOp;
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
        assert!(!editing(12, Some("settings:json:@search")));
        set_cursor_rectangle(12, Some([150, 300, 3, 39]));
        preview(p, p, c"かな".as_ptr(), 0, 3);
        commit_text(p, p, c"stale".as_ptr());
        input_done(p, p, 1);
        assert_eq!(preedit(12), "[か]な");

        // Moving to another field in the same window must clear preedit, drop stale
        // queued events/commits, and disable/commit then enable/commit.
        assert!(editing(12, Some("settings:json:capture.region")));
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
                    TextInputOp::Commit,
                    TextInputOp::SetCursorRectangle([100, 200, 2, 26]),
                    TextInputOp::Commit,
                    TextInputOp::Disable,
                    TextInputOp::Commit,
                    TextInputOp::Enable,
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
}
