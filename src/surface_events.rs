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
                let c_text = std::ffi::CString::new(surrounding.text.as_str()).unwrap_or_else(
                    |_| {
                        std::ffi::CString::new(surrounding.text.replace('\0', " "))
                            .expect("sanitized surrounding text without NUL")
                    },
                );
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
pub fn test_dispatch_active_text_input_batch(
    before: u32,
    after: u32,
    commit: &str,
) -> Option<Msg> {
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

