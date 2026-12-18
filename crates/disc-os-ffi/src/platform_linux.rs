//! X11/XWayland window surfaces for the shared Dazzle renderer.
//! Load desktop libraries on first use so --serve and --import work without a display.
#![allow(non_snake_case)]
use std::{
    cell::RefCell,
    collections::VecDeque,
    ffi::{c_void, CStr, CString},
    path::PathBuf,
    ptr::null_mut,
    sync::{
        atomic::{AtomicBool, Ordering},
        Once, OnceLock,
    },
};
type P = *mut c_void;
pub type H = isize;
pub static QUIT: AtomicBool = AtomicBool::new(false);
#[derive(Default)]
pub struct Rect {
    pub r: i32,
    pub b: i32,
}
#[derive(Default, Clone, Copy)]
pub struct Msg {
    pub hwnd: H,
    pub id: u32,
    pub wp: usize,
    pub lp: isize,
}
#[link(name = "dl")]
extern "C" {
    fn dlopen(n: *const i8, f: i32) -> P;
    fn dlsym(lib: P, n: *const u8) -> P;
}
fn cs(s: &str) -> CString {
    CString::new(s.replace('\0', " ")).unwrap()
}
pub unsafe fn library(s: &str) -> P {
    dlopen(cs(s).as_ptr(), 2)
}
pub unsafe fn symbol(h: P, n: *const u8) -> P {
    dlsym(h, n)
}
macro_rules! lib {
    ($f:ident,$name:literal) => {
        fn $f() -> P {
            static HND: OnceLock<usize> = OnceLock::new();
            *HND.get_or_init(|| {
                let h = unsafe { library($name) };
                assert!(!h.is_null(), concat!("Desktop requires ", $name));
                h as usize
            }) as P
        }
    };
}
lib!(xlib, "libX11.so.6");
lib!(gtk, "libgtk-3.so.0");
lib!(cairo, "libcairo.so.2");
lib!(pango, "libpangocairo-1.0.so.0");
macro_rules! api{($lib:ident,$($f:ident($($arg:ident:$t:ty),*)->$r:ty;)+)=>{$(
 unsafe fn $f($($arg:$t),*)->$r{
 static FN:OnceLock<unsafe extern "C" fn($($t),*)->$r>=OnceLock::new();
 let fp=FN.get_or_init(||{let a=symbol($lib(),concat!(stringify!($f),"\0").as_ptr());assert!(!a.is_null(),stringify!($f)); std::mem::transmute::<P,unsafe extern "C" fn($($t),*)->$r>(a)});
 fp($($arg),*)
 }
)+}}
api!(xlib,
 XInitThreads()->i32;XOpenDisplay(name:P)->P;XDefaultRootWindow(d:P)->H;XDefaultScreen(d:P)->i32;
 XDefaultVisual(d:P,s:i32)->P;XDefaultDepth(d:P,s:i32)->i32;XDefaultGC(d:P,s:i32)->P;
 XDisplayWidth(d:P,s:i32)->i32;XDisplayHeight(d:P,s:i32)->i32;
 XCreateSimpleWindow(d:P,parent:H,x:i32,y:i32,w:u32,h:u32,b:u32,bc:usize,bg:usize)->H;
 XSetWMNormalHints(d:P,w:H,hints:*const i32)->i32;
 XStoreName(d:P,w:H,name:*const i8)->i32;XSelectInput(d:P,w:H,bits:H)->i32;
 XInternAtom(d:P,name:*const i8,only:i32)->H;XSetWMProtocols(d:P,w:H,a:*mut H,n:i32)->i32;
 XMapWindow(d:P,w:H)->i32;XDestroyWindow(d:P,w:H)->i32;XFlush(d:P)->i32;
 XCreateFontCursor(d:P,shape:u32)->H;XDefineCursor(d:P,w:H,c:H)->i32;
 XPending(d:P)->i32;XNextEvent(d:P,e:*mut i64)->i32;
 XLookupString(e:*mut i64,s:*mut u8,n:i32,sym:*mut H,compose:P)->i32;
 XGetGeometry(d:P,w:H,r:*mut H,x:*mut i32,y:*mut i32,a:*mut i32,b:*mut i32,bw:*mut i32,depth:*mut i32)->i32;
 XCreateImage(d:P,vis:P,depth:u32,format:i32,offset:i32,data:P,w:u32,h:u32,pad:i32,line:i32)->P;
 XPutImage(d:P,w:H,gc:P,im:P,x:i32,y:i32,a:i32,b:i32,width:u32,height:u32)->i32;
 XDestroyImage(im:P)->i32;
);
api!(gtk,
 gtk_init_check(argc:P,argv:P)->i32;gtk_file_chooser_native_new(title:*const i8,parent:P,action:i32,accept:*const i8,cancel:*const i8)->P;
 gtk_native_dialog_run(dialog:P)->i32;gtk_file_chooser_get_filename(d:P)->*mut i8;gtk_native_dialog_destroy(d:P)->();
 gtk_dialog_run(d:P)->i32;gtk_widget_destroy(d:P)->();gtk_events_pending()->i32;gtk_main_iteration_do(block:i32)->i32;
 gtk_clipboard_get(a:P)->P;gdk_atom_intern_static_string(s:*const i8)->P;gtk_clipboard_set_text(c:P,s:*const i8,n:i32)->();gtk_clipboard_store(c:P)->();
 gtk_clipboard_wait_for_text(c:P)->*mut i8;g_free(s:P)->();g_object_unref(p:P)->();
);
api!(cairo,
 cairo_image_surface_create_for_data(data:P,fmt:i32,w:i32,h:i32,stride:i32)->P;
 cairo_surface_mark_dirty(s:P)->();cairo_surface_flush(s:P)->();cairo_create(s:P)->P;cairo_destroy(c:P)->();cairo_surface_destroy(s:P)->();
 cairo_move_to(c:P,x:f64,y:f64)->();cairo_set_source_rgb(c:P,r:f64,g:f64,b:f64)->();
);
api!(pango,
 pango_cairo_create_layout(c:P)->P;pango_cairo_show_layout(c:P,l:P)->();pango_layout_set_width(l:P,w:i32)->();
 pango_layout_set_text(l:P,s:*const i8,n:i32)->();pango_layout_set_ellipsize(l:P,e:i32)->();pango_layout_set_single_paragraph_mode(l:P,e:i32)->();
 pango_layout_set_font_description(l:P,f:P)->();pango_layout_set_alignment(l:P,a:i32)->();pango_layout_get_pixel_size(l:P,w:*mut i32,h:*mut i32)->();
 pango_font_description_from_string(s:*const i8)->P;pango_font_description_set_absolute_size(f:P,n:f64)->();pango_font_description_free(f:P)->();
);
pub fn init_threads() {
    static ONCE: Once = Once::new();
    ONCE.call_once(|| unsafe {
        XInitThreads();
    })
}
#[derive(Default)]
struct State {
    d: P,
    window: H,
    delete: H,
    ctrl: bool,
    shift: bool,
    hand: H,
    arrow: H,
    current: H,
    pending: VecDeque<Msg>,
    text: Option<Msg>,
    gtk: bool,
}
thread_local! {static STATE:RefCell<State>=RefCell::new(State::default());}
fn state<T>(f: impl FnOnce(&mut State) -> T) -> T {
    STATE.with(|s| f(&mut s.borrow_mut()))
}
unsafe fn create(title: &str, hidden: bool, menu: bool) -> Result<(H, f32), String> {
    init_threads();
    state(|s| {
        QUIT.store(false, Ordering::Relaxed);
        if s.d.is_null() {
            s.d = XOpenDisplay(null_mut())
        }
        if s.d.is_null() {
            if hidden {
                s.window = 1;
                return Ok((1, 1.));
            }
            return Err("Open Disc Library from a Linux desktop with X11 or XWayland.".into());
        }
        let d = s.d;
        let sc = XDefaultScreen(d);
        let (sw, sh) = (XDisplayWidth(d, sc), XDisplayHeight(d, sc));
        let (mw, mh) = if menu { (760., 612.) } else { (1200., 750.) };
        let scale = (((sw - 30) as f32 / mw).min((sh - 82) as f32 / mh))
            .clamp(0.4, if menu { 1.25 } else { 1.0 });
        let (w, h) = ((mw * scale).round() as i32, (mh * scale).round() as i32);
        let win = XCreateSimpleWindow(
            d,
            XDefaultRootWindow(d),
            (sw - w) / 2,
            (sh - h) / 2,
            w as _,
            h as _,
            0,
            0,
            0x080e17,
        );
        s.window = win;
        s.delete = XInternAtom(d, c"WM_DELETE_WINDOW".as_ptr(), 0);
        XSetWMProtocols(d, win, &mut s.delete, 1);
        XStoreName(d, win, cs(title).as_ptr());
        XSelectInput(d, win, 1 | 4 | 8 | 64 | 32768 | 131072);
        if menu {
            let mut hints = [0i32; 20];
            hints[0] = 16 | 32;
            hints[6..10].copy_from_slice(&[w, h, w, h]);
            XSetWMNormalHints(d, win, hints.as_ptr());
        }
        s.hand = XCreateFontCursor(d, 60);
        s.arrow = XCreateFontCursor(d, 68);
        if !hidden {
            XMapWindow(d, win);
        }
        XFlush(d);
        Ok((win, scale))
    })
}
pub fn start(hidden: bool) -> H {
    unsafe { create("Disc Library", hidden, false) }
        .unwrap_or_else(|e| {
            eprintln!("{e}");
            std::process::exit(1)
        })
        .0
}
pub struct DvdWindow {
    pub hwnd: H,
    pub screen: H,
    pub scale: f32,
}
impl DvdWindow {
    pub fn create(title: &str, hidden: bool) -> Result<Self, String> {
        unsafe {
            let (hwnd, scale) = create(title, hidden, true)?;
            let px = |n: f32| (scale * n).round() as i32;
            let screen = state(|s| {
                if s.d.is_null() {
                    return 0;
                }
                let w = XCreateSimpleWindow(
                    s.d,
                    hwnd,
                    px(20.),
                    px(58.),
                    px(720.) as _,
                    px(405.) as _,
                    0,
                    0,
                    0,
                );
                XMapWindow(s.d, w);
                XFlush(s.d);
                w
            });
            Ok(Self {
                hwnd,
                screen,
                scale,
            })
        }
    }
    pub fn focus(&self) { /* The child is a non-focusable video drawable. */
    }
}
impl Drop for DvdWindow {
    fn drop(&mut self) {
        state(|s| {
            if !s.d.is_null() {
                unsafe {
                    XDestroyWindow(s.d, self.hwnd);
                    XFlush(s.d);
                }
            }
        })
    }
}
pub unsafe fn GetClientRect(w: H, r: &mut Rect) {
    state(|s| {
        let (mut root, mut x, mut y, mut border, mut depth) = (0, 0, 0, 0, 0);
        if !s.d.is_null() {
            XGetGeometry(
                s.d,
                w,
                &mut root,
                &mut x,
                &mut y,
                &mut r.r,
                &mut r.b,
                &mut border,
                &mut depth,
            );
        }
    })
}
pub fn cursor(hand: bool) {
    state(|s| unsafe {
        let c = if hand { s.hand } else { s.arrow };
        if s.current != c {
            XDefineCursor(s.d, s.window, c);
            s.current = c;
        }
    })
}
pub unsafe fn GetKeyState(k: i32) -> i16 {
    state(|s| {
        if if k == 17 { s.ctrl } else { s.shift } {
            -1
        } else {
            0
        }
    })
}
pub unsafe fn TranslateMessage(_m: &Msg) {
    state(|s| {
        if let Some(m) = s.text.take() {
            s.pending.push_back(m)
        }
    })
}
pub unsafe fn DispatchMessageW(_m: &Msg) {
    state(|s| s.text = None)
}
#[cfg(test)]
pub fn test_key(hwnd: H, wp: usize) {
    state(|s| {
        s.pending.push_back(Msg {
            hwnd,
            id: 0x100,
            wp,
            lp: 0,
        })
    })
}
pub unsafe fn PeekMessageW(m: &mut Msg, _: H, _: u32, _: u32, _: u32) -> i32 {
    state(|s| {
        if let Some(msg) = s.pending.pop_front() {
            *m = msg;
            return 1;
        }
        if s.gtk {
            while gtk_events_pending() != 0 {
                gtk_main_iteration_do(0);
            }
        }
        if s.d.is_null() {
            return 0;
        }
        while XPending(s.d) > 0 {
            let mut e = [0i64; 24];
            XNextEvent(s.d, e.as_mut_ptr());
            *m = Msg {
                hwnd: e[4] as H,
                ..Msg::default()
            };
            s.text = None;
            match e[0] as i32 {
                2 => {
                    let mut symbol = 0;
                    let mut buf = [0u8; 32];
                    let n = XLookupString(
                        e.as_mut_ptr(),
                        buf.as_mut_ptr(),
                        32,
                        &mut symbol,
                        null_mut(),
                    );
                    s.ctrl = e[10] & 4 != 0;
                    s.shift = e[10] & 1 != 0;
                    m.id = 0x100;
                    m.wp = match symbol {
                        0xff1b => 27,
                        0xff0d | 0xff8d => 13,
                        0xff09 | 0xfe20 => 9,
                        0xff51 => 37,
                        0xff52 => 38,
                        0xff53 => 39,
                        0xff54 => 40,
                        0xff08 => 8,
                        97..=122 => symbol as usize - 32,
                        _ => symbol as usize,
                    };
                    if !s.ctrl && n > 0 && (buf[0] >= 32 || buf[0] == 8) {
                        let ch = std::str::from_utf8(&buf[..n as usize])
                            .ok()
                            .and_then(|v| v.chars().next())
                            .unwrap_or(buf[0] as char);
                        s.text = Some(Msg {
                            id: 0x102,
                            wp: ch as usize,
                            ..*m
                        })
                    }
                }
                4 | 5 | 6 => {
                    if e[0] as i32 != 6 && (e[10] >> 32) as i32 != 1 {
                        continue;
                    }
                    m.id = match e[0] as i32 {
                        4 => 0x201,
                        5 => 0x202,
                        _ => 0x200,
                    };
                    m.lp = ((e[8] & 0xffff) | ((e[8] >> 16) & 0xffff0000)) as isize;
                }
                12 => m.id = 15,
                22 => m.id = 5,
                33 if e[7] as H == s.delete => QUIT.store(true, Ordering::Relaxed),
                _ => continue,
            }
            return 1;
        }
        0
    })
}
unsafe fn desktop() -> bool {
    state(|s| {
        if !s.gtk {
            s.gtk = gtk_init_check(null_mut(), null_mut()) != 0
        }
        s.gtk
    })
}
unsafe fn take_str(p: *mut i8) -> Option<String> {
    if p.is_null() {
        return None;
    }
    let t = CStr::from_ptr(p).to_string_lossy().to_string();
    g_free(p.cast());
    Some(t)
}
pub fn pick(_: H, folder: bool, title: &str) -> Option<PathBuf> {
    unsafe {
        if !desktop() {
            return None;
        }
        let d = gtk_file_chooser_native_new(
            cs(title).as_ptr(),
            null_mut(),
            if folder { 2 } else { 0 },
            c"Choose".as_ptr(),
            c"Cancel".as_ptr(),
        );
        let p = if gtk_native_dialog_run(d) == -3 {
            take_str(gtk_file_chooser_get_filename(d)).map(PathBuf::from)
        } else {
            None
        };
        gtk_native_dialog_destroy(d);
        g_object_unref(d);
        p
    }
}
pub fn confirm(_: H, msg: &str) -> bool {
    unsafe {
        if !desktop() {
            return false;
        }
        let dialog: unsafe extern "C" fn(P, i32, i32, i32, *const i8, ...) -> P =
            std::mem::transmute(symbol(gtk(), b"gtk_message_dialog_new\0".as_ptr()));
        let d = dialog(null_mut(), 1, 2, 4, c"%s".as_ptr(), cs(msg).as_ptr());
        let ok = gtk_dialog_run(d) == -8;
        gtk_widget_destroy(d);
        ok
    }
}
pub fn clip(_: H, text: Option<&str>) -> String {
    unsafe {
        if !desktop() {
            return String::new();
        }
        let c = gtk_clipboard_get(gdk_atom_intern_static_string(c"CLIPBOARD".as_ptr()));
        if let Some(t) = text {
            gtk_clipboard_set_text(c, cs(t).as_ptr(), -1);
            gtk_clipboard_store(c);
            t.into()
        } else {
            take_str(gtk_clipboard_wait_for_text(c)).unwrap_or_default()
        }
    }
}
pub struct Canvas {
    pub w: i32,
    pub h: i32,
    pub scale: f32,
    buf: Vec<u32>,
    surface: P,
    cr: P,
}
impl Drop for Canvas {
    fn drop(&mut self) {
        unsafe {
            cairo_destroy(self.cr);
            cairo_surface_destroy(self.surface)
        }
    }
}
impl Canvas {
    pub fn new(w: i32, h: i32) -> Self {
        unsafe {
            let mut buf = vec![0u32; (w * h) as usize];
            let surface =
                cairo_image_surface_create_for_data(buf.as_mut_ptr().cast(), 1, w, h, w * 4);
            Self {
                w,
                h,
                scale: (w as f32 / 1200.).min(h as f32 / 750.),
                buf,
                surface,
                cr: cairo_create(surface),
            }
        }
    }
    pub fn px(&self, n: i32) -> i32 {
        (n as f32 * self.scale).round() as i32
    }
    pub fn data(&mut self) -> &mut [u32] {
        self.flush();
        &mut self.buf
    }
    pub fn flush(&self) {
        unsafe { cairo_surface_flush(self.surface) }
    }
    pub fn show(&self, w: H) {
        self.flush();
        state(|s| unsafe {
            if s.d.is_null() {
                return;
            }
            let d = s.d;
            let sc = XDefaultScreen(d);
            let image = XCreateImage(
                d,
                XDefaultVisual(d, sc),
                XDefaultDepth(d, sc) as _,
                2,
                0,
                self.buf.as_ptr() as P,
                self.w as _,
                self.h as _,
                32,
                self.w * 4,
            );
            if !image.is_null() {
                XPutImage(
                    d,
                    w,
                    XDefaultGC(d, sc),
                    image,
                    0,
                    0,
                    0,
                    0,
                    self.w as _,
                    self.h as _,
                );
                // XImage.data is borrowed from Vec and must not be freed by Xlib.
                *image.cast::<u8>().add(16).cast::<P>() = null_mut();
                XDestroyImage(image);
                XFlush(d);
            }
        })
    }
    pub fn save(&mut self, p: &str) {
        self.flush();
        let mut b = b"BM".to_vec();
        let len = (self.w * self.h * 4) as u32;
        for n in [
            54 + len,
            0,
            54,
            40,
            self.w as u32,
            (-self.h) as u32,
            0x00200001,
            0,
            len,
            0,
            0,
            0,
            0,
        ] {
            b.extend(n.to_le_bytes())
        }
        for pixel in &self.buf {
            b.extend(pixel.to_le_bytes())
        }
        std::fs::write(p, b).unwrap()
    }
    pub fn text(
        &mut self,
        x: i32,
        y: i32,
        w: i32,
        h: i32,
        s: &str,
        size: i32,
        bold: bool,
        color: u32,
        align: u32,
    ) {
        unsafe {
            cairo_surface_mark_dirty(self.surface);
            let layout = pango_cairo_create_layout(self.cr);
            let font = pango_font_description_from_string(if bold {
                c"Sans Bold".as_ptr()
            } else {
                c"Sans".as_ptr()
            });
            pango_font_description_set_absolute_size(font, self.px(size).max(1) as f64 * 960.);
            pango_layout_set_font_description(layout, font);
            pango_font_description_free(font);
            pango_layout_set_width(layout, self.px(w) * 1024);
            pango_layout_set_ellipsize(layout, 3);
            pango_layout_set_single_paragraph_mode(layout, 1);
            pango_layout_set_alignment(layout, align as i32);
            pango_layout_set_text(layout, cs(s).as_ptr(), -1);
            let mut th = 0;
            pango_layout_get_pixel_size(layout, null_mut(), &mut th);
            cairo_move_to(
                self.cr,
                self.px(x) as f64,
                (self.px(y) + (self.px(h) - th) / 2) as f64,
            );
            let f = |n: u32| ((color >> n) & 255) as f64 / 255.;
            cairo_set_source_rgb(self.cr, f(16), f(8), f(0));
            pango_cairo_show_layout(self.cr, layout);
            g_object_unref(layout);
            self.flush()
        }
    }
}

pub fn peek_message(m: &mut Msg) -> bool {
    // SAFETY: Delegates to the Linux event queue helper with a valid writable Msg reference.
    unsafe { PeekMessageW(m, 0, 0, 0, 1) != 0 }
}
pub fn get_key_state(k: i32) -> i16 {
    // SAFETY: Delegates to the Linux key state helper taking only a scalar key code.
    unsafe { GetKeyState(k) }
}
pub fn translate_message(m: &Msg) {
    // SAFETY: Delegates to the Linux no-op TranslateMessage shim.
    unsafe { TranslateMessage(m); }
}
pub fn dispatch_message(m: &Msg) {
    // SAFETY: Delegates to the Linux no-op DispatchMessageW shim.
    unsafe { DispatchMessageW(m); }
}
pub fn get_client_rect(w: H) -> Rect {
    let mut r = Rect::default();
    // SAFETY: Delegates to the Linux client-rect helper with a valid writable Rect reference.
    unsafe { GetClientRect(w, &mut r); }
    r
}
