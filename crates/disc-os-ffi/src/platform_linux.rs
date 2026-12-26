//! Thin safe wrappers over dynamically loaded X11, GTK, Cairo and Pango calls.
//! Windowing logic lives in src/linux_platform.rs.
//! Load desktop libraries on first use so --serve and --import work without a display.
#![allow(non_snake_case)]
use std::{
    ffi::{c_char, c_int, c_long, c_ulong, c_void, CStr, CString},
    ptr::null_mut,
    sync::OnceLock,
};
pub type P = *mut c_void;
pub type H = isize;
#[derive(Default)]
pub struct Rect {
    pub r: i32,
    pub b: i32,
}

/// The attributes a window is created with, in the layout Xlib uses.
///
/// The field order and the field widths are Xlib's own: the structure is
/// read by the X server through the X protocol, so a field that sits in the
/// wrong place would put the wrong value into the request.
#[repr(C)]
#[derive(Default)]
pub struct XSetWindowAttributes {
    pub background_pixmap: c_ulong,
    pub background_pixel: c_ulong,
    pub border_pixmap: c_ulong,
    pub border_pixel: c_ulong,
    pub bit_gravity: c_int,
    pub win_gravity: c_int,
    pub backing_store: c_int,
    pub backing_planes: c_ulong,
    pub backing_pixel: c_ulong,
    pub save_under: c_int,
    pub event_mask: c_long,
    pub do_not_propagate_mask: c_long,
    pub override_redirect: c_int,
    pub colormap: c_ulong,
    pub cursor: c_ulong,
}

/// ICCCM `XSizeHints` structure matching `<X11/Xutil.h>`.
#[repr(C)]
#[derive(Default, Clone, Copy)]
pub struct XSizeHints {
    pub flags: c_long,
    pub x: c_int,
    pub y: c_int,
    pub width: c_int,
    pub height: c_int,
    pub min_width: c_int,
    pub min_height: c_int,
    pub max_width: c_int,
    pub max_height: c_int,
    pub width_inc: c_int,
    pub height_inc: c_int,
    pub min_aspect_x: c_int,
    pub min_aspect_y: c_int,
    pub max_aspect_x: c_int,
    pub max_aspect_y: c_int,
    pub base_width: c_int,
    pub base_height: c_int,
    pub win_gravity: c_int,
}

/// `XSizeHints.flags` bits from `<X11/Xutil.h>`.
pub mod size_hints {
    use std::ffi::c_long;
    pub const US_POSITION: c_long = 1 << 0;
    pub const US_SIZE: c_long = 1 << 1;
    pub const P_POSITION: c_long = 1 << 2;
    pub const P_SIZE: c_long = 1 << 3;
    pub const P_MIN_SIZE: c_long = 1 << 4;
    pub const P_MAX_SIZE: c_long = 1 << 5;
}

/// Xlib `Visual` structure matching `<X11/Xlib.h>`.
#[repr(C)]
struct XVisual {
    ext_data: P,
    visualid: c_ulong,
    class: c_int,
    red_mask: c_ulong,
    green_mask: c_ulong,
    blue_mask: c_ulong,
    bits_per_rgb: c_int,
    map_entries: c_int,
}

/// Xlib `XImage` header prefix matching `<X11/Xlib.h>`.
#[repr(C)]
struct XImageHeader {
    width: c_int,
    height: c_int,
    xoffset: c_int,
    format: c_int,
    data: *mut u8,
    byte_order: c_int,
    bitmap_unit: c_int,
    bitmap_bit_order: c_int,
    bitmap_pad: c_int,
    depth: c_int,
    bytes_per_line: c_int,
    bits_per_pixel: c_int,
    red_mask: c_ulong,
    green_mask: c_ulong,
    blue_mask: c_ulong,
}

/// Xlib `XConfigureEvent` matching `<X11/Xlib.h>`.
#[repr(C)]
#[derive(Clone, Copy)]
struct XConfigureEvent {
    event_type: c_int,
    serial: c_ulong,
    send_event: c_int,
    display: P,
    event: c_ulong,
    window: c_ulong,
    x: c_int,
    y: c_int,
    width: c_int,
    height: c_int,
    border_width: c_int,
    above: c_ulong,
    override_redirect: c_int,
}

/// Xlib `XClientMessageEvent` (32-bit format view) matching `<X11/Xlib.h>`.
#[repr(C)]
#[derive(Clone, Copy)]
struct XClientMessageEvent {
    event_type: c_int,
    serial: c_ulong,
    send_event: c_int,
    display: P,
    window: c_ulong,
    message_type: c_ulong,
    format: c_int,
    data_l: [c_long; 5],
}

/// An Xlib colour value.
///
/// The field order and the field widths are Xlib's own: the structure is
/// handed to the X server through the X protocol, so a field that sits in
/// the wrong place would put the wrong colour into the request.
#[repr(C)]
#[derive(Default, Clone, Copy)]
pub struct XColor {
    /// The pixel the colour names.
    pub pixel: c_ulong,
    /// The red channel.
    pub red: u16,
    /// The green channel.
    pub green: u16,
    /// The blue channel.
    pub blue: u16,
    /// The channels that carry a value.
    pub flags: c_char,
    /// Padding the C structure keeps.
    pub pad: c_char,
}

/// The attribute bits of [`XSetWindowAttributes`], in Xlib's order.
pub mod cw {
    pub const BACK_PIXMAP: u64 = 1 << 0;
    pub const BACK_PIXEL: u64 = 1 << 1;
    pub const BORDER_PIXMAP: u64 = 1 << 2;
    pub const BORDER_PIXEL: u64 = 1 << 3;
    pub const BIT_GRAVITY: u64 = 1 << 4;
    pub const WIN_GRAVITY: u64 = 1 << 5;
    pub const BACKING_STORE: u64 = 1 << 6;
    pub const BACKING_PLANES: u64 = 1 << 7;
    pub const BACKING_PIXEL: u64 = 1 << 8;
    pub const OVERRIDE_REDIRECT: u64 = 1 << 9;
    pub const SAVE_UNDER: u64 = 1 << 10;
    pub const EVENT_MASK: u64 = 1 << 11;
    pub const DONT_PROPAGATE: u64 = 1 << 12;
    pub const COLORMAP: u64 = 1 << 13;
    pub const CURSOR: u64 = 1 << 14;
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
    fn dlopen(n: *const std::ffi::c_char, f: i32) -> P;
    fn dlsym(lib: P, n: *const u8) -> P;
}
fn cs(s: &str) -> CString {
    CString::new(s.replace('\0', " ")).unwrap()
}
pub(crate) unsafe fn library(s: &str) -> P {
    // SAFETY: the library name is a NUL-terminated C string; RTLD_NOW (2) is a valid flag.
    unsafe { dlopen(cs(s).as_ptr(), 2) }
}
pub(crate) unsafe fn symbol(h: P, n: *const u8) -> P {
    // SAFETY: h is a library handle returned by dlopen and n is a NUL-terminated symbol name.
    unsafe { dlsym(h, n) }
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
 XStoreName(d:P,w:H,name:*const c_char)->i32;XSelectInput(d:P,w:H,bits:H)->i32;
 XChangeProperty(d:P,w:H,property:H,prop_type:H,format:i32,mode:i32,data:*const u8,nelements:i32)->i32;
 XInternAtom(d:P,name:*const c_char,only:i32)->H;XSetWMProtocols(d:P,w:H,a:*mut H,n:i32)->i32;
 XMapWindow(d:P,w:H)->i32;XDestroyWindow(d:P,w:H)->i32;XMoveWindow(d:P,w:H,x:i32,y:i32)->i32;XResizeWindow(d:P,w:H,width:u32,height:u32)->i32;XFlush(d:P)->i32;
 XCreateFontCursor(d:P,shape:u32)->H;XDefineCursor(d:P,w:H,c:H)->i32;
 XPending(d:P)->i32;XNextEvent(d:P,e:*mut i64)->i32;
 XLookupString(e:*mut i64,s:*mut u8,n:i32,sym:*mut H,compose:P)->i32;
 XGetGeometry(d:P,w:H,r:*mut H,x:*mut i32,y:*mut i32,a:*mut i32,b:*mut i32,bw:*mut i32,depth:*mut i32)->i32;
 XCreateImage(d:P,vis:P,depth:u32,format:i32,offset:i32,data:P,w:u32,h:u32,pad:i32,line:i32)->P;
 XGetImage(d:P,drawable:H,x:i32,y:i32,width:u32,height:u32,plane_mask:c_ulong,format:i32)->P;
 XPutImage(d:P,w:H,gc:P,im:P,x:i32,y:i32,a:i32,b:i32,width:u32,height:u32)->i32;
 XDestroyImage(im:P)->i32;
 XKeysymToKeycode(d:P,ks:H)->u8;
 XGrabKey(d:P,keycode:i32,modifiers:u32,grab_window:H,owner_events:i32,pointer_mode:i32,keyboard_mode:i32)->i32;
 XUngrabKey(d:P,keycode:i32,modifiers:u32,grab_window:H)->i32;
 XGetInputFocus(d:P,focus:*mut H,revert:*mut i32)->i32;
 XSetErrorHandler(handler:Option<unsafe extern "C" fn(P,P)->i32>)->P;
 XSync(d:P,discard:i32)->i32;
 XCreatePixmapCursor(d:P,source:H,mask:H,fore:*const XColor,back:*const XColor,x:u32,y:u32)->H;
 XCreateBitmapFromData(d:P,drawable:H,data:*const u8,w:u32,h:u32)->H;
 XFreePixmap(d:P,pixmap:H)->i32;
 XFreeCursor(d:P,c:H)->i32;
 XCreateWindow(d:P,parent:H,x:i32,y:i32,w:u32,h:u32,b:u32,depth:i32,class:i32,visual:P,valuemask:c_ulong,attributes:*const XSetWindowAttributes)->H;
 XCreateColormap(d:P,w:H,visual:P,alloc:i32)->H;
 XFreeColormap(d:P,cmap:H)->i32;
 XRaiseWindow(d:P,w:H)->i32;
 XCloseDisplay(d:P)->i32;
 XGetWindowProperty(d:P,w:H,property:H,long_offset:c_long,long_length:c_long,delete:c_int,req_type:c_ulong,rtype:*mut c_ulong,format:*mut c_int,items:*mut c_ulong,bytes_after:*mut c_ulong,value:*mut P)->c_int;
 XFree(data:P)->i32;
);
api!(gtk,
 gtk_init_check(argc:P,argv:P)->i32;gtk_file_chooser_native_new(title:*const c_char,parent:P,action:i32,accept:*const c_char,cancel:*const c_char)->P;
 gtk_native_dialog_run(dialog:P)->i32;gtk_file_chooser_get_filename(d:P)->*mut c_char;gtk_native_dialog_destroy(d:P)->();
 gtk_dialog_run(d:P)->i32;gtk_widget_destroy(d:P)->();gtk_events_pending()->i32;gtk_main_iteration_do(block:i32)->i32;
 gtk_clipboard_get(a:P)->P;gdk_atom_intern_static_string(s:*const c_char)->P;gtk_clipboard_set_text(c:P,s:*const c_char,n:i32)->();gtk_clipboard_store(c:P)->();
 gtk_clipboard_wait_for_text(c:P)->*mut c_char;g_free(s:P)->();g_object_unref(p:P)->();
);
api!(cairo,
 cairo_image_surface_create_for_data(data:P,fmt:i32,w:i32,h:i32,stride:i32)->P;
 cairo_surface_mark_dirty(s:P)->();cairo_surface_flush(s:P)->();cairo_create(s:P)->P;cairo_destroy(c:P)->();cairo_surface_destroy(s:P)->();
 cairo_move_to(c:P,x:f64,y:f64)->();cairo_set_source_rgb(c:P,r:f64,g:f64,b:f64)->();
);
api!(pango,
 pango_cairo_create_layout(c:P)->P;pango_cairo_show_layout(c:P,l:P)->();pango_layout_set_width(l:P,w:i32)->();
 pango_layout_set_text(l:P,s:*const c_char,n:i32)->();pango_layout_set_ellipsize(l:P,e:i32)->();pango_layout_set_single_paragraph_mode(l:P,e:i32)->();
 pango_layout_set_font_description(l:P,f:P)->();pango_layout_set_alignment(l:P,a:i32)->();pango_layout_get_pixel_size(l:P,w:*mut i32,h:*mut i32)->();
 pango_font_description_from_string(s:*const c_char)->P;pango_font_description_set_absolute_size(f:P,n:f64)->();pango_font_description_free(f:P)->();
);

/// Safe wrapper for XInitThreads (xlib).
pub fn safe_XInitThreads() -> i32 {
    // SAFETY: arguments are forwarded unchanged from the original XInitThreads call sites; callers pass handles and buffers valid for the call.
    unsafe { XInitThreads() }
}
/// Safe wrapper for XOpenDisplay (xlib).
pub fn safe_XOpenDisplay(name:P) -> P {
    // SAFETY: arguments are forwarded unchanged from the original XOpenDisplay call sites; callers pass handles and buffers valid for the call.
    unsafe { XOpenDisplay(name) }
}
/// Safe wrapper for XDefaultRootWindow (xlib).
pub fn safe_XDefaultRootWindow(d:P) -> H {
    // SAFETY: arguments are forwarded unchanged from the original XDefaultRootWindow call sites; callers pass handles and buffers valid for the call.
    unsafe { XDefaultRootWindow(d) }
}
/// Safe wrapper for XDefaultScreen (xlib).
pub fn safe_XDefaultScreen(d:P) -> i32 {
    // SAFETY: arguments are forwarded unchanged from the original XDefaultScreen call sites; callers pass handles and buffers valid for the call.
    unsafe { XDefaultScreen(d) }
}
/// Safe wrapper for XDefaultVisual (xlib).
pub fn safe_XDefaultVisual(d:P, s:i32) -> P {
    // SAFETY: arguments are forwarded unchanged from the original XDefaultVisual call sites; callers pass handles and buffers valid for the call.
    unsafe { XDefaultVisual(d,s) }
}
/// Safe wrapper for XDefaultDepth (xlib).
pub fn safe_XDefaultDepth(d:P, s:i32) -> i32 {
    // SAFETY: arguments are forwarded unchanged from the original XDefaultDepth call sites; callers pass handles and buffers valid for the call.
    unsafe { XDefaultDepth(d,s) }
}
/// Safe wrapper for XDefaultGC (xlib).
pub fn safe_XDefaultGC(d:P, s:i32) -> P {
    // SAFETY: arguments are forwarded unchanged from the original XDefaultGC call sites; callers pass handles and buffers valid for the call.
    unsafe { XDefaultGC(d,s) }
}
/// Safe wrapper for XDisplayWidth (xlib).
pub fn safe_XDisplayWidth(d:P, s:i32) -> i32 {
    // SAFETY: arguments are forwarded unchanged from the original XDisplayWidth call sites; callers pass handles and buffers valid for the call.
    unsafe { XDisplayWidth(d,s) }
}
/// Safe wrapper for XDisplayHeight (xlib).
pub fn safe_XDisplayHeight(d:P, s:i32) -> i32 {
    // SAFETY: arguments are forwarded unchanged from the original XDisplayHeight call sites; callers pass handles and buffers valid for the call.
    unsafe { XDisplayHeight(d,s) }
}
/// Safe wrapper for XCreateSimpleWindow (xlib).
pub fn safe_XCreateSimpleWindow(d:P, parent:H, x:i32, y:i32, w:u32, h:u32, b:u32, bc:usize, bg:usize) -> H {
    // SAFETY: arguments are forwarded unchanged from the original XCreateSimpleWindow call sites; callers pass handles and buffers valid for the call.
    unsafe { XCreateSimpleWindow(d,parent,x,y,w,h,b,bc,bg) }
}
/// Safe wrapper for XSetWMNormalHints (xlib).
pub fn safe_XSetWMNormalHints(d:P, w:H, hints:*const i32) -> i32 {
    // SAFETY: arguments are forwarded unchanged from the original XSetWMNormalHints call sites; callers pass handles and buffers valid for the call.
    unsafe { XSetWMNormalHints(d,w,hints) }
}
/// Safe typed wrapper for XSetWMNormalHints using the C ABI `XSizeHints` struct.
pub fn safe_XSetWMSizeHints(d: P, w: H, hints: &XSizeHints) -> i32 {
    // SAFETY: `XSizeHints` matches `<X11/Xutil.h>` with `#[repr(C)]` layout and lives for the call.
    unsafe { XSetWMNormalHints(d, w, (hints as *const XSizeHints).cast::<i32>()) }
}
/// Safe wrapper for XMoveWindow (xlib).
pub fn safe_XMoveWindow(d: P, w: H, x: i32, y: i32) -> i32 {
    // SAFETY: d is an open X11 Display pointer and w is a live window owned by the caller.
    unsafe { XMoveWindow(d, w, x, y) }
}
/// Safe wrapper for XSync (xlib).
pub fn safe_XSync(d: P, discard: i32) -> i32 {
    // SAFETY: d is an open X11 Display pointer.
    unsafe { XSync(d, discard) }
}
/// Read `(red_mask, green_mask, blue_mask)` from an Xlib `Visual*`.
pub fn visual_rgb_masks(visual: P) -> (u64, u64, u64) {
    if visual.is_null() {
        return (0x00ff_0000, 0x0000_ff00, 0x0000_00ff);
    }
    // SAFETY: visual is a valid `Visual*` returned by `XDefaultVisual` matching `<X11/Xlib.h>`.
    let v = unsafe { &*(visual as *const XVisual) };
    if v.red_mask == 0 && v.green_mask == 0 && v.blue_mask == 0 {
        (0x00ff_0000, 0x0000_ff00, 0x0000_00ff)
    } else {
        (v.red_mask as u64, v.green_mask as u64, v.blue_mask as u64)
    }
}
/// Extract `(x, y, width, height)` from a `ConfigureNotify` XEvent buffer.
pub fn xconfigure_event_geometry(event: &[i64; 24]) -> (i32, i32, i32, i32) {
    // SAFETY: `XConfigureEvent` is smaller than `[i64; 24]` (192 bytes) and has `#[repr(C)]` layout matching `<X11/Xlib.h>`.
    let ev = unsafe { &*(event.as_ptr() as *const XConfigureEvent) };
    (ev.x, ev.y, ev.width, ev.height)
}
/// Extract the first 32-bit-format long (`data.l[0]`) from a `ClientMessage` XEvent buffer.
pub fn xclient_message_atom0(event: &[i64; 24]) -> H {
    // SAFETY: `XClientMessageEvent` is smaller than `[i64; 24]` (192 bytes) and has `#[repr(C)]` layout matching `<X11/Xlib.h>`.
    let ev = unsafe { &*(event.as_ptr() as *const XClientMessageEvent) };
    ev.data_l[0] as H
}
/// Safe wrapper for XStoreName (xlib).
pub fn safe_XStoreName(d:P, w:H, name:*const c_char) -> i32 {
    // SAFETY: arguments are forwarded unchanged from the original XStoreName call sites; callers pass handles and buffers valid for the call.
    unsafe { XStoreName(d,w,name) }
}
/// Safe wrapper for XSelectInput (xlib).
pub fn safe_XSelectInput(d:P, w:H, bits:H) -> i32 {
    // SAFETY: arguments are forwarded unchanged from the original XSelectInput call sites; callers pass handles and buffers valid for the call.
    unsafe { XSelectInput(d,w,bits) }
}
/// Safe wrapper for XChangeProperty (xlib).
pub fn safe_XChangeProperty(d:P, w:H, property:H, prop_type:H, format:i32, mode:i32, data:*const u8, nelements:i32) -> i32 {
    // SAFETY: arguments are forwarded unchanged; callers pass a valid display/window and a byte slice of length at least nelements*(format/8).
    unsafe { XChangeProperty(d, w, property, prop_type, format, mode, data, nelements) }
}
/// Safe wrapper for XInternAtom (xlib).
pub fn safe_XInternAtom(d:P, name:*const c_char, only:i32) -> H {
    // SAFETY: arguments are forwarded unchanged from the original XInternAtom call sites; callers pass handles and buffers valid for the call.
    unsafe { XInternAtom(d,name,only) }
}
/// Safe wrapper for XSetWMProtocols (xlib).
pub fn safe_XSetWMProtocols(d:P, w:H, a:*mut H, n:i32) -> i32 {
    // SAFETY: arguments are forwarded unchanged from the original XSetWMProtocols call sites; callers pass handles and buffers valid for the call.
    unsafe { XSetWMProtocols(d,w,a,n) }
}
/// Safe wrapper for XMapWindow (xlib).
pub fn safe_XMapWindow(d:P, w:H) -> i32 {
    // SAFETY: arguments are forwarded unchanged from the original XMapWindow call sites; callers pass handles and buffers valid for the call.
    unsafe { XMapWindow(d,w) }
}
/// Safe wrapper for XDestroyWindow (xlib).
pub fn safe_XDestroyWindow(d:P, w:H) -> i32 {
    // SAFETY: arguments are forwarded unchanged from the original XDestroyWindow call sites; callers pass handles and buffers valid for the call.
    unsafe { XDestroyWindow(d,w) }
}
/// Safe wrapper for XResizeWindow (xlib).
pub fn safe_XResizeWindow(d:P, w:H, width:u32, height:u32) -> i32 {
    // SAFETY: d is an open X11 Display pointer and w is a live window owned by the caller.
    unsafe { XResizeWindow(d, w, width, height) }
}
/// Safe wrapper for XFlush (xlib).
pub fn safe_XFlush(d:P) -> i32 {
    // SAFETY: arguments are forwarded unchanged from the original XFlush call sites; callers pass handles and buffers valid for the call.
    unsafe { XFlush(d) }
}
/// Safe wrapper for XCreateFontCursor (xlib).
pub fn safe_XCreateFontCursor(d:P, shape:u32) -> H {
    // SAFETY: arguments are forwarded unchanged from the original XCreateFontCursor call sites; callers pass handles and buffers valid for the call.
    unsafe { XCreateFontCursor(d,shape) }
}
/// Safe wrapper for XDefineCursor (xlib).
pub fn safe_XDefineCursor(d:P, w:H, c:H) -> i32 {
    // SAFETY: arguments are forwarded unchanged from the original XDefineCursor call sites; callers pass handles and buffers valid for the call.
    unsafe { XDefineCursor(d,w,c) }
}
/// Safe wrapper for XPending (xlib).
pub fn safe_XPending(d:P) -> i32 {
    // SAFETY: arguments are forwarded unchanged from the original XPending call sites; callers pass handles and buffers valid for the call.
    unsafe { XPending(d) }
}
/// Safe wrapper for XNextEvent (xlib).
pub fn safe_XNextEvent(d:P, e:*mut i64) -> i32 {
    // SAFETY: arguments are forwarded unchanged from the original XNextEvent call sites; callers pass handles and buffers valid for the call.
    unsafe { XNextEvent(d,e) }
}
/// Safe wrapper for XLookupString (xlib).
pub fn safe_XLookupString(e:*mut i64, s:*mut u8, n:i32, sym:*mut H, compose:P) -> i32 {
    // SAFETY: arguments are forwarded unchanged from the original XLookupString call sites; callers pass handles and buffers valid for the call.
    unsafe { XLookupString(e,s,n,sym,compose) }
}
/// Safe wrapper for XGetGeometry (xlib).
pub fn safe_XGetGeometry(d:P, w:H, r:*mut H, x:*mut i32, y:*mut i32, a:*mut i32, b:*mut i32, bw:*mut i32, depth:*mut i32) -> i32 {
    // SAFETY: arguments are forwarded unchanged from the original XGetGeometry call sites; callers pass handles and buffers valid for the call.
    unsafe { XGetGeometry(d,w,r,x,y,a,b,bw,depth) }
}
/// Safe wrapper for XCreateImage (xlib).
pub fn safe_XCreateImage(d:P, vis:P, depth:u32, format:i32, offset:i32, data:P, w:u32, h:u32, pad:i32, line:i32) -> P {
    // SAFETY: arguments are forwarded unchanged from the original XCreateImage call sites; callers pass handles and buffers valid for the call.
    unsafe { XCreateImage(d,vis,depth,format,offset,data,w,h,pad,line) }
}
/// Safe wrapper for XPutImage (xlib).
pub fn safe_XPutImage(d:P, w:H, gc:P, im:P, x:i32, y:i32, a:i32, b:i32, width:u32, height:u32) -> i32 {
    // SAFETY: arguments are forwarded unchanged from the original XPutImage call sites; callers pass handles and buffers valid for the call.
    unsafe { XPutImage(d,w,gc,im,x,y,a,b,width,height) }
}
/// Safe wrapper for XDestroyImage (xlib).
pub fn safe_XDestroyImage(im:P) -> i32 {
    // SAFETY: arguments are forwarded unchanged from the original XDestroyImage call sites; callers pass handles and buffers valid for the call.
    unsafe { XDestroyImage(im) }
}
/// Read a `(width x height)` RGB24 rectangle directly from an X11 drawable
/// (`Window` or `Pixmap`) via `XGetImage` (`ZPixmap`), unpacking pixels using
/// the `XImage`'s channel masks and byte order before destroying the `XImage`.
pub fn safe_read_drawable_rgb(
    d: P,
    drawable: H,
    x: i32,
    y: i32,
    width: u32,
    height: u32,
) -> Option<Vec<[u8; 3]>> {
    if d.is_null() || drawable == 0 || width == 0 || height == 0 {
        return None;
    }
    const ZPIXMAP: i32 = 2;
    let (img, had_err) = safe_with_nonfatal_xerror(d, || {
        // SAFETY: `d` is a live X11 display; non-fatal error handling prevents Xlib abort on BadMatch/BadWindow.
        unsafe { XGetImage(d, drawable, x, y, width, height, !0 as c_ulong, ZPIXMAP) }
    });
    if had_err || img.is_null() {
        if !img.is_null() {
            safe_XDestroyImage(img);
        }
        return None;
    }
    let result = (|| -> Option<Vec<[u8; 3]>> {
        // SAFETY: `img` is a non-null `XImage*` returned by `XGetImage` matching `XImageHeader`.
        let hdr = unsafe { &*(img as *const XImageHeader) };
        if hdr.data.is_null()
            || hdr.width < width as i32
            || hdr.height < height as i32
            || hdr.bytes_per_line <= 0
        {
            return None;
        }
        let bpp = match hdr.bits_per_pixel {
            32 => 4usize,
            24 => 3usize,
            16 => 2usize,
            _ => return None,
        };
        let stride = hdr.bytes_per_line as usize;
        let row_bytes = (width as usize).checked_mul(bpp)?;
        if stride < row_bytes {
            return None;
        }
        let (r_mask, g_mask, b_mask) =
            if hdr.red_mask == 0 && hdr.green_mask == 0 && hdr.blue_mask == 0 {
                let screen = safe_XDefaultScreen(d);
                visual_rgb_masks(safe_XDefaultVisual(d, screen))
            } else {
                (hdr.red_mask as u64, hdr.green_mask as u64, hdr.blue_mask as u64)
            };
        let extract = |pixel: u32, mask: u64| -> u8 {
            if mask == 0 {
                return 0;
            }
            let shift = mask.trailing_zeros();
            let norm = (mask >> shift) as u32;
            if norm == 0 {
                return 0;
            }
            let raw = (pixel >> shift) & norm;
            if norm == 0xff {
                raw as u8
            } else {
                ((u64::from(raw) * 255 + u64::from(norm) / 2) / u64::from(norm)) as u8
            }
        };
        let total_bytes = stride.checked_mul(height as usize)?;
        // SAFETY: `XGetImage` allocated at least `bytes_per_line * height` readable bytes at `hdr.data`.
        let raw = unsafe { std::slice::from_raw_parts(hdr.data, total_bytes) };
        let msb = hdr.byte_order != 0;
        let mut out = Vec::with_capacity((width as usize).checked_mul(height as usize)?);
        for row in 0..height as usize {
            let base = row * stride;
            for col in 0..width as usize {
                let off = base + col * bpp;
                let pixel = match bpp {
                    4 => {
                        let b = [raw[off], raw[off + 1], raw[off + 2], raw[off + 3]];
                        if msb { u32::from_be_bytes(b) } else { u32::from_le_bytes(b) }
                    }
                    3 => {
                        if msb {
                            (u32::from(raw[off]) << 16)
                                | (u32::from(raw[off + 1]) << 8)
                                | u32::from(raw[off + 2])
                        } else {
                            u32::from(raw[off])
                                | (u32::from(raw[off + 1]) << 8)
                                | (u32::from(raw[off + 2]) << 16)
                        }
                    }
                    2 => {
                        let b = [raw[off], raw[off + 1]];
                        u32::from(if msb { u16::from_be_bytes(b) } else { u16::from_le_bytes(b) })
                    }
                    _ => unreachable!(),
                };
                out.push([
                    extract(pixel, r_mask),
                    extract(pixel, g_mask),
                    extract(pixel, b_mask),
                ]);
            }
        }
        Some(out)
    })();
    safe_XDestroyImage(img);
    result
}
/// Safe wrapper for XCreatePixmapCursor (xlib).
///
/// A cursor drawn from no pixmap and no colour is the blank cursor: the
/// pointer over the window is hidden without the pointer being moved.
pub fn safe_XCreateBlankCursor(d:P, drawable:H) -> H {
    // A one-bit pixmap with no bit set is an empty shape: the server
    // draws nothing of it, so the pointer is not seen over the window.
    let blank: [u8; 1] = [0];
    // SAFETY: the display connection is the one the caller owns, and the
    // bitmap data is one byte of a one-bit pixmap the server reads during
    // the call.
    let pixmap = unsafe { XCreateBitmapFromData(d, drawable, blank.as_ptr(), 1, 1) };
    if pixmap == 0 {
        return 0;
    }
    let colour = XColor::default();
    // SAFETY: the colour pair is a live XColor the server reads during
    // the call; the pixmap is the one just created on the same display.
    let cursor = unsafe { XCreatePixmapCursor(d, pixmap, pixmap, &colour, &colour, 0, 0) };
    // SAFETY: the pixmap was created on this display and is no longer
    // needed once the cursor carries its shape.
    unsafe { XFreePixmap(d, pixmap) };
    cursor
}
/// Safe wrapper for XFreeCursor (xlib).
pub fn safe_XFreeCursor(d:P, c:H) -> i32 {
    // SAFETY: arguments are forwarded unchanged from the original XFreeCursor call sites; callers pass a display connection and a cursor they own.
    unsafe { XFreeCursor(d,c) }
}
/// Safe wrapper for XCreateWindow (xlib).
pub fn safe_XCreateWindow(d:P, parent:H, x:i32, y:i32, w:u32, h:u32, b:u32, depth:i32, class:i32, visual:P, valuemask:u64, attributes:*const XSetWindowAttributes) -> H {
    // SAFETY: arguments are forwarded unchanged from the original XCreateWindow call sites; callers pass a display connection, a parent window and an attribute block whose mask names the fields it fills.
    unsafe { XCreateWindow(d,parent,x,y,w,h,b,depth,class,visual,valuemask as c_ulong,attributes) }
}
/// Safe wrapper for XCreateColormap (xlib).
pub fn safe_XCreateColormap(d:P, w:H, visual:P, alloc:i32) -> H {
    // SAFETY: arguments are forwarded unchanged from the original XCreateColormap call sites; callers pass a display connection, a window and the visual of that window.
    unsafe { XCreateColormap(d,w,visual,alloc) }
}
/// Safe wrapper for XFreeColormap (xlib).
pub fn safe_XFreeColormap(d:P, cmap:H) -> i32 {
    // SAFETY: arguments are forwarded unchanged from the original XFreeColormap call sites; callers pass a display connection and a colormap that was made on it.
    unsafe { XFreeColormap(d,cmap) }
}
/// Safe wrapper for XRaiseWindow (xlib).
pub fn safe_XRaiseWindow(d:P, w:H) -> i32 {
    // SAFETY: arguments are forwarded unchanged from the original XRaiseWindow call sites; callers pass a display connection and a window on it.
    unsafe { XRaiseWindow(d,w) }
}
/// Safe wrapper for XCloseDisplay (xlib).
pub fn safe_XCloseDisplay(d:P) -> i32 {
    // SAFETY: arguments are forwarded unchanged from the original XCloseDisplay call sites; callers pass a display connection they own.
    unsafe { XCloseDisplay(d) }
}
/// The property a window holds, read back from the X server.
pub struct XProperty {
    /// The atoms the property holds.
    pub atoms: Vec<H>,
    /// The type the server reports for the property.
    pub kind: H,
    /// The format the server reports for the property.
    pub format: i32,
}

/// Safe wrapper for XGetWindowProperty (xlib).
pub fn safe_XGetWindowProperty(d:P, w:H, property:H, long_offset:i64, long_length:i64, delete:i32, req_type:H) -> Option<XProperty> {
    // SAFETY: the call reads a property of a window on this display into buffers this function owns; the property is freed with XFree below.
    unsafe {
        let mut value: P = null_mut();
        let mut kind: c_ulong = 0;
        let mut format: c_int = 0;
        let mut items: c_ulong = 0;
        let mut bytes_after: c_ulong = 0;
        let status = XGetWindowProperty(
            d,
            w,
            property,
            long_offset as c_long,
            long_length as c_long,
            delete,
            req_type as c_ulong,
            &mut kind,
            &mut format,
            &mut items,
            &mut bytes_after,
            &mut value,
        );
        if status != 0 || value.is_null() {
            return None;
        }
        let count = items as usize;
        let mut atoms = Vec::with_capacity(count);
        match format {
            32 => {
                for index in 0..count {
                    atoms.push(*(value as *const c_ulong).add(index) as H);
                }
            }
            16 => {
                for index in 0..count {
                    atoms.push(*(value as *const u16).add(index) as H);
                }
            }
            8 => {
                for index in 0..count {
                    atoms.push(*(value as *const u8).add(index) as H);
                }
            }
            _ => {}
        }
        XFree(value);
        Some(XProperty { atoms, kind: kind as H, format })
    }
}
/// Safe wrapper for gtk_init_check (gtk).
pub fn safe_gtk_init_check(argc:P, argv:P) -> i32 {
    // SAFETY: arguments are forwarded unchanged from the original gtk_init_check call sites; callers pass handles and buffers valid for the call.
    unsafe { gtk_init_check(argc,argv) }
}
/// Safe wrapper for gtk_file_chooser_native_new (gtk).
pub fn safe_gtk_file_chooser_native_new(title:*const c_char, parent:P, action:i32, accept:*const c_char, cancel:*const c_char) -> P {
    // SAFETY: arguments are forwarded unchanged from the original gtk_file_chooser_native_new call sites; callers pass handles and buffers valid for the call.
    unsafe { gtk_file_chooser_native_new(title,parent,action,accept,cancel) }
}
/// Safe wrapper for gtk_native_dialog_run (gtk).
pub fn safe_gtk_native_dialog_run(dialog:P) -> i32 {
    // SAFETY: arguments are forwarded unchanged from the original gtk_native_dialog_run call sites; callers pass handles and buffers valid for the call.
    unsafe { gtk_native_dialog_run(dialog) }
}
/// Safe wrapper for gtk_file_chooser_get_filename (gtk).
pub fn safe_gtk_file_chooser_get_filename(d:P) -> *mut c_char {
    // SAFETY: arguments are forwarded unchanged from the original gtk_file_chooser_get_filename call sites; callers pass handles and buffers valid for the call.
    unsafe { gtk_file_chooser_get_filename(d) }
}
/// Safe wrapper for gtk_native_dialog_destroy (gtk).
pub fn safe_gtk_native_dialog_destroy(d:P) {
    // SAFETY: arguments are forwarded unchanged from the original gtk_native_dialog_destroy call sites; callers pass handles and buffers valid for the call.
    unsafe { gtk_native_dialog_destroy(d) }
}
/// Safe wrapper for gtk_dialog_run (gtk).
pub fn safe_gtk_dialog_run(d:P) -> i32 {
    // SAFETY: arguments are forwarded unchanged from the original gtk_dialog_run call sites; callers pass handles and buffers valid for the call.
    unsafe { gtk_dialog_run(d) }
}
/// Safe wrapper for gtk_widget_destroy (gtk).
pub fn safe_gtk_widget_destroy(d:P) {
    // SAFETY: arguments are forwarded unchanged from the original gtk_widget_destroy call sites; callers pass handles and buffers valid for the call.
    unsafe { gtk_widget_destroy(d) }
}
/// Safe wrapper for gtk_events_pending (gtk).
pub fn safe_gtk_events_pending() -> i32 {
    // SAFETY: arguments are forwarded unchanged from the original gtk_events_pending call sites; callers pass handles and buffers valid for the call.
    unsafe { gtk_events_pending() }
}
/// Safe wrapper for gtk_main_iteration_do (gtk).
pub fn safe_gtk_main_iteration_do(block:i32) -> i32 {
    // SAFETY: arguments are forwarded unchanged from the original gtk_main_iteration_do call sites; callers pass handles and buffers valid for the call.
    unsafe { gtk_main_iteration_do(block) }
}
/// Safe wrapper for gtk_clipboard_get (gtk).
pub fn safe_gtk_clipboard_get(a:P) -> P {
    // SAFETY: arguments are forwarded unchanged from the original gtk_clipboard_get call sites; callers pass handles and buffers valid for the call.
    unsafe { gtk_clipboard_get(a) }
}
/// Safe wrapper for gdk_atom_intern_static_string (gtk).
pub fn safe_gdk_atom_intern_static_string(s:*const c_char) -> P {
    // SAFETY: arguments are forwarded unchanged from the original gdk_atom_intern_static_string call sites; callers pass handles and buffers valid for the call.
    unsafe { gdk_atom_intern_static_string(s) }
}
/// Safe wrapper for gtk_clipboard_set_text (gtk).
pub fn safe_gtk_clipboard_set_text(c:P, s:*const c_char, n:i32) {
    // SAFETY: arguments are forwarded unchanged from the original gtk_clipboard_set_text call sites; callers pass handles and buffers valid for the call.
    unsafe { gtk_clipboard_set_text(c,s,n) }
}
/// Safe wrapper for gtk_clipboard_store (gtk).
pub fn safe_gtk_clipboard_store(c:P) {
    // SAFETY: arguments are forwarded unchanged from the original gtk_clipboard_store call sites; callers pass handles and buffers valid for the call.
    unsafe { gtk_clipboard_store(c) }
}
/// Safe wrapper for gtk_clipboard_wait_for_text (gtk).
pub fn safe_gtk_clipboard_wait_for_text(c:P) -> *mut c_char {
    // SAFETY: arguments are forwarded unchanged from the original gtk_clipboard_wait_for_text call sites; callers pass handles and buffers valid for the call.
    unsafe { gtk_clipboard_wait_for_text(c) }
}
/// Safe wrapper for g_free (gtk).
pub fn safe_g_free(s:P) {
    // SAFETY: arguments are forwarded unchanged from the original g_free call sites; callers pass handles and buffers valid for the call.
    unsafe { g_free(s) }
}
/// Safe wrapper for g_object_unref (gtk).
pub fn safe_g_object_unref(p:P) {
    // SAFETY: arguments are forwarded unchanged from the original g_object_unref call sites; callers pass handles and buffers valid for the call.
    unsafe { g_object_unref(p) }
}
/// Safe wrapper for cairo_image_surface_create_for_data (cairo).
pub fn safe_cairo_image_surface_create_for_data(data:P, fmt:i32, w:i32, h:i32, stride:i32) -> P {
    // SAFETY: arguments are forwarded unchanged from the original cairo_image_surface_create_for_data call sites; callers pass handles and buffers valid for the call.
    unsafe { cairo_image_surface_create_for_data(data,fmt,w,h,stride) }
}
/// Safe wrapper for cairo_surface_mark_dirty (cairo).
pub fn safe_cairo_surface_mark_dirty(s:P) {
    // SAFETY: arguments are forwarded unchanged from the original cairo_surface_mark_dirty call sites; callers pass handles and buffers valid for the call.
    unsafe { cairo_surface_mark_dirty(s) }
}
/// Safe wrapper for cairo_surface_flush (cairo).
pub fn safe_cairo_surface_flush(s:P) {
    // SAFETY: arguments are forwarded unchanged from the original cairo_surface_flush call sites; callers pass handles and buffers valid for the call.
    unsafe { cairo_surface_flush(s) }
}
/// Safe wrapper for cairo_create (cairo).
pub fn safe_cairo_create(s:P) -> P {
    // SAFETY: arguments are forwarded unchanged from the original cairo_create call sites; callers pass handles and buffers valid for the call.
    unsafe { cairo_create(s) }
}
/// Safe wrapper for cairo_destroy (cairo).
pub fn safe_cairo_destroy(c:P) {
    // SAFETY: arguments are forwarded unchanged from the original cairo_destroy call sites; callers pass handles and buffers valid for the call.
    unsafe { cairo_destroy(c) }
}
/// Safe wrapper for cairo_surface_destroy (cairo).
pub fn safe_cairo_surface_destroy(s:P) {
    // SAFETY: arguments are forwarded unchanged from the original cairo_surface_destroy call sites; callers pass handles and buffers valid for the call.
    unsafe { cairo_surface_destroy(s) }
}
/// Safe wrapper for cairo_move_to (cairo).
pub fn safe_cairo_move_to(c:P, x:f64, y:f64) {
    // SAFETY: arguments are forwarded unchanged from the original cairo_move_to call sites; callers pass handles and buffers valid for the call.
    unsafe { cairo_move_to(c,x,y) }
}
/// Safe wrapper for cairo_set_source_rgb (cairo).
pub fn safe_cairo_set_source_rgb(c:P, r:f64, g:f64, b:f64) {
    // SAFETY: arguments are forwarded unchanged from the original cairo_set_source_rgb call sites; callers pass handles and buffers valid for the call.
    unsafe { cairo_set_source_rgb(c,r,g,b) }
}
/// Safe wrapper for pango_cairo_create_layout (pango).
pub fn safe_pango_cairo_create_layout(c:P) -> P {
    // SAFETY: arguments are forwarded unchanged from the original pango_cairo_create_layout call sites; callers pass handles and buffers valid for the call.
    unsafe { pango_cairo_create_layout(c) }
}
/// Safe wrapper for pango_cairo_show_layout (pango).
pub fn safe_pango_cairo_show_layout(c:P, l:P) {
    // SAFETY: arguments are forwarded unchanged from the original pango_cairo_show_layout call sites; callers pass handles and buffers valid for the call.
    unsafe { pango_cairo_show_layout(c,l) }
}
/// Safe wrapper for pango_layout_set_width (pango).
pub fn safe_pango_layout_set_width(l:P, w:i32) {
    // SAFETY: arguments are forwarded unchanged from the original pango_layout_set_width call sites; callers pass handles and buffers valid for the call.
    unsafe { pango_layout_set_width(l,w) }
}
/// Safe wrapper for pango_layout_set_text (pango).
pub fn safe_pango_layout_set_text(l:P, s:*const c_char, n:i32) {
    // SAFETY: arguments are forwarded unchanged from the original pango_layout_set_text call sites; callers pass handles and buffers valid for the call.
    unsafe { pango_layout_set_text(l,s,n) }
}
/// Safe wrapper for pango_layout_set_ellipsize (pango).
pub fn safe_pango_layout_set_ellipsize(l:P, e:i32) {
    // SAFETY: arguments are forwarded unchanged from the original pango_layout_set_ellipsize call sites; callers pass handles and buffers valid for the call.
    unsafe { pango_layout_set_ellipsize(l,e) }
}
/// Safe wrapper for pango_layout_set_single_paragraph_mode (pango).
pub fn safe_pango_layout_set_single_paragraph_mode(l:P, e:i32) {
    // SAFETY: arguments are forwarded unchanged from the original pango_layout_set_single_paragraph_mode call sites; callers pass handles and buffers valid for the call.
    unsafe { pango_layout_set_single_paragraph_mode(l,e) }
}
/// Safe wrapper for pango_layout_set_font_description (pango).
pub fn safe_pango_layout_set_font_description(l:P, f:P) {
    // SAFETY: arguments are forwarded unchanged from the original pango_layout_set_font_description call sites; callers pass handles and buffers valid for the call.
    unsafe { pango_layout_set_font_description(l,f) }
}
/// Safe wrapper for pango_layout_set_alignment (pango).
pub fn safe_pango_layout_set_alignment(l:P, a:i32) {
    // SAFETY: arguments are forwarded unchanged from the original pango_layout_set_alignment call sites; callers pass handles and buffers valid for the call.
    unsafe { pango_layout_set_alignment(l,a) }
}
/// Safe wrapper for pango_layout_get_pixel_size (pango).
pub fn safe_pango_layout_get_pixel_size(l:P, w:*mut i32, h:*mut i32) {
    // SAFETY: arguments are forwarded unchanged from the original pango_layout_get_pixel_size call sites; callers pass handles and buffers valid for the call.
    unsafe { pango_layout_get_pixel_size(l,w,h) }
}
/// Safe wrapper for pango_font_description_from_string (pango).
pub fn safe_pango_font_description_from_string(s:*const c_char) -> P {
    // SAFETY: arguments are forwarded unchanged from the original pango_font_description_from_string call sites; callers pass handles and buffers valid for the call.
    unsafe { pango_font_description_from_string(s) }
}
/// Safe wrapper for pango_font_description_set_absolute_size (pango).
pub fn safe_pango_font_description_set_absolute_size(f:P, n:f64) {
    // SAFETY: arguments are forwarded unchanged from the original pango_font_description_set_absolute_size call sites; callers pass handles and buffers valid for the call.
    unsafe { pango_font_description_set_absolute_size(f,n) }
}
/// Safe wrapper for pango_font_description_free (pango).
pub fn safe_pango_font_description_free(f:P) {
    // SAFETY: arguments are forwarded unchanged from the original pango_font_description_free call sites; callers pass handles and buffers valid for the call.
    unsafe { pango_font_description_free(f) }
}

pub fn make_cstring(s: &str) -> CString {
    CString::new(s.replace('\0', " ")).unwrap()
}

/// Initialize Xlib thread support once.
pub fn init_threads() {
    use std::sync::Once;
    static ONCE: Once = Once::new();
    ONCE.call_once(|| {
        safe_XInitThreads();
    })
}

/// Look up gtk_message_dialog_new and create a modal message dialog with the given text.
pub fn gtk_message_dialog_new_text(msg: &CString) -> P {
    // SAFETY: the symbol resolves to gtk_message_dialog_new, a variadic function called here with a "%s" format and one C string.
    unsafe {
        let dialog: unsafe extern "C" fn(P, i32, i32, i32, *const c_char, ...) -> P =
            std::mem::transmute(symbol(gtk(), b"gtk_message_dialog_new\0".as_ptr()));
        dialog(null_mut(), 1, 2, 4, c"%s".as_ptr().cast(), msg.as_ptr())
    }
}

/// Copy a NUL-terminated GLib string into a String and free it with g_free.
pub fn take_glib_string(p: *mut c_char) -> Option<String> {
    if p.is_null() {
        return None;
    }
    // SAFETY: p is a NUL-terminated string allocated by GLib/GTK and is freed exactly once with g_free.
    unsafe {
        let t = CStr::from_ptr(p.cast()).to_string_lossy().to_string();
        g_free(p.cast());
        Some(t)
    }
}

/// Detach the borrowed pixel buffer from an XImage so XDestroyImage does not free it.
pub fn ximage_detach_data(image: P) {
    // SAFETY: image is a live XImage; offset 16 holds its data pointer on the supported Linux ABIs.
    unsafe {
        *image.cast::<u8>().add(16).cast::<P>() = null_mut();
    }
}

static X11_GRAB_ERROR: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

unsafe extern "C" fn record_x11_grab_error(_d: P, _e: P) -> i32 {
    X11_GRAB_ERROR.store(true, std::sync::atomic::Ordering::Relaxed);
    0
}

/// Run an X11 operation under a temporary non-fatal error handler and sync `d`,
/// returning `(result, had_error)` so Xlib never aborts the process on `BadAlloc`
/// or `BadWindow`.
pub fn safe_with_nonfatal_xerror<T>(d: P, f: impl FnOnce() -> T) -> (T, bool) {
    static XERR_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());
    let _guard = XERR_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    X11_GRAB_ERROR.store(false, std::sync::atomic::Ordering::SeqCst);
    // SAFETY: installs a non-fatal error handler around the caller's X11 calls and restores the previous handler.
    unsafe {
        let prev = XSetErrorHandler(Some(record_x11_grab_error));
        let out = f();
        if !d.is_null() {
            XSync(d, 0);
        }
        let prev_fn = if prev.is_null() {
            None
        } else {
            Some(std::mem::transmute::<P, unsafe extern "C" fn(P, P) -> i32>(prev))
        };
        XSetErrorHandler(prev_fn);
        (out, X11_GRAB_ERROR.load(std::sync::atomic::Ordering::SeqCst))
    }
}

/// Safe wrapper for XKeysymToKeycode (xlib).
pub fn safe_XKeysymToKeycode(d: P, ks: H) -> u8 {
    // SAFETY: d is an open X11 Display pointer and ks is a KeySym scalar.
    unsafe { XKeysymToKeycode(d, ks) }
}

/// Safe wrapper for XGetInputFocus (xlib).
pub fn safe_XGetInputFocus(d: P, focus: *mut H, revert: *mut i32) -> i32 {
    // SAFETY: d is an open X11 Display pointer and out pointers address caller-owned stack variables.
    unsafe { XGetInputFocus(d, focus, revert) }
}

/// Grab a key chord on `grab_window` (typically `XDefaultRootWindow`) using
/// `XGrabKey` with `GrabModeAsync`, catching any `BadAccess` conflict safely
/// via `XSetErrorHandler` + `XSync` and returning `true` when the grab succeeded.
pub fn safe_grab_key(d: P, keycode: i32, modifiers: u32, grab_window: H) -> bool {
    if d.is_null() || keycode <= 0 {
        return false;
    }
    X11_GRAB_ERROR.store(false, std::sync::atomic::Ordering::Relaxed);
    // SAFETY: d is a live X11 Display; XSetErrorHandler swaps the process error
    // callback around XGrabKey + XSync and restores the previous handler before returning.
    unsafe {
        let prev = XSetErrorHandler(Some(record_x11_grab_error));
        XGrabKey(d, keycode, modifiers, grab_window, 1, 1, 1);
        XSync(d, 0);
        let prev_fn = if prev.is_null() {
            None
        } else {
            Some(std::mem::transmute::<P, unsafe extern "C" fn(P, P) -> i32>(prev))
        };
        XSetErrorHandler(prev_fn);
    }
    !X11_GRAB_ERROR.load(std::sync::atomic::Ordering::Relaxed)
}

/// Release a previously grabbed key chord on `grab_window` safely.
pub fn safe_ungrab_key(d: P, keycode: i32, modifiers: u32, grab_window: H) {
    if d.is_null() || keycode <= 0 {
        return;
    }
    // SAFETY: d is a live X11 Display; XUngrabKey + XSync run under a non-fatal error handler.
    unsafe {
        let prev = XSetErrorHandler(Some(record_x11_grab_error));
        XUngrabKey(d, keycode, modifiers, grab_window);
        XSync(d, 0);
        let prev_fn = if prev.is_null() {
            None
        } else {
            Some(std::mem::transmute::<P, unsafe extern "C" fn(P, P) -> i32>(prev))
        };
        XSetErrorHandler(prev_fn);
    }
}

/// Convert a canonical filesystem path into a percent-encoded `file://` URI.
pub fn path_to_file_uri(path: &std::path::Path) -> String {
    let raw = path.to_string_lossy();
    let mut uri = String::with_capacity(raw.len() + 16);
    uri.push_str("file://");
    for &b in raw.as_bytes() {
        let safe = b.is_ascii_alphanumeric() || matches!(b, b'/' | b'-' | b'_' | b'.' | b'~');
        if safe {
            uri.push(b as char);
        } else {
            uri.push_str(&format!("%{b:02X}"));
        }
    }
    uri
}

/// Open a local folder in the desktop file manager via dynamically loaded OS
/// desktop libraries (`libgio-2.0.so.0` `g_app_info_launch_default_for_uri` or
/// `libgtk-3.so.0` `gtk_show_uri_on_window`) without spawning external programs.
pub fn shell_open_folder(path: &std::path::Path) -> Result<(), String> {
    if !path.is_dir() {
        return Err("Choose a connected movie folder first".into());
    }
    let canon = path
        .canonicalize()
        .map_err(|e| format!("Cannot resolve folder {}: {e}", path.display()))?;
    let uri = CString::new(path_to_file_uri(&canon))
        .map_err(|_| "Folder path contains an interior NUL byte".to_owned())?;

    // Try GIO (`libgio-2.0.so.0`) first, which launches the desktop default handler
    // directly without needing an active GTK window.
    // SAFETY: `dlopen`/`dlsym` probe standard Linux desktop libraries; null checks guard missing libs/symbols.
    unsafe {
        let gio = library("libgio-2.0.so.0");
        if !gio.is_null() {
            let sym = dlsym(gio, b"g_app_info_launch_default_for_uri\0".as_ptr());
            if !sym.is_null() {
                let launch: unsafe extern "C" fn(*const c_char, P, *mut P) -> c_int =
                    std::mem::transmute(sym);
                let mut err: P = null_mut();
                let ok = launch(uri.as_ptr(), null_mut(), &mut err);
                if ok != 0 {
                    return Ok(());
                }
                if !err.is_null() {
                    let g_error_free = dlsym(gio, b"g_error_free\0".as_ptr());
                    if !g_error_free.is_null() {
                        let free_fn: unsafe extern "C" fn(P) = std::mem::transmute(g_error_free);
                        free_fn(err);
                    }
                }
            }
        }

        // Fallback: GTK3 `gtk_show_uri_on_window(NULL, uri, 0, &err)`.
        let gtk_lib = library("libgtk-3.so.0");
        if !gtk_lib.is_null() {
            let sym = dlsym(gtk_lib, b"gtk_show_uri_on_window\0".as_ptr());
            if !sym.is_null() {
                let show: unsafe extern "C" fn(P, *const c_char, u32, *mut P) -> c_int =
                    std::mem::transmute(sym);
                let mut err: P = null_mut();
                let ok = show(null_mut(), uri.as_ptr(), 0, &mut err);
                if ok != 0 {
                    return Ok(());
                }
                if !err.is_null() {
                    let g_error_free = dlsym(gtk_lib, b"g_error_free\0".as_ptr());
                    if !g_error_free.is_null() {
                        let free_fn: unsafe extern "C" fn(P) = std::mem::transmute(g_error_free);
                        free_fn(err);
                    }
                }
            }
        }
    }
    Err(format!(
        "Desktop URI handler unavailable for {}",
        canon.display()
    ))
}

#[cfg(test)]
mod x11_abi_tests {
    use super::*;
    use std::mem::{offset_of, size_of};

    #[cfg(target_pointer_width = "64")]
    #[test]
    fn xsetwindowattributes_matches_lp64_xlib_abi() {
        assert_eq!(size_of::<XSetWindowAttributes>(), 112);
        assert_eq!(offset_of!(XSetWindowAttributes, background_pixmap), 0);
        assert_eq!(offset_of!(XSetWindowAttributes, background_pixel), 8);
        assert_eq!(offset_of!(XSetWindowAttributes, border_pixmap), 16);
        assert_eq!(offset_of!(XSetWindowAttributes, border_pixel), 24);
        assert_eq!(offset_of!(XSetWindowAttributes, bit_gravity), 32);
        assert_eq!(offset_of!(XSetWindowAttributes, win_gravity), 36);
        assert_eq!(offset_of!(XSetWindowAttributes, backing_store), 40);
        assert_eq!(offset_of!(XSetWindowAttributes, backing_planes), 48);
        assert_eq!(offset_of!(XSetWindowAttributes, backing_pixel), 56);
        assert_eq!(offset_of!(XSetWindowAttributes, save_under), 64);
        assert_eq!(offset_of!(XSetWindowAttributes, event_mask), 72);
        assert_eq!(offset_of!(XSetWindowAttributes, do_not_propagate_mask), 80);
        assert_eq!(offset_of!(XSetWindowAttributes, override_redirect), 88);
        assert_eq!(offset_of!(XSetWindowAttributes, colormap), 96);
        assert_eq!(offset_of!(XSetWindowAttributes, cursor), 104);
        assert_eq!(size_of::<XSizeHints>(), 80);
        assert_eq!(offset_of!(XImageHeader, data), 16);
        assert_eq!(offset_of!(XImageHeader, bytes_per_line), 44);
        assert_eq!(offset_of!(XImageHeader, bits_per_pixel), 48);
        assert_eq!(offset_of!(XImageHeader, red_mask), 56);
        assert_eq!(offset_of!(XImageHeader, green_mask), 64);
        assert_eq!(offset_of!(XImageHeader, blue_mask), 72);
    }
}
