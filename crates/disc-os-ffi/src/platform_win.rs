//! Thin Win32 window, GDI text and native shell picker. No web view or GUI framework.
#![allow(non_snake_case)]
use std::{
    path::PathBuf,
    ptr::null,
    sync::atomic::{AtomicBool, Ordering},
};
pub type H = isize;
#[repr(C)]
#[derive(Default, Clone, Copy)]
pub struct Rect {
    pub l: i32,
    pub t: i32,
    pub r: i32,
    pub b: i32,
}
#[repr(C)]
#[derive(Default)]
pub struct Msg {
    pub hwnd: H,
    pub id: u32,
    pub wp: usize,
    pub lp: isize,
    time: u32,
    x: i32,
    y: i32,
    private: u32,
}
#[repr(C)]
struct Class {
    style: u32,
    proc: unsafe extern "system" fn(H, u32, usize, H) -> H,
    cls: i32,
    wnd: i32,
    inst: H,
    icon: H,
    cursor: H,
    bg: H,
    menu: H,
    name: *const u16,
}
#[repr(C)]
#[derive(Default)]
struct Bmi {
    size: u32,
    w: i32,
    h: i32,
    planes: u16,
    bits: u16,
    rest: [u32; 7],
}
#[link(name = "user32")]
extern "system" {
    fn RegisterClassW(c: *const Class) -> u16;
    fn CreateWindowExW(
        ex: u32,
        c: *const u16,
        t: *const u16,
        s: u32,
        x: i32,
        y: i32,
        w: i32,
        h: i32,
        a: H,
        b: H,
        d: H,
        p: H,
    ) -> H;
    fn DefWindowProcW(w: H, m: u32, a: usize, b: H) -> H;
    fn ShowWindow(w: H, n: i32) -> i32;
    pub fn GetClientRect(w: H, r: *mut Rect) -> i32;
    pub fn PeekMessageW(m: *mut Msg, w: H, x: u32, y: u32, f: u32) -> i32;
    pub fn TranslateMessage(m: *const Msg) -> i32;
    pub fn DispatchMessageW(m: *const Msg) -> H;
    pub fn GetKeyState(k: i32) -> i16;
    fn GetSystemMetrics(k: i32) -> i32;
    fn GetDpiForSystem() -> u32;
    fn SetProcessDpiAwarenessContext(c: H) -> i32;
    fn LoadCursorW(i: H, n: usize) -> H;
    fn LoadIconW(i: H, n: usize) -> H;
    fn SetCursor(c: H) -> H;
    fn GetDC(w: H) -> H;
    fn ReleaseDC(w: H, d: H) -> i32;
    fn DrawTextW(d: H, t: *const u16, n: i32, r: *mut Rect, f: u32) -> i32;
    fn MessageBoxW(w: H, t: *const u16, c: *const u16, f: u32) -> i32;
    fn OpenClipboard(w: H) -> i32;
    fn CloseClipboard() -> i32;
    fn EmptyClipboard() -> i32;
    fn SetClipboardData(f: u32, h: H) -> H;
    fn GetClipboardData(f: u32) -> H;
}
#[link(name = "kernel32")]
extern "system" {
    fn GetModuleHandleW(p: *const u16) -> H;
    fn GlobalAlloc(f: u32, s: usize) -> H;
    fn GlobalLock(h: H) -> *mut u16;
    fn GlobalUnlock(h: H) -> i32;
    fn GlobalSize(h: H) -> usize;
}
#[link(name = "gdi32")]
extern "system" {
    fn CreateCompatibleDC(d: H) -> H;
    fn DeleteDC(d: H) -> i32;
    fn SelectObject(d: H, o: H) -> H;
    fn DeleteObject(o: H) -> i32;
    fn CreateDIBSection(d: H, b: *const Bmi, f: u32, p: *mut *mut u32, s: H, o: u32) -> H;
    fn BitBlt(d: H, x: i32, y: i32, w: i32, h: i32, s: H, a: i32, b: i32, r: u32) -> i32;
    fn SetBkMode(d: H, m: i32) -> i32;
    fn SetTextColor(d: H, c: u32) -> u32;
    fn GdiFlush() -> i32;
    fn CreateFontW(
        h: i32,
        w: i32,
        e: i32,
        o: i32,
        wt: i32,
        it: u32,
        un: u32,
        st: u32,
        c: u32,
        p: u32,
        k: u32,
        q: u32,
        f: u32,
        n: *const u16,
    ) -> H;
}
#[link(name = "dwmapi")]
extern "system" {
    fn DwmSetWindowAttribute(w: H, a: u32, v: *const u32, n: u32) -> i32;
}
#[link(name = "ole32")]
extern "system" {
    fn CoInitializeEx(p: *mut std::ffi::c_void, f: u32) -> i32;
    fn CoCreateInstance(c: *const u8, u: H, f: u32, i: *const u8, o: *mut H) -> i32;
    fn CoTaskMemFree(p: *mut u16);
}
pub fn wide(s: &str) -> Vec<u16> {
    s.encode_utf16().chain([0]).collect()
}
pub static QUIT: AtomicBool = AtomicBool::new(false);
unsafe extern "system" fn proc(w: H, m: u32, a: usize, b: H) -> H {
    match m {
        16 | 2 => {
            QUIT.store(true, Ordering::Relaxed);
            0
        }
        20 => 1,
        36 if b != 0 => {
            let info = b as *mut i32;
            *info.add(6) = 920;
            *info.add(7) = 610;
            0
        }
        _ => DefWindowProcW(w, m, a, b),
    }
}
pub fn confirm(w: H, msg: &str) -> bool {
    unsafe { MessageBoxW(w, wide(msg).as_ptr(), wide("Disc Library").as_ptr(), 0x134) == 6 }
}
pub fn clip(w: H, text: Option<&str>) -> String {
    unsafe {
        let mut out = String::new();
        if OpenClipboard(w) == 0 {
            return out;
        }
        if let Some(t) = text {
            let s = wide(t);
            let h = GlobalAlloc(2, s.len() * 2);
            let p = GlobalLock(h);
            if !p.is_null() {
                p.copy_from_nonoverlapping(s.as_ptr(), s.len());
                GlobalUnlock(h);
                EmptyClipboard();
                SetClipboardData(13, h);
            }
        } else {
            let h = GetClipboardData(13);
            let p = GlobalLock(h);
            if !p.is_null() {
                let v = std::slice::from_raw_parts(p, (GlobalSize(h) / 2).min(2048));
                out = String::from_utf16_lossy(
                    &v[..v.iter().position(|c| *c == 0).unwrap_or(v.len())],
                );
                GlobalUnlock(h);
            }
        }
        CloseClipboard();
        out
    }
}
pub fn cursor(hand: bool) {
    unsafe {
        SetCursor(LoadCursorW(0, if hand { 32649 } else { 32512 }));
    }
}
pub fn start(hidden: bool) -> H {
    unsafe {
        CoInitializeEx(std::ptr::null_mut(), 2);
        SetProcessDpiAwarenessContext(-4);
        if hidden {
            return 0;
        }
        let inst = GetModuleHandleW(null());
        let name = wide("DiscLibraryWindow");
        let class = Class {
            style: 3,
            proc,
            cls: 0,
            wnd: 0,
            inst,
            icon: LoadIconW(inst, 1),
            cursor: LoadCursorW(0, 32512),
            bg: 0,
            menu: 0,
            name: name.as_ptr(),
        };
        RegisterClassW(&class);
        let sw = GetSystemMetrics(0);
        let sh = GetSystemMetrics(1);
        let d = (GetDpiForSystem() as f32 / 96.0)
            .min(sw as f32 / 1320.)
            .min(sh as f32 / 900.);
        let x = (1240. * d) as i32;
        let y = (818. * d) as i32;
        let w = CreateWindowExW(
            0,
            name.as_ptr(),
            wide("Disc Library").as_ptr(),
            0xcf0000,
            (sw - x) / 2,
            (sh - y) / 2 - 15,
            x,
            y,
            0,
            0,
            inst,
            0,
        );
        DwmSetWindowAttribute(w, 20, &1, 4);
        DwmSetWindowAttribute(w, 35, &0x170e08, 4);
        ShowWindow(w, 1);
        w
    }
}
pub fn pick(w: H, folder: bool, title: &str) -> Option<PathBuf> {
    unsafe {
        let class = [
            0x9c, 0x5a, 0x1c, 0xdc, 0x8a, 0xe8, 0xde, 0x4d, 0xa5, 0xa1, 0x60, 0xf8, 0x2a, 0x20,
            0xae, 0xf7,
        ];
        let iid = [
            0x88, 0x72, 0x7c, 0xd5, 0xad, 0xd4, 0x68, 0x47, 0xbe, 0x02, 0x9d, 0x96, 0x95, 0x32,
            0xd9, 0x60,
        ];
        let mut obj = 0;
        if CoCreateInstance(class.as_ptr(), 0, 1, iid.as_ptr(), &mut obj) < 0 {
            return None;
        }
        macro_rules! call{($obj:expr,$slot:expr $(,$t:ty=>$v:expr)*)=>{{
 let f:extern "system" fn(H,$($t),*)->i32=std::mem::transmute(*(*($obj as *const *const H)).add($slot));f($obj,$($v),*)
 }}}
        let mut opts = 0u32;
        call!(obj,10,*mut u32=>&mut opts);
        let flag = if folder { 32 } else { 0x1000 };
        call!(obj,9,u32=>opts|flag|64|0x800|8);
        call!(obj,17,*const u16=>wide(title).as_ptr());
        let mut value = None;
        if call!(obj,3,H=>w) == 0 {
            let mut item = 0;
            if call!(obj,20,*mut H=>&mut item) == 0 {
                let mut p = std::ptr::null_mut();
                if call!(item,5,u32=>0x80058000,*mut *mut u16=>&mut p) == 0 && !p.is_null() {
                    let mut len = 0;
                    while *p.add(len) != 0 {
                        len += 1
                    }
                    value = Some(PathBuf::from(String::from_utf16_lossy(
                        std::slice::from_raw_parts(p, len),
                    )));
                    CoTaskMemFree(p)
                }
                call!(item, 2);
            }
        }
        call!(obj, 2);
        value
    }
}
pub struct Canvas {
    pub w: i32,
    pub h: i32,
    pub scale: f32,
    dc: H,
    bitmap: H,
    old: H,
    fonts: std::collections::HashMap<(i32, i32), H>,
    pixels: *mut u32,
}
impl Drop for Canvas {
    fn drop(&mut self) {
        unsafe {
            SelectObject(self.dc, self.old);
            DeleteDC(self.dc);
            DeleteObject(self.bitmap);
            for f in self.fonts.values() {
                DeleteObject(*f);
            }
        }
    }
}
impl Canvas {
    pub fn new(w: i32, h: i32) -> Self {
        unsafe {
            let dc = CreateCompatibleDC(0);
            let b = Bmi {
                size: 40,
                w,
                h: -h,
                planes: 1,
                bits: 32,
                ..Default::default()
            };
            let mut pixels = std::ptr::null_mut();
            let bitmap = CreateDIBSection(dc, &b, 0, &mut pixels, 0, 0);
            assert!(!pixels.is_null());
            let old = SelectObject(dc, bitmap);
            SetBkMode(dc, 1);
            Self {
                w,
                h,
                scale: (w as f32 / 1200.).min(h as f32 / 750.),
                dc,
                bitmap,
                old,
                fonts: Default::default(),
                pixels,
            }
        }
    }
    pub fn px(&self, n: i32) -> i32 {
        (n as f32 * self.scale).round() as i32
    }
    pub fn data(&mut self) -> &mut [u32] {
        unsafe { std::slice::from_raw_parts_mut(self.pixels, (self.w * self.h) as usize) }
    }
    pub fn flush(&self) {
        unsafe {
            GdiFlush();
        }
    }
    pub fn show(&self, w: H) {
        unsafe {
            let d = GetDC(w);
            BitBlt(d, 0, 0, self.w, self.h, self.dc, 0, 0, 0xcc0020);
            ReleaseDC(w, d);
        }
    }
    pub fn save(&mut self, p: &str) {
        self.flush();
        let mut b = b"BM".to_vec();
        let len = (self.w * self.h * 4) as u32;
        for v in [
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
            b.extend(v.to_le_bytes())
        }
        unsafe {
            b.extend_from_slice(std::slice::from_raw_parts(
                self.pixels as *const u8,
                len as usize,
            ))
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
            let ht = self.px(size);
            let weight = if bold { 620 } else { 400 };
            let font = *self.fonts.entry((ht, weight)).or_insert_with(|| {
                CreateFontW(
                    -ht,
                    0,
                    0,
                    0,
                    weight,
                    0,
                    0,
                    0,
                    1,
                    0,
                    0,
                    5,
                    0,
                    wide("Segoe UI").as_ptr(),
                )
            });
            let prev = SelectObject(self.dc, font);
            SetTextColor(self.dc, color.swap_bytes() >> 8);
            let mut r = Rect {
                l: self.px(x),
                t: self.px(y),
                r: self.px(x + w),
                b: self.px(y + h),
            };
            DrawTextW(
                self.dc,
                wide(s).as_ptr(),
                -1,
                &mut r,
                align | 4 | 32 | 2048 | 0x8000,
            );
            SelectObject(self.dc, prev);
            GdiFlush();
        }
    }
}

#[link(name="user32")]
extern "system" {
    fn DestroyWindow(w:H)->i32;
    fn SetForegroundWindow(w:H)->i32;
    fn SetFocus(w:H)->H;
    fn AdjustWindowRect(r:*mut Rect,style:u32,menu:i32)->i32;
}
unsafe extern "system" fn dvd_proc(w:H,m:u32,a:usize,b:H)->H{
    match m {
        16 => { QUIT.store(true,Ordering::Relaxed); 0 },
        20 => 1,
        _ => DefWindowProcW(w,m,a,b),
    }
}
pub struct DvdWindow { pub hwnd:H, pub screen:H, pub scale:f32 }
impl DvdWindow {
    pub fn create(title:&str, hidden:bool)->Result<Self,String>{
        unsafe {
            SetProcessDpiAwarenessContext(-4);
            let inst=GetModuleHandleW(null());
            let name=wide("DiscLibraryRemote");
            let class=Class{ style:3,proc:dvd_proc,cls:0,wnd:0,inst,icon:LoadIconW(inst,1),
                cursor:LoadCursorW(0,32512),bg:0,menu:0,name:name.as_ptr() };
            RegisterClassW(&class);
            let sw=GetSystemMetrics(0);
            let sh=GetSystemMetrics(1);
            let scale=(GetDpiForSystem() as f32/96.).min(sw as f32/900.).min(sh as f32/740.);
            let px=|x:i32|(x as f32*scale).round() as i32;
            let style=0x02ca0000; // WS_CLIPCHILDREN, caption, minimize and close
            let mut r=Rect{l:0,t:0,r:px(760),b:px(612)};
            AdjustWindowRect(&mut r,style,0);
            let (w,h)=(r.r-r.l,r.b-r.t);
            QUIT.store(false,Ordering::Relaxed);
            let hwnd=CreateWindowExW(0,name.as_ptr(),wide(title).as_ptr(),style,
                (sw-w)/2,(sh-h)/2,w,h,0,0,inst,0);
            if hwnd==0 { return Err("Could not open DVD controls".into()); }
            DwmSetWindowAttribute(hwnd,20,&1,4);
            DwmSetWindowAttribute(hwnd,35,&0x170e08,4);
            let screen=CreateWindowExW(0,wide("STATIC").as_ptr(),wide("").as_ptr(),
                0x56000004,px(20),px(58),px(720),px(405),hwnd,0,inst,0);
            if screen==0 {DestroyWindow(hwnd);return Err("Could not open DVD picture".into());}
            if !hidden {ShowWindow(hwnd,1);SetForegroundWindow(hwnd);SetFocus(hwnd);}
            Ok(Self{hwnd,screen,scale})
        }
    }
    pub fn focus(&self){unsafe { SetFocus(self.hwnd); }}
}
impl Drop for DvdWindow {
    fn drop(&mut self){unsafe{DestroyWindow(self.hwnd);}}
}

pub fn peek_message(m: &mut Msg) -> bool {
    // SAFETY: m is a valid writable Msg pointer; null HWND and 0..0 filter inspect the calling thread's queue with PM_REMOVE (1).
    unsafe { PeekMessageW(m, 0, 0, 0, 1) != 0 }
}
pub fn get_key_state(k: i32) -> i16 {
    // SAFETY: GetKeyState accepts any virtual-key code and takes no pointers.
    unsafe { GetKeyState(k) }
}
pub fn translate_message(m: &Msg) {
    // SAFETY: m is a valid immutable Msg pointer retrieved from PeekMessageW.
    unsafe { TranslateMessage(m); }
}
pub fn dispatch_message(m: &Msg) {
    // SAFETY: m is a valid immutable Msg pointer retrieved from PeekMessageW.
    unsafe { DispatchMessageW(m); }
}
pub fn get_client_rect(w: H) -> Rect {
    let mut r = Rect::default();
    // SAFETY: r is a valid writable Rect pointer; Win32 handles invalid HWND by returning 0 without writing out of bounds.
    unsafe { GetClientRect(w, &mut r); }
    r
}
pub fn post_key_message(hwnd: H, key: usize) -> bool {
    #[link(name = "user32")]
    extern "system" {
        fn PostMessageW(w: H, m: u32, k: usize, l: isize) -> i32;
    }
    // SAFETY: WM_KEYDOWN (0x100) takes only scalar wParam/lParam values and no pointers.
    unsafe { PostMessageW(hwnd, 0x100, key, 0) != 0 }
}
