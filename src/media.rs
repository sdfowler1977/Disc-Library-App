//! Media Foundation bridge. Local ABI declarations for the operating system's
//! source reader, H.264/AAC writer and media buffers. One COM apartment per job.
use std::{path::Path, ptr::null_mut as nil};
type R<T> = Result<T, String>;
type P = *mut std::ffi::c_void;
#[repr(C)]
#[derive(Clone, Copy, Default)]
struct G(u32, u16, u16, [u8; 8]);
const fn g(v: u128) -> G {
    G(
        (v >> 96) as u32,
        (v >> 80) as u16,
        (v >> 64) as u16,
        (v as u64).to_be_bytes(),
    )
}
const fn kind(id: u32) -> G {
    G(id, 0, 16, [128, 0, 0, 170, 0, 56, 155, 113])
}
const MAJOR: G = g(0x48eba18ef8c94687bf110a74c9f96a8f);
const SUB: G = g(0xf7e34c9a42e84714b74bcb29d72c35e5);
const SIZE: G = g(0x1652c33dd6b24012b83472030849a37d);
const RATE: G = g(0xc459a2e83d2c4e44b132fee5156c7bb0);
const PAR: G = g(0xc6376a1e8d0a4027be456d9a0ad39bb6);
const INT: G = g(0xe2724bb8e6764806b4b2a8d6efb44ccd);
const BPS: G = g(0x20332624fb0d4d9ebd0dcbf6786c102e);
const CHANNELS: G = g(0x37e48bf5645e4c5b89deada9e29b696a);
const HZ: G = g(0x5faeeae702904c319e8ac534f68d9dba);
const BITS: G = g(0xf2deb57f40fa4764aa33ed4f2d1ff669);
const BYTES: G = g(0x1aab75c8cfef451cab95ac034b8e1731);
const PROCESS: G = g(0x0f81da2cb5374672a8b2a681b17307a3);
const HW: G = g(0xa634a91c822b41b9a4944de4643612b0);
const DUR: G = g(0x6c990d33bb8e477a85980d5d96fcd88a);
const VID: G = kind(0x73646976);
const AUD: G = kind(0x73647561);
const V: u32 = 0xfffffffc;
const A: u32 = 0xfffffffd;
const ALL: u32 = 0xfffffffe;
#[link(name = "mfplat")]
extern "system" {
    fn MFStartup(ver: u32, flags: u32) -> i32;
    fn MFShutdown() -> i32;
    fn MFCreateAttributes(p: *mut P, n: u32) -> i32;
    fn MFCreateMediaType(p: *mut P) -> i32;

}
#[link(name = "mfreadwrite")]
extern "system" {
    fn MFCreateSourceReaderFromURL(w: *const u16, attr: P, p: *mut P) -> i32;
    fn MFCreateSinkWriterFromURL(w: *const u16, stream: P, attr: P, p: *mut P) -> i32;
}
#[link(name = "ole32")]
extern "system" {
    fn CoInitializeEx(a: P, f: u32) -> i32;
    fn CoUninitialize();
}
fn ck(h: i32, ctx: &str) -> R<()> {
    if h < 0 {
        Err(format!("{ctx} (Windows {h:08X})"))
    } else {
        Ok(())
    }
}
fn path(p: &Path) -> R<Vec<u16>> {
    Ok(std::path::absolute(p)
        .map_err(|e| e.to_string())?
        .to_string_lossy()
        .encode_utf16()
        .chain([0])
        .collect())
}
struct Session;
impl Session {
    fn new() -> R<Self> {
        unsafe {
            ck(CoInitializeEx(nil(), 0), "Media thread")?;
            ck(MFStartup(0x20070, 0), "Windows media services")?;
        }
        Ok(Self)
    }
}
impl Drop for Session {
    fn drop(&mut self) {
        unsafe {
            MFShutdown();
            CoUninitialize();
        }
    }
}
#[derive(Default)]
struct C(P);
macro_rules! invoke {($o:expr,$i:expr $(,$t:ty => $v:expr)*)=>{{
let ptr=$o.0;
let f:unsafe extern "system" fn(P,$($t),*)->i32=unsafe{std::mem::transmute(*(*(ptr as *const *const P)).add($i))};
unsafe{f(ptr,$($v),*)}
}}}
impl Drop for C {
    fn drop(&mut self) {
        if !self.0.is_null() {
            invoke!(self, 2);
        }
    }
}
impl C {
    fn attr() -> R<Self> {
        let mut x = C::default();
        ck(unsafe { MFCreateAttributes(&mut x.0, 4) }, "Settings")?;
        Ok(x)
    }
    fn u(&self, k: G, x: u32) -> R<()> {
        ck(invoke!(self,21,*const G=>&k,u32=>x), "Media parameter")
    }
    fn pair(&self, k: G, (a, b): (u32, u32)) -> R<()> {
        ck(
            invoke!(self,22,*const G=>&k,u64=>(a as u64)<<32|b as u64),
            "Video geometry",
        )
    }
    fn guid(&self, k: G, x: G) -> R<()> {
        ck(invoke!(self,24,*const G=>&k,*const G=>&x), "Media format")
    }
    fn ty(major: G, sub: G) -> R<Self> {
        let mut x = C::default();
        ck(unsafe { MFCreateMediaType(&mut x.0) }, "Format")?;
        x.guid(MAJOR, major)?;
        x.guid(SUB, sub)?;
        Ok(x)
    }
    fn get(&self, k: G) -> u32 {
        let mut n = 0;
        invoke!(self,7,*const G=>&k,*mut u32=>&mut n);
        n
    }
    fn ratio(&self, k: G) -> (u32, u32) {
        let mut n = 0;
        invoke!(self,8,*const G=>&k,*mut u64=>&mut n);
        ((n >> 32) as u32, n as u32)
    }
    fn id(&self, k: G) -> u32 {
        let mut id = G::default();
        invoke!(self,10,*const G=>&k,*mut G=>&mut id);
        id.0
    }
    fn reader(src: &Path) -> R<Self> {
        let mut x = C::default();
        let a = C::attr()?;
        a.u(PROCESS, 1)?;
        let w = path(src)?;
        ck(
            unsafe { MFCreateSourceReaderFromURL(w.as_ptr(), a.0, &mut x.0) },
            "Cannot open this container",
        )?;
        Ok(x)
    }
    fn current(&self, s: u32) -> R<Self> {
        let mut x = C::default();
        ck(
            invoke!(self,6,u32=>s,*mut P=>&mut x.0),
            "Stream unavailable",
        )?;
        Ok(x)
    }
    fn set(&self, s: u32, t: &C) -> R<()> {
        ck(
            invoke!(self,7,u32=>s,P=>nil(),P=>t.0),
            if s == V {
                "Cannot decode video"
            } else {
                "Cannot decode sound"
            },
        )
    }
    fn select(&self, s: u32, b: bool) -> R<()> {
        ck(invoke!(self,4,u32=>s,i32=>b as i32), "Track selection")
    }
    fn duration(&self) -> u64 {
        let mut val = [0u64; 3];
        invoke!(self,12,u32=>u32::MAX,*const G=>&DUR,*mut u64=>val.as_mut_ptr());
        val[1]
    }
    fn info(&self) -> R<Info> {
        let v = self.current(V)?;
        if matches!(v.get(g(0x5fb0fce9be5c4935a811ec838f8eed93)), 15 | 16) {
            return Err("HDR input needs a separate profile".into());
        }
        let a = self.current(A).ok();
        Ok(Info {
            size: v.ratio(SIZE),
            par: v.ratio(PAR),
            fps: v.ratio(RATE),
            ticks: self.duration(),
            video: v.id(SUB),
            audio: a.map(|t| t.id(SUB)).unwrap_or(0),
        })
    }
    fn read(&self, s: u32) -> R<(C, i64, u32)> {
        let mut x = C::default();
        let mut ts = 0;
        let mut flags = 0;
        ck(
            invoke!(self,9,u32=>s,u32=>0,P=>nil(),*mut u32=>&mut flags,*mut i64=>&mut ts,*mut P=>&mut x.0),
            "Reading media",
        )?;
        if flags & 1 != 0 {
            return Err("Decoder reported a read error".into());
        }
        Ok((x, ts, flags))
    }
    fn decode(&self) -> R<()> {
        self.select(ALL, false)?;
        self.select(V, true)?;
        self.select(A, true)?;
        self.set(V, &C::ty(VID, kind(u32::from_le_bytes(*b"NV12")))?)?;
        let t = C::ty(AUD, kind(1))?;
        t.u(CHANNELS, 2)?;
        t.u(HZ, 48000)?;
        t.u(BITS, 16)?;
        self.set(A, &t)
    }
}
#[derive(Debug, Clone, Default)]
pub struct Info {
    pub size: (u32, u32),
    pub par: (u32, u32),
    pub fps: (u32, u32),
    pub ticks: u64,
    pub video: u32,
    pub audio: u32,
}
pub fn probe(src: &Path) -> R<Info> {
    let _s = Session::new()?;
    let r = C::reader(src)?;
    let i = r.info()?;
    r.decode()?;
    for s in [V, A] {
        let mut got = false;
        for _ in 0..24 {
            let (x, _, f) = r.read(s)?;
            if !x.0.is_null() {
                got = true;
                break;
            }
            if f & 2 != 0 {
                break;
            }
        }
        if !got {
            return Err("No readable video or audio samples".into());
        }
    }
    Ok(i)
}

const FULL: G = g(0x08b845d82b744afe9d53be16d2d5ae4f);
const NV: G = kind(u32::from_le_bytes(*b"NV12"));
impl C {
    fn writer(out: &Path, hw: bool) -> R<Self> {
        let mut w = C::default();
        let a = C::attr()?;
        a.u(FULL, 1)?;
        a.u(HW, hw as u32)?;
        let p = path(out)?;
        ck(
            unsafe { MFCreateSinkWriterFromURL(p.as_ptr(), nil(), a.0, &mut w.0) },
            "Create MP4",
        )?;
        Ok(w)
    }
    fn stream(&self, t: &C, input: &C) -> R<u32> {
        let mut n = 0;
        ck(
            invoke!(self,3,P=>t.0,*mut u32=>&mut n),
            "Create output track",
        )?;
        ck(
            invoke!(self,4,u32=>n,P=>input.0,P=>nil()),
            if n == 0 {
                "H.264 encoder unavailable"
            } else {
                "AAC encoder unavailable"
            },
        )?;
        Ok(n)
    }
    fn geometry(&self, size: (u32, u32), par: (u32, u32), fps: (u32, u32)) -> R<()> {
        self.pair(SIZE, size)?;
        self.pair(PAR, par)?;
        self.pair(RATE, fps)?;
        self.u(INT, 2)
    }
    fn pixels<T>(&self, f: impl FnOnce(&mut [u8]) -> R<T>) -> R<T> {
        let mut b = C::default();
        ck(invoke!(self,41,*mut P=>&mut b.0), "Read frame")?;
        let mut len = 0;
        let mut raw: P = nil();
        ck(
            invoke!(b,3,*mut P=>&mut raw,P=>nil(),*mut u32=>&mut len),
            "Lock pixels",
        )?;
        let result = if raw.is_null() {
            Err("No pixels".into())
        } else {
            f(unsafe { std::slice::from_raw_parts_mut(raw as *mut u8, len as usize) })
        };
        invoke!(b, 4);
        result
    }
}
fn geometry(i: &Info, height: u32) -> R<((u32, u32), (u32, u32), (u32, u32))> {
    let (w, h) = i.size;
    if w < 16 || h < 16 || w > 8192 || h > 4320 {
        return Err("Unsupported picture size".into());
    }
    let par = if i.par.0 == 0 || i.par.1 == 0 {
        (1, 1)
    } else {
        i.par
    };
    let mut fps = i.fps;
    if fps.1 == 0 || fps.0 as f64 / fps.1 as f64 > 120.0 || fps.0 == 0 {
        return Err("Invalid frame rate".into());
    }
    if fps.0 > 1000000 {
        fps = (
            (fps.0 as f64 / fps.1 as f64 * 10000.0).round() as u32,
            10000,
        )
    }
    if height == 0 {
        return Ok((i.size, par, fps));
    }
    let aspect = w as f64 * par.0 as f64 / h as f64 / par.1 as f64;
    if !(0.25..=4.0).contains(&aspect) {
        return Err("Invalid aspect ratio".into());
    }
    let even = |x: f64| (x * 0.5).round() as u32 * 2;
    let oh = (height as f64).min(height as f64 * 16.0 / 9.0 / aspect);
    Ok(((even(oh * aspect), even(oh)), (1, 1), fps))
}
pub fn encode(
    src: &Path,
    out: &Path,
    height: u32,
    hw: bool,
    detail: bool,
    quality: crate::quality::Quality,
    mut progress: impl FnMut(f32) -> R<()>,
) -> R<String> {
    let _s = Session::new()?;
    let r = C::reader(src)?;
    let i = r.info()?;
    let (size, par, fps) = geometry(&i, height)?;
    r.decode()?;
    let raw = C::ty(VID, NV)?;
    raw.geometry(size, par, fps)?;
    r.set(V, &raw)?;
    let w = C::writer(out, hw)?;
    let t = C::ty(VID, kind(u32::from_le_bytes(*b"H264")))?;
    t.geometry(size, par, fps)?;
    t.u(g(0xad76a80b2d5c4e0bb37564e520137036), 100)?;
    t.u(BPS, quality.kbps(size.1, false) * 1000)?;
    let v = w.stream(&t, &r.current(V)?)?;
    let t = C::ty(AUD, kind(0x1610))?;
    t.u(CHANNELS, 2)?;
    t.u(HZ, 48000)?;
    t.u(BITS, 16)?;
    t.u(BYTES, 24000)?;
    let a = w.stream(&t, &r.current(A)?)?;
    ck(invoke!(w, 5), "Start encoder")?;
    let mut model = crate::detail::Filter::default();
    let mut done = [false; 2];
    let mut first = [None; 2];
    let mut last = [0i64; 2];
    let mut count = [0u64; 2];
    let mut zero = None;
    while !done[0] || !done[1] {
        let n = if done[0] || (!done[1] && last[1] < last[0]) {
            1
        } else {
            0
        };
        let (sample, ts, flags) = r.read([V, A][n])?;
        if flags & 2 != 0 {
            done[n] = true;
        }
        if sample.0.is_null() {
            if !done[n] && flags & 256 != 0 {
                last[n] = ts;
            }
            continue;
        }
        if flags & 32 != 0 && n == 0 && r.current(V)?.ratio(SIZE) != size {
            return Err("Frame size changed during encoding".into());
        }
        first[n].get_or_insert(ts);
        let start = *zero.get_or_insert(ts);
        let adj = (ts - start).max(0);
        if count[n] > 0 && ts < last[n] - 1_000_000 {
            return Err("Disc timestamps reset. Review title boundaries.".into());
        }
        last[n] = ts;
        count[n] += 1;
        if detail && n == 0 {
            sample.pixels(|p| model.process(p, size.0 as usize, size.1 as usize))?;
        }
        ck(invoke!(sample,36,i64=>adj), "Sync track")?;
        ck(invoke!(w,6,u32=>[v,a][n],P=>sample.0), "Encode frame")?;
        if n == 0 && count[n] % 8 == 1 {
            progress((adj as f32 / i.ticks.max(1) as f32).min(0.999))?
        }
    }
    ck(invoke!(w, 11), "Finalize MP4")?;
    drop(w);
    if count.contains(&0) || (last[0] - last[1]).abs() > 25_000_000 {
        return Err(format!("Incomplete audio or video {count:?}"));
    }
    let d = (last[0] - first[0].unwrap_or(0)) as f64 / 1e7;
    if i.ticks as f64 / 1e7 > d * 1.03 + 2.0 {
        return Err(format!("Short read. Only {d:.1} seconds decoded"));
    }
    let check = C::reader(out)?;
    let result = check.info()?;
    check.decode()?;
    if result.size != size
        || result.audio != 0x1610
        || result.video != 0x34363248
        || (result.ticks as f64 / 1e7 - d).abs() > 2.0
    {
        return Err(format!("MP4 verification failed {result:?}"));
    }
    Ok(format!(
        "{} × {}   ·   {:.1} s   ·   H.264 / AAC   ·   {} Mbps target",
        size.0,
        size.1,
        result.ticks as f64 / 1e7,
        quality.kbps(size.1, false) as f32 / 1000.
    ))
}

pub fn preview(src: &Path, mut frame: impl FnMut(Vec<u32>, i64) -> bool) -> R<()> {
    let _s = Session::new()?;
    let r = C::reader(src)?;
    let i = r.info()?;
    r.select(ALL, false)?;
    r.select(V, true)?;
    let ((w, h), par, fps) = geometry(&i, 360)?;
    let t = C::ty(VID, NV)?;
    t.geometry((w, h), par, fps)?;
    r.set(V, &t)?;
    let (w, h) = (w as usize, h as usize);
    let mut first = None;
    loop {
        let (sample, ts, f) = r.read(V)?;
        if f & 2 != 0 {
            break;
        }
        if sample.0.is_null() {
            continue;
        }
        let start = *first.get_or_insert(ts);
        let ms = (ts - start) / 10000;
        if ms > 30000 {
            break;
        }
        let mut buf = vec![0u32; 640 * 360];
        sample.pixels(|p| {
            if p.len() < w * h * 3 / 2 {
                return Err("Preview format unavailable".into());
            }
            for y in 0..h {
                for x in 0..w {
                    let c = p[y * w + x] as i32 - 16;
                    let uv = w * h + y / 2 * w + (x & !1);
                    let u = p[uv] as i32 - 128;
                    let v = p[uv + 1] as i32 - 128;
                    let k = |f: i32| ((298 * c + f + 128) >> 8).clamp(0, 255) as u32;
                    buf[(y + (360 - h) / 2) * 640 + x + (640 - w) / 2] =
                        (k(409 * v) << 16) | (k(-100 * u - 208 * v) << 8) | k(516 * u);
                }
            }
            Ok(())
        })?;
        if !frame(buf, ms) {
            break;
        }
    }
    Ok(())
}
pub fn target(i: &Info, h: u32) -> R<(u32, u32)> {
    Ok(geometry(i, h)?.0)
}
