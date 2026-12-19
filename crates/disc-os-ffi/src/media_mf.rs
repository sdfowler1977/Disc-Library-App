//! Media Foundation bridge. Local ABI declarations for the operating system's
//! source reader, H.264/AAC writer and media buffers. One COM apartment per job.
use std::{path::Path, ptr::null_mut as nil};
type R<T> = Result<T, String>;
type P = *mut std::ffi::c_void;
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct G(u32, u16, u16, [u8; 8]);
pub const fn g(v: u128) -> G {
    G(
        (v >> 96) as u32,
        (v >> 80) as u16,
        (v >> 64) as u16,
        (v as u64).to_be_bytes(),
    )
}
pub const fn kind(id: u32) -> G {
    G(id, 0, 16, [128, 0, 0, 170, 0, 56, 155, 113])
}
pub const MAJOR: G = g(0x48eba18ef8c94687bf110a74c9f96a8f);
pub const SUB: G = g(0xf7e34c9a42e84714b74bcb29d72c35e5);
pub const SIZE: G = g(0x1652c33dd6b24012b83472030849a37d);
pub const RATE: G = g(0xc459a2e83d2c4e44b132fee5156c7bb0);
pub const PAR: G = g(0xc6376a1e8d0a4027be456d9a0ad39bb6);
const INT: G = g(0xe2724bb8e6764806b4b2a8d6efb44ccd);
pub const BPS: G = g(0x20332624fb0d4d9ebd0dcbf6786c102e);
pub const CHANNELS: G = g(0x37e48bf5645e4c5b89deada9e29b696a);
pub const HZ: G = g(0x5faeeae702904c319e8ac534f68d9dba);
pub const BITS: G = g(0xf2deb57f40fa4764aa33ed4f2d1ff669);
pub const BYTES: G = g(0x1aab75c8cfef451cab95ac034b8e1731);
const PROCESS: G = g(0x0f81da2cb5374672a8b2a681b17307a3);
pub const HW: G = g(0xa634a91c822b41b9a4944de4643612b0);
pub const DUR: G = g(0x6c990d33bb8e477a85980d5d96fcd88a);
pub const VID: G = kind(0x73646976);
pub const AUD: G = kind(0x73647561);
pub const V: u32 = 0xfffffffc;
pub const A: u32 = 0xfffffffd;
pub const ALL: u32 = 0xfffffffe;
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
pub fn ck(h: i32, ctx: &str) -> R<()> {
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
pub struct Session;
impl Session {
    pub fn new() -> R<Self> {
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
pub struct C(pub(crate) P);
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
    pub fn attr() -> R<Self> {
        let mut x = C::default();
        ck(unsafe { MFCreateAttributes(&mut x.0, 4) }, "Settings")?;
        Ok(x)
    }
    pub fn u(&self, k: G, x: u32) -> R<()> {
        ck(invoke!(self,21,*const G=>&k,u32=>x), "Media parameter")
    }
    pub fn pair(&self, k: G, (a, b): (u32, u32)) -> R<()> {
        ck(
            invoke!(self,22,*const G=>&k,u64=>(a as u64)<<32|b as u64),
            "Video geometry",
        )
    }
    pub fn guid(&self, k: G, x: G) -> R<()> {
        ck(invoke!(self,24,*const G=>&k,*const G=>&x), "Media format")
    }
    pub fn ty(major: G, sub: G) -> R<Self> {
        let mut x = C::default();
        ck(unsafe { MFCreateMediaType(&mut x.0) }, "Format")?;
        x.guid(MAJOR, major)?;
        x.guid(SUB, sub)?;
        Ok(x)
    }
    pub fn get(&self, k: G) -> u32 {
        let mut n = 0;
        invoke!(self,7,*const G=>&k,*mut u32=>&mut n);
        n
    }
    pub fn ratio(&self, k: G) -> (u32, u32) {
        let mut n = 0;
        invoke!(self,8,*const G=>&k,*mut u64=>&mut n);
        ((n >> 32) as u32, n as u32)
    }
    pub fn id(&self, k: G) -> u32 {
        let mut id = G::default();
        invoke!(self,10,*const G=>&k,*mut G=>&mut id);
        id.0
    }
    pub fn reader(src: &Path) -> R<Self> {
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
    pub fn current(&self, s: u32) -> R<Self> {
        let mut x = C::default();
        ck(
            invoke!(self,6,u32=>s,*mut P=>&mut x.0),
            "Stream unavailable",
        )?;
        Ok(x)
    }
    pub fn set(&self, s: u32, t: &C) -> R<()> {
        ck(
            invoke!(self,7,u32=>s,P=>nil(),P=>t.0),
            if s == V {
                "Cannot decode video"
            } else {
                "Cannot decode sound"
            },
        )
    }
    pub fn select(&self, s: u32, b: bool) -> R<()> {
        ck(invoke!(self,4,u32=>s,i32=>b as i32), "Track selection")
    }
    pub fn duration(&self) -> u64 {
        let mut val = [0u64; 3];
        invoke!(self,12,u32=>u32::MAX,*const G=>&DUR,*mut u64=>val.as_mut_ptr());
        val[1]
    }
    pub fn info(&self) -> R<Info> {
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
    pub fn read(&self, s: u32) -> R<(C, i64, u32)> {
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
    pub fn decode(&self) -> R<()> {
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

pub const FULL: G = g(0x08b845d82b744afe9d53be16d2d5ae4f);
pub const NV: G = kind(u32::from_le_bytes(*b"NV12"));
impl C {
    pub fn writer(out: &Path, hw: bool) -> R<Self> {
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
    pub fn stream(&self, t: &C, input: &C) -> R<u32> {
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
    pub fn geometry(&self, size: (u32, u32), par: (u32, u32), fps: (u32, u32)) -> R<()> {
        self.pair(SIZE, size)?;
        self.pair(PAR, par)?;
        self.pair(RATE, fps)?;
        self.u(INT, 2)
    }
    pub fn pixels<T>(&self, f: impl FnOnce(&mut [u8]) -> R<T>) -> R<T> {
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

impl C {
    pub fn is_null(&self) -> bool { self.0.is_null() }
    pub fn begin_writing(&self) -> R<()> {
        // SAFETY: self.0 is a valid IMFSinkWriter COM interface pointer; vtable slot 5 is BeginWriting.
        ck(invoke!(self, 5), "Start encoder")
    }
    pub fn set_sample_time(&self, ts: i64) -> R<()> {
        // SAFETY: self.0 is a valid IMFSample COM interface pointer; vtable slot 36 is SetSampleTime.
        ck(invoke!(self, 36, i64 => ts), "Sync track")
    }
    pub fn write_sample(&self, stream_idx: u32, sample: &C) -> R<()> {
        // SAFETY: self.0 is a valid IMFSinkWriter and sample.0 is a valid IMFSample; vtable slot 6 is WriteSample.
        ck(invoke!(self, 6, u32 => stream_idx, P => sample.0), "Encode frame")
    }
    pub fn finalize(&self) -> R<()> {
        // SAFETY: self.0 is a valid IMFSinkWriter COM interface pointer; vtable slot 11 is Finalize.
        ck(invoke!(self, 11), "Finalize MP4")
    }
}
