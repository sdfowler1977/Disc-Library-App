//! Media Foundation bridge. Local ABI declarations for the operating system's
//! source reader, H.264/AAC writer and media buffers. One COM apartment per job.
use std::{
    cell::{Cell, RefCell},
    path::Path,
    ptr::null_mut as nil,
    rc::{Rc, Weak},
};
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
/// The media types a media foundation factory is asked for.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct RegisterType {
    /// The kind of the media, video or audio.
    pub major: G,
    /// The subtype of the media, the four character code of the format.
    pub subtype: G,
}
#[cfg_attr(windows, link(name = "mfplat"))]
extern "system" {
    fn MFStartup(ver: u32, flags: u32) -> i32;
    fn MFShutdown() -> i32;
    fn MFCreateAttributes(p: *mut P, n: u32) -> i32;
    fn MFCreateMediaType(p: *mut P) -> i32;
    fn MFCreateMemoryBuffer(max_len: u32, buf: *mut P) -> i32;
    fn MFCreateSample(sample: *mut P) -> i32;
    fn MFCreateDXGIDeviceManager(reset_token: *mut u32, device_manager: *mut P) -> i32;
    fn MFCreateDXGISurfaceBuffer(
        riid: *const G,
        punk_surface: P,
        subresource_index: u32,
        bottom_up_when_linear: i32,
        buffer: *mut P,
    ) -> i32;
    fn MFTEnumEx(
        // GUID by value, unlike COM REFGUID. On ARM64 this occupies x0 and x1.
        category: G,
        flags: u32,
        input: *const RegisterType,
        output: *const RegisterType,
        activates: *mut *mut P,
        count: *mut u32,
    ) -> i32;
}
#[cfg_attr(windows, link(name = "d3d11"))]
extern "system" {
    fn D3D11CreateDevice(
        adapter: P,
        driver_type: u32,
        software: isize,
        flags: u32,
        feature_levels: *const u32,
        num_levels: u32,
        sdk_version: u32,
        device: *mut P,
        feature_level: *mut u32,
        ctx: *mut P,
    ) -> i32;
}
#[cfg_attr(windows, link(name = "mfreadwrite"))]
extern "system" {
    #[cfg(windows)]
    fn MFCreateSourceReaderFromMediaSource(source: P, attr: P, p: *mut P) -> i32;
    fn MFCreateSourceReaderFromURL(w: *const u16, attr: P, p: *mut P) -> i32;
    fn MFCreateSinkWriterFromURL(w: *const u16, stream: P, attr: P, p: *mut P) -> i32;
}
#[cfg_attr(windows, link(name = "ole32"))]
extern "system" {
    fn CoInitializeEx(a: P, f: u32) -> i32;
    fn CoUninitialize();
    pub(crate) fn PropVariantClear(value: *mut PropVariant) -> i32;
    // The allocator frees a block of memory the platform gave out; the
    // pointer it takes is the block itself, whatever the block holds.
    fn CoTaskMemFree(p: *mut u16);
}
pub fn ck(h: i32, ctx: &str) -> R<()> {
    if h < 0 {
        Err(format!("{ctx} (Windows {h:08X})"))
    } else {
        Ok(())
    }
}

fn classify_native_media_type_hr(hr: i32, ptr: P) -> R<Option<P>> {
    const MF_E_NO_MORE_TYPES: i32 = 0xC00D_36B9u32 as i32;
    if hr == MF_E_NO_MORE_TYPES {
        return Ok(None);
    }
    ck(hr, "Native media type")?;
    if ptr.is_null() {
        return Ok(None);
    }
    Ok(Some(ptr))
}
fn path(p: &Path) -> R<Vec<u16>> {
    Ok(std::path::absolute(p)
        .map_err(|e| e.to_string())?
        .to_string_lossy()
        .encode_utf16()
        .chain([0])
        .collect())
}
// PROPVARIANT has an eight-byte header and a union large enough for
// a counted pointer. MF_PD_DURATION uses its unsigned 64-bit member.
#[repr(C)]
#[derive(Default)]
pub(crate) struct PropVariant {
    pub(crate) vt: u16,
    reserved: [u16; 3],
    pub(crate) value: u64,
    #[cfg(target_pointer_width = "64")]
    tail: u64,
}

struct Apartment;
impl Drop for Apartment {
    fn drop(&mut self) {
        // SAFETY: created only for S_OK or S_FALSE on this thread.
        unsafe { CoUninitialize() };
    }
}

struct Runtime {
    _apartment: Apartment,
}
impl Drop for Runtime {
    fn drop(&mut self) {
        // SAFETY: the last owner has released its interface. This balances
        // MFStartup before Rust drops the apartment field.
        unsafe { MFShutdown() };
    }
}

// Rc keeps shutdown on the initializing thread, even if a caller drops
// the outer session before its last reader, sample or media type.
#[derive(Clone)]
pub struct Session {
    _runtime: Rc<Runtime>,
}

thread_local! {
    // Share one startup across nested callers without keeping COM alive
    // after the last handle on the thread has gone away.
    static CURRENT: RefCell<Weak<Runtime>> = const { RefCell::new(Weak::new()) };
}
impl Session {
    pub fn new() -> R<Self> {
        if let Some(runtime) = CURRENT.with_borrow(Weak::upgrade) {
            return Ok(Self { _runtime: runtime });
        }
        // SAFETY: null reserved parameter, MTA. If already in an STA,
        // acquire a balanced reference in that apartment instead.
        let mut hr = unsafe { CoInitializeEx(nil(), 0) };
        if hr == 0x80010106u32 as i32 {
            // SAFETY: RPC_E_CHANGED_MODE acquired no reference. 2 requests STA.
            hr = unsafe { CoInitializeEx(nil(), 2) };
        }
        ck(hr, "Media thread")?;
        let apartment = Apartment;
        // SAFETY: COM is initialized, MF_VERSION and MFSTARTUP_FULL are scalars.
        ck(unsafe { MFStartup(0x20070, 0) }, "Windows media services")?;
        let runtime = Rc::new(Runtime {
            _apartment: apartment,
        });
        CURRENT.replace(Rc::downgrade(&runtime));
        Ok(Self { _runtime: runtime })
    }
}

#[derive(Default, PartialEq, Eq, Clone, Copy)]
enum Interface {
    #[default]
    Empty,
    Attributes,
    MediaType,
    Reader,
    Writer,
    Sample,
    Buffer,
}

#[derive(Default)]
pub struct C(pub(crate) P, Interface, Option<Session>, Cell<SampleState>);

#[derive(Default, PartialEq, Eq, Clone, Copy)]
enum SampleState {
    #[default]
    Available,
    Locked,
    Submitted,
}

// All interfaces start with IUnknown. Release returns ULONG, not HRESULT.
unsafe fn release(ptr: P) {
    // SAFETY: caller transfers one live COM reference. Slot 2 is
    // IUnknown::Release and the pointer is never used after the call.
    unsafe {
        let table = *ptr.cast::<*const P>();
        let release: unsafe extern "system" fn(P) -> u32 = std::mem::transmute(*table.add(2));
        release(ptr);
    }
}

impl Drop for C {
    fn drop(&mut self) {
        if !self.0.is_null() {
            // SAFETY: only successful out parameters become owned. The
            // session field is still live until after this destructor.
            unsafe { release(self.0) };
        }
    }
}

macro_rules! invoke {
    ($o:expr, $interface:ident, $i:literal $(, $t:ty => $v:expr)*) => {{
        let object = &$o;
        if !object.supports(Interface::$interface) {
            0x80004002u32 as i32 // E_NOINTERFACE
        } else {
            let ptr = object.0;
            // SAFETY: supports checks the live interface (including inherited
            // IMFAttributes). Each invocation supplies its fixed SDK slot,
            // system ABI parameter types and call-scoped input/output pointers.
            unsafe {
                let table = *ptr.cast::<*const P>();
                let call: unsafe extern "system" fn(P $(, $t)*) -> i32 =
                    std::mem::transmute(*table.add($i));
                call(ptr $(, $v)*)
            }
        }
    }};
}

impl C {
    fn supports(&self, interface: Interface) -> bool {
        !self.0.is_null()
            && (self.1 == interface
                || (interface == Interface::Attributes
                    && matches!(self.1, Interface::MediaType | Interface::Sample)))
    }

    fn require(&self, interface: Interface) -> R<()> {
        self.supports(interface)
            .then_some(())
            .ok_or_else(|| "Invalid media interface".into())
    }

    // Do not put failed out parameters into a destructor. Only ReadSample
    // may succeed with no interface (for example a stream tick or EOF).
    fn output(
        session: &Session,
        interface: Interface,
        ctx: &str,
        call: impl FnOnce(*mut P) -> i32,
    ) -> R<Self> {
        let mut ptr = nil();
        ck(call(&mut ptr), ctx)?;
        if ptr.is_null() && interface != Interface::Sample {
            return Err(format!("{ctx} returned no interface"));
        }
        Ok(Self(ptr, interface, Some(session.clone()), Cell::default()))
    }

    fn session(&self) -> R<&Session> {
        self.2
            .as_ref()
            .ok_or_else(|| "Missing media session".into())
    }

    pub fn attr() -> R<Self> {
        Self::output(&Session::new()?, Interface::Attributes, "Settings", |out| {
            // SAFETY: COM and MF are live and out points to a null IMFAttributes slot.
            unsafe { MFCreateAttributes(out, 4) }
        })
    }
    pub fn u(&self, k: G, x: u32) -> R<()> {
        ck(
            invoke!(self, Attributes, 21, *const G => &k, u32 => x),
            "Media parameter",
        )
    }
    pub fn pair(&self, k: G, (a, b): (u32, u32)) -> R<()> {
        ck(
            invoke!(self, Attributes, 22, *const G => &k, u64 => (a as u64) << 32 | b as u64),
            "Video geometry",
        )
    }
    pub fn guid(&self, k: G, x: G) -> R<()> {
        ck(
            invoke!(self, Attributes, 24, *const G => &k, *const G => &x),
            "Media format",
        )
    }
    pub fn ty(major: G, sub: G) -> R<Self> {
        let x = Self::output(&Session::new()?, Interface::MediaType, "Format", |out| {
            // SAFETY: out is a writable IMFMediaType slot under an active session.
            unsafe { MFCreateMediaType(out) }
        })?;
        x.guid(MAJOR, major)?;
        x.guid(SUB, sub)?;
        Ok(x)
    }
    pub fn get(&self, k: G) -> u32 {
        let mut n = 0;
        if invoke!(self, Attributes, 7, *const G => &k, *mut u32 => &mut n) < 0 {
            return Default::default();
        }
        n
    }
    pub fn ratio(&self, k: G) -> (u32, u32) {
        let mut n = 0;
        if invoke!(self, Attributes, 8, *const G => &k, *mut u64 => &mut n) < 0 {
            return Default::default();
        }
        ((n >> 32) as u32, n as u32)
    }
    pub fn id(&self, k: G) -> u32 {
        let mut id = G::default();
        if invoke!(self, Attributes, 10, *const G => &k, *mut G => &mut id) < 0 {
            return Default::default();
        }
        id.0
    }
    /// Read a 64-bit unsigned attribute (`IMFAttributes::GetUINT64`, slot 8).
    pub fn u64_attr(&self, k: G) -> Option<u64> {
        let mut val = 0u64;
        if invoke!(self, Attributes, 8, *const G => &k, *mut u64 => &mut val) < 0 {
            None
        } else {
            Some(val)
        }
    }
    /// Read a binary blob attribute (`IMFAttributes::GetBlobSize` slot 14 +
    /// `GetBlob` slot 15) from an `IMFAttributes`, `IMFMediaType`, or `IMFSample`.
    pub fn blob(&self, k: G) -> Option<Vec<u8>> {
        let mut size = 0u32;
        if invoke!(self, Attributes, 14, *const G => &k, *mut u32 => &mut size) < 0 || size == 0 {
            return None;
        }
        let mut buf = vec![0u8; size as usize];
        let mut written = 0u32;
        if invoke!(
            self,
            Attributes,
            15,
            *const G => &k,
            *mut u8 => buf.as_mut_ptr(),
            u32 => size,
            *mut u32 => &mut written
        ) < 0
        {
            return None;
        }
        buf.truncate(written as usize);
        Some(buf)
    }
    /// Enumerate a native media type on an `IMFSourceReader` (`GetNativeMediaType`, slot 5).
    /// Returns `Ok(None)` when `MF_E_NO_MORE_TYPES` (`0xC00D36B9`) is reached.
    pub fn native_media_type(&self, stream: u32, index: u32) -> R<Option<Self>> {
        let session = self.session()?.clone();
        let mut ptr = nil();
        let hr = invoke!(self, Reader, 5, u32 => stream, u32 => index, *mut P => &mut ptr);
        let Some(ptr) = classify_native_media_type_hr(hr, ptr)? else {
            return Ok(None);
        };
        Ok(Some(Self(
            ptr,
            Interface::MediaType,
            Some(session),
            Cell::default(),
        )))
    }
    /// Number of media buffers attached to an `IMFSample` (`GetBufferCount`, slot 39).
    pub fn buffer_count(&self) -> u32 {
        let mut count = 0u32;
        if invoke!(self, Sample, 39, *mut u32 => &mut count) < 0 {
            0
        } else {
            count
        }
    }
    /// Read raw bytes from one indexed buffer on an `IMFSample` (`GetBufferByIndex`, slot 40).
    /// Used to inspect secondary VANC/ancillary/timecode buffers without disturbing buffer 0.
    pub fn buffer_bytes(&self, index: u32) -> R<Vec<u8>> {
        self.available_sample()?;
        let b = Self::output(
            self.session()?,
            Interface::Buffer,
            "Read sample buffer",
            |out| invoke!(self, Sample, 40, u32 => index, *mut P => out),
        )?;
        let (mut len, mut capacity) = (0u32, 0u32);
        let mut raw: *mut u8 = nil();
        ck(
            invoke!(b, Buffer, 3, *mut *mut u8 => &mut raw, *mut u32 => &mut capacity, *mut u32 => &mut len),
            "Lock sample buffer",
        )?;
        self.3.set(SampleState::Locked);
        let mut lock = BufferLock {
            buffer: Some(&b),
            state: &self.3,
        };
        let result = if raw.is_null() || len > capacity || len as usize > isize::MAX as usize {
            Err("Invalid sample buffer".into())
        } else {
            // SAFETY: Lock returned a non-null mapping with `len` initialized bytes.
            Ok(unsafe { std::slice::from_raw_parts(raw, len as usize) }.to_vec())
        };
        lock.unlock()?;
        result
    }
    /// # Safety
    /// The caller must hold a live IMFMediaSource on the current apartment
    /// for this call. A successful reader retains and shuts down the source.
    #[cfg(windows)]
    pub(crate) unsafe fn from_device(source: P) -> R<Self> {
        let a = C::attr()?;
        a.u(PROCESS, 1)?;
        Self::output(
            a.session()?,
            Interface::Reader,
            "Opening capture device",
            |out| {
                // SAFETY: source is borrowed from the caller, a and out are live.
                unsafe { MFCreateSourceReaderFromMediaSource(source, a.0, out) }
            },
        )
    }

    pub fn reader(src: &Path) -> R<Self> {
        let a = C::attr()?;
        a.u(PROCESS, 1)?;
        let w = path(src)?;
        Self::output(
            a.session()?,
            Interface::Reader,
            "Cannot open this container",
            |out| {
                // SAFETY: the terminated path, attributes and reader slot live through the call.
                unsafe { MFCreateSourceReaderFromURL(w.as_ptr(), a.0, out) }
            },
        )
    }
    pub fn current(&self, s: u32) -> R<Self> {
        Self::output(
            self.session()?,
            Interface::MediaType,
            "Stream unavailable",
            |out| invoke!(self, Reader, 6, u32 => s, *mut P => out),
        )
    }
    pub fn set(&self, s: u32, t: &C) -> R<()> {
        t.require(Interface::MediaType)?;
        ck(
            invoke!(self, Reader, 7, u32 => s, *mut u32 => nil(), P => t.0),
            if s == V {
                "Cannot decode video"
            } else {
                "Cannot decode sound"
            },
        )
    }
    pub fn select(&self, s: u32, b: bool) -> R<()> {
        ck(
            invoke!(self, Reader, 4, u32 => s, i32 => b as i32),
            "Track selection",
        )
    }
    pub fn duration(&self) -> u64 {
        const VT_UI8: u16 = 21;
        let mut val = PropVariant::default();
        let hr = invoke!(self, Reader, 12, u32 => u32::MAX, *const G => &DUR, *mut PropVariant => &mut val);
        if hr < 0 {
            return 0;
        }
        let ticks = if val.vt == VT_UI8 { val.value } else { 0 };
        // SAFETY: GetPresentationAttribute succeeded and initialized the variant,
        // including any owned payload if the source returned a different type.
        unsafe { PropVariantClear(&mut val) };
        ticks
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
        let mut ts = 0;
        let mut flags = 0;
        let x = Self::output(self.session()?, Interface::Sample, "Reading media", |out| {
            invoke!(self, Reader, 9, u32 => s, u32 => 0, *mut u32 => nil(),
                *mut u32 => &mut flags, *mut i64 => &mut ts, *mut P => out)
        })?;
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
        let a = C::attr()?;
        a.u(FULL, 1)?;
        a.u(HW, hw as u32)?;
        let p = path(out)?;
        Self::output(a.session()?, Interface::Writer, "Create MP4", |slot| {
            // SAFETY: terminated path and attributes are live, the optional byte
            // stream is null and slot is a writable sink writer out pointer.
            unsafe { MFCreateSinkWriterFromURL(p.as_ptr(), nil(), a.0, slot) }
        })
    }
    pub fn stream(&self, t: &C, input: &C) -> R<u32> {
        t.require(Interface::MediaType)?;
        input.require(Interface::MediaType)?;
        let mut n = 0;
        ck(
            invoke!(self, Writer, 3, P => t.0, *mut u32 => &mut n),
            "Create output track",
        )?;
        ck(
            invoke!(self, Writer, 4, u32 => n, P => input.0, P => nil()),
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
        self.available_sample()?;
        let b = Self::output(
            self.session()?,
            Interface::Buffer,
            "Read frame",
            |out| invoke!(self, Sample, 41, *mut P => out),
        )?;
        let (mut len, mut capacity) = (0u32, 0u32);
        let mut raw: *mut u8 = nil();
        ck(
            invoke!(b, Buffer, 3, *mut *mut u8 => &mut raw, *mut u32 => &mut capacity, *mut u32 => &mut len),
            "Lock pixels",
        )?;
        self.3.set(SampleState::Locked);
        let mut lock = BufferLock {
            buffer: Some(&b),
            state: &self.3,
        };
        let result = if raw.is_null() || len > capacity || len as usize > isize::MAX as usize {
            Err("Invalid pixel buffer".into())
        } else {
            // SAFETY: Lock returned a non-null mapping with len initialized bytes
            // within capacity. The sample cannot be re-locked or submitted during
            // this borrow, and the mapping outlives the callback even on unwind.
            f(unsafe { std::slice::from_raw_parts_mut(raw, len as usize) })
        };
        lock.unlock()?;
        result
    }

    fn available_sample(&self) -> R<()> {
        self.require(Interface::Sample)?;
        if self.3.get() != SampleState::Available {
            return Err("Media sample is in use".into());
        }
        Ok(())
    }

    pub fn is_null(&self) -> bool {
        self.0.is_null()
    }
    pub fn begin_writing(&self) -> R<()> {
        ck(invoke!(self, Writer, 5), "Start encoder")
    }
    pub fn set_sample_time(&self, ts: i64) -> R<()> {
        self.available_sample()?;
        ck(invoke!(self, Sample, 36, i64 => ts), "Sync track")
    }
    pub fn write_sample(&self, stream_idx: u32, sample: &C) -> R<()> {
        sample.available_sample()?;
        ck(
            invoke!(self, Writer, 6, u32 => stream_idx, P => sample.0),
            "Encode frame",
        )?;
        // The sink can retain the sample asynchronously after WriteSample.
        sample.3.set(SampleState::Submitted);
        Ok(())
    }
    pub fn finalize(&self) -> R<()> {
        ck(invoke!(self, Writer, 11), "Finalize MP4")
    }
}

struct BufferLock<'a> {
    buffer: Option<&'a C>,
    state: &'a Cell<SampleState>,
}
impl BufferLock<'_> {
    fn unlock(&mut self) -> R<()> {
        if let Some(buffer) = self.buffer.take() {
            ck(invoke!(buffer, Buffer, 4), "Unlock pixels")?;
            self.state.set(SampleState::Available);
        }
        Ok(())
    }
}
impl Drop for BufferLock<'_> {
    fn drop(&mut self) {
        let _ = self.unlock();
    }
}

/// The codec a media foundation encoder produces.
///
/// The three codecs are the ones the platform ships an encoder for: the
/// baseline codec every machine can produce, the high efficiency codec that
/// carries more of the picture in the same number of bits, and the newest
/// codec the drivers on the machine may offer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VideoCodec {
    /// The baseline codec.
    H264,
    /// The high efficiency codec.
    Hevc,
    /// The newest codec.
    Av1,
}

impl VideoCodec {
    /// The four character code the platform names the codec by.
    pub const fn fourcc(self) -> u32 {
        match self {
            Self::H264 => u32::from_le_bytes(*b"H264"),
            Self::Hevc => u32::from_le_bytes(*b"H265"),
            Self::Av1 => u32::from_le_bytes(*b"AV01"),
        }
    }

    /// The name the codec is known by in a report.
    pub const fn label(self) -> &'static str {
        match self {
            Self::H264 => "H.264",
            Self::Hevc => "HEVC",
            Self::Av1 => "AV1",
        }
    }

    /// Every codec, in the order the product prefers them.
    pub const ALL: [Self; 3] = [Self::Hevc, Self::Av1, Self::H264];
}

/// The picture format an encoder is fed.
///
/// The two formats are the same four two zero colour layout at two depths:
/// eight bit samples held one to a byte, and ten bit samples held one to a
/// sixteen bit word with the value in the top of the word.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PixelFormat {
    /// Eight bit samples, four two zero.
    Nv12,
    /// Ten bit samples, four two zero, each sample in a sixteen bit word.
    P010,
}

impl PixelFormat {
    /// The four character code the platform names the format by.
    pub const fn fourcc(self) -> u32 {
        match self {
            Self::Nv12 => u32::from_le_bytes(*b"NV12"),
            Self::P010 => u32::from_le_bytes(*b"P010"),
        }
    }

    /// The name the format is known by in a report.
    pub const fn label(self) -> &'static str {
        match self {
            Self::Nv12 => "NV12",
            Self::P010 => "P010",
        }
    }

    /// The number of bits one sample of each colour plane carries.
    pub const fn bits(self) -> u32 {
        match self {
            Self::Nv12 => 8,
            Self::P010 => 10,
        }
    }

    /// The number of bytes one picture of the given size takes.
    pub const fn bytes(self, width: u32, height: u32) -> usize {
        let pixels = width as usize * height as usize;
        match self {
            Self::Nv12 => pixels + pixels / 2,
            Self::P010 => (pixels + pixels / 2) * 2,
        }
    }

    /// Every format, in the order the product prefers them.
    pub const ALL: [Self; 2] = [Self::P010, Self::Nv12];
}

/// How the encoder holds the rate.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RateControl {
    /// Every picture gets the same number of bits.
    ConstantBitrate,
    /// The pictures that need more bits get more bits.
    VariableBitrate,
    /// The pictures are judged by their quality and the rate follows.
    ConstantQuality,
}

impl RateControl {
    /// The name the mode is known by in a report.
    pub const fn label(self) -> &'static str {
        match self {
            Self::ConstantBitrate => "constant bitrate",
            Self::VariableBitrate => "variable bitrate",
            Self::ConstantQuality => "constant quality",
        }
    }
}

/// The encoder settings the product negotiates and the platform applies.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VideoEncoderSettings {
    /// The codec the encoder produces.
    pub codec: VideoCodec,
    /// The format the picture is fed to the encoder in.
    pub pixel_format: PixelFormat,
    /// The number of bits one sample of each colour plane carries.
    pub bit_depth: u32,
    /// The rate the encoder aims at, in bits a second.
    pub bitrate_bps: u32,
    /// How the encoder holds the rate.
    pub rate_control: RateControl,
    /// The most pictures between two key pictures.
    pub keyframe_distance: u32,
}

/// The category the platform files its video encoders under.
pub const VIDEO_ENCODER: G = g(0xf79eac7de5454387bdeed647d7bde42a);
/// The flag that asks the platform for the hardware encoders only.
const HARDWARE_ONLY: u32 = 0x00000004;
/// The average bitrate of a stream, in bits a second.
pub const AVERAGE_BITRATE: G = BPS;
/// The most pictures between two key pictures.
pub const KEYFRAME_SPACING: G = g(0xc16eb52b73a1476f8d62839d6a020652);
/// The rate control modes the H.264 encoder may use.
pub const H264_RATE_CONTROL_MODES: G = g(0x705177d845cb11e0ac7db91ce0d72085);
/// The rate control modes the encoder may use: variable bitrate.
pub const RATE_CONTROL_VARIABLE: u32 = 0x01;
/// The rate control modes the encoder may use: constant bitrate.
pub const RATE_CONTROL_CONSTANT: u32 = 0x02;
/// Whether every picture of the stream is the same size.
const FIXED_SIZE_SAMPLES: G = g(0xb8ebefafb7184e04b0a9116775e3321b);
/// The size of one picture of the stream, in bytes.
const SAMPLE_SIZE: G = g(0xdad3ab781990408bbce2eba673dacc10);

impl C {
    /// The compressed type the encoder produces for a codec.
    pub fn video_output_type(codec: VideoCodec) -> R<Self> {
        Self::ty(VID, kind(codec.fourcc()))
    }

    /// The picture type an encoder is fed.
    ///
    /// The sample size is the size of one picture in the format, so the
    /// platform knows how much a picture takes before it is fed one.
    pub fn video_input_type(
        format: PixelFormat,
        size: (u32, u32),
        par: (u32, u32),
        fps: (u32, u32),
    ) -> R<Self> {
        let t = Self::ty(VID, kind(format.fourcc()))?;
        t.geometry(size, par, fps)?;
        t.u(FIXED_SIZE_SAMPLES, 1)?;
        let pixels = u64::from(size.0) * u64::from(size.1);
        let bytes = pixels
            .checked_add(pixels / 2)
            .and_then(|n| n.checked_mul(if format == PixelFormat::P010 { 2 } else { 1 }))
            .and_then(|n| u32::try_from(n).ok())
            .ok_or("Video sample exceeds the media buffer limit")?;
        t.u(SAMPLE_SIZE, bytes)?;
        Ok(t)
    }
}

/// Put the negotiated settings on the compressed type.
///
/// The rate and the key picture distance are the two settings every encoder
/// on the platform reads from the type it is given. The H.264 encoder also
/// reads the rate control mode from there; the newer encoders take their
/// mode from their own settings interface, which the writer does not expose,
/// so for them the rate is what the platform gets.
pub fn apply_encoder_settings(t: &C, settings: &VideoEncoderSettings) -> R<()> {
    t.u(AVERAGE_BITRATE, settings.bitrate_bps)?;
    if settings.keyframe_distance > 0 {
        t.u(KEYFRAME_SPACING, settings.keyframe_distance)?;
    }
    if settings.codec == VideoCodec::H264 {
        let modes = match settings.rate_control {
            RateControl::ConstantBitrate => RATE_CONTROL_CONSTANT,
            RateControl::VariableBitrate | RateControl::ConstantQuality => RATE_CONTROL_VARIABLE,
        };
        t.u(H264_RATE_CONTROL_MODES, modes)?;
    }
    Ok(())
}

/// One encoder family the machine offers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct EncoderFamily {
    /// The codec the family produces.
    pub codec: VideoCodec,
    /// The picture format the family is fed.
    pub pixel_format: PixelFormat,
    /// Whether the family is a hardware encoder.
    pub hardware: bool,
}

/// Whether the machine has a hardware encoder for a codec and a picture format.
///
/// The platform is asked for its hardware encoders that take the picture in
/// one format and give the other codec back.
pub fn hardware_encoder_available(codec: VideoCodec, format: PixelFormat) -> bool {
    let Ok(session) = Session::new() else {
        return false;
    };
    count(&session, HARDWARE_ONLY, codec, format).is_ok_and(|n| n > 0)
}

/// The encoder families the machine offers.
///
/// Every codec is asked for at every picture format, so the answer names the
/// codecs the machine really has rather than the ones it was asked for. A
/// codec is reported once, at the deepest picture format it is offered at,
/// and a hardware encoder is preferred over a software one.
pub fn encoder_families() -> Vec<EncoderFamily> {
    let mut families = Vec::new();
    let Ok(session) = Session::new() else {
        return families;
    };
    for codec in VideoCodec::ALL {
        let mut best: Option<EncoderFamily> = None;
        for format in PixelFormat::ALL {
            if count(&session, HARDWARE_ONLY, codec, format).is_ok_and(|n| n > 0) {
                best = Some(EncoderFamily {
                    codec,
                    pixel_format: format,
                    hardware: true,
                });
                break;
            }
            if best.is_none() && count(&session, 0, codec, format).is_ok_and(|n| n > 0) {
                best = Some(EncoderFamily {
                    codec,
                    pixel_format: format,
                    hardware: false,
                });
            }
        }
        if let Some(family) = best {
            families.push(family);
        }
    }
    families
}

/// How many encoders the platform holds for one codec and one picture format.
fn count(_session: &Session, flags: u32, codec: VideoCodec, format: PixelFormat) -> R<usize> {
    let input = RegisterType {
        major: VID,
        subtype: kind(format.fourcc()),
    };
    let output = RegisterType {
        major: VID,
        subtype: kind(codec.fourcc()),
    };
    let mut activates: *mut P = nil();
    let mut count: u32 = 0;
    // SAFETY: the category, the two type descriptions and the two output
    // pointers are all live for the call, and the platform fills the array
    // and the count it was given.
    let hr = unsafe {
        MFTEnumEx(
            VIDEO_ENCODER,
            flags,
            &input,
            &output,
            &mut activates,
            &mut count,
        )
    };
    ck(hr, "Encoder enumeration")?;
    if activates.is_null() {
        return if count == 0 {
            Ok(0)
        } else {
            Err("Missing encoder activation array".into())
        };
    }
    // SAFETY: successful MFTEnumEx transfers count references and one
    // task-allocated array. Consume them while the session is live.
    let found = unsafe { release_activations(activates, count) };
    // SAFETY: this is the original array allocation, now free of owned references.
    unsafe { CoTaskMemFree(activates.cast()) };
    Ok(found)
}

// Consume exactly one reference per non-null slot. Never return released
// pointers or wrap them in an additional owner with its own Drop.
unsafe fn release_activations(activates: *mut P, count: u32) -> usize {
    let mut found = 0;
    for index in 0..count as usize {
        // SAFETY: caller supplies a successful enumeration of count slots.
        let ptr = unsafe { *activates.add(index) };
        if !ptr.is_null() {
            // SAFETY: this slot owns one IMFActivate reference.
            unsafe { release(ptr) };
            found += 1;
        }
    }
    found
}

// ---------------------------------------------------------------------------
// Live Hardware-Accelerated Media Foundation H.264 MFT Encoder
// ---------------------------------------------------------------------------

const IID_IMFTRANSFORM: G = g(0xbf94c1215b054e6f8000ba598961414d);
const IID_IMFMEDIAEVENTGENERATOR: G = g(0x2cd0bd52bcd54b89b62ceadc0c031e7d);
const IID_ICODECAPI: G = g(0x901db4c731ce41a285dc8fa0bf41b8da);
const IID_ID3D10_MULTITHREAD: G = g(0x9b7e4e00342c4106a19f4f2704f689f0);
const IID_ID3D11_TEXTURE2D: G = g(0x6f15aaf2d2084e899ab4489535d34f9c);
const IID_ID3D11_VIDEO_DEVICE: G = g(0x10ec4d5b975a4689b9e4d0aac30fe333);
const IID_ID3D11_VIDEO_CONTEXT: G = g(0x61f21c453c0e4a749cea67100d9ad5e4);
const IID_IMF2DBUFFER: G = g(0x7dc9d5f99ed944ec9bbf0600bb589fbb);
const MF_TRANSFORM_ASYNC: G = g(0xf81a699a649a497d8c7329f8fed6ad7a);
const MF_TRANSFORM_ASYNC_UNLOCK: G = g(0xe5666d6b34224eb6a421da7db1f8e207);
const MF_SA_D3D11_AWARE: G = g(0x206b4fc8fcf94c51afe39764369e33a0);
const MFT_FRIENDLY_NAME_ATTRIBUTE: G = g(0x314ffbae5b414c959c194e7d586face3);
const MF_MT_MPEG2_PROFILE: G = g(0xad76a80b2d5c4e0bb37564e520137036);
const MF_MT_MPEG_SEQUENCE_HEADER: G = g(0xab12d0c73b9e4641b7ba122c13954322);
const CODECAPI_AV_LOW_LATENCY_MODE: G = g(0x9c27891aed7a40e188e8b22727a024ee);
const CODECAPI_AV_ENC_COMMON_RATE_CONTROL_MODE: G = g(0x1c0608e9370c47108a58cb6181c42423);
const CODECAPI_AV_ENC_COMMON_MEAN_BIT_RATE: G = g(0xf722237421444815b550a37f8e12ee52);
const CODECAPI_AV_ENC_MPV_GOP_SIZE: G = g(0x95f31b2695a441aa9303246a7fc6eef1);
const CODECAPI_AV_ENC_VIDEO_FORCE_KEY_FRAME: G = g(0x398c1b988353475a9ef28f265d260345);

const MFT_ENUM_FLAG_SYNCMFT: u32 = 0x0000_0001;
const MFT_ENUM_FLAG_ASYNCMFT: u32 = 0x0000_0002;
const MFT_ENUM_FLAG_HARDWARE: u32 = 0x0000_0004;
const MFT_ENUM_FLAG_SORTANDFILTER: u32 = 0x0000_0040;

const MFT_MESSAGE_COMMAND_DRAIN: u32 = 0x0000_0001;
const MFT_MESSAGE_SET_D3D_MANAGER: u32 = 0x0000_0002;
const MFT_MESSAGE_NOTIFY_BEGIN_STREAMING: u32 = 0x1000_0000;
const MFT_MESSAGE_NOTIFY_END_STREAMING: u32 = 0x1000_0001;
const MFT_MESSAGE_NOTIFY_END_OF_STREAM: u32 = 0x1000_0002;
const MFT_MESSAGE_NOTIFY_START_OF_STREAM: u32 = 0x1000_0003;

const ME_TRANSFORM_NEED_INPUT: u32 = 601;
const ME_TRANSFORM_HAVE_OUTPUT: u32 = 602;
const ME_TRANSFORM_DRAIN_COMPLETE: u32 = 603;
const MF_EVENT_FLAG_NO_WAIT: u32 = 0x0000_0001;

const MF_E_TRANSFORM_NEED_MORE_INPUT: i32 = 0xC00D_6D72u32 as i32;
const MF_E_TRANSFORM_STREAM_CHANGE: i32 = 0xC00D_6D61u32 as i32;
const MF_E_NO_EVENTS_AVAILABLE: i32 = 0xC00D_3E80u32 as i32;
const E_NOTIMPL: i32 = 0x8000_4001u32 as i32;

const MFT_OUTPUT_STREAM_PROVIDES_SAMPLES: u32 = 0x0000_0100;
const MFT_OUTPUT_STREAM_CAN_PROVIDE_SAMPLES: u32 = 0x0000_0200;

#[repr(C)]
#[derive(Default)]
struct MftOutputStreamInfo {
    flags: u32,
    size: u32,
    alignment: u32,
}

#[repr(C)]
struct MftOutputDataBuffer {
    stream_id: u32,
    sample: P,
    status: u32,
    events: P,
}

#[repr(C)]
struct ComVariant {
    vt: u16,
    w1: u16,
    w2: u16,
    w3: u16,
    val: u64,
    #[cfg(target_pointer_width = "64")]
    pad: u64,
}

impl ComVariant {
    fn u32(v: u32) -> Self {
        Self {
            vt: 19, // VT_UI4
            w1: 0,
            w2: 0,
            w3: 0,
            val: u64::from(v),
            #[cfg(target_pointer_width = "64")]
            pad: 0,
        }
    }

    fn bool_true() -> Self {
        Self {
            vt: 11, // VT_BOOL
            w1: 0,
            w2: 0,
            w3: 0,
            val: 0xFFFF, // VARIANT_TRUE (-1)
            #[cfg(target_pointer_width = "64")]
            pad: 0,
        }
    }
}

struct RawCom(P);
impl Drop for RawCom {
    fn drop(&mut self) {
        if !self.0.is_null() {
            // SAFETY: `self.0` holds one owned COM interface reference.
            unsafe { release(self.0) };
        }
    }
}

unsafe fn com_addref(ptr: P) -> RawCom {
    if !ptr.is_null() {
        // SAFETY: slot 1 is IUnknown::AddRef on a live COM object.
        unsafe {
            let table = *ptr.cast::<*const P>();
            let add_ref: unsafe extern "system" fn(P) -> u32 = std::mem::transmute(*table.add(1));
            add_ref(ptr);
        }
    }
    RawCom(ptr)
}

#[repr(C)]
struct MfD3d11Texture2DDesc {
    width: u32,
    height: u32,
    mip_levels: u32,
    array_size: u32,
    format: u32,
    sample_count: u32,
    sample_quality: u32,
    usage: u32,
    bind_flags: u32,
    cpu_access_flags: u32,
    misc_flags: u32,
}

#[repr(C)]
struct MfD3d11SubresourceData {
    p_sys_mem: *const u8,
    sys_mem_pitch: u32,
    sys_mem_slice_pitch: u32,
}

#[repr(C)]
struct D3d11VideoProcessorContentDesc {
    input_frame_format: u32,
    input_fps_num: u32,
    input_fps_den: u32,
    input_width: u32,
    input_height: u32,
    output_fps_num: u32,
    output_fps_den: u32,
    output_width: u32,
    output_height: u32,
    usage: u32,
}

#[repr(C)]
struct D3d11VideoProcessorInputViewDesc {
    fourcc: u32,
    view_dimension: u32,
    mip_slice: u32,
    array_slice: u32,
}

#[repr(C)]
struct D3d11VideoProcessorOutputViewDesc {
    view_dimension: u32,
    mip_slice: u32,
    first_array_slice: u32,
    array_size: u32,
}

#[repr(C)]
struct D3d11VideoProcessorStream {
    enable: i32,
    output_index: u32,
    input_frame_or_field: u32,
    past_frames: u32,
    future_frames: u32,
    pp_past_surfaces: P,
    p_input_surface: P,
    pp_future_surfaces: P,
    pp_past_surfaces_right: P,
    p_input_surface_right: P,
    pp_future_surfaces_right: P,
}

/// Hardware GPU BGRA (`DXGI_FORMAT_B8G8R8A8_UNORM`) -> NV12 / P010 color-space
/// converter & scaler powered by `ID3D11VideoDevice` + `ID3D11VideoContext::VideoProcessorBlt`.
/// Keeps WGC / DXGI frames 100% in GPU VRAM with zero CPU staging readback.
pub struct D3d11BgraToVideoProcessor {
    video_device: RawCom,
    video_context: RawCom,
    enumerator: RawCom,
    processor: RawCom,
    out_texture: RawCom,
    out_view: RawCom,
    src_w: u32,
    src_h: u32,
    dst_w: u32,
    dst_h: u32,
    pixel_format: PixelFormat,
    frame_index: u32,
}

impl D3d11BgraToVideoProcessor {
    /// Create a GPU video processor bound to `d3d11_device` (`ID3D11Device*`).
    ///
    /// # Safety
    /// `d3d11_device` must be a live `ID3D11Device*` created with video/BGRA support.
    pub unsafe fn new(
        d3d11_device: P,
        src_w: u32,
        src_h: u32,
        dst_w: u32,
        dst_h: u32,
        fps: u32,
        pixel_format: PixelFormat,
    ) -> R<Self> {
        if d3d11_device.is_null() {
            return Err("Null ID3D11Device for D3D11VideoProcessor".into());
        }
        let video_device = com_qi(d3d11_device, &IID_ID3D11_VIDEO_DEVICE)
            .ok_or("D3D11 device does not expose ID3D11VideoDevice")?;
        // ID3D11Device::GetImmediateContext is slot 40.
        let mut ctx_ptr = nil();
        let dev_tbl = *d3d11_device.cast::<*const P>();
        let get_ctx: unsafe extern "system" fn(P, *mut P) = std::mem::transmute(*dev_tbl.add(40));
        get_ctx(d3d11_device, &mut ctx_ptr);
        if ctx_ptr.is_null() {
            return Err("ID3D11Device::GetImmediateContext returned null".into());
        }
        let ctx = RawCom(ctx_ptr);
        let video_context = com_qi(ctx.0, &IID_ID3D11_VIDEO_CONTEXT)
            .ok_or("D3D11 context does not expose ID3D11VideoContext")?;

        let content_desc = D3d11VideoProcessorContentDesc {
            input_frame_format: 0, // D3D11_VIDEO_FRAME_FORMAT_PROGRESSIVE
            input_fps_num: fps.max(1),
            input_fps_den: 1,
            input_width: src_w,
            input_height: src_h,
            output_fps_num: fps.max(1),
            output_fps_den: 1,
            output_width: dst_w,
            output_height: dst_h,
            usage: 2, // D3D11_VIDEO_USAGE_OPTIMAL_SPEED
        };
        let mut enum_ptr = nil();
        let vd_tbl = *video_device.0.cast::<*const P>();
        // slot 10: ID3D11VideoDevice::CreateVideoProcessorEnumerator
        let create_enum: unsafe extern "system" fn(
            P,
            *const D3d11VideoProcessorContentDesc,
            *mut P,
        ) -> i32 = std::mem::transmute(*vd_tbl.add(10));
        ck(
            create_enum(video_device.0, &content_desc, &mut enum_ptr),
            "CreateVideoProcessorEnumerator",
        )?;
        let enumerator = RawCom(enum_ptr);

        let mut proc_ptr = nil();
        // slot 4: ID3D11VideoDevice::CreateVideoProcessor
        let create_proc: unsafe extern "system" fn(P, P, u32, *mut P) -> i32 =
            std::mem::transmute(*vd_tbl.add(4));
        ck(
            create_proc(video_device.0, enumerator.0, 0, &mut proc_ptr),
            "CreateVideoProcessor",
        )?;
        let processor = RawCom(proc_ptr);

        let dxgi_format = match pixel_format {
            PixelFormat::Nv12 => 103u32, // DXGI_FORMAT_NV12
            PixelFormat::P010 => 104u32, // DXGI_FORMAT_P010
        };
        let tex_desc = MfD3d11Texture2DDesc {
            width: dst_w,
            height: dst_h,
            mip_levels: 1,
            array_size: 1,
            format: dxgi_format,
            sample_count: 1,
            sample_quality: 0,
            usage: 0,           // D3D11_USAGE_DEFAULT
            bind_flags: 0x0020, // D3D11_BIND_RENDER_TARGET (required for VideoProcessorOutputView)
            cpu_access_flags: 0,
            misc_flags: 0,
        };
        let mut out_tex_ptr = nil();
        // slot 5: ID3D11Device::CreateTexture2D
        let create_tex: unsafe extern "system" fn(
            P,
            *const MfD3d11Texture2DDesc,
            *const MfD3d11SubresourceData,
            *mut P,
        ) -> i32 = std::mem::transmute(*dev_tbl.add(5));
        ck(
            create_tex(d3d11_device, &tex_desc, std::ptr::null(), &mut out_tex_ptr),
            "CreateTexture2D(VideoProcessor output NV12/P010)",
        )?;
        let out_texture = RawCom(out_tex_ptr);

        let ov_desc = D3d11VideoProcessorOutputViewDesc {
            view_dimension: 1, // D3D11_VPOV_DIMENSION_TEXTURE2D
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 0,
        };
        let mut ov_ptr = nil();
        // slot 9: ID3D11VideoDevice::CreateVideoProcessorOutputView
        let create_ov: unsafe extern "system" fn(
            P,
            P,
            P,
            *const D3d11VideoProcessorOutputViewDesc,
            *mut P,
        ) -> i32 = std::mem::transmute(*vd_tbl.add(9));
        ck(
            create_ov(
                video_device.0,
                out_texture.0,
                enumerator.0,
                &ov_desc,
                &mut ov_ptr,
            ),
            "CreateVideoProcessorOutputView",
        )?;
        let out_view = RawCom(ov_ptr);

        Ok(Self {
            video_device,
            video_context,
            enumerator,
            processor,
            out_texture,
            out_view,
            src_w,
            src_h,
            dst_w,
            dst_h,
            pixel_format,
            frame_index: 0,
        })
    }

    /// Convert a GPU-resident `B8G8R8A8_UNORM` `ID3D11Texture2D` directly into
    /// this processor's GPU NV12/P010 output `ID3D11Texture2D` via hardware
    /// `VideoProcessorBlt`, returning the raw output `ID3D11Texture2D*`.
    ///
    /// # Safety
    /// `bgra_texture` must be a live `ID3D11Texture2D*` on the same D3D11 device.
    pub unsafe fn convert_bgra_texture(&mut self, bgra_texture: P) -> R<P> {
        if bgra_texture.is_null() {
            return Err("Null input BGRA texture".into());
        }
        let iv_desc = D3d11VideoProcessorInputViewDesc {
            fourcc: 0,
            view_dimension: 1, // D3D11_VPIV_DIMENSION_TEXTURE2D
            mip_slice: 0,
            array_slice: 0,
        };
        let mut iv_ptr = nil();
        let vd_tbl = *self.video_device.0.cast::<*const P>();
        // slot 8: ID3D11VideoDevice::CreateVideoProcessorInputView
        let create_iv: unsafe extern "system" fn(
            P,
            P,
            P,
            *const D3d11VideoProcessorInputViewDesc,
            *mut P,
        ) -> i32 = std::mem::transmute(*vd_tbl.add(8));
        ck(
            create_iv(
                self.video_device.0,
                bgra_texture,
                self.enumerator.0,
                &iv_desc,
                &mut iv_ptr,
            ),
            "CreateVideoProcessorInputView",
        )?;
        let in_view = RawCom(iv_ptr);

        let stream = D3d11VideoProcessorStream {
            enable: 1,
            output_index: 0,
            input_frame_or_field: 0,
            past_frames: 0,
            future_frames: 0,
            pp_past_surfaces: nil(),
            p_input_surface: in_view.0,
            pp_future_surfaces: nil(),
            pp_past_surfaces_right: nil(),
            p_input_surface_right: nil(),
            pp_future_surfaces_right: nil(),
        };
        let vc_tbl = *self.video_context.0.cast::<*const P>();
        // slot 53: ID3D11VideoContext::VideoProcessorBlt
        let blt: unsafe extern "system" fn(
            P,
            P,
            P,
            u32,
            u32,
            *const D3d11VideoProcessorStream,
        ) -> i32 = std::mem::transmute(*vc_tbl.add(53));
        ck(
            blt(
                self.video_context.0,
                self.processor.0,
                self.out_view.0,
                self.frame_index,
                1,
                &stream,
            ),
            "ID3D11VideoContext::VideoProcessorBlt",
        )?;
        self.frame_index = self.frame_index.wrapping_add(1);
        Ok(self.out_texture.0)
    }

    pub fn matches(&self, src_w: u32, src_h: u32, dst_w: u32, dst_h: u32, pf: PixelFormat) -> bool {
        self.src_w == src_w
            && self.src_h == src_h
            && self.dst_w == dst_w
            && self.dst_h == dst_h
            && self.pixel_format == pf
    }
}

/// Owned D3D11 device + immediate context + `IMFDXGIDeviceManager` bound via
/// `ResetDevice`, enabling hardware MFTs that require `MFT_MESSAGE_SET_D3D_MANAGER`
/// and zero-copy GPU texture encoding (`MFCreateDXGISurfaceBuffer`).
struct MfD3d11Bridge {
    manager: RawCom,
    _context: Option<RawCom>,
    device: RawCom,
    _reset_token: u32,
}

impl MfD3d11Bridge {
    /// Wrap an existing caller-owned `ID3D11Device` (e.g. from `WgcSession::device_raw()`),
    /// or create a dedicated D3D11 hardware video device when `external_device` is null.
    fn open(external_device: P) -> R<Self> {
        let (device, context) = if !external_device.is_null() {
            // SAFETY: caller provides a live ID3D11Device pointer; AddRef keeps it alive.
            (unsafe { com_addref(external_device) }, None)
        } else {
            let mut dev = nil();
            let mut ctx = nil();
            let mut fl = 0u32;
            let mut created = false;
            // Prefer BGRA + VIDEO support (required by NV12/P010 hardware encoders), falling back cleanly.
            for flags in [0x0820u32, 0x0020u32, 0u32] {
                // SAFETY: valid out pointers for D3D11CreateDevice.
                let hr = unsafe {
                    D3D11CreateDevice(
                        nil(),
                        1, // D3D_DRIVER_TYPE_HARDWARE
                        0,
                        flags,
                        std::ptr::null(),
                        0,
                        7, // D3D11_SDK_VERSION
                        &mut dev,
                        &mut fl,
                        &mut ctx,
                    )
                };
                if hr >= 0 && !dev.is_null() {
                    created = true;
                    break;
                }
            }
            if !created {
                return Err("Could not create D3D11 hardware device for MF DXGI manager".into());
            }
            (RawCom(dev), (!ctx.is_null()).then_some(RawCom(ctx)))
        };

        // Enable ID3D10Multithread protection so Media Foundation worker threads can safely
        // share this D3D11 device concurrently with capture/compositor threads.
        // SAFETY: QI optional ID3D10Multithread on the live ID3D11Device.
        if let Some(mt) = unsafe { com_qi(device.0, &IID_ID3D10_MULTITHREAD) } {
            // SAFETY: slot 5 on ID3D10Multithread is SetMultithreadProtected(BOOL).
            unsafe {
                let table = *mt.0.cast::<*const P>();
                let set_mt: unsafe extern "system" fn(P, i32) -> i32 =
                    std::mem::transmute(*table.add(5));
                let _ = set_mt(mt.0, 1);
            }
        }

        let mut token: u32 = 0;
        let mut mgr_ptr = nil();
        // SAFETY: MFCreateDXGIDeviceManager writes reset token and IMFDXGIDeviceManager*.
        ck(
            unsafe { MFCreateDXGIDeviceManager(&mut token, &mut mgr_ptr) },
            "MFCreateDXGIDeviceManager",
        )?;
        if mgr_ptr.is_null() {
            return Err("MFCreateDXGIDeviceManager returned null".into());
        }
        let manager = RawCom(mgr_ptr);
        // SAFETY: slot 7 on IMFDXGIDeviceManager is ResetDevice(IUnknown*, UINT).
        let reset_hr = unsafe {
            let table = *manager.0.cast::<*const P>();
            let reset: unsafe extern "system" fn(P, P, u32) -> i32 =
                std::mem::transmute(*table.add(7));
            reset(manager.0, device.0, token)
        };
        ck(reset_hr, "IMFDXGIDeviceManager::ResetDevice")?;
        Ok(Self {
            manager,
            _context: context,
            device,
            _reset_token: token,
        })
    }

    /// Upload an NV12/P010 pixel buffer into a GPU `ID3D11Texture2D` on this device.
    fn create_video_texture(
        &self,
        pixel_format: PixelFormat,
        width: u32,
        height: u32,
        pixels: &[u8],
    ) -> R<RawCom> {
        let (dxgi_format, row_pitch) = match pixel_format {
            PixelFormat::Nv12 => (103u32, width),     // DXGI_FORMAT_NV12
            PixelFormat::P010 => (104u32, width * 2), // DXGI_FORMAT_P010
        };
        let desc = MfD3d11Texture2DDesc {
            width,
            height,
            mip_levels: 1,
            array_size: 1,
            format: dxgi_format,
            sample_count: 1,
            sample_quality: 0,
            usage: 0,      // D3D11_USAGE_DEFAULT
            bind_flags: 0, // Video encoder input texture
            cpu_access_flags: 0,
            misc_flags: 0,
        };
        let init = MfD3d11SubresourceData {
            p_sys_mem: pixels.as_ptr(),
            sys_mem_pitch: row_pitch,
            sys_mem_slice_pitch: pixels.len() as u32,
        };
        let mut tex_ptr = nil();
        // SAFETY: slot 5 on ID3D11Device is CreateTexture2D.
        let hr = unsafe {
            let table = *self.device.0.cast::<*const P>();
            let create_tex: unsafe extern "system" fn(
                P,
                *const MfD3d11Texture2DDesc,
                *const MfD3d11SubresourceData,
                *mut P,
            ) -> i32 = std::mem::transmute(*table.add(5));
            create_tex(self.device.0, &desc, &init, &mut tex_ptr)
        };
        ck(hr, "ID3D11Device::CreateTexture2D(NV12/P010)")?;
        if tex_ptr.is_null() {
            return Err("ID3D11Device::CreateTexture2D returned null".into());
        }
        Ok(RawCom(tex_ptr))
    }

    /// Wrap any GPU-resident `ID3D11Texture2D` into an `IMFSample` via
    /// `MFCreateDXGISurfaceBuffer` for zero-copy hardware MFT submission.
    fn make_dxgi_sample(texture_ptr: P, pts_hns: i64, dur_hns: i64) -> R<RawCom> {
        if texture_ptr.is_null() {
            return Err("Null D3D11 texture pointer".into());
        }
        let mut buf_ptr = nil();
        // SAFETY: MFCreateDXGISurfaceBuffer AddRefs `texture_ptr` and returns an IMFMediaBuffer.
        ck(
            unsafe {
                MFCreateDXGISurfaceBuffer(&IID_ID3D11_TEXTURE2D, texture_ptr, 0, 0, &mut buf_ptr)
            },
            "MFCreateDXGISurfaceBuffer",
        )?;
        let buf = RawCom(buf_ptr);
        // Media Foundation requires setting current length from IMF2DBuffer::GetContiguousLength.
        // SAFETY: QI IMF2DBuffer on the DXGI surface buffer.
        if let Some(buf2d) = unsafe { com_qi(buf.0, &IID_IMF2DBUFFER) } {
            let mut contig_len: u32 = 0;
            // SAFETY: slot 7 on IMF2DBuffer is GetContiguousLength.
            let len_hr = unsafe {
                let table = *buf2d.0.cast::<*const P>();
                let get_len: unsafe extern "system" fn(P, *mut u32) -> i32 =
                    std::mem::transmute(*table.add(7));
                get_len(buf2d.0, &mut contig_len)
            };
            if len_hr >= 0 && contig_len > 0 {
                // SAFETY: slot 6 on IMFMediaBuffer is SetCurrentLength.
                unsafe {
                    let table = *buf.0.cast::<*const P>();
                    let set_len: unsafe extern "system" fn(P, u32) -> i32 =
                        std::mem::transmute(*table.add(6));
                    let _ = set_len(buf.0, contig_len);
                }
            }
        }
        let mut sample_ptr = nil();
        // SAFETY: valid out pointer for MFCreateSample.
        ck(
            unsafe { MFCreateSample(&mut sample_ptr) },
            "MFCreateSample DXGI",
        )?;
        let sample = RawCom(sample_ptr);
        // SAFETY: IMFSample slots: 42 = AddBuffer, 36 = SetSampleTime, 38 = SetSampleDuration.
        unsafe {
            let table = *sample.0.cast::<*const P>();
            let add_buf: unsafe extern "system" fn(P, P) -> i32 =
                std::mem::transmute(*table.add(42));
            ck(add_buf(sample.0, buf.0), "AddBuffer DXGI")?;
            let set_ts: unsafe extern "system" fn(P, i64) -> i32 =
                std::mem::transmute(*table.add(36));
            ck(set_ts(sample.0, pts_hns), "SetSampleTime DXGI")?;
            let set_dur: unsafe extern "system" fn(P, i64) -> i32 =
                std::mem::transmute(*table.add(38));
            ck(set_dur(sample.0, dur_hns), "SetSampleDuration DXGI")?;
        }
        Ok(sample)
    }
}

unsafe fn com_qi(ptr: P, iid: &G) -> Option<RawCom> {
    if ptr.is_null() {
        return None;
    }
    let mut out = nil();
    // SAFETY: slot 0 is IUnknown::QueryInterface on a live COM object.
    let hr = unsafe {
        let table = *ptr.cast::<*const P>();
        let qi: unsafe extern "system" fn(P, *const G, *mut P) -> i32 = std::mem::transmute(*table);
        qi(ptr, iid, &mut out)
    };
    if hr >= 0 && !out.is_null() {
        Some(RawCom(out))
    } else {
        None
    }
}

unsafe fn codec_api_set(api: &RawCom, param: &G, val: ComVariant) -> bool {
    if api.0.is_null() {
        return false;
    }
    // SAFETY: slot 9 on ICodecAPI is SetValue(const GUID*, VARIANT*).
    let hr = unsafe {
        let table = *api.0.cast::<*const P>();
        let set_val: unsafe extern "system" fn(P, *const G, *const ComVariant) -> i32 =
            std::mem::transmute(*table.add(9));
        set_val(api.0, param, &val)
    };
    hr >= 0
}

unsafe fn attr_get_friendly_name(attr_ptr: P) -> Option<String> {
    if attr_ptr.is_null() {
        return None;
    }
    let mut wide: *mut u16 = std::ptr::null_mut();
    let mut len: u32 = 0;
    // SAFETY: slot 13 on IMFAttributes is GetAllocatedString.
    let hr = unsafe {
        let table = *attr_ptr.cast::<*const P>();
        let get_str: unsafe extern "system" fn(P, *const G, *mut *mut u16, *mut u32) -> i32 =
            std::mem::transmute(*table.add(13));
        get_str(attr_ptr, &MFT_FRIENDLY_NAME_ATTRIBUTE, &mut wide, &mut len)
    };
    if hr < 0 || wide.is_null() {
        return None;
    }
    // SAFETY: `wide` is a CoTaskMem-allocated UTF-16 buffer of `len` elements.
    let slice = unsafe { std::slice::from_raw_parts(wide, len as usize) };
    let text = String::from_utf16_lossy(slice).trim().to_owned();
    // SAFETY: allocated by GetAllocatedString via CoTaskMemAlloc.
    unsafe { CoTaskMemFree(wide) };
    (!text.is_empty()).then_some(text)
}

/// Real-time low-latency Windows Media Foundation H.264 `IMFTransform` live
/// encoder (supports Qualcomm VPU, NVIDIA NVENC, Intel QSV, AMD AMF hardware
/// MFTs with full async event-generator handling, `ICodecAPI` dynamic bitrate
/// and on-demand IDR keyframes, outputting AVCC + `avcC` frames directly).
pub struct MfH264LiveEncoder {
    events: Option<RawCom>,
    codec_api: Option<RawCom>,
    mft: RawCom,
    activate: RawCom,
    video_proc: Option<D3d11BgraToVideoProcessor>,
    d3d11_bridge: Option<MfD3d11Bridge>,
    in_stream_id: u32,
    out_stream_id: u32,
    provides_samples: bool,
    out_buf_size: u32,
    codec: VideoCodec,
    pixel_format: PixelFormat,
    width: u32,
    height: u32,
    fps: u32,
    applied_bitrate_bps: u32,
    hardware: bool,
    d3d11_aware: bool,
    friendly_name: String,
    packer: crate::h264_annexb::LiveBitstreamPacker,
    pending_need_input: usize,
    emitted_any: bool,
    // Keep Session LAST so all COM objects release before MFShutdown/CoUninitialize.
    _session: Session,
}

/// Multi-codec Windows Media Foundation live hardware encoder supporting
/// H.264 (NV12), HEVC (8-bit NV12 & 10-bit P010), and AV1 (NV12 & P010).
pub type MfLiveVideoEncoder = MfH264LiveEncoder;

fn map_mf_live_codec(codec: VideoCodec) -> crate::h264_annexb::LiveVideoCodec {
    match codec {
        VideoCodec::H264 => crate::h264_annexb::LiveVideoCodec::H264,
        VideoCodec::Hevc => crate::h264_annexb::LiveVideoCodec::Hevc,
        VideoCodec::Av1 => crate::h264_annexb::LiveVideoCodec::Av1,
    }
}

impl MfH264LiveEncoder {
    /// Open a live H.264 Media Foundation MFT encoder (`NV12` -> `H264`).
    pub fn open(
        width: u32,
        height: u32,
        fps: u32,
        bitrate_kbps: u32,
        gop_frames: u32,
        hardware_only: bool,
    ) -> R<Self> {
        Self::open_codec(
            VideoCodec::H264,
            PixelFormat::Nv12,
            width,
            height,
            fps,
            bitrate_kbps,
            gop_frames,
            hardware_only,
        )
    }

    /// Open a live Media Foundation hardware/software MFT encoder for any supported
    /// codec (`H264`, `Hevc`, `Av1`) and input format (`Nv12` 8-bit or `P010` 10-bit).
    #[allow(clippy::too_many_arguments)]
    pub fn open_codec(
        codec: VideoCodec,
        pixel_format: PixelFormat,
        width: u32,
        height: u32,
        fps: u32,
        bitrate_kbps: u32,
        gop_frames: u32,
        hardware_only: bool,
    ) -> R<Self> {
        Self::open_codec_internal(
            codec,
            pixel_format,
            width,
            height,
            fps,
            bitrate_kbps,
            gop_frames,
            hardware_only,
            false,
            nil(),
        )
    }

    /// Open a live Media Foundation hardware MFT bound to a D3D11 device via
    /// `IMFDXGIDeviceManager` (`MFT_MESSAGE_SET_D3D_MANAGER`) for zero-copy GPU
    /// `ID3D11Texture2D` encoding (pass `WgcSession::device_raw()`, or null to
    /// create a dedicated hardware video D3D11 device).
    ///
    /// # Safety
    /// `external_d3d11_device` must either be null or a live `ID3D11Device*`.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn open_codec_d3d11(
        external_d3d11_device: P,
        codec: VideoCodec,
        pixel_format: PixelFormat,
        width: u32,
        height: u32,
        fps: u32,
        bitrate_kbps: u32,
        gop_frames: u32,
    ) -> R<Self> {
        Self::open_codec_internal(
            codec,
            pixel_format,
            width,
            height,
            fps,
            bitrate_kbps,
            gop_frames,
            true,
            true,
            external_d3d11_device,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn open_codec_internal(
        codec: VideoCodec,
        pixel_format: PixelFormat,
        width: u32,
        height: u32,
        fps: u32,
        bitrate_kbps: u32,
        gop_frames: u32,
        hardware_only: bool,
        use_d3d11: bool,
        external_d3d11_device: P,
    ) -> R<Self> {
        if width < 16 || height < 16 || width % 2 != 0 || height % 2 != 0 {
            return Err(format!("Invalid live video dimensions: {width}x{height}"));
        }
        let session = Session::new()?;
        let attempts: &[(u32, bool)] = if hardware_only {
            &[(MFT_ENUM_FLAG_HARDWARE | MFT_ENUM_FLAG_SORTANDFILTER, true)]
        } else {
            &[
                (MFT_ENUM_FLAG_HARDWARE | MFT_ENUM_FLAG_SORTANDFILTER, true),
                (
                    MFT_ENUM_FLAG_SYNCMFT | MFT_ENUM_FLAG_ASYNCMFT | MFT_ENUM_FLAG_SORTANDFILTER,
                    false,
                ),
            ]
        };
        let mut last_err = format!("No Media Foundation {:?} encoder available", codec);
        for &(flags, is_hw) in attempts {
            match Self::try_open_with_flags(
                session.clone(),
                codec,
                pixel_format,
                flags,
                is_hw,
                width,
                height,
                fps.max(1),
                crate::encode_settings::normalize_live_bitrate_kbps(bitrate_kbps),
                gop_frames.max(1),
                use_d3d11,
                external_d3d11_device,
            ) {
                Ok(enc) => return Ok(enc),
                Err(e) => last_err = e,
            }
        }
        Err(last_err)
    }

    #[allow(clippy::too_many_arguments)]
    fn try_open_with_flags(
        session: Session,
        codec: VideoCodec,
        pixel_format: PixelFormat,
        flags: u32,
        is_hw: bool,
        width: u32,
        height: u32,
        fps: u32,
        bitrate_kbps: u32,
        gop_frames: u32,
        use_d3d11: bool,
        external_d3d11_device: P,
    ) -> R<Self> {
        let input = RegisterType {
            major: VID,
            subtype: kind(pixel_format.fourcc()),
        };
        let output = RegisterType {
            major: VID,
            subtype: kind(codec.fourcc()),
        };
        let mut activates: *mut P = nil();
        let mut count: u32 = 0;
        // SAFETY: valid category, register types, and out pointers under live MF session.
        let hr = unsafe {
            MFTEnumEx(
                VIDEO_ENCODER,
                flags,
                &input,
                &output,
                &mut activates,
                &mut count,
            )
        };
        ck(hr, "MFTEnumEx video encoder")?;
        if activates.is_null() || count == 0 {
            if !activates.is_null() {
                // SAFETY: free empty allocation returned by MFTEnumEx.
                unsafe { CoTaskMemFree(activates.cast()) };
            }
            return Err(format!(
                "No matching {:?}/{:?} Media Foundation MFT",
                codec, pixel_format
            ));
        }
        // Take ownership of every returned IMFActivate pointer so none leak on early return.
        let mut owned_activates = Vec::with_capacity(count as usize);
        for i in 0..count as usize {
            // SAFETY: MFTEnumEx populated `count` slots.
            let ptr = unsafe { *activates.add(i) };
            if !ptr.is_null() {
                owned_activates.push(RawCom(ptr));
            }
        }
        // SAFETY: array itself is freed now that every IMFActivate is wrapped in RawCom.
        unsafe { CoTaskMemFree(activates.cast()) };

        let mut last_err = format!("Could not activate {:?} MFT", codec);
        for activate in owned_activates {
            match Self::init_activate(
                session.clone(),
                codec,
                pixel_format,
                activate,
                is_hw,
                width,
                height,
                fps,
                bitrate_kbps,
                gop_frames,
                use_d3d11,
                external_d3d11_device,
            ) {
                Ok(enc) => return Ok(enc),
                Err(e) => last_err = e,
            }
        }
        Err(last_err)
    }

    #[allow(clippy::too_many_arguments)]
    fn init_activate(
        session: Session,
        codec: VideoCodec,
        pixel_format: PixelFormat,
        activate: RawCom,
        is_hw: bool,
        width: u32,
        height: u32,
        fps: u32,
        bitrate_kbps: u32,
        gop_frames: u32,
        use_d3d11: bool,
        external_d3d11_device: P,
    ) -> R<Self> {
        let live_codec = map_mf_live_codec(codec);
        // SAFETY: `activate` is a live IMFActivate inheriting IMFAttributes.
        let friendly_name = unsafe { attr_get_friendly_name(activate.0) }.unwrap_or_else(|| {
            if is_hw {
                format!("Hardware {} MFT", live_codec.label())
            } else {
                format!("Software {} MFT", live_codec.label())
            }
        });

        let mut mft_ptr = nil();
        // SAFETY: slot 33 on IMFActivate is ActivateObject(REFIID, void**).
        let hr = unsafe {
            let table = *activate.0.cast::<*const P>();
            let act_fn: unsafe extern "system" fn(P, *const G, *mut P) -> i32 =
                std::mem::transmute(*table.add(33));
            act_fn(activate.0, &IID_IMFTRANSFORM, &mut mft_ptr)
        };
        ck(hr, "ActivateObject IMFTransform")?;
        if mft_ptr.is_null() {
            return Err("ActivateObject returned null IMFTransform".into());
        }
        let mft = RawCom(mft_ptr);

        // Unlock async MFTs (nearly all Windows hardware encoders are async MFTs) and
        // check MF_SA_D3D11_AWARE so D3D11-backed hardware MFTs (including Qualcomm AV1)
        // receive a valid IMFDXGIDeviceManager BEFORE media-type negotiation.
        let mut attr_ptr = nil();
        // SAFETY: slot 8 on IMFTransform is GetAttributes(IMFAttributes**).
        let attr_hr = unsafe {
            let table = *mft.0.cast::<*const P>();
            let get_attr: unsafe extern "system" fn(P, *mut P) -> i32 =
                std::mem::transmute(*table.add(8));
            get_attr(mft.0, &mut attr_ptr)
        };
        let mut events: Option<RawCom> = None;
        let mut d3d11_aware = false;
        if attr_hr >= 0 && !attr_ptr.is_null() {
            let attrs = RawCom(attr_ptr);
            let mut is_async: u32 = 0;
            let mut is_d3d11: u32 = 0;
            // SAFETY: slot 7 on IMFAttributes is GetUINT32.
            let has_async = unsafe {
                let table = *attrs.0.cast::<*const P>();
                let get_u32: unsafe extern "system" fn(P, *const G, *mut u32) -> i32 =
                    std::mem::transmute(*table.add(7));
                if get_u32(attrs.0, &MF_SA_D3D11_AWARE, &mut is_d3d11) >= 0 && is_d3d11 != 0 {
                    d3d11_aware = true;
                }
                get_u32(attrs.0, &MF_TRANSFORM_ASYNC, &mut is_async) >= 0 && is_async != 0
            };
            if has_async {
                // SAFETY: slot 21 on IMFAttributes is SetUINT32.
                let unlock_hr = unsafe {
                    let table = *attrs.0.cast::<*const P>();
                    let set_u32: unsafe extern "system" fn(P, *const G, u32) -> i32 =
                        std::mem::transmute(*table.add(21));
                    set_u32(attrs.0, &MF_TRANSFORM_ASYNC_UNLOCK, 1)
                };
                ck(unlock_hr, "Unlock async video MFT")?;
                // SAFETY: query IMFMediaEventGenerator on unlocked async MFT.
                events = unsafe { com_qi(mft.0, &IID_IMFMEDIAEVENTGENERATOR) };
                if events.is_none() {
                    return Err("Async video MFT missing IMFMediaEventGenerator".into());
                }
            }
        }

        // Attach IMFDXGIDeviceManager when requested for zero-copy GPU D3D11 texture input.
        let mut d3d11_bridge: Option<MfD3d11Bridge> = None;
        if use_d3d11 && is_hw && d3d11_aware {
            if let Ok(bridge) = MfD3d11Bridge::open(external_d3d11_device) {
                // SAFETY: slot 23 on IMFTransform is ProcessMessage(MFT_MESSAGE_SET_D3D_MANAGER, IMFDXGIDeviceManager*).
                let dm_hr = unsafe {
                    let table = *mft.0.cast::<*const P>();
                    let pm: unsafe extern "system" fn(P, u32, usize) -> i32 =
                        std::mem::transmute(*table.add(23));
                    pm(
                        mft.0,
                        MFT_MESSAGE_SET_D3D_MANAGER,
                        bridge.manager.0 as usize,
                    )
                };
                if dm_hr >= 0 {
                    d3d11_bridge = Some(bridge);
                }
            }
        }

        // Resolve stream IDs (E_NOTIMPL means stream IDs are 0 and 0).
        let (mut in_stream_id, mut out_stream_id) = (0u32, 0u32);
        // SAFETY: slot 5 on IMFTransform is GetStreamIDs.
        let id_hr = unsafe {
            let table = *mft.0.cast::<*const P>();
            let get_ids: unsafe extern "system" fn(P, u32, *mut u32, u32, *mut u32) -> i32 =
                std::mem::transmute(*table.add(5));
            get_ids(mft.0, 1, &mut in_stream_id, 1, &mut out_stream_id)
        };
        if id_hr != 0 && id_hr != E_NOTIMPL {
            in_stream_id = 0;
            out_stream_id = 0;
        }

        // Configure ICodecAPI for low-latency live streaming (best-effort per driver).
        // Note: Qualcomm/Windows AV1 hardware MFTs stall if low-latency/CBR overrides are
        // forced before stream start, so AV1 only applies mean bitrate and GOP size.
        // SAFETY: query optional ICodecAPI on the live MFT.
        let codec_api = unsafe { com_qi(mft.0, &IID_ICODECAPI) };
        let bitrate_bps = crate::encode_settings::live_bitrate_bps_u32(bitrate_kbps);
        if let Some(ref api) = codec_api {
            // SAFETY: `api` is a valid ICodecAPI handle.
            unsafe {
                if codec != VideoCodec::Av1 {
                    let _ =
                        codec_api_set(api, &CODECAPI_AV_LOW_LATENCY_MODE, ComVariant::bool_true());
                    let _ = codec_api_set(
                        api,
                        &CODECAPI_AV_ENC_COMMON_RATE_CONTROL_MODE,
                        ComVariant::u32(0),
                    );
                }
                let _ = codec_api_set(
                    api,
                    &CODECAPI_AV_ENC_COMMON_MEAN_BIT_RATE,
                    ComVariant::u32(bitrate_bps),
                );
                let _ = codec_api_set(
                    api,
                    &CODECAPI_AV_ENC_MPV_GOP_SIZE,
                    ComVariant::u32(gop_frames),
                );
            }
        }

        // Output type MUST be set before input type on Windows Video Encoder MFTs.
        // Try preferred codec profile first (H.264 Main/Baseline, HEVC Main10/Main), then unconstrained.
        // AV1 uses its own OBU sequence header profile and must not set MF_MT_MPEG2_PROFILE.
        let profile_candidates: &[Option<u32>] = match (codec, pixel_format) {
            (VideoCodec::H264, _) => &[Some(77u32), Some(66u32), None],
            (VideoCodec::Hevc, PixelFormat::P010) => &[Some(2u32), None],
            (VideoCodec::Hevc, PixelFormat::Nv12) => &[Some(1u32), None],
            (VideoCodec::Av1, _) => &[None],
        };
        let mut out_set_ok = false;
        let mut last_out_hr = -1i32;
        for &profile_opt in profile_candidates {
            let candidate = C::video_output_type(codec)?;
            candidate.geometry((width, height), (1, 1), (fps, 1))?;
            candidate.u(AVERAGE_BITRATE, bitrate_bps)?;
            if codec != VideoCodec::Av1 {
                candidate.u(KEYFRAME_SPACING, gop_frames)?;
            }
            if let Some(prof) = profile_opt {
                let _ = candidate.u(MF_MT_MPEG2_PROFILE, prof);
            }
            // SAFETY: slot 16 on IMFTransform is SetOutputType.
            let hr = unsafe {
                let table = *mft.0.cast::<*const P>();
                let set_out: unsafe extern "system" fn(P, u32, P, u32) -> i32 =
                    std::mem::transmute(*table.add(16));
                set_out(mft.0, out_stream_id, candidate.0, 0)
            };
            last_out_hr = hr;
            if hr >= 0 {
                out_set_ok = true;
                break;
            }
        }
        if !out_set_ok {
            return ck(last_out_hr, "SetOutputType").map(|_| unreachable!());
        }

        let in_type = C::video_input_type(pixel_format, (width, height), (1, 1), (fps, 1))?;
        // SAFETY: slot 15 on IMFTransform is SetInputType.
        let in_hr = unsafe {
            let table = *mft.0.cast::<*const P>();
            let set_in: unsafe extern "system" fn(P, u32, P, u32) -> i32 =
                std::mem::transmute(*table.add(15));
            set_in(mft.0, in_stream_id, in_type.0, 0)
        };
        ck(in_hr, "SetInputType")?;

        // Re-apply ICodecAPI settings after media types (some hardware MFTs reset defaults on SetInputType).
        if let Some(ref api) = codec_api {
            // SAFETY: `api` is live.
            unsafe {
                if codec != VideoCodec::Av1 {
                    let _ =
                        codec_api_set(api, &CODECAPI_AV_LOW_LATENCY_MODE, ComVariant::bool_true());
                }
                let _ = codec_api_set(
                    api,
                    &CODECAPI_AV_ENC_COMMON_MEAN_BIT_RATE,
                    ComVariant::u32(bitrate_bps),
                );
                let _ = codec_api_set(
                    api,
                    &CODECAPI_AV_ENC_MPV_GOP_SIZE,
                    ComVariant::u32(gop_frames),
                );
            }
        }

        let mut out_info = MftOutputStreamInfo::default();
        // SAFETY: slot 7 on IMFTransform is GetOutputStreamInfo.
        let info_hr = unsafe {
            let table = *mft.0.cast::<*const P>();
            let get_info: unsafe extern "system" fn(P, u32, *mut MftOutputStreamInfo) -> i32 =
                std::mem::transmute(*table.add(7));
            get_info(mft.0, out_stream_id, &mut out_info)
        };
        ck(info_hr, "GetOutputStreamInfo")?;
        let provides_samples = (out_info.flags
            & (MFT_OUTPUT_STREAM_PROVIDES_SAMPLES | MFT_OUTPUT_STREAM_CAN_PROVIDE_SAMPLES))
            != 0;
        let out_buf_size = out_info.size.max(width.saturating_mul(height).max(65_536));

        let mut enc = Self {
            _session: session,
            mft,
            activate,
            video_proc: None,
            d3d11_bridge,
            events,
            codec_api,
            in_stream_id,
            out_stream_id,
            provides_samples,
            out_buf_size,
            codec,
            pixel_format,
            width,
            height,
            fps,
            applied_bitrate_bps: bitrate_bps,
            hardware: is_hw,
            d3d11_aware,
            friendly_name,
            packer: crate::h264_annexb::LiveBitstreamPacker::new(live_codec),
            pending_need_input: 0,
            emitted_any: false,
        };
        enc.refresh_applied_bitrate_bps();
        enc.seed_sequence_header_from_output_type();
        enc.process_message(MFT_MESSAGE_NOTIFY_BEGIN_STREAMING)?;
        enc.process_message(MFT_MESSAGE_NOTIFY_START_OF_STREAM)?;
        Ok(enc)
    }

    pub fn friendly_name(&self) -> &str {
        &self.friendly_name
    }

    pub fn is_hardware(&self) -> bool {
        self.hardware
    }

    pub fn is_d3d11_active(&self) -> bool {
        self.d3d11_bridge.is_some()
    }

    pub fn is_d3d11_aware(&self) -> bool {
        self.d3d11_aware
    }

    /// Raw `ID3D11Device*` bound to this encoder's `IMFDXGIDeviceManager`, if active.
    pub fn d3d11_device_raw(&self) -> P {
        self.d3d11_bridge.as_ref().map_or(nil(), |b| b.device.0)
    }

    pub fn codec(&self) -> VideoCodec {
        self.codec
    }

    pub fn pixel_format(&self) -> PixelFormat {
        self.pixel_format
    }

    pub fn config_record(&self) -> Option<Vec<u8>> {
        self.packer.config_record()
    }

    pub fn avcc_record(&self) -> Option<Vec<u8>> {
        self.packer.config_record()
    }

    pub fn applied_bitrate_kbps(&self) -> u32 {
        crate::encode_settings::applied_bitrate_kbps_from_bps(u64::from(self.applied_bitrate_bps))
    }

    /// Dynamically adjust target bitrate while streaming without restarting the MFT.
    pub fn set_bitrate_kbps(&mut self, bitrate_kbps: u32) -> bool {
        if let Some(ref api) = self.codec_api {
            let bps = crate::encode_settings::live_bitrate_bps_u32(bitrate_kbps);
            // SAFETY: `api` is live for the lifetime of `self`.
            let ok = unsafe {
                codec_api_set(
                    api,
                    &CODECAPI_AV_ENC_COMMON_MEAN_BIT_RATE,
                    ComVariant::u32(bps),
                )
            };
            if ok {
                self.applied_bitrate_bps = bps;
            }
            ok
        } else {
            false
        }
    }

    fn refresh_applied_bitrate_bps(&mut self) {
        let mut ty_ptr = nil();
        // SAFETY: slot 18 on IMFTransform is GetOutputCurrentType.
        let hr = unsafe {
            let table = *self.mft.0.cast::<*const P>();
            let get_ty: unsafe extern "system" fn(P, u32, *mut P) -> i32 =
                std::mem::transmute(*table.add(18));
            get_ty(self.mft.0, self.out_stream_id, &mut ty_ptr)
        };
        if hr < 0 || ty_ptr.is_null() {
            return;
        }
        let ty = RawCom(ty_ptr);
        let mut actual_bps: u32 = 0;
        // SAFETY: slot 7 on IMFAttributes is GetUINT32.
        let got_hr = unsafe {
            let table = *ty.0.cast::<*const P>();
            let get_u32: unsafe extern "system" fn(P, *const G, *mut u32) -> i32 =
                std::mem::transmute(*table.add(7));
            get_u32(ty.0, &AVERAGE_BITRATE, &mut actual_bps)
        };
        if got_hr >= 0 && actual_bps > 0 {
            self.applied_bitrate_bps = actual_bps;
        }
    }

    fn process_message(&self, msg: u32) -> R<()> {
        // SAFETY: slot 23 on IMFTransform is ProcessMessage(MFT_MESSAGE_TYPE, ULONG_PTR).
        let hr = unsafe {
            let table = *self.mft.0.cast::<*const P>();
            let pm: unsafe extern "system" fn(P, u32, usize) -> i32 =
                std::mem::transmute(*table.add(23));
            pm(self.mft.0, msg, 0)
        };
        if hr == E_NOTIMPL {
            Ok(())
        } else {
            ck(hr, "MFT ProcessMessage")
        }
    }

    fn seed_sequence_header_from_output_type(&mut self) {
        let mut ty_ptr = nil();
        // SAFETY: slot 18 on IMFTransform is GetOutputCurrentType.
        let hr = unsafe {
            let table = *self.mft.0.cast::<*const P>();
            let get_ty: unsafe extern "system" fn(P, u32, *mut P) -> i32 =
                std::mem::transmute(*table.add(18));
            get_ty(self.mft.0, self.out_stream_id, &mut ty_ptr)
        };
        if hr < 0 || ty_ptr.is_null() {
            return;
        }
        let ty = RawCom(ty_ptr);
        let mut blob_len: u32 = 0;
        // SAFETY: slot 14 on IMFAttributes is GetBlobSize, slot 15 is GetBlob.
        let got = unsafe {
            let table = *ty.0.cast::<*const P>();
            let get_size: unsafe extern "system" fn(P, *const G, *mut u32) -> i32 =
                std::mem::transmute(*table.add(14));
            if get_size(ty.0, &MF_MT_MPEG_SEQUENCE_HEADER, &mut blob_len) >= 0 && blob_len >= 8 {
                let mut blob = vec![0u8; blob_len as usize];
                let get_blob: unsafe extern "system" fn(
                    P,
                    *const G,
                    *mut u8,
                    u32,
                    *mut u32,
                ) -> i32 = std::mem::transmute(*table.add(15));
                if get_blob(
                    ty.0,
                    &MF_MT_MPEG_SEQUENCE_HEADER,
                    blob.as_mut_ptr(),
                    blob_len,
                    &mut blob_len,
                ) >= 0
                {
                    blob.truncate(blob_len as usize);
                    Some(blob)
                } else {
                    None
                }
            } else {
                None
            }
        };
        if let Some(blob) = got {
            let _ = self.packer.pack(&blob);
        }
    }

    fn make_input_sample(&self, pixels: &[u8], pts_hns: i64, dur_hns: i64) -> R<RawCom> {
        // When the MFT has an active D3D11 device manager (e.g. Qualcomm AV1 / NVENC / Intel QSV),
        // upload directly into a GPU NV12/P010 ID3D11Texture2D wrapped via MFCreateDXGISurfaceBuffer.
        if let Some(ref bridge) = self.d3d11_bridge {
            if let Ok(tex) =
                bridge.create_video_texture(self.pixel_format, self.width, self.height, pixels)
            {
                if let Ok(sample) = MfD3d11Bridge::make_dxgi_sample(tex.0, pts_hns, dur_hns) {
                    return Ok(sample);
                }
            }
        }
        let mut buf_ptr = nil();
        // SAFETY: valid buffer length and out pointer under live MF session.
        ck(
            unsafe { MFCreateMemoryBuffer(pixels.len() as u32, &mut buf_ptr) },
            "MFCreateMemoryBuffer input",
        )?;
        let buf = RawCom(buf_ptr);
        let mut raw_ptr: *mut u8 = std::ptr::null_mut();
        let (mut max_len, mut cur_len) = (0u32, 0u32);
        // SAFETY: slot 3 on IMFMediaBuffer is Lock, slot 4 is Unlock, slot 6 is SetCurrentLength.
        unsafe {
            let table = *buf.0.cast::<*const P>();
            let lock: unsafe extern "system" fn(P, *mut *mut u8, *mut u32, *mut u32) -> i32 =
                std::mem::transmute(*table.add(3));
            ck(
                lock(buf.0, &mut raw_ptr, &mut max_len, &mut cur_len),
                "Lock input NV12",
            )?;
            if raw_ptr.is_null() || (max_len as usize) < pixels.len() {
                let unlock: unsafe extern "system" fn(P) -> i32 =
                    std::mem::transmute(*table.add(4));
                let _ = unlock(buf.0);
                return Err("Input NV12 buffer too small".into());
            }
            std::ptr::copy_nonoverlapping(pixels.as_ptr(), raw_ptr, pixels.len());
            let unlock: unsafe extern "system" fn(P) -> i32 = std::mem::transmute(*table.add(4));
            ck(unlock(buf.0), "Unlock input NV12")?;
            let set_len: unsafe extern "system" fn(P, u32) -> i32 =
                std::mem::transmute(*table.add(6));
            ck(
                set_len(buf.0, pixels.len() as u32),
                "SetCurrentLength input NV12",
            )?;
        }
        let mut sample_ptr = nil();
        // SAFETY: valid out pointer for MFCreateSample.
        ck(
            unsafe { MFCreateSample(&mut sample_ptr) },
            "MFCreateSample input",
        )?;
        let sample = RawCom(sample_ptr);
        // SAFETY: IMFSample slots: 42 = AddBuffer, 36 = SetSampleTime, 38 = SetSampleDuration.
        unsafe {
            let table = *sample.0.cast::<*const P>();
            let add_buf: unsafe extern "system" fn(P, P) -> i32 =
                std::mem::transmute(*table.add(42));
            ck(add_buf(sample.0, buf.0), "AddBuffer input")?;
            let set_ts: unsafe extern "system" fn(P, i64) -> i32 =
                std::mem::transmute(*table.add(36));
            ck(set_ts(sample.0, pts_hns), "SetSampleTime input")?;
            let set_dur: unsafe extern "system" fn(P, i64) -> i32 =
                std::mem::transmute(*table.add(38));
            ck(set_dur(sample.0, dur_hns), "SetSampleDuration input")?;
        }
        Ok(sample)
    }

    /// Encode a caller-owned GPU-resident `ID3D11Texture2D` (zero-copy, matching
    /// `self.pixel_format()` and the bound `IMFDXGIDeviceManager` device).
    ///
    /// # Safety
    /// `texture_ptr` must be a live `ID3D11Texture2D` on the encoder's D3D11 device.
    pub unsafe fn encode_d3d11_texture(
        &mut self,
        texture_ptr: P,
        pts_hns: i64,
        dur_hns: i64,
        force_keyframe: bool,
    ) -> R<Vec<crate::h264_annexb::EncodedVideoFrame>> {
        let sample = MfD3d11Bridge::make_dxgi_sample(texture_ptr, pts_hns, dur_hns)?;
        self.encode_sample(sample, force_keyframe)
    }

    /// True zero-copy Windows Graphics Capture -> GPU `ID3D11VideoProcessor`
    /// (BGRA -> NV12/P010 in VRAM) -> Hardware Media Foundation MFT encode.
    ///
    /// # Safety
    /// `bgra_texture` must be a live `DXGI_FORMAT_B8G8R8A8_UNORM` `ID3D11Texture2D*`
    /// on the same D3D11 device bound to this encoder via `open_codec_d3d11`.
    pub unsafe fn encode_bgra_d3d11_texture(
        &mut self,
        bgra_texture: P,
        src_w: u32,
        src_h: u32,
        pts_hns: i64,
        dur_hns: i64,
        force_keyframe: bool,
    ) -> R<Vec<crate::h264_annexb::EncodedVideoFrame>> {
        let device_ptr = self
            .d3d11_bridge
            .as_ref()
            .ok_or("Encoder was not opened with open_codec_d3d11")?
            .device
            .0;
        let need_new = self
            .video_proc
            .as_ref()
            .is_none_or(|vp| !vp.matches(src_w, src_h, self.width, self.height, self.pixel_format));
        if need_new {
            self.video_proc = Some(D3d11BgraToVideoProcessor::new(
                device_ptr,
                src_w,
                src_h,
                self.width,
                self.height,
                self.fps,
                self.pixel_format,
            )?);
        }
        let nv12_tex = self
            .video_proc
            .as_mut()
            .unwrap()
            .convert_bgra_texture(bgra_texture)?;
        self.encode_d3d11_texture(nv12_tex, pts_hns, dur_hns, force_keyframe)
    }

    fn pull_one_output(&mut self) -> R<Option<crate::h264_annexb::EncodedVideoFrame>> {
        for _retry in 0..2 {
            let mut allocated_sample: Option<RawCom> = None;
            let sample_ptr = if self.provides_samples {
                nil()
            } else {
                let mut buf_ptr = nil();
                // SAFETY: allocate output bitstream buffer sized by GetOutputStreamInfo.
                ck(
                    unsafe { MFCreateMemoryBuffer(self.out_buf_size, &mut buf_ptr) },
                    "MFCreateMemoryBuffer out",
                )?;
                let buf = RawCom(buf_ptr);
                let mut s_ptr = nil();
                // SAFETY: allocate output sample container.
                ck(unsafe { MFCreateSample(&mut s_ptr) }, "MFCreateSample out")?;
                let sample = RawCom(s_ptr);
                // SAFETY: slot 42 is IMFSample::AddBuffer.
                unsafe {
                    let table = *sample.0.cast::<*const P>();
                    let add_buf: unsafe extern "system" fn(P, P) -> i32 =
                        std::mem::transmute(*table.add(42));
                    ck(add_buf(sample.0, buf.0), "AddBuffer out")?;
                }
                let raw = sample.0;
                allocated_sample = Some(sample);
                raw
            };
            let mut out_buf = MftOutputDataBuffer {
                stream_id: self.out_stream_id,
                sample: sample_ptr,
                status: 0,
                events: nil(),
            };
            let mut status: u32 = 0;
            // SAFETY: slot 25 on IMFTransform is ProcessOutput.
            let hr = unsafe {
                let table = *self.mft.0.cast::<*const P>();
                let proc_out: unsafe extern "system" fn(
                    P,
                    u32,
                    u32,
                    *mut MftOutputDataBuffer,
                    *mut u32,
                ) -> i32 = std::mem::transmute(*table.add(25));
                proc_out(self.mft.0, 0, 1, &mut out_buf, &mut status)
            };
            if !out_buf.events.is_null() {
                // SAFETY: release optional IMFCollection returned by ProcessOutput.
                unsafe { release(out_buf.events) };
            }
            // If the MFT provided its own sample, wrap it in RawCom so it is always released.
            let returned_sample = if self.provides_samples && !out_buf.sample.is_null() {
                Some(RawCom(out_buf.sample))
            } else {
                allocated_sample
            };
            if hr == MF_E_TRANSFORM_NEED_MORE_INPUT {
                return Ok(None);
            }
            if hr == MF_E_TRANSFORM_STREAM_CHANGE {
                self.handle_output_stream_change()?;
                continue;
            }
            ck(hr, "MFT ProcessOutput")?;
            let Some(sample) = returned_sample else {
                return Ok(None);
            };
            let bytes = Self::read_sample_bytes(&sample)?;
            return Ok(self.packer.pack(&bytes));
        }
        Ok(None)
    }

    fn handle_output_stream_change(&mut self) -> R<()> {
        let mut ty_ptr = nil();
        // SAFETY: slot 14 on IMFTransform is GetOutputAvailableType.
        let hr = unsafe {
            let table = *self.mft.0.cast::<*const P>();
            let get_ty: unsafe extern "system" fn(P, u32, u32, *mut P) -> i32 =
                std::mem::transmute(*table.add(14));
            get_ty(self.mft.0, self.out_stream_id, 0, &mut ty_ptr)
        };
        ck(hr, "GetOutputAvailableType after stream change")?;
        if ty_ptr.is_null() {
            return Err("Stream change offered no output type".into());
        }
        let ty = RawCom(ty_ptr);
        // SAFETY: slot 16 on IMFTransform is SetOutputType.
        let set_hr = unsafe {
            let table = *self.mft.0.cast::<*const P>();
            let set_ty: unsafe extern "system" fn(P, u32, P, u32) -> i32 =
                std::mem::transmute(*table.add(16));
            set_ty(self.mft.0, self.out_stream_id, ty.0, 0)
        };
        ck(set_hr, "SetOutputType after stream change")?;
        let mut out_info = MftOutputStreamInfo::default();
        // SAFETY: slot 7 on IMFTransform is GetOutputStreamInfo.
        let info_hr = unsafe {
            let table = *self.mft.0.cast::<*const P>();
            let get_info: unsafe extern "system" fn(P, u32, *mut MftOutputStreamInfo) -> i32 =
                std::mem::transmute(*table.add(7));
            get_info(self.mft.0, self.out_stream_id, &mut out_info)
        };
        if info_hr >= 0 {
            self.provides_samples = (out_info.flags
                & (MFT_OUTPUT_STREAM_PROVIDES_SAMPLES | MFT_OUTPUT_STREAM_CAN_PROVIDE_SAMPLES))
                != 0;
            self.out_buf_size = out_info
                .size
                .max(self.width.saturating_mul(self.height).max(65_536));
        }
        self.seed_sequence_header_from_output_type();
        Ok(())
    }

    fn read_sample_bytes(sample: &RawCom) -> R<Vec<u8>> {
        let mut buf_ptr = nil();
        // SAFETY: slot 41 on IMFSample is ConvertToContiguousBuffer.
        let hr = unsafe {
            let table = *sample.0.cast::<*const P>();
            let to_buf: unsafe extern "system" fn(P, *mut P) -> i32 =
                std::mem::transmute(*table.add(41));
            to_buf(sample.0, &mut buf_ptr)
        };
        ck(hr, "ConvertToContiguousBuffer out")?;
        if buf_ptr.is_null() {
            return Ok(Vec::new());
        }
        let buf = RawCom(buf_ptr);
        let mut raw_ptr: *mut u8 = std::ptr::null_mut();
        let (mut max_len, mut cur_len) = (0u32, 0u32);
        // SAFETY: slot 3 is Lock, slot 4 is Unlock.
        unsafe {
            let table = *buf.0.cast::<*const P>();
            let lock: unsafe extern "system" fn(P, *mut *mut u8, *mut u32, *mut u32) -> i32 =
                std::mem::transmute(*table.add(3));
            ck(
                lock(buf.0, &mut raw_ptr, &mut max_len, &mut cur_len),
                "Lock out",
            )?;
            let out = if raw_ptr.is_null() || cur_len == 0 {
                Vec::new()
            } else {
                std::slice::from_raw_parts(raw_ptr, cur_len as usize).to_vec()
            };
            let unlock: unsafe extern "system" fn(P) -> i32 = std::mem::transmute(*table.add(4));
            let _ = unlock(buf.0);
            Ok(out)
        }
    }

    fn next_event_type(&self, no_wait: bool) -> R<Option<(u32, i32)>> {
        let Some(ref ev_gen) = self.events else {
            return Ok(None);
        };
        let mut ev_ptr = nil();
        let flags = if no_wait { MF_EVENT_FLAG_NO_WAIT } else { 0 };
        // SAFETY: slot 3 on IMFMediaEventGenerator is GetEvent.
        let hr = unsafe {
            let table = *ev_gen.0.cast::<*const P>();
            let get_ev: unsafe extern "system" fn(P, u32, *mut P) -> i32 =
                std::mem::transmute(*table.add(3));
            get_ev(ev_gen.0, flags, &mut ev_ptr)
        };
        if hr == MF_E_NO_EVENTS_AVAILABLE {
            return Ok(None);
        }
        ck(hr, "IMFMediaEventGenerator::GetEvent")?;
        if ev_ptr.is_null() {
            return Ok(None);
        }
        let ev = RawCom(ev_ptr);
        let mut met: u32 = 0;
        let mut ev_status: i32 = 0;
        // SAFETY: slot 33 on IMFMediaEvent is GetType, slot 35 is GetStatus.
        let ty_hr = unsafe {
            let table = *ev.0.cast::<*const P>();
            let get_ty: unsafe extern "system" fn(P, *mut u32) -> i32 =
                std::mem::transmute(*table.add(33));
            let get_st: unsafe extern "system" fn(P, *mut i32) -> i32 =
                std::mem::transmute(*table.add(35));
            let _ = get_st(ev.0, &mut ev_status);
            get_ty(ev.0, &mut met)
        };
        ck(ty_hr, "IMFMediaEvent::GetType")?;
        Ok(Some((met, ev_status)))
    }

    /// Poll `IMFMediaEventGenerator::GetEvent(MF_EVENT_FLAG_NO_WAIT)` up to
    /// `timeout` so a quirky driver MFT can never deadlock the live stream thread.
    fn poll_event_type(&self, timeout: std::time::Duration) -> R<Option<(u32, i32)>> {
        let deadline = std::time::Instant::now() + timeout;
        loop {
            if let Some(ev) = self.next_event_type(true)? {
                return Ok(Some(ev));
            }
            if std::time::Instant::now() >= deadline {
                return Ok(None);
            }
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
    }

    /// Encode one frame matching `self.pixel_format()` (`NV12` or `P010`) and
    /// return any immediately available codec-packed access units (`H264`/`Hevc`/`Av1`).
    pub fn encode_frame(
        &mut self,
        pixels: &[u8],
        pts_hns: i64,
        dur_hns: i64,
        force_keyframe: bool,
    ) -> R<Vec<crate::h264_annexb::EncodedVideoFrame>> {
        let expected = self.pixel_format.bytes(self.width, self.height);
        if pixels.len() != expected {
            return Err(format!(
                "{:?} frame length mismatch: got {}, expected {expected}",
                self.pixel_format,
                pixels.len()
            ));
        }
        let sample = self.make_input_sample(pixels, pts_hns, dur_hns)?;
        self.encode_sample(sample, force_keyframe)
    }

    fn encode_sample(
        &mut self,
        sample: RawCom,
        force_keyframe: bool,
    ) -> R<Vec<crate::h264_annexb::EncodedVideoFrame>> {
        let mut frames = Vec::new();
        if self.events.is_some() {
            // Async hardware MFT: consume a saved METransformNeedInput token if already
            // signaled, otherwise wait (bounded <= 1500 ms) while draining outputs.
            if self.pending_need_input > 0 {
                self.pending_need_input -= 1;
            } else {
                let mut got_need_input = false;
                for _ in 0..64 {
                    let Some((met, ev_hr)) =
                        self.poll_event_type(std::time::Duration::from_millis(1500))?
                    else {
                        break;
                    };
                    if ev_hr < 0 || met == 1 {
                        return Err(format!(
                            "{} async MFT error event={met} (Windows {ev_hr:08X})",
                            self.friendly_name
                        ));
                    }
                    match met {
                        ME_TRANSFORM_NEED_INPUT => {
                            got_need_input = true;
                            break;
                        }
                        ME_TRANSFORM_HAVE_OUTPUT => {
                            if let Some(frame) = self.pull_one_output()? {
                                self.emitted_any = true;
                                frames.push(frame);
                            }
                        }
                        _ => {}
                    }
                }
                if !got_need_input {
                    return Err(format!(
                        "{} timed out waiting for METransformNeedInput",
                        self.friendly_name
                    ));
                }
            }
        }
        if force_keyframe {
            if let Some(ref api) = self.codec_api {
                // SAFETY: request an immediate IDR frame via ICodecAPI.
                unsafe {
                    let _ = codec_api_set(
                        api,
                        &CODECAPI_AV_ENC_VIDEO_FORCE_KEY_FRAME,
                        ComVariant::u32(1),
                    );
                }
            }
        }
        // SAFETY: slot 24 on IMFTransform is ProcessInput.
        let in_hr = unsafe {
            let table = *self.mft.0.cast::<*const P>();
            let proc_in: unsafe extern "system" fn(P, u32, P, u32) -> i32 =
                std::mem::transmute(*table.add(24));
            proc_in(self.mft.0, self.in_stream_id, sample.0, 0)
        };
        ck(in_hr, "MFT ProcessInput")?;

        if self.events.is_some() {
            // Drain ready events without discarding METransformNeedInput tokens; on the
            // very first frame wait up to 80 ms so the VPU warms up and emits config + IDR
            // immediately (before any audio packet races ahead in ReplayBuffer/WHIP/RTMP),
            // and up to 20 ms on subsequent forced keyframes.
            let wait_limit = if !self.emitted_any {
                Some(std::time::Instant::now() + std::time::Duration::from_millis(80))
            } else if force_keyframe {
                Some(std::time::Instant::now() + std::time::Duration::from_millis(20))
            } else {
                None
            };
            loop {
                match self.next_event_type(true)? {
                    Some((ME_TRANSFORM_HAVE_OUTPUT, _)) => {
                        if let Some(frame) = self.pull_one_output()? {
                            self.emitted_any = true;
                            frames.push(frame);
                        }
                    }
                    Some((ME_TRANSFORM_NEED_INPUT, _)) => {
                        self.pending_need_input += 1;
                    }
                    Some((1, ev_hr)) => {
                        return Err(format!(
                            "{} async MFT error (Windows {ev_hr:08X})",
                            self.friendly_name
                        ));
                    }
                    Some(_) => {}
                    None => {
                        if frames.is_empty()
                            && wait_limit.is_some_and(|d| std::time::Instant::now() < d)
                        {
                            std::thread::sleep(std::time::Duration::from_millis(1));
                            continue;
                        }
                        break;
                    }
                }
            }
        } else {
            while let Some(frame) = self.pull_one_output()? {
                self.emitted_any = true;
                frames.push(frame);
            }
        }
        Ok(frames)
    }

    /// Backwards-compatible NV12 H.264 helper.
    pub fn encode_nv12(
        &mut self,
        nv12: &[u8],
        pts_hns: i64,
        dur_hns: i64,
        force_keyframe: bool,
    ) -> R<Vec<crate::h264_annexb::EncodedH264Frame>> {
        self.encode_frame(nv12, pts_hns, dur_hns, force_keyframe)
            .map(|frames| {
                frames
                    .into_iter()
                    .map(|f| crate::h264_annexb::EncodedH264Frame {
                        avcc_sample: f.sample,
                        keyframe: f.keyframe,
                        avcc_record: f.config_record,
                    })
                    .collect()
            })
    }

    /// Drain all buffered frames from the hardware encoder on stream stop.
    pub fn flush_frames(&mut self) -> R<Vec<crate::h264_annexb::EncodedVideoFrame>> {
        let mut frames = Vec::new();
        let _ = self.process_message(MFT_MESSAGE_NOTIFY_END_OF_STREAM);
        let _ = self.process_message(MFT_MESSAGE_COMMAND_DRAIN);
        if self.events.is_some() {
            for _ in 0..64 {
                match self.poll_event_type(std::time::Duration::from_millis(250))? {
                    Some((ME_TRANSFORM_HAVE_OUTPUT, _)) => {
                        if let Some(frame) = self.pull_one_output()? {
                            frames.push(frame);
                        }
                    }
                    Some((ME_TRANSFORM_DRAIN_COMPLETE, _)) | Some((1, _)) | None => break,
                    _ => {}
                }
            }
        } else {
            while let Some(frame) = self.pull_one_output()? {
                frames.push(frame);
            }
        }
        Ok(frames)
    }

    pub fn flush(&mut self) -> R<Vec<crate::h264_annexb::EncodedH264Frame>> {
        self.flush_frames().map(|frames| {
            frames
                .into_iter()
                .map(|f| crate::h264_annexb::EncodedH264Frame {
                    avcc_sample: f.sample,
                    keyframe: f.keyframe,
                    avcc_record: f.config_record,
                })
                .collect()
        })
    }
}

impl Drop for MfH264LiveEncoder {
    fn drop(&mut self) {
        let _ = self.process_message(MFT_MESSAGE_NOTIFY_END_STREAMING);
        // Release event generator, codec API, and transform BEFORE ShutdownObject & D3D11/Session teardown.
        self.events = None;
        self.codec_api = None;
        self.mft = RawCom(nil());
        // SAFETY: slot 34 on IMFActivate is ShutdownObject (releases HW session cleanly).
        if !self.activate.0.is_null() {
            unsafe {
                let table = *self.activate.0.cast::<*const P>();
                let shutdown: unsafe extern "system" fn(P) -> i32 =
                    std::mem::transmute(*table.add(34));
                let _ = shutdown(self.activate.0);
            }
        }
        self.video_proc = None;
        self.d3d11_bridge = None;
    }
}

/// Decode one video frame at `target_frame` (or `target_time_ms`) through the
/// Windows Media Foundation Source Reader into NV12 (`width * height * 3 / 2` bytes),
/// enabling native OS codec decoding for AV1, VP9, HEVC 10-bit, VC-1/WMV, MPEG-4, etc.
#[cfg(windows)]
pub fn decode_video_frame_nv12(
    path: &Path,
    target_frame: u64,
    target_time_ms: Option<u64>,
) -> R<(u32, u32, (u32, u32), u64, u64, Vec<u8>)> {
    let _s = Session::new()?;
    let r = C::reader(path)?;
    let info = r.info()?;
    let (w, h) = info.size;
    if w < 2 || h < 2 {
        return Err("Media Foundation reader reported empty video geometry".into());
    }
    let fps = if info.fps.0 > 0 && info.fps.1 > 0 {
        info.fps
    } else {
        (24, 1)
    };
    let duration_ms = info.ticks / 10_000;
    r.select(ALL, false)?;
    r.select(V, true)?;
    let out_ty = C::ty(VID, NV)?;
    out_ty.geometry((w, h), info.par, fps)?;
    r.set(V, &out_ty)?;

    let mut frame_seen = 0u64;
    let mut first_ts: Option<i64> = None;
    let mut best: Option<(u64, Vec<u8>)> = None;
    let target_ms = target_time_ms;
    loop {
        let (sample, ts, flags) = r.read(V)?;
        if flags & 2 != 0 {
            break;
        }
        if sample.is_null() {
            continue;
        }
        let start = *first_ts.get_or_insert(ts);
        let rel_ms = ((ts - start).max(0) / 10_000) as u64;
        let hit = match target_ms {
            Some(ms) => rel_ms >= ms,
            None => frame_seen >= target_frame,
        };
        if hit || best.is_none() {
            let mut copy = Vec::new();
            sample.pixels(|p| {
                copy.extend_from_slice(p);
                Ok(())
            })?;
            best = Some((rel_ms, copy));
            if hit {
                break;
            }
        }
        frame_seen += 1;
        if frame_seen > target_frame.saturating_add(1200) && target_ms.is_none() {
            break;
        }
    }
    let (time_ms, nv12) = best.ok_or("Media Foundation decoded no video frames")?;
    Ok((w, h, fps, duration_ms, time_ms, nv12))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::mem::{align_of, offset_of, size_of};

    // A pointer instead of the first GUID silently moves both out arguments
    // on ARM64. Bind the actual import to the complete SDK signature.
    const _: unsafe extern "system" fn(
        G,
        u32,
        *const RegisterType,
        *const RegisterType,
        *mut *mut P,
        *mut u32,
    ) -> i32 = MFTEnumEx;

    #[test]
    fn media_abi_layouts() {
        assert_eq!((size_of::<G>(), align_of::<G>()), (16, 4));
        assert_eq!(
            (offset_of!(G, 1), offset_of!(G, 2), offset_of!(G, 3)),
            (4, 6, 8)
        );
        assert_eq!(
            (size_of::<RegisterType>(), align_of::<RegisterType>()),
            (32, 4)
        );
        assert_eq!(offset_of!(RegisterType, subtype), 16);
        assert_eq!(offset_of!(PropVariant, value), 8);
        assert_eq!(size_of::<PropVariant>(), 8 + 2 * size_of::<P>());
        assert_eq!(align_of::<PropVariant>(), 8);
        assert_eq!(
            size_of::<P>(),
            size_of::<unsafe extern "system" fn(P) -> u32>()
        );
    }

    #[test]
    fn encoder_and_subtype_guid_fields() {
        let G(a, b, c, tail) = VIDEO_ENCODER;
        assert_eq!((a, b, c), (0xf79eac7d, 0xe545, 0x4387));
        assert_eq!(tail, [0xbd, 0xee, 0xd6, 0x47, 0xd7, 0xbd, 0xe4, 0x2a]);
        assert_eq!(NV.0.to_le_bytes(), *b"NV12");
        assert_eq!(
            (NV.1, NV.2, NV.3),
            (0, 16, [128, 0, 0, 170, 0, 56, 155, 113])
        );
    }

    #[repr(C)]
    struct Reference {
        table: *const P,
        releases: u32,
        session_alive: bool,
    }

    unsafe extern "system" fn record_release(ptr: P) -> u32 {
        // SAFETY: only installed on the test Reference, which remains live
        // and exclusively accessed through ptr during the call.
        let object = unsafe { &mut *ptr.cast::<Reference>() };
        object.releases += 1;
        object.session_alive = CURRENT.with_borrow(|slot| slot.strong_count() != 0);
        0
    }

    #[test]
    fn activation_references_are_released_once_per_owned_slot() {
        let table = [nil(), nil(), record_release as P];
        let mut object = Reference {
            table: table.as_ptr(),
            releases: 0,
            session_alive: false,
        };
        let ptr = std::ptr::addr_of_mut!(object).cast();
        let mut entries = [ptr, nil(), ptr];
        // SAFETY: both non-null entries have a live slot 2 with the Release ABI.
        let found = unsafe { release_activations(entries.as_mut_ptr(), 3) };
        assert_eq!((found, object.releases), (2, 2));
    }

    #[cfg(windows)]
    #[test]
    fn interface_release_precedes_shutdown_and_apartment_teardown() {
        let session = Session::new().unwrap();
        let weak = Rc::downgrade(&session._runtime);
        let table = [nil(), nil(), record_release as P];
        let mut object = Reference {
            table: table.as_ptr(),
            releases: 0,
            session_alive: false,
        };
        let ptr = std::ptr::addr_of_mut!(object).cast();
        let interface = C::output(&session, Interface::Attributes, "reference", |out| {
            // SAFETY: output supplies one writable slot. The test object
            // and its Release table outlive the returned owner.
            unsafe { *out = ptr };
            0
        })
        .unwrap();
        drop(session);
        drop(interface);
        assert_eq!(object.releases, 1);
        assert!(object.session_alive);
        assert!(weak.upgrade().is_none());
        // SAFETY: a new STA can only be acquired once our MTA is gone.
        let hr = unsafe { CoInitializeEx(nil(), 2) };
        if hr >= 0 {
            // SAFETY: balances the successful initialization on this thread.
            unsafe { CoUninitialize() };
        }
        assert_eq!(hr, 0);
    }

    #[cfg(windows)]
    #[test]
    fn failed_outputs_null_samples_and_wrong_interfaces_are_local() {
        let session = Session::new().unwrap();
        let table = [nil(), nil(), record_release as P];
        let mut object = Reference {
            table: table.as_ptr(),
            releases: 0,
            session_alive: false,
        };
        let failed = C::output(&session, Interface::Reader, "reader", |out| {
            // SAFETY: out points to one writable slot. Failure transfers no reference.
            unsafe { *out = std::ptr::addr_of_mut!(object).cast() };
            -1
        });
        assert!(failed.is_err());
        assert_eq!(object.releases, 0);
        assert!(C::output(&session, Interface::Reader, "reader", |_| 0).is_err());
        let tick = C::output(&session, Interface::Sample, "sample", |_| 0).unwrap();
        assert!(tick.is_null());
        assert!(tick.set_sample_time(1).is_err());
        let ty = C::ty(VID, NV).unwrap();
        assert!(ty.begin_writing().is_err());
        assert_eq!(ty.id(SUB), NV.0);
    }

    #[cfg(windows)]
    #[test]
    fn studio_encoder_discovery_runs_without_an_outer_session() {
        let families = encoder_families();
        assert!(families.len() <= VideoCodec::ALL.len());
        assert!(CURRENT.with_borrow(|slot| slot.upgrade().is_none()));
        let session = Session::new().unwrap();
        // No hardware match is valid. A failed API call is a separate outcome.
        count(&session, HARDWARE_ONLY, VideoCodec::Hevc, PixelFormat::P010).unwrap();
        count(&session, 0, VideoCodec::H264, PixelFormat::Nv12).unwrap();
    }

    #[cfg(windows)]
    #[test]
    fn live_mf_h264_hardware_encoder_encodes_1080p_frames() {
        let hw_available = hardware_encoder_available(VideoCodec::H264, PixelFormat::Nv12);
        let mut enc = MfH264LiveEncoder::open(1920, 1080, 60, 6_000, 60, hw_available)
            .expect("Media Foundation H.264 live encoder should open");
        assert_eq!(enc.is_hardware(), hw_available);

        let y_len = 1920usize * 1080usize;
        let mut nv12 = vec![128u8; y_len + y_len / 2];
        let dur_hns = 10_000_000i64 / 60;
        let started = std::time::Instant::now();
        let mut total_frames = 0usize;
        let mut total_bytes = 0usize;
        let mut keyframes = 0usize;
        let mut seen_avcc = None;

        for idx in 0..30u64 {
            // Paint a moving horizontal gradient across luma so encoder runs real motion estimation.
            let shift = (idx * 7) as u8;
            for row in 0..1080usize {
                let val = ((row / 6) as u8).wrapping_add(shift);
                nv12[row * 1920..(row + 1) * 1920].fill(val);
            }
            let pts_hns = (idx as i64) * dur_hns;
            let force_idr = idx == 0 || idx == 15;
            let out = enc
                .encode_nv12(&nv12, pts_hns, dur_hns, force_idr)
                .expect("encode_nv12 should succeed");
            for f in out {
                total_frames += 1;
                total_bytes += f.avcc_sample.len();
                if f.keyframe {
                    keyframes += 1;
                }
                if f.avcc_record.is_some() {
                    seen_avcc = f.avcc_record;
                }
            }
        }
        for f in enc.flush().expect("flush should succeed") {
            total_frames += 1;
            total_bytes += f.avcc_sample.len();
            if f.keyframe {
                keyframes += 1;
            }
            if f.avcc_record.is_some() {
                seen_avcc = f.avcc_record;
            }
        }
        let elapsed_ms = started.elapsed().as_secs_f64() * 1000.0;
        eprintln!(
            "[MF LIVE HW BENCH] encoder={:?} hw={} frames={} keyframes={} bytes={} elapsed={:.1}ms ({:.1} fps)",
            enc.friendly_name(),
            enc.is_hardware(),
            total_frames,
            keyframes,
            total_bytes,
            elapsed_ms,
            (total_frames as f64) / (elapsed_ms / 1000.0).max(0.001)
        );
        assert!(
            total_frames >= 25,
            "expected ~30 encoded frames, got {total_frames}"
        );
        assert!(keyframes >= 1, "expected at least one IDR keyframe");
        assert!(
            total_bytes > 2048,
            "expected real compressed bitstream bytes"
        );
        let avcc = seen_avcc
            .or_else(|| enc.avcc_record())
            .expect("must produce valid avcC");
        assert_eq!(avcc[0], 1, "avcC configurationVersion must be 1");
    }

    #[cfg(windows)]
    #[test]
    fn live_mf_hevc_hardware_encoder_encodes_1080p_when_present() {
        let hw_p010 = hardware_encoder_available(VideoCodec::Hevc, PixelFormat::P010);
        let hw_nv12 = hardware_encoder_available(VideoCodec::Hevc, PixelFormat::Nv12);
        let hw_av1 = hardware_encoder_available(VideoCodec::Av1, PixelFormat::Nv12);
        eprintln!("[MF HW CODEC MATRIX] HEVC_NV12={hw_nv12} HEVC_P010={hw_p010} AV1_NV12={hw_av1}");
        if !hw_nv12 && !hw_p010 {
            return;
        }
        let pix = if hw_p010 {
            PixelFormat::P010
        } else {
            PixelFormat::Nv12
        };
        let mut enc =
            MfLiveVideoEncoder::open_codec(VideoCodec::Hevc, pix, 1920, 1080, 60, 8_000, 60, true)
                .expect("Hardware HEVC MFT should open");
        assert!(enc.is_hardware());
        assert_eq!(enc.codec(), VideoCodec::Hevc);

        let mut buf = vec![0u8; pix.bytes(1920, 1080)];
        let dur_hns = 10_000_000i64 / 60;
        let started = std::time::Instant::now();
        let mut frames = 0usize;
        let mut keyframes = 0usize;
        let mut bytes = 0usize;
        let mut seen_hvcc = None;
        for idx in 0..20u64 {
            let shift = (idx * 9) as u8;
            if pix == PixelFormat::Nv12 {
                buf[..1920 * 1080].fill(64u8.wrapping_add(shift));
                buf[1920 * 1080..].fill(128);
            } else {
                // P010: 16-bit LE samples with 10-bit data in MSBs.
                let y16 = (u16::from(64u8.wrapping_add(shift)) << 8).to_le_bytes();
                let uv16 = (128u16 << 8).to_le_bytes();
                for px in buf[..1920 * 1080 * 2].chunks_exact_mut(2) {
                    px.copy_from_slice(&y16);
                }
                for px in buf[1920 * 1080 * 2..].chunks_exact_mut(2) {
                    px.copy_from_slice(&uv16);
                }
            }
            for f in enc
                .encode_frame(&buf, (idx as i64) * dur_hns, dur_hns, idx == 0)
                .expect("HEVC encode_frame should succeed")
            {
                frames += 1;
                bytes += f.sample.len();
                if f.keyframe {
                    keyframes += 1;
                }
                if f.config_record.is_some() {
                    seen_hvcc = f.config_record;
                }
            }
        }
        for f in enc.flush_frames().expect("HEVC flush should succeed") {
            frames += 1;
            bytes += f.sample.len();
            if f.keyframe {
                keyframes += 1;
            }
            if f.config_record.is_some() {
                seen_hvcc = f.config_record;
            }
        }
        let ms = started.elapsed().as_secs_f64() * 1000.0;
        eprintln!(
            "[MF LIVE HEVC BENCH] encoder={:?} pix={:?} frames={} keyframes={} bytes={} elapsed={:.1}ms ({:.1} fps)",
            enc.friendly_name(),
            pix,
            frames,
            keyframes,
            bytes,
            ms,
            (frames as f64) / (ms / 1000.0).max(0.001)
        );
        assert!(frames >= 15, "expected ~20 HEVC frames, got {frames}");
        assert!(keyframes >= 1, "expected at least one HEVC IRAP keyframe");
        let hvcc = seen_hvcc
            .or_else(|| enc.config_record())
            .expect("must produce valid hvcC");
        assert_eq!(hvcc[0], 1, "hvcC configurationVersion must be 1");
    }

    #[cfg(windows)]
    #[test]
    fn live_mf_av1_hardware_encoder_encodes_1080p_when_present() {
        if !hardware_encoder_available(VideoCodec::Av1, PixelFormat::Nv12) {
            return;
        }
        let mut enc = MfLiveVideoEncoder::open_codec(
            VideoCodec::Av1,
            PixelFormat::Nv12,
            1920,
            1080,
            60,
            6_000,
            60,
            true,
        )
        .expect("Hardware AV1 MFT should open");
        assert!(enc.is_hardware());
        assert_eq!(enc.codec(), VideoCodec::Av1);

        let y_len = 1920usize * 1080usize;
        let mut nv12 = vec![128u8; y_len + y_len / 2];
        let dur_hns = 10_000_000i64 / 60;
        let started = std::time::Instant::now();
        let mut frames = 0usize;
        let mut keyframes = 0usize;
        let mut bytes = 0usize;
        let mut seen_av1c = None;
        for idx in 0..20u64 {
            let shift = (idx * 7) as u8;
            for row in 0..1080usize {
                let val = ((row / 6) as u8).wrapping_add(shift);
                nv12[row * 1920..(row + 1) * 1920].fill(val);
            }
            for f in enc
                .encode_frame(&nv12, (idx as i64) * dur_hns, dur_hns, idx == 0)
                .expect("AV1 encode_frame should succeed")
            {
                frames += 1;
                bytes += f.sample.len();
                if f.keyframe {
                    keyframes += 1;
                }
                if f.config_record.is_some() {
                    seen_av1c = f.config_record;
                }
            }
        }
        for f in enc.flush_frames().expect("AV1 flush should succeed") {
            frames += 1;
            bytes += f.sample.len();
            if f.keyframe {
                keyframes += 1;
            }
            if f.config_record.is_some() {
                seen_av1c = f.config_record;
            }
        }
        let ms = started.elapsed().as_secs_f64() * 1000.0;
        eprintln!(
            "[MF LIVE AV1 BENCH] encoder={:?} d3d11={} frames={} keyframes={} bytes={} elapsed={:.1}ms ({:.1} fps)",
            enc.friendly_name(),
            enc.is_d3d11_active(),
            frames,
            keyframes,
            bytes,
            ms,
            (frames as f64) / (ms / 1000.0).max(0.001)
        );
        assert!(frames >= 15, "expected ~20 AV1 frames, got {frames}");
        assert!(keyframes >= 1, "expected at least one AV1 keyframe");
        assert!(bytes > 1024, "expected real AV1 OBU bytes");
        let av1c = seen_av1c
            .or_else(|| enc.config_record())
            .expect("must produce valid av1C");
        assert_eq!(av1c[0], 0x81, "av1C marker+version must be 0x81");
    }

    #[cfg(windows)]
    #[test]
    fn live_mf_zerocopy_d3d11_bgra_video_processor_to_hw_encoder_1080p() {
        if !hardware_encoder_available(VideoCodec::H264, PixelFormat::Nv12) {
            return;
        }
        // Open hardware H.264 MFT bound to a dedicated D3D11 device via IMFDXGIDeviceManager.
        let mut enc = unsafe {
            MfLiveVideoEncoder::open_codec_d3d11(
                nil(),
                VideoCodec::H264,
                PixelFormat::Nv12,
                1920,
                1080,
                60,
                8_000,
                60,
            )
        }
        .expect("D3D11 zero-copy MF H.264 encoder should open");
        if !enc.is_d3d11_active() {
            return;
        }
        let dev = enc.d3d11_device_raw();
        assert!(!dev.is_null());

        // Create a real GPU-resident BGRA8 texture (identical format to WgcFrameLease::texture_raw()).
        let mut bgra = vec![0u8; 1920 * 1080 * 4];
        for row in 0..1080usize {
            let v = (row * 255 / 1080) as u8;
            for col in 0..1920usize {
                let p = (row * 1920 + col) * 4;
                bgra[p] = v;
                bgra[p + 1] = (col % 256) as u8;
                bgra[p + 2] = 255 - v;
                bgra[p + 3] = 255;
            }
        }
        let desc = MfD3d11Texture2DDesc {
            width: 1920,
            height: 1080,
            mip_levels: 1,
            array_size: 1,
            format: 87, // DXGI_FORMAT_B8G8R8A8_UNORM
            sample_count: 1,
            sample_quality: 0,
            usage: 0,
            bind_flags: 0x0008 | 0x0020, // SHADER_RESOURCE | RENDER_TARGET
            cpu_access_flags: 0,
            misc_flags: 0,
        };
        let init = MfD3d11SubresourceData {
            p_sys_mem: bgra.as_ptr(),
            sys_mem_pitch: 1920 * 4,
            sys_mem_slice_pitch: bgra.len() as u32,
        };
        let mut bgra_tex_ptr = nil();
        let hr = unsafe {
            let tbl = *dev.cast::<*const P>();
            let create_tex: unsafe extern "system" fn(
                P,
                *const MfD3d11Texture2DDesc,
                *const MfD3d11SubresourceData,
                *mut P,
            ) -> i32 = std::mem::transmute(*tbl.add(5));
            create_tex(dev, &desc, &init, &mut bgra_tex_ptr)
        };
        ck(hr, "CreateTexture2D(BGRA test source)").unwrap();
        let bgra_tex = RawCom(bgra_tex_ptr);

        let dur_hns = 10_000_000i64 / 60;
        let started = std::time::Instant::now();
        let mut frames = 0usize;
        let mut keyframes = 0usize;
        let mut bytes = 0usize;
        let mut seen_avcc = None;
        for idx in 0..30u64 {
            let out = unsafe {
                enc.encode_bgra_d3d11_texture(
                    bgra_tex.0,
                    1920,
                    1080,
                    (idx as i64) * dur_hns,
                    dur_hns,
                    idx == 0,
                )
            }
            .expect("zero-copy GPU VideoProcessorBlt -> HW MFT encode should succeed");
            for f in out {
                frames += 1;
                bytes += f.sample.len();
                if f.keyframe {
                    keyframes += 1;
                }
                if f.config_record.is_some() {
                    seen_avcc = f.config_record;
                }
            }
        }
        for f in enc.flush_frames().unwrap() {
            frames += 1;
            bytes += f.sample.len();
            if f.keyframe {
                keyframes += 1;
            }
            if f.config_record.is_some() {
                seen_avcc = f.config_record;
            }
        }
        let ms = started.elapsed().as_secs_f64() * 1000.0;
        eprintln!(
            "[MF ZERO-COPY D3D11 BENCH] encoder={:?} frames={} keyframes={} bytes={} elapsed={:.1}ms ({:.1} fps)",
            enc.friendly_name(),
            frames,
            keyframes,
            bytes,
            ms,
            (frames as f64) / (ms / 1000.0).max(0.001)
        );
        assert!(
            frames >= 25,
            "expected ~30 zero-copy GPU frames, got {frames}"
        );
        assert!(keyframes >= 1, "expected at least one IDR keyframe");
        assert!(bytes > 2048, "expected compressed H.264 bytes");
        assert_eq!(seen_avcc.or_else(|| enc.config_record()).unwrap()[0], 1);
    }

    #[cfg(windows)]
    #[test]
    fn native_media_type_signature_and_status_classification() {
        let _sig: fn(&C, u32, u32) -> R<Option<C>> = C::native_media_type;
        assert!(C::default().native_media_type(V, 0).is_err());

        const MF_E_NO_MORE_TYPES: i32 = 0xC00D_36B9u32 as i32;
        const MF_E_INVALIDSTREAMNUMBER: i32 = 0xC00D_36B3u32 as i32;
        assert_eq!(
            classify_native_media_type_hr(MF_E_NO_MORE_TYPES, nil()),
            Ok(None)
        );
        assert_eq!(classify_native_media_type_hr(0, nil()), Ok(None));
        let sentinel = 0x10usize as P;
        assert_eq!(
            classify_native_media_type_hr(0, sentinel),
            Ok(Some(sentinel))
        );
        assert!(classify_native_media_type_hr(MF_E_INVALIDSTREAMNUMBER, nil()).is_err());
    }
}
