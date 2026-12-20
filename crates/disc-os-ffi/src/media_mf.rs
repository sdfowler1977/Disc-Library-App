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
#[cfg_attr(windows, link(name = "mfreadwrite"))]
extern "system" {
    fn MFCreateSourceReaderFromURL(w: *const u16, attr: P, p: *mut P) -> i32;
    fn MFCreateSinkWriterFromURL(w: *const u16, stream: P, attr: P, p: *mut P) -> i32;
}
#[cfg_attr(windows, link(name = "ole32"))]
extern "system" {
    fn CoInitializeEx(a: P, f: u32) -> i32;
    fn CoUninitialize();
    fn PropVariantClear(value: *mut PropVariant) -> i32;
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
struct PropVariant {
    vt: u16,
    reserved: [u16; 3],
    value: u64,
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
}
