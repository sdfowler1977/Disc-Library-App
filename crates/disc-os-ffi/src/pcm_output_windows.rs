//! Windows PCM audio output through the system's shared-mode audio client.
//!
//! The render endpoint is reached through the platform's own COM interfaces -
//! the device enumerator, the audio client and the render client - declared
//! here as local ABI so the product links against no third-party program. Real
//! output devices are enumerated from the active render endpoint collection; a
//! stream runs on a dedicated multithreaded-apartment worker thread so COM
//! pointers and apartment lifetimes never cross threads and every interface
//! releases strictly before `CoUninitialize`.
use std::ffi::c_void;
use std::sync::mpsc::{self, Receiver, Sender};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

type P = *mut c_void;
type H = isize;
type R<T> = Result<T, String>;

const fn nil() -> P {
    std::ptr::null_mut()
}

#[repr(C)]
#[derive(Clone, Copy, PartialEq, Eq)]
struct G(u32, u16, u16, [u8; 8]);
const fn g(v: u128) -> G {
    let b = v.to_be_bytes();
    G(
        u32::from_be_bytes([b[0], b[1], b[2], b[3]]),
        u16::from_be_bytes([b[4], b[5]]),
        u16::from_be_bytes([b[6], b[7]]),
        [b[8], b[9], b[10], b[11], b[12], b[13], b[14], b[15]],
    )
}

const CLSID_MMDEVICE_ENUMERATOR: G = g(0xbcde0395e52f467c8e3dc4579291692e);
const IID_IMMDEVICE_ENUMERATOR: G = g(0xa95664d296144f35a746de8db63617e6);
const IID_IAUDIO_CLIENT: G = g(0x1cb9ad4cdbfa4c32b178c2f568a703b2);
const IID_IAUDIO_RENDER_CLIENT: G = g(0xf294acfc31464483a7bfaddca7c260e2);
const PKEY_FRIENDLY_NAME: G = g(0xa45c254edf1c4efd802067d146a850e0);
const PKEY_FRIENDLY_NAME_PID: u32 = 14;
const KSDATAFORMAT_SUBTYPE_PCM: G = g(0x0000000100000010800000aa00389b71);
const KSDATAFORMAT_SUBTYPE_IEEE_FLOAT: G = g(0x0000000300000010800000aa00389b71);

/// COM concurrency flag for the multithreaded apartment.
const COINIT_MULTITHREADED: u32 = 0;
/// `RPC_E_CHANGED_MODE`: calling thread already holds an incompatible STA apartment.
const RPC_E_CHANGED_MODE: i32 = 0x8001_0106u32 as i32;

/// The data flow an endpoint belongs to; render is the output direction.
const DATA_FLOW_RENDER: u32 = 0;
/// `ERole::eConsole` (default system playback endpoint).
const ROLE_CONSOLE: u32 = 0;
/// `ERole::eMultimedia` (default multimedia playback endpoint).
const ROLE_MULTIMEDIA: u32 = 1;
/// The state mask that selects endpoints the system reports as active.
const DEVICE_STATE_ACTIVE: u32 = 1;
/// The shared share mode, the one the system mixes for monitoring.
const SHARE_MODE_SHARED: u32 = 0;
/// Shared-mode stream flags enabling built-in PCM format conversion and SRC.
const AUDCLNT_STREAMFLAGS_AUTOCONVERTPCM: u32 = 0x8000_0000;
const AUDCLNT_STREAMFLAGS_SRC_DEFAULT_QUALITY: u32 = 0x0800_0000;
/// The context mask that activates an endpoint in any context.
const CLSCTX_ALL: u32 = 23;
/// The property store access mode that reads without a write intent.
const STGM_READ: u32 = 0;
/// The release flag that keeps the buffer's contents.
const RELEASE_BUFFER_NONE: u32 = 0;
/// Standard PCM wave format tag.
const WAVE_FORMAT_PCM: u16 = 1;
/// IEEE floating point wave format tag.
const WAVE_FORMAT_IEEE_FLOAT: u16 = 3;
/// Extended wave format header tag (`WAVEFORMATEXTENSIBLE`).
const WAVE_FORMAT_EXTENSIBLE: u16 = 0xfffe;
/// `VT_LPWSTR` variant tag for wide strings owned by a `PROPVARIANT`.
const VT_LPWSTR: u16 = 31;

/// Maximum time to wait for render-buffer space before reporting a stalled endpoint.
const WRITE_STALL_TIMEOUT: Duration = Duration::from_secs(5);

/// A property key: the format identifier plus the property number.
#[repr(C)]
struct PropertyKey {
    fmtid: G,
    pid: u32,
}
const FRIENDLY_NAME: PropertyKey = PropertyKey {
    fmtid: PKEY_FRIENDLY_NAME,
    pid: PKEY_FRIENDLY_NAME_PID,
};

/// The wave format header the audio client publishes for an endpoint
/// (Win32 `WAVEFORMATEX` under `pshpack1.h`: exact 18-byte packed ABI).
#[repr(C, packed)]
#[derive(Clone, Copy)]
struct WaveFormatEx {
    format_tag: u16,
    channels: u16,
    samples_per_sec: u32,
    avg_bytes_per_sec: u32,
    block_align: u16,
    bits_per_sample: u16,
    cb_size: u16,
}

/// Extended wave format block (Win32 `WAVEFORMATEXTENSIBLE` under `pshpack1.h`:
/// exact 40-byte packed ABI).
#[repr(C, packed)]
#[derive(Clone, Copy)]
struct WaveFormatExtensible {
    format: WaveFormatEx,
    valid_bits_per_sample: u16,
    channel_mask: u32,
    sub_format: G,
}

/// Aligned stack carrier for passing a packed `WaveFormatExtensible` into
/// `IAudioClient::Initialize` without altering its 40-byte wire layout.
#[repr(C, align(8))]
#[derive(Clone, Copy)]
struct AlignedWaveFormatExtensible(WaveFormatExtensible);

/// The variant a property store value arrives in.
#[repr(C)]
#[derive(Default)]
struct PropVariant {
    vt: u16,
    reserved: [u16; 3],
    value: u64,
    #[cfg(target_pointer_width = "64")]
    tail: u64,
}

// Compile-time Win32 WASAPI ABI layout verification: prevents heap buffer
// overreads on 18-byte WAVEFORMATEX / 40-byte WAVEFORMATEXTENSIBLE buffers.
const _: () = {
    assert!(std::mem::size_of::<G>() == 16);
    assert!(std::mem::size_of::<PropertyKey>() == 20);
    assert!(std::mem::size_of::<WaveFormatEx>() == 18);
    assert!(std::mem::align_of::<WaveFormatEx>() == 1);
    assert!(std::mem::size_of::<WaveFormatExtensible>() == 40);
    assert!(std::mem::align_of::<WaveFormatExtensible>() == 1);
    assert!(std::mem::offset_of!(WaveFormatEx, format_tag) == 0);
    assert!(std::mem::offset_of!(WaveFormatEx, channels) == 2);
    assert!(std::mem::offset_of!(WaveFormatEx, samples_per_sec) == 4);
    assert!(std::mem::offset_of!(WaveFormatEx, avg_bytes_per_sec) == 8);
    assert!(std::mem::offset_of!(WaveFormatEx, block_align) == 12);
    assert!(std::mem::offset_of!(WaveFormatEx, bits_per_sample) == 14);
    assert!(std::mem::offset_of!(WaveFormatEx, cb_size) == 16);
    assert!(std::mem::offset_of!(WaveFormatExtensible, format) == 0);
    assert!(std::mem::offset_of!(WaveFormatExtensible, valid_bits_per_sample) == 18);
    assert!(std::mem::offset_of!(WaveFormatExtensible, channel_mask) == 20);
    assert!(std::mem::offset_of!(WaveFormatExtensible, sub_format) == 24);
    #[cfg(target_pointer_width = "64")]
    assert!(std::mem::size_of::<PropVariant>() == 24);
    #[cfg(target_pointer_width = "32")]
    assert!(std::mem::size_of::<PropVariant>() == 16);
};

struct Com(P);
impl Default for Com {
    fn default() -> Self {
        Self(nil())
    }
}
impl Drop for Com {
    fn drop(&mut self) {
        if !self.0.is_null() {
            // SAFETY: self.0 points to a live COM object whose vtable slot 2 is
            // Release; this drops exactly one reference the owning AddRef took.
            unsafe {
                let vtbl = *(self.0 as *const *const P);
                let rel: unsafe extern "system" fn(P) -> u32 = std::mem::transmute(*vtbl.add(2));
                rel(self.0);
            }
        }
    }
}

/// RAII owner for a `CoTaskMemAlloc`-allocated block freed exactly once via
/// `CoTaskMemFree`.
struct CoTaskMemBlock(P);

impl Drop for CoTaskMemBlock {
    fn drop(&mut self) {
        if !self.0.is_null() {
            // SAFETY: self.0 was allocated by COM with CoTaskMemAlloc and has
            // not been freed elsewhere.
            unsafe { CoTaskMemFree(self.0 as *mut u16) };
        }
    }
}

macro_rules! vcall {
    ($obj:expr, $idx:expr $(, $ty:ty => $arg:expr)*) => {
        unsafe {
            // SAFETY: the caller guarantees $obj.0 is a live COM object and
            // $idx is a valid vtable slot for the interface it points to; the
            // arguments match the slot's signature and the HRESULT is checked.
            let vtbl = *($obj.0 as *const *const P);
            let f: unsafe extern "system" fn(P $(, $ty)*) -> i32 = std::mem::transmute(*vtbl.add($idx));
            f($obj.0 $(, $arg)*)
        }
    };
}

fn ck(hr: i32, ctx: &str) -> R<()> {
    if hr < 0 {
        Err(format!("{ctx}: HRESULT 0x{:08x}", hr as u32))
    } else {
        Ok(())
    }
}

#[link(name = "ole32")]
extern "system" {
    fn CoInitializeEx(a: P, f: u32) -> i32;
    fn CoUninitialize();
    fn CoCreateInstance(c: *const u8, u: H, f: u32, i: *const u8, o: *mut H) -> i32;
    fn CoTaskMemFree(p: *mut u16);
    fn PropVariantClear(value: *mut PropVariant) -> i32;
}

/// A multithreaded COM apartment pinned to the thread that created it,
/// uninitialized on drop when this guard initialized it.
struct MtaApartment {
    uninitialize: bool,
}

impl MtaApartment {
    fn ensure() -> R<Self> {
        // SAFETY: reserved pointer is null and COINIT_MULTITHREADED (0) is valid.
        let hr = unsafe { CoInitializeEx(nil(), COINIT_MULTITHREADED) };
        if hr == 0 {
            Ok(Self { uninitialize: true })
        } else if hr == 1 {
            // S_FALSE: COM is already initialized on this thread as MTA; per
            // Win32 docs every S_OK or S_FALSE must be balanced with
            // CoUninitialize on the same thread.
            Ok(Self { uninitialize: true })
        } else if hr == RPC_E_CHANGED_MODE {
            Err("The thread is already bound to a single-threaded COM apartment".into())
        } else {
            Err(format!(
                "The COM multithreaded apartment could not start: HRESULT 0x{:08x}",
                hr as u32
            ))
        }
    }
}

impl Drop for MtaApartment {
    fn drop(&mut self) {
        if self.uninitialize {
            // SAFETY: this guard initialized COM on this exact thread and all
            // COM interface wrappers have already been released before this drops.
            unsafe { CoUninitialize() };
        }
    }
}

/// One real render endpoint the machine publishes.
#[derive(Clone, Debug)]
pub struct Device {
    /// The endpoint id a stream is activated against.
    pub id: String,
    /// The friendly name the device property store publishes.
    pub name: String,
    /// Whether this is the machine's default render endpoint.
    pub is_default: bool,
}

/// Read a NUL-terminated UTF-16 string without freeing the backing pointer.
/// Used for buffers owned by a `PROPVARIANT` (freed by `PropVariantClear`).
unsafe fn wide_ptr_to_string(pointer: *const u16) -> String {
    if pointer.is_null() {
        return String::new();
    }
    let mut length = 0usize;
    while *pointer.add(length) != 0 {
        length += 1;
    }
    let slice = std::slice::from_raw_parts(pointer, length);
    String::from_utf16_lossy(slice)
}

/// Read a `CoTaskMemAlloc`-allocated NUL-terminated UTF-16 string and free it
/// exactly once via `CoTaskMemFree`. Used for `IMMDevice::GetId`.
unsafe fn wide_cotaskmem_to_string(pointer: *mut u16) -> String {
    if pointer.is_null() {
        return String::new();
    }
    let _guard = CoTaskMemBlock(pointer as P);
    wide_ptr_to_string(pointer)
}

/// Read the friendly name an endpoint's property store publishes.
fn friendly_name(device: &Com) -> String {
    let mut store = Com::default();
    // SAFETY: the device is a live IMMDevice; slot 4 is
    // `IMMDevice::OpenPropertyStore(DWORD stgmAccess, IPropertyStore **ppProperties)`.
    let hr = vcall!(
        device,
        4,
        u32 => STGM_READ,
        *mut P => &mut store.0
    );
    if hr < 0 || store.0.is_null() {
        return String::new();
    }
    let mut value = PropVariant::default();
    // SAFETY: the store is live; slot 5 is GetValue with the friendly name key.
    let hr = vcall!(
        store,
        5,
        *const PropertyKey => &FRIENDLY_NAME,
        *mut PropVariant => &mut value
    );
    let name = if hr >= 0 && value.vt == VT_LPWSTR {
        // SAFETY: VT_LPWSTR carries a NUL-terminated UTF-16 string owned by
        // `value`; we copy it without freeing so PropVariantClear frees it once.
        unsafe { wide_ptr_to_string(value.value as *const u16) }
    } else {
        String::new()
    };
    // SAFETY: releases any memory owned by the PROPVARIANT exactly once.
    unsafe { PropVariantClear(&mut value) };
    name
}

fn enumerate_with_apartment() -> Vec<Device> {
    let mut enumerator = Com::default();
    // SAFETY: CoCreateInstance takes the class and interface GUIDs, the
    // aggregation pointer, the context mask and an out pointer.
    let hr = unsafe {
        CoCreateInstance(
            &CLSID_MMDEVICE_ENUMERATOR as *const G as *const u8,
            0,
            CLSCTX_ALL,
            &IID_IMMDEVICE_ENUMERATOR as *const G as *const u8,
            &mut enumerator.0 as *mut P as *mut H,
        )
    };
    if hr < 0 || enumerator.0.is_null() {
        return Vec::new();
    }
    let mut default_id = String::new();
    let mut default_device = Com::default();
    // SAFETY: the enumerator is live; slot 4 is GetDefaultAudioEndpoint.
    let default_ok = (vcall!(
        enumerator,
        4,
        u32 => DATA_FLOW_RENDER,
        u32 => ROLE_MULTIMEDIA,
        *mut P => &mut default_device.0
    ) >= 0
        && !default_device.0.is_null())
        || {
            default_device = Com::default();
            vcall!(
                enumerator,
                4,
                u32 => DATA_FLOW_RENDER,
                u32 => ROLE_CONSOLE,
                *mut P => &mut default_device.0
            ) >= 0
                && !default_device.0.is_null()
        };
    if default_ok {
        let mut id: *mut u16 = std::ptr::null_mut();
        // SAFETY: the device is live; slot 5 is GetId.
        if vcall!(default_device, 5, *mut *mut u16 => &mut id) >= 0 {
            // SAFETY: GetId returns a CoTaskMemAlloc UTF-16 string owned by caller.
            default_id = unsafe { wide_cotaskmem_to_string(id) };
        }
    }
    let mut collection = Com::default();
    // SAFETY: the enumerator is live; slot 3 is EnumAudioEndpoints.
    if vcall!(
        enumerator,
        3,
        u32 => DATA_FLOW_RENDER,
        u32 => DEVICE_STATE_ACTIVE,
        *mut P => &mut collection.0
    ) < 0
        || collection.0.is_null()
    {
        return Vec::new();
    }
    let mut count: u32 = 0;
    // SAFETY: the collection is live; slot 3 is GetCount.
    if vcall!(collection, 3, *mut u32 => &mut count) < 0 {
        return Vec::new();
    }
    let mut devices = Vec::new();
    for index in 0..count {
        let mut device = Com::default();
        // SAFETY: the collection is live; slot 4 is Item.
        if vcall!(collection, 4, u32 => index, *mut P => &mut device.0) < 0 || device.0.is_null() {
            continue;
        }
        let mut id: *mut u16 = std::ptr::null_mut();
        // SAFETY: the device is live; slot 5 is GetId.
        let hr = vcall!(device, 5, *mut *mut u16 => &mut id);
        let device_id = if hr >= 0 {
            // SAFETY: GetId returns a CoTaskMemAlloc UTF-16 string owned by caller.
            unsafe { wide_cotaskmem_to_string(id) }
        } else {
            String::new()
        };
        if device_id.is_empty() {
            continue;
        }
        let name = friendly_name(&device);
        devices.push(Device {
            name: if name.is_empty() {
                device_id.clone()
            } else {
                name
            },
            id: device_id.clone(),
            is_default: device_id == default_id,
        });
    }
    devices
}

/// Enumerate the real active render endpoints the machine publishes.
/// Runs inside a dedicated MTA worker thread when the calling thread holds an
/// STA apartment so COM concurrency is never violated.
pub fn enumerate() -> Vec<Device> {
    if let Ok(apartment) = MtaApartment::ensure() {
        let devices = enumerate_with_apartment();
        drop(apartment);
        return devices;
    }
    thread::Builder::new()
        .name("disc-wasapi-enum".into())
        .spawn(|| {
            let Ok(apartment) = MtaApartment::ensure() else {
                return Vec::new();
            };
            let devices = enumerate_with_apartment();
            drop(apartment);
            devices
        })
        .ok()
        .and_then(|handle| handle.join().ok())
        .unwrap_or_default()
}

/// Standard speaker channel mask for `WAVEFORMATEXTENSIBLE`.
fn channel_mask_for(channels: u16) -> u32 {
    match channels {
        1 => 0x0000_0004, // FC
        2 => 0x0000_0003, // FL | FR
        3 => 0x0000_0007, // FL | FR | FC
        4 => 0x0000_0033, // FL | FR | BL | BR
        5 => 0x0000_0037, // FL | FR | FC | BL | BR
        6 => 0x0000_003f, // 5.1: FL | FR | FC | LFE | BL | BR
        7 => 0x0000_013f, // 6.1
        8 => 0x0000_063f, // 7.1: FL | FR | FC | LFE | BL | BR | SL | SR
        n => {
            if n >= 32 {
                u32::MAX
            } else {
                (1u32 << n).saturating_sub(1)
            }
        }
    }
}

/// Build a requested 16-bit PCM format header matching the caller's rate and
/// channel count (using `WAVEFORMATEXTENSIBLE` for >2 channels).
fn build_requested_pcm16_format(rate: u32, channels: u16) -> WaveFormatExtensible {
    let block_align = channels.saturating_mul(2);
    let avg_bytes_per_sec = rate.saturating_mul(u32::from(block_align));
    if channels <= 2 {
        WaveFormatExtensible {
            format: WaveFormatEx {
                format_tag: WAVE_FORMAT_PCM,
                channels,
                samples_per_sec: rate,
                avg_bytes_per_sec,
                block_align,
                bits_per_sample: 16,
                cb_size: 0,
            },
            valid_bits_per_sample: 16,
            channel_mask: channel_mask_for(channels),
            sub_format: KSDATAFORMAT_SUBTYPE_PCM,
        }
    } else {
        WaveFormatExtensible {
            format: WaveFormatEx {
                format_tag: WAVE_FORMAT_EXTENSIBLE,
                channels,
                samples_per_sec: rate,
                avg_bytes_per_sec,
                block_align,
                bits_per_sample: 16,
                cb_size: 22,
            },
            valid_bits_per_sample: 16,
            channel_mask: channel_mask_for(channels),
            sub_format: KSDATAFORMAT_SUBTYPE_PCM,
        }
    }
}

/// Inspect a live `GetMixFormat` pointer (which may be an 18-byte
/// `WAVEFORMATEX` or a 40-byte `WAVEFORMATEXTENSIBLE`) and determine whether
/// its sample encoding is IEEE floating point or integer PCM.
///
/// Uses `read_unaligned` and copies packed fields into aligned locals so no
/// unaligned reference or overread beyond the 18-byte / 40-byte Win32 ABI
/// structs can ever occur.
unsafe fn classify_mix_format(format_ptr: P) -> R<(WaveFormatEx, bool)> {
    if format_ptr.is_null() {
        return Err("The endpoint published no mix format".into());
    }
    let format = std::ptr::read_unaligned(format_ptr as *const WaveFormatEx);
    let format_tag = format.format_tag;
    let cb_size = format.cb_size;
    let channels = format.channels;
    let samples_per_sec = format.samples_per_sec;
    let block_align = format.block_align;
    let bits_per_sample = format.bits_per_sample;
    if channels == 0 || samples_per_sec == 0 || block_align == 0 || bits_per_sample == 0 {
        return Err("The endpoint published an invalid zero-geometry mix format".into());
    }
    match format_tag {
        WAVE_FORMAT_PCM => Ok((format, false)),
        WAVE_FORMAT_IEEE_FLOAT => Ok((format, true)),
        WAVE_FORMAT_EXTENSIBLE => {
            if cb_size < 22 {
                return Err(format!(
                    "The endpoint published a truncated extensible format (cb_size={cb_size})"
                ));
            }
            let ext = std::ptr::read_unaligned(format_ptr as *const WaveFormatExtensible);
            let sub_format = ext.sub_format;
            let base_format = ext.format;
            if sub_format == KSDATAFORMAT_SUBTYPE_IEEE_FLOAT {
                Ok((base_format, true))
            } else if sub_format == KSDATAFORMAT_SUBTYPE_PCM {
                Ok((base_format, false))
            } else {
                Err("The endpoint published an unsupported extensible audio sub-format".into())
            }
        }
        other => Err(format!(
            "The endpoint published an unsupported audio format tag 0x{other:04x}"
        )),
    }
}

/// Thread-confined WASAPI resources owned exclusively by the MTA audio worker
/// thread. Never `Send`.
struct WasapiInner {
    render: Com,
    client: Com,
    block_align: u16,
    bits_per_sample: u16,
    is_float: bool,
    buffer_frames: u32,
    sample_rate: u32,
    channels: u32,
    frames_written: u64,
    underruns: u64,
    started: bool,
    // Declared LAST so Rust drops `render` and `client` (calling
    // `IUnknown::Release`) strictly BEFORE `_apartment` calls `CoUninitialize`.
    _apartment: MtaApartment,
}

impl Drop for WasapiInner {
    fn drop(&mut self) {
        if self.started && !self.client.0.is_null() {
            self.started = false;
            // SAFETY: the client is live on this owning MTA thread; slot 11 is Stop.
            let _ = vcall!(self.client, 11);
        }
    }
}

impl WasapiInner {
    fn open(device: &str, rate: u32, channels: u32, latency_ms: u32) -> R<Self> {
        if rate == 0 || channels == 0 || channels > u32::from(u16::MAX) {
            return Err("The monitoring stream needs a valid sample rate and channel count".into());
        }
        let apartment = MtaApartment::ensure()?;
        let activate_client = |endpoint: &Com| -> R<Com> {
            let mut client = Com::default();
            // SAFETY: the endpoint is live; slot 3 is Activate for IAudioClient.
            let hr = vcall!(
                endpoint,
                3,
                *const G => &IID_IAUDIO_CLIENT,
                u32 => CLSCTX_ALL,
                P => nil(),
                *mut P => &mut client.0
            );
            ck(hr, "Activating the audio client")?;
            if client.0.is_null() {
                return Err("Activating the audio client returned null".into());
            }
            Ok(client)
        };

        let endpoint = {
            let mut enumerator = Com::default();
            // SAFETY: CoCreateInstance takes class & interface GUIDs and out ptr.
            let hr = unsafe {
                CoCreateInstance(
                    &CLSID_MMDEVICE_ENUMERATOR as *const G as *const u8,
                    0,
                    CLSCTX_ALL,
                    &IID_IMMDEVICE_ENUMERATOR as *const G as *const u8,
                    &mut enumerator.0 as *mut P as *mut H,
                )
            };
            ck(hr, "The device enumerator")?;
            if enumerator.0.is_null() {
                return Err("The device enumerator returned null".into());
            }
            let mut endpoint = Com::default();
            let wanted = device.trim();
            let selected = if wanted.is_empty() || wanted.eq_ignore_ascii_case("default") {
                // SAFETY: the enumerator is live; slot 4 is GetDefaultAudioEndpoint.
                let mut hr = vcall!(
                    enumerator,
                    4,
                    u32 => DATA_FLOW_RENDER,
                    u32 => ROLE_MULTIMEDIA,
                    *mut P => &mut endpoint.0
                );
                if hr < 0 || endpoint.0.is_null() {
                    endpoint = Com::default();
                    hr = vcall!(
                        enumerator,
                        4,
                        u32 => DATA_FLOW_RENDER,
                        u32 => ROLE_CONSOLE,
                        *mut P => &mut endpoint.0
                    );
                }
                hr
            } else {
                let mut collection = Com::default();
                // SAFETY: the enumerator is live; slot 3 is EnumAudioEndpoints.
                let hr = vcall!(
                    enumerator,
                    3,
                    u32 => DATA_FLOW_RENDER,
                    u32 => DEVICE_STATE_ACTIVE,
                    *mut P => &mut collection.0
                );
                ck(hr, "Enumerating the render endpoints")?;
                if collection.0.is_null() {
                    return Err("Enumerating the render endpoints returned null".into());
                }
                let mut count: u32 = 0;
                // SAFETY: the collection is live; slot 3 is GetCount.
                ck(vcall!(collection, 3, *mut u32 => &mut count), "Counting the endpoints")?;
                let mut found = false;
                for index in 0..count {
                    let mut candidate = Com::default();
                    // SAFETY: the collection is live; slot 4 is Item.
                    if vcall!(collection, 4, u32 => index, *mut P => &mut candidate.0) < 0
                        || candidate.0.is_null()
                    {
                        continue;
                    }
                    let mut id: *mut u16 = std::ptr::null_mut();
                    // SAFETY: the candidate is live; slot 5 is GetId.
                    if vcall!(candidate, 5, *mut *mut u16 => &mut id) < 0 {
                        continue;
                    }
                    // SAFETY: GetId returns a CoTaskMemAlloc UTF-16 string owned by caller.
                    let candidate_id = unsafe { wide_cotaskmem_to_string(id) };
                    if candidate_id == wanted || candidate_id.ends_with(wanted) {
                        endpoint = candidate;
                        found = true;
                        break;
                    }
                }
                if !found {
                    return Err(format!("There is no render endpoint named {wanted:?}"));
                }
                0
            };
            ck(selected, "Selecting the render endpoint")?;
            if endpoint.0.is_null() {
                return Err("Selecting the render endpoint returned null".into());
            }
            endpoint
        };

        let buffer_hns = i64::from(latency_ms.max(1)) * 10_000;
        let requested = AlignedWaveFormatExtensible(build_requested_pcm16_format(rate, channels as u16));

        // First attempt: initialize in shared mode at the caller's exact sample
        // rate and channel geometry using WASAPI's built-in AUTOCONVERTPCM + SRC.
        let mut client = activate_client(&endpoint)?;
        let auto_flags =
            AUDCLNT_STREAMFLAGS_AUTOCONVERTPCM | AUDCLNT_STREAMFLAGS_SRC_DEFAULT_QUALITY;
        // SAFETY: `requested.0` is a valid, 8-byte-aligned packed WaveFormatEx
        // (cb_size=0, 18 bytes) or WaveFormatExtensible (cb_size=22, 40 bytes)
        // kept live across Initialize.
        let auto_hr = vcall!(
            client,
            3,
            u32 => SHARE_MODE_SHARED,
            u32 => auto_flags,
            i64 => buffer_hns,
            i64 => 0,
            P => &requested.0 as *const WaveFormatExtensible as P,
            P => nil()
        );

        let (format, is_float) = if auto_hr >= 0 {
            let requested_format = requested.0.format;
            (requested_format, false)
        } else {
            // Fall back to the endpoint's native shared-mode mix format.
            // Re-activate a clean IAudioClient and keep the CoTaskMemAlloc'd
            // WAVEFORMATEXTENSIBLE pointer alive across IAudioClient::Initialize.
            drop(client);
            client = activate_client(&endpoint)?;
            let mut format_ptr: P = nil();
            // SAFETY: the client is live; slot 8 is GetMixFormat.
            let hr = vcall!(client, 8, *mut P => &mut format_ptr);
            ck(hr, "Reading the mix format")?;
            if format_ptr.is_null() {
                return Err("The endpoint published no mix format".into());
            }
            let mix_guard = CoTaskMemBlock(format_ptr);
            // SAFETY: `mix_guard.0` points to the full live WAVEFORMATEX or
            // WAVEFORMATEXTENSIBLE allocated by GetMixFormat.
            let (mix_format, mix_is_float) = unsafe { classify_mix_format(mix_guard.0)? };
            // SAFETY: pass the full un-truncated `mix_guard.0` pointer directly
            // to IAudioClient::Initialize BEFORE `mix_guard` frees it.
            let hr = vcall!(
                client,
                3,
                u32 => SHARE_MODE_SHARED,
                u32 => 0,
                i64 => buffer_hns,
                i64 => 0,
                P => mix_guard.0,
                P => nil()
            );
            drop(mix_guard);
            ck(hr, "Initializing the audio client")?;
            (mix_format, mix_is_float)
        };

        let mut render = Com::default();
        // SAFETY: the client is live; slot 14 is GetService for IAudioRenderClient.
        let hr = vcall!(
            client,
            14,
            *const G => &IID_IAUDIO_RENDER_CLIENT,
            *mut P => &mut render.0
        );
        ck(hr, "Getting the render client")?;
        if render.0.is_null() {
            return Err("Getting the render client returned null".into());
        }
        let mut buffer_frames: u32 = 0;
        // SAFETY: the client is live; slot 4 is GetBufferSize.
        let hr = vcall!(client, 4, *mut u32 => &mut buffer_frames);
        ck(hr, "Reading the buffer size")?;
        if buffer_frames == 0 {
            return Err("The audio client reported a zero-frame render buffer".into());
        }
        // SAFETY: the client is live; slot 10 is Start.
        let hr = vcall!(client, 10);
        ck(hr, "Starting the audio client")?;
        drop(endpoint);

        let sample_rate = format.samples_per_sec;
        let format_channels = format.channels;
        let block_align = format.block_align;
        let bits_per_sample = format.bits_per_sample;

        Ok(Self {
            render,
            client,
            block_align: block_align.max(1),
            bits_per_sample,
            is_float,
            buffer_frames,
            sample_rate: sample_rate.max(1),
            channels: u32::from(format_channels.max(1)),
            frames_written: 0,
            underruns: 0,
            started: true,
            _apartment: apartment,
        })
    }

    fn write_i16_interleaved(&mut self, samples: &[i16]) -> R<u64> {
        if !self.started {
            return Err("The monitoring stream is stopped".into());
        }
        let channels = self.channels.max(1) as usize;
        if samples.len() % channels != 0 {
            return Err(format!(
                "Interleaved sample count {} is not a multiple of channel count {channels}",
                samples.len()
            ));
        }
        let frame_bytes = usize::from(self.block_align.max(1));
        let total_frames = samples.len() / channels;
        let mut written_frames = 0usize;
        let mut offset = 0usize;
        let mut checked_underrun = false;
        let mut stall_started: Option<Instant> = None;
        while written_frames < total_frames {
            let mut padding: u32 = 0;
            // SAFETY: the client is live; slot 6 is GetCurrentPadding.
            let hr = vcall!(self.client, 6, *mut u32 => &mut padding);
            ck(hr, "Reading the stream padding")?;
            // A true underrun occurs when an active stream that already queued
            // audio runs completely dry (`padding == 0`) before refilling.
            if !checked_underrun {
                checked_underrun = true;
                if self.frames_written > 0 && padding == 0 {
                    self.underruns += 1;
                }
            }
            let available = self.buffer_frames.saturating_sub(padding) as usize;
            if available == 0 {
                // Render buffer full is normal backpressure, not an underrun.
                let start = *stall_started.get_or_insert_with(Instant::now);
                if start.elapsed() >= WRITE_STALL_TIMEOUT {
                    return Err("The audio render endpoint stopped consuming frames".into());
                }
                thread::sleep(Duration::from_millis(2));
                continue;
            }
            stall_started = None;
            let take = available.min(total_frames - written_frames);
            let byte_len = take
                .checked_mul(frame_bytes)
                .ok_or("Render buffer byte length overflowed")?;
            let mut data: P = nil();
            // SAFETY: the render client is live; slot 3 is GetBuffer.
            let hr = vcall!(self.render, 3, u32 => take as u32, *mut P => &mut data);
            ck(hr, "Reserving the render buffer")?;
            if data.is_null() {
                return Err("The render buffer is unavailable".into());
            }
            // SAFETY: data points at `take` frames of `frame_bytes` bytes the
            // render client reserved; `write_frame_samples` zeroes and fills it.
            unsafe {
                let destination = std::slice::from_raw_parts_mut(data as *mut u8, byte_len);
                write_frame_samples(
                    destination,
                    &samples[offset..],
                    channels,
                    take,
                    self.is_float,
                    self.bits_per_sample,
                );
            }
            // SAFETY: the render client is live; slot 4 is ReleaseBuffer.
            let hr = vcall!(self.render, 4, u32 => take as u32, u32 => RELEASE_BUFFER_NONE);
            ck(hr, "Releasing the render buffer")?;
            offset += take * channels;
            written_frames += take;
        }
        self.frames_written += written_frames as u64;
        Ok(written_frames as u64)
    }

    fn stop(&mut self) -> R<()> {
        if !self.started {
            return Ok(());
        }
        self.started = false;
        // SAFETY: the client is live; slot 11 is Stop.
        let hr = vcall!(self.client, 11);
        ck(hr, "Stopping the audio client")
    }

    fn drain(&mut self) -> R<()> {
        if !self.started {
            return Ok(());
        }
        let deadline = Instant::now()
            + Duration::from_millis(
                (u64::from(self.buffer_frames.max(1)).saturating_mul(1_000)
                    / u64::from(self.sample_rate.max(1)))
                    + 50,
            );
        loop {
            let mut padding: u32 = 0;
            // SAFETY: the client is live; slot 6 is GetCurrentPadding.
            let hr = vcall!(self.client, 6, *mut u32 => &mut padding);
            if hr < 0 || padding == 0 || Instant::now() >= deadline {
                break;
            }
            thread::sleep(Duration::from_millis(2));
        }
        self.stop()
    }
}

struct OpenedMeta {
    sample_rate: u32,
    channels: u32,
    is_float: bool,
}

enum StreamCommand {
    Write {
        samples: Vec<i16>,
        reply: Sender<R<(u64, u64, u64)>>,
    },
    Drain {
        reply: Sender<R<()>>,
    },
    Stop {
        reply: Sender<R<()>>,
    },
    Shutdown,
}

fn run_wasapi_worker(
    device: String,
    rate: u32,
    channels: u32,
    latency_ms: u32,
    init_tx: Sender<R<OpenedMeta>>,
    rx: Receiver<StreamCommand>,
) {
    let mut inner = match WasapiInner::open(&device, rate, channels, latency_ms) {
        Ok(inner) => {
            let meta = OpenedMeta {
                sample_rate: inner.sample_rate,
                channels: inner.channels,
                is_float: inner.is_float,
            };
            let _ = init_tx.send(Ok(meta));
            inner
        }
        Err(error) => {
            let _ = init_tx.send(Err(error));
            return;
        }
    };

    while let Ok(command) = rx.recv() {
        match command {
            StreamCommand::Write { samples, reply } => {
                let res = inner
                    .write_i16_interleaved(&samples)
                    .map(|written| (written, inner.frames_written, inner.underruns));
                let _ = reply.send(res);
            }
            StreamCommand::Drain { reply } => {
                let _ = reply.send(inner.drain());
            }
            StreamCommand::Stop { reply } => {
                let _ = reply.send(inner.stop());
            }
            StreamCommand::Shutdown => break,
        }
    }
    // `inner` drops right here on this exact MTA thread:
    // 1. WasapiInner::drop stops the audio client if still running.
    // 2. `render` and `client` call IUnknown::Release.
    // 3. `_apartment` calls CoUninitialize on this same thread.
}

/// A live shared-mode render stream backed by a thread-confined MTA WASAPI
/// worker. Naturally `Send` with zero `unsafe impl Send`.
pub struct PcmStream {
    tx: Sender<StreamCommand>,
    worker: Option<JoinHandle<()>>,
    sample_rate: u32,
    channels: u32,
    is_float: bool,
    frames_written: u64,
    underruns: u64,
    started: bool,
}

impl PcmStream {
    /// Open the named render endpoint in shared mode at `rate` Hz over
    /// `channels` channels with the given buffer latency in milliseconds. An
    /// empty name or `default` selects the machine's default endpoint.
    pub fn open(device: &str, rate: u32, channels: u32, latency_ms: u32) -> R<Self> {
        if rate == 0 || channels == 0 {
            return Err("The monitoring stream needs a sample rate and a channel count".into());
        }
        let (init_tx, init_rx) = mpsc::channel();
        let (cmd_tx, cmd_rx) = mpsc::channel();
        let owned_device = device.to_owned();
        let worker = thread::Builder::new()
            .name("disc-wasapi-out".into())
            .spawn(move || {
                run_wasapi_worker(owned_device, rate, channels, latency_ms, init_tx, cmd_rx);
            })
            .map_err(|error| format!("Could not start the Windows audio output thread: {error}"))?;
        let meta = match init_rx.recv() {
            Ok(Ok(meta)) => meta,
            Ok(Err(error)) => {
                let _ = worker.join();
                return Err(error);
            }
            Err(_) => {
                let _ = worker.join();
                return Err("The Windows audio output thread terminated during open".into());
            }
        };
        Ok(Self {
            tx: cmd_tx,
            worker: Some(worker),
            sample_rate: meta.sample_rate,
            channels: meta.channels,
            is_float: meta.is_float,
            frames_written: 0,
            underruns: 0,
            started: true,
        })
    }

    /// Write interleaved signed sixteen bit samples and report the frames the
    /// endpoint accepted.
    pub fn write_i16_interleaved(&mut self, samples: &[i16]) -> R<u64> {
        if !self.started {
            return Err("The monitoring stream is stopped".into());
        }
        let channels = self.channels.max(1) as usize;
        if samples.len() % channels != 0 {
            return Err(format!(
                "Interleaved sample count {} is not a multiple of channel count {channels}",
                samples.len()
            ));
        }
        let (reply_tx, reply_rx) = mpsc::channel();
        self.tx
            .send(StreamCommand::Write {
                samples: samples.to_vec(),
                reply: reply_tx,
            })
            .map_err(|_| "The Windows audio output thread is no longer running".to_string())?;
        let (written, total_written, underruns) = reply_rx
            .recv()
            .map_err(|_| "The Windows audio output thread closed during write".to_string())??;
        self.frames_written = total_written;
        self.underruns = underruns;
        Ok(written)
    }

    /// The sample rate the stream runs at.
    pub fn sample_rate(&self) -> u32 {
        self.sample_rate
    }

    /// The channel count the stream carries.
    pub fn channels(&self) -> u32 {
        self.channels
    }

    /// Whether the stream carries floating point samples.
    pub fn is_float(&self) -> bool {
        self.is_float
    }

    /// The number of frames this stream has written since it was opened.
    pub fn frames_written(&self) -> u64 {
        self.frames_written
    }

    /// The number of times the endpoint drained dry before being refilled.
    pub fn underruns(&self) -> u64 {
        self.underruns
    }

    /// Stop the stream so the endpoint releases it.
    pub fn stop(&mut self) -> R<()> {
        if !self.started {
            return Ok(());
        }
        self.started = false;
        let (reply_tx, reply_rx) = mpsc::channel();
        if self.tx.send(StreamCommand::Stop { reply: reply_tx }).is_ok() {
            reply_rx
                .recv()
                .map_err(|_| "The Windows audio output thread closed during stop".to_string())??;
        }
        Ok(())
    }

    /// Wait until the endpoint has consumed the queued frames, then stop.
    pub fn drain(&mut self) -> R<()> {
        if !self.started {
            return Ok(());
        }
        self.started = false;
        let (reply_tx, reply_rx) = mpsc::channel();
        if self
            .tx
            .send(StreamCommand::Drain { reply: reply_tx })
            .is_ok()
        {
            reply_rx
                .recv()
                .map_err(|_| "The Windows audio output thread closed during drain".to_string())??;
        }
        Ok(())
    }

    /// The state the stream reports, as a plain word.
    pub fn state(&self) -> &'static str {
        if self.started {
            "running"
        } else {
            "stopped"
        }
    }
}

impl Drop for PcmStream {
    fn drop(&mut self) {
        self.started = false;
        let _ = self.tx.send(StreamCommand::Shutdown);
        if let Some(worker) = self.worker.take() {
            let _ = worker.join();
        }
    }
}

/// Copy `take` interleaved frames from `source` into `destination`, zeroing
/// the destination buffer first and converting signed 16-bit samples to the
/// mix format's exact sample width and MSB alignment.
fn write_frame_samples(
    destination: &mut [u8],
    source: &[i16],
    channels: usize,
    take: usize,
    is_float: bool,
    bits_per_sample: u16,
) {
    destination.fill(0);
    if take == 0 || channels == 0 {
        return;
    }
    let frame_bytes = destination.len() / take;
    let slot_bytes = frame_bytes / channels;
    let sample_bytes = usize::from(bits_per_sample / 8).min(slot_bytes);
    for frame in 0..take {
        for channel in 0..channels {
            let sample = source
                .get(frame * channels + channel)
                .copied()
                .unwrap_or(0);
            let at = frame * frame_bytes + channel * slot_bytes;
            if at + slot_bytes > destination.len() {
                continue;
            }
            if is_float {
                if sample_bytes >= 8 {
                    let bytes = (f64::from(sample) / 32768.0).to_le_bytes();
                    destination[at..at + 8].copy_from_slice(&bytes);
                } else if sample_bytes >= 4 {
                    let bytes = (f32::from(sample) / 32768.0).to_le_bytes();
                    destination[at..at + 4].copy_from_slice(&bytes);
                }
            } else {
                match sample_bytes {
                    0 => {}
                    1 => {
                        // Unsigned 8-bit PCM centered at 128.
                        let u = ((i32::from(sample) >> 8) + 128).clamp(0, 255) as u8;
                        destination[at] = u;
                    }
                    2 => {
                        destination[at..at + 2].copy_from_slice(&sample.to_le_bytes());
                    }
                    3 => {
                        // 24-bit signed little-endian PCM: MSB-aligned, LSB zeroed.
                        let bytes = sample.to_le_bytes();
                        destination[at] = 0;
                        destination[at + 1] = bytes[0];
                        destination[at + 2] = bytes[1];
                    }
                    _ => {
                        // 32-bit (or wider container) signed LE PCM: MSB-aligned,
                        // lower bits zeroed via destination.fill(0) above.
                        let shifted = (i32::from(sample) << 16).to_le_bytes();
                        let start = at + sample_bytes - 4;
                        destination[start..start + 4].copy_from_slice(&shifted);
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::mem::{align_of, offset_of, size_of};

    #[test]
    fn wasapi_wave_format_structs_match_exact_win32_abi() {
        assert_eq!(size_of::<G>(), 16);
        assert_eq!(size_of::<PropertyKey>(), 20);
        assert_eq!(size_of::<WaveFormatEx>(), 18);
        assert_eq!(align_of::<WaveFormatEx>(), 1);
        assert_eq!(size_of::<WaveFormatExtensible>(), 40);
        assert_eq!(align_of::<WaveFormatExtensible>(), 1);

        assert_eq!(offset_of!(WaveFormatEx, format_tag), 0);
        assert_eq!(offset_of!(WaveFormatEx, channels), 2);
        assert_eq!(offset_of!(WaveFormatEx, samples_per_sec), 4);
        assert_eq!(offset_of!(WaveFormatEx, avg_bytes_per_sec), 8);
        assert_eq!(offset_of!(WaveFormatEx, block_align), 12);
        assert_eq!(offset_of!(WaveFormatEx, bits_per_sample), 14);
        assert_eq!(offset_of!(WaveFormatEx, cb_size), 16);

        assert_eq!(offset_of!(WaveFormatExtensible, format), 0);
        assert_eq!(offset_of!(WaveFormatExtensible, valid_bits_per_sample), 18);
        assert_eq!(offset_of!(WaveFormatExtensible, channel_mask), 20);
        assert_eq!(offset_of!(WaveFormatExtensible, sub_format), 24);

        #[cfg(target_pointer_width = "64")]
        assert_eq!(size_of::<PropVariant>(), 24);
        #[cfg(target_pointer_width = "32")]
        assert_eq!(size_of::<PropVariant>(), 16);

        // Verify byte-exact Win32 wire layout for 6-channel WAVEFORMATEXTENSIBLE.
        let ext = build_requested_pcm16_format(48_000, 6);
        // SAFETY: WaveFormatExtensible is #[repr(C, packed)] with no padding bytes.
        let bytes: [u8; 40] = unsafe { std::mem::transmute(ext) };
        assert_eq!(u16::from_le_bytes([bytes[0], bytes[1]]), WAVE_FORMAT_EXTENSIBLE);
        assert_eq!(u16::from_le_bytes([bytes[2], bytes[3]]), 6);
        assert_eq!(u32::from_le_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]), 48_000);
        assert_eq!(u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]), 48_000 * 12);
        assert_eq!(u16::from_le_bytes([bytes[12], bytes[13]]), 12);
        assert_eq!(u16::from_le_bytes([bytes[14], bytes[15]]), 16);
        assert_eq!(u16::from_le_bytes([bytes[16], bytes[17]]), 22);
        assert_eq!(u16::from_le_bytes([bytes[18], bytes[19]]), 16);
        assert_eq!(u32::from_le_bytes([bytes[20], bytes[21], bytes[22], bytes[23]]), 0x0000_003f);
        let subtype: G = unsafe { std::ptr::read_unaligned(bytes.as_ptr().add(24) as *const G) };
        assert!(subtype == KSDATAFORMAT_SUBTYPE_PCM);
    }

    #[test]
    fn classify_mix_format_reads_exact_18_and_40_byte_buffers_including_unaligned() {
        // Null pointer refused cleanly.
        assert!(unsafe { classify_mix_format(nil()) }.is_err());

        // Exact 18-byte heap buffer for WAVE_FORMAT_PCM (no overread beyond 18 bytes).
        let pcm_buf: Box<[u8; 18]> = Box::new({
            let mut b = [0u8; 18];
            b[0..2].copy_from_slice(&WAVE_FORMAT_PCM.to_le_bytes());
            b[2..4].copy_from_slice(&2u16.to_le_bytes());
            b[4..8].copy_from_slice(&48_000u32.to_le_bytes());
            b[8..12].copy_from_slice(&(48_000u32 * 4).to_le_bytes());
            b[12..14].copy_from_slice(&4u16.to_le_bytes());
            b[14..16].copy_from_slice(&16u16.to_le_bytes());
            b[16..18].copy_from_slice(&0u16.to_le_bytes());
            b
        });
        let (fmt, is_float) = unsafe { classify_mix_format(pcm_buf.as_ptr() as P) }.unwrap();
        let sr = fmt.samples_per_sec;
        let ch = fmt.channels;
        assert!(!is_float);
        assert_eq!(sr, 48_000);
        assert_eq!(ch, 2);

        // Exact 40-byte heap buffer for WAVE_FORMAT_EXTENSIBLE IEEE float (offset 24 subtype).
        let mut ext_buf: Box<[u8; 40]> = Box::new([0u8; 40]);
        ext_buf[0..2].copy_from_slice(&WAVE_FORMAT_EXTENSIBLE.to_le_bytes());
        ext_buf[2..4].copy_from_slice(&2u16.to_le_bytes());
        ext_buf[4..8].copy_from_slice(&48_000u32.to_le_bytes());
        ext_buf[8..12].copy_from_slice(&(48_000u32 * 8).to_le_bytes());
        ext_buf[12..14].copy_from_slice(&8u16.to_le_bytes());
        ext_buf[14..16].copy_from_slice(&32u16.to_le_bytes());
        ext_buf[16..18].copy_from_slice(&22u16.to_le_bytes());
        ext_buf[18..20].copy_from_slice(&32u16.to_le_bytes());
        ext_buf[20..24].copy_from_slice(&0x0000_0003u32.to_le_bytes());
        let float_guid_bytes: [u8; 16] = unsafe { std::mem::transmute(KSDATAFORMAT_SUBTYPE_IEEE_FLOAT) };
        ext_buf[24..40].copy_from_slice(&float_guid_bytes);

        let (ext_fmt, ext_float) = unsafe { classify_mix_format(ext_buf.as_ptr() as P) }.unwrap();
        let ext_sr = ext_fmt.samples_per_sec;
        let ext_bits = ext_fmt.bits_per_sample;
        let ext_ba = ext_fmt.block_align;
        assert!(ext_float);
        assert_eq!(ext_sr, 48_000);
        assert_eq!(ext_bits, 32);
        assert_eq!(ext_ba, 8);

        // Unaligned (+1 byte offset) 40-byte WAVE_FORMAT_EXTENSIBLE PCM buffer.
        let mut unaligned = [0u8; 41];
        let pcm_ext = build_requested_pcm16_format(44_100, 6);
        let pcm_ext_bytes: [u8; 40] = unsafe { std::mem::transmute(pcm_ext) };
        unaligned[1..41].copy_from_slice(&pcm_ext_bytes);
        let (u_fmt, u_float) =
            unsafe { classify_mix_format(unaligned.as_ptr().add(1) as P) }.unwrap();
        let u_sr = u_fmt.samples_per_sec;
        let u_ch = u_fmt.channels;
        assert!(!u_float);
        assert_eq!(u_sr, 44_100);
        assert_eq!(u_ch, 6);

        // Truncated extensible cb_size < 22 must be refused before reading past byte 18.
        let mut trunc = *pcm_buf;
        trunc[0..2].copy_from_slice(&WAVE_FORMAT_EXTENSIBLE.to_le_bytes());
        trunc[16..18].copy_from_slice(&10u16.to_le_bytes());
        let Err(err) = (unsafe { classify_mix_format(trunc.as_ptr() as P) }) else {
            panic!("truncated extensible format must be refused");
        };
        assert!(err.contains("truncated extensible format"), "{err}");

        // Zero-channel / zero-rate mix format must be refused.
        let mut zero_ch = *pcm_buf;
        zero_ch[2..4].copy_from_slice(&0u16.to_le_bytes());
        assert!(unsafe { classify_mix_format(zero_ch.as_ptr() as P) }.is_err());
    }

    #[test]
    fn write_frame_samples_converts_pcm_and_float_formats_accurately() {
        let src = [16384i16, -16384i16];
        // 32-bit float stereo
        let mut f32_dst = [0xAAu8; 8];
        write_frame_samples(&mut f32_dst, &src, 2, 1, true, 32);
        let l = f32::from_le_bytes([f32_dst[0], f32_dst[1], f32_dst[2], f32_dst[3]]);
        let r = f32::from_le_bytes([f32_dst[4], f32_dst[5], f32_dst[6], f32_dst[7]]);
        assert!((l - 0.5).abs() < 1e-6 && (r + 0.5).abs() < 1e-6);

        // 24-bit packed PCM stereo (MSB aligned, LSB zero)
        let mut p24_dst = [0xAAu8; 6];
        write_frame_samples(&mut p24_dst, &src, 2, 1, false, 24);
        assert_eq!(p24_dst[0], 0);
        assert_eq!(i16::from_le_bytes([p24_dst[1], p24_dst[2]]), 16384);
        assert_eq!(p24_dst[3], 0);
        assert_eq!(i16::from_le_bytes([p24_dst[4], p24_dst[5]]), -16384);

        // 32-bit PCM stereo (MSB aligned in 32-bit container)
        let mut p32_dst = [0xAAu8; 8];
        write_frame_samples(&mut p32_dst, &src, 2, 1, false, 32);
        assert_eq!(i32::from_le_bytes([p32_dst[0], p32_dst[1], p32_dst[2], p32_dst[3]]), 16384i32 << 16);
        assert_eq!(i32::from_le_bytes([p32_dst[4], p32_dst[5], p32_dst[6], p32_dst[7]]), (-16384i32) << 16);
    }

    #[test]
    fn enumerate_windows_render_endpoints_safely() {
        // Exercises COM MTA initialization, IMMDeviceEnumerator, IMMDevice::GetId,
        // and IMMDevice::OpenPropertyStore(STGM_READ, &mut store) + PropVariantClear.
        let devices = enumerate();
        for dev in &devices {
            assert!(!dev.id.is_empty());
            assert!(!dev.name.is_empty());
        }
    }
}
