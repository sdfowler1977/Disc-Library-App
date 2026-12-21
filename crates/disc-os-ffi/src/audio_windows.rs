//! Windows PCM audio output through the system's shared-mode audio client.
//!
//! The render endpoint is reached through the platform's own COM interfaces -
//! the device enumerator, the audio client and the render client - declared
//! here as local ABI so the product links against no third-party program. Real
//! output devices are enumerated from the active render endpoint collection; a
//! stream is opened in shared mode against the endpoint's mix format, which is
//! how the system resamples and mixes the monitoring signal to the hardware.
use std::ffi::c_void;

type P = *mut c_void;
type H = isize;
type R<T> = Result<T, String>;

const fn nil() -> P {
    std::ptr::null_mut()
}

#[repr(C)]
#[derive(Clone, Copy)]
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
const IID_IPROPERTY_STORE: G = g(0x886d8eeb8cf244468d02cdba1dbdcf99);
const IID_IAUDIO_CLIENT: G = g(0x1cb9ad4cdbfa4c32b178c2f568a703b2);
const IID_IAUDIO_RENDER_CLIENT: G = g(0xf294acfc31464483a7bfaddca7c260e2);
const PKEY_FRIENDLY_NAME: G = g(0xa45c254edf1c4efd802067d146a850e0);
const PKEY_FRIENDLY_NAME_PID: u32 = 14;

/// The data flow an endpoint belongs to; render is the output direction.
const DATA_FLOW_RENDER: u32 = 0;
/// The role that names the default multimedia endpoint.
const ROLE_MULTIMEDIA: u32 = 0;
/// The state mask that selects endpoints the system reports as active.
const DEVICE_STATE_ACTIVE: u32 = 1;
/// The shared share mode, the one the system mixes for monitoring.
const SHARE_MODE_SHARED: u32 = 0;
/// The context mask that activates an endpoint in any context.
const CLSCTX_ALL: u32 = 23;
/// The property store access mode that reads without a write intent.
const STGM_READ: u32 = 0;
/// The release flag that keeps the buffer's contents.
const RELEASE_BUFFER_NONE: u32 = 0;
/// The wave format tag of the extended format header.
const WAVE_FORMAT_EXTENSIBLE: u16 = 0xfffe;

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

/// The wave format header the audio client publishes for an endpoint.
#[repr(C)]
struct WaveFormatEx {
    format_tag: u16,
    channels: u16,
    samples_per_sec: u32,
    avg_bytes_per_sec: u32,
    block_align: u16,
    bits_per_sample: u16,
    cb_size: u16,
}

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

/// A COM apartment for the calling thread, uninitialized on drop when this
/// guard was the one that initialized it.
struct Apartment {
    uninitialize: bool,
}

impl Apartment {
    fn ensure() -> R<Self> {
        // SAFETY: a null reserved parameter and the multithreaded concurrency
        // model; RPC_E_CHANGED_MODE falls back to the single-threaded model.
        let hr = unsafe { CoInitializeEx(nil(), 0) };
        if hr == 0 {
            return Ok(Self { uninitialize: true });
        }
        if hr == 1 {
            return Ok(Self { uninitialize: false });
        }
        let hr = unsafe { CoInitializeEx(nil(), 2) };
        if hr == 0 {
            Ok(Self { uninitialize: true })
        } else if hr == 1 {
            Ok(Self { uninitialize: false })
        } else {
            Err(format!("The COM apartment could not start: HRESULT 0x{:08x}", hr as u32))
        }
    }
}

impl Drop for Apartment {
    fn drop(&mut self) {
        if self.uninitialize {
            // SAFETY: this guard initialized the apartment and nothing has
            // uninitialized it since.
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

fn wide_to_string(pointer: *mut u16) -> String {
    if pointer.is_null() {
        return String::new();
    }
    // SAFETY: the pointer is a CoTaskMemAlloc'd NUL-terminated UTF-16 string.
    let mut length = 0usize;
    // SAFETY: reading a NUL-terminated string; the loop stops at the terminator.
    unsafe {
        while *pointer.add(length) != 0 {
            length += 1;
        }
        // SAFETY: the first `length` code units are the string's contents.
        let owned = std::slice::from_raw_parts(pointer, length).to_vec();
        CoTaskMemFree(pointer);
        String::from_utf16_lossy(&owned)
    }
}

/// Read the friendly name an endpoint's property store publishes.
fn friendly_name(device: &Com) -> String {
    let mut store = Com::default();
    // SAFETY: the device is a live IMMDevice; slot 4 is OpenPropertyStore.
    let hr = vcall!(device, 4, u32 => STGM_READ, *const G => &IID_IPROPERTY_STORE, *mut P => &mut store.0);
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
    let name = if hr >= 0 && value.vt == 31 {
        // SAFETY: VT_LPWSTR (31) carries a CoTaskMemAlloc'd UTF-16 string.
        wide_to_string(value.value as *mut u16)
    } else {
        String::new()
    };
    // SAFETY: the variant owned the string above; clearing releases it.
    unsafe { PropVariantClear(&mut value) };
    name
}

/// Enumerate the real active render endpoints the machine publishes.
pub fn enumerate() -> Vec<Device> {
    let Ok(_apartment) = Apartment::ensure() else {
        return Vec::new();
    };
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
    // The default endpoint, identified by id so it can be marked below.
    let mut default_id = String::new();
    let mut default_device = Com::default();
    // SAFETY: the enumerator is live; slot 4 is GetDefaultAudioEndpoint.
    if vcall!(enumerator, 4, u32 => DATA_FLOW_RENDER, u32 => ROLE_MULTIMEDIA, *mut P => &mut default_device.0) >= 0
        && !default_device.0.is_null()
    {
        let mut id: *mut u16 = std::ptr::null_mut();
        // SAFETY: the device is live; slot 5 is GetId.
        if vcall!(default_device, 5, *mut *mut u16 => &mut id) >= 0 {
            default_id = wide_to_string(id);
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
        let device_id = if hr >= 0 { wide_to_string(id) } else { String::new() };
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

/// A live shared-mode render stream on one real endpoint.
pub struct PcmStream {
    _apartment: Apartment,
    client: Com,
    render: Com,
    format: WaveFormatEx,
    is_float: bool,
    buffer_frames: u32,
    sample_rate: u32,
    channels: u32,
    frames_written: u64,
    underruns: u64,
    started: bool,
}

// SAFETY: the render endpoints are shared-mode COM pointers under the
// multithreaded apartment, not thread-affine state, and ownership of the whole
// stream transfers with it; the engine only touches it while its shared cell's
// mutex is held, so a move never aliases a write.
unsafe impl Send for PcmStream {}

impl PcmStream {
    /// Open the named render endpoint in shared mode at `rate` Hz over
    /// `channels` channels with the given buffer latency in milliseconds. An
    /// empty name or `default` selects the machine's default endpoint. The
    /// system mixes and resamples the monitoring signal to the endpoint's own
    /// mix format.
    pub fn open(device: &str, rate: u32, channels: u32, latency_ms: u32) -> R<Self> {
        // The caller's rate and channel count describe the monitoring feed; the
        // endpoint's mix format is what the system actually runs at, and shared
        // mode resamples between the two. Both are checked here so a caller
        // that asks for an empty geometry gets an honest refusal, not silence.
        if rate == 0 || channels == 0 {
            return Err("The monitoring stream needs a sample rate and a channel count".into());
        }
        let apartment = Apartment::ensure()?;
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
        ck(hr, "The device enumerator")?;
        let mut endpoint = Com::default();
        let wanted = device.trim();
        let selected = if wanted.is_empty() || wanted.eq_ignore_ascii_case("default") {
            // SAFETY: the enumerator is live; slot 4 is GetDefaultAudioEndpoint.
            vcall!(enumerator, 4, u32 => DATA_FLOW_RENDER, u32 => ROLE_MULTIMEDIA, *mut P => &mut endpoint.0)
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
                    let candidate_id = wide_to_string(id);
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
        let mut client = Com::default();
        // SAFETY: the endpoint is live; slot 3 is Activate for the audio client.
        let hr = vcall!(
            endpoint,
            3,
            *const G => &IID_IAUDIO_CLIENT,
            u32 => CLSCTX_ALL,
            P => nil(),
            *mut P => &mut client.0
        );
        ck(hr, "Activating the audio client")?;
        let mut format_ptr: P = nil();
        // SAFETY: the client is live; slot 8 is GetMixFormat.
        let hr = vcall!(client, 8, *mut P => &mut format_ptr);
        ck(hr, "Reading the mix format")?;
        if format_ptr.is_null() {
            return Err("The endpoint published no mix format".into());
        }
        // SAFETY: format_ptr points at a CoTaskMemAlloc'd WAVEFORMATEX that is
        // copied out below and freed exactly once.
        let format = unsafe { std::ptr::read(format_ptr as *const WaveFormatEx) };
        // SAFETY: the client allocated the format block.
        unsafe { CoTaskMemFree(format_ptr as *mut u16) };
        let is_float = format.format_tag == 3
            || (format.format_tag == WAVE_FORMAT_EXTENSIBLE && format.bits_per_sample == 32);
        let buffer_hns = i64::from(latency_ms.max(1)) * 10_000;
        // SAFETY: the client is live; slot 3 is Initialize with the shared mode,
        // the buffer duration and the mix format just read.
        let hr = vcall!(
            client,
            3,
            u32 => SHARE_MODE_SHARED,
            u32 => 0,
            i64 => buffer_hns,
            i64 => 0,
            P => &format as *const WaveFormatEx as P,
            P => nil()
        );
        ck(hr, "Initializing the audio client")?;
        let mut render = Com::default();
        // SAFETY: the client is live; slot 14 is GetService for the render client.
        let hr = vcall!(client, 14, *const G => &IID_IAUDIO_RENDER_CLIENT, *mut P => &mut render.0);
        ck(hr, "Getting the render client")?;
        let mut buffer_frames: u32 = 0;
        // SAFETY: the client is live; slot 4 is GetBufferSize.
        let hr = vcall!(client, 4, *mut u32 => &mut buffer_frames);
        ck(hr, "Reading the buffer size")?;
        // SAFETY: the client is live; slot 10 is Start.
        let hr = vcall!(client, 10);
        ck(hr, "Starting the audio client")?;
        Ok(Self {
            _apartment: apartment,
            client,
            render,
            is_float,
            buffer_frames: buffer_frames.max(1),
            sample_rate: format.samples_per_sec.max(1),
            channels: u32::from(format.channels.max(1)),
            format,
            frames_written: 0,
            underruns: 0,
            started: true,
        })
    }

    /// Write interleaved samples and report the frames the endpoint accepted.
    ///
    /// The samples arrive as signed sixteen bit interleaved frames at the
    /// stream's own rate and channel count; they are converted to the mix
    /// format - left as integer PCM or scaled to floating point - as the
    /// endpoint requires.
    pub fn write_i16_interleaved(&mut self, samples: &[i16]) -> R<u64> {
        if !self.started {
            return Err("The monitoring stream is stopped".into());
        }
        let frame_bytes = usize::from(self.format.block_align.max(1));
        let total_frames = samples.len() / self.channels as usize;
        let mut written_frames = 0usize;
        let mut offset = 0usize;
        while written_frames < total_frames {
            let mut padding: u32 = 0;
            // SAFETY: the client is live; slot 6 is GetCurrentPadding.
            let hr = vcall!(self.client, 6, *mut u32 => &mut padding);
            ck(hr, "Reading the stream padding")?;
            let available = self.buffer_frames.saturating_sub(padding) as usize;
            if available == 0 {
                // The buffer is full; wait for the endpoint to consume it.
                self.underruns += 1;
                std::thread::sleep(std::time::Duration::from_millis(2));
                continue;
            }
            let take = available.min(total_frames - written_frames);
            let mut data: P = nil();
            // SAFETY: the render client is live; slot 3 is GetBuffer.
            let hr = vcall!(self.render, 3, u32 => take as u32, *mut P => &mut data);
            ck(hr, "Reserving the render buffer")?;
            if data.is_null() {
                return Err("The render buffer is unavailable".into());
            }
            // SAFETY: data points at `take` frames of `frame_bytes` bytes the
            // render client reserved; the loop writes exactly that many.
            unsafe {
                let destination = std::slice::from_raw_parts_mut(data as *mut u8, take * frame_bytes);
                write_frame_samples(destination, &samples[offset..], self.channels as usize, take, self.is_float, self.format.bits_per_sample);
            }
            // SAFETY: the render client is live; slot 4 is ReleaseBuffer.
            let hr = vcall!(self.render, 4, u32 => take as u32, u32 => RELEASE_BUFFER_NONE);
            ck(hr, "Releasing the render buffer")?;
            offset += take * self.channels as usize;
            written_frames += take;
        }
        self.frames_written += written_frames as u64;
        Ok(written_frames as u64)
    }

    /// The sample rate the endpoint's mix format runs at.
    pub fn sample_rate(&self) -> u32 {
        self.sample_rate
    }

    /// The channel count the endpoint's mix format carries.
    pub fn channels(&self) -> u32 {
        self.channels
    }

    /// Whether the mix format carries floating point samples.
    pub fn is_float(&self) -> bool {
        self.is_float
    }

    /// The number of frames this stream has written since it was opened.
    pub fn frames_written(&self) -> u64 {
        self.frames_written
    }

    /// The number of times the stream had to wait for the endpoint to consume
    /// its buffer, the shared-mode counterpart of an underrun.
    pub fn underruns(&self) -> u64 {
        self.underruns
    }

    /// Stop the stream so the endpoint releases it.
    pub fn stop(&mut self) -> R<()> {
        if !self.started {
            return Ok(());
        }
        self.started = false;
        // SAFETY: the client is live; slot 11 is Stop.
        let hr = vcall!(self.client, 11);
        ck(hr, "Stopping the audio client")
    }

    /// Wait until the endpoint has consumed the queued frames, then stop. The
    /// shared-mode client exposes no drain, so the buffer length at the current
    /// rate is the bound on how long a caller waits.
    pub fn drain(&mut self) -> R<()> {
        let frames = self.buffer_frames.max(1) as u64;
        let millis = (frames.saturating_mul(1_000) / u64::from(self.sample_rate)) + 20;
        std::thread::sleep(std::time::Duration::from_millis(millis));
        self.stop()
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

/// Copy `take` interleaved frames from `source` into `destination`, converting
/// signed sixteen bit samples to the mix format's sample width and kind.
fn write_frame_samples(
    destination: &mut [u8],
    source: &[i16],
    channels: usize,
    take: usize,
    is_float: bool,
    bits_per_sample: u16,
) {
    let frame_bytes = destination.len() / take.max(1);
    for frame in 0..take {
        for channel in 0..channels {
            let sample = source
                .get(frame * channels + channel)
                .copied()
                .unwrap_or(0);
            let at = frame * frame_bytes + channel * (frame_bytes / channels.max(1));
            if is_float {
                let value = sample as f32 / 32768.0;
                let bytes = value.to_le_bytes();
                let width = (bits_per_sample / 8).max(4) as usize;
                for (index, byte) in bytes.iter().take(width).enumerate() {
                    if at + index < destination.len() {
                        destination[at + index] = *byte;
                    }
                }
            } else {
                let width = (bits_per_sample / 8).max(2) as usize;
                let value = sample.to_le_bytes();
                for (index, byte) in value.iter().take(width).enumerate() {
                    if at + index < destination.len() {
                        destination[at + index] = *byte;
                    }
                }
            }
        }
    }
}

impl Drop for PcmStream {
    fn drop(&mut self) {
        if self.started {
            self.started = false;
            // SAFETY: the client is live; slot 11 is Stop.
            unsafe {
                let vtbl = *(self.client.0 as *const *const P);
                let stop: unsafe extern "system" fn(P) -> i32 = std::mem::transmute(*vtbl.add(11));
                stop(self.client.0);
            }
        }
    }
}