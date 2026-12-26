//! Safe OS audio monitoring output wrappers (Windows WASAPI Render + WinMM
//! fallback; Linux direct kernel ALSA PCM character-device ioctl output).
//!
//! All `unsafe` OS FFI lives inside this crate so the audio mixer, UI, and
//! live recorder route monitor mixes directly to real hardware endpoints
//! without external programs, sound servers, or dynamically loaded third-party
//! runtime libraries.

use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

/// One discovered OS audio playback / monitoring endpoint.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AudioOutputDevice {
    /// Stable OS endpoint identifier (or backend-qualified device token).
    pub id: String,
    /// Human-readable friendly device name reported by the OS.
    pub name: String,
    /// True when this endpoint is the OS default render device.
    pub default: bool,
    /// Native endpoint channel count reported by the OS mixer.
    pub channels: u16,
    /// Native endpoint sample rate in hertz reported by the OS mixer.
    pub sample_rate: u32,
    /// Active OS audio backend (`"wasapi"`, `"winmm"`, `"alsa"`).
    pub backend: String,
}

/// Measured receipt from delivering a monitor mix buffer to a hardware endpoint.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MonitorPlaybackReceipt {
    /// OS audio backend that delivered the frames.
    pub backend: String,
    /// Selected endpoint identifier.
    pub device_id: String,
    /// Selected endpoint friendly name.
    pub device_name: String,
    /// Hardware endpoint sample rate used for output, in hertz.
    pub sample_rate: u32,
    /// Hardware endpoint channel count used for output.
    pub channels: u16,
    /// Source PCM frames accepted and delivered to the endpoint.
    pub source_frames: usize,
    /// Hardware PCM frames written to the OS render buffer.
    pub frames_written: usize,
    /// Playback duration delivered, in milliseconds.
    pub duration_ms: u64,
    /// True when PCM frames were genuinely written to an OS audio output endpoint.
    pub delivered_to_hardware: bool,
    /// Honest diagnostic reason when hardware playback could not open or degraded.
    pub fallback_reason: Option<String>,
}

/// Live telemetry snapshot for an active continuous monitoring output stream.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MonitorStreamStats {
    pub active: bool,
    pub backend: String,
    pub device_id: String,
    pub device_name: String,
    pub sample_rate: u32,
    pub channels: u16,
    pub frames_written: u64,
    pub underruns: u64,
    pub queued_frames: usize,
}

/// Returns true when the requested device string explicitly disables monitoring.
pub fn is_disabled_device_name(name: &str) -> bool {
    matches!(
        name.trim().to_ascii_lowercase().as_str(),
        "disabled" | "none" | "off" | "muted"
    )
}

/// Returns true when the requested device string refers to the system default endpoint.
pub fn is_default_device_name(name: &str) -> bool {
    let trimmed = name.trim();
    trimmed.is_empty() || trimmed.eq_ignore_ascii_case("default") || trimmed.eq_ignore_ascii_case("system")
}

/// Enumerate all active audio playback / monitoring endpoints exposed by the OS.
pub fn enumerate_output_devices() -> Vec<AudioOutputDevice> {
    #[cfg(windows)]
    {
        win_audio::enumerate_devices()
    }
    #[cfg(target_os = "linux")]
    {
        linux_audio::enumerate_devices()
    }
    #[cfg(not(any(windows, target_os = "linux")))]
    {
        Vec::new()
    }
}

/// Resolve an optional user device specifier (`None`, `"Default"`, exact ID, or
/// case-insensitive name match) against live OS monitoring endpoints.
pub fn resolve_output_device(requested: Option<&str>) -> Result<AudioOutputDevice, String> {
    if let Some(raw) = requested {
        if is_disabled_device_name(raw) {
            return Err("Audio monitoring device is disabled".into());
        }
    }
    let devices = enumerate_output_devices();
    if devices.is_empty() {
        return Err("No active OS audio monitoring output devices are available on this host".into());
    }
    let Some(req) = requested.filter(|s| !is_default_device_name(s)) else {
        return Ok(devices
            .iter()
            .find(|d| d.default)
            .cloned()
            .unwrap_or_else(|| devices[0].clone()));
    };
    let needle = req.trim().to_ascii_lowercase();
    if let Some(exact) = devices
        .iter()
        .find(|d| d.id.to_ascii_lowercase() == needle || d.name.to_ascii_lowercase() == needle)
    {
        return Ok(exact.clone());
    }
    if let Some(partial) = devices
        .iter()
        .find(|d| d.name.to_ascii_lowercase().contains(&needle) || d.id.to_ascii_lowercase().contains(&needle))
    {
        return Ok(partial.clone());
    }
    Err(format!("Monitoring output device {req:?} was not found"))
}

/// Adapt interleaved f32 audio from `(src_rate, src_ch)` to `(dst_rate, dst_ch)`
/// using linear interpolation and energy-preserving channel folding/expansion.
pub fn adapt_interleaved_f32(
    src: &[f32],
    src_rate: u32,
    src_ch: usize,
    dst_rate: u32,
    dst_ch: usize,
) -> Vec<f32> {
    let src_ch = src_ch.max(1);
    let dst_ch = dst_ch.max(1);
    let src_rate = src_rate.max(1);
    let dst_rate = dst_rate.max(1);
    let src_frames = src.len() / src_ch;
    if src_frames == 0 {
        return Vec::new();
    }
    let dst_frames = if src_rate == dst_rate {
        src_frames
    } else {
        ((src_frames as u128 * dst_rate as u128).div_ceil(src_rate as u128)) as usize
    }
    .max(1);

    let mut out = vec![0.0f32; dst_frames * dst_ch];
    let ratio = src_rate as f64 / dst_rate as f64;
    let mut frame_buf = vec![0.0f32; src_ch];

    for f in 0..dst_frames {
        if src_rate == dst_rate {
            let base = f * src_ch;
            frame_buf.copy_from_slice(&src[base..base + src_ch]);
        } else {
            let pos = (f as f64 * ratio).min((src_frames - 1) as f64);
            let i0 = pos.floor() as usize;
            let i1 = (i0 + 1).min(src_frames - 1);
            let frac = (pos - i0 as f64) as f32;
            let b0 = i0 * src_ch;
            let b1 = i1 * src_ch;
            for c in 0..src_ch {
                frame_buf[c] = src[b0 + c] * (1.0 - frac) + src[b1 + c] * frac;
            }
        }
        let out_base = f * dst_ch;
        if src_ch == dst_ch {
            out[out_base..out_base + dst_ch].copy_from_slice(&frame_buf);
        } else if src_ch == 1 {
            let s = frame_buf[0];
            for c in 0..dst_ch.min(2) {
                out[out_base + c] = s;
            }
        } else if dst_ch == 1 {
            let mut sum = 0.0f32;
            for &s in &frame_buf {
                sum += s;
            }
            out[out_base] = sum / src_ch as f32;
        } else if dst_ch == 2 && src_ch >= 6 {
            // ITU-R BS.775 stereo fold-down for 5.1/7.1/7.1.4 monitoring on stereo output.
            let c_fold = frame_buf[2] * std::f32::consts::FRAC_1_SQRT_2;
            let mut l = frame_buf[0] + c_fold + frame_buf[4] * std::f32::consts::FRAC_1_SQRT_2;
            let mut r = frame_buf[1] + c_fold + frame_buf[5] * std::f32::consts::FRAC_1_SQRT_2;
            if src_ch >= 8 {
                l += frame_buf[6] * std::f32::consts::FRAC_1_SQRT_2;
                r += frame_buf[7] * std::f32::consts::FRAC_1_SQRT_2;
            }
            for extra in (8..src_ch).step_by(2) {
                l += frame_buf[extra] * 0.5;
                if extra + 1 < src_ch {
                    r += frame_buf[extra + 1] * 0.5;
                }
            }
            out[out_base] = l.clamp(-1.0, 1.0);
            out[out_base + 1] = r.clamp(-1.0, 1.0);
        } else {
            for c in 0..dst_ch {
                out[out_base + c] = if c < src_ch {
                    frame_buf[c]
                } else {
                    0.0
                };
            }
        }
    }
    out
}

/// Synchronously play an interleaved f32 monitor mix buffer to the requested
/// OS audio monitoring output device.
///
/// When `max_duration_ms` is `Some(ms)` with `ms > 0`, at most `ms` milliseconds
/// of audio are auditioned synchronously so interactive CLI/RPC calls remain
/// bounded while still delivering real PCM frames to the hardware endpoint.
pub fn play_monitor_pcm(
    requested_device: Option<&str>,
    sample_rate: u32,
    channels: u16,
    interleaved_f32: &[f32],
    max_duration_ms: Option<u64>,
) -> Result<MonitorPlaybackReceipt, String> {
    if sample_rate == 0 || channels == 0 {
        return Err("Monitor playback requires positive sample_rate and channels".into());
    }
    let ch = channels as usize;
    let total_src_frames = interleaved_f32.len() / ch;
    if total_src_frames == 0 {
        return Err("Monitor playback requires non-empty audio frames".into());
    }
    let device = resolve_output_device(requested_device)?;
    let play_src_frames = match max_duration_ms {
        Some(ms) if ms > 0 => {
            let cap = ((sample_rate as u128 * ms as u128).div_ceil(1000)) as usize;
            total_src_frames.min(cap.max(1))
        }
        _ => total_src_frames,
    };
    let slice = &interleaved_f32[..play_src_frames * ch];

    #[cfg(windows)]
    {
        win_audio::play_buffer(&device, sample_rate, ch, slice, play_src_frames)
    }
    #[cfg(target_os = "linux")]
    {
        linux_audio::play_buffer(&device, sample_rate, ch, slice, play_src_frames)
    }
    #[cfg(not(any(windows, target_os = "linux")))]
    {
        Err("Hardware audio monitoring output is not implemented on this OS".into())
    }
}

/// Continuous non-blocking live audio monitoring stream for real-time capture
/// and studio desk auditioning.
pub struct MonitorOutputStream {
    device: AudioOutputDevice,
    stop: Arc<AtomicBool>,
    queue: Arc<Mutex<VecDeque<f32>>>,
    frames_written: Arc<AtomicU64>,
    underruns: Arc<AtomicU64>,
    worker: Option<JoinHandle<()>>,
}

impl MonitorOutputStream {
    /// Open a live audio monitoring stream on the resolved hardware output device.
    pub fn open(requested_device: Option<&str>) -> Result<Self, String> {
        let device = resolve_output_device(requested_device)?;
        let stop = Arc::new(AtomicBool::new(false));
        let queue = Arc::new(Mutex::new(VecDeque::<f32>::with_capacity(
            device.sample_rate as usize * device.channels.max(1) as usize / 2,
        )));
        let frames_written = Arc::new(AtomicU64::new(0));
        let underruns = Arc::new(AtomicU64::new(0));

        let dev_clone = device.clone();
        let stop_clone = Arc::clone(&stop);
        let queue_clone = Arc::clone(&queue);
        let written_clone = Arc::clone(&frames_written);
        let underrun_clone = Arc::clone(&underruns);

        let worker = thread::Builder::new()
            .name("audio-monitor-out".into())
            .spawn(move || {
                #[cfg(windows)]
                win_audio::run_live_stream(
                    &dev_clone,
                    &stop_clone,
                    &queue_clone,
                    &written_clone,
                    &underrun_clone,
                );
                #[cfg(target_os = "linux")]
                linux_audio::run_live_stream(
                    &dev_clone,
                    &stop_clone,
                    &queue_clone,
                    &written_clone,
                    &underrun_clone,
                );
                #[cfg(not(any(windows, target_os = "linux")))]
                {
                    let _ = (dev_clone, stop_clone, queue_clone, written_clone, underrun_clone);
                }
            })
            .map_err(|e| format!("Cannot start audio monitor output thread: {e}"))?;

        Ok(Self {
            device,
            stop,
            queue,
            frames_written,
            underruns,
            worker: Some(worker),
        })
    }

    /// Push interleaved f32 audio into the live monitor stream (bounded ring,
    /// never blocks the real-time producer).
    pub fn push_f32(&self, sample_rate: u32, channels: u16, samples: &[f32]) {
        if samples.is_empty() || sample_rate == 0 || channels == 0 || self.stop.load(Ordering::Relaxed) {
            return;
        }
        let dst_rate = self.device.sample_rate.max(1);
        let dst_ch = self.device.channels.max(1) as usize;
        let adapted = adapt_interleaved_f32(samples, sample_rate, channels as usize, dst_rate, dst_ch);
        let max_samples = (dst_rate as usize / 4).max(256) * dst_ch; // ~250 ms latency cap
        if let Ok(mut q) = self.queue.lock() {
            if adapted.len() >= max_samples {
                q.clear();
                q.extend(&adapted[adapted.len() - max_samples..]);
            } else {
                let overflow = (q.len() + adapted.len()).saturating_sub(max_samples);
                if overflow > 0 {
                    let drop_n = (overflow + dst_ch - 1) / dst_ch * dst_ch;
                    let actual = drop_n.min(q.len());
                    q.drain(..actual);
                }
                q.extend(adapted);
            }
        }
    }

    /// Push interleaved PCM16 audio into the live monitor stream.
    pub fn push_i16(&self, sample_rate: u32, channels: u16, samples: &[i16]) {
        if samples.is_empty() {
            return;
        }
        let floats: Vec<f32> = samples.iter().map(|&s| f32::from(s) / 32768.0).collect();
        self.push_f32(sample_rate, channels, &floats);
    }

    /// The bound hardware output device.
    pub fn device(&self) -> &AudioOutputDevice {
        &self.device
    }

    /// Current live telemetry snapshot for this monitoring stream.
    pub fn stats(&self) -> MonitorStreamStats {
        let ch = self.device.channels.max(1) as usize;
        let queued_frames = self
            .queue
            .lock()
            .map(|q| q.len() / ch)
            .unwrap_or(0);
        MonitorStreamStats {
            active: !self.stop.load(Ordering::Relaxed),
            backend: self.device.backend.clone(),
            device_id: self.device.id.clone(),
            device_name: self.device.name.clone(),
            sample_rate: self.device.sample_rate,
            channels: self.device.channels,
            frames_written: self.frames_written.load(Ordering::Relaxed),
            underruns: self.underruns.load(Ordering::Relaxed),
            queued_frames,
        }
    }

    /// Stop the monitoring stream cleanly and join its output thread.
    pub fn stop(&mut self) {
        self.stop.store(true, Ordering::Release);
        if let Some(worker) = self.worker.take() {
            let _ = worker.join();
        }
    }
}

impl Drop for MonitorOutputStream {
    fn drop(&mut self) {
        self.stop();
    }
}

// ============================================================================
// Windows WASAPI Render + WinMM backend
// ============================================================================

#[cfg(windows)]
mod win_audio {
    use super::*;
    use std::ffi::c_void;
    use std::ptr::null_mut;

    type P = *mut c_void;

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct Guid(u32, u16, u16, [u8; 8]);

    const fn guid(v: u128) -> Guid {
        let b = v.to_be_bytes();
        Guid(
            u32::from_be_bytes([b[0], b[1], b[2], b[3]]),
            u16::from_be_bytes([b[4], b[5]]),
            u16::from_be_bytes([b[6], b[7]]),
            [b[8], b[9], b[10], b[11], b[12], b[13], b[14], b[15]],
        )
    }

    const CLSID_MMDEVICE_ENUMERATOR: Guid = guid(0xbcde0395_e52f_467c_8e3d_c4579291692e);
    const IID_IMMDEVICE_ENUMERATOR: Guid = guid(0xa95664d2_9614_4f35_a746_de8db63617e6);
    const IID_IAUDIO_CLIENT: Guid = guid(0x1cb9ad4c_dbfa_4c32_b178_c2f568a703b2);
    const IID_IAUDIO_RENDER_CLIENT: Guid = guid(0xf294acfc_3146_4483_a7bf_addca7c260e2);
    const PKEY_DEVICE_FRIENDLY_NAME_FMTID: Guid = guid(0xa45c254e_df1c_4efd_8020_67d146a850e0);
    const PKEY_DEVICE_FRIENDLY_NAME_PID: u32 = 14;

    const E_RENDER: u32 = 0;
    const E_CONSOLE: u32 = 0;
    const DEVICE_STATE_ACTIVE: u32 = 0x0000_0001;
    const AUDCLNT_SHAREMODE_SHARED: u32 = 0;
    const CLSCTX_ALL: u32 = 23;
    const STGM_READ: u32 = 0;
    const VT_LPWSTR: u16 = 31;
    const COINIT_MULTITHREADED: u32 = 0x0;

    #[repr(C)]
    struct PropertyKey {
        fmtid: Guid,
        pid: u32,
    }

    #[repr(C)]
    struct PropVariant {
        vt: u16,
        reserved1: u16,
        reserved2: u16,
        reserved3: u16,
        ptr: *mut c_void,
        extra: usize,
    }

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

    #[link(name = "ole32")]
    #[allow(clashing_extern_declarations)]
    extern "system" {
        fn CoInitializeEx(reserved: P, coinit: u32) -> i32;
        fn CoUninitialize();
        fn CoCreateInstance(
            c: *const u8,
            u: isize,
            f: u32,
            i: *const u8,
            o: *mut isize,
        ) -> i32;
        fn CoTaskMemFree(p: *mut u16);
        fn PropVariantClear(pvar: *mut PropVariant) -> i32;
    }

    struct ComInit {
        should_uninit: bool,
    }

    impl ComInit {
        fn enter() -> Self {
            // SAFETY: CoInitializeEx initializes COM on the current thread.
            let hr = unsafe { CoInitializeEx(null_mut(), COINIT_MULTITHREADED) };
            // S_OK (0) or S_FALSE (1) require matching CoUninitialize; RPC_E_CHANGED_MODE does not.
            Self {
                should_uninit: hr == 0 || hr == 1,
            }
        }
    }

    impl Drop for ComInit {
        fn drop(&mut self) {
            if self.should_uninit {
                // SAFETY: Balanced with successful CoInitializeEx on this thread.
                unsafe { CoUninitialize() };
            }
        }
    }

    struct ComPtr(P);

    impl Default for ComPtr {
        fn default() -> Self {
            Self(null_mut())
        }
    }

    impl Drop for ComPtr {
        fn drop(&mut self) {
            if !self.0.is_null() {
                // SAFETY: `self.0` is an owned COM interface whose IUnknown::Release is vtable slot 2.
                unsafe {
                    let vtbl = *(self.0 as *mut *mut P);
                    let release: unsafe extern "system" fn(P) -> u32 =
                        std::mem::transmute(*vtbl.add(2));
                    release(self.0);
                }
            }
        }
    }

    unsafe fn vtable_slot(obj: P, slot: usize) -> P {
        let vtbl = *(obj as *mut *mut P);
        *vtbl.add(slot)
    }

    unsafe fn wide_to_string(ptr: *const u16) -> String {
        if ptr.is_null() {
            return String::new();
        }
        let mut len = 0usize;
        while *ptr.add(len) != 0 && len < 4096 {
            len += 1;
        }
        String::from_utf16_lossy(std::slice::from_raw_parts(ptr, len))
    }

    fn create_enumerator() -> Option<ComPtr> {
        let mut enumerator = ComPtr::default();
        // SAFETY: Valid GUID pointers and writable out pointer.
        let hr = unsafe {
            CoCreateInstance(
                (&CLSID_MMDEVICE_ENUMERATOR as *const Guid).cast(),
                0,
                CLSCTX_ALL,
                (&IID_IMMDEVICE_ENUMERATOR as *const Guid).cast(),
                (&mut enumerator.0 as *mut P).cast(),
            )
        };
        (hr >= 0 && !enumerator.0.is_null()).then_some(enumerator)
    }

    fn device_id(dev: &ComPtr) -> Option<String> {
        let mut raw_id: *mut u16 = null_mut();
        // SAFETY: IMMDevice::GetId is vtable slot 5.
        let hr = unsafe {
            let f: unsafe extern "system" fn(P, *mut *mut u16) -> i32 =
                std::mem::transmute(vtable_slot(dev.0, 5));
            f(dev.0, &mut raw_id)
        };
        if hr < 0 || raw_id.is_null() {
            return None;
        }
        // SAFETY: raw_id is a NUL-terminated CoTaskMemAlloc UTF-16 string.
        let text = unsafe {
            let s = wide_to_string(raw_id);
            CoTaskMemFree(raw_id.cast());
            s
        };
        (!text.is_empty()).then_some(text)
    }

    fn device_friendly_name(dev: &ComPtr) -> Option<String> {
        let mut store = ComPtr::default();
        // SAFETY: IMMDevice::OpenPropertyStore is vtable slot 4.
        let hr = unsafe {
            let f: unsafe extern "system" fn(P, u32, *mut P) -> i32 =
                std::mem::transmute(vtable_slot(dev.0, 4));
            f(dev.0, STGM_READ, &mut store.0)
        };
        if hr < 0 || store.0.is_null() {
            return None;
        }
        let key = PropertyKey {
            fmtid: PKEY_DEVICE_FRIENDLY_NAME_FMTID,
            pid: PKEY_DEVICE_FRIENDLY_NAME_PID,
        };
        let mut pv = PropVariant {
            vt: 0,
            reserved1: 0,
            reserved2: 0,
            reserved3: 0,
            ptr: null_mut(),
            extra: 0,
        };
        // SAFETY: IPropertyStore::GetValue is vtable slot 5.
        let ghr = unsafe {
            let f: unsafe extern "system" fn(P, *const PropertyKey, *mut PropVariant) -> i32 =
                std::mem::transmute(vtable_slot(store.0, 5));
            f(store.0, &key, &mut pv)
        };
        let name = if ghr >= 0 && pv.vt == VT_LPWSTR && !pv.ptr.is_null() {
            // SAFETY: VT_LPWSTR carries a NUL-terminated UTF-16 string pointer.
            Some(unsafe { wide_to_string(pv.ptr.cast()) })
        } else {
            None
        };
        // SAFETY: pv was initialized and filled by GetValue.
        unsafe { PropVariantClear(&mut pv) };
        name.filter(|s| !s.trim().is_empty())
    }

    fn device_mix_format(dev: &ComPtr) -> Option<(u16, u32)> {
        let mut client = ComPtr::default();
        // SAFETY: IMMDevice::Activate is vtable slot 3.
        let hr = unsafe {
            let f: unsafe extern "system" fn(P, *const Guid, u32, P, *mut P) -> i32 =
                std::mem::transmute(vtable_slot(dev.0, 3));
            f(dev.0, &IID_IAUDIO_CLIENT, CLSCTX_ALL, null_mut(), &mut client.0)
        };
        if hr < 0 || client.0.is_null() {
            return None;
        }
        let mut fmt_ptr: P = null_mut();
        // SAFETY: IAudioClient::GetMixFormat is vtable slot 8.
        let ghr = unsafe {
            let f: unsafe extern "system" fn(P, *mut P) -> i32 =
                std::mem::transmute(vtable_slot(client.0, 8));
            f(client.0, &mut fmt_ptr)
        };
        if ghr < 0 || fmt_ptr.is_null() {
            return None;
        }
        // SAFETY: fmt_ptr is a CoTaskMemAlloc'd WAVEFORMATEX.
        let out = unsafe {
            let w = &*(fmt_ptr as *const WaveFormatEx);
            let pair = (w.channels.max(1), w.samples_per_sec.max(1));
            CoTaskMemFree(fmt_ptr.cast());
            pair
        };
        Some(out)
    }

    pub fn enumerate_devices() -> Vec<AudioOutputDevice> {
        let _com = ComInit::enter();
        let Some(enumerator) = create_enumerator() else {
            return Vec::new();
        };
        let mut default_id = None;
        let mut def_dev = ComPtr::default();
        // SAFETY: IMMDeviceEnumerator::GetDefaultAudioEndpoint is vtable slot 4.
        let dhr = unsafe {
            let f: unsafe extern "system" fn(P, u32, u32, *mut P) -> i32 =
                std::mem::transmute(vtable_slot(enumerator.0, 4));
            f(enumerator.0, E_RENDER, E_CONSOLE, &mut def_dev.0)
        };
        if dhr >= 0 && !def_dev.0.is_null() {
            default_id = device_id(&def_dev);
        }

        let mut collection = ComPtr::default();
        // SAFETY: IMMDeviceEnumerator::EnumAudioEndpoints is vtable slot 3.
        let ehr = unsafe {
            let f: unsafe extern "system" fn(P, u32, u32, *mut P) -> i32 =
                std::mem::transmute(vtable_slot(enumerator.0, 3));
            f(enumerator.0, E_RENDER, DEVICE_STATE_ACTIVE, &mut collection.0)
        };
        if ehr < 0 || collection.0.is_null() {
            if let Some(id) = default_id {
                let name = device_friendly_name(&def_dev).unwrap_or_else(|| "Default Render Device".into());
                let (channels, sample_rate) = device_mix_format(&def_dev).unwrap_or((2, 48_000));
                return vec![AudioOutputDevice {
                    id,
                    name,
                    default: true,
                    channels,
                    sample_rate,
                    backend: "wasapi".into(),
                }];
            }
            return Vec::new();
        }

        let mut count = 0u32;
        // SAFETY: IMMDeviceCollection::GetCount is vtable slot 3.
        let chr = unsafe {
            let f: unsafe extern "system" fn(P, *mut u32) -> i32 =
                std::mem::transmute(vtable_slot(collection.0, 3));
            f(collection.0, &mut count)
        };
        if chr < 0 {
            return Vec::new();
        }
        let mut out = Vec::with_capacity(count as usize);
        for i in 0..count {
            let mut item = ComPtr::default();
            // SAFETY: IMMDeviceCollection::Item is vtable slot 4.
            let ihr = unsafe {
                let f: unsafe extern "system" fn(P, u32, *mut P) -> i32 =
                    std::mem::transmute(vtable_slot(collection.0, 4));
                f(collection.0, i, &mut item.0)
            };
            if ihr < 0 || item.0.is_null() {
                continue;
            }
            let Some(id) = device_id(&item) else {
                continue;
            };
            let name = device_friendly_name(&item).unwrap_or_else(|| format!("Audio Output {}", i + 1));
            let (channels, sample_rate) = device_mix_format(&item).unwrap_or((2, 48_000));
            let is_default = default_id.as_deref() == Some(id.as_str());
            out.push(AudioOutputDevice {
                id,
                name,
                default: is_default,
                channels,
                sample_rate,
                backend: "wasapi".into(),
            });
        }
        if !out.is_empty() && !out.iter().any(|d| d.default) {
            out[0].default = true;
        }
        out
    }

    struct WasapiRenderSession {
        client: ComPtr,
        render: ComPtr,
        buffer_frames: u32,
        channels: u16,
        sample_rate: u32,
        bits: u16,
        is_float: bool,
    }

    impl WasapiRenderSession {
        fn open(device: &AudioOutputDevice) -> Result<Self, String> {
            let enumerator = create_enumerator()
                .ok_or("WASAPI IMMDeviceEnumerator could not be created")?;
            let mut mm_dev = ComPtr::default();
            let wide_id: Vec<u16> = device.id.encode_utf16().chain([0]).collect();
            // SAFETY: IMMDeviceEnumerator::GetDevice is vtable slot 5.
            let hr = unsafe {
                let f: unsafe extern "system" fn(P, *const u16, *mut P) -> i32 =
                    std::mem::transmute(vtable_slot(enumerator.0, 5));
                f(enumerator.0, wide_id.as_ptr(), &mut mm_dev.0)
            };
            if hr < 0 || mm_dev.0.is_null() {
                // Fallback to default render endpoint if the selected ID matches default.
                if device.default {
                    // SAFETY: IMMDeviceEnumerator::GetDefaultAudioEndpoint is vtable slot 4.
                    let dhr = unsafe {
                        let f: unsafe extern "system" fn(P, u32, u32, *mut P) -> i32 =
                            std::mem::transmute(vtable_slot(enumerator.0, 4));
                        f(enumerator.0, E_RENDER, E_CONSOLE, &mut mm_dev.0)
                    };
                    if dhr < 0 || mm_dev.0.is_null() {
                        return Err(format!("WASAPI GetDefaultAudioEndpoint failed: 0x{:08x}", dhr as u32));
                    }
                } else {
                    return Err(format!("WASAPI GetDevice failed for {}: 0x{:08x}", device.name, hr as u32));
                }
            }
            let mut client = ComPtr::default();
            // SAFETY: IMMDevice::Activate is vtable slot 3.
            let ahr = unsafe {
                let f: unsafe extern "system" fn(P, *const Guid, u32, P, *mut P) -> i32 =
                    std::mem::transmute(vtable_slot(mm_dev.0, 3));
                f(mm_dev.0, &IID_IAUDIO_CLIENT, CLSCTX_ALL, null_mut(), &mut client.0)
            };
            if ahr < 0 || client.0.is_null() {
                return Err(format!("WASAPI Activate(IAudioClient) failed: 0x{:08x}", ahr as u32));
            }
            let mut fmt_ptr: P = null_mut();
            // SAFETY: IAudioClient::GetMixFormat is vtable slot 8.
            let fhr = unsafe {
                let f: unsafe extern "system" fn(P, *mut P) -> i32 =
                    std::mem::transmute(vtable_slot(client.0, 8));
                f(client.0, &mut fmt_ptr)
            };
            if fhr < 0 || fmt_ptr.is_null() {
                return Err(format!("WASAPI GetMixFormat failed: 0x{:08x}", fhr as u32));
            }
            // SAFETY: fmt_ptr is a valid CoTaskMemAlloc'd WAVEFORMATEX.
            let (channels, sample_rate, bits, is_float) = unsafe {
                let w = &*(fmt_ptr as *const WaveFormatEx);
                let is_f = w.format_tag == 3 || (w.format_tag == 0xFFFE && w.bits_per_sample == 32);
                (w.channels.max(1), w.samples_per_sec.max(1), w.bits_per_sample, is_f)
            };
            // Initialize shared mode with 100ms buffer (1_000_000 in 100ns units).
            // SAFETY: IAudioClient::Initialize is vtable slot 3.
            let ihr = unsafe {
                let f: unsafe extern "system" fn(P, u32, u32, i64, i64, P, P) -> i32 =
                    std::mem::transmute(vtable_slot(client.0, 3));
                f(
                    client.0,
                    AUDCLNT_SHAREMODE_SHARED,
                    0,
                    1_000_000,
                    0,
                    fmt_ptr,
                    null_mut(),
                )
            };
            // SAFETY: fmt_ptr was allocated by GetMixFormat.
            unsafe { CoTaskMemFree(fmt_ptr.cast()) };
            if ihr < 0 {
                return Err(format!("WASAPI Initialize failed: 0x{:08x}", ihr as u32));
            }
            let mut buffer_frames = 0u32;
            // SAFETY: IAudioClient::GetBufferSize is vtable slot 4.
            let bhr = unsafe {
                let f: unsafe extern "system" fn(P, *mut u32) -> i32 =
                    std::mem::transmute(vtable_slot(client.0, 4));
                f(client.0, &mut buffer_frames)
            };
            if bhr < 0 || buffer_frames == 0 {
                return Err(format!("WASAPI GetBufferSize failed: 0x{:08x}", bhr as u32));
            }
            let mut render = ComPtr::default();
            // SAFETY: IAudioClient::GetService is vtable slot 14.
            let shr = unsafe {
                let f: unsafe extern "system" fn(P, *const Guid, *mut P) -> i32 =
                    std::mem::transmute(vtable_slot(client.0, 14));
                f(client.0, &IID_IAUDIO_RENDER_CLIENT, &mut render.0)
            };
            if shr < 0 || render.0.is_null() {
                return Err(format!("WASAPI GetService(IAudioRenderClient) failed: 0x{:08x}", shr as u32));
            }
            Ok(Self {
                client,
                render,
                buffer_frames,
                channels,
                sample_rate,
                bits,
                is_float,
            })
        }

        fn start(&self) -> Result<(), String> {
            // SAFETY: IAudioClient::Start is vtable slot 10.
            let hr = unsafe {
                let f: unsafe extern "system" fn(P) -> i32 =
                    std::mem::transmute(vtable_slot(self.client.0, 10));
                f(self.client.0)
            };
            if hr < 0 {
                Err(format!("WASAPI Start failed: 0x{:08x}", hr as u32))
            } else {
                Ok(())
            }
        }

        fn stop(&self) {
            // SAFETY: IAudioClient::Stop is vtable slot 11.
            unsafe {
                let f: unsafe extern "system" fn(P) -> i32 =
                    std::mem::transmute(vtable_slot(self.client.0, 11));
                let _ = f(self.client.0);
            }
        }

        fn current_padding(&self) -> Result<u32, String> {
            let mut pad = 0u32;
            // SAFETY: IAudioClient::GetCurrentPadding is vtable slot 6.
            let hr = unsafe {
                let f: unsafe extern "system" fn(P, *mut u32) -> i32 =
                    std::mem::transmute(vtable_slot(self.client.0, 6));
                f(self.client.0, &mut pad)
            };
            if hr < 0 {
                Err(format!("WASAPI GetCurrentPadding failed: 0x{:08x}", hr as u32))
            } else {
                Ok(pad)
            }
        }

        fn write_frames(&self, interleaved_f32: &[f32], frames: u32) -> Result<(), String> {
            if frames == 0 {
                return Ok(());
            }
            let mut data_ptr: *mut u8 = null_mut();
            // SAFETY: IAudioRenderClient::GetBuffer is vtable slot 3.
            let ghr = unsafe {
                let f: unsafe extern "system" fn(P, u32, *mut *mut u8) -> i32 =
                    std::mem::transmute(vtable_slot(self.render.0, 3));
                f(self.render.0, frames, &mut data_ptr)
            };
            if ghr < 0 || data_ptr.is_null() {
                return Err(format!("WASAPI GetBuffer failed: 0x{:08x}", ghr as u32));
            }
            let count = frames as usize * self.channels as usize;
            if self.is_float && self.bits == 32 {
                // SAFETY: data_ptr holds `frames * channels` writable f32 samples.
                let dst = unsafe { std::slice::from_raw_parts_mut(data_ptr as *mut f32, count) };
                let avail = count.min(interleaved_f32.len());
                for i in 0..avail {
                    dst[i] = interleaved_f32[i].clamp(-1.0, 1.0);
                }
                for item in &mut dst[avail..] {
                    *item = 0.0;
                }
            } else if self.bits == 16 {
                // SAFETY: data_ptr holds `frames * channels` writable i16 samples.
                let dst = unsafe { std::slice::from_raw_parts_mut(data_ptr as *mut i16, count) };
                let avail = count.min(interleaved_f32.len());
                for i in 0..avail {
                    dst[i] = (interleaved_f32[i].clamp(-1.0, 1.0) * 32767.0).round() as i16;
                }
                for item in &mut dst[avail..] {
                    *item = 0;
                }
            } else {
                // SAFETY: fallback zero-fill for unsupported exotic endpoint bit depth.
                let bytes = frames as usize * self.channels as usize * (self.bits.max(8) as usize / 8);
                unsafe { std::ptr::write_bytes(data_ptr, 0, bytes) };
            }
            // SAFETY: IAudioRenderClient::ReleaseBuffer is vtable slot 4.
            let rhr = unsafe {
                let f: unsafe extern "system" fn(P, u32, u32) -> i32 =
                    std::mem::transmute(vtable_slot(self.render.0, 4));
                f(self.render.0, frames, 0)
            };
            if rhr < 0 {
                return Err(format!("WASAPI ReleaseBuffer failed: 0x{:08x}", rhr as u32));
            }
            Ok(())
        }
    }

    impl Drop for WasapiRenderSession {
        fn drop(&mut self) {
            self.stop();
        }
    }

    pub fn play_buffer(
        device: &AudioOutputDevice,
        src_rate: u32,
        src_ch: usize,
        src_samples: &[f32],
        source_frames: usize,
    ) -> Result<MonitorPlaybackReceipt, String> {
        let _com = ComInit::enter();
        let session = WasapiRenderSession::open(device)?;
        let adapted = adapt_interleaved_f32(
            src_samples,
            src_rate,
            src_ch,
            session.sample_rate,
            session.channels as usize,
        );
        let dst_ch = session.channels as usize;
        let total_dst_frames = adapted.len() / dst_ch;
        if total_dst_frames == 0 {
            return Err("Adapted monitor buffer is empty".into());
        }

        // Prime the initial buffer before starting so playback begins glitch-free.
        let initial = total_dst_frames.min(session.buffer_frames as usize);
        session.write_frames(&adapted[..initial * dst_ch], initial as u32)?;
        session.start()?;

        let mut cursor = initial;
        let start = Instant::now();
        let expected_ms = ((total_dst_frames as u64 * 1000) / session.sample_rate.max(1) as u64).max(1);
        let deadline = Duration::from_millis(expected_ms.saturating_add(1500));

        while cursor < total_dst_frames {
            if start.elapsed() > deadline {
                break;
            }
            let pad = session.current_padding().unwrap_or(session.buffer_frames);
            let avail = session.buffer_frames.saturating_sub(pad) as usize;
            if avail == 0 {
                thread::sleep(Duration::from_millis(4));
                continue;
            }
            let take = avail.min(total_dst_frames - cursor);
            session.write_frames(
                &adapted[cursor * dst_ch..(cursor + take) * dst_ch],
                take as u32,
            )?;
            cursor += take;
        }
        // Let the buffered frames drain cleanly to the DAC/endpoint.
        let mut drained = false;
        while start.elapsed() < deadline {
            match session.current_padding() {
                Ok(0) => {
                    drained = true;
                    break;
                }
                Ok(_) => thread::sleep(Duration::from_millis(4)),
                Err(_) => break,
            }
        }
        session.stop();

        let duration_ms = ((cursor as u64 * 1000) / session.sample_rate.max(1) as u64).max(1);
        let delivered = cursor == total_dst_frames && cursor > 0 && drained;
        let fallback_reason = if delivered {
            None
        } else if cursor < total_dst_frames {
            Some(format!(
                "WASAPI render timed out after writing {cursor} of {total_dst_frames} frames"
            ))
        } else {
            Some("WASAPI endpoint did not confirm full buffer drain before deadline".into())
        };
        Ok(MonitorPlaybackReceipt {
            backend: "wasapi".into(),
            device_id: device.id.clone(),
            device_name: device.name.clone(),
            sample_rate: session.sample_rate,
            channels: session.channels,
            source_frames,
            frames_written: cursor,
            duration_ms,
            delivered_to_hardware: delivered,
            fallback_reason,
        })
    }

    pub fn run_live_stream(
        device: &AudioOutputDevice,
        stop: &AtomicBool,
        queue: &Mutex<VecDeque<f32>>,
        frames_written: &AtomicU64,
        underruns: &AtomicU64,
    ) {
        let _com = ComInit::enter();
        let Ok(session) = WasapiRenderSession::open(device) else {
            return;
        };
        if session.start().is_err() {
            return;
        }
        let ch = session.channels as usize;
        let mut scratch = Vec::<f32>::new();
        while !stop.load(Ordering::Acquire) {
            let Ok(pad) = session.current_padding() else {
                break;
            };
            let avail = session.buffer_frames.saturating_sub(pad) as usize;
            if avail < (session.sample_rate as usize / 200).max(64) {
                thread::sleep(Duration::from_millis(4));
                continue;
            }
            let want_samples = avail * ch;
            scratch.clear();
            scratch.reserve(want_samples);
            let pulled = if let Ok(mut q) = queue.lock() {
                let take = want_samples.min(q.len() / ch * ch);
                for _ in 0..take {
                    if let Some(s) = q.pop_front() {
                        scratch.push(s);
                    }
                }
                take
            } else {
                0
            };
            if pulled == 0 {
                underruns.fetch_add(1, Ordering::Relaxed);
                thread::sleep(Duration::from_millis(5));
                continue;
            }
            let frames = (pulled / ch) as u32;
            if session.write_frames(&scratch, frames).is_ok() {
                frames_written.fetch_add(u64::from(frames), Ordering::Relaxed);
            } else {
                break;
            }
        }
        session.stop();
    }
}

// ============================================================================
// Linux Direct Kernel ALSA PCM Output (zero dlopen, zero external libraries)
// ============================================================================

/// Hardware PCM sample format negotiated directly with Linux ALSA kernel PCM.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum KernelPcmFormat {
    Float32Le,
    S32Le,
    S16Le,
}

impl KernelPcmFormat {
    /// Linux `<sound/asound.h>` `SNDRV_PCM_FORMAT_*` enum code.
    pub const fn alsa_format_id(self) -> u32 {
        match self {
            Self::S16Le => 2,
            Self::S32Le => 10,
            Self::Float32Le => 14,
        }
    }

    /// Bytes per single interleaved channel sample.
    pub const fn bytes_per_sample(self) -> usize {
        match self {
            Self::S16Le => 2,
            Self::S32Le | Self::Float32Le => 4,
        }
    }
}

/// Convert normalized interleaved `f32` audio samples (`[-1.0, 1.0]`) into raw
/// little-endian bytes for the negotiated kernel ALSA hardware format.
pub fn pack_kernel_pcm_samples(samples: &[f32], fmt: KernelPcmFormat) -> Vec<u8> {
    let mut out = Vec::with_capacity(samples.len() * fmt.bytes_per_sample());
    match fmt {
        KernelPcmFormat::Float32Le => {
            for &s in samples {
                let clamped = if s.is_finite() { s.clamp(-1.0, 1.0) } else { 0.0 };
                out.extend_from_slice(&clamped.to_le_bytes());
            }
        }
        KernelPcmFormat::S32Le => {
            for &s in samples {
                let clamped = if s.is_finite() { s.clamp(-1.0, 1.0) } else { 0.0 };
                let scaled = (f64::from(clamped) * 2_147_483_647.0).round() as i32;
                out.extend_from_slice(&scaled.to_le_bytes());
            }
        }
        KernelPcmFormat::S16Le => {
            for &s in samples {
                let clamped = if s.is_finite() { s.clamp(-1.0, 1.0) } else { 0.0 };
                let scaled = (clamped * 32_767.0).round() as i16;
                out.extend_from_slice(&scaled.to_le_bytes());
            }
        }
    }
    out
}

/// Parse `/proc/asound/pcm` text into playback-capable ALSA hardware endpoints.
///
/// Format of each line in `/proc/asound/pcm`:
/// `00-00: ALC897 Analog : ALC897 Analog : playback 1 : capture 1`
pub fn parse_proc_asound_pcm_playback(text: &str) -> Vec<(u32, u32, String)> {
    let mut out = Vec::new();
    for line in text.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let Some((prefix, rest)) = trimmed.split_once(':') else {
            continue;
        };
        let Some((card_s, dev_s)) = prefix.trim().split_once('-') else {
            continue;
        };
        let (Ok(card), Ok(dev)) = (card_s.trim().parse::<u32>(), dev_s.trim().parse::<u32>()) else {
            continue;
        };
        let segments: Vec<&str> = rest.split(':').map(str::trim).collect();
        let has_playback = segments
            .iter()
            .any(|seg| seg.to_ascii_lowercase().starts_with("playback "));
        if !has_playback {
            continue;
        }
        let label = segments
            .get(1)
            .filter(|s| !s.is_empty() && !s.to_ascii_lowercase().starts_with("playback "))
            .or_else(|| segments.first().filter(|s| !s.is_empty()))
            .copied()
            .unwrap_or("ALSA PCM");
        out.push((card, dev, label.to_owned()));
    }
    out
}

/// Resolve an ALSA endpoint identifier (`hw:C,D`, `plughw:C,D`, or
/// `/dev/snd/pcmC{C}D{D}p`) to its Linux kernel ALSA playback device path.
pub fn resolve_alsa_playback_node(device_id: &str) -> Result<String, String> {
    let trimmed = device_id.trim();
    if let Some(rest) = trimmed.strip_prefix("/dev/snd/pcmC") {
        if let Some((card_s, tail)) = rest.split_once('D') {
            if let Some(dev_s) = tail.strip_suffix('p') {
                if let (Ok(card), Ok(dev)) = (card_s.parse::<u32>(), dev_s.parse::<u32>()) {
                    return Ok(format!("/dev/snd/pcmC{card}D{dev}p"));
                }
            }
        }
        return Err(format!("Invalid ALSA playback device node {device_id:?}"));
    }
    let pair = trimmed
        .strip_prefix("hw:")
        .or_else(|| trimmed.strip_prefix("plughw:"))
        .ok_or_else(|| {
            format!(
                "Unsupported Linux audio output identifier {device_id:?} (expected hw:C,D, plughw:C,D, or /dev/snd/pcmC*D*p)"
            )
        })?;
    let (card_s, dev_s) = pair
        .split_once(',')
        .ok_or_else(|| format!("Invalid ALSA card,device pair in {device_id:?}"))?;
    let card = card_s
        .trim()
        .parse::<u32>()
        .map_err(|_| format!("Invalid ALSA card index in {device_id:?}"))?;
    let dev = dev_s
        .trim()
        .parse::<u32>()
        .map_err(|_| format!("Invalid ALSA device index in {device_id:?}"))?;
    Ok(format!("/dev/snd/pcmC{card}D{dev}p"))
}

#[cfg(target_os = "linux")]
mod linux_audio {
    use super::*;
    use std::ffi::{c_int, c_ulong, c_void};
    use std::fs::OpenOptions;
    use std::os::unix::io::AsRawFd;
    use std::path::Path;

    extern "C" {
        fn ioctl(fd: c_int, request: c_ulong, ...) -> c_int;
    }

    const IOC_NONE: c_ulong = 0;
    const IOC_WRITE: c_ulong = 1;
    const IOC_READ: c_ulong = 2;

    const fn ioc(dir: c_ulong, ty: u8, nr: u8, size: usize) -> c_ulong {
        (dir << 30) | ((size as c_ulong) << 16) | ((ty as c_ulong) << 8) | (nr as c_ulong)
    }

    const SNDRV_PCM_ACCESS_RW_INTERLEAVED: u32 = 3;
    const SNDRV_PCM_SUBFORMAT_STD: u32 = 0;

    // Interval indices inside `snd_pcm_hw_params.intervals` (offset from FIRST_INTERVAL=8).
    const IV_CHANNELS: usize = 2; // SNDRV_PCM_HW_PARAM_CHANNELS (10)
    const IV_RATE: usize = 3; // SNDRV_PCM_HW_PARAM_RATE (11)
    const IV_PERIOD_SIZE: usize = 5; // SNDRV_PCM_HW_PARAM_PERIOD_SIZE (13)
    const IV_PERIODS: usize = 7; // SNDRV_PCM_HW_PARAM_PERIODS (15)
    const IV_BUFFER_SIZE: usize = 9; // SNDRV_PCM_HW_PARAM_BUFFER_SIZE (17)

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct SndMask {
        bits: [u32; 8],
    }

    impl SndMask {
        const fn all() -> Self {
            Self {
                bits: [u32::MAX; 8],
            }
        }

        const fn single(bit: u32) -> Self {
            let mut bits = [0u32; 8];
            let idx = (bit / 32) as usize;
            if idx < 8 {
                bits[idx] = 1u32 << (bit % 32);
            }
            Self { bits }
        }
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct SndInterval {
        min: u32,
        max: u32,
        flags: u32,
    }

    impl SndInterval {
        const fn any() -> Self {
            Self {
                min: 0,
                max: u32::MAX,
                flags: 0,
            }
        }

        const fn exact(val: u32) -> Self {
            Self {
                min: val,
                max: val,
                flags: 0x04, // SNDRV_INTERVAL_INTEGER
            }
        }

        const fn range(min: u32, max: u32) -> Self {
            Self {
                min,
                max,
                flags: 0x04,
            }
        }
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct SndPcmHwParams {
        flags: u32,
        masks: [SndMask; 3],
        mres: [SndMask; 5],
        intervals: [SndInterval; 12],
        ires: [SndInterval; 9],
        rmask: u32,
        cmask: u32,
        info: u32,
        msbits: u32,
        rate_num: u32,
        rate_den: u32,
        fifo_size: usize,
        reserved: [u8; 64],
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct SndPcmSwParams {
        tstamp_mode: i32,
        period_step: u32,
        sleep_min: u32,
        avail_min: usize,
        xfer_align: usize,
        start_threshold: usize,
        stop_threshold: usize,
        silence_threshold: usize,
        silence_size: usize,
        boundary: usize,
        proto: u32,
        tstamp_type: u32,
        reserved: [u8; 56],
    }

    #[repr(C)]
    struct SndXferi {
        result: isize,
        buf: *mut c_void,
        frames: usize,
    }

    #[cfg(target_pointer_width = "64")]
    const _: () = {
        assert!(std::mem::size_of::<SndPcmHwParams>() == 608);
        assert!(std::mem::size_of::<SndPcmSwParams>() == 136);
        assert!(std::mem::size_of::<SndXferi>() == 24);
    };

    const SNDRV_PCM_IOCTL_HW_PARAMS: c_ulong = ioc(
        IOC_READ | IOC_WRITE,
        b'A',
        0x11,
        std::mem::size_of::<SndPcmHwParams>(),
    );
    const SNDRV_PCM_IOCTL_SW_PARAMS: c_ulong = ioc(
        IOC_READ | IOC_WRITE,
        b'A',
        0x13,
        std::mem::size_of::<SndPcmSwParams>(),
    );
    const SNDRV_PCM_IOCTL_PREPARE: c_ulong = ioc(IOC_NONE, b'A', 0x40, 0);
    const SNDRV_PCM_IOCTL_DROP: c_ulong = ioc(IOC_NONE, b'A', 0x43, 0);
    const SNDRV_PCM_IOCTL_DRAIN: c_ulong = ioc(IOC_NONE, b'A', 0x44, 0);
    const SNDRV_PCM_IOCTL_WRITEI_FRAMES: c_ulong = ioc(
        IOC_WRITE,
        b'A',
        0x50,
        std::mem::size_of::<SndXferi>(),
    );

    const EPIPE: i32 = 32;
    const ESTRPIPE: i32 = 86;

    impl SndPcmHwParams {
        fn new(format: KernelPcmFormat, channels: u32, rate: u32, period_frames: u32) -> Self {
            let mut hw = Self {
                flags: 0,
                masks: [
                    SndMask::single(SNDRV_PCM_ACCESS_RW_INTERLEAVED),
                    SndMask::single(format.alsa_format_id()),
                    SndMask::single(SNDRV_PCM_SUBFORMAT_STD),
                ],
                mres: [SndMask::all(); 5],
                intervals: [SndInterval::any(); 12],
                ires: [SndInterval::any(); 9],
                rmask: u32::MAX,
                cmask: 0,
                info: 0,
                msbits: 0,
                rate_num: 0,
                rate_den: 0,
                fifo_size: 0,
                reserved: [0u8; 64],
            };
            hw.intervals[IV_CHANNELS] = SndInterval::exact(channels);
            hw.intervals[IV_RATE] = SndInterval::exact(rate);
            hw.intervals[IV_PERIOD_SIZE] = SndInterval::range(period_frames.max(64), (period_frames * 4).max(256));
            hw.intervals[IV_PERIODS] = SndInterval::range(2, 8);
            hw.intervals[IV_BUFFER_SIZE] =
                SndInterval::range(period_frames.saturating_mul(2).max(128), period_frames.saturating_mul(16).max(2048));
            hw
        }
    }

    struct AlsaKernelPcm {
        file: std::fs::File,
        format: KernelPcmFormat,
        channels: u16,
        sample_rate: u32,
        period_frames: usize,
    }

    impl AlsaKernelPcm {
        fn open(device: &AudioOutputDevice, preferred_rate: u32, preferred_ch: usize) -> Result<Self, String> {
            let dev_path = resolve_alsa_playback_node(&device.id)?;
            let file = OpenOptions::new()
                .read(true)
                .write(true)
                .open(&dev_path)
                .map_err(|e| format!("Failed to open ALSA kernel PCM device {dev_path}: {e}"))?;
            let fd = file.as_raw_fd();

            let mut rate_candidates = Vec::with_capacity(4);
            for r in [preferred_rate, device.sample_rate, 48_000, 44_100] {
                if r > 0 && !rate_candidates.contains(&r) {
                    rate_candidates.push(r);
                }
            }
            let mut ch_candidates = Vec::with_capacity(3);
            for c in [preferred_ch as u32, u32::from(device.channels), 2, 1] {
                if c > 0 && !ch_candidates.contains(&c) {
                    ch_candidates.push(c);
                }
            }
            let formats = [
                KernelPcmFormat::Float32Le,
                KernelPcmFormat::S32Le,
                KernelPcmFormat::S16Le,
            ];

            let mut negotiated: Option<(KernelPcmFormat, SndPcmHwParams)> = None;
            let mut last_err = std::io::Error::from_raw_os_error(0);
            'outer: for &fmt in &formats {
                for &rate in &rate_candidates {
                    for &ch in &ch_candidates {
                        let period = (rate / 50).clamp(128, 2048);
                        let mut hw = SndPcmHwParams::new(fmt, ch, rate, period);
                        // SAFETY: `fd` is a valid open ALSA PCM char device and `hw` matches kernel UAPI layout.
                        let rc = unsafe { ioctl(fd, SNDRV_PCM_IOCTL_HW_PARAMS, &mut hw) };
                        if rc == 0 {
                            negotiated = Some((fmt, hw));
                            break 'outer;
                        }
                        last_err = std::io::Error::last_os_error();
                    }
                }
            }
            let (format, hw) = negotiated.ok_or_else(|| {
                format!("ALSA kernel PCM hardware negotiation failed on {dev_path}: {last_err}")
            })?;

            let channels = hw.intervals[IV_CHANNELS].min.clamp(1, u16::MAX as u32) as u16;
            let sample_rate = hw.intervals[IV_RATE].min.max(1);
            let period_frames = (hw.intervals[IV_PERIOD_SIZE].min as usize).max(64);
            let buffer_frames = (hw.intervals[IV_BUFFER_SIZE].min as usize).max(period_frames * 2);

            let mut sw = SndPcmSwParams {
                tstamp_mode: 0,
                period_step: 1,
                sleep_min: 0,
                avail_min: period_frames,
                xfer_align: 1,
                start_threshold: period_frames.min(buffer_frames),
                stop_threshold: buffer_frames,
                silence_threshold: 0,
                silence_size: 0,
                boundary: buffer_frames,
                proto: 0,
                tstamp_type: 0,
                reserved: [0u8; 56],
            };
            // SAFETY: `fd` is a configured ALSA PCM stream and `sw` matches kernel UAPI layout.
            if unsafe { ioctl(fd, SNDRV_PCM_IOCTL_SW_PARAMS, &mut sw) } < 0 {
                let err = std::io::Error::last_os_error();
                return Err(format!("ALSA kernel PCM SW_PARAMS failed on {dev_path}: {err}"));
            }
            // SAFETY: Prepares the configured ALSA PCM stream for playback frames.
            if unsafe { ioctl(fd, SNDRV_PCM_IOCTL_PREPARE) } < 0 {
                let err = std::io::Error::last_os_error();
                return Err(format!("ALSA kernel PCM PREPARE failed on {dev_path}: {err}"));
            }

            Ok(Self {
                file,
                format,
                channels,
                sample_rate,
                period_frames,
            })
        }

        fn write_interleaved_bytes(&self, bytes: &[u8], frames: usize) -> Result<usize, String> {
            let frame_bytes = usize::from(self.channels) * self.format.bytes_per_sample();
            if frames == 0 || frame_bytes == 0 {
                return Ok(0);
            }
            if bytes.len() < frames * frame_bytes {
                return Err("ALSA kernel PCM write buffer shorter than frame count".into());
            }
            let fd = self.file.as_raw_fd();
            let mut offset_frames = 0usize;
            while offset_frames < frames {
                let remaining = frames - offset_frames;
                let ptr = bytes[offset_frames * frame_bytes..].as_ptr() as *mut c_void;
                let mut xfer = SndXferi {
                    result: 0,
                    buf: ptr,
                    frames: remaining,
                };
                // SAFETY: `ptr` points to `remaining * frame_bytes` readable bytes for the kernel ioctl.
                let rc = unsafe { ioctl(fd, SNDRV_PCM_IOCTL_WRITEI_FRAMES, &mut xfer) };
                if rc == 0 {
                    if xfer.result <= 0 {
                        return Err("ALSA kernel PCM accepted zero frames during write".into());
                    }
                    offset_frames += xfer.result as usize;
                    continue;
                }
                let err = std::io::Error::last_os_error();
                let raw = err.raw_os_error().unwrap_or(0);
                if raw == EPIPE || raw == ESTRPIPE {
                    // Recover from underrun or suspend by re-preparing the kernel PCM stream.
                    // SAFETY: `fd` is a valid configured ALSA PCM stream.
                    if unsafe { ioctl(fd, SNDRV_PCM_IOCTL_PREPARE) } < 0 {
                        let prep_err = std::io::Error::last_os_error();
                        return Err(format!("ALSA kernel PCM XRUN recovery failed: {prep_err}"));
                    }
                    continue;
                }
                return Err(format!("ALSA kernel PCM write failed: {err}"));
            }
            Ok(offset_frames)
        }

        fn drain(&self) -> Result<(), String> {
            let fd = self.file.as_raw_fd();
            // SAFETY: `fd` is an active ALSA kernel PCM playback descriptor.
            if unsafe { ioctl(fd, SNDRV_PCM_IOCTL_DRAIN) } < 0 {
                let err = std::io::Error::last_os_error();
                return Err(format!("ALSA kernel PCM drain failed: {err}"));
            }
            Ok(())
        }

        fn drop_stream(&self) {
            let fd = self.file.as_raw_fd();
            // SAFETY: Stops playback immediately on stream shutdown.
            unsafe {
                let _ = ioctl(fd, SNDRV_PCM_IOCTL_DROP);
            }
        }
    }

    pub fn enumerate_devices() -> Vec<AudioOutputDevice> {
        let mut out = Vec::new();
        if let Ok(pcm_text) = std::fs::read_to_string("/proc/asound/pcm") {
            for (card, dev, label) in parse_proc_asound_pcm_playback(&pcm_text) {
                let node = format!("/dev/snd/pcmC{card}D{dev}p");
                if Path::new(&node).exists() {
                    out.push(AudioOutputDevice {
                        id: format!("hw:{card},{dev}"),
                        name: format!("ALSA {label} (hw:{card},{dev})"),
                        default: out.is_empty(),
                        channels: 2,
                        sample_rate: 48_000,
                        backend: "alsa".into(),
                    });
                }
            }
        }
        if out.is_empty() {
            if let Ok(cards_text) = std::fs::read_to_string("/proc/asound/cards") {
                for (idx, card) in crate::audio_linux::parse_proc_asound_cards(&cards_text)
                    .into_iter()
                    .enumerate()
                {
                    let node = format!("/dev/snd/pcmC{idx}D0p");
                    if Path::new(&node).exists() {
                        out.push(AudioOutputDevice {
                            id: format!("hw:{idx},0"),
                            name: format!("ALSA {card}"),
                            default: out.is_empty(),
                            channels: 2,
                            sample_rate: 48_000,
                            backend: "alsa".into(),
                        });
                    }
                }
            }
        }
        out
    }

    pub fn play_buffer(
        device: &AudioOutputDevice,
        src_rate: u32,
        src_ch: usize,
        src_samples: &[f32],
        source_frames: usize,
    ) -> Result<MonitorPlaybackReceipt, String> {
        let pcm = AlsaKernelPcm::open(device, src_rate, src_ch)?;
        let dst_rate = pcm.sample_rate;
        let dst_ch = usize::from(pcm.channels);
        let adapted = adapt_interleaved_f32(src_samples, src_rate, src_ch, dst_rate, dst_ch);
        let total_frames = adapted.len() / dst_ch;
        if total_frames == 0 {
            return Err("Adapted monitor buffer is empty".into());
        }
        let encoded = pack_kernel_pcm_samples(&adapted, pcm.format);
        let frames_written = pcm.write_interleaved_bytes(&encoded, total_frames)?;
        pcm.drain()?;
        let duration_ms = ((frames_written as u64 * 1000) / u64::from(dst_rate.max(1))).max(1);
        Ok(MonitorPlaybackReceipt {
            backend: "alsa".into(),
            device_id: device.id.clone(),
            device_name: device.name.clone(),
            sample_rate: dst_rate,
            channels: pcm.channels,
            source_frames,
            frames_written,
            duration_ms,
            delivered_to_hardware: frames_written == total_frames && frames_written > 0,
            fallback_reason: None,
        })
    }

    pub fn run_live_stream(
        device: &AudioOutputDevice,
        stop: &AtomicBool,
        queue: &Mutex<VecDeque<f32>>,
        frames_written: &AtomicU64,
        underruns: &AtomicU64,
    ) {
        let Ok(pcm) = AlsaKernelPcm::open(device, device.sample_rate, usize::from(device.channels)) else {
            return;
        };
        let dst_ch = usize::from(pcm.channels);
        let chunk_frames = pcm.period_frames.max(128);
        let chunk_samples = chunk_frames * dst_ch;
        let mut buf = Vec::<f32>::with_capacity(chunk_samples);
        while !stop.load(Ordering::Acquire) {
            buf.clear();
            let pulled = if let Ok(mut q) = queue.lock() {
                let take = chunk_samples.min(q.len() / dst_ch * dst_ch);
                for _ in 0..take {
                    if let Some(s) = q.pop_front() {
                        buf.push(s);
                    }
                }
                take
            } else {
                0
            };
            if pulled == 0 {
                underruns.fetch_add(1, Ordering::Relaxed);
                thread::sleep(Duration::from_millis(5));
                continue;
            }
            let frames = pulled / dst_ch;
            let encoded = pack_kernel_pcm_samples(&buf, pcm.format);
            match pcm.write_interleaved_bytes(&encoded, frames) {
                Ok(written) => {
                    frames_written.fetch_add(written as u64, Ordering::Relaxed);
                }
                Err(_) => break,
            }
        }
        pcm.drop_stream();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_proc_asound_pcm_playback_streams_only() {
        let sample = "\
00-00: ALC897 Analog : ALC897 Analog : playback 1 : capture 1
00-02: ALC897 Alt Analog : ALC897 Alt Analog : capture 1
01-03: HDMI 0 : HDMI 0 : playback 1
";
        let streams = parse_proc_asound_pcm_playback(sample);
        assert_eq!(
            streams,
            vec![
                (0, 0, "ALC897 Analog".to_owned()),
                (1, 3, "HDMI 0".to_owned()),
            ]
        );
    }

    #[test]
    fn maps_alsa_identifiers_to_kernel_playback_nodes() {
        assert_eq!(
            resolve_alsa_playback_node("hw:0,0").unwrap(),
            "/dev/snd/pcmC0D0p"
        );
        assert_eq!(
            resolve_alsa_playback_node("plughw:1,3").unwrap(),
            "/dev/snd/pcmC1D3p"
        );
        assert_eq!(
            resolve_alsa_playback_node("/dev/snd/pcmC2D4p").unwrap(),
            "/dev/snd/pcmC2D4p"
        );
        assert!(resolve_alsa_playback_node("@DEFAULT_SINK@").is_err());
        assert!(resolve_alsa_playback_node("/dev/snd/pcmC0D0c").is_err());
    }

    #[test]
    fn packs_kernel_pcm_formats_with_clamping() {
        let samples = [-1.5f32, 0.0, 0.5, 1.5, f32::NAN];
        let s16 = pack_kernel_pcm_samples(&samples, KernelPcmFormat::S16Le);
        assert_eq!(s16.len(), 10);
        assert_eq!(i16::from_le_bytes([s16[0], s16[1]]), -32_767);
        assert_eq!(i16::from_le_bytes([s16[2], s16[3]]), 0);
        assert_eq!(i16::from_le_bytes([s16[6], s16[7]]), 32_767);
        assert_eq!(i16::from_le_bytes([s16[8], s16[9]]), 0);

        let f32b = pack_kernel_pcm_samples(&samples, KernelPcmFormat::Float32Le);
        assert_eq!(f32b.len(), 20);
        assert_eq!(f32::from_le_bytes(f32b[0..4].try_into().unwrap()), -1.0);
        assert_eq!(f32::from_le_bytes(f32b[12..16].try_into().unwrap()), 1.0);
        assert_eq!(f32::from_le_bytes(f32b[16..20].try_into().unwrap()), 0.0);
    }

    #[test]
    fn adapt_resamples_and_folds_surround_to_stereo() {
        let mut src = Vec::new();
        for f in 0..480usize {
            let s = (2.0 * std::f32::consts::PI * 440.0 * f as f32 / 48_000.0).sin() * 0.25;
            src.extend_from_slice(&[s, s, s, 0.0, s * 0.5, s * 0.5]);
        }
        let stereo = adapt_interleaved_f32(&src, 48_000, 6, 44_100, 2);
        assert_eq!(stereo.len() % 2, 0);
        assert!(stereo.len() / 2 >= 440);
        assert!(stereo.iter().any(|&v| v.abs() > 0.1));
    }

    #[test]
    fn resolves_os_monitor_devices_and_delivers_quiet_audition() {
        let devices = enumerate_output_devices();
        assert!(
            resolve_output_device(Some("disabled")).is_err(),
            "disabled device must be refused"
        );
        assert!(
            resolve_output_device(Some("nonexistent-device-xyz-9999")).is_err(),
            "unknown device must be refused"
        );
        if !devices.is_empty() {
            // Very low-amplitude 30 ms audition tone so hardware delivery is verified quietly.
            let frames = 1440usize;
            let mut pcm = Vec::with_capacity(frames * 2);
            for i in 0..frames {
                let v = (2.0 * std::f32::consts::PI * 440.0 * i as f32 / 48_000.0).sin() * 0.0005;
                pcm.push(v);
                pcm.push(v);
            }
            let receipt = play_monitor_pcm(None, 48_000, 2, &pcm, Some(40)).expect("WASAPI/OS play");
            assert!(receipt.delivered_to_hardware, "{receipt:?}");
            assert!(receipt.frames_written > 0, "{receipt:?}");
            assert!(!receipt.device_name.is_empty(), "{receipt:?}");
        }
    }
}
