//! Native Linux live desktop loopback and microphone audio capture.
//!
//! Uses runtime `dlopen` (zero link-time dependencies and zero external
//! processes) across a two-tier Linux audio stack:
//!
//! 1. **PipeWire / PulseAudio (`libpulse-simple.so.0`)** — captures live
//!    48 kHz stereo PCM16 desktop loopback via `@DEFAULT_MONITOR@` and live
//!    microphone audio via `@DEFAULT_SOURCE@` (or default capture source),
//!    working transparently on modern PipeWire (`pipewire-pulse`) and
//!    PulseAudio desktops.
//! 2. **ALSA (`libasound.so.2`) fallback** — captures directly from native
//!    ALSA PCM capture devices (`default`, `pipewire`, `pulse`, `hw:Loopback,1,0`,
//!    `hw:0,0`) using non-blocking `snd_pcm_wait` + `snd_pcm_readi` with
//!    automatic XRUN recovery (`snd_pcm_recover`) and mono-to-stereo promotion.
//!
//! Captured samples flow through a bounded lock-free-style ring buffer
//! (`AudioRingBuffer`, capped at ~240 ms) so live studio/basic capture loops
//! pull audio with zero blocking and bounded latency.

use std::collections::VecDeque;

/// Maximum buffered audio in stereo 48 kHz i16 samples (~250 ms = 12,000 stereo frames = 24,000 samples).
pub const MAX_RING_SAMPLES: usize = 48_000 / 4 * 2;

/// Which Linux OS audio backend is actively delivering samples.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LinuxAudioBackend {
    /// PipeWire daemon detected (`pipewire-0` socket / `libpipewire-0.3.so.0`)
    /// accessed through its `pipewire-pulse` client library.
    PipeWirePulse,
    /// PulseAudio server via `libpulse-simple.so.0`.
    PulseAudio,
    /// Native ALSA PCM via `libasound.so.2`.
    Alsa,
}

impl LinuxAudioBackend {
    pub const fn label(self) -> &'static str {
        match self {
            Self::PipeWirePulse => "PipeWire",
            Self::PulseAudio => "PulseAudio",
            Self::Alsa => "ALSA",
        }
    }
}

/// Summary of the Linux host's live audio capabilities and discovered ALSA cards.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LinuxAudioProbe {
    pub pipewire_runtime: bool,
    pub pulse_simple_available: bool,
    pub alsa_available: bool,
    pub alsa_cards: Vec<String>,
}

/// Bounded PCM16 interleaved (`1..=8` channel) ring buffer shared between the Linux
/// audio capture worker thread and the real-time video/studio loop.
#[derive(Debug)]
pub struct AudioRingBuffer {
    samples: VecDeque<i16>,
    capacity: usize,
    channels: usize,
    dropped_samples: u64,
}

impl AudioRingBuffer {
    pub fn new(capacity: usize) -> Self {
        Self::new_channels(capacity, 2)
    }

    pub fn new_channels(capacity: usize, channels: usize) -> Self {
        let ch = channels.clamp(1, 8);
        let cap = (capacity.max(ch * 2) / ch) * ch;
        Self {
            samples: VecDeque::with_capacity(cap),
            capacity: cap,
            channels: ch,
            dropped_samples: 0,
        }
    }

    pub fn channels(&self) -> usize {
        self.channels
    }

    /// Append interleaved i16 samples aligned to `self.channels`, evicting oldest
    /// complete frames when the ring exceeds its latency cap.
    pub fn push_interleaved(&mut self, incoming: &[i16]) {
        let ch = self.channels;
        let aligned_len = (incoming.len() / ch) * ch;
        if aligned_len == 0 {
            return;
        }
        let slice = &incoming[..aligned_len];
        if slice.len() >= self.capacity {
            let skip = slice.len() - self.capacity;
            self.dropped_samples = self
                .dropped_samples
                .saturating_add(self.samples.len() as u64 + skip as u64);
            self.samples.clear();
            self.samples.extend(&slice[skip..]);
            return;
        }
        let overflow = (self.samples.len() + slice.len()).saturating_sub(self.capacity);
        if overflow > 0 {
            let drop_frames = overflow.div_ceil(ch);
            let actual = (drop_frames * ch).min(self.samples.len());
            self.samples.drain(..actual);
            self.dropped_samples = self.dropped_samples.saturating_add(actual as u64);
        }
        self.samples.extend(slice.iter().copied());
    }

    /// Append stereo-interleaved i16 samples, evicting the oldest stereo pairs
    /// if the ring exceeds its latency cap so live capture never builds lag.
    pub fn push_stereo(&mut self, incoming: &[i16]) {
        self.push_interleaved(incoming);
    }

    /// Append mono i16 samples, promoting each sample cleanly to both L & R channels.
    pub fn push_mono(&mut self, incoming: &[i16]) {
        if incoming.is_empty() {
            return;
        }
        if self.channels == 1 {
            self.push_interleaved(incoming);
            return;
        }
        let mut expanded = Vec::with_capacity(incoming.len() * self.channels);
        for &s in incoming {
            for _ in 0..self.channels {
                expanded.push(s);
            }
        }
        self.push_interleaved(&expanded);
    }

    /// Drain all currently buffered interleaved 48 kHz samples as little-endian PCM16 bytes.
    pub fn drain_le_bytes(&mut self) -> Vec<u8> {
        let ch = self.channels;
        let aligned_len = (self.samples.len() / ch) * ch;
        if aligned_len == 0 {
            return Vec::new();
        }
        let mut out = Vec::with_capacity(aligned_len * 2);
        for _ in 0..aligned_len {
            if let Some(s) = self.samples.pop_front() {
                out.extend_from_slice(&s.to_le_bytes());
            }
        }
        out
    }

    /// Number of stereo-interleaved samples currently queued.
    pub fn len(&self) -> usize {
        self.samples.len()
    }

    pub fn is_empty(&self) -> bool {
        self.samples.is_empty()
    }

    pub fn dropped_samples(&self) -> u64 {
        self.dropped_samples
    }
}

/// Convert raw little-endian S16LE bytes into i16 samples.
pub fn decode_s16le_bytes(bytes: &[u8], into: &mut Vec<i16>) {
    into.clear();
    into.reserve(bytes.len() / 2);
    for chunk in bytes.chunks_exact(2) {
        into.push(i16::from_le_bytes([chunk[0], chunk[1]]));
    }
}

/// Parse `/proc/asound/cards` text into human-readable card labels.
pub fn parse_proc_asound_cards(text: &str) -> Vec<String> {
    let mut cards = Vec::new();
    for line in text.lines() {
        let trimmed = line.trim_start();
        if trimmed
            .chars()
            .next()
            .is_some_and(|ch| ch.is_ascii_digit())
            && trimmed.contains('[')
            && trimmed.contains("]:")
        {
            if let Some((_, rest)) = trimmed.split_once("]:") {
                let desc = rest.trim();
                if !desc.is_empty() {
                    cards.push(desc.to_owned());
                }
            }
        }
    }
    cards
}

#[cfg(target_os = "linux")]
mod linux_impl {
    use super::*;
    use std::ffi::{c_char, c_void, CString};
    use std::ptr::{null, null_mut};
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::{Arc, Mutex};
    use std::thread::{self, JoinHandle};

    type P = *mut c_void;

    #[link(name = "dl")]
    extern "C" {
        fn dlopen(name: *const c_char, flags: i32) -> P;
        fn dlsym(lib: P, symbol: *const u8) -> P;
    }

    fn dl_open(name: &str) -> Option<P> {
        let c = CString::new(name).ok()?;
        // SAFETY: `c` is NUL-terminated; RTLD_LAZY (1) resolves symbols on call.
        let h = unsafe { dlopen(c.as_ptr(), 1) };
        (!h.is_null()).then_some(h)
    }

    fn dl_sym(handle: P, name: &str) -> Option<P> {
        let c = CString::new(name).ok()?;
        // SAFETY: `handle` came from `dlopen` and `c` is NUL-terminated.
        let s = unsafe { dlsym(handle, c.as_ptr().cast()) };
        (!s.is_null()).then_some(s)
    }

    /// Detect whether PipeWire's runtime socket or client library is present.
    pub fn pipewire_daemon_active() -> bool {
        if let Ok(runtime_dir) = std::env::var("XDG_RUNTIME_DIR") {
            let sock = std::path::Path::new(&runtime_dir).join("pipewire-0");
            if sock.exists() {
                return true;
            }
        }
        dl_open("libpipewire-0.3.so.0").is_some()
    }

    pub fn probe_linux_audio_stack() -> LinuxAudioProbe {
        let alsa_cards = std::fs::read_to_string("/proc/asound/cards")
            .map(|t| parse_proc_asound_cards(&t))
            .unwrap_or_default();
        LinuxAudioProbe {
            pipewire_runtime: pipewire_daemon_active(),
            pulse_simple_available: dl_open("libpulse-simple.so.0").is_some(),
            alsa_available: dl_open("libasound.so.2").is_some(),
            alsa_cards,
        }
    }

    // ---- PulseAudio / PipeWire-Pulse (`libpulse-simple.so.0`) ----

    const PA_STREAM_RECORD: i32 = 2;
    const PA_SAMPLE_S16LE: i32 = 3;

    #[repr(C)]
    struct PaSampleSpec {
        format: i32,
        rate: u32,
        channels: u8,
    }

    #[repr(C)]
    struct PaBufferAttr {
        maxlength: u32,
        tlength: u32,
        prebuf: u32,
        minreq: u32,
        fragsize: u32,
    }

    type PaSimpleNew = unsafe extern "C" fn(
        server: *const c_char,
        name: *const c_char,
        dir: i32,
        dev: *const c_char,
        stream_name: *const c_char,
        ss: *const PaSampleSpec,
        map: *const c_void,
        attr: *const PaBufferAttr,
        error: *mut i32,
    ) -> P;
    type PaSimpleRead = unsafe extern "C" fn(
        s: P,
        data: *mut c_void,
        bytes: usize,
        error: *mut i32,
    ) -> i32;
    type PaSimpleFree = unsafe extern "C" fn(s: P);

    struct PulseApi {
        new: PaSimpleNew,
        read: PaSimpleRead,
        free: PaSimpleFree,
    }

    fn load_pulse_simple() -> Option<PulseApi> {
        let lib = dl_open("libpulse-simple.so.0")?;
        let new = dl_sym(lib, "pa_simple_new")?;
        let read = dl_sym(lib, "pa_simple_read")?;
        let free = dl_sym(lib, "pa_simple_free")?;
        // SAFETY: symbols were loaded from `libpulse-simple.so.0` with exact C ABI signatures.
        Some(unsafe {
            PulseApi {
                new: std::mem::transmute::<P, PaSimpleNew>(new),
                read: std::mem::transmute::<P, PaSimpleRead>(read),
                free: std::mem::transmute::<P, PaSimpleFree>(free),
            }
        })
    }

    // ---- ALSA (`libasound.so.2`) ----

    const SND_PCM_STREAM_CAPTURE: i32 = 1;
    const SND_PCM_NONBLOCK: i32 = 0x0001;
    const SND_PCM_FORMAT_S16_LE: i32 = 2;
    const SND_PCM_ACCESS_RW_INTERLEAVED: i32 = 3;

    type SndPcmOpen = unsafe extern "C" fn(
        pcmp: *mut P,
        name: *const c_char,
        stream: i32,
        mode: i32,
    ) -> i32;
    type SndPcmSetParams = unsafe extern "C" fn(
        pcm: P,
        format: i32,
        access: i32,
        channels: u32,
        rate: u32,
        soft_resample: i32,
        latency: u32,
    ) -> i32;
    type SndPcmReadi = unsafe extern "C" fn(pcm: P, buffer: *mut c_void, size: usize) -> isize;
    type SndPcmRecover = unsafe extern "C" fn(pcm: P, err: i32, silent: i32) -> i32;
    type SndPcmWait = unsafe extern "C" fn(pcm: P, timeout_ms: i32) -> i32;
    type SndPcmClose = unsafe extern "C" fn(pcm: P) -> i32;

    struct AlsaApi {
        open: SndPcmOpen,
        set_params: SndPcmSetParams,
        readi: SndPcmReadi,
        recover: SndPcmRecover,
        wait: SndPcmWait,
        close: SndPcmClose,
    }

    fn load_alsa() -> Option<AlsaApi> {
        let lib = dl_open("libasound.so.2")?;
        let open = dl_sym(lib, "snd_pcm_open")?;
        let set_params = dl_sym(lib, "snd_pcm_set_params")?;
        let readi = dl_sym(lib, "snd_pcm_readi")?;
        let recover = dl_sym(lib, "snd_pcm_recover")?;
        let wait = dl_sym(lib, "snd_pcm_wait")?;
        let close = dl_sym(lib, "snd_pcm_close")?;
        // SAFETY: symbols were loaded from `libasound.so.2` with exact ALSA C ABI signatures.
        Some(unsafe {
            AlsaApi {
                open: std::mem::transmute::<P, SndPcmOpen>(open),
                set_params: std::mem::transmute::<P, SndPcmSetParams>(set_params),
                readi: std::mem::transmute::<P, SndPcmReadi>(readi),
                recover: std::mem::transmute::<P, SndPcmRecover>(recover),
                wait: std::mem::transmute::<P, SndPcmWait>(wait),
                close: std::mem::transmute::<P, SndPcmClose>(close),
            }
        })
    }

    struct SendPtr(P);
    // SAFETY: exclusive ownership of an opened `pa_simple*` or `snd_pcm_t*` handle
    // transferred once from the opening thread to its dedicated capture worker thread.
    unsafe impl Send for SendPtr {}

    /// Live non-blocking 48 kHz multichannel (`1..=8` ch) PCM16 Linux audio capture handle
    /// (PipeWire/PulseAudio with automatic ALSA fallback).
    pub struct LinuxAudioCapture {
        ring: Arc<Mutex<AudioRingBuffer>>,
        stop: Arc<AtomicBool>,
        worker: Option<JoinHandle<()>>,
        backend: LinuxAudioBackend,
        device_label: String,
        channels: u16,
        sample_rate: u32,
    }

    fn channel_attempt_order(requested: u8) -> Vec<u8> {
        let mut out = Vec::with_capacity(4);
        let req = requested.clamp(1, 8);
        out.push(req);
        for c in [6u8, 2u8, 1u8] {
            if c <= req && !out.contains(&c) {
                out.push(c);
            }
        }
        if !out.contains(&2) {
            out.push(2);
        }
        if !out.contains(&1) {
            out.push(1);
        }
        out
    }

    /// True when the name addresses an ALSA PCM device rather than a
    /// PipeWire/PulseAudio source name.
    pub fn is_alsa_device_name(name: &str) -> bool {
        let name = name.trim();
        if name.is_empty() {
            return false;
        }
        if let Some(rest) = name.strip_prefix("plughw:") {
            return !rest.is_empty();
        }
        if let Some(rest) = name.strip_prefix("hw:") {
            return !rest.is_empty();
        }
        matches!(name, "default" | "pipewire" | "pulse")
    }

    impl LinuxAudioCapture {
        /// Open system desktop loopback capture (Track 1) on Linux with stereo default.
        pub fn open_loopback() -> Option<Self> {
            Self::open_loopback_channels(2)
        }

        /// Open system desktop loopback capture requesting `1..=8` native channels
        /// (PipeWire/PulseAudio `@DEFAULT_MONITOR@` first, then ALSA loopback).
        pub fn open_loopback_channels(requested_channels: u8) -> Option<Self> {
            let order = channel_attempt_order(requested_channels);
            if let Some(cap) =
                Self::open_pulse("Desktop Loopback", &[Some("@DEFAULT_MONITOR@")], &order, 48_000)
            {
                return Some(cap);
            }
            Self::open_alsa(&["hw:Loopback,1,0", "plughw:Loopback,1,0"], &order, 48_000)
        }

        /// Open live microphone capture (Track 2) on Linux with stereo default.
        pub fn open_microphone() -> Option<Self> {
            Self::open_microphone_channels(2)
        }

        /// Open live microphone / multichannel audio interface capture requesting `1..=8` channels.
        pub fn open_microphone_channels(requested_channels: u8) -> Option<Self> {
            let order = channel_attempt_order(requested_channels);
            if let Some(cap) =
                Self::open_pulse("Microphone", &[Some("@DEFAULT_SOURCE@"), None], &order, 48_000)
            {
                return Some(cap);
            }
            Self::open_alsa(&["default", "pipewire", "pulse", "plughw:0,0"], &order, 48_000)
        }

        /// A named microphone is an explicit choice. Never substitute the
        /// default device if the requested source is absent or invalid.
        pub fn open_named_microphone(name: &str) -> Option<Self> {
            Self::open_named_microphone_channels(name, 2)
        }

        /// Open a named microphone / capture source requesting `1..=8` channels
        /// without falling back to the default source.
        pub fn open_named_microphone_channels(name: &str, requested_channels: u8) -> Option<Self> {
            let order = channel_attempt_order(requested_channels);
            Self::open_pulse("Microphone", &[Some(name)], &order, 48_000)
        }

        /// Open one named capture device at an explicit sample rate and channel count.
        ///
        /// The device name selects the runtime: an ALSA PCM name (`hw:1,0`,
        /// `plughw:1,0`, `default`, `pipewire`, `pulse`) opens through ALSA, and
        /// any other name opens as a PipeWire/PulseAudio source. The requested
        /// rate and channel count are honoured by the runtime when it can; the
        /// caller reads back the format the device actually delivered.
        pub fn open_capture_device(device: &str, sample_rate: u32, channels: u8) -> Option<Self> {
            let name = device.trim();
            if name.is_empty() || name.contains('\0') {
                return None;
            }
            let order = channel_attempt_order(channels);
            let rate = if sample_rate == 0 { 48_000 } else { sample_rate };
            if is_alsa_device_name(name) {
                let alsa_name = name.to_owned();
                // A raw hardware device also gets the plugin variant, which
                // converts the hardware's own format to the requested one.
                let plughw = if let Some(rest) = alsa_name.strip_prefix("hw:") {
                    format!("plughw:{rest}")
                } else {
                    String::new()
                };
                if plughw.is_empty() {
                    return Self::open_alsa(&[&alsa_name], &order, rate);
                }
                return Self::open_alsa(&[&alsa_name, &plughw], &order, rate);
            }
            Self::open_pulse("Audio Input", &[Some(name)], &order, rate)
        }

        fn open_pulse(
            stream_label: &str,
            devices: &[Option<&str>],
            channel_order: &[u8],
            sample_rate: u32,
        ) -> Option<Self> {
            let api = load_pulse_simple()?;
            let app_name = CString::new("Audio Capture").ok()?;
            let stream_name = CString::new(stream_label).ok()?;
            for &dev_opt in devices {
                let dev_c = dev_opt.and_then(|d| CString::new(d).ok());
                let dev_ptr = dev_c.as_ref().map_or(null(), |c| c.as_ptr());
                for &ch in channel_order {
                    let ss = PaSampleSpec {
                        format: PA_SAMPLE_S16LE,
                        rate: sample_rate,
                        channels: ch,
                    };
                    let frame_bytes = (ch as usize) * 2;
                    let chunk_bytes = 960 * frame_bytes;
                    let attr = PaBufferAttr {
                        maxlength: u32::MAX,
                        tlength: u32::MAX,
                        prebuf: u32::MAX,
                        minreq: u32::MAX,
                        fragsize: chunk_bytes as u32,
                    };
                    let mut err = 0i32;
                    // SAFETY: all pointers are live NUL-terminated C strings or valid repr(C) structs.
                    let handle = unsafe {
                        (api.new)(
                            null(),
                            app_name.as_ptr(),
                            PA_STREAM_RECORD,
                            dev_ptr,
                            stream_name.as_ptr(),
                            &ss,
                            null(),
                            &attr,
                            &mut err,
                        )
                    };
                    if handle.is_null() {
                        continue;
                    }
                    let backend = if pipewire_daemon_active() {
                        LinuxAudioBackend::PipeWirePulse
                    } else {
                        LinuxAudioBackend::PulseAudio
                    };
                    let ring = Arc::new(Mutex::new(AudioRingBuffer::new_channels(
                        (sample_rate as usize / 4) * usize::from(ch),
                        usize::from(ch),
                    )));
                    let stop = Arc::new(AtomicBool::new(false));
                    let ring_c = ring.clone();
                    let stop_c = stop.clone();
                    let owned = SendPtr(handle);
                    let worker = thread::spawn(move || {
                        let h = owned;
                        let mut raw = vec![0u8; chunk_bytes];
                        let mut pcm = Vec::with_capacity(960 * usize::from(ch));
                        while !stop_c.load(Ordering::Relaxed) {
                            let mut read_err = 0i32;
                            // SAFETY: `h.0` is a live `pa_simple*` owned exclusively by this thread.
                            let rc = unsafe {
                                (api.read)(h.0, raw.as_mut_ptr().cast(), raw.len(), &mut read_err)
                            };
                            if rc < 0 {
                                break;
                            }
                            decode_s16le_bytes(&raw, &mut pcm);
                            if let Ok(mut guard) = ring_c.lock() {
                                guard.push_interleaved(&pcm);
                            }
                        }
                        // SAFETY: `h.0` is freed once on worker exit after the read loop ends.
                        unsafe { (api.free)(h.0) };
                    });
                    return Some(Self {
                        ring,
                        stop,
                        worker: Some(worker),
                        backend,
                        device_label: dev_opt.unwrap_or("default").to_owned(),
                        channels: u16::from(ch),
                        sample_rate,
                    });
                }
            }
            None
        }

        fn open_alsa(devices: &[&str], channel_order: &[u8], sample_rate: u32) -> Option<Self> {
            let api = load_alsa()?;
            for &dev in devices {
                let Ok(dev_c) = CString::new(dev) else {
                    continue;
                };
                for &ch in channel_order {
                    let channels = u32::from(ch);
                    let mut handle: P = null_mut();
                    // SAFETY: `handle` is a valid out pointer and `dev_c` is NUL-terminated.
                    let rc = unsafe {
                        (api.open)(
                            &mut handle,
                            dev_c.as_ptr(),
                            SND_PCM_STREAM_CAPTURE,
                            SND_PCM_NONBLOCK,
                        )
                    };
                    if rc < 0 || handle.is_null() {
                        continue;
                    }
                    // SAFETY: `handle` is an open ALSA PCM stream; soft_resample=1, latency=20ms.
                    let prc = unsafe {
                        (api.set_params)(
                            handle,
                            SND_PCM_FORMAT_S16_LE,
                            SND_PCM_ACCESS_RW_INTERLEAVED,
                            channels,
                            sample_rate,
                            1,
                            20_000,
                        )
                    };
                    if prc < 0 {
                        // SAFETY: close failed handle before trying next channel count/device.
                        unsafe { (api.close)(handle) };
                        continue;
                    }
                    let ring = Arc::new(Mutex::new(AudioRingBuffer::new_channels(
                        (sample_rate as usize / 4) * usize::from(ch),
                        usize::from(ch),
                    )));
                    let stop = Arc::new(AtomicBool::new(false));
                    let ring_c = ring.clone();
                    let stop_c = stop.clone();
                    let owned = SendPtr(handle);
                    let worker = thread::spawn(move || {
                        let h = owned;
                        let frames_per_read = 960usize;
                        let mut buf = vec![0i16; frames_per_read * channels as usize];
                        while !stop_c.load(Ordering::Relaxed) {
                            // SAFETY: `h.0` is a live `snd_pcm_t*` owned exclusively by this thread.
                            let ready = unsafe { (api.wait)(h.0, 25) };
                            if ready == 0 {
                                continue;
                            }
                            if ready < 0 {
                                // SAFETY: attempt XRUN/suspend recovery before continuing.
                                let rec = unsafe { (api.recover)(h.0, ready, 1) };
                                if rec < 0 {
                                    break;
                                }
                                continue;
                            }
                            // SAFETY: `buf` holds `frames_per_read` frames of `channels` S16_LE samples.
                            let got = unsafe {
                                (api.readi)(h.0, buf.as_mut_ptr().cast(), frames_per_read)
                            };
                            if got > 0 {
                                let sample_count = (got as usize) * channels as usize;
                                if let Ok(mut guard) = ring_c.lock() {
                                    guard.push_interleaved(&buf[..sample_count]);
                                }
                            } else if got < 0 {
                                let err = got as i32;
                                // -EAGAIN (-11): wait for next poll cycle.
                                if err == -11 {
                                    continue;
                                }
                                // SAFETY: recover from ALSA buffer overrun/suspend.
                                let rec = unsafe { (api.recover)(h.0, err, 1) };
                                if rec < 0 {
                                    break;
                                }
                            }
                        }
                        // SAFETY: `h.0` is closed once on worker exit.
                        unsafe { (api.close)(h.0) };
                    });
                    return Some(Self {
                        ring,
                        stop,
                        worker: Some(worker),
                        backend: LinuxAudioBackend::Alsa,
                        device_label: dev.to_owned(),
                        channels: u16::from(ch),
                        sample_rate,
                    });
                }
            }
            None
        }

        /// Active Linux audio backend (`PipeWire`, `PulseAudio`, or `ALSA`).
        pub fn backend(&self) -> LinuxAudioBackend {
            self.backend
        }

        /// Active device name opened on the host.
        pub fn device_label(&self) -> &str {
            &self.device_label
        }

        /// Native channel count captured from the Linux audio backend (`1..=8`).
        pub fn channels(&self) -> u16 {
            self.channels
        }

        /// Native capture rate in Hz the backend was opened at.
        pub fn sample_rate(&self) -> u32 {
            self.sample_rate
        }

        /// Drain every captured multichannel PCM16 byte since the last call at the
        /// backend's native rate. Returns `(channels, pcm_le_bytes)`.
        pub fn read_multichannel_pcm(&self) -> (u16, Vec<u8>) {
            let bytes = self
                .ring
                .lock()
                .map(|mut guard| guard.drain_le_bytes())
                .unwrap_or_default();
            (self.channels, bytes)
        }

        /// Drain all captured 48 kHz multichannel PCM16 bytes since the last call.
        pub fn read_multichannel_48k_pcm(&self) -> (u16, Vec<u8>) {
            self.read_multichannel_pcm()
        }

        /// Drain all captured 48 kHz stereo PCM16 bytes since the last call
        /// without blocking the video capture thread.
        pub fn read_stereo_48k_pcm(&self) -> Vec<u8> {
            let bytes = self
                .ring
                .lock()
                .map(|mut guard| guard.drain_le_bytes())
                .unwrap_or_default();
            let ch = usize::from(self.channels.max(1));
            if ch == 2 || bytes.is_empty() {
                return bytes;
            }
            let mut decoded = Vec::new();
            decode_s16le_bytes(&bytes, &mut decoded);
            let mut out = Vec::with_capacity((decoded.len() / ch) * 4);
            for frame in decoded.chunks_exact(ch) {
                let l = frame[0];
                let r = frame[1.min(ch - 1)];
                out.extend_from_slice(&l.to_le_bytes());
                out.extend_from_slice(&r.to_le_bytes());
            }
            out
        }
    }

    impl Drop for LinuxAudioCapture {
        fn drop(&mut self) {
            self.stop.store(true, Ordering::SeqCst);
            // Join boundedly on ALSA (wakes <= 25ms) or let Pulse worker exit cleanly
            // right after its current 20ms read finishes without ever deadlocking shutdown.
            if self.backend == LinuxAudioBackend::Alsa {
                if let Some(worker) = self.worker.take() {
                    let _ = worker.join();
                }
            }
        }
    }
}

#[cfg(target_os = "linux")]
pub use linux_impl::{
    is_alsa_device_name, pipewire_daemon_active, probe_linux_audio_stack, LinuxAudioCapture,
};

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ring_buffer_preserves_stereo_alignment_and_bounds_latency() {
        let mut ring = AudioRingBuffer::new(8);
        ring.push_stereo(&[10, -10, 20, -20, 30, -30]);
        assert_eq!(ring.len(), 6);
        assert_eq!(ring.dropped_samples(), 0);
        // Pushing 6 more samples overflows cap=8 by 4 samples (2 oldest stereo pairs).
        ring.push_stereo(&[40, -40, 50, -50, 60, -60]);
        assert_eq!(ring.len(), 8);
        assert_eq!(ring.dropped_samples(), 4);
        let bytes = ring.drain_le_bytes();
        assert_eq!(bytes.len(), 16);
        let mut decoded = Vec::new();
        decode_s16le_bytes(&bytes, &mut decoded);
        assert_eq!(decoded, vec![30, -30, 40, -40, 50, -50, 60, -60]);
        assert!(ring.is_empty());
    }

    #[test]
    fn ring_buffer_promotes_mono_to_stereo_and_drops_oversized_prefix() {
        let mut ring = AudioRingBuffer::new(6);
        ring.push_mono(&[100, 200, 300, 400]);
        assert_eq!(ring.len(), 6);
        assert_eq!(ring.dropped_samples(), 2);
        let bytes = ring.drain_le_bytes();
        let mut decoded = Vec::new();
        decode_s16le_bytes(&bytes, &mut decoded);
        assert_eq!(decoded, vec![200, 200, 300, 300, 400, 400]);
    }

    #[test]
    fn proc_asound_cards_parser_extracts_linux_hardware_labels() {
        let sample = "\
 0 [PCH            ]: HDA-Intel - HDA Intel PCH
                      HDA Intel PCH at 0xdf220000 irq 142
 1 [NVidia         ]: HDA-Intel - HDA NVidia
                      HDA NVidia at 0xdf080000 irq 17
 2 [Loopback       ]: Loopback - Loopback
                      Loopback 1
";
        let cards = parse_proc_asound_cards(sample);
        assert_eq!(
            cards,
            vec![
                "HDA-Intel - HDA Intel PCH",
                "HDA-Intel - HDA NVidia",
                "Loopback - Loopback",
            ]
        );
    }

    #[test]
    fn ring_buffer_preserves_eight_channel_frame_alignment() {
        let mut ring = AudioRingBuffer::new_channels(16, 8);
        assert_eq!(ring.channels(), 8);
        let f1 = [10, 20, 30, 40, 50, 60, 70, 80];
        let f2 = [-10, -20, -30, -40, -50, -60, -70, -80];
        let f3 = [100, 200, 300, 400, 500, 600, 700, 800];
        ring.push_interleaved(&f1);
        ring.push_interleaved(&f2);
        ring.push_interleaved(&f3); // drops f1 on 8-sample boundary
        assert_eq!(ring.len(), 16);
        assert_eq!(ring.dropped_samples(), 8);
        let bytes = ring.drain_le_bytes();
        let mut out = Vec::new();
        decode_s16le_bytes(&bytes, &mut out);
        assert_eq!(&out[..8], &f2);
        assert_eq!(&out[8..], &f3);
    }
}
