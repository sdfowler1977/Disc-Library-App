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

/// Active Linux audio application candidate discovered for per-application capture.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LinuxAudioAppInfo {
    pub pid: u32,
    pub name: String,
    pub stream_device: String,
}

/// Bounded PCM16 interleaved-stereo ring buffer shared between the Linux
/// audio capture worker thread and the real-time video/studio loop.
#[derive(Debug)]
pub struct AudioRingBuffer {
    samples: VecDeque<i16>,
    capacity: usize,
    dropped_samples: u64,
}

impl AudioRingBuffer {
    pub fn new(capacity: usize) -> Self {
        let cap = capacity.max(4) & !1;
        Self {
            samples: VecDeque::with_capacity(cap),
            capacity: cap,
            dropped_samples: 0,
        }
    }

    /// Append stereo-interleaved i16 samples, evicting the oldest stereo pairs
    /// if the ring exceeds its latency cap so live capture never builds lag.
    pub fn push_stereo(&mut self, incoming: &[i16]) {
        let even_len = incoming.len() & !1;
        if even_len == 0 {
            return;
        }
        let slice = &incoming[..even_len];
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
            let drop_count = (overflow + 1) & !1;
            let actual = drop_count.min(self.samples.len());
            self.samples.drain(..actual);
            self.dropped_samples = self.dropped_samples.saturating_add(actual as u64);
        }
        self.samples.extend(slice.iter().copied());
    }

    /// Append mono i16 samples, promoting each sample cleanly to both L & R channels.
    pub fn push_mono(&mut self, incoming: &[i16]) {
        if incoming.is_empty() {
            return;
        }
        let mut stereo = Vec::with_capacity(incoming.len() * 2);
        for &s in incoming {
            stereo.push(s);
            stereo.push(s);
        }
        self.push_stereo(&stereo);
    }

    /// Drain all currently buffered stereo 48 kHz samples as little-endian PCM16 bytes.
    pub fn drain_le_bytes(&mut self) -> Vec<u8> {
        let even_len = self.samples.len() & !1;
        if even_len == 0 {
            return Vec::new();
        }
        let mut out = Vec::with_capacity(even_len * 2);
        for _ in 0..even_len {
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

/// Build candidate PipeWire/PulseAudio per-application monitor device names for
/// a specific process ID and/or application name.
///
/// Strictly excludes desktop-wide monitors (`@DEFAULT_MONITOR@`, `@DEFAULT_SOURCE@`,
/// `default`) so a per-application track can never silently publish the desktop mix
/// under an application's label.
pub fn application_capture_device_candidates(pid: u32, app_name: &str) -> Vec<String> {
    let mut out = Vec::new();
    if pid > 0 {
        out.push(format!("app.{pid}.monitor"));
        out.push(format!("application.process.id={pid}"));
        out.push(format!("pipewire.node.target.pid={pid}"));
    }
    let trimmed = app_name.trim();
    if !trimmed.is_empty() {
        let slug: String = trimmed
            .chars()
            .map(|c| {
                if c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.') {
                    c.to_ascii_lowercase()
                } else {
                    '_'
                }
            })
            .collect();
        if !slug.is_empty() {
            out.push(format!("app.{slug}.monitor"));
        }
        out.push(format!("application.name={trimmed}"));
    }
    out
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

    /// Live non-blocking 48 kHz stereo PCM16 Linux audio capture handle
    /// (PipeWire/PulseAudio with automatic ALSA fallback).
    pub struct LinuxAudioCapture {
        ring: Arc<Mutex<AudioRingBuffer>>,
        stop: Arc<AtomicBool>,
        worker: Option<JoinHandle<()>>,
        backend: LinuxAudioBackend,
        device_label: String,
    }

    impl LinuxAudioCapture {
        /// Open system desktop loopback capture (Track 1) on Linux.
        ///
        /// Tries PipeWire/PulseAudio `@DEFAULT_MONITOR@` first, then ALSA
        /// loopback (`hw:Loopback,1,0`, `dsnoop:Loopback`).
        pub fn open_loopback() -> Option<Self> {
            if let Some(cap) = Self::open_pulse(
                "Desktop Loopback",
                &[Some("@DEFAULT_MONITOR@")],
            ) {
                return Some(cap);
            }
            Self::open_alsa(&["hw:Loopback,1,0", "plughw:Loopback,1,0"])
        }

        /// Open live microphone capture (Track 2) on Linux.
        ///
        /// Tries PipeWire/PulseAudio `@DEFAULT_SOURCE@` / default source first,
        /// then native ALSA (`default`, `pipewire`, `pulse`, `hw:0,0`).
        pub fn open_microphone() -> Option<Self> {
            if let Some(cap) = Self::open_pulse(
                "Microphone",
                &[Some("@DEFAULT_SOURCE@"), None],
            ) {
                return Some(cap);
            }
            Self::open_alsa(&["default", "pipewire", "pulse", "plughw:0,0"])
        }

        /// Open a specific named PulseAudio/PipeWire capture device or monitor node.
        pub fn open_device(label: &str, device: &str) -> Option<Self> {
            if let Some(cap) = Self::open_pulse(label, &[Some(device)]) {
                return Some(cap);
            }
            Self::open_alsa(&[device])
        }

        /// Open per-application audio capture on Linux using ONLY per-application
        /// PipeWire/PulseAudio isolation targets.
        ///
        /// Never falls back to `@DEFAULT_MONITOR@` or desktop mix: if per-process
        /// isolation is unavailable on the host, returns an explicit scoped error
        /// naming the target application so only that track reports unavailability.
        pub fn open_for_application(pid: u32, app_name: &str) -> Result<Self, String> {
            let label = if app_name.trim().is_empty() {
                if pid > 0 {
                    format!("App PID {pid}")
                } else {
                    "App Audio".to_owned()
                }
            } else if pid > 0 {
                format!("App {} ({pid})", app_name.trim())
            } else {
                format!("App {}", app_name.trim())
            };
            let owned_candidates = application_capture_device_candidates(pid, app_name);
            if owned_candidates.is_empty() {
                return Err(
                    "Per-application audio capture requires a target process ID or application name"
                        .to_owned(),
                );
            }
            let candidates: Vec<Option<&str>> = owned_candidates
                .iter()
                .map(|s| Some(s.as_str()))
                .collect();
            Self::open_pulse(&label, &candidates).ok_or_else(|| {
                format!(
                    "Per-application audio isolation unavailable for {label}: refusing to substitute desktop monitor mix"
                )
            })
        }

        fn open_pulse(stream_label: &str, devices: &[Option<&str>]) -> Option<Self> {
            let api = load_pulse_simple()?;
            let app_name = CString::new("Disc Library").ok()?;
            let stream_name = CString::new(stream_label).ok()?;
            let ss = PaSampleSpec {
                format: PA_SAMPLE_S16LE,
                rate: 48_000,
                channels: 2,
            };
            // 20 ms chunk size (960 stereo frames * 4 bytes/frame = 3840 bytes).
            let attr = PaBufferAttr {
                maxlength: u32::MAX,
                tlength: u32::MAX,
                prebuf: u32::MAX,
                minreq: u32::MAX,
                fragsize: 960 * 4,
            };
            for &dev_opt in devices {
                let dev_c = dev_opt.and_then(|d| CString::new(d).ok());
                let dev_ptr = dev_c.as_ref().map_or(null(), |c| c.as_ptr());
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
                let ring = Arc::new(Mutex::new(AudioRingBuffer::new(MAX_RING_SAMPLES)));
                let stop = Arc::new(AtomicBool::new(false));
                let ring_c = ring.clone();
                let stop_c = stop.clone();
                let owned = SendPtr(handle);
                let worker = thread::spawn(move || {
                    let h = owned;
                    let mut raw = vec![0u8; 960 * 4];
                    let mut pcm = Vec::with_capacity(960 * 2);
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
                            guard.push_stereo(&pcm);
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
                });
            }
            None
        }

        fn open_alsa(devices: &[&str]) -> Option<Self> {
            let api = load_alsa()?;
            for &dev in devices {
                let Ok(dev_c) = CString::new(dev) else {
                    continue;
                };
                for channels in [2u32, 1u32] {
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
                            48_000,
                            1,
                            20_000,
                        )
                    };
                    if prc < 0 {
                        // SAFETY: close failed handle before trying next channel count/device.
                        unsafe { (api.close)(handle) };
                        continue;
                    }
                    let ring = Arc::new(Mutex::new(AudioRingBuffer::new(MAX_RING_SAMPLES)));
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
                                    if channels == 2 {
                                        guard.push_stereo(&buf[..sample_count]);
                                    } else {
                                        guard.push_mono(&buf[..sample_count]);
                                    }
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

        /// Drain all captured 48 kHz stereo PCM16 bytes since the last call
        /// without blocking the video capture thread.
        pub fn read_stereo_48k_pcm(&self) -> Vec<u8> {
            self.ring
                .lock()
                .map(|mut guard| guard.drain_le_bytes())
                .unwrap_or_default()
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
    /// Enumerate running Linux desktop processes holding audio sockets or
    /// PulseAudio/PipeWire connections directly from `/proc` (zero subprocesses).
    pub fn enumerate_audio_applications() -> Vec<LinuxAudioAppInfo> {
        let mut apps = Vec::new();
        let Ok(entries) = std::fs::read_dir("/proc") else {
            return apps;
        };
        for entry in entries.flatten() {
            let fname = entry.file_name();
            let Some(pid) = fname.to_str().and_then(|s| s.parse::<u32>().ok()) else {
                continue;
            };
            if pid <= 2 {
                continue;
            }
            let Ok(comm) = std::fs::read_to_string(entry.path().join("comm")) else {
                continue;
            };
            let name = comm.trim().to_owned();
            if name.is_empty() {
                continue;
            }
            let has_audio_fd = std::fs::read_dir(entry.path().join("fd"))
                .ok()
                .map(|fds| {
                    fds.flatten().any(|fd| {
                        std::fs::read_link(fd.path())
                            .ok()
                            .and_then(|t| t.to_str().map(|s| {
                                s.contains("pipewire")
                                    || s.contains("pulse")
                                    || s.contains("/dev/snd/")
                            }))
                            .unwrap_or(false)
                    })
                })
                .unwrap_or(false);
            if has_audio_fd {
                apps.push(LinuxAudioAppInfo {
                    pid,
                    name,
                    stream_device: format!("app.{pid}.monitor"),
                });
            }
        }
        apps.sort_by_key(|a| a.pid);
        apps
    }
}

#[cfg(target_os = "linux")]
pub use linux_impl::{
    enumerate_audio_applications, pipewire_daemon_active, probe_linux_audio_stack,
    LinuxAudioCapture,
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
    fn application_capture_candidates_never_fall_back_to_desktop_monitor() {
        let with_pid = application_capture_device_candidates(4242, "Music Player");
        assert!(!with_pid.is_empty());
        assert!(with_pid.iter().any(|c| c == "app.4242.monitor"));
        assert!(with_pid.iter().any(|c| c == "application.process.id=4242"));
        assert!(with_pid.iter().any(|c| c == "application.name=Music Player"));
        for candidate in &with_pid {
            assert!(
                !candidate.contains("@DEFAULT_MONITOR@")
                    && !candidate.contains("@DEFAULT_SOURCE@")
                    && candidate != "default",
                "per-application capture must never substitute desktop mix: {candidate}"
            );
        }
        assert!(application_capture_device_candidates(0, "   ").is_empty());
    }
}
