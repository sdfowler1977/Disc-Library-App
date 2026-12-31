//! Native OS PCM audio playback sink (Windows WinMM `waveOut`, Linux
//! PipeWire/PulseAudio with ALSA fallback, plus an honest headless monitor
//! sink when no audio hardware is open or hidden mode is requested).
//!
//! Zero external binaries, zero link-time audio library dependencies (all OS
//! audio libraries are dynamically resolved at runtime), and deterministic
//! teardown on pause, seek, or drop.

use std::collections::VecDeque;

/// Maximum samples retained in the bounded PCM monitor tap (~250 ms at 48 kHz stereo).
const MONITOR_TAP_CAP: usize = 48_000 / 4 * 2;

/// Truthful telemetry snapshot for an active [`AudioOutputSink`].
#[derive(Clone, Debug, PartialEq)]
pub struct AudioOutputStats {
    pub backend: String,
    pub hardware_active: bool,
    pub sample_rate: u32,
    pub channels: u16,
    pub chunks_written: u64,
    pub samples_written: u64,
    pub last_peak_dbfs: Option<f32>,
    pub paused: bool,
    pub muted: bool,
}

enum AudioCommand {
    Pcm(Vec<i16>),
    Reset,
    Shutdown,
}

fn peak_to_dbfs(peak: f32) -> f32 {
    if peak <= 1e-6 {
        -96.0
    } else {
        (20.0 * peak.log10() * 10.0).round() / 10.0
    }
}

/// Convert arbitrary `src_channels` interleaved i16 PCM into stereo interleaved
/// i16 PCM using ITU-R BS.775 downmix weights for surround layouts.
pub fn normalize_to_stereo_i16(interleaved: &[i16], src_channels: u16) -> Vec<i16> {
    let ch = usize::from(src_channels.max(1));
    if interleaved.is_empty() {
        return Vec::new();
    }
    if ch == 2 {
        let even = interleaved.len() & !1;
        return interleaved[..even].to_vec();
    }
    let frames = interleaved.len() / ch;
    let mut out = Vec::with_capacity(frames * 2);
    match ch {
        1 => {
            for &s in &interleaved[..frames] {
                out.push(s);
                out.push(s);
            }
        }
        3 => {
            // L, R, C
            for f in interleaved.chunks_exact(3) {
                let c = f32::from(f[2]) * 0.7071;
                let l = (f32::from(f[0]) + c).clamp(-32768.0, 32767.0).round() as i16;
                let r = (f32::from(f[1]) + c).clamp(-32768.0, 32767.0).round() as i16;
                out.push(l);
                out.push(r);
            }
        }
        4 => {
            // L, R, Ls, Rs
            for f in interleaved.chunks_exact(4) {
                let l = (f32::from(f[0]) + f32::from(f[2]) * 0.7071)
                    .clamp(-32768.0, 32767.0)
                    .round() as i16;
                let r = (f32::from(f[1]) + f32::from(f[3]) * 0.7071)
                    .clamp(-32768.0, 32767.0)
                    .round() as i16;
                out.push(l);
                out.push(r);
            }
        }
        _ => {
            // 5.0 / 5.1 / 7.1: L=0, R=1, C=2, (LFE=3 if >=6), Ls, Rs
            let (ls_idx, rs_idx) = if ch >= 6 { (4, 5) } else { (3, 4) };
            for f in interleaved.chunks_exact(ch) {
                let c = f32::from(f[2]) * 0.7071;
                let ls = f.get(ls_idx).copied().map(f32::from).unwrap_or(0.0) * 0.7071;
                let rs = f.get(rs_idx).copied().map(f32::from).unwrap_or(0.0) * 0.7071;
                let l = ((f32::from(f[0]) + c + ls) * 0.75)
                    .clamp(-32768.0, 32767.0)
                    .round() as i16;
                let r = ((f32::from(f[1]) + c + rs) * 0.75)
                    .clamp(-32768.0, 32767.0)
                    .round() as i16;
                out.push(l);
                out.push(r);
            }
        }
    }
    out
}

/// Linearly resample stereo interleaved i16 PCM from `src_rate` to `dst_rate`.
pub fn resample_stereo_i16(stereo: &[i16], src_rate: u32, dst_rate: u32) -> Vec<i16> {
    if stereo.len() < 2 || src_rate == 0 || dst_rate == 0 || src_rate == dst_rate {
        return stereo.to_vec();
    }
    let in_frames = stereo.len() / 2;
    let out_frames = ((in_frames as u64).saturating_mul(u64::from(dst_rate))
        / u64::from(src_rate))
    .max(1) as usize;
    let ratio = f64::from(src_rate) / f64::from(dst_rate);
    let mut out = Vec::with_capacity(out_frames * 2);
    for i in 0..out_frames {
        let pos = (i as f64) * ratio;
        let idx0 = (pos.floor() as usize).min(in_frames - 1);
        let idx1 = (idx0 + 1).min(in_frames - 1);
        let frac = (pos - idx0 as f64) as f32;
        let l0 = f32::from(stereo[idx0 * 2]);
        let r0 = f32::from(stereo[idx0 * 2 + 1]);
        let l1 = f32::from(stereo[idx1 * 2]);
        let r1 = f32::from(stereo[idx1 * 2 + 1]);
        out.push((l0 + (l1 - l0) * frac).clamp(-32768.0, 32767.0).round() as i16);
        out.push((r0 + (r1 - r0) * frac).clamp(-32768.0, 32767.0).round() as i16);
    }
    out
}

#[cfg(windows)]
mod platform_out {
    use super::AudioCommand;
    use std::ffi::c_void;
    use std::ptr::null_mut;
    use std::sync::mpsc::{self, Sender};
    use std::thread::{self, JoinHandle};
    use std::time::Duration;

    type P = *mut c_void;
    type HWaveOut = *mut c_void;

    const WAVE_MAPPER: u32 = u32::MAX;
    const WAVE_FORMAT_PCM: u16 = 1;
    const WHDR_DONE: u32 = 0x0000_0001;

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

    #[repr(C)]
    struct WaveHdr {
        data: *mut u8,
        buffer_length: u32,
        bytes_recorded: u32,
        user: usize,
        flags: u32,
        loops: u32,
        next: *mut WaveHdr,
        reserved: usize,
    }

    #[link(name = "kernel32")]
    extern "system" {
        fn LoadLibraryA(name: *const u8) -> P;
        fn GetProcAddress(module: P, name: *const u8) -> P;
    }

    type WaveOutOpenFn = unsafe extern "system" fn(
        phwo: *mut HWaveOut,
        device_id: u32,
        pwfx: *const WaveFormatEx,
        callback: usize,
        instance: usize,
        fdw_open: u32,
    ) -> u32;
    type WaveOutPrepareHeaderFn =
        unsafe extern "system" fn(hwo: HWaveOut, pwh: *mut WaveHdr, cbwh: u32) -> u32;
    type WaveOutUnprepareHeaderFn =
        unsafe extern "system" fn(hwo: HWaveOut, pwh: *mut WaveHdr, cbwh: u32) -> u32;
    type WaveOutWriteFn =
        unsafe extern "system" fn(hwo: HWaveOut, pwh: *mut WaveHdr, cbwh: u32) -> u32;
    type WaveOutResetFn = unsafe extern "system" fn(hwo: HWaveOut) -> u32;
    type WaveOutCloseFn = unsafe extern "system" fn(hwo: HWaveOut) -> u32;

    struct WinMmApi {
        open: WaveOutOpenFn,
        prepare: WaveOutPrepareHeaderFn,
        unprepare: WaveOutUnprepareHeaderFn,
        write: WaveOutWriteFn,
        reset: WaveOutResetFn,
        close: WaveOutCloseFn,
    }

    fn load_winmm() -> Option<WinMmApi> {
        // SAFETY: `winmm.dll` and exported symbol names are NUL-terminated ASCII strings.
        unsafe {
            let lib = LoadLibraryA(b"winmm.dll\0".as_ptr());
            if lib.is_null() {
                return None;
            }
            let open = GetProcAddress(lib, b"waveOutOpen\0".as_ptr());
            let prepare = GetProcAddress(lib, b"waveOutPrepareHeader\0".as_ptr());
            let unprepare = GetProcAddress(lib, b"waveOutUnprepareHeader\0".as_ptr());
            let write = GetProcAddress(lib, b"waveOutWrite\0".as_ptr());
            let reset = GetProcAddress(lib, b"waveOutReset\0".as_ptr());
            let close = GetProcAddress(lib, b"waveOutClose\0".as_ptr());
            if open.is_null()
                || prepare.is_null()
                || unprepare.is_null()
                || write.is_null()
                || reset.is_null()
                || close.is_null()
            {
                return None;
            }
            Some(WinMmApi {
                open: std::mem::transmute::<P, WaveOutOpenFn>(open),
                prepare: std::mem::transmute::<P, WaveOutPrepareHeaderFn>(prepare),
                unprepare: std::mem::transmute::<P, WaveOutUnprepareHeaderFn>(unprepare),
                write: std::mem::transmute::<P, WaveOutWriteFn>(write),
                reset: std::mem::transmute::<P, WaveOutResetFn>(reset),
                close: std::mem::transmute::<P, WaveOutCloseFn>(close),
            })
        }
    }

    struct SendWaveOut(HWaveOut);
    // SAFETY: exclusive ownership of `HWAVEOUT` is transferred once to the dedicated playback worker thread.
    unsafe impl Send for SendWaveOut {}

    struct ActiveWaveBuf {
        hdr: Box<WaveHdr>,
        _pcm: Box<[i16]>,
    }

    pub(super) struct PlatformHandle {
        tx: Sender<AudioCommand>,
        worker: Option<JoinHandle<()>>,
        backend: &'static str,
    }

    impl PlatformHandle {
        pub(super) fn open(sample_rate: u32, channels: u16) -> Option<Self> {
            let api = load_winmm()?;
            let block_align = channels.saturating_mul(2);
            let wfx = WaveFormatEx {
                format_tag: WAVE_FORMAT_PCM,
                channels,
                samples_per_sec: sample_rate,
                avg_bytes_per_sec: sample_rate.saturating_mul(u32::from(block_align)),
                block_align,
                bits_per_sample: 16,
                cb_size: 0,
            };
            let mut hwo: HWaveOut = null_mut();
            // SAFETY: `hwo` and `wfx` are valid stack locals; `CALLBACK_NULL = 0`.
            let rc = unsafe { (api.open)(&mut hwo, WAVE_MAPPER, &wfx, 0, 0, 0) };
            if rc != 0 || hwo.is_null() {
                return None;
            }
            let (tx, rx) = mpsc::channel::<AudioCommand>();
            let owned = SendWaveOut(hwo);
            let worker = thread::Builder::new()
                .name("disc-audio-out".into())
                .spawn(move || {
                    let h = owned;
                    let hdr_size = std::mem::size_of::<WaveHdr>() as u32;
                    let mut active: Vec<ActiveWaveBuf> = Vec::new();

                    let reclaim = |hwo: HWaveOut, active: &mut Vec<ActiveWaveBuf>, wait_all: bool| {
                        let mut idx = 0usize;
                        while idx < active.len() {
                            // SAFETY: `hdr` is heap-allocated and valid while in `active`.
                            let flags = unsafe { std::ptr::read_volatile(&active[idx].hdr.flags) };
                            if (flags & WHDR_DONE) != 0 || wait_all {
                                if wait_all && (flags & WHDR_DONE) == 0 {
                                    thread::sleep(Duration::from_millis(2));
                                    continue;
                                }
                                let mut buf = active.remove(idx);
                                // SAFETY: buffer completed playback or reset; unprepare before dropping.
                                unsafe {
                                    let _ = (api.unprepare)(hwo, buf.hdr.as_mut(), hdr_size);
                                }
                            } else {
                                idx += 1;
                            }
                        }
                    };

                    while let Ok(cmd) = rx.recv() {
                        match cmd {
                            AudioCommand::Pcm(samples) => {
                                if samples.is_empty() {
                                    continue;
                                }
                                reclaim(h.0, &mut active, false);
                                // Keep queue latency bounded (~8 chunks in flight).
                                while active.len() >= 8 {
                                    thread::sleep(Duration::from_millis(5));
                                    reclaim(h.0, &mut active, false);
                                }
                                let mut pcm_box = samples.into_boxed_slice();
                                let byte_len = (pcm_box.len() * 2).min(u32::MAX as usize) as u32;
                                let mut hdr = Box::new(WaveHdr {
                                    data: pcm_box.as_mut_ptr().cast::<u8>(),
                                    buffer_length: byte_len,
                                    bytes_recorded: 0,
                                    user: 0,
                                    flags: 0,
                                    loops: 0,
                                    next: null_mut(),
                                    reserved: 0,
                                });
                                // SAFETY: `hdr` and `pcm_box` remain heap-pinned inside `active` until `WHDR_DONE`.
                                let prep = unsafe { (api.prepare)(h.0, hdr.as_mut(), hdr_size) };
                                if prep == 0 {
                                    let wrc = unsafe { (api.write)(h.0, hdr.as_mut(), hdr_size) };
                                    if wrc == 0 {
                                        active.push(ActiveWaveBuf {
                                            hdr,
                                            _pcm: pcm_box,
                                        });
                                    } else {
                                        unsafe {
                                            let _ = (api.unprepare)(h.0, hdr.as_mut(), hdr_size);
                                        }
                                    }
                                }
                            }
                            AudioCommand::Reset => {
                                // SAFETY: `waveOutReset` marks every queued buffer `WHDR_DONE`.
                                unsafe {
                                    let _ = (api.reset)(h.0);
                                }
                                reclaim(h.0, &mut active, true);
                                // Drain any stale PCM chunks queued before Reset.
                                while let Ok(pending) = rx.try_recv() {
                                    if matches!(pending, AudioCommand::Shutdown) {
                                        unsafe {
                                            let _ = (api.close)(h.0);
                                        }
                                        return;
                                    }
                                }
                            }
                            AudioCommand::Shutdown => {
                                break;
                            }
                        }
                    }
                    // SAFETY: stop playback, unprepare all remaining buffers, and close `hwo`.
                    unsafe {
                        let _ = (api.reset)(h.0);
                    }
                    reclaim(h.0, &mut active, true);
                    unsafe {
                        let _ = (api.close)(h.0);
                    }
                })
                .ok()?;
            Some(Self {
                tx,
                worker: Some(worker),
                backend: "winmm_waveout",
            })
        }

        pub(super) fn backend(&self) -> &'static str {
            self.backend
        }

        pub(super) fn send(&self, cmd: AudioCommand) {
            let _ = self.tx.send(cmd);
        }
    }

    impl Drop for PlatformHandle {
        fn drop(&mut self) {
            let _ = self.tx.send(AudioCommand::Shutdown);
            if let Some(worker) = self.worker.take() {
                let _ = worker.join();
            }
        }
    }
}

#[cfg(target_os = "linux")]
mod platform_out {
    use super::AudioCommand;
    use std::ffi::{c_char, c_void, CString};
    use std::ptr::{null, null_mut};
    use std::sync::mpsc::{self, Sender};
    use std::thread::{self, JoinHandle};

    type P = *mut c_void;

    #[link(name = "dl")]
    extern "C" {
        fn dlopen(name: *const c_char, flags: i32) -> P;
        fn dlsym(lib: P, symbol: *const u8) -> P;
    }

    fn dl_open(name: &str) -> Option<P> {
        let c = CString::new(name).ok()?;
        // SAFETY: `c` is NUL-terminated; RTLD_LAZY (1) resolves symbols on demand.
        let h = unsafe { dlopen(c.as_ptr(), 1) };
        (!h.is_null()).then_some(h)
    }

    fn dl_sym(handle: P, name: &str) -> Option<P> {
        let c = CString::new(name).ok()?;
        // SAFETY: `handle` came from `dlopen` and `c` is NUL-terminated.
        let s = unsafe { dlsym(handle, c.as_ptr().cast()) };
        (!s.is_null()).then_some(s)
    }

    const PA_STREAM_PLAYBACK: i32 = 1;
    const PA_SAMPLE_S16LE: i32 = 3;

    #[repr(C)]
    struct PaSampleSpec {
        format: i32,
        rate: u32,
        channels: u8,
    }

    type PaSimpleNew = unsafe extern "C" fn(
        server: *const c_char,
        name: *const c_char,
        dir: i32,
        dev: *const c_char,
        stream_name: *const c_char,
        ss: *const PaSampleSpec,
        map: *const c_void,
        attr: *const c_void,
        error: *mut i32,
    ) -> P;
    type PaSimpleWrite =
        unsafe extern "C" fn(s: P, data: *const c_void, bytes: usize, error: *mut i32) -> i32;
    type PaSimpleFlush = unsafe extern "C" fn(s: P, error: *mut i32) -> i32;
    type PaSimpleFree = unsafe extern "C" fn(s: P);

    const SND_PCM_STREAM_PLAYBACK: i32 = 0;
    const SND_PCM_FORMAT_S16_LE: i32 = 2;
    const SND_PCM_ACCESS_RW_INTERLEAVED: i32 = 3;

    type SndPcmOpen =
        unsafe extern "C" fn(pcmp: *mut P, name: *const c_char, stream: i32, mode: i32) -> i32;
    type SndPcmSetParams = unsafe extern "C" fn(
        pcm: P,
        format: i32,
        access: i32,
        channels: u32,
        rate: u32,
        soft_resample: i32,
        latency: u32,
    ) -> i32;
    type SndPcmWritei = unsafe extern "C" fn(pcm: P, buffer: *const c_void, size: usize) -> isize;
    type SndPcmRecover = unsafe extern "C" fn(pcm: P, err: i32, silent: i32) -> i32;
    type SndPcmDrop = unsafe extern "C" fn(pcm: P) -> i32;
    type SndPcmPrepare = unsafe extern "C" fn(pcm: P) -> i32;
    type SndPcmClose = unsafe extern "C" fn(pcm: P) -> i32;

    struct SendPtr(P);
    // SAFETY: exclusive ownership of an audio output handle moved once to its worker thread.
    unsafe impl Send for SendPtr {}

    enum OutputQueue {
        Device(mpsc::SyncSender<AudioCommand>),
        Stream(Sender<AudioCommand>),
    }

    impl OutputQueue {
        fn send(&self, command: AudioCommand) -> Result<(), mpsc::SendError<AudioCommand>> {
            match self {
                Self::Device(tx) => tx.send(command),
                Self::Stream(tx) => tx.send(command),
            }
        }
    }

    pub(super) struct PlatformHandle {
        tx: OutputQueue,
        worker: Option<JoinHandle<()>>,
        backend: &'static str,
    }

    impl PlatformHandle {
        pub(super) fn open(sample_rate: u32, channels: u16) -> Option<Self> {
            if let Some(h) = Self::open_pulse(sample_rate, channels) {
                return Some(h);
            }
            Self::open_alsa(sample_rate, channels)
        }

        pub(super) fn open_pcm(rate: u32) -> Option<Self> {
            let mut device = crate::audio_linux::PcmOutput::open(rate)?;
            // Apply backpressure if the device clock lags behind the
            // presentation clock. Never queue a whole pass behind a reset.
            let (tx, rx) = mpsc::sync_channel(1);
            let worker = thread::Builder::new().name("preview-pcm".into()).spawn(move || {
                while let Ok(command) = rx.recv() {
                    match command {
                        AudioCommand::Pcm(samples) if device.play(&samples) => {}
                        AudioCommand::Reset if device.reset() => {}
                        _ => break,
                    }
                }
            }).ok()?;
            Some(Self { tx: OutputQueue::Device(tx), worker: Some(worker), backend: "pcm" })
        }

        pub(super) fn connected(&self) -> bool {
            self.worker.as_ref().is_some_and(|worker| !worker.is_finished())
        }

        fn open_pulse(sample_rate: u32, channels: u16) -> Option<Self> {
            let lib = dl_open("libpulse-simple.so.0")?;
            let new_fn: PaSimpleNew = unsafe { std::mem::transmute(dl_sym(lib, "pa_simple_new")?) };
            let write_fn: PaSimpleWrite =
                unsafe { std::mem::transmute(dl_sym(lib, "pa_simple_write")?) };
            let flush_fn: PaSimpleFlush =
                unsafe { std::mem::transmute(dl_sym(lib, "pa_simple_flush")?) };
            let free_fn: PaSimpleFree =
                unsafe { std::mem::transmute(dl_sym(lib, "pa_simple_free")?) };
            let app = CString::new("Disc Library").ok()?;
            let stream = CString::new("Disc Playback").ok()?;
            let ss = PaSampleSpec {
                format: PA_SAMPLE_S16LE,
                rate: sample_rate,
                channels: channels.clamp(1, 2) as u8,
            };
            let mut err = 0i32;
            // SAFETY: valid C strings and sample spec passed to `pa_simple_new`.
            let handle = unsafe {
                new_fn(
                    null(),
                    app.as_ptr(),
                    PA_STREAM_PLAYBACK,
                    null(),
                    stream.as_ptr(),
                    &ss,
                    null(),
                    null(),
                    &mut err,
                )
            };
            if handle.is_null() {
                return None;
            }
            let backend = if crate::audio_linux::pipewire_daemon_active() {
                "pipewire_pulse"
            } else {
                "pulseaudio"
            };
            let (tx, rx) = mpsc::channel::<AudioCommand>();
            let owned = SendPtr(handle);
            let worker = thread::Builder::new()
                .name("disc-audio-out".into())
                .spawn(move || {
                    let h = owned;
                    while let Ok(cmd) = rx.recv() {
                        match cmd {
                            AudioCommand::Pcm(samples) => {
                                if samples.is_empty() {
                                    continue;
                                }
                                let mut werr = 0i32;
                                // SAFETY: `h.0` is exclusively owned by this thread.
                                let _ = unsafe {
                                    write_fn(
                                        h.0,
                                        samples.as_ptr().cast(),
                                        samples.len() * 2,
                                        &mut werr,
                                    )
                                };
                            }
                            AudioCommand::Reset => {
                                let mut ferr = 0i32;
                                // SAFETY: flush buffered audio immediately on pause/seek.
                                unsafe {
                                    let _ = flush_fn(h.0, &mut ferr);
                                }
                                while let Ok(pending) = rx.try_recv() {
                                    if matches!(pending, AudioCommand::Shutdown) {
                                        unsafe { free_fn(h.0) };
                                        return;
                                    }
                                }
                            }
                            AudioCommand::Shutdown => break,
                        }
                    }
                    let mut ferr = 0i32;
                    // SAFETY: flush and free handle on worker exit.
                    unsafe {
                        let _ = flush_fn(h.0, &mut ferr);
                        free_fn(h.0);
                    }
                })
                .ok()?;
            Some(Self {
                tx: OutputQueue::Stream(tx),
                worker: Some(worker),
                backend,
            })
        }

        fn open_alsa(sample_rate: u32, channels: u16) -> Option<Self> {
            let lib = dl_open("libasound.so.2")?;
            let open_fn: SndPcmOpen = unsafe { std::mem::transmute(dl_sym(lib, "snd_pcm_open")?) };
            let set_params: SndPcmSetParams =
                unsafe { std::mem::transmute(dl_sym(lib, "snd_pcm_set_params")?) };
            let writei: SndPcmWritei =
                unsafe { std::mem::transmute(dl_sym(lib, "snd_pcm_writei")?) };
            let recover: SndPcmRecover =
                unsafe { std::mem::transmute(dl_sym(lib, "snd_pcm_recover")?) };
            let drop_fn: SndPcmDrop = unsafe { std::mem::transmute(dl_sym(lib, "snd_pcm_drop")?) };
            let prepare_fn: SndPcmPrepare =
                unsafe { std::mem::transmute(dl_sym(lib, "snd_pcm_prepare")?) };
            let close_fn: SndPcmClose =
                unsafe { std::mem::transmute(dl_sym(lib, "snd_pcm_close")?) };
            let ch = u32::from(channels.clamp(1, 2));
            let mut opened: P = null_mut();
            for dev in ["default", "pipewire", "pulse", "plughw:0,0"] {
                let Ok(dev_c) = CString::new(dev) else {
                    continue;
                };
                let mut h: P = null_mut();
                // SAFETY: `dev_c` is NUL-terminated.
                let rc = unsafe { open_fn(&mut h, dev_c.as_ptr(), SND_PCM_STREAM_PLAYBACK, 0) };
                if rc < 0 || h.is_null() {
                    continue;
                }
                // SAFETY: configure S16_LE interleaved playback with soft resampling and 40 ms latency.
                let prc = unsafe {
                    set_params(
                        h,
                        SND_PCM_FORMAT_S16_LE,
                        SND_PCM_ACCESS_RW_INTERLEAVED,
                        ch,
                        sample_rate,
                        1,
                        40_000,
                    )
                };
                if prc < 0 {
                    unsafe {
                        let _ = close_fn(h);
                    }
                    continue;
                }
                opened = h;
                break;
            }
            if opened.is_null() {
                return None;
            }
            let (tx, rx) = mpsc::channel::<AudioCommand>();
            let owned = SendPtr(opened);
            let worker = thread::Builder::new()
                .name("disc-audio-out".into())
                .spawn(move || {
                    let h = owned;
                    while let Ok(cmd) = rx.recv() {
                        match cmd {
                            AudioCommand::Pcm(samples) => {
                                let ch_usize = ch as usize;
                                let total_frames = samples.len() / ch_usize;
                                let mut offset = 0usize;
                                while offset < total_frames {
                                    // SAFETY: pointer advances within valid `samples` slice.
                                    let written = unsafe {
                                        writei(
                                            h.0,
                                            samples[offset * ch_usize..].as_ptr().cast(),
                                            total_frames - offset,
                                        )
                                    };
                                    if written > 0 {
                                        offset += written as usize;
                                    } else if written < 0 {
                                        let rec = unsafe { recover(h.0, written as i32, 1) };
                                        if rec < 0 {
                                            break;
                                        }
                                    } else {
                                        break;
                                    }
                                }
                            }
                            AudioCommand::Reset => {
                                // SAFETY: drop queued samples and re-prepare ALSA playback stream.
                                unsafe {
                                    let _ = drop_fn(h.0);
                                    let _ = prepare_fn(h.0);
                                }
                                while let Ok(pending) = rx.try_recv() {
                                    if matches!(pending, AudioCommand::Shutdown) {
                                        unsafe {
                                            let _ = close_fn(h.0);
                                        }
                                        return;
                                    }
                                }
                            }
                            AudioCommand::Shutdown => break,
                        }
                    }
                    unsafe {
                        let _ = drop_fn(h.0);
                        let _ = close_fn(h.0);
                    }
                })
                .ok()?;
            Some(Self {
                tx: OutputQueue::Stream(tx),
                worker: Some(worker),
                backend: "alsa",
            })
        }

        pub(super) fn backend(&self) -> &'static str {
            self.backend
        }

        pub(super) fn send(&self, cmd: AudioCommand) {
            let _ = self.tx.send(cmd);
        }
    }

    impl Drop for PlatformHandle {
        fn drop(&mut self) {
            let _ = self.tx.send(AudioCommand::Shutdown);
            if let Some(worker) = self.worker.take() {
                let _ = worker.join();
            }
        }
    }
}

#[cfg(not(any(windows, target_os = "linux")))]
mod platform_out {
    use super::AudioCommand;

    pub(super) struct PlatformHandle;

    impl PlatformHandle {
        pub(super) fn open(_sample_rate: u32, _channels: u16) -> Option<Self> {
            None
        }

        pub(super) fn backend(&self) -> &'static str {
            "headless_monitor"
        }

        pub(super) fn send(&self, _cmd: AudioCommand) {}
    }
}

/// Real-time OS-native PCM audio playback sink with bounded monitor tap and
/// honest headless fallback.
pub struct AudioOutputSink {
    sample_rate: u32,
    channels: u16,
    platform: Option<platform_out::PlatformHandle>,
    chunks_written: u64,
    samples_written: u64,
    last_peak_dbfs: Option<f32>,
    paused: bool,
    muted: bool,
    monitor_tap: VecDeque<i16>,
}

impl AudioOutputSink {
    /// Use only the system device interface. Keep the same monitor tap if
    /// hardware is busy, disabled, absent or disconnected during playback.
    pub fn open_device(rate: u32, enabled: bool) -> Self {
        #[cfg(target_os = "linux")]
        {
            let mut sink = Self::open(rate, false);
            if enabled {
                sink.platform = platform_out::PlatformHandle::open_pcm(sink.sample_rate);
                if sink.platform.is_none() && sink.sample_rate != 48_000 {
                    if let Some(device) = platform_out::PlatformHandle::open_pcm(48_000) {
                        sink.sample_rate = 48_000;
                        sink.platform = Some(device);
                    }
                }
            }
            sink
        }
        #[cfg(not(target_os = "linux"))]
        Self::open(rate, enabled)
    }

    /// Open an audio output sink at `sample_rate` Hz (stereo). When
    /// `allow_hardware` is true, opens the native OS playback device
    /// (WinMM `waveOut` on Windows, PipeWire/PulseAudio or ALSA on Linux) and
    /// falls back truthfully to `headless_monitor` if no device is available.
    pub fn open(sample_rate: u32, allow_hardware: bool) -> Self {
        let rate = sample_rate.clamp(8_000, 192_000);
        let channels = 2u16;
        let platform = if allow_hardware {
            platform_out::PlatformHandle::open(rate, channels)
        } else {
            None
        };
        Self {
            sample_rate: rate,
            channels,
            platform,
            chunks_written: 0,
            samples_written: 0,
            last_peak_dbfs: None,
            paused: false,
            muted: false,
            monitor_tap: VecDeque::with_capacity(MONITOR_TAP_CAP),
        }
    }

    /// Submit interleaved 16-bit PCM audio (`src_rate` Hz, `src_channels` ch)
    /// to the playback sink.
    pub fn write_pcm_i16(&mut self, interleaved: &[i16], src_rate: u32, src_channels: u16) {
        if interleaved.is_empty() {
            return;
        }
        let stereo = normalize_to_stereo_i16(interleaved, src_channels);
        if stereo.is_empty() {
            return;
        }
        let resampled = resample_stereo_i16(
            &stereo,
            if src_rate == 0 { self.sample_rate } else { src_rate },
            self.sample_rate,
        );
        if resampled.is_empty() {
            return;
        }

        let mut peak = 0u32;
        for &s in &resampled {
            peak = peak.max(i32::from(s).unsigned_abs());
        }
        let frames = (resampled.len() / usize::from(self.channels)) as u64;
        self.chunks_written = self.chunks_written.saturating_add(1);
        self.samples_written = self.samples_written.saturating_add(frames);
        self.last_peak_dbfs = Some(peak_to_dbfs(peak as f32 / 32768.0));
        self.paused = false;

        // Retain bounded tail in monitor tap for live metering and verification.
        if resampled.len() >= MONITOR_TAP_CAP {
            self.monitor_tap.clear();
            self.monitor_tap
                .extend(&resampled[resampled.len() - MONITOR_TAP_CAP..]);
        } else {
            let overflow = (self.monitor_tap.len() + resampled.len()).saturating_sub(MONITOR_TAP_CAP);
            if overflow > 0 {
                let drop_even = (overflow + 1) & !1;
                let actual = drop_even.min(self.monitor_tap.len());
                self.monitor_tap.drain(..actual);
            }
            self.monitor_tap.extend(resampled.iter().copied());
        }

        if !self.muted {
            if let Some(ref platform) = self.platform {
                platform.send(AudioCommand::Pcm(resampled));
            }
        }
    }

    /// Immediately silence and flush any buffered OS playback audio (called on
    /// pause, stop, seek, or return to menu).
    pub fn pause_and_flush(&mut self) {
        if !self.paused {
            self.paused = true;
            if let Some(ref platform) = self.platform {
                platform.send(AudioCommand::Reset);
            }
        }
    }

    pub fn set_muted(&mut self, muted: bool) {
        self.muted = muted;
        if muted {
            if let Some(ref platform) = self.platform {
                platform.send(AudioCommand::Reset);
            }
        }
    }

    /// Return the bounded recent stereo PCM tail written to the sink.
    pub fn recent_pcm_i16(&self) -> Vec<i16> {
        self.monitor_tap.iter().copied().collect()
    }

    /// Current truthful audio sink telemetry.
    pub fn stats(&self) -> AudioOutputStats {
        let platform = self.platform.as_ref();
        #[cfg(target_os = "linux")]
        let platform = platform.filter(|output| output.connected());
        AudioOutputStats {
            backend: platform
                .map_or("headless_monitor", platform_out::PlatformHandle::backend)
                .to_owned(),
            hardware_active: platform.is_some(),
            sample_rate: self.sample_rate,
            channels: self.channels,
            chunks_written: self.chunks_written,
            samples_written: self.samples_written,
            last_peak_dbfs: self.last_peak_dbfs,
            paused: self.paused,
            muted: self.muted,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn downmix_and_resample_preserve_stereo_pcm_integrity() {
        let mono = vec![10_000i16, -10_000, 5_000, -5_000];
        let stereo = normalize_to_stereo_i16(&mono, 1);
        assert_eq!(stereo, vec![10_000, 10_000, -10_000, -10_000, 5_000, 5_000, -5_000, -5_000]);

        let downsampled = resample_stereo_i16(&stereo, 96_000, 48_000);
        assert_eq!(downsampled.len(), 4);

        let mut sink = AudioOutputSink::open(48_000, false);
        sink.write_pcm_i16(&stereo, 48_000, 2);
        let st = sink.stats();
        assert_eq!(st.backend, "headless_monitor");
        assert!(!st.hardware_active);
        assert_eq!(st.chunks_written, 1);
        assert_eq!(st.samples_written, 4);
        assert!(st.last_peak_dbfs.is_some_and(|db| db > -20.0));
        assert_eq!(sink.recent_pcm_i16(), stereo);

        sink.pause_and_flush();
        assert!(sink.stats().paused);
    }
}
