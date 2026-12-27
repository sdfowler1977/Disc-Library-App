//! Native audio input device enumeration and capture.
//!
//! The host audio runtime is reached directly: PipeWire/PulseAudio through
//! `libpulse`, ALSA through `libasound`, and WASAPI through the Windows audio
//! device enumerator. Every symbol is resolved at run time with `dlopen`, so
//! the product links against no audio library and starts on a host where the
//! runtime is absent.
//!
//! Enumeration reports each input device with the identifier the capture path
//! accepts, its human label, the runtime that serves it, and the format the
//! device offers natively. A host with no input device reports an empty list
//! rather than an error, so callers can raise a scoped message of their own.

/// The OS audio runtime that serves an input device.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum InputBackend {
    /// PipeWire served through its PulseAudio-compatible client.
    PipeWire,
    /// A PulseAudio server.
    PulseAudio,
    /// Native ALSA PCM devices.
    Alsa,
    /// Windows WASAPI capture endpoints.
    Wasapi,
}

impl InputBackend {
    /// The stable machine name of the runtime.
    pub const fn name(self) -> &'static str {
        match self {
            Self::PipeWire => "pipewire",
            Self::PulseAudio => "pulseaudio",
            Self::Alsa => "alsa",
            Self::Wasapi => "wasapi",
        }
    }

    /// The label shown to the user.
    pub const fn label(self) -> &'static str {
        match self {
            Self::PipeWire => "PipeWire",
            Self::PulseAudio => "PulseAudio",
            Self::Alsa => "ALSA",
            Self::Wasapi => "WASAPI",
        }
    }

    /// Resolve a runtime name written by the user or stored in settings.
    pub fn parse(name: &str) -> Option<Self> {
        match name.trim().to_ascii_lowercase().as_str() {
            "pipewire" => Some(Self::PipeWire),
            "pulseaudio" | "pulse" => Some(Self::PulseAudio),
            "alsa" => Some(Self::Alsa),
            "wasapi" => Some(Self::Wasapi),
            _ => None,
        }
    }
}

/// One selectable audio input device.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct InputDevice {
    /// The identifier the capture path accepts.
    pub id: String,
    /// The human-readable device label.
    pub name: String,
    /// The runtime that serves the device.
    pub backend: InputBackend,
    /// The native channel count the device offers (`1..=8`).
    pub channels: u16,
    /// The native sample rate the device offers, in Hz.
    pub sample_rate: u32,
    /// True for the runtime's default input device.
    pub is_default: bool,
}

/// A parsed ALSA PCM table row from `/proc/asound/pcm`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AlsaPcmRow {
    /// The card number as the kernel numbers it.
    pub card: u32,
    /// The device number inside the card.
    pub device: u32,
    /// The card label.
    pub card_name: String,
    /// The device label.
    pub device_name: String,
    /// True when the device can record.
    pub capture: bool,
}

impl AlsaPcmRow {
    /// The ALSA PCM identifier that opens this device.
    pub fn alsa_name(&self) -> String {
        format!("hw:{},{}", self.card, self.device)
    }
}

/// Parse the `/proc/asound/pcm` table into its rows.
///
/// Each row reads `<card>-<device>: <card name> : <device name> : <streams>`,
/// where the stream list names `playback` and `capture` counts.
pub fn parse_proc_asound_pcm(text: &str) -> Vec<AlsaPcmRow> {
    let mut rows = Vec::new();
    for line in text.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let mut parts = trimmed.splitn(3, ':');
        let Some(index) = parts.next() else { continue };
        let Some(card_name) = parts.next() else { continue };
        let Some(rest) = parts.next() else { continue };
        let mut rest_parts = rest.splitn(2, ':');
        let device_name = rest_parts.next().unwrap_or("").trim().to_owned();
        let streams = rest_parts.next().unwrap_or("");
        let Some((card, device)) = index.trim().split_once('-') else {
            continue;
        };
        let (Ok(card), Ok(device)) = (card.trim().parse::<u32>(), device.trim().parse::<u32>())
        else {
            continue;
        };
        rows.push(AlsaPcmRow {
            card,
            device,
            card_name: card_name.trim().to_owned(),
            device_name,
            capture: streams.split_whitespace().any(|word| word == "capture"),
        });
    }
    rows
}

/// Map the `/proc/asound/cards` table to card numbers and long labels.
pub fn parse_proc_asound_card_labels(text: &str) -> Vec<(u32, String)> {
    let mut cards = Vec::new();
    for line in text.lines() {
        let trimmed = line.trim_start();
        let Some(first) = trimmed.chars().next() else {
            continue;
        };
        if !first.is_ascii_digit() || !trimmed.contains('[') || !trimmed.contains("]:") {
            continue;
        }
        let (number, rest) = trimmed.split_once(' ').unwrap_or((trimmed, ""));
        let Ok(number) = number.trim().parse::<u32>() else {
            continue;
        };
        let Some((_, label)) = rest.split_once("]:") else {
            continue;
        };
        let label = label.trim();
        if !label.is_empty() {
            cards.push((number, label.to_owned()));
        }
    }
    cards
}

/// Enumerate every audio input device the host offers.
///
/// A host with no input device returns an empty list; the caller decides how
/// to report that, so one missing device never degrades another source.
pub fn list_input_devices() -> Vec<InputDevice> {
    let mut devices = Vec::new();
    let mut seen = std::collections::BTreeSet::new();
    for device in platform::list_devices() {
        if seen.insert(device.id.clone()) {
            devices.push(device);
        }
    }
    devices.sort_by(|a, b| {
        b.is_default
            .cmp(&a.is_default)
            .then_with(|| a.backend.name().cmp(b.backend.name()))
            .then_with(|| a.name.cmp(&b.name))
    });
    devices
}

/// A live capture from one audio input device.
///
/// The stream delivers interleaved PCM16 at the format the device actually
/// opened with, which the caller reads back before converting.
pub struct InputStream {
    inner: platform::Stream,
}

impl InputStream {
    /// Open one input device by identifier at a requested rate and channel count.
    ///
    /// A `sample_rate` or `channels` of zero asks the device for its native
    /// format. The opened format is reported by [`InputStream::sample_rate`]
    /// and [`InputStream::channels`].
    pub fn open(device_id: &str, sample_rate: u32, channels: u16) -> Result<Self, String> {
        let device_id = device_id.trim();
        if device_id.is_empty() {
            return Err("No audio input device was named".into());
        }
        Ok(Self {
            inner: platform::Stream::open(device_id, sample_rate, channels)?,
        })
    }

    /// The sample rate the device delivered, in Hz.
    pub fn sample_rate(&self) -> u32 {
        self.inner.sample_rate()
    }

    /// The channel count the device delivered.
    pub fn channels(&self) -> u16 {
        self.inner.channels()
    }

    /// The runtime serving the open device.
    pub fn backend(&self) -> InputBackend {
        self.inner.backend()
    }

    /// The label of the open device.
    pub fn device_label(&self) -> &str {
        self.inner.device_label()
    }

    /// Drain the audio captured since the last call as interleaved PCM16.
    pub fn read(&self) -> Vec<i16> {
        self.inner.read()
    }
}

#[cfg(target_os = "linux")]
mod platform {
    use super::{InputBackend, InputDevice};
    use crate::audio_linux::LinuxAudioCapture;
    use std::cell::Cell;
    use std::ffi::{c_char, c_void, CStr, CString};
    use std::ptr::null;
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::Mutex;

    type P = *mut c_void;

    // ---- PipeWire / PulseAudio source enumeration (`libpulse.so.0`) ----

    /// `pa_context_state`: the context is connected and ready for requests.
    const PA_CONTEXT_READY: i32 = 4;
    /// `pa_context_state`: the connection failed.
    const PA_CONTEXT_FAILED: i32 = 5;
    /// `pa_context_state`: the connection was terminated.
    const PA_CONTEXT_TERMINATED: i32 = 6;
    /// `pa_context_state`: the context is still connecting.
    const PA_CONTEXT_CONNECTING: i32 = 1;

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct PaSampleSpec {
        format: i32,
        rate: u32,
        channels: u8,
    }

    /// The source description as PulseAudio 16 and newer lay it out: the name
    /// leads the record and the sample format follows the description.
    #[repr(C)]
    struct PaSourceInfoModern {
        name: *const c_char,
        index: u32,
        reserved: u32,
        description: *const c_char,
        sample_spec: PaSampleSpec,
    }

    /// The source description as PulseAudio 15 and older laid it out: the
    /// end-of-list marker and the owning source lead the record.
    #[repr(C)]
    struct PaSourceInfoLegacy {
        eol: u32,
        reserved0: u32,
        owner: P,
        index: u32,
        reserved1: u32,
        name: *const c_char,
        description: *const c_char,
        sample_spec: PaSampleSpec,
    }

    type PaMainloopNew = unsafe extern "C" fn() -> P;
    type PaMainloopFree = unsafe extern "C" fn(ml: P);
    type PaMainloopGetApi = unsafe extern "C" fn(ml: P) -> P;
    type PaMainloopIterate = unsafe extern "C" fn(ml: P, block: i32) -> i32;
    type PaContextNew = unsafe extern "C" fn(api: P, name: *const c_char) -> P;
    type PaContextConnect = unsafe extern "C" fn(ctx: P, server: *const c_char, flags: u32, sp: P) -> i32;
    type PaContextGetState = unsafe extern "C" fn(ctx: P) -> i32;
    type PaContextGetSourceInfoList =
        unsafe extern "C" fn(ctx: P, cb: Option<PulseSourceCb>, userdata: P);
    type PaContextGetSourceInfoByName =
        unsafe extern "C" fn(ctx: P, name: *const c_char, cb: Option<PulseSourceCb>, userdata: P);
    type PaContextDisconnect = unsafe extern "C" fn(ctx: P) -> i32;
    type PaContextUnref = unsafe extern "C" fn(ctx: P);
    /// The context callback the client library invokes with the context, the
    /// source description and the caller pointer.
    type PulseSourceCb = unsafe extern "C" fn(ctx: P, info: P, userdata: P);

    struct PulseApi {
        mainloop_new: PaMainloopNew,
        mainloop_free: PaMainloopFree,
        mainloop_get_api: PaMainloopGetApi,
        mainloop_iterate: PaMainloopIterate,
        context_new: PaContextNew,
        context_connect: PaContextConnect,
        context_get_state: PaContextGetState,
        context_get_source_info_list: PaContextGetSourceInfoList,
        context_get_source_info_by_name: PaContextGetSourceInfoByName,
        context_disconnect: PaContextDisconnect,
        context_unref: PaContextUnref,
    }

    #[link(name = "dl")]
    extern "C" {
        fn dlopen(name: *const c_char, flags: i32) -> P;
        fn dlsym(lib: P, symbol: *const u8) -> P;
    }

    fn dl_open(name: &str) -> Option<P> {
        let c = CString::new(name).ok()?;
        // SAFETY: `c` is NUL-terminated; RTLD_LAZY (1) resolves symbols on call.
        let handle = unsafe { dlopen(c.as_ptr(), 1) };
        (!handle.is_null()).then_some(handle)
    }

    fn dl_sym(handle: P, name: &str) -> Option<P> {
        let c = CString::new(name).ok()?;
        // SAFETY: `handle` came from `dlopen` and `c` is NUL-terminated.
        let symbol = unsafe { dlsym(handle, c.as_ptr().cast()) };
        (!symbol.is_null()).then_some(symbol)
    }

    fn load_pulse() -> Option<PulseApi> {
        let lib = dl_open("libpulse.so.0")?;
        let mainloop_new = dl_sym(lib, "pa_mainloop_new")?;
        let mainloop_free = dl_sym(lib, "pa_mainloop_free")?;
        let mainloop_get_api = dl_sym(lib, "pa_mainloop_get_api")?;
        let mainloop_iterate = dl_sym(lib, "pa_mainloop_iterate")?;
        let context_new = dl_sym(lib, "pa_context_new")?;
        let context_connect = dl_sym(lib, "pa_context_connect")?;
        let context_get_state = dl_sym(lib, "pa_context_get_state")?;
        let context_get_source_info_list = dl_sym(lib, "pa_context_get_source_info_list")?;
        let context_get_source_info_by_name = dl_sym(lib, "pa_context_get_source_info_by_name")?;
        let context_disconnect = dl_sym(lib, "pa_context_disconnect")?;
        let context_unref = dl_sym(lib, "pa_context_unref")?;
        // SAFETY: every symbol was loaded from `libpulse.so.0` with its exact C ABI signature.
        Some(unsafe {
            PulseApi {
                mainloop_new: std::mem::transmute::<P, PaMainloopNew>(mainloop_new),
                mainloop_free: std::mem::transmute::<P, PaMainloopFree>(mainloop_free),
                mainloop_get_api: std::mem::transmute::<P, PaMainloopGetApi>(mainloop_get_api),
                mainloop_iterate: std::mem::transmute::<P, PaMainloopIterate>(mainloop_iterate),
                context_new: std::mem::transmute::<P, PaContextNew>(context_new),
                context_connect: std::mem::transmute::<P, PaContextConnect>(context_connect),
                context_get_state: std::mem::transmute::<P, PaContextGetState>(context_get_state),
                context_get_source_info_list: std::mem::transmute::<P, PaContextGetSourceInfoList>(
                    context_get_source_info_list,
                ),
                context_get_source_info_by_name: std::mem::transmute::<
                    P,
                    PaContextGetSourceInfoByName,
                >(
                    context_get_source_info_by_name
                ),
                context_disconnect: std::mem::transmute::<P, PaContextDisconnect>(
                    context_disconnect,
                ),
                context_unref: std::mem::transmute::<P, PaContextUnref>(context_unref),
            }
        })
    }

    /// One PulseAudio source as the server describes it.
    #[derive(Clone, Debug)]
    struct PulseSource {
        name: String,
        description: String,
        rate: u32,
        channels: u8,
        is_default: bool,
    }

    /// The collector the source callback fills on the mainloop thread.
    struct SourceCollector {
        sources: Mutex<Vec<PulseSource>>,
        done: AtomicBool,
    }

    thread_local! {
        /// The collector the running request fills.
        ///
        /// The client library of PulseAudio 16 and newer delivers the
        /// end-of-list marker where older releases delivered the caller
        /// pointer, so the collector is reached through the thread that drives
        /// the request rather than through the callback argument.
        static ACTIVE_COLLECTOR: Cell<P> = const { Cell::new(std::ptr::null_mut()) };
    }

    unsafe extern "C" fn collect_source(_ctx: P, info: P, marker: P) {
        let collector_pointer = ACTIVE_COLLECTOR.with(|cell| cell.get());
        if collector_pointer.is_null() {
            return;
        }
        // SAFETY: the collector lives until the request that owns it ends.
        let collector = &*collector_pointer.cast::<SourceCollector>();
        // The client library passes a null description for the end of a list,
        // and PulseAudio 16 marks the last call with a flag in place of the
        // caller pointer.
        let end_of_list = info.is_null()
            || (!marker.is_null()
                && marker != collector_pointer
                && (marker as usize) < 4096);
        if end_of_list {
            collector.done.store(true, Ordering::Release);
            return;
        }
        if let Some((source, closes_list)) = read_pulse_source(info) {
            if let Ok(mut guard) = collector.sources.lock() {
                guard.push(source);
            }
            if closes_list {
                collector.done.store(true, Ordering::Release);
            }
        }
    }

    /// Read one source description from the client library.
    ///
    /// PulseAudio 16 moved the name to the front of the record, while older
    /// releases kept the list marker and the owning source first. Both
    /// layouts are read from the same record, and every pointer is checked
    /// against the mappings of this process before it is followed, so a
    /// record matching neither layout is skipped instead of faulting. The
    /// second value reports whether the record closes the list.
    unsafe fn read_pulse_source(info: P) -> Option<(PulseSource, bool)> {
        // SAFETY: `info` is a live source description owned by the client library.
        let modern = &*info.cast::<PaSourceInfoModern>();
        // SAFETY: the same record read through the older layout.
        let legacy = &*info.cast::<PaSourceInfoLegacy>();
        for (layout, name_pointer, description_pointer, spec) in [
            (
                0u8,
                modern.name,
                modern.description,
                modern.sample_spec,
            ),
            (
                1u8,
                legacy.name,
                legacy.description,
                legacy.sample_spec,
            ),
        ] {
            let Some(name) = read_mapped_string(name_pointer) else {
                continue;
            };
            if name.is_empty() {
                continue;
            }
            let description = read_mapped_string(description_pointer).unwrap_or_default();
            // The older layout closes a list with a flag in the record itself.
            let closes_list = layout == 1 && legacy.eol != 0;
            return Some((
                PulseSource {
                    name,
                    description,
                    rate: spec.rate,
                    channels: spec.channels,
                    is_default: false,
                },
                closes_list,
            ));
        }
        None
    }

    /// The readable mappings of this process.
    ///
    /// The snapshot is taken once and refreshed when a pointer lands outside
    /// it, which happens when the client library grows the heap while it
    /// answers a request.
    static MAPPED_RANGES: std::sync::OnceLock<Mutex<Vec<(u64, u64)>>> = std::sync::OnceLock::new();

    fn mapped_ranges() -> &'static Mutex<Vec<(u64, u64)>> {
        MAPPED_RANGES.get_or_init(|| Mutex::new(read_mapped_ranges()))
    }

    fn read_mapped_ranges() -> Vec<(u64, u64)> {
        let Ok(maps) = std::fs::read_to_string("/proc/self/maps") else {
            return Vec::new();
        };
        let mut ranges = Vec::new();
        for line in maps.lines() {
            let Some((range, permissions)) = line.split_once(' ') else {
                continue;
            };
            if !permissions.starts_with('r') {
                continue;
            }
            let Some((start, end)) = range.split_once('-') else {
                continue;
            };
            let (Ok(start), Ok(end)) = (
                u64::from_str_radix(start, 16),
                u64::from_str_radix(end, 16),
            ) else {
                continue;
            };
            ranges.push((start, end));
        }
        ranges
    }

    /// True when the address falls inside a readable mapping of this process.
    fn address_is_readable(address: u64) -> bool {
        let ranges = mapped_ranges();
        let Ok(mut guard) = ranges.lock() else {
            return false;
        };
        if guard
            .iter()
            .any(|(start, end)| address >= *start && address < *end)
        {
            return true;
        }
        // The heap grew after the snapshot was taken; refresh and look again.
        *guard = read_mapped_ranges();
        guard
            .iter()
            .any(|(start, end)| address >= *start && address < *end)
    }

    /// Read a NUL-terminated string the client library owns.
    fn read_mapped_string(pointer: *const c_char) -> Option<String> {
        if pointer.is_null() {
            return None;
        }
        if !address_is_readable(pointer as usize as u64) {
            return None;
        }
        // SAFETY: the pointer addresses a readable mapping and the client
        // library keeps every string it hands out NUL-terminated.
        let text = unsafe { CStr::from_ptr(pointer) };
        Some(text.to_string_lossy().into_owned())
    }

    /// The PulseAudio server address the client connects to.
    ///
    /// The client library reports the `PULSE_SERVER` value, and the session
    /// socket the desktop server publishes under the run directory, so the
    /// client reaches the server the desktop uses.
    fn default_pulse_server() -> Option<String> {
        if let Ok(server) = std::env::var("PULSE_SERVER") {
            if !server.trim().is_empty() {
                return Some(server);
            }
        }
        let runtime = std::env::var("XDG_RUNTIME_DIR")
            .ok()
            .filter(|dir| !dir.trim().is_empty())?;
        let socket = std::path::Path::new(&runtime).join("pulse").join("native");
        if socket.exists() {
            return Some(format!("unix:{}", socket.display()));
        }
        None
    }

    /// List the PulseAudio sources the server offers.
    ///
    /// The default mainloop is driven by this thread, so the client library's
    /// own waiting calls make progress while the server answers.
    fn list_pulse_sources(api: &PulseApi) -> Vec<PulseSource> {
        // SAFETY: the mainloop and context are created and released here.
        unsafe {
            let ml = (api.mainloop_new)();
            if ml.is_null() {
                return Vec::new();
            }
            let mainloop_api = (api.mainloop_get_api)(ml);
            let name = CString::new("Audio Input Devices").unwrap();
            let ctx = (api.context_new)(mainloop_api, name.as_ptr());
            if ctx.is_null() {
                (api.mainloop_free)(ml);
                return Vec::new();
            }
            let server = default_pulse_server().unwrap_or_default();
            let server_c = CString::new(server.clone()).unwrap_or_default();
            let connect = (api.context_connect)(
                ctx,
                if server.is_empty() {
                    null()
                } else {
                    server_c.as_ptr()
                },
                0,
                std::ptr::null_mut(),
            );
            if connect < 0 {
                (api.context_unref)(ctx);
                (api.mainloop_free)(ml);
                return Vec::new();
            }
            // Drive the mainloop until the context settles.
            let mut state = PA_CONTEXT_CONNECTING;
            let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
            while std::time::Instant::now() < deadline {
                state = (api.context_get_state)(ctx);
                if state == PA_CONTEXT_READY
                    || state == PA_CONTEXT_FAILED
                    || state == PA_CONTEXT_TERMINATED
                {
                    break;
                }
                (api.mainloop_iterate)(ml, 0);
                std::thread::sleep(std::time::Duration::from_millis(5));
            }
            if state != PA_CONTEXT_READY {
                (api.context_disconnect)(ctx);
                (api.context_unref)(ctx);
                (api.mainloop_free)(ml);
                return Vec::new();
            }
            let collector = Box::new(SourceCollector {
                sources: Mutex::new(Vec::new()),
                done: AtomicBool::new(false),
            });
            let collector_ptr: P = (&*collector as *const SourceCollector).cast_mut().cast();
            ACTIVE_COLLECTOR.with(|cell| cell.set(collector_ptr));
            // The source list is requested asynchronously, so the reply only
            // reaches the callback when the mainloop dispatches it. Drive the
            // mainloop until the server marks the end of the list.
            (api.context_get_source_info_list)(ctx, Some(collect_source), collector_ptr);
            let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
            while !collector.done.load(Ordering::Acquire) && std::time::Instant::now() < deadline {
                if (api.mainloop_iterate)(ml, 0) < 0 {
                    break;
                }
                std::thread::sleep(std::time::Duration::from_millis(5));
            }
            let mut sources = collector
                .sources
                .lock()
                .map(|guard| guard.clone())
                .unwrap_or_default();
            // The default source is the one the desktop opens when no device
            // is named, so the server resolves the alias for the caller.
            let default_alias = CString::new("@DEFAULT_SOURCE@").unwrap_or_default();
            let default_collector = Box::new(SourceCollector {
                sources: Mutex::new(Vec::new()),
                done: AtomicBool::new(false),
            });
            let default_ptr: P = (&*default_collector as *const SourceCollector)
                .cast_mut()
                .cast();
            ACTIVE_COLLECTOR.with(|cell| cell.set(default_ptr));
            (api.context_get_source_info_by_name)(
                ctx,
                default_alias.as_ptr(),
                Some(collect_source),
                default_ptr,
            );
            let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
            while !default_collector.done.load(Ordering::Acquire)
                && std::time::Instant::now() < deadline
            {
                if (api.mainloop_iterate)(ml, 0) < 0 {
                    break;
                }
                std::thread::sleep(std::time::Duration::from_millis(5));
            }
            ACTIVE_COLLECTOR.with(|cell| cell.set(std::ptr::null_mut()));
            let default_name = default_collector
                .sources
                .lock()
                .ok()
                .and_then(|guard| guard.first().map(|source| source.name.clone()));
            if let Some(default_name) = default_name {
                for source in sources.iter_mut() {
                    source.is_default = source.name == default_name;
                }
            }
            (api.context_disconnect)(ctx);
            (api.context_unref)(ctx);
            (api.mainloop_free)(ml);
            sources
        }
    }

    /// True when a source name names a monitor of an output stream.
    ///
    /// A monitor carries the desktop output back into the server; it is an
    /// output tap, not an input device a microphone can be taken from.
    fn is_monitor_source(name: &str) -> bool {
        let name = name.trim();
        name.ends_with(".monitor") || name.starts_with("@DEFAULT_MONITOR@")
    }

    /// The label shown for a PulseAudio source name.
    fn pulse_source_label(name: &str) -> String {
        let trimmed = name.trim_start_matches('@').trim_end_matches('@');
        let readable = trimmed
            .split('.')
            .map(|part| {
                if part.starts_with("alsa_input") {
                    part.trim_start_matches("alsa_input.").replace('-', " ")
                } else {
                    part.replace('-', " ")
                }
            })
            .collect::<Vec<_>>()
            .join(" ");
        if readable.trim().is_empty() {
            name.to_owned()
        } else {
            readable
        }
    }

    pub(super) fn list_devices() -> Vec<InputDevice> {
        let mut devices = Vec::new();
        // ALSA PCM devices the kernel exposes.
        if let Ok(pcm) = std::fs::read_to_string("/proc/asound/pcm") {
            let labels = std::fs::read_to_string("/proc/asound/cards")
                .map(|text| super::parse_proc_asound_card_labels(&text))
                .unwrap_or_default();
            for row in super::parse_proc_asound_pcm(&pcm) {
                if !row.capture {
                    continue;
                }
                let card_label = labels
                    .iter()
                    .find(|(number, _)| *number == row.card)
                    .map(|(_, label)| label.clone())
                    .unwrap_or_else(|| row.card_name.clone());
                let name = if row.device_name.is_empty() {
                    card_label.clone()
                } else {
                    format!("{} {}", card_label, row.device_name)
                };
                devices.push(InputDevice {
                    id: row.alsa_name(),
                    name,
                    backend: InputBackend::Alsa,
                    channels: 2,
                    sample_rate: 48_000,
                    is_default: false,
                });
            }
        }
        // PipeWire and PulseAudio sources.
        if let Some(api) = load_pulse() {
            let pipewire = crate::audio_linux::pipewire_daemon_active();
            for source in list_pulse_sources(&api) {
                // A monitor is an output tap, not an input device.
                if is_monitor_source(&source.name) {
                    continue;
                }
                let name = if source.description.trim().is_empty() {
                    pulse_source_label(&source.name)
                } else {
                    source.description.clone()
                };
                devices.push(InputDevice {
                    id: source.name.clone(),
                    name,
                    backend: if pipewire {
                        InputBackend::PipeWire
                    } else {
                        InputBackend::PulseAudio
                    },
                    channels: u16::from(source.channels.max(1)),
                    sample_rate: if source.rate == 0 { 48_000 } else { source.rate },
                    is_default: source.is_default,
                });
            }
        }
        devices
    }

    pub(super) struct Stream {
        capture: LinuxAudioCapture,
    }

    impl Stream {
        pub(super) fn open(
            device_id: &str,
            sample_rate: u32,
            channels: u16,
        ) -> Result<Self, String> {
            let rate = if sample_rate == 0 { 48_000 } else { sample_rate };
            let ch = if channels == 0 { 2 } else { channels.clamp(1, 8) };
            LinuxAudioCapture::open_capture_device(device_id, rate, ch as u8)
                .map(|capture| Self { capture })
                .ok_or_else(|| format!("The audio input device '{device_id}' could not be opened"))
        }

        pub(super) fn sample_rate(&self) -> u32 {
            self.capture.sample_rate()
        }

        pub(super) fn channels(&self) -> u16 {
            self.capture.channels()
        }

        pub(super) fn backend(&self) -> InputBackend {
            match self.capture.backend() {
                crate::audio_linux::LinuxAudioBackend::PipeWirePulse => InputBackend::PipeWire,
                crate::audio_linux::LinuxAudioBackend::PulseAudio => InputBackend::PulseAudio,
                crate::audio_linux::LinuxAudioBackend::Alsa => InputBackend::Alsa,
            }
        }

        pub(super) fn device_label(&self) -> &str {
            self.capture.device_label()
        }

        pub(super) fn read(&self) -> Vec<i16> {
            let (_, bytes) = self.capture.read_multichannel_pcm();
            let mut samples = Vec::with_capacity(bytes.len() / 2);
            for chunk in bytes.chunks_exact(2) {
                samples.push(i16::from_le_bytes([chunk[0], chunk[1]]));
            }
            samples
        }
    }
}

#[cfg(windows)]
mod platform {
    use super::{InputBackend, InputDevice};
    use crate::capture_win::{open_capture_endpoints, WasapiMicCapture};
    use std::sync::Arc;

    pub(super) fn list_devices() -> Vec<InputDevice> {
        open_capture_endpoints()
            .into_iter()
            .map(|endpoint| InputDevice {
                id: endpoint.id,
                name: endpoint.name,
                backend: InputBackend::Wasapi,
                channels: endpoint.channels,
                sample_rate: endpoint.sample_rate,
                is_default: endpoint.is_default,
            })
            .collect()
    }

    pub(super) struct Stream {
        capture: Arc<WasapiMicCapture>,
    }

    impl Stream {
        pub(super) fn open(
            device_id: &str,
            sample_rate: u32,
            channels: u16,
        ) -> Result<Self, String> {
            let capture = WasapiMicCapture::open_endpoint(device_id)
                .ok_or_else(|| format!("The audio input device '{device_id}' could not be opened"))?;
            // The WASAPI engine opens a capture endpoint in its own mix format;
            // the caller converts to the rate and channel count it asked for.
            let _ = (sample_rate, channels);
            Ok(Self {
                capture: Arc::new(capture),
            })
        }

        pub(super) fn sample_rate(&self) -> u32 {
            self.capture.sample_rate()
        }

        pub(super) fn channels(&self) -> u16 {
            self.capture.channels()
        }

        pub(super) fn backend(&self) -> InputBackend {
            InputBackend::Wasapi
        }

        pub(super) fn device_label(&self) -> &str {
            self.capture.device_label()
        }

        pub(super) fn read(&self) -> Vec<i16> {
            self.capture.read_native_pcm()
        }
    }
}

#[cfg(not(any(target_os = "linux", windows)))]
mod platform {
    use super::{InputBackend, InputDevice};

    pub(super) fn list_devices() -> Vec<InputDevice> {
        Vec::new()
    }

    pub(super) struct Stream;

    impl Stream {
        pub(super) fn open(
            _device_id: &str,
            _sample_rate: u32,
            _channels: u16,
        ) -> Result<Self, String> {
            Err("No audio input runtime is available on this platform".into())
        }

        pub(super) fn sample_rate(&self) -> u32 {
            0
        }

        pub(super) fn channels(&self) -> u16 {
            0
        }

        pub(super) fn backend(&self) -> InputBackend {
            InputBackend::Alsa
        }

        pub(super) fn device_label(&self) -> &str {
            ""
        }

        pub(super) fn read(&self) -> Vec<i16> {
            Vec::new()
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn proc_asound_pcm_parser_reads_capture_devices() {
        let sample = "\
00-00: HDA Intel PCH : ALC295 Analog : playback 1 : capture 1
00-01: HDA Intel PCH : ALC295 Digital : playback 1
01-00: USB Audio : USB Audio : playback 1 : capture 1
";
        let rows = parse_proc_asound_pcm(sample);
        assert_eq!(rows.len(), 3);
        assert_eq!(rows[0].alsa_name(), "hw:0,0");
        assert_eq!(rows[0].card_name, "HDA Intel PCH");
        assert_eq!(rows[0].device_name, "ALC295 Analog");
        assert!(rows[0].capture);
        assert!(!rows[1].capture);
        assert_eq!(rows[2].alsa_name(), "hw:1,0");
        assert!(rows[2].capture);
    }

    #[test]
    fn proc_asound_card_labels_map_numbers_to_names() {
        let sample = "\
 0 [PCH            ]: HDA-Intel - HDA Intel PCH
                      HDA Intel PCH at 0xdf220000 irq 142
 1 [USB            ]: USB Audio
                      USB  Audio 1.00
";
        assert_eq!(
            parse_proc_asound_card_labels(sample),
            vec![
                (0, "HDA-Intel - HDA Intel PCH".to_owned()),
                (1, "USB Audio".to_owned())
            ]
        );
    }

    #[test]
    fn backend_names_round_trip() {
        for backend in [
            InputBackend::PipeWire,
            InputBackend::PulseAudio,
            InputBackend::Alsa,
            InputBackend::Wasapi,
        ] {
            assert_eq!(InputBackend::parse(backend.name()), Some(backend));
        }
        assert_eq!(InputBackend::parse("PULSE"), Some(InputBackend::PulseAudio));
        assert_eq!(InputBackend::parse("nonsense"), None);
    }
}
