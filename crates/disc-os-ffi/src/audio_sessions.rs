// SPDX-License-Identifier: LicenseRef-MITNC-1.0
//! Process loopback and playback sessions. COM objects never leave their
//! owning apartment. A consumer can move or stop a capture on any thread.

use std::collections::{BTreeMap, BTreeSet};

#[cfg(windows)]
pub use platform::{enumerate_sessions, process_tree, windows, MuteGuard, PerAppCapture};

type Result<T> = std::result::Result<T, String>;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Mode {
    Single,
    Tree,
    Exclude,
}

impl Mode {
    fn parse(pid: u32, mode: &str) -> Result<Self> {
        if pid == 0 {
            return Err("Process loopback requires a nonzero PID".into());
        }
        match mode {
            "single_pid" => Ok(Self::Single),
            "include_tree" => Ok(Self::Tree),
            "exclude_from_system_mix" => Ok(Self::Exclude),
            _ => Err(format!("Unknown process loopback mode {mode:?}")),
        }
    }
}

// AUDIOCLIENT_ACTIVATION_PARAMS with the process loopback union arm.
#[repr(C)]
struct Activation {
    activation_type: u32,
    target_pid: u32,
    process_loopback_mode: u32,
}

impl Activation {
    fn new(pid: u32, mode: Mode) -> Self {
        const AUDIOCLIENT_ACTIVATION_TYPE_PROCESS_LOOPBACK: u32 = 1;
        const PROCESS_LOOPBACK_MODE_INCLUDE_TARGET_PROCESS_TREE: u32 = 0;
        const PROCESS_LOOPBACK_MODE_EXCLUDE_TARGET_PROCESS_TREE: u32 = 1;
        Self {
            activation_type: AUDIOCLIENT_ACTIVATION_TYPE_PROCESS_LOOPBACK,
            target_pid: pid,
            process_loopback_mode: match mode {
                Mode::Exclude => PROCESS_LOOPBACK_MODE_EXCLUDE_TARGET_PROCESS_TREE,
                Mode::Tree | Mode::Single => PROCESS_LOOPBACK_MODE_INCLUDE_TARGET_PROCESS_TREE,
            },
        }
    }
}

// PROPVARIANT, VT_BLOB. The pointer follows the allocator ABI's alignment,
// including the padding after cbSize on both 64-bit architectures.
#[repr(C)]
struct Blob {
    vt: u16,
    reserved: [u16; 3],
    size: u32,
    data: *const Activation,
}

impl Blob {
    fn new(params: &Activation) -> Self {
        Self {
            vt: 65, // VT_BLOB
            reserved: [0; 3],
            size: std::mem::size_of::<Activation>() as u32,
            data: params,
        }
    }
}

type Processes = BTreeMap<u32, (u32, String)>;

fn descendants(root: u32, processes: &Processes) -> Vec<u32> {
    let mut children = BTreeMap::<u32, Vec<u32>>::new();
    for (&pid, &(parent, _)) in processes {
        if pid != 0 {
            children.entry(parent).or_default().push(pid);
        }
    }
    let mut visited = BTreeSet::from([root]);
    let mut tree = vec![root];
    let mut index = 0;
    while index < tree.len() {
        if let Some(next) = children.get(&tree[index]) {
            tree.extend(next.iter().copied().filter(|pid| visited.insert(*pid)));
        }
        index += 1;
    }
    tree
}

// WASAPI exposes only tree filters. Single-PID capture is limited to a
// monitored leaf. Refuse any known child rather than publishing mixed audio.
// A child born and exited entirely between snapshots cannot be observed.
fn isolated(pid: u32, found: bool, child: bool) -> Result<()> {
    if !found || child {
        return Err(format!(
            "WASAPI cannot isolate process {pid}. Use include_tree to capture it and its children."
        ));
    }
    Ok(())
}

#[derive(Default)]
struct Pending {
    samples: Vec<f32>,
    failure: Option<String>,
}

impl Pending {
    fn append(
        &mut self,
        frames: u32,
        channels: u16,
        samples: Option<&[f32]>,
        limit: Option<usize>,
    ) -> Result<()> {
        let count = (frames as usize)
            .checked_mul(usize::from(channels))
            .ok_or("Audio sample count overflow")?;
        let total = self
            .samples
            .len()
            .checked_add(count)
            .ok_or("Audio queue length overflow")?;
        if limit.is_some_and(|budget| total > budget) {
            return Err("Process audio queue exceeded its sample budget".into());
        }
        if samples.is_some_and(|s| s.len() != count || s.iter().any(|x| !x.is_finite())) {
            return Err("Invalid process audio packet".into());
        }
        self.samples
            .try_reserve_exact(count)
            .map_err(|e| format!("Cannot reserve process audio samples: {e}"))?;
        match samples {
            Some(data) => self.samples.extend_from_slice(data),
            None => self.samples.resize(total, 0.0), // AUDCLNT_BUFFERFLAGS_SILENT only.
        }
        Ok(())
    }

    fn drain(&mut self) -> Result<Vec<f32>> {
        if let Some(error) = &self.failure {
            return Err(error.clone());
        }
        Ok(std::mem::take(&mut self.samples))
    }
}

#[cfg(windows)]
mod platform {
    use super::*;
    use crate::{
        capture_devices::enumerate_windows,
        capture_win::{
            audio_capture_service, audio_endpoints, ck, g, vcall, CoInitializeEx, CoTaskMemFree,
            CoUninitialize, Com, WaveFormatEx, WaveFormatExtensible, AUDCLNT_SHAREMODE_SHARED,
            AUDCLNT_STREAMFLAGS_LOOPBACK, G, H, IID_IAUDIO_CLIENT, P,
        },
        pipewire_audio::{
            channel_map_wave_mask, default_channel_map, AudioSession, CaptureFormat,
            MAX_AUDIO_CHANNELS,
        },
        platform_win::wide,
    };
    use std::{
        io,
        mem::size_of,
        os::windows::io::{AsRawHandle, FromRawHandle, OwnedHandle},
        ptr::{null, null_mut},
        sync::{
            atomic::{AtomicBool, AtomicU32, Ordering},
            mpsc::{sync_channel, SyncSender},
            Arc, Mutex, TryLockError,
        },
        thread::{self, JoinHandle},
        time::Duration,
    };

    #[repr(C)]
    struct ProcessEntry {
        size: u32,
        usage: u32,
        pid: u32,
        heap_id: usize,
        module_id: u32,
        threads: u32,
        parent: u32,
        priority: i32,
        flags: u32,
        executable: [u16; 260],
    }

    #[link(name = "kernel32")]
    extern "system" {
        fn CreateToolhelp32Snapshot(flags: u32, pid: u32) -> P;
        fn Process32FirstW(snapshot: P, entry: *mut ProcessEntry) -> i32;
        fn Process32NextW(snapshot: P, entry: *mut ProcessEntry) -> i32;
        fn OpenProcess(access: u32, inherit: i32, pid: u32) -> P;
        fn CreateEventW(attrs: P, manual_reset: i32, init_state: i32, name: *const u16) -> P;
        fn SetEvent(handle: P) -> i32;
        fn WaitForSingleObject(handle: P, ms: u32) -> u32;
        fn WaitForMultipleObjects(count: u32, handles: *const P, all: i32, ms: u32) -> u32;
    }

    #[link(name = "user32")]
    extern "system" {
        fn GetClassNameW(hwnd: H, text: *mut u16, capacity: i32) -> i32;
        fn GetWindowTextLengthW(hwnd: H) -> i32;
        fn GetWindowTextW(hwnd: H, text: *mut u16, capacity: i32) -> i32;
    }

    #[link(name = "mmdevapi")]
    extern "system" {
        fn ActivateAudioInterfaceAsync(
            path: *const u16,
            iid: *const G,
            params: *mut Blob,
            callback: P,
            operation: *mut P,
        ) -> i32;
    }

    fn last_error(operation: &str) -> String {
        format!("{operation}: {}", io::Error::last_os_error())
    }

    fn visit_processes(mut visit: impl FnMut(&ProcessEntry)) -> Result<()> {
        // SAFETY: TH32CS_SNAPPROCESS returns an owned snapshot or INVALID_HANDLE_VALUE.
        let raw = unsafe { CreateToolhelp32Snapshot(2, 0) };
        if raw as isize == -1 {
            return Err(last_error("Process snapshot"));
        }
        // SAFETY: the snapshot is valid and moved into the sole owning handle.
        let snapshot = unsafe { OwnedHandle::from_raw_handle(raw) };
        // SAFETY: PROCESSENTRY32W consists entirely of zero-valid integer fields.
        let mut entry: ProcessEntry = unsafe { std::mem::zeroed() };
        entry.size = size_of::<ProcessEntry>() as u32;
        // SAFETY: the snapshot is live and entry has the required size and layout.
        unsafe {
            if Process32FirstW(snapshot.as_raw_handle(), &mut entry) == 0 {
                return Err(last_error("Process32FirstW"));
            }
            loop {
                visit(&entry);
                if Process32NextW(snapshot.as_raw_handle(), &mut entry) == 0 {
                    let error = io::Error::last_os_error();
                    if error.raw_os_error() != Some(18) {
                        // ERROR_NO_MORE_FILES
                        return Err(format!("Process32NextW: {error}"));
                    }
                    break;
                }
            }
        }
        Ok(())
    }

    fn processes() -> Result<Processes> {
        let mut result = Processes::new();
        visit_processes(|entry| {
            let end = entry
                .executable
                .iter()
                .position(|c| *c == 0)
                .unwrap_or(entry.executable.len());
            result.insert(
                entry.pid,
                (
                    entry.parent,
                    String::from_utf16_lossy(&entry.executable[..end]),
                ),
            );
        })?;
        Ok(result)
    }

    /// A display snapshot only. The audio service tracks live descendants itself.
    pub fn process_tree(root: u32) -> Vec<u32> {
        processes()
            .map(|table| descendants(root, &table))
            .unwrap_or_default()
    }

    /// Visible top-level windows, with a basename suitable for matching a restart.
    pub fn windows() -> Vec<(u32, String, String, String)> {
        let table = processes().unwrap_or_default();
        enumerate_windows()
            .into_iter()
            .filter_map(|window| {
                if window.pid == 0 {
                    return None;
                }
                let hwnd = window.id as H;
                let mut class = [0u16; 256];
                // SAFETY: the window may have closed. Each query then returns zero.
                let length = unsafe { GetClassNameW(hwnd, class.as_mut_ptr(), class.len() as i32) };
                let class = String::from_utf16_lossy(&class[..length.max(0) as usize]);
                let mut title = window.title;
                if title.encode_utf16().count() >= 255 {
                    // SAFETY: a valid buffer length is passed even if the title changes.
                    let size = unsafe { GetWindowTextLengthW(hwnd) }.checked_add(1)?;
                    if size <= 0 {
                        return None;
                    }
                    let mut text = Vec::new();
                    text.try_reserve_exact(size as usize).ok()?;
                    text.resize(size as usize, 0);
                    // SAFETY: text holds size writable WCHARs.
                    let length = unsafe { GetWindowTextW(hwnd, text.as_mut_ptr(), size) };
                    if length <= 0 {
                        return None;
                    }
                    title = String::from_utf16_lossy(&text[..length as usize]);
                }
                let exe = table
                    .get(&window.pid)
                    .map(|(_, name)| name.clone())
                    .unwrap_or_default();
                Some((window.pid, title, class, exe))
            })
            .collect()
    }

    struct Apartment;

    impl Apartment {
        fn enter() -> Result<Self> {
            // SAFETY: initialize the current thread. If the UI already uses STA,
            // acquire a matching reference rather than changing the apartment.
            let hr = unsafe {
                let first = CoInitializeEx(null_mut(), 0);
                if first == 0x80010106_u32 as i32 {
                    CoInitializeEx(null_mut(), 2)
                } else {
                    first
                }
            };
            ck(hr, "Audio apartment")?;
            Ok(Self)
        }
    }

    impl Drop for Apartment {
        fn drop(&mut self) {
            // SAFETY: one successful CoInitializeEx, on this same thread.
            unsafe { CoUninitialize() };
        }
    }

    const IID_SESSION_MANAGER: G = g(0x77aa99a0_1bd6_484f_8bc7_2c654c9a9b6f);
    const IID_SESSION_CONTROL: G = g(0xbfb7ff88_7239_4fc9_8fa2_07c950be9c6d);
    const IID_ENDPOINT_VOLUME: G = g(0x5cdf2c82_841e_4546_9722_0cf74078229a);

    fn interface(name: &str, fetch: impl FnOnce(*mut P) -> i32) -> Result<Com> {
        let mut object = Com::default();
        ck(fetch(&mut object.0), name)?;
        if object.0.is_null() {
            return Err(format!("{name} returned no interface"));
        }
        Ok(object)
    }

    fn activate(device: &Com, iid: &G) -> Result<Com> {
        interface(
            "IMMDevice::Activate",
            |out| vcall!(device, 3, *const G => iid, u32 => 23, P => null_mut(), *mut P => out),
        )
    }

    fn task_string(name: &str, fetch: impl FnOnce(*mut *mut u16) -> i32) -> Result<Vec<u16>> {
        let mut ptr = null_mut();
        ck(fetch(&mut ptr), name)?;
        if ptr.is_null() {
            return Err(format!("{name} returned no string"));
        }
        // SAFETY: these COM getters allocate a NUL-terminated LPWSTR with
        // CoTaskMemAlloc. Copy including the terminator before releasing once.
        unsafe {
            let mut length = 0;
            while *ptr.add(length) != 0 {
                length += 1;
            }
            let result = std::slice::from_raw_parts(ptr, length + 1).to_vec();
            CoTaskMemFree(ptr);
            Ok(result)
        }
    }

    fn device_sessions(
        device: &Com,
        table: &Processes,
        sessions: &mut BTreeMap<u32, AudioSession>,
    ) -> Result<()> {
        let manager = activate(device, &IID_SESSION_MANAGER)?;
        let list = interface(
            "IAudioSessionManager2::GetSessionEnumerator",
            |out| vcall!(manager, 5, *mut P => out),
        )?;
        let mut count = 0i32;
        ck(
            vcall!(list, 3, *mut i32 => &mut count),
            "IAudioSessionEnumerator::GetCount",
        )?;
        for index in 0..count {
            // Sessions can disappear individually while the enumerator is live.
            let Ok(control) = interface(
                "IAudioSessionEnumerator::GetSession",
                |out| vcall!(list, 4, i32 => index, *mut P => out),
            ) else {
                continue;
            };
            let mut state = 0;
            if vcall!(control, 3, *mut i32 => &mut state) < 0 || state != 1 {
                continue; // AudioSessionStateActive
            }
            let Ok(info) = interface(
                "IAudioSessionControl2",
                |out| vcall!(control, 0, *const G => &IID_SESSION_CONTROL, *mut P => out),
            ) else {
                continue;
            };
            let mut pid = 0;
            if vcall!(info, 14, *mut u32 => &mut pid) < 0 || pid == 0 {
                continue;
            }
            sessions.entry(pid).or_insert_with(|| {
                let name = table
                    .get(&pid)
                    .map(|(_, exe)| exe.clone())
                    .filter(|exe| !exe.is_empty())
                    .unwrap_or_else(|| format!("Process {pid}"));
                let detail = task_string(
                    "IAudioSessionControl::GetDisplayName",
                    |out| vcall!(control, 4, *mut *mut u16 => out),
                )
                .ok()
                .filter(|s| s.len() > 1)
                .map(|s| String::from_utf16_lossy(&s[..s.len() - 1]))
                .unwrap_or_else(|| name.clone());
                AudioSession {
                    pid,
                    name,
                    node_id: pid,
                    detail,
                    sample_rate: 0,
                    channels: 0,
                    channel_map: Vec::new(),
                }
            });
        }
        Ok(())
    }

    /// List active render processes on every endpoint, including non-default outputs.
    pub fn enumerate_sessions() -> Result<Vec<AudioSession>> {
        let _apartment = Apartment::enter()?;
        let enumerator = audio_endpoints()?;
        let collection = interface(
            "IMMDeviceEnumerator::EnumAudioEndpoints",
            |out| vcall!(enumerator, 3, u32 => 0, u32 => 1, *mut P => out),
        )?;
        let mut count = 0;
        ck(
            vcall!(collection, 3, *mut u32 => &mut count),
            "IMMDeviceCollection::GetCount",
        )?;
        let table = processes().unwrap_or_default();
        let mut sessions = BTreeMap::new();
        let mut first_error = None;
        let mut scanned = false;
        for i in 0..count {
            let result = interface(
                "IMMDeviceCollection::Item",
                |out| vcall!(collection, 4, u32 => i, *mut P => out),
            )
            .and_then(|device| device_sessions(&device, &table, &mut sessions));
            match result {
                Ok(()) => scanned = true,
                Err(error) => {
                    first_error.get_or_insert(error);
                }
            }
        }
        if !scanned {
            if let Some(error) = first_error {
                return Err(error);
            }
        }
        Ok(sessions.into_values().collect())
    }

    // One lease per capture. The last release restores the original device,
    // even when another output has become the default in the meantime.
    struct MuteState {
        leases: usize,
        original: bool,
    }

    static MUTED: Mutex<BTreeMap<Vec<u16>, MuteState>> = Mutex::new(BTreeMap::new());

    pub struct MuteGuard {
        device_id: Mutex<Option<Vec<u16>>>,
        previous: bool,
    }

    fn set_mute(volume: &Com, muted: bool) -> Result<()> {
        ck(
            vcall!(volume, 14, i32 => i32::from(muted), *const G => null()),
            "IAudioEndpointVolume::SetMute",
        )
    }

    impl MuteGuard {
        pub fn mute_default_speakers() -> Result<(Self, bool)> {
            let _apartment = Apartment::enter()?;
            let enumerator = audio_endpoints()?;
            let device = interface(
                "IMMDeviceEnumerator::GetDefaultAudioEndpoint",
                |out| vcall!(enumerator, 4, u32 => 0, u32 => 0, *mut P => out),
            )?;
            let id = task_string(
                "IMMDevice::GetId",
                |out| vcall!(device, 5, *mut *mut u16 => out),
            )?;
            let volume = activate(&device, &IID_ENDPOINT_VOLUME)?;
            let mut muted = MUTED.lock().unwrap_or_else(|e| e.into_inner());
            let mut prior = 0;
            ck(
                vcall!(volume, 15, *mut i32 => &mut prior),
                "IAudioEndpointVolume::GetMute",
            )?;
            let previous = prior != 0;
            if !previous {
                set_mute(&volume, true)?;
            }
            let state = muted.entry(id.clone()).or_insert(MuteState {
                leases: 0,
                original: previous,
            });
            state.leases += 1;
            Ok((
                Self {
                    device_id: Mutex::new(Some(id)),
                    previous,
                },
                previous,
            ))
        }

        pub fn previous_mute(&self) -> bool {
            self.previous
        }

        pub fn try_restore(&self) -> Result<()> {
            let mut held = self.device_id.lock().unwrap_or_else(|e| e.into_inner());
            let Some(id) = held.as_ref() else {
                return Ok(());
            };
            let mut muted = MUTED.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(state) = muted.get_mut(id) {
                if state.leases > 1 {
                    state.leases -= 1;
                } else {
                    let _apartment = Apartment::enter()?;
                    let enumerator = audio_endpoints()?;
                    let device = interface(
                        "IMMDeviceEnumerator::GetDevice",
                        |out| vcall!(enumerator, 5, *const u16 => id.as_ptr(), *mut P => out),
                    )?;
                    set_mute(&activate(&device, &IID_ENDPOINT_VOLUME)?, state.original)?;
                    muted.remove(id);
                }
            }
            *held = None;
            Ok(())
        }

        pub fn restore(&self) {
            let _ = self.try_restore();
        }
    }

    impl Drop for MuteGuard {
        fn drop(&mut self) {
            if self.try_restore().is_err() {
                // The device may be unplugged. Do not leave a phantom owner
                // that would prevent a later capture from restoring it.
                let held = self.device_id.get_mut().unwrap_or_else(|e| e.into_inner());
                if let Some(id) = held.take() {
                    let mut muted = MUTED.lock().unwrap_or_else(|e| e.into_inner());
                    if let Some(state) = muted.get_mut(&id) {
                        state.leases -= 1;
                    }
                }
            }
        }
    }

    // IActivateAudioInterfaceCompletionHandler. The callback is agile and only
    // publishes readiness. GetActivateResult and all client calls stay on the
    // worker. The OS holds a reference across asynchronous completion, even
    // when a caller has already timed out and released its local references.
    #[repr(C)]
    struct CallbackTable {
        query: unsafe extern "system" fn(P, *const G, *mut P) -> i32,
        add_ref: unsafe extern "system" fn(P) -> u32,
        release: unsafe extern "system" fn(P) -> u32,
        complete: unsafe extern "system" fn(P, P) -> i32,
    }

    #[repr(C)]
    struct Callback {
        table: &'static CallbackTable,
        refs: AtomicU32,
        signal: SyncSender<()>,
    }

    const IID_UNKNOWN: G = g(0x00000000_0000_0000_c000_000000000046);
    const IID_AGILE: G = g(0x94ea2b94_e9cc_49e0_c0ff_ee64ca8f5b90);
    const IID_COMPLETION: G = g(0x41d949ab_9862_444a_80f6_c261334da5eb);

    unsafe extern "system" fn query(this: P, iid: *const G, out: *mut P) -> i32 {
        if out.is_null() || iid.is_null() {
            return 0x80004003_u32 as i32;
        }
        // SAFETY: COM supplies the interface's live this pointer, a REFIID
        // and a writable result slot. All supported interfaces share IUnknown.
        unsafe {
            *out = null_mut();
            if !matches!(*iid, IID_UNKNOWN | IID_AGILE | IID_COMPLETION) {
                return 0x80004002_u32 as i32;
            }
            add_ref(this);
            *out = this;
        }
        0
    }

    unsafe extern "system" fn add_ref(this: P) -> u32 {
        // SAFETY: the caller owns a live reference for this call.
        let callback = unsafe { &*this.cast::<Callback>() };
        callback.refs.fetch_add(1, Ordering::Relaxed) + 1
    }

    unsafe extern "system" fn release(this: P) -> u32 {
        // SAFETY: only the last reference reconstructs the original Box.
        let refs = unsafe {
            (*this.cast::<Callback>())
                .refs
                .fetch_sub(1, Ordering::AcqRel)
        };
        if refs == 1 {
            // SAFETY: no further calls can start without a reference.
            drop(unsafe { Box::from_raw(this.cast::<Callback>()) });
        }
        refs - 1
    }

    unsafe extern "system" fn complete(this: P, _: P) -> i32 {
        // SAFETY: the system holds a reference for the duration of this callback.
        let callback = unsafe { &*this.cast::<Callback>() };
        let _ = callback.signal.try_send(());
        0
    }

    static CALLBACK: CallbackTable = CallbackTable {
        query,
        add_ref,
        release,
        complete,
    };

    fn loopback_client(pid: u32, mode: Mode) -> Result<Com> {
        let (signal, completion) = sync_channel(1);
        let callback = Com(Box::into_raw(Box::new(Callback {
            table: &CALLBACK,
            refs: AtomicU32::new(1),
            signal,
        }))
        .cast());
        let params = Activation::new(pid, mode);
        let mut blob = Blob::new(&params);
        let path = wide(r"VAD\Process_Loopback");
        let operation = interface("ActivateAudioInterfaceAsync (process loopback)", |out| {
            // SAFETY: path and PROPVARIANT contain the live activation data,
            // the COM handler starts with one owned reference and out is valid.
            unsafe {
                ActivateAudioInterfaceAsync(
                    path.as_ptr(),
                    &IID_IAUDIO_CLIENT,
                    &mut blob,
                    callback.0,
                    out,
                )
            }
        })?;
        completion
            .recv_timeout(Duration::from_secs(10))
            .map_err(|e| format!("Process loopback activation did not finish: {e}"))?;
        let mut status = -1;
        let mut unknown = Com::default();
        ck(
            vcall!(operation, 3, *mut i32 => &mut status, *mut P => &mut unknown.0),
            "IActivateAudioInterfaceAsyncOperation::GetActivateResult",
        )?;
        ck(status, "Process loopback activation")?;
        if unknown.0.is_null() {
            return Err("Process loopback returned no audio client".into());
        }
        interface(
            "Process loopback IAudioClient",
            |out| vcall!(unknown, 0, *const G => &IID_IAUDIO_CLIENT, *mut P => out),
        )
    }

    fn event(manual: bool) -> Result<OwnedHandle> {
        // SAFETY: unnamed event with default security and an initial nonsignalled state.
        let raw = unsafe { CreateEventW(null_mut(), i32::from(manual), 0, null()) };
        if raw.is_null() {
            return Err(last_error("Audio event"));
        }
        // SAFETY: CreateEventW returned a new, uniquely owned handle.
        Ok(unsafe { OwnedHandle::from_raw_handle(raw) })
    }

    struct Target {
        process: OwnedHandle,
        pid: u32,
        mode: Mode,
        isolation_lost: AtomicBool,
    }

    impl Target {
        fn open(pid: u32, mode: Mode) -> Result<Self> {
            const SYNCHRONIZE: u32 = 0x0010_0000;
            // SAFETY: request only process wait rights.
            let raw = unsafe { OpenProcess(SYNCHRONIZE, 0, pid) };
            if raw.is_null() {
                return Err(last_error("Cannot monitor the target audio process"));
            }
            // SAFETY: OpenProcess returned a new, uniquely owned handle.
            let process = unsafe { OwnedHandle::from_raw_handle(raw) };
            let target = Self {
                process,
                pid,
                mode,
                isolation_lost: AtomicBool::new(false),
            };
            target.validate()?;
            Ok(target)
        }

        fn validate(&self) -> Result<()> {
            // SAFETY: the process handle stays open through this nonblocking query.
            match unsafe { WaitForSingleObject(self.process.as_raw_handle(), 0) } {
                258 => (),
                0 => return Err(format!("Audio process {} exited", self.pid)),
                _ => return Err(last_error("Audio process status")),
            }
            if self.mode == Mode::Single {
                let mut found = false;
                let mut child = false;
                let check = visit_processes(|entry| {
                    found |= entry.pid == self.pid;
                    child |= entry.parent == self.pid;
                })
                .and_then(|_| isolated(self.pid, found, child));
                // A child observed by either the capture worker or consumer
                // invalidates this stream permanently, even if it soon exits.
                if let Err(error) = check {
                    self.isolation_lost.store(true, Ordering::Release);
                    return Err(error);
                }
                if self.isolation_lost.load(Ordering::Acquire) {
                    return Err("Process audio lost single_pid isolation".into());
                }
            }
            Ok(())
        }
    }

    struct Stream {
        capture: Com,
        client: Com,
        available: OwnedHandle,
        target: Arc<Target>,
        channels: u16,
        started: bool,
        first: bool,
    }

    impl Stream {
        fn start(
            target: Arc<Target>,
            sample_rate: u32,
            channels: u16,
            channel_mask: u32,
        ) -> Result<Self> {
            const AUDCLNT_STREAMFLAGS_EVENTCALLBACK: u32 = 0x0004_0000;
            const AUDCLNT_STREAMFLAGS_AUTOCONVERTPCM: u32 = 0x8000_0000;
            let flags = AUDCLNT_STREAMFLAGS_LOOPBACK
                | AUDCLNT_STREAMFLAGS_EVENTCALLBACK
                | AUDCLNT_STREAMFLAGS_AUTOCONVERTPCM;
            let available = event(false)?;
            let client = loopback_client(target.pid, target.mode)?;
            // The virtual process device doesn't expose GetMixFormat. Negotiate
            // the requested PCM float format (extensible for multichannel).
            if channels > 2 {
                let format = WaveFormatExtensible::pcm_float(sample_rate, channels, channel_mask);
                ck(
                    vcall!(client, 3, u32 => AUDCLNT_SHAREMODE_SHARED, u32 => flags,
                    i64 => 0, i64 => 0, *const WaveFormatExtensible => &format, *const G => null()),
                    "Process loopback IAudioClient::Initialize",
                )?;
            } else {
                let format = WaveFormatEx::pcm_float(sample_rate, channels);
                ck(
                    vcall!(client, 3, u32 => AUDCLNT_SHAREMODE_SHARED, u32 => flags,
                    i64 => 0, i64 => 0, *const WaveFormatEx => &format, *const G => null()),
                    "Process loopback IAudioClient::Initialize",
                )?;
            }
            ck(
                vcall!(client, 13, P => available.as_raw_handle()),
                "IAudioClient::SetEventHandle",
            )?;
            let capture = audio_capture_service(&client)?;
            target.validate()?;
            let mut stream = Self {
                capture,
                client,
                available,
                target,
                channels,
                started: false,
                first: true,
            };
            ck(
                vcall!(stream.client, 10),
                "Process loopback IAudioClient::Start",
            )?;
            stream.started = true;
            Ok(stream)
        }

        fn packet(&mut self, queue: &Mutex<Pending>, limit: Option<usize>) -> Result<bool> {
            let mut data: P = null_mut();
            let mut frames = 0;
            let mut flags = 0;
            ck(
                vcall!(self.capture, 3, *mut P => &mut data, *mut u32 => &mut frames,
                *mut u32 => &mut flags, *mut u64 => null_mut(), *mut u64 => null_mut()),
                "Process loopback IAudioCaptureClient::GetBuffer",
            )?;
            if frames == 0 {
                return Ok(false);
            }
            // Hold the queue lock through ReleaseBuffer. No packet is visible
            // before both isolation and the audio service acknowledge it.
            let mut pending = queue.lock().unwrap_or_else(|e| e.into_inner());
            let result = (|| {
                if flags & 1 != 0 && !self.first {
                    return Err("Process loopback lost audio frames".into());
                }
                let samples = if flags & 2 != 0 {
                    None
                } else {
                    if data.is_null() || !data.cast::<f32>().is_aligned() {
                        return Err("Process loopback returned invalid sample data".into());
                    }
                    let len = (frames as usize)
                        .checked_mul(usize::from(self.channels))
                        .filter(|len| *len <= isize::MAX as usize / 4)
                        .ok_or("Invalid process loopback frame count")?;
                    // SAFETY: negotiated interleaved IEEE float, owned by WASAPI
                    // and valid for exactly this packet until ReleaseBuffer.
                    Some(unsafe { std::slice::from_raw_parts(data.cast::<f32>(), len) })
                };
                pending.append(frames, self.channels, samples, limit)
            })();
            let released = ck(
                vcall!(self.capture, 4, u32 => frames),
                "Process loopback IAudioCaptureClient::ReleaseBuffer",
            );
            // Check after collecting the entire packet, before publication.
            // Process traversal never holds the WASAPI buffer or the caller.
            if let Err(error) = result.and(released).and_then(|_| self.target.validate()) {
                pending.failure = Some(error.clone());
                return Err(error);
            }
            self.first = false;
            Ok(true)
        }

        fn run(
            &mut self,
            stop: &OwnedHandle,
            queue: &Mutex<Pending>,
            limit: Option<usize>,
        ) -> Result<()> {
            let waits = [
                stop.as_raw_handle(),
                self.target.process.as_raw_handle(),
                self.available.as_raw_handle(),
            ];
            loop {
                // SAFETY: all three handles remain owned until after the worker exits.
                // A timeout probes GetBuffer for service loss even without a callback.
                match unsafe { WaitForMultipleObjects(3, waits.as_ptr(), 0, 1000) } {
                    0 => return Ok(()),
                    1 => return Err(format!("Audio process {} exited", self.target.pid)),
                    2 | 258 => (),
                    _ => return Err(last_error("Process loopback wait")),
                }
                while self.packet(queue, limit)? {
                    // SAFETY: a manual reset event owned by the capture handle.
                    if unsafe { WaitForSingleObject(waits[0], 0) } == 0 {
                        return Ok(());
                    }
                }
            }
        }
    }

    impl Drop for Stream {
        fn drop(&mut self) {
            if self.started {
                let _ = vcall!(self.client, 11);
            }
        }
    }

    pub struct PerAppCapture {
        stop: Arc<OwnedHandle>,
        pending: Arc<Mutex<Pending>>,
        worker: Option<JoinHandle<Result<()>>>,
        target: Arc<Target>,
        sample_rate: u32,
        channels: u16,
        channel_map: Vec<String>,
    }

    impl PerAppCapture {
        /// Capture the included tree or the rest of the system mix. The
        /// single_pid mode accepts only monitored leaf processes. The OS
        /// cannot reveal descendants which live entirely between snapshots.
        pub fn open(pid: u32, mode: &str, sample_limit: Option<usize>) -> Result<Self> {
            Self::open_with_format(pid, mode, sample_limit, &CaptureFormat::default())
        }

        pub fn open_with_format(
            pid: u32,
            mode: &str,
            sample_limit: Option<usize>,
            requested: &CaptureFormat,
        ) -> Result<Self> {
            let mode = Mode::parse(pid, mode)?;
            let sample_rate = requested.sample_rate.unwrap_or(48_000);
            if sample_rate == 0 {
                return Err("Process audio sample_rate must be greater than zero".into());
            }
            let (channels, channel_map) = if !requested.channel_map.is_empty() {
                if requested.channel_map.len() > usize::from(MAX_AUDIO_CHANNELS) {
                    return Err(format!(
                        "Process audio channel_map supports at most {MAX_AUDIO_CHANNELS} channels"
                    ));
                }
                let ch = requested.channel_map.len() as u16;
                if requested.channels.is_some_and(|want| want != ch) {
                    return Err("Process audio channels does not match channel_map length".into());
                }
                (ch, requested.channel_map.clone())
            } else {
                let ch = requested.channels.unwrap_or(2);
                if !(1..=MAX_AUDIO_CHANNELS).contains(&ch) {
                    return Err(format!(
                        "Process audio channels must be between 1 and {MAX_AUDIO_CHANNELS}"
                    ));
                }
                (ch, default_channel_map(ch))
            };
            let channel_mask = channel_map_wave_mask(&channel_map);
            if sample_limit.is_some_and(|limit| limit < usize::from(channels)) {
                return Err("Process audio budget cannot hold a single audio frame".into());
            }
            let target = Arc::new(Target::open(pid, mode)?);
            let stop = Arc::new(event(true)?);
            let pending = Arc::new(Mutex::new(Pending::default()));
            let (ready, started) = sync_channel(1);
            let cancel = stop.clone();
            let queue = pending.clone();
            let source = target.clone();
            let worker = thread::Builder::new()
                .name("Audio input".into())
                .spawn(move || {
                    let _apartment = Apartment::enter()?;
                    let mut stream = Stream::start(source, sample_rate, channels, channel_mask)?;
                    ready
                        .send(())
                        .map_err(|_| "Process loopback startup cancelled")?;
                    let result = stream.run(&cancel, &queue, sample_limit);
                    if let Err(error) = &result {
                        queue.lock().unwrap_or_else(|e| e.into_inner()).failure =
                            Some(error.clone());
                    }
                    result
                })
                .map_err(|e| format!("Cannot start process audio worker: {e}"))?;
            if started.recv().is_err() {
                return Err(match worker.join() {
                    Ok(Err(error)) => error,
                    _ => "Process loopback worker failed during startup".into(),
                });
            }
            Ok(Self {
                stop,
                pending,
                worker: Some(worker),
                target,
                sample_rate,
                channels,
                channel_map,
            })
        }

        pub fn sample_rate(&self) -> u32 {
            self.sample_rate
        }

        pub fn channels(&self) -> u16 {
            self.channels
        }

        pub fn channel_map(&self) -> &[String] {
            &self.channel_map
        }

        /// Wait on the original process object so PID reuse cannot mask an exit.
        pub fn target_exited(&self) -> bool {
            // SAFETY: the handle belongs to the target and outlives this query.
            unsafe { WaitForSingleObject(self.target.process.as_raw_handle(), 0) == 0 }
        }

        /// Drain currently available interleaved stereo f32 at 48 kHz. Never
        /// wait for the next packet. A failed stream cannot masquerade as silence.
        pub fn read(&self) -> Result<Vec<f32>> {
            let mut pending = match self.pending.try_lock() {
                Ok(pending) => pending,
                Err(TryLockError::WouldBlock) => return Ok(Vec::new()),
                Err(TryLockError::Poisoned(_)) => return Err("Process audio queue failed".into()),
            };
            if pending.failure.is_none()
                && self.worker.as_ref().is_some_and(JoinHandle::is_finished)
            {
                pending.failure = Some("Process audio worker disconnected".into());
            }
            let samples = pending.drain()?;
            drop(pending);
            if self.target.mode == Mode::Single || !samples.is_empty() {
                if let Err(error) = self.target.validate() {
                    self.pending
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .failure = Some(error.clone());
                    self.cancel();
                    return Err(error);
                }
            }
            Ok(samples)
        }

        fn cancel(&self) {
            // SAFETY: the event is owned until after the worker joins.
            unsafe { SetEvent(self.stop.as_raw_handle()) };
        }
    }

    impl Drop for PerAppCapture {
        fn drop(&mut self) {
            self.cancel();
            if let Some(worker) = self.worker.take() {
                let _ = worker.join();
            }
        }
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        #[test]
        fn completion_survives_caller_release_and_delivers_a_single_notification() {
            let (signal, completion) = sync_channel(1);
            let callback = Com(Box::into_raw(Box::new(Callback {
                table: &CALLBACK,
                refs: AtomicU32::new(1),
                signal,
            }))
            .cast());
            for iid in [IID_UNKNOWN, IID_COMPLETION, IID_AGILE] {
                let object = interface(
                    "QueryInterface",
                    |out| vcall!(callback, 0, *const G => &iid, *mut P => out),
                )
                .unwrap();
                assert_eq!(object.0, callback.0);
            }
            let handler = interface(
                "QueryInterface",
                |out| vcall!(callback, 0, *const G => &IID_COMPLETION, *mut P => out),
            )
            .unwrap();
            drop(callback);
            assert_eq!(vcall!(handler, 3, P => null_mut()), 0);
            completion.try_recv().unwrap();
            drop(handler);
            assert_eq!(
                completion.try_recv(),
                Err(std::sync::mpsc::TryRecvError::Disconnected)
            );
        }

        #[test]
        fn invalid_capture_does_not_disable_process_queries() {
            let pid = std::process::id();
            assert!(PerAppCapture::open(0, "include_tree", None).is_err());
            assert!(PerAppCapture::open(pid, "include_tree", Some(1)).is_err());
            assert_eq!(process_tree(pid).first(), Some(&pid));
            assert!(processes().unwrap().contains_key(&pid));
            let _ = windows();
            #[cfg(target_pointer_width = "64")]
            assert_eq!(size_of::<ProcessEntry>(), 568);
        }

        #[test]
        #[ignore = "Requires a live render endpoint and plays a quiet 1 kHz tone"]
        fn render_process_tone_is_present_only_in_the_included_mix() -> Result<()> {
            const IID_RENDER: G = g(0xf294acfc_3146_4483_a7bf_addca7c260e2);
            let _apartment = Apartment::enter()?;
            let enumerator = audio_endpoints()?;
            let device = interface(
                "Default output",
                |out| vcall!(enumerator, 4, u32 => 0, u32 => 0, *mut P => out),
            )?;
            let client = activate(&device, &IID_IAUDIO_CLIENT)?;
            let format = WaveFormatEx::stereo_float(48_000);
            ck(
                vcall!(client, 3, u32 => 0, u32 => 0x8000_0000,
                i64 => 1_000_000, i64 => 0, *const WaveFormatEx => &format, *const G => null()),
                "Render format",
            )?;
            let renderer = interface(
                "IAudioRenderClient",
                |out| vcall!(client, 14, *const G => &IID_RENDER, *mut P => out),
            )?;
            let mut capacity = 0;
            ck(
                vcall!(client, 4, *mut u32 => &mut capacity),
                "Render capacity",
            )?;
            let pid = std::process::id();
            let include = PerAppCapture::open(pid, "include_tree", Some(192_000))?;
            let exclude = PerAppCapture::open(pid, "exclude_from_system_mix", Some(192_000))?;
            let mut frame = 0u32;
            let angle = std::f32::consts::TAU / 48.0;
            let start = std::time::Instant::now();
            while start.elapsed() < Duration::from_millis(800) {
                let mut padding = 0;
                ck(
                    vcall!(client, 6, *mut u32 => &mut padding),
                    "Render padding",
                )?;
                let available = capacity.checked_sub(padding).ok_or("Bad render padding")?;
                if available > 0 {
                    let mut data: P = null_mut();
                    ck(
                        vcall!(renderer, 3, u32 => available, *mut P => &mut data),
                        "Render buffer",
                    )?;
                    assert!(!data.is_null());
                    // SAFETY: the renderer granted exactly this number of stereo
                    // f32 frames. The buffer is filled before ReleaseBuffer.
                    let samples = unsafe {
                        std::slice::from_raw_parts_mut(data.cast::<f32>(), available as usize * 2)
                    };
                    for pair in samples.chunks_exact_mut(2) {
                        pair.fill(0.03 * (angle * (frame % 48) as f32).sin());
                        frame += 1;
                    }
                    ck(
                        vcall!(renderer, 4, u32 => available, u32 => 0),
                        "Render publication",
                    )?;
                    if frame == available {
                        ck(vcall!(client, 10), "Render start")?;
                    }
                }
                thread::sleep(Duration::from_millis(5));
            }
            let playing = enumerate_sessions()?;
            ck(vcall!(client, 11), "Render stop")?;
            assert!(playing.iter().any(|session| session.pid == pid));
            assert!(!include.target_exited());
            let measure = |samples: Vec<f32>| {
                assert!(samples.len() >= 24_000);
                let mut re = 0.0;
                let mut im = 0.0;
                for (i, frame) in samples.chunks_exact(2).enumerate() {
                    let (s, c) = (angle * (i % 48) as f32).sin_cos();
                    re += frame[0] * c;
                    im += frame[0] * s;
                }
                4.0 * re.hypot(im) / samples.len() as f32
            };
            let signal = measure(include.read()?);
            let residual = measure(exclude.read()?);
            assert!(
                signal > 0.001 && residual < signal * 0.1,
                "signal={signal} residual={residual}"
            );
            Ok(())
        }

        #[test]
        #[ignore = "Requires permission to temporarily mute the default speakers"]
        fn overlapping_mute_leases_restore_the_original_endpoint_state() -> Result<()> {
            let _apartment = Apartment::enter()?;
            let endpoints = audio_endpoints()?;
            let device = interface(
                "Default output",
                |out| vcall!(endpoints, 4, u32 => 0, u32 => 0, *mut P => out),
            )?;
            let volume = activate(&device, &IID_ENDPOINT_VOLUME)?;
            let mute = || -> Result<bool> {
                let mut state = 0;
                ck(vcall!(volume, 15, *mut i32 => &mut state), "Endpoint mute")?;
                Ok(state != 0)
            };
            let before = mute()?;
            let (one, previous) = MuteGuard::mute_default_speakers()?;
            assert_eq!(before, previous);
            let (two, previous) = MuteGuard::mute_default_speakers()?;
            assert!(previous);
            one.try_restore()?;
            drop(one);
            assert!(mute()?);
            drop(two);
            assert_eq!(before, mute()?);
            Ok(())
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn activation_matches_process_loopback_abi_and_rejects_ambiguous_modes() {
        assert_eq!(std::mem::size_of::<Activation>(), 12);
        #[cfg(target_pointer_width = "64")]
        {
            assert_eq!(std::mem::size_of::<Blob>(), 24);
            assert_eq!(std::mem::offset_of!(Blob, data), 16);
        }
        for (mode, expected) in [
            ("include_tree", 0),
            ("exclude_from_system_mix", 1),
            ("single_pid", 0),
        ] {
            let params = Activation::new(u32::MAX, Mode::parse(u32::MAX, mode).unwrap());
            let blob = Blob::new(&params);
            assert_eq!(blob.vt, 65);
            assert_eq!(blob.reserved, [0; 3]);
            assert_eq!(blob.size, 12);
            assert!(std::ptr::eq(blob.data, &params));
            assert_eq!(params.activation_type, 1);
            assert_eq!(params.target_pid, u32::MAX);
            assert_eq!(params.process_loopback_mode, expected);
        }
        assert!(Mode::parse(0, "include_tree").is_err());
        assert!(Mode::parse(15, "exclude_tree").is_err());
        assert!(Mode::parse(15, "").is_err());
    }

    #[test]
    fn process_snapshot_retains_every_generation_once_even_with_a_pid_cycle() {
        let processes = Processes::from([
            (1, (4, "parent".into())),
            (2, (1, "child".into())),
            (3, (1, "child".into())),
            (4, (2, "grandchild".into())),
            (5, (0, "unrelated".into())),
        ]);
        assert_eq!(descendants(1, &processes), [1, 2, 3, 4]);
        assert_eq!(descendants(5, &processes), [5]);
    }

    #[test]
    fn single_pid_requires_a_live_target_and_no_existing_child() {
        assert!(isolated(12, true, false).is_ok());
        assert!(isolated(12, false, false).is_err());
        assert!(isolated(12, true, true).is_err());
        assert!(isolated(12, false, true).is_err());
    }

    #[test]
    fn packets_preserve_float_headroom_and_refuse_partial_or_over_budget_audio() {
        let mut pending = Pending::default();
        let data = [1.2, -1.5, 0.2, 0.6];
        pending.append(2, 2, Some(&data), Some(6)).unwrap();
        pending.append(1, 2, None, Some(6)).unwrap();
        assert!(pending.append(1, 2, None, Some(6)).is_err());
        assert_eq!(pending.drain().unwrap(), [1.2, -1.5, 0.2, 0.6, 0.0, 0.0]);
        assert!(pending.drain().unwrap().is_empty());
        assert!(pending.append(1, 2, Some(&data), None).is_err());
        assert!(pending.append(1, 2, Some(&[f32::NAN, 1.0]), None).is_err());
        pending.append(2, 2, Some(&data), None).unwrap();
        assert_eq!(pending.drain().unwrap(), data);
        let surround = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6];
        pending.append(1, 6, Some(&surround), Some(6)).unwrap();
        assert_eq!(pending.drain().unwrap(), surround);
        pending.failure = Some("device disconnected".into());
        assert!(pending.drain().is_err());
        assert!(pending.drain().is_err());
    }
}
