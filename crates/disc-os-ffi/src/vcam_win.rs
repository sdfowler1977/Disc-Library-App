//! Windows Virtual Camera output bridge:
//! - **Double-buffered Win32 Shared-Memory IPC (`Local\DiscLibraryVirtualCamera_v1`)**
//!   with named frame-ready event (`Local\DiscLibraryVirtualCamera_v1_Event`) and
//!   lock-free atomic sequence numbering so DirectShow / Media Foundation virtual
//!   camera source filters and local preview readers consume live 60 fps BGRA
//!   frames with sub-millisecond latency.
//! - **Windows 11 Native `MFCreateVirtualCamera` (`mfsensorgroup.dll`) probe &
//!   session lifecycle**: dynamically checks `MFIsVirtualCameraTypeSupported` and
//!   starts a Windows 11 session-scoped software virtual camera via
//!   `MFCreateVirtualCamera` + `IMFVirtualCamera::Start` whenever a registered
//!   Media Source CLSID (`DISC_LIBRARY_VCAM_CLSID`) is installed on the host.

pub const VCAM_MAGIC: u32 = u32::from_le_bytes(*b"DLVC");
pub const VCAM_VERSION: u32 = 1;
pub const VCAM_MAX_WIDTH: u32 = 3_840;
pub const VCAM_MAX_HEIGHT: u32 = 2_160;
pub const VCAM_MAX_FRAME_BYTES: usize = (VCAM_MAX_WIDTH as usize) * (VCAM_MAX_HEIGHT as usize) * 4;
pub const VCAM_DEFAULT_MAPPING: &str = "Local\\DiscLibraryVirtualCamera_v1";

/// Fixed 64-byte shared-memory header preceding the two double-buffered BGRA
/// frame slots (`slot[0]`, `slot[1]`) inside the Win32 file mapping.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VcamSharedHeader {
    pub magic: u32,
    pub version: u32,
    /// Monotonic frame sequence counter; writers bump `seq` to odd while writing
    /// and to the next even number once `active_slot` is ready.
    pub seq: u64,
    pub active_slot: u32,
    pub width: u32,
    pub height: u32,
    pub fps: u32,
    pub stride: u32,
    pub pts_ms: u64,
    pub frame_bytes: u32,
    pub pixel_format: u32, // 0 = BGRA8 top-down
    pub slot_capacity: u32,
    pub _reserved: u32,
}

/// Capabilities reported by probing the host Windows Virtual Camera runtime.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WindowsVirtualCameraCapabilities {
    pub mf_virtual_camera_api_present: bool,
    pub software_camera_supported: bool,
    pub registered_source_clsid: Option<String>,
    pub registered_provider_dll: Option<String>,
    pub shared_mapping_name: String,
}

#[cfg(windows)]
mod win_impl {
    use super::*;
    use std::ffi::c_void;
    use std::ptr::{null, null_mut};
    use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};

    type P = *mut c_void;

    const PAGE_READWRITE: u32 = 0x04;
    const FILE_MAP_ALL_ACCESS: u32 = 0x000F_001F;
    const FILE_MAP_READ: u32 = 0x0004;
    const INVALID_HANDLE: P = (-1isize) as P;

    #[link(name = "kernel32")]
    extern "system" {
        fn CreateFileMappingW(
            file: P,
            attrs: P,
            protect: u32,
            max_high: u32,
            max_low: u32,
            name: *const u16,
        ) -> P;
        fn OpenFileMappingW(access: u32, inherit: i32, name: *const u16) -> P;
        fn MapViewOfFile(
            mapping: P,
            access: u32,
            off_high: u32,
            off_low: u32,
            bytes: usize,
        ) -> P;
        fn UnmapViewOfFile(base: P) -> i32;
        fn CreateEventW(attrs: P, manual_reset: i32, init_state: i32, name: *const u16) -> P;
        fn SetEvent(handle: P) -> i32;
        fn CloseHandle(handle: P) -> i32;
        fn LoadLibraryW(name: *const u16) -> P;
        fn GetProcAddress(module: P, proc_name: *const u8) -> P;
        fn FreeLibrary(module: P) -> i32;
    }

    type MfIsVirtualCameraTypeSupportedFn = unsafe extern "system" fn(i32, *mut i32) -> i32;
    type MfCreateVirtualCameraFn = unsafe extern "system" fn(
        i32,
        i32,
        i32,
        *const u16,
        *const u16,
        *const u8,
        u32,
        *mut P,
    ) -> i32;

    fn wide(s: &str) -> Vec<u16> {
        s.encode_utf16().chain([0]).collect()
    }

    /// Probe Windows 11 `mfsensorgroup.dll` virtual camera support and optional
    /// user-registered Media Source CLSID (`DISC_LIBRARY_VCAM_CLSID`).
    pub fn probe_windows_virtual_camera() -> WindowsVirtualCameraCapabilities {
        let dll = wide("mfsensorgroup.dll");
        // SAFETY: `dll` is a NUL-terminated UTF-16 DLL name.
        let module = unsafe { LoadLibraryW(dll.as_ptr()) };
        let (api_present, sw_supported) = if !module.is_null() {
            // SAFETY: valid loaded module handle and NUL-terminated ASCII symbol names.
            let is_sup_sym =
                unsafe { GetProcAddress(module, b"MFIsVirtualCameraTypeSupported\0".as_ptr()) };
            let create_sym =
                unsafe { GetProcAddress(module, b"MFCreateVirtualCamera\0".as_ptr()) };
            let mut supported_flag: i32 = 0;
            if !is_sup_sym.is_null() {
                unsafe {
                    let f: MfIsVirtualCameraTypeSupportedFn = std::mem::transmute(is_sup_sym);
                    let _ = f(0, &mut supported_flag);
                }
            }
            unsafe { FreeLibrary(module) };
            (!create_sym.is_null(), supported_flag != 0)
        } else {
            (false, false)
        };
        let registered_provider_dll = crate::vcam_com::registered_vcam_dll_path();
        let registered_source_clsid = std::env::var("DISC_LIBRARY_VCAM_CLSID")
            .ok()
            .map(|s| s.trim().to_owned())
            .filter(|s| s.starts_with('{') && s.ends_with('}'))
            .or_else(|| {
                registered_provider_dll
                    .as_ref()
                    .map(|_| crate::vcam_com::VCAM_PROVIDER_CLSID_STR.to_owned())
            });
        WindowsVirtualCameraCapabilities {
            mf_virtual_camera_api_present: api_present,
            software_camera_supported: sw_supported,
            registered_source_clsid,
            registered_provider_dll,
            shared_mapping_name: VCAM_DEFAULT_MAPPING.to_owned(),
        }
    }

    struct MfVirtualCameraHandle {
        module: P,
        vcam: P,
    }

    impl MfVirtualCameraHandle {
        fn try_start(friendly_name: &str, clsid: &str) -> Option<Self> {
            let dll = wide("mfsensorgroup.dll");
            let module = unsafe { LoadLibraryW(dll.as_ptr()) };
            if module.is_null() {
                return None;
            }
            let create_sym =
                unsafe { GetProcAddress(module, b"MFCreateVirtualCamera\0".as_ptr()) };
            if create_sym.is_null() {
                unsafe { FreeLibrary(module) };
                return None;
            }
            let fname_w = wide(friendly_name);
            let clsid_w = wide(clsid);
            let mut vcam: P = null_mut();
            let hr = unsafe {
                let create: MfCreateVirtualCameraFn = std::mem::transmute(create_sym);
                create(
                    0, // MFVirtualCameraType_SoftwareCameraSource
                    0, // MFVirtualCameraLifetime_Session
                    0, // MFVirtualCameraAccess_CurrentUser
                    fname_w.as_ptr(),
                    clsid_w.as_ptr(),
                    null(),
                    0,
                    &mut vcam,
                )
            };
            if hr < 0 || vcam.is_null() {
                unsafe { FreeLibrary(module) };
                return None;
            }
            // IMFVirtualCamera::Start is vtable slot 36.
            let start_hr = unsafe {
                let tbl = *vcam.cast::<*const P>();
                let start: unsafe extern "system" fn(P, P) -> i32 =
                    std::mem::transmute(*tbl.add(36));
                start(vcam, null_mut())
            };
            if start_hr < 0 {
                unsafe {
                    let tbl = *vcam.cast::<*const P>();
                    let rel: unsafe extern "system" fn(P) -> u32 =
                        std::mem::transmute(*tbl.add(2));
                    rel(vcam);
                    FreeLibrary(module);
                }
                return None;
            }
            Some(Self { module, vcam })
        }
    }

    impl Drop for MfVirtualCameraHandle {
        fn drop(&mut self) {
            if !self.vcam.is_null() {
                // SAFETY: Stop (37), Remove (38), Shutdown (43), Release (2) on live IMFVirtualCamera.
                unsafe {
                    let tbl = *self.vcam.cast::<*const P>();
                    let stop: unsafe extern "system" fn(P) -> i32 =
                        std::mem::transmute(*tbl.add(37));
                    let remove: unsafe extern "system" fn(P) -> i32 =
                        std::mem::transmute(*tbl.add(38));
                    let shutdown: unsafe extern "system" fn(P) -> i32 =
                        std::mem::transmute(*tbl.add(43));
                    let release: unsafe extern "system" fn(P) -> u32 =
                        std::mem::transmute(*tbl.add(2));
                    let _ = stop(self.vcam);
                    let _ = remove(self.vcam);
                    let _ = shutdown(self.vcam);
                    release(self.vcam);
                }
            }
            if !self.module.is_null() {
                unsafe { FreeLibrary(self.module) };
            }
        }
    }

    /// Live Windows Virtual Camera producer publishing double-buffered BGRA frames
    /// to named Win32 shared memory and optionally driving Windows 11 `IMFVirtualCamera`.
    pub struct WindowsVirtualCamera {
        mapping: P,
        event: P,
        view: P,
        slot_capacity: usize,
        seq: u64,
        mapping_name: String,
        caps: WindowsVirtualCameraCapabilities,
        mf_vcam: Option<MfVirtualCameraHandle>,
    }

    // SAFETY: Win32 mapping handle, event handle, and mapped view are exclusively owned by `Self`.
    unsafe impl Send for WindowsVirtualCamera {}

    impl WindowsVirtualCamera {
        /// Open the default Windows Virtual Camera IPC sink (`Local\DiscLibraryVirtualCamera_v1`).
        pub fn open(max_width: u32, max_height: u32) -> Result<Self, String> {
            Self::open_named(VCAM_DEFAULT_MAPPING, max_width, max_height)
        }

        /// Open a named Windows Virtual Camera shared-memory IPC sink (useful for isolated tests).
        pub fn open_named(
            mapping_name: &str,
            max_width: u32,
            max_height: u32,
        ) -> Result<Self, String> {
            let slot_capacity = (max_width.clamp(64, VCAM_MAX_WIDTH) as usize)
                * (max_height.clamp(64, VCAM_MAX_HEIGHT) as usize)
                * 4;
            let total_bytes = std::mem::size_of::<VcamSharedHeader>() + slot_capacity * 2;
            let map_w = wide(mapping_name);
            let evt_w = wide(&format!("{mapping_name}_Event"));

            // SAFETY: INVALID_HANDLE allocates pagefile-backed named shared memory.
            let mapping = unsafe {
                CreateFileMappingW(
                    INVALID_HANDLE,
                    null_mut(),
                    PAGE_READWRITE,
                    (total_bytes >> 32) as u32,
                    (total_bytes & 0xFFFF_FFFF) as u32,
                    map_w.as_ptr(),
                )
            };
            if mapping.is_null() {
                return Err(format!("CreateFileMappingW({mapping_name}) failed"));
            }
            let view = unsafe { MapViewOfFile(mapping, FILE_MAP_ALL_ACCESS, 0, 0, total_bytes) };
            if view.is_null() {
                unsafe { CloseHandle(mapping) };
                return Err(format!("MapViewOfFile({mapping_name}) failed"));
            }
            let event = unsafe { CreateEventW(null_mut(), 0, 0, evt_w.as_ptr()) };

            // Initialize shared header atomically.
            let hdr = VcamSharedHeader {
                magic: VCAM_MAGIC,
                version: VCAM_VERSION,
                seq: 0,
                active_slot: 0,
                width: 0,
                height: 0,
                fps: 30,
                stride: 0,
                pts_ms: 0,
                frame_bytes: 0,
                pixel_format: 0,
                slot_capacity: slot_capacity as u32,
                _reserved: 0,
            };
            // SAFETY: `view` points to at least `size_of::<VcamSharedHeader>() + 2 * slot_capacity` bytes.
            unsafe {
                std::ptr::write(view as *mut VcamSharedHeader, hdr);
            }

            let caps = probe_windows_virtual_camera();
            let mf_vcam = if caps.mf_virtual_camera_api_present && caps.software_camera_supported {
                caps.registered_source_clsid
                    .as_deref()
                    .and_then(|clsid| MfVirtualCameraHandle::try_start("Disc Library Virtual Camera", clsid))
            } else {
                None
            };

            Ok(Self {
                mapping,
                event,
                view,
                slot_capacity,
                seq: 0,
                mapping_name: mapping_name.to_owned(),
                caps,
                mf_vcam,
            })
        }

        /// Publish one top-down BGRA frame (`width * height * 4` bytes) into the
        /// inactive double-buffer slot and flip the sequence counter + wake event.
        pub fn publish_bgra(
            &mut self,
            width: u32,
            height: u32,
            fps: u32,
            pts_ms: u64,
            bgra: &[u8],
        ) -> Result<(), String> {
            let need = (width as usize).saturating_mul(height as usize).saturating_mul(4);
            if need == 0 || bgra.len() < need || need > self.slot_capacity {
                return Err(format!(
                    "Virtual camera frame {width}x{height} ({need} B) exceeds slot capacity {}",
                    self.slot_capacity
                ));
            }
            let next_slot = ((self.seq / 2) & 1) as usize;
            let hdr_size = std::mem::size_of::<VcamSharedHeader>();
            let slot_offset = hdr_size + next_slot * self.slot_capacity;

            // SAFETY: `self.view` holds header + 2 slots of `slot_capacity` bytes.
            unsafe {
                let dst = (self.view as *mut u8).add(slot_offset);
                std::ptr::copy_nonoverlapping(bgra.as_ptr(), dst, need);

                let hdr = &mut *(self.view as *mut VcamSharedHeader);
                let seq_atomic = &*(std::ptr::addr_of!(hdr.seq) as *const AtomicU64);
                let slot_atomic = &*(std::ptr::addr_of!(hdr.active_slot) as *const AtomicU32);
                self.seq = self.seq.wrapping_add(1);
                seq_atomic.store(self.seq, Ordering::Release); // odd = updating metadata
                hdr.width = width;
                hdr.height = height;
                hdr.fps = fps.max(1);
                hdr.stride = width * 4;
                hdr.pts_ms = pts_ms;
                hdr.frame_bytes = need as u32;
                slot_atomic.store(next_slot as u32, Ordering::Release);
                self.seq = self.seq.wrapping_add(1);
                seq_atomic.store(self.seq, Ordering::Release); // even = stable frame ready
            }
            if !self.event.is_null() {
                // SAFETY: `self.event` is a valid Win32 event handle.
                unsafe { SetEvent(self.event) };
            }
            Ok(())
        }

        pub fn status_label(&self) -> String {
            if self.mf_vcam.is_some() {
                format!(
                    "Windows 11 IMFVirtualCamera + IPC active ({})",
                    self.mapping_name
                )
            } else if self.caps.mf_virtual_camera_api_present && self.caps.software_camera_supported {
                format!(
                    "Windows Virtual Camera IPC active ({}; Win11 MFCreateVirtualCamera ready)",
                    self.mapping_name
                )
            } else {
                format!("Windows Virtual Camera IPC active ({})", self.mapping_name)
            }
        }
    }

    impl Drop for WindowsVirtualCamera {
        fn drop(&mut self) {
            self.mf_vcam = None;
            if !self.view.is_null() {
                unsafe { UnmapViewOfFile(self.view) };
            }
            if !self.event.is_null() {
                unsafe { CloseHandle(self.event) };
            }
            if !self.mapping.is_null() {
                unsafe { CloseHandle(self.mapping) };
            }
        }
    }

    /// Read-only consumer of a live [`WindowsVirtualCamera`] shared-memory stream.
    pub struct WindowsVirtualCameraReader {
        mapping: P,
        view: P,
        slot_capacity: usize,
    }

    impl WindowsVirtualCameraReader {
        pub fn open_named(mapping_name: &str) -> Result<Self, String> {
            let map_w = wide(mapping_name);
            let mapping = unsafe { OpenFileMappingW(FILE_MAP_READ, 0, map_w.as_ptr()) };
            if mapping.is_null() {
                return Err(format!("OpenFileMappingW({mapping_name}) failed"));
            }
            let hdr_view = unsafe {
                MapViewOfFile(mapping, FILE_MAP_READ, 0, 0, std::mem::size_of::<VcamSharedHeader>())
            };
            if hdr_view.is_null() {
                unsafe { CloseHandle(mapping) };
                return Err("MapViewOfFile header failed".into());
            }
            let hdr = unsafe { std::ptr::read(hdr_view as *const VcamSharedHeader) };
            unsafe { UnmapViewOfFile(hdr_view) };
            if hdr.magic != VCAM_MAGIC || hdr.version != VCAM_VERSION || hdr.slot_capacity == 0 {
                unsafe { CloseHandle(mapping) };
                return Err("Invalid Windows Virtual Camera shared header".into());
            }
            let total = std::mem::size_of::<VcamSharedHeader>() + (hdr.slot_capacity as usize) * 2;
            let view = unsafe { MapViewOfFile(mapping, FILE_MAP_READ, 0, 0, total) };
            if view.is_null() {
                unsafe { CloseHandle(mapping) };
                return Err("MapViewOfFile full buffer failed".into());
            }
            Ok(Self {
                mapping,
                view,
                slot_capacity: hdr.slot_capacity as usize,
            })
        }

        pub fn read_latest(&self) -> Option<(u32, u32, u64, Vec<u8>)> {
            self.read_latest_frame()
                .map(|(hdr, out)| (hdr.width, hdr.height, hdr.pts_ms, out))
        }

        pub fn read_latest_frame(&self) -> Option<(VcamSharedHeader, Vec<u8>)> {
            for _ in 0..8 {
                let hdr_ref = unsafe { &*(self.view as *const VcamSharedHeader) };
                let seq_atomic = unsafe { &*(std::ptr::addr_of!(hdr_ref.seq) as *const AtomicU64) };
                let s1 = seq_atomic.load(Ordering::Acquire);
                if s1 == 0 || (s1 & 1) == 1 {
                    continue;
                }
                let hdr = *hdr_ref;
                let slot = (hdr.active_slot as usize) & 1;
                let bytes = (hdr.frame_bytes as usize).min(self.slot_capacity);
                let off = std::mem::size_of::<VcamSharedHeader>() + slot * self.slot_capacity;
                let mut out = vec![0u8; bytes];
                unsafe {
                    let src = (self.view as *const u8).add(off);
                    std::ptr::copy_nonoverlapping(src, out.as_mut_ptr(), bytes);
                }
                let s2 = seq_atomic.load(Ordering::Acquire);
                if s1 == s2 {
                    return Some((hdr, out));
                }
            }
            None
        }
    }

    impl Drop for WindowsVirtualCameraReader {
        fn drop(&mut self) {
            if !self.view.is_null() {
                unsafe { UnmapViewOfFile(self.view) };
            }
            if !self.mapping.is_null() {
                unsafe { CloseHandle(self.mapping) };
            }
        }
    }
}

#[cfg(windows)]
pub use win_impl::{
    probe_windows_virtual_camera, WindowsVirtualCamera, WindowsVirtualCameraReader,
};

#[cfg(not(windows))]
pub fn probe_windows_virtual_camera() -> WindowsVirtualCameraCapabilities {
    WindowsVirtualCameraCapabilities {
        mf_virtual_camera_api_present: false,
        software_camera_supported: false,
        registered_source_clsid: None,
        registered_provider_dll: None,
        shared_mapping_name: VCAM_DEFAULT_MAPPING.to_owned(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn vcam_shared_header_layout_is_64_bytes() {
        assert_eq!(std::mem::size_of::<VcamSharedHeader>(), 64);
        assert_eq!(VCAM_MAGIC, u32::from_le_bytes(*b"DLVC"));
    }

    #[cfg(windows)]
    #[test]
    fn windows_virtual_camera_ipc_publishes_and_reads_live_frames() {
        let caps = probe_windows_virtual_camera();
        eprintln!("[WIN VCAM PROBE] {:?}", caps);
        let name = format!("Local\\DiscLibVcamTest_{}", std::process::id());
        let mut producer = WindowsVirtualCamera::open_named(&name, 320, 180).unwrap();
        let reader = WindowsVirtualCameraReader::open_named(&name).unwrap();
        assert!(reader.read_latest().is_none(), "no frame published yet");

        let mut frame = vec![0u8; 320 * 180 * 4];
        for (i, px) in frame.chunks_exact_mut(4).enumerate() {
            px[0] = (i % 251) as u8;
            px[1] = 128;
            px[2] = 240;
            px[3] = 255;
        }
        producer.publish_bgra(320, 180, 60, 1_234, &frame).unwrap();
        let (w, h, pts, got) = reader.read_latest().expect("reader must observe live frame");
        assert_eq!((w, h, pts), (320, 180, 1_234));
        assert_eq!(got, frame);
        assert!(producer.status_label().contains("Windows Virtual Camera"));
    }
}
