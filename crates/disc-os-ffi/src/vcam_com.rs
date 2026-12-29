//! Media Foundation camera source, stream and class factory.
//! The in-process source reads the published Studio image and converts
//! it directly into an NV12 sample. Per-user registration remains available
//! for local COM clients. Frame Server uses the machine registration.

use std::path::Path;

/// Canonical CLSID string for Disc Library's Virtual Camera `IMFMediaSource`.
pub const VCAM_PROVIDER_CLSID_STR: &str = "{D15C1B0A-7F3E-4C21-9A4B-58E2F0A1C301}";

/// Exact 16-byte Windows COM `GUID` binary layout.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ComGuid {
    pub d1: u32,
    pub d2: u16,
    pub d3: u16,
    pub d4: [u8; 8],
}

pub const CLSID_DISC_VCAM_SOURCE: ComGuid = ComGuid {
    d1: 0xD15C_1B0A,
    d2: 0x7F3E,
    d3: 0x4C21,
    d4: [0x9A, 0x4B, 0x58, 0xE2, 0xF0, 0xA1, 0xC3, 0x01],
};

/// `IUnknown` `{00000000-0000-0000-C000-000000000046}`
pub const IID_IUNKNOWN: ComGuid = ComGuid {
    d1: 0x0000_0000,
    d2: 0x0000,
    d3: 0x0000,
    d4: [0xC0, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x46],
};

/// `IClassFactory` `{00000001-0000-0000-C000-000000000046}`
pub const IID_ICLASS_FACTORY: ComGuid = ComGuid {
    d1: 0x0000_0001,
    d2: 0x0000,
    d3: 0x0000,
    d4: [0xC0, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x46],
};

/// `IMFMediaEventGenerator` `{2CD0BD52-BCD5-4B89-B62C-EADC0C031E7D}`
pub const IID_IMF_MEDIA_EVENT_GENERATOR: ComGuid = ComGuid {
    d1: 0x2CD0_BD52,
    d2: 0xBCD5,
    d3: 0x4B89,
    d4: [0xB6, 0x2C, 0xEA, 0xDC, 0x0C, 0x03, 0x1E, 0x7D],
};

/// `IMFMediaSource` `{279A808D-AEC7-40C8-9C6B-A6B492C78A66}`
pub const IID_IMF_MEDIA_SOURCE: ComGuid = ComGuid {
    d1: 0x279A_808D,
    d2: 0xAEC7,
    d3: 0x40C8,
    d4: [0x9C, 0x6B, 0xA6, 0xB4, 0x92, 0xC7, 0x8A, 0x66],
};

/// `IMFMediaStream` `{D182108F-4EC6-443F-AA42-A71106EC825F}`
pub const IID_IMF_MEDIA_STREAM: ComGuid = ComGuid {
    d1: 0xD182_108F,
    d2: 0x4EC6,
    d3: 0x443F,
    d4: [0xAA, 0x42, 0xA7, 0x11, 0x06, 0xEC, 0x82, 0x5F],
};

/// `IMFActivate` `{7FEE9E9A-4A89-47A6-899C-B6A53A70FB67}`
pub const IID_IMF_ACTIVATE: ComGuid = ComGuid {
    d1: 0x7FEE_9E9A,
    d2: 0x4A89,
    d3: 0x47A6,
    d4: [0x89, 0x9C, 0xB6, 0xA5, 0x3A, 0x70, 0xFB, 0x67],
};

/// Convert top-down BGRA8888 (`width * height * 4`) to BT.709 studio-range NV12
/// (`width * height * 3 / 2`) for zero-copy Media Foundation camera delivery.
pub fn bgra_to_nv12_bt709(bgra: &[u8], width: usize, height: usize, out: &mut [u8]) {
    let y_len = width * height;
    debug_assert!(bgra.len() >= y_len * 4);
    debug_assert!(out.len() >= y_len + y_len / 2);

    let (y_plane, uv_plane) = out.split_at_mut(y_len);
    for row in 0..height {
        let row_bgra = &bgra[row * width * 4..(row + 1) * width * 4];
        let row_y = &mut y_plane[row * width..(row + 1) * width];
        for col in 0..width {
            let px = col * 4;
            let b = i32::from(row_bgra[px]);
            let g = i32::from(row_bgra[px + 1]);
            let r = i32::from(row_bgra[px + 2]);
            let y = ((47 * r + 157 * g + 16 * b + 128) >> 8) + 16;
            row_y[col] = y.clamp(16, 235) as u8;
        }
    }
    for row in (0..height).step_by(2) {
        let r0 = &bgra[row * width * 4..(row + 1) * width * 4];
        let r1 = &bgra
            [(row + 1).min(height - 1) * width * 4..((row + 1).min(height - 1) + 1) * width * 4];
        let uv_row = &mut uv_plane[(row / 2) * width..(row / 2 + 1) * width];
        for col in (0..width).step_by(2) {
            let p0 = col * 4;
            let p1 = (col + 1).min(width - 1) * 4;
            let b =
                (i32::from(r0[p0]) + i32::from(r0[p1]) + i32::from(r1[p0]) + i32::from(r1[p1]) + 2)
                    >> 2;
            let g = (i32::from(r0[p0 + 1])
                + i32::from(r0[p1 + 1])
                + i32::from(r1[p0 + 1])
                + i32::from(r1[p1 + 1])
                + 2)
                >> 2;
            let r = (i32::from(r0[p0 + 2])
                + i32::from(r0[p1 + 2])
                + i32::from(r1[p0 + 2])
                + i32::from(r1[p1 + 2])
                + 2)
                >> 2;
            let u = ((-26 * r - 87 * g + 112 * b + 128) >> 8) + 128;
            let v = ((112 * r - 102 * g - 10 * b + 128) >> 8) + 128;
            uv_row[col] = u.clamp(16, 240) as u8;
            uv_row[col + 1] = v.clamp(16, 240) as u8;
        }
    }
}

#[cfg(windows)]
mod win_com {
    use super::*;
    use crate::vcam_win::{WindowsVirtualCameraReader, VCAM_DEFAULT_MAPPING, VCAM_SERVICE_MAPPING};
    use std::ffi::c_void;
    use std::ptr::{null, null_mut};
    use std::sync::atomic::{AtomicU32, Ordering};
    use std::sync::Mutex;

    type P = *mut c_void;
    type HResult = i32;

    const S_OK: HResult = 0;
    const S_FALSE: HResult = 1;
    const E_NOINTERFACE: HResult = -2147467262i32; // 0x80004002
    const E_POINTER: HResult = -2147467261i32; // 0x80004003
    const E_FAIL: HResult = -2147467259i32; // 0x80004005
    const E_INVALIDARG: HResult = -2147024809i32; // 0x80070057
    const CLASS_E_CLASSNOTAVAILABLE: HResult = -2147221231i32; // 0x80040111
    const CLASS_E_NOAGGREGATION: HResult = -2147221232i32; // 0x80040110
    const MF_E_SHUTDOWN: HResult = 0xC00D3E85u32 as i32;
    const MF_E_INVALID_STATE_TRANSITION: HResult = 0xC00D3E82u32 as i32;

    // Media Foundation Event Types (verified against Windows SDK 10.0.26100.0 mfobjects.h)
    const ME_SOURCE_STARTED: u32 = 201;
    const ME_STREAM_STARTED: u32 = 202;
    const ME_NEW_STREAM: u32 = 205;
    const ME_UPDATED_STREAM: u32 = 206;
    const ME_SOURCE_STOPPED: u32 = 207;
    const ME_STREAM_STOPPED: u32 = 208;
    const ME_MEDIA_SAMPLE: u32 = 213;

    const MFMEDIASOURCE_IS_LIVE: u32 = 1;
    const fn guid(value: u128) -> ComGuid {
        ComGuid {
            d1: (value >> 96) as u32,
            d2: (value >> 80) as u16,
            d3: (value >> 64) as u16,
            d4: (value as u64).to_be_bytes(),
        }
    }
    pub(super) const SOURCE_EX: ComGuid = guid(0x3c9b2eb9_86d5_4514_a394_f56664f9f0d8);
    pub(super) const GET_SERVICE: ComGuid = guid(0xfa993888_4383_415a_a930_dd472a8cf6f7);
    const MF_E_UNSUPPORTED_SERVICE: HResult = 0xC00D36BAu32 as i32;
    pub(super) const STREAM_EXTENDED: ComGuid = guid(0xc5bc37d6_75c7_46a1_a132_81b5f723c20f);
    const KS_CONTROL: ComGuid = guid(0x28f54685_06fd_11d2_b27a_00a0c9223196);
    const STREAM_ID: ComGuid = guid(0x11bd5120_d124_446b_88e6_17060257fff9);
    const STREAM_CATEGORY: ComGuid = guid(0x2939e7b8_a62e_4579_b674_d4073dfabbba);
    const VIDEO_CAPTURE: ComGuid = guid(0xfb6c4281_0353_11d1_905f_0000c0cc16ba);
    const FRAME_SOURCE_TYPES: ComGuid = guid(0x17145fd1_1b2b_423c_8001_2b6833ed3588);
    const FRAME_SERVER_SHARED: ComGuid = guid(0x1cb378e9_b279_41d4_af97_34a243e68320);
    const MF_VIDEO_INTERLACE_PROGRESSIVE: u32 = 2;

    const GUID_NULL: ComGuid = ComGuid {
        d1: 0,
        d2: 0,
        d3: 0,
        d4: [0; 8],
    };

    // Media Foundation attribute & type GUIDs (verified against mfapi.h)
    const MF_MT_MAJOR_TYPE: ComGuid = ComGuid {
        d1: 0x48EB_A18E,
        d2: 0xF8C9,
        d3: 0x4687,
        d4: [0xBF, 0x11, 0x0A, 0x74, 0xC9, 0xF9, 0x6A, 0x8F],
    };
    const MF_MT_SUBTYPE: ComGuid = ComGuid {
        d1: 0xF7E3_4C9A,
        d2: 0x42E8,
        d3: 0x4714,
        d4: [0xB7, 0x4B, 0xCB, 0x29, 0xD7, 0x2C, 0x35, 0xE5],
    };
    pub(super) const MF_MT_INTERLACE_MODE: ComGuid = ComGuid {
        d1: 0xE272_4BB8,
        d2: 0xE676,
        d3: 0x4806,
        d4: [0xB4, 0xB2, 0xA8, 0xD6, 0xEF, 0xB4, 0x4C, 0xCD],
    };
    const MF_MT_FRAME_SIZE: ComGuid = ComGuid {
        d1: 0x1652_C33D,
        d2: 0xD6B2,
        d3: 0x4012,
        d4: [0xB8, 0x34, 0x72, 0x03, 0x08, 0x49, 0xA3, 0x7D],
    };
    const MF_MT_FRAME_RATE: ComGuid = ComGuid {
        d1: 0xC459_A2E8,
        d2: 0x3D2C,
        d3: 0x4E44,
        d4: [0xB1, 0x32, 0xFE, 0xE5, 0x15, 0x6C, 0x7B, 0xB0],
    };
    const MF_MT_PIXEL_ASPECT_RATIO: ComGuid = ComGuid {
        d1: 0xC637_6A1E,
        d2: 0x8D0A,
        d3: 0x4027,
        d4: [0xBE, 0x45, 0x6D, 0x9A, 0x0A, 0xD3, 0x9B, 0xB6],
    };
    const MF_MT_DEFAULT_STRIDE: ComGuid = ComGuid {
        d1: 0x644B_4E48,
        d2: 0x1E02,
        d3: 0x4516,
        d4: [0xB0, 0xEB, 0xC0, 0x1C, 0xA9, 0xD4, 0x9A, 0xC6],
    };
    const MF_MT_ALL_SAMPLES_INDEPENDENT: ComGuid = ComGuid {
        d1: 0xC917_3739,
        d2: 0x5E56,
        d3: 0x461C,
        d4: [0xB7, 0x13, 0x46, 0xFB, 0x99, 0x5C, 0xB9, 0x5F],
    };
    const MF_SAMPLE_EXTENSION_TOKEN: ComGuid = ComGuid {
        d1: 0x8294_DA66,
        d2: 0xF328,
        d3: 0x4805,
        d4: [0xB5, 0x51, 0x00, 0xDE, 0xB4, 0xC5, 0x7A, 0x61],
    };
    const MF_MEDIA_TYPE_VIDEO: ComGuid = ComGuid {
        d1: 0x7364_6976,
        d2: 0x0000,
        d3: 0x0010,
        d4: [0x80, 0x00, 0x00, 0xAA, 0x00, 0x38, 0x9B, 0x71],
    };
    const MF_VIDEO_FORMAT_NV12: ComGuid = ComGuid {
        d1: 0x3231_564E,
        d2: 0x0000,
        d3: 0x0010,
        d4: [0x80, 0x00, 0x00, 0xAA, 0x00, 0x38, 0x9B, 0x71],
    };

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct PropVariant {
        vt: u16,
        r1: u16,
        r2: u16,
        r3: u16,
        val: u64,
        val2: u64,
    }

    impl PropVariant {
        const EMPTY: Self = Self {
            vt: 0,
            r1: 0,
            r2: 0,
            r3: 0,
            val: 0,
            val2: 0,
        };
    }

    #[link(name = "mfplat")]
    extern "system" {
        fn MFCreateEventQueue(pp_queue: *mut P) -> HResult;
        fn MFCreateAttributes(attributes: *mut P, capacity: u32) -> HResult;
        fn MFCreateMediaType(pp_type: *mut P) -> HResult;
        fn MFCreateSample(pp_sample: *mut P) -> HResult;
        fn MFGetSystemTime() -> i64;
        fn MFCreateMemoryBuffer(max_len: u32, pp_buf: *mut P) -> HResult;
    }

    #[link(name = "mf")]
    extern "system" {
        fn MFCreateStreamDescriptor(
            stream_id: u32,
            c_media_types: u32,
            ap_media_types: *const P,
            pp_descriptor: *mut P,
        ) -> HResult;
        fn MFCreatePresentationDescriptor(
            c_stream_descriptors: u32,
            ap_stream_descriptors: *const P,
            pp_presentation_descriptor: *mut P,
        ) -> HResult;
    }

    #[link(name = "advapi32")]
    extern "system" {
        fn RegCreateKeyExW(
            hkey: P,
            sub_key: *const u16,
            reserved: u32,
            class: *const u16,
            options: u32,
            sam: u32,
            sec: P,
            result: *mut P,
            disp: *mut u32,
        ) -> i32;
        fn RegOpenKeyExW(
            hkey: P,
            sub_key: *const u16,
            options: u32,
            sam: u32,
            result: *mut P,
        ) -> i32;
        fn RegSetValueExW(
            hkey: P,
            value_name: *const u16,
            reserved: u32,
            ty: u32,
            data: *const u8,
            cb_data: u32,
        ) -> i32;
        fn RegQueryValueExW(
            hkey: P,
            value_name: *const u16,
            reserved: *mut u32,
            ty: *mut u32,
            data: *mut u8,
            lpcb_data: *mut u32,
        ) -> i32;
        fn RegDeleteTreeW(hkey: P, sub_key: *const u16) -> i32;
        fn RegCloseKey(hkey: P) -> i32;
    }

    const HKEY_CURRENT_USER: P = (-2147483647isize) as P; // 0x80000001
    const HKEY_LOCAL_MACHINE: P = (-2147483646isize) as P; // 0x80000002
    const KEY_READ: u32 = 0x20019;
    const KEY_WRITE: u32 = 0x20006;
    const REG_SZ: u32 = 1;

    fn wide(s: &str) -> Vec<u16> {
        s.encode_utf16().chain([0]).collect()
    }

    fn clsid_subkey(clsid: &str) -> String {
        format!("Software\\Classes\\CLSID\\{clsid}")
    }

    /// Register a pure-Rust COM InprocServer32 DLL under `HKCU\Software\Classes\CLSID`
    /// (zero administrator privileges required).
    pub fn register_clsid_hkcu(
        clsid: &str,
        friendly_name: &str,
        dll_path: &Path,
    ) -> Result<(), String> {
        register_clsid(HKEY_CURRENT_USER, clsid, friendly_name, dll_path)
    }

    fn register_clsid(
        root: P,
        clsid: &str,
        friendly_name: &str,
        dll_path: &Path,
    ) -> Result<(), String> {
        let full_path = dll_path
            .canonicalize()
            .unwrap_or_else(|_| dll_path.to_path_buf());
        let path_str = full_path
            .to_str()
            .ok_or("Invalid UTF-16 camera provider path")?;
        let clean_path =
            if path_str.encode_utf16().count() < 260 && !path_str.starts_with("\\\\?\\UNC\\") {
                path_str.strip_prefix("\\\\?\\").unwrap_or(path_str)
            } else {
                path_str
            };

        let root_sub = wide(&clsid_subkey(clsid));
        let inproc_sub = wide(&format!("{}\\InprocServer32", clsid_subkey(clsid)));
        let name_w = wide(friendly_name);
        let dll_w = wide(clean_path);
        let tm_name = wide("ThreadingModel");
        let tm_val = wide("Both");

        unsafe {
            let mut hroot: P = null_mut();
            let st = RegCreateKeyExW(
                root,
                root_sub.as_ptr(),
                0,
                null(),
                0,
                KEY_WRITE,
                null_mut(),
                &mut hroot,
                null_mut(),
            );
            if st != 0 {
                return Err(format!("RegCreateKeyExW(CLSID) failed (win32={st})"));
            }
            let _ = RegSetValueExW(
                hroot,
                null(),
                0,
                REG_SZ,
                name_w.as_ptr().cast(),
                (name_w.len() * 2) as u32,
            );
            RegCloseKey(hroot);

            let mut hinproc: P = null_mut();
            let st2 = RegCreateKeyExW(
                root,
                inproc_sub.as_ptr(),
                0,
                null(),
                0,
                KEY_WRITE,
                null_mut(),
                &mut hinproc,
                null_mut(),
            );
            if st2 != 0 {
                return Err(format!(
                    "RegCreateKeyExW(InprocServer32) failed (win32={st2})"
                ));
            }
            let r1 = RegSetValueExW(
                hinproc,
                null(),
                0,
                REG_SZ,
                dll_w.as_ptr().cast(),
                (dll_w.len() * 2) as u32,
            );
            let r2 = RegSetValueExW(
                hinproc,
                tm_name.as_ptr(),
                0,
                REG_SZ,
                tm_val.as_ptr().cast(),
                (tm_val.len() * 2) as u32,
            );
            RegCloseKey(hinproc);
            if r1 != 0 || r2 != 0 {
                return Err(format!("RegSetValueExW(InprocServer32) failed ({r1}/{r2})"));
            }
        }
        Ok(())
    }

    pub fn unregister_clsid_hkcu(clsid: &str) -> Result<(), String> {
        let sub = wide(&clsid_subkey(clsid));
        let st = unsafe { RegDeleteTreeW(HKEY_CURRENT_USER, sub.as_ptr()) };
        if st == 0 || st == 2 {
            Ok(())
        } else {
            Err(format!("RegDeleteTreeW(CLSID) failed (win32={st})"))
        }
    }

    pub fn query_clsid_inproc_dll(clsid: &str) -> Option<String> {
        query_registration(clsid, &[HKEY_CURRENT_USER, HKEY_LOCAL_MACHINE])
    }

    pub fn service_provider() -> Option<String> {
        query_registration(VCAM_PROVIDER_CLSID_STR, &[HKEY_LOCAL_MACHINE])
    }

    fn query_registration(clsid: &str, roots: &[P]) -> Option<String> {
        let sub = wide(&format!("{}\\InprocServer32", clsid_subkey(clsid)));
        for &root in roots {
            let mut hkey: P = null_mut();
            if unsafe { RegOpenKeyExW(root, sub.as_ptr(), 0, KEY_READ, &mut hkey) } != 0 {
                continue;
            }
            let mut ty = 0u32;
            let mut bytes = 0u32;
            let q1 = unsafe {
                RegQueryValueExW(hkey, null(), null_mut(), &mut ty, null_mut(), &mut bytes)
            };
            let mut out = None;
            if q1 == 0 && ty == REG_SZ && bytes >= 2 && bytes <= 4096 {
                let mut buf = vec![0u16; (bytes as usize + 1) / 2];
                let q2 = unsafe {
                    RegQueryValueExW(
                        hkey,
                        null(),
                        null_mut(),
                        &mut ty,
                        buf.as_mut_ptr().cast(),
                        &mut bytes,
                    )
                };
                if q2 == 0 {
                    let end = buf.iter().position(|&c| c == 0).unwrap_or(buf.len());
                    let s = String::from_utf16_lossy(&buf[..end]).trim().to_owned();
                    if !s.is_empty() {
                        out = Some(s);
                    }
                }
            }
            unsafe { RegCloseKey(hkey) };
            if out.is_some() {
                return out;
            }
        }
        None
    }

    pub fn register_vcam_com_server(dll_path: &Path) -> Result<(), String> {
        if !dll_path.is_file() {
            return Err("Camera provider DLL not found".into());
        }
        register_clsid_hkcu(
            VCAM_PROVIDER_CLSID_STR,
            "Disc Library Virtual Camera Media Source",
            dll_path,
        )
    }

    pub fn unregister_vcam_com_server() -> Result<(), String> {
        unregister_clsid_hkcu(VCAM_PROVIDER_CLSID_STR)
    }

    /// Frame Server runs as a service and cannot see a user's COM hive.
    /// Machine installation is an explicit installer operation only.
    /// Provision the staging directory and its ACLs before writing HKLM so a
    /// directory/ACL failure never leaves partial HKLM registration, and roll
    /// back HKLM if the registry write itself fails partway.
    pub fn register_camera_service(path: &Path) -> Result<(), String> {
        let previous = service_provider().map(std::path::PathBuf::from);
        register_camera_service_tx(
            path.is_file(),
            || crate::vcam_win::provision_machine_staging_dir(),
            || {
                register_clsid(
                    HKEY_LOCAL_MACHINE,
                    VCAM_PROVIDER_CLSID_STR,
                    "Studio Program",
                    path,
                )
            },
            || match previous.as_deref() {
                Some(prev) => {
                    let _ = register_clsid(
                        HKEY_LOCAL_MACHINE,
                        VCAM_PROVIDER_CLSID_STR,
                        "Studio Program",
                        prev,
                    );
                }
                None => {
                    let _ = unregister_camera_service();
                }
            },
        )
    }

    pub fn unregister_camera_service() -> Result<(), String> {
        let sub = wide(&clsid_subkey(VCAM_PROVIDER_CLSID_STR));
        // SAFETY: the subkey is the product's fixed, NUL-terminated CLSID.
        match unsafe { RegDeleteTreeW(HKEY_LOCAL_MACHINE, sub.as_ptr()) } {
            0 | 2 => Ok(()),
            code => Err(format!("Camera provider removal failed ({code})")),
        }
    }

    pub fn registered_vcam_dll_path() -> Option<String> {
        query_clsid_inproc_dll(VCAM_PROVIDER_CLSID_STR)
    }

    // ---- COM Helpers ----

    static ACTIVE_OBJECTS: AtomicU32 = AtomicU32::new(0);
    static SERVER_LOCKS: AtomicU32 = AtomicU32::new(0);

    unsafe fn com_addref(obj: P) {
        if !obj.is_null() {
            let tbl = *obj.cast::<*const P>();
            let f: unsafe extern "system" fn(P) -> u32 = std::mem::transmute(*tbl.add(1));
            f(obj);
        }
    }

    unsafe fn com_release(obj: P) {
        if !obj.is_null() {
            let tbl = *obj.cast::<*const P>();
            let f: unsafe extern "system" fn(P) -> u32 = std::mem::transmute(*tbl.add(2));
            f(obj);
        }
    }

    unsafe fn attr_set_guid(attr: P, key: &ComGuid, val: &ComGuid) -> HResult {
        let tbl = *attr.cast::<*const P>();
        // IMFAttributes::SetGUID = slot 24
        let f: unsafe extern "system" fn(P, *const ComGuid, *const ComGuid) -> HResult =
            std::mem::transmute(*tbl.add(24));
        f(attr, key, val)
    }

    unsafe fn attr_set_u32(attr: P, key: &ComGuid, val: u32) -> HResult {
        let tbl = *attr.cast::<*const P>();
        // IMFAttributes::SetUINT32 = slot 21
        let f: unsafe extern "system" fn(P, *const ComGuid, u32) -> HResult =
            std::mem::transmute(*tbl.add(21));
        f(attr, key, val)
    }

    unsafe fn attr_set_u64(attr: P, key: &ComGuid, val: u64) -> HResult {
        let tbl = *attr.cast::<*const P>();
        // IMFAttributes::SetUINT64 = slot 22
        let f: unsafe extern "system" fn(P, *const ComGuid, u64) -> HResult =
            std::mem::transmute(*tbl.add(22));
        f(attr, key, val)
    }

    unsafe fn attr_set_unknown(attr: P, key: &ComGuid, val: P) -> HResult {
        let tbl = *attr.cast::<*const P>();
        // IMFAttributes::SetUnknown = slot 27
        let f: unsafe extern "system" fn(P, *const ComGuid, P) -> HResult =
            std::mem::transmute(*tbl.add(27));
        f(attr, key, val)
    }

    unsafe fn build_nv12_media_type(width: u32, height: u32, fps: u32) -> Result<P, HResult> {
        let mut mt: P = null_mut();
        let hr = MFCreateMediaType(&mut mt);
        if hr < 0 || mt.is_null() {
            return Err(hr);
        }
        let pack = |hi: u32, lo: u32| -> u64 { ((u64::from(hi)) << 32) | u64::from(lo) };
        let _ = attr_set_guid(mt, &MF_MT_MAJOR_TYPE, &MF_MEDIA_TYPE_VIDEO);
        let _ = attr_set_guid(mt, &MF_MT_SUBTYPE, &MF_VIDEO_FORMAT_NV12);
        let _ = attr_set_u32(mt, &MF_MT_INTERLACE_MODE, MF_VIDEO_INTERLACE_PROGRESSIVE);
        let _ = attr_set_u32(mt, &MF_MT_ALL_SAMPLES_INDEPENDENT, 1);
        let _ = attr_set_u64(mt, &MF_MT_FRAME_SIZE, pack(width, height));
        let _ = attr_set_u64(mt, &MF_MT_FRAME_RATE, pack(fps.max(1), 1));
        let _ = attr_set_u64(mt, &MF_MT_PIXEL_ASPECT_RATIO, pack(1, 1));
        let _ = attr_set_u32(mt, &MF_MT_DEFAULT_STRIDE, width);
        Ok(mt)
    }

    // ---- IMFMediaStream implementation (`DiscVcamMediaStream`) ----

    #[repr(C)]
    struct MediaStreamVtbl {
        query_interface: unsafe extern "system" fn(P, *const ComGuid, *mut P) -> HResult,
        add_ref: unsafe extern "system" fn(P) -> u32,
        release: unsafe extern "system" fn(P) -> u32,
        get_event: unsafe extern "system" fn(P, u32, *mut P) -> HResult,
        begin_get_event: unsafe extern "system" fn(P, P, P) -> HResult,
        end_get_event: unsafe extern "system" fn(P, P, *mut P) -> HResult,
        queue_event: unsafe extern "system" fn(
            P,
            u32,
            *const ComGuid,
            HResult,
            *const PropVariant,
        ) -> HResult,
        get_media_source: unsafe extern "system" fn(P, *mut P) -> HResult,
        get_stream_descriptor: unsafe extern "system" fn(P, *mut P) -> HResult,
        request_sample: unsafe extern "system" fn(P, P) -> HResult,
        set_state: unsafe extern "system" fn(P, u32) -> HResult,
        get_state: unsafe extern "system" fn(P, *mut u32) -> HResult,
    }

    static MEDIA_STREAM_VTBL: MediaStreamVtbl = MediaStreamVtbl {
        query_interface: stream_qi,
        add_ref: stream_add_ref,
        release: stream_release,
        get_event: stream_get_event,
        begin_get_event: stream_begin_get_event,
        end_get_event: stream_end_get_event,
        queue_event: stream_queue_event,
        get_media_source: stream_get_media_source,
        get_stream_descriptor: stream_get_stream_descriptor,
        request_sample: stream_request_sample,
        set_state: stream_set_state,
        get_state: stream_get_state,
    };

    struct StreamInner {
        mapping_name: String,
        reader: Option<WindowsVirtualCameraReader>,
        width: u32,
        height: u32,
        fps: u32,
        state: u32,
        last_time: Option<i64>,
        shutdown: bool,
    }

    #[repr(C)]
    struct DiscVcamMediaStream {
        vtbl: *const MediaStreamVtbl,
        refs: AtomicU32,
        parent_source: P, // weak during parent ownership; AddRef'd when returned to callers
        event_queue: P,
        descriptor: P,
        inner: Mutex<StreamInner>,
    }

    impl DiscVcamMediaStream {
        unsafe fn create(
            parent_source: P,
            descriptor: P,
            mapping_name: &str,
            width: u32,
            height: u32,
            fps: u32,
        ) -> Result<*mut Self, HResult> {
            let mut eq: P = null_mut();
            let hr = MFCreateEventQueue(&mut eq);
            if hr < 0 || eq.is_null() {
                return Err(hr);
            }
            com_addref(descriptor);
            ACTIVE_OBJECTS.fetch_add(1, Ordering::Relaxed);
            Ok(Box::into_raw(Box::new(Self {
                vtbl: &MEDIA_STREAM_VTBL,
                refs: AtomicU32::new(1),
                parent_source,
                event_queue: eq,
                descriptor,
                inner: Mutex::new(StreamInner {
                    mapping_name: mapping_name.to_owned(),
                    reader: None,
                    width,
                    height,
                    fps: fps.max(1),
                    state: 0,
                    last_time: None,
                    shutdown: false,
                }),
            })))
        }

        unsafe fn queue_event_var(
            &self,
            met: u32,
            ext: *const ComGuid,
            hr_status: HResult,
            pv: *const PropVariant,
        ) -> HResult {
            let tbl = *self.event_queue.cast::<*const P>();
            let f: unsafe extern "system" fn(
                P,
                u32,
                *const ComGuid,
                HResult,
                *const PropVariant,
            ) -> HResult = std::mem::transmute(*tbl.add(7));
            f(self.event_queue, met, ext, hr_status, pv)
        }

        unsafe fn queue_event_unk(&self, met: u32, unk: P) -> HResult {
            let tbl = *self.event_queue.cast::<*const P>();
            let f: unsafe extern "system" fn(P, u32, *const ComGuid, HResult, P) -> HResult =
                std::mem::transmute(*tbl.add(8));
            f(self.event_queue, met, &GUID_NULL, S_OK, unk)
        }

        unsafe fn mark_shutdown(&self) {
            if let Ok(mut g) = self.inner.lock() {
                g.shutdown = true;
                g.reader = None;
            }
            if !self.event_queue.is_null() {
                let tbl = *self.event_queue.cast::<*const P>();
                let f: unsafe extern "system" fn(P) -> HResult = std::mem::transmute(*tbl.add(9));
                let _ = f(self.event_queue);
            }
        }
    }

    unsafe extern "system" fn stream_qi(this: P, riid: *const ComGuid, ppv: *mut P) -> HResult {
        if ppv.is_null() || riid.is_null() {
            return E_POINTER;
        }
        *ppv = null_mut();
        let id = *riid;
        if id == IID_IUNKNOWN
            || id == IID_IMF_MEDIA_EVENT_GENERATOR
            || id == IID_IMF_MEDIA_STREAM
            || id == STREAM_EXTENDED
        {
            stream_add_ref(this);
            *ppv = this;
            S_OK
        } else {
            E_NOINTERFACE
        }
    }

    unsafe extern "system" fn stream_add_ref(this: P) -> u32 {
        let s = &*(this as *const DiscVcamMediaStream);
        s.refs.fetch_add(1, Ordering::Relaxed) + 1
    }

    unsafe extern "system" fn stream_release(this: P) -> u32 {
        let s = &*(this as *const DiscVcamMediaStream);
        let prev = s.refs.fetch_sub(1, Ordering::AcqRel);
        if prev == 1 {
            let boxed = Box::from_raw(this as *mut DiscVcamMediaStream);
            com_release(boxed.event_queue);
            com_release(boxed.descriptor);
            ACTIVE_OBJECTS.fetch_sub(1, Ordering::Relaxed);
            0
        } else {
            prev - 1
        }
    }

    unsafe extern "system" fn stream_get_event(this: P, flags: u32, pp_ev: *mut P) -> HResult {
        let s = &*(this as *const DiscVcamMediaStream);
        let tbl = *s.event_queue.cast::<*const P>();
        let f: unsafe extern "system" fn(P, u32, *mut P) -> HResult =
            std::mem::transmute(*tbl.add(3));
        f(s.event_queue, flags, pp_ev)
    }

    unsafe extern "system" fn stream_begin_get_event(this: P, cb: P, state: P) -> HResult {
        let s = &*(this as *const DiscVcamMediaStream);
        let tbl = *s.event_queue.cast::<*const P>();
        let f: unsafe extern "system" fn(P, P, P) -> HResult = std::mem::transmute(*tbl.add(4));
        f(s.event_queue, cb, state)
    }

    unsafe extern "system" fn stream_end_get_event(this: P, res: P, pp_ev: *mut P) -> HResult {
        let s = &*(this as *const DiscVcamMediaStream);
        let tbl = *s.event_queue.cast::<*const P>();
        let f: unsafe extern "system" fn(P, P, *mut P) -> HResult =
            std::mem::transmute(*tbl.add(5));
        f(s.event_queue, res, pp_ev)
    }

    unsafe extern "system" fn stream_queue_event(
        this: P,
        met: u32,
        ext: *const ComGuid,
        hr: HResult,
        pv: *const PropVariant,
    ) -> HResult {
        let s = &*(this as *const DiscVcamMediaStream);
        s.queue_event_var(met, ext, hr, pv)
    }

    unsafe extern "system" fn stream_get_media_source(this: P, pp_src: *mut P) -> HResult {
        if pp_src.is_null() {
            return E_POINTER;
        }
        let s = &*(this as *const DiscVcamMediaStream);
        *pp_src = null_mut();
        let Ok(inner) = s.inner.lock() else {
            return E_FAIL;
        };
        if inner.shutdown || s.parent_source.is_null() {
            return MF_E_SHUTDOWN;
        }
        // The source marks this stream shut down under the same mutex before
        // freeing the parent. Never resurrect a zero-count source.
        let parent = &*s.parent_source.cast::<DiscVcamMediaSource>();
        if parent
            .refs
            .fetch_update(Ordering::AcqRel, Ordering::Acquire, |n| {
                (n != 0).then(|| n.checked_add(1)).flatten()
            })
            .is_err()
        {
            return MF_E_SHUTDOWN;
        }
        *pp_src = s.parent_source;
        S_OK
    }

    unsafe extern "system" fn stream_get_stream_descriptor(this: P, pp_desc: *mut P) -> HResult {
        if pp_desc.is_null() {
            return E_POINTER;
        }
        let s = &*(this as *const DiscVcamMediaStream);
        if s.inner.lock().map(|g| g.shutdown).unwrap_or(true) {
            *pp_desc = null_mut();
            return MF_E_SHUTDOWN;
        }
        com_addref(s.descriptor);
        *pp_desc = s.descriptor;
        S_OK
    }

    unsafe extern "system" fn stream_set_state(this: P, value: u32) -> HResult {
        if value > 2 {
            return E_INVALIDARG;
        }
        let s = &*(this as *const DiscVcamMediaStream);
        let Ok(mut inner) = s.inner.lock() else {
            return E_FAIL;
        };
        if inner.shutdown {
            return MF_E_SHUTDOWN;
        }
        inner.state = value;
        S_OK
    }

    unsafe extern "system" fn stream_get_state(this: P, value: *mut u32) -> HResult {
        if value.is_null() {
            return E_POINTER;
        }
        let s = &*(this as *const DiscVcamMediaStream);
        let Ok(inner) = s.inner.lock() else {
            return E_FAIL;
        };
        if inner.shutdown {
            return MF_E_SHUTDOWN;
        }
        *value = inner.state;
        S_OK
    }

    unsafe extern "system" fn stream_request_sample(this: P, token: P) -> HResult {
        let s = &*(this as *const DiscVcamMediaStream);
        let Ok(mut g) = s.inner.lock() else {
            return E_FAIL;
        };
        if g.shutdown {
            return MF_E_SHUTDOWN;
        }
        if g.state != 2 {
            return MF_E_INVALID_STATE_TRANSITION;
        }
        if g.reader.is_none() {
            g.reader = WindowsVirtualCameraReader::open_named(&g.mapping_name).ok();
        }
        let w = g.width as usize;
        let h = g.height as usize;
        let Some((hdr, pixels)) = g
            .reader
            .as_ref()
            .and_then(|reader| reader.read_latest_frame())
        else {
            return E_FAIL;
        };
        if hdr.width != g.width || hdr.height != g.height {
            return E_FAIL;
        }
        // Frame Server compares samples from different sources on its
        // performance-counter clock. The Studio timeline starts at zero.
        let mut pts_hns = MFGetSystemTime();
        let dur_hns = 10_000_000i64 / i64::from(g.fps.max(1));
        if let Some(last) = g.last_time {
            pts_hns = pts_hns.max(last.saturating_add(1));
        }
        g.last_time = Some(pts_hns);

        let nv12_len = (w * h * 3 / 2) as u32;
        let mut buf: P = null_mut();
        let hr = MFCreateMemoryBuffer(nv12_len, &mut buf);
        if hr < 0 || buf.is_null() {
            return hr;
        }
        let btbl = *buf.cast::<*const P>();
        let lock_fn: unsafe extern "system" fn(P, *mut *mut u8, *mut u32, *mut u32) -> HResult =
            std::mem::transmute(*btbl.add(3));
        let unlock_fn: unsafe extern "system" fn(P) -> HResult = std::mem::transmute(*btbl.add(4));
        let set_len_fn: unsafe extern "system" fn(P, u32) -> HResult =
            std::mem::transmute(*btbl.add(6));

        let mut dst_ptr: *mut u8 = null_mut();
        let hr_lock = lock_fn(buf, &mut dst_ptr, null_mut(), null_mut());
        if hr_lock < 0 || dst_ptr.is_null() {
            com_release(buf);
            return hr_lock;
        }
        let dst_slice = std::slice::from_raw_parts_mut(dst_ptr, nv12_len as usize);
        bgra_to_nv12_bt709(&pixels, w, h, dst_slice);
        let unlocked = unlock_fn(buf);
        let length = if unlocked < 0 {
            unlocked
        } else {
            set_len_fn(buf, nv12_len)
        };
        if length < 0 {
            com_release(buf);
            return length;
        }

        let mut sample: P = null_mut();
        let hr_s = MFCreateSample(&mut sample);
        if hr_s < 0 || sample.is_null() {
            com_release(buf);
            return hr_s;
        }
        let stbl = *sample.cast::<*const P>();
        // IMFSample: SetSampleTime = 36, SetSampleDuration = 38, AddBuffer = 42
        let set_time: unsafe extern "system" fn(P, i64) -> HResult =
            std::mem::transmute(*stbl.add(36));
        let set_dur: unsafe extern "system" fn(P, i64) -> HResult =
            std::mem::transmute(*stbl.add(38));
        let add_buf: unsafe extern "system" fn(P, P) -> HResult =
            std::mem::transmute(*stbl.add(42));
        let mut result = add_buf(sample, buf);
        if result >= 0 {
            result = set_time(sample, pts_hns);
        }
        if result >= 0 {
            result = set_dur(sample, dur_hns);
        }
        if result >= 0 && !token.is_null() {
            result = attr_set_unknown(sample, &MF_SAMPLE_EXTENSION_TOKEN, token);
        }
        com_release(buf);
        drop(g);

        let hr_q = if result < 0 {
            result
        } else {
            s.queue_event_unk(ME_MEDIA_SAMPLE, sample)
        };
        com_release(sample);
        hr_q
    }

    // ---- IMFMediaSource implementation (`DiscVcamMediaSource`) ----

    #[repr(C)]
    struct MediaSourceVtbl {
        query_interface: unsafe extern "system" fn(P, *const ComGuid, *mut P) -> HResult,
        add_ref: unsafe extern "system" fn(P) -> u32,
        release: unsafe extern "system" fn(P) -> u32,
        get_event: unsafe extern "system" fn(P, u32, *mut P) -> HResult,
        begin_get_event: unsafe extern "system" fn(P, P, P) -> HResult,
        end_get_event: unsafe extern "system" fn(P, P, *mut P) -> HResult,
        queue_event: unsafe extern "system" fn(
            P,
            u32,
            *const ComGuid,
            HResult,
            *const PropVariant,
        ) -> HResult,
        get_characteristics: unsafe extern "system" fn(P, *mut u32) -> HResult,
        create_presentation_descriptor: unsafe extern "system" fn(P, *mut P) -> HResult,
        start: unsafe extern "system" fn(P, P, *const ComGuid, *const PropVariant) -> HResult,
        stop: unsafe extern "system" fn(P) -> HResult,
        pause: unsafe extern "system" fn(P) -> HResult,
        shutdown: unsafe extern "system" fn(P) -> HResult,
        source_attributes: unsafe extern "system" fn(P, *mut P) -> HResult,
        stream_attributes: unsafe extern "system" fn(P, u32, *mut P) -> HResult,
        set_manager: unsafe extern "system" fn(P, P) -> HResult,
    }

    static MEDIA_SOURCE_VTBL: MediaSourceVtbl = MediaSourceVtbl {
        query_interface: source_qi,
        add_ref: source_add_ref,
        release: source_release,
        get_event: source_get_event,
        begin_get_event: source_begin_get_event,
        end_get_event: source_end_get_event,
        queue_event: source_queue_event,
        get_characteristics: source_get_characteristics,
        create_presentation_descriptor: source_create_pd,
        start: source_start,
        stop: source_stop,
        pause: source_pause,
        shutdown: source_shutdown,
        source_attributes,
        stream_attributes,
        set_manager: source_set_manager,
    };

    struct SourceState {
        shutdown: bool,
        started: bool,
        stream: *mut DiscVcamMediaStream,
    }

    #[repr(C)]
    struct DiscVcamMediaSource {
        vtbl: *const MediaSourceVtbl,
        control: *const ControlVtbl,
        services: *const ServiceVtbl,
        attributes: P,
        refs: AtomicU32,
        event_queue: P,
        presentation_desc: P,
        stream_desc: P,
        mapping_name: String,
        width: u32,
        height: u32,
        fps: u32,
        state: Mutex<SourceState>,
    }

    impl DiscVcamMediaSource {
        unsafe fn create_for_mapping(
            mapping_name: &str,
            default_w: u32,
            default_h: u32,
            default_fps: u32,
        ) -> Result<*mut Self, HResult> {
            let mut eq: P = null_mut();
            let hr = MFCreateEventQueue(&mut eq);
            if hr < 0 || eq.is_null() {
                return Err(hr);
            }
            let (mut width, mut height, mut fps) = (default_w, default_h, default_fps.max(1));
            if let Ok(reader) = WindowsVirtualCameraReader::open_named(mapping_name) {
                if let Some((hdr, _)) = reader.read_latest_frame() {
                    if hdr.width >= 2
                        && hdr.height >= 2
                        && hdr.width % 2 == 0
                        && hdr.height % 2 == 0
                        && hdr.width as u64 * hdr.height as u64 <= u64::from(hdr.frame_bytes) / 4
                    {
                        width = hdr.width;
                        height = hdr.height;
                        fps = hdr.fps.max(1);
                    }
                }
            }
            let mt = match build_nv12_media_type(width, height, fps) {
                Ok(t) => t,
                Err(e) => {
                    com_release(eq);
                    return Err(e);
                }
            };
            let mut sd: P = null_mut();
            let hr_sd = MFCreateStreamDescriptor(0, 1, &mt, &mut sd);
            if hr_sd < 0 || sd.is_null() {
                com_release(mt);
                com_release(eq);
                return Err(hr_sd);
            }
            for result in [
                attr_set_guid(sd, &STREAM_CATEGORY, &VIDEO_CAPTURE),
                attr_set_u32(sd, &STREAM_ID, 0),
                attr_set_u32(sd, &FRAME_SOURCE_TYPES, 1),
                attr_set_u32(sd, &FRAME_SERVER_SHARED, 1),
            ] {
                if result < 0 {
                    com_release(mt);
                    com_release(sd);
                    com_release(eq);
                    return Err(result);
                }
            }
            // Set current media type on the stream's IMFMediaTypeHandler (slot 34 -> slot 6).
            let sd_tbl = *sd.cast::<*const P>();
            let get_handler: unsafe extern "system" fn(P, *mut P) -> HResult =
                std::mem::transmute(*sd_tbl.add(34));
            let mut handler: P = null_mut();
            let mut hr = get_handler(sd, &mut handler);
            if hr >= 0 && !handler.is_null() {
                let htbl = *handler.cast::<*const P>();
                let set_cur: unsafe extern "system" fn(P, P) -> HResult =
                    std::mem::transmute(*htbl.add(6));
                hr = set_cur(handler, mt);
                com_release(handler);
            } else if hr >= 0 {
                hr = E_FAIL;
            }
            com_release(mt);
            if hr < 0 {
                com_release(sd);
                com_release(eq);
                return Err(hr);
            }

            let mut pd: P = null_mut();
            let hr_pd = MFCreatePresentationDescriptor(1, &sd, &mut pd);
            if hr_pd < 0 || pd.is_null() {
                com_release(sd);
                com_release(eq);
                return Err(hr_pd);
            }
            // Select stream 0 by default (IMFPresentationDescriptor::SelectStream = slot 35).
            let pd_tbl = *pd.cast::<*const P>();
            let sel: unsafe extern "system" fn(P, u32) -> HResult =
                std::mem::transmute(*pd_tbl.add(35));
            let mut attributes = null_mut();
            let selected = sel(pd, 0);
            let hr = if selected < 0 {
                selected
            } else {
                MFCreateAttributes(&mut attributes, 4)
            };
            if hr < 0 {
                com_release(pd);
                com_release(sd);
                com_release(eq);
                return Err(hr);
            }

            ACTIVE_OBJECTS.fetch_add(1, Ordering::Relaxed);
            Ok(Box::into_raw(Box::new(Self {
                vtbl: &MEDIA_SOURCE_VTBL,
                control: &CONTROL_VTBL,
                services: &SERVICE_VTBL,
                attributes,
                refs: AtomicU32::new(1),
                event_queue: eq,
                presentation_desc: pd,
                stream_desc: sd,
                mapping_name: mapping_name.to_owned(),
                width,
                height,
                fps,
                state: Mutex::new(SourceState {
                    shutdown: false,
                    started: false,
                    stream: null_mut(),
                }),
            })))
        }
    }

    // Frame Server requires IMFGetService even on software sources that
    // have no optional services. Share the source's identity and lifetime.
    #[repr(C)]
    struct ServiceVtbl {
        query: unsafe extern "system" fn(P, *const ComGuid, *mut P) -> HResult,
        add: unsafe extern "system" fn(P) -> u32,
        release: unsafe extern "system" fn(P) -> u32,
        get: unsafe extern "system" fn(P, *const ComGuid, *const ComGuid, *mut P) -> HResult,
    }
    static SERVICE_VTBL: ServiceVtbl = ServiceVtbl {
        query: service_query,
        add: service_add,
        release: service_release,
        get: get_service,
    };
    unsafe fn service_owner(this: P) -> P {
        // SAFETY: source_qi returns the address of this repr(C) field
        // with a reference on the containing source.
        this.byte_sub(std::mem::offset_of!(DiscVcamMediaSource, services))
    }
    unsafe extern "system" fn service_query(this: P, iid: *const ComGuid, out: *mut P) -> HResult {
        source_qi(service_owner(this), iid, out)
    }
    unsafe extern "system" fn service_add(this: P) -> u32 {
        source_add_ref(service_owner(this))
    }
    unsafe extern "system" fn service_release(this: P) -> u32 {
        source_release(service_owner(this))
    }
    unsafe extern "system" fn get_service(
        _: P,
        _: *const ComGuid,
        _: *const ComGuid,
        out: *mut P,
    ) -> HResult {
        if out.is_null() {
            return E_POINTER;
        }
        *out = null_mut();
        MF_E_UNSUPPORTED_SERVICE
    }

    // IKsControl is a secondary COM interface. A software source exposes
    // no hardware property sets and must return ERROR_SET_NOT_FOUND.
    type KsRequest = unsafe extern "system" fn(P, P, u32, P, u32, *mut u32) -> HResult;
    #[repr(C)]
    struct ControlVtbl {
        query: unsafe extern "system" fn(P, *const ComGuid, *mut P) -> HResult,
        add: unsafe extern "system" fn(P) -> u32,
        release: unsafe extern "system" fn(P) -> u32,
        property: KsRequest,
        method: KsRequest,
        event: KsRequest,
    }
    static CONTROL_VTBL: ControlVtbl = ControlVtbl {
        query: control_qi,
        add: control_add,
        release: control_release,
        property: unsupported,
        method: unsupported,
        event: unsupported,
    };
    unsafe fn owner(this: P) -> P {
        // SAFETY: QueryInterface returns only the address of the control
        // vtable field in a live, reference-counted repr(C) media source.
        this.byte_sub(std::mem::offset_of!(DiscVcamMediaSource, control))
    }
    unsafe extern "system" fn control_qi(this: P, iid: *const ComGuid, out: *mut P) -> HResult {
        source_qi(owner(this), iid, out)
    }
    unsafe extern "system" fn control_add(this: P) -> u32 {
        source_add_ref(owner(this))
    }
    unsafe extern "system" fn control_release(this: P) -> u32 {
        source_release(owner(this))
    }
    unsafe extern "system" fn unsupported(
        _: P,
        _: P,
        _: u32,
        _: P,
        _: u32,
        used: *mut u32,
    ) -> HResult {
        if !used.is_null() {
            *used = 0;
        }
        0x80070492u32 as i32
    }

    unsafe extern "system" fn source_attributes(this: P, out: *mut P) -> HResult {
        if out.is_null() {
            return E_POINTER;
        }
        let source = &*this.cast::<DiscVcamMediaSource>();
        *out = source.attributes;
        com_addref(*out);
        S_OK
    }
    unsafe extern "system" fn stream_attributes(this: P, index: u32, out: *mut P) -> HResult {
        if out.is_null() {
            return E_POINTER;
        }
        if index != 0 {
            *out = null_mut();
            return E_INVALIDARG;
        }
        let source = &*this.cast::<DiscVcamMediaSource>();
        // IMFStreamDescriptor inherits IMFAttributes.
        *out = source.stream_desc;
        com_addref(*out);
        S_OK
    }
    unsafe extern "system" fn source_set_manager(_: P, _: P) -> HResult {
        // This source supplies system-memory NV12 buffers only.
        0x80004001u32 as i32
    }

    unsafe extern "system" fn source_qi(this: P, riid: *const ComGuid, ppv: *mut P) -> HResult {
        if ppv.is_null() || riid.is_null() {
            return E_POINTER;
        }
        *ppv = null_mut();
        let id = *riid;
        if id == GET_SERVICE {
            let s = this.cast::<DiscVcamMediaSource>();
            source_add_ref(this);
            *ppv = std::ptr::addr_of_mut!((*s).services).cast();
            S_OK
        } else if id == KS_CONTROL {
            let s = this.cast::<DiscVcamMediaSource>();
            source_add_ref(this);
            *ppv = std::ptr::addr_of_mut!((*s).control).cast();
            S_OK
        } else if id == IID_IUNKNOWN
            || id == IID_IMF_MEDIA_EVENT_GENERATOR
            || id == IID_IMF_MEDIA_SOURCE
            || id == SOURCE_EX
        {
            source_add_ref(this);
            *ppv = this;
            S_OK
        } else {
            E_NOINTERFACE
        }
    }

    unsafe extern "system" fn source_add_ref(this: P) -> u32 {
        let s = &*(this as *const DiscVcamMediaSource);
        s.refs.fetch_add(1, Ordering::Relaxed) + 1
    }

    unsafe extern "system" fn source_release(this: P) -> u32 {
        let s = &*(this as *const DiscVcamMediaSource);
        let prev = s.refs.fetch_sub(1, Ordering::AcqRel);
        if prev == 1 {
            if let Ok(mut st) = s.state.lock() {
                if !st.stream.is_null() {
                    (*st.stream).mark_shutdown();
                    stream_release(st.stream.cast());
                    st.stream = null_mut();
                }
            }
            let boxed = Box::from_raw(this as *mut DiscVcamMediaSource);
            com_release(boxed.attributes);
            com_release(boxed.presentation_desc);
            com_release(boxed.stream_desc);
            com_release(boxed.event_queue);
            ACTIVE_OBJECTS.fetch_sub(1, Ordering::Relaxed);
            0
        } else {
            prev - 1
        }
    }

    unsafe extern "system" fn source_get_event(this: P, flags: u32, pp_ev: *mut P) -> HResult {
        let s = &*(this as *const DiscVcamMediaSource);
        let tbl = *s.event_queue.cast::<*const P>();
        let f: unsafe extern "system" fn(P, u32, *mut P) -> HResult =
            std::mem::transmute(*tbl.add(3));
        f(s.event_queue, flags, pp_ev)
    }

    unsafe extern "system" fn source_begin_get_event(this: P, cb: P, state: P) -> HResult {
        let s = &*(this as *const DiscVcamMediaSource);
        let tbl = *s.event_queue.cast::<*const P>();
        let f: unsafe extern "system" fn(P, P, P) -> HResult = std::mem::transmute(*tbl.add(4));
        f(s.event_queue, cb, state)
    }

    unsafe extern "system" fn source_end_get_event(this: P, res: P, pp_ev: *mut P) -> HResult {
        let s = &*(this as *const DiscVcamMediaSource);
        let tbl = *s.event_queue.cast::<*const P>();
        let f: unsafe extern "system" fn(P, P, *mut P) -> HResult =
            std::mem::transmute(*tbl.add(5));
        f(s.event_queue, res, pp_ev)
    }

    unsafe extern "system" fn source_queue_event(
        this: P,
        met: u32,
        ext: *const ComGuid,
        hr: HResult,
        pv: *const PropVariant,
    ) -> HResult {
        let s = &*(this as *const DiscVcamMediaSource);
        let tbl = *s.event_queue.cast::<*const P>();
        let f: unsafe extern "system" fn(
            P,
            u32,
            *const ComGuid,
            HResult,
            *const PropVariant,
        ) -> HResult = std::mem::transmute(*tbl.add(7));
        f(s.event_queue, met, ext, hr, pv)
    }

    unsafe extern "system" fn source_get_characteristics(this: P, pdw: *mut u32) -> HResult {
        if pdw.is_null() {
            return E_POINTER;
        }
        let s = &*(this as *const DiscVcamMediaSource);
        if s.state.lock().map(|g| g.shutdown).unwrap_or(true) {
            return MF_E_SHUTDOWN;
        }
        *pdw = MFMEDIASOURCE_IS_LIVE;
        S_OK
    }

    unsafe extern "system" fn source_create_pd(this: P, pp_pd: *mut P) -> HResult {
        if pp_pd.is_null() {
            return E_POINTER;
        }
        let s = &*(this as *const DiscVcamMediaSource);
        if s.state.lock().map(|g| g.shutdown).unwrap_or(true) {
            return MF_E_SHUTDOWN;
        }
        // IMFPresentationDescriptor::Clone = slot 37
        let tbl = *s.presentation_desc.cast::<*const P>();
        let clone_fn: unsafe extern "system" fn(P, *mut P) -> HResult =
            std::mem::transmute(*tbl.add(37));
        clone_fn(s.presentation_desc, pp_pd)
    }

    unsafe extern "system" fn source_start(
        this: P,
        _pd: P,
        _time_fmt: *const ComGuid,
        start_pos: *const PropVariant,
    ) -> HResult {
        let s = &*(this as *const DiscVcamMediaSource);
        let Ok(mut st) = s.state.lock() else {
            return E_FAIL;
        };
        if st.shutdown {
            return MF_E_SHUTDOWN;
        }
        let created_new = if st.stream.is_null() {
            match DiscVcamMediaStream::create(
                this,
                s.stream_desc,
                &s.mapping_name,
                s.width,
                s.height,
                s.fps,
            ) {
                Ok(stream) => {
                    st.stream = stream;
                    true
                }
                Err(hr) => return hr,
            }
        } else {
            false
        };
        st.started = true;
        let stream_ptr = st.stream;
        stream_set_state(stream_ptr.cast(), 2);
        drop(st);

        let pv = if start_pos.is_null() {
            &PropVariant::EMPTY as *const PropVariant
        } else {
            start_pos
        };
        {
            let tbl = *s.event_queue.cast::<*const P>();
            let q_unk: unsafe extern "system" fn(P, u32, *const ComGuid, HResult, P) -> HResult =
                std::mem::transmute(*tbl.add(8));
            let event = if created_new {
                ME_NEW_STREAM
            } else {
                ME_UPDATED_STREAM
            };
            let hr = q_unk(s.event_queue, event, &GUID_NULL, S_OK, stream_ptr.cast());
            if hr < 0 {
                return hr;
            }
        }
        let hr = (*stream_ptr).queue_event_var(ME_STREAM_STARTED, &GUID_NULL, S_OK, pv);
        if hr < 0 {
            return hr;
        }
        source_queue_event(this, ME_SOURCE_STARTED, &GUID_NULL, S_OK, pv)
    }

    unsafe extern "system" fn source_stop(this: P) -> HResult {
        let s = &*(this as *const DiscVcamMediaSource);
        let Ok(mut st) = s.state.lock() else {
            return E_FAIL;
        };
        if st.shutdown {
            return MF_E_SHUTDOWN;
        }
        st.started = false;
        let stream_ptr = st.stream;
        if !stream_ptr.is_null() {
            stream_set_state(stream_ptr.cast(), 0);
        }
        drop(st);
        let _ = source_queue_event(
            this,
            ME_SOURCE_STOPPED,
            &GUID_NULL,
            S_OK,
            &PropVariant::EMPTY,
        );
        if !stream_ptr.is_null() {
            let _ = (*stream_ptr).queue_event_var(
                ME_STREAM_STOPPED,
                &GUID_NULL,
                S_OK,
                &PropVariant::EMPTY,
            );
        }
        S_OK
    }

    unsafe extern "system" fn source_pause(_this: P) -> HResult {
        MF_E_INVALID_STATE_TRANSITION
    }

    unsafe extern "system" fn source_shutdown(this: P) -> HResult {
        let s = &*(this as *const DiscVcamMediaSource);
        let Ok(mut st) = s.state.lock() else {
            return E_FAIL;
        };
        if st.shutdown {
            return S_OK;
        }
        st.shutdown = true;
        st.started = false;
        if !st.stream.is_null() {
            (*st.stream).mark_shutdown();
        }
        drop(st);
        let tbl = *s.event_queue.cast::<*const P>();
        let shut: unsafe extern "system" fn(P) -> HResult = std::mem::transmute(*tbl.add(9));
        let _ = shut(s.event_queue);
        S_OK
    }

    // ---- IClassFactory implementation (`DiscVcamClassFactory`) ----

    #[repr(C)]
    struct ClassFactoryVtbl {
        query_interface: unsafe extern "system" fn(P, *const ComGuid, *mut P) -> HResult,
        add_ref: unsafe extern "system" fn(P) -> u32,
        release: unsafe extern "system" fn(P) -> u32,
        create_instance: unsafe extern "system" fn(P, P, *const ComGuid, *mut P) -> HResult,
        lock_server: unsafe extern "system" fn(P, i32) -> HResult,
    }

    static CLASS_FACTORY_VTBL: ClassFactoryVtbl = ClassFactoryVtbl {
        query_interface: factory_qi,
        add_ref: factory_add_ref,
        release: factory_release,
        create_instance: factory_create_instance,
        lock_server: factory_lock_server,
    };

    #[repr(C)]
    struct DiscVcamClassFactory {
        vtbl: *const ClassFactoryVtbl,
        refs: AtomicU32,
        mapping_name: String,
    }

    unsafe extern "system" fn factory_qi(this: P, riid: *const ComGuid, ppv: *mut P) -> HResult {
        if ppv.is_null() || riid.is_null() {
            return E_POINTER;
        }
        *ppv = null_mut();
        let id = *riid;
        if id == IID_IUNKNOWN || id == IID_ICLASS_FACTORY {
            factory_add_ref(this);
            *ppv = this;
            S_OK
        } else {
            E_NOINTERFACE
        }
    }

    unsafe extern "system" fn factory_add_ref(this: P) -> u32 {
        let f = &*(this as *const DiscVcamClassFactory);
        f.refs.fetch_add(1, Ordering::Relaxed) + 1
    }

    unsafe extern "system" fn factory_release(this: P) -> u32 {
        let f = &*(this as *const DiscVcamClassFactory);
        let prev = f.refs.fetch_sub(1, Ordering::AcqRel);
        if prev == 1 {
            let _ = Box::from_raw(this as *mut DiscVcamClassFactory);
            ACTIVE_OBJECTS.fetch_sub(1, Ordering::Relaxed);
            0
        } else {
            prev - 1
        }
    }

    unsafe extern "system" fn factory_create_instance(
        this: P,
        outer: P,
        riid: *const ComGuid,
        ppv: *mut P,
    ) -> HResult {
        if ppv.is_null() || riid.is_null() {
            return E_POINTER;
        }
        *ppv = null_mut();
        if !outer.is_null() {
            return CLASS_E_NOAGGREGATION;
        }
        let f = &*(this as *const DiscVcamClassFactory);
        let src = match DiscVcamMediaSource::create_for_mapping(&f.mapping_name, 1280, 720, 30) {
            Ok(p) => p,
            Err(hr) => return hr,
        };
        let hr = source_qi(src.cast(), riid, ppv);
        source_release(src.cast());
        hr
    }

    unsafe extern "system" fn factory_lock_server(_this: P, lock: i32) -> HResult {
        if lock != 0 {
            SERVER_LOCKS.fetch_add(1, Ordering::Relaxed);
        } else {
            SERVER_LOCKS.fetch_sub(1, Ordering::Relaxed);
        }
        S_OK
    }

    /// Standard Win32 COM `DllGetClassObject` implementation for `disc_vcam_source.dll`.
    ///
    /// # Safety
    /// Caller must pass valid COM `rclsid`, `riid`, and writable `ppv` pointers.
    pub unsafe fn dll_get_class_object(
        rclsid: *const ComGuid,
        riid: *const ComGuid,
        ppv: *mut P,
    ) -> HResult {
        if rclsid.is_null() || riid.is_null() || ppv.is_null() {
            return E_INVALIDARG;
        }
        *ppv = null_mut();
        if *rclsid != CLSID_DISC_VCAM_SOURCE {
            return CLASS_E_CLASSNOTAVAILABLE;
        }
        ACTIVE_OBJECTS.fetch_add(1, Ordering::Relaxed);
        let factory = Box::into_raw(Box::new(DiscVcamClassFactory {
            vtbl: &CLASS_FACTORY_VTBL,
            refs: AtomicU32::new(1),
            mapping_name: if WindowsVirtualCameraReader::open_named(VCAM_SERVICE_MAPPING).is_ok() {
                VCAM_SERVICE_MAPPING
            } else if WindowsVirtualCameraReader::open_named(VCAM_DEFAULT_MAPPING).is_ok() {
                VCAM_DEFAULT_MAPPING
            } else if service_provider().is_some() {
                VCAM_SERVICE_MAPPING
            } else {
                VCAM_DEFAULT_MAPPING
            }
            .to_owned(),
        }));
        let hr = factory_qi(factory.cast(), riid, ppv);
        factory_release(factory.cast());
        hr
    }

    /// Standard Win32 COM `DllCanUnloadNow` implementation for `disc_vcam_source.dll`.
    pub fn dll_can_unload_now() -> HResult {
        if ACTIVE_OBJECTS.load(Ordering::Acquire) == 0 && SERVER_LOCKS.load(Ordering::Acquire) == 0
        {
            S_OK
        } else {
            S_FALSE
        }
    }

    /// Create an isolated `DiscVcamMediaSource` backed by a custom shared-memory
    /// mapping name (used for live in-process COM end-to-end verification).
    #[cfg(test)]
    pub(crate) unsafe fn create_test_media_source(
        mapping_name: &str,
        w: u32,
        h: u32,
        fps: u32,
    ) -> Result<P, HResult> {
        DiscVcamMediaSource::create_for_mapping(mapping_name, w, h, fps).map(|p| p.cast())
    }
}

#[cfg(windows)]
pub use win_com::{
    dll_can_unload_now, dll_get_class_object, register_camera_service, register_vcam_com_server,
    registered_vcam_dll_path, service_provider, unregister_camera_service,
    unregister_vcam_com_server,
};

#[cfg(not(windows))]
pub fn register_vcam_com_server(_dll_path: &Path) -> Result<(), String> {
    Err("Windows Virtual Camera COM registration is only available on Windows".into())
}

#[cfg(not(windows))]
pub fn unregister_vcam_com_server() -> Result<(), String> {
    Err("Windows Virtual Camera COM unregistration is only available on Windows".into())
}

#[cfg(not(windows))]
pub fn registered_vcam_dll_path() -> Option<String> {
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn vcam_com_guids_and_bgra_to_nv12_bt709_conversion_are_exact() {
        assert_eq!(std::mem::size_of::<ComGuid>(), 16);
        assert_eq!(CLSID_DISC_VCAM_SOURCE.d1, 0xD15C_1B0A);
        // Solid bright white BGRA (255,255,255,255) -> Y=235, U=128, V=128
        let bgra = vec![255u8; 4 * 4 * 4];
        let mut nv12 = vec![0u8; 4 * 4 * 3 / 2];
        bgra_to_nv12_bt709(&bgra, 4, 4, &mut nv12);
        assert!(nv12[..16].iter().all(|&y| (234..=236).contains(&y)));
        assert!(nv12[16..].iter().all(|&uv| (127..=129).contains(&uv)));
    }

    #[cfg(windows)]
    #[test]
    fn mf_mt_interlace_mode_guid_matches_windows_sdk() {
        // Windows SDK mfapi.h:
        // DEFINE_GUID(MF_MT_INTERLACE_MODE, 0xe2724bb8, 0xe676, 0x4806,
        //             0xb4, 0xb2, 0xa8, 0xd6, 0xef, 0xb4, 0x4c, 0xcd);
        assert_eq!(
            win_com::MF_MT_INTERLACE_MODE,
            ComGuid {
                d1: 0xE272_4BB8,
                d2: 0xE676,
                d3: 0x4806,
                d4: [0xB4, 0xB2, 0xA8, 0xD6, 0xEF, 0xB4, 0x4C, 0xCD],
            }
        );
    }

    #[cfg(windows)]
    #[test]
    fn live_windows_vcam_com_media_source_delivers_nv12_samples_from_ipc_ring() {
        verify_live_vcam_com_pipeline(&format!("Local\\DiscLibVcamComTest_{}", std::process::id()));
    }

    #[cfg(windows)]
    #[test]
    fn live_windows_vcam_com_media_source_delivers_nv12_samples_from_service_pipe() {
        verify_live_vcam_com_pipeline(&format!(
            "\\\\.\\pipe\\DiscLibVcamComSvc_{}",
            std::process::id()
        ));
    }

    #[cfg(windows)]
    fn verify_live_vcam_com_pipeline(map_name: &str) {
        use crate::vcam_win::WindowsVirtualCamera;
        use std::ffi::c_void;
        use std::ptr::{null, null_mut};

        #[link(name = "mfplat")]
        extern "system" {
            fn MFStartup(version: u32, flags: u32) -> i32;
            fn MFShutdown() -> i32;
            fn MFGetSystemTime() -> i64;
        }

        let (w, h) = (64u32, 64u32);
        let mut producer = WindowsVirtualCamera::open_named(map_name, w, h).unwrap();
        // Publish solid bright cyan-white BGRA frame (B=255, G=255, R=255, A=255).
        let frame = vec![255u8; (w * h * 4) as usize];
        producer.publish_bgra(w, h, 30, 120, &frame).unwrap();

        unsafe {
            assert!(MFStartup(0x0002_0070, 0) >= 0);

            // Verify DllGetClassObject returns IClassFactory for CLSID_DISC_VCAM_SOURCE.
            let mut factory: *mut c_void = null_mut();
            let hr_f =
                dll_get_class_object(&CLSID_DISC_VCAM_SOURCE, &IID_ICLASS_FACTORY, &mut factory);
            assert_eq!(hr_f, 0);
            assert!(!factory.is_null());
            let ftbl = *factory.cast::<*const *mut c_void>();
            let f_rel: unsafe extern "system" fn(*mut c_void) -> u32 =
                std::mem::transmute(*ftbl.add(2));
            // Frame Server can request IMFGetService directly at creation.
            // The source has no auxiliary services, but supports discovery.
            let create: unsafe extern "system" fn(
                *mut c_void,
                *mut c_void,
                *const ComGuid,
                *mut *mut c_void,
            ) -> i32 = std::mem::transmute(*ftbl.add(3));
            let mut services = null_mut();
            assert_eq!(
                create(factory, null_mut(), &win_com::GET_SERVICE, &mut services),
                0
            );
            assert!(!services.is_null());
            f_rel(factory);
            let table = *services.cast::<*const *mut c_void>();
            let query: unsafe extern "system" fn(
                *mut c_void,
                *const ComGuid,
                *mut *mut c_void,
            ) -> i32 = std::mem::transmute(*table);
            let mut parent = null_mut();
            assert_eq!(query(services, &IID_IMF_MEDIA_SOURCE, &mut parent), 0);
            assert!(!parent.is_null());
            let get_service: unsafe extern "system" fn(
                *mut c_void,
                *const ComGuid,
                *const ComGuid,
                *mut *mut c_void,
            ) -> i32 = std::mem::transmute(*table.add(3));
            let mut result = parent;
            assert_eq!(
                get_service(
                    services,
                    &CLSID_DISC_VCAM_SOURCE,
                    &IID_IUNKNOWN,
                    &mut result
                ),
                0xC00D36BAu32 as i32
            );
            assert!(result.is_null());
            let service_release: unsafe extern "system" fn(*mut c_void) -> u32 =
                std::mem::transmute(*table.add(2));
            assert_eq!(service_release(services), 1);
            let parent_release: unsafe extern "system" fn(*mut c_void) -> u32 =
                std::mem::transmute(*(*parent.cast::<*const *mut c_void>()).add(2));
            assert_eq!(parent_release(parent), 0);

            // Drive full IMFMediaSource -> MENewStream -> IMFMediaStream -> RequestSample -> MEMediaSample!
            let src = win_com::create_test_media_source(map_name, w, h, 30)
                .expect("DiscVcamMediaSource creation must succeed");
            let stbl = *src.cast::<*const *mut c_void>();
            let get_event: unsafe extern "system" fn(*mut c_void, u32, *mut *mut c_void) -> i32 =
                std::mem::transmute(*stbl.add(3));
            let get_chars: unsafe extern "system" fn(*mut c_void, *mut u32) -> i32 =
                std::mem::transmute(*stbl.add(7));
            let create_pd: unsafe extern "system" fn(*mut c_void, *mut *mut c_void) -> i32 =
                std::mem::transmute(*stbl.add(8));
            let start: unsafe extern "system" fn(
                *mut c_void,
                *mut c_void,
                *const ComGuid,
                *const c_void,
            ) -> i32 = std::mem::transmute(*stbl.add(9));
            let stop: unsafe extern "system" fn(*mut c_void) -> i32 =
                std::mem::transmute(*stbl.add(10));
            let shutdown: unsafe extern "system" fn(*mut c_void) -> i32 =
                std::mem::transmute(*stbl.add(12));
            let release: unsafe extern "system" fn(*mut c_void) -> u32 =
                std::mem::transmute(*stbl.add(2));

            let check_interface = |object: *mut c_void, id: &ComGuid| {
                let table = *object.cast::<*const *mut c_void>();
                let query: unsafe extern "system" fn(
                    *mut c_void,
                    *const ComGuid,
                    *mut *mut c_void,
                ) -> i32 = std::mem::transmute(*table);
                let mut result = null_mut();
                assert_eq!(query(object, id, &mut result), 0);
                assert!(!result.is_null());
                let release: unsafe extern "system" fn(*mut c_void) -> u32 =
                    std::mem::transmute(*(*result.cast::<*const *mut c_void>()).add(2));
                release(result);
            };
            check_interface(src, &win_com::SOURCE_EX);
            check_interface(src, &win_com::GET_SERVICE);
            let mut chars = 0u32;
            assert_eq!(get_chars(src, &mut chars), 0);
            assert_eq!(chars & 1, 1, "must report MFMEDIASOURCE_IS_LIVE");

            let mut pd: *mut c_void = null_mut();
            assert_eq!(create_pd(src, &mut pd), 0);
            assert!(!pd.is_null());

            // Verify the negotiated stream media type sets MF_MT_INTERLACE_MODE using the
            // exact Windows SDK GUID {E2724BB8-E676-4806-B4B2-A8D6EFB44CCD} to Progressive (2).
            let pd_tbl_chk = *pd.cast::<*const *mut c_void>();
            // IMFPresentationDescriptor::GetStreamDescriptorByIndex = slot 34
            let get_sd: unsafe extern "system" fn(
                *mut c_void,
                u32,
                *mut i32,
                *mut *mut c_void,
            ) -> i32 = std::mem::transmute(*pd_tbl_chk.add(34));
            let mut selected = 0i32;
            let mut sd: *mut c_void = null_mut();
            assert_eq!(get_sd(pd, 0, &mut selected, &mut sd), 0);
            assert_ne!(selected, 0);
            let sd_tbl = *sd.cast::<*const *mut c_void>();
            let get_handler: unsafe extern "system" fn(*mut c_void, *mut *mut c_void) -> i32 =
                std::mem::transmute(*sd_tbl.add(34));
            let mut handler: *mut c_void = null_mut();
            assert_eq!(get_handler(sd, &mut handler), 0);
            let h_tbl = *handler.cast::<*const *mut c_void>();
            // IMFMediaTypeHandler::GetCurrentMediaType = slot 7
            let get_mt: unsafe extern "system" fn(*mut c_void, *mut *mut c_void) -> i32 =
                std::mem::transmute(*h_tbl.add(7));
            let mut mt: *mut c_void = null_mut();
            assert_eq!(get_mt(handler, &mut mt), 0);
            let mt_tbl = *mt.cast::<*const *mut c_void>();
            // IMFAttributes::GetUINT32 = slot 7
            let get_u32: unsafe extern "system" fn(*mut c_void, *const ComGuid, *mut u32) -> i32 =
                std::mem::transmute(*mt_tbl.add(7));
            let sdk_interlace_guid = ComGuid {
                d1: 0xE272_4BB8,
                d2: 0xE676,
                d3: 0x4806,
                d4: [0xB4, 0xB2, 0xA8, 0xD6, 0xEF, 0xB4, 0x4C, 0xCD],
            };
            let mut interlace_mode = 0u32;
            assert_eq!(get_u32(mt, &sdk_interlace_guid, &mut interlace_mode), 0);
            assert_eq!(
                interlace_mode, 2,
                "expected MFVideoInterlace_Progressive (2)"
            );
            let rel_mt: unsafe extern "system" fn(*mut c_void) -> u32 =
                std::mem::transmute(*mt_tbl.add(2));
            let rel_h: unsafe extern "system" fn(*mut c_void) -> u32 =
                std::mem::transmute(*h_tbl.add(2));
            let rel_sd: unsafe extern "system" fn(*mut c_void) -> u32 =
                std::mem::transmute(*sd_tbl.add(2));
            rel_mt(mt);
            rel_h(handler);
            rel_sd(sd);

            assert_eq!(start(src, pd, null(), null()), 0);

            // First event on source queue must be MENewStream (205) carrying our IMFMediaStream!
            let mut ev: *mut c_void = null_mut();
            assert_eq!(get_event(src, 0, &mut ev), 0);
            assert!(!ev.is_null());
            let ev_tbl = *ev.cast::<*const *mut c_void>();
            // IMFMediaEvent: GetType = 33, GetValue = 36
            let ev_type_fn: unsafe extern "system" fn(*mut c_void, *mut u32) -> i32 =
                std::mem::transmute(*ev_tbl.add(33));
            let ev_val_fn: unsafe extern "system" fn(*mut c_void, *mut [u64; 3]) -> i32 =
                std::mem::transmute(*ev_tbl.add(36));
            let ev_rel: unsafe extern "system" fn(*mut c_void) -> u32 =
                std::mem::transmute(*ev_tbl.add(2));
            let mut met = 0u32;
            assert_eq!(ev_type_fn(ev, &mut met), 0);
            assert_eq!(met, 205, "expected MENewStream");

            let mut pv = [0u64; 3];
            assert_eq!(ev_val_fn(ev, &mut pv), 0);
            let stream = pv[1] as *mut c_void;
            assert!(!stream.is_null());
            check_interface(stream, &win_com::STREAM_EXTENDED);
            let stream_tbl = *stream.cast::<*const *mut c_void>();
            let stream_get_ev: unsafe extern "system" fn(
                *mut c_void,
                u32,
                *mut *mut c_void,
            ) -> i32 = std::mem::transmute(*stream_tbl.add(3));
            let stream_req: unsafe extern "system" fn(*mut c_void, *mut c_void) -> i32 =
                std::mem::transmute(*stream_tbl.add(9));
            let stream_rel: unsafe extern "system" fn(*mut c_void) -> u32 =
                std::mem::transmute(*stream_tbl.add(2));

            // Drain MEStreamStarted (202), then RequestSample -> drain MEMediaSample (213)!
            let mut sev1: *mut c_void = null_mut();
            assert_eq!(stream_get_ev(stream, 0, &mut sev1), 0);
            let s1tbl = *sev1.cast::<*const *mut c_void>();
            let s1_rel: unsafe extern "system" fn(*mut c_void) -> u32 =
                std::mem::transmute(*s1tbl.add(2));
            s1_rel(sev1);

            let before_request = MFGetSystemTime();
            assert_eq!(stream_req(stream, null_mut()), 0);
            let mut sev2: *mut c_void = null_mut();
            assert_eq!(stream_get_ev(stream, 0, &mut sev2), 0);
            let s2tbl = *sev2.cast::<*const *mut c_void>();
            let s2_type: unsafe extern "system" fn(*mut c_void, *mut u32) -> i32 =
                std::mem::transmute(*s2tbl.add(33));
            let s2_val: unsafe extern "system" fn(*mut c_void, *mut [u64; 3]) -> i32 =
                std::mem::transmute(*s2tbl.add(36));
            let s2_rel: unsafe extern "system" fn(*mut c_void) -> u32 =
                std::mem::transmute(*s2tbl.add(2));
            let mut smet = 0u32;
            assert_eq!(s2_type(sev2, &mut smet), 0);
            assert_eq!(smet, 213, "expected MEMediaSample");
            let mut spv = [0u64; 3];
            assert_eq!(s2_val(sev2, &mut spv), 0);
            let sample = spv[1] as *mut c_void;
            assert!(!sample.is_null());

            // Verify sample buffer length matches 64x64 NV12 (6,144 bytes).
            let smpl_tbl = *sample.cast::<*const *mut c_void>();
            let get_time: unsafe extern "system" fn(*mut c_void, *mut i64) -> i32 =
                std::mem::transmute(*smpl_tbl.add(35));
            let mut sample_time = 0;
            assert_eq!(get_time(sample, &mut sample_time), 0);
            assert!((before_request..=MFGetSystemTime()).contains(&sample_time));
            // IMFSample::GetTotalLength = slot 45
            let get_tot: unsafe extern "system" fn(*mut c_void, *mut u32) -> i32 =
                std::mem::transmute(*smpl_tbl.add(45));
            let smpl_rel: unsafe extern "system" fn(*mut c_void) -> u32 =
                std::mem::transmute(*smpl_tbl.add(2));
            let mut tot_len = 0u32;
            assert_eq!(get_tot(sample, &mut tot_len), 0);
            assert_eq!(tot_len, w * h * 3 / 2);
            let contiguous: unsafe extern "system" fn(*mut c_void, *mut *mut c_void) -> i32 =
                std::mem::transmute(*smpl_tbl.add(41));
            let mut buffer = null_mut();
            assert_eq!(contiguous(sample, &mut buffer), 0);
            let table = *buffer.cast::<*const *mut c_void>();
            let lock: unsafe extern "system" fn(
                *mut c_void,
                *mut *mut u8,
                *mut u32,
                *mut u32,
            ) -> i32 = std::mem::transmute(*table.add(3));
            let unlock: unsafe extern "system" fn(*mut c_void) -> i32 =
                std::mem::transmute(*table.add(4));
            let release_buffer: unsafe extern "system" fn(*mut c_void) -> u32 =
                std::mem::transmute(*table.add(2));
            let mut bytes = null_mut();
            let mut length = 0;
            assert_eq!(lock(buffer, &mut bytes, null_mut(), &mut length), 0);
            assert_eq!(length, tot_len);
            let pixels = std::slice::from_raw_parts(bytes, length as usize);
            let (luma, chroma) = pixels.split_at((w * h) as usize);
            assert!(luma.iter().all(|&y| y == 235));
            assert!(chroma.iter().all(|&c| c.abs_diff(128) <= 1));
            assert_eq!(unlock(buffer), 0);
            release_buffer(buffer);

            smpl_rel(sample);
            s2_rel(sev2);
            stream_rel(stream);
            ev_rel(ev);
            let pd_tbl = *pd.cast::<*const *mut c_void>();
            let pd_rel: unsafe extern "system" fn(*mut c_void) -> u32 =
                std::mem::transmute(*pd_tbl.add(2));
            pd_rel(pd);

            assert_eq!(stop(src), 0);
            assert_eq!(shutdown(src), 0);
            release(src);
            let _ = MFShutdown();
        }
    }

    #[cfg(windows)]
    #[test]
    fn hkcu_com_registration_roundtrips_cleanly_without_admin() {
        let test_clsid = "{D15C1B0A-7F3E-4C21-9A4B-58E2F0A1C3FF}";
        let fake_dll = std::env::temp_dir().join("disc_vcam_source_test.dll");
        win_com::register_clsid_hkcu(test_clsid, "Disc Library Test VCam", &fake_dll).unwrap();
        let found = win_com::query_clsid_inproc_dll(test_clsid).expect("must query registered DLL");
        assert!(found.ends_with("disc_vcam_source_test.dll"));
        win_com::unregister_clsid_hkcu(test_clsid).unwrap();
        assert!(win_com::query_clsid_inproc_dll(test_clsid).is_none());
    }

    #[test]
    fn machine_registration_leaves_no_partial_hklm_when_staging_or_write_fails() {
        // 1. Missing DLL fails before staging or HKLM write.
        let mut staged = false;
        let mut registered = false;
        let mut rolled_back = false;
        let err = register_camera_service_tx(
            false,
            || {
                staged = true;
                Ok(())
            },
            || {
                registered = true;
                Ok(())
            },
            || rolled_back = true,
        )
        .unwrap_err();
        assert!(err.contains("DLL not found"));
        assert!(!staged && !registered && !rolled_back);

        // 2. Staging dir / ACL failure happens BEFORE HKLM write, leaving HKLM untouched.
        let mut registered = false;
        let mut rolled_back = false;
        let err = register_camera_service_tx(
            true,
            || Err("Camera staging directory ACL failed".into()),
            || {
                registered = true;
                Ok(())
            },
            || rolled_back = true,
        )
        .unwrap_err();
        assert!(err.contains("ACL failed"));
        assert!(
            !registered,
            "HKLM registration must not run if staging/ACL fails"
        );
        assert!(!rolled_back);

        // 3. Partial HKLM write failure triggers rollback to restore consistent state.
        let mut rolled_back = false;
        let err = register_camera_service_tx(
            true,
            || Ok(()),
            || Err("RegSetValueExW(InprocServer32) failed".into()),
            || rolled_back = true,
        )
        .unwrap_err();
        assert!(err.contains("InprocServer32"));
        assert!(
            rolled_back,
            "failed HKLM write must roll back partial registration"
        );

        // 4. Success path provisions staging first, then writes HKLM, without rollback.
        let order = std::cell::RefCell::new(Vec::new());
        let mut rolled_back = false;
        register_camera_service_tx(
            true,
            || {
                order.borrow_mut().push("stage");
                Ok(())
            },
            || {
                order.borrow_mut().push("register");
                Ok(())
            },
            || rolled_back = true,
        )
        .unwrap();
        assert_eq!(*order.borrow(), vec!["stage", "register"]);
        assert!(!rolled_back);
    }
}

/// Ordered transactional helper for machine camera service installation:
/// validate DLL -> provision staging dir & ACLs -> write HKLM (rolling back on error).
pub(crate) fn register_camera_service_tx<FStage, FReg, FRollback>(
    dll_exists: bool,
    provision_staging: FStage,
    write_registration: FReg,
    rollback_registration: FRollback,
) -> Result<(), String>
where
    FStage: FnOnce() -> Result<(), String>,
    FReg: FnOnce() -> Result<(), String>,
    FRollback: FnOnce(),
{
    if !dll_exists {
        return Err("Camera provider DLL not found".into());
    }
    provision_staging()?;
    if let Err(err) = write_registration() {
        rollback_registration();
        return Err(err);
    }
    Ok(())
}
