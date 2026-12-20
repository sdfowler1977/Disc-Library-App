//! Windows compute adapter discovery. DXCore supplies hardware identity; a
//! successful device creation is required before an adapter is selectable.

use super::{Device, DeviceInfo, Report};
use std::ffi::c_void;
use std::ptr;
use std::sync::OnceLock;

#[repr(C)]
#[derive(Clone, Copy)]
struct Guid(u32, u16, u16, [u8; 8]);

const FACTORY: Guid = Guid(
    0x78ee5945,
    0xc36e,
    0x4b13,
    [0xa6, 0x69, 0, 0x5d, 0xd1, 0x1c, 0x0f, 0x06],
);
const LIST: Guid = Guid(
    0x526c7776,
    0x40e9,
    0x459b,
    [0xb7, 0x11, 0xf3, 0x2a, 0xd7, 0x6d, 0xfc, 0x28],
);
const ADAPTER: Guid = Guid(
    0xf0db4c7f,
    0xfe5a,
    0x42a2,
    [0xbd, 0x62, 0xf2, 0xa6, 0xcf, 0x6f, 0xc8, 0x3e],
);
const ML: Guid = Guid(
    0xb71b0d41,
    0x1088,
    0x422f,
    [0xa2, 0x7c, 2, 0x50, 0xb7, 0xd3, 0xa9, 0x88],
);
const CORE: Guid = Guid(
    0x248e2800,
    0xa793,
    0x4724,
    [0xab, 0xaa, 0x23, 0xa6, 0xde, 0x1b, 0xe0, 0x90],
);
const GRAPHICS: Guid = Guid(
    0x0c9ece4d,
    0x2f6e,
    0x4f01,
    [0x8c, 0x96, 0xe8, 0x9e, 0x33, 0x1b, 0x47, 0xb1],
);
const NPU: Guid = Guid(
    0xd46140c4,
    0xadd7,
    0x451b,
    [0x9e, 0x56, 6, 0xfe, 0x8c, 0x3b, 0x58, 0xed],
);
const COMPUTE: Guid = Guid(
    0xe0b195da,
    0x58ef,
    0x4a22,
    [0x90, 0xf1, 0x1f, 0x28, 0x16, 0x9c, 0xab, 0x8d],
);
const GPU: Guid = Guid(
    0xb69eb219,
    0x3ded,
    0x4464,
    [0x97, 0x9f, 0xa0, 0x0b, 0xd4, 0x68, 0x70, 0x06],
);
const D3D_DEVICE: Guid = Guid(
    0x189819f1,
    0x1db6,
    0x4b57,
    [0xbe, 0x54, 0x18, 0x21, 0x33, 0x9b, 0x85, 0xf7],
);

#[link(name = "kernel32")]
extern "system" {
    fn LoadLibraryExW(name: *const u16, file: *mut c_void, flags: u32) -> *mut c_void;
    fn GetProcAddress(module: *mut c_void, name: *const u8) -> *mut c_void;
}

fn library(name: &str) -> Result<*mut c_void, String> {
    let wide: Vec<u16> = name.encode_utf16().chain([0]).collect();
    // LOAD_LIBRARY_SEARCH_SYSTEM32 prevents current-directory DLL substitution.
    // SAFETY: `wide` is NUL terminated and the system search flag restricts
    // the load to the operating system directory.
    let module = unsafe { LoadLibraryExW(wide.as_ptr(), ptr::null_mut(), 0x800) };
    if module.is_null() {
        Err(format!("{name} is unavailable"))
    } else {
        Ok(module)
    }
}

fn dxcore() -> Result<*mut c_void, String> {
    static HANDLE: OnceLock<Option<usize>> = OnceLock::new();
    HANDLE
        .get_or_init(|| library("dxcore.dll").ok().map(|p| p as usize))
        .map(|p| p as *mut c_void)
        .ok_or_else(|| "DXCore is unavailable".into())
}

pub(super) fn d3d12() -> Result<*mut c_void, String> {
    static HANDLE: OnceLock<Option<usize>> = OnceLock::new();
    HANDLE
        .get_or_init(|| library("d3d12.dll").ok().map(|p| p as usize))
        .map(|p| p as *mut c_void)
        .ok_or_else(|| "D3D12 is unavailable".into())
}

pub(super) fn d3d12_create() -> Result<*mut c_void, String> {
    let library = d3d12()?;
    // SAFETY: The system library remains loaded for the process lifetime.
    let symbol = unsafe { GetProcAddress(library, b"D3D12CreateDevice\0".as_ptr()) };
    if symbol.is_null() {
        Err("D3D12CreateDevice export is unavailable".into())
    } else {
        Ok(symbol)
    }
}

fn directml() -> Result<(), String> {
    static AVAILABLE: OnceLock<bool> = OnceLock::new();
    if *AVAILABLE.get_or_init(|| library("directml.dll").is_ok()) {
        Ok(())
    } else {
        Err("DirectML system library is unavailable".into())
    }
}

type CreateFactory = unsafe extern "system" fn(*const Guid, *mut *mut c_void) -> i32;
type CreateDevice =
    unsafe extern "system" fn(*mut c_void, u32, *const Guid, *mut *mut c_void) -> i32;

unsafe fn slot<T: Copy>(object: *mut c_void, index: usize) -> T {
    // SAFETY: callers provide a live interface and a documented vtable slot
    // whose function pointer has exactly the requested ABI and size.
    let table = *(object as *const *const *const c_void);
    std::mem::transmute_copy(&*table.add(index))
}

unsafe fn release(object: *mut c_void) {
    if !object.is_null() {
        // SAFETY: every DXCore and D3D12 interface starts with IUnknown slots.
        let f: unsafe extern "system" fn(*mut c_void) -> u32 = slot(object, 2);
        f(object);
    }
}

struct Com(*mut c_void);
impl Drop for Com {
    fn drop(&mut self) {
        // SAFETY: Com owns exactly one DXCore interface reference.
        unsafe { release(self.0) }
    }
}

pub(crate) fn factory_export() -> Result<*mut c_void, String> {
    let dll = dxcore()?;
    // SAFETY: the module remains loaded for process lifetime and the symbol
    // name is a NUL-terminated static byte string.
    let symbol = unsafe { GetProcAddress(dll, b"DXCoreCreateAdapterFactory\0".as_ptr()) };
    if symbol.is_null() {
        return Err("DXCore factory export is unavailable".into());
    }
    Ok(symbol)
}

fn factory() -> Result<Com, String> {
    let symbol = factory_export()?;
    // SAFETY: the named export has the Win32 DXCoreCreateAdapterFactory ABI.
    let create: CreateFactory = unsafe { std::mem::transmute(symbol) };
    let mut pointer = ptr::null_mut();
    // SAFETY: FACTORY is the IDXCoreAdapterFactory IID and pointer is writable.
    let hr = unsafe { create(&FACTORY, &mut pointer) };
    if hr < 0 || pointer.is_null() {
        return Err(format!("DXCore factory failed: {hr:#x}"));
    }
    Ok(Com(pointer))
}

fn list(factory: &Com, attribute: &Guid) -> Result<Com, String> {
    type Call = unsafe extern "system" fn(
        *mut c_void,
        u32,
        *const Guid,
        *const Guid,
        *mut *mut c_void,
    ) -> i32;
    // SAFETY: slot three is IDXCoreAdapterFactory::CreateAdapterList.
    let f: Call = unsafe { slot(factory.0, 3) };
    let mut pointer = ptr::null_mut();
    // SAFETY: list IID and filter are stable for the duration of this call.
    let hr = unsafe { f(factory.0, 1, attribute, &LIST, &mut pointer) };
    if hr < 0 || pointer.is_null() {
        return Err(format!("DXCore adapter list failed: {hr:#x}"));
    }
    Ok(Com(pointer))
}

fn property(adapter: &Com, kind: u32) -> Option<Vec<u8>> {
    type Supported = unsafe extern "system" fn(*mut c_void, u32) -> bool;
    type Size = unsafe extern "system" fn(*mut c_void, u32, *mut usize) -> i32;
    type Get = unsafe extern "system" fn(*mut c_void, u32, usize, *mut c_void) -> i32;
    // SAFETY: slots five, seven and six are the documented property methods;
    // the DXCore adapter remains live throughout this function.
    let supported: Supported = unsafe { slot(adapter.0, 5) };
    if !unsafe { supported(adapter.0, kind) } {
        return None;
    }
    let size_fn: Size = unsafe { slot(adapter.0, 7) };
    let mut size = 0;
    if unsafe { size_fn(adapter.0, kind, &mut size) } < 0 || size == 0 {
        return None;
    }
    let mut bytes = Vec::new();
    bytes.try_reserve_exact(size).ok()?;
    bytes.resize(size, 0);
    let get: Get = unsafe { slot(adapter.0, 6) };
    // SAFETY: the allocated buffer has exactly the size reported by DXCore.
    (unsafe { get(adapter.0, kind, size, bytes.as_mut_ptr().cast()) } >= 0).then_some(bytes)
}

fn attribute(adapter: &Com, guid: &Guid) -> bool {
    type Call = unsafe extern "system" fn(*mut c_void, *const Guid) -> bool;
    // SAFETY: slot four is IsAttributeSupported on a live adapter.
    let f: Call = unsafe { slot(adapter.0, 4) };
    unsafe { f(adapter.0, guid) }
}

fn name(adapter: &Com) -> Option<String> {
    let bytes = property(adapter, 2)?;
    let bytes = bytes.split(|byte| *byte == 0).next()?;
    String::from_utf8(bytes.to_vec()).ok()
}

fn memory(adapter: &Com, kind: u32) -> Option<u64> {
    let bytes = property(adapter, kind)?;
    let value: [u8; 8] = bytes.as_slice().try_into().ok()?;
    Some(u64::from_le_bytes(value))
}

fn viable(adapter: &Com, feature_level: u32) -> Result<(), String> {
    type Valid = unsafe extern "system" fn(*mut c_void) -> bool;
    // SAFETY: slot three is IsValid on a live adapter.
    let valid: Valid = unsafe { slot(adapter.0, 3) };
    if !unsafe { valid(adapter.0) } {
        return Err("DXCore adapter invalid".into());
    }
    // DXCoreAdapterProperty::IsHardware is a C++ bool. Never accept a
    // software adapter as a hardware execution receipt.
    match property(adapter, 11).as_deref() {
        Some([1]) => (),
        other => return Err(format!("DXCore IsHardware={other:?}")),
    }
    let symbol = d3d12_create()?;
    // SAFETY: this named export has the documented D3D12CreateDevice ABI.
    let create: CreateDevice = unsafe { std::mem::transmute(symbol) };
    let mut device = ptr::null_mut();
    // SAFETY: DXCore adapters implement IUnknown and D3D12 accepts IUnknown;
    // the output pointer is writable and the selected feature level is valid.
    let hr = unsafe { create(adapter.0, feature_level, &D3D_DEVICE, &mut device) };
    // SAFETY: any returned interface is owned by this probe.
    unsafe { release(device) };
    if hr < 0 || device.is_null() {
        Err(format!(
            "D3D12CreateDevice({feature_level:#x}) failed: {hr:#x}"
        ))
    } else {
        Ok(())
    }
}

pub(crate) fn neural_identity(name: &str) -> bool {
    let lower = name.to_ascii_lowercase();
    lower.contains("hexagon") || lower.contains("qcom0d0a") || lower.contains("ven_qcom&dev_0d0a")
}

struct Scan {
    devices: Vec<DeviceInfo>,
    selected: Option<(String, Com, u32)>,
    diagnostics: Vec<String>,
}

fn scan(npu: bool, requested_id: Option<&str>) -> Result<Scan, String> {
    let factory = factory()?;
    let mut descriptions = Vec::new();
    let mut selected = None;
    let mut diagnostics = Vec::new();
    // The hardware-type lists include devices that have no Direct3D user-mode
    // driver. They are reported as discovered, but only selected if D3D12
    // device creation also succeeds.
    const GENERIC: u32 = 0x100;
    const CORE_LEVEL: u32 = 0x1000;
    const GRAPHICS_LEVEL: u32 = 0xb000;
    for (filter, level) in [
        (&GRAPHICS, GRAPHICS_LEVEL),
        (&ML, GENERIC),
        (&CORE, CORE_LEVEL),
        (&GRAPHICS, CORE_LEVEL),
        (&NPU, GENERIC),
        (&NPU, CORE_LEVEL),
        (&GPU, CORE_LEVEL),
        (&COMPUTE, CORE_LEVEL),
        (&COMPUTE, GENERIC),
        (&CORE, GENERIC),
        (&ML, CORE_LEVEL),
    ] {
        let Ok(list) = list(&factory, filter) else {
            continue;
        };
        type Count = unsafe extern "system" fn(*mut c_void) -> u32;
        type Get =
            unsafe extern "system" fn(*mut c_void, u32, *const Guid, *mut *mut c_void) -> i32;
        // SAFETY: slots four and three are GetAdapterCount and GetAdapter on
        // the live IDXCoreAdapterList obtained above.
        let count: Count = unsafe { slot(list.0, 4) };
        let get: Get = unsafe { slot(list.0, 3) };
        // SAFETY: the list owns a live DXCore interface; GetAdapterCount is
        // slot four and returns its actual snapshot size.
        for index in 0..unsafe { count(list.0) } {
            let mut pointer = ptr::null_mut();
            // SAFETY: index is less than the current list count, and the IID
            // and output pointer satisfy GetAdapter's contract.
            if unsafe { get(list.0, index, &ADAPTER, &mut pointer) } < 0 || pointer.is_null() {
                continue;
            }
            let adapter = Com(pointer);
            let Some(description) = name(&adapter) else {
                continue;
            };
            let graphics = attribute(&adapter, &GRAPHICS);
            let gpu_type = attribute(&adapter, &GPU);
            let neural = attribute(&adapter, &NPU);
            let core = attribute(&adapter, &CORE);
            let ml = attribute(&adapter, &ML);
            let compute = attribute(&adapter, &COMPUTE);
            // The hardware-type GUIDs are mutually exclusive. Older MCDM
            // drivers may expose only a workload GUID or a compute type.
            let named = neural_identity(&description);
            let matches = if npu {
                !graphics && !gpu_type && (neural || (named && (compute || core || ml)))
            } else {
                !neural && (gpu_type || graphics)
            };
            if !matches && !(npu && (neural || named)) {
                continue;
            }
            let id = property(&adapter, 0)
                .and_then(|bytes| bytes.as_slice().try_into().ok().map(u64::from_le_bytes))
                .map(|luid| format!("{luid:016x}"))
                .unwrap_or_default();
            if descriptions
                .iter()
                .any(|item: &DeviceInfo| item.id == id && item.name == description)
            {
                continue;
            }
            let result = if !matches {
                Err("conflicting hardware class".into())
            } else if id.is_empty() {
                Err("DXCore LUID unavailable".into())
            } else {
                viable(&adapter, level)
            };
            if npu {
                let status = match &result {
                    Ok(()) => format!("D3D12 device created at {level:#x}"),
                    Err(error) => error.clone(),
                };
                let detail = format!("{description} [{id}] NPU={neural} GPU={gpu_type} graphics={graphics} core={core} ML={ml} compute={compute}: {status}");
                if !diagnostics.contains(&detail) {
                    diagnostics.push(detail);
                }
            }
            if result.is_err() {
                continue;
            }
            {
                let adapter_bytes = memory(&adapter, 7);
                let system_bytes = memory(&adapter, 8);
                let dedicated_bytes = if adapter_bytes.is_some() || system_bytes.is_some() {
                    adapter_bytes
                        .unwrap_or(0)
                        .checked_add(system_bytes.unwrap_or(0))
                } else {
                    None
                };
                descriptions.push(DeviceInfo {
                    id: id.clone(),
                    name: description.clone(),
                    backend: if npu { "npu" } else { "gpu" }.into(),
                    dedicated_bytes,
                    shared_bytes: memory(&adapter, 9),
                });
            }
            let id_matches = requested_id.is_none_or(|req| req == id);
            if selected.is_none() && id_matches {
                selected = Some((description, adapter, level));
            }
        }
    }
    Ok(Scan {
        devices: descriptions,
        selected,
        diagnostics,
    })
}

pub(super) fn select(npu: bool) -> Result<Device, String> {
    let job = super::JOB_DEVICE.with_borrow(|choice| choice.clone());
    let requested_id = match job.as_deref() {
        Some(choice) => {
            let prefix = if npu { "npu:" } else { "gpu:" };
            let target = choice.strip_prefix(prefix).ok_or_else(|| {
                format!(
                    "job device {choice} does not match requested {}",
                    if npu { "NPU" } else { "GPU" }
                )
            })?;
            Some(target)
        }
        None => None,
    };
    let scan = scan(npu, requested_id)?;
    let (_, adapter, feature_level) = scan.selected.ok_or_else(|| {
        if let Some(choice) = &job {
            format!("selected device {choice} unavailable")
        } else if npu {
            "NPU unavailable".to_string()
        } else {
            "GPU unavailable".to_string()
        }
    })?;
    let pointer = adapter.0;
    std::mem::forget(adapter);
    Ok(Device {
        adapter: pointer,
        npu,
        feature_level,
    })
}

pub(super) fn probe() -> Report {
    let npu = scan(true, None);
    let gpu = scan(false, None);
    let mut devices = npu.as_ref().map(|r| r.devices.clone()).unwrap_or_default();
    if let Ok(scan) = &gpu {
        devices.extend(scan.devices.iter().cloned());
    }
    let adapters = devices.iter().map(|item| item.name.clone()).collect();
    let mut diagnostics = npu
        .as_ref()
        .map(|s| s.diagnostics.clone())
        .unwrap_or_default();
    for description in crate::signal::neural_devices() {
        diagnostics.push(format!("PnP: {description} (presence only)"));
    }
    let npu = npu.and_then(|scan| {
        scan.selected.map(|(name, _, _)| name).ok_or_else(|| {
            if scan.diagnostics.is_empty() {
                "NPU unavailable: no matching DXCore adapter".to_owned()
            } else {
                format!("NPU unavailable: {}", diagnostics.join(" | "))
            }
        })
    });
    let gpu = gpu.and_then(|scan| {
        scan.selected
            .map(|(name, _, _)| name)
            .ok_or_else(|| "GPU unavailable".to_owned())
    });
    Report {
        diagnostics,
        adapters,
        devices,
        npu,
        gpu,
        direct_ml: directml().map(|()| "system library available; graph support unverified".into()),
    }
}
