//! Windows compute adapter discovery. DXCore supplies hardware identity; a
//! successful device creation is required before an adapter is selectable.

use super::{Device, DeviceInfo, Report};
use std::collections::HashMap;
use std::ffi::c_void;
use std::mem::size_of;
use std::ptr;
use std::sync::{Mutex, OnceLock};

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

fn hardware(adapter: &Com) -> bool {
    type Valid = unsafe extern "system" fn(*mut c_void) -> bool;
    // SAFETY: slot three is IsValid on a live adapter.
    let valid: Valid = unsafe { slot(adapter.0, 3) };
    (unsafe { valid(adapter.0) }) && property(adapter, 11).as_deref() == Some(&[1][..])
}

/// D3D12 compute shader thread-group limits guaranteed by Shader Model 5.1+
/// and D3D12 Feature Level 11.0+ / 1.0 Core once verified via
/// `ID3D12Device::CheckFeatureSupport`.
const D3D12_CS_WORKGROUP_LIMITS: (u32, u32, u32) = (1024, 1024, 64);

/// Query real D3D12 compute shader capability on a live `ID3D12Device` via
/// `CheckFeatureSupport` (vtable slot 13), returning `(1024, 1024, 64)` when
/// Shader Model 5.1+/6.x or D3D12 Feature Level >= 11.0 / 1.0 Core is
/// verified, or `(0, 0, 0)` when unverified.
unsafe fn query_d3d12_workgroup_on_device(device: *mut c_void) -> (u32, u32, u32) {
    type CheckFeatureSupport = unsafe extern "system" fn(*mut c_void, u32, *mut c_void, u32) -> i32;
    // SAFETY: ID3D12Device::CheckFeatureSupport sits at vtable slot 13.
    let check: CheckFeatureSupport = slot(device, 13);
    // D3D12_FEATURE_SHADER_MODEL = 7; probe descending from SM 6.8 to SM 5.1.
    for requested in [0x68u32, 0x67, 0x66, 0x65, 0x60, 0x51] {
        let mut model: u32 = requested;
        let hr = check(
            device,
            7,
            (&mut model as *mut u32).cast::<c_void>(),
            size_of::<u32>() as u32,
        );
        if hr >= 0 && model >= 0x51 {
            return D3D12_CS_WORKGROUP_LIMITS;
        }
    }
    // Fallback: D3D12_FEATURE_FEATURE_LEVELS = 3.
    #[repr(C)]
    struct FeatureLevels {
        count: u32,
        requested: *const u32,
        max_supported: u32,
    }
    let levels: [u32; 6] = [0xc200, 0xc100, 0xc000, 0xb100, 0xb000, 0x1000];
    let mut data = FeatureLevels {
        count: levels.len() as u32,
        requested: levels.as_ptr(),
        max_supported: 0,
    };
    let hr = check(
        device,
        3,
        (&mut data as *mut FeatureLevels).cast::<c_void>(),
        size_of::<FeatureLevels>() as u32,
    );
    if hr >= 0 && (data.max_supported >= 0xb000 || data.max_supported == 0x1000) {
        return D3D12_CS_WORKGROUP_LIMITS;
    }
    (0, 0, 0)
}

/// Create a D3D12 device on `adapter` at `feature_level` and verify real
/// compute-shader workgroup limits via `CheckFeatureSupport`.
fn probe_d3d12_limits(adapter: *mut c_void, feature_level: u32) -> Option<(u32, u32, u32)> {
    let Ok(dll) = d3d12() else {
        return None;
    };
    // SAFETY: the system module remains loaded and the symbol is terminated.
    let symbol = unsafe { GetProcAddress(dll, b"D3D12CreateDevice\0".as_ptr()) };
    if symbol.is_null() {
        return None;
    }
    // SAFETY: this named export has the documented D3D12CreateDevice ABI.
    let create: CreateDevice = unsafe { std::mem::transmute(symbol) };
    let mut device = ptr::null_mut();
    // SAFETY: DXCore adapters implement IUnknown and D3D12 accepts IUnknown;
    // the output pointer is writable and the selected feature level is valid.
    let hr = unsafe { create(adapter, feature_level, &D3D_DEVICE, &mut device) };
    if hr < 0 || device.is_null() {
        // SAFETY: release any partial interface returned on error.
        unsafe { release(device) };
        return None;
    }
    // SAFETY: `device` is a live ID3D12Device created above.
    let workgroup = unsafe { query_d3d12_workgroup_on_device(device) };
    // SAFETY: release our owned reference.
    unsafe { release(device) };
    Some(workgroup)
}

fn viable_with_limits(adapter: &Com, feature_level: u32) -> Option<(u32, u32, u32)> {
    if !hardware(adapter) {
        return None;
    }
    probe_d3d12_limits(adapter.0, feature_level)
}

/// Measure (and cache by adapter LUID) real D3D12 compute-shader workgroup
/// limits for a DXCore GPU adapter. Called by `accel::dxcore::accelerators`.
pub(crate) fn cached_d3d12_workgroup(
    adapter: *mut c_void,
    luid_key: u64,
    compute: bool,
) -> (u32, u32, u32) {
    if !compute || adapter.is_null() {
        return (0, 0, 0);
    }
    static WG_CACHE: OnceLock<Mutex<HashMap<u64, (u32, u32, u32)>>> = OnceLock::new();
    let cache = WG_CACHE.get_or_init(|| Mutex::new(HashMap::new()));
    if let Ok(guard) = cache.lock() {
        if let Some(&wg) = guard.get(&luid_key) {
            return wg;
        }
    }
    let measured = probe_d3d12_limits(adapter, 0xb000)
        .or_else(|| probe_d3d12_limits(adapter, 0x1000))
        .unwrap_or((0, 0, 0));
    if let Ok(mut guard) = cache.lock() {
        guard.insert(luid_key, measured);
    }
    measured
}

/// Query free local memory from DXCore `DXCoreAdapterState::AdapterMemoryBudget`
/// (`state = 1`, `DXCoreSegmentGroup::Local = 0`). Returns `None` when
/// unsupported so callers never fabricate free memory.
pub(crate) unsafe fn query_local_available_bytes(adapter: *mut c_void) -> Option<u64> {
    if adapter.is_null() {
        return None;
    }
    #[repr(C)]
    struct SegmentGroupInput {
        node_index: u32,
        segment_group: u32,
    }
    #[repr(C)]
    #[derive(Default)]
    struct MemoryBudgetOutput {
        budget: u64,
        current_usage: u64,
        available_for_reservation: u64,
        current_reservation: u64,
    }
    type IsQueryStateSupported = unsafe extern "system" fn(*mut c_void, u32) -> bool;
    type QueryState = unsafe extern "system" fn(
        *mut c_void,
        u32,
        usize,
        *const c_void,
        usize,
        *mut c_void,
    ) -> i32;
    // SAFETY: IDXCoreAdapter::IsQueryStateSupported is slot 8, QueryState is slot 9.
    let supported: IsQueryStateSupported = slot(adapter, 8);
    if !supported(adapter, 1) {
        return None;
    }
    let query: QueryState = slot(adapter, 9);
    let input = SegmentGroupInput {
        node_index: 0,
        segment_group: 0, // Local
    };
    let mut output = MemoryBudgetOutput::default();
    let hr = query(
        adapter,
        1,
        size_of::<SegmentGroupInput>(),
        (&input as *const SegmentGroupInput).cast::<c_void>(),
        size_of::<MemoryBudgetOutput>(),
        (&mut output as *mut MemoryBudgetOutput).cast::<c_void>(),
    );
    if hr >= 0 {
        Some(output.budget.saturating_sub(output.current_usage))
    } else {
        None
    }
}

fn named_htp(description: &str) -> bool {
    let lower = description.to_ascii_lowercase();
    lower.contains("qcom0d0a") || lower.contains("ven_qcom&dev_0d0a") || lower.contains("hexagon")
}

fn scan(
    npu: bool,
    requested_id: Option<&str>,
) -> Result<(Vec<DeviceInfo>, Option<(String, String, Com, u32)>), String> {
    let factory = factory()?;
    let mut descriptions = Vec::new();
    let mut selected = None;
    let mut rejected = Vec::new();
    // GPU entries require Direct3D device creation. NPU entries use the OS
    // execution provider and must never be passed to Direct3D.
    const GENERIC: u32 = 0x100;
    const CORE_LEVEL: u32 = 0x1000;
    const GRAPHICS_LEVEL: u32 = 0xb000;
    const NPU_FILTERS: [(&Guid, u32); 4] = [
        (&ML, GENERIC),
        (&CORE, CORE_LEVEL),
        (&NPU, GENERIC),
        (&NPU, CORE_LEVEL),
    ];
    const ALL_FILTERS: [(&Guid, u32); 7] = [
        (&GRAPHICS, GRAPHICS_LEVEL),
        (&ML, GENERIC),
        (&CORE, CORE_LEVEL),
        (&GRAPHICS, CORE_LEVEL),
        (&NPU, GENERIC),
        (&NPU, CORE_LEVEL),
        (&GPU, CORE_LEVEL),
    ];
    let filters: &[(&Guid, u32)] = if npu { &NPU_FILTERS } else { &ALL_FILTERS };
    for &(filter, level) in filters {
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
            let named_htp = named_htp(&description);
            let explicit_npu = attribute(&adapter, &NPU);
            let matches = if npu {
                !graphics
                    && !gpu_type
                    && (explicit_npu
                        || (attribute(&adapter, &CORE)
                            && attribute(&adapter, &ML)
                            && attribute(&adapter, &COMPUTE)
                            && named_htp))
            } else {
                !explicit_npu && !named_htp && (gpu_type || graphics)
            };
            let id = property(&adapter, 0)
                .and_then(|bytes| bytes.as_slice().try_into().ok().map(u64::from_le_bytes))
                .map(|luid| format!("{luid:016x}"))
                .unwrap_or_default();
            let (usable, workgroup) = if matches && !id.is_empty() {
                if npu {
                    (hardware(&adapter), (0, 0, 0))
                } else if let Some(wg) = viable_with_limits(&adapter, level) {
                    (true, wg)
                } else {
                    (false, (0, 0, 0))
                }
            } else {
                (false, (0, 0, 0))
            };
            if npu && matches && !usable {
                rejected.push(format!(
                    "{description} ({id}): invalid, non-hardware, or missing adapter identity"
                ));
            }
            if usable
                && !descriptions
                    .iter()
                    .any(|item: &DeviceInfo| item.id == id && item.name == description)
            {
                let adapter_bytes = memory(&adapter, 7);
                let shared_bytes = memory(&adapter, 9);
                let integrated = match property(&adapter, 12).as_deref() {
                    Some([0]) => Some(false),
                    Some([1]) => Some(true),
                    _ => None,
                };
                let unified = integrated == Some(true) && shared_bytes.unwrap_or(0) > 0;
                // Dedicated system memory is not a second device-local heap.
                let dedicated_bytes = if integrated == Some(false) {
                    adapter_bytes
                } else {
                    None
                };
                // The process budget is exposed separately in the inventory.
                let available_bytes = None;
                let vector_bytes = if npu {
                    super::npu_graph::probe_hvx_vector_bytes()
                } else {
                    0
                };
                descriptions.push(DeviceInfo {
                    id: id.clone(),
                    name: description.clone(),
                    backend: if npu { "npu" } else { "gpu" }.into(),
                    dedicated_bytes,
                    shared_bytes,
                    available_bytes,
                    unified,
                    vector_bytes,
                    workgroup,
                });
            }
            let id_matches = requested_id.is_none_or(|req| req == id);
            if selected.is_none() && usable && id_matches {
                selected = Some((id, description, adapter, level));
            }
        }
    }
    if npu && descriptions.is_empty() && !rejected.is_empty() {
        return Err(rejected.join("; "));
    }
    Ok((descriptions, selected))
}

pub(super) fn select(npu: bool) -> Result<Device, String> {
    if npu {
        return Err("NPU graph selection must use the OS HTP route".into());
    }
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
    let (devices, chosen) = scan(npu, requested_id)?;
    let (id, description, adapter, feature_level) = chosen.ok_or_else(|| {
        if let Some(choice) = &job {
            format!("selected device {choice} unavailable")
        } else if npu {
            "NPU unavailable".to_string()
        } else {
            "GPU unavailable".to_string()
        }
    })?;
    let info = devices
        .iter()
        .find(|entry| entry.id == id)
        .ok_or("selected compute adapter identity disappeared")?;
    let dedicated_bytes = info.dedicated_bytes;
    let unified = info.unified;
    let pointer = adapter.0;
    std::mem::forget(adapter);
    Ok(Device {
        adapter: pointer,
        npu,
        feature_level,
        name: description,
        id,
        dedicated_bytes,
        unified,
    })
}

pub(super) fn select_npu() -> Result<DeviceInfo, String> {
    let job = super::JOB_DEVICE.with_borrow(|choice| choice.clone());
    let requested = match job.as_deref() {
        Some(value) => Some(
            value
                .strip_prefix("npu:")
                .ok_or_else(|| format!("job device {value} does not match requested NPU"))?,
        ),
        None => None,
    };
    let (devices, _) = scan(true, requested)?;
    let device = match devices.len() {
        0 => return Err("NPU unavailable".into()),
        1 => devices.into_iter().next().unwrap(),
        count => {
            let mut named = devices.into_iter().filter(|device| named_htp(&device.name));
            match (named.next(), named.next()) {
                (Some(device), None) => device,
                _ => {
                    return Err(format!(
                        "OS HTP identity is ambiguous across {count} hardware NPUs"
                    ))
                }
            }
        }
    };
    if requested.is_some_and(|id| id != device.id) {
        return Err(format!(
            "selected device {} unavailable",
            job.unwrap_or_default()
        ));
    }
    Ok(device)
}

pub(super) fn probe() -> Report {
    let npu = scan(true, None);
    let gpu = scan(false, None);
    let mut devices = npu.as_ref().map(|r| r.0.clone()).unwrap_or_default();
    if let Ok((gpu_devices, _)) = &gpu {
        devices.extend(gpu_devices.iter().cloned());
    }
    let adapters = devices.iter().map(|item| item.name.clone()).collect();
    let npu = npu.and_then(|(_, device)| {
        device
            .map(|(_, name, _, _)| name)
            .ok_or_else(|| "NPU unavailable".into())
    });
    let gpu = gpu.and_then(|(_, device)| {
        device
            .map(|(_, name, _, _)| name)
            .ok_or_else(|| "GPU unavailable".into())
    });
    Report {
        adapters,
        devices,
        npu,
        gpu,
        direct_ml: directml().map(|()| "system library available; graph support unverified".into()),
    }
}

pub(super) fn probe_gpu() -> Report {
    let gpu = scan(false, None);
    let devices = gpu.as_ref().map(|r| r.0.clone()).unwrap_or_default();
    let adapters = devices.iter().map(|item| item.name.clone()).collect();
    let gpu = gpu.and_then(|(_, device)| {
        device
            .map(|(_, name, _, _)| name)
            .ok_or_else(|| "GPU unavailable".into())
    });
    Report {
        adapters,
        devices,
        npu: Err("NPU probe skipped for GPU-scoped request".into()),
        gpu,
        direct_ml: directml().map(|()| "system library available; graph support unverified".into()),
    }
}

pub(super) fn has_npu_id(target_id: &str) -> bool {
    !target_id.is_empty()
        && scan(true, Some(target_id)).is_ok_and(|(_, selected)| selected.is_some())
}

/// Fast non-D3D12, non-QNN DXCore hardware identity snapshot used to detect
/// real compute adapter arrivals, removals, or resets before reusing an
/// in-process verified probe report.
pub(super) fn hardware_fingerprint() -> Vec<(String, String, String)> {
    let Ok(factory) = factory() else {
        return Vec::new();
    };
    const GENERIC: u32 = 0x100;
    const CORE_LEVEL: u32 = 0x1000;
    const GRAPHICS_LEVEL: u32 = 0xb000;
    let mut entries = Vec::new();
    for filter in [
        (&GRAPHICS, GRAPHICS_LEVEL),
        (&ML, GENERIC),
        (&CORE, CORE_LEVEL),
        (&NPU, GENERIC),
        (&GPU, CORE_LEVEL),
    ]
    .map(|(g, _)| g)
    {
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
        for index in 0..unsafe { count(list.0) } {
            let mut pointer = ptr::null_mut();
            if unsafe { get(list.0, index, &ADAPTER, &mut pointer) } < 0 || pointer.is_null() {
                continue;
            }
            let adapter = Com(pointer);
            if !hardware(&adapter) {
                continue;
            }
            let Some(description) = name(&adapter) else {
                continue;
            };
            let id = property(&adapter, 0)
                .and_then(|bytes| bytes.as_slice().try_into().ok().map(u64::from_le_bytes))
                .map(|luid| format!("{luid:016x}"))
                .unwrap_or_default();
            if id.is_empty() {
                continue;
            }
            let graphics = attribute(&adapter, &GRAPHICS);
            let gpu_type = attribute(&adapter, &GPU);
            let named_htp = named_htp(&description);
            let explicit_npu = attribute(&adapter, &NPU);
            let is_npu = !graphics
                && !gpu_type
                && (explicit_npu
                    || (attribute(&adapter, &CORE)
                        && attribute(&adapter, &ML)
                        && attribute(&adapter, &COMPUTE)
                        && named_htp));
            let is_gpu = !explicit_npu && !named_htp && (gpu_type || graphics);
            let backend = if is_npu {
                "npu"
            } else if is_gpu {
                "gpu"
            } else {
                continue;
            };
            let tuple = (backend.to_owned(), id, description);
            if !entries.contains(&tuple) {
                entries.push(tuple);
            }
        }
    }
    entries.sort();
    entries
}
