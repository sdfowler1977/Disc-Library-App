//! Operating-system accelerator discovery: the GPU render nodes and neural
//! accelerators the OS exposes. Thin, safe wrappers; every unsafe block in
//! this crate stays inside it. An empty result means the OS exposes no
//! accelerator, which never disables the CPU baseline.

/// The class of an accelerator.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    /// A graphics processor with a general-purpose compute path.
    Gpu,
    /// A dedicated neural or machine-learning accelerator.
    Npu,
}

impl Kind {
    /// The neutral label used in reports.
    pub fn label(self) -> &'static str {
        match self {
            Kind::Gpu => "GPU",
            Kind::Npu => "NPU",
        }
    }
}

/// One accelerator the operating system exposes.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Device {
    /// The accelerator class.
    pub kind: Kind,
    /// The operating system's own name for the device.
    pub name: String,
    /// The device node or sysfs path.
    pub path: String,
}

/// Discovers the accelerators the operating system exposes. Nothing here is
/// invented: a device is reported only when the OS exposes it.
pub fn probe() -> Vec<Device> {
    let mut out = Vec::new();
    out.extend(gpus());
    out.extend(npus());
    out
}

/// A one-line truthful summary of the discovered accelerators, for logs.
pub fn summary() -> String {
    let devices = probe();
    if devices.is_empty() {
        return "No OS accelerators exposed".to_string();
    }
    let names: Vec<String> = devices
        .iter()
        .map(|d| format!("{} {}", d.kind.label(), d.name))
        .collect();
    format!("{} accelerator(s): {}", devices.len(), names.join(", "))
}

/// The kernel driver a sysfs uevent names, when the OS records one.
fn driver_from_uevent(text: &str) -> Option<String> {
    text.lines()
        .find_map(|line| line.strip_prefix("DRIVER=").map(str::trim))
        .filter(|driver| !driver.is_empty())
        .map(str::to_string)
}

#[cfg(target_os = "linux")]
fn gpus() -> Vec<Device> {
    // Render nodes are the OS's general-purpose compute path for GPUs.
    let mut out = Vec::new();
    let Ok(entries) = std::fs::read_dir("/dev/dri") else {
        return out;
    };
    for entry in entries.flatten() {
        let node = entry.file_name().to_string_lossy().to_string();
        if !node.starts_with("renderD") {
            continue;
        }
        let driver = std::fs::read_to_string(format!("/sys/class/drm/{node}/device/uevent"))
            .ok()
            .and_then(|text| driver_from_uevent(&text));
        out.push(Device {
            kind: Kind::Gpu,
            name: driver.unwrap_or_else(|| node.clone()),
            path: format!("/dev/dri/{node}"),
        });
    }
    out
}

#[cfg(target_os = "linux")]
fn npus() -> Vec<Device> {
    // The kernel's accelerator class exposes dedicated neural and
    // machine-learning devices (kernel 6.1 and newer).
    let mut out = Vec::new();
    let Ok(entries) = std::fs::read_dir("/sys/class/accel") else {
        return out;
    };
    for entry in entries.flatten() {
        let node = entry.file_name().to_string_lossy().to_string();
        let driver = std::fs::read_link(entry.path().join("driver"))
            .ok()
            .and_then(|link| {
                link.file_name()
                    .map(|name| name.to_string_lossy().to_string())
                    .filter(|name| !name.is_empty())
            });
        let name = driver.unwrap_or_else(|| node.clone());
        out.push(Device {
            kind: Kind::Npu,
            name,
            path: format!("/sys/class/accel/{node}"),
        });
    }
    out
}

#[cfg(windows)]
fn gpus() -> Vec<Device> {
    // EnumAdapters1 is resolved at runtime so no new import library joins
    // the link line; dxgi.dll ships with every Windows the product runs on.
    use std::ffi::c_void;
    type P = *mut c_void;

    #[repr(C)]
    struct AdapterDesc1 {
        vendor_id: u32,
        device_id: u32,
        subsys_id: u32,
        revision: u32,
        description: [u16; 128],
        dedicated_memory_size: u64,
        adapter_luid_low: u32,
        adapter_luid_high: u32,
        flags: u32,
        reserved: u32,
    }

    #[link(name = "kernel32")]
    extern "system" {
        fn LoadLibraryW(name: *const u16) -> P;
        fn GetProcAddress(lib: P, name: *const u8) -> P;
    }

    let utf: Vec<u16> = "dxgi.dll".encode_utf16().chain([0]).collect();
    // SAFETY: utf is a NUL-terminated UTF-16 DLL name.
    let lib = unsafe { LoadLibraryW(utf.as_ptr()) };
    if lib.is_null() {
        return Vec::new();
    }
    let enumerate: Option<unsafe extern "system" fn(u32, *mut P) -> i32> = {
        // SAFETY: the symbol name is NUL-terminated ASCII and lib is a live module.
        let p = unsafe { GetProcAddress(lib, concat!("EnumAdapters1", "\0").as_ptr()) };
        if p.is_null() {
            None
        } else {
            // SAFETY: EnumAdapters1 has the C ABI written here.
            Some(unsafe { std::mem::transmute(p) })
        }
    };
    let Some(enumerate) = enumerate else {
        return Vec::new();
    };
    let mut out = Vec::new();
    for index in 0..32u32 {
        let mut adapter: P = std::ptr::null_mut();
        // SAFETY: adapter receives a valid interface pointer when the call succeeds.
        let hr = unsafe { enumerate(index, &mut adapter) };
        if hr != 0 || adapter.is_null() {
            break;
        }
        // SAFETY: adapter is a valid IDXGIAdapter1. Its vtable carries the seven
        // IUnknown/IDXGIObject slots, then GetDesc and CheckInterfaceSupport from
        // IDXGIAdapter, so Release sits at slot 2 and GetDesc1 at slot 9.
        let vtable = unsafe { *(adapter as *mut *mut c_void) };
        let mut desc = AdapterDesc1 {
            vendor_id: 0,
            device_id: 0,
            subsys_id: 0,
            revision: 0,
            description: [0u16; 128],
            dedicated_memory_size: 0,
            adapter_luid_low: 0,
            adapter_luid_high: 0,
            flags: 0,
            reserved: 0,
        };
        // SAFETY: GetDesc1 writes at most the real DXGI_ADAPTER_DESC1, which is no
        // larger than AdapterDesc1 above.
        let desc_hr = unsafe {
            let get_desc1: unsafe extern "system" fn(P, *mut AdapterDesc1) -> i32 =
                std::mem::transmute(*(vtable.add(9) as *const P));
            get_desc1(adapter, &mut desc)
        };
        if desc_hr == 0 {
            let end = desc
                .description
                .iter()
                .position(|&c| c == 0)
                .unwrap_or(desc.description.len());
            let name = String::from_utf16_lossy(&desc.description[..end]);
            if !name.is_empty() {
                out.push(Device {
                    kind: Kind::Gpu,
                    name,
                    path: format!("adapter {index}"),
                });
            }
        }
        // SAFETY: Release at vtable slot 2 releases the interface this probe holds.
        unsafe {
            let release: unsafe extern "system" fn(P) -> u32 =
                std::mem::transmute(*(vtable.add(2) as *const P));
            release(adapter);
        }
    }
    out
}

#[cfg(windows)]
fn npus() -> Vec<Device> {
    // Windows exposes no standard NPU enumeration API yet; the GPUs above are
    // what the OS reports and nothing is invented for NPU.
    Vec::new()
}

#[cfg(not(any(target_os = "linux", windows)))]
fn gpus() -> Vec<Device> {
    Vec::new()
}

#[cfg(not(any(target_os = "linux", windows)))]
fn npus() -> Vec<Device> {
    Vec::new()
}