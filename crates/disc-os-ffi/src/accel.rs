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

/// The compute preference the operating system ranks an accelerator under.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ComputePreference {
    /// The operating system ranks the accelerator first for compute work.
    HighPerformance,
    /// The operating system ranks the accelerator first for the lowest power
    /// draw.
    MinimumPower,
    /// The operating system named no preference for the accelerator.
    Unspecified,
}

/// One engine a machine-learning operator may be dispatched to.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MlEngine {
    /// The physical adapter inside the logical adapter the engine belongs to.
    pub physical: u32,
    /// The engine index inside that physical adapter.
    pub index: u32,
    /// The engine name the operating system reports.
    pub name: String,
}

/// The machine-learning operator dispatch the operating system exposes for
/// an accelerator: the engines an operator may be dispatched to.
///
/// The dispatch is the operating system's own machine-learning workload. An
/// operator goes to one of the engines the adapter publishes, and the
/// engine list is what the operating system says it can carry.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MlDispatch {
    /// The engines, in device order, an operator may be dispatched to.
    pub engines: Vec<MlEngine>,
}

/// One accelerator the operating system reports, with the facts a scheduler
/// needs to route work to it.
///
/// Every field is what the operating system reported. A fact the operating
/// system does not report stays unmeasured: zero bytes, no preference, no
/// dispatch.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Accelerator {
    /// The device the operating system reports.
    pub device: Device,
    /// Immutable execution identity captured with this inventory entry.
    pub dispatch_identity: Option<String>,
    /// The vendor identifier the operating system reports; zero when it
    /// reports none.
    pub vendor_id: u32,
    /// The device identifier the operating system reports; zero when it
    /// reports none.
    pub device_id: u32,
    /// Dedicated device memory in bytes; zero when the operating system
    /// reports none.
    pub device_bytes: u64,
    /// Available (free) device-local memory in bytes; zero when the operating
    /// system has not measured free device memory (never copied from total).
    pub available_bytes: u64,
    /// Measured local headroom; Some(0) is distinct from an absent sample.
    pub headroom_bytes: Option<u64>,
    pub backing: MemoryBacking,
    /// Shared system memory in bytes; zero when the operating system reports
    /// none.
    pub shared_bytes: u64,
    /// The measured vector length of a neural device in bytes; zero when
    /// the platform has not measured one.
    pub vector_bytes: u32,
    /// The measured maximum workgroup extents of a graphics device in X, Y
    /// and Z; zero extents when the platform has not measured them.
    pub workgroup: (u32, u32, u32),
    /// Whether the operating system reports the device as sharing its
    /// memory pool with the CPU.
    pub unified: bool,
    /// Whether the operating system exposes the device for graphics-compute
    /// work. A neural processor reaches its own operator dispatch instead
    /// and may report this false.
    pub compute: bool,
    /// The compute preference the operating system ranks the device under.
    pub preference: ComputePreference,
    /// The machine-learning operator dispatch the operating system exposes
    /// for the device, when it exposes one.
    pub ml: Option<MlDispatch>,
}

impl Accelerator {
    /// The exact compute pin derived from the discovered hardware identity.
    /// A path with no stable driver identity is not eligible for exact admission.
    pub fn dispatch_id(&self) -> Option<String> {
        self.dispatch_identity.clone()
    }

    pub fn dispatch_id_matches(&self, candidate: &str) -> bool {
        let Some(exact) = self.dispatch_id() else {
            return false;
        };
        if self.device.kind == Kind::Gpu {
            #[cfg(target_os = "linux")]
            if let (Some(left), Some(right)) =
                (exact.strip_prefix("gpu:"), candidate.strip_prefix("gpu:"))
            {
                return pci_bus_ids_match(left, right);
            }
        }
        exact.eq_ignore_ascii_case(candidate)
    }
}

/// Canonical PCI domain/bus/device/function address used to correlate sysfs
/// render nodes (`0000:2d:00.0`) with driver PCI strings (`00000000:2D:00.0`).
#[cfg(any(not(windows), test))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct PciAddress {
    pub domain: u32,
    pub bus: u8,
    pub device: u8,
    pub function: u8,
}

/// Parse a PCI bus ID (`DDDD:BB:DD.F`, `DDDDDDDD:BB:DD.F`, or `BB:DD.F`) into
/// its canonical numeric tuple.
#[cfg(any(not(windows), test))]
pub(crate) fn parse_pci_address(raw: &str) -> Option<PciAddress> {
    let trimmed = raw.trim();
    let (head, func_str) = trimmed.rsplit_once('.')?;
    let function = u8::from_str_radix(func_str, 16).ok()?;
    if function > 7 {
        return None;
    }
    let mut parts = head.split(':');
    let first = parts.next()?;
    let second = parts.next()?;
    let (domain_str, bus_str, dev_str) = match (parts.next(), parts.next()) {
        (Some(third), None) => (first, second, third),
        (None, None) => ("0", first, second),
        _ => return None,
    };
    let domain = u32::from_str_radix(domain_str, 16).ok()?;
    let bus = u8::from_str_radix(bus_str, 16).ok()?;
    let device = u8::from_str_radix(dev_str, 16).ok()?;
    if device > 31 {
        return None;
    }
    Some(PciAddress {
        domain,
        bus,
        device,
        function,
    })
}

/// Compare two PCI bus ID strings canonically regardless of 4-digit vs
/// 8-digit domain zero-padding or ASCII hex casing.
#[cfg(any(not(windows), test))]
pub(crate) fn pci_bus_ids_match(left: &str, right: &str) -> bool {
    match (parse_pci_address(left), parse_pci_address(right)) {
        (Some(a), Some(b)) => a == b,
        _ => left.trim().eq_ignore_ascii_case(right.trim()),
    }
}

/// Normalize the two PCI-domain spellings used by OS inventory and driver
/// metadata to one execution/reservation identity.
#[cfg(any(not(windows), test))]
pub fn gpu_dispatch_id(pci: &str) -> Option<String> {
    let id = parse_pci_address(pci)?;
    Some(format!(
        "gpu:{:08x}:{:02x}:{:02x}.{}",
        id.domain, id.bus, id.device, id.function
    ))
}

/// Natural numeric-suffix sort key for device paths (`/dev/dri/renderD128`
/// before `/dev/dri/renderD129` before `/dev/dri/renderD1000`).
#[cfg(any(not(windows), test))]
pub(crate) fn natural_device_path_key(path: &str) -> (&str, Option<u64>, &str) {
    let digits_len = path
        .as_bytes()
        .iter()
        .rev()
        .take_while(|b| b.is_ascii_digit())
        .count();
    if digits_len == 0 {
        (path, None, path)
    } else {
        let split = path.len() - digits_len;
        let prefix = &path[..split];
        let num = path[split..].parse::<u64>().ok();
        (prefix, num, path)
    }
}

/// The display path prints the low word first. Compute pins are the
/// hexadecimal representation of the 64-bit adapter identifier.
#[cfg(any(windows, test))]
fn adapter_pin(kind: Kind, identity: &str) -> Option<String> {
    let (low, high) = identity.strip_prefix("luid:0x")?.split_once(",0x")?;
    let low = u32::from_str_radix(low, 16).ok()?;
    let high = u32::from_str_radix(high, 16).ok()?;
    let backend = if kind == Kind::Gpu { "gpu" } else { "npu" };
    Some(format!("{backend}:{high:08x}{low:08x}"))
}

static LAST_ACCELERATORS: std::sync::Mutex<Option<(std::time::Instant, Vec<Accelerator>)>> =
    std::sync::Mutex::new(None);
static ACCEL_REFRESH_ERROR: std::sync::Mutex<Option<String>> = std::sync::Mutex::new(None);
static ACCEL_REFRESHING: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
const PRESSURE_MAX_AGE: std::time::Duration = std::time::Duration::from_secs(2);

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum MemoryBacking {
    System,
    Device,
    Unknown,
}

impl MemoryBacking {
    pub fn label(&self) -> &'static str {
        match self {
            Self::System => "system",
            Self::Device => "device",
            Self::Unknown => "unknown",
        }
    }
}

impl Accelerator {
    pub fn headroom_source(&self) -> &'static str {
        if self.headroom_bytes.is_none() {
            "unmeasured"
        } else if cfg!(windows) {
            "adapter process budget"
        } else {
            "OS device pressure"
        }
    }
}

#[derive(Clone, Debug)]
pub struct MemoryObservation {
    pub device_id: String,
    pub backing: MemoryBacking,
    pub available_bytes: Option<u64>,
    pub source: &'static str,
}

#[derive(Clone, Debug)]
pub struct AcceleratorSnapshot {
    pub devices: Option<Vec<Accelerator>>,
    pub memory: Vec<MemoryObservation>,
    pub age: Option<std::time::Duration>,
    pub refresh_error: Option<String>,
    pub refreshing: bool,
}

pub fn accelerator_snapshot() -> AcceleratorSnapshot {
    let (age, mut devices) = LAST_ACCELERATORS
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .as_ref()
        .map(|(at, devices)| (Some(at.elapsed()), Some(devices.clone())))
        .unwrap_or((None, None));
    if let Some(devices) = &mut devices {
        expire_pressure(devices, age);
    }
    let memory = devices
        .as_ref()
        .map(|items| {
            items
                .iter()
                .map(|item| MemoryObservation {
                    device_id: item
                        .dispatch_id()
                        .unwrap_or_else(|| item.device.path.clone()),
                    backing: item.backing.clone(),
                    available_bytes: pressure_at_age(item.headroom_bytes, age),
                    source: item.headroom_source(),
                })
                .collect()
        })
        .unwrap_or_default();
    AcceleratorSnapshot {
        devices,
        memory,
        age,
        refresh_error: ACCEL_REFRESH_ERROR
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone(),
        refreshing: ACCEL_REFRESHING.load(std::sync::atomic::Ordering::Acquire),
    }
}

fn pressure_at_age(headroom: Option<u64>, age: Option<std::time::Duration>) -> Option<u64> {
    age.filter(|age| *age <= PRESSURE_MAX_AGE).and(headroom)
}

fn expire_pressure(devices: &mut [Accelerator], age: Option<std::time::Duration>) {
    for device in devices {
        device.headroom_bytes = pressure_at_age(device.headroom_bytes, age);
        if device.headroom_bytes.is_none() {
            device.available_bytes = 0;
        }
    }
}

/// Re-read the pressure clock for every tile, even in a long-running job.
/// Never reuse a captured value after expiry. A single background sampler
/// refreshes stale observations while the driver checks actual allocations.
pub fn dispatch_headroom(pin: &str) -> Option<u64> {
    let guard = LAST_ACCELERATORS.lock().unwrap_or_else(|e| e.into_inner());
    let (at, devices) = guard.as_ref()?;
    if at.elapsed() <= PRESSURE_MAX_AGE {
        return devices
            .iter()
            .find(|device| device.dispatch_id_matches(pin))
            .and_then(|device| device.headroom_bytes);
    }
    drop(guard);
    let _ = request_accelerator_refresh();
    None
}

pub(crate) fn invalidate_pressure() {
    if let Some((_, devices)) = LAST_ACCELERATORS
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .as_mut()
    {
        expire_pressure(devices, None);
    }
}

pub fn request_accelerator_refresh() -> Result<bool, String> {
    use std::sync::atomic::Ordering;
    if ACCEL_REFRESHING.swap(true, Ordering::AcqRel) {
        return Ok(false);
    }
    match std::thread::Builder::new()
        .name("accelerator-probe".into())
        .spawn(|| {
            let result = std::panic::catch_unwind(refresh_accelerators);
            *ACCEL_REFRESH_ERROR
                .lock()
                .unwrap_or_else(|e| e.into_inner()) = result
                .err()
                .map(|_| "accelerator discovery failed".to_owned());
            ACCEL_REFRESHING.store(false, Ordering::Release);
        }) {
        Ok(_) => Ok(true),
        Err(error) => {
            ACCEL_REFRESHING.store(false, Ordering::Release);
            let message = error.to_string();
            *ACCEL_REFRESH_ERROR
                .lock()
                .unwrap_or_else(|e| e.into_inner()) = Some(message.clone());
            Err(message)
        }
    }
}

/// Return the most recent in-process accelerator inventory snapshot without
/// initiating any OS, driver, or COM hardware probe. Intended for non-blocking
/// GUI paint and click paths.
pub fn cached_accelerators() -> Option<Vec<Accelerator>> {
    LAST_ACCELERATORS
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
        .as_ref()
        .map(|(at, devices)| {
            let mut devices = devices.clone();
            expire_pressure(&mut devices, Some(at.elapsed()));
            devices
        })
}

/// The accelerators the operating system reports.
///
/// This is the report a scheduler routes on: the device identity, the
/// memory the operating system measures, the compute preference it ranks
/// the device under, and the machine-learning operator dispatch targets it
/// publishes. Results are cached behind a lightweight hardware fingerprint so
/// repeated memory-budget and scheduling reads do not trigger uncached
/// driver/COM probes. An accelerator the operating system does not report is
/// absent, and the caller falls back to the CPU baseline.
pub fn accelerators() -> Vec<Accelerator> {
    let report = {
        #[cfg(windows)]
        {
            dxcore::accelerators()
        }
        #[cfg(not(windows))]
        {
            node_accelerators(false)
        }
    };
    publish_inventory(report, false)
}

fn publish_inventory(mut report: Vec<Accelerator>, sampled_pressure: bool) -> Vec<Accelerator> {
    let mut guard = LAST_ACCELERATORS.lock().unwrap_or_else(|e| e.into_inner());
    let now = std::time::Instant::now();
    let mut published_at = now;
    if !sampled_pressure {
        if let Some((at, old)) = guard.as_ref() {
            if at.elapsed() <= PRESSURE_MAX_AGE {
                for entry in &mut report {
                    if let Some(prior) = old.iter().find(|prior| {
                        prior.dispatch_identity == entry.dispatch_identity
                            && prior.device.path == entry.device.path
                            && prior.device_bytes == entry.device_bytes
                            && prior.backing == entry.backing
                    }) {
                        if entry.headroom_bytes.is_none() && prior.headroom_bytes.is_some() {
                            entry.headroom_bytes = prior.headroom_bytes;
                            entry.available_bytes = prior.available_bytes;
                            published_at = *at;
                        }
                    }
                }
            }
            if same_inventory(old, &report) && at.elapsed() <= PRESSURE_MAX_AGE {
                return old.clone();
            }
        }
    }
    *guard = Some((published_at, report.clone()));
    report
}

fn same_inventory(left: &[Accelerator], right: &[Accelerator]) -> bool {
    left == right
}

/// Publish a verification-time sample against the same physical identity.
/// A later asynchronous pressure read can replace it without a topology change.
#[cfg(target_os = "linux")]
pub(crate) fn publish_verification(devices: &[crate::compute::DeviceInfo]) {
    let mut inventory = node_accelerators(false);
    attach_pressure(&mut inventory, devices);
    publish_inventory(inventory, true);
}

#[cfg(target_os = "linux")]
fn attach_pressure(inventory: &mut [Accelerator], devices: &[crate::compute::DeviceInfo]) {
    for device in inventory {
        if device.backing != MemoryBacking::Device {
            continue;
        }
        if let Some(verified) = devices.iter().find(|info| {
            info.backend == "gpu" && device.dispatch_id_matches(&format!("gpu:{}", info.id))
        }) {
            device.headroom_bytes = verified
                .available_bytes
                .map(|free| free.min(device.device_bytes));
            device.available_bytes = device.headroom_bytes.unwrap_or(0);
        }
    }
}

pub(crate) fn refresh_accelerators() -> Vec<Accelerator> {
    #[cfg(windows)]
    let report = dxcore::refresh_accelerators();
    #[cfg(not(windows))]
    let report = node_accelerators(true);
    publish_inventory(report, true)
}

/// The accelerators the device nodes report.
///
/// The device nodes carry no preference or dispatch facts, so those stay
/// unmeasured: no preference, no dispatch. Context-free GPU driver metadata
/// and DRM sysfs attributes merge into matching device entries by canonical
/// PCI `(domain, bus, device, function)` identity. Unified/integrated GPUs
/// report their memory under `shared_bytes` with `unified: true` and
/// `device_bytes: 0` so coherent memory is never double-counted.
#[cfg(not(windows))]
fn node_accelerators(fresh: bool) -> Vec<Accelerator> {
    #[cfg(target_os = "linux")]
    let measurements = if fresh {
        crate::compute::driver::measure_devices_fresh()
    } else {
        crate::compute::gpu_measurements()
    };
    #[cfg(not(target_os = "linux"))]
    let _ = fresh;
    #[cfg(not(target_os = "linux"))]
    let measurements: Vec<crate::compute::DeviceInfo> = Vec::new();
    let result: Vec<Accelerator> = probe()
        .into_iter()
        .map(|device| {
            let measurement = if device.kind == Kind::Gpu {
                pci_bus_id(&device.path).and_then(|bus| {
                    measurements
                        .iter()
                        .find(|info| pci_bus_ids_match(&info.id, &bus))
                })
            } else {
                None
            };
            let (sysfs_vendor, sysfs_device, sysfs_vram_total, sysfs_vram_free) =
                if device.kind == Kind::Gpu {
                    sysfs_gpu_facts(&device.path)
                } else {
                    (0, 0, None, None)
                };
            let unified = measurement.is_some_and(|info| info.unified);
            let (device_bytes, available_bytes, shared_bytes) = if unified {
                (
                    0,
                    0,
                    measurement.and_then(|info| info.shared_bytes).unwrap_or(0),
                )
            } else {
                let total = measurement
                    .and_then(|info| info.dedicated_bytes)
                    .or(sysfs_vram_total)
                    .unwrap_or(0);
                let avail = measurement
                    .and_then(|info| info.available_bytes)
                    .or(sysfs_vram_free)
                    .unwrap_or(0)
                    .min(total);
                let shared = measurement.and_then(|info| info.shared_bytes).unwrap_or(0);
                (total, avail, shared)
            };
            Accelerator {
                backing: if unified {
                    MemoryBacking::System
                } else if measurement.is_some_and(|info| info.dedicated_bytes.is_some()) {
                    MemoryBacking::Device
                } else {
                    MemoryBacking::Unknown
                },
                dispatch_identity: if device.kind == Kind::Gpu {
                    pci_bus_id(&device.path).and_then(|id| gpu_dispatch_id(&id))
                } else {
                    None
                },
                headroom_bytes: measurement
                    .and_then(|info| info.available_bytes)
                    .or(sysfs_vram_free),
                compute: device.kind == Kind::Gpu,
                device,
                device_bytes,
                available_bytes,
                device_id: sysfs_device,
                preference: ComputePreference::Unspecified,
                shared_bytes,
                unified,
                vendor_id: sysfs_vendor,
                vector_bytes: measurement.map(|info| info.vector_bytes).unwrap_or(0),
                workgroup: measurement.map(|info| info.workgroup).unwrap_or((0, 0, 0)),
                ml: None,
            }
        })
        .collect();
    result
}

/// Read lightweight DRM sysfs PCI vendor/device IDs and VRAM total/free bytes
/// (when published by the kernel driver, e.g. amdgpu) without opening any
/// graphics/compute device context.
#[cfg(not(windows))]
fn sysfs_gpu_facts(path: &str) -> (u32, u32, Option<u64>, Option<u64>) {
    #[cfg(target_os = "linux")]
    {
        let Some(node) = path.strip_prefix("/dev/dri/") else {
            return (0, 0, None, None);
        };
        let base = format!("/sys/class/drm/{node}/device");
        let read_hex = |file: &str| -> u32 {
            std::fs::read_to_string(format!("{base}/{file}"))
                .ok()
                .and_then(|s| {
                    let s = s.trim();
                    let hex = s
                        .strip_prefix("0x")
                        .or_else(|| s.strip_prefix("0X"))
                        .unwrap_or(s);
                    u32::from_str_radix(hex, 16).ok()
                })
                .unwrap_or(0)
        };
        let read_u64 = |file: &str| -> Option<u64> {
            std::fs::read_to_string(format!("{base}/{file}"))
                .ok()
                .and_then(|s| s.trim().parse::<u64>().ok())
        };
        let vendor = read_hex("vendor");
        let device = read_hex("device");
        let vram_total = read_u64("mem_info_vram_total");
        let vram_used = read_u64("mem_info_vram_used");
        let vram_free = match (vram_total, vram_used) {
            (Some(total), Some(used)) => Some(total.saturating_sub(used)),
            _ => None,
        };
        (vendor, device, vram_total, vram_free)
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = path;
        (0, 0, None, None)
    }
}

/// The PCI bus ID of the device behind one node path, taken from the device
/// symlink the kernel publishes for the sysfs entry. The driver reports the
/// same bus ID for the device in its own casing, so the comparison between
/// the two ignores case.
#[cfg(not(windows))]
fn pci_bus_id(path: &str) -> Option<String> {
    #[cfg(target_os = "linux")]
    {
        let node = path.strip_prefix("/dev/dri/")?;
        let target = std::fs::read_link(format!("/sys/class/drm/{node}/device")).ok()?;
        let name = target.file_name()?.to_string_lossy().to_string();
        (!name.is_empty()).then_some(name)
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = path;
        None
    }
}

/// The kernel driver a sysfs uevent names, when the OS records one.
#[cfg(target_os = "linux")]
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
    out.sort_by(|a, b| natural_device_path_key(&a.path).cmp(&natural_device_path_key(&b.path)));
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
    out.sort_by(|a, b| natural_device_path_key(&a.path).cmp(&natural_device_path_key(&b.path)));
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

/// The operating system's adapter enumeration, through DXCore.
///
/// DXCore is the operating system's own adapter list on Windows: it names
/// every adapter, its hardware class - graphics processor or neural
/// processor - the memory it measures, the compute preference the system
/// ranks it under, and the engines a machine-learning operator may be
/// dispatched to.
///
/// The bindings are link-time imports only, and every interface method sits
/// in the slot the system's own header declares for it, so the vtables
/// below line up with the interfaces the system hands back.
#[cfg(windows)]
mod dxcore {
    use super::{
        Accelerator, ComputePreference, Device, Kind, MemoryBacking, MlDispatch, MlEngine,
    };
    use std::ffi::c_void;
    use std::mem::{size_of, MaybeUninit};
    use std::ptr;

    /// A COM interface identifier.
    #[repr(C)]
    #[derive(Clone, Copy)]
    struct Guid {
        data1: u32,
        data2: u16,
        data3: u16,
        data4: [u8; 8],
    }

    impl Guid {
        /// Build an identifier from the parts the system records.
        const fn new(data1: u32, data2: u16, data3: u16, data4: [u8; 8]) -> Self {
            Self {
                data1,
                data2,
                data3,
                data4,
            }
        }
    }

    /// The system's adapter factory.
    const FACTORY: Guid = Guid::new(
        0x78ee5945,
        0xc36e,
        0x4b13,
        [0xa6, 0x69, 0x00, 0x5d, 0xd1, 0x1c, 0x0f, 0x06],
    );
    /// The system's adapter factory with the workload-filtered list.
    const FACTORY1: Guid = Guid::new(
        0xd5682e19,
        0x6d21,
        0x401c,
        [0x82, 0x7a, 0x9a, 0x51, 0xa4, 0xea, 0x35, 0xd7],
    );
    /// The system's adapter list.
    const LIST: Guid = Guid::new(
        0x526c7776,
        0x40e9,
        0x459b,
        [0xb7, 0x11, 0xf3, 0x2a, 0xd7, 0x6d, 0xfc, 0x28],
    );
    /// The system's adapter interface.
    const ADAPTER: Guid = Guid::new(
        0xf0db4c7f,
        0xfe5a,
        0x42a2,
        [0xbd, 0x62, 0xf2, 0xa6, 0xcf, 0x6f, 0xc8, 0x3e],
    );
    /// The system's adapter interface with the query-with-input method.
    const ADAPTER1: Guid = Guid::new(
        0xa0783366,
        0xcfa3,
        0x43be,
        [0x9d, 0x79, 0x55, 0xb2, 0xda, 0x97, 0xc6, 0x3c],
    );
    /// The attribute a graphics-processor adapter carries.
    const ATTRIBUTE_GPU: Guid = Guid::new(
        0xb69eb219,
        0x3ded,
        0x4464,
        [0x97, 0x9f, 0xa0, 0x0b, 0xd4, 0x68, 0x70, 0x06],
    );
    /// The attribute a neural-processor adapter carries.
    const ATTRIBUTE_NPU: Guid = Guid::new(
        0xd46140c4,
        0xadd7,
        0x451b,
        [0x9e, 0x56, 0x06, 0xfe, 0x8c, 0x3b, 0x58, 0xed],
    );
    /// The attribute an adapter that carries graphics compute carries.
    const ATTRIBUTE_D3D12_CORE_COMPUTE: Guid = Guid::new(
        0x248e2800,
        0xa793,
        0x4724,
        [0xab, 0xaa, 0x23, 0xa6, 0xde, 0x1b, 0xe0, 0x90],
    );

    /// The adapter's locally unique identifier.
    #[repr(C)]
    #[derive(Clone, Copy)]
    struct Luid {
        low_part: u32,
        high_part: i32,
    }

    /// The adapter's hardware identifiers.
    #[repr(C)]
    #[derive(Clone, Copy, Default)]
    struct HardwareIdParts {
        vendor_id: u32,
        device_id: u32,
        sub_system_id: u32,
        sub_vendor_id: u32,
        revision_id: u32,
    }

    /// One engine of one physical adapter.
    #[repr(C)]
    #[derive(Clone, Copy)]
    struct AdapterEngineIndex {
        physical_adapter_index: u32,
        engine_index: u32,
    }

    /// The engine name request.
    #[repr(C)]
    struct EngineNamePropertyInput {
        adapter_engine_index: AdapterEngineIndex,
        engine_name_length: u32,
        engine_name: *mut u16,
    }

    /// The engine name the system wrote.
    #[repr(C)]
    #[derive(Clone, Copy, Default)]
    struct EngineNamePropertyOutput {
        engine_name_length: u32,
    }

    /// The notification callback the factory accepts.
    type NotificationCallback = unsafe extern "system" fn(u32, *mut c_void, *mut c_void);

    /// The adapter factory's vtable.
    #[repr(C)]
    struct AdapterFactoryVtbl {
        query_interface:
            unsafe extern "system" fn(*mut c_void, *const Guid, *mut *mut c_void) -> i32,
        add_ref: unsafe extern "system" fn(*mut c_void) -> u32,
        release: unsafe extern "system" fn(*mut c_void) -> u32,
        create_adapter_list: unsafe extern "system" fn(
            *mut c_void,
            u32,
            *const Guid,
            *const Guid,
            *mut *mut c_void,
        ) -> i32,
        get_adapter_by_luid: unsafe extern "system" fn(
            *mut c_void,
            *const Luid,
            *const Guid,
            *mut *mut c_void,
        ) -> i32,
        is_notification_type_supported: unsafe extern "system" fn(*mut c_void, u32) -> bool,
        register_event_notification: unsafe extern "system" fn(
            *mut c_void,
            *mut c_void,
            u32,
            Option<NotificationCallback>,
            *mut c_void,
            *mut u32,
        ) -> i32,
        unregister_event_notification: unsafe extern "system" fn(*mut c_void, u32) -> i32,
    }

    /// The workload-filtered adapter factory's vtable.
    #[repr(C)]
    struct AdapterFactory1Vtbl {
        base: AdapterFactoryVtbl,
        create_adapter_list_by_workload: unsafe extern "system" fn(
            *mut c_void,
            u32,
            u32,
            u32,
            *const Guid,
            *mut *mut c_void,
        ) -> i32,
    }

    /// The adapter list's vtable.
    #[repr(C)]
    struct AdapterListVtbl {
        query_interface:
            unsafe extern "system" fn(*mut c_void, *const Guid, *mut *mut c_void) -> i32,
        add_ref: unsafe extern "system" fn(*mut c_void) -> u32,
        release: unsafe extern "system" fn(*mut c_void) -> u32,
        get_adapter:
            unsafe extern "system" fn(*mut c_void, u32, *const Guid, *mut *mut c_void) -> i32,
        get_adapter_count: unsafe extern "system" fn(*mut c_void) -> u32,
        is_stale: unsafe extern "system" fn(*mut c_void) -> bool,
        get_factory: unsafe extern "system" fn(*mut c_void, *const Guid, *mut *mut c_void) -> i32,
        sort: unsafe extern "system" fn(*mut c_void, u32, *const u32) -> i32,
        is_adapter_preference_supported: unsafe extern "system" fn(*mut c_void, u32) -> bool,
    }

    /// The adapter's vtable.
    #[repr(C)]
    struct AdapterVtbl {
        query_interface:
            unsafe extern "system" fn(*mut c_void, *const Guid, *mut *mut c_void) -> i32,
        add_ref: unsafe extern "system" fn(*mut c_void) -> u32,
        release: unsafe extern "system" fn(*mut c_void) -> u32,
        is_valid: unsafe extern "system" fn(*mut c_void) -> bool,
        is_attribute_supported: unsafe extern "system" fn(*mut c_void, *const Guid) -> bool,
        is_property_supported: unsafe extern "system" fn(*mut c_void, u32) -> bool,
        get_property: unsafe extern "system" fn(*mut c_void, u32, usize, *mut c_void) -> i32,
        get_property_size: unsafe extern "system" fn(*mut c_void, u32, *mut usize) -> i32,
        is_query_state_supported: unsafe extern "system" fn(*mut c_void, u32) -> bool,
        query_state: unsafe extern "system" fn(
            *mut c_void,
            u32,
            usize,
            *const c_void,
            usize,
            *mut c_void,
        ) -> i32,
        is_set_state_supported: unsafe extern "system" fn(*mut c_void, u32) -> bool,
        set_state: unsafe extern "system" fn(
            *mut c_void,
            u32,
            usize,
            *const c_void,
            usize,
            *const c_void,
        ) -> i32,
        get_factory: unsafe extern "system" fn(*mut c_void, *const Guid, *mut *mut c_void) -> i32,
    }

    /// The adapter's query-with-input vtable.
    #[repr(C)]
    struct Adapter1Vtbl {
        base: AdapterVtbl,
        get_property_with_input: unsafe extern "system" fn(
            *mut c_void,
            u32,
            usize,
            *const c_void,
            usize,
            *mut c_void,
        ) -> i32,
    }

    /// The adapter property values the report reads.
    const PROPERTY_INSTANCE_LUID: u32 = 0;
    const PROPERTY_DRIVER_DESCRIPTION: u32 = 2;
    const PROPERTY_DEDICATED_ADAPTER_MEMORY: u32 = 7;
    const PROPERTY_SHARED_SYSTEM_MEMORY: u32 = 9;
    const PROPERTY_IS_HARDWARE: u32 = 11;
    const PROPERTY_IS_INTEGRATED: u32 = 12;
    const PROPERTY_HARDWARE_ID_PARTS: u32 = 14;
    const PROPERTY_PHYSICAL_ADAPTER_COUNT: u32 = 15;
    const PROPERTY_ADAPTER_ENGINE_COUNT: u32 = 16;
    const PROPERTY_ADAPTER_ENGINE_NAME: u32 = 17;

    /// The adapter preference values the system ranks adapters under.
    const PREFERENCE_HARDWARE: u32 = 0;
    const PREFERENCE_MINIMUM_POWER: u32 = 1;
    const PREFERENCE_HIGH_PERFORMANCE: u32 = 2;

    /// The machine-learning workload the system filters adapters by.
    const WORKLOAD_MACHINE_LEARNING: u32 = 3;
    /// The runtime filter that keeps every runtime.
    const RUNTIME_FILTER_NONE: u32 = 0;
    /// The hardware types the product can drive.
    const HARDWARE_TYPE_GPU: u32 = 0x1;
    const HARDWARE_TYPE_NPU: u32 = 0x4;

    /// The largest driver description the report reads.
    const MAX_DESCRIPTION_BYTES: usize = 4096;

    /// The system's adapter factory.
    struct Factory {
        /// The factory interface pointer.
        pointer: *mut c_void,
        /// Whether the factory exposes the workload-filtered adapter list.
        workload_lists: bool,
    }

    /// The vtable of a COM interface pointer.
    ///
    /// # Safety
    /// The pointer must be a live interface pointer whose first field is the
    /// vtable pointer of the named interface.
    unsafe fn vtable<'a, T>(object: *mut c_void) -> &'a T {
        &*(*(object as *const *const T))
    }

    /// Drop one interface reference.
    ///
    /// # Safety
    /// The object must be a live interface pointer.
    unsafe fn release(object: *mut c_void) {
        // SAFETY: every interface here starts with the three IUnknown slots,
        // so Release sits at slot 2 of the vtable the object carries.
        let vtable = *(object as *const *const *const c_void);
        let release: unsafe extern "system" fn(*mut c_void) -> u32 =
            std::mem::transmute(*vtable.add(2));
        release(object);
    }

    /// The system's adapter factory, when the system exposes one.
    fn adapter_factory() -> Option<Factory> {
        // Keep discovery optional even when the host has no DXCore import library.
        let export = crate::compute::adapters::factory_export().ok()?;
        // SAFETY: the system module stays loaded and the export uses this factory ABI.
        let create: unsafe extern "system" fn(*const Guid, *mut *mut c_void) -> i32 =
            unsafe { std::mem::transmute(export) };
        let mut factory: *mut c_void = ptr::null_mut();
        // SAFETY: the call writes the interface pointer the system returns.
        let hr = unsafe { create(&FACTORY1, &mut factory) };
        if hr >= 0 && !factory.is_null() {
            return Some(Factory {
                pointer: factory,
                workload_lists: true,
            });
        }
        let mut factory: *mut c_void = ptr::null_mut();
        // SAFETY: as above, for the factory without the workload list.
        let hr = unsafe { create(&FACTORY, &mut factory) };
        if hr >= 0 && !factory.is_null() {
            return Some(Factory {
                pointer: factory,
                workload_lists: false,
            });
        }
        None
    }

    /// The system's adapter list: every adapter, or the adapters that carry
    /// the machine-learning workload.
    fn adapter_list(factory: &Factory, machine_learning: bool) -> Option<*mut c_void> {
        let mut list: *mut c_void = ptr::null_mut();
        if machine_learning && factory.workload_lists {
            // SAFETY: the workload list call takes the workload, the runtime
            // and hardware-type filters and writes the list pointer.
            let hr = unsafe {
                ((*vtable::<AdapterFactory1Vtbl>(factory.pointer)).create_adapter_list_by_workload)(
                    factory.pointer,
                    WORKLOAD_MACHINE_LEARNING,
                    RUNTIME_FILTER_NONE,
                    HARDWARE_TYPE_GPU | HARDWARE_TYPE_NPU,
                    &LIST,
                    &mut list,
                )
            };
            if hr >= 0 && !list.is_null() {
                return Some(list);
            }
            return None;
        }
        // SAFETY: the list call takes the attribute count - zero, no filter -
        // and writes the list pointer.
        let hr = unsafe {
            ((*vtable::<AdapterFactoryVtbl>(factory.pointer)).create_adapter_list)(
                factory.pointer,
                0,
                ptr::null(),
                &LIST,
                &mut list,
            )
        };
        if hr >= 0 && !list.is_null() {
            Some(list)
        } else {
            None
        }
    }

    /// The adapters in the list, in list order.
    fn adapters(list: *mut c_void) -> Vec<*mut c_void> {
        // SAFETY: the list is a live adapter list interface.
        let vtbl = unsafe { vtable::<AdapterListVtbl>(list) };
        // SAFETY: the count call takes the list and returns its length.
        let count = unsafe { ((*vtbl).get_adapter_count)(list) };
        let mut out = Vec::new();
        for index in 0..count {
            let mut adapter: *mut c_void = ptr::null_mut();
            // SAFETY: the call writes the adapter pointer the system returns.
            let hr = unsafe { ((*vtbl).get_adapter)(list, index, &ADAPTER, &mut adapter) };
            if hr >= 0 && !adapter.is_null() {
                out.push(adapter);
            }
        }
        out
    }

    /// The identity of one adapter.
    ///
    /// # Safety
    /// The adapter must be a live adapter pointer.
    unsafe fn identity(adapter: *mut c_void) -> String {
        match read_property::<Luid>(adapter, PROPERTY_INSTANCE_LUID) {
            Some(luid) => format!(
                "luid:0x{:08x},0x{:08x}",
                luid.low_part, luid.high_part as u32
            ),
            None => String::new(),
        }
    }

    /// The identities of the given adapters, in order, releasing each one.
    fn identities(adapters: Vec<*mut c_void>) -> Vec<String> {
        let mut out = Vec::with_capacity(adapters.len());
        for adapter in adapters {
            // SAFETY: the adapter is a live adapter pointer.
            let identity = unsafe { identity(adapter) };
            // SAFETY: the reference this probe holds is dropped.
            unsafe { release(adapter) };
            out.push(identity);
        }
        out
    }

    /// The adapter identities in the order the system ranks them under the
    /// given preference.
    fn sorted_identities(list: *mut c_void, preference: u32) -> Vec<String> {
        let preferences = [PREFERENCE_HARDWARE, preference];
        // SAFETY: the list is a live adapter list interface.
        let vtbl = unsafe { vtable::<AdapterListVtbl>(list) };
        // SAFETY: the sort reads the preference count and that many values.
        let hr = unsafe { ((*vtbl).sort)(list, preferences.len() as u32, preferences.as_ptr()) };
        if hr < 0 {
            return Vec::new();
        }
        identities(adapters(list))
    }

    /// Read one adapter property into a caller buffer.
    ///
    /// # Safety
    /// The adapter must be a live adapter pointer, and the property's bytes
    /// must fit the buffer.
    unsafe fn read_property<T: Copy>(adapter: *mut c_void, property: u32) -> Option<T> {
        let vtbl = vtable::<AdapterVtbl>(adapter);
        if !((*vtbl).is_property_supported)(adapter, property) {
            return None;
        }
        let mut value = MaybeUninit::<T>::uninit();
        // SAFETY: the property writes the property's own bytes into the
        // caller's buffer, which is exactly the size the property declares.
        let hr = ((*vtbl).get_property)(
            adapter,
            property,
            size_of::<T>(),
            value.as_mut_ptr() as *mut c_void,
        );
        if hr < 0 {
            None
        } else {
            Some(value.assume_init())
        }
    }

    /// Whether the adapter carries the given attribute.
    ///
    /// # Safety
    /// The adapter must be a live adapter pointer.
    unsafe fn attribute_supported(adapter: *mut c_void, attribute: &Guid) -> bool {
        let vtbl = vtable::<AdapterVtbl>(adapter);
        ((*vtbl).is_attribute_supported)(adapter, attribute)
    }

    /// The adapter's driver description.
    ///
    /// # Safety
    /// The adapter must be a live adapter pointer.
    unsafe fn driver_description(adapter: *mut c_void) -> Option<String> {
        let vtbl = vtable::<AdapterVtbl>(adapter);
        if !((*vtbl).is_property_supported)(adapter, PROPERTY_DRIVER_DESCRIPTION) {
            return None;
        }
        let mut size: usize = 0;
        if ((*vtbl).get_property_size)(adapter, PROPERTY_DRIVER_DESCRIPTION, &mut size) < 0
            || size == 0
            || size > MAX_DESCRIPTION_BYTES
        {
            return None;
        }
        let mut buffer = vec![0u8; size];
        if ((*vtbl).get_property)(
            adapter,
            PROPERTY_DRIVER_DESCRIPTION,
            size,
            buffer.as_mut_ptr() as *mut c_void,
        ) < 0
        {
            return None;
        }
        // The description is a NUL-terminated UTF-8 string in the caller's
        // buffer.
        let end = buffer
            .iter()
            .position(|byte| *byte == 0)
            .unwrap_or(buffer.len());
        if let Ok(text) = std::str::from_utf8(&buffer[..end]) {
            if !text.is_empty() {
                return Some(text.to_string());
            }
        }
        // A system that stores the description as a `char*` property hands
        // back the pointer instead of the characters.
        if size == size_of::<*const u8>() {
            let mut pointer: *const u8 = ptr::null();
            // SAFETY: the buffer holds the property's own bytes, which are
            // the pointer the system wrote.
            unsafe {
                std::ptr::copy_nonoverlapping(
                    buffer.as_ptr() as *const *const u8,
                    &mut pointer as *mut *const u8,
                    1,
                )
            };
            if !pointer.is_null() {
                let mut text = Vec::new();
                for index in 0..MAX_DESCRIPTION_BYTES {
                    // SAFETY: the pointer is the system's own string; the read
                    // stops at the terminator or the bound.
                    let byte = unsafe { *pointer.add(index) };
                    if byte == 0 {
                        break;
                    }
                    text.push(byte);
                }
                if let Ok(text) = String::from_utf8(text) {
                    if !text.is_empty() {
                        return Some(text);
                    }
                }
            }
        }
        None
    }

    /// The number of engines one physical adapter publishes.
    ///
    /// # Safety
    /// The adapter must be a live adapter interface that carries the
    /// query-with-input method.
    unsafe fn engine_count(adapter: *mut c_void, physical: u32) -> Option<u32> {
        let vtbl = vtable::<Adapter1Vtbl>(adapter);
        let input = AdapterEngineIndex {
            physical_adapter_index: physical,
            engine_index: 0,
        };
        let mut count: u32 = 0;
        // SAFETY: the query reads the input size and that many bytes, and
        // writes the count into the caller's buffer.
        let hr = ((*vtbl).get_property_with_input)(
            adapter,
            PROPERTY_ADAPTER_ENGINE_COUNT,
            size_of::<AdapterEngineIndex>(),
            &input as *const AdapterEngineIndex as *const c_void,
            size_of::<u32>(),
            &mut count as *mut u32 as *mut c_void,
        );
        if hr >= 0 {
            return Some(count);
        }
        // A system that takes the physical adapter index on its own.
        let hr = ((*vtbl).get_property_with_input)(
            adapter,
            PROPERTY_ADAPTER_ENGINE_COUNT,
            size_of::<u32>(),
            &physical as *const u32 as *const c_void,
            size_of::<u32>(),
            &mut count as *mut u32 as *mut c_void,
        );
        if hr >= 0 {
            Some(count)
        } else {
            None
        }
    }

    /// The name of one engine.
    ///
    /// # Safety
    /// The adapter must be a live adapter interface that carries the
    /// query-with-input method.
    unsafe fn engine_name(adapter: *mut c_void, physical: u32, index: u32) -> Option<String> {
        let vtbl = vtable::<Adapter1Vtbl>(adapter);
        let mut buffer = [0u16; 64];
        let input = EngineNamePropertyInput {
            adapter_engine_index: AdapterEngineIndex {
                physical_adapter_index: physical,
                engine_index: index,
            },
            engine_name_length: buffer.len() as u32,
            engine_name: buffer.as_mut_ptr(),
        };
        let mut output = EngineNamePropertyOutput::default();
        // SAFETY: the query reads the input size and that many bytes - the
        // engine index and the name buffer it points at - and writes the
        // length the system produced.
        let hr = ((*vtbl).get_property_with_input)(
            adapter,
            PROPERTY_ADAPTER_ENGINE_NAME,
            size_of::<EngineNamePropertyInput>(),
            &input as *const EngineNamePropertyInput as *const c_void,
            size_of::<EngineNamePropertyOutput>(),
            &mut output as *mut EngineNamePropertyOutput as *mut c_void,
        );
        if hr < 0 {
            return None;
        }
        let length = (output.engine_name_length as usize).min(buffer.len());
        let text = String::from_utf16_lossy(&buffer[..length]);
        let text = text.trim_end_matches('\0').to_string();
        if text.is_empty() {
            None
        } else {
            Some(text)
        }
    }

    /// The engines a machine-learning operator may be dispatched to.
    ///
    /// # Safety
    /// The adapter must be a live adapter pointer.
    unsafe fn ml_engines(adapter: *mut c_void) -> Vec<MlEngine> {
        let mut engines = Vec::new();
        let mut adapter1: *mut c_void = ptr::null_mut();
        let vtbl = vtable::<AdapterVtbl>(adapter);
        // SAFETY: the query writes the interface pointer the system returns.
        if ((*vtbl).query_interface)(adapter, &ADAPTER1, &mut adapter1) < 0 || adapter1.is_null() {
            return engines;
        }
        let physical = read_property::<u32>(adapter, PROPERTY_PHYSICAL_ADAPTER_COUNT)
            .unwrap_or(1)
            .max(1);
        for physical_index in 0..physical {
            let Some(count) = engine_count(adapter1, physical_index) else {
                continue;
            };
            for index in 0..count {
                if let Some(name) = engine_name(adapter1, physical_index, index) {
                    engines.push(MlEngine {
                        physical: physical_index,
                        index,
                        name,
                    });
                }
            }
        }
        // SAFETY: the reference this probe holds is dropped.
        unsafe { release(adapter1) };
        engines
    }

    /// What the system reports for one adapter.
    struct Facts {
        /// The adapter's identity.
        identity: String,
        /// The adapter's 64-bit LUID key for capability caching.
        luid_key: u64,
        /// The adapter's driver description.
        name: String,
        /// The device class, when the adapter is a hardware accelerator the
        /// product can drive.
        kind: Option<Kind>,
        /// The vendor identifier.
        vendor_id: u32,
        /// The device identifier.
        device_id: u32,
        /// Dedicated device memory in bytes.
        dedicated_bytes: u64,
        /// Measured free local memory in bytes (zero when unmeasured or unified).
        available_bytes: u64,
        headroom_bytes: Option<u64>,
        /// Shared system memory in bytes.
        shared_bytes: u64,
        /// Measured neural vector length in bytes (zero when unmeasured).
        vector_bytes: u32,
        /// Measured graphics compute workgroup extents (zeros when unmeasured).
        workgroup: (u32, u32, u32),
        /// Whether the adapter is integrated with the system.
        is_integrated: Option<bool>,
        /// Whether the adapter carries graphics compute.
        compute: bool,
        /// The engines a machine-learning operator may be dispatched to.
        engines: Vec<MlEngine>,
    }

    /// The facts the system reports for one adapter.
    ///
    /// # Safety
    /// The adapter must be a live adapter pointer.
    unsafe fn facts(adapter: *mut c_void) -> Facts {
        let luid = read_property::<Luid>(adapter, PROPERTY_INSTANCE_LUID);
        let luid_key = luid.map_or(0, |l| {
            (u64::from(l.high_part as u32) << 32) | u64::from(l.low_part)
        });
        let identity = identity(adapter);
        let name = driver_description(adapter).unwrap_or_else(|| identity.clone());
        let is_npu = attribute_supported(adapter, &ATTRIBUTE_NPU);
        let is_gpu = attribute_supported(adapter, &ATTRIBUTE_GPU);
        let is_hardware = read_property::<u8>(adapter, PROPERTY_IS_HARDWARE)
            .map(|value| value != 0)
            .unwrap_or(true);
        let kind = match (is_hardware, is_npu, is_gpu) {
            (true, true, _) => Some(Kind::Npu),
            (true, false, true) => Some(Kind::Gpu),
            _ => None,
        };
        let parts = read_property::<HardwareIdParts>(adapter, PROPERTY_HARDWARE_ID_PARTS);
        let dedicated_bytes =
            read_property::<u64>(adapter, PROPERTY_DEDICATED_ADAPTER_MEMORY).unwrap_or(0);
        let shared_bytes =
            read_property::<u64>(adapter, PROPERTY_SHARED_SYSTEM_MEMORY).unwrap_or(0);
        let is_integrated =
            read_property::<u8>(adapter, PROPERTY_IS_INTEGRATED).map(|value| value != 0);
        let unified = is_integrated == Some(true) && shared_bytes > 0;
        let headroom_bytes = if unified || is_integrated != Some(false) || dedicated_bytes == 0 {
            None
        } else {
            crate::compute::adapters::query_local_available_bytes(adapter)
                .map(|bytes| bytes.min(dedicated_bytes))
        };
        let available_bytes = 0; // Process headroom does not measure physical free memory.
        let compute = attribute_supported(adapter, &ATTRIBUTE_D3D12_CORE_COMPUTE);
        let workgroup = if kind == Some(Kind::Gpu) && compute {
            crate::compute::adapters::cached_d3d12_workgroup(adapter, luid_key, true)
        } else {
            (0, 0, 0)
        };
        let vector_bytes = if kind == Some(Kind::Npu) {
            crate::compute::npu_graph::probe_hvx_vector_bytes()
        } else {
            0
        };
        Facts {
            identity,
            luid_key,
            name,
            kind,
            vendor_id: parts.map(|parts| parts.vendor_id).unwrap_or(0),
            device_id: parts.map(|parts| parts.device_id).unwrap_or(0),
            dedicated_bytes,
            available_bytes,
            headroom_bytes,
            shared_bytes,
            vector_bytes,
            workgroup,
            is_integrated,
            compute,
            engines: ml_engines(adapter),
        }
    }

    /// The accelerators the operating system reports, cached briefly so
    /// hot-path memory-budget and scheduler queries avoid repeating full
    /// DXCore COM enumeration on every call.
    pub(super) fn accelerators() -> Vec<Accelerator> {
        use std::sync::Mutex;
        use std::time::{Duration, Instant};
        static CACHE: Mutex<Option<(Instant, Vec<Accelerator>)>> = Mutex::new(None);
        const TTL: Duration = Duration::from_secs(2);
        {
            let guard = CACHE
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            if let Some((at, cached)) = guard.as_ref() {
                if at.elapsed() < TTL {
                    return cached.clone();
                }
            }
        }
        let fresh = accelerators_uncached();
        let mut guard = CACHE
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        *guard = Some((Instant::now(), fresh.clone()));
        fresh
    }

    pub(super) fn refresh_accelerators() -> Vec<Accelerator> {
        accelerators_uncached()
    }

    fn accelerators_uncached() -> Vec<Accelerator> {
        let Some(factory) = adapter_factory() else {
            return Vec::new();
        };
        let Some(list) = adapter_list(&factory, false) else {
            // SAFETY: the factory reference this probe holds is dropped.
            unsafe { release(factory.pointer) };
            return Vec::new();
        };
        // The machine-learning workload list names the adapters that carry
        // machine-learning operators.
        let machine_learning = if factory.workload_lists {
            match adapter_list(&factory, true) {
                Some(workload_list) => {
                    let identities = identities(adapters(workload_list));
                    // SAFETY: the list reference this probe holds is dropped.
                    unsafe { release(workload_list) };
                    identities
                }
                None => Vec::new(),
            }
        } else {
            Vec::new()
        };
        // The system's own orderings: the compute preference and the power
        // preference it ranks the adapters under.
        let high_performance = sorted_identities(list, PREFERENCE_HIGH_PERFORMANCE);
        let minimum_power = sorted_identities(list, PREFERENCE_MINIMUM_POWER);
        let mut out = Vec::new();
        for adapter in adapters(list) {
            // SAFETY: the adapter is a live adapter pointer.
            let facts = unsafe { facts(adapter) };
            // SAFETY: the reference this probe holds is dropped.
            unsafe { release(adapter) };
            let _ = facts.luid_key;
            let Some(kind) = facts.kind else {
                continue;
            };
            let preference = match (
                high_performance.first() == Some(&facts.identity),
                minimum_power.first() == Some(&facts.identity),
            ) {
                (true, false) => ComputePreference::HighPerformance,
                (false, true) => ComputePreference::MinimumPower,
                (true, true) => ComputePreference::HighPerformance,
                (false, false) => ComputePreference::Unspecified,
            };
            let ml = if machine_learning
                .iter()
                .any(|identity| identity == &facts.identity)
            {
                Some(MlDispatch {
                    engines: facts.engines,
                })
            } else {
                None
            };
            let unified = facts.is_integrated == Some(true) && facts.shared_bytes > 0;
            let dispatch_identity = super::adapter_pin(kind, &facts.identity);
            out.push(Accelerator {
                backing: if unified {
                    MemoryBacking::System
                } else if facts.is_integrated == Some(false) && facts.dedicated_bytes > 0 {
                    MemoryBacking::Device
                } else {
                    MemoryBacking::Unknown
                },
                dispatch_identity,
                headroom_bytes: facts.headroom_bytes,
                device: Device {
                    kind,
                    name: facts.name,
                    path: facts.identity,
                },
                vendor_id: facts.vendor_id,
                device_id: facts.device_id,
                device_bytes: if facts.is_integrated == Some(false) {
                    facts.dedicated_bytes
                } else {
                    0
                },
                available_bytes: facts.available_bytes,
                shared_bytes: facts.shared_bytes,
                vector_bytes: facts.vector_bytes,
                workgroup: facts.workgroup,
                unified,
                compute: facts.compute,
                preference,
                ml,
            });
        }
        // SAFETY: the list and factory references this probe holds are dropped.
        unsafe {
            release(list);
            release(factory.pointer);
        }
        // Deterministic ordering: HighPerformance first, then Unspecified,
        // then MinimumPower, with LUID path as tiebreaker.
        out.sort_by(|a, b| {
            let rank = |pref: ComputePreference| match pref {
                ComputePreference::HighPerformance => 0u8,
                ComputePreference::Unspecified => 1u8,
                ComputePreference::MinimumPower => 2u8,
            };
            rank(a.preference)
                .cmp(&rank(b.preference))
                .then_with(|| a.device.path.cmp(&b.device.path))
        });
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn adapter_pin_preserves_both_words_in_numeric_order() {
        assert_eq!(
            adapter_pin(Kind::Gpu, "luid:0xdeadcafe,0x11223344").as_deref(),
            Some("gpu:11223344deadcafe")
        );
        assert!(adapter_pin(Kind::Npu, "unknown").is_none());
    }

    #[test]
    fn captured_gpu_pin_matches_equivalent_pci_spelling_without_discovery() {
        let accelerator = Accelerator {
            device: Device {
                kind: Kind::Gpu,
                name: "test".into(),
                path: "/absent/device".into(),
            },
            dispatch_identity: Some("gpu:00000000:2d:00.0".into()),
            backing: MemoryBacking::Device,
            vendor_id: 0,
            device_id: 0,
            device_bytes: 0,
            available_bytes: 0,
            headroom_bytes: Some(0),
            shared_bytes: 0,
            vector_bytes: 0,
            workgroup: (0, 0, 0),
            unified: false,
            compute: true,
            preference: ComputePreference::Unspecified,
            ml: None,
        };
        assert_eq!(
            accelerator.dispatch_id().as_deref(),
            Some("gpu:00000000:2d:00.0")
        );
        #[cfg(target_os = "linux")]
        assert!(accelerator.dispatch_id_matches("gpu:0000:2D:00.0"));
        assert!(!accelerator.dispatch_id_matches("gpu:00000000:2e:00.0"));
        assert_eq!(accelerator.headroom_bytes, Some(0));
        assert_eq!(
            pressure_at_age(accelerator.headroom_bytes, Some(std::time::Duration::ZERO)),
            Some(0)
        );
        assert_eq!(
            pressure_at_age(
                accelerator.headroom_bytes,
                Some(PRESSURE_MAX_AGE + std::time::Duration::from_nanos(1))
            ),
            None
        );
        #[cfg(target_os = "linux")]
        {
            let mut metadata = accelerator.clone();
            metadata.device_bytes = 100;
            metadata.headroom_bytes = None;
            let mut verified = crate::compute::DeviceInfo {
                id: "0000:2d:00.0".into(),
                name: "test".into(),
                backend: "gpu".into(),
                dedicated_bytes: Some(100),
                shared_bytes: None,
                available_bytes: Some(88),
                unified: false,
                vector_bytes: 0,
                workgroup: (256, 1, 1),
            };
            for free in [Some(88), Some(3), Some(0), None] {
                verified.available_bytes = free;
                attach_pressure(
                    std::slice::from_mut(&mut metadata),
                    std::slice::from_ref(&verified),
                );
                assert_eq!(metadata.headroom_bytes, free);
                assert_eq!(metadata.available_bytes, free.unwrap_or_default());
            }
        }
        let mut changed = accelerator.clone();
        changed.headroom_bytes = Some(12);
        assert!(!same_inventory(&[accelerator.clone()], &[changed.clone()]));
        changed.headroom_bytes = Some(0);
        changed.dispatch_identity = Some("gpu:00000000:2e:00.0".into());
        assert!(!same_inventory(&[accelerator], &[changed]));
    }

    #[test]
    fn canonical_pci_address_matches_four_and_eight_digit_domains() {
        assert_eq!(
            parse_pci_address("0000:2d:00.0"),
            Some(PciAddress {
                domain: 0,
                bus: 0x2d,
                device: 0,
                function: 0,
            })
        );
        assert_eq!(
            parse_pci_address("00000000:2D:00.0"),
            parse_pci_address("0000:2d:00.0")
        );
        assert!(pci_bus_ids_match("0000:2d:00.0", "00000000:2D:00.0"));
        assert!(pci_bus_ids_match("0001:0a:1f.7", "00000001:0A:1F.7"));
        assert!(pci_bus_ids_match("2d:00.0", "0000:2d:00.0"));
        assert!(!pci_bus_ids_match("0000:2d:00.0", "0000:2e:00.0"));
        assert_eq!(parse_pci_address("0000:2d:20.0"), None); // device > 31
        assert_eq!(parse_pci_address("0000:2d:00.8"), None); // function > 7
        assert_eq!(parse_pci_address(""), None);
    }

    #[test]
    fn natural_device_path_key_orders_render_nodes_and_accel_nodes_deterministically() {
        let mut paths = vec![
            "/dev/dri/renderD129",
            "/dev/dri/renderD1000",
            "/dev/dri/renderD128",
        ];
        paths.sort_by(|a, b| natural_device_path_key(a).cmp(&natural_device_path_key(b)));
        assert_eq!(
            paths,
            vec![
                "/dev/dri/renderD128",
                "/dev/dri/renderD129",
                "/dev/dri/renderD1000",
            ]
        );
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn cuda_memory_classification_separates_discrete_and_unified_devices() {
        let (ded, shr, avail, unified) =
            crate::compute::driver::classify_cuda_memory(24 << 30, false, Some(18 << 30));
        assert_eq!(ded, Some(24 << 30));
        assert_eq!(shr, None);
        assert_eq!(avail, Some(18 << 30));
        assert!(!unified);

        // Unmeasured free VRAM stays None (never fabricated as total).
        let (ded, shr, avail, unified) =
            crate::compute::driver::classify_cuda_memory(24 << 30, false, None);
        assert_eq!(ded, Some(24 << 30));
        assert_eq!(shr, None);
        assert_eq!(avail, None);
        assert!(!unified);

        // Integrated / coherent UMA (e.g. DGX Spark GB10 / Jetson): moves to
        // shared_bytes with unified=true and dedicated_bytes=None.
        let (ded, shr, avail, unified) =
            crate::compute::driver::classify_cuda_memory(128 << 30, true, Some(100 << 30));
        assert_eq!(ded, None);
        assert_eq!(shr, Some(128 << 30));
        assert_eq!(avail, None);
        assert!(unified);
    }
}
