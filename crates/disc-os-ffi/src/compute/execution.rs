//! Direct3D command submission and tensor transfers for one DirectML tile.

use super::{adapters, graph, half, Device};
use core::ffi::c_void;
use core::mem::transmute;
use core::ptr::{null, null_mut};
use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

type Raw = *mut c_void;

#[repr(C)]
struct Guid(u32, u16, u16, [u8; 8]);

const DEVICE_ID: Guid = Guid(
    0x189819f1,
    0x1db6,
    0x4b57,
    [0xbe, 0x54, 0x18, 0x21, 0x33, 0x9b, 0x85, 0xf7],
);
const QUEUE_ID: Guid = Guid(
    0x0ec870a6,
    0x5d7e,
    0x4c22,
    [0x8c, 0xfc, 0x5b, 0xaa, 0xe0, 0x76, 0x16, 0xed],
);
const ALLOCATOR_ID: Guid = Guid(
    0x6102dee4,
    0xaf59,
    0x4b09,
    [0xb9, 0x99, 0xb4, 0x4d, 0x73, 0xf0, 0x9b, 0x24],
);
const LIST_ID: Guid = Guid(
    0x5b160d0f,
    0xac1b,
    0x4185,
    [0x8b, 0xa8, 0xb3, 0xae, 0x42, 0xa5, 0xa4, 0x55],
);
const RESOURCE_ID: Guid = Guid(
    0x696442be,
    0xa72e,
    0x4059,
    [0xbc, 0x79, 0x5b, 0x5c, 0x98, 0x04, 0x0f, 0xad],
);
const HEAP_ID: Guid = Guid(
    0x8efb471d,
    0x616c,
    0x4f49,
    [0x90, 0xf7, 0x12, 0x7b, 0xb7, 0x63, 0xfa, 0x51],
);
const FENCE_ID: Guid = Guid(
    0x0a753dcf,
    0xc4d8,
    0x4b91,
    [0xad, 0xf6, 0xbe, 0x5a, 0x60, 0xd9, 0x5a, 0x76],
);
const INITIALIZER_ID: Guid = Guid(
    0x427c1113,
    0x435c,
    0x469c,
    [0x86, 0x76, 0x4d, 0x5d, 0xd0, 0x72, 0xf8, 0x13],
);
const RECORDER_ID: Guid = Guid(
    0xe6857a76,
    0x2e3e,
    0x4fdd,
    [0xbf, 0xf4, 0x5d, 0x2b, 0xa1, 0x0f, 0xb4, 0x53],
);
const BINDING_ID: Guid = Guid(
    0x29c687dc,
    0xde74,
    0x4e3b,
    [0xab, 0x00, 0x11, 0x68, 0xf2, 0xfc, 0x3c, 0xfc],
);

#[link(name = "kernel32")]
unsafe extern "system" {
    fn CreateEventW(attributes: Raw, manual: i32, initial: i32, name: *const u16) -> Raw;
    fn WaitForSingleObject(handle: Raw, millis: u32) -> u32;
    fn CloseHandle(handle: isize) -> i32;
    fn GlobalMemoryStatusEx(status: *mut MemoryStatus) -> i32;
    fn GetCurrentProcess() -> Raw;
    fn LoadLibraryExW(name: *const u16, file: Raw, flags: u32) -> Raw;
    fn FreeLibrary(module: Raw) -> i32;
}

#[link(name = "psapi")]
unsafe extern "system" {
    fn GetProcessMemoryInfo(process: Raw, counters: *mut ProcessMemory, bytes: u32) -> i32;
}

fn memory_status() -> Option<MemoryStatus> {
    let mut status = MemoryStatus {
        bytes: core::mem::size_of::<MemoryStatus>() as u32,
        load_percent: 0,
        total_physical: 0,
        available_physical: 0,
        total_page: 0,
        available_page: 0,
        total_virtual: 0,
        available_virtual: 0,
        available_extended: 0,
    };
    // SAFETY: The structure has the documented MEMORYSTATUSEX layout and
    // declares its own byte size before the operating system writes it.
    (unsafe { GlobalMemoryStatusEx(&mut status) } != 0).then_some(status)
}

#[repr(C)]
struct ProcessMemory {
    bytes: u32,
    faults: u32,
    peak_working: usize,
    working: usize,
    peak_paged: usize,
    paged: usize,
    peak_nonpaged: usize,
    nonpaged: usize,
    pagefile: usize,
    peak_pagefile: usize,
}

fn resident_bytes() -> Option<u64> {
    let mut counters = ProcessMemory {
        bytes: core::mem::size_of::<ProcessMemory>() as u32,
        faults: 0,
        peak_working: 0,
        working: 0,
        peak_paged: 0,
        paged: 0,
        peak_nonpaged: 0,
        nonpaged: 0,
        pagefile: 0,
        peak_pagefile: 0,
    };
    // SAFETY: PROCESS_MEMORY_COUNTERS has the documented layout and size.
    (unsafe { GetProcessMemoryInfo(GetCurrentProcess(), &mut counters, counters.bytes) } != 0)
        .then_some(counters.working as u64)
}

static RESERVED_BYTES: AtomicU64 = AtomicU64::new(0);

struct Reservation(u64);

impl Drop for Reservation {
    fn drop(&mut self) {
        RESERVED_BYTES.fetch_sub(self.0, Ordering::AcqRel);
    }
}

struct Com(Raw);
impl Drop for Com {
    fn drop(&mut self) {
        if !self.0.is_null() {
            // SAFETY: An owned COM reference is released exactly once.
            unsafe {
                let release: unsafe extern "system" fn(Raw) -> u32 = transmute(method(self.0, 2));
                release(self.0);
            }
        }
    }
}

struct CachedGraph {
    npu: bool,
    d3d: Com,
    graph: graph::CompiledGraph,
    persistent: Option<Com>,
    _reservation: Arc<Reservation>,
    last_used: AtomicU64,
}

// D3D12 and DirectML compiled interfaces are free-threaded. The graph is
// immutable after initialization; each dispatch owns separate bindings and
// command resources, and the persistent buffer is only read afterward.
unsafe impl Send for CachedGraph {}
unsafe impl Sync for CachedGraph {}

#[derive(Default)]
struct GraphCache {
    entries: HashMap<(bool, String, u32, u32, u32, u32, u32), Arc<CachedGraph>>,
    clock: u64,
}

static GRAPHS: OnceLock<Mutex<GraphCache>> = OnceLock::new();

fn graphs() -> &'static Mutex<GraphCache> {
    GRAPHS.get_or_init(|| Mutex::new(GraphCache::default()))
}

fn reserve(cache: &mut GraphCache, bytes: u64) -> Result<Reservation, String> {
    loop {
        let status =
            memory_status().ok_or("system memory capacity unavailable; use CPU fallback")?;
        let resident =
            resident_bytes().ok_or("process memory usage unavailable; use CPU fallback")?;
        let budget = status.total_physical / 2;
        let reserved = RESERVED_BYTES.load(Ordering::Acquire);
        let fits = resident.saturating_add(reserved).saturating_add(bytes) <= budget
            && bytes <= status.available_physical;
        if fits {
            RESERVED_BYTES.fetch_add(bytes, Ordering::AcqRel);
            return Ok(Reservation(bytes));
        }
        let oldest = cache
            .entries
            .iter()
            .filter(|(_, item)| Arc::strong_count(item) == 1)
            .min_by_key(|(_, item)| item.last_used.load(Ordering::Relaxed))
            .map(|(key, _)| key.clone());
        match oldest {
            Some(key) => {
                cache.entries.remove(&key);
            }
            None => return Err(
                "compute allocation exceeds measured Standard memory headroom; use CPU fallback"
                    .into(),
            ),
        }
    }
}

fn expand_reservation(
    cache: &mut GraphCache,
    reservation: &mut Reservation,
    desired: u64,
) -> Result<(), String> {
    if desired <= reservation.0 {
        return Ok(());
    }
    let extra = reserve(cache, desired - reservation.0)?;
    reservation.0 = desired;
    core::mem::forget(extra);
    Ok(())
}

fn projected_graph_bytes(width: u32, height: u32, scale: u32) -> Result<u64, String> {
    let pixels = u64::from(width)
        .checked_mul(u64::from(height))
        .ok_or("tile dimensions overflow")?;
    let output = pixels
        .checked_mul(u64::from(scale).pow(2))
        .ok_or("output dimensions overflow")?;
    pixels
        .checked_add(output)
        .and_then(|sum| sum.checked_add(u64::from(scale).pow(2) * if scale == 2 { 25 } else { 9 }))
        .and_then(|sum| sum.checked_mul(2))
        .ok_or_else(|| "compute tensor projection overflow".into())
}

#[repr(C)]
struct MemoryStatus {
    bytes: u32,
    load_percent: u32,
    total_physical: u64,
    available_physical: u64,
    total_page: u64,
    available_page: u64,
    total_virtual: u64,
    available_virtual: u64,
    available_extended: u64,
}

struct PendingSubmission {
    npu: bool,
    interfaces: Vec<usize>,
    fence: usize,
    value: u64,
    library: usize,
    _reservations: Vec<Arc<Reservation>>,
}

static PENDING: OnceLock<Mutex<Vec<PendingSubmission>>> = OnceLock::new();

fn pending_submissions() -> &'static Mutex<Vec<PendingSubmission>> {
    PENDING.get_or_init(|| Mutex::new(Vec::new()))
}

fn check_pending(npu: bool) -> Result<(), String> {
    let mut pending = pending_submissions()
        .lock()
        .map_err(|_| "compute retirement state failed")?;
    let mut index = 0;
    while index < pending.len() {
        let item = &pending[index];
        // SAFETY: The pending record retains the fence and every submitted
        // interface, and COM fence slot eight is GetCompletedValue.
        let completed = unsafe {
            let call: unsafe extern "system" fn(Raw) -> u64 =
                transmute(method(item.fence as Raw, 8));
            call(item.fence as Raw)
        };
        if completed >= item.value || completed == u64::MAX {
            let item = pending.remove(index);
            // SAFETY: The completed or removed device can no longer use the
            // submitted resources. These are the extra references we retained.
            unsafe {
                for pointer in item.interfaces {
                    let pointer = pointer as Raw;
                    let release: unsafe extern "system" fn(Raw) -> u32 =
                        transmute(method(pointer, 2));
                    release(pointer);
                }
                FreeLibrary(item.library as Raw);
            }
        } else {
            index += 1;
        }
    }
    if !pending.iter().any(|item| item.npu == npu) {
        Ok(())
    } else {
        Err("previous compute submission is still pending; use CPU fallback".into())
    }
}

#[repr(C)]
struct QueueDesc {
    kind: u32,
    priority: i32,
    flags: u32,
    node_mask: u32,
}
#[repr(C)]
struct HeapProperties {
    kind: u32,
    cpu_page: u32,
    pool: u32,
    creation_mask: u32,
    visible_mask: u32,
}
#[repr(C)]
struct ResourceDesc {
    dimension: u32,
    alignment: u64,
    width: u64,
    height: u32,
    depth: u16,
    mip: u16,
    format: u32,
    sample_count: u32,
    sample_quality: u32,
    layout: u32,
    flags: u32,
}
#[repr(C)]
struct Architecture {
    node_index: u32,
    tiled: i32,
    unified: i32,
    coherent: i32,
    isolated_mmu: i32,
}
#[repr(C)]
struct DescriptorHeapDesc {
    kind: u32,
    count: u32,
    flags: u32,
    node_mask: u32,
}
#[repr(C)]
struct CpuHandle(usize);
#[repr(C)]
struct GpuHandle(u64);
#[repr(C)]
struct BindingProperties {
    count: u32,
    temporary_bytes: u64,
    persistent_bytes: u64,
}
#[repr(C)]
struct BindingTableDesc {
    dispatchable: Raw,
    cpu_handle: usize,
    gpu_handle: u64,
    count: u32,
}
#[derive(Clone, Copy)]
#[repr(C)]
struct BufferBinding {
    buffer: Raw,
    offset: u64,
    bytes: u64,
}
#[repr(C)]
struct BufferArrayBinding {
    binding_count: u32,
    bindings: *const BufferBinding,
}
#[derive(Clone, Copy)]
#[repr(C)]
struct BindingDesc {
    kind: u32,
    desc: *const c_void,
}
#[repr(C)]
struct Transition {
    resource: Raw,
    subresource: u32,
    before: u32,
    after: u32,
}
#[repr(C)]
union BarrierData {
    transition: core::mem::ManuallyDrop<Transition>,
    uav: Raw,
}
#[repr(C)]
struct Barrier {
    kind: u32,
    flags: u32,
    data: BarrierData,
}

fn status(result: i32, action: &str) -> Result<(), String> {
    if result < 0 {
        Err(format!("{action} failed with HRESULT {result:#010x}"))
    } else {
        Ok(())
    }
}

fn created(result: i32, pointer: Raw, action: &str) -> Result<Com, String> {
    if result < 0 {
        if !pointer.is_null() {
            // SAFETY: A non-null partial COM interface still owns one reference.
            unsafe {
                let release: unsafe extern "system" fn(Raw) -> u32 = transmute(method(pointer, 2));
                release(pointer);
            }
        }
        return Err(format!("{action} failed with HRESULT {result:#010x}"));
    }
    if pointer.is_null() {
        Err(format!("{action} returned no interface"))
    } else {
        Ok(Com(pointer))
    }
}

/// Caller checks that the pointer is a live COM interface and that the slot
/// matches its documented interface's vtable layout.
unsafe fn method(object: Raw, index: usize) -> Raw {
    *(*(object as *mut *mut Raw)).add(index)
}

fn create_device(adapter: &Device) -> Result<Com, String> {
    let mut out = null_mut();
    let symbol = adapters::d3d12_create()?;
    // SAFETY: The named export in the process-lifetime system library has the
    // documented D3D12CreateDevice signature.
    let create: unsafe extern "system" fn(Raw, u32, *const Guid, *mut Raw) -> i32 =
        unsafe { transmute(symbol) };
    // SAFETY: The selected DXCore adapter is live and `out` is writable.
    created(
        unsafe { create(adapter.adapter, adapter.feature_level, &DEVICE_ID, &mut out) },
        out,
        "D3D12CreateDevice",
    )
}

unsafe fn create_queue(device: Raw) -> Result<Com, String> {
    let f: unsafe extern "system" fn(Raw, *const QueueDesc, *const Guid, *mut Raw) -> i32 =
        transmute(method(device, 8));
    let mut out = null_mut();
    let hr = f(
        device,
        &QueueDesc {
            kind: 2,
            priority: 0,
            flags: 0,
            node_mask: 0,
        },
        &QUEUE_ID,
        &mut out,
    );
    created(hr, out, "CreateCommandQueue")
}

unsafe fn create_allocator(device: Raw) -> Result<Com, String> {
    let f: unsafe extern "system" fn(Raw, u32, *const Guid, *mut Raw) -> i32 =
        transmute(method(device, 9));
    let mut out = null_mut();
    created(
        f(device, 2, &ALLOCATOR_ID, &mut out),
        out,
        "CreateCommandAllocator",
    )
}

unsafe fn create_list(device: Raw, allocator: Raw) -> Result<Com, String> {
    let f: unsafe extern "system" fn(Raw, u32, u32, Raw, Raw, *const Guid, *mut Raw) -> i32 =
        transmute(method(device, 12));
    let mut out = null_mut();
    created(
        f(device, 0, 2, allocator, null_mut(), &LIST_ID, &mut out),
        out,
        "CreateCommandList",
    )
}

unsafe fn create_buffer(
    device: Raw,
    kind: u32,
    bytes: u64,
    state: u32,
    flags: u32,
) -> Result<Com, String> {
    let f: unsafe extern "system" fn(
        Raw,
        *const HeapProperties,
        u32,
        *const ResourceDesc,
        u32,
        *const c_void,
        *const Guid,
        *mut Raw,
    ) -> i32 = transmute(method(device, 27));
    let properties = HeapProperties {
        kind,
        cpu_page: 0,
        pool: 0,
        creation_mask: 1,
        visible_mask: 1,
    };
    let desc = ResourceDesc {
        dimension: 1,
        alignment: 0,
        width: bytes.max(4),
        height: 1,
        depth: 1,
        mip: 1,
        format: 0,
        sample_count: 1,
        sample_quality: 0,
        layout: 1,
        flags,
    };
    let mut out = null_mut();
    let hr = f(
        device,
        &properties,
        0,
        &desc,
        state,
        null(),
        &RESOURCE_ID,
        &mut out,
    );
    created(hr, out, "CreateCommittedResource")
}

unsafe fn coherent_memory(device: Raw) -> bool {
    let check: unsafe extern "system" fn(Raw, u32, *mut c_void, u32) -> i32 =
        transmute(method(device, 13));
    let mut architecture = Architecture {
        node_index: 0,
        tiled: 0,
        unified: 0,
        coherent: 0,
        isolated_mmu: 0,
    };
    check(
        device,
        16,
        &mut architecture as *mut _ as Raw,
        core::mem::size_of::<Architecture>() as u32,
    ) >= 0
        && architecture.unified != 0
        && architecture.coherent != 0
}

unsafe fn create_shared_buffer(device: Raw, bytes: u64) -> Result<Com, String> {
    let f: unsafe extern "system" fn(
        Raw,
        *const HeapProperties,
        u32,
        *const ResourceDesc,
        u32,
        *const c_void,
        *const Guid,
        *mut Raw,
    ) -> i32 = transmute(method(device, 27));
    let properties = HeapProperties {
        kind: 4,
        cpu_page: 3,
        pool: 1,
        creation_mask: 1,
        visible_mask: 1,
    };
    let desc = ResourceDesc {
        dimension: 1,
        alignment: 0,
        width: bytes.max(4),
        height: 1,
        depth: 1,
        mip: 1,
        format: 0,
        sample_count: 1,
        sample_quality: 0,
        layout: 1,
        flags: 4,
    };
    let mut out = null_mut();
    created(
        f(
            device,
            &properties,
            0,
            &desc,
            8,
            null(),
            &RESOURCE_ID,
            &mut out,
        ),
        out,
        "CreateCommittedResource coherent heap",
    )
}

unsafe fn create_descriptor_heap(device: Raw, count: u32) -> Result<Com, String> {
    let f: unsafe extern "system" fn(Raw, *const DescriptorHeapDesc, *const Guid, *mut Raw) -> i32 =
        transmute(method(device, 14));
    let mut out = null_mut();
    let hr = f(
        device,
        &DescriptorHeapDesc {
            kind: 0,
            count: count.max(1),
            flags: 1,
            node_mask: 0,
        },
        &HEAP_ID,
        &mut out,
    );
    created(hr, out, "CreateDescriptorHeap")
}

unsafe fn create_fence(device: Raw) -> Result<Com, String> {
    let f: unsafe extern "system" fn(Raw, u64, u32, *const Guid, *mut Raw) -> i32 =
        transmute(method(device, 36));
    let mut out = null_mut();
    created(f(device, 0, 0, &FENCE_ID, &mut out), out, "CreateFence")
}

unsafe fn binding_properties(dispatchable: Raw) -> BindingProperties {
    let f: unsafe extern "system" fn(Raw, *mut BindingProperties) =
        transmute(method(dispatchable, 8));
    let mut properties = core::mem::MaybeUninit::<BindingProperties>::uninit();
    f(dispatchable, properties.as_mut_ptr());
    properties.assume_init()
}

unsafe fn create_initializer(dml: Raw, compiled: Raw) -> Result<Com, String> {
    let f: unsafe extern "system" fn(Raw, u32, *const Raw, *const Guid, *mut Raw) -> i32 =
        transmute(method(dml, 10));
    let mut out = null_mut();
    created(
        f(dml, 1, &compiled, &INITIALIZER_ID, &mut out),
        out,
        "CreateOperatorInitializer",
    )
}

unsafe fn create_recorder(dml: Raw) -> Result<Com, String> {
    let f: unsafe extern "system" fn(Raw, *const Guid, *mut Raw) -> i32 =
        transmute(method(dml, 11));
    let mut out = null_mut();
    created(f(dml, &RECORDER_ID, &mut out), out, "CreateCommandRecorder")
}

unsafe fn create_binding_table(
    dml: Raw,
    dispatchable: Raw,
    heap: Raw,
    count: u32,
) -> Result<Com, String> {
    let cpu: unsafe extern "system" fn(Raw, *mut CpuHandle) = transmute(method(heap, 9));
    let gpu: unsafe extern "system" fn(Raw, *mut GpuHandle) = transmute(method(heap, 10));
    let mut cpu_handle = core::mem::MaybeUninit::<CpuHandle>::uninit();
    let mut gpu_handle = core::mem::MaybeUninit::<GpuHandle>::uninit();
    cpu(heap, cpu_handle.as_mut_ptr());
    gpu(heap, gpu_handle.as_mut_ptr());
    let table = BindingTableDesc {
        dispatchable,
        cpu_handle: cpu_handle.assume_init().0,
        gpu_handle: gpu_handle.assume_init().0,
        count: count.max(1),
    };
    let f: unsafe extern "system" fn(Raw, *const BindingTableDesc, *const Guid, *mut Raw) -> i32 =
        transmute(method(dml, 12));
    let mut out = null_mut();
    created(
        f(dml, &table, &BINDING_ID, &mut out),
        out,
        "CreateBindingTable",
    )
}

unsafe fn bind_buffers(table: Raw, index: usize, bindings: &[BufferBinding]) {
    let descs: Vec<BindingDesc> = bindings
        .iter()
        .map(|binding| BindingDesc {
            kind: 1,
            desc: binding as *const _ as *const c_void,
        })
        .collect();
    let f: unsafe extern "system" fn(Raw, u32, *const BindingDesc) =
        transmute(method(table, index));
    f(table, descs.len() as u32, descs.as_ptr());
}

unsafe fn bind_single(table: Raw, index: usize, binding: Option<&BufferBinding>) {
    let descriptor = binding.map_or(
        BindingDesc {
            kind: 0,
            desc: null(),
        },
        |item| BindingDesc {
            kind: 1,
            desc: item as *const _ as *const c_void,
        },
    );
    let f: unsafe extern "system" fn(Raw, *const BindingDesc) = transmute(method(table, index));
    f(table, &descriptor);
}

unsafe fn bind_initializer(table: Raw, persistent: Option<&BufferBinding>) {
    let output = persistent.map_or(
        BindingDesc {
            kind: 0,
            desc: null(),
        },
        |item| BindingDesc {
            kind: 1,
            desc: item as *const _ as *const c_void,
        },
    );
    let inputs: unsafe extern "system" fn(Raw, u32, *const BindingDesc) =
        transmute(method(table, 8));
    let outputs: unsafe extern "system" fn(Raw, u32, *const BindingDesc) =
        transmute(method(table, 9));
    inputs(table, 0, null());
    outputs(table, 1, &output);
}

unsafe fn record_dispatch(recorder: Raw, list: Raw, dispatchable: Raw, table: Raw) {
    let f: unsafe extern "system" fn(Raw, Raw, Raw, Raw) = transmute(method(recorder, 8));
    f(recorder, list, dispatchable, table);
}

unsafe fn upload(resource: Raw, values: &[u16]) -> Result<(), String> {
    let f: unsafe extern "system" fn(Raw, u32, *const c_void, *mut Raw) -> i32 =
        transmute(method(resource, 8));
    let mut mapped = null_mut();
    status(f(resource, 0, null(), &mut mapped), "Map upload resource")?;
    if mapped.is_null() {
        return Err("Map upload resource returned no data".into());
    }
    core::ptr::copy_nonoverlapping(
        values.as_ptr() as *const u8,
        mapped as *mut u8,
        values.len() * 2,
    );
    let unmap: unsafe extern "system" fn(Raw, u32, *const c_void) = transmute(method(resource, 9));
    unmap(resource, 0, null());
    Ok(())
}

unsafe fn copy(list: Raw, dst: Raw, src: Raw, bytes: u64) {
    let f: unsafe extern "system" fn(Raw, Raw, u64, Raw, u64, u64) = transmute(method(list, 15));
    f(list, dst, 0, src, 0, bytes);
}

unsafe fn transition(list: Raw, resource: Raw, before: u32, after: u32) {
    let barrier = Barrier {
        kind: 0,
        flags: 0,
        data: BarrierData {
            transition: core::mem::ManuallyDrop::new(Transition {
                resource,
                subresource: u32::MAX,
                before,
                after,
            }),
        },
    };
    let f: unsafe extern "system" fn(Raw, u32, *const Barrier) = transmute(method(list, 26));
    f(list, 1, &barrier);
}

unsafe fn uav_barrier(list: Raw, resource: Raw) {
    let barrier = Barrier {
        kind: 2,
        flags: 0,
        data: BarrierData { uav: resource },
    };
    let f: unsafe extern "system" fn(Raw, u32, *const Barrier) = transmute(method(list, 26));
    f(list, 1, &barrier);
}

unsafe fn set_heap(list: Raw, heap: Raw) {
    let f: unsafe extern "system" fn(Raw, u32, *const Raw) = transmute(method(list, 28));
    f(list, 1, &heap);
}

unsafe fn submit(
    npu: bool,
    queue: Raw,
    list: Raw,
    fence: Raw,
    value: u64,
    keep_alive: &[Raw],
    reservations: &[Arc<Reservation>],
) -> Result<(), String> {
    check_pending(npu)?;
    let close: unsafe extern "system" fn(Raw) -> i32 = transmute(method(list, 9));
    status(close(list), "Close command list")?;
    let library_name: Vec<u16> = "DirectML.dll\0".encode_utf16().collect();
    let library = LoadLibraryExW(library_name.as_ptr(), null_mut(), 0x800);
    if library.is_null() {
        return Err("DirectML system library became unavailable".into());
    }
    // Retain the complete submitted resource set. If the device never signals
    // completion, these references remain live instead of freeing resources
    // still in use by the command queue.
    for &object in keep_alive {
        if !object.is_null() {
            let add_ref: unsafe extern "system" fn(Raw) -> u32 = transmute(method(object, 1));
            add_ref(object);
        }
    }
    let execute: unsafe extern "system" fn(Raw, u32, *const Raw) = transmute(method(queue, 10));
    execute(queue, 1, &list);
    let result = (|| {
        let signal: unsafe extern "system" fn(Raw, Raw, u64) -> i32 = transmute(method(queue, 14));
        status(signal(queue, fence, value), "Signal command fence")?;
        let completed: unsafe extern "system" fn(Raw) -> u64 = transmute(method(fence, 8));
        let current = completed(fence);
        if current == u64::MAX {
            return Err("compute device was removed".into());
        }
        if current < value {
            let event = CreateEventW(null_mut(), 0, 0, null());
            if event.is_null() {
                return Err("CreateEventW failed".into());
            }
            let wait: unsafe extern "system" fn(Raw, u64, Raw) -> i32 = transmute(method(fence, 9));
            let result = status(wait(fence, value, event), "SetEventOnCompletion");
            if result.is_ok() && WaitForSingleObject(event, 30_000) != 0 {
                CloseHandle(event as isize);
                return Err("compute command fence timed out or failed".into());
            }
            CloseHandle(event as isize);
            result?;
        }
        if completed(fence) == u64::MAX {
            return Err("compute device was removed".into());
        }
        Ok(())
    })();
    match result {
        Ok(()) => {
            for &object in keep_alive {
                if !object.is_null() {
                    let release: unsafe extern "system" fn(Raw) -> u32 =
                        transmute(method(object, 2));
                    release(object);
                }
            }
            FreeLibrary(library);
            Ok(())
        }
        Err(error) => {
            let record = PendingSubmission {
                npu,
                interfaces: keep_alive
                    .iter()
                    .copied()
                    .filter(|object| !object.is_null())
                    .map(|object| object as usize)
                    .collect(),
                fence: fence as usize,
                value,
                library: library as usize,
                _reservations: reservations.to_vec(),
            };
            pending_submissions()
                .lock()
                .map_err(|_| "compute retirement state failed")?
                .push(record);
            Err(error)
        }
    }
}

unsafe fn readback(resource: Raw, count: usize) -> Result<Vec<f32>, String> {
    let f: unsafe extern "system" fn(Raw, u32, *const c_void, *mut Raw) -> i32 =
        transmute(method(resource, 8));
    let mut mapped = null_mut();
    status(f(resource, 0, null(), &mut mapped), "Map readback resource")?;
    if mapped.is_null() {
        return Err("Map readback resource returned no data".into());
    }
    let lut = half::from_f16_lut();
    let src = core::slice::from_raw_parts(mapped as *const u16, count);
    let mut values = Vec::with_capacity(count);
    for &value in src {
        values.push(lut[usize::from(value)]);
    }
    let unmap: unsafe extern "system" fn(Raw, u32, *const c_void) = transmute(method(resource, 9));
    unmap(resource, 0, null());
    Ok(values)
}

pub(super) fn dispatch(
    npu: bool,
    pixels: &[f32],
    width: usize,
    height: usize,
    scale: usize,
) -> Result<Vec<f32>, String> {
    if scale == 1 {
        return dispatch_inner(npu, pixels, width, height, 1, 1, 1, None);
    }
    if scale != 2 {
        return Err("device bicubic kernel supports scale two only".into());
    }
    let padded_width = width.checked_add(4).ok_or("padded width overflow")?;
    let padded_height = height.checked_add(4).ok_or("padded height overflow")?;
    let count = padded_width
        .checked_mul(padded_height)
        .ok_or("padded tile overflow")?;
    let mut padded = Vec::new();
    padded
        .try_reserve_exact(count)
        .map_err(|_| "padded tile allocation failed")?;
    for y in 0..padded_height {
        let source_y = y.saturating_sub(2).min(height - 1);
        for x in 0..padded_width {
            let source_x = x.saturating_sub(2).min(width - 1);
            padded.push(pixels[source_y * width + source_x]);
        }
    }
    let output = dispatch_inner(npu, &padded, padded_width, padded_height, 1, 4, 2, None)?;
    let stride = padded_width
        .checked_mul(2)
        .ok_or("device output stride overflow")?;
    let out_width = width.checked_mul(2).ok_or("device output width overflow")?;
    let out_height = height
        .checked_mul(2)
        .ok_or("device output height overflow")?;
    let mut cropped = Vec::new();
    cropped
        .try_reserve_exact(
            out_width
                .checked_mul(out_height)
                .ok_or("device output size overflow")?,
        )
        .map_err(|_| "device output allocation failed")?;
    for y in 0..out_height {
        let start = (y + 4)
            .checked_mul(stride)
            .and_then(|n| n.checked_add(4))
            .ok_or("device crop overflow")?;
        cropped.extend_from_slice(
            output
                .get(start..start + out_width)
                .ok_or("device crop out of bounds")?,
        );
    }
    Ok(cropped)
}

pub(super) fn convolve(
    npu: bool,
    pixels: &[f32],
    width: usize,
    height: usize,
    input_channels: usize,
    output_channels: usize,
    weights: &[f32],
) -> Result<Vec<f32>, String> {
    // Reject values the binary16 device path cannot faithfully carry as finite
    // nonzero data. The caller owns the full precision CPU fallback.
    if pixels.iter().chain(weights.iter()).any(|&value| {
        let converted = half::from_f16(half::to_f16(value));
        !converted.is_finite() || (value != 0.0 && converted == 0.0)
    }) {
        return Err("compute values exceed binary16 device precision; use CPU fallback".into());
    }
    dispatch_inner(
        npu,
        pixels,
        width,
        height,
        input_channels,
        output_channels,
        1,
        Some(weights),
    )
}

fn dispatch_inner(
    npu: bool,
    pixels: &[f32],
    width: usize,
    height: usize,
    input_channels: usize,
    output_channels: usize,
    scale: usize,
    weights: Option<&[f32]>,
) -> Result<Vec<f32>, String> {
    let width_u32 = u32::try_from(width).map_err(|_| "tile width exceeds device limits")?;
    let height_u32 = u32::try_from(height).map_err(|_| "tile height exceeds device limits")?;
    let output_count = width
        .checked_mul(height)
        .and_then(|count| {
            count.checked_mul(if weights.is_some() {
                output_channels
            } else {
                scale * scale
            })
        })
        .ok_or("output dimensions overflow")?;
    let in_u32 =
        u32::try_from(input_channels).map_err(|_| "input channels exceed device limits")?;
    let out_u32 =
        u32::try_from(output_channels).map_err(|_| "output channels exceed device limits")?;
    let device_key = super::JOB_DEVICE.with_borrow(|choice| choice.clone()).unwrap_or_default();
    let key = (
        npu,
        device_key,
        width_u32,
        height_u32,
        in_u32,
        out_u32,
        if weights.is_some() { 0 } else { scale as u32 },
    );
    let (cached, _operation_reservation) = {
        let mut cache = graphs().lock().map_err(|_| "compute cache state failed")?;
        cache.clock = cache.clock.wrapping_add(1);
        let now = cache.clock;
        if !cache.entries.contains_key(&key) {
            let projected = if weights.is_some() {
                let input = u64::try_from(pixels.len()).map_err(|_| "input size overflow")?;
                let filter =
                    u64::try_from(weights.unwrap().len()).map_err(|_| "filter size overflow")?;
                let output = u64::try_from(output_count).map_err(|_| "output size overflow")?;
                input
                    .checked_add(filter)
                    .and_then(|v| v.checked_add(output))
                    .and_then(|v| v.checked_mul(2))
                    .ok_or("compute tensor projection overflow")?
            } else {
                projected_graph_bytes(width_u32, height_u32, scale as u32)?
            };
            let reservation = reserve(&mut cache, projected)?;
            let device = adapters::select(npu)?;
            if device.npu != npu {
                return Err("selected compute adapter does not match requested engine".into());
            }
            let graph = prepare(
                &device,
                width_u32,
                height_u32,
                scale as u32,
                in_u32,
                out_u32,
                weights.is_some(),
                reservation,
                &mut cache,
            )?;
            graph.last_used.store(now, Ordering::Relaxed);
            cache.entries.insert(key.clone(), Arc::new(graph));
        }
        let cached = Arc::clone(
            cache
                .entries
                .get(&key)
                .ok_or("compiled graph cache entry vanished")?,
        );
        cached.last_used.store(now, Ordering::Relaxed);
        let properties = unsafe { binding_properties(cached.graph.compiled) };
        let tensor_bytes = cached
            .graph
            .input_bytes
            .saturating_add(cached.graph.filter_bytes)
            .saturating_add(cached.graph.output_bytes);
        let operation_bytes = tensor_bytes
            .saturating_mul(2)
            .saturating_add(properties.temporary_bytes);
        let operation_reservation = Arc::new(reserve(&mut cache, operation_bytes)?);
        (cached, operation_reservation)
    };
    let shared_allowed = unsafe { coherent_memory(cached.d3d.0) };
    let result = match execute(
        &cached,
        pixels,
        output_count,
        shared_allowed,
        &_operation_reservation,
        weights,
    ) {
        Err(_) if shared_allowed && check_pending(cached.npu).is_ok() => execute(
            &cached,
            pixels,
            output_count,
            false,
            &_operation_reservation,
            weights,
        ),
        other => other,
    };
    if result.is_err() {
        if let Ok(mut cache) = graphs().lock() {
            if cache
                .entries
                .get(&key)
                .is_some_and(|entry| Arc::ptr_eq(entry, &cached))
            {
                cache.entries.remove(&key);
            }
        }
    }
    result
}

fn prepare(
    device: &Device,
    width: u32,
    height: u32,
    scale: u32,
    input_channels: u32,
    output_channels: u32,
    learned: bool,
    mut reservation: Reservation,
    cache: &mut GraphCache,
) -> Result<CachedGraph, String> {
    let d3d = create_device(device)?;
    let graph = if learned {
        graph::compile_convolution(d3d.0, width, height, input_channels, output_channels)?
    } else {
        graph::compile(d3d.0, width, height, scale)?
    };
    let exec_props = unsafe { binding_properties(graph.compiled) };
    let cache_bytes = graph
        .input_bytes
        .saturating_add(graph.filter_bytes)
        .saturating_add(graph.output_bytes)
        .saturating_add(exec_props.persistent_bytes)
        .saturating_add(exec_props.temporary_bytes);
    expand_reservation(cache, &mut reservation, cache_bytes)?;
    // SAFETY: Every interface remains live until the initialization fence
    // completes. Persistent storage stays owned by the returned cache entry.
    let (persistent, reservation) = unsafe {
        let initializer = create_initializer(graph.dml_device, graph.compiled)?;
        let init_props = binding_properties(initializer.0);
        let exec_props = binding_properties(graph.compiled);
        expand_reservation(
            cache,
            &mut reservation,
            cache_bytes.saturating_add(init_props.temporary_bytes),
        )?;
        let reservation = Arc::new(reservation);
        let persistent = if exec_props.persistent_bytes > 0 {
            Some(create_buffer(d3d.0, 1, exec_props.persistent_bytes, 8, 4)?)
        } else {
            None
        };
        let init_temp = if init_props.temporary_bytes > 0 {
            Some(create_buffer(d3d.0, 1, init_props.temporary_bytes, 8, 4)?)
        } else {
            None
        };
        let heap = create_descriptor_heap(d3d.0, init_props.count)?;
        let table =
            create_binding_table(graph.dml_device, initializer.0, heap.0, init_props.count)?;
        let temp_binding = init_temp.as_ref().map(|r| BufferBinding {
            buffer: r.0,
            offset: 0,
            bytes: init_props.temporary_bytes,
        });
        let persistent_binding = persistent.as_ref().map(|r| BufferBinding {
            buffer: r.0,
            offset: 0,
            bytes: exec_props.persistent_bytes,
        });
        bind_single(table.0, 10, temp_binding.as_ref());
        bind_initializer(table.0, persistent_binding.as_ref());
        let queue = create_queue(d3d.0)?;
        let allocator = create_allocator(d3d.0)?;
        let list = create_list(d3d.0, allocator.0)?;
        let fence = create_fence(d3d.0)?;
        let recorder = create_recorder(graph.dml_device)?;
        set_heap(list.0, heap.0);
        record_dispatch(recorder.0, list.0, initializer.0, table.0);
        submit(
            device.npu,
            queue.0,
            list.0,
            fence.0,
            1,
            &[
                d3d.0,
                graph.dml_device,
                graph.compiled,
                initializer.0,
                queue.0,
                allocator.0,
                list.0,
                fence.0,
                recorder.0,
                heap.0,
                table.0,
                persistent.as_ref().map_or(null_mut(), |item| item.0),
                init_temp.as_ref().map_or(null_mut(), |item| item.0),
            ],
            &[Arc::clone(&reservation)],
        )?;
        (persistent, reservation)
    };
    Ok(CachedGraph {
        npu: device.npu,
        d3d,
        graph,
        persistent,
        _reservation: reservation,
        last_used: AtomicU64::new(0),
    })
}

fn execute(
    cached: &CachedGraph,
    pixels: &[f32],
    output_count: usize,
    shared_allowed: bool,
    operation_reservation: &Arc<Reservation>,
    weights: Option<&[f32]>,
) -> Result<Vec<f32>, String> {
    let d3d = &cached.d3d;
    let graph = &cached.graph;
    // SAFETY: All raw interfaces below remain owned and live until the final
    // fence completes; each COM slot follows the installed Windows ABI.
    unsafe {
        let queue = create_queue(d3d.0)?;
        let allocator = create_allocator(d3d.0)?;
        let list = create_list(d3d.0, allocator.0)?;
        let fence = create_fence(d3d.0)?;
        let recorder = create_recorder(graph.dml_device)?;
        let exec_props = binding_properties(graph.compiled);
        let shared = if shared_allowed {
            (|| {
                Some((
                    create_shared_buffer(d3d.0, graph.input_bytes).ok()?,
                    create_shared_buffer(d3d.0, graph.filter_bytes).ok()?,
                    create_shared_buffer(d3d.0, graph.output_bytes).ok()?,
                ))
            })()
        } else {
            None
        };
        let use_shared = shared.is_some();
        let (input, filters, output) = match shared {
            Some(buffers) => buffers,
            None => (
                create_buffer(d3d.0, 1, graph.input_bytes, 0x400, 4)?,
                create_buffer(d3d.0, 1, graph.filter_bytes, 0x400, 4)?,
                create_buffer(d3d.0, 1, graph.output_bytes, 8, 4)?,
            ),
        };
        let upload_pixels = if use_shared {
            None
        } else {
            Some(create_buffer(
                d3d.0,
                2,
                graph.input_bytes,
                0x800 | 0x1 | 0x2 | 0x40 | 0x80 | 0x200,
                0,
            )?)
        };
        let upload_filters = if use_shared {
            None
        } else {
            Some(create_buffer(
                d3d.0,
                2,
                graph.filter_bytes,
                0x800 | 0x1 | 0x2 | 0x40 | 0x80 | 0x200,
                0,
            )?)
        };
        let readback_buffer = if use_shared {
            None
        } else {
            Some(create_buffer(d3d.0, 3, graph.output_bytes, 0x400, 0)?)
        };
        let input_values: Vec<u16> = pixels.iter().map(|&value| half::to_f16(value)).collect();
        upload(
            upload_pixels.as_ref().map_or(input.0, |item| item.0),
            &input_values,
        )?;
        let filter_values = weights.map(|values| {
            values
                .iter()
                .map(|&value| half::to_f16(value))
                .collect::<Vec<_>>()
        });
        upload(
            upload_filters.as_ref().map_or(filters.0, |item| item.0),
            filter_values.as_deref().unwrap_or(&graph.filters),
        )?;
        let exec_temp = if exec_props.temporary_bytes > 0 {
            Some(create_buffer(d3d.0, 1, exec_props.temporary_bytes, 8, 4)?)
        } else {
            None
        };
        let exec_heap = create_descriptor_heap(d3d.0, exec_props.count)?;
        let exec_table = create_binding_table(
            graph.dml_device,
            graph.compiled,
            exec_heap.0,
            exec_props.count,
        )?;
        let persistent_binding = cached.persistent.as_ref().map(|r| BufferBinding {
            buffer: r.0,
            offset: 0,
            bytes: exec_props.persistent_bytes,
        });
        if let (Some(upload_pixels), Some(upload_filters)) = (&upload_pixels, &upload_filters) {
            copy(list.0, input.0, upload_pixels.0, graph.input_bytes);
            copy(list.0, filters.0, upload_filters.0, graph.filter_bytes);
            transition(list.0, input.0, 0x400, 8);
            transition(list.0, filters.0, 0x400, 8);
        }
        if let Some(resource) = cached.persistent.as_ref() {
            uav_barrier(list.0, resource.0);
        }
        let exec_temp_binding = exec_temp.as_ref().map(|r| BufferBinding {
            buffer: r.0,
            offset: 0,
            bytes: exec_props.temporary_bytes,
        });
        bind_single(exec_table.0, 10, exec_temp_binding.as_ref());
        bind_single(exec_table.0, 11, persistent_binding.as_ref());
        bind_buffers(
            exec_table.0,
            8,
            &[
                BufferBinding {
                    buffer: input.0,
                    offset: 0,
                    bytes: graph.input_bytes,
                },
                BufferBinding {
                    buffer: filters.0,
                    offset: 0,
                    bytes: graph.filter_bytes,
                },
            ],
        );
        bind_buffers(
            exec_table.0,
            9,
            &[BufferBinding {
                buffer: output.0,
                offset: 0,
                bytes: graph.output_bytes,
            }],
        );
        set_heap(list.0, exec_heap.0);
        record_dispatch(recorder.0, list.0, graph.compiled, exec_table.0);
        uav_barrier(list.0, output.0);
        if let Some(readback_buffer) = &readback_buffer {
            transition(list.0, output.0, 8, 0x800);
            copy(list.0, readback_buffer.0, output.0, graph.output_bytes);
        }
        submit(
            cached.npu,
            queue.0,
            list.0,
            fence.0,
            1,
            &[
                d3d.0,
                graph.dml_device,
                graph.compiled,
                queue.0,
                allocator.0,
                list.0,
                fence.0,
                recorder.0,
                exec_heap.0,
                exec_table.0,
                input.0,
                filters.0,
                output.0,
                upload_pixels.as_ref().map_or(null_mut(), |item| item.0),
                upload_filters.as_ref().map_or(null_mut(), |item| item.0),
                readback_buffer.as_ref().map_or(null_mut(), |item| item.0),
                cached.persistent.as_ref().map_or(null_mut(), |item| item.0),
                exec_temp.as_ref().map_or(null_mut(), |item| item.0),
            ],
            &[
                Arc::clone(&cached._reservation),
                Arc::clone(operation_reservation),
            ],
        )?;
        let result = readback(
            readback_buffer.as_ref().map_or(output.0, |item| item.0),
            output_count,
        )?;
        let removed: unsafe extern "system" fn(Raw) -> i32 = transmute(method(d3d.0, 37));
        status(removed(d3d.0), "compute device status")?;
        if result.iter().any(|value| !value.is_finite()) {
            return Err("device returned non-finite pixels".into());
        }
        Ok(result)
    }
}

struct ModelExecState {
    shared: bool,
    queue: Com,
    allocator: Com,
    list: Com,
    fence: Com,
    recorder: Com,
    exec_heap: Com,
    exec_table: Com,
    input: Com,
    output: Com,
    upload_pixels: Option<Com>,
    readback_buffer: Option<Com>,
    exec_temp: Option<Com>,
    fence_value: u64,
    list_open: bool,
    input_f16: Vec<u16>,
    _op_reservation: Arc<Reservation>,
}

// SAFETY: Access to ModelExecState is serialized behind CachedModelGraph::exec_state Mutex.
unsafe impl Send for ModelExecState {}

struct CachedModelGraph {
    d3d: Com,
    graph: graph::CompiledModelGraph,
    persistent: Option<Com>,
    _reservation: Arc<Reservation>,
    exec_state: Mutex<Option<ModelExecState>>,
    last_used: AtomicU64,
}

unsafe impl Send for CachedModelGraph {}
unsafe impl Sync for CachedModelGraph {}

#[derive(Default)]
struct ModelGraphCache {
    entries: HashMap<(String, u32, u32, [u64; 2]), Arc<CachedModelGraph>>,
    clock: u64,
}

static MODEL_GRAPHS: OnceLock<Mutex<ModelGraphCache>> = OnceLock::new();

fn model_graphs() -> &'static Mutex<ModelGraphCache> {
    MODEL_GRAPHS.get_or_init(|| Mutex::new(ModelGraphCache::default()))
}

unsafe fn bind_model_initializer(
    table: Raw,
    init_inputs: &[BufferBinding],
    persistent: Option<&BufferBinding>,
) {
    let array_binding = BufferArrayBinding {
        binding_count: init_inputs.len() as u32,
        bindings: init_inputs.as_ptr(),
    };
    let input_desc = BindingDesc {
        kind: 2, // DML_BINDING_TYPE_BUFFER_ARRAY
        desc: &array_binding as *const _ as *const c_void,
    };
    let output_desc = persistent.map_or(
        BindingDesc {
            kind: 0,
            desc: null(),
        },
        |item| BindingDesc {
            kind: 1,
            desc: item as *const _ as *const c_void,
        },
    );
    let inputs: unsafe extern "system" fn(Raw, u32, *const BindingDesc) =
        transmute(method(table, 8));
    let outputs: unsafe extern "system" fn(Raw, u32, *const BindingDesc) =
        transmute(method(table, 9));
    inputs(table, 1, &input_desc);
    outputs(table, 1, &output_desc);
}

fn prepare_model(
    device: &Device,
    width: u32,
    height: u32,
    layers: &[super::ModelLayer<'_>],
    mut reservation: Reservation,
    cache: &mut GraphCache,
) -> Result<CachedModelGraph, String> {
    let d3d = create_device(device)?;
    let mut compiled_model = graph::compile_model(d3d.0, width, height, layers)?;
    let exec_props = unsafe { binding_properties(compiled_model.compiled) };
    let weights_bytes = ((compiled_model.weights_blob.len() * 2) as u64).max(4);
    let cache_bytes = compiled_model
        .input_bytes
        .saturating_add(compiled_model.output_bytes)
        .saturating_add(exec_props.persistent_bytes)
        .saturating_add(exec_props.temporary_bytes)
        .saturating_add(weights_bytes);
    expand_reservation(cache, &mut reservation, cache_bytes)?;

    let (persistent, reservation) = unsafe {
        let initializer = create_initializer(compiled_model.dml_device, compiled_model.compiled)?;
        let init_props = binding_properties(initializer.0);
        expand_reservation(
            cache,
            &mut reservation,
            cache_bytes.saturating_add(init_props.temporary_bytes),
        )?;
        let reservation = Arc::new(reservation);

        let persistent = if exec_props.persistent_bytes > 0 {
            Some(create_buffer(d3d.0, 1, exec_props.persistent_bytes, 8, 4)?)
        } else {
            None
        };
        let init_temp = if init_props.temporary_bytes > 0 {
            Some(create_buffer(d3d.0, 1, init_props.temporary_bytes, 8, 4)?)
        } else {
            None
        };
        // Upload the packed static weights blob once into a default GPU buffer
        // so IDMLOperatorInitializer copies & transforms all 34 layers into `persistent`.
        let weights_gpu = create_buffer(d3d.0, 1, weights_bytes, 0x400, 4)?;
        let weights_upload = create_buffer(
            d3d.0,
            2,
            weights_bytes,
            0x800 | 0x1 | 0x2 | 0x40 | 0x80 | 0x200,
            0,
        )?;
        upload(weights_upload.0, &compiled_model.weights_blob)?;

        let mut init_inputs = vec![
            BufferBinding {
                buffer: null_mut(),
                offset: 0,
                bytes: 0,
            };
            compiled_model.total_graph_inputs
        ];
        for slice in &compiled_model.weight_slices {
            init_inputs[slice.graph_input] = BufferBinding {
                buffer: weights_gpu.0,
                offset: slice.offset_bytes,
                bytes: slice.size_bytes,
            };
        }

        let heap = create_descriptor_heap(d3d.0, init_props.count)?;
        let table = create_binding_table(
            compiled_model.dml_device,
            initializer.0,
            heap.0,
            init_props.count,
        )?;
        let temp_binding = init_temp.as_ref().map(|r| BufferBinding {
            buffer: r.0,
            offset: 0,
            bytes: init_props.temporary_bytes,
        });
        let persistent_binding = persistent.as_ref().map(|r| BufferBinding {
            buffer: r.0,
            offset: 0,
            bytes: exec_props.persistent_bytes,
        });
        bind_single(table.0, 10, temp_binding.as_ref());
        bind_model_initializer(table.0, &init_inputs, persistent_binding.as_ref());

        let queue = create_queue(d3d.0)?;
        let allocator = create_allocator(d3d.0)?;
        let list = create_list(d3d.0, allocator.0)?;
        let fence = create_fence(d3d.0)?;
        let recorder = create_recorder(compiled_model.dml_device)?;

        copy(list.0, weights_gpu.0, weights_upload.0, weights_bytes);
        transition(list.0, weights_gpu.0, 0x400, 8);
        set_heap(list.0, heap.0);
        record_dispatch(recorder.0, list.0, initializer.0, table.0);
        submit(
            false,
            queue.0,
            list.0,
            fence.0,
            1,
            &[
                d3d.0,
                compiled_model.dml_device,
                compiled_model.compiled,
                initializer.0,
                queue.0,
                allocator.0,
                list.0,
                fence.0,
                recorder.0,
                heap.0,
                table.0,
                weights_gpu.0,
                weights_upload.0,
                persistent.as_ref().map_or(null_mut(), |item| item.0),
                init_temp.as_ref().map_or(null_mut(), |item| item.0),
            ],
            &[Arc::clone(&reservation)],
        )?;
        // Static weights are now owned inside DirectML's persistent VRAM buffer.
        compiled_model.weights_blob.clear();
        compiled_model.weights_blob.shrink_to_fit();
        (persistent, reservation)
    };

    Ok(CachedModelGraph {
        d3d,
        graph: compiled_model,
        persistent,
        _reservation: reservation,
        exec_state: Mutex::new(None),
        last_used: AtomicU64::new(0),
    })
}

fn create_model_exec_state(
    cached: &CachedModelGraph,
    shared_allowed: bool,
    operation_reservation: &Arc<Reservation>,
) -> Result<ModelExecState, String> {
    let d3d = &cached.d3d;
    let graph = &cached.graph;
    unsafe {
        let queue = create_queue(d3d.0)?;
        let allocator = create_allocator(d3d.0)?;
        let list = create_list(d3d.0, allocator.0)?;
        let fence = create_fence(d3d.0)?;
        let recorder = create_recorder(graph.dml_device)?;
        let exec_props = binding_properties(graph.compiled);

        let shared = if shared_allowed {
            (|| {
                Some((
                    create_shared_buffer(d3d.0, graph.input_bytes).ok()?,
                    create_shared_buffer(d3d.0, graph.output_bytes).ok()?,
                ))
            })()
        } else {
            None
        };
        let use_shared = shared.is_some();
        let (input, output) = match shared {
            Some(pair) => pair,
            None => (
                create_buffer(d3d.0, 1, graph.input_bytes, 0x400, 4)?,
                create_buffer(d3d.0, 1, graph.output_bytes, 8, 4)?,
            ),
        };
        let upload_pixels = if use_shared {
            None
        } else {
            Some(create_buffer(
                d3d.0,
                2,
                graph.input_bytes,
                0x800 | 0x1 | 0x2 | 0x40 | 0x80 | 0x200,
                0,
            )?)
        };
        let readback_buffer = if use_shared {
            None
        } else {
            Some(create_buffer(d3d.0, 3, graph.output_bytes, 0x400, 0)?)
        };
        let exec_temp = if exec_props.temporary_bytes > 0 {
            Some(create_buffer(d3d.0, 1, exec_props.temporary_bytes, 8, 4)?)
        } else {
            None
        };
        let exec_heap = create_descriptor_heap(d3d.0, exec_props.count)?;
        let exec_table = create_binding_table(
            graph.dml_device,
            graph.compiled,
            exec_heap.0,
            exec_props.count,
        )?;

        let input_binding = BufferBinding {
            buffer: input.0,
            offset: 0,
            bytes: graph.input_bytes,
        };
        let mut input_descs = vec![
            BindingDesc {
                kind: 0, // DML_BINDING_TYPE_NONE for OWNED_BY_DML static weight inputs
                desc: null(),
            };
            graph.total_graph_inputs
        ];
        input_descs[0] = BindingDesc {
            kind: 1, // DML_BINDING_TYPE_BUFFER for frame input
            desc: &input_binding as *const _ as *const c_void,
        };
        let bind_inputs_fn: unsafe extern "system" fn(Raw, u32, *const BindingDesc) =
            transmute(method(exec_table.0, 8));
        bind_inputs_fn(exec_table.0, input_descs.len() as u32, input_descs.as_ptr());

        bind_buffers(
            exec_table.0,
            9,
            &[BufferBinding {
                buffer: output.0,
                offset: 0,
                bytes: graph.output_bytes,
            }],
        );
        let temp_binding = exec_temp.as_ref().map(|r| BufferBinding {
            buffer: r.0,
            offset: 0,
            bytes: exec_props.temporary_bytes,
        });
        let persistent_binding = cached.persistent.as_ref().map(|r| BufferBinding {
            buffer: r.0,
            offset: 0,
            bytes: exec_props.persistent_bytes,
        });
        bind_single(exec_table.0, 10, temp_binding.as_ref());
        bind_single(exec_table.0, 11, persistent_binding.as_ref());

        Ok(ModelExecState {
            shared: use_shared,
            queue,
            allocator,
            list,
            fence,
            recorder,
            exec_heap,
            exec_table,
            input,
            output,
            upload_pixels,
            readback_buffer,
            exec_temp,
            fence_value: 0,
            list_open: true,
            input_f16: Vec::new(),
            _op_reservation: Arc::clone(operation_reservation),
        })
    }
}

fn execute_model_cached(
    cached: &CachedModelGraph,
    pixels: &[f32],
    output_count: usize,
    shared_allowed: bool,
    operation_reservation: &Arc<Reservation>,
) -> Result<Vec<f32>, String> {
    let d3d = &cached.d3d;
    let graph = &cached.graph;
    let mut guard = cached
        .exec_state
        .lock()
        .map_err(|_| "DirectML execution state lock poisoned")?;
    if guard.as_ref().is_some_and(|st| st.shared && !shared_allowed) {
        *guard = None;
    }
    if guard.is_none() {
        *guard = Some(create_model_exec_state(
            cached,
            shared_allowed,
            operation_reservation,
        )?);
    }
    let state = guard.as_mut().expect("ModelExecState initialized");
    let exec_result = unsafe {
        if !state.list_open {
            // ID3D12CommandAllocator::Reset (slot 8) + ID3D12GraphicsCommandList::Reset (slot 10).
            let reset_alloc: unsafe extern "system" fn(Raw) -> i32 =
                transmute(method(state.allocator.0, 8));
            status(reset_alloc(state.allocator.0), "Reset command allocator")?;
            let reset_list: unsafe extern "system" fn(Raw, Raw, Raw) -> i32 =
                transmute(method(state.list.0, 10));
            status(
                reset_list(state.list.0, state.allocator.0, null_mut()),
                "Reset command list",
            )?;
            state.list_open = true;
        }
        state.input_f16.clear();
        if state.input_f16.capacity() < pixels.len() {
            state.input_f16.reserve(pixels.len() - state.input_f16.len());
        }
        for &v in pixels {
            state.input_f16.push(super::npu_tiles::half_finite(v)?);
        }
        upload(
            state
                .upload_pixels
                .as_ref()
                .map_or(state.input.0, |item| item.0),
            &state.input_f16,
        )?;
        if let Some(upload_pixels) = &state.upload_pixels {
            copy(state.list.0, state.input.0, upload_pixels.0, graph.input_bytes);
            transition(state.list.0, state.input.0, 0x400, 8);
        }
        set_heap(state.list.0, state.exec_heap.0);
        record_dispatch(
            state.recorder.0,
            state.list.0,
            graph.compiled,
            state.exec_table.0,
        );
        uav_barrier(state.list.0, state.output.0);
        if let Some(readback_buffer) = &state.readback_buffer {
            transition(state.list.0, state.output.0, 8, 0x800);
            copy(
                state.list.0,
                readback_buffer.0,
                state.output.0,
                graph.output_bytes,
            );
            // Restore input to COPY_DEST (0x400) and output to UNORDERED_ACCESS (8)
            // so the next frame starts in the exact initial resource states.
            transition(state.list.0, state.output.0, 0x800, 8);
            transition(state.list.0, state.input.0, 8, 0x400);
        }
        state.fence_value = state.fence_value.saturating_add(1);
        state.list_open = false;
        submit(
            false,
            state.queue.0,
            state.list.0,
            state.fence.0,
            state.fence_value,
            &[
                d3d.0,
                graph.dml_device,
                graph.compiled,
                state.queue.0,
                state.allocator.0,
                state.list.0,
                state.fence.0,
                state.recorder.0,
                state.exec_heap.0,
                state.exec_table.0,
                state.input.0,
                state.output.0,
                state
                    .upload_pixels
                    .as_ref()
                    .map_or(null_mut(), |item| item.0),
                state
                    .readback_buffer
                    .as_ref()
                    .map_or(null_mut(), |item| item.0),
                cached.persistent.as_ref().map_or(null_mut(), |item| item.0),
                state.exec_temp.as_ref().map_or(null_mut(), |item| item.0),
            ],
            &[
                Arc::clone(&cached._reservation),
                Arc::clone(&state._op_reservation),
            ],
        )?;
        let result = readback(
            state
                .readback_buffer
                .as_ref()
                .map_or(state.output.0, |item| item.0),
            output_count,
        )?;
        let removed: unsafe extern "system" fn(Raw) -> i32 = transmute(method(d3d.0, 37));
        status(removed(d3d.0), "compute device status")?;
        if result.iter().any(|value| !value.is_finite()) {
            return Err("DirectML model graph returned non-finite output".into());
        }
        Ok(result)
    };
    if exec_result.is_err() {
        *guard = None;
    }
    exec_result
}

/// Execute an entire 3x3 Conv2d + Bias + PReLU neural SR model as one fused
/// DirectML GPU graph on Windows (NVIDIA RTX 3090/4090/5090, AMD Radeon,
/// Intel Arc/Iris/UHD, Qualcomm Adreno X1-85).
pub(super) fn convolve_model(
    pixels: &[f32],
    width: usize,
    height: usize,
    layers: &[super::ModelLayer<'_>],
    output_channels: usize,
    model_key: [u64; 2],
) -> Result<Vec<f32>, String> {
    let width_u32 = u32::try_from(width).map_err(|_| "tile width exceeds device limits")?;
    let height_u32 = u32::try_from(height).map_err(|_| "tile height exceeds device limits")?;
    let output_count = width
        .checked_mul(height)
        .and_then(|c| c.checked_mul(output_channels))
        .ok_or("DirectML model output overflow")?;
    let device_key = super::JOB_DEVICE
        .with_borrow(|choice| choice.clone())
        .unwrap_or_default();
    let key = (device_key, width_u32, height_u32, model_key);

    let (cached, _operation_reservation) = {
        let mut mcache = model_graphs()
            .lock()
            .map_err(|_| "DirectML model cache lock poisoned")?;
        let mut gcache = graphs()
            .lock()
            .map_err(|_| "DirectML compute cache lock poisoned")?;
        mcache.clock = mcache.clock.wrapping_add(1);
        let now = mcache.clock;
        if !mcache.entries.contains_key(&key) {
            // Keep at most 4 fused model graphs cached so VRAM stays bounded.
            while mcache.entries.len() >= 4 {
                let oldest = mcache
                    .entries
                    .iter()
                    .filter(|(_, item)| Arc::strong_count(item) == 1)
                    .min_by_key(|(_, item)| item.last_used.load(Ordering::Relaxed))
                    .map(|(k, _)| k.clone());
                match oldest {
                    Some(k) => {
                        mcache.entries.remove(&k);
                    }
                    None => break,
                }
            }
            let projected = u64::try_from(pixels.len() + output_count)
                .map_err(|_| "DirectML model projection overflow")?
                .saturating_mul(2);
            let reservation = reserve(&mut gcache, projected)?;
            let device = adapters::select(false)?;
            let prepared = prepare_model(&device, width_u32, height_u32, layers, reservation, &mut gcache)?;
            prepared.last_used.store(now, Ordering::Relaxed);
            mcache.entries.insert(key.clone(), Arc::new(prepared));
        }
        let cached = Arc::clone(
            mcache
                .entries
                .get(&key)
                .ok_or("DirectML cached model graph vanished")?,
        );
        cached.last_used.store(now, Ordering::Relaxed);
        let has_exec = cached
            .exec_state
            .lock()
            .map(|guard| guard.is_some())
            .unwrap_or(false);
        let op_res = if has_exec {
            Arc::new(Reservation(0))
        } else {
            let properties = unsafe { binding_properties(cached.graph.compiled) };
            let op_bytes = cached
                .graph
                .input_bytes
                .saturating_add(cached.graph.output_bytes)
                .saturating_mul(2)
                .saturating_add(properties.temporary_bytes);
            Arc::new(reserve(&mut gcache, op_bytes)?)
        };
        (cached, op_res)
    };

    let shared_allowed = unsafe { coherent_memory(cached.d3d.0) };
    let result = match execute_model_cached(
        &cached,
        pixels,
        output_count,
        shared_allowed,
        &_operation_reservation,
    ) {
        Err(_) if shared_allowed && check_pending(false).is_ok() => execute_model_cached(
            &cached,
            pixels,
            output_count,
            false,
            &_operation_reservation,
        ),
        other => other,
    };
    if result.is_err() {
        if let Ok(mut mcache) = model_graphs().lock() {
            if mcache
                .entries
                .get(&key)
                .is_some_and(|entry| Arc::ptr_eq(entry, &cached))
            {
                mcache.entries.remove(&key);
            }
        }
    }
    result
}

unsafe fn upload_f32(resource: Raw, values: &[f32]) -> Result<(), String> {
    let f: unsafe extern "system" fn(Raw, u32, *const c_void, *mut Raw) -> i32 =
        transmute(method(resource, 8));
    let mut mapped = null_mut();
    status(f(resource, 0, null(), &mut mapped), "Map f32 upload resource")?;
    if mapped.is_null() {
        return Err("Map f32 upload resource returned no data".into());
    }
    core::ptr::copy_nonoverlapping(values.as_ptr(), mapped as *mut f32, values.len());
    let unmap: unsafe extern "system" fn(Raw, u32, *const c_void) =
        transmute(method(resource, 9));
    unmap(resource, 0, null());
    Ok(())
}

unsafe fn readback_f32(resource: Raw, count: usize) -> Result<Vec<f32>, String> {
    let f: unsafe extern "system" fn(Raw, u32, *const c_void, *mut Raw) -> i32 =
        transmute(method(resource, 8));
    let mut mapped = null_mut();
    status(f(resource, 0, null(), &mut mapped), "Map f32 readback resource")?;
    if mapped.is_null() {
        return Err("Map f32 readback resource returned no data".into());
    }
    let slice = core::slice::from_raw_parts(mapped as *const f32, count);
    let out = slice.to_vec();
    let unmap: unsafe extern "system" fn(Raw, u32, *const c_void) =
        transmute(method(resource, 9));
    unmap(resource, 0, null());
    Ok(out)
}

struct CachedBlendGraph {
    d3d: Com,
    graph: graph::CompiledBlendGraph,
    persistent: Option<Com>,
    _reservation: Arc<Reservation>,
    device_id: String,
    last_used: AtomicU64,
}

unsafe impl Send for CachedBlendGraph {}
unsafe impl Sync for CachedBlendGraph {}

#[derive(Default)]
struct BlendGraphCache {
    entries: HashMap<(String, u32), Arc<CachedBlendGraph>>,
    clock: u64,
}

static BLEND_GRAPHS: OnceLock<Mutex<BlendGraphCache>> = OnceLock::new();

fn blend_graphs() -> &'static Mutex<BlendGraphCache> {
    BLEND_GRAPHS.get_or_init(|| Mutex::new(BlendGraphCache::default()))
}

fn prepare_blend(
    device: &Device,
    pixels: u32,
    device_id: String,
    mut reservation: Reservation,
    cache: &mut GraphCache,
) -> Result<CachedBlendGraph, String> {
    unsafe {
        let d3d = create_device(device)?;
        let graph = graph::compile_blend(d3d.0, pixels)?;
        let queue = create_queue(d3d.0)?;
        let allocator = create_allocator(d3d.0)?;
        let list = create_list(d3d.0, allocator.0)?;
        let fence = create_fence(d3d.0)?;
        let initializer = create_initializer(graph.dml_device, graph.compiled)?;
        let recorder = create_recorder(graph.dml_device)?;
        let init_props = binding_properties(initializer.0);
        let exec_props = binding_properties(graph.compiled);
        let needed = graph
            .rgba_bytes
            .saturating_mul(3)
            .saturating_add(graph.weight_bytes)
            .saturating_add(exec_props.persistent_bytes)
            .saturating_add(init_props.temporary_bytes);
        expand_reservation(cache, &mut reservation, needed)?;
        let persistent = if exec_props.persistent_bytes > 0 {
            Some(create_buffer(d3d.0, 1, exec_props.persistent_bytes, 8, 4)?)
        } else {
            None
        };
        let init_temp = if init_props.temporary_bytes > 0 {
            Some(create_buffer(d3d.0, 1, init_props.temporary_bytes, 8, 4)?)
        } else {
            None
        };
        let init_heap = create_descriptor_heap(d3d.0, init_props.count)?;
        let init_table = create_binding_table(
            graph.dml_device,
            initializer.0,
            init_heap.0,
            init_props.count,
        )?;
        let init_temp_binding = init_temp.as_ref().map(|r| BufferBinding {
            buffer: r.0,
            offset: 0,
            bytes: init_props.temporary_bytes,
        });
        let persistent_binding = persistent.as_ref().map(|r| BufferBinding {
            buffer: r.0,
            offset: 0,
            bytes: exec_props.persistent_bytes,
        });
        bind_single(init_table.0, 10, init_temp_binding.as_ref());
        bind_initializer(init_table.0, persistent_binding.as_ref());
        set_heap(list.0, init_heap.0);
        record_dispatch(recorder.0, list.0, initializer.0, init_table.0);
        if let Some(resource) = persistent.as_ref() {
            uav_barrier(list.0, resource.0);
        }
        let reservation = Arc::new(reservation);
        submit(
            false,
            queue.0,
            list.0,
            fence.0,
            1,
            &[
                d3d.0,
                graph.dml_device,
                graph.compiled,
                queue.0,
                allocator.0,
                list.0,
                fence.0,
                initializer.0,
                recorder.0,
                init_heap.0,
                init_table.0,
                persistent.as_ref().map_or(null_mut(), |item| item.0),
                init_temp.as_ref().map_or(null_mut(), |item| item.0),
            ],
            &[Arc::clone(&reservation)],
        )?;
        Ok(CachedBlendGraph {
            d3d,
            graph,
            persistent,
            _reservation: reservation,
            device_id,
            last_used: AtomicU64::new(0),
        })
    }
}

fn execute_blend_once(
    cached: &CachedBlendGraph,
    a_f32: &[f32],
    b_f32: &[f32],
    weights: &[f32],
    shared_allowed: bool,
    operation_reservation: &Arc<Reservation>,
) -> Result<Vec<f32>, String> {
    let d3d = &cached.d3d;
    let graph = &cached.graph;
    unsafe {
        let queue = create_queue(d3d.0)?;
        let allocator = create_allocator(d3d.0)?;
        let list = create_list(d3d.0, allocator.0)?;
        let fence = create_fence(d3d.0)?;
        let recorder = create_recorder(graph.dml_device)?;
        let exec_props = binding_properties(graph.compiled);
        let shared = if shared_allowed {
            (|| {
                Some((
                    create_shared_buffer(d3d.0, graph.rgba_bytes).ok()?,
                    create_shared_buffer(d3d.0, graph.rgba_bytes).ok()?,
                    create_shared_buffer(d3d.0, graph.weight_bytes).ok()?,
                    create_shared_buffer(d3d.0, graph.rgba_bytes).ok()?,
                ))
            })()
        } else {
            None
        };
        let use_shared = shared.is_some();
        let (buf_a, buf_b, buf_w, buf_out) = match shared {
            Some(bufs) => bufs,
            None => (
                create_buffer(d3d.0, 1, graph.rgba_bytes, 0x400, 4)?,
                create_buffer(d3d.0, 1, graph.rgba_bytes, 0x400, 4)?,
                create_buffer(d3d.0, 1, graph.weight_bytes, 0x400, 4)?,
                create_buffer(d3d.0, 1, graph.rgba_bytes, 8, 4)?,
            ),
        };
        let (up_a, up_b, up_w, rb_out) = if use_shared {
            (None, None, None, None)
        } else {
            (
                Some(create_buffer(d3d.0, 2, graph.rgba_bytes, 0x800 | 0x1 | 0x2 | 0x40 | 0x80 | 0x200, 0)?),
                Some(create_buffer(d3d.0, 2, graph.rgba_bytes, 0x800 | 0x1 | 0x2 | 0x40 | 0x80 | 0x200, 0)?),
                Some(create_buffer(d3d.0, 2, graph.weight_bytes, 0x800 | 0x1 | 0x2 | 0x40 | 0x80 | 0x200, 0)?),
                Some(create_buffer(d3d.0, 3, graph.rgba_bytes, 0x400, 0)?),
            )
        };
        upload_f32(up_a.as_ref().map_or(buf_a.0, |item| item.0), a_f32)?;
        upload_f32(up_b.as_ref().map_or(buf_b.0, |item| item.0), b_f32)?;
        upload_f32(up_w.as_ref().map_or(buf_w.0, |item| item.0), weights)?;
        let exec_temp = if exec_props.temporary_bytes > 0 {
            Some(create_buffer(d3d.0, 1, exec_props.temporary_bytes, 8, 4)?)
        } else {
            None
        };
        let exec_heap = create_descriptor_heap(d3d.0, exec_props.count)?;
        let exec_table = create_binding_table(
            graph.dml_device,
            graph.compiled,
            exec_heap.0,
            exec_props.count,
        )?;
        let persistent_binding = cached.persistent.as_ref().map(|r| BufferBinding {
            buffer: r.0,
            offset: 0,
            bytes: exec_props.persistent_bytes,
        });
        if let (Some(ua), Some(ub), Some(uw)) = (&up_a, &up_b, &up_w) {
            copy(list.0, buf_a.0, ua.0, graph.rgba_bytes);
            copy(list.0, buf_b.0, ub.0, graph.rgba_bytes);
            copy(list.0, buf_w.0, uw.0, graph.weight_bytes);
            transition(list.0, buf_a.0, 0x400, 8);
            transition(list.0, buf_b.0, 0x400, 8);
            transition(list.0, buf_w.0, 0x400, 8);
        }
        if let Some(resource) = cached.persistent.as_ref() {
            uav_barrier(list.0, resource.0);
        }
        let exec_temp_binding = exec_temp.as_ref().map(|r| BufferBinding {
            buffer: r.0,
            offset: 0,
            bytes: exec_props.temporary_bytes,
        });
        bind_single(exec_table.0, 10, exec_temp_binding.as_ref());
        bind_single(exec_table.0, 11, persistent_binding.as_ref());
        bind_buffers(
            exec_table.0,
            8,
            &[
                BufferBinding { buffer: buf_a.0, offset: 0, bytes: graph.rgba_bytes },
                BufferBinding { buffer: buf_b.0, offset: 0, bytes: graph.rgba_bytes },
                BufferBinding { buffer: buf_w.0, offset: 0, bytes: graph.weight_bytes },
            ],
        );
        bind_buffers(
            exec_table.0,
            9,
            &[BufferBinding { buffer: buf_out.0, offset: 0, bytes: graph.rgba_bytes }],
        );
        set_heap(list.0, exec_heap.0);
        record_dispatch(recorder.0, list.0, graph.compiled, exec_table.0);
        uav_barrier(list.0, buf_out.0);
        if let Some(rb) = &rb_out {
            transition(list.0, buf_out.0, 8, 0x800);
            copy(list.0, rb.0, buf_out.0, graph.rgba_bytes);
        }
        submit(
            false,
            queue.0,
            list.0,
            fence.0,
            1,
            &[
                d3d.0,
                graph.dml_device,
                graph.compiled,
                queue.0,
                allocator.0,
                list.0,
                fence.0,
                recorder.0,
                exec_heap.0,
                exec_table.0,
                buf_a.0,
                buf_b.0,
                buf_w.0,
                buf_out.0,
                up_a.as_ref().map_or(null_mut(), |item| item.0),
                up_b.as_ref().map_or(null_mut(), |item| item.0),
                up_w.as_ref().map_or(null_mut(), |item| item.0),
                rb_out.as_ref().map_or(null_mut(), |item| item.0),
                cached.persistent.as_ref().map_or(null_mut(), |item| item.0),
                exec_temp.as_ref().map_or(null_mut(), |item| item.0),
            ],
            &[
                Arc::clone(&cached._reservation),
                Arc::clone(operation_reservation),
            ],
        )?;
        let out = readback_f32(rb_out.as_ref().map_or(buf_out.0, |item| item.0), a_f32.len())?;
        let removed: unsafe extern "system" fn(Raw) -> i32 = transmute(method(d3d.0, 37));
        status(removed(d3d.0), "compute device status")?;
        if out.iter().any(|v| !v.is_finite()) {
            return Err("GPU compute blend returned non-finite samples".into());
        }
        Ok(out)
    }
}

/// Blend two 16-bit RGBA images on a GPU compute device at full float32 precision:
/// `out[i] = round(clamp(a[i] + (b[i] - a[i]) * weights[i / 4], 0, 65535))`.
/// Returns `(blended_rgba16, device_id)`.
pub(super) fn blend_rgba16(
    a: &[u16],
    b: &[u16],
    weights: &[f32],
) -> Result<(Vec<u16>, String), String> {
    if a.len() != b.len() || a.is_empty() || a.len() % 4 != 0 || weights.len() != a.len() / 4 {
        return Err("GPU compute blend buffer lengths do not match".into());
    }
    let pixels = u32::try_from(weights.len()).map_err(|_| "blend pixel count overflow")?;
    let device_key = super::JOB_DEVICE
        .with_borrow(|choice| choice.clone())
        .unwrap_or_default();
    let key = (device_key.clone(), pixels);
    let (cached, op_res) = {
        let mut bcache = blend_graphs()
            .lock()
            .map_err(|_| "GPU compute blend cache lock poisoned")?;
        let mut gcache = graphs()
            .lock()
            .map_err(|_| "GPU compute cache lock poisoned")?;
        bcache.clock = bcache.clock.wrapping_add(1);
        let now = bcache.clock;
        if !bcache.entries.contains_key(&key) {
            while bcache.entries.len() >= 8 {
                let oldest = bcache
                    .entries
                    .iter()
                    .filter(|(_, item)| Arc::strong_count(item) == 1)
                    .min_by_key(|(_, item)| item.last_used.load(Ordering::Relaxed))
                    .map(|(k, _)| k.clone());
                match oldest {
                    Some(k) => {
                        bcache.entries.remove(&k);
                    }
                    None => break,
                }
            }
            let projected = u64::from(pixels)
                .checked_mul(4 * 4 * 3 + 4)
                .ok_or("GPU compute blend projection overflow")?;
            let reservation = reserve(&mut gcache, projected)?;
            let device = adapters::select(false)?;
            let reported_id = if !device_key.is_empty() {
                device_key.clone()
            } else {
                adapters::probe_gpu()
                    .devices
                    .into_iter()
                    .find(|d| d.backend == "gpu")
                    .map(|d| format!("gpu:{}", d.id))
                    .unwrap_or_else(|| "gpu:0".to_string())
            };
            let prepared = prepare_blend(&device, pixels, reported_id, reservation, &mut gcache)?;
            prepared.last_used.store(now, Ordering::Relaxed);
            bcache.entries.insert(key.clone(), Arc::new(prepared));
        }
        let cached = Arc::clone(
            bcache
                .entries
                .get(&key)
                .ok_or("GPU compute cached blend graph vanished")?,
        );
        cached.last_used.store(now, Ordering::Relaxed);
        let props = unsafe { binding_properties(cached.graph.compiled) };
        let op_bytes = cached
            .graph
            .rgba_bytes
            .saturating_mul(6)
            .saturating_add(cached.graph.weight_bytes.saturating_mul(2))
            .saturating_add(props.temporary_bytes);
        let op_res = Arc::new(reserve(&mut gcache, op_bytes)?);
        (cached, op_res)
    };
    let a_f32: Vec<f32> = a.iter().map(|&v| f32::from(v)).collect();
    let b_f32: Vec<f32> = b.iter().map(|&v| f32::from(v)).collect();
    let shared_allowed = unsafe { coherent_memory(cached.d3d.0) };
    let res = match execute_blend_once(&cached, &a_f32, &b_f32, weights, shared_allowed, &op_res) {
        Err(_) if shared_allowed && check_pending(false).is_ok() => {
            execute_blend_once(&cached, &a_f32, &b_f32, weights, false, &op_res)
        }
        other => other,
    };
    let out_f32 = match res {
        Ok(v) => v,
        Err(err) => {
            if let Ok(mut bcache) = blend_graphs().lock() {
                if bcache
                    .entries
                    .get(&key)
                    .is_some_and(|entry| Arc::ptr_eq(entry, &cached))
                {
                    bcache.entries.remove(&key);
                }
            }
            return Err(err);
        }
    };
    let out_u16: Vec<u16> = out_f32
        .into_iter()
        .map(|v| v.round().clamp(0.0, 65535.0) as u16)
        .collect();
    Ok((out_u16, cached.device_id.clone()))
}
