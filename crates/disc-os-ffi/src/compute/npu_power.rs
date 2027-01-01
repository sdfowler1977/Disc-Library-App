//! HTP power vote through the device performance infrastructure C ABI.

use std::ffi::c_void;
use std::ptr;

type Create = unsafe extern "C" fn(u32, u32, *mut u32) -> u64;
type Destroy = unsafe extern "C" fn(u32) -> u64;
type Set = unsafe extern "C" fn(u32, *const *const Config) -> u64;

// QnnHtpPerfInfrastructure_PowerConfig_t contains an enum followed by a
// 16-word union. The DCVS_V3 member occupies all 16 words.
#[repr(C)]
struct Config {
    option: u32,
    dcvs: [u32; 16],
}

// QnnHtpDevice_Infrastructure_t starts with infraType, followed by an
// aligned union containing QnnHtpDevice_PerfInfrastructure_t. Its first
// four entries are create, destroy, set power, and set memory.
#[repr(C)]
struct Infrastructure {
    kind: u32,
    create: Option<Create>,
    destroy: Option<Destroy>,
    set: Option<Set>,
    _set_memory: *const c_void,
}

const _: () = assert!(std::mem::size_of::<Config>() == 68);
const _: () = assert!(std::mem::offset_of!(Infrastructure, create) == 8);

/// A live vote. Drop this before freeing the device and backend that own the
/// infrastructure function pointers.
pub(super) struct Power {
    destroy: Destroy,
    id: u32,
}

impl Drop for Power {
    fn drop(&mut self) {
        // Callers hold `NpuSessionLock` and `StdoutSilence` on the session
        // owner thread for normal teardown; avoiding nested `StdoutSilence`
        // acquisition here prevents a worker-thread deadlock against the
        // owner's `StdoutLock` and prevents a detached shutdown worker from
        // blocking on stdout restoration.
        // SAFETY: `id` was created by this infrastructure, which the caller
        // keeps alive until after this guard is dropped.
        unsafe { (self.destroy)(self.id) };
    }
}

/// Request maximum HTP core and bus corners for the lifetime of the guard.
///
/// # Safety
/// `get` must be a live HTP QnnDevice_getInfrastructure function with the
/// QNN C ABI. The device, backend, and loaded library must outlive `Power`,
/// and the session owner must already hold `NpuSessionLock` and
/// `StdoutSilence`.
pub(super) unsafe fn burst(
    get: unsafe extern "C" fn(*mut *mut c_void) -> u64,
) -> Result<Power, String> {
    let mut raw = ptr::null_mut();
    // SAFETY: `raw` is writable and `get` satisfies the caller contract.
    let status = unsafe { get(&mut raw) };
    if status != 0 {
        return Err(format!("deviceGetInfrastructure failed: {status:#x}"));
    }
    if raw.is_null() {
        return Err("deviceGetInfrastructure returned a null infrastructure pointer".into());
    }
    // SAFETY: the successful HTP query returned an infrastructure pointer.
    let infra = unsafe { &*(raw.cast::<Infrastructure>()) };
    // QNN_HTP_DEVICE_INFRASTRUCTURE_TYPE_PERF is zero.
    if infra.kind != 0 {
        return Err(format!("deviceGetInfrastructure returned infrastructure type {} instead of performance infrastructure", infra.kind));
    }
    let create = infra
        .create
        .ok_or("createPowerConfigId function is unavailable")?;
    let destroy = infra
        .destroy
        .ok_or("destroyPowerConfigId function is unavailable")?;
    let set = infra.set.ok_or("setPowerConfig function is unavailable")?;
    let mut id = 0;
    // Device and core zero select the default HTP core.
    let status = unsafe { create(0, 0, &mut id) };
    if status != 0 {
        return Err(format!("createPowerConfigId failed: {status:#x}"));
    }
    let power = Power { destroy, id };
    // QNN_HTP_PERF_INFRASTRUCTURE_POWER_CONFIGOPTION_DCVS_V3 = 1.
    // Field positions follow QnnHtpPerfInfrastructure_DcvsV3_t.
    let mut config = Config {
        option: 1,
        dcvs: [0; 16],
    };
    config.dcvs[0] = id;
    config.dcvs[1] = 1; // setDcvsEnable
    config.dcvs[2] = 0; // dcvsEnable: fixed maximum vote
    config.dcvs[3] = 0x10; // PERFORMANCE_MODE
    config.dcvs[4] = 1; // setSleepLatency
    config.dcvs[5] = 40; // microseconds
    config.dcvs[6] = 1; // setSleepDisable
    config.dcvs[7] = 1; // sleepDisable
    config.dcvs[8] = 1; // setBusParams
    config.dcvs[9..12].fill(0xa0); // maximum bus corners
    config.dcvs[12] = 1; // setCoreParams
    config.dcvs[13..16].fill(0xa0); // maximum core corners
    let configs = [&config as *const Config, ptr::null()];
    // SAFETY: both the config and null-terminated pointer array live through
    // this synchronous C call, and `id` is a live context.
    let status = unsafe { set(id, configs.as_ptr()) };
    if status != 0 {
        // `power` drops here, removing the context even on failure.
        return Err(format!("setPowerConfig failed: {status:#x}"));
    }
    Ok(power)
}
