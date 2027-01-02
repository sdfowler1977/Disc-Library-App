//! Job-local scheduling for file conversion and file-backed audio operations.
//! The shared budget is authoritative. Quality, codec configuration, frame
//! boundaries and accelerator eligibility stay with the existing engines.

use crate::disc::R;
use crate::media_pipeline::compute::ConversionSchedule;
use crate::memory_budget::{self, BudgetConfig, BudgetPolicy, ResourceMode, UNBOUNDED_CEILING};
use serde_json::{json, Value};
use std::io::{Read, Write};
use std::path::Path;
use std::sync::Mutex;

// Active work cannot be evicted like a cached module. Reserve concurrent
// working sets together and release on every return, including cancellation.
static IN_FLIGHT: Mutex<u64> = Mutex::new(0);
const WORKSPACE: u64 = 512 << 10;

/// Default Standard-mode streaming I/O chunk size (64 KiB): exact multiple of
/// the 64-byte SHA-256 block size (FIPS 180-4) and 4 KiB page size. Overridable
/// at runtime via `compute.io_chunk_bytes`.
pub const STANDARD_IO_CHUNK_BYTES: usize = 64 << 10;

/// Default Performance-mode streaming I/O chunk size (1 MiB), matching
/// `memory_budget::BudgetPolicy::runtime_limits` (`delivery_chunk_bytes(&policy, 1 << 20)`).
/// Overridable at runtime via `compute.io_chunk_bytes` and lifted in YOLO mode.
pub const PERFORMANCE_IO_CHUNK_BYTES: usize = 1 << 20;

#[derive(Clone, Copy, Debug)]
pub struct Profile {
    pub mode: ResourceMode,
    pub ceiling: u64,
    pub headroom: u64,
    pub workers: usize,
    pub io_bytes: usize,
    pub device_start: usize,
}

impl Profile {
    fn plan(policy: BudgetPolicy, resident: u64, cores: usize) -> Self {
        Self::plan_with_overrides(
            policy,
            resident,
            cores,
            memory_budget::shared_parallel_encodes(),
            memory_budget::shared_io_chunk_bytes(),
        )
    }

    fn plan_with_overrides(
        policy: BudgetPolicy,
        resident: u64,
        cores: usize,
        parallel_encodes: Option<usize>,
        io_chunk_bytes: Option<usize>,
    ) -> Self {
        let mode = policy.mode;
        let cores = cores.max(1);
        let ceiling = policy.system_ceiling();
        let available = policy.capacity.system_available;
        let headroom = if mode.is_yolo() {
            UNBOUNDED_CEILING
        } else {
            let free = if policy.capacity.system_total == 0 {
                UNBOUNDED_CEILING
            } else {
                available.saturating_sub(policy.effective_reserve())
            };
            ceiling.saturating_sub(resident).min(free)
        };
        let auto_standard_workers = cores
            .div_ceil(4)
            .max(if cores > 1 { 2 } else { 1 })
            .min(memory_budget::auto_parallel_encodes(
                ResourceMode::Standard,
                cores,
            ));
        let auto_performance_workers = (cores - cores / 4).max(1);
        let default_io = memory_budget::delivery_chunk_bytes(&policy, PERFORMANCE_IO_CHUNK_BYTES);
        let (workers, io_bytes) = match mode {
            ResourceMode::Standard => (
                parallel_encodes.unwrap_or(auto_standard_workers).max(1),
                io_chunk_bytes.unwrap_or(STANDARD_IO_CHUNK_BYTES).max(1),
            ),
            ResourceMode::Performance => (
                parallel_encodes.unwrap_or(auto_performance_workers).max(1),
                io_chunk_bytes.unwrap_or(default_io).max(1),
            ),
            ResourceMode::Yolo => (
                parallel_encodes.map_or(cores, |n| n.max(cores)).max(1),
                io_chunk_bytes
                    .map_or(default_io, |n| n.max(default_io))
                    .max(1),
            ),
        };
        Self {
            mode,
            ceiling,
            headroom,
            workers,
            io_bytes,
            device_start: 0,
        }
    }

    pub fn current(config: BudgetConfig) -> Self {
        let ledger = memory_budget::shared_ledger()
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let resident = if ledger.capacity().unified {
            ledger.resident_total()
        } else {
            ledger.resident_system()
        };
        drop(ledger);
        Self::plan(
            config.to_policy(memory_budget::measure()),
            resident,
            memory_budget::host_cpu_cores(),
        )
    }

    pub fn description(&self) -> Value {
        json!({
            "mode": self.mode.key(),
            "ceiling_bytes": (self.ceiling != UNBOUNDED_CEILING).then_some(self.ceiling),
            "headroom_bytes": (self.headroom != UNBOUNDED_CEILING).then_some(self.headroom),
            "worker_slots": self.workers,
            "io_chunk_bytes": self.io_bytes,
            "software_caps_lifted": self.mode.is_yolo(),
        })
    }

    // Reserve only the useful window, never the whole ceiling. The fixed
    // input/output residency is separate from per-worker codec scratch and
    // the read/write buffers. Under pressure trim concurrency before refusing.
    pub fn admit(mut self, fixed: u64, tasks: usize, bytes: u64) -> R<Job> {
        let mut busy = IN_FLIGHT.lock().unwrap_or_else(|e| e.into_inner());
        let total_headroom = self.headroom;
        if !self.mode.is_yolo() {
            self.headroom = self.headroom.saturating_sub(*busy);
        }
        let remaining = self.headroom.saturating_sub(fixed);
        let transfer = if self.mode.is_yolo() {
            self.io_bytes as u64
        } else {
            bytes.max(1).min(self.io_bytes as u64)
        };
        self.io_bytes = transfer.min((remaining.saturating_sub(WORKSPACE) / 2).max(1)) as usize;
        let streams = self.io_bytes as u64 * 2;
        let slots = remaining.saturating_sub(streams) / WORKSPACE;
        self.workers = self
            .workers
            .min(tasks.max(1))
            .min(usize::try_from(slots).unwrap_or(usize::MAX))
            .max(1);
        let reserved = fixed
            .saturating_add(streams)
            .saturating_add(WORKSPACE * self.workers as u64);
        if reserved > self.headroom {
            return Err(format!(
                "{} conversion needs {reserved} bytes with {} bytes of memory budget headroom",
                self.mode.label(),
                self.headroom
            ));
        }
        *busy = busy
            .checked_add(reserved)
            .ok_or("Conversion working set overflow")?;
        let mut schedule = ConversionSchedule::new(self.workers, self.io_bytes);
        schedule.memory_bytes = self.headroom;
        schedule.device_start = self.device_start;
        schedule.device_slots = match self.mode {
            ResourceMode::Standard => 1,
            ResourceMode::Performance => self.workers,
            ResourceMode::Yolo => usize::MAX,
        };
        Ok(Job {
            schedule,
            total_headroom,
            reserved: std::cell::Cell::new(reserved),
            scratch: reserved - fixed,
            profile: self,
        })
    }
}

pub struct Job {
    total_headroom: u64,
    pub profile: Profile,
    pub schedule: ConversionSchedule,
    reserved: std::cell::Cell<u64>,
    scratch: u64,
}

impl Job {
    /// Container metadata reveals the decoded footprint only after probing.
    pub fn ensure(&self, fixed: u64) -> R<()> {
        let required = self
            .scratch
            .checked_add(fixed)
            .ok_or("Conversion size overflow")?;
        let extra = required.saturating_sub(self.reserved.get());
        if extra == 0 {
            return Ok(());
        }
        let mut busy = IN_FLIGHT.lock().unwrap_or_else(|e| e.into_inner());
        if !self.profile.mode.is_yolo()
            && (required > self.profile.headroom
                || busy.saturating_add(extra) > self.total_headroom)
        {
            return Err(format!(
                "{} conversion needs {required} bytes, exceeding memory budget headroom",
                self.profile.mode.label()
            ));
        }
        *busy = busy
            .checked_add(extra)
            .ok_or("Conversion working set overflow")?;
        self.reserved.set(required);
        Ok(())
    }

    pub fn receipt(&self) -> Value {
        let mut value = self.profile.description();
        value["reserved_bytes"] = json!(self.reserved.get());
        value["workers_used"] = json!(self.schedule.observed_workers());
        value["largest_transfer_bytes"] = json!(self.schedule.observed_transfer());
        value
    }
}

impl Drop for Job {
    fn drop(&mut self) {
        let mut busy = IN_FLIGHT.lock().unwrap_or_else(|e| e.into_inner());
        *busy -= self.reserved.get();
    }
}

/// STREAMINFO contains the number of frames per channel. A compressed
/// soundtrack can be far smaller than even one of its decoded planes.
pub fn flac_pcm_bytes(header: &[u8]) -> u64 {
    if header.len() < 42 || !header.starts_with(b"fLaC") || header[4] & 127 != 0 {
        return 0;
    }
    let frames = u64::from_be_bytes(header[18..26].try_into().unwrap()) & 0xf_ffff_ffff;
    frames * u64::from(((header[20] >> 1) & 7) + 1) * 4
}

/// Size the whole-program mastering path before the decoder allocates its
/// track. Invalid sources still go through the operation's own validation.
pub fn audio_footprint(path: &Path) -> (u64, u64) {
    if path
        .components()
        .any(|part| part == std::path::Component::ParentDir)
    {
        return (0, 0);
    }
    let Ok(meta) = path.metadata() else {
        return (0, 0);
    };
    if !meta.is_file() {
        return (0, 0);
    }
    let mut header = [0; 42];
    let pcm = if std::fs::File::open(path)
        .and_then(|mut f| f.read_exact(&mut header))
        .is_ok()
    {
        flac_pcm_bytes(&header)
    } else {
        0
    };
    (
        meta.len(),
        meta.len().saturating_mul(4).max(pcm.saturating_mul(8)),
    )
}

pub fn read(path: &Path) -> R<Vec<u8>> {
    let mut file = std::fs::File::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let len = usize::try_from(file.metadata().map_err(|e| e.to_string())?.len())
        .map_err(|_| "Input exceeds the address space")?;
    let schedule = ConversionSchedule::current();
    if schedule
        .as_ref()
        .is_some_and(|s| len as u64 > s.memory_bytes)
    {
        return Err("Input exceeds conversion memory budget".into());
    }
    let mut out = Vec::new();
    out.try_reserve_exact(len)
        .map_err(|e| format!("Input buffer: {e}"))?;
    out.resize(len, 0);
    for block in out.chunks_mut(schedule.as_ref().map_or(64 << 10, |s| s.io_bytes)) {
        file.read_exact(block)
            .map_err(|e| format!("{}: {e}", path.display()))?;
        if let Some(s) = &schedule {
            s.record_transfer(block.len());
        }
    }
    Ok(out)
}

pub fn write(writer: &mut impl Write, bytes: &[u8]) -> R<()> {
    let schedule = ConversionSchedule::current();
    for block in bytes.chunks(schedule.as_ref().map_or(64 << 10, |s| s.io_bytes)) {
        writer.write_all(block).map_err(|e| e.to_string())?;
        if let Some(s) = &schedule {
            s.record_transfer(block.len());
        }
    }
    Ok(())
}

