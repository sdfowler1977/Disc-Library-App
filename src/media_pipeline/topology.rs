use super::compute::ComputeTopology;
use super::types::MemoryPolicy;

/// The active media-pipeline memory policy matching the effective resource mode.
pub fn active_memory_policy() -> MemoryPolicy {
    memory_policy(crate::memory_budget::effective_config().mode)
}

fn memory_policy(mode: crate::memory_budget::ResourceMode) -> MemoryPolicy {
    match mode {
        crate::memory_budget::ResourceMode::Standard => MemoryPolicy::Standard,
        crate::memory_budget::ResourceMode::Performance => MemoryPolicy::Performance,
        crate::memory_budget::ResourceMode::Yolo => MemoryPolicy::Yolo,
    }
}

/// Discover compute topology under the active mode and measured host budget.
pub fn active_topology(accelerators_enabled: bool) -> ComputeTopology {
    let shared =
        crate::memory_budget::effective_config().to_policy(crate::memory_budget::measure_cached());
    let policy = memory_policy(shared.mode);
    let ceiling_override = if policy == MemoryPolicy::Yolo {
        None
    } else {
        Some(shared.system_ceiling())
    };
    let mut topology = ComputeTopology::discover_with_memory(
        shared.capacity.system_total,
        ceiling_override,
        policy,
        accelerators_enabled,
    );
    topology.memory.unified_memory = shared.capacity.unified;
    topology
}
