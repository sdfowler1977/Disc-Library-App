//! R16 memory budgets: Standard and Performance resource modes with
//! on-demand module loading.
//!
//! Standard mode is the default. It keeps the program's resident system
//! memory and device-local accelerator memory within half of each resource's
//! measured usable capacity; a 32 GB system therefore carries a 16 GB
//! resident system-memory ceiling, and larger systems scale to the same half.
//! Performance mode is selected explicitly and raises the budgets toward the
//! measured usable maximum while the reservation that keeps operating-system,
//! driver, device and safety needs intact stays in place in both modes.
//!
//! Unified or coherent physical memory is counted once, as a single pool,
//! rather than independently as CPU and GPU memory. Modules and engines load
//! and unload on demand in both modes: loading a module that does not fit
//! evicts the least recently used modules until it fits, and a module larger
//! than the whole budget fails with a truthful recovery report instead of
//! disturbing what is already resident. Enforcement never blocks and never
//! panics under pressure; allocation-failure recovery is eviction plus an
//! honest report, and cancellation stays possible because every check is
//! synchronous work against measured state.
//!
//! Pure policy and accounting: no rendering, no unsafe.

/// The minimum supported system memory. A system that cannot report its
/// memory is budgeted as this size, which yields the Standard default
/// ceiling of half: 16 GB on a 32 GB minimum system.
pub const MINIMUM_SYSTEM_BYTES: u64 = 32 << 30;
/// The default reservation kept for operating-system, driver, device and
/// safety needs. The reservation is intact in both modes.
pub const DEFAULT_RESERVE_BYTES: u64 = 2 << 30;

/// The two R16 resource modes. These are memory-budget modes, independent of
/// the Native and AI-assisted capability modes.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ResourceMode {
    /// The default: residency stays within half of each measured capacity.
    #[default]
    Standard,
    /// Selected explicitly: budgets rise toward the measured usable maximum.
    Performance,
}

impl ResourceMode {
    /// Parse a configured mode name. Comparison ignores case and surrounding
    /// whitespace; an unknown name yields `None` so the caller keeps the
    /// current mode.
    pub fn parse(name: &str) -> Option<Self> {
        match name.trim().to_ascii_lowercase().as_str() {
            "standard" => Some(ResourceMode::Standard),
            "performance" => Some(ResourceMode::Performance),
            _ => None,
        }
    }

    /// The user-facing label.
    pub fn label(self) -> &'static str {
        match self {
            ResourceMode::Standard => "Standard",
            ResourceMode::Performance => "Performance",
        }
    }
}

/// Measured memory capacities. The totals are usable capacities; the
/// available figures are what the platform reports free right now and serve
/// diagnostics and pressure reporting, not the ceilings.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct MemoryCapacity {
    /// Measured usable system memory.
    pub system_total: u64,
    /// System memory available right now.
    pub system_available: u64,
    /// Measured usable device-local accelerator memory.
    pub accelerator_total: u64,
    /// Accelerator memory available right now.
    pub accelerator_available: u64,
    /// Whether system and accelerator memory are one coherent physical pool.
    /// A coherent pool is counted once, as a single budget, rather than
    /// independently as CPU and GPU memory.
    pub unified: bool,
}

impl MemoryCapacity {
    /// Build a capacity from measured figures.
    pub fn new(
        system_total: u64,
        system_available: u64,
        accelerator_total: u64,
        accelerator_available: u64,
        unified: bool,
    ) -> Self {
        Self {
            system_total,
            system_available,
            accelerator_total,
            accelerator_available,
            unified,
        }
    }

    /// A capacity the platform could not report.
    pub fn unmeasured() -> Self {
        Self::default()
    }
}

/// Measure system memory from the platform. Accelerator fields stay zero
/// until the compute topology layer reports device memory; until then the
/// system budget governs residency alone. A platform that cannot report
/// yields an unmeasured capacity, and budgets fall back to the minimum
/// supported system.
pub fn measure() -> MemoryCapacity {
    measure_platform()
}

#[cfg(target_os = "linux")]
fn measure_platform() -> MemoryCapacity {
    match std::fs::read_to_string("/proc/meminfo") {
        Ok(text) => match parse_meminfo(&text) {
            Some((total, available)) => MemoryCapacity {
                system_total: total,
                system_available: available,
                ..MemoryCapacity::unmeasured()
            },
            None => MemoryCapacity::unmeasured(),
        },
        Err(_) => MemoryCapacity::unmeasured(),
    }
}

#[cfg(windows)]
fn measure_platform() -> MemoryCapacity {
    match disc_os_ffi::fs::system_memory_bytes() {
        Some((total, avail)) => MemoryCapacity {
            system_total: total,
            system_available: avail,
            ..MemoryCapacity::unmeasured()
        },
        None => MemoryCapacity::unmeasured(),
    }
}

#[cfg(not(any(target_os = "linux", windows)))]
fn measure_platform() -> MemoryCapacity {
    MemoryCapacity::unmeasured()
}

/// Parse the two figures this module needs out of meminfo text. Both
/// MemTotal and MemAvailable must be present and numeric.
fn parse_meminfo(text: &str) -> Option<(u64, u64)> {
    let mut total = None;
    let mut available = None;
    for line in text.lines() {
        if total.is_none() {
            if let Some(rest) = line.strip_prefix("MemTotal:") {
                total = kilobytes(rest);
            }
        }
        if available.is_none() {
            if let Some(rest) = line.strip_prefix("MemAvailable:") {
                available = kilobytes(rest);
            }
        }
        if total.is_some() && available.is_some() {
            break;
        }
    }
    Some((total?, available?))
}

fn kilobytes(rest: &str) -> Option<u64> {
    rest.split_whitespace()
        .next()?
        .parse::<u64>()
        .ok()
        .map(|n| n * 1024)
}

/// The R16 memory budget policy: a resource mode, the measured capacities it
/// governs, and the reservation that keeps operating-system, driver, device
/// and safety needs intact in both modes.
#[derive(Clone, Copy, Debug)]
pub struct BudgetPolicy {
    /// The active resource mode.
    pub mode: ResourceMode,
    /// The measured capacities.
    pub capacity: MemoryCapacity,
    /// Bytes reserved for operating-system, driver, device and safety needs.
    pub reserve: u64,
}

impl BudgetPolicy {
    /// Build a policy with the default reservation.
    pub fn new(mode: ResourceMode, capacity: MemoryCapacity) -> Self {
        Self {
            mode,
            capacity,
            reserve: DEFAULT_RESERVE_BYTES,
        }
    }

    /// Build a policy with an explicit reservation.
    pub fn with_reserve(mode: ResourceMode, capacity: MemoryCapacity, reserve: u64) -> Self {
        Self {
            mode,
            capacity,
            reserve,
        }
    }

    /// The resident system-memory ceiling for the active mode. Standard keeps
    /// residency within half of the measured usable capacity. Performance
    /// raises the ceiling toward the measured usable maximum while the
    /// reservation stays intact, and never falls below the Standard ceiling.
    pub fn system_ceiling(&self) -> u64 {
        let total = self.capacity.system_total;
        share(self.mode, self.reserve, usable_system(total))
    }

    /// The resident accelerator-memory ceiling for the active mode. An
    /// accelerator budget covers only what was measured; an unmeasured
    /// accelerator carries no budget in either mode.
    pub fn accelerator_ceiling(&self) -> u64 {
        share(self.mode, self.reserve, self.capacity.accelerator_total)
    }

    /// The ceiling covering both resources. On a coherent pool this is the
    /// single system-pool ceiling, counted once; on separate resources it is
    /// the sum of the two independent ceilings.
    pub fn combined_ceiling(&self) -> u64 {
        if self.capacity.unified {
            self.system_ceiling()
        } else {
            self.system_ceiling()
                .saturating_add(self.accelerator_ceiling())
        }
    }
}

/// A system total of zero means the platform did not report; the minimum
/// supported system stands in for it.
fn usable_system(total: u64) -> u64 {
    if total == 0 {
        MINIMUM_SYSTEM_BYTES
    } else {
        total
    }
}

fn share(mode: ResourceMode, reserve: u64, total: u64) -> u64 {
    match mode {
        ResourceMode::Standard => total / 2,
        ResourceMode::Performance => total.saturating_sub(reserve).max(total / 2),
    }
}

/// Which budget bound a load that did not fit.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BudgetBinding {
    System,
    Accelerator,
    Unified,
}

/// The outcome of a load that fits: the residency and headroom after it,
/// plus the modules the load evicted to make room.
#[derive(Clone, Debug)]
pub struct LoadReport {
    /// The module that loaded.
    pub name: String,
    /// Resident system memory after the load.
    pub resident_system: u64,
    /// Resident accelerator memory after the load.
    pub resident_accelerator: u64,
    /// System headroom left under the ceiling. On a coherent pool this and
    /// the accelerator headroom describe the one pool.
    pub headroom_system: u64,
    /// Accelerator headroom left under its ceiling.
    pub headroom_accelerator: u64,
    /// Modules evicted to make room, least recently used first.
    pub evicted: Vec<String>,
}

/// A load that did not fit even after every resident module was evicted.
/// The ledger is unchanged: `resident` is what stayed resident, and
/// `evicted` lists the modules the attempt would have released had it
/// succeeded. The caller recovers by reporting the failure or loading a
/// smaller module; nothing already resident was disturbed.
#[derive(Clone, Debug, PartialEq)]
pub struct LoadFailure {
    /// The module that failed to load.
    pub name: String,
    /// System memory the module asked for.
    pub system_bytes: u64,
    /// Accelerator memory the module asked for.
    pub accelerator_bytes: u64,
    /// The budget that bound the load.
    pub binding: BudgetBinding,
    /// The binding budget's ceiling.
    pub ceiling: u64,
    /// Residency on the binding resource after the failed attempt.
    pub resident: u64,
    /// Modules the attempt evicted before failing; they were restored.
    pub evicted: Vec<String>,
}

/// The outcome of changing the mode, capacity or reservation: what was
/// enforced and what remains resident under the new budget.
#[derive(Clone, Debug)]
pub struct ModeReport {
    /// The new mode.
    pub mode: ResourceMode,
    /// Modules evicted to bring residency back under the budget, least
    /// recently used first.
    pub evicted: Vec<String>,
    /// Resident system memory after enforcement.
    pub resident_system: u64,
    /// Resident accelerator memory after enforcement.
    pub resident_accelerator: u64,
    /// The system ceiling after the change.
    pub ceiling_system: u64,
    /// The accelerator ceiling after the change.
    pub ceiling_accelerator: u64,
}

/// One resident module as the diagnostics view sees it.
#[derive(Clone, Debug)]
pub struct Residency {
    /// The module name.
    pub name: String,
    /// Its resident system memory.
    pub system_bytes: u64,
    /// Its resident accelerator memory.
    pub accelerator_bytes: u64,
}

/// The on-demand residency ledger: which modules are loaded, how much each
/// holds, and the enforcement that keeps the total under the policy's
/// ceilings in either mode.
#[derive(Clone, Debug)]
pub struct ResidencyLedger {
    policy: BudgetPolicy,
    entries: Vec<Entry>,
    tick: u64,
    order: u64,
}

#[derive(Clone, Debug)]
struct Entry {
    name: String,
    system_bytes: u64,
    accelerator_bytes: u64,
    last_used: u64,
    order: u64,
}

impl ResidencyLedger {
    /// Build an empty ledger under a policy.
    pub fn new(policy: BudgetPolicy) -> Self {
        Self {
            policy,
            entries: Vec::new(),
            tick: 0,
            order: 0,
        }
    }

    /// The policy in force.
    pub fn policy(&self) -> &BudgetPolicy {
        &self.policy
    }

    /// The capacity measurement the budgets are derived from.
    pub fn capacity(&self) -> MemoryCapacity {
        self.policy.capacity
    }

    /// Switch the resource mode and enforce the new ceilings. Raising the
    /// mode evicts nothing; lowering it releases the least recently used
    /// modules until residency fits.
    pub fn set_mode(&mut self, mode: ResourceMode) -> ModeReport {
        self.policy.mode = mode;
        self.enforce_and_report()
    }

    /// Replace the measured capacities and enforce the new ceilings.
    pub fn set_capacity(&mut self, capacity: MemoryCapacity) -> ModeReport {
        self.policy.capacity = capacity;
        self.enforce_and_report()
    }

    /// Replace the operating-system, driver, device and safety reservation
    /// and enforce the new ceilings.
    pub fn set_reserve(&mut self, reserve: u64) -> ModeReport {
        self.policy.reserve = reserve;
        self.enforce_and_report()
    }

    /// Load a module on demand. A module already resident is refreshed
    /// instead of counted twice. A module that does not fit evicts the least
    /// recently used modules until it fits, in both modes. A module larger
    /// than the whole budget fails and leaves the ledger exactly as it was.
    pub fn load(
        &mut self,
        name: &str,
        system_bytes: u64,
        accelerator_bytes: u64,
    ) -> Result<LoadReport, LoadFailure> {
        self.tick += 1;
        if let Some(entry) = self.entries.iter_mut().find(|e| e.name == name) {
            entry.last_used = self.tick;
            return Ok(self.report(name, Vec::new()));
        }
        let snapshot = self.entries.clone();
        let mut evicted = Vec::new();
        while !self.fits(system_bytes, accelerator_bytes) {
            match self.evict_lru() {
                Some(name) => evicted.push(name),
                None => break,
            }
        }
        if self.fits(system_bytes, accelerator_bytes) {
            self.order += 1;
            self.entries.push(Entry {
                name: name.to_owned(),
                system_bytes,
                accelerator_bytes,
                last_used: self.tick,
                order: self.order,
            });
            Ok(self.report(name, evicted))
        } else {
            self.entries = snapshot;
            let (binding, ceiling, resident) = self.binding_state(system_bytes);
            Err(LoadFailure {
                name: name.to_owned(),
                system_bytes,
                accelerator_bytes,
                binding,
                ceiling,
                resident,
                evicted,
            })
        }
    }

    /// Release a module. Returns whether it was resident.
    pub fn unload(&mut self, name: &str) -> bool {
        let before = self.entries.len();
        self.entries.retain(|e| e.name != name);
        self.entries.len() != before
    }

    /// Mark a module as recently used so eviction passes it over. Returns
    /// whether the module was resident.
    pub fn touch(&mut self, name: &str) -> bool {
        self.tick += 1;
        match self.entries.iter_mut().find(|e| e.name == name) {
            Some(entry) => {
                entry.last_used = self.tick;
                true
            }
            None => false,
        }
    }

    /// Resident system memory.
    pub fn resident_system(&self) -> u64 {
        self.entries.iter().map(|e| e.system_bytes).sum()
    }

    /// Resident accelerator memory.
    pub fn resident_accelerator(&self) -> u64 {
        self.entries.iter().map(|e| e.accelerator_bytes).sum()
    }

    /// Total resident memory across both resources.
    pub fn resident_total(&self) -> u64 {
        self.resident_system()
            .saturating_add(self.resident_accelerator())
    }

    /// System headroom under the ceiling. On a coherent pool this describes
    /// the one pool.
    pub fn headroom_system(&self) -> u64 {
        if self.policy.capacity.unified {
            self.policy
                .combined_ceiling()
                .saturating_sub(self.resident_total())
        } else {
            self.policy
                .system_ceiling()
                .saturating_sub(self.resident_system())
        }
    }

    /// Accelerator headroom under its ceiling. On a coherent pool this
    /// describes the one pool.
    pub fn headroom_accelerator(&self) -> u64 {
        if self.policy.capacity.unified {
            self.policy
                .combined_ceiling()
                .saturating_sub(self.resident_total())
        } else {
            self.policy
                .accelerator_ceiling()
                .saturating_sub(self.resident_accelerator())
        }
    }

    /// The resident modules in load order, for the diagnostics view.
    pub fn resident_modules(&self) -> Vec<Residency> {
        self.entries
            .iter()
            .map(|e| Residency {
                name: e.name.clone(),
                system_bytes: e.system_bytes,
                accelerator_bytes: e.accelerator_bytes,
            })
            .collect()
    }

    /// Whether a load would fit under the current ceilings.
    fn fits(&self, system_bytes: u64, accelerator_bytes: u64) -> bool {
        if self.policy.capacity.unified {
            self.resident_total()
                .saturating_add(system_bytes)
                .saturating_add(accelerator_bytes)
                <= self.policy.combined_ceiling()
        } else {
            self.resident_system().saturating_add(system_bytes) <= self.policy.system_ceiling()
                && self.resident_accelerator().saturating_add(accelerator_bytes)
                    <= self.policy.accelerator_ceiling()
        }
    }

    /// Whether any ceiling is exceeded right now.
    fn over_budget(&self) -> bool {
        if self.policy.capacity.unified {
            self.resident_total() > self.policy.combined_ceiling()
        } else {
            self.resident_system() > self.policy.system_ceiling()
                || self.resident_accelerator() > self.policy.accelerator_ceiling()
        }
    }

    /// Evict least recently used modules until the budget holds. Ties on
    /// recency break by load order, so enforcement is deterministic.
    fn enforce(&mut self) -> Vec<String> {
        let mut evicted = Vec::new();
        while self.over_budget() {
            match self.evict_lru() {
                Some(name) => evicted.push(name),
                None => break,
            }
        }
        evicted
    }

    fn enforce_and_report(&mut self) -> ModeReport {
        let evicted = self.enforce();
        ModeReport {
            mode: self.policy.mode,
            evicted,
            resident_system: self.resident_system(),
            resident_accelerator: self.resident_accelerator(),
            ceiling_system: self.policy.system_ceiling(),
            ceiling_accelerator: self.policy.accelerator_ceiling(),
        }
    }

    fn evict_lru(&mut self) -> Option<String> {
        if self.entries.is_empty() {
            return None;
        }
        let mut oldest = 0;
        for i in 1..self.entries.len() {
            if (self.entries[i].last_used, self.entries[i].order)
                < (self.entries[oldest].last_used, self.entries[oldest].order)
            {
                oldest = i;
            }
        }
        Some(self.entries.remove(oldest).name)
    }

    /// Which budget binds a request that does not fit, and the state of that
    /// budget. A load failed, so if the system budget is not the one the
    /// request exceeds, the accelerator budget is.
    fn binding_state(&self, system_bytes: u64) -> (BudgetBinding, u64, u64) {
        if self.policy.capacity.unified {
            return (
                BudgetBinding::Unified,
                self.policy.combined_ceiling(),
                self.resident_total(),
            );
        }
        let system = self.policy.system_ceiling();
        if self.resident_system().saturating_add(system_bytes) > system {
            (BudgetBinding::System, system, self.resident_system())
        } else {
            (
                BudgetBinding::Accelerator,
                self.policy.accelerator_ceiling(),
                self.resident_accelerator(),
            )
        }
    }

    fn report(&self, name: &str, evicted: Vec<String>) -> LoadReport {
        LoadReport {
            name: name.to_owned(),
            resident_system: self.resident_system(),
            resident_accelerator: self.resident_accelerator(),
            headroom_system: self.headroom_system(),
            headroom_accelerator: self.headroom_accelerator(),
            evicted,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const GIB: u64 = 1 << 30;

    fn capacity(system_total: u64) -> MemoryCapacity {
        MemoryCapacity::new(system_total, system_total / 2, 0, 0, false)
    }

    #[test]
    fn standard_ceiling_is_half_of_measured_capacity() {
        for (total_gib, ceiling_gib) in [(32, 16), (64, 32), (12, 6)] {
            let policy = BudgetPolicy::new(ResourceMode::Standard, capacity(total_gib * GIB));
            assert_eq!(policy.system_ceiling(), ceiling_gib * GIB);
        }
        // An odd size halves with integer division.
        let policy = BudgetPolicy::new(ResourceMode::Standard, capacity(1 * GIB));
        assert_eq!(policy.system_ceiling(), 512 * 1024 * 1024);
        // The R16 example: a 32 GB minimum system carries a 16 GB ceiling.
        let policy = BudgetPolicy::new(ResourceMode::Standard, capacity(32 * GIB));
        assert_eq!(policy.system_ceiling(), 16 * GIB);
        // The accelerator budget follows the same rule on its own capacity.
        let cap = MemoryCapacity::new(32 * GIB, 16 * GIB, 8 * GIB, 4 * GIB, false);
        let policy = BudgetPolicy::new(ResourceMode::Standard, cap);
        assert_eq!(policy.accelerator_ceiling(), 4 * GIB);
    }

    #[test]
    fn performance_raises_toward_measured_maximum_with_reservation() {
        let cap = capacity(32 * GIB);
        let policy = BudgetPolicy::new(ResourceMode::Performance, cap);
        // 32 GB minus the 2 GB default reservation.
        assert_eq!(policy.system_ceiling(), 30 * GIB);
        let policy = BudgetPolicy::with_reserve(ResourceMode::Performance, cap, 4 * GIB);
        assert_eq!(policy.system_ceiling(), 28 * GIB);
        // Performance never falls below Standard, whatever the reservation.
        for total in [1, 8, 32, 128, 1024] {
            for reserve in [0, 1, 2, 8, 64] {
                let cap = capacity(total * GIB);
                let standard = BudgetPolicy::with_reserve(ResourceMode::Standard, cap, reserve * GIB);
                let performance = BudgetPolicy::with_reserve(ResourceMode::Performance, cap, reserve * GIB);
                assert!(
                    performance.system_ceiling() >= standard.system_ceiling(),
                    "{total} GB reserve {reserve} GB: {} < {}",
                    performance.system_ceiling(),
                    standard.system_ceiling()
                );
            }
        }
        // A reservation larger than the whole system leaves the Standard half.
        let cap = capacity(1 * GIB);
        let performance = BudgetPolicy::with_reserve(ResourceMode::Performance, cap, 64 * GIB);
        assert_eq!(performance.system_ceiling(), 512 * 1024 * 1024);
    }

    #[test]
    fn minimum_system_fallback_when_unmeasured() {
        let policy = BudgetPolicy::new(ResourceMode::Standard, MemoryCapacity::unmeasured());
        assert_eq!(policy.system_ceiling(), 16 * GIB);
        let policy = BudgetPolicy::new(ResourceMode::Performance, MemoryCapacity::unmeasured());
        assert_eq!(policy.system_ceiling(), 30 * GIB);
        // An unmeasured accelerator carries no budget in either mode.
        let policy = BudgetPolicy::new(ResourceMode::Performance, MemoryCapacity::unmeasured());
        assert_eq!(policy.accelerator_ceiling(), 0);
    }

    #[test]
    fn unified_memory_counts_once() {
        // One coherent 32 GB pool: the Standard budget is 16 GB for the whole
        // pool, not 16 GB of system plus 16 GB of accelerator.
        let unified = MemoryCapacity::new(32 * GIB, 16 * GIB, 32 * GIB, 16 * GIB, true);
        let policy = BudgetPolicy::new(ResourceMode::Standard, unified);
        assert_eq!(policy.combined_ceiling(), 16 * GIB);
        let mut ledger = ResidencyLedger::new(policy);
        assert!(ledger
            .load("decode-engine", 10 * GIB, 0)
            .is_ok());
        // 10 GB system plus 8 GB accelerator is 18 GB over one 16 GB pool:
        // the load evicts what is there and counts the bytes once.
        let report = ledger.load("gpu-buffer", 0, 8 * GIB).unwrap();
        assert_eq!(report.evicted, vec!["decode-engine".to_owned()]);
        assert_eq!(ledger.resident_total(), 8 * GIB);
        assert_eq!(report.headroom_system, 8 * GIB);
        assert_eq!(report.headroom_accelerator, 8 * GIB);
        // The same figures on separate resources: two independent budgets,
        // both loads fit without eviction.
        let separate = MemoryCapacity::new(32 * GIB, 16 * GIB, 32 * GIB, 16 * GIB, false);
        let mut ledger = ResidencyLedger::new(BudgetPolicy::new(ResourceMode::Standard, separate));
        assert!(ledger.load("decode-engine", 10 * GIB, 0).is_ok());
        let report = ledger.load("gpu-buffer", 0, 8 * GIB).unwrap();
        assert!(report.evicted.is_empty());
        assert_eq!(ledger.resident_system(), 10 * GIB);
        assert_eq!(ledger.resident_accelerator(), 8 * GIB);
        // A combined load still respects the single-pool ceiling.
        let mut ledger = ResidencyLedger::new(BudgetPolicy::new(ResourceMode::Standard, unified));
        let failure = ledger.load("whole-pipeline", 12 * GIB, 6 * GIB).unwrap_err();
        assert_eq!(failure.binding, BudgetBinding::Unified);
        assert_eq!(failure.ceiling, 16 * GIB);
        assert_eq!(failure.resident, 0);
    }

    #[test]
    fn ledger_enforces_standard_budget_and_evicts_least_recently_used() {
        let mut ledger = ResidencyLedger::new(BudgetPolicy::new(ResourceMode::Standard, capacity(32 * GIB)));
        assert!(ledger.load("alpha", 8 * GIB, 0).is_ok());
        assert!(ledger.load("bravo", 8 * GIB, 0).is_ok());
        // Exactly at the 16 GB ceiling.
        assert_eq!(ledger.resident_system(), 16 * GIB);
        assert_eq!(ledger.headroom_system(), 0);
        // One more gigabyte evicts the least recently used module.
        let report = ledger.load("charlie", 1 * GIB, 0).unwrap();
        assert_eq!(report.evicted, vec!["alpha".to_owned()]);
        assert_eq!(ledger.resident_system(), 9 * GIB);
        assert_eq!(ledger.headroom_system(), 7 * GIB);
        // Touching a module protects it from eviction.
        assert!(ledger.touch("bravo"));
        let report = ledger.load("delta", 8 * GIB, 0).unwrap();
        assert_eq!(report.evicted, vec!["charlie".to_owned()]);
        assert_eq!(ledger.resident_system(), 16 * GIB);
        assert!(!ledger.touch("missing"));
    }

    #[test]
    fn oversized_module_fails_atomically() {
        let mut ledger = ResidencyLedger::new(BudgetPolicy::new(ResourceMode::Standard, capacity(32 * GIB)));
        assert!(ledger.load("alpha", 8 * GIB, 0).is_ok());
        assert!(ledger.load("bravo", 8 * GIB, 0).is_ok());
        assert!(ledger.load("charlie", 1 * GIB, 0).is_ok());
        // 20 GB cannot fit a 16 GB ceiling even with everything evicted.
        let failure = ledger.load("whole-film", 20 * GIB, 0).unwrap_err();
        assert_eq!(failure.name, "whole-film");
        assert_eq!(failure.system_bytes, 20 * GIB);
        assert_eq!(failure.binding, BudgetBinding::System);
        assert_eq!(failure.ceiling, 16 * GIB);
        assert_eq!(failure.resident, 9 * GIB);
        assert_eq!(failure.evicted, vec!["bravo".to_owned(), "charlie".to_owned()]);
        // The failed attempt disturbed nothing.
        assert_eq!(ledger.resident_system(), 9 * GIB);
        let names: Vec<String> = ledger.resident_modules().into_iter().map(|r| r.name).collect();
        assert_eq!(names, vec!["bravo".to_owned(), "charlie".to_owned()]);
        // The budget still works afterwards.
        assert!(ledger.load("small", 4 * GIB, 0).is_ok());
        assert_eq!(ledger.resident_system(), 13 * GIB);
    }

    #[test]
    fn performance_budget_admits_more_and_switching_back_enforces() {
        let mut ledger = ResidencyLedger::new(BudgetPolicy::new(ResourceMode::Performance, capacity(32 * GIB)));
        assert!(ledger.load("alpha", 8 * GIB, 0).is_ok());
        assert!(ledger.load("bravo", 8 * GIB, 0).is_ok());
        assert!(ledger.load("charlie", 8 * GIB, 0).is_ok());
        assert_eq!(ledger.resident_system(), 24 * GIB);
        // 32 GB exceeds the 30 GB Performance ceiling: the oldest goes.
        let report = ledger.load("delta", 8 * GIB, 0).unwrap();
        assert_eq!(report.evicted, vec!["alpha".to_owned()]);
        assert_eq!(ledger.resident_system(), 24 * GIB);
        // Switching back to Standard enforces the 16 GB ceiling.
        let mode = ledger.set_mode(ResourceMode::Standard);
        assert_eq!(mode.mode, ResourceMode::Standard);
        assert_eq!(mode.evicted, vec!["bravo".to_owned()]);
        assert_eq!(mode.resident_system, 16 * GIB);
        assert_eq!(mode.ceiling_system, 16 * GIB);
        let names: Vec<String> = ledger.resident_modules().into_iter().map(|r| r.name).collect();
        assert_eq!(names, vec!["charlie".to_owned(), "delta".to_owned()]);
    }

    #[test]
    fn on_demand_cycle_restores_headroom() {
        let cap = MemoryCapacity::new(32 * GIB, 16 * GIB, 8 * GIB, 4 * GIB, false);
        let mut ledger = ResidencyLedger::new(BudgetPolicy::new(ResourceMode::Standard, cap));
        let report = ledger.load("module", 4 * GIB, 2 * GIB).unwrap();
        assert_eq!(report.resident_system, 4 * GIB);
        assert_eq!(report.resident_accelerator, 2 * GIB);
        assert_eq!(report.headroom_system, 12 * GIB);
        assert_eq!(report.headroom_accelerator, 2 * GIB);
        // Reloading a resident module refreshes it instead of counting twice.
        let report = ledger.load("module", 4 * GIB, 2 * GIB).unwrap();
        assert!(report.evicted.is_empty());
        assert_eq!(ledger.resident_total(), 6 * GIB);
        // Unloading restores the headroom.
        assert!(ledger.unload("module"));
        assert!(!ledger.unload("module"));
        assert_eq!(ledger.resident_total(), 0);
        assert_eq!(ledger.headroom_system(), 16 * GIB);
        assert_eq!(ledger.headroom_accelerator(), 4 * GIB);
    }

    #[test]
    fn zero_footprint_module_loads() {
        let mut ledger = ResidencyLedger::new(BudgetPolicy::new(ResourceMode::Standard, capacity(32 * GIB)));
        let report = ledger.load("pure-computation", 0, 0).unwrap();
        assert_eq!(report.resident_system, 0);
        assert_eq!(report.resident_accelerator, 0);
        assert_eq!(ledger.resident_modules().len(), 1);
        // It still participates in the order and can be released.
        assert!(ledger.unload("pure-computation"));
    }

    #[test]
    fn mode_parse_and_label() {
        assert_eq!(ResourceMode::parse("standard"), Some(ResourceMode::Standard));
        assert_eq!(ResourceMode::parse("STANDARD"), Some(ResourceMode::Standard));
        assert_eq!(ResourceMode::parse("  performance "), Some(ResourceMode::Performance));
        assert_eq!(ResourceMode::parse("PERFORMANCE"), Some(ResourceMode::Performance));
        assert_eq!(ResourceMode::parse(""), None);
        assert_eq!(ResourceMode::parse("economy"), None);
        assert_eq!(ResourceMode::default(), ResourceMode::Standard);
        assert_eq!(ResourceMode::Standard.label(), "Standard");
        assert_eq!(ResourceMode::Performance.label(), "Performance");
    }

    #[test]
    fn accelerator_budget_enforced_separately() {
        let cap = MemoryCapacity::new(32 * GIB, 16 * GIB, 8 * GIB, 4 * GIB, false);
        let mut ledger = ResidencyLedger::new(BudgetPolicy::new(ResourceMode::Standard, cap));
        // 5 GB of accelerator memory exceeds the 4 GB Standard ceiling.
        let failure = ledger.load("gpu-stage", 0, 5 * GIB).unwrap_err();
        assert_eq!(failure.binding, BudgetBinding::Accelerator);
        assert_eq!(failure.ceiling, 4 * GIB);
        assert_eq!(failure.resident, 0);
        // 4 GB fits and leaves the system budget untouched.
        assert!(ledger.load("gpu-stage", 0, 4 * GIB).is_ok());
        assert!(ledger.load("cpu-stage", 16 * GIB, 0).is_ok());
        assert_eq!(ledger.resident_system(), 16 * GIB);
        assert_eq!(ledger.resident_accelerator(), 4 * GIB);
    }

    #[test]
    fn no_accelerator_budget_when_unmeasured() {
        for mode in [ResourceMode::Standard, ResourceMode::Performance] {
            let mut ledger = ResidencyLedger::new(BudgetPolicy::new(mode, capacity(32 * GIB)));
            let failure = ledger.load("gpu-stage", 0, 1 * GIB).unwrap_err();
            assert_eq!(failure.binding, BudgetBinding::Accelerator);
            assert_eq!(failure.ceiling, 0);
        }
    }

    #[test]
    fn capacity_and_reserve_changes_enforce() {
        let mut ledger = ResidencyLedger::new(BudgetPolicy::new(ResourceMode::Standard, capacity(32 * GIB)));
        assert!(ledger.load("alpha", 8 * GIB, 0).is_ok());
        assert!(ledger.load("bravo", 8 * GIB, 0).is_ok());
        // A smaller measured system evicts down to the new half.
        let report = ledger.set_capacity(capacity(16 * GIB));
        assert_eq!(report.evicted, vec!["alpha".to_owned()]);
        assert_eq!(report.resident_system, 8 * GIB);
        assert_eq!(report.ceiling_system, 8 * GIB);
        // A larger reservation in Performance lowers the ceiling to Standard.
        let mut ledger = ResidencyLedger::new(BudgetPolicy::new(ResourceMode::Performance, capacity(32 * GIB)));
        assert!(ledger.load("alpha", 20 * GIB, 0).is_ok());
        let report = ledger.set_reserve(20 * GIB);
        assert_eq!(report.ceiling_system, 16 * GIB);
        assert_eq!(report.evicted, vec!["alpha".to_owned()]);
        // Removing the reservation again raises the ceiling; nothing to evict.
        let report = ledger.set_reserve(0);
        assert!(report.evicted.is_empty());
        assert_eq!(report.ceiling_system, 32 * GIB);
    }

    #[test]
    fn saturating_arithmetic_holds_under_extreme_figures() {
        let cap = MemoryCapacity::new(u64::MAX, u64::MAX, u64::MAX, u64::MAX, false);
        let policy = BudgetPolicy::new(ResourceMode::Standard, cap);
        assert_eq!(policy.system_ceiling(), u64::MAX / 2);
        let policy = BudgetPolicy::new(ResourceMode::Performance, cap);
        assert_eq!(policy.system_ceiling(), u64::MAX - DEFAULT_RESERVE_BYTES);
        let half = u64::MAX / 2;
        let mut ledger = ResidencyLedger::new(BudgetPolicy::new(ResourceMode::Standard, cap));
        assert!(ledger.load("huge", half, 0).is_ok());
        assert_eq!(ledger.resident_system(), half);
        // One byte past half the maximum-width ceiling fails cleanly and
        // leaves the resident module in place.
        let failure = ledger.load("huger", half + 1, 0).unwrap_err();
        assert_eq!(failure.ceiling, half);
        assert_eq!(ledger.resident_system(), half);
    }

    #[test]
    fn measure_reports_platform_memory() {
        let measured = measure();
        assert!(measured.system_total > 0, "platform memory unmeasured");
        assert!(measured.system_available <= measured.system_total);
        // Accelerator discovery belongs to the compute topology layer.
        assert_eq!(measured.accelerator_total, 0);
        assert!(!measured.unified);
    }

    #[test]
    fn meminfo_parser_handles_real_layout_and_bad_input() {
        let text = "MemTotal:       131760328 kB\n\
                    MemFree:         1234567 kB\n\
                    MemAvailable:    98765432 kB\n\
                    SwapCached:            0 kB\n";
        assert_eq!(
            parse_meminfo(text),
            Some((131760328 * 1024, 98765432 * 1024))
        );
        // A missing figure means unmeasured.
        assert_eq!(parse_meminfo("MemTotal:  1000 kB\n"), None);
        assert_eq!(parse_meminfo("MemAvailable: 1000 kB\n"), None);
        assert_eq!(parse_meminfo(""), None);
        // Malformed values mean unmeasured.
        assert_eq!(parse_meminfo("MemTotal: abc kB\nMemAvailable: 5 kB\n"), None);
        // Whitespace and extra fields are tolerated.
        assert_eq!(
            parse_meminfo("MemAvailable:512 kB\nMemTotal:1024 kB\nHugePages_Total: 0\n"),
            Some((1024 * 1024, 512 * 1024))
        );
    }
}