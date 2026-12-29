//! Render delay: a studio video filter that holds one source's frames back
//! so it lines up with the other sources in the mix.
//!
//! The filter is a holdback queue. Frames arrive carrying the source's own
//! presentation timestamps; a frame is presented once the clock has reached
//! its timestamp plus the configured delay. The queue therefore holds only
//! the frames inside the delay window: the memory a delay costs grows with
//! the delay and the frame rate, never with an arbitrary ceiling, and the
//! filter streams - frames are released one at a time as they come due.
//!
//! The delay is expressed in milliseconds or in frames. A frame delay is
//! converted with the frame rate the caller supplies, and that rate is a
//! runtime value: the user may change it while a capture runs.
//!
//! Nothing here reaches for a device, a file or a network. The queue is
//! plain memory and plain arithmetic, so the same code serves the studio
//! compositor, the command line and the served operation surface.

use std::collections::{BTreeMap, VecDeque};
use std::sync::{Arc, Mutex, OnceLock, Weak};

use serde_json::{json, Map, Value};

/// The result type every fallible call in this module answers with.
pub type R<T> = Result<T, String>;

/// The unit a delay is expressed in.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DelayUnit {
    /// The delay is a number of milliseconds.
    Milliseconds,
    /// The delay is a number of frames, converted with the frame rate.
    Frames,
}

impl DelayUnit {
    /// The stable name the settings registry and the wire use.
    pub fn as_str(self) -> &'static str {
        match self {
            DelayUnit::Milliseconds => "milliseconds",
            DelayUnit::Frames => "frames",
        }
    }

    /// Read a unit from a saved or requested value.
    pub fn parse(raw: &str) -> R<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "milliseconds" | "ms" | "millisecond" => Ok(DelayUnit::Milliseconds),
            "frames" | "frame" => Ok(DelayUnit::Frames),
            other => Err(format!(
                "Unknown delay unit {other:?}: use milliseconds or frames"
            )),
        }
    }
}

/// The delay one source carries.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RenderDelaySpec {
    /// Whether the delay applies at all. A disabled delay holds nothing back.
    pub enabled: bool,
    /// The delay in milliseconds, used when the unit is milliseconds.
    pub delay_ms: u64,
    /// The delay in frames, used when the unit is frames.
    pub delay_frames: u64,
    /// The unit the delay is expressed in.
    pub unit: DelayUnit,
    /// The frame rate numerator used to convert a frame delay.
    pub frame_rate_num: u32,
    /// The frame rate denominator used to convert a frame delay.
    pub frame_rate_den: u32,
}

impl Default for RenderDelaySpec {
    fn default() -> Self {
        Self {
            enabled: false,
            delay_ms: 0,
            delay_frames: 0,
            unit: DelayUnit::Milliseconds,
            frame_rate_num: 30,
            frame_rate_den: 1,
        }
    }
}

impl RenderDelaySpec {
    /// A delay that holds nothing back.
    pub fn disabled() -> Self {
        Self::default()
    }

    /// A delay of the given number of milliseconds.
    pub fn milliseconds(delay_ms: u64) -> Self {
        Self {
            enabled: true,
            delay_ms,
            unit: DelayUnit::Milliseconds,
            ..Self::default()
        }
    }

    /// A delay of the given number of frames at the given frame rate.
    pub fn frames(delay_frames: u64, frame_rate_num: u32, frame_rate_den: u32) -> Self {
        Self {
            enabled: true,
            delay_frames,
            unit: DelayUnit::Frames,
            frame_rate_num,
            frame_rate_den,
            ..Self::default()
        }
    }

    /// The delay as the compositor applies it: a number of milliseconds.
    ///
    /// A disabled delay holds nothing back, and a frame delay converts with
    /// the frame rate, rounded down to the millisecond.
    pub fn effective_delay_ms(&self) -> u64 {
        if !self.enabled {
            return 0;
        }
        match self.unit {
            DelayUnit::Milliseconds => self.delay_ms,
            DelayUnit::Frames => {
                if self.frame_rate_num == 0 || self.frame_rate_den == 0 {
                    return self.delay_ms;
                }
                self.delay_frames
                    .saturating_mul(1_000)
                    .saturating_mul(u64::from(self.frame_rate_den))
                    / u64::from(self.frame_rate_num)
            }
        }
    }

    /// Whether the delay holds anything back.
    pub fn is_effective(&self) -> bool {
        self.enabled && self.effective_delay_ms() > 0
    }

    /// Refuse a delay the filter cannot express.
    pub fn validate(&self) -> R<()> {
        if self.frame_rate_num == 0 {
            return Err("The frame rate numerator must be at least one".into());
        }
        if self.frame_rate_den == 0 {
            return Err("The frame rate denominator must be at least one".into());
        }
        Ok(())
    }

    /// Estimate how many frames this delay window holds at once.
    pub fn estimated_queued_frames(&self) -> Option<u64> {
        if !self.is_effective() {
            return Some(0);
        }
        match self.unit {
            DelayUnit::Frames => Some(self.delay_frames),
            DelayUnit::Milliseconds => {
                if self.frame_rate_num == 0 || self.frame_rate_den == 0 {
                    return None;
                }
                let numerator = u128::from(self.delay_ms)
                    .checked_mul(u128::from(self.frame_rate_num))?;
                let denominator = 1_000u128.checked_mul(u128::from(self.frame_rate_den))?;
                let frames = numerator.div_ceil(denominator);
                u64::try_from(frames).ok()
            }
        }
    }

    /// Estimate the resident memory footprint of one source carrying this
    /// delay for frames of `frame_bytes` bytes each.
    pub fn estimated_bytes(&self, frame_bytes: u64) -> Option<u64> {
        if !self.is_effective() || frame_bytes == 0 {
            return Some(0);
        }
        let frames = self.estimated_queued_frames()?;
        frames.checked_mul(frame_bytes)
    }

    /// Validate that this delay fits the active R16 memory budget for
    /// `source_count` sources of `frame_bytes` bytes per frame.
    ///
    /// Standard and Performance modes enforce the measured (or user-configured)
    /// memory ceiling; YOLO mode lifts software budget caps without artificial
    /// ceilings.
    pub fn validate_against_budget(
        &self,
        frame_bytes: u64,
        source_count: usize,
        policy: &crate::memory_budget::BudgetPolicy,
    ) -> R<u64> {
        self.validate()?;
        if !self.is_effective() || frame_bytes == 0 || source_count == 0 {
            return Ok(0);
        }
        let frames = self
            .estimated_queued_frames()
            .ok_or("The requested render delay overflows frame-count accounting")?;
        let per_source = frames
            .checked_mul(frame_bytes)
            .ok_or("The requested render delay overflows memory-budget accounting")?;
        let total = per_source
            .checked_mul(source_count as u64)
            .ok_or("The requested render delay across sources overflows memory-budget accounting")?;
        if policy.mode.is_yolo() || !policy.bounded() {
            return Ok(total);
        }
        let ceiling = policy.system_ceiling();
        if total > ceiling {
            return Err(format!(
                "Render delay requires an estimated {total} bytes ({frames} frames x {frame_bytes} bytes x {source_count} source(s)), exceeding the active {} memory budget ceiling ({ceiling} bytes); reduce the delay, raise memory_budget.ceiling_bytes, or switch to Performance or YOLO mode",
                policy.mode.label()
            ));
        }
        Ok(total)
    }

    /// The delay as the settings registry and the wire carry it.
    pub fn to_json(&self) -> Value {
        json!({
            "enabled": self.enabled,
            "delay_ms": self.delay_ms,
            "delay_frames": self.delay_frames,
            "unit": self.unit.as_str(),
            "frame_rate_num": self.frame_rate_num,
            "frame_rate_den": self.frame_rate_den,
            "effective_delay_ms": self.effective_delay_ms(),
        })
    }
}

/// One frame held back by the filter.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HeldFrame<T> {
    /// The presentation timestamp the source gave the frame.
    pub pts_ms: u64,
    /// The size of the held payload, in bytes.
    pub bytes: u64,
    /// The held payload.
    pub payload: T,
}

/// Validate a full render delay plan (default delay plus per-source overrides)
/// against the active R16 memory budget for frames of `frame_bytes` bytes each.
///
/// Standard and Performance modes enforce the measured (or user-configured)
/// ceiling across all configured delayed sources; YOLO mode lifts software
/// budget caps.
pub fn validate_delay_plan_against_budget(
    default: &RenderDelaySpec,
    sources: &BTreeMap<String, RenderDelaySpec>,
    frame_bytes: u64,
    policy: &crate::memory_budget::BudgetPolicy,
) -> R<u64> {
    default.validate()?;
    let mut total: u64 = 0;
    let mut active_sources: u64 = 0;
    if default.is_effective() {
        let est = default
            .estimated_bytes(frame_bytes)
            .ok_or("The default render delay overflows memory-budget accounting")?;
        total = total
            .checked_add(est)
            .ok_or("The combined render delay overflows memory-budget accounting")?;
        active_sources += 1;
    }
    for (id, spec) in sources {
        spec.validate()?;
        if spec.is_effective() {
            let est = spec.estimated_bytes(frame_bytes).ok_or_else(|| {
                format!("The render delay for {id} overflows memory-budget accounting")
            })?;
            total = total
                .checked_add(est)
                .ok_or("The combined render delay overflows memory-budget accounting")?;
            active_sources += 1;
        }
    }
    if policy.mode.is_yolo() || !policy.bounded() || frame_bytes == 0 || active_sources == 0 {
        return Ok(total);
    }
    let ceiling = policy.system_ceiling();
    if total > ceiling {
        return Err(format!(
            "Configured render delays require an estimated {total} bytes across {active_sources} delayed source slot(s), exceeding the active {} memory budget ceiling ({ceiling} bytes); reduce the delay, raise memory_budget.ceiling_bytes, or switch to Performance or YOLO mode",
            policy.mode.label()
        ));
    }
    Ok(total)
}

/// The holdback queue of one source.
///
/// The queue holds the frames that are not due yet. A frame is due once the
/// clock has reached its timestamp plus the delay; the due frame is released
/// and the frames before it are stale, so they are released with it rather
/// than piling up behind a source that outruns the compositor.
///
/// Resident bytes are pinned in the process-wide R16 memory budget ledger via
/// [`crate::memory_budget::BudgetLease`]: Standard and Performance modes keep
/// held frames within measured headroom (evicting oldest held frames or
/// returning a truthful allocation-failure error without disturbing retained
/// frames), while YOLO mode lifts software budget caps while keeping fallible
/// allocation checks intact.
pub struct RenderDelayBuffer<T> {
    // Declared before `lease` so queued frame payloads always free their heap
    // memory before the ledger reservation is released on drop.
    queue: VecDeque<HeldFrame<T>>,
    lease: crate::memory_budget::BudgetLease,
    budget_epoch: u64,
    spec: RenderDelaySpec,
    newest_pts: Option<u64>,
    released: u64,
    released_bytes: u64,
    dropped: u64,
    budget_evicted: u64,
    allocation_failures: u64,
    last_budget_error: Option<String>,
    peak_frames: usize,
    peak_bytes: u64,
    buffered_bytes: u64,
}

impl<T> RenderDelayBuffer<T> {
    /// A buffer that holds nothing back until it is told otherwise.
    pub fn new(spec: RenderDelaySpec) -> Self {
        Self {
            queue: VecDeque::new(),
            lease: crate::memory_budget::BudgetLease::empty(),
            budget_epoch: crate::memory_budget::budget_config_epoch(),
            spec,
            newest_pts: None,
            released: 0,
            released_bytes: 0,
            dropped: 0,
            budget_evicted: 0,
            allocation_failures: 0,
            last_budget_error: None,
            peak_frames: 0,
            peak_bytes: 0,
            buffered_bytes: 0,
        }
    }

    fn slot_bytes(cap: usize) -> Option<u64> {
        (cap as u64).checked_mul(std::mem::size_of::<HeldFrame<T>>() as u64)
    }

    fn resident_bytes_for(buffered_bytes: u64, cap: usize) -> Option<u64> {
        buffered_bytes.checked_add(Self::slot_bytes(cap)?)
    }

    fn current_resident_bytes(&self) -> u64 {
        Self::resident_bytes_for(self.buffered_bytes, self.queue.capacity()).unwrap_or(u64::MAX)
    }

    fn available_for_this_lease(&self) -> u64 {
        let fresh = crate::memory_budget::measure_system();
        let mut ledger = crate::memory_budget::shared_ledger()
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        ledger.refresh_host_capacity(fresh);
        ledger.available_system_for_pinned(self.lease.reserved_bytes())
    }

    fn sync_lease_after_shrink(&mut self) {
        if self.queue.is_empty() && self.buffered_bytes == 0 {
            if self.queue.capacity() > 0 {
                self.queue = VecDeque::new();
            }
            self.lease.release();
            return;
        }
        let target = self.current_resident_bytes();
        if self.lease.resize("render_delay", target, false).is_err() {
            // Active budget was tightened below what remains resident.
            self.enforce_budget();
        }
    }

    /// Reconcile retained frames with the active R16 memory budget policy
    /// (for example after switching from Performance/YOLO to Standard or
    /// lowering `memory_budget.ceiling_bytes`).
    pub fn enforce_budget(&mut self) {
        self.budget_epoch = crate::memory_budget::budget_config_epoch();
        if crate::memory_budget::shared_mode().is_yolo() {
            self.lease.release();
            return;
        }
        if self.queue.is_empty() && self.buffered_bytes == 0 {
            self.queue = VecDeque::new();
            self.lease.release();
            return;
        }
        // Release and re-acquire so a tightened ceiling is always checked even
        // when our byte count did not change.
        self.lease.release();
        loop {
            let live = self.current_resident_bytes();
            if live == 0 {
                self.lease.release();
                return;
            }
            match self.lease.resize("render_delay", live, false) {
                Ok(()) => return,
                Err(err) => {
                    self.last_budget_error = Some(err);
                    if let Some(evicted) = self.queue.pop_front() {
                        self.buffered_bytes = self.buffered_bytes.saturating_sub(evicted.bytes);
                        self.dropped += 1;
                        self.budget_evicted += 1;
                        if self.queue.is_empty() {
                            self.queue = VecDeque::new();
                        }
                    } else {
                        self.queue = VecDeque::new();
                        self.buffered_bytes = 0;
                        self.lease.release();
                        return;
                    }
                }
            }
        }
    }

    /// The delay this buffer applies.
    pub fn spec(&self) -> &RenderDelaySpec {
        &self.spec
    }

    /// Change the delay while the buffer holds frames.
    ///
    /// The held frames stay: a shorter delay releases them sooner, a longer
    /// one holds them longer, and a delay that is switched off releases
    /// nothing because the holder stops consulting the buffer.
    pub fn set_spec(&mut self, spec: RenderDelaySpec) {
        self.spec = spec;
        if !spec.is_effective() {
            self.clear();
        } else if self.budget_epoch != crate::memory_budget::budget_config_epoch() {
            self.enforce_budget();
        }
    }

    /// Hold a frame back under the active R16 memory budget with truthful
    /// allocation-failure recovery.
    ///
    /// - Returns `Ok(false)` when `pts_ms` is not newer than the newest held
    ///   frame (deduplicating static/repeated pictures).
    /// - Returns `Ok(true)` when the frame is admitted (after evicting oldest
    ///   held frames if needed to remain within the Standard or Performance
    ///   budget).
    /// - Returns `Err(reason)` when the frame cannot fit in the active budget
    ///   even after eviction or when memory allocation fails; previously held
    ///   frames remain undisturbed.
    pub fn try_push(&mut self, pts_ms: u64, bytes: u64, payload: T) -> R<bool> {
        if self.budget_epoch != crate::memory_budget::budget_config_epoch() {
            self.enforce_budget();
        }
        if self.newest_pts.is_some_and(|newest| pts_ms <= newest) {
            return Ok(false);
        }
        let Some(next_buffered) = self.buffered_bytes.checked_add(bytes) else {
            let msg = "Render delay buffer byte count overflows memory accounting".to_owned();
            self.allocation_failures += 1;
            self.last_budget_error = Some(msg.clone());
            return Err(msg);
        };
        let growing = self.queue.len() == self.queue.capacity();
        let est_cap = if growing {
            self.queue
                .capacity()
                .checked_mul(2)
                .unwrap_or_else(|| self.queue.len().saturating_add(1))
                .max(self.queue.len().saturating_add(1))
        } else {
            self.queue.capacity()
        };
        let Some(est_total) = Self::resident_bytes_for(next_buffered, est_cap) else {
            let msg = "Render delay buffer resident size overflows memory accounting".to_owned();
            self.allocation_failures += 1;
            self.last_budget_error = Some(msg.clone());
            return Err(msg);
        };

        let prev_live = self.current_resident_bytes();
        let mut payload_opt = Some(payload);

        // Fast path: reserve estimated live resident bytes and try to push.
        let fast_err = match self.lease.resize("render_delay", est_total, false) {
            Ok(()) => {
                if let Err(err) = self.queue.try_reserve(1) {
                    let _ = self.lease.resize("render_delay", prev_live, false);
                    let msg = format!("Could not allocate render delay queue slot: {err}");
                    self.allocation_failures += 1;
                    self.last_budget_error = Some(msg.clone());
                    return Err(msg);
                }
                let item = payload_opt.take().expect("payload present");
                self.queue.push_back(HeldFrame {
                    pts_ms,
                    bytes,
                    payload: item,
                });
                let live_total = Self::resident_bytes_for(next_buffered, self.queue.capacity())
                    .unwrap_or(u64::MAX);
                match self.lease.resize("render_delay", live_total, false) {
                    Ok(()) => {
                        self.newest_pts = Some(pts_ms);
                        self.buffered_bytes = next_buffered;
                        self.peak_frames = self.peak_frames.max(self.queue.len());
                        self.peak_bytes = self.peak_bytes.max(self.buffered_bytes);
                        return Ok(true);
                    }
                    Err(err) => {
                        // Allocator rounded VecDeque capacity above est_cap and
                        // crossed the active ceiling; undo and fall through to
                        // eviction recovery.
                        if let Some(popped) = self.queue.pop_back() {
                            payload_opt = Some(popped.payload);
                        }
                        let _ = self.lease.resize("render_delay", prev_live, false);
                        err
                    }
                }
            }
            Err(err) => err,
        };

        // Recovery path (Standard/Performance budget reached): verify whether
        // this single frame can fit even after evicting oldest held frames so
        // an oversized frame never destroys already-resident pictures.
        let Some(min_one_frame) = Self::resident_bytes_for(bytes, 1) else {
            let msg = "Render delay frame size overflows memory accounting".to_owned();
            self.allocation_failures += 1;
            self.last_budget_error = Some(msg.clone());
            return Err(msg);
        };
        let max_avail = self.available_for_this_lease();
        if self.queue.is_empty() || min_one_frame > max_avail {
            self.allocation_failures += 1;
            self.last_budget_error = Some(fast_err.clone());
            return Err(fast_err);
        }

        // Evict oldest held frames until the incoming frame fits within the
        // measured memory budget.
        let mut last_err = fast_err;
        while let Some(evicted) = self.queue.pop_front() {
            self.buffered_bytes = self.buffered_bytes.saturating_sub(evicted.bytes);
            self.dropped += 1;
            self.budget_evicted += 1;
            drop(evicted);
            if self.queue.is_empty() {
                self.queue = VecDeque::new();
            }
            let Some(cand_buffered) = self.buffered_bytes.checked_add(bytes) else {
                self.sync_lease_after_shrink();
                let msg = "Render delay buffer byte count overflows memory accounting".to_owned();
                self.allocation_failures += 1;
                self.last_budget_error = Some(msg.clone());
                return Err(msg);
            };
            let cand_cap = if self.queue.len() == self.queue.capacity() {
                self.queue
                    .capacity()
                    .checked_mul(2)
                    .unwrap_or_else(|| self.queue.len().saturating_add(1))
                    .max(self.queue.len().saturating_add(1))
            } else {
                self.queue.capacity()
            };
            let cand_total =
                Self::resident_bytes_for(cand_buffered, cand_cap).unwrap_or(u64::MAX);
            // Release down before testing admission if we emptied the queue,
            // otherwise try resizing directly to cand_total.
            match self.lease.resize("render_delay", cand_total, false) {
                Ok(()) => {
                    if let Err(err) = self.queue.try_reserve(1) {
                        self.sync_lease_after_shrink();
                        let msg = format!("Could not allocate render delay queue slot: {err}");
                        self.allocation_failures += 1;
                        self.last_budget_error = Some(msg.clone());
                        return Err(msg);
                    }
                    let item = payload_opt.take().expect("payload present");
                    self.queue.push_back(HeldFrame {
                        pts_ms,
                        bytes,
                        payload: item,
                    });
                    let live_total =
                        Self::resident_bytes_for(cand_buffered, self.queue.capacity())
                            .unwrap_or(u64::MAX);
                    match self.lease.resize("render_delay", live_total, false) {
                        Ok(()) => {
                            self.newest_pts = Some(pts_ms);
                            self.buffered_bytes = cand_buffered;
                            self.peak_frames = self.peak_frames.max(self.queue.len());
                            self.peak_bytes = self.peak_bytes.max(self.buffered_bytes);
                            return Ok(true);
                        }
                        Err(err) => {
                            if let Some(popped) = self.queue.pop_back() {
                                payload_opt = Some(popped.payload);
                            }
                            last_err = err;
                        }
                    }
                }
                Err(err) => {
                    last_err = err;
                }
            }
        }

        // Queue is now empty; release its lease and report truthful failure.
        self.queue = VecDeque::new();
        self.buffered_bytes = 0;
        self.lease.release();
        self.allocation_failures += 1;
        self.last_budget_error = Some(last_err.clone());
        Err(last_err)
    }

    /// Hold a frame back. A frame that is not newer than the newest held one
    /// is refused: a source that keeps handing out its current picture does
    /// not fill the queue with copies of it.
    pub fn push(&mut self, pts_ms: u64, bytes: u64, payload: T) -> bool {
        self.try_push(pts_ms, bytes, payload).unwrap_or(false)
    }

    /// The frame that is due at `now_ms`, when one is due.
    ///
    /// The frames before it are stale - the clock has already passed them -
    /// so they are released with it and counted as dropped. A source that
    /// keeps up with the compositor releases exactly one frame per call.
    pub fn take_due(&mut self, now_ms: u64) -> Option<HeldFrame<T>> {
        if self.budget_epoch != crate::memory_budget::budget_config_epoch() {
            self.enforce_budget();
        }
        let delay = self.spec.effective_delay_ms();
        let due = self
            .queue
            .iter()
            .rposition(|held| held.pts_ms.saturating_add(delay) <= now_ms)?;
        let mut dropped = 0u64;
        for _ in 0..due {
            if let Some(stale) = self.queue.pop_front() {
                dropped += 1;
                self.buffered_bytes = self.buffered_bytes.saturating_sub(stale.bytes);
            }
        }
        self.dropped += dropped;
        let frame = self.queue.pop_front()?;
        self.buffered_bytes = self.buffered_bytes.saturating_sub(frame.bytes);
        self.released += 1;
        self.released_bytes = self.released_bytes.saturating_add(frame.bytes);
        self.sync_lease_after_shrink();
        Some(frame)
    }

    /// The frames waiting to be due.
    pub fn queued(&self) -> usize {
        self.queue.len()
    }

    /// The bytes waiting to be due.
    pub fn buffered_bytes(&self) -> u64 {
        self.buffered_bytes
    }

    /// The bytes currently pinned in the shared R16 residency ledger for this queue.
    pub fn reserved_bytes(&self) -> u64 {
        self.lease.reserved_bytes()
    }

    /// The most frames this buffer held at once.
    pub fn peak_frames(&self) -> usize {
        self.peak_frames
    }

    /// The most bytes this buffer held at once.
    pub fn peak_bytes(&self) -> u64 {
        self.peak_bytes
    }

    /// The frames released so far.
    pub fn released_frames(&self) -> u64 {
        self.released
    }

    /// The bytes released so far.
    pub fn released_bytes(&self) -> u64 {
        self.released_bytes
    }

    /// The frames released as stale or evicted under memory pressure.
    pub fn dropped_frames(&self) -> u64 {
        self.dropped
    }

    /// The frames evicted from the front of the queue to remain within the
    /// active R16 memory budget.
    pub fn budget_evicted_frames(&self) -> u64 {
        self.budget_evicted
    }

    /// The frames that could not be admitted due to memory-budget or allocator
    /// exhaustion.
    pub fn allocation_failures(&self) -> u64 {
        self.allocation_failures
    }

    /// The most recent truthful budget or allocation-failure message, if any.
    pub fn last_budget_error(&self) -> Option<&str> {
        self.last_budget_error.as_deref()
    }

    /// Release every held frame and start over.
    pub fn clear(&mut self) {
        self.queue = VecDeque::new();
        self.buffered_bytes = 0;
        self.newest_pts = None;
        self.lease.release();
    }
}

/// What one source's delay is doing right now.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RenderDelayReport {
    /// The source the report belongs to.
    pub source: String,
    /// The delay the source carries.
    pub spec: RenderDelaySpec,
    /// The frames waiting to be due.
    pub queued_frames: usize,
    /// The bytes waiting to be due.
    pub buffered_bytes: u64,
    /// The bytes pinned in the shared R16 residency ledger for this source.
    pub reserved_bytes: u64,
    /// The frames released so far.
    pub released_frames: u64,
    /// The frames released as stale or evicted under budget pressure.
    pub dropped_frames: u64,
    /// The frames evicted to stay inside the active R16 memory budget.
    pub budget_evicted_frames: u64,
    /// The frames refused due to budget or allocator failure.
    pub allocation_failures: u64,
    /// The most recent truthful budget or allocation-failure message, if any.
    pub last_budget_error: Option<String>,
}

impl RenderDelayReport {
    /// The report as the surfaces carry it.
    pub fn to_json(&self) -> Value {
        let mut out = self.spec.to_json();
        if let Some(map) = out.as_object_mut() {
            map.insert("source".into(), json!(self.source));
            map.insert("queued_frames".into(), json!(self.queued_frames));
            map.insert("buffered_bytes".into(), json!(self.buffered_bytes));
            map.insert("reserved_bytes".into(), json!(self.reserved_bytes));
            map.insert("released_frames".into(), json!(self.released_frames));
            map.insert("dropped_frames".into(), json!(self.dropped_frames));
            map.insert(
                "budget_evicted_frames".into(),
                json!(self.budget_evicted_frames),
            );
            map.insert(
                "allocation_failures".into(),
                json!(self.allocation_failures),
            );
            if let Some(error) = &self.last_budget_error {
                map.insert("last_budget_error".into(), json!(error));
            }
        }
        out
    }
}

/// The per-source delays a running capture applies.
///
/// The capture owns one of these and registers it, so a delay set while the
/// capture runs reaches the compositor on the next frame.
#[derive(Clone, Debug, Default)]
pub struct RenderDelayControl {
    default: RenderDelaySpec,
    specs: BTreeMap<String, RenderDelaySpec>,
    reports: Vec<RenderDelayReport>,
    generation: u64,
}

impl RenderDelayControl {
    /// A control that holds no delay.
    pub fn new() -> Self {
        Self::default()
    }

    /// The delay every source carries until it is given its own.
    pub fn default_spec(&self) -> &RenderDelaySpec {
        &self.default
    }

    /// Give every source a delay.
    pub fn set_default(&mut self, spec: RenderDelaySpec) {
        self.default = spec;
        self.generation = self.generation.wrapping_add(1);
    }

    /// The delay each source carries.
    pub fn specs(&self) -> &BTreeMap<String, RenderDelaySpec> {
        &self.specs
    }

    /// The delay one source carries, or the default when it has none of its
    /// own.
    pub fn spec(&self, source: &str) -> Option<&RenderDelaySpec> {
        self.specs.get(source).or(Some(&self.default))
    }

    /// The delay one source carries of its own, when it carries one.
    pub fn own_spec(&self, source: &str) -> Option<&RenderDelaySpec> {
        self.specs.get(source)
    }

    /// Give one source a delay.
    pub fn set(&mut self, source: &str, spec: RenderDelaySpec) {
        self.specs.insert(source.to_owned(), spec);
        self.generation = self.generation.wrapping_add(1);
    }

    /// Take a source's delay away. Answers whether there was one.
    pub fn clear(&mut self, source: &str) -> bool {
        let removed = self.specs.remove(source).is_some();
        if removed {
            self.generation = self.generation.wrapping_add(1);
        }
        removed
    }

    /// Take every delay away.
    pub fn clear_all(&mut self) {
        if self.specs.is_empty() && !self.default.is_effective() {
            return;
        }
        self.specs.clear();
        self.default = RenderDelaySpec::disabled();
        self.generation = self.generation.wrapping_add(1);
    }

    /// The counter that changes whenever the delays change, so a capture can
    /// skip the work of applying an unchanged set.
    pub fn generation(&self) -> u64 {
        self.generation
    }

    /// What every source's delay is doing right now, as the capture sees it.
    pub fn reports(&self) -> &[RenderDelayReport] {
        &self.reports
    }

    /// Keep the state of the running capture's delays up to date.
    pub fn set_reports(&mut self, reports: Vec<RenderDelayReport>) {
        self.reports = reports;
    }
}

static ACTIVE: OnceLock<Mutex<Option<Weak<Mutex<RenderDelayControl>>>>> = OnceLock::new();

fn active_slot() -> &'static Mutex<Option<Weak<Mutex<RenderDelayControl>>>> {
    ACTIVE.get_or_init(|| Mutex::new(None))
}

/// Publish a capture's control as the active one for in-process commands.
pub fn register_active(control: &Arc<Mutex<RenderDelayControl>>) {
    if let Ok(mut slot) = active_slot().lock() {
        *slot = Some(Arc::downgrade(control));
    }
}

/// Remove a control from the active slot when it is still the registered one.
pub fn clear_active(control: &Arc<Mutex<RenderDelayControl>>) {
    if let Ok(mut slot) = active_slot().lock() {
        let still_active = slot
            .as_ref()
            .and_then(Weak::upgrade)
            .is_some_and(|active| Arc::ptr_eq(&active, control));
        if still_active {
            *slot = None;
        }
    }
}

/// The active capture's control, when a capture is running in this process.
pub fn active_control() -> Option<Arc<Mutex<RenderDelayControl>>> {
    let slot = active_slot().lock().ok()?;
    slot.as_ref().and_then(Weak::upgrade)
}

/// Give the running capture a delay.
///
/// Without a source the delay becomes the one every source carries; with a
/// source it becomes that source's own delay. Answers whether a capture was
/// running to take it.
pub fn apply_to_active(source: Option<&str>, spec: RenderDelaySpec) -> bool {
    let Some(control) = active_control() else {
        return false;
    };
    let Ok(mut held) = control.lock() else {
        return false;
    };
    match source {
        Some(source) => {
            held.set(source, spec);
            true
        }
        None => {
            held.set_default(spec);
            true
        }
    }
}

/// Take a delay away from the running capture.
///
/// Without a source every delay goes; with a source only that source's
/// delay does. Answers whether a capture was running to take it.
pub fn clear_in_active(source: Option<&str>) -> bool {
    let Some(control) = active_control() else {
        return false;
    };
    let Ok(mut held) = control.lock() else {
        return false;
    };
    match source {
        Some(source) => {
            held.clear(source);
            true
        }
        None => {
            held.clear_all();
            true
        }
    }
}

/// The fields one source's override may carry.
const SOURCE_FIELDS: [&str; 6] = [
    "enabled",
    "delay_ms",
    "delay_frames",
    "unit",
    "frame_rate_num",
    "frame_rate_den",
];

/// Read one source's override from a saved object.
fn spec_from_object(source: &str, value: &Value) -> R<RenderDelaySpec> {
    let Some(map) = value.as_object() else {
        return Err(format!(
            "The render delay for {source} must be an object with the delay fields"
        ));
    };
    for key in map.keys() {
        if !SOURCE_FIELDS.contains(&key.as_str()) {
            return Err(format!(
                "Unknown render delay field {key:?} for {source}: use {}",
                SOURCE_FIELDS.join(", ")
            ));
        }
    }
    let mut spec = RenderDelaySpec::default();
    // An override exists to change the source's behaviour, so it applies
    // unless it says the delay is off.
    spec.enabled = true;
    if let Some(enabled) = map.get("enabled") {
        spec.enabled = enabled
            .as_bool()
            .ok_or_else(|| format!("The render delay enabled flag for {source} must be true or false"))?;
    }
    if let Some(delay_ms) = map.get("delay_ms") {
        spec.delay_ms = delay_ms
            .as_u64()
            .ok_or_else(|| format!("The render delay in milliseconds for {source} must be a whole number"))?;
    }
    if let Some(delay_frames) = map.get("delay_frames") {
        spec.delay_frames = delay_frames
            .as_u64()
            .ok_or_else(|| format!("The render delay in frames for {source} must be a whole number"))?;
    }
    if let Some(unit) = map.get("unit") {
        let raw = unit
            .as_str()
            .ok_or_else(|| format!("The render delay unit for {source} must be text"))?;
        spec.unit = DelayUnit::parse(raw)?;
    }
    if let Some(num) = map.get("frame_rate_num") {
        spec.frame_rate_num = u32::try_from(
            num.as_u64()
                .ok_or_else(|| format!("The frame rate numerator for {source} must be a whole number"))?,
        )
        .map_err(|_| format!("The frame rate numerator for {source} does not fit"))?;
    }
    if let Some(den) = map.get("frame_rate_den") {
        spec.frame_rate_den = u32::try_from(
            den.as_u64()
                .ok_or_else(|| format!("The frame rate denominator for {source} must be a whole number"))?,
        )
        .map_err(|_| format!("The frame rate denominator for {source} does not fit"))?;
    }
    spec.validate()?;
    Ok(spec)
}

/// Read the per-source overrides from a saved document.
///
/// The document maps a source id to the delay that source carries. Every
/// source in it overrides the default delay.
pub fn parse_sources_json(raw: &str) -> R<BTreeMap<String, RenderDelaySpec>> {
    let text = raw.trim();
    if text.is_empty() {
        return Ok(BTreeMap::new());
    }
    let value: Value = serde_json::from_str(text)
        .map_err(|e| format!("The render delay sources are not valid JSON: {e}"))?;
    parse_sources_value(&value)
}

/// Read the per-source overrides from a parsed document.
pub fn parse_sources_value(value: &Value) -> R<BTreeMap<String, RenderDelaySpec>> {
    let Some(map) = value.as_object() else {
        return Err("The render delay sources must be an object keyed by source id".into());
    };
    let mut out = BTreeMap::new();
    for (source, entry) in map {
        if source.trim().is_empty() {
            return Err("A render delay source id must not be empty".into());
        }
        out.insert(source.clone(), spec_from_object(source, entry)?);
    }
    Ok(out)
}

/// Refuse a saved per-source document the filter cannot read.
pub fn validate_sources_json(raw: &str) -> R<()> {
    parse_sources_json(raw).map(|_| ())
}

/// The per-source overrides as the settings registry carries them.
pub fn sources_to_json(specs: &BTreeMap<String, RenderDelaySpec>) -> Value {
    let mut map = Map::new();
    for (source, spec) in specs {
        let mut entry = Map::new();
        entry.insert("enabled".into(), json!(spec.enabled));
        entry.insert("delay_ms".into(), json!(spec.delay_ms));
        entry.insert("delay_frames".into(), json!(spec.delay_frames));
        entry.insert("unit".into(), json!(spec.unit.as_str()));
        entry.insert("frame_rate_num".into(), json!(spec.frame_rate_num));
        entry.insert("frame_rate_den".into(), json!(spec.frame_rate_den));
        map.insert(source.clone(), Value::Object(entry));
    }
    Value::Object(map)
}

/// The action a render delay request names.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RenderDelayAction {
    /// Give a source a delay, or every source the default one.
    Set,
    /// Take a source's delay away, or every delay away.
    Clear,
    /// Report the delays that are in force.
    Status,
    /// List the sources that carry a delay.
    List,
}

impl RenderDelayAction {
    /// The stable name the surfaces list.
    pub fn as_str(self) -> &'static str {
        match self {
            RenderDelayAction::Set => "set",
            RenderDelayAction::Clear => "clear",
            RenderDelayAction::Status => "status",
            RenderDelayAction::List => "list",
        }
    }

    /// Read an action from a requested or saved value.
    pub fn parse(raw: &str) -> R<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "set" => Ok(RenderDelayAction::Set),
            "clear" | "remove" => Ok(RenderDelayAction::Clear),
            "status" => Ok(RenderDelayAction::Status),
            "list" => Ok(RenderDelayAction::List),
            other => Err(format!(
                "Unknown render delay action {other:?}: use set, clear, status or list"
            )),
        }
    }
}

/// The fields one render delay request names.
///
/// A field the request leaves out keeps the value it had, so a request may
/// change one part of a delay and leave the rest alone.
#[derive(Clone, Debug, Default)]
pub struct RenderDelayRequest {
    /// The source the delay is for. Without one the request names the
    /// default every source carries.
    pub source: Option<String>,
    /// The delay in milliseconds.
    pub delay_ms: Option<u64>,
    /// The delay in frames.
    pub delay_frames: Option<u64>,
    /// The unit the delay is expressed in.
    pub unit: Option<DelayUnit>,
    /// Whether the delay applies.
    pub enabled: Option<bool>,
    /// The frame rate numerator used to convert a frame delay.
    pub frame_rate_num: Option<u32>,
    /// The frame rate denominator used to convert a frame delay.
    pub frame_rate_den: Option<u32>,
}

impl RenderDelayRequest {
    /// Read the request fields.
    pub fn from_value(value: &Value) -> R<Self> {
        let Some(map) = value.as_object() else {
            return Err("The render delay request must be an object".into());
        };
        let mut request = Self::default();
        for (key, entry) in map {
            if key == "action" {
                continue;
            }
            match key.as_str() {
                "source" => {
                    let source = entry
                        .as_str()
                        .ok_or("The render delay source must be text")?
                        .trim()
                        .to_owned();
                    request.source = if source.is_empty() { None } else { Some(source) };
                }
                "delay_ms" => {
                    request.delay_ms = Some(
                        entry
                            .as_u64()
                            .ok_or("The render delay in milliseconds must be a whole number")?,
                    );
                }
                "delay_frames" => {
                    request.delay_frames = Some(
                        entry
                            .as_u64()
                            .ok_or("The render delay in frames must be a whole number")?,
                    );
                }
                "unit" => {
                    let raw = entry
                        .as_str()
                        .ok_or("The render delay unit must be text")?;
                    request.unit = Some(DelayUnit::parse(raw)?);
                }
                "enabled" => {
                    request.enabled = Some(
                        entry
                            .as_bool()
                            .ok_or("The render delay enabled flag must be true or false")?,
                    );
                }
                "frame_rate_num" => {
                    request.frame_rate_num = Some(u32::try_from(
                        entry
                            .as_u64()
                            .ok_or("The render delay frame rate numerator must be a whole number")?,
                    )
                    .map_err(|_| "The render delay frame rate numerator does not fit")?);
                }
                "frame_rate_den" => {
                    request.frame_rate_den = Some(u32::try_from(
                        entry
                            .as_u64()
                            .ok_or("The render delay frame rate denominator must be a whole number")?,
                    )
                    .map_err(|_| "The render delay frame rate denominator does not fit")?);
                }
                other => {
                    return Err(format!(
                        "Unknown render delay field {other:?}: use source, delay_ms, delay_frames, unit, enabled, frame_rate_num or frame_rate_den"
                    ));
                }
            }
        }
        Ok(request)
    }

    /// The delay this request names, over the given delay.
    pub fn spec(&self, base: RenderDelaySpec) -> R<RenderDelaySpec> {
        let mut spec = base;
        if let Some(delay_ms) = self.delay_ms {
            spec.delay_ms = delay_ms;
        }
        if let Some(delay_frames) = self.delay_frames {
            spec.delay_frames = delay_frames;
        }
        if let Some(unit) = self.unit {
            spec.unit = unit;
        }
        if let Some(enabled) = self.enabled {
            spec.enabled = enabled;
        }
        if let Some(num) = self.frame_rate_num {
            spec.frame_rate_num = num;
        }
        if let Some(den) = self.frame_rate_den {
            spec.frame_rate_den = den;
        }
        spec.validate()?;
        Ok(spec)
    }
}

/// The fields one render delay request names, per action.
///
/// The command line, the served surface and the operations panel all read
/// this one list, so the panel can never offer a field the engine refuses.
/// An action nobody knows reads no field at all.
pub fn allowed_fields_for_action(action: &str) -> &'static [&'static str] {
    match RenderDelayAction::parse(action) {
        Ok(RenderDelayAction::Set) => &[
            "action",
            "source",
            "delay_ms",
            "delay_frames",
            "unit",
            "enabled",
            "frame_rate_num",
            "frame_rate_den",
        ],
        Ok(RenderDelayAction::Clear) => &["action", "source"],
        Ok(RenderDelayAction::Status) => &["action"],
        Ok(RenderDelayAction::List) => &["action"],
        Err(_) => &[],
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_millisecond_delay_is_the_delay_it_names() {
        let spec = RenderDelaySpec::milliseconds(250);
        assert_eq!(spec.effective_delay_ms(), 250);
        assert!(spec.is_effective());
    }

    #[test]
    fn a_frame_delay_converts_with_the_frame_rate() {
        let spec = RenderDelaySpec::frames(30, 30, 1);
        assert_eq!(spec.effective_delay_ms(), 1_000);
        let ntsc = RenderDelaySpec::frames(30, 30_000, 1_001);
        assert_eq!(ntsc.effective_delay_ms(), 1_001);
    }

    #[test]
    fn a_disabled_delay_holds_nothing_back() {
        let mut spec = RenderDelaySpec::milliseconds(500);
        spec.enabled = false;
        assert_eq!(spec.effective_delay_ms(), 0);
        assert!(!spec.is_effective());
    }

    #[test]
    fn a_frame_rate_of_zero_is_refused() {
        let mut spec = RenderDelaySpec::milliseconds(10);
        spec.frame_rate_num = 0;
        assert!(spec.validate().is_err());
    }

    #[test]
    fn the_queue_releases_a_frame_once_the_clock_passes_it() {
        let _budget_lock = crate::memory_budget::shared_budget_test_lock();
        let mut buffer = RenderDelayBuffer::new(RenderDelaySpec::milliseconds(100));
        assert!(buffer.push(0, 4, "first"));
        assert!(buffer.push(50, 4, "second"));
        assert!(buffer.push(100, 4, "third"));
        assert_eq!(buffer.queued(), 3);
        assert!(buffer.take_due(50).is_none());
        assert!(buffer.take_due(99).is_none());
        assert_eq!(buffer.take_due(100).map(|held| held.payload), Some("first"));
        assert_eq!(buffer.take_due(150).map(|held| held.payload), Some("second"));
        assert_eq!(buffer.take_due(200).map(|held| held.payload), Some("third"));
        assert_eq!(buffer.queued(), 0);
        assert_eq!(buffer.released_frames(), 3);
    }

    #[test]
    fn the_queue_refuses_a_frame_that_is_not_newer() {
        let _budget_lock = crate::memory_budget::shared_budget_test_lock();
        let mut buffer = RenderDelayBuffer::new(RenderDelaySpec::milliseconds(100));
        assert!(buffer.push(10, 4, "first"));
        assert!(!buffer.push(10, 4, "the same picture again"));
        assert!(!buffer.push(5, 4, "an older picture"));
        assert_eq!(buffer.queued(), 1);
    }

    #[test]
    fn the_queue_holds_only_the_frames_inside_the_delay_window() {
        let _budget_lock = crate::memory_budget::shared_budget_test_lock();
        let mut buffer = RenderDelayBuffer::new(RenderDelaySpec::milliseconds(100));
        for step in 0..10u64 {
            buffer.push(step * 50, 4, step);
        }
        assert_eq!(buffer.queued(), 10);
        assert_eq!(buffer.buffered_bytes(), 40);
        buffer.take_due(400);
        assert!(buffer.queued() < 10);
    }

    #[test]
    fn a_shorter_delay_releases_the_frames_it_now_covers() {
        let _budget_lock = crate::memory_budget::shared_budget_test_lock();
        let mut buffer = RenderDelayBuffer::new(RenderDelaySpec::milliseconds(500));
        buffer.push(0, 4, "first");
        buffer.push(100, 4, "second");
        assert!(buffer.take_due(400).is_none());
        buffer.set_spec(RenderDelaySpec::milliseconds(100));
        // The clock has passed both frames, so the newest one is the picture
        // that belongs on screen and the older one is stale.
        assert_eq!(buffer.take_due(400).map(|held| held.payload), Some("second"));
        assert_eq!(buffer.dropped_frames(), 1);
        assert_eq!(buffer.queued(), 0);
    }

    #[test]
    fn a_source_that_outruns_the_compositor_does_not_pile_up() {
        let _budget_lock = crate::memory_budget::shared_budget_test_lock();
        let mut buffer = RenderDelayBuffer::new(RenderDelaySpec::milliseconds(100));
        for step in 0..6u64 {
            buffer.push(step * 10, 4, step);
        }
        let released = buffer.take_due(500).map(|held| held.payload);
        assert_eq!(released, Some(5));
        assert_eq!(buffer.dropped_frames(), 5);
        assert_eq!(buffer.queued(), 0);
    }

    #[test]
    fn the_control_holds_a_delay_per_source() {
        let mut control = RenderDelayControl::new();
        assert_eq!(control.generation(), 0);
        control.set("camera:0", RenderDelaySpec::milliseconds(120));
        assert_eq!(control.generation(), 1);
        assert_eq!(
            control.spec("camera:0").map(|spec| spec.effective_delay_ms()),
            Some(120)
        );
        assert!(control.clear("camera:0"));
        assert!(!control.clear("camera:0"));
        assert_eq!(control.own_spec("camera:0"), None);
    }

    #[test]
    fn a_source_without_a_delay_of_its_own_carries_the_default() {
        let mut control = RenderDelayControl::new();
        control.set_default(RenderDelaySpec::milliseconds(80));
        assert_eq!(
            control.spec("camera:0").map(|spec| spec.effective_delay_ms()),
            Some(80)
        );
        control.set("camera:0", RenderDelaySpec::milliseconds(200));
        assert_eq!(
            control.spec("camera:0").map(|spec| spec.effective_delay_ms()),
            Some(200)
        );
        assert_eq!(
            control.spec("screen:0").map(|spec| spec.effective_delay_ms()),
            Some(80)
        );
    }

    #[test]
    fn the_running_capture_takes_the_delay_the_operation_gives_it() {
        let control = Arc::new(Mutex::new(RenderDelayControl::new()));
        register_active(&control);
        assert!(active_control().is_some(), "the control is published");
        assert!(
            apply_to_active(None, RenderDelaySpec::milliseconds(120)),
            "the running capture takes the default delay"
        );
        assert!(
            apply_to_active(Some("camera:0"), RenderDelaySpec::frames(3, 30, 1)),
            "the running capture takes the source's delay"
        );
        {
            let held = control.lock().expect("the control is readable");
            assert_eq!(
                held.default_spec().effective_delay_ms(),
                120,
                "the default delay reaches the capture"
            );
            assert_eq!(
                held.spec("camera:0").map(|spec| spec.effective_delay_ms()),
                Some(100),
                "the source's delay reaches the capture"
            );
        }
        assert!(
            clear_in_active(Some("camera:0")),
            "the running capture drops the source's delay"
        );
        assert_eq!(
            control
                .lock()
                .expect("the control is readable")
                .own_spec("camera:0"),
            None
        );
        clear_active(&control);
        assert!(active_control().is_none(), "the control is withdrawn");
        assert!(
            !apply_to_active(None, RenderDelaySpec::milliseconds(10)),
            "with no capture there is nothing to take the delay"
        );
    }

    #[test]
    fn the_saved_sources_document_is_read_and_refused() {
        let specs = parse_sources_json(
            r#"{"camera:0":{"delay_ms":120},"screen:0":{"unit":"frames","delay_frames":15}}"#,
        )
        .expect("the saved sources");
        assert_eq!(specs.len(), 2);
        assert_eq!(
            specs.get("camera:0").map(|spec| spec.effective_delay_ms()),
            Some(120)
        );
        assert_eq!(specs.get("screen:0").map(|spec| spec.unit), Some(DelayUnit::Frames));
        assert!(validate_sources_json(r#"{"camera:0":{"delay_ms":"soon"}}"#).is_err());
        assert!(validate_sources_json(r#"{"camera:0":{"unknown":1}}"#).is_err());
        assert!(validate_sources_json("[]").is_err());
        assert!(validate_sources_json("").is_ok());
    }

    #[test]
    fn the_saved_sources_document_round_trips() {
        let mut specs = BTreeMap::new();
        specs.insert("camera:0".to_owned(), RenderDelaySpec::milliseconds(120));
        let json = sources_to_json(&specs).to_string();
        let read = parse_sources_json(&json).expect("the round trip");
        assert_eq!(read.get("camera:0"), specs.get("camera:0"));
    }

    #[test]
    fn standard_budget_ceiling_is_enforced_by_the_holdback_queue() {
        use crate::memory_budget::{self, BudgetConfig, Ceiling, ResourceMode};
        struct Restore(BudgetConfig);
        impl Drop for Restore {
            fn drop(&mut self) {
                let _ = memory_budget::apply_shared_config(self.0);
            }
        }
        let _lock = crate::overrides::test_env_lock();
        let _budget_lock = memory_budget::shared_budget_test_lock();
        let _restore = Restore(memory_budget::shared_config());
        let _ = memory_budget::apply_shared_config(BudgetConfig {
            mode: ResourceMode::Standard,
            ceiling: Ceiling::Bytes(16 * 1024),
            reserve: None,
        });
        let mut buffer = RenderDelayBuffer::new(RenderDelaySpec::milliseconds(10_000));
        for step in 0..10u64 {
            let _ = buffer.push(step * 40, 4096, vec![step as u8; 4096]);
        }
        assert!(
            buffer.buffered_bytes() <= 16 * 1024,
            "Standard ceiling 16 KiB was bypassed: buffered {} bytes",
            buffer.buffered_bytes()
        );
        assert!(
            buffer.reserved_bytes() <= 16 * 1024 && buffer.reserved_bytes() >= buffer.buffered_bytes(),
            "ledger reservation {} must cover buffered {} within 16 KiB",
            buffer.reserved_bytes(),
            buffer.buffered_bytes()
        );
        assert!(
            buffer.budget_evicted_frames() > 0,
            "evictions under Standard ceiling must be reported truthfully"
        );
        let status = memory_budget::shared_status();
        assert!(
            status.resident_system >= buffer.buffered_bytes(),
            "shared residency ledger must account for queued frames: resident={} buffered={}",
            status.resident_system,
            buffer.buffered_bytes()
        );
        buffer.clear();
        assert_eq!(buffer.reserved_bytes(), 0);
    }

    #[test]
    fn oversized_frame_fails_truthfully_without_disturbing_held_frames() {
        use crate::memory_budget::{self, BudgetConfig, Ceiling, ResourceMode};
        struct Restore(BudgetConfig);
        impl Drop for Restore {
            fn drop(&mut self) {
                let _ = memory_budget::apply_shared_config(self.0);
            }
        }
        let _lock = crate::overrides::test_env_lock();
        let _budget_lock = memory_budget::shared_budget_test_lock();
        let _restore = Restore(memory_budget::shared_config());
        let _ = memory_budget::apply_shared_config(BudgetConfig {
            mode: ResourceMode::Standard,
            ceiling: Ceiling::Bytes(16 * 1024),
            reserve: None,
        });
        let mut buffer = RenderDelayBuffer::new(RenderDelaySpec::milliseconds(100));
        assert_eq!(buffer.try_push(0, 4096, 1u32), Ok(true));
        assert_eq!(buffer.try_push(40, 4096, 2u32), Ok(true));
        let err = buffer
            .try_push(80, 64 * 1024, 3u32)
            .expect_err("frame exceeding entire Standard ceiling must fail truthfully");
        assert!(
            err.contains("memory budget") || err.contains("resident memory"),
            "unexpected error: {err}"
        );
        assert_eq!(buffer.allocation_failures(), 1);
        assert!(buffer.last_budget_error().is_some());
        // Previously held frames remain completely intact.
        assert_eq!(buffer.queued(), 2);
        assert_eq!(buffer.take_due(100).map(|h| h.payload), Some(1));
        assert_eq!(buffer.take_due(140).map(|h| h.payload), Some(2));
        assert_eq!(buffer.reserved_bytes(), 0);
    }

    #[test]
    fn yolo_mode_lifts_software_caps_and_standard_switch_enforces_live_trim() {
        use crate::memory_budget::{self, BudgetConfig, Ceiling, ResourceMode};
        struct Restore(BudgetConfig);
        impl Drop for Restore {
            fn drop(&mut self) {
                let _ = memory_budget::apply_shared_config(self.0);
            }
        }
        let _lock = crate::overrides::test_env_lock();
        let _budget_lock = memory_budget::shared_budget_test_lock();
        let _restore = Restore(memory_budget::shared_config());
        let _ = memory_budget::apply_shared_config(BudgetConfig {
            mode: ResourceMode::Yolo,
            ceiling: Ceiling::Bytes(16 * 1024),
            reserve: None,
        });
        let mut buffer = RenderDelayBuffer::new(RenderDelaySpec::milliseconds(10_000));
        for step in 0..8u64 {
            assert_eq!(buffer.try_push(step * 40, 4096, step), Ok(true));
        }
        assert_eq!(buffer.queued(), 8, "YOLO must not cap or evict queued frames");
        assert_eq!(buffer.budget_evicted_frames(), 0);
        assert_eq!(buffer.reserved_bytes(), 0);

        // Switching back to Standard immediately trims held frames into budget.
        let _ = memory_budget::apply_shared_config(BudgetConfig {
            mode: ResourceMode::Standard,
            ceiling: Ceiling::Bytes(16 * 1024),
            reserve: None,
        });
        buffer.enforce_budget();
        assert!(
            buffer.reserved_bytes() <= 16 * 1024 && buffer.buffered_bytes() <= 16 * 1024,
            "switching to Standard must bring buffer within 16 KiB: reserved={} buffered={}",
            buffer.reserved_bytes(),
            buffer.buffered_bytes()
        );
        assert!(buffer.budget_evicted_frames() > 0);
        buffer.clear();
    }

    #[test]
    fn multiple_delayed_sources_share_one_standard_memory_budget() {
        use crate::memory_budget::{self, BudgetConfig, Ceiling, ResourceMode};
        struct Restore(BudgetConfig);
        impl Drop for Restore {
            fn drop(&mut self) {
                let _ = memory_budget::apply_shared_config(self.0);
            }
        }
        let _lock = crate::overrides::test_env_lock();
        let _budget_lock = memory_budget::shared_budget_test_lock();
        let _restore = Restore(memory_budget::shared_config());
        let ceiling = 24 * 1024;
        let _ = memory_budget::apply_shared_config(BudgetConfig {
            mode: ResourceMode::Standard,
            ceiling: Ceiling::Bytes(ceiling),
            reserve: None,
        });
        let mut first = RenderDelayBuffer::new(RenderDelaySpec::milliseconds(10_000));
        let mut second = RenderDelayBuffer::new(RenderDelaySpec::milliseconds(10_000));
        for step in 0..6u64 {
            let _ = first.try_push(step * 40, 4096, step);
            let _ = second.try_push(step * 40, 4096, step);
        }
        let combined = first.reserved_bytes() + second.reserved_bytes();
        assert!(
            combined <= ceiling,
            "combined delayed sources ({combined} B) must stay within shared ceiling ({ceiling} B)"
        );
        first.clear();
        second.clear();
    }

    #[test]
    fn spec_and_plan_budget_validation_respects_standard_performance_and_yolo() {
        use crate::memory_budget::{BudgetPolicy, MemoryCapacity, ResourceMode};
        const GIB: u64 = 1 << 30;
        let cap = MemoryCapacity::new(32 * GIB, 24 * GIB, 0, 0, false);
        let standard = BudgetPolicy::new(ResourceMode::Standard, cap); // 16 GiB
        let performance = BudgetPolicy::new(ResourceMode::Performance, cap); // 30 GiB
        let yolo = BudgetPolicy::new(ResourceMode::Yolo, cap); // Unbounded

        // 2000 frames at 10 MiB = 20 GiB: exceeds Standard (16 GiB), fits Performance (30 GiB), fits YOLO.
        let frame_bytes = 10 * (1 << 20);
        let spec = RenderDelaySpec::frames(2_000, 30, 1);
        assert!(spec.validate_against_budget(frame_bytes, 1, &standard).is_err());
        assert!(spec.validate_against_budget(frame_bytes, 1, &performance).is_ok());
        assert!(spec.validate_against_budget(frame_bytes, 1, &yolo).is_ok());

        // 4000 frames at 10 MiB = 40 GiB: exceeds both Standard and Performance, fits YOLO.
        let huge = RenderDelaySpec::frames(4_000, 30, 1);
        assert!(huge.validate_against_budget(frame_bytes, 1, &standard).is_err());
        assert!(huge.validate_against_budget(frame_bytes, 1, &performance).is_err());
        assert!(huge.validate_against_budget(frame_bytes, 1, &yolo).is_ok());
    }
}
