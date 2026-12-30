//! Studio audio mixer and DSP rack.
//!
//! A studio mixer is a signal path, not a list of settings. Sources arrive as
//! tracks, every track carries its own chain of processing, and the processed
//! tracks are routed into buses. The buses leave the rack as two mixes: the
//! monitor mix the engineer hears and the program mix the recorder takes. The
//! two are kept apart on purpose, so a cue can be heard without touching the
//! program.
//!
//! The chain on every track is fixed and ordered:
//!
//! 1. the sync offset, which places the source on the timeline;
//! 2. the parametric equalizer, with a configurable number of bands;
//! 3. the noise gate;
//! 4. the downward compressor;
//! 5. the sidechain duck, when the compressor carries a key.
//!
//! The routing matrix sends each track to any number of buses at any level,
//! either before the fader (a cue) or after it (the program). Every bus
//! belongs to the monitor mix or to the program mix, and the number of tracks
//! and buses is whatever the desk is given: nothing here counts them or
//! refuses them.
//!
//! Each of the two mixes carries its own limiter: a look-ahead limiter that
//! watches the true peak of the signal - the peak that falls between the
//! samples, which is where a lossy codec puts its overshoot - and holds the
//! signal under a ceiling. The same two mixes carry the loudness meters: the
//! integrated loudness over the whole programme, the momentary loudness over
//! the last four hundred milliseconds, and the short-term loudness over the
//! last three seconds, all three measured the way the recommendation
//! describes, with the K-weighting filters and the two-stage gate.
//!
//! Nothing here reaches outside the process. The maths is plain floating
//! point over the samples that are already in memory, the tracks are spread
//! across the cores the machine has, and the results are put back together in
//! a fixed order, so the same input always produces the same output.

use std::collections::VecDeque;
use std::fmt;
use std::thread;

/// How left/right placement shapes channel gains across stereo and
/// multichannel fields.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PanLaw {
    /// Linear left/right balance: unity at center (`0.0`), linearly attenuating
    /// the opposite side to zero at `-1.0` or `+1.0`.
    #[default]
    Balance,
    /// Constant-power trigonometric panning (`cos`/`sin`, `-3 dB` at center)
    /// preserving total acoustic power (`left^2 + right^2 = 1.0`).
    ConstantPower,
    /// Unity-centered cosine balance: `0 dB` at center (`0.0`) with a smooth
    /// cosine taper on the attenuated side.
    EqualPowerBalance,
}

impl PanLaw {
    pub const ALL: [PanLaw; 3] = [
        PanLaw::Balance,
        PanLaw::ConstantPower,
        PanLaw::EqualPowerBalance,
    ];

    pub fn parse(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "balance" | "linear" | "linear_balance" => Some(Self::Balance),
            "constant_power" | "constant-power" | "equal_power" | "equal-power" => {
                Some(Self::ConstantPower)
            }
            "equal_power_balance" | "equal-power-balance" | "cosine_balance" => {
                Some(Self::EqualPowerBalance)
            }
            _ => None,
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Balance => "balance",
            Self::ConstantPower => "constant_power",
            Self::EqualPowerBalance => "equal_power_balance",
        }
    }
}

/// Compute left and right channel gains for a pan/balance value in `[-1.0, 1.0]`
/// under the selected [`PanLaw`].
pub fn pan_gains(pan: f64, law: PanLaw) -> (f64, f64) {
    let pan = pan.clamp(-1.0, 1.0);
    match law {
        PanLaw::Balance => {
            if pan >= 0.0 {
                (1.0 - pan, 1.0)
            } else {
                (1.0, 1.0 + pan)
            }
        }
        PanLaw::ConstantPower => {
            let angle = (pan + 1.0) * std::f64::consts::FRAC_PI_4;
            (angle.cos(), angle.sin())
        }
        PanLaw::EqualPowerBalance => {
            if pan >= 0.0 {
                ((pan * std::f64::consts::FRAC_PI_2).cos(), 1.0)
            } else {
                (1.0, ((-pan) * std::f64::consts::FRAC_PI_2).cos())
            }
        }
    }
}

/// Spatial side of one channel inside an SMPTE/ITU layout.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ChannelSide {
    Left,
    Right,
    Center,
}

/// Classify a channel index within a `total_channels` frame so multichannel
/// balance and panning preserve center (`FC`) and `LFE` channels while moving
/// left/right surround pairs coherently.
pub fn channel_side(channel: usize, total_channels: usize) -> ChannelSide {
    match total_channels {
        0 | 1 => ChannelSide::Center,
        2 => if channel == 0 { ChannelSide::Left } else { ChannelSide::Right },
        3 => match channel {
            0 => ChannelSide::Left,
            1 => ChannelSide::Right,
            _ => ChannelSide::Center, // 2.1 LFE
        },
        4 => match channel {
            0 | 2 => ChannelSide::Left,  // 4.0 FL, BL
            1 | 3 => ChannelSide::Right, // 4.0 FR, BR
            _ => ChannelSide::Center,
        },
        5 => match channel {
            0 | 3 => ChannelSide::Left,  // 5.0 FL, BL
            1 | 4 => ChannelSide::Right, // 5.0 FR, BR
            _ => ChannelSide::Center,    // 5.0 FC
        },
        6 => match channel {
            0 | 4 => ChannelSide::Left,  // 5.1 FL, BL
            1 | 5 => ChannelSide::Right, // 5.1 FR, BR
            _ => ChannelSide::Center,    // 5.1 FC, LFE
        },
        7 => match channel {
            0 | 5 => ChannelSide::Left,  // 6.1 FL, SL
            1 | 6 => ChannelSide::Right, // 6.1 FR, SR
            _ => ChannelSide::Center,    // 6.1 FC, LFE, BC
        },
        8 => match channel {
            0 | 4 | 6 => ChannelSide::Left,  // 7.1 FL, BL, SL
            1 | 5 | 7 => ChannelSide::Right, // 7.1 FR, BR, SR
            _ => ChannelSide::Center,        // 7.1 FC, LFE
        },
        _ => match channel {
            0 => ChannelSide::Left,
            1 => ChannelSide::Right,
            2 | 3 => ChannelSide::Center,
            c if c % 2 == 0 => ChannelSide::Left,
            _ => ChannelSide::Right,
        },
    }
}

/// ITU-R BS.775 multichannel-aware fold of one interleaved frame to mono.
///
/// Stereo folds cleanly with `0.5 * (L + R)`, 5.1/7.1 preserve center (`-3 dB`)
/// and surround weights while excluding LFE from the mono fold, and layouts
/// above 8 channels average evenly without capping.
pub fn downmix_frame_to_mono(frame: &[f64]) -> f64 {
    const INV_SQRT_2: f64 = std::f64::consts::FRAC_1_SQRT_2;
    const HALF_INV_SQRT_2: f64 = 0.5 * std::f64::consts::FRAC_1_SQRT_2;
    match frame.len() {
        0 => 0.0,
        1 => frame[0],
        2 => 0.5 * (frame[0] + frame[1]),
        3 => 0.5 * (frame[0] + frame[1]), // 2.1: L, R, LFE
        4 => 0.5 * (frame[0] + frame[1]) + HALF_INV_SQRT_2 * (frame[2] + frame[3]),
        5 => {
            0.5 * (frame[0] + frame[1])
                + INV_SQRT_2 * frame[2]
                + HALF_INV_SQRT_2 * (frame[3] + frame[4])
        }
        6 => {
            0.5 * (frame[0] + frame[1])
                + INV_SQRT_2 * frame[2]
                + HALF_INV_SQRT_2 * (frame[4] + frame[5])
        }
        7 => {
            0.5 * (frame[0] + frame[1])
                + INV_SQRT_2 * frame[2]
                + HALF_INV_SQRT_2 * (frame[4] + 0.5 * (frame[5] + frame[6]))
        }
        8 => {
            0.5 * (frame[0] + frame[1])
                + INV_SQRT_2 * frame[2]
                + 0.25 * (frame[4] + frame[5] + frame[6] + frame[7])
        }
        n => frame.iter().sum::<f64>() / n as f64,
    }
}

/// Per-source balance, constant-power pan, mono downmix, and synchronization
/// offset settings shared by live capture, studio RPC/CLI, and file mixing.
#[derive(Clone, Copy, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct SourceBalanceSyncConfig {
    /// Left/right balance or pan position in `[-1.0, 1.0]` (`-1.0` hard left,
    /// `0.0` center, `+1.0` hard right).
    pub balance: f64,
    /// Pan law applied to stereo and multichannel left/right pairs.
    pub pan_law: PanLaw,
    /// Fold stereo or multichannel input to mono before panning into the bus.
    pub mono_downmix: bool,
    /// Synchronization offset in milliseconds (positive delays the source,
    /// negative advances it relative to video and zero-offset sources).
    pub sync_offset_ms: f64,
    /// Parameter transition smoothing time in milliseconds to eliminate clicks.
    pub smoothing_ms: f64,
}

impl Default for SourceBalanceSyncConfig {
    fn default() -> Self {
        Self {
            balance: 0.0,
            pan_law: PanLaw::Balance,
            mono_downmix: false,
            sync_offset_ms: 0.0,
            smoothing_ms: 10.0,
        }
    }
}

impl SourceBalanceSyncConfig {
    pub fn validate(&self) -> Result<(), String> {
        if !self.balance.is_finite() || !(-1.0..=1.0).contains(&self.balance) {
            return Err("balance must be a finite number between -1.0 and 1.0".to_owned());
        }
        if !self.sync_offset_ms.is_finite() {
            return Err("sync_offset_ms must be a finite number of milliseconds".to_owned());
        }
        if !self.smoothing_ms.is_finite() || self.smoothing_ms < 0.0 {
            return Err("smoothing_ms must be a finite non-negative number of milliseconds".to_owned());
        }
        Ok(())
    }

    pub fn is_identity(&self) -> bool {
        self.balance.abs() < 1e-9
            && matches!(self.pan_law, PanLaw::Balance | PanLaw::EqualPowerBalance)
            && !self.mono_downmix
            && self.sync_offset_ms.abs() < 1e-9
    }
}

/// Convert a set of arbitrary (positive or negative) per-source sync offsets
/// and a master offset into a single causal alignment offset plus non-negative
/// per-source internal delays so that every source lands at its exact
/// `master_offset_ms + source_offset_ms` relative to video and to every other
/// source in live capture.
pub fn compute_group_sync_delays(
    source_offsets_ms: &[f64],
    master_offset_ms: f64,
) -> (f64, Vec<f64>) {
    let base_offset_ms = source_offsets_ms
        .iter()
        .copied()
        .filter(|v| v.is_finite())
        .fold(0.0_f64, f64::min);
    let effective_master_align_ms = master_offset_ms + base_offset_ms;
    let causal_delays = source_offsets_ms
        .iter()
        .copied()
        .map(|off| {
            if off.is_finite() {
                (off - base_offset_ms).max(0.0)
            } else {
                0.0
            }
        })
        .collect();
    (effective_master_align_ms, causal_delays)
}

const DELAY_LINE_MARGIN_FRAMES: usize = 9;
const SYNC_DELAY_LEASE_SCOPE: &str = "studio_audio_mixer.sync_delay";

fn max_addressable_delay_frames() -> usize {
    (isize::MAX as usize / std::mem::size_of::<f64>()).saturating_sub(DELAY_LINE_MARGIN_FRAMES)
}

fn ceil_delay_frames_checked(delay_frames: f64) -> Result<usize, String> {
    if !delay_frames.is_finite() {
        return Err("Sync delay frame count must be finite".to_owned());
    }
    let clamped = delay_frames.max(0.0);
    let ceiled = clamped.ceil();
    let max_frames = max_addressable_delay_frames();
    if !ceiled.is_finite() || ceiled > max_frames as f64 {
        return Err(format!(
            "Sync delay ({clamped:.0} frames) overflows addressable delay-line capacity"
        ));
    }
    let frames = ceiled as usize;
    if frames > max_frames {
        return Err(format!(
            "Sync delay ({frames} frames) overflows addressable delay-line capacity"
        ));
    }
    Ok(frames)
}

/// Convert a non-negative delay in milliseconds at `sample_rate` Hz into
/// fractional frames, rejecting non-finite values and address-space overflows
/// without imposing an arbitrary fixed time cap.
pub fn sync_delay_frames_from_ms(delay_ms: f64, sample_rate: u32) -> Result<f64, String> {
    if !delay_ms.is_finite() {
        return Err("sync_offset_ms must be a finite number of milliseconds".to_owned());
    }
    let clamped = delay_ms.max(0.0);
    let sr = f64::from(sample_rate.max(1));
    let frames = clamped * 0.001 * sr;
    let _ = ceil_delay_frames_checked(frames)?;
    Ok(frames)
}

/// Estimate resident `f64` delay-line bytes required for a causal delay of
/// `delay_ms` milliseconds across `channels` at `sample_rate` Hz.
pub fn estimated_sync_delay_bytes(
    delay_ms: f64,
    sample_rate: u32,
    channels: usize,
) -> Result<u64, String> {
    let frames = sync_delay_frames_from_ms(delay_ms, sample_rate)?;
    if channels == 0 || frames <= 1e-9 {
        return Ok(0);
    }
    let base_frames = ceil_delay_frames_checked(frames)? as u64;
    let per_channel_elems = base_frames
        .checked_add(DELAY_LINE_MARGIN_FRAMES as u64)
        .ok_or_else(|| "Sync delay frame count overflows memory accounting".to_owned())?;
    let per_channel_bytes = per_channel_elems
        .checked_mul(std::mem::size_of::<f64>() as u64)
        .ok_or_else(|| "Sync delay byte count overflows memory accounting".to_owned())?;
    per_channel_bytes
        .checked_mul(channels as u64)
        .ok_or_else(|| "Multichannel sync delay byte count overflows memory accounting".to_owned())
}

/// Estimate resident `i16` prepend buffer bytes required by a positive live
/// timeline alignment shift of `offset_ms` milliseconds at `sample_rate` Hz.
pub fn estimated_timeline_prepend_bytes(
    offset_ms: f64,
    sample_rate: u32,
    channels: usize,
) -> Result<u64, String> {
    if !offset_ms.is_finite() {
        return Err("sync_offset_ms must be a finite number of milliseconds".to_owned());
    }
    let sr = f64::from(sample_rate.max(1));
    let shifted = (offset_ms * 0.001 * sr).round();
    let max_i16_frames = isize::MAX as usize / std::mem::size_of::<i16>();
    if !shifted.is_finite() || shifted.abs() > max_i16_frames as f64 {
        return Err(format!(
            "Sync offset ({offset_ms} ms at {sample_rate} Hz) overflows addressable timeline frame count"
        ));
    }
    if shifted <= 0.0 || channels == 0 {
        return Ok(0);
    }
    let frames = shifted as u64;
    frames
        .checked_mul(channels as u64)
        .and_then(|samples| samples.checked_mul(std::mem::size_of::<i16>() as u64))
        .ok_or_else(|| "Timeline sync prepend buffer overflows memory accounting".to_owned())
}

/// Validate a single causal sync delay against the active R16 memory policy.
///
/// Standard and Performance modes enforce the active memory ceiling without
/// any arbitrary fixed millisecond cap; YOLO mode lifts software budget caps
/// while still rejecting arithmetic and address-space overflows.
pub fn validate_sync_delay_against_budget(
    delay_ms: f64,
    sample_rate: u32,
    channels: usize,
    policy: &crate::memory_budget::BudgetPolicy,
) -> Result<u64, String> {
    let bytes = estimated_sync_delay_bytes(delay_ms, sample_rate, channels)?;
    if bytes == 0 || policy.mode.is_yolo() || !policy.bounded() {
        return Ok(bytes);
    }
    let ceiling = policy.system_ceiling();
    if bytes > ceiling {
        return Err(format!(
            "Sync offset delay ({delay_ms} ms at {sample_rate} Hz, {channels} ch) requires {bytes} bytes of resident delay history, exceeding the active {} memory budget ceiling ({ceiling} bytes); reduce sync_offset_ms, raise memory_budget.ceiling_bytes, or switch to Performance or YOLO mode",
            policy.mode.label()
        ));
    }
    Ok(bytes)
}

/// Validate a full live capture sync-offset group (per-source offsets plus
/// master offset) against the active R16 memory policy.
pub fn validate_sync_delay_group_against_budget(
    source_offsets_ms: &[f64],
    master_offset_ms: f64,
    sample_rate: u32,
    channels: usize,
    policy: &crate::memory_budget::BudgetPolicy,
) -> Result<u64, String> {
    if !master_offset_ms.is_finite() {
        return Err("Master sync_offset_ms must be a finite number of milliseconds".to_owned());
    }
    for &offset in source_offsets_ms {
        if !offset.is_finite() {
            return Err("Source sync_offset_ms must be a finite number of milliseconds".to_owned());
        }
    }
    let (effective_master_align_ms, causal_delays) =
        compute_group_sync_delays(source_offsets_ms, master_offset_ms);
    if !effective_master_align_ms.is_finite() {
        return Err("Combined sync offset overflows finite milliseconds".to_owned());
    }
    let mut total_bytes =
        estimated_timeline_prepend_bytes(effective_master_align_ms, sample_rate, channels)?;
    for causal_ms in causal_delays {
        let source_bytes = estimated_sync_delay_bytes(causal_ms, sample_rate, channels)?;
        total_bytes = total_bytes.checked_add(source_bytes).ok_or_else(|| {
            "Combined capture sync delay buffers overflow memory accounting".to_owned()
        })?;
    }
    if total_bytes == 0 || policy.mode.is_yolo() || !policy.bounded() {
        return Ok(total_bytes);
    }
    let ceiling = policy.system_ceiling();
    if total_bytes > ceiling {
        return Err(format!(
            "Configured audio sync offsets require an estimated {total_bytes} bytes of resident delay memory at {sample_rate} Hz ({channels} ch), exceeding the active {} memory budget ceiling ({ceiling} bytes); reduce sync_offset_ms, raise memory_budget.ceiling_bytes, or switch to Performance or YOLO mode",
            policy.mode.label()
        ));
    }
    Ok(total_bytes)
}

/// Continuous fractional delay line with smooth raised-cosine dual-tap
/// crossfading when delay changes at runtime.
///
/// Resident ring-buffer memory is pinned in the shared R16 residency ledger via
/// [`crate::memory_budget::BudgetLease`] and grown exclusively via fallible
/// allocation so over-budget or unallocatable sync offsets return a scoped
/// error without disturbing existing state.
#[derive(Debug)]
struct SyncDelayLine {
    // Declared before `lease` so ring buffers release heap memory before
    // dropping their ledger reservation.
    history: Vec<VecDeque<f64>>,
    lease: crate::memory_budget::BudgetLease,
    budget_epoch: u64,
    current_delay: f64,
    fade_from_delay: f64,
    fade_to_delay: f64,
    fade_pos: usize,
    fade_len: usize,
    initialized: bool,
}

impl SyncDelayLine {
    fn new(channels: usize) -> Self {
        let ch = channels.max(1);
        Self {
            history: (0..ch).map(|_| VecDeque::new()).collect(),
            lease: crate::memory_budget::BudgetLease::empty(),
            budget_epoch: crate::memory_budget::budget_config_epoch(),
            current_delay: 0.0,
            fade_from_delay: 0.0,
            fade_to_delay: 0.0,
            fade_pos: 0,
            fade_len: 0,
            initialized: false,
        }
    }

    fn ensure_channels(&mut self, channels: usize) {
        let ch = channels.max(1);
        if self.history.len() != ch {
            self.history = (0..ch).map(|_| VecDeque::new()).collect();
            self.lease.release();
            self.budget_epoch = crate::memory_budget::budget_config_epoch();
            self.current_delay = 0.0;
            self.fade_from_delay = 0.0;
            self.fade_to_delay = 0.0;
            self.initialized = false;
            self.fade_len = 0;
            self.fade_pos = 0;
        }
    }

    fn live_bytes(&self) -> Result<u64, String> {
        let elem_bytes = std::mem::size_of::<f64>() as u64;
        let mut total = 0u64;
        for ring in &self.history {
            let cap_bytes = (ring.capacity() as u64)
                .checked_mul(elem_bytes)
                .ok_or_else(|| "Sync delay ring capacity overflows memory accounting".to_owned())?;
            total = total
                .checked_add(cap_bytes)
                .ok_or_else(|| "Sync delay live bytes overflow memory accounting".to_owned())?;
        }
        Ok(total)
    }

    fn reserved_bytes(&self) -> u64 {
        self.lease.reserved_bytes()
    }

    fn active_target(&self) -> f64 {
        if self.fade_len > 0 && self.fade_pos < self.fade_len {
            self.fade_to_delay
        } else {
            self.current_delay
        }
    }

    fn sync_lease_best_effort(&mut self) {
        if let Ok(live) = self.live_bytes() {
            let _ = self.lease.resize(SYNC_DELAY_LEASE_SCOPE, live, false);
        }
        self.budget_epoch = crate::memory_budget::budget_config_epoch();
    }

    fn check_policy_if_epoch_changed(&mut self, bytes: u64) -> Result<(), String> {
        let current_epoch = crate::memory_budget::budget_config_epoch();
        if self.budget_epoch == current_epoch {
            return Ok(());
        }
        if bytes > 0 && !crate::memory_budget::effective_config().mode.is_yolo() {
            let policy = crate::memory_budget::effective_config()
                .to_policy(crate::memory_budget::measure_system());
            if policy.bounded() && bytes > policy.system_ceiling() {
                return Err(format!(
                    "{SYNC_DELAY_LEASE_SCOPE} needs {bytes} bytes of resident memory and the active {} memory budget allows {}",
                    policy.mode.label(),
                    policy.system_ceiling()
                ));
            }
        }
        if bytes != self.lease.reserved_bytes() || crate::memory_budget::effective_config().mode.is_yolo() {
            self.lease.resize(SYNC_DELAY_LEASE_SCOPE, bytes, false)?;
        }
        self.budget_epoch = current_epoch;
        Ok(())
    }

    fn reserve_rings_for(&mut self, reserve_cap: usize) -> Result<(), String> {
        let elem_bytes = std::mem::size_of::<f64>() as u64;
        let mut est_bytes = 0u64;
        for ring in &self.history {
            let target_cap = ring.capacity().max(reserve_cap);
            let ring_bytes = (target_cap as u64)
                .checked_mul(elem_bytes)
                .ok_or_else(|| "Sync delay byte count overflows memory accounting".to_owned())?;
            est_bytes = est_bytes
                .checked_add(ring_bytes)
                .ok_or_else(|| "Sync delay byte count overflows memory accounting".to_owned())?;
        }

        // Enforce active R16 memory policy BEFORE touching any ring buffer.
        self.check_policy_if_epoch_changed(est_bytes)?;
        self.lease.resize(SYNC_DELAY_LEASE_SCOPE, est_bytes, false)?;

        let prev_lens: Vec<usize> = self.history.iter().map(VecDeque::len).collect();
        for (idx, ring) in self.history.iter_mut().enumerate() {
            if ring.capacity() < reserve_cap {
                let additional = reserve_cap.saturating_sub(ring.len());
                if let Err(err) = ring.try_reserve_exact(additional) {
                    // Roll back any rings grown earlier in this loop so failed
                    // allocation leaves no lingering memory and keeps prior state.
                    for (rollback_idx, prev_len) in prev_lens.iter().copied().enumerate().take(idx + 1) {
                        self.history[rollback_idx].shrink_to(prev_len);
                    }
                    self.sync_lease_best_effort();
                    return Err(format!(
                        "Could not allocate sync delay buffer ({est_bytes} bytes): {err}"
                    ));
                }
            }
        }

        // Reconcile the lease against actual live allocator capacity (for example
        // VecDeque's power-of-two rounding) and roll back cleanly if live capacity
        // exceeds the active budget.
        let actual_live_bytes = match self.live_bytes() {
            Ok(bytes) => bytes,
            Err(err) => {
                for (rollback_idx, prev_len) in prev_lens.iter().copied().enumerate() {
                    self.history[rollback_idx].shrink_to(prev_len);
                }
                self.sync_lease_best_effort();
                return Err(err);
            }
        };
        if let Err(err) = self
            .lease
            .resize(SYNC_DELAY_LEASE_SCOPE, actual_live_bytes, false)
        {
            for (rollback_idx, prev_len) in prev_lens.iter().copied().enumerate() {
                self.history[rollback_idx].shrink_to(prev_len);
            }
            self.sync_lease_best_effort();
            return Err(err);
        }
        self.budget_epoch = crate::memory_budget::budget_config_epoch();
        Ok(())
    }

    fn shrink_if_oversized(&mut self, keep: usize) {
        let shrink_threshold = keep.saturating_mul(2).saturating_add(64);
        let mut shrank = false;
        for ring in &mut self.history {
            if ring.capacity() > shrink_threshold {
                ring.shrink_to(keep.saturating_add(1));
                shrank = true;
            }
        }
        if shrank {
            self.sync_lease_best_effort();
        }
    }

    fn set_target(&mut self, target_delay_frames: f64, smoothing_frames: usize) -> Result<(), String> {
        let target_ceil = ceil_delay_frames_checked(target_delay_frames)?;
        let target = target_delay_frames.max(0.0);
        if !self.initialized {
            let prefill = target_ceil
                .checked_add(4)
                .ok_or_else(|| "Sync delay prefill overflows addressable capacity".to_owned())?;
            let reserve_cap = target_ceil
                .checked_add(DELAY_LINE_MARGIN_FRAMES)
                .ok_or_else(|| "Sync delay capacity overflows addressable capacity".to_owned())?;
            self.reserve_rings_for(reserve_cap)?;
            for ring in &mut self.history {
                ring.clear();
                ring.resize(prefill, 0.0);
            }
            self.current_delay = target;
            self.fade_from_delay = target;
            self.fade_to_delay = target;
            self.fade_pos = 0;
            self.fade_len = 0;
            self.initialized = true;
            return Ok(());
        }
        if (target - self.active_target()).abs() <= 1e-6 {
            let live = self.live_bytes()?;
            self.check_policy_if_epoch_changed(live)?;
            return Ok(());
        }
        if smoothing_frames <= 1 {
            let need = target_ceil
                .checked_add(4)
                .ok_or_else(|| "Sync delay prefill overflows addressable capacity".to_owned())?;
            let reserve_cap = target_ceil
                .checked_add(DELAY_LINE_MARGIN_FRAMES)
                .ok_or_else(|| "Sync delay capacity overflows addressable capacity".to_owned())?;
            self.reserve_rings_for(reserve_cap)?;
            for ring in &mut self.history {
                while ring.len() < need {
                    ring.push_front(0.0);
                }
                let keep = target_ceil.saturating_add(8);
                while ring.len() > keep {
                    ring.pop_front();
                }
            }
            self.current_delay = target;
            self.fade_from_delay = target;
            self.fade_to_delay = target;
            self.fade_pos = 0;
            self.fade_len = 0;
            self.shrink_if_oversized(target_ceil.saturating_add(8));
            return Ok(());
        }
        let start_delay = if self.fade_len > 0 && self.fade_pos < self.fade_len {
            let t = self.fade_pos as f64 / self.fade_len as f64;
            self.fade_from_delay + (self.fade_to_delay - self.fade_from_delay) * t
        } else {
            self.current_delay
        };
        let max_ceil = ceil_delay_frames_checked(start_delay.max(target))?;
        let max_need = max_ceil
            .checked_add(4)
            .ok_or_else(|| "Sync delay crossfade buffer overflows addressable capacity".to_owned())?;
        let reserve_cap = max_ceil
            .checked_add(DELAY_LINE_MARGIN_FRAMES)
            .ok_or_else(|| "Sync delay crossfade capacity overflows addressable capacity".to_owned())?;
        self.reserve_rings_for(reserve_cap)?;
        for ring in &mut self.history {
            while ring.len() < max_need {
                ring.push_front(0.0);
            }
        }
        self.fade_from_delay = start_delay;
        self.fade_to_delay = target;
        self.fade_pos = 0;
        self.fade_len = smoothing_frames;
        Ok(())
    }

    fn read_tap(ring: &VecDeque<f64>, delay: f64) -> f64 {
        let len = ring.len();
        if len == 0 {
            return 0.0;
        }
        if delay <= 1e-9 {
            return ring[len - 1];
        }
        let pos = (len - 1) as f64 - delay;
        if pos < 0.0 {
            return 0.0;
        }
        let base = pos.floor() as isize;
        let frac = pos - base as f64;
        if frac <= 1e-9 {
            return ring.get(base as usize).copied().unwrap_or(0.0);
        }
        let at = |idx: isize| -> f64 {
            if idx < 0 || idx as usize >= len {
                0.0
            } else {
                ring[idx as usize]
            }
        };
        let p0 = at(base - 1);
        let p1 = at(base);
        let p2 = at(base + 1);
        let p3 = at(base + 2);
        0.5 * ((2.0 * p1)
            + (-p0 + p2) * frac
            + (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3) * frac * frac
            + (-p0 + 3.0 * p1 - 3.0 * p2 + p3) * frac * frac * frac)
    }

    fn process_frame(&mut self, frame: &mut [f64]) {
        let ch = frame.len().min(self.history.len());
        let fading = self.fade_len > 0 && self.fade_pos < self.fade_len;
        let alpha = if fading {
            let t = (self.fade_pos + 1) as f64 / self.fade_len as f64;
            0.5 * (1.0 - (std::f64::consts::PI * t).cos())
        } else {
            0.0
        };
        let keep = if fading {
            (self.fade_from_delay.max(self.fade_to_delay).ceil() as usize).saturating_add(8)
        } else {
            (self.current_delay.ceil() as usize).saturating_add(8)
        };
        for c in 0..ch {
            let ring = &mut self.history[c];
            ring.push_back(frame[c]);
            let y = if fading {
                let a = Self::read_tap(ring, self.fade_from_delay);
                let b = Self::read_tap(ring, self.fade_to_delay);
                (1.0 - alpha) * a + alpha * b
            } else {
                Self::read_tap(ring, self.current_delay)
            };
            frame[c] = y;
            while ring.len() > keep {
                ring.pop_front();
            }
        }
        if fading {
            self.fade_pos += 1;
            if self.fade_pos >= self.fade_len {
                self.current_delay = self.fade_to_delay;
                self.fade_pos = 0;
                self.fade_len = 0;
                let final_keep = (self.current_delay.ceil() as usize).saturating_add(8);
                for ring in &mut self.history {
                    while ring.len() > final_keep {
                        ring.pop_front();
                    }
                }
                self.shrink_if_oversized(final_keep);
            }
        }
    }

    fn held_delay_frames(&self) -> usize {
        self.active_target().round().max(0.0) as usize
    }
}

/// Stateful per-source real-time processor for click-free left/right balance,
/// constant-power panning, multichannel-aware mono downmix, and continuous
/// per-source synchronization delay.
#[derive(Debug)]
pub struct SourceBalanceSyncProcessor {
    sample_rate: u32,
    channels: usize,
    initialized: bool,
    current_left: f64,
    current_right: f64,
    current_mono: f64,
    delay: SyncDelayLine,
}

impl SourceBalanceSyncProcessor {
    pub fn new(
        channels: usize,
        sample_rate: u32,
        initial: SourceBalanceSyncConfig,
    ) -> Result<Self, String> {
        initial.validate()?;
        let ch = channels.max(1);
        let sr = sample_rate.max(1);
        let (left, right) = pan_gains(initial.balance, initial.pan_law);
        let mono = if initial.mono_downmix { 1.0 } else { 0.0 };
        let mut delay = SyncDelayLine::new(ch);
        let init_delay = sync_delay_frames_from_ms(initial.sync_offset_ms, sr)?;
        delay.set_target(init_delay, 0)?;
        Ok(Self {
            sample_rate: sr,
            channels: ch,
            initialized: true,
            current_left: left,
            current_right: right,
            current_mono: mono,
            delay,
        })
    }

    /// Reconfigure sample rate or channel count if the incoming stream format changes.
    fn ensure_format(&mut self, channels: usize, sample_rate: u32, target: SourceBalanceSyncConfig) {
        let ch = channels.max(1);
        let sr = sample_rate.max(1);
        if self.channels != ch || self.sample_rate != sr {
            self.channels = ch;
            self.sample_rate = sr;
            self.delay.ensure_channels(ch);
        }
        if !self.initialized {
            let (l, r) = pan_gains(target.balance, target.pan_law);
            self.current_left = l;
            self.current_right = r;
            self.current_mono = if target.mono_downmix { 1.0 } else { 0.0 };
            self.initialized = true;
        }
    }

    /// Process interleaved `f64` multichannel samples in place with smooth
    /// transitions toward `target` and causal delay `target_delay_ms >= 0.0`.
    pub fn process_interleaved_f64(
        &mut self,
        samples: &mut [f64],
        channels: usize,
        sample_rate: u32,
        target: SourceBalanceSyncConfig,
        target_delay_ms: f64,
    ) -> Result<(), String> {
        target.validate()?;
        let ch = channels.max(1);
        let sr_u32 = sample_rate.max(1);
        let sr = f64::from(sr_u32);
        let smooth_f = (target.smoothing_ms.max(0.0) * 0.001 * sr).round();
        let smooth_frames = if !smooth_f.is_finite() || smooth_f >= usize::MAX as f64 {
            usize::MAX
        } else {
            smooth_f.max(0.0) as usize
        };
        let delay_frames = sync_delay_frames_from_ms(target_delay_ms, sr_u32)?;
        if samples.len() < ch {
            self.ensure_format(ch, sr_u32, target);
            self.delay.set_target(delay_frames, smooth_frames)?;
            return Ok(());
        }
        self.ensure_format(ch, sr_u32, target);
        self.delay.set_target(delay_frames, smooth_frames)?;

        let (target_left, target_right) = pan_gains(target.balance, target.pan_law);
        let target_mono = if target.mono_downmix { 1.0 } else { 0.0 };
        let step = if smooth_frames <= 1 {
            1.0
        } else {
            1.0 / smooth_frames as f64
        };
        let dl = (target_left - self.current_left) * step;
        let dr = (target_right - self.current_right) * step;
        let dm = (target_mono - self.current_mono) * step;
        let ramp_limit = smooth_frames.max(1);
        let mut ramp_step = 0usize;
        let mut scratch = vec![0.0f64; ch];

        let need_delay =
            self.delay.held_delay_frames() > 0 || self.delay.fade_len > 0 || delay_frames > 1e-9;

        for frame in samples.chunks_exact_mut(ch) {
            if need_delay {
                self.delay.process_frame(frame);
            } else if self.delay.initialized {
                // Keep the delay line history warm so a subsequent runtime
                // increase in sync_offset_ms crossfades from real audio
                // instead of zeros.
                for c in 0..ch {
                    let ring = &mut self.delay.history[c];
                    ring.push_back(frame[c]);
                    while ring.len() > 8 {
                        ring.pop_front();
                    }
                }
            }

            if ramp_step < ramp_limit {
                if smooth_frames <= 1 || ramp_step + 1 >= ramp_limit {
                    self.current_left = target_left;
                    self.current_right = target_right;
                    self.current_mono = target_mono;
                } else {
                    self.current_left += dl;
                    self.current_right += dr;
                    self.current_mono += dm;
                }
                ramp_step += 1;
            }

            let left = self.current_left;
            let right = self.current_right;
            let mono_blend = self.current_mono;

            if mono_blend <= 1e-9 {
                for c in 0..ch {
                    let g = match channel_side(c, ch) {
                        ChannelSide::Left => left,
                        ChannelSide::Right => right,
                        ChannelSide::Center => 1.0,
                    };
                    frame[c] *= g;
                }
            } else {
                scratch.copy_from_slice(frame);
                let mono = downmix_frame_to_mono(&scratch);
                let dry = 1.0 - mono_blend;
                if ch == 1 {
                    frame[0] = scratch[0];
                } else {
                    for c in 0..ch {
                        let dry_gain = match channel_side(c, ch) {
                            ChannelSide::Left => left,
                            ChannelSide::Right => right,
                            ChannelSide::Center => 1.0,
                        };
                        let wet = match c {
                            0 => mono * left,
                            1 => mono * right,
                            _ => 0.0,
                        };
                        frame[c] = dry * (scratch[c] * dry_gain) + mono_blend * wet;
                    }
                }
            }
        }
        if !need_delay {
            self.delay.shrink_if_oversized(8);
        }
        Ok(())
    }

    /// Process interleaved `i16` multichannel PCM in place using full `f64`
    /// internal precision.
    pub fn process_interleaved_i16(
        &mut self,
        samples: &mut [i16],
        channels: usize,
        sample_rate: u32,
        target: SourceBalanceSyncConfig,
        target_delay_ms: f64,
    ) -> Result<(), String> {
        let ch = channels.max(1);
        let usable = (samples.len() / ch) * ch;
        if usable == 0 {
            let mut empty = [];
            return self.process_interleaved_f64(&mut empty, ch, sample_rate, target, target_delay_ms);
        }
        let mut buf = Vec::new();
        buf.try_reserve_exact(usable)
            .map_err(|err| format!("Could not allocate audio balance scratch buffer: {err}"))?;
        buf.extend(samples[..usable].iter().map(|&s| f64::from(s)));
        self.process_interleaved_f64(&mut buf, ch, sample_rate, target, target_delay_ms)?;
        for (dst, &val) in samples[..usable].iter_mut().zip(buf.iter()) {
            *dst = val.round().clamp(-32768.0, 32767.0) as i16;
        }
        Ok(())
    }

    /// Number of delayed frames currently buffered in this source's delay line.
    pub fn held_delay_frames(&self) -> usize {
        self.delay.held_delay_frames()
    }

    /// Bytes currently reserved in the shared R16 residency ledger by this
    /// processor's delay line.
    pub fn reserved_delay_bytes(&self) -> u64 {
        self.delay.reserved_bytes()
    }

    /// Drain `frames` of remaining buffered tail by feeding silence.
    pub fn drain_interleaved_f64(
        &mut self,
        frames: usize,
        target: SourceBalanceSyncConfig,
        target_delay_ms: f64,
    ) -> Result<Vec<f64>, String> {
        let total = frames
            .checked_mul(self.channels)
            .ok_or_else(|| "Drain sample count overflows addressable capacity".to_owned())?;
        let bytes = (total as u64)
            .checked_mul(std::mem::size_of::<f64>() as u64)
            .ok_or_else(|| "Drain buffer byte count overflows memory accounting".to_owned())?;
        let _drain_lease = crate::memory_budget::BudgetLease::reserve(
            "studio_audio_mixer.sync_drain",
            bytes,
            false,
        )?;
        let mut buf = Vec::new();
        buf.try_reserve_exact(total)
            .map_err(|err| format!("Could not allocate sync delay drain buffer ({bytes} bytes): {err}"))?;
        buf.resize(total, 0.0);
        self.process_interleaved_f64(&mut buf, self.channels, self.sample_rate, target, target_delay_ms)?;
        Ok(buf)
    }
}

/// One labelled input on the live desk. A source has four independent sends.
/// App faders are stable for a recording even when a process reconnects.
#[derive(Clone, Debug, PartialEq, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ApplicationInput {
    pub label: String,
    pub pid: Option<u32>,
    pub window: Option<String>,
    pub executable: Option<String>,
    pub mode: Option<String>,
    pub match_priority: Option<String>,
    #[serde(default)]
    pub gain_db: f64,
    #[serde(default)]
    pub mute: bool,
    #[serde(default)]
    pub solo: bool,
    #[serde(default)]
    pub balance: f64,
    #[serde(default)]
    pub pan_law: PanLaw,
    #[serde(default)]
    pub mono_downmix: bool,
    #[serde(default)]
    pub sync_offset_ms: f64,
    #[serde(default = "route_enabled")]
    pub program: bool,
    #[serde(default = "route_enabled")]
    pub stream: bool,
    #[serde(default = "route_enabled")]
    pub vod: bool,
    #[serde(default = "route_enabled")]
    pub isolated: bool,
}

fn route_enabled() -> bool { true }

impl ApplicationInput {
    pub fn target(&self) -> serde_json::Value {
        let mut value = serde_json::json!({});
        if let Some(pid) = self.pid {
            value["pid"] = pid.into();
        }
        for (key, text) in [
            ("window", &self.window),
            ("executable", &self.executable),
            ("mode", &self.mode),
            ("match_priority", &self.match_priority),
        ] {
            if let Some(text) = text {
                value[key] = text.clone().into();
            }
        }
        value
    }
}

/// Shared by persisted settings, the live desk and the recording worker.
pub fn application_inputs(text: &str) -> Result<Vec<ApplicationInput>, String> {
    let inputs: Vec<ApplicationInput> = serde_json::from_str(text)
        .map_err(|e| format!("capture.app_audio_inputs expects an array of labelled inputs: {e}"))?;
    let mut names = std::collections::BTreeSet::new();
    names.extend(["program mix".to_owned(), "microphone".to_owned(), "vod clean".to_owned()]);
    for (i, input) in inputs.iter().enumerate() {
        let error = |cause: &str| format!("capture.app_audio_inputs[{i}]: {cause}");
        let name = input.label.trim();
        if name.is_empty() || input.label.chars().any(char::is_control)
            || !names.insert(name.to_lowercase())
        {
            return Err(error("label must be unique, nonempty and contain no control characters"));
        }
        if usize::from(input.pid.is_some()) + usize::from(input.window.is_some())
            + usize::from(input.executable.is_some()) != 1 || input.pid == Some(0)
        {
            return Err(error("choose exactly one positive pid, window or executable"));
        }
        if let Some(window) = &input.window {
            let mut parts = window.rsplitn(3, ':');
            let executable = parts.next().unwrap_or_default();
            let class = parts.next();
            let title = parts.next();
            let fallback = match input.match_priority.as_deref().unwrap_or("executable") {
                "class" => class.unwrap_or_default(),
                "executable" => executable,
                _ => "",
            };
            if window.contains('\0') || title.is_none()
                || (title.unwrap_or_default().trim().is_empty() && fallback.trim().is_empty())
            {
                return Err(error("window must have the form title:class:executable"));
            }
        }
        if input.executable.as_deref().is_some_and(|s| s.trim().is_empty() || s.contains('\0')) {
            return Err(error("executable must be nonempty and contain no NUL"));
        }
        if !matches!(input.mode.as_deref(), None | Some("include_tree" | "single_pid" | "exclude_from_system_mix")) {
            return Err(error("invalid process mode"));
        }
        if !matches!(input.match_priority.as_deref(), None | Some("class" | "executable" | "title")) {
            return Err(error("invalid match_priority"));
        }
        if !input.gain_db.is_finite() || !(10f32.powf(input.gain_db as f32 / 20.0)).is_finite() {
            return Err(error("gain_db is outside the representable audio range"));
        }
        if !input.balance.is_finite() || !(-1.0..=1.0).contains(&input.balance) {
            return Err(error("balance must be finite and between -1.0 and 1.0"));
        }
        if !input.sync_offset_ms.is_finite() {
            return Err(error("sync_offset_ms must be finite"));
        }
    }
    Ok(inputs)
}

/// The loudness offset the recommendation applies to every measurement, in
/// loudness units.
const LOUDNESS_OFFSET: f64 = -0.691;

/// The absolute gate of the measurement, in loudness units.
const ABSOLUTE_GATE: f64 = -70.0;

/// The relative gate sits this far below the ungated average, in loudness
/// units.
const RELATIVE_GATE_STEP: f64 = 10.0;

/// The length of one loudness gating block, in milliseconds. The block is four
/// hops long, so the blocks overlap by three quarters.
const BLOCK_MS: f64 = 400.0;

/// The hop between loudness blocks, in milliseconds.
const HOP_MS: f64 = 100.0;

/// The length of the short-term loudness window, in milliseconds.
const SHORT_TERM_MS: f64 = 3000.0;

/// The centre frequency of the shelving pre-filter of the loudness weighting.
const SHELF_FREQUENCY_HZ: f64 = 1681.9744509555319;

/// The gain of the shelving pre-filter of the loudness weighting, in decibels.
const SHELF_GAIN_DB: f64 = 3.999843853973364;

/// The resonance of the shelving pre-filter of the loudness weighting.
const SHELF_RESONANCE: f64 = 0.7071752369554193;

/// The centre frequency of the high-pass filter of the loudness weighting.
const RLB_FREQUENCY_HZ: f64 = 38.13547087613982;

/// The resonance of the high-pass filter of the loudness weighting.
const RLB_RESONANCE: f64 = 0.5003270373253953;

/// The half width of the true-peak kernel, in samples.
const TRUE_PEAK_HALF: usize = 12;

/// The number of taps in the true-peak kernel.
const TRUE_PEAK_TAPS: usize = 2 * TRUE_PEAK_HALF + 1;

/// The number of sub-sample positions the true-peak kernel evaluates at every
/// sample.
const TRUE_PEAK_PHASES: usize = 4;

/// The strength of the window that shapes the true-peak kernel.
const TRUE_PEAK_WINDOW: f64 = 10.0;

/// The radius the true-peak window reaches over, in taps.
const TRUE_PEAK_RADIUS: f64 = 15.4;

/// The number of hops one loudness gating block holds.
const BLOCK_HOPS: usize = (BLOCK_MS / HOP_MS) as usize;

/// A block of interleaved audio samples.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Block {
    channels: usize,
    samples: Vec<f32>,
}

impl Block {
    /// A block of interleaved samples. The sample count must be a whole
    /// number of frames.
    pub fn new(channels: usize, samples: Vec<f32>) -> Result<Self, MixerError> {
        if channels == 0 {
            return Err(MixerError::InvalidSetting {
                field: "block channels",
                reason: "a block carries at least one channel",
            });
        }
        if samples.len() % channels != 0 {
            return Err(MixerError::InvalidSetting {
                field: "block samples",
                reason: "the sample count is not a whole number of frames",
            });
        }
        Ok(Block { channels, samples })
    }

    /// A silent block of the given shape.
    pub fn silent(channels: usize, frames: usize) -> Self {
        Block {
            channels,
            samples: vec![0.0; channels.saturating_mul(frames)],
        }
    }

    /// The channel count of the block.
    pub fn channels(&self) -> usize {
        self.channels
    }

    /// The frame count of the block.
    pub fn frames(&self) -> usize {
        if self.channels == 0 {
            0
        } else {
            self.samples.len() / self.channels
        }
    }

    /// The interleaved samples of the block.
    pub fn samples(&self) -> &[f32] {
        &self.samples
    }

    /// The largest magnitude the block holds.
    pub fn peak(&self) -> f64 {
        self.samples
            .iter()
            .fold(0.0f64, |worst, s| worst.max(f64::from(*s).abs()))
    }
}

/// The shape of one equalizer band.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EqKind {
    /// A shelf that lifts or lowers everything below the band frequency.
    LowShelf,
    /// A peak centred on the band frequency.
    Peaking,
    /// A shelf that lifts or lowers everything above the band frequency.
    HighShelf,
}

/// One band of the parametric equalizer.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct EqBand {
    /// The shape of the band.
    pub kind: EqKind,
    /// The centre frequency of the band, in hertz.
    pub frequency_hz: f64,
    /// The gain of the band, in decibels.
    pub gain_db: f64,
    /// The resonance of the band.
    pub q: f64,
}

impl EqBand {
    /// A shelf that lifts or lowers everything below the band frequency.
    pub fn low_shelf(frequency_hz: f64, gain_db: f64, q: f64) -> Self {
        EqBand {
            kind: EqKind::LowShelf,
            frequency_hz,
            gain_db,
            q,
        }
    }

    /// A peak centred on the band frequency.
    pub fn peaking(frequency_hz: f64, gain_db: f64, q: f64) -> Self {
        EqBand {
            kind: EqKind::Peaking,
            frequency_hz,
            gain_db,
            q,
        }
    }

    /// A shelf that lifts or lowers everything above the band frequency.
    pub fn high_shelf(frequency_hz: f64, gain_db: f64, q: f64) -> Self {
        EqBand {
            kind: EqKind::HighShelf,
            frequency_hz,
            gain_db,
            q,
        }
    }
}

/// The parametric equalizer of a track.
#[derive(Clone, Debug, PartialEq)]
pub struct EqSettings {
    /// Bands applied in order. The rack accepts any number of bands.
    pub bands: Vec<EqBand>,
}

impl Default for EqSettings {
    fn default() -> Self {
        EqSettings {
            bands: vec![
                EqBand::low_shelf(120.0, 0.0, 0.7071752369554193),
                EqBand::peaking(1000.0, 0.0, 1.0),
                EqBand::high_shelf(8000.0, 0.0, 0.7071752369554193),
            ],
        }
    }
}

/// The noise gate of a track.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GateSettings {
    /// The level at which the gate opens, in decibels below full scale.
    pub threshold_db: f64,
    /// How far below the opening level the gate closes again, in decibels.
    pub hysteresis_db: f64,
    /// How long the gate holds the open state after the level falls below the
    /// closing level, in milliseconds.
    pub hold_ms: f64,
    /// How fast the gate opens, in milliseconds.
    pub attack_ms: f64,
    /// How fast the gate closes, in milliseconds.
    pub release_ms: f64,
}

impl Default for GateSettings {
    fn default() -> Self {
        GateSettings {
            threshold_db: -40.0,
            hysteresis_db: 6.0,
            hold_ms: 50.0,
            attack_ms: 1.0,
            release_ms: 120.0,
        }
    }
}

/// The downward compressor of a track.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CompressorSettings {
    /// The level at which the compressor starts to work, in decibels below
    /// full scale.
    pub threshold_db: f64,
    /// The ratio of the gain reduction, so four means four times as much
    /// signal above the threshold is needed for the same output.
    pub ratio: f64,
    /// The width of the soft knee around the threshold, in decibels.
    pub knee_db: f64,
    /// How fast the compressor closes, in milliseconds.
    pub attack_ms: f64,
    /// How fast the compressor opens again, in milliseconds.
    pub release_ms: f64,
    /// The gain the compressor adds back after the reduction, in decibels.
    pub makeup_db: f64,
    /// The duck that a sidechain key drives, when one is set.
    pub sidechain: Option<SidechainSettings>,
}

impl Default for CompressorSettings {
    fn default() -> Self {
        CompressorSettings {
            threshold_db: -20.0,
            ratio: 4.0,
            knee_db: 0.0,
            attack_ms: 5.0,
            release_ms: 120.0,
            makeup_db: 0.0,
            sidechain: None,
        }
    }
}

/// The sidechain key that ducks a track.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SidechainSettings {
    /// The track whose source drives the duck. The key is taken from that
    /// track's own source, before that track's chain touches it, so a key is
    /// available whether or not the key track is routed anywhere.
    pub source_track: usize,
    /// The key level at which the duck starts, in decibels below full scale.
    pub threshold_db: f64,
    /// The ratio the duck follows.
    pub ratio: f64,
    /// The deepest duck the key can drive, in decibels.
    pub depth_db: f64,
    /// How fast the duck closes, in milliseconds.
    pub attack_ms: f64,
    /// How fast the duck opens again, in milliseconds.
    pub release_ms: f64,
    /// How long the duck stays closed after the key falls below the
    /// threshold, in milliseconds.
    pub hold_ms: f64,
}

impl Default for SidechainSettings {
    fn default() -> Self {
        SidechainSettings {
            source_track: 0,
            threshold_db: -20.0,
            ratio: 4.0,
            depth_db: 12.0,
            attack_ms: 1.0,
            release_ms: 150.0,
            hold_ms: 0.0,
        }
    }
}

/// The limiter of a mix.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LimiterSettings {
    /// The true-peak ceiling the limiter holds, in decibels below full
    /// scale.
    pub ceiling_db: f64,
    /// How far the limiter looks ahead, in milliseconds. The look ahead is
    /// the time the gain has to fall before the peak reaches the output.
    pub lookahead_ms: f64,
    /// How fast the limiter closes, in milliseconds.
    pub attack_ms: f64,
    /// How fast the limiter opens again, in milliseconds.
    pub release_ms: f64,
}

impl Default for LimiterSettings {
    fn default() -> Self {
        LimiterSettings {
            ceiling_db: -1.0,
            lookahead_ms: 5.0,
            attack_ms: 0.5,
            release_ms: 80.0,
        }
    }
}

/// The point in the track a route leaves from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Tap {
    /// Before the fader, so the cue follows the source and not the mix.
    PreFader,
    /// After the fader, the way the program is taken.
    PostFader,
}

/// One entry of the routing matrix.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Route {
    /// The bus the track is sent to.
    pub bus: usize,
    /// The level of the send, in decibels.
    pub level_db: f64,
    /// The point in the track the send leaves from.
    pub tap: Tap,
}

impl Route {
    /// A send that leaves the track after the fader.
    pub fn post_fader(bus: usize, level_db: f64) -> Self {
        Route {
            bus,
            level_db,
            tap: Tap::PostFader,
        }
    }

    /// A send that leaves the track before the fader.
    pub fn pre_fader(bus: usize, level_db: f64) -> Self {
        Route {
            bus,
            level_db,
            tap: Tap::PreFader,
        }
    }
}

/// Where a bus ends up.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Destination {
    /// The mix the engineer hears.
    Monitor,
    /// The mix the recorder takes.
    Output,
}

/// The settings of one track.
#[derive(Clone, Debug, PartialEq)]
pub struct TrackSettings {
    /// The name the desk shows for the track.
    pub name: String,
    /// The channel count of the source.
    pub channels: usize,
    /// The fader, in decibels.
    pub gain_db: f64,
    /// The placement in the stereo field, from minus one (hard left) to plus
    /// one (hard right).
    pub pan: f64,
    /// The panning law applied to stereo and multichannel left/right pairs.
    pub pan_law: PanLaw,
    /// Whether stereo or multichannel sources are folded to mono before panning.
    pub mono_downmix: bool,
    /// Smoothing duration in milliseconds for runtime parameter transitions
    /// (zero applies parameter updates immediately on the first sample).
    pub smoothing_ms: f64,
    /// Whether the track is silent.
    pub mute: bool,
    /// Whether the track is soloed. A solo anywhere silences every track that
    /// is not soloed.
    pub solo: bool,
    /// Where the source sits on the timeline, in milliseconds. A positive
    /// value delays the source; a negative value advances it, so the part of
    /// the source that would have played before the start of the mix is cut.
    pub sync_offset_ms: f64,
    /// The equalizer of the track.
    pub eq: EqSettings,
    /// The gate of the track, when it has one.
    pub gate: Option<GateSettings>,
    /// The compressor of the track, when it has one.
    pub compressor: Option<CompressorSettings>,
    /// The sends of the track.
    pub routes: Vec<Route>,
}

impl Default for TrackSettings {
    fn default() -> Self {
        TrackSettings {
            name: "Track".to_string(),
            channels: 2,
            gain_db: 0.0,
            pan: 0.0,
            pan_law: PanLaw::Balance,
            mono_downmix: false,
            smoothing_ms: 0.0,
            mute: false,
            solo: false,
            sync_offset_ms: 0.0,
            eq: EqSettings::default(),
            gate: None,
            compressor: None,
            routes: Vec::new(),
        }
    }
}

/// The settings of one bus.
#[derive(Clone, Debug, PartialEq)]
pub struct BusSettings {
    /// The name the desk shows for the bus.
    pub name: String,
    /// Where the bus ends up.
    pub destination: Destination,
    /// The channel count of the bus.
    pub channels: usize,
    /// The gain of the bus, in decibels.
    pub gain_db: f64,
    /// Whether the bus is silent.
    pub mute: bool,
}

impl Default for BusSettings {
    fn default() -> Self {
        BusSettings {
            name: "Bus".to_string(),
            destination: Destination::Output,
            channels: 2,
            gain_db: 0.0,
            mute: false,
        }
    }
}

/// A loudness reading.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct LoudnessReading {
    /// The gated loudness over the whole programme, in loudness units.
    pub integrated_lufs: Option<f64>,
    /// The loudness over the last four hundred milliseconds, in loudness
    /// units.
    pub momentary_lufs: Option<f64>,
    /// The loudness over the last three seconds, in loudness units.
    pub short_term_lufs: Option<f64>,
}

/// What one mix produced.
#[derive(Clone, Debug, Default)]
pub struct MixReport {
    /// The mix the engineer hears.
    pub monitor: Block,
    /// The mix the recorder takes.
    pub output: Block,
    /// The loudness of the monitor mix.
    pub monitor_loudness: LoudnessReading,
    /// The loudness of the program mix.
    pub output_loudness: LoudnessReading,
    /// The reduction the monitor limiter applied, in decibels.
    pub monitor_gain_reduction_db: f64,
    /// The reduction the program limiter applied, in decibels.
    pub output_gain_reduction_db: f64,
    /// The signal of every bus, after the bus fader.
    pub bus_signals: Vec<Block>,
}

/// What the rack refuses.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum MixerError {
    /// A track was named that the desk does not hold.
    UnknownTrack {
        /// The track that was named.
        index: usize,
    },
    /// A bus was named that the desk does not hold.
    UnknownBus {
        /// The bus that was named.
        index: usize,
    },
    /// More sources were handed in than the desk has tracks.
    TooManyInputs {
        /// The number of sources that were handed in.
        found: usize,
        /// The number of tracks the desk holds.
        tracks: usize,
    },
    /// A source does not carry the channel count its track expects.
    ChannelMismatch {
        /// The track the source belongs to.
        track: usize,
        /// The channel count the track expects.
        expected: usize,
        /// The channel count the source carries.
        found: usize,
    },
    /// The sources do not share a length.
    LengthMismatch {
        /// The track whose source has a different length.
        track: usize,
        /// The length the other sources carry.
        expected: usize,
        /// The length this source carries.
        found: usize,
    },
    /// A setting does not describe a usable desk.
    InvalidSetting {
        /// The setting that was refused.
        field: &'static str,
        /// Why it was refused.
        reason: &'static str,
    },
    /// A delay line or working buffer exceeded the active memory budget or
    /// failed fallible allocation.
    MemoryBudgetExceeded {
        /// Why the allocation or memory-budget admission was refused.
        reason: String,
    },
}

impl fmt::Display for MixerError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            MixerError::UnknownTrack { index } => write!(f, "there is no track {index}"),
            MixerError::UnknownBus { index } => write!(f, "there is no bus {index}"),
            MixerError::TooManyInputs { found, tracks } => {
                write!(f, "{found} sources were handed in for {tracks} tracks")
            }
            MixerError::ChannelMismatch {
                track,
                expected,
                found,
            } => write!(
                f,
                "the source of track {track} carries {found} channels, the track expects {expected}"
            ),
            MixerError::LengthMismatch {
                track,
                expected,
                found,
            } => write!(
                f,
                "the source of track {track} carries {found} frames, the other sources carry {expected}"
            ),
            MixerError::InvalidSetting { field, reason } => write!(f, "{field}: {reason}"),
            MixerError::MemoryBudgetExceeded { reason } => write!(f, "{reason}"),
        }
    }
}

impl std::error::Error for MixerError {}

/// The coefficients of the K-weighting filters at a sample rate: the
/// shelving pre-filter and the high-pass filter that follows it, each as five
/// coefficients.
///
/// The coefficients are derived from the published corner, gain and resonance
/// of the recommendation, so at forty-eight kilohertz they reproduce the
/// published pair exactly.
pub fn k_weighting_coefficients(sample_rate: u32) -> ([f64; 5], [f64; 5]) {
    let rate = sample_rate.max(1) as f64;
    (
        shelf_coefficients(SHELF_FREQUENCY_HZ, SHELF_GAIN_DB, SHELF_RESONANCE, rate),
        high_pass_coefficients(RLB_FREQUENCY_HZ, RLB_RESONANCE, rate),
    )
}

/// The true peak of a block: the largest magnitude the band-limited
/// reconstruction of the block reaches, counting the peaks that fall between
/// the samples.
pub fn true_peak(block: &Block) -> f64 {
    let channels = block.channels();
    let frames = block.frames();
    if channels == 0 || frames == 0 {
        return 0.0;
    }
    let kernels = true_peak_kernels();
    let samples = block.samples();
    let mut peak = 0.0f64;
    for frame in 0..frames {
        for channel in 0..channels {
            peak = peak.max(f64::from(samples[frame * channels + channel]).abs());
            for kernel in &kernels {
                let mut interpolated = 0.0;
                for (tap, weight) in kernel.iter().enumerate() {
                    let index = frame as isize + tap as isize - TRUE_PEAK_HALF as isize;
                    if index < 0 || index as usize >= frames {
                        continue;
                    }
                    interpolated +=
                        weight * f64::from(samples[index as usize * channels + channel]);
                }
                peak = peak.max(interpolated.abs());
            }
        }
    }
    peak
}

/// One track: its settings and the state its chain carries between calls.
struct Track {
    settings: TrackSettings,
    equalizer: Vec<Biquad>,
    gate: Option<GateState>,
    compressor: Option<CompressorState>,
    sidechain: Option<SidechainState>,
    smooth_left: f64,
    smooth_right: f64,
    smooth_mono: f64,
    smooth_fader: f64,
    smooth_active: bool,
    streaming_delay: Option<SyncDelayLine>,
}

fn effective_track_pan_gains(settings: &TrackSettings) -> (f64, f64) {
    if settings.channels == 1 && settings.pan_law == PanLaw::Balance {
        pan_gains(settings.pan, PanLaw::ConstantPower)
    } else {
        pan_gains(settings.pan, settings.pan_law)
    }
}

impl Track {
    fn new(settings: &TrackSettings, sample_rate: u32) -> Self {
        let (left, right) = effective_track_pan_gains(settings);
        let mut track = Track {
            settings: settings.clone(),
            equalizer: Vec::new(),
            gate: None,
            compressor: None,
            sidechain: None,
            smooth_left: left,
            smooth_right: right,
            smooth_mono: if settings.mono_downmix { 1.0 } else { 0.0 },
            smooth_fader: if settings.mute { 0.0 } else { db_to_gain(settings.gain_db) },
            smooth_active: false,
            streaming_delay: None,
        };
        track.apply(settings, sample_rate, true);
        track
    }

    /// Takes the settings and rebuilds the chain around them.
    fn apply(&mut self, settings: &TrackSettings, sample_rate: u32, force: bool) {
        let rate = sample_rate.max(1) as f64;
        if force
            || self.equalizer.len() != settings.eq.bands.len()
            || self.settings.channels != settings.channels
        {
            self.equalizer = settings
                .eq
                .bands
                .iter()
                .map(|_| Biquad::new(settings.channels))
                .collect();
        }
        for (band, band_settings) in settings.eq.bands.iter().copied().enumerate() {
            let coefficients = match band_settings.kind {
                EqKind::LowShelf => low_shelf_coefficients(
                    band_settings.frequency_hz,
                    band_settings.gain_db,
                    band_settings.q,
                    rate,
                ),
                EqKind::Peaking => peaking_coefficients(
                    band_settings.frequency_hz,
                    band_settings.gain_db,
                    band_settings.q,
                    rate,
                ),
                EqKind::HighShelf => high_shelf_coefficients(
                    band_settings.frequency_hz,
                    band_settings.gain_db,
                    band_settings.q,
                    rate,
                ),
            };
            self.equalizer[band].set(coefficients);
        }
        if force
            || self.settings.gate != settings.gate
            || self.settings.channels != settings.channels
        {
            self.gate = settings
                .gate
                .map(|gate| GateState::new(&gate, settings.channels, sample_rate));
        }
        if force
            || self.settings.compressor != settings.compressor
            || self.settings.channels != settings.channels
        {
            self.compressor = settings
                .compressor
                .map(|compressor| CompressorState::new(&compressor, settings.channels, sample_rate));
            self.sidechain = settings
                .compressor
                .and_then(|compressor| compressor.sidechain)
                .map(|sidechain| SidechainState::new(&sidechain, sample_rate));
        }
        if settings.smoothing_ms <= 0.0 {
            let (left, right) = effective_track_pan_gains(settings);
            self.smooth_left = left;
            self.smooth_right = right;
            self.smooth_mono = if settings.mono_downmix { 1.0 } else { 0.0 };
            self.smooth_fader = if settings.mute { 0.0 } else { db_to_gain(settings.gain_db) };
            self.smooth_active = false;
            self.streaming_delay = None;
        }
    }
}

fn validate_track_settings(settings: &TrackSettings) -> Result<(), MixerError> {
    if settings.channels == 0 {
        return Err(MixerError::InvalidSetting {
            field: "track channels",
            reason: "a track carries at least one channel",
        });
    }
    if !settings.gain_db.is_finite() {
        return Err(MixerError::InvalidSetting {
            field: "track gain_db",
            reason: "gain_db must be finite",
        });
    }
    if !settings.pan.is_finite() || !(-1.0..=1.0).contains(&settings.pan) {
        return Err(MixerError::InvalidSetting {
            field: "track pan",
            reason: "pan must be finite and between -1.0 and 1.0",
        });
    }
    if !settings.sync_offset_ms.is_finite() {
        return Err(MixerError::InvalidSetting {
            field: "track sync_offset_ms",
            reason: "sync_offset_ms must be finite",
        });
    }
    if !settings.smoothing_ms.is_finite() || settings.smoothing_ms < 0.0 {
        return Err(MixerError::InvalidSetting {
            field: "track smoothing_ms",
            reason: "smoothing_ms must be finite and non-negative",
        });
    }
    Ok(())
}

/// One bus: its settings.
struct Bus {
    settings: BusSettings,
}

/// The studio mixer.
pub struct Mixer {
    sample_rate: u32,
    tracks: Vec<Track>,
    buses: Vec<Bus>,
    monitor_limiter: Option<LimiterSettings>,
    output_limiter: Option<LimiterSettings>,
    monitor_limiter_state: LimiterState,
    output_limiter_state: LimiterState,
    monitor_meter: LoudnessMeter,
    output_meter: LoudnessMeter,
}

impl Mixer {
    /// A desk at a sample rate.
    pub fn new(sample_rate: u32) -> Self {
        let settings = LimiterSettings::default();
        Mixer {
            sample_rate: sample_rate.max(1),
            tracks: Vec::new(),
            buses: Vec::new(),
            monitor_limiter: None,
            output_limiter: None,
            monitor_limiter_state: LimiterState::new(settings, 1, sample_rate),
            output_limiter_state: LimiterState::new(settings, 1, sample_rate),
            monitor_meter: LoudnessMeter::new(1, sample_rate),
            output_meter: LoudnessMeter::new(1, sample_rate),
        }
    }

    /// The sample rate the desk runs at.
    pub fn sample_rate(&self) -> u32 {
        self.sample_rate
    }

    /// The number of tracks the desk holds.
    pub fn track_count(&self) -> usize {
        self.tracks.len()
    }

    /// The number of buses the desk holds.
    pub fn bus_count(&self) -> usize {
        self.buses.len()
    }

    /// The settings of a track.
    pub fn track_settings(&self, index: usize) -> Result<&TrackSettings, MixerError> {
        self.tracks
            .get(index)
            .map(|track| &track.settings)
            .ok_or(MixerError::UnknownTrack { index })
    }

    /// Replaces the settings of a track.
    pub fn set_track_settings(
        &mut self,
        index: usize,
        settings: TrackSettings,
    ) -> Result<(), MixerError> {
        validate_track_settings(&settings)?;
        if settings.smoothing_ms > 0.0 && settings.sync_offset_ms > 0.0 {
            let policy = crate::memory_budget::effective_config()
                .to_policy(crate::memory_budget::measure_system());
            validate_sync_delay_against_budget(
                settings.sync_offset_ms,
                self.sample_rate,
                settings.channels,
                &policy,
            )
            .map_err(|reason| MixerError::MemoryBudgetExceeded { reason })?;
        }
        let track = self
            .tracks
            .get_mut(index)
            .ok_or(MixerError::UnknownTrack { index })?;
        track.apply(&settings, self.sample_rate, false);
        track.settings = settings;
        Ok(())
    }

    /// The settings of a bus.
    pub fn bus_settings(&self, index: usize) -> Result<&BusSettings, MixerError> {
        self.buses
            .get(index)
            .map(|bus| &bus.settings)
            .ok_or(MixerError::UnknownBus { index })
    }

    /// Replaces the settings of a bus.
    pub fn set_bus_settings(
        &mut self,
        index: usize,
        settings: BusSettings,
    ) -> Result<(), MixerError> {
        if settings.channels == 0 {
            return Err(MixerError::InvalidSetting {
                field: "bus channels",
                reason: "a bus carries at least one channel",
            });
        }
        let bus = self
            .buses
            .get_mut(index)
            .ok_or(MixerError::UnknownBus { index })?;
        bus.settings = settings;
        Ok(())
    }

    /// Adds a track and returns its index.
    pub fn add_track(&mut self, settings: TrackSettings) -> Result<usize, MixerError> {
        validate_track_settings(&settings)?;
        if settings.smoothing_ms > 0.0 && settings.sync_offset_ms > 0.0 {
            let policy = crate::memory_budget::effective_config()
                .to_policy(crate::memory_budget::measure_system());
            validate_sync_delay_against_budget(
                settings.sync_offset_ms,
                self.sample_rate,
                settings.channels,
                &policy,
            )
            .map_err(|reason| MixerError::MemoryBudgetExceeded { reason })?;
        }
        self.tracks.push(Track::new(&settings, self.sample_rate));
        Ok(self.tracks.len() - 1)
    }

    /// Adds a bus and returns its index.
    pub fn add_bus(&mut self, settings: BusSettings) -> Result<usize, MixerError> {
        if settings.channels == 0 {
            return Err(MixerError::InvalidSetting {
                field: "bus channels",
                reason: "a bus carries at least one channel",
            });
        }
        self.buses.push(Bus { settings });
        Ok(self.buses.len() - 1)
    }

    /// Puts a limiter on the monitor mix.
    pub fn set_monitor_limiter(&mut self, settings: Option<LimiterSettings>) {
        self.monitor_limiter = settings;
    }

    /// Puts a limiter on the program mix.
    pub fn set_output_limiter(&mut self, settings: Option<LimiterSettings>) {
        self.output_limiter = settings;
    }

    /// Process the input chains and collect sends without summing isolated
    /// recording buses back into the program or driving the loudness meters.
    pub fn mix_buses(&mut self, sources: &[Block]) -> Result<Vec<Block>, MixerError> {
        self.routed_signals(sources)
            .map(|buses| buses.iter().map(|channels| block_from(channels)).collect())
    }

    fn routed_signals(&mut self, sources: &[Block]) -> Result<Vec<Vec<Vec<f64>>>, MixerError> {
        if sources.len() > self.tracks.len() {
            return Err(MixerError::TooManyInputs {
                found: sources.len(),
                tracks: self.tracks.len(),
            });
        }
        let frames = sources.first().map(|block| block.frames()).unwrap_or(0);
        for (index, source) in sources.iter().enumerate() {
            let expected = self.tracks[index].settings.channels;
            if source.channels() != expected {
                return Err(MixerError::ChannelMismatch {
                    track: index,
                    expected,
                    found: source.channels(),
                });
            }
            if source.frames() != frames {
                return Err(MixerError::LengthMismatch {
                    track: index,
                    expected: frames,
                    found: source.frames(),
                });
            }
        }
        for track in &self.tracks {
            for route in &track.settings.routes {
                if route.bus >= self.buses.len() {
                    return Err(MixerError::UnknownBus { index: route.bus });
                }
            }
            if let Some(compressor) = &track.settings.compressor {
                if let Some(sidechain) = &compressor.sidechain {
                    if sidechain.source_track >= self.tracks.len() {
                        return Err(MixerError::UnknownTrack {
                            index: sidechain.source_track,
                        });
                    }
                }
            }
        }

        // The keys are measured first: a key is the source of another track,
        // taken before that track's own chain touches it.
        let keys = self.measure_keys(sources, frames);

        // Every track is processed on its own. The tracks are independent, so
        // they are spread over the cores the machine has.
        let signals = self.process_tracks(sources, &keys, frames)?;

        // Snapshot per-track smooth transition start/end trajectories before
        // bus accumulation so every bus reads identical smooth curves.
        let soloed = self.tracks.iter().any(|track| track.settings.solo);
        let rate_f = f64::from(self.sample_rate.max(1));
        let mut track_ramps: Vec<TrackRamp> = Vec::with_capacity(self.tracks.len());
        for track in &mut self.tracks {
            let (target_left, target_right) = effective_track_pan_gains(&track.settings);
            let target_mono = if track.settings.mono_downmix { 1.0 } else { 0.0 };
            let silenced = track.settings.mute || (soloed && !track.settings.solo);
            let target_fader = if silenced {
                0.0
            } else {
                db_to_gain(track.settings.gain_db)
            };
            let smooth_frames = if track.settings.smoothing_ms > 0.0 && track.smooth_active {
                (track.settings.smoothing_ms * 0.001 * rate_f).round() as usize
            } else {
                0
            };
            let ramp = if smooth_frames <= 1 {
                TrackRamp {
                    start_left: target_left,
                    end_left: target_left,
                    start_right: target_right,
                    end_right: target_right,
                    start_mono: target_mono,
                    end_mono: target_mono,
                    start_fader: target_fader,
                    end_fader: target_fader,
                    ramp_frames: 0,
                    silenced,
                }
            } else {
                let frac = (frames.min(smooth_frames) as f64) / (smooth_frames as f64);
                let end_left = track.smooth_left + (target_left - track.smooth_left) * frac;
                let end_right = track.smooth_right + (target_right - track.smooth_right) * frac;
                let end_mono = track.smooth_mono + (target_mono - track.smooth_mono) * frac;
                let end_fader = track.smooth_fader + (target_fader - track.smooth_fader) * frac;
                TrackRamp {
                    start_left: track.smooth_left,
                    end_left,
                    start_right: track.smooth_right,
                    end_right,
                    start_mono: track.smooth_mono,
                    end_mono,
                    start_fader: track.smooth_fader,
                    end_fader,
                    ramp_frames: smooth_frames,
                    silenced: silenced && track.smooth_fader <= 1e-12,
                }
            };
            track.smooth_left = ramp.end_left;
            track.smooth_right = ramp.end_right;
            track.smooth_mono = ramp.end_mono;
            track.smooth_fader = ramp.end_fader;
            track.smooth_active = true;
            track_ramps.push(ramp);
        }

        // The buses collect the routed tracks.
        let mut bus_signals: Vec<Vec<Vec<f64>>> = self
            .buses
            .iter()
            .map(|bus| vec![vec![0.0; frames]; bus.settings.channels])
            .collect();
        {
            let buses = &self.buses;
            let tracks = &self.tracks;
            let signals = &signals;
            let ramps = &track_ramps;
            let workers = worker_count(bus_signals.len());
            let chunk_size = bus_signals.len().div_ceil(workers).max(1);
            let mut chunks: Vec<(usize, &mut [Vec<Vec<f64>>])> = Vec::new();
            let mut base = 0usize;
            for chunk in bus_signals.chunks_mut(chunk_size) {
                chunks.push((base, chunk));
                base += chunk_size;
            }
            thread::scope(|scope| {
                let mut handles = Vec::with_capacity(chunks.len());
                for (base, chunk) in chunks {
                    handles.push(scope.spawn(move || {
                        for (offset, signal) in chunk.iter_mut().enumerate() {
                            let index = base + offset;
                            accumulate_bus(
                                index,
                                signal,
                                &buses[index].settings,
                                tracks,
                                ramps,
                                signals,
                                frames,
                            );
                        }
                    }));
                }
                for handle in handles {
                    let _ = handle.join().expect("a bus worker finished");
                }
            });
        }

        Ok(bus_signals)
    }

    /// Mix one block per track in order. Missing tracks are silent. All
    /// supplied blocks must have the same frame count and match their track.
    pub fn mix(&mut self, sources: &[Block]) -> Result<MixReport, MixerError> {
        let frames = sources.first().map_or(0, Block::frames);
        let bus_signals = self.routed_signals(sources)?;
        // The two mixes collect the buses.
        let monitor_channels = self
            .buses
            .iter()
            .filter(|bus| bus.settings.destination == Destination::Monitor)
            .map(|bus| bus.settings.channels)
            .max()
            .unwrap_or(0);
        let output_channels = self
            .buses
            .iter()
            .filter(|bus| bus.settings.destination == Destination::Output)
            .map(|bus| bus.settings.channels)
            .max()
            .unwrap_or(0);
        let mut monitor = vec![vec![0.0; frames]; monitor_channels];
        let mut output = vec![vec![0.0; frames]; output_channels];
        for (index, bus) in self.buses.iter().enumerate() {
            let mut gain = db_to_gain(bus.settings.gain_db);
            if bus.settings.mute {
                gain = 0.0;
            }
            match bus.settings.destination {
                Destination::Monitor => add_into(&mut monitor, &bus_signals[index], gain),
                Destination::Output => add_into(&mut output, &bus_signals[index], gain),
            }
        }

        // Each mix carries its own limiter and its own meters.
        let monitor_gain_reduction_db = self.apply_limiter(Destination::Monitor, &mut monitor);
        let output_gain_reduction_db = self.apply_limiter(Destination::Output, &mut output);
        self.monitor_meter
            .ensure(monitor_channels, self.sample_rate);
        self.output_meter.ensure(output_channels, self.sample_rate);
        self.monitor_meter.feed(&monitor);
        self.output_meter.feed(&output);

        Ok(MixReport {
            monitor: block_from(&monitor),
            output: block_from(&output),
            monitor_loudness: self.monitor_meter.reading(),
            output_loudness: self.output_meter.reading(),
            monitor_gain_reduction_db,
            output_gain_reduction_db,
            bus_signals: self
                .buses
                .iter()
                .enumerate()
                .map(|(index, _)| block_from(&bus_signals[index]))
                .collect(),
        })
    }

    /// Runs every track's chain over its source.
    fn process_tracks(
        &mut self,
        sources: &[Block],
        keys: &[Option<Vec<f64>>],
        frames: usize,
    ) -> Result<Vec<Vec<Vec<f64>>>, MixerError> {
        let sample_rate = self.sample_rate;
        let local_budget = crate::memory_budget::local_config();
        let tracks = &mut self.tracks;
        let track_count = tracks.len();
        let workers = worker_count(track_count);
        let chunk_size = track_count.div_ceil(workers).max(1);
        let mut chunks: Vec<(usize, &mut [Track])> = Vec::new();
        let mut base = 0usize;
        for chunk in tracks.chunks_mut(chunk_size) {
            chunks.push((base, chunk));
            base += chunk_size;
        }
        let mut signals: Vec<Vec<Vec<f64>>> = Vec::with_capacity(track_count);
        let mut first_error: Option<MixerError> = None;
        thread::scope(|scope| {
            let mut handles = Vec::with_capacity(chunks.len());
            for (base, chunk) in chunks {
                handles.push(scope.spawn(move || {
                    let _local_guard =
                        local_budget.map(crate::memory_budget::enter_local_config);
                    let mut produced = Vec::with_capacity(chunk.len());
                    for (offset, track) in chunk.iter_mut().enumerate() {
                        let index = base + offset;
                        produced.push(process_track(
                            track,
                            sources.get(index),
                            keys.get(index).and_then(|entry| entry.as_ref()),
                            frames,
                            sample_rate,
                        )?);
                    }
                    Ok::<Vec<Vec<Vec<f64>>>, MixerError>(produced)
                }));
            }
            for handle in handles {
                match handle.join().expect("a track worker finished") {
                    Ok(produced) => signals.extend(produced),
                    Err(err) => {
                        if first_error.is_none() {
                            first_error = Some(err);
                        }
                    }
                }
            }
        });
        if let Some(err) = first_error {
            return Err(err);
        }
        Ok(signals)
    }

    /// Runs the limiter of a mix, when the mix has one.
    fn apply_limiter(&mut self, destination: Destination, signal: &mut [Vec<f64>]) -> f64 {
        let settings = match destination {
            Destination::Monitor => self.monitor_limiter,
            Destination::Output => self.output_limiter,
        };
        let Some(settings) = settings else {
            return 0.0;
        };
        let channels = signal.len().max(1);
        let state = match destination {
            Destination::Monitor => &mut self.monitor_limiter_state,
            Destination::Output => &mut self.output_limiter_state,
        };
        state.ensure(settings, channels, self.sample_rate);
        state.process(signal)
    }

    /// Measures the sidechain keys of the tracks that have one.
    fn measure_keys(&self, sources: &[Block], frames: usize) -> Vec<Option<Vec<f64>>> {
        let mut keys: Vec<Option<Vec<f64>>> = vec![None; self.tracks.len()];
        for (index, track) in self.tracks.iter().enumerate() {
            let Some(compressor) = &track.settings.compressor else {
                continue;
            };
            let Some(sidechain) = &compressor.sidechain else {
                continue;
            };
            let Some(source) = sources.get(sidechain.source_track) else {
                continue;
            };
            keys[index] = Some(sidechain_levels(
                source,
                sidechain,
                self.sample_rate,
                frames,
            ));
        }
        keys
    }
}

/// Runs one track's chain over its source.
fn process_track(
    track: &mut Track,
    source: Option<&Block>,
    key: Option<&Vec<f64>>,
    frames: usize,
    sample_rate: u32,
) -> Result<Vec<Vec<f64>>, MixerError> {
    let channels = track.settings.channels;
    let mut signal = vec![vec![0.0; frames]; channels];
    if let Some(source) = source {
        for channel in 0..channels {
            for frame in 0..frames {
                signal[channel][frame] = f64::from(source.samples()[frame * channels + channel]);
            }
        }
    }
    if track.settings.smoothing_ms > 0.0 && track.settings.sync_offset_ms >= 0.0 {
        let rate = f64::from(sample_rate.max(1));
        let delay_frames = sync_delay_frames_from_ms(track.settings.sync_offset_ms, sample_rate)
            .map_err(|reason| MixerError::MemoryBudgetExceeded { reason })?;
        let smooth_f = (track.settings.smoothing_ms * 0.001 * rate).round();
        let smooth_frames = if !smooth_f.is_finite() || smooth_f >= usize::MAX as f64 {
            usize::MAX
        } else {
            smooth_f.max(0.0) as usize
        };
        let line = track
            .streaming_delay
            .get_or_insert_with(|| SyncDelayLine::new(channels));
        line.ensure_channels(channels);
        line.set_target(delay_frames, smooth_frames)
            .map_err(|reason| MixerError::MemoryBudgetExceeded { reason })?;
        let mut scratch = vec![0.0f64; channels];
        for frame in 0..frames {
            for c in 0..channels {
                scratch[c] = signal[c][frame];
            }
            line.process_frame(&mut scratch);
            for c in 0..channels {
                signal[c][frame] = scratch[c];
            }
        }
    } else {
        apply_sync_offset(&mut signal, track.settings.sync_offset_ms, sample_rate);
    }
    for band in &mut track.equalizer {
        band.process(&mut signal);
    }
    if let Some(gate) = &mut track.gate {
        gate.process(&mut signal);
    }
    if let Some(compressor) = &mut track.compressor {
        compressor.process(&mut signal);
    }
    if let Some(sidechain) = &mut track.sidechain {
        sidechain.process(&mut signal, key);
    }
    Ok(signal)
}

/// Places a source on the timeline.
///
/// A positive offset delays the source, so the front of the block is filled
/// with silence. A negative offset advances it, so the part of the source that
/// would have played before the start of the mix is cut and the rest of the
/// source moves forward. The shift is read between the samples, so an offset
/// that does not land on a whole number of samples is interpolated.
fn apply_sync_offset(signal: &mut [Vec<f64>], offset_ms: f64, sample_rate: u32) {
    if offset_ms == 0.0 {
        return;
    }
    let rate = sample_rate.max(1) as f64;
    let frames = signal.first().map(|channel| channel.len()).unwrap_or(0);
    if frames == 0 {
        return;
    }
    let shift = offset_ms * 0.001 * rate;
    let mut moved = vec![vec![0.0; frames]; signal.len()];
    for channel in 0..signal.len() {
        for frame in 0..frames {
            let position = frame as f64 - shift;
            moved[channel][frame] = interpolate(&signal[channel], position);
        }
    }
    for channel in 0..signal.len() {
        signal[channel].copy_from_slice(&moved[channel]);
    }
}

/// The signal at a continuous position, interpolated between the samples
/// around it. A position outside the signal reads as silence.
fn interpolate(samples: &[f64], position: f64) -> f64 {
    let last = samples.len() as isize - 1;
    if !position.is_finite() || position < 0.0 || position > last as f64 {
        return 0.0;
    }
    let base = position.floor() as isize;
    let fraction = position - base as f64;
    let at = |index: isize| -> f64 {
        if index < 0 || index > last {
            0.0
        } else {
            samples[index as usize]
        }
    };
    let p0 = at(base - 1);
    let p1 = at(base);
    let p2 = at(base + 1);
    let p3 = at(base + 2);
    0.5 * ((2.0 * p1)
        + (-p0 + p2) * fraction
        + (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3) * fraction * fraction
        + (-p0 + 3.0 * p1 - 3.0 * p2 + p3) * fraction * fraction * fraction)
}

#[derive(Clone, Copy)]
struct TrackRamp {
    start_left: f64,
    end_left: f64,
    start_right: f64,
    end_right: f64,
    start_mono: f64,
    end_mono: f64,
    start_fader: f64,
    end_fader: f64,
    ramp_frames: usize,
    silenced: bool,
}

impl TrackRamp {
    fn at(&self, frame: usize, total_frames: usize) -> (f64, f64, f64, f64) {
        if self.ramp_frames <= 1 || total_frames == 0 {
            return (self.end_left, self.end_right, self.end_mono, self.end_fader);
        }
        let span = total_frames.min(self.ramp_frames);
        let t = if frame + 1 >= span {
            1.0
        } else {
            (frame + 1) as f64 / span as f64
        };
        (
            self.start_left + (self.end_left - self.start_left) * t,
            self.start_right + (self.end_right - self.start_right) * t,
            self.start_mono + (self.end_mono - self.start_mono) * t,
            self.start_fader + (self.end_fader - self.start_fader) * t,
        )
    }
}

/// Adds the routed tracks into one bus.
///
/// Only the sends that name this bus reach it: the routing matrix holds one
/// entry for every track and bus pair that carries signal.
fn accumulate_bus(
    index: usize,
    bus: &mut [Vec<f64>],
    settings: &BusSettings,
    tracks: &[Track],
    ramps: &[TrackRamp],
    signals: &[Vec<Vec<f64>>],
    frames: usize,
) {
    let bus_channels = settings.channels;
    for (track_index, track) in tracks.iter().enumerate() {
        let ramp = ramps[track_index];
        if ramp.silenced {
            continue;
        }
        let signal = &signals[track_index];
        if signal.is_empty() {
            continue;
        }
        let source_channels = signal.len();
        let mut frame_buf = vec![0.0f64; source_channels];
        for route in &track.settings.routes {
            if route.bus != index {
                continue;
            }
            let send = db_to_gain(route.level_db);
            if send == 0.0 {
                continue;
            }
            for frame in 0..frames {
                let (left, right, mono_blend, fader) = ramp.at(frame, frames);
                let gain = match route.tap {
                    Tap::PreFader => {
                        if track.settings.mute {
                            0.0
                        } else {
                            send
                        }
                    }
                    Tap::PostFader => send * fader,
                };
                if gain == 0.0 {
                    continue;
                }
                for c in 0..source_channels {
                    frame_buf[c] = signal[c][frame];
                }
                place_into_multichannel(
                    bus,
                    frame,
                    &frame_buf,
                    source_channels,
                    bus_channels,
                    left,
                    right,
                    mono_blend,
                    gain,
                );
            }
        }
    }
}

/// Places one multichannel source frame into a bus with pan-law gains, smooth
/// mono downmix blending, and multichannel-aware routing (preserving center and
/// LFE while balancing front and surround left/right pairs).
#[allow(clippy::too_many_arguments)]
fn place_into_multichannel(
    bus: &mut [Vec<f64>],
    frame: usize,
    source: &[f64],
    source_channels: usize,
    bus_channels: usize,
    left: f64,
    right: f64,
    mono_blend: f64,
    gain: f64,
) {
    if source_channels == 1 {
        if bus_channels == 1 {
            bus[0][frame] += source[0] * gain;
        } else {
            bus[0][frame] += source[0] * gain * left;
            bus[1][frame] += source[0] * gain * right;
        }
        return;
    }
    let mono = downmix_frame_to_mono(source);
    if bus_channels == 1 {
        bus[0][frame] += mono * gain;
        return;
    }
    let dry = 1.0 - mono_blend;
    if mono_blend > 1e-9 {
        bus[0][frame] += mono * gain * left * mono_blend;
        bus[1][frame] += mono * gain * right * mono_blend;
    }
    if dry <= 1e-9 {
        return;
    }
    let dry_gain = gain * dry;
    if source_channels == bus_channels {
        for c in 0..bus_channels {
            let side_gain = match channel_side(c, source_channels) {
                ChannelSide::Left => left,
                ChannelSide::Right => right,
                ChannelSide::Center => 1.0,
            };
            bus[c][frame] += source[c] * dry_gain * side_gain;
        }
        return;
    }
    if bus_channels == 2 {
        // Multichannel source into stereo bus: ITU-R BS.775 downmix with balance/pan.
        const INV_SQRT_2: f64 = std::f64::consts::FRAC_1_SQRT_2;
        let mut l = source[0];
        let mut r = source[1];
        match source_channels {
            3 => {} // 2.1: L, R, LFE (exclude LFE from stereo fold)
            4 => {
                l += source[2] * INV_SQRT_2;
                r += source[3] * INV_SQRT_2;
            }
            5 => {
                let c = source[2] * INV_SQRT_2;
                l += c + source[3] * INV_SQRT_2;
                r += c + source[4] * INV_SQRT_2;
            }
            6 => {
                let c = source[2] * INV_SQRT_2;
                l += c + source[4] * INV_SQRT_2;
                r += c + source[5] * INV_SQRT_2;
            }
            7 => {
                let c = source[2] * INV_SQRT_2;
                let bc = source[4] * 0.5;
                l += c + bc + source[5] * 0.5;
                r += c + bc + source[6] * 0.5;
            }
            8 => {
                let c = source[2] * INV_SQRT_2;
                l += c + 0.5 * (source[4] + source[6]);
                r += c + 0.5 * (source[5] + source[7]);
            }
            _ => {
                for ch in 2..source_channels {
                    match channel_side(ch, source_channels) {
                        ChannelSide::Left => l += source[ch] * INV_SQRT_2,
                        ChannelSide::Right => r += source[ch] * INV_SQRT_2,
                        ChannelSide::Center => {
                            let c = source[ch] * 0.5;
                            l += c;
                            r += c;
                        }
                    }
                }
            }
        }
        bus[0][frame] += l * dry_gain * left;
        bus[1][frame] += r * dry_gain * right;
        return;
    }
    // General multichannel source -> multichannel bus: map overlapping channels
    // with spatial balance/pan while preserving center and LFE channels.
    for c in 0..source_channels.min(bus_channels) {
        let side_gain = match channel_side(c, source_channels) {
            ChannelSide::Left => left,
            ChannelSide::Right => right,
            ChannelSide::Center => 1.0,
        };
        bus[c][frame] += source[c] * dry_gain * side_gain;
    }
}

/// Adds one signal into a mix at a gain, padding the channel counts as
/// needed.
fn add_into(mix: &mut [Vec<f64>], signal: &[Vec<f64>], gain: f64) {
    for (channel, values) in signal.iter().enumerate() {
        if channel >= mix.len() {
            break;
        }
        for (index, value) in values.iter().enumerate() {
            mix[channel][index] += value * gain;
        }
    }
}

/// Turns a planar signal into a block.
fn block_from(signal: &[Vec<f64>]) -> Block {
    let channels = signal.len();
    let frames = signal.first().map(|channel| channel.len()).unwrap_or(0);
    let mut samples = Vec::with_capacity(channels * frames);
    for frame in 0..frames {
        for channel in 0..channels {
            samples.push(signal[channel][frame] as f32);
        }
    }
    Block { channels, samples }
}

/// The one-pole coefficient of an envelope that rises in `ms` milliseconds.
fn attack_coefficient(ms: f64, sample_rate: u32) -> f64 {
    if ms <= 0.0 {
        return 1.0;
    }
    1.0 - (-1.0 / (ms * 0.001 * sample_rate.max(1) as f64)).exp()
}

/// The one-pole coefficient of an envelope that falls in `ms` milliseconds.
fn release_coefficient(ms: f64, sample_rate: u32) -> f64 {
    if ms <= 0.0 {
        return 0.0;
    }
    (-1.0 / (ms * 0.001 * sample_rate.max(1) as f64)).exp()
}

/// A gain in decibels as a linear gain.
fn db_to_gain(db: f64) -> f64 {
    10f64.powf(db / 20.0)
}

/// The number of workers a run of items is spread over.
fn worker_count(items: usize) -> usize {
    let cores = thread::available_parallelism()
        .map(|count| count.get())
        .unwrap_or(1);
    cores.max(1).min(items.max(1))
}

/// The coefficients of one biquad.
#[derive(Clone, Copy, Debug, PartialEq)]
struct BiquadCoefficients {
    b0: f64,
    b1: f64,
    b2: f64,
    a1: f64,
    a2: f64,
}

/// One biquad section, with a state per channel.
struct Biquad {
    coefficients: BiquadCoefficients,
    z1: Vec<f64>,
    z2: Vec<f64>,
}

impl Biquad {
    fn new(channels: usize) -> Self {
        Biquad {
            coefficients: BiquadCoefficients {
                b0: 1.0,
                b1: 0.0,
                b2: 0.0,
                a1: 0.0,
                a2: 0.0,
            },
            z1: vec![0.0; channels],
            z2: vec![0.0; channels],
        }
    }

    /// Takes new coefficients. The state is kept when the coefficients do not
    /// change, so a band that is not touched keeps its filters running.
    fn set(&mut self, coefficients: BiquadCoefficients) {
        if self.coefficients == coefficients {
            return;
        }
        self.coefficients = coefficients;
        for value in self.z1.iter_mut() {
            *value = 0.0;
        }
        for value in self.z2.iter_mut() {
            *value = 0.0;
        }
    }

    /// Filters one sample of one channel and returns the result.
    fn process_sample(&mut self, channel: usize, input: f64) -> f64 {
        if channel >= self.z1.len() {
            return input;
        }
        let coefficients = self.coefficients;
        let output = coefficients.b0 * input + self.z1[channel];
        self.z1[channel] = coefficients.b1 * input - coefficients.a1 * output + self.z2[channel];
        self.z2[channel] = coefficients.b2 * input - coefficients.a2 * output;
        output
    }

    /// Filters every channel of the signal in place.
    fn process(&mut self, signal: &mut [Vec<f64>]) {
        if self.z1.len() < signal.len() {
            self.z1.resize(signal.len(), 0.0);
            self.z2.resize(signal.len(), 0.0);
        }
        let coefficients = self.coefficients;
        for channel in 0..signal.len() {
            for index in 0..signal[channel].len() {
                let input = signal[channel][index];
                let output = coefficients.b0 * input + self.z1[channel];
                self.z1[channel] =
                    coefficients.b1 * input - coefficients.a1 * output + self.z2[channel];
                self.z2[channel] = coefficients.b2 * input - coefficients.a2 * output;
                signal[channel][index] = output;
            }
        }
    }
}

/// The coefficients of a peaking band.
fn peaking_coefficients(
    frequency_hz: f64,
    gain_db: f64,
    q: f64,
    sample_rate: f64,
) -> BiquadCoefficients {
    let amplitude = 10f64.powf(gain_db / 40.0);
    let omega = 2.0 * std::f64::consts::PI * frequency_hz / sample_rate;
    let alpha = omega.sin() / (2.0 * q.max(0.000_001));
    let cosine = omega.cos();
    let b0 = 1.0 + alpha * amplitude;
    let b1 = -2.0 * cosine;
    let b2 = 1.0 - alpha * amplitude;
    let a0 = 1.0 + alpha / amplitude;
    let a1 = -2.0 * cosine;
    let a2 = 1.0 - alpha / amplitude;
    BiquadCoefficients {
        b0: b0 / a0,
        b1: b1 / a0,
        b2: b2 / a0,
        a1: a1 / a0,
        a2: a2 / a0,
    }
}

/// The coefficients of a low shelf.
fn low_shelf_coefficients(
    frequency_hz: f64,
    gain_db: f64,
    q: f64,
    sample_rate: f64,
) -> BiquadCoefficients {
    let amplitude = 10f64.powf(gain_db / 40.0);
    let omega = 2.0 * std::f64::consts::PI * frequency_hz / sample_rate;
    let alpha = omega.sin() / (2.0 * q.max(0.000_001));
    let cosine = omega.cos();
    let root = amplitude.sqrt();
    let b0 = amplitude * ((amplitude + 1.0) - (amplitude - 1.0) * cosine + 2.0 * root * alpha);
    let b1 = 2.0 * amplitude * ((amplitude - 1.0) - (amplitude + 1.0) * cosine);
    let b2 = amplitude * ((amplitude + 1.0) - (amplitude - 1.0) * cosine - 2.0 * root * alpha);
    let a0 = (amplitude + 1.0) + (amplitude - 1.0) * cosine + 2.0 * root * alpha;
    let a1 = -2.0 * ((amplitude - 1.0) + (amplitude + 1.0) * cosine);
    let a2 = (amplitude + 1.0) + (amplitude - 1.0) * cosine - 2.0 * root * alpha;
    BiquadCoefficients {
        b0: b0 / a0,
        b1: b1 / a0,
        b2: b2 / a0,
        a1: a1 / a0,
        a2: a2 / a0,
    }
}

/// The coefficients of a high shelf.
fn high_shelf_coefficients(
    frequency_hz: f64,
    gain_db: f64,
    q: f64,
    sample_rate: f64,
) -> BiquadCoefficients {
    let amplitude = 10f64.powf(gain_db / 40.0);
    let omega = 2.0 * std::f64::consts::PI * frequency_hz / sample_rate;
    let alpha = omega.sin() / (2.0 * q.max(0.000_001));
    let cosine = omega.cos();
    let root = amplitude.sqrt();
    let b0 = amplitude * ((amplitude + 1.0) + (amplitude - 1.0) * cosine + 2.0 * root * alpha);
    let b1 = -2.0 * amplitude * ((amplitude - 1.0) + (amplitude + 1.0) * cosine);
    let b2 = amplitude * ((amplitude + 1.0) + (amplitude - 1.0) * cosine - 2.0 * root * alpha);
    let a0 = (amplitude + 1.0) - (amplitude - 1.0) * cosine + 2.0 * root * alpha;
    let a1 = 2.0 * ((amplitude - 1.0) - (amplitude + 1.0) * cosine);
    let a2 = (amplitude + 1.0) - (amplitude - 1.0) * cosine - 2.0 * root * alpha;
    BiquadCoefficients {
        b0: b0 / a0,
        b1: b1 / a0,
        b2: b2 / a0,
        a1: a1 / a0,
        a2: a2 / a0,
    }
}

/// The coefficients of the shelving pre-filter of the loudness weighting.
///
/// The filter is the published one: a shelving filter whose centre, gain and
/// resonance the recommendation prints, built from the tangent form the
/// recommendation's annex uses.
fn shelf_coefficients(frequency_hz: f64, gain_db: f64, q: f64, sample_rate: f64) -> [f64; 5] {
    let gain = 10f64.powf(gain_db / 20.0);
    let shelf = gain.powf(0.499_666_774_154_541_6);
    let tangent = (std::f64::consts::PI * frequency_hz / sample_rate).tan();
    let a0 = 1.0 + tangent / q + tangent * tangent;
    let b0 = (gain + shelf * tangent / q + tangent * tangent) / a0;
    let b1 = 2.0 * (tangent * tangent - gain) / a0;
    let b2 = (gain - shelf * tangent / q + tangent * tangent) / a0;
    let a1 = 2.0 * (tangent * tangent - 1.0) / a0;
    let a2 = (1.0 - tangent / q + tangent * tangent) / a0;
    [b0, b1, b2, a1, a2]
}

/// The coefficients of the high-pass filter of the loudness weighting.
fn high_pass_coefficients(frequency_hz: f64, q: f64, sample_rate: f64) -> [f64; 5] {
    let tangent = (std::f64::consts::PI * frequency_hz / sample_rate).tan();
    let a0 = 1.0 + tangent / q + tangent * tangent;
    let b0 = 1.0;
    let b1 = -2.0;
    let b2 = 1.0;
    let a1 = 2.0 * (tangent * tangent - 1.0) / a0;
    let a2 = (1.0 - tangent / q + tangent * tangent) / a0;
    [b0, b1, b2, a1, a2]
}

/// The peak envelope of a signal.
struct Envelope {
    values: Vec<f64>,
    attack: f64,
    release: f64,
}

impl Envelope {
    fn new(channels: usize, attack_ms: f64, release_ms: f64, sample_rate: u32) -> Self {
        Envelope {
            values: vec![0.0; channels],
            attack: attack_coefficient(attack_ms, sample_rate),
            release: release_coefficient(release_ms, sample_rate),
        }
    }

    /// Follows one frame of a signal and returns the largest level it holds.
    fn follow(&mut self, frame: &[f64]) -> f64 {
        let mut level = 0.0f64;
        for channel in 0..frame.len().min(self.values.len()) {
            let value = frame[channel].abs();
            let state = &mut self.values[channel];
            if value > *state {
                *state += (value - *state) * self.attack;
            } else {
                *state *= self.release;
            }
            level = level.max(*state);
        }
        level
    }
}

/// The state of the noise gate.
struct GateState {
    envelope: Envelope,
    gain: f64,
    open: bool,
    hold: usize,
    hold_frames: usize,
    open_threshold_db: f64,
    close_threshold_db: f64,
    attack: f64,
    release: f64,
}

impl GateState {
    fn new(settings: &GateSettings, channels: usize, sample_rate: u32) -> Self {
        let hold_frames = (settings.hold_ms * 0.001 * sample_rate as f64).round() as usize;
        GateState {
            envelope: Envelope::new(
                channels,
                settings.attack_ms,
                settings.release_ms,
                sample_rate,
            ),
            gain: 0.0,
            open: false,
            hold: hold_frames,
            hold_frames,
            open_threshold_db: settings.threshold_db,
            close_threshold_db: settings.threshold_db - settings.hysteresis_db.abs(),
            attack: attack_coefficient(settings.attack_ms, sample_rate),
            release: release_coefficient(settings.release_ms, sample_rate),
        }
    }

    /// Applies the gate to a signal.
    fn process(&mut self, signal: &mut [Vec<f64>]) {
        for index in 0..signal.first().map(|channel| channel.len()).unwrap_or(0) {
            let mut frame = vec![0.0; signal.len()];
            for channel in 0..signal.len() {
                frame[channel] = signal[channel][index];
            }
            let level = self.envelope.follow(&frame);
            let level_db = 20.0 * level.max(1e-9).log10();
            if self.open {
                if level_db < self.close_threshold_db {
                    if self.hold > 0 {
                        self.hold -= 1;
                    } else {
                        self.open = false;
                    }
                } else {
                    self.hold = self.hold_frames;
                }
            } else if level_db > self.open_threshold_db {
                self.open = true;
                self.hold = self.hold_frames;
            }
            let target = if self.open { 1.0 } else { 0.0 };
            let coefficient = if target > self.gain {
                self.attack
            } else {
                self.release
            };
            self.gain += (target - self.gain) * coefficient;
            for channel in 0..signal.len() {
                signal[channel][index] *= self.gain;
            }
        }
    }
}

/// The state of the downward compressor.
struct CompressorState {
    envelope: Envelope,
    reduction_db: f64,
    threshold_db: f64,
    ratio: f64,
    knee_db: f64,
    makeup_db: f64,
    attack: f64,
    release: f64,
}

impl CompressorState {
    fn new(settings: &CompressorSettings, channels: usize, sample_rate: u32) -> Self {
        CompressorState {
            envelope: Envelope::new(
                channels,
                settings.attack_ms,
                settings.release_ms,
                sample_rate,
            ),
            reduction_db: 0.0,
            threshold_db: settings.threshold_db,
            ratio: settings.ratio.max(1.0),
            knee_db: settings.knee_db.max(0.0),
            makeup_db: settings.makeup_db,
            attack: attack_coefficient(settings.attack_ms, sample_rate),
            release: release_coefficient(settings.release_ms, sample_rate),
        }
    }

    /// The gain reduction the compressor asks for at a level, in decibels. The
    /// value is not positive.
    fn target_reduction_db(&self, level_db: f64) -> f64 {
        let slope = 1.0 - 1.0 / self.ratio;
        let over = level_db - self.threshold_db;
        if self.knee_db > 0.0 {
            let half = self.knee_db / 2.0;
            if over <= -half {
                0.0
            } else if over >= half {
                -over * slope
            } else {
                -slope * (over + half) * (over + half) / (2.0 * self.knee_db)
            }
        } else if over > 0.0 {
            -over * slope
        } else {
            0.0
        }
    }

    /// Applies the compression to a signal.
    fn process(&mut self, signal: &mut [Vec<f64>]) {
        for index in 0..signal.first().map(|channel| channel.len()).unwrap_or(0) {
            let mut frame = vec![0.0; signal.len()];
            for channel in 0..signal.len() {
                frame[channel] = signal[channel][index];
            }
            let level = self.envelope.follow(&frame);
            let level_db = 20.0 * level.max(1e-9).log10();
            let target = self.target_reduction_db(level_db);
            let coefficient = if target < self.reduction_db {
                self.attack
            } else {
                self.release
            };
            self.reduction_db += (target - self.reduction_db) * coefficient;
            let gain = db_to_gain(self.reduction_db + self.makeup_db);
            for channel in 0..signal.len() {
                signal[channel][index] *= gain;
            }
        }
    }
}

/// The state of the sidechain duck.
struct SidechainState {
    reduction_db: f64,
    attack: f64,
    release: f64,
    threshold_db: f64,
    ratio: f64,
    depth_db: f64,
    hold_frames: usize,
    hold_remaining: usize,
    hold_reduction_db: f64,
}

impl SidechainState {
    fn new(settings: &SidechainSettings, sample_rate: u32) -> Self {
        SidechainState {
            reduction_db: 0.0,
            attack: attack_coefficient(settings.attack_ms, sample_rate),
            release: release_coefficient(settings.release_ms, sample_rate),
            threshold_db: settings.threshold_db,
            ratio: settings.ratio.max(1.0),
            depth_db: settings.depth_db.abs(),
            hold_frames: ((settings.hold_ms.max(0.0).min(5000.0) / 1000.0)
                * f64::from(sample_rate.max(1))) as usize,
            hold_remaining: 0,
            hold_reduction_db: 0.0,
        }
    }

    /// Applies the duck to a signal.
    fn process(&mut self, signal: &mut [Vec<f64>], key: Option<&Vec<f64>>) {
        let Some(key) = key else {
            return;
        };
        for index in 0..signal.first().map(|channel| channel.len()).unwrap_or(0) {
            let Some(key_db) = key.get(index).copied() else {
                continue;
            };
            let over = key_db - self.threshold_db;
            let slope = 1.0 - 1.0 / self.ratio;
            if over > 0.0 {
                // The key speaks: the duck follows it, the hold stays
                // charged, and the episode floor remembers the deepest
                // reduction this episode reaches. A fresh episode that
                // starts from an open duck resets the floor.
                if self.hold_remaining == 0 && self.reduction_db.abs() < 0.01 {
                    self.hold_reduction_db = 0.0;
                }
                let target = -(over * slope).min(self.depth_db);
                if target < self.hold_reduction_db {
                    self.hold_reduction_db = target;
                }
                self.hold_remaining = self.hold_frames;
                let coefficient = if target < self.reduction_db {
                    self.attack
                } else {
                    self.release
                };
                self.reduction_db += (target - self.reduction_db) * coefficient;
            } else if self.hold_remaining > 0 {
                // The key has fallen quiet: the hold freezes the duck at
                // the episode floor until the hold runs out, so the decay
                // of the key detector never reopens the duck mid-hold.
                self.hold_remaining -= 1;
                let target = self.hold_reduction_db;
                let coefficient = if target < self.reduction_db {
                    self.attack
                } else {
                    self.release
                };
                self.reduction_db += (target - self.reduction_db) * coefficient;
            } else {
                // The hold has run out: the duck opens again.
                self.reduction_db += (0.0 - self.reduction_db) * self.release;
                if self.reduction_db.abs() < 0.01 {
                    self.hold_reduction_db = 0.0;
                }
            }
            if self.reduction_db < 0.0 {
                let gain = db_to_gain(self.reduction_db);
                for channel in 0..signal.len() {
                    signal[channel][index] *= gain;
                }
            }
        }
    }
}

/// The key levels of one sidechain, one per frame, in decibels.
fn sidechain_levels(
    source: &Block,
    settings: &SidechainSettings,
    sample_rate: u32,
    frames: usize,
) -> Vec<f64> {
    let channels = source.channels();
    let mut envelope = Envelope::new(
        channels,
        settings.attack_ms,
        settings.release_ms,
        sample_rate,
    );
    let mut levels = Vec::with_capacity(frames);
    let samples = source.samples();
    let mut frame = vec![0.0; channels];
    for index in 0..frames {
        for channel in 0..channels {
            frame[channel] = f64::from(samples[index * channels + channel]);
        }
        let level = envelope.follow(&frame);
        levels.push(20.0 * level.max(1e-9).log10());
    }
    levels
}

/// The modified Bessel function of the first kind at zero order, by its
/// series. It shapes the true-peak kernel.
fn bessel_zero(x: f64) -> f64 {
    let mut sum = 1.0;
    let mut term = 1.0;
    for step in 1..80 {
        term *= x * x / (4.0 * (step * step) as f64);
        sum += term;
    }
    sum
}

/// The sub-sample positions of the true-peak kernel.
///
/// Each position holds one quarter-sample place between two samples, so the
/// four together cover every position a codec can put a peak. The kernel is a
/// sinc shaped by a window so the taps stay finite, and each position is
/// scaled to sum to one so a steady signal reconstructs exactly.
fn true_peak_kernels() -> Vec<Vec<f64>> {
    let scale = bessel_zero(TRUE_PEAK_WINDOW);
    let mut kernels = Vec::with_capacity(TRUE_PEAK_PHASES);
    for phase_index in 0..TRUE_PEAK_PHASES {
        let phase = phase_index as f64 / TRUE_PEAK_PHASES as f64;
        let mut taps = Vec::with_capacity(TRUE_PEAK_TAPS);
        let mut sum = 0.0;
        for index in 0..TRUE_PEAK_TAPS {
            let offset = TRUE_PEAK_HALF as f64 - index as f64;
            let argument = offset + phase;
            let sinc = if argument == 0.0 {
                1.0
            } else {
                (std::f64::consts::PI * argument).sin() / (std::f64::consts::PI * argument)
            };
            let edge = (offset / TRUE_PEAK_RADIUS).abs().min(1.0);
            let window =
                bessel_zero(TRUE_PEAK_WINDOW * (1.0 - edge * edge).max(0.0).sqrt()) / scale;
            let tap = sinc * window;
            sum += tap;
            taps.push(tap);
        }
        if sum != 0.0 {
            for tap in taps.iter_mut() {
                *tap /= sum;
            }
        }
        kernels.push(taps);
    }
    kernels
}

/// The look-ahead limiter that holds the true peak under a ceiling.
///
/// The limiter measures the true peak of every frame: the largest magnitude
/// the band-limited reconstruction of the frame reaches, which is the peak a
/// codec can put between two samples. The gain it applies is never above what
/// the loudest frame inside the look-ahead window needs, so the reduction is
/// already in place when the peak reaches the output, and the gain never
/// rises above what the frame itself needs, so the ceiling holds for every
/// frame of the signal.
struct LimiterState {
    settings: LimiterSettings,
    channels: usize,
    sample_rate: u32,
    /// The gain the limiter is holding between blocks.
    gain: f64,
    /// The deepest reduction the limiter has applied, in decibels.
    reduction_db: f64,
}

impl LimiterState {
    fn new(settings: LimiterSettings, channels: usize, sample_rate: u32) -> Self {
        LimiterState {
            settings,
            channels,
            sample_rate,
            gain: 1.0,
            reduction_db: 0.0,
        }
    }

    /// Takes new settings and the channel count of the mix.
    fn ensure(&mut self, settings: LimiterSettings, channels: usize, sample_rate: u32) {
        if self.channels != channels || self.sample_rate != sample_rate {
            self.gain = 1.0;
        }
        self.settings = settings;
        self.channels = channels;
        self.sample_rate = sample_rate;
    }

    /// Limits the signal and returns the reduction the limiter applied.
    fn process(&mut self, signal: &mut [Vec<f64>]) -> f64 {
        let frames = signal.first().map(|channel| channel.len()).unwrap_or(0);
        if frames == 0 {
            return self.reduction_db;
        }
        let ceiling = db_to_gain(self.settings.ceiling_db);
        let lookahead = ((self.settings.lookahead_ms * 0.001 * self.sample_rate as f64).round()
            as usize)
            .max(1);
        let attack = attack_coefficient(self.settings.attack_ms, self.sample_rate);
        let release = release_coefficient(self.settings.release_ms, self.sample_rate);

        // The gain every frame needs on its own.
        let peaks = frame_peaks(signal, frames);
        let mut required = vec![1.0f64; frames];
        for frame in 0..frames {
            required[frame] = if peaks[frame] > 1e-12 {
                (ceiling / peaks[frame]).min(1.0)
            } else {
                1.0
            };
        }

        // The gain the loudest frame inside the look-ahead window needs.
        let mut window = vec![1.0f64; frames];
        for frame in 0..frames {
            let start = frame.saturating_sub(lookahead);
            let end = (frame + lookahead).min(frames - 1);
            let mut strongest = 1.0f64;
            for other in start..=end {
                strongest = strongest.min(required[other]);
            }
            window[frame] = strongest;
        }

        // The gain closes on the loudest frame ahead and opens again slowly.
        // The gain it holds is the gain the loudest frame of the look-ahead
        // window needs, so the reduction is already in place when that frame
        // reaches the output and the gain moves as one smooth curve. The
        // block opens with the gain already charged to what its first window
        // needs, the way a limiter with a look-ahead buffer is charged.
        let mut gain = self.gain.min(window[0]);
        let mut applied = vec![1.0f64; frames];
        for frame in 0..frames {
            let target = window[frame];
            let coefficient = if target < gain { attack } else { release };
            gain += coefficient * (target - gain);
            applied[frame] = gain.min(1.0);
        }
        self.gain = gain;

        // The signal before the gain, kept so the gain can be laid over it
        // again when the ceiling is not yet held.
        let original: Vec<Vec<f64>> = signal.to_vec();
        for _ in 0..3 {
            for channel in 0..signal.len() {
                for frame in 0..frames {
                    signal[channel][frame] = original[channel][frame] * applied[frame];
                }
            }
            let measured = frame_peaks(signal, frames);
            let mut over = false;
            for frame in 0..frames {
                if measured[frame] > ceiling * (1.0 + 1e-9) {
                    over = true;
                    break;
                }
            }
            if !over {
                break;
            }
            // A frame that still reaches over the ceiling is held down in
            // its own neighbourhood, which is where its peak is built from.
            // The neighbourhood takes the deepest of the corrections that
            // reach it, so the corrections do not pile up on each other.
            let mut factors = vec![1.0f64; frames];
            for frame in 0..frames {
                if measured[frame] > ceiling * (1.0 + 1e-9) {
                    factors[frame] = ceiling / measured[frame];
                }
            }
            for frame in 0..frames {
                let start = frame.saturating_sub(TRUE_PEAK_HALF);
                let end = (frame + TRUE_PEAK_HALF).min(frames - 1);
                let mut deepest = 1.0f64;
                for other in start..=end {
                    deepest = deepest.min(factors[other]);
                }
                applied[frame] *= deepest;
            }
        }

        let mut deepest = 1.0f64;
        for frame in 0..frames {
            deepest = deepest.min(applied[frame]);
        }
        self.reduction_db = if deepest > 0.0 {
            (20.0 * deepest.log10()).min(0.0)
        } else {
            0.0
        };
        self.reduction_db
    }
}

/// The largest magnitude every frame of a signal reaches, counting the
/// band-limited reconstruction of the frame.
fn frame_peaks(signal: &[Vec<f64>], frames: usize) -> Vec<f64> {
    let kernels = true_peak_kernels();
    let mut peaks = vec![0.0f64; frames];
    for frame in 0..frames {
        let mut peak = 0.0f64;
        for channel in 0..signal.len() {
            peak = peak.max(signal[channel][frame].abs());
            for kernel in &kernels {
                let mut interpolated = 0.0;
                for (tap, weight) in kernel.iter().enumerate() {
                    let index = frame as isize + tap as isize - TRUE_PEAK_HALF as isize;
                    if index < 0 || index as usize >= frames {
                        continue;
                    }
                    interpolated += weight * signal[channel][index as usize];
                }
                peak = peak.max(interpolated.abs());
            }
        }
        peaks[frame] = peak;
    }
    peaks
}

/// The loudness meter of one mix.
struct LoudnessMeter {
    channels: usize,
    sample_rate: u32,
    /// The K-weighting filters of every channel: the shelf and the high-pass
    /// that follows it.
    filters: Vec<(Biquad, Biquad)>,
    /// The running sum of squares of the current hop.
    hop: Vec<f64>,
    /// The number of frames in the current hop.
    frames_in_hop: usize,
    /// The frames one hop holds.
    hop_frames: usize,
    /// The energy of the hops that are still inside the short-term window.
    recent: VecDeque<f64>,
    /// The energy of every gating block the programme has produced.
    blocks: Vec<f64>,
    /// The loudness of the last block.
    momentary: Option<f64>,
    /// The loudness of the short-term window.
    short_term: Option<f64>,
}

impl LoudnessMeter {
    fn new(channels: usize, sample_rate: u32) -> Self {
        let mut meter = LoudnessMeter {
            channels,
            sample_rate,
            filters: Vec::new(),
            hop: vec![0.0; channels],
            frames_in_hop: 0,
            hop_frames: 0,
            recent: VecDeque::new(),
            blocks: Vec::new(),
            momentary: None,
            short_term: None,
        };
        meter.build_filters();
        meter
    }

    /// Rebuilds the weighting filters. The channel count and the rate of the
    /// mix decide the filters, so a change of either rebuilds them.
    fn build_filters(&mut self) {
        let (shelf, rlb) = k_weighting_coefficients(self.sample_rate);
        let shelf = BiquadCoefficients {
            b0: shelf[0],
            b1: shelf[1],
            b2: shelf[2],
            a1: shelf[3],
            a2: shelf[4],
        };
        let rlb = BiquadCoefficients {
            b0: rlb[0],
            b1: rlb[1],
            b2: rlb[2],
            a1: rlb[3],
            a2: rlb[4],
        };
        self.filters.clear();
        for _ in 0..self.channels {
            let mut first = Biquad::new(1);
            first.set(shelf);
            let mut second = Biquad::new(1);
            second.set(rlb);
            self.filters.push((first, second));
        }
        self.hop = vec![0.0; self.channels];
        self.frames_in_hop = 0;
        self.hop_frames = ((HOP_MS * 0.001 * self.sample_rate as f64).round() as usize).max(1);
    }

    /// Makes sure the meter matches the mix it measures.
    fn ensure(&mut self, channels: usize, sample_rate: u32) {
        if self.channels != channels || self.sample_rate != sample_rate {
            self.channels = channels;
            self.sample_rate = sample_rate;
            self.build_filters();
        }
    }

    /// Reads a signal into the meter.
    fn feed(&mut self, signal: &[Vec<f64>]) {
        let frames = signal.first().map(|channel| channel.len()).unwrap_or(0);
        for index in 0..frames {
            for channel in 0..self.channels.min(signal.len()) {
                let value = self.filters[channel]
                    .0
                    .process_sample(0, signal[channel][index]);
                let value = self.filters[channel].1.process_sample(0, value);
                self.hop[channel] += value * value;
            }
            self.frames_in_hop += 1;
            if self.frames_in_hop >= self.hop_frames {
                self.close_hop();
            }
        }
    }

    /// Closes the hop and updates the readings.
    fn close_hop(&mut self) {
        self.frames_in_hop = 0;
        let mut energy = 0.0;
        for channel in 0..self.channels.min(self.hop.len()) {
            energy += self.hop[channel];
        }
        for value in self.hop.iter_mut() {
            *value = 0.0;
        }
        let energy = energy / self.hop_frames as f64;
        self.recent.push_back(energy);
        let short_hops = (SHORT_TERM_MS / HOP_MS) as usize;
        while self.recent.len() > short_hops {
            self.recent.pop_front();
        }
        if self.recent.len() == short_hops {
            let total: f64 = self.recent.iter().sum();
            self.short_term = Some(energy_to_loudness(total / short_hops as f64));
        }
        if self.recent.len() < BLOCK_HOPS {
            return;
        }
        let total: f64 = self.recent.iter().rev().take(BLOCK_HOPS).sum::<f64>() / BLOCK_HOPS as f64;
        self.momentary = Some(energy_to_loudness(total));
        self.blocks.push(total);
    }

    /// The reading the meter holds.
    fn reading(&self) -> LoudnessReading {
        LoudnessReading {
            integrated_lufs: self.integrated(),
            momentary_lufs: self.momentary,
            short_term_lufs: self.short_term,
        }
    }

    /// The gated loudness over the whole programme.
    ///
    /// The first gate throws away the blocks that are below the absolute
    /// gate. The second gate throws away the blocks that are more than one
    /// step below the average of what is left.
    fn integrated(&self) -> Option<f64> {
        let kept: Vec<f64> = self
            .blocks
            .iter()
            .copied()
            .filter(|energy| energy_to_loudness(*energy) > ABSOLUTE_GATE)
            .collect();
        if kept.is_empty() {
            return None;
        }
        let mean = kept.iter().sum::<f64>() / kept.len() as f64;
        let relative = energy_to_loudness(mean) - RELATIVE_GATE_STEP;
        let gated: Vec<f64> = kept
            .iter()
            .copied()
            .filter(|energy| energy_to_loudness(*energy) > relative)
            .collect();
        if gated.is_empty() {
            return None;
        }
        Some(energy_to_loudness(
            gated.iter().sum::<f64>() / gated.len() as f64,
        ))
    }
}

/// The loudness of an energy, in loudness units.
fn energy_to_loudness(energy: f64) -> f64 {
    LOUDNESS_OFFSET + 10.0 * energy.max(1e-30).log10()
}
