//! Analog tape audio repair for VHS and Hi-Fi stereo sound tracks.
//!
//! Four stages run over one mono sample stream held in memory, in this order:
//!
//! 1. Head-switching de-clicking. The head switch at a field join and dust
//!    strikes leave short impulse bursts. Local outlier-screened Burg linear
//!    predictors model predictable tonal and spectral programme energy in both
//!    directions; short runs whose forward and backward prediction residuals
//!    exceed both the configured threshold and the adaptive local innovation
//!    spread are rebuilt across clean anchors without touching high-frequency
//!    programme audio.
//! 2. Mains hum removal. A cascade of second-order notches at the measured
//!    mains frequency (50 or 60 Hz) and its harmonics, up to the fold-back
//!    frequency of the rate. Removing mains hum before pitch stabilization
//!    prevents steady power-line hum from biasing wow-and-flutter tracking.
//! 3. Wow-and-flutter stabilization. Prominent tonal partials above the mains
//!    band are tracked across short zero-phase STFT frames using phase
//!    derivatives, producing a cycle-slip-free speed deviation curve. The
//!    integrated drift is high-passed against a slow tempo trend and inverted
//!    monotonically with cubic resampling so steady tones stay steady and real
//!    wow and flutter narrow cleanly.
//! 4. Hiss reduction. A short-time spectrum of the signal is compared with a
//!    broadband noise floor estimated from the quietest active frames and
//!    capped by a local spectral valley filter across frequency bins so
//!    continuous tonal programme energy is never mistaken for broadband hiss.
//!    Every bin is pulled down by an over-subtracted floor with a spectral
//!    floor below it, never amplifying quiet bins and keeping the recorded
//!    phase intact.
//!
//! Everything is plain Rust over floating-point slices: no third-party
//! runtime, no random state and no clock. Independent channels and frame
//! blocks run in parallel across bounded worker pools sized from the host CPU
//! topology and the active memory-budget ceiling, with deterministic result
//! assembly so outputs never depend on thread scheduling or channel order.

use crate::disc::R;

const TWO_PI: f64 = std::f64::consts::TAU;

/// The smallest rate the repair accepts, in ticks per second.
const MIN_RATE: f64 = 4000.0;
/// The largest rate the repair accepts, in ticks per second.
const MAX_RATE: f64 = 384_000.0;
/// The shortest analysis frame accepted for the pitch match, in samples.
const MIN_FRAME: usize = 128;
/// The shortest trend window accepted for the drift high-pass, in frames.
const MIN_TREND: usize = 2;
/// The longest trend window accepted for the drift high-pass, in frames.
const MAX_TREND: usize = 2048;
/// The largest hum notch width accepted, as a fraction of the rate.
const MAX_HUM_BANDWIDTH: f64 = 0.25;
/// The smallest hum harmonic accepted, in multiples of the mains frequency.
const MIN_HUM_HARMONIC: usize = 1;
/// The largest hum harmonic accepted, in multiples of the mains frequency.
const MAX_HUM_HARMONIC: usize = 12;
/// The shortest hiss frame accepted, in samples.
const MIN_HISS_FRAME: usize = 256;
/// The longest hiss frame accepted, in samples.
const MAX_HISS_FRAME: usize = 8192;
/// The largest over-subtraction accepted for the hiss floor.
const MAX_OVERSUB: f64 = 6.0;
/// The largest spectral floor accepted for the hiss floor.
const MAX_FLOOR: f64 = 0.5;
/// The share of the quietest active frames the hiss floor is measured from.
const HISS_QUIET_SHARE: f64 = 0.25;
/// Half-width in frequency bins of the spectral valley filter that separates
/// broadband tape hiss from narrowband tonal programme components.
const HISS_VALLEY_RADIUS: usize = 16;
/// Lowest tonal partial frequency tracked for wow-and-flutter estimation, in Hz,
/// strictly above both 50 Hz and 60 Hz mains fundamentals.
const PITCH_MIN_HZ: f64 = 85.0;

/// Which mains frequency the hum notches sit at.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub enum Mains {
    /// The frequency is measured from the signal before the notches are
    /// built. This is the default.
    #[default]
    Measured,
    /// The notches sit at fifty hertz and its harmonics.
    Fifty,
    /// The notches sit at sixty hertz and its harmonics.
    Sixty,
}

impl Mains {
    pub fn label(self) -> &'static str {
        match self {
            Self::Measured => "measured",
            Self::Fifty => "fifty",
            Self::Sixty => "sixty",
        }
    }
}

/// Settings for one repair pass.
#[derive(Clone, Debug)]
pub struct Settings {
    /// Remove head-switching impulses and dust clicks.
    pub de_click: bool,
    /// Deviation from the neighbour median, in signal amplitude, that marks
    /// an impulse sample.
    pub click_threshold: f64,
    /// Half-width in samples of the median window around each sample.
    pub click_window: usize,
    /// Longest run of samples, in samples, treated as one impulse. Longer
    /// runs are programme content and are left alone.
    pub click_max_run: usize,
    /// Stabilize wow and flutter.
    pub stabilize: bool,
    /// Length of one analysis frame of the pitch match, in milliseconds.
    pub pitch_frame_ms: f64,
    /// Largest lag searched on either side between two frames, in
    /// milliseconds.
    pub pitch_lag_ms: f64,
    /// Confidence threshold in 0..=1 controlling peak prominence required for
    /// partial tracking.
    pub pitch_confidence: f64,
    /// Length of the slow trend the drift is measured against, in seconds.
    /// The correction removes the wobble around this trend.
    pub pitch_trend_s: f64,
    /// Correction strength, 0 to 1. One applies the full measured
    /// correction; zero leaves the signal alone.
    pub pitch_strength: f64,
    /// Remove the mains hum and its harmonics.
    pub hum: bool,
    /// Where the mains frequency comes from.
    pub mains: Mains,
    /// Width of one hum notch, in hertz.
    pub hum_bandwidth_hz: f64,
    /// Largest harmonic of the mains frequency notched.
    pub hum_harmonics: usize,
    /// Reduce tape hiss.
    pub hiss: bool,
    /// Length of one analysis frame of the hiss spectrum, in samples. The
    /// length is rounded up to a power of two.
    pub hiss_frame: usize,
    /// How far below the measured noise floor the subtraction reaches, as a
    /// multiple of the floor. One subtracts the floor itself.
    pub hiss_oversubtraction: f64,
    /// Spectral floor kept after the subtraction, as a multiple of the
    /// measured floor.
    pub hiss_floor: f64,
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            de_click: true,
            click_threshold: 0.35,
            click_window: 8,
            click_max_run: 6,
            stabilize: true,
            pitch_frame_ms: 40.0,
            pitch_lag_ms: 1.5,
            pitch_confidence: 0.2,
            pitch_trend_s: 2.0,
            pitch_strength: 1.0,
            hum: true,
            mains: Mains::default(),
            hum_bandwidth_hz: 4.0,
            hum_harmonics: 8,
            hiss: true,
            hiss_frame: 1024,
            hiss_oversubtraction: 2.0,
            hiss_floor: 0.05,
        }
    }
}

/// What the repair measured while it ran.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Report {
    /// Mains frequency the hum notches were built at, in hertz. Zero when
    /// the hum stage did not run.
    pub hum_hz: f64,
    /// Number of impulse runs rebuilt by the de-click stage.
    pub clicks: usize,
    /// Largest sample the pitch correction moved, in samples.
    pub pitch_max_shift: f64,
    /// Root-mean-square level of the signal before the repair, as a fraction
    /// of full scale.
    pub level_in: f64,
    /// Root-mean-square level of the signal after the repair, as a fraction
    /// of full scale.
    pub level_out: f64,
    /// Amplitude of the mains component measured on the recorded signal, at
    /// the frequency the notches are built at, as a fraction of full scale.
    pub hum_level_in: f64,
    /// Amplitude of the mains component measured on the repaired signal, at
    /// the same frequency, as a fraction of full scale.
    pub hum_level_out: f64,
    /// Noise floor measured on the recorded signal, as a fraction of full
    /// scale.
    pub noise_floor_in: f64,
    /// Noise floor measured on the repaired signal, as a fraction of full
    /// scale.
    pub noise_floor_out: f64,
}

/// One mono sound track held in memory, with its rate.
#[derive(Clone, Debug)]
pub struct Track {
    /// Ticks per second of one second of the track.
    pub sample_rate: f64,
    /// The samples, in amplitude from minus one to one.
    pub samples: Vec<f64>,
}

impl Track {
    /// Root-mean-square level of the samples, as a fraction of full scale.
    pub fn rms(&self) -> f64 {
        rms_of(&self.samples)
    }
}

/// The result of one repair pass: the cleaned samples and what was measured.
#[derive(Clone, Debug)]
pub struct Repaired {
    /// The cleaned samples, the same length as the input.
    pub samples: Vec<f64>,
    /// What the repair measured while it ran.
    pub report: Report,
}

// ---------------------------------------------------------------- concurrency

std::thread_local! {
    static SCOPED_WORKERS: std::cell::Cell<Option<usize>> = const { std::cell::Cell::new(None) };
}

fn with_scoped_workers<T>(workers: usize, run: impl FnOnce() -> T) -> T {
    struct Guard(Option<usize>);
    impl Drop for Guard {
        fn drop(&mut self) {
            SCOPED_WORKERS.with(|cell| cell.set(self.0));
        }
    }
    let prev = SCOPED_WORKERS.with(|cell| cell.replace(Some(workers.max(1))));
    let _guard = Guard(prev);
    run()
}

fn active_budget_policy() -> crate::memory_budget::BudgetPolicy {
    crate::engine_cli::effective_memory_budget_policy()
        .unwrap_or_else(|_| crate::memory_budget::shared_policy())
}

/// Compute the bounded worker count for `items` independent units of work,
/// each holding roughly `bytes_per_worker` bytes of working set, honoring R4
/// multicore topology discovery and R16's active `BudgetPolicy`.
fn bounded_workers_for_policy(
    policy: &crate::memory_budget::BudgetPolicy,
    cores: usize,
    items: usize,
    bytes_per_worker: usize,
) -> usize {
    if items == 0 {
        return 0;
    }
    let by_cores = cores.max(1).min(items).max(1);
    if bytes_per_worker == 0 || !policy.bounded() {
        return by_cores;
    }
    let by_memory = usize::try_from(policy.system_ceiling() / (bytes_per_worker as u64).max(1))
        .unwrap_or(usize::MAX)
        .max(1);
    by_cores.min(by_memory)
}

/// Discover usable CPU parallelism (or the active outer channel worker cap)
/// and clamp against the active shared memory budget policy.
fn bounded_workers(items: usize, bytes_per_worker: usize) -> usize {
    if items == 0 {
        return 0;
    }
    if let Some(cap) = SCOPED_WORKERS.with(|cell| cell.get()) {
        return cap.min(items).max(1);
    }
    let cores = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1);
    let policy = active_budget_policy();
    bounded_workers_for_policy(&policy, cores, items, bytes_per_worker)
}

/// Partition total concurrency and R16 memory headroom between outer channel
/// workers and inner per-channel frame/block workers so `channel_workers *
/// inner_workers` never oversubscribes CPU cores or exceeds the active memory
/// ceiling.
fn channel_and_inner_workers(
    policy: &crate::memory_budget::BudgetPolicy,
    cores: usize,
    channels: usize,
    frames: usize,
) -> (usize, usize) {
    let usable_cores = cores.max(1);
    let ch = channels.max(1);
    // Peak working set per active channel across STFT / time-warp buffers.
    let bytes_per_channel = frames.saturating_mul(48).max(64 * 1024);
    let channel_workers = bounded_workers_for_policy(policy, usable_cores, ch, bytes_per_channel);
    let inner_by_cores = (usable_cores / channel_workers.max(1)).max(1);
    if !policy.bounded() {
        return (channel_workers, inner_by_cores);
    }
    let reserved_channels = (channel_workers as u64).saturating_mul(bytes_per_channel as u64);
    let remaining_per_channel = policy
        .system_ceiling()
        .saturating_sub(reserved_channels)
        / (channel_workers.max(1) as u64);
    // Each inner chunk worker holds transient FFT/chunk buffers (~256 KiB).
    let bytes_per_inner = 256 * 1024u64;
    let inner_by_mem = usize::try_from(remaining_per_channel / bytes_per_inner)
        .unwrap_or(usize::MAX)
        .max(1);
    (channel_workers, inner_by_cores.min(inner_by_mem))
}

// ---------------------------------------------------------------- de-click

const AR_MAX_ORDER: usize = 12;
const AR_BLOCK_LEN: usize = 512;
const AR_CONTEXT_PAD: usize = 32;
/// Scale factor converting the 75th percentile of `|Z|` (`1.150349 * sigma` for
/// `Z ~ N(0, sigma^2)`) to a robust standard-deviation estimate. Unlike the
/// 50th-percentile MAD, the 75th percentile remains strictly positive even on
/// Nyquist/4-locked waveforms where half the samples sit at exact zero
/// crossings, while retaining a 25% outlier breakdown point.
const Q75_TO_SIGMA: f64 = 0.869_301;

#[derive(Clone, Copy)]
struct ArBlockModel {
    center: f64,
    coeffs: [f64; AR_MAX_ORDER],
    order: usize,
    sigma: f64,
}

fn quantile_abs_75(values: &[f64], scratch: &mut Vec<f64>) -> f64 {
    if values.is_empty() {
        return 0.0;
    }
    scratch.clear();
    scratch.extend(values.iter().map(|v| v.abs()));
    scratch.sort_by(f64::total_cmp);
    let idx = ((scratch.len() - 1) * 3) / 4;
    scratch[idx]
}

/// Fit an outlier-masked Burg maximum-entropy lattice AR predictor up to
/// `max_order`, skipping any lattice pair touched by a masked sample.
/// Reflection coefficients stay strictly inside `(-1, 1)` so the predictor is
/// unconditionally stable.
fn burg_fit(y: &[f64], clean: &[bool], max_order: usize) -> ([f64; AR_MAX_ORDER], usize) {
    let len = y.len();
    let mut coeffs = [0.0f64; AR_MAX_ORDER];
    if max_order == 0 || len <= max_order * 2 {
        return (coeffs, 0);
    }
    let mut r0 = 0.0;
    let mut clean_count = 0usize;
    for i in 0..len {
        if clean[i] {
            r0 += y[i] * y[i];
            clean_count += 1;
        }
    }
    if clean_count <= max_order * 2 || r0 <= 1e-24 {
        return (coeffs, 0);
    }
    let mut f = y.to_vec();
    let mut b = y.to_vec();
    let mut span_clean = clean.to_vec();
    let base_power = r0 / clean_count as f64;
    let mut err_power = base_power;
    let mut actual_order = 0usize;

    for m in 1..=max_order {
        let mut num = 0.0;
        let mut den = 0.0;
        let mut pairs = 0usize;
        for i in (m..len).rev() {
            let ok = span_clean[i] && span_clean[i - 1];
            span_clean[i] = ok;
            if ok {
                let fi = f[i];
                let bi = b[i - 1];
                num += 2.0 * fi * bi;
                den += fi * fi + bi * bi;
                pairs += 1;
            }
        }
        if pairs <= max_order || den <= 1e-24 {
            break;
        }
        let mut k = num / (den * (1.0 + 1e-7));
        if !k.is_finite() {
            break;
        }
        k = k.clamp(-0.9995, 0.9995);

        for i in (m..len).rev() {
            let fi = f[i];
            let bi = b[i - 1];
            f[i] = fi - k * bi;
            b[i] = bi - k * fi;
        }

        let prev = coeffs;
        coeffs[m - 1] = k;
        for j in 0..(m - 1) {
            coeffs[j] = prev[j] - k * prev[m - 2 - j];
        }
        actual_order = m;
        err_power *= 1.0 - k * k;
        if err_power <= 1e-8 * base_power {
            break;
        }
    }
    (coeffs, actual_order)
}

fn open_loop_bi_residuals(
    y: &[f64],
    coeffs: &[f64; AR_MAX_ORDER],
    order: usize,
    out: &mut Vec<f64>,
) {
    let len = y.len();
    out.clear();
    out.resize(len, 0.0);
    if order == 0 {
        for i in 0..len {
            out[i] = y[i].abs();
        }
        return;
    }
    for i in 0..len {
        let ef = (i >= order).then(|| {
            let mut pred = 0.0;
            for k in 1..=order {
                pred += coeffs[k - 1] * y[i - k];
            }
            (y[i] - pred).abs()
        });
        let eb = (i + order < len).then(|| {
            let mut pred = 0.0;
            for k in 1..=order {
                pred += coeffs[k - 1] * y[i + k];
            }
            (y[i] - pred).abs()
        });
        out[i] = match (ef, eb) {
            (Some(a), Some(b)) => a.min(b),
            (Some(a), None) => a,
            (None, Some(b)) => b,
            (None, None) => y[i].abs(),
        };
    }
}

/// Two-pass robust AR block model: screen gross fourth-difference spikes first,
/// fit a preliminary Burg AR model, reject prediction-residual outliers, and
/// refit on clean samples to obtain uncontaminated predictor weights and local
/// innovation scale.
fn fit_ar_block(ctx: &[f64], max_order: usize, threshold: f64) -> ArBlockModel {
    let len = ctx.len();
    let mut scratch = Vec::with_capacity(len);
    scratch.extend_from_slice(ctx);
    let center = median_of(&mut scratch).unwrap_or(0.0);
    let y: Vec<f64> = ctx.iter().map(|&v| v - center).collect();
    if max_order == 0 || len <= max_order * 2 {
        let sigma = Q75_TO_SIGMA * quantile_abs_75(&y, &mut scratch);
        return ArBlockModel {
            center,
            coeffs: [0.0; AR_MAX_ORDER],
            order: 0,
            sigma,
        };
    }

    let mut d4 = vec![0.0; len];
    for i in 0..len {
        d4[i] = if i >= 2 && i + 2 < len {
            y[i] - (2.0 / 3.0) * (y[i - 1] + y[i + 1]) + (1.0 / 6.0) * (y[i - 2] + y[i + 2])
        } else if i >= 1 && i + 1 < len {
            y[i] - 0.5 * (y[i - 1] + y[i + 1])
        } else {
            y[i]
        };
    }
    let s_y = Q75_TO_SIGMA * quantile_abs_75(&y, &mut scratch);
    let s_d4 = Q75_TO_SIGMA * quantile_abs_75(&d4, &mut scratch);
    let gate_d4 = (5.0 * s_d4).max(0.5 * threshold);
    let gate_end = (5.0 * s_y).max(0.5 * threshold);
    let clean1: Vec<bool> = (0..len)
        .map(|i| {
            d4[i].abs() <= gate_d4 && ((i >= 2 && i + 2 < len) || y[i].abs() <= gate_end)
        })
        .collect();

    let (coeffs1, ord1) = burg_fit(&y, &clean1, max_order);
    let mut res = Vec::with_capacity(len);
    open_loop_bi_residuals(&y, &coeffs1, ord1, &mut res);
    let sigma1 = Q75_TO_SIGMA * quantile_abs_75(&res, &mut scratch);
    let gate2 = (5.0 * sigma1).max(0.5 * threshold);
    let clean2: Vec<bool> = res.iter().map(|&r| r <= gate2).collect();

    let (coeffs2, ord2) = burg_fit(&y, &clean2, max_order);
    open_loop_bi_residuals(&y, &coeffs2, ord2, &mut res);
    let sigma = Q75_TO_SIGMA * quantile_abs_75(&res, &mut scratch);
    ArBlockModel {
        center,
        coeffs: coeffs2,
        order: ord2,
        sigma,
    }
}

#[derive(Clone, Copy)]
enum ClickScanState {
    Clean,
    Candidate {
        start_pos: usize,
        len: usize,
        has_peak: bool,
    },
    LongExcursion,
}

/// Run one causal decision-feedback AR scan across `samples` (`forward = true`
/// walks `0..n`, `forward = false` walks `(0..n).rev()`), returning per-sample
/// candidate flags, validity mask, and observed residual magnitudes.
fn directional_ar_scan(
    samples: &[f64],
    models: &[ArBlockModel],
    block_count: usize,
    threshold: f64,
    max_run: usize,
    forward: bool,
) -> (Vec<bool>, Vec<bool>, Vec<f64>) {
    let n = samples.len();
    let mut flagged = vec![false; n];
    let mut valid = vec![false; n];
    let mut residuals = vec![0.0; n];
    let mut hist = [0.0f64; AR_MAX_ORDER];
    let mut hist_len = 0usize;
    let mut state = ClickScanState::Clean;

    let idx_at = |pos: usize| if forward { pos } else { n - 1 - pos };
    let push_hist = |hist: &mut [f64; AR_MAX_ORDER], hist_len: &mut usize, val: f64| {
        for k in (1..AR_MAX_ORDER).rev() {
            hist[k] = hist[k - 1];
        }
        hist[0] = val;
        *hist_len = (*hist_len + 1).min(AR_MAX_ORDER);
    };

    for pos in 0..n {
        let idx = idx_at(pos);
        let b = (idx / AR_BLOCK_LEN).min(block_count - 1);
        let model = &models[b];
        if hist_len < model.order {
            push_hist(&mut hist, &mut hist_len, samples[idx]);
            state = ClickScanState::Clean;
            continue;
        }
        valid[idx] = true;
        let mut pred = model.center;
        for k in 0..model.order {
            pred += model.coeffs[k] * (hist[k] - model.center);
        }
        let err = (samples[idx] - pred).abs();
        residuals[idx] = err;
        let t_hi = threshold.max(5.5 * model.sigma);
        let t_lo = 0.55 * t_hi;

        match state {
            ClickScanState::Clean => {
                if err > t_lo {
                    state = ClickScanState::Candidate {
                        start_pos: pos,
                        len: 1,
                        has_peak: err > t_hi,
                    };
                    push_hist(&mut hist, &mut hist_len, pred);
                } else {
                    push_hist(&mut hist, &mut hist_len, samples[idx]);
                }
            }
            ClickScanState::Candidate {
                start_pos,
                len,
                has_peak,
            } => {
                if err > t_lo {
                    let next_len = len + 1;
                    let next_peak = has_peak || err > t_hi;
                    if next_len <= max_run {
                        state = ClickScanState::Candidate {
                            start_pos,
                            len: next_len,
                            has_peak: next_peak,
                        };
                        push_hist(&mut hist, &mut hist_len, pred);
                    } else {
                        // Sustained excursion longer than `max_run`: programme
                        // content or step transition. Re-seed history from the
                        // actual samples and wait for the excursion to settle.
                        hist_len = 0;
                        let seed_from = (pos + 1).saturating_sub(AR_MAX_ORDER);
                        for p in seed_from..=pos {
                            push_hist(&mut hist, &mut hist_len, samples[idx_at(p)]);
                        }
                        state = ClickScanState::LongExcursion;
                    }
                } else {
                    if has_peak {
                        for p in start_pos..start_pos + len {
                            flagged[idx_at(p)] = true;
                        }
                        push_hist(&mut hist, &mut hist_len, samples[idx]);
                    } else {
                        hist_len = 0;
                        let seed_from = (pos + 1).saturating_sub(AR_MAX_ORDER);
                        for p in seed_from..=pos {
                            push_hist(&mut hist, &mut hist_len, samples[idx_at(p)]);
                        }
                    }
                    state = ClickScanState::Clean;
                }
            }
            ClickScanState::LongExcursion => {
                push_hist(&mut hist, &mut hist_len, samples[idx]);
                if err <= t_lo {
                    state = ClickScanState::Clean;
                }
            }
        }
    }

    if let ClickScanState::Candidate {
        start_pos,
        len,
        has_peak: true,
    } = state
    {
        if len <= max_run {
            for p in start_pos..start_pos + len {
                flagged[idx_at(p)] = true;
            }
        }
    }

    (flagged, valid, residuals)
}

/// Rebuild every impulse run in `samples` by bidirectional linear-prediction
/// residual detection and interpolation across clean anchors. The number of
/// rebuilt runs is returned.
///
/// Local outlier-screened Burg AR predictors model predictable programme tones
/// and spectral structure in each block, while robust innovation scale (`Q75`)
/// adapts the detection floor so high-frequency tones and dense music pass
/// through untouched. Runs of impulse candidates no longer than `max_run`
/// samples are rebuilt by crossfaded forward/backward AR prediction (or linear
/// interpolation when order is zero), and runs touching an end of the signal
/// hold the nearest clean sample.
pub fn de_click(samples: &mut [f64], threshold: f64, window: usize, max_run: usize) -> usize {
    let workers = bounded_workers(
        samples.len().div_ceil(AR_BLOCK_LEN).max(1),
        64 * 1024,
    );
    let n = samples.len();
    if n <= 2 || threshold <= 0.0 || window == 0 || max_run == 0 {
        return 0;
    }
    let max_order = if n >= 16 {
        window.clamp(4, AR_MAX_ORDER).min(n / 4)
    } else {
        0
    };
    let block_count = if n <= AR_BLOCK_LEN + 128 {
        1
    } else {
        (n / AR_BLOCK_LEN).max(1)
    };

    let fit_one = |b: usize| -> ArBlockModel {
        let start = b * AR_BLOCK_LEN;
        let end = if b + 1 == block_count {
            n
        } else {
            (b + 1) * AR_BLOCK_LEN
        };
        let ctx_lo = start.saturating_sub(AR_CONTEXT_PAD);
        let ctx_hi = (end + AR_CONTEXT_PAD).min(n);
        fit_ar_block(&samples[ctx_lo..ctx_hi], max_order, threshold)
    };

    let block_workers = workers.max(1).min(block_count);
    let models: Vec<ArBlockModel> = if block_workers <= 1 || block_count < 8 {
        (0..block_count).map(fit_one).collect()
    } else {
        let chunk = block_count.div_ceil(block_workers);
        std::thread::scope(|scope| {
            let mut handles = Vec::with_capacity(block_workers);
            for b_start in (0..block_count).step_by(chunk) {
                let b_end = (b_start + chunk).min(block_count);
                let fit_ref = &fit_one;
                handles.push(scope.spawn(move || {
                    (b_start..b_end).map(fit_ref).collect::<Vec<_>>()
                }));
            }
            let mut all = Vec::with_capacity(block_count);
            for h in handles {
                all.extend(h.join().expect("de_click AR block worker"));
            }
            all
        })
    };

    let ((fwd_flag, fwd_valid, fwd_res), (bwd_flag, bwd_valid, bwd_res)) =
        if workers >= 2 && n >= 16_384 {
            std::thread::scope(|scope| {
                let s_ref = &*samples;
                let m_ref = &models;
                let fwd_job = scope.spawn(move || {
                    directional_ar_scan(s_ref, m_ref, block_count, threshold, max_run, true)
                });
                let bwd =
                    directional_ar_scan(s_ref, m_ref, block_count, threshold, max_run, false);
                let fwd = fwd_job.join().expect("de_click forward scan worker");
                (fwd, bwd)
            })
        } else {
            (
                directional_ar_scan(samples, &models, block_count, threshold, max_run, true),
                directional_ar_scan(samples, &models, block_count, threshold, max_run, false),
            )
        };

    let mut flagged = vec![false; n];
    for i in 0..n {
        let b = (i / AR_BLOCK_LEN).min(block_count - 1);
        let t_hi = threshold.max(5.5 * models[b].sigma);
        let confirm = (3.5 * models[b].sigma).max(0.25 * t_hi);
        flagged[i] = match (fwd_valid[i], bwd_valid[i]) {
            (true, true) => {
                (fwd_flag[i] && bwd_flag[i])
                    || (fwd_flag[i] && bwd_res[i] > confirm)
                    || (bwd_flag[i] && fwd_res[i] > confirm)
            }
            (true, false) => fwd_flag[i],
            (false, true) => bwd_flag[i],
            (false, false) => false,
        };
    }

    // Collect valid runs (`<= max_run`) and pre-fill a linear anchor buffer so
    // closely spaced impulses cannot contaminate each other's AR anchors.
    let mut runs: Vec<(usize, usize)> = Vec::new();
    let mut index = 0;
    while index < n {
        if !flagged[index] {
            index += 1;
            continue;
        }
        let mut end = index + 1;
        while end < n && flagged[end] {
            end += 1;
        }
        if end - index <= max_run {
            runs.push((index, end));
        }
        index = end;
    }
    if runs.is_empty() {
        return 0;
    }

    let mut anchor_buf = samples.to_vec();
    for &(start, end) in &runs {
        let (anchor_left, anchor_right) = if start > 0 && end < n {
            (start - 1, end)
        } else if end < n {
            (end, end)
        } else if start > 0 {
            (start - 1, start - 1)
        } else {
            (0, 0)
        };
        let a = samples[anchor_left];
        let b = samples[anchor_right];
        let span = (anchor_right - anchor_left).max(1) as f64;
        for step in start..end {
            let weight = (step as i64 - anchor_left as i64) as f64 / span;
            anchor_buf[step] = a + (b - a) * weight;
        }
    }

    // Rebuild interior runs using crossfaded forward/backward AR prediction
    // when clean context is available, falling back to linear / boundary hold.
    let mut fwd_pred = [0.0f64; 64];
    let mut bwd_pred = [0.0f64; 64];
    for &(start, end) in &runs {
        if start == 0 || end >= n {
            for step in start..end {
                samples[step] = anchor_buf[step];
            }
            continue;
        }
        let b = (start / AR_BLOCK_LEN).min(block_count - 1);
        let model = &models[b];
        let run_len = end - start;
        let ord = model.order;
        if ord > 0 && run_len <= fwd_pred.len() && start >= ord && end + ord <= n {
            let mut local_peak = model.center.abs();
            let mut f_hist = [0.0f64; AR_MAX_ORDER];
            for k in 0..ord {
                let v = samples[start - 1 - k];
                f_hist[k] = v;
                local_peak = local_peak.max(v.abs());
            }
            for step in 0..run_len {
                let mut p = model.center;
                for k in 0..ord {
                    p += model.coeffs[k] * (f_hist[k] - model.center);
                }
                fwd_pred[step] = p;
                for k in (1..ord).rev() {
                    f_hist[k] = f_hist[k - 1];
                }
                f_hist[0] = p;
            }

            let mut b_hist = [0.0f64; AR_MAX_ORDER];
            for k in 0..ord {
                let v = anchor_buf[end + k];
                b_hist[k] = v;
                local_peak = local_peak.max(v.abs());
            }
            for step in (0..run_len).rev() {
                let mut p = model.center;
                for k in 0..ord {
                    p += model.coeffs[k] * (b_hist[k] - model.center);
                }
                bwd_pred[step] = p;
                for k in (1..ord).rev() {
                    b_hist[k] = b_hist[k - 1];
                }
                b_hist[0] = p;
            }

            let clamp_lim = (local_peak * 1.35).max(threshold);
            let span = (run_len + 1) as f64;
            for step in 0..run_len {
                let w = (step + 1) as f64 / span;
                let blended = (1.0 - w) * fwd_pred[step] + w * bwd_pred[step];
                let rebuilt = blended.clamp(-clamp_lim, clamp_lim);
                samples[start + step] = rebuilt;
                anchor_buf[start + step] = rebuilt;
            }
        } else {
            for step in start..end {
                samples[step] = anchor_buf[step];
            }
        }
    }

    runs.len()
}

// ---------------------------------------------------------------- pitch

struct SpectralPeak {
    freq: f64,
    mag: f64,
    phase_valid: bool,
}

struct PartialTrack {
    last_freq: f64,
    last_mag: f64,
    points: Vec<(usize, f64, f64, bool)>,
}

fn extract_pitch_frame_peaks(
    samples: &[f64],
    window: &[f64],
    win: usize,
    half_win: usize,
    hop: usize,
    bins: usize,
    min_bin: usize,
    max_bin: usize,
    min_prominence: f64,
    bin_hz: f64,
    sample_rate: f64,
    f_start: usize,
    f_end: usize,
) -> Vec<Vec<SpectralPeak>> {
    let mut real = vec![0.0; win];
    let mut imag = vec![0.0; win];
    let mut mag = vec![0.0; bins];
    let mut phase = vec![0.0; bins];
    let mut prev_mag = vec![0.0; bins];
    let mut prev_phase = vec![0.0; bins];
    let mut bg_scratch = Vec::with_capacity(24);

    let transform_at = |frame_idx: usize,
                        real: &mut [f64],
                        imag: &mut [f64],
                        mag: &mut [f64],
                        phase: &mut [f64]|
     -> f64 {
        let start = frame_idx * hop;
        // Zero-phase (fft-shifted) Hann window centered at `start + half_win`
        // so the window transform is strictly real and positive across its main
        // lobe and the bin phase equals the signal phase at the frame center.
        for m in 0..half_win {
            real[m] = samples[start + half_win + m] * window[half_win + m];
            imag[m] = 0.0;
        }
        for m in 0..half_win {
            real[half_win + m] = samples[start + m] * window[m];
            imag[half_win + m] = 0.0;
        }
        fft(real, imag);
        let mut frame_max = 0.0f64;
        for bin in 0..bins {
            let m = (real[bin] * real[bin] + imag[bin] * imag[bin]).sqrt();
            mag[bin] = m;
            phase[bin] = imag[bin].atan2(real[bin]);
            if bin >= min_bin && bin <= max_bin && m > frame_max {
                frame_max = m;
            }
        }
        frame_max
    };

    if f_start > 0 {
        let _ = transform_at(f_start - 1, &mut real, &mut imag, &mut prev_mag, &mut prev_phase);
    }

    let mut out = Vec::with_capacity(f_end - f_start);
    for frame_idx in f_start..f_end {
        let frame_max = transform_at(frame_idx, &mut real, &mut imag, &mut mag, &mut phase);
        let mut peaks: Vec<SpectralPeak> = Vec::new();
        if frame_max > 1e-6 * win as f64 {
            let floor_gate = 0.05 * frame_max;
            for k in min_bin..=max_bin {
                let m = mag[k];
                if m < floor_gate || m <= mag[k - 1] || m < mag[k + 1] {
                    continue;
                }
                bg_scratch.clear();
                let lo = k.saturating_sub(10);
                let hi = (k + 10).min(bins - 1);
                for j in lo..=hi {
                    if j.abs_diff(k) >= 3 {
                        bg_scratch.push(mag[j]);
                    }
                }
                let local_bg = median_of(&mut bg_scratch).unwrap_or(0.0);
                if m <= min_prominence * local_bg {
                    continue;
                }
                let lm = mag[k - 1].max(1e-30).ln();
                let mc = m.max(1e-30).ln();
                let lp = mag[k + 1].max(1e-30).ln();
                let denom = lm - 2.0 * mc + lp;
                let offset = if denom.abs() > 1e-12 {
                    (0.5 * (lm - lp) / denom).clamp(-0.5, 0.5)
                } else {
                    0.0
                };
                let f_para = (k as f64 + offset) * bin_hz;
                let (freq, phase_valid) = if frame_idx > 0
                    && prev_mag[k] > 0.2 * m
                    && prev_mag[k] < 5.0 * m
                {
                    let expected = TWO_PI * (k as f64) * (hop as f64) / (win as f64);
                    let mut dphi = phase[k] - prev_phase[k] - expected;
                    dphi -= TWO_PI * (dphi / TWO_PI).round();
                    let f_phase =
                        ((k as f64) + dphi * (win as f64) / (TWO_PI * hop as f64)) * bin_hz;
                    if (f_phase - f_para).abs() <= 1.2 * bin_hz {
                        (f_phase, true)
                    } else {
                        (f_para, false)
                    }
                } else {
                    (f_para, false)
                };
                if freq >= PITCH_MIN_HZ && freq <= 0.42 * sample_rate {
                    peaks.push(SpectralPeak {
                        freq,
                        mag: m,
                        phase_valid,
                    });
                }
            }
            peaks.sort_by(|a, b| b.mag.total_cmp(&a.mag));
            peaks.truncate(16);
        }
        prev_mag.copy_from_slice(&mag);
        prev_phase.copy_from_slice(&phase);
        out.push(peaks);
    }
    out
}

/// Stabilize the wow and flutter of one signal and return the corrected
/// samples together with the largest sample the correction moved and the
/// measured drift trace.
///
/// Short zero-phase Hann STFT frames (around 21 ms with 75% overlap) detect
/// prominent narrowband tonal partials above the mains band (`>= 85 Hz`).
/// Each partial's instantaneous frequency is refined by phase derivative
/// between consecutive frames, linked into continuous tracks across frames,
/// and compared against each track's own median frequency so quiet gaps and
/// distinct musical notes never create spurious drift or cycle slips.
/// Per-frame relative speed deviations combine across active tracks by
/// magnitude-weighted median, integrate into a time-warp drift curve, are
/// high-passed against `tempo_trend` so slow tempo survives, and are inverted
/// monotonically with cubic interpolation.
pub fn stabilize_pitch(
    samples: &[f64],
    sample_rate: f64,
    frame_ms: f64,
    lag_ms: f64,
    confidence: f64,
    trend_frames: usize,
    strength: f64,
) -> (Vec<f64>, f64, Vec<f64>) {
    let workers = bounded_workers(samples.len().div_ceil(16_384).max(1), 256 * 1024);
    let n = samples.len();
    let strength = strength.clamp(0.0, 1.0);
    let frame_raw = ((frame_ms * sample_rate) / 1000.0).round() as usize;
    let max_lag = ((lag_ms * sample_rate) / 1000.0).round() as usize;
    if n == 0
        || strength == 0.0
        || sample_rate <= 0.0
        || frame_raw < MIN_FRAME
        || frame_raw > n
        || max_lag == 0
    {
        return (samples.to_vec(), 0.0, Vec::new());
    }
    let win = ((0.021_333 * sample_rate).round() as usize)
        .next_power_of_two()
        .clamp(256, 4096);
    if n < win {
        return (samples.to_vec(), 0.0, Vec::new());
    }
    let hop = (win / 4).max(1);
    let n_frames = (n - win) / hop + 1;
    if n_frames < 5 {
        return (samples.to_vec(), 0.0, Vec::new());
    }
    let bins = win / 2 + 1;
    let half_win = win / 2;
    let window: Vec<f64> = (0..win)
        .map(|i| 0.5 - 0.5 * (TWO_PI * i as f64 / win as f64).cos())
        .collect();
    let min_bin = 2usize.min(bins.saturating_sub(3));
    let max_bin = ((0.42 * win as f64).floor() as usize).min(bins.saturating_sub(3));
    if min_bin >= max_bin {
        return (samples.to_vec(), 0.0, Vec::new());
    }
    let min_prominence = 3.0 + 5.0 * confidence.clamp(0.0, 1.0);
    let max_speed_dev = (lag_ms / (frame_ms * 0.5).max(1.0)).clamp(0.02, 0.15);
    let max_hop_ratio = (max_speed_dev * 0.6).clamp(0.025, 0.048);
    let bin_hz = sample_rate / win as f64;

    let stft_workers = workers.max(1).min(n_frames / 16).max(1);
    let all_peaks: Vec<Vec<SpectralPeak>> = if stft_workers <= 1 || n_frames < 64 {
        extract_pitch_frame_peaks(
            samples,
            &window,
            win,
            half_win,
            hop,
            bins,
            min_bin,
            max_bin,
            min_prominence,
            bin_hz,
            sample_rate,
            0,
            n_frames,
        )
    } else {
        let chunk = n_frames.div_ceil(stft_workers);
        std::thread::scope(|scope| {
            let mut handles = Vec::with_capacity(stft_workers);
            for f_start in (0..n_frames).step_by(chunk) {
                let f_end = (f_start + chunk).min(n_frames);
                let win_ref = &window;
                handles.push(scope.spawn(move || {
                    extract_pitch_frame_peaks(
                        samples,
                        win_ref,
                        win,
                        half_win,
                        hop,
                        bins,
                        min_bin,
                        max_bin,
                        min_prominence,
                        bin_hz,
                        sample_rate,
                        f_start,
                        f_end,
                    )
                }));
            }
            let mut combined = Vec::with_capacity(n_frames);
            for h in handles {
                combined.extend(h.join().expect("pitch STFT worker"));
            }
            combined
        })
    };

    let mut active_tracks: Vec<PartialTrack> = Vec::new();
    let mut finished_tracks: Vec<PartialTrack> = Vec::new();
    for (frame_idx, peaks) in all_peaks.into_iter().enumerate() {
        // Greedily link the strongest peaks to existing active tracks within
        // `max_hop_ratio`, closing unmatched tracks and starting new tracks for
        // newly appearing partials.
        let mut used_track = vec![false; active_tracks.len()];
        let mut spawned: Vec<PartialTrack> = Vec::new();
        for peak in peaks {
            let mut best: Option<(usize, f64)> = None;
            for (ti, track) in active_tracks.iter().enumerate() {
                if used_track[ti] {
                    continue;
                }
                let rel = (peak.freq - track.last_freq).abs() / track.last_freq.max(1e-9);
                if rel <= max_hop_ratio && best.is_none_or(|(_, d)| rel < d) {
                    best = Some((ti, rel));
                }
            }
            if let Some((ti, _)) = best {
                used_track[ti] = true;
                let track = &mut active_tracks[ti];
                let amp_stable =
                    peak.mag >= 0.5 * track.last_mag && peak.mag <= 2.0 * track.last_mag;
                track.points.push((
                    frame_idx,
                    peak.freq,
                    peak.mag,
                    peak.phase_valid && amp_stable,
                ));
                track.last_freq = peak.freq;
                track.last_mag = peak.mag;
            } else {
                spawned.push(PartialTrack {
                    last_freq: peak.freq,
                    last_mag: peak.mag,
                    points: vec![(frame_idx, peak.freq, peak.mag, false)],
                });
            }
        }
        let mut next_active = Vec::with_capacity(active_tracks.len() + spawned.len());
        for (ti, track) in active_tracks.into_iter().enumerate() {
            if used_track[ti] {
                next_active.push(track);
            } else {
                finished_tracks.push(track);
            }
        }
        next_active.extend(spawned);
        active_tracks = next_active;
    }
    finished_tracks.extend(active_tracks);

    let min_track_len = if n_frames >= 12 { 8 } else { 3 };
    let mut frame_votes: Vec<Vec<(f64, f64)>> = vec![Vec::new(); n_frames];
    for track in finished_tracks {
        if track.points.len() < min_track_len {
            continue;
        }
        // Trim two frames from interior track boundaries (where an onset or
        // offset gate straddles the Hann window) while keeping edges that run
        // right up to the start or end of the file.
        let start_trim = if track.points[0].0 == 0 { 0 } else { 2 };
        let end_trim = if track.points.last().is_some_and(|p| p.0 + 1 == n_frames) {
            0
        } else {
            2
        };
        if start_trim + end_trim >= track.points.len() {
            continue;
        }
        let interior = &track.points[start_trim..track.points.len() - end_trim];
        let mut freqs: Vec<f64> = interior.iter().filter(|p| p.3).map(|p| p.1).collect();
        if freqs.len() < 4 {
            continue;
        }
        let Some(f_ref) = median_of(&mut freqs) else {
            continue;
        };
        if f_ref <= 0.0 {
            continue;
        }
        for &(f_idx, freq, m, valid) in interior {
            if !valid {
                continue;
            }
            let eps = ((freq - f_ref) / f_ref).clamp(-max_speed_dev, max_speed_dev);
            frame_votes[f_idx].push((eps, m));
        }
    }

    let mut eps_frame = vec![0.0f64; n_frames];
    let mut any_vote = false;
    for (i, votes) in frame_votes.iter_mut().enumerate() {
        if votes.is_empty() {
            continue;
        }
        any_vote = true;
        votes.sort_by(|a, b| a.0.total_cmp(&b.0));
        let total_w: f64 = votes.iter().map(|(_, w)| *w).sum();
        let half_w = 0.5 * total_w;
        let mut acc = 0.0;
        let mut chosen = votes[votes.len() / 2].0;
        for &(eps, w) in votes.iter() {
            acc += w;
            if acc >= half_w {
                chosen = eps;
                break;
            }
        }
        eps_frame[i] = chosen;
    }
    if !any_vote {
        return (samples.to_vec(), 0.0, Vec::new());
    }

    // Integrate relative speed deviations into sample-delay drift aligned to
    // each STFT frame center `i * hop + half_win`.
    let mut drift = vec![0.0f64; n_frames];
    for i in 1..n_frames {
        drift[i] = drift[i - 1] - eps_frame[i] * hop as f64;
    }

    let caller_hop_s = (frame_ms * 0.5 / 1000.0).max(0.001);
    let trend_s = (trend_frames.clamp(MIN_TREND, MAX_TREND) as f64) * caller_hop_s;
    let stft_trend = ((trend_s * sample_rate / hop as f64).round() as usize)
        .clamp(MIN_TREND, n_frames.max(MIN_TREND));
    let trend = tempo_trend(&drift, stft_trend);
    let correction: Vec<f64> = drift
        .iter()
        .zip(&trend)
        .map(|(d, t)| strength * (d - t))
        .collect();

    // Build the monotone warped-time map `tau[u] = u - correction(u)` and
    // invert `tau(u) = m` exactly so both tiny flutter and large slow wow undo
    // cleanly without second-order FM distortion.
    let warp_workers = workers.max(1).min(n / 16_384).max(1);
    let mut tau = vec![0.0; n];
    if warp_workers <= 1 || n < 32_768 {
        for (m, slot) in tau.iter_mut().enumerate() {
            let position = (m as f64 - half_win as f64) / hop as f64;
            *slot = m as f64 - cubic_sample(&correction, position);
        }
    } else {
        let chunk = n.div_ceil(warp_workers);
        std::thread::scope(|scope| {
            let corr_ref = &correction;
            for (band, dst) in tau.chunks_mut(chunk).enumerate() {
                let base = band * chunk;
                scope.spawn(move || {
                    for (off, slot) in dst.iter_mut().enumerate() {
                        let m = base + off;
                        let position = (m as f64 - half_win as f64) / hop as f64;
                        *slot = m as f64 - cubic_sample(corr_ref, position);
                    }
                });
            }
        });
    }
    for m in 1..n {
        let min_next = tau[m - 1] + 0.25;
        if tau[m] < min_next {
            tau[m] = min_next;
        }
    }

    let mut out = vec![0.0; n];
    let max_shift = if warp_workers <= 1 || n < 32_768 {
        let mut max_s = 0.0f64;
        let mut cursor = 0usize;
        for (m, dst) in out.iter_mut().enumerate() {
            let target = m as f64;
            let source_pos = if target <= tau[0] {
                0.0
            } else if target >= tau[n - 1] {
                (n - 1) as f64
            } else {
                while cursor + 1 < n && tau[cursor + 1] < target {
                    cursor += 1;
                }
                let t0 = tau[cursor];
                let t1 = tau[cursor + 1];
                let frac = if (t1 - t0).abs() > 1e-12 {
                    ((target - t0) / (t1 - t0)).clamp(0.0, 1.0)
                } else {
                    0.0
                };
                cursor as f64 + frac
            };
            max_s = max_s.max((source_pos - target).abs());
            *dst = cubic_sample(samples, source_pos);
        }
        max_s
    } else {
        let chunk = n.div_ceil(warp_workers);
        std::thread::scope(|scope| {
            let tau_ref = &tau;
            let mut handles = Vec::with_capacity(warp_workers);
            for (band, dst) in out.chunks_mut(chunk).enumerate() {
                let m_start = band * chunk;
                handles.push(scope.spawn(move || {
                    let mut local_shift = 0.0f64;
                    let mut cursor = if (m_start as f64) <= tau_ref[0] {
                        0
                    } else {
                        tau_ref[1..].partition_point(|&v| v < (m_start as f64))
                    };
                    for (off, slot) in dst.iter_mut().enumerate() {
                        let m = m_start + off;
                        let target = m as f64;
                        let source_pos = if target <= tau_ref[0] {
                            0.0
                        } else if target >= tau_ref[n - 1] {
                            (n - 1) as f64
                        } else {
                            while cursor + 1 < n && tau_ref[cursor + 1] < target {
                                cursor += 1;
                            }
                            let t0 = tau_ref[cursor];
                            let t1 = tau_ref[cursor + 1];
                            let frac = if (t1 - t0).abs() > 1e-12 {
                                ((target - t0) / (t1 - t0)).clamp(0.0, 1.0)
                            } else {
                                0.0
                            };
                            cursor as f64 + frac
                        };
                        local_shift = local_shift.max((source_pos - target).abs());
                        *slot = cubic_sample(samples, source_pos);
                    }
                    local_shift
                }));
            }
            handles
                .into_iter()
                .map(|h| h.join().expect("pitch resample worker"))
                .fold(0.0, f64::max)
        })
    };
    (out, max_shift, drift)
}

/// A cubic interpolation of `signal` at the fractional position `position`,
/// by the Catmull-Rom kernel through the four surrounding samples. Positions
/// outside the signal clamp to its ends.
fn cubic_sample(signal: &[f64], position: f64) -> f64 {
    let n = signal.len();
    if n == 0 {
        return 0.0;
    }
    if n == 1 {
        return signal[0];
    }
    let position = position.clamp(0.0, (n - 1) as f64);
    let base = position.floor() as usize;
    let base = base.min(n - 2);
    let t = position - base as f64;
    let at = |index: usize| signal[index.min(n - 1)];
    let y1 = at(base);
    let y2 = at(base + 1);
    // At the ends of the signal the kernel extrapolates the missing
    // neighbour along the line through the two samples it has, so the
    // kernel stays exact on a straight line at every position.
    let y0 = if base == 0 { 2.0 * y1 - y2 } else { at(base - 1) };
    let y3 = if base + 2 >= n { 2.0 * y2 - y1 } else { at(base + 2) };
    y1
        + 0.5
            * t
            * (y2 - y0
                + t * (2.0 * y0 - 5.0 * y1 + 4.0 * y2 - y3 + t * (3.0 * (y1 - y2) + y3 - y0)))
}

/// The tempo trend of `values`: a global least-squares line plus the mean of
/// the residual over a window that shrinks at the ends. In the interior this
/// is the centred moving average of the trace, so the trend drops the wobble
/// and keeps the tempo there; at the ends the window shrinks instead of
/// extending the trace along a fitted slope, so a steady tempo survives the
/// average at the ends exactly instead of being bent by the wobble that
/// happens to sit at an end. The window is forced odd so the average stays
/// centred on its own sample.
fn tempo_trend(values: &[f64], window: usize) -> Vec<f64> {
    let n = values.len();
    if n == 0 {
        return Vec::new();
    }
    let window = (window.clamp(1, 2 * n + 1)) | 1;
    let half = window / 2;
    // The global least-squares line of the trace: the tempo it carries.
    let mean_i = (n - 1) as f64 / 2.0;
    let mean_v = values.iter().sum::<f64>() / n as f64;
    let mut num = 0.0;
    let mut den = 0.0;
    for (i, v) in values.iter().enumerate() {
        let x = i as f64 - mean_i;
        num += x * (v - mean_v);
        den += x * x;
    }
    let slope = if den.abs() < 1e-12 { 0.0 } else { num / den };
    let line = |i: f64| mean_v + slope * (i - mean_i);
    // The trend is the line plus the mean residual of the trace around it,
    // averaged over the window that is available at each position.
    let mut out = Vec::with_capacity(n);
    for j in 0..n {
        let lo = j.saturating_sub(half);
        let hi = (j + half).min(n - 1);
        let mut sum = 0.0;
        for i in lo..=hi {
            sum += values[i] - line(i as f64);
        }
        out.push(line(j as f64) + sum / (hi - lo + 1) as f64);
    }
    out
}

/// The median of `values`, which is sorted in place. An empty slice has no
/// median.
fn median_of(values: &mut Vec<f64>) -> Option<f64> {
    if values.is_empty() {
        return None;
    }
    values.sort_by(f64::total_cmp);
    Some(values[values.len() / 2])
}

// ---------------------------------------------------------------- hum

/// Measure the mains frequency of one signal. The signal is correlated
/// against a sine and a cosine at fifty and sixty hertz over whole cycles of
/// each candidate, so the measure does not leak into its neighbours, and the
/// candidate with the larger correlation wins. A tie holds the first
/// candidate.
pub fn measure_mains(samples: &[f64], sample_rate: f64) -> f64 {
    let mut best = (50.0, correlate_hum(samples, sample_rate, 50.0));
    let sixty = correlate_hum(samples, sample_rate, 60.0);
    if sixty > best.1 {
        best = (60.0, sixty);
    }
    best.0
}

/// The correlation of `samples` against a unit-amplitude sine at `hertz`,
/// taken over whole cycles of the candidate.
fn correlate_hum(samples: &[f64], sample_rate: f64, hertz: f64) -> f64 {
    let n = samples.len();
    if n == 0 || sample_rate <= 0.0 || hertz <= 0.0 {
        return 0.0;
    }
    let cycles = ((n as f64 * hertz) / sample_rate).floor() as usize;
    if cycles == 0 {
        return 0.0;
    }
    let used = (((cycles as f64 * sample_rate) / hertz).round() as usize).min(n);
    let mut sine_total = 0.0;
    let mut cosine_total = 0.0;
    let step = TWO_PI * hertz / sample_rate;
    for i in 0..used {
        let (s, c) = (step * i as f64).sin_cos();
        sine_total += samples[i] * s;
        cosine_total += samples[i] * c;
    }
    (sine_total * sine_total + cosine_total * cosine_total).sqrt() / used as f64
}

/// The amplitude of the mains component of `samples`, at `hertz`, as a
/// fraction of full scale. This is the hum level a repair report reads before
/// and after the notch: the correlation of the signal against a unit-amplitude
/// sine at the mains frequency, over whole cycles of it.
pub fn hum_level(samples: &[f64], sample_rate: f64, hertz: f64) -> f64 {
    correlate_hum(samples, sample_rate, hertz)
}

/// Remove the mains hum and its harmonics from `samples` with a cascade of
/// second-order notches. The number of notches applied is returned.
///
/// The notches run from `hertz` up to `harmonics` times it, stopping at the
/// fold-back frequency of the rate. Each notch is a second-order section
/// whose zeros sit on the unit circle at the notch frequency, so the steady
/// state at the notch frequency is exactly zero, and whose poles sit just
/// inside it. The pole radius follows from `bandwidth_hz`: a narrow notch
/// needs a radius close to one.
pub fn notch_hum(
    samples: &mut [f64],
    sample_rate: f64,
    hertz: f64,
    bandwidth_hz: f64,
    harmonics: usize,
) -> usize {
    if samples.is_empty() || hertz <= 0.0 || sample_rate <= 0.0 {
        return 0;
    }
    let fold = sample_rate / 2.0;
    let mut applied = 0;
    let mut frequency = hertz;
    while frequency <= fold && applied < harmonics {
        let width = bandwidth_hz
            .clamp(0.1, MAX_HUM_BANDWIDTH * sample_rate)
            .min(frequency);
        // The half-power points of the section sit at this distance from the
        // centre in radians; the radius that puts them there is the answer.
        let omega = TWO_PI * width / sample_rate;
        let radius = (1.0 - omega / 2.0).clamp(0.0, 0.999_999);
        apply_notch(samples, frequency, sample_rate, radius);
        applied += 1;
        frequency += hertz;
    }
    applied
}

/// One second-order notch at `hertz` with the pole radius `radius`, in
/// direct form II transposed, which keeps its state to two numbers.
fn apply_notch(samples: &mut [f64], hertz: f64, sample_rate: f64, radius: f64) {
    let omega = TWO_PI * hertz / sample_rate;
    let cos = omega.cos();
    let b0 = 1.0;
    let b1 = -2.0 * cos;
    let b2 = 1.0;
    let a1 = -2.0 * radius * cos;
    let a2 = radius * radius;
    let (mut s1, mut s2) = (0.0, 0.0);
    for sample in samples.iter_mut() {
        let input = *sample;
        let output = b0 * input + s1;
        s1 = b1 * input + s2 - a1 * output;
        s2 = b2 * input - a2 * output;
        *sample = output;
    }
}

// ---------------------------------------------------------------- hiss

/// The broadband noise floor of every bin of one signal, measured without
/// modifying the signal.
///
/// The signal is analysed in overlapping Hann frames. The quietest share of
/// active (non-silent) frames gives a raw per-bin magnitude floor, which is
/// then capped by a local spectral valley quantile across neighboring
/// frequency bins (`±HISS_VALLEY_RADIUS`). On gapped material the quiet frames
/// already contain only hiss so the raw floor survives intact; on continuous
/// tonal material with no quiet gaps, narrowband programme peaks stand far
/// above their surrounding frequency bins and are capped down to the local
/// broadband valley so programme tones are never subtracted as hiss.
///
/// A signal shorter than one frame measures a zero floor of every bin.
pub fn noise_floor(samples: &[f64], settings: &Settings) -> Vec<f64> {
    let workers = bounded_workers(samples.len().div_ceil(16_384).max(1), 256 * 1024);
    let n = samples.len();
    let frame = settings
        .hiss_frame
        .clamp(MIN_HISS_FRAME, MAX_HISS_FRAME)
        .next_power_of_two()
        .min(MAX_HISS_FRAME);
    let bins = frame / 2 + 1;
    if n < frame {
        return vec![0.0; bins];
    }
    let hop = frame / 2;
    let window: Vec<f64> = (0..frame)
        .map(|i| 0.5 - 0.5 * (TWO_PI * i as f64 / frame as f64).cos())
        .collect();
    let mut padded = vec![0.0; n + 2 * hop];
    padded[hop..hop + n].copy_from_slice(samples);
    let total = padded.len();
    let last_start = total - frame;
    let n_frames = last_start / hop + 1;
    let mut mags_all = vec![0.0; n_frames * bins];
    let mut energies = vec![0.0; n_frames];

    let stft_workers = workers.max(1).min(n_frames / 16).max(1);
    if stft_workers <= 1 || n_frames < 32 {
        let mut real = vec![0.0; frame];
        let mut imag = vec![0.0; frame];
        for frame_index in 0..n_frames {
            let start = (frame_index * hop).min(last_start);
            for i in 0..frame {
                real[i] = padded[start + i] * window[i];
                imag[i] = 0.0;
            }
            fft(&mut real, &mut imag);
            let mut energy = 0.0;
            for bin in 0..bins {
                let mag = (real[bin] * real[bin] + imag[bin] * imag[bin]).sqrt();
                mags_all[frame_index * bins + bin] = mag;
                energy += mag * mag;
            }
            energies[frame_index] = energy;
        }
    } else {
        let chunk_frames = n_frames.div_ceil(stft_workers);
        std::thread::scope(|scope| {
            let pad_ref = &padded;
            let win_ref = &window;
            for (band, (mags_chunk, energy_chunk)) in mags_all
                .chunks_mut(chunk_frames * bins)
                .zip(energies.chunks_mut(chunk_frames))
                .enumerate()
            {
                let base_frame = band * chunk_frames;
                scope.spawn(move || {
                    let mut real = vec![0.0; frame];
                    let mut imag = vec![0.0; frame];
                    for (local_idx, energy_slot) in energy_chunk.iter_mut().enumerate() {
                        let start = ((base_frame + local_idx) * hop).min(last_start);
                        for i in 0..frame {
                            real[i] = pad_ref[start + i] * win_ref[i];
                            imag[i] = 0.0;
                        }
                        fft(&mut real, &mut imag);
                        let mut energy = 0.0;
                        let row = &mut mags_chunk[local_idx * bins..(local_idx + 1) * bins];
                        for bin in 0..bins {
                            let mag = (real[bin] * real[bin] + imag[bin] * imag[bin]).sqrt();
                            row[bin] = mag;
                            energy += mag * mag;
                        }
                        *energy_slot = energy;
                    }
                });
            }
        });
    }
    // Exclude digital-zero leader/trailer frames when active frames exist so
    // silent padding never zeroes out the real tape hiss measurement.
    let mut order: Vec<usize> = (0..n_frames)
        .filter(|&idx| energies[idx] > 1e-18)
        .collect();
    if order.is_empty() {
        return vec![0.0; bins];
    }
    order.sort_by(|a, b| {
        energies[*a]
            .partial_cmp(&energies[*b])
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    let quiet = ((order.len() as f64) * HISS_QUIET_SHARE).ceil() as usize;
    let quiet = quiet.clamp(1, order.len());
    let mut raw_floor = vec![0.0; bins];
    for bin in 0..bins {
        let mut sum = 0.0;
        for &frame_index in order.iter().take(quiet) {
            sum += mags_all[frame_index * bins + bin];
        }
        raw_floor[bin] = sum / quiet as f64;
    }
    // Separate broadband hiss from continuous narrowband tonal programme by
    // capping each bin at the local spectral valley across its neighbouring
    // frequency bins. On pure broadband hiss, every bin sits near the local
    // valley; on continuous tones, sharp tonal peaks exceed the valley by
    // orders of magnitude and are reduced to the true broadband hiss level.
    let mut floor = vec![0.0; bins];
    let mut band = Vec::with_capacity(2 * HISS_VALLEY_RADIUS + 1);
    for bin in 0..bins {
        let lo = bin.saturating_sub(HISS_VALLEY_RADIUS);
        let hi = (bin + HISS_VALLEY_RADIUS).min(bins - 1);
        band.clear();
        band.extend_from_slice(&raw_floor[lo..=hi]);
        band.sort_by(f64::total_cmp);
        // 35th percentile sits cleanly in the broadband valleys even on rich
        // harmonic programme while staying within ~5% of the true hiss mean on
        // broadband noise (compensated by the 1.10 factor).
        let q_idx = ((band.len() - 1) * 35) / 100;
        let valley = band[q_idx] * 1.10;
        floor[bin] = raw_floor[bin].min(valley);
    }
    floor
}

/// The noise floor of one signal as a single level, as a fraction of full
/// scale. The per-bin floors are put back together with Parseval's identity:
/// the direct current and the fold-back bin count once, every other bin
/// counts twice, and the total is divided by the frame length.
fn floor_level(bins: &[f64]) -> f64 {
    if bins.len() < 2 {
        return 0.0;
    }
    let frame = (bins.len() - 1) * 2;
    let mut inner = 0.0;
    for &mag in &bins[1..bins.len() - 1] {
        inner += mag * mag;
    }
    let last = bins[bins.len() - 1];
    let first = bins[0];
    let energy = first * first + 2.0 * inner + last * last;
    energy.max(0.0).sqrt() / frame as f64
}

/// Reduce the tape hiss of one signal and return the cleaned samples
/// together with the measured noise floor of every bin.
///
/// A signal shorter than one frame, or an over-subtraction of zero, passes
/// through untouched.
pub fn reduce_hiss(samples: &[f64], settings: &Settings) -> (Vec<f64>, Vec<f64>) {
    let workers = bounded_workers(samples.len().div_ceil(16_384).max(1), 256 * 1024);
    let n = samples.len();
    let frame = settings
        .hiss_frame
        .clamp(MIN_HISS_FRAME, MAX_HISS_FRAME)
        .next_power_of_two()
        .min(MAX_HISS_FRAME);
    if n < frame || settings.hiss_oversubtraction <= 0.0 {
        return (samples.to_vec(), Vec::new());
    }
    let hop = frame / 2;
    let bins = frame / 2 + 1;
    let oversub = settings.hiss_oversubtraction.clamp(0.0, MAX_OVERSUB);
    let floor_fraction = settings.hiss_floor.clamp(0.0, MAX_FLOOR);
    let floor = noise_floor(samples, settings);
    let window: Vec<f64> = (0..frame)
        .map(|i| 0.5 - 0.5 * (TWO_PI * i as f64 / frame as f64).cos())
        .collect();
    let mut padded = vec![0.0; n + 2 * hop];
    padded[hop..hop + n].copy_from_slice(samples);
    let total = padded.len();
    let last_start = total - frame;

    let mut starts = Vec::with_capacity(last_start / hop + 2);
    let mut s = 0usize;
    loop {
        starts.push(s);
        if s >= last_start {
            break;
        }
        s = (s + hop).min(last_start);
    }

    let mut out = vec![0.0; total];
    let mut counts = vec![0.0; total];
    let stft_workers = workers.max(1).min(starts.len() / 16).max(1);
    if stft_workers <= 1 || starts.len() < 32 {
        let mut real = vec![0.0; frame];
        let mut imag = vec![0.0; frame];
        for &start in &starts {
            for i in 0..frame {
                real[i] = padded[start + i] * window[i];
                imag[i] = 0.0;
            }
            fft(&mut real, &mut imag);
            for bin in 0..bins {
                let mags = (real[bin] * real[bin] + imag[bin] * imag[bin]).sqrt();
                let held = floor[bin];
                let scale = if mags > 1e-12 && held > 0.0 {
                    let target = (mags - oversub * held)
                        .max(floor_fraction * held)
                        .min(mags);
                    target / mags
                } else {
                    1.0
                };
                real[bin] *= scale;
                imag[bin] *= scale;
            }
            for bin in 1..bins - 1 {
                real[frame - bin] = real[bin];
                imag[frame - bin] = -imag[bin];
            }
            ifft(&mut real, &mut imag);
            for i in 0..frame {
                out[start + i] += real[i] * window[i];
                counts[start + i] += window[i] * window[i];
            }
        }
    } else {
        let chunk_len = starts.len().div_ceil(stft_workers).max(2);
        let partials = std::thread::scope(|scope| {
            let pad_ref = &padded;
            let win_ref = &window;
            let floor_ref = &floor;
            let mut handles = Vec::with_capacity(stft_workers);
            for chunk in starts.chunks(chunk_len) {
                handles.push(scope.spawn(move || {
                    let first_start = chunk[0];
                    let end_pos = chunk[chunk.len() - 1] + frame;
                    let span = end_pos - first_start;
                    let mut local_out = vec![0.0; span];
                    let mut local_counts = vec![0.0; span];
                    let mut real = vec![0.0; frame];
                    let mut imag = vec![0.0; frame];
                    for &start in chunk {
                        for i in 0..frame {
                            real[i] = pad_ref[start + i] * win_ref[i];
                            imag[i] = 0.0;
                        }
                        fft(&mut real, &mut imag);
                        for bin in 0..bins {
                            let mags = (real[bin] * real[bin] + imag[bin] * imag[bin]).sqrt();
                            let held = floor_ref[bin];
                            let scale = if mags > 1e-12 && held > 0.0 {
                                let target = (mags - oversub * held)
                                    .max(floor_fraction * held)
                                    .min(mags);
                                target / mags
                            } else {
                                1.0
                            };
                            real[bin] *= scale;
                            imag[bin] *= scale;
                        }
                        for bin in 1..bins - 1 {
                            real[frame - bin] = real[bin];
                            imag[frame - bin] = -imag[bin];
                        }
                        ifft(&mut real, &mut imag);
                        let rel = start - first_start;
                        for i in 0..frame {
                            local_out[rel + i] += real[i] * win_ref[i];
                            local_counts[rel + i] += win_ref[i] * win_ref[i];
                        }
                    }
                    (first_start, local_out, local_counts)
                }));
            }
            handles
                .into_iter()
                .map(|h| h.join().expect("hiss reduction worker"))
                .collect::<Vec<_>>()
        });
        for (first_start, local_out, local_counts) in partials {
            for (j, (&o, &c)) in local_out.iter().zip(&local_counts).enumerate() {
                out[first_start + j] += o;
                counts[first_start + j] += c;
            }
        }
    }
    let mut cleaned = Vec::with_capacity(n);
    for i in 0..n {
        let position = hop + i;
        cleaned.push(if counts[position] > 1e-12 {
            out[position] / counts[position]
        } else {
            samples[i]
        });
    }
    (cleaned, floor)
}

// ---------------------------------------------------------------- fourier

/// An in-place iterative radix-two fast Fourier transform. The length must
/// be a power of two. The transform is the analysis direction: positive
/// frequencies land in the first half of the buffer.
fn fft(real: &mut [f64], imag: &mut [f64]) {
    let n = real.len();
    assert!(n.is_power_of_two(), "The transform length is a power of two");
    assert_eq!(n, imag.len());
    let mut target = 0usize;
    for i in 1..n {
        let mut bit = n >> 1;
        while target & bit != 0 {
            target ^= bit;
            bit >>= 1;
        }
        target |= bit;
        if i < target {
            real.swap(i, target);
            imag.swap(i, target);
        }
    }
    let mut length = 2;
    while length <= n {
        let angle = -TWO_PI / length as f64;
        let (step_re, step_im) = angle.sin_cos();
        let (step_re, step_im) = (step_im, step_re);
        let mut start = 0;
        while start < n {
            let mut twiddle_re = 1.0;
            let mut twiddle_im = 0.0;
            for offset in 0..length / 2 {
                let left = start + offset;
                let right = left + length / 2;
                let (a_re, a_im) = (real[left], imag[left]);
                let b_re = twiddle_re * real[right] - twiddle_im * imag[right];
                let b_im = twiddle_re * imag[right] + twiddle_im * real[right];
                real[left] = a_re + b_re;
                imag[left] = a_im + b_im;
                real[right] = a_re - b_re;
                imag[right] = a_im - b_im;
                let next_re = twiddle_re * step_re - twiddle_im * step_im;
                twiddle_im = twiddle_re * step_im + twiddle_im * step_re;
                twiddle_re = next_re;
            }
            start += length;
        }
        length <<= 1;
    }
}

/// The inverse of [`fft`]: the conjugate transform divided by the length.
fn ifft(real: &mut [f64], imag: &mut [f64]) {
    for value in imag.iter_mut() {
        *value = -*value;
    }
    fft(real, imag);
    for value in imag.iter_mut() {
        *value = -*value;
    }
    let n = real.len() as f64;
    for i in 0..real.len() {
        real[i] /= n;
        imag[i] /= n;
    }
}

// ---------------------------------------------------------------- repair

/// Run the whole repair over one track. The stages run in order:
/// 1. de-click, 2. mains hum notch, 3. pitch/wow stabilization, 4. hiss
/// reduction. Each stage is skipped when its setting is off. A rate outside
/// the supported range passes the samples through untouched.
pub fn repair(track: &Track, settings: &Settings) -> Repaired {
    let mut samples = track.samples.clone();
    let rate = track.sample_rate;
    let level_in = track.rms();
    let mut report = Report {
        hum_hz: 0.0,
        clicks: 0,
        pitch_max_shift: 0.0,
        level_in,
        level_out: level_in,
        hum_level_in: 0.0,
        hum_level_out: 0.0,
        noise_floor_in: 0.0,
        noise_floor_out: 0.0,
    };
    if samples.is_empty() || rate < MIN_RATE || rate > MAX_RATE {
        return Repaired { samples, report };
    }
    report.noise_floor_in = floor_level(&noise_floor(&samples, settings));
    if settings.de_click {
        report.clicks = de_click(
            &mut samples,
            settings.click_threshold,
            settings.click_window,
            settings.click_max_run,
        );
    }
    // Resolve and notch mains hum before pitch stabilization so steady 50/60 Hz
    // hum cannot bias wow-and-flutter tracking.
    let hertz = match settings.mains {
        Mains::Measured => measure_mains(&samples, rate),
        Mains::Fifty => 50.0,
        Mains::Sixty => 60.0,
    };
    report.hum_level_in = hum_level(&track.samples, rate, hertz);
    if settings.hum {
        let applied = notch_hum(
            &mut samples,
            rate,
            hertz,
            settings.hum_bandwidth_hz,
            settings
                .hum_harmonics
                .clamp(MIN_HUM_HARMONIC, MAX_HUM_HARMONIC),
        );
        report.hum_hz = if applied == 0 { 0.0 } else { hertz };
    }
    if settings.stabilize {
        let frame_samples = (settings.pitch_frame_ms * rate / 1000.0)
            .round()
            .max(MIN_FRAME as f64) as usize;
        let hop = (frame_samples / 2).max(1);
        let trend = (settings.pitch_trend_s.max(0.05) * rate / hop as f64)
            .round()
            .clamp(MIN_TREND as f64, MAX_TREND as f64) as usize;
        let (corrected, shift, _) = stabilize_pitch(
            &samples,
            rate,
            settings.pitch_frame_ms,
            settings.pitch_lag_ms,
            settings.pitch_confidence.clamp(0.0, 1.0),
            trend,
            settings.pitch_strength,
        );
        samples = corrected;
        report.pitch_max_shift = shift;
    }
    if settings.hiss {
        let (cleaned, _) = reduce_hiss(&samples, settings);
        samples = cleaned;
    }
    report.level_out = rms_of(&samples);
    report.hum_level_out = hum_level(&samples, rate, hertz);
    report.noise_floor_out = floor_level(&noise_floor(&samples, settings));
    Repaired { samples, report }
}

/// Measure one track without changing it. Every stage of the repair is run on
/// a copy or measured on the signal as recorded, and the report carries the
/// mains frequency, the hum level, the noise floor and the number of impulse
/// runs a repair would rebuild. The level in and the level out are the same:
/// nothing was changed.
pub fn measure(track: &Track, settings: &Settings) -> Report {
    let rate = track.sample_rate;
    let level = track.rms();
    let mut report = Report {
        hum_hz: 0.0,
        clicks: 0,
        pitch_max_shift: 0.0,
        level_in: level,
        level_out: level,
        hum_level_in: 0.0,
        hum_level_out: 0.0,
        noise_floor_in: 0.0,
        noise_floor_out: 0.0,
    };
    if track.samples.is_empty() || rate < MIN_RATE || rate > MAX_RATE {
        return report;
    }
    let mut counted = track.samples.clone();
    report.clicks = de_click(
        &mut counted,
        settings.click_threshold,
        settings.click_window,
        settings.click_max_run,
    );
    let hertz = match settings.mains {
        Mains::Measured => measure_mains(&counted, rate),
        Mains::Fifty => 50.0,
        Mains::Sixty => 60.0,
    };
    report.hum_hz = hertz;
    let floor = floor_level(&noise_floor(&track.samples, settings));
    report.noise_floor_in = floor;
    report.noise_floor_out = floor;
    let hum = hum_level(&track.samples, rate, hertz);
    report.hum_level_in = hum;
    report.hum_level_out = hum;
    report
}

/// The root-mean-square level of a sample slice.
fn rms_of(samples: &[f64]) -> f64 {
    if samples.is_empty() {
        return 0.0;
    }
    let mut total = 0.0;
    for sample in samples {
        total += sample * sample;
    }
    (total / samples.len() as f64).sqrt()
}

// ---------------------------------------------------------------- product

use crate::audio_mastering::{read_wave, write_wave, Soundtrack, WaveFormat};
use serde_json::{json, Value};
use std::collections::BTreeSet;
use std::path::{Component, Path};

/// Allowed fields on a `tape_audio_repair` operation request.
pub const ALLOWED_FIELDS: &[&str] = &[
    "source",
    "output",
    "measure",
    "track",
    "mains",
    "hum_harmonics",
    "click_threshold",
    "hiss_reduction",
    "pitch_strength",
    "output_format",
];

/// Allowed fields in persisted `tape_audio_repair` operation defaults.
pub const ALLOWED_DEFAULT_FIELDS: &[&str] = &[
    "track",
    "mains",
    "hum_harmonics",
    "click_threshold",
    "hiss_reduction",
    "pitch_strength",
    "output_format",
];

fn validate_non_blank_path(field: &str, value: &Value) -> R<String> {
    let text = value
        .as_str()
        .ok_or_else(|| format!("The {field} path must be text"))?;
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return Err(format!("The {field} path must not be blank"));
    }
    if trimmed.chars().any(char::is_control) {
        return Err(format!("The {field} path contains control characters"));
    }
    Ok(trimmed.to_owned())
}

fn reject_output_path_traversal(output: &str) -> R<()> {
    if Path::new(output)
        .components()
        .any(|component| matches!(component, Component::ParentDir))
        || output.split(['/', '\\']).any(|segment| segment == "..")
    {
        return Err(
            "The output path must not contain parent directory traversal ('..')".into(),
        );
    }
    Ok(())
}

fn output_entry_exists(path: &Path) -> bool {
    std::fs::symlink_metadata(path).is_ok() || path.exists()
}

fn parse_measure(value: &Value) -> R<bool> {
    value
        .as_bool()
        .ok_or_else(|| "measure must be true or false".into())
}

fn parse_track(value: &Value) -> R<usize> {
    let index = value
        .as_u64()
        .ok_or_else(|| "track must be a non-negative integer".to_owned())?;
    usize::try_from(index).map_err(|_| "track index is out of range".into())
}

/// Strictly parse the output wave encoding. Refuses `null`, empty strings,
/// wrong types, and unknown format names instead of silently defaulting.
fn wave_format(value: Option<&Value>) -> Result<WaveFormat, String> {
    let Some(value) = value else {
        return Ok(WaveFormat::Float32);
    };
    let text = value
        .as_str()
        .ok_or_else(|| "output_format must be pcm16, pcm24, pcm32 or float32".to_owned())?;
    if text.trim().is_empty() {
        return Err("output_format must not be blank; use pcm16, pcm24, pcm32 or float32".into());
    }
    match text {
        "float32" => Ok(WaveFormat::Float32),
        "pcm16" => Ok(WaveFormat::Pcm16),
        "pcm24" => Ok(WaveFormat::Pcm24),
        "pcm32" => Ok(WaveFormat::Pcm32),
        other => Err(format!(
            "Unknown output format {other:?}; use pcm16, pcm24, pcm32 or float32"
        )),
    }
}

/// The name a wave format is reported as.
fn format_label(format: WaveFormat) -> &'static str {
    match format {
        WaveFormat::Pcm16 => "pcm16",
        WaveFormat::Pcm24 => "pcm24",
        WaveFormat::Pcm32 => "pcm32",
        WaveFormat::Float32 => "float32",
    }
}

/// Strictly parse the mains choice (`"auto"`, `"50"`, or `"60"`). Refuses
/// wrong types, `null`, blank strings, and unknown choices.
fn mains_choice(value: &Value) -> Result<Mains, String> {
    let text = value
        .as_str()
        .ok_or_else(|| "mains must be \"auto\", \"50\" or \"60\"".to_owned())?;
    if text.trim().is_empty() {
        return Err("mains must not be blank; use auto, 50 or 60".into());
    }
    match text {
        "auto" => Ok(Mains::Measured),
        "50" => Ok(Mains::Fifty),
        "60" => Ok(Mains::Sixty),
        other => Err(format!("Unknown mains choice {other:?}; use auto, 50 or 60")),
    }
}

fn parse_hum_harmonics(value: &Value) -> R<usize> {
    let number = value
        .as_i64()
        .ok_or_else(|| "hum_harmonics must be an integer between 1 and 12".to_owned())?;
    if !(MIN_HUM_HARMONIC as i64..=MAX_HUM_HARMONIC as i64).contains(&number) {
        return Err(format!(
            "hum_harmonics must be between {MIN_HUM_HARMONIC} and {MAX_HUM_HARMONIC}, got {number}"
        ));
    }
    Ok(number as usize)
}

fn parse_click_threshold(value: &Value) -> R<f64> {
    let number = value
        .as_f64()
        .ok_or_else(|| "click_threshold must be a finite number in (0, 1]".to_owned())?;
    if !number.is_finite() || number <= 0.0 || number > 1.0 {
        return Err(format!(
            "click_threshold must be a finite number greater than 0 and at most 1, got {number}"
        ));
    }
    Ok(number)
}

fn parse_hiss_reduction(value: &Value) -> R<f64> {
    let number = value
        .as_f64()
        .ok_or_else(|| "hiss_reduction must be a finite number in [0, 6]".to_owned())?;
    if !number.is_finite() || !(0.0..=MAX_OVERSUB).contains(&number) {
        return Err(format!(
            "hiss_reduction must be a finite number between 0 and {MAX_OVERSUB}, got {number}"
        ));
    }
    Ok(number)
}

fn parse_pitch_strength(value: &Value) -> R<f64> {
    let number = value
        .as_f64()
        .ok_or_else(|| "pitch_strength must be a finite number in [0, 1]".to_owned())?;
    if !number.is_finite() || !(0.0..=1.0).contains(&number) {
        return Err(format!(
            "pitch_strength must be a finite number between 0 and 1, got {number}"
        ));
    }
    Ok(number)
}

/// Strictly parse all repair settings from a request or saved defaults object.
/// Refuses wrong types, `null`, NaN/Inf, blank values, and out-of-range
/// numbers instead of silently ignoring or clamping them.
fn tape_settings(x: &Value) -> Result<Settings, String> {
    let mut settings = Settings::default();
    if let Some(value) = x.get("mains") {
        settings.mains = mains_choice(value)?;
    }
    if let Some(value) = x.get("hum_harmonics") {
        settings.hum_harmonics = parse_hum_harmonics(value)?;
    }
    if let Some(value) = x.get("click_threshold") {
        settings.click_threshold = parse_click_threshold(value)?;
    }
    if let Some(value) = x.get("hiss_reduction") {
        settings.hiss_oversubtraction = parse_hiss_reduction(value)?;
    }
    if let Some(value) = x.get("pitch_strength") {
        settings.pitch_strength = parse_pitch_strength(value)?;
    }
    Ok(settings)
}

/// Strictly validate explicit `tape_audio_repair` operation request fields.
pub fn validate_request_fields(fields: &serde_json::Map<String, Value>) -> R<()> {
    for key in fields.keys() {
        if !ALLOWED_FIELDS.contains(&key.as_str()) {
            return Err(format!("Unknown tape_audio_repair field {key:?}"));
        }
    }
    let measure_only = match fields.get("measure") {
        Some(value) => parse_measure(value)?,
        None => false,
    };
    if let Some(value) = fields.get("source") {
        let _ = validate_non_blank_path("source", value)?;
    }
    if let Some(value) = fields.get("output") {
        if measure_only {
            return Err("Do not provide output when measure is true".into());
        }
        let out = validate_non_blank_path("output", value)?;
        reject_output_path_traversal(&out)?;
    }
    if let Some(value) = fields.get("track") {
        let _ = parse_track(value)?;
    }
    let obj = Value::Object(fields.clone());
    let _ = tape_settings(&obj)?;
    let _ = wave_format(fields.get("output_format"))?;
    Ok(())
}

/// Strictly validate persisted `tape_audio_repair` operation defaults.
pub fn validate_defaults(fields: &serde_json::Map<String, Value>) -> R<()> {
    if fields.contains_key("measure") {
        return Err("Provide measure with the operation, not as a saved default".into());
    }
    for key in fields.keys() {
        if !ALLOWED_DEFAULT_FIELDS.contains(&key.as_str()) {
            return Err(format!("Unknown tape_audio_repair field {key:?}"));
        }
    }
    if let Some(value) = fields.get("track") {
        let _ = parse_track(value)?;
    }
    let obj = Value::Object(fields.clone());
    let _ = tape_settings(&obj)?;
    let _ = wave_format(fields.get("output_format"))?;
    Ok(())
}

/// Read the audio of one source as interleaved samples. A wave file carries a
/// single audio track (track 0) read natively by the product's wave decoder;
/// any other source goes through the installed media pipeline, which demuxes
/// and decodes it, and the audio track named by `track_index` is extracted.
fn read_audio(source: &str, track_index: usize) -> Result<(u32, usize, Vec<f64>), String> {
    let path = Path::new(source);
    if !path.is_file() {
        return Err(format!(
            "The source does not exist or is not a regular file: {source}"
        ));
    }
    let sound = if source.to_ascii_lowercase().ends_with(".wav") {
        if track_index != 0 {
            return Err(format!("The source carries no audio track {track_index}"));
        }
        read_wave(path)?
    } else {
        let clip = crate::footage::read(path)?;
        clip.audio
            .into_iter()
            .nth(track_index)
            .ok_or_else(|| format!("The source carries no audio track {track_index}"))?
    };
    if sound.frames() == 0 || sound.samples.iter().any(|sample| !sample.is_finite()) {
        return Err("The source carries no finite audio".into());
    }
    let samples = sound.samples.iter().map(|&sample| sample as f64).collect();
    Ok((sound.sample_rate, sound.channels.max(1), samples))
}

/// Write the repaired samples as a wave file in the named encoding, then read
/// the file back natively and prove it carries the repaired audio. The number
/// of bytes written is returned.
fn write_and_verify(
    output: &str,
    sample_rate: u32,
    channels: usize,
    samples: &[f64],
    format: WaveFormat,
) -> Result<usize, String> {
    reject_output_path_traversal(output)?;
    let path = Path::new(output);
    if output_entry_exists(path) {
        return Err("The output must be a new path that does not exist yet".into());
    }
    let track = Soundtrack::new(
        sample_rate,
        channels,
        samples.iter().map(|&sample| sample as f32).collect(),
    );
    write_wave(path, &track, format)?;
    let written = read_wave(path)?;
    if written.frames() != track.frames()
        || written.channels != channels
        || written.sample_rate != sample_rate
    {
        return Err("The written file does not carry the repaired audio back".into());
    }
    Ok(std::fs::metadata(path).map(|meta| meta.len()).unwrap_or(0) as usize)
}

/// Put the per-channel reports of one repair back together into the single
/// report the operation returns.
fn combine_reports(reports: &[Report], input: &[f64], output: &[f64]) -> Report {
    let count = reports.len().max(1) as f64;
    let mean = |pick: fn(&Report) -> f64| reports.iter().map(pick).sum::<f64>() / count;
    Report {
        hum_hz: reports
            .iter()
            .find_map(|report| (report.hum_hz > 0.0).then_some(report.hum_hz))
            .unwrap_or(0.0),
        clicks: reports.iter().map(|report| report.clicks).sum(),
        pitch_max_shift: reports
            .iter()
            .map(|report| report.pitch_max_shift)
            .fold(0.0, f64::max),
        level_in: rms_of(input),
        level_out: rms_of(output),
        hum_level_in: mean(|report| report.hum_level_in),
        hum_level_out: mean(|report| report.hum_level_out),
        noise_floor_in: mean(|report| report.noise_floor_in),
        noise_floor_out: mean(|report| report.noise_floor_out),
    }
}

/// Repair or measure one source and report what was measured. This is the one
/// operation the command line, the served RPC and the Operations UI all run.
pub fn operation(x: &Value) -> R<Value> {
    let fields = x
        .as_object()
        .ok_or_else(|| "tape_audio_repair expects a JSON object".to_owned())?;
    validate_request_fields(fields)?;
    let source = match fields.get("source") {
        Some(value) => validate_non_blank_path("source", value)?,
        None => return Err("Provide the source to repair".into()),
    };
    let measure_only = match fields.get("measure") {
        Some(value) => parse_measure(value)?,
        None => false,
    };
    let track_index = match fields.get("track") {
        Some(value) => parse_track(value)?,
        None => 0,
    };
    let settings = tape_settings(x)?;
    let format = wave_format(fields.get("output_format"))?;

    let output_path = if measure_only {
        None
    } else {
        let out = match fields.get("output") {
            Some(value) => validate_non_blank_path("output", value)?,
            None => return Err("Provide the output to repair to".into()),
        };
        reject_output_path_traversal(&out)?;
        if !out.to_ascii_lowercase().ends_with(".wav") {
            return Err(
                "The repaired audio is written as a wave file; name the output with a .wav extension"
                    .into(),
            );
        }
        if out == source {
            return Err("The output must be distinct from the source".into());
        }
        if output_entry_exists(Path::new(&out)) {
            return Err("The output must be a new path that does not exist yet".into());
        }
        Some(out)
    };

    let (rate, channels, input) = read_audio(&source, track_index)?;
    let frames = input.len() / channels;
    let policy = active_budget_policy();
    let cores = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1);
    let (channel_workers, inner_workers) =
        channel_and_inner_workers(&policy, cores, channels, frames);

    let tracks: Vec<Vec<f64>> = if channel_workers <= 1 || channels <= 1 {
        (0..channels)
            .map(|channel| {
                input
                    .iter()
                    .skip(channel)
                    .step_by(channels)
                    .copied()
                    .collect()
            })
            .collect()
    } else {
        std::thread::scope(|scope| {
            let input_ref = &input;
            let mut out = Vec::with_capacity(channels);
            for batch_start in (0..channels).step_by(channel_workers) {
                let batch_end = (batch_start + channel_workers).min(channels);
                let mut handles = Vec::with_capacity(batch_end - batch_start);
                for channel in batch_start..batch_end {
                    handles.push(scope.spawn(move || {
                        let mut samples = Vec::with_capacity(frames);
                        let mut idx = channel;
                        while idx < input_ref.len() {
                            samples.push(input_ref[idx]);
                            idx += channels;
                        }
                        samples
                    }));
                }
                for h in handles {
                    out.push(h.join().expect("channel deinterleave worker"));
                }
            }
            out
        })
    };

    if measure_only {
        let reports: Vec<Report> = if channel_workers <= 1 || channels <= 1 {
            tracks
                .into_iter()
                .map(|samples| {
                    let track = Track {
                        sample_rate: rate as f64,
                        samples,
                    };
                    with_scoped_workers(inner_workers, || measure(&track, &settings))
                })
                .collect()
        } else {
            let mut out = Vec::with_capacity(channels);
            let mut iter = tracks.into_iter();
            while out.len() < channels {
                let batch: Vec<Vec<f64>> = iter.by_ref().take(channel_workers).collect();
                let batch_reports = std::thread::scope(|scope| {
                    let settings_ref = &settings;
                    let handles: Vec<_> = batch
                        .into_iter()
                        .map(|samples| {
                            scope.spawn(move || {
                                let track = Track {
                                    sample_rate: rate as f64,
                                    samples,
                                };
                                with_scoped_workers(inner_workers, || measure(&track, settings_ref))
                            })
                        })
                        .collect();
                    handles
                        .into_iter()
                        .map(|h| h.join().expect("channel measure worker"))
                        .collect::<Vec<_>>()
                });
                out.extend(batch_reports);
            }
            out
        };
        let report = combine_reports(&reports, &input, &input);
        return Ok(json!({
            "source": source,
            "measured": true,
            "sample_rate": rate,
            "frames": frames,
            "channels": channels,
            "mains": settings.mains.label(),
            "mains_hz": report.hum_hz,
            "clicks_removed": report.clicks,
            "pitch_max_shift": report.pitch_max_shift,
            "hum_level_in": report.hum_level_in,
            "hum_level_out": report.hum_level_out,
            "noise_floor_in": report.noise_floor_in,
            "noise_floor_out": report.noise_floor_out,
            "level_in": report.level_in,
            "level_out": report.level_out,
        }));
    }

    let output_path = output_path.expect("validated output path");
    let repaired: Vec<Repaired> = if channel_workers <= 1 || channels <= 1 {
        tracks
            .into_iter()
            .map(|samples| {
                let track = Track {
                    sample_rate: rate as f64,
                    samples,
                };
                with_scoped_workers(inner_workers, || repair(&track, &settings))
            })
            .collect()
    } else {
        let mut out = Vec::with_capacity(channels);
        let mut iter = tracks.into_iter();
        while out.len() < channels {
            let batch: Vec<Vec<f64>> = iter.by_ref().take(channel_workers).collect();
            let batch_repaired = std::thread::scope(|scope| {
                let settings_ref = &settings;
                let handles: Vec<_> = batch
                    .into_iter()
                    .map(|samples| {
                        scope.spawn(move || {
                            let track = Track {
                                sample_rate: rate as f64,
                                samples,
                            };
                            with_scoped_workers(inner_workers, || repair(&track, settings_ref))
                        })
                    })
                    .collect();
                handles
                    .into_iter()
                    .map(|h| h.join().expect("channel repair worker"))
                    .collect::<Vec<_>>()
            });
            out.extend(batch_repaired);
        }
        out
    };
    let mut repaired_samples = vec![0.0; frames * channels];
    for frame in 0..frames {
        for channel in 0..channels {
            repaired_samples[frame * channels + channel] = repaired[channel].samples[frame];
        }
    }
    let reports: Vec<Report> = repaired.iter().map(|result| result.report).collect();
    let report = combine_reports(&reports, &input, &repaired_samples);
    let bytes = write_and_verify(&output_path, rate, channels, &repaired_samples, format)?;
    Ok(json!({
        "source": source,
        "output": output_path,
        "measured": false,
        "sample_rate": rate,
        "frames": frames,
        "channels": channels,
        "mains": settings.mains.label(),
        "mains_hz": report.hum_hz,
        "clicks_removed": report.clicks,
        "pitch_max_shift": report.pitch_max_shift,
        "hum_level_in": report.hum_level_in,
        "hum_level_out": report.hum_level_out,
        "noise_floor_in": report.noise_floor_in,
        "noise_floor_out": report.noise_floor_out,
        "level_in": report.level_in,
        "level_out": report.level_out,
        "output_format": format_label(format),
        "output_bytes": bytes,
    }))
}

fn parse_cli_int(flag: &str, value: &str) -> R<Value> {
    if value.trim().is_empty() || value != value.trim() {
        return Err(format!("{flag} expects an integer, got {value:?}"));
    }
    let parsed = value
        .parse::<i64>()
        .map_err(|_| format!("{flag} expects an integer, got {value:?}"))?;
    Ok(json!(parsed))
}

fn parse_cli_uint(flag: &str, value: &str) -> R<Value> {
    if value.trim().is_empty() || value != value.trim() {
        return Err(format!("{flag} expects a non-negative integer, got {value:?}"));
    }
    let parsed = value
        .parse::<u64>()
        .map_err(|_| format!("{flag} expects a non-negative integer, got {value:?}"))?;
    Ok(json!(parsed))
}

fn parse_cli_float(flag: &str, value: &str) -> R<Value> {
    if value.trim().is_empty() || value != value.trim() {
        return Err(format!("{flag} expects a finite number, got {value:?}"));
    }
    let parsed = value
        .parse::<f64>()
        .map_err(|_| format!("{flag} expects a finite number, got {value:?}"))?;
    if !parsed.is_finite() {
        return Err(format!("{flag} expects a finite number, got {value:?}"));
    }
    Ok(json!(parsed))
}

/// The command line surface. `--tape-audio-repair INPUT OUTPUT [options]`
/// repairs and `--tape-audio-measure INPUT [options]` measures; both also
/// accept a JSON object as their single argument, the shape the served RPC
/// uses. `--tape-audio-measure` never writes an output file even when given a
/// JSON argument.
pub fn cli(a: &[String]) -> R<String> {
    let measure = a.get(1).is_some_and(|flag| flag == "--tape-audio-measure");
    let args = a.get(2..).unwrap_or(&[]);
    if let Some(first) = args.first() {
        if first.trim_start().starts_with('{') {
            if args.len() != 1 {
                return Err("Unexpected extra arguments after JSON request".into());
            }
            let mut object = serde_json::from_str::<serde_json::Map<String, Value>>(first)
                .map_err(|e| e.to_string())?;
            if measure {
                if object.contains_key("output") {
                    return Err(
                        "--tape-audio-measure only measures and does not accept an output path"
                            .into(),
                    );
                }
                match object.get("measure") {
                    None => {
                        object.insert("measure".into(), Value::Bool(true));
                    }
                    Some(Value::Bool(true)) => {}
                    Some(Value::Bool(false)) => {
                        return Err(
                            "--tape-audio-measure only measures and cannot run with measure set to false"
                                .into(),
                        );
                    }
                    Some(_) => return Err("measure must be true or false".into()),
                }
            }
            let result = crate::engine_cli::operation(
                "tape_audio_repair",
                &Value::Object(object).to_string(),
            )?;
            return Ok(result.to_string());
        }
    }
    let mut request = json!({ "measure": measure });
    let mut seen: BTreeSet<&'static str> = BTreeSet::new();
    let mut positional: Vec<&str> = Vec::new();
    let mut index = 0;
    while index < args.len() {
        let raw_arg = args[index].as_str();
        if raw_arg.starts_with("--") {
            let (flag, inline_val) = match raw_arg.split_once('=') {
                Some((f, v)) => (f, Some(v)),
                None => (raw_arg, None),
            };
            let (key, parser): (&'static str, fn(&str, &str) -> R<Value>) = match flag {
                "--mains" => ("mains", |_, v| Ok(json!(v))),
                "--hum-harmonics" => ("hum_harmonics", parse_cli_int),
                "--click-threshold" => ("click_threshold", parse_cli_float),
                "--hiss-reduction" => ("hiss_reduction", parse_cli_float),
                "--pitch-strength" => ("pitch_strength", parse_cli_float),
                "--output-format" => ("output_format", |_, v| Ok(json!(v))),
                "--track" => ("track", parse_cli_uint),
                other => {
                    return Err(format!("Unknown option {other} for tape audio repair"));
                }
            };
            if !seen.insert(key) {
                return Err(format!("Duplicate option {flag} for tape audio repair"));
            }
            let value = match inline_val {
                Some(v) => v,
                None => {
                    let next = args
                        .get(index + 1)
                        .ok_or_else(|| format!("{flag} requires a value"))?;
                    index += 1;
                    next.as_str()
                }
            };
            request[key] = parser(flag, value)?;
        } else {
            positional.push(raw_arg);
        }
        index += 1;
    }
    let expected = if measure { 1 } else { 2 };
    if positional.len() != expected {
        return Err(if measure {
            "Usage: --tape-audio-measure INPUT".into()
        } else {
            "Usage: --tape-audio-repair INPUT OUTPUT".into()
        });
    }
    request["source"] = json!(positional[0]);
    if !measure {
        request["output"] = json!(positional[1]);
    }
    let result = crate::engine_cli::operation("tape_audio_repair", &request.to_string())?;
    Ok(result.to_string())
}

// ---------------------------------------------------------------- tests

#[cfg(test)]
mod tests {
    use super::*;

    /// A track of `count` zero samples at the given rate.
    fn silent(sample_rate: f64, count: usize) -> Track {
        Track {
            sample_rate,
            samples: vec![0.0; count],
        }
    }

    /// Deterministic values in minus one to one, so every case is
    /// reproducible. The state is a hash of the index, never a clock.
    fn noise(index: u64) -> f64 {
        let mut x = index.wrapping_mul(0x9E37_79B9_7F4A_7C15);
        x ^= x >> 31;
        x = x.wrapping_mul(0xBF58_476D_1CE4_E5B9);
        x ^= x >> 27;
        x = x.wrapping_mul(0x94D0_49BB_1331_11EB);
        x ^= x >> 31;
        (x >> 11) as f64 / ((1u64 << 53) as f64 - 1.0) * 2.0 - 1.0
    }

    /// A steady tone at `hertz` over `count` samples at `rate`.
    fn tone(count: usize, rate: f64, hertz: f64, amplitude: f64) -> Vec<f64> {
        (0..count)
            .map(|i| amplitude * (TWO_PI * hertz * i as f64 / rate).sin())
            .collect()
    }

    /// The amplitude of one frequency in a slice, by correlation against a
    /// sine and a cosine over the whole slice.
    fn amplitude_at(samples: &[f64], rate: f64, hertz: f64) -> f64 {
        let n = samples.len();
        let mut sine = 0.0;
        let mut cosine = 0.0;
        for i in 0..n {
            let phase = TWO_PI * hertz * i as f64 / rate;
            sine += samples[i] * phase.sin();
            cosine += samples[i] * phase.cos();
        }
        2.0 * (sine * sine + cosine * cosine).sqrt() / n as f64
    }

    /// Estimate dominant tone frequency in Hz via windowed FFT + parabolic peak.
    fn dominant_hz(samples: &[f64], rate: f64) -> f64 {
        let n = samples.len().next_power_of_two().min(16384);
        let slice = &samples[..samples.len().min(n)];
        let m = slice.len();
        let mut real = vec![0.0; n];
        let mut imag = vec![0.0; n];
        for i in 0..m {
            let w = 0.5 - 0.5 * (TWO_PI * i as f64 / m as f64).cos();
            real[i] = slice[i] * w;
        }
        fft(&mut real, &mut imag);
        let mut best_bin = 1usize;
        let mut best_mag = 0.0f64;
        for k in 1..n / 2 {
            let mag = (real[k] * real[k] + imag[k] * imag[k]).sqrt();
            if mag > best_mag {
                best_mag = mag;
                best_bin = k;
            }
        }
        let mag_at = |k: usize| (real[k] * real[k] + imag[k] * imag[k]).sqrt().max(1e-30);
        let delta = if best_bin > 1 && best_bin + 1 < n / 2 {
            let lm = mag_at(best_bin - 1).ln();
            let mc = mag_at(best_bin).ln();
            let lp = mag_at(best_bin + 1).ln();
            let denom = lm - 2.0 * mc + lp;
            if denom.abs() > 1e-12 {
                (0.5 * (lm - lp) / denom).clamp(-0.5, 0.5)
            } else {
                0.0
            }
        } else {
            0.0
        };
        (best_bin as f64 + delta) * rate / n as f64
    }

    /// Measure instantaneous frequency spread (std dev in Hz) over interior
    /// zero-crossing intervals of a clean narrowband tone.
    fn freq_spread_hz(samples: &[f64], rate: f64) -> f64 {
        let margin = (0.15 * rate) as usize;
        let body = &samples[margin..samples.len().saturating_sub(margin)];
        let win = 4096usize;
        let hop = 1024usize;
        let mut freqs = Vec::new();
        let mut start = 0;
        while start + win <= body.len() {
            freqs.push(dominant_hz(&body[start..start + win], rate));
            start += hop;
        }
        if freqs.is_empty() {
            return 0.0;
        }
        let mean = freqs.iter().sum::<f64>() / freqs.len() as f64;
        (freqs.iter().map(|f| (f - mean) * (f - mean)).sum::<f64>() / freqs.len() as f64).sqrt()
    }

    /// The largest time offset, in samples, between two copies of the same
    /// tone, measured over short windows by cross-correlation with a
    /// parabolic refinement of the peak.
    fn largest_offset(reference: &[f64], measured: &[f64]) -> f64 {
        let window = 1024;
        let hop = 512;
        let max_lag = 8;
        let n = reference.len().min(measured.len());
        let mut worst: f64 = 0.0;
        let mut scores = vec![0.0; 2 * max_lag + 1];
        let mut start = 0;
        while start + window <= n {
            let a = &reference[start..start + window];
            let b = &measured[start..start + window];
            let mut mean_a = 0.0;
            let mut mean_b = 0.0;
            for value in a {
                mean_a += *value;
            }
            for value in b {
                mean_b += *value;
            }
            mean_a /= window as f64;
            mean_b /= window as f64;
            for (position, lag) in (-(max_lag as i64)..=(max_lag as i64)).enumerate() {
                let (left, right) = if lag >= 0 {
                    let l = lag as usize;
                    (&a[l..], &b[..window - l])
                } else {
                    let l = (-lag) as usize;
                    (&a[..window - l], &b[l..])
                };
                let mut score = 0.0;
                for k in 0..left.len() {
                    score += (left[k] - mean_a) * (right[k] - mean_b);
                }
                scores[position] = score;
            }
            let mut best = 0;
            let mut best_score = f64::NEG_INFINITY;
            for (position, score) in scores.iter().enumerate() {
                if *score > best_score {
                    best = position;
                    best_score = *score;
                }
            }
            let mut offset = (best as i64 - max_lag as i64) as f64;
            if best > 0 && best + 1 < scores.len() {
                let (yl, ym, yr) = (scores[best - 1], scores[best], scores[best + 1]);
                let denominator = yl - 2.0 * ym + yr;
                if denominator.abs() >= 1e-12 {
                    offset += (0.5 * (yl - yr) / denominator).clamp(-0.5, 0.5);
                }
            }
            worst = worst.max(offset.abs());
            start += hop;
        }
        worst
    }

    // ------------------------------------------------------------ de-click

    #[test]
    fn de_click_rebuilds_a_single_spike() {
        let mut samples = tone(512, 48_000.0, 1_000.0, 0.2);
        samples[256] = 0.9;
        let reference = tone(512, 48_000.0, 1_000.0, 0.2);
        let clicks = de_click(&mut samples, 0.35, 8, 6);
        assert_eq!(clicks, 1, "The spike is one impulse");
        for i in 0..samples.len() {
            if (248..265).contains(&i) {
                continue;
            }
            assert!(
                (samples[i] - reference[i]).abs() < 1e-12,
                "Sample {i} moved outside the rebuilt run"
            );
        }
        for i in 250..263 {
            assert!(
                (samples[i] - reference[i]).abs() < 0.05,
                "Sample {i} strays from the tone after the rebuild"
            );
        }
    }

    #[test]
    fn de_click_leaves_a_clean_signal_alone() {
        let mut samples = tone(512, 48_000.0, 1_000.0, 0.2);
        let reference = samples.clone();
        let clicks = de_click(&mut samples, 0.35, 8, 6);
        assert_eq!(clicks, 0, "A clean tone holds no impulse");
        assert_eq!(samples, reference, "The clean tone is untouched");
    }

    #[test]
    fn de_click_rebuilds_every_impulse_in_a_run() {
        let mut samples = vec![0.05; 256];
        samples[64] = 0.8;
        samples[65] = -0.75;
        samples[160] = 0.9;
        let clicks = de_click(&mut samples, 0.35, 8, 6);
        assert_eq!(clicks, 2, "Two separate impulses are found");
        for (index, value) in samples.iter().enumerate() {
            if index == 64 || index == 65 || index == 160 {
                continue;
            }
            assert!(
                (value - 0.05).abs() < 1e-9,
                "Sample {index} moved outside the impulses"
            );
        }
        assert!(
            (samples[64] - 0.05).abs() < 0.02 && (samples[65] - 0.05).abs() < 0.02,
            "The first impulse is rebuilt onto the flat line"
        );
        assert!(
            (samples[160] - 0.05).abs() < 0.02,
            "The second impulse is rebuilt onto the flat line"
        );
    }

    #[test]
    fn de_click_leaves_a_long_burst_as_content() {
        let mut samples = vec![0.05; 256];
        for i in 100..112 {
            samples[i] = 0.8;
        }
        let clicks = de_click(&mut samples, 0.35, 8, 6);
        assert_eq!(clicks, 0, "A run longer than the limit is content");
        for i in 100..112 {
            assert!(
                (samples[i] - 0.8).abs() < 1e-12,
                "Sample {i} of the burst moved"
            );
        }
    }

    #[test]
    fn de_click_holds_the_nearest_clean_sample_at_the_ends() {
        let mut samples = vec![0.1; 64];
        samples[62] = 0.9;
        samples[63] = 0.95;
        let clicks = de_click(&mut samples, 0.35, 8, 6);
        assert_eq!(clicks, 1, "The end run is one impulse");
        assert!(
            (samples[62] - 0.1).abs() < 1e-12 && (samples[63] - 0.1).abs() < 1e-12,
            "The end run holds the last clean sample"
        );
        let mut samples = vec![0.1; 64];
        samples[0] = 0.9;
        samples[1] = 0.85;
        let clicks = de_click(&mut samples, 0.35, 8, 6);
        assert_eq!(clicks, 1, "The start run is one impulse");
        assert!(
            (samples[0] - 0.1).abs() < 1e-12 && (samples[1] - 0.1).abs() < 1e-12,
            "The start run holds the first clean sample"
        );
    }

    #[test]
    fn de_click_handles_an_empty_and_a_single_sample() {
        let mut empty: Vec<f64> = Vec::new();
        assert_eq!(de_click(&mut empty, 0.35, 8, 6), 0);
        let mut single = vec![0.9];
        assert_eq!(de_click(&mut single, 0.35, 8, 6), 0);
        assert_eq!(single, vec![0.9]);
    }

    // ------------------------------------------------------------ pitch

    #[test]
    fn pitch_removes_a_slow_warp_of_a_tone() {
        let rate = 48_000.0;
        let count = 4 * 48_000;
        let base = tone(count, rate, 440.0, 0.5);
        let delta = |m: usize| 4.0 * (TWO_PI * 3.0 * m as f64 / rate).sin();
        let warped: Vec<f64> = (0..count)
            .map(|m| cubic_sample(&base, m as f64 - delta(m)))
            .collect();
        let before = largest_offset(&base, &warped);
        assert!(before > 2.0, "The warp measures {} samples", before);
        let (after, shift, drift) = stabilize_pitch(&warped, rate, 40.0, 1.5, 0.2, 40, 1.0);
        assert_eq!(after.len(), count, "The repair keeps the length");
        let after_offset = largest_offset(&base, &after);
        assert!(
            after_offset < before * 0.5,
            "The wobble survives the correction: {} before, {} after",
            before,
            after_offset
        );
        assert!(
            shift > 0.0 && shift < 0.002 * rate,
            "The correction moved {} samples",
            shift
        );
        assert!(
            drift.iter().any(|d| d.abs() > 1.0),
            "The measured drift is not zero"
        );
        let level = rms_of(&after);
        assert!(
            (level - 0.353_553_39).abs() < 0.01,
            "The corrected tone holds its level: {level}"
        );
        let centre = amplitude_at(&after, rate, 440.0);
        assert!(
            (centre - 0.5).abs() < 0.05,
            "The pitch centre moved to {centre}"
        );
    }

    #[test]
    fn pitch_removes_a_fast_flutter_of_a_tone() {
        let rate = 48_000.0;
        let count = 4 * 48_000;
        let base = tone(count, rate, 440.0, 0.5);
        let delta = |m: usize| 3.0 * (TWO_PI * 17.0 * m as f64 / rate).sin();
        let warped: Vec<f64> = (0..count)
            .map(|m| cubic_sample(&base, m as f64 - delta(m)))
            .collect();
        let before = largest_offset(&base, &warped);
        assert!(before > 1.5, "The warp measures {} samples", before);
        let (after, _, _) = stabilize_pitch(&warped, rate, 40.0, 1.5, 0.2, 40, 1.0);
        let after_offset = largest_offset(&base, &after);
        assert!(
            after_offset < before * 0.6,
            "The flutter survives the correction: {} before, {} after",
            before,
            after_offset
        );
    }

    #[test]
    fn pitch_reduces_real_wow_vibrato_spread_on_997_hz() {
        let rate = 48_000.0;
        let count = 4 * 48_000;
        let mut phase = 0.0;
        let mut warped = Vec::with_capacity(count);
        for i in 0..count {
            let t = i as f64 / rate;
            let f_inst = 997.0 * (1.0 + 0.028 * (TWO_PI * 1.2 * t).sin());
            phase += TWO_PI * f_inst / rate;
            warped.push(0.4 * phase.sin());
        }
        let spread_before = freq_spread_hz(&warped, rate);
        assert!(
            spread_before > 15.0,
            "fixture must carry real vibrato spread: {spread_before}"
        );
        let repaired = repair(
            &Track {
                sample_rate: rate,
                samples: warped,
            },
            &Settings::default(),
        );
        let spread_after = freq_spread_hz(&repaired.samples, rate);
        assert!(
            spread_after < spread_before * 0.4,
            "wow/flutter spread must decrease cleanly: before {spread_before:.2} Hz -> after {spread_after:.2} Hz"
        );
    }

    #[test]
    fn pitch_leaves_a_steady_tone_alone() {
        let rate = 48_000.0;
        let steady = tone(2 * 48_000, rate, 440.0, 0.5);
        let (out, shift, _) = stabilize_pitch(&steady, rate, 40.0, 1.5, 0.2, 40, 1.0);
        assert!(
            shift < 1.0,
            "A steady tone carries no wobble to correct: {shift}"
        );
        let offset = largest_offset(&steady, &out);
        assert!(
            offset < 1.0,
            "The steady tone gains wobble of {offset} samples"
        );
        let level = rms_of(&out);
        assert!(
            (level - 0.353_553_39).abs() < 0.01,
            "The level moved: {level}"
        );
    }

    #[test]
    fn pitch_zero_strength_is_the_identity() {
        let rate = 48_000.0;
        let samples = tone(48_000, rate, 440.0, 0.5);
        let (out, shift, drift) = stabilize_pitch(&samples, rate, 40.0, 1.5, 0.2, 40, 0.0);
        assert_eq!(out, samples, "Zero strength changes nothing");
        assert_eq!(shift, 0.0);
        assert!(drift.is_empty());
    }

    #[test]
    fn pitch_short_and_empty_signals_pass_through() {
        let (out, shift, drift) = stabilize_pitch(&[], 48_000.0, 40.0, 1.5, 0.2, 40, 1.0);
        assert!(out.is_empty() && shift == 0.0 && drift.is_empty());
        let short = tone(64, 48_000.0, 440.0, 0.5);
        let (out, _, _) = stabilize_pitch(&short, 48_000.0, 40.0, 1.5, 0.2, 40, 1.0);
        assert_eq!(out, short, "A signal shorter than one frame passes through");
    }

    #[test]
    fn cubic_interpolation_reproduces_its_samples_and_clamps() {
        let signal: Vec<f64> = (0..16).map(|i| (i as f64) * 0.1).collect();
        for i in 0..signal.len() {
            assert!(
                (cubic_sample(&signal, i as f64) - signal[i]).abs() < 1e-12,
                "The kernel reproduces sample {i}"
            );
        }
        assert!((cubic_sample(&signal, -3.0) - signal[0]).abs() < 1e-12);
        assert!((cubic_sample(&signal, 99.0) - signal[15]).abs() < 1e-12);
        let line: Vec<f64> = (0..16).map(|i| 0.25 + 0.125 * i as f64).collect();
        for step in 0..=60 {
            let position = step as f64 / 4.0;
            assert!(
                (cubic_sample(&line, position) - (0.25 + 0.125 * position)).abs() < 1e-9,
                "The kernel is exact on a line at {position}"
            );
        }
        assert!((cubic_sample(&line, 15.25) - line[15]).abs() < 1e-12);
        assert!((cubic_sample(&line, 16.5) - line[15]).abs() < 1e-12);
    }

    #[test]
    fn tempo_trend_holds_a_line_exactly_at_every_position() {
        let values: Vec<f64> = (0..32).map(|i| i as f64 * 1.5 - 4.0).collect();
        let trend = tempo_trend(&values, 8);
        assert_eq!(trend.len(), values.len());
        for i in 0..32 {
            let expected = i as f64 * 1.5 - 4.0;
            assert!(
                (trend[i] - expected).abs() < 1e-9,
                "The trend of a line bends at {i}: {} for {expected}",
                trend[i]
            );
        }
        let wobbled: Vec<f64> = (0..40).map(|i| 5.0 + 3.0 * (i as f64 * 0.2).sin()).collect();
        let trend = tempo_trend(&wobbled, 9);
        for i in 4..36 {
            let mean: f64 = wobbled[i - 4..=i + 4].iter().sum::<f64>() / 9.0;
            assert!(
                (trend[i] - mean).abs() < 1e-9,
                "The interior trend is the moving average at {i}"
            );
        }
        let empty = tempo_trend(&[], 8);
        assert!(empty.is_empty());
    }

    #[test]
    fn median_of_an_empty_slice_is_none() {
        assert!(median_of(&mut Vec::new()).is_none());
        let mut one = vec![3.0];
        assert_eq!(median_of(&mut one), Some(3.0));
        let mut many = vec![5.0, 1.0, 9.0, 3.0, 7.0];
        assert_eq!(median_of(&mut many), Some(5.0));
    }

    // ------------------------------------------------------------ hum

    #[test]
    fn hum_measurement_finds_fifty() {
        let rate = 48_000.0;
        let mut samples = tone(48_000, rate, 50.0, 0.4);
        for i in 0..samples.len() {
            samples[i] += 0.1 * (TWO_PI * 1_000.0 * i as f64 / rate).sin();
        }
        assert_eq!(measure_mains(&samples, rate), 50.0);
    }

    #[test]
    fn hum_measurement_finds_sixty() {
        let rate = 48_000.0;
        let samples = tone(48_000, rate, 60.0, 0.4);
        assert_eq!(measure_mains(&samples, rate), 60.0);
    }

    #[test]
    fn hum_measurement_on_silence_holds_the_first_candidate() {
        let samples = vec![0.0; 48_000];
        assert_eq!(measure_mains(&samples, 48_000.0), 50.0);
    }

    #[test]
    fn hum_notches_attenuate_the_mains_and_keep_the_tone() {
        let rate = 48_000.0;
        let count = 2 * 48_000;
        let mut samples = vec![0.0; count];
        for i in 0..count {
            let t = i as f64 / rate;
            samples[i] = 0.3 * (TWO_PI * 50.0 * t).sin()
                + 0.2 * (TWO_PI * 100.0 * t).sin()
                + 0.15 * (TWO_PI * 150.0 * t).sin()
                + 0.5 * (TWO_PI * 1_000.0 * t).sin();
        }
        let mut cleaned = samples.clone();
        let applied = notch_hum(&mut cleaned, rate, 50.0, 4.0, 8);
        assert_eq!(applied, 8, "Every harmonic up to the limit is notched");
        let start = 8_000;
        let tail = &cleaned[start..];
        let reference = &samples[start..];
        for harmonic in [50.0, 100.0, 150.0] {
            let before = amplitude_at(reference, rate, harmonic);
            let after = amplitude_at(tail, rate, harmonic);
            assert!(
                after < before * 0.1,
                "Harmonic {harmonic} holds {before} before and {after} after"
            );
        }
        let tone_before = amplitude_at(reference, rate, 1_000.0);
        let tone_after = amplitude_at(tail, rate, 1_000.0);
        assert!(
            (tone_after - tone_before).abs() < 0.02 * tone_before,
            "The one kilohertz tone moved from {tone_before} to {tone_after}"
        );
    }

    #[test]
    fn hum_notches_at_sixty_and_stop_at_the_setting() {
        let rate = 8_000.0;
        let count = 8_000;
        let mut samples = tone(count, rate, 60.0, 0.3);
        for i in 0..count {
            samples[i] += 0.2 * (TWO_PI * 120.0 * i as f64 / rate).sin();
        }
        let mut cleaned = samples.clone();
        let applied = notch_hum(&mut cleaned, rate, 60.0, 4.0, 8);
        assert_eq!(applied, 8, "The setting limits the harmonic count");
        let start = 500;
        let tail = &cleaned[start..];
        for harmonic in [60.0, 120.0] {
            let before = amplitude_at(&samples[start..], rate, harmonic);
            let after = amplitude_at(tail, rate, harmonic);
            assert!(
                after < before * 0.1,
                "Harmonic {harmonic} holds {before} before and {after} after"
            );
        }
    }

    #[test]
    fn hum_notch_rejects_degenerate_settings() {
        let mut samples = tone(1_000, 48_000.0, 50.0, 0.3);
        assert_eq!(notch_hum(&mut samples, 48_000.0, 0.0, 4.0, 8), 0);
        let mut empty: Vec<f64> = Vec::new();
        assert_eq!(notch_hum(&mut empty, 48_000.0, 50.0, 4.0, 8), 0);
    }

    // ------------------------------------------------------------ hiss

    #[test]
    fn hiss_reduction_lowers_the_floor_and_keeps_the_programme() {
        let rate = 48_000.0;
        let segment = 48_000;
        let count = 4 * segment;
        let mut samples = Vec::with_capacity(count);
        for i in 0..count {
            let t = i as f64 / rate;
            let on = (i / segment) % 2 == 0;
            let hiss = 0.15 * noise(i as u64);
            let value = if on {
                0.4 * (TWO_PI * 1_000.0 * t).sin()
            } else {
                0.0
            } + hiss;
            samples.push(value);
        }
        let settings = Settings::default();
        let (cleaned, floor) = reduce_hiss(&samples, &settings);
        assert_eq!(cleaned.len(), samples.len());
        assert!(floor.iter().all(|f| f.is_finite() && *f >= 0.0));
        let gap_before = rms_of(&samples[segment..2 * segment]);
        let gap_after = rms_of(&cleaned[segment..2 * segment]);
        assert!(
            gap_after < gap_before * 0.6,
            "The gap noise falls only from {gap_before} to {gap_after}"
        );
        let tone_before = amplitude_at(&samples[0..segment], rate, 1_000.0);
        let tone_after = amplitude_at(&cleaned[0..segment], rate, 1_000.0);
        assert!(
            (tone_after - tone_before).abs() < 0.1 * tone_before,
            "The tone moved from {tone_before} to {tone_after}"
        );
        let residual = rms_of(
            &cleaned
                .iter()
                .zip(&samples)
                .map(|(c, s)| c - s)
                .collect::<Vec<f64>>(),
        );
        assert!(
            residual < 0.25 * gap_before.max(tone_before),
            "The repair moves the signal by {residual}"
        );
    }

    #[test]
    fn hiss_reduction_preserves_continuous_tone_within_one_db() {
        let rate = 48_000.0;
        let count = 2 * 48_000;
        let samples = tone(count, rate, 1_000.0, 0.35);
        let repaired = repair(
            &Track {
                sample_rate: rate,
                samples: samples.clone(),
            },
            &Settings::default(),
        );
        let before = amplitude_at(&samples, rate, 1_000.0);
        let after = amplitude_at(&repaired.samples, rate, 1_000.0);
        let db = 20.0 * (after / before).log10();
        assert!(
            db.abs() < 1.0,
            "continuous 1000 Hz tone lost too much level: {db:.2} dB ({before} -> {after})"
        );
    }

    #[test]
    fn hiss_reduction_on_pure_noise_lowers_the_level() {
        let count = 2 * 48_000;
        let samples: Vec<f64> = (0..count).map(|i| 0.2 * noise(i as u64)).collect();
        let settings = Settings {
            hiss_oversubtraction: 3.0,
            hiss_floor: 0.02,
            ..Settings::default()
        };
        let (cleaned, floor) = reduce_hiss(&samples, &settings);
        let before = rms_of(&samples);
        let after = rms_of(&cleaned);
        assert!(
            after < before * 0.85,
            "Pure noise at {before} falls only to {after}"
        );
        assert!(floor.iter().all(|f| f.is_finite() && *f >= 0.0));
    }

    #[test]
    fn hiss_reduction_keeps_a_short_signal_intact() {
        let samples = tone(128, 48_000.0, 1_000.0, 0.4);
        let (cleaned, floor) = reduce_hiss(&samples, &Settings::default());
        assert_eq!(cleaned, samples);
        assert!(floor.is_empty());
    }

    // ------------------------------------------------------------ fourier

    #[test]
    fn the_transform_of_a_single_tone_peaks_at_its_bin() {
        let frame = 256;
        let mut real = vec![0.0; frame];
        let mut imag = vec![0.0; frame];
        for i in 0..frame {
            real[i] = (TWO_PI * 10.0 * i as f64 / frame as f64).sin();
        }
        fft(&mut real, &mut imag);
        let mut best = (0usize, 0.0);
        for bin in 0..frame / 2 {
            let magnitude = (real[bin] * real[bin] + imag[bin] * imag[bin]).sqrt();
            if magnitude > best.1 {
                best = (bin, magnitude);
            }
        }
        assert_eq!(best.0, 10);
        assert!((best.1 - frame as f64 / 2.0).abs() < 1e-6);
        let mirror =
            (real[frame - 10] * real[frame - 10] + imag[frame - 10] * imag[frame - 10]).sqrt();
        assert!((mirror - best.1).abs() < 1e-6);
    }

    #[test]
    fn the_transform_of_a_constant_is_its_length_at_dc() {
        let mut real = vec![1.0; 64];
        let mut imag = vec![0.0; 64];
        fft(&mut real, &mut imag);
        assert!((real[0] - 64.0).abs() < 1e-9);
        for bin in 1..64 {
            assert!((real[bin] * real[bin] + imag[bin] * imag[bin]).sqrt() < 1e-9);
        }
    }

    #[test]
    fn the_transform_round_trips() {
        let mut real: Vec<f64> = (0..128).map(|i| noise(i as u64)).collect();
        let mut imag: Vec<f64> = (0..128).map(|i| noise(i as u64 + 1000)).collect();
        let original = (real.clone(), imag.clone());
        fft(&mut real, &mut imag);
        ifft(&mut real, &mut imag);
        for i in 0..128 {
            assert!(
                (real[i] - original.0[i]).abs() < 1e-9 && (imag[i] - original.1[i]).abs() < 1e-9
            );
        }
    }

    // ------------------------------------------------------------ repair

    #[test]
    fn repair_runs_the_whole_chain_and_reports_what_it_measured() {
        let rate = 48_000.0;
        let segment = 48_000;
        let count = 4 * segment;
        let mut samples = Vec::with_capacity(count);
        for i in 0..count {
            let t = i as f64 / rate;
            let on = (i / segment) % 2 == 0;
            let mut value = 0.12 * (TWO_PI * 50.0 * t).sin() + 0.08 * noise(i as u64);
            if on {
                value += 0.3 * (TWO_PI * 1_000.0 * t).sin();
            }
            if i == 10_000 || i == 20_000 {
                value += 0.8;
            }
            samples.push(value);
        }
        let track = Track {
            sample_rate: rate,
            samples: samples.clone(),
        };
        let settings = Settings {
            mains: Mains::Fifty,
            ..Settings::default()
        };
        let repaired = repair(&track, &settings);
        assert_eq!(repaired.samples.len(), samples.len());
        assert_eq!(repaired.report.clicks, 2, "Both impulses are reported");
        assert_eq!(repaired.report.hum_hz, 50.0, "The hum was notched at fifty");
        assert!(repaired.report.level_out <= repaired.report.level_in + 1e-9);
        let hum_before = amplitude_at(&samples, rate, 50.0);
        let hum_after = amplitude_at(&repaired.samples, rate, 50.0);
        assert!(
            hum_after < hum_before * 0.2,
            "The hum holds {hum_before} before and {hum_after} after"
        );
        let tone_before = amplitude_at(&samples[0..segment], rate, 1_000.0);
        let tone_after = amplitude_at(&repaired.samples[0..segment], rate, 1_000.0);
        assert!(
            (tone_after - tone_before).abs() < 0.12 * tone_before,
            "The tone moved from {tone_before} to {tone_after}"
        );
    }

    #[test]
    fn repair_with_60_hz_hum_does_not_shift_gapped_tone_pitch_or_destroy_level() {
        let rate = 48_000.0;
        let segment = 48_000;
        let count = 4 * segment;
        let mut samples = Vec::with_capacity(count);
        for i in 0..count {
            let t = i as f64 / rate;
            let on = (i / segment) % 2 == 0;
            let mut value = 0.25 * (TWO_PI * 60.0 * t).sin() + 0.05 * noise(i as u64);
            if on {
                value += 0.3 * (TWO_PI * 1_000.0 * t).sin();
            }
            samples.push(value);
        }
        let repaired = repair(
            &Track {
                sample_rate: rate,
                samples: samples.clone(),
            },
            &Settings::default(),
        );
        assert_eq!(repaired.report.hum_hz, 60.0);
        assert!(
            repaired.report.pitch_max_shift < 2.0,
            "steady gapped bursts must not drift: shift={}",
            repaired.report.pitch_max_shift
        );
        let before = amplitude_at(&samples[4_000..segment - 4_000], rate, 1_000.0);
        let after = amplitude_at(&repaired.samples[4_000..segment - 4_000], rate, 1_000.0);
        let db = 20.0 * (after / before).log10();
        assert!(
            db.abs() < 1.0,
            "gapped 1000 Hz tone lost too much level: {db:.2} dB ({before} -> {after})"
        );
        let measured_hz = dominant_hz(&repaired.samples[4_000..segment - 4_000], rate);
        let cents = 1200.0 * (measured_hz / 1_000.0).log2();
        assert!(
            cents.abs() < 5.0,
            "60 Hz hum shifted pitch by {cents:.2} cents ({measured_hz:.2} Hz)"
        );
    }

    #[test]
    fn repair_measures_the_mains_when_the_choice_is_open() {
        let rate = 48_000.0;
        let count = 48_000;
        let mut samples = Vec::with_capacity(count);
        for i in 0..count {
            let t = i as f64 / rate;
            samples.push(
                0.3 * (TWO_PI * 60.0 * t).sin() + 0.3 * (TWO_PI * 1_000.0 * t).sin(),
            );
        }
        let track = Track {
            sample_rate: rate,
            samples,
        };
        let settings = Settings {
            mains: Mains::Measured,
            ..Settings::default()
        };
        let repaired = repair(&track, &settings);
        assert_eq!(repaired.report.hum_hz, 60.0);
        let hum_after = amplitude_at(&repaired.samples, rate, 60.0);
        assert!(
            hum_after < 0.05,
            "The measured hum is notched away: {hum_after}"
        );
    }

    #[test]
    fn repair_of_an_empty_track_is_empty() {
        let track = silent(48_000.0, 0);
        let repaired = repair(&track, &Settings::default());
        assert!(repaired.samples.is_empty());
        assert_eq!(repaired.report.clicks, 0);
        assert_eq!(repaired.report.hum_hz, 0.0);
        assert_eq!(repaired.report.level_in, 0.0);
        assert_eq!(repaired.report.level_out, 0.0);
    }

    #[test]
    fn repair_of_a_silent_track_is_silent() {
        let track = silent(48_000.0, 48_000);
        let repaired = repair(&track, &Settings::default());
        for value in &repaired.samples {
            assert!(value.abs() < 1e-12, "Silence gains content");
        }
        assert_eq!(repaired.report.clicks, 0);
    }

    #[test]
    fn repair_of_a_rate_outside_the_range_passes_through() {
        let track = Track {
            sample_rate: 100.0,
            samples: vec![0.5, -0.5, 0.5],
        };
        let repaired = repair(&track, &Settings::default());
        assert_eq!(repaired.samples, track.samples);
        assert_eq!(repaired.report.clicks, 0);
        assert_eq!(repaired.report.hum_hz, 0.0);
    }

    #[test]
    fn track_helpers_measure_and_build() {
        let track = silent(48_000.0, 1_000);
        assert_eq!(track.rms(), 0.0);
        let mut loud = silent(48_000.0, 4);
        loud.samples = vec![1.0, -1.0, 1.0, -1.0];
        assert!((loud.rms() - 1.0).abs() < 1e-12);
        let quiet = Track {
            sample_rate: 48_000.0,
            samples: vec![0.5, 0.5, 0.5, 0.5],
        };
        assert!((quiet.rms() - 0.5).abs() < 1e-12);
    }

    #[test]
    fn mains_choice_validates_strictly() {
        assert_eq!(Mains::default(), Mains::Measured);
        assert_eq!(Mains::Measured.label(), "measured");
        assert_eq!(Mains::Fifty.label(), "fifty");
        assert_eq!(Mains::Sixty.label(), "sixty");
        assert_eq!(mains_choice(&json!("auto")), Ok(Mains::Measured));
        assert_eq!(mains_choice(&json!("50")), Ok(Mains::Fifty));
        assert_eq!(mains_choice(&json!("60")), Ok(Mains::Sixty));
        for bad in [
            json!("96"),
            json!(""),
            json!("   "),
            json!(null),
            json!(60),
            json!(2),
            json!(true),
        ] {
            assert!(mains_choice(&bad).is_err(), "must reject {bad}");
        }
    }

    #[test]
    fn strict_validation_rejects_bad_types_ranges_and_unknown_fields() {
        for bad in [
            json!({"bogus_field": 1}),
            json!({"action": "repair"}),
            json!({"hum_harmonics": 0}),
            json!({"hum_harmonics": 13}),
            json!({"hum_harmonics": 4.5}),
            json!({"hum_harmonics": "8"}),
            json!({"hum_harmonics": null}),
            json!({"click_threshold": 0.0}),
            json!({"click_threshold": -0.1}),
            json!({"click_threshold": 1.1}),
            json!({"click_threshold": ""}),
            json!({"hiss_reduction": -0.5}),
            json!({"hiss_reduction": 6.5}),
            json!({"hiss_reduction": null}),
            json!({"pitch_strength": -0.1}),
            json!({"pitch_strength": 1.2}),
            json!({"pitch_strength": "0.5"}),
            json!({"output_format": ""}),
            json!({"output_format": "   "}),
            json!({"output_format": null}),
            json!({"output_format": "mp3"}),
            json!({"track": -1}),
            json!({"track": 1.5}),
            json!({"track": "0"}),
            json!({"measure": "true"}),
            json!({"measure": 1}),
            json!({"measure": null}),
            json!({"measure": true, "output": "/tmp/nope.wav"}),
            json!({"output": "../../evil.wav"}),
            json!({"output": "/tmp/reloc/../../evil2.wav"}),
            json!({"output": "../out/../evil5.wav"}),
            json!({"output": "..\\..\\evil.wav"}),
            json!({"source": ""}),
            json!({"source": "   "}),
            json!({"source": null}),
        ] {
            let map = bad.as_object().unwrap();
            assert!(
                validate_request_fields(map).is_err(),
                "validate_request_fields must reject {bad}"
            );
        }
    }

    #[test]
    fn de_click_preserves_clean_high_frequency_tones_and_music_at_defaults() {
        let rate = 48_000.0;
        let count = 2 * 48_000;
        let settings = Settings::default();

        // Clean 3 kHz, 6 kHz, 8 kHz, and 12 kHz @ 0.5 amp must have 0 false
        // clicks and <0.2 dB RMS change across both de_click and full repair.
        for hz in [3_000.0, 6_000.0, 8_000.0, 12_000.0] {
            let reference = tone(count, rate, hz, 0.5);
            let mut declicked = reference.clone();
            let false_clicks = de_click(
                &mut declicked,
                settings.click_threshold,
                settings.click_window,
                settings.click_max_run,
            );
            assert_eq!(
                false_clicks, 0,
                "clean {hz} Hz @ 0.5 amp must have 0 false clicks in de_click"
            );
            assert_eq!(
                declicked, reference,
                "clean {hz} Hz @ 0.5 amp must pass de_click bit-identically"
            );

            let repaired = repair(
                &Track {
                    sample_rate: rate,
                    samples: reference.clone(),
                },
                &settings,
            );
            assert_eq!(
                repaired.report.clicks, 0,
                "full repair on clean {hz} Hz @ 0.5 amp must report 0 clicks"
            );
            let rms_in = rms_of(&reference);
            let rms_out = rms_of(&repaired.samples);
            let delta_db = 20.0 * (rms_out / rms_in).log10();
            assert!(
                delta_db.abs() < 0.2,
                "clean {hz} Hz @ 0.5 amp RMS changed by {delta_db:.4} dB ({rms_in:.4} -> {rms_out:.4})"
            );
        }

        // Dense multi-partial music chord (440 Hz + 3 kHz + 6 kHz + 8 kHz)
        // plus hard-cut silence-to-6-kHz tone bursts must also incur 0 false clicks.
        let mut chord: Vec<f64> = (0..count)
            .map(|i| {
                let t = i as f64 / rate;
                0.15 * (TWO_PI * 440.0 * t).sin()
                    + 0.22 * (TWO_PI * 3_000.0 * t).sin()
                    + 0.22 * (TWO_PI * 6_000.0 * t).sin()
                    + 0.20 * (TWO_PI * 8_000.0 * t).sin()
            })
            .collect();
        let chord_ref = chord.clone();
        assert_eq!(
            de_click(
                &mut chord,
                settings.click_threshold,
                settings.click_window,
                settings.click_max_run,
            ),
            0,
            "multi-partial HF music chord must have 0 false clicks"
        );
        assert_eq!(chord, chord_ref);

        let mut gated_6k: Vec<f64> = (0..count)
            .map(|i| {
                if (i / 12_000) % 2 == 1 {
                    0.5 * (TWO_PI * 6_000.0 * i as f64 / rate).sin()
                } else {
                    0.0
                }
            })
            .collect();
        let gated_ref = gated_6k.clone();
        assert_eq!(
            de_click(
                &mut gated_6k,
                settings.click_threshold,
                settings.click_window,
                settings.click_max_run,
            ),
            0,
            "abrupt 6 kHz @ 0.5 amp gated bursts must have 0 false clicks"
        );
        assert_eq!(gated_6k, gated_ref);
    }

    #[test]
    fn de_click_detects_and_repairs_impulses_on_high_frequency_programme() {
        let rate = 48_000.0;
        let count = 48_000;
        let settings = Settings::default();

        for hz in [3_000.0, 6_000.0, 8_000.0] {
            let clean = tone(count, rate, hz, 0.5);
            let mut damaged = clean.clone();

            // Inject 5 realistic impulsive defects: single spikes, bipolar
            // head-switching clicks, and a 4-sample dust pop burst.
            damaged[4_000] += 0.58;
            damaged[12_123] -= 0.62;
            damaged[20_500] += 0.65;
            damaged[20_501] -= 0.60;
            damaged[31_000] += 0.70;
            damaged[31_001] -= 0.55;
            damaged[31_002] += 0.50;
            damaged[31_003] -= 0.45;
            damaged[41_777] += 0.55;

            let err_before = rms_of(
                &damaged
                    .iter()
                    .zip(&clean)
                    .map(|(d, c)| d - c)
                    .collect::<Vec<_>>(),
            );
            let clicks = de_click(
                &mut damaged,
                settings.click_threshold,
                settings.click_window,
                settings.click_max_run,
            );
            assert_eq!(
                clicks, 5,
                "all 5 impulses on {hz} Hz @ 0.5 amp must be detected without false positives"
            );

            // Every sample well outside the 5 click sites must remain bit-identical.
            let sites = [
                3_996..4_005,
                12_119..12_128,
                20_496..20_506,
                30_996..31_008,
                41_773..41_782,
            ];
            for i in 0..count {
                if sites.iter().any(|r| r.contains(&i)) {
                    continue;
                }
                assert_eq!(
                    damaged[i], clean[i],
                    "clean sample {i} on {hz} Hz tone was modified outside click sites"
                );
            }

            let err_after = rms_of(
                &damaged
                    .iter()
                    .zip(&clean)
                    .map(|(d, c)| d - c)
                    .collect::<Vec<_>>(),
            );
            assert!(
                err_after < err_before * 0.1,
                "{hz} Hz impulse residual must drop >20 dB: {err_before:.6} -> {err_after:.6}"
            );
            let rms_db = 20.0 * (rms_of(&damaged) / rms_of(&clean)).log10();
            assert!(
                rms_db.abs() < 0.05,
                "{hz} Hz RMS after impulse repair drifted by {rms_db:.4} dB"
            );
        }
    }

    #[test]
    fn parallel_repair_is_bit_deterministic_and_honors_r16_budget_caps() {
        use crate::memory_budget::{BudgetPolicy, Ceiling, MemoryCapacity, ResourceMode};

        let rate = 48_000.0;
        let count = 3 * 48_000;
        let mut samples = Vec::with_capacity(count);
        for i in 0..count {
            let t = i as f64 / rate;
            let f_inst = 3_000.0 * (1.0 + 0.012 * (TWO_PI * 1.5 * t).sin());
            let mut v = 0.45 * (TWO_PI * f_inst * t).sin()
                + 0.15 * (TWO_PI * 60.0 * t).sin()
                + 0.04 * noise(i as u64);
            if i == 15_000 || i == 75_000 || i == 120_000 {
                v += 0.65;
            }
            samples.push(v);
        }
        let track = Track {
            sample_rate: rate,
            samples,
        };
        let settings = Settings::default();

        let single = with_scoped_workers(1, || repair(&track, &settings));
        let multi = with_scoped_workers(4, || repair(&track, &settings));
        assert_eq!(single.report, multi.report, "parallel report must match 1-worker");
        assert_eq!(
            single.samples, multi.samples,
            "parallel samples must match 1-worker bit-for-bit"
        );
        let measured_1 = with_scoped_workers(1, || measure(&track, &settings));
        let measured_4 = with_scoped_workers(4, || measure(&track, &settings));
        assert_eq!(measured_1, measured_4);

        // Verify R4/R16 budget partitioning scales across cores and clamps under tight RAM caps.
        let cap_32g = MemoryCapacity::new(32 << 30, 24 << 30, 0, 0, false);
        let std_policy = BudgetPolicy::new(ResourceMode::Standard, cap_32g);
        let (ch_w, in_w) = channel_and_inner_workers(&std_policy, 32, 2, 60 * 48_000);
        assert_eq!(ch_w, 2, "stereo uses 2 concurrent channel workers on 32 cores");
        assert_eq!(in_w, 16, "each stereo channel gets 16 inner workers (2*16 = 32)");
        assert!(ch_w * in_w <= 32, "never oversubscribes usable cores");

        // Tight 150 MiB ceiling with 8 channels of ~138 MiB working set each -> caps at 1 channel worker.
        let tight_policy = BudgetPolicy::with_ceiling(
            ResourceMode::Standard,
            cap_32g,
            2 << 30,
            Ceiling::Bytes(150 << 20),
        );
        let (tight_ch, tight_in) = channel_and_inner_workers(&tight_policy, 32, 8, 60 * 48_000);
        assert_eq!(
            tight_ch, 1,
            "tight R16 ceiling must cap concurrent channel workers"
        );
        assert!(tight_ch * tight_in <= 32);
    }

    #[test]
    fn settings_default_to_a_full_but_gentle_chain() {
        let settings = Settings::default();
        assert!(settings.de_click && settings.stabilize && settings.hum && settings.hiss);
        assert_eq!(settings.mains, Mains::Measured);
        assert!(settings.click_threshold > 0.0 && settings.click_window >= 1);
        assert!(settings.pitch_strength >= 0.0 && settings.pitch_strength <= 1.0);
        assert!(settings.hum_bandwidth_hz > 0.0);
        assert!(settings.hiss_oversubtraction >= 1.0 && settings.hiss_floor < 0.5);
    }
}
