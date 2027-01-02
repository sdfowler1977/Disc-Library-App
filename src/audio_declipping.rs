//! Signed clipping detection and model-based reconstruction of interleaved PCM.
//! The two shoulders of a peak always come from the original channel. See
//! docs/audio-declipping.md for the detection model and research references.
//!
//! Reconstruction goes beyond local interpolation: when the cubic Hermite
//! bridge's parabolic lower envelope dominates a run, the curve is replaced by
//! a discrete minimum-curvature (smoothing spline) solution through the real
//! shoulder samples, refined against the clipping measurement model as a
//! banded box-constrained quadratic program solved with Mehrotra's primal-dual
//! predictor-corrector interior-point method. Every repaired sample stays
//! inside the observed plateau and the documented lift bound without artificial
//! iteration caps or quadratic re-solve passes. The bulk data loops run through
//! runtime-dispatched vector kernels with a portable scalar fallback.

use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::thread;

use crate::media_pipeline::compute::ConversionSchedule;

mod kernels;

pub use kernels::isa_label;

type Result<T> = std::result::Result<T, String>;

/// Square root of IEEE 754-2019 binary64 machine epsilon (`2^-26`, where
/// `f64::EPSILON = 2^-52`). Used as the Tikhonov curvature ridge (bounding
/// the pentadiagonal Hessian condition number below `16 / sqrt(eps)`) and as
/// the KKT duality/stationarity convergence tolerance of the interior-point
/// spline solver.
const SQRT_EPSILON: f64 = 1.490_116_119_384_765_6e-8;

/// Fraction-to-the-boundary damping factor `tau = 0.995` for Mehrotra's
/// primal-dual interior-point method (Nocedal & Wright, *Numerical
/// Optimization*, 2nd ed., 2006, §14.2 p. 409 & §16.6 Algorithm 16.4;
/// Mehrotra 1992).
const MEHROTRA_TAU: f64 = 0.995;

#[derive(Clone, Copy, Debug)]
pub struct Settings {
    /// Magnitude in full-scale units for each polarity.
    pub threshold: f64,
    pub negative_threshold: f64,
    /// Fraction of the distance from a local maximum to its threshold
    /// included in a plateau. Zero requires identical samples.
    pub sensitivity: f64,
    pub min_run: usize,
    /// Soft bound on extrapolation relative to the observed plateau.
    pub max_lift_db: f64,
    pub headroom_db: f64,
}

/// Default settings from in-house synthetic-material measurements documented in
/// `docs/audio-declipping.md` and verified by
/// `audio_declipping_documented_defaults_measure_as_intended`.
impl Default for Settings {
    fn default() -> Self {
        Self {
            threshold: 0.99,
            negative_threshold: 0.99,
            sensitivity: 0.0,
            min_run: 2,
            max_lift_db: 12.0,
            headroom_db: 1.0,
        }
    }
}

impl Settings {
    pub fn validate(&self) -> Result<()> {
        for (key, value) in [
            ("threshold", self.threshold),
            ("negative_threshold", self.negative_threshold),
        ] {
            if !(value > 0.0 && value.is_finite()) {
                return Err(format!("{key} must be a positive finite magnitude"));
            }
        }
        if !(0.0..=1.0).contains(&self.sensitivity) {
            return Err("sensitivity must be between 0 and 1".into());
        }
        if self.min_run == 0 {
            return Err("min_run must be at least one sample".into());
        }
        let lift = 10f64.powf(self.max_lift_db / 20.0);
        if !lift.is_finite() || lift <= 1.0 {
            return Err("max_lift_db must represent a positive finite peak lift".into());
        }
        if !(self.headroom_db >= 0.0 && 10f64.powf(-self.headroom_db / 20.0) > 0.0) {
            return Err("headroom_db must represent a nonnegative, finite attenuation".into());
        }
        Ok(())
    }
}

#[derive(Debug, Default, Clone, PartialEq)]
pub struct Statistics {
    pub positive_runs: usize,
    pub negative_runs: usize,
    pub clipped_samples: usize,
    pub repaired_samples: usize,
    pub unresolved_runs: usize,
    pub input_peak: f64,
    pub reconstructed_peak: f64,
    pub gain: f64,
    pub workers_used: usize,
}

/// Reusable per-worker workspace for the banded LDL^T and Mehrotra
/// interior-point spline solver. Every buffer is grown with `try_reserve_exact`
/// to the largest single run owned by that worker and dropped when the
/// partition scan returns.
#[derive(Default)]
struct SolverWorkspace {
    d: Vec<f64>,
    l1: Vec<f64>,
    l2: Vec<f64>,
    zl: Vec<f64>,
    zu: Vec<f64>,
    dx_aff: Vec<f64>,
}

/// Working scratch held only while one worker scans its partition. Dropped
/// before returning `Part` so temporary solver arrays are never retained
/// across completed partitions.
#[derive(Default)]
struct ScanWorkspace {
    curve: Vec<f64>,
    values: Vec<f64>,
    solver: SolverWorkspace,
}

#[derive(Default)]
struct Part {
    stats: Statistics,
    changes: Vec<(usize, f64)>,
}

/// Exact upper bound in bytes on the heap workspace `repair` can hold
/// simultaneously across all partitions for a track of `samples` interleaved
/// values:
/// - `changes: Vec<(usize, f64)>` across all partitions (at most 2x `Vec`
///   capacity growth over the `samples` positions), plus
/// - exact-reserved per-run buffers (`curve`, `values`/`dx`, and the 6
///   interior-point vectors `d`, `l1`, `l2`, `zl`, `zu`, `dx_aff`), whose
///   maximum run lengths across disjoint worker-owned runs sum to at most
///   `samples`.
pub fn peak_workspace_bytes(samples: usize) -> u64 {
    let per_sample =
        (2 * std::mem::size_of::<(usize, f64)>() + 8 * std::mem::size_of::<f64>()) as u64;
    (samples as u64).saturating_mul(per_sample)
}

fn ensure_exact_len(buf: &mut Vec<f64>, len: usize) -> Result<()> {
    if buf.capacity() < len {
        buf.clear();
        buf.try_reserve_exact(len).map_err(|e| e.to_string())?;
    }
    buf.resize(len, 0.0);
    Ok(())
}

fn check(stop: &AtomicBool) -> Result<()> {
    if stop.load(Ordering::Relaxed) {
        return Err("Audio declipping cancelled".into());
    }
    Ok(())
}

struct Signal<'a> {
    pcm: &'a [f64],
    channels: usize,
    settings: Settings,
    lift: f64,
    stop: &'a AtomicBool,
    isa: kernels::Isa,
}

/// The reliable shoulder samples adjacent to one run, in polarity units. Run
/// sample j sits at node position j, so the shoulders anchor the continuation
/// at -2..-1 and count..count+1. A single reliable sample mirrors flat onto
/// the free edge so the curvature system stays positive definite.
fn anchors(
    pcm: &[f64],
    stride: usize,
    start: usize,
    end: usize,
    count: usize,
    sign: f64,
) -> Vec<(isize, f64)> {
    let mut anchors = Vec::new();
    if let Some(i) = start.checked_sub(stride) {
        anchors.push((-1, pcm[i] * sign));
        if let Some(j) = i.checked_sub(stride) {
            anchors.push((-2, pcm[j] * sign));
        }
    }
    if end < pcm.len() {
        anchors.push((count as isize, pcm[end] * sign));
        if let Some(v) = pcm.get(end + stride) {
            anchors.push((count as isize + 1, v * sign));
        }
    }
    if anchors.len() == 1 {
        let (p, v) = anchors[0];
        anchors.push((if p < 0 { count as isize } else { -1 }, v));
    }
    anchors
}

/// Implicit O(1)-space representation of the pentadiagonal normal-equation
/// Hessian `H = D_2^T D_2 + SQRT_EPSILON * I` and right-hand side `b` for a
/// run of length `count` anchored at shoulder positions outside `0..count`.
/// Every interior row (`2 <= i <= count - 3`) has identical stencil entries
/// `(6 + SQRT_EPSILON, -4, 1)` and `b[i] = 0`, so only the boundary rows are
/// stored explicitly on the stack.
enum CurvatureBands {
    Small {
        h0: [f64; 6],
        h1: [f64; 5],
        b: [f64; 6],
    },
    Large {
        left_h0: [f64; 2],
        right_h0: [f64; 2],
        left_h1: f64,
        right_h1: f64,
        left_b: [f64; 2],
        right_b: [f64; 2],
    },
}

struct CurvatureSystem {
    count: usize,
    bands: CurvatureBands,
    b_inf: f64,
}

impl CurvatureSystem {
    fn new(count: usize, anchors: &[(isize, f64)]) -> Self {
        let p_min = anchors.iter().map(|(p, _)| *p).min().unwrap_or(0).min(0);
        let p_max = anchors
            .iter()
            .map(|(p, _)| *p)
            .max()
            .unwrap_or(count as isize - 1)
            .max(count as isize - 1);
        let anchor_at = |p: isize| anchors.iter().find(|(k, _)| *k == p).map(|&(_, v)| v);
        if count <= 6 {
            let mut h0 = [SQRT_EPSILON; 6];
            let mut h1 = [0.0; 5];
            let mut b = [0.0; 6];
            for q in p_min..=p_max - 2 {
                let mut cst = 0.0;
                let mut terms: [(usize, f64); 3] = [(usize::MAX, 0.0); 3];
                let mut n = 0;
                for (offset, coeff) in [(0isize, 1.0), (1, -2.0), (2, 1.0)] {
                    let p = q + offset;
                    if p < 0 || p >= count as isize {
                        if let Some(v) = anchor_at(p) {
                            cst += coeff * v;
                        }
                    } else {
                        terms[n] = (p as usize, coeff);
                        n += 1;
                    }
                }
                let terms = &terms[..n];
                for &(k1, c1) in terms {
                    b[k1] -= c1 * cst;
                    for &(k2, c2) in terms {
                        if k2 < k1 {
                            continue;
                        }
                        match k2 - k1 {
                            0 => h0[k1] += c1 * c2,
                            1 => h1[k1] += c1 * c2,
                            2 => {}
                            _ => {
                                unreachable!("second differences couple columns at most two apart")
                            }
                        }
                    }
                }
            }
            let b_inf = b[..count].iter().map(|v| v.abs()).fold(0.0f64, f64::max);
            Self {
                count,
                bands: CurvatureBands::Small { h0, h1, b },
                b_inf,
            }
        } else {
            let mut left_h0 = [SQRT_EPSILON; 2];
            let mut right_h0 = [SQRT_EPSILON; 2];
            let mut left_h1 = 0.0;
            let mut right_h1 = 0.0;
            let mut left_b = [0.0; 2];
            let mut right_b = [0.0; 2];
            let last = count - 2;
            // Left boundary rows {0, 1} only appear in windows q in [p_min, 1].
            for q in p_min..=1isize {
                let mut cst = 0.0;
                let mut terms: [(usize, f64); 3] = [(usize::MAX, 0.0); 3];
                let mut n = 0;
                for (offset, coeff) in [(0isize, 1.0), (1, -2.0), (2, 1.0)] {
                    let p = q + offset;
                    if p < 0 {
                        if let Some(v) = anchor_at(p) {
                            cst += coeff * v;
                        }
                    } else {
                        terms[n] = (p as usize, coeff);
                        n += 1;
                    }
                }
                let terms = &terms[..n];
                for &(k1, c1) in terms {
                    if k1 < 2 {
                        left_b[k1] -= c1 * cst;
                        for &(k2, c2) in terms {
                            if k2 == k1 {
                                left_h0[k1] += c1 * c2;
                            } else if k1 == 0 && k2 == 1 {
                                left_h1 += c1 * c2;
                            }
                        }
                    }
                }
            }
            // Right boundary rows {count-2, count-1} only appear in windows
            // q in [count - 4, p_max - 2], completely disjoint from {0, 1}.
            for q in (count as isize - 4)..=(p_max - 2) {
                let mut cst = 0.0;
                let mut terms: [(usize, f64); 3] = [(usize::MAX, 0.0); 3];
                let mut n = 0;
                for (offset, coeff) in [(0isize, 1.0), (1, -2.0), (2, 1.0)] {
                    let p = q + offset;
                    if p >= count as isize {
                        if let Some(v) = anchor_at(p) {
                            cst += coeff * v;
                        }
                    } else {
                        terms[n] = (p as usize, coeff);
                        n += 1;
                    }
                }
                let terms = &terms[..n];
                for &(k1, c1) in terms {
                    if k1 >= last {
                        let slot = k1 - last;
                        right_b[slot] -= c1 * cst;
                        for &(k2, c2) in terms {
                            if k2 == k1 {
                                right_h0[slot] += c1 * c2;
                            } else if k1 == last && k2 == last + 1 {
                                right_h1 += c1 * c2;
                            }
                        }
                    }
                }
            }
            let b_inf = left_b
                .iter()
                .chain(right_b.iter())
                .map(|v| v.abs())
                .fold(0.0f64, f64::max);
            Self {
                count,
                bands: CurvatureBands::Large {
                    left_h0,
                    right_h0,
                    left_h1,
                    right_h1,
                    left_b,
                    right_b,
                },
                b_inf,
            }
        }
    }

    #[inline]
    fn h0(&self, i: usize) -> f64 {
        match &self.bands {
            CurvatureBands::Small { h0, .. } => h0[i],
            CurvatureBands::Large {
                left_h0, right_h0, ..
            } => {
                if i < 2 {
                    left_h0[i]
                } else if i >= self.count - 2 {
                    right_h0[i - (self.count - 2)]
                } else {
                    6.0 + SQRT_EPSILON
                }
            }
        }
    }

    #[inline]
    fn h1(&self, i: usize) -> f64 {
        match &self.bands {
            CurvatureBands::Small { h1, .. } => h1[i],
            CurvatureBands::Large {
                left_h1, right_h1, ..
            } => {
                if i == 0 {
                    *left_h1
                } else if i == self.count - 2 {
                    *right_h1
                } else {
                    -4.0
                }
            }
        }
    }

    #[inline]
    fn b(&self, i: usize) -> f64 {
        match &self.bands {
            CurvatureBands::Small { b, .. } => b[i],
            CurvatureBands::Large {
                left_b, right_b, ..
            } => {
                if i < 2 {
                    left_b[i]
                } else if i >= self.count - 2 {
                    right_b[i - (self.count - 2)]
                } else {
                    0.0
                }
            }
        }
    }

    #[inline]
    fn mul_row(&self, x: &[f64], i: usize) -> f64 {
        let mut s = self.h0(i) * x[i];
        if i >= 1 {
            s += self.h1(i - 1) * x[i - 1];
        }
        if i >= 2 {
            s += x[i - 2];
        }
        if i + 1 < self.count {
            s += self.h1(i) * x[i + 1];
        }
        if i + 2 < self.count {
            s += x[i + 2];
        }
        s
    }

    /// Banded LDL^T factorization of `H + diag(diag_add)` into caller-owned
    /// buffers `(d, l1, l2)` in O(n) time without allocating.
    fn factor(
        &self,
        diag_add: impl Fn(usize) -> f64,
        d: &mut [f64],
        l1: &mut [f64],
        l2: &mut [f64],
    ) {
        let n = self.count;
        for i in 0..n {
            let mut dii = self.h0(i) + diag_add(i);
            if i >= 1 {
                dii -= l1[i - 1] * l1[i - 1] * d[i - 1];
            }
            if i >= 2 {
                dii -= l2[i - 2] * l2[i - 2] * d[i - 2];
            }
            // By the Schur complement theorem, H + Sigma >= SQRT_EPSILON * I
            // has every exact pivot >= SQRT_EPSILON; guard only floating-point loss.
            let pivot = if dii > SQRT_EPSILON {
                dii
            } else {
                SQRT_EPSILON
            };
            d[i] = pivot;
            if i + 1 < n {
                let mut num = self.h1(i);
                if i >= 1 {
                    num -= l2[i - 1] * d[i - 1] * l1[i - 1];
                }
                l1[i] = num / pivot;
            }
            if i + 2 < n {
                l2[i] = 1.0 / pivot;
            }
        }
    }
}

/// Solve `L D L^T x = rhs` in place for a unit-diagonal bandwidth-2 lower
/// triangular factor `L`.
fn solve_banded_in_place(d: &[f64], l1: &[f64], l2: &[f64], rhs: &mut [f64]) {
    let n = d.len();
    for i in 1..n {
        rhs[i] -= l1[i - 1] * rhs[i - 1];
        if i >= 2 {
            rhs[i] -= l2[i - 2] * rhs[i - 2];
        }
    }
    for i in 0..n {
        rhs[i] /= d[i];
    }
    for i in (0..n).rev() {
        let mut x = rhs[i];
        if i + 1 < n {
            x -= l1[i] * rhs[i + 1];
        }
        if i + 2 < n {
            x -= l2[i] * rhs[i + 2];
        }
        rhs[i] = x;
    }
}

/// Solve the discrete minimum-curvature (smoothing spline) reconstruction of
/// one clipped run subject to the clipping measurement box `[peak, peak + bound]`:
///
/// ```text
/// min_{peak <= x_i <= peak + bound}  0.5 * x^T H x - b^T x
/// ```
///
/// where `H = D_2^T D_2 + SQRT_EPSILON * I` is pentadiagonal SPD.
///
/// Pass 1 solves the unconstrained banded system `H x = b` in O(n) time and
/// returns immediately when every sample already lies inside the measurement
/// box. Otherwise, Mehrotra's primal-dual predictor-corrector interior-point
/// method (Mehrotra 1992; Nocedal & Wright 2006, §16.6 Algorithm 16.4) solves
/// the exact convex box-constrained QP using one banded O(n) LDL^T
/// factorization per Newton step and reusable workspace arrays. The loop has
/// no artificial iteration cap: it terminates when both the complementarity
/// gap and dual stationarity residual reach `SQRT_EPSILON` (or when binary64
/// arithmetic cannot advance further). Cancellation is checked before every
/// solve and periodically inside long sweeps.
fn spline_refine(
    anchors: &[(isize, f64)],
    count: usize,
    peak: f64,
    bound: f64,
    curve: &mut [f64],
    dx_buf: &mut [f64],
    work: &mut SolverWorkspace,
    stop: &AtomicBool,
) -> Result<usize> {
    if count == 0 {
        return Ok(0);
    }
    check(stop)?;
    let ceiling = peak + bound;
    if !(ceiling > peak) {
        curve.fill(peak);
        return Ok(1);
    }
    let sys = CurvatureSystem::new(count, anchors);
    ensure_exact_len(&mut work.d, count)?;
    ensure_exact_len(&mut work.l1, count.saturating_sub(1))?;
    ensure_exact_len(&mut work.l2, count.saturating_sub(2))?;
    let d = &mut work.d[..count];
    let l1 = &mut work.l1[..count.saturating_sub(1)];
    let l2 = &mut work.l2[..count.saturating_sub(2)];

    // Pass 1: unconstrained minimum-curvature spline.
    sys.factor(|_| 0.0, d, l1, l2);
    for (i, slot) in curve.iter_mut().enumerate() {
        *slot = sys.b(i);
    }
    solve_banded_in_place(d, l1, l2, curve);
    if curve.iter().all(|&v| v >= peak && v <= ceiling) {
        return Ok(1);
    }

    // Initialize a strictly feasible primal-dual starting point at the box
    // midpoint with exact dual stationarity (r_d = H x - b - z_l + z_u = 0).
    ensure_exact_len(&mut work.zl, count)?;
    ensure_exact_len(&mut work.zu, count)?;
    ensure_exact_len(&mut work.dx_aff, count)?;
    let zl = &mut work.zl[..count];
    let zu = &mut work.zu[..count];
    let dx_aff = &mut work.dx_aff[..count];

    let mid = 0.5 * (peak + ceiling);
    curve.fill(mid);
    let mut grad_inf = 0.0f64;
    for i in 0..count {
        let g = sys.mul_row(curve, i) - sys.b(i);
        dx_buf[i] = g;
        grad_inf = grad_inf.max(g.abs());
    }
    let gamma = 1.0f64.max(grad_inf.sqrt());
    for i in 0..count {
        let g = dx_buf[i];
        zl[i] = g.max(0.0) + gamma;
        zu[i] = (-g).max(0.0) + gamma;
    }

    let dual_scale = 1.0 + sys.b_inf.max(grad_inf);
    let mut passes = 1usize;
    let mut prev_mu = f64::INFINITY;

    loop {
        check(stop)?;
        let mut mu_sum = 0.0f64;
        let mut comp_inf = 0.0f64;
        let mut rd_inf = 0.0f64;
        for i in 0..count {
            if i % 4096 == 0 {
                check(stop)?;
            }
            let sl = curve[i] - peak;
            let su = ceiling - curve[i];
            let cl = sl * zl[i];
            let cu = su * zu[i];
            mu_sum += cl + cu;
            comp_inf = comp_inf.max(cl).max(cu);
            let rd = sys.mul_row(curve, i) - sys.b(i) - zl[i] + zu[i];
            rd_inf = rd_inf.max(rd.abs());
        }
        let mu = mu_sum / (2.0 * count as f64);
        if comp_inf <= SQRT_EPSILON * dual_scale && rd_inf <= SQRT_EPSILON * dual_scale {
            return Ok(passes);
        }

        // Factor the SPD pentadiagonal Newton matrix M = H + diag(zl/sl + zu/su).
        passes += 1;
        sys.factor(
            |i| {
                let sl = curve[i] - peak;
                let su = ceiling - curve[i];
                zl[i] / sl + zu[i] / su
            },
            d,
            l1,
            l2,
        );

        // Stage 1: affine-scaling predictor (sigma = 0, c_l = c_u = 0).
        for i in 0..count {
            if i % 4096 == 0 {
                check(stop)?;
            }
            dx_aff[i] = sys.b(i) - sys.mul_row(curve, i);
        }
        solve_banded_in_place(d, l1, l2, dx_aff);

        let mut alpha_aff = 1.0f64;
        for i in 0..count {
            let sl = curve[i] - peak;
            let su = ceiling - curve[i];
            let dxa = dx_aff[i];
            if dxa < 0.0 {
                alpha_aff = alpha_aff.min(-sl / dxa);
            } else if dxa > 0.0 {
                alpha_aff = alpha_aff.min(su / dxa);
            }
            let dzl = -zl[i] - (zl[i] / sl) * dxa;
            let dzu = -zu[i] + (zu[i] / su) * dxa;
            if dzl < 0.0 {
                alpha_aff = alpha_aff.min(-zl[i] / dzl);
            }
            if dzu < 0.0 {
                alpha_aff = alpha_aff.min(-zu[i] / dzu);
            }
        }

        let mut mu_aff_sum = 0.0f64;
        for i in 0..count {
            let sl = curve[i] - peak;
            let su = ceiling - curve[i];
            let dxa = dx_aff[i];
            let dzl = -zl[i] - (zl[i] / sl) * dxa;
            let dzu = -zu[i] + (zu[i] / su) * dxa;
            let sl_next = (sl + alpha_aff * dxa).max(0.0);
            let su_next = (su - alpha_aff * dxa).max(0.0);
            let zl_next = (zl[i] + alpha_aff * dzl).max(0.0);
            let zu_next = (zu[i] + alpha_aff * dzu).max(0.0);
            mu_aff_sum += sl_next * zl_next + su_next * zu_next;
        }
        let mu_aff = mu_aff_sum / (2.0 * count as f64);
        // Centering parameter sigma = (mu_aff / mu)^3 in [0, 1] (Mehrotra 1992;
        // Nocedal & Wright 2006, §14.2 p. 411).
        let ratio = if mu > 0.0 {
            (mu_aff / mu).clamp(0.0, 1.0)
        } else {
            0.0
        };
        let sigma = ratio * ratio * ratio;
        let target = sigma * mu;

        // Stage 2: centering + second-order Mehrotra corrector, reusing the
        // same banded LDL^T factorization.
        let mut use_corrector = true;
        for i in 0..count {
            if i % 4096 == 0 {
                check(stop)?;
            }
            let sl = curve[i] - peak;
            let su = ceiling - curve[i];
            let dxa = dx_aff[i];
            let dzl_a = -zl[i] - (zl[i] / sl) * dxa;
            let dzu_a = -zu[i] + (zu[i] / su) * dxa;
            let cl = dxa * dzl_a;
            let cu = -dxa * dzu_a;
            dx_buf[i] =
                (sys.b(i) - sys.mul_row(curve, i)) + (target - cl) / sl - (target - cu) / su;
        }
        solve_banded_in_place(d, l1, l2, dx_buf);

        let compute_alpha = |use_corr: bool, dx_slice: &[f64]| -> f64 {
            let mut amax = 1.0f64;
            for i in 0..count {
                let sl = curve[i] - peak;
                let su = ceiling - curve[i];
                let dxi = dx_slice[i];
                if !dxi.is_finite() {
                    return 0.0;
                }
                let (cl, cu) = if use_corr {
                    let dxa = dx_aff[i];
                    (
                        dxa * (-zl[i] - (zl[i] / sl) * dxa),
                        -dxa * (-zu[i] + (zu[i] / su) * dxa),
                    )
                } else {
                    (0.0, 0.0)
                };
                let dzl = -zl[i] + (target - cl - zl[i] * dxi) / sl;
                let dzu = -zu[i] + (target - cu + zu[i] * dxi) / su;
                if !dzl.is_finite() || !dzu.is_finite() {
                    return 0.0;
                }
                if dxi < 0.0 {
                    amax = amax.min(-sl / dxi);
                } else if dxi > 0.0 {
                    amax = amax.min(su / dxi);
                }
                if dzl < 0.0 {
                    amax = amax.min(-zl[i] / dzl);
                }
                if dzu < 0.0 {
                    amax = amax.min(-zu[i] / dzu);
                }
            }
            (MEHROTRA_TAU * amax).min(1.0)
        };

        let mut alpha = compute_alpha(true, dx_buf);
        // If the second-order corrector stalled while the first-order affine
        // direction made progress, fall back to the pure central-path step.
        if !(alpha > 0.0) && alpha_aff > 0.0 {
            use_corrector = false;
            for i in 0..count {
                let sl = curve[i] - peak;
                let su = ceiling - curve[i];
                dx_buf[i] = (sys.b(i) - sys.mul_row(curve, i)) + target / sl - target / su;
            }
            solve_banded_in_place(d, l1, l2, dx_buf);
            alpha = compute_alpha(false, dx_buf);
        }

        let mut moved = false;
        if alpha > 0.0 {
            for i in 0..count {
                let sl = curve[i] - peak;
                let su = ceiling - curve[i];
                let dxi = dx_buf[i];
                let (cl, cu) = if use_corrector {
                    let dxa = dx_aff[i];
                    (
                        dxa * (-zl[i] - (zl[i] / sl) * dxa),
                        -dxa * (-zu[i] + (zu[i] / su) * dxa),
                    )
                } else {
                    (0.0, 0.0)
                };
                let dzl = -zl[i] + (target - cl - zl[i] * dxi) / sl;
                let dzu = -zu[i] + (target - cu + zu[i] * dxi) / su;
                let next_x = curve[i] + alpha * dxi;
                let next_zl = zl[i] + alpha * dzl;
                let next_zu = zu[i] + alpha * dzu;
                if next_x > peak && next_x < ceiling && next_zl > 0.0 && next_zu > 0.0 {
                    if next_x != curve[i] || next_zl != zl[i] || next_zu != zu[i] {
                        moved = true;
                    }
                    curve[i] = next_x;
                    zl[i] = next_zl;
                    zu[i] = next_zu;
                }
            }
        }

        // Stop if binary64 arithmetic reached its precision floor and could no
        // longer reduce complementarity or move any iterate.
        if !moved || !(alpha > 0.0) || (mu >= prev_mu && alpha <= f64::EPSILON) {
            return Ok(passes);
        }
        prev_mu = mu;
    }
}

impl Signal<'_> {
    // Coordinates are frame numbers. Reflect a missing shoulder at a file
    // boundary so the one-sided continuation has zero slope at the edge.
    fn interpolate(
        &self,
        start: usize,
        end: usize,
        rail: f64,
        part: &mut Part,
        work: &mut ScanWorkspace,
    ) -> Result<()> {
        let count = (end - start) / self.channels;
        if count < self.settings.min_run {
            return Ok(());
        }
        let sign = rail.signum();
        let peak = rail.abs();
        if sign > 0.0 {
            part.stats.positive_runs += 1;
        } else {
            part.stats.negative_runs += 1;
        }
        part.stats.clipped_samples += count;
        let stride = self.channels;
        let shoulder = |at: usize, prev: Option<usize>| {
            let height = self.pcm[at] * sign;
            // Estimate the inward derivative from the reliable side. A
            // falling or absent tangent cannot bridge the observed step.
            let step = peak - height;
            let slope = prev
                .and_then(|i| self.pcm.get(i))
                .map_or(step, |v| height - v * sign);
            (height, slope.max(step))
        };
        let left = start
            .checked_sub(stride)
            .map(|i| shoulder(i, i.checked_sub(stride)));
        let right = (end < self.pcm.len()).then(|| shoulder(end, end.checked_add(stride)));
        let (a, b, span, offset) = match (left, right) {
            (Some(a), Some(b)) => (a, b, count + 1, 0),
            (Some(a), None) => (a, a, 2 * count + 1, 0),
            (None, Some(b)) => (b, b, 2 * count + 1, count),
            (None, None) => {
                // A channel saturated from beginning to end has no evidence
                // from which to infer a waveform.
                part.stats.unresolved_runs += 1;
                return Ok(());
            }
        };

        let span = span as f64;
        let bound = peak * self.lift;
        let before = part.changes.len();
        part.changes.try_reserve(count).map_err(|e| e.to_string())?;

        // The reconstruction curve. The cubic Hermite bridge is the baseline;
        // when its parabolic lower envelope dominates the run, the curve is
        // replaced by the minimum-curvature spline through the real shoulder
        // samples and refined against the clipping measurement model.
        ensure_exact_len(&mut work.curve, count)?;
        ensure_exact_len(&mut work.values, count)?;
        let curve = &mut work.curve[..count];
        let values = &mut work.values[..count];
        kernels::curve_hermite(curve, offset, span, a.0, a.1, b.0, b.1, self.isa);
        let dominance = curve.iter().filter(|value| **value < peak).count();
        if dominance * 2 > count {
            let anchors = anchors(self.pcm, stride, start, end, count, sign);
            spline_refine(
                &anchors,
                count,
                peak,
                bound,
                curve,
                values,
                &mut work.solver,
                self.stop,
            )?;
        }
        kernels::excess_map(values, curve, offset, span, peak, a.0, b.0, bound, self.isa);

        for (j, i) in (start..end).step_by(stride).enumerate() {
            if j % 4096 == 0 {
                check(self.stop)?;
            }
            let value = values[j];
            if !value.is_finite() {
                return Err("Peak interpolation exceeded the sample range".into());
            }
            if value > self.pcm[i].abs() {
                part.stats.reconstructed_peak = part.stats.reconstructed_peak.max(value);
                part.changes.push((i, sign * value));
            }
        }
        if part.changes.len() == before {
            part.stats.unresolved_runs += 1;
        }
        Ok(())
    }

    fn scan(&self, range: std::ops::Range<usize>) -> Result<Part> {
        let mut part = Part::default();
        let mut work = ScanWorkspace::default();
        let step = self.channels;
        part.stats.input_peak =
            part.stats
                .input_peak
                .max(kernels::max_abs(self.pcm, range.start, range.end, self.isa));
        for (n, i) in range.enumerate() {
            if n % 4096 == 0 {
                check(self.stop)?;
            }
            let x = self.pcm[i];
            if !x.is_finite() {
                return Err("Audio contains non-finite samples".into());
            }
            let threshold = if x < 0.0 {
                self.settings.negative_threshold
            } else {
                self.settings.threshold
            };
            let sign = x.signum();
            // The worker holding the first sample owns the entire same-sign
            // excursion, including any part beyond its partition boundary.
            if x.abs() < threshold || (i >= step && self.pcm[i - step] * sign >= threshold) {
                continue;
            }
            let mut end = i;
            let mut peak = x.abs();
            while end < self.pcm.len() && self.pcm[end] * sign >= threshold {
                if (end - i) / step % 4096 == 0 {
                    check(self.stop)?;
                }
                peak = peak.max(self.pcm[end].abs());
                end += step;
            }
            let limit = threshold + (peak - threshold) * (1.0 - self.settings.sensitivity);
            let mut first = None;
            for (j, at) in (i..end).step_by(step).enumerate() {
                if j % 4096 == 0 {
                    check(self.stop)?;
                }
                if self.pcm[at].abs() >= limit.min(peak) {
                    first.get_or_insert(at);
                } else if let Some(start) = first.take() {
                    self.interpolate(start, at, sign * peak, &mut part, &mut work)?;
                }
            }
            if let Some(start) = first {
                self.interpolate(start, end, sign * peak, &mut part, &mut work)?;
            }
        }
        Ok(part)
    }
}

/// Repair one track, retaining channel balance with a single peak-derived
/// attenuation. A clean track stays bit exact, even with headroom requested.
/// Zero workers selects all available logical processors. The input is a
/// private working buffer and must be discarded on cancellation or error.
pub fn repair(
    samples: &mut [f64],
    channels: usize,
    settings: Settings,
    workers: usize,
    stop: &AtomicBool,
) -> Result<Statistics> {
    settings.validate()?;
    check(stop)?;
    if channels == 0 || samples.is_empty() || samples.len() % channels != 0 {
        return Err("Expected nonempty complete audio frames".into());
    }
    let active = if workers == 0 {
        crate::memory_budget::host_cpu_cores()
    } else {
        workers
    };
    let isa = kernels::Isa::detect();
    let signal = Signal {
        pcm: samples,
        channels,
        settings,
        lift: 10f64.powf(settings.max_lift_db / 20.0) - 1.0,
        stop,
        isa,
    };
    let len = signal.pcm.len();
    let boundary = |i: usize| i * (len / active) + i.min(len % active);
    let (parts, workers_used): (Vec<Part>, usize) =
        if let Some(schedule) = ConversionSchedule::current() {
            // R4: dispatch the partitions through the shared bounded scheduler's
            // ordered path instead of spawning a second worker pool inside the
            // operation, so concurrent operations share one bounded pool and
            // `workers_used` reports actual thread participation (including
            // serial fallback when the pool cannot start).
            let mut ranges: Vec<std::ops::Range<usize>> = Vec::new();
            ranges
                .try_reserve_exact(active)
                .map_err(|e| e.to_string())?;
            for i in 0..active {
                check(stop)?;
                ranges.push(boundary(i)..boundary(i + 1));
            }
            let (results, participated) =
                std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    schedule.ordered_measured(active, |i| signal.scan(ranges[i].clone()))
                }))
                .map_err(|_| "Audio worker interrupted")?;
            let mut parts = Vec::with_capacity(results.len());
            for result in results {
                parts.push(result?);
            }
            (parts, participated)
        } else {
            let participated = AtomicUsize::new(0);
            let parts = thread::scope(|scope| -> Result<Vec<Part>> {
                let mut tasks = Vec::new();
                tasks
                    .try_reserve_exact(active - 1)
                    .map_err(|e| e.to_string())?;
                let mut parts = Vec::new();
                parts.try_reserve_exact(active).map_err(|e| e.to_string())?;
                let signal = &signal;
                let participated_ref = &participated;
                for i in 1..active {
                    check(stop)?;
                    let range = boundary(i)..boundary(i + 1);
                    tasks.push(
                        thread::Builder::new()
                            .spawn_scoped(scope, move || {
                                participated_ref.fetch_add(1, Ordering::Relaxed);
                                signal.scan(range)
                            })
                            .map_err(|e| format!("Cannot start audio worker: {e}"))?,
                    );
                }
                participated.fetch_add(1, Ordering::Relaxed);
                parts.push(signal.scan(0..boundary(1))?);
                for task in tasks {
                    parts.push(task.join().map_err(|_| "Audio worker interrupted")??);
                }
                Ok(parts)
            })?;
            (parts, participated.load(Ordering::Relaxed))
        };
    let mut total = Statistics {
        gain: 1.0,
        workers_used,
        ..Statistics::default()
    };
    for Part { stats, changes } in parts {
        total.positive_runs += stats.positive_runs;
        total.negative_runs += stats.negative_runs;
        total.clipped_samples += stats.clipped_samples;
        total.unresolved_runs += stats.unresolved_runs;
        total.repaired_samples += changes.len();
        total.input_peak = total.input_peak.max(stats.input_peak);
        total.reconstructed_peak = total.reconstructed_peak.max(stats.reconstructed_peak);
        for (j, (i, value)) in changes.into_iter().enumerate() {
            if j % 4096 == 0 {
                check(stop)?;
            }
            samples[i] = value;
        }
    }
    total.reconstructed_peak = total.reconstructed_peak.max(total.input_peak);
    if total.repaired_samples > 0 {
        // Headroom only attenuates; unity gain (1.0, 0 dB) prevents amplifying
        // tracks whose reconstructed peak already fits below the target ceiling.
        total.gain = (10f64.powf(-settings.headroom_db / 20.0) / total.reconstructed_peak).min(1.0);
        if total.gain <= 0.0 {
            return Err("Headroom exceeds the available numeric range".into());
        }
        if total.gain < 1.0 {
            for block in samples.chunks_mut(4096) {
                check(stop)?;
                kernels::apply_gain(block, total.gain, isa);
            }
        }
    }
    check(stop)?;
    Ok(total)
}

