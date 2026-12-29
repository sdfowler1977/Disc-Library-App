//! JPEG 2000 discrete wavelet transforms (ITU-T T.800 Annex F).
//!
//! Implements both:
//! - The 5/3 reversible integer lifting transform (lossless, exact `i64` arithmetic).
//! - The 9/7 irreversible floating-point lifting transform (lossy, `f64` precision).
//!
//! Both transforms handle arbitrary tile-component origin coordinates `(x0, y0)`
//! and dimensions `(w, h)` including odd parity (`cas = coord & 1`) and 1-sample
//! edge subbands per ITU-T T.800 F.3 / F.4.

/// CDF 9/7 lifting constants (ITU-T T.800 Table F.4).
const ALPHA: f64 = -1.586134342059924;
const BETA: f64 = -0.052980118572961;
const GAMMA: f64 = 0.882911075530934;
const DELTA: f64 = 0.443506852043971;
const K: f64 = 1.230174104914001;
const INV_K: f64 = 1.0 / K;

/// Ceiling division for non-negative integers `a / b`.
#[inline]
pub fn ceil_div(a: usize, b: usize) -> usize {
    a.div_ceil(b)
}

/// Floor division by 2 for non-negative integers.
#[inline]
pub fn floor_div2(a: usize) -> usize {
    a >> 1
}

/// Ceiling division by 2 for non-negative integers.
#[inline]
pub fn ceil_div2(a: usize) -> usize {
    (a + 1) >> 1
}

/// Whole-sample symmetric extension index into `0..n` (for `n > 1`).
#[inline]
fn sym_ext(idx: isize, n: usize) -> usize {
    if n <= 1 {
        return 0;
    }
    let period = 2 * (n as isize - 1);
    let mut m = idx % period;
    if m < 0 {
        m += period;
    }
    if m >= n as isize {
        (period - m) as usize
    } else {
        m as usize
    }
}

/// Splits a 1D range `[x0, x1)` into `(low_len, high_len)` per T.800 B.5.
#[inline]
pub fn split_counts(x0: usize, x1: usize) -> (usize, usize) {
    let sn = ceil_div2(x1).saturating_sub(ceil_div2(x0));
    let dn = floor_div2(x1).saturating_sub(floor_div2(x0));
    (sn, dn)
}

/// Forward 1D 5/3 reversible integer lifting transform on `line` covering
/// reference grid coordinates `[x0, x0 + line.len())`.
/// Output layout: `[low (sn samples) | high (dn samples)]`.
pub fn forward_53_1d(line: &mut [i64], x0: usize, scratch: &mut Vec<i64>) {
    let n = line.len();
    if n == 0 {
        return;
    }
    let cas = x0 & 1;
    if n == 1 {
        if cas == 1 {
            line[0] <<= 1;
        }
        return;
    }
    let (sn, dn) = split_counts(x0, x0 + n);
    scratch.clear();
    scratch.extend_from_slice(line);

    // Step 1: High-pass predict at odd reference-grid positions.
    // Local index i corresponds to grid coordinate (x0 + i).
    // (x0 + i) is odd iff (i & 1) != cas.
    let first_odd = if cas == 0 { 1 } else { 0 };
    let mut i = first_odd;
    while i < n {
        let left = scratch[sym_ext(i as isize - 1, n)];
        let right = scratch[sym_ext(i as isize + 1, n)];
        scratch[i] -= (left + right) >> 1;
        i += 2;
    }

    // Step 2: Low-pass update at even reference-grid positions.
    let first_even = if cas == 0 { 0 } else { 1 };
    let mut i = first_even;
    while i < n {
        let left = scratch[sym_ext(i as isize - 1, n)];
        let right = scratch[sym_ext(i as isize + 1, n)];
        scratch[i] += (left + right + 2) >> 2;
        i += 2;
    }

    // De-interleave into [low | high].
    for k in 0..sn {
        line[k] = scratch[first_even + 2 * k];
    }
    for k in 0..dn {
        line[sn + k] = scratch[first_odd + 2 * k];
    }
}

/// Inverse 1D 5/3 reversible integer lifting transform on `line` stored as
/// `[low (sn samples) | high (dn samples)]` for reference grid `[x0, x0 + n)`.
pub fn inverse_53_1d(line: &mut [i64], x0: usize, scratch: &mut Vec<i64>) {
    let n = line.len();
    if n == 0 {
        return;
    }
    let cas = x0 & 1;
    if n == 1 {
        if cas == 1 {
            line[0] >>= 1;
        }
        return;
    }
    let (sn, dn) = split_counts(x0, x0 + n);
    let first_even = if cas == 0 { 0 } else { 1 };
    let first_odd = if cas == 0 { 1 } else { 0 };

    scratch.resize(n, 0);
    for k in 0..sn {
        scratch[first_even + 2 * k] = line[k];
    }
    for k in 0..dn {
        scratch[first_odd + 2 * k] = line[sn + k];
    }

    // Step 1: Undo low-pass update at even grid positions.
    let mut i = first_even;
    while i < n {
        let left = scratch[sym_ext(i as isize - 1, n)];
        let right = scratch[sym_ext(i as isize + 1, n)];
        scratch[i] -= (left + right + 2) >> 2;
        i += 2;
    }

    // Step 2: Undo high-pass predict at odd grid positions.
    let mut i = first_odd;
    while i < n {
        let left = scratch[sym_ext(i as isize - 1, n)];
        let right = scratch[sym_ext(i as isize + 1, n)];
        scratch[i] += (left + right) >> 1;
        i += 2;
    }

    line.copy_from_slice(&scratch[..n]);
}

/// Forward 1D 9/7 irreversible lifting transform in `f64` precision.
/// Output layout: `[low (sn samples) | high (dn samples)]`.
pub fn forward_97_1d(line: &mut [f64], x0: usize, scratch: &mut Vec<f64>) {
    let n = line.len();
    if n <= 1 {
        return;
    }
    let cas = x0 & 1;
    let (sn, dn) = split_counts(x0, x0 + n);
    let first_even = if cas == 0 { 0 } else { 1 };
    let first_odd = if cas == 0 { 1 } else { 0 };

    scratch.clear();
    scratch.extend_from_slice(line);

    // Lifting steps 1..4
    let mut i = first_odd;
    while i < n {
        let l = scratch[sym_ext(i as isize - 1, n)];
        let r = scratch[sym_ext(i as isize + 1, n)];
        scratch[i] += ALPHA * (l + r);
        i += 2;
    }
    let mut i = first_even;
    while i < n {
        let l = scratch[sym_ext(i as isize - 1, n)];
        let r = scratch[sym_ext(i as isize + 1, n)];
        scratch[i] += BETA * (l + r);
        i += 2;
    }
    let mut i = first_odd;
    while i < n {
        let l = scratch[sym_ext(i as isize - 1, n)];
        let r = scratch[sym_ext(i as isize + 1, n)];
        scratch[i] += GAMMA * (l + r);
        i += 2;
    }
    let mut i = first_even;
    while i < n {
        let l = scratch[sym_ext(i as isize - 1, n)];
        let r = scratch[sym_ext(i as isize + 1, n)];
        scratch[i] += DELTA * (l + r);
        i += 2;
    }

    // Scaling & de-interleaving (unit DC gain: low *= 1/K, high *= K).
    for k in 0..sn {
        line[k] = scratch[first_even + 2 * k] * INV_K;
    }
    for k in 0..dn {
        line[sn + k] = scratch[first_odd + 2 * k] * K;
    }
}

/// Inverse 1D 9/7 irreversible lifting transform in `f64` precision.
pub fn inverse_97_1d(line: &mut [f64], x0: usize, scratch: &mut Vec<f64>) {
    let n = line.len();
    if n <= 1 {
        return;
    }
    let cas = x0 & 1;
    let (sn, dn) = split_counts(x0, x0 + n);
    let first_even = if cas == 0 { 0 } else { 1 };
    let first_odd = if cas == 0 { 1 } else { 0 };

    scratch.resize(n, 0.0);
    for k in 0..sn {
        scratch[first_even + 2 * k] = line[k] * K;
    }
    for k in 0..dn {
        scratch[first_odd + 2 * k] = line[sn + k] * INV_K;
    }

    // Inverse lifting steps 3..6
    let mut i = first_even;
    while i < n {
        let l = scratch[sym_ext(i as isize - 1, n)];
        let r = scratch[sym_ext(i as isize + 1, n)];
        scratch[i] -= DELTA * (l + r);
        i += 2;
    }
    let mut i = first_odd;
    while i < n {
        let l = scratch[sym_ext(i as isize - 1, n)];
        let r = scratch[sym_ext(i as isize + 1, n)];
        scratch[i] -= GAMMA * (l + r);
        i += 2;
    }
    let mut i = first_even;
    while i < n {
        let l = scratch[sym_ext(i as isize - 1, n)];
        let r = scratch[sym_ext(i as isize + 1, n)];
        scratch[i] -= BETA * (l + r);
        i += 2;
    }
    let mut i = first_odd;
    while i < n {
        let l = scratch[sym_ext(i as isize - 1, n)];
        let r = scratch[sym_ext(i as isize + 1, n)];
        scratch[i] -= ALPHA * (l + r);
        i += 2;
    }

    line.copy_from_slice(&scratch[..n]);
}

/// Resolution level bounds `(x0, y0, x1, y1)` for a tile-component with grid
/// bounds `(tx0, ty0, tx1, ty1)`, `num_res = nl + 1` resolutions, at resolution
/// index `r` (`0` = coarsest LL, `nl` = full resolution).
pub fn resolution_bounds(
    tx0: usize,
    ty0: usize,
    tx1: usize,
    ty1: usize,
    nl: usize,
    r: usize,
) -> (usize, usize, usize, usize) {
    let shift = nl - r;
    let denom = 1usize << shift;
    (
        ceil_div(tx0, denom),
        ceil_div(ty0, denom),
        ceil_div(tx1, denom),
        ceil_div(ty1, denom),
    )
}

/// Forward 2D 5/3 reversible DWT in-place on a `w * h` tile-component buffer
/// at origin `(tx0, ty0)` for `nl` decomposition levels.
///
/// The resulting buffer stores the Mallat pyramid in-place: at each level from
/// finest (`r = nl`) down to coarsest (`r = 1`), the active region `[0..rw, 0..rh]`
/// is split horizontally into `[LL/LH | HL/HH]` and vertically into `[LL/HL ; LH/HH]`.
pub fn forward_53_2d(
    buf: &mut [i64],
    stride: usize,
    tx0: usize,
    ty0: usize,
    tx1: usize,
    ty1: usize,
    nl: usize,
) {
    if nl == 0 || tx1 <= tx0 || ty1 <= ty0 {
        return;
    }
    let mut scratch = Vec::new();
    let mut col = Vec::new();

    for r in (1..=nl).rev() {
        let (rx0, ry0, rx1, ry1) = resolution_bounds(tx0, ty0, tx1, ty1, nl, r);
        let rw = rx1 - rx0;
        let rh = ry1 - ry0;
        if rw == 0 || rh == 0 {
            continue;
        }
        // ITU-T T.800 Figure F.13 (2D_SD): vertical pass first, then horizontal pass.
        col.resize(rh, 0);
        for x in 0..rw {
            for y in 0..rh {
                col[y] = buf[y * stride + x];
            }
            forward_53_1d(&mut col, ry0, &mut scratch);
            for y in 0..rh {
                buf[y * stride + x] = col[y];
            }
        }
        for y in 0..rh {
            let row = &mut buf[y * stride..y * stride + rw];
            forward_53_1d(row, rx0, &mut scratch);
        }
    }
}

/// Inverse 2D 5/3 reversible DWT in-place on a `w * h` tile-component buffer.
pub fn inverse_53_2d(
    buf: &mut [i64],
    stride: usize,
    tx0: usize,
    ty0: usize,
    tx1: usize,
    ty1: usize,
    nl: usize,
) {
    if nl == 0 || tx1 <= tx0 || ty1 <= ty0 {
        return;
    }
    let mut scratch = Vec::new();
    let mut col = Vec::new();

    for r in 1..=nl {
        let (rx0, ry0, rx1, ry1) = resolution_bounds(tx0, ty0, tx1, ty1, nl, r);
        let rw = rx1 - rx0;
        let rh = ry1 - ry0;
        if rw == 0 || rh == 0 {
            continue;
        }
        // ITU-T T.800 Figure F.3 (2D_SR): horizontal inverse first, then vertical inverse.
        for y in 0..rh {
            let row = &mut buf[y * stride..y * stride + rw];
            inverse_53_1d(row, rx0, &mut scratch);
        }
        col.resize(rh, 0);
        for x in 0..rw {
            for y in 0..rh {
                col[y] = buf[y * stride + x];
            }
            inverse_53_1d(&mut col, ry0, &mut scratch);
            for y in 0..rh {
                buf[y * stride + x] = col[y];
            }
        }
    }
}

/// Forward 2D 9/7 irreversible DWT in-place in `f64` precision.
pub fn forward_97_2d(
    buf: &mut [f64],
    stride: usize,
    tx0: usize,
    ty0: usize,
    tx1: usize,
    ty1: usize,
    nl: usize,
) {
    if nl == 0 || tx1 <= tx0 || ty1 <= ty0 {
        return;
    }
    let mut scratch = Vec::new();
    let mut col = Vec::new();

    for r in (1..=nl).rev() {
        let (rx0, ry0, rx1, ry1) = resolution_bounds(tx0, ty0, tx1, ty1, nl, r);
        let rw = rx1 - rx0;
        let rh = ry1 - ry0;
        if rw == 0 || rh == 0 {
            continue;
        }
        // ITU-T T.800 Figure F.13 (2D_SD): vertical pass first, then horizontal pass.
        col.resize(rh, 0.0);
        for x in 0..rw {
            for y in 0..rh {
                col[y] = buf[y * stride + x];
            }
            forward_97_1d(&mut col, ry0, &mut scratch);
            for y in 0..rh {
                buf[y * stride + x] = col[y];
            }
        }
        for y in 0..rh {
            let row = &mut buf[y * stride..y * stride + rw];
            forward_97_1d(row, rx0, &mut scratch);
        }
    }
}

/// Inverse 2D 9/7 irreversible DWT in-place in `f64` precision.
pub fn inverse_97_2d(
    buf: &mut [f64],
    stride: usize,
    tx0: usize,
    ty0: usize,
    tx1: usize,
    ty1: usize,
    nl: usize,
) {
    if nl == 0 || tx1 <= tx0 || ty1 <= ty0 {
        return;
    }
    let mut scratch = Vec::new();
    let mut col = Vec::new();

    for r in 1..=nl {
        let (rx0, ry0, rx1, ry1) = resolution_bounds(tx0, ty0, tx1, ty1, nl, r);
        let rw = rx1 - rx0;
        let rh = ry1 - ry0;
        if rw == 0 || rh == 0 {
            continue;
        }
        // ITU-T T.800 Figure F.3 (2D_SR): horizontal inverse first, then vertical inverse.
        for y in 0..rh {
            let row = &mut buf[y * stride..y * stride + rw];
            inverse_97_1d(row, rx0, &mut scratch);
        }
        col.resize(rh, 0.0);
        for x in 0..rw {
            for y in 0..rh {
                col[y] = buf[y * stride + x];
            }
            inverse_97_1d(&mut col, ry0, &mut scratch);
            for y in 0..rh {
                buf[y * stride + x] = col[y];
            }
        }
    }
}

/// Computes the synthesis L2 norm of the 9/7 wavelet basis function for a
/// subband at decomposition level `level` (`1` = finest, `nl` = coarsest)
/// and orientation (`0=LL, 1=HL, 2=LH, 3=HH`).
///
/// Used to set optimal per-subband quantization step sizes and PCRD distortion
/// weights in 9/7 lossy mode.
pub fn synthesis_norm_97(level: usize, orient: usize) -> f64 {
    // Exact T.800 / JPEG 2000 9/7 synthesis L2 gain table (levels 0..=9).
    // For deeper levels beyond 9, scales by sqrt(2) per level per axis (x2 per 2D level).
    const NORMS: [[f64; 10]; 4] = [
        // LL
        [
            1.000000, 1.965000, 4.177000, 8.403000, 16.90000, 33.84000, 67.69000, 135.3000,
            270.6000, 540.9000,
        ],
        // HL
        [
            2.022000, 3.989000, 8.355000, 17.04000, 34.27000, 68.63000, 137.3000, 274.6000,
            549.0000, 1098.000,
        ],
        // LH
        [
            2.022000, 3.989000, 8.355000, 17.04000, 34.27000, 68.63000, 137.3000, 274.6000,
            549.0000, 1098.000,
        ],
        // HH
        [
            2.080000, 3.865000, 8.307000, 17.18000, 34.71000, 69.59000, 139.3000, 278.6000,
            557.2000, 1114.000,
        ],
    ];
    let idx = if orient == 0 {
        level
    } else {
        level.saturating_sub(1)
    };
    if idx < 10 {
        NORMS[orient][idx]
    } else {
        NORMS[orient][9] * (2.0f64).powi((idx - 9) as i32)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dwt_53_1d_exact_all_sizes_and_parities() {
        let mut scratch = Vec::new();
        for n in 1..=33 {
            for x0 in [0usize, 1, 2, 3, 7] {
                let orig: Vec<i64> = (0..n)
                    .map(|i| ((i * 73 + x0 * 19) % 500) as i64 - 250)
                    .collect();
                let mut buf = orig.clone();
                forward_53_1d(&mut buf, x0, &mut scratch);
                inverse_53_1d(&mut buf, x0, &mut scratch);
                assert_eq!(buf, orig, "5/3 1D mismatch n={n} x0={x0}");
            }
        }
    }

    #[test]
    fn dwt_97_1d_exact_all_sizes_and_parities() {
        let mut scratch = Vec::new();
        for n in 1..=33 {
            for x0 in [0usize, 1, 5] {
                let orig: Vec<f64> = (0..n)
                    .map(|i| ((i * 37 + x0 * 11) % 256) as f64 - 128.0)
                    .collect();
                let mut buf = orig.clone();
                forward_97_1d(&mut buf, x0, &mut scratch);
                inverse_97_1d(&mut buf, x0, &mut scratch);
                for (a, b) in buf.iter().zip(orig.iter()) {
                    assert!(
                        (a - b).abs() < 1e-9,
                        "9/7 1D mismatch n={n} x0={x0}: {a} vs {b}"
                    );
                }
            }
        }
    }

    #[test]
    fn dwt_53_2d_exact_odd_tiles() {
        let (tx0, ty0, w, h) = (3usize, 5usize, 19usize, 17usize);
        let mut orig = vec![0i64; w * h];
        for y in 0..h {
            for x in 0..w {
                orig[y * w + x] = ((x * 29 + y * 53) % 4096) as i64 - 2048;
            }
        }
        let mut buf = orig.clone();
        forward_53_2d(&mut buf, w, tx0, ty0, tx0 + w, ty0 + h, 4);
        inverse_53_2d(&mut buf, w, tx0, ty0, tx0 + w, ty0 + h, 4);
        assert_eq!(buf, orig);
    }

    #[test]
    fn dwt_97_2d_exact_reconstruction() {
        let (tx0, ty0, w, h) = (1usize, 2usize, 23usize, 19usize);
        let mut orig = vec![0.0f64; w * h];
        for y in 0..h {
            for x in 0..w {
                orig[y * w + x] = ((x * 17 + y * 31) % 1024) as f64 - 512.0;
            }
        }
        let mut buf = orig.clone();
        forward_97_2d(&mut buf, w, tx0, ty0, tx0 + w, ty0 + h, 4);
        inverse_97_2d(&mut buf, w, tx0, ty0, tx0 + w, ty0 + h, 4);
        for (a, b) in buf.iter().zip(orig.iter()) {
            assert!((a - b).abs() < 1e-8, "9/7 2D mismatch: {a} vs {b}");
        }
    }
}
