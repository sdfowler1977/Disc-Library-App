//! Two-dimensional adaptive crosstalk comb for tape pictures.
//!
//! The frequency-interleaved recording of a tape picture folds the chroma
//! subcarrier into the luma band. Where the two overlap the luma carries a
//! subcarrier component that reads as dot crawl along edges and as fine
//! crosstalk texture across the picture. This module separates the two
//! components with a two-dimensional adaptive comb and backs off to an
//! unchanged copy of the picture whenever the crosstalk is too weak to see.
//!
//! The model. A digitized tape sample holds `Y + X`: the luma `Y` plus a
//! crosstalk `X` that is the chroma subcarrier leaking through the frequency
//! interleaving. At the digitization rate tape digitizers use for NTSC and
//! PAL — four times the subcarrier frequency — the subcarrier has a period
//! of four samples and its sign flips between adjacent lines of one field.
//! The comb exploits exactly that property: over a pair of adjacent lines
//! the crosstalk cancels in the vertical average and doubles in the vertical
//! difference, so the vertical average is a luma estimate and the vertical
//! difference is a crosstalk estimate. The assumption holds exactly for the
//! in-field line pairs of a PAL capture and approximately for NTSC; the
//! adaptive weight limits the damage wherever it does not hold.
//!
//! The adaptation. Every pixel of a line pair is correlated against the
//! subcarrier basis over a window of whole subcarrier periods. The squared
//! magnitude of that correlation is the pixel's crosstalk evidence. A pixel
//! takes the separation weight only where the evidence is consistent across
//! two consecutive line pairs: the crosstalk flips sign line by line and
//! crosses the floor in both the pair above and the pair below the pixel,
//! while a horizontal luma edge crosses in one pair only and is left alone.
//! Below [`Settings::noise_floor`] the pixel reads as clean and the comb
//! leaves it bit-identical; above [`Settings::crosstalk_ceiling`] it takes
//! the full separation weight; between the two the weight ramps linearly. A
//! picture whose consistent crosstalk evidence covers less than
//! [`Settings::dirty_fraction`] of its pixels is carried through unchanged
//! as a whole — the no-harm backoff for clean sources such as an optical
//! disc, where a comb would only soften detail that was never damaged.
//!
//! Precision. All sample arithmetic is 16-bit fixed point (R7): a picture
//! sample is held as a 16-bit value centred on zero at one two-hundred and
//! fifty-sixths of a code value, every product and sum stays inside a
//! 32- or 64-bit integer, and no floating point value touches a sample
//! between the input plane and the output plane. Floating point appears only
//! in the reported measurements and in the backoff policy threshold.
//!
//! Layout. The first line of a plane has no vertical reference and is
//! carried through unchanged. Everything is plain Rust over byte planes: no
//! pointer, no operating system call beyond the thread count, no
//! third-party runtime. A banded run writes the same bytes as a
//! single-threaded one. The sub-line time-base refinement that supplies the
//! line alignment the two-line cancellation assumes is a sibling module of
//! this one.

use std::thread;

// ---------------------------------------------------------------- settings

/// Settings for one separation pass.
#[derive(Clone, Debug)]
pub struct Settings {
    /// Worker bands for the plane passes. Zero picks the usable core count.
    pub workers: usize,
    /// Subcarrier period in samples of the plane being separated. Four is
    /// the period of a subcarrier digitized at four times its frequency, the
    /// rate tape digitizers use for NTSC and PAL.
    pub subcarrier_period: usize,
    /// Correlation window, in whole subcarrier periods. Four spans four
    /// subcarrier periods, which is also a whole number of periods of the
    /// four-, eight- and sixteen-sample horizontal structure of stripes,
    /// bars and checkerboards: that structure cancels exactly over the
    /// window and cannot read as crosstalk, while the subcarrier itself
    /// correlates at full amplitude.
    pub window_periods: usize,
    /// Subcarrier-band amplitude of the vertical difference, in code values,
    /// below which a pixel reads as clean and is left bit-identical.
    pub noise_floor: i32,
    /// Amplitude at or above which a pixel takes the full separation weight.
    pub crosstalk_ceiling: i32,
    /// Fraction of pixels that must read as crosstalk before the plane is
    /// combed at all. Below it the plane is carried through unchanged, the
    /// no-harm backoff for clean sources.
    pub dirty_fraction: f64,
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            workers: 0,
            subcarrier_period: 4,
            window_periods: 4,
            noise_floor: 8,
            crosstalk_ceiling: 32,
            dirty_fraction: 0.02,
        }
    }
}

// ---------------------------------------------------------------- report

/// Measured condition of one separated plane.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Metrics {
    /// Pixels whose separation weight was above zero.
    pub combed_pixels: usize,
    /// True when the plane carried too little crosstalk to comb and was
    /// carried through unchanged.
    pub backed_off: bool,
    /// Subcarrier-band amplitude of the vertical difference before the
    /// separation, in code values.
    pub before: f64,
    /// The same amplitude after the separation, in code values.
    pub after: f64,
}

/// Outcome of separating one 4:2:0 picture on 16-bit Q8 (`code << 8`) planes.
#[derive(Clone, Debug)]
pub struct Separated16 {
    pub luma: Vec<u16>,
    pub cb: Vec<u16>,
    pub cr: Vec<u16>,
    pub luma_crosstalk: Vec<u16>,
    pub luma_metrics: Metrics,
    pub chroma_metrics: Metrics,
}

/// Outcome of separating one 4:2:0 picture.
#[cfg(test)]
#[derive(Clone, Debug)]
pub struct Separated {
    /// The separated luma plane.
    pub luma: Vec<u8>,
    /// The separated Cb plane.
    pub cb: Vec<u8>,
    /// The separated Cr plane.
    pub cr: Vec<u8>,
    /// The luma crosstalk the comb removed, in code values centred at 128.
    pub luma_crosstalk: Vec<u8>,
    /// Measured condition of the luma plane.
    pub luma_metrics: Metrics,
    /// Measured condition of the two chroma planes, merged: the pixel counts
    /// add, the backoff flag is true only when both chroma planes backed
    /// off, and the energies average.
    pub chroma_metrics: Metrics,
}

// ---------------------------------------------------------------- correlation

/// The prepared constants of one separation pass.
struct Kernel {
    /// The cosine channel of the subcarrier basis, at Q15.
    cos: Vec<i16>,
    /// The sine channel of the subcarrier basis, at Q15.
    sin: Vec<i16>,
    /// The correlation window in samples.
    taps: usize,
    /// The clean-side threshold, squared, in correlation units.
    floor_squared: i64,
    /// The full-separation threshold, squared, in correlation units.
    ceiling_squared: i64,
    /// The span between the two thresholds.
    span: i64,
}

/// The subcarrier basis of one period: the cosine and sine channels at Q15,
/// indexed by the sample position modulo the period.
fn basis(period: usize) -> (Vec<i16>, Vec<i16>) {
    let mut cos = Vec::with_capacity(period);
    let mut sin = Vec::with_capacity(period);
    for k in 0..period {
        let angle = 2.0 * std::f64::consts::PI * k as f64 / period as f64;
        cos.push((32767.0 * angle.cos()).round() as i16);
        sin.push((32767.0 * angle.sin()).round() as i16);
    }
    (cos, sin)
}

/// Prepare the correlation constants of one separation pass.
///
/// A pure subcarrier crosstalk of `a` code values reads at the magnitude
/// `a * 128 * taps` over the window: the anti-phase crosstalk doubles in the
/// vertical difference and every sample of the window contributes, but the
/// subcarrier power splits evenly between the cosine and sine channels, so
/// each channel carries half of the full-window sum. The thresholds are
/// stored squared so the sample path never takes a square root.
fn kernel(period: usize, settings: &Settings) -> Kernel {
    assert!(period >= 1, "the subcarrier period must be at least one sample");
    let taps = (settings.window_periods.max(1) * period).max(2);
    let (cos, sin) = basis(period);
    let floor = (settings.noise_floor.max(0) as i64) * 128 * taps as i64;
    let ceiling = (settings.crosstalk_ceiling.max(settings.noise_floor.max(0)) as i64)
        * 128
        * taps as i64;
    Kernel {
        cos,
        sin,
        taps,
        floor_squared: floor * floor,
        ceiling_squared: ceiling * ceiling,
        span: ceiling * ceiling - floor * floor,
    }
}

/// The squared subcarrier-band magnitude of the vertical difference at one
/// sample. `diff` holds the Q8 vertical difference of one line pair and the
/// basis is indexed by the absolute sample position, so the correlation
/// follows the subcarrier across the picture. Within half a correlation
/// window of the picture ends the vertical reference is truncated, and a
/// truncated window reads horizontal structure as crosstalk that is not
/// there: the window does not reach there and the sample reads as clean.
fn amplitude_squared(
    diff: &[i32],
    x: usize,
    width: usize,
    kernel: &Kernel,
) -> i64 {
    let half = kernel.taps / 2;
    let tail = kernel.taps - half;
    if (x as i64) < half as i64 || (x as i64) + tail as i64 > width as i64 {
        return 0;
    }
    let period = kernel.cos.len() as i64;
    let mut in_phase: i64 = 0;
    let mut quad: i64 = 0;
    for k in -(half as i64)..(tail as i64) {
        let index = (x as i64 + k) as usize;
        let phase = index as i64 % period;
        in_phase += diff[index] as i64 * kernel.cos[phase as usize] as i64;
        quad += diff[index] as i64 * kernel.sin[phase as usize] as i64;
    }
    let in_phase = in_phase >> 15;
    let quad = quad >> 15;
    in_phase * in_phase + quad * quad
}

/// The number of worker bands the plane passes use. Zero asks the machine. The
/// requested count and the core count are the caller's runtime configuration:
/// neither carries an artificial ceiling, and the only bound is the picture
/// itself — one band per row at most.
fn worker_bands(requested: usize, rows: usize) -> usize {
    if requested != 0 {
        return requested.max(1);
    }
    let cores = thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(2);
    cores.max(1).min(rows.max(1))
}

#[cfg(test)]
pub fn separate_planar(
    luma: &[u8],
    width: usize,
    height: usize,
    cb: &[u8],
    cr: &[u8],
    chroma_width: usize,
    chroma_height: usize,
    settings: &Settings,
) -> Separated {
    let l16: Vec<u16> = luma.iter().map(|&v| (v as u16) << 8).collect();
    let cb16: Vec<u16> = cb.iter().map(|&v| (v as u16) << 8).collect();
    let cr16: Vec<u16> = cr.iter().map(|&v| (v as u16) << 8).collect();
    let sep = separate_planar_16(&l16, width, height, &cb16, &cr16, chroma_width, chroma_height, settings);
    let down = |p: &[u16]| p.iter().map(|&v| (v >> 8).min(255) as u8).collect();
    Separated {
        luma: down(&sep.luma),
        cb: down(&sep.cb),
        cr: down(&sep.cr),
        luma_crosstalk: down(&sep.luma_crosstalk),
        luma_metrics: sep.luma_metrics,
        chroma_metrics: sep.chroma_metrics,
    }
}

#[cfg(test)]
pub fn dot_crawl_energy(plane: &[u8], width: usize, height: usize, period: usize, settings: &Settings) -> f64 {
    let p16: Vec<u16> = plane.iter().map(|&v| (v as u16) << 8).collect();
    let prepared = kernel(period, settings);
    let (_, amplitude_sum) = evidence_pass_16(&p16, width, height, &prepared);
    let pixels = width * (height - 1);
    amplitude_sum / (256 * prepared.taps) as f64 / pixels as f64
}

fn evidence_pass_16(
    plane: &[u16],
    width: usize,
    height: usize,
    kernel: &Kernel,
) -> (usize, f64) {
    let mut count = 0usize;
    let mut sum = 0f64;
    let mut diff = vec![0i32; width];
    let mut amp = vec![0i64; width];
    let mut prev_amp = vec![0i64; width];
    for y in 1..height {
        let cur = &plane[y * width..(y + 1) * width];
        let prev = &plane[(y - 1) * width..y * width];
        for (slot, (&c, &p)) in diff.iter_mut().zip(cur.iter().zip(prev)) {
            *slot = c as i32 - p as i32;
        }
        for x in 0..width {
            let squared = amplitude_squared(&diff, x, width, kernel);
            amp[x] = squared;
            sum += (squared as f64).sqrt();
        }
        if y >= 2 {
            for x in 0..width {
                if prev_amp[x] > kernel.floor_squared && amp[x] > kernel.floor_squared {
                    count += 1;
                }
            }
        }
        std::mem::swap(&mut prev_amp, &mut amp);
    }
    (count, sum)
}

fn separate_rows_16(
    plane: &[u16],
    width: usize,
    first: usize,
    last: usize,
    out: &mut [u16],
    crosstalk: &mut [u16],
    kernel: &Kernel,
) -> usize {
    const CENTER_Q8: i32 = 128 << 8;
    const MAX_Q8: i32 = 255 << 8;
    let mut combed = 0usize;
    let mut diff = vec![0i32; width];
    let mut next_diff = vec![0i32; width];
    for y in first..last {
        let out_row = &mut out[(y - first) * width..(y - first + 1) * width];
        let cross_row = &mut crosstalk[(y - first) * width..(y - first + 1) * width];
        if y == 0 {
            out_row.copy_from_slice(&plane[..width]);
            cross_row.fill(CENTER_Q8 as u16);
            continue;
        }
        let cur = &plane[y * width..(y + 1) * width];
        let prev = &plane[(y - 1) * width..y * width];
        for (slot, (&c, &p)) in diff.iter_mut().zip(cur.iter().zip(prev)) {
            *slot = c as i32 - p as i32;
        }
        let below = if y + 1 < plane.len() / width {
            let next = &plane[(y + 1) * width..(y + 2) * width];
            for (slot, (&c, &n)) in next_diff.iter_mut().zip(cur.iter().zip(next)) {
                *slot = c as i32 - n as i32;
            }
            true
        } else {
            false
        };
        for x in 0..width {
            let squared = amplitude_squared(&diff, x, width, kernel);
            let consistent = below
                && amplitude_squared(&next_diff, x, width, kernel) > kernel.floor_squared;
            let weight: i32 = if !consistent || squared <= kernel.floor_squared {
                0
            } else if squared >= kernel.ceiling_squared {
                32767
            } else {
                (((squared - kernel.floor_squared) * 32767 + kernel.span / 2) / kernel.span)
                    as i32
            };
            let current = cur[x] as i32 - CENTER_Q8;
            let previous = prev[x] as i32 - CENTER_Q8;
            let average = (current + previous) >> 1;
            let value = current
                + (((weight as i64) * (average - current) as i64 + 16384) >> 15) as i32;
            out_row[x] = (value + CENTER_Q8).clamp(0, MAX_Q8) as u16;
            cross_row[x] = ((current - value) + CENTER_Q8).clamp(0, MAX_Q8) as u16;
            if weight > 0 {
                combed += 1;
            }
        }
    }
    combed
}

fn plane_energy_16(plane: &[u16], width: usize, height: usize, kernel: &Kernel) -> f64 {
    let mut sum = 0f64;
    let mut diff = vec![0i32; width];
    for y in 1..height {
        let cur = &plane[y * width..(y + 1) * width];
        let prev = &plane[(y - 1) * width..y * width];
        for (slot, (&c, &p)) in diff.iter_mut().zip(cur.iter().zip(prev)) {
            *slot = c as i32 - p as i32;
        }
        for x in 0..width {
            sum += (amplitude_squared(&diff, x, width, kernel) as f64).sqrt();
        }
    }
    sum
}

/// Separate one 16-bit Q8 (`code << 8`) plane in place of 8-bit quantization.
fn separate_16(
    plane: &[u16],
    width: usize,
    height: usize,
    period: usize,
    settings: &Settings,
    out: &mut [u16],
    crosstalk: &mut [u16],
) -> Metrics {
    const CENTER_Q8: u16 = 128 << 8;
    let prepared = kernel(period, settings);
    let pixels = width * (height - 1);
    let (evidence, amp_sum) = evidence_pass_16(plane, width, height, &prepared);
    let before = amp_sum / (256 * prepared.taps) as f64 / pixels as f64;
    let threshold = (settings.dirty_fraction * pixels as f64).ceil() as usize;
    let mut metrics = Metrics {
        backed_off: evidence < threshold,
        before,
        ..Default::default()
    };
    if metrics.backed_off {
        out[..width * height].copy_from_slice(&plane[..width * height]);
        crosstalk[..width * height].fill(CENTER_Q8);
        metrics.after = metrics.before;
        return metrics;
    }

    let bands = worker_bands(settings.workers, height);
    let mut band_results: Vec<usize> = vec![0; bands];
    let kernel_ref: &Kernel = &prepared;
    if bands <= 1 {
        band_results[0] = separate_rows_16(plane, width, 0, height, out, crosstalk, kernel_ref);
    } else {
        thread::scope(|scope| {
            let mut out_rest: &mut [u16] = &mut out[..];
            let mut cross_rest: &mut [u16] = &mut crosstalk[..];
            let mut results_rest = &mut band_results[..];
            let mut first = 0usize;
            for index in 0..bands {
                let last = if index + 1 == bands {
                    height
                } else {
                    height * (index + 1) / bands
                };
                let count = last - first;
                let (out_head, out_tail) = out_rest.split_at_mut(count * width);
                let (cross_head, cross_tail) = cross_rest.split_at_mut(count * width);
                let (result_head, result_tail) = results_rest.split_at_mut(1);
                out_rest = out_tail;
                cross_rest = cross_tail;
                results_rest = result_tail;
                scope.spawn(move || {
                    result_head[0] =
                        separate_rows_16(plane, width, first, last, out_head, cross_head, kernel_ref);
                });
                first = last;
            }
        });
    }
    metrics.combed_pixels = band_results.iter().sum();
    metrics.after =
        plane_energy_16(out, width, height, &prepared) / (256 * prepared.taps) as f64 / pixels as f64;
    metrics
}

/// Separate one 4:2:0 picture directly on 16-bit Q8 (`code << 8`) internal planes
/// without quantizing to 8-bit between TBC stages.
pub fn separate_planar_16(
    luma: &[u16],
    width: usize,
    height: usize,
    cb: &[u16],
    cr: &[u16],
    chroma_width: usize,
    chroma_height: usize,
    settings: &Settings,
) -> Separated16 {
    assert!(
        width >= 8 && height >= 4,
        "tape pictures must be at least 8 by 4"
    );
    assert!(
        chroma_width == (width + 1) / 2 && chroma_height == (height + 1) / 2,
        "the chroma planes must be half-rate 4:2:0"
    );
    let period = settings.subcarrier_period.max(1);
    let chroma_period = (period / 2).max(1);
    let mut luma_out = vec![0u16; width * height];
    let mut luma_crosstalk = vec![0u16; width * height];
    let luma_metrics = separate_16(
        luma,
        width,
        height,
        period,
        settings,
        &mut luma_out,
        &mut luma_crosstalk,
    );
    let mut cb_out = vec![0u16; chroma_width * chroma_height];
    let mut cb_crosstalk = vec![0u16; chroma_width * chroma_height];
    let cb_metrics = separate_16(
        cb,
        chroma_width,
        chroma_height,
        chroma_period,
        settings,
        &mut cb_out,
        &mut cb_crosstalk,
    );
    let mut cr_out = vec![0u16; chroma_width * chroma_height];
    let mut cr_crosstalk = vec![0u16; chroma_width * chroma_height];
    let cr_metrics = separate_16(
        cr,
        chroma_width,
        chroma_height,
        chroma_period,
        settings,
        &mut cr_out,
        &mut cr_crosstalk,
    );
    let chroma_metrics = Metrics {
        combed_pixels: cb_metrics.combed_pixels + cr_metrics.combed_pixels,
        backed_off: cb_metrics.backed_off && cr_metrics.backed_off,
        before: (cb_metrics.before + cr_metrics.before) * 0.5,
        after: (cb_metrics.after + cr_metrics.after) * 0.5,
    };
    Separated16 {
        luma: luma_out,
        cb: cb_out,
        cr: cr_out,
        luma_crosstalk,
        luma_metrics,
        chroma_metrics,
    }
}