//! Multi-scale optical bloom. The working space is scene-linear RGB in units
//! of diffuse white. Only the boundary with an integer codec quantizes light.
use crate::hdr_color::TransferFunction;
use crate::memory_budget::{host_cpu_cores, reserve_host_memory, HostMemoryLease};

type R<T> = Result<T, String>;
type Light = [f64; 3];
type Cancel<'a> = &'a (dyn Fn() -> bool + Sync);

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Settings {
    pub threshold: f64,
    /// Half-width of the quadratic knee, in the same units as threshold.
    pub softness: f64,
    /// Standard deviation of the widest lobe in pixels.
    pub radius: f64,
    pub intensity: f64,
    /// Multipliers for the scattered light only, as RGB bytes.
    pub tint: [u8; 3],
    pub blend: f64,
    /// Zero uses every logical CPU available to this process.
    pub workers: usize,
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            threshold: 0.7,
            softness: 0.2,
            radius: 12.0,
            intensity: 1.0,
            tint: [255; 3],
            blend: 1.0,
            workers: 0,
        }
    }
}

impl Settings {
    pub fn validate(&self) -> R<()> {
        for (key, value) in [
            ("threshold", self.threshold),
            ("softness", self.softness),
            ("radius", self.radius),
            ("intensity", self.intensity),
            ("blend", self.blend),
        ] {
            if !value.is_finite() || value < 0.0 {
                return Err(format!("Bloom {key} must be finite and nonnegative"));
            }
        }
        if self.blend > 1.0 {
            return Err("Bloom blend must be between 0 and 1".into());
        }
        Ok(())
    }

    pub fn worker_count(&self) -> usize {
        if self.workers == 0 {
            host_cpu_cores()
        } else {
            self.workers
        }
    }

    // Scale all channels together to retain the hue of saturated highlights.
    // At the ends of the knee the value and slope meet the hard cut exactly.
    fn highlight(&self, rgb: Light, alpha: u16) -> Light {
        let peak = rgb[0].max(rgb[1]).max(rgb[2]);
        if peak <= 0.0 || alpha == 0 {
            return [0.0; 3];
        }
        let delta = peak - self.threshold;
        let knee = self.softness;
        let excess = if delta <= -knee {
            0.0
        } else if delta >= knee {
            delta
        } else {
            let t = 0.5 * (1.0 + delta / knee);
            knee * t * t
        };
        let fraction = (excess / peak).min(1.0) * (f64::from(alpha) / 65535.0);
        rgb.map(|v| v.max(0.0) * fraction)
    }
}

/// Linear input may exceed 1. Coded signals use their transfer characteristic
/// and are normalized to the full range of the storage type.
#[derive(Clone, Copy, Debug)]
pub enum Signal {
    Linear,
    Coded(u16),
}

impl Signal {
    fn decode(self, v: f64) -> f64 {
        match self {
            Self::Linear | Self::Coded(8) => v,
            // PQ peak is 10,000 nits. HLG reference white is 75% signal.
            Self::Coded(16) => {
                TransferFunction::PerceptualQuantiser.to_linear(v) * (10000.0 / 203.0)
            }
            Self::Coded(18) => {
                TransferFunction::HybridLogarithmic.to_linear(v)
                    / TransferFunction::HybridLogarithmic.to_linear(0.75)
            }
            Self::Coded(1 | 6 | 14 | 15) => TransferFunction::HighDefinition.to_linear(v),
            Self::Coded(4) => v.powf(2.2),
            Self::Coded(5) => v.powf(2.8),
            _ if v <= 0.04045 => v / 12.92,
            _ => ((v + 0.055) / 1.055).powf(2.4),
        }
    }

    fn encode(self, light: f64) -> f64 {
        match self {
            Self::Linear | Self::Coded(8) => light,
            Self::Coded(16) => {
                TransferFunction::PerceptualQuantiser.from_linear(light * (203.0 / 10000.0))
            }
            Self::Coded(18) => TransferFunction::HybridLogarithmic
                .from_linear(light * TransferFunction::HybridLogarithmic.to_linear(0.75)),
            Self::Coded(1 | 6 | 14 | 15) => TransferFunction::HighDefinition.from_linear(light),
            Self::Coded(4) => light.powf(1.0 / 2.2),
            Self::Coded(5) => light.powf(1.0 / 2.8),
            _ if light <= 0.0031308 => 12.92 * light,
            _ => 1.055 * light.powf(1.0 / 2.4) - 0.055,
        }
    }
}

pub struct Frame {
    pub pixels: Vec<Light>,
    pub highlights: usize,
    pub changed: usize,
    pub workers: usize,
    _lease: HostMemoryLease,
}

fn check(cancel: Cancel<'_>) -> R<()> {
    if cancel() {
        Err("Bloom cancelled".into())
    } else {
        Ok(())
    }
}

fn buffer<T: Default + Clone>(len: usize) -> R<Vec<T>> {
    let mut out = Vec::new();
    out.try_reserve_exact(len)
        .map_err(|e| format!("Bloom buffer: {e}"))?;
    out.resize(len, T::default());
    Ok(out)
}

/// Split over independent units (pixels or whole scanlines). The last short
/// batch uses only occupied slots. The caller also processes its own band.
fn bands(
    pixels: &mut [Light],
    unit: usize,
    workers: usize,
    cancel: Cancel<'_>,
    body: impl Fn(usize, &mut [Light]) -> R<usize> + Sync,
) -> R<usize> {
    check(cancel)?;
    let units = pixels.len() / unit;
    let base = units / workers;
    let extra = units % workers;
    let run = |start, band: &mut [Light]| {
        check(cancel)?;
        body(start, band)
    };
    std::thread::scope(|scope| {
        let mut rest = pixels;
        let mut first = 0;
        let mut handles = Vec::new();
        let mut total = 0;
        for slot in 0..workers {
            let count = base + usize::from(slot < extra);
            let (band, tail) = rest.split_at_mut(count * unit);
            if tail.is_empty() {
                total += run(first, band)?;
                break;
            }
            let start = first;
            let work = &run;
            handles.push(
                std::thread::Builder::new()
                    .spawn_scoped(scope, move || work(start, band))
                    .map_err(|e| format!("Cannot start bloom worker: {e}"))?,
            );
            first += count;
            rest = tail;
        }
        for handle in handles {
            total += handle.join().map_err(|_| "Bloom worker failed")??;
        }
        Ok(total)
    })
}

// Solve (I - lambda * Laplacian) u = input along each line. Folding the
// missing neighbour onto the edge keeps both constant fields and total light
// invariant. Eliminate the previous pixel as a weighted mean so even radii
// much wider than the image stay stable, with work independent of radius.
fn diffusion_coefficients(coeff: &mut [[f64; 2]], lambda: f64) {
    let mut weight = 0.0;
    for c in coeff {
        let m = 1.0 + weight;
        let next = if lambda == 0.0 {
            0.0
        } else {
            1.0 / (1.0 + m / lambda)
        };
        *c = [1.0 / m, next];
        weight = m * next;
    }
}

fn diffuse(line: &mut [Light], coeff: &[[f64; 2]]) {
    let mut previous = line[0];
    for (sample, &[own, _]) in line.iter_mut().zip(coeff).skip(1) {
        for c in 0..3 {
            sample[c] = own * sample[c] + (1.0 - own) * previous[c];
        }
        previous = *sample;
    }
    for (sample, &[_, next]) in line.iter_mut().zip(coeff).rev().skip(1) {
        for c in 0..3 {
            sample[c] = (1.0 - next) * sample[c] + next * previous[c];
        }
        previous = *sample;
    }
}

fn axis(
    src: &[Light],
    dst: &mut [Light],
    coeff: &[[f64; 2]],
    workers: usize,
    cancel: Cancel<'_>,
) -> R<()> {
    let length = coeff.len();
    let stride = src.len() / length;
    bands(dst, length, workers, cancel, |start, band| {
        for (offset, line) in band.chunks_exact_mut(length).enumerate() {
            check(cancel)?;
            for (i, pixel) in line.iter_mut().enumerate() {
                *pixel = src[i * stride + start + offset];
            }
            // Two steps suppress the axial spikes of a single exponential.
            diffuse(line, coeff);
            diffuse(line, coeff);
        }
        Ok(0)
    })?;
    Ok(())
}

/// Read straight RGB and an unchanged 16-bit coverage plane. The returned
/// colours use the input transfer. Fully transparent pixels neither emit light
/// nor have their hidden colour replaced. Cancellation discards the working set.
pub fn render(
    width: usize,
    height: usize,
    signal: Signal,
    settings: &Settings,
    source: impl Fn(usize) -> (Light, u16) + Sync,
    cancel: Cancel<'_>,
) -> R<Frame> {
    settings.validate()?;
    check(cancel)?;
    let count = width
        .checked_mul(height)
        .filter(|n| *n != 0)
        .ok_or("Invalid bloom geometry")?;
    let bytes = count
        .checked_mul(std::mem::size_of::<Light>())
        .ok_or("Bloom frame size overflow")?;
    let workers = settings.worker_count();
    let lease = reserve_host_memory(bytes as u64, 0)?;
    let mut sum = buffer::<Light>(count)?;
    let working = bytes
        .checked_mul(2)
        .and_then(|n| {
            n.checked_add(
                width
                    .max(height)
                    .checked_mul(std::mem::size_of::<[f64; 2]>())?,
            )
        })
        .ok_or("Bloom workspace size overflow")?;
    let _scratch = reserve_host_memory(working as u64, 0)?;
    let mut light = buffer::<Light>(count)?;
    let highlights = bands(&mut light, 1, workers, cancel, |start, band| {
        let mut lit = 0;
        for (j, p) in band.iter_mut().enumerate() {
            if j % width == 0 {
                check(cancel)?;
            }
            let (rgb, alpha) = source(start + j);
            if !rgb.iter().all(|v| v.is_finite()) {
                return Err("Non-finite bloom input".into());
            }
            *p = settings.highlight(rgb.map(|v| signal.decode(v)), alpha);
            lit += usize::from(*p != [0.0; 3]);
        }
        Ok(lit)
    })?;

    let gain = settings.intensity * settings.blend;
    if highlights != 0 && gain != 0.0 {
        let mut tmp = buffer::<Light>(count)?;
        let mut coeff = buffer::<[f64; 2]>(width.max(height))?;
        // Variances add. Each of two diffusion steps adds 2*lambda per
        // axis, so the three cumulative standard deviations are r/4, r/2, r.
        let variance = settings.radius * settings.radius;
        for increment in [1.0, 3.0, 12.0] {
            let lambda = variance * (increment / 64.0);
            diffusion_coefficients(&mut coeff, lambda);
            axis(&light, &mut tmp, &coeff[..height], workers, cancel)?;
            axis(&tmp, &mut light, &coeff[..width], workers, cancel)?;
            bands(&mut sum, 1, workers, cancel, |start, band| {
                for (dst, src) in band.iter_mut().zip(&light[start..]) {
                    for c in 0..3 {
                        dst[c] += src[c] / 3.0;
                    }
                }
                Ok(0)
            })?;
        }
    }
    let tint = settings.tint.map(|v| f64::from(v) / 255.0);
    let changed = bands(&mut sum, 1, workers, cancel, |start, band| {
        let mut changed = 0;
        for (j, p) in band.iter_mut().enumerate() {
            if j % width == 0 {
                check(cancel)?;
            }
            let (rgb, alpha) = source(start + j);
            for c in 0..3 {
                let add = p[c] * tint[c] * gain;
                p[c] = if alpha == 0 || add == 0.0 {
                    rgb[c]
                } else {
                    signal.encode(signal.decode(rgb[c]) + add).max(rgb[c])
                };
                if !p[c].is_finite() {
                    return Err("Bloom light exceeds floating point range".into());
                }
            }
            changed += usize::from(*p != rgb);
        }
        Ok(changed)
    })?;
    check(cancel)?;
    Ok(Frame {
        pixels: sum,
        highlights,
        changed,
        workers,
        _lease: lease,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn spot(settings: &Settings, x: usize, y: usize) -> Frame {
        render(
            31,
            27,
            Signal::Linear,
            settings,
            |i| {
                (
                    if i == y * 31 + x {
                        [4.0, 2.0, 1.0]
                    } else {
                        [0.0; 3]
                    },
                    65535,
                )
            },
            &|| false,
        )
        .unwrap()
    }

    #[test]
    fn knee_meets_both_slopes_and_preserves_highlight_hue() {
        let mut s = Settings {
            threshold: 1.0,
            softness: 0.5,
            ..Settings::default()
        };
        assert_eq!(s.highlight([0.5; 3], 65535), [0.0; 3]);
        assert_eq!(
            s.highlight([1.0, 0.5, 0.25], 65535),
            [0.125, 0.0625, 0.03125]
        );
        assert_eq!(s.highlight([1.5; 3], 65535), [0.5; 3]);
        assert!(s.highlight([0.75; 3], 65535)[0] > 0.0);
        s.softness = 0.0;
        assert_eq!(s.highlight([1.0; 3], 65535), [0.0; 3]);
        assert_eq!(s.highlight([4.0; 3], 65535), [3.0; 3]);
    }

    #[test]
    fn three_scales_conserve_light_at_the_edges_and_widen_continuously() {
        let mut s = Settings {
            threshold: 1.0,
            radius: 2.0,
            workers: 1,
            ..Settings::default()
        };
        let i = 13 * 31 + 15;
        let narrow = spot(&s, 15, 13);
        let near = narrow.pixels[i + 1][0];
        assert!(near > narrow.pixels[i + 2][0] && narrow.pixels[i + 2][0] > 0.0);
        assert!((near - narrow.pixels[i + 31][0]).abs() < 1e-7);
        assert!(narrow.pixels[i][0] > 4.0);
        // Mean variance of the three lobes along X is (r²/16+r²/4+r²)/3.
        let moment: f64 = narrow
            .pixels
            .iter()
            .enumerate()
            .map(|(j, p)| (j as f64 % 31.0 - 15.0).powi(2) * p[0] / 3.0)
            .sum();
        assert!((moment - 1.75).abs() < 0.001, "{moment}");
        s.radius = 6.5;
        let wide = spot(&s, 15, 13);
        assert!(wide.pixels[i + 8][0] > narrow.pixels[i + 8][0]);
        for radius in [0.0, 0.25, 15.0, 1e200] {
            s.radius = radius;
            let corner = spot(&s, 0, 0);
            let energy: f64 = corner.pixels.iter().map(|p| p[0]).sum();
            assert!((energy - 7.0).abs() < 1e-10, "{energy}");
        }
    }

    #[test]
    fn alpha_masks_emission_and_hidden_colour_is_untouched() {
        let settings = Settings {
            threshold: 0.0,
            softness: 0.0,
            workers: 2,
            ..Settings::default()
        };
        let one = |alpha| {
            render(
                3,
                1,
                Signal::Linear,
                &settings,
                |i| match i {
                    0 => ([100.0; 3], 0),
                    1 => ([3.0; 3], alpha),
                    _ => ([0.0; 3], 65535),
                },
                &|| false,
            )
            .unwrap()
            .pixels
        };
        assert_eq!(one(0)[2], [0.0; 3]);
        assert_eq!(one(65535)[0], [100.0; 3]);
        assert!((one(21845)[2][0] * 3.0 - one(65535)[2][0]).abs() < 1e-12);
    }

    #[test]
    fn additive_tint_blend_and_hdr_signals_retain_headroom() {
        let s = Settings {
            threshold: 1.0,
            softness: 0.0,
            intensity: 2.0,
            radius: 0.0,
            tint: [255, 0, 0],
            blend: 0.25,
            workers: 1,
        };
        for signal in [Signal::Linear, Signal::Coded(16), Signal::Coded(18)] {
            let rgb = [signal.encode(2.0), 0.50001, 0.375];
            let out = render(1, 1, signal, &s, |_| (rgb, 65535), &|| false).unwrap();
            let p = out.pixels[0];
            assert!((signal.decode(p[0]) - 2.5).abs() < 1e-8, "{p:?}");
            assert_eq!(&p[1..], &rgb[1..]);
            for disabled in [
                Settings { blend: 0.0, ..s },
                Settings {
                    intensity: 0.0,
                    ..s
                },
            ] {
                assert_eq!(
                    render(1, 1, signal, &disabled, |_| (rgb, 65535), &|| false)
                        .unwrap()
                        .pixels,
                    [rgb]
                );
            }
        }
    }

    #[test]
    fn workers_are_deterministic_and_explicit_counts_override_topology() {
        let mut s = Settings::default();
        assert_eq!(s.worker_count(), host_cpu_cores());
        s.workers = 1;
        let single = spot(&s, 5, 6);
        s.workers = 7;
        let multi = spot(&s, 5, 6);
        assert_eq!(single.pixels, multi.pixels);
        assert_eq!(multi.workers, 7);
        s.workers = host_cpu_cores() + 3;
        assert_eq!(s.worker_count(), host_cpu_cores() + 3);
    }

    #[test]
    fn mid_frame_cancellation_aborts_before_returning_pixels() {
        use std::sync::atomic::{AtomicUsize, Ordering};
        let calls = AtomicUsize::new(0);
        let result = render(
            64,
            64,
            Signal::Linear,
            &Settings {
                workers: 3,
                ..Settings::default()
            },
            |_| ([1.0; 3], 65535),
            &|| calls.fetch_add(1, Ordering::Relaxed) > 80,
        );
        assert!(result.err().unwrap().contains("cancelled"));
    }
}
