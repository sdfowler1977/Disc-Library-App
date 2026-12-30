//! Time-aligned recording signatures. All reductions are analytical only.
//! The original pictures, samples and playback clocks stay in their files.
use crate::spoken_language::dsp;
use std::f64::consts::TAU;

#[derive(Default)]
pub struct Signature {
    pub title: String,
    pub artist: String,
    pub year: Option<u32>,
    pub episode: Option<(u32, u32)>,
    pub duration_ms: u64,
    pub pictures: Vec<Picture>,
    pub sound: Vec<Spectrum>,
}

pub struct Policy {
    pub similarity_percent: f64,
    pub tagged_percent: f64,
    pub tolerance_ms: u64,
}

#[derive(Debug)]
pub struct Comparison {
    pub metadata: bool,
    pub visual_percent: Option<f64>,
    pub audio_percent: Option<f64>,
    pub matches: bool,
}

/// Position of a sample at the centre of each equal interval. Map the same
/// fractions to each file's own clock, including clips shorter than the grid.
pub fn position(index: usize, count: usize, length: u64) -> u64 {
    ((2 * index as u128 + 1) * u128::from(length) / (2 * count as u128)) as u64
}

// A common time base makes spectral bins comparable across sample rates.
// Retain amplitudes, discarding phase and overall gain. A silent window has
// zero norm and cannot contribute positive evidence.
const RATE: u32 = 8000;
const FFT: usize = 1024;
pub struct Spectrum(Vec<f32>);

/// Storage retained for both signatures while clustering the library.
pub fn signature_bytes(count: usize) -> Result<u64, String> {
    let per = std::mem::size_of::<Picture>()
        + std::mem::size_of::<Spectrum>()
        + (FFT / 2 + 1) * std::mem::size_of::<f32>();
    (count as u64)
        .checked_mul(per as u64)
        .ok_or_else(|| "Sample storage exceeds address space".into())
}

pub fn sound(
    pcm: &[f32],
    channels: usize,
    rate: u32,
    count: usize,
    check: impl Fn() -> Result<(), String>,
) -> Result<Vec<Spectrum>, String> {
    if channels == 0 || rate == 0 || pcm.is_empty() || !pcm.len().is_multiple_of(channels) {
        return Err("Incomplete audio samples".into());
    }
    let frames = pcm.len() / channels;
    let window = ((u64::from(rate) * FFT as u64).div_ceil(u64::from(RATE)) as usize).min(frames);
    let mut result = Vec::new();
    result.try_reserve_exact(count).map_err(|e| e.to_string())?;
    for index in 0..count {
        check()?;
        let centre = position(index, count, frames as u64) as usize;
        let first = centre.saturating_sub(window / 2).min(frames - window);
        let range = &pcm[first * channels..(first + window) * channels];
        let mut mono: Vec<_> = range
            .chunks_exact(channels)
            .map(|frame| frame.iter().map(|v| f64::from(*v)).sum::<f64>() / channels as f64)
            .collect();
        if mono.iter().any(|v| !v.is_finite()) {
            return Err("Non-finite audio sample".into());
        }
        // Opposite-polarity stereo must not disappear in the downmix.
        if channels > 1 && mono.iter().all(|v| *v == 0.) {
            for (v, frame) in mono.iter_mut().zip(range.chunks_exact(channels)) {
                *v = f64::from(frame[0]);
            }
        }
        let mut samples = dsp::resample(&mono, rate, RATE);
        let n = samples.len() as f64;
        let mean = samples.iter().sum::<f64>() / n;
        for (i, value) in samples.iter_mut().enumerate() {
            *value = (*value - mean) * (1. - (TAU * i as f64 / n).cos());
        }
        let powers = dsp::power_spectrum(&samples, FFT);
        let norm = powers.iter().sum::<f64>();
        result.push(Spectrum(if norm > 0. {
            powers.iter().map(|p| (p / norm).sqrt() as f32).collect()
        } else {
            vec![]
        }));
    }
    Ok(result)
}

fn audio(a: &[Spectrum], b: &[Spectrum]) -> Option<f64> {
    let mut sum = 0.;
    let mut count = 0;
    for (x, y) in a.iter().zip(b) {
        if x.0.is_empty() && y.0.is_empty() {
            continue;
        }
        sum +=
            x.0.iter()
                .zip(&y.0)
                .map(|(&l, &r)| f64::from(l) * f64::from(r))
                .sum::<f64>();
        count += 1;
    }
    (count > 0).then(|| (sum / f64::from(count)).min(1.) * 100.)
}

// Area averaging keeps fine compression artefacts out of the comparison.
// RGB retains differences between scenes with the same luma.
const GRID: usize = 8;
#[derive(Clone)]
pub struct Picture([f32; GRID * GRID * 3]);

pub fn picture(rgb: &[u8], width: usize, height: usize) -> Result<Picture, String> {
    if width == 0
        || height == 0
        || width.checked_mul(height).and_then(|v| v.checked_mul(3)) != Some(rgb.len())
    {
        return Err("Incomplete video frame".into());
    }
    let mut grid = Picture([0.; GRID * GRID * 3]);
    for row in 0..GRID {
        let y0 = row * height / GRID;
        let y1 = ((row + 1) * height / GRID).max(y0 + 1);
        for col in 0..GRID {
            let x0 = col * width / GRID;
            let x1 = ((col + 1) * width / GRID).max(x0 + 1);
            let mut sum = [0u64; 3];
            for y in y0..y1 {
                for px in rgb[(y * width + x0) * 3..(y * width + x1) * 3].chunks_exact(3) {
                    for i in 0..3 {
                        sum[i] += u64::from(px[i]);
                    }
                }
            }
            for i in 0..3 {
                grid.0[(row * GRID + col) * 3 + i] = sum[i] as f32 / ((x1 - x0) * (y1 - y0)) as f32;
            }
        }
    }
    Ok(grid)
}

/// Normalise squared error by total spatial and temporal variation. A flat
/// colour throughout both files supplies no visual evidence, even for black.
fn visual(a: &[Picture], b: &[Picture]) -> Option<f64> {
    let mut sums = [[0.; 3]; 2];
    let mut squares = 0.;
    let mut error = 0.;
    let mut pixels = 0.;
    for (x, y) in a.iter().zip(b) {
        for (i, (&l, &r)) in x.0.iter().zip(&y.0).enumerate() {
            let (l, r) = (f64::from(l), f64::from(r));
            sums[0][i % 3] += l;
            sums[1][i % 3] += r;
            squares += l * l + r * r;
            error += (l - r).powi(2);
        }
        pixels += (GRID * GRID) as f64;
    }
    if pixels == 0. {
        return None;
    }
    let variation = squares - sums.iter().flatten().map(|s| s * s / pixels).sum::<f64>();
    (variation > 0.).then(|| (1. - error / variation).clamp(0., 1.) * 100.)
}

fn normal(text: &str) -> String {
    text.chars()
        .filter(|c| c.is_alphanumeric())
        .flat_map(char::to_lowercase)
        .collect()
}

impl Signature {
    pub fn compare(&self, other: &Self, policy: &Policy) -> Comparison {
        let title = normal(&self.title);
        let compatible = self.episode.zip(other.episode).is_none_or(|(a, b)| a == b)
            && self.year.zip(other.year).is_none_or(|(a, b)| a == b)
            && (self.artist.is_empty()
                || other.artist.is_empty()
                || normal(&self.artist) == normal(&other.artist));
        let metadata = compatible && !title.is_empty() && title == normal(&other.title);
        let visual_percent = visual(&self.pictures, &other.pictures);
        let audio_percent = audio(&self.sound, &other.sound);
        // Matching sound can corroborate a degraded image. A dub must not
        // penalize a strong picture match, and a shared soundtrack alone
        // cannot link different video sequences.
        let signal = if self.pictures.is_empty() {
            audio_percent
        } else {
            visual_percent
                .filter(|&v| v > 0.)
                .map(|v| audio_percent.map_or(v, |a| v.max((v + a) / 2.)))
        };
        let threshold = if metadata {
            policy.tagged_percent
        } else {
            policy.similarity_percent
        };
        let matches = self.pictures.is_empty() == other.pictures.is_empty()
            && self.duration_ms.abs_diff(other.duration_ms) <= policy.tolerance_ms
            && signal.is_some_and(|score| score > 0. && score >= threshold);
        Comparison {
            metadata,
            visual_percent,
            audio_percent,
            matches,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn policy() -> Policy {
        Policy {
            similarity_percent: 90.,
            tagged_percent: 75.,
            tolerance_ms: 100,
        }
    }

    fn recording(hz: f32, rate: u32, gain: f32) -> Signature {
        let samples = (0..rate)
            .map(|i| gain * (std::f32::consts::TAU * hz * i as f32 / rate as f32).sin())
            .collect::<Vec<_>>();
        Signature {
            title: "Same title".into(),
            duration_ms: 1000,
            sound: sound(&samples, 1, rate, 6, || Ok(())).unwrap(),
            ..Default::default()
        }
    }

    #[test]
    fn sample_rate_gain_and_different_recordings() {
        let a = recording(440., 44100, 0.9);
        let mut b = recording(440., 16000, 0.1);
        b.title = "Unlabelled".into();
        let score = a.compare(&b, &policy());
        assert!(!score.metadata && score.matches && score.audio_percent.unwrap() > 99.);
        assert!(!a.compare(&recording(660., 44100, 0.9), &policy()).matches);
        b.duration_ms += 101;
        assert!(!a.compare(&b, &policy()).matches);
    }

    #[test]
    fn silent_audio_and_flat_pictures_do_not_link_unrelated_files() {
        let mut a = recording(0., 8000, 0.);
        assert_eq!(a.compare(&a, &policy()).audio_percent, None);
        a.pictures.push(picture(&[73; 12], 2, 2).unwrap());
        assert!(!a.compare(&a, &policy()).matches);
    }

    #[test]
    fn audio_can_support_pictures_without_linking_different_scenes_or_excluding_dubs() {
        let mut a = recording(440., 8000, 0.7);
        let mut b = recording(440., 8000, 0.2);
        b.title = "Different release".into();
        for n in [0u8, 100] {
            a.pictures.push(picture(&[n; 12], 2, 2).unwrap());
            b.pictures.push(picture(&[n + 30; 48], 4, 4).unwrap());
        }
        let score = a.compare(&b, &policy());
        assert!(score.visual_percent.unwrap() < policy().similarity_percent);
        assert!(score.matches);
        b.pictures.reverse();
        assert!(!a.compare(&b, &policy()).matches);
        b.pictures = a.pictures.clone();
        b.sound = recording(880., 8000, 0.3).sound;
        assert!(a.compare(&b, &policy()).matches);
    }

    #[test]
    fn metadata_changes_the_threshold_but_cannot_overrule_signal() {
        let mut a = Signature {
            title: "A film".into(),
            ..Default::default()
        };
        let mut b = Signature {
            title: "A.Film".into(),
            ..Default::default()
        };
        for n in [0u8, 100] {
            a.pictures.push(picture(&[n; 12], 2, 2).unwrap());
            b.pictures.push(picture(&[n + 30; 48], 4, 4).unwrap());
        }
        assert!(a.compare(&b, &policy()).matches);
        a.year = Some(1999);
        b.year = Some(2020);
        assert!(!a.compare(&b, &policy()).matches);
        b.pictures.reverse();
        assert_eq!(a.compare(&b, &policy()).visual_percent, Some(0.));
    }
}
