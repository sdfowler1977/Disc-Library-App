use super::{check, storage, AtomicBool, Audio, Lag, R};

/// Compare the natural continuation of the previous grain to a candidate.
/// Use the same match for every channel, including channels with opposite
/// polarity. Normalized squared error also distinguishes quiet consonants
/// from a much louder periodic continuation.
fn similarity(
    input: &[f64],
    channels: usize,
    continuation: usize,
    candidate: usize,
    frames: usize,
    stride: usize,
) -> f64 {
    let mut energy = 0.;
    let mut delta = 0.;
    for frame in (0..frames).step_by(stride) {
        let a = (continuation + frame) * channels;
        let b = (candidate + frame) * channels;
        for channel in 0..channels {
            let x = input[a + channel];
            let y = input[b + channel];
            delta += (x - y) * (x - y);
            energy += x * x + y * y;
        }
    }
    if energy == 0. {
        0.
    } else {
        delta / energy
    }
}

fn matching_start(
    audio: Audio<'_>,
    natural: usize,
    target: usize,
    overlap: usize,
    radius: usize,
    cancel: &AtomicBool,
) -> R<usize> {
    let len = audio.samples.len() / audio.channels;
    let first = target.saturating_sub(radius);
    let last = target.saturating_add(radius).min(len - overlap);
    if first >= last || natural > len - overlap {
        return Ok(target);
    }
    let coarse = (audio.rate as usize / 8000).max(1);
    let mut best = target;
    // Refine around the best coarse match at single-sample resolution.
    for step in [coarse, 1] {
        let (left, right) = if step == coarse {
            (first, last)
        } else {
            (
                first.max(best.saturating_sub(coarse)),
                last.min(best.saturating_add(coarse)),
            )
        };
        let mut cost = f64::INFINITY;
        for (i, start) in (left..=right).step_by(step).enumerate() {
            if i % 64 == 0 {
                check(cancel)?;
            }
            let distance = start.abs_diff(target) as f64 / radius as f64;
            let error = similarity(audio.samples, audio.channels, natural, start, overlap, step);
            let score = error + distance * distance / overlap as f64;
            if score < cost {
                best = start;
                cost = score;
            }
        }
        if coarse == 1 {
            break;
        }
    }
    Ok(best)
}

/// Render on the original sample clock. The output is exactly as long as
/// the supplied presentation buffer. Out-of-range time is silence. Only
/// grain starts are remapped, samples within each grain remain at unity rate.
pub fn correct(
    audio: Audio<'_>,
    lag: Lag,
    grain_ms: f64,
    search_ms: f64,
    cancel: &AtomicBool,
) -> R<Vec<f64>> {
    check(cancel)?;
    audio.validate()?;
    if !lag.offset_ms.is_finite() || !lag.drift_ppm.is_finite() || lag.drift_ppm <= -1e6 {
        return Err("Correction needs a finite offset and a forward audio clock".into());
    }
    if !grain_ms.is_finite() || grain_ms <= 0. || !search_ms.is_finite() || search_ms < 0. {
        return Err("Use a positive grain_ms and a non-negative search_ms".into());
    }
    let rate = audio.rate as f64;
    let ch = audio.channels;
    let len = audio.samples.len() / ch;
    let shift = (lag.at(audio.start_ms) * rate / 1000.).round();
    let slope = 1. + lag.drift_ppm * 1e-6;
    let begin = (-shift / slope).ceil().clamp(0., len as f64) as usize;
    let end = ((len as f64 - shift) / slope).ceil().clamp(0., len as f64) as usize;
    if begin >= end {
        return Err("The correction would remove the entire soundtrack".into());
    }
    let mut output = storage(audio.samples.len(), 0.)?;
    if lag.drift_ppm == 0. {
        let from = (begin as f64 + shift) as usize;
        for (src, dst) in audio.samples[from * ch..(from + end - begin) * ch]
            .chunks(16384)
            .zip(output[begin * ch..end * ch].chunks_mut(16384))
        {
            check(cancel)?;
            dst.copy_from_slice(src);
        }
        return Ok(output);
    }
    let hop = ((grain_ms * rate / 2000.).round() as usize).min(len);
    if hop == 0 {
        return Err("The overlap grain must span at least two sample frames".into());
    }
    let radius = ((search_ms * rate / 1000.).round() as usize).min(len);
    let mut previous = None;
    let mut pos = begin;
    while pos < end {
        check(cancel)?;
        let target = ((shift + pos as f64 * slope).round() as usize).min(len - 1);
        let take = hop.saturating_mul(2).min(end - pos);
        let mut src = target;
        let mut overlap = 0;
        if let Some(last) = previous {
            let natural: usize = last + hop;
            overlap = hop
                .min(take)
                .min(len.saturating_sub(natural))
                .min(len - target);
            if overlap > 0 {
                src = matching_start(audio, natural, target, overlap, radius, cancel)?;
            }
        }
        for i in 0..take.min(len - src) {
            // Complementary raised cosines have unity gain across the seam.
            let mix = if i < overlap {
                0.5 - 0.5 * (std::f64::consts::PI * (i as f64 + 0.5) / overlap as f64).cos()
            } else {
                1.
            };
            for channel in 0..ch {
                let slot = &mut output[(pos + i) * ch + channel];
                *slot += mix * (audio.samples[(src + i) * ch + channel] - *slot);
            }
        }
        previous = Some(src);
        pos += hop;
    }
    Ok(output)
}
