use super::{check, storage, AtomicBool, Audio, Lag, SegmentPlan, R};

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
    // Coarse WSOLA pre-search decimated to ITU-T G.711 narrowband speech rate (8000 Hz),
    // with minimum step of 1 sample to prevent zero-stride iteration.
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

/// Render piecewise timing corrections for clips with abrupt timing jumps.
/// Samples outside the supplied segments retain their original timing.
/// Each segment's `lag` is anchored at `segment.start_ms` and reads from the
/// full original soundtrack so shifts across internal boundaries pull real
/// source samples instead of injecting artificial silence. Internal segment
/// boundaries are crossfaded over `fade_ms` milliseconds, never longer than
/// the waveform `search_ms` radius or the non-overlapping segment geometry
/// (`fade_in + fade_out <= seg_len`, i.e. `seg_len / 2` when both edges fade).
pub fn correct_segments(
    audio: Audio<'_>,
    segments: &[SegmentPlan],
    grain_ms: f64,
    search_ms: f64,
    fade_ms: f64,
    cancel: &AtomicBool,
) -> R<Vec<f64>> {
    check(cancel)?;
    audio.validate()?;
    if segments.is_empty() {
        return Err("Provide at least one timing segment".into());
    }
    if !grain_ms.is_finite() || grain_ms <= 0. || !search_ms.is_finite() || search_ms < 0. {
        return Err("Use a positive grain_ms and a non-negative search_ms".into());
    }
    if !fade_ms.is_finite() || fade_ms < 0. {
        return Err("Use a finite non-negative fade_ms".into());
    }
    let mut prev_end: Option<f64> = None;
    for seg in segments {
        if !seg.start_ms.is_finite()
            || !seg.end_ms.is_finite()
            || seg.start_ms < 0.0
            || seg.end_ms <= seg.start_ms
        {
            return Err("Each timing segment needs 0 <= start_ms < end_ms".into());
        }
        if let Some(prev) = prev_end {
            if seg.start_ms < prev {
                return Err("Timing segments must be ordered and non-overlapping".into());
            }
        }
        if !seg.lag.offset_ms.is_finite()
            || !seg.lag.drift_ppm.is_finite()
            || seg.lag.drift_ppm <= -1e6
        {
            return Err("Correction needs a finite offset and a forward audio clock".into());
        }
        prev_end = Some(seg.end_ms);
    }

    let rate = audio.rate as f64;
    let ch = audio.channels;
    let len = audio.samples.len() / ch;
    let hop = ((grain_ms * rate / 2000.).round() as usize).min(len);
    let radius = ((search_ms * rate / 1000.).round() as usize).min(len);
    let max_fade = (search_ms.min(fade_ms) * rate / 1000.).round() as usize;

    let mut output = storage(audio.samples.len(), 0.)?;
    for (src, dst) in audio.samples.chunks(16384).zip(output.chunks_mut(16384)) {
        check(cancel)?;
        dst.copy_from_slice(src);
    }

    let mut rendered_any = false;
    for (seg_idx, seg) in segments.iter().enumerate() {
        check(cancel)?;
        let out_begin = ((seg.start_ms - audio.start_ms) * rate / 1000.)
            .round()
            .clamp(0., len as f64) as usize;
        let out_end = ((seg.end_ms - audio.start_ms) * rate / 1000.)
            .round()
            .clamp(0., len as f64) as usize;
        if out_begin >= out_end {
            continue;
        }
        let seg_len = out_end - out_begin;
        let seg_start_frame = (seg.start_ms - audio.start_ms) * rate / 1000.;
        let slope = 1. + seg.lag.drift_ppm * 1e-6;
        let shift = seg.lag.offset_ms * rate / 1000. - seg_start_frame * (seg.lag.drift_ppm * 1e-6);
        let valid_begin = ((-shift / slope).ceil().clamp(0., len as f64) as usize).max(out_begin);
        let valid_end = (((len as f64 - shift) / slope).ceil().clamp(0., len as f64) as usize).min(out_end);
        let mut seg_buf = storage(seg_len * ch, 0.)?;
        if valid_begin < valid_end {
            rendered_any = true;
            if seg.lag.drift_ppm == 0. {
                let frame_shift = (seg.lag.offset_ms * rate / 1000.).round() as isize;
                let src_begin = (valid_begin as isize + frame_shift).clamp(0, len as isize) as usize;
                let copy_frames = (valid_end - valid_begin).min(len.saturating_sub(src_begin));
                let dst_begin = valid_begin - out_begin;
                for (src, dst) in audio.samples[src_begin * ch..(src_begin + copy_frames) * ch]
                    .chunks(16384)
                    .zip(seg_buf[dst_begin * ch..(dst_begin + copy_frames) * ch].chunks_mut(16384))
                {
                    check(cancel)?;
                    dst.copy_from_slice(src);
                }
            } else {
                if hop == 0 {
                    return Err("The overlap grain must span at least two sample frames".into());
                }
                let mut previous = None;
                let mut pos = valid_begin;
                while pos < valid_end {
                    check(cancel)?;
                    let target = ((shift + pos as f64 * slope).round() as usize).min(len - 1);
                    let take = hop.saturating_mul(2).min(valid_end - pos);
                    let mut src = target;
                    let mut overlap = 0;
                    if let Some(last) = previous {
                        let natural = last + hop;
                        overlap = hop
                            .min(take)
                            .min(len.saturating_sub(natural))
                            .min(len - target);
                        if overlap > 0 {
                            src = matching_start(audio, natural, target, overlap, radius, cancel)?;
                        }
                    }
                    let local_pos = pos - out_begin;
                    for i in 0..take.min(len - src) {
                        let mix = if i < overlap {
                            0.5 - 0.5
                                * (std::f64::consts::PI * (i as f64 + 0.5) / overlap as f64).cos()
                        } else {
                            1.
                        };
                        for channel in 0..ch {
                            let slot = &mut seg_buf[(local_pos + i) * ch + channel];
                            *slot += mix * (audio.samples[(src + i) * ch + channel] - *slot);
                        }
                    }
                    previous = Some(src);
                    pos += hop;
                }
            }
        }

        // Blend internal boundaries with a raised-cosine fade to prevent clicks
        // when timing jumps abruptly across a seam. Geometric non-overlap bound:
        // fade_in + fade_out <= seg_len (seg_len / 2 per side when both edges fade,
        // or seg_len when only one edge fades).
        let has_fade_in = out_begin > 0;
        let next_starts_here = segments.get(seg_idx + 1).is_some_and(|next| {
            let next_begin = ((next.start_ms - audio.start_ms) * rate / 1000.)
                .round()
                .clamp(0., len as f64) as usize;
            next_begin == out_end
        });
        let has_fade_out = out_end < len && !next_starts_here;
        let seg_fade_limit = if has_fade_in && has_fade_out {
            seg_len / 2
        } else {
            seg_len
        };
        let fade_in = if has_fade_in {
            max_fade.min(seg_fade_limit)
        } else {
            0
        };
        let fade_out = if has_fade_out {
            max_fade.min(seg_fade_limit)
        } else {
            0
        };

        for i in 0..fade_in {
            let mix = 0.5 - 0.5 * (std::f64::consts::PI * (i as f64 + 0.5) / fade_in as f64).cos();
            let dst_base = (out_begin + i) * ch;
            let src_base = i * ch;
            for channel in 0..ch {
                output[dst_base + channel] +=
                    mix * (seg_buf[src_base + channel] - output[dst_base + channel]);
            }
        }
        let body_start = fade_in;
        let body_end = seg_len.saturating_sub(fade_out);
        if body_end > body_start {
            output[(out_begin + body_start) * ch..(out_begin + body_end) * ch]
                .copy_from_slice(&seg_buf[body_start * ch..body_end * ch]);
        }
        for i in 0..fade_out {
            let local = body_end + i;
            let mix = 0.5 + 0.5 * (std::f64::consts::PI * (i as f64 + 0.5) / fade_out as f64).cos();
            let dst_base = (out_begin + local) * ch;
            let src_base = local * ch;
            for channel in 0..ch {
                output[dst_base + channel] +=
                    mix * (seg_buf[src_base + channel] - output[dst_base + channel]);
            }
        }
    }

    if !rendered_any {
        return Err("The correction would remove the entire soundtrack".into());
    }
    Ok(output)
}
