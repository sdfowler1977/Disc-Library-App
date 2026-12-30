use super::{
    acoustics::COEFFS, check, dsp, is_voiced, Config, ExecutionMeasure, Frame, Range, Stop, Turn,
    HOP_MS,
};
use crate::memory_budget::BudgetLease;

// Pitch quartiles in semitones, plus the mean and spread of the cepstrum.
// Scale coordinates in comparable units of within-speaker variability.
const D: usize = 3 + 2 * COEFFS;
type Profile = [f64; D];
const PITCH_SCALE: f64 = 12.12435565298214;

struct Observation {
    span: Range<usize>,
    profile: Profile,
    weight: f64,
}

fn profile(frames: &[Frame], floor: f64, config: &Config) -> Option<(Profile, f64)> {
    let mut pitch = Vec::new();
    let mut x = [0.0; D];
    for f in frames
        .iter()
        .filter(|f| f.level >= floor && is_voiced(f, config))
    {
        pitch.push(f.pitch);
        for (i, &c) in f.cepstrum.iter().enumerate() {
            x[3 + i] += c;
            x[3 + COEFFS + i] += c * c;
        }
    }
    if pitch.is_empty() {
        return None;
    }
    let n = pitch.len() as f64;
    for (i, p) in [0.25, 0.50, 0.75].into_iter().enumerate() {
        x[i] = dsp::percentile(&pitch, p) / PITCH_SCALE;
    }
    for i in 0..COEFFS {
        let mean = x[3 + i] / n;
        let sigma = (x[3 + COEFFS + i] / n - mean * mean).max(0.0).sqrt();
        // The lowest-order coefficients include the recording's spectral
        // tilt and vary more strongly than the vocal-tract envelope.
        x[3 + i] = mean / if i < 2 { 10.0 } else { 6.0 };
        x[3 + COEFFS + i] = sigma / 9.0;
    }
    Some((x, n))
}

fn observations(
    frames: &[Frame],
    spans: &[Range<usize>],
    floor: f64,
    config: &Config,
    stop: Stop<'_>,
) -> Result<(Vec<Observation>, BudgetLease), String> {
    let window = config.window_ms.div_ceil(HOP_MS);
    let step = window.div_ceil(4);
    let cells = |len: usize| if len <= window { 1 } else { len.div_ceil(step) };
    let count: usize = spans.iter().map(|s| cells(s.len())).sum();
    let per_window = size_of::<Observation>() + size_of::<Turn>() + 6 * size_of::<usize>();
    let lease = BudgetLease::reserve(
        "speaker_windows",
        (count as u64).saturating_mul(per_window as u64),
        false,
    )?;
    let mut out = Vec::new();
    out.try_reserve_exact(count)
        .map_err(|_| "Insufficient space for speech windows")?;
    for span in spans {
        check(stop)?;
        let Some(whole) = profile(&frames[span.clone()], floor, config) else {
            continue;
        };
        let count = cells(span.len());
        let boundary =
            |i: usize| span.start + (i as u128 * span.len() as u128 / count as u128) as usize;
        for i in 0..count {
            check(stop)?;
            let cell = boundary(i)..boundary(i + 1);
            let center = cell.start + cell.len() / 2;
            let left = center.saturating_sub(window / 2).max(span.start);
            let right = (center + window.div_ceil(2)).min(span.end);
            let (x, n) = if count == 1 {
                whole
            } else {
                profile(&frames[left..right], floor, config).unwrap_or(whole)
            };
            out.push(Observation {
                span: cell,
                profile: x,
                weight: (n / (window as f64 * 0.30)).min(1.0).sqrt(),
            });
        }
    }
    Ok((out, lease))
}

fn distance(x: &Profile, y: &Profile, allow_vector: bool, execution: &mut ExecutionMeasure) -> f64 {
    let (distance, backend) = disc_os_ffi::simd_kernels::squared_distance_f64(x, y, allow_vector);
    execution.distance_kernels += 1;
    execution.vector_backend = backend.to_owned();
    if backend == "cpu_scalar" {
        execution.scalar_kernels += 1;
    } else {
        execution.vector_kernels += 1;
    }
    distance
}

/// Farthest-first initialization. Each new prototype must explain a window
/// poorly represented by *all* existing voices. No pairwise matrix is needed.
fn seeds(
    obs: &[Observation],
    config: &Config,
    allow_vector: bool,
    execution: &mut ExecutionMeasure,
    stop: Stop<'_>,
) -> Result<Vec<usize>, String> {
    if config.speaker_count > obs.len() {
        return Err("speaker_count exceeds the available speech windows".into());
    }
    let Some(first) = obs
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.weight.total_cmp(&b.1.weight))
    else {
        return Ok(Vec::new());
    };
    let mut seeds = vec![first.0];
    let mut nearest = vec![f64::INFINITY; obs.len()];
    while seeds.len() != config.speaker_count {
        check(stop)?;
        let center = &obs[*seeds.last().unwrap()].profile;
        let mut candidate = (0, 0.);
        for (i, item) in obs.iter().enumerate() {
            nearest[i] = nearest[i].min(distance(center, &item.profile, allow_vector, execution));
            let score = nearest[i] * item.weight.powi(2);
            if score > candidate.1 {
                candidate = (i, score);
            }
        }
        if config.speaker_count == 0 && candidate.1.sqrt() <= config.cluster_threshold {
            break;
        }
        if candidate.1 <= f64::EPSILON {
            return Err("Not enough distinct speech for speaker_count".into());
        }
        seeds.push(candidate.0);
    }
    Ok(seeds)
}

/// Viterbi decoding with a shared transition penalty. Only the best
/// predecessor can improve on staying, so each step costs O(speakers).
fn path(
    obs: &[Observation],
    centers: &[Profile],
    anchors: &[Option<usize>],
    penalty: f64,
    allow_vector: bool,
    execution: &mut ExecutionMeasure,
    stop: Stop<'_>,
) -> Result<(Vec<usize>, f64), String> {
    let mut costs = vec![0.0; centers.len()];
    let mut back = Vec::new();
    back.try_reserve_exact(
        obs.len()
            .checked_mul(centers.len())
            .ok_or("Speaker timeline overflow")?,
    )
    .map_err(|_| "Insufficient memory for speaker timeline")?;
    let best = |costs: &[f64]| {
        costs
            .iter()
            .enumerate()
            .min_by(|a, b| a.1.total_cmp(b.1))
            .unwrap()
            .0
    };
    for (i, item) in obs.iter().enumerate() {
        check(stop)?;
        let prev = best(&costs);
        let switch = costs[prev]
            + if i > 0 && obs[i - 1].span.end == item.span.start {
                penalty
            } else {
                0.
            };
        for (k, center) in centers.iter().enumerate() {
            let stay = costs[k];
            back.push(if stay <= switch { k } else { prev });
            costs[k] = if anchors[i].is_some_and(|seed| seed != k) {
                f64::INFINITY
            } else {
                stay.min(switch)
                    + distance(&item.profile, center, allow_vector, execution) * item.weight
            };
        }
    }
    let mut k = best(&costs);
    let cost = costs[k];
    if !cost.is_finite() {
        return Err("Speaker transition cost exceeds the numeric range".into());
    }
    let mut labels = vec![0; obs.len()];
    for i in (0..obs.len()).rev() {
        labels[i] = k;
        k = back[i * centers.len() + k];
    }
    Ok((labels, cost))
}

/// Attribute a sustained secondary pitch to a roster member other than the
/// dominant assignment. Cepstral features are mixed during overlap, so the
/// secondary source is matched by its robust pitch range only.
fn secondary_speaker(
    frames: &[Frame],
    span: Range<usize>,
    primary: usize,
    centers: &[Profile],
    floor: f64,
    config: &Config,
    stop: Stop<'_>,
) -> Result<Option<usize>, String> {
    if centers.len() < 2 {
        return Ok(None);
    }
    let voice_floor = 0.65 - 0.45 * config.sensitivity;
    let mut voiced = 0usize;
    let mut votes = Vec::new();
    votes
        .try_reserve_exact(centers.len())
        .map_err(|_| "Insufficient memory for overlap attribution")?;
    votes.resize(centers.len(), 0usize);
    let mut strength = Vec::new();
    strength
        .try_reserve_exact(centers.len())
        .map_err(|_| "Insufficient memory for overlap attribution")?;
    strength.resize(centers.len(), 0.0);
    for frame in &frames[span] {
        check(stop)?;
        if frame.level < floor || frame.periodicity < voice_floor {
            continue;
        }
        voiced += 1;
        if frame.secondary_periodicity < voice_floor || !frame.secondary_pitch.is_finite() {
            continue;
        }
        let mut best = None;
        for (speaker, center) in centers.iter().enumerate() {
            if speaker == primary {
                continue;
            }
            let median = center[1] * PITCH_SCALE;
            let spread = (center[2] - center[0]).max(0.0) * PITCH_SCALE;
            let tolerance = (3.0 + spread * 0.75).clamp(4.0, 8.0);
            let delta = (frame.secondary_pitch - median).abs();
            if delta <= tolerance
                && best.is_none_or(|(_, previous_delta): (usize, f64)| delta < previous_delta)
            {
                best = Some((speaker, delta));
            }
        }
        if let Some((speaker, delta)) = best {
            votes[speaker] += 1;
            strength[speaker] += frame.secondary_periodicity * (1.0 - delta / 16.0);
        }
    }
    let minimum_votes = 2usize.max(voiced.div_ceil(3));
    Ok(votes
        .iter()
        .enumerate()
        .filter(|(_, count)| **count >= minimum_votes)
        .max_by(|(a, _), (b, _)| {
            strength[*a]
                .total_cmp(&strength[*b])
                .then_with(|| votes[*a].cmp(&votes[*b]))
        })
        .map(|(speaker, _)| speaker))
}

pub(super) fn turns(
    frames: &[Frame],
    spans: &[Range<usize>],
    floor: f64,
    config: &Config,
    allow_vector: bool,
    execution: &mut ExecutionMeasure,
    stop: Stop<'_>,
) -> Result<Vec<Turn>, String> {
    let (obs, _windows) = observations(frames, spans, floor, config, stop)?;
    let seeds = seeds(&obs, config, allow_vector, execution, stop)?;
    if seeds.is_empty() {
        return Ok(Vec::new());
    }
    let per_voice = obs
        .len()
        .saturating_mul(size_of::<usize>())
        .saturating_add(2 * size_of::<Profile>() + 3 * size_of::<f64>());
    let _timeline = BudgetLease::reserve(
        "speaker_timeline",
        (seeds.len() as u64).saturating_mul(per_voice as u64),
        false,
    )?;
    let mut centers: Vec<_> = seeds.iter().map(|&i| obs[i].profile).collect();
    let mut anchors = vec![None; obs.len()];
    if config.speaker_count != 0 {
        for (k, &i) in seeds.iter().enumerate() {
            anchors[i] = Some(k);
        }
    }
    let mut labels = Vec::new();
    let mut previous = f64::INFINITY;
    loop {
        let (next, cost) = path(
            &obs,
            &centers,
            &anchors,
            config.switch_penalty,
            allow_vector,
            execution,
            stop,
        )?;
        if next == labels || cost >= previous {
            if config.speaker_count != 0 {
                break;
            }
            // Merge only after pooling the evidence for a voice. A single
            // emphatic vowel should not give a returning speaker a new ID.
            let mut weights = vec![0.0; centers.len()];
            for (w, &k) in obs.iter().zip(&labels) {
                weights[k] += w.weight;
            }
            let mut pair = None;
            let mut closest = config.cluster_threshold;
            for i in 0..centers.len() {
                check(stop)?;
                for j in i + 1..centers.len() {
                    let d = distance(&centers[i], &centers[j], allow_vector, execution).sqrt();
                    if d < closest && weights[i] > 0.0 && weights[j] > 0.0 {
                        pair = Some((i, j));
                        closest = d;
                    }
                }
            }
            let Some((i, j)) = pair else { break };
            centers[i] = std::array::from_fn(|k| {
                (centers[i][k] * weights[i] + centers[j][k] * weights[j])
                    / (weights[i] + weights[j])
            });
            centers.remove(j);
            labels.clear();
            previous = f64::INFINITY;
            continue;
        }
        previous = cost;
        labels = next;
        let mut sums = vec![[0.0; D]; centers.len()];
        let mut weights = vec![0.0; centers.len()];
        for (w, &k) in obs.iter().zip(&labels) {
            weights[k] += w.weight;
            for (sum, x) in sums[k].iter_mut().zip(w.profile) {
                *sum += w.weight * x;
            }
        }
        for (k, center) in centers.iter_mut().enumerate() {
            if weights[k] > 0.0 {
                *center = sums[k].map(|x| x / weights[k]);
            }
        }
    }
    let mut secondary = Vec::new();
    secondary
        .try_reserve_exact(obs.len())
        .map_err(|_| "Insufficient memory for overlap attribution")?;
    for (cell, &primary) in obs.iter().zip(&labels) {
        check(stop)?;
        secondary.push(secondary_speaker(
            frames,
            cell.span.clone(),
            primary,
            &centers,
            floor,
            config,
            stop,
        )?);
    }
    let mut names = vec![0; centers.len()];
    let mut count = 0;
    for (&primary, secondary) in labels.iter().zip(&secondary) {
        for cluster in [Some(primary), *secondary].into_iter().flatten() {
            if names[cluster] == 0 {
                count += 1;
                names[cluster] = count;
            }
        }
    }
    let mut turns: Vec<Turn> = Vec::new();
    for ((cell, primary), secondary) in obs.iter().zip(labels).zip(secondary) {
        let speaker = names[primary];
        let mut speakers = vec![speaker];
        if let Some(other) = secondary {
            let other = names[other];
            if other != speaker {
                speakers.push(other);
                speakers.sort_unstable();
            }
        }
        if let Some(last) = turns.last_mut() {
            if last.speaker == speaker && last.speakers == speakers && last.end == cell.span.start {
                last.end = cell.span.end;
                continue;
            }
        }
        turns.push(Turn {
            speaker,
            speakers,
            start: cell.span.start,
            end: cell.span.end,
        });
    }
    Ok(turns)
}
