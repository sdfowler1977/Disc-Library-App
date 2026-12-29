//! Measurements use a common media clock. Missing tracks never vote for silence or black.
use super::{Cut, Thresholds};
#[cfg(test)]
use crate::audio_mastering::Soundtrack;
use crate::media_pipeline::{active_topology, compute::parallel_map};
use crate::scene_chapters::{self as scene, ChapterSettings};
use crate::scene_qc::Picture;
use serde::Serialize;
use std::collections::HashMap;

pub(super) const BIN: u64 = 100;
pub(crate) const BANDS: usize = 7;

#[derive(Clone, Copy, Default, Debug, PartialEq, Eq)]
pub(crate) struct Audio {
    pub db: i32,
    pub bands: [u8; BANDS],
}

// The energy of each Haar detail band and the remaining low pass. Measure each
// channel separately so out-of-phase stereo cannot cancel into apparent silence.
pub(crate) fn sound(samples: &[f32], channels: usize) -> Audio {
    if samples.is_empty() || channels == 0 {
        return Audio {
            db: -140,
            bands: [0; BANDS],
        };
    }
    let mut energy = [0f64; BANDS];
    let mut total = 0.0;
    for ch in 0..channels {
        let mut pending = [0.0; BANDS];
        for (i, &sample) in samples.iter().skip(ch).step_by(channels).enumerate() {
            let mut x = sample as f64;
            total += x * x;
            for k in 0..BANDS {
                if k == BANDS - 1 {
                    energy[k] += x * x;
                } else if i & (1 << k) == 0 {
                    pending[k] = x;
                    break;
                } else {
                    energy[k] += (pending[k] - x).powi(2) * 0.5;
                    x = (pending[k] + x) * std::f64::consts::FRAC_1_SQRT_2;
                }
            }
        }
    }
    Audio {
        db: (10.0 * (total / samples.len() as f64).max(1e-14).log10()).round() as i32,
        bands: energy.map(|e| (100.0 * e / total.max(1e-14)).round() as u8),
    }
}

/// Compute offline 7-band Haar spectral and loudness features directly from
/// interleaved 16-bit PCM samples without requiring an external converter.
pub(crate) fn sound_i16(samples: &[i16], channels: usize) -> Audio {
    if samples.is_empty() || channels == 0 {
        return Audio {
            db: -140,
            bands: [0; BANDS],
        };
    }
    let mut energy = [0f64; BANDS];
    let mut total = 0.0;
    for ch in 0..channels {
        let mut pending = [0.0; BANDS];
        for (i, &raw) in samples.iter().skip(ch).step_by(channels).enumerate() {
            let mut x = f64::from(raw) / 32768.0;
            total += x * x;
            for k in 0..BANDS {
                if k == BANDS - 1 {
                    energy[k] += x * x;
                } else if i & (1 << k) == 0 {
                    pending[k] = x;
                    break;
                } else {
                    energy[k] += (pending[k] - x).powi(2) * 0.5;
                    x = (pending[k] + x) * std::f64::consts::FRAC_1_SQRT_2;
                }
            }
        }
    }
    Audio {
        db: (10.0 * (total / samples.len() as f64).max(1e-14).log10()).round() as i32,
        bands: energy.map(|e| (100.0 * e / total.max(1e-14)).round() as u8),
    }
}

#[derive(Clone, Debug)]
pub(crate) struct Visual {
    pub black: bool,
    pub histogram: Vec<u32>,
    pub corners: [u64; 4],
    pub mean: u8,
}

/// Build an 80×48 BT.601 YCbCr picture thumbnail from an interleaved BGRA capture
/// frame so live classification evaluates the exact same visual cues as offline analysis.
pub(crate) fn picture_from_bgra(bgra: &[u8], width: usize, height: usize) -> Picture {
    const W: usize = 80;
    const H: usize = 48;
    let mut p = Picture::solid(W as u32, H as u32, 0);
    if width == 0 || height == 0 || bgra.len() < width.saturating_mul(height).saturating_mul(4) {
        return p;
    }
    for i in 0..W * H {
        let sx = (i % W) * width / W;
        let sy = (i / W) * height / H;
        let pos = (sy * width + sx) * 4;
        let b = i32::from(bgra[pos]);
        let g = i32::from(bgra[pos + 1]);
        let r = i32::from(bgra[pos + 2]);
        p.luma[i] = (((66 * r + 129 * g + 25 * b + 128) >> 8) + 16) as u8;
        if i % 2 == 0 && (i / W) % 2 == 0 {
            let c = (i / W / 2) * (W / 2) + (i % W) / 2;
            p.cb[c] = (((-38 * r - 74 * g + 112 * b + 128) >> 8) + 128) as u8;
            p.cr[c] = (((112 * r - 94 * g - 18 * b + 128) >> 8) + 128) as u8;
        }
    }
    p
}

/// Extract offline visual features (black flag, luma histogram, 4-corner edge
/// masks, and mean luma) for a single thumbnail picture.
pub(crate) fn picture_features(p: &Picture, settings: &Thresholds) -> Visual {
    let cfg = ChapterSettings {
        black_luma: settings.black_luma,
        black_spread: settings.black_spread,
        black_chroma: settings.black_chroma,
        ..Default::default()
    };
    let mut corners = [0u64; 4];
    let (w, h) = (p.width as usize, p.height as usize);
    for (corner, mask) in corners.iter_mut().enumerate() {
        for i in 0..64 {
            let x = (i % 8) * w / 32;
            let y = (i / 8) * h / 32;
            let x = if corner & 1 == 0 { x } else { w - 1 - x };
            let y = if corner & 2 == 0 { y } else { h - 1 - y };
            let at = y * w + x;
            let neighbor = if x + 1 < w { at + 1 } else { at - 1 };
            if p.luma[at].abs_diff(p.luma[neighbor]) >= cfg.block_change_level {
                *mask |= 1 << i;
            }
        }
    }
    Visual {
        black: scene::is_black_picture(p, &cfg),
        histogram: scene::histogram(p, cfg.histogram_bins),
        corners,
        mean: scene::mean_luma(p) as u8,
    }
}

pub(crate) fn picture_histogram_distance(a: &[u32], b: &[u32]) -> u32 {
    scene::histogram_distance(a, b)
}

pub(super) fn pictures(input: &[Picture], settings: &Thresholds) -> Vec<Visual> {
    parallel_map(&active_topology(false), "Chapter pictures", input, |p| {
        picture_features(p, settings)
    })
    .0
}

#[derive(Default, Clone)]
struct Bin {
    audio: Option<Audio>,
    picture: Option<Visual>,
    scene: bool,
    repeated: bool,
}
impl Bin {
    fn black(&self) -> bool {
        self.picture.as_ref().is_some_and(|p| p.black)
    }
    fn quiet(&self, cfg: &Thresholds) -> bool {
        self.audio.is_some_and(|a| a.db <= cfg.silence_db)
    }
    fn fingerprint(&self) -> u64 {
        let mut key = self
            .picture
            .as_ref()
            .map_or(0, |v| u64::from(v.mean / 12) + 1);
        if let Some(a) = self.audio {
            key = key * 64 + (a.db.clamp(-120, 0) + 120) as u64 / 3 + 1;
            for band in a.bands {
                key = key * 32 + u64::from(band / 5);
            }
        }
        key
    }
}

// Rolling sequence fingerprints. Check the actual sequence after a hash hit.
// Skip flat tone, room tone, black and other unchanging stretches.
fn repetitions(bins: &mut [Bin], cfg: &Thresholds) {
    let n_u64 = cfg.repeat_ms.div_ceil(BIN);
    if n_u64 == 0 || (bins.len() as u64) / 2 < n_u64 {
        return;
    }
    let n = n_u64 as usize;
    let keys: Vec<_> = bins.iter().map(Bin::fingerprint).collect();
    let mut first = HashMap::new();
    let mut spans = vec![0i64; bins.len() + 1];
    let mult = 1_000_003u64;
    let scale = mult.wrapping_pow(n as u32);
    let mut hash = 0u64;
    let mut changes = 0;
    for (i, &key) in keys.iter().enumerate() {
        hash = hash.wrapping_mul(mult).wrapping_add(key);
        if i > 0 && key != keys[i - 1] {
            changes += 1;
        }
        if i >= n {
            hash = hash.wrapping_sub(keys[i - n].wrapping_mul(scale));
            if keys[i - n] != keys[i - n + 1] {
                changes -= 1;
            }
        }
        if i + 1 < n || changes < 3 {
            continue;
        }
        let pos = i + 1 - n;
        let old = *first.entry(hash).or_insert(pos);
        if pos >= old + n && keys[old..old + n] == keys[pos..pos + n] {
            for start in [old, pos] {
                spans[start] += 1;
                spans[start + n] -= 1;
            }
        }
    }
    let mut active = 0;
    for (bin, count) in bins.iter_mut().zip(spans) {
        active += count;
        bin.repeated = active > 0;
    }
}

#[derive(Clone, Copy, Debug, Serialize)]
pub(super) struct Gap {
    pub start_ms: u64,
    pub end_ms: u64,
    pub split_ms: u64,
    pub black: bool,
    pub silence: bool,
}

fn separators(bins: &[Bin], duration: u64, cfg: &Thresholds) -> Vec<Gap> {
    let mut gaps = Vec::new();
    for black in [true, false] {
        let runs = scene::runs_of(
            bins.iter()
                .map(|b| if black { b.black() } else { b.quiet(cfg) }),
        );
        for run in runs {
            let start_ms = run.first as u64 * BIN;
            let end_ms = ((u64::from(run.last()) + 1) * BIN).min(duration);
            let minimum = if black { cfg.black_ms } else { cfg.silence_ms };
            if start_ms == 0 || end_ms == duration || end_ms - start_ms < minimum {
                continue;
            }
            gaps.push(Gap {
                start_ms,
                end_ms,
                split_ms: (start_ms + end_ms) / 2,
                black,
                silence: !black,
            });
        }
    }
    gaps.sort_by_key(|g| g.start_ms);
    let mut merged: Vec<Gap> = Vec::new();
    for gap in gaps {
        if let Some(prev) = merged.last_mut().filter(|p| p.end_ms > gap.start_ms) {
            // Put the cut inside the intersection, never on the first speech sample.
            prev.split_ms = (gap.start_ms + prev.end_ms.min(gap.end_ms)) / 2;
            prev.end_ms = prev.end_ms.max(gap.end_ms);
            prev.black |= gap.black;
            prev.silence |= gap.silence;
        } else {
            merged.push(gap);
        }
    }
    merged
}

fn average(bins: &[Bin], cfg: &Thresholds) -> Option<Audio> {
    let mut db = 0i64;
    let mut bands = [0u64; BANDS];
    let mut count = 0;
    for a in bins
        .iter()
        .filter_map(|b| b.audio)
        .filter(|a| a.db > cfg.silence_db)
    {
        db += a.db as i64;
        for (sum, v) in bands.iter_mut().zip(a.bands) {
            *sum += u64::from(v);
        }
        count += 1;
    }
    (count > 0).then(|| Audio {
        db: (db / count as i64) as i32,
        bands: bands.map(|b| (b / count) as u8),
    })
}

pub(crate) fn difference(a: Audio, b: Audio) -> (u32, u32) {
    (
        a.db.abs_diff(b.db),
        a.bands
            .iter()
            .zip(b.bands)
            .map(|(x, y)| u32::from(x.abs_diff(y)))
            .sum::<u32>()
            / 2,
    )
}

fn logo_loss(before: &[Bin], inside: &[Bin], after: &[Bin], cfg: &Thresholds) -> bool {
    let stable = |slice: &[Bin], corner: usize| {
        let mut mask = u64::MAX;
        let mut n = 0;
        for picture in slice
            .iter()
            .filter_map(|b| b.picture.as_ref())
            .filter(|v| !v.black)
        {
            mask &= picture.corners[corner];
            n += 1;
        }
        if n < 3 {
            0
        } else {
            mask
        }
    };
    (0..4).any(|c| {
        let mask = stable(before, c) & stable(after, c);
        if mask.count_ones() < 4 {
            return false;
        }
        let mut seen = 0u64;
        let mut possible = 0u64;
        for p in inside
            .iter()
            .filter_map(|b| b.picture.as_ref())
            .filter(|v| !v.black)
        {
            seen += u64::from((p.corners[c] & mask).count_ones());
            possible += u64::from(mask.count_ones());
        }
        possible > 0 && (possible - seen) * 100 >= possible * cfg.logo_percent as u64
    })
}

#[derive(Serialize, Debug)]
pub(super) struct Detection {
    #[serde(flatten)]
    pub cut: Cut,
    score: u32,
    cues: Vec<&'static str>,
}

#[derive(Default)]
struct Prefix {
    audio_count: Vec<u64>,
    audio_db: Vec<i64>,
    audio_bands: Vec<[u64; BANDS]>,
    scene_count: Vec<usize>,
    repeated_count: Vec<usize>,
}

impl Prefix {
    fn build(bins: &[Bin], cfg: &Thresholds) -> Self {
        let len = bins.len() + 1;
        let mut audio_count = Vec::with_capacity(len);
        let mut audio_db = Vec::with_capacity(len);
        let mut audio_bands = Vec::with_capacity(len);
        let mut scene_count = Vec::with_capacity(len);
        let mut repeated_count = Vec::with_capacity(len);
        audio_count.push(0);
        audio_db.push(0);
        audio_bands.push([0; BANDS]);
        scene_count.push(0);
        repeated_count.push(0);
        for b in bins {
            let mut ac = *audio_count.last().unwrap();
            let mut db = *audio_db.last().unwrap();
            let mut bands = *audio_bands.last().unwrap();
            if let Some(a) = b.audio.filter(|a| a.db > cfg.silence_db) {
                ac += 1;
                db += i64::from(a.db);
                for (sum, v) in bands.iter_mut().zip(a.bands) {
                    *sum += u64::from(v);
                }
            }
            audio_count.push(ac);
            audio_db.push(db);
            audio_bands.push(bands);
            scene_count.push(scene_count.last().unwrap() + usize::from(b.scene && !b.black()));
            repeated_count.push(repeated_count.last().unwrap() + usize::from(b.repeated));
        }
        Self {
            audio_count,
            audio_db,
            audio_bands,
            scene_count,
            repeated_count,
        }
    }

    fn average(&self, start: usize, end: usize) -> Option<Audio> {
        let count = self.audio_count[end] - self.audio_count[start];
        if count == 0 {
            return None;
        }
        let db = self.audio_db[end] - self.audio_db[start];
        let mut bands = [0u8; BANDS];
        for k in 0..BANDS {
            bands[k] = ((self.audio_bands[end][k] - self.audio_bands[start][k]) / count) as u8;
        }
        Some(Audio {
            db: (db / count as i64) as i32,
            bands,
        })
    }
}

fn candidate(
    bins: &[Bin],
    prefix: &Prefix,
    left: Gap,
    right: Gap,
    cfg: &Thresholds,
) -> Option<Detection> {
    let start = left.end_ms.div_ceil(BIN) as usize;
    let end = (right.start_ms / BIN) as usize;
    if start >= end {
        return None;
    }
    let l = (left.start_ms / BIN) as usize;
    let r = right.end_ms.div_ceil(BIN) as usize;
    let before_start = l.saturating_sub(30);
    let after_end = (r + 30).min(bins.len());
    let before = &bins[before_start..l];
    let inside = &bins[start..end];
    let after = &bins[r..after_end];
    if before.len() < 3 || after.len() < 3 {
        return None;
    }
    let mut cues = Vec::new();
    let mut score = 0;
    if left.black && right.black {
        cues.push("black");
        score += 20;
    }
    if left.silence && right.silence {
        cues.push("silence");
        score += 20;
    }
    let mut changed = false;
    if let (Some(a), Some(b), Some(c)) = (
        prefix.average(before_start, l),
        prefix.average(start, end),
        prefix.average(r, after_end),
    ) {
        let (l1, s1) = difference(a, b);
        let (l2, s2) = difference(c, b);
        let (outside, shape) = difference(a, c);
        if l1.min(l2) >= cfg.level_db && outside < l1.min(l2) {
            score += 25;
            cues.push("level");
            changed = true;
        }
        if s1.min(s2) >= cfg.spectrum_percent && shape < s1.min(s2) {
            score += 25;
            cues.push("spectrum");
            changed = true;
        }
    }
    if logo_loss(before, inside, after, cfg) {
        score += 45;
        cues.push("logo");
        changed = true;
    }
    let count = prefix.scene_count[end] - prefix.scene_count[start + 1];
    if count >= 3 && count * 30 >= inside.len() {
        score += 20;
        cues.push("scene");
        changed = true;
    }
    let repeated = prefix.repeated_count[end] - prefix.repeated_count[start];
    if repeated * 2 >= inside.len() {
        score += 45;
        cues.push("repeat");
        changed = true;
    }
    let ms = right.split_ms - left.split_ms;
    if [10, 15, 20, 30, 45, 60, 90, 120, 180]
        .iter()
        .any(|&s| ms.abs_diff(s * 1000) <= 1000)
    {
        score += 15;
        cues.push("duration");
    }
    if !changed || score < cfg.score {
        return None;
    }
    Some(Detection {
        cut: Cut {
            start_ms: left.split_ms,
            end_ms: right.split_ms,
        },
        score: score.min(100),
        cues,
    })
}

/// Streaming 100 ms audio feature accumulator. Produces exact `Audio` bins
/// matching `detect()` without holding a full recording's PCM samples in RAM.
pub(super) struct StreamingAudioBinner {
    sample_rate: u32,
    channels: usize,
    delay_ms: u64,
    total_frames: u64,
    next_bin: usize,
    pending_start_frame: u64,
    pending_samples: Vec<f32>,
    bins: Vec<Option<Audio>>,
}

impl StreamingAudioBinner {
    pub(super) fn new(sample_rate: u32, channels: usize, delay_ms: u64) -> Self {
        Self {
            sample_rate: sample_rate.max(1),
            channels: channels.max(1),
            delay_ms,
            total_frames: 0,
            next_bin: 0,
            pending_start_frame: 0,
            pending_samples: Vec::new(),
            bins: Vec::new(),
        }
    }

    fn bin_edge_frame(&self, bin_idx: usize) -> u64 {
        ((bin_idx as u64 * BIN).saturating_sub(self.delay_ms) as u128
            * u128::from(self.sample_rate)
            / 1000) as u64
    }

    pub(super) fn total_frames(&self) -> u64 {
        self.total_frames
    }

    pub(super) fn push_samples(&mut self, samples: &[f32]) -> Result<(), String> {
        if samples.is_empty() {
            return Ok(());
        }
        if samples.len() % self.channels != 0 || samples.iter().any(|v| !v.is_finite()) {
            return Err("Invalid audio samples".into());
        }
        let added_frames = (samples.len() / self.channels) as u64;
        self.pending_samples.extend_from_slice(samples);
        self.total_frames = self
            .total_frames
            .checked_add(added_frames)
            .ok_or("Audio frame count overflow")?;

        let mut completed_ranges: Vec<(usize, usize)> = Vec::new();
        while self.bin_edge_frame(self.next_bin + 1) <= self.total_frames {
            let start_f = self.bin_edge_frame(self.next_bin);
            let end_f = self.bin_edge_frame(self.next_bin + 1);
            if start_f == end_f {
                completed_ranges.push((0, 0));
            } else {
                let rel_start = (start_f - self.pending_start_frame) as usize * self.channels;
                let rel_end = (end_f - self.pending_start_frame) as usize * self.channels;
                completed_ranges.push((rel_start, rel_end));
            }
            self.next_bin += 1;
        }
        if !completed_ranges.is_empty() {
            let slices: Vec<&[f32]> = completed_ranges
                .iter()
                .map(|&(a, b)| &self.pending_samples[a..b])
                .collect();
            let ch = self.channels;
            let (readings, _) =
                parallel_map(&active_topology(false), "Chapter audio", &slices, |s| {
                    (!s.is_empty()).then(|| sound(s, ch))
                });
            self.bins.extend(readings);
            let next_start_f = self.bin_edge_frame(self.next_bin);
            if next_start_f > self.pending_start_frame {
                let drop_frames = (next_start_f - self.pending_start_frame) as usize;
                let drop_samples = (drop_frames * self.channels).min(self.pending_samples.len());
                self.pending_samples.drain(..drop_samples);
                self.pending_start_frame = next_start_f;
            }
        }
        Ok(())
    }

    pub(super) fn finish(mut self, duration_ms: u64) -> Vec<Option<Audio>> {
        let total_bins = duration_ms.div_ceil(BIN) as usize;
        while self.next_bin < total_bins {
            let start_f = self.bin_edge_frame(self.next_bin).min(self.total_frames);
            let end_f = self.bin_edge_frame(self.next_bin + 1).min(self.total_frames);
            let reading = if end_f > start_f && start_f >= self.pending_start_frame {
                let rel_start = (start_f - self.pending_start_frame) as usize * self.channels;
                let rel_end = ((end_f - self.pending_start_frame) as usize * self.channels)
                    .min(self.pending_samples.len());
                if rel_end > rel_start {
                    Some(sound(&self.pending_samples[rel_start..rel_end], self.channels))
                } else {
                    None
                }
            } else {
                None
            };
            self.bins.push(reading);
            self.next_bin += 1;
        }
        self.bins.truncate(total_bins);
        self.bins
    }
}

pub(super) fn detect_binned(
    duration: u64,
    audio_bins: Option<Vec<Option<Audio>>>,
    pictures: Vec<(u64, Visual)>,
    cfg: &Thresholds,
) -> (Vec<Gap>, Vec<Detection>) {
    let n = duration.div_ceil(BIN) as usize;
    let mut bins = vec![Bin::default(); n];
    if let Some(readings) = audio_bins {
        for (b, a) in bins.iter_mut().zip(readings) {
            b.audio = a;
        }
    }
    let mut pictures = pictures.into_iter().peekable();
    let mut last: Option<Visual> = None;
    for (i, bin) in bins.iter_mut().enumerate() {
        while pictures
            .peek()
            .is_some_and(|(ms, _)| *ms < (i as u64 + 1) * BIN)
        {
            let (_, v) = pictures.next().unwrap();
            bin.scene |= last.as_ref().is_some_and(|p| {
                scene::histogram_distance(&p.histogram, &v.histogram) >= cfg.scene_percent
            });
            last = Some(v);
        }
        bin.picture = last.clone();
    }
    repetitions(&mut bins, cfg);
    let gaps = separators(&bins, duration, cfg);
    // Also consider hard joins with no fade. Compare half-second neighbourhoods,
    // suppressing adjacent peaks and joins already covered by a clean gap.
    let mut edges = gaps.clone();
    let mut peaks: Vec<(usize, u32)> = Vec::new();
    for i in 5..n.saturating_sub(5) {
        let ms = i as u64 * BIN;
        let index = gaps.partition_point(|g| g.end_ms + 500 < ms);
        if gaps.get(index).is_some_and(|g| g.start_ms <= ms + 500) {
            continue;
        }
        let abrupt = match (average(&bins[i - 5..i], cfg), average(&bins[i..i + 5], cfg)) {
            (Some(a), Some(b)) => {
                let (d, s) = difference(a, b);
                if d >= cfg.level_db && s >= cfg.spectrum_percent {
                    d + s
                } else {
                    0
                }
            }
            _ => 0,
        };
        let strength = abrupt + if bins[i].scene { 100 } else { 0 };
        if strength > 0 {
            if let Some(peak) = peaks.last_mut().filter(|(j, _)| i - *j < 10) {
                if strength > peak.1 {
                    *peak = (i, strength);
                }
            } else {
                peaks.push((i, strength));
            }
        }
    }
    for (i, _) in peaks {
        let ms = i as u64 * BIN;
        edges.push(Gap {
            start_ms: ms,
            end_ms: ms,
            split_ms: ms,
            black: false,
            silence: false,
        });
    }
    edges.sort_by_key(|g| g.split_ms);
    let prefix = Prefix::build(&bins, cfg);
    let mut pairs = Vec::new();
    for list in [&gaps, &edges] {
        for (i, &start) in list.iter().enumerate() {
            let later = &list[i + 1..];
            let first = later.partition_point(|end| end.split_ms - start.split_ms < cfg.min_ad_ms);
            for &end in &later[first..] {
                let elapsed = end.split_ms - start.split_ms;
                if cfg.max_ad_ms > 0 && elapsed > cfg.max_ad_ms {
                    break;
                }
                pairs.push((start, end));
            }
        }
    }
    pairs.sort_by_key(|(a, b)| (a.split_ms, b.split_ms));
    pairs.dedup_by_key(|(a, b)| (a.split_ms, b.split_ms));
    let (scored, _) = parallel_map(
        &active_topology(false),
        "Commercial intervals",
        &pairs,
        |(a, b)| candidate(&bins, &prefix, *a, *b, cfg),
    );
    let mut choices: Vec<_> = scored.into_iter().flatten().collect();
    choices.sort_by_key(|d| (std::cmp::Reverse(d.score), d.cut.start_ms, d.cut.end_ms));
    let mut selected = std::collections::BTreeMap::<u64, Detection>::new();
    for d in choices {
        if selected
            .range(..d.cut.end_ms)
            .next_back()
            .is_none_or(|(_, prev)| prev.cut.end_ms <= d.cut.start_ms)
        {
            selected.insert(d.cut.start_ms, d);
        }
    }
    (gaps, selected.into_values().collect())
}

#[cfg(test)]
pub(super) fn detect(
    duration: u64,
    audio: Option<(&Soundtrack, u64)>,
    pictures: Vec<(u64, Visual)>,
    cfg: &Thresholds,
) -> (Vec<Gap>, Vec<Detection>) {
    let n = duration.div_ceil(BIN) as usize;
    let audio_bins = audio.map(|(track, delay)| {
        let ranges: Vec<_> = (0..n)
            .map(|i| {
                let edge = |i: usize| {
                    ((i as u64 * BIN).saturating_sub(delay) * u64::from(track.sample_rate) / 1000)
                        as usize
                };
                let at = |i| edge(i).min(track.frames()) * track.channels;
                &track.samples[at(i)..at(i + 1)]
            })
            .collect();
        parallel_map(&active_topology(false), "Chapter audio", &ranges, |s| {
            (!s.is_empty()).then(|| sound(s, track.channels))
        })
        .0
    });
    detect_binned(duration, audio_bins, pictures, cfg)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn config() -> Thresholds {
        super::super::thresholds(&serde_json::Map::new()).unwrap()
    }

    #[test]
    fn repeated_segments_need_nonconstant_disjoint_sequences() {
        let cfg = config();
        let mut bins = vec![Bin::default(); 130];
        for start in [10, 80] {
            for i in 0..30 {
                bins[start + i].audio = Some(Audio {
                    db: -10 - (i % 7) as i32 * 5,
                    bands: [0; BANDS],
                });
            }
        }
        repetitions(&mut bins, &cfg);
        assert!(bins[10..40]
            .iter()
            .chain(&bins[80..110])
            .all(|b| b.repeated));
        let mut room = vec![Bin::default(); 300];
        repetitions(&mut room, &cfg);
        assert!(room.iter().all(|b| !b.repeated));
        let mut short = bins[..40].to_vec();
        for b in &mut short {
            b.repeated = false;
        }
        repetitions(&mut short, &cfg);
        assert!(short.iter().all(|b| !b.repeated));
    }

    #[test]
    fn coincident_gaps_cut_in_the_intersection_and_skip_head_and_tail() {
        let cfg = config();
        let mut bins = vec![Bin::default(); 100];
        for b in &mut bins[22..34] {
            b.audio = Some(Audio {
                db: -90,
                ..Default::default()
            });
        }
        for i in (0..8).chain(20..28).chain(90..100) {
            bins[i].picture = Some(Visual {
                black: true,
                mean: 16,
                corners: [0; 4],
                histogram: vec![1],
            });
        }
        let gaps = separators(&bins, 10000, &cfg);
        assert_eq!(gaps.len(), 1);
        assert!(gaps[0].silence && gaps[0].black);
        assert_eq!(gaps[0].split_ms, 2500);
    }

    #[test]
    fn hard_audio_joins_use_the_peak_and_are_deterministic() {
        let samples = (0..160000)
            .map(|i| {
                if (40000..120000).contains(&i) {
                    if i % 4 < 2 {
                        0.8
                    } else {
                        -0.8
                    }
                } else if i % 64 < 32 {
                    0.05
                } else {
                    -0.05
                }
            })
            .collect();
        let track = Soundtrack::new(8000, 1, samples);
        let mut cfg = config();
        for _ in 0..3 {
            let (gaps, decisions) = detect(20000, Some((&track, 0)), vec![], &cfg);
            assert!(gaps.is_empty());
            assert_eq!(decisions.len(), 1);
            assert_eq!(
                decisions[0].cut,
                Cut {
                    start_ms: 5000,
                    end_ms: 15000
                }
            );
        }
        cfg.score = 66;
        assert!(detect(20000, Some((&track, 0)), vec![], &cfg).1.is_empty());
    }

    #[test]
    fn multi_gap_ad_pod_with_more_than_six_gaps_is_fully_detected() {
        // 10s program, then 9 consecutive 10s commercial spots separated by 10
        // one-second silence gaps (100s ad pod spanning 10 gaps > old 6-gap cap),
        // followed by 10s returning program.
        let sr = 8000usize;
        let total_s = 120usize;
        let mut samples = Vec::with_capacity(total_s * sr);
        for s in 0..total_s {
            let is_gap = s >= 10 && s <= 110 && (s - 10) % 10 == 0;
            let is_ad = (10..110).contains(&s) && !is_gap;
            for i in 0..sr {
                let v = if is_gap {
                    0.0
                } else if is_ad {
                    if i % 4 < 2 { 0.8 } else { -0.8 }
                } else if i % 64 < 32 {
                    0.08
                } else {
                    -0.08
                };
                samples.push(v);
            }
        }
        let track = Soundtrack::new(sr as u32, 1, samples);
        let cfg = config();
        let (gaps, decisions) = detect((total_s as u64) * 1000, Some((&track, 0)), vec![], &cfg);
        assert_eq!(gaps.len(), 11, "expected 11 silence gaps across 10-spot pod");
        assert_eq!(decisions.len(), 1, "entire multi-gap ad pod must be detected as one break: {decisions:?}");
        assert_eq!(
            decisions[0].cut,
            Cut {
                start_ms: 10500,
                end_ms: 110500,
            }
        );
    }

    #[test]
    fn ad_break_longer_than_3600000_ms_is_detected_without_hard_cap() {
        // 30s program, 1s silence, 3660s (61 min > 3,600,000 ms) loud high-frequency
        // commercial block, 1s silence, 30s returning program -> total 3722s.
        let sr = 1280usize;
        let total_s = 3722usize;
        let mut samples = Vec::with_capacity(total_s * sr);
        for s in 0..total_s {
            let is_gap = s == 30 || s == 3691;
            let is_ad = (31..3691).contains(&s);
            for i in 0..sr {
                let v = if is_gap {
                    0.0
                } else if is_ad {
                    if i % 4 < 2 { 0.8 } else { -0.8 }
                } else if i % 64 < 32 {
                    0.08
                } else {
                    -0.08
                };
                samples.push(v);
            }
        }
        let track = Soundtrack::new(sr as u32, 1, samples);

        // 1. Default config (max_ad_ms == 0, uncapped) detects > 3,600,000 ms break.
        let default_cfg = config();
        assert_eq!(default_cfg.max_ad_ms, 0);
        let (gaps, decisions) =
            detect((total_s as u64) * 1000, Some((&track, 0)), vec![], &default_cfg);
        assert_eq!(gaps.len(), 2);
        assert_eq!(decisions.len(), 1, "default uncapped config must detect >3,600,000ms break");
        assert_eq!(
            decisions[0].cut,
            Cut {
                start_ms: 30500,
                end_ms: 3691500,
            }
        );
        assert!(decisions[0].cut.end_ms - decisions[0].cut.start_ms > 3_600_000);

        // 2. Explicit max_ad_ms > 3,600,000 ms is accepted by thresholds & settings registry.
        let mut map = serde_json::Map::new();
        map.insert("max_ad_ms".into(), serde_json::json!(4_500_000));
        let explicit_cfg = super::super::thresholds(&map)
            .expect("max_ad_ms above 3,600,000 ms must be accepted");
        assert_eq!(explicit_cfg.max_ad_ms, 4_500_000);
        let (_, explicit_decisions) = detect(
            (total_s as u64) * 1000,
            Some((&track, 0)),
            vec![],
            &explicit_cfg,
        );
        assert_eq!(explicit_decisions.len(), 1);
        assert_eq!(explicit_decisions[0].cut, decisions[0].cut);

        let mut reg = crate::settings_registry::SettingsRegistry::new();
        reg.set(
            "ad_breaks.max_ad_ms",
            crate::settings_registry::SettingValue::Int(4_500_000),
            crate::settings_registry::Origin::UserOverride,
        )
        .expect("settings registry must allow max_ad_ms beyond 3,600,000 ms");
        assert!(reg.audit().is_empty(), "settings audit must report zero findings");

        // 3. Explicit smaller user cap (e.g. 240,000 ms) is still honored.
        let mut capped_map = serde_json::Map::new();
        capped_map.insert("max_ad_ms".into(), serde_json::json!(240_000));
        let capped_cfg = super::super::thresholds(&capped_map).unwrap();
        let (_, capped_decisions) = detect(
            (total_s as u64) * 1000,
            Some((&track, 0)),
            vec![],
            &capped_cfg,
        );
        assert!(capped_decisions.is_empty());
    }

    #[test]
    fn silence_black_and_repeat_thresholds_are_uncapped_with_defaults_retained() {
        // 1. Defaults are retained and MCP schema omits maximum for silence_ms, black_ms, repeat_ms.
        let default_cfg = config();
        assert_eq!(default_cfg.silence_ms, 600);
        assert_eq!(default_cfg.black_ms, 300);
        assert_eq!(default_cfg.repeat_ms, 2500);
        let props = super::super::properties();
        for (field, default_val, min_val) in [
            ("silence_ms", 600, 100),
            ("black_ms", 300, 100),
            ("repeat_ms", 2500, 500),
        ] {
            assert_eq!(props[field]["default"], default_val, "{field} default");
            assert_eq!(props[field]["minimum"], min_val, "{field} minimum");
            assert!(
                props[field].get("maximum").is_none(),
                "{field} schema must not carry a fixed maximum: {}",
                props[field]
            );
        }

        // 2. Settings registry and thresholds() accept values beyond 60,000 ms / 30,000 ms
        //    and still reject values below their lower bounds.
        let mut reg = crate::settings_registry::SettingsRegistry::new();
        for (key, val, below_min) in [
            ("ad_breaks.silence_ms", 65_000, 99),
            ("ad_breaks.black_ms", 65_000, 99),
            ("ad_breaks.repeat_ms", 35_000, 499),
        ] {
            assert!(
                reg.set(
                    key,
                    crate::settings_registry::SettingValue::Int(below_min),
                    crate::settings_registry::Origin::UserOverride,
                )
                .is_err(),
                "{key} must still enforce lower bound"
            );
            reg.set(
                key,
                crate::settings_registry::SettingValue::Int(val),
                crate::settings_registry::Origin::UserOverride,
            )
            .unwrap_or_else(|e| panic!("{key}={val} must be accepted: {e}"));
        }
        assert!(reg.audit().is_empty(), "settings audit must report zero findings");

        let mut map = serde_json::Map::new();
        map.insert("silence_ms".into(), serde_json::json!(65_000));
        map.insert("black_ms".into(), serde_json::json!(65_000));
        map.insert("repeat_ms".into(), serde_json::json!(35_000));
        let high_cfg = super::super::thresholds(&map)
            .expect("silence_ms=65000, black_ms=65000, repeat_ms=35000 must be accepted");
        assert_eq!(high_cfg.silence_ms, 65_000);
        assert_eq!(high_cfg.black_ms, 65_000);
        assert_eq!(high_cfg.repeat_ms, 35_000);

        // 3. silence_ms > 60,000 ms honors long quiet intervals and filters shorter ones.
        //    Timeline (150s): 10s program, 30s quiet, 10s program, 70s quiet, 30s program.
        let mut bins = vec![Bin::default(); 1500];
        for (i, b) in bins.iter_mut().enumerate() {
            let quiet = (100..400).contains(&i) || (500..1200).contains(&i);
            b.audio = Some(Audio {
                db: if quiet { -90 } else { -12 },
                bands: [0; BANDS],
            });
        }
        let gaps_default = separators(&bins, 150_000, &default_cfg);
        assert_eq!(gaps_default.len(), 2, "default silence_ms detects both 30s and 70s quiet runs");
        let gaps_high = separators(&bins, 150_000, &high_cfg);
        assert_eq!(gaps_high.len(), 1, "silence_ms=65000 must filter 30s and keep 70s quiet run");
        assert!(gaps_high[0].silence);
        assert_eq!((gaps_high[0].start_ms, gaps_high[0].end_ms), (50_000, 120_000));

        // 4. black_ms > 60,000 ms honors long black intervals and filters shorter ones.
        let mut vbins = vec![Bin::default(); 1500];
        for (i, b) in vbins.iter_mut().enumerate() {
            let black = (100..400).contains(&i) || (500..1200).contains(&i);
            b.picture = Some(Visual {
                black,
                mean: if black { 16 } else { 140 },
                corners: [0; 4],
                histogram: vec![1],
            });
        }
        let bgaps_high = separators(&vbins, 150_000, &high_cfg);
        assert_eq!(bgaps_high.len(), 1, "black_ms=65000 must filter 30s and keep 70s black run");
        assert!(bgaps_high[0].black);
        assert_eq!((bgaps_high[0].start_ms, bgaps_high[0].end_ms), (50_000, 120_000));

        // 5. repeat_ms > 30,000 ms detects 40s repeated sequences and ignores 20s repeats.
        let mut rbins = vec![Bin::default(); 1000]; // 100 seconds
        for start in [50, 500] {
            for i in 0..400 {
                // 40s non-constant sequence repeated twice
                rbins[start + i].audio = Some(Audio {
                    db: -10 - (i % 9) as i32 * 4,
                    bands: [0; BANDS],
                });
            }
        }
        repetitions(&mut rbins, &high_cfg);
        assert!(
            rbins[50..450].iter().chain(&rbins[500..900]).all(|b| b.repeated),
            "repeat_ms=35000 must flag disjoint 40s repeated sequences"
        );
        let mut short_rbins = vec![Bin::default(); 600]; // 60 seconds
        for start in [50, 300] {
            for i in 0..200 {
                // 20s repeated sequence (< 35s threshold)
                short_rbins[start + i].audio = Some(Audio {
                    db: -10 - (i % 9) as i32 * 4,
                    bands: [0; BANDS],
                });
            }
        }
        repetitions(&mut short_rbins, &high_cfg);
        assert!(
            short_rbins.iter().all(|b| !b.repeated),
            "repeat_ms=35000 must not flag 20s repeated sequences"
        );

        // 6. Very large repeat_ms (near i64::MAX) returns cleanly without overflow.
        let mut huge_map = serde_json::Map::new();
        huge_map.insert("repeat_ms".into(), serde_json::json!(i64::MAX));
        let huge_cfg = super::super::thresholds(&huge_map).expect("huge repeat_ms accepted");
        let mut tiny = vec![Bin::default(); 20];
        repetitions(&mut tiny, &huge_cfg);
        assert!(tiny.iter().all(|b| !b.repeated));
    }

    #[test]
    fn streaming_audio_binner_matches_batch_detect_bit_for_bit() {
        let cfg = config();
        let rate = 8000u32;
        let channels = 2usize;
        let total_s = 22usize;
        let mut samples = Vec::with_capacity(total_s * rate as usize * channels);
        for i in 0..(total_s * rate as usize) {
            let s = i / rate as usize;
            let v: f32 = if s == 5 || s == 16 {
                0.0
            } else if (6..16).contains(&s) {
                if i % 4 < 2 { 0.75 } else { -0.75 }
            } else if i % 64 < 32 {
                0.08
            } else {
                -0.08
            };
            samples.push(v);
            samples.push(-v);
        }
        let track = Soundtrack::new(rate, channels, samples.clone());
        let delay_ms = 300u64;
        let duration_ms = total_s as u64 * 1000 + delay_ms;
        let (batch_gaps, batch_det) = detect(duration_ms, Some((&track, delay_ms)), vec![], &cfg);

        // Stream in irregular prime-sized frame chunks (377, 1024, 1511 frames).
        let mut binner = StreamingAudioBinner::new(rate, channels, delay_ms);
        let chunk_sizes = [377usize, 1024, 1511, 503];
        let mut offset = 0usize;
        let mut ci = 0usize;
        while offset < samples.len() {
            let take = (chunk_sizes[ci % chunk_sizes.len()] * channels).min(samples.len() - offset);
            binner.push_samples(&samples[offset..offset + take]).unwrap();
            offset += take;
            ci += 1;
        }
        let streamed_bins = binner.finish(duration_ms);
        let (stream_gaps, stream_det) =
            detect_binned(duration_ms, Some(streamed_bins), vec![], &cfg);

        assert_eq!(stream_gaps.len(), batch_gaps.len());
        for (a, b) in stream_gaps.iter().zip(&batch_gaps) {
            assert_eq!((a.start_ms, a.end_ms, a.split_ms, a.silence), (b.start_ms, b.end_ms, b.split_ms, b.silence));
        }
        assert_eq!(stream_det.len(), batch_det.len());
        assert_eq!(stream_det.len(), 1);
        assert_eq!(stream_det[0].cut, batch_det[0].cut);
        assert_eq!(stream_det[0].score, batch_det[0].score);
        assert_eq!(stream_det[0].cues, batch_det[0].cues);
    }
}
