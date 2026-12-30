//! Shot-local restoration in presentation order. Only the signed difference
//! between a restored keyframe and its original travels along the flow.
//! The decoder supplies unmodified pictures for every motion measurement.

mod flow;

use crate::media_pipeline::compute::ConversionSchedule;
use crate::time_remap::{Colour, Picture};
use std::collections::{BTreeMap, BTreeSet};
use std::io::{Read, Seek, SeekFrom, Write};
use std::sync::atomic::{AtomicBool, Ordering};

type R<T> = Result<T, String>;

/// Optional native 3x3 convolution used to filter motion pyramid levels.
/// Returning `None` selects the identical multicore CPU kernel for the pass.
pub type MotionConvolution<'a> =
    dyn Fn(&[f32], usize, usize, &[f32; 9]) -> Option<Vec<f32>> + Sync + 'a;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Correction {
    pub strength: f64,
    pub denoise: f64,
    pub sharpen: f64,
    pub brightness: f64,
    pub contrast: f64,
    pub tint: [f64; 3],
    /// Left, top, width and height in source pixels.
    pub region: Option<[usize; 4]>,
}

impl Default for Correction {
    fn default() -> Self {
        Self {
            strength: 1.,
            denoise: 0.75,
            sharpen: 0.15,
            brightness: 0.,
            contrast: 1.,
            tint: [0.; 3],
            region: None,
        }
    }
}

impl Correction {
    pub fn validate(&self) -> R<()> {
        for (key, n) in [("strength", self.strength), ("denoise", self.denoise)] {
            if !(0.0..=1.0).contains(&n) {
                return Err(format!("{key} must be between zero and one"));
            }
        }
        for (key, n) in [("sharpen", self.sharpen), ("contrast", self.contrast)] {
            if !n.is_finite() || n < 0. {
                return Err(format!("{key} must be finite and nonnegative"));
            }
        }
        for n in self.tint.into_iter().chain([self.brightness]) {
            if !(-1.0..=1.0).contains(&n) {
                return Err("Brightness and channel offsets must be in -1..1".into());
            }
        }
        if let Some([_, _, w, h]) = self.region {
            if w == 0 || h == 0 {
                return Err("A region must have positive width and height".into());
            }
        }
        Ok(())
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Propagation {
    Bidirectional,
    Forward,
    Backward,
    None,
}

#[derive(Clone, Debug)]
pub struct Settings {
    pub keyframes: BTreeMap<usize, Correction>,
    pub cuts: BTreeSet<usize>,
    pub interval: usize,
    pub correction: Correction,
    pub propagation: Propagation,
    pub scene_cut_threshold: f64,
    pub max_distance: usize,
    pub decay: f64,
    pub search_radius: usize,
    pub window_radius: usize,
    pub refinements: usize,
    pub consistency: f64,
    pub color_tolerance: f64,
    pub workers: usize,
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            keyframes: BTreeMap::new(),
            cuts: BTreeSet::new(),
            interval: 0,
            correction: Correction::default(),
            propagation: Propagation::Bidirectional,
            scene_cut_threshold: 0.24,
            max_distance: 0,
            decay: 1.,
            search_radius: 12,
            window_radius: 3,
            refinements: 2,
            consistency: 1.5,
            color_tolerance: 0.2,
            workers: 0,
        }
    }
}

impl Settings {
    pub fn validate(&self) -> R<()> {
        self.correction.validate()?;
        for edit in self.keyframes.values() {
            edit.validate()?;
        }
        for (key, n) in [
            ("scene_cut_threshold", self.scene_cut_threshold),
            ("decay", self.decay),
            ("color_tolerance", self.color_tolerance),
        ] {
            if !(0.0..=1.0).contains(&n) {
                return Err(format!("{key} must be between zero and one"));
            }
        }
        if self.window_radius == 0 || self.search_radius == 0 {
            return Err("Motion search_radius and window_radius must be positive".into());
        }
        if !self.consistency.is_finite() || self.consistency < 0. {
            return Err("Flow consistency tolerance must be finite and nonnegative".into());
        }
        if self.cuts.contains(&0) {
            return Err("A cut must follow at least one frame".into());
        }
        Ok(())
    }

    fn reach(&self, count: usize) -> usize {
        if self.max_distance == 0 {
            count
        } else {
            count.min(self.max_distance)
        }
    }
}

#[derive(Default, Debug)]
pub struct Report {
    pub cuts: Vec<usize>,
    pub keyframes: Vec<usize>,
    pub propagated_frames: usize,
    pub changed_pixels: u64,
    pub flow_pairs: usize,
    pub workers: usize,
    pub workers_used: usize,
}

struct Engine<'a> {
    settings: &'a Settings,
    pool: ConversionSchedule,
    cancel: &'a AtomicBool,
    convolution: Option<&'a MotionConvolution<'a>>,
    width: usize,
    height: usize,
}

type Delta = [f32; 4]; // Premultiplied RGB residual and correspondence confidence.
type Field = Vec<Delta>;

impl Engine<'_> {
    fn check(&self) -> R<()> {
        if self.cancel.load(Ordering::Acquire) {
            Err("Keyframe restoration cancelled".into())
        } else {
            Ok(())
        }
    }

    fn picture(&self, picture: Picture) -> R<Picture> {
        self.check()?;
        if (picture.width() as usize, picture.height() as usize) != (self.width, self.height) {
            return Err("Source dimensions changed during restoration".into());
        }
        Ok(picture)
    }

    /// Each stripe owns its destination. Reassembly and any reduction use
    /// logical index order even when worker counts change.
    fn map<T: Send + Sync>(&self, count: usize, f: impl Fn(usize) -> T + Sync) -> R<Vec<T>> {
        self.check()?;
        let lanes = self.pool.workers.min(count);
        let stripes = self.pool.ordered(lanes, |lane| -> R<Vec<T>> {
            let base = count / lanes;
            let extra = count % lanes;
            let start = base * lane + lane.min(extra);
            let len = base + usize::from(lane < extra);
            let mut stripe = Vec::new();
            stripe.try_reserve_exact(len).map_err(|e| e.to_string())?;
            for i in start..start + len {
                self.check()?;
                stripe.push(f(i));
            }
            Ok(stripe)
        });
        if self.settings.workers != 0 && self.pool.observed_workers() < lanes {
            return Err(format!(
                "Could not start the requested {} CPU workers",
                self.settings.workers
            ));
        }
        let mut result = Vec::new();
        result.try_reserve_exact(count).map_err(|e| e.to_string())?;
        for stripe in stripes {
            result.extend(stripe?);
        }
        self.check()?;
        Ok(result)
    }

    fn cut(&self, a: &Picture, b: &Picture) -> R<bool> {
        // Maximum channel change catches chromatic cuts at equal luma.
        let rows = self.map(self.height, |row| {
            let start = row * self.width;
            let end = start + self.width;
            a.pixels()[start..end]
                .iter()
                .zip(&b.pixels()[start..end])
                .map(|(p, q)| {
                    u64::from(
                        p.r.abs_diff(q.r)
                            .max(p.g.abs_diff(q.g))
                            .max(p.b.abs_diff(q.b)),
                    )
                })
                .sum::<u64>()
        })?;
        let difference = rows.iter().sum::<u64>();
        Ok(difference != 0
            && difference as f64
                >= self.settings.scene_cut_threshold * 65535. * a.pixels().len() as f64)
    }

    fn correction(&self, picture: &Picture, edit: &Correction) -> R<Field> {
        let w = self.width;
        let [x0, y0, rw, rh] = edit.region.unwrap_or([0, 0, w, self.height]);
        self.map(picture.pixels().len(), |i| {
            let (x, y) = (i % w, i / w);
            let mut delta = [0., 0., 0., 1.];
            if x < x0 || x >= x0 + rw || y < y0 || y >= y0 + rh || edit.strength == 0. {
                return delta;
            }
            let mut channels = [[0u16; 9]; 3];
            for j in 0..9 {
                let col = (x + j % 3).saturating_sub(1).min(w - 1);
                let row = (y + j / 3).saturating_sub(1).min(self.height - 1);
                let c = picture.pixels()[row * w + col];
                channels[0][j] = c.r;
                channels[1][j] = c.g;
                channels[2][j] = c.b;
            }
            for (ch, samples) in channels.iter_mut().enumerate() {
                let orig = f64::from(samples[4]);
                // A median suppresses isolated specks. Sharpen only detail
                // remaining after cleanup, using a separable binomial blur.
                let blur = samples
                    .iter()
                    .zip([1, 2, 1, 2, 4, 2, 1, 2, 1])
                    .map(|(&v, k)| u32::from(v) * k)
                    .sum::<u32>() as f64
                    / 16.;
                let median = f64::from(*samples.select_nth_unstable(4).1);
                let clean = orig + (median - orig) * edit.denoise;
                let detail = clean - (blur + (clean - orig) * 0.25);
                let restored = (clean + detail * edit.sharpen).clamp(0., 65535.);
                let target = (restored - 32767.5) * edit.contrast
                    + 32767.5
                    + 65535. * (edit.brightness + edit.tint[ch]);
                delta[ch] = ((target.clamp(0., 65535.) - orig) * edit.strength) as f32;
            }
            delta
        })
    }

    fn apply(
        &self,
        picture: &Picture,
        left: Option<&Field>,
        right: Option<&Field>,
        fraction: f64,
        report: &mut Report,
    ) -> R<Picture> {
        let pixels = self.map(picture.pixels().len(), |i| {
            let p = picture.pixels()[i];
            let l = left.map_or([0.; 4], |v| v[i]);
            let r = right.map_or([0.; 4], |v| v[i]);
            // Use the other anchor when a correspondence is occluded.
            // Confidence still attenuates a lone uncertain correspondence.
            let mix = |ch: usize| {
                let (a, b) = if l[3] == 0. {
                    (0., 1.)
                } else if r[3] == 0. {
                    (1., 0.)
                } else {
                    (1. - fraction, fraction)
                };
                f64::from(l[ch]) * a + f64::from(r[ch]) * b
            };
            let channel =
                |v: u16, ch: usize| (f64::from(v) + mix(ch)).round().clamp(0., 65535.) as u16;
            Colour::new(channel(p.r, 0), channel(p.g, 1), channel(p.b, 2))
        })?;
        report.changed_pixels += pixels
            .iter()
            .zip(picture.pixels())
            .filter(|(a, b)| a != b)
            .count() as u64;
        Picture::with_alpha(
            picture.width(),
            picture.height(),
            pixels,
            picture.alpha().map(<[u16]>::to_vec),
        )
        .map_err(|e| e.to_string())
    }
}

// Store only the reverse pass for the current interval. A long shot never
// needs an entire sequence of dense fields in memory.
fn field_io<S: Read + Write + Seek>(
    file: &mut S,
    slot: usize,
    field: &mut [Delta],
    save: bool,
) -> R<()> {
    let offset = slot
        .checked_mul(field.len())
        .and_then(|n| n.checked_mul(16))
        .ok_or("Propagation interval exceeds file offsets")?;
    file.seek(SeekFrom::Start(offset as u64))
        .map_err(|e| e.to_string())?;
    let mut bytes = [0u8; 16384];
    for group in field.chunks_mut(bytes.len() / 16) {
        let data = &mut bytes[..group.len() * 16];
        if save {
            for (dst, &v) in data.chunks_exact_mut(4).zip(group.iter().flatten()) {
                dst.copy_from_slice(&v.to_le_bytes());
            }
            file.write_all(data).map_err(|e| e.to_string())?;
        } else {
            file.read_exact(data).map_err(|e| e.to_string())?;
            for (src, v) in data.chunks_exact(4).zip(group.iter_mut().flatten()) {
                *v = f32::from_le_bytes(src.try_into().unwrap());
            }
        }
    }
    Ok(())
}

/// Analyze original pictures, then emit exactly one result per source frame.
/// The seekable workspace is reused between keyframes. A client may back it
/// with a temporary file or an in-memory cursor. The callback receives the
/// original as well for precision-preserving output conversion.
pub fn restore(
    dimensions: (usize, usize),
    count: usize,
    settings: &Settings,
    cancel: &AtomicBool,
    scratch: &mut (impl Read + Write + Seek),
    read: impl FnMut(usize) -> R<Picture>,
    emit: impl FnMut(usize, &Picture, &Picture) -> R<()>,
) -> R<Report> {
    restore_with_convolution(
        dimensions, count, settings, cancel, scratch, None, read, emit,
    )
}

/// Restore pictures while optionally routing motion pyramid convolution
/// through a verified native accelerator. Failed or rejected device work
/// falls back to the deterministic multicore CPU kernel for that pass.
pub fn restore_with_convolution(
    dimensions: (usize, usize),
    count: usize,
    settings: &Settings,
    cancel: &AtomicBool,
    scratch: &mut (impl Read + Write + Seek),
    convolution: Option<&MotionConvolution<'_>>,
    mut read: impl FnMut(usize) -> R<Picture>,
    mut emit: impl FnMut(usize, &Picture, &Picture) -> R<()>,
) -> R<Report> {
    settings.validate()?;
    let (width, height) = dimensions;
    width
        .checked_mul(height)
        .filter(|&n| n > 0 && count > 0)
        .ok_or("No video pictures")?;
    for (&i, edit) in &settings.keyframes {
        if i >= count {
            return Err(format!("Keyframe {i} exceeds the {count} source frames"));
        }
        if let Some([x, y, w, h]) = edit.region {
            if x >= width || y >= height || w > width - x || h > height - y {
                return Err(format!(
                    "Keyframe {i} region exceeds {width} by {height} pixels"
                ));
            }
        }
    }
    if settings.correction.region.is_some() {
        return Err("Regions belong to individual keyframes".into());
    }
    if settings.cuts.last().is_some_and(|&i| i >= count) {
        return Err("Cut outside the source".into());
    }
    let workers = if settings.workers == 0 {
        crate::memory_budget::host_cpu_cores()
    } else {
        settings.workers
    };
    let engine = Engine {
        settings,
        cancel,
        convolution,
        width,
        height,
        pool: ConversionSchedule::new(workers, std::mem::size_of::<Colour>().saturating_mul(width)),
    };
    let mut report = Report {
        workers,
        ..Report::default()
    };
    let mut last = None;
    let mut shot_start = 0;
    for i in 0..count {
        engine.check()?;
        let current = engine.picture(read(i)?)?;
        if let Some(previous) = last {
            if settings.cuts.contains(&i) || engine.cut(&previous, &current)? {
                report.cuts.push(i);
                shot_start = i;
            }
        }
        if settings.keyframes.contains_key(&i)
            || (settings.interval > 0 && (i - shot_start) % settings.interval == 0)
            || (i == shot_start && settings.keyframes.is_empty())
        {
            report.keyframes.push(i);
        }
        last = Some(current);
    }
    drop(last);
    let forward = matches!(
        settings.propagation,
        Propagation::Forward | Propagation::Bidirectional
    );
    let backward = matches!(
        settings.propagation,
        Propagation::Backward | Propagation::Bidirectional
    );
    let mut start = 0;
    let mut anchor = 0;
    for shot in 0..=report.cuts.len() {
        let end = report.cuts.get(shot).copied().unwrap_or(count);
        let mut left = None;
        let mut previous = None;
        let mut residual = None;
        while start < end {
            let next = report.keyframes.get(anchor).copied().filter(|&i| i < end);
            let stop = next.unwrap_or(end);
            let reach = settings.reach(stop - start);
            let reverse_start = if backward && next.is_some() {
                stop - reach
            } else {
                stop
            };
            let mut reverse = Vec::new();
            if reverse_start < stop {
                let mut from = engine.picture(read(stop)?)?;
                reverse = engine.correction(
                    &from,
                    settings
                        .keyframes
                        .get(&stop)
                        .unwrap_or(&settings.correction),
                )?;
                for i in (reverse_start..stop).rev() {
                    let to = engine.picture(read(i)?)?;
                    reverse = engine.transport(&from, &to, &reverse)?;
                    report.flow_pairs += 1;
                    field_io(scratch, i - reverse_start, &mut reverse, true)?;
                    from = to;
                }
            }
            for i in start..stop {
                engine.check()?;
                let source = engine.picture(read(i)?)?;
                if forward && left.is_some() && i - start < reach {
                    residual = Some(engine.transport(
                        previous.as_ref().unwrap(),
                        &source,
                        residual.as_ref().unwrap(),
                    )?);
                    report.flow_pairs += 1;
                } else {
                    residual = None;
                }
                let right = if i >= reverse_start {
                    field_io(scratch, i - reverse_start, &mut reverse, false)?;
                    Some(&reverse)
                } else {
                    None
                };
                if residual.is_some() || right.is_some() {
                    let fraction = left.map_or(1., |k| (i - k) as f64 / (stop - k) as f64);
                    let out =
                        engine.apply(&source, residual.as_ref(), right, fraction, &mut report)?;
                    report.propagated_frames += 1;
                    emit(i, &source, &out)?;
                } else {
                    emit(i, &source, &source)?;
                }
                previous = Some(source);
            }
            if let Some(k) = next {
                let source = engine.picture(read(k)?)?;
                let field = engine.correction(
                    &source,
                    settings.keyframes.get(&k).unwrap_or(&settings.correction),
                )?;
                let out = engine.apply(&source, Some(&field), None, 0., &mut report)?;
                emit(k, &source, &out)?;
                residual = Some(field);
                left = Some(k);
                previous = Some(source);
                anchor += 1;
                start = k + 1;
            } else {
                start = end;
            }
        }
    }
    engine.check()?;
    report.workers_used = engine.pool.observed_workers();
    Ok(report)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;

    fn solid(value: u16) -> Picture {
        Picture::solid(32, 24, Colour::new(value, value, value))
    }

    fn run(frames: &[Picture], settings: &Settings) -> R<(Report, Vec<Picture>)> {
        let mut output = Vec::new();
        let report = restore(
            (32, 24),
            frames.len(),
            settings,
            &AtomicBool::new(false),
            &mut Cursor::new(Vec::new()),
            |i| Ok(frames[i].clone()),
            |i, _, out| {
                assert_eq!(output.len(), i);
                output.push(out.clone());
                Ok(())
            },
        )?;
        Ok((report, output))
    }

    fn tint(value: f64) -> Correction {
        Correction {
            tint: [value, 0., 0.],
            denoise: 0.,
            sharpen: 0.,
            ..Correction::default()
        }
    }

    #[test]
    fn motion_follows_a_local_correction_both_ways_and_stops_at_a_cut() {
        let mut frames = Vec::new();
        for i in 0..5 {
            let mut p = solid(5000);
            for y in 6..18 {
                for x in 0..10 {
                    let v = 20000 + ((x * 7411 + y * 3209 + x * y * 5321) % 20000) as u16;
                    p.set(4 + 2 * i + x, y, Colour::new(v, v, v));
                }
            }
            frames.push(p);
        }
        frames.push(solid(55000));
        let mut s = Settings {
            workers: 3,
            ..Settings::default()
        };
        s.keyframes.insert(
            2,
            Correction {
                region: Some([10, 9, 4, 5]),
                ..tint(0.25)
            },
        );
        let (report, out) = run(&frames, &s).unwrap();
        assert_eq!(report.cuts, [5]);
        assert_eq!(report.keyframes, [2]);
        assert_eq!(report.propagated_frames, 4);
        assert_eq!(report.flow_pairs, 4);
        for i in 0..5 {
            let x = 7 + 2 * i;
            let index = 11 * 32 + x;
            assert!(
                out[i].pixels()[index].r > frames[i].pixels()[index].r + 10000,
                "frame {i}"
            );
            assert_eq!(out[i].pixels()[index].g, frames[i].pixels()[index].g);
        }
        assert_eq!(
            frames[4].pixels()[11 * 32 + 11],
            out[4].pixels()[11 * 32 + 11]
        );
        assert_eq!(out[5], frames[5]);
        s.workers = 1;
        assert_eq!(run(&frames, &s).unwrap().1, out);
    }

    #[test]
    fn supplied_motion_convolution_runs_for_pyramid_levels_and_matches_cpu() {
        let mut frames = Vec::new();
        for shift in 0..2 {
            let mut picture = solid(18000);
            for y in 7..18 {
                for x in 4..20 {
                    let value = (12000 + (x * 811 + y * 1493 + x * y * 131) % 35000) as u16;
                    picture.set(x + shift, y, Colour::new(value, value, value));
                }
            }
            frames.push(picture);
        }
        let mut settings = Settings {
            workers: 2,
            ..Settings::default()
        };
        settings.keyframes.insert(0, tint(0.2));
        let expected = run(&frames, &settings).unwrap();
        let calls = std::sync::atomic::AtomicUsize::new(0);
        let convolution = |input: &[f32], width: usize, height: usize, kernel: &[f32; 9]| {
            calls.fetch_add(1, Ordering::Relaxed);
            let mut output = vec![0.0; input.len()];
            for y in 0..height {
                for x in 0..width {
                    let mut sum = 0.0;
                    for ky in 0..3 {
                        for kx in 0..3 {
                            let sx = x as isize + kx as isize - 1;
                            let sy = y as isize + ky as isize - 1;
                            if sx >= 0 && sy >= 0 && sx < width as isize && sy < height as isize {
                                sum +=
                                    input[sy as usize * width + sx as usize] * kernel[ky * 3 + kx];
                            }
                        }
                    }
                    output[y * width + x] = sum;
                }
            }
            Some(output)
        };
        let mut actual = Vec::new();
        let report = restore_with_convolution(
            (32, 24),
            frames.len(),
            &settings,
            &AtomicBool::new(false),
            &mut Cursor::new(Vec::new()),
            Some(&convolution),
            |i| Ok(frames[i].clone()),
            |i, _, output| {
                assert_eq!(actual.len(), i);
                actual.push(output.clone());
                Ok(())
            },
        )
        .unwrap();
        assert!(calls.load(Ordering::Relaxed) > 0);
        assert!(report.flow_pairs > 0);
        assert_eq!(actual, expected.1);
    }

    #[test]
    fn keyframe_interpolation_and_direction_respect_limits_and_manual_cuts() {
        let frames = vec![solid(20000); 7];
        let mut s = Settings {
            workers: 2,
            ..Settings::default()
        };
        s.keyframes.insert(1, tint(0.25));
        s.keyframes.insert(5, tint(-0.25));
        let (_, out) = run(&frames, &s).unwrap();
        assert_eq!(out[3], frames[3]);
        assert_eq!(out[2].pixels()[0].r, 28192);
        assert_eq!(out[4].pixels()[0].r, 11808);
        assert_eq!(out[0], out[1]);
        assert_eq!(out[5], out[6]);
        s.propagation = Propagation::Forward;
        s.max_distance = 1;
        s.decay = 0.5;
        let (_, out) = run(&frames, &s).unwrap();
        assert_eq!(out[0], frames[0]);
        assert_eq!(out[2].pixels()[0].r, 28192);
        assert_eq!(out[3], frames[3]);
        s.cuts.insert(2);
        s.propagation = Propagation::Backward;
        s.max_distance = 0;
        let (_, out) = run(&frames, &s).unwrap();
        assert_eq!(out[0].pixels()[0].r, 28192);
        assert_eq!(out[6], frames[6]);
        s.propagation = Propagation::None;
        let (report, out) = run(&frames, &s).unwrap();
        assert_eq!(report.flow_pairs, 0);
        assert_eq!(out[2], frames[2]);
        assert_ne!(out[1], frames[1]);
    }

    #[test]
    fn automatic_shot_starts_and_intervals_restart_without_leaking_edits() {
        let mut s = Settings {
            workers: 2,
            interval: 3,
            ..Settings::default()
        };
        let mut frames = vec![solid(20000); 9];
        s.cuts.insert(4);
        frames[0].set(4, 4, Colour::new(65535, 65535, 65535));
        let (report, output) = run(&frames, &s).unwrap();
        assert_eq!(report.keyframes, [0, 3, 4, 7]);
        assert!(output[0].pixel(4, 4).unwrap().r < 40000);
        assert_eq!(output[1], frames[1]); // the speck disappeared
        s.keyframes.insert(3, tint(0.4));
        s.interval = 0;
        let (_, out) = run(&frames, &s).unwrap();
        assert_eq!(out[4..], frames[4..]);
    }

    #[test]
    fn explicit_pool_allocation_failure_is_reported_without_a_serial_substitute() {
        let s = Settings {
            workers: usize::MAX,
            ..Settings::default()
        };
        assert!(run(&[solid(3000)], &s).unwrap_err().contains("CPU workers"));
    }

    #[test]
    fn cancellation_during_delivery_stops_before_the_next_frame() {
        let stop = AtomicBool::new(false);
        let mut delivered = Vec::new();
        let result = restore(
            (32, 24),
            5,
            &Settings {
                workers: 2,
                ..Settings::default()
            },
            &stop,
            &mut Cursor::new(Vec::new()),
            |_| Ok(solid(10000)),
            |i, _, _| {
                delivered.push(i);
                stop.store(true, Ordering::Release);
                Ok(())
            },
        );
        assert!(result.unwrap_err().contains("cancelled"));
        assert_eq!(delivered, [0]);
    }

    #[test]
    fn invalid_keys_regions_and_cancellation_are_local_errors() {
        let frames = [solid(20000)];
        let mut s = Settings::default();
        s.keyframes.insert(1, tint(0.));
        assert!(run(&frames, &s).is_err());
        s.keyframes.clear();
        s.keyframes.insert(
            0,
            Correction {
                region: Some([1, 0, usize::MAX, 1]),
                ..tint(0.)
            },
        );
        assert!(run(&frames, &s).is_err());
        s.keyframes.clear();
        assert!(restore(
            (32, 24),
            1,
            &s,
            &AtomicBool::new(true),
            &mut Cursor::new(Vec::new()),
            |_| panic!("cancelled before decode"),
            |_, _, _| panic!("cancelled before output")
        )
        .is_err());
    }
}
