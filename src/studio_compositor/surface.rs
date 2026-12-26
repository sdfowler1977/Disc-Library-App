//! Straight RGBA in the source component space. Keep samples in floating
//! point through filters and composition. Resampling accumulates associated
//! colour and coverage separately, including at transparent edges.
use super::{
    blend_channel, key_channel, rotate_hue, BlendMode, Filter, Frame, Pad, Rect, Rgb, Transform, R,
};
use crate::memory_budget::WorkingSet;
use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::thread;

pub type Pixel = [f32; 4];

/// Each job owns its cancellation state. A stop request for one output
/// never changes the next job or another live session.
pub struct Render<'a> {
    stop: Option<&'a Path>,
    cancelled: AtomicBool,
    cores: usize,
    peak_workers: AtomicUsize,
}

static HELPERS: AtomicUsize = AtomicUsize::new(0);

struct Slots(usize);
impl Drop for Slots {
    fn drop(&mut self) {
        HELPERS.fetch_sub(self.0, Ordering::AcqRel);
    }
}

impl<'a> Render<'a> {
    pub fn new(stop: Option<&'a Path>) -> Self {
        Self {
            stop,
            cancelled: AtomicBool::new(false),
            cores: thread::available_parallelism().map_or(1, usize::from),
            peak_workers: AtomicUsize::new(1),
        }
    }

    pub fn cancel(&self) {
        self.cancelled.store(true, Ordering::Release);
    }

    pub fn check(&self) -> R<()> {
        if let Some(path) = self.stop {
            if path
                .try_exists()
                .map_err(|e| format!("Cannot check cancellation: {e}"))?
            {
                self.cancel();
            }
        }
        if self.cancelled.load(Ordering::Acquire) {
            Err("Compositor render cancelled".into())
        } else {
            Ok(())
        }
    }

    pub fn workers(&self) -> usize {
        self.peak_workers.load(Ordering::Relaxed)
    }

    // Every worker has a disjoint part of the same backing, and every layer
    // finishes before the next starts. Concurrent sessions share helper slots.
    pub fn tiles<T: Send>(&self, data: &mut [T], f: impl Fn(usize, &mut T) + Sync) -> R<()> {
        self.check()?;
        if data.is_empty() {
            return Ok(());
        }
        let mut used = HELPERS.load(Ordering::Acquire);
        let slots = loop {
            let extra = self.cores.saturating_sub(1 + used).min(data.len() - 1);
            match HELPERS.compare_exchange_weak(
                used,
                used + extra,
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => break Slots(extra),
                Err(actual) => used = actual,
            }
        };
        let workers = slots.0 + 1;
        let run = |start: usize, slice: &mut [T]| -> R<()> {
            for (tile, items) in slice.chunks_mut(4096).enumerate() {
                self.check()?;
                for (i, item) in items.iter_mut().enumerate() {
                    f(start + tile * 4096 + i, item);
                }
            }
            Ok(())
        };
        thread::scope(|scope| -> R<()> {
            let mut handles = Vec::new();
            handles
                .try_reserve_exact(slots.0)
                .map_err(|e| e.to_string())?;
            let mut tail = data;
            for left in (2..=workers).rev() {
                let n = tail.len() / left;
                let (rest, part) = tail.split_at_mut(tail.len() - n);
                let offset = rest.len();
                let job = &run;
                handles.push(
                    thread::Builder::new()
                        .spawn_scoped(scope, move || job(offset, part))
                        .map_err(|e| format!("Cannot start a compositor worker: {e}"))?,
                );
                tail = rest;
            }
            run(0, tail)?;
            for handle in handles {
                handle
                    .join()
                    .map_err(|_| "Compositor worker interrupted")??;
            }
            self.peak_workers.fetch_max(workers, Ordering::Relaxed);
            Ok(())
        })
    }
}

pub struct Surface {
    pub width: u32,
    pub height: u32,
    pub pixels: Vec<Pixel>,
    _memory: WorkingSet,
}

pub fn rgba(c: Rgb) -> Pixel {
    [c.r, c.g, c.b, 1.]
}

fn rgb(p: Pixel) -> Rgb {
    Rgb::new(p[0], p[1], p[2])
}

impl Surface {
    pub fn new(work: &Render, width: u32, height: u32, color: Pixel) -> R<Self> {
        work.check()?;
        if width == 0 || height == 0 || width > i32::MAX as u32 || height > i32::MAX as u32 {
            return Err("Invalid compositor surface extent".into());
        }
        let len = (width as usize)
            .checked_mul(height as usize)
            .ok_or("Surface extent overflow")?;
        let bytes = len
            .checked_mul(size_of::<Pixel>())
            .ok_or("Surface byte count overflow")?;
        let memory = WorkingSet::reserve(bytes)?;
        let mut pixels = Vec::new();
        pixels
            .try_reserve_exact(len)
            .map_err(|e| format!("Cannot allocate {bytes} compositor bytes: {e}"))?;
        while pixels.len() < len {
            work.check()?;
            pixels.resize((pixels.len() + 65536).min(len), color);
        }
        Ok(Self {
            width,
            height,
            pixels,
            _memory: memory,
        })
    }

    pub fn from_frame(work: &Render, frame: &Frame) -> R<Self> {
        let w = frame.width;
        let mut out = Self::new(work, w, frame.height, [0.; 4])?;
        if frame.data.len() != frame.format.byte_len(w, frame.height) {
            return Err("Frame pixel count mismatch".into());
        }
        work.tiles(&mut out.pixels, |i, p| {
            let pixel = frame
                .pixel((i % w as usize) as u32, (i / w as usize) as u32)
                .expect("coordinates within checked frame");
            *p = pixel.map(|c| c as f32 / 255.);
        })?;
        Ok(out)
    }

    pub fn bytes(&self, work: &Render, bgra: bool) -> R<Vec<u8>> {
        let len = self
            .pixels
            .len()
            .checked_mul(4)
            .ok_or("Image byte count overflow")?;
        let _memory = WorkingSet::reserve(len)?;
        let mut out = Vec::new();
        out.try_reserve_exact(len)
            .map_err(|e| format!("Cannot allocate output frame: {e}"))?;
        out.resize(len, 0);
        work.tiles(out.as_chunks_mut::<4>().0, |i, p| {
            *p = self.pixels[i].map(|v| (v.clamp(0., 1.) * 255.).round() as u8);
            if bgra {
                p.swap(0, 2);
            }
        })?;
        Ok(out)
    }

    fn at(&self, x: usize, y: usize) -> Pixel {
        self.pixels[y * self.width as usize + x]
    }

    fn sample(&self, x: f64, y: f64, cubic: bool) -> Pixel {
        let x0 = x.floor() as i64;
        let y0 = y.floor() as i64;
        let weight = |t: f32| {
            let t = t.abs();
            if !cubic {
                (1. - t).max(0.)
            } else if t < 1. {
                (1.5 * t - 2.5) * t * t + 1.
            } else if t < 2. {
                ((-0.5 * t + 2.5) * t - 4.) * t + 2.
            } else {
                0.
            }
        };
        let range = if cubic { -1..=2 } else { 0..=1 };
        let mut sum = [0.; 4];
        for dy in range.clone() {
            let sy = (y0 + dy).clamp(0, self.height as i64 - 1) as usize;
            let wy = weight((y - (y0 + dy) as f64) as f32);
            for dx in range.clone() {
                let sx = (x0 + dx).clamp(0, self.width as i64 - 1) as usize;
                let p = self.at(sx, sy);
                let a = p[3] * wy * weight((x - (x0 + dx) as f64) as f32);
                for c in 0..3 {
                    sum[c] += p[c] * a;
                }
                sum[3] += a;
            }
        }
        if sum[3] <= 0. {
            return [0.; 4];
        }
        for c in 0..3 {
            sum[c] = (sum[c] / sum[3]).clamp(0., 1.);
        }
        sum[3] = sum[3].min(1.);
        sum
    }

    fn mapped(
        &self,
        work: &Render,
        w: u32,
        h: u32,
        map: impl Fn(usize, usize) -> Pixel + Sync,
    ) -> R<Self> {
        let mut out = Self::new(work, w, h, [0.; 4])?;
        work.tiles(&mut out.pixels, |i, p| {
            *p = map(i % w as usize, i / w as usize)
        })?;
        Ok(out)
    }

    pub fn resize(&mut self, work: &Render, w: u32, h: u32) -> R<()> {
        if (w, h) == (self.width, self.height) {
            return Ok(());
        }
        *self = self.mapped(work, w, h, |x, y| {
            self.sample(
                (x as f64 + 0.5) * self.width as f64 / w as f64 - 0.5,
                (y as f64 + 0.5) * self.height as f64 / h as f64 - 0.5,
                false,
            )
        })?;
        Ok(())
    }

    /// Fit or fill a live layer with bicubic sampling, clipping at the
    /// destination instead of materializing a potentially huge overscan.
    pub fn fit(&mut self, work: &Render, w: u32, h: u32, fill: bool) -> R<()> {
        if (w, h) == (self.width, self.height) {
            return Ok(());
        }
        let (sx, sy) = (w as f64 / self.width as f64, h as f64 / self.height as f64);
        let scale = if fill { sx.max(sy) } else { sx.min(sy) };
        let extent = |n: u32| {
            let size = n as f64 * scale;
            if fill {
                size.ceil()
            } else {
                size.round().max(1.)
            }
        };
        let (nw, nh) = (extent(self.width), extent(self.height));
        let (dx, dy) = (
            ((w as f64 - nw) * 0.5).trunc(),
            ((h as f64 - nh) * 0.5).trunc(),
        );
        *self = self.mapped(work, w, h, |x, y| {
            let (x, y) = (x as f64 - dx, y as f64 - dy);
            if x < 0. || y < 0. || x >= nw || y >= nh {
                return rgba(Rgb::BLACK);
            }
            self.sample(
                (x + 0.5) * self.width as f64 / nw - 0.5,
                (y + 0.5) * self.height as f64 / nh - 0.5,
                true,
            )
        })?;
        Ok(())
    }

    pub fn rotate(&mut self, work: &Render, degrees: f32) -> R<()> {
        if degrees == 0. {
            return Ok(());
        }
        if !degrees.is_finite() {
            return Err("Invalid layer rotation".into());
        }
        let (sin, cos) = (degrees as f64).to_radians().sin_cos();
        let (cx, cy) = (
            (self.width as f64 - 1.) / 2.,
            (self.height as f64 - 1.) / 2.,
        );
        *self = self.mapped(work, self.width, self.height, |x, y| {
            let (dx, dy) = (x as f64 - cx, y as f64 - cy);
            let (sx, sy) = (cx + dx * cos + dy * sin, cy - dx * sin + dy * cos);
            if sx < -0.5
                || sy < -0.5
                || sx > self.width as f64 - 0.5
                || sy > self.height as f64 - 0.5
            {
                [0.; 4]
            } else {
                self.sample(sx, sy, false)
            }
        })?;
        Ok(())
    }

    fn crop_pad(
        &mut self,
        work: &Render,
        crop: Option<Rect>,
        pad: Option<Pad>,
        fill: Rgb,
    ) -> R<()> {
        if crop.is_none() && pad.is_none() {
            return Ok(());
        }
        let r = crop.unwrap_or(Rect::new(0, 0, self.width, self.height));
        if r.x < 0
            || r.y < 0
            || r.width == 0
            || r.height == 0
            || r.x as u64 + r.width as u64 > self.width as u64
            || r.y as u64 + r.height as u64 > self.height as u64
        {
            return Err("Invalid crop rectangle".into());
        }
        let pad = pad.unwrap_or_default();
        let extent = |n: u32, a, b| {
            n.checked_add(a)
                .and_then(|n| n.checked_add(b))
                .ok_or("Padding overflow")
        };
        let w = extent(r.width, pad.left, pad.right)?;
        let h = extent(r.height, pad.top, pad.bottom)?;
        *self = self.mapped(work, w, h, |x, y| {
            let x = x.wrapping_sub(pad.left as usize);
            let y = y.wrapping_sub(pad.top as usize);
            if x >= r.width as usize || y >= r.height as usize {
                rgba(fill)
            } else {
                self.at(x + r.x as usize, y + r.y as usize)
            }
        })?;
        Ok(())
    }

    pub fn transform(&mut self, work: &Render, t: &Transform) -> R<()> {
        self.crop_pad(work, t.crop, t.pad, Rgb::BLACK)?;
        let extent = |n: u32, s: f32| {
            let scaled = (n as f64 * s as f64).round();
            if s <= 0. || !scaled.is_finite() || scaled > i32::MAX as f64 {
                Err("Invalid scale of a source")
            } else {
                Ok((scaled as u32).max(1))
            }
        };
        self.resize(
            work,
            extent(self.width, t.scale.x)?,
            extent(self.height, t.scale.y)?,
        )?;
        self.rotate(work, t.rotation_degrees)
    }

    pub fn filters(&mut self, work: &Render, chain: &[Filter]) -> R<()> {
        for filter in chain {
            match *filter {
                Filter::CropPad { crop, pad, fill } => self.crop_pad(work, crop, pad, fill)?,
                Filter::Scale { width, height } => self.resize(work, width, height)?,
                Filter::Sharpen { amount } => {
                    *self = self.mapped(work, self.width, self.height, |x, y| {
                        let mut p = self.at(x, y);
                        if x > 0
                            && y > 0
                            && x + 1 < self.width as usize
                            && y + 1 < self.height as usize
                        {
                            let mut blur = [0.; 3];
                            for j in 0..3 {
                                for i in 0..3 {
                                    let q = self.at(x + i - 1, y + j - 1);
                                    let weight = [1., 2., 1.][i] * [1., 2., 1.][j] / 16.;
                                    for c in 0..3 {
                                        blur[c] += q[c] * weight;
                                    }
                                }
                            }
                            for c in 0..3 {
                                p[c] = (p[c] + amount * (p[c] - blur[c])).clamp(0., 1.);
                            }
                        }
                        p
                    })?;
                }
                _ => work.tiles(&mut self.pixels, |_, p| filter_pixel(p, filter))?,
            }
        }
        Ok(())
    }

    pub fn blend(
        &mut self,
        work: &Render,
        src: &Self,
        x: i64,
        y: i64,
        mode: BlendMode,
        opacity: f32,
    ) -> R<()> {
        let width = self.width as usize;
        if !(0.0..=1.0).contains(&opacity) {
            return Err("Invalid layer opacity".into());
        }
        work.tiles(&mut self.pixels, |i, dst| {
            let sx = (i % width) as i64 - x;
            let sy = (i / width) as i64 - y;
            if sx < 0 || sy < 0 || sx >= src.width as i64 || sy >= src.height as i64 {
                return;
            }
            let p = src.at(sx as usize, sy as usize);
            let a = p[3] * opacity;
            if a == 0. {
                return;
            }
            if a == 1. && mode == BlendMode::Normal {
                *dst = p;
                return;
            }
            let b = dst[3];
            let alpha = a + b * (1. - a);
            if alpha <= 0. {
                *dst = [0.; 4];
                return;
            }
            for c in 0..3 {
                let mix = blend_channel(mode, dst[c], p[c]);
                dst[c] = (a * p[c] * (1. - b) + b * dst[c] * (1. - a) + a * b * mix) / alpha;
            }
            dst[3] = alpha;
        })
    }
}

fn ramp(value: f32, low: f32, high: f32) -> f32 {
    if value <= low {
        0.
    } else if value >= high {
        1.
    } else {
        (value - low) / (high - low)
    }
}

fn filter_pixel(p: &mut Pixel, filter: &Filter) {
    match *filter {
        Filter::LumaKey { low, high } => {
            p[3] *= ramp(rgb(*p).luma(), low.clamp(0., 1.), high.clamp(0., 1.))
        }
        Filter::ChromaKey {
            key,
            similarity,
            smoothness,
            spill,
        } => {
            let (_, cb, cr) = rgb(*p).ycbcr();
            let (_, kb, kr) = key.ycbcr();
            let span = (kb - 0.5).hypot(kr - 0.5);
            let distance = (cb - kb).hypot(cr - kr) / if span > 1e-6 { span } else { 1. };
            let low = similarity.clamp(0., 1.);
            let keep = ramp(distance, low, low + smoothness.clamp(0., 1.));
            p[3] *= keep;
            let c = key_channel(key);
            let excess = (p[c] - p[(c + 1) % 3].max(p[(c + 2) % 3])).max(0.);
            p[c] -= excess * (spill * (1. - keep) * excess).clamp(0., 1.);
        }
        Filter::ColorCorrection {
            brightness,
            contrast,
            saturation,
            gamma,
            hue_degrees,
        } => {
            for v in &mut p[..3] {
                *v = (((*v + brightness * 0.5).clamp(0., 1.) - 0.5) * contrast + 0.5).clamp(0., 1.);
            }
            let y = rgb(*p).luma();
            for v in &mut p[..3] {
                *v = (y + (*v - y) * saturation).clamp(0., 1.);
                if gamma.abs() >= 1e-6 {
                    *v = v.powf(1. / gamma).clamp(0., 1.);
                }
            }
            if hue_degrees % 360. != 0. {
                let c = rotate_hue(rgb(*p), hue_degrees);
                p[..3].copy_from_slice(&[c.r, c.g, c.b]);
            }
        }
        Filter::Lut3d { ref lut } => {
            let mapped = lut.apply([p[0], p[1], p[2]]);
            p[..3].copy_from_slice(&mapped);
        }
        _ => unreachable!("spatial filters use a separate destination"),
    }
}

use super::{Scene, Source, SourceContent};
use std::collections::{BTreeMap, BTreeSet};

/// Resolve the selected object once. The explicit stack avoids recursive
/// stack growth on deeply nested scenes. Only frames actually requested by
/// this traversal contribute to the missing list.
pub fn compose(
    work: &Render,
    scenes: &[Scene],
    root: usize,
    width: u32,
    height: u32,
    transparent: bool,
    mut resolve: impl FnMut(&Source) -> R<Option<Surface>>,
) -> R<(Surface, Vec<String>)> {
    let mut ids = BTreeMap::new();
    for (i, scene) in scenes.iter().enumerate() {
        if scene.id.trim().is_empty() || ids.insert(scene.id.as_str(), i).is_some() {
            return Err(format!("Duplicate or empty scene id {:?}", scene.id));
        }
        let mut sources = BTreeSet::new();
        for source in &scene.sources {
            if source.id.trim().is_empty() || !sources.insert(&source.id) {
                return Err(format!(
                    "Duplicate or empty source id {:?} in scene {:?}",
                    source.id, scene.id
                ));
            }
        }
    }
    let clear = if transparent {
        [0.; 4]
    } else {
        rgba(Rgb::BLACK)
    };
    let mut stack = Vec::new();
    stack
        .try_reserve_exact(scenes.len())
        .map_err(|e| e.to_string())?;
    let mut missing = Vec::new();
    let mut active = BTreeSet::new();
    let mut index = root;
    let mut next = 0;
    let mut canvas = Surface::new(work, width, height, clear)?;
    active.insert(root);
    loop {
        work.check()?;
        let scene = scenes.get(index).ok_or("No such scene")?;
        let (source, mut layer) = if let Some(s) = scene.sources.get(next) {
            next += 1;
            if !s.visible || s.opacity == 0. {
                continue;
            }
            let layer = match &s.content {
                SourceContent::Color(c) => Surface::new(work, width, height, rgba(*c))?,
                SourceContent::External => match resolve(s)? {
                    Some(p) => p,
                    None => {
                        if !missing.contains(&s.id) {
                            missing.push(s.id.clone());
                        }
                        continue;
                    }
                },
                SourceContent::Scene(child) => {
                    let target = *ids
                        .get(child.as_str())
                        .ok_or_else(|| format!("Missing nested scene {child}"))?;
                    if !active.insert(target) {
                        return Err(format!("The scene {child} holds itself"));
                    }
                    stack.push((index, next, canvas, s));
                    index = target;
                    next = 0;
                    canvas = Surface::new(work, width, height, clear)?;
                    continue;
                }
            };
            (s, layer)
        } else {
            active.remove(&index);
            let Some((parent, cursor, outer, s)) = stack.pop() else {
                return Ok((canvas, missing));
            };
            index = parent;
            next = cursor;
            (s, std::mem::replace(&mut canvas, outer))
        };
        layer.filters(work, &source.filters)?;
        layer.transform(work, &source.transform)?;
        let t = source.transform;
        let (dx, dy) = t
            .bounds
            .offset((width, height), (layer.width, layer.height));
        let offset = |a: i32, b: f32| i64::from(a) + i64::from(b.round() as i32);
        canvas.blend(
            work,
            &layer,
            offset(dx, t.position.x),
            offset(dy, t.position.y),
            source.blend_mode,
            source.opacity,
        )?;
    }
}
