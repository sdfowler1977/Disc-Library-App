//! Field artifact maps in presentation order. The caller supplies full-resolution
//! luma, scaled to 0..=65535, and the source time base. No decoder, UI or file
//! format participates in the pixel tests.
use std::sync::{mpsc, Arc};

type R<T> = Result<T, String>;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Artifact {
    Combing,
    BlendedFields,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Region {
    pub x: usize,
    pub y: usize,
    pub width: usize,
    pub height: usize,
}

impl Region {
    fn near(self, other: Self, radius: usize) -> bool {
        self.x <= (other.x + other.width - 1).saturating_add(radius)
            && other.x <= (self.x + self.width - 1).saturating_add(radius)
            && self.y <= (other.y + other.height - 1).saturating_add(radius)
            && other.y <= (self.y + self.height - 1).saturating_add(radius)
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Finding {
    pub artifact: Artifact,
    pub region: Region,
    pub pixels: usize,
    pub peak_contrast: u16,
    /// Inclusive frame indices of the continuous spatially matching run.
    pub first: usize,
    pub last: usize,
}

#[derive(Clone, Copy, Debug)]
pub struct Detector {
    pub region: Region,
    pub sensitivity: f64,
    /// Fraction of the signal range. Zero includes stationary comb patterns.
    pub motion_threshold: f64,
    pub min_pixels: usize,
    pub tracking_radius: usize,
    pub min_duration_ms: u64,
    pub workers: usize,
    /// None selects both families.
    pub only: Option<Artifact>,
}

#[derive(Clone)]
struct Window {
    previous: Option<Arc<Vec<u16>>>,
    current: Arc<Vec<u16>>,
    next: Option<Arc<Vec<u16>>>,
}

#[derive(Clone, Copy)]
struct Kernel {
    width: usize,
    detector: Detector,
    threshold: i32,
    motion: i32,
}

// Kind and supporting evidence are separate. An intermediate pixel only
// counts as a blend if its connected patch also contains a displaced edge.
#[derive(Clone, Copy, Default)]
struct Mark {
    kind: Option<Artifact>,
    support: u8,
    contrast: u16,
}

const PREVIOUS_EDGE: u8 = 1;
const NEXT_EDGE: u8 = 2;
const PREVIOUS_LEVEL: u8 = 4;
const NEXT_LEVEL: u8 = 8;

impl Kernel {
    fn mark(&self, window: &Window, index: usize) -> Mark {
        let r = self.detector.region;
        let x = index % r.width;
        let y = index / r.width;
        let i = (r.y + y) * self.width + r.x + x;
        let c = i32::from(window.current[i]);
        let delta = |plane: &Vec<u16>| i32::from(plane[i]) - c;
        let t = self.threshold;
        if self.detector.only != Some(Artifact::BlendedFields)
            && y >= 2
            && y + 2 < r.height
            && (self.motion == 0
                || window
                    .previous
                    .as_deref()
                    .is_some_and(|p| delta(p).abs() >= self.motion)
                || window
                    .next
                    .as_deref()
                    .is_some_and(|p| delta(p).abs() >= self.motion))
        {
            // The centre must be an extremum against BOTH opposite-field
            // neighbours. Two same-field residuals suppress isolated lines,
            // stair steps and static diagonal edges.
            let row = |k: usize| i32::from(window.current[i - 2 * self.width + k * self.width]);
            let up = c - row(1);
            let down = c - row(3);
            let contrast = up.abs().min(down.abs());
            if up.signum() == down.signum()
                && contrast >= t
                && (row(0) - c).abs() + (row(4) - c).abs() + (row(1) - row(3)).abs() < contrast
            {
                return Mark {
                    kind: Some(Artifact::Combing),
                    support: 0,
                    contrast: contrast as u16,
                };
            }
        }
        if self.detector.only == Some(Artifact::Combing) {
            return Mark::default();
        }
        let (Some(p), Some(n)) = (&window.previous, &window.next) else {
            return Mark::default();
        };
        let a = delta(p);
        let b = delta(n);
        let range = (a - b).abs();
        let weak = a.abs().min(b.abs());
        // Solve the two-exposure mixture locally. Both exposures must make
        // a visible contribution. A copied field has an endpoint weight.
        if a.signum() == b.signum()
            || weak < t
            || range < self.motion
            || f64::from(weak) < f64::from(range) * (0.4 - 0.32 * self.detector.sensitivity)
        {
            return Mark::default();
        }
        // A genuine ghost carries a displaced contour. At a contour the two
        // neighbours have different gradients and the middle picture fits
        // the same mixture on both sides. Reject global fades, linear pans
        // over a ramp, and isolated interpolation noise.
        let mut support = 0;
        let mut edge = |j: usize| {
            let gp = i32::from(p[j]) - i32::from(p[i]);
            let gn = i32::from(n[j]) - i32::from(n[i]);
            let gc = i32::from(window.current[j]) - c;
            if gc.abs() < t {
                return;
            }
            // In a sequence of consecutive blends, the ghost can move
            // farther than its width each frame. Both flanks of its
            // intermediate plateau should still reach the exposure levels.
            let tolerance = range / 16;
            if (gc - a).abs() <= tolerance {
                support |= PREVIOUS_LEVEL;
            }
            if (gc - b).abs() <= tolerance {
                support |= NEXT_LEVEL;
            }
            if (gp - gn).abs() < t || gp.abs().min(gn.abs()) > tolerance {
                return;
            }
            let residual = i64::from(gc) * i64::from(range)
                - i64::from(gp) * i64::from(b.abs())
                - i64::from(gn) * i64::from(a.abs());
            if residual.abs() <= i64::from(range) * i64::from(tolerance) {
                support |= if gp.abs() > gn.abs() {
                    PREVIOUS_EDGE
                } else {
                    NEXT_EDGE
                };
            }
        };
        if x > 0 {
            edge(i - 1);
        }
        if x + 1 < r.width {
            edge(i + 1);
        }
        if y > 0 {
            edge(i - self.width);
        }
        if y + 1 < r.height {
            edge(i + self.width);
        }
        Mark {
            kind: Some(Artifact::BlendedFields),
            support,
            contrast: range as u16,
        }
    }
}

fn check(cancel: &dyn Fn() -> bool) -> R<()> {
    if cancel() {
        Err("Combing detection cancelled".into())
    } else {
        Ok(())
    }
}

impl Detector {
    /// Scan each source picture once. Workers retain fixed, disjoint spans
    /// of the region. Joining in span order makes components independent of
    /// scheduler order and allows a component to cross any worker boundary.
    pub fn scan(
        self,
        size: (usize, usize),
        ticks: &[u64],
        timescale: u32,
        read: impl FnMut(usize) -> R<Vec<u16>>,
        cancel: &(dyn Fn() -> bool + Sync),
    ) -> R<Vec<Vec<Finding>>> {
        self.scan_budgeted(size, ticks, timescale, read, cancel, |_| Ok(()))
    }

    /// Admit the cumulative storage for region lists before retaining them.
    /// A single held exposure can span thousands of display timestamps.
    pub fn scan_budgeted(
        self,
        size: (usize, usize),
        ticks: &[u64],
        timescale: u32,
        mut read: impl FnMut(usize) -> R<Vec<u16>>,
        cancel: &(dyn Fn() -> bool + Sync),
        mut admit: impl FnMut(usize) -> R<()>,
    ) -> R<Vec<Vec<Finding>>> {
        let (width, height) = size;
        let pixels = width
            .checked_mul(height)
            .ok_or("Picture dimensions overflow")?;
        let r = self.region;
        if r.width == 0
            || r.height == 0
            || r.x >= width
            || r.y >= height
            || r.width > width - r.x
            || r.height > height - r.y
        {
            return Err(format!(
                "Analysis region is outside the {width} × {height} picture"
            ));
        }
        if self.workers == 0
            || self.min_pixels == 0
            || !(0.0..=1.0).contains(&self.sensitivity)
            || !(0.0..=1.0).contains(&self.motion_threshold)
        {
            return Err("Invalid field detector settings".into());
        }
        if timescale == 0 || ticks.len() < 2 || ticks.windows(2).any(|v| v[0] >= v[1]) {
            return Err("Expected increasing video presentation times and a final end time".into());
        }
        check(cancel)?;
        let area = r.width * r.height;
        let count = ticks.len() - 1;
        let kernel = Kernel {
            width,
            detector: self,
            threshold: ((2.0 + 64.0 * (1.0 - self.sensitivity).powi(2)) * 257.0).round() as i32,
            motion: (self.motion_threshold * 65535.0).ceil() as i32,
        };
        let mut load = |i| -> R<Arc<Vec<u16>>> {
            check(cancel)?;
            let plane = read(i)?;
            if plane.len() != pixels {
                return Err(format!("Luma dimensions changed at frame {i}"));
            }
            Ok(Arc::new(plane))
        };
        let mut frames = Vec::new();
        frames.try_reserve_exact(count).map_err(|e| e.to_string())?;
        std::thread::scope(|scope| -> R<()> {
            let mut pool = Vec::new();
            pool.try_reserve_exact(self.workers)
                .map_err(|e| e.to_string())?;
            for worker in 0..self.workers {
                check(cancel)?;
                let start = ((area as u128 * worker as u128) / self.workers as u128) as usize;
                let end = ((area as u128 * (worker + 1) as u128) / self.workers as u128) as usize;
                let (send, work) = mpsc::sync_channel::<Window>(1);
                let (done, recv) = mpsc::sync_channel(1);
                std::thread::Builder::new()
                    .spawn_scoped(scope, move || {
                        while let Ok(window) = work.recv() {
                            let result = (|| -> R<Vec<Mark>> {
                                let mut marks = Vec::new();
                                marks
                                    .try_reserve_exact(end - start)
                                    .map_err(|e| e.to_string())?;
                                for i in start..end {
                                    if i % r.width == 0 {
                                        check(cancel)?;
                                    }
                                    marks.push(kernel.mark(&window, i));
                                }
                                Ok(marks)
                            })();
                            if done.send(result).is_err() {
                                break;
                            }
                        }
                    })
                    .map_err(|e| format!("Cannot start field worker {}: {e}", worker + 1))?;
                pool.push((send, recv));
            }
            let mut previous = None;
            let mut current = load(0)?;
            let mut mask = Vec::new();
            mask.try_reserve_exact(area).map_err(|e| e.to_string())?;
            let mut frame = 0;
            let mut retained_bytes = 0usize;
            while frame < count {
                // A repeated exposure is a hold, not a new temporal
                // reference. Preserve each individual presentation time.
                let mut end = frame + 1;
                let mut next = None;
                while end < count {
                    let plane = load(end)?;
                    if !(r.y..r.y + r.height).all(|row| {
                        let start = row * width + r.x;
                        current[start..start + r.width] == plane[start..start + r.width]
                    }) {
                        next = Some(plane);
                        break;
                    }
                    end += 1;
                }
                let window = Window {
                    previous: previous.take(),
                    current: current.clone(),
                    next: next.clone(),
                };
                for (send, _) in &pool {
                    send.send(window.clone())
                        .map_err(|_| "Field worker stopped")?;
                }
                mask.clear();
                for (_, recv) in &pool {
                    mask.extend(recv.recv().map_err(|_| "Field worker stopped")??);
                }
                let mut hits = self.components(&mut mask, frame, cancel)?;
                for item in &mut hits {
                    item.last = end - 1;
                }
                if !hits.is_empty() {
                    let capacity = (end - frame - 1)
                        .checked_mul(hits.len())
                        .and_then(|copies| copies.checked_add(hits.capacity()))
                        .and_then(|slots| slots.checked_mul(std::mem::size_of::<Finding>()))
                        .ok_or("Region list size overflow")?;
                    retained_bytes = retained_bytes
                        .checked_add(capacity)
                        .ok_or("Region list size overflow")?;
                    admit(retained_bytes)?;
                }
                for _ in frame + 1..end {
                    check(cancel)?;
                    let mut copy = Vec::new();
                    copy.try_reserve_exact(hits.len())
                        .map_err(|e| e.to_string())?;
                    copy.extend_from_slice(&hits);
                    frames.push(copy);
                }
                frames.push(hits);
                frame = end;
                if let Some(next) = next {
                    previous = Some(current);
                    current = next;
                }
            }
            Ok(())
        })?;
        self.duration_filter(&mut frames, ticks, timescale, cancel)?;
        Ok(frames)
    }

    fn components(
        self,
        mask: &mut [Mark],
        frame: usize,
        cancel: &dyn Fn() -> bool,
    ) -> R<Vec<Finding>> {
        let region = self.region;
        let w = region.width;
        let mut stack = Vec::new();
        let mut result = Vec::new();
        let edges = PREVIOUS_EDGE | NEXT_EDGE;
        let levels = PREVIOUS_LEVEL | NEXT_LEVEL;
        let both_edges = mask.iter().fold(0, |s, m| s | m.support) & edges == edges;
        for start in 0..mask.len() {
            if start % w == 0 {
                check(cancel)?;
            }
            let Some(artifact) = mask[start].kind.take() else {
                continue;
            };
            let (mut x0, mut x1, mut y0, mut y1) = (w, 0, region.height, 0);
            let mut support = 0;
            let mut peak = 0;
            let mut pixels = 0;
            stack.push(start);
            while let Some(i) = stack.pop() {
                let (x, y) = (i % w, i / w);
                pixels += 1;
                if pixels % w == 0 {
                    check(cancel)?;
                }
                x0 = x0.min(x);
                x1 = x1.max(x);
                y0 = y0.min(y);
                y1 = y1.max(y);
                support |= mask[i].support;
                peak = peak.max(mask[i].contrast);
                for row in y.saturating_sub(1)..=(y + 1).min(region.height - 1) {
                    for col in x.saturating_sub(1)..=(x + 1).min(w - 1) {
                        let j = row * w + col;
                        if mask[j].kind == Some(artifact) {
                            mask[j].kind = None;
                            stack.push(j);
                        }
                    }
                }
            }
            let displaced = support & levels == levels || (both_edges && support & edges != 0);
            if (artifact == Artifact::Combing || displaced) && pixels >= self.min_pixels {
                result.push(Finding {
                    artifact,
                    pixels,
                    peak_contrast: peak,
                    first: frame,
                    last: frame,
                    region: Region {
                        x: region.x + x0,
                        y: region.y + y0,
                        width: x1 - x0 + 1,
                        height: y1 - y0 + 1,
                    },
                });
            }
        }
        Ok(result)
    }

    // Propagate matching endpoints in both directions before pruning. A
    // short defect cannot borrow duration from another class or a distant
    // part of the picture, and the leading frames of accepted runs survive.
    fn duration_filter(
        self,
        frames: &mut [Vec<Finding>],
        ticks: &[u64],
        timescale: u32,
        cancel: &dyn Fn() -> bool,
    ) -> R<()> {
        let matches = |a: &Finding, b: &Finding| {
            a.artifact == b.artifact && a.region.near(b.region, self.tracking_radius)
        };
        for i in 1..frames.len() {
            check(cancel)?;
            let (left, right) = frames.split_at_mut(i);
            for current in &mut right[0] {
                check(cancel)?;
                for previous in &left[i - 1] {
                    if matches(current, previous) {
                        current.first = current.first.min(previous.first);
                    }
                }
            }
        }
        for i in (1..frames.len()).rev() {
            check(cancel)?;
            let (left, right) = frames.split_at_mut(i);
            for current in &mut left[i - 1] {
                check(cancel)?;
                for next in &right[0] {
                    if matches(current, next) {
                        current.last = current.last.max(next.last);
                    }
                }
            }
        }
        for frame in frames {
            frame.retain(|f| {
                u128::from(ticks[f.last + 1] - ticks[f.first]) * 1000
                    >= u128::from(self.min_duration_ms) * u128::from(timescale)
            });
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    const SIZE: (usize, usize) = (48, 32);

    fn full() -> Detector {
        Detector {
            region: Region {
                x: 0,
                y: 0,
                width: 48,
                height: 32,
            },
            min_pixels: 8,
            tracking_radius: 2,
            sensitivity: 0.6,
            motion_threshold: 0.0,
            min_duration_ms: 0,
            workers: 3,
            only: None,
        }
    }

    fn plane(pixel: impl Fn(usize, usize) -> u16) -> Vec<u16> {
        (0..48 * 32).map(|i| pixel(i % 48, i / 48) * 257).collect()
    }

    fn scan(d: Detector, frames: &[Vec<u16>]) -> Vec<Vec<Finding>> {
        let clock: Vec<_> = (0..=frames.len()).map(|i| i as u64 * 40).collect();
        d.scan(SIZE, &clock, 1000, |i| Ok(frames[i].clone()), &|| false)
            .unwrap()
    }

    fn comb(left: usize, contrast: u16) -> Vec<u16> {
        plane(|x, y| {
            if (left..left + 8).contains(&x) && (4..28).contains(&y) && y % 2 == 0 {
                20 + contrast
            } else {
                20
            }
        })
    }

    #[test]
    fn disjoint_combs_keep_absolute_coordinates_and_worker_order() {
        let mut d = full();
        let frame = plane(|x, y| {
            if ((2..10).contains(&x) || (28..39).contains(&x)) && y % 2 == 0 {
                235
            } else {
                16
            }
        });
        let parallel = scan(d, std::slice::from_ref(&frame));
        assert_eq!(parallel[0].len(), 2);
        d.workers = 1;
        assert_eq!(parallel, scan(d, std::slice::from_ref(&frame)));
        d.region = Region {
            x: 30,
            y: 4,
            width: 17,
            height: 24,
        };
        let right = scan(d, &[frame]);
        assert_eq!(right[0].len(), 1);
        assert_eq!(
            right[0][0].region,
            Region {
                x: 30,
                y: 6,
                width: 9,
                height: 20
            }
        );
        assert_eq!(right[0][0].pixels, 180);
    }

    #[test]
    fn temporal_mixture_localizes_both_ghosts_without_calling_a_cut_or_fade_a_blend() {
        let left = plane(|x, _| if (4..16).contains(&x) { 220 } else { 20 });
        let right = plane(|x, _| if (25..37).contains(&x) { 220 } else { 20 });
        let mixed = left
            .iter()
            .zip(&right)
            .map(|(&a, &b)| ((a as u32 + 3 * b as u32) / 4) as u16)
            .collect();
        let hits = scan(full(), &[left.clone(), mixed, right.clone()]);
        assert!(hits[0].is_empty() && hits[2].is_empty());
        assert_eq!(hits[1].len(), 2);
        assert!(hits[1]
            .iter()
            .all(|f| f.artifact == Artifact::BlendedFields));
        assert_eq!((hits[1][0].region.x, hits[1][1].region.x), (4, 25));
        assert!(scan(full(), &[left.clone(), left, right])
            .iter()
            .all(Vec::is_empty));
        let fade = [20, 100, 180].map(|v| plane(|x, _| if x < 24 { v } else { 0 }));
        assert!(scan(full(), &fade).iter().all(Vec::is_empty));
    }

    #[test]
    fn moving_blend_plateaus_and_held_exposures_retain_every_timestamp() {
        let edge = |left| {
            plane(|x, _| {
                if x < left {
                    20
                } else if x < left + 5 {
                    120
                } else {
                    220
                }
            })
        };
        let frames = [edge(4), edge(12), edge(20), edge(28)];
        let mut d = full();
        d.min_duration_ms = 80;
        // The nearest samples of consecutive plateaus are four pixels apart.
        d.tracking_radius = 3;
        assert!(scan(d, &frames).iter().all(Vec::is_empty));
        d.tracking_radius = 4;
        let hits = scan(d, &frames);
        assert!(hits[0].is_empty() && hits[3].is_empty());
        for i in [1, 2] {
            assert_eq!(hits[i].len(), 1);
            assert_eq!(hits[i][0].artifact, Artifact::BlendedFields);
            assert_eq!(hits[i][0].region.width, 5);
            assert_eq!((hits[i][0].first, hits[i][0].last), (1, 2));
        }
        let held = [edge(4), edge(12), edge(12), edge(20)];
        let hits = scan(d, &held);
        assert_eq!(hits[1], hits[2]);
        assert_eq!(hits[1][0].region.x, 12);
        let fade = [0, 100, 200].map(|v| plane(|x, _| if x < 16 { v } else { 0 }));
        assert!(scan(full(), &fade).iter().all(Vec::is_empty));
    }

    #[test]
    fn progressive_motion_single_scanline_and_ramps_stay_clean() {
        let frames = [4, 9, 14, 19].map(|left| {
            plane(|x, y| {
                if y == 16 || (left..left + 8).contains(&x) {
                    212
                } else {
                    20
                }
            })
        });
        assert!(scan(full(), &frames).iter().all(Vec::is_empty));
        let ramp = [0, 30, 60].map(|offset| plane(|x, _| offset + x as u16 * 3));
        assert!(scan(full(), &ramp).iter().all(Vec::is_empty));
    }

    #[test]
    fn duration_is_spatial_and_uses_the_final_display_interval() {
        let mut d = full();
        d.min_duration_ms = 75;
        let frames = [comb(2, 170), comb(22, 170), comb(23, 170)];
        let hits = d
            .scan(
                SIZE,
                &[0, 60, 70, 135],
                1000,
                |i| Ok(frames[i].clone()),
                &|| false,
            )
            .unwrap();
        assert!(hits[0].is_empty());
        for frame in &hits[1..] {
            assert_eq!((frame[0].first, frame[0].last), (1, 2));
        }
        d.min_duration_ms += 1;
        assert!(d
            .scan(
                SIZE,
                &[0, 60, 70, 135],
                1000,
                |i| Ok(frames[i].clone()),
                &|| false
            )
            .unwrap()
            .iter()
            .all(Vec::is_empty));
    }

    #[test]
    fn thresholds_are_effective_at_source_precision() {
        let mut d = full();
        let frames = [comb(4, 10), comb(4, 10)];
        assert!(scan(d, &frames).iter().all(Vec::is_empty));
        d.sensitivity = 0.9;
        assert_eq!(scan(d, &frames)[0].len(), 1);
        d.motion_threshold = 0.01;
        assert!(scan(d, &frames).iter().all(Vec::is_empty));
        d.motion_threshold = 0.0;
        d.only = Some(Artifact::BlendedFields);
        assert!(scan(d, &frames).iter().all(Vec::is_empty));
    }

    #[test]
    fn held_exposure_reserves_every_region_list_before_expansion() {
        let clip = [0, 1, 2, 3, 4];
        let rejected = full().scan_budgeted(
            SIZE,
            &clip,
            25,
            |_| Ok(comb(3, 130)),
            &|| false,
            |bytes| {
                assert!(bytes >= (clip.len() - 1) * std::mem::size_of::<Finding>());
                Err("No remaining space for regions".into())
            },
        );
        assert_eq!(rejected.unwrap_err(), "No remaining space for regions");
    }

    #[test]
    fn invalid_geometry_broken_clocks_and_cancelled_reads_return_errors() {
        let mut d = full();
        d.region.x = usize::MAX;
        assert!(d
            .scan(SIZE, &[0, 1], 1, |_| unreachable!(), &|| false)
            .is_err());
        assert!(full()
            .scan(SIZE, &[0, 0], 1, |_| unreachable!(), &|| false)
            .is_err());
        assert!(full()
            .scan(SIZE, &[0, 1], 1, |_| unreachable!(), &|| true)
            .unwrap_err()
            .contains("cancelled"));
        assert!(full()
            .scan(SIZE, &[0, 1], 1, |_| Ok(vec![0]), &|| false)
            .is_err());
    }
}
