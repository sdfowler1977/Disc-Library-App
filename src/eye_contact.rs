// SPDX-License-Identifier: LicenseRef-MITNC-1.0
//! Binocular gaze estimation and local inverse mapping. Coordinates refer to
//! pixel centres in the original frame. A tracker belongs to one stream.
use crate::media_pipeline::{
    active_topology,
    compute::{parallel_map_workers, ComputeTopology},
};
use crate::memory_budget::{shared_mode, BudgetLease};

#[derive(Clone, Copy, Debug)]
pub struct Settings {
    pub correction_strength: f32,
    /// Full correction up to the lower angle, no correction at the upper angle.
    pub gaze_yaw_low: f32,
    pub gaze_yaw_high: f32,
    pub gaze_pitch_low: f32,
    pub gaze_pitch_high: f32,
    /// Minimum open lid gap as a fraction of corner-to-corner width.
    pub blink_sensitivity: f32,
    pub temporal_smoothing: f32,
    pub min_confidence: f32,
    /// Width of the detection raster. Zero uses every source pixel.
    pub analysis_width: usize,
    pub workers: usize,
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            correction_strength: 1.0,
            gaze_yaw_low: 20.0,
            gaze_yaw_high: 35.0,
            gaze_pitch_low: 20.0,
            gaze_pitch_high: 30.0,
            blink_sensitivity: 0.15,
            temporal_smoothing: 0.25,
            min_confidence: 0.58,
            analysis_width: 640,
            workers: 0,
        }
    }
}

impl Settings {
    pub fn validate(&self) -> Result<(), String> {
        for (field, v) in [
            ("correction_strength", self.correction_strength),
            ("blink_sensitivity", self.blink_sensitivity),
            ("temporal_smoothing", self.temporal_smoothing),
            ("min_confidence", self.min_confidence),
        ] {
            if !(0.0..=1.0).contains(&v) {
                return Err(format!("{field} must be between 0 and 1"));
            }
        }
        for (axis, low, high) in [
            ("yaw", self.gaze_yaw_low, self.gaze_yaw_high),
            ("pitch", self.gaze_pitch_low, self.gaze_pitch_high),
        ] {
            if !(0.0..=90.0).contains(&high) || !(0.0..=high).contains(&low) {
                return Err(format!(
                    "Expected 0 <= gaze_{axis}_low <= gaze_{axis}_high <= 90 degrees"
                ));
            }
        }
        Ok(())
    }
}

#[derive(Clone, Copy, Default, Debug)]
pub struct Point {
    pub x: f32,
    pub y: f32,
}

impl Point {
    fn distance(self, other: Point) -> f32 {
        (self.x - other.x).hypot(self.y - other.y)
    }
}

#[derive(Clone, Copy, Default, Debug)]
pub struct Eye {
    pub iris: Point,
    pub left: Point,
    pub right: Point,
    pub upper: Point,
    pub lower: Point,
    pub shift: Point,
}

impl Eye {
    fn centre(self) -> Point {
        Point {
            x: (self.left.x + self.right.x) / 2.,
            y: (self.upper.y + self.lower.y) / 2.,
        }
    }

    fn width(self) -> f32 {
        self.right.x - self.left.x
    }
    pub fn openness(self) -> f32 {
        (self.lower.y - self.upper.y) / self.width()
    }
}

#[derive(Clone, Copy, Debug)]
pub struct Landmarks {
    pub eyes: [Eye; 2],
    pub nose: Point,
    pub mouth: Point,
    pub confidence: f32,
    pub yaw: f32,
    pub pitch: f32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum State {
    NoFace,
    Blink,
    Outside,
    Aligned,
    Corrected,
}

#[derive(Debug, Clone, Copy)]
pub struct Measurement {
    pub face: Option<Landmarks>,
    pub state: State,
    pub workers: usize,
}

fn smooth(t: f32) -> f32 {
    let t = t.clamp(0., 1.);
    t * t * (3. - 2. * t)
}

fn release(angle: f32, low: f32, high: f32) -> f32 {
    if angle.abs() >= high {
        0.
    } else if angle.abs() <= low {
        1.
    } else {
        smooth((high - angle.abs()) / (high - low))
    }
}

// Luma and blue difference in eight-bit units. Retaining the signed colour
// difference helps separate dim sclera from skin even in warm light.
#[derive(Clone, Copy)]
struct Sample {
    y: f32,
    blue: f32,
}

struct Image {
    pixels: Vec<Sample>,
    width: usize,
    height: usize,
}

#[derive(Clone, Copy, Debug)]
struct Candidate {
    x: usize,
    y: usize,
    radius: usize,
    score: f32,
}

impl Image {
    #[inline]
    fn at(&self, x: usize, y: usize) -> Sample {
        self.pixels[y * self.width + x]
    }

    fn sample(&self, x: f32, y: f32) -> Sample {
        self.at(
            (x.round() as usize).min(self.width - 1),
            (y.round() as usize).min(self.height - 1),
        )
    }

    // Opposing radial gradients select a dark, roughly circular core between
    // two lighter regions. Scan scales geometrically, independently by row.
    fn scan(&self, y: usize, r: usize) -> Vec<Candidate> {
        let mut out: Vec<Candidate> = Vec::new();
        let side = r + r.div_ceil(2);
        let inner = (r / 2).max(1);
        let row = |n: usize| &self.pixels[n * self.width..(n + 1) * self.width];
        let (mid, top, bot) = (row(y), row(y - side), row(y + side));
        for x in (side..self.width - side).step_by((r / 3).max(1)) {
            let c = (mid[x].y * 2. + mid[x - inner].y + mid[x + inner].y) * 0.25;
            let l = mid[x - side].y - c;
            let h = mid[x + side].y - c;
            if l.min(h) < 9. || l + h < 56. {
                continue;
            }
            let v = (top[x].y + bot[x].y) * 0.5 - c;
            if v < 9. {
                continue;
            }
            let diag = (self.at(x - r, y - r).y
                + self.at(x + r, y - r).y
                + self.at(x - r, y + r).y
                + self.at(x + r, y + r).y)
                * 0.25
                - c;
            let inside = (self.at(x, y - inner).y + self.at(x, y + inner).y) * 0.5 - c;
            // Penalise thin strokes, specular pinholes and the edges of hair.
            let score =
                l.min(h) * 0.42 + (l + h) * 0.16 + v * 0.14 + diag * 0.12 - inside.max(0.) * 0.5;
            if score < 24. {
                continue;
            }
            let candidate = Candidate {
                x,
                y,
                radius: r,
                score,
            };
            if let Some(last) = out.last_mut() {
                if x - last.x <= r {
                    if score > last.score {
                        *last = candidate;
                    }
                    continue;
                }
            }
            out.push(candidate);
        }
        out
    }

    // Find the two canthi and vertical lid crossings from the scleral runs.
    // Each half uses its own cheek reference, so directional lighting cancels
    // out. The iris centroid is subsequently refined inside this aperture.
    fn eye(&self, p: Candidate, distance: f32, reference: f32) -> Option<(Eye, f32)> {
        let (x, y) = (p.x as f32, p.y as f32);
        let radius = p.radius as f32;
        let reach = distance * 0.42;
        let dark = self.at(p.x, p.y).y;
        let mut edges = [0.; 2];
        let mut gaps = Vec::new();
        let mut contrast = 0.;
        let mut brightest = dark;
        for (i, dir) in [-1., 1.].into_iter().enumerate() {
            let cheek = self.sample(x + dir * distance * 0.12, y + distance * 0.23);
            let at = |offset: f32, dy: f32| self.sample(x + dir * offset, y + dy);
            let white = |s: Sample| s.y + (s.blue - cheek.blue).clamp(-25., 25.) * 1.25;
            let mut peak = dark;
            let mut near = 0;
            // Do not mistake a highlight inside the pupil for sclera.
            let start = (radius * 0.7).ceil() as usize;
            for t in start..=reach.ceil() as usize {
                let v = white(at(t as f32, 0.));
                if v > peak {
                    peak = v;
                }
                if peak - v > (peak - dark) * 0.48 && peak > dark + 30. {
                    break;
                }
                if v > dark + 0.48 * (peak - dark) && v > dark + 18. {
                    near = t;
                }
            }
            if peak - dark < 22. || near == 0 {
                return None;
            }
            contrast += peak - dark;
            brightest = brightest.max(peak);
            let threshold = (peak - ((peak - dark) * 0.25).clamp(10., 42.)).max(dark + 20.);
            let mut far = 0;
            let mut first = None;
            let previous_gaps = gaps.len();
            for t in start..=near {
                let offset = t as f32;
                if far > 0 && t > far + 1 {
                    break;
                }
                if white(at(offset, 0.)) < threshold {
                    continue;
                }
                first.get_or_insert(t);
                far = t;
                let crossing = |sign: f32| {
                    let mut n = 1;
                    while (n as f32) < distance * 0.20
                        && white(at(offset, sign * n as f32)) >= threshold
                    {
                        n += 1;
                    }
                    (n as f32 - 0.5).min(distance * 0.20)
                };
                let (up, down) = (crossing(-1.), crossing(1.));
                // A broad unbounded highlight is usually cheek or bridge.
                if up.max(down) < distance * 0.16 && up + down < distance * 0.28 {
                    gaps.push((up, down));
                }
            }
            if far == 0 {
                return None;
            }
            if previous_gaps == gaps.len() {
                far = first?; // the corner is occluded on this side
            }
            if far as f32 >= reach {
                return None;
            }
            edges[i] = x + dir * (far as f32 + 0.5);
        }
        let width = edges[1] - edges[0];
        if !(0.25..=0.72).contains(&(width / distance))
            || gaps.len() < 2
            || brightest < reference - 12.
        {
            return None;
        }
        gaps.sort_by(|a, b| (a.0 + a.1).total_cmp(&(b.0 + b.1)));
        let (up, down) = gaps[gaps.len() * 3 / 4];
        let cx = (edges[0] + edges[1]) * 0.5;
        let cy = y + (down - up) * 0.5;
        let (mut sx, mut sy, mut mass) = (0., 0., 0.);
        let limit = (radius * 1.32).max(distance * 0.135);
        for yy in (y - limit).ceil() as usize..=(y + limit) as usize {
            for xx in (x - limit).ceil() as usize..=(x + limit) as usize {
                let (u, v) = (xx as f32, yy as f32);
                if (u - x).powi(2) + (v - y).powi(2) > limit * limit
                    || u <= edges[0]
                    || u >= edges[1]
                    || v < y - up
                    || v > y + down
                    || xx >= self.width
                    || yy >= self.height
                {
                    continue;
                }
                let w = (dark + contrast * 0.28 - self.at(xx, yy).y).max(0.);
                sx += w * u;
                sy += w * v;
                mass += w;
            }
        }
        if mass == 0. {
            return None;
        }
        let eye = Eye {
            iris: Point {
                x: sx / mass,
                y: sy / mass,
            },
            left: Point { x: edges[0], y: cy },
            right: Point { x: edges[1], y: cy },
            upper: Point { x: cx, y: y - up },
            lower: Point { x: cx, y: y + down },
            shift: Point::default(),
        };
        if eye.openness() > 0.76 {
            return None;
        }
        Some((eye, contrast * 0.5))
    }

    // A proposed eye pair predicts the scale of the cheeks. Measure each
    // side separately to allow different illumination across the face. A
    // textured patch or another dark feature below an iris is poor support.
    fn cheek(&self, p: Candidate, d: f32) -> Option<f32> {
        let mut sum = 0.;
        let mut squares = 0.;
        for dy in [0.26, 0.36, 0.46] {
            for dx in [-0.12, 0., 0.12] {
                let luma = self.sample(p.x as f32 + d * dx, p.y as f32 + d * dy).y;
                sum += luma;
                squares += luma * luma;
            }
        }
        let mean = sum / 9.;
        let deviation = (squares / 9. - mean * mean).max(0.).sqrt();
        let depth = mean - self.at(p.x, p.y).y;
        (deviation < 24. && depth > 12. + deviation).then_some(mean)
    }

    // The largest gradient can occur just above the iris or on one side
    // of a catchlight. If that row has no measurable opening, search within
    // the same radial peak, without moving into adjacent eye corners.
    fn aperture(&self, p: Candidate, d: f32, reference: f32) -> Option<(Eye, f32)> {
        if let Some(measurement) = self.eye(p, d, reference) {
            return Some(measurement);
        }
        let step = (p.radius / 3).max(1);
        let mut best = None;
        let mut score = 0.;
        for dy in [-2isize, -1, 0, 1, 2] {
            for dx in [-1isize, 0, 1] {
                if dx == 0 && dy == 0 {
                    continue;
                }
                let q = Candidate {
                    x: p.x.saturating_add_signed(dx * step as isize),
                    y: p.y.saturating_add_signed(dy * step as isize),
                    ..p
                };
                if let Some((eye, contrast)) = self.eye(q, d, reference) {
                    let quality = contrast * (1. - (eye.width() / d - 0.46).abs());
                    if quality > score {
                        best = Some((eye, contrast));
                        score = quality;
                    }
                }
            }
        }
        best
    }

    // Search in face-relative coordinates for the shadow below the nose
    // and the horizontal contrast of the lip seam.
    fn feature(&self, mid: Point, d: f32, low: f32, high: f32, span: f32) -> (Point, f32) {
        let step = (d / 36.).max(1.);
        let mut best = (mid, f32::NEG_INFINITY);
        let mut y = mid.y + d * low;
        while y <= mid.y + d * high {
            let mut x = mid.x - d * 0.24;
            while x <= mid.x + d * 0.24 {
                let mut contrast = 0.;
                for t in [-1., -0.5, 0., 0.5, 1.] {
                    let u = x + d * span * t;
                    contrast += (self.sample(u, y - 0.10 * d).y + self.sample(u, y + 0.10 * d).y)
                        * 0.5
                        - self.sample(u, y).y;
                }
                let score = contrast / 5. - (x - mid.x).abs() / d * 30.;
                if score > best.1 {
                    best = (Point { x, y }, score);
                }
                x += step;
            }
            y += step;
        }
        best
    }

    fn pair(&self, a: Candidate, b: Candidate) -> Option<Landmarks> {
        let dx = b.x as f32 - a.x as f32;
        let dy = b.y as f32 - a.y as f32;
        if dx <= 0. || dy.abs() > dx * 0.3 {
            return None;
        }
        let d = dx.hypot(dy);
        let mid = Point {
            x: (b.x + a.x) as f32 * 0.5,
            y: (a.y + b.y) as f32 * 0.5,
        };
        if mid.y + d * 0.80 >= self.height as f32 {
            return None;
        }
        let cheeks = [self.cheek(a, d)?, self.cheek(b, d)?];
        // The bridge between the two dark sockets should be illuminated
        // comparably to the cheeks, even when one side is in shadow.
        let bridge = self.sample(mid.x, mid.y).y;
        let sockets = (self.at(a.x, a.y).y + self.at(b.x, b.y).y) * 0.5;
        let dim = cheeks[0].min(cheeks[1]);
        if bridge + 0.35 * (dim - sockets).max(0.) < dim {
            return None;
        }
        let (left, l) = self.aperture(a, d, cheeks[0])?;
        let (right, r) = self.aperture(b, d, cheeks[1])?;
        let ratio = left.width() / right.width();
        if !(0.60..=1.67).contains(&ratio) {
            return None;
        }
        let angles = |eye: Eye| {
            let c = eye.centre();
            let angle = |diff: f32| (diff * 2. / eye.width()).clamp(-1., 1.).asin().to_degrees();
            (angle(eye.iris.x - c.x), angle(eye.iris.y - c.y))
        };
        let (ly, lp) = angles(left);
        let (ry, rp) = angles(right);
        if (ly - ry).abs() > 25. || (lp - rp).abs() > 20. {
            return None;
        }
        let (nose, ns) = self.feature(mid, d, 0.32, 0.72, 0.08);
        let (mouth, ms) = self.feature(mid, d, 0.80, 1.36, 0.19);
        // Project onto the normal of the eye line, so a tilted head still
        // has its nose between the sockets and the mouth. Eyebrow pairs
        // frequently put the actual eyes at the predicted nose position.
        let below = |p: Point| ((p.y - mid.y) * dx - (p.x - mid.x) * dy) / d;
        if mouth.y - nose.y < d * 0.24
            || (nose.x - mouth.x).abs() > d * 0.32
            || !(0.39..=0.78).contains(&(below(nose) / below(mouth)))
        {
            return None;
        }
        let symmetry = (1. - (1. - ratio).abs() - dy.abs() / d).max(0.);
        let mut confidence = 0.28 * (l.min(r) / 120.).min(1.)
            + 0.18 * symmetry
            + 0.21 * (a.score.min(b.score) / 95.).min(1.)
            + 0.22 * (ms / 40.).clamp(0., 1.)
            + 0.11 * (ns / 28.).clamp(0., 1.);
        confidence *= 0.60 + 0.40 * ((bridge - sockets) / 45.).clamp(0., 1.);
        // Penalize asymmetric patches, isolated bright edges and narrow
        // horizontal strokes masquerading as an open eye.
        let cheek_balance = ((cheeks[0] - cheeks[1]).abs() - 20.).max(0.);
        confidence *= 1. - (cheek_balance / 120.).min(1.);
        let aperture_delta = (left.openness() - right.openness()).abs();
        confidence *= 1. - (aperture_delta - 0.12).clamp(0., 1.);
        // Reject corners whose apparent dark centre is much weaker than
        // the neighbouring iris in the same socket.
        for (eye, cheek) in [(left, cheeks[0]), (right, cheeks[1])] {
            let patch = |x: f32| {
                let mut sum = 0.;
                for j in [-0.04, 0., 0.04] {
                    for i in [-0.035, 0., 0.035] {
                        sum += self.sample(x + d * i, eye.iris.y + d * j).y;
                    }
                }
                sum / 9.
            };
            let core = patch(eye.iris.x);
            let other = patch(eye.iris.x - 0.22 * d).min(patch(eye.iris.x + 0.22 * d));
            let depth = (cheek - core).max(1.);
            confidence *= 1. - ((core - other) / depth - 0.10).clamp(0., 1.);
        }
        Some(Landmarks {
            eyes: [left, right],
            nose,
            mouth,
            confidence,
            yaw: (ly + ry) * 0.5,
            pitch: (lp + rp) * 0.5,
        })
    }
}

pub struct Tracker {
    settings: Settings,
    topology: ComputeTopology,
    previous: Option<Landmarks>,
    shape: (usize, usize),
}

impl Tracker {
    pub fn new(settings: Settings) -> Result<Self, String> {
        settings.validate()?;
        Ok(Self {
            settings,
            topology: active_topology(false),
            previous: None,
            shape: (0, 0),
        })
    }

    /// Sample (luma, blue difference) in 8-bit units. Mapping and output stay
    /// in the source format, including subsampled chroma and high bit depth.
    pub fn measure(
        &mut self,
        width: usize,
        height: usize,
        sample: impl Fn(usize, usize) -> (f32, f32) + Sync,
    ) -> Result<Measurement, String> {
        if width == 0 || height == 0 {
            return Err("Empty eye contact frame".into());
        }
        let s = self.settings;
        let w = if s.analysis_width == 0 {
            width
        } else {
            width.min(s.analysis_width)
        };
        let scale = width as f32 / w as f32;
        let h = ((height as f32 / scale).round() as usize)
            .max(1)
            .min(height);
        let count = w.checked_mul(h).ok_or("Eye analysis geometry overflow")?;
        let _memory = BudgetLease::reserve(
            "eye_contact_correction",
            (count as u64).saturating_mul(48),
            shared_mode().is_yolo(),
        )?;
        if self.shape != (width, height) {
            self.previous = None;
            self.shape = (width, height);
        }
        let workers = if s.workers == 0 {
            self.topology.cpu_cores
        } else {
            s.workers
        };
        let chunks = workers.min(count);
        let tasks: Vec<_> = (0..chunks).collect();
        let (bands, receipt) = parallel_map_workers(
            &self.topology,
            "eye_contact_correction",
            workers,
            s.workers > 0,
            &tasks,
            |&i| {
                let lo = i * count / chunks;
                let hi = (i + 1) * count / chunks;
                (lo..hi)
                    .map(|j| {
                        let x = (((j % w) as f32 + 0.5) * scale) as usize;
                        let y = (((j / w) as f32 + 0.5) * height as f32 / h as f32) as usize;
                        let (y, blue) = sample(x.min(width - 1), y.min(height - 1));
                        Sample { y, blue }
                    })
                    .collect::<Vec<_>>()
            },
        );
        let image = Image {
            pixels: bands.into_iter().flatten().collect(),
            width: w,
            height: h,
        };
        let mut rows = vec![];
        let mut r = 2usize;
        while r * 8 <= w && r * 5 <= h {
            let side = r + r.div_ceil(2);
            rows.extend((side..h - side).step_by((r / 3).max(1)).map(|y| (y, r)));
            r += r.div_ceil(3);
        }
        let (candidates, scan_receipt) = parallel_map_workers(
            &self.topology,
            "eye_contact_correction",
            workers,
            s.workers > 0,
            &rows,
            |&(y, r)| image.scan(y, r),
        );
        let mut peaks: Vec<_> = candidates.into_iter().flatten().collect();
        peaks.sort_unstable_by(|a, b| {
            b.score
                .total_cmp(&a.score)
                .then(a.y.cmp(&b.y))
                .then(a.x.cmp(&b.x))
        });
        let mut occupied = vec![false; count];
        let mut unique = vec![];
        for p in peaks {
            if occupied[p.y * w + p.x] {
                continue;
            }
            let radius = p.radius;
            for y in p.y - radius..=p.y + radius {
                occupied[y * w + p.x - radius..=y * w + p.x + radius].fill(true);
            }
            unique.push(p);
        }
        unique.sort_by_key(|p| p.x);
        // Each possible left eye owns its search to the right. Reduction is
        // in raster order so thread completion order cannot change a tie.
        let indices: Vec<_> = (0..unique.len()).collect();
        let previous = self.previous;
        let (pairs, pair_receipt) = parallel_map_workers(
            &self.topology,
            "eye_contact_correction",
            workers,
            s.workers > 0,
            &indices,
            |&i| {
                let a = unique[i];
                let (mut score, mut best) = (0., None);
                for &b in &unique[i + 1..] {
                    let dx = b.x - a.x;
                    if dx > a.radius * 22 {
                        break;
                    }
                    if dx < a.radius.max(b.radius) * 6
                        || dx > b.radius * 22
                        || a.radius.max(b.radius) > a.radius.min(b.radius) * 2
                        || a.y.abs_diff(b.y) * 3 > dx
                    {
                        continue;
                    }
                    if let Some(mut face) = image.pair(a, b) {
                        if face.confidence < s.min_confidence {
                            continue;
                        }
                        let project = |p: &mut Point| {
                            p.x = (p.x + 0.5) * scale - 0.5;
                            p.y = (p.y + 0.5) * height as f32 / h as f32 - 0.5;
                        };
                        for e in &mut face.eyes {
                            for p in [
                                &mut e.iris,
                                &mut e.left,
                                &mut e.right,
                                &mut e.upper,
                                &mut e.lower,
                            ] {
                                project(p);
                            }
                        }
                        project(&mut face.nose);
                        project(&mut face.mouth);
                        let tracked = previous.is_some_and(|old| nearby(&old, &face));
                        if let Some(old) = previous {
                            // On reopening, a corner can look like a second iris.
                            // Penalize a sudden change in interocular distance if
                            // one socket is still at its tracked position.
                            let [l, r] = old.eyes.map(|eye| eye.iris);
                            let [u, v] = face.eyes.map(|eye| eye.iris);
                            let span = l.distance(r);
                            if l.distance(u).min(r.distance(v)) < span * 0.12 {
                                let disparity = (u.distance(v) / span - 1.).abs();
                                face.confidence *= 1. - smooth((disparity - 0.10) / 0.25);
                                if face.confidence < s.min_confidence {
                                    continue;
                                }
                            }
                        }
                        let separation = (face.mouth.y - face.nose.y) / (dx as f32 * scale);
                        let width_ratio = (face.eyes[0].width() + face.eyes[1].width())
                            / (2. * dx as f32 * scale);
                        let rank = face.confidence
                            - (width_ratio - 0.46).abs() * 0.42
                            - (separation - 0.5).abs() * 0.35
                            + if tracked { 0.24 } else { 0. }
                            + dx as f32 / w as f32 * 0.15;
                        if rank > score {
                            score = rank;
                            best = Some(face);
                        }
                    }
                }
                (score, best)
            },
        );
        let mut best = pairs
            .into_iter()
            .rev()
            .max_by(|a, b| a.0.total_cmp(&b.0))
            .and_then(|(_, face)| face);
        let mut state = State::NoFace;
        if let Some(face) = &mut best {
            let amount = release(face.yaw, s.gaze_yaw_low, s.gaze_yaw_high)
                * release(face.pitch, s.gaze_pitch_low, s.gaze_pitch_high);
            let last = self.previous.filter(|old| nearby(old, face));
            if face
                .eyes
                .iter()
                .any(|eye| eye.openness() <= s.blink_sensitivity)
            {
                state = State::Blink;
            } else if amount == 0. {
                state = State::Outside;
            } else {
                state = State::Aligned;
                for (i, eye) in face.eyes.iter_mut().enumerate() {
                    let c = eye.centre();
                    let mut delta = Point {
                        x: c.x - eye.iris.x,
                        y: c.y - eye.iris.y,
                    };
                    if let Some(old) = last {
                        let previous = old.eyes[i];
                        let before = previous.centre();
                        let blend = |d: f32, p: f32| {
                            if d * p > 0. {
                                d + (p - d)
                                    * s.temporal_smoothing
                                    * (1. - smooth((p - d).abs() / eye.width() * 5.))
                            } else {
                                d
                            }
                        };
                        delta.x = blend(delta.x, before.x - previous.iris.x);
                        delta.y = blend(delta.y, before.y - previous.iris.y);
                    }
                    if delta.x.hypot(delta.y) >= 0.5 && s.correction_strength > 0. {
                        eye.shift = Point {
                            x: delta.x * s.correction_strength * amount,
                            y: delta.y * s.correction_strength * amount,
                        };
                        state = State::Corrected;
                    }
                }
            }
        } else if let Some(old) = self.previous {
            // An actual blink often removes the radial iris response entirely.
            // Require a dark lid at the tracked position instead of assuming
            // that a cut or a subject leaving the frame means a blink.
            let closed = old.eyes.iter().any(|eye| {
                let c = eye.centre();
                let (x, y) = (
                    (c.x + 0.5) / scale - 0.5,
                    (c.y + 0.5) * h as f32 / height as f32 - 0.5,
                );
                let size = eye.width() / scale;
                let gap = (size * s.blink_sensitivity * 0.5).ceil() as i32;
                (-gap..=gap).any(|j| {
                    // Require a continuous line across the tracked lid. Two
                    // independent dark pixels also occur on unrelated cuts.
                    [-0.24, -0.12, 0., 0.12, 0.24].into_iter().all(|dx| {
                        let u = x + dx * size;
                        let v = y + j as f32;
                        let rim = image
                            .sample(u, v - size * 0.22)
                            .y
                            .min(image.sample(u, v + size * 0.22).y);
                        rim - image.sample(u, v).y > 18.
                    })
                })
            });
            if closed {
                state = State::Blink;
            }
        }
        self.previous = if state == State::Blink {
            self.previous.or(best)
        } else {
            best
        };
        Ok(Measurement {
            face: best,
            state,
            workers: receipt
                .threads
                .max(scan_receipt.threads)
                .max(pair_receipt.threads),
        })
    }

    pub fn filter_bgra(
        &mut self,
        pixels: &mut [u8],
        width: usize,
        height: usize,
    ) -> Result<Measurement, String> {
        if width.checked_mul(height).and_then(|n| n.checked_mul(4)) != Some(pixels.len()) {
            return Err("Invalid camera frame length".into());
        }
        let result = self.measure(width, height, |x, y| {
            let i = (y * width + x) * 4;
            let luma = 0.299 * pixels[i + 2] as f32
                + 0.587 * pixels[i + 1] as f32
                + 0.114 * pixels[i] as f32;
            (luma, (pixels[i] as f32 - luma) * 0.564)
        })?;
        result
            .warp(width, height, 1., 1., |i| {
                [
                    pixels[i * 4] as f32,
                    pixels[i * 4 + 1] as f32,
                    pixels[i * 4 + 2] as f32,
                ]
            })
            .into_iter()
            .for_each(|(i, v)| {
                for c in 0..3 {
                    pixels[4 * i + c] = v[c].round() as u8;
                }
            });
        Ok(result)
    }
}

fn nearby(old: &Landmarks, next: &Landmarks) -> bool {
    old.eyes
        .iter()
        .zip(next.eyes)
        .all(|(a, b)| a.centre().distance(b.centre()) < b.width() * 0.6)
}

impl Measurement {
    /// Inverse, subpixel displacement. The iris travels with its original
    /// colour and catchlights. Displacement tapers to zero at the canthi and
    /// lids. Read all taps before writing to avoid feedback in either axis.
    pub fn warp<const N: usize>(
        &self,
        width: usize,
        height: usize,
        sx: f32,
        sy: f32,
        read: impl Fn(usize) -> [f32; N],
    ) -> Vec<(usize, [f32; N])> {
        let mut changes = Vec::new();
        if self.state != State::Corrected || width == 0 || height == 0 {
            return changes;
        }
        let Some(face) = self.face else {
            return changes;
        };
        for eye in face.eyes {
            let shift = eye.shift;
            if shift.x == 0. && shift.y == 0. {
                continue;
            }
            let centre = eye.centre();
            let (rx, ry) = (eye.width() * 0.5, (eye.lower.y - eye.upper.y) * 0.5);
            let pos = Point {
                x: eye.iris.x + shift.x,
                y: eye.iris.y + shift.y,
            };
            let axis = |x: f32, target: f32, half: f32, c: f32| {
                let span = if x < target {
                    half + target - c
                } else {
                    half + c - target
                };
                (x - target).abs() / span.max(0.5)
            };
            let x0 = ((eye.left.x / sx).floor() as usize).min(width);
            let y0 = ((eye.upper.y / sy).floor() as usize).min(height);
            let x1 = ((eye.right.x / sx).ceil() as usize).min(width);
            let y1 = ((eye.lower.y / sy).ceil() as usize).min(height);
            for row in y0..y1 {
                for col in x0..x1 {
                    let x = (col as f32 + 0.5) * sx - 0.5;
                    let y = (row as f32 + 0.5) * sy - 0.5;
                    let u = axis(x, pos.x, rx, centre.x);
                    let v = axis(y, pos.y, ry, centre.y);
                    let gain = smooth((1. - u * u - v * v) * 1.45);
                    if gain <= 0. {
                        continue;
                    }
                    let px = (col as f32 - shift.x * gain / sx).clamp(0., (width - 1) as f32);
                    let py = (row as f32 - shift.y * gain / sy).clamp(0., (height - 1) as f32);
                    let (ix, iy) = (px as usize, py as usize);
                    let (fx, fy) = (px - ix as f32, py - iy as f32);
                    let a = iy * width + ix;
                    let b = iy * width + (ix + 1).min(width - 1);
                    let step = if iy + 1 < height { width } else { 0 };
                    let (tl, tr, bl, br) = (read(a), read(b), read(a + step), read(b + step));
                    let value = std::array::from_fn(|i| {
                        let t = tl[i] + (tr[i] - tl[i]) * fx;
                        let b = bl[i] + (br[i] - bl[i]) * fx;
                        t + (b - t) * fy
                    });
                    changes.push((row * width + col, value));
                }
            }
        }
        changes
    }
}

#[cfg(test)]
#[path = "../tests/support/gaze.rs"]
mod chart;

#[cfg(test)]
mod tests {
    use super::{chart::*, *};

    fn run(settings: Settings, dx: i32, dy: i32, gap: i32) -> (Vec<u8>, Measurement) {
        let mut tracker = Tracker::new(settings).unwrap();
        let mut pixels = portrait(dx, dy, gap);
        let m = tracker.filter_bgra(&mut pixels, W, H).unwrap();
        (pixels, m)
    }

    #[test]
    fn eye_contact_binocular_gaze_moves_towards_lens_preserving_lids_and_alpha() {
        for (dx, dy) in [(-4, 0), (4, 0), (0, 2), (0, -2)] {
            let original = portrait(dx, dy, 7);
            let (output, result) = run(Settings::default(), dx, dy, 7);
            assert_eq!(result.state, State::Corrected, "{result:?}");
            let face = result.face.unwrap();
            assert!((face.nose.y - 93.).abs() < 3. && (face.mouth.y - 117.).abs() < 3.);
            for (eye, cx) in face.eyes.iter().zip(EYES) {
                assert!((eye.iris.x - cx as f32 - dx as f32).abs() < 1.);
                assert!(eye.shift.x * dx as f32 + eye.shift.y * (dy as f32) < 0.);
                let offset = |pixels: &[u8]| {
                    let (mut mass, mut x, mut y) = (0., 0., 0.);
                    for v in -6..=6 {
                        for u in -13..=13 {
                            let j = 4 * ((v + ROW) as usize * W + (cx + u) as usize);
                            let weight = (54. - pixels[j + 1] as f32).max(0.);
                            mass += weight;
                            x += weight * u as f32;
                            y += weight * v as f32;
                        }
                    }
                    x.hypot(y) / mass
                };
                assert!(offset(&output) < offset(&original) * 0.85, "{result:?}");
            }
            for (i, (a, b)) in original
                .chunks_exact(4)
                .zip(output.chunks_exact(4))
                .enumerate()
            {
                if (i as i32 / W as i32 - ROW).abs() >= 7
                    || EYES.iter().all(|cx| (i as i32 % W as i32 - cx).abs() >= 16)
                {
                    assert_eq!(a, b);
                }
                assert_eq!(a[3], b[3]);
            }
        }
    }

    #[test]
    fn eye_contact_blinks_occlusion_scene_changes_and_reacquisition() {
        let mut t = Tracker::new(Settings::default()).unwrap();
        for (mut frame, state) in [
            (portrait(4, 0, 7), State::Corrected),
            (portrait(4, 0, 0), State::Blink),
            (portrait(-4, 0, 7), State::Corrected),
            (vec![87; W * H * 4], State::NoFace),
            (portrait(0, 0, 7), State::Aligned),
        ] {
            let source = frame.clone();
            let result = t.filter_bgra(&mut frame, W, H).unwrap();
            assert_eq!(result.state, state, "{result:?}");
            assert_eq!(source == frame, state != State::Corrected);
        }
        let partial = Settings {
            blink_sensitivity: 0.22,
            ..Settings::default()
        };
        let (unchanged, m) = run(partial, 4, 0, 3);
        assert_eq!(m.state, State::Blink);
        assert_eq!(unchanged, portrait(4, 0, 3));
        assert_eq!(
            run(
                Settings {
                    blink_sensitivity: 0.1,
                    ..partial
                },
                4,
                0,
                3
            )
            .1
            .state,
            State::Corrected
        );
        assert!(t.filter_bgra(&mut [0; 15], 2, 2).is_err());
    }

    #[test]
    fn eye_contact_thresholds_and_strength_apply_before_the_warp() {
        let s = Settings::default();
        let shift = |s| run(s, 4, 0, 7).1.face.unwrap().eyes[0].shift.x;
        let full = shift(s);
        assert!(
            (shift(Settings {
                correction_strength: 0.5,
                ..s
            }) - full * 0.5)
                .abs()
                < 1e-4
        );
        let tapered = shift(Settings {
            gaze_yaw_low: 5.,
            gaze_yaw_high: 23.,
            ..s
        });
        assert!(tapered < 0. && tapered > full);
        for (opt, dx, dy) in [
            (
                Settings {
                    correction_strength: 0.,
                    ..s
                },
                4,
                0,
            ),
            (
                Settings {
                    gaze_yaw_low: 5.,
                    gaze_yaw_high: 10.,
                    ..s
                },
                4,
                0,
            ),
            (
                Settings {
                    gaze_pitch_low: 1.,
                    gaze_pitch_high: 2.,
                    ..s
                },
                0,
                2,
            ),
        ] {
            assert_eq!(run(opt, dx, dy, 7).0, portrait(dx, dy, 7));
        }
        for bad in [
            Settings {
                correction_strength: f32::NAN,
                ..s
            },
            Settings {
                gaze_yaw_low: 40.,
                ..s
            },
            Settings {
                blink_sensitivity: -0.1,
                ..s
            },
            Settings {
                gaze_pitch_high: 91.,
                ..s
            },
        ] {
            assert!(Tracker::new(bad).is_err());
        }
    }

    #[test]
    fn eye_contact_rejects_patterned_backgrounds_and_occluded_eyes() {
        let mut seed = 123u32;
        let mut tracker = Tracker::new(Settings::default()).unwrap();
        for size in [0, 3, 7, 16] {
            let mut data = Vec::with_capacity(W * H * 4);
            for row in 0..H {
                for col in 0..W {
                    seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                    let v = if size == 0 {
                        (seed >> 24) as u8
                    } else if (row / size + col / size) % 2 == 0 {
                        24
                    } else {
                        228
                    };
                    data.extend([v, v, v, 255]);
                }
            }
            let original = data.clone();
            let m = tracker.filter_bgra(&mut data, W, H).unwrap();
            assert_eq!(m.state, State::NoFace, "pattern {size} {m:?}");
            assert!(original == data);
        }
        let mut open = portrait(4, 0, 7);
        tracker.filter_bgra(&mut open, W, H).unwrap();
        let closed = portrait(4, 0, 0);
        let mut wink = portrait(4, 0, 7);
        for (a, b) in wink.chunks_exact_mut(4 * W).zip(closed.chunks_exact(4 * W)) {
            a[..2 * W].copy_from_slice(&b[..2 * W]);
        }
        let old = wink.clone();
        let m = tracker.filter_bgra(&mut wink, W, H).unwrap();
        assert_eq!(m.state, State::Blink, "{m:?}");
        assert!(wink == old);
    }

    #[test]
    fn eye_contact_shifted_socket_after_blink_waits_for_a_consistent_pair() {
        let mut tracker = Tracker::new(Settings::default()).unwrap();
        let mut frame = portrait(4, 0, 7);
        tracker.filter_bgra(&mut frame, W, H).unwrap();
        let mut blink = portrait(4, 0, 0);
        tracker.filter_bgra(&mut blink, W, H).unwrap();
        // A strong response near the inner corner of one reopening eye
        // should not cause a jump to a narrower pair of landmarks.
        let mut ambiguous = portrait(4, 0, 7);
        for row in ambiguous.chunks_exact_mut(W * 4) {
            row.copy_within(108 * 4..148 * 4, 92 * 4);
            for pixel in row[132 * 4..148 * 4].chunks_exact_mut(4) {
                pixel.copy_from_slice(&[110, 156, 197, 255]);
            }
        }
        let old = ambiguous.clone();
        let m = tracker.filter_bgra(&mut ambiguous, W, H).unwrap();
        assert_ne!(m.state, State::Corrected, "{m:?}");
        assert!(old == ambiguous);
        let mut reopened = portrait(-4, 0, 7);
        let result = tracker.filter_bgra(&mut reopened, W, H).unwrap();
        assert_eq!(result.state, State::Corrected);
        for (eye, cx) in result.face.unwrap().eyes.iter().zip(EYES) {
            assert!((eye.iris.x - (cx - 4) as f32).abs() < 1.);
        }
    }

    #[test]
    fn eye_contact_subsampled_detection_projects_shifts_to_the_full_raster() {
        let input = portrait(4, 0, 7);
        let mut tracker = Tracker::new(Settings {
            analysis_width: W,
            temporal_smoothing: 0.,
            ..Settings::default()
        })
        .unwrap();
        let mut full = Vec::new();
        for row in input.chunks_exact(4 * W) {
            for _ in 0..2 {
                for px in row.chunks_exact(4) {
                    full.extend_from_slice(px);
                    full.extend_from_slice(px);
                }
            }
        }
        let m = tracker.filter_bgra(&mut full, W * 2, H * 2).unwrap();
        assert_eq!(m.state, State::Corrected);
        for (eye, cx) in m.face.unwrap().eyes.iter().zip(EYES) {
            assert!((eye.iris.x - (cx + 4) as f32 * 2. - 0.5).abs() < 2.);
            assert!(eye.shift.x < -6.);
        }
    }

    #[test]
    fn eye_contact_explicit_workers_exceed_topology_and_are_deterministic() {
        let s = Settings::default();
        let (single, _) = run(Settings { workers: 1, ..s }, 4, 0, 7);
        let requested = std::thread::available_parallelism().map_or(2, |n| n.get() + 1);
        let (parallel, m) = run(
            Settings {
                workers: requested,
                ..s
            },
            4,
            0,
            7,
        );
        assert_eq!(m.workers, requested);
        assert_eq!(single, parallel);
        let (_, m) = run(s, 4, 0, 7);
        if requested > 2 {
            assert!(m.workers > 1);
        }
    }
}
