use crate::native::Canvas;
pub const WHITE: u32 = 0xf2f7ff;
pub const SOFT: u32 = 0xa6b9cd;
pub const MUTED: u32 = 0x849ab3;
pub const CYAN: u32 = 0x61dfe8;
pub const DARK: u32 = 0x061825;
pub const LINE: u32 = 0x243649;
pub const PANEL: u32 = 0x0e1927;
pub const FIELD: u32 = 0x142437;
pub const GREEN: u32 = 0x61dfaf;
pub const AMBER: u32 = 0xffc684;
pub fn mix(a: u32, b: u32, t: f32) -> u32 {
    let t = (t.clamp(0., 1.) * 256.) as u32;
    let k = |n: u32| ((((a >> n) & 255) * (256 - t) + ((b >> n) & 255) * t) >> 8) << n;
    k(16) | k(8) | k(0)
}
impl Canvas {
    pub fn panel(&mut self, x: i32, y: i32, w: i32, h: i32, r: i32, fill: u32, line: u32) {
        let (x0, y0, x1, y1, r) = (
            self.px(x),
            self.px(y),
            self.px(x + w),
            self.px(y + h),
            self.px(r) as f32,
        );
        let width = self.w;
        let height = self.h;
        let border = self.scale.max(1.0);
        let data = self.data();
        for y in y0.max(0)..y1.min(height) {
            let v = ((y - y0).min(y1 - 1 - y) as f32 + 0.5).min(r);
            let a = if v >= r {
                0.
            } else {
                r - (v * (2. * r - v)).sqrt()
            };
            let b = if v < border && r >= border {
                (x1 - x0) as f32
            } else if r > border {
                r - ((r - border).powi(2) - (r - v).powi(2)).max(0.).sqrt()
            } else {
                0.
            };
            let start = (x0 + a.floor() as i32).max(0);
            let end = (x1 - a.floor() as i32).min(width);
            if start >= end {
                continue;
            }
            let row = &mut data[(y * width + start) as usize..(y * width + end) as usize];
            let count = row.len();
            let edge = ((b - a.floor()).ceil() as usize).min(count / 2);
            if edge >= count / 2 {
                row.fill(line)
            } else {
                row[..edge].fill(line);
                row[edge..count - edge].fill(fill);
                row[count - edge..].fill(line)
            }
            if a.fract() > 0. {
                for i in [0, count - 1] {
                    row[i] = mix(row[i], 0x09121e, a.fract())
                }
            }
        }
    }
    pub fn txt(&mut self, x: i32, y: i32, w: i32, s: &str, n: i32, b: bool, c: u32) {
        self.text(x, y, w, n + 8, s, n, b, c, 0)
    }
    pub fn center(&mut self, x: i32, y: i32, w: i32, h: i32, s: &str, n: i32, b: bool, c: u32) {
        self.text(x, y, w, h, s, n, b, c, 1)
    }
    pub fn dot(&mut self, x: i32, y: i32, r: i32, c: u32) {
        self.panel(x - r, y - r, 2 * r, 2 * r, r, c, c)
    }
    pub fn line(&mut self, x: i32, y: i32, u: i32, v: i32, thick: f32, c: u32) {
        let (x, y, u, v) = (
            self.px(x) as f32,
            self.px(y) as f32,
            self.px(u) as f32,
            self.px(v) as f32,
        );
        let w = self.w;
        let h = self.h;
        let r = thick * self.scale / 2.;
        let data = self.data();
        let (dx, dy) = (u - x, v - y);
        let dd = (dx * dx + dy * dy).max(0.001);
        for py in ((y.min(v) - r - 1.) as i32).max(0)..((y.max(v) + r + 2.) as i32).min(h) {
            for px in ((x.min(u) - r - 1.) as i32).max(0)..((x.max(u) + r + 2.) as i32).min(w) {
                let (a, b) = (px as f32 - x, py as f32 - y);
                let t = ((a * dx + b * dy) / dd).clamp(0., 1.);
                let dist = ((a - t * dx).powi(2) + (b - t * dy).powi(2)).sqrt();
                if dist < r + 0.5 {
                    let k = (py * w + px) as usize;
                    data[k] = mix(data[k], c, r + 0.5 - dist)
                }
            }
        }
    }
    pub fn disc(&mut self, cx: i32, cy: i32, rad: i32, large: bool) {
        let w = self.w;
        let h = self.h;
        let x = self.px(cx);
        let y = self.px(cy);
        let r = self.px(rad);
        let bound = if large {
            (r as f32 * 1.26) as i32
        } else {
            r + 1
        };
        let data = self.data();
        for j in (y - bound).max(0)..(y + bound).min(h) {
            for i in (x - bound).max(0)..(x + bound).min(w) {
                let a = (i - x) as f32 / r as f32;
                let b = (j - y) as f32 / r as f32;
                let d = (a * a + b * b).sqrt();
                let idx = (j * w + i) as usize;
                let bg = data[idx];
                let angle = b.atan2(a);
                let spin = (angle * 2. + 1.38).cos() * 0.5 + 0.5;
                let inner = if large { 0.135 } else { 0.22 };
                let mut col = if d > 1. {
                    let mut f = 0.4 * (1. - (d - 1.) * 4.).max(0.).powi(2);
                    if large && ((d - 1.11).abs() < 0.004 || (d - 1.245).abs() < 0.004) {
                        f += 0.29
                    }
                    mix(bg, 0x257d9b, f)
                } else if d < inner {
                    bg
                } else if d < inner + 0.017 {
                    0xa2ecfa
                } else if d < 0.29 {
                    mix(0x0b1b30, 0x699aba, spin * 0.7)
                } else if d < 0.304 {
                    0x091626
                } else if d < 0.316 {
                    0x76b8ce
                } else {
                    let sheen = (angle * 2. - 0.15).cos() * 0.5 + 0.5;
                    let bands = 0.055 * (d * 330.).sin() + 0.027 * (d * 634.).cos();
                    let mut c = mix(0x0e2541, 0x2f75b8, 0.08 + spin * 0.75 + bands);
                    c = mix(c, 0x6f52c0, 0.7 * sheen.powi(5));
                    c = mix(c, 0x33d9db, (angle * 2. + 1.8).cos().max(0.).powi(4) * 0.78);
                    c = mix(c, 0xb2e8fa, spin.powi(18) * 0.79 + bands);
                    c = mix(c, 0xcda9ff, sheen.powi(25) * 0.66);
                    if d > 0.977 {
                        mix(c, 0xc6f8ff, 0.77)
                    } else if d > 0.964 {
                        0x1d3654
                    } else {
                        c
                    }
                };
                if !large && d > 0.29 && d < 0.98 {
                    col = mix(0x3893b4, 0x96fff6, spin)
                }
                data[idx] = col;
            }
        }
    }
    /// Draw a decoded picture into the surface.
    ///
    /// The picture is scaled into the rectangle it is given and the nearest
    /// source pixel is read, so a picture that carries a ratio other than the
    /// rectangle's keeps the ratio it arrived with.
    ///
    /// The reader is given the index of a pixel in the picture's own buffer,
    /// which is `width` pixels wide and `height` pixels high.
    pub fn video<F>(
        &mut self,
        x: i32,
        y: i32,
        w: i32,
        h: i32,
        width: u32,
        height: u32,
        mut read: F,
    ) where
        F: FnMut(usize) -> u32,
    {
        if w <= 0 || h <= 0 || width == 0 || height == 0 {
            return;
        }
        let (x0, y0, w, h) = (self.px(x), self.px(y), self.px(w), self.px(h));
        if w <= 0 || h <= 0 {
            return;
        }
        let surface_width = self.w;
        let surface_height = self.h;
        let source_width = width as usize;
        let source_height = height as usize;
        let data = self.data();
        for j in 0..h {
            let y = y0 + j;
            if y < 0 || y >= surface_height {
                continue;
            }
            let source_row = j as usize * source_height / h as usize;
            for i in 0..w {
                let x = x0 + i;
                if x < 0 || x >= surface_width {
                    continue;
                }
                let source_column = i as usize * source_width / w as usize;
                data[(y * surface_width + x) as usize] =
                    read(source_row * source_width + source_column);
            }
        }
    }

    /// Draw a decoded RGB24 picture with optional before/after split comparison,
    /// letterboxed to preserve its aspect ratio inside `(x, y, w, h)`.
    pub fn video_compare(
        &mut self,
        x: i32,
        y: i32,
        w: i32,
        h: i32,
        before_w: usize,
        before_h: usize,
        before_rgb: &[u8],
        after: Option<(usize, usize, &[u8])>,
        split_percent: Option<u8>,
    ) {
        if w <= 0 || h <= 0 || before_w == 0 || before_h == 0 || before_rgb.len() < before_w * before_h * 3 {
            return;
        }
        let fit_scale = (w as f64 / before_w as f64).min(h as f64 / before_h as f64);
        let draw_w = ((before_w as f64 * fit_scale).round() as i32).clamp(1, w);
        let draw_h = ((before_h as f64 * fit_scale).round() as i32).clamp(1, h);
        let ox = x + (w - draw_w) / 2;
        let oy = y + (h - draw_h) / 2;
        let (x0, y0, pw, ph) = (self.px(ox), self.px(oy), self.px(draw_w), self.px(draw_h));
        if pw <= 0 || ph <= 0 {
            return;
        }
        let split_col = split_percent.map(|p| ((pw as usize * p.min(100) as usize) / 100) as i32);
        let surface_width = self.w;
        let surface_height = self.h;
        let data = self.data();
        for j in 0..ph {
            let py = y0 + j;
            if py < 0 || py >= surface_height {
                continue;
            }
            let by = j as usize * before_h / ph as usize;
            for i in 0..pw {
                let px = x0 + i;
                if px < 0 || px >= surface_width {
                    continue;
                }
                let use_after = match (after, split_col) {
                    (Some(_), Some(col)) => i >= col,
                    (Some(_), None) => true,
                    (None, _) => false,
                };
                let pixel = if let (true, Some((aw, ah, argb))) = (use_after, after) {
                    if aw > 0 && ah > 0 && argb.len() >= aw * ah * 3 {
                        let ay = j as usize * ah / ph as usize;
                        let ax = i as usize * aw / pw as usize;
                        let at = (ay * aw + ax) * 3;
                        ((argb[at] as u32) << 16)
                            | ((argb[at + 1] as u32) << 8)
                            | (argb[at + 2] as u32)
                    } else {
                        0
                    }
                } else {
                    let bx = i as usize * before_w / pw as usize;
                    let at = (by * before_w + bx) * 3;
                    ((before_rgb[at] as u32) << 16)
                        | ((before_rgb[at + 1] as u32) << 8)
                        | (before_rgb[at + 2] as u32)
                };
                data[(py * surface_width + px) as usize] = pixel;
            }
        }
        if let (Some(_), Some(p)) = (after, split_percent) {
            if p > 0 && p < 100 {
                let line_x = ox + (draw_w * p as i32) / 100;
                self.line(line_x, oy, line_x, oy + draw_h, 2.0, CYAN);
            }
        }
    }
    pub fn icon(&mut self, x: i32, y: i32, k: &str, c: u32) {
        let lines: &[(i32, i32, i32, i32)] = match k {
            "plus" => &[(-6, 0, 6, 0), (0, -6, 0, 6)],
            "folder" => &[
                (-9, -6, -3, -6),
                (-3, -6, 0, -3),
                (0, -3, 8, -3),
                (8, -3, 8, 6),
                (8, 6, -9, 6),
                (-9, 6, -9, -6),
                (-8, 0, 8, 0),
            ],
            "go" => &[(-2, -5, 3, 0), (3, 0, -2, 5)],
            "back" => &[(2, -5, -3, 0), (-3, 0, 2, 5)],
            "close" => &[(-5, -5, 5, 5), (5, -5, -5, 5)],
            "ok" => &[(-6, 0, -2, 4), (-2, 4, 6, -5)],
            "controls" => &[
                (-8, -5, 8, -5),
                (-8, 1, 8, 1),
                (-8, 7, 8, 7),
                (-3, -7, -3, -3),
                (3, -1, 3, 3),
                (-1, 5, -1, 9),
            ],
            "queue" => &[
                (-8, -6, -6, -6),
                (-8, 0, -6, 0),
                (-8, 6, -6, 6),
                (-2, -6, 8, -6),
                (-2, 0, 8, 0),
                (-2, 6, 8, 6),
            ],
            "play" => &[(-4, -6, 5, 0), (5, 0, -4, 6), (-4, 6, -4, -6)],
            _ => &[],
        };
        for (a, b, d, e) in lines {
            self.line(x + a, y + b, x + d, y + e, 1.85, c)
        }
    }
}
