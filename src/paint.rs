use crate::native::Canvas;
pub const BG: u32 = 0x0b0e14;
pub const CHROME: u32 = 0x11151e;
pub const PANEL: u32 = 0x141923;
pub const PANEL_HEAD: u32 = 0x1a202d;
pub const FIELD: u32 = 0x0e121a;
pub const LINE: u32 = 0x252e3f;
pub const LINE_HI: u32 = 0x35445d;
pub const WHITE: u32 = 0xf0f4fa;
pub const SOFT: u32 = 0xa5b4c8;
pub const MUTED: u32 = 0x6f7f96;
pub const CYAN: u32 = 0x3ad6e8;
pub const CYAN_DIM: u32 = 0x143342;
pub const DARK: u32 = 0x07141d;
pub const GREEN: u32 = 0x38ce8a;
pub const AMBER: u32 = 0xf0b048;
pub const RED: u32 = 0xe54d58;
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
                    row[i] = mix(row[i], BG, a.fract())
                }
            }
        }
    }
    /// Sharp pixel-aligned fill for hairlines, active tab indicators, meters and docks.
    pub fn fill_rect(&mut self, x: i32, y: i32, w: i32, h: i32, color: u32) {
        if w <= 0 || h <= 0 {
            return;
        }
        let x0 = self.px(x).max(0);
        let y0 = self.px(y).max(0);
        let x1 = self.px(x + w).min(self.w);
        let y1 = self.px(y + h).min(self.h);
        if x0 >= x1 || y0 >= y1 {
            return;
        }
        let width = self.w;
        let data = self.data();
        for py in y0..y1 {
            let start = (py * width + x0) as usize;
            let end = (py * width + x1) as usize;
            data[start..end].fill(color);
        }
    }
    /// Sharp 1-logical-pixel frame for broadcast monitors, safe guides and dock borders.
    pub fn stroke_rect(&mut self, x: i32, y: i32, w: i32, h: i32, color: u32) {
        if w <= 1 || h <= 1 {
            return;
        }
        self.fill_rect(x, y, w, 1, color);
        self.fill_rect(x, y + h - 1, w, 1, color);
        self.fill_rect(x, y, 1, h, color);
        self.fill_rect(x + w - 1, y, 1, h, color);
    }
    /// DPI-scaled keyboard focus indicator whose physical thickness matches
    /// `LayoutMetrics::at(self.scale).focus_ring`.
    pub fn focus_ring(&mut self, x: i32, y: i32, w: i32, h: i32, color: u32) {
        let metrics = crate::layout_scaling::LayoutMetrics::at(self.scale);
        let region = crate::layout_scaling::Region {
            x: self.px(x),
            y: self.px(y),
            width: self.px(w),
            height: self.px(h),
        };
        let outer = crate::layout_scaling::focus_ring(region, &metrics);
        let t = metrics.focus_ring.max(2);
        let x0 = outer.x.max(0);
        let y0 = outer.y.max(0);
        let x1 = (outer.x + outer.width).min(self.w);
        let y1 = (outer.y + outer.height).min(self.h);
        if x0 >= x1 || y0 >= y1 {
            return;
        }
        let width = self.w;
        let data = self.data();
        for py in y0..y1 {
            let on_tb = py < y0 + t || py >= y1 - t;
            let row_start = (py * width) as usize;
            if on_tb {
                data[row_start + x0 as usize..row_start + x1 as usize].fill(color);
            } else {
                let lx1 = (x0 + t).min(x1);
                let rx0 = (x1 - t).max(x0);
                data[row_start + x0 as usize..row_start + lx1 as usize].fill(color);
                data[row_start + rx0 as usize..row_start + x1 as usize].fill(color);
            }
        }
    }
    /// Recessed track that holds flush segmented controls without blocky pills.
    pub fn seg_track(&mut self, x: i32, y: i32, w: i32, h: i32) {
        self.panel(x, y, w, h, 4, FIELD, LINE);
    }
    /// Pro studio dockable pane with integrated header strip and bottom hairline.
    /// Returns the `y` coordinate where pane body content begins.
    pub fn dock_pane(
        &mut self,
        x: i32,
        y: i32,
        w: i32,
        h: i32,
        title: &str,
        badge: &str,
        badge_color: u32,
    ) -> i32 {
        let head_h = 24;
        self.panel(x, y, w, h, 4, PANEL, LINE);
        self.fill_rect(x + 1, y + 1, w - 2, head_h - 1, PANEL_HEAD);
        self.fill_rect(x + 1, y + head_h, w - 2, 1, LINE);
        let title_w = if badge.is_empty() { w - 16 } else { (w - 116).max(60) };
        self.txt(x + 10, y + 4, title_w, title, 12, true, WHITE);
        if !badge.is_empty() {
            self.text(
                x + w - 110,
                y + 3,
                100,
                18,
                badge,
                11,
                true,
                badge_color,
                2,
            );
        }
        y + head_h + 1
    }
    /// Broadcast PPM horizontal level meter with nominal green, caution amber,
    /// peak crimson zones and crisp peak-hold indicator.
    pub fn meter_h(
        &mut self,
        x: i32,
        y: i32,
        w: i32,
        h: i32,
        level: f32,
        peak: f32,
        muted: bool,
    ) {
        self.fill_rect(x, y, w, h, FIELD);
        self.stroke_rect(x, y, w, h, LINE);
        let inner_w = (w - 4).max(2);
        let inner_h = (h - 4).max(2);
        let segments = (inner_w / 5).clamp(8, 36);
        let seg_w = (inner_w - (segments - 1)) / segments;
        let lvl = level.clamp(0.0, 1.0);
        let pk = peak.clamp(0.0, 1.0);
        let lit = (lvl * segments as f32).round() as i32;
        let peak_seg = ((pk * segments as f32).round() as i32 - 1).clamp(0, segments - 1);
        for i in 0..segments {
            let frac = (i + 1) as f32 / segments as f32;
            let active_col = if muted {
                MUTED
            } else if frac > 0.90 {
                RED
            } else if frac > 0.70 {
                AMBER
            } else {
                GREEN
            };
            let col = if i < lit || (pk > 0.02 && i == peak_seg) {
                active_col
            } else {
                mix(active_col, FIELD, 0.84)
            };
            let sx = x + 2 + i * (seg_w + 1);
            self.fill_rect(sx, y + 2, seg_w.max(2), inner_h, col);
        }
    }
    /// Compact broadcast waveform / signal scope strip with IRE graticule ticks.
    /// Draws ONLY real measured frame luma, chroma, and audio column amplitudes;
    /// when idle (`luma_cols`, `chroma_cols`, and `audio_cols` empty or zero),
    /// renders a clean zero-baseline scope with no synthetic waveform.
    #[allow(clippy::too_many_arguments)]
    pub fn signal_scope(
        &mut self,
        x: i32,
        y: i32,
        w: i32,
        h: i32,
        luma_cols: &[f32],
        chroma_cols: &[f32],
        audio_cols: &[f32],
        live: bool,
    ) {
        self.fill_rect(x, y, w, h, 0x07090e);
        self.stroke_rect(x, y, w, h, LINE);
        // Calibrated graticule lines at 25%, 50%, 75% IRE.
        for frac in [0.25f32, 0.50, 0.75] {
            let gy = y + ((h as f32) * frac) as i32;
            self.fill_rect(x + 1, gy, w - 2, 1, 0x161d29);
        }
        if luma_cols.is_empty() && chroma_cols.is_empty() && audio_cols.is_empty() {
            return;
        }
        let cols = ((w - 8) / 4).clamp(12, 72) as usize;
        let base_y = y + h - 3;
        let max_h = (h - 6).max(4) as f32;
        let sample_at = |bins: &[f32], i: usize| -> f32 {
            if bins.is_empty() {
                0.0
            } else {
                let idx = (i * bins.len() / cols).min(bins.len() - 1);
                bins[idx].clamp(0.0, 1.0)
            }
        };
        let l_col = if live { CYAN } else { mix(CYAN, MUTED, 0.45) };
        let c_col = if live { GREEN } else { mix(GREEN, MUTED, 0.50) };
        let a_col = if live { AMBER } else { mix(AMBER, MUTED, 0.50) };
        for i in 0..cols {
            let wl = sample_at(luma_cols, i);
            let wc = sample_at(chroma_cols, i);
            let wa = sample_at(audio_cols, i);
            let bx = x + 4 + (i as i32) * 4;
            let hl = (wl * max_h).round() as i32;
            let hc = (wc * max_h).round() as i32;
            let ha = (wa * max_h).round() as i32;
            if hl > 0 {
                self.fill_rect(bx, base_y - hl, 2, hl, mix(l_col, 0x07090e, 0.35));
            }
            if hc > 0 {
                self.fill_rect(bx, base_y - hc, 2, 2.min(hc), c_col);
            }
            if ha > 0 {
                self.fill_rect(bx + 2, base_y - ha, 1, ha, mix(a_col, 0x07090e, 0.40));
            }
        }
    }

    /// Blit a top-down BGRA8888 frame (`src_w x src_h`) aspect-fitted inside `(x, y, w, h)`.
    #[allow(clippy::too_many_arguments)]
    pub fn blit_bgra_fit(
        &mut self,
        x: i32,
        y: i32,
        w: i32,
        h: i32,
        src_w: u32,
        src_h: u32,
        bgra: &[u8],
    ) -> bool {
        let sw = src_w as usize;
        let sh = src_h as usize;
        if w <= 2 || h <= 2 || sw == 0 || sh == 0 || bgra.len() < sw.saturating_mul(sh).saturating_mul(4) {
            return false;
        }
        let px0 = self.px(x).max(0);
        let py0 = self.px(y).max(0);
        let px1 = self.px(x + w).min(self.w);
        let py1 = self.px(y + h).min(self.h);
        let avail_w = px1 - px0;
        let avail_h = py1 - py0;
        if avail_w <= 2 || avail_h <= 2 {
            return false;
        }
        let (fit_w, fit_h) = if (avail_w as i64) * (sh as i64) <= (avail_h as i64) * (sw as i64) {
            let fw = avail_w;
            let fh = ((avail_w as i64 * sh as i64) / sw as i64).max(1) as i32;
            (fw, fh)
        } else {
            let fh = avail_h;
            let fw = ((avail_h as i64 * sw as i64) / sh as i64).max(1) as i32;
            (fw, fh)
        };
        let dx0 = px0 + (avail_w - fit_w) / 2;
        let dy0 = py0 + (avail_h - fit_h) / 2;
        let dx1 = (dx0 + fit_w).min(self.w);
        let dy1 = (dy0 + fit_h).min(self.h);
        let canvas_w = self.w as usize;
        let data = self.data();
        for py in dy0.max(0)..dy1 {
            let sy = (((py - dy0) as usize) * sh / (fit_h as usize)).min(sh - 1);
            let src_row = sy * sw * 4;
            let dst_row = (py as usize) * canvas_w;
            for px in dx0.max(0)..dx1 {
                let sx = (((px - dx0) as usize) * sw / (fit_w as usize)).min(sw - 1);
                let sp = src_row + sx * 4;
                let rgb = (u32::from(bgra[sp + 2]) << 16)
                    | (u32::from(bgra[sp + 1]) << 8)
                    | u32::from(bgra[sp]);
                data[dst_row + px as usize] = rgb;
            }
        }
        true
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
            "studio" => &[
                (-8, -5, 8, -5),
                (8, -5, 8, 5),
                (8, 5, -8, 5),
                (-8, 5, -8, -5),
                (0, -5, 0, 5),
            ],
            "mixer" => &[
                (-6, -6, -6, 6),
                (0, -6, 0, 6),
                (6, -6, 6, 6),
                (-8, -2, -4, -2),
                (-2, 2, 2, 2),
                (4, -3, 8, -3),
            ],
            "loop_start" => &[(-6, -6, -6, 6), (-6, 0, 2, 0), (2, 0, -2, -3), (2, 0, -2, 3)],
            "loop_end" => &[(6, -6, 6, 6), (6, 0, -2, 0), (-2, 0, 2, -3), (-2, 0, 2, 3)],
            _ => &[],
        };
        for (a, b, d, e) in lines {
            self.line(x + a, y + b, x + d, y + e, 1.85, c)
        }
    }
}
