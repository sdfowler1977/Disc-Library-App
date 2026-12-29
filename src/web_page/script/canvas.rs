//! In-house Canvas 2D drawing context backed by `crate::motion_graphics`.

use crate::memory_budget::{reserve_dispatch, shared_system_policy, DispatchLease};
use crate::motion_graphics::{
    Color, Contour, FillRule, FontBook, Paint, Painter, Path as GraphicsPath, Pixel, Point, Rect,
    RenderOptions, Surface, TextAlignment, TextBaseline, TextLayout,
};
use crate::web_page::{parse_color, workspace_for_policy, Picture, Rgba};

#[derive(Clone, Debug)]
struct SavedState {
    fill_style: Rgba,
    stroke_style: Rgba,
    line_width: f64,
    global_alpha: f64,
    font_size: f64,
    text_align: String,
    text_baseline: String,
    tx: f64,
    ty: f64,
    sx: f64,
    sy: f64,
}

impl Default for SavedState {
    fn default() -> Self {
        Self {
            fill_style: Rgba::new(0, 0, 0, 255),
            stroke_style: Rgba::new(0, 0, 0, 255),
            line_width: 1.0,
            global_alpha: 1.0,
            font_size: 16.0,
            text_align: "left".into(),
            text_baseline: "top".into(),
            tx: 0.0,
            ty: 0.0,
            sx: 1.0,
            sy: 1.0,
        }
    }
}

#[derive(Clone, Debug)]
enum PathCmd {
    MoveTo(f64, f64),
    LineTo(f64, f64),
    Close,
}

pub(crate) struct Canvas2dContext {
    width: u32,
    height: u32,
    surface: Option<Surface>,
    attachment: Option<(Picture, DispatchLease)>,
    state: SavedState,
    stack: Vec<SavedState>,
    path: Vec<PathCmd>,
    pub fill_style_text: String,
    pub stroke_style_text: String,
    pub font_text: String,
    pub dirty: bool,
}

impl Canvas2dContext {
    pub fn new(width: u32, height: u32, is_2d: bool) -> Result<Self, String> {
        let w = width.max(1);
        let h = height.max(1);
        // GL and GPU render targets store straight RGBA bytes. A shader write
        // replaces the previous pixel, including when its alpha is zero.
        let (surface, attachment) = if is_2d {
            (Some(Surface::new(w, h)?), None)
        } else {
            let count = (w as usize)
                .checked_mul(h as usize)
                .ok_or("Canvas size overflow")?;
            let bytes = count
                .checked_mul(std::mem::size_of::<Rgba>())
                .filter(|&n| n <= isize::MAX as usize)
                .ok_or("Canvas byte size overflow")?;
            let policy = shared_system_policy();
            if bytes > workspace_for_policy(&policy) {
                return Err(format!("Canvas attachment exceeds available memory ({bytes} bytes)"));
            }
            let lease = reserve_dispatch(&policy, bytes as u64, None)
                .map_err(|e| format!("Canvas attachment: {e}"))?;
            let mut pixels = Vec::new();
            pixels
                .try_reserve_exact(count)
                .map_err(|e| format!("Canvas allocation: {e}"))?;
            pixels.resize(count, Rgba::transparent());
            let picture = Picture {
                width: w,
                height: h,
                pixels,
            };
            (None, Some((picture, lease)))
        };
        Ok(Self {
            width: w,
            height: h,
            surface,
            attachment,
            state: SavedState::default(),
            stack: Vec::new(),
            path: Vec::new(),
            fill_style_text: "#000000".into(),
            stroke_style_text: "#000000".into(),
            font_text: "16px sans-serif".into(),
            dirty: false,
        })
    }

    pub fn dimensions(&self) -> (u32, u32) {
        (self.width, self.height)
    }

    pub fn attachment(&mut self) -> Option<&mut Picture> {
        self.attachment.as_mut().map(|(picture, _)| picture)
    }

    pub fn set_fill_style(&mut self, value: &str) {
        self.fill_style_text = value.to_string();
        if let Some(c) = parse_color(value) {
            self.state.fill_style = c;
        }
    }

    pub fn set_stroke_style(&mut self, value: &str) {
        self.stroke_style_text = value.to_string();
        if let Some(c) = parse_color(value) {
            self.state.stroke_style = c;
        }
    }

    pub fn set_line_width(&mut self, w: f64) {
        if w.is_finite() && w > 0.0 {
            self.state.line_width = w;
        }
    }

    pub fn line_width(&self) -> f64 {
        self.state.line_width
    }

    pub fn set_global_alpha(&mut self, a: f64) {
        if a.is_finite() {
            self.state.global_alpha = a.clamp(0.0, 1.0);
        }
    }

    pub fn global_alpha(&self) -> f64 {
        self.state.global_alpha
    }

    pub fn set_font(&mut self, value: &str) {
        self.font_text = value.to_string();
        for tok in value.split_whitespace() {
            if let Some(px) = tok.strip_suffix("px") {
                if let Ok(v) = px.parse::<f64>() {
                    if v.is_finite() && v > 0.0 {
                        self.state.font_size = v;
                        break;
                    }
                }
            }
        }
    }

    pub fn set_text_align(&mut self, value: &str) {
        self.state.text_align = value.to_ascii_lowercase();
    }

    pub fn set_text_baseline(&mut self, value: &str) {
        self.state.text_baseline = value.to_ascii_lowercase();
    }

    pub fn save(&mut self) {
        self.stack.push(self.state.clone());
    }

    pub fn restore(&mut self) {
        if let Some(prev) = self.stack.pop() {
            self.state = prev;
        }
    }

    pub fn translate(&mut self, dx: f64, dy: f64) {
        if dx.is_finite() && dy.is_finite() {
            self.state.tx += dx * self.state.sx;
            self.state.ty += dy * self.state.sy;
        }
    }

    pub fn scale(&mut self, sx: f64, sy: f64) {
        if sx.is_finite() && sy.is_finite() {
            self.state.sx *= sx;
            self.state.sy *= sy;
        }
    }

    fn map_pt(&self, x: f64, y: f64) -> (f64, f64) {
        (
            self.state.tx + x * self.state.sx,
            self.state.ty + y * self.state.sy,
        )
    }

    pub fn clear_rect(&mut self, x: f64, y: f64, w: f64, h: f64) {
        let (x0, y0) = self.map_pt(x, y);
        let (x1, y1) = self.map_pt(x + w, y + h);
        let left = x0.min(x1).floor().max(0.0) as u32;
        let top = y0.min(y1).floor().max(0.0) as u32;
        let right = x0.max(x1).ceil().clamp(0.0, self.width as f64) as u32;
        let bottom = y0.max(y1).ceil().clamp(0.0, self.height as f64) as u32;
        if left == 0 && top == 0 && right >= self.width && bottom >= self.height {
            if let Some(surface) = self.surface.as_mut() {
                surface.fill(Pixel::from_color(Color::bytes(0, 0, 0, 0)));
            }
            self.dirty = true;
            return;
        }
        let Some(old_surface) = self.surface.as_ref() else {
            return;
        };
        let Ok(mut fresh) = Surface::new(self.width, self.height) else {
            return;
        };
        for py in 0..self.height {
            for px in 0..self.width {
                if px >= left && px < right && py >= top && py < bottom {
                    continue;
                }
                if let Some(pix) = old_surface.pixel(px, py) {
                    if pix.a > 0 {
                        fresh.blend(px, py, pix);
                    }
                }
            }
        }
        self.surface = Some(fresh);
        self.dirty = true;
    }

    pub fn fill_rect(&mut self, x: f64, y: f64, w: f64, h: f64) {
        let Ok(opts) = RenderOptions::new(0.25, 0.25) else {
            return;
        };
        let (x0, y0) = self.map_pt(x, y);
        let (x1, y1) = self.map_pt(x + w, y + h);
        let rect = Rect::new(x0.min(x1), y0.min(y1), (x1 - x0).abs(), (y1 - y0).abs());
        if rect.width <= 0.0 || rect.height <= 0.0 {
            return;
        }
        let color = self
            .state
            .fill_style
            .with_alpha_share(self.state.global_alpha);
        let Some(surface) = self.surface.as_mut() else {
            return;
        };
        let mut painter = Painter::new(surface, &opts);
        let path = GraphicsPath::rectangle(rect);
        painter.fill(&path, &Paint::Solid(color.to_color()), FillRule::NonZero);
        self.dirty = true;
    }

    pub fn stroke_rect(&mut self, x: f64, y: f64, w: f64, h: f64) {
        let lw = self.state.line_width.max(1.0);
        let saved_fill = self.state.fill_style;
        self.state.fill_style = self.state.stroke_style;
        self.fill_rect(x, y, w, lw);
        self.fill_rect(x, y + h - lw, w, lw);
        self.fill_rect(x, y, lw, h);
        self.fill_rect(x + w - lw, y, lw, h);
        self.state.fill_style = saved_fill;
    }

    pub fn begin_path(&mut self) {
        self.path.clear();
    }

    pub fn close_path(&mut self) {
        self.path.push(PathCmd::Close);
    }

    pub fn move_to(&mut self, x: f64, y: f64) {
        let (mx, my) = self.map_pt(x, y);
        self.path.push(PathCmd::MoveTo(mx, my));
    }

    pub fn line_to(&mut self, x: f64, y: f64) {
        let (mx, my) = self.map_pt(x, y);
        self.path.push(PathCmd::LineTo(mx, my));
    }

    pub fn rect(&mut self, x: f64, y: f64, w: f64, h: f64) {
        self.move_to(x, y);
        self.line_to(x + w, y);
        self.line_to(x + w, y + h);
        self.line_to(x, y + h);
        self.close_path();
    }

    pub fn arc(&mut self, cx: f64, cy: f64, radius: f64, start: f64, end: f64, ccw: bool) {
        if !radius.is_finite() || radius <= 0.0 {
            return;
        }
        let mut delta = end - start;
        if ccw {
            while delta > 0.0 {
                delta -= std::f64::consts::TAU;
            }
            if delta == 0.0 {
                return;
            }
        } else {
            while delta < 0.0 {
                delta += std::f64::consts::TAU;
            }
            if delta == 0.0 {
                return;
            }
        }
        let steps = ((delta.abs() * radius.max(8.0) / 3.0).ceil() as usize).clamp(12, 180);
        for s in 0..=steps {
            let t = s as f64 / steps as f64;
            let angle = start + delta * t;
            let px = cx + radius * angle.cos();
            let py = cy + radius * angle.sin();
            if s == 0 && self.path.is_empty() {
                self.move_to(px, py);
            } else {
                self.line_to(px, py);
            }
        }
    }

    pub fn fill(&mut self) {
        let Some(surface) = self.surface.as_mut() else {
            return;
        };
        let Ok(opts) = RenderOptions::new(0.25, 0.25) else {
            return;
        };
        let mut contours = Vec::new();
        let mut cur_points: Vec<Point> = Vec::new();
        for cmd in &self.path {
            match *cmd {
                PathCmd::MoveTo(x, y) => {
                    if cur_points.len() >= 3 {
                        contours.push(Contour::new(std::mem::take(&mut cur_points), true));
                    } else {
                        cur_points.clear();
                    }
                    cur_points.push(Point::new(x, y));
                }
                PathCmd::LineTo(x, y) => {
                    cur_points.push(Point::new(x, y));
                }
                PathCmd::Close => {
                    if cur_points.len() >= 3 {
                        contours.push(Contour::new(std::mem::take(&mut cur_points), true));
                    } else {
                        cur_points.clear();
                    }
                }
            }
        }
        if cur_points.len() >= 3 {
            contours.push(Contour::new(cur_points, true));
        }
        if contours.is_empty() {
            return;
        }
        let gp = GraphicsPath::new(contours);
        let color = self
            .state
            .fill_style
            .with_alpha_share(self.state.global_alpha);
        let mut painter = Painter::new(surface, &opts);
        painter.fill(&gp, &Paint::Solid(color.to_color()), FillRule::NonZero);
        self.dirty = true;
    }

    pub fn stroke(&mut self) {
        let Some(surface) = self.surface.as_mut() else {
            return;
        };
        let Ok(opts) = RenderOptions::new(0.25, 0.25) else {
            return;
        };
        let half = (self.state.line_width * 0.5).max(0.5);
        let color = self
            .state
            .stroke_style
            .with_alpha_share(self.state.global_alpha);
        let paint = Paint::Solid(color.to_color());
        let mut painter = Painter::new(surface, &opts);
        let mut cur: Option<(f64, f64)> = None;
        let mut start_pt: Option<(f64, f64)> = None;
        let draw_seg = |p: &mut Painter, a: (f64, f64), b: (f64, f64)| {
            let dx = b.0 - a.0;
            let dy = b.1 - a.1;
            let len = (dx * dx + dy * dy).sqrt();
            if len < 1e-6 {
                return;
            }
            let nx = -dy / len * half;
            let ny = dx / len * half;
            let gp = GraphicsPath::polygon(vec![
                Point::new(a.0 + nx, a.1 + ny),
                Point::new(b.0 + nx, b.1 + ny),
                Point::new(b.0 - nx, b.1 - ny),
                Point::new(a.0 - nx, a.1 - ny),
            ]);
            p.fill(&gp, &paint, FillRule::NonZero);
        };
        for cmd in &self.path {
            match *cmd {
                PathCmd::MoveTo(x, y) => {
                    cur = Some((x, y));
                    start_pt = Some((x, y));
                }
                PathCmd::LineTo(x, y) => {
                    if let Some(prev) = cur {
                        draw_seg(&mut painter, prev, (x, y));
                    }
                    cur = Some((x, y));
                }
                PathCmd::Close => {
                    if let (Some(prev), Some(first)) = (cur, start_pt) {
                        draw_seg(&mut painter, prev, first);
                    }
                    cur = start_pt;
                }
            }
        }
        self.dirty = true;
    }

    pub fn fill_text(&mut self, text: &str, x: f64, y: f64) {
        let Ok(opts) = RenderOptions::new(0.25, 0.25) else {
            return;
        };
        let book = FontBook::new();
        let Some(font) = book.font("default") else {
            return;
        };
        let (mx, my) = self.map_pt(x, y);
        let alignment = match self.state.text_align.as_str() {
            "center" => TextAlignment::Center,
            "right" | "end" => TextAlignment::Right,
            _ => TextAlignment::Left,
        };
        let baseline = match self.state.text_baseline.as_str() {
            "middle" => TextBaseline::Middle,
            "bottom" | "ideographic" => TextBaseline::Bottom,
            _ => TextBaseline::Top,
        };
        let scale = (self.state.font_size / 14.0).max(0.5);
        let layout = TextLayout::new(alignment, baseline, scale, 0.0, 1.2);
        let color = self
            .state
            .fill_style
            .with_alpha_share(self.state.global_alpha);
        let box_y = if self.state.text_baseline == "alphabetic" {
            (my - self.state.font_size).max(0.0)
        } else {
            my
        };
        let rect = Rect::new(
            mx,
            box_y,
            (f64::from(self.width) - mx).max(self.state.font_size),
            self.state.font_size * 1.5,
        );
        let Some(surface) = self.surface.as_mut() else {
            return;
        };
        let mut painter = Painter::new(surface, &opts);
        painter.draw_text(font, text, rect, &layout, color.to_color());
        self.dirty = true;
    }

    pub fn into_picture(self, leases: &mut Vec<DispatchLease>) -> Option<Picture> {
        if let Some((picture, lease)) = self.attachment {
            // The compositor can use the original RGBA storage without a second allocation.
            leases.push(lease);
            return Some(picture);
        }
        if !self.dirty {
            return None;
        }
        let surface = self.surface.as_ref()?;
        let mut pixels = Vec::with_capacity((self.width * self.height) as usize);
        for px in surface.pixels() {
            let alpha = px.a;
            if alpha == 0 {
                pixels.push(Rgba::transparent());
                continue;
            }
            let a32 = u32::from(alpha);
            pixels.push(Rgba::new(
                (u32::from(px.r) * 255 / a32) as u8,
                (u32::from(px.g) * 255 / a32) as u8,
                (u32::from(px.b) * 255 / a32) as u8,
                (alpha >> 8) as u8,
            ));
        }
        Some(Picture {
            width: self.width,
            height: self.height,
            pixels,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::memory_budget::{enter_local_config, BudgetConfig, Ceiling, ResourceMode};

    #[test]
    fn background_canvas_uses_the_request_budget() {
        let _guard = enter_local_config(BudgetConfig {
            ceiling: Ceiling::Bytes(1023),
            ..Default::default()
        });
        let error = crate::web_page::scheduler::submit_background(Some(1), || {
            Canvas2dContext::new(16, 16, false).err()
        })
        .recv_timeout(std::time::Duration::from_secs(5))
        .unwrap()
        .expect("background rendering must honor the same ceiling");
        assert!(error.contains("memory"), "{error}");
    }

    #[test]
    fn canvas_attachment_checks_bytes_before_allocating_in_each_mode() {
        let config = |mode| BudgetConfig {
            mode,
            ceiling: Ceiling::Bytes(1023),
            ..Default::default()
        };
        for mode in [ResourceMode::Standard, ResourceMode::Performance] {
            let _guard = enter_local_config(config(mode));
            let error = Canvas2dContext::new(16, 16, false)
                .err()
                .expect("256 RGBA pixels need 1024 bytes");
            assert!(error.contains("memory"), "{error}");
        }
        let _guard = enter_local_config(config(ResourceMode::Yolo));
        let mut canvas = Canvas2dContext::new(16, 16, false).unwrap();
        assert_eq!(canvas.attachment().unwrap().pixels.len(), 256);
        let error = Canvas2dContext::new(u32::MAX, u32::MAX, false)
            .err()
            .expect("the byte count must be addressable even in YOLO");
        assert!(error.contains("overflow"), "{error}");
    }
}
