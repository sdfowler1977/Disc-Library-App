//! Pure-Rust self-owned HTML5 / CSS / SVG / Canvas / JS overlay engine for
//! `SourceKind::Browser` (zero external WebView, zero CEF, zero `unsafe`).
//!
//! Capabilities:
//! - HTML5 tokenizer & DOM tree builder (`div`, `section`, `header`, `footer`,
//!   `nav`, `main`, `article`, `span`, `p`, `h1`..`h6`, `ul`, `ol`, `li`,
//!   `table`, `tr`, `td`, `th`, `img`, `svg`, `canvas`, `style`, `script`,
//!   `link`, `br`, `hr`, self-closing elements, attributes, entities).
//! - CSS stylesheet & inline style engine with selector specificity (`tag`,
//!   `.class`, `#id`, compound `tag.class`, descendant `A B`, child `A > B`,
//!   comma-separated selectors, custom CSS injection, and external local
//!   `<link rel="stylesheet">` loading).
//! - Supported CSS properties: `background`, `background-color`,
//!   `linear-gradient(...)`, `color`, `border`, `border-color`, `border-width`,
//!   `border-radius`, `box-shadow`, `opacity`, `display` (`block`, `flex`,
//!   `inline`, `inline-block`, `none`), `flex-direction` (`row`, `column`),
//!   `justify-content` (`flex-start`, `center`, `flex-end`, `space-between`,
//!   `space-around`), `align-items` (`flex-start`, `center`, `flex-end`,
//!   `stretch`), `gap`, `width`, `height`, `min-width`, `min-height`,
//!   `padding`, `padding-{top,right,bottom,left}`, `margin`,
//!   `margin-{top,right,bottom,left}`, `position` (`static`, `relative`,
//!   `absolute`), `left`, `top`, `right`, `bottom`, `font-size`,
//!   `font-weight`, `text-align`, `overflow`, `z-index`.
//! - Anti-aliased 2D BGRA software rasterizer: rounded rectangles with border &
//!   drop shadow, linear gradients, Porter-Duff alpha compositing, clip rects,
//!   scalable bitmap text with word-wrapping & alignment, inline `<svg>` vector
//!   primitives (`rect`, `circle`, `ellipse`, `line`, `polygon`, `polyline`,
//!   `text`), `<canvas>` 2D immediate surface, and `<img>` local/data-URI
//!   blitting routed through the R16-budgeted image decoder.
//! - Embedded pure-Rust JS subset interpreter driving live broadcast overlays,
//!   clocks, scoreboards, and animations (`let`/`const`/`var`, numbers, strings,
//!   booleans, arithmetic/comparison/logical/ternary expressions, `if`/`else`,
//!   `for`/`while`, functions, `document.getElementById`/`querySelector`,
//!   `.textContent`/`.innerHTML`/`.style.*`/`.setAttribute`,
//!   `canvas.getContext('2d')` with `clearRect`/`fillRect`/`strokeRect`/
//!   `fillText`/`fillStyle`/`strokeStyle`/`font`, `Math.*`, `Date.now()`,
//!   `String`/`Number`, `requestAnimationFrame(cb)`, and `setInterval(cb, ms)`
//!   ticked live on every Studio frame).

use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};

use super::sources::{decode_studio_image_to_bgra_budgeted, glyph_5x7};

pub type R<T> = Result<T, String>;

/// One DOM node stored in a flat arena owned by [`BrowserDocument`].
#[derive(Clone, Debug)]
pub struct DomNode {
    pub id: usize,
    pub parent: Option<usize>,
    pub children: Vec<usize>,
    pub kind: NodeKind,
}

#[derive(Clone, Debug)]
pub enum NodeKind {
    Document,
    Element {
        tag: String,
        attrs: HashMap<String, String>,
    },
    Text(String),
}

impl DomNode {
    pub fn tag(&self) -> Option<&str> {
        match &self.kind {
            NodeKind::Element { tag, .. } => Some(tag.as_str()),
            _ => None,
        }
    }

    pub fn attr(&self, name: &str) -> Option<&str> {
        match &self.kind {
            NodeKind::Element { attrs, .. } => {
                attrs.get(&name.to_ascii_lowercase()).map(String::as_str)
            }
            _ => None,
        }
    }

    pub fn set_attr(&mut self, name: &str, value: String) {
        if let NodeKind::Element { attrs, .. } = &mut self.kind {
            attrs.insert(name.to_ascii_lowercase(), value);
        }
    }
}

/// One CSS rule parsed from `<style>`, `<link>`, or user custom CSS.
#[derive(Clone, Debug)]
pub struct CssRule {
    pub selectors: Vec<CssSelector>,
    pub declarations: Vec<(String, String)>,
    pub order: usize,
}

#[derive(Clone, Debug)]
pub struct CssSelector {
    /// Right-to-left chain of `(combinator_to_parent, simple_selector)`.
    pub parts: Vec<(Combinator, SimpleSelector)>,
    pub specificity: (u32, u32, u32),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Combinator {
    None,
    Descendant,
    Child,
}

#[derive(Clone, Debug, Default)]
pub struct SimpleSelector {
    pub tag: Option<String>,
    pub id: Option<String>,
    pub classes: Vec<String>,
    pub universal: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DisplayMode {
    Block,
    Flex,
    Inline,
    None,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FlexDirection {
    Row,
    Column,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum JustifyContent {
    Start,
    Center,
    End,
    SpaceBetween,
    SpaceAround,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AlignItems {
    Start,
    Center,
    End,
    Stretch,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PositionMode {
    Static,
    Relative,
    Absolute,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TextAlign {
    Left,
    Center,
    Right,
}

#[derive(Clone, Debug)]
pub enum BackgroundPaint {
    Solid([u8; 4]),
    LinearGradient {
        angle_deg: f32,
        start: [u8; 4],
        end: [u8; 4],
    },
}

#[derive(Clone, Copy, Debug)]
pub struct BoxShadow {
    pub dx: f32,
    pub dy: f32,
    pub blur: f32,
    pub color: [u8; 4],
}

#[derive(Clone, Copy, Debug)]
pub enum Length {
    Auto,
    Px(f32),
    Percent(f32),
}

#[derive(Clone, Debug)]
pub struct ComputedStyle {
    pub display: DisplayMode,
    pub flex_direction: FlexDirection,
    pub justify_content: JustifyContent,
    pub align_items: AlignItems,
    pub gap: f32,
    pub position: PositionMode,
    pub left: Length,
    pub top: Length,
    pub right: Length,
    pub bottom: Length,
    pub width: Length,
    pub height: Length,
    pub min_width: f32,
    pub min_height: f32,
    pub padding: [f32; 4], // top, right, bottom, left
    pub margin: [f32; 4],
    pub background: Option<BackgroundPaint>,
    pub color: [u8; 4],
    pub border_width: f32,
    pub border_color: [u8; 4],
    pub border_radius: f32,
    pub box_shadow: Option<BoxShadow>,
    pub opacity: f32,
    pub font_size: f32,
    pub bold: bool,
    pub text_align: TextAlign,
    pub overflow_hidden: bool,
    pub z_index: i32,
}

impl Default for ComputedStyle {
    fn default() -> Self {
        Self {
            display: DisplayMode::Block,
            flex_direction: FlexDirection::Row,
            justify_content: JustifyContent::Start,
            align_items: AlignItems::Stretch,
            gap: 0.0,
            position: PositionMode::Static,
            left: Length::Auto,
            top: Length::Auto,
            right: Length::Auto,
            bottom: Length::Auto,
            width: Length::Auto,
            height: Length::Auto,
            min_width: 0.0,
            min_height: 0.0,
            padding: [0.0; 4],
            margin: [0.0; 4],
            background: None,
            color: [255, 255, 255, 255],
            border_width: 0.0,
            border_color: [0, 0, 0, 0],
            border_radius: 0.0,
            box_shadow: None,
            opacity: 1.0,
            font_size: 16.0,
            bold: false,
            text_align: TextAlign::Left,
            overflow_hidden: false,
            z_index: 0,
        }
    }
}

/// Immediate-mode 2D bitmap backing a `<canvas>` element driven by scripts.
#[derive(Clone, Debug)]
pub struct CanvasSurface {
    pub width: u32,
    pub height: u32,
    pub bgra: Vec<u8>,
    pub fill_style: [u8; 4],
    pub stroke_style: [u8; 4],
    pub font_size: f32,
}

impl CanvasSurface {
    pub fn new(width: u32, height: u32) -> Self {
        let w = width.clamp(2, 4096);
        let h = height.clamp(2, 4096);
        Self {
            width: w,
            height: h,
            bgra: vec![0u8; w as usize * h as usize * 4],
            fill_style: [255, 255, 255, 255],
            stroke_style: [255, 255, 255, 255],
            font_size: 16.0,
        }
    }

    pub fn clear_rect(&mut self, x: f32, y: f32, w: f32, h: f32) {
        let x0 = (x.floor() as i32).clamp(0, self.width as i32) as usize;
        let y0 = (y.floor() as i32).clamp(0, self.height as i32) as usize;
        let x1 = ((x + w).ceil() as i32).clamp(0, self.width as i32) as usize;
        let y1 = ((y + h).ceil() as i32).clamp(0, self.height as i32) as usize;
        for py in y0..y1 {
            let row = (py * self.width as usize + x0) * 4;
            let end = (py * self.width as usize + x1) * 4;
            if end > row {
                self.bgra[row..end].fill(0);
            }
        }
    }

    pub fn fill_rect(&mut self, x: f32, y: f32, w: f32, h: f32) {
        let mut fb = FrameBuf {
            w: self.width as usize,
            h: self.height as usize,
            bgra: &mut self.bgra,
        };
        fb.fill_rounded_rect(x, y, w, h, 0.0, self.fill_style, None);
    }

    pub fn stroke_rect(&mut self, x: f32, y: f32, w: f32, h: f32) {
        let mut fb = FrameBuf {
            w: self.width as usize,
            h: self.height as usize,
            bgra: &mut self.bgra,
        };
        fb.stroke_rounded_rect(x, y, w, h, 0.0, 1.0, self.stroke_style, None);
    }

    pub fn fill_text(&mut self, text: &str, x: f32, y: f32) {
        let mut fb = FrameBuf {
            w: self.width as usize,
            h: self.height as usize,
            bgra: &mut self.bgra,
        };
        let scale = ((self.font_size / 8.0).round() as u32).clamp(1, 10);
        let top_y = (y - (scale * 7) as f32).max(0.0);
        fb.draw_text(x, top_y, text, scale, false, self.fill_style, None);
    }
}

#[derive(Clone, Debug)]
struct LayoutBox {
    node_id: usize,
    x: f32,
    y: f32,
    w: f32,
    h: f32,
    style: ComputedStyle,
    children: Vec<LayoutBox>,
}

/// Complete pure-Rust HTML/CSS/SVG/Canvas/JS browser document instance.
pub struct BrowserDocument {
    pub nodes: Vec<DomNode>,
    pub rules: Vec<CssRule>,
    pub canvases: HashMap<usize, CanvasSurface>,
    image_cache: HashMap<String, (u32, u32, Vec<u8>)>,
    base_dir: Option<PathBuf>,
    base_url: Option<String>,
    js: JsRuntime,
    raf_callbacks: Vec<String>,
    intervals: Vec<JsInterval>,
    dirty: bool,
    pub virtual_now_ms: u64,
}

#[derive(Clone, Debug)]
struct JsInterval {
    callback: String,
    period_ms: u64,
    next_fire_ms: u64,
}

impl BrowserDocument {
    /// Parse HTML, `<style>`, local `<link rel="stylesheet">`, optional custom CSS,
    /// and execute inline/external `<script>` blocks.
    pub fn parse(html: &str, custom_css: Option<&str>, base_dir: Option<&Path>) -> R<Self> {
        Self::parse_with_base(html, custom_css, base_dir, None)
    }

    /// Parse HTML with optional local `base_dir` and/or remote `base_url`,
    /// loading `<style>`, local or remote `<link rel="stylesheet">`, inline or
    /// remote `<script src="...">` dependencies (bounded by R16 memory budgets
    /// and per-asset limits), and optional custom CSS.
    pub fn parse_with_base(
        html: &str,
        custom_css: Option<&str>,
        base_dir: Option<&Path>,
        base_url: Option<&str>,
    ) -> R<Self> {
        const MAX_REMOTE_STYLESHEETS: usize = 8;
        const MAX_REMOTE_SCRIPTS: usize = 8;
        const MAX_SUBRESOURCE_BYTES: usize = 512 * 1024;
        const SUBRESOURCE_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(2);

        let nodes = parse_html_dom(html);
        let mut raw_css = String::new();
        let mut scripts = Vec::new();
        let mut canvases = HashMap::new();
        let mut remote_css_fetched = 0usize;
        let mut remote_js_fetched = 0usize;

        for node in &nodes {
            if let NodeKind::Element { tag, attrs } = &node.kind {
                match tag.as_str() {
                    "style" => {
                        raw_css.push_str(&collect_text_content(&nodes, node.id));
                        raw_css.push('\n');
                    }
                    "link" => {
                        let is_css = attrs
                            .get("rel")
                            .is_some_and(|r| r.eq_ignore_ascii_case("stylesheet"));
                        if is_css {
                            if let Some(href) = attrs
                                .get("href")
                                .map(|s| s.trim())
                                .filter(|s| !s.is_empty())
                            {
                                let is_remote = href.starts_with("http://")
                                    || href.starts_with("https://")
                                    || href.starts_with("//")
                                    || base_url.is_some();
                                if is_remote && remote_css_fetched < MAX_REMOTE_STYLESHEETS {
                                    if let Some(url) = super::sources::resolve_browser_url(
                                        base_url.unwrap_or(""),
                                        href,
                                    ) {
                                        remote_css_fetched += 1;
                                        if let Ok(bytes) = super::sources::fetch_browser_url_bytes(
                                            &url,
                                            SUBRESOURCE_TIMEOUT,
                                            MAX_SUBRESOURCE_BYTES,
                                        ) {
                                            raw_css.push_str(&String::from_utf8_lossy(&bytes));
                                            raw_css.push('\n');
                                        }
                                    }
                                } else if let Some(dir) = base_dir {
                                    let p = dir.join(href);
                                    if let Ok(meta) = fs::metadata(&p) {
                                        if meta.len() <= MAX_SUBRESOURCE_BYTES as u64 {
                                            if let Ok(css_txt) = fs::read_to_string(&p) {
                                                raw_css.push_str(&css_txt);
                                                raw_css.push('\n');
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                    "script" => {
                        if let Some(src) =
                            attrs.get("src").map(|s| s.trim()).filter(|s| !s.is_empty())
                        {
                            let is_remote = src.starts_with("http://")
                                || src.starts_with("https://")
                                || src.starts_with("//")
                                || base_url.is_some();
                            if is_remote && remote_js_fetched < MAX_REMOTE_SCRIPTS {
                                if let Some(url) =
                                    super::sources::resolve_browser_url(base_url.unwrap_or(""), src)
                                {
                                    remote_js_fetched += 1;
                                    if let Ok(bytes) = super::sources::fetch_browser_url_bytes(
                                        &url,
                                        SUBRESOURCE_TIMEOUT,
                                        MAX_SUBRESOURCE_BYTES,
                                    ) {
                                        let code = String::from_utf8_lossy(&bytes).into_owned();
                                        if !code.trim().is_empty() {
                                            scripts.push(code);
                                        }
                                    }
                                }
                            } else if let Some(dir) = base_dir {
                                let p = dir.join(src);
                                if let Ok(meta) = fs::metadata(&p) {
                                    if meta.len() <= MAX_SUBRESOURCE_BYTES as u64 {
                                        if let Ok(code) = fs::read_to_string(&p) {
                                            if !code.trim().is_empty() {
                                                scripts.push(code);
                                            }
                                        }
                                    }
                                }
                            }
                        } else {
                            let code = collect_text_content(&nodes, node.id);
                            if !code.trim().is_empty() {
                                scripts.push(code);
                            }
                        }
                    }
                    "canvas" => {
                        let cw = attrs
                            .get("width")
                            .and_then(|s| s.trim().parse::<u32>().ok())
                            .unwrap_or(300);
                        let ch = attrs
                            .get("height")
                            .and_then(|s| s.trim().parse::<u32>().ok())
                            .unwrap_or(150);
                        canvases.insert(node.id, CanvasSurface::new(cw, ch));
                    }
                    _ => {}
                }
            }
        }
        if let Some(extra) = custom_css {
            raw_css.push('\n');
            raw_css.push_str(extra);
        }

        let rules = parse_stylesheet(&raw_css);
        let mut doc = Self {
            nodes,
            rules,
            canvases,
            image_cache: HashMap::new(),
            base_dir: base_dir.map(Path::to_path_buf),
            base_url: base_url.map(str::to_owned),
            js: JsRuntime::default(),
            raf_callbacks: Vec::new(),
            intervals: Vec::new(),
            dirty: true,
            virtual_now_ms: 0,
        };
        for script in scripts {
            doc.exec_script(&script);
        }
        Ok(doc)
    }

    pub fn has_live_timers(&self) -> bool {
        !self.raf_callbacks.is_empty() || !self.intervals.is_empty()
    }

    pub fn is_dirty(&self) -> bool {
        self.dirty
    }

    /// Advance animation frames (`requestAnimationFrame`) and periodic timers
    /// (`setInterval`) by `now_ms`, returning `true` if scripts mutated DOM/canvas.
    pub fn tick(&mut self, now_ms: u64) -> bool {
        self.virtual_now_ms = now_ms;
        let mut ran = false;

        if !self.raf_callbacks.is_empty() {
            let pending = std::mem::take(&mut self.raf_callbacks);
            for cb in pending {
                self.invoke_js_callback(&cb, now_ms as f64);
                ran = true;
            }
        }

        let count = self.intervals.len();
        for idx in 0..count {
            if now_ms >= self.intervals[idx].next_fire_ms {
                let period = self.intervals[idx].period_ms.max(16);
                let cb = self.intervals[idx].callback.clone();
                self.intervals[idx].next_fire_ms = now_ms.saturating_add(period);
                self.invoke_js_callback(&cb, now_ms as f64);
                ran = true;
            }
        }
        if ran {
            self.dirty = true;
        }
        ran
    }

    /// Lay out and rasterize the full DOM tree into `bgra` (`width * height * 4` bytes).
    pub fn render_into(&mut self, width: u32, height: u32, bgra: &mut [u8]) -> R<()> {
        let w = width as usize;
        let h = height as usize;
        if bgra.len() < w * h * 4 {
            return Err("browser render buffer is smaller than viewport dimensions".into());
        }
        bgra[..w * h * 4].fill(0);

        let root_children = self.find_render_roots();
        let default_parent = ComputedStyle::default();
        let mut root_boxes = Vec::new();
        let mut cursor_y = 0.0f32;

        // Apply `html` / `body` background directly to the viewport canvas when set.
        for &id in &root_children {
            let style = self.compute_style(id, &default_parent);
            if matches!(self.nodes[id].tag(), Some("body" | "html")) {
                let mut fb = FrameBuf { w, h, bgra };
                paint_background(&mut fb, 0.0, 0.0, w as f32, h as f32, 0.0, &style, None);
            }
            let layout = self.layout_node(id, 0.0, cursor_y, w as f32, h as f32, &default_parent);
            if style.position != PositionMode::Absolute {
                cursor_y += layout.h + style.margin[0] + style.margin[2];
            }
            root_boxes.push(layout);
        }

        let mut fb = FrameBuf { w, h, bgra };
        for b in &root_boxes {
            self.paint_box(&mut fb, b, None);
        }
        self.dirty = false;
        Ok(())
    }

    fn find_render_roots(&self) -> Vec<usize> {
        // Prefer `<body>` if present; otherwise direct visible children of Document / `<html>`.
        if let Some(body) = self.nodes.iter().find(|n| n.tag() == Some("body")) {
            return vec![body.id];
        }
        if let Some(html) = self.nodes.iter().find(|n| n.tag() == Some("html")) {
            return html
                .children
                .iter()
                .copied()
                .filter(|&cid| {
                    !matches!(
                        self.nodes[cid].tag(),
                        Some("head" | "style" | "script" | "link" | "meta" | "title")
                    )
                })
                .collect();
        }
        self.nodes
            .first()
            .map(|doc| {
                doc.children
                    .iter()
                    .copied()
                    .filter(|&cid| {
                        !matches!(
                            self.nodes[cid].tag(),
                            Some("head" | "style" | "script" | "link" | "meta" | "title")
                        )
                    })
                    .collect()
            })
            .unwrap_or_default()
    }

    fn compute_style(&self, node_id: usize, parent: &ComputedStyle) -> ComputedStyle {
        let mut style = ComputedStyle::default();
        // Inherit typography & color from parent.
        style.color = parent.color;
        style.font_size = parent.font_size;
        style.bold = parent.bold;
        style.text_align = parent.text_align;

        let tag = self.nodes[node_id].tag().unwrap_or("");
        // HTML user-agent defaults.
        match tag {
            "head" | "style" | "script" | "link" | "meta" | "title" => {
                style.display = DisplayMode::None;
                return style;
            }
            "strong" | "b" => {
                style.display = DisplayMode::Inline;
                style.bold = true;
            }
            "span" | "i" | "em" | "a" | "code" | "small" => {
                style.display = DisplayMode::Inline;
            }
            "h1" => {
                style.font_size = 32.0;
                style.bold = true;
                style.margin = [4.0, 0.0, 8.0, 0.0];
            }
            "h2" => {
                style.font_size = 24.0;
                style.bold = true;
                style.margin = [4.0, 0.0, 6.0, 0.0];
            }
            "h3" => {
                style.font_size = 20.0;
                style.bold = true;
                style.margin = [3.0, 0.0, 5.0, 0.0];
            }
            "p" => {
                style.margin = [2.0, 0.0, 6.0, 0.0];
            }
            "ul" | "ol" => {
                style.padding[3] = 18.0;
            }
            "tr" => {
                style.display = DisplayMode::Flex;
                style.flex_direction = FlexDirection::Row;
            }
            "td" | "th" => {
                style.padding = [4.0, 8.0, 4.0, 8.0];
                if tag == "th" {
                    style.bold = true;
                }
            }
            "hr" => {
                style.height = Length::Px(2.0);
                style.background = Some(BackgroundPaint::Solid([160, 160, 160, 200]));
                style.margin = [6.0, 0.0, 6.0, 0.0];
            }
            _ => {}
        }

        // Width/height HTML attributes for <img>, <svg>, <canvas>.
        if matches!(tag, "img" | "svg" | "canvas") {
            if let Some(w_attr) = self.nodes[node_id].attr("width") {
                if let Some(len) = parse_length(w_attr) {
                    style.width = len;
                }
            }
            if let Some(h_attr) = self.nodes[node_id].attr("height") {
                if let Some(len) = parse_length(h_attr) {
                    style.height = len;
                }
            }
        }

        // Collect matching CSS rules sorted by (specificity, source order).
        let mut matched: Vec<((u32, u32, u32), usize, &[(String, String)])> = Vec::new();
        for rule in &self.rules {
            let mut best_spec: Option<(u32, u32, u32)> = None;
            for sel in &rule.selectors {
                if self.matches_selector(node_id, sel) {
                    best_spec = Some(match best_spec {
                        Some(prev) if prev >= sel.specificity => prev,
                        _ => sel.specificity,
                    });
                }
            }
            if let Some(spec) = best_spec {
                matched.push((spec, rule.order, &rule.declarations));
            }
        }
        matched.sort_by_key(|(spec, order, _)| (*spec, *order));
        for (_, _, decls) in matched {
            for (k, v) in decls {
                apply_css_declaration(&mut style, k, v);
            }
        }

        // Inline `style="..."` has highest precedence.
        if let Some(inline) = self.nodes[node_id].attr("style") {
            for (k, v) in parse_declarations(inline) {
                apply_css_declaration(&mut style, &k, &v);
            }
        }
        style
    }

    fn matches_selector(&self, node_id: usize, sel: &CssSelector) -> bool {
        if sel.parts.is_empty() {
            return false;
        }
        let mut idx = sel.parts.len() - 1;
        if !self.matches_simple(node_id, &sel.parts[idx].1) {
            return false;
        }
        let mut cur = node_id;
        while idx > 0 {
            let comb = sel.parts[idx].0;
            idx -= 1;
            let target = &sel.parts[idx].1;
            match comb {
                Combinator::Child => {
                    let Some(p) = self.nodes[cur].parent else {
                        return false;
                    };
                    if !self.matches_simple(p, target) {
                        return false;
                    }
                    cur = p;
                }
                Combinator::Descendant | Combinator::None => {
                    let mut anc = self.nodes[cur].parent;
                    let mut found = None;
                    while let Some(a) = anc {
                        if self.matches_simple(a, target) {
                            found = Some(a);
                            break;
                        }
                        anc = self.nodes[a].parent;
                    }
                    let Some(a) = found else {
                        return false;
                    };
                    cur = a;
                }
            }
        }
        true
    }

    fn matches_simple(&self, node_id: usize, simple: &SimpleSelector) -> bool {
        let NodeKind::Element { tag, attrs } = &self.nodes[node_id].kind else {
            return false;
        };
        if let Some(ref want_tag) = simple.tag {
            if !tag.eq_ignore_ascii_case(want_tag) {
                return false;
            }
        }
        if let Some(ref want_id) = simple.id {
            if attrs.get("id").map(String::as_str) != Some(want_id.as_str()) {
                return false;
            }
        }
        if !simple.classes.is_empty() {
            let node_classes: Vec<&str> = attrs
                .get("class")
                .map(|c| c.split_whitespace().collect())
                .unwrap_or_default();
            for cls in &simple.classes {
                if !node_classes.iter().any(|nc| nc == cls) {
                    return false;
                }
            }
        }
        true
    }

    fn layout_node(
        &mut self,
        node_id: usize,
        origin_x: f32,
        origin_y: f32,
        avail_w: f32,
        avail_h: f32,
        parent_style: &ComputedStyle,
    ) -> LayoutBox {
        let style = self.compute_style(node_id, parent_style);
        if style.display == DisplayMode::None {
            return LayoutBox {
                node_id,
                x: origin_x,
                y: origin_y,
                w: 0.0,
                h: 0.0,
                style,
                children: Vec::new(),
            };
        }

        let tag = self.nodes[node_id].tag().unwrap_or("").to_owned();
        let margin_h = style.margin[1] + style.margin[3];
        let margin_v = style.margin[0] + style.margin[2];
        let pad_h = style.padding[1] + style.padding[3];
        let pad_v = style.padding[0] + style.padding[2];

        // Resolve box position (static/relative/absolute).
        let mut x = origin_x + style.margin[3];
        let mut y = origin_y + style.margin[0];
        if style.position == PositionMode::Absolute {
            x = match style.left {
                Length::Px(px) => px,
                Length::Percent(p) => avail_w * p / 100.0,
                Length::Auto => x,
            };
            y = match style.top {
                Length::Px(py) => py,
                Length::Percent(p) => avail_h * p / 100.0,
                Length::Auto => y,
            };
        } else if style.position == PositionMode::Relative {
            if let Length::Px(dx) = style.left {
                x += dx;
            }
            if let Length::Px(dy) = style.top {
                y += dy;
            }
        }

        // Resolve explicit width or intrinsic width.
        let intrinsic_size = self.intrinsic_element_size(node_id, &tag);
        let box_w = match style.width {
            Length::Px(px) => px.max(style.min_width),
            Length::Percent(p) => (avail_w * p / 100.0).max(style.min_width),
            Length::Auto => {
                if let Some((iw, _)) = intrinsic_size {
                    iw.max(style.min_width)
                } else if style.position == PositionMode::Absolute {
                    self.measure_intrinsic_width(node_id, &style, avail_w)
                        .max(style.min_width)
                } else {
                    (avail_w - margin_h).max(style.min_width).max(0.0)
                }
            }
        };

        // Adjust right/bottom anchors for absolute elements.
        if style.position == PositionMode::Absolute {
            if matches!(style.left, Length::Auto) {
                match style.right {
                    Length::Px(r) => x = (avail_w - r - box_w).max(0.0),
                    Length::Percent(p) => x = (avail_w * (1.0 - p / 100.0) - box_w).max(0.0),
                    Length::Auto => {}
                }
            }
        }

        let inner_x = x + style.padding[3] + style.border_width;
        let inner_y = y + style.padding[0] + style.border_width;
        let inner_w = (box_w - pad_h - style.border_width * 2.0).max(0.0);
        let explicit_h = match style.height {
            Length::Px(ph) => Some(ph.max(style.min_height)),
            Length::Percent(p) => Some((avail_h * p / 100.0).max(style.min_height)),
            Length::Auto => intrinsic_size.map(|(_, ih)| ih.max(style.min_height)),
        };
        let inner_avail_h = explicit_h
            .map(|eh| (eh - pad_v - style.border_width * 2.0).max(0.0))
            .unwrap_or((avail_h - margin_v - pad_v).max(0.0));

        // Direct text height (when an element carries text nodes alongside or without children).
        let child_ids = self.nodes[node_id].children.clone();
        let has_element_children = child_ids
            .iter()
            .any(|&cid| matches!(self.nodes[cid].kind, NodeKind::Element { .. }));

        let mut children_boxes = Vec::new();
        let mut content_h = 0.0f32;

        if matches!(tag.as_str(), "svg" | "canvas" | "img") {
            content_h = intrinsic_size.map(|(_, ih)| ih).unwrap_or(0.0);
        } else if !has_element_children {
            let txt = self.direct_or_inline_text(node_id);
            if !txt.is_empty() {
                let (_, th) = measure_wrapped_text(&txt, style.font_size, inner_w);
                content_h = th;
            }
        } else if style.display == DisplayMode::Flex && style.flex_direction == FlexDirection::Row {
            let flow_children: Vec<usize> = child_ids
                .iter()
                .copied()
                .filter(|&cid| {
                    matches!(self.nodes[cid].kind, NodeKind::Element { .. })
                        && self.compute_style(cid, &style).display != DisplayMode::None
                })
                .collect();
            let count = flow_children.len();
            let gap_total = style.gap * count.saturating_sub(1) as f32;
            let mut measured: Vec<(usize, LayoutBox, bool)> = Vec::with_capacity(count);
            let mut used_w = 0.0f32;
            let mut auto_count = 0usize;
            for &cid in &flow_children {
                let cs = self.compute_style(cid, &style);
                if cs.position == PositionMode::Absolute {
                    let b = self.layout_node(cid, inner_x, inner_y, box_w, inner_avail_h, &style);
                    measured.push((cid, b, true));
                    continue;
                }
                let cw = match cs.width {
                    Length::Px(px) => Some(px),
                    Length::Percent(p) => Some(inner_w * p / 100.0),
                    Length::Auto => None,
                };
                if let Some(w_fixed) = cw {
                    used_w += w_fixed + cs.margin[1] + cs.margin[3];
                    let b = self.layout_node(
                        cid,
                        inner_x,
                        inner_y,
                        w_fixed + cs.margin[1] + cs.margin[3],
                        inner_avail_h,
                        &style,
                    );
                    measured.push((cid, b, false));
                } else {
                    auto_count += 1;
                    let est = self.measure_intrinsic_width(cid, &cs, inner_w);
                    let b = self.layout_node(cid, inner_x, inner_y, est, inner_avail_h, &style);
                    used_w += b.w + cs.margin[1] + cs.margin[3];
                    measured.push((cid, b, false));
                }
            }
            let _ = auto_count;
            let flow_total_w = used_w + gap_total;
            let free_w = (inner_w - flow_total_w).max(0.0);
            let flow_non_abs = measured.iter().filter(|m| !m.2).count();
            let (mut cx, extra_gap) = match style.justify_content {
                JustifyContent::Start => (inner_x, style.gap),
                JustifyContent::Center => (inner_x + free_w * 0.5, style.gap),
                JustifyContent::End => (inner_x + free_w, style.gap),
                JustifyContent::SpaceBetween if flow_non_abs > 1 => {
                    (inner_x, style.gap + free_w / (flow_non_abs - 1) as f32)
                }
                JustifyContent::SpaceAround if flow_non_abs > 0 => {
                    let step = free_w / flow_non_abs as f32;
                    (inner_x + step * 0.5, style.gap + step)
                }
                _ => (inner_x, style.gap),
            };
            let max_child_h = measured
                .iter()
                .filter(|m| !m.2)
                .map(|m| m.1.h + m.1.style.margin[0] + m.1.style.margin[2])
                .fold(0.0f32, f32::max);
            let row_h = explicit_h
                .map(|eh| (eh - pad_v - style.border_width * 2.0).max(max_child_h))
                .unwrap_or(max_child_h);
            for (_, mut cb, is_abs) in measured {
                if !is_abs {
                    let target_x = cx + cb.style.margin[3];
                    let target_y = match style.align_items {
                        AlignItems::Center => inner_y + ((row_h - cb.h) * 0.5).max(0.0),
                        AlignItems::End => inner_y + (row_h - cb.h - cb.style.margin[2]).max(0.0),
                        AlignItems::Start | AlignItems::Stretch => inner_y + cb.style.margin[0],
                    };
                    let dx = target_x - cb.x;
                    let dy = target_y - cb.y;
                    offset_layout_box(&mut cb, dx, dy);
                    cx += cb.w + cb.style.margin[1] + cb.style.margin[3] + extra_gap;
                }
                children_boxes.push(cb);
            }
            content_h = max_child_h;
        } else {
            // Vertical block / flex-column flow.
            let mut cy = inner_y;
            let mut first = true;
            for cid in child_ids {
                match &self.nodes[cid].kind {
                    NodeKind::Element { .. } => {
                        let cs = self.compute_style(cid, &style);
                        if cs.display == DisplayMode::None {
                            continue;
                        }
                        if cs.position == PositionMode::Absolute {
                            let b =
                                self.layout_node(cid, x, y, box_w, inner_avail_h.max(1.0), &style);
                            children_boxes.push(b);
                            continue;
                        }
                        if !first && style.display == DisplayMode::Flex {
                            cy += style.gap;
                        }
                        first = false;
                        let mut cb =
                            self.layout_node(cid, inner_x, cy, inner_w, inner_avail_h, &style);
                        if style.display == DisplayMode::Flex {
                            let target_x = match style.align_items {
                                AlignItems::Center => inner_x + ((inner_w - cb.w) * 0.5).max(0.0),
                                AlignItems::End => {
                                    inner_x + (inner_w - cb.w - cb.style.margin[1]).max(0.0)
                                }
                                _ => cb.x,
                            };
                            let dx = target_x - cb.x;
                            if dx.abs() > 0.01 {
                                offset_layout_box(&mut cb, dx, 0.0);
                            }
                        }
                        cy += cb.h + cb.style.margin[0] + cb.style.margin[2];
                        children_boxes.push(cb);
                    }
                    NodeKind::Text(t) => {
                        let trimmed = collapse_ws(t);
                        if !trimmed.is_empty() {
                            let (_, th) = measure_wrapped_text(&trimmed, style.font_size, inner_w);
                            cy += th;
                        }
                    }
                    NodeKind::Document => {}
                }
            }
            content_h = (cy - inner_y).max(0.0);
        }

        let box_h = explicit_h.unwrap_or_else(|| {
            (content_h + pad_v + style.border_width * 2.0).max(style.min_height)
        });

        // Finalize bottom anchor for absolute elements once box_h is known.
        if style.position == PositionMode::Absolute && matches!(style.top, Length::Auto) {
            let new_y = match style.bottom {
                Length::Px(b) => Some((avail_h - b - box_h).max(0.0)),
                Length::Percent(p) => Some((avail_h * (1.0 - p / 100.0) - box_h).max(0.0)),
                Length::Auto => None,
            };
            if let Some(ny) = new_y {
                let dy = ny - y;
                y = ny;
                for cb in &mut children_boxes {
                    offset_layout_box(cb, 0.0, dy);
                }
            }
        }

        // Sort children by z-index for deterministic painter's order.
        children_boxes.sort_by_key(|b| b.style.z_index);

        LayoutBox {
            node_id,
            x,
            y,
            w: box_w,
            h: box_h,
            style,
            children: children_boxes,
        }
    }

    fn intrinsic_element_size(&mut self, node_id: usize, tag: &str) -> Option<(f32, f32)> {
        match tag {
            "canvas" => self
                .canvases
                .get(&node_id)
                .map(|c| (c.width as f32, c.height as f32)),
            "svg" => {
                let w = self.nodes[node_id]
                    .attr("width")
                    .and_then(|s| parse_px(s))
                    .unwrap_or(100.0);
                let h = self.nodes[node_id]
                    .attr("height")
                    .and_then(|s| parse_px(s))
                    .unwrap_or(100.0);
                Some((w, h))
            }
            "img" => {
                let src = self.nodes[node_id].attr("src")?.to_owned();
                let (iw, ih) = self.load_img_cached(&src).map(|(w, h, _)| (w, h))?;
                Some((iw as f32, ih as f32))
            }
            _ => None,
        }
    }

    fn measure_intrinsic_width(
        &mut self,
        node_id: usize,
        style: &ComputedStyle,
        max_w: f32,
    ) -> f32 {
        let pad_h = style.padding[1] + style.padding[3] + style.border_width * 2.0;
        if let Length::Px(w) = style.width {
            return w;
        }
        let txt = collect_text_content(&self.nodes, node_id);
        let collapsed = collapse_ws(&txt);
        let (tw, _) = measure_wrapped_text(&collapsed, style.font_size, (max_w - pad_h).max(16.0));
        (tw + pad_h).min(max_w).max(pad_h)
    }

    fn direct_or_inline_text(&self, node_id: usize) -> String {
        let mut out = String::new();
        for &cid in &self.nodes[node_id].children {
            match &self.nodes[cid].kind {
                NodeKind::Text(t) => out.push_str(t),
                NodeKind::Element { tag, .. } if tag == "br" => out.push('\n'),
                _ => {}
            }
        }
        collapse_ws(&out)
    }

    fn load_img_cached(&mut self, src: &str) -> Option<(u32, u32, Vec<u8>)> {
        if let Some(hit) = self.image_cache.get(src) {
            return Some(hit.clone());
        }
        let trimmed = src.trim();
        let bytes = if let Some(b64) = trimmed
            .strip_prefix("data:image/")
            .and_then(|s| s.split_once(";base64,"))
            .map(|(_, d)| d)
        {
            decode_base64(b64)?
        } else if trimmed.starts_with("http://")
            || trimmed.starts_with("https://")
            || trimmed.starts_with("//")
            || self.base_url.is_some()
        {
            let resolved = super::sources::resolve_browser_url(
                self.base_url.as_deref().unwrap_or(""),
                trimmed,
            )?;
            super::sources::fetch_browser_url_bytes(
                &resolved,
                std::time::Duration::from_secs(2),
                8 * 1024 * 1024,
            )
            .ok()?
        } else {
            let path = if let Some(dir) = &self.base_dir {
                dir.join(trimmed)
            } else {
                PathBuf::from(trimmed)
            };
            if !path.is_file() {
                return None;
            }
            let meta = fs::metadata(&path).ok()?;
            if meta.len() > 16 * 1024 * 1024 {
                return None;
            }
            fs::read(&path).ok()?
        };
        let decoded = decode_studio_image_to_bgra_budgeted(&bytes).ok()?;
        self.image_cache.insert(src.to_owned(), decoded.clone());
        Some(decoded)
    }

    fn paint_box(&mut self, fb: &mut FrameBuf<'_>, b: &LayoutBox, clip: Option<[i32; 4]>) {
        if b.style.display == DisplayMode::None || b.style.opacity <= 0.001 {
            return;
        }
        let tag = self.nodes[b.node_id].tag().unwrap_or("").to_owned();

        // 1. Box shadow
        if let Some(sh) = b.style.box_shadow {
            let mut col = sh.color;
            col[3] = ((f32::from(col[3]) * b.style.opacity).round() as u32).min(255) as u8;
            let spread = sh.blur.clamp(0.0, 12.0) * 0.5;
            fb.fill_rounded_rect(
                b.x + sh.dx - spread,
                b.y + sh.dy - spread,
                b.w + spread * 2.0,
                b.h + spread * 2.0,
                b.style.border_radius + spread,
                col,
                clip,
            );
        }

        // 2. Background (skip body since viewport already painted it)
        if !matches!(tag.as_str(), "body" | "html") {
            paint_background(
                fb,
                b.x,
                b.y,
                b.w,
                b.h,
                b.style.border_radius,
                &b.style,
                clip,
            );
        }

        // 3. Border
        if b.style.border_width > 0.0 && b.style.border_color[3] > 0 {
            let mut bc = b.style.border_color;
            bc[3] = ((f32::from(bc[3]) * b.style.opacity).round() as u32).min(255) as u8;
            fb.stroke_rounded_rect(
                b.x,
                b.y,
                b.w,
                b.h,
                b.style.border_radius,
                b.style.border_width,
                bc,
                clip,
            );
        }

        let child_clip = if b.style.overflow_hidden {
            let cur = [
                b.x.floor() as i32,
                b.y.floor() as i32,
                (b.x + b.w).ceil() as i32,
                (b.y + b.h).ceil() as i32,
            ];
            Some(match clip {
                Some(prev) => [
                    prev[0].max(cur[0]),
                    prev[1].max(cur[1]),
                    prev[2].min(cur[2]),
                    prev[3].min(cur[3]),
                ],
                None => cur,
            })
        } else {
            clip
        };

        // 4. Special elements: `<canvas>`, `<svg>`, `<img>`
        match tag.as_str() {
            "canvas" => {
                if let Some(surface) = self.canvases.get(&b.node_id) {
                    fb.blit_bgra_scaled(
                        &surface.bgra,
                        surface.width as usize,
                        surface.height as usize,
                        b.x,
                        b.y,
                        b.w,
                        b.h,
                        b.style.opacity,
                        child_clip,
                    );
                }
                return;
            }
            "svg" => {
                self.paint_svg(
                    fb,
                    b.node_id,
                    b.x,
                    b.y,
                    b.w,
                    b.h,
                    b.style.opacity,
                    child_clip,
                );
                return;
            }
            "img" => {
                if let Some(src) = self.nodes[b.node_id].attr("src").map(str::to_owned) {
                    if let Some((iw, ih, pixels)) = self.load_img_cached(&src) {
                        fb.blit_bgra_scaled(
                            &pixels,
                            iw as usize,
                            ih as usize,
                            b.x,
                            b.y,
                            b.w,
                            b.h,
                            b.style.opacity,
                            child_clip,
                        );
                    }
                }
                return;
            }
            _ => {}
        }

        // 5. Leaf text content
        if b.children.is_empty() {
            let txt = self.direct_or_inline_text(b.node_id);
            if !txt.is_empty() {
                let inner_x = b.x + b.style.padding[3] + b.style.border_width;
                let inner_y = b.y + b.style.padding[0] + b.style.border_width;
                let inner_w =
                    (b.w - b.style.padding[1] - b.style.padding[3] - b.style.border_width * 2.0)
                        .max(1.0);
                let mut fg = b.style.color;
                fg[3] = ((f32::from(fg[3]) * b.style.opacity).round() as u32).min(255) as u8;
                paint_wrapped_text(
                    fb,
                    inner_x,
                    inner_y,
                    inner_w,
                    &txt,
                    b.style.font_size,
                    b.style.bold,
                    b.style.text_align,
                    fg,
                    child_clip,
                );
            }
            return;
        }

        // 6. Recurse into laid-out child boxes
        for child in &b.children {
            self.paint_box(fb, child, child_clip);
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn paint_svg(
        &self,
        fb: &mut FrameBuf<'_>,
        svg_id: usize,
        ox: f32,
        oy: f32,
        w: f32,
        h: f32,
        opacity: f32,
        clip: Option<[i32; 4]>,
    ) {
        let (vb_x, vb_y, vb_w, vb_h) = self.nodes[svg_id]
            .attr("viewbox")
            .and_then(|vb| {
                let nums: Vec<f32> = vb
                    .split(|c: char| c.is_ascii_whitespace() || c == ',')
                    .filter(|s| !s.is_empty())
                    .filter_map(|s| s.parse::<f32>().ok())
                    .collect();
                (nums.len() == 4 && nums[2] > 0.0 && nums[3] > 0.0)
                    .then_some((nums[0], nums[1], nums[2], nums[3]))
            })
            .unwrap_or((0.0, 0.0, w.max(1.0), h.max(1.0)));
        let sx = w / vb_w.max(1.0);
        let sy = h / vb_h.max(1.0);
        let tx = |vx: f32| ox + (vx - vb_x) * sx;
        let ty = |vy: f32| oy + (vy - vb_y) * sy;

        for &cid in &self.nodes[svg_id].children {
            let NodeKind::Element { tag, attrs } = &self.nodes[cid].kind else {
                continue;
            };
            let fill = attrs
                .get("fill")
                .and_then(|s| parse_css_color(s))
                .map(|mut c| {
                    c[3] = ((f32::from(c[3]) * opacity).round() as u32).min(255) as u8;
                    c
                });
            let stroke = attrs
                .get("stroke")
                .and_then(|s| parse_css_color(s))
                .map(|mut c| {
                    c[3] = ((f32::from(c[3]) * opacity).round() as u32).min(255) as u8;
                    c
                });
            let stroke_w = attrs
                .get("stroke-width")
                .and_then(|s| parse_px(s))
                .unwrap_or(1.0)
                * sx.min(sy);
            match tag.as_str() {
                "rect" => {
                    let rx = attrs.get("x").and_then(|s| parse_px(s)).unwrap_or(0.0);
                    let ry = attrs.get("y").and_then(|s| parse_px(s)).unwrap_or(0.0);
                    let rw = attrs.get("width").and_then(|s| parse_px(s)).unwrap_or(0.0);
                    let rh = attrs.get("height").and_then(|s| parse_px(s)).unwrap_or(0.0);
                    let rad = attrs.get("rx").and_then(|s| parse_px(s)).unwrap_or(0.0) * sx.min(sy);
                    if let Some(fc) = fill {
                        fb.fill_rounded_rect(tx(rx), ty(ry), rw * sx, rh * sy, rad, fc, clip);
                    }
                    if let Some(sc) = stroke {
                        fb.stroke_rounded_rect(
                            tx(rx),
                            ty(ry),
                            rw * sx,
                            rh * sy,
                            rad,
                            stroke_w,
                            sc,
                            clip,
                        );
                    }
                }
                "circle" => {
                    let cx = attrs.get("cx").and_then(|s| parse_px(s)).unwrap_or(0.0);
                    let cy = attrs.get("cy").and_then(|s| parse_px(s)).unwrap_or(0.0);
                    let r = attrs.get("r").and_then(|s| parse_px(s)).unwrap_or(0.0);
                    if let Some(fc) = fill {
                        fb.fill_ellipse(tx(cx), ty(cy), r * sx, r * sy, fc, clip);
                    }
                }
                "ellipse" => {
                    let cx = attrs.get("cx").and_then(|s| parse_px(s)).unwrap_or(0.0);
                    let cy = attrs.get("cy").and_then(|s| parse_px(s)).unwrap_or(0.0);
                    let rx = attrs.get("rx").and_then(|s| parse_px(s)).unwrap_or(0.0);
                    let ry = attrs.get("ry").and_then(|s| parse_px(s)).unwrap_or(0.0);
                    if let Some(fc) = fill {
                        fb.fill_ellipse(tx(cx), ty(cy), rx * sx, ry * sy, fc, clip);
                    }
                }
                "line" => {
                    let x1 = attrs.get("x1").and_then(|s| parse_px(s)).unwrap_or(0.0);
                    let y1 = attrs.get("y1").and_then(|s| parse_px(s)).unwrap_or(0.0);
                    let x2 = attrs.get("x2").and_then(|s| parse_px(s)).unwrap_or(0.0);
                    let y2 = attrs.get("y2").and_then(|s| parse_px(s)).unwrap_or(0.0);
                    if let Some(sc) = stroke.or(fill) {
                        fb.draw_line(tx(x1), ty(y1), tx(x2), ty(y2), stroke_w.max(1.0), sc, clip);
                    }
                }
                "polygon" | "polyline" => {
                    if let Some(pts_str) = attrs.get("points") {
                        let vals: Vec<f32> = pts_str
                            .split(|c: char| c.is_ascii_whitespace() || c == ',')
                            .filter(|s| !s.is_empty())
                            .filter_map(|s| s.parse::<f32>().ok())
                            .collect();
                        let pts: Vec<(f32, f32)> =
                            vals.chunks_exact(2).map(|p| (tx(p[0]), ty(p[1]))).collect();
                        if tag == "polygon" {
                            if let Some(fc) = fill {
                                fb.fill_polygon(&pts, fc, clip);
                            }
                        }
                        if let Some(sc) = stroke {
                            for pair in pts.windows(2) {
                                fb.draw_line(
                                    pair[0].0,
                                    pair[0].1,
                                    pair[1].0,
                                    pair[1].1,
                                    stroke_w.max(1.0),
                                    sc,
                                    clip,
                                );
                            }
                            if tag == "polygon" && pts.len() >= 3 {
                                let last = pts[pts.len() - 1];
                                fb.draw_line(
                                    last.0,
                                    last.1,
                                    pts[0].0,
                                    pts[0].1,
                                    stroke_w.max(1.0),
                                    sc,
                                    clip,
                                );
                            }
                        }
                    }
                }
                "text" => {
                    let x = attrs.get("x").and_then(|s| parse_px(s)).unwrap_or(0.0);
                    let y = attrs.get("y").and_then(|s| parse_px(s)).unwrap_or(16.0);
                    let fsz = attrs
                        .get("font-size")
                        .and_then(|s| parse_px(s))
                        .unwrap_or(16.0)
                        * sy;
                    let txt = collect_text_content(&self.nodes, cid);
                    let col = fill.unwrap_or([255, 255, 255, (255.0 * opacity) as u8]);
                    let scale = ((fsz / 8.0).round() as u32).clamp(1, 10);
                    fb.draw_text(
                        tx(x),
                        (ty(y) - (scale * 7) as f32).max(0.0),
                        txt.trim(),
                        scale,
                        false,
                        col,
                        clip,
                    );
                }
                _ => {}
            }
        }
    }

    // =========================================================================
    // Embedded Pure-Rust JS Subset Runtime (DOM + Canvas2D + Timers)
    // =========================================================================

    fn find_element_by_id(&self, id_str: &str) -> Option<usize> {
        self.nodes
            .iter()
            .find(|n| n.attr("id") == Some(id_str))
            .map(|n| n.id)
    }

    fn query_selector(&self, selector_str: &str) -> Option<usize> {
        let sel = parse_selector(selector_str)?;
        self.nodes
            .iter()
            .find(|n| {
                matches!(n.kind, NodeKind::Element { .. }) && self.matches_selector(n.id, &sel)
            })
            .map(|n| n.id)
    }

    fn set_node_text(&mut self, node_id: usize, text: String) {
        if node_id >= self.nodes.len() {
            return;
        }
        let child_id = self.nodes.len();
        self.nodes.push(DomNode {
            id: child_id,
            parent: Some(node_id),
            children: Vec::new(),
            kind: NodeKind::Text(text),
        });
        self.nodes[node_id].children = vec![child_id];
        self.dirty = true;
    }

    fn set_node_inline_style(&mut self, node_id: usize, prop_camel: &str, value: &str) {
        if node_id >= self.nodes.len() {
            return;
        }
        let css_prop = camel_to_kebab(prop_camel);
        let mut decls = self.nodes[node_id]
            .attr("style")
            .map(parse_declarations)
            .unwrap_or_default();
        decls.retain(|(k, _)| k != &css_prop);
        decls.push((css_prop, value.to_owned()));
        let joined = decls
            .into_iter()
            .map(|(k, v)| format!("{k}:{v}"))
            .collect::<Vec<_>>()
            .join(";");
        self.nodes[node_id].set_attr("style", joined);
        self.dirty = true;
    }

    fn exec_script(&mut self, code: &str) {
        let stmts = split_js_statements(code);
        let mut steps = 0usize;
        self.exec_js_block(&stmts, &mut steps);
    }

    fn invoke_js_callback(&mut self, name_or_body: &str, arg0: f64) {
        let trimmed = name_or_body.trim();
        let mut steps = 0usize;
        if let Some(func) = self.js.functions.get(trimmed).cloned() {
            let prev = func
                .params
                .first()
                .and_then(|p| self.js.vars.get(p).cloned());
            if let Some(p) = func.params.first() {
                self.js.vars.insert(p.clone(), JsVal::Num(arg0));
            }
            self.exec_js_block(&func.body, &mut steps);
            if let Some(p) = func.params.first() {
                if let Some(old) = prev {
                    self.js.vars.insert(p.clone(), old);
                }
            }
        } else {
            let stmts = split_js_statements(trimmed);
            self.exec_js_block(&stmts, &mut steps);
        }
    }

    fn exec_js_block(&mut self, stmts: &[String], steps: &mut usize) -> Option<JsVal> {
        for raw in stmts {
            *steps += 1;
            if *steps > 8192 {
                break;
            }
            let stmt = raw.trim().trim_end_matches(';').trim();
            if stmt.is_empty() || stmt.starts_with("//") {
                continue;
            }
            // Function declaration: `function name(a, b) { ... }`
            if let Some(rest) = stmt.strip_prefix("function ") {
                if let (Some(lp), Some(rp), Some(lb), Some(rb)) = (
                    rest.find('('),
                    rest.find(')'),
                    rest.find('{'),
                    rest.rfind('}'),
                ) {
                    if lp < rp && rp < lb && lb < rb {
                        let name = rest[..lp].trim().to_owned();
                        let params = rest[lp + 1..rp]
                            .split(',')
                            .map(|s| s.trim().to_owned())
                            .filter(|s| !s.is_empty())
                            .collect();
                        let body = split_js_statements(&rest[lb + 1..rb]);
                        self.js.functions.insert(name, JsFunc { params, body });
                        continue;
                    }
                }
            }
            // `return expr`
            if let Some(expr) = stmt.strip_prefix("return") {
                if expr.is_empty() || expr.starts_with(char::is_whitespace) {
                    let v = if expr.trim().is_empty() {
                        JsVal::Null
                    } else {
                        self.eval_js_expr(expr.trim())
                    };
                    return Some(v);
                }
            }
            // `if (cond) { ... } else { ... }`
            if stmt.starts_with("if") && stmt[2..].trim_start().starts_with('(') {
                if let Some((cond, then_body, else_body)) = parse_js_if(stmt) {
                    if self.eval_js_expr(&cond).is_truthy() {
                        if let Some(ret) = self.exec_js_block(&then_body, steps) {
                            return Some(ret);
                        }
                    } else if let Some(eb) = else_body {
                        if let Some(ret) = self.exec_js_block(&eb, steps) {
                            return Some(ret);
                        }
                    }
                    continue;
                }
            }
            // `for (init; cond; step) { ... }`
            if stmt.starts_with("for") && stmt[3..].trim_start().starts_with('(') {
                if let Some((init, cond, step_s, body)) = parse_js_for(stmt) {
                    let _ = self.exec_js_block(&[init], steps);
                    while *steps <= 8192 && self.eval_js_expr(&cond).is_truthy() {
                        if let Some(ret) = self.exec_js_block(&body, steps) {
                            return Some(ret);
                        }
                        let _ = self.exec_js_block(&[step_s.clone()], steps);
                    }
                    continue;
                }
            }
            // `let/const/var name = expr`
            let decl_rest = stmt
                .strip_prefix("let ")
                .or_else(|| stmt.strip_prefix("const "))
                .or_else(|| stmt.strip_prefix("var "));
            if let Some(rest) = decl_rest {
                if let Some((lhs, rhs)) = split_assignment(rest) {
                    let val = self.eval_js_expr(rhs.trim());
                    self.js.vars.insert(lhs.trim().to_owned(), val);
                }
                continue;
            }
            // Postfix `x++` / `x--`
            if let Some(var) = stmt.strip_suffix("++") {
                let k = var.trim().to_owned();
                let cur = self.js.vars.get(&k).map(JsVal::as_num).unwrap_or(0.0);
                self.js.vars.insert(k, JsVal::Num(cur + 1.0));
                continue;
            }
            if let Some(var) = stmt.strip_suffix("--") {
                let k = var.trim().to_owned();
                let cur = self.js.vars.get(&k).map(JsVal::as_num).unwrap_or(0.0);
                self.js.vars.insert(k, JsVal::Num(cur - 1.0));
                continue;
            }
            // Compound assignment `+=`, `-=`, `*=`
            if let Some((lhs, op, rhs)) = split_compound_assignment(stmt) {
                let cur = self.eval_js_expr(lhs.trim());
                let rv = self.eval_js_expr(rhs.trim());
                let next = match op {
                    "+=" => match (&cur, &rv) {
                        (JsVal::Str(a), _) => JsVal::Str(format!("{a}{}", rv.as_str())),
                        (_, JsVal::Str(b)) => JsVal::Str(format!("{}{b}", cur.as_str())),
                        _ => JsVal::Num(cur.as_num() + rv.as_num()),
                    },
                    "-=" => JsVal::Num(cur.as_num() - rv.as_num()),
                    "*=" => JsVal::Num(cur.as_num() * rv.as_num()),
                    _ => cur,
                };
                self.assign_js_target(lhs.trim(), next);
                continue;
            }
            // Plain assignment `target = expr`
            if let Some((lhs, rhs)) = split_assignment(stmt) {
                let val = self.eval_js_expr(rhs.trim());
                self.assign_js_target(lhs.trim(), val);
                continue;
            }
            // Expression statement (function / method calls)
            let _ = self.eval_js_expr(stmt);
        }
        None
    }

    fn assign_js_target(&mut self, lhs: &str, val: JsVal) {
        // `el.style.prop = val`
        if let Some((base, prop)) = lhs.rsplit_once(".style.") {
            if let JsVal::Element(nid) = self.eval_js_expr(base.trim()) {
                self.set_node_inline_style(nid, prop.trim(), &val.as_str());
                return;
            }
        }
        // `el.textContent = val` / `el.innerHTML = val` / `ctx.fillStyle = val`
        if let Some((base, prop)) = lhs.rsplit_once('.') {
            match self.eval_js_expr(base.trim()) {
                JsVal::Element(nid) => match prop.trim() {
                    "textContent" | "innerText" | "innerHTML" => {
                        self.set_node_text(nid, val.as_str());
                        return;
                    }
                    "className" => {
                        self.nodes[nid].set_attr("class", val.as_str());
                        self.dirty = true;
                        return;
                    }
                    _ => {}
                },
                JsVal::CanvasCtx(nid) => {
                    if let Some(surface) = self.canvases.get_mut(&nid) {
                        match prop.trim() {
                            "fillStyle" => {
                                if let Some(c) = parse_css_color(&val.as_str()) {
                                    surface.fill_style = c;
                                }
                            }
                            "strokeStyle" => {
                                if let Some(c) = parse_css_color(&val.as_str()) {
                                    surface.stroke_style = c;
                                }
                            }
                            "font" => {
                                for tok in val.as_str().split_whitespace() {
                                    if let Some(px) = parse_px(tok) {
                                        surface.font_size = px;
                                        break;
                                    }
                                }
                            }
                            _ => {}
                        }
                        self.dirty = true;
                        return;
                    }
                }
                _ => {}
            }
        }
        self.js.vars.insert(lhs.to_owned(), val);
    }

    fn eval_js_expr(&mut self, raw: &str) -> JsVal {
        let s = strip_outer_parens(raw.trim());
        if s.is_empty() {
            return JsVal::Null;
        }
        // String literal
        if (s.starts_with('"') && s.ends_with('"') && s.len() >= 2 && is_single_quoted_span(s, '"'))
            || (s.starts_with('\'')
                && s.ends_with('\'')
                && s.len() >= 2
                && is_single_quoted_span(s, '\''))
        {
            return JsVal::Str(unescape_js_str(&s[1..s.len() - 1]));
        }
        // Template literal `foo ${expr}`
        if s.starts_with('`') && s.ends_with('`') && s.len() >= 2 {
            let inner = &s[1..s.len() - 1];
            let mut out = String::new();
            let mut rest = inner;
            while let Some(pos) = rest.find("${") {
                out.push_str(&rest[..pos]);
                let after = &rest[pos + 2..];
                if let Some(end) = after.find('}') {
                    let v = self.eval_js_expr(&after[..end]);
                    out.push_str(&v.as_str());
                    rest = &after[end + 1..];
                } else {
                    break;
                }
            }
            out.push_str(rest);
            return JsVal::Str(out);
        }
        // Ternary `cond ? a : b`
        if let Some((cond, a, b)) = split_ternary(s) {
            return if self.eval_js_expr(cond).is_truthy() {
                self.eval_js_expr(a)
            } else {
                self.eval_js_expr(b)
            };
        }
        // Binary operators by ascending precedence
        for ops in [
            &["||"][..],
            &["&&"][..],
            &["===", "!==", "==", "!="][..],
            &["<=", ">=", "<", ">"][..],
            &["+", "-"][..],
            &["*", "/", "%"][..],
        ] {
            if let Some((lhs, op, rhs)) = split_binary_op(s, ops) {
                let lv = self.eval_js_expr(lhs);
                let rv = self.eval_js_expr(rhs);
                return match op {
                    "||" => {
                        if lv.is_truthy() {
                            lv
                        } else {
                            rv
                        }
                    }
                    "&&" => {
                        if lv.is_truthy() {
                            rv
                        } else {
                            lv
                        }
                    }
                    "===" | "==" => JsVal::Bool(lv.eq_js(&rv)),
                    "!==" | "!=" => JsVal::Bool(!lv.eq_js(&rv)),
                    "<" => JsVal::Bool(lv.as_num() < rv.as_num()),
                    "<=" => JsVal::Bool(lv.as_num() <= rv.as_num()),
                    ">" => JsVal::Bool(lv.as_num() > rv.as_num()),
                    ">=" => JsVal::Bool(lv.as_num() >= rv.as_num()),
                    "+" => match (&lv, &rv) {
                        (JsVal::Str(a), _) => JsVal::Str(format!("{a}{}", rv.as_str())),
                        (_, JsVal::Str(b)) => JsVal::Str(format!("{}{b}", lv.as_str())),
                        _ => JsVal::Num(lv.as_num() + rv.as_num()),
                    },
                    "-" => JsVal::Num(lv.as_num() - rv.as_num()),
                    "*" => JsVal::Num(lv.as_num() * rv.as_num()),
                    "/" => {
                        let d = rv.as_num();
                        JsVal::Num(if d == 0.0 { 0.0 } else { lv.as_num() / d })
                    }
                    "%" => {
                        let d = rv.as_num();
                        JsVal::Num(if d == 0.0 { 0.0 } else { lv.as_num() % d })
                    }
                    _ => JsVal::Null,
                };
            }
        }
        // Unary `!` / `-`
        if let Some(inner) = s.strip_prefix('!') {
            return JsVal::Bool(!self.eval_js_expr(inner).is_truthy());
        }
        if let Some(inner) = s.strip_prefix('-') {
            if !inner.is_empty() {
                return JsVal::Num(-self.eval_js_expr(inner).as_num());
            }
        }
        // Constants
        match s {
            "true" => return JsVal::Bool(true),
            "false" => return JsVal::Bool(false),
            "null" | "undefined" => return JsVal::Null,
            "Math.PI" => return JsVal::Num(std::f64::consts::PI),
            _ => {}
        }
        if let Ok(n) = s.parse::<f64>() {
            return JsVal::Num(n);
        }
        // Function / method call `callee(args...)`
        if s.ends_with(')') {
            if let Some(lp) = find_call_open_paren(s) {
                let callee = s[..lp].trim();
                let args_raw = split_call_args(&s[lp + 1..s.len() - 1]);
                return self.eval_js_call(callee, &args_raw);
            }
        }
        // Property read `obj.prop`
        if let Some((base, prop)) = split_top_level_dot(s) {
            let bv = self.eval_js_expr(base);
            match (bv, prop) {
                (JsVal::Element(nid), "textContent" | "innerText" | "innerHTML") => {
                    return JsVal::Str(collect_text_content(&self.nodes, nid));
                }
                (JsVal::Str(st), "length") => return JsVal::Num(st.chars().count() as f64),
                _ => {}
            }
        }
        self.js.vars.get(s).cloned().unwrap_or(JsVal::Null)
    }

    fn eval_js_call(&mut self, callee: &str, args_raw: &[String]) -> JsVal {
        // Timer registration keeps raw callback body/name.
        if matches!(
            callee,
            "requestAnimationFrame" | "window.requestAnimationFrame"
        ) {
            if let Some(first) = args_raw.first() {
                self.raf_callbacks.push(extract_callback_code(first));
            }
            return JsVal::Num(self.raf_callbacks.len() as f64);
        }
        if matches!(callee, "setInterval" | "window.setInterval") {
            if let Some(first) = args_raw.first() {
                let cb = extract_callback_code(first);
                let period = args_raw
                    .get(1)
                    .map(|p| self.eval_js_expr(p).as_num().max(16.0) as u64)
                    .unwrap_or(100);
                self.intervals.push(JsInterval {
                    callback: cb,
                    period_ms: period,
                    next_fire_ms: self.virtual_now_ms.saturating_add(period),
                });
            }
            return JsVal::Num(self.intervals.len() as f64);
        }

        let args: Vec<JsVal> = args_raw.iter().map(|a| self.eval_js_expr(a)).collect();
        match callee {
            "document.getElementById" => {
                let id = args.first().map(JsVal::as_str).unwrap_or_default();
                return self
                    .find_element_by_id(&id)
                    .map(JsVal::Element)
                    .unwrap_or(JsVal::Null);
            }
            "document.querySelector" => {
                let sel = args.first().map(JsVal::as_str).unwrap_or_default();
                return self
                    .query_selector(&sel)
                    .map(JsVal::Element)
                    .unwrap_or(JsVal::Null);
            }
            "Date.now" => return JsVal::Num(self.virtual_now_ms as f64),
            "Math.floor" => {
                return JsVal::Num(args.first().map(JsVal::as_num).unwrap_or(0.0).floor())
            }
            "Math.ceil" => {
                return JsVal::Num(args.first().map(JsVal::as_num).unwrap_or(0.0).ceil())
            }
            "Math.round" => {
                return JsVal::Num(args.first().map(JsVal::as_num).unwrap_or(0.0).round())
            }
            "Math.abs" => return JsVal::Num(args.first().map(JsVal::as_num).unwrap_or(0.0).abs()),
            "Math.sin" => return JsVal::Num(args.first().map(JsVal::as_num).unwrap_or(0.0).sin()),
            "Math.cos" => return JsVal::Num(args.first().map(JsVal::as_num).unwrap_or(0.0).cos()),
            "Math.min" => {
                let v = args.iter().map(JsVal::as_num).fold(f64::INFINITY, f64::min);
                return JsVal::Num(if v.is_finite() { v } else { 0.0 });
            }
            "Math.max" => {
                let v = args
                    .iter()
                    .map(JsVal::as_num)
                    .fold(f64::NEG_INFINITY, f64::max);
                return JsVal::Num(if v.is_finite() { v } else { 0.0 });
            }
            "String" => return JsVal::Str(args.first().map(JsVal::as_str).unwrap_or_default()),
            "Number" | "parseInt" | "parseFloat" => {
                return JsVal::Num(args.first().map(JsVal::as_num).unwrap_or(0.0));
            }
            _ => {}
        }

        // Method calls on DOM elements, Canvas2D contexts, and strings.
        if let Some((base, method)) = split_top_level_dot(callee) {
            let bv = self.eval_js_expr(base);
            match (bv, method) {
                (JsVal::Element(nid), "getContext") => {
                    if self.nodes[nid].tag() == Some("canvas") {
                        self.canvases
                            .entry(nid)
                            .or_insert_with(|| CanvasSurface::new(300, 150));
                        return JsVal::CanvasCtx(nid);
                    }
                }
                (JsVal::Element(nid), "setAttribute") => {
                    if args.len() >= 2 {
                        self.nodes[nid].set_attr(&args[0].as_str(), args[1].as_str());
                        self.dirty = true;
                    }
                    return JsVal::Null;
                }
                (JsVal::CanvasCtx(nid), "clearRect") => {
                    if let Some(s) = self.canvases.get_mut(&nid) {
                        s.clear_rect(
                            args.first().map(JsVal::as_num).unwrap_or(0.0) as f32,
                            args.get(1).map(JsVal::as_num).unwrap_or(0.0) as f32,
                            args.get(2).map(JsVal::as_num).unwrap_or(0.0) as f32,
                            args.get(3).map(JsVal::as_num).unwrap_or(0.0) as f32,
                        );
                        self.dirty = true;
                    }
                    return JsVal::Null;
                }
                (JsVal::CanvasCtx(nid), "fillRect") => {
                    if let Some(s) = self.canvases.get_mut(&nid) {
                        s.fill_rect(
                            args.first().map(JsVal::as_num).unwrap_or(0.0) as f32,
                            args.get(1).map(JsVal::as_num).unwrap_or(0.0) as f32,
                            args.get(2).map(JsVal::as_num).unwrap_or(0.0) as f32,
                            args.get(3).map(JsVal::as_num).unwrap_or(0.0) as f32,
                        );
                        self.dirty = true;
                    }
                    return JsVal::Null;
                }
                (JsVal::CanvasCtx(nid), "strokeRect") => {
                    if let Some(s) = self.canvases.get_mut(&nid) {
                        s.stroke_rect(
                            args.first().map(JsVal::as_num).unwrap_or(0.0) as f32,
                            args.get(1).map(JsVal::as_num).unwrap_or(0.0) as f32,
                            args.get(2).map(JsVal::as_num).unwrap_or(0.0) as f32,
                            args.get(3).map(JsVal::as_num).unwrap_or(0.0) as f32,
                        );
                        self.dirty = true;
                    }
                    return JsVal::Null;
                }
                (JsVal::CanvasCtx(nid), "fillText") => {
                    if let Some(s) = self.canvases.get_mut(&nid) {
                        let txt = args.first().map(JsVal::as_str).unwrap_or_default();
                        let x = args.get(1).map(JsVal::as_num).unwrap_or(0.0) as f32;
                        let y = args.get(2).map(JsVal::as_num).unwrap_or(16.0) as f32;
                        s.fill_text(&txt, x, y);
                        self.dirty = true;
                    }
                    return JsVal::Null;
                }
                (JsVal::Str(st), "padStart") => {
                    let target = args.first().map(JsVal::as_num).unwrap_or(0.0).max(0.0) as usize;
                    let pad = args.get(1).map(JsVal::as_str).unwrap_or_else(|| " ".into());
                    let pad_ch = pad.chars().next().unwrap_or(' ');
                    let cur_len = st.chars().count();
                    let mut res = String::new();
                    for _ in cur_len..target {
                        res.push(pad_ch);
                    }
                    res.push_str(&st);
                    return JsVal::Str(res);
                }
                (JsVal::Str(st), "toUpperCase") => return JsVal::Str(st.to_uppercase()),
                (JsVal::Str(st), "toLowerCase") => return JsVal::Str(st.to_lowercase()),
                (JsVal::Num(n), "toFixed") => {
                    let digits = args
                        .first()
                        .map(JsVal::as_num)
                        .unwrap_or(0.0)
                        .clamp(0.0, 6.0) as usize;
                    return JsVal::Str(format!("{n:.digits$}"));
                }
                _ => {}
            }
        }

        // User-defined JS function call
        if let Some(func) = self.js.functions.get(callee).cloned() {
            let mut saved = Vec::new();
            for (i, p) in func.params.iter().enumerate() {
                saved.push((p.clone(), self.js.vars.get(p).cloned()));
                self.js
                    .vars
                    .insert(p.clone(), args.get(i).cloned().unwrap_or(JsVal::Null));
            }
            let mut steps = 0usize;
            let ret = self
                .exec_js_block(&func.body, &mut steps)
                .unwrap_or(JsVal::Null);
            for (p, old) in saved {
                if let Some(v) = old {
                    self.js.vars.insert(p, v);
                } else {
                    self.js.vars.remove(&p);
                }
            }
            return ret;
        }
        JsVal::Null
    }
}

#[derive(Clone, Debug, Default)]
struct JsRuntime {
    vars: HashMap<String, JsVal>,
    functions: HashMap<String, JsFunc>,
}

#[derive(Clone, Debug)]
struct JsFunc {
    params: Vec<String>,
    body: Vec<String>,
}

#[derive(Clone, Debug)]
enum JsVal {
    Null,
    Bool(bool),
    Num(f64),
    Str(String),
    Element(usize),
    CanvasCtx(usize),
}

impl JsVal {
    fn as_num(&self) -> f64 {
        match self {
            JsVal::Num(n) => *n,
            JsVal::Bool(b) => {
                if *b {
                    1.0
                } else {
                    0.0
                }
            }
            JsVal::Str(s) => s.trim().parse::<f64>().unwrap_or(0.0),
            _ => 0.0,
        }
    }

    fn as_str(&self) -> String {
        match self {
            JsVal::Str(s) => s.clone(),
            JsVal::Num(n) => {
                if n.fract().abs() < 1e-9 && n.abs() < 1e15 {
                    format!("{}", *n as i64)
                } else {
                    format!("{n}")
                }
            }
            JsVal::Bool(b) => {
                if *b {
                    "true".into()
                } else {
                    "false".into()
                }
            }
            JsVal::Null => String::new(),
            JsVal::Element(id) => format!("[Element #{id}]"),
            JsVal::CanvasCtx(id) => format!("[Canvas2D #{id}]"),
        }
    }

    fn is_truthy(&self) -> bool {
        match self {
            JsVal::Null => false,
            JsVal::Bool(b) => *b,
            JsVal::Num(n) => *n != 0.0 && !n.is_nan(),
            JsVal::Str(s) => !s.is_empty(),
            JsVal::Element(_) | JsVal::CanvasCtx(_) => true,
        }
    }

    fn eq_js(&self, other: &Self) -> bool {
        match (self, other) {
            (JsVal::Null, JsVal::Null) => true,
            (JsVal::Bool(a), JsVal::Bool(b)) => a == b,
            (JsVal::Num(a), JsVal::Num(b)) => (a - b).abs() < 1e-9,
            (JsVal::Str(a), JsVal::Str(b)) => a == b,
            _ => self.as_str() == other.as_str(),
        }
    }
}

// ===========================================================================
// HTML5 Tokenizer & DOM Tree Builder
// ===========================================================================

fn is_void_tag(tag: &str) -> bool {
    matches!(
        tag,
        "br" | "hr"
            | "img"
            | "input"
            | "meta"
            | "link"
            | "area"
            | "base"
            | "col"
            | "embed"
            | "source"
            | "track"
            | "wbr"
    )
}

fn parse_html_dom(html: &str) -> Vec<DomNode> {
    let mut nodes = vec![DomNode {
        id: 0,
        parent: None,
        children: Vec::new(),
        kind: NodeKind::Document,
    }];
    let mut stack: Vec<usize> = vec![0];
    let bytes = html.as_bytes();
    let mut i = 0usize;

    while i < bytes.len() {
        let cur_parent = *stack.last().unwrap_or(&0);
        // Raw text elements `<script>` and `<style>`: scan directly to matching close tag.
        if let Some(ptag) = nodes[cur_parent].tag() {
            if ptag == "script" || ptag == "style" {
                let close = format!("</{ptag}>");
                let lower = html[i..].to_ascii_lowercase();
                let (text_end, next_i) = match lower.find(&close) {
                    Some(rel) => (i + rel, i + rel + close.len()),
                    None => (html.len(), html.len()),
                };
                if text_end > i {
                    let tid = nodes.len();
                    nodes.push(DomNode {
                        id: tid,
                        parent: Some(cur_parent),
                        children: Vec::new(),
                        kind: NodeKind::Text(html[i..text_end].to_owned()),
                    });
                    nodes[cur_parent].children.push(tid);
                }
                if stack.len() > 1 {
                    stack.pop();
                }
                i = next_i;
                continue;
            }
        }

        if bytes[i] == b'<' {
            // Comment `<!-- ... -->`
            if html[i..].starts_with("<!--") {
                i = html[i + 4..]
                    .find("-->")
                    .map(|p| i + 4 + p + 3)
                    .unwrap_or(html.len());
                continue;
            }
            // Doctype / declaration `<!...>`
            if html[i..].starts_with("<!") || html[i..].starts_with("<?") {
                i = html[i..].find('>').map(|p| i + p + 1).unwrap_or(html.len());
                continue;
            }
            let Some(gt_rel) = find_tag_end(&html[i..]) else {
                break;
            };
            let inside = html[i + 1..i + gt_rel].trim();
            i += gt_rel + 1;
            if inside.is_empty() {
                continue;
            }
            if let Some(close_raw) = inside.strip_prefix('/') {
                let close_tag = close_raw
                    .split_whitespace()
                    .next()
                    .unwrap_or("")
                    .to_ascii_lowercase();
                if let Some(pos) = stack
                    .iter()
                    .rposition(|&nid| nodes[nid].tag() == Some(close_tag.as_str()))
                {
                    if pos > 0 {
                        stack.truncate(pos);
                    }
                }
                continue;
            }
            let self_closing = inside.ends_with('/');
            let trimmed = inside.trim_end_matches('/').trim();
            let (tag, attrs) = parse_tag_and_attrs(trimmed);
            if tag.is_empty() {
                continue;
            }
            let nid = nodes.len();
            nodes.push(DomNode {
                id: nid,
                parent: Some(cur_parent),
                children: Vec::new(),
                kind: NodeKind::Element {
                    tag: tag.clone(),
                    attrs,
                },
            });
            nodes[cur_parent].children.push(nid);
            if !self_closing && !is_void_tag(&tag) {
                stack.push(nid);
            }
        } else {
            let next_lt = html[i..].find('<').map(|p| i + p).unwrap_or(html.len());
            let decoded = decode_entities(&html[i..next_lt]);
            if !decoded.is_empty() {
                let tid = nodes.len();
                nodes.push(DomNode {
                    id: tid,
                    parent: Some(cur_parent),
                    children: Vec::new(),
                    kind: NodeKind::Text(decoded),
                });
                nodes[cur_parent].children.push(tid);
            }
            i = next_lt;
        }
    }
    nodes
}

fn find_tag_end(s: &str) -> Option<usize> {
    let mut quote: Option<u8> = None;
    for (idx, &b) in s.as_bytes().iter().enumerate() {
        if let Some(q) = quote {
            if b == q {
                quote = None;
            }
        } else if b == b'"' || b == b'\'' {
            quote = Some(b);
        } else if b == b'>' {
            return Some(idx);
        }
    }
    None
}

fn parse_tag_and_attrs(raw: &str) -> (String, HashMap<String, String>) {
    let mut attrs = HashMap::new();
    let bytes = raw.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() && !bytes[i].is_ascii_whitespace() {
        i += 1;
    }
    let tag = raw[..i].to_ascii_lowercase();
    while i < bytes.len() {
        while i < bytes.len() && bytes[i].is_ascii_whitespace() {
            i += 1;
        }
        if i >= bytes.len() {
            break;
        }
        let k_start = i;
        while i < bytes.len() && !bytes[i].is_ascii_whitespace() && bytes[i] != b'=' {
            i += 1;
        }
        let key = raw[k_start..i].to_ascii_lowercase();
        while i < bytes.len() && bytes[i].is_ascii_whitespace() {
            i += 1;
        }
        let mut val = String::new();
        if i < bytes.len() && bytes[i] == b'=' {
            i += 1;
            while i < bytes.len() && bytes[i].is_ascii_whitespace() {
                i += 1;
            }
            if i < bytes.len() && (bytes[i] == b'"' || bytes[i] == b'\'') {
                let q = bytes[i];
                i += 1;
                let v_start = i;
                while i < bytes.len() && bytes[i] != q {
                    i += 1;
                }
                val = decode_entities(&raw[v_start..i]);
                if i < bytes.len() {
                    i += 1;
                }
            } else {
                let v_start = i;
                while i < bytes.len() && !bytes[i].is_ascii_whitespace() {
                    i += 1;
                }
                val = decode_entities(&raw[v_start..i]);
            }
        }
        if !key.is_empty() {
            attrs.insert(key, val);
        }
    }
    (tag, attrs)
}

fn decode_entities(raw: &str) -> String {
    raw.replace("&amp;", "&")
        .replace("&lt;", "<")
        .replace("&gt;", ">")
        .replace("&quot;", "\"")
        .replace("&#39;", "'")
        .replace("&apos;", "'")
        .replace("&nbsp;", " ")
}

fn collect_text_content(nodes: &[DomNode], root: usize) -> String {
    let mut out = String::new();
    let mut stack = vec![root];
    while let Some(id) = stack.pop() {
        match &nodes[id].kind {
            NodeKind::Text(t) => out.push_str(t),
            NodeKind::Element { tag, .. } if tag == "br" => out.push('\n'),
            _ => {
                for &cid in nodes[id].children.iter().rev() {
                    stack.push(cid);
                }
            }
        }
    }
    out
}

fn collapse_ws(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut last_space = true;
    for ch in s.chars() {
        if ch == '\n' {
            if out.ends_with(' ') {
                out.pop();
            }
            out.push('\n');
            last_space = true;
        } else if ch.is_whitespace() {
            if !last_space {
                out.push(' ');
                last_space = true;
            }
        } else {
            out.push(ch);
            last_space = false;
        }
    }
    out.trim().to_owned()
}

// ===========================================================================
// CSS Stylesheet Parser & Cascade
// ===========================================================================

fn strip_css_comments(css: &str) -> String {
    let mut out = String::with_capacity(css.len());
    let mut rest = css;
    while let Some(s) = rest.find("/*") {
        out.push_str(&rest[..s]);
        rest = match rest[s + 2..].find("*/") {
            Some(e) => &rest[s + 2 + e + 2..],
            None => "",
        };
    }
    out.push_str(rest);
    out
}

fn parse_stylesheet(raw: &str) -> Vec<CssRule> {
    let cleaned = strip_css_comments(raw);
    let mut rules = Vec::new();
    let mut i = 0usize;
    let bytes = cleaned.as_bytes();
    while i < bytes.len() {
        let Some(lb) = cleaned[i..].find('{').map(|p| i + p) else {
            break;
        };
        let sel_str = cleaned[i..lb].trim();
        let Some(rb) = cleaned[lb + 1..].find('}').map(|p| lb + 1 + p) else {
            break;
        };
        let body = cleaned[lb + 1..rb].trim();
        i = rb + 1;
        if sel_str.starts_with('@') || sel_str.is_empty() {
            continue;
        }
        let selectors: Vec<CssSelector> = sel_str
            .split(',')
            .filter_map(|part| parse_selector(part.trim()))
            .collect();
        let declarations = parse_declarations(body);
        if !selectors.is_empty() && !declarations.is_empty() {
            let order = rules.len();
            rules.push(CssRule {
                selectors,
                declarations,
                order,
            });
        }
    }
    rules
}

fn parse_selector(raw: &str) -> Option<CssSelector> {
    let mut parts = Vec::new();
    let mut next_comb = Combinator::None;
    let mut spec = (0u32, 0u32, 0u32);
    for token in raw.split_whitespace() {
        if token == ">" {
            next_comb = Combinator::Child;
            continue;
        }
        let comb = if parts.is_empty() {
            Combinator::None
        } else if next_comb == Combinator::Child {
            next_comb = Combinator::None;
            Combinator::Child
        } else {
            Combinator::Descendant
        };
        let simple = parse_simple_selector(token);
        if simple.id.is_some() {
            spec.0 += 1;
        }
        spec.1 += simple.classes.len() as u32;
        if simple.tag.is_some() {
            spec.2 += 1;
        }
        parts.push((comb, simple));
    }
    (!parts.is_empty()).then_some(CssSelector {
        parts,
        specificity: spec,
    })
}

fn parse_simple_selector(token: &str) -> SimpleSelector {
    let mut sel = SimpleSelector::default();
    if token == "*" {
        sel.universal = true;
        return sel;
    }
    // Strip pseudo-classes (e.g. `:hover`, `:first-child`)
    let clean = token.split(':').next().unwrap_or(token);
    let mut mode = 0u8; // 0=tag, 1=id, 2=class
    let mut buf = String::new();
    let flush = |sel: &mut SimpleSelector, mode: u8, buf: &mut String| {
        if buf.is_empty() {
            return;
        }
        match mode {
            0 => sel.tag = Some(buf.to_ascii_lowercase()),
            1 => sel.id = Some(buf.clone()),
            2 => sel.classes.push(buf.clone()),
            _ => {}
        }
        buf.clear();
    };
    for ch in clean.chars() {
        match ch {
            '#' => {
                flush(&mut sel, mode, &mut buf);
                mode = 1;
            }
            '.' => {
                flush(&mut sel, mode, &mut buf);
                mode = 2;
            }
            _ => buf.push(ch),
        }
    }
    flush(&mut sel, mode, &mut buf);
    sel
}

fn parse_declarations(raw: &str) -> Vec<(String, String)> {
    let mut out = Vec::new();
    let mut cur = String::new();
    let mut depth = 0i32;
    let mut parts = Vec::new();
    for ch in raw.chars() {
        match ch {
            '(' => {
                depth += 1;
                cur.push(ch);
            }
            ')' => {
                depth = (depth - 1).max(0);
                cur.push(ch);
            }
            ';' if depth == 0 => {
                parts.push(std::mem::take(&mut cur));
            }
            _ => cur.push(ch),
        }
    }
    if !cur.trim().is_empty() {
        parts.push(cur);
    }
    for decl in parts {
        if let Some((k, v)) = decl.split_once(':') {
            let key = k.trim().to_ascii_lowercase();
            let val = v.trim().trim_end_matches("!important").trim().to_owned();
            if !key.is_empty() && !val.is_empty() {
                out.push((key, val));
            }
        }
    }
    out
}

fn apply_css_declaration(style: &mut ComputedStyle, key: &str, val: &str) {
    let lower = val.to_ascii_lowercase();
    match key {
        "display" => {
            style.display = match lower.as_str() {
                "none" => DisplayMode::None,
                "flex" | "inline-flex" => DisplayMode::Flex,
                "inline" | "inline-block" => DisplayMode::Inline,
                _ => DisplayMode::Block,
            };
        }
        "flex-direction" => {
            style.flex_direction = if lower.starts_with("column") {
                FlexDirection::Column
            } else {
                FlexDirection::Row
            };
        }
        "justify-content" => {
            style.justify_content = match lower.as_str() {
                "center" => JustifyContent::Center,
                "flex-end" | "end" | "right" => JustifyContent::End,
                "space-between" => JustifyContent::SpaceBetween,
                "space-around" | "space-evenly" => JustifyContent::SpaceAround,
                _ => JustifyContent::Start,
            };
        }
        "align-items" => {
            style.align_items = match lower.as_str() {
                "center" => AlignItems::Center,
                "flex-end" | "end" => AlignItems::End,
                "flex-start" | "start" => AlignItems::Start,
                _ => AlignItems::Stretch,
            };
        }
        "gap" | "row-gap" | "column-gap" => {
            if let Some(px) = parse_px(&lower) {
                style.gap = px.max(0.0);
            }
        }
        "position" => {
            style.position = match lower.as_str() {
                "absolute" | "fixed" => PositionMode::Absolute,
                "relative" => PositionMode::Relative,
                _ => PositionMode::Static,
            };
        }
        "left" => {
            if let Some(l) = parse_length(&lower) {
                style.left = l;
            }
        }
        "top" => {
            if let Some(l) = parse_length(&lower) {
                style.top = l;
            }
        }
        "right" => {
            if let Some(l) = parse_length(&lower) {
                style.right = l;
            }
        }
        "bottom" => {
            if let Some(l) = parse_length(&lower) {
                style.bottom = l;
            }
        }
        "width" => {
            if let Some(l) = parse_length(&lower) {
                style.width = l;
            }
        }
        "height" => {
            if let Some(l) = parse_length(&lower) {
                style.height = l;
            }
        }
        "min-width" => {
            if let Some(px) = parse_px(&lower) {
                style.min_width = px.max(0.0);
            }
        }
        "min-height" => {
            if let Some(px) = parse_px(&lower) {
                style.min_height = px.max(0.0);
            }
        }
        "padding" => style.padding = parse_box_edges(&lower),
        "padding-top" => {
            if let Some(px) = parse_px(&lower) {
                style.padding[0] = px.max(0.0);
            }
        }
        "padding-right" => {
            if let Some(px) = parse_px(&lower) {
                style.padding[1] = px.max(0.0);
            }
        }
        "padding-bottom" => {
            if let Some(px) = parse_px(&lower) {
                style.padding[2] = px.max(0.0);
            }
        }
        "padding-left" => {
            if let Some(px) = parse_px(&lower) {
                style.padding[3] = px.max(0.0);
            }
        }
        "margin" => style.margin = parse_box_edges(&lower),
        "margin-top" => {
            if let Some(px) = parse_px(&lower) {
                style.margin[0] = px;
            }
        }
        "margin-right" => {
            if let Some(px) = parse_px(&lower) {
                style.margin[1] = px;
            }
        }
        "margin-bottom" => {
            if let Some(px) = parse_px(&lower) {
                style.margin[2] = px;
            }
        }
        "margin-left" => {
            if let Some(px) = parse_px(&lower) {
                style.margin[3] = px;
            }
        }
        "background" | "background-color" | "background-image" => {
            if let Some(grad) = parse_linear_gradient(val) {
                style.background = Some(grad);
            } else if let Some(col) = parse_css_color(val) {
                style.background = Some(BackgroundPaint::Solid(col));
            }
        }
        "color" => {
            if let Some(col) = parse_css_color(val) {
                style.color = col;
            }
        }
        "border" => {
            for tok in split_css_tokens(val) {
                if let Some(px) = parse_px(&tok) {
                    style.border_width = px.max(0.0);
                } else if let Some(col) = parse_css_color(&tok) {
                    style.border_color = col;
                }
            }
        }
        "border-width" => {
            if let Some(px) = parse_px(&lower) {
                style.border_width = px.max(0.0);
            }
        }
        "border-color" => {
            if let Some(col) = parse_css_color(val) {
                style.border_color = col;
            }
        }
        "border-radius" => {
            if let Some(px) = parse_px(&lower) {
                style.border_radius = px.max(0.0);
            }
        }
        "box-shadow" => {
            if lower == "none" {
                style.box_shadow = None;
            } else {
                let mut nums = Vec::new();
                let mut col = [0, 0, 0, 140];
                for tok in split_css_tokens(val) {
                    if let Some(c) = parse_css_color(&tok) {
                        col = c;
                    } else if let Some(px) = parse_px(&tok) {
                        nums.push(px);
                    }
                }
                if nums.len() >= 2 {
                    style.box_shadow = Some(BoxShadow {
                        dx: nums[0],
                        dy: nums[1],
                        blur: nums.get(2).copied().unwrap_or(0.0),
                        color: col,
                    });
                }
            }
        }
        "opacity" => {
            if let Ok(op) = lower.parse::<f32>() {
                style.opacity = op.clamp(0.0, 1.0);
            }
        }
        "font-size" => {
            if let Some(px) = parse_px(&lower) {
                style.font_size = px.clamp(8.0, 96.0);
            }
        }
        "font-weight" => {
            style.bold = lower == "bold"
                || lower == "bolder"
                || lower.parse::<u32>().is_ok_and(|w| w >= 600);
        }
        "text-align" => {
            style.text_align = match lower.as_str() {
                "center" => TextAlign::Center,
                "right" | "end" => TextAlign::Right,
                _ => TextAlign::Left,
            };
        }
        "overflow" => {
            style.overflow_hidden = lower == "hidden" || lower == "clip";
        }
        "z-index" => {
            if let Ok(z) = lower.parse::<i32>() {
                style.z_index = z;
            }
        }
        _ => {}
    }
}

pub fn parse_css_color(raw: &str) -> Option<[u8; 4]> {
    let s = raw.trim().to_ascii_lowercase();
    if s == "transparent" || s == "none" {
        return Some([0, 0, 0, 0]);
    }
    if let Some(hex) = s.strip_prefix('#') {
        if hex.len() == 3 {
            let r = u8::from_str_radix(&hex[0..1], 16).ok()? * 17;
            let g = u8::from_str_radix(&hex[1..2], 16).ok()? * 17;
            let b = u8::from_str_radix(&hex[2..3], 16).ok()? * 17;
            return Some([b, g, r, 255]);
        }
        if hex.len() == 6 {
            let r = u8::from_str_radix(&hex[0..2], 16).ok()?;
            let g = u8::from_str_radix(&hex[2..4], 16).ok()?;
            let b = u8::from_str_radix(&hex[4..6], 16).ok()?;
            return Some([b, g, r, 255]);
        }
        if hex.len() == 8 {
            let r = u8::from_str_radix(&hex[0..2], 16).ok()?;
            let g = u8::from_str_radix(&hex[2..4], 16).ok()?;
            let b = u8::from_str_radix(&hex[4..6], 16).ok()?;
            let a = u8::from_str_radix(&hex[6..8], 16).ok()?;
            return Some([b, g, r, a]);
        }
    }
    if let Some(inner) = s
        .strip_prefix("rgba(")
        .or_else(|| s.strip_prefix("rgb("))
        .and_then(|v| v.strip_suffix(')'))
    {
        let parts: Vec<&str> = inner.split(',').map(str::trim).collect();
        if parts.len() >= 3 {
            let r = parts[0].parse::<f32>().ok()?.clamp(0.0, 255.0) as u8;
            let g = parts[1].parse::<f32>().ok()?.clamp(0.0, 255.0) as u8;
            let b = parts[2].parse::<f32>().ok()?.clamp(0.0, 255.0) as u8;
            let a = if let Some(ap) = parts.get(3) {
                let af = ap.parse::<f32>().ok()?;
                if af <= 1.0 {
                    (af.clamp(0.0, 1.0) * 255.0).round() as u8
                } else {
                    af.clamp(0.0, 255.0).round() as u8
                }
            } else {
                255
            };
            return Some([b, g, r, a]);
        }
    }
    Some(match s.as_str() {
        "white" => [255, 255, 255, 255],
        "black" => [0, 0, 0, 255],
        "red" => [32, 32, 235, 255],
        "green" => [48, 200, 48, 255],
        "lime" => [0, 255, 0, 255],
        "blue" => [235, 96, 32, 255],
        "navy" => [128, 0, 0, 255],
        "yellow" | "gold" => [32, 215, 250, 255],
        "orange" => [0, 165, 255, 255],
        "cyan" | "aqua" => [240, 220, 32, 255],
        "magenta" => [255, 0, 255, 255],
        "purple" => [160, 32, 160, 255],
        "gray" | "grey" => [128, 128, 128, 255],
        "silver" => [192, 192, 192, 255],
        _ => return None,
    })
}

fn parse_linear_gradient(raw: &str) -> Option<BackgroundPaint> {
    let lower = raw.trim().to_ascii_lowercase();
    let idx = lower.find("linear-gradient(")?;
    let start = idx + "linear-gradient(".len();
    let end = raw[start..].rfind(')')? + start;
    let inner = &raw[start..end];
    let args = split_call_args(inner);
    if args.len() < 2 {
        return None;
    }
    let mut angle_deg = 180.0f32;
    let mut color_start_idx = 0usize;
    let first_l = args[0].trim().to_ascii_lowercase();
    if let Some(deg) = first_l
        .strip_suffix("deg")
        .and_then(|d| d.trim().parse::<f32>().ok())
    {
        angle_deg = deg;
        color_start_idx = 1;
    } else if first_l == "to right" {
        angle_deg = 90.0;
        color_start_idx = 1;
    } else if first_l == "to left" {
        angle_deg = 270.0;
        color_start_idx = 1;
    } else if first_l == "to bottom" {
        angle_deg = 180.0;
        color_start_idx = 1;
    } else if first_l == "to top" {
        angle_deg = 0.0;
        color_start_idx = 1;
    }
    let c0_tok = args.get(color_start_idx)?.split_whitespace().next()?;
    let c1_tok = args.last()?.split_whitespace().next()?;
    let start_col = parse_css_color(c0_tok)?;
    let end_col = parse_css_color(c1_tok)?;
    Some(BackgroundPaint::LinearGradient {
        angle_deg,
        start: start_col,
        end: end_col,
    })
}

fn parse_length(raw: &str) -> Option<Length> {
    let s = raw.trim().to_ascii_lowercase();
    if s == "auto" {
        return Some(Length::Auto);
    }
    if let Some(p) = s
        .strip_suffix('%')
        .and_then(|v| v.trim().parse::<f32>().ok())
    {
        return Some(Length::Percent(p));
    }
    parse_px(&s).map(Length::Px)
}

fn parse_px(raw: &str) -> Option<f32> {
    let s = raw.trim().to_ascii_lowercase();
    if let Some(v) = s.strip_suffix("px") {
        v.trim().parse::<f32>().ok()
    } else if let Some(v) = s.strip_suffix("rem").or_else(|| s.strip_suffix("em")) {
        v.trim().parse::<f32>().ok().map(|e| e * 16.0)
    } else if let Some(v) = s.strip_suffix("pt") {
        v.trim().parse::<f32>().ok().map(|p| p * 1.333)
    } else {
        s.parse::<f32>().ok()
    }
}

fn parse_box_edges(raw: &str) -> [f32; 4] {
    let vals: Vec<f32> = raw.split_whitespace().filter_map(parse_px).collect();
    match vals.len() {
        1 => [vals[0], vals[0], vals[0], vals[0]],
        2 => [vals[0], vals[1], vals[0], vals[1]],
        3 => [vals[0], vals[1], vals[2], vals[1]],
        4.. => [vals[0], vals[1], vals[2], vals[3]],
        _ => [0.0; 4],
    }
}

fn split_css_tokens(raw: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut cur = String::new();
    let mut depth = 0i32;
    for ch in raw.chars() {
        match ch {
            '(' => {
                depth += 1;
                cur.push(ch);
            }
            ')' => {
                depth = (depth - 1).max(0);
                cur.push(ch);
            }
            c if c.is_whitespace() && depth == 0 => {
                if !cur.is_empty() {
                    out.push(std::mem::take(&mut cur));
                }
            }
            _ => cur.push(ch),
        }
    }
    if !cur.is_empty() {
        out.push(cur);
    }
    out
}

fn offset_layout_box(b: &mut LayoutBox, dx: f32, dy: f32) {
    b.x += dx;
    b.y += dy;
    for c in &mut b.children {
        offset_layout_box(c, dx, dy);
    }
}

// ===========================================================================
// Anti-Aliased 2D Software Rasterizer
// ===========================================================================

struct FrameBuf<'a> {
    w: usize,
    h: usize,
    bgra: &'a mut [u8],
}

impl<'a> FrameBuf<'a> {
    #[inline]
    fn blend_px(&mut self, x: i32, y: i32, bgra: [u8; 4], clip: Option<[i32; 4]>) {
        if x < 0 || y < 0 || x as usize >= self.w || y as usize >= self.h || bgra[3] == 0 {
            return;
        }
        if let Some([cx0, cy0, cx1, cy1]) = clip {
            if x < cx0 || y < cy0 || x >= cx1 || y >= cy1 {
                return;
            }
        }
        let idx = (y as usize * self.w + x as usize) * 4;
        let a = u32::from(bgra[3]);
        if a == 255 {
            self.bgra[idx..idx + 4].copy_from_slice(&bgra);
            return;
        }
        let inv = 255 - a;
        let dst_a = u32::from(self.bgra[idx + 3]);
        let out_a = a + (dst_a * inv) / 255;
        if out_a == 0 {
            return;
        }
        for c in 0..3 {
            self.bgra[idx + c] =
                ((u32::from(bgra[c]) * a + u32::from(self.bgra[idx + c]) * inv) / 255) as u8;
        }
        self.bgra[idx + 3] = out_a.min(255) as u8;
    }

    fn fill_rounded_rect(
        &mut self,
        x: f32,
        y: f32,
        w: f32,
        h: f32,
        radius: f32,
        color: [u8; 4],
        clip: Option<[i32; 4]>,
    ) {
        if w <= 0.0 || h <= 0.0 || color[3] == 0 {
            return;
        }
        let r = radius.min(w * 0.5).min(h * 0.5).max(0.0);
        let x0 = (x.floor() as i32).max(0);
        let y0 = (y.floor() as i32).max(0);
        let x1 = ((x + w).ceil() as i32).min(self.w as i32);
        let y1 = ((y + h).ceil() as i32).min(self.h as i32);
        let cx = x + w * 0.5;
        let cy = y + h * 0.5;
        let hx = w * 0.5 - r;
        let hy = h * 0.5 - r;

        for py in y0..y1 {
            let dy = ((py as f32 + 0.5) - cy).abs() - hy;
            for px in x0..x1 {
                let dx = ((px as f32 + 0.5) - cx).abs() - hx;
                let dist = if r <= 0.5 {
                    dx.max(dy)
                } else {
                    (dx.max(0.0).hypot(dy.max(0.0))) + dx.max(dy).min(0.0) - r
                };
                if dist <= 0.5 {
                    let cov = (0.5 - dist).clamp(0.0, 1.0);
                    let mut c = color;
                    c[3] = ((f32::from(color[3]) * cov).round() as u32).min(255) as u8;
                    self.blend_px(px, py, c, clip);
                }
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn fill_gradient_rounded_rect(
        &mut self,
        x: f32,
        y: f32,
        w: f32,
        h: f32,
        radius: f32,
        angle_deg: f32,
        start: [u8; 4],
        end: [u8; 4],
        opacity: f32,
        clip: Option<[i32; 4]>,
    ) {
        if w <= 0.0 || h <= 0.0 {
            return;
        }
        let r = radius.min(w * 0.5).min(h * 0.5).max(0.0);
        let x0 = (x.floor() as i32).max(0);
        let y0 = (y.floor() as i32).max(0);
        let x1 = ((x + w).ceil() as i32).min(self.w as i32);
        let y1 = ((y + h).ceil() as i32).min(self.h as i32);
        let cx = x + w * 0.5;
        let cy = y + h * 0.5;
        let hx = w * 0.5 - r;
        let hy = h * 0.5 - r;
        let rad = (angle_deg - 90.0).to_radians();
        let gx = rad.cos();
        let gy = rad.sin();

        for py in y0..y1 {
            let fy = ((py as f32 + 0.5) - y) / h.max(1.0);
            let dy = ((py as f32 + 0.5) - cy).abs() - hy;
            for px in x0..x1 {
                let dx = ((px as f32 + 0.5) - cx).abs() - hx;
                let dist = if r <= 0.5 {
                    dx.max(dy)
                } else {
                    (dx.max(0.0).hypot(dy.max(0.0))) + dx.max(dy).min(0.0) - r
                };
                if dist <= 0.5 {
                    let fx = ((px as f32 + 0.5) - x) / w.max(1.0);
                    let t = ((fx - 0.5) * gx + (fy - 0.5) * gy + 0.5).clamp(0.0, 1.0);
                    let cov = (0.5 - dist).clamp(0.0, 1.0) * opacity;
                    let mut c = [0u8; 4];
                    for k in 0..4 {
                        c[k] = (f32::from(start[k]) * (1.0 - t) + f32::from(end[k]) * t)
                            .round()
                            .clamp(0.0, 255.0) as u8;
                    }
                    c[3] = ((f32::from(c[3]) * cov).round() as u32).min(255) as u8;
                    self.blend_px(px, py, c, clip);
                }
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn stroke_rounded_rect(
        &mut self,
        x: f32,
        y: f32,
        w: f32,
        h: f32,
        radius: f32,
        stroke_w: f32,
        color: [u8; 4],
        clip: Option<[i32; 4]>,
    ) {
        if w <= 0.0 || h <= 0.0 || stroke_w <= 0.0 || color[3] == 0 {
            return;
        }
        let r = radius.min(w * 0.5).min(h * 0.5).max(0.0);
        let x0 = (x.floor() as i32).max(0);
        let y0 = (y.floor() as i32).max(0);
        let x1 = ((x + w).ceil() as i32).min(self.w as i32);
        let y1 = ((y + h).ceil() as i32).min(self.h as i32);
        let cx = x + w * 0.5;
        let cy = y + h * 0.5;
        let hx = w * 0.5 - r;
        let hy = h * 0.5 - r;

        for py in y0..y1 {
            let dy = ((py as f32 + 0.5) - cy).abs() - hy;
            for px in x0..x1 {
                let dx = ((px as f32 + 0.5) - cx).abs() - hx;
                let dist = if r <= 0.5 {
                    dx.max(dy)
                } else {
                    (dx.max(0.0).hypot(dy.max(0.0))) + dx.max(dy).min(0.0) - r
                };
                if dist <= 0.5 && dist >= -(stroke_w + 0.5) {
                    let outer = (0.5 - dist).clamp(0.0, 1.0);
                    let inner = (dist + stroke_w + 0.5).clamp(0.0, 1.0);
                    let cov = outer.min(inner);
                    let mut c = color;
                    c[3] = ((f32::from(color[3]) * cov).round() as u32).min(255) as u8;
                    self.blend_px(px, py, c, clip);
                }
            }
        }
    }

    fn fill_ellipse(
        &mut self,
        cx: f32,
        cy: f32,
        rx: f32,
        ry: f32,
        color: [u8; 4],
        clip: Option<[i32; 4]>,
    ) {
        if rx <= 0.0 || ry <= 0.0 || color[3] == 0 {
            return;
        }
        let x0 = ((cx - rx - 1.0).floor() as i32).max(0);
        let y0 = ((cy - ry - 1.0).floor() as i32).max(0);
        let x1 = ((cx + rx + 1.0).ceil() as i32).min(self.w as i32);
        let y1 = ((cy + ry + 1.0).ceil() as i32).min(self.h as i32);
        for py in y0..y1 {
            let ny = ((py as f32 + 0.5) - cy) / ry;
            for px in x0..x1 {
                let nx = ((px as f32 + 0.5) - cx) / rx;
                let d = (nx * nx + ny * ny).sqrt();
                if d <= 1.0 + 1.0 / rx.min(ry).max(1.0) {
                    let edge = ((1.0 - d) * rx.min(ry) + 0.5).clamp(0.0, 1.0);
                    let mut c = color;
                    c[3] = ((f32::from(color[3]) * edge).round() as u32).min(255) as u8;
                    self.blend_px(px, py, c, clip);
                }
            }
        }
    }

    fn draw_line(
        &mut self,
        x1: f32,
        y1: f32,
        x2: f32,
        y2: f32,
        thickness: f32,
        color: [u8; 4],
        clip: Option<[i32; 4]>,
    ) {
        let dx = x2 - x1;
        let dy = y2 - y1;
        let len = dx.hypot(dy).max(1.0);
        let steps = (len * 1.5).ceil() as usize;
        let half = (thickness * 0.5).max(0.5);
        for i in 0..=steps {
            let t = i as f32 / steps as f32;
            let px = x1 + dx * t;
            let py = y1 + dy * t;
            self.fill_ellipse(px, py, half, half, color, clip);
        }
    }

    fn fill_polygon(&mut self, pts: &[(f32, f32)], color: [u8; 4], clip: Option<[i32; 4]>) {
        if pts.len() < 3 || color[3] == 0 {
            return;
        }
        let min_y = pts
            .iter()
            .map(|p| p.1)
            .fold(f32::INFINITY, f32::min)
            .floor() as i32;
        let max_y = pts
            .iter()
            .map(|p| p.1)
            .fold(f32::NEG_INFINITY, f32::max)
            .ceil() as i32;
        let y0 = min_y.max(0);
        let y1 = max_y.min(self.h as i32);
        let mut xs = Vec::new();
        for py in y0..y1 {
            let fy = py as f32 + 0.5;
            xs.clear();
            for i in 0..pts.len() {
                let (ax, ay) = pts[i];
                let (bx, by) = pts[(i + 1) % pts.len()];
                if (ay <= fy && by > fy) || (by <= fy && ay > fy) {
                    xs.push(ax + (fy - ay) * (bx - ax) / (by - ay));
                }
            }
            xs.sort_by(|a, b| a.total_cmp(b));
            for span in xs.chunks_exact(2) {
                let sx0 = (span[0].floor() as i32).max(0);
                let sx1 = (span[1].ceil() as i32).min(self.w as i32);
                for px in sx0..sx1 {
                    self.blend_px(px, py, color, clip);
                }
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn draw_text(
        &mut self,
        x0: f32,
        y0: f32,
        text: &str,
        scale: u32,
        bold: bool,
        color: [u8; 4],
        clip: Option<[i32; 4]>,
    ) {
        let sc = scale.max(1) as i32;
        let adv = 6 * sc;
        let bx = x0.round() as i32;
        let by = y0.round() as i32;
        for (ci, ch) in text.chars().enumerate() {
            let rows = glyph_5x7(ch);
            let gx = bx + ci as i32 * adv;
            for (ry, &bits) in rows.iter().enumerate() {
                for rx in 0..5 {
                    if (bits >> (4 - rx)) & 1 != 0 {
                        let px = gx + rx * sc;
                        let py = by + ry as i32 * sc;
                        let extra = i32::from(bold);
                        for dy in 0..sc {
                            for dx in 0..(sc + extra) {
                                self.blend_px(px + dx, py + dy, color, clip);
                            }
                        }
                    }
                }
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn blit_bgra_scaled(
        &mut self,
        src: &[u8],
        sw: usize,
        sh: usize,
        dx: f32,
        dy: f32,
        dw: f32,
        dh: f32,
        opacity: f32,
        clip: Option<[i32; 4]>,
    ) {
        if sw == 0 || sh == 0 || dw <= 0.0 || dh <= 0.0 || src.len() < sw * sh * 4 {
            return;
        }
        let x0 = (dx.floor() as i32).max(0);
        let y0 = (dy.floor() as i32).max(0);
        let x1 = ((dx + dw).ceil() as i32).min(self.w as i32);
        let y1 = ((dy + dh).ceil() as i32).min(self.h as i32);
        for py in y0..y1 {
            let sy = (((py as f32 - dy) * sh as f32 / dh) as usize).min(sh - 1);
            for px in x0..x1 {
                let sx = (((px as f32 - dx) * sw as f32 / dw) as usize).min(sw - 1);
                let si = (sy * sw + sx) * 4;
                let mut c = [src[si], src[si + 1], src[si + 2], src[si + 3]];
                c[3] = ((f32::from(c[3]) * opacity).round() as u32).min(255) as u8;
                self.blend_px(px, py, c, clip);
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn paint_background(
    fb: &mut FrameBuf<'_>,
    x: f32,
    y: f32,
    w: f32,
    h: f32,
    radius: f32,
    style: &ComputedStyle,
    clip: Option<[i32; 4]>,
) {
    match &style.background {
        Some(BackgroundPaint::Solid(col)) => {
            let mut c = *col;
            c[3] = ((f32::from(c[3]) * style.opacity).round() as u32).min(255) as u8;
            fb.fill_rounded_rect(x, y, w, h, radius, c, clip);
        }
        Some(BackgroundPaint::LinearGradient {
            angle_deg,
            start,
            end,
        }) => {
            fb.fill_gradient_rounded_rect(
                x,
                y,
                w,
                h,
                radius,
                *angle_deg,
                *start,
                *end,
                style.opacity,
                clip,
            );
        }
        None => {}
    }
}

fn measure_wrapped_text(text: &str, font_size: f32, max_w: f32) -> (f32, f32) {
    let scale = ((font_size / 8.0).round() as u32).clamp(1, 10);
    let char_w = (6 * scale) as f32;
    let line_h = (7 * scale + scale.max(2) * 2) as f32;
    let lines = wrap_lines(text, char_w, max_w.max(char_w));
    let w = lines
        .iter()
        .map(|l| l.chars().count() as f32 * char_w)
        .fold(0.0f32, f32::max);
    let h = (lines.len().max(1) as f32) * line_h;
    (w, h)
}

fn wrap_lines(text: &str, char_w: f32, max_w: f32) -> Vec<String> {
    let max_chars = ((max_w / char_w).floor() as usize).max(1);
    let mut lines = Vec::new();
    for para in text.split('\n') {
        let mut cur = String::new();
        for word in para.split_whitespace() {
            let cur_len = cur.chars().count();
            let word_len = word.chars().count();
            if cur.is_empty() {
                cur.push_str(word);
            } else if cur_len + 1 + word_len <= max_chars {
                cur.push(' ');
                cur.push_str(word);
            } else {
                lines.push(std::mem::take(&mut cur));
                cur.push_str(word);
            }
        }
        if !cur.is_empty() || para.is_empty() {
            lines.push(cur);
        }
    }
    lines
}

#[allow(clippy::too_many_arguments)]
fn paint_wrapped_text(
    fb: &mut FrameBuf<'_>,
    x: f32,
    y: f32,
    max_w: f32,
    text: &str,
    font_size: f32,
    bold: bool,
    align: TextAlign,
    color: [u8; 4],
    clip: Option<[i32; 4]>,
) {
    let scale = ((font_size / 8.0).round() as u32).clamp(1, 10);
    let char_w = (6 * scale) as f32;
    let line_h = (7 * scale + scale.max(2) * 2) as f32;
    let lines = wrap_lines(text, char_w, max_w.max(char_w));
    for (idx, line) in lines.iter().enumerate() {
        let lw = line.chars().count() as f32 * char_w;
        let lx = match align {
            TextAlign::Left => x,
            TextAlign::Center => x + ((max_w - lw) * 0.5).max(0.0),
            TextAlign::Right => x + (max_w - lw).max(0.0),
        };
        let ly = y + idx as f32 * line_h;
        fb.draw_text(lx, ly, line, scale, bold, color, clip);
    }
}

// ===========================================================================
// JS Lexing / Parsing Helpers & Base64
// ===========================================================================

fn camel_to_kebab(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 4);
    for ch in s.chars() {
        if ch.is_ascii_uppercase() {
            out.push('-');
            out.push(ch.to_ascii_lowercase());
        } else {
            out.push(ch);
        }
    }
    out
}

fn split_js_statements(code: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut cur = String::new();
    let mut brace = 0i32;
    let mut paren = 0i32;
    let mut quote: Option<char> = None;
    let mut escape = false;
    let chars: Vec<char> = code.chars().collect();
    let mut i = 0usize;
    while i < chars.len() {
        let ch = chars[i];
        if let Some(q) = quote {
            cur.push(ch);
            if escape {
                escape = false;
            } else if ch == '\\' {
                escape = true;
            } else if ch == q {
                quote = None;
            }
            i += 1;
            continue;
        }
        // Line comment `// ...`
        if ch == '/' && chars.get(i + 1) == Some(&'/') {
            while i < chars.len() && chars[i] != '\n' {
                i += 1;
            }
            continue;
        }
        // Block comment `/* ... */`
        if ch == '/' && chars.get(i + 1) == Some(&'*') {
            i += 2;
            while i + 1 < chars.len() && !(chars[i] == '*' && chars[i + 1] == '/') {
                i += 1;
            }
            i += 2;
            continue;
        }
        match ch {
            '"' | '\'' | '`' => {
                quote = Some(ch);
                cur.push(ch);
            }
            '(' => {
                paren += 1;
                cur.push(ch);
            }
            ')' => {
                paren = (paren - 1).max(0);
                cur.push(ch);
            }
            '{' => {
                brace += 1;
                cur.push(ch);
            }
            '}' => {
                brace = (brace - 1).max(0);
                cur.push(ch);
                if brace == 0 && paren == 0 {
                    // Check if followed by `else`
                    let mut j = i + 1;
                    while j < chars.len() && chars[j].is_whitespace() {
                        j += 1;
                    }
                    let tail: String = chars[j..chars.len().min(j + 5)].iter().collect();
                    if !tail.starts_with("else") {
                        let s = std::mem::take(&mut cur);
                        if !s.trim().is_empty() {
                            out.push(s);
                        }
                    }
                }
            }
            ';' | '\n' if brace == 0 && paren == 0 => {
                let s = std::mem::take(&mut cur);
                if !s.trim().is_empty() {
                    out.push(s);
                }
            }
            _ => cur.push(ch),
        }
        i += 1;
    }
    if !cur.trim().is_empty() {
        out.push(cur);
    }
    out
}

fn find_matching_delim(s: &str, open_idx: usize, open: char, close: char) -> Option<usize> {
    let mut depth = 0i32;
    let mut quote: Option<char> = None;
    let mut esc = false;
    for (idx, ch) in s[open_idx..].char_indices() {
        if let Some(q) = quote {
            if esc {
                esc = false;
            } else if ch == '\\' {
                esc = true;
            } else if ch == q {
                quote = None;
            }
            continue;
        }
        if matches!(ch, '"' | '\'' | '`') {
            quote = Some(ch);
        } else if ch == open {
            depth += 1;
        } else if ch == close {
            depth -= 1;
            if depth == 0 {
                return Some(open_idx + idx);
            }
        }
    }
    None
}

fn parse_js_if(stmt: &str) -> Option<(String, Vec<String>, Option<Vec<String>>)> {
    let lp = stmt.find('(')?;
    let rp = find_matching_delim(stmt, lp, '(', ')')?;
    let cond = stmt[lp + 1..rp].trim().to_owned();
    let rest = stmt[rp + 1..].trim();
    let lb = rest.find('{')?;
    let rb = find_matching_delim(rest, lb, '{', '}')?;
    let then_body = split_js_statements(&rest[lb + 1..rb]);
    let after = rest[rb + 1..].trim();
    let else_body = if let Some(erest) = after.strip_prefix("else") {
        let er = erest.trim();
        if let Some(elb) = er.find('{') {
            let erb = find_matching_delim(er, elb, '{', '}')?;
            Some(split_js_statements(&er[elb + 1..erb]))
        } else {
            None
        }
    } else {
        None
    };
    Some((cond, then_body, else_body))
}

fn parse_js_for(stmt: &str) -> Option<(String, String, String, Vec<String>)> {
    let lp = stmt.find('(')?;
    let rp = find_matching_delim(stmt, lp, '(', ')')?;
    let parts: Vec<&str> = stmt[lp + 1..rp].split(';').collect();
    if parts.len() != 3 {
        return None;
    }
    let rest = stmt[rp + 1..].trim();
    let lb = rest.find('{')?;
    let rb = find_matching_delim(rest, lb, '{', '}')?;
    Some((
        parts[0].trim().to_owned(),
        parts[1].trim().to_owned(),
        parts[2].trim().to_owned(),
        split_js_statements(&rest[lb + 1..rb]),
    ))
}

fn extract_callback_code(arg: &str) -> String {
    let s = arg.trim();
    // Arrow function `() => { ... }` or `(t) => expr`
    if let Some(idx) = s.find("=>") {
        let body = s[idx + 2..].trim();
        if body.starts_with('{') && body.ends_with('}') {
            return body[1..body.len() - 1].trim().to_owned();
        }
        return body.to_owned();
    }
    // Anonymous `function() { ... }`
    if s.starts_with("function") {
        if let (Some(lb), Some(rb)) = (s.find('{'), s.rfind('}')) {
            if lb < rb {
                return s[lb + 1..rb].trim().to_owned();
            }
        }
    }
    s.to_owned()
}

fn strip_outer_parens(mut s: &str) -> &str {
    while s.starts_with('(') && s.ends_with(')') {
        if find_matching_delim(s, 0, '(', ')') == Some(s.len() - 1) {
            s = s[1..s.len() - 1].trim();
        } else {
            break;
        }
    }
    s
}

fn is_single_quoted_span(s: &str, q: char) -> bool {
    let mut esc = false;
    for (idx, ch) in s.char_indices().skip(1) {
        if esc {
            esc = false;
        } else if ch == '\\' {
            esc = true;
        } else if ch == q {
            return idx == s.len() - 1;
        }
    }
    false
}

fn unescape_js_str(s: &str) -> String {
    s.replace("\\n", "\n")
        .replace("\\t", "\t")
        .replace("\\\"", "\"")
        .replace("\\'", "'")
        .replace("\\\\", "\\")
}

fn split_assignment(s: &str) -> Option<(&str, &str)> {
    let mut depth = 0i32;
    let mut quote: Option<u8> = None;
    let b = s.as_bytes();
    for i in 0..b.len() {
        if let Some(q) = quote {
            if b[i] == q && (i == 0 || b[i - 1] != b'\\') {
                quote = None;
            }
            continue;
        }
        match b[i] {
            b'"' | b'\'' | b'`' => quote = Some(b[i]),
            b'(' | b'{' | b'[' => depth += 1,
            b')' | b'}' | b']' => depth = (depth - 1).max(0),
            b'=' if depth == 0 => {
                let prev = if i > 0 { b[i - 1] } else { 0 };
                let next = b.get(i + 1).copied().unwrap_or(0);
                if !matches!(prev, b'=' | b'!' | b'<' | b'>' | b'+' | b'-' | b'*' | b'/')
                    && next != b'='
                    && next != b'>'
                {
                    return Some((&s[..i], &s[i + 1..]));
                }
            }
            _ => {}
        }
    }
    None
}

fn split_compound_assignment(s: &str) -> Option<(&str, &str, &str)> {
    let mut depth = 0i32;
    let mut quote: Option<u8> = None;
    let b = s.as_bytes();
    for i in 0..b.len().saturating_sub(1) {
        if let Some(q) = quote {
            if b[i] == q && (i == 0 || b[i - 1] != b'\\') {
                quote = None;
            }
            continue;
        }
        match b[i] {
            b'"' | b'\'' | b'`' => quote = Some(b[i]),
            b'(' | b'{' | b'[' => depth += 1,
            b')' | b'}' | b']' => depth = (depth - 1).max(0),
            b'+' | b'-' | b'*' if depth == 0 && b[i + 1] == b'=' => {
                return Some((&s[..i], &s[i..i + 2], &s[i + 2..]));
            }
            _ => {}
        }
    }
    None
}

fn split_ternary(s: &str) -> Option<(&str, &str, &str)> {
    let mut depth = 0i32;
    let mut quote: Option<u8> = None;
    let mut q_idx = None;
    let b = s.as_bytes();
    for i in 0..b.len() {
        if let Some(q) = quote {
            if b[i] == q && (i == 0 || b[i - 1] != b'\\') {
                quote = None;
            }
            continue;
        }
        match b[i] {
            b'"' | b'\'' | b'`' => quote = Some(b[i]),
            b'(' | b'{' | b'[' => depth += 1,
            b')' | b'}' | b']' => depth = (depth - 1).max(0),
            b'?' if depth == 0 && q_idx.is_none() => q_idx = Some(i),
            b':' if depth == 0 => {
                if let Some(qi) = q_idx {
                    return Some((&s[..qi], &s[qi + 1..i], &s[i + 1..]));
                }
            }
            _ => {}
        }
    }
    None
}

fn split_binary_op<'a>(
    s: &'a str,
    ops: &[&'static str],
) -> Option<(&'a str, &'static str, &'a str)> {
    let mut depth = 0i32;
    let mut quote: Option<u8> = None;
    let b = s.as_bytes();
    let mut found: Option<(usize, &'static str)> = None;
    let mut i = 0usize;
    while i < b.len() {
        if let Some(q) = quote {
            if b[i] == q && (i == 0 || b[i - 1] != b'\\') {
                quote = None;
            }
            i += 1;
            continue;
        }
        match b[i] {
            b'"' | b'\'' | b'`' => {
                quote = Some(b[i]);
                i += 1;
                continue;
            }
            b'(' | b'{' | b'[' => {
                depth += 1;
                i += 1;
                continue;
            }
            b')' | b'}' | b']' => {
                depth = (depth - 1).max(0);
                i += 1;
                continue;
            }
            _ => {}
        }
        if depth == 0 && i > 0 {
            for &op in ops {
                if s[i..].starts_with(op) {
                    // Do not split unary `-` or `===` as `==`
                    if op == "-" {
                        let prev = s[..i].trim_end().as_bytes().last().copied().unwrap_or(0);
                        if matches!(
                            prev,
                            b'+' | b'-' | b'*' | b'/' | b'(' | b',' | b'=' | b'?' | b':'
                        ) {
                            continue;
                        }
                    }
                    if op == "==" && s[i..].starts_with("===") {
                        continue;
                    }
                    if op == "!=" && s[i..].starts_with("!==") {
                        continue;
                    }
                    if (op == "<" && s[i..].starts_with("<="))
                        || (op == ">" && s[i..].starts_with(">="))
                    {
                        continue;
                    }
                    found = Some((i, op));
                    i += op.len();
                    break;
                }
            }
        }
        i += 1;
    }
    found.map(|(idx, op)| (&s[..idx], op, &s[idx + op.len()..]))
}

fn find_call_open_paren(s: &str) -> Option<usize> {
    let mut depth = 0i32;
    let mut quote: Option<u8> = None;
    let b = s.as_bytes();
    for i in (0..b.len()).rev() {
        if let Some(q) = quote {
            if b[i] == q && (i == 0 || b[i - 1] != b'\\') {
                quote = None;
            }
            continue;
        }
        match b[i] {
            b'"' | b'\'' | b'`' => quote = Some(b[i]),
            b')' => depth += 1,
            b'(' => {
                depth -= 1;
                if depth == 0 {
                    return (i > 0).then_some(i);
                }
            }
            _ => {}
        }
    }
    None
}

fn split_call_args(raw: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut cur = String::new();
    let mut depth = 0i32;
    let mut quote: Option<char> = None;
    let mut esc = false;
    for ch in raw.chars() {
        if let Some(q) = quote {
            cur.push(ch);
            if esc {
                esc = false;
            } else if ch == '\\' {
                esc = true;
            } else if ch == q {
                quote = None;
            }
            continue;
        }
        match ch {
            '"' | '\'' | '`' => {
                quote = Some(ch);
                cur.push(ch);
            }
            '(' | '{' | '[' => {
                depth += 1;
                cur.push(ch);
            }
            ')' | '}' | ']' => {
                depth = (depth - 1).max(0);
                cur.push(ch);
            }
            ',' if depth == 0 => {
                out.push(std::mem::take(&mut cur).trim().to_owned());
            }
            _ => cur.push(ch),
        }
    }
    if !cur.trim().is_empty() {
        out.push(cur.trim().to_owned());
    }
    out
}

fn split_top_level_dot(s: &str) -> Option<(&str, &str)> {
    let mut depth = 0i32;
    let mut quote: Option<u8> = None;
    let b = s.as_bytes();
    for i in (0..b.len()).rev() {
        if let Some(q) = quote {
            if b[i] == q && (i == 0 || b[i - 1] != b'\\') {
                quote = None;
            }
            continue;
        }
        match b[i] {
            b'"' | b'\'' | b'`' => quote = Some(b[i]),
            b')' | b'}' | b']' => depth += 1,
            b'(' | b'{' | b'[' => depth = (depth - 1).max(0),
            b'.' if depth == 0 => {
                let rhs = s[i + 1..].trim();
                if !rhs.is_empty() && rhs.bytes().all(|c| c.is_ascii_alphanumeric() || c == b'_') {
                    return Some((&s[..i], rhs));
                }
            }
            _ => {}
        }
    }
    None
}

fn decode_base64(input: &str) -> Option<Vec<u8>> {
    let clean: Vec<u8> = input.bytes().filter(|b| !b.is_ascii_whitespace()).collect();
    let val = |b: u8| -> Option<u8> {
        match b {
            b'A'..=b'Z' => Some(b - b'A'),
            b'a'..=b'z' => Some(b - b'a' + 26),
            b'0'..=b'9' => Some(b - b'0' + 52),
            b'+' => Some(62),
            b'/' => Some(63),
            _ => None,
        }
    };
    let mut out = Vec::with_capacity(clean.len() * 3 / 4);
    for chunk in clean.chunks(4) {
        if chunk.len() < 2 {
            break;
        }
        let a = val(chunk[0])?;
        let b = val(chunk[1])?;
        out.push((a << 2) | (b >> 4));
        if chunk.len() > 2 && chunk[2] != b'=' {
            let c = val(chunk[2])?;
            out.push((b << 4) | (c >> 2));
            if chunk.len() > 3 && chunk[3] != b'=' {
                let d = val(chunk[3])?;
                out.push((c << 6) | d);
            }
        }
    }
    Some(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn browser_engine_renders_flexbox_css_svg_canvas_and_live_js_ticks() {
        let html = r##"<!DOCTYPE html>
<html>
<head>
<style>
  body { background: transparent; margin: 0; }
  .bar {
    display: flex;
    flex-direction: row;
    justify-content: space-between;
    align-items: center;
    width: 320px;
    height: 80px;
    padding: 8px;
    border-radius: 12px;
    background: linear-gradient(90deg, #102030, #2060a0);
    border: 2px solid #00ffff;
  }
  #score { color: #ffffff; font-size: 24px; font-weight: bold; }
</style>
</head>
<body>
  <div class="bar">
    <svg width="40" height="40"><circle cx="20" cy="20" r="16" fill="#ff3030"/></svg>
    <div id="score">0</div>
    <canvas id="meter" width="48" height="40"></canvas>
  </div>
  <script>
    let count = 0;
    const el = document.getElementById("score");
    const cv = document.getElementById("meter");
    const ctx = cv.getContext("2d");
    function update() {
      count += 1;
      el.textContent = "PTS " + count;
      ctx.clearRect(0, 0, 48, 40);
      ctx.fillStyle = "#00ff00";
      ctx.fillRect(0, 0, count * 10, 40);
    }
    update();
    setInterval(update, 50);
  </script>
</body>
</html>"##;
        let mut doc = BrowserDocument::parse(html, None, None).expect("parse browser doc");
        assert!(doc.has_live_timers(), "setInterval timer must register");

        let mut frame1 = vec![0u8; 320 * 120 * 4];
        doc.render_into(320, 120, &mut frame1)
            .expect("render frame 1");
        // Transparent area outside the 80px bar remains alpha == 0.
        assert_eq!(frame1[(110 * 320 + 160) * 4 + 3], 0);
        // SVG red circle painted on left side of the flex bar.
        assert!(frame1
            .chunks_exact(4)
            .any(|px| px[2] > 200 && px[1] < 80 && px[0] < 80 && px[3] > 200));
        // Canvas green meter bar painted on right side.
        let green1 = frame1
            .chunks_exact(4)
            .filter(|px| px[1] > 220 && px[0] < 40 && px[2] < 40 && px[3] > 200)
            .count();
        assert!(
            green1 > 100,
            "canvas green bar should render on tick 0, got {green1}"
        );

        // Tick 100ms later: interval fires, JS increments score & widens green meter bar.
        assert!(doc.tick(100));
        let mut frame2 = vec![0u8; 320 * 120 * 4];
        doc.render_into(320, 120, &mut frame2)
            .expect("render frame 2");
        let green2 = frame2
            .chunks_exact(4)
            .filter(|px| px[1] > 220 && px[0] < 40 && px[2] < 40 && px[3] > 200)
            .count();
        assert!(
            green2 > green1,
            "JS interval tick must animate canvas meter wider ({green1} -> {green2})"
        );
        assert_ne!(frame1, frame2, "animated browser frames must differ");
    }
}
