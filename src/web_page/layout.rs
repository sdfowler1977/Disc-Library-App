//! Modern CSS layout engine for the web-page renderer: block/inline flow,
//! floats & clearing, HTML tables (`colspan`/`rowspan`), CSS Flexbox, CSS Grid
//! (`fr`, `repeat`, `minmax`, explicit & auto placement), positioned elements
//! (`relative`, `absolute`, `fixed`, `sticky`) with `z-index` stacking,
//! `inline-block`, inline `<svg>`, `<canvas>`, `<video>`/`<audio>` frames,
//! and `<iframe>` subdocuments.

use std::collections::BTreeMap;
use std::rc::Rc;

use super::{
    apply_text_transform, is_block_element, measure_text, parse_length, resolve_reference,
    ComputedStyle, Element, Fragment, InlineBuilder, LayoutBox, LayoutChild, LengthSpec, LineFlow,
    Node, Picture, Rgba,
};
use crate::motion_graphics::{Font, FontBook, Rect};

/// Shared read-only context threaded through layout passes.
pub struct LayoutContext<'a> {
    pub styles: &'a BTreeMap<usize, ComputedStyle>,
    pub pictures: &'a BTreeMap<String, Rc<Picture>>,
    pub element_pictures: &'a BTreeMap<usize, Rc<Picture>>,
    pub font: &'a Font,
    pub fonts: &'a FontBook,
    pub base: &'a str,
    pub viewport: Rect,
}

impl<'a> LayoutContext<'a> {
    pub fn font_for(&self, style: &ComputedStyle) -> &'a Font {
        super::fonts::resolve_font(self.fonts, &style.font_family, self.font)
    }
    pub fn style_of(&self, element: &Element) -> ComputedStyle {
        self.styles
            .get(&(element as *const Element as usize))
            .cloned()
            .unwrap_or_default()
    }

    pub fn picture_of(&self, element: &Element) -> Option<Rc<Picture>> {
        if let Some(pic) = self
            .element_pictures
            .get(&(element as *const Element as usize))
        {
            return Some(Rc::clone(pic));
        }
        if let Some(src) = element.attribute("src") {
            let resolved = resolve_reference(self.base, src);
            if let Some(pic) = self.pictures.get(&resolved) {
                return Some(Rc::clone(pic));
            }
        }
        // Check child <source src="..."> for <video> / <audio>
        if matches!(element.name.as_str(), "video" | "audio") {
            for child in &element.children {
                if let Node::Element(el) = child {
                    if el.name == "source" {
                        if let Some(src) = el.attribute("src") {
                            let resolved = resolve_reference(self.base, src);
                            if let Some(pic) = self.pictures.get(&resolved) {
                                return Some(Rc::clone(pic));
                            }
                        }
                    }
                }
            }
            if let Some(poster) = element.attribute("poster") {
                let resolved = resolve_reference(self.base, poster);
                if let Some(pic) = self.pictures.get(&resolved) {
                    return Some(Rc::clone(pic));
                }
            }
        }
        None
    }

    pub fn resolve_len(
        &self,
        spec: Option<LengthSpec>,
        pct_ref: f64,
        font_size: f64,
    ) -> Option<f64> {
        spec.map(|s| {
            s.resolve(
                pct_ref,
                font_size,
                self.viewport.width,
                self.viewport.height,
            )
        })
    }
}

/// Recursively shift an already-laid-out `LayoutBox` and all of its children
/// by `(dx, dy)`.
pub(super) fn shift_box(node: &mut LayoutBox, dx: f64, dy: f64) {
    if dx.abs() < 1e-9 && dy.abs() < 1e-9 {
        return;
    }
    node.rect.x += dx;
    node.rect.y += dy;
    node.content.x += dx;
    node.content.y += dy;
    for child in &mut node.children {
        match child {
            LayoutChild::Block(b) => shift_box(b, dx, dy),
            LayoutChild::Inline(flow) => {
                for line in &mut flow.lines {
                    line.y += dy;
                    for frag in &mut line.fragments {
                        match frag {
                            Fragment::Text { x, .. } => *x += dx,
                            Fragment::Picture { x, .. } => *x += dx,
                        }
                    }
                }
            }
        }
    }
}

fn clamp_dimension(val: f64, min_v: Option<f64>, max_v: Option<f64>) -> f64 {
    let mut v = val;
    if let Some(mx) = max_v {
        v = v.min(mx);
    }
    if let Some(mn) = min_v {
        v = v.max(mn);
    }
    v.max(0.0)
}

fn is_replaced_element(name: &str) -> bool {
    matches!(name, "img" | "svg" | "video" | "audio" | "iframe")
}

fn is_out_of_flow(style: &ComputedStyle) -> bool {
    matches!(style.position.as_str(), "absolute" | "fixed")
}

fn is_positioned(style: &ComputedStyle) -> bool {
    matches!(
        style.position.as_str(),
        "relative" | "absolute" | "fixed" | "sticky"
    )
}

fn attr_px(element: &Element, attr: &str, font_size: f64) -> Option<f64> {
    element
        .attribute(attr)
        .and_then(|v| parse_length(v, font_size))
}

fn box_chrome_h(style: &ComputedStyle) -> f64 {
    style.padding[1] + style.padding[3] + style.border_width[1] + style.border_width[3]
}

fn box_chrome_v(style: &ComputedStyle) -> f64 {
    style.padding[0] + style.padding[2] + style.border_width[0] + style.border_width[2]
}

fn resolve_element_width(
    element: &Element,
    style: &ComputedStyle,
    containing_w: f64,
    ctx: &LayoutContext,
    picture: Option<&Rc<Picture>>,
    shrink_to_fit: bool,
) -> (f64, bool) {
    let chrome_h = box_chrome_h(style);
    let specified = ctx
        .resolve_len(style.width_spec, containing_w, style.font_size)
        .or_else(|| {
            if is_replaced_element(&element.name) || element.name == "canvas" {
                attr_px(element, "width", style.font_size)
            } else {
                None
            }
        });
    let min_w = ctx.resolve_len(style.min_width, containing_w, style.font_size);
    let max_w = ctx.resolve_len(style.max_width, containing_w, style.font_size);

    let raw_border_w = if let Some(w) = specified {
        let bw = if style.box_sizing == "border-box" {
            w
        } else {
            w + chrome_h
        };
        return (clamp_dimension(bw, min_w, max_w), true);
    } else if is_replaced_element(&element.name) {
        let intrinsic =
            picture
                .map(|p| p.width as f64)
                .unwrap_or_else(|| match element.name.as_str() {
                    "iframe" | "video" | "svg" => 300.0,
                    "audio" => {
                        if element.attribute("controls").is_some() {
                            300.0
                        } else {
                            0.0
                        }
                    }
                    _ => 0.0,
                });
        intrinsic + chrome_h
    } else if element.name == "canvas" {
        300.0 + chrome_h
    } else if shrink_to_fit {
        let intrinsic = estimate_intrinsic_width(element, ctx);
        (intrinsic + chrome_h).min(containing_w.max(chrome_h))
    } else {
        (containing_w - style.margin[1] - style.margin[3]).max(chrome_h)
    };
    (clamp_dimension(raw_border_w, min_w, max_w), false)
}

fn estimate_intrinsic_width(element: &Element, ctx: &LayoutContext) -> f64 {
    let style = ctx.style_of(element);
    if style.display == "none" {
        return 0.0;
    }
    if let Some(w) = ctx.resolve_len(style.width_spec, ctx.viewport.width, style.font_size) {
        return if style.box_sizing == "border-box" {
            w
        } else {
            w + box_chrome_h(&style)
        };
    }
    if is_replaced_element(&element.name) || element.name == "canvas" {
        if let Some(aw) = attr_px(element, "width", style.font_size) {
            return aw + box_chrome_h(&style);
        }
        if let Some(pic) = ctx.picture_of(element) {
            return pic.width as f64 + box_chrome_h(&style);
        }
        if matches!(element.name.as_str(), "canvas" | "iframe" | "video" | "svg") {
            return 300.0 + box_chrome_h(&style);
        }
        return box_chrome_h(&style);
    }
    let mut inline_w = 0.0f64;
    let mut max_w = 0.0f64;
    for child in &element.children {
        match child {
            Node::Text(t) => {
                let txt = apply_text_transform(t, &style.text_transform);
                let trimmed = txt.split_whitespace().collect::<Vec<_>>().join(" ");
                if !trimmed.is_empty() {
                    inline_w += measure_text(ctx.font_for(&style), &trimmed, &style);
                }
            }
            Node::Element(el) => {
                let cs = ctx.style_of(el);
                if cs.display == "none" || is_out_of_flow(&cs) {
                    continue;
                }
                let cw = estimate_intrinsic_width(el, ctx) + cs.margin[1] + cs.margin[3];
                if is_block_like(el, &cs) {
                    max_w = max_w.max(inline_w).max(cw);
                    inline_w = 0.0;
                } else {
                    inline_w += cw;
                }
            }
        }
    }
    max_w.max(inline_w) + box_chrome_h(&style)
}

fn is_block_like(el: &Element, style: &ComputedStyle) -> bool {
    match style.display.as_str() {
        "inline" | "inline-block" | "inline-flex" | "inline-grid" => false,
        "block" | "flex" | "grid" | "table" | "list-item" | "table-row" | "table-row-group"
        | "table-header-group" | "table-footer-group" | "table-caption" => true,
        _ => is_block_element(&el.name),
    }
}

/// Top-level layout entry point for an element inside `containing`.
pub(super) fn layout_element(
    element: &Element,
    containing: Rect,
    ctx: &LayoutContext,
    warnings: &mut Vec<String>,
) -> Option<LayoutBox> {
    layout_element_inner(element, containing, ctx, containing, false, warnings)
}

fn layout_element_inner(
    element: &Element,
    containing: Rect,
    ctx: &LayoutContext,
    positioned_cb: Rect,
    shrink_to_fit: bool,
    warnings: &mut Vec<String>,
) -> Option<LayoutBox> {
    let style = ctx.style_of(element);
    if style.display == "none" {
        return None;
    }

    match style.display.as_str() {
        "flex" | "inline-flex" => {
            return layout_flex(
                element,
                containing,
                ctx,
                positioned_cb,
                shrink_to_fit,
                warnings,
            );
        }
        "grid" | "inline-grid" => {
            return layout_grid(
                element,
                containing,
                ctx,
                positioned_cb,
                shrink_to_fit,
                warnings,
            );
        }
        "table" => {
            return layout_table(
                element,
                containing,
                ctx,
                positioned_cb,
                shrink_to_fit,
                warnings,
            );
        }
        _ => {}
    }

    let picture = ctx.picture_of(element);
    let is_replaced = is_replaced_element(&element.name);
    let chrome_h = box_chrome_h(&style);
    let chrome_v = box_chrome_v(&style);

    let (border_box_width, width_was_explicit) = resolve_element_width(
        element,
        &style,
        containing.width,
        ctx,
        picture.as_ref(),
        shrink_to_fit,
    );
    let content_width = (border_box_width - chrome_h).max(0.0);

    let x = if style.margin_auto[1] && style.margin_auto[3] && width_was_explicit {
        containing.x + ((containing.width - border_box_width) / 2.0).max(0.0)
    } else if style.margin_auto[3] && width_was_explicit {
        containing.x + (containing.width - border_box_width - style.margin[1]).max(0.0)
    } else {
        containing.x + style.margin[3]
    };
    let y = containing.y + style.margin[0];
    let content_x = x + style.border_width[3] + style.padding[3];
    let content_y = y + style.border_width[0] + style.padding[0];

    let mut children_out = Vec::new();
    let mut deferred_abs: Vec<&Element> = Vec::new();
    let mut cursor = 0.0f64;

    // Active floats inside this block formatting context: (rect, is_left)
    let mut floats: Vec<(Rect, bool)> = Vec::new();

    if !is_replaced {
        let mut builder = InlineBuilder::new(content_width);
        let child_pos_cb_placeholder = Rect::new(
            x + style.border_width[3],
            y + style.border_width[0],
            (border_box_width - style.border_width[1] - style.border_width[3]).max(0.0),
            containing.height,
        );
        let next_pos_cb = if is_positioned(&style) {
            child_pos_cb_placeholder
        } else {
            positioned_cb
        };

        let flush_inline = |builder: &mut InlineBuilder,
                            cursor: &mut f64,
                            floats: &[(Rect, bool)],
                            children_out: &mut Vec<LayoutChild>| {
            if builder.current.fragments.is_empty() && builder.lines.is_empty() {
                return;
            }
            let (fl_left, fl_right) =
                float_insets_at(floats, content_y + *cursor, content_x, content_width);
            let avail_w = (content_width - fl_left - fl_right).max(1.0);
            let lines = super::place_inline(
                builder,
                ctx.font_for(&style),
                content_x + fl_left,
                content_y + *cursor,
                avail_w,
                &style.text_align,
            );
            let h: f64 = lines.iter().map(|l| l.height).sum();
            *cursor += h;
            if !lines.is_empty() {
                children_out.push(LayoutChild::Inline(LineFlow { lines }));
            }
        };

        for child in &element.children {
            match child {
                Node::Text(text) => {
                    let transformed = apply_text_transform(text, &style.text_transform);
                    if style.white_space == "pre" || style.white_space == "pre-wrap" {
                        for (idx, line_part) in transformed.split('\n').enumerate() {
                            if idx > 0 {
                                builder.break_line();
                            }
                            if !line_part.is_empty() {
                                builder.current.fragments.push(Fragment::Text {
                                    text: line_part.to_string(),
                                    x: builder.offset,
                                    style: style.clone(),
                                });
                                builder.offset +=
                                    measure_text(ctx.font_for(&style), line_part, &style);
                            }
                        }
                    } else {
                        super::append_inline_text(
                            ctx.font_for(&style),
                            &mut builder,
                            &transformed,
                            &style,
                        );
                    }
                }
                Node::Element(child_el) => {
                    let child_style = ctx.style_of(child_el);
                    if child_style.display == "none" {
                        continue;
                    }
                    if is_out_of_flow(&child_style) {
                        deferred_abs.push(child_el);
                        continue;
                    }
                    // Handle floats (`float: left | right`)
                    if matches!(child_style.float_side.as_str(), "left" | "right") {
                        flush_inline(&mut builder, &mut cursor, &floats, &mut children_out);
                        let is_left = child_style.float_side == "left";
                        cursor = apply_clear(&child_style.clear_side, content_y, cursor, &floats);
                        let (fl_left, fl_right) =
                            float_insets_at(&floats, content_y + cursor, content_x, content_width);
                        let avail_w = (content_width - fl_left - fl_right).max(0.0);
                        let float_cb = Rect::new(
                            content_x + fl_left,
                            content_y + cursor,
                            avail_w,
                            containing.height,
                        );
                        if let Some(mut fbox) = layout_element_inner(
                            child_el,
                            float_cb,
                            ctx,
                            next_pos_cb,
                            true,
                            warnings,
                        ) {
                            let margin_w =
                                fbox.rect.width + fbox.style.margin[1] + fbox.style.margin[3];
                            if !is_left {
                                let target_x = content_x + content_width
                                    - fl_right
                                    - fbox.style.margin[1]
                                    - fbox.rect.width;
                                let dx = target_x - fbox.rect.x;
                                shift_box(&mut fbox, dx, 0.0);
                            }
                            let margin_rect = Rect::new(
                                fbox.rect.x - fbox.style.margin[3],
                                fbox.rect.y - fbox.style.margin[0],
                                margin_w,
                                fbox.rect.height + fbox.style.margin[0] + fbox.style.margin[2],
                            );
                            floats.push((margin_rect, is_left));
                            children_out.push(LayoutChild::Block(fbox));
                        }
                        continue;
                    }

                    // Handle `inline-block` as inline-positioned block box
                    if child_style.display == "inline-block" {
                        let (fl_left, fl_right) =
                            float_insets_at(&floats, content_y + cursor, content_x, content_width);
                        let avail_w = (content_width - fl_left - fl_right).max(1.0);
                        let ib_cb = Rect::new(
                            content_x + fl_left + builder.offset,
                            content_y + cursor,
                            avail_w,
                            containing.height,
                        );
                        if let Some(mut ibox) =
                            layout_element_inner(child_el, ib_cb, ctx, next_pos_cb, true, warnings)
                        {
                            let total_w =
                                ibox.rect.width + ibox.style.margin[1] + ibox.style.margin[3];
                            if builder.offset > 0.0 && builder.offset + total_w > avail_w {
                                flush_inline(&mut builder, &mut cursor, &floats, &mut children_out);
                                let dx = content_x + fl_left + ibox.style.margin[3] - ibox.rect.x;
                                let dy = content_y + cursor + ibox.style.margin[0] - ibox.rect.y;
                                shift_box(&mut ibox, dx, dy);
                            }
                            builder.offset += total_w;
                            let ib_h =
                                ibox.rect.height + ibox.style.margin[0] + ibox.style.margin[2];
                            if ib_h > builder.current.height {
                                builder.current.height = ib_h;
                            }
                            children_out.push(LayoutChild::Block(ibox));
                        }
                        continue;
                    }

                    if is_block_like(child_el, &child_style)
                        || child_el.name == "svg" && child_style.display != "inline"
                    {
                        flush_inline(&mut builder, &mut cursor, &floats, &mut children_out);
                        cursor = apply_clear(&child_style.clear_side, content_y, cursor, &floats);
                        let (fl_left, fl_right) =
                            float_insets_at(&floats, content_y + cursor, content_x, content_width);
                        let block_w = if child_style.overflow != "visible"
                            || matches!(child_style.display.as_str(), "flex" | "grid" | "table")
                        {
                            (content_width - fl_left - fl_right).max(0.0)
                        } else {
                            content_width
                        };
                        let block_x = if block_w < content_width {
                            content_x + fl_left
                        } else {
                            content_x
                        };
                        let child_cb =
                            Rect::new(block_x, content_y + cursor, block_w, containing.height);
                        if let Some(block) = layout_element_inner(
                            child_el,
                            child_cb,
                            ctx,
                            next_pos_cb,
                            false,
                            warnings,
                        ) {
                            cursor +=
                                block.rect.height + block.style.margin[0] + block.style.margin[2];
                            children_out.push(LayoutChild::Block(block));
                        }
                    } else {
                        append_inline_element_ext(ctx, &mut builder, child_el, warnings);
                    }
                }
            }
        }
        flush_inline(&mut builder, &mut cursor, &floats, &mut children_out);
        // Ensure block container height covers floats if overflow hidden or root
        let float_bottom = floats
            .iter()
            .map(|(r, _)| (r.bottom() - content_y).max(0.0))
            .fold(0.0f64, f64::max);
        if style.overflow != "visible" || element.name == "body" {
            cursor = cursor.max(float_bottom);
        }
    }

    let specified_height = ctx
        .resolve_len(style.height_spec, containing.height, style.font_size)
        .or_else(|| {
            if is_replaced || element.name == "canvas" {
                attr_px(element, "height", style.font_size)
            } else {
                None
            }
        });
    let min_h = ctx.resolve_len(style.min_height, containing.height, style.font_size);
    let max_h = ctx.resolve_len(style.max_height, containing.height, style.font_size);

    let raw_border_h = if let Some(h) = specified_height {
        if style.box_sizing == "border-box" {
            h
        } else {
            h + chrome_v
        }
    } else if is_replaced {
        let intrinsic_h =
            picture
                .as_ref()
                .map(|p| p.height as f64)
                .unwrap_or_else(|| match element.name.as_str() {
                    "iframe" | "video" | "svg" => 150.0,
                    "audio" => {
                        if element.attribute("controls").is_some() {
                            48.0
                        } else {
                            0.0
                        }
                    }
                    _ => 0.0,
                });
        intrinsic_h + chrome_v
    } else if element.name == "canvas" {
        150.0 + chrome_v
    } else {
        cursor + chrome_v
    };
    let border_box_height = clamp_dimension(raw_border_h, min_h, max_h);

    let mut result = LayoutBox {
        rect: Rect::new(x, y, border_box_width, border_box_height),
        content: Rect::new(
            content_x,
            content_y,
            content_width,
            (border_box_height - chrome_v).max(0.0),
        ),
        style: style.clone(),
        children: children_out,
        picture,
    };

    // Apply `position: relative` / `sticky` offset
    if matches!(style.position.as_str(), "relative" | "sticky") {
        let dx = if let Some(l) =
            ctx.resolve_len(style.left_spec, containing.width, style.font_size)
        {
            l
        } else if let Some(r) = ctx.resolve_len(style.right_spec, containing.width, style.font_size)
        {
            -r
        } else {
            0.0
        };
        let dy =
            if let Some(t) = ctx.resolve_len(style.top_spec, containing.height, style.font_size) {
                t
            } else if let Some(b) =
                ctx.resolve_len(style.bottom_spec, containing.height, style.font_size)
            {
                -b
            } else {
                0.0
            };
        shift_box(&mut result, dx, dy);
    }

    // Place deferred `position: absolute` / `position: fixed` children
    let padding_box = Rect::new(
        result.rect.x + style.border_width[3],
        result.rect.y + style.border_width[0],
        (result.rect.width - style.border_width[1] - style.border_width[3]).max(0.0),
        (result.rect.height - style.border_width[0] - style.border_width[2]).max(0.0),
    );
    let abs_cb = if is_positioned(&style) || element.name == "body" {
        padding_box
    } else {
        positioned_cb
    };
    layout_out_of_flow_children(&deferred_abs, abs_cb, ctx, &mut result.children, warnings);

    // Apply CSS `transform: translate(...)`
    if style.translate_x.abs() > 1e-6 || style.translate_y.abs() > 1e-6 {
        shift_box(&mut result, style.translate_x, style.translate_y);
    }

    Some(result)
}

fn float_insets_at(floats: &[(Rect, bool)], y: f64, content_x: f64, content_w: f64) -> (f64, f64) {
    let mut left = 0.0f64;
    let mut right = 0.0f64;
    for &(r, is_left) in floats {
        if y >= r.y && y < r.bottom() {
            if is_left {
                left = left.max((r.right() - content_x).max(0.0));
            } else {
                right = right.max((content_x + content_w - r.x).max(0.0));
            }
        }
    }
    (left, right)
}

fn apply_clear(clear: &str, content_y: f64, cursor: f64, floats: &[(Rect, bool)]) -> f64 {
    let mut c = cursor;
    for &(r, is_left) in floats {
        let matches = match clear {
            "left" => is_left,
            "right" => !is_left,
            "both" => true,
            _ => false,
        };
        if matches {
            c = c.max((r.bottom() - content_y).max(0.0));
        }
    }
    c
}

fn layout_out_of_flow_children(
    elements: &[&Element],
    abs_cb: Rect,
    ctx: &LayoutContext,
    out: &mut Vec<LayoutChild>,
    warnings: &mut Vec<String>,
) {
    for &el in elements {
        let cs = ctx.style_of(el);
        let cb = if cs.position == "fixed" {
            ctx.viewport
        } else {
            abs_cb
        };
        let top = ctx.resolve_len(cs.top_spec, cb.height, cs.font_size);
        let right = ctx.resolve_len(cs.right_spec, cb.width, cs.font_size);
        let bottom = ctx.resolve_len(cs.bottom_spec, cb.height, cs.font_size);
        let left = ctx.resolve_len(cs.left_spec, cb.width, cs.font_size);

        let stretch_w = if cs.width_spec.is_none() && left.is_some() && right.is_some() {
            Some((cb.width - left.unwrap() - right.unwrap() - cs.margin[1] - cs.margin[3]).max(0.0))
        } else {
            None
        };
        let stretch_h = if cs.height_spec.is_none() && top.is_some() && bottom.is_some() {
            Some(
                (cb.height - top.unwrap() - bottom.unwrap() - cs.margin[0] - cs.margin[2]).max(0.0),
            )
        } else {
            None
        };

        let avail_cb = Rect::new(
            cb.x,
            cb.y,
            stretch_w.unwrap_or(cb.width),
            stretch_h.unwrap_or(cb.height),
        );
        let shrink = stretch_w.is_none() && cs.width_spec.is_none();
        if let Some(mut child_box) = layout_element_inner(el, avail_cb, ctx, cb, shrink, warnings) {
            if let Some(sw) = stretch_w {
                child_box.rect.width = sw;
                child_box.content.width = (sw - box_chrome_h(&cs)).max(0.0);
            }
            if let Some(sh) = stretch_h {
                child_box.rect.height = sh;
                child_box.content.height = (sh - box_chrome_v(&cs)).max(0.0);
            }
            let target_x = if let Some(l) = left {
                cb.x + l + cs.margin[3]
            } else if let Some(r) = right {
                cb.right() - r - cs.margin[1] - child_box.rect.width
            } else {
                cb.x + cs.margin[3]
            };
            let target_y = if let Some(t) = top {
                cb.y + t + cs.margin[0]
            } else if let Some(b) = bottom {
                cb.bottom() - b - cs.margin[2] - child_box.rect.height
            } else {
                cb.y + cs.margin[0]
            };
            let dx = target_x - child_box.rect.x;
            let dy = target_y - child_box.rect.y;
            shift_box(&mut child_box, dx, dy);
            out.push(LayoutChild::Block(child_box));
        }
    }
}

fn append_inline_element_ext(
    ctx: &LayoutContext,
    builder: &mut InlineBuilder,
    element: &Element,
    warnings: &mut Vec<String>,
) {
    if element.name == "br" {
        builder.break_line();
        return;
    }
    let style = ctx.style_of(element);
    if style.display == "none" {
        return;
    }
    if matches!(element.name.as_str(), "img" | "svg" | "video" | "audio") {
        let picture = ctx
            .picture_of(element)
            .unwrap_or_else(|| Rc::new(Picture::solid(0, 0, Rgba::transparent())));
        let width = ctx
            .resolve_len(style.width_spec, builder.content_width, style.font_size)
            .or_else(|| attr_px(element, "width", style.font_size))
            .unwrap_or(picture.width as f64);
        let height = ctx
            .resolve_len(style.height_spec, ctx.viewport.height, style.font_size)
            .or_else(|| attr_px(element, "height", style.font_size))
            .unwrap_or(picture.height as f64);
        if builder.offset > 0.0 && builder.offset + width > builder.content_width {
            builder.break_line();
        }
        builder.current.fragments.push(Fragment::Picture {
            picture,
            x: builder.offset,
            width,
            height,
        });
        builder.offset += width;
        return;
    }
    for child in &element.children {
        match child {
            Node::Text(text) => super::append_inline_text(
                ctx.font_for(&style),
                builder,
                &apply_text_transform(text, &style.text_transform),
                &style,
            ),
            Node::Element(child_el) => append_inline_element_ext(ctx, builder, child_el, warnings),
        }
    }
}

// ===========================================================================
// Flexbox Layout (`display: flex | inline-flex`)
// ===========================================================================

fn layout_flex(
    element: &Element,
    containing: Rect,
    ctx: &LayoutContext,
    positioned_cb: Rect,
    shrink_to_fit: bool,
    warnings: &mut Vec<String>,
) -> Option<LayoutBox> {
    let style = ctx.style_of(element);
    let chrome_h = box_chrome_h(&style);
    let chrome_v = box_chrome_v(&style);
    let (border_box_width, width_explicit) =
        resolve_element_width(element, &style, containing.width, ctx, None, shrink_to_fit);
    let content_width = (border_box_width - chrome_h).max(0.0);
    let x = if style.margin_auto[1] && style.margin_auto[3] && width_explicit {
        containing.x + ((containing.width - border_box_width) / 2.0).max(0.0)
    } else {
        containing.x + style.margin[3]
    };
    let y = containing.y + style.margin[0];
    let content_x = x + style.border_width[3] + style.padding[3];
    let content_y = y + style.border_width[0] + style.padding[0];

    let specified_h = ctx.resolve_len(style.height_spec, containing.height, style.font_size);
    let fixed_content_h = specified_h.map(|h| {
        if style.box_sizing == "border-box" {
            (h - chrome_v).max(0.0)
        } else {
            h.max(0.0)
        }
    });

    let is_row = matches!(style.flex_direction.as_str(), "row" | "row-reverse");
    let reverse_main = matches!(
        style.flex_direction.as_str(),
        "row-reverse" | "column-reverse"
    );
    let wrap = matches!(style.flex_wrap.as_str(), "wrap" | "wrap-reverse");
    let wrap_reverse = style.flex_wrap == "wrap-reverse";
    let main_gap = if is_row {
        style.column_gap
    } else {
        style.row_gap
    };
    let cross_gap = if is_row {
        style.row_gap
    } else {
        style.column_gap
    };
    let main_limit = if is_row {
        content_width
    } else {
        fixed_content_h.unwrap_or(f64::INFINITY)
    };

    let mut flow_items: Vec<(i32, usize, &Element)> = Vec::new();
    let mut deferred_abs: Vec<&Element> = Vec::new();
    for (idx, child) in element.children.iter().enumerate() {
        if let Node::Element(el) = child {
            let cs = ctx.style_of(el);
            if cs.display == "none" {
                continue;
            }
            if is_out_of_flow(&cs) {
                deferred_abs.push(el);
            } else {
                flow_items.push((cs.order, idx, el));
            }
        }
    }
    flow_items.sort_by_key(|&(ord, idx, _)| (ord, idx));

    let next_pos_cb = if is_positioned(&style) {
        Rect::new(
            x + style.border_width[3],
            y + style.border_width[0],
            (border_box_width - style.border_width[1] - style.border_width[3]).max(0.0),
            specified_h.unwrap_or(containing.height),
        )
    } else {
        positioned_cb
    };

    struct FlexItem<'a> {
        el: &'a Element,
        style: ComputedStyle,
        base_main: f64,
        main_margin: f64,
        measured: Option<LayoutBox>,
    }

    let mut items: Vec<FlexItem> = Vec::with_capacity(flow_items.len());
    for (_, _, el) in flow_items {
        let cs = ctx.style_of(el);
        let main_margin = if is_row {
            cs.margin[1] + cs.margin[3]
        } else {
            cs.margin[0] + cs.margin[2]
        };
        let basis = ctx.resolve_len(
            cs.flex_basis,
            if is_row {
                content_width
            } else {
                fixed_content_h.unwrap_or(containing.height)
            },
            cs.font_size,
        );
        let explicit_main = if is_row {
            basis.or_else(|| ctx.resolve_len(cs.width_spec, content_width, cs.font_size))
        } else {
            basis.or_else(|| {
                ctx.resolve_len(
                    cs.height_spec,
                    fixed_content_h.unwrap_or(containing.height),
                    cs.font_size,
                )
            })
        };
        let probe_cb = Rect::new(
            content_x,
            content_y,
            if is_row {
                explicit_main.unwrap_or(content_width)
            } else {
                content_width
            },
            fixed_content_h.unwrap_or(containing.height),
        );
        let shrink_probe = is_row && explicit_main.is_none();
        let measured = layout_element_inner(el, probe_cb, ctx, next_pos_cb, shrink_probe, warnings);
        let base_main = if let Some(em) = explicit_main {
            let chrome = if is_row {
                box_chrome_h(&cs)
            } else {
                box_chrome_v(&cs)
            };
            if cs.box_sizing == "border-box" || basis.is_some() {
                em
            } else {
                em + chrome
            }
        } else if let Some(ref b) = measured {
            if is_row {
                b.rect.width
            } else {
                b.rect.height
            }
        } else {
            0.0
        };
        items.push(FlexItem {
            el,
            style: cs,
            base_main: base_main.max(0.0),
            main_margin,
            measured,
        });
    }

    // Group items into flex lines
    let mut lines: Vec<Vec<usize>> = Vec::new();
    let mut current_line: Vec<usize> = Vec::new();
    let mut line_used = 0.0f64;
    for (idx, item) in items.iter().enumerate() {
        let item_span = item.base_main + item.main_margin;
        let gap_add = if current_line.is_empty() {
            0.0
        } else {
            main_gap
        };
        if wrap && !current_line.is_empty() && line_used + gap_add + item_span > main_limit + 0.5 {
            lines.push(std::mem::take(&mut current_line));
            line_used = 0.0;
        }
        line_used += if current_line.is_empty() {
            0.0
        } else {
            main_gap
        } + item_span;
        current_line.push(idx);
    }
    if !current_line.is_empty() {
        lines.push(current_line);
    }
    if wrap_reverse {
        lines.reverse();
    }

    // Resolve each line's main sizes and lay out final item boxes
    struct PlacedLine {
        boxes: Vec<(LayoutBox, ComputedStyle)>,
        cross_size: f64,
        main_sizes: Vec<f64>,
    }

    let mut placed_lines: Vec<PlacedLine> = Vec::with_capacity(lines.len());
    for mut line in lines {
        if reverse_main {
            line.reverse();
        }
        let n = line.len();
        let gaps_total = main_gap * (n.saturating_sub(1) as f64);
        let base_total: f64 = line
            .iter()
            .map(|&i| items[i].base_main + items[i].main_margin)
            .sum::<f64>()
            + gaps_total;
        let free_space = if main_limit.is_finite() {
            main_limit - base_total
        } else {
            0.0
        };

        let mut resolved_main = vec![0.0f64; n];
        if free_space > 0.0 {
            let total_grow: f64 = line
                .iter()
                .map(|&i| items[i].style.flex_grow.max(0.0))
                .sum();
            for (pos, &i) in line.iter().enumerate() {
                let extra = if total_grow > 0.0 {
                    free_space * (items[i].style.flex_grow.max(0.0) / total_grow)
                } else {
                    0.0
                };
                resolved_main[pos] = (items[i].base_main + extra).max(0.0);
            }
        } else if free_space < 0.0 {
            let total_shrink: f64 = line
                .iter()
                .map(|&i| items[i].style.flex_shrink.max(0.0) * items[i].base_main.max(1.0))
                .sum();
            for (pos, &i) in line.iter().enumerate() {
                let shrink_w = items[i].style.flex_shrink.max(0.0) * items[i].base_main.max(1.0);
                let delta = if total_shrink > 0.0 {
                    (-free_space) * (shrink_w / total_shrink)
                } else {
                    0.0
                };
                resolved_main[pos] = (items[i].base_main - delta).max(0.0);
            }
        } else {
            for (pos, &i) in line.iter().enumerate() {
                resolved_main[pos] = items[i].base_main;
            }
        }

        let mut line_boxes = Vec::with_capacity(n);
        let mut cross_size = 0.0f64;
        for (pos, &i) in line.iter().enumerate() {
            let item = &items[i];
            let main_sz = resolved_main[pos];
            let cb = if is_row {
                Rect::new(
                    content_x,
                    content_y,
                    main_sz + item.style.margin[1] + item.style.margin[3],
                    fixed_content_h.unwrap_or(containing.height),
                )
            } else {
                Rect::new(
                    content_x,
                    content_y,
                    content_width,
                    main_sz + item.style.margin[0] + item.style.margin[2],
                )
            };
            let mut b = if let Some(b) =
                layout_element_inner(item.el, cb, ctx, next_pos_cb, false, warnings)
            {
                b
            } else if let Some(b) = item.measured.clone() {
                b
            } else {
                continue;
            };
            if is_row {
                b.rect.width = main_sz;
                b.content.width = (main_sz - box_chrome_h(&item.style)).max(0.0);
                let ch = b.rect.height + item.style.margin[0] + item.style.margin[2];
                cross_size = cross_size.max(ch);
            } else {
                b.rect.height = main_sz;
                b.content.height = (main_sz - box_chrome_v(&item.style)).max(0.0);
                let cw = b.rect.width + item.style.margin[1] + item.style.margin[3];
                cross_size = cross_size.max(cw);
            }
            line_boxes.push((b, item.style.clone()));
        }
        placed_lines.push(PlacedLine {
            boxes: line_boxes,
            cross_size,
            main_sizes: resolved_main,
        });
    }

    let total_cross_content: f64 = placed_lines.iter().map(|l| l.cross_size).sum::<f64>()
        + cross_gap * (placed_lines.len().saturating_sub(1) as f64);
    let container_cross = if is_row {
        fixed_content_h.unwrap_or(total_cross_content)
    } else {
        content_width
    };
    if placed_lines.len() == 1 && is_row && fixed_content_h.is_some() {
        placed_lines[0].cross_size = container_cross;
    }

    let mut children_out = Vec::new();
    let mut cross_cursor = 0.0f64;
    let total_main_used_max = placed_lines
        .iter()
        .map(|l| {
            l.main_sizes.iter().sum::<f64>()
                + l.boxes
                    .iter()
                    .map(|(_, s)| {
                        if is_row {
                            s.margin[1] + s.margin[3]
                        } else {
                            s.margin[0] + s.margin[2]
                        }
                    })
                    .sum::<f64>()
                + main_gap * (l.boxes.len().saturating_sub(1) as f64)
        })
        .fold(0.0f64, f64::max);

    for line in placed_lines {
        let n = line.boxes.len();
        let line_main_total: f64 = line
            .boxes
            .iter()
            .map(|(b, s)| {
                if is_row {
                    b.rect.width + s.margin[1] + s.margin[3]
                } else {
                    b.rect.height + s.margin[0] + s.margin[2]
                }
            })
            .sum::<f64>()
            + main_gap * (n.saturating_sub(1) as f64);
        let main_container = if is_row {
            content_width
        } else {
            fixed_content_h.unwrap_or(line_main_total)
        };
        let remaining = (main_container - line_main_total).max(0.0);
        let (mut main_cursor, extra_between) = match style.justify_content.as_str() {
            "flex-end" | "end" | "right" => (remaining, 0.0),
            "center" => (remaining * 0.5, 0.0),
            "space-between" if n > 1 => (0.0, remaining / (n - 1) as f64),
            "space-around" if n > 0 => {
                let slot = remaining / n as f64;
                (slot * 0.5, slot)
            }
            "space-evenly" if n > 0 => {
                let slot = remaining / (n + 1) as f64;
                (slot, slot)
            }
            _ => (0.0, 0.0),
        };

        for (mut b, cs) in line.boxes {
            let align = if cs.align_self != "auto" && !cs.align_self.is_empty() {
                cs.align_self.as_str()
            } else {
                style.align_items.as_str()
            };
            if is_row {
                let target_x = content_x + main_cursor + cs.margin[3];
                let cross_avail = (line.cross_size - cs.margin[0] - cs.margin[2]).max(0.0);
                if align == "stretch" && cs.height_spec.is_none() {
                    b.rect.height = cross_avail;
                    b.content.height = (cross_avail - box_chrome_v(&cs)).max(0.0);
                }
                let cross_off = match align {
                    "flex-end" | "end" => (cross_avail - b.rect.height).max(0.0),
                    "center" => ((cross_avail - b.rect.height) * 0.5).max(0.0),
                    _ => 0.0,
                };
                let target_y = content_y + cross_cursor + cs.margin[0] + cross_off;
                let dx = target_x - b.rect.x;
                let dy = target_y - b.rect.y;
                shift_box(&mut b, dx, dy);
                main_cursor +=
                    b.rect.width + cs.margin[1] + cs.margin[3] + main_gap + extra_between;
            } else {
                let target_y = content_y + main_cursor + cs.margin[0];
                let cross_avail = (line.cross_size - cs.margin[1] - cs.margin[3]).max(0.0);
                if align == "stretch" && cs.width_spec.is_none() {
                    b.rect.width = cross_avail;
                    b.content.width = (cross_avail - box_chrome_h(&cs)).max(0.0);
                }
                let cross_off = match align {
                    "flex-end" | "end" => (cross_avail - b.rect.width).max(0.0),
                    "center" => ((cross_avail - b.rect.width) * 0.5).max(0.0),
                    _ => 0.0,
                };
                let target_x = content_x + cross_cursor + cs.margin[3] + cross_off;
                let dx = target_x - b.rect.x;
                let dy = target_y - b.rect.y;
                shift_box(&mut b, dx, dy);
                main_cursor +=
                    b.rect.height + cs.margin[0] + cs.margin[2] + main_gap + extra_between;
            }
            children_out.push(LayoutChild::Block(b));
        }
        cross_cursor += line.cross_size + cross_gap;
    }

    let min_h = ctx.resolve_len(style.min_height, containing.height, style.font_size);
    let max_h = ctx.resolve_len(style.max_height, containing.height, style.font_size);
    let raw_h = if let Some(h) = specified_h {
        if style.box_sizing == "border-box" {
            h
        } else {
            h + chrome_v
        }
    } else if is_row {
        total_cross_content + chrome_v
    } else {
        total_main_used_max + chrome_v
    };
    let border_box_height = clamp_dimension(raw_h, min_h, max_h);

    let mut result = LayoutBox {
        rect: Rect::new(x, y, border_box_width, border_box_height),
        content: Rect::new(
            content_x,
            content_y,
            content_width,
            (border_box_height - chrome_v).max(0.0),
        ),
        style: style.clone(),
        children: children_out,
        picture: None,
    };

    if matches!(style.position.as_str(), "relative" | "sticky") {
        let dx = ctx
            .resolve_len(style.left_spec, containing.width, style.font_size)
            .or_else(|| {
                ctx.resolve_len(style.right_spec, containing.width, style.font_size)
                    .map(|v| -v)
            })
            .unwrap_or(0.0);
        let dy = ctx
            .resolve_len(style.top_spec, containing.height, style.font_size)
            .or_else(|| {
                ctx.resolve_len(style.bottom_spec, containing.height, style.font_size)
                    .map(|v| -v)
            })
            .unwrap_or(0.0);
        shift_box(&mut result, dx, dy);
    }

    let abs_cb = if is_positioned(&style) || element.name == "body" {
        Rect::new(
            result.rect.x + style.border_width[3],
            result.rect.y + style.border_width[0],
            (result.rect.width - style.border_width[1] - style.border_width[3]).max(0.0),
            (result.rect.height - style.border_width[0] - style.border_width[2]).max(0.0),
        )
    } else {
        positioned_cb
    };
    layout_out_of_flow_children(&deferred_abs, abs_cb, ctx, &mut result.children, warnings);
    Some(result)
}

// ===========================================================================
// CSS Grid Layout (`display: grid | inline-grid`)
// ===========================================================================

#[derive(Clone, Debug)]
enum GridTrack {
    Fixed(f64),
    Percent(f64),
    Fr(f64),
    Auto,
    MinMax(Box<GridTrack>, Box<GridTrack>),
}

fn parse_grid_tracks(text: &str, font_size: f64) -> Vec<GridTrack> {
    let mut tracks = Vec::new();
    let tokens = split_grid_tokens(text);
    for token in tokens {
        let lower = token.trim().to_ascii_lowercase();
        if lower.is_empty() || lower == "none" {
            continue;
        }
        if let Some(rest) = lower
            .strip_prefix("repeat(")
            .and_then(|s| s.strip_suffix(')'))
        {
            if let Some((count_str, inner)) = rest.split_once(',') {
                let count = count_str.trim().parse::<usize>().unwrap_or(1).clamp(1, 128);
                let sub = parse_grid_tracks(inner, font_size);
                for _ in 0..count {
                    tracks.extend(sub.clone());
                }
            }
            continue;
        }
        if let Some(rest) = lower
            .strip_prefix("minmax(")
            .and_then(|s| s.strip_suffix(')'))
        {
            if let Some((min_s, max_s)) = rest.split_once(',') {
                let min_t = parse_single_track(min_s, font_size);
                let max_t = parse_single_track(max_s, font_size);
                tracks.push(GridTrack::MinMax(Box::new(min_t), Box::new(max_t)));
                continue;
            }
        }
        tracks.push(parse_single_track(&lower, font_size));
    }
    tracks
}

fn parse_single_track(token: &str, font_size: f64) -> GridTrack {
    let t = token.trim();
    if t == "auto" || t == "min-content" || t == "max-content" {
        return GridTrack::Auto;
    }
    if let Some(fr_s) = t.strip_suffix("fr") {
        if let Ok(v) = fr_s.trim().parse::<f64>() {
            return GridTrack::Fr(v.max(0.0));
        }
    }
    if let Some(pct_s) = t.strip_suffix('%') {
        if let Ok(v) = pct_s.trim().parse::<f64>() {
            return GridTrack::Percent(v.max(0.0));
        }
    }
    if let Some(px) = parse_length(t, font_size) {
        return GridTrack::Fixed(px.max(0.0));
    }
    GridTrack::Auto
}

fn split_grid_tokens(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut cur = String::new();
    let mut depth = 0usize;
    for ch in text.chars() {
        match ch {
            '(' => {
                depth += 1;
                cur.push(ch);
            }
            ')' => {
                depth = depth.saturating_sub(1);
                cur.push(ch);
            }
            c if c.is_whitespace() && depth == 0 => {
                if !cur.trim().is_empty() {
                    out.push(std::mem::take(&mut cur));
                }
            }
            _ => cur.push(ch),
        }
    }
    if !cur.trim().is_empty() {
        out.push(cur);
    }
    out
}

fn parse_grid_line_span(spec: &str) -> (Option<usize>, usize) {
    let s = spec.trim();
    if s.is_empty() || s.eq_ignore_ascii_case("auto") {
        return (None, 1);
    }
    if let Some((start_s, end_s)) = s.split_once('/') {
        let start = start_s
            .trim()
            .parse::<usize>()
            .ok()
            .filter(|&n| n >= 1)
            .map(|n| n - 1);
        let end_trimmed = end_s.trim().to_ascii_lowercase();
        if let Some(span_s) = end_trimmed.strip_prefix("span") {
            let span = span_s.trim().parse::<usize>().unwrap_or(1).max(1);
            return (start, span);
        }
        if let Ok(end_line) = end_trimmed.parse::<usize>() {
            if let Some(st) = start {
                let span = end_line.saturating_sub(st + 1).max(1);
                return (Some(st), span);
            }
        }
        return (start, 1);
    }
    let lower = s.to_ascii_lowercase();
    if let Some(span_s) = lower.strip_prefix("span") {
        let span = span_s.trim().parse::<usize>().unwrap_or(1).max(1);
        return (None, span);
    }
    if let Ok(line) = lower.parse::<usize>() {
        if line >= 1 {
            return (Some(line - 1), 1);
        }
    }
    (None, 1)
}

fn resolve_grid_track_sizes(
    tracks: &[GridTrack],
    available: f64,
    gap: f64,
    auto_intrinsic: &[f64],
) -> Vec<f64> {
    let n = tracks.len();
    if n == 0 {
        return Vec::new();
    }
    let total_gap = gap * (n.saturating_sub(1) as f64);
    let usable = if available.is_finite() {
        (available - total_gap).max(0.0)
    } else {
        f64::INFINITY
    };

    let mut sizes = vec![0.0f64; n];
    let mut fr_weights = vec![0.0f64; n];
    let mut used = 0.0f64;

    for (i, t) in tracks.iter().enumerate() {
        match t {
            GridTrack::Fixed(px) => {
                sizes[i] = *px;
                used += *px;
            }
            GridTrack::Percent(pct) => {
                let v = if usable.is_finite() {
                    usable * pct / 100.0
                } else {
                    auto_intrinsic.get(i).copied().unwrap_or(0.0)
                };
                sizes[i] = v;
                used += v;
            }
            GridTrack::Auto => {
                let v = auto_intrinsic.get(i).copied().unwrap_or(0.0);
                sizes[i] = v;
                used += v;
            }
            GridTrack::Fr(w) => {
                fr_weights[i] = *w;
            }
            GridTrack::MinMax(min_t, max_t) => {
                let min_v = match min_t.as_ref() {
                    GridTrack::Fixed(px) => *px,
                    GridTrack::Percent(pct) if usable.is_finite() => usable * pct / 100.0,
                    _ => auto_intrinsic.get(i).copied().unwrap_or(0.0),
                };
                match max_t.as_ref() {
                    GridTrack::Fr(w) => {
                        sizes[i] = min_v;
                        fr_weights[i] = *w;
                        used += min_v;
                    }
                    GridTrack::Fixed(px) => {
                        let v = min_v.max(*px);
                        sizes[i] = v;
                        used += v;
                    }
                    GridTrack::Percent(pct) if usable.is_finite() => {
                        let v = min_v.max(usable * pct / 100.0);
                        sizes[i] = v;
                        used += v;
                    }
                    _ => {
                        let v = min_v.max(auto_intrinsic.get(i).copied().unwrap_or(0.0));
                        sizes[i] = v;
                        used += v;
                    }
                }
            }
        }
    }

    let total_fr: f64 = fr_weights.iter().sum();
    if total_fr > 0.0 && usable.is_finite() {
        let free = (usable - used).max(0.0);
        for i in 0..n {
            if fr_weights[i] > 0.0 {
                let share = free * (fr_weights[i] / total_fr);
                sizes[i] = sizes[i].max(share);
            }
        }
    }
    sizes
}

fn layout_grid(
    element: &Element,
    containing: Rect,
    ctx: &LayoutContext,
    positioned_cb: Rect,
    shrink_to_fit: bool,
    warnings: &mut Vec<String>,
) -> Option<LayoutBox> {
    let style = ctx.style_of(element);
    let chrome_h = box_chrome_h(&style);
    let chrome_v = box_chrome_v(&style);
    let (border_box_width, width_explicit) =
        resolve_element_width(element, &style, containing.width, ctx, None, shrink_to_fit);
    let content_width = (border_box_width - chrome_h).max(0.0);
    let x = if style.margin_auto[1] && style.margin_auto[3] && width_explicit {
        containing.x + ((containing.width - border_box_width) / 2.0).max(0.0)
    } else {
        containing.x + style.margin[3]
    };
    let y = containing.y + style.margin[0];
    let content_x = x + style.border_width[3] + style.padding[3];
    let content_y = y + style.border_width[0] + style.padding[0];

    let specified_h = ctx.resolve_len(style.height_spec, containing.height, style.font_size);
    let fixed_content_h = specified_h.map(|h| {
        if style.box_sizing == "border-box" {
            (h - chrome_v).max(0.0)
        } else {
            h.max(0.0)
        }
    });

    let mut col_tracks = parse_grid_tracks(&style.grid_template_columns, style.font_size);
    if col_tracks.is_empty() {
        col_tracks.push(GridTrack::Fr(1.0));
    }
    let mut row_tracks = parse_grid_tracks(&style.grid_template_rows, style.font_size);
    let auto_row_track = if style.grid_auto_rows.trim().is_empty() {
        GridTrack::Auto
    } else {
        parse_single_track(&style.grid_auto_rows, style.font_size)
    };

    let mut grid_items: Vec<&Element> = Vec::new();
    let mut deferred_abs: Vec<&Element> = Vec::new();
    for child in &element.children {
        if let Node::Element(el) = child {
            let cs = ctx.style_of(el);
            if cs.display == "none" {
                continue;
            }
            if is_out_of_flow(&cs) {
                deferred_abs.push(el);
            } else {
                grid_items.push(el);
            }
        }
    }

    let num_cols = col_tracks.len().max(1);
    let mut occupied: Vec<Vec<bool>> = Vec::new();
    let ensure_rows = |occ: &mut Vec<Vec<bool>>, rows: usize, cols: usize| {
        while occ.len() < rows {
            occ.push(vec![false; cols]);
        }
        for row in occ.iter_mut() {
            if row.len() < cols {
                row.resize(cols, false);
            }
        }
    };

    struct GridPlacement<'a> {
        el: &'a Element,
        col: usize,
        col_span: usize,
        row: usize,
        row_span: usize,
    }

    let mut placements: Vec<GridPlacement> = Vec::with_capacity(grid_items.len());
    let mut max_cols = num_cols;
    let mut max_rows = row_tracks.len();

    for &el in &grid_items {
        let cs = ctx.style_of(el);
        let (exp_col, col_span) = parse_grid_line_span(&cs.grid_column);
        let (exp_row, row_span) = parse_grid_line_span(&cs.grid_row);

        let (col, row) = match (exp_col, exp_row) {
            (Some(c), Some(r)) => (c, r),
            (Some(c), None) => {
                let mut r = 0usize;
                loop {
                    ensure_rows(&mut occupied, r + row_span, (c + col_span).max(max_cols));
                    let free =
                        (r..r + row_span).all(|rr| (c..c + col_span).all(|cc| !occupied[rr][cc]));
                    if free {
                        break (c, r);
                    }
                    r += 1;
                }
            }
            (None, Some(r)) => {
                let mut c = 0usize;
                loop {
                    ensure_rows(&mut occupied, r + row_span, (c + col_span).max(max_cols));
                    let free =
                        (r..r + row_span).all(|rr| (c..c + col_span).all(|cc| !occupied[rr][cc]));
                    if free {
                        break (c, r);
                    }
                    c += 1;
                }
            }
            (None, None) => {
                let mut r = 0usize;
                'search: loop {
                    ensure_rows(&mut occupied, r + row_span, max_cols);
                    for c in 0..max_cols {
                        if c + col_span > max_cols {
                            continue;
                        }
                        let free = (r..r + row_span)
                            .all(|rr| (c..c + col_span).all(|cc| !occupied[rr][cc]));
                        if free {
                            break 'search (c, r);
                        }
                    }
                    r += 1;
                }
            }
        };

        max_cols = max_cols.max(col + col_span);
        max_rows = max_rows.max(row + row_span);
        ensure_rows(&mut occupied, max_rows, max_cols);
        for rr in row..row + row_span {
            for cc in col..col + col_span {
                occupied[rr][cc] = true;
            }
        }
        placements.push(GridPlacement {
            el,
            col,
            col_span,
            row,
            row_span,
        });
    }

    while col_tracks.len() < max_cols {
        col_tracks.push(GridTrack::Auto);
    }
    while row_tracks.len() < max_rows {
        row_tracks.push(auto_row_track.clone());
    }

    // Measure intrinsic column widths for `auto` columns
    let mut auto_col_w = vec![0.0f64; max_cols];
    for p in &placements {
        if p.col_span == 1 {
            let iw = estimate_intrinsic_width(p.el, ctx);
            auto_col_w[p.col] = auto_col_w[p.col].max(iw);
        }
    }
    let col_sizes =
        resolve_grid_track_sizes(&col_tracks, content_width, style.column_gap, &auto_col_w);

    let next_pos_cb = if is_positioned(&style) {
        Rect::new(
            x + style.border_width[3],
            y + style.border_width[0],
            (border_box_width - style.border_width[1] - style.border_width[3]).max(0.0),
            specified_h.unwrap_or(containing.height),
        )
    } else {
        positioned_cb
    };

    // Lay out each grid item to determine intrinsic row heights
    let mut laid_items: Vec<(usize, LayoutBox, ComputedStyle)> =
        Vec::with_capacity(placements.len());
    let mut auto_row_h = vec![0.0f64; max_rows];
    for (idx, p) in placements.iter().enumerate() {
        let cell_w: f64 = col_sizes[p.col..p.col + p.col_span].iter().sum::<f64>()
            + style.column_gap * (p.col_span.saturating_sub(1) as f64);
        let cs = ctx.style_of(p.el);
        let cb = Rect::new(
            content_x,
            content_y,
            cell_w,
            fixed_content_h.unwrap_or(containing.height),
        );
        if let Some(b) = layout_element_inner(p.el, cb, ctx, next_pos_cb, false, warnings) {
            let total_h = b.rect.height + cs.margin[0] + cs.margin[2];
            if p.row_span == 1 {
                auto_row_h[p.row] = auto_row_h[p.row].max(total_h);
            } else {
                let share = total_h / p.row_span as f64;
                for rr in p.row..p.row + p.row_span {
                    auto_row_h[rr] = auto_row_h[rr].max(share);
                }
            }
            laid_items.push((idx, b, cs));
        }
    }

    let row_sizes = resolve_grid_track_sizes(
        &row_tracks,
        fixed_content_h.unwrap_or(f64::INFINITY),
        style.row_gap,
        &auto_row_h,
    );

    let mut col_offsets = vec![0.0f64; max_cols];
    let mut cx = 0.0f64;
    for i in 0..max_cols {
        col_offsets[i] = cx;
        cx += col_sizes[i] + style.column_gap;
    }
    let mut row_offsets = vec![0.0f64; max_rows];
    let mut cy = 0.0f64;
    for i in 0..max_rows {
        row_offsets[i] = cy;
        cy += row_sizes[i] + style.row_gap;
    }

    let mut children_out = Vec::with_capacity(laid_items.len());
    for (idx, mut b, cs) in laid_items {
        let p = &placements[idx];
        let area_x = content_x + col_offsets[p.col];
        let area_y = content_y + row_offsets[p.row];
        let area_w: f64 = col_sizes[p.col..p.col + p.col_span].iter().sum::<f64>()
            + style.column_gap * (p.col_span.saturating_sub(1) as f64);
        let area_h: f64 = row_sizes[p.row..p.row + p.row_span].iter().sum::<f64>()
            + style.row_gap * (p.row_span.saturating_sub(1) as f64);

        let j_align = if cs.justify_self != "auto" && !cs.justify_self.is_empty() {
            cs.justify_self.as_str()
        } else {
            style.justify_items.as_str()
        };
        let a_align = if cs.align_self != "auto" && !cs.align_self.is_empty() {
            cs.align_self.as_str()
        } else {
            style.align_items.as_str()
        };

        let avail_w = (area_w - cs.margin[1] - cs.margin[3]).max(0.0);
        let avail_h = (area_h - cs.margin[0] - cs.margin[2]).max(0.0);
        if j_align == "stretch" && cs.width_spec.is_none() {
            b.rect.width = avail_w;
            b.content.width = (avail_w - box_chrome_h(&cs)).max(0.0);
        }
        if a_align == "stretch" && cs.height_spec.is_none() {
            b.rect.height = avail_h;
            b.content.height = (avail_h - box_chrome_v(&cs)).max(0.0);
        }
        let ox = match j_align {
            "center" => ((avail_w - b.rect.width) * 0.5).max(0.0),
            "end" | "flex-end" | "right" => (avail_w - b.rect.width).max(0.0),
            _ => 0.0,
        };
        let oy = match a_align {
            "center" => ((avail_h - b.rect.height) * 0.5).max(0.0),
            "end" | "flex-end" => (avail_h - b.rect.height).max(0.0),
            _ => 0.0,
        };
        let target_x = area_x + cs.margin[3] + ox;
        let target_y = area_y + cs.margin[0] + oy;
        let dx = target_x - b.rect.x;
        let dy = target_y - b.rect.y;
        shift_box(&mut b, dx, dy);
        children_out.push(LayoutChild::Block(b));
    }

    let total_rows_h: f64 =
        row_sizes.iter().sum::<f64>() + style.row_gap * (max_rows.saturating_sub(1) as f64);
    let min_h = ctx.resolve_len(style.min_height, containing.height, style.font_size);
    let max_h = ctx.resolve_len(style.max_height, containing.height, style.font_size);
    let raw_h = if let Some(h) = specified_h {
        if style.box_sizing == "border-box" {
            h
        } else {
            h + chrome_v
        }
    } else {
        total_rows_h + chrome_v
    };
    let border_box_height = clamp_dimension(raw_h, min_h, max_h);

    let mut result = LayoutBox {
        rect: Rect::new(x, y, border_box_width, border_box_height),
        content: Rect::new(
            content_x,
            content_y,
            content_width,
            (border_box_height - chrome_v).max(0.0),
        ),
        style: style.clone(),
        children: children_out,
        picture: None,
    };

    if matches!(style.position.as_str(), "relative" | "sticky") {
        let dx = ctx
            .resolve_len(style.left_spec, containing.width, style.font_size)
            .or_else(|| {
                ctx.resolve_len(style.right_spec, containing.width, style.font_size)
                    .map(|v| -v)
            })
            .unwrap_or(0.0);
        let dy = ctx
            .resolve_len(style.top_spec, containing.height, style.font_size)
            .or_else(|| {
                ctx.resolve_len(style.bottom_spec, containing.height, style.font_size)
                    .map(|v| -v)
            })
            .unwrap_or(0.0);
        shift_box(&mut result, dx, dy);
    }

    let abs_cb = if is_positioned(&style) || element.name == "body" {
        Rect::new(
            result.rect.x + style.border_width[3],
            result.rect.y + style.border_width[0],
            (result.rect.width - style.border_width[1] - style.border_width[3]).max(0.0),
            (result.rect.height - style.border_width[0] - style.border_width[2]).max(0.0),
        )
    } else {
        positioned_cb
    };
    layout_out_of_flow_children(&deferred_abs, abs_cb, ctx, &mut result.children, warnings);
    Some(result)
}

// ===========================================================================
// Table Layout (`<table>`, `display: table`, `colspan`, `rowspan`)
// ===========================================================================

fn collect_table_rows<'a>(
    element: &'a Element,
    captions: &mut Vec<&'a Element>,
    rows: &mut Vec<&'a Element>,
) {
    let mut head_rows = Vec::new();
    let mut body_rows = Vec::new();
    let mut foot_rows = Vec::new();
    for child in &element.children {
        if let Node::Element(el) = child {
            match el.name.as_str() {
                "caption" => captions.push(el),
                "tr" => body_rows.push(el),
                "thead" => {
                    for sub in &el.children {
                        if let Node::Element(tr) = sub {
                            if tr.name == "tr" {
                                head_rows.push(tr);
                            }
                        }
                    }
                }
                "tbody" => {
                    for sub in &el.children {
                        if let Node::Element(tr) = sub {
                            if tr.name == "tr" {
                                body_rows.push(tr);
                            }
                        }
                    }
                }
                "tfoot" => {
                    for sub in &el.children {
                        if let Node::Element(tr) = sub {
                            if tr.name == "tr" {
                                foot_rows.push(tr);
                            }
                        }
                    }
                }
                _ => {}
            }
        }
    }
    rows.extend(head_rows);
    rows.extend(body_rows);
    rows.extend(foot_rows);
}

fn layout_table(
    element: &Element,
    containing: Rect,
    ctx: &LayoutContext,
    positioned_cb: Rect,
    shrink_to_fit: bool,
    warnings: &mut Vec<String>,
) -> Option<LayoutBox> {
    let style = ctx.style_of(element);
    let chrome_h = box_chrome_h(&style);
    let chrome_v = box_chrome_v(&style);
    let spacing = if style.border_collapse == "collapse" {
        0.0
    } else {
        element
            .attribute("cellspacing")
            .and_then(|v| v.trim().parse::<f64>().ok())
            .unwrap_or(style.border_spacing)
            .max(0.0)
    };

    let mut captions = Vec::new();
    let mut row_els = Vec::new();
    collect_table_rows(element, &mut captions, &mut row_els);

    struct CellSlot<'a> {
        el: &'a Element,
        row: usize,
        col: usize,
        rowspan: usize,
        colspan: usize,
    }

    let mut occupied: Vec<Vec<bool>> = Vec::new();
    let mut cells: Vec<CellSlot> = Vec::new();
    let mut num_cols = 0usize;
    let mut num_rows = row_els.len();

    for (r_idx, &tr) in row_els.iter().enumerate() {
        let mut c_idx = 0usize;
        for child in &tr.children {
            let Node::Element(cell) = child else {
                continue;
            };
            if !matches!(cell.name.as_str(), "td" | "th") {
                continue;
            }
            let cs = ctx.style_of(cell);
            if cs.display == "none" {
                continue;
            }
            let colspan = cell
                .attribute("colspan")
                .and_then(|v| v.trim().parse::<usize>().ok())
                .unwrap_or(1)
                .clamp(1, 256);
            let rowspan = cell
                .attribute("rowspan")
                .and_then(|v| v.trim().parse::<usize>().ok())
                .unwrap_or(1)
                .clamp(1, 256);
            while occupied.len() <= r_idx {
                occupied.push(Vec::new());
            }
            while c_idx < occupied[r_idx].len() && occupied[r_idx][c_idx] {
                c_idx += 1;
            }
            let end_r = r_idx + rowspan;
            let end_c = c_idx + colspan;
            num_rows = num_rows.max(end_r);
            num_cols = num_cols.max(end_c);
            while occupied.len() < end_r {
                occupied.push(vec![false; num_cols]);
            }
            for row in occupied.iter_mut() {
                if row.len() < num_cols {
                    row.resize(num_cols, false);
                }
            }
            for rr in r_idx..end_r {
                for cc in c_idx..end_c {
                    occupied[rr][cc] = true;
                }
            }
            cells.push(CellSlot {
                el: cell,
                row: r_idx,
                col: c_idx,
                rowspan,
                colspan,
            });
            c_idx += colspan;
        }
    }

    let (mut border_box_width, width_explicit) =
        resolve_element_width(element, &style, containing.width, ctx, None, shrink_to_fit);
    let mut content_width = (border_box_width - chrome_h).max(0.0);

    // Measure column widths (explicit cell widths + intrinsic content widths)
    let mut col_explicit: Vec<Option<f64>> = vec![None; num_cols];
    let mut col_intrinsic = vec![0.0f64; num_cols];
    for cell in &cells {
        let cs = ctx.style_of(cell.el);
        let exp = ctx
            .resolve_len(cs.width_spec, content_width, cs.font_size)
            .or_else(|| attr_px(cell.el, "width", cs.font_size));
        if cell.colspan == 1 {
            if let Some(w) = exp {
                let bw = if cs.box_sizing == "border-box" {
                    w
                } else {
                    w + box_chrome_h(&cs)
                };
                col_explicit[cell.col] = Some(col_explicit[cell.col].unwrap_or(0.0).max(bw));
                col_intrinsic[cell.col] = col_intrinsic[cell.col].max(bw);
            } else {
                let iw = estimate_intrinsic_width(cell.el, ctx).max(16.0);
                col_intrinsic[cell.col] = col_intrinsic[cell.col].max(iw);
            }
        }
    }

    let spacing_h_total = spacing * (num_cols as f64 + 1.0);
    let mut col_widths = vec![0.0f64; num_cols];
    if num_cols > 0 {
        let target_w = (content_width - spacing_h_total).max(0.0);
        let sum_intrinsic: f64 = col_intrinsic.iter().sum::<f64>().max(1.0);
        if width_explicit || !shrink_to_fit {
            let mut fixed_sum = 0.0f64;
            let mut flex_intrinsic = 0.0f64;
            for c in 0..num_cols {
                if let Some(ew) = col_explicit[c] {
                    col_widths[c] = ew;
                    fixed_sum += ew;
                } else {
                    flex_intrinsic += col_intrinsic[c].max(1.0);
                }
            }
            let rem = (target_w - fixed_sum).max(0.0);
            if flex_intrinsic > 0.0 {
                for c in 0..num_cols {
                    if col_explicit[c].is_none() {
                        col_widths[c] = rem * (col_intrinsic[c].max(1.0) / flex_intrinsic);
                    }
                }
            } else if fixed_sum < target_w && fixed_sum > 0.0 {
                let scale = target_w / fixed_sum;
                for w in &mut col_widths {
                    *w *= scale;
                }
            }
        } else {
            for c in 0..num_cols {
                col_widths[c] = col_explicit[c].unwrap_or(col_intrinsic[c]);
            }
            if sum_intrinsic > target_w && target_w > 0.0 {
                let scale = target_w / sum_intrinsic;
                for w in &mut col_widths {
                    *w *= scale;
                }
            } else {
                content_width = col_widths.iter().sum::<f64>() + spacing_h_total;
                border_box_width = content_width + chrome_h;
            }
        }
    }

    let x = if style.margin_auto[1] && style.margin_auto[3] && width_explicit {
        containing.x + ((containing.width - border_box_width) / 2.0).max(0.0)
    } else {
        containing.x + style.margin[3]
    };
    let y = containing.y + style.margin[0];
    let content_x = x + style.border_width[3] + style.padding[3];
    let content_y = y + style.border_width[0] + style.padding[0];

    let mut children_out = Vec::new();
    let mut cursor_y = 0.0f64;

    // Captions above table grid
    for cap in captions {
        if let Some(cap_box) = layout_element_inner(
            cap,
            Rect::new(
                content_x,
                content_y + cursor_y,
                content_width,
                containing.height,
            ),
            ctx,
            positioned_cb,
            false,
            warnings,
        ) {
            cursor_y += cap_box.rect.height + cap_box.style.margin[0] + cap_box.style.margin[2];
            children_out.push(LayoutChild::Block(cap_box));
        }
    }

    let grid_top = content_y + cursor_y;
    let mut col_x = vec![0.0f64; num_cols];
    let mut acc_x = spacing;
    for c in 0..num_cols {
        col_x[c] = acc_x;
        acc_x += col_widths[c] + spacing;
    }

    // Lay out every cell at its exact column-span width to compute row heights
    let mut row_heights = vec![0.0f64; num_rows];
    let mut laid_cells: Vec<(usize, LayoutBox)> = Vec::with_capacity(cells.len());
    for (idx, cell) in cells.iter().enumerate() {
        let span_w: f64 = col_widths[cell.col..cell.col + cell.colspan]
            .iter()
            .sum::<f64>()
            + spacing * (cell.colspan.saturating_sub(1) as f64);
        let cb = Rect::new(
            content_x + col_x[cell.col],
            grid_top,
            span_w,
            containing.height,
        );
        if let Some(mut cbox) =
            layout_element_inner(cell.el, cb, ctx, positioned_cb, false, warnings)
        {
            cbox.rect.width = span_w;
            cbox.content.width = (span_w - box_chrome_h(&cbox.style)).max(0.0);
            if cell.rowspan == 1 {
                row_heights[cell.row] = row_heights[cell.row].max(cbox.rect.height);
            }
            laid_cells.push((idx, cbox));
        }
    }
    // Distribute rowspan cell heights if a spanning cell is taller than spanned rows
    for (idx, cbox) in &laid_cells {
        let cell = &cells[*idx];
        if cell.rowspan > 1 {
            let current_span_h: f64 = row_heights[cell.row..cell.row + cell.rowspan]
                .iter()
                .sum::<f64>()
                + spacing * (cell.rowspan.saturating_sub(1) as f64);
            if cbox.rect.height > current_span_h {
                let extra = (cbox.rect.height - current_span_h) / cell.rowspan as f64;
                for rr in cell.row..cell.row + cell.rowspan {
                    row_heights[rr] += extra;
                }
            }
        }
    }

    let mut row_y = vec![0.0f64; num_rows];
    let mut acc_y = spacing;
    for r in 0..num_rows {
        row_y[r] = acc_y;
        acc_y += row_heights[r] + spacing;
    }

    // Row backgrounds (<tr> background-color) painted behind cells
    for (r_idx, &tr) in row_els.iter().enumerate() {
        if r_idx >= num_rows {
            break;
        }
        let tr_style = ctx.style_of(tr);
        if tr_style.background_color.a > 0 || tr_style.background_gradient.is_some() {
            let tr_rect = Rect::new(
                content_x + spacing,
                grid_top + row_y[r_idx],
                (content_width - spacing * 2.0).max(0.0),
                row_heights[r_idx],
            );
            children_out.push(LayoutChild::Block(LayoutBox {
                rect: tr_rect,
                content: tr_rect,
                style: tr_style,
                children: Vec::new(),
                picture: None,
            }));
        }
    }

    // Position cells and vertically align content inside each cell's row span
    for (idx, mut cbox) in laid_cells {
        let cell = &cells[idx];
        let target_x = content_x + col_x[cell.col];
        let target_y = grid_top + row_y[cell.row];
        let span_h: f64 = row_heights[cell.row..cell.row + cell.rowspan]
            .iter()
            .sum::<f64>()
            + spacing * (cell.rowspan.saturating_sub(1) as f64);
        let extra_v = (span_h - cbox.rect.height).max(0.0);
        let dx = target_x - cbox.rect.x;
        let dy = target_y - cbox.rect.y;
        shift_box(&mut cbox, dx, dy);

        // Expand cell border-box height to fill row span; align inner children per vertical-align
        cbox.rect.height = span_h;
        cbox.content.height = (span_h - box_chrome_v(&cbox.style)).max(0.0);
        let valign_shift = match cbox.style.vertical_align.as_str() {
            "bottom" => extra_v,
            "top" => 0.0,
            _ => extra_v * 0.5, // CSS default table cell alignment is middle
        };
        if valign_shift > 0.0 {
            for ch in &mut cbox.children {
                match ch {
                    LayoutChild::Block(b) => shift_box(b, 0.0, valign_shift),
                    LayoutChild::Inline(flow) => {
                        for line in &mut flow.lines {
                            line.y += valign_shift;
                        }
                    }
                }
            }
        }
        children_out.push(LayoutChild::Block(cbox));
    }

    let total_table_h = cursor_y + if num_rows > 0 { acc_y } else { 0.0 };
    let specified_h = ctx.resolve_len(style.height_spec, containing.height, style.font_size);
    let min_h = ctx.resolve_len(style.min_height, containing.height, style.font_size);
    let max_h = ctx.resolve_len(style.max_height, containing.height, style.font_size);
    let raw_h = if let Some(h) = specified_h {
        if style.box_sizing == "border-box" {
            h
        } else {
            h + chrome_v
        }
    } else {
        total_table_h + chrome_v
    };
    let border_box_height = clamp_dimension(raw_h, min_h, max_h);

    Some(LayoutBox {
        rect: Rect::new(x, y, border_box_width, border_box_height),
        content: Rect::new(
            content_x,
            content_y,
            content_width,
            (border_box_height - chrome_v).max(0.0),
        ),
        style,
        children: children_out,
        picture: None,
    })
}
