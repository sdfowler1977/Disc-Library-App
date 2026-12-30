//! Full software WebGL 1/2 and WebGPU graphics and compute pipelines.
//! Negative coordinates, sizes, offsets, and counts throw JS `RangeError`.
use super::*;
use crate::web_page::{Picture, Rgba};
use std::collections::BTreeMap;

#[path = "shader.rs"]
mod shader;
use shader::{
    eval_glsl_fragment, eval_glsl_vertex, eval_wgsl_compute, eval_wgsl_fragment, eval_wgsl_vertex,
    find_wgsl_entry, parse_glsl, parse_wgsl, GlslShader, SamplerConfig, ShaderLimits, Texture2d, Val,
    WgslModule, WgslResource, WrapMode,
};

type Color = [u8; 4];

fn require_non_negative_f64(rt: &Runtime, v: f64, label: &str) -> EvalResult<f64> {
    if !v.is_finite() || v < 0.0 {
        return Err(rt.range_error(format!("{label} must be a non-negative finite number")));
    }
    Ok(v)
}

fn require_non_negative_u32(rt: &Runtime, v: f64, label: &str) -> EvalResult<u32> {
    let n = require_non_negative_f64(rt, v, label)?;
    if n > u32::MAX as f64 {
        return Err(rt.range_error(format!("{label} exceeds u32 range")));
    }
    Ok(n.trunc() as u32)
}

/// The shader limits the runtime configuration asks for.
fn shader_limits(rt: &Runtime) -> ShaderLimits {
    ShaderLimits {
        max_steps: rt.limits.max_shader_steps,
        max_parse_depth: rt.limits.max_shader_parse_depth,
    }
}

/// The texture edge length the runtime configuration allows, or `None` when the
/// runtime places no limit on it.
fn texture_dimension_limit(rt: &Runtime) -> Option<usize> {
    rt.limits.max_texture_dimension
}

/// The texture edge length a context advertises, which is the largest the
/// runtime allows and the largest a texture address can hold.
fn advertised_texture_dimension(rt: &Runtime) -> usize {
    texture_dimension_limit(rt).unwrap_or(u32::MAX as usize)
}

fn require_non_negative_usize(rt: &Runtime, v: f64, label: &str) -> EvalResult<usize> {
    let n = require_non_negative_f64(rt, v, label)?;
    if n > (isize::MAX as f64) {
        return Err(rt.range_error(format!("{label} exceeds addressable range")));
    }
    Ok(n.trunc() as usize)
}

fn rgba(c: [f64; 4]) -> EvalResult<Color> {
    if !c.iter().all(|v| v.is_finite()) {
        return Err(err("Invalid color components"));
    }
    Ok(c.map(|v| (v.clamp(0., 1.) * 255.).round() as u8))
}

fn f32_to_rgba(c: [f32; 4]) -> Color {
    c.map(|v| {
        if v.is_finite() {
            (v.clamp(0.0, 1.0) * 255.0).round() as u8
        } else {
            0
        }
    })
}

fn color(o: &V) -> EvalResult<Color> {
    if let V::Array(a) = o {
        return rgba(std::array::from_fn(|i| number(&a.borrow(), i)));
    }
    if let V::TypedArray { .. } = o {
        let vals = extract_f32_slice(o)?;
        return rgba(std::array::from_fn(|i| vals.get(i).copied().unwrap_or(0.0) as f64));
    }
    rgba(["r", "g", "b", "a"].map(|k| to_number(&get(o, k))))
}

fn color_f32(o: &V) -> EvalResult<[f32; 4]> {
    let c = color(o)?;
    Ok(c.map(|v| v as f32 / 255.0))
}

fn canvas(rt: &mut Runtime, id: NodeId) -> EvalResult<&mut Picture> {
    rt.arena
        .nodes
        .get_mut(id.0)
        .and_then(|n| n.canvas.as_mut())
        .and_then(|ctx| ctx.attachment())
        .ok_or_else(|| err("Canvas unavailable"))
}

fn extract_bytes(v: &V) -> EvalResult<Vec<u8>> {
    match v {
        V::ArrayBuffer(buf) => Ok(buf.borrow().clone()),
        V::TypedArray {
            kind,
            buffer,
            byte_offset,
            length,
        } => {
            let bytes = buffer.borrow();
            let end = byte_offset.saturating_add(length.saturating_mul(kind.byte_size()));
            Ok(bytes.get(*byte_offset..end).unwrap_or(&[]).to_vec())
        }
        V::Array(a) => {
            // Default to f32 little-endian when given a plain JS Array of numbers.
            let items = a.borrow();
            let mut out = Vec::with_capacity(items.len() * 4);
            for item in items.iter() {
                out.extend_from_slice(&(to_number(item) as f32).to_le_bytes());
            }
            Ok(out)
        }
        V::Object(o) if o.borrow().tag.as_deref() == Some("DataView") => {
            let b = o.borrow();
            let off = b.get("byteOffset").map(|x| to_number(&x) as usize).unwrap_or(0);
            let len = b.get("byteLength").map(|x| to_number(&x) as usize).unwrap_or(0);
            if let Some(V::ArrayBuffer(buf)) = b.get("buffer") {
                let bytes = buf.borrow();
                return Ok(bytes.get(off..off.saturating_add(len)).unwrap_or(&[]).to_vec());
            }
            Err(err("Invalid DataView buffer"))
        }
        _ => Err(err("Expected ArrayBuffer, TypedArray, or Array")),
    }
}

fn extract_u8_pixels(v: &V) -> EvalResult<Vec<u8>> {
    match v {
        V::ArrayBuffer(buf) => Ok(buf.borrow().clone()),
        V::TypedArray {
            kind,
            buffer,
            byte_offset,
            length,
        } => {
            let bytes = buffer.borrow();
            let end = byte_offset.saturating_add(length.saturating_mul(kind.byte_size()));
            Ok(bytes.get(*byte_offset..end).unwrap_or(&[]).to_vec())
        }
        V::Array(a) => Ok(a
            .borrow()
            .iter()
            .map(|x| to_number(x).clamp(0.0, 255.0).round() as u8)
            .collect()),
        _ => Err(err("Expected pixel data array")),
    }
}

fn extract_f32_slice(v: &V) -> EvalResult<Vec<f32>> {
    match v {
        V::TypedArray {
            kind,
            buffer,
            byte_offset,
            length,
        } => {
            let bytes = buffer.borrow();
            Ok((0..*length)
                .map(|i| kind.read(&bytes, *byte_offset, i).unwrap_or(0.0) as f32)
                .collect())
        }
        V::Array(a) => Ok(a.borrow().iter().map(|x| to_number(x) as f32).collect()),
        _ => Err(err("Expected numeric sequence")),
    }
}

fn sequence(o: V) -> EvalResult<Vec<V>> {
    if let V::Array(a) = o {
        Ok(a.borrow().clone())
    } else {
        Err(err("Expected a sequence"))
    }
}

// ---------------------------------------------------------------------------
// Blending, Depth, and Rasterization Helpers
// ---------------------------------------------------------------------------

#[derive(Clone, Copy)]
struct BlendState {
    enabled: bool,
    src_rgb: u32,
    dst_rgb: u32,
    src_alpha: u32,
    dst_alpha: u32,
    eq_rgb: u32,
    eq_alpha: u32,
    color: [f32; 4],
}

impl Default for BlendState {
    fn default() -> Self {
        Self {
            enabled: false,
            src_rgb: 1,   // ONE
            dst_rgb: 0,   // ZERO
            src_alpha: 1, // ONE
            dst_alpha: 0, // ZERO
            eq_rgb: 32774,   // FUNC_ADD
            eq_alpha: 32774, // FUNC_ADD
            color: [0.0; 4],
        }
    }
}

fn blend_factor_rgb(factor: u32, src: [f32; 4], dst: [f32; 4], c: [f32; 4]) -> [f32; 3] {
    match factor {
        0 => [0.0; 3],                                           // ZERO
        1 => [1.0; 3],                                           // ONE
        768 => [src[0], src[1], src[2]],                         // SRC_COLOR
        769 => [1.0 - src[0], 1.0 - src[1], 1.0 - src[2]],       // ONE_MINUS_SRC_COLOR
        770 => [src[3]; 3],                                      // SRC_ALPHA
        771 => [1.0 - src[3]; 3],                                // ONE_MINUS_SRC_ALPHA
        772 => [dst[3]; 3],                                      // DST_ALPHA
        773 => [1.0 - dst[3]; 3],                                // ONE_MINUS_DST_ALPHA
        774 => [dst[0], dst[1], dst[2]],                         // DST_COLOR
        775 => [1.0 - dst[0], 1.0 - dst[1], 1.0 - dst[2]],       // ONE_MINUS_DST_COLOR
        32769 => [c[0], c[1], c[2]],                             // CONSTANT_COLOR
        32770 => [1.0 - c[0], 1.0 - c[1], 1.0 - c[2]],           // ONE_MINUS_CONSTANT_COLOR
        32771 => [c[3]; 3],                                      // CONSTANT_ALPHA
        32772 => [1.0 - c[3]; 3],                                // ONE_MINUS_CONSTANT_ALPHA
        _ => [1.0; 3],
    }
}

fn blend_factor_alpha(factor: u32, src: [f32; 4], dst: [f32; 4], c: [f32; 4]) -> f32 {
    match factor {
        0 => 0.0,
        1 => 1.0,
        768 | 770 => src[3],
        769 | 771 => 1.0 - src[3],
        772 | 774 => dst[3],
        773 | 775 => 1.0 - dst[3],
        32769 | 32771 => c[3],
        32770 | 32772 => 1.0 - c[3],
        _ => 1.0,
    }
}

fn blend_eq(eq: u32, s: f32, d: f32) -> f32 {
    match eq {
        32778 => (s - d).clamp(0.0, 1.0), // FUNC_SUBTRACT
        32779 => (d - s).clamp(0.0, 1.0), // FUNC_REVERSE_SUBTRACT
        32775 => s.min(d).clamp(0.0, 1.0), // MIN
        32776 => s.max(d).clamp(0.0, 1.0), // MAX
        _ => (s + d).clamp(0.0, 1.0),      // FUNC_ADD
    }
}

fn blend_pixel(blend: &BlendState, src: [f32; 4], dst_px: Rgba, mask: [bool; 4]) -> Rgba {
    let dst = [
        dst_px.r as f32 / 255.0,
        dst_px.g as f32 / 255.0,
        dst_px.b as f32 / 255.0,
        dst_px.a as f32 / 255.0,
    ];
    let final_c = if blend.enabled {
        let sf = blend_factor_rgb(blend.src_rgb, src, dst, blend.color);
        let df = blend_factor_rgb(blend.dst_rgb, src, dst, blend.color);
        let sa = blend_factor_alpha(blend.src_alpha, src, dst, blend.color);
        let da = blend_factor_alpha(blend.dst_alpha, src, dst, blend.color);
        [
            blend_eq(blend.eq_rgb, src[0] * sf[0], dst[0] * df[0]),
            blend_eq(blend.eq_rgb, src[1] * sf[1], dst[1] * df[1]),
            blend_eq(blend.eq_rgb, src[2] * sf[2], dst[2] * df[2]),
            blend_eq(blend.eq_alpha, src[3] * sa, dst[3] * da),
        ]
    } else {
        src
    };
    let bytes = f32_to_rgba(final_c);
    Rgba::new(
        if mask[0] { bytes[0] } else { dst_px.r },
        if mask[1] { bytes[1] } else { dst_px.g },
        if mask[2] { bytes[2] } else { dst_px.b },
        if mask[3] { bytes[3] } else { dst_px.a },
    )
}

fn depth_passes(func: u32, incoming: f32, stored: f32) -> bool {
    match func {
        512 => false,             // NEVER
        513 => incoming < stored, // LESS
        514 => (incoming - stored).abs() <= 1e-6, // EQUAL
        515 => incoming <= stored, // LEQUAL
        516 => incoming > stored, // GREATER
        517 => (incoming - stored).abs() > 1e-6, // NOTEQUAL
        518 => incoming >= stored, // GEQUAL
        519 => true,              // ALWAYS
        _ => incoming < stored,
    }
}

struct TargetSurface<'a> {
    width: u32,
    height: u32,
    pixels: &'a mut [Rgba],
    depth: &'a mut [f32],
}

#[derive(Clone, Copy)]
struct RasterConfig {
    viewport: [f64; 4], // [x, y, w, h] in bottom-up (GL) or top-down (WebGPU)
    y_flip_gl: bool,
    scissor: Option<[i32; 4]>, // [x, y, w, h] in top-down pixel coordinates
    depth_test: bool,
    depth_write: bool,
    depth_func: u32,
    cull_face: Option<u32>, // 1028=FRONT, 1029=BACK, 1032=FRONT_AND_BACK
    front_cw: bool,
    blend: BlendState,
    color_mask: [bool; 4],
}

fn write_fragment(
    target: &mut TargetSurface<'_>,
    px: i32,
    py: i32,
    z: f32,
    color: [f32; 4],
    cfg: &RasterConfig,
) {
    if px < 0 || py < 0 || px >= target.width as i32 || py >= target.height as i32 {
        return;
    }
    if let Some([sx, sy, sw, sh]) = cfg.scissor {
        if px < sx || py < sy || px >= sx + sw || py >= sy + sh {
            return;
        }
    }
    let idx = py as usize * target.width as usize + px as usize;
    if cfg.depth_test {
        if !depth_passes(cfg.depth_func, z, target.depth[idx]) {
            return;
        }
        if cfg.depth_write {
            target.depth[idx] = z;
        }
    }
    target.pixels[idx] = blend_pixel(&cfg.blend, color, target.pixels[idx], cfg.color_mask);
}

#[derive(Clone)]
struct ClipVertex<K: Ord + Clone> {
    clip: [f32; 4],
    varyings: BTreeMap<K, Val>,
    point_size: f32,
}

fn project_vertex(
    clip: [f32; 4],
    target_h: f64,
    viewport: [f64; 4],
    y_flip_gl: bool,
) -> Option<[f64; 4]> {
    let w = clip[3] as f64;
    if !w.is_finite() || w <= 1e-7 {
        return None;
    }
    let inv_w = 1.0 / w;
    let ndc_x = clip[0] as f64 * inv_w;
    let ndc_y = clip[1] as f64 * inv_w;
    let ndc_z = clip[2] as f64 * inv_w;
    if !ndc_x.is_finite() || !ndc_y.is_finite() || !ndc_z.is_finite() {
        return None;
    }
    let [vx, vy, vw, vh] = viewport;
    let sx = vx + (ndc_x + 1.0) * 0.5 * vw;
    let sy = if y_flip_gl {
        target_h - vy - (ndc_y + 1.0) * 0.5 * vh
    } else {
        vy + (1.0 - ndc_y) * 0.5 * vh
    };
    let sz = if y_flip_gl {
        (ndc_z + 1.0) * 0.5
    } else {
        ndc_z
    };
    Some([sx, sy, sz, inv_w])
}

fn rasterize_triangle<K, F>(
    target: &mut TargetSurface<'_>,
    verts: [&ClipVertex<K>; 3],
    cfg: &RasterConfig,
    mut shade: F,
) -> Result<(), String>
where
    K: Ord + Clone,
    F: FnMut([f32; 4], bool, &BTreeMap<K, Val>) -> Result<Option<[f32; 4]>, String>,
{
    let (Some(p0), Some(p1), Some(p2)) = (
        project_vertex(verts[0].clip, target.height as f64, cfg.viewport, cfg.y_flip_gl),
        project_vertex(verts[1].clip, target.height as f64, cfg.viewport, cfg.y_flip_gl),
        project_vertex(verts[2].clip, target.height as f64, cfg.viewport, cfg.y_flip_gl),
    ) else {
        return Ok(());
    };

    // Signed screen-space area (note: screen Y goes downward).
    let edge = |a: [f64; 4], b: [f64; 4], x: f64, y: f64| -> f64 {
        (x - a[0]) * (b[1] - a[1]) - (y - a[1]) * (b[0] - a[0])
    };
    let area = edge(p0, p1, p2[0], p2[1]);
    if area.abs() < 1e-8 {
        return Ok(());
    }
    // In screen coordinates (Y-down), CCW in NDC (Y-up) has area < 0.
    let is_ccw = area < 0.0;
    let front_facing = if cfg.front_cw { !is_ccw } else { is_ccw };
    if let Some(cull) = cfg.cull_face {
        match cull {
            1028 if front_facing => return Ok(()),  // FRONT
            1029 if !front_facing => return Ok(()), // BACK
            1032 => return Ok(()),                  // FRONT_AND_BACK
            _ => {}
        }
    }

    let [vx, vy, vw, vh] = cfg.viewport;
    let vp_min_x = vx.floor().max(0.0) as i32;
    let vp_max_x = (vx + vw).ceil().min(target.width as f64) as i32;
    let (vp_min_y, vp_max_y) = if cfg.y_flip_gl {
        (
            (target.height as f64 - vy - vh).floor().max(0.0) as i32,
            (target.height as f64 - vy).ceil().min(target.height as f64) as i32,
        )
    } else {
        (
            vy.floor().max(0.0) as i32,
            (vy + vh).ceil().min(target.height as f64) as i32,
        )
    };

    let min_x = p0[0].min(p1[0]).min(p2[0]).floor() as i32;
    let max_x = p0[0].max(p1[0]).max(p2[0]).ceil() as i32;
    let min_y = p0[1].min(p1[1]).min(p2[1]).floor() as i32;
    let max_y = p0[1].max(p1[1]).max(p2[1]).ceil() as i32;

    let x0 = min_x.max(vp_min_x);
    let x1 = max_x.min(vp_max_x);
    let y0 = min_y.max(vp_min_y);
    let y1 = max_y.min(vp_max_y);
    if x0 >= x1 || y0 >= y1 {
        return Ok(());
    }

    let inv_area = 1.0 / area;
    let top_left = |a: [f64; 4], b: [f64; 4]| -> bool {
        let dy = b[1] - a[1];
        let dx = b[0] - a[0];
        if area > 0.0 {
            dy < 0.0 || (dy == 0.0 && dx > 0.0)
        } else {
            dy > 0.0 || (dy == 0.0 && dx < 0.0)
        }
    };
    let tl0 = top_left(p1, p2);
    let tl1 = top_left(p2, p0);
    let tl2 = top_left(p0, p1);
    let has_varyings = !verts[0].varyings.is_empty();
    let mut interp = BTreeMap::new();

    for py in y0..y1 {
        let cy = py as f64 + 0.5;
        for px in x0..x1 {
            let cx = px as f64 + 0.5;
            let e0 = edge(p1, p2, cx, cy) * inv_area;
            let e1 = edge(p2, p0, cx, cy) * inv_area;
            let e2 = edge(p0, p1, cx, cy) * inv_area;
            let inside = (e0 > 0.0 || (e0 == 0.0 && tl0))
                && (e1 > 0.0 || (e1 == 0.0 && tl1))
                && (e2 > 0.0 || (e2 == 0.0 && tl2));
            if !inside {
                continue;
            }
            let z = (e0 * p0[2] + e1 * p1[2] + e2 * p2[2]) as f32;
            if !(0.0..=1.0).contains(&z) {
                continue;
            }
            let w_denom = e0 * p0[3] + e1 * p1[3] + e2 * p2[3];
            let (pw0, pw1, pw2) = if w_denom.abs() > 1e-12 {
                (
                    (e0 * p0[3] / w_denom) as f32,
                    (e1 * p1[3] / w_denom) as f32,
                    (e2 * p2[3] / w_denom) as f32,
                )
            } else {
                (e0 as f32, e1 as f32, e2 as f32)
            };
            interp.clear();
            if has_varyings {
                for (k, v0) in &verts[0].varyings {
                    if let (Some(v1), Some(v2)) = (verts[1].varyings.get(k), verts[2].varyings.get(k)) {
                        interp.insert(k.clone(), v0.lerp(v1, v2, pw0, pw1, pw2));
                    }
                }
            }
            let frag_y = if cfg.y_flip_gl {
                target.height as f32 - cy as f32
            } else {
                cy as f32
            };
            let frag_coord = [cx as f32, frag_y, z, w_denom as f32];
            if let Some(col) = shade(frag_coord, front_facing, &interp)? {
                write_fragment(target, px, py, z, col, cfg);
            }
        }
    }
    Ok(())
}

fn rasterize_line<K, F>(
    target: &mut TargetSurface<'_>,
    a: &ClipVertex<K>,
    b: &ClipVertex<K>,
    cfg: &RasterConfig,
    mut shade: F,
) -> Result<(), String>
where
    K: Ord + Clone,
    F: FnMut([f32; 4], bool, &BTreeMap<K, Val>) -> Result<Option<[f32; 4]>, String>,
{
    let (Some(p0), Some(p1)) = (
        project_vertex(a.clip, target.height as f64, cfg.viewport, cfg.y_flip_gl),
        project_vertex(b.clip, target.height as f64, cfg.viewport, cfg.y_flip_gl),
    ) else {
        return Ok(());
    };
    let dx = p1[0] - p0[0];
    let dy = p1[1] - p0[1];
    let steps = dx.abs().max(dy.abs()).ceil().max(1.0) as usize;
    let mut interp = BTreeMap::new();
    for s in 0..=steps {
        let t = s as f64 / steps as f64;
        let x = p0[0] + dx * t;
        let y = p0[1] + dy * t;
        let z = (p0[2] + (p1[2] - p0[2]) * t) as f32;
        if !(0.0..=1.0).contains(&z) {
            continue;
        }
        interp.clear();
        for (k, v0) in &a.varyings {
            if let Some(v1) = b.varyings.get(k) {
                interp.insert(k.clone(), v0.lerp(v1, v1, (1.0 - t) as f32, t as f32, 0.0));
            }
        }
        let px = x.floor() as i32;
        let py = y.floor() as i32;
        let frag_y = if cfg.y_flip_gl {
            target.height as f32 - y as f32
        } else {
            y as f32
        };
        if let Some(col) = shade([x as f32, frag_y, z, 1.0], true, &interp)? {
            write_fragment(target, px, py, z, col, cfg);
        }
    }
    Ok(())
}

fn rasterize_point<K, F>(
    target: &mut TargetSurface<'_>,
    v: &ClipVertex<K>,
    cfg: &RasterConfig,
    mut shade: F,
) -> Result<(), String>
where
    K: Ord + Clone,
    F: FnMut([f32; 4], bool, &BTreeMap<K, Val>) -> Result<Option<[f32; 4]>, String>,
{
    let Some(p) = project_vertex(v.clip, target.height as f64, cfg.viewport, cfg.y_flip_gl) else {
        return Ok(());
    };
    let z = p[2] as f32;
    if !(0.0..=1.0).contains(&z) {
        return Ok(());
    }
    let size = v.point_size.clamp(1.0, 64.0).round() as i32;
    let half = size / 2;
    let cx = p[0].floor() as i32;
    let cy = p[1].floor() as i32;
    for dy in -half..=(size - 1 - half) {
        for dx in -half..=(size - 1 - half) {
            let px = cx + dx;
            let py = cy + dy;
            let frag_y = if cfg.y_flip_gl {
                target.height as f32 - (py as f32 + 0.5)
            } else {
                py as f32 + 0.5
            };
            if let Some(col) = shade([px as f32 + 0.5, frag_y, z, 1.0], true, &v.varyings)? {
                write_fragment(target, px, py, z, col, cfg);
            }
        }
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// WebGL 1 / WebGL 2 Context
// ---------------------------------------------------------------------------

#[derive(Clone)]
struct GlAttribState {
    enabled: bool,
    buffer_id: Option<usize>,
    size: usize,
    ty: u32,
    normalized: bool,
    stride: usize,
    offset: usize,
    divisor: u32,
    constant: [f32; 4],
}

impl Default for GlAttribState {
    fn default() -> Self {
        Self {
            enabled: false,
            buffer_id: None,
            size: 4,
            ty: 5126, // FLOAT
            normalized: false,
            stride: 0,
            offset: 0,
            divisor: 0,
            constant: [0.0, 0.0, 0.0, 1.0],
        }
    }
}

#[derive(Clone, Default)]
struct GlVao {
    attribs: [GlAttribState; 16],
    element_buffer: Option<usize>,
}

struct GlShaderObj {
    kind: u32,
    source: String,
    compiled: Option<GlslShader>,
    log: String,
}

#[derive(Default)]
struct GlProgramObj {
    vertex_id: Option<usize>,
    fragment_id: Option<usize>,
    vertex: Option<GlslShader>,
    fragment: Option<GlslShader>,
    attrib_locations: BTreeMap<String, usize>,
    uniform_values: BTreeMap<String, Val>,
    linked: bool,
    log: String,
}

struct GlFramebuffer {
    color_tex: Option<usize>,
    depth_buf: Vec<f32>,
    width: u32,
    height: u32,
}

struct GlState {
    is_webgl2: bool,
    clear_color: Color,
    clear_depth: f32,
    clear_stencil: i32,
    depth_buffer: Vec<f32>,
    viewport: [f64; 4],
    scissor_box: [i32; 4],
    scissor_test: bool,
    depth_test: bool,
    depth_mask: bool,
    depth_func: u32,
    cull_face_enabled: bool,
    cull_face_mode: u32,
    front_face_cw: bool,
    blend: BlendState,
    color_mask: [bool; 4],
    unpack_flip_y: bool,
    last_error: u32,

    next_id: usize,
    buffers: BTreeMap<usize, Vec<u8>>,
    bound_array_buffer: Option<usize>,
    vaos: BTreeMap<usize, GlVao>,
    bound_vao: usize,
    shaders: BTreeMap<usize, GlShaderObj>,
    programs: BTreeMap<usize, GlProgramObj>,
    current_program: Option<usize>,
    active_texture_unit: usize,
    texture_units: [Option<usize>; 16],
    textures: BTreeMap<usize, Texture2d>,
    framebuffers: BTreeMap<usize, GlFramebuffer>,
    bound_framebuffer: Option<usize>,
    renderbuffers: BTreeMap<usize, (u32, u32)>,
    bound_renderbuffer: Option<usize>,
}

impl GlState {
    fn new(w: u32, h: u32, is_webgl2: bool) -> Self {
        let mut vaos = BTreeMap::new();
        vaos.insert(0, GlVao::default());
        Self {
            is_webgl2,
            clear_color: [0, 0, 0, 0],
            clear_depth: 1.0,
            clear_stencil: 0,
            depth_buffer: vec![1.0; (w as usize) * (h as usize)],
            viewport: [0.0, 0.0, w as f64, h as f64],
            scissor_box: [0, 0, w as i32, h as i32],
            scissor_test: false,
            depth_test: false,
            depth_mask: true,
            depth_func: 513, // LESS
            cull_face_enabled: false,
            cull_face_mode: 1029, // BACK
            front_face_cw: false,
            blend: BlendState::default(),
            color_mask: [true; 4],
            unpack_flip_y: false,
            last_error: 0,
            next_id: 1,
            buffers: BTreeMap::new(),
            bound_array_buffer: None,
            vaos,
            bound_vao: 0,
            shaders: BTreeMap::new(),
            programs: BTreeMap::new(),
            current_program: None,
            active_texture_unit: 0,
            texture_units: [None; 16],
            textures: BTreeMap::new(),
            framebuffers: BTreeMap::new(),
            bound_framebuffer: None,
            renderbuffers: BTreeMap::new(),
            bound_renderbuffer: None,
        }
    }

    fn alloc_id(&mut self) -> usize {
        let id = self.next_id;
        self.next_id += 1;
        id
    }

    fn vao(&self) -> &GlVao {
        self.vaos.get(&self.bound_vao).unwrap()
    }

    fn vao_mut(&mut self) -> &mut GlVao {
        self.vaos.entry(self.bound_vao).or_default()
    }

    fn read_attrib_value(&self, attr: &GlAttribState, vertex_index: usize, instance_index: usize) -> Option<[f32; 4]> {
        if !attr.enabled {
            return Some(attr.constant);
        }
        let buf_id = attr.buffer_id?;
        let bytes = self.buffers.get(&buf_id)?;
        let effective_idx = if attr.divisor > 0 {
            instance_index / (attr.divisor as usize)
        } else {
            vertex_index
        };
        let comp_bytes = match attr.ty {
            5120 | 5121 => 1, // BYTE | UNSIGNED_BYTE
            5122 | 5123 => 2, // SHORT | UNSIGNED_SHORT
            _ => 4,           // FLOAT | INT | UNSIGNED_INT
        };
        let stride = if attr.stride == 0 {
            attr.size * comp_bytes
        } else {
            attr.stride
        };
        let base = attr.offset.checked_add(effective_idx.checked_mul(stride)?)?;
        let mut out = [0.0f32, 0.0, 0.0, 1.0];
        for c in 0..attr.size.min(4) {
            let off = base.checked_add(c * comp_bytes)?;
            let slice = bytes.get(off..off + comp_bytes)?;
            out[c] = match attr.ty {
                5126 => f32::from_le_bytes(slice.try_into().ok()?),
                5121 => {
                    let v = slice[0] as f32;
                    if attr.normalized { v / 255.0 } else { v }
                }
                5120 => {
                    let v = (slice[0] as i8) as f32;
                    if attr.normalized { (v / 127.0).max(-1.0) } else { v }
                }
                5123 => {
                    let v = u16::from_le_bytes(slice.try_into().ok()?) as f32;
                    if attr.normalized { v / 65535.0 } else { v }
                }
                5122 => {
                    let v = i16::from_le_bytes(slice.try_into().ok()?) as f32;
                    if attr.normalized { (v / 32767.0).max(-1.0) } else { v }
                }
                5124 => i32::from_le_bytes(slice.try_into().ok()?) as f32,
                5125 => u32::from_le_bytes(slice.try_into().ok()?) as f32,
                _ => return None,
            };
        }
        Some(out)
    }

    fn raster_config(&self, target_h: u32) -> RasterConfig {
        let scissor = self.scissor_test.then(|| {
            let [sx, sy, sw, sh] = self.scissor_box;
            [sx, target_h as i32 - sy - sh, sw, sh]
        });
        RasterConfig {
            viewport: self.viewport,
            y_flip_gl: true,
            scissor,
            depth_test: self.depth_test,
            depth_write: self.depth_mask,
            depth_func: self.depth_func,
            cull_face: self.cull_face_enabled.then_some(self.cull_face_mode),
            front_cw: self.front_face_cw,
            blend: self.blend,
            color_mask: self.color_mask,
        }
    }

    fn active_textures_map(&self) -> BTreeMap<usize, Texture2d> {
        let mut map = BTreeMap::new();
        for (unit, maybe_tex) in self.texture_units.iter().enumerate() {
            if let Some(tid) = maybe_tex {
                if let Some(tex) = self.textures.get(tid) {
                    map.insert(unit, tex.clone());
                }
            }
        }
        map
    }
}

fn gl_handle(tag: &str, id: usize) -> V {
    let o = tagged_object(tag);
    set(&o, "__id", V::Number(id as f64));
    o
}

fn gl_id(v: &V) -> Option<usize> {
    match get(v, "__id") {
        V::Number(n) if n >= 0.0 => Some(n as usize),
        _ => None,
    }
}

fn gl_draw(
    rt: &mut Runtime,
    canvas_id: NodeId,
    gl: &mut GlState,
    mode: u32,
    indices: &[usize],
    instance_count: usize,
) -> EvalResult {
    let prog_id = gl
        .current_program
        .ok_or_else(|| err("No current GL program"))?;
    let (vs, fs, attrib_locs, uniforms) = {
        let prog = gl
            .programs
            .get(&prog_id)
            .ok_or_else(|| err("Invalid GL program"))?;
        if !prog.linked {
            return Err(err("Unlinked GL program"));
        }
        (
            prog.vertex.clone().ok_or_else(|| err("Missing vertex shader"))?,
            prog.fragment.clone().ok_or_else(|| err("Missing fragment shader"))?,
            prog.attrib_locations.clone(),
            prog.uniform_values.clone(),
        )
    };
    let textures = gl.active_textures_map();

    // Prepare target (either bound FBO color texture or default canvas).
    let fbo_tex_id = gl
        .bound_framebuffer
        .and_then(|fid| gl.framebuffers.get(&fid))
        .and_then(|fb| fb.color_tex);

    let (target_w, target_h, mut target_pixels, mut target_depth) = if let Some(tid) = fbo_tex_id {
        let tex = gl
            .textures
            .get(&tid)
            .ok_or_else(|| err("Framebuffer texture missing"))?;
        let fb_id = gl.bound_framebuffer.unwrap();
        let fb = gl.framebuffers.get_mut(&fb_id).unwrap();
        let count = (tex.width as usize) * (tex.height as usize);
        if fb.depth_buf.len() != count {
            fb.depth_buf.resize(count, 1.0);
        }
        let pixels: Vec<Rgba> = tex
            .pixels
            .iter()
            .map(|p| Rgba::new(p[0], p[1], p[2], p[3]))
            .collect();
        (tex.width, tex.height, pixels, std::mem::take(&mut fb.depth_buf))
    } else {
        let pic = canvas(rt, canvas_id)?;
        let w = pic.width;
        let h = pic.height;
        let count = (w as usize) * (h as usize);
        if gl.depth_buffer.len() != count {
            gl.depth_buffer.resize(count, 1.0);
        }
        (
            w,
            h,
            std::mem::take(&mut pic.pixels),
            std::mem::take(&mut gl.depth_buffer),
        )
    };

    let cfg = gl.raster_config(target_h);
    let draw_result = (|| -> EvalResult<()> {
        let mut surface = TargetSurface {
            width: target_w,
            height: target_h,
            pixels: &mut target_pixels,
            depth: &mut target_depth,
        };

        for inst in 0..instance_count {
            let mut clip_verts = Vec::with_capacity(indices.len());
            for &vi in indices {
                rt.tick_budget()?;
                let mut attr_map = BTreeMap::new();
                for a in &vs.attributes {
                    let loc = attrib_locs.get(&a.name).copied().unwrap_or(0);
                    let raw = gl
                        .vao()
                        .attribs
                        .get(loc)
                        .and_then(|st| gl.read_attrib_value(st, vi, inst))
                        .ok_or_else(|| err("Vertex outside array"))?;
                    let val = match a.ty.as_str() {
                        "float" => Val::Float(raw[0]),
                        "vec2" => Val::Vec2([raw[0], raw[1]]),
                        "vec3" => Val::Vec3([raw[0], raw[1], raw[2]]),
                        _ => Val::Vec4(raw),
                    };
                    attr_map.insert(a.name.clone(), val);
                }
                let (clip, varyings, point_size) = eval_glsl_vertex(
                    &vs,
                    &attr_map,
                    &uniforms,
                    &textures,
                    vi as i32,
                    inst as i32,
                )
                .map_err(err)?;
                clip_verts.push(ClipVertex {
                    clip,
                    varyings,
                    point_size,
                });
            }

            let shade = |frag_coord: [f32; 4], front: bool, varyings: &BTreeMap<String, Val>| {
                eval_glsl_fragment(&fs, varyings, &uniforms, &textures, frag_coord, front, [0.5, 0.5])
            };

            match mode {
                0 => {
                    // POINTS
                    for v in &clip_verts {
                        rt.tick_budget()?;
                        rasterize_point(&mut surface, v, &cfg, shade).map_err(err)?;
                    }
                }
                1 => {
                    // LINES
                    for pair in clip_verts.chunks_exact(2) {
                        rt.tick_budget()?;
                        rasterize_line(&mut surface, &pair[0], &pair[1], &cfg, shade)
                            .map_err(err)?;
                    }
                }
                2 => {
                    // LINE_LOOP
                    for i in 0..clip_verts.len() {
                        if clip_verts.len() < 2 {
                            break;
                        }
                        rt.tick_budget()?;
                        let next = (i + 1) % clip_verts.len();
                        rasterize_line(&mut surface, &clip_verts[i], &clip_verts[next], &cfg, shade)
                            .map_err(err)?;
                    }
                }
                3 => {
                    // LINE_STRIP
                    for pair in clip_verts.windows(2) {
                        rt.tick_budget()?;
                        rasterize_line(&mut surface, &pair[0], &pair[1], &cfg, shade)
                            .map_err(err)?;
                    }
                }
                4 => {
                    // TRIANGLES
                    for tri in clip_verts.chunks_exact(3) {
                        rt.tick_budget()?;
                        rasterize_triangle(&mut surface, [&tri[0], &tri[1], &tri[2]], &cfg, shade)
                            .map_err(err)?;
                    }
                }
                5 => {
                    // TRIANGLE_STRIP
                    for (i, tri) in clip_verts.windows(3).enumerate() {
                        rt.tick_budget()?;
                        let ordered = if i % 2 == 0 {
                            [&tri[0], &tri[1], &tri[2]]
                        } else {
                            [&tri[1], &tri[0], &tri[2]]
                        };
                        rasterize_triangle(&mut surface, ordered, &cfg, shade).map_err(err)?;
                    }
                }
                6 => {
                    // TRIANGLE_FAN
                    if clip_verts.len() >= 3 {
                        for i in 1..clip_verts.len() - 1 {
                            rt.tick_budget()?;
                            rasterize_triangle(
                                &mut surface,
                                [&clip_verts[0], &clip_verts[i], &clip_verts[i + 1]],
                                &cfg,
                                shade,
                            )
                            .map_err(err)?;
                        }
                    }
                }
                _ => return Err(err("Unsupported GL primitive mode")),
            }
        }
        Ok(())
    })();

    // Always restore pixel & depth buffers back to their owners.
    if let Some(tid) = fbo_tex_id {
        if let Some(tex) = gl.textures.get_mut(&tid) {
            tex.pixels = target_pixels
                .into_iter()
                .map(|p| [p.r, p.g, p.b, p.a])
                .collect();
        }
        if let Some(fb) = gl.bound_framebuffer.and_then(|fid| gl.framebuffers.get_mut(&fid)) {
            fb.depth_buf = target_depth;
        }
    } else {
        if let Ok(pic) = canvas(rt, canvas_id) {
            pic.pixels = target_pixels;
        }
        gl.depth_buffer = target_depth;
    }

    draw_result?;
    Ok(V::Undefined)
}

pub(super) fn gl(rt: &mut Runtime, id: NodeId, is_webgl2: bool) -> V {
    let o = object();
    let (w, h) = rt.arena.nodes[id.0].canvas.as_ref().unwrap().dimensions();
    set(&o, "canvas", V::DomNode(id));
    set(&o, "drawingBufferWidth", V::Number(w.into()));
    set(&o, "drawingBufferHeight", V::Number(h.into()));

    for (k, n) in [
        ("NO_ERROR", 0),
        ("INVALID_ENUM", 1280),
        ("INVALID_VALUE", 1281),
        ("INVALID_OPERATION", 1282),
        ("OUT_OF_MEMORY", 1285),
        ("COLOR_BUFFER_BIT", 16384),
        ("DEPTH_BUFFER_BIT", 256),
        ("STENCIL_BUFFER_BIT", 1024),
        ("POINTS", 0),
        ("LINES", 1),
        ("LINE_LOOP", 2),
        ("LINE_STRIP", 3),
        ("TRIANGLES", 4),
        ("TRIANGLE_STRIP", 5),
        ("TRIANGLE_FAN", 6),
        ("ZERO", 0),
        ("ONE", 1),
        ("SRC_COLOR", 768),
        ("ONE_MINUS_SRC_COLOR", 769),
        ("SRC_ALPHA", 770),
        ("ONE_MINUS_SRC_ALPHA", 771),
        ("DST_ALPHA", 772),
        ("ONE_MINUS_DST_ALPHA", 773),
        ("DST_COLOR", 774),
        ("ONE_MINUS_DST_COLOR", 775),
        ("FUNC_ADD", 32774),
        ("FUNC_SUBTRACT", 32778),
        ("FUNC_REVERSE_SUBTRACT", 32779),
        ("MIN", 32775),
        ("MAX", 32776),
        ("BLEND", 3042),
        ("CULL_FACE", 2884),
        ("DEPTH_TEST", 2929),
        ("SCISSOR_TEST", 3089),
        ("STENCIL_TEST", 2960),
        ("FRONT", 1028),
        ("BACK", 1029),
        ("FRONT_AND_BACK", 1032),
        ("CW", 2304),
        ("CCW", 2305),
        ("NEVER", 512),
        ("LESS", 513),
        ("EQUAL", 514),
        ("LEQUAL", 515),
        ("GREATER", 516),
        ("NOTEQUAL", 517),
        ("GEQUAL", 518),
        ("ALWAYS", 519),
        ("ARRAY_BUFFER", 34962),
        ("ELEMENT_ARRAY_BUFFER", 34963),
        ("STATIC_DRAW", 35044),
        ("DYNAMIC_DRAW", 35048),
        ("STREAM_DRAW", 35040),
        ("BYTE", 5120),
        ("UNSIGNED_BYTE", 5121),
        ("SHORT", 5122),
        ("UNSIGNED_SHORT", 5123),
        ("INT", 5124),
        ("UNSIGNED_INT", 5125),
        ("FLOAT", 5126),
        ("VERTEX_SHADER", 35633),
        ("FRAGMENT_SHADER", 35632),
        ("COMPILE_STATUS", 35713),
        ("LINK_STATUS", 35714),
        ("VALIDATE_STATUS", 35715),
        ("ALPHA", 6406),
        ("RGB", 6407),
        ("RGBA", 6408),
        ("LUMINANCE", 6409),
        ("LUMINANCE_ALPHA", 6410),
        ("TEXTURE_2D", 3553),
        ("TEXTURE_MAG_FILTER", 10240),
        ("TEXTURE_MIN_FILTER", 10241),
        ("TEXTURE_WRAP_S", 10242),
        ("TEXTURE_WRAP_T", 10243),
        ("NEAREST", 9728),
        ("LINEAR", 9729),
        ("NEAREST_MIPMAP_NEAREST", 9984),
        ("LINEAR_MIPMAP_NEAREST", 9985),
        ("NEAREST_MIPMAP_LINEAR", 9986),
        ("LINEAR_MIPMAP_LINEAR", 9987),
        ("REPEAT", 10497),
        ("CLAMP_TO_EDGE", 33071),
        ("MIRRORED_REPEAT", 33648),
        ("UNPACK_FLIP_Y_WEBGL", 37440),
        ("FRAMEBUFFER", 36160),
        ("RENDERBUFFER", 36161),
        ("COLOR_ATTACHMENT0", 36064),
        ("DEPTH_ATTACHMENT", 36096),
        ("DEPTH_COMPONENT16", 33189),
        ("FRAMEBUFFER_COMPLETE", 36053),
        ("MAX_TEXTURE_SIZE", 3379),
        ("MAX_VERTEX_ATTRIBS", 34921),
        ("MAX_TEXTURE_IMAGE_UNITS", 34930),
        ("VERSION", 7938),
        ("SHADING_LANGUAGE_VERSION", 35724),
        ("RENDERER", 7937),
        ("VENDOR", 7936),
        ("VIEWPORT", 2978),
    ] {
        set(&o, k, V::Number(n as f64));
    }
    for i in 0..16 {
        set(&o, &format!("TEXTURE{i}"), V::Number((33984 + i) as f64));
    }

    let state = Rc::new(RefCell::new(GlState::new(w, h, is_webgl2)));

    let methods = [
        "clearColor",
        "clearDepth",
        "clearStencil",
        "clear",
        "viewport",
        "scissor",
        "enable",
        "disable",
        "isEnabled",
        "depthFunc",
        "depthMask",
        "cullFace",
        "frontFace",
        "blendFunc",
        "blendFuncSeparate",
        "blendEquation",
        "blendEquationSeparate",
        "blendColor",
        "colorMask",
        "pixelStorei",
        "getError",
        "getParameter",
        "getSupportedExtensions",
        "getExtension",
        "getContextAttributes",
        "flush",
        "finish",
        "createBuffer",
        "deleteBuffer",
        "isBuffer",
        "bindBuffer",
        "bufferData",
        "bufferSubData",
        "createVertexArray",
        "deleteVertexArray",
        "isVertexArray",
        "bindVertexArray",
        "createShader",
        "deleteShader",
        "shaderSource",
        "compileShader",
        "getShaderParameter",
        "getShaderInfoLog",
        "createProgram",
        "deleteProgram",
        "attachShader",
        "detachShader",
        "linkProgram",
        "validateProgram",
        "getProgramParameter",
        "getProgramInfoLog",
        "useProgram",
        "bindAttribLocation",
        "getAttribLocation",
        "enableVertexAttribArray",
        "disableVertexAttribArray",
        "vertexAttribPointer",
        "vertexAttribDivisor",
        "vertexAttrib1f",
        "vertexAttrib2f",
        "vertexAttrib3f",
        "vertexAttrib4f",
        "getUniformLocation",
        "uniform1f",
        "uniform2f",
        "uniform3f",
        "uniform4f",
        "uniform1fv",
        "uniform2fv",
        "uniform3fv",
        "uniform4fv",
        "uniform1i",
        "uniform2i",
        "uniform3i",
        "uniform4i",
        "uniform1iv",
        "uniform2iv",
        "uniform3iv",
        "uniform4iv",
        "uniformMatrix2fv",
        "uniformMatrix3fv",
        "uniformMatrix4fv",
        "createTexture",
        "deleteTexture",
        "activeTexture",
        "bindTexture",
        "texImage2D",
        "texSubImage2D",
        "texParameteri",
        "texParameterf",
        "generateMipmap",
        "createFramebuffer",
        "deleteFramebuffer",
        "bindFramebuffer",
        "framebufferTexture2D",
        "checkFramebufferStatus",
        "createRenderbuffer",
        "deleteRenderbuffer",
        "bindRenderbuffer",
        "renderbufferStorage",
        "framebufferRenderbuffer",
        "drawArrays",
        "drawElements",
        "drawArraysInstanced",
        "drawElementsInstanced",
        "readPixels",
    ];

    for op in methods {
        let state = state.clone();
        method(&o, op, move |rt, _, a| {
            let mut gl = state.borrow_mut();
            let first = arg(a, 0);
            let val = |i| number(a, i);
            match op {
                "clearColor" => gl.clear_color = rgba(std::array::from_fn(val))?,
                "clearDepth" => gl.clear_depth = val(0).clamp(0.0, 1.0) as f32,
                "clearStencil" => gl.clear_stencil = val(0) as i32,
                "clear" => {
                    let mask = val(0) as u32;
                    let fbo_id = gl.bound_framebuffer;
                    let color_mask = gl.color_mask;
                    let cc = gl.clear_color;
                    let cd = gl.clear_depth;
                    let dm = gl.depth_mask;
                    let scissor = gl.scissor_test.then_some(gl.scissor_box);
                    if let Some(fid) = fbo_id {
                        let (tex_id, tw, th) = gl
                            .framebuffers
                            .get(&fid)
                            .and_then(|fb| {
                                fb.color_tex
                                    .and_then(|tid| gl.textures.get(&tid).map(|t| (tid, t.width, t.height)))
                            })
                            .ok_or_else(|| err("Incomplete framebuffer"))?;
                        if mask & 16384 != 0 {
                            if let Some(tex) = gl.textures.get_mut(&tex_id) {
                                for y in 0..th as i32 {
                                    for x in 0..tw as i32 {
                                        if let Some([sx, sy, sw, sh]) = scissor {
                                            let gl_y = th as i32 - 1 - y;
                                            if x < sx || gl_y < sy || x >= sx + sw || gl_y >= sy + sh {
                                                continue;
                                            }
                                        }
                                        let px = &mut tex.pixels[(y as usize) * (tw as usize) + (x as usize)];
                                        for c in 0..4 {
                                            if color_mask[c] {
                                                px[c] = cc[c];
                                            }
                                        }
                                    }
                                }
                            }
                        }
                        if mask & 256 != 0 && dm {
                            if let Some(fb) = gl.framebuffers.get_mut(&fid) {
                                fb.depth_buf.resize((tw as usize) * (th as usize), cd);
                                fb.depth_buf.fill(cd);
                            }
                        }
                    } else {
                        let pic = canvas(rt, id)?;
                        let pw = pic.width as i32;
                        let ph = pic.height as i32;
                        if mask & 16384 != 0 {
                            for y in 0..ph {
                                for x in 0..pw {
                                    if let Some([sx, sy, sw, sh]) = scissor {
                                        let gl_y = ph - 1 - y;
                                        if x < sx || gl_y < sy || x >= sx + sw || gl_y >= sy + sh {
                                            continue;
                                        }
                                    }
                                    let slot = &mut pic.pixels[(y as usize) * (pw as usize) + (x as usize)];
                                    if color_mask[0] { slot.r = cc[0]; }
                                    if color_mask[1] { slot.g = cc[1]; }
                                    if color_mask[2] { slot.b = cc[2]; }
                                    if color_mask[3] { slot.a = cc[3]; }
                                }
                            }
                        }
                        if mask & 256 != 0 && dm {
                            gl.depth_buffer.resize((pw as usize) * (ph as usize), cd);
                            gl.depth_buffer.fill(cd);
                        }
                    }
                }
                "viewport" => {
                    let vp = std::array::from_fn(val);
                    if !vp[0].is_finite() || !vp[1].is_finite() {
                        return Err(rt.range_error("Invalid GL viewport origin".into()));
                    }
                    require_non_negative_f64(rt, vp[2], "GL viewport width")?;
                    require_non_negative_f64(rt, vp[3], "GL viewport height")?;
                    gl.viewport = vp;
                }
                "scissor" => {
                    let sx = val(0);
                    let sy = val(1);
                    if !sx.is_finite() || !sy.is_finite() {
                        return Err(rt.range_error("Invalid GL scissor origin".into()));
                    }
                    let sw = require_non_negative_u32(rt, val(2), "GL scissor width")? as i32;
                    let sh = require_non_negative_u32(rt, val(3), "GL scissor height")? as i32;
                    gl.scissor_box = [sx.trunc() as i32, sy.trunc() as i32, sw, sh];
                }
                "enable" | "disable" => {
                    let on = op == "enable";
                    match val(0) as u32 {
                        3042 => gl.blend.enabled = on,
                        2884 => gl.cull_face_enabled = on,
                        2929 => gl.depth_test = on,
                        3089 => gl.scissor_test = on,
                        _ => {}
                    }
                }
                "isEnabled" => {
                    let on = match val(0) as u32 {
                        3042 => gl.blend.enabled,
                        2884 => gl.cull_face_enabled,
                        2929 => gl.depth_test,
                        3089 => gl.scissor_test,
                        _ => false,
                    };
                    return Ok(V::Bool(on));
                }
                "depthFunc" => gl.depth_func = val(0) as u32,
                "depthMask" => gl.depth_mask = is_truthy(&first),
                "cullFace" => gl.cull_face_mode = val(0) as u32,
                "frontFace" => gl.front_face_cw = val(0) as u32 == 2304,
                "blendFunc" => {
                    gl.blend.src_rgb = val(0) as u32;
                    gl.blend.src_alpha = val(0) as u32;
                    gl.blend.dst_rgb = val(1) as u32;
                    gl.blend.dst_alpha = val(1) as u32;
                }
                "blendFuncSeparate" => {
                    gl.blend.src_rgb = val(0) as u32;
                    gl.blend.dst_rgb = val(1) as u32;
                    gl.blend.src_alpha = val(2) as u32;
                    gl.blend.dst_alpha = val(3) as u32;
                }
                "blendEquation" => {
                    gl.blend.eq_rgb = val(0) as u32;
                    gl.blend.eq_alpha = val(0) as u32;
                }
                "blendEquationSeparate" => {
                    gl.blend.eq_rgb = val(0) as u32;
                    gl.blend.eq_alpha = val(1) as u32;
                }
                "blendColor" => {
                    gl.blend.color = [val(0) as f32, val(1) as f32, val(2) as f32, val(3) as f32];
                }
                "colorMask" => {
                    gl.color_mask = [
                        is_truthy(&arg(a, 0)),
                        is_truthy(&arg(a, 1)),
                        is_truthy(&arg(a, 2)),
                        is_truthy(&arg(a, 3)),
                    ];
                }
                "pixelStorei" => {
                    if val(0) as u32 == 37440 {
                        gl.unpack_flip_y = is_truthy(&arg(a, 1));
                    }
                }
                "getError" => {
                    let e = gl.last_error;
                    gl.last_error = 0;
                    return Ok(V::Number(e as f64));
                }
                "getParameter" => {
                    return Ok(match val(0) as u32 {
                        3379 => V::Number(advertised_texture_dimension(rt) as f64),
                        34921 => V::Number(16.0),
                        34930 => V::Number(16.0),
                        7938 => string(if gl.is_webgl2 { "WebGL 2.0" } else { "WebGL 1.0" }),
                        35724 => string(if gl.is_webgl2 {
                            "WebGL GLSL ES 3.00"
                        } else {
                            "WebGL GLSL ES 1.00"
                        }),
                        7937 => string("Software WebGL"),
                        7936 => string("Disc Library"),
                        2978 => array(gl.viewport.map(V::Number).to_vec()),
                        _ => V::Null,
                    });
                }
                "getSupportedExtensions" => {
                    return Ok(array(vec![
                        string("ANGLE_instanced_arrays"),
                        string("OES_vertex_array_object"),
                        string("OES_element_index_uint"),
                    ]));
                }
                "getExtension" => {
                    let name = rt.to_string_val(&first);
                    if matches!(
                        name.as_str(),
                        "ANGLE_instanced_arrays" | "OES_vertex_array_object" | "OES_element_index_uint"
                    ) {
                        return Ok(object());
                    }
                    return Ok(V::Null);
                }
                "getContextAttributes" => {
                    let attrs = object();
                    set(&attrs, "alpha", V::Bool(true));
                    set(&attrs, "depth", V::Bool(true));
                    set(&attrs, "stencil", V::Bool(true));
                    set(&attrs, "antialias", V::Bool(false));
                    set(&attrs, "premultipliedAlpha", V::Bool(false));
                    return Ok(attrs);
                }
                "flush" | "finish" => {}
                "createBuffer" => {
                    let bid = gl.alloc_id();
                    gl.buffers.insert(bid, Vec::new());
                    return Ok(gl_handle("WebGLBuffer", bid));
                }
                "deleteBuffer" => {
                    if let Some(bid) = gl_id(&first) {
                        gl.buffers.remove(&bid);
                    }
                }
                "isBuffer" => {
                    return Ok(V::Bool(
                        gl_id(&first).is_some_and(|bid| gl.buffers.contains_key(&bid)),
                    ));
                }
                "bindBuffer" => {
                    let target = val(0) as u32;
                    let bid = if matches!(arg(a, 1), V::Null | V::Undefined) {
                        None
                    } else {
                        gl_id(&arg(a, 1))
                    };
                    match target {
                        34962 => gl.bound_array_buffer = bid,
                        34963 => gl.vao_mut().element_buffer = bid,
                        _ => return Err(err("Expected ARRAY_BUFFER or ELEMENT_ARRAY_BUFFER")),
                    }
                }
                "bufferData" => {
                    let target = val(0) as u32;
                    let bid = match target {
                        34962 => gl.bound_array_buffer,
                        34963 => gl.vao().element_buffer,
                        _ => return Err(err("Invalid buffer target")),
                    }
                    .ok_or_else(|| err("No bound buffer"))?;
                    let data = match arg(a, 1) {
                        V::Number(n) => {
                            let len = require_non_negative_usize(rt, n, "bufferData byte size")?;
                            rt.check_available_memory(len, "WebGL buffer")?;
                            vec![0u8; len]
                        }
                        other => extract_bytes(&other)?,
                    };
                    gl.buffers.insert(bid, data);
                }
                "bufferSubData" => {
                    let target = val(0) as u32;
                    let offset = require_non_negative_usize(rt, val(1), "bufferSubData offset")?;
                    let data = extract_bytes(&arg(a, 2))?;
                    let bid = match target {
                        34962 => gl.bound_array_buffer,
                        34963 => gl.vao().element_buffer,
                        _ => return Err(err("Invalid buffer target")),
                    }
                    .ok_or_else(|| err("No bound buffer"))?;
                    let buf = gl.buffers.get_mut(&bid).ok_or_else(|| err("Missing buffer"))?;
                    let end = offset
                        .checked_add(data.len())
                        .ok_or_else(|| rt.range_error("bufferSubData overflow".into()))?;
                    if end > buf.len() {
                        return Err(rt.range_error("bufferSubData exceeds buffer size".into()));
                    }
                    buf[offset..end].copy_from_slice(&data);
                }
                "createVertexArray" => {
                    let vid = gl.alloc_id();
                    gl.vaos.insert(vid, GlVao::default());
                    return Ok(gl_handle("WebGLVertexArrayObject", vid));
                }
                "deleteVertexArray" => {
                    if let Some(vid) = gl_id(&first) {
                        if vid != 0 {
                            gl.vaos.remove(&vid);
                            if gl.bound_vao == vid {
                                gl.bound_vao = 0;
                            }
                        }
                    }
                }
                "isVertexArray" => {
                    return Ok(V::Bool(
                        gl_id(&first).is_some_and(|vid| gl.vaos.contains_key(&vid)),
                    ));
                }
                "bindVertexArray" => {
                    gl.bound_vao = if matches!(first, V::Null | V::Undefined) {
                        0
                    } else {
                        gl_id(&first).unwrap_or(0)
                    };
                }
                "createShader" => {
                    let kind = val(0) as u32;
                    let sid = gl.alloc_id();
                    gl.shaders.insert(
                        sid,
                        GlShaderObj {
                            kind,
                            source: String::new(),
                            compiled: None,
                            log: String::new(),
                        },
                    );
                    return Ok(gl_handle("WebGLShader", sid));
                }
                "deleteShader" => {
                    if let Some(sid) = gl_id(&first) {
                        gl.shaders.remove(&sid);
                    }
                }
                "shaderSource" => {
                    if let Some(sh) = gl_id(&first).and_then(|sid| gl.shaders.get_mut(&sid)) {
                        sh.source = rt.to_string_val(&arg(a, 1));
                        sh.compiled = None;
                        sh.log.clear();
                    }
                }
                "compileShader" => {
                    let sid = gl_id(&first).ok_or_else(|| err("Invalid shader handle"))?;
                    let sh = gl.shaders.get_mut(&sid).ok_or_else(|| err("Unknown shader"))?;
                    let is_vertex = match sh.kind {
                        35633 => true,
                        35632 => false,
                        _ => {
                            sh.compiled = None;
                            sh.log = "Unknown shader type".into();
                            return Ok(V::Undefined);
                        }
                    };
                    match parse_glsl(&sh.source, is_vertex, shader_limits(rt)) {
                        Ok(parsed) => {
                            sh.compiled = Some(parsed);
                            sh.log.clear();
                        }
                        Err(msg) => {
                            sh.compiled = None;
                            sh.log = msg.clone();
                            rt.warnings.push(format!("GL shader compile error: {msg}"));
                        }
                    }
                }
                "getShaderParameter" => {
                    let ok = gl_id(&first)
                        .and_then(|sid| gl.shaders.get(&sid))
                        .is_some_and(|sh| sh.compiled.is_some());
                    return Ok(V::Bool(ok));
                }
                "getShaderInfoLog" => {
                    let log = gl_id(&first)
                        .and_then(|sid| gl.shaders.get(&sid))
                        .map(|sh| sh.log.clone())
                        .unwrap_or_default();
                    return Ok(string(log));
                }
                "createProgram" => {
                    let pid = gl.alloc_id();
                    gl.programs.insert(pid, GlProgramObj::default());
                    return Ok(gl_handle("WebGLProgram", pid));
                }
                "deleteProgram" => {
                    if let Some(pid) = gl_id(&first) {
                        gl.programs.remove(&pid);
                    }
                }
                "attachShader" => {
                    let pid = gl_id(&first).ok_or_else(|| err("Invalid program"))?;
                    let sid = gl_id(&arg(a, 1)).ok_or_else(|| err("Invalid shader"))?;
                    let kind = gl.shaders.get(&sid).map(|s| s.kind).unwrap_or(0);
                    if let Some(p) = gl.programs.get_mut(&pid) {
                        if kind == 35633 {
                            p.vertex_id = Some(sid);
                        } else if kind == 35632 {
                            p.fragment_id = Some(sid);
                        }
                    }
                }
                "detachShader" => {
                    if let (Some(pid), Some(sid)) = (gl_id(&first), gl_id(&arg(a, 1))) {
                        if let Some(p) = gl.programs.get_mut(&pid) {
                            if p.vertex_id == Some(sid) {
                                p.vertex_id = None;
                            }
                            if p.fragment_id == Some(sid) {
                                p.fragment_id = None;
                            }
                        }
                    }
                }
                "bindAttribLocation" => {
                    if let Some(pid) = gl_id(&first) {
                        let idx = require_non_negative_usize(rt, val(1), "attrib location")?;
                        let name = rt.to_string_val(&arg(a, 2));
                        if let Some(p) = gl.programs.get_mut(&pid) {
                            p.attrib_locations.insert(name, idx);
                        }
                    }
                }
                "linkProgram" => {
                    let pid = gl_id(&first).ok_or_else(|| err("Invalid program"))?;
                    let (vid, fid) = gl
                        .programs
                        .get(&pid)
                        .map(|p| (p.vertex_id, p.fragment_id))
                        .unwrap_or((None, None));
                    let vs = vid.and_then(|s| gl.shaders.get(&s)).and_then(|s| s.compiled.clone());
                    let fs = fid.and_then(|s| gl.shaders.get(&s)).and_then(|s| s.compiled.clone());
                    if let Some(p) = gl.programs.get_mut(&pid) {
                        if let (Some(vs), Some(fs)) = (vs, fs) {
                            // Assign automatic attribute locations for unbound attributes.
                            let mut used = [false; 16];
                            for a in &vs.attributes {
                                if let Some(loc) = a.location {
                                    if (loc as usize) < 16 {
                                        p.attrib_locations.entry(a.name.clone()).or_insert(loc as usize);
                                    }
                                }
                            }
                            for &loc in p.attrib_locations.values() {
                                if loc < 16 {
                                    used[loc] = true;
                                }
                            }
                            for a in &vs.attributes {
                                if !p.attrib_locations.contains_key(&a.name) {
                                    if let Some(slot) = used.iter().position(|&u| !u) {
                                        used[slot] = true;
                                        p.attrib_locations.insert(a.name.clone(), slot);
                                    }
                                }
                            }
                            p.vertex = Some(vs);
                            p.fragment = Some(fs);
                            p.linked = true;
                            p.log.clear();
                        } else {
                            p.linked = false;
                            p.log = "Cannot link program without compiled vertex and fragment shaders".into();
                        }
                    }
                }
                "validateProgram" => {}
                "getProgramParameter" => {
                    let ok = gl_id(&first)
                        .and_then(|pid| gl.programs.get(&pid))
                        .is_some_and(|p| p.linked);
                    return Ok(V::Bool(ok));
                }
                "getProgramInfoLog" => {
                    let log = gl_id(&first)
                        .and_then(|pid| gl.programs.get(&pid))
                        .map(|p| p.log.clone())
                        .unwrap_or_default();
                    return Ok(string(log));
                }
                "useProgram" => {
                    if matches!(first, V::Null | V::Undefined) {
                        gl.current_program = None;
                    } else {
                        let pid = gl_id(&first).ok_or_else(|| err("Invalid GL program"))?;
                        if !gl.programs.get(&pid).is_some_and(|p| p.linked) {
                            return Err(err("Unlinked GL program"));
                        }
                        gl.current_program = Some(pid);
                    }
                }
                "getAttribLocation" => {
                    let name = rt.to_string_val(&arg(a, 1));
                    let loc = gl_id(&first)
                        .and_then(|pid| gl.programs.get(&pid))
                        .filter(|p| p.linked)
                        .and_then(|p| p.attrib_locations.get(&name).copied())
                        .map(|i| i as f64)
                        .unwrap_or(-1.0);
                    return Ok(V::Number(loc));
                }
                "enableVertexAttribArray" | "disableVertexAttribArray" => {
                    let idx = require_non_negative_usize(rt, val(0), "vertex attribute index")?;
                    if idx < 16 {
                        gl.vao_mut().attribs[idx].enabled = op == "enableVertexAttribArray";
                    }
                }
                "vertexAttribDivisor" => {
                    let idx = require_non_negative_usize(rt, val(0), "vertex attribute index")?;
                    let div = require_non_negative_u32(rt, val(1), "vertex attribute divisor")?;
                    if idx < 16 {
                        gl.vao_mut().attribs[idx].divisor = div;
                    }
                }
                "vertexAttribPointer" => {
                    let idx = require_non_negative_usize(rt, val(0), "vertex attribute index")?;
                    let size = require_non_negative_usize(rt, val(1), "vertex attribute size")?;
                    let ty = val(2) as u32;
                    let normalized = is_truthy(&arg(a, 3));
                    let stride = require_non_negative_usize(rt, val(4), "vertex attribute stride")?;
                    let offset = require_non_negative_usize(rt, val(5), "vertex attribute offset")?;
                    if idx >= 16 || !(1..=4).contains(&size) {
                        return Err(rt.range_error("Invalid vertex attribute index or size".into()));
                    }
                    let buf_id = gl
                        .bound_array_buffer
                        .ok_or_else(|| err("No bound ARRAY_BUFFER"))?;
                    let slot = &mut gl.vao_mut().attribs[idx];
                    slot.buffer_id = Some(buf_id);
                    slot.size = size;
                    slot.ty = ty;
                    slot.normalized = normalized;
                    slot.stride = stride;
                    slot.offset = offset;
                }
                "vertexAttrib1f" | "vertexAttrib2f" | "vertexAttrib3f" | "vertexAttrib4f" => {
                    let idx = require_non_negative_usize(rt, val(0), "vertex attribute index")?;
                    if idx < 16 {
                        let c = &mut gl.vao_mut().attribs[idx].constant;
                        c[0] = val(1) as f32;
                        c[1] = if op != "vertexAttrib1f" { val(2) as f32 } else { 0.0 };
                        c[2] = if matches!(op, "vertexAttrib3f" | "vertexAttrib4f") {
                            val(3) as f32
                        } else {
                            0.0
                        };
                        c[3] = if op == "vertexAttrib4f" { val(4) as f32 } else { 1.0 };
                    }
                }
                "getUniformLocation" => {
                    let pid = gl_id(&first).ok_or_else(|| err("Invalid program"))?;
                    let name = rt.to_string_val(&arg(a, 1));
                    let found = gl.programs.get(&pid).is_some_and(|p| {
                        p.linked
                            && (p.vertex.as_ref().is_some_and(|s| s.uniforms.iter().any(|u| u.name == name))
                                || p.fragment.as_ref().is_some_and(|s| s.uniforms.iter().any(|u| u.name == name)))
                    });
                    if !found {
                        return Ok(V::Null);
                    }
                    let loc = tagged_object("WebGLUniformLocation");
                    set(&loc, "__prog", V::Number(pid as f64));
                    set(&loc, "__name", string(name));
                    return Ok(loc);
                }
                "uniform1f" | "uniform2f" | "uniform3f" | "uniform4f" | "uniform1i" | "uniform2i"
                | "uniform3i" | "uniform4i" | "uniform1fv" | "uniform2fv" | "uniform3fv"
                | "uniform4fv" | "uniform1iv" | "uniform2iv" | "uniform3iv" | "uniform4iv"
                | "uniformMatrix2fv" | "uniformMatrix3fv" | "uniformMatrix4fv" => {
                    if matches!(first, V::Null | V::Undefined) {
                        return Ok(V::Undefined);
                    }
                    let name = rt.to_string_val(&get(&first, "__name"));
                    let pid = gl.current_program.ok_or_else(|| err("No active GL program"))?;
                    let is_sampler = gl.programs.get(&pid).is_some_and(|p| {
                        p.fragment
                            .as_ref()
                            .into_iter()
                            .chain(p.vertex.as_ref())
                            .any(|s| s.uniforms.iter().any(|u| u.name == name && u.ty == "sampler2D"))
                    });
                    let uval = match op {
                        "uniform1f" => Val::Float(val(1) as f32),
                        "uniform2f" => Val::Vec2([val(1) as f32, val(2) as f32]),
                        "uniform3f" => Val::Vec3([val(1) as f32, val(2) as f32, val(3) as f32]),
                        "uniform4f" => {
                            Val::Vec4([val(1) as f32, val(2) as f32, val(3) as f32, val(4) as f32])
                        }
                        "uniform1i" => {
                            let i = val(1) as i32;
                            if is_sampler {
                                Val::Sampler(i.max(0) as usize)
                            } else {
                                Val::Int(i)
                            }
                        }
                        "uniform2i" => Val::IVec2([val(1) as i32, val(2) as i32]),
                        "uniform3i" => Val::IVec3([val(1) as i32, val(2) as i32, val(3) as i32]),
                        "uniform4i" => {
                            Val::IVec4([val(1) as i32, val(2) as i32, val(3) as i32, val(4) as i32])
                        }
                        "uniform1fv" => {
                            let s = extract_f32_slice(&arg(a, 1))?;
                            Val::Float(*s.first().unwrap_or(&0.0))
                        }
                        "uniform2fv" => {
                            let s = extract_f32_slice(&arg(a, 1))?;
                            Val::Vec2([s.first().copied().unwrap_or(0.0), s.get(1).copied().unwrap_or(0.0)])
                        }
                        "uniform3fv" => {
                            let s = extract_f32_slice(&arg(a, 1))?;
                            Val::Vec3([
                                s.first().copied().unwrap_or(0.0),
                                s.get(1).copied().unwrap_or(0.0),
                                s.get(2).copied().unwrap_or(0.0),
                            ])
                        }
                        "uniform4fv" => {
                            let s = extract_f32_slice(&arg(a, 1))?;
                            Val::Vec4(std::array::from_fn(|i| s.get(i).copied().unwrap_or(0.0)))
                        }
                        "uniform1iv" => {
                            let s = extract_f32_slice(&arg(a, 1))?;
                            let i = s.first().copied().unwrap_or(0.0) as i32;
                            if is_sampler {
                                Val::Sampler(i.max(0) as usize)
                            } else {
                                Val::Int(i)
                            }
                        }
                        "uniform2iv" => {
                            let s = extract_f32_slice(&arg(a, 1))?;
                            Val::IVec2([
                                s.first().copied().unwrap_or(0.0) as i32,
                                s.get(1).copied().unwrap_or(0.0) as i32,
                            ])
                        }
                        "uniform3iv" => {
                            let s = extract_f32_slice(&arg(a, 1))?;
                            Val::IVec3(std::array::from_fn(|i| s.get(i).copied().unwrap_or(0.0) as i32))
                        }
                        "uniform4iv" => {
                            let s = extract_f32_slice(&arg(a, 1))?;
                            Val::IVec4(std::array::from_fn(|i| s.get(i).copied().unwrap_or(0.0) as i32))
                        }
                        "uniformMatrix2fv" => {
                            let transpose = is_truthy(&arg(a, 1));
                            let s = extract_f32_slice(&arg(a, 2))?;
                            let mut m = [0.0f32; 4];
                            for i in 0..4.min(s.len()) {
                                m[i] = s[i];
                            }
                            if transpose {
                                m.swap(1, 2);
                            }
                            Val::Mat2(m)
                        }
                        "uniformMatrix3fv" => {
                            let transpose = is_truthy(&arg(a, 1));
                            let s = extract_f32_slice(&arg(a, 2))?;
                            let mut m = [0.0f32; 9];
                            for i in 0..9.min(s.len()) {
                                m[i] = s[i];
                            }
                            if transpose {
                                let copy = m;
                                for r in 0..3 {
                                    for c in 0..3 {
                                        m[c * 3 + r] = copy[r * 3 + c];
                                    }
                                }
                            }
                            Val::Mat3(m)
                        }
                        "uniformMatrix4fv" => {
                            let transpose = is_truthy(&arg(a, 1));
                            let s = extract_f32_slice(&arg(a, 2))?;
                            let mut m = [0.0f32; 16];
                            for i in 0..16.min(s.len()) {
                                m[i] = s[i];
                            }
                            if transpose {
                                let copy = m;
                                for r in 0..4 {
                                    for c in 0..4 {
                                        m[c * 4 + r] = copy[r * 4 + c];
                                    }
                                }
                            }
                            Val::Mat4(m)
                        }
                        _ => unreachable!(),
                    };
                    if let Some(p) = gl.programs.get_mut(&pid) {
                        p.uniform_values.insert(name, uval);
                    }
                }
                "createTexture" => {
                    let tid = gl.alloc_id();
                    gl.textures.insert(tid, Texture2d::default());
                    return Ok(gl_handle("WebGLTexture", tid));
                }
                "deleteTexture" => {
                    if let Some(tid) = gl_id(&first) {
                        gl.textures.remove(&tid);
                    }
                }
                "activeTexture" => {
                    let u = val(0) as u32;
                    if (33984..34000).contains(&u) {
                        gl.active_texture_unit = (u - 33984) as usize;
                    }
                }
                "bindTexture" => {
                    let unit = gl.active_texture_unit;
                    gl.texture_units[unit] = if matches!(arg(a, 1), V::Null | V::Undefined) {
                        None
                    } else {
                        gl_id(&arg(a, 1))
                    };
                }
                "texParameteri" | "texParameterf" => {
                    let pname = val(1) as u32;
                    let param = val(2) as u32;
                    if let Some(tid) = gl.texture_units[gl.active_texture_unit] {
                        if let Some(tex) = gl.textures.get_mut(&tid) {
                            let wrap = |p: u32| match p {
                                33071 => WrapMode::ClampToEdge,
                                33648 => WrapMode::MirroredRepeat,
                                _ => WrapMode::Repeat,
                            };
                            match pname {
                                10240 => tex.mag_linear = param == 9729,
                                10241 => tex.min_linear = matches!(param, 9729 | 9985 | 9987),
                                10242 => tex.wrap_s = wrap(param),
                                10243 => tex.wrap_t = wrap(param),
                                _ => {}
                            }
                        }
                    }
                }
                "generateMipmap" => {}
                "texImage2D" => {
                    let tid = gl.texture_units[gl.active_texture_unit]
                        .ok_or_else(|| err("No bound texture"))?;
                    // 9-arg form: (target, level, internalformat, width, height, border, format, type, pixels)
                    let tw = require_non_negative_u32(rt, val(3), "texImage2D width")?;
                    let th = require_non_negative_u32(rt, val(4), "texImage2D height")?;
                    if let Some(max) = texture_dimension_limit(rt) {
                        if tw as usize > max || th as usize > max {
                            return Err(rt.range_error(format!(
                                "Texture dimension exceeds the configured maximum of {max}"
                            )));
                        }
                    }
                    let format = val(6) as u32;
                    let count = (tw as usize)
                        .checked_mul(th as usize)
                        .ok_or_else(|| rt.range_error("Texture dimensions overflow".into()))?;
                    rt.check_available_memory(count.saturating_mul(4), "WebGL texture")?;
                    let mut pixels = vec![[0u8, 0, 0, 255]; count];
                    let src = arg(a, 8);
                    if !matches!(src, V::Null | V::Undefined) {
                        let raw = extract_u8_pixels(&src)?;
                        let bpp = match format {
                            6407 => 3, // RGB
                            6406 | 6409 => 1,
                            6410 => 2,
                            _ => 4, // RGBA
                        };
                        let flip = gl.unpack_flip_y;
                        for y in 0..th as usize {
                            let dst_y = if flip { th as usize - 1 - y } else { y };
                            for x in 0..tw as usize {
                                let off = (y * tw as usize + x) * bpp;
                                let p = match bpp {
                                    4 => [
                                        raw.get(off).copied().unwrap_or(0),
                                        raw.get(off + 1).copied().unwrap_or(0),
                                        raw.get(off + 2).copied().unwrap_or(0),
                                        raw.get(off + 3).copied().unwrap_or(255),
                                    ],
                                    3 => [
                                        raw.get(off).copied().unwrap_or(0),
                                        raw.get(off + 1).copied().unwrap_or(0),
                                        raw.get(off + 2).copied().unwrap_or(0),
                                        255,
                                    ],
                                    2 => {
                                        let l = raw.get(off).copied().unwrap_or(0);
                                        [l, l, l, raw.get(off + 1).copied().unwrap_or(255)]
                                    }
                                    _ => {
                                        let v = raw.get(off).copied().unwrap_or(0);
                                        if format == 6406 {
                                            [0, 0, 0, v]
                                        } else {
                                            [v, v, v, 255]
                                        }
                                    }
                                };
                                pixels[dst_y * tw as usize + x] = p;
                            }
                        }
                    }
                    if let Some(tex) = gl.textures.get_mut(&tid) {
                        tex.width = tw;
                        tex.height = th;
                        tex.pixels = pixels;
                    }
                }
                "texSubImage2D" => {
                    let tid = gl.texture_units[gl.active_texture_unit]
                        .ok_or_else(|| err("No bound texture"))?;
                    let xoff = require_non_negative_u32(rt, val(2), "texSubImage2D xoffset")?;
                    let yoff = require_non_negative_u32(rt, val(3), "texSubImage2D yoffset")?;
                    let rw = require_non_negative_u32(rt, val(4), "texSubImage2D width")?;
                    let rh = require_non_negative_u32(rt, val(5), "texSubImage2D height")?;
                    let raw = extract_u8_pixels(&arg(a, 8))?;
                    let tex = gl.textures.get_mut(&tid).ok_or_else(|| err("Missing texture"))?;
                    if xoff + rw > tex.width || yoff + rh > tex.height {
                        return Err(rt.range_error("texSubImage2D rectangle out of bounds".into()));
                    }
                    for y in 0..rh {
                        for x in 0..rw {
                            let soff = ((y * rw + x) * 4) as usize;
                            let doff = ((yoff + y) * tex.width + (xoff + x)) as usize;
                            tex.pixels[doff] = [
                                raw.get(soff).copied().unwrap_or(0),
                                raw.get(soff + 1).copied().unwrap_or(0),
                                raw.get(soff + 2).copied().unwrap_or(0),
                                raw.get(soff + 3).copied().unwrap_or(255),
                            ];
                        }
                    }
                }
                "createFramebuffer" => {
                    let fid = gl.alloc_id();
                    gl.framebuffers.insert(
                        fid,
                        GlFramebuffer {
                            color_tex: None,
                            depth_buf: Vec::new(),
                            width: 0,
                            height: 0,
                        },
                    );
                    return Ok(gl_handle("WebGLFramebuffer", fid));
                }
                "deleteFramebuffer" => {
                    if let Some(fid) = gl_id(&first) {
                        gl.framebuffers.remove(&fid);
                        if gl.bound_framebuffer == Some(fid) {
                            gl.bound_framebuffer = None;
                        }
                    }
                }
                "bindFramebuffer" => {
                    gl.bound_framebuffer = if matches!(arg(a, 1), V::Null | V::Undefined) {
                        None
                    } else {
                        gl_id(&arg(a, 1))
                    };
                }
                "framebufferTexture2D" => {
                    let attachment = val(1) as u32;
                    let tid = gl_id(&arg(a, 3));
                    if attachment == 36064 {
                        if let Some(fid) = gl.bound_framebuffer {
                            let dims = tid
                                .and_then(|t| gl.textures.get(&t))
                                .map(|t| (t.width, t.height))
                                .unwrap_or((0, 0));
                            if let Some(fb) = gl.framebuffers.get_mut(&fid) {
                                fb.color_tex = tid;
                                fb.width = dims.0;
                                fb.height = dims.1;
                            }
                        }
                    }
                }
                "checkFramebufferStatus" => return Ok(V::Number(36053.0)),
                "createRenderbuffer" => {
                    let rid = gl.alloc_id();
                    gl.renderbuffers.insert(rid, (0, 0));
                    return Ok(gl_handle("WebGLRenderbuffer", rid));
                }
                "deleteRenderbuffer" => {
                    if let Some(rid) = gl_id(&first) {
                        gl.renderbuffers.remove(&rid);
                    }
                }
                "bindRenderbuffer" => {
                    gl.bound_renderbuffer = if matches!(arg(a, 1), V::Null | V::Undefined) {
                        None
                    } else {
                        gl_id(&arg(a, 1))
                    };
                }
                "renderbufferStorage" => {
                    let rw = require_non_negative_u32(rt, val(2), "renderbuffer width")?;
                    let rh = require_non_negative_u32(rt, val(3), "renderbuffer height")?;
                    if let Some(rid) = gl.bound_renderbuffer {
                        gl.renderbuffers.insert(rid, (rw, rh));
                    }
                }
                "framebufferRenderbuffer" => {}
                "drawArrays" | "drawArraysInstanced" => {
                    let mode = val(0) as u32;
                    let start = require_non_negative_usize(rt, val(1), "drawArrays first")?;
                    let count = require_non_negative_usize(rt, val(2), "drawArrays count")?;
                    let instances = if op == "drawArraysInstanced" {
                        require_non_negative_usize(rt, val(3), "drawArraysInstanced instanceCount")?
                    } else {
                        1
                    };
                    let end = start
                        .checked_add(count)
                        .ok_or_else(|| rt.range_error("drawArrays index overflow".into()))?;
                    let indices: Vec<usize> = (start..end).collect();
                    return gl_draw(rt, id, &mut gl, mode, &indices, instances);
                }
                "drawElements" | "drawElementsInstanced" => {
                    let mode = val(0) as u32;
                    let count = require_non_negative_usize(rt, val(1), "drawElements count")?;
                    let idx_type = val(2) as u32;
                    let offset = require_non_negative_usize(rt, val(3), "drawElements offset")?;
                    let instances = if op == "drawElementsInstanced" {
                        require_non_negative_usize(
                            rt,
                            val(4),
                            "drawElementsInstanced instanceCount",
                        )?
                    } else {
                        1
                    };
                    let ebo_id = gl
                        .vao()
                        .element_buffer
                        .ok_or_else(|| err("No bound ELEMENT_ARRAY_BUFFER"))?;
                    let ebo = gl
                        .buffers
                        .get(&ebo_id)
                        .ok_or_else(|| err("Missing element buffer"))?;
                    let elem_bytes = match idx_type {
                        5121 => 1, // UNSIGNED_BYTE
                        5123 => 2, // UNSIGNED_SHORT
                        5125 => 4, // UNSIGNED_INT
                        _ => return Err(err("Unsupported element index type")),
                    };
                    let mut indices = Vec::with_capacity(count);
                    for i in 0..count {
                        let off = offset
                            .checked_add(i * elem_bytes)
                            .ok_or_else(|| rt.range_error("Element index overflow".into()))?;
                        let slice = ebo
                            .get(off..off + elem_bytes)
                            .ok_or_else(|| rt.range_error("Element index out of bounds".into()))?;
                        let idx = match elem_bytes {
                            1 => slice[0] as usize,
                            2 => u16::from_le_bytes(slice.try_into().unwrap()) as usize,
                            _ => u32::from_le_bytes(slice.try_into().unwrap()) as usize,
                        };
                        indices.push(idx);
                    }
                    return gl_draw(rt, id, &mut gl, mode, &indices, instances);
                }
                "readPixels" => {
                    let rx = require_non_negative_u32(rt, val(0), "readPixels x")?;
                    let ry = require_non_negative_u32(rt, val(1), "readPixels y")?;
                    let rw = require_non_negative_u32(rt, val(2), "readPixels width")?;
                    let rh = require_non_negative_u32(rt, val(3), "readPixels height")?;
                    if val(4) != 6408. || val(5) != 5121. {
                        return Err(err("Expected RGBA UNSIGNED_BYTE"));
                    }
                    let dst_arg = arg(a, 6);
                    let (src_w, src_h, read_px): (u32, u32, Vec<Rgba>) =
                        if let Some(tid) = gl
                            .bound_framebuffer
                            .and_then(|fid| gl.framebuffers.get(&fid))
                            .and_then(|fb| fb.color_tex)
                        {
                            let tex = gl
                                .textures
                                .get(&tid)
                                .ok_or_else(|| err("Missing FBO texture"))?;
                            (
                                tex.width,
                                tex.height,
                                tex.pixels
                                    .iter()
                                    .map(|p| Rgba::new(p[0], p[1], p[2], p[3]))
                                    .collect(),
                            )
                        } else {
                            let pic = canvas(rt, id)?;
                            (pic.width, pic.height, pic.pixels.clone())
                        };
                    if rx > src_w || ry > src_h || rw > src_w - rx || rh > src_h - ry {
                        return Err(rt.range_error("Invalid readPixels rectangle".into()));
                    }
                    let needed = (rw as usize)
                        .checked_mul(rh as usize)
                        .and_then(|n| n.checked_mul(4))
                        .ok_or_else(|| rt.range_error("readPixels size overflow".into()))?;
                    match dst_arg {
                        V::TypedArray {
                            kind,
                            buffer,
                            byte_offset,
                            length,
                        } => {
                            if length < needed {
                                return Err(rt.range_error("readPixels destination too small".into()));
                            }
                            let mut bytes = buffer.borrow_mut();
                            for row in 0..rh {
                                for col in 0..rw {
                                    let p = read_px
                                        [((src_h - 1 - ry - row) * src_w + (rx + col)) as usize];
                                    let base = 4 * (row * rw + col) as usize;
                                    for (i, v) in [p.r, p.g, p.b, p.a].into_iter().enumerate() {
                                        kind.write(&mut bytes, byte_offset, base + i, f64::from(v));
                                    }
                                }
                            }
                        }
                        V::Array(dst) => {
                            let mut dst = dst.borrow_mut();
                            if dst.len() < needed {
                                return Err(rt.range_error("readPixels destination too small".into()));
                            }
                            for row in 0..rh {
                                for col in 0..rw {
                                    let p = read_px
                                        [((src_h - 1 - ry - row) * src_w + (rx + col)) as usize];
                                    let base = 4 * (row * rw + col) as usize;
                                    for (i, v) in [p.r, p.g, p.b, p.a].into_iter().enumerate() {
                                        dst[base + i] = V::Number(f64::from(v));
                                    }
                                }
                            }
                        }
                        _ => return Err(err("Missing pixel destination")),
                    }
                }
                _ => unreachable!(),
            }
            Ok(V::Undefined)
        });
    }
    o
}

// ---------------------------------------------------------------------------
// WebGPU Context, Device, Render & Compute Pipelines
// ---------------------------------------------------------------------------

pub(super) fn install_globals(rt: &mut Runtime) {
    let buf_usage = object();
    for (k, v) in [
        ("MAP_READ", 0x0001),
        ("MAP_WRITE", 0x0002),
        ("COPY_SRC", 0x0004),
        ("COPY_DST", 0x0008),
        ("INDEX", 0x0010),
        ("VERTEX", 0x0020),
        ("UNIFORM", 0x0040),
        ("STORAGE", 0x0080),
        ("INDIRECT", 0x0100),
        ("QUERY_RESOLVE", 0x0200),
    ] {
        set(&buf_usage, k, V::Number(v as f64));
    }
    global(rt, "GPUBufferUsage", buf_usage);

    let tex_usage = object();
    for (k, v) in [
        ("COPY_SRC", 0x01),
        ("COPY_DST", 0x02),
        ("TEXTURE_BINDING", 0x04),
        ("STORAGE_BINDING", 0x08),
        ("RENDER_ATTACHMENT", 0x10),
    ] {
        set(&tex_usage, k, V::Number(v as f64));
    }
    global(rt, "GPUTextureUsage", tex_usage);

    let map_mode = object();
    set(&map_mode, "READ", V::Number(1.0));
    set(&map_mode, "WRITE", V::Number(2.0));
    global(rt, "GPUMapMode", map_mode);

    let stage = object();
    set(&stage, "VERTEX", V::Number(1.0));
    set(&stage, "FRAGMENT", V::Number(2.0));
    set(&stage, "COMPUTE", V::Number(4.0));
    global(rt, "GPUShaderStage", stage);
}

#[derive(Clone)]
struct GpuVertexAttr {
    format: String,
    offset: usize,
    shader_location: u32,
}

#[derive(Clone)]
struct GpuVertexBufferLayout {
    array_stride: usize,
    step_mode_instance: bool,
    attributes: Vec<GpuVertexAttr>,
}

#[derive(Clone)]
struct GpuRenderPipeline {
    vs_module: Rc<WgslModule>,
    vs_entry: String,
    fs_module: Option<Rc<WgslModule>>,
    fs_entry: Option<String>,
    vertex_buffers: Vec<GpuVertexBufferLayout>,
    topology: String,
    cull_face: Option<u32>,
    front_cw: bool,
    blend: BlendState,
    depth_test: bool,
    depth_write: bool,
    depth_func: u32,
}

#[derive(Clone)]
struct GpuComputePipeline {
    module: Rc<WgslModule>,
    entry: String,
}

#[derive(Clone)]
enum GpuTarget {
    Canvas(NodeId),
    Texture(usize),
}

#[derive(Clone)]
enum GpuCommand {
    ClearColor {
        target: GpuTarget,
        color: Color,
    },
    ClearDepth {
        target: GpuTarget,
        depth: f32,
    },
    Draw {
        targets: Vec<GpuTarget>,
        pipeline: GpuRenderPipeline,
        bind_groups: BTreeMap<u32, BTreeMap<u32, WgslResource>>,
        vertex_buffers: BTreeMap<u32, (Rc<RefCell<Vec<u8>>>, usize)>,
        index_buffer: Option<(Rc<RefCell<Vec<u8>>>, usize, bool)>, // is_u32
        viewport: Option<[f64; 4]>,
        scissor: Option<[i32; 4]>,
        indexed: bool,
        count: u32,
        instances: u32,
        first: u32,
        base_vertex: i32,
        first_instance: u32,
    },
    Compute {
        pipeline: GpuComputePipeline,
        bind_groups: BTreeMap<u32, BTreeMap<u32, WgslResource>>,
        workgroups: [u32; 3],
    },
    CopyBufferToBuffer {
        src: Rc<RefCell<Vec<u8>>>,
        src_offset: usize,
        dst: Rc<RefCell<Vec<u8>>>,
        dst_offset: usize,
        size: usize,
    },
    CopyTextureToBuffer {
        tex_id: usize,
        dst: Rc<RefCell<Vec<u8>>>,
        dst_offset: usize,
        bytes_per_row: usize,
        width: u32,
        height: u32,
    },
    CopyBufferToTexture {
        src: Rc<RefCell<Vec<u8>>>,
        src_offset: usize,
        bytes_per_row: usize,
        tex_id: usize,
        width: u32,
        height: u32,
    },
}

struct GpuDeviceState {
    next_id: usize,
    modules: BTreeMap<usize, Rc<WgslModule>>,
    buffers: BTreeMap<usize, Rc<RefCell<Vec<u8>>>>,
    textures: BTreeMap<usize, Texture2d>,
    samplers: BTreeMap<usize, SamplerConfig>,
    bind_groups: BTreeMap<usize, BTreeMap<u32, WgslResource>>,
    render_pipelines: BTreeMap<usize, GpuRenderPipeline>,
    compute_pipelines: BTreeMap<usize, GpuComputePipeline>,
    canvas_depths: BTreeMap<NodeId, Vec<f32>>,
    texture_depths: BTreeMap<usize, Vec<f32>>,
}

impl GpuDeviceState {
    fn new() -> Self {
        Self {
            next_id: 1,
            modules: BTreeMap::new(),
            buffers: BTreeMap::new(),
            textures: BTreeMap::new(),
            samplers: BTreeMap::new(),
            bind_groups: BTreeMap::new(),
            render_pipelines: BTreeMap::new(),
            compute_pipelines: BTreeMap::new(),
            canvas_depths: BTreeMap::new(),
            texture_depths: BTreeMap::new(),
        }
    }

    fn alloc(&mut self) -> usize {
        let id = self.next_id;
        self.next_id += 1;
        id
    }
}

fn wgpu_blend_factor(name: &str) -> u32 {
    match name {
        "zero" => 0,
        "one" => 1,
        "src" => 768,
        "one-minus-src" => 769,
        "src-alpha" => 770,
        "one-minus-src-alpha" => 771,
        "dst" => 774,
        "one-minus-dst" => 775,
        "dst-alpha" => 772,
        "one-minus-dst-alpha" => 773,
        _ => 1,
    }
}

fn wgpu_blend_op(name: &str) -> u32 {
    match name {
        "subtract" => 32778,
        "reverse-subtract" => 32779,
        "min" => 32775,
        "max" => 32776,
        _ => 32774,
    }
}

fn wgpu_compare(name: &str) -> u32 {
    match name {
        "never" => 512,
        "less" => 513,
        "equal" => 514,
        "less-equal" => 515,
        "greater" => 516,
        "not-equal" => 517,
        "greater-equal" => 518,
        "always" => 519,
        _ => 513,
    }
}

fn read_gpu_vertex_attr(bytes: &[u8], base: usize, format: &str) -> Val {
    let rf = |o: usize| -> f32 {
        bytes
            .get(o..o + 4)
            .and_then(|s| s.try_into().ok())
            .map(f32::from_le_bytes)
            .unwrap_or(0.0)
    };
    let ru = |o: usize| -> u32 {
        bytes
            .get(o..o + 4)
            .and_then(|s| s.try_into().ok())
            .map(u32::from_le_bytes)
            .unwrap_or(0)
    };
    let ri = |o: usize| -> i32 {
        bytes
            .get(o..o + 4)
            .and_then(|s| s.try_into().ok())
            .map(i32::from_le_bytes)
            .unwrap_or(0)
    };
    match format {
        "float32" => Val::Float(rf(base)),
        "float32x2" => Val::Vec2([rf(base), rf(base + 4)]),
        "float32x3" => Val::Vec3([rf(base), rf(base + 4), rf(base + 8)]),
        "float32x4" => Val::Vec4([rf(base), rf(base + 4), rf(base + 8), rf(base + 12)]),
        "uint32" => Val::Uint(ru(base)),
        "sint32" => Val::Int(ri(base)),
        "unorm8x4" => {
            let b = |i: usize| bytes.get(base + i).copied().unwrap_or(0) as f32 / 255.0;
            Val::Vec4([b(0), b(1), b(2), b(3)])
        }
        _ => Val::Vec4([rf(base), rf(base + 4), rf(base + 8), rf(base + 12)]),
    }
}

pub(super) fn gpu_context(id: NodeId) -> V {
    let ctx = object();
    set(&ctx, "canvas", V::DomNode(id));
    method(&ctx, "configure", |_, this, a| {
        let config = arg(a, 0);
        if !matches!(
            get(&config, "format"),
            V::String(s) if matches!(s.as_str(), "bgra8unorm" | "rgba8unorm")
        ) || !matches!(get(&get(&config, "device"), "queue"), V::Object(_))
        {
            return Err(err("Invalid canvas configuration"));
        }
        set(this, "configuration", config);
        Ok(V::Undefined)
    });
    method(&ctx, "unconfigure", |_, this, _| {
        set(this, "configuration", V::Undefined);
        Ok(V::Undefined)
    });
    method(&ctx, "getCurrentTexture", move |_, this, _| {
        if !is_truthy(&get(this, "configuration")) {
            return Err(err("Canvas is not configured"));
        }
        let tex = object();
        method(&tex, "createView", move |_, _, _| {
            let view = object();
            set(&view, "canvas", V::DomNode(id));
            Ok(view)
        });
        Ok(tex)
    });
    ctx
}

pub(super) fn gpu(max_texture_dimension: Option<usize>) -> V {
    let g = object();
    method(&g, "getPreferredCanvasFormat", |_, _, _| {
        Ok(string("bgra8unorm"))
    });
    method(&g, "requestAdapter", move |_, _, _| {
        let adapter = object();
        set(&adapter, "isFallbackAdapter", V::Bool(true));
        set(&adapter, "features", V::Set(Rc::new(RefCell::new(Vec::new()))));
        let limits = object();
        set(
            &limits,
            "maxTextureDimension2D",
            V::Number(max_texture_dimension.unwrap_or(u32::MAX as usize) as f64),
        );
        set(&limits, "maxBindGroups", V::Number(4.0));
        set(&limits, "maxStorageBufferBindingSize", V::Number(134_217_728.0));
        set(&limits, "maxComputeWorkgroupSizeX", V::Number(256.0));
        set(&limits, "maxComputeWorkgroupsPerDimension", V::Number(65535.0));
        set(&adapter, "limits", limits);
        method(&adapter, "requestAdapterInfo", |_, _, _| {
            let info = object();
            set(&info, "vendor", string("Disc Library"));
            set(&info, "architecture", string("cpu-software"));
            set(&info, "device", string("WebGPU Software Adapter"));
            set(&info, "description", string("In-house Rust WebGPU implementation"));
            Ok(promise(info))
        });
        method(&adapter, "requestDevice", move |_, _, _| {
            Ok(promise(device(max_texture_dimension)))
        });
        Ok(promise(adapter))
    });
    g
}

fn parse_render_pipeline(
    st: &GpuDeviceState,
    desc: &V,
) -> EvalResult<GpuRenderPipeline> {
    let v_cfg = get(desc, "vertex");
    let v_mid = gl_id(&get(&v_cfg, "module")).ok_or_else(|| err("Missing vertex shader module"))?;
    let vs_module = st
        .modules
        .get(&v_mid)
        .cloned()
        .ok_or_else(|| err("Unknown vertex shader module"))?;
    let v_entry_opt = match get(&v_cfg, "entryPoint") {
        V::String(s) => Some(s),
        V::Undefined => None,
        _ => return Err(err("Invalid vertex entryPoint")),
    };
    let vs_entry = find_wgsl_entry(&vs_module, "vertex", v_entry_opt.as_deref())
        .ok_or_else(|| err("Vertex shader entry point not found"))?
        .name
        .clone();

    let mut vertex_buffers = Vec::new();
    if let V::Array(bufs) = get(&v_cfg, "buffers") {
        for b in bufs.borrow().iter() {
            if matches!(b, V::Null | V::Undefined) {
                vertex_buffers.push(GpuVertexBufferLayout {
                    array_stride: 0,
                    step_mode_instance: false,
                    attributes: Vec::new(),
                });
                continue;
            }
            let array_stride = to_number(&get(b, "arrayStride")).max(0.0) as usize;
            let step_mode_instance =
                matches!(get(b, "stepMode"), V::String(s) if s == "instance");
            let mut attributes = Vec::new();
            if let V::Array(attrs) = get(b, "attributes") {
                for attr in attrs.borrow().iter() {
                    let format = match get(attr, "format") {
                        V::String(s) => s,
                        _ => "float32x4".into(),
                    };
                    let offset = to_number(&get(attr, "offset")).max(0.0) as usize;
                    let shader_location = to_number(&get(attr, "shaderLocation")).max(0.0) as u32;
                    attributes.push(GpuVertexAttr {
                        format,
                        offset,
                        shader_location,
                    });
                }
            }
            vertex_buffers.push(GpuVertexBufferLayout {
                array_stride,
                step_mode_instance,
                attributes,
            });
        }
    }

    let mut fs_module = None;
    let mut fs_entry = None;
    let mut blend = BlendState::default();
    let f_cfg = get(desc, "fragment");
    if matches!(f_cfg, V::Object(_)) {
        let f_mid =
            gl_id(&get(&f_cfg, "module")).ok_or_else(|| err("Missing fragment shader module"))?;
        let fm = st
            .modules
            .get(&f_mid)
            .cloned()
            .ok_or_else(|| err("Unknown fragment shader module"))?;
        let f_entry_opt = match get(&f_cfg, "entryPoint") {
            V::String(s) => Some(s),
            V::Undefined => None,
            _ => return Err(err("Invalid fragment entryPoint")),
        };
        let fe = find_wgsl_entry(&fm, "fragment", f_entry_opt.as_deref())
            .ok_or_else(|| err("Fragment shader entry point not found"))?
            .name
            .clone();
        fs_module = Some(fm);
        fs_entry = Some(fe);

        if let V::Array(targets) = get(&f_cfg, "targets") {
            if let Some(t0) = targets.borrow().first() {
                let b_cfg = get(t0, "blend");
                if matches!(b_cfg, V::Object(_)) {
                    blend.enabled = true;
                    let col = get(&b_cfg, "color");
                    if matches!(col, V::Object(_)) {
                        if let V::String(s) = get(&col, "srcFactor") {
                            blend.src_rgb = wgpu_blend_factor(&s);
                        }
                        if let V::String(s) = get(&col, "dstFactor") {
                            blend.dst_rgb = wgpu_blend_factor(&s);
                        }
                        if let V::String(s) = get(&col, "operation") {
                            blend.eq_rgb = wgpu_blend_op(&s);
                        }
                    }
                    let alp = get(&b_cfg, "alpha");
                    if matches!(alp, V::Object(_)) {
                        if let V::String(s) = get(&alp, "srcFactor") {
                            blend.src_alpha = wgpu_blend_factor(&s);
                        }
                        if let V::String(s) = get(&alp, "dstFactor") {
                            blend.dst_alpha = wgpu_blend_factor(&s);
                        }
                        if let V::String(s) = get(&alp, "operation") {
                            blend.eq_alpha = wgpu_blend_op(&s);
                        }
                    }
                }
            }
        }
    }

    let prim = get(desc, "primitive");
    let topology = match get(&prim, "topology") {
        V::String(s) => s,
        _ => "triangle-list".into(),
    };
    let cull_face = match get(&prim, "cullMode") {
        V::String(s) if s == "front" => Some(1028),
        V::String(s) if s == "back" => Some(1029),
        _ => None,
    };
    let front_cw = matches!(get(&prim, "frontFace"), V::String(s) if s == "cw");

    let ds = get(desc, "depthStencil");
    let (depth_test, depth_write, depth_func) = if matches!(ds, V::Object(_)) {
        let dw = is_truthy(&get(&ds, "depthWriteEnabled"));
        let df = match get(&ds, "depthCompare") {
            V::String(s) => wgpu_compare(&s),
            _ => 513,
        };
        (true, dw, df)
    } else {
        (false, false, 513)
    };

    Ok(GpuRenderPipeline {
        vs_module,
        vs_entry,
        fs_module,
        fs_entry,
        vertex_buffers,
        topology,
        cull_face,
        front_cw,
        blend,
        depth_test,
        depth_write,
        depth_func,
    })
}

fn device(max_texture_dimension: Option<usize>) -> V {
    let st = Rc::new(RefCell::new(GpuDeviceState::new()));
    let d = object();
    let q = object();
    set(&d, "queue", q.clone());
    set(&d, "features", V::Set(Rc::new(RefCell::new(Vec::new()))));
    set(&d, "limits", object());
    method(&d, "destroy", |_, _, _| Ok(V::Undefined));

    {
        let st = st.clone();
        method(&d, "createShaderModule", move |rt, _, a| {
            let V::String(code) = get(&arg(a, 0), "code") else {
                return Err(err("Expected WGSL shader source"));
            };
            let parsed = parse_wgsl(&code, shader_limits(rt)).map_err(err)?;
            let mut s = st.borrow_mut();
            let mid = s.alloc();
            s.modules.insert(mid, Rc::new(parsed));
            let module = gl_handle("GPUShaderModule", mid);
            set(&module, "code", string(code));
            Ok(module)
        });
    }

    {
        let st = st.clone();
        method(&d, "createBuffer", move |rt, _, a| {
            let desc = arg(a, 0);
            let size = require_non_negative_usize(rt, to_number(&get(&desc, "size")), "GPUBuffer size")?;
            let usage = to_number(&get(&desc, "usage")) as u32;
            let mapped = is_truthy(&get(&desc, "mappedAtCreation"));
            rt.check_available_memory(size, "WebGPU buffer")?;
            let mut backing = Vec::new();
            backing
                .try_reserve_exact(size)
                .map_err(|e| rt.range_error(format!("GPUBuffer allocation failed: {e}")))?;
            backing.resize(size, 0u8);
            let buf_rc = Rc::new(RefCell::new(backing));
            let bid = {
                let mut s = st.borrow_mut();
                let id = s.alloc();
                s.buffers.insert(id, buf_rc.clone());
                id
            };
            let b = gl_handle("GPUBuffer", bid);
            set(&b, "size", V::Number(size as f64));
            set(&b, "usage", V::Number(usage as f64));
            let is_mapped = Rc::new(std::cell::Cell::new(mapped));
            set(
                &b,
                "mapState",
                string(if mapped { "mapped" } else { "unmapped" }),
            );
            {
                let buf = buf_rc.clone();
                let mapped_flag = is_mapped.clone();
                method(&b, "getMappedRange", move |rt, _, a| {
                    if !mapped_flag.get() {
                        return Err(err("GPUBuffer is not mapped"));
                    }
                    let off = match arg(a, 0) {
                        V::Undefined => 0,
                        v => require_non_negative_usize(rt, to_number(&v), "getMappedRange offset")?,
                    };
                    let total = buf.borrow().len();
                    let len = match arg(a, 1) {
                        V::Undefined => total.saturating_sub(off),
                        v => require_non_negative_usize(rt, to_number(&v), "getMappedRange size")?,
                    };
                    if off.checked_add(len).is_none_or(|e| e > total) {
                        return Err(rt.range_error("getMappedRange out of bounds".into()));
                    }
                    if off == 0 && len == total {
                        Ok(V::ArrayBuffer(buf.clone()))
                    } else {
                        Ok(V::ArrayBuffer(Rc::new(RefCell::new(
                            buf.borrow()[off..off + len].to_vec(),
                        ))))
                    }
                });
            }
            {
                let mapped_flag = is_mapped.clone();
                method(&b, "mapAsync", move |_, this, _| {
                    mapped_flag.set(true);
                    set(this, "mapState", string("mapped"));
                    Ok(promise(V::Undefined))
                });
            }
            {
                let mapped_flag = is_mapped;
                method(&b, "unmap", move |_, this, _| {
                    mapped_flag.set(false);
                    set(this, "mapState", string("unmapped"));
                    Ok(V::Undefined)
                });
            }
            {
                let st_c = st.clone();
                method(&b, "destroy", move |_, _, _| {
                    st_c.borrow_mut().buffers.remove(&bid);
                    Ok(V::Undefined)
                });
            }
            Ok(b)
        });
    }

    {
        let st = st.clone();
        method(&d, "createTexture", move |rt, _, a| {
            let desc = arg(a, 0);
            let size_v = get(&desc, "size");
            let (tw, th) = match &size_v {
                V::Array(arr) => {
                    let b = arr.borrow();
                    (
                        require_non_negative_u32(rt, number(&b, 0), "GPUTexture width")?,
                        require_non_negative_u32(
                            rt,
                            if b.len() > 1 { number(&b, 1) } else { 1.0 },
                            "GPUTexture height",
                        )?,
                    )
                }
                V::Object(_) => (
                    require_non_negative_u32(rt, to_number(&get(&size_v, "width")), "GPUTexture width")?,
                    require_non_negative_u32(
                        rt,
                        match get(&size_v, "height") {
                            V::Undefined => 1.0,
                            v => to_number(&v),
                        },
                        "GPUTexture height",
                    )?,
                ),
                _ => return Err(err("Invalid GPUTexture size")),
            };
            if let Some(max) = max_texture_dimension {
                if tw as usize > max || th as usize > max {
                    return Err(rt.range_error(format!(
                        "GPUTexture dimension exceeds the configured maximum of {max}"
                    )));
                }
            }
            let count = (tw as usize)
                .checked_mul(th as usize)
                .ok_or_else(|| rt.range_error("GPUTexture dimensions overflow".into()))?;
            rt.check_available_memory(count.saturating_mul(4), "WebGPU texture")?;
            let tid = {
                let mut s = st.borrow_mut();
                let id = s.alloc();
                s.textures.insert(
                    id,
                    Texture2d {
                        width: tw,
                        height: th,
                        pixels: vec![[0, 0, 0, 0]; count],
                        ..Texture2d::default()
                    },
                );
                id
            };
            let tex = gl_handle("GPUTexture", tid);
            set(&tex, "width", V::Number(tw as f64));
            set(&tex, "height", V::Number(th as f64));
            set(&tex, "format", get(&desc, "format"));
            method(&tex, "createView", move |_, _, _| {
                let view = gl_handle("GPUTextureView", tid);
                set(&view, "textureId", V::Number(tid as f64));
                Ok(view)
            });
            let st_c = st.clone();
            method(&tex, "destroy", move |_, _, _| {
                st_c.borrow_mut().textures.remove(&tid);
                Ok(V::Undefined)
            });
            Ok(tex)
        });
    }

    {
        let st = st.clone();
        method(&d, "createSampler", move |_, _, a| {
            let desc = arg(a, 0);
            let wrap = |k: &str| match get(&desc, k) {
                V::String(s) if s == "repeat" => WrapMode::Repeat,
                V::String(s) if s == "mirror-repeat" => WrapMode::MirroredRepeat,
                _ => WrapMode::ClampToEdge,
            };
            let linear = matches!(get(&desc, "magFilter"), V::String(s) if s == "linear")
                || matches!(get(&desc, "minFilter"), V::String(s) if s == "linear");
            let sid = {
                let mut s = st.borrow_mut();
                let id = s.alloc();
                s.samplers.insert(
                    id,
                    SamplerConfig {
                        linear,
                        wrap_u: wrap("addressModeU"),
                        wrap_v: wrap("addressModeV"),
                    },
                );
                id
            };
            Ok(gl_handle("GPUSampler", sid))
        });
    }

    method(&d, "createBindGroupLayout", |_, _, _| Ok(tagged_object("GPUBindGroupLayout")));
    method(&d, "createPipelineLayout", |_, _, _| Ok(tagged_object("GPUPipelineLayout")));

    {
        let st = st.clone();
        method(&d, "createBindGroup", move |rt, _, a| {
            let desc = arg(a, 0);
            let entries = sequence(get(&desc, "entries"))?;
            let mut map = BTreeMap::new();
            let s = st.borrow();
            for entry in entries {
                let binding =
                    require_non_negative_u32(rt, to_number(&get(&entry, "binding")), "binding")?;
                let res = get(&entry, "resource");
                if let Some(bid) = gl_id(&get(&res, "buffer")) {
                    let bytes = s
                        .buffers
                        .get(&bid)
                        .cloned()
                        .ok_or_else(|| err("Unknown buffer in bind group"))?;
                    let off = match get(&res, "offset") {
                        V::Undefined => 0,
                        v => require_non_negative_usize(rt, to_number(&v), "binding offset")?,
                    };
                    let total = bytes.borrow().len();
                    let size = match get(&res, "size") {
                        V::Undefined => total.saturating_sub(off),
                        v => require_non_negative_usize(rt, to_number(&v), "binding size")?,
                    };
                    map.insert(
                        binding,
                        WgslResource::Buffer {
                            bytes,
                            offset: off,
                            size,
                        },
                    );
                } else if let V::Number(tid) = get(&res, "textureId") {
                    map.insert(binding, WgslResource::Texture(tid as usize));
                } else if let Some(sid) = gl_id(&res) {
                    if s.samplers.contains_key(&sid) {
                        map.insert(binding, WgslResource::Sampler(sid));
                    } else if s.textures.contains_key(&sid) {
                        map.insert(binding, WgslResource::Texture(sid));
                    }
                }
            }
            drop(s);
            let mut s = st.borrow_mut();
            let gid = s.alloc();
            s.bind_groups.insert(gid, map);
            Ok(gl_handle("GPUBindGroup", gid))
        });
    }

    for op in ["createRenderPipeline", "createRenderPipelineAsync"] {
        let st = st.clone();
        method(&d, op, move |_, _, a| {
            let parsed = parse_render_pipeline(&st.borrow(), &arg(a, 0))?;
            let pid = {
                let mut s = st.borrow_mut();
                let id = s.alloc();
                s.render_pipelines.insert(id, parsed);
                id
            };
            let p = gl_handle("GPURenderPipeline", pid);
            method(&p, "getBindGroupLayout", |_, _, _| {
                Ok(tagged_object("GPUBindGroupLayout"))
            });
            Ok(if op.ends_with("Async") { promise(p) } else { p })
        });
    }

    for op in ["createComputePipeline", "createComputePipelineAsync"] {
        let st = st.clone();
        method(&d, op, move |_, _, a| {
            let desc = arg(a, 0);
            let c_cfg = get(&desc, "compute");
            let mid = gl_id(&get(&c_cfg, "module"))
                .ok_or_else(|| err("Missing compute shader module"))?;
            let module = st
                .borrow()
                .modules
                .get(&mid)
                .cloned()
                .ok_or_else(|| err("Unknown compute shader module"))?;
            let entry_opt = match get(&c_cfg, "entryPoint") {
                V::String(s) => Some(s),
                V::Undefined => None,
                _ => return Err(err("Invalid compute entryPoint")),
            };
            let entry = find_wgsl_entry(&module, "compute", entry_opt.as_deref())
                .ok_or_else(|| err("Compute shader entry point not found"))?
                .name
                .clone();
            let pid = {
                let mut s = st.borrow_mut();
                let id = s.alloc();
                s.compute_pipelines
                    .insert(id, GpuComputePipeline { module, entry });
                id
            };
            let p = gl_handle("GPUComputePipeline", pid);
            method(&p, "getBindGroupLayout", |_, _, _| {
                Ok(tagged_object("GPUBindGroupLayout"))
            });
            Ok(if op.ends_with("Async") { promise(p) } else { p })
        });
    }

    {
        let st = st.clone();
        method(&q, "writeBuffer", move |rt, _, a| {
            let bid = gl_id(&arg(a, 0)).ok_or_else(|| err("Invalid GPUBuffer"))?;
            let dst_off = require_non_negative_usize(rt, number(a, 1), "writeBuffer bufferOffset")?;
            let data = extract_bytes(&arg(a, 2))?;
            let data_off = match arg(a, 3) {
                V::Undefined => 0,
                v => require_non_negative_usize(rt, to_number(&v), "writeBuffer dataOffset")?,
            };
            let size = match arg(a, 4) {
                V::Undefined => data.len().saturating_sub(data_off),
                v => require_non_negative_usize(rt, to_number(&v), "writeBuffer size")?,
            };
            let s = st.borrow();
            let buf = s
                .buffers
                .get(&bid)
                .ok_or_else(|| err("Unknown GPUBuffer"))?;
            let src_slice = data
                .get(data_off..data_off.saturating_add(size))
                .ok_or_else(|| rt.range_error("writeBuffer data slice out of bounds".into()))?;
            let mut dst = buf.borrow_mut();
            let end = dst_off
                .checked_add(src_slice.len())
                .ok_or_else(|| rt.range_error("writeBuffer offset overflow".into()))?;
            if end > dst.len() {
                return Err(rt.range_error("writeBuffer exceeds buffer size".into()));
            }
            dst[dst_off..end].copy_from_slice(src_slice);
            Ok(V::Undefined)
        });
    }

    {
        let st = st.clone();
        method(&q, "writeTexture", move |rt, _, a| {
            let dest = arg(a, 0);
            let tid = gl_id(&get(&dest, "texture")).ok_or_else(|| err("Invalid GPUTexture"))?;
            let data = extract_u8_pixels(&arg(a, 1))?;
            let layout = arg(a, 2);
            let offset = match get(&layout, "offset") {
                V::Undefined => 0,
                v => require_non_negative_usize(rt, to_number(&v), "writeTexture offset")?,
            };
            let size_v = arg(a, 3);
            let (cw, ch) = match &size_v {
                V::Array(arr) => {
                    let b = arr.borrow();
                    (
                        require_non_negative_u32(rt, number(&b, 0), "writeTexture width")?,
                        require_non_negative_u32(
                            rt,
                            if b.len() > 1 { number(&b, 1) } else { 1.0 },
                            "writeTexture height",
                        )?,
                    )
                }
                V::Object(_) => (
                    require_non_negative_u32(rt, to_number(&get(&size_v, "width")), "writeTexture width")?,
                    require_non_negative_u32(
                        rt,
                        match get(&size_v, "height") {
                            V::Undefined => 1.0,
                            v => to_number(&v),
                        },
                        "writeTexture height",
                    )?,
                ),
                _ => return Err(err("Invalid writeTexture size")),
            };
            let bpr = match get(&layout, "bytesPerRow") {
                V::Undefined => (cw as usize) * 4,
                v => require_non_negative_usize(rt, to_number(&v), "writeTexture bytesPerRow")?,
            };
            let mut s = st.borrow_mut();
            let tex = s
                .textures
                .get_mut(&tid)
                .ok_or_else(|| err("Unknown GPUTexture"))?;
            for y in 0..ch.min(tex.height) as usize {
                for x in 0..cw.min(tex.width) as usize {
                    let off = offset + y * bpr + x * 4;
                    tex.pixels[y * tex.width as usize + x] = [
                        data.get(off).copied().unwrap_or(0),
                        data.get(off + 1).copied().unwrap_or(0),
                        data.get(off + 2).copied().unwrap_or(0),
                        data.get(off + 3).copied().unwrap_or(255),
                    ];
                }
            }
            Ok(V::Undefined)
        });
    }

    let command_batches: Rc<RefCell<BTreeMap<usize, Vec<GpuCommand>>>> =
        Rc::new(RefCell::new(BTreeMap::new()));

    {
        let st = st.clone();
        let batches = command_batches.clone();
        method(&q, "submit", move |rt, _, a| {
            let buffers = sequence(arg(a, 0))?;
            let mut all_cmds = Vec::new();
            for buffer in &buffers {
                if is_truthy(&get(buffer, "submitted")) {
                    return Err(err("Command buffer already submitted"));
                }
                let bid = gl_id(buffer).ok_or_else(|| err("Invalid command buffer"))?;
                if let Some(cmds) = batches.borrow_mut().remove(&bid) {
                    all_cmds.extend(cmds);
                }
            }
            for cmd in all_cmds {
                execute_gpu_command(rt, &mut st.borrow_mut(), cmd)?;
            }
            for buffer in buffers {
                set(&buffer, "submitted", V::Bool(true));
            }
            Ok(V::Undefined)
        });
    }

    method(&q, "onSubmittedWorkDone", |_, _, _| {
        Ok(promise(V::Undefined))
    });

    {
        let st = st.clone();
        let batches = command_batches;
        method(&d, "createCommandEncoder", move |_, _, _| {
            let encoder = object();
            let cmds: Rc<RefCell<Vec<GpuCommand>>> = Rc::new(RefCell::new(Vec::new()));
            let active = Rc::new(std::cell::Cell::new(false));

            {
                let open = active.clone();
                let list = cmds.clone();
                let st_c = st.clone();
                method(&encoder, "beginRenderPass", move |rt, this, a| {
                    if open.get() || is_truthy(&get(this, "finished")) {
                        return Err(err("Encoder is not open"));
                    }
                    let desc = arg(a, 0);
                    let mut pass_cmds = Vec::new();
                    let mut targets = Vec::new();
                    for attachment in sequence(get(&desc, "colorAttachments"))? {
                        let view = get(&attachment, "view");
                        let target = if let V::DomNode(cid) = get(&view, "canvas") {
                            GpuTarget::Canvas(cid)
                        } else if let V::Number(tid) = get(&view, "textureId") {
                            GpuTarget::Texture(tid as usize)
                        } else {
                            return Err(err("Invalid color attachment"));
                        };
                        targets.push(target.clone());
                        let load = get(&attachment, "loadOp");
                        if matches!(&load, V::String(s) if s == "clear") {
                            let c = get(&attachment, "clearValue");
                            let bytes = color(&c)?;
                            pass_cmds.push(GpuCommand::ClearColor {
                                target,
                                color: bytes,
                            });
                        } else if !matches!(load, V::String(s) if s == "load") {
                            return Err(err("Invalid attachment load operation"));
                        }
                    }
                    let ds_att = get(&desc, "depthStencilAttachment");
                    if matches!(ds_att, V::Object(_)) {
                        if matches!(get(&ds_att, "depthLoadOp"), V::String(s) if s == "clear") {
                            let dv = to_number(&get(&ds_att, "depthClearValue")) as f32;
                            for t in &targets {
                                pass_cmds.push(GpuCommand::ClearDepth {
                                    target: t.clone(),
                                    depth: dv.clamp(0.0, 1.0),
                                });
                            }
                        }
                    }

                    open.set(true);
                    let pass = object();
                    let ops = Rc::new(RefCell::new(pass_cmds));
                    let cur_pipeline: Rc<RefCell<Option<GpuRenderPipeline>>> =
                        Rc::new(RefCell::new(None));
                    let cur_bgs: Rc<RefCell<BTreeMap<u32, BTreeMap<u32, WgslResource>>>> =
                        Rc::new(RefCell::new(BTreeMap::new()));
                    let cur_vbs: Rc<RefCell<BTreeMap<u32, (Rc<RefCell<Vec<u8>>>, usize)>>> =
                        Rc::new(RefCell::new(BTreeMap::new()));
                    let cur_ib: Rc<RefCell<Option<(Rc<RefCell<Vec<u8>>>, usize, bool)>>> =
                        Rc::new(RefCell::new(None));
                    let cur_vp: Rc<RefCell<Option<[f64; 4]>>> = Rc::new(RefCell::new(None));
                    let cur_sc: Rc<RefCell<Option<[i32; 4]>>> = Rc::new(RefCell::new(None));

                    {
                        let st_p = st_c.clone();
                        let cp = cur_pipeline.clone();
                        method(&pass, "setPipeline", move |_, this, a| {
                            if is_truthy(&get(this, "ended")) {
                                return Err(err("Render pass ended"));
                            }
                            let pid = gl_id(&arg(a, 0)).ok_or_else(|| err("Invalid render pipeline"))?;
                            let pipe = st_p
                                .borrow()
                                .render_pipelines
                                .get(&pid)
                                .cloned()
                                .ok_or_else(|| err("Unknown render pipeline"))?;
                            *cp.borrow_mut() = Some(pipe);
                            Ok(V::Undefined)
                        });
                    }
                    {
                        let st_p = st_c.clone();
                        let cb = cur_bgs.clone();
                        method(&pass, "setBindGroup", move |rt, this, a| {
                            if is_truthy(&get(this, "ended")) {
                                return Err(err("Render pass ended"));
                            }
                            let idx = require_non_negative_u32(rt, number(a, 0), "bindGroup index")?;
                            let gid = gl_id(&arg(a, 1)).ok_or_else(|| err("Invalid bind group"))?;
                            let bg = st_p
                                .borrow()
                                .bind_groups
                                .get(&gid)
                                .cloned()
                                .ok_or_else(|| err("Unknown bind group"))?;
                            cb.borrow_mut().insert(idx, bg);
                            Ok(V::Undefined)
                        });
                    }
                    {
                        let st_p = st_c.clone();
                        let cv = cur_vbs.clone();
                        method(&pass, "setVertexBuffer", move |rt, this, a| {
                            if is_truthy(&get(this, "ended")) {
                                return Err(err("Render pass ended"));
                            }
                            let slot = require_non_negative_u32(rt, number(a, 0), "vertexBuffer slot")?;
                            let bid = gl_id(&arg(a, 1)).ok_or_else(|| err("Invalid vertex buffer"))?;
                            let off = match arg(a, 2) {
                                V::Undefined => 0,
                                v => require_non_negative_usize(rt, to_number(&v), "vertexBuffer offset")?,
                            };
                            let buf = st_p
                                .borrow()
                                .buffers
                                .get(&bid)
                                .cloned()
                                .ok_or_else(|| err("Unknown vertex buffer"))?;
                            cv.borrow_mut().insert(slot, (buf, off));
                            Ok(V::Undefined)
                        });
                    }
                    {
                        let st_p = st_c.clone();
                        let ci = cur_ib.clone();
                        method(&pass, "setIndexBuffer", move |rt, this, a| {
                            if is_truthy(&get(this, "ended")) {
                                return Err(err("Render pass ended"));
                            }
                            let bid = gl_id(&arg(a, 0)).ok_or_else(|| err("Invalid index buffer"))?;
                            let is_u32 = matches!(arg(a, 1), V::String(s) if s == "uint32");
                            let off = match arg(a, 2) {
                                V::Undefined => 0,
                                v => require_non_negative_usize(rt, to_number(&v), "indexBuffer offset")?,
                            };
                            let buf = st_p
                                .borrow()
                                .buffers
                                .get(&bid)
                                .cloned()
                                .ok_or_else(|| err("Unknown index buffer"))?;
                            *ci.borrow_mut() = Some((buf, off, is_u32));
                            Ok(V::Undefined)
                        });
                    }
                    {
                        let cvp = cur_vp.clone();
                        method(&pass, "setViewport", move |rt, this, a| {
                            if is_truthy(&get(this, "ended")) {
                                return Err(err("Render pass ended"));
                            }
                            let vx = require_non_negative_f64(rt, number(a, 0), "viewport x")?;
                            let vy = require_non_negative_f64(rt, number(a, 1), "viewport y")?;
                            let vw = require_non_negative_f64(rt, number(a, 2), "viewport width")?;
                            let vh = require_non_negative_f64(rt, number(a, 3), "viewport height")?;
                            *cvp.borrow_mut() = Some([vx, vy, vw, vh]);
                            Ok(V::Undefined)
                        });
                    }
                    {
                        let csc = cur_sc.clone();
                        method(&pass, "setScissorRect", move |rt, this, a| {
                            if is_truthy(&get(this, "ended")) {
                                return Err(err("Render pass ended"));
                            }
                            let sx = require_non_negative_u32(rt, number(a, 0), "scissor x")? as i32;
                            let sy = require_non_negative_u32(rt, number(a, 1), "scissor y")? as i32;
                            let sw = require_non_negative_u32(rt, number(a, 2), "scissor width")? as i32;
                            let sh = require_non_negative_u32(rt, number(a, 3), "scissor height")? as i32;
                            *csc.borrow_mut() = Some([sx, sy, sw, sh]);
                            Ok(V::Undefined)
                        });
                    }
                    for draw_op in ["draw", "drawIndexed"] {
                        let ops_c = ops.clone();
                        let targets_c = targets.clone();
                        let cp = cur_pipeline.clone();
                        let cb = cur_bgs.clone();
                        let cv = cur_vbs.clone();
                        let ci = cur_ib.clone();
                        let cvp = cur_vp.clone();
                        let csc = cur_sc.clone();
                        method(&pass, draw_op, move |rt, this, a| {
                            if is_truthy(&get(this, "ended")) {
                                return Err(err("Render pass ended"));
                            }
                            let pipeline = cp
                                .borrow()
                                .clone()
                                .ok_or_else(|| err("No active render pipeline"))?;
                            let count = require_non_negative_u32(rt, number(a, 0), "draw count")?;
                            let instances = match arg(a, 1) {
                                V::Undefined => 1,
                                v => require_non_negative_u32(rt, to_number(&v), "instanceCount")?,
                            };
                            let first = match arg(a, 2) {
                                V::Undefined => 0,
                                v => require_non_negative_u32(rt, to_number(&v), "firstVertex/firstIndex")?,
                            };
                            let (base_vertex, first_instance) = if draw_op == "drawIndexed" {
                                let bv = match arg(a, 3) {
                                    V::Undefined => 0,
                                    v => to_number(&v).trunc() as i32,
                                };
                                let fi = match arg(a, 4) {
                                    V::Undefined => 0,
                                    v => require_non_negative_u32(rt, to_number(&v), "firstInstance")?,
                                };
                                (bv, fi)
                            } else {
                                let fi = match arg(a, 3) {
                                    V::Undefined => 0,
                                    v => require_non_negative_u32(rt, to_number(&v), "firstInstance")?,
                                };
                                (0, fi)
                            };
                            ops_c.borrow_mut().push(GpuCommand::Draw {
                                targets: targets_c.clone(),
                                pipeline,
                                bind_groups: cb.borrow().clone(),
                                vertex_buffers: cv.borrow().clone(),
                                index_buffer: ci.borrow().clone(),
                                viewport: *cvp.borrow(),
                                scissor: *csc.borrow(),
                                indexed: draw_op == "drawIndexed",
                                count,
                                instances,
                                first,
                                base_vertex,
                                first_instance,
                            });
                            Ok(V::Undefined)
                        });
                    }
                    {
                        let open = open.clone();
                        let list = list.clone();
                        method(&pass, "end", move |_, this, _| {
                            if is_truthy(&get(this, "ended")) || !open.replace(false) {
                                return Err(err("Render pass is closed"));
                            }
                            set(this, "ended", V::Bool(true));
                            list.borrow_mut().append(&mut ops.borrow_mut());
                            Ok(V::Undefined)
                        });
                    }
                    let _ = rt;
                    Ok(pass)
                });
            }

            {
                let open = active.clone();
                let list = cmds.clone();
                let st_c = st.clone();
                method(&encoder, "beginComputePass", move |_, this, _| {
                    if open.get() || is_truthy(&get(this, "finished")) {
                        return Err(err("Encoder is not open"));
                    }
                    open.set(true);
                    let pass = object();
                    let ops: Rc<RefCell<Vec<GpuCommand>>> = Rc::new(RefCell::new(Vec::new()));
                    let cur_pipeline: Rc<RefCell<Option<GpuComputePipeline>>> =
                        Rc::new(RefCell::new(None));
                    let cur_bgs: Rc<RefCell<BTreeMap<u32, BTreeMap<u32, WgslResource>>>> =
                        Rc::new(RefCell::new(BTreeMap::new()));
                    {
                        let st_p = st_c.clone();
                        let cp = cur_pipeline.clone();
                        method(&pass, "setPipeline", move |_, this, a| {
                            if is_truthy(&get(this, "ended")) {
                                return Err(err("Compute pass ended"));
                            }
                            let pid = gl_id(&arg(a, 0)).ok_or_else(|| err("Invalid compute pipeline"))?;
                            let pipe = st_p
                                .borrow()
                                .compute_pipelines
                                .get(&pid)
                                .cloned()
                                .ok_or_else(|| err("Unknown compute pipeline"))?;
                            *cp.borrow_mut() = Some(pipe);
                            Ok(V::Undefined)
                        });
                    }
                    {
                        let st_p = st_c.clone();
                        let cb = cur_bgs.clone();
                        method(&pass, "setBindGroup", move |rt, this, a| {
                            if is_truthy(&get(this, "ended")) {
                                return Err(err("Compute pass ended"));
                            }
                            let idx = require_non_negative_u32(rt, number(a, 0), "bindGroup index")?;
                            let gid = gl_id(&arg(a, 1)).ok_or_else(|| err("Invalid bind group"))?;
                            let bg = st_p
                                .borrow()
                                .bind_groups
                                .get(&gid)
                                .cloned()
                                .ok_or_else(|| err("Unknown bind group"))?;
                            cb.borrow_mut().insert(idx, bg);
                            Ok(V::Undefined)
                        });
                    }
                    {
                        let ops_c = ops.clone();
                        let cp = cur_pipeline;
                        let cb = cur_bgs;
                        method(&pass, "dispatchWorkgroups", move |rt, this, a| {
                            if is_truthy(&get(this, "ended")) {
                                return Err(err("Compute pass ended"));
                            }
                            let pipeline = cp
                                .borrow()
                                .clone()
                                .ok_or_else(|| err("No active compute pipeline"))?;
                            let x = require_non_negative_u32(rt, number(a, 0), "workgroupCountX")?;
                            let y = match arg(a, 1) {
                                V::Undefined => 1,
                                v => require_non_negative_u32(rt, to_number(&v), "workgroupCountY")?,
                            };
                            let z = match arg(a, 2) {
                                V::Undefined => 1,
                                v => require_non_negative_u32(rt, to_number(&v), "workgroupCountZ")?,
                            };
                            ops_c.borrow_mut().push(GpuCommand::Compute {
                                pipeline,
                                bind_groups: cb.borrow().clone(),
                                workgroups: [x, y, z],
                            });
                            Ok(V::Undefined)
                        });
                    }
                    {
                        let open = open.clone();
                        let list = list.clone();
                        method(&pass, "end", move |_, this, _| {
                            if is_truthy(&get(this, "ended")) || !open.replace(false) {
                                return Err(err("Compute pass is closed"));
                            }
                            set(this, "ended", V::Bool(true));
                            list.borrow_mut().append(&mut ops.borrow_mut());
                            Ok(V::Undefined)
                        });
                    }
                    Ok(pass)
                });
            }

            {
                let st_c = st.clone();
                let list = cmds.clone();
                method(&encoder, "copyBufferToBuffer", move |rt, this, a| {
                    if is_truthy(&get(this, "finished")) {
                        return Err(err("Encoder is closed"));
                    }
                    let s_id = gl_id(&arg(a, 0)).ok_or_else(|| err("Invalid source buffer"))?;
                    let s_off = require_non_negative_usize(rt, number(a, 1), "sourceOffset")?;
                    let d_id = gl_id(&arg(a, 2)).ok_or_else(|| err("Invalid dest buffer"))?;
                    let d_off = require_non_negative_usize(rt, number(a, 3), "destinationOffset")?;
                    let size = require_non_negative_usize(rt, number(a, 4), "copy size")?;
                    let s = st_c.borrow();
                    let src = s.buffers.get(&s_id).cloned().ok_or_else(|| err("Missing src buffer"))?;
                    let dst = s.buffers.get(&d_id).cloned().ok_or_else(|| err("Missing dst buffer"))?;
                    list.borrow_mut().push(GpuCommand::CopyBufferToBuffer {
                        src,
                        src_offset: s_off,
                        dst,
                        dst_offset: d_off,
                        size,
                    });
                    Ok(V::Undefined)
                });
            }

            {
                let st_c = st.clone();
                let list = cmds.clone();
                method(&encoder, "copyTextureToBuffer", move |rt, this, a| {
                    if is_truthy(&get(this, "finished")) {
                        return Err(err("Encoder is closed"));
                    }
                    let src_v = arg(a, 0);
                    let dst_v = arg(a, 1);
                    let size_v = arg(a, 2);
                    let tid = gl_id(&get(&src_v, "texture")).ok_or_else(|| err("Invalid source texture"))?;
                    let bid = gl_id(&get(&dst_v, "buffer")).ok_or_else(|| err("Invalid dest buffer"))?;
                    let dst_off = match get(&dst_v, "offset") {
                        V::Undefined => 0,
                        v => require_non_negative_usize(rt, to_number(&v), "copy dst offset")?,
                    };
                    let (cw, ch) = match &size_v {
                        V::Array(arr) => {
                            let b = arr.borrow();
                            (
                                require_non_negative_u32(rt, number(&b, 0), "copy width")?,
                                require_non_negative_u32(
                                    rt,
                                    if b.len() > 1 { number(&b, 1) } else { 1.0 },
                                    "copy height",
                                )?,
                            )
                        }
                        V::Object(_) => (
                            require_non_negative_u32(rt, to_number(&get(&size_v, "width")), "copy width")?,
                            require_non_negative_u32(
                                rt,
                                match get(&size_v, "height") {
                                    V::Undefined => 1.0,
                                    v => to_number(&v),
                                },
                                "copy height",
                            )?,
                        ),
                        _ => return Err(err("Invalid copy size")),
                    };
                    let bpr = match get(&dst_v, "bytesPerRow") {
                        V::Undefined => (cw as usize) * 4,
                        v => require_non_negative_usize(rt, to_number(&v), "bytesPerRow")?,
                    };
                    let dst = st_c
                        .borrow()
                        .buffers
                        .get(&bid)
                        .cloned()
                        .ok_or_else(|| err("Missing dst buffer"))?;
                    list.borrow_mut().push(GpuCommand::CopyTextureToBuffer {
                        tex_id: tid,
                        dst,
                        dst_offset: dst_off,
                        bytes_per_row: bpr,
                        width: cw,
                        height: ch,
                    });
                    Ok(V::Undefined)
                });
            }

            {
                let st_c = st.clone();
                let list = cmds.clone();
                method(&encoder, "copyBufferToTexture", move |rt, this, a| {
                    if is_truthy(&get(this, "finished")) {
                        return Err(err("Encoder is closed"));
                    }
                    let src_v = arg(a, 0);
                    let dst_v = arg(a, 1);
                    let size_v = arg(a, 2);
                    let bid = gl_id(&get(&src_v, "buffer")).ok_or_else(|| err("Invalid source buffer"))?;
                    let tid = gl_id(&get(&dst_v, "texture")).ok_or_else(|| err("Invalid dest texture"))?;
                    let src_off = match get(&src_v, "offset") {
                        V::Undefined => 0,
                        v => require_non_negative_usize(rt, to_number(&v), "copy src offset")?,
                    };
                    let (cw, ch) = match &size_v {
                        V::Array(arr) => {
                            let b = arr.borrow();
                            (
                                require_non_negative_u32(rt, number(&b, 0), "copy width")?,
                                require_non_negative_u32(
                                    rt,
                                    if b.len() > 1 { number(&b, 1) } else { 1.0 },
                                    "copy height",
                                )?,
                            )
                        }
                        V::Object(_) => (
                            require_non_negative_u32(rt, to_number(&get(&size_v, "width")), "copy width")?,
                            require_non_negative_u32(
                                rt,
                                match get(&size_v, "height") {
                                    V::Undefined => 1.0,
                                    v => to_number(&v),
                                },
                                "copy height",
                            )?,
                        ),
                        _ => return Err(err("Invalid copy size")),
                    };
                    let bpr = match get(&src_v, "bytesPerRow") {
                        V::Undefined => (cw as usize) * 4,
                        v => require_non_negative_usize(rt, to_number(&v), "bytesPerRow")?,
                    };
                    let src = st_c
                        .borrow()
                        .buffers
                        .get(&bid)
                        .cloned()
                        .ok_or_else(|| err("Missing src buffer"))?;
                    list.borrow_mut().push(GpuCommand::CopyBufferToTexture {
                        src,
                        src_offset: src_off,
                        bytes_per_row: bpr,
                        tex_id: tid,
                        width: cw,
                        height: ch,
                    });
                    Ok(V::Undefined)
                });
            }

            {
                let st_c = st.clone();
                let batches_c = batches.clone();
                method(&encoder, "finish", move |_, this, _| {
                    if active.get() || is_truthy(&get(this, "finished")) {
                        return Err(err("Unfinished pass or closed encoder"));
                    }
                    set(this, "finished", V::Bool(true));
                    let bid = st_c.borrow_mut().alloc();
                    batches_c
                        .borrow_mut()
                        .insert(bid, std::mem::take(&mut *cmds.borrow_mut()));
                    Ok(gl_handle("GPUCommandBuffer", bid))
                });
            }

            Ok(encoder)
        });
    }

    let _ = color_f32;
    d
}

fn execute_gpu_command(
    rt: &mut Runtime,
    st: &mut GpuDeviceState,
    cmd: GpuCommand,
) -> EvalResult<()> {
    match cmd {
        GpuCommand::ClearColor {
            target,
            color: [r, g, b, a],
        } => match target {
            GpuTarget::Canvas(cid) => {
                canvas(rt, cid)?.pixels.fill(Rgba::new(r, g, b, a));
            }
            GpuTarget::Texture(tid) => {
                if let Some(tex) = st.textures.get_mut(&tid) {
                    tex.pixels.fill([r, g, b, a]);
                }
            }
        },
        GpuCommand::ClearDepth { target, depth } => match target {
            GpuTarget::Canvas(cid) => {
                let pic = canvas(rt, cid)?;
                let count = (pic.width as usize) * (pic.height as usize);
                let db = st.canvas_depths.entry(cid).or_default();
                db.resize(count, depth);
                db.fill(depth);
            }
            GpuTarget::Texture(tid) => {
                if let Some(tex) = st.textures.get(&tid) {
                    let count = (tex.width as usize) * (tex.height as usize);
                    let db = st.texture_depths.entry(tid).or_default();
                    db.resize(count, depth);
                    db.fill(depth);
                }
            }
        },
        GpuCommand::CopyBufferToBuffer {
            src,
            src_offset,
            dst,
            dst_offset,
            size,
        } => {
            let copied = {
                let sb = src.borrow();
                sb.get(src_offset..src_offset.saturating_add(size))
                    .ok_or_else(|| rt.range_error("copyBufferToBuffer source out of bounds".into()))?
                    .to_vec()
            };
            let mut db = dst.borrow_mut();
            let end = dst_offset
                .checked_add(size)
                .ok_or_else(|| rt.range_error("copyBufferToBuffer dest overflow".into()))?;
            if end > db.len() {
                return Err(rt.range_error("copyBufferToBuffer dest out of bounds".into()));
            }
            db[dst_offset..end].copy_from_slice(&copied);
        }
        GpuCommand::CopyTextureToBuffer {
            tex_id,
            dst,
            dst_offset,
            bytes_per_row,
            width,
            height,
        } => {
            let tex = st
                .textures
                .get(&tex_id)
                .ok_or_else(|| err("Missing source texture"))?;
            let mut db = dst.borrow_mut();
            for y in 0..height.min(tex.height) as usize {
                for x in 0..width.min(tex.width) as usize {
                    let px = tex.pixels[y * tex.width as usize + x];
                    let off = dst_offset + y * bytes_per_row + x * 4;
                    if let Some(slot) = db.get_mut(off..off + 4) {
                        slot.copy_from_slice(&px);
                    }
                }
            }
        }
        GpuCommand::CopyBufferToTexture {
            src,
            src_offset,
            bytes_per_row,
            tex_id,
            width,
            height,
        } => {
            let sb = src.borrow();
            let tex = st
                .textures
                .get_mut(&tex_id)
                .ok_or_else(|| err("Missing dest texture"))?;
            for y in 0..height.min(tex.height) as usize {
                for x in 0..width.min(tex.width) as usize {
                    let off = src_offset + y * bytes_per_row + x * 4;
                    if let Some(slot) = sb.get(off..off + 4) {
                        tex.pixels[y * tex.width as usize + x] =
                            [slot[0], slot[1], slot[2], slot[3]];
                    }
                }
            }
        }
        GpuCommand::Compute {
            pipeline,
            bind_groups,
            workgroups,
        } => {
            let entry = find_wgsl_entry(&pipeline.module, "compute", Some(&pipeline.entry))
                .ok_or_else(|| err("Missing compute entry point"))?;
            let mut resources = BTreeMap::new();
            for (g, map) in bind_groups {
                for (b, res) in map {
                    resources.insert((g, b), res);
                }
            }
            let [wx, wy, wz] = entry.workgroup_size;
            let [gx, gy, gz] = workgroups;
            for wg_z in 0..gz {
                for wg_y in 0..gy {
                    for wg_x in 0..gx {
                        for lz in 0..wz {
                            for ly in 0..wy {
                                for lx in 0..wx {
                                    rt.tick_budget()?;
                                    let gid = [wg_x * wx + lx, wg_y * wy + ly, wg_z * wz + lz];
                                    eval_wgsl_compute(
                                        &pipeline.module,
                                        entry,
                                        gid,
                                        [lx, ly, lz],
                                        [wg_x, wg_y, wg_z],
                                        workgroups,
                                        &resources,
                                        &st.textures,
                                        &st.samplers,
                                    )
                                    .map_err(err)?;
                                }
                            }
                        }
                    }
                }
            }
        }
        GpuCommand::Draw {
            targets,
            pipeline,
            bind_groups,
            vertex_buffers,
            index_buffer,
            viewport,
            scissor,
            indexed,
            count,
            instances,
            first,
            base_vertex,
            first_instance,
        } => {
            let mut resources = BTreeMap::new();
            for (g, map) in bind_groups {
                for (b, res) in map {
                    resources.insert((g, b), res);
                }
            }
            let vs_entry = find_wgsl_entry(&pipeline.vs_module, "vertex", Some(&pipeline.vs_entry))
                .ok_or_else(|| err("Missing vertex entry point"))?;
            let fs_pair = match (&pipeline.fs_module, &pipeline.fs_entry) {
                (Some(m), Some(e)) => Some((
                    m.as_ref(),
                    find_wgsl_entry(m, "fragment", Some(e))
                        .ok_or_else(|| err("Missing fragment entry point"))?,
                )),
                _ => None,
            };

            let vertex_indices: Vec<u32> = if indexed {
                let (ib_rc, ib_off, is_u32) = index_buffer
                    .ok_or_else(|| err("drawIndexed requires an index buffer"))?;
                let ib = ib_rc.borrow();
                let stride = if is_u32 { 4 } else { 2 };
                let mut out = Vec::with_capacity(count as usize);
                for i in 0..count {
                    let off = ib_off + ((first + i) as usize) * stride;
                    let slice = ib
                        .get(off..off + stride)
                        .ok_or_else(|| rt.range_error("Index buffer out of bounds".into()))?;
                    let raw = if is_u32 {
                        u32::from_le_bytes(slice.try_into().unwrap()) as i64
                    } else {
                        u16::from_le_bytes(slice.try_into().unwrap()) as i64
                    };
                    out.push((raw + base_vertex as i64).max(0) as u32);
                }
                out
            } else {
                (first..first + count).collect()
            };

            let textures_snap = st.textures.clone();
            let samplers_snap = st.samplers.clone();

            for target in targets {
                let (tw, th, mut pixels, mut depth) = match target {
                    GpuTarget::Canvas(cid) => {
                        let pic = canvas(rt, cid)?;
                        let w = pic.width;
                        let h = pic.height;
                        let cnt = (w as usize) * (h as usize);
                        let db = st.canvas_depths.entry(cid).or_default();
                        if db.len() != cnt {
                            db.resize(cnt, 1.0);
                        }
                        (w, h, std::mem::take(&mut pic.pixels), std::mem::take(db))
                    }
                    GpuTarget::Texture(tid) => {
                        let tex = st
                            .textures
                            .get(&tid)
                            .ok_or_else(|| err("Missing target texture"))?;
                        let w = tex.width;
                        let h = tex.height;
                        let cnt = (w as usize) * (h as usize);
                        let px: Vec<Rgba> = tex
                            .pixels
                            .iter()
                            .map(|p| Rgba::new(p[0], p[1], p[2], p[3]))
                            .collect();
                        let db = st.texture_depths.entry(tid).or_default();
                        if db.len() != cnt {
                            db.resize(cnt, 1.0);
                        }
                        (w, h, px, std::mem::take(db))
                    }
                };

                let cfg = RasterConfig {
                    viewport: viewport.unwrap_or([0.0, 0.0, tw as f64, th as f64]),
                    y_flip_gl: false,
                    scissor,
                    depth_test: pipeline.depth_test,
                    depth_write: pipeline.depth_write,
                    depth_func: pipeline.depth_func,
                    cull_face: pipeline.cull_face,
                    front_cw: pipeline.front_cw,
                    blend: pipeline.blend,
                    color_mask: [true; 4],
                };

                let draw_res = (|| -> EvalResult<()> {
                    let mut surface = TargetSurface {
                        width: tw,
                        height: th,
                        pixels: &mut pixels,
                        depth: &mut depth,
                    };
                    for inst in first_instance..first_instance + instances {
                        let mut verts = Vec::with_capacity(vertex_indices.len());
                        for &vi in &vertex_indices {
                            rt.tick_budget()?;
                            let mut locs = BTreeMap::new();
                            for (slot, layout) in pipeline.vertex_buffers.iter().enumerate() {
                                if let Some((buf_rc, buf_off)) = vertex_buffers.get(&(slot as u32)) {
                                    let bytes = buf_rc.borrow();
                                    let step_idx = if layout.step_mode_instance {
                                        inst as usize
                                    } else {
                                        vi as usize
                                    };
                                    let row_base = buf_off + step_idx * layout.array_stride;
                                    for attr in &layout.attributes {
                                        locs.insert(
                                            attr.shader_location,
                                            read_gpu_vertex_attr(
                                                &bytes,
                                                row_base + attr.offset,
                                                &attr.format,
                                            ),
                                        );
                                    }
                                }
                            }
                            let (clip, varyings) = eval_wgsl_vertex(
                                &pipeline.vs_module,
                                vs_entry,
                                vi,
                                inst,
                                &locs,
                                &resources,
                                &textures_snap,
                                &samplers_snap,
                            )
                            .map_err(err)?;
                            verts.push(ClipVertex {
                                clip,
                                varyings,
                                point_size: 1.0,
                            });
                        }

                        let shade = |fc: [f32; 4], front: bool, varyings: &BTreeMap<u32, Val>| {
                            if let Some((fm, fe)) = fs_pair {
                                eval_wgsl_fragment(
                                    fm,
                                    fe,
                                    fc,
                                    front,
                                    varyings,
                                    &resources,
                                    &textures_snap,
                                    &samplers_snap,
                                )
                            } else {
                                Ok(Some([1.0, 1.0, 1.0, 1.0]))
                            }
                        };

                        match pipeline.topology.as_str() {
                            "point-list" => {
                                for v in &verts {
                                    rt.tick_budget()?;
                                    rasterize_point(&mut surface, v, &cfg, shade).map_err(err)?;
                                }
                            }
                            "line-list" => {
                                for pair in verts.chunks_exact(2) {
                                    rt.tick_budget()?;
                                    rasterize_line(&mut surface, &pair[0], &pair[1], &cfg, shade)
                                        .map_err(err)?;
                                }
                            }
                            "line-strip" => {
                                for pair in verts.windows(2) {
                                    rt.tick_budget()?;
                                    rasterize_line(&mut surface, &pair[0], &pair[1], &cfg, shade)
                                        .map_err(err)?;
                                }
                            }
                            "triangle-strip" => {
                                for (i, tri) in verts.windows(3).enumerate() {
                                    rt.tick_budget()?;
                                    let ordered = if i % 2 == 0 {
                                        [&tri[0], &tri[1], &tri[2]]
                                    } else {
                                        [&tri[1], &tri[0], &tri[2]]
                                    };
                                    rasterize_triangle(&mut surface, ordered, &cfg, shade)
                                        .map_err(err)?;
                                }
                            }
                            _ => {
                                for tri in verts.chunks_exact(3) {
                                    rt.tick_budget()?;
                                    rasterize_triangle(
                                        &mut surface,
                                        [&tri[0], &tri[1], &tri[2]],
                                        &cfg,
                                        shade,
                                    )
                                    .map_err(err)?;
                                }
                            }
                        }
                    }
                    Ok(())
                })();

                match target {
                    GpuTarget::Canvas(cid) => {
                        if let Ok(pic) = canvas(rt, cid) {
                            pic.pixels = pixels;
                        }
                        st.canvas_depths.insert(cid, depth);
                    }
                    GpuTarget::Texture(tid) => {
                        if let Some(tex) = st.textures.get_mut(&tid) {
                            tex.pixels = pixels.into_iter().map(|p| [p.r, p.g, p.b, p.a]).collect();
                        }
                        st.texture_depths.insert(tid, depth);
                    }
                }
                draw_res?;
            }
        }
    }
    Ok(())
}
