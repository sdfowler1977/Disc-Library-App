//! CPU canvas back ends. GL state applies immediately. GPU passes record
//! commands until the matching queue submits the completed encoder.
use super::*;
use crate::web_page::{Picture, Rgba};
#[path = "shader.rs"]
mod shader;

type Color = [u8; 4];
fn rgba(c: [f64; 4]) -> EvalResult<Color> {
    if !c.iter().all(|v| v.is_finite()) {
        return Err(err("Invalid color components"));
    }
    Ok(c.map(|v| (v.clamp(0., 1.) * 255.).round() as u8))
}
fn color(o: &V) -> EvalResult<Color> {
    if let V::Array(a) = o {
        return rgba(std::array::from_fn(|i| number(&a.borrow(), i)));
    }
    rgba(["r", "g", "b", "a"].map(|k| to_number(&get(o, k))))
}
fn color_value(c: Color) -> V {
    array(c.map(|v| V::Number(v as f64 / 255.)).to_vec())
}
fn canvas(rt: &mut Runtime, id: NodeId) -> EvalResult<&mut Picture> {
    rt.arena
        .nodes
        .get_mut(id.0)
        .and_then(|n| n.canvas.as_mut())
        .and_then(|ctx| ctx.attachment())
        .ok_or_else(|| err("Canvas unavailable"))
}
fn clear(rt: &mut Runtime, id: NodeId, [r, g, b, a]: Color) -> EvalResult {
    canvas(rt, id)?.pixels.fill(Rgba::new(r, g, b, a));
    Ok(V::Undefined)
}

// Intersect each row of pixel centers with the three edges. Half-open spans
// give adjacent triangles consistent coverage, including shared strip edges.
fn triangle(
    target: &mut Picture,
    points: [[f64; 2]; 3],
    [r, g, b, a]: Color,
    viewport: Option<[f64; 4]>,
) {
    let width = target.width as usize;
    let height = target.height as f64;
    let [x, y, w, h] = viewport.unwrap_or([0., 0., width as f64, height]);
    let row =
        |v: f64| ((v.clamp(height - y - h, height - y) - 0.5).ceil() as usize).min(height as usize);
    let column = |v: f64| ((v.clamp(x, x + w) - 0.5).ceil() as usize).min(width);
    let rows = points.map(|[_, y]| row(y));
    for y in *rows.iter().min().unwrap()..*rows.iter().max().unwrap() {
        let center = y as f64 + 0.5;
        let mut left = width;
        let mut right = 0;
        for edge in 0..3 {
            let [x0, y0] = points[edge];
            let [x1, y1] = points[(edge + 1) % 3];
            if (y0 <= center) != (y1 <= center) {
                let x = column(x0 + (center - y0) * (x1 - x0) / (y1 - y0));
                left = left.min(x);
                right = right.max(x);
            }
        }
        if left < right {
            target.pixels[y * width + left..y * width + right].fill(Rgba::new(r, g, b, a));
        }
    }
}
fn sequence(o: V) -> EvalResult<Vec<V>> {
    if let V::Array(a) = o {
        Ok(a.borrow().clone())
    } else {
        Err(err("Expected a sequence"))
    }
}

#[derive(Default)]
struct Gl {
    clear: Color,
    viewport: [f64; 4],
    buffer: Option<V>,
    program: Option<V>,
    attribute: Option<(V, usize, usize, usize)>,
    enabled: bool,
}

pub(super) fn gl(rt: &mut Runtime, id: NodeId) -> V {
    let o = object();
    let (w, h) = rt.arena.nodes[id.0].canvas.as_ref().unwrap().dimensions();
    set(&o, "canvas", V::DomNode(id));
    set(&o, "drawingBufferWidth", V::Number(w.into()));
    set(&o, "drawingBufferHeight", V::Number(h.into()));
    for (k, n) in [
        ("COLOR_BUFFER_BIT", 16384),
        ("DEPTH_BUFFER_BIT", 256),
        ("STENCIL_BUFFER_BIT", 1024),
        ("ARRAY_BUFFER", 34962),
        ("STATIC_DRAW", 35044),
        ("FLOAT", 5126),
        ("TRIANGLES", 4),
        ("TRIANGLE_STRIP", 5),
        ("VERTEX_SHADER", 35633),
        ("FRAGMENT_SHADER", 35632),
        ("COMPILE_STATUS", 35713),
        ("LINK_STATUS", 35714),
        ("RGBA", 6408),
        ("UNSIGNED_BYTE", 5121),
    ] {
        set(&o, k, V::Number(n as f64))
    }
    let state = Rc::new(RefCell::new(Gl {
        viewport: [0., 0., w.into(), h.into()],
        ..Default::default()
    }));
    for op in [
        "clearColor",
        "clear",
        "viewport",
        "createBuffer",
        "bindBuffer",
        "bufferData",
        "createShader",
        "shaderSource",
        "compileShader",
        "getShaderParameter",
        "getShaderInfoLog",
        "createProgram",
        "attachShader",
        "linkProgram",
        "getProgramParameter",
        "getProgramInfoLog",
        "useProgram",
        "getAttribLocation",
        "enableVertexAttribArray",
        "vertexAttribPointer",
        "drawArrays",
        "readPixels",
    ] {
        let state = state.clone();
        method(&o, op, move |rt, _, a| {
            let mut gl = state.borrow_mut();
            let first = arg(a, 0);
            let val = |i| number(a, i);
            match op {
                "clearColor" => gl.clear = rgba(std::array::from_fn(val))?,
                "clear" => {
                    if val(0) as u32 & 16384 != 0 {
                        return clear(rt, id, gl.clear);
                    }
                }
                "viewport" => {
                    let viewport = std::array::from_fn(val);
                    if !viewport.iter().all(|v| v.is_finite())
                        || viewport[2] < 0.
                        || viewport[3] < 0.
                    {
                        return Err(err("Invalid GL viewport"));
                    }
                    gl.viewport = viewport;
                }
                "createBuffer" | "createProgram" => return Ok(object()),
                "bindBuffer" => {
                    if val(0) != 34962. {
                        return Err(err("Expected ARRAY_BUFFER"));
                    }
                    gl.buffer = Some(arg(a, 1));
                }
                "bufferData" => {
                    let buf = gl
                        .buffer
                        .as_ref()
                        .ok_or_else(|| err("Missing vertex buffer"))?;
                    set(buf, "vertices", array(sequence(arg(a, 1))?));
                }
                "createShader" => {
                    let s = object();
                    set(&s, "kind", first);
                    return Ok(s);
                }
                "shaderSource" => {
                    set(&first, "source", arg(a, 1));
                    set(&first, "compiled", V::Bool(false));
                }
                "compileShader" => {
                    let src = rt.to_string_val(&get(&first, "source"));
                    let compiled = match to_number(&get(&first, "kind")) as u32 {
                        35633 => shader::position(&src).map(|(name, size)| {
                            set(&first, "position", string(name));
                            set(&first, "components", V::Number(size as f64));
                        }),
                        35632 => shader::fragment(&src).map(|value| {
                            set(
                                &first,
                                "color",
                                array(value.map(|n| V::Number(n.into())).to_vec()),
                            );
                        }),
                        _ => None,
                    };
                    if compiled.is_none() {
                        rt.warnings.push("GL shaders require a pass-through position and a constant fragment color".into());
                    }
                    set(&first, "compiled", V::Bool(compiled.is_some()));
                }
                "getShaderParameter" => return Ok(V::Bool(is_truthy(&get(&first, "compiled")))),
                "getShaderInfoLog" | "getProgramInfoLog" => {
                    return Ok(string(if is_truthy(&get(&first, "compiled")) {
                        ""
                    } else {
                        "Expected a pass-through position and a constant fragment color"
                    }))
                }
                "attachShader" => {
                    let s = arg(a, 1);
                    set(
                        &first,
                        if to_number(&get(&s, "kind")) == 35633. {
                            "vertex"
                        } else {
                            "fragment"
                        },
                        s,
                    );
                }
                "linkProgram" => {
                    // Link the compiled values. Changes to the shader source
                    // cannot alter the running program without a new link.
                    let vertex = get(&first, "vertex");
                    let fragment = get(&first, "fragment");
                    let linked = is_truthy(&get(&vertex, "compiled"))
                        && is_truthy(&get(&fragment, "compiled"));
                    set(&first, "compiled", V::Bool(linked));
                    if linked {
                        set(&first, "position", get(&vertex, "position"));
                        set(&first, "components", get(&vertex, "components"));
                        set(&first, "color", get(&fragment, "color"));
                    }
                }
                "getProgramParameter" => return Ok(V::Bool(is_truthy(&get(&first, "compiled")))),
                "useProgram" => {
                    if !is_truthy(&get(&first, "compiled")) {
                        return Err(err("Unlinked GL program"));
                    }
                    gl.program = Some(first);
                }
                "getAttribLocation" => {
                    let found = is_truthy(&get(&first, "compiled"))
                        && strict_eq(&get(&first, "position"), &arg(a, 1));
                    return Ok(V::Number(if found { 0. } else { -1. }));
                }
                "enableVertexAttribArray" => gl.enabled = val(0) == 0.,
                "vertexAttribPointer" => {
                    if val(0) != 0.
                        || val(2) != 5126.
                        || !matches!(val(1), 2. | 3. | 4.)
                        || [val(4), val(5)].iter().any(|n| *n < 0. || n % 4. != 0.)
                    {
                        return Err(err("Expected float position attribute"));
                    }
                    let buffer = gl.buffer.clone().ok_or_else(|| err("No bound buffer"))?;
                    let stride = if val(4) == 0. {
                        val(1) as usize
                    } else {
                        val(4) as usize / 4
                    };
                    gl.attribute = Some((buffer, val(1) as usize, stride, val(5) as usize / 4));
                }
                "drawArrays" => {
                    let program = gl
                        .program
                        .as_ref()
                        .ok_or_else(|| err("No current GL program"))?;
                    let c = color(&get(program, "color"))?;
                    let components = to_number(&get(program, "components")) as usize;
                    let (buffer, size, stride, offset) = gl
                        .attribute
                        .as_ref()
                        .ok_or_else(|| err("No vertex attribute"))?;
                    let data = sequence(get(buffer, "vertices"))?;
                    let (mode, start, n) = (val(0) as usize, val(1) as usize, val(2) as usize);
                    if !gl.enabled || !matches!(mode, 4 | 5) || *stride < 2 || n > data.len() / 2 {
                        return Err(err("Invalid triangle array"));
                    }
                    let [x, y, width, height] = gl.viewport;
                    let mut vertices = Vec::new();
                    for i in 0..n {
                        let vertex = i
                            .checked_add(start)
                            .and_then(|v| v.checked_mul(*stride))
                            .and_then(|v| v.checked_add(*offset))
                            .and_then(|v| data.get(v..)?.get(..*size))
                            .ok_or_else(|| err("Vertex outside array"))?;
                        let coord = |i: usize| to_number(&vertex[i]);
                        let z = if components >= 3 && *size >= 3 {
                            coord(2)
                        } else {
                            0.
                        };
                        let w = if components == 4 && *size == 4 {
                            coord(3)
                        } else {
                            1.
                        };
                        if !w.is_finite() || w <= 0. || !(-w..=w).contains(&z) {
                            return Err(err("Unsupported depth or perspective clipping"));
                        }
                        let point = [
                            x + (coord(0) / w + 1.) * width / 2.,
                            h as f64 - y - (coord(1) / w + 1.) * height / 2.,
                        ];
                        if !point.iter().all(|v| v.is_finite()) {
                            return Err(err("Invalid vertex coordinates"));
                        }
                        vertices.push(point);
                    }
                    for tri in vertices.windows(3).step_by(if mode == 4 { 3 } else { 1 }) {
                        rt.tick_budget()?;
                        triangle(
                            canvas(rt, id)?,
                            [tri[0], tri[1], tri[2]],
                            c,
                            Some(gl.viewport),
                        );
                    }
                }
                "readPixels" => {
                    if val(4) != 6408. || val(5) != 5121. {
                        return Err(err("Expected RGBA bytes"));
                    }
                    let V::Array(dst) = arg(a, 6) else {
                        return Err(err("Missing pixel destination"));
                    };
                    let (x, y, rw, rh) =
                        (val(0) as u32, val(1) as u32, val(2) as u32, val(3) as u32);
                    let mut dst = dst.borrow_mut();
                    if x > w
                        || y > h
                        || rw > w - x
                        || rh > h - y
                        || rw as usize * rh as usize > dst.len() / 4
                    {
                        return Err(err("Invalid read rectangle"));
                    }
                    let pic = canvas(rt, id)?;
                    for row in 0..rh {
                        for col in 0..rw {
                            let p = pic.sample(x + col, h - 1 - y - row);
                            let c = [p.r, p.g, p.b, p.a];
                            for (i, v) in c.into_iter().enumerate() {
                                dst[4 * (row * rw + col) as usize + i] = V::Number(v.into());
                            }
                        }
                    }
                }
                _ => unreachable!(),
            }
            Ok(V::Undefined)
        });
    }
    o
}

pub(super) fn gpu_context(id: NodeId) -> V {
    let ctx = object();
    set(&ctx, "canvas", V::DomNode(id));
    method(&ctx, "configure", |_, this, a| {
        let config = arg(a, 0);
        if !matches!(get(&config,"format"),V::String(s) if matches!(s.as_str(),"bgra8unorm"|"rgba8unorm"))
            || !matches!(get(&get(&config, "device"), "queue"), V::Object(_))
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
pub(super) fn gpu() -> V {
    let g = object();
    method(&g, "getPreferredCanvasFormat", |_, _, _| {
        Ok(string("bgra8unorm"))
    });
    method(&g, "requestAdapter", |_, _, _| {
        let adapter = object();
        set(&adapter, "isFallbackAdapter", V::Bool(true));
        method(&adapter, "requestDevice", |_, _, _| Ok(promise(device())));
        Ok(promise(adapter))
    });
    g
}

fn pipeline(desc: &V) -> EvalResult {
    let stage = |name: &str| {
        let config = get(desc, name);
        let V::String(code) = get(&get(&config, "module"), "code") else {
            return Err(err("Missing shader module"));
        };
        let entry = match get(&config, "entryPoint") {
            V::String(name) => Some(name),
            V::Undefined => None,
            _ => return Err(err("Invalid shader entry point")),
        };
        Ok((code, entry))
    };
    let (source, entry) = stage("vertex")?;
    let vertices = shader::gpu_positions(&source, entry.as_deref())
        .ok_or_else(|| err("Expected vertex-indexed literal positions"))?;
    let (source, entry) = stage("fragment")?;
    let value = shader::gpu_color(&source, entry.as_deref())
        .ok_or_else(|| err("Expected a constant fragment result"))?;
    let p = object();
    set(
        &p,
        "positions",
        array(vertices.into_iter().map(|n| V::Number(n.into())).collect()),
    );
    set(&p, "color", color_value(rgba(value.map(f64::from))?));
    Ok(p)
}

fn device() -> V {
    let d = object();
    let q = object();
    set(&d, "queue", q.clone());
    method(&d, "createShaderModule", |_, _, a| {
        let code = get(&arg(a, 0), "code");
        if !matches!(code, V::String(_)) {
            return Err(err("Expected shader source"));
        }
        let module = object();
        set(&module, "code", code);
        Ok(module)
    });
    method(&d, "createRenderPipeline", |_, _, a| pipeline(&arg(a, 0)));
    method(&q, "submit", |rt, _, a| {
        let buffers = sequence(arg(a, 0))?;
        let mut jobs = Vec::new();
        for buffer in &buffers {
            if is_truthy(&get(buffer, "submitted")) {
                return Err(err("Command buffer already submitted"));
            }
            for op in sequence(get(buffer, "commands"))? {
                let V::DomNode(id) = get(&op, "canvas") else {
                    return Err(err("Invalid attachment"));
                };
                let c = color(&get(&op, "clearValue"))?;
                let points = match get(&op, "points") {
                    V::Undefined => None,
                    vertices => {
                        let vertices = sequence(vertices)?;
                        if vertices.len() != 6 {
                            return Err(err("Invalid triangle"));
                        }
                        let target = canvas(rt, id)?;
                        let (w, h) = (target.width, target.height);
                        Some(std::array::from_fn(|i| {
                            [
                                (number(&vertices, i * 2) + 1.) * w as f64 / 2.,
                                (1. - number(&vertices, i * 2 + 1)) * h as f64 / 2.,
                            ]
                        }))
                    }
                };
                jobs.push((id, c, points));
            }
        }
        for (id, c, points) in jobs {
            rt.tick_budget()?;
            if let Some(points) = points {
                triangle(canvas(rt, id)?, points, c, None);
            } else {
                clear(rt, id, c)?;
            }
        }
        for buffer in buffers {
            set(&buffer, "submitted", V::Bool(true));
        }
        Ok(V::Undefined)
    });
    method(&q, "onSubmittedWorkDone", |_, _, _| {
        Ok(promise(V::Undefined))
    });
    method(&d, "createCommandEncoder", |_, _, _| {
        let encoder = object();
        let commands = array(Vec::new());
        let active = Rc::new(std::cell::Cell::new(false));
        let open = active.clone();
        let list = commands.clone();
        method(&encoder, "beginRenderPass", move |_, this, a| {
            if open.get() || is_truthy(&get(this, "finished")) {
                return Err(err("Encoder is not open"));
            }
            let mut ops = Vec::new();
            let mut targets = Vec::new();
            for attachment in sequence(get(&arg(a, 0), "colorAttachments"))? {
                let target = get(&get(&attachment, "view"), "canvas");
                if !matches!(target, V::DomNode(_)) {
                    return Err(err("Invalid color attachment"));
                }
                targets.push(target.clone());
                let load = get(&attachment, "loadOp");
                if matches!(&load,V::String(s) if s=="clear") {
                    let c = get(&attachment, "clearValue");
                    let bytes = color(&c)?;
                    let op = object();
                    set(&op, "canvas", target);
                    set(&op, "clearValue", color_value(bytes));
                    ops.push(op);
                } else if !matches!(load,V::String(s) if s=="load") {
                    return Err(err("Invalid attachment load operation"));
                }
            }
            open.set(true);
            let pass = object();
            let ops = Rc::new(RefCell::new(ops));
            let draws = ops.clone();
            method(&pass, "setPipeline", |_, this, a| {
                if is_truthy(&get(this, "ended")) {
                    return Err(err("Render pass ended"));
                }
                set(this, "pipeline", arg(a, 0));
                Ok(V::Undefined)
            });
            method(&pass, "draw", move |rt, this, a| {
                if is_truthy(&get(this, "ended")) {
                    return Err(err("Render pass ended"));
                }
                let pipeline = get(this, "pipeline");
                let vertices = sequence(get(&pipeline, "positions"))?;
                let first = (number(a, 2) as usize).saturating_mul(2);
                let count = (number(a, 0) as usize).saturating_mul(2);
                let range = vertices
                    .get(first..first.saturating_add(count))
                    .ok_or_else(|| err("Vertex range outside shader array"))?;
                for tri in range.chunks_exact(6) {
                    for target in &targets {
                        rt.tick_budget()?;
                        let op = object();
                        set(&op, "points", array(tri.to_vec()));
                        set(&op, "clearValue", get(&pipeline, "color"));
                        set(&op, "canvas", target.clone());
                        draws.borrow_mut().push(op);
                    }
                }
                Ok(V::Undefined)
            });
            let open = open.clone();
            let list = list.clone();
            method(&pass, "end", move |_, this, _| {
                if is_truthy(&get(this, "ended")) || !open.replace(false) {
                    return Err(err("Render pass is closed"));
                }
                set(this, "ended", V::Bool(true));
                if let V::Array(a) = &list {
                    a.borrow_mut().append(&mut ops.borrow_mut());
                }
                Ok(V::Undefined)
            });
            Ok(pass)
        });
        method(&encoder, "finish", move |_, this, _| {
            if active.get() || is_truthy(&get(this, "finished")) {
                return Err(err("Unfinished pass or closed encoder"));
            }
            set(this, "finished", V::Bool(true));
            let buffer = object();
            set(&buffer, "commands", commands.clone());
            Ok(buffer)
        });
        Ok(encoder)
    });
    d
}
