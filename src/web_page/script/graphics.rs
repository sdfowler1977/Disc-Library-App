//! CPU canvas back ends. GL state applies immediately. GPU passes record
//! commands until the matching queue submits the completed encoder.
use super::*;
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
fn canvas(
    rt: &mut Runtime,
    id: NodeId,
) -> EvalResult<&mut crate::web_page::script::canvas::Canvas2dContext> {
    rt.arena
        .nodes
        .get_mut(id.0)
        .and_then(|n| n.canvas.as_mut())
        .ok_or_else(|| err("Canvas unavailable"))
}
fn clear(rt: &mut Runtime, id: NodeId, c: Color) -> EvalResult {
    canvas(rt, id)?.clear_color(c).map_err(err)?;
    Ok(V::Undefined)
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
    attribute: Option<(V, usize, usize)>,
    enabled: bool,
}

// Parse numeric vector constructors for constant fragment output.
fn vector(src: &str) -> Option<Color> {
    let (_, rhs) = src.split_once("vec4")?;
    let (_, args) = rhs.split_once('(')?;
    let (args, _) = args.split_once(')')?;
    let nums = args
        .split(',')
        .map(|x| x.trim().trim_end_matches('f').parse::<f64>())
        .collect::<Result<Vec<_>, _>>()
        .ok()?;
    rgba(if nums.len() == 1 {
        [nums[0]; 4]
    } else {
        nums.try_into().ok()?
    })
    .ok()
}
fn fragment(src: &str) -> Option<Color> {
    let expr = src
        .split_once("gl_FragColor")
        .or_else(|| src.rsplit_once('}').and_then(|(s, _)| s.rsplit_once('=')))?
        .1;
    vector(expr)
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
                "viewport" => gl.viewport = std::array::from_fn(val),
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
                "shaderSource" => set(&first, "source", arg(a, 1)),
                "compileShader" => {
                    let src = rt.to_string_val(&get(&first, "source"));
                    let ok = src.contains("void main")
                        && match to_number(&get(&first, "kind")) as u32 {
                            35633 => src.contains("gl_Position") && src.contains("vec4"),
                            35632 => fragment(&src).is_some(),
                            _ => false,
                        };
                    set(&first, "compiled", V::Bool(ok));
                }
                "getShaderParameter" => return Ok(V::Bool(is_truthy(&get(&first, "compiled")))),
                "getShaderInfoLog" | "getProgramInfoLog" => {
                    return Ok(string(if is_truthy(&get(&first, "compiled")) {
                        ""
                    } else {
                        "Expected position input and constant fragment color"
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
                "linkProgram" => set(
                    &first,
                    "compiled",
                    V::Bool(
                        ["vertex", "fragment"]
                            .iter()
                            .all(|k| is_truthy(&get(&get(&first, k), "compiled"))),
                    ),
                ),
                "getProgramParameter" => return Ok(V::Bool(is_truthy(&get(&first, "compiled")))),
                "useProgram" => {
                    if !is_truthy(&get(&first, "compiled")) {
                        return Err(err("Unlinked GL program"));
                    }
                    gl.program = Some(first);
                }
                "getAttribLocation" => {
                    let src = rt.to_string_val(&get(&get(&first, "vertex"), "source"));
                    let name = rt.to_string_val(&arg(a, 1));
                    return Ok(V::Number(
                        if src
                            .split(|c: char| !c.is_alphanumeric() && c != '_')
                            .any(|v| v == name)
                        {
                            0.
                        } else {
                            -1.
                        },
                    ));
                }
                "enableVertexAttribArray" => gl.enabled = val(0) == 0.,
                "vertexAttribPointer" => {
                    if val(0) != 0. || val(2) != 5126. || !(2..=4).contains(&(val(1) as usize)) {
                        return Err(err("Expected float position attribute"));
                    }
                    let buffer = gl.buffer.clone().ok_or_else(|| err("No bound buffer"))?;
                    let stride = if val(4) == 0. {
                        val(1) as usize
                    } else {
                        val(4) as usize / 4
                    };
                    gl.attribute = Some((buffer, stride, val(5) as usize / 4));
                }
                "drawArrays" => {
                    let program = gl
                        .program
                        .as_ref()
                        .ok_or_else(|| err("No current GL program"))?;
                    let c = fragment(&rt.to_string_val(&get(&get(program, "fragment"), "source")))
                        .ok_or_else(|| err("Unsupported fragment expression"))?;
                    let (buffer, stride, offset) = gl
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
                        let index = i
                            .checked_add(start)
                            .and_then(|v| v.checked_mul(*stride))
                            .and_then(|v| v.checked_add(*offset))
                            .filter(|&v| v < data.len() - 1)
                            .ok_or_else(|| err("Vertex outside array"))?;
                        vertices.push([
                            x + (to_number(&data[index]) + 1.) * width / 2.,
                            h as f64 - y - (to_number(&data[index + 1]) + 1.) * height / 2.,
                        ]);
                    }
                    for tri in vertices.windows(3).step_by(if mode == 4 { 3 } else { 1 }) {
                        rt.tick_budget()?;
                        canvas(rt, id)?.triangle([tri[0], tri[1], tri[2]], c);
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
                    let pic = canvas(rt, id)?.to_picture();
                    for row in 0..rh {
                        for col in 0..rw {
                            let c = pic
                                .as_ref()
                                .map(|p| p.pixels[((h - 1 - y - row) * w + x + col) as usize])
                                .map(|p| [p.r, p.g, p.b, p.a])
                                .unwrap_or([0; 4]);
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

// A vertex-indexed triangle list with literal coordinates and a constant
// fragment return is sufficient for solid fills without a vertex buffer.
// Reject other expressions rather than substituting default geometry.
fn shader_stage(source: &str, stage: &str, entry: &V) -> Option<String> {
    let compact: String = source
        .lines()
        .map(|line| line.split("//").next().unwrap_or_default())
        .flat_map(str::chars)
        .filter(|c| !c.is_whitespace())
        .collect();
    let body = compact.split_once(stage)?.1.split_once("fn")?.1;
    if let V::String(name) = entry {
        if body.split_once('(')?.0 != name {
            return None;
        }
    }
    Some(body.split_once('{')?.1.split_once('}')?.0.to_string())
}

fn pipeline(desc: &V) -> EvalResult {
    let stage = |name: &str, attr: &str| {
        let config = get(desc, name);
        let V::String(code) = get(&get(&config, "module"), "code") else {
            return Err(err("Missing shader module"));
        };
        shader_stage(&code, attr, &get(&config, "entryPoint"))
            .ok_or_else(|| err("Missing shader entry point"))
    };
    let vertex = stage("vertex", "@vertex")?;
    let fragment = stage("fragment", "@fragment")?;
    let output = fragment
        .strip_prefix("return")
        .filter(|v| v.starts_with("vec4") && v.ends_with(");"))
        .ok_or_else(|| err("Expected a constant fragment result"))?;
    let color = vector(output).ok_or_else(|| err("Invalid fragment vector"))?;
    let (positions, position) = vertex
        .split_once("return")
        .ok_or_else(|| err("Missing position return"))?;
    if !position.starts_with("vec4") || !position.contains('[') || !position.ends_with(");") {
        return Err(err("Expected an indexed vertex position"));
    }
    let positions = positions
        .replace("vec2<f32>(", "vec2(")
        .replace("vec2f(", "vec2(");
    let mut vertices = Vec::new();
    for pair in positions.split("vec2(").skip(1) {
        let pair = pair
            .split_once(')')
            .and_then(|(p, _)| p.split_once(','))
            .ok_or_else(|| err("Invalid vertex pair"))?;
        for value in [pair.0, pair.1] {
            let n = value
                .trim_end_matches('f')
                .parse::<f64>()
                .ok()
                .filter(|n| n.is_finite())
                .ok_or_else(|| err("Expected literal vertex coordinates"))?;
            vertices.push(V::Number(n));
        }
    }
    if vertices.is_empty() {
        return Err(err("Missing position array"));
    }
    let p = object();
    set(&p, "positions", array(vertices));
    set(
        &p,
        "color",
        array(color.map(|v| V::Number(v as f64 / 255.)).to_vec()),
    );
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
                        let (w, h) = canvas(rt, id)?.dimensions();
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
            if let Some(triangle) = points {
                canvas(rt, id)?.triangle(triangle, c);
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
                    set(
                        &op,
                        "clearValue",
                        array(bytes.map(|v| V::Number(v as f64 / 255.)).to_vec()),
                    );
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
