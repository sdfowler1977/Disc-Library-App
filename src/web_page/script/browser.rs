//! Host objects for the page interpreter. Handles belong to a single render.
use super::*;
use JsValue as V;
#[path = "database.rs"]
mod database;
#[path = "graphics.rs"]
mod graphics;
#[path = "peers.rs"]
mod peers;

#[derive(Default)]
pub(super) struct Realm {
    contexts: BTreeMap<NodeId, (String, V)>,
    worker: Option<(String, Box<Runtime>)>,
    peers: Vec<peers::Peer>,
}
fn err(s: impl Into<String>) -> EvalSignal {
    EvalSignal::Throw(V::String(s.into()))
}
fn string(s: impl Into<String>) -> V {
    V::String(s.into())
}
fn object() -> V {
    V::Object(Rc::new(RefCell::new(JsObject::new())))
}
fn array(v: Vec<V>) -> V {
    V::Array(Rc::new(RefCell::new(v)))
}
fn set(o: &V, name: &str, v: V) {
    if let V::Object(o) = o {
        o.borrow_mut().set(name.into(), v);
    }
}
fn get(o: &V, name: &str) -> V {
    if let V::Object(o) = o {
        return o.borrow().get(name).unwrap_or(V::Undefined);
    }
    V::Undefined
}
fn arg(a: &[V], i: usize) -> V {
    a.get(i).cloned().unwrap_or(V::Undefined)
}
fn number(a: &[V], i: usize) -> f64 {
    to_number(&arg(a, i))
}
fn host(name: &str, func: impl Fn(&mut Runtime, &V, &[V]) -> EvalResult + 'static) -> V {
    V::Function(Rc::new(JsFunction::Native {
        _name: name.into(),
        kind: NativeFn::Host(Rc::new(func)),
    }))
}
fn method(o: &V, name: &str, func: impl Fn(&mut Runtime, &V, &[V]) -> EvalResult + 'static) {
    set(o, name, host(name, func))
}
fn promise(v: V) -> V {
    V::Promise(Rc::new(RefCell::new(PromiseState::Fulfilled(v))))
}
fn rejected(e: impl Into<String>) -> V {
    V::Promise(Rc::new(RefCell::new(PromiseState::Rejected(string(e)))))
}
pub(super) fn settled(v: V) -> EvalResult {
    if let V::Promise(p) = v {
        return match &*p.borrow() {
            PromiseState::Fulfilled(value) => Ok(value.clone()),
            PromiseState::Rejected(e) => Err(EvalSignal::Throw(e.clone())),
            _ => Err(err("Promise has not settled")),
        };
    }
    Ok(v)
}
fn event(rt: &mut Runtime, target: &V, kind: &str, ev: V) -> EvalResult {
    set(&ev, "type", string(kind));
    set(&ev, "target", target.clone());
    let cb = get(target, &format!("on{kind}"));
    if matches!(cb, V::Function(_)) {
        rt.call_value(&cb, target, &[ev])?;
    }
    Ok(V::Undefined)
}
fn defer(rt: &mut Runtime, f: impl Fn(&mut Runtime) -> EvalResult + 'static) {
    rt.microtasks
        .push((host("event", move |rt, _, _| f(rt)), vec![]));
}
fn global(rt: &mut Runtime, name: &str, v: V) {
    rt.global_env
        .borrow_mut()
        .vars
        .insert(name.into(), v.clone());
    rt.window_obj.borrow_mut().set(name.into(), v);
}
pub(super) fn install(rt: &mut Runtime) {
    let nav = get(&V::Object(rt.window_obj.clone()), "navigator");
    set(&nav, "gpu", graphics::gpu());
    let workers = object();
    method(&workers, "register", register);
    set(&nav, "serviceWorker", workers);
    global(rt, "indexedDB", database::factory());
    global(
        rt,
        "RTCPeerConnection",
        host("RTCPeerConnection", peers::connection),
    );
    global(
        rt,
        "Response",
        host("Response", |rt, _, a| {
            let body = rt.to_string_val(&arg(a, 0));
            let status = match get(&arg(a, 1), "status") {
                V::Number(n) => n,
                _ => 200.,
            };
            if !(200.0..600.0).contains(&status) {
                return Err(err("Invalid response status"));
            }
            let o = object();
            set(&o, "ok", V::Bool(status < 300.));
            set(&o, "status", V::Number(status));
            for (name, kind) in [
                ("text", NativeFn::ResponseText(body.clone())),
                ("json", NativeFn::ResponseJson(body)),
            ] {
                set(
                    &o,
                    name,
                    V::Function(Rc::new(JsFunction::Native {
                        _name: name.into(),
                        kind,
                    })),
                );
            }
            Ok(o)
        }),
    );
    for name in ["Float32Array", "Uint8Array", "Uint16Array", "Uint32Array"] {
        global(
            rt,
            name,
            host(name, move |rt, _, a| {
                let input = arg(a, 0);
                if let V::Number(n) = input {
                    if !n.is_finite() || n < 0. {
                        return Err(err("Invalid typed array length"));
                    }
                    let len = n as usize;
                    rt.check_iterable_allocation(len, name)?;
                    let mut values = Vec::new();
                    values
                        .try_reserve_exact(len)
                        .map_err(|e| err(e.to_string()))?;
                    values.resize(len, V::Number(0.));
                    return Ok(array(values));
                }
                let values = rt.value_to_iterable(&input)?;
                Ok(array(
                    values
                        .iter()
                        .map(|v| {
                            let num = to_number(v);
                            V::Number(match name {
                                "Float32Array" => num as f32 as f64,
                                "Uint8Array" => num as i64 as u8 as f64,
                                "Uint16Array" => num as i64 as u16 as f64,
                                _ => num as i64 as u32 as f64,
                            })
                        })
                        .collect(),
                ))
            }),
        );
    }
}

pub(super) fn context(rt: &mut Runtime, id: NodeId, kind: &str) -> EvalResult {
    let kind = if kind == "experimental-webgl" {
        "webgl"
    } else {
        kind
    };
    if let Some((existing, ctx)) = rt.browser.contexts.get(&id) {
        return Ok(if existing == kind {
            ctx.clone()
        } else {
            V::Null
        });
    }
    if !matches!(kind, "2d" | "webgl" | "webgl2" | "webgpu")
        || !rt.arena.ensure_canvas(id, kind == "2d").map_err(err)?
    {
        return Ok(V::Null);
    }
    let ctx = match kind {
        "2d" => V::Canvas2d(id),
        "webgpu" => graphics::gpu_context(id),
        _ => graphics::gl(rt, id),
    };
    rt.browser.contexts.insert(id, (kind.into(), ctx.clone()));
    Ok(ctx)
}

fn register(rt: &mut Runtime, container: &V, a: &[V]) -> EvalResult {
    let url = resolve_reference(&rt.base_url, &rt.to_string_val(&arg(a, 0)));
    let remote = crate::web_page::network::remote(&rt.base_url);
    if remote != crate::web_page::network::remote(&url)
        || url.to_ascii_lowercase().starts_with("data:")
        || (remote && !url.to_ascii_lowercase().starts_with("https://"))
    {
        return Ok(rejected("Worker requires a same-origin secure script"));
    }
    let src = match child_resource_with_limits(&rt.base_url, &url, &rt.limits)
        .and_then(|b| String::from_utf8(b).map_err(|e| e.to_string()))
    {
        Ok(v) => v,
        Err(e) => return Ok(rejected(e)),
    };
    let normalize = |s: &str| s.replace('\\', "/").replace("/./", "/");
    let url = normalize(&url);
    let dir = url
        .rsplit_once('/')
        .map_or(String::new(), |(p, _)| format!("{p}/"));
    let scope = match get(&arg(a, 1), "scope") {
        V::String(s) => normalize(&resolve_reference(&rt.base_url, &s)),
        _ => dir.clone(),
    };
    if !scope.starts_with(&dir) || scope.split('/').any(|p| p == "..") {
        return Ok(rejected("Worker scope outside script directory"));
    }
    let arena = DomArena::from_document(&crate::web_page::parse_html(""));
    let mut worker = Runtime::new(
        arena,
        url.clone(),
        rt.viewport_width,
        rt.viewport_height,
        rt.fps,
        rt.limits,
        rt.max_ops,
        rt.timeout,
    );
    worker.started = rt.started;
    worker.ops = rt.ops;
    let this = V::Object(worker.window_obj.clone());
    for key in ["window", "document", "navigator", "RTCPeerConnection"] {
        worker.window_obj.borrow_mut().props.remove(key);
        worker.global_env.borrow_mut().vars.remove(key);
    }
    global(&mut worker, "self", this.clone());
    global(
        &mut worker,
        "skipWaiting",
        host("skipWaiting", |_, _, _| Ok(promise(V::Undefined))),
    );
    let clients = object();
    method(&clients, "claim", |_, _, _| Ok(promise(V::Undefined)));
    global(&mut worker, "clients", clients);
    let result = worker.eval_script(&src);
    rt.ops = worker.ops;
    if let Err(e) = result {
        return Ok(rejected(e));
    }
    for kind in ["install", "activate"] {
        let ev = object();
        method(&ev, "waitUntil", |_, _, a| settled(arg(a, 0)));
        if let Err(e) = dispatch(&mut worker, kind, ev) {
            rt.ops = worker.ops;
            return Err(e);
        }
    }
    rt.ops = worker.ops;
    let reg = object();
    let active = object();
    set(&active, "scriptURL", string(url));
    set(&active, "state", string("activated"));
    set(&reg, "active", active.clone());
    set(&reg, "scope", string(&scope));
    let registered_scope = scope.clone();
    method(&reg, "unregister", move |rt, _, _| {
        let registered = rt
            .browser
            .worker
            .as_ref()
            .is_some_and(|(s, _)| *s == registered_scope);
        if registered {
            rt.browser.worker = None;
            let nav = get(&V::Object(rt.window_obj.clone()), "navigator");
            let workers = get(&nav, "serviceWorker");
            set(&workers, "controller", V::Null);
            set(&workers, "ready", V::Undefined);
        }
        Ok(promise(V::Bool(registered)))
    });
    if normalize(&rt.base_url).starts_with(&scope) {
        set(container, "controller", active);
    }
    set(container, "ready", promise(reg.clone()));
    rt.browser.worker = Some((scope, Box::new(worker)));
    Ok(promise(reg))
}
fn dispatch(worker: &mut Runtime, kind: &str, ev: V) -> EvalResult {
    let this = V::Object(worker.window_obj.clone());
    event(worker, &this, kind, ev.clone())?;
    let handlers = worker
        .listeners
        .get(&(EventTargetKey::Window, kind.into()))
        .cloned()
        .unwrap_or_default();
    for cb in handlers {
        worker.call_value(&cb, &this, std::slice::from_ref(&ev))?;
    }
    worker.drain_microtasks().map_err(err)?;
    Ok(V::Undefined)
}
pub(super) fn intercept(rt: &mut Runtime, url: &str) -> EvalResult<Option<V>> {
    let Some((scope, worker)) = rt.browser.worker.as_mut() else {
        return Ok(None);
    };
    if !rt.base_url.replace('\\', "/").starts_with(scope.as_str())
        || !url.replace('\\', "/").starts_with(scope.as_str())
    {
        return Ok(None);
    }
    let ev = object();
    let req = object();
    set(&req, "url", string(url));
    set(&req, "method", string("GET"));
    set(&ev, "request", req);
    let result = Rc::new(RefCell::new(None));
    let slot = result.clone();
    method(&ev, "respondWith", move |_, _, a| {
        if slot.borrow().is_some() {
            return Err(err("Response already supplied"));
        }
        let response = settled(arg(a, 0))?;
        if !matches!(get(&response, "text"), V::Function(_)) {
            return Err(err("Worker did not supply a response"));
        }
        *slot.borrow_mut() = Some(promise(response));
        Ok(V::Undefined)
    });
    worker.ops = rt.ops;
    let outcome = dispatch(worker, "fetch", ev);
    rt.ops = worker.ops;
    outcome?;
    let response = result.borrow_mut().take();
    Ok(response)
}
