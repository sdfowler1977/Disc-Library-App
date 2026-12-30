//! Host objects for the page interpreter: Service Workers, Cache Storage,
//! Fetch Headers/Request/Response, TypedArrays/ArrayBuffer/DataView,
//! IndexedDB, WebGL/WebGPU, and WebRTC.
use super::*;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::cell::Cell;
use std::path::PathBuf;
use JsValue as V;

thread_local! {
    static IN_WORKER_INIT: Cell<bool> = const { Cell::new(false) };
}

#[path = "database.rs"]
mod database;
#[path = "graphics.rs"]
mod graphics;
#[path = "peers.rs"]
mod peers;

pub(super) struct WorkerEntry {
    scope: String,
    script_url: String,
    runtime: Box<Runtime>,
    registration: V,
    active_worker: V,
}

#[derive(Default)]
pub(super) struct Realm {
    contexts: BTreeMap<NodeId, (String, V)>,
    workers: Vec<WorkerEntry>,
    peers: Vec<peers::Peer>,
    target_listeners: BTreeMap<usize, Vec<(String, V)>>,
    is_worker: bool,
}

pub(super) fn err(s: impl Into<String>) -> EvalSignal {
    EvalSignal::Throw(V::String(s.into()))
}
pub(super) fn string(s: impl Into<String>) -> V {
    V::String(s.into())
}
pub(super) fn object() -> V {
    V::Object(Rc::new(RefCell::new(JsObject::new())))
}
pub(super) fn tagged_object(tag: &str) -> V {
    V::Object(Rc::new(RefCell::new(JsObject {
        props: BTreeMap::new(),
        proto: None,
        tag: Some(tag.into()),
    })))
}
pub(super) fn array(v: Vec<V>) -> V {
    V::Array(Rc::new(RefCell::new(v)))
}
pub(super) fn set(o: &V, name: &str, v: V) {
    if let V::Object(o) = o {
        o.borrow_mut().set(name.into(), v);
    }
}
pub(super) fn get(o: &V, name: &str) -> V {
    if let V::Object(o) = o {
        return o.borrow().get(name).unwrap_or(V::Undefined);
    }
    V::Undefined
}
pub(super) fn arg(a: &[V], i: usize) -> V {
    a.get(i).cloned().unwrap_or(V::Undefined)
}
pub(super) fn number(a: &[V], i: usize) -> f64 {
    to_number(&arg(a, i))
}
pub(super) fn host(
    name: &str,
    func: impl Fn(&mut Runtime, &V, &[V]) -> EvalResult + 'static,
) -> V {
    V::Function(Rc::new(JsFunction::Native {
        _name: name.into(),
        kind: NativeFn::Host(Rc::new(func)),
    }))
}
pub(super) fn host_ctor(
    name: &str,
    func: impl Fn(&mut Runtime, &V, &[V]) -> EvalResult + 'static,
    statics: Vec<(&str, V)>,
) -> V {
    let map = Rc::new(RefCell::new(JsObject::new()));
    for (k, v) in statics {
        map.borrow_mut().set(k.into(), v);
    }
    V::Function(Rc::new(JsFunction::Native {
        _name: name.into(),
        kind: NativeFn::HostCtor {
            func: Rc::new(func),
            statics: map,
        },
    }))
}
pub(super) fn method(
    o: &V,
    name: &str,
    func: impl Fn(&mut Runtime, &V, &[V]) -> EvalResult + 'static,
) {
    set(o, name, host(name, func))
}
pub(super) fn promise(v: V) -> V {
    V::Promise(Rc::new(RefCell::new(PromiseState::Fulfilled(v))))
}
pub(super) fn rejected(e: impl Into<String>) -> V {
    V::Promise(Rc::new(RefCell::new(PromiseState::Rejected(string(e)))))
}
pub(super) fn rejected_val(v: V) -> V {
    V::Promise(Rc::new(RefCell::new(PromiseState::Rejected(v))))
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

fn target_ptr(target: &V) -> Option<usize> {
    if let V::Object(o) = target {
        Some(Rc::as_ptr(o) as usize)
    } else {
        None
    }
}

pub(super) fn attach_event_target(target: &V) {
    method(target, "addEventListener", |rt, this, a| {
        let Some(ptr) = target_ptr(this) else {
            return Ok(V::Undefined);
        };
        let kind = rt.to_string_val(&arg(a, 0));
        let cb = arg(a, 1);
        if matches!(cb, V::Function(_)) {
            rt.browser
                .target_listeners
                .entry(ptr)
                .or_default()
                .push((kind, cb));
        }
        Ok(V::Undefined)
    });
    method(target, "removeEventListener", |rt, this, a| {
        let Some(ptr) = target_ptr(this) else {
            return Ok(V::Undefined);
        };
        let kind = rt.to_string_val(&arg(a, 0));
        let cb = arg(a, 1);
        if let Some(list) = rt.browser.target_listeners.get_mut(&ptr) {
            list.retain(|(k, f)| !(k == &kind && strict_eq(f, &cb)));
        }
        Ok(V::Undefined)
    });
    method(target, "dispatchEvent", |rt, this, a| {
        let ev = arg(a, 0);
        let kind = rt.to_string_val(&get(&ev, "type"));
        event(rt, this, &kind, ev)?;
        Ok(V::Bool(true))
    });
}

pub(super) fn event(rt: &mut Runtime, target: &V, kind: &str, ev: V) -> EvalResult {
    set(&ev, "type", string(kind));
    set(&ev, "target", target.clone());
    set(&ev, "currentTarget", target.clone());
    let cb = get(target, &format!("on{kind}"));
    if matches!(cb, V::Function(_)) {
        rt.call_value(&cb, target, std::slice::from_ref(&ev))?;
    }
    if let Some(ptr) = target_ptr(target) {
        let listeners: Vec<V> = rt
            .browser
            .target_listeners
            .get(&ptr)
            .map(|list| {
                list.iter()
                    .filter(|(k, _)| k == kind)
                    .map(|(_, f)| f.clone())
                    .collect()
            })
            .unwrap_or_default();
        for f in listeners {
            rt.call_value(&f, target, std::slice::from_ref(&ev))?;
        }
    }
    Ok(V::Undefined)
}

pub(super) fn defer(rt: &mut Runtime, f: impl Fn(&mut Runtime) -> EvalResult + 'static) {
    rt.microtasks
        .push((host("event", move |rt, _, _| f(rt)), vec![]));
}

pub(super) fn global(rt: &mut Runtime, name: &str, v: V) {
    rt.global_env
        .borrow_mut()
        .vars
        .insert(name.into(), v.clone());
    rt.window_obj.borrow_mut().set(name.into(), v);
}

// ---------------------------------------------------------------------------
// Headers, Request, Response
// ---------------------------------------------------------------------------

fn make_headers_map(rt: &Runtime, init: &V) -> BTreeMap<String, String> {
    let mut map = BTreeMap::new();
    match init {
        V::Object(o) => {
            if let Some(V::Object(inner)) = o.borrow().get("__headers") {
                for (k, v) in &inner.borrow().props {
                    map.insert(k.to_ascii_lowercase(), rt.to_string_val(v));
                }
            } else {
                for (k, v) in &o.borrow().props {
                    if !matches!(v, V::Function(_)) && !k.starts_with("__") {
                        map.insert(k.to_ascii_lowercase(), rt.to_string_val(v));
                    }
                }
            }
        }
        V::Array(pairs) => {
            for pair in pairs.borrow().iter() {
                if let V::Array(p) = pair {
                    let b = p.borrow();
                    if b.len() >= 2 {
                        map.insert(
                            rt.to_string_val(&b[0]).to_ascii_lowercase(),
                            rt.to_string_val(&b[1]),
                        );
                    }
                }
            }
        }
        _ => {}
    }
    map
}

fn build_headers(initial: BTreeMap<String, String>) -> V {
    let h = tagged_object("Headers");
    let store = Rc::new(RefCell::new(JsObject::new()));
    for (k, v) in initial {
        store.borrow_mut().set(k.to_ascii_lowercase(), string(v));
    }
    set(&h, "__headers", V::Object(store.clone()));
    let s = store.clone();
    method(&h, "get", move |rt, _, a| {
        let k = rt.to_string_val(&arg(a, 0)).to_ascii_lowercase();
        Ok(s.borrow().get(&k).unwrap_or(V::Null))
    });
    let s = store.clone();
    method(&h, "has", move |rt, _, a| {
        let k = rt.to_string_val(&arg(a, 0)).to_ascii_lowercase();
        Ok(V::Bool(s.borrow().props.contains_key(&k)))
    });
    let s = store.clone();
    method(&h, "set", move |rt, _, a| {
        let k = rt.to_string_val(&arg(a, 0)).to_ascii_lowercase();
        let v = rt.to_string_val(&arg(a, 1));
        s.borrow_mut().set(k, string(v));
        Ok(V::Undefined)
    });
    let s = store.clone();
    method(&h, "append", move |rt, _, a| {
        let k = rt.to_string_val(&arg(a, 0)).to_ascii_lowercase();
        let v = rt.to_string_val(&arg(a, 1));
        let mut b = s.borrow_mut();
        let next = match b.get(&k) {
            Some(V::String(prev)) => format!("{prev}, {v}"),
            _ => v,
        };
        b.set(k, string(next));
        Ok(V::Undefined)
    });
    let s = store.clone();
    method(&h, "delete", move |rt, _, a| {
        let k = rt.to_string_val(&arg(a, 0)).to_ascii_lowercase();
        s.borrow_mut().props.remove(&k);
        Ok(V::Undefined)
    });
    let s = store.clone();
    method(&h, "keys", move |_, _, _| {
        Ok(array(s.borrow().props.keys().map(string).collect()))
    });
    let s = store.clone();
    method(&h, "values", move |_, _, _| {
        Ok(array(s.borrow().props.values().cloned().collect()))
    });
    let s = store.clone();
    method(&h, "entries", move |_, _, _| {
        Ok(array(
            s.borrow()
                .props
                .iter()
                .map(|(k, v)| array(vec![string(k), v.clone()]))
                .collect(),
        ))
    });
    let s = store.clone();
    method(&h, "forEach", move |rt, this, a| {
        let cb = arg(a, 0);
        let pairs: Vec<(String, V)> = s
            .borrow()
            .props
            .iter()
            .map(|(k, v)| (k.clone(), v.clone()))
            .collect();
        for (k, v) in pairs {
            rt.call_value(&cb, this, &[v, string(k), this.clone()])?;
        }
        Ok(V::Undefined)
    });
    h
}

fn value_to_bytes(rt: &Runtime, v: &V) -> Vec<u8> {
    match v {
        V::Undefined | V::Null => Vec::new(),
        V::ArrayBuffer(buf) => buf.borrow().clone(),
        V::TypedArray {
            kind,
            buffer,
            byte_offset,
            length,
        } => {
            let bytes = buffer.borrow();
            let end = byte_offset.saturating_add(length.saturating_mul(kind.byte_size()));
            bytes.get(*byte_offset..end).unwrap_or(&[]).to_vec()
        }
        other => rt.to_string_val(other).into_bytes(),
    }
}

pub(super) fn make_response(
    bytes: Vec<u8>,
    status: u16,
    status_text: &str,
    url: &str,
    headers: Option<BTreeMap<String, String>>,
) -> V {
    let body = String::from_utf8_lossy(&bytes).to_string();
    let header_map = headers.unwrap_or_default();
    let o = tagged_object("Response");
    set(&o, "ok", V::Bool((200..300).contains(&status)));
    set(&o, "status", V::Number(status as f64));
    set(&o, "statusText", string(status_text));
    set(&o, "url", string(url));
    set(&o, "type", string("basic"));
    set(&o, "bodyUsed", V::Bool(false));
    set(&o, "headers", build_headers(header_map.clone()));
    set(&o, "__bodyBytes", V::ArrayBuffer(Rc::new(RefCell::new(bytes.clone()))));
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
    let b_ab = bytes.clone();
    method(&o, "arrayBuffer", move |_, this, _| {
        set(this, "bodyUsed", V::Bool(true));
        Ok(promise(V::ArrayBuffer(Rc::new(RefCell::new(b_ab.clone())))))
    });
    let st_text = status_text.to_string();
    let url_s = url.to_string();
    method(&o, "clone", move |_, _, _| {
        Ok(make_response(
            bytes.clone(),
            status,
            &st_text,
            &url_s,
            Some(header_map.clone()),
        ))
    });
    o
}

fn make_request(
    rt: &Runtime,
    url: String,
    method_name: String,
    headers: BTreeMap<String, String>,
    body_bytes: Vec<u8>,
) -> V {
    let _ = rt;
    let body_text = String::from_utf8_lossy(&body_bytes).to_string();
    let req = tagged_object("Request");
    set(&req, "url", string(&url));
    set(&req, "method", string(&method_name));
    set(&req, "headers", build_headers(headers.clone()));
    set(&req, "bodyUsed", V::Bool(false));
    set(&req, "__bodyBytes", V::ArrayBuffer(Rc::new(RefCell::new(body_bytes.clone()))));
    for (name, kind) in [
        ("text", NativeFn::ResponseText(body_text.clone())),
        ("json", NativeFn::ResponseJson(body_text)),
    ] {
        set(
            &req,
            name,
            V::Function(Rc::new(JsFunction::Native {
                _name: name.into(),
                kind,
            })),
        );
    }
    let b_ab = body_bytes.clone();
    method(&req, "arrayBuffer", move |_, this, _| {
        set(this, "bodyUsed", V::Bool(true));
        Ok(promise(V::ArrayBuffer(Rc::new(RefCell::new(b_ab.clone())))))
    });
    method(&req, "clone", move |rt, _, _| {
        Ok(make_request(
            rt,
            url.clone(),
            method_name.clone(),
            headers.clone(),
            body_bytes.clone(),
        ))
    });
    req
}

// ---------------------------------------------------------------------------
// Cache Storage API (`caches` + `Cache`)
// ---------------------------------------------------------------------------

#[derive(Clone, Serialize, Deserialize)]
struct CachedEntry {
    url: String,
    method: String,
    status: u16,
    status_text: String,
    headers: BTreeMap<String, String>,
    body_b64: String,
}

#[derive(Default, Clone, Serialize, Deserialize)]
struct CacheDisk {
    caches: BTreeMap<String, Vec<CachedEntry>>,
}

fn cache_path(rt: &Runtime) -> Result<PathBuf, String> {
    let origin = database::origin_key(rt)?;
    let hash = Sha256::digest(origin.as_bytes());
    Ok(database::storage_root().join(format!("caches-{hash:x}.json")))
}

fn read_caches(path: &PathBuf) -> Result<CacheDisk, String> {
    match std::fs::read(path) {
        Ok(bytes) => serde_json::from_slice(&bytes).map_err(|e| e.to_string()),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(CacheDisk::default()),
        Err(e) => Err(e.to_string()),
    }
}

fn write_caches(path: &PathBuf, disk: &CacheDisk) -> Result<(), String> {
    let text = serde_json::to_string(disk).map_err(|e| e.to_string())?;
    crate::render_queue::write_atomic(path, &text)
}

fn request_url_and_method(rt: &Runtime, v: &V) -> (String, String) {
    match v {
        V::Object(_) => {
            let raw = rt.to_string_val(&get(v, "url"));
            let url = resolve_reference(&rt.base_url, &raw);
            let m = match get(v, "method") {
                V::String(s) if !s.is_empty() => s.to_ascii_uppercase(),
                _ => "GET".into(),
            };
            (url, m)
        }
        other => (
            resolve_reference(&rt.base_url, &rt.to_string_val(other)),
            "GET".into(),
        ),
    }
}

fn entry_matches(entry: &CachedEntry, url: &str, method: &str, opts: &V) -> bool {
    let ignore_method = is_truthy(&get(opts, "ignoreMethod"));
    let ignore_search = is_truthy(&get(opts, "ignoreSearch"));
    if !ignore_method && entry.method != method {
        return false;
    }
    if ignore_search {
        fn strip_query(u: &str) -> &str {
            u.split('?').next().unwrap_or(u)
        }
        strip_query(&entry.url) == strip_query(url)
    } else {
        entry.url == url
    }
}

fn entry_to_response(entry: &CachedEntry) -> V {
    let bytes = base64::engine::general_purpose::STANDARD
        .decode(&entry.body_b64)
        .unwrap_or_default();
    make_response(
        bytes,
        entry.status,
        &entry.status_text,
        &entry.url,
        Some(entry.headers.clone()),
    )
}

fn make_cache_object(cache_name: String, path: PathBuf) -> V {
    let c = tagged_object("Cache");
    {
        let name = cache_name.clone();
        let path = path.clone();
        method(&c, "put", move |rt, _, a| {
            let (url, method_s) = request_url_and_method(rt, &arg(a, 0));
            if method_s != "GET" {
                return Ok(rejected("TypeError: Cache.put only supports GET requests"));
            }
            let resp = arg(a, 1);
            let status = match get(&resp, "status") {
                V::Number(n) => n as u16,
                _ => 200,
            };
            let status_text = match get(&resp, "statusText") {
                V::String(s) => s,
                _ => "OK".into(),
            };
            let headers = make_headers_map(rt, &get(&resp, "headers"));
            let bytes = match get(&resp, "__bodyBytes") {
                V::ArrayBuffer(buf) => buf.borrow().clone(),
                _ => {
                    let text_fn = get(&resp, "text");
                    if matches!(text_fn, V::Function(_)) {
                        match rt.call_value(&text_fn, &resp, &[]).and_then(settled) {
                            Ok(v) => rt.to_string_val(&v).into_bytes(),
                            Err(e) => {
                                return match e {
                                    EvalSignal::Throw(v) => Ok(rejected_val(v)),
                                    other => Err(other),
                                }
                            }
                        }
                    } else {
                        Vec::new()
                    }
                }
            };
            let mut disk = match read_caches(&path) {
                Ok(d) => d,
                Err(e) => return Ok(rejected(e)),
            };
            let bucket = disk.caches.entry(name.clone()).or_default();
            let entry = CachedEntry {
                url: url.clone(),
                method: method_s,
                status,
                status_text,
                headers,
                body_b64: base64::engine::general_purpose::STANDARD.encode(&bytes),
            };
            if let Some(slot) = bucket.iter_mut().find(|e| e.url == url) {
                *slot = entry;
            } else {
                bucket.push(entry);
            }
            if let Err(e) = write_caches(&path, &disk) {
                return Ok(rejected(e));
            }
            Ok(promise(V::Undefined))
        });
    }
    {
        let name = cache_name.clone();
        let path = path.clone();
        method(&c, "add", move |rt, this, a| {
            let req = arg(a, 0);
            let (url, _) = request_url_and_method(rt, &req);
            let res = match child_resource_with_limits(&rt.base_url, &url, &rt.limits) {
                Ok(bytes) => make_response(bytes, 200, "OK", &url, None),
                Err(e) => return Ok(rejected(e)),
            };
            let put_fn = get(this, "put");
            let _ = (&name, &path);
            rt.call_value(&put_fn, this, &[req, res])
        });
    }
    {
        method(&c, "addAll", move |rt, this, a| {
            let items = rt.value_to_iterable(&arg(a, 0))?;
            let add_fn = get(this, "add");
            for item in items {
                let p = rt.call_value(&add_fn, this, &[item])?;
                if let Err(e) = settled(p) {
                    return match e {
                        EvalSignal::Throw(v) => Ok(rejected_val(v)),
                        other => Err(other),
                    };
                }
            }
            Ok(promise(V::Undefined))
        });
    }
    {
        let name = cache_name.clone();
        let path = path.clone();
        method(&c, "match", move |rt, _, a| {
            let (url, method_s) = request_url_and_method(rt, &arg(a, 0));
            let opts = arg(a, 1);
            let disk = match read_caches(&path) {
                Ok(d) => d,
                Err(e) => return Ok(rejected(e)),
            };
            let found = disk
                .caches
                .get(&name)
                .and_then(|entries| {
                    entries
                        .iter()
                        .find(|e| entry_matches(e, &url, &method_s, &opts))
                })
                .map(entry_to_response)
                .unwrap_or(V::Undefined);
            Ok(promise(found))
        });
    }
    {
        let name = cache_name.clone();
        let path = path.clone();
        method(&c, "matchAll", move |rt, _, a| {
            let disk = match read_caches(&path) {
                Ok(d) => d,
                Err(e) => return Ok(rejected(e)),
            };
            let entries = disk.caches.get(&name).cloned().unwrap_or_default();
            let list: Vec<V> = if a.is_empty() || matches!(arg(a, 0), V::Undefined) {
                entries.iter().map(entry_to_response).collect()
            } else {
                let (url, method_s) = request_url_and_method(rt, &arg(a, 0));
                let opts = arg(a, 1);
                entries
                    .iter()
                    .filter(|e| entry_matches(e, &url, &method_s, &opts))
                    .map(entry_to_response)
                    .collect()
            };
            Ok(promise(array(list)))
        });
    }
    {
        let name = cache_name.clone();
        let path = path.clone();
        method(&c, "delete", move |rt, _, a| {
            let (url, method_s) = request_url_and_method(rt, &arg(a, 0));
            let opts = arg(a, 1);
            let mut disk = match read_caches(&path) {
                Ok(d) => d,
                Err(e) => return Ok(rejected(e)),
            };
            let removed = if let Some(entries) = disk.caches.get_mut(&name) {
                let before = entries.len();
                entries.retain(|e| !entry_matches(e, &url, &method_s, &opts));
                entries.len() < before
            } else {
                false
            };
            if removed {
                if let Err(e) = write_caches(&path, &disk) {
                    return Ok(rejected(e));
                }
            }
            Ok(promise(V::Bool(removed)))
        });
    }
    {
        let name = cache_name;
        let path = path;
        method(&c, "keys", move |rt, _, a| {
            let disk = match read_caches(&path) {
                Ok(d) => d,
                Err(e) => return Ok(rejected(e)),
            };
            let entries = disk.caches.get(&name).cloned().unwrap_or_default();
            let filtered: Vec<&CachedEntry> = if a.is_empty() || matches!(arg(a, 0), V::Undefined) {
                entries.iter().collect()
            } else {
                let (url, method_s) = request_url_and_method(rt, &arg(a, 0));
                let opts = arg(a, 1);
                entries
                    .iter()
                    .filter(|e| entry_matches(e, &url, &method_s, &opts))
                    .collect()
            };
            let reqs: Vec<V> = filtered
                .into_iter()
                .map(|e| make_request(rt, e.url.clone(), e.method.clone(), BTreeMap::new(), Vec::new()))
                .collect();
            Ok(promise(array(reqs)))
        });
    }
    c
}

fn caches_storage() -> V {
    let cs = tagged_object("CacheStorage");
    method(&cs, "open", |rt, _, a| {
        let name = rt.to_string_val(&arg(a, 0));
        let path = match cache_path(rt) {
            Ok(p) => p,
            Err(e) => return Ok(rejected(e)),
        };
        let mut disk = match read_caches(&path) {
            Ok(d) => d,
            Err(e) => return Ok(rejected(e)),
        };
        disk.caches.entry(name.clone()).or_default();
        if let Err(e) = write_caches(&path, &disk) {
            return Ok(rejected(e));
        }
        Ok(promise(make_cache_object(name, path)))
    });
    method(&cs, "has", |rt, _, a| {
        let name = rt.to_string_val(&arg(a, 0));
        let path = match cache_path(rt) {
            Ok(p) => p,
            Err(e) => return Ok(rejected(e)),
        };
        let disk = match read_caches(&path) {
            Ok(d) => d,
            Err(e) => return Ok(rejected(e)),
        };
        Ok(promise(V::Bool(disk.caches.contains_key(&name))))
    });
    method(&cs, "delete", |rt, _, a| {
        let name = rt.to_string_val(&arg(a, 0));
        let path = match cache_path(rt) {
            Ok(p) => p,
            Err(e) => return Ok(rejected(e)),
        };
        let mut disk = match read_caches(&path) {
            Ok(d) => d,
            Err(e) => return Ok(rejected(e)),
        };
        let removed = disk.caches.remove(&name).is_some();
        if removed {
            if let Err(e) = write_caches(&path, &disk) {
                return Ok(rejected(e));
            }
        }
        Ok(promise(V::Bool(removed)))
    });
    method(&cs, "keys", |rt, _, _| {
        let path = match cache_path(rt) {
            Ok(p) => p,
            Err(e) => return Ok(rejected(e)),
        };
        let disk = match read_caches(&path) {
            Ok(d) => d,
            Err(e) => return Ok(rejected(e)),
        };
        Ok(promise(array(disk.caches.keys().map(string).collect())))
    });
    method(&cs, "match", |rt, _, a| {
        let (url, method_s) = request_url_and_method(rt, &arg(a, 0));
        let opts = arg(a, 1);
        let cache_name = match get(&opts, "cacheName") {
            V::String(s) => Some(s),
            _ => None,
        };
        let path = match cache_path(rt) {
            Ok(p) => p,
            Err(e) => return Ok(rejected(e)),
        };
        let disk = match read_caches(&path) {
            Ok(d) => d,
            Err(e) => return Ok(rejected(e)),
        };
        let found = if let Some(cn) = cache_name {
            disk.caches.get(&cn).and_then(|entries| {
                entries
                    .iter()
                    .find(|e| entry_matches(e, &url, &method_s, &opts))
            })
        } else {
            disk.caches.values().find_map(|entries| {
                entries
                    .iter()
                    .find(|e| entry_matches(e, &url, &method_s, &opts))
            })
        };
        Ok(promise(found.map(entry_to_response).unwrap_or(V::Undefined)))
    });
    cs
}

// ---------------------------------------------------------------------------
// ArrayBuffer, DataView, and TypedArrays
// ---------------------------------------------------------------------------

fn install_binary_types(rt: &mut Runtime) {
    let ab_ctor = host_ctor(
        "ArrayBuffer",
        |rt, _, a| {
            let n = number(a, 0);
            if !n.is_finite() || n < 0.0 {
                return Err(rt.range_error("Invalid ArrayBuffer length".into()));
            }
            let len = n.trunc() as usize;
            rt.check_available_memory(len, "ArrayBuffer")?;
            let mut buf = Vec::new();
            buf.try_reserve_exact(len)
                .map_err(|e| rt.range_error(format!("ArrayBuffer allocation failed: {e}")))?;
            buf.resize(len, 0u8);
            Ok(V::ArrayBuffer(Rc::new(RefCell::new(buf))))
        },
        vec![(
            "isView",
            host("isView", |_, _, a| {
                let is_view = match arg(a, 0) {
                    V::TypedArray { .. } => true,
                    V::Object(o) => o.borrow().tag.as_deref() == Some("DataView"),
                    _ => false,
                };
                Ok(V::Bool(is_view))
            }),
        )],
    );
    global(rt, "ArrayBuffer", ab_ctor);

    let dv_ctor = host("DataView", |rt, _, a| {
        let V::ArrayBuffer(buf) = arg(a, 0) else {
            return Err(err("TypeError: First argument to DataView must be an ArrayBuffer"));
        };
        let total = buf.borrow().len();
        let off_f = match arg(a, 1) {
            V::Undefined => 0.0,
            v => to_number(&v),
        };
        if !off_f.is_finite() || off_f < 0.0 || (off_f.trunc() as usize) > total {
            return Err(rt.range_error("DataView byteOffset out of range".into()));
        }
        let byte_offset = off_f.trunc() as usize;
        let byte_length = match arg(a, 2) {
            V::Undefined => total - byte_offset,
            v => {
                let l = to_number(&v);
                if !l.is_finite() || l < 0.0 || byte_offset.saturating_add(l.trunc() as usize) > total {
                    return Err(rt.range_error("DataView byteLength out of range".into()));
                }
                l.trunc() as usize
            }
        };
        let dv = tagged_object("DataView");
        set(&dv, "buffer", V::ArrayBuffer(buf.clone()));
        set(&dv, "byteOffset", V::Number(byte_offset as f64));
        set(&dv, "byteLength", V::Number(byte_length as f64));
        for op in [
            "getInt8",
            "getUint8",
            "getInt16",
            "getUint16",
            "getInt32",
            "getUint32",
            "getFloat32",
            "getFloat64",
            "setInt8",
            "setUint8",
            "setInt16",
            "setUint16",
            "setInt32",
            "setUint32",
            "setFloat32",
            "setFloat64",
        ] {
            let buf = buf.clone();
            method(&dv, op, move |rt, _, a| {
                let off_f = number(a, 0);
                if !off_f.is_finite() || off_f < 0.0 {
                    return Err(rt.range_error("DataView offset out of bounds".into()));
                }
                let rel = off_f.trunc() as usize;
                let size = match op {
                    "getInt8" | "getUint8" | "setInt8" | "setUint8" => 1,
                    "getInt16" | "getUint16" | "setInt16" | "setUint16" => 2,
                    "getInt32" | "getUint32" | "getFloat32" | "setInt32" | "setUint32"
                    | "setFloat32" => 4,
                    _ => 8,
                };
                if rel.checked_add(size).is_none_or(|end| end > byte_length) {
                    return Err(rt.range_error("DataView offset out of bounds".into()));
                }
                let start = byte_offset + rel;
                let end = start + size;
                if op.starts_with("get") {
                    let le = is_truthy(&arg(a, 1));
                    let bytes = buf.borrow();
                    let s = &bytes[start..end];
                    let val = match op {
                        "getInt8" => (s[0] as i8) as f64,
                        "getUint8" => s[0] as f64,
                        "getInt16" => {
                            let arr: [u8; 2] = s.try_into().unwrap();
                            (if le { i16::from_le_bytes(arr) } else { i16::from_be_bytes(arr) }) as f64
                        }
                        "getUint16" => {
                            let arr: [u8; 2] = s.try_into().unwrap();
                            (if le { u16::from_le_bytes(arr) } else { u16::from_be_bytes(arr) }) as f64
                        }
                        "getInt32" => {
                            let arr: [u8; 4] = s.try_into().unwrap();
                            (if le { i32::from_le_bytes(arr) } else { i32::from_be_bytes(arr) }) as f64
                        }
                        "getUint32" => {
                            let arr: [u8; 4] = s.try_into().unwrap();
                            (if le { u32::from_le_bytes(arr) } else { u32::from_be_bytes(arr) }) as f64
                        }
                        "getFloat32" => {
                            let arr: [u8; 4] = s.try_into().unwrap();
                            (if le { f32::from_le_bytes(arr) } else { f32::from_be_bytes(arr) }) as f64
                        }
                        _ => {
                            let arr: [u8; 8] = s.try_into().unwrap();
                            if le { f64::from_le_bytes(arr) } else { f64::from_be_bytes(arr) }
                        }
                    };
                    Ok(V::Number(val))
                } else {
                    let v = number(a, 1);
                    let le = is_truthy(&arg(a, 2));
                    let mut bytes = buf.borrow_mut();
                    let s = &mut bytes[start..end];
                    let iv = if v.is_finite() { v.trunc() as i64 } else { 0 };
                    match op {
                        "setInt8" => s[0] = (iv as i8) as u8,
                        "setUint8" => s[0] = iv as u8,
                        "setInt16" => s.copy_from_slice(&if le { (iv as i16).to_le_bytes() } else { (iv as i16).to_be_bytes() }),
                        "setUint16" => s.copy_from_slice(&if le { (iv as u16).to_le_bytes() } else { (iv as u16).to_be_bytes() }),
                        "setInt32" => s.copy_from_slice(&if le { (iv as i32).to_le_bytes() } else { (iv as i32).to_be_bytes() }),
                        "setUint32" => s.copy_from_slice(&if le { (iv as u32).to_le_bytes() } else { (iv as u32).to_be_bytes() }),
                        "setFloat32" => s.copy_from_slice(&if le { (v as f32).to_le_bytes() } else { (v as f32).to_be_bytes() }),
                        _ => s.copy_from_slice(&if le { v.to_le_bytes() } else { v.to_be_bytes() }),
                    }
                    Ok(V::Undefined)
                }
            });
        }
        Ok(dv)
    });
    global(rt, "DataView", dv_ctor);

    for kind in [
        TypedArrayKind::Int8,
        TypedArrayKind::Uint8,
        TypedArrayKind::Uint8Clamped,
        TypedArrayKind::Int16,
        TypedArrayKind::Uint16,
        TypedArrayKind::Int32,
        TypedArrayKind::Uint32,
        TypedArrayKind::Float32,
        TypedArrayKind::Float64,
    ] {
        let ctor = host_ctor(
            kind.name(),
            move |rt, _, a| {
                let bpe = kind.byte_size();
                match arg(a, 0) {
                    V::Undefined => Ok(V::TypedArray {
                        kind,
                        buffer: Rc::new(RefCell::new(Vec::new())),
                        byte_offset: 0,
                        length: 0,
                    }),
                    V::Number(n) => {
                        if !n.is_finite() || n < 0.0 {
                            return Err(rt.range_error("Invalid typed array length".into()));
                        }
                        let len = n.trunc() as usize;
                        rt.check_iterable_allocation(len, kind.name())?;
                        let byte_len = len
                            .checked_mul(bpe)
                            .ok_or_else(|| rt.range_error("Typed array byte length overflow".into()))?;
                        rt.check_available_memory(byte_len, kind.name())?;
                        let mut bytes = Vec::new();
                        bytes
                            .try_reserve_exact(byte_len)
                            .map_err(|e| rt.range_error(e.to_string()))?;
                        bytes.resize(byte_len, 0u8);
                        Ok(V::TypedArray {
                            kind,
                            buffer: Rc::new(RefCell::new(bytes)),
                            byte_offset: 0,
                            length: len,
                        })
                    }
                    V::ArrayBuffer(buf) => {
                        let total = buf.borrow().len();
                        let off_f = match arg(a, 1) {
                            V::Undefined => 0.0,
                            v => to_number(&v),
                        };
                        if !off_f.is_finite() || off_f < 0.0 {
                            return Err(rt.range_error("TypedArray byteOffset out of range".into()));
                        }
                        let byte_offset = off_f.trunc() as usize;
                        if byte_offset > total || byte_offset % bpe != 0 {
                            return Err(rt.range_error("Invalid TypedArray byteOffset".into()));
                        }
                        let length = match arg(a, 2) {
                            V::Undefined => {
                                let rem = total - byte_offset;
                                if rem % bpe != 0 {
                                    return Err(rt.range_error("Buffer byteLength is not aligned".into()));
                                }
                                rem / bpe
                            }
                            v => {
                                let l = to_number(&v);
                                if !l.is_finite() || l < 0.0 {
                                    return Err(rt.range_error("Invalid TypedArray length".into()));
                                }
                                let l = l.trunc() as usize;
                                if byte_offset
                                    .checked_add(l.saturating_mul(bpe))
                                    .is_none_or(|end| end > total)
                                {
                                    return Err(rt.range_error("TypedArray exceeds ArrayBuffer".into()));
                                }
                                l
                            }
                        };
                        Ok(V::TypedArray {
                            kind,
                            buffer: buf,
                            byte_offset,
                            length,
                        })
                    }
                    other => {
                        let values = rt.value_to_iterable(&other)?;
                        let len = values.len();
                        let byte_len = len
                            .checked_mul(bpe)
                            .ok_or_else(|| rt.range_error("Typed array byte length overflow".into()))?;
                        let mut bytes = vec![0u8; byte_len];
                        for (i, v) in values.iter().enumerate() {
                            kind.write(&mut bytes, 0, i, to_number(v));
                        }
                        Ok(V::TypedArray {
                            kind,
                            buffer: Rc::new(RefCell::new(bytes)),
                            byte_offset: 0,
                            length: len,
                        })
                    }
                }
            },
            vec![("BYTES_PER_ELEMENT", V::Number(kind.byte_size() as f64))],
        );
        global(rt, kind.name(), ctor);
    }
}

// ---------------------------------------------------------------------------
// Global installation
// ---------------------------------------------------------------------------

fn install_fetch_types(rt: &mut Runtime) {
    global(
        rt,
        "Headers",
        host("Headers", |rt, _, a| {
            let map = make_headers_map(rt, &arg(a, 0));
            Ok(build_headers(map))
        }),
    );
    global(
        rt,
        "Request",
        host("Request", |rt, _, a| {
            let first = arg(a, 0);
            let init = arg(a, 1);
            let (base_url, base_method, mut base_headers, mut base_body) = match &first {
                V::Object(_) => {
                    let u = rt.to_string_val(&get(&first, "url"));
                    let m = match get(&first, "method") {
                        V::String(s) if !s.is_empty() => s.to_ascii_uppercase(),
                        _ => "GET".into(),
                    };
                    let h = make_headers_map(rt, &get(&first, "headers"));
                    let b = match get(&first, "__bodyBytes") {
                        V::ArrayBuffer(buf) => buf.borrow().clone(),
                        _ => Vec::new(),
                    };
                    (u, m, h, b)
                }
                other => (rt.to_string_val(other), "GET".into(), BTreeMap::new(), Vec::new()),
            };
            let url = resolve_reference(&rt.base_url, &base_url);
            let method_name = match get(&init, "method") {
                V::String(s) if !s.is_empty() => s.to_ascii_uppercase(),
                _ => base_method,
            };
            let init_headers = get(&init, "headers");
            if !matches!(init_headers, V::Undefined | V::Null) {
                base_headers = make_headers_map(rt, &init_headers);
            }
            let init_body = get(&init, "body");
            if !matches!(init_body, V::Undefined | V::Null) {
                base_body = value_to_bytes(rt, &init_body);
            }
            Ok(make_request(rt, url, method_name, base_headers, base_body))
        }),
    );
    let resp_ctor = host_ctor(
        "Response",
        |rt, _, a| {
            let bytes = value_to_bytes(rt, &arg(a, 0));
            let init = arg(a, 1);
            let status_f = match get(&init, "status") {
                V::Number(n) => n,
                _ => 200.,
            };
            if !(200.0..600.0).contains(&status_f) {
                return Err(rt.range_error("Invalid response status".into()));
            }
            let status_text = match get(&init, "statusText") {
                V::String(s) => s,
                _ => if status_f < 300.0 { "OK".into() } else { String::new() },
            };
            let headers = make_headers_map(rt, &get(&init, "headers"));
            Ok(make_response(
                bytes,
                status_f as u16,
                &status_text,
                "",
                Some(headers),
            ))
        },
        vec![
            (
                "json",
                host("json", |rt, _, a| {
                    let body = serde_json::to_string(&rt.js_to_json(&arg(a, 0)))
                        .map_err(|e| err(e.to_string()))?;
                    let init = arg(a, 1);
                    let status = match get(&init, "status") {
                        V::Number(n) => n as u16,
                        _ => 200,
                    };
                    let mut headers = make_headers_map(rt, &get(&init, "headers"));
                    headers
                        .entry("content-type".into())
                        .or_insert_with(|| "application/json".into());
                    Ok(make_response(body.into_bytes(), status, "OK", "", Some(headers)))
                }),
            ),
            (
                "error",
                host("error", |_, _, _| {
                    let o = make_response(Vec::new(), 0, "", "", None);
                    set(&o, "type", string("error"));
                    Ok(o)
                }),
            ),
            (
                "redirect",
                host("redirect", |rt, _, a| {
                    let url = rt.to_string_val(&arg(a, 0));
                    let status = match arg(a, 1) {
                        V::Number(n) => n as u16,
                        _ => 302,
                    };
                    if !matches!(status, 301 | 302 | 303 | 307 | 308) {
                        return Err(rt.range_error("Invalid redirect status".into()));
                    }
                    let mut headers = BTreeMap::new();
                    headers.insert("location".into(), url);
                    Ok(make_response(Vec::new(), status, "", "", Some(headers)))
                }),
            ),
        ],
    );
    global(rt, "Response", resp_ctor);
}

pub(super) fn install(rt: &mut Runtime) {
    install_binary_types(rt);
    install_fetch_types(rt);
    global(rt, "indexedDB", database::factory());
    global(rt, "IDBKeyRange", database::key_range_ctor());
    global(rt, "caches", caches_storage());
    graphics::install_globals(rt);
    peers::install_globals(rt);

    let nav = get(&V::Object(rt.window_obj.clone()), "navigator");
    set(&nav, "gpu", graphics::gpu(rt.limits.max_texture_dimension));
    let workers = object();
    attach_event_target(&workers);
    set(&workers, "controller", V::Null);
    method(&workers, "register", register);
    method(&workers, "getRegistration", get_registration);
    method(&workers, "getRegistrations", get_registrations);
    method(&workers, "startMessages", |_, _, _| Ok(V::Undefined));
    set(&nav, "serviceWorker", workers);

    if !rt.browser.is_worker && !IN_WORKER_INIT.with(Cell::get) {
        hydrate_persisted_workers(rt);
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
        _ => graphics::gl(rt, id, kind == "webgl2"),
    };
    rt.browser.contexts.insert(id, (kind.into(), ctx.clone()));
    Ok(ctx)
}

// ---------------------------------------------------------------------------
// Service Workers (multi-registration, persistent, full lifecycle & messaging)
// ---------------------------------------------------------------------------

#[derive(Clone, Serialize, Deserialize)]
struct PersistedWorker {
    scope: String,
    script_url: String,
}

#[derive(Default, Clone, Serialize, Deserialize)]
struct PersistedWorkers {
    registrations: Vec<PersistedWorker>,
}

fn sw_store_path(rt: &Runtime) -> Result<PathBuf, String> {
    let origin = database::origin_key(rt)?;
    let hash = Sha256::digest(origin.as_bytes());
    Ok(database::storage_root().join(format!("sw-registrations-{hash:x}.json")))
}

fn read_persisted_workers(path: &PathBuf) -> PersistedWorkers {
    std::fs::read(path)
        .ok()
        .and_then(|bytes| serde_json::from_slice(&bytes).ok())
        .unwrap_or_default()
}

fn save_persisted_workers(rt: &Runtime) {
    let Ok(path) = sw_store_path(rt) else {
        return;
    };
    let persisted = PersistedWorkers {
        registrations: rt
            .browser
            .workers
            .iter()
            .map(|w| PersistedWorker {
                scope: w.scope.clone(),
                script_url: w.script_url.clone(),
            })
            .collect(),
    };
    if let Ok(text) = serde_json::to_string(&persisted) {
        let _ = crate::render_queue::write_atomic(&path, &text);
    }
}

fn normalize_url(s: &str) -> String {
    s.replace('\\', "/").replace("/./", "/")
}

fn refresh_controller(rt: &Runtime) {
    let nav = get(&V::Object(rt.window_obj.clone()), "navigator");
    let container = get(&nav, "serviceWorker");
    let base = normalize_url(&rt.base_url);
    let best = rt
        .browser
        .workers
        .iter()
        .filter(|w| base.starts_with(&w.scope))
        .max_by_key(|w| w.scope.len());
    if let Some(entry) = best {
        set(&container, "controller", entry.active_worker.clone());
        set(&container, "ready", promise(entry.registration.clone()));
    } else {
        set(&container, "controller", V::Null);
        set(&container, "ready", V::Undefined);
    }
}

fn build_worker_runtime(
    rt: &mut Runtime,
    script_url: &str,
    scope: &str,
    src: &str,
) -> Result<(Box<Runtime>, Vec<V>), EvalSignal> {
    let arena = DomArena::from_document(&crate::web_page::parse_html(""));
    let prev_flag = IN_WORKER_INIT.with(|f| f.replace(true));
    let mut worker = Runtime::new(
        arena,
        script_url.to_string(),
        rt.viewport_width,
        rt.viewport_height,
        rt.fps,
        rt.limits,
        rt.max_ops,
        rt.timeout,
    );
    IN_WORKER_INIT.with(|f| f.set(prev_flag));
    worker.browser.is_worker = true;
    worker.started = rt.started;
    worker.ops = rt.ops;
    let this = V::Object(worker.window_obj.clone());
    for key in ["window", "document", "navigator", "RTCPeerConnection"] {
        worker.window_obj.borrow_mut().props.remove(key);
        worker.global_env.borrow_mut().vars.remove(key);
    }
    global(&mut worker, "self", this);
    global(
        &mut worker,
        "skipWaiting",
        host("skipWaiting", |_, _, _| Ok(promise(V::Undefined))),
    );
    let outbox: Rc<RefCell<Vec<V>>> = Rc::new(RefCell::new(Vec::new()));
    let page_url = rt.base_url.clone();
    let clients = object();
    method(&clients, "claim", |_, _, _| Ok(promise(V::Undefined)));
    let outbox_c = outbox.clone();
    method(&clients, "matchAll", move |_, _, _| {
        let client = object();
        set(&client, "id", string("window-0"));
        set(&client, "url", string(&page_url));
        set(&client, "type", string("window"));
        let ob = outbox_c.clone();
        method(&client, "postMessage", move |_, _, a| {
            ob.borrow_mut().push(arg(a, 0));
            Ok(V::Undefined)
        });
        Ok(promise(array(vec![client])))
    });
    global(&mut worker, "clients", clients);
    global(
        &mut worker,
        "importScripts",
        host("importScripts", |w, _, a| {
            for item in a {
                let raw = w.to_string_val(item);
                let resolved = resolve_reference(&w.base_url, &raw);
                let bytes = child_resource_with_limits(&w.base_url, &resolved, &w.limits)
                    .map_err(err)?;
                let code = String::from_utf8(bytes).map_err(|e| err(e.to_string()))?;
                w.eval_script(&code).map_err(err)?;
            }
            Ok(V::Undefined)
        }),
    );
    let reg_proxy = object();
    set(&reg_proxy, "scope", string(scope));
    global(&mut worker, "registration", reg_proxy);

    if let Err(e) = worker.eval_script(src) {
        rt.ops = worker.ops;
        return Err(err(e));
    }

    // Run install & activate, collecting all event.waitUntil(...) promises.
    for kind in ["install", "activate"] {
        let ev = object();
        let waited: Rc<RefCell<Vec<V>>> = Rc::new(RefCell::new(Vec::new()));
        let w_slot = waited.clone();
        method(&ev, "waitUntil", move |_, _, a| {
            w_slot.borrow_mut().push(arg(a, 0));
            Ok(V::Undefined)
        });
        if let Err(sig) = dispatch(&mut worker, kind, ev) {
            rt.ops = worker.ops;
            return Err(sig);
        }
        for p in waited.borrow().iter() {
            if let Err(sig) = settled(p.clone()) {
                rt.ops = worker.ops;
                return Err(sig);
            }
        }
    }
    rt.ops = worker.ops;
    let queued = outbox.borrow_mut().drain(..).collect();
    Ok((Box::new(worker), queued))
}

fn make_registration_objects(scope: String, script_url: String) -> (V, V) {
    let reg = tagged_object("ServiceWorkerRegistration");
    attach_event_target(&reg);
    let active = tagged_object("ServiceWorker");
    attach_event_target(&active);
    set(&active, "scriptURL", string(&script_url));
    set(&active, "state", string("activated"));

    let scope_pm = scope.clone();
    method(&active, "postMessage", move |rt, _, a| {
        let data = arg(a, 0);
        let page_url = rt.base_url.clone();
        let outbox: Rc<RefCell<Vec<V>>> = Rc::new(RefCell::new(Vec::new()));
        let outcome = {
            let Some(entry) = rt.browser.workers.iter_mut().find(|w| w.scope == scope_pm) else {
                return Ok(V::Undefined);
            };
            let ev = object();
            set(&ev, "data", data);
            let source = object();
            set(&source, "id", string("window-0"));
            set(&source, "url", string(&page_url));
            set(&source, "type", string("window"));
            let ob = outbox.clone();
            method(&source, "postMessage", move |_, _, a| {
                ob.borrow_mut().push(arg(a, 0));
                Ok(V::Undefined)
            });
            set(&ev, "source", source);
            entry.runtime.ops = rt.ops;
            let res = dispatch(&mut entry.runtime, "message", ev);
            rt.ops = entry.runtime.ops;
            res
        };
        outcome?;
        let replies: Vec<V> = outbox.borrow_mut().drain(..).collect();
        if !replies.is_empty() {
            let nav = get(&V::Object(rt.window_obj.clone()), "navigator");
            let container = get(&nav, "serviceWorker");
            for msg in replies {
                let container_c = container.clone();
                defer(rt, move |rt| {
                    let ev = object();
                    set(&ev, "data", msg.clone());
                    event(rt, &container_c, "message", ev)
                });
            }
        }
        Ok(V::Undefined)
    });

    set(&reg, "installing", V::Null);
    set(&reg, "waiting", V::Null);
    set(&reg, "active", active.clone());
    set(&reg, "scope", string(&scope));

    let scope_unreg = scope.clone();
    method(&reg, "unregister", move |rt, _, _| {
        let before = rt.browser.workers.len();
        rt.browser.workers.retain(|w| w.scope != scope_unreg);
        let removed = rt.browser.workers.len() < before;
        if removed {
            refresh_controller(rt);
            save_persisted_workers(rt);
        }
        Ok(promise(V::Bool(removed)))
    });

    let scope_upd = scope;
    let url_upd = script_url;
    method(&reg, "update", move |rt, this, _| {
        let src = match child_resource_with_limits(&rt.base_url, &url_upd, &rt.limits)
            .and_then(|b| String::from_utf8(b).map_err(|e| e.to_string()))
        {
            Ok(v) => v,
            Err(e) => return Ok(rejected(e)),
        };
        let (worker, _) = match build_worker_runtime(rt, &url_upd, &scope_upd, &src) {
            Ok(w) => w,
            Err(EvalSignal::Throw(v)) => return Ok(rejected_val(v)),
            Err(other) => return Err(other),
        };
        if let Some(entry) = rt.browser.workers.iter_mut().find(|w| w.scope == scope_upd) {
            entry.runtime = worker;
        }
        Ok(promise(this.clone()))
    });

    (reg, active)
}

fn hydrate_persisted_workers(rt: &mut Runtime) {
    let Ok(path) = sw_store_path(rt) else {
        return;
    };
    if !path.exists() {
        return;
    }
    let persisted = read_persisted_workers(&path);
    if persisted.registrations.is_empty() {
        return;
    }
    let mut dirty = false;
    for item in persisted.registrations {
        let src = match child_resource_with_limits(&rt.base_url, &item.script_url, &rt.limits)
            .and_then(|b| String::from_utf8(b).map_err(|e| e.to_string()))
        {
            Ok(v) => v,
            Err(_) => {
                dirty = true;
                continue;
            }
        };
        let Ok((worker, _)) = build_worker_runtime(rt, &item.script_url, &item.scope, &src) else {
            dirty = true;
            continue;
        };
        let (reg, active) = make_registration_objects(item.scope.clone(), item.script_url.clone());
        rt.browser.workers.push(WorkerEntry {
            scope: item.scope,
            script_url: item.script_url,
            runtime: worker,
            registration: reg,
            active_worker: active,
        });
    }
    refresh_controller(rt);
    if dirty {
        save_persisted_workers(rt);
    }
}

fn register(rt: &mut Runtime, _container: &V, a: &[V]) -> EvalResult {
    let raw_url = resolve_reference(&rt.base_url, &rt.to_string_val(&arg(a, 0)));
    let remote = crate::web_page::network::remote(&rt.base_url);
    if remote != crate::web_page::network::remote(&raw_url)
        || raw_url.to_ascii_lowercase().starts_with("data:")
        || (remote && !raw_url.to_ascii_lowercase().starts_with("https://"))
    {
        return Ok(rejected("Worker requires a same-origin secure script"));
    }
    let src = match child_resource_with_limits(&rt.base_url, &raw_url, &rt.limits)
        .and_then(|b| String::from_utf8(b).map_err(|e| e.to_string()))
    {
        Ok(v) => v,
        Err(e) => return Ok(rejected(e)),
    };
    let url = normalize_url(&raw_url);
    let dir = url
        .rsplit_once('/')
        .map_or(String::new(), |(p, _)| format!("{p}/"));
    let scope = match get(&arg(a, 1), "scope") {
        V::String(s) => normalize_url(&resolve_reference(&rt.base_url, &s)),
        _ => dir.clone(),
    };
    if !scope.starts_with(&dir) || scope.split('/').any(|p| p == "..") {
        return Ok(rejected("Worker scope outside script directory"));
    }

    let (worker, queued_messages) = match build_worker_runtime(rt, &url, &scope, &src) {
        Ok(pair) => pair,
        // Install, activate, waitUntil, and evaluation throws reject the register() promise.
        Err(EvalSignal::Throw(val)) => return Ok(rejected_val(val)),
        Err(other) => return Err(other),
    };

    let (reg, active) = make_registration_objects(scope.clone(), url.clone());
    rt.browser.workers.retain(|w| w.scope != scope);
    rt.browser.workers.push(WorkerEntry {
        scope,
        script_url: url,
        runtime: worker,
        registration: reg.clone(),
        active_worker: active,
    });
    refresh_controller(rt);
    save_persisted_workers(rt);

    if !queued_messages.is_empty() {
        let nav = get(&V::Object(rt.window_obj.clone()), "navigator");
        let sw_container = get(&nav, "serviceWorker");
        for msg in queued_messages {
            let sw_c = sw_container.clone();
            defer(rt, move |rt| {
                let ev = object();
                set(&ev, "data", msg.clone());
                event(rt, &sw_c, "message", ev)
            });
        }
    }

    Ok(promise(reg))
}

fn get_registration(rt: &mut Runtime, _: &V, a: &[V]) -> EvalResult {
    let target = match arg(a, 0) {
        V::Undefined | V::Null => normalize_url(&rt.base_url),
        other => normalize_url(&resolve_reference(&rt.base_url, &rt.to_string_val(&other))),
    };
    let best = rt
        .browser
        .workers
        .iter()
        .filter(|w| target.starts_with(&w.scope))
        .max_by_key(|w| w.scope.len())
        .map(|w| w.registration.clone())
        .unwrap_or(V::Undefined);
    Ok(promise(best))
}

fn get_registrations(rt: &mut Runtime, _: &V, _: &[V]) -> EvalResult {
    let list: Vec<V> = rt
        .browser
        .workers
        .iter()
        .map(|w| w.registration.clone())
        .collect();
    Ok(promise(array(list)))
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

pub(super) fn intercept(rt: &mut Runtime, url: &str, args: &[V]) -> EvalResult<Option<V>> {
    let base_norm = normalize_url(&rt.base_url);
    let url_norm = normalize_url(url);
    let Some(idx) = rt
        .browser
        .workers
        .iter()
        .enumerate()
        .filter(|(_, w)| base_norm.starts_with(&w.scope) && url_norm.starts_with(&w.scope))
        .max_by_key(|(_, w)| w.scope.len())
        .map(|(i, _)| i)
    else {
        return Ok(None);
    };

    let mut method_name = "GET".to_string();
    let mut headers = BTreeMap::new();
    let mut body_bytes = Vec::new();
    if let Some(first @ V::Object(_)) = args.first() {
        if let V::String(m) = get(first, "method") {
            if !m.is_empty() {
                method_name = m.to_ascii_uppercase();
            }
        }
        headers = make_headers_map(rt, &get(first, "headers"));
        if let V::ArrayBuffer(buf) = get(first, "__bodyBytes") {
            body_bytes = buf.borrow().clone();
        }
    }
    if let Some(init @ V::Object(_)) = args.get(1) {
        if let V::String(m) = get(init, "method") {
            if !m.is_empty() {
                method_name = m.to_ascii_uppercase();
            }
        }
        let h = get(init, "headers");
        if !matches!(h, V::Undefined | V::Null) {
            headers = make_headers_map(rt, &h);
        }
        let b = get(init, "body");
        if !matches!(b, V::Undefined | V::Null) {
            body_bytes = value_to_bytes(rt, &b);
        }
    }

    let req = make_request(rt, url.to_string(), method_name, headers, body_bytes);
    let ev = object();
    set(&ev, "request", req);
    set(&ev, "clientId", string("window-0"));
    let result = Rc::new(RefCell::new(None));
    let slot = result.clone();
    method(&ev, "respondWith", move |_, _, a| {
        if slot.borrow().is_some() {
            return Err(err("InvalidStateError: Response already supplied"));
        }
        *slot.borrow_mut() = Some(arg(a, 0));
        Ok(V::Undefined)
    });
    let waited: Rc<RefCell<Vec<V>>> = Rc::new(RefCell::new(Vec::new()));
    let w_slot = waited.clone();
    method(&ev, "waitUntil", move |_, _, a| {
        w_slot.borrow_mut().push(arg(a, 0));
        Ok(V::Undefined)
    });

    let outcome = {
        let worker = &mut rt.browser.workers[idx].runtime;
        worker.ops = rt.ops;
        let out = dispatch(worker, "fetch", ev);
        rt.ops = worker.ops;
        out
    };
    outcome?;
    for p in waited.borrow().iter() {
        settled(p.clone())?;
    }
    let Some(supplied) = result.borrow_mut().take() else {
        return Ok(None);
    };
    let response = match settled(supplied) {
        Ok(r) => r,
        Err(EvalSignal::Throw(v)) => return Ok(Some(rejected_val(v))),
        Err(other) => return Err(other),
    };
    if !matches!(get(&response, "text"), V::Function(_)) {
        return Err(err("TypeError: Worker did not supply a valid Response"));
    }
    Ok(Some(promise(response)))
}
