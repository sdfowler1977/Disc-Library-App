//! Tree-walking JavaScript interpreter with lexical closures, ES6+ built-ins,
//! live DOM/CSSOM bindings, Canvas2D, Promises, events, and deterministic timers.

use std::cell::RefCell;
use std::collections::BTreeMap;
use std::rc::Rc;
use std::time::{Duration, Instant};

use base64::Engine as _;
use serde_json::Value as JsonValue;

use super::dom::{camel_to_kebab, kebab_to_camel, DomArena, DomKind, NodeId};
use super::parser::{
    parse_program, AssignOp, BinOp, CallArg, ClassMethod, Expr, LogicalOp, ObjEntry, Param,
    Pattern, Stmt, TemplatePart, UnaryOp, UpdateOp, VarKind,
};
use crate::web_page::{child_resource_with_limits, resolve_reference, EffectiveResourceLimits};

#[path = "browser.rs"]
mod browser;

const MAX_CALL_DEPTH: usize = 256;

/// Per-item byte footprint of a [`JsValue`] for workspace-proportional iterable defaults.
pub(crate) fn js_value_byte_footprint() -> usize {
    std::mem::size_of::<JsValue>().max(1)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum TypedArrayKind {
    Int8,
    Uint8,
    Uint8Clamped,
    Int16,
    Uint16,
    Int32,
    Uint32,
    Float32,
    Float64,
}

impl TypedArrayKind {
    pub fn byte_size(self) -> usize {
        match self {
            Self::Int8 | Self::Uint8 | Self::Uint8Clamped => 1,
            Self::Int16 | Self::Uint16 => 2,
            Self::Int32 | Self::Uint32 | Self::Float32 => 4,
            Self::Float64 => 8,
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::Int8 => "Int8Array",
            Self::Uint8 => "Uint8Array",
            Self::Uint8Clamped => "Uint8ClampedArray",
            Self::Int16 => "Int16Array",
            Self::Uint16 => "Uint16Array",
            Self::Int32 => "Int32Array",
            Self::Uint32 => "Uint32Array",
            Self::Float32 => "Float32Array",
            Self::Float64 => "Float64Array",
        }
    }

    pub fn read(self, bytes: &[u8], byte_offset: usize, index: usize) -> Option<f64> {
        let start = byte_offset.checked_add(index.checked_mul(self.byte_size())?)?;
        let slice = bytes.get(start..start.checked_add(self.byte_size())?)?;
        Some(match self {
            Self::Int8 => (slice[0] as i8) as f64,
            Self::Uint8 | Self::Uint8Clamped => slice[0] as f64,
            Self::Int16 => i16::from_le_bytes(slice.try_into().ok()?) as f64,
            Self::Uint16 => u16::from_le_bytes(slice.try_into().ok()?) as f64,
            Self::Int32 => i32::from_le_bytes(slice.try_into().ok()?) as f64,
            Self::Uint32 => u32::from_le_bytes(slice.try_into().ok()?) as f64,
            Self::Float32 => f32::from_le_bytes(slice.try_into().ok()?) as f64,
            Self::Float64 => f64::from_le_bytes(slice.try_into().ok()?) as f64,
        })
    }

    pub fn write(self, bytes: &mut [u8], byte_offset: usize, index: usize, value: f64) {
        let Some(start) = byte_offset.checked_add(index.saturating_mul(self.byte_size())) else {
            return;
        };
        let Some(end) = start.checked_add(self.byte_size()) else {
            return;
        };
        let Some(slice) = bytes.get_mut(start..end) else {
            return;
        };
        let trunc_i64 = |v: f64| -> i64 {
            if !v.is_finite() {
                0
            } else {
                v.trunc() as i64
            }
        };
        match self {
            Self::Int8 => slice[0] = (trunc_i64(value) as i8) as u8,
            Self::Uint8 => slice[0] = trunc_i64(value) as u8,
            Self::Uint8Clamped => {
                slice[0] = if value.is_nan() || value <= 0.0 {
                    0
                } else if value >= 255.0 {
                    255
                } else {
                    value.round() as u8
                };
            }
            Self::Int16 => slice.copy_from_slice(&(trunc_i64(value) as i16).to_le_bytes()),
            Self::Uint16 => slice.copy_from_slice(&(trunc_i64(value) as u16).to_le_bytes()),
            Self::Int32 => slice.copy_from_slice(&(trunc_i64(value) as i32).to_le_bytes()),
            Self::Uint32 => slice.copy_from_slice(&(trunc_i64(value) as u32).to_le_bytes()),
            Self::Float32 => slice.copy_from_slice(&(value as f32).to_le_bytes()),
            Self::Float64 => slice.copy_from_slice(&value.to_le_bytes()),
        }
    }
}

#[derive(Clone)]
pub(crate) enum JsValue {
    Undefined,
    Null,
    Bool(bool),
    Number(f64),
    String(String),
    Array(Rc<RefCell<Vec<JsValue>>>),
    ArrayBuffer(Rc<RefCell<Vec<u8>>>),
    TypedArray {
        kind: TypedArrayKind,
        buffer: Rc<RefCell<Vec<u8>>>,
        byte_offset: usize,
        length: usize,
    },
    Object(Rc<RefCell<JsObject>>),
    Function(Rc<JsFunction>),
    DomNode(NodeId),
    DomCollection(Vec<NodeId>),
    StyleProxy(NodeId),
    ClassList(NodeId),
    DatasetProxy(NodeId),
    Canvas2d(NodeId),
    Promise(Rc<RefCell<PromiseState>>),
    Map(Rc<RefCell<Vec<(JsValue, JsValue)>>>),
    Set(Rc<RefCell<Vec<JsValue>>>),
    Regex(String, String),
}

#[derive(Default)]
pub(crate) struct JsObject {
    pub props: BTreeMap<String, JsValue>,
    pub proto: Option<Rc<RefCell<JsObject>>>,
    pub tag: Option<String>,
}

impl JsObject {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn get(&self, key: &str) -> Option<JsValue> {
        if let Some(v) = self.props.get(key) {
            return Some(v.clone());
        }
        if let Some(proto) = &self.proto {
            return proto.borrow().get(key);
        }
        None
    }

    pub fn set(&mut self, key: String, val: JsValue) {
        self.props.insert(key, val);
    }

    pub fn has(&self, key: &str) -> bool {
        if self.props.contains_key(key) {
            return true;
        }
        self.proto.as_ref().is_some_and(|p| p.borrow().has(key))
    }
}

pub(crate) enum PromiseState {
    Pending {
        on_fulfill: Vec<(JsValue, Rc<RefCell<PromiseState>>)>,
        on_reject: Vec<(JsValue, Rc<RefCell<PromiseState>>)>,
    },
    Fulfilled(JsValue),
    Rejected(JsValue),
}

pub(crate) enum JsFunction {
    User {
        name: Option<String>,
        params: Vec<Param>,
        body: Vec<Stmt>,
        closure: Rc<RefCell<Env>>,
        bound_this: Option<JsValue>,
        is_arrow: bool,
        static_props: Rc<RefCell<JsObject>>,
        prototype: Rc<RefCell<JsObject>>,
    },
    Native {
        _name: String,
        kind: NativeFn,
    },
}

#[derive(Clone)]
pub(crate) enum NativeFn {
    Host(Rc<dyn Fn(&mut Runtime, &JsValue, &[JsValue]) -> EvalResult>),
    HostCtor {
        func: Rc<dyn Fn(&mut Runtime, &JsValue, &[JsValue]) -> EvalResult>,
        statics: Rc<RefCell<JsObject>>,
    },
    // Global functions
    ParseInt,
    ParseFloat,
    IsNaN,
    IsFinite,
    EncodeURIComponent,
    DecodeURIComponent,
    EncodeURI,
    DecodeURI,
    Atob,
    Btoa,
    SetTimeout,
    SetInterval,
    ClearTimer,
    RequestAnimationFrame,
    CancelAnimationFrame,
    QueueMicrotask,
    Fetch,
    GetComputedStyle,
    // Constructors / static helpers
    NumberCtor,
    StringCtor,
    BooleanCtor,
    ArrayCtor,
    ObjectCtor,
    DateCtor,
    DateNow,
    ErrorCtor(String),
    MapCtor,
    SetCtor,
    PromiseCtor,
    PromiseResolve,
    PromiseReject,
    PromiseAll,
    UrlCtor,
    UrlSearchParamsCtor,
    EventCtor,
    // Built-in namespaces
    Console(String),
    Math(String),
    JsonParse,
    JsonStringify,
    ObjectStatic(String),
    ArrayStatic(String),
    NumberStatic(String),
    StringStatic(String),
    PerformanceNow,
    Storage(String, bool), // (op, is_session)
    // Window / Document / EventTarget
    WindowEvent(String),
    DocumentMethod(String),
    // Promise resolver closures
    PromiseFinish {
        target: Rc<RefCell<PromiseState>>,
        resolve: bool,
    },
    // Fetch response methods
    ResponseText(String),
    ResponseJson(String),
}

pub(crate) struct Env {
    pub vars: BTreeMap<String, JsValue>,
    pub parent: Option<Rc<RefCell<Env>>>,
    pub is_function_scope: bool,
}

impl Env {
    pub fn new(parent: Option<Rc<RefCell<Env>>>, is_function_scope: bool) -> Rc<RefCell<Self>> {
        Rc::new(RefCell::new(Self {
            vars: BTreeMap::new(),
            parent,
            is_function_scope,
        }))
    }

    pub fn get(&self, name: &str) -> Option<JsValue> {
        if let Some(v) = self.vars.get(name) {
            return Some(v.clone());
        }
        self.parent.as_ref().and_then(|p| p.borrow().get(name))
    }

    pub fn set_existing(&mut self, name: &str, val: JsValue) -> bool {
        if self.vars.contains_key(name) {
            self.vars.insert(name.to_string(), val);
            return true;
        }
        if let Some(p) = &self.parent {
            return p.borrow_mut().set_existing(name, val);
        }
        false
    }

    pub fn define_var(env: &Rc<RefCell<Self>>, name: String, val: JsValue) {
        let mut cur = Rc::clone(env);
        loop {
            let next = {
                let borrow = cur.borrow();
                if borrow.is_function_scope || borrow.parent.is_none() {
                    None
                } else {
                    borrow.parent.clone()
                }
            };
            match next {
                Some(p) => cur = p,
                None => {
                    cur.borrow_mut().vars.insert(name, val);
                    return;
                }
            }
        }
    }
}

pub(crate) enum EvalSignal {
    Return(JsValue),
    Break,
    Continue,
    Throw(JsValue),
    Fatal(String),
}

type EvalResult<T = JsValue> = Result<T, EvalSignal>;

#[derive(Clone, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) enum EventTargetKey {
    Window,
    Document,
    Node(NodeId),
}

struct TimerEntry {
    id: u64,
    due_ms: u64,
    interval_ms: Option<u64>,
    callback: JsValue,
    args: Vec<JsValue>,
    cancelled: bool,
    is_raf: bool,
}

pub(crate) struct Runtime {
    browser: browser::Realm,
    pub arena: DomArena,
    pub global_env: Rc<RefCell<Env>>,
    pub window_obj: Rc<RefCell<JsObject>>,
    pub document_obj: Rc<RefCell<JsObject>>,
    pub base_url: String,
    pub viewport_width: u32,
    pub viewport_height: u32,
    pub fps: u32,
    pub limits: EffectiveResourceLimits,
    pub ops: u64,
    pub max_ops: Option<u64>,
    pub started: Instant,
    pub timeout: Option<Duration>,
    pub call_depth: usize,
    pub rng_state: u64,
    pub virtual_time_ms: u64,
    pub ready_state: String,
    pub console_logs: Vec<String>,
    pub warnings: Vec<String>,
    listeners: BTreeMap<(EventTargetKey, String), Vec<JsValue>>,
    timers: Vec<TimerEntry>,
    next_timer_id: u64,
    microtasks: Vec<(JsValue, Vec<JsValue>)>,
    local_storage: BTreeMap<String, String>,
    session_storage: BTreeMap<String, String>,
}

impl Runtime {
    pub fn new(
        arena: DomArena,
        base_url: String,
        viewport_width: u32,
        viewport_height: u32,
        fps: u32,
        limits: EffectiveResourceLimits,
        max_ops: Option<u64>,
        timeout: Option<Duration>,
    ) -> Self {
        let global_env = Env::new(None, true);
        let window_obj = Rc::new(RefCell::new(JsObject {
            props: BTreeMap::new(),
            proto: None,
            tag: Some("Window".into()),
        }));
        let document_obj = Rc::new(RefCell::new(JsObject {
            props: BTreeMap::new(),
            proto: None,
            tag: Some("Document".into()),
        }));

        // Deterministic seed derived from URL + viewport so identical pages produce identical output.
        let mut seed: u64 = 0x9e37_79b9_7f4a_7c15;
        for b in base_url.bytes() {
            seed = seed.wrapping_mul(0x1000_0000_01b3) ^ u64::from(b);
        }
        seed ^= (u64::from(viewport_width) << 32) | u64::from(viewport_height);
        if seed == 0 {
            seed = 0x517c_c1b7_2722_0a95;
        }

        let mut rt = Self {
            browser: browser::Realm::default(),
            arena,
            global_env,
            window_obj,
            document_obj,
            base_url,
            viewport_width,
            viewport_height,
            fps: fps.max(1),
            limits,
            ops: 0,
            max_ops,
            started: Instant::now(),
            timeout,
            call_depth: 0,
            rng_state: seed,
            virtual_time_ms: 0,
            ready_state: "loading".into(),
            console_logs: Vec::new(),
            warnings: Vec::new(),
            listeners: BTreeMap::new(),
            timers: Vec::new(),
            next_timer_id: 1,
            microtasks: Vec::new(),
            local_storage: BTreeMap::new(),
            session_storage: BTreeMap::new(),
        };
        rt.install_globals();
        browser::install(&mut rt);
        rt
    }

    fn install_globals(&mut self) {
        let native = |name: &str, kind: NativeFn| {
            JsValue::Function(Rc::new(JsFunction::Native {
                _name: name.to_string(),
                kind,
            }))
        };

        // Math object
        let math_obj = Rc::new(RefCell::new(JsObject::new()));
        {
            let mut m = math_obj.borrow_mut();
            m.set("PI".into(), JsValue::Number(std::f64::consts::PI));
            m.set("E".into(), JsValue::Number(std::f64::consts::E));
            m.set("SQRT2".into(), JsValue::Number(std::f64::consts::SQRT_2));
            m.set("LN2".into(), JsValue::Number(std::f64::consts::LN_2));
            m.set("LN10".into(), JsValue::Number(std::f64::consts::LN_10));
            for func in [
                "abs", "floor", "ceil", "round", "trunc", "min", "max", "pow", "sqrt", "cbrt",
                "sin", "cos", "tan", "asin", "acos", "atan", "atan2", "exp", "log", "log2",
                "log10", "sign", "hypot", "random", "clz32", "imul",
            ] {
                m.set(func.into(), native(func, NativeFn::Math(func.into())));
            }
        }

        // JSON object
        let json_obj = Rc::new(RefCell::new(JsObject::new()));
        {
            let mut j = json_obj.borrow_mut();
            j.set("parse".into(), native("parse", NativeFn::JsonParse));
            j.set("stringify".into(), native("stringify", NativeFn::JsonStringify));
        }

        // console object
        let console_obj = Rc::new(RefCell::new(JsObject::new()));
        {
            let mut c = console_obj.borrow_mut();
            for level in ["log", "info", "warn", "error", "debug"] {
                c.set(level.into(), native(level, NativeFn::Console(level.into())));
            }
        }

        // performance object
        let perf_obj = Rc::new(RefCell::new(JsObject::new()));
        perf_obj
            .borrow_mut()
            .set("now".into(), native("now", NativeFn::PerformanceNow));

        // location object
        let location_obj = Rc::new(RefCell::new(build_location_object(&self.base_url)));

        // navigator object
        let nav_obj = Rc::new(RefCell::new(JsObject::new()));
        {
            let mut n = nav_obj.borrow_mut();
            n.set(
                "userAgent".into(),
                JsValue::String("DiscLibrary-WebPage".into()),
            );
            n.set("language".into(), JsValue::String("en-US".into()));
            n.set(
                "languages".into(),
                JsValue::Array(Rc::new(RefCell::new(vec![JsValue::String("en-US".into())]))),
            );
            n.set("platform".into(), JsValue::String(std::env::consts::OS.into()));
        }

        // localStorage / sessionStorage
        let make_storage = |is_session: bool| {
            let s = Rc::new(RefCell::new(JsObject {
                props: BTreeMap::new(),
                proto: None,
                tag: Some(if is_session {
                    "SessionStorage".into()
                } else {
                    "LocalStorage".into()
                }),
            }));
            for op in ["getItem", "setItem", "removeItem", "clear", "key"] {
                s.borrow_mut()
                    .set(op.into(), native(op, NativeFn::Storage(op.into(), is_session)));
            }
            JsValue::Object(s)
        };

        // Window event methods
        {
            let mut w = self.window_obj.borrow_mut();
            w.set("innerWidth".into(), JsValue::Number(f64::from(self.viewport_width)));
            w.set("innerHeight".into(), JsValue::Number(f64::from(self.viewport_height)));
            w.set("outerWidth".into(), JsValue::Number(f64::from(self.viewport_width)));
            w.set("outerHeight".into(), JsValue::Number(f64::from(self.viewport_height)));
            w.set("devicePixelRatio".into(), JsValue::Number(1.0));
            w.set("location".into(), JsValue::Object(Rc::clone(&location_obj)));
            w.set("navigator".into(), JsValue::Object(Rc::clone(&nav_obj)));
            w.set("performance".into(), JsValue::Object(Rc::clone(&perf_obj)));
            w.set("localStorage".into(), make_storage(false));
            w.set("sessionStorage".into(), make_storage(true));
            w.set("document".into(), JsValue::Object(Rc::clone(&self.document_obj)));
            w.set("console".into(), JsValue::Object(Rc::clone(&console_obj)));
            w.set("Math".into(), JsValue::Object(Rc::clone(&math_obj)));
            w.set("JSON".into(), JsValue::Object(Rc::clone(&json_obj)));
            w.set(
                "addEventListener".into(),
                native("addEventListener", NativeFn::WindowEvent("add".into())),
            );
            w.set(
                "removeEventListener".into(),
                native("removeEventListener", NativeFn::WindowEvent("remove".into())),
            );
            w.set(
                "dispatchEvent".into(),
                native("dispatchEvent", NativeFn::WindowEvent("dispatch".into())),
            );
            w.set("setTimeout".into(), native("setTimeout", NativeFn::SetTimeout));
            w.set("setInterval".into(), native("setInterval", NativeFn::SetInterval));
            w.set("clearTimeout".into(), native("clearTimeout", NativeFn::ClearTimer));
            w.set("clearInterval".into(), native("clearInterval", NativeFn::ClearTimer));
            w.set(
                "requestAnimationFrame".into(),
                native("requestAnimationFrame", NativeFn::RequestAnimationFrame),
            );
            w.set(
                "cancelAnimationFrame".into(),
                native("cancelAnimationFrame", NativeFn::CancelAnimationFrame),
            );
            w.set(
                "queueMicrotask".into(),
                native("queueMicrotask", NativeFn::QueueMicrotask),
            );
            w.set("fetch".into(), native("fetch", NativeFn::Fetch));
            w.set(
                "getComputedStyle".into(),
                native("getComputedStyle", NativeFn::GetComputedStyle),
            );
        }

        // Document methods
        {
            let mut d = self.document_obj.borrow_mut();
            for m in [
                "getElementById",
                "getElementsByTagName",
                "getElementsByClassName",
                "querySelector",
                "querySelectorAll",
                "createElement",
                "createElementNS",
                "createTextNode",
                "createDocumentFragment",
                "write",
                "writeln",
                "addEventListener",
                "removeEventListener",
                "dispatchEvent",
            ] {
                d.set(m.into(), native(m, NativeFn::DocumentMethod(m.into())));
            }
        }

        // Global bindings
        let bindings: Vec<(&str, JsValue)> = vec![
            ("undefined", JsValue::Undefined),
            ("NaN", JsValue::Number(f64::NAN)),
            ("Infinity", JsValue::Number(f64::INFINITY)),
            ("window", JsValue::Object(Rc::clone(&self.window_obj))),
            ("self", JsValue::Object(Rc::clone(&self.window_obj))),
            ("globalThis", JsValue::Object(Rc::clone(&self.window_obj))),
            ("document", JsValue::Object(Rc::clone(&self.document_obj))),
            ("console", JsValue::Object(console_obj)),
            ("Math", JsValue::Object(math_obj)),
            ("JSON", JsValue::Object(json_obj)),
            ("performance", JsValue::Object(perf_obj)),
            ("location", JsValue::Object(location_obj)),
            ("navigator", JsValue::Object(nav_obj)),
            ("localStorage", make_storage(false)),
            ("sessionStorage", make_storage(true)),
            ("parseInt", native("parseInt", NativeFn::ParseInt)),
            ("parseFloat", native("parseFloat", NativeFn::ParseFloat)),
            ("isNaN", native("isNaN", NativeFn::IsNaN)),
            ("isFinite", native("isFinite", NativeFn::IsFinite)),
            (
                "encodeURIComponent",
                native("encodeURIComponent", NativeFn::EncodeURIComponent),
            ),
            (
                "decodeURIComponent",
                native("decodeURIComponent", NativeFn::DecodeURIComponent),
            ),
            ("encodeURI", native("encodeURI", NativeFn::EncodeURI)),
            ("decodeURI", native("decodeURI", NativeFn::DecodeURI)),
            ("atob", native("atob", NativeFn::Atob)),
            ("btoa", native("btoa", NativeFn::Btoa)),
            ("setTimeout", native("setTimeout", NativeFn::SetTimeout)),
            ("setInterval", native("setInterval", NativeFn::SetInterval)),
            ("clearTimeout", native("clearTimeout", NativeFn::ClearTimer)),
            ("clearInterval", native("clearInterval", NativeFn::ClearTimer)),
            (
                "requestAnimationFrame",
                native("requestAnimationFrame", NativeFn::RequestAnimationFrame),
            ),
            (
                "cancelAnimationFrame",
                native("cancelAnimationFrame", NativeFn::CancelAnimationFrame),
            ),
            (
                "queueMicrotask",
                native("queueMicrotask", NativeFn::QueueMicrotask),
            ),
            ("fetch", native("fetch", NativeFn::Fetch)),
            (
                "getComputedStyle",
                native("getComputedStyle", NativeFn::GetComputedStyle),
            ),
            ("Number", native("Number", NativeFn::NumberCtor)),
            ("String", native("String", NativeFn::StringCtor)),
            ("Boolean", native("Boolean", NativeFn::BooleanCtor)),
            ("Array", native("Array", NativeFn::ArrayCtor)),
            ("Object", native("Object", NativeFn::ObjectCtor)),
            ("Date", native("Date", NativeFn::DateCtor)),
            ("Error", native("Error", NativeFn::ErrorCtor("Error".into()))),
            (
                "TypeError",
                native("TypeError", NativeFn::ErrorCtor("TypeError".into())),
            ),
            (
                "RangeError",
                native("RangeError", NativeFn::ErrorCtor("RangeError".into())),
            ),
            (
                "SyntaxError",
                native("SyntaxError", NativeFn::ErrorCtor("SyntaxError".into())),
            ),
            (
                "ReferenceError",
                native("ReferenceError", NativeFn::ErrorCtor("ReferenceError".into())),
            ),
            ("Map", native("Map", NativeFn::MapCtor)),
            ("Set", native("Set", NativeFn::SetCtor)),
            ("Promise", native("Promise", NativeFn::PromiseCtor)),
            ("URL", native("URL", NativeFn::UrlCtor)),
            (
                "URLSearchParams",
                native("URLSearchParams", NativeFn::UrlSearchParamsCtor),
            ),
            ("Event", native("Event", NativeFn::EventCtor)),
            ("CustomEvent", native("CustomEvent", NativeFn::EventCtor)),
        ];
        {
            let mut env = self.global_env.borrow_mut();
            for (k, v) in bindings {
                env.vars.insert(k.to_string(), v);
            }
        }
    }

    fn tick_budget(&mut self) -> EvalResult<()> {
        self.ops = self.ops.saturating_add(1);
        if let Some(limit) = self.max_ops {
            if self.ops > limit {
                return Err(EvalSignal::Fatal(format!(
                    "JavaScript execution exceeded the active operation limit ({limit})"
                )));
            }
        }
        if (self.ops & 0xff) == 0 {
            if let Some(timeout) = self.timeout {
                if self.started.elapsed() > timeout {
                    return Err(EvalSignal::Fatal(format!(
                        "JavaScript execution exceeded the active timeout ({} ms)",
                        timeout.as_millis()
                    )));
                }
            }
        }
        Ok(())
    }

    fn range_error(&self, message: String) -> EvalSignal {
        let o = Rc::new(RefCell::new(JsObject {
            props: BTreeMap::new(),
            proto: None,
            tag: Some("Error".into()),
        }));
        o.borrow_mut()
            .set("name".into(), JsValue::String("RangeError".into()));
        o.borrow_mut()
            .set("message".into(), JsValue::String(message));
        EvalSignal::Throw(JsValue::Object(o))
    }

    fn check_available_memory(&self, bytes: usize, context: &str) -> EvalResult<()> {
        if bytes > isize::MAX as usize {
            return Err(self.range_error(format!(
                "{context} requires {bytes} bytes, exceeding addressable memory"
            )));
        }
        // Only query live host available memory for allocations above 1 MiB to
        // keep small operations overhead-free while preventing OOM-killer crashes
        // in uncapped YOLO mode or high configured limits.
        if bytes > 1024 * 1024 {
            let available = crate::memory_budget::measure_system().system_available;
            if available > 0 && (bytes as u64) > available {
                return Err(self.range_error(format!(
                    "{context} requires {bytes} bytes, exceeding actual available system memory ({available} bytes)"
                )));
            }
        }
        Ok(())
    }

    fn check_string_allocation(&self, total_bytes: usize, context: &str) -> EvalResult<()> {
        if let Some(limit) = self.limits.max_js_string_bytes {
            if total_bytes > limit {
                return Err(self.range_error(format!(
                    "{context} output ({total_bytes} bytes) exceeds active max_js_string_bytes limit ({limit} bytes)"
                )));
            }
        }
        self.check_available_memory(total_bytes, context)
    }

    fn check_iterable_allocation(&self, item_count: usize, context: &str) -> EvalResult<()> {
        if let Some(limit) = self.limits.max_js_iterable_items {
            if item_count > limit {
                return Err(self.range_error(format!(
                    "{context} length ({item_count}) exceeds active max_js_iterable_items limit ({limit})"
                )));
            }
        }
        let bytes = item_count
            .checked_mul(std::mem::size_of::<JsValue>())
            .ok_or_else(|| {
                self.range_error(format!(
                    "{context} length ({item_count}) overflows addressable memory"
                ))
            })?;
        self.check_available_memory(bytes, context)
    }

    fn next_random(&mut self) -> f64 {
        let mut x = self.rng_state;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.rng_state = x;
        // 53 bits of deterministic uniform precision in [0, 1)
        ((x >> 11) as f64) / ((1u64 << 53) as f64)
    }

    pub fn eval_script(&mut self, source: &str) -> Result<(), String> {
        let stmts = parse_program(source)?;
        let env = Rc::clone(&self.global_env);
        let this_val = JsValue::Object(Rc::clone(&self.window_obj));
        match self.eval_block_stmts(&stmts, &env, &this_val) {
            Ok(_) => {
                self.drain_microtasks()?;
                Ok(())
            }
            Err(EvalSignal::Return(_)) => {
                self.drain_microtasks()?;
                Ok(())
            }
            Err(EvalSignal::Throw(val)) => {
                Err(format!("Uncaught script error: {}", self.to_string_val(&val)))
            }
            Err(EvalSignal::Fatal(msg)) => Err(msg),
            Err(EvalSignal::Break | EvalSignal::Continue) => {
                Err("Illegal break or continue at top level".into())
            }
        }
    }

    pub fn dispatch_lifecycle_event(&mut self, event_name: &str) -> Result<(), String> {
        let event_obj = Rc::new(RefCell::new(JsObject::new()));
        {
            let mut e = event_obj.borrow_mut();
            e.set("type".into(), JsValue::String(event_name.into()));
            e.set("target".into(), JsValue::Object(Rc::clone(&self.document_obj)));
            e.set("preventDefault".into(), JsValue::Undefined);
            e.set("stopPropagation".into(), JsValue::Undefined);
        }
        let ev_val = JsValue::Object(event_obj);

        let doc_listeners = self
            .listeners
            .get(&(EventTargetKey::Document, event_name.to_string()))
            .cloned()
            .unwrap_or_default();
        for cb in doc_listeners {
            let this_v = JsValue::Object(Rc::clone(&self.document_obj));
            self.call_value_top(&cb, &this_v, std::slice::from_ref(&ev_val))?;
        }

        let win_listeners = self
            .listeners
            .get(&(EventTargetKey::Window, event_name.to_string()))
            .cloned()
            .unwrap_or_default();
        for cb in win_listeners {
            let this_v = JsValue::Object(Rc::clone(&self.window_obj));
            self.call_value_top(&cb, &this_v, std::slice::from_ref(&ev_val))?;
        }

        if event_name == "load" {
            let onload_prop = self.window_obj.borrow().get("onload");
            if let Some(cb) = onload_prop {
                if matches!(cb, JsValue::Function(_)) {
                    let this_v = JsValue::Object(Rc::clone(&self.window_obj));
                    self.call_value_top(&cb, &this_v, std::slice::from_ref(&ev_val))?;
                }
            }
            if let Some(body) = self.arena.find_first_tag(self.arena.root, "body") {
                if let Some(handler_src) = self.arena.get_attribute(body, "onload") {
                    if !handler_src.trim().is_empty() {
                        self.eval_script(&handler_src)?;
                    }
                }
            }
        }
        self.drain_microtasks()
    }

    pub fn run_timers_until(&mut self, max_virtual_ms: u64) -> Result<(), String> {
        // Always fire t=0 timers and initial RAF callbacks, plus advance up to max_virtual_ms.
        let mut fired_count = 0usize;
        loop {
            if let Err(EvalSignal::Fatal(msg)) = self.tick_budget() {
                return Err(msg);
            }
            // Pick earliest non-cancelled timer with due_ms <= max_virtual_ms
            let next_idx = self
                .timers
                .iter()
                .enumerate()
                .filter(|(_, t)| !t.cancelled && t.due_ms <= max_virtual_ms)
                .min_by_key(|(_, t)| (t.due_ms, t.id))
                .map(|(idx, _)| idx);

            let Some(idx) = next_idx else {
                break;
            };
            let entry = self.timers.remove(idx);
            self.virtual_time_ms = self.virtual_time_ms.max(entry.due_ms);
            let this_v = JsValue::Object(Rc::clone(&self.window_obj));
            let call_args = if entry.is_raf {
                vec![JsValue::Number(self.virtual_time_ms as f64)]
            } else {
                entry.args.clone()
            };
            self.call_value_top(&entry.callback, &this_v, &call_args)?;
            self.drain_microtasks()?;

            if let Some(interval) = entry.interval_ms {
                let next_due = entry.due_ms.saturating_add(interval.max(1));
                if next_due <= max_virtual_ms {
                    self.timers.push(TimerEntry {
                        due_ms: next_due,
                        ..entry
                    });
                }
            }
            fired_count += 1;
            if self.max_ops.is_some() && fired_count >= 10_000 {
                break;
            }
        }
        Ok(())
    }

    fn drain_microtasks(&mut self) -> Result<(), String> {
        let mut drained = 0usize;
        while !self.microtasks.is_empty() {
            let batch = std::mem::take(&mut self.microtasks);
            for (cb, args) in batch {
                let this_v = JsValue::Object(Rc::clone(&self.window_obj));
                self.call_value_top(&cb, &this_v, &args)?;
                drained += 1;
                if self.max_ops.is_some() && drained >= 10_000 {
                    return Err("JavaScript microtask queue exceeded safe bound".into());
                }
            }
        }
        Ok(())
    }

    fn call_value_top(
        &mut self,
        callee: &JsValue,
        this_val: &JsValue,
        args: &[JsValue],
    ) -> Result<JsValue, String> {
        match self.call_value(callee, this_val, args) {
            Ok(v) => Ok(v),
            Err(EvalSignal::Throw(v)) => {
                Err(format!("Uncaught script error: {}", self.to_string_val(&v)))
            }
            Err(EvalSignal::Fatal(msg)) => Err(msg),
            Err(_) => Ok(JsValue::Undefined),
        }
    }

    fn eval_block_stmts(
        &mut self,
        stmts: &[Stmt],
        env: &Rc<RefCell<Env>>,
        this_val: &JsValue,
    ) -> EvalResult<JsValue> {
        // Hoist function declarations in this block
        for stmt in stmts {
            if let Stmt::FuncDecl { name, params, body } = stmt {
                let func = JsValue::Function(Rc::new(JsFunction::User {
                    name: Some(name.clone()),
                    params: params.clone(),
                    body: body.clone(),
                    closure: Rc::clone(env),
                    bound_this: None,
                    is_arrow: false,
                    static_props: Rc::new(RefCell::new(JsObject::new())),
                    prototype: Rc::new(RefCell::new(JsObject::new())),
                }));
                env.borrow_mut().vars.insert(name.clone(), func);
            }
        }
        let mut last = JsValue::Undefined;
        for stmt in stmts {
            last = self.eval_stmt(stmt, env, this_val)?;
        }
        Ok(last)
    }

    fn eval_stmt(
        &mut self,
        stmt: &Stmt,
        env: &Rc<RefCell<Env>>,
        this_val: &JsValue,
    ) -> EvalResult<JsValue> {
        self.tick_budget()?;
        match stmt {
            Stmt::Empty => Ok(JsValue::Undefined),
            Stmt::Block(stmts) => {
                let child = Env::new(Some(Rc::clone(env)), false);
                self.eval_block_stmts(stmts, &child, this_val)
            }
            Stmt::VarDecl { kind, decls } => {
                for (pat, init) in decls {
                    let val = match init {
                        Some(expr) => self.eval_expr(expr, env, this_val)?,
                        None => JsValue::Undefined,
                    };
                    self.bind_pattern(pat, val, env, kind, this_val)?;
                }
                Ok(JsValue::Undefined)
            }
            Stmt::FuncDecl { .. } => Ok(JsValue::Undefined),
            Stmt::ClassDecl {
                name,
                super_class,
                methods,
            } => {
                self.eval_class_decl(name, super_class.as_deref(), methods, env)?;
                Ok(JsValue::Undefined)
            }
            Stmt::Expr(expr) => self.eval_expr(expr, env, this_val),
            Stmt::If {
                cond,
                then_branch,
                else_branch,
            } => {
                let c = self.eval_expr(cond, env, this_val)?;
                if is_truthy(&c) {
                    self.eval_stmt(then_branch, env, this_val)
                } else if let Some(eb) = else_branch {
                    self.eval_stmt(eb, env, this_val)
                } else {
                    Ok(JsValue::Undefined)
                }
            }
            Stmt::While { cond, body } => {
                loop {
                    self.tick_budget()?;
                    let c = self.eval_expr(cond, env, this_val)?;
                    if !is_truthy(&c) {
                        break;
                    }
                    match self.eval_stmt(body, env, this_val) {
                        Ok(_) => {}
                        Err(EvalSignal::Continue) => continue,
                        Err(EvalSignal::Break) => break,
                        Err(other) => return Err(other),
                    }
                }
                Ok(JsValue::Undefined)
            }
            Stmt::DoWhile { body, cond } => {
                loop {
                    self.tick_budget()?;
                    match self.eval_stmt(body, env, this_val) {
                        Ok(_) | Err(EvalSignal::Continue) => {}
                        Err(EvalSignal::Break) => break,
                        Err(other) => return Err(other),
                    }
                    let c = self.eval_expr(cond, env, this_val)?;
                    if !is_truthy(&c) {
                        break;
                    }
                }
                Ok(JsValue::Undefined)
            }
            Stmt::For {
                init,
                cond,
                update,
                body,
            } => {
                let loop_env = Env::new(Some(Rc::clone(env)), false);
                if let Some(init_stmt) = init {
                    self.eval_stmt(init_stmt, &loop_env, this_val)?;
                }
                loop {
                    self.tick_budget()?;
                    if let Some(c_expr) = cond {
                        let c = self.eval_expr(c_expr, &loop_env, this_val)?;
                        if !is_truthy(&c) {
                            break;
                        }
                    }
                    let iter_env = Env::new(Some(Rc::clone(&loop_env)), false);
                    match self.eval_stmt(body, &iter_env, this_val) {
                        Ok(_) | Err(EvalSignal::Continue) => {}
                        Err(EvalSignal::Break) => break,
                        Err(other) => return Err(other),
                    }
                    if let Some(upd) = update {
                        self.eval_expr(upd, &loop_env, this_val)?;
                    }
                }
                Ok(JsValue::Undefined)
            }
            Stmt::ForOf {
                kind,
                pattern,
                iterable,
                body,
            } => {
                let val = self.eval_expr(iterable, env, this_val)?;
                let items = self.value_to_iterable(&val)?;
                for item in items {
                    self.tick_budget()?;
                    let iter_env = Env::new(Some(Rc::clone(env)), false);
                    if let Some(vk) = kind {
                        self.bind_pattern(pattern, item, &iter_env, vk, this_val)?;
                    } else if let Pattern::Ident(name) = pattern {
                        self.assign_ident(name, item, env);
                    }
                    match self.eval_stmt(body, &iter_env, this_val) {
                        Ok(_) | Err(EvalSignal::Continue) => {}
                        Err(EvalSignal::Break) => break,
                        Err(other) => return Err(other),
                    }
                }
                Ok(JsValue::Undefined)
            }
            Stmt::ForIn {
                kind,
                pattern,
                object,
                body,
            } => {
                let val = self.eval_expr(object, env, this_val)?;
                let keys: Vec<String> = match &val {
                    JsValue::Object(obj) => obj.borrow().props.keys().cloned().collect(),
                    JsValue::Array(arr) => (0..arr.borrow().len()).map(|i| i.to_string()).collect(),
                    JsValue::TypedArray { length, .. } => (0..*length).map(|i| i.to_string()).collect(),
                    _ => Vec::new(),
                };
                for key in keys {
                    self.tick_budget()?;
                    let iter_env = Env::new(Some(Rc::clone(env)), false);
                    if let Some(vk) = kind {
                        self.bind_pattern(pattern, JsValue::String(key), &iter_env, vk, this_val)?;
                    } else if let Pattern::Ident(name) = pattern {
                        self.assign_ident(name, JsValue::String(key), env);
                    }
                    match self.eval_stmt(body, &iter_env, this_val) {
                        Ok(_) | Err(EvalSignal::Continue) => {}
                        Err(EvalSignal::Break) => break,
                        Err(other) => return Err(other),
                    }
                }
                Ok(JsValue::Undefined)
            }
            Stmt::Switch {
                discriminant,
                cases,
            } => {
                let disc = self.eval_expr(discriminant, env, this_val)?;
                let mut matched_idx = None;
                let mut default_idx = None;
                for (i, (test, _)) in cases.iter().enumerate() {
                    if let Some(t) = test {
                        let tv = self.eval_expr(t, env, this_val)?;
                        if strict_eq(&disc, &tv) {
                            matched_idx = Some(i);
                            break;
                        }
                    } else {
                        default_idx = Some(i);
                    }
                }
                let start = matched_idx.or(default_idx);
                if let Some(start_i) = start {
                    let switch_env = Env::new(Some(Rc::clone(env)), false);
                    for (_, stmts) in &cases[start_i..] {
                        match self.eval_block_stmts(stmts, &switch_env, this_val) {
                            Ok(_) => {}
                            Err(EvalSignal::Break) => break,
                            Err(other) => return Err(other),
                        }
                    }
                }
                Ok(JsValue::Undefined)
            }
            Stmt::Return(expr) => {
                let v = match expr {
                    Some(e) => self.eval_expr(e, env, this_val)?,
                    None => JsValue::Undefined,
                };
                Err(EvalSignal::Return(v))
            }
            Stmt::Break => Err(EvalSignal::Break),
            Stmt::Continue => Err(EvalSignal::Continue),
            Stmt::Throw(expr) => {
                let v = self.eval_expr(expr, env, this_val)?;
                Err(EvalSignal::Throw(v))
            }
            Stmt::Try {
                try_block,
                catch_param,
                catch_block,
                finally_block,
            } => {
                let try_env = Env::new(Some(Rc::clone(env)), false);
                let mut outcome = self.eval_block_stmts(try_block, &try_env, this_val);
                if let Err(EvalSignal::Throw(thrown)) = outcome {
                    if let Some(cb) = catch_block {
                        let catch_env = Env::new(Some(Rc::clone(env)), false);
                        if let Some(pname) = catch_param {
                            catch_env.borrow_mut().vars.insert(pname.clone(), thrown);
                        }
                        outcome = self.eval_block_stmts(cb, &catch_env, this_val);
                    } else {
                        outcome = Err(EvalSignal::Throw(thrown));
                    }
                }
                if let Some(fb) = finally_block {
                    let fin_env = Env::new(Some(Rc::clone(env)), false);
                    let fin_res = self.eval_block_stmts(fb, &fin_env, this_val);
                    if let Err(sig) = fin_res {
                        return Err(sig);
                    }
                }
                outcome
            }
        }
    }

    fn eval_class_decl(
        &mut self,
        name: &str,
        super_class: Option<&str>,
        methods: &[ClassMethod],
        env: &Rc<RefCell<Env>>,
    ) -> EvalResult<()> {
        let prototype = Rc::new(RefCell::new(JsObject::new()));
        if let Some(sup_name) = super_class {
            if let Some(JsValue::Function(f)) = env.borrow().get(sup_name) {
                if let JsFunction::User {
                    prototype: sup_proto,
                    ..
                } = f.as_ref()
                {
                    prototype.borrow_mut().proto = Some(Rc::clone(sup_proto));
                }
            }
        }
        let static_props = Rc::new(RefCell::new(JsObject::new()));
        let mut ctor_params = Vec::new();
        let mut ctor_body = Vec::new();
        for m in methods {
            if !m.is_static && m.name == "constructor" {
                ctor_params = m.params.clone();
                ctor_body = m.body.clone();
                continue;
            }
            let func = JsValue::Function(Rc::new(JsFunction::User {
                name: Some(m.name.clone()),
                params: m.params.clone(),
                body: m.body.clone(),
                closure: Rc::clone(env),
                bound_this: None,
                is_arrow: false,
                static_props: Rc::new(RefCell::new(JsObject::new())),
                prototype: Rc::new(RefCell::new(JsObject::new())),
            }));
            if m.is_static {
                static_props.borrow_mut().set(m.name.clone(), func);
            } else {
                prototype.borrow_mut().set(m.name.clone(), func);
            }
        }
        let ctor = JsValue::Function(Rc::new(JsFunction::User {
            name: Some(name.to_string()),
            params: ctor_params,
            body: ctor_body,
            closure: Rc::clone(env),
            bound_this: None,
            is_arrow: false,
            static_props,
            prototype,
        }));
        env.borrow_mut().vars.insert(name.to_string(), ctor);
        Ok(())
    }

    fn bind_pattern(
        &mut self,
        pat: &Pattern,
        val: JsValue,
        env: &Rc<RefCell<Env>>,
        kind: &VarKind,
        this_val: &JsValue,
    ) -> EvalResult<()> {
        match pat {
            Pattern::Ident(name) => {
                match kind {
                    VarKind::Var => Env::define_var(env, name.clone(), val),
                    VarKind::Let | VarKind::Const => {
                        env.borrow_mut().vars.insert(name.clone(), val);
                    }
                }
                Ok(())
            }
            Pattern::Array(items, rest) => {
                let elems = self.value_to_iterable(&val)?;
                for (i, item_pat) in items.iter().enumerate() {
                    if let Some(p) = item_pat {
                        let v = elems.get(i).cloned().unwrap_or(JsValue::Undefined);
                        self.bind_pattern(p, v, env, kind, this_val)?;
                    }
                }
                if let Some(rp) = rest {
                    let tail = if items.len() < elems.len() {
                        elems[items.len()..].to_vec()
                    } else {
                        Vec::new()
                    };
                    self.bind_pattern(
                        rp,
                        JsValue::Array(Rc::new(RefCell::new(tail))),
                        env,
                        kind,
                        this_val,
                    )?;
                }
                Ok(())
            }
            Pattern::Object(entries) => {
                for (key, sub_pat, default) in entries {
                    let mut v = self.get_property(&val, key)?;
                    if matches!(v, JsValue::Undefined) {
                        if let Some(def_expr) = default {
                            v = self.eval_expr(def_expr, env, this_val)?;
                        }
                    }
                    self.bind_pattern(sub_pat, v, env, kind, this_val)?;
                }
                Ok(())
            }
        }
    }

    fn assign_ident(&mut self, name: &str, val: JsValue, env: &Rc<RefCell<Env>>) {
        if !env.borrow_mut().set_existing(name, val.clone()) {
            self.global_env.borrow_mut().vars.insert(name.to_string(), val);
        }
    }

    fn eval_expr(
        &mut self,
        expr: &Expr,
        env: &Rc<RefCell<Env>>,
        this_val: &JsValue,
    ) -> EvalResult<JsValue> {
        self.tick_budget()?;
        match expr {
            Expr::Number(n) => Ok(JsValue::Number(*n)),
            Expr::String(s) => Ok(JsValue::String(s.clone())),
            Expr::Bool(b) => Ok(JsValue::Bool(*b)),
            Expr::Null => Ok(JsValue::Null),
            Expr::Regex(p, f) => Ok(JsValue::Regex(p.clone(), f.clone())),
            Expr::This => Ok(this_val.clone()),
            Expr::Ident(name) => {
                if let Some(v) = env.borrow().get(name) {
                    Ok(v)
                } else if let Some(v) = self.window_obj.borrow().get(name) {
                    Ok(v)
                } else {
                    Ok(JsValue::Undefined)
                }
            }
            Expr::Template(parts) => {
                let mut out = String::new();
                for part in parts {
                    match part {
                        TemplatePart::Literal(s) => out.push_str(s),
                        TemplatePart::Expr(e) => {
                            let v = self.eval_expr(e, env, this_val)?;
                            out.push_str(&self.to_string_val(&v));
                        }
                    }
                }
                Ok(JsValue::String(out))
            }
            Expr::Array(items) => {
                let mut vals = Vec::new();
                for item in items {
                    match item {
                        CallArg::Expr(e) => vals.push(self.eval_expr(e, env, this_val)?),
                        CallArg::Spread(e) => {
                            let v = self.eval_expr(e, env, this_val)?;
                            vals.extend(self.value_to_iterable(&v)?);
                        }
                    }
                }
                Ok(JsValue::Array(Rc::new(RefCell::new(vals))))
            }
            Expr::Object(entries) => {
                let obj = Rc::new(RefCell::new(JsObject::new()));
                for entry in entries {
                    match entry {
                        ObjEntry::Prop { key, value } => {
                            let kv = self.eval_expr(key, env, this_val)?;
                            let k = self.to_string_val(&kv);
                            let v = self.eval_expr(value, env, this_val)?;
                            obj.borrow_mut().set(k, v);
                        }
                        ObjEntry::Spread(e) => {
                            let sv = self.eval_expr(e, env, this_val)?;
                            if let JsValue::Object(src) = sv {
                                for (k, v) in src.borrow().props.iter() {
                                    obj.borrow_mut().set(k.clone(), v.clone());
                                }
                            }
                        }
                    }
                }
                Ok(JsValue::Object(obj))
            }
            Expr::FuncExpr { name, params, body } => Ok(JsValue::Function(Rc::new(
                JsFunction::User {
                    name: name.clone(),
                    params: params.clone(),
                    body: body.clone(),
                    closure: Rc::clone(env),
                    bound_this: None,
                    is_arrow: false,
                    static_props: Rc::new(RefCell::new(JsObject::new())),
                    prototype: Rc::new(RefCell::new(JsObject::new())),
                },
            ))),
            Expr::ArrowFunc { params, body } => Ok(JsValue::Function(Rc::new(
                JsFunction::User {
                    name: None,
                    params: params.clone(),
                    body: body.clone(),
                    closure: Rc::clone(env),
                    bound_this: Some(this_val.clone()),
                    is_arrow: true,
                    static_props: Rc::new(RefCell::new(JsObject::new())),
                    prototype: Rc::new(RefCell::new(JsObject::new())),
                },
            ))),
            Expr::Unary { op, expr } => {
                match op {
                    UnaryOp::Typeof => {
                        let val = match expr.as_ref() {
                            Expr::Ident(name) => env
                                .borrow()
                                .get(name)
                                .or_else(|| self.window_obj.borrow().get(name))
                                .unwrap_or(JsValue::Undefined),
                            other => self.eval_expr(other, env, this_val)?,
                        };
                        Ok(JsValue::String(typeof_val(&val).to_string()))
                    }
                    UnaryOp::Void => {
                        let _ = self.eval_expr(expr, env, this_val)?;
                        Ok(JsValue::Undefined)
                    }
                    UnaryOp::Delete => {
                        match expr.as_ref() {
                            Expr::Member {
                                object, property, ..
                            } => {
                                let obj = self.eval_expr(object, env, this_val)?;
                                if let JsValue::Object(o) = obj {
                                    o.borrow_mut().props.remove(property);
                                }
                            }
                            Expr::Index { object, index, .. } => {
                                let obj = self.eval_expr(object, env, this_val)?;
                                let idx = self.eval_expr(index, env, this_val)?;
                                let key = self.to_string_val(&idx);
                                if let JsValue::Object(o) = obj {
                                    o.borrow_mut().props.remove(&key);
                                }
                            }
                            _ => {}
                        }
                        Ok(JsValue::Bool(true))
                    }
                    UnaryOp::Await => {
                        let value = self.eval_expr(expr, env, this_val)?;
                        if !self.microtasks.is_empty() {
                            self.drain_microtasks()
                                .map_err(|e| EvalSignal::Throw(JsValue::String(e)))?;
                        }
                        browser::settled(value)
                    }
                    UnaryOp::Not => {
                        let v = self.eval_expr(expr, env, this_val)?;
                        Ok(JsValue::Bool(!is_truthy(&v)))
                    }
                    UnaryOp::Neg => {
                        let v = self.eval_expr(expr, env, this_val)?;
                        Ok(JsValue::Number(-to_number(&v)))
                    }
                    UnaryOp::Pos => {
                        let v = self.eval_expr(expr, env, this_val)?;
                        Ok(JsValue::Number(to_number(&v)))
                    }
                    UnaryOp::BitNot => {
                        let v = self.eval_expr(expr, env, this_val)?;
                        Ok(JsValue::Number((!(to_i32(&v))) as f64))
                    }
                }
            }
            Expr::Update { op, prefix, target } => {
                let delta = match op {
                    UpdateOp::Inc => 1.0,
                    UpdateOp::Dec => -1.0,
                };
                let old_val = self.eval_expr(target, env, this_val)?;
                let old_num = to_number(&old_val);
                let new_num = old_num + delta;
                self.assign_target(target, JsValue::Number(new_num), env, this_val)?;
                Ok(JsValue::Number(if *prefix { new_num } else { old_num }))
            }
            Expr::Binary { op, left, right } => {
                let lv = self.eval_expr(left, env, this_val)?;
                let rv = self.eval_expr(right, env, this_val)?;
                self.eval_binary(*op, lv, rv)
            }
            Expr::Logical { op, left, right } => {
                let lv = self.eval_expr(left, env, this_val)?;
                match op {
                    LogicalOp::And => {
                        if is_truthy(&lv) {
                            self.eval_expr(right, env, this_val)
                        } else {
                            Ok(lv)
                        }
                    }
                    LogicalOp::Or => {
                        if is_truthy(&lv) {
                            Ok(lv)
                        } else {
                            self.eval_expr(right, env, this_val)
                        }
                    }
                    LogicalOp::Nullish => {
                        if matches!(lv, JsValue::Null | JsValue::Undefined) {
                            self.eval_expr(right, env, this_val)
                        } else {
                            Ok(lv)
                        }
                    }
                }
            }
            Expr::Conditional {
                cond,
                then_expr,
                else_expr,
            } => {
                let c = self.eval_expr(cond, env, this_val)?;
                if is_truthy(&c) {
                    self.eval_expr(then_expr, env, this_val)
                } else {
                    self.eval_expr(else_expr, env, this_val)
                }
            }
            Expr::Assign { op, target, value } => {
                if *op == AssignOp::Assign {
                    let val = self.eval_expr(value, env, this_val)?;
                    self.assign_target(target, val.clone(), env, this_val)?;
                    return Ok(val);
                }
                let cur = self.eval_expr(target, env, this_val)?;
                let new_val = match op {
                    AssignOp::And => {
                        if is_truthy(&cur) {
                            self.eval_expr(value, env, this_val)?
                        } else {
                            return Ok(cur);
                        }
                    }
                    AssignOp::Or => {
                        if is_truthy(&cur) {
                            return Ok(cur);
                        } else {
                            self.eval_expr(value, env, this_val)?
                        }
                    }
                    AssignOp::Nullish => {
                        if matches!(cur, JsValue::Null | JsValue::Undefined) {
                            self.eval_expr(value, env, this_val)?
                        } else {
                            return Ok(cur);
                        }
                    }
                    other => {
                        let rhs = self.eval_expr(value, env, this_val)?;
                        let bop = match other {
                            AssignOp::Add => BinOp::Add,
                            AssignOp::Sub => BinOp::Sub,
                            AssignOp::Mul => BinOp::Mul,
                            AssignOp::Div => BinOp::Div,
                            AssignOp::Rem => BinOp::Rem,
                            AssignOp::Pow => BinOp::Pow,
                            AssignOp::BitAnd => BinOp::BitAnd,
                            AssignOp::BitOr => BinOp::BitOr,
                            AssignOp::BitXor => BinOp::BitXor,
                            AssignOp::Shl => BinOp::Shl,
                            AssignOp::Shr => BinOp::Shr,
                            AssignOp::Ushr => BinOp::Ushr,
                            _ => BinOp::Add,
                        };
                        self.eval_binary(bop, cur, rhs)?
                    }
                };
                self.assign_target(target, new_val.clone(), env, this_val)?;
                Ok(new_val)
            }
            Expr::Member {
                object,
                property,
                optional,
            } => {
                let obj = self.eval_expr(object, env, this_val)?;
                if *optional && matches!(obj, JsValue::Null | JsValue::Undefined) {
                    return Ok(JsValue::Undefined);
                }
                self.get_property(&obj, property)
            }
            Expr::Index {
                object,
                index,
                optional,
            } => {
                let obj = self.eval_expr(object, env, this_val)?;
                if *optional && matches!(obj, JsValue::Null | JsValue::Undefined) {
                    return Ok(JsValue::Undefined);
                }
                let idx = self.eval_expr(index, env, this_val)?;
                let key = self.to_string_val(&idx);
                self.get_property(&obj, &key)
            }
            Expr::Call {
                callee,
                args,
                optional,
            } => {
                let eval_args = self.eval_call_args(args, env, this_val)?;
                match callee.as_ref() {
                    Expr::Member {
                        object,
                        property,
                        optional: mem_opt,
                    } => {
                        let receiver = self.eval_expr(object, env, this_val)?;
                        if (*mem_opt || *optional)
                            && matches!(receiver, JsValue::Null | JsValue::Undefined)
                        {
                            return Ok(JsValue::Undefined);
                        }
                        self.call_method(&receiver, property, &eval_args)
                    }
                    Expr::Index {
                        object,
                        index,
                        optional: idx_opt,
                    } => {
                        let receiver = self.eval_expr(object, env, this_val)?;
                        if (*idx_opt || *optional)
                            && matches!(receiver, JsValue::Null | JsValue::Undefined)
                        {
                            return Ok(JsValue::Undefined);
                        }
                        let idx_val = self.eval_expr(index, env, this_val)?;
                        let prop = self.to_string_val(&idx_val);
                        self.call_method(&receiver, &prop, &eval_args)
                    }
                    other => {
                        let func = self.eval_expr(other, env, this_val)?;
                        if *optional && matches!(func, JsValue::Null | JsValue::Undefined) {
                            return Ok(JsValue::Undefined);
                        }
                        let global_this = JsValue::Object(Rc::clone(&self.window_obj));
                        self.call_value(&func, &global_this, &eval_args)
                    }
                }
            }
            Expr::New { callee, args } => {
                let ctor = self.eval_expr(callee, env, this_val)?;
                let eval_args = self.eval_call_args(args, env, this_val)?;
                self.construct_value(&ctor, &eval_args)
            }
            Expr::Sequence(exprs) => {
                let mut last = JsValue::Undefined;
                for e in exprs {
                    last = self.eval_expr(e, env, this_val)?;
                }
                Ok(last)
            }
        }
    }

    fn eval_call_args(
        &mut self,
        args: &[CallArg],
        env: &Rc<RefCell<Env>>,
        this_val: &JsValue,
    ) -> EvalResult<Vec<JsValue>> {
        let mut out = Vec::with_capacity(args.len());
        for a in args {
            match a {
                CallArg::Expr(e) => out.push(self.eval_expr(e, env, this_val)?),
                CallArg::Spread(e) => {
                    let v = self.eval_expr(e, env, this_val)?;
                    out.extend(self.value_to_iterable(&v)?);
                }
            }
        }
        Ok(out)
    }

    fn assign_target(
        &mut self,
        target: &Expr,
        val: JsValue,
        env: &Rc<RefCell<Env>>,
        this_val: &JsValue,
    ) -> EvalResult<()> {
        match target {
            Expr::Ident(name) => {
                self.assign_ident(name, val, env);
                Ok(())
            }
            Expr::Member {
                object, property, ..
            } => {
                let obj = self.eval_expr(object, env, this_val)?;
                self.set_property(&obj, property, val)
            }
            Expr::Index { object, index, .. } => {
                let obj = self.eval_expr(object, env, this_val)?;
                let idx = self.eval_expr(index, env, this_val)?;
                let key = self.to_string_val(&idx);
                self.set_property(&obj, &key, val)
            }
            _ => Ok(()),
        }
    }

    fn eval_binary(&mut self, op: BinOp, lv: JsValue, rv: JsValue) -> EvalResult<JsValue> {
        Ok(match op {
            BinOp::Add => {
                if matches!(lv, JsValue::String(_)) || matches!(rv, JsValue::String(_)) {
                    let mut s = self.to_string_val(&lv);
                    s.push_str(&self.to_string_val(&rv));
                    JsValue::String(s)
                } else {
                    JsValue::Number(to_number(&lv) + to_number(&rv))
                }
            }
            BinOp::Sub => JsValue::Number(to_number(&lv) - to_number(&rv)),
            BinOp::Mul => JsValue::Number(to_number(&lv) * to_number(&rv)),
            BinOp::Div => JsValue::Number(to_number(&lv) / to_number(&rv)),
            BinOp::Rem => JsValue::Number(to_number(&lv) % to_number(&rv)),
            BinOp::Pow => JsValue::Number(to_number(&lv).powf(to_number(&rv))),
            BinOp::StrictEq => JsValue::Bool(strict_eq(&lv, &rv)),
            BinOp::StrictNotEq => JsValue::Bool(!strict_eq(&lv, &rv)),
            BinOp::Eq => JsValue::Bool(loose_eq(&lv, &rv)),
            BinOp::NotEq => JsValue::Bool(!loose_eq(&lv, &rv)),
            BinOp::Lt => match (&lv, &rv) {
                (JsValue::String(a), JsValue::String(b)) => JsValue::Bool(a < b),
                _ => JsValue::Bool(to_number(&lv) < to_number(&rv)),
            },
            BinOp::LtEq => match (&lv, &rv) {
                (JsValue::String(a), JsValue::String(b)) => JsValue::Bool(a <= b),
                _ => JsValue::Bool(to_number(&lv) <= to_number(&rv)),
            },
            BinOp::Gt => match (&lv, &rv) {
                (JsValue::String(a), JsValue::String(b)) => JsValue::Bool(a > b),
                _ => JsValue::Bool(to_number(&lv) > to_number(&rv)),
            },
            BinOp::GtEq => match (&lv, &rv) {
                (JsValue::String(a), JsValue::String(b)) => JsValue::Bool(a >= b),
                _ => JsValue::Bool(to_number(&lv) >= to_number(&rv)),
            },
            BinOp::BitAnd => JsValue::Number((to_i32(&lv) & to_i32(&rv)) as f64),
            BinOp::BitOr => JsValue::Number((to_i32(&lv) | to_i32(&rv)) as f64),
            BinOp::BitXor => JsValue::Number((to_i32(&lv) ^ to_i32(&rv)) as f64),
            BinOp::Shl => JsValue::Number((to_i32(&lv) << ((to_u32(&rv)) & 31)) as f64),
            BinOp::Shr => JsValue::Number((to_i32(&lv) >> ((to_u32(&rv)) & 31)) as f64),
            BinOp::Ushr => JsValue::Number((to_u32(&lv) >> ((to_u32(&rv)) & 31)) as f64),
            BinOp::In => {
                let key = self.to_string_val(&lv);
                let exists = match &rv {
                    JsValue::Object(o) => o.borrow().has(&key),
                    JsValue::Array(a) => key
                        .parse::<usize>()
                        .is_ok_and(|i| i < a.borrow().len()),
                    JsValue::TypedArray { length, .. } => {
                        key.parse::<usize>().is_ok_and(|i| i < *length)
                    }
                    _ => false,
                };
                JsValue::Bool(exists)
            }
            BinOp::Instanceof => {
                let matched = match (&lv, &rv) {
                    (JsValue::Array(_), JsValue::Function(f)) => {
                        matches!(f.as_ref(), JsFunction::Native { kind: NativeFn::ArrayCtor, .. })
                    }
                    (JsValue::ArrayBuffer(_), JsValue::Function(f)) => {
                        matches!(f.as_ref(), JsFunction::Native { _name, .. } if _name == "ArrayBuffer")
                    }
                    (JsValue::TypedArray { kind, .. }, JsValue::Function(f)) => {
                        matches!(f.as_ref(), JsFunction::Native { _name, .. } if _name == kind.name())
                    }
                    (JsValue::Map(_), JsValue::Function(f)) => {
                        matches!(f.as_ref(), JsFunction::Native { kind: NativeFn::MapCtor, .. })
                    }
                    (JsValue::Set(_), JsValue::Function(f)) => {
                        matches!(f.as_ref(), JsFunction::Native { kind: NativeFn::SetCtor, .. })
                    }
                    (JsValue::Promise(_), JsValue::Function(f)) => {
                        matches!(f.as_ref(), JsFunction::Native { kind: NativeFn::PromiseCtor, .. })
                    }
                    (JsValue::Object(o), JsValue::Function(f)) => match f.as_ref() {
                        JsFunction::User { prototype, .. } => {
                            let mut cur = o.borrow().proto.clone();
                            let mut found = false;
                            while let Some(p) = cur {
                                if Rc::ptr_eq(&p, prototype) {
                                    found = true;
                                    break;
                                }
                                cur = p.borrow().proto.clone();
                            }
                            found
                        }
                        JsFunction::Native { kind: NativeFn::ErrorCtor(expected), .. } => {
                            if o.borrow().tag.as_deref() != Some("Error") {
                                false
                            } else if expected == "Error" {
                                true
                            } else {
                                o.borrow()
                                    .get("name")
                                    .is_some_and(|v| matches!(v, JsValue::String(s) if &s == expected))
                            }
                        }
                        JsFunction::Native { kind: NativeFn::DateCtor, .. } => {
                            o.borrow().tag.as_deref() == Some("Date")
                        }
                        JsFunction::Native { _name, .. } => {
                            o.borrow().tag.as_deref() == Some(_name.as_str())
                        }
                    },
                    _ => false,
                };
                JsValue::Bool(matched)
            }
        })
    }

    fn construct_value(&mut self, ctor: &JsValue, args: &[JsValue]) -> EvalResult<JsValue> {
        match ctor {
            JsValue::Function(func) => match func.as_ref() {
                JsFunction::User { prototype, .. } => {
                    let instance = Rc::new(RefCell::new(JsObject {
                        props: BTreeMap::new(),
                        proto: Some(Rc::clone(prototype)),
                        tag: None,
                    }));
                    let inst_val = JsValue::Object(Rc::clone(&instance));
                    let res = self.call_value(ctor, &inst_val, args)?;
                    if matches!(res, JsValue::Object(_) | JsValue::Array(_) | JsValue::Function(_))
                    {
                        Ok(res)
                    } else {
                        Ok(inst_val)
                    }
                }
                JsFunction::Native { kind, .. } => self.call_native(kind, &JsValue::Undefined, args),
            },
            _ => Err(EvalSignal::Throw(JsValue::String(
                "Target is not a constructor".into(),
            ))),
        }
    }

    fn call_value(
        &mut self,
        callee: &JsValue,
        this_val: &JsValue,
        args: &[JsValue],
    ) -> EvalResult<JsValue> {
        self.tick_budget()?;
        let JsValue::Function(func) = callee else {
            return Err(EvalSignal::Throw(JsValue::String(format!(
                "{} is not a function",
                self.to_string_val(callee)
            ))));
        };
        if self.call_depth >= MAX_CALL_DEPTH {
            return Err(EvalSignal::Fatal(
                "Maximum JavaScript call stack size exceeded".into(),
            ));
        }
        self.call_depth += 1;
        let res = match func.as_ref() {
            JsFunction::User {
                name,
                params,
                body,
                closure,
                bound_this,
                ..
            } => {
                let fn_env = Env::new(Some(Rc::clone(closure)), true);
                if let Some(n) = name {
                    fn_env
                        .borrow_mut()
                        .vars
                        .insert(n.clone(), JsValue::Function(Rc::clone(func)));
                }
                fn_env.borrow_mut().vars.insert(
                    "arguments".into(),
                    JsValue::Array(Rc::new(RefCell::new(args.to_vec()))),
                );
                let effective_this = bound_this.as_ref().unwrap_or(this_val).clone();
                for (i, param) in params.iter().enumerate() {
                    let arg_val = if param.rest {
                        let tail = if i < args.len() {
                            args[i..].to_vec()
                        } else {
                            Vec::new()
                        };
                        JsValue::Array(Rc::new(RefCell::new(tail)))
                    } else {
                        let raw = args.get(i).cloned().unwrap_or(JsValue::Undefined);
                        if matches!(raw, JsValue::Undefined) {
                            if let Some(def) = &param.default {
                                self.eval_expr(def, &fn_env, &effective_this)?
                            } else {
                                JsValue::Undefined
                            }
                        } else {
                            raw
                        }
                    };
                    self.bind_pattern(
                        &param.pattern,
                        arg_val,
                        &fn_env,
                        &VarKind::Let,
                        &effective_this,
                    )?;
                }
                match self.eval_block_stmts(body, &fn_env, &effective_this) {
                    Ok(_) => Ok(JsValue::Undefined),
                    Err(EvalSignal::Return(v)) => Ok(v),
                    Err(other) => Err(other),
                }
            }
            JsFunction::Native { kind, .. } => self.call_native(kind, this_val, args),
        };
        self.call_depth -= 1;
        res
    }

    fn get_property(&mut self, obj: &JsValue, key: &str) -> EvalResult<JsValue> {
        match obj {
            JsValue::Undefined | JsValue::Null => Ok(JsValue::Undefined),
            JsValue::String(s) => {
                if key == "length" {
                    return Ok(JsValue::Number(s.chars().count() as f64));
                }
                if let Ok(idx) = key.parse::<usize>() {
                    return Ok(s
                        .chars()
                        .nth(idx)
                        .map(|c| JsValue::String(c.to_string()))
                        .unwrap_or(JsValue::Undefined));
                }
                Ok(JsValue::Undefined)
            }
            JsValue::Array(arr) => {
                if key == "length" {
                    return Ok(JsValue::Number(arr.borrow().len() as f64));
                }
                if let Ok(idx) = key.parse::<usize>() {
                    return Ok(arr
                        .borrow()
                        .get(idx)
                        .cloned()
                        .unwrap_or(JsValue::Undefined));
                }
                Ok(JsValue::Undefined)
            }
            JsValue::ArrayBuffer(buf) => match key {
                "byteLength" => Ok(JsValue::Number(buf.borrow().len() as f64)),
                _ => Ok(JsValue::Undefined),
            },
            JsValue::TypedArray {
                kind,
                buffer,
                byte_offset,
                length,
            } => {
                match key {
                    "length" => return Ok(JsValue::Number(*length as f64)),
                    "byteOffset" => return Ok(JsValue::Number(*byte_offset as f64)),
                    "byteLength" => {
                        return Ok(JsValue::Number((*length * kind.byte_size()) as f64))
                    }
                    "BYTES_PER_ELEMENT" => return Ok(JsValue::Number(kind.byte_size() as f64)),
                    "buffer" => return Ok(JsValue::ArrayBuffer(Rc::clone(buffer))),
                    _ => {}
                }
                if let Ok(idx) = key.parse::<usize>() {
                    if idx < *length {
                        if let Some(val) = kind.read(&buffer.borrow(), *byte_offset, idx) {
                            return Ok(JsValue::Number(val));
                        }
                    }
                }
                Ok(JsValue::Undefined)
            }
            JsValue::Map(m) => {
                if key == "size" {
                    return Ok(JsValue::Number(m.borrow().len() as f64));
                }
                Ok(JsValue::Undefined)
            }
            JsValue::Set(s) => {
                if key == "size" {
                    return Ok(JsValue::Number(s.borrow().len() as f64));
                }
                Ok(JsValue::Undefined)
            }
            JsValue::Regex(p, f) => match key {
                "source" => Ok(JsValue::String(p.clone())),
                "flags" => Ok(JsValue::String(f.clone())),
                "global" => Ok(JsValue::Bool(f.contains('g'))),
                "ignoreCase" => Ok(JsValue::Bool(f.contains('i'))),
                _ => Ok(JsValue::Undefined),
            },
            JsValue::Function(f) => match f.as_ref() {
                JsFunction::Native { kind, .. } => {
                    let native = |n: &str, k: NativeFn| {
                        JsValue::Function(Rc::new(JsFunction::Native {
                            _name: n.into(),
                            kind: k,
                        }))
                    };
                    match kind {
                        NativeFn::ObjectCtor => Ok(native(key, NativeFn::ObjectStatic(key.into()))),
                        NativeFn::ArrayCtor => Ok(native(key, NativeFn::ArrayStatic(key.into()))),
                        NativeFn::NumberCtor => match key {
                            "MAX_SAFE_INTEGER" => Ok(JsValue::Number(9_007_199_254_740_991.0)),
                            "MIN_SAFE_INTEGER" => Ok(JsValue::Number(-9_007_199_254_740_991.0)),
                            "NaN" => Ok(JsValue::Number(f64::NAN)),
                            "POSITIVE_INFINITY" => Ok(JsValue::Number(f64::INFINITY)),
                            "NEGATIVE_INFINITY" => Ok(JsValue::Number(f64::NEG_INFINITY)),
                            _ => Ok(native(key, NativeFn::NumberStatic(key.into()))),
                        },
                        NativeFn::StringCtor => Ok(native(key, NativeFn::StringStatic(key.into()))),
                        NativeFn::DateCtor if key == "now" => Ok(native("now", NativeFn::DateNow)),
                        NativeFn::PromiseCtor => match key {
                            "resolve" => Ok(native("resolve", NativeFn::PromiseResolve)),
                            "reject" => Ok(native("reject", NativeFn::PromiseReject)),
                            "all" => Ok(native("all", NativeFn::PromiseAll)),
                            _ => Ok(JsValue::Undefined),
                        },
                        NativeFn::HostCtor { statics, .. } => Ok(statics
                            .borrow()
                            .get(key)
                            .unwrap_or(JsValue::Undefined)),
                        _ => Ok(JsValue::Undefined),
                    }
                }
                JsFunction::User {
                    static_props,
                    prototype,
                    name,
                    ..
                } => {
                    if key == "prototype" {
                        return Ok(JsValue::Object(Rc::clone(prototype)));
                    }
                    if key == "name" {
                        return Ok(JsValue::String(name.clone().unwrap_or_default()));
                    }
                    Ok(static_props
                        .borrow()
                        .get(key)
                        .unwrap_or(JsValue::Undefined))
                }
            },
            JsValue::Object(o) => {
                // Live getters on Document / Storage
                if Rc::ptr_eq(o, &self.document_obj) {
                    match key {
                        "documentElement" => {
                            return Ok(self
                                .arena
                                .find_first_tag(self.arena.root, "html")
                                .map(JsValue::DomNode)
                                .unwrap_or(JsValue::Null));
                        }
                        "head" => {
                            return Ok(self
                                .arena
                                .find_first_tag(self.arena.root, "head")
                                .map(JsValue::DomNode)
                                .unwrap_or(JsValue::Null));
                        }
                        "body" => {
                            return Ok(self
                                .arena
                                .find_first_tag(self.arena.root, "body")
                                .map(JsValue::DomNode)
                                .unwrap_or(JsValue::Null));
                        }
                        "title" => {
                            let t = self
                                .arena
                                .document_title_override
                                .clone()
                                .or_else(|| {
                                    self.arena
                                        .find_first_tag(self.arena.root, "title")
                                        .map(|tid| self.arena.text_content(tid))
                                })
                                .unwrap_or_default();
                            return Ok(JsValue::String(t));
                        }
                        "readyState" => return Ok(JsValue::String(self.ready_state.clone())),
                        "URL" | "documentURI" => return Ok(JsValue::String(self.base_url.clone())),
                        "children" => {
                            return Ok(JsValue::DomCollection(
                                self.arena.element_children(self.arena.root),
                            ));
                        }
                        _ => {}
                    }
                }
                let tag = o.borrow().tag.clone();
                if tag.as_deref() == Some("LocalStorage") && key == "length" {
                    return Ok(JsValue::Number(self.local_storage.len() as f64));
                }
                if tag.as_deref() == Some("SessionStorage") && key == "length" {
                    return Ok(JsValue::Number(self.session_storage.len() as f64));
                }
                Ok(o.borrow().get(key).unwrap_or(JsValue::Undefined))
            }
            JsValue::DomNode(id) => Ok(self.get_dom_property(*id, key)),
            JsValue::DomCollection(list) => {
                if key == "length" {
                    return Ok(JsValue::Number(list.len() as f64));
                }
                if let Ok(idx) = key.parse::<usize>() {
                    return Ok(list
                        .get(idx)
                        .copied()
                        .map(JsValue::DomNode)
                        .unwrap_or(JsValue::Undefined));
                }
                Ok(JsValue::Undefined)
            }
            JsValue::StyleProxy(id) => {
                if key == "cssText" {
                    return Ok(JsValue::String(
                        self.arena.get_attribute(*id, "style").unwrap_or_default(),
                    ));
                }
                Ok(JsValue::String(self.arena.get_style_property(*id, key)))
            }
            JsValue::ClassList(id) => {
                if key == "length" {
                    let count = self
                        .arena
                        .get_attribute(*id, "class")
                        .unwrap_or_default()
                        .split_whitespace()
                        .count();
                    return Ok(JsValue::Number(count as f64));
                }
                if key == "value" {
                    return Ok(JsValue::String(
                        self.arena.get_attribute(*id, "class").unwrap_or_default(),
                    ));
                }
                if let Ok(idx) = key.parse::<usize>() {
                    let attr = self.arena.get_attribute(*id, "class").unwrap_or_default();
                    return Ok(attr
                        .split_whitespace()
                        .nth(idx)
                        .map(|s| JsValue::String(s.to_string()))
                        .unwrap_or(JsValue::Undefined));
                }
                Ok(JsValue::Undefined)
            }
            JsValue::DatasetProxy(id) => {
                let attr_name = format!("data-{}", camel_to_kebab(key));
                Ok(self
                    .arena
                    .get_attribute(*id, &attr_name)
                    .map(JsValue::String)
                    .unwrap_or(JsValue::Undefined))
            }
            JsValue::Canvas2d(id) => {
                let Some(ctx) = self.arena.nodes.get(id.0).and_then(|n| n.canvas.as_ref()) else {
                    return Ok(JsValue::Undefined);
                };
                Ok(match key {
                    "fillStyle" => JsValue::String(ctx.fill_style_text.clone()),
                    "strokeStyle" => JsValue::String(ctx.stroke_style_text.clone()),
                    "lineWidth" => JsValue::Number(ctx.line_width()),
                    "globalAlpha" => JsValue::Number(ctx.global_alpha()),
                    "font" => JsValue::String(ctx.font_text.clone()),
                    "canvas" => JsValue::DomNode(*id),
                    _ => JsValue::Undefined,
                })
            }
            JsValue::Bool(_) | JsValue::Number(_) | JsValue::Promise(_) => Ok(JsValue::Undefined),
        }
    }

    fn set_property(&mut self, obj: &JsValue, key: &str, val: JsValue) -> EvalResult<()> {
        match obj {
            JsValue::Array(arr) => {
                if key == "length" {
                    let n = to_number(&val).max(0.0) as usize;
                    arr.borrow_mut().resize(n, JsValue::Undefined);
                } else if let Ok(idx) = key.parse::<usize>() {
                    let mut borrow = arr.borrow_mut();
                    if idx >= borrow.len() {
                        borrow.resize(idx + 1, JsValue::Undefined);
                    }
                    borrow[idx] = val;
                }
                Ok(())
            }
            JsValue::TypedArray {
                kind,
                buffer,
                byte_offset,
                length,
            } => {
                if let Ok(idx) = key.parse::<usize>() {
                    if idx < *length {
                        kind.write(&mut buffer.borrow_mut(), *byte_offset, idx, to_number(&val));
                    }
                }
                Ok(())
            }
            JsValue::Object(o) => {
                if Rc::ptr_eq(o, &self.document_obj) && key == "title" {
                    let t = self.to_string_val(&val);
                    self.arena.document_title_override = Some(t.clone());
                    if let Some(tid) = self.arena.find_first_tag(self.arena.root, "title") {
                        self.arena.set_text_content(tid, t);
                    }
                    return Ok(());
                }
                if Rc::ptr_eq(o, &self.window_obj) {
                    self.global_env.borrow_mut().vars.insert(key.to_string(), val.clone());
                }
                o.borrow_mut().set(key.to_string(), val);
                Ok(())
            }
            JsValue::Function(f) => {
                if let JsFunction::User { static_props, .. } = f.as_ref() {
                    static_props.borrow_mut().set(key.to_string(), val);
                }
                Ok(())
            }
            JsValue::DomNode(id) => {
                self.set_dom_property(*id, key, val);
                Ok(())
            }
            JsValue::StyleProxy(id) => {
                let s = self.to_string_val(&val);
                if key == "cssText" {
                    self.arena.set_attribute(*id, "style", s);
                } else {
                    self.arena.set_style_property(*id, key, &s);
                }
                Ok(())
            }
            JsValue::DatasetProxy(id) => {
                let attr_name = format!("data-{}", camel_to_kebab(key));
                let s = self.to_string_val(&val);
                self.arena.set_attribute(*id, &attr_name, s);
                Ok(())
            }
            JsValue::Canvas2d(id) => {
                let s = self.to_string_val(&val);
                let num = to_number(&val);
                if let Some(ctx) = self
                    .arena
                    .nodes
                    .get_mut(id.0)
                    .and_then(|n| n.canvas.as_mut())
                {
                    match key {
                        "fillStyle" => ctx.set_fill_style(&s),
                        "strokeStyle" => ctx.set_stroke_style(&s),
                        "lineWidth" => ctx.set_line_width(num),
                        "globalAlpha" => ctx.set_global_alpha(num),
                        "font" => ctx.set_font(&s),
                        "textAlign" => ctx.set_text_align(&s),
                        "textBaseline" => ctx.set_text_baseline(&s),
                        _ => {}
                    }
                }
                Ok(())
            }
            _ => Ok(()),
        }
    }

    fn get_dom_property(&self, id: NodeId, key: &str) -> JsValue {
        let Some(node) = self.arena.nodes.get(id.0) else {
            return JsValue::Undefined;
        };
        match key {
            "nodeType" => JsValue::Number(match node.kind {
                DomKind::Element(_) => 1.0,
                DomKind::Text(_) => 3.0,
                DomKind::Document => 9.0,
                DomKind::DocumentFragment => 11.0,
            }),
            "tagName" | "nodeName" => match &node.kind {
                DomKind::Element(tag) => JsValue::String(tag.to_ascii_uppercase()),
                DomKind::Text(_) => JsValue::String("#text".into()),
                DomKind::Document => JsValue::String("#document".into()),
                DomKind::DocumentFragment => JsValue::String("#document-fragment".into()),
            },
            "localName" => match &node.kind {
                DomKind::Element(tag) => JsValue::String(tag.clone()),
                _ => JsValue::Null,
            },
            "id" => JsValue::String(self.arena.get_attribute(id, "id").unwrap_or_default()),
            "className" => {
                JsValue::String(self.arena.get_attribute(id, "class").unwrap_or_default())
            }
            "classList" => JsValue::ClassList(id),
            "style" => JsValue::StyleProxy(id),
            "dataset" => JsValue::DatasetProxy(id),
            "textContent" | "innerText" => JsValue::String(self.arena.text_content(id)),
            "innerHTML" => JsValue::String(self.arena.inner_html(id)),
            "outerHTML" => JsValue::String(self.arena.outer_html(id)),
            "parentNode" | "parentElement" => node
                .parent
                .filter(|&p| {
                    key == "parentNode" || self.arena.is_element(p)
                })
                .map(JsValue::DomNode)
                .unwrap_or(JsValue::Null),
            "childNodes" => JsValue::DomCollection(node.children.clone()),
            "children" => JsValue::DomCollection(self.arena.element_children(id)),
            "childElementCount" => {
                JsValue::Number(self.arena.element_children(id).len() as f64)
            }
            "firstChild" => node
                .children
                .first()
                .copied()
                .map(JsValue::DomNode)
                .unwrap_or(JsValue::Null),
            "lastChild" => node
                .children
                .last()
                .copied()
                .map(JsValue::DomNode)
                .unwrap_or(JsValue::Null),
            "firstElementChild" => self
                .arena
                .element_children(id)
                .first()
                .copied()
                .map(JsValue::DomNode)
                .unwrap_or(JsValue::Null),
            "lastElementChild" => self
                .arena
                .element_children(id)
                .last()
                .copied()
                .map(JsValue::DomNode)
                .unwrap_or(JsValue::Null),
            "nextSibling" => self
                .arena
                .next_sibling(id)
                .map(JsValue::DomNode)
                .unwrap_or(JsValue::Null),
            "previousSibling" => self
                .arena
                .previous_sibling(id)
                .map(JsValue::DomNode)
                .unwrap_or(JsValue::Null),
            "nextElementSibling" => self
                .arena
                .next_element_sibling(id)
                .map(JsValue::DomNode)
                .unwrap_or(JsValue::Null),
            "previousElementSibling" => self
                .arena
                .previous_element_sibling(id)
                .map(JsValue::DomNode)
                .unwrap_or(JsValue::Null),
            "ownerDocument" => JsValue::Object(Rc::clone(&self.document_obj)),
            "value" | "src" | "href" | "title" | "alt" | "name" | "type" | "placeholder" => {
                JsValue::String(self.arena.get_attribute(id, key).unwrap_or_default())
            }
            "width" | "height" => {
                let raw = self.arena.get_attribute(id, key).unwrap_or_default();
                if let Ok(n) = raw.trim().trim_end_matches("px").parse::<f64>() {
                    JsValue::Number(n)
                } else if self.arena.tag_name(id) == Some("canvas") {
                    JsValue::Number(if key == "width" { 300.0 } else { 150.0 })
                } else {
                    JsValue::Number(0.0)
                }
            }
            "clientWidth" | "offsetWidth" => {
                let style_w = self.arena.get_style_property(id, "width");
                let attr_w = self.arena.get_attribute(id, "width").unwrap_or_default();
                let parsed = style_w
                    .trim_end_matches("px")
                    .parse::<f64>()
                    .or_else(|_| attr_w.trim_end_matches("px").parse::<f64>())
                    .unwrap_or(f64::from(self.viewport_width));
                JsValue::Number(parsed)
            }
            "clientHeight" | "offsetHeight" => {
                let style_h = self.arena.get_style_property(id, "height");
                let attr_h = self.arena.get_attribute(id, "height").unwrap_or_default();
                let parsed = style_h
                    .trim_end_matches("px")
                    .parse::<f64>()
                    .or_else(|_| attr_h.trim_end_matches("px").parse::<f64>())
                    .unwrap_or(f64::from(self.viewport_height));
                JsValue::Number(parsed)
            }
            "hidden" | "disabled" | "checked" => JsValue::Bool(self.arena.has_attribute(id, key)),
            _ => JsValue::Undefined,
        }
    }

    fn set_dom_property(&mut self, id: NodeId, key: &str, val: JsValue) {
        match key {
            "id" => {
                let s = self.to_string_val(&val);
                self.arena.set_attribute(id, "id", s);
            }
            "className" => {
                let s = self.to_string_val(&val);
                self.arena.set_attribute(id, "class", s);
            }
            "textContent" | "innerText" => {
                let s = self.to_string_val(&val);
                self.arena.set_text_content(id, s);
            }
            "innerHTML" => {
                let s = self.to_string_val(&val);
                self.arena.set_inner_html(id, &s);
            }
            "outerHTML" => {
                let s = self.to_string_val(&val);
                if let Some(parent) = self.arena.nodes.get(id.0).and_then(|n| n.parent) {
                    let frag = self.arena.parse_fragment_into(&s);
                    for cid in frag {
                        self.arena.insert_before(parent, cid, Some(id));
                    }
                    self.arena.remove_child(parent, id);
                }
            }
            "style" => {
                let s = self.to_string_val(&val);
                self.arena.set_attribute(id, "style", s);
            }
            "hidden" => {
                if is_truthy(&val) {
                    self.arena.set_attribute(id, "hidden", String::new());
                    self.arena.set_style_property(id, "display", "none");
                } else {
                    self.arena.remove_attribute(id, "hidden");
                    if self.arena.get_style_property(id, "display") == "none" {
                        self.arena.set_style_property(id, "display", "");
                    }
                }
            }
            "disabled" | "checked" => {
                if is_truthy(&val) {
                    self.arena.set_attribute(id, key, String::new());
                } else {
                    self.arena.remove_attribute(id, key);
                }
            }
            "width" | "height" => {
                let s = self.to_string_val(&val);
                self.arena.set_attribute(id, key, s);
                // Reset canvas backing store if width/height changed on <canvas>
                if self.arena.tag_name(id) == Some("canvas") {
                    self.arena.nodes[id.0].canvas = None;
                }
            }
            "value" | "src" | "href" | "title" | "alt" | "name" | "type" | "placeholder" => {
                let s = self.to_string_val(&val);
                self.arena.set_attribute(id, key, s);
            }
            _ => {
                if let Some(event_name) = key.strip_prefix("on") {
                    if matches!(val, JsValue::Function(_)) {
                        self.listeners
                            .entry((EventTargetKey::Node(id), event_name.to_string()))
                            .or_default()
                            .push(val);
                    }
                }
            }
        }
    }

    fn call_method(
        &mut self,
        receiver: &JsValue,
        method: &str,
        args: &[JsValue],
    ) -> EvalResult<JsValue> {
        match receiver {
            JsValue::String(s) => self.call_string_method(s, method, args),
            JsValue::Array(arr) => self.call_array_method(arr, method, args),
            JsValue::ArrayBuffer(buf) => match method {
                "slice" => {
                    let bytes = buf.borrow();
                    let len = bytes.len() as i64;
                    let norm = |v: f64| -> usize {
                        let i = v.trunc() as i64;
                        let adj = if i < 0 { len + i } else { i };
                        adj.clamp(0, len) as usize
                    };
                    let start = args.first().map(|v| norm(to_number(v))).unwrap_or(0);
                    let end = args
                        .get(1)
                        .filter(|v| !matches!(v, JsValue::Undefined))
                        .map(|v| norm(to_number(v)))
                        .unwrap_or(bytes.len());
                    let sliced = if start < end {
                        bytes[start..end].to_vec()
                    } else {
                        Vec::new()
                    };
                    Ok(JsValue::ArrayBuffer(Rc::new(RefCell::new(sliced))))
                }
                _ => Ok(JsValue::Undefined),
            },
            JsValue::TypedArray {
                kind,
                buffer,
                byte_offset,
                length,
            } => {
                let kind = *kind;
                let buffer = Rc::clone(buffer);
                let byte_offset = *byte_offset;
                let length = *length;
                match method {
                    "set" => {
                        let src = args.first().cloned().unwrap_or(JsValue::Undefined);
                        let offset = args.get(1).map(to_number).unwrap_or(0.0);
                        if !offset.is_finite() || offset < 0.0 {
                            return Err(self.range_error("TypedArray offset out of range".into()));
                        }
                        let off = offset.trunc() as usize;
                        let items = self.value_to_iterable(&src)?;
                        if off.saturating_add(items.len()) > length {
                            return Err(self.range_error("Source is too large for TypedArray".into()));
                        }
                        let mut bytes = buffer.borrow_mut();
                        for (i, item) in items.iter().enumerate() {
                            kind.write(&mut bytes, byte_offset, off + i, to_number(item));
                        }
                        Ok(JsValue::Undefined)
                    }
                    "subarray" => {
                        let len = length as i64;
                        let norm = |v: f64| -> usize {
                            let i = v.trunc() as i64;
                            let adj = if i < 0 { len + i } else { i };
                            adj.clamp(0, len) as usize
                        };
                        let start = args.first().map(|v| norm(to_number(v))).unwrap_or(0);
                        let end = args
                            .get(1)
                            .filter(|v| !matches!(v, JsValue::Undefined))
                            .map(|v| norm(to_number(v)))
                            .unwrap_or(length);
                        let new_len = end.saturating_sub(start);
                        Ok(JsValue::TypedArray {
                            kind,
                            buffer,
                            byte_offset: byte_offset + start * kind.byte_size(),
                            length: new_len,
                        })
                    }
                    "slice" => {
                        let len = length as i64;
                        let norm = |v: f64| -> usize {
                            let i = v.trunc() as i64;
                            let adj = if i < 0 { len + i } else { i };
                            adj.clamp(0, len) as usize
                        };
                        let start = args.first().map(|v| norm(to_number(v))).unwrap_or(0);
                        let end = args
                            .get(1)
                            .filter(|v| !matches!(v, JsValue::Undefined))
                            .map(|v| norm(to_number(v)))
                            .unwrap_or(length);
                        let new_len = end.saturating_sub(start);
                        let byte_start = byte_offset + start * kind.byte_size();
                        let byte_end = byte_start + new_len * kind.byte_size();
                        let copy = buffer
                            .borrow()
                            .get(byte_start..byte_end)
                            .map(|s| s.to_vec())
                            .unwrap_or_else(|| vec![0u8; new_len * kind.byte_size()]);
                        Ok(JsValue::TypedArray {
                            kind,
                            buffer: Rc::new(RefCell::new(copy)),
                            byte_offset: 0,
                            length: new_len,
                        })
                    }
                    "fill" => {
                        let val = args.first().map(to_number).unwrap_or(0.0);
                        let len = length as i64;
                        let norm = |v: f64| -> usize {
                            let i = v.trunc() as i64;
                            let adj = if i < 0 { len + i } else { i };
                            adj.clamp(0, len) as usize
                        };
                        let start = args
                            .get(1)
                            .filter(|v| !matches!(v, JsValue::Undefined))
                            .map(|v| norm(to_number(v)))
                            .unwrap_or(0);
                        let end = args
                            .get(2)
                            .filter(|v| !matches!(v, JsValue::Undefined))
                            .map(|v| norm(to_number(v)))
                            .unwrap_or(length);
                        {
                            let mut bytes = buffer.borrow_mut();
                            for i in start..end {
                                kind.write(&mut bytes, byte_offset, i, val);
                            }
                        }
                        Ok(JsValue::TypedArray {
                            kind,
                            buffer,
                            byte_offset,
                            length,
                        })
                    }
                    "forEach" => {
                        if let Some(cb) = args.first() {
                            for i in 0..length {
                                let v = kind
                                    .read(&buffer.borrow(), byte_offset, i)
                                    .unwrap_or(0.0);
                                self.call_value(
                                    cb,
                                    &JsValue::Undefined,
                                    &[JsValue::Number(v), JsValue::Number(i as f64), receiver.clone()],
                                )?;
                            }
                        }
                        Ok(JsValue::Undefined)
                    }
                    "map" => {
                        let mut out_bytes = vec![0u8; length * kind.byte_size()];
                        if let Some(cb) = args.first() {
                            for i in 0..length {
                                let v = kind
                                    .read(&buffer.borrow(), byte_offset, i)
                                    .unwrap_or(0.0);
                                let mapped = self.call_value(
                                    cb,
                                    &JsValue::Undefined,
                                    &[JsValue::Number(v), JsValue::Number(i as f64), receiver.clone()],
                                )?;
                                kind.write(&mut out_bytes, 0, i, to_number(&mapped));
                            }
                        }
                        Ok(JsValue::TypedArray {
                            kind,
                            buffer: Rc::new(RefCell::new(out_bytes)),
                            byte_offset: 0,
                            length,
                        })
                    }
                    "join" | "toString" => {
                        let sep = if method == "join" {
                            args.first()
                                .filter(|v| !matches!(v, JsValue::Undefined))
                                .map(|v| self.to_string_val(v))
                                .unwrap_or_else(|| ",".into())
                        } else {
                            ",".into()
                        };
                        let bytes = buffer.borrow();
                        let parts: Vec<String> = (0..length)
                            .map(|i| {
                                format_js_number(kind.read(&bytes, byte_offset, i).unwrap_or(0.0))
                            })
                            .collect();
                        Ok(JsValue::String(parts.join(&sep)))
                    }
                    _ => Ok(JsValue::Undefined),
                }
            }
            JsValue::Number(n) => self.call_number_method(*n, method, args),
            JsValue::Map(m) => self.call_map_method(m, method, args),
            JsValue::Set(s) => self.call_set_method(s, method, args),
            JsValue::Regex(p, f) => self.call_regex_method(p, f, method, args),
            JsValue::Promise(p) => self.call_promise_method(p, method, args),
            JsValue::DomNode(id) => self.call_dom_method(*id, method, args),
            JsValue::DomCollection(list) => self.call_dom_collection_method(list, method, args),
            JsValue::StyleProxy(id) => self.call_style_method(*id, method, args),
            JsValue::ClassList(id) => self.call_classlist_method(*id, method, args),
            JsValue::Canvas2d(id) => self.call_canvas_method(*id, method, args),
            JsValue::Function(f) => match method {
                "call" => {
                    let this_arg = args.first().cloned().unwrap_or(JsValue::Undefined);
                    let rest = if args.len() > 1 { &args[1..] } else { &[] };
                    self.call_value(receiver, &this_arg, rest)
                }
                "apply" => {
                    let this_arg = args.first().cloned().unwrap_or(JsValue::Undefined);
                    let rest = match args.get(1) {
                        Some(v) => self.value_to_iterable(v)?,
                        None => Vec::new(),
                    };
                    self.call_value(receiver, &this_arg, &rest)
                }
                "bind" => {
                    let bound = args.first().cloned().unwrap_or(JsValue::Undefined);
                    match f.as_ref() {
                        JsFunction::User {
                            name,
                            params,
                            body,
                            closure,
                            is_arrow,
                            static_props,
                            prototype,
                            ..
                        } => Ok(JsValue::Function(Rc::new(JsFunction::User {
                            name: name.clone(),
                            params: params.clone(),
                            body: body.clone(),
                            closure: Rc::clone(closure),
                            bound_this: Some(bound),
                            is_arrow: *is_arrow,
                            static_props: Rc::clone(static_props),
                            prototype: Rc::clone(prototype),
                        }))),
                        _ => Ok(receiver.clone()),
                    }
                }
                _ => {
                    let prop = self.get_property(receiver, method)?;
                    self.call_value(&prop, receiver, args)
                }
            },
            JsValue::Object(o) => {
                if method == "hasOwnProperty" {
                    let k = args
                        .first()
                        .map(|v| self.to_string_val(v))
                        .unwrap_or_default();
                    return Ok(JsValue::Bool(o.borrow().props.contains_key(&k)));
                }
                if method == "toString" && !o.borrow().has("toString") {
                    if o.borrow().tag.as_deref() == Some("Date") {
                        let ms = o
                            .borrow()
                            .get("__ms")
                            .map(|v| to_number(&v))
                            .unwrap_or(0.0);
                        return Ok(JsValue::String(format_iso_date(ms)));
                    }
                    return Ok(JsValue::String("[object Object]".into()));
                }
                if o.borrow().tag.as_deref() == Some("Date") {
                    return Ok(self.call_date_method(o, method, args));
                }
                if o.borrow().tag.as_deref() == Some("URLSearchParams") {
                    return Ok(self.call_url_search_params_method(o, method, args));
                }
                let prop = self.get_property(receiver, method)?;
                self.call_value(&prop, receiver, args)
            }
            JsValue::Bool(b) => {
                if method == "toString" {
                    return Ok(JsValue::String(b.to_string()));
                }
                Ok(JsValue::Undefined)
            }
            JsValue::DatasetProxy(_) => Ok(JsValue::Undefined),
            JsValue::Undefined | JsValue::Null => Err(EvalSignal::Throw(JsValue::String(format!(
                "Cannot read property '{method}' of null or undefined"
            )))),
        }
    }

    fn call_string_method(
        &mut self,
        s: &str,
        method: &str,
        args: &[JsValue],
    ) -> EvalResult<JsValue> {
        let chars: Vec<char> = s.chars().collect();
        let len = chars.len() as i64;
        let arg_str = |i: usize| {
            args.get(i)
                .map(|v| self.to_string_val(v))
                .unwrap_or_default()
        };
        let arg_i64 = |i: usize, def: i64| {
            args.get(i)
                .filter(|v| !matches!(v, JsValue::Undefined))
                .map(|v| to_number(v).trunc() as i64)
                .unwrap_or(def)
        };
        Ok(match method {
            "toUpperCase" => JsValue::String(s.to_uppercase()),
            "toLowerCase" => JsValue::String(s.to_lowercase()),
            "trim" => JsValue::String(s.trim().to_string()),
            "trimStart" | "trimLeft" => JsValue::String(s.trim_start().to_string()),
            "trimEnd" | "trimRight" => JsValue::String(s.trim_end().to_string()),
            "charAt" => {
                let idx = arg_i64(0, 0);
                let out = if idx >= 0 {
                    chars.get(idx as usize).map(|c| c.to_string()).unwrap_or_default()
                } else {
                    String::new()
                };
                JsValue::String(out)
            }
            "charCodeAt" | "codePointAt" => {
                let idx = arg_i64(0, 0);
                if idx >= 0 {
                    if let Some(&c) = chars.get(idx as usize) {
                        JsValue::Number(u32::from(c) as f64)
                    } else {
                        JsValue::Number(f64::NAN)
                    }
                } else {
                    JsValue::Number(f64::NAN)
                }
            }
            "at" => {
                let mut idx = arg_i64(0, 0);
                if idx < 0 {
                    idx += len;
                }
                if idx >= 0 && (idx as usize) < chars.len() {
                    JsValue::String(chars[idx as usize].to_string())
                } else {
                    JsValue::Undefined
                }
            }
            "indexOf" => {
                let needle = arg_str(0);
                let from = arg_i64(1, 0).max(0) as usize;
                let sub: String = chars.iter().skip(from).collect();
                match sub.find(&needle) {
                    Some(byte_pos) => {
                        let char_pos = sub[..byte_pos].chars().count();
                        JsValue::Number((from + char_pos) as f64)
                    }
                    None => JsValue::Number(-1.0),
                }
            }
            "lastIndexOf" => {
                let needle = arg_str(0);
                match s.rfind(&needle) {
                    Some(byte_pos) => JsValue::Number(s[..byte_pos].chars().count() as f64),
                    None => JsValue::Number(-1.0),
                }
            }
            "includes" => JsValue::Bool(s.contains(&arg_str(0))),
            "startsWith" => JsValue::Bool(s.starts_with(&arg_str(0))),
            "endsWith" => JsValue::Bool(s.ends_with(&arg_str(0))),
            "slice" => {
                let mut start = arg_i64(0, 0);
                let mut end = arg_i64(1, len);
                if start < 0 {
                    start = (len + start).max(0);
                }
                if end < 0 {
                    end = (len + end).max(0);
                }
                let a = (start.min(len)) as usize;
                let b = (end.min(len)) as usize;
                let out = if a < b {
                    chars[a..b].iter().collect()
                } else {
                    String::new()
                };
                JsValue::String(out)
            }
            "substring" => {
                let a = arg_i64(0, 0).clamp(0, len) as usize;
                let b = arg_i64(1, len).clamp(0, len) as usize;
                let (lo, hi) = if a <= b { (a, b) } else { (b, a) };
                JsValue::String(chars[lo..hi].iter().collect())
            }
            "substr" => {
                let mut start = arg_i64(0, 0);
                if start < 0 {
                    start = (len + start).max(0);
                }
                let count = arg_i64(1, len).max(0) as usize;
                let a = (start.min(len)) as usize;
                let b = (a + count).min(chars.len());
                JsValue::String(chars[a..b].iter().collect())
            }
            "split" => {
                let items: Vec<JsValue> = match args.first() {
                    None | Some(JsValue::Undefined) => vec![JsValue::String(s.to_string())],
                    Some(JsValue::Regex(pat, flags)) => regex_split(s, pat, flags)
                        .into_iter()
                        .map(JsValue::String)
                        .collect(),
                    Some(sep_v) => {
                        let sep = self.to_string_val(sep_v);
                        if sep.is_empty() {
                            chars.iter().map(|c| JsValue::String(c.to_string())).collect()
                        } else {
                            s.split(&sep).map(|p| JsValue::String(p.to_string())).collect()
                        }
                    }
                };
                JsValue::Array(Rc::new(RefCell::new(items)))
            }
            "replace" => {
                let repl = arg_str(1);
                match args.first() {
                    Some(JsValue::Regex(pat, flags)) => {
                        JsValue::String(regex_replace(s, pat, flags, &repl))
                    }
                    _ => {
                        let pat = arg_str(0);
                        JsValue::String(s.replacen(&pat, &repl, 1))
                    }
                }
            }
            "replaceAll" => {
                let repl = arg_str(1);
                match args.first() {
                    Some(JsValue::Regex(pat, flags)) => {
                        let mut f = flags.clone();
                        if !f.contains('g') {
                            f.push('g');
                        }
                        JsValue::String(regex_replace(s, pat, &f, &repl))
                    }
                    _ => {
                        let pat = arg_str(0);
                        JsValue::String(s.replace(&pat, &repl))
                    }
                }
            }
            "match" => match args.first() {
                Some(JsValue::Regex(pat, flags)) => {
                    let found = regex_match_all(s, pat, flags);
                    if found.is_empty() {
                        JsValue::Null
                    } else {
                        JsValue::Array(Rc::new(RefCell::new(
                            found.into_iter().map(JsValue::String).collect(),
                        )))
                    }
                }
                _ => {
                    let pat = arg_str(0);
                    if s.contains(&pat) {
                        JsValue::Array(Rc::new(RefCell::new(vec![JsValue::String(pat)])))
                    } else {
                        JsValue::Null
                    }
                }
            },
            "repeat" => {
                let raw = args.first().map(to_number).unwrap_or(0.0);
                if raw.is_infinite() || raw < 0.0 {
                    return Err(self.range_error(format!(
                        "String.prototype.repeat count must be finite and non-negative (got {raw})"
                    )));
                }
                let count_f = if raw.is_nan() { 0.0 } else { raw.trunc() };
                if count_f == 0.0 || s.is_empty() {
                    JsValue::String(String::new())
                } else {
                    if count_f >= (isize::MAX as f64) {
                        return Err(self.range_error(format!(
                            "String.prototype.repeat count ({count_f}) exceeds addressable memory"
                        )));
                    }
                    let count = count_f as usize;
                    let total_bytes = s.len().checked_mul(count).ok_or_else(|| {
                        self.range_error(format!(
                            "String.prototype.repeat output size overflows addressable memory ({} * {count})",
                            s.len()
                        ))
                    })?;
                    self.check_string_allocation(total_bytes, "String.prototype.repeat")?;
                    let mut out = String::new();
                    out.try_reserve_exact(total_bytes).map_err(|err| {
                        self.range_error(format!(
                            "String.prototype.repeat could not allocate {total_bytes} bytes: {err}"
                        ))
                    })?;
                    for _ in 0..count {
                        out.push_str(s);
                    }
                    JsValue::String(out)
                }
            }
            "padStart" => {
                let target_f = args
                    .first()
                    .filter(|v| !matches!(v, JsValue::Undefined))
                    .map(to_number)
                    .unwrap_or(0.0);
                let pad = if args.len() > 1 {
                    arg_str(1)
                } else {
                    " ".to_string()
                };
                if target_f.is_nan() || target_f <= (chars.len() as f64) || pad.is_empty() {
                    JsValue::String(s.to_string())
                } else {
                    if !target_f.is_finite() || target_f.trunc() >= (isize::MAX as f64) {
                        return Err(self.range_error(format!(
                            "String.prototype.padStart target length ({target_f}) exceeds addressable memory"
                        )));
                    }
                    let target = target_f.trunc() as usize;
                    let needed = target - chars.len();
                    let pad_chars: Vec<char> = pad.chars().collect();
                    let full_repeats = needed / pad_chars.len();
                    let rem = needed % pad_chars.len();
                    let rem_bytes: usize = pad_chars[..rem].iter().map(|c| c.len_utf8()).sum();
                    let added_bytes = pad
                        .len()
                        .checked_mul(full_repeats)
                        .and_then(|b| b.checked_add(rem_bytes))
                        .ok_or_else(|| {
                            self.range_error(
                                "String.prototype.padStart output size overflows addressable memory"
                                    .into(),
                            )
                        })?;
                    let total_bytes = s.len().checked_add(added_bytes).ok_or_else(|| {
                        self.range_error(
                            "String.prototype.padStart output size overflows addressable memory"
                                .into(),
                        )
                    })?;
                    self.check_string_allocation(total_bytes, "String.prototype.padStart")?;
                    let mut prefix = String::new();
                    prefix.try_reserve_exact(total_bytes).map_err(|err| {
                        self.range_error(format!(
                            "String.prototype.padStart could not allocate {total_bytes} bytes: {err}"
                        ))
                    })?;
                    for _ in 0..full_repeats {
                        prefix.push_str(&pad);
                    }
                    for &c in &pad_chars[..rem] {
                        prefix.push(c);
                    }
                    prefix.push_str(s);
                    JsValue::String(prefix)
                }
            }
            "padEnd" => {
                let target_f = args
                    .first()
                    .filter(|v| !matches!(v, JsValue::Undefined))
                    .map(to_number)
                    .unwrap_or(0.0);
                let pad = if args.len() > 1 {
                    arg_str(1)
                } else {
                    " ".to_string()
                };
                if target_f.is_nan() || target_f <= (chars.len() as f64) || pad.is_empty() {
                    JsValue::String(s.to_string())
                } else {
                    if !target_f.is_finite() || target_f.trunc() >= (isize::MAX as f64) {
                        return Err(self.range_error(format!(
                            "String.prototype.padEnd target length ({target_f}) exceeds addressable memory"
                        )));
                    }
                    let target = target_f.trunc() as usize;
                    let needed = target - chars.len();
                    let pad_chars: Vec<char> = pad.chars().collect();
                    let full_repeats = needed / pad_chars.len();
                    let rem = needed % pad_chars.len();
                    let rem_bytes: usize = pad_chars[..rem].iter().map(|c| c.len_utf8()).sum();
                    let added_bytes = pad
                        .len()
                        .checked_mul(full_repeats)
                        .and_then(|b| b.checked_add(rem_bytes))
                        .ok_or_else(|| {
                            self.range_error(
                                "String.prototype.padEnd output size overflows addressable memory"
                                    .into(),
                            )
                        })?;
                    let total_bytes = s.len().checked_add(added_bytes).ok_or_else(|| {
                        self.range_error(
                            "String.prototype.padEnd output size overflows addressable memory"
                                .into(),
                        )
                    })?;
                    self.check_string_allocation(total_bytes, "String.prototype.padEnd")?;
                    let mut out = String::new();
                    out.try_reserve_exact(total_bytes).map_err(|err| {
                        self.range_error(format!(
                            "String.prototype.padEnd could not allocate {total_bytes} bytes: {err}"
                        ))
                    })?;
                    out.push_str(s);
                    for _ in 0..full_repeats {
                        out.push_str(&pad);
                    }
                    for &c in &pad_chars[..rem] {
                        out.push(c);
                    }
                    JsValue::String(out)
                }
            }
            "concat" => {
                let mut out = s.to_string();
                for a in args {
                    out.push_str(&self.to_string_val(a));
                }
                JsValue::String(out)
            }
            "toString" | "valueOf" => JsValue::String(s.to_string()),
            _ => JsValue::Undefined,
        })
    }

    fn call_array_method(
        &mut self,
        arr: &Rc<RefCell<Vec<JsValue>>>,
        method: &str,
        args: &[JsValue],
    ) -> EvalResult<JsValue> {
        match method {
            "push" => {
                let mut a = arr.borrow_mut();
                for v in args {
                    a.push(v.clone());
                }
                Ok(JsValue::Number(a.len() as f64))
            }
            "pop" => Ok(arr.borrow_mut().pop().unwrap_or(JsValue::Undefined)),
            "shift" => {
                let mut a = arr.borrow_mut();
                if a.is_empty() {
                    Ok(JsValue::Undefined)
                } else {
                    Ok(a.remove(0))
                }
            }
            "unshift" => {
                let mut a = arr.borrow_mut();
                for (i, v) in args.iter().enumerate() {
                    a.insert(i, v.clone());
                }
                Ok(JsValue::Number(a.len() as f64))
            }
            "join" => {
                let sep = args
                    .first()
                    .filter(|v| !matches!(v, JsValue::Undefined))
                    .map(|v| self.to_string_val(v))
                    .unwrap_or_else(|| ",".to_string());
                let items = arr.borrow().clone();
                let joined = items
                    .iter()
                    .map(|v| {
                        if matches!(v, JsValue::Null | JsValue::Undefined) {
                            String::new()
                        } else {
                            self.to_string_val(v)
                        }
                    })
                    .collect::<Vec<_>>()
                    .join(&sep);
                Ok(JsValue::String(joined))
            }
            "toString" => self.call_array_method(arr, "join", &[]),
            "slice" => {
                let items = arr.borrow();
                let len = items.len() as i64;
                let mut start = args
                    .first()
                    .filter(|v| !matches!(v, JsValue::Undefined))
                    .map(|v| to_number(v).trunc() as i64)
                    .unwrap_or(0);
                let mut end = args
                    .get(1)
                    .filter(|v| !matches!(v, JsValue::Undefined))
                    .map(|v| to_number(v).trunc() as i64)
                    .unwrap_or(len);
                if start < 0 {
                    start = (len + start).max(0);
                }
                if end < 0 {
                    end = (len + end).max(0);
                }
                let a = start.min(len) as usize;
                let b = end.min(len) as usize;
                let sliced = if a < b { items[a..b].to_vec() } else { Vec::new() };
                Ok(JsValue::Array(Rc::new(RefCell::new(sliced))))
            }
            "splice" => {
                let mut a = arr.borrow_mut();
                let len = a.len() as i64;
                let mut start = args
                    .first()
                    .map(|v| to_number(v).trunc() as i64)
                    .unwrap_or(0);
                if start < 0 {
                    start = (len + start).max(0);
                }
                let s_idx = start.min(len) as usize;
                let del_count = args
                    .get(1)
                    .map(|v| to_number(v).trunc().max(0.0) as usize)
                    .unwrap_or(a.len().saturating_sub(s_idx))
                    .min(a.len().saturating_sub(s_idx));
                let insert_items = if args.len() > 2 {
                    args[2..].to_vec()
                } else {
                    Vec::new()
                };
                let removed: Vec<JsValue> = a
                    .splice(s_idx..s_idx + del_count, insert_items)
                    .collect();
                Ok(JsValue::Array(Rc::new(RefCell::new(removed))))
            }
            "concat" => {
                let mut out = arr.borrow().clone();
                for a in args {
                    if let JsValue::Array(other) = a {
                        out.extend(other.borrow().iter().cloned());
                    } else {
                        out.push(a.clone());
                    }
                }
                Ok(JsValue::Array(Rc::new(RefCell::new(out))))
            }
            "indexOf" => {
                let target = args.first().cloned().unwrap_or(JsValue::Undefined);
                let items = arr.borrow();
                for (i, item) in items.iter().enumerate() {
                    if strict_eq(item, &target) {
                        return Ok(JsValue::Number(i as f64));
                    }
                }
                Ok(JsValue::Number(-1.0))
            }
            "lastIndexOf" => {
                let target = args.first().cloned().unwrap_or(JsValue::Undefined);
                let items = arr.borrow();
                for (i, item) in items.iter().enumerate().rev() {
                    if strict_eq(item, &target) {
                        return Ok(JsValue::Number(i as f64));
                    }
                }
                Ok(JsValue::Number(-1.0))
            }
            "includes" => {
                let target = args.first().cloned().unwrap_or(JsValue::Undefined);
                let found = arr.borrow().iter().any(|item| same_value_zero(item, &target));
                Ok(JsValue::Bool(found))
            }
            "reverse" => {
                arr.borrow_mut().reverse();
                Ok(JsValue::Array(Rc::clone(arr)))
            }
            "fill" => {
                let fill_val = args.first().cloned().unwrap_or(JsValue::Undefined);
                let mut a = arr.borrow_mut();
                let len = a.len();
                let start = args
                    .get(1)
                    .map(|v| to_number(v).max(0.0) as usize)
                    .unwrap_or(0)
                    .min(len);
                let end = args
                    .get(2)
                    .map(|v| to_number(v).max(0.0) as usize)
                    .unwrap_or(len)
                    .min(len);
                for slot in &mut a[start..end] {
                    *slot = fill_val.clone();
                }
                Ok(JsValue::Array(Rc::clone(arr)))
            }
            "at" => {
                let a = arr.borrow();
                let len = a.len() as i64;
                let mut idx = args
                    .first()
                    .map(|v| to_number(v).trunc() as i64)
                    .unwrap_or(0);
                if idx < 0 {
                    idx += len;
                }
                if idx >= 0 && (idx as usize) < a.len() {
                    Ok(a[idx as usize].clone())
                } else {
                    Ok(JsValue::Undefined)
                }
            }
            "flat" => {
                let depth = args
                    .first()
                    .map(|v| to_number(v).max(0.0) as usize)
                    .unwrap_or(1);
                let mut out = Vec::new();
                flatten_array(&arr.borrow(), depth, &mut out);
                Ok(JsValue::Array(Rc::new(RefCell::new(out))))
            }
            "forEach" => {
                let cb = args.first().cloned().unwrap_or(JsValue::Undefined);
                let snapshot = arr.borrow().clone();
                let arr_val = JsValue::Array(Rc::clone(arr));
                for (i, item) in snapshot.into_iter().enumerate() {
                    self.call_value(
                        &cb,
                        &JsValue::Undefined,
                        &[item, JsValue::Number(i as f64), arr_val.clone()],
                    )?;
                }
                Ok(JsValue::Undefined)
            }
            "map" => {
                let cb = args.first().cloned().unwrap_or(JsValue::Undefined);
                let snapshot = arr.borrow().clone();
                let arr_val = JsValue::Array(Rc::clone(arr));
                let mut out = Vec::with_capacity(snapshot.len());
                for (i, item) in snapshot.into_iter().enumerate() {
                    let v = self.call_value(
                        &cb,
                        &JsValue::Undefined,
                        &[item, JsValue::Number(i as f64), arr_val.clone()],
                    )?;
                    out.push(v);
                }
                Ok(JsValue::Array(Rc::new(RefCell::new(out))))
            }
            "flatMap" => {
                let cb = args.first().cloned().unwrap_or(JsValue::Undefined);
                let snapshot = arr.borrow().clone();
                let arr_val = JsValue::Array(Rc::clone(arr));
                let mut out = Vec::new();
                for (i, item) in snapshot.into_iter().enumerate() {
                    let v = self.call_value(
                        &cb,
                        &JsValue::Undefined,
                        &[item, JsValue::Number(i as f64), arr_val.clone()],
                    )?;
                    if let JsValue::Array(sub) = v {
                        out.extend(sub.borrow().iter().cloned());
                    } else {
                        out.push(v);
                    }
                }
                Ok(JsValue::Array(Rc::new(RefCell::new(out))))
            }
            "filter" => {
                let cb = args.first().cloned().unwrap_or(JsValue::Undefined);
                let snapshot = arr.borrow().clone();
                let arr_val = JsValue::Array(Rc::clone(arr));
                let mut out = Vec::new();
                for (i, item) in snapshot.into_iter().enumerate() {
                    let keep = self.call_value(
                        &cb,
                        &JsValue::Undefined,
                        &[item.clone(), JsValue::Number(i as f64), arr_val.clone()],
                    )?;
                    if is_truthy(&keep) {
                        out.push(item);
                    }
                }
                Ok(JsValue::Array(Rc::new(RefCell::new(out))))
            }
            "find" => {
                let cb = args.first().cloned().unwrap_or(JsValue::Undefined);
                let snapshot = arr.borrow().clone();
                let arr_val = JsValue::Array(Rc::clone(arr));
                for (i, item) in snapshot.into_iter().enumerate() {
                    let ok = self.call_value(
                        &cb,
                        &JsValue::Undefined,
                        &[item.clone(), JsValue::Number(i as f64), arr_val.clone()],
                    )?;
                    if is_truthy(&ok) {
                        return Ok(item);
                    }
                }
                Ok(JsValue::Undefined)
            }
            "findIndex" => {
                let cb = args.first().cloned().unwrap_or(JsValue::Undefined);
                let snapshot = arr.borrow().clone();
                let arr_val = JsValue::Array(Rc::clone(arr));
                for (i, item) in snapshot.into_iter().enumerate() {
                    let ok = self.call_value(
                        &cb,
                        &JsValue::Undefined,
                        &[item, JsValue::Number(i as f64), arr_val.clone()],
                    )?;
                    if is_truthy(&ok) {
                        return Ok(JsValue::Number(i as f64));
                    }
                }
                Ok(JsValue::Number(-1.0))
            }
            "some" => {
                let cb = args.first().cloned().unwrap_or(JsValue::Undefined);
                let snapshot = arr.borrow().clone();
                let arr_val = JsValue::Array(Rc::clone(arr));
                for (i, item) in snapshot.into_iter().enumerate() {
                    let ok = self.call_value(
                        &cb,
                        &JsValue::Undefined,
                        &[item, JsValue::Number(i as f64), arr_val.clone()],
                    )?;
                    if is_truthy(&ok) {
                        return Ok(JsValue::Bool(true));
                    }
                }
                Ok(JsValue::Bool(false))
            }
            "every" => {
                let cb = args.first().cloned().unwrap_or(JsValue::Undefined);
                let snapshot = arr.borrow().clone();
                let arr_val = JsValue::Array(Rc::clone(arr));
                for (i, item) in snapshot.into_iter().enumerate() {
                    let ok = self.call_value(
                        &cb,
                        &JsValue::Undefined,
                        &[item, JsValue::Number(i as f64), arr_val.clone()],
                    )?;
                    if !is_truthy(&ok) {
                        return Ok(JsValue::Bool(false));
                    }
                }
                Ok(JsValue::Bool(true))
            }
            "reduce" => {
                let cb = args.first().cloned().unwrap_or(JsValue::Undefined);
                let snapshot = arr.borrow().clone();
                let arr_val = JsValue::Array(Rc::clone(arr));
                let (mut acc, start) = if args.len() > 1 {
                    (args[1].clone(), 0)
                } else if !snapshot.is_empty() {
                    (snapshot[0].clone(), 1)
                } else {
                    return Err(EvalSignal::Throw(JsValue::String(
                        "Reduce of empty array with no initial value".into(),
                    )));
                };
                for (i, item) in snapshot.into_iter().enumerate().skip(start) {
                    acc = self.call_value(
                        &cb,
                        &JsValue::Undefined,
                        &[acc, item, JsValue::Number(i as f64), arr_val.clone()],
                    )?;
                }
                Ok(acc)
            }
            "reduceRight" => {
                let cb = args.first().cloned().unwrap_or(JsValue::Undefined);
                let snapshot = arr.borrow().clone();
                let arr_val = JsValue::Array(Rc::clone(arr));
                let (mut acc, end) = if args.len() > 1 {
                    (args[1].clone(), snapshot.len())
                } else if !snapshot.is_empty() {
                    (snapshot[snapshot.len() - 1].clone(), snapshot.len() - 1)
                } else {
                    return Err(EvalSignal::Throw(JsValue::String(
                        "Reduce of empty array with no initial value".into(),
                    )));
                };
                for i in (0..end).rev() {
                    acc = self.call_value(
                        &cb,
                        &JsValue::Undefined,
                        &[
                            acc,
                            snapshot[i].clone(),
                            JsValue::Number(i as f64),
                            arr_val.clone(),
                        ],
                    )?;
                }
                Ok(acc)
            }
            "sort" => {
                let mut items = arr.borrow().clone();
                if let Some(cmp) = args.first().filter(|v| matches!(v, JsValue::Function(_))) {
                    // Insertion sort so comparator errors propagate cleanly and sort is stable
                    for i in 1..items.len() {
                        let mut j = i;
                        while j > 0 {
                            let res = self.call_value(
                                cmp,
                                &JsValue::Undefined,
                                &[items[j - 1].clone(), items[j].clone()],
                            )?;
                            if to_number(&res) > 0.0 {
                                items.swap(j - 1, j);
                                j -= 1;
                            } else {
                                break;
                            }
                        }
                    }
                } else {
                    items.sort_by(|a, b| {
                        let sa = self.to_string_val(a);
                        let sb = self.to_string_val(b);
                        sa.cmp(&sb)
                    });
                }
                *arr.borrow_mut() = items;
                Ok(JsValue::Array(Rc::clone(arr)))
            }
            _ => Ok(JsValue::Undefined),
        }
    }

    fn call_number_method(
        &self,
        n: f64,
        method: &str,
        args: &[JsValue],
    ) -> EvalResult<JsValue> {
        Ok(match method {
            "toFixed" => {
                let digits = args
                    .first()
                    .map(|v| to_number(v).clamp(0.0, 20.0) as usize)
                    .unwrap_or(0);
                JsValue::String(format!("{n:.digits$}"))
            }
            "toString" => {
                let radix = args
                    .first()
                    .map(|v| to_number(v).trunc() as u32)
                    .unwrap_or(10);
                if radix == 16 {
                    JsValue::String(format!("{:x}", n.trunc() as i64))
                } else if radix == 2 {
                    JsValue::String(format!("{:b}", n.trunc() as i64))
                } else if radix == 8 {
                    JsValue::String(format!("{:o}", n.trunc() as i64))
                } else {
                    JsValue::String(format_js_number(n))
                }
            }
            _ => JsValue::Undefined,
        })
    }

    fn call_map_method(
        &mut self,
        m: &Rc<RefCell<Vec<(JsValue, JsValue)>>>,
        method: &str,
        args: &[JsValue],
    ) -> EvalResult<JsValue> {
        let key = args.first().cloned().unwrap_or(JsValue::Undefined);
        match method {
            "set" => {
                let val = args.get(1).cloned().unwrap_or(JsValue::Undefined);
                let mut entries = m.borrow_mut();
                if let Some((_, v)) = entries.iter_mut().find(|(k, _)| same_value_zero(k, &key)) {
                    *v = val;
                } else {
                    entries.push((key, val));
                }
                Ok(JsValue::Map(Rc::clone(m)))
            }
            "get" => Ok(m
                .borrow()
                .iter()
                .find(|(k, _)| same_value_zero(k, &key))
                .map(|(_, v)| v.clone())
                .unwrap_or(JsValue::Undefined)),
            "has" => Ok(JsValue::Bool(
                m.borrow().iter().any(|(k, _)| same_value_zero(k, &key)),
            )),
            "delete" => {
                let mut entries = m.borrow_mut();
                let before = entries.len();
                entries.retain(|(k, _)| !same_value_zero(k, &key));
                Ok(JsValue::Bool(entries.len() < before))
            }
            "clear" => {
                m.borrow_mut().clear();
                Ok(JsValue::Undefined)
            }
            "keys" => Ok(JsValue::Array(Rc::new(RefCell::new(
                m.borrow().iter().map(|(k, _)| k.clone()).collect(),
            )))),
            "values" => Ok(JsValue::Array(Rc::new(RefCell::new(
                m.borrow().iter().map(|(_, v)| v.clone()).collect(),
            )))),
            "entries" => Ok(JsValue::Array(Rc::new(RefCell::new(
                m.borrow()
                    .iter()
                    .map(|(k, v)| JsValue::Array(Rc::new(RefCell::new(vec![k.clone(), v.clone()]))))
                    .collect(),
            )))),
            "forEach" => {
                let cb = args.first().cloned().unwrap_or(JsValue::Undefined);
                let snap = m.borrow().clone();
                for (k, v) in snap {
                    self.call_value(&cb, &JsValue::Undefined, &[v, k, JsValue::Map(Rc::clone(m))])?;
                }
                Ok(JsValue::Undefined)
            }
            _ => Ok(JsValue::Undefined),
        }
    }

    fn call_set_method(
        &mut self,
        s: &Rc<RefCell<Vec<JsValue>>>,
        method: &str,
        args: &[JsValue],
    ) -> EvalResult<JsValue> {
        let val = args.first().cloned().unwrap_or(JsValue::Undefined);
        match method {
            "add" => {
                let mut entries = s.borrow_mut();
                if !entries.iter().any(|x| same_value_zero(x, &val)) {
                    entries.push(val);
                }
                Ok(JsValue::Set(Rc::clone(s)))
            }
            "has" => Ok(JsValue::Bool(
                s.borrow().iter().any(|x| same_value_zero(x, &val)),
            )),
            "delete" => {
                let mut entries = s.borrow_mut();
                let before = entries.len();
                entries.retain(|x| !same_value_zero(x, &val));
                Ok(JsValue::Bool(entries.len() < before))
            }
            "clear" => {
                s.borrow_mut().clear();
                Ok(JsValue::Undefined)
            }
            "values" | "keys" => Ok(JsValue::Array(Rc::new(RefCell::new(s.borrow().clone())))),
            "forEach" => {
                let cb = args.first().cloned().unwrap_or(JsValue::Undefined);
                let snap = s.borrow().clone();
                for item in snap {
                    self.call_value(
                        &cb,
                        &JsValue::Undefined,
                        &[item.clone(), item, JsValue::Set(Rc::clone(s))],
                    )?;
                }
                Ok(JsValue::Undefined)
            }
            _ => Ok(JsValue::Undefined),
        }
    }

    fn call_regex_method(
        &self,
        pat: &str,
        flags: &str,
        method: &str,
        args: &[JsValue],
    ) -> EvalResult<JsValue> {
        let input = args
            .first()
            .map(|v| self.to_string_val(v))
            .unwrap_or_default();
        Ok(match method {
            "test" => JsValue::Bool(!regex_match_all(&input, pat, flags).is_empty()),
            "exec" => {
                let found = regex_match_all(&input, pat, flags);
                if found.is_empty() {
                    JsValue::Null
                } else {
                    JsValue::Array(Rc::new(RefCell::new(vec![JsValue::String(
                        found[0].clone(),
                    )])))
                }
            }
            _ => JsValue::Undefined,
        })
    }

    fn call_promise_method(
        &mut self,
        p: &Rc<RefCell<PromiseState>>,
        method: &str,
        args: &[JsValue],
    ) -> EvalResult<JsValue> {
        let next = Rc::new(RefCell::new(PromiseState::Pending {
            on_fulfill: Vec::new(),
            on_reject: Vec::new(),
        }));
        let (on_ok, on_err) = match method {
            "then" => (
                args.first().cloned().unwrap_or(JsValue::Undefined),
                args.get(1).cloned().unwrap_or(JsValue::Undefined),
            ),
            "catch" => (
                JsValue::Undefined,
                args.first().cloned().unwrap_or(JsValue::Undefined),
            ),
            "finally" => {
                let cb = args.first().cloned().unwrap_or(JsValue::Undefined);
                (cb.clone(), cb)
            }
            _ => return Ok(JsValue::Promise(next)),
        };

        let current_state = match &*p.borrow() {
            PromiseState::Fulfilled(v) => Some(Ok(v.clone())),
            PromiseState::Rejected(v) => Some(Err(v.clone())),
            PromiseState::Pending { .. } => None,
        };
        match current_state {
            Some(Ok(val)) => {
                self.schedule_promise_reaction(on_ok, val, Rc::clone(&next), true);
            }
            Some(Err(err)) => {
                self.schedule_promise_reaction(on_err, err, Rc::clone(&next), false);
            }
            None => {
                if let PromiseState::Pending {
                    on_fulfill,
                    on_reject,
                } = &mut *p.borrow_mut()
                {
                    on_fulfill.push((on_ok, Rc::clone(&next)));
                    on_reject.push((on_err, Rc::clone(&next)));
                }
            }
        }
        Ok(JsValue::Promise(next))
    }

    fn schedule_promise_reaction(
        &mut self,
        handler: JsValue,
        value: JsValue,
        next: Rc<RefCell<PromiseState>>,
        was_fulfilled: bool,
    ) {
        if matches!(handler, JsValue::Function(_)) {
            let resolve_fn = JsValue::Function(Rc::new(JsFunction::Native {
                _name: "__promise_step".into(),
                kind: NativeFn::PromiseFinish {
                    target: Rc::clone(&next),
                    resolve: true,
                },
            }));
            // Run handler in a microtask and settle `next`
            let mut env_wrap = JsObject::new();
            env_wrap.set("handler".into(), handler);
            env_wrap.set("value".into(), value);
            env_wrap.set("resolve".into(), resolve_fn);
            // Execute directly via microtask helper:
            let handler_cb = env_wrap.get("handler").unwrap();
            let val_arg = env_wrap.get("value").unwrap();
            let result = self.call_value(&handler_cb, &JsValue::Undefined, &[val_arg]);
            match result {
                Ok(JsValue::Promise(inner)) => {
                    let inner_done = match &*inner.borrow() {
                        PromiseState::Fulfilled(v) => Some(Ok(v.clone())),
                        PromiseState::Rejected(e) => Some(Err(e.clone())),
                        PromiseState::Pending { .. } => None,
                    };
                    match inner_done {
                        Some(Ok(v)) => self.settle_promise(&next, Ok(v)),
                        Some(Err(e)) => self.settle_promise(&next, Err(e)),
                        None => {
                            if let PromiseState::Pending {
                                on_fulfill,
                                on_reject,
                            } = &mut *inner.borrow_mut()
                            {
                                on_fulfill.push((JsValue::Undefined, Rc::clone(&next)));
                                on_reject.push((JsValue::Undefined, Rc::clone(&next)));
                            }
                        }
                    }
                }
                Ok(v) => self.settle_promise(&next, Ok(v)),
                Err(EvalSignal::Throw(e)) => self.settle_promise(&next, Err(e)),
                Err(_) => self.settle_promise(&next, Ok(JsValue::Undefined)),
            }
        } else if was_fulfilled {
            self.settle_promise(&next, Ok(value));
        } else {
            self.settle_promise(&next, Err(value));
        }
    }

    fn settle_promise(
        &mut self,
        p: &Rc<RefCell<PromiseState>>,
        outcome: Result<JsValue, JsValue>,
    ) {
        let waiters = {
            let mut borrow = p.borrow_mut();
            if !matches!(*borrow, PromiseState::Pending { .. }) {
                return;
            }
            let prev = std::mem::replace(
                &mut *borrow,
                match &outcome {
                    Ok(v) => PromiseState::Fulfilled(v.clone()),
                    Err(e) => PromiseState::Rejected(e.clone()),
                },
            );
            match prev {
                PromiseState::Pending {
                    on_fulfill,
                    on_reject,
                } => (on_fulfill, on_reject),
                _ => (Vec::new(), Vec::new()),
            }
        };
        match outcome {
            Ok(v) => {
                for (cb, next) in waiters.0 {
                    self.schedule_promise_reaction(cb, v.clone(), next, true);
                }
            }
            Err(e) => {
                for (cb, next) in waiters.1 {
                    self.schedule_promise_reaction(cb, e.clone(), next, false);
                }
            }
        }
    }

    fn call_date_method(&self, o: &Rc<RefCell<JsObject>>, method: &str, _args: &[JsValue]) -> JsValue {
        let ms = o
            .borrow()
            .get("__ms")
            .map(|v| to_number(&v))
            .unwrap_or(0.0);
        let total_secs = (ms / 1000.0).floor() as i64;
        let millis = (ms.rem_euclid(1000.0)).floor() as i64;
        let (year, month, day, hour, minute, second) = civil_from_unix(total_secs);
        match method {
            "getTime" | "valueOf" => JsValue::Number(ms),
            "getFullYear" | "getUTCFullYear" => JsValue::Number(year as f64),
            "getMonth" | "getUTCMonth" => JsValue::Number((month - 1) as f64),
            "getDate" | "getUTCDate" => JsValue::Number(day as f64),
            "getHours" | "getUTCHours" => JsValue::Number(hour as f64),
            "getMinutes" | "getUTCMinutes" => JsValue::Number(minute as f64),
            "getSeconds" | "getUTCSeconds" => JsValue::Number(second as f64),
            "getMilliseconds" | "getUTCMilliseconds" => JsValue::Number(millis as f64),
            "toISOString" | "toUTCString" => JsValue::String(format_iso_date(ms)),
            _ => JsValue::Undefined,
        }
    }

    fn call_url_search_params_method(
        &self,
        o: &Rc<RefCell<JsObject>>,
        method: &str,
        args: &[JsValue],
    ) -> JsValue {
        let entries_val = o.borrow().get("__entries").unwrap_or(JsValue::Undefined);
        let JsValue::Array(entries) = entries_val else {
            return JsValue::Undefined;
        };
        let key_arg = args
            .first()
            .map(|v| self.to_string_val(v))
            .unwrap_or_default();
        match method {
            "get" => {
                for pair in entries.borrow().iter() {
                    if let JsValue::Array(p) = pair {
                        let pb = p.borrow();
                        if pb.first().map(|v| self.to_string_val(v)).as_deref()
                            == Some(key_arg.as_str())
                        {
                            return pb.get(1).cloned().unwrap_or(JsValue::String(String::new()));
                        }
                    }
                }
                JsValue::Null
            }
            "getAll" => {
                let mut out = Vec::new();
                for pair in entries.borrow().iter() {
                    if let JsValue::Array(p) = pair {
                        let pb = p.borrow();
                        if pb.first().map(|v| self.to_string_val(v)).as_deref()
                            == Some(key_arg.as_str())
                        {
                            out.push(pb.get(1).cloned().unwrap_or(JsValue::String(String::new())));
                        }
                    }
                }
                JsValue::Array(Rc::new(RefCell::new(out)))
            }
            "has" => {
                let exists = entries.borrow().iter().any(|pair| {
                    if let JsValue::Array(p) = pair {
                        p.borrow()
                            .first()
                            .map(|v| self.to_string_val(v))
                            .as_deref()
                            == Some(key_arg.as_str())
                    } else {
                        false
                    }
                });
                JsValue::Bool(exists)
            }
            "set" => {
                let val_arg = args
                    .get(1)
                    .map(|v| self.to_string_val(v))
                    .unwrap_or_default();
                let mut eb = entries.borrow_mut();
                eb.retain(|pair| {
                    if let JsValue::Array(p) = pair {
                        p.borrow()
                            .first()
                            .map(|v| self.to_string_val(v))
                            .as_deref()
                            != Some(key_arg.as_str())
                    } else {
                        true
                    }
                });
                eb.push(JsValue::Array(Rc::new(RefCell::new(vec![
                    JsValue::String(key_arg),
                    JsValue::String(val_arg),
                ]))));
                JsValue::Undefined
            }
            "append" => {
                let val_arg = args
                    .get(1)
                    .map(|v| self.to_string_val(v))
                    .unwrap_or_default();
                entries.borrow_mut().push(JsValue::Array(Rc::new(RefCell::new(vec![
                    JsValue::String(key_arg),
                    JsValue::String(val_arg),
                ]))));
                JsValue::Undefined
            }
            "delete" => {
                entries.borrow_mut().retain(|pair| {
                    if let JsValue::Array(p) = pair {
                        p.borrow()
                            .first()
                            .map(|v| self.to_string_val(v))
                            .as_deref()
                            != Some(key_arg.as_str())
                    } else {
                        true
                    }
                });
                JsValue::Undefined
            }
            "toString" => {
                let parts: Vec<String> = entries
                    .borrow()
                    .iter()
                    .filter_map(|pair| {
                        if let JsValue::Array(p) = pair {
                            let pb = p.borrow();
                            let k = pb.first().map(|v| self.to_string_val(v))?;
                            let v = pb.get(1).map(|v| self.to_string_val(v)).unwrap_or_default();
                            Some(format!("{}={}", percent_encode(&k, true), percent_encode(&v, true)))
                        } else {
                            None
                        }
                    })
                    .collect();
                JsValue::String(parts.join("&"))
            }
            "entries" => JsValue::Array(Rc::new(RefCell::new(entries.borrow().clone()))),
            _ => JsValue::Undefined,
        }
    }

    fn call_dom_method(&mut self, id: NodeId, method: &str, args: &[JsValue]) -> EvalResult<JsValue> {
        let arg_str = |i: usize| {
            args.get(i)
                .map(|v| self.to_string_val(v))
                .unwrap_or_default()
        };
        match method {
            "getAttribute" => Ok(self
                .arena
                .get_attribute(id, &arg_str(0))
                .map(JsValue::String)
                .unwrap_or(JsValue::Null)),
            "setAttribute" => {
                self.arena.set_attribute(id, &arg_str(0), arg_str(1));
                Ok(JsValue::Undefined)
            }
            "removeAttribute" => {
                self.arena.remove_attribute(id, &arg_str(0));
                Ok(JsValue::Undefined)
            }
            "hasAttribute" => Ok(JsValue::Bool(self.arena.has_attribute(id, &arg_str(0)))),
            "toggleAttribute" => {
                let name = arg_str(0);
                let force = args.get(1).filter(|v| !matches!(v, JsValue::Undefined)).map(is_truthy);
                let present = self.arena.has_attribute(id, &name);
                let want = force.unwrap_or(!present);
                if want {
                    self.arena.set_attribute(id, &name, String::new());
                } else {
                    self.arena.remove_attribute(id, &name);
                }
                Ok(JsValue::Bool(want))
            }
            "appendChild" => {
                if let Some(JsValue::DomNode(cid)) = args.first() {
                    let res = self.arena.append_child(id, *cid);
                    Ok(JsValue::DomNode(res))
                } else {
                    Ok(JsValue::Undefined)
                }
            }
            "removeChild" => {
                if let Some(JsValue::DomNode(cid)) = args.first() {
                    let res = self.arena.remove_child(id, *cid);
                    Ok(JsValue::DomNode(res))
                } else {
                    Ok(JsValue::Undefined)
                }
            }
            "insertBefore" => {
                if let Some(JsValue::DomNode(new_id)) = args.first() {
                    let ref_id = match args.get(1) {
                        Some(JsValue::DomNode(r)) => Some(*r),
                        _ => None,
                    };
                    let res = self.arena.insert_before(id, *new_id, ref_id);
                    Ok(JsValue::DomNode(res))
                } else {
                    Ok(JsValue::Undefined)
                }
            }
            "replaceChild" => {
                if let (Some(JsValue::DomNode(new_id)), Some(JsValue::DomNode(old_id))) =
                    (args.first(), args.get(1))
                {
                    let res = self.arena.replace_child(id, *new_id, *old_id);
                    Ok(JsValue::DomNode(res))
                } else {
                    Ok(JsValue::Undefined)
                }
            }
            "append" => {
                for a in args {
                    match a {
                        JsValue::DomNode(cid) => {
                            self.arena.append_child(id, *cid);
                        }
                        other => {
                            let tid = self.arena.create_text(self.to_string_val(other));
                            self.arena.append_child(id, tid);
                        }
                    }
                }
                Ok(JsValue::Undefined)
            }
            "prepend" => {
                let first = self.arena.nodes[id.0].children.first().copied();
                for a in args {
                    match a {
                        JsValue::DomNode(cid) => {
                            self.arena.insert_before(id, *cid, first);
                        }
                        other => {
                            let tid = self.arena.create_text(self.to_string_val(other));
                            self.arena.insert_before(id, tid, first);
                        }
                    }
                }
                Ok(JsValue::Undefined)
            }
            "remove" => {
                self.arena.detach(id);
                Ok(JsValue::Undefined)
            }
            "before" => {
                if let Some(parent) = self.arena.nodes[id.0].parent {
                    for a in args {
                        match a {
                            JsValue::DomNode(cid) => {
                                self.arena.insert_before(parent, *cid, Some(id));
                            }
                            other => {
                                let tid = self.arena.create_text(self.to_string_val(other));
                                self.arena.insert_before(parent, tid, Some(id));
                            }
                        }
                    }
                }
                Ok(JsValue::Undefined)
            }
            "after" => {
                if let Some(parent) = self.arena.nodes[id.0].parent {
                    let next = self.arena.next_sibling(id);
                    for a in args {
                        match a {
                            JsValue::DomNode(cid) => {
                                self.arena.insert_before(parent, *cid, next);
                            }
                            other => {
                                let tid = self.arena.create_text(self.to_string_val(other));
                                self.arena.insert_before(parent, tid, next);
                            }
                        }
                    }
                }
                Ok(JsValue::Undefined)
            }
            "replaceWith" => {
                if let Some(parent) = self.arena.nodes[id.0].parent {
                    for a in args {
                        match a {
                            JsValue::DomNode(cid) => {
                                self.arena.insert_before(parent, *cid, Some(id));
                            }
                            other => {
                                let tid = self.arena.create_text(self.to_string_val(other));
                                self.arena.insert_before(parent, tid, Some(id));
                            }
                        }
                    }
                    self.arena.detach(id);
                }
                Ok(JsValue::Undefined)
            }
            "cloneNode" => {
                let deep = args.first().is_some_and(is_truthy);
                Ok(JsValue::DomNode(self.arena.clone_node(id, deep)))
            }
            "contains" => {
                if let Some(JsValue::DomNode(other)) = args.first() {
                    Ok(JsValue::Bool(self.arena.contains(id, *other)))
                } else {
                    Ok(JsValue::Bool(false))
                }
            }
            "insertAdjacentHTML" => {
                let pos = arg_str(0);
                let html = arg_str(1);
                self.arena.insert_adjacent_html(id, &pos, &html);
                Ok(JsValue::Undefined)
            }
            "insertAdjacentText" => {
                let pos = arg_str(0);
                let text = arg_str(1);
                let text_id = self.arena.create_text(text);
                self.insert_adjacent_node(id, &pos, text_id);
                Ok(JsValue::Undefined)
            }
            "insertAdjacentElement" => {
                let pos = arg_str(0);
                if let Some(JsValue::DomNode(el)) = args.get(1) {
                    self.insert_adjacent_node(id, &pos, *el);
                    Ok(JsValue::DomNode(*el))
                } else {
                    Ok(JsValue::Null)
                }
            }
            "querySelector" => Ok(self
                .arena
                .query_selector(id, &arg_str(0))
                .map(JsValue::DomNode)
                .unwrap_or(JsValue::Null)),
            "querySelectorAll" => Ok(JsValue::DomCollection(
                self.arena.query_selector_all(id, &arg_str(0)),
            )),
            "getElementsByTagName" => Ok(JsValue::DomCollection(
                self.arena.get_elements_by_tag_name(id, &arg_str(0)),
            )),
            "getElementsByClassName" => Ok(JsValue::DomCollection(
                self.arena.get_elements_by_class_name(id, &arg_str(0)),
            )),
            "matches" => Ok(JsValue::Bool(self.arena.matches_selector(id, &arg_str(0)))),
            "closest" => Ok(self
                .arena
                .closest(id, &arg_str(0))
                .map(JsValue::DomNode)
                .unwrap_or(JsValue::Null)),
            "getContext" => {
                let kind = arg_str(0).to_ascii_lowercase();
                browser::context(self, id, &kind)
            }
            "getBoundingClientRect" => {
                let w = to_number(&self.get_dom_property(id, "clientWidth"));
                let h = to_number(&self.get_dom_property(id, "clientHeight"));
                let rect = Rc::new(RefCell::new(JsObject::new()));
                {
                    let mut r = rect.borrow_mut();
                    r.set("x".into(), JsValue::Number(0.0));
                    r.set("y".into(), JsValue::Number(0.0));
                    r.set("top".into(), JsValue::Number(0.0));
                    r.set("left".into(), JsValue::Number(0.0));
                    r.set("width".into(), JsValue::Number(w));
                    r.set("height".into(), JsValue::Number(h));
                    r.set("right".into(), JsValue::Number(w));
                    r.set("bottom".into(), JsValue::Number(h));
                }
                Ok(JsValue::Object(rect))
            }
            "addEventListener" => {
                let ev = arg_str(0);
                if let Some(cb) = args.get(1) {
                    if matches!(cb, JsValue::Function(_)) {
                        self.listeners
                            .entry((EventTargetKey::Node(id), ev))
                            .or_default()
                            .push(cb.clone());
                    }
                }
                Ok(JsValue::Undefined)
            }
            "removeEventListener" => {
                let ev = arg_str(0);
                if let Some(cb) = args.get(1) {
                    if let Some(list) = self.listeners.get_mut(&(EventTargetKey::Node(id), ev)) {
                        list.retain(|item| !strict_eq(item, cb));
                    }
                }
                Ok(JsValue::Undefined)
            }
            "dispatchEvent" => {
                let ev_obj = args.first().cloned().unwrap_or(JsValue::Undefined);
                let ev_type = self.get_property(&ev_obj, "type")?;
                let ev_name = self.to_string_val(&ev_type);
                let cbs = self
                    .listeners
                    .get(&(EventTargetKey::Node(id), ev_name))
                    .cloned()
                    .unwrap_or_default();
                for cb in cbs {
                    self.call_value(&cb, &JsValue::DomNode(id), std::slice::from_ref(&ev_obj))?;
                }
                Ok(JsValue::Bool(true))
            }
            "click" => {
                let ev = Rc::new(RefCell::new(JsObject::new()));
                ev.borrow_mut().set("type".into(), JsValue::String("click".into()));
                ev.borrow_mut().set("target".into(), JsValue::DomNode(id));
                let ev_val = JsValue::Object(ev);
                let cbs = self
                    .listeners
                    .get(&(EventTargetKey::Node(id), "click".into()))
                    .cloned()
                    .unwrap_or_default();
                for cb in cbs {
                    self.call_value(&cb, &JsValue::DomNode(id), std::slice::from_ref(&ev_val))?;
                }
                Ok(JsValue::Undefined)
            }
            _ => Ok(JsValue::Undefined),
        }
    }

    fn insert_adjacent_node(&mut self, id: NodeId, pos: &str, node: NodeId) {
        match pos.to_ascii_lowercase().as_str() {
            "beforebegin" => {
                if let Some(p) = self.arena.nodes[id.0].parent {
                    self.arena.insert_before(p, node, Some(id));
                }
            }
            "afterbegin" => {
                let first = self.arena.nodes[id.0].children.first().copied();
                self.arena.insert_before(id, node, first);
            }
            "beforeend" => {
                self.arena.append_child(id, node);
            }
            "afterend" => {
                if let Some(p) = self.arena.nodes[id.0].parent {
                    let next = self.arena.next_sibling(id);
                    self.arena.insert_before(p, node, next);
                }
            }
            _ => {}
        }
    }

    fn call_dom_collection_method(
        &mut self,
        list: &[NodeId],
        method: &str,
        args: &[JsValue],
    ) -> EvalResult<JsValue> {
        match method {
            "item" => {
                let idx = args
                    .first()
                    .map(|v| to_number(v).max(0.0) as usize)
                    .unwrap_or(0);
                Ok(list
                    .get(idx)
                    .copied()
                    .map(JsValue::DomNode)
                    .unwrap_or(JsValue::Null))
            }
            "forEach" => {
                let cb = args.first().cloned().unwrap_or(JsValue::Undefined);
                let col_val = JsValue::DomCollection(list.to_vec());
                for (i, &nid) in list.iter().enumerate() {
                    self.call_value(
                        &cb,
                        &JsValue::Undefined,
                        &[JsValue::DomNode(nid), JsValue::Number(i as f64), col_val.clone()],
                    )?;
                }
                Ok(JsValue::Undefined)
            }
            _ => {
                let arr = Rc::new(RefCell::new(
                    list.iter().copied().map(JsValue::DomNode).collect(),
                ));
                self.call_array_method(&arr, method, args)
            }
        }
    }

    fn call_style_method(
        &mut self,
        id: NodeId,
        method: &str,
        args: &[JsValue],
    ) -> EvalResult<JsValue> {
        let arg_str = |i: usize| {
            args.get(i)
                .map(|v| self.to_string_val(v))
                .unwrap_or_default()
        };
        match method {
            "setProperty" => {
                self.arena.set_style_property(id, &arg_str(0), &arg_str(1));
                Ok(JsValue::Undefined)
            }
            "getPropertyValue" => Ok(JsValue::String(
                self.arena.get_style_property(id, &arg_str(0)),
            )),
            "removeProperty" => {
                let prop = arg_str(0);
                let prev = self.arena.get_style_property(id, &prop);
                self.arena.set_style_property(id, &prop, "");
                Ok(JsValue::String(prev))
            }
            _ => Ok(JsValue::Undefined),
        }
    }

    fn call_classlist_method(
        &mut self,
        id: NodeId,
        method: &str,
        args: &[JsValue],
    ) -> EvalResult<JsValue> {
        let mut classes: Vec<String> = self
            .arena
            .get_attribute(id, "class")
            .unwrap_or_default()
            .split_whitespace()
            .map(str::to_string)
            .collect();
        let save = |arena: &mut DomArena, list: &[String]| {
            if list.is_empty() {
                arena.remove_attribute(id, "class");
            } else {
                arena.set_attribute(id, "class", list.join(" "));
            }
        };
        match method {
            "add" => {
                for a in args {
                    let cls = self.to_string_val(a);
                    if !cls.is_empty() && !classes.contains(&cls) {
                        classes.push(cls);
                    }
                }
                save(&mut self.arena, &classes);
                Ok(JsValue::Undefined)
            }
            "remove" => {
                let to_remove: Vec<String> = args.iter().map(|a| self.to_string_val(a)).collect();
                classes.retain(|c| !to_remove.contains(c));
                save(&mut self.arena, &classes);
                Ok(JsValue::Undefined)
            }
            "toggle" => {
                let cls = args
                    .first()
                    .map(|a| self.to_string_val(a))
                    .unwrap_or_default();
                let force = args
                    .get(1)
                    .filter(|v| !matches!(v, JsValue::Undefined))
                    .map(is_truthy);
                let present = classes.contains(&cls);
                let want = force.unwrap_or(!present);
                if want && !present {
                    classes.push(cls);
                } else if !want && present {
                    classes.retain(|c| c != &cls);
                }
                save(&mut self.arena, &classes);
                Ok(JsValue::Bool(want))
            }
            "contains" => {
                let cls = args
                    .first()
                    .map(|a| self.to_string_val(a))
                    .unwrap_or_default();
                Ok(JsValue::Bool(classes.contains(&cls)))
            }
            "replace" => {
                let old_c = args
                    .first()
                    .map(|a| self.to_string_val(a))
                    .unwrap_or_default();
                let new_c = args
                    .get(1)
                    .map(|a| self.to_string_val(a))
                    .unwrap_or_default();
                if let Some(slot) = classes.iter_mut().find(|c| **c == old_c) {
                    *slot = new_c;
                    save(&mut self.arena, &classes);
                    Ok(JsValue::Bool(true))
                } else {
                    Ok(JsValue::Bool(false))
                }
            }
            "item" => {
                let idx = args
                    .first()
                    .map(|v| to_number(v).max(0.0) as usize)
                    .unwrap_or(0);
                Ok(classes
                    .get(idx)
                    .cloned()
                    .map(JsValue::String)
                    .unwrap_or(JsValue::Null))
            }
            "toString" => Ok(JsValue::String(classes.join(" "))),
            "forEach" => {
                let cb = args.first().cloned().unwrap_or(JsValue::Undefined);
                for (i, c) in classes.into_iter().enumerate() {
                    self.call_value(
                        &cb,
                        &JsValue::Undefined,
                        &[JsValue::String(c), JsValue::Number(i as f64), JsValue::ClassList(id)],
                    )?;
                }
                Ok(JsValue::Undefined)
            }
            _ => Ok(JsValue::Undefined),
        }
    }

    fn call_canvas_method(
        &mut self,
        id: NodeId,
        method: &str,
        args: &[JsValue],
    ) -> EvalResult<JsValue> {
        let num = |i: usize| args.get(i).map(to_number).unwrap_or(0.0);
        let text_arg = if method == "fillText" {
            args.first().map(|v| self.to_string_val(v)).unwrap_or_default()
        } else {
            String::new()
        };
        let Some(ctx) = self
            .arena
            .nodes
            .get_mut(id.0)
            .and_then(|n| n.canvas.as_mut())
        else {
            return Ok(JsValue::Undefined);
        };
        match method {
            "fillRect" => ctx.fill_rect(num(0), num(1), num(2), num(3)),
            "strokeRect" => ctx.stroke_rect(num(0), num(1), num(2), num(3)),
            "clearRect" => ctx.clear_rect(num(0), num(1), num(2), num(3)),
            "beginPath" => ctx.begin_path(),
            "closePath" => ctx.close_path(),
            "moveTo" => ctx.move_to(num(0), num(1)),
            "lineTo" => ctx.line_to(num(0), num(1)),
            "rect" => ctx.rect(num(0), num(1), num(2), num(3)),
            "arc" => ctx.arc(
                num(0),
                num(1),
                num(2),
                num(3),
                num(4),
                args.get(5).is_some_and(is_truthy),
            ),
            "fill" => ctx.fill(),
            "stroke" => ctx.stroke(),
            "fillText" => ctx.fill_text(&text_arg, num(1), num(2)),
            "save" => ctx.save(),
            "restore" => ctx.restore(),
            "translate" => ctx.translate(num(0), num(1)),
            "scale" => ctx.scale(num(0), num(1)),
            _ => {}
        }
        Ok(JsValue::Undefined)
    }

    fn call_native(
        &mut self,
        kind: &NativeFn,
        _this_val: &JsValue,
        args: &[JsValue],
    ) -> EvalResult<JsValue> {
        let arg_str = |i: usize| {
            args.get(i)
                .map(|v| self.to_string_val(v))
                .unwrap_or_default()
        };
        match kind {
            NativeFn::Host(callback) => callback(self, _this_val, args),
            NativeFn::HostCtor { func, .. } => func(self, _this_val, args),
            NativeFn::ParseInt => {
                let s = arg_str(0);
                let trimmed = s.trim();
                let mut radix = args
                    .get(1)
                    .filter(|v| !matches!(v, JsValue::Undefined))
                    .map(|v| to_number(v).trunc() as u32)
                    .unwrap_or(0);
                let (neg, rest) = if let Some(r) = trimmed.strip_prefix('-') {
                    (true, r)
                } else if let Some(r) = trimmed.strip_prefix('+') {
                    (false, r)
                } else {
                    (false, trimmed)
                };
                let body = if (radix == 0 || radix == 16)
                    && (rest.starts_with("0x") || rest.starts_with("0X"))
                {
                    radix = 16;
                    &rest[2..]
                } else {
                    if radix == 0 {
                        radix = 10;
                    }
                    rest
                };
                if !(2..=36).contains(&radix) {
                    return Ok(JsValue::Number(f64::NAN));
                }
                let digits: String = body.chars().take_while(|c| c.is_digit(radix)).collect();
                if digits.is_empty() {
                    Ok(JsValue::Number(f64::NAN))
                } else {
                    let v = i64::from_str_radix(&digits, radix)
                        .map(|n| n as f64)
                        .unwrap_or(f64::NAN);
                    Ok(JsValue::Number(if neg { -v } else { v }))
                }
            }
            NativeFn::ParseFloat => {
                let s = arg_str(0);
                let trimmed = s.trim();
                let mut end = 0usize;
                let bytes = trimmed.as_bytes();
                if end < bytes.len() && (bytes[end] == b'+' || bytes[end] == b'-') {
                    end += 1;
                }
                while end < bytes.len() && bytes[end].is_ascii_digit() {
                    end += 1;
                }
                if end < bytes.len() && bytes[end] == b'.' {
                    end += 1;
                    while end < bytes.len() && bytes[end].is_ascii_digit() {
                        end += 1;
                    }
                }
                if end < bytes.len() && (bytes[end] == b'e' || bytes[end] == b'E') {
                    let save = end;
                    end += 1;
                    if end < bytes.len() && (bytes[end] == b'+' || bytes[end] == b'-') {
                        end += 1;
                    }
                    let dstart = end;
                    while end < bytes.len() && bytes[end].is_ascii_digit() {
                        end += 1;
                    }
                    if end == dstart {
                        end = save;
                    }
                }
                let v = trimmed[..end].parse::<f64>().unwrap_or(f64::NAN);
                Ok(JsValue::Number(v))
            }
            NativeFn::IsNaN => Ok(JsValue::Bool(
                args.first().map(to_number).unwrap_or(f64::NAN).is_nan(),
            )),
            NativeFn::IsFinite => Ok(JsValue::Bool(
                args.first().map(to_number).unwrap_or(f64::NAN).is_finite(),
            )),
            NativeFn::EncodeURIComponent => Ok(JsValue::String(percent_encode(&arg_str(0), true))),
            NativeFn::DecodeURIComponent | NativeFn::DecodeURI => {
                Ok(JsValue::String(percent_decode(&arg_str(0))))
            }
            NativeFn::EncodeURI => Ok(JsValue::String(percent_encode(&arg_str(0), false))),
            NativeFn::Btoa => {
                let encoded = base64::engine::general_purpose::STANDARD.encode(arg_str(0).as_bytes());
                Ok(JsValue::String(encoded))
            }
            NativeFn::Atob => {
                let raw = arg_str(0);
                let decoded = base64::engine::general_purpose::STANDARD
                    .decode(raw.trim().as_bytes())
                    .map(|b| String::from_utf8_lossy(&b).to_string())
                    .unwrap_or_default();
                Ok(JsValue::String(decoded))
            }
            NativeFn::SetTimeout | NativeFn::SetInterval => {
                let cb = args.first().cloned().unwrap_or(JsValue::Undefined);
                let delay = args
                    .get(1)
                    .map(|v| to_number(v).max(0.0) as u64)
                    .unwrap_or(0);
                let extra = if args.len() > 2 {
                    args[2..].to_vec()
                } else {
                    Vec::new()
                };
                let id = self.next_timer_id;
                self.next_timer_id += 1;
                let interval_ms = if matches!(kind, NativeFn::SetInterval) {
                    Some(delay.max(1))
                } else {
                    None
                };
                self.timers.push(TimerEntry {
                    id,
                    due_ms: self.virtual_time_ms.saturating_add(delay),
                    interval_ms,
                    callback: cb,
                    args: extra,
                    cancelled: false,
                    is_raf: false,
                });
                Ok(JsValue::Number(id as f64))
            }
            NativeFn::ClearTimer | NativeFn::CancelAnimationFrame => {
                let id = args.first().map(|v| to_number(v) as u64).unwrap_or(0);
                for t in &mut self.timers {
                    if t.id == id {
                        t.cancelled = true;
                    }
                }
                Ok(JsValue::Undefined)
            }
            NativeFn::RequestAnimationFrame => {
                let cb = args.first().cloned().unwrap_or(JsValue::Undefined);
                let id = self.next_timer_id;
                self.next_timer_id += 1;
                let frame_step = (1000 / u64::from(self.fps.max(1))).max(1);
                let due = if self.virtual_time_ms == 0 && !self.timers.iter().any(|t| t.is_raf) {
                    0
                } else {
                    self.virtual_time_ms.saturating_add(frame_step)
                };
                self.timers.push(TimerEntry {
                    id,
                    due_ms: due,
                    interval_ms: None,
                    callback: cb,
                    args: Vec::new(),
                    cancelled: false,
                    is_raf: true,
                });
                Ok(JsValue::Number(id as f64))
            }
            NativeFn::QueueMicrotask => {
                if let Some(cb) = args.first() {
                    if matches!(cb, JsValue::Function(_)) {
                        self.microtasks.push((cb.clone(), Vec::new()));
                    }
                }
                Ok(JsValue::Undefined)
            }
            NativeFn::Fetch => {
                let req_url = match args.first() {
                    Some(JsValue::Object(request)) => request.borrow().get("url")
                        .map(|v| self.to_string_val(&v)).unwrap_or_default(),
                    _ => arg_str(0),
                };
                let resolved = resolve_reference(&self.base_url, &req_url);
                if let Some(response) = browser::intercept(self, &resolved, args)? {
                    return Ok(response);
                }
                let res = child_resource_with_limits(&self.base_url, &resolved, &self.limits);
                let promise = match res {
                    Ok(bytes) => {
                        let resp = browser::make_response(bytes, 200, "OK", &resolved, None);
                        Rc::new(RefCell::new(PromiseState::Fulfilled(resp)))
                    }
                    Err(err) => {
                        self.warnings
                            .push(format!("script fetch({req_url}) failed: {err}"));
                        Rc::new(RefCell::new(PromiseState::Rejected(JsValue::String(err))))
                    }
                };
                Ok(JsValue::Promise(promise))
            }
            NativeFn::ResponseText(body) => Ok(JsValue::Promise(Rc::new(RefCell::new(
                PromiseState::Fulfilled(JsValue::String(body.clone())),
            )))),
            NativeFn::ResponseJson(body) => {
                let state = match serde_json::from_str::<JsonValue>(body) {
                    Ok(jv) => PromiseState::Fulfilled(json_to_js(&jv)),
                    Err(e) => PromiseState::Rejected(JsValue::String(format!(
                        "JSON parse error: {e}"
                    ))),
                };
                Ok(JsValue::Promise(Rc::new(RefCell::new(state))))
            }
            NativeFn::GetComputedStyle => {
                let out = Rc::new(RefCell::new(JsObject::new()));
                if let Some(JsValue::DomNode(nid)) = args.first() {
                    let map = self.arena.computed_style_map(*nid, &BTreeMap::new());
                    let mut ob = out.borrow_mut();
                    for (k, v) in map {
                        ob.set(kebab_to_camel(&k), JsValue::String(v.clone()));
                        ob.set(k, JsValue::String(v));
                    }
                }
                Ok(JsValue::Object(out))
            }
            NativeFn::NumberCtor => Ok(JsValue::Number(
                args.first().map(to_number).unwrap_or(0.0),
            )),
            NativeFn::StringCtor => Ok(JsValue::String(
                args.first()
                    .map(|v| self.to_string_val(v))
                    .unwrap_or_default(),
            )),
            NativeFn::BooleanCtor => Ok(JsValue::Bool(args.first().is_some_and(is_truthy))),
            NativeFn::ArrayCtor => {
                if args.len() == 1 {
                    if let JsValue::Number(n) = args[0] {
                        if !n.is_finite() || n < 0.0 || n.fract() != 0.0 {
                            return Err(self.range_error(format!("Invalid array length: {n}")));
                        }
                        if n >= (isize::MAX as f64) {
                            return Err(self.range_error(format!(
                                "Array length ({n}) exceeds addressable memory"
                            )));
                        }
                        let len = n as usize;
                        self.check_iterable_allocation(len, "Array")?;
                        let mut items = Vec::new();
                        items.try_reserve_exact(len).map_err(|err| {
                            self.range_error(format!(
                                "Array could not allocate {len} items: {err}"
                            ))
                        })?;
                        items.resize(len, JsValue::Undefined);
                        return Ok(JsValue::Array(Rc::new(RefCell::new(items))));
                    }
                }
                Ok(JsValue::Array(Rc::new(RefCell::new(args.to_vec()))))
            }
            NativeFn::ObjectCtor => {
                if let Some(JsValue::Object(o)) = args.first() {
                    Ok(JsValue::Object(Rc::clone(o)))
                } else {
                    Ok(JsValue::Object(Rc::new(RefCell::new(JsObject::new()))))
                }
            }
            NativeFn::DateNow => {
                // Deterministic epoch: 2025-01-01T00:00:00Z + virtual_time_ms
                Ok(JsValue::Number(
                    (1_735_689_600_000u64 + self.virtual_time_ms) as f64,
                ))
            }
            NativeFn::DateCtor => {
                let ms = match args.first() {
                    None => (1_735_689_600_000u64 + self.virtual_time_ms) as f64,
                    Some(JsValue::Number(n)) => *n,
                    Some(v) => {
                        let s = self.to_string_val(v);
                        s.parse::<f64>().unwrap_or(0.0)
                    }
                };
                let o = Rc::new(RefCell::new(JsObject {
                    props: BTreeMap::new(),
                    proto: None,
                    tag: Some("Date".into()),
                }));
                o.borrow_mut().set("__ms".into(), JsValue::Number(ms));
                Ok(JsValue::Object(o))
            }
            NativeFn::ErrorCtor(name) => {
                let o = Rc::new(RefCell::new(JsObject {
                    props: BTreeMap::new(),
                    proto: None,
                    tag: Some("Error".into()),
                }));
                let msg = arg_str(0);
                o.borrow_mut().set("name".into(), JsValue::String(name.clone()));
                o.borrow_mut().set("message".into(), JsValue::String(msg));
                Ok(JsValue::Object(o))
            }
            NativeFn::MapCtor => {
                let mut items = Vec::new();
                if let Some(first) = args.first() {
                    for entry in self.value_to_iterable(first)? {
                        let pair = self.value_to_iterable(&entry)?;
                        let k = pair.first().cloned().unwrap_or(JsValue::Undefined);
                        let v = pair.get(1).cloned().unwrap_or(JsValue::Undefined);
                        items.push((k, v));
                    }
                }
                Ok(JsValue::Map(Rc::new(RefCell::new(items))))
            }
            NativeFn::SetCtor => {
                let mut items = Vec::new();
                if let Some(first) = args.first() {
                    for entry in self.value_to_iterable(first)? {
                        if !items.iter().any(|x| same_value_zero(x, &entry)) {
                            items.push(entry);
                        }
                    }
                }
                Ok(JsValue::Set(Rc::new(RefCell::new(items))))
            }
            NativeFn::PromiseCtor => {
                let state = Rc::new(RefCell::new(PromiseState::Pending {
                    on_fulfill: Vec::new(),
                    on_reject: Vec::new(),
                }));
                if let Some(executor) = args.first() {
                    let resolve = JsValue::Function(Rc::new(JsFunction::Native {
                        _name: "resolve".into(),
                        kind: NativeFn::PromiseFinish {
                            target: Rc::clone(&state),
                            resolve: true,
                        },
                    }));
                    let reject = JsValue::Function(Rc::new(JsFunction::Native {
                        _name: "reject".into(),
                        kind: NativeFn::PromiseFinish {
                            target: Rc::clone(&state),
                            resolve: false,
                        },
                    }));
                    if let Err(EvalSignal::Throw(err)) =
                        self.call_value(executor, &JsValue::Undefined, &[resolve, reject])
                    {
                        self.settle_promise(&state, Err(err));
                    }
                }
                Ok(JsValue::Promise(state))
            }
            NativeFn::PromiseFinish { target, resolve } => {
                let v = args.first().cloned().unwrap_or(JsValue::Undefined);
                if *resolve {
                    self.settle_promise(target, Ok(v));
                } else {
                    self.settle_promise(target, Err(v));
                }
                Ok(JsValue::Undefined)
            }
            NativeFn::PromiseResolve => {
                let v = args.first().cloned().unwrap_or(JsValue::Undefined);
                if matches!(v, JsValue::Promise(_)) {
                    return Ok(v);
                }
                Ok(JsValue::Promise(Rc::new(RefCell::new(
                    PromiseState::Fulfilled(v),
                ))))
            }
            NativeFn::PromiseReject => {
                let v = args.first().cloned().unwrap_or(JsValue::Undefined);
                Ok(JsValue::Promise(Rc::new(RefCell::new(
                    PromiseState::Rejected(v),
                ))))
            }
            NativeFn::PromiseAll => {
                let items = match args.first() {
                    Some(v) => self.value_to_iterable(v)?,
                    None => Vec::new(),
                };
                let mut results = Vec::with_capacity(items.len());
                for item in items {
                    match item {
                        JsValue::Promise(p) => match &*p.borrow() {
                            PromiseState::Fulfilled(v) => results.push(v.clone()),
                            PromiseState::Rejected(e) => {
                                return Ok(JsValue::Promise(Rc::new(RefCell::new(
                                    PromiseState::Rejected(e.clone()),
                                ))));
                            }
                            PromiseState::Pending { .. } => results.push(JsValue::Undefined),
                        },
                        other => results.push(other),
                    }
                }
                Ok(JsValue::Promise(Rc::new(RefCell::new(
                    PromiseState::Fulfilled(JsValue::Array(Rc::new(RefCell::new(results)))),
                ))))
            }
            NativeFn::UrlCtor => {
                let raw = arg_str(0);
                let full = if args.len() > 1 {
                    resolve_reference(&arg_str(1), &raw)
                } else {
                    raw
                };
                let mut obj = build_location_object(&full);
                let search = obj
                    .get("search")
                    .map(|v| self.to_string_val(&v))
                    .unwrap_or_default();
                obj.set("searchParams".into(), build_search_params_object(&search));
                Ok(JsValue::Object(Rc::new(RefCell::new(obj))))
            }
            NativeFn::UrlSearchParamsCtor => {
                let query = arg_str(0);
                Ok(build_search_params_object(&query))
            }
            NativeFn::EventCtor => {
                let ev = Rc::new(RefCell::new(JsObject::new()));
                ev.borrow_mut().set("type".into(), JsValue::String(arg_str(0)));
                if let Some(JsValue::Object(init)) = args.get(1) {
                    if let Some(detail) = init.borrow().get("detail") {
                        ev.borrow_mut().set("detail".into(), detail);
                    }
                }
                Ok(JsValue::Object(ev))
            }
            NativeFn::Console(level) => {
                let msg = args
                    .iter()
                    .map(|v| self.to_string_val(v))
                    .collect::<Vec<_>>()
                    .join(" ");
                self.console_logs.push(format!("[{level}] {msg}"));
                Ok(JsValue::Undefined)
            }
            NativeFn::Math(op) => {
                let n0 = args.first().map(to_number).unwrap_or(f64::NAN);
                let n1 = args.get(1).map(to_number).unwrap_or(f64::NAN);
                Ok(JsValue::Number(match op.as_str() {
                    "abs" => n0.abs(),
                    "floor" => n0.floor(),
                    "ceil" => n0.ceil(),
                    "round" => (n0 + 0.5).floor(),
                    "trunc" => n0.trunc(),
                    "sqrt" => n0.sqrt(),
                    "cbrt" => n0.cbrt(),
                    "sin" => n0.sin(),
                    "cos" => n0.cos(),
                    "tan" => n0.tan(),
                    "asin" => n0.asin(),
                    "acos" => n0.acos(),
                    "atan" => n0.atan(),
                    "atan2" => n0.atan2(n1),
                    "exp" => n0.exp(),
                    "log" => n0.ln(),
                    "log2" => n0.log2(),
                    "log10" => n0.log10(),
                    "pow" => n0.powf(n1),
                    "sign" => {
                        if n0.is_nan() || n0 == 0.0 {
                            n0
                        } else if n0 > 0.0 {
                            1.0
                        } else {
                            -1.0
                        }
                    }
                    "min" => {
                        if args.is_empty() {
                            f64::INFINITY
                        } else {
                            let mut best = f64::INFINITY;
                            for a in args {
                                let v = to_number(a);
                                if v.is_nan() {
                                    best = f64::NAN;
                                    break;
                                }
                                if v < best {
                                    best = v;
                                }
                            }
                            best
                        }
                    }
                    "max" => {
                        if args.is_empty() {
                            f64::NEG_INFINITY
                        } else {
                            let mut best = f64::NEG_INFINITY;
                            for a in args {
                                let v = to_number(a);
                                if v.is_nan() {
                                    best = f64::NAN;
                                    break;
                                }
                                if v > best {
                                    best = v;
                                }
                            }
                            best
                        }
                    }
                    "hypot" => args
                        .iter()
                        .map(|a| {
                            let v = to_number(a);
                            v * v
                        })
                        .sum::<f64>()
                        .sqrt(),
                    "random" => self.next_random(),
                    "clz32" => (to_u32(args.first().unwrap_or(&JsValue::Number(0.0))).leading_zeros()) as f64,
                    "imul" => (to_i32(args.first().unwrap_or(&JsValue::Number(0.0)))
                        .wrapping_mul(to_i32(args.get(1).unwrap_or(&JsValue::Number(0.0)))))
                        as f64,
                    _ => f64::NAN,
                }))
            }
            NativeFn::JsonParse => {
                let raw = arg_str(0);
                let parsed: JsonValue = serde_json::from_str(&raw).map_err(|e| {
                    EvalSignal::Throw(JsValue::String(format!("JSON.parse failed: {e}")))
                })?;
                Ok(json_to_js(&parsed))
            }
            NativeFn::JsonStringify => {
                let val = args.first().cloned().unwrap_or(JsValue::Undefined);
                let jv = self.js_to_json(&val);
                let indent = args.get(2).and_then(|v| match v {
                    JsValue::Number(n) if *n > 0.0 => Some(*n as usize),
                    _ => None,
                });
                let out = if indent.is_some() {
                    serde_json::to_string_pretty(&jv).unwrap_or_else(|_| "null".into())
                } else {
                    serde_json::to_string(&jv).unwrap_or_else(|_| "null".into())
                };
                Ok(JsValue::String(out))
            }
            NativeFn::ObjectStatic(op) => match op.as_str() {
                "keys" => {
                    let keys = match args.first() {
                        Some(JsValue::Object(o)) => o
                            .borrow()
                            .props
                            .keys()
                            .map(|k| JsValue::String(k.clone()))
                            .collect(),
                        Some(JsValue::Array(a)) => (0..a.borrow().len())
                            .map(|i| JsValue::String(i.to_string()))
                            .collect(),
                        _ => Vec::new(),
                    };
                    Ok(JsValue::Array(Rc::new(RefCell::new(keys))))
                }
                "values" => {
                    let vals = match args.first() {
                        Some(JsValue::Object(o)) => o.borrow().props.values().cloned().collect(),
                        Some(JsValue::Array(a)) => a.borrow().clone(),
                        _ => Vec::new(),
                    };
                    Ok(JsValue::Array(Rc::new(RefCell::new(vals))))
                }
                "entries" => {
                    let entries = match args.first() {
                        Some(JsValue::Object(o)) => o
                            .borrow()
                            .props
                            .iter()
                            .map(|(k, v)| {
                                JsValue::Array(Rc::new(RefCell::new(vec![
                                    JsValue::String(k.clone()),
                                    v.clone(),
                                ])))
                            })
                            .collect(),
                        _ => Vec::new(),
                    };
                    Ok(JsValue::Array(Rc::new(RefCell::new(entries))))
                }
                "fromEntries" => {
                    let obj = Rc::new(RefCell::new(JsObject::new()));
                    if let Some(iter) = args.first() {
                        for entry in self.value_to_iterable(iter)? {
                            let pair = self.value_to_iterable(&entry)?;
                            if let Some(k) = pair.first() {
                                let ks = self.to_string_val(k);
                                let v = pair.get(1).cloned().unwrap_or(JsValue::Undefined);
                                obj.borrow_mut().set(ks, v);
                            }
                        }
                    }
                    Ok(JsValue::Object(obj))
                }
                "assign" => {
                    let target = args.first().cloned().unwrap_or_else(|| {
                        JsValue::Object(Rc::new(RefCell::new(JsObject::new())))
                    });
                    if let JsValue::Object(t) = &target {
                        for src in args.iter().skip(1) {
                            if let JsValue::Object(s) = src {
                                for (k, v) in s.borrow().props.iter() {
                                    t.borrow_mut().set(k.clone(), v.clone());
                                }
                            }
                        }
                    }
                    Ok(target)
                }
                "create" => {
                    let proto = match args.first() {
                        Some(JsValue::Object(p)) => Some(Rc::clone(p)),
                        _ => None,
                    };
                    Ok(JsValue::Object(Rc::new(RefCell::new(JsObject {
                        props: BTreeMap::new(),
                        proto,
                        tag: None,
                    }))))
                }
                "freeze" => Ok(args.first().cloned().unwrap_or(JsValue::Undefined)),
                "is" => {
                    let a = args.first().cloned().unwrap_or(JsValue::Undefined);
                    let b = args.get(1).cloned().unwrap_or(JsValue::Undefined);
                    Ok(JsValue::Bool(same_value_zero(&a, &b)))
                }
                _ => Ok(JsValue::Undefined),
            },
            NativeFn::ArrayStatic(op) => match op.as_str() {
                "isArray" => Ok(JsValue::Bool(matches!(args.first(), Some(JsValue::Array(_))))),
                "of" => Ok(JsValue::Array(Rc::new(RefCell::new(args.to_vec())))),
                "from" => {
                    let mut items = match args.first() {
                        Some(v) => self.value_to_iterable(v)?,
                        None => Vec::new(),
                    };
                    if let Some(mapper) = args.get(1).filter(|v| matches!(v, JsValue::Function(_)))
                    {
                        let mut mapped = Vec::with_capacity(items.len());
                        for (i, item) in items.into_iter().enumerate() {
                            mapped.push(self.call_value(
                                mapper,
                                &JsValue::Undefined,
                                &[item, JsValue::Number(i as f64)],
                            )?);
                        }
                        items = mapped;
                    }
                    Ok(JsValue::Array(Rc::new(RefCell::new(items))))
                }
                _ => Ok(JsValue::Undefined),
            },
            NativeFn::NumberStatic(op) => match op.as_str() {
                "isNaN" => Ok(JsValue::Bool(matches!(
                    args.first(),
                    Some(JsValue::Number(n)) if n.is_nan()
                ))),
                "isFinite" => Ok(JsValue::Bool(matches!(
                    args.first(),
                    Some(JsValue::Number(n)) if n.is_finite()
                ))),
                "isInteger" => Ok(JsValue::Bool(matches!(
                    args.first(),
                    Some(JsValue::Number(n)) if n.is_finite() && n.fract() == 0.0
                ))),
                "parseInt" => self.call_native(&NativeFn::ParseInt, &JsValue::Undefined, args),
                "parseFloat" => self.call_native(&NativeFn::ParseFloat, &JsValue::Undefined, args),
                _ => Ok(JsValue::Undefined),
            },
            NativeFn::StringStatic(op) => match op.as_str() {
                "fromCharCode" | "fromCodePoint" => {
                    let s: String = args
                        .iter()
                        .filter_map(|v| char::from_u32(to_u32(v)))
                        .collect();
                    Ok(JsValue::String(s))
                }
                _ => Ok(JsValue::Undefined),
            },
            NativeFn::PerformanceNow => Ok(JsValue::Number(self.virtual_time_ms as f64)),
            NativeFn::Storage(op, is_session) => {
                let key = arg_str(0);
                let val = arg_str(1);
                let map = if *is_session {
                    &mut self.session_storage
                } else {
                    &mut self.local_storage
                };
                Ok(match op.as_str() {
                    "getItem" => map
                        .get(&key)
                        .cloned()
                        .map(JsValue::String)
                        .unwrap_or(JsValue::Null),
                    "setItem" => {
                        map.insert(key, val);
                        JsValue::Undefined
                    }
                    "removeItem" => {
                        map.remove(&key);
                        JsValue::Undefined
                    }
                    "clear" => {
                        map.clear();
                        JsValue::Undefined
                    }
                    "key" => {
                        let idx = args.first().map(|v| to_number(v) as usize).unwrap_or(0);
                        map.keys()
                            .nth(idx)
                            .cloned()
                            .map(JsValue::String)
                            .unwrap_or(JsValue::Null)
                    }
                    _ => JsValue::Undefined,
                })
            }
            NativeFn::WindowEvent(op) => match op.as_str() {
                "add" => {
                    let ev = arg_str(0);
                    if let Some(cb) = args.get(1) {
                        if matches!(cb, JsValue::Function(_)) {
                            self.listeners
                                .entry((EventTargetKey::Window, ev))
                                .or_default()
                                .push(cb.clone());
                        }
                    }
                    Ok(JsValue::Undefined)
                }
                "remove" => {
                    let ev = arg_str(0);
                    if let Some(cb) = args.get(1) {
                        if let Some(list) = self.listeners.get_mut(&(EventTargetKey::Window, ev)) {
                            list.retain(|item| !strict_eq(item, cb));
                        }
                    }
                    Ok(JsValue::Undefined)
                }
                "dispatch" => {
                    let ev_obj = args.first().cloned().unwrap_or(JsValue::Undefined);
                    let ev_type = self.get_property(&ev_obj, "type")?;
                    let ev_name = self.to_string_val(&ev_type);
                    let cbs = self
                        .listeners
                        .get(&(EventTargetKey::Window, ev_name))
                        .cloned()
                        .unwrap_or_default();
                    let w = JsValue::Object(Rc::clone(&self.window_obj));
                    for cb in cbs {
                        self.call_value(&cb, &w, std::slice::from_ref(&ev_obj))?;
                    }
                    Ok(JsValue::Bool(true))
                }
                _ => Ok(JsValue::Undefined),
            },
            NativeFn::DocumentMethod(op) => match op.as_str() {
                "getElementById" => Ok(self
                    .arena
                    .get_element_by_id(&arg_str(0))
                    .map(JsValue::DomNode)
                    .unwrap_or(JsValue::Null)),
                "getElementsByTagName" => Ok(JsValue::DomCollection(
                    self.arena.get_elements_by_tag_name(self.arena.root, &arg_str(0)),
                )),
                "getElementsByClassName" => Ok(JsValue::DomCollection(
                    self.arena
                        .get_elements_by_class_name(self.arena.root, &arg_str(0)),
                )),
                "querySelector" => Ok(self
                    .arena
                    .query_selector(self.arena.root, &arg_str(0))
                    .map(JsValue::DomNode)
                    .unwrap_or(JsValue::Null)),
                "querySelectorAll" => Ok(JsValue::DomCollection(
                    self.arena.query_selector_all(self.arena.root, &arg_str(0)),
                )),
                "createElement" => Ok(JsValue::DomNode(self.arena.create_element(&arg_str(0)))),
                "createElementNS" => Ok(JsValue::DomNode(self.arena.create_element(&arg_str(1)))),
                "createTextNode" => Ok(JsValue::DomNode(self.arena.create_text(arg_str(0)))),
                "createDocumentFragment" => Ok(JsValue::DomNode(self.arena.create_fragment())),
                "write" | "writeln" => {
                    let mut html = args
                        .iter()
                        .map(|a| self.to_string_val(a))
                        .collect::<String>();
                    if op == "writeln" {
                        html.push('\n');
                    }
                    let target = self
                        .arena
                        .find_first_tag(self.arena.root, "body")
                        .unwrap_or(self.arena.root);
                    let frag = self.arena.parse_fragment_into(&html);
                    for cid in frag {
                        self.arena.append_child(target, cid);
                    }
                    Ok(JsValue::Undefined)
                }
                "addEventListener" => {
                    let ev = arg_str(0);
                    if let Some(cb) = args.get(1) {
                        if matches!(cb, JsValue::Function(_)) {
                            self.listeners
                                .entry((EventTargetKey::Document, ev))
                                .or_default()
                                .push(cb.clone());
                        }
                    }
                    Ok(JsValue::Undefined)
                }
                "removeEventListener" => {
                    let ev = arg_str(0);
                    if let Some(cb) = args.get(1) {
                        if let Some(list) = self.listeners.get_mut(&(EventTargetKey::Document, ev)) {
                            list.retain(|item| !strict_eq(item, cb));
                        }
                    }
                    Ok(JsValue::Undefined)
                }
                "dispatchEvent" => {
                    let ev_obj = args.first().cloned().unwrap_or(JsValue::Undefined);
                    let ev_type = self.get_property(&ev_obj, "type")?;
                    let ev_name = self.to_string_val(&ev_type);
                    let cbs = self
                        .listeners
                        .get(&(EventTargetKey::Document, ev_name))
                        .cloned()
                        .unwrap_or_default();
                    let d = JsValue::Object(Rc::clone(&self.document_obj));
                    for cb in cbs {
                        self.call_value(&cb, &d, std::slice::from_ref(&ev_obj))?;
                    }
                    Ok(JsValue::Bool(true))
                }
                _ => Ok(JsValue::Undefined),
            },
        }
    }

    fn value_to_iterable(&self, val: &JsValue) -> EvalResult<Vec<JsValue>> {
        match val {
            JsValue::Array(a) => Ok(a.borrow().clone()),
            JsValue::TypedArray {
                kind,
                buffer,
                byte_offset,
                length,
            } => {
                self.check_iterable_allocation(*length, kind.name())?;
                let bytes = buffer.borrow();
                Ok((0..*length)
                    .map(|i| JsValue::Number(kind.read(&bytes, *byte_offset, i).unwrap_or(0.0)))
                    .collect())
            }
            JsValue::DomCollection(list) => {
                Ok(list.iter().copied().map(JsValue::DomNode).collect())
            }
            JsValue::String(s) => Ok(s.chars().map(|c| JsValue::String(c.to_string())).collect()),
            JsValue::Set(s) => Ok(s.borrow().clone()),
            JsValue::Map(m) => Ok(m
                .borrow()
                .iter()
                .map(|(k, v)| JsValue::Array(Rc::new(RefCell::new(vec![k.clone(), v.clone()]))))
                .collect()),
            JsValue::Object(o) => {
                if let Some(JsValue::Number(len)) = o.borrow().get("length") {
                    if len.is_nan() || len <= 0.0 {
                        return Ok(Vec::new());
                    }
                    if !len.is_finite() || len.trunc() >= (isize::MAX as f64) {
                        return Err(self.range_error(format!(
                            "Array-like iterable length ({len}) exceeds addressable memory"
                        )));
                    }
                    let n = len.trunc() as usize;
                    self.check_iterable_allocation(n, "Array-like iterable")?;
                    let mut out = Vec::new();
                    out.try_reserve_exact(n).map_err(|err| {
                        self.range_error(format!(
                            "Array-like iterable could not allocate {n} items: {err}"
                        ))
                    })?;
                    let borrow = o.borrow();
                    if borrow.props.len() == 1
                        && borrow.props.contains_key("length")
                        && borrow.proto.is_none()
                    {
                        out.resize(n, JsValue::Undefined);
                    } else {
                        for i in 0..n {
                            out.push(borrow.get(&i.to_string()).unwrap_or(JsValue::Undefined));
                        }
                    }
                    Ok(out)
                } else {
                    Ok(Vec::new())
                }
            }
            _ => Ok(Vec::new()),
        }
    }

    fn to_string_val(&self, val: &JsValue) -> String {
        match val {
            JsValue::Undefined => "undefined".into(),
            JsValue::Null => "null".into(),
            JsValue::Bool(b) => b.to_string(),
            JsValue::Number(n) => format_js_number(*n),
            JsValue::String(s) => s.clone(),
            JsValue::Array(a) => a
                .borrow()
                .iter()
                .map(|v| {
                    if matches!(v, JsValue::Null | JsValue::Undefined) {
                        String::new()
                    } else {
                        self.to_string_val(v)
                    }
                })
                .collect::<Vec<_>>()
                .join(","),
            JsValue::ArrayBuffer(_) => "[object ArrayBuffer]".into(),
            JsValue::TypedArray {
                kind,
                buffer,
                byte_offset,
                length,
            } => {
                let bytes = buffer.borrow();
                (0..*length)
                    .map(|i| format_js_number(kind.read(&bytes, *byte_offset, i).unwrap_or(0.0)))
                    .collect::<Vec<_>>()
                    .join(",")
            }
            JsValue::Object(o) => {
                if o.borrow().tag.as_deref() == Some("Error") {
                    let name = o
                        .borrow()
                        .get("name")
                        .map(|v| self.to_string_val(&v))
                        .unwrap_or_else(|| "Error".into());
                    let msg = o
                        .borrow()
                        .get("message")
                        .map(|v| self.to_string_val(&v))
                        .unwrap_or_default();
                    return if msg.is_empty() {
                        name
                    } else {
                        format!("{name}: {msg}")
                    };
                }
                "[object Object]".into()
            }
            JsValue::Function(_) => "[Function]".into(),
            JsValue::DomNode(id) => match self.arena.tag_name(*id) {
                Some(t) => format!("[object HTML{}Element]", t.to_ascii_uppercase()),
                None => "[object Node]".into(),
            },
            JsValue::DomCollection(_) => "[object NodeList]".into(),
            JsValue::StyleProxy(_) => "[object CSSStyleDeclaration]".into(),
            JsValue::ClassList(id) => self.arena.get_attribute(*id, "class").unwrap_or_default(),
            JsValue::DatasetProxy(_) => "[object DOMStringMap]".into(),
            JsValue::Canvas2d(_) => "[object CanvasRenderingContext2D]".into(),
            JsValue::Promise(_) => "[object Promise]".into(),
            JsValue::Map(_) => "[object Map]".into(),
            JsValue::Set(_) => "[object Set]".into(),
            JsValue::Regex(p, f) => format!("/{p}/{f}"),
        }
    }

    pub(super) fn js_to_json(&self, val: &JsValue) -> JsonValue {
        match val {
            JsValue::Null | JsValue::Undefined => JsonValue::Null,
            JsValue::Bool(b) => JsonValue::Bool(*b),
            JsValue::Number(n) => {
                if n.is_finite() {
                    if n.fract() == 0.0 && *n >= (i64::MIN as f64) && *n <= (i64::MAX as f64) {
                        JsonValue::Number(serde_json::Number::from(*n as i64))
                    } else {
                        serde_json::Number::from_f64(*n)
                            .map(JsonValue::Number)
                            .unwrap_or(JsonValue::Null)
                    }
                } else {
                    JsonValue::Null
                }
            }
            JsValue::String(s) => JsonValue::String(s.clone()),
            JsValue::Array(a) => {
                JsonValue::Array(a.borrow().iter().map(|v| self.js_to_json(v)).collect())
            }
            JsValue::TypedArray {
                kind,
                buffer,
                byte_offset,
                length,
            } => {
                let bytes = buffer.borrow();
                let mut map = serde_json::Map::new();
                for i in 0..*length {
                    let n = kind.read(&bytes, *byte_offset, i).unwrap_or(0.0);
                    map.insert(i.to_string(), self.js_to_json(&JsValue::Number(n)));
                }
                JsonValue::Object(map)
            }
            JsValue::Object(o) => {
                let mut map = serde_json::Map::new();
                for (k, v) in o.borrow().props.iter() {
                    if !matches!(v, JsValue::Undefined | JsValue::Function(_)) {
                        map.insert(k.clone(), self.js_to_json(v));
                    }
                }
                JsonValue::Object(map)
            }
            _ => JsonValue::Null,
        }
    }
}

pub(super) fn json_to_js(v: &JsonValue) -> JsValue {
    match v {
        JsonValue::Null => JsValue::Null,
        JsonValue::Bool(b) => JsValue::Bool(*b),
        JsonValue::Number(n) => JsValue::Number(n.as_f64().unwrap_or(0.0)),
        JsonValue::String(s) => JsValue::String(s.clone()),
        JsonValue::Array(arr) => {
            JsValue::Array(Rc::new(RefCell::new(arr.iter().map(json_to_js).collect())))
        }
        JsonValue::Object(map) => {
            let obj = Rc::new(RefCell::new(JsObject::new()));
            for (k, val) in map {
                obj.borrow_mut().set(k.clone(), json_to_js(val));
            }
            JsValue::Object(obj)
        }
    }
}

fn is_truthy(val: &JsValue) -> bool {
    match val {
        JsValue::Undefined | JsValue::Null => false,
        JsValue::Bool(b) => *b,
        JsValue::Number(n) => *n != 0.0 && !n.is_nan(),
        JsValue::String(s) => !s.is_empty(),
        _ => true,
    }
}

fn to_number(val: &JsValue) -> f64 {
    match val {
        JsValue::Undefined => f64::NAN,
        JsValue::Null => 0.0,
        JsValue::Bool(b) => {
            if *b {
                1.0
            } else {
                0.0
            }
        }
        JsValue::Number(n) => *n,
        JsValue::String(s) => {
            let t = s.trim();
            if t.is_empty() {
                0.0
            } else if let Some(hex) = t.strip_prefix("0x").or_else(|| t.strip_prefix("0X")) {
                u64::from_str_radix(hex, 16)
                    .map(|n| n as f64)
                    .unwrap_or(f64::NAN)
            } else {
                t.parse::<f64>().unwrap_or(f64::NAN)
            }
        }
        _ => f64::NAN,
    }
}

fn to_i32(val: &JsValue) -> i32 {
    let n = to_number(val);
    if !n.is_finite() || n == 0.0 {
        0
    } else {
        (n.trunc() as i64) as i32
    }
}

fn to_u32(val: &JsValue) -> u32 {
    to_i32(val) as u32
}

fn format_js_number(n: f64) -> String {
    if n.is_nan() {
        return "NaN".into();
    }
    if n.is_infinite() {
        return if n.is_sign_positive() {
            "Infinity".into()
        } else {
            "-Infinity".into()
        };
    }
    if n == 0.0 {
        return "0".into();
    }
    if n.fract() == 0.0 && n.abs() < 1e15 {
        format!("{}", n as i64)
    } else {
        format!("{n}")
    }
}

fn typeof_val(val: &JsValue) -> &'static str {
    match val {
        JsValue::Undefined => "undefined",
        JsValue::Null => "object",
        JsValue::Bool(_) => "boolean",
        JsValue::Number(_) => "number",
        JsValue::String(_) => "string",
        JsValue::Function(_) => "function",
        _ => "object",
    }
}

fn strict_eq(a: &JsValue, b: &JsValue) -> bool {
    match (a, b) {
        (JsValue::Undefined, JsValue::Undefined) | (JsValue::Null, JsValue::Null) => true,
        (JsValue::Bool(x), JsValue::Bool(y)) => x == y,
        (JsValue::Number(x), JsValue::Number(y)) => x == y,
        (JsValue::String(x), JsValue::String(y)) => x == y,
        (JsValue::Array(x), JsValue::Array(y)) => Rc::ptr_eq(x, y),
        (JsValue::ArrayBuffer(x), JsValue::ArrayBuffer(y)) => Rc::ptr_eq(x, y),
        (
            JsValue::TypedArray {
                kind: kx,
                buffer: bx,
                byte_offset: ox,
                length: lx,
            },
            JsValue::TypedArray {
                kind: ky,
                buffer: by,
                byte_offset: oy,
                length: ly,
            },
        ) => kx == ky && Rc::ptr_eq(bx, by) && ox == oy && lx == ly,
        (JsValue::Object(x), JsValue::Object(y)) => Rc::ptr_eq(x, y),
        (JsValue::Function(x), JsValue::Function(y)) => Rc::ptr_eq(x, y),
        (JsValue::DomNode(x), JsValue::DomNode(y)) => x == y,
        (JsValue::Promise(x), JsValue::Promise(y)) => Rc::ptr_eq(x, y),
        (JsValue::Map(x), JsValue::Map(y)) => Rc::ptr_eq(x, y),
        (JsValue::Set(x), JsValue::Set(y)) => Rc::ptr_eq(x, y),
        _ => false,
    }
}

fn same_value_zero(a: &JsValue, b: &JsValue) -> bool {
    if let (JsValue::Number(x), JsValue::Number(y)) = (a, b) {
        if x.is_nan() && y.is_nan() {
            return true;
        }
    }
    strict_eq(a, b)
}

fn loose_eq(a: &JsValue, b: &JsValue) -> bool {
    match (a, b) {
        (JsValue::Null, JsValue::Undefined) | (JsValue::Undefined, JsValue::Null) => true,
        (JsValue::Number(_), JsValue::String(_))
        | (JsValue::String(_), JsValue::Number(_))
        | (JsValue::Bool(_), _)
        | (_, JsValue::Bool(_)) => to_number(a) == to_number(b),
        _ => strict_eq(a, b),
    }
}

fn flatten_array(items: &[JsValue], depth: usize, out: &mut Vec<JsValue>) {
    for item in items {
        if depth > 0 {
            if let JsValue::Array(sub) = item {
                flatten_array(&sub.borrow(), depth - 1, out);
                continue;
            }
        }
        out.push(item.clone());
    }
}

fn build_location_object(url: &str) -> JsObject {
    let mut obj = JsObject::new();
    obj.set("href".into(), JsValue::String(url.to_string()));
    let (without_hash, hash) = match url.split_once('#') {
        Some((l, r)) => (l, format!("#{r}")),
        None => (url, String::new()),
    };
    let (without_query, search) = match without_hash.split_once('?') {
        Some((l, r)) => (l, format!("?{r}")),
        None => (without_hash, String::new()),
    };
    let (protocol, rest) = match without_query.split_once("://") {
        Some((scheme, after)) => (format!("{scheme}:"), after),
        None => ("file:".to_string(), without_query),
    };
    let (host, pathname) = if protocol == "http:" || protocol == "https:" {
        match rest.split_once('/') {
            Some((h, p)) => (h.to_string(), format!("/{p}")),
            None => (rest.to_string(), "/".to_string()),
        }
    } else {
        (String::new(), rest.to_string())
    };
    let (hostname, port) = match host.split_once(':') {
        Some((hn, pt)) => (hn.to_string(), pt.to_string()),
        None => (host.clone(), String::new()),
    };
    let origin = if host.is_empty() {
        "null".to_string()
    } else {
        format!("{protocol}//{host}")
    };
    obj.set("protocol".into(), JsValue::String(protocol));
    obj.set("host".into(), JsValue::String(host));
    obj.set("hostname".into(), JsValue::String(hostname));
    obj.set("port".into(), JsValue::String(port));
    obj.set("pathname".into(), JsValue::String(pathname));
    obj.set("search".into(), JsValue::String(search));
    obj.set("hash".into(), JsValue::String(hash));
    obj.set("origin".into(), JsValue::String(origin));
    obj
}

fn build_search_params_object(raw_query: &str) -> JsValue {
    let query = raw_query.strip_prefix('?').unwrap_or(raw_query);
    let mut pairs = Vec::new();
    if !query.is_empty() {
        for part in query.split('&') {
            if part.is_empty() {
                continue;
            }
            let (k, v) = match part.split_once('=') {
                Some((a, b)) => (percent_decode(&a.replace('+', " ")), percent_decode(&b.replace('+', " "))),
                None => (percent_decode(&part.replace('+', " ")), String::new()),
            };
            pairs.push(JsValue::Array(Rc::new(RefCell::new(vec![
                JsValue::String(k),
                JsValue::String(v),
            ]))));
        }
    }
    let obj = Rc::new(RefCell::new(JsObject {
        props: BTreeMap::new(),
        proto: None,
        tag: Some("URLSearchParams".into()),
    }));
    obj.borrow_mut().set(
        "__entries".into(),
        JsValue::Array(Rc::new(RefCell::new(pairs))),
    );
    JsValue::Object(obj)
}

fn percent_encode(input: &str, component: bool) -> String {
    let mut out = String::with_capacity(input.len());
    for &b in input.as_bytes() {
        let safe = b.is_ascii_alphanumeric()
            || matches!(b, b'-' | b'_' | b'.' | b'!' | b'~' | b'*' | b'\'' | b'(' | b')')
            || (!component && matches!(b, b';' | b',' | b'/' | b'?' | b':' | b'@' | b'&' | b'=' | b'+' | b'$' | b'#'));
        if safe {
            out.push(b as char);
        } else {
            out.push_str(&format!("%{:02X}", b));
        }
    }
    out
}

fn percent_decode(input: &str) -> String {
    let bytes = input.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0usize;
    while i < bytes.len() {
        if bytes[i] == b'%' && i + 2 < bytes.len() {
            if let Ok(hex) = std::str::from_utf8(&bytes[i + 1..i + 3]) {
                if let Ok(v) = u8::from_str_radix(hex, 16) {
                    out.push(v);
                    i += 3;
                    continue;
                }
            }
        }
        out.push(bytes[i]);
        i += 1;
    }
    String::from_utf8_lossy(&out).to_string()
}

fn civil_from_unix(secs: i64) -> (i64, u32, u32, u32, u32, u32) {
    let days = secs.div_euclid(86_400);
    let rem = secs.rem_euclid(86_400) as u32;
    let hour = rem / 3600;
    let minute = (rem % 3600) / 60;
    let second = rem % 60;
    // Howard Hinnant's civil-from-days algorithm
    let z = days + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = (z - era * 146_097) as u64;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let y = yoe as i64 + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = y + i64::from(m <= 2);
    (year, m as u32, d as u32, hour, minute, second)
}

fn format_iso_date(ms: f64) -> String {
    let secs = (ms / 1000.0).floor() as i64;
    let millis = ms.rem_euclid(1000.0).floor() as u32;
    let (y, m, d, hh, mm, ss) = civil_from_unix(secs);
    format!("{y:04}-{m:02}-{d:02}T{hh:02}:{mm:02}:{ss:02}.{millis:03}Z")
}

// ---------------------------------------------------------------------------
// Lightweight pure-Rust regex helper for common JS string/regex patterns
// ---------------------------------------------------------------------------

fn regex_match_all(input: &str, pattern: &str, flags: &str) -> Vec<String> {
    let ci = flags.contains('i');
    let global = flags.contains('g');
    let spans = regex_find_spans(input, pattern, ci, global);
    spans.into_iter().map(|(a, b)| input[a..b].to_string()).collect()
}

fn regex_replace(input: &str, pattern: &str, flags: &str, replacement: &str) -> String {
    let ci = flags.contains('i');
    let global = flags.contains('g');
    let spans = regex_find_spans(input, pattern, ci, global);
    if spans.is_empty() {
        return input.to_string();
    }
    let mut out = String::with_capacity(input.len());
    let mut cursor = 0usize;
    for (a, b) in spans {
        out.push_str(&input[cursor..a]);
        out.push_str(replacement);
        cursor = b;
    }
    out.push_str(&input[cursor..]);
    out
}

fn regex_split(input: &str, pattern: &str, flags: &str) -> Vec<String> {
    let ci = flags.contains('i');
    let spans = regex_find_spans(input, pattern, ci, true);
    if spans.is_empty() {
        return vec![input.to_string()];
    }
    let mut out = Vec::new();
    let mut cursor = 0usize;
    for (a, b) in spans {
        out.push(input[cursor..a].to_string());
        cursor = b;
    }
    out.push(input[cursor..].to_string());
    out
}

#[derive(Clone)]
enum RxAtom {
    Any,
    Literal(char),
    Digit,
    Word,
    Space,
    NotDigit,
    NotWord,
    NotSpace,
    Class { negated: bool, chars: Vec<(char, char)> },
}

#[derive(Clone)]
struct RxItem {
    atom: RxAtom,
    min: usize,
    max: Option<usize>,
}

fn compile_rx(pattern: &str) -> (bool, bool, Vec<RxItem>) {
    let chars: Vec<char> = pattern.chars().collect();
    let mut i = 0usize;
    let anchor_start = chars.first() == Some(&'^');
    if anchor_start {
        i += 1;
    }
    let mut end = chars.len();
    let anchor_end = end > i && chars[end - 1] == '$' && (end < 2 || chars[end - 2] != '\\');
    if anchor_end {
        end -= 1;
    }
    let mut items = Vec::new();
    while i < end {
        let atom = match chars[i] {
            '.' => {
                i += 1;
                RxAtom::Any
            }
            '\\' if i + 1 < end => {
                let c = chars[i + 1];
                i += 2;
                match c {
                    'd' => RxAtom::Digit,
                    'D' => RxAtom::NotDigit,
                    'w' => RxAtom::Word,
                    'W' => RxAtom::NotWord,
                    's' => RxAtom::Space,
                    'S' => RxAtom::NotSpace,
                    'n' => RxAtom::Literal('\n'),
                    'r' => RxAtom::Literal('\r'),
                    't' => RxAtom::Literal('\t'),
                    other => RxAtom::Literal(other),
                }
            }
            '[' => {
                i += 1;
                let negated = i < end && chars[i] == '^';
                if negated {
                    i += 1;
                }
                let mut ranges = Vec::new();
                while i < end && chars[i] != ']' {
                    let c = chars[i];
                    if i + 2 < end && chars[i + 1] == '-' && chars[i + 2] != ']' {
                        ranges.push((c, chars[i + 2]));
                        i += 3;
                    } else {
                        ranges.push((c, c));
                        i += 1;
                    }
                }
                if i < end {
                    i += 1;
                }
                RxAtom::Class {
                    negated,
                    chars: ranges,
                }
            }
            c => {
                i += 1;
                RxAtom::Literal(c)
            }
        };
        let (min, max) = if i < end {
            match chars[i] {
                '*' => {
                    i += 1;
                    (0, None)
                }
                '+' => {
                    i += 1;
                    (1, None)
                }
                '?' => {
                    i += 1;
                    (0, Some(1))
                }
                _ => (1, Some(1)),
            }
        } else {
            (1, Some(1))
        };
        items.push(RxItem { atom, min, max });
    }
    (anchor_start, anchor_end, items)
}

fn atom_matches(atom: &RxAtom, ch: char, ci: bool) -> bool {
    match atom {
        RxAtom::Any => ch != '\n',
        RxAtom::Literal(c) => {
            if ci {
                ch.to_ascii_lowercase() == c.to_ascii_lowercase()
            } else {
                ch == *c
            }
        }
        RxAtom::Digit => ch.is_ascii_digit(),
        RxAtom::NotDigit => !ch.is_ascii_digit(),
        RxAtom::Word => ch.is_ascii_alphanumeric() || ch == '_',
        RxAtom::NotWord => !(ch.is_ascii_alphanumeric() || ch == '_'),
        RxAtom::Space => ch.is_whitespace(),
        RxAtom::NotSpace => !ch.is_whitespace(),
        RxAtom::Class { negated, chars } => {
            let cmp = if ci { ch.to_ascii_lowercase() } else { ch };
            let hit = chars.iter().any(|&(lo, hi)| {
                let a = if ci { lo.to_ascii_lowercase() } else { lo };
                let b = if ci { hi.to_ascii_lowercase() } else { hi };
                cmp >= a && cmp <= b
            });
            if *negated { !hit } else { hit }
        }
    }
}

fn rx_match_from(
    chars: &[char],
    items: &[RxItem],
    ci: bool,
    anchor_end: bool,
    pos: usize,
    item_idx: usize,
) -> Option<usize> {
    if item_idx == items.len() {
        if !anchor_end || pos == chars.len() {
            return Some(pos);
        }
        return None;
    }
    let item = &items[item_idx];
    let mut max_rep = 0usize;
    while pos + max_rep < chars.len()
        && item.max.is_none_or(|m| max_rep < m)
        && atom_matches(&item.atom, chars[pos + max_rep], ci)
    {
        max_rep += 1;
    }
    if max_rep < item.min {
        return None;
    }
    for count in (item.min..=max_rep).rev() {
        if let Some(end) = rx_match_from(chars, items, ci, anchor_end, pos + count, item_idx + 1) {
            return Some(end);
        }
    }
    None
}

fn regex_find_spans(input: &str, pattern: &str, ci: bool, global: bool) -> Vec<(usize, usize)> {
    let (anchor_start, anchor_end, items) = compile_rx(pattern);
    let char_offsets: Vec<(usize, char)> = input.char_indices().collect();
    let chars: Vec<char> = char_offsets.iter().map(|(_, c)| *c).collect();
    let mut out = Vec::new();
    let mut pos = 0usize;
    while pos <= chars.len() {
        if let Some(end_char) = rx_match_from(&chars, &items, ci, anchor_end, pos, 0) {
            let byte_a = if pos < char_offsets.len() {
                char_offsets[pos].0
            } else {
                input.len()
            };
            let byte_b = if end_char < char_offsets.len() {
                char_offsets[end_char].0
            } else {
                input.len()
            };
            out.push((byte_a, byte_b));
            if !global {
                break;
            }
            pos = if end_char > pos { end_char } else { pos + 1 };
        } else {
            if anchor_start {
                break;
            }
            pos += 1;
        }
    }
    out
}
