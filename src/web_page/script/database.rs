//! Origin-separated object stores. A transaction stages a private snapshot
//! and publishes it atomically after the request queue has drained.
use super::*;
use crate::web_page::R;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::path::PathBuf;
use std::sync::Mutex;
static WRITER: Mutex<()> = Mutex::new(());

#[derive(Default, Serialize, Deserialize, Clone)]
struct Store {
    key_path: Option<String>,
    auto: bool,
    next: u64,
    records: BTreeMap<String, JsonValue>,
}
#[derive(Default, Serialize, Deserialize, Clone)]
struct Data {
    version: u64,
    revision: u64,
    stores: BTreeMap<String, Store>,
}
struct Transaction {
    path: PathBuf,
    data: Data,
    writable: bool,
    active: bool,
    aborted: bool,
    pending: usize,
}
type Session = Rc<RefCell<Transaction>>;

fn path(rt: &Runtime, name: &str) -> R<PathBuf> {
    let base = &rt.base_url;
    let origin = if crate::web_page::network::remote(base) {
        crate::stream_ingest::ParsedUrl::parse(base)?
            .origin()
            .to_ascii_lowercase()
    } else {
        let local = crate::web_page::parse_local_path(base)?
            .ok_or("Opaque document has no storage origin")?;
        let p = std::fs::canonicalize(local).map_err(|e| e.to_string())?;
        p.parent()
            .ok_or("No document directory")?
            .to_string_lossy()
            .into_owned()
    };
    let dir = std::env::var_os("DISC_LIBRARY_DATA")
        .map(PathBuf::from)
        .unwrap_or_else(crate::overrides::default_data_dir);
    let key = Sha256::digest(format!("{origin}\0{name}").as_bytes());
    Ok(dir.join("web-storage").join(format!("{key:x}.json")))
}
fn read(path: &PathBuf) -> R<Data> {
    match std::fs::read(path) {
        Ok(bytes) => serde_json::from_slice(&bytes).map_err(|e| e.to_string()),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(Data::default()),
        Err(e) => Err(e.to_string()),
    }
}
fn commit(t: &mut Transaction) -> R<()> {
    t.active = false;
    if t.aborted {
        return Err("Transaction aborted".into());
    }
    if !t.writable {
        return Ok(());
    }
    let _guard = WRITER.lock().map_err(|_| "Object store lock unavailable")?;
    if read(&t.path)?.revision != t.data.revision {
        return Err("Concurrent database update".into());
    }
    t.data.revision = t
        .data
        .revision
        .checked_add(1)
        .ok_or("Database revision overflow")?;
    let text = serde_json::to_string(&t.data).map_err(|e| e.to_string())?;
    crate::render_queue::write_atomic(&t.path, &text)
}
fn finish(rt: &mut Runtime, tx: V, s: Session) {
    defer(rt, move |rt| {
        if s.borrow().pending != 0 {
            finish(rt, tx.clone(), s.clone());
            return Ok(V::Undefined);
        }
        let result = commit(&mut s.borrow_mut());
        match result {
            Ok(()) => event(rt, &tx, "complete", object()),
            Err(e) => {
                set(&tx, "error", string(&e));
                rt.warnings.push(e);
                event(rt, &tx, "abort", object())
            }
        }
    });
}
fn request(rt: &mut Runtime, session: &Session, result: R<V>) -> V {
    let req = object();
    let target = req.clone();
    let s = session.clone();
    s.borrow_mut().pending += 1;
    defer(rt, move |rt| {
        s.borrow_mut().pending -= 1;
        set(&target, "readyState", string("done"));
        match &result {
            Ok(value) => {
                set(&target, "result", value.clone());
                event(rt, &target, "success", object())
            }
            Err(e) => {
                s.borrow_mut().aborted = true;
                set(&target, "error", string(e));
                event(rt, &target, "error", object())
            }
        }
    });
    req
}
fn key(rt: &Runtime, v: &V) -> R<String> {
    match v {
        V::Number(n) if n.is_finite() => Ok(rt.js_to_json(v).to_string()),
        V::String(_) => Ok(rt.js_to_json(v).to_string()),
        _ => Err("Expected string or numeric key".into()),
    }
}

// Use the interpreter stack and allocation policy for structured values.
// The persistent representation accepts JSON data, never function handles.
fn record(rt: &mut Runtime, value: &V, ancestors: &mut Vec<usize>) -> EvalResult<JsonValue> {
    rt.tick_budget()?;
    if ancestors.len() >= MAX_CALL_DEPTH {
        return Err(err("Record exceeds the interpreter stack"));
    }
    let address = match value {
        V::Array(a) => Rc::as_ptr(a) as usize,
        V::Object(o) => Rc::as_ptr(o) as usize,
        V::Null | V::Bool(_) | V::String(_) => return Ok(rt.js_to_json(value)),
        V::Number(n) if n.is_finite() => return Ok(rt.js_to_json(value)),
        _ => return Err(err("Value cannot be stored as a database record")),
    };
    if ancestors.contains(&address) {
        return Err(err("Circular database record"));
    }
    ancestors.push(address);
    let data = match value {
        V::Array(a) => {
            let a = a.borrow();
            rt.check_iterable_allocation(a.len(), "Database record")?;
            JsonValue::Array(
                a.iter()
                    .map(|v| record(rt, v, ancestors))
                    .collect::<EvalResult<Vec<_>>>()?,
            )
        }
        V::Object(o) => {
            let mut map = serde_json::Map::new();
            for (k, v) in &o.borrow().props {
                map.insert(k.clone(), record(rt, v, ancestors)?);
            }
            JsonValue::Object(map)
        }
        _ => unreachable!(),
    };
    ancestors.pop();
    Ok(data)
}

fn store(name: String, s: Session) -> V {
    let o = object();
    set(&o, "name", string(&name));
    for op in [
        "get",
        "put",
        "add",
        "delete",
        "clear",
        "count",
        "getAll",
        "getAllKeys",
    ] {
        let s = s.clone();
        let name = name.clone();
        method(&o, op, move |rt, _, a| {
            let mut t = s.borrow_mut();
            if !t.active || t.aborted {
                return Err(err("Inactive transaction"));
            }
            if !t.writable && matches!(op, "put" | "add" | "delete" | "clear") {
                return Err(err("Read-only transaction"));
            }
            let db = t
                .data
                .stores
                .get_mut(&name)
                .ok_or_else(|| err("Unknown object store"))?;
            let value = arg(a, 0);
            let mut payload = if matches!(op, "put" | "add") {
                record(rt, &value, &mut Vec::new())?
            } else {
                JsonValue::Null
            };
            let result = (|| -> R<V> {
                Ok(match op {
                    "get" => db
                        .records
                        .get(&key(rt, &value)?)
                        .map(json_to_js)
                        .unwrap_or(V::Undefined),
                    "count" => V::Number(if a.is_empty() {
                        db.records.len()
                    } else {
                        usize::from(db.records.contains_key(&key(rt, &value)?))
                    } as f64),
                    "getAll" => array(db.records.values().map(json_to_js).collect()),
                    "getAllKeys" => array(
                        db.records
                            .keys()
                            .map(|k| json_to_js(&serde_json::from_str(k).unwrap_or_default()))
                            .collect(),
                    ),
                    "clear" => {
                        db.records.clear();
                        V::Undefined
                    }
                    "delete" => {
                        db.records.remove(&key(rt, &value)?);
                        V::Undefined
                    }
                    _ => {
                        let mut id = db
                            .key_path
                            .as_ref()
                            .map_or_else(|| arg(a, 1), |p| get(&value, p));
                        let data = &mut payload;
                        if db.auto && matches!(id, V::Undefined) {
                            db.next = db.next.checked_add(1).ok_or("Key generator overflow")?;
                            id = V::Number(db.next as f64);
                            if let Some(p) = &db.key_path {
                                data.as_object_mut()
                                    .ok_or("Key path requires an object")?
                                    .insert(p.clone(), rt.js_to_json(&id));
                            }
                        }
                        let k = key(rt, &id)?;
                        if op == "add" && db.records.contains_key(&k) {
                            return Err("Duplicate record key".into());
                        }
                        if let V::Number(n) = id {
                            db.next = db.next.max(n as u64);
                        }
                        db.records.insert(k, payload);
                        id
                    }
                })
            })();
            drop(t);
            Ok(request(rt, &s, result))
        });
    }
    o
}

fn database(path: PathBuf, name: String, session: Session) -> V {
    let db = object();
    set(&db, "name", string(name));
    set(
        &db,
        "version",
        V::Number(session.borrow().data.version as f64),
    );
    let names = array(session.borrow().data.stores.keys().map(string).collect());
    set(&db, "objectStoreNames", names.clone());
    method(&db, "createObjectStore", move |rt, _, a| {
        let name = rt.to_string_val(&arg(a, 0));
        let options = arg(a, 1);
        let mut t = session.borrow_mut();
        if !t.active || !t.writable || t.data.stores.contains_key(&name) {
            return Err(err("Invalid object store upgrade"));
        }
        let key_path = match get(&options, "keyPath") {
            V::String(s) => Some(s),
            _ => None,
        };
        t.data.stores.insert(
            name.clone(),
            Store {
                key_path,
                auto: is_truthy(&get(&options, "autoIncrement")),
                ..Store::default()
            },
        );
        if let V::Array(arr) = &names {
            arr.borrow_mut().push(string(&name));
        }
        Ok(store(name, session.clone()))
    });
    let closed = Rc::new(std::cell::Cell::new(false));
    let flag = closed.clone();
    method(&db, "close", move |_, _, _| {
        flag.set(true);
        Ok(V::Undefined)
    });
    method(&db, "transaction", move |rt, _, a| {
        if closed.get() {
            return Err(err("Database closed"));
        }
        let data = read(&path).map_err(err)?;
        let scope = match arg(a, 0) {
            V::Array(v) => v.borrow().iter().map(|n| rt.to_string_val(n)).collect(),
            v => vec![rt.to_string_val(&v)],
        };
        if scope.is_empty() || scope.iter().any(|n| !data.stores.contains_key(n)) {
            return Err(err("Unknown object store"));
        }
        let writable = match arg(a, 1) {
            V::Undefined => false,
            V::String(s) if s == "readonly" => false,
            V::String(s) if s == "readwrite" => true,
            _ => return Err(err("Unknown transaction mode")),
        };
        let tx = object();
        let s = Rc::new(RefCell::new(Transaction {
            data,
            path: path.clone(),
            writable,
            active: true,
            aborted: false,
            pending: 0,
        }));
        let session = s.clone();
        method(&tx, "objectStore", move |rt, _, a| {
            let name = rt.to_string_val(&arg(a, 0));
            if !scope.contains(&name) {
                return Err(err("Store outside transaction"));
            }
            Ok(store(name, session.clone()))
        });
        let session = s.clone();
        method(&tx, "abort", move |_, _, _| {
            session.borrow_mut().aborted = true;
            Ok(V::Undefined)
        });
        finish(rt, tx.clone(), s);
        Ok(tx)
    });
    db
}

pub(super) fn factory() -> V {
    let o = object();
    for op in ["open", "deleteDatabase"] {
        method(&o, op, move |rt, _, a| {
            let name = rt.to_string_val(&arg(a, 0));
            let path = path(rt, &name).map_err(err)?;
            let requested = match arg(a, 1) {
                V::Undefined => None,
                V::Number(n) if n >= 1. && n.fract() == 0. => Some(n as u64),
                _ => return Err(err("Invalid database version")),
            };
            let req = object();
            let target = req.clone();
            defer(rt, move |rt| {
                let mut data = read(&path).map_err(err)?;
                let old = data.version;
                let version = requested.unwrap_or(old.max(1));
                if op == "deleteDatabase" {
                    let mut t = Transaction {
                        path: path.clone(),
                        data: Data {
                            revision: data.revision,
                            ..Default::default()
                        },
                        active: true,
                        writable: true,
                        aborted: false,
                        pending: 0,
                    };
                    commit(&mut t).map_err(err)?;
                    return event(rt, &target, "success", object());
                }
                if version < old {
                    set(&target, "error", string("VersionError"));
                    return event(rt, &target, "error", object());
                }
                data.version = version;
                let s = Rc::new(RefCell::new(Transaction {
                    data,
                    path: path.clone(),
                    active: version > old,
                    writable: version > old,
                    aborted: false,
                    pending: 0,
                }));
                let db = database(path.clone(), name.clone(), s.clone());
                set(&target, "result", db);
                if version > old {
                    let upgrade = object();
                    set(&upgrade, "oldVersion", V::Number(old as f64));
                    set(&upgrade, "newVersion", V::Number(version as f64));
                    event(rt, &target, "upgradeneeded", upgrade)?;
                    if let Err(e) = commit(&mut s.borrow_mut()) {
                        set(&target, "error", string(e));
                        return event(rt, &target, "error", object());
                    }
                }
                set(&target, "readyState", string("done"));
                event(rt, &target, "success", object())
            });
            Ok(req)
        });
    }
    o
}
