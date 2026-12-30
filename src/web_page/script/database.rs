//! Origin-separated IndexedDB implementation with full W3C key ordering,
//! `IDBKeyRange`, compound and nested key paths, unique and multiEntry indexes,
//! forward/reverse cursors, structured-clone persistence, and atomic commits.
use super::*;
use crate::web_page::R;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::cmp::Ordering;
use std::path::PathBuf;
use std::sync::Mutex;

static WRITER: Mutex<()> = Mutex::new(());

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(tag = "t", content = "v")]
enum IdbKey {
    Number(f64),
    Date(f64),
    String(String),
    Binary(String), // base64-encoded bytes
    Array(Vec<IdbKey>),
}

impl IdbKey {
    fn rank(&self) -> u8 {
        match self {
            Self::Number(_) => 0,
            Self::Date(_) => 1,
            Self::String(_) => 2,
            Self::Binary(_) => 3,
            Self::Array(_) => 4,
        }
    }

    fn cmp_spec(&self, other: &Self) -> Ordering {
        let ord = self.rank().cmp(&other.rank());
        if ord != Ordering::Equal {
            return ord;
        }
        match (self, other) {
            (Self::Number(a), Self::Number(b)) | (Self::Date(a), Self::Date(b)) => {
                let a = if *a == 0.0 { 0.0 } else { *a };
                let b = if *b == 0.0 { 0.0 } else { *b };
                a.total_cmp(&b)
            }
            (Self::String(a), Self::String(b)) => a.encode_utf16().cmp(b.encode_utf16()),
            (Self::Binary(a), Self::Binary(b)) => {
                let ba = base64::engine::general_purpose::STANDARD
                    .decode(a)
                    .unwrap_or_default();
                let bb = base64::engine::general_purpose::STANDARD
                    .decode(b)
                    .unwrap_or_default();
                ba.cmp(&bb)
            }
            (Self::Array(a), Self::Array(b)) => {
                for (x, y) in a.iter().zip(b.iter()) {
                    let c = x.cmp_spec(y);
                    if c != Ordering::Equal {
                        return c;
                    }
                }
                a.len().cmp(&b.len())
            }
            _ => Ordering::Equal,
        }
    }

    fn to_js(&self) -> V {
        match self {
            Self::Number(n) => V::Number(*n),
            Self::Date(ms) => {
                let o = Rc::new(RefCell::new(JsObject {
                    props: BTreeMap::new(),
                    proto: None,
                    tag: Some("Date".into()),
                }));
                o.borrow_mut().set("__ms".into(), V::Number(*ms));
                V::Object(o)
            }
            Self::String(s) => V::String(s.clone()),
            Self::Binary(b64) => {
                let bytes = base64::engine::general_purpose::STANDARD
                    .decode(b64)
                    .unwrap_or_default();
                V::ArrayBuffer(Rc::new(RefCell::new(bytes)))
            }
            Self::Array(items) => array(items.iter().map(Self::to_js).collect()),
        }
    }

    fn from_js(v: &V, depth: usize) -> R<Self> {
        if depth >= 64 {
            return Err("DataError: Key nesting limit exceeded".into());
        }
        match v {
            V::Number(n) if !n.is_nan() => Ok(Self::Number(if *n == 0.0 { 0.0 } else { *n })),
            V::String(s) => Ok(Self::String(s.clone())),
            V::ArrayBuffer(buf) => Ok(Self::Binary(
                base64::engine::general_purpose::STANDARD.encode(&*buf.borrow()),
            )),
            V::TypedArray {
                kind,
                buffer,
                byte_offset,
                length,
            } => {
                let bytes = buffer.borrow();
                let end = byte_offset.saturating_add(length.saturating_mul(kind.byte_size()));
                let slice = bytes.get(*byte_offset..end).unwrap_or(&[]);
                Ok(Self::Binary(
                    base64::engine::general_purpose::STANDARD.encode(slice),
                ))
            }
            V::Object(o) if o.borrow().tag.as_deref() == Some("Date") => {
                let ms = o.borrow().get("__ms").map(|x| to_number(&x)).unwrap_or(f64::NAN);
                if ms.is_nan() {
                    return Err("DataError: Invalid Date key".into());
                }
                Ok(Self::Date(if ms == 0.0 { 0.0 } else { ms }))
            }
            V::Array(a) => {
                let items = a
                    .borrow()
                    .iter()
                    .map(|item| Self::from_js(item, depth + 1))
                    .collect::<R<Vec<_>>>()?;
                Ok(Self::Array(items))
            }
            _ => Err("DataError: Invalid IndexedDB key".into()),
        }
    }
}

impl Eq for IdbKey {}
impl PartialOrd for IdbKey {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}
impl Ord for IdbKey {
    fn cmp(&self, other: &Self) -> Ordering {
        self.cmp_spec(other)
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(tag = "k", content = "v")]
enum StoredValue {
    Undefined,
    Null,
    Bool(bool),
    Number(f64),
    SpecialNumber(String),
    String(String),
    Date(f64),
    Regex(String, String),
    ArrayBuffer(String),
    TypedArray {
        kind: String,
        data: String,
    },
    Array(Vec<StoredValue>),
    Object(BTreeMap<String, StoredValue>),
    Map(Vec<(StoredValue, StoredValue)>),
    Set(Vec<StoredValue>),
}

impl StoredValue {
    fn from_js(rt: &mut Runtime, value: &V, ancestors: &mut Vec<usize>) -> EvalResult<Self> {
        rt.tick_budget()?;
        if ancestors.len() >= MAX_CALL_DEPTH {
            return Err(err("DataCloneError: Record exceeds the interpreter stack"));
        }
        match value {
            V::Undefined => return Ok(Self::Undefined),
            V::Null => return Ok(Self::Null),
            V::Bool(b) => return Ok(Self::Bool(*b)),
            V::Number(n) => {
                return Ok(if n.is_finite() {
                    Self::Number(*n)
                } else if n.is_nan() {
                    Self::SpecialNumber("NaN".into())
                } else if n.is_sign_positive() {
                    Self::SpecialNumber("Infinity".into())
                } else {
                    Self::SpecialNumber("-Infinity".into())
                });
            }
            V::String(s) => return Ok(Self::String(s.clone())),
            V::Regex(p, f) => return Ok(Self::Regex(p.clone(), f.clone())),
            V::ArrayBuffer(buf) => {
                return Ok(Self::ArrayBuffer(
                    base64::engine::general_purpose::STANDARD.encode(&*buf.borrow()),
                ));
            }
            V::TypedArray {
                kind,
                buffer,
                byte_offset,
                length,
            } => {
                let bytes = buffer.borrow();
                let end = byte_offset.saturating_add(length.saturating_mul(kind.byte_size()));
                let slice = bytes.get(*byte_offset..end).unwrap_or(&[]);
                return Ok(Self::TypedArray {
                    kind: kind.name().into(),
                    data: base64::engine::general_purpose::STANDARD.encode(slice),
                });
            }
            V::Object(o) if o.borrow().tag.as_deref() == Some("Date") => {
                let ms = o.borrow().get("__ms").map(|x| to_number(&x)).unwrap_or(f64::NAN);
                return Ok(Self::Date(ms));
            }
            V::Array(_) | V::Object(_) | V::Map(_) | V::Set(_) => {}
            _ => return Err(err("DataCloneError: Value cannot be stored as a database record")),
        }

        let address = match value {
            V::Array(a) => Rc::as_ptr(a) as usize,
            V::Object(o) => Rc::as_ptr(o) as usize,
            V::Map(m) => Rc::as_ptr(m) as usize,
            V::Set(s) => Rc::as_ptr(s) as usize,
            _ => unreachable!(),
        };
        if ancestors.contains(&address) {
            return Err(err("DataCloneError: Circular database record"));
        }
        ancestors.push(address);
        let out = match value {
            V::Array(a) => {
                let a = a.borrow();
                rt.check_iterable_allocation(a.len(), "Database record")?;
                Self::Array(
                    a.iter()
                        .map(|v| Self::from_js(rt, v, ancestors))
                        .collect::<EvalResult<Vec<_>>>()?,
                )
            }
            V::Object(o) => {
                let mut map = BTreeMap::new();
                for (k, v) in &o.borrow().props {
                    map.insert(k.clone(), Self::from_js(rt, v, ancestors)?);
                }
                Self::Object(map)
            }
            V::Map(m) => {
                let m = m.borrow();
                rt.check_iterable_allocation(m.len(), "Database record")?;
                let mut pairs = Vec::with_capacity(m.len());
                for (k, v) in m.iter() {
                    pairs.push((
                        Self::from_js(rt, k, ancestors)?,
                        Self::from_js(rt, v, ancestors)?,
                    ));
                }
                Self::Map(pairs)
            }
            V::Set(s) => {
                let s = s.borrow();
                rt.check_iterable_allocation(s.len(), "Database record")?;
                let mut items = Vec::with_capacity(s.len());
                for v in s.iter() {
                    items.push(Self::from_js(rt, v, ancestors)?);
                }
                Self::Set(items)
            }
            _ => unreachable!(),
        };
        ancestors.pop();
        Ok(out)
    }

    fn to_js(&self) -> V {
        match self {
            Self::Undefined => V::Undefined,
            Self::Null => V::Null,
            Self::Bool(b) => V::Bool(*b),
            Self::Number(n) => V::Number(*n),
            Self::SpecialNumber(s) => V::Number(match s.as_str() {
                "Infinity" => f64::INFINITY,
                "-Infinity" => f64::NEG_INFINITY,
                _ => f64::NAN,
            }),
            Self::String(s) => V::String(s.clone()),
            Self::Date(ms) => {
                let o = Rc::new(RefCell::new(JsObject {
                    props: BTreeMap::new(),
                    proto: None,
                    tag: Some("Date".into()),
                }));
                o.borrow_mut().set("__ms".into(), V::Number(*ms));
                V::Object(o)
            }
            Self::Regex(p, f) => V::Regex(p.clone(), f.clone()),
            Self::ArrayBuffer(b64) => {
                let bytes = base64::engine::general_purpose::STANDARD
                    .decode(b64)
                    .unwrap_or_default();
                V::ArrayBuffer(Rc::new(RefCell::new(bytes)))
            }
            Self::TypedArray { kind, data } => {
                let bytes = base64::engine::general_purpose::STANDARD
                    .decode(data)
                    .unwrap_or_default();
                let ta_kind = match kind.as_str() {
                    "Int8Array" => TypedArrayKind::Int8,
                    "Uint8ClampedArray" => TypedArrayKind::Uint8Clamped,
                    "Int16Array" => TypedArrayKind::Int16,
                    "Uint16Array" => TypedArrayKind::Uint16,
                    "Int32Array" => TypedArrayKind::Int32,
                    "Uint32Array" => TypedArrayKind::Uint32,
                    "Float32Array" => TypedArrayKind::Float32,
                    "Float64Array" => TypedArrayKind::Float64,
                    _ => TypedArrayKind::Uint8,
                };
                let length = bytes.len() / ta_kind.byte_size();
                V::TypedArray {
                    kind: ta_kind,
                    buffer: Rc::new(RefCell::new(bytes)),
                    byte_offset: 0,
                    length,
                }
            }
            Self::Array(items) => array(items.iter().map(Self::to_js).collect()),
            Self::Object(map) => {
                let o = object();
                for (k, v) in map {
                    set(&o, k, v.to_js());
                }
                o
            }
            Self::Map(pairs) => V::Map(Rc::new(RefCell::new(
                pairs.iter().map(|(k, v)| (k.to_js(), v.to_js())).collect(),
            ))),
            Self::Set(items) => V::Set(Rc::new(RefCell::new(
                items.iter().map(Self::to_js).collect(),
            ))),
        }
    }

    fn from_legacy_json(v: &JsonValue) -> Self {
        match v {
            JsonValue::Null => Self::Null,
            JsonValue::Bool(b) => Self::Bool(*b),
            JsonValue::Number(n) => Self::Number(n.as_f64().unwrap_or(0.0)),
            JsonValue::String(s) => Self::String(s.clone()),
            JsonValue::Array(items) => {
                Self::Array(items.iter().map(Self::from_legacy_json).collect())
            }
            JsonValue::Object(map) => Self::Object(
                map.iter()
                    .map(|(k, v)| (k.clone(), Self::from_legacy_json(v)))
                    .collect(),
            ),
        }
    }

    fn get_path(&self, path: &str) -> Option<&Self> {
        let mut cur = self;
        for part in path.split('.') {
            match cur {
                Self::Object(map) => cur = map.get(part)?,
                _ => return None,
            }
        }
        Some(cur)
    }

    fn set_path(&mut self, path: &str, value: StoredValue) -> R<()> {
        let parts: Vec<&str> = path.split('.').collect();
        let mut cur = self;
        for part in &parts[..parts.len() - 1] {
            match cur {
                Self::Object(map) => {
                    cur = map
                        .entry((*part).to_string())
                        .or_insert_with(|| Self::Object(BTreeMap::new()));
                }
                _ => return Err("DataError: Key path requires an object".into()),
            }
        }
        match cur {
            Self::Object(map) => {
                map.insert(parts[parts.len() - 1].to_string(), value);
                Ok(())
            }
            _ => Err("DataError: Key path requires an object".into()),
        }
    }

    fn to_idb_key(&self) -> Option<IdbKey> {
        match self {
            Self::Number(n) if !n.is_nan() => Some(IdbKey::Number(if *n == 0.0 { 0.0 } else { *n })),
            Self::Date(ms) if !ms.is_nan() => Some(IdbKey::Date(if *ms == 0.0 { 0.0 } else { *ms })),
            Self::String(s) => Some(IdbKey::String(s.clone())),
            Self::ArrayBuffer(b64) => Some(IdbKey::Binary(b64.clone())),
            Self::TypedArray { data, .. } => Some(IdbKey::Binary(data.clone())),
            Self::Array(items) => {
                let mut out = Vec::with_capacity(items.len());
                for item in items {
                    out.push(item.to_idb_key()?);
                }
                Some(IdbKey::Array(out))
            }
            _ => None,
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(untagged)]
enum KeyPath {
    Single(String),
    Compound(Vec<String>),
}

impl KeyPath {
    fn from_js(rt: &Runtime, v: &V) -> R<Option<Self>> {
        match v {
            V::Undefined | V::Null => Ok(None),
            V::String(s) => Ok(Some(Self::Single(s.clone()))),
            V::Array(a) => {
                let parts: Vec<String> = a.borrow().iter().map(|x| rt.to_string_val(x)).collect();
                if parts.is_empty() {
                    return Err("SyntaxError: Empty compound keyPath".into());
                }
                Ok(Some(Self::Compound(parts)))
            }
            _ => Err("SyntaxError: Invalid keyPath".into()),
        }
    }

    fn to_js(&self) -> V {
        match self {
            Self::Single(s) => string(s),
            Self::Compound(parts) => array(parts.iter().map(string).collect()),
        }
    }

    fn extract_value<'a>(&self, value: &'a StoredValue) -> Option<IdbKey> {
        match self {
            Self::Single(path) => value.get_path(path)?.to_idb_key(),
            Self::Compound(paths) => {
                let mut out = Vec::with_capacity(paths.len());
                for p in paths {
                    out.push(value.get_path(p)?.to_idb_key()?);
                }
                Some(IdbKey::Array(out))
            }
        }
    }

    fn extract_index_keys(&self, value: &StoredValue, multi_entry: bool) -> Vec<IdbKey> {
        match self {
            Self::Single(path) => {
                let Some(val) = value.get_path(path) else {
                    return Vec::new();
                };
                if multi_entry {
                    if let StoredValue::Array(items) = val {
                        let mut keys = Vec::new();
                        for item in items {
                            if let Some(k) = item.to_idb_key() {
                                if !keys.contains(&k) {
                                    keys.push(k);
                                }
                            }
                        }
                        return keys;
                    }
                }
                val.to_idb_key().into_iter().collect()
            }
            Self::Compound(_) => self.extract_value(value).into_iter().collect(),
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
struct IndexDef {
    key_path: KeyPath,
    unique: bool,
    multi_entry: bool,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
struct RecordPair {
    key: IdbKey,
    value: StoredValue,
}

#[derive(Default, Clone, Serialize, Deserialize)]
struct Store {
    #[serde(default)]
    key_path: Option<KeyPath>,
    #[serde(default)]
    auto: bool,
    #[serde(default)]
    next: u64,
    #[serde(default)]
    entries: Vec<RecordPair>,
    #[serde(default)]
    indexes: BTreeMap<String, IndexDef>,
    // Legacy flat JSON records loaded seamlessly for backwards compatibility.
    #[serde(default, skip_serializing)]
    records: BTreeMap<String, JsonValue>,
}

impl Store {
    fn migrate_legacy(&mut self) {
        if self.records.is_empty() {
            return;
        }
        let legacy = std::mem::take(&mut self.records);
        for (k_json, val) in legacy {
            let key = match serde_json::from_str::<JsonValue>(&k_json) {
                Ok(JsonValue::Number(n)) => IdbKey::Number(n.as_f64().unwrap_or(0.0)),
                Ok(JsonValue::String(s)) => IdbKey::String(s),
                _ => IdbKey::String(k_json),
            };
            self.put_entry(key, StoredValue::from_legacy_json(&val));
        }
    }

    fn find_idx(&self, key: &IdbKey) -> Result<usize, usize> {
        self.entries.binary_search_by(|e| e.key.cmp(key))
    }

    fn get_entry(&self, key: &IdbKey) -> Option<&StoredValue> {
        self.find_idx(key).ok().map(|i| &self.entries[i].value)
    }

    fn put_entry(&mut self, key: IdbKey, value: StoredValue) {
        match self.find_idx(&key) {
            Ok(i) => self.entries[i].value = value,
            Err(i) => self.entries.insert(i, RecordPair { key, value }),
        }
    }

    fn remove_entry(&mut self, key: &IdbKey) -> bool {
        match self.find_idx(key) {
            Ok(i) => {
                self.entries.remove(i);
                true
            }
            Err(_) => false,
        }
    }

    fn check_unique_constraints(
        &self,
        primary_key: &IdbKey,
        value: &StoredValue,
    ) -> R<()> {
        for (idx_name, def) in &self.indexes {
            if !def.unique {
                continue;
            }
            let new_keys = def.key_path.extract_index_keys(value, def.multi_entry);
            if new_keys.is_empty() {
                continue;
            }
            for existing in &self.entries {
                if &existing.key == primary_key {
                    continue;
                }
                let existing_keys = def
                    .key_path
                    .extract_index_keys(&existing.value, def.multi_entry);
                for nk in &new_keys {
                    if existing_keys.contains(nk) {
                        return Err(format!(
                            "ConstraintError: Unique index '{idx_name}' violation"
                        ));
                    }
                }
            }
        }
        Ok(())
    }

    fn validate_new_index(&self, name: &str, def: &IndexDef) -> R<()> {
        if !def.unique {
            return Ok(());
        }
        let mut seen: Vec<IdbKey> = Vec::new();
        for existing in &self.entries {
            let keys = def
                .key_path
                .extract_index_keys(&existing.value, def.multi_entry);
            for k in keys {
                if seen.contains(&k) {
                    return Err(format!(
                        "ConstraintError: Existing records violate unique index '{name}'"
                    ));
                }
                seen.push(k);
            }
        }
        Ok(())
    }

    fn index_entries(&self, def: &IndexDef) -> Vec<(IdbKey, IdbKey, StoredValue)> {
        let mut out = Vec::new();
        for rec in &self.entries {
            let keys = def.key_path.extract_index_keys(&rec.value, def.multi_entry);
            for ik in keys {
                out.push((ik, rec.key.clone(), rec.value.clone()));
            }
        }
        out.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
        out
    }
}

#[derive(Default, Serialize, Deserialize, Clone)]
struct Data {
    version: u64,
    revision: u64,
    stores: BTreeMap<String, Store>,
}

#[derive(Default, Serialize, Deserialize, Clone)]
struct OriginIndex {
    databases: BTreeMap<String, u64>,
}

struct Transaction {
    path: PathBuf,
    origin_index_path: PathBuf,
    db_name: String,
    data: Data,
    writable: bool,
    versionchange: bool,
    active: bool,
    aborted: bool,
    committed: bool,
    pending: usize,
}
type Session = Rc<RefCell<Transaction>>;

#[derive(Clone, Debug)]
struct KeyRange {
    lower: Option<IdbKey>,
    upper: Option<IdbKey>,
    lower_open: bool,
    upper_open: bool,
}

impl KeyRange {
    fn all() -> Self {
        Self {
            lower: None,
            upper: None,
            lower_open: false,
            upper_open: false,
        }
    }

    fn only(k: IdbKey) -> Self {
        Self {
            lower: Some(k.clone()),
            upper: Some(k),
            lower_open: false,
            upper_open: false,
        }
    }

    fn includes(&self, key: &IdbKey) -> bool {
        if let Some(low) = &self.lower {
            match key.cmp(low) {
                Ordering::Less => return false,
                Ordering::Equal if self.lower_open => return false,
                _ => {}
            }
        }
        if let Some(high) = &self.upper {
            match key.cmp(high) {
                Ordering::Greater => return false,
                Ordering::Equal if self.upper_open => return false,
                _ => {}
            }
        }
        true
    }

    fn to_js(&self) -> V {
        let o = Rc::new(RefCell::new(JsObject {
            props: BTreeMap::new(),
            proto: None,
            tag: Some("IDBKeyRange".into()),
        }));
        {
            let mut b = o.borrow_mut();
            b.set(
                "lower".into(),
                self.lower.as_ref().map_or(V::Undefined, IdbKey::to_js),
            );
            b.set(
                "upper".into(),
                self.upper.as_ref().map_or(V::Undefined, IdbKey::to_js),
            );
            b.set("lowerOpen".into(), V::Bool(self.lower_open));
            b.set("upperOpen".into(), V::Bool(self.upper_open));
        }
        let val = V::Object(o);
        let range = self.clone();
        method(&val, "includes", move |_, _, a| {
            let key = IdbKey::from_js(&arg(a, 0), 0).map_err(err)?;
            Ok(V::Bool(range.includes(&key)))
        });
        val
    }

    fn from_query(v: &V) -> R<Self> {
        match v {
            V::Undefined | V::Null => Ok(Self::all()),
            V::Object(o) if o.borrow().tag.as_deref() == Some("IDBKeyRange") => {
                let b = o.borrow();
                let lower = match b.get("lower").unwrap_or(V::Undefined) {
                    V::Undefined => None,
                    other => Some(IdbKey::from_js(&other, 0)?),
                };
                let upper = match b.get("upper").unwrap_or(V::Undefined) {
                    V::Undefined => None,
                    other => Some(IdbKey::from_js(&other, 0)?),
                };
                let lower_open = b.get("lowerOpen").is_some_and(|x| is_truthy(&x));
                let upper_open = b.get("upperOpen").is_some_and(|x| is_truthy(&x));
                Ok(Self {
                    lower,
                    upper,
                    lower_open,
                    upper_open,
                })
            }
            other => Ok(Self::only(IdbKey::from_js(other, 0)?)),
        }
    }
}

pub(super) fn origin_key(rt: &Runtime) -> R<String> {
    let base = &rt.base_url;
    if crate::web_page::network::remote(base) {
        Ok(crate::stream_ingest::ParsedUrl::parse(base)?
            .origin()
            .to_ascii_lowercase())
    } else {
        let local = crate::web_page::parse_local_path(base)?
            .ok_or("Opaque document has no storage origin")?;
        let p = std::fs::canonicalize(local).map_err(|e| e.to_string())?;
        Ok(p.parent()
            .ok_or("No document directory")?
            .to_string_lossy()
            .into_owned())
    }
}

pub(super) fn storage_root() -> PathBuf {
    crate::overrides::data_home().join("web-storage")
}

fn paths(rt: &Runtime, name: &str) -> R<(PathBuf, PathBuf)> {
    let origin = origin_key(rt)?;
    let root = storage_root();
    let db_key = Sha256::digest(format!("{origin}\0{name}").as_bytes());
    let origin_hash = Sha256::digest(origin.as_bytes());
    Ok((
        root.join(format!("{db_key:x}.json")),
        root.join(format!("origin-{origin_hash:x}.index.json")),
    ))
}

fn read(path: &PathBuf) -> R<Data> {
    match std::fs::read(path) {
        Ok(bytes) => {
            let mut data: Data = serde_json::from_slice(&bytes).map_err(|e| e.to_string())?;
            for store in data.stores.values_mut() {
                store.migrate_legacy();
            }
            Ok(data)
        }
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(Data::default()),
        Err(e) => Err(e.to_string()),
    }
}

fn read_origin_index(path: &PathBuf) -> R<OriginIndex> {
    match std::fs::read(path) {
        Ok(bytes) => serde_json::from_slice(&bytes).map_err(|e| e.to_string()),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(OriginIndex::default()),
        Err(e) => Err(e.to_string()),
    }
}

fn update_origin_index(path: &PathBuf, db_name: &str, version: Option<u64>) -> R<()> {
    let mut index = read_origin_index(path)?;
    match version {
        Some(v) if v > 0 => {
            index.databases.insert(db_name.to_string(), v);
        }
        _ => {
            index.databases.remove(db_name);
        }
    }
    let text = serde_json::to_string(&index).map_err(|e| e.to_string())?;
    crate::render_queue::write_atomic(path, &text)
}

fn commit(t: &mut Transaction) -> R<()> {
    if t.committed {
        return Ok(());
    }
    t.active = false;
    if t.aborted {
        return Err("Transaction aborted".into());
    }
    t.committed = true;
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
    crate::render_queue::write_atomic(&t.path, &text)?;
    let ver = (t.data.version > 0).then_some(t.data.version);
    update_origin_index(&t.origin_index_path, &t.db_name, ver)
}

fn finish(rt: &mut Runtime, tx: V, s: Session) {
    defer(rt, move |rt| {
        if s.borrow().committed {
            return Ok(V::Undefined);
        }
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

fn make_request() -> V {
    let req = object();
    set(&req, "readyState", string("pending"));
    set(&req, "result", V::Undefined);
    set(&req, "error", V::Null);
    attach_event_target(&req);
    req
}

fn request(rt: &mut Runtime, session: &Session, tx: Option<V>, result: R<V>) -> V {
    let req = make_request();
    if let Some(t) = &tx {
        set(&req, "transaction", t.clone());
    }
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
                set(&target, "error", string(e));
                let ev = make_cancelable_event();
                event(rt, &target, "error", ev.clone())?;
                if let Some(tx_obj) = &tx {
                    if !is_truthy(&get(&ev, "defaultPrevented")) {
                        event(rt, tx_obj, "error", ev.clone())?;
                    }
                }
                if !is_truthy(&get(&ev, "defaultPrevented")) {
                    s.borrow_mut().aborted = true;
                }
                Ok(V::Undefined)
            }
        }
    });
    req
}

fn make_cancelable_event() -> V {
    let ev = object();
    set(&ev, "cancelable", V::Bool(true));
    set(&ev, "defaultPrevented", V::Bool(false));
    method(&ev, "preventDefault", |_, this, _| {
        set(this, "defaultPrevented", V::Bool(true));
        Ok(V::Undefined)
    });
    ev
}

fn dom_string_list(items: Vec<String>) -> V {
    let list = object();
    let entries = Rc::new(RefCell::new(items));
    sync_string_list(&list, &entries.borrow());
    let e = entries.clone();
    method(&list, "contains", move |rt, _, a| {
        let name = rt.to_string_val(&arg(a, 0));
        Ok(V::Bool(e.borrow().contains(&name)))
    });
    let e = entries.clone();
    method(&list, "item", move |_, _, a| {
        let idx = number(a, 0);
        if !idx.is_finite() || idx < 0.0 {
            return Ok(V::Null);
        }
        Ok(e.borrow()
            .get(idx as usize)
            .map(string)
            .unwrap_or(V::Null))
    });
    let e = entries.clone();
    method(&list, "includes", move |rt, _, a| {
        let name = rt.to_string_val(&arg(a, 0));
        Ok(V::Bool(e.borrow().contains(&name)))
    });
    list
}

fn sync_string_list(list: &V, items: &[String]) {
    if let V::Object(o) = list {
        let mut b = o.borrow_mut();
        let old_len = b
            .get("length")
            .map(|v| to_number(&v) as usize)
            .unwrap_or(0);
        for i in 0..old_len {
            b.props.remove(&i.to_string());
        }
        for (i, item) in items.iter().enumerate() {
            b.set(i.to_string(), string(item));
        }
        b.set("length".into(), V::Number(items.len() as f64));
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum CursorDirection {
    Next,
    NextUnique,
    Prev,
    PrevUnique,
}

impl CursorDirection {
    fn from_js(v: &V) -> R<Self> {
        match v {
            V::Undefined | V::Null => Ok(Self::Next),
            V::String(s) => match s.as_str() {
                "next" => Ok(Self::Next),
                "nextunique" => Ok(Self::NextUnique),
                "prev" => Ok(Self::Prev),
                "prevunique" => Ok(Self::PrevUnique),
                _ => Err(format!("TypeError: Invalid cursor direction '{s}'")),
            },
            _ => Err("TypeError: Invalid cursor direction".into()),
        }
    }

    fn as_str(self) -> &'static str {
        match self {
            Self::Next => "next",
            Self::NextUnique => "nextunique",
            Self::Prev => "prev",
            Self::PrevUnique => "prevunique",
        }
    }

    fn is_reverse(self) -> bool {
        matches!(self, Self::Prev | Self::PrevUnique)
    }

    fn is_unique(self) -> bool {
        matches!(self, Self::NextUnique | Self::PrevUnique)
    }
}

#[derive(Clone)]
struct CursorRow {
    key: IdbKey,
    primary_key: IdbKey,
    value: StoredValue,
}

struct CursorState {
    rows: Vec<CursorRow>,
    position: usize,
    got_value: bool,
}

fn collect_store_rows(
    store: &Store,
    range: &KeyRange,
    direction: CursorDirection,
) -> Vec<CursorRow> {
    let mut rows: Vec<CursorRow> = store
        .entries
        .iter()
        .filter(|e| range.includes(&e.key))
        .map(|e| CursorRow {
            key: e.key.clone(),
            primary_key: e.key.clone(),
            value: e.value.clone(),
        })
        .collect();
    if direction.is_reverse() {
        rows.reverse();
    }
    rows
}

fn collect_index_rows(
    store: &Store,
    def: &IndexDef,
    range: &KeyRange,
    direction: CursorDirection,
) -> Vec<CursorRow> {
    let mut rows: Vec<CursorRow> = store
        .index_entries(def)
        .into_iter()
        .filter(|(ik, _, _)| range.includes(ik))
        .map(|(key, primary_key, value)| CursorRow {
            key,
            primary_key,
            value,
        })
        .collect();
    if direction.is_reverse() {
        rows.reverse();
    }
    if direction.is_unique() {
        let mut deduped: Vec<CursorRow> = Vec::new();
        for row in rows {
            if deduped.last().is_none_or(|prev| prev.key != row.key) {
                deduped.push(row);
            }
        }
        rows = deduped;
    }
    rows
}

#[allow(clippy::too_many_arguments)]
fn open_cursor_request(
    rt: &mut Runtime,
    session: &Session,
    tx: Option<V>,
    store_name: String,
    source_obj: V,
    rows: Vec<CursorRow>,
    direction: CursorDirection,
    key_only: bool,
) -> V {
    let req = make_request();
    if let Some(t) = &tx {
        set(&req, "transaction", t.clone());
    }
    set(&req, "source", source_obj.clone());

    let state = Rc::new(RefCell::new(CursorState {
        rows,
        position: 0,
        got_value: false,
    }));

    fn emit_cursor(
        rt: &mut Runtime,
        req: V,
        session: Session,
        tx: Option<V>,
        store_name: String,
        source_obj: V,
        state: Rc<RefCell<CursorState>>,
        direction: CursorDirection,
        key_only: bool,
    ) {
        session.borrow_mut().pending += 1;
        defer(rt, move |rt| {
            session.borrow_mut().pending -= 1;
            let row_opt = {
                let mut st = state.borrow_mut();
                if st.position < st.rows.len() {
                    st.got_value = true;
                    Some(st.rows[st.position].clone())
                } else {
                    st.got_value = false;
                    None
                }
            };
            set(&req, "readyState", string("done"));
            let Some(row) = row_opt else {
                set(&req, "result", V::Null);
                return event(rt, &req, "success", object());
            };

            let cursor = object();
            set(&cursor, "source", source_obj.clone());
            set(&cursor, "direction", string(direction.as_str()));
            set(&cursor, "key", row.key.to_js());
            set(&cursor, "primaryKey", row.primary_key.to_js());
            set(&cursor, "request", req.clone());
            if !key_only {
                set(&cursor, "value", row.value.to_js());
            }

            {
                let req_c = req.clone();
                let s_c = session.clone();
                let tx_c = tx.clone();
                let sn_c = store_name.clone();
                let src_c = source_obj.clone();
                let st_c = state.clone();
                let cur_key = row.key.clone();
                method(&cursor, "continue", move |rt, _, a| {
                    let target_key = match arg(a, 0) {
                        V::Undefined => None,
                        other => Some(IdbKey::from_js(&other, 0).map_err(err)?),
                    };
                    {
                        let mut st = st_c.borrow_mut();
                        if !st.got_value {
                            return Err(err("InvalidStateError: Cursor has already continued"));
                        }
                        st.got_value = false;
                        if let Some(tk) = target_key {
                            let valid = if direction.is_reverse() {
                                tk < cur_key
                            } else {
                                tk > cur_key
                            };
                            if !valid {
                                return Err(err("DataError: Cursor continue key out of order"));
                            }
                            let mut pos = st.position + 1;
                            while pos < st.rows.len() {
                                let matches = if direction.is_reverse() {
                                    st.rows[pos].key <= tk
                                } else {
                                    st.rows[pos].key >= tk
                                };
                                if matches {
                                    break;
                                }
                                pos += 1;
                            }
                            st.position = pos;
                        } else {
                            st.position += 1;
                        }
                    }
                    set(&req_c, "readyState", string("pending"));
                    emit_cursor(
                        rt,
                        req_c.clone(),
                        s_c.clone(),
                        tx_c.clone(),
                        sn_c.clone(),
                        src_c.clone(),
                        st_c.clone(),
                        direction,
                        key_only,
                    );
                    Ok(V::Undefined)
                });
            }

            {
                let req_c = req.clone();
                let s_c = session.clone();
                let tx_c = tx.clone();
                let sn_c = store_name.clone();
                let src_c = source_obj.clone();
                let st_c = state.clone();
                let cur_key = row.key.clone();
                let cur_pk = row.primary_key.clone();
                method(&cursor, "continuePrimaryKey", move |rt, _, a| {
                    let tk = IdbKey::from_js(&arg(a, 0), 0).map_err(err)?;
                    let tpk = IdbKey::from_js(&arg(a, 1), 0).map_err(err)?;
                    {
                        let mut st = st_c.borrow_mut();
                        if !st.got_value {
                            return Err(err("InvalidStateError: Cursor has already continued"));
                        }
                        st.got_value = false;
                        let valid = if direction.is_reverse() {
                            tk < cur_key || (tk == cur_key && tpk < cur_pk)
                        } else {
                            tk > cur_key || (tk == cur_key && tpk > cur_pk)
                        };
                        if !valid {
                            return Err(err("DataError: continuePrimaryKey target out of order"));
                        }
                        let mut pos = st.position + 1;
                        while pos < st.rows.len() {
                            let matches = if direction.is_reverse() {
                                st.rows[pos].key < tk
                                    || (st.rows[pos].key == tk && st.rows[pos].primary_key <= tpk)
                            } else {
                                st.rows[pos].key > tk
                                    || (st.rows[pos].key == tk && st.rows[pos].primary_key >= tpk)
                            };
                            if matches {
                                break;
                            }
                            pos += 1;
                        }
                        st.position = pos;
                    }
                    set(&req_c, "readyState", string("pending"));
                    emit_cursor(
                        rt,
                        req_c.clone(),
                        s_c.clone(),
                        tx_c.clone(),
                        sn_c.clone(),
                        src_c.clone(),
                        st_c.clone(),
                        direction,
                        key_only,
                    );
                    Ok(V::Undefined)
                });
            }

            {
                let req_c = req.clone();
                let s_c = session.clone();
                let tx_c = tx.clone();
                let sn_c = store_name.clone();
                let src_c = source_obj.clone();
                let st_c = state.clone();
                method(&cursor, "advance", move |rt, _, a| {
                    let count_f = number(a, 0);
                    if !count_f.is_finite() || count_f < 1.0 {
                        return Err(err("TypeError: Cursor advance count must be positive"));
                    }
                    let count = count_f.trunc() as usize;
                    {
                        let mut st = st_c.borrow_mut();
                        if !st.got_value {
                            return Err(err("InvalidStateError: Cursor has already continued"));
                        }
                        st.got_value = false;
                        st.position = st.position.saturating_add(count);
                    }
                    set(&req_c, "readyState", string("pending"));
                    emit_cursor(
                        rt,
                        req_c.clone(),
                        s_c.clone(),
                        tx_c.clone(),
                        sn_c.clone(),
                        src_c.clone(),
                        st_c.clone(),
                        direction,
                        key_only,
                    );
                    Ok(V::Undefined)
                });
            }

            {
                let s_c = session.clone();
                let tx_c = tx.clone();
                let sn_c = store_name.clone();
                let pk = row.primary_key.clone();
                method(&cursor, "update", move |rt, _, a| {
                    if key_only {
                        return Err(err("InvalidStateError: Cannot update via key cursor"));
                    }
                    let payload = StoredValue::from_js(rt, &arg(a, 0), &mut Vec::new())?;
                    let mut t = s_c.borrow_mut();
                    if !t.active || t.aborted {
                        return Err(err("TransactionInactiveError: Inactive transaction"));
                    }
                    if !t.writable {
                        return Err(err("ReadOnlyError: Read-only transaction"));
                    }
                    let db = t
                        .data
                        .stores
                        .get_mut(&sn_c)
                        .ok_or_else(|| err("NotFoundError: Unknown object store"))?;
                    let result = (|| -> R<V> {
                        if let Some(kp) = &db.key_path {
                            let extracted = kp
                                .extract_value(&payload)
                                .ok_or("DataError: Missing in-line key")?;
                            if extracted != pk {
                                return Err("DataError: Cursor update cannot change record key".into());
                            }
                        }
                        db.check_unique_constraints(&pk, &payload)?;
                        db.put_entry(pk.clone(), payload);
                        Ok(pk.to_js())
                    })();
                    drop(t);
                    Ok(request(rt, &s_c, tx_c.clone(), result))
                });
            }

            {
                let s_c = session.clone();
                let tx_c = tx.clone();
                let sn_c = store_name.clone();
                let pk = row.primary_key.clone();
                method(&cursor, "delete", move |rt, _, _| {
                    if key_only {
                        return Err(err("InvalidStateError: Cannot delete via key cursor"));
                    }
                    let mut t = s_c.borrow_mut();
                    if !t.active || t.aborted {
                        return Err(err("TransactionInactiveError: Inactive transaction"));
                    }
                    if !t.writable {
                        return Err(err("ReadOnlyError: Read-only transaction"));
                    }
                    let db = t
                        .data
                        .stores
                        .get_mut(&sn_c)
                        .ok_or_else(|| err("NotFoundError: Unknown object store"))?;
                    db.remove_entry(&pk);
                    drop(t);
                    Ok(request(rt, &s_c, tx_c.clone(), Ok(V::Undefined)))
                });
            }

            set(&req, "result", cursor);
            event(rt, &req, "success", object())
        });
    }

    emit_cursor(
        rt,
        req.clone(),
        session.clone(),
        tx,
        store_name,
        source_obj,
        state,
        direction,
        key_only,
    );
    req
}

fn index_object(
    store_name: String,
    index_name: String,
    store_obj: V,
    s: Session,
    tx: Option<V>,
) -> EvalResult<V> {
    let def = {
        let t = s.borrow();
        let st = t
            .data
            .stores
            .get(&store_name)
            .ok_or_else(|| err("NotFoundError: Unknown object store"))?;
        st.indexes
            .get(&index_name)
            .cloned()
            .ok_or_else(|| err("NotFoundError: Unknown index"))?
    };

    let o = object();
    set(&o, "name", string(&index_name));
    set(&o, "keyPath", def.key_path.to_js());
    set(&o, "unique", V::Bool(def.unique));
    set(&o, "multiEntry", V::Bool(def.multi_entry));
    set(&o, "objectStore", store_obj);

    for op in [
        "get",
        "getKey",
        "getAll",
        "getAllKeys",
        "count",
        "openCursor",
        "openKeyCursor",
    ] {
        let s = s.clone();
        let tx = tx.clone();
        let store_name = store_name.clone();
        let index_name = index_name.clone();
        method(&o, op, move |rt, this, a| {
            let t = s.borrow();
            if !t.active || t.aborted {
                return Err(err("TransactionInactiveError: Inactive transaction"));
            }
            let st = t
                .data
                .stores
                .get(&store_name)
                .ok_or_else(|| err("NotFoundError: Unknown object store"))?;
            let def = st
                .indexes
                .get(&index_name)
                .ok_or_else(|| err("NotFoundError: Unknown index"))?;

            if matches!(op, "openCursor" | "openKeyCursor") {
                let range = KeyRange::from_query(&arg(a, 0)).map_err(err)?;
                let dir = CursorDirection::from_js(&arg(a, 1)).map_err(err)?;
                let rows = collect_index_rows(st, def, &range, dir);
                drop(t);
                return Ok(open_cursor_request(
                    rt,
                    &s,
                    tx.clone(),
                    store_name.clone(),
                    this.clone(),
                    rows,
                    dir,
                    op == "openKeyCursor",
                ));
            }

            let range = KeyRange::from_query(&arg(a, 0)).map_err(err)?;
            let count_limit = match arg(a, 1) {
                V::Undefined => None,
                v => {
                    let n = to_number(&v);
                    if !n.is_finite() || n < 0.0 {
                        return Err(err("TypeError: Invalid count"));
                    }
                    Some(n.trunc() as usize)
                }
            };
            let matched: Vec<_> = st
                .index_entries(def)
                .into_iter()
                .filter(|(ik, _, _)| range.includes(ik))
                .collect();
            let result = Ok(match op {
                "get" => matched
                    .first()
                    .map(|(_, _, val)| val.to_js())
                    .unwrap_or(V::Undefined),
                "getKey" => matched
                    .first()
                    .map(|(_, pk, _)| pk.to_js())
                    .unwrap_or(V::Undefined),
                "count" => V::Number(matched.len() as f64),
                "getAll" => {
                    let limit = count_limit.unwrap_or(matched.len());
                    array(matched.into_iter().take(limit).map(|(_, _, v)| v.to_js()).collect())
                }
                "getAllKeys" => {
                    let limit = count_limit.unwrap_or(matched.len());
                    array(matched.into_iter().take(limit).map(|(_, pk, _)| pk.to_js()).collect())
                }
                _ => unreachable!(),
            });
            drop(t);
            Ok(request(rt, &s, tx.clone(), result))
        });
    }

    Ok(o)
}

fn store(name: String, s: Session, tx: Option<V>) -> V {
    let o = object();
    set(&o, "name", string(&name));
    if let Some(t) = &tx {
        set(&o, "transaction", t.clone());
    }
    let (kp_val, auto_val, idx_names) = {
        let t = s.borrow();
        t.data
            .stores
            .get(&name)
            .map(|st| {
                (
                    st.key_path.as_ref().map_or(V::Null, KeyPath::to_js),
                    st.auto,
                    st.indexes.keys().cloned().collect::<Vec<_>>(),
                )
            })
            .unwrap_or((V::Null, false, Vec::new()))
    };
    set(&o, "keyPath", kp_val);
    set(&o, "autoIncrement", V::Bool(auto_val));
    let index_names_list = dom_string_list(idx_names);
    set(&o, "indexNames", index_names_list.clone());

    {
        let s = s.clone();
        let tx = tx.clone();
        let store_name = name.clone();
        let names_list = index_names_list.clone();
        method(&o, "createIndex", move |rt, this, a| {
            let idx_name = rt.to_string_val(&arg(a, 0));
            let key_path = KeyPath::from_js(rt, &arg(a, 1))
                .map_err(err)?
                .ok_or_else(|| err("SyntaxError: Index requires a keyPath"))?;
            let opts = arg(a, 2);
            let unique = is_truthy(&get(&opts, "unique"));
            let multi_entry = is_truthy(&get(&opts, "multiEntry"));
            if multi_entry && matches!(key_path, KeyPath::Compound(_)) {
                return Err(err(
                    "InvalidAccessError: multiEntry index cannot use a compound keyPath",
                ));
            }
            let mut t = s.borrow_mut();
            if !t.active || !t.versionchange {
                return Err(err(
                    "InvalidStateError: createIndex is only allowed during versionchange",
                ));
            }
            let st = t
                .data
                .stores
                .get_mut(&store_name)
                .ok_or_else(|| err("NotFoundError: Unknown object store"))?;
            if st.indexes.contains_key(&idx_name) {
                return Err(err("ConstraintError: Index already exists"));
            }
            let def = IndexDef {
                key_path,
                unique,
                multi_entry,
            };
            st.validate_new_index(&idx_name, &def).map_err(err)?;
            st.indexes.insert(idx_name.clone(), def);
            let all_names: Vec<String> = st.indexes.keys().cloned().collect();
            drop(t);
            sync_string_list(&names_list, &all_names);
            index_object(store_name.clone(), idx_name, this.clone(), s.clone(), tx.clone())
        });
    }

    {
        let s = s.clone();
        let store_name = name.clone();
        let names_list = index_names_list.clone();
        method(&o, "deleteIndex", move |rt, _, a| {
            let idx_name = rt.to_string_val(&arg(a, 0));
            let mut t = s.borrow_mut();
            if !t.active || !t.versionchange {
                return Err(err(
                    "InvalidStateError: deleteIndex is only allowed during versionchange",
                ));
            }
            let st = t
                .data
                .stores
                .get_mut(&store_name)
                .ok_or_else(|| err("NotFoundError: Unknown object store"))?;
            if st.indexes.remove(&idx_name).is_none() {
                return Err(err("NotFoundError: Unknown index"));
            }
            let all_names: Vec<String> = st.indexes.keys().cloned().collect();
            drop(t);
            sync_string_list(&names_list, &all_names);
            Ok(V::Undefined)
        });
    }

    {
        let s = s.clone();
        let tx = tx.clone();
        let store_name = name.clone();
        method(&o, "index", move |rt, this, a| {
            let idx_name = rt.to_string_val(&arg(a, 0));
            index_object(store_name.clone(), idx_name, this.clone(), s.clone(), tx.clone())
        });
    }

    for op in [
        "get",
        "getKey",
        "put",
        "add",
        "delete",
        "clear",
        "count",
        "getAll",
        "getAllKeys",
        "openCursor",
        "openKeyCursor",
    ] {
        let s = s.clone();
        let tx = tx.clone();
        let name = name.clone();
        method(&o, op, move |rt, this, a| {
            let mut t = s.borrow_mut();
            if !t.active || t.aborted {
                return Err(err("TransactionInactiveError: Inactive transaction"));
            }
            if !t.writable && matches!(op, "put" | "add" | "delete" | "clear") {
                return Err(err("ReadOnlyError: Read-only transaction"));
            }
            let db = t
                .data
                .stores
                .get_mut(&name)
                .ok_or_else(|| err("NotFoundError: Unknown object store"))?;

            if matches!(op, "openCursor" | "openKeyCursor") {
                let range = KeyRange::from_query(&arg(a, 0)).map_err(err)?;
                let dir = CursorDirection::from_js(&arg(a, 1)).map_err(err)?;
                let rows = collect_store_rows(db, &range, dir);
                drop(t);
                return Ok(open_cursor_request(
                    rt,
                    &s,
                    tx.clone(),
                    name.clone(),
                    this.clone(),
                    rows,
                    dir,
                    op == "openKeyCursor",
                ));
            }

            let value = arg(a, 0);
            let mut payload = if matches!(op, "put" | "add") {
                StoredValue::from_js(rt, &value, &mut Vec::new())?
            } else {
                StoredValue::Null
            };

            let result = (|| -> R<V> {
                Ok(match op {
                    "get" => {
                        let range = KeyRange::from_query(&value)?;
                        db.entries
                            .iter()
                            .find(|e| range.includes(&e.key))
                            .map(|e| e.value.to_js())
                            .unwrap_or(V::Undefined)
                    }
                    "getKey" => {
                        let range = KeyRange::from_query(&value)?;
                        db.entries
                            .iter()
                            .find(|e| range.includes(&e.key))
                            .map(|e| e.key.to_js())
                            .unwrap_or(V::Undefined)
                    }
                    "count" => {
                        let range = if a.is_empty() {
                            KeyRange::all()
                        } else {
                            KeyRange::from_query(&value)?
                        };
                        let n = db.entries.iter().filter(|e| range.includes(&e.key)).count();
                        V::Number(n as f64)
                    }
                    "getAll" => {
                        let range = KeyRange::from_query(&value)?;
                        let limit = match arg(a, 1) {
                            V::Undefined => usize::MAX,
                            v => to_number(&v).max(0.0).trunc() as usize,
                        };
                        array(
                            db.entries
                                .iter()
                                .filter(|e| range.includes(&e.key))
                                .take(limit)
                                .map(|e| e.value.to_js())
                                .collect(),
                        )
                    }
                    "getAllKeys" => {
                        let range = KeyRange::from_query(&value)?;
                        let limit = match arg(a, 1) {
                            V::Undefined => usize::MAX,
                            v => to_number(&v).max(0.0).trunc() as usize,
                        };
                        array(
                            db.entries
                                .iter()
                                .filter(|e| range.includes(&e.key))
                                .take(limit)
                                .map(|e| e.key.to_js())
                                .collect(),
                        )
                    }
                    "clear" => {
                        db.entries.clear();
                        V::Undefined
                    }
                    "delete" => {
                        let range = KeyRange::from_query(&value)?;
                        db.entries.retain(|e| !range.includes(&e.key));
                        V::Undefined
                    }
                    _ => {
                        let explicit_key = arg(a, 1);
                        if db.key_path.is_some() && !matches!(explicit_key, V::Undefined) {
                            return Err(
                                "DataError: Explicit key not allowed when store uses keyPath".into(),
                            );
                        }
                        let mut id_key = match &db.key_path {
                            Some(kp) => kp.extract_value(&payload),
                            None => match explicit_key {
                                V::Undefined => None,
                                other => Some(IdbKey::from_js(&other, 0)?),
                            },
                        };
                        if id_key.is_none() {
                            if db.auto {
                                db.next =
                                    db.next.checked_add(1).ok_or("Key generator overflow")?;
                                let gen_num = db.next as f64;
                                if let Some(KeyPath::Single(path)) = &db.key_path {
                                    payload.set_path(path, StoredValue::Number(gen_num))?;
                                } else if db.key_path.is_some() {
                                    return Err(
                                        "DataError: autoIncrement cannot populate compound keyPath"
                                            .into(),
                                    );
                                }
                                id_key = Some(IdbKey::Number(gen_num));
                            } else {
                                return Err("DataError: Missing record key".into());
                            }
                        }
                        let id_key = id_key.unwrap();
                        if op == "add" && db.get_entry(&id_key).is_some() {
                            return Err("ConstraintError: Duplicate record key".into());
                        }
                        db.check_unique_constraints(&id_key, &payload)?;
                        if let IdbKey::Number(n) = &id_key {
                            if *n >= 1.0 && n.is_finite() {
                                db.next = db.next.max(n.floor() as u64);
                            }
                        }
                        let out_js = id_key.to_js();
                        db.put_entry(id_key, payload);
                        out_js
                    }
                })
            })();
            drop(t);
            Ok(request(rt, &s, tx.clone(), result))
        });
    }
    o
}

fn database(
    path: PathBuf,
    origin_index_path: PathBuf,
    name: String,
    session: Session,
    upgrade_tx: Option<V>,
) -> V {
    let db = object();
    attach_event_target(&db);
    set(&db, "name", string(&name));
    set(
        &db,
        "version",
        V::Number(session.borrow().data.version as f64),
    );
    let initial_names: Vec<String> = session.borrow().data.stores.keys().cloned().collect();
    let names = dom_string_list(initial_names);
    set(&db, "objectStoreNames", names.clone());

    {
        let session = session.clone();
        let names = names.clone();
        let upgrade_tx = upgrade_tx.clone();
        method(&db, "createObjectStore", move |rt, _, a| {
            let store_name = rt.to_string_val(&arg(a, 0));
            let options = arg(a, 1);
            let mut t = session.borrow_mut();
            if !t.active || !t.versionchange || t.data.stores.contains_key(&store_name) {
                return Err(err("InvalidStateError: Invalid object store upgrade"));
            }
            let key_path = KeyPath::from_js(rt, &get(&options, "keyPath")).map_err(err)?;
            let auto = is_truthy(&get(&options, "autoIncrement"));
            if auto && matches!(key_path, Some(KeyPath::Compound(_))) {
                return Err(err(
                    "InvalidAccessError: autoIncrement cannot be used with a compound keyPath",
                ));
            }
            t.data.stores.insert(
                store_name.clone(),
                Store {
                    key_path,
                    auto,
                    ..Store::default()
                },
            );
            let all: Vec<String> = t.data.stores.keys().cloned().collect();
            drop(t);
            sync_string_list(&names, &all);
            Ok(store(store_name, session.clone(), upgrade_tx.clone()))
        });
    }

    {
        let session = session.clone();
        let names = names.clone();
        method(&db, "deleteObjectStore", move |rt, _, a| {
            let store_name = rt.to_string_val(&arg(a, 0));
            let mut t = session.borrow_mut();
            if !t.active || !t.versionchange {
                return Err(err(
                    "InvalidStateError: deleteObjectStore is only allowed during versionchange",
                ));
            }
            if t.data.stores.remove(&store_name).is_none() {
                return Err(err("NotFoundError: Unknown object store"));
            }
            let all: Vec<String> = t.data.stores.keys().cloned().collect();
            drop(t);
            sync_string_list(&names, &all);
            Ok(V::Undefined)
        });
    }

    let closed = Rc::new(std::cell::Cell::new(false));
    let flag = closed.clone();
    method(&db, "close", move |_, _, _| {
        flag.set(true);
        Ok(V::Undefined)
    });

    {
        let db_ref = db.clone();
        let db_name = name.clone();
        method(&db, "transaction", move |rt, _, a| {
            if closed.get() {
                return Err(err("InvalidStateError: Database closed"));
            }
            let data = read(&path).map_err(err)?;
            let scope: Vec<String> = match arg(a, 0) {
                V::Array(v) => v.borrow().iter().map(|n| rt.to_string_val(n)).collect(),
                v => vec![rt.to_string_val(&v)],
            };
            if scope.is_empty() || scope.iter().any(|n| !data.stores.contains_key(n)) {
                return Err(err("NotFoundError: Unknown object store"));
            }
            let mode_str = match arg(a, 1) {
                V::Undefined => "readonly",
                V::String(s) if s == "readonly" => "readonly",
                V::String(s) if s == "readwrite" => "readwrite",
                _ => return Err(err("TypeError: Unknown transaction mode")),
            };
            let writable = mode_str == "readwrite";
            let tx = object();
            attach_event_target(&tx);
            set(&tx, "mode", string(mode_str));
            set(&tx, "db", db_ref.clone());
            set(&tx, "objectStoreNames", dom_string_list(scope.clone()));
            set(&tx, "error", V::Null);

            let s = Rc::new(RefCell::new(Transaction {
                data,
                path: path.clone(),
                origin_index_path: origin_index_path.clone(),
                db_name: db_name.clone(),
                writable,
                versionchange: false,
                active: true,
                aborted: false,
                committed: false,
                pending: 0,
            }));
            {
                let session = s.clone();
                let tx_for_store = tx.clone();
                method(&tx, "objectStore", move |rt, _, a| {
                    let name = rt.to_string_val(&arg(a, 0));
                    if !scope.contains(&name) {
                        return Err(err("NotFoundError: Store outside transaction"));
                    }
                    Ok(store(name, session.clone(), Some(tx_for_store.clone())))
                });
            }
            {
                let session = s.clone();
                method(&tx, "abort", move |_, _, _| {
                    session.borrow_mut().aborted = true;
                    Ok(V::Undefined)
                });
            }
            {
                let session = s.clone();
                let tx_c = tx.clone();
                method(&tx, "commit", move |rt, _, _| {
                    let result = commit(&mut session.borrow_mut());
                    let tx_ev = tx_c.clone();
                    match result {
                        Ok(()) => defer(rt, move |rt| event(rt, &tx_ev, "complete", object())),
                        Err(e) => {
                            set(&tx_c, "error", string(&e));
                            defer(rt, move |rt| event(rt, &tx_ev, "abort", object()));
                        }
                    }
                    Ok(V::Undefined)
                });
            }
            finish(rt, tx.clone(), s);
            Ok(tx)
        });
    }
    db
}

pub(super) fn key_range_ctor() -> V {
    let statics = Rc::new(RefCell::new(JsObject::new()));
    let add_static = |name: &str, f: Rc<dyn Fn(&mut Runtime, &V, &[V]) -> EvalResult>| {
        statics.borrow_mut().set(
            name.into(),
            V::Function(Rc::new(JsFunction::Native {
                _name: name.into(),
                kind: NativeFn::Host(f),
            })),
        );
    };
    add_static(
        "only",
        Rc::new(|_, _, a| {
            let k = IdbKey::from_js(&arg(a, 0), 0).map_err(err)?;
            Ok(KeyRange::only(k).to_js())
        }),
    );
    add_static(
        "lowerBound",
        Rc::new(|_, _, a| {
            let lower = IdbKey::from_js(&arg(a, 0), 0).map_err(err)?;
            let lower_open = is_truthy(&arg(a, 1));
            Ok(KeyRange {
                lower: Some(lower),
                upper: None,
                lower_open,
                upper_open: false,
            }
            .to_js())
        }),
    );
    add_static(
        "upperBound",
        Rc::new(|_, _, a| {
            let upper = IdbKey::from_js(&arg(a, 0), 0).map_err(err)?;
            let upper_open = is_truthy(&arg(a, 1));
            Ok(KeyRange {
                lower: None,
                upper: Some(upper),
                lower_open: false,
                upper_open,
            }
            .to_js())
        }),
    );
    add_static(
        "bound",
        Rc::new(|_, _, a| {
            let lower = IdbKey::from_js(&arg(a, 0), 0).map_err(err)?;
            let upper = IdbKey::from_js(&arg(a, 1), 0).map_err(err)?;
            let lower_open = is_truthy(&arg(a, 2));
            let upper_open = is_truthy(&arg(a, 3));
            match lower.cmp(&upper) {
                Ordering::Greater => {
                    return Err(err("DataError: lower bound is greater than upper bound"));
                }
                Ordering::Equal if lower_open || upper_open => {
                    return Err(err("DataError: equal bounds cannot be open"));
                }
                _ => {}
            }
            Ok(KeyRange {
                lower: Some(lower),
                upper: Some(upper),
                lower_open,
                upper_open,
            }
            .to_js())
        }),
    );
    V::Function(Rc::new(JsFunction::Native {
        _name: "IDBKeyRange".into(),
        kind: NativeFn::HostCtor {
            func: Rc::new(|_, _, _| Err(err("TypeError: Illegal constructor"))),
            statics,
        },
    }))
}

pub(super) fn factory() -> V {
    let o = object();
    method(&o, "cmp", |_, _, a| {
        let first = IdbKey::from_js(&arg(a, 0), 0).map_err(err)?;
        let second = IdbKey::from_js(&arg(a, 1), 0).map_err(err)?;
        Ok(V::Number(match first.cmp(&second) {
            Ordering::Less => -1.0,
            Ordering::Equal => 0.0,
            Ordering::Greater => 1.0,
        }))
    });
    method(&o, "databases", |rt, _, _| {
        let (_, origin_index_path) = match paths(rt, "") {
            Ok(p) => p,
            Err(e) => return Ok(rejected(e)),
        };
        let index = match read_origin_index(&origin_index_path) {
            Ok(i) => i,
            Err(e) => return Ok(rejected(e)),
        };
        let list: Vec<V> = index
            .databases
            .into_iter()
            .map(|(name, version)| {
                let entry = object();
                set(&entry, "name", string(name));
                set(&entry, "version", V::Number(version as f64));
                entry
            })
            .collect();
        Ok(promise(array(list)))
    });

    for op in ["open", "deleteDatabase"] {
        method(&o, op, move |rt, _, a| {
            let name = rt.to_string_val(&arg(a, 0));
            let (path, origin_index_path) = paths(rt, &name).map_err(err)?;
            let requested = match arg(a, 1) {
                V::Undefined => None,
                V::Number(n) if n >= 1. && n.is_finite() && n.fract() == 0. => Some(n as u64),
                _ => return Err(err("TypeError: Invalid database version")),
            };
            let req = make_request();
            let target = req.clone();
            defer(rt, move |rt| {
                let mut data = read(&path).map_err(err)?;
                let old = data.version;
                let version = requested.unwrap_or(old.max(1));
                if op == "deleteDatabase" {
                    let mut t = Transaction {
                        path: path.clone(),
                        origin_index_path: origin_index_path.clone(),
                        db_name: name.clone(),
                        data: Data {
                            revision: data.revision,
                            ..Default::default()
                        },
                        active: true,
                        writable: true,
                        versionchange: true,
                        aborted: false,
                        committed: false,
                        pending: 0,
                    };
                    commit(&mut t).map_err(err)?;
                    set(&target, "readyState", string("done"));
                    return event(rt, &target, "success", object());
                }
                if version < old {
                    set(&target, "readyState", string("done"));
                    set(&target, "error", string("VersionError"));
                    return event(rt, &target, "error", object());
                }
                data.version = version;
                let is_upgrade = version > old;
                let s = Rc::new(RefCell::new(Transaction {
                    data,
                    path: path.clone(),
                    origin_index_path: origin_index_path.clone(),
                    db_name: name.clone(),
                    active: is_upgrade,
                    writable: is_upgrade,
                    versionchange: is_upgrade,
                    aborted: false,
                    committed: false,
                    pending: 0,
                }));
                let upgrade_tx = if is_upgrade {
                    let tx = object();
                    attach_event_target(&tx);
                    set(&tx, "mode", string("versionchange"));
                    let s_c = s.clone();
                    let tx_c = tx.clone();
                    method(&tx, "objectStore", move |rt, _, a| {
                        let sname = rt.to_string_val(&arg(a, 0));
                        if !s_c.borrow().data.stores.contains_key(&sname) {
                            return Err(err("NotFoundError: Unknown object store"));
                        }
                        Ok(store(sname, s_c.clone(), Some(tx_c.clone())))
                    });
                    let s_c = s.clone();
                    method(&tx, "abort", move |_, _, _| {
                        s_c.borrow_mut().aborted = true;
                        Ok(V::Undefined)
                    });
                    Some(tx)
                } else {
                    None
                };
                let db = database(
                    path.clone(),
                    origin_index_path.clone(),
                    name.clone(),
                    s.clone(),
                    upgrade_tx.clone(),
                );
                set(&target, "result", db.clone());
                if let Some(tx) = &upgrade_tx {
                    set(tx, "db", db);
                    set(&target, "transaction", tx.clone());
                }
                if is_upgrade {
                    let upgrade = object();
                    set(&upgrade, "oldVersion", V::Number(old as f64));
                    set(&upgrade, "newVersion", V::Number(version as f64));
                    event(rt, &target, "upgradeneeded", upgrade)?;
                    rt.drain_microtasks().map_err(err)?;
                    if let Err(e) = commit(&mut s.borrow_mut()) {
                        set(&target, "readyState", string("done"));
                        set(&target, "error", string(e));
                        return event(rt, &target, "error", object());
                    }
                    if let Some(tx) = &upgrade_tx {
                        event(rt, tx, "complete", object())?;
                    }
                    set(&target, "transaction", V::Null);
                }
                set(&target, "readyState", string("done"));
                event(rt, &target, "success", object())
            });
            Ok(req)
        });
    }
    o
}
