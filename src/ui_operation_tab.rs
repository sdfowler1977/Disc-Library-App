use serde_json::Value as OperationValue;
use std::collections::BTreeMap;
use std::sync::OnceLock;

const OPERATION_WIDGET: &str =
    include_str!("../design/widgets/widget.disc-library.operations.dzv3");
fn operation_widget() -> &'static OperationValue {
    static DECLARATION: OnceLock<OperationValue> = OnceLock::new();
    DECLARATION.get_or_init(|| {
        serde_json::from_str(OPERATION_WIDGET).expect("Operations widget declaration")
    })
}
fn widget_list(kind: &str, key: &str) -> Vec<&'static str> {
    operation_widget()["controls"][kind][key]
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(OperationValue::as_str)
        .collect()
}
fn list_columns(kind: &str, key: &str) -> Vec<(&'static str, &'static str)> {
    widget_list(kind, "fields")
        .into_iter()
        .find_map(|spec| {
            let (field, columns) = spec.split_once(":list:")?;
            (field == key).then(|| {
                columns
                    .split('|')
                    .filter_map(|column| column.split_once('.'))
                    .collect()
            })
        })
        .unwrap_or_default()
}
fn operation_names() -> Vec<&'static str> {
    let controls = operation_widget()["controls"]
        .as_object()
        .expect("Operation fields");
    let primary = crate::dazzle_viewport::operations_page()["layout"]["primary"]
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(OperationValue::as_str)
        .filter(|key| controls.contains_key(*key))
        .collect::<Vec<_>>();
    primary
        .iter()
        .copied()
        .chain(
            controls
                .keys()
                .map(String::as_str)
                .filter(|key| !primary.contains(key)),
        )
        .collect()
}

struct OperationPanel {
    kind: &'static str,
    action: &'static str,
    role: &'static str,
    source: String,
    output: String,
    bind: String,
    peer: String,
    id: String,
    workers: String,
    bitrate: String,
    height: String,
    timeout: String,
    fields: BTreeMap<String, String>,
    steps: Vec<OperationValue>,
    rows: BTreeMap<String, Vec<OperationValue>>,
    list: Option<String>,
    queue_updates: Option<Receiver<Result<OperationValue, String>>>,
    job_page: usize,
    choices_page: usize,
    field_page: usize,
    dynamic_editing: String,
    editing: &'static str,
    result: String,
    last_response: Option<OperationValue>,
    next_queue_poll: Instant,
    running: bool,
    preview: Option<PathBuf>,
    previewing: bool,
    receiver: Option<Receiver<Result<OperationValue, String>>>,
}
impl Default for OperationPanel {
    fn default() -> Self {
        Self {
            kind: "transport_srt",
            action: "send",
            role: "caller",
            source: String::new(),
            output: String::new(),
            bind: String::new(),
            peer: String::new(),
            id: String::new(),
            workers: String::new(),
            bitrate: String::new(),
            height: String::new(),
            timeout: String::new(),
            fields: BTreeMap::new(),
            steps: Vec::new(),
            rows: BTreeMap::new(),
            list: None,
            queue_updates: None,
            job_page: 0,
            choices_page: 0,
            field_page: 0,
            dynamic_editing: String::new(),
            editing: "",
            result: String::new(),
            last_response: None,
            next_queue_poll: Instant::now(),
            running: false,
            preview: None,
            previewing: false,
            receiver: None,
        }
    }
}
impl OperationPanel {
    fn field(&self, key: &str) -> &str {
        match key {
            "source" => &self.source,
            "output" => &self.output,
            "bind" => &self.bind,
            "peer" => &self.peer,
            "id" => &self.id,
            "workers" => &self.workers,
            "bitrate_kbps" => &self.bitrate,
            "height" => &self.height,
            "timeout_ms" => &self.timeout,
            _ => self.fields.get(key).map(String::as_str).unwrap_or(""),
        }
    }
    fn field_mut(&mut self, key: &str) -> Option<&mut String> {
        match key {
            "source" => Some(&mut self.source),
            "output" => Some(&mut self.output),
            "bind" => Some(&mut self.bind),
            "peer" => Some(&mut self.peer),
            "id" => Some(&mut self.id),
            "workers" => Some(&mut self.workers),
            "bitrate_kbps" => Some(&mut self.bitrate),
            "height" => Some(&mut self.height),
            "timeout_ms" => Some(&mut self.timeout),
            _ => Some(self.fields.entry(key.to_owned()).or_default()),
        }
    }
    fn input(&mut self, s: &str) {
        let editing = if self.dynamic_editing.is_empty() {
            self.editing.to_owned()
        } else {
            self.dynamic_editing.clone()
        };
        if let Some(field) = self.field_mut(&editing) {
            for ch in s.chars() {
                if ch == '\u{8}' {
                    field.pop();
                } else if !ch.is_control() {
                    field.push(ch);
                }
            }
        }
    }
    fn payload(&self) -> Result<String, String> {
        let mut values = serde_json::Map::new();
        if matches!(self.kind, "transport_srt" | "render_queue") {
            values.insert("action".into(), self.action.into());
        }
        if self.kind == "transport_srt" {
            values.insert("role".into(), self.role.into());
        }
        for spec in widget_list(self.kind, "fields") {
            let mut parts = spec.split(':');
            let key = parts.next().unwrap_or("");
            let kind = parts.next().unwrap_or("text");
            let raw = self.field(key);
            if raw.is_empty() {
                continue;
            }
            let value = match kind {
                "int" => OperationValue::from(
                    raw.parse::<i64>()
                        .map_err(|_| format!("{key} must be an integer"))?,
                ),
                "uint" => OperationValue::from(
                    raw.parse::<u64>()
                        .map_err(|_| format!("{key} must be a non-negative integer"))?,
                ),
                "float" => {
                    let number = raw
                        .parse::<f64>()
                        .map_err(|_| format!("{key} must be a number"))?;
                    if !number.is_finite() {
                        return Err(format!("{key} must be finite"));
                    }
                    OperationValue::from(number)
                }
                "bool" => OperationValue::Bool(raw == "true"),
                "list" => continue,
                _ => OperationValue::String(raw.to_owned()),
            };
            values.insert(key.to_owned(), value);
        }
        for (key, rows) in &self.rows {
            if !rows.is_empty() {
                values.insert(key.clone(), OperationValue::Array(rows.clone()));
            }
        }
        if !self.steps.is_empty()
            && (self.kind == "capture_stop"
                || (self.kind == "render_queue" && matches!(self.action, "render" | "submit" | "watch")))
        {
            values.insert("steps".into(), OperationValue::Array(self.steps.clone()));
        }
        for (path_field, target, json_file) in [
            ("text_file", "text", false),
            ("template_file", "template", true),
            ("bindings_file", "bindings", true),
        ] {
            if let Some(path) = values
                .remove(path_field)
                .and_then(|v| v.as_str().map(str::to_owned))
            {
                let content = std::fs::read_to_string(&path).map_err(|e| format!("{path}: {e}"))?;
                let value = if json_file {
                    serde_json::from_str(&content).map_err(|e| format!("{path}: {e}"))?
                } else {
                    OperationValue::String(content)
                };
                values.insert(target.to_owned(), value);
            }
        }
        if self.kind == "source_switch" {
            if let Some(id) = values.remove("source_id") {
                values.insert("id".into(), id);
            }
        }
        if self.kind == "hotkey_macros" {
            if let Some(choice) = values.remove("shortcut") {
                let stroke = self.field("stroke");
                if stroke.is_empty() {
                    return Err("Enter a shortcut stroke".into());
                }
                let action = match choice.as_str() {
                    Some("record") => serde_json::json!({"kind":"toggle_recording"}),
                    Some("replay") => serde_json::json!({"kind":"flush_replay_buffer"}),
                    Some("scene") => {
                        serde_json::json!({"kind":"switch_scene","scene":self.field("scene")})
                    }
                    Some("mute") => serde_json::json!({"kind":"toggle_source_mute"}),
                    _ => return Err("Unknown shortcut".into()),
                };
                values.insert("bindings".into(), serde_json::json!({(stroke): action}));
                values.remove("source");
                values.remove("output");
                values.remove("profile");
            }
        }
        if self.kind == "render_queue" && self.action == "watch" {
            let preset = self.field("preset");
            let preset = if preset.is_empty() { "video" } else { preset };
            let suffix = if preset == "audio" {
                ".master.wav"
            } else {
                ".master.mp4"
            };
            values.remove("preset");
            values
                .entry("presets")
                .or_insert_with(|| serde_json::json!([{"name":preset,"output_suffix":suffix}]));
            if let Some(raw) = values
                .remove("ignore_suffixes")
                .and_then(|v| v.as_str().map(str::to_owned))
            {
                values.insert(
                    "ignore_suffixes".into(),
                    OperationValue::Array(
                        raw.split(';')
                            .map(str::trim)
                            .filter(|s| !s.is_empty())
                            .map(|s| OperationValue::String(s.to_owned()))
                            .collect(),
                    ),
                );
            }
        }
        serde_json::to_string(&OperationValue::Object(values)).map_err(|e| e.to_string())
    }
}
impl App {
    fn operation_action(&mut self, key: &str) -> R<()> {
        if key == "operations_page" {
            self.page = Page::Operations;
            return Ok(());
        }
        if self.operation.running && !key.starts_with("op:jobs:") {
            self.operation.result = "An operation is running".into();
            return Ok(());
        }
        if key == "op:step" {
            let mut step: OperationValue =
                serde_json::from_str(&self.operation.payload()?).map_err(|e| e.to_string())?;
            let args = step.as_object_mut().ok_or("Expected media fields")?;
            args.remove("source");
            args.remove("output");
            args.insert("operation".into(), self.operation.kind.into());
            let mut steps = self.operation.steps.clone();
            steps.push(step);
            crate::planner::media_steps(&OperationValue::Array(steps.clone()))?;
            self.operation.steps = steps;
            self.operation.result =
                "Step added. Choose Render queue or Recording stop to apply it.".into();
            return Ok(());
        }
        if key == "op:undo" {
            self.operation.steps.pop();
            return Ok(());
        }
        if let Some(page) = key.strip_prefix("op:jobs:") {
            self.operation.job_page = page.parse().map_err(|_| "Invalid page")?;
            return Ok(());
        }
        if let Some(field) = key.strip_prefix("op:list:") {
            self.operation.list = Some(field.to_owned());
            self.operation.editing = "";
            self.operation.dynamic_editing.clear();
            return Ok(());
        }
        if let Some(column) = key.strip_prefix("op:cell:") {
            self.operation.dynamic_editing = format!("cell.{column}");
            return Ok(());
        }
        if let Some(column) = key.strip_prefix("op:column:") {
            let name = format!("cell.{column}");
            let current = self.operation.field(&name) == "true";
            self.operation.fields.insert(name, (!current).to_string());
            return Ok(());
        }
        if let Some(column) = key.strip_prefix("op:file:") {
            if let Some(path) = pick(self.win, false, "Choose media") {
                self.operation.fields.insert(
                    format!("cell.{column}"),
                    path.to_string_lossy().into_owned(),
                );
            }
            return Ok(());
        }
        if let Some(field) = self.operation.list.clone() {
            if key == "op:row" {
                let mut row = serde_json::Map::new();
                for (name, kind) in list_columns(self.operation.kind, &field) {
                    let raw = self.operation.field(&format!("cell.{name}")).trim();
                    if raw.is_empty() {
                        continue;
                    }
                    let value = match kind {
                        "uint" => OperationValue::from(
                            raw.parse::<u64>().map_err(|_| format!("Invalid {name}"))?,
                        ),
                        "float" => {
                            let number =
                                raw.parse::<f64>().map_err(|_| format!("Invalid {name}"))?;
                            if !number.is_finite() {
                                return Err(format!("Invalid {name}"));
                            }
                            OperationValue::from(number)
                        }
                        "bool" => OperationValue::Bool(raw == "true"),
                        _ => OperationValue::from(raw),
                    };
                    row.insert(name.to_owned(), value);
                }
                if row.is_empty() {
                    return Err("Enter a row before adding it".into());
                }
                self.operation
                    .rows
                    .entry(field)
                    .or_default()
                    .push(OperationValue::Object(row));
            } else if key == "op:row-undo" {
                self.operation.rows.entry(field).or_default().pop();
            } else if key == "op:row-close" {
                self.operation.list = None;
            } else {
                return Err("Finish editing the list first".into());
            }
            self.operation
                .fields
                .retain(|name, _| !name.starts_with("cell."));
            self.operation.dynamic_editing.clear();
            return Ok(());
        }
        if let Some(value) = key.strip_prefix("op:kind:") {
            self.operation.kind = operation_names()
                .into_iter()
                .find(|entry| *entry == value)
                .ok_or("Unknown operation")?;
            self.operation.action = if value == "transport_srt" {
                self.operation.role = "caller";
                "send"
            } else {
                "render"
            };
            self.operation.fields.clear();
            self.operation.rows.clear();
            self.operation.job_page = 0;
            self.operation.queue_updates = None;
            self.operation.height.clear();
            self.operation.editing = "";
            self.operation.last_response = None;
            self.operation.preview = None;
            self.operation.result.clear();
            self.operation.field_page = 0;
            self.operation.dynamic_editing.clear();
            return Ok(());
        }
        if let Some(page) = key.strip_prefix("op:fields:") {
            self.operation.field_page = page.parse::<usize>().map_err(|_| "Invalid field page")?;
            return Ok(());
        }
        if let Some(page) = key.strip_prefix("op:page:") {
            let page = page
                .parse::<usize>()
                .map_err(|_| "Invalid operation page")?;
            let count = operation_names().len();
            self.operation.choices_page = page.min(count.saturating_sub(1) / 4);
            return Ok(());
        }
        if let Some(rest) = key.strip_prefix("op:choice:") {
            let (field, choice) = rest.split_once(':').ok_or("Invalid choice")?;
            let spec = widget_list(self.operation.kind, "fields")
                .into_iter()
                .find(|s| s.starts_with(&format!("{field}:choice:")))
                .ok_or("Unknown choice field")?;
            if !spec
                .splitn(3, ':')
                .nth(2)
                .unwrap_or("")
                .split('|')
                .any(|v| v == choice)
            {
                return Err("Unknown choice".into());
            }
            self.operation
                .fields
                .insert(field.to_owned(), choice.to_owned());
            return Ok(());
        }
        if let Some(field) = key.strip_prefix("op:toggle:") {
            if !widget_list(self.operation.kind, "fields")
                .into_iter()
                .any(|s| s == format!("{field}:bool"))
            {
                return Err("Unknown toggle".into());
            }
            let next = if self.operation.field(field) == "true" {
                "false"
            } else {
                "true"
            };
            self.operation
                .fields
                .insert(field.to_owned(), next.to_owned());
            return Ok(());
        }
        if let Some(value) = key.strip_prefix("op:action:") {
            self.operation.field_page = 0;
            self.operation.job_page = 0;
            match value {
                "listen" | "live-receive" => self.operation.role = "listener",
                "send" | "live-send" => self.operation.role = "caller",
                _ => {}
            }
            self.operation.action = match value {
                "send" => "send",
                "receive" => "receive",
                "listen" => "listen",
                "live-send" => "live-send",
                "live-receive" => "live-receive",
                "render" => "render",
                "submit" => "submit",
                "run" => "run",
                "status" => "status",
                "cancel" => "cancel",
                "list" => "list",
                "watch" => "watch",
                _ => return Err("Unknown action".into()),
            };
            return Ok(());
        }
        if let Some(value) = key.strip_prefix("op:role:") {
            self.operation.role = match value {
                "caller" => "caller",
                "listener" => "listener",
                "rendezvous" => "rendezvous",
                _ => return Err("Unknown role".into()),
            };
            return Ok(());
        }
        if let Some(value) = key.strip_prefix("op:field:") {
            self.operation.dynamic_editing.clear();
            self.operation.editing = match value {
                "source" => "source",
                "output" => "output",
                "bind" => "bind",
                "peer" => "peer",
                "id" => "id",
                "workers" => "workers",
                "bitrate_kbps" => "bitrate_kbps",
                "height" => "height",
                "timeout_ms" => "timeout_ms",
                _ => {
                    if widget_list(self.operation.kind, "fields")
                        .iter()
                        .any(|s| s.split(':').next() == Some(value))
                    {
                        self.operation.fields.entry(value.to_owned()).or_default();
                        self.operation.editing = "";
                        // Dynamic fields receive keyboard text through a separate focus key.
                        self.operation.dynamic_editing = value.to_owned();
                        return Ok(());
                    }
                    return Err("Unknown field".into());
                }
            };
            return Ok(());
        }
        if let Some(field) = key.strip_prefix("op:pick:") {
            let is_path = widget_list(self.operation.kind, "fields")
                .iter()
                .any(|spec| *spec == format!("{field}:path"));
            if !is_path {
                return Err("Unknown path field".into());
            }
            if let Some(path) = pick(self.win, field == "directory", &format!("Choose {field}")) {
                if let Some(target) = self.operation.field_mut(field) {
                    *target = path.to_string_lossy().into_owned();
                }
            }
            return Ok(());
        }
        if key == "op:preview" && self.operation.preview.is_some() {
            self.operation.previewing = true;
            self.preview();
            return Ok(());
        }
        if key == "op:execute" {
            let payload = match self.operation.payload() {
                Ok(payload) => payload,
                Err(e) => {
                    self.operation.result = format!("Error: {e}");
                    return Ok(());
                }
            };
            let name = self.operation.kind.to_string();
            let (tx, rx) = mpsc::channel();
            self.operation.preview = None;
            self.operation.last_response = None;
            self.operation.receiver = Some(rx);
            self.operation.running = true;
            self.operation.result = "Running…".into();
            if !crate::settings_registry::OPERATIONS
                .iter()
                .any(|entry| entry.0 == name)
                || name == "hotkey_macros"
            {
                let input =
                    serde_json::from_str::<OperationValue>(&payload).map_err(|e| e.to_string())?;
                self.mcp.studio_action(name, input, tx);
            } else {
                thread::spawn(move || {
                    let _ = tx.send(crate::engine_cli::gui_operation(&name, &payload));
                });
            }
            return Ok(());
        }
        Err("Unknown operation control".into())
    }
    fn operation_field(&mut self, c: &mut Canvas, x: i32, y: i32, w: i32, key: &str, label: &str) {
        c.txt(x, y, w, label, 14, true, SOFT);
        let active = self.operation.editing == key || self.operation.dynamic_editing == key;
        let value = self.operation.field(key).to_string();
        let path_field = widget_list(self.operation.kind, "fields")
            .iter()
            .any(|spec| *spec == format!("{key}:path"));
        let entry_width = if path_field && key != "output" {
            w - 76
        } else {
            w
        };
        self.btn(
            c,
            x,
            y + 22,
            entry_width,
            35,
            &format!("op:field:{key}"),
            if value.is_empty() {
                "Click to enter"
            } else if key == "passphrase" {
                "••••••••"
            } else {
                &value
            },
            if active { 2 } else { 0 },
        );
        if path_field && key != "output" {
            self.btn(
                c,
                x + w - 70,
                y + 22,
                70,
                35,
                &format!("op:pick:{key}"),
                "Browse",
                0,
            );
        }
    }
    fn draw_operations_tab(&mut self, c: &mut Canvas, w: i32, h: i32) {
        if let Some(rx) = &self.operation.receiver {
            let result = match rx.try_recv() {
                Ok(value) => Some(value),
                Err(mpsc::TryRecvError::Empty) => None,
                Err(mpsc::TryRecvError::Disconnected) => {
                    Some(Err("Operation stopped before reporting a result".into()))
                }
            };
            if let Some(result) = result {
                self.operation.running = false;
                self.operation.result = match result {
                    Ok(v) => {
                        self.operation.last_response = Some(v.clone());
                        let job = v["jobs"]
                            .as_array()
                            .and_then(|jobs| jobs.iter().find(|j| j["state"] == "completed"))
                            .unwrap_or(&v);
                        if job["state"] == "completed" || job["state"].is_null() {
                            self.operation.preview = job["studio"]["output"]
                                .as_str()
                                .or_else(|| job["output"].as_str())
                                .or_else(|| job["saved"].as_str())
                                .map(PathBuf::from)
                                .filter(|p| {
                                    p.extension().is_some_and(|e| e.eq_ignore_ascii_case("mp4"))
                                });
                        }
                        if let Some(id) = job["id"].as_u64() {
                            self.operation.id = id.to_string();
                        }
                        serde_json::to_string_pretty(&v).unwrap_or_else(|_| v.to_string())
                    }
                    Err(e) => format!("Error: {e}"),
                };
                self.operation.receiver = None;
                self.operation.next_queue_poll = Instant::now() + Duration::from_secs(1);
            }
        }
        if self.operation.kind == "render_queue"
            && !self.operation.running
            && Instant::now() >= self.operation.next_queue_poll
        {
            if self.operation.action == "list" && self.operation.last_response.is_some() {
                let (tx, rx) = mpsc::channel();
                self.operation.receiver = Some(rx);
                self.operation.running = true;
                self.operation.next_queue_poll = Instant::now() + Duration::from_secs(1);
                thread::spawn(move || {
                    let _ = tx.send(crate::engine_cli::gui_operation(
                        "render_queue",
                        r#"{"action":"list"}"#,
                    ));
                });
            }
            if !self.operation.running {
                let job = self.operation.last_response.as_ref().and_then(|v| {
                    if v["id"].as_u64().is_some() {
                        Some(v)
                    } else {
                        v["jobs"].as_array()?.first()
                    }
                });
                if let Some((id, state)) =
                    job.and_then(|v| Some((v["id"].as_u64()?, v["state"].as_str()?)))
                {
                    if matches!(state, "queued" | "running" | "waiting" | "cancelling") {
                        let (tx, rx) = mpsc::channel();
                        self.operation.receiver = Some(rx);
                        self.operation.running = true;
                        self.operation.next_queue_poll = Instant::now() + Duration::from_secs(1);
                        thread::spawn(move || {
                            let input = serde_json::json!({"action":"status","id":id}).to_string();
                            let _ =
                                tx.send(crate::engine_cli::gui_operation("render_queue", &input));
                        });
                    }
                }
            }
        }
        if self.operation.running && self.operation.kind == "render_queue" {
            if let Some(rx) = &self.operation.queue_updates {
                if let Ok(response) = rx.try_recv() {
                    if let Ok(snapshot) = response {
                        self.operation.last_response = Some(snapshot);
                    }
                    self.operation.queue_updates = None;
                }
            } else if Instant::now() >= self.operation.next_queue_poll {
                let (tx, rx) = mpsc::channel();
                self.operation.queue_updates = Some(rx);
                self.operation.next_queue_poll = Instant::now() + Duration::from_millis(500);
                thread::spawn(move || {
                    let _ = tx.send(crate::render::operation(
                        &serde_json::json!({"action":"list"}),
                    ));
                });
            }
        } else {
            self.operation.queue_updates = None;
        }
        let x = 24;
        let width = w - 48;
        c.panel(x, 88, width, h - 148, 16, PANEL, LINE);
        if let Some(field) = self.operation.list.clone() {
            let columns = list_columns(self.operation.kind, &field);
            let count = self.operation.rows.get(&field).map_or(0, Vec::len);
            c.txt(
                x + 24,
                110,
                width - 48,
                &format!("{}   ·   {count} rows", field.replace('_', " ")),
                24,
                true,
                WHITE,
            );
            let col = (width - 64) / 3;
            for (i, (name, kind)) in columns.iter().enumerate() {
                let left = x + 24 + (i % 3) as i32 * (col + 8);
                let top = 170 + (i / 3) as i32 * 76;
                let key = format!("cell.{name}");
                let value = self.operation.field(&key).to_owned();
                c.txt(left, top, col, &name.replace('_', " "), 14, true, SOFT);
                let toggle = *kind == "bool";
                let path = *kind == "path";
                let label = if value.is_empty() {
                    if toggle {
                        "false"
                    } else {
                        "Click to enter"
                    }
                } else {
                    &value
                };
                let action = if toggle { "column" } else { "cell" };
                self.btn(
                    c,
                    left,
                    top + 22,
                    col - if path { 80 } else { 0 },
                    36,
                    &format!("op:{action}:{name}"),
                    label,
                    if self.operation.dynamic_editing == key {
                        2
                    } else {
                        0
                    },
                );
                if path {
                    self.btn(
                        c,
                        left + col - 74,
                        top + 22,
                        74,
                        36,
                        &format!("op:file:{name}"),
                        "Browse",
                        0,
                    );
                }
            }
            let y = 184 + columns.len().div_ceil(3) as i32 * 76;
            self.btn(c, x + 24, y, 152, 38, "op:row", "Add row", 1);
            self.btn(c, x + 184, y, 152, 38, "op:row-undo", "Undo last row", 0);
            self.btn(c, x + 344, y, 152, 38, "op:row-close", "Done", 2);
            if let Some(rows) = self.operation.rows.get(&field) {
                for (i, row) in rows
                    .iter()
                    .enumerate()
                    .rev()
                    .take(((h - y - 134) / 26).max(0) as usize)
                    .enumerate()
                {
                    let line = row
                        .1
                        .as_object()
                        .into_iter()
                        .flatten()
                        .map(|(key, value)| {
                            format!(
                                "{}  {}",
                                key.replace('_', " "),
                                value
                                    .as_str()
                                    .map(str::to_owned)
                                    .unwrap_or_else(|| value.to_string())
                            )
                        })
                        .collect::<Vec<_>>()
                        .join("    ");
                    c.txt(
                        x + 24,
                        y + 60 + i as i32 * 26,
                        width - 48,
                        &format!("{}   {line}", row.0 + 1),
                        14,
                        false,
                        SOFT,
                    );
                }
            }
            return;
        }
        c.txt(
            x + 24,
            106,
            width - 48,
            crate::dazzle_viewport::operations_page()["title"]
                .as_str()
                .unwrap_or("Operations"),
            24,
            true,
            WHITE,
        );
        c.txt(
            x + 24,
            140,
            width - 48,
            "Choose an operation. Run it now or add a step for the next render or recording.",
            14,
            false,
            SOFT,
        );
        let operations = operation_names();
        let page = self.operation.choices_page;
        let previous_page = format!("op:page:{}", page.saturating_sub(1));
        let next_page = format!("op:page:{}", page + 1);
        for (i, kind) in operations.iter().skip(page * 4).take(4).enumerate() {
            let label = operation_widget()["controls"][*kind]["label"]
                .as_str()
                .unwrap_or(kind);
            self.btn(
                c,
                x + 24 + i as i32 * ((width - 56) / 4 + 8),
                169,
                (width - 56) / 4,
                37,
                &format!("op:kind:{kind}"),
                label,
                if self.operation.kind == *kind { 2 } else { 0 },
            );
        }
        self.btn(
            c,
            x + width - 120,
            106,
            42,
            34,
            if page > 0 { &previous_page } else { "" },
            "‹",
            0,
        );
        self.btn(
            c,
            x + width - 70,
            106,
            42,
            34,
            if (page + 1) * 4 < operations.len() {
                &next_page
            } else {
                ""
            },
            "›",
            0,
        );
        for (i, a) in widget_list(self.operation.kind, "actions")
            .iter()
            .enumerate()
        {
            self.btn(
                c,
                x + 24 + i as i32 * 112,
                216,
                105,
                36,
                &format!("op:action:{a}"),
                a,
                if self.operation.action == *a { 2 } else { 0 },
            );
        }
        if self.operation.kind == "transport_srt" {
            for (i, role) in widget_list("transport_srt", "roles").iter().enumerate() {
                self.btn(
                    c,
                    x + 24 + i as i32 * 145,
                    262,
                    138,
                    36,
                    &format!("op:role:{role}"),
                    role,
                    if self.operation.role == *role { 2 } else { 0 },
                );
            }
        }
        let top = if self.operation.kind == "transport_srt" {
            316
        } else {
            274
        };
        let col = (width - 64) / 3;
        let mut fields = widget_list(self.operation.kind, "fields");
        if self.operation.kind == "render_queue" {
            fields.retain(|spec| {
                let key = spec.split(':').next().unwrap_or_default();
                match self.operation.action {
                    "status" | "cancel" => key == "id",
                    "list" => false,
                    "run" => key == "workers",
                    "watch" => matches!(
                        key,
                        "directory"
                            | "presets"
                            | "preset"
                            | "priority"
                            | "settle_ms"
                            | "ignore_suffixes"
                            | "bitrate_kbps"
                            | "height"
                    ),
                    _ => !matches!(
                        key,
                        "directory"
                            | "presets"
                            | "preset"
                            | "priority"
                            | "settle_ms"
                            | "ignore_suffixes"
                            | "id"
                    ),
                }
            });
        }
        let start = self.operation.field_page * 9;
        let visible = fields.len().saturating_sub(start).min(9);
        for (i, spec) in fields.iter().skip(start).take(visible).enumerate() {
            let parts: Vec<_> = spec.split(':').collect();
            let key = parts[0];
            let kind = parts.get(1).copied().unwrap_or("text");
            let fx = x + 24 + (i % 3) as i32 * (col + 8);
            let fy = top + (i / 3) as i32 * 70;
            if kind == "list" {
                let rows = self.operation.rows.get(key).map_or(0, Vec::len);
                c.txt(fx, fy, col, &key.replace('_', " "), 14, true, SOFT);
                self.btn(
                    c,
                    fx,
                    fy + 22,
                    col,
                    35,
                    &format!("op:list:{key}"),
                    &format!("Edit list   ·   {rows} rows"),
                    0,
                );
            } else if kind == "bool" {
                self.btn(
                    c,
                    fx,
                    fy + 22,
                    col,
                    35,
                    &format!("op:toggle:{key}"),
                    &format!(
                        "{}: {}",
                        key.replace('_', " "),
                        self.operation.field(key) == "true"
                    ),
                    if self.operation.field(key) == "true" {
                        2
                    } else {
                        0
                    },
                );
            } else if kind == "choice" {
                c.txt(fx, fy, col, &key.replace('_', " "), 14, true, SOFT);
                let choices: Vec<_> = parts.get(2).copied().unwrap_or("").split('|').collect();
                if choices.len() > 3 {
                    let current = self.operation.field(key);
                    let next = choices
                        .iter()
                        .position(|&option| option == current)
                        .map_or(0, |i| (i + 1) % choices.len());
                    let label = if current.is_empty() {
                        "Choose"
                    } else {
                        current
                    }
                    .replace('_', " ");
                    self.btn(
                        c,
                        fx,
                        fy + 22,
                        col,
                        35,
                        &format!("op:choice:{key}:{}", choices[next]),
                        &format!("{label}   ›"),
                        0,
                    );
                    continue;
                }
                for (n, choice) in choices.iter().enumerate() {
                    self.btn(
                        c,
                        fx + n as i32 * (col / choices.len() as i32),
                        fy + 22,
                        col / choices.len() as i32 - 4,
                        35,
                        &format!("op:choice:{key}:{choice}"),
                        choice,
                        if self.operation.field(key) == *choice {
                            2
                        } else {
                            0
                        },
                    );
                }
            } else {
                self.operation_field(c, fx, fy, col, key, &key.replace('_', " "));
            }
        }
        if fields.len() > 9 {
            let pages = fields.len().div_ceil(9);
            let previous_fields =
                format!("op:fields:{}", self.operation.field_page.saturating_sub(1));
            let next_fields = format!("op:fields:{}", self.operation.field_page + 1);
            self.btn(
                c,
                x + width - 178,
                top - 42,
                70,
                32,
                if self.operation.field_page > 0 {
                    &previous_fields
                } else {
                    ""
                },
                "Fields ‹",
                0,
            );
            self.btn(
                c,
                x + width - 100,
                top - 42,
                70,
                32,
                if self.operation.field_page + 1 < pages {
                    &next_fields
                } else {
                    ""
                },
                "Fields ›",
                0,
            );
        }
        let submit_y = (top + ((visible + 2) / 3) as i32 * 70 + 10).min(h - 122);
        self.btn(
            c,
            x + 24,
            submit_y,
            160,
            40,
            if self.operation.running {
                ""
            } else {
                "op:execute"
            },
            if self.operation.running {
                "Running…"
            } else {
                "Run operation"
            },
            1,
        );
        if self.operation.preview.is_some() {
            self.btn(
                c,
                x + 198,
                submit_y,
                160,
                40,
                "op:preview",
                "Preview output",
                0,
            );
        }
        let probe = serde_json::json!([{"operation":self.operation.kind}]);
        if crate::planner::media_steps(&probe).is_ok() {
            self.btn(c, x + 366, submit_y, 150, 40, "op:step", "Add step", 0);
        }
        if !self.operation.steps.is_empty() {
            self.btn(
                c,
                x + 524,
                submit_y,
                176,
                40,
                "op:undo",
                &format!("Undo step   ·   {}", self.operation.steps.len()),
                0,
            );
        }
        let result_y = submit_y + 52;
        if result_y < h - 64 {
            c.txt(x + 24, result_y, width - 48, "Result", 14, true, WHITE);
            if let Some(queue) = self
                .operation
                .last_response
                .as_ref()
                .and_then(|v| v.get("queue"))
            {
                let counts = [
                    "queued",
                    "running",
                    "waiting",
                    "completed",
                    "dead_lettered",
                    "cancelled",
                ]
                .iter()
                .map(|key| format!("{key}: {}", queue[key].as_u64().unwrap_or(0)))
                .collect::<Vec<_>>()
                .join("   ");
                c.txt(x + 24, result_y + 22, width - 48, &counts, 13, true, CYAN);
                let eta = queue["eta_ms"]
                    .as_u64()
                    .map(|n| format!("{}s", n / 1000))
                    .unwrap_or_else(|| "—".into());
                c.txt(
                    x + 24,
                    result_y + 42,
                    width - 48,
                    &format!(
                        "Depth {}   ETA {}   Throughput {}/hour",
                        queue["depth"].as_u64().unwrap_or(0),
                        eta,
                        queue["throughput_per_hour"]
                            .as_f64()
                            .map(|n| format!("{n:.1}"))
                            .unwrap_or_else(|| "—".into())
                    ),
                    13,
                    false,
                    SOFT,
                );
            }
            if let Some(response) = self
                .operation
                .last_response
                .as_ref()
                .filter(|v| v["jobs"].is_array())
            {
                let lines = crate::dazzle_queue_widgets::render_lines(response);
                let per_page = ((h - result_y - 140) / 20).max(1) as usize;
                let page = self
                    .operation
                    .job_page
                    .min(lines.len().saturating_sub(1) / per_page);
                if lines.len() > per_page {
                    self.btn(
                        c,
                        x + width - 178,
                        result_y,
                        70,
                        32,
                        &format!("op:jobs:{}", page.saturating_sub(1)),
                        "Jobs ‹",
                        0,
                    );
                    self.btn(
                        c,
                        x + width - 100,
                        result_y,
                        70,
                        32,
                        &format!("op:jobs:{}", page + 1),
                        "Jobs ›",
                        0,
                    );
                }
                for (row, line) in lines
                    .iter()
                    .skip(page * per_page)
                    .take(per_page)
                    .enumerate()
                {
                    c.txt(
                        x + 24,
                        result_y + 68 + row as i32 * 20,
                        width - 48,
                        line,
                        13,
                        false,
                        SOFT,
                    );
                }
            } else {
                for (line, text) in self
                    .operation
                    .result
                    .lines()
                    .take(((h - 68 - result_y - 68) / 20).max(0) as usize)
                    .enumerate()
                {
                    c.txt(
                        x + 24,
                        result_y + 68 + line as i32 * 20,
                        width - 48,
                        text,
                        13,
                        false,
                        SOFT,
                    );
                }
            }
        }
    }
}

#[cfg(test)]
mod operation_tests {
    use super::*;
    use crate::media_pipeline::mpeg2::{generate_mpeg2_clip, Mpeg2ClipSpec, VideoAspect};
    fn execute(app: &mut App, canvas: &mut Canvas) {
        app.action("op:execute").unwrap();
        let deadline = Instant::now() + Duration::from_secs(20);
        while app.operation.running {
            assert!(Instant::now() < deadline, "{}", app.operation.result);
            thread::sleep(Duration::from_millis(5));
            app.draw(canvas);
        }
    }
    #[test]
    fn typed_operations_share_the_catalog_and_compose_media_steps() {
        let _lock = crate::overrides::test_env_lock();
        let _data = crate::overrides::TestDataDir::new("typed-operations");
        let mut app = App::new(start(true));
        let mut canvas = Canvas::new(1200, 750);
        app.action("operations_page").unwrap();
        for &(name, _, _) in crate::settings_registry::OPERATIONS {
            assert!(operation_names().contains(&name), "{name}");
            app.action(&format!("op:kind:{name}")).unwrap();
            app.draw(&mut canvas);
            assert!(app.hits.iter().any(|h| h.action == "op:execute"), "{name}");
            assert!(!app.hits.iter().any(|h| h.action == "op:field:extra"));
        }
        app.action("op:kind:time_remap").unwrap();
        app.action("op:list:speed_points").unwrap();
        for (time, speed) in [("0", "1"), ("1", "0.5")] {
            for (key, value) in [("at_seconds", time), ("speed", speed)] {
                app.action(&format!("op:cell:{key}")).unwrap();
                app.input(value);
            }
            app.action("op:row").unwrap();
        }
        app.action("op:row-close").unwrap();
        app.action("op:field:refinements").unwrap();
        app.input("12");
        app.action("op:step").unwrap();
        app.action("op:kind:render_queue").unwrap();
        let payload: OperationValue =
            serde_json::from_str(&app.operation.payload().unwrap()).unwrap();
        assert_eq!(payload["steps"][0]["refinements"], 12);
        assert_eq!(payload["steps"][0]["speed_points"][1]["speed"], 0.5);
        app.action("op:kind:hotkey_macros").unwrap();
        app.action("op:choice:shortcut:scene").unwrap();
        app.action("op:field:stroke").unwrap();
        app.input("Ctrl+S");
        app.action("op:field:scene").unwrap();
        app.input("Stage");
        let payload: OperationValue =
            serde_json::from_str(&app.operation.payload().unwrap()).unwrap();
        assert_eq!(payload["bindings"]["Ctrl+S"]["scene"], "Stage");
    }

    #[test]
    fn operations_render_with_live_settings_and_preview_the_written_movie() {
        let _lock = crate::overrides::test_env_lock();
        let data = crate::overrides::TestDataDir::new("operations");
        let mut app = App::new(start(true));
        let mut canvas = Canvas::new(1200, 750);
        app.draw(&mut canvas);
        assert!(app.hits.iter().any(|h| h.action == "operations_page"));
        app.action("operations_page").unwrap();
        app.draw(&mut canvas);
        for control in [
            "op:action:send",
            "op:action:listen",
            "op:role:rendezvous",
            "op:kind:render_queue",
        ] {
            assert!(app.hits.iter().any(|h| h.action == control));
        }
        app.action("op:action:listen").unwrap();
        assert_eq!(app.operation.role, "listener");
        app.action("op:kind:render_queue").unwrap();
        let source = data.path.join("movie.m2v");
        let output = data.path.join("movie.mp4");
        fs::write(
            &source,
            generate_mpeg2_clip(&Mpeg2ClipSpec {
                width: 64,
                height: 32,
                aspect: VideoAspect::Ratio4x3,
                frame_count: 3,
                telecined: false,
                letterboxed: false,
                luma_level: 100,
            }),
        )
        .unwrap();
        let settings = data.path.join("studio.json");
        fs::write(&settings, "{broken").unwrap();
        for (key, value) in [
            ("source", source.to_str().unwrap()),
            ("output", output.to_str().unwrap()),
            ("workers", "1"),
        ] {
            app.action(&format!("op:field:{key}")).unwrap();
            app.input(value);
        }
        execute(&mut app, &mut canvas);
        assert!(
            app.operation.result.contains("studio.json"),
            "{}",
            app.operation.result
        );
        assert!(!output.exists());
        fs::write(&settings, r#"{"overrides":{"render.workers":2}}"#).unwrap();
        execute(&mut app, &mut canvas);
        let job: OperationValue =
            serde_json::from_str(&app.operation.result).expect(&app.operation.result);
        assert_eq!(job["workers"], 2);
        assert_eq!(job["frames"], 3);
        let tracks = crate::media_pipeline::mp4::read_tracks(&output).unwrap();
        assert!(tracks.iter().any(|t| t.is_video() && t.sizes.len() == 3));
        assert!(app.hits.iter().any(|h| h.action == "op:preview"));
        app.action("op:preview").unwrap();
        let deadline = Instant::now() + Duration::from_secs(10);
        while app.viewport.stats().published == 0 {
            app.poll();
            assert!(
                app.prev_error.is_empty() && Instant::now() < deadline,
                "Preview failed {}",
                app.prev_error
            );
            thread::sleep(Duration::from_millis(5));
        }
        app.action("close").unwrap();
        assert!(app.page == Page::Operations);
        let listen = std::net::UdpSocket::bind("127.0.0.1:0")
            .unwrap()
            .local_addr()
            .unwrap()
            .to_string();
        let received = data.path.join("received.m2v");
        let request = serde_json::json!({"action":"listen","bind":listen,"output":received,"timeout_ms":5000});
        let receiver = thread::spawn(move || crate::stream::operation(&request));
        app.action("op:kind:transport_srt").unwrap();
        app.action("op:field:peer").unwrap();
        app.input(&listen);
        app.action("op:field:timeout_ms").unwrap();
        app.input("5000");
        thread::sleep(Duration::from_millis(80));
        execute(&mut app, &mut canvas);
        let sent: OperationValue =
            serde_json::from_str(&app.operation.result).expect(&app.operation.result);
        assert!(sent["packet_count"].as_u64().unwrap() > 0);
        assert_eq!(sent["bytes"], receiver.join().unwrap().unwrap()["bytes"]);
        assert_eq!(fs::read(received).unwrap(), fs::read(source).unwrap());
    }
}
