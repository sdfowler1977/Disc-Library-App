use serde_json::Value as OperationValue;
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
    extra: String,
    editing: &'static str,
    result: String,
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
            extra: "{}".into(),
            editing: "",
            result: String::new(),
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
            "extra" => &self.extra,
            _ => "",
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
            "extra" => Some(&mut self.extra),
            _ => None,
        }
    }
    fn input(&mut self, s: &str) {
        if let Some(field) = self.field_mut(self.editing) {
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
        let mut values =
            match serde_json::from_str::<OperationValue>(&self.extra).map_err(|e| e.to_string())? {
                OperationValue::Object(v) => v,
                _ => return Err("Additional input must be a JSON object".into()),
            };
        values.insert("action".into(), self.action.into());
        if self.kind == "transport_srt" {
            values.insert("role".into(), self.role.into());
        }
        let network = self.kind == "transport_srt";
        for key in if network {
            &["source", "output", "bind", "peer"][..]
        } else {
            &["source", "output"][..]
        } {
            let v = self.field(key);
            if !v.is_empty() {
                values.insert((*key).into(), v.into());
            }
        }
        for key in if network {
            &["timeout_ms"][..]
        } else {
            &["id", "workers", "bitrate_kbps", "height"][..]
        } {
            let v = self.field(key);
            if !v.is_empty() {
                values.insert(
                    (*key).into(),
                    OperationValue::Number(
                        v.parse::<u64>()
                            .map_err(|_| format!("{key} must be a non-negative integer"))?
                            .into(),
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
        if self.operation.running && key != "operations_page" {
            self.operation.result = "An operation is running".into();
            return Ok(());
        }
        if let Some(value) = key.strip_prefix("op:kind:") {
            self.operation.kind = if value == "transport_srt" {
                "transport_srt"
            } else {
                "render_queue"
            };
            self.operation.action = if value == "transport_srt" {
                self.operation.role = "caller";
                "send"
            } else {
                "render"
            };
            return Ok(());
        }
        if let Some(value) = key.strip_prefix("op:action:") {
            match value {
                "listen" => self.operation.role = "listener",
                "send" => self.operation.role = "caller",
                _ => {}
            }
            self.operation.action = match value {
                "send" => "send",
                "receive" => "receive",
                "listen" => "listen",
                "render" => "render",
                "submit" => "submit",
                "run" => "run",
                "status" => "status",
                "cancel" => "cancel",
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
                "extra" => "extra",
                _ => return Err("Unknown field".into()),
            };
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
            self.operation.receiver = Some(rx);
            self.operation.running = true;
            self.operation.result = "Running…".into();
            thread::spawn(move || {
                let _ = tx.send(crate::engine_cli::gui_operation(&name, &payload));
            });
            return Ok(());
        }
        Err("Unknown operation control".into())
    }
    fn operation_field(&mut self, c: &mut Canvas, x: i32, y: i32, w: i32, key: &str, label: &str) {
        c.txt(x, y, w, label, 14, true, SOFT);
        let active = self.operation.editing == key;
        let value = self.operation.field(key).to_string();
        self.btn(
            c,
            x,
            y + 22,
            w,
            35,
            &format!("op:field:{key}"),
            if value.is_empty() {
                "Click to enter"
            } else {
                &value
            },
            if active { 2 } else { 0 },
        );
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
                        let job = v["jobs"]
                            .as_array()
                            .and_then(|jobs| jobs.iter().find(|j| j["state"] == "completed"))
                            .unwrap_or(&v);
                        if job["state"] == "completed" {
                            self.operation.preview =
                                job["output"].as_str().map(PathBuf::from).filter(|p| {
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
            }
        }
        let x = 24;
        let width = w - 48;
        c.panel(x, 88, width, h - 148, 16, PANEL, LINE);
        c.txt(x + 24, 106, width - 48, "Operations", 24, true, WHITE);
        c.txt(
            x + 24,
            140,
            width - 48,
            "Environment and saved settings override the values entered here. File paths and actions always follow this form.",
            14,
            false,
            SOFT,
        );
        for (i, kind) in ["transport_srt", "render_queue"].iter().enumerate() {
            let label = operation_widget()["controls"][*kind]["label"]
                .as_str()
                .unwrap_or(kind);
            self.btn(
                c,
                x + 24 + i as i32 * 163,
                169,
                155,
                37,
                &format!("op:kind:{kind}"),
                label,
                if self.operation.kind == *kind { 2 } else { 0 },
            );
        }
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
        let fields: &[(&str, &str)] = if self.operation.kind == "transport_srt" {
            &[
                ("source", "Source file"),
                ("output", "Output file"),
                ("peer", "Peer address"),
                ("bind", "Bind address"),
                ("timeout_ms", "Timeout (ms)"),
                ("extra", "Additional JSON input"),
            ]
        } else {
            &[
                ("source", "Source file"),
                ("output", "Output file"),
                ("id", "Queue ID"),
                ("workers", "Workers"),
                ("bitrate_kbps", "Bitrate (kbps)"),
                ("height", "Height"),
                ("extra", "Additional JSON input"),
            ]
        };
        for (i, (key, label)) in fields.iter().enumerate() {
            let row = i / 3;
            let column = i % 3;
            self.operation_field(
                c,
                x + 24 + column as i32 * (col + 8),
                top + row as i32 * 70,
                col,
                key,
                label,
            );
        }
        let submit_y = (top + ((fields.len() + 2) / 3) as i32 * 70 + 10).min(h - 122);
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
        let result_y = submit_y + 52;
        if result_y < h - 64 {
            c.txt(x + 24, result_y, width - 48, "Result", 14, true, WHITE);
            for (line, text) in self
                .operation
                .result
                .lines()
                .take(((h - 68 - result_y - 24) / 20).max(0) as usize)
                .enumerate()
            {
                c.txt(
                    x + 24,
                    result_y + 22 + line as i32 * 20,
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
