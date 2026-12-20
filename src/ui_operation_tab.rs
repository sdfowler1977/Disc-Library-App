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
/// The operations the tab offers, in the order the declaration lists them.
fn operation_kinds() -> Vec<&'static str> {
    operation_widget()["operations"]
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(OperationValue::as_str)
        .collect()
}
fn widget_list(kind: &str, key: &str) -> Vec<&'static str> {
    operation_widget()["controls"][kind][key]
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(OperationValue::as_str)
        .collect()
}

/// How one field of an operation carries its value into the request.
///
/// A number is stated as a whole number, an object is stated as JSON and
/// inserted under the field's own name, and a merge is stated as a JSON object
/// whose entries join the request beside the declared fields.
#[derive(Clone, Copy, PartialEq)]
enum FieldKind {
    Text,
    Number,
    Object,
    Merge,
}

/// One field the declaration states for an operation.
struct OperationField<'a> {
    key: &'a str,
    label: &'a str,
    kind: FieldKind,
}

/// The fields one operation states, in the order the declaration lists them.
fn operation_fields(kind: &str) -> Vec<OperationField<'static>> {
    operation_widget()["controls"][kind]["fields"]
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(|field| {
            let key = field["key"].as_str()?;
            let kind = match field["type"].as_str().unwrap_or("text") {
                "number" => FieldKind::Number,
                "object" => FieldKind::Object,
                "merge" => FieldKind::Merge,
                _ => FieldKind::Text,
            };
            Some(OperationField {
                key,
                label: field["label"].as_str().unwrap_or(key),
                kind,
            })
        })
        .collect()
}

struct OperationPanel {
    kind: String,
    action: String,
    role: String,
    /// What was typed into each field, kept across operation switches so a
    /// source named for one operation is still named for the next.
    values: BTreeMap<String, String>,
    editing: String,
    result: String,
    running: bool,
    preview: Option<PathBuf>,
    previewing: bool,
    receiver: Option<Receiver<Result<OperationValue, String>>>,
}
impl Default for OperationPanel {
    fn default() -> Self {
        let mut values = BTreeMap::new();
        for kind in operation_kinds() {
            for field in operation_fields(kind) {
                values.entry(field.key.to_owned()).or_default();
            }
        }
        // The additional input starts as an empty object, which is the request
        // a caller states when it states no additional input.
        values.insert("extra".to_owned(), "{}".to_owned());
        Self {
            kind: "transport_srt".to_owned(),
            action: "send".to_owned(),
            role: "caller".to_owned(),
            values,
            editing: String::new(),
            result: String::new(),
            running: false,
            preview: None,
            previewing: false,
            receiver: None,
        }
    }
}
impl OperationPanel {
    fn value(&self, key: &str) -> &str {
        self.values.get(key).map(String::as_str).unwrap_or("")
    }
    /// Carry the characters a caller typed into the field it last clicked.
    fn input(&mut self, s: &str) {
        if let Some(field) = self.values.get_mut(&self.editing) {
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
        for field in operation_fields(&self.kind) {
            let stated = self.value(field.key);
            if stated.is_empty() {
                continue;
            }
            match field.kind {
                FieldKind::Merge => {
                    let joined = serde_json::from_str::<OperationValue>(stated)
                        .map_err(|e| e.to_string())?;
                    let OperationValue::Object(entries) = joined else {
                        return Err(format!("{} must be a JSON object", field.key));
                    };
                    values.extend(entries);
                }
                FieldKind::Object => {
                    let parsed = serde_json::from_str::<OperationValue>(stated)
                        .map_err(|e| format!("{}: {e}", field.key))?;
                    values.insert(field.key.to_owned(), parsed);
                }
                FieldKind::Number => {
                    values.insert(
                        field.key.to_owned(),
                        OperationValue::Number(
                            stated
                                .parse::<u64>()
                                .map_err(|_| {
                                    format!("{} must be a non-negative integer", field.key)
                                })?
                                .into(),
                        ),
                    );
                }
                FieldKind::Text => {
                    values.insert(field.key.to_owned(), OperationValue::String(stated.to_owned()));
                }
            }
        }
        values.insert("action".to_owned(), OperationValue::String(self.action.clone()));
        if self.kind == "transport_srt" {
            values.insert("role".to_owned(), OperationValue::String(self.role.clone()));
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
            if !operation_kinds().contains(&value) {
                return Err("Unknown operation".into());
            }
            self.operation.kind = value.to_owned();
            self.operation.action = widget_list(value, "actions")
                .first()
                .copied()
                .unwrap_or_default()
                .to_owned();
            if value == "transport_srt" {
                self.operation.role = "caller".to_owned();
            }
            return Ok(());
        }
        if let Some(value) = key.strip_prefix("op:action:") {
            if !widget_list(&self.operation.kind, "actions").contains(&value) {
                return Err("Unknown action".into());
            }
            if self.operation.kind == "transport_srt" {
                let role = match value {
                    "listen" => "listener",
                    "send" => "caller",
                    _ => self.operation.role.as_str(),
                };
                self.operation.role = role.to_owned();
            }
            self.operation.action = value.to_owned();
            return Ok(());
        }
        if let Some(value) = key.strip_prefix("op:role:") {
            if !widget_list(&self.operation.kind, "roles").contains(&value) {
                return Err("Unknown role".into());
            }
            self.operation.role = value.to_owned();
            return Ok(());
        }
        if let Some(value) = key.strip_prefix("op:field:") {
            if !operation_fields(&self.operation.kind)
                .iter()
                .any(|field| field.key == value)
            {
                return Err("Unknown field".into());
            }
            self.operation.editing = value.to_owned();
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
            let name = self.operation.kind.clone();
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
    fn operation_field(&mut self, c: &mut Canvas, x: i32, y: i32, w: i32, field: &OperationField) {
        c.txt(x, y, w, field.label, 14, true, SOFT);
        let active = self.operation.editing == field.key;
        let value = self.operation.value(field.key).to_string();
        self.btn(
            c,
            x,
            y + 22,
            w,
            35,
            &format!("op:field:{}", field.key),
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
                        // The job a run finished last, whether the operation
                        // reports a list of them or the one it ran.
                        let job = v["converted"]
                            .as_array()
                            .into_iter()
                            .flatten()
                            .chain(v["jobs"].as_array().into_iter().flatten())
                            .find(|job| {
                                job["state"] == "done" || job["state"] == "completed"
                            })
                            .or_else(|| {
                                (v["state"] == "done" || v["state"] == "completed")
                                    .then_some(&v)
                            });
                        if let Some(job) = job {
                            self.operation.preview = job["output"]
                                .as_str()
                                .map(PathBuf::from)
                                .filter(|p| {
                                    p.extension()
                                        .is_some_and(|e| e.eq_ignore_ascii_case("mp4"))
                                });
                            let id = match job["id"].as_str() {
                                Some(id) => Some(id.to_owned()),
                                None => job["id"].as_u64().map(|id| id.to_string()),
                            };
                            if let Some(id) = id {
                                self.operation.values.insert("id".to_owned(), id);
                            }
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
        let kinds = operation_kinds();
        let step = ((width - 48) / kinds.len().max(1) as i32).max(120);
        for (i, kind) in kinds.iter().enumerate() {
            let label = operation_widget()["controls"][*kind]["label"]
                .as_str()
                .unwrap_or(kind);
            self.btn(
                c,
                x + 24 + i as i32 * step,
                169,
                step - 8,
                37,
                &format!("op:kind:{kind}"),
                label,
                if self.operation.kind == *kind { 2 } else { 0 },
            );
        }
        let actions = widget_list(&self.operation.kind, "actions");
        let per_row = ((width - 48) / 112).max(1) as usize;
        for (i, a) in actions.iter().enumerate() {
            self.btn(
                c,
                x + 24 + (i % per_row) as i32 * 112,
                216 + (i / per_row) as i32 * 46,
                105,
                36,
                &format!("op:action:{a}"),
                a,
                if self.operation.action == *a { 2 } else { 0 },
            );
        }
        let mut below = 216 + (actions.len().div_ceil(per_row)) as i32 * 46;
        let roles = widget_list(&self.operation.kind, "roles");
        for (i, role) in roles.iter().enumerate() {
            self.btn(
                c,
                x + 24 + i as i32 * 145,
                below,
                138,
                36,
                &format!("op:role:{role}"),
                role,
                if self.operation.role == *role { 2 } else { 0 },
            );
        }
        if !roles.is_empty() {
            below += 54;
        }
        let top = below + if roles.is_empty() { 12 } else { 0 };
        let col = (width - 64) / 3;
        let fields = operation_fields(&self.operation.kind);
        for (i, field) in fields.iter().enumerate() {
            self.operation_field(
                c,
                x + 24 + (i % 3) as i32 * (col + 8),
                top + (i / 3) as i32 * 70,
                col,
                field,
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
    use std::path::Path;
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
            "op:kind:batch_convert",
            "op:kind:ab_compare",
        ] {
            assert!(app.hits.iter().any(|h| h.action == control), "{control}");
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

    /// Write a real movie with the product's own encoders, so a conversion and
    /// a comparison carried out in the tab measure media that was really
    /// encoded rather than a number a caller stated.
    fn movie(path: &Path, luma: u8) {
        use crate::media_pipeline::ac3;
        use crate::media_pipeline::compute::ComputeTopology;
        use crate::media_pipeline::h264::{H264EncoderConfig, RealH264Encoder};
        use crate::media_pipeline::mp4::{AudioTrackSpec, Mp4Writer};
        use crate::media_pipeline::types::MemoryPolicy;
        use crate::media_pipeline::MediaTags;
        let mut encoder = RealH264Encoder::with_config(H264EncoderConfig::new(64, 32, 25, 400));
        let mut writer = Mp4Writer::create(
            path,
            64,
            32,
            25,
            &MediaTags {
                title: "Reference".into(),
                ..MediaTags::default()
            },
            &[],
        )
        .unwrap();
        writer.set_video_config(encoder.avcc_record());
        let sound = writer.add_audio(AudioTrackSpec::ac3("Sound", *b"eng", 48_000, 2));
        writer.set_audio_frame_samples(sound, 1536);
        let frames = ac3::split_syncframes(&ac3::generate_ac3_stream(3, ac3::Ac3Role::Main));
        let topology = ComputeTopology::discover(MemoryPolicy::Standard, false);
        for index in 0..8u64 {
            let luma_plane = vec![luma; 64 * 32];
            let chroma_plane = vec![128u8; 64 * 32 / 4];
            let (sample, _) = encoder.encode_yuv420p(
                &topology,
                &luma_plane,
                &chroma_plane,
                &chroma_plane,
                index * 40_000,
                index == 0,
            );
            writer
                .write_video_sample(&sample.avcc_sample, sample.keyframe)
                .unwrap();
        }
        for frame in frames.frames {
            writer.write_audio_sample(sound, &frame).unwrap();
        }
        writer.finish().unwrap();
    }

    #[test]
    fn the_conversion_tab_carries_a_movie_and_measures_a_real_comparison() {
        let _lock = crate::overrides::test_env_lock();
        let data = crate::overrides::TestDataDir::new("operations-batch");
        let reference = data.path.join("reference.mp4");
        let candidate = data.path.join("candidate.mp4");
        movie(&reference, 64);
        movie(&candidate, 176);
        let mut app = App::new(start(true));
        let mut canvas = Canvas::new(1200, 750);
        app.draw(&mut canvas);
        app.action("operations_page").unwrap();
        app.draw(&mut canvas);
        app.action("op:kind:batch_convert").unwrap();
        assert_eq!(app.operation.action, "status");
        app.draw(&mut canvas);
        for control in [
            "op:action:add",
            "op:action:run",
            "op:action:clear-finished",
            "op:field:source",
            "op:field:target",
            "op:field:output_dir",
        ] {
            assert!(app.hits.iter().any(|h| h.action == control), "{control}");
        }
        assert!(
            !app.hits.iter().any(|h| h.action == "op:action:send"),
            "the transport actions are still drawn"
        );
        let delivery = data.path.join("delivery");
        fs::create_dir_all(&delivery).unwrap();
        for (key, value) in [
            ("source", reference.to_str().unwrap()),
            (
                "target",
                r#"{"format":"mp4","video":{"codec":"h264"},"audio_codec":"ac3","audio_tracks":{"all":true}}"#,
            ),
            ("output_dir", delivery.to_str().unwrap()),
        ] {
            app.action(&format!("op:field:{key}")).unwrap();
            app.input(value);
        }
        app.action("op:action:add").unwrap();
        execute(&mut app, &mut canvas);
        let added: OperationValue =
            serde_json::from_str(&app.operation.result).expect(&app.operation.result);
        assert_eq!(added["job"]["phase"], "queued", "{added}");
        app.action("op:action:run").unwrap();
        execute(&mut app, &mut canvas);
        let run: OperationValue =
            serde_json::from_str(&app.operation.result).expect(&app.operation.result);
        assert_eq!(run["converted"][0]["state"], "done", "{run}");
        let written = PathBuf::from(run["converted"][0]["output"].as_str().unwrap());
        assert_eq!(written.parent(), Some(delivery.as_path()));
        let tracks = crate::media_pipeline::mp4::read_tracks(&written).unwrap();
        assert!(tracks.iter().any(|t| t.is_video() && t.sizes.len() == 8));
        assert!(
            app.hits.iter().any(|h| h.action == "op:preview"),
            "a written movie offers no preview"
        );

        app.action("op:kind:ab_compare").unwrap();
        assert_eq!(app.operation.action, "compare");
        app.draw(&mut canvas);
        for control in [
            "op:action:compare",
            "op:field:reference",
            "op:field:candidate",
            "op:field:window_ms",
        ] {
            assert!(app.hits.iter().any(|h| h.action == control), "{control}");
        }
        for (key, value) in [
            ("reference", reference.to_str().unwrap()),
            ("candidate", candidate.to_str().unwrap()),
            ("window_ms", "100"),
        ] {
            app.action(&format!("op:field:{key}")).unwrap();
            app.input(value);
        }
        execute(&mut app, &mut canvas);
        let measured: OperationValue =
            serde_json::from_str(&app.operation.result).expect(&app.operation.result);
        let metrics = &measured["metrics"];
        let structure = metrics["ssim"].as_f64().expect("a measured structure");
        assert!(structure > 0.0 && structure < 1.0, "{metrics}");
        let ratio = metrics["psnr_db"].as_f64().expect("a measured ratio");
        assert!(ratio.is_finite() && ratio > 0.0, "{metrics}");
        assert_eq!(measured["windows"], 1, "{measured}");
    }
}