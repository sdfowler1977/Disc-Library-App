// Live Compositor, Chroma Key, and Transitions workspace inside the window.
//
// Controls are bound directly to `CompositorSurface` and its `.dzv3`
// declaration (`widget.disc-library.compositor.dzv3`), and every preview or
// render action executes the real compositor engine on real media files.

use crate::dazzle_compositor_widgets::{
    compositor_declaration, CompositorSurface, DIRECTIONS, KEY_MODES, LAYOUTS, TRANSITIONS,
};
use serde_json::{json, Value as CompositorValue};
use std::path::Path;

const COMPOSITOR_EASINGS: [&str; 6] = [
    "linear",
    "quadratic_in",
    "quadratic_out",
    "quadratic_in_out",
    "cubic_in_out",
    "sine_in_out",
];

const COMPOSITOR_LAYERS_PER_PAGE: usize = 3;

#[derive(Clone, Copy, PartialEq, Eq)]
enum CompositorMode {
    Composite,
    Transition,
}

struct CompositorPreview {
    width: u32,
    height: u32,
    rgba: Vec<u8>,
}

enum CompositorJobResult {
    Preview(CompositorPreview),
    Rendered {
        report: CompositorValue,
        preview: Option<CompositorPreview>,
    },
}

struct CompositorPanel {
    surface: CompositorSurface,
    mode: CompositorMode,
    layer_id_draft: String,
    layer_source_draft: String,
    selected_layer: usize,
    layers_page: usize,
    width_text: String,
    height_text: String,
    fps_text: String,
    key_colour_text: String,
    similarity_text: String,
    smoothness_text: String,
    spill_text: String,
    border_text: String,
    shadow_text: String,
    duration_text: String,
    editing: String,
    preview: Option<CompositorPreview>,
    last_output: Option<PathBuf>,
    previewing: bool,
    message: String,
    running: bool,
    receiver: Option<Receiver<Result<CompositorJobResult, String>>>,
}

impl Default for CompositorPanel {
    fn default() -> Self {
        let surface = CompositorSurface::new();
        let (w, h, fps) = surface.canvas();
        Self {
            key_colour_text: surface.key_colour().to_string(),
            similarity_text: format!("{:.2}", surface.similarity()),
            smoothness_text: format!("{:.2}", surface.smoothness()),
            spill_text: format!("{:.2}", surface.spill()),
            border_text: format!("{:.0}", surface.border_width()),
            shadow_text: format!("{:.2}", surface.shadow_opacity()),
            duration_text: surface.duration_ms().to_string(),
            width_text: w.to_string(),
            height_text: h.to_string(),
            fps_text: fps.to_string(),
            surface,
            mode: CompositorMode::Composite,
            layer_id_draft: "subject".to_string(),
            layer_source_draft: String::new(),
            selected_layer: 0,
            layers_page: 0,
            editing: String::new(),
            preview: None,
            last_output: None,
            previewing: false,
            message: "Add layers or transition clips, adjust controls, then Preview or Render."
                .to_string(),
            running: false,
            receiver: None,
        }
    }
}

impl CompositorPanel {
    fn sync_canvas_fields(&mut self) -> R<()> {
        let width: u32 = self
            .width_text
            .trim()
            .parse()
            .map_err(|_| "Canvas width must be a positive integer".to_string())?;
        let height: u32 = self
            .height_text
            .trim()
            .parse()
            .map_err(|_| "Canvas height must be a positive integer".to_string())?;
        let fps: u32 = self
            .fps_text
            .trim()
            .parse()
            .map_err(|_| "Frame rate must be a positive integer".to_string())?;
        if width < 16 || height < 16 || width % 2 != 0 || height % 2 != 0 {
            return Err(format!(
                "Canvas dimensions {width}x{height} must be even and at least 16x16"
            ));
        }
        if fps == 0 {
            return Err("Frame rate must be at least 1".to_string());
        }
        self.surface.set_canvas(width, height, fps);
        Ok(())
    }

    fn apply_numeric_field(&mut self, field: &str, raw: &str) -> R<()> {
        let value: f64 = raw
            .trim()
            .parse()
            .map_err(|_| format!("Invalid number for {field}"))?;
        let args = json!({"field": field, "value": value}).to_string();
        self.surface.run("set_field", Some(&args))?;
        match field {
            "key_similarity" => self.similarity_text = format!("{:.2}", self.surface.similarity()),
            "key_smoothness" => self.smoothness_text = format!("{:.2}", self.surface.smoothness()),
            "key_spill" => self.spill_text = format!("{:.2}", self.surface.spill()),
            "border_width" => self.border_text = format!("{:.0}", self.surface.border_width()),
            "shadow_opacity" => self.shadow_text = format!("{:.2}", self.surface.shadow_opacity()),
            "transition_duration" => self.duration_text = self.surface.duration_ms().to_string(),
            _ => {}
        }
        Ok(())
    }

    fn commit_active_edit(&mut self) -> R<()> {
        let field = self.editing.clone();
        match field.as_str() {
            "key_colour" => {
                let args = json!({"colour": self.key_colour_text.trim()}).to_string();
                self.surface.run("set_key_colour", Some(&args))?;
            }
            "key_similarity" => {
                let raw = self.similarity_text.clone();
                self.apply_numeric_field("key_similarity", &raw)?;
            }
            "key_smoothness" => {
                let raw = self.smoothness_text.clone();
                self.apply_numeric_field("key_smoothness", &raw)?;
            }
            "key_spill" => {
                let raw = self.spill_text.clone();
                self.apply_numeric_field("key_spill", &raw)?;
            }
            "border_width" => {
                let raw = self.border_text.clone();
                self.apply_numeric_field("border_width", &raw)?;
            }
            "shadow_opacity" => {
                let raw = self.shadow_text.clone();
                self.apply_numeric_field("shadow_opacity", &raw)?;
            }
            "transition_duration" => {
                let raw = self.duration_text.clone();
                self.apply_numeric_field("transition_duration", &raw)?;
            }
            "width" | "height" | "fps" => {
                self.sync_canvas_fields()?;
            }
            _ => {}
        }
        Ok(())
    }

    fn step_field(&mut self, field: &str, delta: f64) -> R<()> {
        let current = match field {
            "key_similarity" => f64::from(self.surface.similarity()),
            "key_smoothness" => f64::from(self.surface.smoothness()),
            "key_spill" => f64::from(self.surface.spill()),
            "border_width" => f64::from(self.surface.border_width()),
            "shadow_opacity" => f64::from(self.surface.shadow_opacity()),
            "transition_duration" => f64::from(self.surface.duration_ms()),
            other => return Err(format!("Unknown compositor field '{other}'")),
        };
        let next = match field {
            "border_width" => (current + delta).max(0.0),
            "transition_duration" => (current + delta).max(1.0),
            _ => (current + delta).clamp(0.0, 1.0),
        };
        let args = json!({"field": field, "value": next}).to_string();
        self.surface.run("set_field", Some(&args))?;
        match field {
            "key_similarity" => self.similarity_text = format!("{:.2}", self.surface.similarity()),
            "key_smoothness" => self.smoothness_text = format!("{:.2}", self.surface.smoothness()),
            "key_spill" => self.spill_text = format!("{:.2}", self.surface.spill()),
            "border_width" => self.border_text = format!("{:.0}", self.surface.border_width()),
            "shadow_opacity" => self.shadow_text = format!("{:.2}", self.surface.shadow_opacity()),
            "transition_duration" => self.duration_text = self.surface.duration_ms().to_string(),
            _ => {}
        }
        Ok(())
    }

    fn field_value(&self, name: &str) -> String {
        match name {
            "background" => self.surface.background().to_string(),
            "layer_id" => self.layer_id_draft.clone(),
            "layer_source" => self.layer_source_draft.clone(),
            "first" => self.surface.first().to_string(),
            "second" => self.surface.second().to_string(),
            "output" => self.surface.output().to_string(),
            "width" => self.width_text.clone(),
            "height" => self.height_text.clone(),
            "fps" => self.fps_text.clone(),
            "key_colour" => self.key_colour_text.clone(),
            "key_similarity" => self.similarity_text.clone(),
            "key_smoothness" => self.smoothness_text.clone(),
            "key_spill" => self.spill_text.clone(),
            "border_width" => self.border_text.clone(),
            "shadow_opacity" => self.shadow_text.clone(),
            "transition_duration" => self.duration_text.clone(),
            _ => String::new(),
        }
    }

    fn input(&mut self, s: &str) {
        let mut edit_target = self.field_value(&self.editing);
        for ch in s.chars() {
            if ch == '\u{8}' {
                edit_target.pop();
            } else if !ch.is_control() {
                edit_target.push(ch);
            }
        }
        match self.editing.as_str() {
            "background" => self.surface.set_background(&edit_target),
            "layer_id" => self.layer_id_draft = edit_target,
            "layer_source" => self.layer_source_draft = edit_target,
            "first" => self.surface.set_first(&edit_target),
            "second" => self.surface.set_second(&edit_target),
            "output" => {
                let args = json!({"path": edit_target}).to_string();
                let _ = self.surface.run("set_output_path", Some(&args));
            }
            "width" => self.width_text = edit_target,
            "height" => self.height_text = edit_target,
            "fps" => self.fps_text = edit_target,
            "key_colour" => {
                self.key_colour_text = edit_target.clone();
                let args = json!({"colour": edit_target.trim()}).to_string();
                let _ = self.surface.run("set_key_colour", Some(&args));
            }
            "key_similarity" => {
                self.similarity_text = edit_target.clone();
                let _ = self.apply_numeric_field("key_similarity", &edit_target);
            }
            "key_smoothness" => {
                self.smoothness_text = edit_target.clone();
                let _ = self.apply_numeric_field("key_smoothness", &edit_target);
            }
            "key_spill" => {
                self.spill_text = edit_target.clone();
                let _ = self.apply_numeric_field("key_spill", &edit_target);
            }
            "border_width" => {
                self.border_text = edit_target.clone();
                let _ = self.apply_numeric_field("border_width", &edit_target);
            }
            "shadow_opacity" => {
                self.shadow_text = edit_target.clone();
                let _ = self.apply_numeric_field("shadow_opacity", &edit_target);
            }
            "transition_duration" => {
                self.duration_text = edit_target.clone();
                let _ = self.apply_numeric_field("transition_duration", &edit_target);
            }
            _ => {}
        }
    }
}

impl App {
    fn poll_compositor(&mut self) -> bool {
        let Some(rx) = &self.compositor.receiver else {
            return false;
        };
        let Ok(result) = rx.try_recv() else {
            return false;
        };
        self.compositor.receiver = None;
        self.compositor.running = false;
        match result {
            Ok(CompositorJobResult::Preview(frame)) => {
                self.compositor.message =
                    format!("Preview ready ({}x{}).", frame.width, frame.height);
                self.compositor.preview = Some(frame);
            }
            Ok(CompositorJobResult::Rendered { report, preview }) => {
                let output = report["output"].as_str().unwrap_or_default().to_string();
                let frames = report["frames"].as_u64().unwrap_or(0);
                let width = report["width"].as_u64().unwrap_or(0);
                let height = report["height"].as_u64().unwrap_or(0);
                let audio_count = report["audio"].as_array().map_or(0, Vec::len);
                self.compositor.surface.set_report(report);
                self.compositor.last_output = if output.is_empty() {
                    None
                } else {
                    Some(PathBuf::from(&output))
                };
                if let Some(frame) = preview {
                    self.compositor.preview = Some(frame);
                }
                self.compositor.message = format!(
                    "Rendered {frames} frames ({width}x{}, {audio_count} audio) to {output}",
                    height
                );
                self.status = self.compositor.message.clone();
            }
            Err(error) => {
                self.compositor.message = format!("Error: {error}");
                self.status = self.compositor.message.clone();
            }
        }
        true
    }

    fn compositor_input(&mut self, s: &str) {
        self.compositor.input(s);
    }

    fn launch_compositor_preview(&mut self) -> R<()> {
        if self.compositor.running {
            return Err("A compositor task is already running".into());
        }
        self.compositor.commit_active_edit()?;
        self.compositor.sync_canvas_fields()?;
        let request = match self.compositor.mode {
            CompositorMode::Composite => self.compositor.surface.preview_plan_request()?,
            CompositorMode::Transition => self.compositor.surface.preview_change_request()?,
        };
        let (tx, rx) = mpsc::channel();
        self.compositor.receiver = Some(rx);
        self.compositor.running = true;
        self.compositor.message = "Rendering live preview...".to_string();
        thread::spawn(move || {
            let outcome = crate::compositor::preview_frame(&request).map(|(width, height, rgba)| {
                CompositorJobResult::Preview(CompositorPreview {
                    width,
                    height,
                    rgba,
                })
            });
            let _ = tx.send(outcome);
        });
        Ok(())
    }

    fn launch_compositor_render(&mut self, command: &str) -> R<()> {
        if self.compositor.running {
            return Err("A compositor task is already running".into());
        }
        self.compositor.commit_active_edit()?;
        self.compositor.sync_canvas_fields()?;
        let (op_name, request, preview_req) = if command == "apply_change"
            || (command == "render" && self.compositor.mode == CompositorMode::Transition)
        {
            (
                "transition",
                self.compositor.surface.change_request()?,
                self.compositor.surface.preview_change_request()?,
            )
        } else {
            (
                "composite",
                self.compositor.surface.plan_request()?,
                self.compositor.surface.preview_plan_request()?,
            )
        };
        let output_path = request["output"].as_str().unwrap_or_default();
        crate::compositor::OutputContainer::from_path(Path::new(output_path))?;
        let (tx, rx) = mpsc::channel();
        self.compositor.receiver = Some(rx);
        self.compositor.running = true;
        self.compositor.message = format!("Running compositor {command}...");
        let op = op_name.to_string();
        thread::spawn(move || {
            let outcome = crate::compositor::operation(&op, &request).map(|report| {
                let preview = crate::compositor::preview_frame(&preview_req)
                    .ok()
                    .map(|(width, height, rgba)| CompositorPreview {
                        width,
                        height,
                        rgba,
                    });
                CompositorJobResult::Rendered { report, preview }
            });
            let _ = tx.send(outcome);
        });
        Ok(())
    }

    fn compositor_action(&mut self, key: &str) -> R<()> {
        if key == "comp:page" {
            self.page = Page::Compositor;
            self.compositor.editing.clear();
            return Ok(());
        }
        if key == "comp:back" {
            self.page = Page::Operations;
            self.compositor.editing.clear();
            return Ok(());
        }
        if key == "comp:mode:composite" {
            self.compositor.mode = CompositorMode::Composite;
            return Ok(());
        }
        if key == "comp:mode:transition" {
            self.compositor.mode = CompositorMode::Transition;
            return Ok(());
        }
        if let Some(field) = key.strip_prefix("comp:field:") {
            let _ = self.compositor.commit_active_edit();
            self.compositor.editing = field.to_owned();
            return Ok(());
        }
        if let Some(target) = key.strip_prefix("comp:pick:") {
            if let Some(path) = pick(self.win, false, "Choose media file") {
                let text = path.to_string_lossy().into_owned();
                match target {
                    "background" => self.compositor.surface.set_background(&text),
                    "layer_source" => self.compositor.layer_source_draft = text,
                    "first" => self.compositor.surface.set_first(&text),
                    "second" => self.compositor.surface.set_second(&text),
                    "output" => {
                        let args = json!({"path": text}).to_string();
                        self.compositor.surface.run("set_output_path", Some(&args))?;
                    }
                    _ => {}
                }
            }
            return Ok(());
        }
        if key == "comp:layer_add" {
            let source = self.compositor.layer_source_draft.trim().to_string();
            if source.is_empty() {
                self.compositor.message = "Enter or browse a layer source first.".to_string();
                return Ok(());
            }
            let id = {
                let raw = self.compositor.layer_id_draft.trim();
                if raw.is_empty() {
                    format!("layer{}", self.compositor.surface.layers().len() + 1)
                } else {
                    raw.to_string()
                }
            };
            self.compositor.surface.add_layer(&id, &source);
            self.compositor.selected_layer = self.compositor.surface.layers().len().saturating_sub(1);
            self.compositor.layers_page =
                self.compositor.selected_layer / COMPOSITOR_LAYERS_PER_PAGE;
            self.compositor.layer_source_draft.clear();
            self.compositor.layer_id_draft =
                format!("layer{}", self.compositor.surface.layers().len() + 1);
            self.compositor.message = format!("Added layer '{id}'.");
            return Ok(());
        }
        if let Some(raw_idx) = key.strip_prefix("comp:layer_select:") {
            let idx = raw_idx.parse::<usize>().map_err(|_| "Invalid layer index")?;
            if idx < self.compositor.surface.layers().len() {
                self.compositor.selected_layer = idx;
            }
            return Ok(());
        }
        if key == "comp:layer_up" {
            let i = self.compositor.selected_layer;
            if i > 0 && i < self.compositor.surface.layers().len() {
                self.compositor.surface.swap_layers(i, i - 1);
                self.compositor.selected_layer = i - 1;
                self.compositor.layers_page =
                    self.compositor.selected_layer / COMPOSITOR_LAYERS_PER_PAGE;
            }
            return Ok(());
        }
        if key == "comp:layer_down" {
            let i = self.compositor.selected_layer;
            if i + 1 < self.compositor.surface.layers().len() {
                self.compositor.surface.swap_layers(i, i + 1);
                self.compositor.selected_layer = i + 1;
                self.compositor.layers_page =
                    self.compositor.selected_layer / COMPOSITOR_LAYERS_PER_PAGE;
            }
            return Ok(());
        }
        if key == "comp:layer_remove" {
            let i = self.compositor.selected_layer;
            if i < self.compositor.surface.layers().len() {
                self.compositor.surface.remove_layer(i);
                let len = self.compositor.surface.layers().len();
                self.compositor.selected_layer = i.min(len.saturating_sub(1));
                self.compositor.layers_page =
                    self.compositor.selected_layer / COMPOSITOR_LAYERS_PER_PAGE;
            }
            return Ok(());
        }
        if key == "comp:layers_prev" {
            self.compositor.layers_page = self.compositor.layers_page.saturating_sub(1);
            return Ok(());
        }
        if key == "comp:layers_next" {
            let pages = self
                .compositor
                .surface
                .layers()
                .len()
                .div_ceil(COMPOSITOR_LAYERS_PER_PAGE)
                .max(1);
            if self.compositor.layers_page + 1 < pages {
                self.compositor.layers_page += 1;
            }
            return Ok(());
        }
        if let Some(mode) = key.strip_prefix("comp:key_mode:") {
            let args = json!({"mode": mode}).to_string();
            self.compositor.surface.run("select_key_mode", Some(&args))?;
            return Ok(());
        }
        if let Some(colour) = key.strip_prefix("comp:key_colour:") {
            let args = json!({"colour": colour}).to_string();
            self.compositor.surface.run("set_key_colour", Some(&args))?;
            self.compositor.key_colour_text = colour.to_string();
            return Ok(());
        }
        if let Some(layout) = key.strip_prefix("comp:layout:") {
            let args = json!({"layout": layout}).to_string();
            self.compositor.surface.run("select_layout", Some(&args))?;
            return Ok(());
        }
        if let Some(kind) = key.strip_prefix("comp:transition:") {
            let args = json!({"transition": kind}).to_string();
            self.compositor
                .surface
                .run("select_transition", Some(&args))?;
            return Ok(());
        }
        if let Some(direction) = key.strip_prefix("comp:direction:") {
            let args = json!({"direction": direction}).to_string();
            self.compositor
                .surface
                .run("select_direction", Some(&args))?;
            return Ok(());
        }
        if let Some(easing) = key.strip_prefix("comp:easing:") {
            let args = json!({"easing": easing}).to_string();
            self.compositor.surface.run("select_easing", Some(&args))?;
            return Ok(());
        }
        if let Some(rest) = key.strip_prefix("comp:step:") {
            let (field, dir) = rest.rsplit_once(':').ok_or("Invalid step control")?;
            let step = match field {
                "border_width" => 1.0,
                "transition_duration" => 100.0,
                _ => 0.05,
            };
            let delta = if dir == "+" { step } else { -step };
            self.compositor.step_field(field, delta)?;
            return Ok(());
        }
        if key == "comp:preview" {
            if let Err(error) = self.launch_compositor_preview() {
                self.compositor.message = format!("Error: {error}");
                self.status = self.compositor.message.clone();
            }
            return Ok(());
        }
        if matches!(
            key,
            "comp:render" | "comp:apply_key" | "comp:apply_layout" | "comp:apply_change"
        ) {
            let command = key.strip_prefix("comp:").unwrap_or("render");
            if let Err(error) = self.launch_compositor_render(command) {
                self.compositor.message = format!("Error: {error}");
                self.status = self.compositor.message.clone();
            }
            return Ok(());
        }
        if key == "comp:open_output" {
            if self
                .compositor
                .last_output
                .as_ref()
                .is_some_and(|p| p.is_file())
            {
                self.compositor.previewing = true;
                self.preview();
            }
            return Ok(());
        }
        Err(format!("Unknown compositor action '{key}'"))
    }

    fn draw_comp_field(
        &mut self,
        c: &mut Canvas,
        x: i32,
        y: i32,
        w: i32,
        label: &str,
        field: &str,
        placeholder: &str,
    ) {
        c.txt(x, y, w, label, 12, false, MUTED);
        let value = self.compositor.field_value(field);
        let display = if value.is_empty() {
            placeholder.to_string()
        } else {
            value
        };
        let active = self.compositor.editing == field;
        self.btn(
            c,
            x,
            y + 18,
            w,
            32,
            &format!("comp:field:{field}"),
            &display,
            if active { 2 } else { 0 },
        );
    }

    fn draw_comp_stepper(
        &mut self,
        c: &mut Canvas,
        x: i32,
        y: i32,
        w: i32,
        label: &str,
        field: &str,
    ) {
        c.txt(x, y, w, label, 12, false, MUTED);
        let active = self.compositor.editing == field;
        let value = self.compositor.field_value(field);
        self.btn(c, x, y + 18, 30, 32, &format!("comp:step:{field}:-"), "-", 0);
        self.btn(
            c,
            x + 34,
            y + 18,
            w - 68,
            32,
            &format!("comp:field:{field}"),
            &value,
            if active { 2 } else { 0 },
        );
        self.btn(
            c,
            x + w - 30,
            y + 18,
            30,
            32,
            &format!("comp:step:{field}:+"),
            "+",
            0,
        );
    }

    fn draw_compositor_tab(&mut self, c: &mut Canvas, w: i32, h: i32) {
        self.poll_compositor();
        let decl = compositor_declaration();
        let title = decl.root().text("title").unwrap_or("Compositor");
        let x = 24;
        let width = w - 48;
        let panel_h = h - 148;
        c.panel(x, 88, width, panel_h, 16, PANEL, LINE);

        // Header bar
        c.txt(x + 20, 102, 220, title, 22, true, WHITE);
        self.btn(
            c,
            x + 210,
            100,
            126,
            34,
            "comp:mode:composite",
            "Composite",
            if self.compositor.mode == CompositorMode::Composite {
                2
            } else {
                0
            },
        );
        self.btn(
            c,
            x + 344,
            100,
            126,
            34,
            "comp:mode:transition",
            "Transitions",
            if self.compositor.mode == CompositorMode::Transition {
                2
            } else {
                0
            },
        );
        self.btn(
            c,
            x + width - 356,
            100,
            108,
            34,
            "comp:preview",
            "Preview",
            0,
        );
        self.btn(
            c,
            x + width - 240,
            100,
            108,
            34,
            "comp:render",
            "Render",
            1,
        );
        self.btn(c, x + width - 124, 100, 104, 34, "comp:back", "Back", 0);

        let left_x = x + 20;
        let left_w = (width - 60) / 2;
        let right_x = left_x + left_w + 20;
        let right_w = width - 40 - left_w - 20;
        let mut y = 148;

        match self.compositor.mode {
            CompositorMode::Composite => {
                // Background & Layers
                self.draw_comp_field(
                    c,
                    left_x,
                    y,
                    left_w - 82,
                    "Background (video or still image)",
                    "background",
                    "Optional background path",
                );
                self.btn(
                    c,
                    left_x + left_w - 76,
                    y + 18,
                    76,
                    32,
                    "comp:pick:background",
                    "Browse",
                    0,
                );
                y += 58;

                let id_w = 110;
                self.draw_comp_field(c, left_x, y, id_w, "Layer ID", "layer_id", "subject");
                self.draw_comp_field(
                    c,
                    left_x + id_w + 8,
                    y,
                    left_w - id_w - 170,
                    "Layer Source (MP4, VOB, MKV, PNG, PPM, BMP)",
                    "layer_source",
                    "Path to layer",
                );
                self.btn(
                    c,
                    left_x + left_w - 156,
                    y + 18,
                    72,
                    32,
                    "comp:pick:layer_source",
                    "Browse",
                    0,
                );
                self.btn(
                    c,
                    left_x + left_w - 78,
                    y + 18,
                    78,
                    32,
                    "comp:layer_add",
                    "Add",
                    1,
                );
                y += 58;

                // Layer Stack list (paginated, zero artificial cap)
                let layers_snapshot: Vec<(String, String)> = self
                    .compositor
                    .surface
                    .layers()
                    .iter()
                    .map(|l| (l.id.clone(), l.source.clone()))
                    .collect();
                let total_layers = layers_snapshot.len();
                let total_pages = total_layers.div_ceil(COMPOSITOR_LAYERS_PER_PAGE).max(1);
                let page = self.compositor.layers_page.min(total_pages - 1);
                self.compositor.layers_page = page;
                c.txt(
                    left_x,
                    y,
                    220,
                    &format!("Layers ({total_layers})  Page {}/{total_pages}", page + 1),
                    12,
                    true,
                    SOFT,
                );
                self.btn(c, left_x + left_w - 260, y - 4, 46, 26, "comp:layers_prev", "<", 0);
                self.btn(c, left_x + left_w - 210, y - 4, 46, 26, "comp:layers_next", ">", 0);
                self.btn(c, left_x + left_w - 158, y - 4, 48, 26, "comp:layer_up", "Up", 0);
                self.btn(c, left_x + left_w - 106, y - 4, 50, 26, "comp:layer_down", "Down", 0);
                self.btn(c, left_x + left_w - 52, y - 4, 52, 26, "comp:layer_remove", "Del", 0);
                y += 26;
                if layers_snapshot.is_empty() {
                    c.panel(left_x, y, left_w, 30, 6, FIELD, LINE);
                    c.txt(left_x + 10, y + 6, left_w - 20, "No layer added yet.", 13, false, MUTED);
                    y += 38;
                } else {
                    let start = page * COMPOSITOR_LAYERS_PER_PAGE;
                    for (offset, (id, source)) in layers_snapshot
                        .iter()
                        .skip(start)
                        .take(COMPOSITOR_LAYERS_PER_PAGE)
                        .enumerate()
                    {
                        let idx = start + offset;
                        let selected = idx == self.compositor.selected_layer;
                        let short = Path::new(source)
                            .file_name()
                            .and_then(|n| n.to_str())
                            .unwrap_or(source);
                        self.btn(
                            c,
                            left_x,
                            y,
                            left_w,
                            28,
                            &format!("comp:layer_select:{idx}"),
                            &format!("{}. {}  —  {}", idx + 1, id, short),
                            if selected { 2 } else { 0 },
                        );
                        y += 32;
                    }
                    y += 4;
                }

                // Chroma Key / Luma Key controls
                c.txt(left_x, y, left_w, "Keying", 13, true, WHITE);
                y += 20;
                let mode_w = (left_w - 16) / 3;
                for (i, mode) in KEY_MODES.iter().enumerate() {
                    let label = match *mode {
                        "none" => "No key",
                        "chroma" => "Chroma key",
                        _ => "Luma key",
                    };
                    self.btn(
                        c,
                        left_x + i as i32 * (mode_w + 8),
                        y,
                        mode_w,
                        30,
                        &format!("comp:key_mode:{mode}"),
                        label,
                        if self.compositor.surface.key_mode() == *mode {
                            2
                        } else {
                            0
                        },
                    );
                }
                y += 38;

                let colour_w = left_w - 216;
                self.draw_comp_field(
                    c,
                    left_x,
                    y,
                    colour_w,
                    "Key Colour (name or #RRGGBB)",
                    "key_colour",
                    "green",
                );
                for (i, (preset, label)) in
                    [("green", "Green"), ("blue", "Blue"), ("magenta", "Magenta")]
                        .iter()
                        .enumerate()
                {
                    self.btn(
                        c,
                        left_x + colour_w + 8 + i as i32 * 70,
                        y + 18,
                        66,
                        32,
                        &format!("comp:key_colour:{preset}"),
                        label,
                        if self
                            .compositor
                            .surface
                            .key_colour()
                            .eq_ignore_ascii_case(preset)
                        {
                            2
                        } else {
                            0
                        },
                    );
                }
                y += 58;

                let third = (left_w - 16) / 3;
                self.draw_comp_stepper(
                    c,
                    left_x,
                    y,
                    third,
                    "Threshold / Similarity",
                    "key_similarity",
                );
                self.draw_comp_stepper(
                    c,
                    left_x + third + 8,
                    y,
                    third,
                    "Smoothness",
                    "key_smoothness",
                );
                self.draw_comp_stepper(
                    c,
                    left_x + (third + 8) * 2,
                    y,
                    third,
                    "Spill Suppression",
                    "key_spill",
                );
                y += 58;

                // Layout & Finish controls
                c.txt(left_x, y, left_w, "Layout & Finish", 13, true, WHITE);
                y += 20;
                let lay_w = (left_w - 24) / 4;
                for (i, layout) in LAYOUTS.iter().enumerate() {
                    let label = match *layout {
                        "custom" => "Custom",
                        "side_by_side" => "Side by side",
                        "top_bottom" => "Top bottom",
                        _ => "Grid 2x2",
                    };
                    self.btn(
                        c,
                        left_x + i as i32 * (lay_w + 8),
                        y,
                        lay_w,
                        30,
                        &format!("comp:layout:{layout}"),
                        label,
                        if self.compositor.surface.layout() == *layout {
                            2
                        } else {
                            0
                        },
                    );
                }
                y += 38;
                let half = (left_w - 8) / 2;
                self.draw_comp_stepper(c, left_x, y, half, "Border Width (px)", "border_width");
                self.draw_comp_stepper(
                    c,
                    left_x + half + 8,
                    y,
                    half,
                    "Shadow Opacity",
                    "shadow_opacity",
                );
            }
            CompositorMode::Transition => {
                self.draw_comp_field(
                    c,
                    left_x,
                    y,
                    left_w - 82,
                    "First Clip (video or still image)",
                    "first",
                    "Path to first clip",
                );
                self.btn(
                    c,
                    left_x + left_w - 76,
                    y + 18,
                    76,
                    32,
                    "comp:pick:first",
                    "Browse",
                    0,
                );
                y += 58;
                self.draw_comp_field(
                    c,
                    left_x,
                    y,
                    left_w - 82,
                    "Second Clip (video or still image)",
                    "second",
                    "Path to second clip",
                );
                self.btn(
                    c,
                    left_x + left_w - 76,
                    y + 18,
                    76,
                    32,
                    "comp:pick:second",
                    "Browse",
                    0,
                );
                y += 62;

                c.txt(left_x, y, left_w, "Transition Type", 13, true, WHITE);
                y += 22;
                let tw = (left_w - 24) / 4;
                for (i, kind) in TRANSITIONS.iter().enumerate() {
                    let col = (i % 4) as i32;
                    let row = (i / 4) as i32;
                    let label = match *kind {
                        "cross_dissolve" => "Dissolve",
                        "dip_to_black" => "Dip black",
                        "dip_to_white" => "Dip white",
                        "wipe" => "Wipe",
                        "slide" => "Slide",
                        "push" => "Push",
                        _ => "Iris",
                    };
                    self.btn(
                        c,
                        left_x + col * (tw + 8),
                        y + row * 38,
                        tw,
                        32,
                        &format!("comp:transition:{kind}"),
                        label,
                        if self.compositor.surface.transition() == *kind {
                            2
                        } else {
                            0
                        },
                    );
                }
                y += 86;

                c.txt(left_x, y, left_w, "Direction", 13, true, WHITE);
                y += 22;
                let dw = (left_w - 24) / 4;
                for (i, dir) in DIRECTIONS.iter().enumerate() {
                    let label = match *dir {
                        "left" => "Left",
                        "right" => "Right",
                        "up" => "Up",
                        _ => "Down",
                    };
                    self.btn(
                        c,
                        left_x + i as i32 * (dw + 8),
                        y,
                        dw,
                        32,
                        &format!("comp:direction:{dir}"),
                        label,
                        if self.compositor.surface.direction() == *dir {
                            2
                        } else {
                            0
                        },
                    );
                }
                y += 44;

                self.draw_comp_stepper(
                    c,
                    left_x,
                    y,
                    left_w / 2,
                    "Transition Duration (ms)",
                    "transition_duration",
                );
                y += 62;

                c.txt(left_x, y, left_w, "Easing", 13, true, WHITE);
                y += 22;
                let ew = (left_w - 16) / 3;
                for (i, easing) in COMPOSITOR_EASINGS.iter().enumerate() {
                    let col = (i % 3) as i32;
                    let row = (i / 3) as i32;
                    let label = easing.replace('_', " ");
                    self.btn(
                        c,
                        left_x + col * (ew + 8),
                        y + row * 38,
                        ew,
                        32,
                        &format!("comp:easing:{easing}"),
                        &label,
                        if self.compositor.surface.easing() == *easing {
                            2
                        } else {
                            0
                        },
                    );
                }
            }
        }

        // Right column: Live Preview Viewport + Output + Declared Actions + Status
        let mut ry = 148;
        c.txt(right_x, ry, right_w, "Live Preview", 13, true, WHITE);
        ry += 20;
        let preview_h = 260;
        c.panel(right_x, ry, right_w, preview_h, 10, DARK, LINE);
        if let Some(frame) = &self.compositor.preview {
            let max_w = c.px(right_w - 16).max(1) as f64;
            let max_h = c.px(preview_h - 16).max(1) as f64;
            let scale = (max_w / f64::from(frame.width.max(1)))
                .min(max_h / f64::from(frame.height.max(1)));
            let dw = ((f64::from(frame.width) * scale).round() as usize).max(1);
            let dh = ((f64::from(frame.height) * scale).round() as usize).max(1);
            let box_left = c.px(right_x + 8).max(0) as usize;
            let box_top = c.px(ry + 8).max(0) as usize;
            let left = box_left + (c.px(right_w - 16).max(0) as usize).saturating_sub(dw) / 2;
            let top = box_top + (c.px(preview_h - 16).max(0) as usize).saturating_sub(dh) / 2;
            let stride = c.w as usize;
            let pixels = c.data();
            let fw = frame.width as usize;
            let fh = frame.height as usize;
            for py in 0..dh {
                let sy = (py * fh) / dh;
                for px in 0..dw {
                    let sx = (px * fw) / dw;
                    let src = (sy * fw + sx) * 4;
                    if src + 3 <= frame.rgba.len() {
                        let rgb = &frame.rgba[src..src + 3];
                        if let Some(dst) = pixels.get_mut((top + py) * stride + left + px) {
                            *dst = u32::from_be_bytes([0, rgb[0], rgb[1], rgb[2]]);
                        }
                    }
                }
            }
        } else {
            c.center(
                right_x + 12,
                ry + preview_h / 2 - 14,
                right_w - 24,
                28,
                "Choose sources and select Preview to inspect the composited frame.",
                13,
                false,
                MUTED,
            );
        }
        ry += preview_h + 14;

        let dim_w = (right_w - 16) / 3;
        self.draw_comp_field(c, right_x, ry, dim_w, "Width", "width", "640");
        self.draw_comp_field(
            c,
            right_x + dim_w + 8,
            ry,
            dim_w,
            "Height",
            "height",
            "360",
        );
        self.draw_comp_field(c, right_x + (dim_w + 8) * 2, ry, dim_w, "FPS", "fps", "25");
        ry += 58;

        self.draw_comp_field(
            c,
            right_x,
            ry,
            right_w - 82,
            "Output File (.mp4, .mkv, .mov)",
            "output",
            "Path to output (.mp4, .mkv, .mov)",
        );
        self.btn(
            c,
            right_x + right_w - 76,
            ry + 18,
            76,
            32,
            "comp:pick:output",
            "Browse",
            0,
        );
        ry += 60;

        let act_w = (right_w - 24) / 4;
        self.btn(c, right_x, ry, act_w, 34, "comp:apply_key", "Apply Key", 0);
        self.btn(
            c,
            right_x + act_w + 8,
            ry,
            act_w,
            34,
            "comp:apply_layout",
            "Apply Layout",
            0,
        );
        self.btn(
            c,
            right_x + (act_w + 8) * 2,
            ry,
            act_w,
            34,
            "comp:apply_change",
            "Apply Change",
            0,
        );
        self.btn(
            c,
            right_x + (act_w + 8) * 3,
            ry,
            act_w,
            34,
            if self.compositor.last_output.is_some() {
                "comp:open_output"
            } else {
                ""
            },
            "Play Output",
            0,
        );
        ry += 44;

        let summary = self
            .compositor
            .surface
            .readouts()
            .into_iter()
            .take(6)
            .map(|(k, v)| format!("{k}={v}"))
            .collect::<Vec<_>>()
            .join("  ·  ");
        c.txt(right_x, ry, right_w, &summary, 12, false, MUTED);
        c.txt(
            right_x,
            ry + 22,
            right_w,
            &self.compositor.message,
            13,
            false,
            if self.compositor.message.starts_with("Error") {
                AMBER
            } else {
                GREEN
            },
        );
    }
}

#[cfg(test)]
mod compositor_ui_tests {
    use super::*;
    use crate::media_pipeline::color;
    use crate::media_pipeline::compute::ComputeTopology;
    use crate::media_pipeline::h264::RealH264Encoder;
    use crate::media_pipeline::mp4::Mp4Writer;
    use crate::media_pipeline::types::{MediaTags, MemoryPolicy};

    fn write_solid_mp4(path: &Path, w: u32, h: u32, frames: u32, paint: impl Fn(u32, u32) -> [u8; 3]) {
        let topology = ComputeTopology::discover(MemoryPolicy::Standard, false);
        let mut encoder = RealH264Encoder::new(w as usize, h as usize, 10, 4_000);
        let mut writer =
            Mp4Writer::create(path, w, h, 10, &MediaTags::default(), &[]).expect("mp4 writer");
        writer.set_video_config(encoder.avcc_record());
        for i in 0..frames {
            let mut rgb = Vec::with_capacity((w * h * 3) as usize);
            for y in 0..h {
                for x in 0..w {
                    rgb.extend_from_slice(&paint(x, y));
                }
            }
            let (y_p, u_p, v_p) = color::rgb24_to_yuv420p(&rgb, w as usize, h as usize).unwrap();
            let (pkt, _) =
                encoder.encode_yuv420p(&topology, &y_p, &u_p, &v_p, u64::from(i) * 100_000, i == 0);
            writer.write_video_sample(&pkt.avcc_sample, pkt.keyframe).unwrap();
        }
        writer.finish().unwrap();
    }

    fn wait_compositor(app: &mut App, canvas: &mut Canvas) {
        let deadline = Instant::now() + Duration::from_secs(30);
        while app.compositor.running {
            assert!(Instant::now() < deadline, "compositor UI job timed out");
            app.poll();
            app.draw(canvas);
            thread::sleep(Duration::from_millis(10));
        }
        app.draw(canvas);
    }

    #[test]
    fn live_compositor_gui_previews_and_renders_real_keyed_and_transition_files() {
        let _lock = crate::overrides::test_env_lock();
        let data = crate::overrides::TestDataDir::new("compositor-gui");
        let subject = data.path.join("subject.mp4");
        let bg = data.path.join("background.mp4");
        let out_mp4 = data.path.join("gui-keyed.mp4");
        let out_mkv = data.path.join("gui-transition.mkv");

        write_solid_mp4(&subject, 64, 64, 4, |x, y| {
            if (20..44).contains(&x) && (20..44).contains(&y) {
                [210, 40, 40]
            } else {
                [0, 255, 0]
            }
        });
        write_solid_mp4(&bg, 64, 64, 4, |_, _| [30, 60, 210]);

        let mut app = App::new(start(true));
        let mut canvas = Canvas::new(1200, 750);
        app.action("operations_page").unwrap();
        app.draw(&mut canvas);
        assert!(
            app.hits.iter().any(|h| h.action == "comp:page"),
            "Operations tab exposes Compositor workspace entry"
        );
        app.action("comp:page").unwrap();
        app.draw(&mut canvas);

        for required_hit in [
            "comp:mode:composite",
            "comp:mode:transition",
            "comp:preview",
            "comp:render",
            "comp:key_mode:chroma",
            "comp:key_colour:green",
            "comp:step:key_similarity:+",
            "comp:step:key_spill:+",
            "comp:layout:side_by_side",
            "comp:layer_add",
        ] {
            assert!(
                app.hits.iter().any(|h| h.action == required_hit),
                "missing compositor control {required_hit}"
            );
        }

        // Configure canvas, background, layer, chroma key, and output via typed GUI controls.
        for (field, value) in [
            ("width", "64"),
            ("height", "64"),
            ("fps", "10"),
            ("background", bg.to_str().unwrap()),
            ("layer_id", "subject"),
            ("layer_source", subject.to_str().unwrap()),
            ("key_similarity", "0.50"),
            ("key_spill", "0.25"),
            ("output", out_mp4.to_str().unwrap()),
        ] {
            app.action(&format!("comp:field:{field}")).unwrap();
            let existing_len = app.compositor.field_value(field).chars().count();
            for _ in 0..existing_len {
                app.input("\u{8}");
            }
            app.input(value);
        }
        app.action("comp:layer_add").unwrap();
        assert_eq!(app.compositor.surface.layers().len(), 1);
        app.action("comp:key_mode:chroma").unwrap();
        app.action("comp:key_colour:green").unwrap();

        // Live preview executes real compositor and populates RGBA pixels on the canvas.
        app.action("comp:preview").unwrap();
        wait_compositor(&mut app, &mut canvas);
        let preview = app
            .compositor
            .preview
            .as_ref()
            .expect("live preview produced pixels");
        assert_eq!((preview.width, preview.height), (64, 64));
        // Corner (2,2) must show blue background; center (32,32) must show red subject.
        let corner = (2 * 64 + 2) * 4;
        let center = (32 * 64 + 32) * 4;
        assert!(
            preview.rgba[corner + 2] > 160 && preview.rgba[corner + 1] < 100,
            "preview corner should be blue background: {:?}",
            &preview.rgba[corner..corner + 4]
        );
        assert!(
            preview.rgba[center] > 160 && preview.rgba[center + 2] < 100,
            "preview center should be red subject: {:?}",
            &preview.rgba[center..center + 4]
        );

        // Render action writes real validated MP4 file.
        app.action("comp:render").unwrap();
        wait_compositor(&mut app, &mut canvas);
        assert!(out_mp4.is_file(), "GUI render produced MP4");
        assert_eq!(
            crate::compositor::validate_output_file(&out_mp4, Some(4)).unwrap(),
            4
        );

        // Switch to Transitions mode, verify transition controls, and render genuine MKV.
        app.action("comp:mode:transition").unwrap();
        app.draw(&mut canvas);
        assert!(app.hits.iter().any(|h| h.action == "comp:transition:wipe"));
        assert!(app
            .hits
            .iter()
            .any(|h| h.action == "comp:step:transition_duration:+"));
        for (field, value) in [
            ("first", subject.to_str().unwrap()),
            ("second", bg.to_str().unwrap()),
            ("transition_duration", "300"),
            ("output", out_mkv.to_str().unwrap()),
        ] {
            app.action(&format!("comp:field:{field}")).unwrap();
            let existing_len = app.compositor.field_value(field).chars().count();
            for _ in 0..existing_len {
                app.input("\u{8}");
            }
            app.input(value);
        }
        app.action("comp:transition:wipe").unwrap();
        app.action("comp:direction:right").unwrap();
        app.action("comp:apply_change").unwrap();
        wait_compositor(&mut app, &mut canvas);
        assert!(out_mkv.is_file(), "GUI transition render produced MKV");
        let mkv_bytes = fs::read(&out_mkv).unwrap();
        assert_eq!(&mkv_bytes[..4], &[0x1A, 0x45, 0xDF, 0xA3]);
        assert!(crate::compositor::validate_output_file(&out_mkv, None).unwrap() > 0);
    }
}
