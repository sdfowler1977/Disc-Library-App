// The restoration workspaces.
//
// Two declared surfaces reach these pages. The VHS restore surface restores a
// captured tape; the restoration preset surface plans the clean-up and the
// upscale a source needs. On both pages every control drawn is one the widget
// declaration names, read from that declaration rather than written here, and
// every value the page sends reaches the engine through the declaration's own
// command. The report a page shows is the report the pass measured, never a
// summary of it.
//
// ui.rs includes this file into the ui module, so the imports of that module
// are already in scope and must not be repeated here.

use crate::dazzle_restore_widgets::{
    PresetRestoreOutcome, PreviewMode, PreviewPicture, RestorePresetsSurface, VhsRestoreSurface,
    run_preset_restore,
};
use crate::design_widgets::Declaration;
use crate::restore_presets::Recipe;
use crate::vhs_restore::{self, Report};
use std::path::Path;

/// The declaration groups whose controls the restore workspace draws.
const FIELD_ORDER_GROUP: &str = "content.disc-library.vhs_restore.field_order";
const DEINTERLACE_GROUP: &str = "content.disc-library.vhs_restore.deinterlace";
const CORRECTION_GROUP: &str = "content.disc-library.vhs_restore.correction";
const TIME_BASE_GROUP: &str = "content.disc-library.vhs_restore.time_base";
const PREVIEW_GROUP: &str = "content.disc-library.vhs_restore.preview";
/// The declaration group whose readouts the preset workspace draws.
const PRESET_RECIPE_GROUP: &str = "content.disc-library.restore_presets.recipe";
/// The presets the catalog row shows at once. The operations page carries the
/// same count, so the two choice rows read alike.
const PRESET_PER_PAGE: usize = 3;
/// The segment buttons one exclusive group shows per row. Two, because the
/// longest mode label does not fit a third of a column at this window.
const SEGMENTS_PER_ROW: i32 = 2;

/// One control the declaration names, with the value it sends.
struct Declared {
    command: String,
    field: String,
    label: String,
}

/// The controls one declared group holds, in declaration order.
fn declared(declaration: &Declaration, group: &str) -> Vec<Declared> {
    let Some(node) = declaration.node(group) else {
        return Vec::new();
    };
    node.children
        .iter()
        .filter_map(|index| declaration.nodes.get(*index))
        .filter_map(|node| {
            Some(Declared {
                command: node.text("command")?.to_string(),
                field: node.text("field")?.to_string(),
                label: node.text("label")?.to_string(),
            })
        })
        .collect()
}

/// The declared time-base group, with its switches apart from its numbers
/// because the two are drawn and edited differently.
fn time_base(declaration: &Declaration) -> (Vec<Declared>, Vec<Declared>) {
    let mut switches = Vec::new();
    let mut numbers = Vec::new();
    let Some(group) = declaration.node(TIME_BASE_GROUP) else {
        return (switches, numbers);
    };
    for index in &group.children {
        let Some(node) = declaration.nodes.get(*index) else {
            continue;
        };
        let (Some(command), Some(field), Some(label)) =
            (node.text("command"), node.text("field"), node.text("label"))
        else {
            continue;
        };
        let control = Declared {
            command: command.to_string(),
            field: field.to_string(),
            label: label.to_string(),
        };
        if node.text("control") == Some("text_field") {
            numbers.push(control);
        } else {
            switches.push(control);
        }
    }
    (switches, numbers)
}

/// What one restore pass leaves behind: the report it measured, the file it
/// wrote, and the decoded before/after pictures for preview comparison.
struct RestoreOutcome {
    report: Report,
    written: String,
    before_preview: Option<PreviewPicture>,
    after_preview: Option<PreviewPicture>,
}

/// The state of the restore workspace.
struct RestorePanel {
    surface: VhsRestoreSurface,
    source: String,
    output: String,
    /// The command of the number field keyboard input routes to.
    editing: String,
    /// Values typed but not yet sent to the surface.
    typed: BTreeMap<String, String>,
    outcome: Option<RestoreOutcome>,
    failure: String,
    running: bool,
    receiver: Option<Receiver<Result<RestoreOutcome, String>>>,
    /// Logical `(x, width)` of the drawn preview image for click-to-split positioning.
    preview_bounds: (i32, i32),
}

impl Default for RestorePanel {
    fn default() -> Self {
        let (surface, failure) = match VhsRestoreSurface::from_saved(Vec::new()) {
            Ok(surface) => (surface, String::new()),
            Err(error) => (VhsRestoreSurface::with_defaults(Vec::new()), error),
        };
        Self {
            surface,
            source: String::new(),
            output: String::new(),
            editing: String::new(),
            typed: BTreeMap::new(),
            outcome: None,
            failure,
            running: false,
            receiver: None,
            preview_bounds: (0, 0),
        }
    }
}

impl RestorePanel {
    /// The value one declared number field shows: what was typed, or the value
    /// the configuration chain resolved for it.
    fn shown(&self, command: &str) -> String {
        if let Some(typed) = self.typed.get(command) {
            return typed.clone();
        }
        restore_number(self.surface.tbc_settings(), command)
    }

    /// The field of an exclusive group whose control is selected, read from
    /// the pictures and settings the surface holds.
    fn selected(&self, command: &str) -> Option<String> {
        match command {
            "select_field_order" => self
                .surface
                .frames()
                .first()
                .map(|frame| frame.field_order.label().to_string()),
            "select_deinterlace" => Some(
                self.surface
                    .settings()
                    .picture
                    .deinterlace
                    .label()
                    .to_string(),
            ),
            "select_preview_mode" => Some(self.surface.preview_mode().label().to_string()),
            _ => None,
        }
    }

    /// Whether one declared switch is on, read from the setting it controls.
    fn switch_on(&self, command: &str) -> bool {
        let settings = self.surface.settings();
        let tbc = self.surface.tbc_settings();
        match command {
            "set_head_switch" => settings.picture.head_switch != vhs_restore::HeadSwitch::Off,
            "set_chroma_alignment" => settings.picture.chroma_alignment,
            "set_tbc_crosstalk" => tbc.crosstalk,
            "set_tbc_head_switch" => tbc.head_switch,
            "set_tbc_head_switch_inpaint" => tbc.head_switch_inpaint,
            "set_tbc_dropouts" => tbc.dropouts,
            "set_tbc_temporal_reference" => tbc.temporal_reference,
            "set_tbc_chroma_align" => tbc.chroma_align,
            _ => false,
        }
    }
}

/// The state of the restoration preset workspace. The surface holds the
/// selection and the plan; this holds only what the window needs and the
/// surface does not: which page of the catalog is shown and the picture height
/// the user is typing.
struct RestorePresetsPanel {
    surface: RestorePresetsSurface,
    /// The first catalog page the picker shows.
    page: usize,
    /// The picture height being typed, which no plan has taken yet.
    height: String,
    /// True while the height field holds the keyboard.
    editing: bool,
    /// Source media file to restore with the selected preset.
    source: String,
    /// Output media file written by the selected preset.
    output: String,
    failure: String,
    /// Where the last exported plan document or restored media went.
    written: String,
    running: bool,
    receiver: Option<Receiver<Result<PresetRestoreOutcome, String>>>,
}

impl Default for RestorePresetsPanel {
    fn default() -> Self {
        Self {
            surface: RestorePresetsSurface::new(),
            page: 0,
            height: String::new(),
            editing: false,
            source: String::new(),
            output: String::new(),
            failure: String::new(),
            written: String::new(),
            running: false,
            receiver: None,
        }
    }
}

/// Suggest a default restored file name derived from the chosen source path.
fn default_restore_output_name(source: &str) -> String {
    let path = Path::new(source);
    let stem = path
        .file_stem()
        .and_then(|s| s.to_str())
        .filter(|s| !s.is_empty());
    let ext = path
        .extension()
        .and_then(|e| e.to_str())
        .map(str::to_ascii_lowercase)
        .filter(|e| {
            matches!(
                e.as_str(),
                "mp4" | "m4v" | "mov" | "mkv" | "webm" | "ts" | "m2ts" | "avi" | "vob" | "tape"
            )
        })
        .unwrap_or_else(|| "mp4".to_owned());
    match stem {
        Some(stem) => format!("{stem}_restored.{ext}"),
        None => "restored.mp4".to_owned(),
    }
}

impl RestorePresetsPanel {
    /// The first catalog entry the shown page carries.
    fn shown(&self) -> usize {
        self.page * PRESET_PER_PAGE
    }

    /// The last page the catalog carries.
    fn last_page(&self) -> usize {
        let count = self.surface.catalog().len();
        if count == 0 {
            return 0;
        }
        (count - 1) / PRESET_PER_PAGE
    }
}

/// The value one declared number field currently holds, in the form the
/// declaration's own default uses.
fn restore_number(tbc: &crate::vhs_tbc::Settings, command: &str) -> String {
    let value = match command {
        "set_tbc_jitter_limit" => tbc.jitter_limit.to_string(),
        "set_tbc_jitter_strength" => tbc.jitter_strength.to_string(),
        "set_tbc_jitter_confidence" => tbc.jitter_confidence.to_string(),
        "set_tbc_chroma_delay_limit" => tbc.chroma_delay_limit.to_string(),
        "set_tbc_head_switch_max_lines" => tbc.head_switch_max_lines.to_string(),
        "set_tbc_dropout_threshold" => tbc.dropout_threshold.to_string(),
        "set_tbc_dropout_max_run" => tbc.dropout_max_run.to_string(),
        "set_tbc_temporal_motion_limit" => tbc.temporal_motion_limit.to_string(),
        "set_tbc_workers" => tbc.workers.to_string(),
        _ => return String::new(),
    };
    value
}

/// The recipe the work will use, in the words the engine measures it with.
fn recipe_summary(recipe: &Recipe) -> String {
    format!(
        "block {}   luma denoise {:.2}   chroma denoise {:.2}   temporal denoise {:.2}",
        recipe.block, recipe.denoise_luma, recipe.denoise_chroma, recipe.denoise_temporal
    )
}

/// The rest of that recipe, on the line under the first.
fn recipe_summary_tail(recipe: &Recipe) -> String {
    format!(
        "deband {:.2}   sharpen {:.2}   grain {}   resampler {}   field policy {}",
        recipe.deband,
        recipe.sharpen,
        if recipe.grain_preserved {
            "preserved"
        } else {
            "removed"
        },
        recipe.resampler.name(),
        recipe.field_policy.name(),
    )
}

impl App {
    /// Keyboard input reaches the number field the workspace holds, and the
    /// committed value is sent to the surface as the declaration directs.
    fn restore_input(&mut self, s: &str) {
        let command = self.restore.editing.clone();
        if command.is_empty() {
            return;
        }
        for ch in s.chars() {
            if ch == '\u{8}' {
                self.restore
                    .typed
                    .entry(command.clone())
                    .or_default()
                    .pop();
            } else if ch == '\r' || ch == '\n' {
                let typed = self.restore.typed.get(&command).cloned();
                if let Some(value) = typed {
                    self.restore_command(&command, &value);
                }
                self.restore.editing.clear();
                return;
            } else if !ch.is_control() {
                self.restore
                    .typed
                    .entry(command.clone())
                    .or_default()
                    .push(ch);
            }
        }
    }

    /// Send one declared command to the surface, persist time-base changes to
    /// `studio.json`, and keep what it reported.
    fn restore_command(&mut self, command: &str, field: &str) {
        let value = if field.is_empty() {
            let on = self.restore.switch_on(command);
            match command {
                "set_head_switch" => if on { "off" } else { "auto" },
                _ => if on { "off" } else { "on" },
            }
        } else {
            field
        };
        match self.restore.surface.run(command, value) {
            Ok(()) => {
                self.restore.typed.remove(command);
                if let Err(error) = self.restore.surface.save_tbc_command(command) {
                    self.restore.failure = error;
                } else {
                    self.restore.failure.clear();
                }
            }
            Err(error) => self.restore.failure = error,
        }
    }

    fn restore_action(&mut self, key: &str) -> R<()> {
        if let Some(rest) = key.strip_prefix("restore:ctl:") {
            let (command, field) = rest
                .split_once(':')
                .ok_or_else(|| format!("The control key {key} carries no field"))?;
            self.restore_command(command, field);
            return Ok(());
        }
        if let Some(command) = key
            .strip_prefix("restore:num:")
            .and_then(|rest| rest.split(':').next())
        {
            self.restore.editing = command.to_string();
            return Ok(());
        }
        match key {
            "restore:page" => self.page = Page::Restore,
            "restore:back" => self.page = Page::Operations,
            "restore:presets" => self.page = Page::RestorePresets,
            "restore:source" => self.restore_choose_source(),
            "restore:output" => {
                let suggested = default_restore_output_name(&self.restore.source);
                if let Some(path) =
                    pick_save(self.win, "Save restored video file", &suggested)
                {
                    self.restore.output = path.display().to_string();
                }
            }
            "restore:preview:dec" => {
                let next = self.restore.surface.preview_split().saturating_sub(10);
                self.restore_command("set_preview_split", &next.to_string());
            }
            "restore:preview:inc" => {
                let next = self.restore.surface.preview_split().saturating_add(10).min(100);
                self.restore_command("set_preview_split", &next.to_string());
            }
            "restore:preview:split_click" => {
                let (bx, bw) = self.restore.preview_bounds;
                if bw > 0 && self.restore.surface.preview_mode() == PreviewMode::Split {
                    let pct = (((self.hover.0 - bx).clamp(0, bw) as f64 / bw as f64) * 100.0)
                        .round() as u8;
                    self.restore_command("set_preview_split", &pct.min(100).to_string());
                }
            }
            "restore:run" => self.restore_start(),
            "restore:export" => self.restore_export(),
            other => self.restore.failure = format!("The restore workspace does not handle {other}"),
        }
        Ok(())
    }

    /// Read a capture or video file into the workspace.
    fn restore_choose_source(&mut self) {
        let Some(path) = pick(self.win, false, "Choose a tape capture or video file") else {
            return;
        };
        let order = self
            .restore
            .surface
            .frames()
            .first()
            .map(|frame| frame.field_order)
            .unwrap_or_default();
        match vhs_restore::load(&path.display().to_string(), None, order) {
            Ok(container) => {
                let frames = container.frames.len();
                match self.restore.surface.set_frames(container.frames) {
                    Ok(()) => {
                        self.restore.source = path.display().to_string();
                        self.restore.typed.clear();
                        self.restore.outcome = None;
                        self.restore.failure.clear();
                        self.status = format!("{frames} pictures loaded for restoration");
                    }
                    Err(error) => self.restore.failure = error,
                }
            }
            Err(error) => self.restore.failure = error,
        }
    }

    /// Write the report of the last pass next to the restored capture.
    fn restore_export(&mut self) {
        if self.restore.surface.report().is_none() {
            self.restore.failure = "Run a restoration before exporting its report".into();
            return;
        }
        let document = match self.restore.surface.export() {
            Ok(document) => document.clone(),
            Err(error) => {
                self.restore.failure = error;
                return;
            }
        };
        let text = match serde_json::to_string_pretty(&document) {
            Ok(text) => text,
            Err(error) => {
                self.restore.failure = error.to_string();
                return;
            }
        };
        let target = if self.restore.source.is_empty() {
            Path::new("restore-report.json").to_path_buf()
        } else {
            let mut target = PathBuf::from(&self.restore.source);
            target.set_extension("report.json");
            target
        };
        match std::fs::write(&target, format!("{text}\n")) {
            Ok(()) => {
                self.status = format!("Report written to {}", target.display());
                self.restore.failure.clear();
            }
            Err(error) => self.restore.failure = error.to_string(),
        }
    }

    /// Run one restoration on a worker so the window keeps drawing.
    fn restore_start(&mut self) {
        if self.restore.running {
            return;
        }
        let source = self.restore.source.clone();
        if source.is_empty() {
            self.restore.failure = "Choose a capture to restore first".into();
            return;
        }
        let output = self.restore.output.clone();
        let order = self
            .restore
            .surface
            .frames()
            .first()
            .map(|frame| frame.field_order)
            .unwrap_or_default();
        let settings = self.restore.surface.settings().clone();
        let (tx, rx) = mpsc::channel();
        self.restore.running = true;
        self.restore.receiver = Some(rx);
        thread::spawn(move || {
            let outcome = (|| -> Result<RestoreOutcome, String> {
                let mut tape = vhs_restore::load(&source, None, order).map_err(|e| e.to_string())?;
                if order != vhs_restore::FieldOrder::Unknown {
                    for frame in &mut tape.frames {
                        frame.field_order = order;
                    }
                }
                let before_preview = tape
                    .frames
                    .first()
                    .and_then(|f| PreviewPicture::from_clip(f).ok());
                let report =
                    vhs_restore::restore_tape(&mut tape, &settings, None).map_err(|e| e.to_string())?;
                let after_preview = tape
                    .frames
                    .first()
                    .and_then(|f| PreviewPicture::from_clip(f).ok());
                if output.is_empty() {
                    return Ok(RestoreOutcome {
                        report,
                        written: String::new(),
                        before_preview,
                        after_preview,
                    });
                }
                vhs_restore::write_restore_output(
                    Path::new(&output),
                    &tape,
                    vhs_restore::TAPE_PICTURE_RATE,
                )
                .map_err(|e| e.to_string())?;
                Ok(RestoreOutcome {
                    report,
                    written: output,
                    before_preview,
                    after_preview,
                })
            })();
            let _ = tx.send(outcome);
        });
    }

    /// Take what the worker finished with.
    fn restore_poll(&mut self) {
        let Some(receiver) = self.restore.receiver.take() else {
            return;
        };
        match receiver.try_recv() {
            Ok(Ok(outcome)) => {
                self.status = if outcome.written.is_empty() {
                    format!("{} pictures restored", outcome.report.frames)
                } else {
                    format!("Restored capture written to {}", outcome.written)
                };
                self.restore.surface.set_report(outcome.report.clone());
                self.restore.surface.set_preview_pictures(
                    outcome.before_preview.clone(),
                    outcome.after_preview.clone(),
                );
                self.restore.failure.clear();
                self.restore.outcome = Some(outcome);
                self.restore.running = false;
            }
            Ok(Err(error)) => {
                self.restore.failure = error;
                self.restore.running = false;
            }
            Err(_) => self.restore.receiver = Some(receiver),
        }
    }

    /// Draw the capture, the geometry, the correction, the time-base
    /// correction, the live before/after picture preview and the measured
    /// report of the last pass.
    fn draw_restore_tab(&mut self, c: &mut Canvas, w: i32, h: i32) {
        self.restore_poll();
        let declaration = self.restore.surface.declaration();
        let x = 24;
        let width = w - 48;
        let top = 88;
        let bottom = h - 60;
        let column = (width - 96) / 3;
        let first = x + 24;
        let second = first + column + 24;
        let third = second + column + 24;
        c.panel(x, top, width, bottom - top, 19, PANEL, LINE);
        c.txt(
            first,
            104,
            width - 360,
            declaration.root().text("title").unwrap_or("VHS restore"),
            24,
            true,
            WHITE,
        );
        if let Some(summary) = declaration.root().text("summary") {
            c.txt(first, 138, width - 360, summary, 14, false, SOFT);
        }
        self.btn(
            c,
            x + width - 330,
            102,
            182,
            38,
            "restore:presets",
            "Restoration presets",
            0,
        );
        self.btn(c, x + width - 140, 102, 116, 38, "restore:back", "Back", 0);

        // The capture and its destination lead the first column, because every
        // control beside them works on that capture.
        let mut y = 184;
        self.restore_path(c, first, y, column, "restore:source", "Source", "Choose a file");
        y += 60;
        self.restore_path(c, first, y, column, "restore:output", "Output", "Choose a file");
        y += 56;
        y = self.restore_segments(c, declaration, FIELD_ORDER_GROUP, first, y, column);
        y = self.restore_segments(c, declaration, DEINTERLACE_GROUP, first, y, column);
        self.restore_switch_group(c, declaration, CORRECTION_GROUP, first, y, column);

        // The time-base group spans columns two and three: switches in column
        // two with actions and live picture preview below; numeric controls in
        // column three with the measured report below.
        c.txt(
            second,
            174,
            column * 2 + 24,
            "Time-base correction",
            15,
            true,
            CYAN,
        );
        let (switches, numbers) = time_base(declaration);
        let shown: Vec<String> = numbers
            .iter()
            .map(|control| self.restore.shown(&control.command))
            .collect();
        let mut ry = 198;
        for control in &switches {
            let on = self.restore.switch_on(&control.command);
            self.toggle(
                c,
                second,
                ry,
                column,
                &control_key(&control.command, ""),
                &control.label,
                on,
            );
            ry += 38;
        }
        let mut ny = 198;
        for (control, shown) in numbers.iter().zip(&shown) {
            let label_w = (column - 140).max(110);
            let field_w = (column - label_w - 8).max(96);
            c.txt(third, ny + 7, label_w, &control.label, 13, false, SOFT);
            let focused = self.restore.editing == control.command;
            c.panel(third + label_w + 8, ny, field_w, 30, 8, FIELD, LINE);
            c.txt(
                third + label_w + 16,
                ny + 6,
                field_w - 16,
                shown,
                13,
                false,
                if focused { CYAN } else { WHITE },
            );
            self.hit(
                c,
                third + label_w + 8,
                ny,
                field_w,
                30,
                &format!("restore:num:{}:edit", control.command),
            );
            ny += 34;
        }

        // Actions and live before/after picture preview in column two.
        let action_y = ry + 6;
        let run_w = (column - 12) / 2;
        self.btn(
            c,
            second,
            action_y,
            run_w,
            34,
            "restore:run",
            if self.restore.running { "Restoring..." } else { "Restore" },
            1,
        );
        self.btn(
            c,
            second + run_w + 12,
            action_y,
            column - run_w - 12,
            34,
            "restore:export",
            "Export report",
            0,
        );
        let preview_y = action_y + 42;
        let preview_h = (bottom - preview_y - 12).max(120);
        self.draw_restore_preview(c, declaration, second, preview_y, column, preview_h);

        // Failure banner (if any) and measured report in column three.
        if !self.restore.failure.is_empty() {
            c.txt(third, ny + 4, column, &self.restore.failure, 13, false, AMBER);
        }
        let report_y = (ny + 26).min(bottom - 134);
        let report_h = (bottom - report_y - 12).max(110);
        self.restore_report(c, third, report_y, column, report_h);
    }

    /// Render the before/after/split picture preview panel on the Restore page.
    fn draw_restore_preview(
        &mut self,
        c: &mut Canvas,
        declaration: &Declaration,
        x: i32,
        y: i32,
        width: i32,
        height: i32,
    ) {
        c.panel(x, y, width, height, 12, 0x0b1626, LINE);
        let title = declaration
            .node(PREVIEW_GROUP)
            .and_then(|n| n.text("label"))
            .unwrap_or("Picture preview");
        c.txt(x + 12, y + 8, 120, title, 14, true, CYAN);

        // Mode toggles from the declaration: Before | After | Split
        let mode_controls: Vec<Declared> = declared(declaration, PREVIEW_GROUP)
            .into_iter()
            .filter(|d| d.command == "select_preview_mode")
            .collect();
        let selected_mode = self.restore.surface.preview_mode().label().to_owned();
        let mut mx = x + 132;
        let btn_w = 52;
        for ctrl in &mode_controls {
            let active = selected_mode == ctrl.field;
            self.btn(
                c,
                mx,
                y + 6,
                btn_w,
                24,
                &control_key(&ctrl.command, &ctrl.field),
                &ctrl.label,
                if active { 2 } else { 0 },
            );
            mx += btn_w + 4;
        }

        // Non-drag split adjusters when Split mode is active
        let split_pct = self.restore.surface.preview_split();
        if self.restore.surface.preview_mode() == PreviewMode::Split && mx + 72 <= x + width {
            self.btn(c, x + width - 74, y + 6, 22, 24, "restore:preview:dec", "-", 0);
            c.center(
                x + width - 52,
                y + 6,
                28,
                24,
                &format!("{split_pct}%"),
                11,
                false,
                SOFT,
            );
            self.btn(c, x + width - 24, y + 6, 20, 24, "restore:preview:inc", "+", 0);
        }

        let vx = x + 10;
        let vy = y + 36;
        let vw = (width - 20).max(20);
        let vh = (height - 46).max(20);
        c.panel(vx, vy, vw, vh, 8, 0x07101c, LINE);
        self.restore.preview_bounds = (vx, vw);

        let before = self.restore.surface.before_preview().cloned();
        let after = self.restore.surface.after_preview().cloned();
        let mode = self.restore.surface.preview_mode();
        match (before.as_ref(), after.as_ref(), mode) {
            (Some(b), Some(a), PreviewMode::Split) => {
                c.video_compare(
                    vx + 2,
                    vy + 2,
                    vw - 4,
                    vh - 4,
                    b.width,
                    b.height,
                    &b.rgb,
                    Some((a.width, a.height, &a.rgb)),
                    Some(split_pct),
                );
                self.hit(c, vx, vy, vw, vh, "restore:preview:split_click");
            }
            (Some(b), Some(a), PreviewMode::After) => {
                c.video_compare(
                    vx + 2,
                    vy + 2,
                    vw - 4,
                    vh - 4,
                    b.width,
                    b.height,
                    &b.rgb,
                    Some((a.width, a.height, &a.rgb)),
                    None,
                );
            }
            (Some(b), _, _) => {
                c.video_compare(
                    vx + 2,
                    vy + 2,
                    vw - 4,
                    vh - 4,
                    b.width,
                    b.height,
                    &b.rgb,
                    None,
                    None,
                );
            }
            (None, _, _) => {
                c.center(
                    vx + 8,
                    vy,
                    vw - 16,
                    vh,
                    "Load a capture to inspect before and after restoration.",
                    13,
                    false,
                    MUTED,
                );
            }
        }
    }

    /// One labelled file destination with its chooser.
    fn restore_path(
        &mut self,
        c: &mut Canvas,
        x: i32,
        y: i32,
        width: i32,
        key: &str,
        label: &str,
        chooser: &str,
    ) {
        c.txt(x, y - 17, width, label, 14, false, SOFT);
        let value = match key {
            "restore:source" => &self.restore.source,
            _ => &self.restore.output,
        };
        c.panel(x, y, width - 132, 34, 8, FIELD, LINE);
        c.txt(
            x + 10,
            y + 8,
            width - 152,
            if value.is_empty() { "not chosen" } else { value },
            14,
            false,
            if value.is_empty() { MUTED } else { WHITE },
        );
        self.btn(c, x + width - 124, y, 124, 34, key, chooser, 0);
    }

    /// One declared exclusive group, drawn as segment buttons two to a row so
    /// no mode label is cut short at this window.
    fn restore_segments(
        &mut self,
        c: &mut Canvas,
        declaration: &Declaration,
        group: &str,
        x: i32,
        y: i32,
        width: i32,
    ) -> i32 {
        let Some(node) = declaration.node(group) else {
            return y;
        };
        c.txt(x, y, width, node.text("label").unwrap_or(group), 15, true, CYAN);
        let controls = declared(declaration, group);
        let count = controls.len().max(1) as i32;
        let rows = (count + SEGMENTS_PER_ROW - 1) / SEGMENTS_PER_ROW;
        let segment = ((width - 8 * (SEGMENTS_PER_ROW - 1)) / SEGMENTS_PER_ROW).max(60);
        let command = controls.first().map(|control| control.command.clone());
        let selected = command
            .as_deref()
            .and_then(|command| self.restore.selected(command));
        for (index, control) in controls.iter().enumerate() {
            let on = selected.as_deref() == Some(control.field.as_str());
            let index = index as i32;
            self.btn(
                c,
                x + (segment + 8) * (index % SEGMENTS_PER_ROW),
                y + 24 + (index / SEGMENTS_PER_ROW) * 40,
                segment,
                34,
                &control_key(&control.command, &control.field),
                &control.label,
                if on { 2 } else { 0 },
            );
        }
        y + 24 + rows * 40 + 24
    }

    /// One declared group of switches.
    fn restore_switch_group(
        &mut self,
        c: &mut Canvas,
        declaration: &Declaration,
        group: &str,
        x: i32,
        y: i32,
        width: i32,
    ) {
        let Some(node) = declaration.node(group) else {
            return;
        };
        c.txt(x, y, width, node.text("label").unwrap_or(group), 15, true, CYAN);
        let mut ry = y + 28;
        for control in declared(declaration, group) {
            let on = self.restore.switch_on(&control.command);
            self.toggle(
                c,
                x,
                ry,
                width,
                &control_key(&control.command, ""),
                &control.label,
                on,
            );
            ry += 44;
        }
    }

    /// The report the last pass measured, in the terms the engine measured it.
    fn restore_report(&self, c: &mut Canvas, x: i32, y: i32, width: i32, height: i32) {
        c.panel(x, y, width, height, 12, 0x0b1626, LINE);
        let Some(outcome) = &self.restore.outcome else {
            c.txt(x + 14, y + 12, width - 28, "No restoration has run yet", 14, true, MUTED);
            c.txt(
                x + 14,
                y + 38,
                width - 28,
                "Choose a capture, then Restore. The measured report appears here.",
                13,
                false,
                SOFT,
            );
            return;
        };
        let report = &outcome.report;
        let after = &report.after;
        c.txt(
            x + 14,
            y + 10,
            width - 28,
            &format!(
                "{} pictures · {} · jitter {:.2} -> {:.2} px",
                report.frames,
                report.field_order.label(),
                report.tbc.before.jitter,
                report.tbc.after.jitter,
            ),
            13,
            true,
            GREEN,
        );
        c.txt(
            x + 14,
            y + 34,
            width - 28,
            &format!(
                "Combing {:.2} · Luma {:.2} · Chroma {:.2} · Track {:.2}",
                after.combing, after.luma_noise, after.chroma_noise, after.tracking_error
            ),
            13,
            false,
            WHITE,
        );
        c.txt(
            x + 14,
            y + 58,
            width - 28,
            &format!(
                "Head-switch {} · Dropouts {} · Peak {:.3}",
                after.head_switch_lines, report.tbc.after.dropouts, after.peak,
            ),
            13,
            false,
            SOFT,
        );
        if !outcome.written.is_empty() {
            c.txt(
                x + 14,
                y + 82,
                width - 28,
                &format!("Written: {}", outcome.written),
                12,
                false,
                CYAN,
            );
        }
    }

    // ---------------------------------------------------- restoration presets

    /// Keyboard input reaches the picture height field of the preset workspace.
    fn presets_input(&mut self, s: &str) {
        if !self.presets.editing {
            return;
        }
        for ch in s.chars() {
            if ch == '\u{8}' {
                self.presets.height.pop();
            } else if ch == '\r' || ch == '\n' {
                self.presets.editing = false;
                return;
            } else if !ch.is_control() && ch.is_ascii_digit() {
                self.presets.height.push(ch);
            }
        }
    }

    /// Send one declared command of the preset workspace to its surface.
    fn presets_command(&mut self, command: &str) {
        match self.presets.surface.run(command) {
            Ok(()) => self.presets.failure.clear(),
            Err(error) => self.presets.failure = error,
        }
    }

    /// The geometry a plan is built over: the pictures the restore workspace
    /// holds when it holds any, because those are the capture being restored,
    /// and the surface's own geometry otherwise.
    fn presets_source(&self) -> (u32, u32) {
        match self.restore.surface.frames().first() {
            Some(frame) => (frame.width as u32, frame.height as u32),
            None => self.presets.surface.source(),
        }
    }

    /// The active media source path for preset restoration (its own choice, or
    /// the Restore page's chosen source if none was picked on the Presets page).
    fn presets_media_source(&self) -> String {
        if !self.presets.source.is_empty() {
            self.presets.source.clone()
        } else {
            self.restore.source.clone()
        }
    }

    /// Run real media restoration with the selected preset on a worker thread.
    fn presets_restore_start(&mut self) {
        if self.presets.running {
            return;
        }
        let source = self.presets_media_source();
        if source.is_empty() {
            self.presets.failure = "Choose a source media file first".into();
            return;
        }
        let output = if !self.presets.output.is_empty() {
            self.presets.output.clone()
        } else {
            self.restore.output.clone()
        };
        if output.is_empty() {
            self.presets.failure = "Choose an output file first".into();
            return;
        }
        let requested = if self.presets.height.is_empty() {
            None
        } else {
            match self.presets.height.parse::<u32>() {
                Ok(h) => Some(h),
                Err(_) => {
                    self.presets.failure = "Requested picture height must be a whole number".into();
                    return;
                }
            }
        };
        let preset = self.presets.surface.preset();
        let recipe = self.presets.surface.active_recipe();
        self.presets
            .surface
            .set_media_paths(PathBuf::from(&source), PathBuf::from(&output));
        let (tx, rx) = mpsc::channel();
        self.presets.running = true;
        self.presets.failure.clear();
        self.presets.receiver = Some(rx);
        thread::spawn(move || {
            let outcome = run_preset_restore(
                preset,
                recipe,
                Path::new(&source),
                Path::new(&output),
                requested,
            );
            let _ = tx.send(outcome);
        });
    }

    /// Poll a running preset media restoration worker.
    fn presets_poll(&mut self) {
        let Some(receiver) = self.presets.receiver.take() else {
            return;
        };
        match receiver.try_recv() {
            Ok(Ok(outcome)) => {
                self.status = format!(
                    "Preset restored {} pictures ({} × {}) to {}",
                    outcome.report.frames, outcome.plan.ow, outcome.plan.oh, outcome.written
                );
                self.presets.written = outcome.written.clone();
                self.restore.surface.set_report(outcome.report.clone());
                self.restore.surface.set_preview_pictures(
                    outcome.before_preview.clone(),
                    outcome.after_preview.clone(),
                );
                self.presets.surface.set_outcome(outcome);
                self.presets.failure.clear();
                self.presets.running = false;
            }
            Ok(Err(error)) => {
                self.presets.failure = error;
                self.presets.running = false;
            }
            Err(_) => self.presets.receiver = Some(receiver),
        }
    }

    fn presets_action(&mut self, key: &str) -> R<()> {
        if let Some(index) = key.strip_prefix("presets:preset:").and_then(|rest| rest.parse::<usize>().ok())
        {
            let labels = self.presets.surface.catalog_labels();
            if let Some(label) = labels.get(self.presets.shown() + index) {
                match self.presets.surface.select_label(label) {
                    Ok(()) => {
                        self.presets.failure.clear();
                        self.presets.written.clear();
                    }
                    Err(error) => self.presets.failure = error,
                }
            }
            return Ok(());
        }
        match key {
            "presets:page" => {
                self.page = Page::RestorePresets;
                Ok(())
            }
            "presets:back" | "presets:restore" => {
                self.page = Page::Restore;
                Ok(())
            }
            "presets:prev" => {
                self.presets.page = self.presets.page.saturating_sub(1);
                Ok(())
            }
            "presets:next" => {
                let last = self.presets.last_page();
                if self.presets.page < last {
                    self.presets.page += 1;
                }
                Ok(())
            }
            "presets:source" => {
                if let Some(path) = pick(self.win, false, "Choose a video or tape capture") {
                    self.presets.source = path.display().to_string();
                    self.presets.failure.clear();
                }
                Ok(())
            }
            "presets:output" => {
                let source = self.presets_media_source();
                let suggested = default_restore_output_name(&source);
                if let Some(path) = pick_save(self.win, "Save restored video file", &suggested) {
                    self.presets.output = path.display().to_string();
                    self.presets.failure.clear();
                }
                Ok(())
            }
            "presets:height" => {
                self.presets.editing = true;
                Ok(())
            }
            "presets:apply" => {
                let source = self.presets_media_source();
                let output = if !self.presets.output.is_empty() {
                    self.presets.output.clone()
                } else {
                    self.restore.output.clone()
                };
                if !source.is_empty() && !output.is_empty() {
                    self.presets_restore_start();
                    return Ok(());
                }
                let requested = if self.presets.height.is_empty() {
                    None
                } else {
                    Some(self.presets.height.parse::<u32>().unwrap_or(0))
                };
                match self.presets.surface.build_plan(self.presets_source(), requested) {
                    Ok(plan) => {
                        self.presets.failure.clear();
                        self.presets.written.clear();
                        self.status = format!(
                            "Plan built: {} × {} to {} × {}",
                            plan.sw, plan.sh, plan.ow, plan.oh
                        );
                    }
                    Err(error) => self.presets.failure = error,
                }
                Ok(())
            }
            "presets:run" => {
                self.presets_restore_start();
                Ok(())
            }
            "presets:refine" => {
                self.presets.surface.refine(None);
                self.presets.failure.clear();
                Ok(())
            }
            "presets:export" => {
                self.presets_command("export_plan");
                if !self.presets.failure.is_empty() {
                    return Ok(());
                }
                let document = match self.presets.surface.exported() {
                    Some(document) => document.clone(),
                    None => return Ok(()),
                };
                let text = match serde_json::to_string_pretty(&document) {
                    Ok(text) => text,
                    Err(error) => {
                        self.presets.failure = error.to_string();
                        return Ok(());
                    }
                };
                let media_src = self.presets_media_source();
                let target = if media_src.is_empty() {
                    Path::new("restore-plan.json").to_path_buf()
                } else {
                    let mut target = PathBuf::from(&media_src);
                    target.set_extension("plan.json");
                    target
                };
                match std::fs::write(&target, format!("{text}\n")) {
                    Ok(()) => {
                        self.presets.written = target.display().to_string();
                        self.status = format!("Plan written to {}", target.display());
                        self.presets.failure.clear();
                    }
                    Err(error) => self.presets.failure = error.to_string(),
                }
                Ok(())
            }
            other => {
                self.presets.failure =
                    format!("The restoration preset workspace does not handle {other}");
                Ok(())
            }
        }
    }

    /// Draw the catalog, the recipe the selected preset carries, the plan it
    /// builds, the media source/output choosers and live restoration status.
    fn draw_restore_presets_tab(&mut self, c: &mut Canvas, w: i32, h: i32) {
        self.presets_poll();
        // Every value the page draws is read out of the surface before any
        // button is drawn, because the buttons borrow the workspace mutably.
        let declaration = self.presets.surface.declaration();
        let catalog_label = self
            .presets
            .surface
            .catalog_control()
            .map(|(_, label)| label)
            .unwrap_or_else(|| "Preset".to_owned());
        let labels = self.presets.surface.catalog_labels();
        let selected_index = self.presets.surface.selected_index();
        let preset = self.presets.surface.preset();
        let rows = self.presets.surface.recipe_rows();
        let plan = self.presets.surface.plan();
        let recipe_head;
        let recipe_tail;
        let refinement_line;
        match self.presets.surface.refinement() {
            Some(refinement) => {
                recipe_head = recipe_summary(&refinement.recipe);
                recipe_tail = recipe_summary_tail(&refinement.recipe);
                refinement_line = if refinement.advised {
                    format!(
                        "Refined: {} value(s) changed — {}",
                        refinement.applied.len(),
                        refinement
                            .applied
                            .iter()
                            .map(|(name, _)| name.as_str())
                            .collect::<Vec<_>>()
                            .join(", ")
                    )
                } else {
                    match &refinement.refused {
                        Some(reason) => format!("The proposal was refused: {reason}"),
                        None => {
                            "The deterministic recipe stands; no advisor contributed".to_owned()
                        }
                    }
                };
            }
            None => {
                recipe_head = recipe_summary(&preset.recipe);
                recipe_tail = recipe_summary_tail(&preset.recipe);
                refinement_line = "No refinement has been asked for".to_owned();
            }
        }
        let written = self.presets.written.clone();
        let x = 24;
        let width = w - 48;
        let top = 88;
        let bottom = h - 60;
        let column = (width - 72) / 2;
        let first = x + 24;
        let second = first + column + 24;
        c.panel(x, top, width, bottom - top, 19, PANEL, LINE);
        c.txt(
            first,
            106,
            width - 360,
            declaration.root().text("title").unwrap_or("Restoration presets"),
            24,
            true,
            WHITE,
        );
        if let Some(summary) = declaration.root().text("summary") {
            c.txt(first, 142, width - 360, summary, 14, false, SOFT);
        }
        self.btn(
            c,
            x + width - 330,
            102,
            182,
            38,
            "presets:restore",
            "Restore workspace",
            0,
        );
        self.btn(c, x + width - 140, 102, 116, 38, "presets:back", "Back", 0);

        // The catalog, paged the way the operations page pages its choices.
        c.txt(first, 190, column, &catalog_label, 15, true, CYAN);
        let shown = self.presets.shown();
        let last = self.presets.last_page();
        let pager = column - 96;
        let segment = ((pager - 8 * (PRESET_PER_PAGE as i32 - 1)) / PRESET_PER_PAGE as i32).max(60);
        for (index, label) in labels
            .iter()
            .skip(shown)
            .take(PRESET_PER_PAGE)
            .enumerate()
        {
            let selected = selected_index == shown + index;
            self.btn(
                c,
                first + (segment + 8) * index as i32,
                218,
                segment,
                38,
                &format!("presets:preset:{index}"),
                label,
                if selected { 2 } else { 0 },
            );
        }
        if self.presets.page > 0 {
            self.btn(c, first + column - 84, 218, 40, 38, "presets:prev", "‹", 0);
        }
        if self.presets.page < last {
            self.btn(c, first + column - 40, 218, 40, 38, "presets:next", "›", 0);
        }
        c.txt(
            first,
            268,
            column,
            &format!("{}   ·   tuned for {}", preset.class.name(), preset.label),
            14,
            false,
            SOFT,
        );
        c.txt(first, 292, column, preset.description, 13, false, MUTED);

        // The recipe the declaration asks the workspace to read out. Every
        // readout is one the declaration names: the group's own children are
        // walked in declaration order and each is matched to the row the
        // surface built for the setting that child's field names, so a row
        // the declaration no longer carries is never drawn.
        let recipe_label = declaration
            .node(PRESET_RECIPE_GROUP)
            .and_then(|node| node.text("label"))
            .unwrap_or("Recipe");
        c.txt(first, 330, column, recipe_label, 15, true, CYAN);
        let cell = (column - 16) / 2;
        let mut drawn = 0usize;
        if let Some(group) = declaration.node(PRESET_RECIPE_GROUP) {
            for index in &group.children {
                let Some(field) = declaration.nodes[*index].text("field") else {
                    continue;
                };
                let Some(row) = rows.iter().find(|row| row.field == field) else {
                    continue;
                };
                let slot = (drawn % 2) as i32;
                let line = (drawn / 2) as i32;
                drawn += 1;
                c.txt(
                    first + slot * (cell + 16),
                    358 + line * 30,
                    cell - 90,
                    &row.label,
                    14,
                    false,
                    SOFT,
                );
                c.txt(
                    first + slot * (cell + 16) + cell - 86,
                    358 + line * 30,
                    86,
                    &row.value,
                    14,
                    false,
                    WHITE,
                );
            }
        }

        // The picture height a plan may be asked for, and the commands
        // the declaration carries for this workspace.
        c.txt(first, 514, column, "Requested picture height", 14, false, SOFT);
        let focused = self.presets.editing;
        c.panel(first, 538, 150, 34, 8, FIELD, if focused { CYAN } else { LINE });
        c.txt(
            first + 10,
            546,
            130,
            if self.presets.height.is_empty() {
                "the preset default"
            } else {
                &self.presets.height
            },
            14,
            false,
            if self.presets.height.is_empty() {
                MUTED
            } else {
                WHITE
            },
        );
        self.hit(c, first, 538, 150, 34, "presets:height");
        self.btn(c, first + 160, 538, 128, 34, "presets:apply", "Build the plan", 0);
        self.btn(c, first + 296, 538, 86, 34, "presets:refine", "Refine", 0);
        self.btn(c, first + 390, 538, 118, 34, "presets:export", "Export plan", 0);

        // Source and output media files for running the preset end-to-end.
        let src_shown = self.presets_media_source();
        let out_shown = if !self.presets.output.is_empty() {
            self.presets.output.clone()
        } else {
            self.restore.output.clone()
        };
        c.txt(first, 582, 80, "Source", 13, false, SOFT);
        c.panel(first + 60, 578, column - 196, 28, 8, FIELD, LINE);
        c.txt(
            first + 68,
            584,
            column - 212,
            if src_shown.is_empty() { "not chosen" } else { &src_shown },
            13,
            false,
            if src_shown.is_empty() { MUTED } else { WHITE },
        );
        self.btn(c, first + column - 128, 578, 128, 28, "presets:source", "Choose a file", 0);

        c.txt(first, 616, 80, "Output", 13, false, SOFT);
        c.panel(first + 60, 612, column - 196, 28, 8, FIELD, LINE);
        c.txt(
            first + 68,
            618,
            column - 212,
            if out_shown.is_empty() { "not chosen" } else { &out_shown },
            13,
            false,
            if out_shown.is_empty() { MUTED } else { WHITE },
        );
        self.btn(c, first + column - 128, 612, 128, 28, "presets:output", "Choose a file", 0);

        self.btn(
            c,
            first,
            648,
            188,
            34,
            "presets:run",
            if self.presets.running { "Restoring media..." } else { "Restore media" },
            1,
        );
        if !self.presets.failure.is_empty() {
            c.txt(first + 198, 654, column - 198, &self.presets.failure, 13, false, AMBER);
        }

        // What the selection is, the recipe the work will use and where the
        // exported document went.
        c.txt(second, 190, column, "Selection", 15, true, CYAN);
        c.panel(second, 218, column, 106, 12, 0x0b1626, LINE);
        c.txt(second + 16, 232, 110, "Preset", 14, false, MUTED);
        c.txt(
            second + 132,
            232,
            column - 148,
            preset.label,
            14,
            false,
            WHITE,
        );
        c.txt(second + 16, 258, 110, "Material", 14, false, MUTED);
        c.txt(
            second + 132,
            258,
            column - 148,
            preset.class.name(),
            14,
            false,
            WHITE,
        );
        c.txt(second + 16, 284, 110, "Plan", 14, false, MUTED);
        c.txt(
            second + 132,
            284,
            column - 148,
            &match plan {
                Some(plan) => format!("{} × {} to {} × {}", plan.sw, plan.sh, plan.ow, plan.oh),
                None => "no plan built yet".to_owned(),
            },
            14,
            false,
            WHITE,
        );

        c.txt(second, 348, column, "The recipe the work will use", 15, true, CYAN);
        c.panel(second, 376, column, 106, 12, 0x0b1626, LINE);
        c.txt(
            second + 16,
            390,
            column - 32,
            &recipe_head,
            14,
            false,
            WHITE,
        );
        c.txt(
            second + 16,
            416,
            column - 32,
            &recipe_tail,
            14,
            false,
            WHITE,
        );
        c.txt(second + 16, 442, column - 32, &refinement_line, 14, false, SOFT);

        c.txt(second, 506, column, "Restored output", 15, true, CYAN);
        c.panel(second, 534, column, 96, 12, 0x0b1626, LINE);
        let outcome_line = match self.presets.surface.last_outcome() {
            Some(o) => format!(
                "{} pictures restored ({} × {}) · jitter {:.2} -> {:.2} px",
                o.report.frames,
                o.plan.ow,
                o.plan.oh,
                o.report.tbc.before.jitter,
                o.report.tbc.after.jitter,
            ),
            None => "No preset media restoration has run yet".to_owned(),
        };
        c.txt(
            second + 16,
            548,
            column - 32,
            &outcome_line,
            14,
            true,
            if self.presets.surface.last_outcome().is_some() { GREEN } else { MUTED },
        );
        c.txt(
            second + 16,
            578,
            column - 32,
            if written.is_empty() {
                "Choose a source and output file, then Restore media."
            } else {
                &written
            },
            13,
            false,
            if written.is_empty() { SOFT } else { WHITE },
        );
    }
}

/// The hit key one declared control carries. A switch names no field, so its
/// key carries an empty one.
fn control_key(command: &str, field: &str) -> String {
    format!("restore:ctl:{command}:{field}")
}