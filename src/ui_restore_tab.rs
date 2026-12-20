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

use crate::dazzle_restore_widgets::{RestorePresetsSurface, VhsRestoreSurface};
use crate::design_widgets::Declaration;
use crate::restore_presets::Recipe;
use crate::vhs_restore::{self, Report};
use std::path::Path;

/// The declaration groups whose controls the restore workspace draws.
const FIELD_ORDER_GROUP: &str = "content.disc-library.vhs_restore.field_order";
const DEINTERLACE_GROUP: &str = "content.disc-library.vhs_restore.deinterlace";
const CORRECTION_GROUP: &str = "content.disc-library.vhs_restore.correction";
const TIME_BASE_GROUP: &str = "content.disc-library.vhs_restore.time_base";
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

/// What one restore pass leaves behind: the report it measured and the file it
/// wrote.
struct RestoreOutcome {
    report: Report,
    written: String,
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
}

impl Default for RestorePanel {
    fn default() -> Self {
        Self {
            surface: VhsRestoreSurface::new(Vec::new()),
            source: String::new(),
            output: String::new(),
            editing: String::new(),
            typed: BTreeMap::new(),
            outcome: None,
            failure: String::new(),
            running: false,
            receiver: None,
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
    failure: String,
    /// Where the last exported plan document went.
    written: String,
}

impl Default for RestorePresetsPanel {
    fn default() -> Self {
        Self {
            surface: RestorePresetsSurface::new(),
            page: 0,
            height: String::new(),
            editing: false,
            failure: String::new(),
            written: String::new(),
        }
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

    /// Send one declared command to the surface and keep what it reported.
    fn restore_command(&mut self, command: &str, field: &str) {
        match self.restore.surface.run(command, field) {
            Ok(()) => {
                self.restore.failure.clear();
                self.restore.typed.remove(command);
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
                if let Some(path) = pick(self.win, true, "Choose where the restored capture goes")
                {
                    self.restore.output = path.display().to_string();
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
                for frame in &mut tape.frames {
                    frame.field_order = order;
                }
                let report =
                    vhs_restore::restore_tape(&mut tape, &settings, None).map_err(|e| e.to_string())?;
                if output.is_empty() {
                    return Ok(RestoreOutcome {
                        report,
                        written: String::new(),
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

    /// Draw the capture, the geometry, the correction and the time-base
    /// correction, then the measured report of the last pass.
    ///
    /// The page is fixed and nothing scrolls. Three columns carry the controls
    /// because fifteen time-base controls and seven geometry controls do not
    /// fit two, and the measured report takes the band under the two columns
    /// that hold the time-base group.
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
            106,
            width - 360,
            declaration.root().text("title").unwrap_or("VHS restore"),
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
            "restore:presets",
            "Restoration presets",
            0,
        );
        self.btn(c, x + width - 140, 102, 116, 38, "restore:back", "Back", 0);

        // The capture and its destination lead the first column, because every
        // control beside them works on that capture.
        let mut y = 190;
        self.restore_path(c, first, y, column, "restore:source", "Source", "Choose a file");
        y += 62;
        self.restore_path(c, first, y, column, "restore:output", "Output", "Choose a folder");
        y += 62;
        y = self.restore_segments(c, declaration, FIELD_ORDER_GROUP, first, y, column);
        y = self.restore_segments(c, declaration, DEINTERLACE_GROUP, first, y, column);
        self.restore_switch_group(c, declaration, CORRECTION_GROUP, first, y, column);

        // The time-base group is one group, so its heading spans the two
        // columns its switches and its numbers are drawn in.
        c.txt(
            second,
            190,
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
        let mut ry = 218;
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
            ry += 44;
        }
        let mut ny = 218;
        for (control, shown) in numbers.iter().zip(&shown) {
            c.txt(third, ny + 9, 190, &control.label, 14, false, SOFT);
            let focused = self.restore.editing == control.command;
            c.panel(third + 196, ny, 156, 34, 8, FIELD, LINE);
            c.txt(
                third + 206,
                ny + 8,
                136,
                shown,
                14,
                false,
                if focused { CYAN } else { WHITE },
            );
            self.hit(
                c,
                third + 196,
                ny,
                156,
                34,
                &format!("restore:num:{}:edit", control.command),
            );
            ny += 38;
        }

        // The actions sit under the switches, and the measured report takes
        // the band under both time-base columns.
        let action_y = 500;
        self.btn(c, second, action_y, 160, 38, "restore:run", "Restore", 1);
        self.btn(c, second + 172, action_y, 172, 38, "restore:export", "Export report", 0);
        if !self.restore.failure.is_empty() {
            c.txt(second, action_y + 52, column * 2 + 24, &self.restore.failure, 14, false, AMBER);
        }
        self.restore_report(c, second, bottom - 110, column * 2 + 24);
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
    fn restore_report(&self, c: &mut Canvas, x: i32, y: i32, width: i32) {
        c.panel(x, y, width, 106, 12, 0x0b1626, LINE);
        let Some(outcome) = &self.restore.outcome else {
            c.txt(x + 16, y + 14, width - 32, "No restoration has run yet", 15, true, MUTED);
            c.txt(
                x + 16,
                y + 44,
                width - 32,
                "Choose a capture, then Restore. The measured report appears here.",
                14,
                false,
                SOFT,
            );
            return;
        };
        let report = &outcome.report;
        let after = &report.after;
        c.txt(
            x + 16,
            y + 12,
            width - 32,
            &format!(
                "{} pictures   ·   {}   ·   jitter {:.2} px before and {:.2} px after",
                report.frames,
                report.field_order.label(),
                report.tbc.before.jitter,
                report.tbc.after.jitter,
            ),
            15,
            true,
            GREEN,
        );
        c.txt(
            x + 16,
            y + 40,
            width - 32,
            &format!(
                "Combing {:.2}   Luma noise {:.2}   Chroma noise {:.2}   Tracking error {:.2}",
                after.combing, after.luma_noise, after.chroma_noise, after.tracking_error
            ),
            14,
            false,
            WHITE,
        );
        c.txt(
            x + 16,
            y + 66,
            width - 32,
            &format!(
                "Head-switch lines {}   Clicks {}   Peak {:.3}   Advised {}   Report document {}",
                after.head_switch_lines,
                after.clicks,
                after.peak,
                if report.advised { "yes" } else { "no" },
                if self.restore.surface.exported().is_some() {
                    "built"
                } else {
                    "not built"
                },
            ),
            14,
            false,
            SOFT,
        );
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
            "presets:height" => {
                self.presets.editing = true;
                Ok(())
            }
            "presets:apply" => {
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
                let target = if self.restore.source.is_empty() {
                    Path::new("restore-plan.json").to_path_buf()
                } else {
                    let mut target = PathBuf::from(&self.restore.source);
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
    /// builds and the document it exports.
    fn draw_restore_presets_tab(&mut self, c: &mut Canvas, w: i32, h: i32) {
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

        // The picture height a plan may be asked for, and the three commands
        // the declaration carries for this workspace.
        c.txt(first, 522, column, "Requested picture height", 14, false, SOFT);
        let focused = self.presets.editing;
        c.panel(first, 546, 160, 34, 8, FIELD, if focused { CYAN } else { LINE });
        c.txt(
            first + 10,
            554,
            140,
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
        self.hit(c, first, 546, 160, 34, "presets:height");
        self.btn(c, first + 180, 546, 150, 34, "presets:apply", "Build the plan", 1);
        self.btn(c, first + 342, 546, 120, 34, "presets:refine", "Refine", 0);
        if !self.presets.failure.is_empty() {
            c.txt(first, 600, column, &self.presets.failure, 14, false, AMBER);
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

        c.txt(second, 506, column, "Exported document", 15, true, CYAN);
        c.panel(second, 534, column, 60, 12, 0x0b1626, LINE);
        c.txt(
            second + 16,
            552,
            column - 32,
            if written.is_empty() {
                "No plan document has been exported yet"
            } else {
                &written
            },
            14,
            false,
            if written.is_empty() {
                MUTED
            } else {
                WHITE
            },
        );
    }
}

/// The hit key one declared control carries. A switch names no field, so its
/// key carries an empty one.
fn control_key(command: &str, field: &str) -> String {
    format!("restore:ctl:{command}:{field}")
}