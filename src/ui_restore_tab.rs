// The Restore tab: the legacy intake, the restoration presets and the VHS
// restoration pass, on one page.
//
// The page hosts the two restore widget surfaces - the preset catalog and
// the VHS restoration surface - and runs the legacy intake through the same
// operation the command line and the bridge run it through, so the answer of
// the page is the answer of the program. Included inside ui.rs; matches the
// existing dark-slate PANEL/FIELD/CYAN/AMBER UI style.
use crate::dazzle_restore_widgets::{RestorePresetsSurface, RecipeRow, VhsRestoreSurface};
use crate::legacy_intake;
use crate::restore_presets::{Plan, Refinement};
use crate::vhs_restore::{self, HeadSwitch, Report};

/// Which of the three restoration works the page carries.
#[derive(PartialEq, Clone, Copy, Default)]
enum RestoreMode {
    /// The legacy intake survey of a tape.
    #[default]
    Intake,
    /// The restoration preset catalog and the plan it builds.
    Presets,
    /// The VHS restoration pass over a loaded capture.
    Restore,
}

/// The tape restoration panel carries: the legacy intake source, the
/// restoration preset plan and the VHS restoration settings.
struct RestorePanel {
    /// Which of the three works the page carries.
    mode: RestoreMode,
    /// The tape the intake surveys.
    intake_source: String,
    /// What the last survey reported.
    intake_result: String,
    /// The preset surface over the catalog.
    presets: RestorePresetsSurface,
    /// The source width the plan is built over.
    width: String,
    /// The source height the plan is built over.
    height: String,
    /// The output height the plan drives, when one is asked for.
    target: String,
    /// Which field the keyboard types into.
    editing: String,
    /// What the last plan, refinement or export reported.
    plan_result: String,
    /// The capture the restoration pass reads.
    capture_source: String,
    /// The restoration surface over the loaded pictures.
    vhs: VhsRestoreSurface,
    /// What the last restoration pass reported.
    vhs_result: String,
}

impl Default for RestorePanel {
    fn default() -> Self {
        RestorePanel {
            mode: RestoreMode::default(),
            intake_source: String::new(),
            intake_result: String::new(),
            presets: RestorePresetsSurface::new(),
            width: String::new(),
            height: String::new(),
            target: String::new(),
            editing: String::new(),
            plan_result: String::new(),
            capture_source: String::new(),
            vhs: VhsRestoreSurface::new(Vec::new()),
            vhs_result: String::new(),
        }
    }
}

/// Clip a line to the width the result panel shows without an ellipsis.
fn restore_clip(text: &str, width: usize) -> String {
    if text.chars().count() <= width {
        return text.to_owned();
    }
    text.chars().take(width.saturating_sub(1)).collect::<String>() + "…"
}

/// The survey answer of the intake, as the lines the result panel shows.
fn restore_intake_answer(answer: &serde_json::Value) -> String {
    let count = answer.get("sources").and_then(|v| v.as_u64()).unwrap_or(0);
    let mut lines = vec![format!(
        "{count} source{} surveyed",
        if count == 1 { "" } else { "s" }
    )];
    let files = answer.get("files").and_then(|v| v.as_array());
    for file in files.into_iter().flatten() {
        let path = file.get("path").and_then(|v| v.as_str()).unwrap_or("?");
        lines.push(restore_clip(path, 62));
        if let Some(error) = file.get("error").and_then(|v| v.as_str()) {
            lines.push(format!("  Error: {}", restore_clip(error, 56)));
            continue;
        }
        let Some(survey) = file.get("survey") else { continue };
        let family = survey.get("family").and_then(|v| v.as_str()).unwrap_or("?");
        let size = survey.get("size").and_then(|v| v.as_u64()).unwrap_or(0);
        lines.push(format!("  Family {family} - {size} bytes"));
        match survey.get("video") {
            Some(video) if !video.is_null() => {
                let codec = video.get("codec").and_then(|v| v.as_str()).unwrap_or("?");
                let width = video.get("width").and_then(|v| v.as_u64()).unwrap_or(0);
                let height = video.get("height").and_then(|v| v.as_u64()).unwrap_or(0);
                let fps = video.get("fps").and_then(|v| v.as_str()).unwrap_or("?");
                let interlaced = video
                    .get("interlaced")
                    .and_then(|v| v.as_bool())
                    .unwrap_or(false);
                lines.push(format!(
                    "  Video {codec} {width}x{height} {fps}{}",
                    if interlaced { " interlaced" } else { "" }
                ));
            }
            _ => lines.push("  Video none found".to_owned()),
        }
        let audio = survey.get("audio").and_then(|v| v.as_array());
        for track in audio.into_iter().flatten() {
            let codec = track.get("codec").and_then(|v| v.as_str()).unwrap_or("?");
            let rate = track.get("sample_rate").and_then(|v| v.as_u64()).unwrap_or(0);
            let channels = track.get("channels").and_then(|v| v.as_u64()).unwrap_or(0);
            lines.push(format!("  Audio {codec} {rate} Hz {channels} ch"));
        }
        if let Some(timecode) = survey.get("timecode").filter(|v| !v.is_null()) {
            let field = |name: &str| timecode.get(name).and_then(|v| v.as_u64()).unwrap_or(0);
            let drop = timecode
                .get("drop_frame")
                .and_then(|v| v.as_bool())
                .unwrap_or(false);
            lines.push(format!(
                "  Timecode {:02}:{:02}:{:02}:{:02}{}",
                field("hours"),
                field("minutes"),
                field("seconds"),
                field("frames"),
                if drop { " drop" } else { "" }
            ));
        }
        let frames = survey.get("frames").and_then(|v| v.as_u64()).unwrap_or(0);
        let duration = survey.get("duration_ms").and_then(|v| v.as_u64()).unwrap_or(0);
        lines.push(format!("  {frames} frames - {duration} ms"));
        if let Some(demux) = file.get("demux") {
            let packets = demux.get("packets").and_then(|v| v.as_u64()).unwrap_or(0);
            let video = demux.get("video_packets").and_then(|v| v.as_u64()).unwrap_or(0);
            let audio = demux.get("audio_packets").and_then(|v| v.as_u64()).unwrap_or(0);
            lines.push(format!("  Demux {packets} packets - {video} video, {audio} audio"));
        }
    }
    lines.join("\n")
}

/// The refinement as the lines the result panel shows.
fn restore_refinement_lines(refinement: Option<&Refinement>, lines: &mut Vec<String>) {
    match refinement {
        Some(refinement) if refinement.advised => {
            for (name, value) in &refinement.applied {
                lines.push(format!("  Advisor {name} {value}"));
            }
        }
        Some(_) => lines.push("  The deterministic recipe stands".to_owned()),
        None => {}
    }
    if let Some(refused) = refinement.and_then(|refinement| refinement.refused.as_deref()) {
        lines.push(format!("  Refused: {}", restore_clip(refused, 56)));
    }
}

/// The plan and the recipe, as the lines the result panel shows.
fn restore_plan_answer(
    label: &str,
    description: &str,
    plan: &Plan,
    rows: &[RecipeRow],
    refinement: Option<&Refinement>,
) -> String {
    let mut lines = vec![
        restore_clip(label, 62),
        restore_clip(description, 62),
        format!(
            "Source {}x{} -> output {}x{}",
            plan.sw, plan.sh, plan.ow, plan.oh
        ),
        "Recipe".to_owned(),
    ];
    for row in rows {
        lines.push(format!("  {}: {}", row.label, restore_clip(&row.value, 50)));
    }
    restore_refinement_lines(refinement, &mut lines);
    lines.join("\n")
}

/// The restoration report, as the lines the result panel shows.
fn restore_report_answer(report: &Report) -> String {
    let row = |name: &str, before: f64, after: f64| {
        format!("{name:<15}{before:>10.3}{after:>10.3}")
    };
    let count = |name: &str, before: usize, after: usize| {
        format!("{name:<15}{before:>10}{after:>10}")
    };
    let mut lines = vec![
        format!("{} pictures over {} workers", report.frames, report.workers),
        format!("Field order: {}", report.field_order.label()),
        format!("{:<15}{:>10}{:>10}", "measure", "before", "after"),
        row("combing", report.before.combing, report.after.combing),
        row("luma noise", report.before.luma_noise, report.after.luma_noise),
        row(
            "chroma noise",
            report.before.chroma_noise,
            report.after.chroma_noise,
        ),
        row("jitter", report.before.jitter, report.after.jitter),
        row(
            "tracking error",
            report.before.tracking_error,
            report.after.tracking_error,
        ),
        row("hum level", report.before.hum_level, report.after.hum_level),
        row("hiss level", report.before.hiss_level, report.after.hiss_level),
        count(
            "head switch",
            report.before.head_switch_lines,
            report.after.head_switch_lines,
        ),
        count("clicks", report.before.clicks, report.after.clicks),
        row("peak", report.before.peak, report.after.peak),
    ];
    if report.advised {
        lines.push("An advisor contributed to this pass".to_owned());
    }
    lines.join("\n")
}

impl App {
    /// Survey the tape the intake field names, through the operation the
    /// command line and the bridge run it through.
    fn restore_survey(&mut self) -> R<()> {
        let source = self.restore.intake_source.trim().to_owned();
        if source.is_empty() {
            self.restore.intake_result = "Enter the tape path first".into();
            return Ok(());
        }
        match legacy_intake::operation(&serde_json::json!({"source": source})) {
            Ok(answer) => self.restore.intake_result = restore_intake_answer(&answer),
            Err(error) => self.restore.intake_result = error,
        }
        Ok(())
    }

    /// Build the plan for the selected preset over the source geometry.
    fn restore_plan(&mut self) -> R<()> {
        let width = self.restore.width.trim();
        let height = self.restore.height.trim();
        let source = if width.is_empty() && height.is_empty() {
            self.restore.presets.source()
        } else {
            (
                width
                    .parse::<u32>()
                    .map_err(|_| "The source width is not a number".to_owned())?,
                height
                    .parse::<u32>()
                    .map_err(|_| "The source height is not a number".to_owned())?,
            )
        };
        let target = if self.restore.target.trim().is_empty() {
            None
        } else {
            Some(
                self.restore
                    .target
                    .trim()
                    .parse::<u32>()
                    .map_err(|_| "The target height is not a number".to_owned())?,
            )
        };
        let plan = match self.restore.presets.build_plan(source, target) {
            Ok(plan) => plan,
            Err(error) => {
                self.restore.plan_result = error;
                return Ok(());
            }
        };
        let preset = self.restore.presets.preset();
        let rows = self.restore.presets.recipe_rows();
        let refinement = self.restore.presets.refinement();
        self.restore.plan_result = restore_plan_answer(
            preset.label,
            preset.description,
            &plan,
            &rows,
            refinement,
        );
        Ok(())
    }

    /// Refine the selected preset's recipe. Without an advisor - the AI
    /// switched off - the deterministic recipe stands.
    fn restore_refine(&mut self) -> R<()> {
        let refinement = self.restore.presets.refine(None);
        let preset = self.restore.presets.preset();
        match self.restore.presets.plan() {
            Some(plan) => {
                let rows = self.restore.presets.recipe_rows();
                self.restore.plan_result = restore_plan_answer(
                    preset.label,
                    preset.description,
                    &plan,
                    &rows,
                    Some(&refinement),
                );
            }
            None => {
                let mut lines = vec!["Refinement".to_owned()];
                restore_refinement_lines(Some(&refinement), &mut lines);
                self.restore.plan_result = lines.join("\n");
            }
        }
        Ok(())
    }

    /// The plan and the recipe as an exportable document.
    fn restore_export_plan(&mut self) -> R<()> {
        match self.restore.presets.export() {
            Ok(document) => {
                self.restore.plan_result =
                    serde_json::to_string_pretty(document).unwrap_or_default();
            }
            Err(error) => self.restore.plan_result = error,
        }
        Ok(())
    }

    /// Load a capture and hand its pictures to the restoration surface,
    /// carrying the choices the previous surface held.
    fn restore_load(&mut self) -> R<()> {
        let source = self.restore.capture_source.trim().to_owned();
        if source.is_empty() {
            self.restore.vhs_result = "Enter the capture path first".into();
            return Ok(());
        }
        let tape = match vhs_restore::read_container(std::path::Path::new(&source)) {
            Ok(tape) => tape,
            Err(error) => {
                self.restore.vhs_result = error;
                return Ok(());
            }
        };
        let previous =
            std::mem::replace(&mut self.restore.vhs, VhsRestoreSurface::new(Vec::new()));
        let settings = previous.settings();
        // The values handed back are the canonical forms the surface parses,
        // so none of these choices can fail.
        let head_switch = match settings.picture.head_switch {
            HeadSwitch::Auto => "auto".to_owned(),
            HeadSwitch::Off => "off".to_owned(),
            HeadSwitch::Lines(rows) => rows.to_string(),
        };
        let _ = self.restore.vhs.set_deinterlace(settings.picture.deinterlace.label());
        let _ = self.restore.vhs.set_head_switch(&head_switch);
        let _ = self.restore.vhs
            .set_chroma_alignment(if settings.picture.chroma_alignment { "on" } else { "off" });
        self.restore.vhs_result = format!(
            "{}x{} - {} pictures loaded",
            tape.width,
            tape.height,
            tape.frames.len()
        );
        Ok(())
    }

    /// Run the restoration pass over the loaded pictures.
    fn restore_run(&mut self) -> R<()> {
        if self.restore.vhs.frames().is_empty() {
            self.restore.vhs_result = "Load a capture first".into();
            return Ok(());
        }
        match self.restore.vhs.restore() {
            Ok(report) => self.restore.vhs_result = restore_report_answer(&report),
            Err(error) => self.restore.vhs_result = error,
        }
        Ok(())
    }

    /// The last report as an exportable document.
    fn restore_export_report(&mut self) -> R<()> {
        match self.restore.vhs.export() {
            Ok(document) => {
                self.restore.vhs_result =
                    serde_json::to_string_pretty(document).unwrap_or_default();
            }
            Err(error) => self.restore.vhs_result = error,
        }
        Ok(())
    }

    /// The action of the tape restoration panel.
    fn restore_action(&mut self, key: &str) -> R<()> {
        if key == "restore_page" {
            self.page = Page::Restore;
            self.restore.editing.clear();
            return Ok(());
        }
        match key {
            "restore:mode:intake" => {
                self.restore.mode = RestoreMode::Intake;
                self.restore.editing.clear();
                return Ok(());
            }
            "restore:mode:presets" => {
                self.restore.mode = RestoreMode::Presets;
                self.restore.editing.clear();
                return Ok(());
            }
            "restore:mode:restore" => {
                self.restore.mode = RestoreMode::Restore;
                self.restore.editing.clear();
                return Ok(());
            }
            "restore:intake:source" => {
                self.restore.editing = "intake_source".into();
                return Ok(());
            }
            "restore:intake:survey" => return self.restore_survey(),
            "restore:presets:field:width" => {
                self.restore.editing = "width".into();
                return Ok(());
            }
            "restore:presets:field:height" => {
                self.restore.editing = "height".into();
                return Ok(());
            }
            "restore:presets:field:target" => {
                self.restore.editing = "target".into();
                return Ok(());
            }
            "restore:presets:plan" => return self.restore_plan(),
            "restore:presets:refine" => return self.restore_refine(),
            "restore:presets:export" => return self.restore_export_plan(),
            "restore:vhs:source" => {
                self.restore.editing = "capture_source".into();
                return Ok(());
            }
            "restore:vhs:load" => return self.restore_load(),
            "restore:vhs:restore" => return self.restore_run(),
            "restore:vhs:export" => return self.restore_export_report(),
            _ => {}
        }
        if let Some(index) = key.strip_prefix("restore:presets:select:") {
            let index: usize = index
                .parse()
                .map_err(|_| "The preset index is not a number".to_owned())?;
            let catalog = self.restore.presets.catalog();
            let preset = catalog
                .get(index)
                .ok_or("The catalog carries no such preset")?;
            self.restore.presets.select(preset.id)?;
            self.restore.plan_result = format!(
                "{} - {}",
                preset.label,
                restore_clip(preset.description, 48)
            );
            self.restore.editing.clear();
            return Ok(());
        }
        if let Some(control) = key.strip_prefix("restore:vhs:option:") {
            let (name, value) = control
                .split_once(':')
                .ok_or("The control names no value")?;
            match name {
                "field_order" => self.restore.vhs.set_field_order(value)?,
                "deinterlace" => self.restore.vhs.set_deinterlace(value)?,
                "head_switch" => self.restore.vhs.set_head_switch(value)?,
                "chroma_alignment" => self.restore.vhs.set_chroma_alignment(value)?,
                other => {
                    return Err(format!(
                        "The restoration panel carries no {other} control"
                    ))
                }
            }
            // The surface drops the report of the previous pass with the
            // choice, so the stale answer goes with it.
            self.restore.vhs_result.clear();
            return Ok(());
        }
        Err("Unknown restoration control".into())
    }

    /// The keyboard of the tape restoration panel.
    fn restore_input(&mut self, s: &str) {
        let field = match self.restore.editing.as_str() {
            "intake_source" => &mut self.restore.intake_source,
            "width" => &mut self.restore.width,
            "height" => &mut self.restore.height,
            "target" => &mut self.restore.target,
            "capture_source" => &mut self.restore.capture_source,
            _ => return,
        };
        for ch in s.chars() {
            if ch == '\u{8}' {
                field.pop();
            } else if !ch.is_control() && field.len() < 400 {
                field.push(ch);
            }
        }
    }

    /// One labelled text field of the panel; the keyboard types into the
    /// field the last click named.
    fn restore_field(
        &mut self,
        c: &mut Canvas,
        x: i32,
        y: i32,
        w: i32,
        key: &str,
        field: &str,
        label: &str,
    ) {
        let value = match field {
            "intake_source" => self.restore.intake_source.clone(),
            "width" => self.restore.width.clone(),
            "height" => self.restore.height.clone(),
            "target" => self.restore.target.clone(),
            "capture_source" => self.restore.capture_source.clone(),
            _ => String::new(),
        };
        let active = self.restore.editing == field;
        c.txt(x, y, w, label, 14, true, WHITE);
        self.btn(
            c,
            x,
            y + 20,
            w,
            32,
            key,
            if value.is_empty() {
                "Click to enter"
            } else {
                &value
            },
            if active { 2 } else { 0 },
        );
    }

    /// One row of choice buttons: the label above, the values below.
    fn restore_options(
        &mut self,
        c: &mut Canvas,
        x: i32,
        y: i32,
        w: i32,
        label: &str,
        keys: &[(&str, &str)],
        on: impl Fn(&str) -> bool,
    ) {
        c.txt(x, y, w, label, 14, true, WHITE);
        let width = (w / keys.len().max(1) as i32).max(60);
        for (index, item) in keys.iter().enumerate() {
            let (key, value) = *item;
            let selected = on(value);
            self.btn(
                c,
                x + index as i32 * width,
                y + 20,
                width - 6,
                32,
                key,
                value,
                if selected { 2 } else { 0 },
            );
        }
    }

    /// The legacy intake controls.
    fn draw_restore_intake(&mut self, c: &mut Canvas, x: i32, y: i32, w: i32) {
        self.restore_field(
            c,
            x,
            y,
            w,
            "restore:intake:source",
            "intake_source",
            "Tape to survey",
        );
        let row = y + 66;
        self.btn(c, x, row, 170, 34, "restore:intake:survey", "Survey tape", 1);
        c.txt(
            x,
            row + 52,
            w,
            "The tape is surveyed from its own headers: the family,",
            13,
            false,
            MUTED,
        );
        c.txt(
            x,
            row + 70,
            w,
            "the streams, the timecode and the frame packets.",
            13,
            false,
            MUTED,
        );
    }

    /// The restoration preset controls.
    fn draw_restore_presets(&mut self, c: &mut Canvas, x: i32, y: i32, w: i32) {
        c.txt(x, y, w, "Preset catalog", 15, true, WHITE);
        let selected = self.restore.presets.selected_index();
        let labels = self.restore.presets.catalog_labels();
        let mut row = y + 22;
        for (index, label) in labels.iter().enumerate() {
            self.btn(
                c,
                x,
                row,
                w,
                26,
                &format!("restore:presets:select:{index}"),
                label,
                if index == selected { 2 } else { 0 },
            );
            row += 30;
        }
        row += 10;
        c.txt(x, row, w, "Source geometry", 15, true, WHITE);
        row += 22;
        self.restore_field(
            c,
            x,
            row,
            w / 2 - 8,
            "restore:presets:field:width",
            "width",
            "Source width",
        );
        self.restore_field(
            c,
            x + w / 2 + 8,
            row,
            w / 2 - 8,
            "restore:presets:field:height",
            "height",
            "Source height",
        );
        row += 56;
        self.restore_field(
            c,
            x,
            row,
            w / 2 - 8,
            "restore:presets:field:target",
            "target",
            "Target height",
        );
        row += 56;
        self.btn(c, x, row, 130, 34, "restore:presets:plan", "Build plan", 1);
        self.btn(c, x + 140, row, 130, 34, "restore:presets:refine", "Refine", 0);
        self.btn(c, x + 280, row, 140, 34, "restore:presets:export", "Export plan", 0);
    }

    /// The VHS restoration controls.
    fn draw_restore_vhs(&mut self, c: &mut Canvas, x: i32, y: i32, w: i32) {
        self.restore_field(
            c,
            x,
            y,
            w,
            "restore:vhs:source",
            "capture_source",
            "Capture to restore",
        );
        let mut row = y + 66;
        self.btn(c, x, row, 150, 34, "restore:vhs:load", "Load capture", 1);
        let loaded = self.restore.vhs.frames().len();
        c.txt(
            x + 166,
            row + 8,
            w - 166,
            &format!("{loaded} pictures loaded"),
            13,
            false,
            if loaded > 0 { GREEN } else { MUTED },
        );
        row += 52;
        // The field order the loaded pictures carry; nothing is selected
        // until a capture is loaded.
        let order = self
            .restore
            .vhs
            .frames()
            .first()
            .map(|frame| frame.field_order.label())
            .unwrap_or("");
        self.restore_options(
            c,
            x,
            row,
            w,
            "Field order",
            &[
                ("restore:vhs:option:field_order:unknown", "unknown"),
                ("restore:vhs:option:field_order:progressive", "progressive"),
                ("restore:vhs:option:field_order:top", "top"),
                ("restore:vhs:option:field_order:bottom", "bottom"),
            ],
            |value| !order.is_empty() && order == value,
        );
        row += 56;
        let deinterlace = self.restore.vhs.settings().picture.deinterlace;
        self.restore_options(
            c,
            x,
            row,
            w,
            "Deinterlace",
            &[
                ("restore:vhs:option:deinterlace:none", "none"),
                ("restore:vhs:option:deinterlace:bob", "bob"),
                ("restore:vhs:option:deinterlace:blend", "blend"),
                ("restore:vhs:option:deinterlace:adaptive", "adaptive"),
            ],
            |value| deinterlace.label() == value,
        );
        row += 56;
        let head_switch = match self.restore.vhs.settings().picture.head_switch {
            HeadSwitch::Auto => "auto",
            HeadSwitch::Off => "off",
            HeadSwitch::Lines(_) => "",
        };
        self.restore_options(
            c,
            x,
            row,
            w,
            "Head switch",
            &[
                ("restore:vhs:option:head_switch:auto", "auto"),
                ("restore:vhs:option:head_switch:off", "off"),
            ],
            |value| !head_switch.is_empty() && head_switch == value,
        );
        row += 56;
        let aligned = self.restore.vhs.settings().picture.chroma_alignment;
        self.restore_options(
            c,
            x,
            row,
            w,
            "Chroma alignment",
            &[
                ("restore:vhs:option:chroma_alignment:off", "off"),
                ("restore:vhs:option:chroma_alignment:on", "on"),
            ],
            |value| aligned == (value == "on"),
        );
        row += 56;
        self.btn(c, x, row, 150, 34, "restore:vhs:restore", "Restore tape", 1);
        self.btn(c, x + 160, row, 160, 34, "restore:vhs:export", "Export report", 0);
    }

    /// The tape restoration panel, drawn.
    fn draw_restore_tab(&mut self, c: &mut Canvas, w: i32, h: i32) {
        let top = 118;
        let bottom = h - 56;
        let ph = bottom - 96 - top;
        let lw = 552;
        let rx = 24 + lw + 48;
        let rw = w - rx - 24;
        c.icon(33, top - 30, "controls", CYAN);
        c.txt(57, top - 42, 240, "Tape Restoration", 21, true, WHITE);
        self.btn(c, 320, top - 44, 104, 28, "close", "Back", 0);
        self.btn(c, w - 164, top - 44, 140, 28, "operations_page", "Operations", 0);
        // The three works of the page, switched from the control panel.
        c.panel(24, top, lw, ph, 14, PANEL, LINE);
        let x = 48;
        let sw = lw - 48;
        let mut row = top + 12;
        let modes = [
            ("restore:mode:intake", "Legacy intake", RestoreMode::Intake, 132),
            ("restore:mode:presets", "Presets", RestoreMode::Presets, 96),
            ("restore:mode:restore", "Restore", RestoreMode::Restore, 96),
        ];
        let mut bx = x;
        for (key, label, mode, width) in modes {
            self.btn(
                c,
                bx,
                row,
                width,
                30,
                key,
                label,
                if self.restore.mode == mode { 2 } else { 0 },
            );
            bx += width + 8;
        }
        row += 46;
        match self.restore.mode {
            RestoreMode::Intake => self.draw_restore_intake(c, x, row, sw),
            RestoreMode::Presets => self.draw_restore_presets(c, x, row, sw),
            RestoreMode::Restore => self.draw_restore_vhs(c, x, row, sw),
        }
        // The answer of the last work, on the right.
        c.panel(rx, top, rw, ph, 14, PANEL, LINE);
        let x2 = rx + 24;
        let sw2 = rw - 48;
        let (title, body) = match self.restore.mode {
            RestoreMode::Intake => ("Intake survey", self.restore.intake_result.as_str()),
            RestoreMode::Presets => ("Plan and recipe", self.restore.plan_result.as_str()),
            RestoreMode::Restore => ("Restoration report", self.restore.vhs_result.as_str()),
        };
        c.txt(x2, top + 14, sw2, title, 15, true, WHITE);
        if body.is_empty() {
            c.txt(x2, top + 44, sw2, "Nothing has run yet.", 13, false, MUTED);
        } else {
            let mut ry = top + 44;
            for line in body.lines() {
                if ry + 18 > bottom - 16 {
                    break;
                }
                c.txt(x2, ry, sw2, line, 13, false, SOFT);
                ry += 18;
            }
        }
    }
}