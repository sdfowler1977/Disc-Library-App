// The Restore tab: the legacy intake, the restoration presets, tape
// calibration and the VHS restoration pass, on one fixed-layout page.
//
// The page hosts the restore widget surfaces - the preset catalog and the VHS
// restoration surface - and runs legacy intake and tape calibration through
// the exact operations the command line and the bridge execute. Included inside
// ui.rs; matches the existing dark-slate PANEL/FIELD/CYAN/AMBER UI style with
// segmented button groups, toggles, and layered sub-pages (no scrolling and no
// dropdown menus).
use crate::restore_widgets::{RecipeRow, RestorePresetsSurface, VhsRestoreSurface};
use crate::restore_presets::{Plan, Refinement};
use crate::vhs_calibration;
use crate::vhs_restore::{self, HeadSwitch, Report};

/// Which of the four tape works the page carries.
#[derive(PartialEq, Clone, Copy, Default, Debug)]
enum RestoreMode {
    /// The legacy intake survey of a tape or legacy disc media file.
    #[default]
    Intake,
    /// The restoration preset catalog and the plan it builds.
    Presets,
    /// Tape calibration: head-switch border, black/white IRE levels, and chroma alignment.
    Calibrate,
    /// The VHS restoration pass over a loaded capture.
    Restore,
}

/// Layered sub-pages for deep VHS restoration settings without scrolling.
#[derive(PartialEq, Clone, Copy, Default)]
enum VhsSubPage {
    /// Source/output paths, field order, deinterlace, head switch, and chroma alignment.
    #[default]
    Capture,
    /// Motion threshold, luma/chroma/temporal denoise, tracking, jitter limit, workers, advisor file, and time-base correction.
    Picture,
    /// Hum frequency & harmonics, broadband hiss, wow & flutter, click repair & threshold, and DC offset removal.
    Sound,
}

/// The tape restoration panel carries: the legacy intake source, the
/// restoration preset plan, tape calibration controls, and full VHS restoration settings.
struct RestorePanel {
    /// Which of the four works the page carries.
    mode: RestoreMode,
    /// Active sub-page inside the VHS restoration mode.
    vhs_tab: VhsSubPage,
    /// The tape or legacy file the intake surveys.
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
    /// Tape calibration controls (`vhs_calibration` parity).
    cal_source: String,
    cal_output: String,
    cal_size: String,
    cal_levels: String,
    cal_setup: String,
    cal_border: bool,
    cal_chroma: bool,
    cal_delay_limit: String,
    cal_reference: String,
    cal_crop_border: bool,
    cal_result: String,
    /// The capture the restoration pass reads.
    capture_source: String,
    /// The destination path where restored media is written.
    capture_output: String,
    /// Optional raw 4:2:0 geometry (`WIDTHxHEIGHT`) for headerless raw inputs.
    capture_size: String,
    /// Optional stored tuning proposal JSON file path (`--tune`).
    vhs_tune: String,
    /// Editable numeric/text representations for deep VHS restoration fields.
    vhs_head_switch_text: String,
    vhs_motion_text: String,
    vhs_luma_text: String,
    vhs_chroma_text: String,
    vhs_temporal_text: String,
    vhs_tracking_text: String,
    vhs_jitter_limit_text: String,
    vhs_workers_text: String,
    vhs_hum_text: String,
    vhs_hiss_text: String,
    vhs_wow_flutter_text: String,
    vhs_click_threshold_text: String,
    /// Optional field order selected before a capture is loaded.
    pending_field_order: Option<String>,
    /// Unmodified picture copies from the last loaded capture so repeated
    /// passes with updated settings restore from the original capture.
    original_frames: Vec<vhs_restore::Clip>,
    /// Unmodified decoded audio samples from the last loaded capture.
    original_audio: Vec<f32>,
    /// Unmodified multi-track media context from the last loaded capture.
    original_media: Option<crate::tape_media::LoadedMedia>,
    /// Decoded audio channel count of the loaded capture.
    audio_channels: usize,
    /// Decoded audio sample rate (Hz) of the loaded capture.
    audio_sample_rate: u32,
    /// Working decoded audio samples (cleaned when restoration runs).
    audio_samples: Vec<f32>,
    /// Working loaded media context preserving multi-track audio streams for MP4/MOV output.
    loaded_media: Option<crate::tape_media::LoadedMedia>,
    /// True when the current surface frames and audio reflect an active restoration pass.
    restored: bool,
    /// The restoration surface over the loaded pictures.
    vhs: VhsRestoreSurface,
    /// What the last restoration pass reported.
    vhs_result: String,
}

impl Default for RestorePanel {
    fn default() -> Self {
        let defaults = vhs_restore::Settings::default();
        RestorePanel {
            mode: RestoreMode::default(),
            vhs_tab: VhsSubPage::default(),
            intake_source: String::new(),
            intake_result: String::new(),
            presets: RestorePresetsSurface::new(),
            width: String::new(),
            height: String::new(),
            target: String::new(),
            editing: String::new(),
            plan_result: String::new(),
            cal_source: String::new(),
            cal_output: String::new(),
            cal_size: String::new(),
            cal_levels: "legal".to_owned(),
            cal_setup: "7.5".to_owned(),
            cal_border: true,
            cal_chroma: true,
            cal_delay_limit: "12".to_owned(),
            cal_reference: String::new(),
            cal_crop_border: false,
            cal_result: String::new(),
            capture_source: String::new(),
            capture_output: String::new(),
            capture_size: String::new(),
            vhs_tune: String::new(),
            vhs_head_switch_text: "auto".to_owned(),
            vhs_motion_text: format!("{}", defaults.picture.motion_threshold),
            vhs_luma_text: format!("{}", defaults.picture.luma_denoise),
            vhs_chroma_text: format!("{}", defaults.picture.chroma_denoise),
            vhs_temporal_text: format!("{}", defaults.picture.temporal_denoise),
            vhs_tracking_text: format!("{}", defaults.picture.tracking),
            vhs_jitter_limit_text: defaults.picture.jitter_limit.to_string(),
            vhs_workers_text: defaults.workers.to_string(),
            vhs_hum_text: "auto".to_owned(),
            vhs_hiss_text: format!("{}", defaults.sound.hiss),
            vhs_wow_flutter_text: format!("{}", defaults.sound.wow_flutter),
            vhs_click_threshold_text: format!("{}", defaults.sound.click_threshold),
            pending_field_order: None,
            original_frames: Vec::new(),
            original_audio: Vec::new(),
            original_media: None,
            audio_channels: 0,
            audio_sample_rate: 0,
            audio_samples: Vec::new(),
            loaded_media: None,
            restored: false,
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
    text.chars()
        .take(width.saturating_sub(1))
        .collect::<String>()
        + "…"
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
        let Some(survey) = file.get("survey") else {
            continue;
        };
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
            lines.push(format!(
                "  Demux {packets} packets - {video} video, {audio} audio"
            ));
        }
    }
    lines.join("\n")
}

/// Format a calibration operation report as labeled lines for the result panel.
fn restore_calibration_answer(report: &serde_json::Value) -> String {
    let w = report["width"].as_u64().unwrap_or(0);
    let h = report["height"].as_u64().unwrap_or(0);
    let ow = report["output_width"].as_u64().unwrap_or(w);
    let oh = report["output_height"].as_u64().unwrap_or(h);
    let pics = report["pictures"].as_u64().unwrap_or(0);
    let fmt = report["format"].as_str().unwrap_or("tape");
    let out = report["output"].as_str().unwrap_or("");
    let border = &report["border"];
    let levels = &report["levels"];
    let chroma = &report["chroma"];
    let verify = &report["verify"];
    let audio_n = report["audio_track_count"].as_u64().unwrap_or(0);
    let mut lines = vec![
        format!("Calibrated {w}x{h} -> {ow}x{oh} ({fmt}, {pics} pictures)"),
        format!("Output: {}", restore_clip(out, 54)),
        if border["found"].as_bool().unwrap_or(false) {
            format!(
                "Border: top {} · bottom {} lines (confidence {:.2}, cropped={})",
                border["top_lines"].as_u64().unwrap_or(0),
                border["bottom_lines"].as_u64().unwrap_or(0),
                border["confidence"].as_f64().unwrap_or(0.0),
                report["crop_border"].as_bool().unwrap_or(false),
            )
        } else {
            "Border: none detected".to_owned()
        },
        format!(
            "Levels: black {:.1} ({:.1} IRE) · white {:.1} ({:.1} IRE)",
            levels["black_code"].as_f64().unwrap_or(0.0),
            levels["black_ire"].as_f64().unwrap_or(0.0),
            levels["white_code"].as_f64().unwrap_or(0.0),
            levels["white_ire"].as_f64().unwrap_or(0.0),
        ),
        format!(
            "Gain: slope {:.3} · setup {:.1} IRE · crushed {:.1}% · clipped {:.1}%",
            levels["slope"].as_f64().unwrap_or(1.0),
            levels["setup_ire"].as_f64().unwrap_or(0.0),
            levels["crushed_blacks"].as_f64().unwrap_or(0.0) * 100.0,
            levels["clipped_whites"].as_f64().unwrap_or(0.0) * 100.0,
        ),
        format!(
            "Chroma drift: {:+.2} Cb / {:+.2} Cr · delay {:+.2} samples (limit {})",
            chroma["cb_drift"].as_f64().unwrap_or(0.0),
            chroma["cr_drift"].as_f64().unwrap_or(0.0),
            chroma["delay_samples"].as_f64().unwrap_or(0.0),
            chroma["delay_limit"].as_u64().unwrap_or(12),
        ),
        if chroma["phase_locked"].as_bool().unwrap_or(false) {
            format!(
                "Chroma phase: {:+.2} deg locked over {} samples",
                chroma["phase_error_deg"].as_f64().unwrap_or(0.0),
                chroma["phase_samples"].as_u64().unwrap_or(0),
            )
        } else {
            "Chroma phase: unlocked (no colour bar reference)".to_owned()
        },
        format!(
            "Verify residuals: drift {:.2} · phase {:.2} deg · black {:.2} code",
            verify["residual_drift"].as_f64().unwrap_or(0.0),
            verify["residual_phase_deg"].as_f64().unwrap_or(0.0),
            verify["residual_black_code"].as_f64().unwrap_or(0.0),
        ),
    ];
    if audio_n > 0 {
        lines.push(format!("Audio tracks preserved: {audio_n}"));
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

/// Format an exported preset document as human-readable lines.
fn restore_export_summary(title: &str, document: &serde_json::Value) -> String {
    let mut lines = vec![format!("Exported {title}")];
    if let Some(id) = document
        .pointer("/preset/id")
        .or_else(|| document.get("preset"))
        .or_else(|| document.get("id"))
        .and_then(|v| v.as_str())
    {
        lines.push(format!("  Preset: {id}"));
    }
    if let (Some(sw), Some(sh), Some(ow), Some(oh)) = (
        document
            .pointer("/plan/sw")
            .or_else(|| document.get("source_width"))
            .and_then(|v| v.as_u64()),
        document
            .pointer("/plan/sh")
            .or_else(|| document.get("source_height"))
            .and_then(|v| v.as_u64()),
        document
            .pointer("/plan/ow")
            .or_else(|| document.get("output_width"))
            .and_then(|v| v.as_u64()),
        document
            .pointer("/plan/oh")
            .or_else(|| document.get("output_height"))
            .and_then(|v| v.as_u64()),
    ) {
        lines.push(format!("  Geometry: {sw}x{sh} -> {ow}x{oh}"));
    }
    if let Some(frames) = document.get("frames").and_then(|v| v.as_u64()) {
        lines.push(format!("  Pictures: {frames}"));
    }
    if let Some(order) = document.get("field_order").and_then(|v| v.as_str()) {
        lines.push(format!("  Field order: {order}"));
    }
    if let Some(fields) = document.as_object() {
        lines.push(format!("  Fields captured: {}", fields.len()));
    }
    lines.join("\n")
}

impl App {
    /// Survey the tape or legacy file the intake field names, through the
    /// operation the command line and the bridge run it through.
    fn restore_survey(&mut self) -> R<()> {
        let source = self.restore.intake_source.trim().to_owned();
        if source.is_empty() {
            self.restore.intake_result = "Enter the tape path first".into();
            return Ok(());
        }
        let request = serde_json::json!({"source": source});
        match crate::engine_cli::gui_operation("legacy_intake", &request.to_string()) {
            Ok(answer) => self.restore.intake_result = restore_intake_answer(&answer),
            Err(error) => self.restore.intake_result = error,
        }
        Ok(())
    }

    /// Run full tape calibration (`vhs_calibration::operation`) from `Page::Restore`.
    fn restore_calibrate_run(&mut self) -> R<()> {
        let source = self.restore.cal_source.trim();
        if source.is_empty() {
            self.restore.cal_result = "Enter the calibration source path first".into();
            return Ok(());
        }
        let output = self.restore.cal_output.trim();
        if output.is_empty() {
            self.restore.cal_result = "Enter the calibrated output path first".into();
            return Ok(());
        }
        let mut obj = serde_json::Map::new();
        obj.insert("source".into(), serde_json::Value::String(source.to_owned()));
        obj.insert("output".into(), serde_json::Value::String(output.to_owned()));
        obj.insert(
            "levels".into(),
            serde_json::Value::String(self.restore.cal_levels.clone()),
        );
        obj.insert(
            "setup".into(),
            serde_json::Value::String(self.restore.cal_setup.trim().to_owned()),
        );
        obj.insert("border".into(), serde_json::Value::Bool(self.restore.cal_border));
        obj.insert("chroma".into(), serde_json::Value::Bool(self.restore.cal_chroma));
        obj.insert(
            "delay_limit".into(),
            serde_json::Value::String(self.restore.cal_delay_limit.trim().to_owned()),
        );
        obj.insert(
            "crop_border".into(),
            serde_json::Value::Bool(self.restore.cal_crop_border),
        );
        if !self.restore.cal_size.trim().is_empty() {
            obj.insert(
                "size".into(),
                serde_json::Value::String(self.restore.cal_size.trim().to_owned()),
            );
        }
        if !self.restore.cal_reference.trim().is_empty() {
            obj.insert(
                "reference".into(),
                serde_json::Value::String(self.restore.cal_reference.trim().to_owned()),
            );
        }
        match vhs_calibration::operation(&serde_json::Value::Object(obj)) {
            Ok(report) => self.restore.cal_result = restore_calibration_answer(&report),
            Err(error) => self.restore.cal_result = error,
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
            let Ok(w) = width.parse::<u32>() else {
                self.restore.presets.clear_plan();
                self.restore.plan_result = "The source width is not a number".into();
                return Ok(());
            };
            let Ok(h) = height.parse::<u32>() else {
                self.restore.presets.clear_plan();
                self.restore.plan_result = "The source height is not a number".into();
                return Ok(());
            };
            (w, h)
        };
        let target = if self.restore.target.trim().is_empty() {
            None
        } else {
            match self.restore.target.trim().parse::<u32>() {
                Ok(t) => Some(t),
                Err(_) => {
                    self.restore.presets.clear_plan();
                    self.restore.plan_result = "The target height is not a number".into();
                    return Ok(());
                }
            }
        };
        let plan = match self.restore.presets.build_plan(source, target) {
            Ok(plan) => plan,
            Err(error) => {
                self.restore.presets.clear_plan();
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

    /// The plan and the recipe as a human-readable export summary.
    fn restore_export_plan(&mut self) -> R<()> {
        match self.restore.presets.export() {
            Ok(document) => {
                self.restore.plan_result = restore_export_summary("restoration plan", document);
            }
            Err(error) => self.restore.plan_result = error,
        }
        Ok(())
    }

    /// Validate and sync all typed VHS restoration text controls onto `self.restore.vhs`.
    fn restore_sync_typed_vhs_fields(&mut self) -> R<()> {
        let hs = self.restore.vhs_head_switch_text.trim().to_owned();
        if !hs.is_empty() {
            self.restore.vhs.set_head_switch(&hs)?;
        }
        let motion = self.restore.vhs_motion_text.trim().to_owned();
        self.restore.vhs.set_motion(&motion)?;
        let luma = self.restore.vhs_luma_text.trim().to_owned();
        self.restore.vhs.set_luma(&luma)?;
        let chroma = self.restore.vhs_chroma_text.trim().to_owned();
        self.restore.vhs.set_chroma(&chroma)?;
        let temporal = self.restore.vhs_temporal_text.trim().to_owned();
        self.restore.vhs.set_temporal(&temporal)?;
        let tracking = self.restore.vhs_tracking_text.trim().to_owned();
        self.restore.vhs.set_tracking(&tracking)?;
        let jitter = self.restore.vhs_jitter_limit_text.trim().to_owned();
        self.restore.vhs.set_jitter_limit(&jitter)?;
        let workers = self.restore.vhs_workers_text.trim().to_owned();
        self.restore.vhs.set_workers(&workers)?;
        let hum = self.restore.vhs_hum_text.trim().to_owned();
        self.restore.vhs.set_hum(&hum)?;
        let hiss = self.restore.vhs_hiss_text.trim().to_owned();
        self.restore.vhs.set_hiss(&hiss)?;
        let wow_flutter = self.restore.vhs_wow_flutter_text.trim().to_owned();
        self.restore.vhs.set_wow_flutter(&wow_flutter)?;
        let click_th = self.restore.vhs_click_threshold_text.trim().to_owned();
        self.restore.vhs.set_click_threshold(&click_th)?;
        Ok(())
    }

    fn parse_optional_panel_size(&self) -> R<Option<(usize, usize)>> {
        let raw = self.restore.capture_size.trim();
        if raw.is_empty() {
            return Ok(None);
        }
        let (w_str, h_str) = raw
            .split_once('x')
            .ok_or_else(|| format!("size needs WIDTHxHEIGHT, got {raw}"))?;
        let w: usize = w_str
            .trim()
            .parse()
            .map_err(|_| format!("size needs WIDTHxHEIGHT, got {raw}"))?;
        let h: usize = h_str
            .trim()
            .parse()
            .map_err(|_| format!("size needs WIDTHxHEIGHT, got {raw}"))?;
        if w < 2 || h < 2 || w % 2 != 0 || h % 2 != 0 {
            return Err("Tape pictures use even 4:2:0 geometry".into());
        }
        Ok(Some((w, h)))
    }

    /// Load a capture (DISCTAPE1, VOB, IFO, M2TS/MTS, DV, MP4, AVI, or raw 4:2:0)
    /// and hand its decoded pictures and audio to the restoration surface,
    /// carrying forward every setting the previous surface held.
    fn restore_load(&mut self) -> R<()> {
        let source = self.restore.capture_source.trim().to_owned();
        if source.is_empty() {
            self.restore.vhs_result = "Enter the capture path first".into();
            return Ok(());
        }
        let size = match self.parse_optional_panel_size() {
            Ok(sz) => sz,
            Err(error) => {
                self.restore.vhs_result = error;
                return Ok(());
            }
        };
        let (tape, media) = match vhs_restore::load_capture_and_media_for_panel(&source, size) {
            Ok(loaded) => loaded,
            Err(error) => {
                self.restore.vhs_result = error;
                return Ok(());
            }
        };
        let frame_count = tape.frames.len();
        let width = tape.width;
        let height = tape.height;
        self.restore.original_frames = tape.frames.clone();
        self.restore.original_audio = tape.samples.clone();
        self.restore.original_media = Some(media.clone());
        self.restore.audio_channels = tape.channels;
        self.restore.audio_sample_rate = tape.sample_rate;
        self.restore.audio_samples = tape.samples;
        self.restore.loaded_media = Some(media);
        self.restore.restored = false;
        let preserved_settings = self.restore.vhs.settings().clone();
        self.restore.vhs = VhsRestoreSurface::with_settings(tape.frames, preserved_settings);
        if let Some(order) = self.restore.pending_field_order.clone() {
            let _ = self.restore.vhs.set_field_order(&order);
            for frame in &mut self.restore.original_frames {
                if let Ok(parsed) = vhs_restore::FieldOrder::parse(&order) {
                    frame.field_order = parsed;
                }
            }
        }
        let audio_note =
            if self.restore.audio_channels > 0 && !self.restore.audio_samples.is_empty() {
                format!(
                    " · {} ch {} Hz audio",
                    self.restore.audio_channels, self.restore.audio_sample_rate
                )
            } else {
                String::new()
            };
        self.restore.vhs_result =
            format!("{width}x{height} - {frame_count} pictures loaded{audio_note}");
        Ok(())
    }

    /// Reset the working surface frames and audio from the unmodified loaded
    /// capture while preserving every user-selected setting on `VhsRestoreSurface`.
    fn restore_reset_working_from_loaded(&mut self) {
        if self.restore.original_frames.is_empty() {
            return;
        }
        let current_order = self
            .restore
            .vhs
            .frames()
            .first()
            .map(|f| f.field_order);
        let settings = self.restore.vhs.settings().clone();
        let mut fresh = self.restore.original_frames.clone();
        if let Some(order) = current_order {
            for f in &mut fresh {
                f.field_order = order;
            }
        }
        self.restore.vhs = VhsRestoreSurface::with_settings(fresh, settings);
        self.restore.audio_samples = self.restore.original_audio.clone();
        if let Some(orig) = &self.restore.original_media {
            self.restore.loaded_media = Some(orig.clone());
        }
        self.restore.restored = false;
    }

    /// Run the restoration pass over the loaded pictures and every audio track.
    fn restore_run(&mut self) -> R<()> {
        if self.restore.vhs.frames().is_empty() {
            self.restore.vhs_result = "Load a capture first".into();
            return Ok(());
        }
        if self.restore.restored {
            self.restore_reset_working_from_loaded();
        }
        if let Err(error) = self.restore_sync_typed_vhs_fields() {
            self.restore.vhs_result = error;
            return Ok(());
        }
        let advisor = if self.restore.vhs_tune.trim().is_empty() {
            None
        } else {
            match vhs_restore::StoredAdvisor::load(std::path::Path::new(
                self.restore.vhs_tune.trim(),
            )) {
                Ok(a) => Some(a),
                Err(error) => {
                    self.restore.vhs_result = error;
                    return Ok(());
                }
            }
        };
        let mut report = match self
            .restore
            .vhs
            .restore_with_advisor(advisor.as_ref().map(|a| a as &dyn vhs_restore::TuningAdvisor))
        {
            Ok(report) => report,
            Err(error) => {
                self.restore.vhs_result = error;
                return Ok(());
            }
        };
        let sound_cfg = self.restore.vhs.settings().sound.clone();
        let workers = self.restore.vhs.settings().workers;
        if self.restore.audio_channels > 0 && !self.restore.audio_samples.is_empty() {
            match vhs_restore::clean_sound(
                &mut self.restore.audio_samples,
                self.restore.audio_sample_rate,
                self.restore.audio_channels,
                &sound_cfg,
                workers,
            ) {
                Ok((before, after)) => {
                    report.before.hum_level = before.hum_level;
                    report.before.hiss_level = before.hiss_level;
                    report.before.clicks = before.clicks;
                    report.before.peak = before.peak;
                    report.after.hum_level = after.hum_level;
                    report.after.hiss_level = after.hiss_level;
                    report.after.clicks = after.clicks;
                    report.after.peak = after.peak;
                }
                Err(error) => {
                    self.restore.vhs_result = error;
                    return Ok(());
                }
            }
        }
        if let Some(media) = self.restore.loaded_media.as_mut() {
            if !media.audio_tracks.is_empty() {
                match vhs_restore::clean_preserved_audio_tracks_for_mp4(
                    &mut media.audio_tracks,
                    &sound_cfg,
                    workers,
                ) {
                    Ok(Some((before, after))) => {
                        report.before.hum_level = before.hum_level;
                        report.before.hiss_level = before.hiss_level;
                        report.before.clicks = before.clicks;
                        report.before.peak = before.peak;
                        report.after.hum_level = after.hum_level;
                        report.after.hiss_level = after.hiss_level;
                        report.after.clicks = after.clicks;
                        report.after.peak = after.peak;
                    }
                    Ok(None) => {}
                    Err(error) => {
                        self.restore.vhs_result = error;
                        return Ok(());
                    }
                }
            }
        }
        self.restore.restored = true;
        self.restore.vhs_result = restore_report_answer(&report);
        Ok(())
    }

    /// Save the restored media file (pictures and audio) to disk at the
    /// configured output path, running the restoration pass first if needed.
    fn restore_save_media(&mut self) -> R<()> {
        if self.restore.vhs.frames().is_empty() {
            self.restore.vhs_result = "Load a capture first".into();
            return Ok(());
        }
        let output = self.restore.capture_output.trim().to_owned();
        if output.is_empty() {
            self.restore.vhs_result = "Enter the output path first".into();
            return Ok(());
        }
        if let Err(error) = vhs_restore::validate_restore_output_path(&output) {
            self.restore.vhs_result = error;
            return Ok(());
        }
        let src_trimmed = self.restore.capture_source.trim().to_owned();
        let src_opt = (!src_trimmed.is_empty()).then(|| std::path::Path::new(src_trimmed.as_str()));
        if let Err(error) =
            crate::tape_media::validate_new_output_path(std::path::Path::new(&output), src_opt)
        {
            self.restore.vhs_result = error;
            return Ok(());
        }
        if !self.restore.restored {
            self.restore_run()?;
            if !self.restore.restored {
                return Ok(());
            }
        }
        let report_summary = self.restore.vhs_result.clone();
        match vhs_restore::write_panel_restored_output(
            &output,
            self.restore.vhs.frames(),
            self.restore.audio_channels,
            self.restore.audio_sample_rate,
            &self.restore.audio_samples,
            self.restore.loaded_media.as_ref(),
        ) {
            Ok(audio_tracks) => {
                let first = &self.restore.vhs.frames()[0];
                let count = self.restore.vhs.frames().len();
                let audio_note = if audio_tracks.is_empty() {
                    "no audio tracks".to_owned()
                } else {
                    format!(
                        "{} audio track{} preserved",
                        audio_tracks.len(),
                        if audio_tracks.len() == 1 { "" } else { "s" }
                    )
                };
                self.restore.vhs_result = format!(
                    "Saved restored media: {}\n{}x{} · {} pictures · {}\n{}",
                    restore_clip(&output, 58),
                    first.width,
                    first.height,
                    count,
                    audio_note,
                    report_summary
                );
            }
            Err(error) => self.restore.vhs_result = error,
        }
        Ok(())
    }

    /// The last report as a human-readable export summary.
    fn restore_export_report(&mut self) -> R<()> {
        match self.restore.vhs.export() {
            Ok(document) => {
                self.restore.vhs_result = restore_export_summary("restoration report", document);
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
            "restore:mode:calibrate" => {
                self.restore.mode = RestoreMode::Calibrate;
                self.restore.editing.clear();
                return Ok(());
            }
            "restore:mode:restore" => {
                self.restore.mode = RestoreMode::Restore;
                self.restore.editing.clear();
                return Ok(());
            }
            "restore:vhs:tab:capture" => {
                self.restore.vhs_tab = VhsSubPage::Capture;
                self.restore.editing.clear();
                return Ok(());
            }
            "restore:vhs:tab:picture" => {
                self.restore.vhs_tab = VhsSubPage::Picture;
                self.restore.editing.clear();
                return Ok(());
            }
            "restore:vhs:tab:sound" => {
                self.restore.vhs_tab = VhsSubPage::Sound;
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
            "restore:cal:source" => {
                self.restore.editing = "cal_source".into();
                return Ok(());
            }
            "restore:cal:output" => {
                self.restore.editing = "cal_output".into();
                return Ok(());
            }
            "restore:cal:size" => {
                self.restore.editing = "cal_size".into();
                return Ok(());
            }
            "restore:cal:setup" => {
                self.restore.editing = "cal_setup".into();
                return Ok(());
            }
            "restore:cal:delay_limit" => {
                self.restore.editing = "cal_delay_limit".into();
                return Ok(());
            }
            "restore:cal:reference" => {
                self.restore.editing = "cal_reference".into();
                return Ok(());
            }
            "restore:cal:ref:none" => {
                self.restore.cal_reference.clear();
                self.restore.editing.clear();
                return Ok(());
            }
            "restore:cal:ref:bars" => {
                self.restore.cal_reference = "bars".to_owned();
                self.restore.editing.clear();
                return Ok(());
            }
            "restore:cal:levels:legal" => {
                self.restore.cal_levels = "legal".to_owned();
                return Ok(());
            }
            "restore:cal:levels:full" => {
                self.restore.cal_levels = "full".to_owned();
                return Ok(());
            }
            "restore:cal:border:on" => {
                self.restore.cal_border = true;
                return Ok(());
            }
            "restore:cal:border:off" => {
                self.restore.cal_border = false;
                return Ok(());
            }
            "restore:cal:chroma:on" => {
                self.restore.cal_chroma = true;
                return Ok(());
            }
            "restore:cal:chroma:off" => {
                self.restore.cal_chroma = false;
                return Ok(());
            }
            "restore:cal:crop_border:on" => {
                self.restore.cal_crop_border = true;
                return Ok(());
            }
            "restore:cal:crop_border:off" => {
                self.restore.cal_crop_border = false;
                return Ok(());
            }
            "restore:cal:run" => return self.restore_calibrate_run(),
            "restore:vhs:source" => {
                self.restore.editing = "capture_source".into();
                return Ok(());
            }
            "restore:vhs:output" => {
                self.restore.editing = "capture_output".into();
                return Ok(());
            }
            "restore:vhs:field:size" => {
                self.restore.editing = "capture_size".into();
                return Ok(());
            }
            "restore:vhs:field:head_switch" => {
                self.restore.editing = "vhs_head_switch".into();
                return Ok(());
            }
            "restore:vhs:field:motion" => {
                self.restore.editing = "vhs_motion".into();
                return Ok(());
            }
            "restore:vhs:field:luma" => {
                self.restore.editing = "vhs_luma".into();
                return Ok(());
            }
            "restore:vhs:field:chroma" => {
                self.restore.editing = "vhs_chroma".into();
                return Ok(());
            }
            "restore:vhs:field:temporal" => {
                self.restore.editing = "vhs_temporal".into();
                return Ok(());
            }
            "restore:vhs:field:tracking" => {
                self.restore.editing = "vhs_tracking".into();
                return Ok(());
            }
            "restore:vhs:field:jitter_limit" => {
                self.restore.editing = "vhs_jitter_limit".into();
                return Ok(());
            }
            "restore:vhs:field:workers" => {
                self.restore.editing = "vhs_workers".into();
                return Ok(());
            }
            "restore:vhs:field:tune" => {
                self.restore.editing = "vhs_tune".into();
                return Ok(());
            }
            "restore:vhs:field:hum" => {
                self.restore.editing = "vhs_hum".into();
                return Ok(());
            }
            "restore:vhs:field:hiss" => {
                self.restore.editing = "vhs_hiss".into();
                return Ok(());
            }
            "restore:vhs:field:wow_flutter" => {
                self.restore.editing = "vhs_wow_flutter".into();
                return Ok(());
            }
            "restore:vhs:field:click_threshold" => {
                self.restore.editing = "vhs_click_threshold".into();
                return Ok(());
            }
            "restore:vhs:load" => return self.restore_load(),
            "restore:vhs:restore" => return self.restore_run(),
            "restore:vhs:save" => return self.restore_save_media(),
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
            if self.restore.restored {
                self.restore_reset_working_from_loaded();
            }
            match name {
                "field_order" => {
                    self.restore.vhs.set_field_order(value)?;
                    self.restore.pending_field_order = Some(value.to_owned());
                    if let Ok(parsed) = vhs_restore::FieldOrder::parse(value) {
                        for frame in &mut self.restore.original_frames {
                            frame.field_order = parsed;
                        }
                    }
                }
                "deinterlace" => self.restore.vhs.set_deinterlace(value)?,
                "head_switch" => {
                    self.restore.vhs.set_head_switch(value)?;
                    self.restore.vhs_head_switch_text = value.to_owned();
                }
                "chroma_alignment" => self.restore.vhs.set_chroma_alignment(value)?,
                "tbc" => self.restore.vhs.set_tbc(value)?,
                "motion" => {
                    self.restore.vhs.set_motion(value)?;
                    self.restore.vhs_motion_text = value.to_owned();
                }
                "luma" => {
                    self.restore.vhs.set_luma(value)?;
                    self.restore.vhs_luma_text = value.to_owned();
                }
                "chroma" => {
                    self.restore.vhs.set_chroma(value)?;
                    self.restore.vhs_chroma_text = value.to_owned();
                }
                "temporal" => {
                    self.restore.vhs.set_temporal(value)?;
                    self.restore.vhs_temporal_text = value.to_owned();
                }
                "tracking" => {
                    self.restore.vhs.set_tracking(value)?;
                    self.restore.vhs_tracking_text = value.to_owned();
                }
                "jitter_limit" => {
                    self.restore.vhs.set_jitter_limit(value)?;
                    self.restore.vhs_jitter_limit_text = value.to_owned();
                }
                "hum" => {
                    self.restore.vhs.set_hum(value)?;
                    self.restore.vhs_hum_text = value.to_owned();
                }
                "hum_harmonics" => self.restore.vhs.set_hum_harmonics(value)?,
                "hiss" => {
                    self.restore.vhs.set_hiss(value)?;
                    self.restore.vhs_hiss_text = value.to_owned();
                }
                "clicks" => self.restore.vhs.set_clicks(value)?,
                "click_threshold" => {
                    self.restore.vhs.set_click_threshold(value)?;
                    self.restore.vhs_click_threshold_text = value.to_owned();
                }
                "dc" => self.restore.vhs.set_dc(value)?,
                "workers" => {
                    self.restore.vhs.set_workers(value)?;
                    self.restore.vhs_workers_text = value.to_owned();
                }
                "tune" => {
                    self.restore.vhs_tune = value.to_owned();
                }
                other => {
                    return Err(format!(
                        "The restoration panel carries no {other} control"
                    ))
                }
            }
            self.restore.vhs_result.clear();
            return Ok(());
        }
        Err("Unknown restoration control".into())
    }

    /// The keyboard of the tape restoration panel.
    fn restore_input(&mut self, s: &str) {
        if self.restore.restored && self.restore.editing.starts_with("vhs_") {
            self.restore_reset_working_from_loaded();
        }
        let field = match self.restore.editing.as_str() {
            "intake_source" => &mut self.restore.intake_source,
            "width" => &mut self.restore.width,
            "height" => &mut self.restore.height,
            "target" => &mut self.restore.target,
            "cal_source" => &mut self.restore.cal_source,
            "cal_output" => &mut self.restore.cal_output,
            "cal_size" => &mut self.restore.cal_size,
            "cal_setup" => &mut self.restore.cal_setup,
            "cal_delay_limit" => &mut self.restore.cal_delay_limit,
            "cal_reference" => &mut self.restore.cal_reference,
            "capture_source" => &mut self.restore.capture_source,
            "capture_output" => &mut self.restore.capture_output,
            "capture_size" => &mut self.restore.capture_size,
            "vhs_head_switch" => &mut self.restore.vhs_head_switch_text,
            "vhs_motion" => &mut self.restore.vhs_motion_text,
            "vhs_luma" => &mut self.restore.vhs_luma_text,
            "vhs_chroma" => &mut self.restore.vhs_chroma_text,
            "vhs_temporal" => &mut self.restore.vhs_temporal_text,
            "vhs_tracking" => &mut self.restore.vhs_tracking_text,
            "vhs_jitter_limit" => &mut self.restore.vhs_jitter_limit_text,
            "vhs_workers" => &mut self.restore.vhs_workers_text,
            "vhs_tune" => &mut self.restore.vhs_tune,
            "vhs_hum" => &mut self.restore.vhs_hum_text,
            "vhs_hiss" => &mut self.restore.vhs_hiss_text,
            "vhs_wow_flutter" => &mut self.restore.vhs_wow_flutter_text,
            "vhs_click_threshold" => &mut self.restore.vhs_click_threshold_text,
            _ => return,
        };
        for ch in s.chars() {
            if ch == '\u{8}' {
                field.pop();
            } else if !ch.is_control() {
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
            "cal_source" => self.restore.cal_source.clone(),
            "cal_output" => self.restore.cal_output.clone(),
            "cal_size" => self.restore.cal_size.clone(),
            "cal_setup" => self.restore.cal_setup.clone(),
            "cal_delay_limit" => self.restore.cal_delay_limit.clone(),
            "cal_reference" => self.restore.cal_reference.clone(),
            "capture_source" => self.restore.capture_source.clone(),
            "capture_output" => self.restore.capture_output.clone(),
            "capture_size" => self.restore.capture_size.clone(),
            "vhs_head_switch" => self.restore.vhs_head_switch_text.clone(),
            "vhs_motion" => self.restore.vhs_motion_text.clone(),
            "vhs_luma" => self.restore.vhs_luma_text.clone(),
            "vhs_chroma" => self.restore.vhs_chroma_text.clone(),
            "vhs_temporal" => self.restore.vhs_temporal_text.clone(),
            "vhs_tracking" => self.restore.vhs_tracking_text.clone(),
            "vhs_jitter_limit" => self.restore.vhs_jitter_limit_text.clone(),
            "vhs_workers" => self.restore.vhs_workers_text.clone(),
            "vhs_tune" => self.restore.vhs_tune.clone(),
            "vhs_hum" => self.restore.vhs_hum_text.clone(),
            "vhs_hiss" => self.restore.vhs_hiss_text.clone(),
            "vhs_wow_flutter" => self.restore.vhs_wow_flutter_text.clone(),
            "vhs_click_threshold" => self.restore.vhs_click_threshold_text.clone(),
            _ => String::new(),
        };
        let active = self.restore.editing == field;
        c.txt(x, y, w, label, 13, true, WHITE);
        self.btn(
            c,
            x,
            y + 18,
            w,
            30,
            key,
            if value.is_empty() {
                "Click to enter"
            } else {
                &value
            },
            if active { 2 } else { 0 },
        );
        if active {
            self.record_text_caret(
                c,
                x,
                y + 18,
                w,
                30,
                x + 4,
                y + 18,
                (w - 8).max(20),
                30,
                &value,
                13,
                true,
                true,
            );
        }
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
        c.txt(x, y, w, label, 13, true, WHITE);
        let width = (w / keys.len().max(1) as i32).max(36);
        for (index, item) in keys.iter().enumerate() {
            let (key, value) = *item;
            let selected = on(value);
            self.btn(
                c,
                x + index as i32 * width,
                y + 18,
                width - 6,
                30,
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
            "Tape or legacy media to survey",
        );
        let row = y + 62;
        self.btn(c, x, row, 170, 34, "restore:intake:survey", "Survey media", 1);
        c.txt(
            x,
            row + 50,
            w,
            "Surveys VHS captures, VOB/IFO, M2TS/MTS, DV, AVI, FLV,",
            13,
            false,
            MUTED,
        );
        c.txt(
            x,
            row + 68,
            w,
            "MP4, MKV, ASF and Bink headers, streams, timecode and packets.",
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
        row += 54;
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
        self.btn(
            c,
            x + 280,
            row,
            140,
            34,
            "restore:presets:export",
            "Export plan",
            0,
        );
    }

    /// The tape calibration controls (`vhs_calibration` full parity).
    fn draw_restore_calibrate(&mut self, c: &mut Canvas, x: i32, y: i32, w: i32) {
        let left_w = (w * 2) / 3 - 6;
        let right_w = w - left_w - 12;
        self.restore_field(
            c,
            x,
            y,
            left_w,
            "restore:cal:source",
            "cal_source",
            "Capture source path",
        );
        self.restore_field(
            c,
            x + left_w + 12,
            y,
            right_w,
            "restore:cal:size",
            "cal_size",
            "Raw size (WxH)",
        );
        let mut row = y + 56;
        self.restore_field(
            c,
            x,
            row,
            w,
            "restore:cal:output",
            "cal_output",
            "Calibrated output (.mp4, .mov, .disctape, .raw)",
        );
        row += 56;
        let ref_val = self.restore.cal_reference.trim().to_owned();
        self.restore_options(
            c,
            x,
            row,
            180,
            "Reference",
            &[
                ("restore:cal:ref:none", "none"),
                ("restore:cal:ref:bars", "bars"),
            ],
            |v| (v == "none" && ref_val.is_empty()) || (v == "bars" && ref_val.eq_ignore_ascii_case("bars")),
        );
        self.restore_field(
            c,
            x + 190,
            row,
            w - 190,
            "restore:cal:reference",
            "cal_reference",
            "Reference (bars or file path)",
        );
        row += 56;
        let lv = self.restore.cal_levels.clone();
        self.restore_options(
            c,
            x,
            row,
            180,
            "Levels",
            &[
                ("restore:cal:levels:legal", "legal"),
                ("restore:cal:levels:full", "full"),
            ],
            |v| lv == v,
        );
        let half_rem = (w - 190) / 2 - 4;
        self.restore_field(
            c,
            x + 190,
            row,
            half_rem,
            "restore:cal:setup",
            "cal_setup",
            "Setup IRE (0-100)",
        );
        self.restore_field(
            c,
            x + 190 + half_rem + 8,
            row,
            half_rem,
            "restore:cal:delay_limit",
            "cal_delay_limit",
            "Delay limit (>=1)",
        );
        row += 56;
        let third = w / 3;
        let cal_border = self.restore.cal_border;
        self.restore_options(
            c,
            x,
            row,
            third - 4,
            "Border detect",
            &[
                ("restore:cal:border:on", "on"),
                ("restore:cal:border:off", "off"),
            ],
            |v| cal_border == (v == "on"),
        );
        let cal_chroma = self.restore.cal_chroma;
        self.restore_options(
            c,
            x + third + 2,
            row,
            third - 4,
            "Chroma align",
            &[
                ("restore:cal:chroma:on", "on"),
                ("restore:cal:chroma:off", "off"),
            ],
            |v| cal_chroma == (v == "on"),
        );
        let cal_crop = self.restore.cal_crop_border;
        self.restore_options(
            c,
            x + 2 * third + 4,
            row,
            w - (2 * third + 4),
            "Crop border",
            &[
                ("restore:cal:crop_border:off", "off"),
                ("restore:cal:crop_border:on", "on"),
            ],
            |v| cal_crop == (v == "on"),
        );
        row += 62;
        self.btn(c, x, row, 190, 34, "restore:cal:run", "Calibrate & Save", 1);
    }

    /// The VHS restoration controls across three layered sub-pages (`Capture`,
    /// `Picture`, `Sound`) with persistent bottom actions.
    fn draw_restore_vhs(&mut self, c: &mut Canvas, x: i32, y: i32, w: i32) {
        let sub_tabs = [
            ("restore:vhs:tab:capture", "Capture & Field", VhsSubPage::Capture),
            ("restore:vhs:tab:picture", "Picture & TBC", VhsSubPage::Picture),
            ("restore:vhs:tab:sound", "Sound & Hum", VhsSubPage::Sound),
        ];
        let tab_w = w / 3;
        for (idx, (tkey, tlabel, tab)) in sub_tabs.iter().enumerate() {
            self.btn(
                c,
                x + idx as i32 * tab_w,
                y,
                tab_w - 6,
                26,
                tkey,
                tlabel,
                if self.restore.vhs_tab == *tab { 2 } else { 0 },
            );
        }
        let mut row = y + 36;
        match self.restore.vhs_tab {
            VhsSubPage::Capture => {
                let src_w = (w * 2) / 3 - 6;
                let sz_w = w - src_w - 12;
                self.restore_field(
                    c,
                    x,
                    row,
                    src_w,
                    "restore:vhs:source",
                    "capture_source",
                    "Capture to restore",
                );
                self.restore_field(
                    c,
                    x + src_w + 12,
                    row,
                    sz_w,
                    "restore:vhs:field:size",
                    "capture_size",
                    "Raw size (WxH)",
                );
                row += 54;
                self.btn(c, x, row, 150, 30, "restore:vhs:load", "Load capture", 1);
                let loaded = self.restore.vhs.frames().len();
                c.txt(
                    x + 166,
                    row + 7,
                    w - 166,
                    &format!("{loaded} pictures loaded"),
                    13,
                    false,
                    if loaded > 0 { GREEN } else { MUTED },
                );
                row += 36;
                self.restore_field(
                    c,
                    x,
                    row,
                    w,
                    "restore:vhs:output",
                    "capture_output",
                    "Restored output path (.mp4, .mov, .disctape, .raw)",
                );
                row += 54;
                let order_choice = self
                    .restore
                    .vhs
                    .frames()
                    .first()
                    .map(|frame| match frame.field_order {
                        vhs_restore::FieldOrder::Unknown => "unknown",
                        vhs_restore::FieldOrder::Progressive => "progressive",
                        vhs_restore::FieldOrder::TopFieldFirst => "top",
                        vhs_restore::FieldOrder::BottomFieldFirst => "bottom",
                    })
                    .or(self.restore.pending_field_order.as_deref())
                    .unwrap_or("")
                    .to_owned();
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
                    |value| !order_choice.is_empty() && order_choice == value,
                );
                row += 52;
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
                row += 52;
                let head_switch = match self.restore.vhs.settings().picture.head_switch {
                    HeadSwitch::Auto => "auto",
                    HeadSwitch::Off => "off",
                    HeadSwitch::Lines(_) => "",
                };
                self.restore_options(
                    c,
                    x,
                    row,
                    180,
                    "Head switch",
                    &[
                        ("restore:vhs:option:head_switch:auto", "auto"),
                        ("restore:vhs:option:head_switch:off", "off"),
                    ],
                    |value| !head_switch.is_empty() && head_switch == value,
                );
                self.restore_field(
                    c,
                    x + 190,
                    row,
                    130,
                    "restore:vhs:field:head_switch",
                    "vhs_head_switch",
                    "Rows (auto/off/1-256)",
                );
                let aligned = self.restore.vhs.settings().picture.chroma_alignment;
                self.restore_options(
                    c,
                    x + 330,
                    row,
                    w - 330,
                    "Chroma align",
                    &[
                        ("restore:vhs:option:chroma_alignment:off", "off"),
                        ("restore:vhs:option:chroma_alignment:on", "on"),
                    ],
                    |value| aligned == (value == "on"),
                );
                row += 58;
            }
            VhsSubPage::Picture => {
                let half = w / 2 - 6;
                self.restore_field(
                    c,
                    x,
                    row,
                    half,
                    "restore:vhs:field:motion",
                    "vhs_motion",
                    "Motion threshold (1-40)",
                );
                self.restore_field(
                    c,
                    x + half + 12,
                    row,
                    half,
                    "restore:vhs:field:luma",
                    "vhs_luma",
                    "Luma denoise (0-1)",
                );
                row += 56;
                self.restore_field(
                    c,
                    x,
                    row,
                    half,
                    "restore:vhs:field:chroma",
                    "vhs_chroma",
                    "Chroma denoise (0-1)",
                );
                self.restore_field(
                    c,
                    x + half + 12,
                    row,
                    half,
                    "restore:vhs:field:temporal",
                    "vhs_temporal",
                    "Temporal denoise (0-1)",
                );
                row += 56;
                self.restore_field(
                    c,
                    x,
                    row,
                    half,
                    "restore:vhs:field:tracking",
                    "vhs_tracking",
                    "Tracking TBC (0-1)",
                );
                self.restore_field(
                    c,
                    x + half + 12,
                    row,
                    half,
                    "restore:vhs:field:jitter_limit",
                    "vhs_jitter_limit",
                    "Jitter limit px (1-32)",
                );
                row += 56;
                self.restore_field(
                    c,
                    x,
                    row,
                    half,
                    "restore:vhs:field:workers",
                    "vhs_workers",
                    "Workers (0=auto, 1-256)",
                );
                self.restore_field(
                    c,
                    x + half + 12,
                    row,
                    half,
                    "restore:vhs:field:tune",
                    "vhs_tune",
                    "Advisor JSON file (optional)",
                );
                row += 56;
                let tbc_on = self.restore.vhs.settings().picture.tbc;
                self.restore_options(
                    c,
                    x,
                    row,
                    half,
                    "Time base correction",
                    &[
                        ("restore:vhs:option:tbc:off", "off"),
                        ("restore:vhs:option:tbc:on", "on"),
                    ],
                    |v| tbc_on == (v == "on"),
                );
                row += 66;
            }
            VhsSubPage::Sound => {
                let hum_txt = self.restore.vhs_hum_text.trim().to_ascii_lowercase();
                self.restore_options(
                    c,
                    x,
                    row,
                    280,
                    "Mains hum mode",
                    &[
                        ("restore:vhs:option:hum:auto", "auto"),
                        ("restore:vhs:option:hum:off", "off"),
                        ("restore:vhs:option:hum:50", "50"),
                        ("restore:vhs:option:hum:60", "60"),
                    ],
                    |v| hum_txt == v,
                );
                self.restore_field(
                    c,
                    x + 290,
                    row,
                    w - 290,
                    "restore:vhs:field:hum",
                    "vhs_hum",
                    "Hum Hz (auto/off/0-400)",
                );
                row += 56;
                let harm = self.restore.vhs.settings().sound.hum_harmonics.to_string();
                self.restore_options(
                    c,
                    x,
                    row,
                    w,
                    "Hum harmonics",
                    &[
                        ("restore:vhs:option:hum_harmonics:0", "0"),
                        ("restore:vhs:option:hum_harmonics:1", "1"),
                        ("restore:vhs:option:hum_harmonics:2", "2"),
                        ("restore:vhs:option:hum_harmonics:3", "3"),
                        ("restore:vhs:option:hum_harmonics:4", "4"),
                    ],
                    |v| harm == v,
                );
                row += 56;
                let half = w / 2 - 6;
                self.restore_field(
                    c,
                    x,
                    row,
                    half,
                    "restore:vhs:field:hiss",
                    "vhs_hiss",
                    "Broadband hiss (0-1)",
                );
                self.restore_field(
                    c,
                    x + half + 12,
                    row,
                    half,
                    "restore:vhs:field:click_threshold",
                    "vhs_click_threshold",
                    "Click threshold (1.5-12)",
                );
                row += 56;
                let clicks_on = self.restore.vhs.settings().sound.clicks;
                self.restore_options(
                    c,
                    x,
                    row,
                    half,
                    "Click & impulse repair",
                    &[
                        ("restore:vhs:option:clicks:off", "off"),
                        ("restore:vhs:option:clicks:on", "on"),
                    ],
                    |v| clicks_on == (v == "on"),
                );
                let dc_on = self.restore.vhs.settings().sound.dc_removal;
                self.restore_options(
                    c,
                    x + half + 12,
                    row,
                    half,
                    "DC offset removal",
                    &[
                        ("restore:vhs:option:dc:off", "off"),
                        ("restore:vhs:option:dc:on", "on"),
                    ],
                    |v| dc_on == (v == "on"),
                );
                row += 56;
                self.restore_field(
                    c,
                    x,
                    row,
                    half,
                    "restore:vhs:field:wow_flutter",
                    "vhs_wow_flutter",
                    "Wow & flutter (0-1)",
                );
                row += 66;
            }
        }
        self.btn(c, x, row, 136, 34, "restore:vhs:restore", "Restore tape", 1);
        self.btn(
            c,
            x + 144,
            row,
            196,
            34,
            "restore:vhs:save",
            "Save Restored Media",
            1,
        );
        self.btn(
            c,
            x + 348,
            row,
            148,
            34,
            "restore:vhs:export",
            "Export report",
            0,
        );
    }

    /// The tape restoration panel, drawn.
    fn draw_restore_tab(&mut self, c: &mut Canvas, w: i32, h: i32) {
        let top = 118;
        let ph = (h - 44 - top).max(480);
        let lw = 552;
        let rx = 24 + lw + 48;
        let rw = w - rx - 24;
        c.icon(33, top - 30, "controls", CYAN);
        c.txt(57, top - 42, 240, "Tape Restoration", 21, true, WHITE);
        self.btn(c, 320, top - 44, 104, 28, "close", "Back", 0);
        self.btn(
            c,
            w - 164,
            top - 44,
            140,
            28,
            "operations_page",
            "Operations",
            0,
        );
        c.panel(24, top, lw, ph, 14, PANEL, LINE);
        let x = 48;
        let sw = lw - 48;
        let mut row = top + 12;
        let modes = [
            ("restore:mode:intake", "Legacy intake", RestoreMode::Intake, 128),
            ("restore:mode:presets", "Presets", RestoreMode::Presets, 92),
            ("restore:mode:calibrate", "Calibrate", RestoreMode::Calibrate, 104),
            ("restore:mode:restore", "Restore", RestoreMode::Restore, 98),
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
        row += 44;
        match self.restore.mode {
            RestoreMode::Intake => self.draw_restore_intake(c, x, row, sw),
            RestoreMode::Presets => self.draw_restore_presets(c, x, row, sw),
            RestoreMode::Calibrate => self.draw_restore_calibrate(c, x, row, sw),
            RestoreMode::Restore => self.draw_restore_vhs(c, x, row, sw),
        }
        c.panel(rx, top, rw, ph, 14, PANEL, LINE);
        let x2 = rx + 24;
        let sw2 = rw - 48;
        let (title, body) = match self.restore.mode {
            RestoreMode::Intake => ("Intake survey", self.restore.intake_result.as_str()),
            RestoreMode::Presets => ("Plan and recipe", self.restore.plan_result.as_str()),
            RestoreMode::Calibrate => ("Calibration report", self.restore.cal_result.as_str()),
            RestoreMode::Restore => ("Restoration report", self.restore.vhs_result.as_str()),
        };
        c.txt(x2, top + 14, sw2, title, 15, true, WHITE);
        if body.is_empty() {
            c.txt(x2, top + 44, sw2, "Nothing has run yet.", 13, false, MUTED);
        } else {
            let mut ry = top + 44;
            let limit_y = top + ph - 12;
            for line in body.lines() {
                if ry + 18 > limit_y {
                    break;
                }
                c.txt(x2, ry, sw2, line, 13, false, SOFT);
                ry += 18;
            }
        }
    }
}
