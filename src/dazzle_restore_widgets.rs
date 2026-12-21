//! The restore presets and VHS restore widgets and the bindings that carry
//! them: the two declarations, the surfaces that read them and the commands
//! the product dispatches from them.
//!
//! The restore presets surface reads the restoration preset catalog and
//! builds the plan and the refinement for the selected preset. The VHS
//! restore surface holds the restoration settings and the captured pictures
//! and runs the restoration engine over them. Both surfaces read their
//! controls from the declarations they carry, so a control the declarations
//! do not name is never dispatched.

use std::path::{Path, PathBuf};
use std::sync::OnceLock;

use serde_json::{json, Value};

use crate::design_widgets::{self, Declaration};
use crate::disc::R;
use crate::media_pipeline::{
    cleanup::{self, TemporalState},
    color::yuv420p_to_rgb24,
    compute::ComputeTopology,
    scale::{self, Resampler as PipelineResampler},
    types::MemoryPolicy,
};
use crate::restore_presets::{
    self, CATALOG, FieldPolicy, Plan, Preset, Recipe, Resampler, RestorationAdvisor,
};
use crate::vhs_restore::{
    self, Clip, DeinterlaceMode, FieldOrder, HeadSwitch, Report, Settings,
};
use crate::vhs_tbc;

const RESTORE_PRESETS_SOURCE: &str =
    include_str!("../design/widgets/widget.disc-library.restore-presets.dzv3");
const VHS_RESTORE_SOURCE: &str =
    include_str!("../design/widgets/widget.disc-library.vhs-restore.dzv3");

/// The declaration id of the restore presets widget.
pub const RESTORE_PRESETS_ID: &str = "widget.disc-library.restore-presets";
/// The declaration id of the VHS restore widget.
pub const VHS_RESTORE_ID: &str = "widget.disc-library.vhs-restore";

/// The object tree node that carries the recipe readouts.
const RECIPE_GROUP_ID: &str = "content.disc-library.restore_presets.recipe";
/// The object tree node that carries the catalog selection.
const CATALOG_NODE_ID: &str = "content.disc-library.restore_presets.catalog";

/// The commands the restore presets widget dispatches.
pub const RESTORE_PRESETS_COMMANDS: [&str; 4] = [
    "apply_preset",
    "refine_preset",
    "export_plan",
    "restore_media",
];

/// The commands the VHS restore widget dispatches.
pub const VHS_RESTORE_COMMANDS: [&str; 23] = [
    "select_field_order",
    "select_deinterlace",
    "set_head_switch",
    "set_chroma_alignment",
    "set_tbc_crosstalk",
    "set_tbc_head_switch",
    "set_tbc_head_switch_inpaint",
    "set_tbc_dropouts",
    "set_tbc_temporal_reference",
    "set_tbc_chroma_align",
    "set_tbc_jitter_limit",
    "set_tbc_jitter_strength",
    "set_tbc_jitter_confidence",
    "set_tbc_chroma_delay_limit",
    "set_tbc_head_switch_max_lines",
    "set_tbc_dropout_threshold",
    "set_tbc_dropout_max_run",
    "set_tbc_temporal_motion_limit",
    "set_tbc_workers",
    "select_preview_mode",
    "set_preview_split",
    "restore_capture",
    "export_report",
];

/// Preview comparison mode for the VHS restore workspace.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum PreviewMode {
    Before,
    After,
    #[default]
    Split,
}

impl PreviewMode {
    pub fn parse(text: &str) -> R<Self> {
        match text.trim().to_ascii_lowercase().as_str() {
            "before" => Ok(Self::Before),
            "after" => Ok(Self::After),
            "split" => Ok(Self::Split),
            other => Err(format!(
                "Use before, after or split for the preview mode, got {other}"
            )),
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::Before => "before",
            Self::After => "after",
            Self::Split => "split",
        }
    }
}

/// One decoded RGB24 picture held for before/after preview on the Restore page.
#[derive(Clone, Debug)]
pub struct PreviewPicture {
    pub width: usize,
    pub height: usize,
    pub rgb: Vec<u8>,
}

impl PreviewPicture {
    /// Convert a planar YUV 4:2:0 capture picture into packed RGB24 for display.
    pub fn from_clip(clip: &Clip) -> R<Self> {
        let rgb = yuv420p_to_rgb24(&clip.luma, &clip.cb, &clip.cr, clip.width, clip.height)?;
        Ok(Self {
            width: clip.width,
            height: clip.height,
            rgb,
        })
    }
}

/// Outcome of executing a restoration preset end-to-end on real media.
#[derive(Clone, Debug)]
pub struct PresetRestoreOutcome {
    pub plan: Plan,
    pub report: Report,
    pub written: String,
    pub before_preview: Option<PreviewPicture>,
    pub after_preview: Option<PreviewPicture>,
}

/// Map a preset recipe plus persisted `studio.json` TBC configuration into
/// restoration engine settings.
pub fn preset_restore_settings(recipe: &Recipe) -> R<Settings> {
    let extra = crate::overrides::load_extra_settings();
    let tbc = vhs_restore::tbc_settings(&extra)?;
    let mut settings = Settings::default();
    settings.tbc = tbc;
    settings.picture.deinterlace = match recipe.field_policy {
        FieldPolicy::Progressive => DeinterlaceMode::None,
        FieldPolicy::Adaptive => DeinterlaceMode::Adaptive,
        FieldPolicy::Weave => DeinterlaceMode::Blend,
    };
    settings.picture.luma_denoise = (recipe.denoise_luma / 3.0).clamp(0.0, 1.0);
    settings.picture.chroma_denoise = (recipe.denoise_chroma / 3.0).clamp(0.0, 1.0);
    settings.picture.temporal_denoise = (recipe.denoise_temporal / 3.0).clamp(0.0, 1.0);
    Ok(settings)
}

/// Execute one restoration preset end-to-end on a real media file:
/// load media -> validate plan -> run VHS/TBC restoration with saved `studio.json`
/// settings -> apply preset cleanup -> rescale with preset resampler -> write real container.
pub fn run_preset_restore(
    preset: &'static Preset,
    recipe: Recipe,
    source: &Path,
    output: &Path,
    requested_height: Option<u32>,
) -> R<PresetRestoreOutcome> {
    let mut tape = vhs_restore::load(&source.display().to_string(), None, FieldOrder::Unknown)?;
    let plan = restore_presets::plan(
        preset,
        (tape.width as u32, tape.height as u32),
        requested_height,
    )?;
    let before_preview = tape.frames.first().and_then(|f| PreviewPicture::from_clip(f).ok());
    let settings = preset_restore_settings(&recipe)?;
    let report = vhs_restore::restore_tape(&mut tape, &settings, None)?;

    let cleanup_cfg = recipe.to_cleanup();
    if !cleanup_cfg.is_empty() {
        let mut temporal = TemporalState::default();
        for frame in &mut tape.frames {
            let cleaned = cleanup::clean(
                &cleanup_cfg,
                &frame.luma,
                &frame.cb,
                &frame.cr,
                frame.width,
                frame.height,
                &mut temporal,
            );
            frame.luma = cleaned.luma;
            frame.cb = cleaned.cb;
            frame.cr = cleaned.cr;
        }
    }

    let dst_w = plan.ow as usize;
    let dst_h = plan.oh as usize;
    if dst_w != tape.width || dst_h != tape.height {
        let topo = ComputeTopology::discover(MemoryPolicy::Standard, false);
        let kernel = match recipe.resampler {
            Resampler::Cubic => PipelineResampler::Spline,
            Resampler::Bicubic => PipelineResampler::Bicubic,
            Resampler::Lanczos3 => PipelineResampler::Lanczos,
        };
        for frame in &mut tape.frames {
            let (y, u, v) = scale::rescale_yuv420p(
                &topo,
                kernel,
                &frame.luma,
                &frame.cb,
                &frame.cr,
                frame.width,
                frame.height,
                dst_w,
                dst_h,
            );
            frame.width = dst_w;
            frame.height = dst_h;
            frame.luma = y;
            frame.cb = u;
            frame.cr = v;
        }
        tape.width = dst_w;
        tape.height = dst_h;
    }

    let after_preview = tape.frames.first().and_then(|f| PreviewPicture::from_clip(f).ok());
    vhs_restore::write_restore_output(output, &tape, vhs_restore::TAPE_PICTURE_RATE)?;
    Ok(PresetRestoreOutcome {
        plan,
        report,
        written: output.display().to_string(),
        before_preview,
        after_preview,
    })
}

/// The restore presets declaration.
///
/// Panics when the declaration cannot be read, which is an authoring error
/// the tests catch rather than a state the running surface can reach.
pub fn restore_presets_declaration() -> &'static Declaration {
    static DECLARATION: OnceLock<Declaration> = OnceLock::new();
    DECLARATION.get_or_init(|| {
        design_widgets::parse(
            RESTORE_PRESETS_SOURCE,
            &design_widgets::WIDGET,
            design_widgets::WIDGET_CATALOG,
            "widget",
        )
        .unwrap_or_else(|error| panic!("the restore presets declaration is unreadable: {error}"))
    })
}

/// The VHS restore declaration.
pub fn vhs_restore_declaration() -> &'static Declaration {
    static DECLARATION: OnceLock<Declaration> = OnceLock::new();
    DECLARATION.get_or_init(|| {
        design_widgets::parse(
            VHS_RESTORE_SOURCE,
            &design_widgets::WIDGET,
            design_widgets::WIDGET_CATALOG,
            "widget",
        )
        .unwrap_or_else(|error| panic!("the VHS restore declaration is unreadable: {error}"))
    })
}

/// Collect every command a declaration carries, as the node that declares it
/// and the command name, in a stable order.
pub fn declared_commands(declaration: &Declaration) -> Vec<(String, String)> {
    let mut out: Vec<(String, String)> = declaration
        .nodes
        .iter()
        .filter_map(|node| {
            node.text("command")
                .map(|command| (node.id.clone(), command.to_owned()))
        })
        .collect();
    out.sort();
    out
}

/// True when a command is both implemented by the widget and carried by a
/// control of the declaration the widget reads. A command either list leaves
/// out is never dispatched, so the declaration stays the only route a control
/// has to the engine.
fn dispatchable(declaration: &Declaration, commands: &[&str], command: &str) -> bool {
    commands.contains(&command)
        && declared_commands(declaration)
            .iter()
            .any(|(_, declared)| declared == command)
}

/// The index of one node of a declaration, by its identifier.
fn node_index(declaration: &Declaration, id: &str) -> Option<usize> {
    declaration.nodes.iter().position(|node| node.id == id)
}

/// The value one recipe field holds, in the words the widget shows.
fn recipe_value(recipe: &Recipe, field: &str) -> Option<String> {
    Some(match field {
        "block" => recipe.block.to_string(),
        "denoise_luma" => recipe.denoise_luma.to_string(),
        "denoise_chroma" => recipe.denoise_chroma.to_string(),
        "denoise_temporal" => recipe.denoise_temporal.to_string(),
        "deband" => recipe.deband.to_string(),
        "sharpen" => recipe.sharpen.to_string(),
        "grain_preserved" => recipe.grain_preserved.to_string(),
        "resampler" => recipe.resampler.name().to_owned(),
        "field_policy" => recipe.field_policy.name().to_owned(),
        _ => return None,
    })
}

/// One recipe row as the widget shows it: the field the declaration names,
/// the label it carries and the value the selected preset's recipe holds.
pub struct RecipeRow {
    /// The recipe field the row reads.
    pub field: String,
    /// The label the declaration carries for the row.
    pub label: String,
    /// The value the selected preset's recipe holds, in plain words.
    pub value: String,
}

/// The restore presets widget surface bound to the preset catalog.
///
/// It holds the selection the user made and builds the plan and the
/// refinement the engine produces for the selected preset.
pub struct RestorePresetsSurface {
    declaration: &'static Declaration,
    selected: usize,
    source: (u32, u32),
    requested_height: Option<u32>,
    plan: Option<Plan>,
    refinement: Option<restore_presets::Refinement>,
    exported: Option<Value>,
    media_source: Option<PathBuf>,
    media_output: Option<PathBuf>,
    last_outcome: Option<PresetRestoreOutcome>,
}

impl RestorePresetsSurface {
    /// A surface over the whole catalog with the first preset selected.
    pub fn new() -> Self {
        Self {
            declaration: restore_presets_declaration(),
            selected: 0,
            source: (720, 480),
            requested_height: None,
            plan: None,
            refinement: None,
            exported: None,
            media_source: None,
            media_output: None,
            last_outcome: None,
        }
    }

    /// Set the media source and output file paths used by `restore_media`.
    pub fn set_media_paths(&mut self, source: PathBuf, output: PathBuf) {
        self.media_source = Some(source);
        self.media_output = Some(output);
    }

    /// Record the outcome of an executed preset restoration pass.
    pub fn set_outcome(&mut self, outcome: PresetRestoreOutcome) {
        self.source = (outcome.plan.sw, outcome.plan.sh);
        self.plan = Some(outcome.plan);
        self.last_outcome = Some(outcome);
    }

    /// The outcome of the last preset media restoration pass, if one has run.
    pub fn last_outcome(&self) -> Option<&PresetRestoreOutcome> {
        self.last_outcome.as_ref()
    }

    /// The active recipe (refined if a refinement ran, otherwise the preset's own).
    pub fn active_recipe(&self) -> Recipe {
        self.refinement
            .as_ref()
            .map(|r| r.recipe)
            .unwrap_or(self.preset().recipe)
    }

    /// Run the selected preset restoration over the configured media source and output.
    pub fn restore_media(&mut self) -> R<PresetRestoreOutcome> {
        let source = self
            .media_source
            .clone()
            .ok_or("Choose a source media file before restoring with a preset")?;
        let output = self
            .media_output
            .clone()
            .ok_or("Choose an output file before restoring with a preset")?;
        let outcome = run_preset_restore(
            self.preset(),
            self.active_recipe(),
            &source,
            &output,
            self.requested_height,
        )?;
        self.set_outcome(outcome.clone());
        Ok(outcome)
    }

    /// The declaration the surface reads.
    pub fn declaration(&self) -> &'static Declaration {
        self.declaration
    }

    /// The field and the label the catalog control carries, read from the
    /// declaration's own catalog node, so a workspace labels the picker with
    /// the declaration's text and not with its own.
    pub fn catalog_control(&self) -> Option<(String, String)> {
        let node = node_index(self.declaration, CATALOG_NODE_ID)
            .and_then(|index| self.declaration.nodes.get(index))?;
        Some((
            node.text("field")?.to_owned(),
            node.text("label")?.to_owned(),
        ))
    }

    /// Every preset of the catalog, in catalog order.
    pub fn catalog(&self) -> &'static [Preset] {
        &CATALOG
    }

    /// The labels the catalog control shows, in catalog order.
    pub fn catalog_labels(&self) -> Vec<&'static str> {
        CATALOG.iter().map(|preset| preset.label).collect()
    }

    /// The selected preset.
    pub fn preset(&self) -> &'static Preset {
        &CATALOG[self.selected]
    }

    /// The index of the selected preset in the catalog.
    pub fn selected_index(&self) -> usize {
        self.selected
    }

    /// The source geometry the plan is built over.
    pub fn source(&self) -> (u32, u32) {
        self.source
    }

    /// Select a preset by its catalog id. The plan, the refinement and the
    /// export of the previous selection are dropped with it.
    pub fn select(&mut self, preset_id: &str) -> R<()> {
        let index = CATALOG
            .iter()
            .position(|preset| preset.id == preset_id)
            .ok_or_else(|| format!("The catalog carries no preset {preset_id:?}"))?;
        self.selected = index;
        self.plan = None;
        self.refinement = None;
        self.exported = None;
        Ok(())
    }

    /// Select a preset by the label the catalog control shows.
    pub fn select_label(&mut self, label: &str) -> R<()> {
        let preset = CATALOG
            .iter()
            .find(|preset| preset.label == label)
            .ok_or_else(|| format!("The catalog shows no preset {label:?}"))?;
        self.select(preset.id)
    }

    /// The recipe rows the widget shows for the selected preset, in the
    /// order the declaration names them.
    pub fn recipe_rows(&self) -> Vec<RecipeRow> {
        let declaration = self.declaration;
        let index = node_index(declaration, RECIPE_GROUP_ID)
            .expect("the declaration names the recipe group");
        let recipe = self.preset().recipe;
        declaration
            .children(index)
            .iter()
            .filter_map(|node| {
                let field = node.text("field")?;
                let value = recipe_value(&recipe, field)?;
                Some(RecipeRow {
                    field: field.to_owned(),
                    label: node.text("label").unwrap_or(field).to_owned(),
                    value,
                })
            })
            .collect()
    }

    /// Build the plan for the selected preset over the source geometry and
    /// keep it as the current plan.
    pub fn build_plan(&mut self, source: (u32, u32), requested_height: Option<u32>) -> R<Plan> {
        let plan = restore_presets::plan(self.preset(), source, requested_height)?;
        self.source = source;
        self.requested_height = requested_height;
        self.plan = Some(plan);
        self.exported = None;
        Ok(plan)
    }

    /// The current plan, when one has been built.
    pub fn plan(&self) -> Option<Plan> {
        self.plan
    }

    /// Refine the selected preset's recipe. Without an advisor - the AI
    /// switched off - the deterministic recipe stands and the refinement is
    /// complete.
    pub fn refine(&mut self, advisor: Option<&dyn RestorationAdvisor>) -> restore_presets::Refinement {
        let refinement = restore_presets::refine(self.preset(), advisor);
        self.refinement = Some(refinement);
        self.exported = None;
        self.refinement.clone().expect("the refinement was just stored")
    }

    /// The current refinement, when one has been built.
    pub fn refinement(&self) -> Option<&restore_presets::Refinement> {
        self.refinement.as_ref()
    }

    /// The plan and the recipe it was built from as an exportable document.
    pub fn export(&mut self) -> R<&Value> {
        let plan = self.plan.ok_or("There is no plan to export yet")?;
        let preset = self.preset();
        self.exported = Some(json!({
            "widget": RESTORE_PRESETS_ID,
            "preset": preset.id,
            "label": preset.label,
            "source_width": plan.sw,
            "source_height": plan.sh,
            "output_width": plan.ow,
            "output_height": plan.oh,
            "recipe": {
                "block": preset.recipe.block,
                "denoise_luma": preset.recipe.denoise_luma,
                "denoise_chroma": preset.recipe.denoise_chroma,
                "denoise_temporal": preset.recipe.denoise_temporal,
                "deband": preset.recipe.deband,
                "sharpen": preset.recipe.sharpen,
                "grain_preserved": preset.recipe.grain_preserved,
                "resampler": preset.recipe.resampler.name(),
                "field_policy": preset.recipe.field_policy.name(),
            },
        }));
        Ok(self.exported.as_ref().expect("the export was just built"))
    }

    /// The exported document, when an export has been built.
    pub fn exported(&self) -> Option<&Value> {
        self.exported.as_ref()
    }

    /// Dispatch one command the widget declares.
    pub fn run(&mut self, command: &str) -> R<()> {
        if !dispatchable(self.declaration, &RESTORE_PRESETS_COMMANDS, command) {
            return Err(format!(
                "The restore presets widget does not dispatch {command}"
            ));
        }
        match command {
            "apply_preset" => {
                let source = self.source;
                let requested_height = self.requested_height;
                self.build_plan(source, requested_height).map(|_| ())
            }
            "refine_preset" => {
                self.refine(None);
                Ok(())
            }
            "export_plan" => self.export().map(|_| ()),
            "restore_media" => self.restore_media().map(|_| ()),
            _ => Err(format!("The restore presets widget does not dispatch {command}")),
        }
    }
}


/// The VHS restore widget surface bound to the restoration engine.
///
/// It holds the restoration settings and the captured pictures, carries the
/// choices the widget's controls make and runs the restoration pass.
pub struct VhsRestoreSurface {
    declaration: &'static Declaration,
    settings: Settings,
    frames: Vec<Clip>,
    report: Option<Report>,
    exported: Option<Value>,
    before_preview: Option<PreviewPicture>,
    after_preview: Option<PreviewPicture>,
    preview_mode: PreviewMode,
    preview_split: u8,
}

impl VhsRestoreSurface {
    /// A surface over one capture initialized from persisted `studio.json`
    /// and runtime settings, failing explicitly if `studio.json` is corrupt.
    pub fn from_saved(frames: Vec<Clip>) -> R<Self> {
        let extra = crate::overrides::load_extra_settings();
        let tbc = vhs_restore::tbc_settings(&extra)?;
        let mut settings = Settings::default();
        settings.tbc = tbc;
        let before_preview = frames.first().and_then(|f| PreviewPicture::from_clip(f).ok());
        Ok(Self {
            declaration: vhs_restore_declaration(),
            settings,
            frames,
            report: None,
            exported: None,
            before_preview,
            after_preview: None,
            preview_mode: PreviewMode::Split,
            preview_split: 50,
        })
    }

    /// A surface over one capture initialized with pure built-in defaults.
    pub fn with_defaults(frames: Vec<Clip>) -> Self {
        let before_preview = frames.first().and_then(|f| PreviewPicture::from_clip(f).ok());
        Self {
            declaration: vhs_restore_declaration(),
            settings: Settings::default(),
            frames,
            report: None,
            exported: None,
            before_preview,
            after_preview: None,
            preview_mode: PreviewMode::Split,
            preview_split: 50,
        }
    }

    /// A surface over one capture initialized from saved `studio.json`
    /// settings when valid, or built-in defaults otherwise.
    #[cfg(test)]
    pub fn new(frames: Vec<Clip>) -> Self {
        Self::from_saved(frames.clone()).unwrap_or_else(|_| Self::with_defaults(frames))
    }

    /// Persist every time-base setting the surface carries to `studio.json`.
    #[cfg(test)]
    pub fn save_tbc_settings(&self) -> R<()> {
        let tbc = &self.settings.tbc;
        crate::overrides::save_studio_tbc_overrides(&[
            ("tbc.crosstalk", json!(tbc.crosstalk)),
            ("tbc.jitter_limit", json!(tbc.jitter_limit)),
            ("tbc.jitter_strength", json!(tbc.jitter_strength)),
            ("tbc.jitter_confidence", json!(tbc.jitter_confidence)),
            ("tbc.chroma_align", json!(tbc.chroma_align)),
            ("tbc.chroma_delay_limit", json!(tbc.chroma_delay_limit)),
            ("tbc.head_switch", json!(tbc.head_switch)),
            ("tbc.head_switch_inpaint", json!(tbc.head_switch_inpaint)),
            ("tbc.head_switch_max_lines", json!(tbc.head_switch_max_lines)),
            ("tbc.dropouts", json!(tbc.dropouts)),
            ("tbc.dropout_threshold", json!(tbc.dropout_threshold)),
            ("tbc.dropout_max_run", json!(tbc.dropout_max_run)),
            ("tbc.temporal_reference", json!(tbc.temporal_reference)),
            ("tbc.temporal_motion_limit", json!(tbc.temporal_motion_limit)),
            ("tbc.workers", json!(tbc.workers)),
        ])
    }

    /// Persist the single `tbc.*` override for a declared `set_tbc_*` command
    /// to `studio.json`. Non-TBC commands are a no-op.
    pub fn save_tbc_command(&self, command: &str) -> R<()> {
        let tbc = &self.settings.tbc;
        let pair: (&str, Value) = match command {
            "set_tbc_crosstalk" => ("tbc.crosstalk", json!(tbc.crosstalk)),
            "set_tbc_jitter_limit" => ("tbc.jitter_limit", json!(tbc.jitter_limit)),
            "set_tbc_jitter_strength" => ("tbc.jitter_strength", json!(tbc.jitter_strength)),
            "set_tbc_jitter_confidence" => ("tbc.jitter_confidence", json!(tbc.jitter_confidence)),
            "set_tbc_chroma_align" => ("tbc.chroma_align", json!(tbc.chroma_align)),
            "set_tbc_chroma_delay_limit" => ("tbc.chroma_delay_limit", json!(tbc.chroma_delay_limit)),
            "set_tbc_head_switch" => ("tbc.head_switch", json!(tbc.head_switch)),
            "set_tbc_head_switch_inpaint" => ("tbc.head_switch_inpaint", json!(tbc.head_switch_inpaint)),
            "set_tbc_head_switch_max_lines" => ("tbc.head_switch_max_lines", json!(tbc.head_switch_max_lines)),
            "set_tbc_dropouts" => ("tbc.dropouts", json!(tbc.dropouts)),
            "set_tbc_dropout_threshold" => ("tbc.dropout_threshold", json!(tbc.dropout_threshold)),
            "set_tbc_dropout_max_run" => ("tbc.dropout_max_run", json!(tbc.dropout_max_run)),
            "set_tbc_temporal_reference" => ("tbc.temporal_reference", json!(tbc.temporal_reference)),
            "set_tbc_temporal_motion_limit" => ("tbc.temporal_motion_limit", json!(tbc.temporal_motion_limit)),
            "set_tbc_workers" => ("tbc.workers", json!(tbc.workers)),
            _ => return Ok(()),
        };
        crate::overrides::save_studio_tbc_overrides(&[pair])
    }

    /// Record the measured report of an out-of-band restoration pass (such as
    /// the GUI worker thread) so export uses the same measured report.
    pub fn set_report(&mut self, report: Report) {
        self.report = Some(report);
        self.exported = None;
    }

    /// Update the decoded before/after preview pictures displayed on the page.
    pub fn set_preview_pictures(
        &mut self,
        before: Option<PreviewPicture>,
        after: Option<PreviewPicture>,
    ) {
        if before.is_some() {
            self.before_preview = before;
        }
        self.after_preview = after;
    }

    /// The decoded before-restoration preview picture, if loaded.
    pub fn before_preview(&self) -> Option<&PreviewPicture> {
        self.before_preview.as_ref()
    }

    /// The decoded after-restoration preview picture, if a pass has completed.
    pub fn after_preview(&self) -> Option<&PreviewPicture> {
        self.after_preview.as_ref()
    }

    /// The active preview comparison mode.
    pub fn preview_mode(&self) -> PreviewMode {
        self.preview_mode
    }

    /// The split comparison position as a percentage in 0..=100.
    pub fn preview_split(&self) -> u8 {
        self.preview_split
    }

    /// Set the preview comparison mode (`before`, `after`, or `split`).
    pub fn set_preview_mode(&mut self, field: &str) -> R<()> {
        self.preview_mode = PreviewMode::parse(field)?;
        Ok(())
    }

    /// Set the split comparison divider position (`0`..=`100`).
    pub fn set_preview_split(&mut self, field: &str) -> R<()> {
        let value = Self::tbc_count_value(field, "preview split")?;
        if value > 100 {
            return Err(format!(
                "The preview split must be between 0 and 100, got {field:?}"
            ));
        }
        self.preview_split = value as u8;
        Ok(())
    }

    /// The declaration the surface reads.
    pub fn declaration(&self) -> &'static Declaration {
        self.declaration
    }

    /// The restoration settings the surface holds.
    pub fn settings(&self) -> &Settings {
        &self.settings
    }

    /// The captured pictures the surface holds.
    pub fn frames(&self) -> &[Clip] {
        &self.frames
    }

    /// Take the pictures of another capture to restore, dropping any report
    /// the previous capture left.
    pub fn set_frames(&mut self, frames: Vec<Clip>) -> R<()> {
        if let Some(first) = frames.first() {
            for frame in frames.iter().skip(1) {
                if frame.width != first.width || frame.height != first.height {
                    return Err("Every picture of a capture shares one geometry".into());
                }
            }
        }
        self.before_preview = frames.first().and_then(|f| PreviewPicture::from_clip(f).ok());
        self.after_preview = None;
        self.frames = frames;
        self.report = None;
        self.exported = None;
        Ok(())
    }

    /// Set the field order every captured picture carries.
    pub fn set_field_order(&mut self, field: &str) -> R<()> {
        let order = FieldOrder::parse(field)?;
        for frame in &mut self.frames {
            frame.field_order = order;
        }
        self.report = None;
        self.exported = None;
        Ok(())
    }

    /// Set the deinterlacing strategy the pass uses.
    pub fn set_deinterlace(&mut self, field: &str) -> R<()> {
        self.settings.picture.deinterlace = DeinterlaceMode::parse(field)?;
        self.report = None;
        self.exported = None;
        Ok(())
    }

    /// Set the head-switch treatment the pass uses.
    pub fn set_head_switch(&mut self, field: &str) -> R<()> {
        self.settings.picture.head_switch = HeadSwitch::parse(field)?;
        self.report = None;
        self.exported = None;
        Ok(())
    }

    /// Set whether the pass aligns the colour planes with the luma sample.
    pub fn set_chroma_alignment(&mut self, field: &str) -> R<()> {
        self.settings.picture.chroma_alignment = match field.trim().to_ascii_lowercase().as_str() {
            "true" | "on" | "yes" => true,
            "false" | "off" | "no" => false,
            other => {
                return Err(format!("Use on or off for the chroma alignment, got {other}"))
            }
        };
        self.report = None;
        self.exported = None;
        Ok(())
    }

    /// Read the value one time-base switch is given from the host.
    fn tbc_switch_value(field: &str, knob: &str) -> R<bool> {
        match field.trim().to_ascii_lowercase().as_str() {
            "true" | "on" | "yes" => Ok(true),
            "false" | "off" | "no" => Ok(false),
            other => Err(format!(
                "Use on or off for the {knob} time-base switch, got {other}"
            )),
        }
    }

    /// Read the number one time-base setting is given from the host.
    fn tbc_number_value(field: &str, knob: &str) -> R<f64> {
        let value: f64 = field
            .trim()
            .parse()
            .map_err(|_| format!("The {knob} time-base setting needs a number, got {field:?}"))?;
        if !value.is_finite() {
            return Err(format!(
                "The {knob} time-base setting needs a finite number, got {field:?}"
            ));
        }
        Ok(value)
    }

    /// Read a non-negative number one time-base setting is given from the host.
    fn tbc_non_negative_value(field: &str, knob: &str) -> R<f64> {
        let value = Self::tbc_number_value(field, knob)?;
        if value < 0.0 {
            return Err(format!(
                "The {knob} time-base setting must be non-negative, got {field:?}"
            ));
        }
        Ok(value)
    }

    /// Read a unit-interval fraction (0..=1) one time-base setting is given.
    fn tbc_unit_value(field: &str, knob: &str) -> R<f64> {
        let value = Self::tbc_number_value(field, knob)?;
        if !(0.0..=1.0).contains(&value) {
            return Err(format!(
                "The {knob} time-base setting must be between 0 and 1, got {field:?}"
            ));
        }
        Ok(value)
    }

    /// Read the whole number one time-base setting is given from the host.
    fn tbc_count_value(field: &str, knob: &str) -> R<usize> {
        let value = Self::tbc_number_value(field, knob)?;
        if value < 0.0 || value.fract() != 0.0 {
            return Err(format!(
                "The {knob} time-base setting needs a whole number, got {field:?}"
            ));
        }
        Ok(value as usize)
    }

    /// Carry one time-base change into the settings and drop the report of
    /// the previous pass, because it no longer describes these settings.
    fn apply_tbc(&mut self, change: impl FnOnce(&mut vhs_tbc::Settings)) {
        change(&mut self.settings.tbc);
        self.report = None;
        self.exported = None;
    }

    /// The time-base settings the pass currently carries.
    pub fn tbc_settings(&self) -> &vhs_tbc::Settings {
        &self.settings.tbc
    }

    /// Set the crosstalk comb filter the time-base pass uses.
    pub fn set_tbc_crosstalk(&mut self, field: &str) -> R<()> {
        let value = Self::tbc_switch_value(field, "crosstalk")?;
        self.apply_tbc(|tbc| tbc.crosstalk = value);
        Ok(())
    }

    /// Set the head-switch band detection the time-base pass uses.
    pub fn set_tbc_head_switch(&mut self, field: &str) -> R<()> {
        let value = Self::tbc_switch_value(field, "head-switch")?;
        self.apply_tbc(|tbc| tbc.head_switch = value);
        Ok(())
    }

    /// Set the head-switch inpainting the time-base pass uses.
    pub fn set_tbc_head_switch_inpaint(&mut self, field: &str) -> R<()> {
        let value = Self::tbc_switch_value(field, "head-switch inpainting")?;
        self.apply_tbc(|tbc| tbc.head_switch_inpaint = value);
        Ok(())
    }

    /// Set the dropout concealment the time-base pass uses.
    pub fn set_tbc_dropouts(&mut self, field: &str) -> R<()> {
        let value = Self::tbc_switch_value(field, "dropout concealment")?;
        self.apply_tbc(|tbc| tbc.dropouts = value);
        Ok(())
    }

    /// Set the temporal reference the time-base pass uses.
    pub fn set_tbc_temporal_reference(&mut self, field: &str) -> R<()> {
        let value = Self::tbc_switch_value(field, "temporal reference")?;
        self.apply_tbc(|tbc| tbc.temporal_reference = value);
        Ok(())
    }

    /// Set the chroma delay alignment the time-base pass uses.
    pub fn set_tbc_chroma_align(&mut self, field: &str) -> R<()> {
        let value = Self::tbc_switch_value(field, "chroma delay alignment")?;
        self.apply_tbc(|tbc| tbc.chroma_align = value);
        Ok(())
    }

    /// Set the widest horizontal correction the time-base stage may apply.
    pub fn set_tbc_jitter_limit(&mut self, field: &str) -> R<()> {
        let value = Self::tbc_non_negative_value(field, "jitter limit")?;
        self.apply_tbc(|tbc| tbc.jitter_limit = value);
        Ok(())
    }

    /// Set the fraction of the measured jitter the stage corrects.
    pub fn set_tbc_jitter_strength(&mut self, field: &str) -> R<()> {
        let value = Self::tbc_unit_value(field, "jitter strength")?;
        self.apply_tbc(|tbc| tbc.jitter_strength = value);
        Ok(())
    }

    /// Set the confidence a jitter match must carry to be trusted.
    pub fn set_tbc_jitter_confidence(&mut self, field: &str) -> R<()> {
        let value = Self::tbc_non_negative_value(field, "jitter confidence")?;
        self.apply_tbc(|tbc| tbc.jitter_confidence = value);
        Ok(())
    }

    /// Set the widest colour delay the stage may correct.
    pub fn set_tbc_chroma_delay_limit(&mut self, field: &str) -> R<()> {
        let value = Self::tbc_count_value(field, "chroma delay limit")?;
        self.apply_tbc(|tbc| tbc.chroma_delay_limit = value);
        Ok(())
    }

    /// Set the widest head-switch band the stage repairs.
    pub fn set_tbc_head_switch_max_lines(&mut self, field: &str) -> R<()> {
        let value = Self::tbc_count_value(field, "head-switch band size")?;
        self.apply_tbc(|tbc| tbc.head_switch_max_lines = value);
        Ok(())
    }

    /// Set the deviation that marks a dropout sample.
    pub fn set_tbc_dropout_threshold(&mut self, field: &str) -> R<()> {
        let value = Self::tbc_non_negative_value(field, "dropout threshold")?;
        self.apply_tbc(|tbc| tbc.dropout_threshold = value);
        Ok(())
    }

    /// Set the longest dropout run the stage conceals.
    pub fn set_tbc_dropout_max_run(&mut self, field: &str) -> R<()> {
        let value = Self::tbc_count_value(field, "dropout run limit")?;
        self.apply_tbc(|tbc| tbc.dropout_max_run = value);
        Ok(())
    }

    /// Set the motion that still counts as a static scene.
    pub fn set_tbc_temporal_motion_limit(&mut self, field: &str) -> R<()> {
        let value = Self::tbc_non_negative_value(field, "static-scene motion limit")?;
        self.apply_tbc(|tbc| tbc.temporal_motion_limit = value);
        Ok(())
    }

    /// Set the worker bands the time-base stage runs on.
    pub fn set_tbc_workers(&mut self, field: &str) -> R<()> {
        let value = Self::tbc_count_value(field, "time-base workers")?;
        self.apply_tbc(|tbc| tbc.workers = value);
        Ok(())
    }

    /// Run the restoration pass over the captured pictures.
    pub fn restore(&mut self) -> R<Report> {
        self.before_preview = self
            .frames
            .first()
            .and_then(|f| PreviewPicture::from_clip(f).ok());
        let report = vhs_restore::restore(&mut self.frames, &self.settings, None)?;
        self.after_preview = self
            .frames
            .first()
            .and_then(|f| PreviewPicture::from_clip(f).ok());
        self.report = Some(report);
        self.exported = None;
        Ok(self.report.clone().expect("the report was just stored"))
    }

    /// The outcome of the last pass, when one has run.
    pub fn report(&self) -> Option<&Report> {
        self.report.as_ref()
    }

    /// The last report as an exportable document. The document is the same
    /// one the command line writes: the measured picture and sound before and
    /// after, and the time-base correction outcome the pass reports.
    pub fn export(&mut self) -> R<&Value> {
        let report = self.report.as_ref().ok_or("There is no report to export yet")?;
        let mut document = vhs_restore::report_json(report);
        if let Some(object) = document.as_object_mut() {
            object.insert("widget".to_owned(), json!(VHS_RESTORE_ID));
        }
        self.exported = Some(document);
        Ok(self.exported.as_ref().expect("the export was just built"))
    }

    /// The exported document, when an export has been built.
    pub fn exported(&self) -> Option<&Value> {
        self.exported.as_ref()
    }

    /// Dispatch one command the widget declares, with the value the control
    /// that dispatched it carries. A mode selection carries the mode the
    /// declaration names; a switch carries the value the host gives it, not
    /// the field the declaration names.
    pub fn run(&mut self, command: &str, field: &str) -> R<()> {
        if !dispatchable(self.declaration, &VHS_RESTORE_COMMANDS, command) {
            return Err(format!("The VHS restore widget does not dispatch {command}"));
        }
        match command {
            "select_field_order" => self.set_field_order(field),
            "select_deinterlace" => self.set_deinterlace(field),
            "set_head_switch" => self.set_head_switch(field),
            "set_chroma_alignment" => self.set_chroma_alignment(field),
            "set_tbc_crosstalk" => self.set_tbc_crosstalk(field),
            "set_tbc_head_switch" => self.set_tbc_head_switch(field),
            "set_tbc_head_switch_inpaint" => self.set_tbc_head_switch_inpaint(field),
            "set_tbc_dropouts" => self.set_tbc_dropouts(field),
            "set_tbc_temporal_reference" => self.set_tbc_temporal_reference(field),
            "set_tbc_chroma_align" => self.set_tbc_chroma_align(field),
            "set_tbc_jitter_limit" => self.set_tbc_jitter_limit(field),
            "set_tbc_jitter_strength" => self.set_tbc_jitter_strength(field),
            "set_tbc_jitter_confidence" => self.set_tbc_jitter_confidence(field),
            "set_tbc_chroma_delay_limit" => self.set_tbc_chroma_delay_limit(field),
            "set_tbc_head_switch_max_lines" => self.set_tbc_head_switch_max_lines(field),
            "set_tbc_dropout_threshold" => self.set_tbc_dropout_threshold(field),
            "set_tbc_dropout_max_run" => self.set_tbc_dropout_max_run(field),
            "set_tbc_temporal_motion_limit" => self.set_tbc_temporal_motion_limit(field),
            "set_tbc_workers" => self.set_tbc_workers(field),
            "select_preview_mode" => self.set_preview_mode(field),
            "set_preview_split" => self.set_preview_split(field),
            "restore_capture" => self.restore().map(|_| ()),
            "export_report" => self.export().map(|_| ()),
            _ => Err(format!("The VHS restore widget does not dispatch {command}")),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A mid grey picture with a deterministic speckle, so a denoise pass
    /// has something to measure and to reduce.
    fn noisy_clip(width: usize, height: usize, order: FieldOrder) -> Clip {
        let mut clip = Clip::new(width, height, order);
        let mut state = 0x2545F491u32;
        for value in clip.luma.iter_mut() {
            state = state.wrapping_mul(1664525).wrapping_add(1013904223);
            *value = 96 + ((state >> 16) % 32) as u8;
        }
        clip
    }

    #[test]
    fn the_restore_presets_declaration_carries_the_widget_contract() {
        let declaration = restore_presets_declaration();
        assert_eq!(declaration.id, RESTORE_PRESETS_ID);
        assert_eq!(declaration.catalog, design_widgets::WIDGET_CATALOG);
        assert_eq!(declaration.schema_version, 2);
        assert_eq!(declaration.surface_class, "widget");
        assert_eq!(declaration.slots.len(), design_widgets::WIDGET.len());
        assert_eq!(declaration.slot_children("decoration").len(), 1);
        assert_eq!(declaration.slot_children("content").len(), 2);
        assert_eq!(declaration.slot_children("status").len(), 1);
        assert_eq!(declaration.slot_children("actions").len(), 4);
        assert!(declaration.slot_children("future_extensions").is_empty());
        assert_eq!(declaration.root().text("title"), Some("Restore presets"));
    }

    #[test]
    fn the_vhs_restore_declaration_carries_the_widget_contract() {
        let declaration = vhs_restore_declaration();
        assert_eq!(declaration.id, VHS_RESTORE_ID);
        assert_eq!(declaration.catalog, design_widgets::WIDGET_CATALOG);
        assert_eq!(declaration.schema_version, 2);
        assert_eq!(declaration.surface_class, "widget");
        assert_eq!(declaration.slots.len(), design_widgets::WIDGET.len());
        assert_eq!(declaration.slot_children("decoration").len(), 1);
        assert_eq!(declaration.slot_children("content").len(), 5);
        assert_eq!(declaration.slot_children("status").len(), 1);
        assert_eq!(declaration.slot_children("actions").len(), 2);
        assert!(declaration.slot_children("future_extensions").is_empty());
        assert_eq!(declaration.root().text("title"), Some("VHS restore"));
    }

    #[test]
    fn every_label_the_declarations_carry_is_neutral() {
        for declaration in [restore_presets_declaration(), vhs_restore_declaration()] {
            for label in declaration.labels() {
                assert!(
                    design_widgets::forbidden_label(label).is_none(),
                    "{} carries the label {label:?} with a forbidden word",
                    declaration.id
                );
                assert!(
                    design_widgets::version_number(label).is_none(),
                    "{} carries the label {label:?} with a version number",
                    declaration.id
                );
            }
        }
    }

    #[test]
    fn every_word_the_engines_put_on_screen_is_neutral() {
        for preset in CATALOG.iter() {
            for text in [preset.label, preset.description] {
                assert!(design_widgets::forbidden_label(text).is_none(), "{text:?}");
                assert!(design_widgets::version_number(text).is_none(), "{text:?}");
            }
            for text in [
                preset.class.label(),
                preset.recipe.resampler.label(),
                preset.recipe.field_policy.label(),
            ] {
                assert!(design_widgets::forbidden_label(text).is_none(), "{text:?}");
                assert!(design_widgets::version_number(text).is_none(), "{text:?}");
            }
        }
        for order in [
            FieldOrder::Unknown,
            FieldOrder::Progressive,
            FieldOrder::TopFieldFirst,
            FieldOrder::BottomFieldFirst,
        ] {
            let text = order.label();
            assert!(design_widgets::forbidden_label(text).is_none(), "{text:?}");
            assert!(design_widgets::version_number(text).is_none(), "{text:?}");
        }
        for mode in [
            DeinterlaceMode::None,
            DeinterlaceMode::Bob,
            DeinterlaceMode::Blend,
            DeinterlaceMode::Adaptive,
        ] {
            let text = mode.label();
            assert!(design_widgets::forbidden_label(text).is_none(), "{text:?}");
            assert!(design_widgets::version_number(text).is_none(), "{text:?}");
        }
    }

    #[test]
    fn the_catalog_control_lists_every_preset_in_catalog_order() {
        let declaration = restore_presets_declaration();
        let node = declaration.node(CATALOG_NODE_ID).expect("the catalog control is declared");
        let forms: Vec<&str> = node
            .properties
            .get("forms")
            .and_then(Value::as_array)
            .map(|items| items.iter().filter_map(Value::as_str).collect())
            .unwrap_or_default();
        let labels: Vec<&str> = CATALOG.iter().map(|preset| preset.label).collect();
        assert_eq!(forms, labels);
        assert_eq!(node.text("field"), Some("preset"));
    }

    #[test]
    fn the_recipe_readouts_name_every_recipe_field_in_order() {
        let declaration = restore_presets_declaration();
        let index = node_index(declaration, RECIPE_GROUP_ID).expect("the recipe group");
        let fields: Vec<String> = declaration
            .children(index)
            .iter()
            .filter_map(|node| node.text("field").map(str::to_owned))
            .collect();
        assert_eq!(
            fields,
            vec![
                "block",
                "denoise_luma",
                "denoise_chroma",
                "denoise_temporal",
                "deband",
                "sharpen",
                "grain_preserved",
                "resampler",
                "field_policy",
            ]
        );
    }

    #[test]
    fn the_vhs_restore_choices_match_the_engine_their_values_parse() {
        let declaration = vhs_restore_declaration();
        let index = node_index(declaration, "content.disc-library.vhs_restore.field_order")
            .expect("the field order group");
        let fields: Vec<String> = declaration
            .children(index)
            .iter()
            .filter_map(|node| node.text("field").map(str::to_owned))
            .collect();
        assert_eq!(fields, vec!["progressive", "top", "bottom"]);
        for field in &fields {
            assert!(FieldOrder::parse(field).is_ok(), "{field} does not parse");
        }
        let index = node_index(declaration, "content.disc-library.vhs_restore.deinterlace")
            .expect("the deinterlace group");
        let fields: Vec<String> = declaration
            .children(index)
            .iter()
            .filter_map(|node| node.text("field").map(str::to_owned))
            .collect();
        assert_eq!(fields, vec!["none", "bob", "blend", "adaptive"]);
        for field in &fields {
            assert!(DeinterlaceMode::parse(field).is_ok(), "{field} does not parse");
        }
    }

    #[test]
    fn the_correction_switches_name_their_engine_fields() {
        let declaration = vhs_restore_declaration();
        let index = node_index(declaration, "content.disc-library.vhs_restore.correction")
            .expect("the correction group");
        let children = declaration.children(index);
        assert_eq!(children.len(), 2);
        let head_switch = children
            .iter()
            .find(|node| node.text("field") == Some("head_switch"))
            .expect("the head switch is declared");
        assert_eq!(head_switch.text("command"), Some("set_head_switch"));
        let chroma = children
            .iter()
            .find(|node| node.text("field") == Some("chroma_alignment"))
            .expect("the chroma alignment is declared");
        assert_eq!(chroma.text("command"), Some("set_chroma_alignment"));
    }

    #[test]
    fn the_time_base_controls_name_their_engine_fields() {
        let declaration = vhs_restore_declaration();
        let index = node_index(declaration, "content.disc-library.vhs_restore.time_base")
            .expect("the time-base group");
        let children = declaration.children(index);
        assert_eq!(children.len(), 15);
        let expected: [(&str, &str); 15] = [
            ("crosstalk", "set_tbc_crosstalk"),
            ("head_switch", "set_tbc_head_switch"),
            ("head_switch_inpaint", "set_tbc_head_switch_inpaint"),
            ("dropouts", "set_tbc_dropouts"),
            ("temporal_reference", "set_tbc_temporal_reference"),
            ("chroma_align", "set_tbc_chroma_align"),
            ("jitter_limit", "set_tbc_jitter_limit"),
            ("jitter_strength", "set_tbc_jitter_strength"),
            ("jitter_confidence", "set_tbc_jitter_confidence"),
            ("chroma_delay_limit", "set_tbc_chroma_delay_limit"),
            ("head_switch_max_lines", "set_tbc_head_switch_max_lines"),
            ("dropout_threshold", "set_tbc_dropout_threshold"),
            ("dropout_max_run", "set_tbc_dropout_max_run"),
            ("temporal_motion_limit", "set_tbc_temporal_motion_limit"),
            ("workers", "set_tbc_workers"),
        ];
        for (field, command) in expected {
            let node = children
                .iter()
                .find(|node| node.text("field") == Some(field))
                .unwrap_or_else(|| panic!("the {field} time-base control is declared"));
            assert_eq!(node.text("command"), Some(command), "{field}");
        }
        // The six switches are declared as switches and the nine numeric
        // controls as text fields, so a host reads each control as its kind.
        let switches = children
            .iter()
            .filter(|node| node.widget_class == "switch")
            .count();
        assert_eq!(switches, 6, "six of the time-base controls are switches");
        let text_fields = children
            .iter()
            .filter(|node| node.widget_class == "text_field")
            .count();
        assert_eq!(text_fields, 9, "nine of the time-base controls are text fields");
    }

    /// The command names one declaration carries, sorted and deduplicated.
    fn command_names(declaration: &Declaration) -> Vec<String> {
        let mut names: Vec<String> = declared_commands(declaration)
            .into_iter()
            .map(|(_, command)| command)
            .collect();
        names.sort();
        names.dedup();
        names
    }

    #[test]
    fn every_command_the_declarations_carry_is_dispatched() {
        let declared = command_names(restore_presets_declaration());
        let mut expected: Vec<String> =
            RESTORE_PRESETS_COMMANDS.iter().map(|command| (*command).to_owned()).collect();
        expected.sort();
        assert_eq!(
            declared, expected,
            "the declarations and the surface disagree on the commands"
        );
        let declared = command_names(vhs_restore_declaration());
        let mut expected: Vec<String> =
            VHS_RESTORE_COMMANDS.iter().map(|command| (*command).to_owned()).collect();
        expected.sort();
        assert_eq!(
            declared, expected,
            "the declarations and the surface disagree on the commands"
        );
    }

    #[test]
    fn every_declared_control_dispatches_through_the_surface() {
        let _lock = crate::overrides::test_env_lock();
        let data = crate::overrides::TestDataDir::new("dispatch-restore");
        let source_path = data.path.join("sample.tape");
        let output_path = data.path.join("restored.mp4");
        let mut container = vhs_restore::Container::new(64, 48, FieldOrder::Progressive);
        container.frames = vec![
            noisy_clip(64, 48, FieldOrder::Progressive),
            noisy_clip(64, 48, FieldOrder::Progressive),
        ];
        vhs_restore::write_container(&source_path, &container).expect("sample capture writes");

        let mut presets = RestorePresetsSurface::new();
        presets.select_label("Film grain").expect("the label selects");
        presets.set_media_paths(source_path, output_path.clone());
        for command in RESTORE_PRESETS_COMMANDS {
            presets.run(command).unwrap_or_else(|error| panic!("{command}: {error}"));
        }
        assert!(output_path.is_file(), "restore_media must write a real output file");
        let outcome = presets
            .last_outcome()
            .expect("restore_media records its outcome");
        assert_eq!(outcome.report.frames, 2);
        assert!(outcome.before_preview.is_some());
        assert!(outcome.after_preview.is_some());
        let reloaded = vhs_restore::load(
            &output_path.display().to_string(),
            None,
            FieldOrder::Unknown,
        )
        .expect("preset restored mp4 reloads cleanly");
        assert_eq!(reloaded.frames.len(), 2);

        let mut vhs = VhsRestoreSurface::new(vec![
            noisy_clip(64, 64, FieldOrder::TopFieldFirst),
            noisy_clip(64, 64, FieldOrder::TopFieldFirst),
        ]);
        assert!(vhs.before_preview().is_some());
        assert!(vhs.after_preview().is_none());
        // The mode selections take the mode the declaration names.
        for node in vhs.declaration().nodes.iter() {
            if let (Some("select_field_order"), Some(field)) =
                (node.text("command"), node.text("field"))
            {
                vhs.run("select_field_order", field)
                    .unwrap_or_else(|error| panic!("{field}: {error}"));
            }
            if let (Some("select_deinterlace"), Some(field)) =
                (node.text("command"), node.text("field"))
            {
                vhs.run("select_deinterlace", field)
                    .unwrap_or_else(|error| panic!("{field}: {error}"));
            }
            if let (Some("select_preview_mode"), Some(field)) =
                (node.text("command"), node.text("field"))
            {
                vhs.run("select_preview_mode", field)
                    .unwrap_or_else(|error| panic!("{field}: {error}"));
            }
        }
        vhs.run("set_preview_split", "35").expect("preview split accepts 0..=100");
        assert_eq!(vhs.preview_split(), 35);
        assert!(vhs.run("set_preview_split", "150").is_err());
        // The switches take the value the host gives them, not the field the
        // declaration names.
        vhs.run("set_head_switch", "auto")
            .expect("the head switch takes a value");
        vhs.run("set_chroma_alignment", "on")
            .expect("the chroma switch takes a value");
        let error = vhs
            .run("set_head_switch", "head_switch")
            .expect_err("a field name is not a switch value");
        assert!(error.contains("head switch"), "{error}");
        // Every time-base command the declaration carries dispatches through
        // the surface: the switches take a value and the numeric controls take
        // a number.
        for (command, value) in [
            ("set_tbc_crosstalk", "on"),
            ("set_tbc_head_switch", "off"),
            ("set_tbc_head_switch_inpaint", "on"),
            ("set_tbc_dropouts", "on"),
            ("set_tbc_temporal_reference", "off"),
            ("set_tbc_chroma_align", "on"),
            ("set_tbc_jitter_limit", "6"),
            ("set_tbc_jitter_strength", "0.8"),
            ("set_tbc_jitter_confidence", "0.6"),
            ("set_tbc_chroma_delay_limit", "3"),
            ("set_tbc_head_switch_max_lines", "12"),
            ("set_tbc_dropout_threshold", "48"),
            ("set_tbc_dropout_max_run", "5"),
            ("set_tbc_temporal_motion_limit", "2.5"),
            ("set_tbc_workers", "4"),
        ] {
            vhs.run(command, value)
                .unwrap_or_else(|error| panic!("{command}: {error}"));
        }
        let error = vhs
            .run("set_tbc_workers", "many")
            .expect_err("a word is not a time-base number");
        assert!(error.contains("needs a number"), "{error}");
        let error = vhs
            .run("set_tbc_workers", "2.5")
            .expect_err("a fraction is not a time-base count");
        assert!(error.contains("whole number"), "{error}");
        let error = vhs
            .run("set_tbc_crosstalk", "maybe")
            .expect_err("a word is not a time-base switch value");
        assert!(error.contains("crosstalk"), "{error}");
        vhs.run("restore_capture", "").expect("the pass runs");
        assert!(vhs.after_preview().is_some());
        vhs.run("export_report", "").expect("the report exports");
    }

    #[test]
    fn selecting_a_preset_drops_the_previous_plan() {
        let mut surface = RestorePresetsSurface::new();
        surface.select("tape-interlaced").expect("the preset selects");
        let plan = surface
            .build_plan((720, 480), None)
            .expect("the plan builds");
        assert_eq!((plan.sw, plan.sh, plan.ow, plan.oh), (720, 480, 1620, 1080));
        assert_eq!(surface.plan(), Some(plan));
        surface.select("dvd-480-to-1080").expect("the next preset selects");
        assert_eq!(surface.plan(), None);
        assert_eq!(surface.preset().id, "dvd-480-to-1080");
    }

    #[test]
    fn the_plan_keeps_the_source_aspect_and_the_preset_height() {
        let mut surface = RestorePresetsSurface::new();
        surface.select("dvd-480-to-1080").expect("the preset selects");
        let plan = surface
            .build_plan((720, 480), None)
            .expect("the plan builds");
        assert_eq!((plan.sw, plan.sh), (720, 480));
        assert_eq!(plan.oh, 1080);
        assert_eq!(plan.ow, 1620);
    }

    #[test]
    fn a_preset_refuses_a_source_that_does_not_fit_it() {
        let mut surface = RestorePresetsSurface::new();
        surface.select("tape-interlaced").expect("the preset selects");
        let error = surface
            .build_plan((1920, 1080), None)
            .expect_err("a high definition source does not fit the tape preset");
        assert!(error.contains("Analog tape"), "{error}");
    }

    #[test]
    fn refining_without_a_peer_keeps_the_deterministic_recipe() {
        let mut surface = RestorePresetsSurface::new();
        surface.select("film-grain").expect("the preset selects");
        let refinement = surface.refine(None);
        assert!(!refinement.advised);
        assert!(refinement.applied.is_empty());
        assert!(refinement.refused.is_none());
        assert_eq!(refinement.recipe.block, CATALOG[5].recipe.block);
        assert_eq!(refinement.recipe.denoise_luma, CATALOG[5].recipe.denoise_luma);
        assert_eq!(
            refinement.recipe.resampler.name(),
            CATALOG[5].recipe.resampler.name()
        );
        assert_eq!(
            refinement.recipe.field_policy.name(),
            CATALOG[5].recipe.field_policy.name()
        );
    }

    #[test]
    fn the_recipe_rows_carry_the_declaration_labels_and_the_preset_values() {
        let surface = RestorePresetsSurface::new();
        let rows = surface.recipe_rows();
        assert_eq!(rows.len(), 9);
        assert_eq!(rows[0].field, "block");
        assert_eq!(rows[0].label, "Block reduction");
        assert_eq!(rows[0].value, surface.preset().recipe.block.to_string());
        assert_eq!(rows[7].field, "resampler");
        assert_eq!(rows[7].value, surface.preset().recipe.resampler.name());
        assert_eq!(rows[8].field, "field_policy");
        assert_eq!(rows[8].value, surface.preset().recipe.field_policy.name());
    }

    #[test]
    fn exporting_a_plan_writes_the_preset_and_the_recipe() {
        let mut surface = RestorePresetsSurface::new();
        surface.select("animation").expect("the preset selects");
        surface.build_plan((720, 480), None).expect("the plan builds");
        let exported = surface.export().expect("the plan exports").clone();
        assert_eq!(exported["preset"], "animation");
        assert_eq!(exported["label"], "Animation");
        assert_eq!(exported["source_width"], 720);
        assert_eq!(exported["source_height"], 480);
        assert_eq!(
            exported["recipe"]["resampler"],
            CATALOG[6].recipe.resampler.name()
        );
        assert_eq!(
            exported["recipe"]["field_policy"],
            CATALOG[6].recipe.field_policy.name()
        );
        assert_eq!(surface.exported(), Some(&exported));
    }

    #[test]
    fn exporting_without_a_plan_is_refused() {
        let mut surface = RestorePresetsSurface::new();
        let error = surface.export().expect_err("there is no plan yet");
        assert!(error.contains("no plan"), "{error}");
    }

    #[test]
    fn restoring_a_capture_reports_the_measured_change() {
        let mut surface = VhsRestoreSurface::new(vec![
            noisy_clip(64, 64, FieldOrder::TopFieldFirst),
            noisy_clip(64, 64, FieldOrder::TopFieldFirst),
        ]);
        let report = surface.restore().expect("the pass runs");
        assert_eq!(report.frames, 2);
        assert_eq!(report.field_order, FieldOrder::TopFieldFirst);
        assert!(report.after.luma_noise <= report.before.luma_noise);
        let stored = surface.report().expect("the surface keeps the report");
        assert_eq!(stored.frames, report.frames);
        assert_eq!(stored.field_order, report.field_order);
    }

    #[test]
    fn the_widget_choices_reach_the_engine_settings() {
        let mut surface = VhsRestoreSurface::new(vec![noisy_clip(64, 64, FieldOrder::Unknown)]);
        surface
            .run("select_field_order", "bottom")
            .expect("the field order selects");
        assert!(surface.frames()[0].field_order == FieldOrder::BottomFieldFirst);
        surface
            .run("select_deinterlace", "bob")
            .expect("the deinterlace selects");
        assert!(surface.settings().picture.deinterlace == DeinterlaceMode::Bob);
        surface.run("set_head_switch", "off").expect("the switch sets");
        assert!(surface.settings().picture.head_switch == HeadSwitch::Off);
        surface
            .run("set_chroma_alignment", "off")
            .expect("the switch sets");
        assert!(!surface.settings().picture.chroma_alignment);
        surface
            .run("set_tbc_crosstalk", "off")
            .expect("the time-base switch sets");
        assert!(!surface.tbc_settings().crosstalk);
        surface
            .run("set_tbc_jitter_limit", "9.5")
            .expect("the time-base control sets");
        assert_eq!(surface.tbc_settings().jitter_limit, 9.5);
        surface
            .run("set_tbc_workers", "3")
            .expect("the time-base count sets");
        assert_eq!(surface.tbc_settings().workers, 3);
        let error = surface
            .run("select_deinterlace", "weave-x")
            .expect_err("an unknown mode is refused");
        assert!(error.contains("deinterlace"), "{error}");
    }

    #[test]
    fn the_default_settings_stay_inside_their_documented_ranges() {
        let surface = VhsRestoreSurface::new(vec![]);
        let settings = surface.settings();
        for (name, low, high) in vhs_restore::PICTURE_BOUNDS {
            let value = match name {
                "motion_threshold" => settings.picture.motion_threshold,
                "luma_denoise" => settings.picture.luma_denoise,
                "chroma_denoise" => settings.picture.chroma_denoise,
                "temporal_denoise" => settings.picture.temporal_denoise,
                "tracking" => settings.picture.tracking,
                "jitter_limit" => settings.picture.jitter_limit as f64,
                other => panic!("the picture bounds name {other}, which the surface does not know"),
            };
            assert!(
                (low..=high).contains(&value),
                "{name} sits at {value}, outside {low}..{high}"
            );
        }
        for (name, low, high) in vhs_restore::SOUND_BOUNDS {
            let value = match name {
                "hum_frequency" => settings.sound.hum_frequency,
                "hum_harmonics" => settings.sound.hum_harmonics as f64,
                "hiss" => settings.sound.hiss,
                "click_threshold" => settings.sound.click_threshold,
                other => panic!("the sound bounds name {other}, which the surface does not know"),
            };
            assert!(
                (low..=high).contains(&value),
                "{name} sits at {value}, outside {low}..{high}"
            );
        }
    }

    #[test]
    fn exporting_a_report_writes_the_measured_values() {
        let mut surface = VhsRestoreSurface::new(vec![noisy_clip(64, 64, FieldOrder::Progressive)]);
        surface.restore().expect("the pass runs");
        let exported = surface.export().expect("the report exports").clone();
        assert_eq!(exported["frames"], 1);
        assert_eq!(exported["field_order"], "progressive");
        assert!(exported["before"]["luma_noise"].is_number());
        assert!(exported["after"]["luma_noise"].is_number());
        assert_eq!(surface.exported(), Some(&exported));
    }

    #[test]
    fn a_restore_without_pictures_is_refused() {
        let mut surface = VhsRestoreSurface::new(vec![]);
        let error = surface.restore().expect_err("the capture is empty");
        assert!(error.contains("no pictures"), "{error}");
    }

    #[test]
    fn vhs_restore_surface_loads_saves_and_rejects_corrupt_studio_json() {
        let _lock = crate::overrides::test_env_lock();
        let data = crate::overrides::TestDataDir::new("vhs-surface-studio");
        crate::overrides::clear_cli_overrides();
        std::fs::write(
            data.path.join("studio.json"),
            r#"{"mode":"basic","profile":{},"overrides":{"tbc.jitter_strength":0.5,"tbc.crosstalk":false,"tbc.workers":5},"proposals":{}}"#,
        )
        .unwrap();

        let mut surface = VhsRestoreSurface::from_saved(vec![]).expect("loads valid studio.json");
        assert_eq!(surface.tbc_settings().jitter_strength, 0.5);
        assert!(!surface.tbc_settings().crosstalk);
        assert_eq!(surface.tbc_settings().workers, 5);

        // VhsRestoreSurface::new also honors saved studio.json.
        let loaded = VhsRestoreSurface::new(vec![]);
        assert_eq!(loaded.tbc_settings().jitter_strength, 0.5);
        assert!(!loaded.tbc_settings().crosstalk);

        // Saving a GUI edit persists back to studio.json readable by SettingsRegistry.
        surface.run("set_tbc_jitter_strength", "0.75").unwrap();
        surface.save_tbc_command("set_tbc_jitter_strength").unwrap();
        let reg = crate::settings_registry::SettingsRegistry::load_file(
            &data.path.join("studio.json"),
        )
        .expect("saved studio.json parses in SettingsRegistry");
        assert_eq!(
            reg.get("tbc.jitter_strength").unwrap(),
            crate::settings_registry::SettingValue::Float(0.75)
        );

        // Negative jitter_limit and out-of-range jitter_strength are rejected.
        assert!(surface.run("set_tbc_jitter_limit", "-4").is_err());
        assert!(surface.run("set_tbc_jitter_strength", "1.5").is_err());

        // Corrupt studio.json fails cleanly on from_saved.
        std::fs::write(data.path.join("studio.json"), "{broken").unwrap();
        let err = VhsRestoreSurface::from_saved(vec![])
            .err()
            .expect("corrupt studio.json must fail");
        assert!(err.contains("studio.json"), "{err}");
    }

    #[test]
    fn the_module_carries_no_unsafe_code() {
        // The check covers the product code only: the tests below carry the
        // word inside their own literals, and a literal is not code.
        let source = include_str!("dazzle_restore_widgets.rs");
        let product = source
            .split_once("#[cfg(test)]")
            .map_or(source, |(head, _)| head);
        let carries_unsafe = product
            .split(|c: char| !c.is_alphanumeric() && c != '_')
            .any(|word| word == "unsafe");
        assert!(
            !carries_unsafe,
            "the binding module carries an unsafe token"
        );
    }
}