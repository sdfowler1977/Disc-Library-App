//! Lane 51: the series planner and the delivery profiles widget bindings.
//!
//! The two widget declarations under `design/widgets/` are compiled into the
//! product and bound to the built-in engines: the series planner reads the
//! disc title inventory through the series engine, and the delivery profiles
//! surface predicts every delivery profile's output and checks it against a
//! volume's free space.
//!
//! The surface keeps the engine's plan and the engine's delivery record, and
//! every view model is derived from them, never from a number the widget
//! restates. The geometry tokens are read from each declaration's own panel
//! node, so the layout is authored in the declaration and proved here.
//!
//! The engines refuse their own inputs: the series engine returns no plan for
//! titles that form no series, and the delivery engine refuses picture sizes,
//! aspects, frame rates and program lengths outside its contract. The binding
//! passes the refusal text through untouched, so every refusal names the
//! field the author has to correct.

use std::sync::OnceLock;

use serde_json::{json, Value};

use crate::delivery_profiles::{DeliveryPlan, PlaybackProfile, SizeEstimate, SpaceVerdict};
use crate::design_widgets::{Declaration, WIDGET, WIDGET_CATALOG};
use crate::disc::R;
use crate::media_pipeline::profile::{Colour, Profile};
use crate::series;

// ---------------------------------------------------------------------------
// The declaration bindings
// ---------------------------------------------------------------------------

/// The series planner declaration, relative to the design directory.
pub const SERIES_PLANNER_WIDGET_FILE: &str =
    "src/ui_assets/widgets/widget.disc-library.series-planner.dzv3";

/// The delivery profiles declaration, relative to the design directory.
pub const DELIVERY_PROFILES_WIDGET_FILE: &str =
    "src/ui_assets/widgets/widget.disc-library.delivery-profiles.dzv3";

const SERIES_PLANNER_SOURCE: &str =
    include_str!("ui_assets/widgets/widget.disc-library.series-planner.dzv3");
const DELIVERY_PROFILES_SOURCE: &str =
    include_str!("ui_assets/widgets/widget.disc-library.delivery-profiles.dzv3");

/// The stable identifier of the series planner widget.
pub const SERIES_PLANNER_ID: &str = "widget.disc-library.series-planner";

/// The stable identifier of the delivery profiles widget.
pub const DELIVERY_PROFILES_ID: &str = "widget.disc-library.delivery-profiles";

/// The data contract the series planner reads.
pub const SERIES_PLANNER_DATA_CONTRACT: &str = "series.plan.review";

/// The data contract the delivery profiles surface reads.
pub const DELIVERY_PROFILES_DATA_CONTRACT: &str = "delivery.profile.estimates";

/// Every command the series planner declares, as (node id, command name),
/// sorted by node id.
pub const SERIES_PLANNER_COMMANDS: &[(&str, &str)] = &[
    (
        "widget.disc-library.series-planner.actions.build_plan",
        "build_plan",
    ),
    (
        "widget.disc-library.series-planner.actions.report",
        "report",
    ),
    (
        "widget.disc-library.series-planner.actions.set_identity",
        "set_identity",
    ),
    (
        "widget.disc-library.series-planner.actions.suggest_names",
        "suggest_names",
    ),
];

/// Every command the delivery profiles surface declares, as (node id,
/// command name), sorted by node id.
pub const DELIVERY_PROFILES_COMMANDS: &[(&str, &str)] = &[
    (
        "widget.disc-library.delivery-profiles.actions.check_space",
        "check_space",
    ),
    (
        "widget.disc-library.delivery-profiles.actions.estimate_delivery",
        "estimate_delivery",
    ),
];

/// The series planner declaration, parsed and digest-checked.
///
/// Panics when the declaration cannot be read, which is an authoring error
/// the tests catch rather than a state the running surface can reach.
pub fn series_planner_declaration() -> &'static Declaration {
    static DECLARATION: OnceLock<Declaration> = OnceLock::new();
    DECLARATION.get_or_init(|| {
        crate::design_widgets::parse_runtime(
            SERIES_PLANNER_SOURCE,
            &WIDGET,
            WIDGET_CATALOG,
            "widget",
        )
        .unwrap_or_else(|error| {
            panic!("the series planner declaration is unreadable: {error}")
        })
    })
}

/// The delivery profiles declaration, parsed structurally for runtime use.
///
/// Panics when the declaration cannot be read, which is an authoring error
/// the tests catch rather than a state the running surface can reach.
pub fn delivery_profiles_declaration() -> &'static Declaration {
    static DECLARATION: OnceLock<Declaration> = OnceLock::new();
    DECLARATION.get_or_init(|| {
        crate::design_widgets::parse_runtime(
            DELIVERY_PROFILES_SOURCE,
            &WIDGET,
            WIDGET_CATALOG,
            "widget",
        )
        .unwrap_or_else(|error| {
            panic!("the delivery profiles declaration is unreadable: {error}")
        })
    })
}

/// Every command a declaration instantiates, as (node id, command name),
/// sorted.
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

// ---------------------------------------------------------------------------
// The shared view helpers
// ---------------------------------------------------------------------------

/// The panel geometry a widget draws its rows with, read from the
/// declaration's own geometry tokens.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PanelGeometry {
    /// The row height the panel declares, in DIP.
    pub row_height_dip: f32,
    /// The gap the panel declares, in DIP.
    pub gap_dip: f32,
}

/// Read one widget's panel geometry tokens out of its declaration.
fn panel_geometry(declaration: &Declaration, panel_id: &str) -> R<PanelGeometry> {
    Ok(PanelGeometry {
        row_height_dip: declaration.token(&format!("{panel_id}/row_height_dip"))? as f32,
        gap_dip: declaration.token(&format!("{panel_id}/gap_dip"))? as f32,
    })
}

/// Parse the JSON argument object a command carries.
fn parse_args(args: Option<&str>) -> R<Value> {
    let text = args.ok_or_else(|| "The command needs its arguments.".to_owned())?;
    serde_json::from_str(text)
        .map_err(|error| format!("The command arguments are not JSON: {error}"))
}

/// One text field of a command's arguments.
fn string_field(args: &Value, key: &str) -> R<String> {
    args.get(key)
        .and_then(|value| value.as_str())
        .map(str::to_owned)
        .ok_or_else(|| format!("The command arguments must carry {key} as text."))
}

/// One whole number field of a command's arguments.
fn u64_field(args: &Value, key: &str) -> R<u64> {
    args.get(key)
        .and_then(|value| value.as_u64())
        .ok_or_else(|| format!("The command arguments must carry {key} as a whole number."))
}

/// One whole number field of a command's arguments, bounded to a u32.
fn u32_field(args: &Value, key: &str) -> R<u32> {
    args.get(key)
        .and_then(|value| value.as_u64())
        .and_then(|value| u32::try_from(value).ok())
        .ok_or_else(|| format!("The command arguments must carry {key} as a whole number."))
}

/// One decimal number field of a command's arguments.
fn f64_field(args: &Value, key: &str) -> R<f64> {
    args.get(key)
        .and_then(|value| value.as_f64())
        .ok_or_else(|| format!("The command arguments must carry {key} as a number."))
}

/// Refuse a number that does not fit the field the engine reads it into.
fn fit(name: &str, value: u64, maximum: u64) -> R<u64> {
    if value > maximum {
        return Err(format!("The command arguments carry {name} out of range."));
    }
    Ok(value)
}

/// The disc label an optional disc number renders as.
fn disc_label(disc: Option<u64>) -> String {
    match disc {
        Some(disc) => disc.to_string(),
        None => "Any".to_owned(),
    }
}

// ---------------------------------------------------------------------------
// The series planner binding
// ---------------------------------------------------------------------------

/// One planned program as the widget shows it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SeriesPlanItemRow {
    /// The disc title number the program comes from.
    pub title: u64,
    /// The program name the engine planned, when one was suggested.
    pub name: String,
    /// The program runtime in whole minutes.
    pub minutes: u64,
    /// The number of chapters the program carries.
    pub chapters: u64,
    /// True when the program is part of the plan.
    pub enabled: bool,
    /// The chapter ranges the program covers, when the engine resolved them.
    pub ranges: String,
}

impl SeriesPlanItemRow {
    /// The plain lines the program row shows, in order.
    pub fn lines(&self) -> Vec<(String, String)> {
        vec![
            ("Title".to_owned(), self.title.to_string()),
            (
                "Name".to_owned(),
                if self.name.is_empty() {
                    "(no name recorded)".to_owned()
                } else {
                    self.name.clone()
                },
            ),
            ("Runtime".to_owned(), format!("{} min", self.minutes)),
            ("Chapters".to_owned(), self.chapters.to_string()),
            (
                "Selected".to_owned(),
                if self.enabled { "On".to_owned() } else { "Off".to_owned() },
            ),
            (
                "Chapter ranges".to_owned(),
                if self.ranges.is_empty() {
                    "None".to_owned()
                } else {
                    self.ranges.clone()
                },
            ),
        ]
    }
}

/// One planned series as the widget shows it, read from the engine's plan.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SeriesPlanView {
    /// True when the engine classified the titles as a television series.
    pub tv: bool,
    /// The series name the engine planned.
    pub show: String,
    /// The season the plan is labelled with.
    pub season: String,
    /// The first episode number the plan starts at.
    pub first: String,
    /// The disc number the plan is labelled with, when one was set.
    pub disc: Option<u64>,
    /// True when the plan was approved.
    pub approved: bool,
    /// True when the engine was confident about the plan.
    pub confident: bool,
    /// Every planned program, in title order.
    pub items: Vec<SeriesPlanItemRow>,
    /// The total runtime of the planned programs, in whole minutes.
    pub runtime_minutes: u64,
    /// The total chapter count of the planned programs.
    pub chapters: u64,
}

impl SeriesPlanView {
    /// The plain lines the plan summary shows, in the readout's field order.
    pub fn summary_lines(&self) -> Vec<(String, String)> {
        vec![
            ("Show".to_owned(), self.show.clone()),
            ("Season".to_owned(), self.season.clone()),
            ("Disc".to_owned(), disc_label(self.disc)),
            ("Programs".to_owned(), self.items.len().to_string()),
            ("Runtime".to_owned(), format!("{} min", self.runtime_minutes)),
            ("Chapters".to_owned(), self.chapters.to_string()),
        ]
    }

    /// The plain lines the report shows, one per fact, then the program list.
    pub fn report(&self) -> String {
        let mut out = vec![
            "Series plan".to_owned(),
            format!("Series: {}", self.show),
            format!("Season: {}", self.season),
            format!("Starting episode: {}", self.first),
            format!("Disc: {}", disc_label(self.disc)),
            format!("Programs: {}", self.items.len()),
            format!("Runtime: {} min", self.runtime_minutes),
            format!("Chapters: {}", self.chapters),
            format!(
                "Approval: {}",
                if self.approved { "Approved" } else { "Unapproved" }
            ),
            format!(
                "Confidence: {}",
                if self.confident { "Confirmed" } else { "Unconfirmed" }
            ),
            "Program list:".to_owned(),
        ];
        for item in &self.items {
            let name = if item.name.is_empty() {
                "(no name recorded)"
            } else {
                item.name.as_str()
            };
            out.push(format!(
                "  {} {} - {} min, {} chapters, {}",
                item.title,
                name,
                item.minutes,
                item.chapters,
                if item.enabled { "selected" } else { "excluded" }
            ));
        }
        out.join("\n")
    }
}

/// Read one planned program out of the engine's plan.
fn capture_item(item: &Value) -> R<SeriesPlanItemRow> {
    Ok(SeriesPlanItemRow {
        title: item
            .get("title")
            .and_then(Value::as_u64)
            .ok_or("A planned program carries no title number.")?,
        name: item
            .get("name")
            .and_then(Value::as_str)
            .ok_or("A planned program carries no name.")?
            .to_owned(),
        minutes: item
            .get("minutes")
            .and_then(Value::as_u64)
            .ok_or("A planned program carries no runtime.")?,
        chapters: item
            .get("chapters")
            .and_then(Value::as_u64)
            .ok_or("A planned program carries no chapter count.")?,
        enabled: item
            .get("enabled")
            .and_then(Value::as_bool)
            .ok_or("A planned program carries no selection state.")?,
        ranges: item
            .get("ranges")
            .and_then(Value::as_str)
            .ok_or("A planned program carries no chapter ranges.")?
            .to_owned(),
    })
}

/// Read the engine's plan out of its JSON, refusing a plan whose facts cannot
/// be sourced.
fn capture_series_plan(plan: &Value) -> R<SeriesPlanView> {
    let items = plan
        .get("items")
        .and_then(Value::as_array)
        .ok_or("The plan carries no program list.")?
        .iter()
        .map(capture_item)
        .collect::<R<Vec<_>>>()?;
    let runtime_minutes = items.iter().map(|item| item.minutes).sum();
    let chapters = items.iter().map(|item| item.chapters).sum();
    Ok(SeriesPlanView {
        tv: plan.get("tv").and_then(Value::as_bool).unwrap_or(false),
        show: plan
            .get("show")
            .and_then(Value::as_str)
            .ok_or("The plan carries no series name.")?
            .to_owned(),
        season: plan
            .get("season")
            .and_then(Value::as_str)
            .ok_or("The plan carries no season.")?
            .to_owned(),
        first: plan
            .get("first")
            .and_then(Value::as_str)
            .ok_or("The plan carries no first episode.")?
            .to_owned(),
        disc: plan.get("disc").and_then(Value::as_u64),
        approved: plan
            .get("approved")
            .and_then(Value::as_bool)
            .unwrap_or(false),
        confident: plan
            .get("confident")
            .and_then(Value::as_bool)
            .unwrap_or(false),
        items,
        runtime_minutes,
        chapters,
    })
}

/// The series planner widget bound to the series engine.
///
/// The surface keeps the plan the engine built and the report it rendered,
/// and every view model is derived from them, never from a number the widget
/// restates. A new plan makes any rendered report stale.
#[derive(Debug)]
pub struct SeriesPlannerSurface {
    declaration: &'static Declaration,
    plan: Option<Value>,
    report: Option<String>,
}

impl SeriesPlannerSurface {
    /// Bind the widget declaration to an empty plan.
    pub fn new() -> Self {
        Self {
            declaration: series_planner_declaration(),
            plan: None,
            report: None,
        }
    }

    /// The declaration the surface is bound to.
    pub fn declaration(&self) -> &'static Declaration {
        self.declaration
    }

    /// The planned series the surface keeps.
    pub fn plan_view(&self) -> R<SeriesPlanView> {
        match self.plan.as_ref() {
            Some(plan) => capture_series_plan(plan),
            None => Err("No series plan is built.".to_owned()),
        }
    }

    /// The plain lines the status surface shows.
    pub fn status_lines(&self) -> Vec<(String, String)> {
        match self.plan.as_ref() {
            None => vec![
                ("State".to_owned(), "No plan built".to_owned()),
                (
                    "Detail".to_owned(),
                    "No plan is built yet.".to_owned(),
                ),
            ],
            Some(plan) => match capture_series_plan(plan) {
                Ok(view) => vec![
                    ("State".to_owned(), "Planned".to_owned()),
                    (
                        "Detail".to_owned(),
                        format!(
                            "{} programs, {} min, {} chapters",
                            view.items.len(),
                            view.runtime_minutes,
                            view.chapters
                        ),
                    ),
                ],
                Err(error) => vec![
                    ("State".to_owned(), "Plan unreadable".to_owned()),
                    ("Detail".to_owned(), error),
                ],
            },
        }
    }

    /// The report the report command rendered, when one was rendered.
    pub fn report(&self) -> Option<&str> {
        self.report.as_deref()
    }

    /// Build one plan from a title list through the engine and keep it.
    ///
    /// The engine refuses a title list that forms no series, and the refusal
    /// is passed through untouched.
    pub fn build_plan(
        &mut self,
        label: &str,
        titles: &[Value],
        unknown: Option<u64>,
    ) -> R<SeriesPlanView> {
        if titles.is_empty() {
            return Err("The titles input carries no titles.".into());
        }
        let plan = series::plan(label, titles, unknown, false)
            .ok_or("These titles form no series plan.")?;
        self.plan = Some(plan);
        // A new plan makes any rendered report stale.
        self.report = None;
        capture_series_plan(self.plan.as_ref().expect("the plan was just built"))
    }

    /// Suggest names for the planned programs through the engine and keep
    /// the plan.
    pub fn suggest_names(&mut self) -> R<SeriesPlanView> {
        let plan = self
            .plan
            .as_mut()
            .ok_or("No series plan is built.".to_owned())?;
        series::suggest(plan)?;
        self.report = None;
        capture_series_plan(self.plan.as_ref().expect("the plan is present"))
    }

    /// Set the season, the starting episode and the disc of the plan,
    /// validated through the engine's own identity parser.
    pub fn set_identity(&mut self, season: &str, first: &str, disc: Option<u64>) -> R<()> {
        if self.plan.is_none() {
            return Err("No series plan is built.".to_owned());
        }
        let staged = json!({ "season": season, "first": first });
        series::parse(&staged, "season")?;
        series::parse(&staged, "first")?;
        if let Some(disc) = disc {
            if !(0..=99).contains(&disc) {
                return Err("Check disc number".into());
            }
        }
        let plan = self.plan.as_mut().expect("the plan was checked above");
        plan["season"] = json!(season.trim());
        plan["first"] = json!(first.trim());
        plan["disc"] = match disc {
            Some(disc) => json!(disc),
            None => Value::Null,
        };
        self.report = None;
        Ok(())
    }

    /// Render the plan report and keep it for the surface.
    pub fn render_report(&mut self) -> R<String> {
        let view = self.plan_view()?;
        let report = view.report();
        self.report = Some(report.clone());
        Ok(report)
    }

    /// The panel geometry the widget draws its rows with.
    pub fn geometry(&self) -> R<PanelGeometry> {
        panel_geometry(
            self.declaration,
            "widget.disc-library.series-planner.decoration.panel",
        )
    }

    /// Run one command the widget declares. `build_plan` takes the disc
    /// label, the title list and, optionally, the runtime of one unindexed
    /// title; `set_identity` takes the season, the starting episode and the
    /// disc; `suggest_names` and `report` take no arguments.
    pub fn run(&mut self, command: &str, args: Option<&str>) -> R<String> {
        match command {
            "build_plan" => {
                let args = parse_args(args)?;
                let label = string_field(&args, "label")?;
                let titles = args
                    .get("titles")
                    .and_then(Value::as_array)
                    .ok_or("The command arguments must carry titles as a list.")?
                    .clone();
                let unknown = match args.get("unknown") {
                    None | Some(Value::Null) => None,
                    Some(_) => Some(fit(
                        "unknown title runtime",
                        u64_field(&args, "unknown")?,
                        u32::MAX as u64,
                    )?),
                };
                let view = self.build_plan(&label, &titles, unknown)?;
                Ok(format!(
                    "The plan holds {} programs for season {} of {}.",
                    view.items.len(),
                    view.season,
                    view.show
                ))
            }
            "suggest_names" => {
                let view = self.suggest_names()?;
                Ok(format!(
                    "Suggested names for {} programs.",
                    view.items.len()
                ))
            }
            "set_identity" => {
                let args = parse_args(args)?;
                let season = string_field(&args, "season")?;
                let first = string_field(&args, "first")?;
                let disc = match args.get("disc") {
                    None | Some(Value::Null) => None,
                    Some(_) => Some(u64_field(&args, "disc")?),
                };
                self.set_identity(&season, &first, disc)?;
                Ok(match disc {
                    Some(disc) => format!(
                        "The identity is set: season {season}, starting episode {first}, disc {disc}."
                    ),
                    None => format!(
                        "The identity is set: season {season}, starting episode {first}."
                    ),
                })
            }
            "report" => self.render_report(),
            other => Err(format!("The widget declares no command {other:?}.")),
        }
    }
}

// ---------------------------------------------------------------------------
// The delivery profiles binding
// ---------------------------------------------------------------------------

/// One published delivery profile as the widget shows it, read from the
/// engine's plan for a reference source.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DeliveryProfileRow {
    /// The profile identifier the engine publishes.
    pub id: String,
    /// The profile's display name.
    pub label: String,
    /// The delivered picture width in pixels.
    pub width: u32,
    /// The delivered picture height in pixels.
    pub height: u32,
    /// The delivered video rate in kilobits per second.
    pub video_kbps: u32,
    /// The group of pictures interval in frames.
    pub gop_interval_frames: u32,
    /// The channel layout the profile delivers.
    pub audio_layout: String,
}

impl DeliveryProfileRow {
    /// The plain lines the catalog row shows, in order.
    pub fn lines(&self) -> Vec<(String, String)> {
        vec![
            ("Identifier".to_owned(), self.id.clone()),
            ("Profile".to_owned(), self.label.clone()),
            ("Width".to_owned(), format!("{} px", self.width)),
            ("Height".to_owned(), format!("{} px", self.height)),
            ("Video rate".to_owned(), format!("{} kbps", self.video_kbps)),
            (
                "GOP interval".to_owned(),
                format!("{} frames", self.gop_interval_frames),
            ),
            ("Audio layout".to_owned(), self.audio_layout.clone()),
        ]
    }
}

/// One delivery estimate as the widget shows it, read from the engine's
/// delivery plan and size estimate.
#[derive(Clone, Debug, PartialEq)]
pub struct DeliveryEstimateView {
    /// The profile's display name.
    pub profile: String,
    /// The delivered picture width in pixels.
    pub width: u32,
    /// The delivered picture height in pixels.
    pub height: u32,
    /// The delivered video rate in kilobits per second.
    pub video_kbps: u32,
    /// The channel layout the delivery carries.
    pub audio_layout: String,
    /// The rate of that layout in kilobits per second.
    pub audio_kbps: u32,
    /// The estimated delivery size in bytes.
    pub total_bytes: u64,
}

impl DeliveryEstimateView {
    /// The plain lines the estimate shows, in the readout's field order.
    pub fn lines(&self) -> Vec<(String, String)> {
        vec![
            ("Profile".to_owned(), self.profile.clone()),
            ("Width".to_owned(), format!("{} px", self.width)),
            ("Height".to_owned(), format!("{} px", self.height)),
            ("Video rate".to_owned(), format!("{} kbps", self.video_kbps)),
            (
                "Audio layout".to_owned(),
                format!("{} at {} kbps", self.audio_layout, self.audio_kbps),
            ),
            ("Total".to_owned(), format!("{} bytes", self.total_bytes)),
        ]
    }
}

/// One free-space check as the widget shows it, read from the engine's
/// verdict.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CapacityCheckView {
    /// The bytes the delivery needs.
    pub required_bytes: u64,
    /// The bytes the volume holds free.
    pub free_bytes: u64,
    /// The bytes the owner holds back.
    pub reserve_bytes: u64,
    /// True when the volume carries the delivery.
    pub fits: bool,
    /// The bytes the volume is short by.
    pub shortfall_bytes: u64,
}

impl CapacityCheckView {
    /// The plain lines the check shows, in the readout's field order.
    pub fn lines(&self) -> Vec<(String, String)> {
        vec![
            ("Required".to_owned(), format!("{} bytes", self.required_bytes)),
            ("Free".to_owned(), format!("{} bytes", self.free_bytes)),
            ("Reserve".to_owned(), format!("{} bytes", self.reserve_bytes)),
            (
                "Verdict".to_owned(),
                if self.fits { "Fits".to_owned() } else { "Short".to_owned() },
            ),
            (
                "Shortfall".to_owned(),
                if self.shortfall_bytes == 0 {
                    "None".to_owned()
                } else {
                    format!("{} bytes", self.shortfall_bytes)
                },
            ),
        ]
    }
}

impl CapacityCheckView {
    /// Read the engine's verdict.
    fn from_verdict(verdict: &SpaceVerdict) -> Self {
        Self {
            required_bytes: verdict.required_bytes,
            free_bytes: verdict.free_bytes,
            reserve_bytes: verdict.reserve_bytes,
            fits: verdict.fits,
            shortfall_bytes: verdict.shortfall_bytes,
        }
    }
}

/// One delivery the engine predicted, kept as the engine computed it.
#[derive(Clone, Debug)]
pub struct DeliveryRecord {
    /// The encoding settings the engine selected.
    pub plan: DeliveryPlan,
    /// The size estimate the engine computed from them.
    pub estimate: SizeEstimate,
}

impl DeliveryRecord {
    /// The estimate view model the widget shows.
    pub fn view(&self) -> DeliveryEstimateView {
        DeliveryEstimateView {
            profile: self.plan.profile.label().to_owned(),
            width: self.plan.width,
            height: self.plan.height,
            video_kbps: self.plan.video_kbps,
            audio_layout: self.plan.audio.name.to_owned(),
            audio_kbps: self.plan.audio.bitrate_kbps,
            total_bytes: self.estimate.total_bytes,
        }
    }
}

/// The reference source the delivery profile catalog is published against:
/// a wide-screen high-definition picture, so every profile's ceiling and
/// floor are visible in the catalog at once.
fn catalog_probe() -> Profile {
    Profile {
        width: 3_840,
        height: 2_160,
        video: "H.264".to_owned(),
        audio: "aac".to_owned(),
        audio_tracks: 1,
        subtitles: 0,
        duration: Some(3_600.0),
        colour: Colour::default(),
        format: "yuv420p".to_owned(),
        chroma_subsampling: Some("4:2:0".to_owned()),
        frame_rate: None,
        pixel_aspect: None,
        interlaced: false,
    }
}

/// The source picture one delivery is estimated from: the picture the
/// author typed, with the engine's own frame rate fallback.
fn estimate_probe(width: u32, height: u32, seconds: f64) -> Profile {
    Profile {
        width,
        height,
        video: "H.264".to_owned(),
        audio: "aac".to_owned(),
        audio_tracks: 1,
        subtitles: 0,
        duration: Some(seconds),
        colour: Colour::default(),
        format: "yuv420p".to_owned(),
        chroma_subsampling: Some("4:2:0".to_owned()),
        frame_rate: None,
        pixel_aspect: None,
        interlaced: false,
    }
}

/// Every published delivery profile, planned against the reference source.
///
/// The catalog never restates a number: every field is read from the
/// engine's own delivery plan for the reference source.
pub fn delivery_profile_rows() -> R<Vec<DeliveryProfileRow>> {
    let source = catalog_probe();
    PlaybackProfile::ALL
        .iter()
        .map(|profile| {
            let plan = profile.select(&source, 6)?;
            Ok(DeliveryProfileRow {
                id: profile.id().to_owned(),
                label: profile.label().to_owned(),
                width: plan.width,
                height: plan.height,
                video_kbps: plan.video_kbps,
                gop_interval_frames: plan.gop.interval_frames,
                audio_layout: plan.audio.name.to_owned(),
            })
        })
        .collect()
}

/// The delivery profiles widget bound to the delivery engine.
///
/// The surface keeps the delivery the engine predicted and the free-space
/// verdict it computed, and every view model is derived from them, never
/// from a number the widget restates. A new estimate makes any free-space
/// verdict stale.
#[derive(Debug)]
pub struct DeliveryProfilesSurface {
    declaration: &'static Declaration,
    record: Option<DeliveryRecord>,
    capacity: Option<SpaceVerdict>,
}

impl DeliveryProfilesSurface {
    /// Bind the widget declaration to an empty estimate history.
    pub fn new() -> Self {
        Self {
            declaration: delivery_profiles_declaration(),
            record: None,
            capacity: None,
        }
    }

    /// The declaration the surface is bound to.
    pub fn declaration(&self) -> &'static Declaration {
        self.declaration
    }

    /// Every published delivery profile, planned against the reference
    /// source.
    pub fn catalog(&self) -> R<Vec<DeliveryProfileRow>> {
        delivery_profile_rows()
    }

    /// The delivery estimate the surface keeps.
    pub fn estimate_view(&self) -> R<DeliveryEstimateView> {
        match self.record.as_ref() {
            Some(record) => Ok(record.view()),
            None => Err("No delivery is estimated.".to_owned()),
        }
    }

    /// The free-space verdict the surface keeps.
    pub fn capacity_view(&self) -> R<CapacityCheckView> {
        match self.capacity.as_ref() {
            Some(verdict) => Ok(CapacityCheckView::from_verdict(verdict)),
            None => Err("No free-space check is recorded.".to_owned()),
        }
    }

    /// The plain lines the status surface shows.
    pub fn status_lines(&self) -> Vec<(String, String)> {
        match (&self.record, &self.capacity) {
            (None, None) => vec![
                ("State".to_owned(), "No estimate".to_owned()),
                (
                    "Detail".to_owned(),
                    "No estimate has been computed; nothing is checked.".to_owned(),
                ),
            ],
            (Some(record), None) => vec![
                ("State".to_owned(), "Estimated".to_owned()),
                (
                    "Detail".to_owned(),
                    format!(
                        "{}: {} bytes for {}x{}.",
                        record.plan.profile.label(),
                        record.estimate.total_bytes,
                        record.plan.width,
                        record.plan.height
                    ),
                ),
            ],
            (Some(record), Some(verdict)) => vec![
                ("State".to_owned(), "Checked".to_owned()),
                ("Detail".to_owned(), if verdict.fits {
                    format!("{} fits on the volume.", record.plan.profile.label())
                } else {
                    format!(
                        "{} is short by {} bytes.",
                        record.plan.profile.label(),
                        verdict.shortfall_bytes
                    )
                }),
            ],
            (None, Some(verdict)) => vec![
                ("State".to_owned(), "Checked".to_owned()),
                ("Detail".to_owned(), if verdict.fits {
                    "The volume carries the delivery.".to_owned()
                } else {
                    format!("The volume is short by {} bytes.", verdict.shortfall_bytes)
                }),
            ],
        }
    }

    /// Estimate one delivery through the engine and keep it.
    ///
    /// The engine refuses picture sizes, aspects, frame rates and program
    /// lengths outside its contract, and the refusal is passed through
    /// untouched. A new estimate clears any earlier free-space verdict.
    pub fn estimate_delivery(
        &mut self,
        profile: &str,
        width: u32,
        height: u32,
        seconds: f64,
        channels: u32,
    ) -> R<DeliveryEstimateView> {
        let profile = PlaybackProfile::from_id(profile)
            .ok_or_else(|| format!("No delivery profile carries the identifier {profile}."))?;
        let source = estimate_probe(width, height, seconds);
        let plan = profile.select(&source, channels)?;
        let estimate = plan.estimate(seconds)?;
        self.record = Some(DeliveryRecord { plan, estimate });
        self.capacity = None;
        Ok(self
            .record
            .as_ref()
            .expect("the delivery was just recorded")
            .view())
    }

    /// Check one delivery size against a volume's free space through the
    /// engine and keep the verdict.
    pub fn check_space(&mut self, total: u64, free: u64, reserve: u64) -> R<CapacityCheckView> {
        let verdict = crate::delivery_profiles::space_check(total, free, reserve)?;
        self.capacity = Some(verdict);
        Ok(CapacityCheckView::from_verdict(
            self.capacity.as_ref().expect("the verdict was just recorded"),
        ))
    }

    /// The panel geometry the widget draws its rows with.
    pub fn geometry(&self) -> R<PanelGeometry> {
        panel_geometry(
            self.declaration,
            "widget.disc-library.delivery-profiles.decoration.panel",
        )
    }

    /// Run one command the widget declares. `estimate_delivery` takes the
    /// profile identifier, the source picture, the program length and the
    /// soundtrack channel count; `check_space` takes the delivery size, the
    /// free space and the reserve.
    pub fn run(&mut self, command: &str, args: Option<&str>) -> R<String> {
        match command {
            "estimate_delivery" => {
                let args = parse_args(args)?;
                let profile = string_field(&args, "profile")?;
                let width = u32_field(&args, "width")?;
                let height = u32_field(&args, "height")?;
                let seconds = f64_field(&args, "seconds")?;
                let channels = u32_field(&args, "channels")?;
                let view = self.estimate_delivery(&profile, width, height, seconds, channels)?;
                Ok(format!(
                    "Estimated {} for {seconds} seconds: {} bytes.",
                    view.profile, view.total_bytes
                ))
            }
            "check_space" => {
                let args = parse_args(args)?;
                let total = u64_field(&args, "total")?;
                let free = u64_field(&args, "free")?;
                let reserve = u64_field(&args, "reserve")?;
                let view = self.check_space(total, free, reserve)?;
                Ok(if view.fits {
                    "The volume carries the delivery.".to_owned()
                } else {
                    format!("The volume is short by {} bytes.", view.shortfall_bytes)
                })
            }
            other => Err(format!("The widget declares no command {other:?}.")),
        }
    }
}

// ---------------------------------------------------------------------------
// The tests
// ---------------------------------------------------------------------------
