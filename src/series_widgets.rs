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
    "design/widgets/widget.disc-library.series-planner.dzv3";

/// The delivery profiles declaration, relative to the design directory.
pub const DELIVERY_PROFILES_WIDGET_FILE: &str =
    "design/widgets/widget.disc-library.delivery-profiles.dzv3";

const SERIES_PLANNER_SOURCE: &str =
    include_str!("../design/widgets/widget.disc-library.series-planner.dzv3");
const DELIVERY_PROFILES_SOURCE: &str =
    include_str!("../design/widgets/widget.disc-library.delivery-profiles.dzv3");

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

    /// Populate this widget surface from a multi-disc library plan produced by
    /// `series_planner::plan`, so the status readout and all declared widget
    /// actions (`set_identity`, `suggest_names`, `report`) operate on the live
    /// plan instead of remaining in the empty state.
    pub fn load_library_plan(
        &mut self,
        plan: &crate::series_planner::Plan,
    ) -> R<SeriesPlanView> {
        let first_episode = plan.episodes.first();
        let season = first_episode.map_or(1, |ep| ep.season.max(0)).to_string();
        let first = first_episode.map_or(1, |ep| ep.episode.max(0)).to_string();
        let disc = plan
            .discs
            .first()
            .and_then(|d| d.disc)
            .and_then(|d| u64::try_from(d).ok());
        let label = plan
            .discs
            .first()
            .map(|d| d.label.as_str())
            .unwrap_or("");
        // Match `src/series.rs` (`entry`: `(ms + 30000) / 60000`) using u128 so
        // any u64 runtime rounds cleanly without overflow.
        let items: Vec<Value> = plan
            .episodes
            .iter()
            .map(|ep| {
                let minutes = ((u128::from(ep.duration_ms) + 30_000) / 60_000) as u64;
                let chapters = ep.start_ms.len() as u64;
                json!({
                    "title": u64::try_from(ep.title).unwrap_or(0),
                    "name": ep.file,
                    "minutes": minutes,
                    "chapters": chapters,
                    "enabled": true,
                    "ranges": "",
                })
            })
            .collect();
        self.plan = Some(json!({
            "tv": true,
            "show": plan.show,
            "label": label,
            "season": season,
            "first": first,
            "disc": disc,
            "approved": false,
            "confident": plan.validation.ok,
            "items": items,
        }));
        self.report = None;
        capture_series_plan(self.plan.as_ref().expect("the library plan was just loaded"))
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::design_widgets;
    use crate::scaling_widgets::{load_widget, scan_user_text, validate_widget};
    use serde_json::json;

    /// One disc title of a synthetic series: a playable episode with its
    /// own sector range, shaped the way the title inventory shapes one.
    fn title(i: u64, start: u64, ms: u64) -> Value {
        json!({"title":i,"first_sector":start,"set":1,"expected_ms":ms,"sectors":ms,"chapter_count":3,
            "start_ms":[0,ms/3,ms*2/3],"chapter_sectors":[0,ms/3,ms*2/3],"pal":false,"wide":true,
            "tracks":[{"stream":0,"role":3,"lang":25966},{"stream":2,"role":1,"lang":25966}]})
    }

    /// Three episode-length titles of one series, each on its own sector
    /// range, at a shared runtime.
    fn series_titles() -> Vec<Value> {
        let ms = 1_400_000u64;
        (1..=3u64).map(|i| title(i, (i - 1) * ms, ms)).collect()
    }

    /// Two short titles that form no series.
    fn loose_titles() -> Vec<Value> {
        let ms = 600_000u64;
        (1..=2u64).map(|i| title(i, (i - 1) * ms, ms)).collect()
    }

    #[test]
    fn the_series_planner_declaration_conforms_to_the_widget_catalog() {
        let declaration = series_planner_declaration();
        assert_eq!(declaration.id, SERIES_PLANNER_ID);
        assert_eq!(declaration.surface_class, "widget");
        assert_eq!(declaration.catalog, WIDGET_CATALOG);
        assert_eq!(declaration.schema_version, 2);
        let slots: Vec<&str> = declaration.slots.iter().map(|slot| slot.id.as_str()).collect();
        assert_eq!(slots, ["content", "decoration", "status", "actions", "future_extensions"]);
        let root = declaration.root();
        assert_eq!(root.id, SERIES_PLANNER_ID);
        assert_eq!(root.widget_class, "widget");
        assert_eq!(root.slot, "root");
        assert_eq!(declaration.slot_children("decoration").len(), 1);
        assert_eq!(declaration.slot_children("content").len(), 1);
        assert_eq!(declaration.slot_children("status").len(), 1);
        assert_eq!(declaration.slot_children("actions").len(), 4);
        assert_eq!(declaration.slot_children("future_extensions").len(), 0);
    }

    #[test]
    fn the_delivery_profiles_declaration_conforms_to_the_widget_catalog() {
        let declaration = delivery_profiles_declaration();
        assert_eq!(declaration.id, DELIVERY_PROFILES_ID);
        assert_eq!(declaration.surface_class, "widget");
        assert_eq!(declaration.catalog, WIDGET_CATALOG);
        assert_eq!(declaration.schema_version, 2);
        let root = declaration.root();
        assert_eq!(root.id, DELIVERY_PROFILES_ID);
        assert_eq!(root.widget_class, "widget");
        assert_eq!(root.slot, "root");
        assert_eq!(declaration.slot_children("decoration").len(), 1);
        assert_eq!(declaration.slot_children("content").len(), 1);
        assert_eq!(declaration.slot_children("status").len(), 1);
        assert_eq!(declaration.slot_children("actions").len(), 2);
        assert_eq!(declaration.slot_children("future_extensions").len(), 0);
    }

    #[test]
    fn both_declarations_pass_the_strict_widget_contract() {
        let series_commands: Vec<&str> =
            SERIES_PLANNER_COMMANDS.iter().map(|(_, command)| *command).collect();
        let document: Value =
            serde_json::from_str(SERIES_PLANNER_SOURCE).expect("the declaration is JSON");
        validate_widget(
            &document,
            SERIES_PLANNER_ID,
            &series_commands,
            SERIES_PLANNER_DATA_CONTRACT,
        )
        .unwrap_or_else(|error| panic!("the series planner declaration: {error}"));

        let delivery_commands: Vec<&str> =
            DELIVERY_PROFILES_COMMANDS.iter().map(|(_, command)| *command).collect();
        let document: Value =
            serde_json::from_str(DELIVERY_PROFILES_SOURCE).expect("the declaration is JSON");
        validate_widget(
            &document,
            DELIVERY_PROFILES_ID,
            &delivery_commands,
            DELIVERY_PROFILES_DATA_CONTRACT,
        )
        .unwrap_or_else(|error| panic!("the delivery profiles declaration: {error}"));
    }

    #[test]
    fn the_compiled_declarations_match_the_files_on_disk() {
        let compiled: Value =
            serde_json::from_str(SERIES_PLANNER_SOURCE).expect("the declaration is JSON");
        let on_disk =
            load_widget(SERIES_PLANNER_WIDGET_FILE).expect("the declaration reads from disk");
        assert_eq!(compiled, on_disk);

        let compiled: Value =
            serde_json::from_str(DELIVERY_PROFILES_SOURCE).expect("the declaration is JSON");
        let on_disk =
            load_widget(DELIVERY_PROFILES_WIDGET_FILE).expect("the declaration reads from disk");
        assert_eq!(compiled, on_disk);
    }

    #[test]
    fn the_declaration_labels_are_neutral_and_carry_no_version() {
        for (source, id, declaration) in [
            (SERIES_PLANNER_SOURCE, SERIES_PLANNER_ID, series_planner_declaration()),
            (
                DELIVERY_PROFILES_SOURCE,
                DELIVERY_PROFILES_ID,
                delivery_profiles_declaration(),
            ),
        ] {
            let document: Value = serde_json::from_str(source).expect("the declaration is JSON");
            scan_user_text(&document).unwrap_or_else(|error| panic!("{id}: {error}"));
            assert!(!declaration.labels().is_empty(), "{id} carries no labels");
            for label in declaration.labels() {
                assert_eq!(
                    design_widgets::forbidden_label(label),
                    None,
                    "{id} label {label:?} is not neutral"
                );
                assert_eq!(
                    design_widgets::version_number(label),
                    None,
                    "{id} label {label:?} carries a version"
                );
            }
        }
    }

    #[test]
    fn the_content_digest_binds_the_document() {
        let mut document: Value =
            serde_json::from_str(SERIES_PLANNER_SOURCE).expect("the declaration is JSON");
        document["title"] = json!("Series Planner Renamed");
        let tampered = serde_json::to_string(&document).expect("the document re-serializes");
        let error = design_widgets::parse(&tampered, &WIDGET, WIDGET_CATALOG, "widget")
            .expect_err("a tampered declaration must be refused");
        assert!(error.contains("digest"), "the refusal must name the digest: {error}");

        let mut document: Value =
            serde_json::from_str(DELIVERY_PROFILES_SOURCE).expect("the declaration is JSON");
        document["title"] = json!("Delivery Profiles Renamed");
        let tampered = serde_json::to_string(&document).expect("the document re-serializes");
        let error = design_widgets::parse(&tampered, &WIDGET, WIDGET_CATALOG, "widget")
            .expect_err("a tampered declaration must be refused");
        assert!(error.contains("digest"), "the refusal must name the digest: {error}");
    }

    #[test]
    fn a_broken_declaration_is_refused() {
        let mut document: Value =
            serde_json::from_str(SERIES_PLANNER_SOURCE).expect("the declaration is JSON");
        document["object_tree"]["children"][0]["stable_id"] = json!("not-an-identifier");
        let broken = serde_json::to_string(&document).expect("the document re-serializes");
        let error = design_widgets::parse(&broken, &WIDGET, WIDGET_CATALOG, "widget")
            .expect_err("a broken declaration must be refused");
        assert!(
            error.contains("identifier"),
            "the refusal must name the stable identifier: {error}"
        );

        let mut document: Value =
            serde_json::from_str(DELIVERY_PROFILES_SOURCE).expect("the declaration is JSON");
        document["object_tree"]["children"][0]["stable_id"] = json!("not-an-identifier");
        let broken = serde_json::to_string(&document).expect("the document re-serializes");
        let error = design_widgets::parse(&broken, &WIDGET, WIDGET_CATALOG, "widget")
            .expect_err("a broken declaration must be refused");
        assert!(
            error.contains("identifier"),
            "the refusal must name the stable identifier: {error}"
        );
    }

    #[test]
    fn the_series_planner_commands_are_wired_both_ways() {
        let _lock = crate::overrides::test_env_lock();
        let _data = crate::overrides::TestDataDir::new("series-widgets-wired");
        let declaration = series_planner_declaration();
        let declared = declared_commands(declaration);
        let expected: Vec<(String, String)> = SERIES_PLANNER_COMMANDS
            .iter()
            .map(|&(node, command)| (node.to_owned(), command.to_owned()))
            .collect();
        assert_eq!(declared, expected);

        // Every declared command runs through the surface.
        let mut surface = SeriesPlannerSurface::new();
        let args = json!({"label": "My Show Season 1", "titles": series_titles(), "unknown": 0});
        let message = surface
            .run("build_plan", Some(&args.to_string()))
            .expect("build_plan runs");
        assert!(message.starts_with("The plan holds 3 programs"), "{message}");
        // The scratch data directory carries no provider registry, so the
        // suggestion refusal names the missing provider. Either way the
        // command is wired.
        let error = surface
            .run("suggest_names", None)
            .expect_err("the scratch data directory carries no provider");
        assert!(
            error.contains("AI is switched off"),
            "the refusal must name the missing provider: {error}"
        );
        let message = surface
            .run(
                "set_identity",
                Some(&json!({"season": "2", "first": "4"}).to_string()),
            )
            .expect("set_identity runs");
        assert!(
            message.starts_with("The identity is set: season 2, starting episode 4."),
            "{message}"
        );
        let report = surface.run("report", None).expect("report runs");
        assert!(report.contains("Series plan"), "{report}");
        assert!(report.contains("Season: 2"), "{report}");
    }

    #[test]
    fn the_delivery_profiles_commands_are_wired_both_ways() {
        let declaration = delivery_profiles_declaration();
        let declared = declared_commands(declaration);
        let expected: Vec<(String, String)> = DELIVERY_PROFILES_COMMANDS
            .iter()
            .map(|&(node, command)| (node.to_owned(), command.to_owned()))
            .collect();
        assert_eq!(declared, expected);

        // Every declared command runs through the surface.
        let mut surface = DeliveryProfilesSurface::new();
        let args = json!({
            "profile": "home-theater-4k-hdr",
            "width": 3840,
            "height": 2160,
            "seconds": 3600.0,
            "channels": 6
        });
        let message = surface
            .run("estimate_delivery", Some(&args.to_string()))
            .expect("estimate_delivery runs");
        assert!(message.starts_with("Estimated Home Theater 4K HDR"), "{message}");
        let total = surface
            .estimate_view()
            .expect("the estimate reads")
            .total_bytes;
        let message = surface
            .run(
                "check_space",
                Some(&json!({"total": total, "free": total * 2, "reserve": 0}).to_string()),
            )
            .expect("check_space runs");
        assert_eq!(message, "The volume carries the delivery.");
    }

    #[test]
    fn the_series_planner_reports_its_empty_state() {
        let mut surface = SeriesPlannerSurface::new();
        let error = surface.plan_view().expect_err("no plan is built");
        assert_eq!(error, "No series plan is built.");
        let lines = surface.status_lines();
        assert_eq!(lines[0], ("State".to_owned(), "No plan built".to_owned()));
        assert_eq!(
            lines[1],
            ("Detail".to_owned(), "No plan is built yet.".to_owned())
        );
        let error = surface
            .render_report()
            .expect_err("an empty plan renders no report");
        assert_eq!(error, "No series plan is built.");
        let geometry = surface.geometry().expect("the geometry reads");
        assert_eq!(geometry.row_height_dip, 34.0);
        assert_eq!(geometry.gap_dip, 8.0);
    }

    #[test]
    fn the_series_plan_is_built_from_the_titles() {
        let mut surface = SeriesPlannerSurface::new();
        let view = surface
            .build_plan("My Show Season 1", &series_titles(), Some(0))
            .expect("the plan is built");
        assert!(view.tv);
        assert_eq!(view.show, "My Show");
        assert_eq!(view.season, "1");
        assert_eq!(view.first, "1");
        assert_eq!(view.disc, None);
        assert!(!view.approved);
        assert!(view.confident);
        assert_eq!(view.items.len(), 3);
        assert!(view.items.iter().all(|item| item.enabled));
        assert!(view.items.iter().all(|item| item.minutes == 23));
        assert!(view.items.iter().all(|item| item.chapters == 3));
        assert_eq!(view.runtime_minutes, 69);
        assert_eq!(view.chapters, 9);

        // The summary and the report are derived from the engine's plan.
        let summary = view.summary_lines();
        assert_eq!(summary[0], ("Show".to_owned(), "My Show".to_owned()));
        assert_eq!(summary[3], ("Programs".to_owned(), "3".to_owned()));
        let report = view.report();
        assert!(report.contains("Series: My Show"), "{report}");
        assert!(report.contains("Programs: 3"), "{report}");

        // The status surface follows the plan.
        let lines = surface.status_lines();
        assert_eq!(lines[0], ("State".to_owned(), "Planned".to_owned()));
        assert!(
            lines[1].1.contains("3 programs, 69 min, 9 chapters"),
            "{}",
            lines[1].1
        );
    }

    #[test]
    fn a_new_plan_replaces_the_old_one() {
        let mut surface = SeriesPlannerSurface::new();
        surface
            .build_plan("My Show Season 1", &series_titles(), Some(0))
            .expect("the first plan is built");
        surface
            .build_plan("Other Show Season 2", &series_titles(), Some(0))
            .expect("the second plan is built");
        let view = surface.plan_view().expect("the plan reads");
        assert_eq!(view.show, "Other Show");
        assert_eq!(view.season, "2");
        // The new plan made any rendered report stale.
        surface.render_report().expect("the report renders");
        surface
            .build_plan("Third Show Season 3", &series_titles(), Some(0))
            .expect("the third plan is built");
        assert_eq!(surface.report(), None);
    }

    #[test]
    fn suggested_names_need_a_plan_and_a_provider() {
        let _lock = crate::overrides::test_env_lock();
        let _data = crate::overrides::TestDataDir::new("series-widgets-suggest");
        let mut surface = SeriesPlannerSurface::new();
        let error = surface
            .suggest_names()
            .expect_err("suggestions need a plan");
        assert_eq!(error, "No series plan is built.");
        surface
            .build_plan("My Show Season 1", &series_titles(), Some(0))
            .expect("the plan is built");
        // The scratch data directory carries no provider registry, so the
        // engine's refusal names the missing provider.
        let error = surface
            .suggest_names()
            .expect_err("suggestions need a configured provider");
        assert!(
            error.contains("AI is switched off"),
            "the refusal must name the missing provider: {error}"
        );
    }

    #[test]
    fn identity_is_set_through_the_surface() {
        let mut surface = SeriesPlannerSurface::new();
        surface
            .build_plan("My Show Season 1", &series_titles(), Some(0))
            .expect("the plan is built");
        surface
            .set_identity("2", "4", Some(1))
            .expect("the identity is set");
        let view = surface.plan_view().expect("the plan reads");
        assert_eq!(view.season, "2");
        assert_eq!(view.first, "4");
        assert_eq!(view.disc, Some(1));
        // A disc of None clears the disc label again.
        surface.set_identity("3", "5", None).expect("the identity is set");
        let view = surface.plan_view().expect("the plan reads");
        assert_eq!(view.season, "3");
        assert_eq!(view.disc, None);
    }

    #[test]
    fn an_invalid_identity_is_refused() {
        let mut surface = SeriesPlannerSurface::new();
        let error = surface
            .set_identity("1", "1", None)
            .expect_err("the identity needs a plan");
        assert_eq!(error, "No series plan is built.");
        surface
            .build_plan("My Show Season 1", &series_titles(), Some(0))
            .expect("the plan is built");
        let error = surface
            .set_identity("100", "1", None)
            .expect_err("the season is out of range");
        assert!(error.contains("season"), "the refusal must name the season: {error}");
        let error = surface
            .set_identity("1", "abc", None)
            .expect_err("the first episode is not a number");
        assert!(
            error.contains("first"),
            "the refusal must name the first episode: {error}"
        );
        let error = surface
            .set_identity("1", "1", Some(100))
            .expect_err("the disc is out of range");
        assert!(error.contains("disc"), "the refusal must name the disc: {error}");
        // A refused identity leaves the plan untouched.
        let view = surface.plan_view().expect("the plan reads");
        assert_eq!(view.season, "1");
        assert_eq!(view.first, "1");
    }

    #[test]
    fn the_report_renders_the_planned_programs() {
        let mut surface = SeriesPlannerSurface::new();
        surface
            .build_plan("My Show Season 1", &series_titles(), Some(0))
            .expect("the plan is built");
        let report = surface.render_report().expect("the report renders");
        assert!(report.starts_with("Series plan"), "{report}");
        assert!(report.contains("Series: My Show"), "{report}");
        assert!(report.contains("Programs: 3"), "{report}");
        assert!(report.contains("selected"), "{report}");
        assert_eq!(surface.report(), Some(report.as_str()));
    }

    #[test]
    fn titles_that_form_no_series_are_refused() {
        let mut surface = SeriesPlannerSurface::new();
        let error = surface
            .build_plan("Mystery Volume", &loose_titles(), None)
            .expect_err("loose titles form no series");
        assert!(
            error.contains("no series plan"),
            "the refusal must name the plan: {error}"
        );
        // An empty title list is refused too, through the same message.
        let error = surface
            .build_plan("Mystery Volume", &[], None)
            .expect_err("no titles form no series");
        assert_eq!(error, "The titles input carries no titles.");
        // The refusal reaches the surface unchanged.
        let args = json!({"label": "Mystery Volume", "titles": loose_titles()});
        let error = surface
            .run("build_plan", Some(&args.to_string()))
            .expect_err("the engine refuses loose titles");
        assert!(
            error.contains("no series plan"),
            "the refusal must name the plan: {error}"
        );
    }

    #[test]
    fn the_series_planner_refuses_unknown_commands_and_bad_inputs() {
        let mut surface = SeriesPlannerSurface::new();
        let error = surface
            .run("no_such_command", None)
            .expect_err("the command is not declared");
        assert!(
            error.contains("declares no command"),
            "the refusal must name the command: {error}"
        );
        let error = surface
            .run("build_plan", None)
            .expect_err("the arguments are needed");
        assert!(
            error.contains("needs its arguments"),
            "the refusal must name the arguments: {error}"
        );
        let error = surface
            .run("build_plan", Some(&json!({"titles": series_titles()}).to_string()))
            .expect_err("the label is required");
        assert!(
            error.contains("label"),
            "the refusal must name the label: {error}"
        );
        let error = surface
            .run(
                "build_plan",
                Some(&json!({"label": "My Show Season 1", "titles": "one"}).to_string()),
            )
            .expect_err("the titles must be a list");
        assert!(
            error.contains("titles"),
            "the refusal must name the titles: {error}"
        );
        let error = surface
            .run(
                "build_plan",
                Some(
                    &json!({"label": "My Show Season 1", "titles": series_titles(), "unknown": "fast"})
                        .to_string(),
                ),
            )
            .expect_err("the unknown runtime must be a number");
        assert!(
            error.contains("unknown"),
            "the refusal must name the unknown runtime: {error}"
        );
        let error = surface
            .run(
                "build_plan",
                Some(
                    &json!({"label": "My Show Season 1", "titles": series_titles(), "unknown": u32::MAX as u64 + 1})
                        .to_string(),
                ),
            )
            .expect_err("the unknown runtime is out of range");
        assert!(
            error.contains("out of range"),
            "the refusal must name the range: {error}"
        );
    }

    #[test]
    fn the_delivery_catalog_lists_every_profile() {
        let surface = DeliveryProfilesSurface::new();
        let rows = surface.catalog().expect("the catalog reads");
        assert_eq!(rows.len(), PlaybackProfile::ALL.len());
        let ids: Vec<&str> = rows.iter().map(|row| row.id.as_str()).collect();
        assert_eq!(
            ids,
            [
                "archival-master",
                "home-theater-4k-hdr",
                "living-room-1080p",
                "portable",
                "8k-ready"
            ]
        );
        let labels: Vec<&str> = rows
            .iter()
            .map(|row| row.label.as_str())
            .collect::<Vec<_>>()
            .iter()
            .map(|label| *label)
            .collect();
        let published: Vec<&str> = PlaybackProfile::ALL.iter().map(|p| p.label()).collect();
        assert_eq!(labels, published);
        // The reference source is a wide-screen high-definition picture, so
        // every profile's ceiling is visible: the two archives keep it, the
        // full-high-definition profile caps at it, the portable profile drops
        // to its handheld size and the wide-screen profile scales up.
        let heights: Vec<u32> = rows.iter().map(|row| row.height).collect();
        assert_eq!(heights, [2160, 2160, 1080, 720, 4320]);
        assert!(rows.iter().all(|row| row.video_kbps > 0));
        assert!(rows.iter().all(|row| row.gop_interval_frames > 0));
        // A six-channel source is delivered surround by every profile but
        // the portable one, which is always stereo.
        let layouts: Vec<&str> = rows.iter().map(|row| row.audio_layout.as_str()).collect();
        assert_eq!(
            layouts,
            ["surround-5-1", "surround-5-1", "surround-5-1", "stereo", "surround-5-1"]
        );
        // Every row renders plain lines.
        assert!(rows[0].lines().len() == 7);
    }

    #[test]
    fn the_delivery_estimate_is_predicted_for_a_source() {
        let mut surface = DeliveryProfilesSurface::new();
        let error = surface
            .estimate_view()
            .expect_err("no estimate is kept");
        assert_eq!(error, "No delivery is estimated.");
        let view = surface
            .estimate_delivery("home-theater-4k-hdr", 3840, 2160, 3600.0, 6)
            .expect("the estimate is predicted");
        assert_eq!(view.profile, "Home Theater 4K HDR");
        assert_eq!(view.width, 3840);
        assert_eq!(view.height, 2160);
        assert_eq!(view.audio_layout, "surround-5-1");
        assert!(view.video_kbps > 0);
        assert!(view.total_bytes > 0);
        let lines = view.lines();
        assert_eq!(lines[0], ("Profile".to_owned(), "Home Theater 4K HDR".to_owned()));
        assert!(lines[5].1.contains("bytes"), "{}", lines[5].1);

        // The status surface follows the estimate.
        let status = surface.status_lines();
        assert_eq!(status[0], ("State".to_owned(), "Estimated".to_owned()));
        assert!(status[1].1.contains("Home Theater 4K HDR"), "{}", status[1].1);
    }

    #[test]
    fn a_new_estimate_replaces_the_old_one() {
        let mut surface = DeliveryProfilesSurface::new();
        surface
            .estimate_delivery("home-theater-4k-hdr", 3840, 2160, 3600.0, 6)
            .expect("the first estimate is predicted");
        let total = surface.estimate_view().expect("the estimate reads").total_bytes;
        surface
            .check_space(total, total * 2, 0)
            .expect("the free-space check runs");
        assert!(surface.capacity_view().expect("the verdict reads").fits);
        // A new estimate makes the earlier verdict stale.
        surface
            .estimate_delivery("portable", 1280, 720, 1800.0, 2)
            .expect("the second estimate is predicted");
        let view = surface.estimate_view().expect("the estimate reads");
        assert_eq!(view.profile, "Portable");
        assert!(surface.capacity_view().is_err());
        let status = surface.status_lines();
        assert_eq!(status[0], ("State".to_owned(), "Estimated".to_owned()));
    }

    #[test]
    fn the_free_space_check_runs_against_a_volume() {
        let mut surface = DeliveryProfilesSurface::new();
        surface
            .estimate_delivery("home-theater-4k-hdr", 3840, 2160, 3600.0, 6)
            .expect("the estimate is predicted");
        let total = surface.estimate_view().expect("the estimate reads").total_bytes;

        let view = surface
            .check_space(total, total + 1_000_000, 500_000)
            .expect("the check runs");
        // The engine holds the reserve back from the free space and counts
        // it against the delivery: the requirement carries the reserve.
        assert_eq!(view.required_bytes, total + 500_000);
        assert_eq!(view.free_bytes, total + 1_000_000);
        assert_eq!(view.reserve_bytes, 500_000);
        assert!(view.fits);
        assert_eq!(view.shortfall_bytes, 0);

        let short = surface
            .check_space(total, total / 2, 0)
            .expect("the check runs");
        assert!(!short.fits);
        assert_eq!(short.shortfall_bytes, total - total / 2);

        let status = surface.status_lines();
        assert_eq!(status[0], ("State".to_owned(), "Checked".to_owned()));
        assert!(status[1].1.contains("short by"), "{}", status[1].1);

        // The verdict renders plain lines.
        let lines = short.lines();
        assert_eq!(lines[3], ("Verdict".to_owned(), "Short".to_owned()));
    }

    #[test]
    fn an_unknown_profile_is_refused() {
        let mut surface = DeliveryProfilesSurface::new();
        let error = surface
            .estimate_delivery("no-such-profile", 3840, 2160, 3600.0, 6)
            .expect_err("the profile is unknown");
        assert!(
            error.contains("no-such-profile"),
            "the refusal must name the identifier: {error}"
        );
        let args = json!({"profile": "no-such-profile", "width": 3840, "height": 2160,
            "seconds": 3600.0, "channels": 6});
        let error = surface
            .run("estimate_delivery", Some(&args.to_string()))
            .expect_err("the engine refuses the unknown profile");
        assert!(
            error.contains("no-such-profile"),
            "the refusal must name the identifier: {error}"
        );
    }

    #[test]
    fn estimate_lengths_and_picture_sizes_are_refused() {
        let mut surface = DeliveryProfilesSurface::new();
        // A program of no length is refused by the engine's own contract.
        let error = surface
            .estimate_delivery("home-theater-4k-hdr", 3840, 2160, 0.0, 6)
            .expect_err("a zero-length program is refused");
        assert!(
            error.contains("program length"),
            "the refusal must name the length: {error}"
        );
        // A picture smaller than the contract's floor is refused too.
        let error = surface
            .estimate_delivery("home-theater-4k-hdr", 8, 2160, 3600.0, 6)
            .expect_err("a picture below the floor is refused");
        assert!(
            error.contains("picture size"),
            "the refusal must name the picture: {error}"
        );
        // Neither refusal left an estimate behind.
        assert!(surface.estimate_view().is_err());
    }

    #[test]
    fn the_delivery_profiles_refuse_unknown_commands_and_bad_inputs() {
        let mut surface = DeliveryProfilesSurface::new();
        let error = surface
            .run("no_such_command", None)
            .expect_err("the command is not declared");
        assert!(
            error.contains("declares no command"),
            "the refusal must name the command: {error}"
        );
        let error = surface
            .run("estimate_delivery", None)
            .expect_err("the arguments are needed");
        assert!(
            error.contains("needs its arguments"),
            "the refusal must name the arguments: {error}"
        );
        let error = surface
            .run(
                "estimate_delivery",
                Some(&json!({"width": 3840, "height": 2160, "seconds": 3600.0, "channels": 6})
                    .to_string()),
            )
            .expect_err("the profile is required");
        assert!(
            error.contains("profile"),
            "the refusal must name the profile: {error}"
        );
        let error = surface
            .run(
                "estimate_delivery",
                Some(&json!({"profile": "portable", "width": 1280, "height": "seven",
                    "seconds": 3600.0, "channels": 2})
                    .to_string()),
            )
            .expect_err("the height must be a number");
        assert!(
            error.contains("height"),
            "the refusal must name the height: {error}"
        );
        let error = surface
            .run("check_space", Some(&json!({"free": 1000, "reserve": 0}).to_string()))
            .expect_err("the total is required");
        assert!(
            error.contains("total"),
            "the refusal must name the total: {error}"
        );
    }

    #[test]
    fn the_delivery_profiles_geometry_tokens_are_declared() {
        let surface = DeliveryProfilesSurface::new();
        let geometry = surface.geometry().expect("the geometry reads");
        assert_eq!(geometry.row_height_dip, 34.0);
        assert_eq!(geometry.gap_dip, 8.0);
        let error = surface.capacity_view().expect_err("no check is recorded");
        assert_eq!(error, "No free-space check is recorded.");
        let lines = surface.status_lines();
        assert_eq!(lines[0], ("State".to_owned(), "No estimate".to_owned()));
    }

    #[test]
    fn loading_a_library_plan_populates_status_identity_and_report() {
        let request = crate::series_planner::PlannerRequest {
            show: "Library Show".to_owned(),
            year: Some(2023),
            season: Some(1),
            destination: "/media/tv".to_owned(),
            extension: "mp4".to_owned(),
            episode_titles: std::collections::BTreeMap::new(),
            discs: vec![crate::series_planner::DiscSource {
                label: "LIBRARY SHOW S01 D1".to_owned(),
                disc: Some(1),
                first: Some(1),
                titles: vec![
                    json!({"title": 1, "expected_ms": 2_700_000, "start_ms": [0, 60_000]}),
                    json!({"title": 2, "expected_ms": 2_640_000, "start_ms": [0, 55_000]}),
                ],
            }],
        };
        let planned = crate::series_planner::plan(&request).expect("library plan builds");
        let mut surface = SeriesPlannerSurface::new();
        let view = surface
            .load_library_plan(&planned)
            .expect("library plan populates widget surface");
        assert_eq!(view.show, "Library Show");
        assert_eq!(view.season, "1");
        assert_eq!(view.items.len(), 2);
        let status = surface.status_lines();
        assert_eq!(status[0], ("State".to_owned(), "Planned".to_owned()));
        assert!(status[1].1.contains("2 programs"), "{}", status[1].1);

        let report = surface.run("report", None).expect("report renders");
        assert!(report.contains("Series: Library Show"), "{report}");
        assert!(surface.report().is_some());

        surface
            .run("set_identity", Some(r#"{"season":"2","first":"1","disc":1}"#))
            .expect("set_identity updates loaded plan");
        assert_eq!(surface.plan_view().unwrap().season, "2");
        assert!(surface.report().is_none(), "updating identity clears stale report");
    }
}