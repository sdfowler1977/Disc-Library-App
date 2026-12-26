//! Lane 35: the drive health and network delivery widget bindings.
//!
//! The two widget declarations under `design/widgets/` are compiled into the
//! program with `include_str!` and read through the Dazzle declaration parser
//! this program already carries, so a change to a declaration is a change to
//! the program, and a declaration the program cannot read fails the tests
//! instead of the running surface.
//!
//! Each declaration is bound to the engine it names. The drive health widget
//! is bound to the disc drive health measurement: its recorded reads, retry
//! statistics, rate profile, region heatmap, splice gap audit and care
//! advice. The network delivery widget is bound to the network delivery
//! engine: its destination classification, its delivery receipts and its
//! recovery report. The bindings expose the engine's own state through the
//! view models the widgets draw and never repeat a number the declaration
//! declares.
//!
//! Every command a widget declares is wired to a handler here and back: the
//! tests collect the commands the declarations carry, run each one through
//! the surface, and check the surface's commands against the declarations, so
//! a control without a handler or a handler without a control fails the
//! tests.

use std::path::{Path, PathBuf};
use std::sync::OnceLock;

use serde_json::Value;

use crate::design_widgets::{Declaration, WIDGET, WIDGET_CATALOG};
use crate::disc::R;
use crate::drive_health::{
    BinSeverity, CareAdvice, CareArea, DiscCondition, DriveHealth, GapSeverity, RateSample,
    ReadObservation, ReadOutcome,
};
use crate::network_delivery::{Delivery, DeliveryOptions, DeliveryReceipt, RecoveryOutcome};

// ---------------------------------------------------------------------------
// The declarations
// ---------------------------------------------------------------------------

/// The path of the drive health widget declaration.
pub const DRIVE_HEALTH_WIDGET_FILE: &str =
    "design/widgets/widget.disc-library.drive-health.dzv3";

/// The path of the network delivery widget declaration.
pub const NETWORK_DELIVERY_WIDGET_FILE: &str =
    "design/widgets/widget.disc-library.network-delivery.dzv3";

/// The drive health widget declaration, compiled into the program.
pub const DRIVE_HEALTH_SOURCE: &str =
    include_str!("../design/widgets/widget.disc-library.drive-health.dzv3");

/// The network delivery widget declaration, compiled into the program.
pub const NETWORK_DELIVERY_SOURCE: &str =
    include_str!("../design/widgets/widget.disc-library.network-delivery.dzv3");

/// The identifier of the drive health widget.
pub const DRIVE_HEALTH_ID: &str = "widget.disc-library.drive-health";

/// The identifier of the network delivery widget.
pub const NETWORK_DELIVERY_ID: &str = "widget.disc-library.network-delivery";

/// The data contract the drive health widget draws.
pub const DRIVE_HEALTH_DATA_CONTRACT: &str = "drive.health.measurements";

/// The data contract the network delivery widget draws.
pub const NETWORK_DELIVERY_DATA_CONTRACT: &str = "network.delivery.receipt";

/// The commands the drive health widget declares: the node that carries each
/// command and the command name. Every entry is wired to a handler on
/// [`DriveHealthSurface`] and back, and the tests pin the list both ways.
pub const DRIVE_HEALTH_COMMANDS: [(&str, &str); 4] = [
    ("widget.disc-library.drive-health.actions.clear", "clear"),
    ("widget.disc-library.drive-health.actions.record_rate", "record_rate"),
    ("widget.disc-library.drive-health.actions.record_read", "record_read"),
    ("widget.disc-library.drive-health.actions.report", "report"),
];

/// The commands the network delivery widget declares: the node that carries
/// each command and the command name. Every entry is wired to a handler on
/// [`NetworkDeliverySurface`] and back, and the tests pin the list both ways.
pub const NETWORK_DELIVERY_COMMANDS: [(&str, &str); 2] = [
    ("widget.disc-library.network-delivery.actions.deliver", "deliver"),
    ("widget.disc-library.network-delivery.actions.recover", "recover"),
];

/// The drive health widget declaration.
///
/// Panics when the declaration cannot be read, which is an authoring error
/// the tests catch rather than a state the running surface can reach.
pub fn drive_health_declaration() -> &'static Declaration {
    static DECLARATION: OnceLock<Declaration> = OnceLock::new();
    DECLARATION.get_or_init(|| {
        crate::design_widgets::parse(DRIVE_HEALTH_SOURCE, &WIDGET, WIDGET_CATALOG, "widget")
            .unwrap_or_else(|error| panic!("the drive health declaration is unreadable: {error}"))
    })
}

/// The network delivery widget declaration.
///
/// Panics when the declaration cannot be read, which is an authoring error
/// the tests catch rather than a state the running surface can reach.
pub fn network_delivery_declaration() -> &'static Declaration {
    static DECLARATION: OnceLock<Declaration> = OnceLock::new();
    DECLARATION.get_or_init(|| {
        crate::design_widgets::parse(
            NETWORK_DELIVERY_SOURCE,
            &WIDGET,
            WIDGET_CATALOG,
            "widget",
        )
        .unwrap_or_else(|error| panic!("the network delivery declaration is unreadable: {error}"))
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

/// Check both drive widget declarations against the identities, data
/// contracts and command tables pinned in this module.
///
/// Retained as a test and declaration verification helper; ordinary CLI
/// operations validate only their own runtime inputs and outputs and must
/// never fail because a separate widget declaration drifted.
pub fn validate_declarations() -> R<()> {
    validate_drive_health_declaration(DRIVE_HEALTH_SOURCE)?;
    validate_network_delivery_declaration(NETWORK_DELIVERY_SOURCE)
}

/// Validate only the drive-health widget declaration source in isolation.
pub fn validate_drive_health_declaration(source: &str) -> R<()> {
    let declaration = crate::design_widgets::parse(source, &WIDGET, WIDGET_CATALOG, "widget")
        .map_err(|error| format!("{DRIVE_HEALTH_WIDGET_FILE}: unreadable declaration: {error}"))?;
    validate_declaration(
        DRIVE_HEALTH_WIDGET_FILE,
        source,
        DRIVE_HEALTH_ID,
        DRIVE_HEALTH_DATA_CONTRACT,
        &DRIVE_HEALTH_COMMANDS,
        &declaration,
    )
}

/// Validate only the network-delivery widget declaration source in isolation.
pub fn validate_network_delivery_declaration(source: &str) -> R<()> {
    let declaration = crate::design_widgets::parse(source, &WIDGET, WIDGET_CATALOG, "widget")
        .map_err(|error| {
            format!("{NETWORK_DELIVERY_WIDGET_FILE}: unreadable declaration: {error}")
        })?;
    validate_declaration(
        NETWORK_DELIVERY_WIDGET_FILE,
        source,
        NETWORK_DELIVERY_ID,
        NETWORK_DELIVERY_DATA_CONTRACT,
        &NETWORK_DELIVERY_COMMANDS,
        &declaration,
    )
}

fn validate_declaration(
    file: &str,
    source: &str,
    id: &str,
    contract: &str,
    commands: &[(&str, &str)],
    declaration: &Declaration,
) -> R<()> {
    let document: Value = serde_json::from_str(source)
        .map_err(|error| format!("{file}: the declaration is not JSON: {error}"))?;
    if declaration.id != id || document["id"].as_str() != Some(id) {
        return Err(format!("{file}: the declaration is not the widget {id}").into());
    }
    let contracts: Vec<&str> = document["data_contracts"]
        .as_array()
        .map(|items| items.iter().filter_map(Value::as_str).collect())
        .unwrap_or_default();
    if !contracts.contains(&contract) {
        return Err(format!("{file}: the declaration does not draw {contract}").into());
    }
    let declared = declared_commands(declaration);
    let expected: Vec<(String, String)> = commands
        .iter()
        .map(|(node, command)| ((*node).to_owned(), (*command).to_owned()))
        .collect();
    if declared != expected {
        return Err(format!(
            "{file}: the declared commands differ from the pinned command table"
        )
        .into());
    }
    Ok(())
}

/// The lines one drive widget operation answers with, as the Operations view
/// draws them.
pub fn render_lines(response: &Value) -> Vec<String> {
    response
        .get("widget")
        .and_then(|widget| widget.get("lines"))
        .and_then(Value::as_array)
        .map(|lines| {
            lines
                .iter()
                .filter_map(Value::as_str)
                .map(str::to_owned)
                .collect()
        })
        .unwrap_or_default()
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

/// Refuse a number that does not fit the field the engine reads it into.
fn fit(name: &str, value: u64, maximum: u64) -> R<u64> {
    if value > maximum {
        return Err(format!("The command arguments carry a {name} out of range."));
    }
    Ok(value)
}

// ---------------------------------------------------------------------------
// The drive health binding
// ---------------------------------------------------------------------------

/// The lower-case display name of a condition tier.
fn condition_label(condition: DiscCondition) -> &'static str {
    match condition {
        DiscCondition::Unmeasured => "unmeasured",
        DiscCondition::Sound => "sound",
        DiscCondition::Watch => "watch",
        DiscCondition::Degraded => "degraded",
        DiscCondition::Failing => "failing",
        DiscCondition::Unavailable => "unavailable",
    }
}

/// The lower-case display name of a gap severity.
fn gap_severity_label(severity: GapSeverity) -> &'static str {
    match severity {
        GapSeverity::Small => "small",
        GapSeverity::Medium => "medium",
        GapSeverity::Large => "large",
        GapSeverity::Critical => "critical",
    }
}

/// The lower-case display name of a heatmap bin severity.
fn bin_severity_label(severity: BinSeverity) -> &'static str {
    match severity {
        BinSeverity::Clear => "clear",
        BinSeverity::Trace => "trace",
        BinSeverity::Light => "light",
        BinSeverity::Heavy => "heavy",
        BinSeverity::Severe => "severe",
    }
}

/// The lower-case display name of a care area.
fn care_area_label(area: CareArea) -> &'static str {
    match area {
        CareArea::Disc => "disc",
        CareArea::Drive => "drive",
        CareArea::ReadPolicy => "read policy",
    }
}

/// The disc health the widget's status surface shows.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DriveHealthStatus {
    /// The derived condition tier, `unmeasured` when nothing is recorded, or
    /// `unavailable` when a fault prevented any sector from being read.
    pub condition: &'static str,
    /// How many reads the session has recorded.
    pub reads: u64,
    /// The total retry events across the recorded reads.
    pub retries: u64,
    /// The sector with the most attempts, when any read was recorded.
    pub worst_sector: Option<u64>,
    /// The fault that prevented or interrupted the measurement, when any.
    pub fault: Option<String>,
}

impl DriveHealthStatus {
    /// The plain lines the status surface shows, in order.
    pub fn lines(&self) -> Vec<String> {
        if let Some(fault) = &self.fault {
            if self.reads == 0 {
                return vec![
                    format!("Condition: {}.", self.condition),
                    format!("Fault: {fault}"),
                ];
            }
            return vec![
                format!("Condition: {}.", self.condition),
                format!("Fault: {fault}"),
                format!("{} reads measured, {} retries.", self.reads, self.retries),
                match self.worst_sector {
                    Some(sector) => format!("Worst sector: {sector}."),
                    None => "Worst sector: none.".to_owned(),
                },
            ];
        }
        if self.reads == 0 {
            return vec!["No readings are recorded yet.".to_owned()];
        }
        vec![
            format!("Condition: {}.", self.condition),
            format!("{} reads measured, {} retries.", self.reads, self.retries),
            match self.worst_sector {
                Some(sector) => format!("Worst sector: {sector}."),
                None => "Worst sector: none.".to_owned(),
            },
        ]
    }
}

/// One attempt-count histogram row as the widget shows it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RetryRow {
    /// The attempt count the row carries.
    pub attempts: u64,
    /// How many reads needed that many attempts.
    pub reads: u64,
}

/// One region heatmap row as the widget shows it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HeatmapRow {
    /// The bin index.
    pub index: usize,
    /// The first sector the bin covers.
    pub start_sector: u64,
    /// The last sector the bin covers.
    pub end_sector: u64,
    /// Sectors of every recorded read that fall inside the bin.
    pub sectors: u64,
    /// The failed sectors the bin holds.
    pub failed: u64,
    /// The retried sectors the bin holds.
    pub retried: u64,
    /// The bin severity, in plain words.
    pub severity: &'static str,
}

/// One splice gap as the widget shows it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GapRow {
    /// The first unreadable sector of the run.
    pub start: u64,
    /// The last unreadable sector of the run.
    pub end: u64,
    /// The number of consecutive unreadable sectors.
    pub length: u64,
    /// The gap severity, in plain words.
    pub severity: &'static str,
}

/// One care advice row as the widget shows it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CareRow {
    /// The urgency of the action; 1 is the most urgent.
    pub priority: u8,
    /// The part of the product the action addresses.
    pub area: &'static str,
    /// What the operator should do.
    pub summary: String,
    /// The evidence behind the action.
    pub detail: String,
}

/// The drive health widget bound to a measurement session.
///
/// The surface owns one measurement session: every recorded reading enters
/// the engine here, and every view model is derived from the engine's own
/// analysis, never from a number the widget restates.
#[derive(Debug)]
pub struct DriveHealthSurface {
    declaration: &'static Declaration,
    health: DriveHealth,
    report: Option<String>,
    fault: Option<String>,
}

impl DriveHealthSurface {
    /// Bind the widget declaration to a fresh measurement session.
    pub fn new() -> Self {
        Self {
            declaration: drive_health_declaration(),
            health: DriveHealth::new(),
            report: None,
            fault: None,
        }
    }

    /// Bind the widget declaration to a completed drive scan, preserving any
    /// fault that stopped the measurement.
    pub fn from_scan(scan: &crate::drive_health::DriveScan) -> Self {
        Self {
            declaration: drive_health_declaration(),
            health: scan.health.clone(),
            report: None,
            fault: scan.fault.clone(),
        }
    }

    /// Record a measurement fault on the surface so the widget reports it
    /// honestly alongside the non-sound condition.
    pub fn set_fault(&mut self, fault: impl Into<String>) {
        self.fault = Some(fault.into());
        self.report = None;
    }

    /// The declaration the surface is bound to.
    pub fn declaration(&self) -> &'static Declaration {
        self.declaration
    }

    /// The measurement session the surface carries.
    pub fn health(&self) -> &DriveHealth {
        &self.health
    }

    /// The disc health the status surface shows.
    pub fn condition(&self) -> DriveHealthStatus {
        let statistics = self.health.retry_statistics();
        let condition = if self.fault.is_some() && statistics.reads == 0 {
            "unavailable"
        } else if statistics.reads == 0 {
            "unmeasured"
        } else {
            condition_label(self.health.condition())
        };
        DriveHealthStatus {
            condition,
            reads: statistics.reads,
            retries: statistics.retries,
            worst_sector: statistics.worst_sector,
            fault: self.fault.clone(),
        }
    }

    /// The attempt-count histogram the retry panel shows.
    pub fn retry_rows(&self) -> Vec<RetryRow> {
        self.health
            .retry_statistics()
            .attempts
            .into_iter()
            .map(|(attempts, reads)| RetryRow { attempts, reads })
            .collect()
    }

    /// The read-rate lines the rate panel shows: the slowest window, the
    /// mean rate and the sample count.
    pub fn rate_lines(&self) -> Vec<String> {
        let profile = self.health.rate_profile();
        if profile.samples == 0 {
            return vec!["No read-rate sample is recorded yet.".to_owned()];
        }
        let slowest = match profile.slowest {
            Some(sample) => format!(
                "Slowest window: sector {}, {} sectors in {} us.",
                sample.sector, sample.sectors, sample.elapsed_micros
            ),
            None => "Slowest window: none.".to_owned(),
        };
        vec![
            slowest,
            format!(
                "Mean rate: {} milli-sectors per second.",
                profile.mean_rate_milli
            ),
            format!("Samples: {}.", profile.samples),
        ]
    }

    /// The region heatmap rows the heatmap panel shows.
    pub fn heatmap_rows(&self) -> Vec<HeatmapRow> {
        self.health
            .region_heatmap()
            .bins
            .into_iter()
            .map(|bin| HeatmapRow {
                index: bin.index,
                start_sector: bin.start_sector,
                end_sector: bin.end_sector,
                sectors: bin.sectors,
                failed: bin.failed_sectors,
                retried: bin.retried_sectors,
                severity: bin_severity_label(bin.severity),
            })
            .collect()
    }

    /// The splice gap rows the gap list shows.
    pub fn gap_rows(&self) -> Vec<GapRow> {
        self.health
            .splice_gap_audit()
            .gaps
            .into_iter()
            .map(|gap| GapRow {
                start: gap.start,
                end: gap.end,
                length: gap.length,
                severity: gap_severity_label(gap.severity),
            })
            .collect()
    }

    /// The care advice rows the care list shows, in priority order.
    pub fn care_rows(&self) -> Vec<CareRow> {
        self.health
            .care_advice()
            .into_iter()
            .map(|advice: CareAdvice| CareRow {
                priority: advice.priority,
                area: care_area_label(advice.area),
                summary: advice.summary,
                detail: advice.detail,
            })
            .collect()
    }

    /// The health report the report command rendered, when one was rendered.
    pub fn report(&self) -> Option<&str> {
        self.report.as_deref()
    }

    /// Record one read through the engine.
    pub fn record_read(
        &mut self,
        sector: u64,
        sectors: u32,
        attempts: u64,
        outcome: &str,
    ) -> R<()> {
        let outcome = match outcome {
            "first_pass" => ReadOutcome::FirstPass,
            "retried" => ReadOutcome::Retried,
            "failed" => ReadOutcome::Failed,
            other => return Err(format!("The outcome {other:?} is not a read outcome.")),
        };
        self.health
            .record_read(ReadObservation {
                sector,
                sectors,
                attempts,
                outcome,
            })?;
        // A new reading makes any rendered report stale.
        self.report = None;
        Ok(())
    }

    /// Record one read-rate window sample through the engine.
    pub fn record_rate(&mut self, sector: u64, sectors: u32, elapsed_micros: u64) -> R<()> {
        self.health.record_rate_sample(RateSample {
            sector,
            sectors,
            elapsed_micros,
        })?;
        self.report = None;
        Ok(())
    }

    /// Clear the recorded readings and start a new measurement.
    pub fn clear(&mut self) {
        self.health = DriveHealth::new();
        self.report = None;
        self.fault = None;
    }

    /// Render the health report and keep it for the surface.
    pub fn render_report(&mut self) -> R<String> {
        let mut report = if self.fault.is_some() && self.health.retry_statistics().reads == 0 {
            self.health
                .render_report_with_condition(DiscCondition::Unavailable)
        } else {
            self.health.render_report()
        };
        if let Some(fault) = &self.fault {
            report = format!("fault: {fault}\n{report}");
        }
        self.report = Some(report.clone());
        Ok(report)
    }

    /// The panel geometry the widget draws its rows with.
    pub fn geometry(&self) -> R<PanelGeometry> {
        panel_geometry(
            self.declaration,
            "widget.disc-library.drive-health.decoration.panel",
        )
    }

    /// Run one command the widget declares. `record_read` and `record_rate`
    /// take their arguments as a JSON object; `report` renders the health
    /// report; `clear` starts a new measurement.
    pub fn run(&mut self, command: &str, args: Option<&str>) -> R<String> {
        match command {
            "record_read" => {
                let args = parse_args(args)?;
                let sector = u64_field(&args, "sector")?;
                let sectors = fit("sector span", u64_field(&args, "sectors")?, u64::from(u32::MAX))?;
                let attempts = u64_field(&args, "attempts")?;
                let outcome = string_field(&args, "outcome")?;
                self.record_read(sector, sectors as u32, attempts, &outcome)?;
                Ok(format!("Read recorded at sector {sector}."))
            }
            "record_rate" => {
                let args = parse_args(args)?;
                let sector = u64_field(&args, "sector")?;
                let sectors = fit("sector span", u64_field(&args, "sectors")?, u64::from(u32::MAX))?;
                let elapsed_micros = u64_field(&args, "elapsed_micros")?;
                self.record_rate(sector, sectors as u32, elapsed_micros)?;
                Ok(format!("Rate sample recorded at sector {sector}."))
            }
            "report" => self.render_report(),
            "clear" => {
                self.clear();
                Ok("The measurement is cleared.".to_owned())
            }
            other => Err(format!("The widget declares no command {other:?}.")),
        }
    }
}

// ---------------------------------------------------------------------------
// The network delivery binding
// ---------------------------------------------------------------------------

/// One delivery receipt as the widget shows it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DeliveryRow {
    /// The job identifier the journal holds.
    pub job: String,
    /// The delivered file at its destination.
    pub destination: String,
    /// Where the destination drive sits: local or network.
    pub kind: String,
    /// The size of the delivered file in bytes.
    pub size: u64,
    /// The SHA-256 of the delivered bytes.
    pub digest: String,
    /// The number of copy chunks the file was split into.
    pub chunks: u64,
    /// The delivery attempts used.
    pub attempts: u32,
    /// True when the job resumed from a durable checkpoint.
    pub resumed: bool,
}

impl DeliveryRow {
    /// The plain lines the receipt row shows, in order.
    pub fn lines(&self) -> Vec<String> {
        vec![
            format!("{} at {}", self.job, self.destination),
            format!(
                "{} bytes in {} chunks, digest {}",
                self.size, self.chunks, self.digest
            ),
            format!(
                "{} attempts, resumed: {}.",
                self.attempts,
                if self.resumed { "yes" } else { "no" }
            ),
        ]
    }
}

/// One recovery outcome as the widget shows it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RecoveryRow {
    /// The job identifier the outcome belongs to.
    pub job: String,
    /// What recovery did with the job, in plain words.
    pub action: &'static str,
    /// The reason behind the outcome.
    pub note: String,
}

/// The network delivery widget bound to the delivery engine.
///
/// The surface keeps the receipts and the recovery report the engine returns,
/// and every view model is derived from them, never from a number the widget
/// restates.
#[derive(Debug)]
pub struct NetworkDeliverySurface {
    declaration: &'static Declaration,
    receipts: Vec<DeliveryReceipt>,
    recoveries: Vec<RecoveryOutcome>,
}

impl NetworkDeliverySurface {
    /// Bind the widget declaration to an empty delivery history.
    pub fn new() -> Self {
        Self {
            declaration: network_delivery_declaration(),
            receipts: Vec::new(),
            recoveries: Vec::new(),
        }
    }

    /// The declaration the surface is bound to.
    pub fn declaration(&self) -> &'static Declaration {
        self.declaration
    }

    /// Every receipt the surface has kept.
    pub fn receipts(&self) -> &[DeliveryReceipt] {
        &self.receipts
    }

    /// Every recovery outcome the surface has kept.
    pub fn recoveries(&self) -> &[RecoveryOutcome] {
        &self.recoveries
    }

    /// The receipt rows the receipt list shows, oldest first.
    pub fn delivery_rows(&self) -> Vec<DeliveryRow> {
        self.receipts
            .iter()
            .map(|receipt| DeliveryRow {
                job: receipt.job.clone(),
                destination: receipt.destination.clone(),
                kind: receipt.kind.clone(),
                size: receipt.size,
                digest: receipt.digest.clone(),
                chunks: receipt.chunks,
                attempts: receipt.attempts,
                resumed: receipt.resumed,
            })
            .collect()
    }

    /// The recovery rows the recovery list shows, oldest first.
    pub fn recovery_rows(&self) -> Vec<RecoveryRow> {
        self.recoveries
            .iter()
            .map(|outcome| RecoveryRow {
                job: outcome.job.clone(),
                action: outcome.action.label(),
                note: outcome.note.clone(),
            })
            .collect()
    }

    /// The plain lines the status surface shows for the last delivery.
    pub fn status_lines(&self) -> Vec<String> {
        match self.receipts.last() {
            None => vec!["No delivery is recorded yet.".to_owned()],
            Some(receipt) => vec![
                format!("Last delivery: {}.", receipt.job),
                format!(
                    "{} bytes in {} chunks, {} attempts.",
                    receipt.size, receipt.chunks, receipt.attempts
                ),
                format!(
                    "Resumed: {}.",
                    if receipt.resumed { "yes" } else { "no" }
                ),
            ],
        }
    }

    /// Deliver one source file to a destination root through the engine and
    /// keep the receipt.
    pub fn deliver(
        &mut self,
        source: &Path,
        dest_root: &Path,
        file_name: &str,
        options: Option<DeliveryOptions>,
    ) -> R<DeliveryReceipt> {
        let options = options.unwrap_or_default();
        let receipt = Delivery::new(options).deliver(source, dest_root, file_name)?;
        self.receipts.push(receipt.clone());
        Ok(receipt)
    }

    /// Run recovery at a destination root through the engine and keep every
    /// outcome.
    pub fn recover(&mut self, dest_root: &Path) -> R<Vec<RecoveryOutcome>> {
        let outcomes = Delivery::new(DeliveryOptions::default()).recover(dest_root)?;
        self.recoveries.extend(outcomes.iter().cloned());
        Ok(outcomes)
    }

    /// The panel geometry the widget draws its rows with.
    pub fn geometry(&self) -> R<PanelGeometry> {
        panel_geometry(
            self.declaration,
            "widget.disc-library.network-delivery.decoration.panel",
        )
    }

    /// Run one command the widget declares. `deliver` and `recover` take
    /// their arguments as a JSON object: `deliver` carries the source path,
    /// the destination root and, optionally, the file name and the copy
    /// chunk size; `recover` carries the destination root.
    pub fn run(&mut self, command: &str, args: Option<&str>) -> R<String> {
        match command {
            "deliver" => {
                let args = parse_args(args)?;
                let source = PathBuf::from(string_field(&args, "source")?);
                let dest_root = PathBuf::from(string_field(&args, "destination")?);
                let file_name =
                    match args.get("file_name").and_then(|value| value.as_str()) {
                        Some(name) => name.to_owned(),
                        None => source
                            .file_name()
                            .map(|name| name.to_string_lossy().into_owned())
                            .ok_or_else(|| "The source path names no file.".to_owned())?,
                    };
                let options = match args.get("chunk_bytes").and_then(|value| value.as_u64()) {
                    Some(bytes) if bytes > 0 => {
                        let mut options = DeliveryOptions::default();
                        options.chunk_bytes = bytes as usize;
                        Some(options)
                    }
                    _ => None,
                };
                let receipt = self.deliver(&source, &dest_root, &file_name, options)?;
                Ok(format!(
                    "Delivered {} to {}.",
                    receipt.job, receipt.destination
                ))
            }
            "recover" => {
                let args = parse_args(args)?;
                let dest_root = PathBuf::from(string_field(&args, "destination")?);
                let outcomes = self.recover(&dest_root)?;
                Ok(format!("Recovery reported {} outcomes.", outcomes.len()))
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
    use crate::dazzle_scaling_widgets::{load_widget, scan_user_text, validate_widget};
    use crate::network_delivery::RecoveryAction;
    use serde_json::json;

    /// A scratch directory under the system temporary directory, unique to
    /// this test so parallel runs never share one.
    fn scratch_dir(tag: &str) -> PathBuf {
        let stamp = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .expect("the clock runs")
            .as_nanos();
        let mut path = std::env::temp_dir();
        path.push(format!("disc-library-lane35-{tag}-{}-{stamp}", std::process::id()));
        std::fs::create_dir_all(&path).expect("the scratch directory is created");
        path
    }

    /// A measurement session with a damaged run, healthy reads, one retried
    /// read and two rate samples of different speeds.
    fn recorded_session() -> DriveHealthSurface {
        let mut surface = DriveHealthSurface::new();
        for offset in 0..12u64 {
            surface
                .record_read(100 + offset, 1, 3, "failed")
                .expect("the failed read records");
        }
        for offset in 0..90u64 {
            surface
                .record_read(5000 + offset, 1, 1, "first_pass")
                .expect("the first-pass read records");
        }
        surface
            .record_read(9000, 1, 2, "retried")
            .expect("the retried read records");
        surface
            .record_rate(1000, 8, 1_000_000)
            .expect("the rate sample records");
        surface
            .record_rate(2000, 8, 2_000_000)
            .expect("the rate sample records");
        surface
    }

    #[test]
    fn the_drive_health_declaration_conforms_to_the_widget_catalog() {
        let declaration = drive_health_declaration();
        assert_eq!(declaration.id, DRIVE_HEALTH_ID);
        assert_eq!(declaration.surface_class, "widget");
        assert_eq!(declaration.catalog, WIDGET_CATALOG);
        assert_eq!(declaration.schema_version, 2);
        let slots: Vec<&str> = declaration.slots.iter().map(|slot| slot.id.as_str()).collect();
        assert_eq!(slots, ["content", "decoration", "status", "actions", "future_extensions"]);
        // Every root child is bound to a declared slot and the slot counts
        // stay inside the catalog's bounds.
        let root = declaration.root();
        assert_eq!(root.id, DRIVE_HEALTH_ID);
        assert_eq!(root.widget_class, "widget");
        assert_eq!(root.slot, "root");
        assert_eq!(declaration.slot_children("decoration").len(), 1);
        assert_eq!(declaration.slot_children("content").len(), 1);
        assert_eq!(declaration.slot_children("status").len(), 1);
        assert_eq!(declaration.slot_children("actions").len(), 4);
        assert_eq!(declaration.slot_children("future_extensions").len(), 0);
    }

    #[test]
    fn the_network_delivery_declaration_conforms_to_the_widget_catalog() {
        let declaration = network_delivery_declaration();
        assert_eq!(declaration.id, NETWORK_DELIVERY_ID);
        assert_eq!(declaration.surface_class, "widget");
        assert_eq!(declaration.catalog, WIDGET_CATALOG);
        assert_eq!(declaration.schema_version, 2);
        let root = declaration.root();
        assert_eq!(root.id, NETWORK_DELIVERY_ID);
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
        let drive_health_commands: Vec<&str> =
            DRIVE_HEALTH_COMMANDS.iter().map(|(_, command)| *command).collect();
        let document: Value =
            serde_json::from_str(DRIVE_HEALTH_SOURCE).expect("the declaration is JSON");
        validate_widget(&document, DRIVE_HEALTH_ID, &drive_health_commands, DRIVE_HEALTH_DATA_CONTRACT)
            .unwrap_or_else(|error| panic!("the drive health declaration: {error}"));

        let network_delivery_commands: Vec<&str> =
            NETWORK_DELIVERY_COMMANDS.iter().map(|(_, command)| *command).collect();
        let document: Value =
            serde_json::from_str(NETWORK_DELIVERY_SOURCE).expect("the declaration is JSON");
        validate_widget(
            &document,
            NETWORK_DELIVERY_ID,
            &network_delivery_commands,
            NETWORK_DELIVERY_DATA_CONTRACT,
        )
        .unwrap_or_else(|error| panic!("the network delivery declaration: {error}"));
    }

    #[test]
    fn the_compiled_declarations_match_the_files_on_disk() {
        let compiled: Value = serde_json::from_str(DRIVE_HEALTH_SOURCE).expect("the declaration is JSON");
        let on_disk =
            load_widget(DRIVE_HEALTH_WIDGET_FILE).expect("the declaration reads from disk");
        assert_eq!(compiled, on_disk);

        let compiled: Value =
            serde_json::from_str(NETWORK_DELIVERY_SOURCE).expect("the declaration is JSON");
        let on_disk =
            load_widget(NETWORK_DELIVERY_WIDGET_FILE).expect("the declaration reads from disk");
        assert_eq!(compiled, on_disk);
    }

    #[test]
    fn the_declaration_labels_are_neutral_and_carry_no_version() {
        for (source, id) in [
            (DRIVE_HEALTH_SOURCE, DRIVE_HEALTH_ID),
            (NETWORK_DELIVERY_SOURCE, NETWORK_DELIVERY_ID),
        ] {
            let document: Value = serde_json::from_str(source).expect("the declaration is JSON");
            scan_user_text(&document).unwrap_or_else(|error| panic!("{id}: {error}"));
            let declaration = if id == DRIVE_HEALTH_ID {
                drive_health_declaration()
            } else {
                network_delivery_declaration()
            };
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
            serde_json::from_str(DRIVE_HEALTH_SOURCE).expect("the declaration is JSON");
        document["title"] = json!("Drive Health Renamed");
        let tampered = serde_json::to_string(&document).expect("the document re-serializes");
        let error = design_widgets::parse(&tampered, &WIDGET, WIDGET_CATALOG, "widget")
            .expect_err("a tampered declaration must be refused");
        assert!(error.contains("digest"), "the refusal must name the digest: {error}");
    }

    #[test]
    fn a_broken_declaration_is_refused() {
        let mut document: Value =
            serde_json::from_str(NETWORK_DELIVERY_SOURCE).expect("the declaration is JSON");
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
    fn the_drive_health_commands_are_wired_both_ways() {
        let declaration = drive_health_declaration();
        let declared = declared_commands(declaration);
        let expected: Vec<(String, String)> = DRIVE_HEALTH_COMMANDS
            .iter()
            .map(|&(node, command)| (node.to_owned(), command.to_owned()))
            .collect();
        assert_eq!(declared, expected);

        // Every declared command runs through the surface.
        let mut surface = DriveHealthSurface::new();
        let message = surface
            .run(
                "record_read",
                Some(
                    &json!({"sector": 300, "sectors": 4, "attempts": 1, "outcome": "first_pass"})
                        .to_string(),
                ),
            )
            .expect("record_read runs");
        assert!(message.starts_with("Read recorded at sector 300."), "{message}");
        let message = surface
            .run(
                "record_rate",
                Some(&json!({"sector": 400, "sectors": 8, "elapsed_micros": 1_000_000}).to_string()),
            )
            .expect("record_rate runs");
        assert!(message.starts_with("Rate sample recorded at sector 400."), "{message}");
        let report = surface.run("report", None).expect("report runs");
        assert!(report.contains("drive health report"), "{report}");
        let message = surface.run("clear", None).expect("clear runs");
        assert_eq!(message, "The measurement is cleared.");
        assert_eq!(surface.condition().reads, 0);
        assert_eq!(surface.condition().condition, "unmeasured");
    }

    #[test]
    fn the_network_delivery_commands_are_wired_both_ways() {
        let declaration = network_delivery_declaration();
        let declared = declared_commands(declaration);
        let expected: Vec<(String, String)> = NETWORK_DELIVERY_COMMANDS
            .iter()
            .map(|&(node, command)| (node.to_owned(), command.to_owned()))
            .collect();
        assert_eq!(declared, expected);

        let root = scratch_dir("commands");
        let source = root.join("payload.bin");
        std::fs::write(&source, vec![7u8; 1024]).expect("the source is written");
        let dest_root = root.join("dest");
        std::fs::create_dir_all(&dest_root).expect("the destination is created");

        let mut surface = NetworkDeliverySurface::new();
        let message = surface
            .run(
                "deliver",
                Some(
                    &json!({
                        "source": source.display().to_string(),
                        "destination": dest_root.display().to_string(),
                        "file_name": "payload.bin",
                        "chunk_bytes": 256,
                    })
                    .to_string(),
                ),
            )
            .expect("deliver runs");
        assert!(message.starts_with("Delivered "), "{message}");
        let message = surface
            .run(
                "recover",
                Some(&json!({"destination": dest_root.display().to_string()}).to_string()),
            )
            .expect("recover runs");
        assert!(message.starts_with("Recovery reported "), "{message}");

        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn drive_health_records_readings_and_reports() {
        let surface = recorded_session();

        // The condition leaves sound: the failed run pushes the failure rate
        // past the failing bound.
        let status = surface.condition();
        assert_eq!(status.condition, "failing");
        assert_eq!(status.reads, 103);
        assert_eq!(status.retries, 25);
        assert_eq!(status.worst_sector, Some(100));
        let lines = status.lines();
        assert_eq!(lines[0], "Condition: failing.");
        assert!(lines[1].contains("103 reads measured"));

        // The retry histogram carries every attempt count, in attempt order.
        let rows = surface.retry_rows();
        assert_eq!(rows.len(), 3);
        assert_eq!(rows[0], RetryRow { attempts: 1, reads: 90 });
        assert_eq!(rows[1], RetryRow { attempts: 2, reads: 1 });
        assert_eq!(rows[2], RetryRow { attempts: 3, reads: 12 });

        // The rate profile names the slowest window and the mean rate.
        let lines = surface.rate_lines();
        assert_eq!(lines[0], "Slowest window: sector 2000, 8 sectors in 2000000 us.");
        assert_eq!(lines[1], "Mean rate: 6000 milli-sectors per second.");
        assert_eq!(lines[2], "Samples: 2.");

        // The heatmap is bounded and carries the damaged region.
        let rows = surface.heatmap_rows();
        assert_eq!(rows.len(), crate::drive_health::HEATMAP_BINS);
        let damaged = rows
            .iter()
            .find(|row| row.failed > 0)
            .expect("the damaged region shows");
        assert_eq!(damaged.failed, 12);
        assert_eq!(damaged.severity, "light");
        assert!(rows.iter().all(|row| row.sectors <= 12 + 90 + 1));

        // The splice gap carries the damaged run.
        let rows = surface.gap_rows();
        assert_eq!(rows.len(), 1);
        assert_eq!(rows[0].start, 100);
        assert_eq!(rows[0].end, 111);
        assert_eq!(rows[0].length, 12);
        assert_eq!(rows[0].severity, "medium");

        // The care advice is ranked and names the damaged run.
        let rows = surface.care_rows();
        assert!(!rows.is_empty());
        let mut priorities: Vec<u8> = rows.iter().map(|row| row.priority).collect();
        let sorted = priorities.clone();
        priorities.sort();
        assert_eq!(priorities, sorted, "the care advice is ranked");
        let damage = rows
            .iter()
            .find(|row| row.priority == 1)
            .expect("the damage advice shows");
        assert_eq!(damage.area, "disc");
        assert!(damage.summary.contains("Inspect the disc"));
        assert!(damage.detail.contains("100..111"), "{}", damage.detail);

        // The report renders the measurement.
        let report = surface.health().render_report();
        assert!(report.contains("drive health report"));
        assert!(report.contains("condition: failing"));
        assert!(surface.report().is_none(), "no report was rendered yet");
    }

    #[test]
    fn drive_health_empty_session_reports_no_readings() {
        let surface = DriveHealthSurface::new();
        let status = surface.condition();
        assert_eq!(status.condition, "unmeasured");
        assert_eq!(status.reads, 0);
        assert_eq!(status.retries, 0);
        assert_eq!(status.worst_sector, None);
        assert_eq!(status.lines(), vec!["No readings are recorded yet.".to_owned()]);
        assert!(surface.retry_rows().is_empty());
        assert_eq!(surface.rate_lines(), vec!["No read-rate sample is recorded yet.".to_owned()]);
        assert!(surface.gap_rows().is_empty());
        assert!(surface.care_rows().is_empty());
        let rows = surface.heatmap_rows();
        assert_eq!(rows.len(), crate::drive_health::HEATMAP_BINS);
        assert!(rows.iter().all(|row| row.sectors == 0 && row.severity == "clear"));
    }

    #[test]
    fn drive_health_run_refuses_unknown_commands_and_bad_arguments() {
        let mut surface = DriveHealthSurface::new();
        let error = surface.run("nonsense", None).expect_err("an unknown command is refused");
        assert!(error.contains("declares no command"), "{error}");

        let error = surface.run("record_read", None).expect_err("missing arguments are refused");
        assert!(error.contains("needs its arguments"), "{error}");

        let error = surface
            .run("record_read", Some("{}"))
            .expect_err("a missing field is refused");
        assert!(error.contains("sector"), "{error}");

        let error = surface
            .run(
                "record_read",
                Some(&json!({"sector": 1, "sectors": 2, "attempts": 1, "outcome": "unknown"}).to_string()),
            )
            .expect_err("an unknown outcome is refused");
        assert!(error.contains("not a read outcome"), "{error}");

        let error = surface
            .run(
                "record_read",
                Some(&json!({"sector": 1, "sectors": 0, "attempts": 1, "outcome": "first_pass"}).to_string()),
            )
            .expect_err("an empty read is refused");
        assert!(error.contains("at least one sector"), "{error}");

        let error = surface
            .run(
                "record_read",
                Some(&json!({"sector": 1, "sectors": 2, "attempts": 1, "outcome": "retried"}).to_string()),
            )
            .expect_err("a retried read with one attempt is refused");
        assert!(error.contains("at least two attempts"), "{error}");

        let message = surface
            .run(
                "record_read",
                Some(&json!({"sector": 1, "sectors": 2, "attempts": 1, "outcome": "first_pass", "extra": 1.5}).to_string()),
            )
            .expect("a first-pass read records");
        assert!(message.starts_with("Read recorded"), "{message}");

        // A number out of the engine's range is refused.
        let error = surface
            .run(
                "record_read",
                Some(&json!({"sector": 1, "sectors": 4294967296u64, "attempts": 1, "outcome": "first_pass"}).to_string()),
            )
            .expect_err("an out-of-range span is refused");
        assert!(error.contains("out of range"), "{error}");
    }

    #[test]
    fn the_geometry_tokens_are_readable() {
        let drive_health = DriveHealthSurface::new();
        let geometry = drive_health.geometry().expect("the geometry reads");
        assert_eq!(geometry.row_height_dip, 34.0);
        assert_eq!(geometry.gap_dip, 8.0);

        let network_delivery = NetworkDeliverySurface::new();
        let geometry = network_delivery.geometry().expect("the geometry reads");
        assert_eq!(geometry.row_height_dip, 34.0);
        assert_eq!(geometry.gap_dip, 8.0);
    }

    #[test]
    fn network_delivery_delivers_and_reports_a_receipt() {
        let root = scratch_dir("delivery");
        let source = root.join("payload.bin");
        let bytes: Vec<u8> = (0..4096u32).map(|index| (index % 251) as u8).collect();
        std::fs::write(&source, &bytes).expect("the source is written");
        let dest_root = root.join("dest");
        std::fs::create_dir_all(&dest_root).expect("the destination is created");

        let mut surface = NetworkDeliverySurface::new();
        assert_eq!(surface.status_lines(), vec!["No delivery is recorded yet.".to_owned()]);

        let args = json!({
            "source": source.display().to_string(),
            "destination": dest_root.display().to_string(),
            "file_name": "payload.bin",
            "chunk_bytes": 512,
        })
        .to_string();
        let message = surface.run("deliver", Some(&args)).expect("the delivery runs");
        assert!(message.starts_with("Delivered "), "{message}");
        assert_eq!(surface.receipts().len(), 1);

        let rows = surface.delivery_rows();
        assert_eq!(rows.len(), 1);
        let row = &rows[0];
        assert_eq!(row.kind, "local");
        assert_eq!(row.size, bytes.len() as u64);
        assert_eq!(row.chunks, 8);
        assert_eq!(row.attempts, 1);
        assert!(!row.resumed);
        let expected =
            crate::library_catalog::content_digest(&source).expect("the digest reads");
        assert_eq!(row.digest, expected);
        assert!(dest_root.join("payload.bin").is_file());

        let lines = row.lines();
        assert_eq!(lines.len(), 3);
        assert!(lines[0].starts_with(&row.job));
        assert!(lines[1].contains("4096 bytes in 8 chunks"));

        let lines = surface.status_lines();
        assert_eq!(lines.len(), 3);
        assert!(lines[0].starts_with("Last delivery: "));
        assert!(lines[1].contains("4096 bytes in 8 chunks"));

        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn network_delivery_recovers_confirmed_and_lost_jobs() {
        let root = scratch_dir("recovery");
        let source = root.join("payload.bin");
        std::fs::write(&source, vec![9u8; 2048]).expect("the source is written");
        let dest_root = root.join("dest");
        std::fs::create_dir_all(&dest_root).expect("the destination is created");

        let mut surface = NetworkDeliverySurface::new();
        let receipt = surface
            .deliver(&source, &dest_root, "payload.bin", Some(DeliveryOptions {
                chunk_bytes: 512,
                ..DeliveryOptions::default()
            }))
            .expect("the delivery runs");
        let delivered = dest_root.join("payload.bin");
        assert!(delivered.is_file());

        // Recovery with the delivery intact confirms the job.
        let outcomes = surface.recover(&dest_root).expect("the recovery runs");
        assert_eq!(outcomes.len(), 1);
        assert_eq!(outcomes[0].action, RecoveryAction::Confirmed);
        assert_eq!(outcomes[0].job, receipt.job);
        let rows = surface.recovery_rows();
        assert_eq!(rows.len(), 1);
        assert_eq!(rows[0].action, "confirmed");
        assert_eq!(rows[0].job, receipt.job);

        // Lose the delivered file; recovery reports it lost.
        std::fs::remove_file(&delivered).expect("the delivery is removed");
        let outcomes = surface.recover(&dest_root).expect("the recovery runs");
        assert_eq!(outcomes.len(), 1);
        assert_eq!(outcomes[0].action, RecoveryAction::Lost);
        let rows = surface.recovery_rows();
        assert_eq!(rows.len(), 2);
        assert_eq!(rows[1].action, "lost");

        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn network_delivery_recovery_over_an_empty_destination_is_empty() {
        let root = scratch_dir("empty-recovery");
        let dest_root = root.join("dest");
        std::fs::create_dir_all(&dest_root).expect("the destination is created");
        let mut surface = NetworkDeliverySurface::new();
        let outcomes = surface.recover(&dest_root).expect("the recovery runs");
        assert!(outcomes.is_empty());
        assert!(surface.recovery_rows().is_empty());
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn network_delivery_run_refuses_unknown_commands_and_bad_arguments() {
        let mut surface = NetworkDeliverySurface::new();
        let error = surface.run("nonsense", None).expect_err("an unknown command is refused");
        assert!(error.contains("declares no command"), "{error}");

        let error = surface.run("deliver", None).expect_err("missing arguments are refused");
        assert!(error.contains("needs its arguments"), "{error}");

        let root = scratch_dir("refusals");
        let source = root.join("payload.bin");
        std::fs::write(&source, vec![3u8; 64]).expect("the source is written");

        // A destination folder that is not present is refused.
        let missing = root.join("nowhere");
        let error = surface
            .run(
                "deliver",
                Some(
                    &json!({
                        "source": source.display().to_string(),
                        "destination": missing.display().to_string(),
                    })
                    .to_string(),
                ),
            )
            .expect_err("a missing destination is refused");
        assert!(error.contains("destination folder"), "{error}");

        let dest_root = root.join("dest");
        std::fs::create_dir_all(&dest_root).expect("the destination is created");
        let error = surface
            .run(
                "deliver",
                Some(
                    &json!({
                        "source": source.display().to_string(),
                        "destination": dest_root.display().to_string(),
                        "file_name": "not/a/plain/name",
                    })
                    .to_string(),
                ),
            )
            .expect_err("a non-plain file name is refused");
        assert!(error.contains("plain file name"), "{error}");

        // A source that is not a file is refused.
        let error = surface
            .run(
                "deliver",
                Some(
                    &json!({
                        "source": root.display().to_string(),
                        "destination": dest_root.display().to_string(),
                    })
                    .to_string(),
                ),
            )
            .expect_err("a source that is not a file is refused");
        assert!(error.contains("source is not a file"), "{error}");

        let error = surface
            .run("recover", Some(&json!({}).to_string()))
            .expect_err("a missing destination is refused");
        assert!(error.contains("destination"), "{error}");

        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn the_view_models_carry_the_engine_figures() {
        // The drive health view models are a function of the engine alone.
        let surface = recorded_session();
        let health = surface.health();
        let statistics = health.retry_statistics();
        let rows = surface.retry_rows();
        assert_eq!(rows.len(), statistics.attempts.len());
        for (row, (attempts, reads)) in rows.iter().zip(&statistics.attempts) {
            assert_eq!(row.attempts, *attempts);
            assert_eq!(row.reads, *reads);
        }
        let gaps = health.splice_gap_audit();
        let rows = surface.gap_rows();
        assert_eq!(rows.len(), gaps.gaps.len());
        for (row, gap) in rows.iter().zip(&gaps.gaps) {
            assert_eq!(row.start, gap.start);
            assert_eq!(row.end, gap.end);
            assert_eq!(row.length, gap.length);
        }
        let advice = health.care_advice();
        let rows = surface.care_rows();
        assert_eq!(rows.len(), advice.len());
        for (row, advice) in rows.iter().zip(&advice) {
            assert_eq!(row.priority, advice.priority);
            assert_eq!(row.summary, advice.summary);
            assert_eq!(row.detail, advice.detail);
        }
    }

    #[test]
    fn render_lines_reads_the_widget_lines_the_operations_view_draws() {
        let response = json!({
            "widget": {
                "id": DRIVE_HEALTH_ID,
                "lines": ["Drive sound.", "First pass reads: 4."],
            },
            "condition": "sound",
        });
        assert_eq!(
            render_lines(&response),
            vec!["Drive sound.".to_string(), "First pass reads: 4.".to_string()]
        );
        assert!(render_lines(&json!({"widget": {"id": DRIVE_HEALTH_ID}})).is_empty());
        assert!(render_lines(&json!({"jobs": []})).is_empty());
    }

    #[test]
    fn scoped_declaration_failure_does_not_block_other_widget_or_ordinary_operations() {
        // Scoped drive-health declaration failure rejects only the drive-health check,
        // while network delivery validation and ordinary delivery execution remain available.
        let drifted_drive = DRIVE_HEALTH_SOURCE.replace(DRIVE_HEALTH_ID, "widget.disc-library.drifted");
        assert!(validate_drive_health_declaration(&drifted_drive).is_err());
        assert!(validate_network_delivery_declaration(NETWORK_DELIVERY_SOURCE).is_ok());

        let root = scratch_dir("scoped-isolation");
        let src_file = root.join("clip.bin");
        let dest_dir = root.join("dest");
        std::fs::create_dir_all(&dest_dir).expect("create dest");
        std::fs::write(&src_file, vec![0x5Au8; 4096]).expect("write source");

        let delivery_json = crate::engine_cli::verify_delivery(&[
            src_file.display().to_string(),
            dest_dir.display().to_string(),
        ])
        .expect("ordinary verify_delivery succeeds without cross-operation preflight");
        assert!(delivery_json.contains("clip.bin"), "{delivery_json}");

        // Scoped network-delivery declaration failure rejects only the network-delivery check,
        // while drive-health validation and ordinary drive_health_operation execution remain available.
        let drifted_delivery =
            NETWORK_DELIVERY_SOURCE.replace(NETWORK_DELIVERY_ID, "widget.disc-library.drifted");
        assert!(validate_network_delivery_declaration(&drifted_delivery).is_err());
        assert!(validate_drive_health_declaration(DRIVE_HEALTH_SOURCE).is_ok());

        let health_doc = crate::engine_cli::drive_health_operation(&json!({
            "path": src_file.display().to_string(),
            "attempts": 1
        }))
        .expect("ordinary drive_health_operation succeeds without cross-operation preflight");
        assert_eq!(health_doc["condition"].as_str(), Some("sound"));

        let _ = std::fs::remove_dir_all(&root);
    }
}
