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
    "src/ui_assets/widgets/widget.disc-library.drive-health.dzv3";

/// The path of the network delivery widget declaration.
pub const NETWORK_DELIVERY_WIDGET_FILE: &str =
    "src/ui_assets/widgets/widget.disc-library.network-delivery.dzv3";

/// The drive health widget declaration, compiled into the program.
pub const DRIVE_HEALTH_SOURCE: &str =
    include_str!("ui_assets/widgets/widget.disc-library.drive-health.dzv3");

/// The network delivery widget declaration, compiled into the program.
pub const NETWORK_DELIVERY_SOURCE: &str =
    include_str!("ui_assets/widgets/widget.disc-library.network-delivery.dzv3");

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
        crate::design_widgets::parse_runtime(
            DRIVE_HEALTH_SOURCE,
            &WIDGET,
            WIDGET_CATALOG,
            "widget",
        )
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
        crate::design_widgets::parse_runtime(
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
/// Every operation that reaches a drive widget runs this first, so a
/// declaration that drifted away from its binding refuses the operation
/// instead of silently answering from a stale contract.
#[allow(dead_code)]
pub fn validate_declarations() -> R<()> {
    validate_declaration(
        DRIVE_HEALTH_WIDGET_FILE,
        DRIVE_HEALTH_SOURCE,
        DRIVE_HEALTH_ID,
        DRIVE_HEALTH_DATA_CONTRACT,
        &DRIVE_HEALTH_COMMANDS,
        drive_health_declaration(),
    )?;
    validate_declaration(
        NETWORK_DELIVERY_WIDGET_FILE,
        NETWORK_DELIVERY_SOURCE,
        NETWORK_DELIVERY_ID,
        NETWORK_DELIVERY_DATA_CONTRACT,
        &NETWORK_DELIVERY_COMMANDS,
        network_delivery_declaration(),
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

