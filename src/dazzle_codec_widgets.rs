//! The codec widget bindings: the product's reader for the two codec widget
//! declarations and the codec facts those widgets draw.
//!
//! The two declarations are `design/widgets/widget.disc-library.hdr-color`
//! and `design/widgets/widget.disc-library.encoder-telemetry`. Both bind to
//! the product's one slot catalog (`slot_catalog.widget` schema version 2)
//! and to the host `host.dazzle.universal`. This module is the binding that
//! reads them. The library binding's validators carry the format, identity,
//! slot catalog, stored digest, node structure, slot assignment, action,
//! neutral versionless label and web projection rules, and this module adds
//! the codec bounds of its own: the data contracts each widget draws and the
//! state values each widget reports. A declaration that binds a contract the
//! binding does not report, leaves a reported contract unbound, or states a
//! state the binding does not report is refused.
//!
//! The module also holds the codec facts the two widgets draw, read from the
//! bitstream and encoder modules this tree already ships:
//!
//! - [`ColourReport`] and [`LightLevels`] read the colour description and the
//!   light levels an HEVC or AV1 stream declares, through the product's own
//!   high dynamic range rule, and turn them into the rows the colour widget
//!   draws.
//! - [`EncoderTelemetry`] reads what an [`EncodePlan`] settled on — the
//!   encoder family, the rate settings, the group settings, every change the
//!   negotiation made and whether the hardware path is attempted — plus the
//!   quantizer a [`RateController`] measured, and turns them into the rows
//!   the telemetry widget draws.
//!
//! Every drawn row is bound to the data contract its widget node declares,
//! so the declaration and the drawn value agree on what is being reported.

use crate::dazzle_library_widgets::{validate_declaration, BindingError};
use crate::hevc_av1::{
    parse_bitstream, Av1Stream, ColourDescription, HdrMetadata, HevcStream, ParsedBitstream,
};
use crate::hw_encoder_tuning::{
    mode_label, Adjustment, CodecSupport, EncoderPlatform, EncodePlan, GopProfile, QualityLadder,
    RateController, RateControlMode, RateModel, RateProfile,
};
use serde_json::{json, Value};
use std::collections::BTreeSet;

// ---------------------------------------------------------------------------
// The identities of the two codec widgets
// ---------------------------------------------------------------------------

/// The identity of the HDR and colour widget declaration.
pub const HDR_COLOR_WIDGET: &str = "widget.disc-library.hdr-color";

/// The identity of the encoder telemetry widget declaration.
pub const ENCODER_TELEMETRY_WIDGET: &str = "widget.disc-library.encoder-telemetry";

/// The repository-relative path of the HDR and colour declaration.
pub const HDR_COLOR_DOCUMENT: &str = "design/widgets/widget.disc-library.hdr-color.dzv3";

/// Embedded HDR and colour widget declaration for relocated single-file execution.
pub const HDR_COLOR_SOURCE: &str =
    include_str!("../design/widgets/widget.disc-library.hdr-color.dzv3");

/// The repository-relative path of the encoder telemetry declaration.
pub const ENCODER_TELEMETRY_DOCUMENT: &str =
    "design/widgets/widget.disc-library.encoder-telemetry.dzv3";

/// Embedded encoder telemetry widget declaration for relocated single-file execution.
pub const ENCODER_TELEMETRY_SOURCE: &str =
    include_str!("../design/widgets/widget.disc-library.encoder-telemetry.dzv3");

/// The command the colour widget's host answers to: it copies the reported
/// colour facts to the clipboard.
pub const HDR_COLOR_COMMANDS: [&str; 1] = ["copy_colour_report"];

/// The command the telemetry widget's host answers to: it works the encoder
/// negotiation out again against the hardware.
pub const ENCODER_TELEMETRY_COMMANDS: [&str; 1] = ["renegotiate_encoder"];

// ---------------------------------------------------------------------------
// The data contracts and state values the two widgets report
// ---------------------------------------------------------------------------

/// The contract the colour widget draws the declared colour description with.
const HDR_COLOUR_CONTRACT: &str = "codec.hdr_color.colour_description";

/// The contract the colour widget draws the declared light levels with.
const HDR_LIGHT_CONTRACT: &str = "codec.hdr_color.light_levels";

/// The contract the colour widget draws the range verdict with.
const HDR_VERDICT_CONTRACT: &str = "codec.hdr_color.verdict";

/// The contract the telemetry widget draws the encoder with.
const ENC_ENCODER_CONTRACT: &str = "codec.telemetry.encoder";

/// The contract the telemetry widget draws the rate settings with.
const ENC_RATE_CONTRACT: &str = "codec.telemetry.rate";

/// The contract the telemetry widget draws the group settings with.
const ENC_GROUPS_CONTRACT: &str = "codec.telemetry.groups";

/// The contract the telemetry widget draws the negotiation changes with.
const ENC_ADJUSTMENTS_CONTRACT: &str = "codec.telemetry.adjustments";

/// The contract the telemetry widget draws the measured rate with.
const ENC_MEASURED_CONTRACT: &str = "codec.telemetry.measured";

/// The data contracts the colour widget draws, in the order its nodes hold
/// them. The binding is the contract of record: a declaration that declares
/// or binds a contract outside this table is refused.
pub const HDR_COLOR_CONTRACTS: [&str; 3] = [
    HDR_COLOUR_CONTRACT,
    HDR_LIGHT_CONTRACT,
    HDR_VERDICT_CONTRACT,
];

/// The data contracts the telemetry widget draws, in the order its nodes hold
/// them. The binding is the contract of record: a declaration that declares
/// or binds a contract outside this table is refused.
pub const ENCODER_TELEMETRY_CONTRACTS: [&str; 5] = [
    ENC_ENCODER_CONTRACT,
    ENC_RATE_CONTRACT,
    ENC_GROUPS_CONTRACT,
    ENC_ADJUSTMENTS_CONTRACT,
    ENC_MEASURED_CONTRACT,
];

/// The state values the colour widget's status surface reports: the bitstream
/// declares no colour description, declares one, or declares high dynamic
/// range.
pub const HDR_COLOR_STATES: [&str; 3] = ["unreported", "declared", "high_dynamic_range"];

/// The state values the telemetry widget's status surface reports: the
/// encoder has not run, has run and been measured, the negotiation changed
/// what was asked, or the hardware rejects the picture.
pub const ENCODER_TELEMETRY_STATES: [&str; 4] = [
    "unmeasured",
    "measured",
    "adjusted",
    "rejected",
];

// ---------------------------------------------------------------------------
// The drawn value
// ---------------------------------------------------------------------------

/// One value a codec widget draws, bound to the data contract its widget node
/// declares. The declaration and the drawn value agree on the contract: a row
/// that carries no declared contract, or a declared contract that draws no
/// row, is a defect the binding refuses.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ReadoutRow {
    /// The data contract the row belongs to.
    pub contract: &'static str,
    /// The field of the contract the row reports.
    pub field: &'static str,
    /// The value the widget draws for the field.
    pub value: String,
}

// ---------------------------------------------------------------------------
// The colour report the HDR and colour widget draws
// ---------------------------------------------------------------------------

/// The light levels a bitstream declares for its high dynamic range pictures.
///
/// The carrying payload counts every luminance in units of one ten thousandth
/// of a nit, so the levels are converted to nits when they are read.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct LightLevels {
    /// The highest content light level of the picture, in nits.
    pub max_content_light_level_nits: u32,
    /// The highest average content light level of the picture, in nits.
    pub max_frame_average_light_level_nits: u32,
    /// The highest luminance the mastering display reaches, in nits.
    pub mastering_display_max_luminance_nits: u32,
    /// The lowest luminance the mastering display reaches, in nits.
    pub mastering_display_min_luminance_nits: u32,
}

impl LightLevels {
    /// The levels a declared high dynamic range payload carries.
    pub fn from_metadata(metadata: &HdrMetadata) -> LightLevels {
        LightLevels {
            max_content_light_level_nits: metadata.max_content_light_level_in_nits(),
            max_frame_average_light_level_nits: metadata.max_frame_average_light_level / 10_000,
            mastering_display_max_luminance_nits: metadata.max_display_mastering_luminance / 10_000,
            mastering_display_min_luminance_nits: metadata.min_display_mastering_luminance / 10_000,
        }
    }
}

/// The state the colour report draws on its status surface.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ColourReportState {
    /// The bitstream declares no colour description.
    Unreported,
    /// The bitstream declares a colour description and the transfer is a
    /// standard range one.
    Declared,
    /// The bitstream declares a colour description and the transfer is a high
    /// dynamic range one at ten bits or more.
    HighDynamicRange,
}

impl ColourReportState {
    /// The state value the widget's state surface draws for this state.
    pub fn state_value(&self) -> &'static str {
        match self {
            Self::Unreported => "unreported",
            Self::Declared => "declared",
            Self::HighDynamicRange => "high_dynamic_range",
        }
    }
}

/// The colour and high dynamic range facts a bitstream declares for its
/// pictures.
///
/// The report carries what the bitstream states and nothing the bitstream
/// does not state: a picture that declares no colour description is reported
/// as declaring none, and the high dynamic range verdict follows the product's
/// own rule — a high dynamic range transfer at ten bits or more.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ColourReport {
    /// The colour description the bitstream declares, when it declares one.
    pub colour: Option<ColourDescription>,
    /// The luma bit depth the bitstream declares.
    pub bit_depth: u32,
    /// The light levels the bitstream declares, when it declares them.
    pub light_levels: Option<LightLevels>,
}

impl ColourReport {
    /// The report of what an HEVC stream declares.
    pub fn from_hevc_stream(stream: &HevcStream) -> ColourReport {
        match &stream.sequence_parameter_set {
            Some(set) => ColourReport {
                colour: set.colour,
                bit_depth: set.bit_depth_luma,
                light_levels: stream.hdr.as_ref().map(LightLevels::from_metadata),
            },
            None => ColourReport::default(),
        }
    }

    /// The report of what an AV1 stream declares.
    pub fn from_av1_stream(stream: &Av1Stream) -> ColourReport {
        match &stream.sequence_header {
            Some(header) => ColourReport {
                colour: header.colour,
                bit_depth: u32::from(header.bit_depth),
                light_levels: stream.hdr.as_ref().map(LightLevels::from_metadata),
            },
            None => ColourReport::default(),
        }
    }

    /// Whether the pictures are high dynamic range, by the product's own rule:
    /// a high dynamic range transfer at ten bits or more.
    pub fn is_high_dynamic_range(&self) -> bool {
        self.bit_depth >= 10
            && self
                .colour
                .as_ref()
                .is_some_and(ColourDescription::is_high_dynamic_range)
    }

    /// The state the widget's status surface draws for this report.
    pub fn state(&self) -> ColourReportState {
        match (self.colour, self.is_high_dynamic_range()) {
            (None, _) => ColourReportState::Unreported,
            (Some(_), true) => ColourReportState::HighDynamicRange,
            (Some(_), false) => ColourReportState::Declared,
        }
    }

    /// The range verdict the widget draws for the declared colour facts.
    fn range_label(&self) -> &'static str {
        match self.state() {
            ColourReportState::Unreported => "not declared",
            ColourReportState::Declared => "standard dynamic range",
            ColourReportState::HighDynamicRange => "high dynamic range",
        }
    }

    /// The transfer family the widget draws for the declared colour facts.
    fn transfer_family_label(&self) -> &'static str {
        match self.colour {
            Some(colour) if matches!(colour.transfer_characteristics, 16 | 19) => {
                "perceptual quantization"
            }
            Some(colour) if matches!(colour.transfer_characteristics, 18 | 20) => {
                "hybrid log-gamma"
            }
            _ => "not declared",
        }
    }

    /// The rows the colour widget draws, one per declared fact, each bound to
    /// the data contract its widget node declares.
    pub fn rows(&self) -> Vec<ReadoutRow> {
        let mut rows = Vec::new();
        match self.colour {
            Some(colour) => {
                rows.push(ReadoutRow {
                    contract: HDR_COLOUR_CONTRACT,
                    field: "primaries",
                    value: colour.primaries_name().to_owned(),
                });
                rows.push(ReadoutRow {
                    contract: HDR_COLOUR_CONTRACT,
                    field: "transfer",
                    value: colour.transfer_name().to_owned(),
                });
                rows.push(ReadoutRow {
                    contract: HDR_COLOUR_CONTRACT,
                    field: "matrix",
                    value: colour.matrix_name().to_owned(),
                });
                let signal_range = if colour.full_range { "full" } else { "limited" };
                rows.push(ReadoutRow {
                    contract: HDR_COLOUR_CONTRACT,
                    field: "signal_range",
                    value: signal_range.to_owned(),
                });
            }
            None => rows.push(ReadoutRow {
                contract: HDR_COLOUR_CONTRACT,
                field: "colour",
                value: "not declared".to_owned(),
            }),
        }
        let bit_depth = if self.bit_depth == 0 {
            "not declared".to_owned()
        } else {
            format!("{} bits", self.bit_depth)
        };
        rows.push(ReadoutRow {
            contract: HDR_COLOUR_CONTRACT,
            field: "bit_depth",
            value: bit_depth,
        });
        match self.light_levels {
            Some(levels) => {
                rows.push(ReadoutRow {
                    contract: HDR_LIGHT_CONTRACT,
                    field: "max_content_light_level",
                    value: format!("{} nits", levels.max_content_light_level_nits),
                });
                rows.push(ReadoutRow {
                    contract: HDR_LIGHT_CONTRACT,
                    field: "max_frame_average_light_level",
                    value: format!("{} nits", levels.max_frame_average_light_level_nits),
                });
                rows.push(ReadoutRow {
                    contract: HDR_LIGHT_CONTRACT,
                    field: "mastering_display_max_luminance",
                    value: format!("{} nits", levels.mastering_display_max_luminance_nits),
                });
                rows.push(ReadoutRow {
                    contract: HDR_LIGHT_CONTRACT,
                    field: "mastering_display_min_luminance",
                    value: format!("{} nits", levels.mastering_display_min_luminance_nits),
                });
            }
            None => rows.push(ReadoutRow {
                contract: HDR_LIGHT_CONTRACT,
                field: "light_levels",
                value: "not declared".to_owned(),
            }),
        }
        rows.push(ReadoutRow {
            contract: HDR_VERDICT_CONTRACT,
            field: "dynamic_range",
            value: self.range_label().to_owned(),
        });
        rows.push(ReadoutRow {
            contract: HDR_VERDICT_CONTRACT,
            field: "transfer_family",
            value: self.transfer_family_label().to_owned(),
        });
        rows
    }
}

// ---------------------------------------------------------------------------
// The encoder telemetry the telemetry widget draws
// ---------------------------------------------------------------------------

/// The state the encoder telemetry draws on its status surface.
///
/// The states form a ladder, and the worst state the telemetry carries wins:
/// a picture the hardware rejects outranks every change the negotiation made,
/// and a change outranks a measured run.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EncoderTelemetryState {
    /// The encoder has not been negotiated or run.
    Unmeasured,
    /// The encoder ran and its rate control state was measured.
    Measured,
    /// The negotiation had to change what was asked.
    Adjusted,
    /// The hardware encoder does not take the picture.
    Rejected,
}

impl EncoderTelemetryState {
    /// The state value the widget's state surface draws for this state.
    pub fn state_value(&self) -> &'static str {
        match self {
            Self::Unmeasured => "unmeasured",
            Self::Measured => "measured",
            Self::Adjusted => "adjusted",
            Self::Rejected => "rejected",
        }
    }
}

/// What the encoder was asked to do, what it will do and the rate it measured.
///
/// The telemetry carries what the negotiation settled on and nothing else:
/// the encoder family, the rate and group settings, every change the
/// negotiation had to make and whether the hardware path is attempted. The
/// measured fields stay empty until an encoder run reports them.
#[derive(Clone, Debug, PartialEq)]
pub struct EncoderTelemetry {
    /// The encoder family the platform drives.
    pub platform: EncoderPlatform,
    /// Whether the hardware encoder takes the picture.
    pub accepted: bool,
    /// Whether the hardware path is attempted for this picture.
    pub hardware_attempted: bool,
    /// The rate settings the encoder will run with.
    pub rate: RateProfile,
    /// The group of pictures settings the encoder will run with.
    pub gop: GopProfile,
    /// Every change the negotiation had to make.
    pub adjustments: Vec<Adjustment>,
    /// The quantizer the rate control settled at, when a run has been measured.
    pub measured_quantizer: Option<u8>,
    /// The target rate the rate control aims at, when a run has been measured.
    pub measured_target_kbps: Option<u32>,
}

impl EncoderTelemetry {
    /// The telemetry an encode plan settles on.
    pub fn from_plan(plan: &EncodePlan) -> EncoderTelemetry {
        let profile = plan.profile();
        EncoderTelemetry {
            platform: profile.platform,
            accepted: profile.accepted,
            hardware_attempted: plan.attempts().iter().any(|attempt| attempt.hardware),
            rate: profile.rate,
            gop: profile.gop,
            adjustments: profile.adjustments.clone(),
            measured_quantizer: None,
            measured_target_kbps: None,
        }
    }

    /// Record the rate control state an encoder run measured.
    pub fn record_measurement(&mut self, controller: &RateController) {
        self.measured_quantizer = Some(controller.quantizer());
        self.measured_target_kbps = Some(controller.target_bitrate_kbps());
    }

    /// The state the widget's status surface draws for this telemetry.
    pub fn state(&self) -> EncoderTelemetryState {
        if !self.accepted {
            EncoderTelemetryState::Rejected
        } else if !self.adjustments.is_empty() {
            EncoderTelemetryState::Adjusted
        } else if self.measured_quantizer.is_some() {
            EncoderTelemetryState::Measured
        } else {
            EncoderTelemetryState::Unmeasured
        }
    }

    /// The rate control mode label the telemetry draws.
    fn rate_control_label(mode: RateControlMode) -> &'static str {
        match mode {
            RateControlMode::ConstantBitrate => "constant bitrate",
            RateControlMode::VariableBitrate => "variable bitrate",
            RateControlMode::ConstantQuality => "constant quality",
            RateControlMode::ConstantQuantizer => "constant quantizer",
        }
    }

    /// The rows the telemetry widget draws, one per settled setting, each
    /// bound to the data contract its widget node declares.
    pub fn rows(&self) -> Vec<ReadoutRow> {
        let mut rows = Vec::new();
        let encoder = self.platform.label();
        rows.push(ReadoutRow {
            contract: ENC_ENCODER_CONTRACT,
            field: "encoder",
            value: encoder.to_owned(),
        });
        let hardware_path = if self.hardware_attempted {
            "attempted"
        } else {
            "not attempted"
        };
        rows.push(ReadoutRow {
            contract: ENC_ENCODER_CONTRACT,
            field: "hardware_path",
            value: hardware_path.to_owned(),
        });
        let accepted = if self.accepted { "accepted" } else { "rejected" };
        rows.push(ReadoutRow {
            contract: ENC_ENCODER_CONTRACT,
            field: "accepted",
            value: accepted.to_owned(),
        });
        rows.push(ReadoutRow {
            contract: ENC_RATE_CONTRACT,
            field: "rate_control",
            value: Self::rate_control_label(self.rate.mode).to_owned(),
        });
        rows.push(ReadoutRow {
            contract: ENC_RATE_CONTRACT,
            field: "target_rate",
            value: format!("{} kb/s", self.rate.target_bitrate_kbps),
        });
        rows.push(ReadoutRow {
            contract: ENC_RATE_CONTRACT,
            field: "maximum_rate",
            value: format!("{} kb/s", self.rate.max_bitrate_kbps),
        });
        rows.push(ReadoutRow {
            contract: ENC_RATE_CONTRACT,
            field: "buffer",
            value: format!("{} kb", self.rate.buffer_size_kbits),
        });
        rows.push(ReadoutRow {
            contract: ENC_RATE_CONTRACT,
            field: "quantizer_range",
            value: format!(
                "{}-{}",
                self.rate.min_quantizer, self.rate.max_quantizer
            ),
        });
        rows.push(ReadoutRow {
            contract: ENC_GROUPS_CONTRACT,
            field: "b_frames",
            value: self.gop.max_b_frames.to_string(),
        });
        rows.push(ReadoutRow {
            contract: ENC_GROUPS_CONTRACT,
            field: "reference_frames",
            value: self.gop.reference_frames.to_string(),
        });
        let keyframe_interval = if self.gop.keyframe_interval_frames == 0 {
            "not stated".to_owned()
        } else {
            format!("{} frames", self.gop.keyframe_interval_frames)
        };
        rows.push(ReadoutRow {
            contract: ENC_GROUPS_CONTRACT,
            field: "keyframe_interval",
            value: keyframe_interval,
        });
        for adjustment in &self.adjustments {
            let (field, description) = adjustment_row(adjustment);
            rows.push(ReadoutRow {
                contract: ENC_ADJUSTMENTS_CONTRACT,
                field,
                value: description,
            });
        }
        match self.measured_quantizer {
            Some(quantizer) => rows.push(ReadoutRow {
                contract: ENC_MEASURED_CONTRACT,
                field: "quantizer",
                value: quantizer.to_string(),
            }),
            None => rows.push(ReadoutRow {
                contract: ENC_MEASURED_CONTRACT,
                field: "quantizer",
                value: "not measured".to_owned(),
            }),
        }
        match self.measured_target_kbps {
            Some(target) => rows.push(ReadoutRow {
                contract: ENC_MEASURED_CONTRACT,
                field: "target_rate",
                value: format!("{target} kb/s"),
            }),
            None => rows.push(ReadoutRow {
                contract: ENC_MEASURED_CONTRACT,
                field: "target_rate",
                value: "not measured".to_owned(),
            }),
        }
        rows
    }
}

/// The row one negotiation change draws: the field it changed and what it was
/// changed to.
fn adjustment_row(adjustment: &Adjustment) -> (&'static str, String) {
    match adjustment {
        Adjustment::PictureTooWide { asked, allowed } => (
            "picture_width",
            format!("lowered from {asked} to {allowed} pixels"),
        ),
        Adjustment::PictureTooTall { asked, allowed } => (
            "picture_height",
            format!("lowered from {asked} to {allowed} pixels"),
        ),
        Adjustment::PictureRateTooFast { asked, allowed } => (
            "picture_rate",
            format!("lowered from {asked} to {allowed} frames a second"),
        ),
        Adjustment::RateControlMode { asked, allowed } => (
            "rate_control",
            format!(
                "{} in place of {}",
                EncoderTelemetry::rate_control_label(*allowed),
                EncoderTelemetry::rate_control_label(*asked)
            ),
        ),
        Adjustment::BFrames { asked, allowed } => (
            "b_frames",
            format!("lowered from {asked} to {allowed}"),
        ),
        Adjustment::ReferenceFrames { asked, allowed } => (
            "reference_frames",
            format!("lowered from {asked} to {allowed}"),
        ),
        Adjustment::KeyframeInterval { asked } => (
            "keyframe_interval",
            format!("dropped the {asked}-frame interval"),
        ),
        Adjustment::ColourRange => (
            "colour_range",
            "narrowed to the limited range".to_owned(),
        ),
        Adjustment::ColourDescription => (
            "colour_description",
            "the family does not carry one".to_owned(),
        ),
        Adjustment::QuantizerRange { asked, allowed } => (
            "quantizer_range",
            format!(
                "narrowed from {}-{} to {}-{}",
                asked.0, asked.1, allowed.0, allowed.1
            ),
        ),
    }
}

// ---------------------------------------------------------------------------
// The drawn views
// ---------------------------------------------------------------------------

/// The rows of a widget as the host draws them: every row carries the contract
/// its widget node declares.
fn rows_json(rows: &[ReadoutRow]) -> Value {
    rows.iter()
        .map(|row| {
            json!({
                "contract": row.contract,
                "field": row.field,
                "value": row.value,
            })
        })
        .collect::<Vec<_>>()
        .into()
}

/// The colour report as the host draws it: the state of the report and its
/// rows.
pub fn colour_report_json(report: &ColourReport) -> Value {
    json!({
        "state": report.state().state_value(),
        "rows": rows_json(&report.rows()),
    })
}

/// The encoder telemetry as the host draws it: the state of the telemetry and
/// its rows.
pub fn encoder_telemetry_json(telemetry: &EncoderTelemetry) -> Value {
    json!({
        "state": telemetry.state().state_value(),
        "rows": rows_json(&telemetry.rows()),
    })
}

// ---------------------------------------------------------------------------
// The codec bounds of the two declarations
// ---------------------------------------------------------------------------

/// The data contracts the binding reports for a codec widget.
fn contracts_for(widget_id: &str) -> Result<&'static [&'static str], BindingError> {
    match widget_id {
        HDR_COLOR_WIDGET => Ok(&HDR_COLOR_CONTRACTS),
        ENCODER_TELEMETRY_WIDGET => Ok(&ENCODER_TELEMETRY_CONTRACTS),
        _ => Err(BindingError::Field {
            field: "id".to_owned(),
            message: format!("{widget_id:?} is not a codec widget the binding reports"),
        }),
    }
}

/// The state values the binding reports for a codec widget.
fn states_for(widget_id: &str) -> Result<&'static [&'static str], BindingError> {
    match widget_id {
        HDR_COLOR_WIDGET => Ok(&HDR_COLOR_STATES),
        ENCODER_TELEMETRY_WIDGET => Ok(&ENCODER_TELEMETRY_STATES),
        _ => Err(BindingError::Field {
            field: "id".to_owned(),
            message: format!("{widget_id:?} is not a codec widget the binding reports"),
        }),
    }
}

/// Validate the codec bounds of a declaration: the data contracts it declares
/// and binds are exactly the contracts the binding reports, every reported
/// contract is bound by a node, and the state matrix is exactly the states the
/// binding reports.
pub fn validate_codec_bounds(document: &Value, widget_id: &str) -> Result<(), BindingError> {
    let contracts = contracts_for(widget_id)?;
    let states = states_for(widget_id)?;

    let declared = document
        .get("capabilities")
        .and_then(|capabilities| capabilities.get("data_contracts"))
        .and_then(|value| value.as_array())
        .ok_or_else(|| BindingError::Field {
            field: "capabilities.data_contracts".to_owned(),
            message: "missing or not an array".to_owned(),
        })?;
    let mut declared_set: BTreeSet<&str> = BTreeSet::new();
    for entry in declared {
        let text = entry.as_str().ok_or_else(|| BindingError::Field {
            field: "capabilities.data_contracts".to_owned(),
            message: "an entry is not a string".to_owned(),
        })?;
        if !declared_set.insert(text) {
            return Err(BindingError::Field {
                field: "capabilities.data_contracts".to_owned(),
                message: format!("contract {text:?} is declared more than once"),
            });
        }
    }
    let table_set: BTreeSet<&str> = contracts.iter().copied().collect();
    if declared_set != table_set {
        return Err(BindingError::Field {
            field: "capabilities.data_contracts".to_owned(),
            message: format!(
                "declared {:?}, the binding reports {:?}",
                declared_set, table_set
            ),
        });
    }

    let tree = document.get("object_tree").ok_or_else(|| BindingError::Field {
        field: "object_tree".to_owned(),
        message: "missing".to_owned(),
    })?;
    let mut bound: BTreeSet<&str> = BTreeSet::new();
    fn walk<'a>(node: &'a Value, bound: &mut BTreeSet<&'a str>) -> Result<(), BindingError> {
        if let Some(contract) = node
            .get("properties")
            .and_then(|properties| properties.get("data_contract"))
            .and_then(|value| value.as_str())
        {
            bound.insert(contract);
        }
        if let Some(children) = node.get("children").and_then(|children| children.as_array()) {
            for child in children {
                walk(child, bound)?;
            }
        }
        Ok(())
    }
    walk(tree, &mut bound)?;
    if bound != declared_set {
        return Err(BindingError::Field {
            field: "object_tree.properties.data_contract".to_owned(),
            message: format!(
                "bound {:?}, declared {:?}: a contract no node binds, or a node bound to no \
                 declared contract",
                bound, declared_set
            ),
        });
    }

    let matrix = document
        .get("state_matrix")
        .and_then(|value| value.as_array())
        .ok_or_else(|| BindingError::Field {
            field: "state_matrix".to_owned(),
            message: "missing or not an array".to_owned(),
        })?;
    let mut matrix_set: BTreeSet<&str> = BTreeSet::new();
    for entry in matrix {
        let text = entry.as_str().ok_or_else(|| BindingError::Field {
            field: "state_matrix".to_owned(),
            message: "an entry is not a string".to_owned(),
        })?;
        matrix_set.insert(text);
    }
    let state_set: BTreeSet<&str> = states.iter().copied().collect();
    if matrix_set != state_set {
        return Err(BindingError::Field {
            field: "state_matrix".to_owned(),
            message: format!("declared {:?}, the binding reports {:?}", matrix_set, state_set),
        });
    }
    Ok(())
}

/// Validate the shipped HDR and colour declaration: the library binding's
/// rules and the codec bounds of this binding.
pub fn validate_hdr_color(document: &Value) -> Result<(), BindingError> {
    validate_declaration(document, HDR_COLOR_WIDGET, &HDR_COLOR_COMMANDS)?;
    validate_codec_bounds(document, HDR_COLOR_WIDGET)
}

/// Validate the shipped encoder telemetry declaration: the library binding's
/// rules and the codec bounds of this binding.
pub fn validate_encoder_telemetry(document: &Value) -> Result<(), BindingError> {
    validate_declaration(document, ENCODER_TELEMETRY_WIDGET, &ENCODER_TELEMETRY_COMMANDS)?;
    validate_codec_bounds(document, ENCODER_TELEMETRY_WIDGET)
}

fn resolve_codec_document_path(relative: &str) -> Option<std::path::PathBuf> {
    let mut roots = Vec::new();
    let exe_opt = std::env::current_exe().ok();
    if let Some(ref exe) = exe_opt {
        if let Some(dir) = exe.parent() {
            roots.push(dir.to_path_buf());
            if let Some(parent) = dir.parent() {
                roots.push(parent.join("share").join("disc-library"));
            }
        }
    }
    if let Ok(cwd) = std::env::current_dir() {
        if !roots.iter().any(|existing| existing == &cwd) {
            roots.push(cwd);
        }
    }
    let manifest = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let in_build_tree = exe_opt.as_ref().is_some_and(|exe| {
        exe.starts_with(&manifest)
            || std::fs::canonicalize(exe)
                .ok()
                .zip(std::fs::canonicalize(&manifest).ok())
                .is_some_and(|(ce, cm)| ce.starts_with(&cm))
    });
    if in_build_tree && !roots.iter().any(|existing| existing == &manifest) {
        roots.push(manifest);
    }
    let rel = std::path::Path::new(relative);
    for root in roots {
        let candidate = root.join(rel);
        if std::fs::symlink_metadata(&candidate).is_ok() {
            return Some(candidate);
        }
    }
    None
}

fn parse_and_validate_codec_widget(
    label: &str,
    text: &str,
    validator: fn(&Value) -> Result<(), BindingError>,
) -> Result<Value, BindingError> {
    let document: Value = serde_json::from_str(text)
        .map_err(|error| BindingError::Parse(format!("{label}: {error}")))?;
    validator(&document)?;
    Ok(document)
}

fn load_shipped_codec_widget(
    document_path: &str,
    embedded_source: &'static str,
    validator: fn(&Value) -> Result<(), BindingError>,
) -> Result<Value, BindingError> {
    match resolve_codec_document_path(document_path) {
        Some(path) => {
            let text = std::fs::read_to_string(&path).map_err(|error| {
                BindingError::Parse(format!("{} could not be read: {error}", path.display()))
            })?;
            parse_and_validate_codec_widget(&path.display().to_string(), &text, validator)
        }
        None => parse_and_validate_codec_widget(document_path, embedded_source, validator),
    }
}

/// Validate both shipped codec declarations (preferring on-disk files when a
/// `design/` tree is shipped beside the binary, and falling back to embedded
/// compile-time declarations for standalone relocated binaries).
pub fn validate_shipped_codec_declarations() -> Result<(), BindingError> {
    load_shipped_codec_widget(HDR_COLOR_DOCUMENT, HDR_COLOR_SOURCE, validate_hdr_color)?;
    load_shipped_codec_widget(
        ENCODER_TELEMETRY_DOCUMENT,
        ENCODER_TELEMETRY_SOURCE,
        validate_encoder_telemetry,
    )?;
    Ok(())
}

// ---------------------------------------------------------------------------
// The operation surface
// ---------------------------------------------------------------------------

/// The picture the measurement encoder codes: small enough that the run
/// stays fast, even enough for the encoder's own block grid, and given to
/// the encoder at the rate the negotiation settled on.
const MEASUREMENT_WIDTH: u32 = 128;
const MEASUREMENT_HEIGHT: u32 = 96;
const MEASUREMENT_FRAMES: u32 = 8;

const CODEC_WIDGETS_FIELDS: [&str; 9] = [
    "stream",
    "commands",
    "codec",
    "hardware",
    "quality",
    "width",
    "height",
    "frame_rate",
    "bitrate_kbps",
];

const CODEC_WIDGET_COMMAND_FIELDS: [&str; 2] = ["widget", "command"];

/// Convert a measured byte count across `frames` pictures at `frame_rate`
/// pictures per second into rounded kilobits per second (1 kbps = 1,000 bps).
pub fn bitrate_kbps_from_bytes(bytes: u64, frames: u32, frame_rate: u32) -> Result<u32, String> {
    if frames == 0 || frame_rate == 0 {
        return Err("the measurement run produced no rate".to_string());
    }
    let total_bits_per_sec_num = u128::from(bytes)
        .saturating_mul(8)
        .saturating_mul(u128::from(frame_rate));
    let kbps_denom = u128::from(frames).saturating_mul(1000);
    let kbps = (total_bits_per_sec_num + kbps_denom / 2) / kbps_denom;
    u32::try_from(kbps).map_err(|_| "the measured bitrate overflows 32 bits".to_string())
}

/// Run the product's own encoder over a small deterministic picture and
/// return the rate the run measured, in kilobits a second, with the total
/// bytes the run produced.
fn measure_encoder_rate(
    tuning: &crate::hw_encoder_tuning::TuningInput,
    target_bitrate_kbps: u32,
) -> Result<(u32, u64), String> {
    use crate::media_pipeline::compute::ComputeTopology;
    use crate::media_pipeline::h264::RealH264Encoder;
    use crate::media_pipeline::types::MemoryPolicy;
    let width = MEASUREMENT_WIDTH as usize;
    let height = MEASUREMENT_HEIGHT as usize;
    let frame_rate = tuning.format.rate().max(1);
    let topology = ComputeTopology::discover(MemoryPolicy::Standard, false);
    let mut encoder = RealH264Encoder::new(width, height, frame_rate, target_bitrate_kbps);
    let mut bytes = 0u64;
    for frame in 0..MEASUREMENT_FRAMES {
        // A deterministic moving pattern: every frame differs from the one
        // before it, so the encoder's inter prediction and its rate control
        // both do real work.
        let luma = (0..width * height)
            .map(|index| {
                let x = index % width;
                let y = index / width;
                ((x * 7 + y * 11 + frame as usize * 13) % 256) as u8
            })
            .collect::<Vec<u8>>();
        let chroma = vec![128u8; (width / 2) * (height / 2)];
        let pts_us = u64::from(frame) * 1_000_000 / u64::from(frame_rate);
        let (compressed, _) =
            encoder.encode_yuv420p(&topology, &luma, &chroma, &chroma, pts_us, frame == 0);
        bytes += compressed.avcc_sample.len() as u64;
    }
    let kbps = bitrate_kbps_from_bytes(bytes, MEASUREMENT_FRAMES, frame_rate)?;
    Ok((kbps, bytes))
}

/// The codec widget operation: the CLI and the serve bridge drive it to draw
/// both codec widgets from real data. The encoder telemetry widget is drawn
/// from a real encoder negotiation plus a real encoder measurement; the HDR
/// colour widget is drawn from a real HEVC or AV1 bitstream.
///
/// Every input field is optional:
/// * `stream` — the path of an HEVC or AV1 bitstream the colour widget
///   reports on. Without one the widget honestly reports that no bitstream
///   has been presented.
/// * `commands` — the widget commands to run: "renegotiate_encoder" on the
///   encoder telemetry widget and "copy_colour_report" on the HDR colour
///   widget. Each entry is an object carrying the command name and, at most,
///   the widget it belongs to.
/// * The delivery settings the negotiation works from are the same fields
///   the hardware encoder tuning operation reads: "codec", "hardware",
///   "quality", "width", "height", "frame_rate" and "bitrate_kbps", each
///   seeded from the saved delivery settings when omitted.
///
/// The caller supplies the saved delivery settings and the encoder families
/// the machine reports, so the module names no store and no platform path of
/// its own.
pub fn operation(
    input: &Value,
    saved: &crate::hw_encoder_tuning::SavedDelivery,
    families: &[CodecSupport],
) -> Result<Value, String> {
    // The wiring proof runs on every call: the declarations the widgets bind
    // must agree with the binding before a single row is drawn.
    validate_shipped_codec_declarations().map_err(|e| e.to_string())?;
    let map = input
        .as_object()
        .ok_or_else(|| "codec_widgets: expected a JSON object".to_owned())?;
    for key in map.keys() {
        if !CODEC_WIDGETS_FIELDS.contains(&key.as_str()) {
            return Err(format!("codec_widgets: unknown field {key:?}"));
        }
    }
    let stream_path = match map.get("stream") {
        None | Some(Value::Null) => None,
        Some(Value::String(s)) => {
            let trimmed = s.trim();
            if trimmed.is_empty() {
                None
            } else {
                Some(trimmed)
            }
        }
        Some(_) => return Err("stream must be a string".to_owned()),
    };
    let commands_list = match map.get("commands") {
        None | Some(Value::Null) => None,
        Some(Value::Array(items)) => Some(items),
        Some(_) => return Err("commands must be an array".to_owned()),
    };
    let tuning = crate::hw_encoder_tuning::read_tuning_input(input, saved)?;
    let negotiated = crate::hw_encoder_tuning::negotiate_tuning(&tuning, families)?;
    let mut telemetry = EncoderTelemetry::from_plan(&negotiated.plan);
    // The measured rate comes from a real run of the product's own encoder
    // over the measurement picture, at the rate the negotiation settled on.
    let (measured_bitrate_kbps, measured_bytes) =
        measure_encoder_rate(&tuning, telemetry.rate.target_bitrate_kbps)?;
    let ladder = QualityLadder::default();
    let model = RateModel::default();
    let mut controller = RateController::new(
        telemetry.rate.target_bitrate_kbps,
        model.quantizer_for_density(ladder.density(tuning.step, tuning.format)),
        telemetry.rate.min_quantizer,
        telemetry.rate.max_quantizer,
    );
    controller.update(measured_bitrate_kbps);
    telemetry.record_measurement(&controller);
    // The colour widget reports the bitstream the caller presented; without
    // one it honestly reports that nothing has been presented.
    let (report, stream) = match stream_path {
        None => (ColourReport::default(), Value::Null),
        Some(path) => {
            let data = std::fs::read(path).map_err(|e| format!("{path}: {e}"))?;
            if data.is_empty() {
                return Err(format!("{path}: the file carries no picture data"));
            }
            let (report, stream_info) = match parse_bitstream(&data)? {
                ParsedBitstream::Hevc(parsed) => (
                    ColourReport::from_hevc_stream(&parsed),
                    json!({ "path": path, "codec": "hevc", "bytes": data.len() }),
                ),
                ParsedBitstream::Av1(parsed) => {
                    let sequence_header = parsed.sequence_header.as_ref().map(|header| {
                        json!({
                            "profile": header.profile,
                            "profile_name": header.profile_name(),
                            "level_index": header.level_index,
                            "level": header.level_name(),
                            "tier": header.tier,
                            "bit_depth": header.bit_depth,
                            "monochrome": header.monochrome,
                            "chroma_subsampling_x": header.chroma_subsampling_x,
                            "chroma_subsampling_y": header.chroma_subsampling_y,
                            "chroma_sample_position": header.chroma_sample_position,
                            "width": header.width,
                            "height": header.height,
                            "frame_rate": header.frame_rate.map(|(numerator, denominator)| json!({
                                "numerator": numerator,
                                "denominator": denominator,
                            })),
                            "film_grain_params_present": header.film_grain_params_present,
                            "colour": header.colour.as_ref().map(|c| json!({
                                "primaries": c.primaries,
                                "transfer_characteristics": c.transfer_characteristics,
                                "matrix_coefficients": c.matrix_coefficients,
                                "full_range": c.full_range,
                            })),
                            "high_dynamic_range": header.is_high_dynamic_range(),
                        })
                    });
                    (
                        ColourReport::from_av1_stream(&parsed),
                        json!({
                            "path": path,
                            "codec": "av1",
                            "bytes": data.len(),
                            "units": parsed.units.len(),
                            "sequence_header": sequence_header,
                        }),
                    )
                }
            };
            (report, stream_info)
        }
    };
    let mut outcomes = Vec::new();
    if let Some(commands) = commands_list {
        for command in commands {
            let object = command
                .as_object()
                .ok_or_else(|| format!("the command is not an object: {command}"))?;
            for key in object.keys() {
                if !CODEC_WIDGET_COMMAND_FIELDS.contains(&key.as_str()) {
                    return Err(format!("codec_widgets: unknown command field {key:?}"));
                }
            }
            let name = match object.get("command") {
                Some(Value::String(s)) => s.as_str(),
                None | Some(Value::Null) => {
                    return Err("the command carries no command name".to_owned())
                }
                Some(_) => return Err("command must be a string".to_owned()),
            };
            let widget = match object.get("widget") {
                None | Some(Value::Null) => None,
                Some(Value::String(s)) => Some(s.as_str()),
                Some(_) => return Err("widget must be a string".to_owned()),
            };
            let outcome = match name {
                "renegotiate_encoder" => {
                    if !matches!(widget, None | Some(ENCODER_TELEMETRY_WIDGET)) {
                        return Err(format!(
                            "the codec widgets hold no widget named {widget:?}"
                        ));
                    }
                    json!({
                        "outcome": "encoder_renegotiated",
                        "command": name,
                        "state": telemetry.state().state_value(),
                    })
                }
                "copy_colour_report" => {
                    if !matches!(widget, None | Some(HDR_COLOR_WIDGET)) {
                        return Err(format!(
                            "the codec widgets hold no widget named {widget:?}"
                        ));
                    }
                    json!({
                        "outcome": "colour_report_copied",
                        "command": name,
                        "state": report.state().state_value(),
                        "rows": rows_json(&report.rows()),
                    })
                }
                other => {
                    return Err(format!(
                        "the codec widgets hold no command named {other:?}"
                    ))
                }
            };
            outcomes.push(outcome);
        }
    }
    Ok(json!({
        "operation": "codec_widgets",
        "state": {
            ENCODER_TELEMETRY_WIDGET: encoder_telemetry_json(&telemetry),
            HDR_COLOR_WIDGET: colour_report_json(&report),
        },
        "encoder": {
            "platform": EncoderPlatform::host().label(),
            "hardware_attempted": negotiated.codec.hardware,
            "hardware_accepted": negotiated.codec.hardware,
            "codec": negotiated.codec.codec.label(),
            "pixel_format": negotiated.codec.pixel_format.label(),
            "bit_depth": negotiated.codec.bit_depth,
            "rate_control": mode_label(negotiated.codec.rate_control),
            "lookahead_frames": negotiated.codec.lookahead_frames,
            "measured_encoder": "H.264",
            "measured_bitrate_kbps": measured_bitrate_kbps,
            "measured_bytes": measured_bytes,
            "measurement": {
                "width": MEASUREMENT_WIDTH,
                "height": MEASUREMENT_HEIGHT,
                "frames": MEASUREMENT_FRAMES,
            },
        },
        "stream": stream,
        "outcomes": outcomes,
    }))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dazzle_library_widgets::{
        action_commands, canonical_digest, focus_order, focusable_control_ids, load_widget,
        scan_user_text,
    };
    use crate::hevc_av1::{ProfileTierLevel, SequenceHeader, SequenceParameterSet};
    use crate::hw_encoder_tuning::{
        plan, HardwareCapabilities, PictureFormat, PlanRequest, RateStep,
    };
    use crate::layout_scaling::{NavKey, NavOutcome};

    fn hdr_color_document() -> Value {
        load_widget(HDR_COLOR_DOCUMENT).expect("the shipped colour declaration loads")
    }

    fn encoder_telemetry_document() -> Value {
        load_widget(ENCODER_TELEMETRY_DOCUMENT).expect("the shipped telemetry declaration loads")
    }

    /// Recompute the stored digest after a mutation, so the digest check
    /// passes and the test exercises the rule under test, not the digest.
    fn retampered(document: &mut Value) {
        let digest = canonical_digest(document);
        document["content_digest"] = Value::from(digest);
    }

    fn colour(primaries: u8, transfer: u8, matrix: u8, full_range: bool) -> ColourDescription {
        ColourDescription {
            primaries,
            transfer_characteristics: transfer,
            matrix_coefficients: matrix,
            full_range,
        }
    }

    fn sequence(bit_depth: u32, description: Option<ColourDescription>) -> SequenceParameterSet {
        SequenceParameterSet {
            id: 0,
            profile_tier_level: ProfileTierLevel::default(),
            chroma_format_idc: 1,
            separate_colour_plane: false,
            width: 1920,
            height: 1080,
            conformance_window: None,
            bit_depth_luma: bit_depth,
            bit_depth_chroma: bit_depth,
            colour: description,
        }
    }

    fn metadata(
        max_cll: u32,
        max_fall: u32,
        max_luminance: u32,
        min_luminance: u32,
    ) -> HdrMetadata {
        HdrMetadata {
            display_primaries: [(0, 0); 3],
            white_point: (0, 0),
            max_display_mastering_luminance: max_luminance,
            min_display_mastering_luminance: min_luminance,
            max_content_light_level: max_cll,
            max_frame_average_light_level: max_fall,
        }
    }

    fn hdr_stream(
        bit_depth: u32,
        description: Option<ColourDescription>,
        hdr: Option<HdrMetadata>,
    ) -> HevcStream {
        HevcStream {
            sequence_parameter_set: Some(sequence(bit_depth, description)),
            hdr,
            ..HevcStream::default()
        }
    }

    fn hardware_capabilities(modes: &'static [RateControlMode]) -> HardwareCapabilities {
        HardwareCapabilities {
            platform: EncoderPlatform::WindowsMediaFoundation,
            max_width: 4096,
            max_height: 2160,
            max_frames_per_second: 60,
            rate_control_modes: modes,
            max_b_frames: 3,
            max_reference_frames: 4,
            accepts_keyframe_interval: true,
            accepts_colour_description: true,
            accepts_full_range: true,
            min_quantizer: 0,
            max_quantizer: 51,
        }
    }

    fn hd_plan(platform: EncoderPlatform, capabilities: HardwareCapabilities) -> EncodePlan {
        plan(PlanRequest {
            platform,
            format: PictureFormat::new(1920, 1080, 24),
            step: RateStep::Standard,
            hardware_preferred: true,
            software_bitrate_kbps: 8000,
            capabilities: &capabilities,
        })
    }

    fn row_value<'a>(
        rows: &'a [ReadoutRow],
        contract: &str,
        field: &str,
    ) -> Option<&'a str> {
        rows.iter()
            .find(|row| row.contract == contract && row.field == field)
            .map(|row| row.value.as_str())
    }

    // -----------------------------------------------------------------------
    // The shipped declarations conform
    // -----------------------------------------------------------------------

    #[test]
    fn the_shipped_hdr_color_declaration_is_conformant() {
        assert_eq!(validate_hdr_color(&hdr_color_document()), Ok(()));
    }

    #[test]
    fn the_shipped_encoder_telemetry_declaration_is_conformant() {
        assert_eq!(validate_encoder_telemetry(&encoder_telemetry_document()), Ok(()));
    }

    #[test]
    fn both_shipped_declarations_validate_together() {
        assert_eq!(validate_shipped_codec_declarations(), Ok(()));
    }

    #[test]
    fn the_hdr_color_digest_detects_tampering() {
        let document = hdr_color_document();
        let stored = document["content_digest"]
            .as_str()
            .expect("the declaration stores a digest");
        assert_eq!(stored, canonical_digest(&document));

        let mut tampered = document.clone();
        tampered["title"] = Value::from("Colour and Range");
        assert_ne!(canonical_digest(&tampered), stored);
        let refused = validate_hdr_color(&tampered);
        assert!(matches!(refused, Err(BindingError::Digest { .. })));

        // The digest ignores the digest field itself.
        let mut no_digest = document.clone();
        no_digest
            .as_object_mut()
            .expect("the declaration is an object")
            .remove("content_digest");
        assert_eq!(canonical_digest(&no_digest), stored);
    }

    #[test]
    fn the_encoder_telemetry_digest_detects_tampering() {
        let document = encoder_telemetry_document();
        let stored = document["content_digest"]
            .as_str()
            .expect("the declaration stores a digest");
        assert_eq!(stored, canonical_digest(&document));

        let mut tampered = document.clone();
        tampered["title"] = Value::from("Encoder Report");
        assert_ne!(canonical_digest(&tampered), stored);
        let refused = validate_encoder_telemetry(&tampered);
        assert!(matches!(refused, Err(BindingError::Digest { .. })));
    }

    #[test]
    fn a_schema_other_than_two_is_refused() {
        let mut document = hdr_color_document();
        document["schema_version"] = Value::from(3u64);
        retampered(&mut document);
        let refused = validate_hdr_color(&document);
        assert!(
            matches!(refused, Err(BindingError::Field { ref field, .. }) if field == "schema_version"),
            "a declaration at another schema version is refused by its version: {refused:?}"
        );
    }

    #[test]
    fn a_foreign_widget_identity_is_refused() {
        let mut document = encoder_telemetry_document();
        document["id"] = Value::from(HDR_COLOR_WIDGET);
        retampered(&mut document);
        let refused = validate_encoder_telemetry(&document);
        assert!(
            matches!(refused, Err(BindingError::Field { .. })),
            "a declaration under another identity is refused: {refused:?}"
        );
    }

    #[test]
    fn a_slot_catalog_that_differs_from_the_product_table_is_refused() {
        let mut document = hdr_color_document();
        document["host_contract"]["slot_catalog"]["slots"] =
            json!(["content", "status", "actions"]);
        retampered(&mut document);
        let refused = validate_hdr_color(&document);
        assert!(
            matches!(refused, Err(BindingError::Slot { .. })),
            "a slot catalog outside the product table is refused: {refused:?}"
        );
    }

    // -----------------------------------------------------------------------
    // The codec bounds
    // -----------------------------------------------------------------------

    #[test]
    fn a_declared_contract_the_binding_does_not_report_is_refused() {
        let mut document = hdr_color_document();
        document["capabilities"]["data_contracts"] = json!([
            "codec.hdr_color.colour_description",
            "codec.hdr_color.light_levels",
        ]);
        retampered(&mut document);
        let refused = validate_hdr_color(&document);
        assert!(
            matches!(refused, Err(BindingError::Field { ref field, .. })
                if field == "capabilities.data_contracts"),
            "a contract outside the binding's table is refused: {refused:?}"
        );
    }

    #[test]
    fn a_contract_the_binding_reports_but_no_node_binds_is_refused() {
        let mut document = hdr_color_document();
        document["object_tree"]["children"][0]["children"][0]["properties"]
            .as_object_mut()
            .expect("the node carries properties")
            .remove("data_contract");
        retampered(&mut document);
        let refused = validate_hdr_color(&document);
        assert!(
            matches!(refused, Err(BindingError::Field { ref field, .. })
                if field == "object_tree.properties.data_contract"),
            "a reported contract no node binds is refused: {refused:?}"
        );
    }

    #[test]
    fn a_node_bound_to_an_undeclared_contract_is_refused() {
        let mut document = encoder_telemetry_document();
        document["object_tree"]["children"][0]["children"][0]["properties"]["data_contract"] =
            Value::from("codec.telemetry.unknown");
        retampered(&mut document);
        let refused = validate_encoder_telemetry(&document);
        assert!(
            matches!(refused, Err(BindingError::Field { .. })),
            "a node bound to a contract the binding does not report is refused: {refused:?}"
        );
    }

    #[test]
    fn a_state_the_binding_does_not_report_is_refused() {
        let mut document = encoder_telemetry_document();
        document["state_matrix"] = json!(["unmeasured", "measured", "adjusted"]);
        retampered(&mut document);
        let refused = validate_encoder_telemetry(&document);
        assert!(
            matches!(refused, Err(BindingError::Field { ref field, .. })
                if field == "state_matrix"),
            "a state outside the binding's table is refused: {refused:?}"
        );
    }

    #[test]
    fn the_status_surface_binds_a_reported_contract() {
        let colour_document = hdr_color_document();
        let status = &colour_document["object_tree"]["children"][1];
        assert_eq!(
            status["type"],
            Value::from("component.v3.feedback.state_surface")
        );
        let contract = status["properties"]["data_contract"]
            .as_str()
            .expect("the status surface binds a contract");
        assert!(
            HDR_COLOR_CONTRACTS.contains(&contract),
            "the colour status surface binds {contract:?}"
        );

        let telemetry_document = encoder_telemetry_document();
        let status = &telemetry_document["object_tree"]["children"][1];
        assert_eq!(
            status["type"],
            Value::from("component.v3.feedback.state_surface")
        );
        let contract = status["properties"]["data_contract"]
            .as_str()
            .expect("the status surface binds a contract");
        assert!(
            ENCODER_TELEMETRY_CONTRACTS.contains(&contract),
            "the telemetry status surface binds {contract:?}"
        );
    }

    #[test]
    fn each_widget_carries_its_own_action_command() {
        assert_eq!(
            action_commands(&hdr_color_document()),
            vec!["copy_colour_report".to_owned()]
        );
        assert_eq!(
            action_commands(&encoder_telemetry_document()),
            vec!["renegotiate_encoder".to_owned()]
        );
    }

    #[test]
    fn a_foreign_action_command_is_refused() {
        let mut document = hdr_color_document();
        document["object_tree"]["children"][2]["properties"]["command"] =
            Value::from("save_copy");
        retampered(&mut document);
        let refused = validate_declaration(&document, HDR_COLOR_WIDGET, &HDR_COLOR_COMMANDS);
        assert!(
            matches!(refused, Err(BindingError::Slot { .. })),
            "an action the binding does not report is refused: {refused:?}"
        );
    }

    // -----------------------------------------------------------------------
    // The neutral, versionless label rule
    // -----------------------------------------------------------------------

    #[test]
    fn the_drawn_user_text_is_neutral_and_versionless() {
        assert_eq!(scan_user_text(&hdr_color_document()), Ok(()));
        assert_eq!(scan_user_text(&encoder_telemetry_document()), Ok(()));
    }

    #[test]
    fn a_product_named_label_is_refused() {
        let mut document = hdr_color_document();
        document["object_tree"]["children"][0]["children"][0]["properties"]["label"] =
            Value::from("Dazzle Colour Panel");
        retampered(&mut document);
        let refused = validate_hdr_color(&document);
        assert!(
            matches!(refused, Err(BindingError::UserText { .. })),
            "a label carrying a product name is refused: {refused:?}"
        );
    }

    #[test]
    fn a_digit_bearing_label_is_refused() {
        let mut document = encoder_telemetry_document();
        document["object_tree"]["children"][0]["children"][0]["properties"]["label"] =
            Value::from("Encoder 2");
        retampered(&mut document);
        let refused = validate_encoder_telemetry(&document);
        assert!(
            matches!(refused, Err(BindingError::UserText { .. })),
            "a label carrying a digit is refused: {refused:?}"
        );
    }

    // -----------------------------------------------------------------------
    // The keyboard focus order
    // -----------------------------------------------------------------------

    #[test]
    fn the_colour_widget_focus_order_is_its_action() {
        let document = hdr_color_document();
        let ids = focusable_control_ids(&document);
        assert_eq!(
            ids,
            vec!["widget.disc-library.hdr-color.actions.copy_report".to_owned()]
        );
        let mut navigator = focus_order(&document);
        assert_eq!(navigator.count(), 1);
        assert_eq!(navigator.press(NavKey::Enter), NavOutcome::Activated(0));
        assert_eq!(navigator.press(NavKey::Tab), NavOutcome::Focused(0));
    }

    #[test]
    fn the_telemetry_widget_focus_order_is_its_action() {
        let document = encoder_telemetry_document();
        let ids = focusable_control_ids(&document);
        assert_eq!(
            ids,
            vec![
                "widget.disc-library.encoder-telemetry.actions.renegotiate".to_owned()
            ]
        );
        let mut navigator = focus_order(&document);
        assert_eq!(navigator.count(), 1);
        assert_eq!(navigator.press(NavKey::Enter), NavOutcome::Activated(0));
    }

    #[test]
    fn the_readouts_hold_no_focus() {
        for document in [hdr_color_document(), encoder_telemetry_document()] {
            let ids = focusable_control_ids(&document);
            assert_eq!(ids.len(), 1, "only the action of a report widget holds focus");
            assert!(
                ids[0].contains(".actions."),
                "a control outside the actions slot holds focus: {:?}",
                ids[0]
            );
        }
    }

    // -----------------------------------------------------------------------
    // The colour report
    // -----------------------------------------------------------------------

    #[test]
    fn a_standard_range_stream_is_reported_as_declared() {
        let report = ColourReport::from_hevc_stream(&hdr_stream(8, Some(colour(1, 1, 1, false)), None));
        assert_eq!(report.state(), ColourReportState::Declared);
        assert!(!report.is_high_dynamic_range());
        let rows = report.rows();
        assert_eq!(row_value(&rows, HDR_COLOUR_CONTRACT, "primaries"), Some("bt709"));
        assert_eq!(row_value(&rows, HDR_COLOUR_CONTRACT, "transfer"), Some("bt709"));
        assert_eq!(row_value(&rows, HDR_COLOUR_CONTRACT, "matrix"), Some("bt709"));
        assert_eq!(
            row_value(&rows, HDR_COLOUR_CONTRACT, "signal_range"),
            Some("limited")
        );
        assert_eq!(row_value(&rows, HDR_COLOUR_CONTRACT, "bit_depth"), Some("8 bits"));
        assert_eq!(
            row_value(&rows, HDR_LIGHT_CONTRACT, "light_levels"),
            Some("not declared")
        );
        assert_eq!(
            row_value(&rows, HDR_VERDICT_CONTRACT, "dynamic_range"),
            Some("standard dynamic range")
        );
        assert_eq!(
            row_value(&rows, HDR_VERDICT_CONTRACT, "transfer_family"),
            Some("not declared")
        );
    }

    #[test]
    fn a_ten_bit_pq_stream_is_reported_as_high_dynamic_range() {
        let report = ColourReport::from_hevc_stream(&hdr_stream(
            10,
            Some(colour(9, 16, 9, false)),
            Some(metadata(10_000_000, 4_000_000, 10_000_000, 5_000_000)),
        ));
        assert_eq!(report.state(), ColourReportState::HighDynamicRange);
        assert!(report.is_high_dynamic_range());
        let rows = report.rows();
        assert_eq!(
            row_value(&rows, HDR_VERDICT_CONTRACT, "dynamic_range"),
            Some("high dynamic range")
        );
        assert_eq!(
            row_value(&rows, HDR_VERDICT_CONTRACT, "transfer_family"),
            Some("perceptual quantization")
        );
        assert_eq!(
            row_value(&rows, HDR_LIGHT_CONTRACT, "max_content_light_level"),
            Some("1000 nits")
        );
        assert_eq!(
            row_value(&rows, HDR_LIGHT_CONTRACT, "max_frame_average_light_level"),
            Some("400 nits")
        );
        assert_eq!(
            row_value(&rows, HDR_LIGHT_CONTRACT, "mastering_display_max_luminance"),
            Some("1000 nits")
        );
        assert_eq!(
            row_value(&rows, HDR_LIGHT_CONTRACT, "mastering_display_min_luminance"),
            Some("500 nits")
        );
    }

    #[test]
    fn a_ten_bit_hlg_stream_is_reported_as_high_dynamic_range() {
        let report = ColourReport::from_hevc_stream(&hdr_stream(10, Some(colour(9, 18, 9, false)), None));
        assert_eq!(report.state(), ColourReportState::HighDynamicRange);
        let rows = report.rows();
        assert_eq!(
            row_value(&rows, HDR_VERDICT_CONTRACT, "transfer_family"),
            Some("hybrid log-gamma")
        );
    }

    #[test]
    fn an_eight_bit_hdr_transfer_is_not_high_dynamic_range() {
        let report = ColourReport::from_hevc_stream(&hdr_stream(8, Some(colour(9, 16, 9, false)), None));
        assert!(!report.is_high_dynamic_range());
        assert_eq!(report.state(), ColourReportState::Declared);
        let rows = report.rows();
        assert_eq!(
            row_value(&rows, HDR_VERDICT_CONTRACT, "dynamic_range"),
            Some("standard dynamic range")
        );
        assert_eq!(
            row_value(&rows, HDR_VERDICT_CONTRACT, "transfer_family"),
            Some("perceptual quantization")
        );
    }

    #[test]
    fn a_stream_that_declares_no_colour_is_unreported() {
        let report = ColourReport::from_hevc_stream(&hdr_stream(8, None, None));
        assert_eq!(report.state(), ColourReportState::Unreported);
        assert!(!report.is_high_dynamic_range());
        let rows = report.rows();
        assert_eq!(
            row_value(&rows, HDR_COLOUR_CONTRACT, "colour"),
            Some("not declared")
        );
        assert_eq!(
            row_value(&rows, HDR_COLOUR_CONTRACT, "bit_depth"),
            Some("8 bits")
        );
        assert_eq!(
            row_value(&rows, HDR_VERDICT_CONTRACT, "dynamic_range"),
            Some("not declared")
        );

        // A stream that carries no parameter set at all declares nothing.
        let empty = ColourReport::from_hevc_stream(&HevcStream::default());
        assert_eq!(empty.state(), ColourReportState::Unreported);
        let rows = empty.rows();
        assert_eq!(
            row_value(&rows, HDR_COLOUR_CONTRACT, "bit_depth"),
            Some("not declared")
        );
    }

    #[test]
    fn the_report_agrees_with_the_product_high_dynamic_range_rule() {
        let cases = [
            (8u32, colour(1, 1, 1, false)),
            (10, colour(1, 1, 1, false)),
            (8, colour(9, 16, 9, false)),
            (10, colour(9, 16, 9, false)),
            (10, colour(9, 18, 9, false)),
            (12, colour(9, 19, 9, true)),
            (10, colour(9, 20, 9, false)),
            (10, colour(1, 1, 1, true)),
        ];
        for (bit_depth, description) in cases {
            let set = sequence(bit_depth, Some(description));
            let report = ColourReport::from_hevc_stream(&HevcStream {
                sequence_parameter_set: Some(sequence(bit_depth, Some(description))),
                ..HevcStream::default()
            });
            assert_eq!(
                report.is_high_dynamic_range(),
                set.is_high_dynamic_range(),
                "the report and the product disagree at {bit_depth} bits, transfer {}",
                description.transfer_characteristics
            );
        }
    }

    #[test]
    fn light_levels_are_converted_from_the_payload_units() {
        let levels = LightLevels::from_metadata(&metadata(10_000_000, 4_000_000, 10_000_000, 5_000_000));
        assert_eq!(levels.max_content_light_level_nits, 1000);
        assert_eq!(levels.max_frame_average_light_level_nits, 400);
        assert_eq!(levels.mastering_display_max_luminance_nits, 1000);
        assert_eq!(levels.mastering_display_min_luminance_nits, 500);

        // The payload counts in units of one ten thousandth of a nit, and a
        // payload that declares nothing converts to nothing.
        let zero = LightLevels::from_metadata(&HdrMetadata::default());
        assert_eq!(zero, LightLevels::default());
    }

    #[test]
    fn a_stream_without_light_levels_reports_none() {
        let report = ColourReport::from_hevc_stream(&hdr_stream(10, Some(colour(9, 16, 9, false)), None));
        assert_eq!(report.light_levels, None);
        let rows = report.rows();
        assert_eq!(
            row_value(&rows, HDR_LIGHT_CONTRACT, "light_levels"),
            Some("not declared")
        );
    }

    #[test]
    fn the_hevc_stream_report_reads_the_stream() {
        let description = colour(9, 16, 9, false);
        let payload = metadata(10_000_000, 4_000_000, 10_000_000, 5_000_000);
        let stream = hdr_stream(10, Some(description), Some(payload));
        let report = ColourReport::from_hevc_stream(&stream);
        assert_eq!(report.colour, Some(description));
        assert_eq!(report.bit_depth, 10);
        assert_eq!(report.light_levels, Some(LightLevels::from_metadata(&payload)));
    }

    #[test]
    fn the_av1_stream_report_reads_the_stream() {
        let description = colour(9, 16, 9, false);
        let payload = metadata(10_000_000, 4_000_000, 10_000_000, 5_000_000);
        let header = SequenceHeader {
            profile: 0,
            level_index: 0,
            tier: 0,
            bit_depth: 10,
            monochrome: false,
            chroma_subsampling_x: true,
            chroma_subsampling_y: true,
            chroma_sample_position: 0,
            colour: Some(description),
            width: 1920,
            height: 1080,
            frame_rate: None,
            film_grain_params_present: false,
        };
        let stream = Av1Stream {
            sequence_header: Some(header),
            hdr: Some(payload),
            ..Av1Stream::default()
        };
        let report = ColourReport::from_av1_stream(&stream);
        assert_eq!(report.colour, Some(description));
        assert_eq!(report.bit_depth, 10);
        assert_eq!(report.state(), ColourReportState::HighDynamicRange);
        assert_eq!(report.light_levels, Some(LightLevels::from_metadata(&payload)));

        // A stream that carries no sequence header declares nothing.
        let empty = ColourReport::from_av1_stream(&Av1Stream::default());
        assert_eq!(empty.state(), ColourReportState::Unreported);
    }

    #[test]
    fn the_colour_rows_carry_the_declared_contracts() {
        let report = ColourReport::from_hevc_stream(&hdr_stream(
            10,
            Some(colour(9, 16, 9, false)),
            Some(metadata(10_000_000, 4_000_000, 10_000_000, 5_000_000)),
        ));
        let rows = report.rows();
        let mut seen: BTreeSet<&str> = BTreeSet::new();
        for row in &rows {
            assert!(
                HDR_COLOR_CONTRACTS.contains(&row.contract),
                "the row {:?} carries a contract the widget does not declare",
                row.field
            );
            seen.insert(row.contract);
        }
        for contract in HDR_COLOR_CONTRACTS {
            assert!(
                seen.contains(contract),
                "the contract {contract:?} draws no row"
            );
        }
    }

    #[test]
    fn the_colour_report_json_carries_the_state_and_rows() {
        let report = ColourReport::from_hevc_stream(&hdr_stream(10, Some(colour(9, 16, 9, false)), None));
        let view = colour_report_json(&report);
        assert_eq!(view["state"], Value::from("high_dynamic_range"));
        let rows = view["rows"].as_array().expect("the view carries rows");
        assert!(!rows.is_empty());
        for row in rows {
            assert!(row.get("contract").is_some(), "a drawn row carries no contract");
            assert!(row.get("field").is_some(), "a drawn row carries no field");
            assert!(row.get("value").is_some(), "a drawn row carries no value");
        }
    }

    // -----------------------------------------------------------------------
    // The encoder telemetry
    // -----------------------------------------------------------------------

    #[test]
    fn a_capable_family_is_reported_as_unmeasured() {
        let plan = hd_plan(
            EncoderPlatform::WindowsMediaFoundation,
            hardware_capabilities(&[
                RateControlMode::VariableBitrate,
                RateControlMode::ConstantBitrate,
            ]),
        );
        let telemetry = EncoderTelemetry::from_plan(&plan);
        assert!(telemetry.accepted);
        assert!(telemetry.adjustments.is_empty());
        assert_eq!(telemetry.state(), EncoderTelemetryState::Unmeasured);
        assert!(telemetry.hardware_attempted);
        let rows = telemetry.rows();
        assert_eq!(
            row_value(&rows, ENC_ENCODER_CONTRACT, "encoder"),
            Some("Windows hardware encoder")
        );
        assert_eq!(
            row_value(&rows, ENC_ENCODER_CONTRACT, "hardware_path"),
            Some("attempted")
        );
        assert_eq!(
            row_value(&rows, ENC_ENCODER_CONTRACT, "accepted"),
            Some("accepted")
        );
    }

    #[test]
    fn a_picture_too_wide_is_reported_as_rejected() {
        let capabilities = HardwareCapabilities {
            max_width: 1920,
            ..hardware_capabilities(&[RateControlMode::VariableBitrate])
        };
        let plan = plan(PlanRequest {
            platform: EncoderPlatform::WindowsMediaFoundation,
            format: PictureFormat::new(3840, 2160, 24),
            step: RateStep::Standard,
            hardware_preferred: true,
            software_bitrate_kbps: 8000,
            capabilities: &capabilities,
        });
        let telemetry = EncoderTelemetry::from_plan(&plan);
        assert!(!telemetry.accepted);
        assert!(!telemetry.hardware_attempted);
        assert_eq!(telemetry.state(), EncoderTelemetryState::Rejected);
        let rows = telemetry.rows();
        assert_eq!(
            row_value(&rows, ENC_ENCODER_CONTRACT, "accepted"),
            Some("rejected")
        );
        assert_eq!(
            row_value(&rows, ENC_ENCODER_CONTRACT, "hardware_path"),
            Some("not attempted")
        );
    }

    #[test]
    fn a_forced_mode_change_is_reported_as_adjusted() {
        let plan = hd_plan(
            EncoderPlatform::WindowsMediaFoundation,
            hardware_capabilities(&[RateControlMode::ConstantBitrate]),
        );
        let telemetry = EncoderTelemetry::from_plan(&plan);
        assert!(telemetry.accepted);
        assert_eq!(telemetry.adjustments.len(), 1);
        assert!(matches!(
            &telemetry.adjustments[0],
            Adjustment::RateControlMode {
                asked: RateControlMode::VariableBitrate,
                allowed: RateControlMode::ConstantBitrate,
            }
        ));
        assert_eq!(telemetry.state(), EncoderTelemetryState::Adjusted);
        let rows = telemetry.rows();
        assert_eq!(
            row_value(&rows, ENC_RATE_CONTRACT, "rate_control"),
            Some("constant bitrate")
        );
        assert_eq!(
            row_value(&rows, ENC_ADJUSTMENTS_CONTRACT, "rate_control"),
            Some("constant bitrate in place of variable bitrate")
        );
    }

    #[test]
    fn a_measurement_moves_the_state_to_measured() {
        let plan = hd_plan(
            EncoderPlatform::WindowsMediaFoundation,
            hardware_capabilities(&[RateControlMode::VariableBitrate]),
        );
        let mut telemetry = EncoderTelemetry::from_plan(&plan);
        assert_eq!(telemetry.state(), EncoderTelemetryState::Unmeasured);
        assert_eq!(
            row_value(&telemetry.rows(), ENC_MEASURED_CONTRACT, "quantizer"),
            Some("not measured")
        );
        telemetry.record_measurement(&RateController::new(8000, 26, 10, 51));
        assert_eq!(telemetry.state(), EncoderTelemetryState::Measured);
        let rows = telemetry.rows();
        assert_eq!(row_value(&rows, ENC_MEASURED_CONTRACT, "quantizer"), Some("26"));
        assert_eq!(
            row_value(&rows, ENC_MEASURED_CONTRACT, "target_rate"),
            Some("8000 kb/s")
        );
    }

    #[test]
    fn the_state_ladder_reports_the_worst_state_first() {
        // A picture the hardware rejects outranks every change it carries.
        let rejected_plan = hd_plan(
            EncoderPlatform::WindowsMediaFoundation,
            HardwareCapabilities {
                max_width: 1280,
                ..hardware_capabilities(&[RateControlMode::ConstantBitrate])
            },
        );
        let rejected = EncoderTelemetry::from_plan(&rejected_plan);
        assert!(!rejected.accepted);
        assert!(!rejected.adjustments.is_empty());
        assert_eq!(rejected.state(), EncoderTelemetryState::Rejected);

        // A change outranks a measured run.
        let adjusted_plan = hd_plan(
            EncoderPlatform::WindowsMediaFoundation,
            hardware_capabilities(&[RateControlMode::ConstantBitrate]),
        );
        let mut adjusted = EncoderTelemetry::from_plan(&adjusted_plan);
        assert!(!adjusted.adjustments.is_empty());
        assert_eq!(adjusted.state(), EncoderTelemetryState::Adjusted);
        adjusted.record_measurement(&RateController::new(8000, 26, 10, 51));
        assert_eq!(adjusted.state(), EncoderTelemetryState::Adjusted);
    }

    #[test]
    fn every_adjustment_kind_reports_a_row() {
        let adjustments = [
            Adjustment::PictureTooWide {
                asked: 3840,
                allowed: 1920,
            },
            Adjustment::PictureTooTall {
                asked: 4320,
                allowed: 2160,
            },
            Adjustment::PictureRateTooFast {
                asked: 120,
                allowed: 60,
            },
            Adjustment::RateControlMode {
                asked: RateControlMode::VariableBitrate,
                allowed: RateControlMode::ConstantBitrate,
            },
            Adjustment::BFrames { asked: 3, allowed: 1 },
            Adjustment::ReferenceFrames { asked: 4, allowed: 2 },
            Adjustment::KeyframeInterval { asked: 48 },
            Adjustment::ColourRange,
            Adjustment::ColourDescription,
            Adjustment::QuantizerRange {
                asked: (10, 51),
                allowed: (16, 48),
            },
        ];
        for adjustment in &adjustments {
            let (field, description) = adjustment_row(adjustment);
            assert!(!field.is_empty(), "{adjustment:?} reports no field");
            assert!(
                !description.is_empty(),
                "{adjustment:?} reports no description"
            );
        }

        // And every kind lands in the adjustments contract.
        let baseline = hd_plan(
            EncoderPlatform::WindowsMediaFoundation,
            hardware_capabilities(&[RateControlMode::VariableBitrate]),
        );
        let mut telemetry = EncoderTelemetry::from_plan(&baseline);
        telemetry.adjustments = adjustments.iter().cloned().collect();
        let rows = telemetry.rows();
        let adjustment_rows: Vec<&ReadoutRow> = rows
            .iter()
            .filter(|row| row.contract == ENC_ADJUSTMENTS_CONTRACT)
            .collect();
        assert_eq!(adjustment_rows.len(), adjustments.len());
    }

    #[test]
    fn the_telemetry_rows_carry_the_declared_contracts() {
        // A family that offers no variable bitrate carries a change, so every
        // declared contract draws a row. A family with nothing to change
        // draws the adjustments contract as its empty state instead.
        let plan = hd_plan(
            EncoderPlatform::WindowsMediaFoundation,
            hardware_capabilities(&[RateControlMode::ConstantBitrate]),
        );
        let telemetry = EncoderTelemetry::from_plan(&plan);
        assert!(!telemetry.adjustments.is_empty());
        let rows = telemetry.rows();
        let mut seen: BTreeSet<&str> = BTreeSet::new();
        for row in &rows {
            assert!(
                ENCODER_TELEMETRY_CONTRACTS.contains(&row.contract),
                "the row {:?} carries a contract the widget does not declare",
                row.field
            );
            seen.insert(row.contract);
        }
        for contract in ENCODER_TELEMETRY_CONTRACTS {
            assert!(
                seen.contains(contract),
                "the contract {contract:?} draws no row"
            );
        }
    }

    #[test]
    fn the_telemetry_json_carries_the_state_and_rows() {
        let plan = hd_plan(
            EncoderPlatform::WindowsMediaFoundation,
            hardware_capabilities(&[RateControlMode::VariableBitrate]),
        );
        let telemetry = EncoderTelemetry::from_plan(&plan);
        let view = encoder_telemetry_json(&telemetry);
        assert_eq!(view["state"], Value::from("unmeasured"));
        let rows = view["rows"].as_array().expect("the view carries rows");
        assert!(!rows.is_empty());
        for row in rows {
            assert!(row.get("contract").is_some(), "a drawn row carries no contract");
            assert!(row.get("field").is_some(), "a drawn row carries no field");
            assert!(row.get("value").is_some(), "a drawn row carries no value");
        }
    }

    #[test]
    fn the_linux_path_attempts_no_hardware_encoder() {
        let plan = hd_plan(
            EncoderPlatform::LinuxVaapi,
            HardwareCapabilities {
                platform: EncoderPlatform::LinuxVaapi,
                ..hardware_capabilities(&[RateControlMode::VariableBitrate])
            },
        );
        let telemetry = EncoderTelemetry::from_plan(&plan);
        assert!(telemetry.accepted);
        assert!(!telemetry.hardware_attempted);
        let rows = telemetry.rows();
        assert_eq!(
            row_value(&rows, ENC_ENCODER_CONTRACT, "encoder"),
            Some("Linux hardware encoder")
        );
        assert_eq!(
            row_value(&rows, ENC_ENCODER_CONTRACT, "hardware_path"),
            Some("not attempted")
        );
    }

    // -----------------------------------------------------------------------
    // The binding's own bounds
    // -----------------------------------------------------------------------

    #[test]
    fn the_action_constants_match_the_shipped_declarations() {
        assert_eq!(
            HDR_COLOR_COMMANDS.to_vec(),
            action_commands(&hdr_color_document())
        );
        assert_eq!(
            ENCODER_TELEMETRY_COMMANDS.to_vec(),
            action_commands(&encoder_telemetry_document())
        );
    }

    #[test]
    fn bitrate_kbps_converts_bytes_and_frames_accurately() {
        // 14,680 bytes * 8 bits/byte = 117,440 bits over 8 frames @ 25 fps (0.32 s)
        // = 367,000 bits/s = 367 kbps (1 kbps = 1,000 bps).
        assert_eq!(bitrate_kbps_from_bytes(14_680, 8, 25), Ok(367));
        // 146,800 bytes over 8 frames @ 25 fps = 3,670,000 bits/s = 3,670 kbps.
        assert_eq!(bitrate_kbps_from_bytes(146_800, 8, 25), Ok(3_670));
        // Zero frames or zero frame rate is rejected cleanly.
        assert!(bitrate_kbps_from_bytes(14_680, 0, 25).is_err());
        assert!(bitrate_kbps_from_bytes(14_680, 8, 0).is_err());
    }

    #[test]
    fn codec_widgets_operation_rejects_malformed_json_fields_and_types() {
        let saved = crate::hw_encoder_tuning::SavedDelivery {
            output_height: 1080,
            bitrate_kbps: 6000,
        };
        let families = [CodecSupport::baseline()];
        for bad in [
            json!({"bogus_field": 1}),
            json!({"stream": 123}),
            json!({"stream": true}),
            json!({"commands": 123}),
            json!({"commands": [{"widget": 123, "command": "renegotiate_encoder"}]}),
            json!({"commands": [{"command": "renegotiate_encoder", "extra": 1}]}),
            json!({"codec": true}),
            json!({"hardware": "yes"}),
            json!({"width": "bad"}),
            json!({"width": 0, "height": 0}),
        ] {
            assert!(
                operation(&bad, &saved, &families).is_err(),
                "expected error for {bad}"
            );
        }
    }

    #[test]
    fn the_binding_needs_no_unsafe_and_starts_no_program() {
        let source = include_str!("dazzle_codec_widgets.rs");
        // The production half of the module: everything before the test
        // module, which is where the words this test looks for also appear.
        let production = source
            .split("#[cfg(test)]")
            .next()
            .expect("the module carries a test module");
        let mut code_lines = 0;
        for (number, line) in production.lines().enumerate() {
            let trimmed = line.trim_start();
            if trimmed.starts_with("//") {
                continue;
            }
            code_lines += 1;
            assert!(
                !trimmed.contains("unsafe"),
                "line {} of the binding holds unsafe code: {trimmed:?}",
                number + 1
            );
            assert!(
                !trimmed.contains("std::process"),
                "line {} of the binding starts a program: {trimmed:?}",
                number +  1
            );
            assert!(
                !trimmed.contains("Command::new"),
                "line {} of the binding starts a program: {trimmed:?}",
                number + 1
            );
        }
        assert!(code_lines > 100, "the scan covered the module");
        // The control: the word the scan looks for does occur in the file, in
        // a comment, so a scan that found nothing at all would pass vacuously.
        assert!(source.contains("unsafe"));
    }
}