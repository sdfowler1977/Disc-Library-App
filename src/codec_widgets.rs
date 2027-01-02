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

use crate::library_widgets::{validate_declaration, BindingError};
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
pub const HDR_COLOR_DOCUMENT: &str = "src/ui_assets/widgets/widget.disc-library.hdr-color.dzv3";

/// Embedded HDR and colour widget declaration for relocated single-file execution.
pub const HDR_COLOR_SOURCE: &str =
    include_str!("ui_assets/widgets/widget.disc-library.hdr-color.dzv3");

/// The repository-relative path of the encoder telemetry declaration.
pub const ENCODER_TELEMETRY_DOCUMENT: &str =
    "src/ui_assets/widgets/widget.disc-library.encoder-telemetry.dzv3";

/// Embedded encoder telemetry widget declaration for relocated single-file execution.
pub const ENCODER_TELEMETRY_SOURCE: &str =
    include_str!("ui_assets/widgets/widget.disc-library.encoder-telemetry.dzv3");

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
    /// Chroma subsampling geometry (`4:0:0`, `4:2:0`, `4:2:2`, `4:4:4`) when declared.
    pub chroma_format: Option<&'static str>,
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
                chroma_format: Some(set.chroma_format_label()),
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
                chroma_format: Some(header.chroma_format_label()),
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
        if let Some(chroma) = self.chroma_format {
            rows.push(ReadoutRow {
                contract: HDR_COLOUR_CONTRACT,
                field: "chroma_format",
                value: chroma.to_owned(),
            });
        }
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
            RateControlMode::VariableBitrateTwoPass => "variable bitrate 2-pass",
            RateControlMode::ConstantRateFactor => "constant rate factor",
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
    resolve_codec_document_path(document_path)
        .and_then(|path| std::fs::read_to_string(path).ok())
        .and_then(|text| parse_and_validate_codec_widget(document_path, &text, validator).ok())
        .map_or_else(|| parse_and_validate_codec_widget(document_path, embedded_source, validator), Ok)
}

/// Validate the compiled codec declarations for this widget operation.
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
    use crate::media_pipeline::h264::RealH264Encoder;
    let width = MEASUREMENT_WIDTH as usize;
    let height = MEASUREMENT_HEIGHT as usize;
    let frame_rate = tuning.format.rate().max(1);
    let topology = crate::media_pipeline::active_topology(crate::overrides::accelerators_enabled());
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
                            "chroma_format": header.chroma_format_label(),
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
