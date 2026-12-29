//! Rust binding for the DTS core decoder widget declaration
//! (`design/widgets/widget.disc-library.dts-decoder.dzv3`).
//!
//! Validates the shipped `.dzv3` declaration against `slot_catalog.widget`
//! schema version 2, checks every bound data contract and state surface
//! value, and produces live contract-bound readout rows from the `dts_decode`
//! operation.

use std::collections::BTreeSet;

use serde_json::{json, Value};

use crate::library_widgets::{validate_declaration, BindingError};
use crate::media_pipeline::dts::DtsPlaybackConfig;

/// Identity of the DTS core decoder widget declaration.
pub const DTS_WIDGET_ID: &str = "widget.disc-library.dts-decoder";

/// Repository-relative path of the DTS core decoder widget declaration.
pub const DTS_WIDGET_DOCUMENT: &str = "design/widgets/widget.disc-library.dts-decoder.dzv3";

/// Embedded `.dzv3` widget declaration for single-binary execution.
pub const DTS_WIDGET_SOURCE: &str =
    include_str!("../design/widgets/widget.disc-library.dts-decoder.dzv3");

/// Action commands declared on the widget's action buttons, in keyboard focus order.
pub const DTS_WIDGET_COMMANDS: [&str; 2] = ["probe_stream", "decode_stream"];

/// Data contract for the layout of the core stream.
pub const CONTRACT_CORE_STREAM: &str = "codec.dts.core_stream";
/// Data contract for the sound the core stream carries.
pub const CONTRACT_DECODED_SOUND: &str = "codec.dts.decoded_sound";
/// Data contract for the extension profile of the stream.
pub const CONTRACT_EXTENSION: &str = "codec.dts.extension";

/// Every data contract bound by the DTS core decoder widget.
pub const DTS_WIDGET_CONTRACTS: [&str; 3] = [
    CONTRACT_CORE_STREAM,
    CONTRACT_DECODED_SOUND,
    CONTRACT_EXTENSION,
];

/// Every state value reported on the widget's status surface.
pub const DTS_WIDGET_STATES: [&str; 4] = ["undecoded", "decoded", "passthrough", "unavailable"];

/// Maps a declared widget action command from `widget.disc-library.dts-decoder.dzv3`
/// to its user-facing button label.
pub fn command_label(command: &str) -> Option<&'static str> {
    match command {
        "probe_stream" => Some("Probe Stream"),
        "decode_stream" => Some("Decode Stream"),
        _ => None,
    }
}

/// Maps a declared widget action command to the corresponding `dts_decode`
/// operation action executed by the runtime engine.
pub fn command_to_operation_action(command: &str) -> Option<&'static str> {
    match command {
        "probe_stream" => Some("inspect"),
        "decode_stream" => Some("decode"),
        _ => None,
    }
}

/// One contract-bound readout row drawn by the widget.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DtsWidgetRow {
    /// The data contract the row belongs to.
    pub contract: &'static str,
    /// The field of the contract the row reports.
    pub field: &'static str,
    /// The value the widget draws for the field.
    pub value: String,
}

/// Complete live view derived from a `dts_decode` operation response.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DtsWidgetView {
    /// The state the status surface draws.
    pub state: &'static str,
    /// The contract-bound rows the widget draws.
    pub rows: Vec<DtsWidgetRow>,
}

impl DtsWidgetView {
    /// Derives an `"unavailable"` widget view from a truthful runtime error.
    pub fn from_error(err: &str) -> Self {
        Self {
            state: "unavailable",
            rows: vec![
                DtsWidgetRow {
                    contract: CONTRACT_CORE_STREAM,
                    field: "status",
                    value: "unreadable".to_owned(),
                },
                DtsWidgetRow {
                    contract: CONTRACT_DECODED_SOUND,
                    field: "status",
                    value: "unknown".to_owned(),
                },
                DtsWidgetRow {
                    contract: CONTRACT_EXTENSION,
                    field: "error",
                    value: err.to_owned(),
                },
            ],
        }
    }

    /// Derives the readout the widget shows before a stream was read.
    pub fn from_config(config: &DtsPlaybackConfig) -> Self {
        Self {
            state: "undecoded",
            rows: vec![
                DtsWidgetRow {
                    contract: CONTRACT_CORE_STREAM,
                    field: "mode",
                    value: config.mode.name().to_owned(),
                },
                DtsWidgetRow {
                    contract: CONTRACT_DECODED_SOUND,
                    field: "channels",
                    value: if config.channels == 0 {
                        "the arrangement of the stream".to_owned()
                    } else {
                        config.channels.to_string()
                    },
                },
                DtsWidgetRow {
                    contract: CONTRACT_EXTENSION,
                    field: "status",
                    value: "no stream was read".to_owned(),
                },
            ],
        }
    }

    /// Converts a `dts_decode` operation JSON response (`status`, `inspect` or
    /// `decode`) into a contract-bound widget view spanning all three declared
    /// contracts.
    pub fn from_operation_json(response: &Value) -> Self {
        match response["action"].as_str().unwrap_or("") {
            "inspect" => Self::from_inspect_json(response),
            "decode" => Self::from_decode_json(response),
            "status" => Self::from_status_json(response),
            _ => Self::from_error("the dts_decode response names no known action"),
        }
    }

    /// Converts the `inspect` response into contract-bound widget rows.
    pub fn from_inspect_json(info: &Value) -> Self {
        let speakers = info["speakers"]
            .as_array()
            .map(|list| {
                list.iter()
                    .filter_map(Value::as_str)
                    .collect::<Vec<_>>()
                    .join(", ")
            })
            .unwrap_or_default();
        let rows = vec![
            DtsWidgetRow {
                contract: CONTRACT_CORE_STREAM,
                field: "sample_rate",
                value: format!("{} Hz", info["sample_rate"].as_u64().unwrap_or(0)),
            },
            DtsWidgetRow {
                contract: CONTRACT_CORE_STREAM,
                field: "arrangement",
                value: format!(
                    "{} channels ({})",
                    info["channels"].as_u64().unwrap_or(0),
                    speakers
                ),
            },
            DtsWidgetRow {
                contract: CONTRACT_CORE_STREAM,
                field: "frames",
                value: format!(
                    "{} frame(s) of {} block(s)",
                    info["frames"].as_u64().unwrap_or(0),
                    info["blocks"].as_u64().unwrap_or(0)
                ),
            },
            DtsWidgetRow {
                contract: CONTRACT_EXTENSION,
                field: "extension",
                value: info["extension"].as_str().unwrap_or("none").to_owned(),
            },
            DtsWidgetRow {
                contract: CONTRACT_EXTENSION,
                field: "note",
                value: info["note"].as_str().unwrap_or("").to_owned(),
            },
        ];
        Self {
            state: "undecoded",
            rows,
        }
    }

    /// Converts the `decode` response into contract-bound widget rows.
    pub fn from_decode_json(info: &Value) -> Self {
        let passthrough = info["mode"].as_str() == Some("passthrough");
        let speakers = info["speakers"]
            .as_array()
            .map(|list| {
                list.iter()
                    .filter_map(Value::as_str)
                    .collect::<Vec<_>>()
                    .join(", ")
            })
            .unwrap_or_default();
        let mut rows = vec![
            DtsWidgetRow {
                contract: CONTRACT_CORE_STREAM,
                field: "sample_rate",
                value: format!("{} Hz", info["sample_rate"].as_u64().unwrap_or(0)),
            },
            DtsWidgetRow {
                contract: CONTRACT_CORE_STREAM,
                field: "arrangement",
                value: format!(
                    "{} channels ({})",
                    info["channels"].as_u64().unwrap_or(0),
                    speakers
                ),
            },
        ];
        if passthrough {
            rows.push(DtsWidgetRow {
                contract: CONTRACT_DECODED_SOUND,
                field: "status",
                value: "the stream was passed through".to_owned(),
            });
        } else {
            rows.push(DtsWidgetRow {
                contract: CONTRACT_DECODED_SOUND,
                field: "samples",
                value: info["samples"].as_u64().unwrap_or(0).to_string(),
            });
            rows.push(DtsWidgetRow {
                contract: CONTRACT_DECODED_SOUND,
                field: "peak",
                value: info["peak"].as_i64().unwrap_or(0).to_string(),
            });
            if let Some(output) = info.get("output").and_then(Value::as_str) {
                rows.push(DtsWidgetRow {
                    contract: CONTRACT_DECODED_SOUND,
                    field: "output",
                    value: output.to_owned(),
                });
            }
        }
        rows.push(DtsWidgetRow {
            contract: CONTRACT_EXTENSION,
            field: "extension",
            value: info["extension"].as_str().unwrap_or("none").to_owned(),
        });
        rows.push(DtsWidgetRow {
            contract: CONTRACT_EXTENSION,
            field: "note",
            value: info["note"].as_str().unwrap_or("").to_owned(),
        });
        Self {
            state: if passthrough { "passthrough" } else { "decoded" },
            rows,
        }
    }

    /// Converts the `status` response into contract-bound widget rows.
    pub fn from_status_json(info: &Value) -> Self {
        let rows = vec![
            DtsWidgetRow {
                contract: CONTRACT_CORE_STREAM,
                field: "decodes",
                value: info["decodes"].as_str().unwrap_or("").to_owned(),
            },
            DtsWidgetRow {
                contract: CONTRACT_CORE_STREAM,
                field: "does_not_decode",
                value: info["does_not_decode"].as_str().unwrap_or("").to_owned(),
            },
            DtsWidgetRow {
                contract: CONTRACT_DECODED_SOUND,
                field: "modes",
                value: info["modes"]
                    .as_array()
                    .map(|list| {
                        list.iter()
                            .filter_map(Value::as_str)
                            .collect::<Vec<_>>()
                            .join(", ")
                    })
                    .unwrap_or_default(),
            },
            DtsWidgetRow {
                contract: CONTRACT_EXTENSION,
                field: "note",
                value: info["note"].as_str().unwrap_or("").to_owned(),
            },
        ];
        Self {
            state: "undecoded",
            rows,
        }
    }

    /// Formats the contract-bound widget view into human-readable lines for the Operations panel.
    pub fn render_lines(&self) -> Vec<String> {
        let mut lines = Vec::with_capacity(self.rows.len() + 1);
        lines.push(format!("State: {}", self.state));
        for row in &self.rows {
            let section = match row.contract {
                CONTRACT_CORE_STREAM => "Core Stream",
                CONTRACT_DECODED_SOUND => "Decoded Sound",
                CONTRACT_EXTENSION => "Extension",
                other => other,
            };
            lines.push(format!("  [{section}] {}: {}", row.field, row.value));
        }
        lines
    }

    /// Serializes the widget view to JSON for RPC/UI binding inspection.
    #[allow(dead_code)]
    pub fn to_json(&self) -> Value {
        json!({
            "widget_id": DTS_WIDGET_ID,
            "state": self.state,
            "rows": self.rows.iter().map(|row| json!({
                "contract": row.contract,
                "field": row.field,
                "value": row.value
            })).collect::<Vec<_>>()
        })
    }
}

/// Validates the shipped `widget.disc-library.dts-decoder.dzv3` declaration
/// against `library_widgets::validate_declaration` plus this binding's exact
/// contracts and state matrix.
pub fn validate_shipped_declaration() -> Result<Value, BindingError> {
    let document: Value = serde_json::from_str(DTS_WIDGET_SOURCE)
        .map_err(|e| BindingError::Parse(format!("{DTS_WIDGET_DOCUMENT}: {e}")))?;
    validate_declaration(&document, DTS_WIDGET_ID, &DTS_WIDGET_COMMANDS)?;

    let declared_contracts: BTreeSet<&str> = document
        .pointer("/capabilities/data_contracts")
        .and_then(Value::as_array)
        .map(|arr| arr.iter().filter_map(Value::as_str).collect())
        .unwrap_or_default();
    let expected_contracts: BTreeSet<&str> = DTS_WIDGET_CONTRACTS.into_iter().collect();
    if declared_contracts != expected_contracts {
        return Err(BindingError::Field {
            field: "capabilities.data_contracts".to_owned(),
            message: format!(
                "declared {declared_contracts:?}, expected {expected_contracts:?}"
            ),
        });
    }

    let declared_states: BTreeSet<&str> = document
        .get("state_matrix")
        .and_then(Value::as_array)
        .map(|arr| arr.iter().filter_map(Value::as_str).collect())
        .unwrap_or_default();
    let expected_states: BTreeSet<&str> = DTS_WIDGET_STATES.into_iter().collect();
    if declared_states != expected_states {
        return Err(BindingError::Field {
            field: "state_matrix".to_owned(),
            message: format!("declared {declared_states:?}, expected {expected_states:?}"),
        });
    }

    Ok(document)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shipped_dts_dzv3_declaration_conforms() {
        let doc = validate_shipped_declaration()
            .expect("widget.disc-library.dts-decoder.dzv3 must validate cleanly");
        assert_eq!(doc["id"], DTS_WIDGET_ID);
    }

    #[test]
    fn every_declared_command_maps_to_an_operation_action() {
        for command in DTS_WIDGET_COMMANDS {
            assert!(command_label(command).is_some());
            assert!(command_to_operation_action(command).is_some());
        }
        assert!(command_label("probe_stream").is_some());
        assert!(command_to_operation_action("probe_stream") == Some("inspect"));
        assert!(command_to_operation_action("decode_stream") == Some("decode"));
        assert!(command_to_operation_action("nothing").is_none());
    }

    #[test]
    fn the_inspect_response_binds_every_contract() {
        let view = DtsWidgetView::from_operation_json(&json!({
            "action": "inspect",
            "frames": 12,
            "sample_rate": 48_000,
            "channels": 6,
            "speakers": ["L", "R", "C", "Lfe", "Ls", "Rs"],
            "blocks": 32,
            "extension": "none",
            "note": "The stream carries no extension",
        }));
        assert_eq!(view.state, "undecoded");
        let contracts: BTreeSet<&str> = view.rows.iter().map(|row| row.contract).collect();
        assert!(contracts.contains(CONTRACT_CORE_STREAM));
        assert!(contracts.contains(CONTRACT_EXTENSION));
    }

    #[test]
    fn the_decode_response_reports_the_decoded_sound() {
        let view = DtsWidgetView::from_operation_json(&json!({
            "action": "decode",
            "mode": "decode",
            "sample_rate": 48_000,
            "channels": 6,
            "speakers": ["L", "R", "C", "Lfe", "Ls", "Rs"],
            "samples": 24_064,
            "peak": 6031,
            "output": "/tmp/out.wav",
            "extension": "none",
            "note": "The stream carries no extension",
        }));
        assert_eq!(view.state, "decoded");
        let peak = view
            .rows
            .iter()
            .find(|row| row.field == "peak")
            .expect("the peak row");
        assert_eq!(peak.value, "6031");
    }

    #[test]
    fn a_passthrough_decode_reports_no_decoded_sound() {
        let view = DtsWidgetView::from_operation_json(&json!({
            "action": "decode",
            "mode": "passthrough",
            "sample_rate": 48_000,
            "channels": 6,
            "extension": "none",
            "note": "The stream was passed through unchanged",
        }));
        assert_eq!(view.state, "passthrough");
        assert!(!view
            .rows
            .iter()
            .any(|row| row.contract == CONTRACT_DECODED_SOUND && row.field == "samples"));
    }

    #[test]
    fn an_error_reports_the_unavailable_state() {
        let view = DtsWidgetView::from_error("the source cannot be read");
        assert_eq!(view.state, "unavailable");
        assert!(view.rows.iter().any(|row| row.value.contains("cannot be read")));
    }
}
