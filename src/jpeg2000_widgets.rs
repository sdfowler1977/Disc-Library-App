//! Rust binding for the JPEG 2000 & Motion JPEG 2000 codec widget declaration
//! (`design/widgets/widget.disc-library.jpeg2000-codec.dzv3`).
//!
//! Validates the shipped `.dzv3` declaration against `slot_catalog.widget`
//! schema version 2, checks every bound data contract and state surface value,
//! and produces live contract-bound readout rows from real probed J2K, JP2,
//! and Motion JPEG 2000 MP4/MOV/MJ2 media files.

use std::collections::BTreeSet;
use std::path::Path;

use serde_json::{json, Value};

use crate::jpeg2000::{probe_path, Jpeg2000Config};
use crate::library_widgets::{validate_declaration, BindingError};

/// Identity of the JPEG 2000 codec widget declaration.
pub const JPEG2000_WIDGET_ID: &str = "widget.disc-library.jpeg2000-codec";

/// Repository-relative path of the JPEG 2000 codec widget declaration.
pub const JPEG2000_WIDGET_DOCUMENT: &str =
    "design/widgets/widget.disc-library.jpeg2000-codec.dzv3";

/// Embedded `.dzv3` widget declaration for single-binary execution.
pub const JPEG2000_WIDGET_SOURCE: &str =
    include_str!("../design/widgets/widget.disc-library.jpeg2000-codec.dzv3");

/// Action commands declared on the widget's action buttons, in keyboard focus order.
pub const JPEG2000_WIDGET_COMMANDS: [&str; 2] = ["probe_media", "verify_roundtrip"];

/// Data contract for wavelet & codestream structure.
pub const CONTRACT_STRUCTURE: &str = "codec.jpeg2000.structure";
/// Data contract for component precision, bit depth, alpha, and color space.
pub const CONTRACT_PRECISION: &str = "codec.jpeg2000.precision";
/// Data contract for container kind and playback-only metadata cleanliness.
pub const CONTRACT_CLEANLINESS: &str = "codec.jpeg2000.cleanliness";

/// Every data contract bound by the JPEG 2000 codec widget.
pub const JPEG2000_WIDGET_CONTRACTS: [&str; 3] = [
    CONTRACT_STRUCTURE,
    CONTRACT_PRECISION,
    CONTRACT_CLEANLINESS,
];

/// Every state value reported on the widget's status surface.
pub const JPEG2000_WIDGET_STATES: [&str; 4] = ["unprobed", "lossless", "lossy", "unavailable"];

/// One contract-bound readout row drawn by the widget.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Jpeg2000WidgetRow {
    pub contract: &'static str,
    pub field: &'static str,
    pub value: String,
}

/// Complete live view derived from a probed media file or active runtime configuration.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Jpeg2000WidgetView {
    pub state: &'static str,
    pub rows: Vec<Jpeg2000WidgetRow>,
}

impl Jpeg2000WidgetView {
    /// Derives a live view when no media file has been probed yet, reporting
    /// the current runtime operational settings.
    pub fn from_config(cfg: &Jpeg2000Config) -> Self {
        let rows = vec![
            Jpeg2000WidgetRow {
                contract: CONTRACT_STRUCTURE,
                field: "mode",
                value: if cfg.encode.lossless {
                    "lossless (5-3 reversible)".to_owned()
                } else {
                    "lossy (9-7 irreversible)".to_owned()
                },
            },
            Jpeg2000WidgetRow {
                contract: CONTRACT_STRUCTURE,
                field: "decomposition_levels",
                value: cfg.encode.decomposition_levels.to_string(),
            },
            Jpeg2000WidgetRow {
                contract: CONTRACT_STRUCTURE,
                field: "progression_order",
                value: cfg.encode.progression_order.as_str().to_owned(),
            },
            Jpeg2000WidgetRow {
                contract: CONTRACT_STRUCTURE,
                field: "codeblock",
                value: format!(
                    "{}x{}",
                    cfg.encode.codeblock_width, cfg.encode.codeblock_height
                ),
            },
            Jpeg2000WidgetRow {
                contract: CONTRACT_PRECISION,
                field: "bit_depth",
                value: if cfg.bit_depth == 0 {
                    "preserve source".to_owned()
                } else {
                    format!("{}-bit", cfg.bit_depth)
                },
            },
            Jpeg2000WidgetRow {
                contract: CONTRACT_PRECISION,
                field: "color_transform",
                value: cfg.encode.color_transform.as_str().to_owned(),
            },
            Jpeg2000WidgetRow {
                contract: CONTRACT_CLEANLINESS,
                field: "container",
                value: cfg.container.clone(),
            },
            Jpeg2000WidgetRow {
                contract: CONTRACT_CLEANLINESS,
                field: "metadata_policy",
                value: "playback-only (no watermarks, geodata, or encoder strings)".to_owned(),
            },
        ];
        Self {
            state: "unprobed",
            rows,
        }
    }

    /// Probes a real J2K, JP2, or Motion JPEG 2000 MP4/MOV/MJ2 file and binds
    /// its measured headers to the widget's three data contracts.
    pub fn from_media_path(path: &Path) -> Self {
        match probe_path(path) {
            Ok(info) => Self::from_probe_json(&info),
            Err(err) => Self {
                state: "unavailable",
                rows: vec![
                    Jpeg2000WidgetRow {
                        contract: CONTRACT_STRUCTURE,
                        field: "status",
                        value: "unreadable".to_owned(),
                    },
                    Jpeg2000WidgetRow {
                        contract: CONTRACT_PRECISION,
                        field: "status",
                        value: "unknown".to_owned(),
                    },
                    Jpeg2000WidgetRow {
                        contract: CONTRACT_CLEANLINESS,
                        field: "error",
                        value: err,
                    },
                ],
            },
        }
    }

    /// Converts a `probe_path` JSON payload into contract-bound widget rows.
    pub fn from_probe_json(info: &Value) -> Self {
        let lossless = info["lossless"].as_bool().unwrap_or(false);
        let state = if lossless { "lossless" } else { "lossy" };
        let w = info["width"].as_u64().unwrap_or(0);
        let h = info["height"].as_u64().unwrap_or(0);
        let frames = info["frames"].as_u64().unwrap_or(1);
        let wavelet = info["wavelet"].as_str().unwrap_or("unknown");
        let nl = info["decomposition_levels"].as_u64().unwrap_or(0);
        let order = info["progression_order"].as_str().unwrap_or("lrcp");
        let layers = info["quality_layers"].as_u64().unwrap_or(1);
        let tiles_x = info["tiles_x"].as_u64().unwrap_or(1);
        let tiles_y = info["tiles_y"].as_u64().unwrap_or(1);
        let cbw = info["codeblock_width"].as_u64().unwrap_or(64);
        let cbh = info["codeblock_height"].as_u64().unwrap_or(64);

        let comps = info["components"].as_array();
        let comp_count = comps.map_or(0, Vec::len);
        let depths = comps
            .map(|arr| {
                arr.iter()
                    .map(|c| {
                        let bd = c["bit_depth"].as_u64().unwrap_or(0);
                        let s = if c["signed"].as_bool().unwrap_or(false) {
                            "s"
                        } else {
                            "u"
                        };
                        format!("{bd}{s}")
                    })
                    .collect::<Vec<_>>()
                    .join("/")
            })
            .unwrap_or_else(|| "none".to_owned());
        let has_alpha = info["has_alpha"].as_bool().unwrap_or(false);
        let color_space = info["color_space"].as_str().unwrap_or("unspecified");
        let mct = info["mct"].as_bool().unwrap_or(false);

        let kind = info["kind"].as_str().unwrap_or("unknown");
        let container = info["container"].as_str().unwrap_or(kind);
        let bytes = info["bytes"].as_u64().unwrap_or(0);
        let clean = info["metadata_clean"].as_bool().unwrap_or(false);

        let mut rows = vec![
            Jpeg2000WidgetRow {
                contract: CONTRACT_STRUCTURE,
                field: "dimensions",
                value: format!("{w}x{h} ({frames} frame(s))"),
            },
            Jpeg2000WidgetRow {
                contract: CONTRACT_STRUCTURE,
                field: "wavelet",
                value: format!("{wavelet}, {nl} levels, {order}, {layers} layer(s)"),
            },
            Jpeg2000WidgetRow {
                contract: CONTRACT_STRUCTURE,
                field: "partition",
                value: format!("{tiles_x}x{tiles_y} tile(s), {cbw}x{cbh} code-block"),
            },
            Jpeg2000WidgetRow {
                contract: CONTRACT_PRECISION,
                field: "components",
                value: format!("{comp_count} ({depths})"),
            },
            Jpeg2000WidgetRow {
                contract: CONTRACT_PRECISION,
                field: "colour_and_alpha",
                value: format!(
                    "{color_space}, alpha={}, mct={}",
                    if has_alpha { "yes" } else { "no" },
                    if mct { "on" } else { "off" }
                ),
            },
            Jpeg2000WidgetRow {
                contract: CONTRACT_CLEANLINESS,
                field: "container",
                value: format!("{kind} ({container}, {bytes} bytes)"),
            },
            Jpeg2000WidgetRow {
                contract: CONTRACT_CLEANLINESS,
                field: "metadata_clean",
                value: if clean {
                    "clean playback-only".to_owned()
                } else {
                    "contains provenance markers".to_owned()
                },
            },
        ];
        if let (Some(fn_), Some(fd)) = (info["fps_num"].as_u64(), info["fps_den"].as_u64()) {
            rows.push(Jpeg2000WidgetRow {
                contract: CONTRACT_STRUCTURE,
                field: "frame_rate",
                value: format!("{fn_}/{fd}"),
            });
        }
        Self { state, rows }
    }

    /// Serializes the widget view to JSON for RPC/UI binding inspection.
    pub fn to_json(&self) -> Value {
        json!({
            "widget_id": JPEG2000_WIDGET_ID,
            "state": self.state,
            "rows": self.rows.iter().map(|r| json!({
                "contract": r.contract,
                "field": r.field,
                "value": r.value
            })).collect::<Vec<_>>()
        })
    }
}

/// Validates the shipped `widget.disc-library.jpeg2000-codec.dzv3` declaration
/// against `library_widgets::validate_declaration` plus this binding's exact
/// contracts and state matrix.
pub fn validate_shipped_declaration() -> Result<Value, BindingError> {
    let document: Value = serde_json::from_str(JPEG2000_WIDGET_SOURCE)
        .map_err(|e| BindingError::Parse(format!("{JPEG2000_WIDGET_DOCUMENT}: {e}")))?;
    validate_declaration(&document, JPEG2000_WIDGET_ID, &JPEG2000_WIDGET_COMMANDS)?;

    // Check data contracts declared in capabilities.data_contracts match binding.
    let declared_contracts: BTreeSet<&str> = document
        .pointer("/capabilities/data_contracts")
        .and_then(Value::as_array)
        .map(|arr| arr.iter().filter_map(Value::as_str).collect())
        .unwrap_or_default();
    let expected_contracts: BTreeSet<&str> = JPEG2000_WIDGET_CONTRACTS.into_iter().collect();
    if declared_contracts != expected_contracts {
        return Err(BindingError::Field {
            field: "capabilities.data_contracts".to_owned(),
            message: format!(
                "declared {declared_contracts:?}, expected {expected_contracts:?}"
            ),
        });
    }

    // Check state_matrix matches binding.
    let declared_states: BTreeSet<&str> = document
        .get("state_matrix")
        .and_then(Value::as_array)
        .map(|arr| arr.iter().filter_map(Value::as_str).collect())
        .unwrap_or_default();
    let expected_states: BTreeSet<&str> = JPEG2000_WIDGET_STATES.into_iter().collect();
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
    use crate::jpeg2000::{
        encode_jp2, ChannelRole, CodestreamEncodeParams, ColorSpace, Component, J2kImage,
    };

    #[test]
    fn shipped_jpeg2000_dzv3_declaration_conforms() {
        let doc = validate_shipped_declaration()
            .expect("widget.disc-library.jpeg2000-codec.dzv3 must validate cleanly");
        assert_eq!(doc["id"], JPEG2000_WIDGET_ID);
    }

    #[test]
    fn widget_binding_binds_real_jp2_probe_rows() {
        let img = J2kImage {
            width: 16,
            height: 16,
            components: vec![
                Component {
                    width: 16,
                    height: 16,
                    bit_depth: 12,
                    signed: false,
                    xrsiz: 1,
                    yrsiz: 1,
                    role: ChannelRole::Color(1),
                    samples: vec![1000; 256],
                },
                Component {
                    width: 16,
                    height: 16,
                    bit_depth: 12,
                    signed: false,
                    xrsiz: 1,
                    yrsiz: 1,
                    role: ChannelRole::Alpha,
                    samples: vec![4095; 256],
                },
            ],
            color_space: ColorSpace::Grayscale,
        };
        let jp2 = encode_jp2(&img, &CodestreamEncodeParams::default()).unwrap();
        let tmp = std::env::temp_dir().join(format!(
            "j2k-widget-test-{}.jp2",
            std::process::id()
        ));
        std::fs::write(&tmp, jp2).unwrap();
        let view = Jpeg2000WidgetView::from_media_path(&tmp);
        let _ = std::fs::remove_file(&tmp);

        assert_eq!(view.state, "lossless");
        let bound: BTreeSet<&str> = view.rows.iter().map(|r| r.contract).collect();
        for c in JPEG2000_WIDGET_CONTRACTS {
            assert!(bound.contains(c), "missing bound contract {c}");
        }
    }
}
