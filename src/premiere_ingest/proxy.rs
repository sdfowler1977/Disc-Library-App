//! The edit-proxy companion the ingest pre-work writes.
//!
//! A proxy is a smaller copy of the mezzanine that an editing session opens
//! while it cuts. It holds the same pictures at the same times, so the
//! editor can relink the cut back to the master without the timecode
//! moving.

use serde_json::{json, Value};

use crate::media_pipeline::prores::ProResProfile;

use super::mezzanine::{self, RenderOptions};
use super::presets::MezzanineCodec;
use super::{IngestRequest, R};

/// The scales a proxy may be written at.
const SCALES: &[(&str, u32)] = &[
    ("half", 2),
    ("quarter", 4),
    ("eighth", 8),
];

/// Read a scale name, or explain why it cannot be read.
pub fn resolve_scale(raw: Option<&str>) -> R<Option<u32>> {
    match raw {
        None => Ok(None),
        Some(text) => {
            let key = text.trim().to_ascii_lowercase();
            SCALES
                .iter()
                .find(|(name, _)| *name == key)
                .map(|(_, divisor)| Some(*divisor))
                .ok_or_else(|| {
                    format!(
                        "premiere_ingest: unknown proxy scale {text:?}; expected half, quarter or eighth"
                    )
                })
        }
    }
}

/// The scales the ingest pre-work offers.
pub fn scale_catalog() -> Value {
    json!(SCALES
        .iter()
        .map(|(name, divisor)| json!({
            "key": name,
            "divisor": divisor,
            "note": format!("The proxy picture is one {name} of the mezzanine picture."),
        }))
        .collect::<Vec<Value>>())
}

/// Write the edit proxy a request asks for.
///
/// The proxy holds the same pictures at the same times as the mezzanine, so
/// the editor can relink the cut back to the master without the timecode
/// moving.
pub fn render(request: &IngestRequest) -> R<Value> {
    let divisor = resolve_scale(request.proxy_scale.as_deref())?.unwrap_or(4);
    let (named_codec, _rate_control) =
        super::presets::resolve_codec_and_rate_with(request, MezzanineCodec::ProRes(ProResProfile::Proxy))?;
    // An edit proxy is cut frame by frame, so it is always written in an
    // intra-frame codec. A request that names an inter-frame codec for the
    // proxy is answered with the proxy profile of the mezzanine family.
    let codec = if named_codec.is_intra() {
        named_codec
    } else {
        MezzanineCodec::ProRes(ProResProfile::Proxy)
    };

    let mut report = mezzanine::render_with(
        request,
        &RenderOptions {
            default_suffix: "_proxy.mov",
            default_codec: MezzanineCodec::ProRes(ProResProfile::Proxy),
            forced_codec: Some(codec),
            scale_divisor: divisor,
        },
    )?;
    if let Some(object) = report.as_object_mut() {
        object.insert("action".to_owned(), json!("proxy"));
        object.insert("proxy_scale".to_owned(), json!(scale_name(divisor)));
        object.insert(
            "relink".to_owned(),
            json!({
                "matches_master_timecode": true,
                "note": "The proxy holds the same number of pictures at the same rate and the same start, so the editor can relink the cut to the mezzanine without the timecode moving.",
            }),
        );
    }
    Ok(report)
}

/// The catalog name of a scale.
pub(super) fn scale_name(divisor: u32) -> &'static str {
    SCALES
        .iter()
        .find(|(_, scale)| *scale == divisor)
        .map(|(name, _)| *name)
        .unwrap_or("custom")
}
