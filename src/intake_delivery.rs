//!
//! The intake and delivery operations.
//!
//! Three operations reach the two intake engines and the delivery planner
//! from the command line, from the served bridge and from the operations
//! panel: the file intake survey, the legacy survey and the delivery
//! profile plan.
//!
//! Every action reads the files it is given and writes what it says it
//! writes. The survey actions report what the containers' own headers
//! state; the report action writes that report to a file; the demux action
//! writes the elementary stream it located; the delivery action encodes the
//! source to the profile and writes the finished file.
//!
//! The formats the surveys read are the formats the product publishes: the
//! base media container, the Matroska container, the transport stream, the
//! program stream, the AVI container, the ASF container, the Flash
//! container, the Ogg container, the elementary streams and the digital tape
//! format. A file is named by the container its own bytes state, so a file
//! is never described as a format it is not.

use std::path::Path;

use serde_json::{json, Value};

use crate::delivery_profiles::{self, PlaybackProfile, SourceProfile};
use crate::disc::R;
use crate::file_intake;

/// The operation a command line names, and the request its arguments carry.
///
/// The file intake keeps the flag it was published with as well as the one
/// that names the operation.
pub fn command_line(a: &[String]) -> Option<(&'static str, R<Option<String>>)> {
    match a.get(1).map(String::as_str) {
        Some("--intake") | Some("--file-intake") => {
            Some(("file_intake", crate::file_intake::request(a)))
        }
        Some("--legacy-intake") => Some(("legacy_intake", crate::legacy_intake::request(a))),
        Some("--delivery-profiles") => {
            Some(("delivery_profiles", crate::delivery_profiles::request(a)))
        }
        _ => None,
    }
}

/// Run one intake or delivery operation.
pub fn operation(name: &str, x: &Value) -> R<Value> {
    match name {
        "file_intake" => crate::file_intake::operation(x),
        "legacy_intake" => crate::legacy_intake::operation(x),
        "delivery_profiles" => delivery_operation(x),
        other => Err(format!("The product runs no operation named {other}.")),
    }
}

// ---------------------------------------------------------------------------
// The delivery profiles
// ---------------------------------------------------------------------------

/// The JSON fields a delivery profile request or default object may carry.
const DELIVERY_ALLOWED_FIELDS: [&str; 5] = [
    "action",
    "source",
    "output",
    "profile",
    "reserve_bytes",
];

/// Validate a delivery profiles JSON request or saved defaults object.
pub fn validate_delivery_input(x: &Value) -> R<(PlaybackProfile, u64)> {
    crate::intake_cli::reject_unknown_fields(x, "delivery_profiles", &DELIVERY_ALLOWED_FIELDS)?;
    let profile = named_profile(x)?;
    let reserve = reserve_bytes(x)?;
    if let Some(output) = x.get("output") {
        match output {
            Value::String(path) if !path.trim().is_empty() => {}
            Value::String(_) => return Err("The output path must not be empty.".into()),
            _ => return Err("The output must be named by a path.".into()),
        }
    }
    Ok((profile, reserve))
}

/// The delivery profile plan: list the profiles, plan a delivery, predict
/// its size, check the volume it is written to, or run the delivery.
fn delivery_operation(x: &Value) -> R<Value> {
    let (profile, reserve) = validate_delivery_input(x)?;
    let action = crate::intake_cli::action_of(x, crate::intake_cli::default_action("delivery_profiles"))?;
    match action.as_str() {
        "list" => {
            if x.get("source").is_some() {
                return Err("delivery_profiles: list does not take a source path.".into());
            }
            if x.get("output").is_some() {
                return Err("delivery_profiles: list does not take an output path.".into());
            }
            Ok(json!({
                "action": "list",
                "profiles": profile_catalog(),
            }))
        }
        "plan" => {
            let source = crate::intake_cli::one_source(x)?;
            let (plan, channels) = plan_for(&source, profile)?;
            Ok(json!({
                "action": "plan",
                "source": source.display().to_string(),
                "profile": profile.id(),
                "channels": channels,
                "plan": plan_report(&plan),
            }))
        }
        "estimate" => {
            let source = crate::intake_cli::one_source(x)?;
            let (plan, channels) = plan_for(&source, profile)?;
            let duration = source_duration(&source)?;
            let estimate = plan.estimate(duration)?;
            Ok(json!({
                "action": "estimate",
                "source": source.display().to_string(),
                "profile": profile.id(),
                "channels": channels,
                "plan": plan_report(&plan),
                "estimate": estimate_report(&estimate),
            }))
        }
        "space_check" => {
            let source = crate::intake_cli::one_source(x)?;
            let (plan, channels) = plan_for(&source, profile)?;
            let duration = source_duration(&source)?;
            let estimate = plan.estimate(duration)?;
            let output = crate::intake_cli::output_path(x)?;
            let verdict = delivery_profiles::check_volume(&output, estimate.total_bytes, reserve)?;
            Ok(json!({
                "action": "space_check",
                "source": source.display().to_string(),
                "output": output.display().to_string(),
                "profile": profile.id(),
                "channels": channels,
                "plan": plan_report(&plan),
                "estimate": estimate_report(&estimate),
                "space": space_report(&verdict),
            }))
        }
        "deliver" => {
            let source = crate::intake_cli::one_source(x)?;
            let output = crate::intake_cli::output_path(x)?;
            let request = crate::unified_pipeline::Request::new(&source, &output, profile);
            let report = crate::unified_pipeline::run(&request, &mut quiet_progress)?;
            Ok(json!({
                "action": "deliver",
                "source": source.display().to_string(),
                "output": output.display().to_string(),
                "profile": profile.id(),
                "delivery": delivery_report(&report),
            }))
        }
        other => Err(format!("The delivery plan runs no action named {other}.")),
    }
}

/// The delivery profiles as the catalogue names them.
fn profile_catalog() -> Vec<Value> {
    PlaybackProfile::ALL
        .iter()
        .map(|profile| {
            json!({
                "id": profile.id(),
                "label": profile.label(),
                "target_height": profile.target_height(2_160),
                "group_of_pictures_seconds": profile.gop_seconds(),
            })
        })
        .collect()
}

/// The profile the request named, or the one the settings hold.
fn named_profile(x: &Value) -> R<PlaybackProfile> {
    let id = match x.get("profile") {
        None => "living-room-1080p",
        Some(Value::String(id)) => id.as_str(),
        Some(_) => return Err("delivery_profiles: profile must be a string.".into()),
    };
    PlaybackProfile::from_id(id)
        .ok_or_else(|| format!("No delivery profile carries the name {id}."))
}

/// The plan the profile selects for a source, and the channels the source's
/// soundtrack carries.
fn plan_for(
    source: &Path,
    profile: PlaybackProfile,
) -> R<(delivery_profiles::DeliveryPlan, u32)> {
    let geometry = source_geometry(source)?;
    let channels = source_channels(source);
    let plan = profile.select(&geometry, channels)?;
    Ok((plan, channels))
}

/// The geometry the probe read from a source file.
fn source_geometry(source: &Path) -> R<SourceProfile> {
    let profile = crate::media_pipeline::profile::profile(source)?;
    Ok(SourceProfile {
        width: profile.width,
        height: profile.height,
        pixel_aspect: profile.pixel_aspect,
        frame_rate: profile.frame_rate,
        duration: profile.duration,
    })
}

/// The channels the source's soundtrack carries, zero when the probe could
/// not count them.
fn source_channels(source: &Path) -> u32 {
    file_intake::probe(source)
        .ok()
        .and_then(|info| info.audio)
        .and_then(|audio| audio.channels)
        .unwrap_or(0)
}

/// The length of a source file in seconds.
fn source_duration(source: &Path) -> R<f64> {
    let geometry = source_geometry(source)?;
    geometry
        .duration
        .ok_or_else(|| "The source carries no length; the estimate needs one.".to_owned())
}

/// The bytes the free-space check holds back.
fn reserve_bytes(x: &Value) -> R<u64> {
    match x.get("reserve_bytes") {
        None => Ok(0),
        Some(Value::Number(number)) => number
            .as_u64()
            .ok_or_else(|| "The reserve must be a whole number of bytes.".to_owned()),
        Some(_) => Err("The reserve must be a whole number of bytes.".into()),
    }
}

/// The plan as a report document.
fn plan_report(plan: &delivery_profiles::DeliveryPlan) -> Value {
    json!({
        "profile": plan.profile.id(),
        "width": plan.width,
        "height": plan.height,
        "frame_rate": format!("{}/{}", plan.frame_rate.0, plan.frame_rate.1),
        "video_kbps": plan.video_kbps,
        "group_of_pictures_frames": plan.gop.interval_frames,
        "audio": format!("{}-{}", plan.audio.name, plan.audio.channels),
        "audio_kbps": plan.audio.bitrate_kbps,
    })
}

/// The size estimate as a report document.
fn estimate_report(estimate: &delivery_profiles::SizeEstimate) -> Value {
    json!({
        "video_bytes": estimate.video_bytes,
        "audio_bytes": estimate.audio_bytes,
        "overhead_bytes": estimate.overhead_bytes,
        "total_bytes": estimate.total_bytes,
        "duration_seconds": estimate.duration_seconds,
    })
}

/// The free-space verdict as a report document.
fn space_report(verdict: &delivery_profiles::SpaceVerdict) -> Value {
    json!({
        "required_bytes": verdict.required_bytes,
        "free_bytes": verdict.free_bytes,
        "reserve_bytes": verdict.reserve_bytes,
        "fits": verdict.fits,
        "shortfall_bytes": verdict.shortfall_bytes,
    })
}

/// The delivery a run produced as a report document.
fn delivery_report(report: &crate::unified_pipeline::Report) -> Value {
    json!({
        "width": report.plan.width,
        "height": report.plan.height,
        "frame_rate": format!("{}/{}", report.plan.frame_rate.0, report.plan.frame_rate.1),
        "video_kbps": report.plan.video_kbps,
        "pictures": report.pictures,
        "video_bytes": report.video_bytes,
        "audio_bytes": report.audio_bytes,
        "encoded_audio_preserved": report.encoded_audio_preserved,
        "route": format!("{:?}", report.route),
        "container_tracks": report.container.tracks.len(),
        "engine": report.engine,
        "encoder": report.encoder,
        "metadata_clean": report.metadata_clean,
    })
}

/// A follower that takes no notice of the run's progress.
fn quiet_progress(_: &crate::unified_pipeline::Progress) {}
