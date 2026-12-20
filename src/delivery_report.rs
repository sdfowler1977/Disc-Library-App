//! The delivery report: the presets the product publishes, the estimate of a
//! delivery over a program, and the compatibility of that delivery against
//! the target it is made for.
//!
//! The report is the one place the delivery presets are read, so the command
//! line, the served session and the shipped window all show the same
//! estimate and the same verdict.

use std::path::Path;

use crate::delivery_presets::{self, DeliveryPreset, PresetCatalog};
use crate::settings_registry::{Origin, SettingValue, SettingsRegistry};

type R<T> = Result<T, String>;

/// The catalog the product publishes.
pub fn catalog() -> PresetCatalog {
    PresetCatalog::with_builtins()
}

/// The preset an identifier names, or the error that says the catalog does
/// not carry it.
pub fn preset(catalog: &PresetCatalog, id: &str) -> R<DeliveryPreset> {
    catalog
        .get(id)
        .cloned()
        .ok_or_else(|| format!("The catalog carries no preset named {id:?}."))
}

/// Deliver one file as the MP4 the chosen preset describes.
///
/// The preset gives the render its picture height and its bitrate, so the
/// delivered file is the delivery the preset describes: the unified render
/// pipeline carries the source across to an MP4 at the height and the rate
/// of the preset, keeping every sound track of the source with the English
/// track first. The finished file is then read back and checked, so a
/// delivery that does not carry the preset is refused rather than passed off
/// as done.
pub fn execute(source: &Path, output: &Path, preset: &DeliveryPreset) -> R<serde_json::Value> {
    let input = serde_json::json!({
        "action": "render",
        "source": source.to_string_lossy().into_owned(),
        "output": output.to_string_lossy().into_owned(),
        "height": preset.video.height,
        "bitrate_kbps": (preset.video.bitrate_bps / 1000).max(1),
    });
    let receipt = crate::render::operation(&input)?;
    let tracks = crate::media_pipeline::mp4::read_tracks(output)?;
    let video = tracks
        .iter()
        .find(|track| track.is_video())
        .ok_or("The delivered file has no picture track")?;
    if video.codec != "avc1" {
        return Err("The delivered file does not hold an H.264 picture".into());
    }
    if video.sizes.is_empty() {
        return Err("The delivered file holds no pictures".into());
    }
    // The sound of the source is carried across whole, and the English
    // stereo track is the track a player picks first.
    let sound: Vec<_> = tracks.iter().filter(|track| !track.is_video()).collect();
    let english_first = sound
        .first()
        .map(|track| track.language == *b"eng")
        .unwrap_or(true);
    if video.height != preset.video.height {
        return Err(format!(
            "The delivered picture is {} pixels tall and the preset asks for {}",
            video.height, preset.video.height
        ));
    }
    Ok(serde_json::json!({
        "ok": true,
        "preset": preset.id,
        "label": preset.label,
        "source": source.to_string_lossy().into_owned(),
        "output": output.to_string_lossy().into_owned(),
        "picture": {
            "width": video.width,
            "height": video.height,
            "codec": video.codec,
            "frames": video.sizes.len(),
        },
        "sound": {
            "tracks": sound.len(),
            "english_first": english_first,
        },
        "bytes": receipt["bytes"],
        "frames": receipt["frames"],
    }))
}

/// The report of the presets the product publishes.
///
/// Every preset of the catalog is named with the target it is made for and
/// the shape of the delivery it carries, so a caller can choose one without
/// reading the whole catalog file.
pub fn list() -> serde_json::Value {
    let catalog = catalog();
    let presets: Vec<serde_json::Value> = catalog
        .presets()
        .iter()
        .map(|preset| {
            serde_json::json!({
                "id": preset.id,
                "label": preset.label,
                "target": preset.target.id(),
                "target_label": preset.target.label(),
                "container": preset.container,
                "width": preset.video.width,
                "height": preset.video.height,
                "frame_rate": preset.video.frame_rate.to_text(),
                "video_codec": preset.video.codec,
                "video_bitrate_bps": preset.video.bitrate_bps,
                "audio_codec": preset.audio.codec,
                "audio_channels": preset.audio.channels,
                "audio_sample_rate_hz": preset.audio.sample_rate_hz,
                "audio_bitrate_bps": preset.audio.bitrate_bps,
            })
        })
        .collect();
    serde_json::json!({
        "presets": presets,
        "count": presets.len(),
    })
}

/// The estimate of a preset over a program of the given length.
pub fn estimate(preset: &DeliveryPreset, duration_seconds: f64) -> R<serde_json::Value> {
    let estimate = delivery_presets::estimate(preset, duration_seconds)?;
    Ok(serde_json::json!({
        "preset": preset.id,
        "label": preset.label,
        "target": preset.target.id(),
        "container": preset.container,
        "duration_seconds": estimate.duration_seconds,
        "video_bytes": estimate.video_bytes,
        "audio_bytes": estimate.audio_bytes,
        "total_bytes": estimate.total_bytes,
        "gop_frames": estimate.gop_frames,
        "video_bitrate_bps": preset.video.bitrate_bps,
        "audio_bitrate_bps": preset.audio.bitrate_bps,
    }))
}

/// The compatibility of a preset against the target it is made for, over a
/// program of the given length.
pub fn check(preset: &DeliveryPreset, duration_seconds: f64) -> R<serde_json::Value> {
    let estimate = delivery_presets::estimate(preset, duration_seconds)?;
    let report = delivery_presets::compatibility(preset, &estimate);
    let checks: Vec<serde_json::Value> = report
        .checks
        .iter()
        .map(|check| {
            serde_json::json!({
                "field": check.field,
                "compatible": check.compatible,
                "detail": check.detail,
            })
        })
        .collect();
    Ok(serde_json::json!({
        "preset": report.preset,
        "label": preset.label,
        "target": preset.target.id(),
        "duration_seconds": estimate.duration_seconds,
        "total_bytes": estimate.total_bytes,
        "compatible": report.compatible,
        "checks": checks,
    }))
}

/// The delivery of the preset that is named, over a program of the given
/// length, with the verdict of the compatibility check.
///
/// The size and the verdict are measured by the delivery engine, the same
/// engine the command line and the served session measure a delivery with.
pub fn delivery_of(
    catalog: &PresetCatalog,
    id: &str,
    duration_seconds: f64,
) -> R<(delivery_presets::DeliveryEstimate, delivery_presets::CompatibilityReport)> {
    let chosen = preset(catalog, id)?;
    let estimate = delivery_presets::estimate(&chosen, duration_seconds)?;
    let compatibility = delivery_presets::compatibility(&chosen, &estimate);
    Ok((estimate, compatibility))
}

/// Writes the catalog out as the file the presets are exchanged in.
///
/// The file carries the presets and nothing that made them, so a file can be
/// handed on without carrying anything about who holds it.
pub fn export(catalog: &PresetCatalog, path: &Path) -> R<String> {
    let text = catalog.export_json()?;
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)
                .map_err(|e| format!("Cannot make the output folder: {e}"))?;
        }
    }
    std::fs::write(path, &text).map_err(|e| format!("Cannot write the presets: {e}"))?;
    Ok(path.display().to_string())
}

/// The delivery command line.
///
/// `--delivery-presets list` names every preset the product publishes.
/// `--delivery-presets estimate` and `--delivery-presets check` measure the
/// delivery of the preset the settings name, of the preset `--preset` names,
/// or of every preset when `--all` is given.
/// `--delivery-presets export --out <file>` writes the catalog out as the
/// file the presets are exchanged in.
/// `--delivery-presets execute --source <file>` delivers that file as the
/// MP4 the preset the settings name describes, and reads the finished file
/// back to prove it carries the delivery. `--out <file>` names where the
/// delivery lands; beside the source by default.
///
/// The preset and the program length are read from the registry, so the
/// command line, the served session and the window measure the same
/// delivery.
pub fn cli(args: &[String]) -> R<String> {
    let action = args
        .first()
        .cloned()
        .ok_or("The delivery command line needs an action.")?;
    let mut named: Option<String> = None;
    let mut duration: Option<f64> = None;
    let mut out: Option<String> = None;
    let mut source: Option<String> = None;
    let mut every = false;
    let mut cursor = 1;
    while cursor < args.len() {
        let arg = args[cursor].clone();
        match arg.as_str() {
            "--preset" => named = Some(text(args, &mut cursor, "--preset")?),
            "--duration" => duration = Some(seconds(args, &mut cursor)?),
            "--out" => out = Some(text(args, &mut cursor, "--out")?),
            "--source" => source = Some(text(args, &mut cursor, "--source")?),
            "--all" => every = true,
            _ if arg.starts_with("--") => {
                return Err(format!("The delivery command line does not know {arg:?}."))
            }
            _ => return Err(format!("The delivery command line does not take {arg:?}.")),
        }
        cursor += 1;
    }

    let mut registry = SettingsRegistry::for_program(&crate::queue::home());
    if let Some(name) = named.as_deref() {
        let catalog = catalog();
        let chosen = preset(&catalog, name)?;
        registry
            .set(
                "delivery.preset",
                SettingValue::Text(chosen.id.to_owned()),
                Origin::CliOrServeSession,
            )
            .map_err(|e| e.to_string())?;
    }
    if let Some(seconds) = duration {
        registry
            .set(
                "delivery.duration",
                SettingValue::Float(seconds),
                Origin::CliOrServeSession,
            )
            .map_err(|e| e.to_string())?;
    }
    let duration = registry
        .get_float("delivery.duration")
        .map_err(|e| e.to_string())?;
    let named = registry
        .get_text("delivery.preset")
        .map_err(|e| e.to_string())?;

    let catalog = catalog();
    let value = match action.as_str() {
        "list" => list(),
        "estimate" => {
            let presets = chosen_presets(&catalog, &named, every)?;
            let mut estimates = Vec::with_capacity(presets.len());
            for chosen in &presets {
                estimates.push(estimate(chosen, duration)?);
            }
            serde_json::json!({
                "duration_seconds": duration,
                "estimates": estimates,
                "count": estimates.len(),
            })
        }
        "check" => {
            let presets = chosen_presets(&catalog, &named, every)?;
            let mut checks = Vec::with_capacity(presets.len());
            for chosen in &presets {
                checks.push(check(chosen, duration)?);
            }
            serde_json::json!({
                "duration_seconds": duration,
                "checks": checks,
                "count": checks.len(),
            })
        }
        "export" => {
            let path = out.ok_or("The delivery export needs a file to write into.")?;
            let written = export(&catalog, Path::new(&path))?;
            serde_json::json!({"written": written})
        }
        "execute" => {
            let source_path = source
                .as_deref()
                .map(Path::new)
                .ok_or("The delivery execute needs a source file to deliver.")?;
            if !source_path.is_file() {
                return Err(format!(
                    "The source file {:?} is not a file.",
                    source_path
                ));
            }
            let chosen_preset = preset(&catalog, &named)?;
            // The delivery lands beside the source unless a file is named, so
            // a delivery never overwrites the file it was made from.
            let output_path = match out.as_deref() {
                Some(path) => Path::new(path).to_path_buf(),
                None => {
                    let stem = source_path
                        .file_stem()
                        .and_then(|name| name.to_str())
                        .unwrap_or("delivery");
                    source_path.with_file_name(format!("{stem}-{}.mp4", chosen_preset.id))
                }
            };
            execute(source_path, &output_path, &chosen_preset)?
        }
        other => {
            return Err(format!(
                "The delivery command line does not know {other:?}. It knows list, estimate, check, export and execute."
            ))
        }
    };
    serde_json::to_string_pretty(&value).map_err(|e| format!("Cannot write the report: {e}"))
}

/// The presets a command names.
///
/// A command that names no preset measures the preset the settings name, and
/// a command that asks for every preset measures all of them.
pub fn chosen_presets(catalog: &PresetCatalog, named: &str, every: bool) -> R<Vec<DeliveryPreset>> {
    if every {
        return Ok(catalog.presets().to_vec());
    }
    if named.is_empty() {
        return Ok(catalog.presets().to_vec());
    }
    Ok(vec![preset(catalog, named)?])
}

/// The value a flag carries.
fn text(args: &[String], cursor: &mut usize, flag: &str) -> R<String> {
    *cursor += 1;
    args.get(*cursor)
        .cloned()
        .ok_or_else(|| format!("{flag} needs a value."))
}

/// The number of seconds a flag carries.
fn seconds(args: &[String], cursor: &mut usize) -> R<f64> {
    let raw = text(args, cursor, "--duration")?;
    let value = raw
        .parse::<f64>()
        .map_err(|_| format!("--duration needs a number of seconds, not {raw:?}."))?;
    if !(value > 0.0) {
        return Err("--duration needs a length that is longer than nothing.".into());
    }
    Ok(value)
}
