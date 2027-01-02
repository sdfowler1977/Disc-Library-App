//! Import of Apple Core Audio Format (`.caf`) files into the library audio
//! pipeline.
//!
//! The in-house pure-Rust CAF parser and decoder
//! (`disc_library::audio_codecs::caf`) reads the Core Audio Format file
//! header and chunks — `'desc'`, `'data'`, `'pakt'`, `'chan'`, `'info'` and
//! `'kuki'` — and decodes the audio with the product's in-house decoders:
//! linear PCM (8/16/24/32-bit signed integers and 32/64-bit floats, both
//! endiannesses, packed and high-aligned-unpacked 24-bit) is decoded across
//! whole frame ranges on the multicore CPU pool, while G.711 mu-law and
//! A-law, Apple Lossless, MPEG Layer II/III and AAC-LC decode through their
//! sequential in-house decoder paths. An explicit worker count is always
//! honored; zero selects the automatic budget-driven count. The decoded
//! programme is then published through the library's verified audio writer
//! (`audio_io::write_media`) into any supported library format, with the
//! output extension selecting the format unless an explicit `format`
//! overrides it. Writes stage into a private sibling directory and publish
//! atomically, so a failed import never leaves a half-written output.
//!
//! Every operational parameter (source, output, format, bitrate_kbps,
//! gain_db, workers, resource_mode, overwrite) is runtime-configurable from
//! the CLI (`--caf-audio-import`), the served RPC tool, and the GUI
//! operations panel.

use std::fs::{self, File};
use std::io::Read;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::Instant;

use disc_library::audio_codecs::caf::{
    self, FLAG_IS_LITTLE_ENDIAN, FORMAT_SOWT, FORMAT_TWOS,
};
use disc_library::audio_codecs::{AudioFormat, PcmTrack};
use serde_json::{json, Map, Value};

use crate::audio_io::{self, MediaProgram};
use crate::audio_mastering::Soundtrack;
use crate::disc::{Io, R};
use crate::memory_budget::{self, ResourceMode};

/// The registered operation name.
pub const NAME: &str = "caf_audio_import";

/// The published tool schema for this operation. `source` and `output` are
/// required; every other field carries a default and is runtime-configurable.
pub fn schema() -> Value {
    let path = json!({"type":"string","minLength":1});
    json!({
        "type":"object", "additionalProperties":false, "required":["source","output"],
        "properties":{
            "source":path,
            "output":path,
            "format":{"type":"string","enum":[
                "auto","wav","flac","aiff","aifc","m4a","alac",
                "mp3","mp2","aac","ac3","ogg","opus"
            ]},
            // `bitrate_kbps` uses Rust's `u32` capacity (matching
            // `audio_io::write_media`); 0 selects the output format's default.
            "bitrate_kbps":{"type":"integer","minimum":0,"maximum":u32::MAX},
            // Unbounded finite decibel gain staging; linear amplitude ratio
            // `10^(gain_db / 20)` must remain finite in IEEE-754 binary32.
            "gain_db":{"type":"number"},
            "workers":{"type":"integer","minimum":0},
            "resource_mode":{"type":"string","enum":["auto","standard","performance","yolo"]},
            "overwrite":{"type":"boolean"}
        }
    })
}

/// The runtime settings one import request carries, validated with scoped
/// errors. The contract layer has already checked the JSON types; this keeps
/// the semantic ranges and format names honest for direct callers too.
struct Settings {
    format: Option<String>,
    bitrate_kbps: u32,
    gain_db: f64,
    overwrite: bool,
}

fn settings(x: &Value) -> R<Settings> {
    let format = match x.get("format").and_then(Value::as_str) {
        None | Some("auto") => None,
        Some(raw) => Some(
            AudioFormat::from_extension(raw)
                .ok_or_else(|| format!("Unsupported format '{raw}'"))?
                .extension()
                .to_owned(),
        ),
    };
    let bitrate_kbps = u32::try_from(count(x, "bitrate_kbps")?)
        .map_err(|_| "Invalid bitrate_kbps for this host".to_owned())?;
    let gain_db = x["gain_db"]
        .as_f64()
        .ok_or_else(|| "Invalid gain_db".to_owned())?;
    if !gain_db.is_finite() || !(10.0_f64.powf(gain_db / 20.0) as f32).is_finite() {
        return Err(
            "gain_db must be finite with a finite 32-bit linear amplitude ratio".to_owned(),
        );
    }
    let overwrite = x["overwrite"].as_bool().unwrap_or(false);
    Ok(Settings {
        format,
        bitrate_kbps,
        gain_db,
        overwrite,
    })
}

/// Validate the saved defaults document for this operation. Paths travel
/// with the request, never as a persisted default.
pub fn validate_defaults(values: &Map<String, Value>) -> R<()> {
    for key in ["source", "output"] {
        if values.contains_key(key) {
            return Err(format!(
                "Provide {key} with the operation, not as a saved default"
            ));
        }
    }
    crate::operation_contract::check(NAME, &Value::Object(values.clone()), true)?;
    let defaults = crate::settings_registry::OPERATIONS
        .iter()
        .find(|op| op.0 == NAME)
        .ok_or("Missing CAF import settings")?
        .2;
    let mut merged: Value = serde_json::from_str(defaults).map_err(|e| e.to_string())?;
    for (key, value) in values {
        if merged.get(key).is_none() {
            return Err(format!(
                "Provide {key} with the operation, not as a saved default"
            ));
        }
        merged[key] = value.clone();
    }
    settings(&merged).map(|_| ())
}

fn count(value: &Value, key: &str) -> R<usize> {
    value[key]
        .as_u64()
        .and_then(|n| usize::try_from(n).ok())
        .ok_or_else(|| format!("Invalid {key} for this host"))
}

fn check(stop: &AtomicBool) -> R<()> {
    if stop.load(Ordering::Acquire) {
        Err("Cancelled".into())
    } else {
        Ok(())
    }
}

fn path<'a>(x: &'a Value, key: &str) -> R<&'a Path> {
    let p = x[key]
        .as_str()
        .filter(|p| !p.trim().is_empty())
        .ok_or_else(|| format!("Provide {key}"))?;
    let p = Path::new(p);
    audio_io::refuse_parent_dir_segments(p, key)?;
    Ok(p)
}

/// An exclusive sibling directory keeps the encoder's path private and on the
/// destination filesystem. Only one atomic operation publishes the file.
struct Staging(PathBuf);

impl Staging {
    fn new(output: &Path) -> R<Self> {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let parent = output.parent().ok_or("Missing output directory")?;
        fs::create_dir_all(parent).msg()?;
        loop {
            let id = NEXT.fetch_add(1, Ordering::Relaxed);
            let dir = parent.join(format!(".caf-import-{}-{id}", std::process::id()));
            let mut builder = fs::DirBuilder::new();
            #[cfg(unix)]
            std::os::unix::fs::DirBuilderExt::mode(&mut builder, 0o700);
            match builder.create(&dir) {
                Ok(()) => {
                    return Ok(Self(
                        dir.join(output.file_name().ok_or("Missing output filename")?),
                    ))
                }
                Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
                Err(e) => return Err(e.to_string()),
            }
        }
    }

    fn publish(&self, output: &Path, overwrite: bool, stop: &AtomicBool) -> R<()> {
        File::options()
            .write(true)
            .open(&self.0)
            .msg()?
            .sync_all()
            .msg()?;
        check(stop)?;
        if overwrite {
            fs::rename(&self.0, output).msg()
        } else {
            fs::hard_link(&self.0, output).msg()
        }
    }
}

impl Drop for Staging {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.0);
        if let Some(dir) = self.0.parent() {
            let _ = fs::remove_dir(dir);
        }
    }
}

/// Import one Core Audio Format file: decode with the in-house CAF reader,
/// apply the optional gain trim, and publish the result through the
/// library's verified audio writer.
pub fn operation(x: &Value, stop: &AtomicBool) -> R<Value> {
    let started = Instant::now();
    check(stop)?;
    // The registry has already supplied missing defaults. Check the merged
    // values too, including those supplied by a settings file.
    crate::operation_contract::check(NAME, x, false)?;
    let source = path(x, "source")?;
    let output = path(x, "output")?;
    let settings = settings(x)?;
    let format = AudioFormat::resolve_output(output, settings.format.as_deref())?;
    if settings.bitrate_kbps != 0 && !format.uses_lossy_bitrate() {
        return Err("Lossless output does not accept bitrate_kbps".into());
    }
    let metadata = source
        .metadata()
        .map_err(|e| format!("Cannot read source {}: {e}", source.display()))?;
    if !metadata.is_file() {
        return Err("Source must be a media file".into());
    }
    let mut bytes = Vec::new();
    File::open(source)
        .msg()?
        .read_to_end(&mut bytes)
        .msg()?;
    if !caf::looks_like_caf(&bytes) {
        return Err("Source is not a Core Audio Format file".into());
    }
    let file = caf::parse(&bytes)?;
    if let Ok(existing) = output.symlink_metadata() {
        if !settings.overwrite || !existing.is_file() {
            return Err(format!("Output already exists: {}", output.display()));
        }
        if source.canonicalize().msg()? == output.canonicalize().msg()? {
            return Err("Output must differ from source".into());
        }
        #[cfg(unix)]
        {
            use std::os::unix::fs::MetadataExt;
            if (metadata.dev(), metadata.ino()) == (existing.dev(), existing.ino()) {
                return Err("Output aliases the source".into());
            }
        }
    }
    let mut budget = memory_budget::effective_config();
    if let Some(mode) = x["resource_mode"]
        .as_str()
        .and_then(ResourceMode::parse_strict)
    {
        budget.mode = mode;
    }
    let _local = memory_budget::enter_local_config(budget);
    let limits = budget
        .to_policy(memory_budget::measure_system())
        .runtime_limits();
    let requested = count(x, "workers")?;
    let workers = match requested {
        0 if budget.mode.is_yolo() => limits.cpu_cores,
        0 => limits.parallel_encodes,
        n => n,
    };
    check(stop)?;
    let mut track = caf::decode_parallel(&bytes, workers, stop)?;
    if settings.gain_db != 0.0 {
        let factor = 10f64.powf(settings.gain_db / 20.0) as f32;
        let samples = track.samples.iter().map(|sample| sample * factor).collect();
        track = PcmTrack::new(track.sample_rate, track.channels, samples);
    }
    let frames = track.samples.len() / track.channels;
    let (bit_depth, float) = caf::encoding_fidelity(&file);
    let endianness = if file.format.is_linear_pcm() {
        Some(match file.format.format_id {
            FORMAT_TWOS => "big",
            FORMAT_SOWT => "little",
            _ if file.format.format_flags & FLAG_IS_LITTLE_ENDIAN != 0 => "little",
            _ => "big",
        })
    } else {
        None
    };
    let soundtrack = Soundtrack::new(track.sample_rate, track.channels, track.samples);
    let program = MediaProgram::audio_only(vec![soundtrack]);
    let stage = Staging::new(output)?;
    let receipt = audio_io::write_media(&stage.0, &program, None, settings.bitrate_kbps)?;
    stage.publish(output, settings.overwrite, stop)?;
    let duration_ms = (frames as f64 * 1000.0 / f64::from(file.sample_rate_u32())).round() as u64;
    Ok(json!({
        "operation": NAME,
        "source": source,
        "output": output,
        "format": receipt.format.extension(),
        "encoding": caf::format_name(file.format.format_id),
        "endianness": endianness,
        "sample_rate": file.sample_rate_u32(),
        "channels": file.format.channels,
        "frames": frames,
        "duration_ms": duration_ms,
        "audio_tracks": receipt.audio_tracks,
        "bit_depth": bit_depth,
        "float": float,
        "gain_db": settings.gain_db,
        "bitrate_kbps": settings.bitrate_kbps,
        "requested_workers": requested,
        "workers": workers,
        "resource_mode": budget.mode.key(),
        "elapsed_ms": started.elapsed().as_millis() as u64
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn schema_declares_the_runtime_contract() {
        let schema = schema();
        assert_eq!(schema["additionalProperties"], json!(false));
        let required = schema["required"].as_array().unwrap();
        assert!(required.contains(&json!("source")));
        assert!(required.contains(&json!("output")));
        let props = schema["properties"].as_object().unwrap();
        for key in [
            "source",
            "output",
            "format",
            "bitrate_kbps",
            "gain_db",
            "workers",
            "resource_mode",
            "overwrite",
        ] {
            assert!(props.contains_key(key), "the schema declares {key}");
        }
        let defaults = crate::settings_registry::OPERATIONS
            .iter()
            .find(|op| op.0 == NAME)
            .expect("the operation is registered")
            .2;
        for key in props.keys() {
            if key == "source" || key == "output" {
                continue;
            }
            let document: Value = serde_json::from_str(defaults).unwrap();
            assert!(
                document.get(key).is_some(),
                "the saved defaults carry {key}"
            );
        }
    }

    #[test]
    fn validate_defaults_accepts_the_registry_document() {
        let defaults = crate::settings_registry::OPERATIONS
            .iter()
            .find(|op| op.0 == NAME)
            .expect("the operation is registered")
            .2;
        let document: Map<String, Value> = serde_json::from_str(defaults).unwrap();
        validate_defaults(&document).expect("the registry document is a valid default");
    }

    #[test]
    fn validate_defaults_rejects_paths_and_bad_values() {
        let mut document: Map<String, Value> = Map::new();
        document.insert("source".into(), json!("/tmp/x.caf"));
        let err = validate_defaults(&document).unwrap_err();
        assert!(err.contains("source"), "got: {err}");
        let mut document: Map<String, Value> = Map::new();
        document.insert("gain_db".into(), json!(1000.0));
        let err = validate_defaults(&document).unwrap_err();
        assert!(err.contains("gain_db"), "got: {err}");
        let mut document: Map<String, Value> = Map::new();
        document.insert("format".into(), json!("nope"));
        let err = validate_defaults(&document).unwrap_err();
        assert!(err.contains("format") || err.contains("nope"), "got: {err}");
    }

    #[test]
    fn settings_reject_out_of_range_values() {
        let mut x = json!({
            "source":"/tmp/x.caf","output":"/tmp/y.wav","format":"auto",
            "bitrate_kbps":0,"gain_db":0,"workers":0,
            "resource_mode":"auto","overwrite":false
        });
        settings(&x).expect("the defaults are valid");
        // Unbounded finite dB trims with finite 32-bit linear gain are accepted.
        x["gain_db"] = json!(36.0);
        settings(&x).expect("positive finite dB beyond 24 dB is valid");
        x["gain_db"] = json!(-48.0);
        settings(&x).expect("negative finite dB beyond -24 dB is valid");
        // Overflowing the 32-bit float amplitude ratio is rejected.
        x["gain_db"] = json!(1000.0);
        assert!(settings(&x).is_err());
        x["gain_db"] = json!(0.0);
        x["bitrate_kbps"] = json!("loud");
        assert!(settings(&x).is_err());
        x["bitrate_kbps"] = json!(0);
        x["format"] = json!("mod");
        assert!(settings(&x).is_err());
    }

    #[test]
    fn caf_audio_import_settings_retain_gain_and_requested_workers() {
        use crate::settings_registry::{SettingValue, SettingsRegistry};
        let key = "caf_audio_import";
        let mut registry = SettingsRegistry::new();
        let mut settings: Value = serde_json::from_str(&registry.get_text(key).unwrap()).unwrap();
        assert_eq!(settings["format"], "auto");
        assert_eq!(settings["bitrate_kbps"], 0);
        assert_eq!(settings["gain_db"], 0);
        assert_eq!(settings["workers"], 0);
        assert_eq!(settings["resource_mode"], "auto");
        assert_eq!(settings["overwrite"], false);
        settings["gain_db"] = json!(4.5);
        settings["bitrate_kbps"] = json!(192);
        settings["resource_mode"] = json!("performance");
        settings["workers"] = json!(513);
        settings["overwrite"] = json!(true);
        registry
            .set_user(key, SettingValue::Text(settings.to_string()))
            .unwrap();
        let loaded = SettingsRegistry::from_json(&registry.to_json_string()).unwrap();
        let saved: Value = serde_json::from_str(&loaded.get_text(key).unwrap()).unwrap();
        assert_eq!(settings, saved);
    }
}