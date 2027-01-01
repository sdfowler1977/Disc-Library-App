//! Stream import of IRCAM sound files (`.sf`) into the library audio pipeline.
//!
//! The in-house pure-Rust IRCAM decoder (`disc_library::audio_codecs::ircam`)
//! reads the masked-marker container header — big- or little-endian, 16-bit
//! PCM, 32-bit PCM, 32-bit float, mu-law or A-law — and decodes the sample
//! data across whole frame ranges on the multicore CPU pool. An explicit
//! worker count is always honored; zero selects the automatic budget-driven
//! count. The decoded programme is then published through the library's
//! verified audio writer (`audio_io::write_media`) into any supported library
//! format, with the output extension selecting the format unless an explicit
//! `format` overrides it. Writes stage into a private sibling directory and
//! publish atomically, so a failed import never leaves a half-written output.
//!
//! Every operational parameter (source, output, format, bitrate_kbps,
//! gain_db, workers, resource_mode, overwrite) is runtime-configurable from
//! the CLI (`--ircam-audio-import`), the served RPC tool, and the GUI
//! operations panel.

use std::fs::{self, File};
use std::io::Read;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::Instant;

use disc_library::audio_codecs::ircam::{self, IrcamEndianness, HEADER_SIZE};
use disc_library::audio_codecs::{AudioFormat, PcmTrack};
use serde_json::{json, Map, Value};

use crate::audio_io::{self, MediaProgram};
use crate::audio_mastering::Soundtrack;
use crate::disc::{Io, R};
use crate::memory_budget::{self, ResourceMode};

/// The registered operation name.
pub const NAME: &str = "ircam_audio_import";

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
        .ok_or("Missing IRCAM import settings")?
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
            let dir = parent.join(format!(".ircam-import-{}-{id}", std::process::id()));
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

/// Stream-import one IRCAM `.sf` file: decode with the in-house multicore
/// reader, apply the optional gain trim, and publish the result through the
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
    let file_len = metadata.len();
    let head = read_header(source)?;
    if !ircam::looks_like_ircam(&head) {
        return Err("Source is not an IRCAM sound file".into());
    }
    let header = ircam::parse_header(&head, file_len)?;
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
    let mut reader = File::open(source).msg()?;
    let track = ircam::decode_ircam_streaming(&mut reader, file_len, workers, stop)?;
    let track = if settings.gain_db != 0.0 {
        let factor = 10f64.powf(settings.gain_db / 20.0) as f32;
        let samples = track.samples.iter().map(|sample| sample * factor).collect();
        PcmTrack::new(track.sample_rate, track.channels, samples)
    } else {
        track
    };
    let soundtrack = Soundtrack::new(track.sample_rate, track.channels, track.samples);
    let program = MediaProgram::audio_only(vec![soundtrack]);
    let stage = Staging::new(output)?;
    let receipt = audio_io::write_media(&stage.0, &program, None, settings.bitrate_kbps)?;
    stage.publish(output, settings.overwrite, stop)?;
    let duration_ms = (header.duration_seconds() * 1000.0).round() as u64;
    Ok(json!({
        "operation": NAME,
        "source": source,
        "output": output,
        "format": receipt.format.extension(),
        "encoding": header.encoding.label(),
        "endianness": if header.endianness == IrcamEndianness::Big { "big" } else { "little" },
        "sample_rate": header.sample_rate,
        "channels": header.channels,
        "frames": header.frames,
        "duration_ms": duration_ms,
        "audio_tracks": receipt.audio_tracks,
        "gain_db": settings.gain_db,
        "bitrate_kbps": settings.bitrate_kbps,
        "requested_workers": requested,
        "workers": workers,
        "resource_mode": budget.mode.key(),
        "elapsed_ms": started.elapsed().as_millis() as u64
    }))
}

/// Read up to the IRCAM header size from the source, zero-filling a short
/// file so the scoped header parser reports the truncation itself.
fn read_header(source: &Path) -> R<Vec<u8>> {
    let mut head = vec![0u8; HEADER_SIZE];
    let mut file = File::open(source).msg()?;
    let mut filled = 0usize;
    while filled < head.len() {
        match file.read(&mut head[filled..]) {
            Ok(0) => break,
            Ok(n) => filled += n,
            Err(ref e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(e) => return Err(format!("Cannot read source {}: {e}", source.display())),
        }
    }
    Ok(head)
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
        document.insert("source".into(), json!("/tmp/x.sf"));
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
            "source":"/tmp/x.sf","output":"/tmp/y.wav","format":"auto",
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
}
