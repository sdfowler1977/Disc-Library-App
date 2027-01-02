//! Lossless ReplayGain edits and non-destructive monitoring of the saved tags.
mod analysis;
mod publication;

use crate::audio_mastering::Soundtrack;
use crate::memory_budget::{self, BudgetLease, ResourceMode};
use disc_library::replay_gain::{edit, Album, Format, Tags};
use disc_os_ffi::audio_out::AudioOutputSink;
use serde_json::{json, Map, Value};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};

type R<T> = Result<T, String>;

/// The one treatment that keeps refusing a track whose header names no
/// channel layout. Every other value measures it: an undocumented layout has
/// no documented surround and no named LFE, so all of its channels count once.
pub(crate) const REQUIRE_LAYOUT: &str = "require_layout";

fn check(cancel: &AtomicBool) -> R<()> {
    if cancel.load(Ordering::Acquire)
        || crate::net::operation_cancelled()
        || disc_os_ffi::fs::shutdown_requested()
    {
        return Err("ReplayGain cancelled".into());
    }
    Ok(())
}

pub(crate) fn properties() -> Value {
    let path = json!({"type":"string","minLength":1});
    json!({
        "action":{"type":"string","enum":["analyze","write","read","remove","playback"]},
        "source":path, "sources":{"type":"array","minItems":1,"items":path},
        "output":path, "output_directory":path,
        "in_place":{"type":"boolean"}, "overwrite":{"type":"boolean"},
        "target_lufs":{"type":"number","description":"Reference loudness in LUFS (default -18)"},
        "peak_mode":{"type":"string","enum":["sample","true_peak"]},
        "undocumented_channels":{
            "type":"string","enum":["equal","require_layout"],
            "description":"Channels a header leaves unnamed: equal (the default) measures every one of them at weight 1.0 and drops none, because an undocumented layout names no surround and no LFE; require_layout keeps refusing such a track until the file declares a channel layout. Declared layouts are never affected."},
        "playback_mode":{"type":"string","enum":["track","album","off"]},
        "preamp_db":{"type":"number"}, "prevent_clipping":{"type":"boolean"},
        "hardware":{"type":"boolean"},
        "album_title":{"type":"string","minLength":1,
            "description":"Album title written beside the gain tags (write action)"},
        "album_artist":{"type":"string","minLength":1,
            "description":"Album artist written beside the gain tags (write action)"},
        "workers":{"type":"integer","minimum":0,"description":"0 uses available CPU cores"},
        "resource_mode":{"type":"string","enum":["auto","standard","performance","yolo"]}
    })
}

pub(crate) fn validate_defaults(values: &Map<String, Value>) -> R<()> {
    for key in values.keys() {
        if !matches!(
            key.as_str(),
            "target_lufs"
                | "peak_mode"
                | "undocumented_channels"
                | "playback_mode"
                | "preamp_db"
                | "prevent_clipping"
                | "hardware"
                | "workers"
                | "resource_mode"
        ) {
            return Err(format!("Provide {key} with the ReplayGain request"));
        }
    }
    crate::operation_contract::check("replay_gain_tagging", &Value::Object(values.clone()), true)
}

fn path(value: &Value) -> R<PathBuf> {
    let text = value
        .as_str()
        .filter(|s| !s.trim().is_empty())
        .ok_or("Expected a nonempty path")?;
    let path = PathBuf::from(text);
    crate::audio_io::refuse_parent_dir_segments(&path, "ReplayGain")?;
    Ok(path)
}

fn inputs(x: &Value) -> R<Vec<(PathBuf, publication::Snapshot)>> {
    let values: &[Value] = match (x.get("source"), x.get("sources").and_then(Value::as_array)) {
        (Some(one), None) => std::slice::from_ref(one),
        (None, Some(many)) if !many.is_empty() => many,
        _ => return Err("Provide one source or a nonempty sources list in album order".into()),
    };
    let mut files: Vec<(PathBuf, publication::Snapshot)> = Vec::new();
    for value in values {
        let p = path(value)?;
        let snap = publication::source(&p)?;
        let canonical = p.canonicalize().map_err(|e| e.to_string())?;
        if files
            .iter()
            .any(|(s, existing)| s == &canonical || existing.same_identity(&snap))
        {
            return Err(format!("Duplicate album source: {}", p.display()));
        }
        files.push((canonical, snap));
    }
    Ok(files)
}

fn outputs(
    x: &Value,
    inputs: &[(PathBuf, publication::Snapshot)],
    modify: bool,
    in_place: bool,
) -> R<Vec<PathBuf>> {
    let out = x.get("output").map(path).transpose()?;
    let directory = x.get("output_directory").map(path).transpose()?;
    if !modify {
        if in_place || out.is_some() || directory.is_some() || x["overwrite"] == true {
            return Err("Output paths and replacement options require write or remove".into());
        }
        return Ok(Vec::new());
    }
    match (out, directory, in_place) {
        (Some(p), None, false) if inputs.len() == 1 => Ok(vec![p]),
        (None, Some(dir), false) => Ok(inputs
            .iter()
            .map(|(p, _)| dir.join(p.file_name().unwrap()))
            .collect()),
        (None, None, true) => Ok(inputs.iter().map(|(p, _)| p.clone()).collect()),
        _ => Err(
            "Choose output for one file, output_directory for copies, or in_place for source edits"
                .into(),
        ),
    }
}

fn tags(t: Tags, album: &Album) -> Value {
    json!({"track_gain_db":t.track_gain_db,"track_peak":t.track_peak,
        "album_gain_db":t.album_gain_db,"album_peak":t.album_peak,
        "album_title":album.title,"album_artist":album.artist})
}

/// The album identity a request names, checked before it reaches a tag writer.
fn album_identity(x: &Value, action: &str) -> R<Option<Album>> {
    let title = identity_field(x.get("album_title"), "album_title")?;
    let artist = identity_field(x.get("album_artist"), "album_artist")?;
    if title.is_none() && artist.is_none() {
        return Ok(None);
    }
    if action != "write" {
        let field = if title.is_some() { "album_title" } else { "album_artist" };
        return Err(format!("{field}: Only the write action writes an album identity"));
    }
    Ok(Some(Album { title, artist }))
}

/// One album field, checked before it reaches a tag writer.
fn identity_field(value: Option<&Value>, field: &str) -> R<Option<String>> {
    let Some(value) = value else {
        return Ok(None);
    };
    let Some(text) = value.as_str() else {
        return Err(format!("{field}: Expected a text value"));
    };
    let text = text.trim();
    if text.is_empty() {
        return Err(format!("{field}: Expected a nonempty value"));
    }
    if text.chars().any(|c| c.is_control()) {
        return Err(format!("{field}: Expected a value without control characters"));
    }
    Ok(Some(text.to_owned()))
}

/// True when the file carries the album identity the request names.
fn identity_written(requested: Option<&Album>, saved: &Album) -> bool {
    let Some(requested) = requested else {
        return true;
    };
    requested
        .title
        .as_deref()
        .is_none_or(|title| saved.title.as_deref() == Some(title))
        && requested
            .artist
            .as_deref()
            .is_none_or(|artist| saved.artist.as_deref() == Some(artist))
}

fn gain(target: f64, loudness: Option<f64>) -> f64 {
    // If no signal passes the gate, leave the level alone.
    loudness.map_or(0.0, |l| target - l)
}

fn playback(track: &Soundtrack, saved: Tags, x: &Value, cancel: &AtomicBool) -> R<Value> {
    let mode = x["playback_mode"].as_str().unwrap_or("track");
    let (used, db, peak) = match mode {
        "off" => ("off", None, None),
        "album" if saved.album_gain_db.is_some() => {
            ("album", saved.album_gain_db, saved.album_peak)
        }
        _ if saved.track_gain_db.is_some() => ("track", saved.track_gain_db, saved.track_peak),
        _ if saved.album_gain_db.is_some() => ("album", saved.album_gain_db, saved.album_peak),
        _ => ("untagged", None, None),
    };
    let requested = db.map_or(0.0, |v| v + x["preamp_db"].as_f64().unwrap_or(0.0));
    let mut factor = 10f64.powf(requested / 20.0);
    let mut limited = false;
    if db.is_some() && x["prevent_clipping"] != false {
        // Never trust an absent or stale tag to protect the monitor.
        let mut maximum = peak.unwrap_or(0.0);
        for chunk in track.samples.chunks(65536) {
            check(cancel)?;
            maximum = chunk.iter().fold(maximum, |a, s| a.max(f64::from(s.abs())));
        }
        if maximum > 0.0 && factor > 1.0 / maximum {
            factor = 1.0 / maximum;
            limited = true;
        }
    }
    if !factor.is_finite() || factor <= 0.0 {
        return Err("Unrepresentable playback gain".into());
    }
    let channels = u16::try_from(track.channels).map_err(|_| "Invalid playback channel count")?;
    let mut sink = AudioOutputSink::open(track.sample_rate, x["hardware"] != false);
    let hardware = sink.stats().hardware_active;
    let start = std::time::Instant::now();
    let mut rendered = 0;
    let mut output_peak = 0.0_f64;
    let mut pcm = Vec::new();
    for chunk in track
        .samples
        .chunks((track.sample_rate as usize / 50).max(1) * track.channels)
    {
        if let Err(e) = check(cancel) {
            sink.pause_and_flush();
            return Err(e);
        }
        pcm.clear();
        for sample in chunk {
            let s = (f64::from(*sample) * factor * 32768.0).round() as i16;
            output_peak = output_peak.max(f64::from(s).abs() / 32768.0);
            pcm.push(s);
        }
        sink.write_pcm_i16(&pcm, track.sample_rate, channels);
        rendered += chunk.len() / track.channels;
        if hardware {
            let due =
                std::time::Duration::from_secs_f64(rendered as f64 / track.sample_rate as f64);
            std::thread::sleep(due.saturating_sub(start.elapsed()));
        }
    }
    let stats = sink.stats();
    Ok(
        json!({"mode":mode,"used":used,"saved_gain_db":db,"requested_gain_db":requested,
        "applied_gain_db":20.0*factor.log10(),"multiplier":factor,"clip_prevented":limited,
        "output_peak":output_peak,"backend":stats.backend,"hardware_active":stats.hardware_active,
        "frames_written":stats.samples_written,"sample_rate":stats.sample_rate,"channels":stats.channels}),
    )
}

fn read_track(source: &Path, format: Format, data: &[u8]) -> R<Soundtrack> {
    use disc_library::audio_codecs::{aiff, flac, ogg};
    let pcm = match format {
        Format::Wave => return crate::audio_mastering::decode_wave(data),
        Format::Flac => {
            let track = flac::decode_flac(data)?;
            let frames = u64::from_be_bytes(data[18..26].try_into().unwrap()) & 0xf_ffff_ffff;
            if frames > 0 && frames != track.frames() as u64 {
                return Err("Incomplete FLAC audio".into());
            }
            track
        }
        Format::Aiff => aiff::decode_aiff(data)?,
        Format::Mpeg => {
            return crate::footage::pcm_from_mp2(disc_library::replay_gain::elementary_body(data)?)
        }
        Format::Adts => {
            return crate::footage::decode_adts(disc_library::replay_gain::elementary_body(data)?)
        }
        Format::Vorbis | Format::OggOpus | Format::OggFlac => {
            ogg::decode_ogg(data)?.pop().ok_or("No Ogg audio")?
        }
        Format::Mp4 => {
            let (mut program, _) = crate::audio_io::read_media_container_order(source)?;
            if program.audio.len() != 1 || program.has_video() {
                return Err("Expected one audio stream in an audio-only MP4".into());
            }
            return Ok(program.audio.remove(0));
        }
    };
    Ok(Soundtrack::new(pcm.sample_rate, pcm.channels, pcm.samples))
}

fn reserve(source: &Path, mode: ResourceMode) -> R<BudgetLease> {
    let (bytes, pcm) = crate::conversion_resources::audio_footprint(source);
    BudgetLease::reserve(
        "replay_gain_tagging",
        bytes.saturating_mul(3).saturating_add(pcm),
        mode.is_yolo(),
    )
}

pub(crate) fn operation(x: &Value, cancel: &AtomicBool) -> R<Value> {
    check(cancel)?;
    crate::operation_contract::check("replay_gain_tagging", x, false)?;
    let action = x["action"].as_str().unwrap_or("analyze");
    let modify = matches!(action, "write" | "remove");
    let analyzing = matches!(action, "write" | "analyze");
    let identity = album_identity(x, action)?;
    let named = identity.clone().unwrap_or_default();
    let target = x["target_lufs"].as_f64().unwrap_or(-18.0);
    let true_peak = x["peak_mode"] == "true_peak";
    let undocumented = match x["undocumented_channels"].as_str() {
        None | Some("equal") => "equal",
        Some(REQUIRE_LAYOUT) => REQUIRE_LAYOUT,
        Some(other) => {
            return Err(format!("Unknown undocumented channel treatment: {other}"))
        }
    };
    let mut config = memory_budget::effective_config();
    if let Some(mode) = x["resource_mode"]
        .as_str()
        .and_then(ResourceMode::parse_strict)
    {
        config.mode = mode;
    }
    let _policy = memory_budget::enter_local_config(config);
    let requested = usize::try_from(x["workers"].as_u64().unwrap_or(0))
        .map_err(|_| "Worker count exceeds address space")?;
    let workers = if requested == 0 {
        memory_budget::host_cpu_cores()
    } else {
        requested
    };
    let in_place = x["in_place"] == true;
    let sources = inputs(x)?;
    let destinations = outputs(x, &sources, modify, in_place)?;
    let mut album = analysis::Program::default();
    let mut rows = Vec::new();
    let mut measured = Vec::new();
    for (source, before) in &sources {
        check(cancel)?;
        let _lease = reserve(source, config.mode)?;
        let data = crate::conversion_resources::read(source)?;
        let inspect = edit(&data, None, None)
            .or_else(|e| {
                if modify {
                    edit(&data, Some(Tags::default()), None)
                } else {
                    Err(e)
                }
            })
            .map_err(|e| format!("{}: {e}", source.display()))?;
        let track = read_track(source, inspect.format, &data)
            .map_err(|e| format!("{}: {e}", source.display()))?;
        drop(data);
        if track.frames() == 0
            || (analyzing && !crate::loudness_normalizer::supports_weighting(track.sample_rate))
            || track.samples.len() % track.channels != 0
            || track.samples.iter().any(|s| !s.is_finite())
        {
            return Err(format!(
                "Invalid audio or insufficient sample rate for K-weighting: {}",
                source.display()
            ));
        }
        check(cancel)?;
        let mut row = json!({"source":source,"format":inspect.format.label(),"frames":track.frames(),
            "sample_rate":track.sample_rate,"channels":track.channels,
            "tags":tags(inspect.saved, &inspect.saved_album)});
        if analyzing {
            let program = album.measure(
                &track,
                inspect.format == Format::Vorbis,
                true_peak,
                workers,
                undocumented,
                cancel,
            )?;
            let loudness = program.loudness();
            row["integrated_lufs"] = json!(loudness);
            // Say what was done with the channels the header never named so a
            // measured result is never mistaken for a declared-layout one.
            if let Some((channels, weight)) = program.undocumented {
                row["channel_weighting"] = json!({
                    "declared_layout":false,
                    "mode":undocumented,
                    "channels":channels,
                    "weight":weight,
                    "dropped_channels":0,
                    "reference":"ReplayGain 2.0 and ITU-R BS.1770-4 Annex 1: an undocumented layout names no surround and no LFE, so every channel carries weight 1.0 and none is excluded"});
            }
            measured.push((gain(target, loudness), program.peak));
        } else if action == "playback" {
            row["playback"] = playback(&track, inspect.saved, x, cancel)?;
        }
        publication::unchanged(source, before)?;
        rows.push(row);
    }
    let album_lufs = album.loudness();
    let album_gain = gain(target, album_lufs);
    let mut stages = Vec::new();
    for (i, (source, before)) in sources.iter().enumerate() {
        check(cancel)?;
        let mut replacement = Tags::default();
        if analyzing {
            replacement = Tags {
                track_gain_db: Some(measured[i].0),
                track_peak: Some(measured[i].1),
                album_gain_db: Some(album_gain),
                album_peak: Some(album.peak),
            };
            rows[i]["analysis"] = tags(replacement, &named);
        }
        if modify {
            let dest = &destinations[i];
            let stage =
                publication::Stage::new(dest, &sources, &stages, x["overwrite"] == true, in_place)?;
            let _lease = reserve(source, config.mode)?;
            let data = crate::conversion_resources::read(source)?;
            publication::unchanged(source, before)?;
            let result = edit(&data, Some(replacement), identity.as_ref())?;
            drop(data);
            let verified = edit(&result.bytes, None, None)?;
            if verified.format != result.format
                || !replacement.matches_encoded(verified.saved)
                || !identity_written(identity.as_ref(), &verified.saved_album)
            {
                return Err(format!(
                    "ReplayGain verification failed for {}",
                    source.display()
                ));
            }
            stage.write(&result.bytes, cancel)?;
            rows[i]["tags"] = tags(verified.saved, &verified.saved_album);
            rows[i]["output"] = json!(dest);
            stages.push(stage);
        }
    }
    let result = json!({"action":action,"tracks":rows,"workers":workers,"requested_workers":requested,
        "analysis_threads":album.threads,"resource_mode":config.mode.key(),
        "album": analyzing.then(||json!({"integrated_lufs":album_lufs,"gain_db":album_gain,"peak":album.peak,
            "target_lufs":target,"peak_mode":if true_peak {"true_peak"} else {"sample"},
            "title":named.title,"artist":named.artist}))});
    publication::commit(&mut stages, cancel)?;
    Ok(result)
}
