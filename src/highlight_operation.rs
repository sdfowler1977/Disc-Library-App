//! Request boundary shared by the operations panel, command line and server.
use super::{Path, R, Value, json};
use disc_library::live_highlight_clips::{
    self as clips, AudioFormat, Container, Feed, Orientation, OutputDepth, RateControl, Settings,
    VideoCodec,
};
use std::sync::atomic::{AtomicBool, Ordering};

pub const NAME: &str = "live_highlight_clips";

pub fn allowed(action: &str, key: &str) -> bool {
    match key {
        "action" => action != "defaults",
        "source" => action == "process",
        "feed" => action == "start",
        "output" => matches!(action, "process" | "start"),
        "prefix" | "sensitivity" | "audio_weight" | "visual_weight" | "baseline_ms"
        | "pre_roll_ms" | "post_roll_ms" | "merge_gap_ms" | "orientation" | "focus_x"
        | "focus_y" | "workers" | "yolo" | "container" | "video_codec" | "rate_control"
        | "quality" | "video_bitrate_kbps" | "max_bitrate_kbps" | "keyframe_interval"
        | "output_depth" | "audio_codec" | "audio_bitrate_kbps" => {
            matches!(action, "process" | "start" | "defaults")
        }
        _ => false,
    }
}

pub fn validate(input: &Value, defaults: bool) -> R<()> {
    let action = if defaults {
        "defaults"
    } else {
        input["action"].as_str().unwrap_or("process")
    };
    for key in input.as_object().ok_or("Expected an object")?.keys() {
        if !allowed(action, key) {
            return Err(format!("Unexpected {key} for highlight {action}"));
        }
    }
    if defaults {
        options(input)?.validate()?;
    }
    Ok(())
}

fn opt_u32(x: &Value, key: &str, default: u32) -> R<u32> {
    match x.get(key) {
        None | Some(Value::Null) => Ok(default),
        Some(v) => v
            .as_u64()
            .and_then(|n| u32::try_from(n).ok())
            .ok_or_else(|| format!("Invalid {key}")),
    }
}

fn opt_u64(x: &Value, key: &str, default: u64) -> R<u64> {
    match x.get(key) {
        None | Some(Value::Null) => Ok(default),
        Some(v) => v.as_u64().ok_or_else(|| format!("Invalid {key}")),
    }
}

fn opt_f64(x: &Value, key: &str, default: f64) -> R<f64> {
    match x.get(key) {
        None | Some(Value::Null) => Ok(default),
        Some(v) => v.as_f64().ok_or_else(|| format!("Invalid {key}")),
    }
}

fn opt_str<'a>(x: &'a Value, key: &str, default: &'a str) -> R<&'a str> {
    match x.get(key) {
        None | Some(Value::Null) => Ok(default),
        Some(v) => v.as_str().ok_or_else(|| format!("Invalid {key}")),
    }
}

fn options(x: &Value) -> R<Settings> {
    let base = Settings::default();
    let workers = match x.get("workers") {
        None | Some(Value::Null) => 0usize,
        Some(v) => v
            .as_u64()
            .ok_or("Invalid workers")?
            .try_into()
            .map_err(|_| "Worker count overflow")?,
    };
    let yolo = match x.get("yolo") {
        None | Some(Value::Null) => base.yolo,
        Some(v) => v.as_bool().ok_or("Invalid yolo")?,
    };
    Ok(Settings {
        prefix: opt_str(x, "prefix", &base.prefix)?.into(),
        sensitivity: opt_f64(x, "sensitivity", base.sensitivity)?,
        audio_weight: opt_f64(x, "audio_weight", base.audio_weight)?,
        visual_weight: opt_f64(x, "visual_weight", base.visual_weight)?,
        baseline_ms: opt_u64(x, "baseline_ms", base.baseline_ms)?,
        pre_roll_ms: opt_u64(x, "pre_roll_ms", base.pre_roll_ms)?,
        post_roll_ms: opt_u64(x, "post_roll_ms", base.post_roll_ms)?,
        merge_gap_ms: opt_u64(x, "merge_gap_ms", base.merge_gap_ms)?,
        orientation: match opt_str(x, "orientation", "source")? {
            "source" => Orientation::Source,
            "landscape" => Orientation::Landscape,
            "portrait" => Orientation::Portrait,
            _ => return Err("Choose source, portrait or landscape".into()),
        },
        focus_x: opt_f64(x, "focus_x", base.focus_x)?,
        focus_y: opt_f64(x, "focus_y", base.focus_y)?,
        workers,
        yolo,
        container: Container::parse(opt_str(x, "container", base.container.key())?)?,
        video_codec: VideoCodec::parse(opt_str(x, "video_codec", base.video_codec.key())?)?,
        rate_control: RateControl::parse(opt_str(x, "rate_control", base.rate_control.key())?)?,
        quality: opt_f64(x, "quality", base.quality)?,
        video_bitrate_kbps: opt_u32(x, "video_bitrate_kbps", base.video_bitrate_kbps)?,
        max_bitrate_kbps: opt_u32(x, "max_bitrate_kbps", base.max_bitrate_kbps)?,
        keyframe_interval: opt_u32(x, "keyframe_interval", base.keyframe_interval)?,
        output_depth: OutputDepth::parse(opt_str(x, "output_depth", base.output_depth.key())?)?,
        audio_codec: AudioFormat::parse(opt_str(x, "audio_codec", base.audio_codec.key())?)?,
        audio_bitrate_kbps: opt_u32(x, "audio_bitrate_kbps", base.audio_bitrate_kbps)?,
    })
}

pub fn operation(x: &Value, cancel: &AtomicBool) -> R<Value> {
    if cancel.load(Ordering::Acquire) {
        return Err("Highlight clipping cancelled".into());
    }
    let action = x["action"].as_str().unwrap_or("process");
    let path = |key: &str| {
        x[key]
            .as_str()
            .filter(|s| !s.trim().is_empty())
            .map(Path::new)
            .ok_or_else(|| format!("Provide {key} for highlight {action}"))
    };
    let status = match action {
        "status" => clips::status(),
        "cancel" => clips::cancel()?,
        "stop" => clips::stop()?,
        "start" | "process" => {
            super::sync_memory_budget_settings()?;
            let settings = options(x)?;
            let output = path("output")?;
            if action == "start" {
                let feed = if x["feed"] == "stream" {
                    Feed::Stream
                } else {
                    Feed::Capture
                };
                clips::start(feed, output, settings)?
            } else {
                let report = clips::process(path("source")?, output, settings, cancel)?;
                clips::Status {
                    state: "complete",
                    feed: None,
                    report,
                    error: None,
                }
            }
        }
        _ => return Err(format!("Unknown highlight action {action}")),
    };
    let report = status.report;
    // Guard against division by zero when idle Report::default() has timescale 0.
    let ms = |t: u64| t as f64 * 1000.0 / f64::from(report.timescale.max(1));
    let clips = report
        .clips
        .iter()
        .map(|c| {
            json!({
                "path":c.path,"start_ticks":c.start,"end_ticks":c.end,
                "start_ms":ms(c.start),"end_ms":ms(c.end),"duration_ms":ms(c.end-c.start),
                "first_event_ms":ms(c.first_event),"last_event_end_ms":ms(c.last_event),
                "events":c.events,"audio_rise":c.peak_audio,"visual_rise":c.peak_visual,
                "width":c.width,"height":c.height,"frames":c.frames,
                "audio_frames":c.audio_frames,"bytes":c.bytes,
                "container":c.container.key(),"video_codec":c.video_codec.key(),
                "rate_control":c.rate_control.key(),"audio_codec":c.audio_codec.key(),
                "bit_depth":c.bit_depth
            })
        })
        .collect::<Vec<_>>();
    Ok(json!({
        "operation": NAME, "action":action,"state":status.state,"error":status.error,
        "feed":status.feed.map(|f|match f {Feed::Capture=>"capture",Feed::Stream=>"stream"}),
        "frames":report.frames, "timescale":report.timescale,"events":report.events,
        "pending":report.pending,"clip_count":clips.len(),"clips":clips,
        "workers":report.workers,"workers_used":report.workers_used
    }))
}
