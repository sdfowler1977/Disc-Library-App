//! Request boundary shared by the operations panel, command line and server.
use super::{json, Path, Value, R};
use disc_library::live_highlight_clips::{self as clips, Feed, Orientation, Settings};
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
        | "focus_y" | "workers" | "yolo" => matches!(action, "process" | "start" | "defaults"),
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

fn options(x: &Value) -> R<Settings> {
    let base = Settings::default();
    Ok(Settings {
        prefix: x["prefix"].as_str().unwrap_or(&base.prefix).into(),
        sensitivity: x["sensitivity"].as_f64().unwrap_or(base.sensitivity),
        audio_weight: x["audio_weight"].as_f64().unwrap_or(base.audio_weight),
        visual_weight: x["visual_weight"].as_f64().unwrap_or(base.visual_weight),
        baseline_ms: x["baseline_ms"].as_u64().unwrap_or(base.baseline_ms),
        pre_roll_ms: x["pre_roll_ms"].as_u64().unwrap_or(base.pre_roll_ms),
        post_roll_ms: x["post_roll_ms"].as_u64().unwrap_or(base.post_roll_ms),
        merge_gap_ms: x["merge_gap_ms"].as_u64().unwrap_or(base.merge_gap_ms),
        orientation: match x["orientation"].as_str().unwrap_or("source") {
            "source" => Orientation::Source,
            "landscape" => Orientation::Landscape,
            "portrait" => Orientation::Portrait,
            _ => return Err("Choose source, portrait or landscape".into()),
        },
        focus_x: x["focus_x"].as_f64().unwrap_or(base.focus_x),
        focus_y: x["focus_y"].as_f64().unwrap_or(base.focus_y),
        workers: x["workers"]
            .as_u64()
            .unwrap_or(0)
            .try_into()
            .map_err(|_| "Worker count overflow")?,
        yolo: x["yolo"].as_bool().unwrap_or(false),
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
                "audio_frames":c.audio_frames,"bytes":c.bytes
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
