//! Shared command, served and Operations-panel entry for speaker diarization.
mod advisory;
mod media;
mod publication;
mod subtitles;

use crate::memory_budget::{self, ResourceMode};
use disc_library::speaker_diarization::{self, Config, Turn};
use serde_json::{json, Value};
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};

type Stop<'a> = &'a (dyn Fn() -> bool + Sync);

fn check(stop: Stop<'_>) -> Result<(), String> {
    if stop() {
        Err("Speaker diarization cancelled".into())
    } else {
        Ok(())
    }
}

fn milliseconds(frames: usize, rate: u32) -> u64 {
    ((frames as u128 * 1000 + u128::from(rate / 2)) / u128::from(rate)) as u64
}

pub(crate) fn operation(x: &Value, cancel: Option<&AtomicBool>) -> Result<Value, String> {
    let stop = &|| {
        cancel.is_some_and(|c| c.load(Ordering::Acquire)) || disc_os_ffi::fs::shutdown_requested()
    };
    check(stop)?;
    crate::engine_cli::sync_memory_budget_settings()?;
    let mut budget = memory_budget::effective_config();
    if let Some(mode) = x["resource_mode"].as_str().filter(|s| *s != "auto") {
        budget.mode = ResourceMode::parse_strict(mode).ok_or("Unknown speaker resource_mode")?;
    }
    let _local = memory_budget::enter_local_config(budget);
    let size = |key: &str| {
        x[key]
            .as_u64()
            .and_then(|n| usize::try_from(n).ok())
            .ok_or_else(|| format!("Invalid speaker_diarization.{key}"))
    };
    let scalar = |key: &str| {
        x[key]
            .as_f64()
            .ok_or_else(|| format!("Invalid speaker_diarization.{key}"))
    };
    let mut config = Config {
        workers: size("workers")?,
        speaker_count: size("speaker_count")?,
        sensitivity: scalar("sensitivity")?,
        threshold_db: scalar("threshold_db")?,
        min_speech_ms: size("min_speech_ms")?,
        gap_ms: size("gap_ms")?,
        window_ms: size("window_ms")?,
        cluster_threshold: scalar("cluster_threshold")?,
        switch_penalty: scalar("switch_penalty")?,
    };
    config.validate()?;
    let track = size("track")?;
    let mut selected =
        speaker_diarization::selection(x["speakers"].as_str().ok_or("Expected speakers")?)?;
    let overwrite = x["overwrite"]
        .as_bool()
        .ok_or("Expected overwrite switch")?;
    let path = |key: &str| -> Result<Option<&Path>, String> {
        let Some(raw) = x.get(key) else {
            return Ok(None);
        };
        let path = Path::new(
            raw.as_str()
                .filter(|s| !s.trim().is_empty())
                .ok_or_else(|| format!("Missing {key} path"))?,
        );
        crate::audio_io::refuse_parent_dir_segments(path, key)?;
        Ok(Some(path))
    };
    let source = path("source")?.ok_or("Missing source")?;
    let subtitles = path("subtitles")?;
    let output = path("output")?;
    let report = path("report")?;
    let directory = path("tracks_dir")?;
    let inputs: Vec<_> = std::iter::once(source).chain(subtitles).collect();
    let recording = media::Recording::open(source, track, directory.is_some(), stop)?;
    let audio = &recording.audio;
    let rate = audio.sample_rate;
    let mut result = speaker_diarization::analyze(
        &audio.samples[recording.trim * audio.channels..],
        audio.channels,
        rate,
        &config,
        stop,
    )?;
    let mut ai = advisory::run(
        &config,
        &result,
        x.get("ai_assist").and_then(Value::as_bool).unwrap_or(true),
        x.get("ai_proposal_acceptance")
            .and_then(Value::as_bool)
            .unwrap_or(false),
        cancel,
    );
    check(stop)?;
    if let Some(updated) = ai.updated {
        match speaker_diarization::analyze(
            &audio.samples[recording.trim * audio.channels..],
            audio.channels,
            rate,
            &updated,
            stop,
        ) {
            Ok(next) => {
                config = updated;
                result = next;
            }
            Err(error) => {
                check(stop)?;
                ai.report["status"] = json!("rejected_by_engine");
                ai.report["accepted"] = json!(false);
                ai.report["message"] = json!(format!(
                    "The deterministic analyzer rejected the accepted proposal: {error}"
                ));
                ai.report["applied_parameters"] = Value::Null;
            }
        }
    }
    for t in &mut result.turns {
        t.start += recording.delay;
        t.end += recording.delay;
    }
    if let Some(id) = selected.iter().find(|&&s| s > result.speakers) {
        return Err(format!(
            "Speaker {id} was not found ({} detected)",
            result.speakers
        ));
    }
    if selected.is_empty() {
        selected.extend(1..=result.speakers);
    }
    if selected.is_empty() && (directory.is_some() || (output.is_some() && subtitles.is_none())) {
        return Err("No speech detected for the requested export".into());
    }
    let (cues, text) = subtitles::cues(subtitles, output, &result.turns, &selected, rate, stop)?;
    let mut stages = publication::Outputs::default();
    if let Some(path) = output {
        stages.text(path, &inputs, overwrite, text.as_bytes())?;
    }
    let mut tracks = Vec::new();
    if let Some(dir) = directory {
        for &id in &selected {
            check(stop)?;
            let path = dir.join(format!("speaker-{id}.wav"));
            let file = stages.add(&path, &inputs, overwrite)?;
            recording.write(file, id, &result.turns, stop)?;
            tracks.push(json!({"speaker":id,"path":path,"frames":recording.frames()}));
        }
    }
    let mut segments = Vec::new();
    for t in &result.turns {
        if t.speakers
            .iter()
            .any(|speaker| selected.binary_search(speaker).is_ok())
        {
            segments.push(json!({"speaker":t.speaker,"speakers":t.speakers,
                "start_frame":t.start,"end_frame":t.end,
                "start_ms":milliseconds(t.start,rate),"end_ms":milliseconds(t.end,rate)}));
        }
    }
    let response = json!({
        "source":source,"track":track,"video":recording.video,
        "language":String::from_utf8_lossy(&audio.language),"sample_rate":rate,"channels":audio.channels,
        "frames":recording.frames(),"duration_ms":milliseconds(recording.frames(),rate),
        "delay_frames":recording.delay,"trim_frames":recording.trim,
        "speaker_count":result.speakers,"selected_speakers":selected,
        "segments":segments,"cues":cues,"output":output,"tracks":tracks,"report":report,
        "workers":config.worker_slots(),"workers_used":result.workers_used,"resource_mode":budget.mode.key(),
        "execution":{"vector_backend":result.execution.vector_backend,
        "distance_kernels":result.execution.distance_kernels,
        "vector_kernels":result.execution.vector_kernels,
        "scalar_kernels":result.execution.scalar_kernels},
        "activity_db":result.activity_db,"ai":ai.report,
        "effective_settings":{
            "speaker_count":config.speaker_count,"sensitivity":config.sensitivity,
            "threshold_db":config.threshold_db,"min_speech_ms":config.min_speech_ms,
            "gap_ms":config.gap_ms,"window_ms":config.window_ms,
            "cluster_threshold":config.cluster_threshold,"switch_penalty":config.switch_penalty,
            "workers":config.workers
        },"settings":x
    });
    if let Some(path) = report {
        let json = serde_json::to_vec_pretty(&response).map_err(|e| e.to_string())?;
        stages.text(path, &inputs, overwrite, &json)?;
    }
    stages.publish(stop)?;
    Ok(response)
}

#[cfg(test)]
mod speaker_diarization_tests {
    use super::*;
    use std::{fs, sync::atomic::AtomicUsize};

    #[test]
    fn cancellation_and_a_late_collision_restore_the_group() {
        let _guard = crate::overrides::test_env_lock();
        let dir = crate::overrides::TestDataDir::new("speaker-publication");
        let first = dir.path.join("first.srt");
        let second = dir.path.join("second.wav");
        let third = dir.path.join("report.json");
        fs::write(&first, b"old cue").unwrap();
        fs::write(&second, b"old audio").unwrap();
        let stage = || {
            let mut group = publication::Outputs::default();
            for path in [&first, &second, &third] {
                group.text(path, &[], true, b"replacement").unwrap();
            }
            group
        };
        let count = AtomicUsize::new(0);
        let error = stage()
            .publish(&|| count.fetch_add(1, Ordering::SeqCst) == 3)
            .unwrap_err();
        assert!(error.contains("cancelled"));
        assert_eq!(fs::read(&first).unwrap(), b"old cue");
        assert_eq!(fs::read(&second).unwrap(), b"old audio");
        assert!(!third.exists());
        let group = stage();
        fs::write(&third, b"concurrent").unwrap();
        assert!(group.publish(&|| false).is_err());
        assert_eq!(fs::read(&first).unwrap(), b"old cue");
        assert_eq!(fs::read(&second).unwrap(), b"old audio");
        assert_eq!(fs::read(&third).unwrap(), b"concurrent");
        assert_eq!(fs::read_dir(&dir.path).unwrap().count(), 3);
        stage().publish(&|| false).unwrap();
        for path in [&first, &second, &third] {
            assert_eq!(fs::read(path).unwrap(), b"replacement");
        }
    }

    #[test]
    fn cancellable_dispatch_leaves_output_in_place() {
        let _guard = crate::overrides::test_env_lock();
        let dir = crate::overrides::TestDataDir::new("speaker-cancel");
        let output = dir.path.join("turns.srt");
        fs::write(&output, "original").unwrap();
        let body = json!({"source":"tests/fixtures/spoken_language/english_speech.mp3","output":output,"overwrite":true});
        let error = crate::engine_cli::operation_cancellable(
            "speaker_diarization",
            &body.to_string(),
            &AtomicBool::new(true),
        )
        .unwrap_err();
        assert!(error.contains("cancelled"), "{error}");
        assert_eq!(fs::read_to_string(output).unwrap(), "original");
    }

    #[test]
    fn subtitle_labels_use_total_overlap_without_moving_text_or_settings() {
        let _guard = crate::overrides::test_env_lock();
        let dir = crate::overrides::TestDataDir::new("speaker-cues");
        let path = dir.path.join("dialogue.vtt");
        let text="WEBVTT\n\nSTYLE\n::cue { color: white }\n\nNOTE scene\n\nline\n00:00.120 --> 00:02.000 align:start\nSome <i>words</i>\non two lines\n\n00:02.100 --> 00:02.500\n[bell]\n";
        fs::write(&path, text).unwrap();
        let turns = [
            Turn {
                speaker: 1,
                speakers: vec![1],
                start: 100,
                end: 700,
            },
            Turn {
                speaker: 2,
                speakers: vec![2],
                start: 700,
                end: 1500,
            },
            Turn {
                speaker: 1,
                speakers: vec![1],
                start: 1500,
                end: 1950,
            },
        ];
        let (cues, result) =
            subtitles::cues(Some(&path), Some(&path), &turns, &[1, 2], 1000, &|| false).unwrap();
        assert_eq!(result, text.replace("Some", "[Speaker 1] Some"));
        assert_eq!(cues[0]["start_ms"], 120);
        assert_eq!(cues[0]["end_ms"], 2000);
        assert!(cues[1]["speaker"].is_null());
        let (_, unselected) =
            subtitles::cues(Some(&path), Some(&path), &turns, &[2], 1000, &|| false).unwrap();
        assert_eq!(unselected, text);
    }
}
