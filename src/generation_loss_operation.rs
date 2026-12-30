//! Operations protocol for the read-only scanner and optional JSON sidecar.
use disc_library::generation_loss::{analyze, check_cancel, Options, Shot};
use serde_json::{json, Value};
use std::{
    fs,
    path::{Path, PathBuf},
    sync::atomic::{AtomicBool, AtomicUsize, Ordering},
};

type Result<T> = std::result::Result<T, String>;

#[derive(Default)]
pub(crate) struct Progress {
    pub cancel: AtomicBool,
    pub frames: AtomicUsize,
}

impl Progress {
    pub fn status(&self) -> String {
        if self.cancel.load(Ordering::Acquire) {
            "Cancelling analysis…".into()
        } else {
            format!(
                "Analyzing compression · {} frames",
                self.frames.load(Ordering::Relaxed)
            )
        }
    }
}

fn shot(s: &Shot) -> Value {
    let gops: Vec<_> = s
        .keyframes
        .windows(2)
        .map(|pair| pair[1] - pair[0])
        .collect();
    let restore = s.deblock_percent > 0 || s.dering_percent > 0;
    json!({
        "start_frame":s.start_frame, "end_frame":s.end_frame, "start_tick":s.start_tick,
        "end_tick":s.end_tick, "width":s.width,"height":s.height,"bit_depth":s.bit_depth,
        "affected":s.affected, "severity":s.severity,
        "suspected_double_compression":s.suspected_double_compression,
        "double_compression_score":s.double_compression_score,
        "gop":{"keyframes":s.keyframes,"intervals":gops,"b_frames":s.b_frames,"coded_bytes":s.coded_bytes,
            "prediction_period":s.prediction_period,"prediction_score":s.prediction_score},
        "quantization":{"histogram":s.quantizers,"mean":s.mean_quantizer,
            "minimum":s.quantizers.keys().next(),"maximum":s.quantizers.keys().next_back(),
            "standard_deviation":s.quantizer_deviation,
            "coded_ac_samples":s.coded_ac_samples,"coded_comb":s.coded_comb,"coded_period":s.coded_period,
            "decoded_ac_samples":s.decoded_ac_samples,"decoded_comb":s.decoded_comb,"decoded_period":s.decoded_period},
        "artifacts":{"block_excess_4":s.block_excess[0],"block_excess_8":s.block_excess[1],
            "block_excess_16":s.block_excess[2],"ringing":s.ringing},
        "recommendation":{"mode":if restore {"restoration_preview"} else {"stream_copy"},
            "preserve_original":"stream_copy","deblock_percent":s.deblock_percent,"dering_percent":s.dering_percent}
    })
}

struct Staged(PathBuf);
impl Drop for Staged {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.0);
    }
}

fn publish(path: &Path, replace: bool, result: &Value, cancel: &AtomicBool) -> Result<()> {
    let (temp, mut file) = crate::media_pipeline::mp4::open_unique_scratch_file(path, "analysis")?;
    let guard = Staged(temp);
    serde_json::to_writer_pretty(&mut file, result).map_err(|e| format!("Write report: {e}"))?;
    file.sync_all().map_err(|e| format!("Sync report: {e}"))?;
    drop(file);
    check_cancel(cancel)?;
    if replace {
        fs::rename(&guard.0, path).map_err(|e| format!("Replace report: {e}"))
    } else {
        disc_os_ffi::fs::atomic_move_no_replace(&guard.0, path)
            .map_err(|e| format!("Publish report: {e}"))
    }
}

pub(crate) fn operation(x: &Value, cancel: &AtomicBool, frames: &AtomicUsize) -> Result<Value> {
    check_cancel(cancel)?;
    let source = Path::new(x["source"].as_str().ok_or("A video source is required")?);
    let output = x["output"].as_str().map(Path::new);
    let overwrite = x["overwrite"].as_bool().unwrap_or(false);
    if let Some(path) = output {
        if path == source || disc_os_ffi::fs::same_file_identity(source, path) {
            return Err("Report output must differ from the source video".into());
        }
        if !path
            .extension()
            .is_some_and(|e| e.eq_ignore_ascii_case("json"))
        {
            return Err("Report output needs a .json extension".into());
        }
        if let Ok(meta) = fs::symlink_metadata(path) {
            if !meta.is_file() {
                return Err("Report output must be a regular file".into());
            }
            if !overwrite {
                return Err("Report already exists. Choose a new path or allow overwrite".into());
            }
        }
    } else if overwrite {
        return Err("Overwrite requires a report output path".into());
    }
    let number = |key: &str| {
        x[key]
            .as_u64()
            .and_then(|n| usize::try_from(n).ok())
            .ok_or_else(|| format!("Invalid {key}"))
    };
    let options = Options {
        frame_start: number("frame_start")?,
        frame_count: number("frame_count")?,
        workers: number("workers")?,
        min_repetitions: number("min_repetitions")?,
        sensitivity: x["sensitivity"].as_f64().ok_or("Invalid sensitivity")?,
        cut_threshold: x["cut_threshold"].as_f64().ok_or("Invalid cut_threshold")?,
        yolo: x["yolo"].as_bool().ok_or("Invalid yolo setting")?,
    };
    let analysis = analyze(source, options, cancel, frames)?;
    let mut shots = Vec::new();
    let mut affected = Vec::new();
    let mut double = 0;
    let mut severity = 0.0f64;
    for (index, s) in analysis.shots.iter().enumerate() {
        check_cancel(cancel)?;
        if s.affected {
            affected.push(index);
        }
        if s.suspected_double_compression {
            double += 1;
        }
        severity = severity.max(s.severity);
        shots.push(shot(s));
    }
    let end = analysis.shots.last().ok_or("No video shots")?.end_frame;
    let result = json!({
        "operation":"generation_loss_detection","action":"analyze",
        "codec":analysis.codec,"clock":analysis.clock,"timescale":analysis.timescale,
        "quantizer_unit":analysis.quantizer_unit,"workers":analysis.workers,
        "requested_workers":options.workers,"yolo":analysis.yolo,"sensitivity":options.sensitivity,
        "cut_threshold":options.cut_threshold,"min_repetitions":options.min_repetitions,
        "start_frame":options.frame_start,"end_frame":end,"frames":end-options.frame_start,
        "shot_count":shots.len(),"affected_shots":affected,"suspected_double_compression":double>0,
        "double_compression_shots":double,"maximum_severity":severity,"shots":shots,
        "recommendation":if affected.is_empty() {"Preserve by stream copy"} else {"Keep a stream copy. Preview restoration only on affected shots"},
        "interpretation":"Heuristic evidence of recompression. Severity measures visible artifacts on a 0–100 scale.",
    });
    check_cancel(cancel)?;
    if let Some(path) = output {
        publish(path, overwrite, &result, cancel)?;
    }
    Ok(result)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn generation_loss_publication_rechecks_collisions_and_cancellation_after_staging() {
        let dir = std::env::temp_dir().join(format!("report-stage-{}", std::process::id()));
        fs::create_dir(&dir).unwrap();
        let path = dir.join("shots.json");
        let cancel = AtomicBool::new(false);
        let report = json!({"frames": 1});
        publish(&path, false, &report, &cancel).unwrap();
        let original = fs::read(&path).unwrap();
        let newer = json!({"frames": 2});
        assert!(publish(&path, false, &newer, &cancel).is_err());
        assert_eq!(fs::read(&path).unwrap(), original);
        cancel.store(true, Ordering::Release);
        assert!(publish(&path, true, &newer, &cancel)
            .unwrap_err()
            .contains("cancelled"));
        assert_eq!(fs::read(&path).unwrap(), original);
        assert_eq!(fs::read_dir(&dir).unwrap().count(), 1);
        fs::remove_dir_all(dir).unwrap();
    }
}
