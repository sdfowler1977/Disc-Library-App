//! The command line surface of the merged engines.
//!
//! Each entry here is one clean, deterministic subcommand into one of the
//! product engines: a drive health scan of a file, a delivery proof, a disc
//! fingerprint, the restoration preset catalog, a video bitstream header
//! inspection, an audio loudness measurement, the state of the batch queue, a
//! scene quality summary and a disc folder scan. Every entry reads its
//! inputs, calls the engine and answers with one JSON document. Nothing here
//! reaches outside the process, and every answer is a function of the
//! recorded inputs; the exceptions are the read durations of a drive health
//! scan, which come from the clock, and the monitor report a layout scaling
//! run reads when the request names no display.

use serde_json::{json, Value};
use std::fs::File;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use crate::disc::R;
use crate::drive_health::{condition_name, BinSeverity, CareArea, GapSeverity};

#[path = "keyframe_restoration/media.rs"]
pub(crate) mod keyframe_media;

/// Inspect current compute selection with actual device discovery.
pub fn accelerator_probe(args: &[String]) -> R<String> {
    sync_memory_budget_settings()?;
    crate::frame_bench::cli(args)
}

/// Process a complete PPM frame through the selected compute route.
pub fn accelerator_bench(args: &[String]) -> R<String> {
    sync_memory_budget_settings()?;
    crate::frame_bench::cli(args)
}

/// Decode an encoded video media file through the hardware-first / CPU-fallback video decoder.
pub fn accelerator_decode(args: &[String]) -> R<String> {
    sync_memory_budget_settings()?;
    crate::frame_bench::cli(args)
}
/// The number of bytes one logical sector of a drive health scan covers.
const SECTOR_BYTES: usize = 2048;

/// The number of sectors one measured read window of a drive health scan
/// covers. A file smaller than one window gives one window for its whole
/// length.
const RATE_WINDOW_SECTORS: u32 = 512;

/// The number of pictures a scene quality summary decodes at most, the same
/// ceiling the scene quality review runs under.
const SCENE_FRAME_LIMIT: usize = 600;

// ---------------------------------------------------------------------------
// drive health
// ---------------------------------------------------------------------------

/// Reject non-object inputs and any keys outside an operation's declared schema.
fn targets_radio_recorder_store(fields: &serde_json::Map<String, Value>) -> bool {
    let action = fields
        .get("action")
        .and_then(Value::as_str)
        .unwrap_or("status");
    if matches!(
        action,
        "record" | "schedule_due" | "scheduler_status" | "scheduler_start" | "scheduler_stop"
    ) {
        return true;
    }
    if [
        "store_path",
        "stream_url",
        "station_name",
        "duration_secs",
        "max_tracks",
        "split_songs",
        "wishlist_only",
        "max_concurrent",
        "poll_interval_ms",
        "start_epoch_secs",
        "now_epoch_secs",
        "repeat",
        "stations",
    ]
    .iter()
    .any(|k| fields.contains_key(*k))
    {
        return true;
    }
    fields.get("id").is_some_and(Value::is_number)
}

fn reject_unknown_fields(input: &Value, operation: &str, allowed: &[&str]) -> R<()> {
    let map = input
        .as_object()
        .ok_or_else(|| format!("{operation}: expected a JSON object"))?;
    for key in map.keys() {
        if !allowed.contains(&key.as_str()) {
            return Err(format!("{operation}: unknown field {key:?}"));
        }
    }
    Ok(())
}

fn validate_collection_text_list(value: Option<&Value>, field: &str) -> R<()> {
    let values = value
        .and_then(Value::as_array)
        .ok_or_else(|| format!("The collection field {field:?} must be a list of text."))?;
    if values.is_empty()
        || values
            .iter()
            .any(|value| value.as_str().map(str::trim).is_none_or(str::is_empty))
    {
        return Err(format!(
            "The collection field {field:?} must contain nonempty text values."
        ));
    }
    Ok(())
}

/// The path one operation request names, when it names one.
fn operation_path(input: &Value, key: &str) -> R<Option<PathBuf>> {
    match input.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(Value::String(value)) if value.trim().is_empty() => Ok(None),
        Some(Value::String(value)) => Ok(Some(PathBuf::from(value))),
        Some(_) => Err(format!("{key} names a path")),
    }
}

/// The whole number one operation request names, when it names one.
fn operation_uint(input: &Value, key: &str) -> R<Option<u64>> {
    match input.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(Value::Number(number)) => number
            .as_u64()
            .map(Some)
            .ok_or_else(|| format!("{key} is not a whole number")),
        Some(_) => Err(format!("{key} is not a whole number")),
    }
}

/// The truth value one operation request names, when it names one.
fn operation_bool(input: &Value, key: &str) -> R<Option<bool>> {
    match input.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(Value::Bool(value)) => Ok(Some(*value)),
        Some(_) => Err(format!("{key} is not a truth value")),
    }
}

/// The optional text one operation request names, when it names one.
fn operation_text(input: &Value, key: &str) -> R<Option<String>> {
    match input.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(Value::String(value)) => Ok(Some(value.clone())),
        Some(_) => Err(format!("{key} must be text")),
    }
}

const DRIVE_HEALTH_FIELDS: [&str; 3] = ["path", "attempts", "report"];
const DRIVE_WATCH_FIELDS: [&str; 7] = [
    "poll_interval_ms",
    "polls",
    "duration_ms",
    "confirmations",
    "auto_eject",
    "paused",
    "cancel_job",
];
const DISC_IDENTIFY_FIELDS: [&str; 2] = ["path", "volume_label"];

struct DriveHealthParams {
    path: Option<PathBuf>,
    attempts: u64,
    report_path: Option<PathBuf>,
}

fn validate_drive_health_input(input: &Value) -> R<DriveHealthParams> {
    reject_unknown_fields(input, "drive_health", &DRIVE_HEALTH_FIELDS)?;
    let path = operation_path(input, "path")?;
    let attempts =
        operation_uint(input, "attempts")?.unwrap_or(crate::drive_health::DEFAULT_READ_ATTEMPTS);
    if attempts == 0 {
        return Err("attempts takes at least one attempt".into());
    }
    let report_path = operation_path(input, "report")?;
    Ok(DriveHealthParams {
        path,
        attempts,
        report_path,
    })
}

struct DriveWatchParams {
    poll_interval_ms: u64,
    polls: Option<u64>,
    duration_ms: Option<u64>,
    confirmations: u32,
    auto_eject: bool,
    paused: Option<bool>,
    cancel_job: Option<u64>,
}

fn validate_drive_watch_input(input: &Value) -> R<DriveWatchParams> {
    reject_unknown_fields(input, "drive_watch", &DRIVE_WATCH_FIELDS)?;
    let poll_interval_ms = operation_uint(input, "poll_interval_ms")?;
    if poll_interval_ms == Some(0) {
        return Err("poll_interval_ms takes a positive interval".into());
    }
    let polls = operation_uint(input, "polls")?;
    if polls == Some(0) {
        return Err("polls takes at least one observation".into());
    }
    let duration_ms = operation_uint(input, "duration_ms")?;
    if duration_ms == Some(0) {
        return Err("duration_ms takes a positive duration".into());
    }
    let confirmations = operation_uint(input, "confirmations")?.unwrap_or(u64::from(
        crate::drive_watcher::WatchPolicy::default().confirmations,
    ));
    if confirmations == 0 {
        return Err("confirmations takes at least one observation".into());
    }
    let auto_eject = operation_bool(input, "auto_eject")?.unwrap_or(false);
    let paused = operation_bool(input, "paused")?;
    let cancel_job = operation_uint(input, "cancel_job")?;
    Ok(DriveWatchParams {
        poll_interval_ms: poll_interval_ms
            .unwrap_or(crate::drive_watcher::DEFAULT_POLL_INTERVAL_MS),
        polls,
        duration_ms,
        confirmations: u32::try_from(confirmations).unwrap_or(u32::MAX),
        auto_eject,
        paused,
        cancel_job,
    })
}

fn validate_disc_identify_input(input: &Value) -> R<(Option<PathBuf>, String)> {
    reject_unknown_fields(input, "disc_identify", &DISC_IDENTIFY_FIELDS)?;
    let path = operation_path(input, "path")?;
    let label = operation_text(input, "volume_label")?.unwrap_or_default();
    Ok((path, label))
}

/// Measures the optical drives and reports their health.
///
/// The measurement reads the drives' real sectors through the platform's own
/// optical device, so it exercises the drive, its firmware and the medium in
/// it. Every read is given the attempt budget the request names, and a read
/// that fails and then succeeds is a retried read rather than a clean one.
/// A machine with no optical drive, a non-optical path, an unreadable medium,
/// or a zero-sector session reports a non-sound condition and fails honestly.
pub fn drive_health_operation(input: &Value) -> R<Value> {
    let params = validate_drive_health_input(input)?;
    let report_path = params.report_path;
    match &params.path {
        Some(root) if root.is_file() => {
            let (document, sectors, fault) = drive_health_of_file(root)?;
            if let Some(path) = &report_path {
                let report = document["report"].as_str().unwrap_or_default().to_owned();
                std::fs::write(path, report)
                    .map_err(|fault| format!("Write {}: {fault}", path.display()))?;
            }
            if let Some(reason) = fault {
                return Err(format!("Drive health unavailable: {reason}"));
            }
            if sectors == 0 {
                return Err(format!(
                    "Drive health unavailable: {}: no readable sectors were measured",
                    root.display()
                ));
            }
            Ok(document)
        }
        Some(root) => {
            let scan = drive_health_scan_optical(root, params.attempts)?;
            let document = scan_document(&scan)?;
            if let Some(path) = &report_path {
                let report = document["report"].as_str().unwrap_or_default().to_owned();
                std::fs::write(path, report)
                    .map_err(|fault| format!("Write {}: {fault}", path.display()))?;
            }
            if scan.fault.is_some() || scan.sectors == 0 {
                let cond = condition_name(scan.condition());
                let reason = scan
                    .fault
                    .as_deref()
                    .unwrap_or("no readable sectors were measured");
                return Err(format!("Drive health {cond}: {reason}"));
            }
            Ok(document)
        }
        None => {
            let scans = crate::drive_health::scan_attached_drives(params.attempts)?;
            let mut report = String::new();
            let mut drives = Vec::new();
            let mut faults = Vec::new();
            for scan in &scans {
                report.push_str(&scan.render());
                drives.push(scan_document(scan)?);
                if let Some(reason) = &scan.fault {
                    faults.push(reason.clone());
                } else if scan.sectors == 0 {
                    faults.push(format!(
                        "{} holds no readable sectors",
                        scan.device.root.display()
                    ));
                }
            }
            if let Some(path) = &report_path {
                std::fs::write(path, &report)
                    .map_err(|fault| format!("Write {}: {fault}", path.display()))?;
            }
            if !faults.is_empty() {
                return Err(format!("Drive health unavailable: {}", faults.join("; ")));
            }
            Ok(json!({
                "drives": drives,
                "report": report,
                "report_path": report_path.as_ref().map(|path| path.display().to_string()),
            }))
        }
    }
}

/// Polls the optical drives and reports what the watcher saw.
///
/// The watcher applies the product's observation rule on a real bounded
/// polling interval, confirms tray changes that meet `confirmations`,
/// checkpoints durable state atomically, and answers with the events,
/// poll count, measured elapsed time, ledger, queue and policy.
pub fn drive_watch_operation(input: &Value) -> R<Value> {
    let params = validate_drive_watch_input(input)?;
    let home = crate::queue::home();
    let checkpoint = home.join(crate::drive_watcher::CHECKPOINT_FILE);
    let mut watcher = crate::drive_watcher::DriveWatcher::restore(
        &checkpoint,
        crate::drive_watcher::WatchPolicy {
            confirmations: params.confirmations,
        },
        crate::drive_watcher::TrayPolicy {
            auto_eject: params.auto_eject,
        },
        crate::drive_watcher::IngestPolicy::new(
            home.join("ingest"),
            false,
            crate::drive_watcher::DEFAULT_MAX_ATTEMPTS,
        )?,
    )?;
    if let Some(paused) = params.paused {
        if paused {
            watcher.queue_mut().pause();
        } else {
            watcher.queue_mut().resume();
        }
    }
    if let Some(job) = params.cancel_job {
        watcher.queue_mut().cancel(job)?;
    }
    let cancel = std::sync::atomic::AtomicBool::new(false);
    let run = watcher.watch_bounded(
        crate::drive_watcher::scan_drives,
        std::time::Duration::from_millis(params.poll_interval_ms),
        params.polls,
        params.duration_ms.map(std::time::Duration::from_millis),
        Some(&checkpoint),
        &cancel,
    )?;
    let mut lines = Vec::new();
    for event in &run.events {
        lines.push(event.summary());
    }
    if run.events.is_empty() {
        lines.push(if watcher.ledger().is_empty() {
            "No disc has been seen on any drive.".to_string()
        } else {
            format!(
                "{} disc(s) recorded; no tray change confirmed across {} poll(s).",
                watcher.ledger().len(),
                run.polls
            )
        });
    }
    watcher.checkpoint(&checkpoint)?;
    Ok(json!({
        "drives": run.last_scan.iter().map(|drive| json!({
            "drive": drive.drive,
            "label": drive.disc.as_ref().map(|disc| disc.label.clone()).unwrap_or_default(),
            "identity": drive.disc.as_ref().map(|disc| disc.identity.clone()).unwrap_or_default(),
        })).collect::<Vec<_>>(),
        "events": run.events.iter().map(|event| json!({"summary": event.summary()})).collect::<Vec<_>>(),
        "lines": lines,
        "polls": run.polls,
        "elapsed_ms": run.elapsed_ms,
        "cancelled": run.cancelled,
        "sequence": watcher.sequence(),
        "ledger": watcher.ledger().len(),
        "ledger_empty": watcher.ledger().is_empty(),
        "queue": watcher.queue().len(),
        "queue_empty": watcher.queue().is_empty(),
        "paused": watcher.queue().paused(),
        "tray_policy": {"auto_eject": watcher.tray_policy().auto_eject},
        "checkpoint": checkpoint.display().to_string(),
        "poll_interval_ms": params.poll_interval_ms,
        "confirmations": watcher.watch_policy().confirmations,
    }))
}

/// Identifies the disc at a path and reports what the disc states.
///
/// A directory is read as a mounted disc: the identity engine reads the
/// disc's own structure, the title its volume label states, and the real
/// chapters of the feature title (numbers, start times, and disc-stated names).
/// An image file is read as an ISO9660 volume: the volume identifier, only
/// the provenance fields actually populated in the descriptor, and the
/// digest of the image's bytes.
pub fn disc_identify_operation(input: &Value) -> R<Value> {
    let (path, label) = validate_disc_identify_input(input)?;
    let path = path.ok_or("The disc identity needs a path.")?;
    if path.is_dir() {
        let identity = crate::disc_identity::read_disc_identity(&path, &label)?;
        let tags = crate::disc_identity::playback_tags(&identity.container_tags());
        let preferred_title = crate::playback::feature_title_number(&path);
        let (feature_title, duration_ms, chapter_map) =
            identity.read_feature_chapters(&path, preferred_title)?;
        return Ok(json!({
            "kind": "disc",
            "path": path.display().to_string(),
            "identity": identity.identity,
            "volume_label": identity.evidence.volume_label,
            "feature_title": feature_title,
            "duration_ms": duration_ms,
            "titles": identity.evidence.titles.iter().map(|title| json!({
                "title_number": title.title_number,
                "title_set": title.title_set,
                "title_in_set": title.title_in_set,
                "chapters": title.chapters,
                "angles": title.angles,
                "aspect": title.aspect,
                "cells": title.cells,
                "audio": title.audio.iter().map(|track| json!({
                    "coding": track.coding,
                    "channels": track.channels,
                    "language": track.language,
                    "role": track.role,
                })).collect::<Vec<_>>(),
            })).collect::<Vec<_>>(),
            "title": identity.title.as_ref().map(disc_title_json),
            "tags": tags.iter().map(|tag| json!({"key": tag.key, "value": tag.value})).collect::<Vec<_>>(),
            "chapters": chapter_map.chapters.iter().map(|label| json!({
                "number": label.number,
                "label": label.label,
                "start_ms": label.start_ms,
            })).collect::<Vec<_>>(),
        }));
    }
    let metadata = crate::disc_identity::read_volume_metadata(&path)?;
    let fingerprint = crate::disc_identity::image_fingerprint(&path)?;
    Ok(json!({
        "kind": "image",
        "path": path.display().to_string(),
        "volume_label": metadata.label,
        "provenance": metadata.provenance,
        "fingerprint": fingerprint,
    }))
}

/// Measures one regular file as a drive read session and reports the drive health.
fn drive_health_of_file(path: &Path) -> R<(Value, u64, Option<String>)> {
    let mut surface = crate::drive_widgets::DriveHealthSurface::new();
    surface.run("clear", None)?;
    let (sectors, size) = scan_as_read_session(&mut surface, path)?;
    let fault = if sectors == 0 {
        let msg = format!("{}: file is empty (0 readable sectors)", path.display());
        surface.set_fault(msg.clone());
        Some(msg)
    } else {
        None
    };
    let mut document = health_document(&mut surface)?;
    if let Some(object) = document.as_object_mut() {
        object.insert("path".into(), json!(path.display().to_string()));
        object.insert("size".into(), json!(size));
        object.insert("sectors".into(), json!(sectors));
        if let Some(ref reason) = fault {
            object.insert("fault".into(), json!(reason));
        }
    }
    Ok((document, sectors, fault))
}

/// Resolves and measures one optical drive by the path it is reached through.
/// Refuses missing paths, non-optical block devices, character devices and
/// ordinary directories.
fn drive_health_scan_optical(root: &Path, attempts: u64) -> R<crate::drive_health::DriveScan> {
    let device = crate::drive_health::resolve_optical_drive(root)
        .map_err(|reason| format!("Drive health unavailable: {reason}"))?;
    crate::drive_health::scan_drive(&device, attempts)
}

/// The measurement of one drive as a JSON document.
fn scan_document(scan: &crate::drive_health::DriveScan) -> R<Value> {
    let mut surface = crate::drive_widgets::DriveHealthSurface::from_scan(scan);
    let mut document = health_document(&mut surface)?;
    if let Some(object) = document.as_object_mut() {
        object.insert("name".into(), json!(scan.device.name));
        object.insert("root".into(), json!(scan.device.root.display().to_string()));
        object.insert("label".into(), json!(scan.device.label));
        object.insert("kind".into(), json!(scan.device.kind));
        object.insert("sectors".into(), json!(scan.sectors));
        object.insert("bytes".into(), json!(scan.bytes));
        object.insert("attempts".into(), json!(scan.attempts));
        object.insert(
            "fault".into(),
            match &scan.fault {
                Some(fault) => json!(fault),
                None => Value::Null,
            },
        );
    }
    Ok(document)
}

/// The health of one session as a JSON document.
///
/// The document carries both the engine's raw figures and the drive widget
/// view models derived from the same session, so the CLI, the RPC server and
/// the GUI show the widget's own lines rather than restating a number.
fn health_document(surface: &mut crate::drive_widgets::DriveHealthSurface) -> R<Value> {
    let report = surface.run("report", None)?;
    let status = surface.condition();
    let retry_rows = surface.retry_rows();
    let rate_lines = surface.rate_lines();
    let heatmap_rows = surface.heatmap_rows();
    let gap_rows = surface.gap_rows();
    let care_rows = surface.care_rows();
    let geometry = surface.geometry()?;
    let report = surface.report().unwrap_or(&report).to_owned();
    let health = surface.health();
    let retry = health.retry_statistics();
    let profile = health.rate_profile();
    let heatmap = health.region_heatmap();
    let gaps = health.splice_gap_audit();
    let advice = health.care_advice();
    let declared = crate::drive_widgets::declared_commands(surface.declaration());
    let mut widget_lines = status.lines();
    widget_lines.extend(rate_lines.iter().cloned());
    for row in &gap_rows {
        widget_lines.push(format!(
            "Gap: sectors {}..{} ({} sectors, {}).",
            row.start, row.end, row.length, row.severity
        ));
    }
    for row in &care_rows {
        widget_lines.push(format!(
            "Care [{}] {}: {} - {}",
            row.priority, row.area, row.summary, row.detail
        ));
    }
    Ok(json!({
        "condition": status.condition,
        "fault": status.fault,
        "retries": {
            "reads": retry.reads,
            "sectors_read": retry.sectors_read,
            "sectors_failed": retry.sectors_failed,
            "sectors_retried": retry.sectors_retried,
            "first_pass_reads": retry.first_pass_reads,
            "retried_reads": retry.retried_reads,
            "failed_reads": retry.failed_reads,
            "retries": retry.retries,
            "max_attempts": retry.max_attempts,
            "worst_sector": retry.worst_sector,
            "attempts": retry.attempts,
            "retry_permille": retry.retry_permille,
            "failure_permille": retry.failure_permille,
        },
        "rate": {
            "samples": profile.samples,
            "total_sectors": profile.total_sectors,
            "total_micros": profile.total_micros,
            "mean_rate_milli": profile.mean_rate_milli,
            "throughput_milli": profile.throughput_milli,
            "min_rate_milli": profile.min_rate_milli,
            "max_rate_milli": profile.max_rate_milli,
            "jitter_milli": profile.jitter_milli,
            "jitter_permille": profile.jitter_permille,
            "slowdown_permille": profile.slowdown_permille,
            "slowest": profile.slowest.map(|sample| json!({
                "sector": sample.sector,
                "sectors": sample.sectors,
                "elapsed_micros": sample.elapsed_micros,
            })),
        },
        "heatmap": {
            "base_sector": heatmap.base_sector,
            "span": heatmap.span,
            "bins": heatmap.bins.iter().map(|bin| json!({
                "index": bin.index,
                "start_sector": bin.start_sector,
                "end_sector": bin.end_sector,
                "sectors": bin.sectors,
                "failed_sectors": bin.failed_sectors,
                "retried_sectors": bin.retried_sectors,
                "severity": bin_severity_name(bin.severity),
            })).collect::<Vec<_>>(),
        },
        "gaps": {
            "gaps": gaps.gaps.iter().map(|gap| json!({
                "start": gap.start,
                "end": gap.end,
                "length": gap.length,
                "severity": gap_severity_name(gap.severity),
            })).collect::<Vec<_>>(),
            "total_failed_sectors": gaps.total_failed_sectors,
            "longest": gaps.longest.map(|gap| json!({
                "start": gap.start,
                "end": gap.end,
                "length": gap.length,
                "severity": gap_severity_name(gap.severity),
            })),
        },
        "advice": advice.iter().map(|item| json!({
            "priority": item.priority,
            "area": care_area_name(item.area),
            "summary": item.summary,
            "detail": item.detail,
        })).collect::<Vec<_>>(),
        "report": report,
        "widget": {
            "id": surface.declaration().id,
            "file": crate::drive_widgets::DRIVE_HEALTH_WIDGET_FILE,
            "contract": crate::drive_widgets::DRIVE_HEALTH_DATA_CONTRACT,
            "commands": declared.iter().map(|(node, command)| json!({
                "node": node,
                "command": command,
            })).collect::<Vec<_>>(),
            "condition": status.condition,
            "fault": status.fault,
            "reads": status.reads,
            "retries": status.retries,
            "worst_sector": status.worst_sector,
            "status_lines": status.lines(),
            "retry_rows": retry_rows.iter().map(|row| json!({
                "attempts": row.attempts,
                "reads": row.reads,
            })).collect::<Vec<_>>(),
            "rate_lines": rate_lines,
            "heatmap_rows": heatmap_rows.iter().map(|row| json!({
                "index": row.index,
                "start_sector": row.start_sector,
                "end_sector": row.end_sector,
                "sectors": row.sectors,
                "failed": row.failed,
                "retried": row.retried,
                "severity": row.severity,
            })).collect::<Vec<_>>(),
            "gap_rows": gap_rows.iter().map(|row| json!({
                "start": row.start,
                "end": row.end,
                "length": row.length,
                "severity": row.severity,
            })).collect::<Vec<_>>(),
            "care_rows": care_rows.iter().map(|row| json!({
                "priority": row.priority,
                "area": row.area,
                "summary": row.summary,
                "detail": row.detail,
            })).collect::<Vec<_>>(),
            "geometry": {
                "row_height_dip": geometry.row_height_dip,
                "gap_dip": geometry.gap_dip,
            },
            "lines": widget_lines,
        },
    }))
}

/// Read one file as a drive read session: every sector is one first-pass
/// read and every group of sectors is one measured read window.
fn scan_as_read_session(
    surface: &mut crate::drive_widgets::DriveHealthSurface,
    path: &Path,
) -> R<(u64, u64)> {
    let mut file = File::open(path).map_err(|fault| format!("{}: {fault}", path.display()))?;
    let mut sector = [0u8; SECTOR_BYTES];
    let mut sector_index: u64 = 0;
    let mut sectors: u64 = 0;
    let mut size: u64 = 0;
    let mut window_sector: u64 = 0;
    let mut window_sectors: u32 = 0;
    let mut window_micros: u64 = 0;
    loop {
        let started = Instant::now();
        let filled = fill_sector(&mut file, &mut sector, path)?;
        let micros = started.elapsed().as_micros().max(1) as u64;
        if filled == 0 {
            break;
        }
        surface.record_read(sector_index, 1, 1, "first_pass")?;
        sectors += 1;
        size += filled as u64;
        window_sectors += 1;
        window_micros += micros;
        if window_sectors == RATE_WINDOW_SECTORS || filled < SECTOR_BYTES {
            surface.record_rate(window_sector, window_sectors, window_micros)?;
            window_sector += u64::from(window_sectors);
            window_sectors = 0;
            window_micros = 0;
        }
        if filled < SECTOR_BYTES {
            break;
        }
        sector_index += 1;
    }
    if window_sectors > 0 {
        surface.record_rate(window_sector, window_sectors, window_micros)?;
    }
    Ok((sectors, size))
}

/// Fill one sector buffer from the file, stopping at the end of the file.
fn fill_sector(file: &mut File, sector: &mut [u8; SECTOR_BYTES], path: &Path) -> R<usize> {
    let mut filled = 0;
    while filled < sector.len() {
        match file.read(&mut sector[filled..]) {
            Ok(0) => break,
            Ok(count) => filled += count,
            Err(ref fault) if fault.kind() == std::io::ErrorKind::Interrupted => {}
            Err(fault) => return Err(format!("{}: {fault}", path.display())),
        }
    }
    Ok(filled)
}

/// The name of a heatmap bin severity.
fn bin_severity_name(severity: BinSeverity) -> &'static str {
    match severity {
        BinSeverity::Clear => "clear",
        BinSeverity::Trace => "trace",
        BinSeverity::Light => "light",
        BinSeverity::Heavy => "heavy",
        BinSeverity::Severe => "severe",
    }
}

/// The name of a splice gap severity.
fn gap_severity_name(severity: GapSeverity) -> &'static str {
    match severity {
        GapSeverity::Small => "small",
        GapSeverity::Medium => "medium",
        GapSeverity::Large => "large",
        GapSeverity::Critical => "critical",
    }
}

/// The name of a care advice area.
fn care_area_name(area: CareArea) -> &'static str {
    match area {
        CareArea::Disc => "disc",
        CareArea::Drive => "drive",
        CareArea::ReadPolicy => "read policy",
    }
}

// ---------------------------------------------------------------------------
// delivery verification
// ---------------------------------------------------------------------------

/// Deliver one file and prove the copy, end to end.
///
/// `--verify-delivery SOURCE DESTINATION [FILE-NAME]` hands the source file
/// to the delivery engine, which stages it, proves every byte by reading the
/// copy back and digests it, and answers with the receipt of the delivery.
/// The file name defaults to the name of the source file.
pub fn verify_delivery(a: &[String]) -> R<String> {
    let usage = "usage: --verify-delivery SOURCE DESTINATION [FILE-NAME]";
    if a.len() > 3 {
        return Err(usage.into());
    }
    let source = a.first().ok_or_else(|| usage.to_owned())?;
    let destination = a.get(1).ok_or_else(|| usage.to_owned())?;
    let source = Path::new(source);
    let destination = Path::new(destination);
    let file_name = match a.get(2) {
        Some(name) => name.clone(),
        None => source
            .file_name()
            .map(|name| name.to_string_lossy().into_owned())
            .ok_or_else(|| format!("{}: the source names no file", source.display()))?,
    };
    // The saved network delivery settings decide the chunk size, attempts,
    // backoff and reserve, exactly as they do for --deliver-network.
    let resolved = operation_input("network_delivery", r#"{"action":"deliver"}"#, false)?;
    let options = delivery_options(&resolved)?;
    let mut surface = crate::drive_widgets::NetworkDeliverySurface::new();
    let recover = json!({ "destination": destination.display().to_string() }).to_string();
    surface.run("recover", Some(&recover))?;
    let receipt = surface.deliver(source, destination, &file_name, Some(options))?;
    let rows = surface.delivery_rows();
    let recoveries = surface.recovery_rows();
    let geometry = surface.geometry()?;
    let declared = crate::drive_widgets::declared_commands(surface.declaration());
    let mut lines = surface.status_lines();
    for row in &rows {
        lines.extend(row.lines());
    }
    for row in &recoveries {
        lines.push(format!(
            "Recovery {}: {} - {}",
            row.job, row.action, row.note
        ));
    }
    let mut document = delivery_receipt_json(&receipt);
    document["widget"] = json!({
        "id": surface.declaration().id,
        "file": crate::drive_widgets::NETWORK_DELIVERY_WIDGET_FILE,
        "contract": crate::drive_widgets::NETWORK_DELIVERY_DATA_CONTRACT,
        "commands": declared.iter().map(|(node, command)| json!({
            "node": node,
            "command": command,
        })).collect::<Vec<_>>(),
        "status_lines": surface.status_lines(),
        "delivery_rows": rows.iter().map(|row| json!({
            "job": row.job,
            "destination": row.destination,
            "kind": row.kind,
            "size": row.size,
            "digest": row.digest,
            "chunks": row.chunks,
            "attempts": row.attempts,
            "resumed": row.resumed,
        })).collect::<Vec<_>>(),
        "recovery_rows": recoveries.iter().map(|row| json!({
            "job": row.job,
            "action": row.action,
            "note": row.note,
        })).collect::<Vec<_>>(),
        "receipts": surface.receipts().len(),
        "recovery_outcomes": surface.recoveries().len(),
        "geometry": {
            "row_height_dip": geometry.row_height_dip,
            "gap_dip": geometry.gap_dip,
        },
        "lines": lines,
    });
    Ok(document.to_string())
}

/// Deliver one file to a network or local destination folder and prove it.
///
/// `--deliver-network SOURCE DESTINATION [FILE-NAME]` copies the source into
/// the destination folder through the delivery engine: the bytes are staged
/// in chunks inside the destination volume, hashed as they are written,
/// verified against the source digest, moved into place by an atomic
/// no-replace rename and read back once more. The answer carries the
/// receipt, the kind of destination the folder is and the share root it
/// resolves to.
pub fn deliver_network(a: &[String]) -> R<String> {
    let usage = "usage: --deliver-network SOURCE DESTINATION [FILE-NAME]";
    let receipt = deliver_to(a, usage)?;
    Ok(delivery_receipt_json(&receipt).to_string())
}

/// Delivers the source named by the arguments and returns the receipt.
fn deliver_to(a: &[String], usage: &str) -> R<crate::network_delivery::DeliveryReceipt> {
    if a.len() > 3 {
        return Err(usage.into());
    }
    let source = a.first().ok_or_else(|| usage.to_owned())?;
    let destination = a.get(1).ok_or_else(|| usage.to_owned())?;
    let source = Path::new(source);
    let destination = Path::new(destination);
    let file_name = match a.get(2) {
        Some(name) => name.clone(),
        None => source
            .file_name()
            .map(|name| name.to_string_lossy().into_owned())
            .ok_or_else(|| format!("{}: the source names no file", source.display()))?,
    };
    let resolved = operation_input("network_delivery", r#"{"action":"deliver"}"#, false)?;
    let options = delivery_options(&resolved)?;
    let engine = crate::network_delivery::Delivery::new(options);
    engine.deliver(source, destination, &file_name)
}

/// The receipt of one delivery as the CLI reports it.
fn delivery_receipt_json(receipt: &crate::network_delivery::DeliveryReceipt) -> Value {
    json!({
        "verified": true,
        "job": receipt.job,
        "source": receipt.source,
        "destination": receipt.destination,
        "kind": receipt.kind,
        "network_root": receipt.network_root,
        "size": receipt.size,
        "digest": receipt.digest,
        "chunks": receipt.chunks,
        "attempts": receipt.attempts,
        "resumed": receipt.resumed,
    })
}

// ---------------------------------------------------------------------------
// the delivery target and the memory budget
// ---------------------------------------------------------------------------

/// Verify a delivery target and prove the bytes it holds.
///
/// `--verify-network-target DIRECTORY` reads the target back: the files the
/// delivery journal names are hashed against the digest the delivery
/// recorded, and every other file in the target is hashed and reported as
/// untracked. The answer names the kind of destination the folder is, the
/// share root it resolves to, the filesystem type of the mount holding it
/// and the free bytes on that volume.
pub fn verify_network_target(a: &[String]) -> R<String> {
    let usage = "usage: --verify-network-target DIRECTORY";
    let root = a.first().ok_or_else(|| usage.to_owned())?;
    if a.get(1).is_some() {
        return Err(usage.into());
    }
    let report = crate::network_delivery::verify_target(Path::new(root))?;
    let body = target_report_json(&report).to_string();
    if report.failed > 0 {
        return Err(body);
    }
    Ok(body)
}

/// The report of one target verification as the CLI reports it.
fn target_report_json(report: &crate::network_delivery::TargetReport) -> Value {
    json!({
        "root": report.root,
        "kind": report.kind,
        "network_root": report.network_root,
        "fstype": report.fstype,
        "free_bytes": report.free_bytes,
        "verified": report.verified,
        "failed": report.failed,
        "untracked": report.untracked,
        "files": report.files.iter().map(|file| json!({
            "name": file.name,
            "size": file.size,
            "digest": file.digest,
            "job": file.job,
            "verified": file.verified,
            "note": file.note,
        })).collect::<Vec<_>>(),
    })
}

/// Strip global memory-budget CLI flags (`--memory-budget-mode MODE`,
/// `--memory-budget-mode=MODE`, `--yolo`, `--parallel-encodes N` /
/// `--parallel-encodes=N`, and `--io-chunk-bytes N` / `--io-chunk-bytes=N`)
/// from `args`, validate them strictly, and record the chosen values as CLI
/// overrides.
pub fn configure_and_strip_memory_budget_cli(args: &[String]) -> R<Vec<String>> {
    let mut clean = Vec::with_capacity(args.len());
    if let Some(first) = args.first() {
        clean.push(first.clone());
    }
    let mut chosen: Option<(String, crate::memory_budget::ResourceMode)> = None;
    let mut chosen_parallel: Option<u32> = None;
    let mut chosen_io_chunk: Option<usize> = None;
    let mut record = |flag: &str, mode: crate::memory_budget::ResourceMode| -> R<()> {
        if let Some((prev_flag, prev_mode)) = &chosen {
            if *prev_mode != mode {
                return Err(format!(
                    "Conflicting memory budget flags: {prev_flag} and {flag}"
                ));
            }
            return Err(format!("Duplicate memory budget flag: {flag}"));
        }
        chosen = Some((flag.to_owned(), mode));
        Ok(())
    };
    let parse_parallel = |raw: &str| -> R<u32> {
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            return Err(
                "Missing --parallel-encodes value (expected a non-negative integer)".into(),
            );
        }
        trimmed.parse::<u32>().map_err(|_| {
            format!("Invalid --parallel-encodes value {raw:?} (expected a non-negative integer)")
        })
    };
    let parse_io_chunk = |raw: &str| -> R<usize> {
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            return Err("Missing --io-chunk-bytes value (expected a non-negative integer)".into());
        }
        trimmed.parse::<usize>().map_err(|_| {
            format!("Invalid --io-chunk-bytes value {raw:?} (expected a non-negative integer)")
        })
    };
    let mut i = 1usize;
    while i < args.len() {
        let token = &args[i];
        if token == "--memory-budget-mode" {
            let value = args.get(i + 1).filter(|v| !v.starts_with("--")).ok_or(
                "Missing --memory-budget-mode value (expected standard, performance, or yolo)",
            )?;
            let mode = crate::memory_budget::ResourceMode::parse_strict(value)
                .ok_or_else(|| format!("Unknown memory budget mode {value}"))?;
            record("--memory-budget-mode", mode)?;
            i += 2;
        } else if let Some(value) = token.strip_prefix("--memory-budget-mode=") {
            if value.trim().is_empty() {
                return Err(
                    "Missing --memory-budget-mode value (expected standard, performance, or yolo)"
                        .into(),
                );
            }
            let mode = crate::memory_budget::ResourceMode::parse_strict(value)
                .ok_or_else(|| format!("Unknown memory budget mode {value}"))?;
            record("--memory-budget-mode", mode)?;
            i += 1;
        } else if token == "--yolo" {
            record("--yolo", crate::memory_budget::ResourceMode::Yolo)?;
            i += 1;
        } else if token == "--parallel-encodes" {
            let value = args
                .get(i + 1)
                .filter(|v| !v.starts_with("--"))
                .ok_or("Missing --parallel-encodes value (expected a non-negative integer)")?;
            chosen_parallel = Some(parse_parallel(value)?);
            i += 2;
        } else if let Some(value) = token.strip_prefix("--parallel-encodes=") {
            chosen_parallel = Some(parse_parallel(value)?);
            i += 1;
        } else if token == "--io-chunk-bytes" {
            let value = args
                .get(i + 1)
                .filter(|v| !v.starts_with("--"))
                .ok_or("Missing --io-chunk-bytes value (expected a non-negative integer)")?;
            chosen_io_chunk = Some(parse_io_chunk(value)?);
            i += 2;
        } else if let Some(value) = token.strip_prefix("--io-chunk-bytes=") {
            chosen_io_chunk = Some(parse_io_chunk(value)?);
            i += 1;
        } else {
            clean.push(token.clone());
            i += 1;
        }
    }
    if let Some((ref flag, mode)) = chosen {
        crate::overrides::set_cli_override("memory_budget_mode", flag, mode.key());
    }
    if let Some(count) = chosen_parallel {
        crate::overrides::set_cli_override(
            "parallel_encodes",
            "--parallel-encodes",
            &count.to_string(),
        );
    }
    if let Some(bytes) = chosen_io_chunk {
        crate::overrides::set_cli_override(
            "io_chunk_bytes",
            "--io-chunk-bytes",
            &bytes.to_string(),
        );
    }
    if chosen.is_some() || chosen_parallel.is_some() || chosen_io_chunk.is_some() {
        let _ = sync_memory_budget_settings();
    }
    Ok(clean)
}

/// Strip global hardware-decode CLI flags (`--hw-decode`, `--no-hw-decode`,
/// `--hw-decode-av1`, `--no-hw-decode-av1`, `--av1-verify-frames N`,
/// `--av1-verify-max-mae F`) from `args`, validate them strictly, and apply
/// them as CLI overrides synced into the active hardware decode config.
pub fn configure_and_strip_hardware_decode_cli(args: &[String]) -> R<Vec<String>> {
    let mut clean = Vec::with_capacity(args.len());
    if let Some(first) = args.first() {
        clean.push(first.clone());
    }
    let parse_bool = |flag: &str, raw: &str| -> R<bool> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "true" | "1" | "yes" | "on" => Ok(true),
            "false" | "0" | "no" | "off" => Ok(false),
            _ => Err(format!("Invalid boolean value {raw:?} for {flag}")),
        }
    };
    let mut changed = false;
    let mut i = 1usize;
    while i < args.len() {
        let token = &args[i];
        if token == "--hw-decode" {
            crate::overrides::set_cli_override("hardware_decode_enabled", "--hw-decode", "true");
            changed = true;
            i += 1;
        } else if token == "--no-hw-decode" {
            crate::overrides::set_cli_override(
                "hardware_decode_enabled",
                "--no-hw-decode",
                "false",
            );
            changed = true;
            i += 1;
        } else if let Some(v) = token.strip_prefix("--hw-decode=") {
            let b = parse_bool("--hw-decode", v)?;
            crate::overrides::set_cli_override(
                "hardware_decode_enabled",
                "--hw-decode",
                if b { "true" } else { "false" },
            );
            changed = true;
            i += 1;
        } else if token == "--hw-decode-av1" {
            crate::overrides::set_cli_override(
                "hardware_decode_av1_enabled",
                "--hw-decode-av1",
                "true",
            );
            changed = true;
            i += 1;
        } else if token == "--no-hw-decode-av1" {
            crate::overrides::set_cli_override(
                "hardware_decode_av1_enabled",
                "--no-hw-decode-av1",
                "false",
            );
            changed = true;
            i += 1;
        } else if let Some(v) = token.strip_prefix("--hw-decode-av1=") {
            let b = parse_bool("--hw-decode-av1", v)?;
            crate::overrides::set_cli_override(
                "hardware_decode_av1_enabled",
                "--hw-decode-av1",
                if b { "true" } else { "false" },
            );
            changed = true;
            i += 1;
        } else if token == "--av1-verify-frames" {
            let raw = args
                .get(i + 1)
                .filter(|v| !v.starts_with("--"))
                .ok_or("Missing --av1-verify-frames value (expected non-negative integer)")?;
            let n: u64 = raw
                .trim()
                .parse()
                .map_err(|_| format!("Invalid --av1-verify-frames value {raw:?}"))?;
            crate::overrides::set_cli_override(
                "hardware_decode_av1_verify_window_frames",
                "--av1-verify-frames",
                &n.to_string(),
            );
            changed = true;
            i += 2;
        } else if let Some(raw) = token.strip_prefix("--av1-verify-frames=") {
            let n: u64 = raw
                .trim()
                .parse()
                .map_err(|_| format!("Invalid --av1-verify-frames value {raw:?}"))?;
            crate::overrides::set_cli_override(
                "hardware_decode_av1_verify_window_frames",
                "--av1-verify-frames",
                &n.to_string(),
            );
            changed = true;
            i += 1;
        } else if token == "--av1-verify-max-mae" {
            let raw = args
                .get(i + 1)
                .filter(|v| !v.starts_with("--"))
                .ok_or("Missing --av1-verify-max-mae value (expected non-negative number)")?;
            let v: f64 = raw
                .trim()
                .parse()
                .map_err(|_| format!("Invalid --av1-verify-max-mae value {raw:?}"))?;
            if !v.is_finite() || v < 0.0 {
                return Err(format!("Invalid --av1-verify-max-mae value {raw:?}"));
            }
            crate::overrides::set_cli_override(
                "hardware_decode_av1_verify_max_plane_mae",
                "--av1-verify-max-mae",
                &v.to_string(),
            );
            changed = true;
            i += 2;
        } else if let Some(raw) = token.strip_prefix("--av1-verify-max-mae=") {
            let v: f64 = raw
                .trim()
                .parse()
                .map_err(|_| format!("Invalid --av1-verify-max-mae value {raw:?}"))?;
            if !v.is_finite() || v < 0.0 {
                return Err(format!("Invalid --av1-verify-max-mae value {raw:?}"));
            }
            crate::overrides::set_cli_override(
                "hardware_decode_av1_verify_max_plane_mae",
                "--av1-verify-max-mae",
                &v.to_string(),
            );
            changed = true;
            i += 1;
        } else {
            clean.push(token.clone());
            i += 1;
        }
    }
    if sync_hardware_decode_settings().is_err() && changed {
        let mut cfg = crate::media_pipeline::hardware_decode::hardware_decode_config();
        if let Some((_, raw)) = crate::overrides::get_cli_override("hardware_decode_enabled") {
            if let Ok(b) = parse_bool("--hw-decode", &raw) {
                cfg.enabled = b;
            }
        }
        if let Some((_, raw)) = crate::overrides::get_cli_override("hardware_decode_av1_enabled") {
            if let Ok(b) = parse_bool("--hw-decode-av1", &raw) {
                cfg.av1_enabled = b;
            }
        }
        if let Some((_, raw)) =
            crate::overrides::get_cli_override("hardware_decode_av1_verify_window_frames")
        {
            if let Ok(n) = raw.trim().parse::<u64>() {
                cfg.av1_verify_window_frames = n;
            }
        }
        if let Some((_, raw)) =
            crate::overrides::get_cli_override("hardware_decode_av1_verify_max_plane_mae")
        {
            if let Ok(v) = raw.trim().parse::<f64>() {
                if v.is_finite() && v >= 0.0 {
                    cfg.av1_verify_max_plane_mae = v;
                }
            }
        }
        crate::media_pipeline::hardware_decode::set_hardware_decode_config(cfg);
    }
    Ok(clean)
}

/// Strip global streaming-limit CLI flags (`--max-fanout-frames N`,
/// `--max-fanout-frames=N`, `--max-buffer-frames N`, `--max-buffer-frames=N`)
/// from `args`, validate them as non-negative 32-bit integers (`0` = uncapped),
/// and record them as CLI overrides.
pub fn configure_and_strip_streaming_limits_cli(args: &[String]) -> R<Vec<String>> {
    let mut clean = Vec::with_capacity(args.len());
    if let Some(first) = args.first() {
        clean.push(first.clone());
    }
    let mut fanout: Option<u32> = None;
    let mut buffer: Option<u32> = None;
    let parse_u32 = |flag: &str, raw: &str| -> R<u32> {
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            return Err(format!(
                "Missing {flag} value (expected non-negative 32-bit integer, 0 = uncapped)"
            ));
        }
        trimmed.parse::<u32>().map_err(|_| {
            format!(
                "Invalid {flag} value {raw:?} (expected non-negative 32-bit integer, 0 = uncapped)"
            )
        })
    };
    let mut i = 1usize;
    while i < args.len() {
        let token = &args[i];
        if token == "--max-fanout-frames" {
            let value = args
                .get(i + 1)
                .filter(|v| !v.starts_with("--"))
                .ok_or("Missing --max-fanout-frames value (expected non-negative 32-bit integer, 0 = uncapped)")?;
            if fanout.is_some() {
                return Err("Duplicate --max-fanout-frames flag".into());
            }
            fanout = Some(parse_u32("--max-fanout-frames", value)?);
            i += 2;
        } else if let Some(value) = token.strip_prefix("--max-fanout-frames=") {
            if fanout.is_some() {
                return Err("Duplicate --max-fanout-frames flag".into());
            }
            fanout = Some(parse_u32("--max-fanout-frames", value)?);
            i += 1;
        } else if token == "--max-buffer-frames" {
            let value = args
                .get(i + 1)
                .filter(|v| !v.starts_with("--"))
                .ok_or("Missing --max-buffer-frames value (expected non-negative 32-bit integer, 0 = uncapped)")?;
            if buffer.is_some() {
                return Err("Duplicate --max-buffer-frames flag".into());
            }
            buffer = Some(parse_u32("--max-buffer-frames", value)?);
            i += 2;
        } else if let Some(value) = token.strip_prefix("--max-buffer-frames=") {
            if buffer.is_some() {
                return Err("Duplicate --max-buffer-frames flag".into());
            }
            buffer = Some(parse_u32("--max-buffer-frames", value)?);
            i += 1;
        } else {
            clean.push(token.clone());
            i += 1;
        }
    }
    if let Some(value) = fanout {
        crate::overrides::set_cli_override(
            "stream_max_fanout_frames",
            "--max-fanout-frames",
            &value.to_string(),
        );
    }
    if let Some(value) = buffer {
        crate::overrides::set_cli_override(
            "stream_max_buffer_frames",
            "--max-buffer-frames",
            &value.to_string(),
        );
    }
    Ok(clean)
}

/// Resolve the active connected streaming ceilings from persisted settings,
/// CLI flags, and the live R16 memory budget mode.
pub(crate) fn active_streaming_limits() -> crate::streaming_outputs::StreamingLimits {
    match runtime_settings() {
        Ok(reg) => crate::streaming_outputs::StreamingLimits::from_registry(&reg),
        Err(_) => crate::streaming_outputs::StreamingLimits::from_registry(
            &crate::settings_registry::SettingsRegistry::new(),
        ),
    }
}

/// Strip the window-surface backend CLI flag (`--window-backend MODE`,
/// `--window-backend=MODE`) from `args`, validate it strictly, and record the
/// chosen backend as a CLI override. `auto` defers to desktop detection and
/// takes precedence over the persisted `ui.window_backend` setting.
pub fn configure_and_strip_window_backend_cli(args: &[String]) -> R<Vec<String>> {
    let mut clean = Vec::with_capacity(args.len());
    if let Some(first) = args.first() {
        clean.push(first.clone());
    }
    let mut chosen: Option<String> = None;
    let mut record = |flag: &str, value: &str| -> R<()> {
        let normalized = value.trim().to_ascii_lowercase();
        if !matches!(normalized.as_str(), "auto" | "x11" | "wayland") {
            return Err(format!(
                "Unknown window backend {value} (expected auto, x11, or wayland)"
            ));
        }
        if chosen.is_some() {
            return Err(format!("Duplicate window backend flag: {flag}"));
        }
        chosen = Some(normalized);
        Ok(())
    };
    let mut i = 1usize;
    while i < args.len() {
        let token = &args[i];
        if token == "--window-backend" {
            let value = args
                .get(i + 1)
                .filter(|v| !v.starts_with("--"))
                .ok_or("Missing --window-backend value (expected auto, x11, or wayland)")?;
            record("--window-backend", value)?;
            i += 2;
        } else if let Some(value) = token.strip_prefix("--window-backend=") {
            if value.trim().is_empty() {
                return Err(
                    "Missing --window-backend value (expected auto, x11, or wayland)".into(),
                );
            }
            record("--window-backend", value)?;
            i += 1;
        } else {
            clean.push(token.clone());
            i += 1;
        }
    }
    if let Some(value) = chosen {
        crate::overrides::set_cli_override("window_backend", "--window-backend", &value);
    }
    Ok(clean)
}

/// Report the memory budget in force and the residency under it.
///
/// `--memory-budget-status` answers with the resource mode, the resident
/// system-memory ceiling and where it comes from, the reservation, the
/// measured capacities the budget was derived from, the residency and
/// headroom under it, and the modules the program holds.
pub fn memory_budget_status(a: &[String]) -> R<String> {
    let usage = "usage: --memory-budget-status";
    if a.first().is_some_and(|value| !value.starts_with("--")) {
        return Err(usage.into());
    }
    sync_memory_budget_settings()?;
    Ok(memory_budget_json(&crate::memory_budget::shared_status()).to_string())
}

fn runtime_limits_json(limits: &crate::memory_budget::RuntimeLimits) -> Value {
    json!({
        "mode": limits.mode.key(),
        "cpu_cores": limits.cpu_cores,
        "parallel_encodes": limits.parallel_encodes,
        "queue_memory_capped": limits.queue_memory_capped,
        "replay_ring_bytes": limits.replay_ring_bytes,
        "io_chunk_bytes": limits.io_chunk_bytes,
        "io_sync_each_chunk": limits.io_sync_each_chunk,
        "accelerators_uncapped": limits.accelerators_uncapped,
        "software_caps_lifted": limits.software_caps_lifted,
    })
}

/// The telemetry of one memory budget as the CLI reports it.
pub fn memory_budget_json(status: &crate::memory_budget::BudgetStatus) -> Value {
    json!({
        "conversion": crate::conversion_resources::Profile::current(crate::memory_budget::shared_config()).description(),
        "mode": status.mode.label(),
        "ceiling": status.ceiling.label(),
        "ceiling_source": match status.ceiling_source {
            crate::memory_budget::CeilingSource::Auto => "auto",
            crate::memory_budget::CeilingSource::Configured => "configured",
        },
        "ceiling_bytes": status.ceiling.bytes(),
        "mode_clamped": !status.mode.is_yolo()
            && status.measured_system_total != 0
            && match status.ceiling {
                crate::memory_budget::Ceiling::Bytes(bytes) => bytes > status.system_ceiling,
                crate::memory_budget::Ceiling::Uncapped => true,
                crate::memory_budget::Ceiling::Auto => false,
            },
        "reserve_bytes": status.reserve,
        "effective_reserve_bytes": status.effective_reserve,
        "system_ceiling": status.system_ceiling,
        "accelerator_ceiling": status.accelerator_ceiling,
        "combined_ceiling": status.combined_ceiling,
        "runtime": runtime_limits_json(&status.runtime_limits),
        "measured": {
            "system_total": status.measured_system_total,
            "system_available": status.measured_system_available,
            "accelerator_total": status.measured_accelerator_total,
            "accelerator_available": status.measured_accelerator_available,
            "unified": status.unified,
        },
        "resident_system": status.resident_system,
        "resident_accelerator": status.resident_accelerator,
        "resident_total": status.resident_total,
        "headroom_system": status.headroom_system,
        "headroom_accelerator": status.headroom_accelerator,
        "over_budget": status.over_budget,
        "modules": status.modules.iter().map(|module| json!({
            "name": module.name,
            "system_bytes": module.system_bytes,
            "accelerator_bytes": module.accelerator_bytes,
        })).collect::<Vec<_>>(),
        "last_load": status.last_load.as_ref().map(|report| json!({
            "name": report.name,
            "resident_system": report.resident_system,
            "resident_accelerator": report.resident_accelerator,
            "headroom_system": report.headroom_system,
            "headroom_accelerator": report.headroom_accelerator,
            "evicted": report.evicted,
        })),
        "last_mode": status.last_mode.as_ref().map(|report| json!({
            "mode": report.mode.label(),
            "resident_system": report.resident_system,
            "resident_accelerator": report.resident_accelerator,
            "ceiling_system": report.ceiling_system,
            "ceiling_accelerator": report.ceiling_accelerator,
            "evicted": report.evicted,
        })),
    })
}

/// The network delivery operation: deliver a file to a destination folder,
/// verify the bytes a target holds, or recover the jobs an interrupted
/// delivery left behind.
fn network_delivery_operation(input: &Value) -> R<Value> {
    let action = input
        .get("action")
        .and_then(Value::as_str)
        .unwrap_or("deliver");
    match action {
        "deliver" => {
            let source = input
                .get("source")
                .and_then(Value::as_str)
                .ok_or("The delivery names no source file")?;
            let destination = input
                .get("output")
                .and_then(Value::as_str)
                .ok_or("The delivery names no destination folder")?;
            let file_name = input
                .get("file_name")
                .and_then(Value::as_str)
                .map(str::to_owned)
                .unwrap_or_else(|| {
                    Path::new(source)
                        .file_name()
                        .map(|name| name.to_string_lossy().into_owned())
                        .unwrap_or_default()
                });
            let receipt = crate::network_delivery::Delivery::new(delivery_options(input)?)
                .deliver(Path::new(source), Path::new(destination), &file_name)?;
            Ok(delivery_receipt_json(&receipt))
        }
        "verify" => {
            let target = input
                .get("output")
                .and_then(Value::as_str)
                .ok_or("The verification names no target folder")?;
            let report = crate::network_delivery::verify_target(Path::new(target))?;
            let body = target_report_json(&report);
            if report.failed > 0 {
                return Err(body.to_string());
            }
            Ok(body)
        }
        "recover" => {
            let target = input
                .get("output")
                .and_then(Value::as_str)
                .ok_or("The recovery names no destination folder")?;
            let outcomes = crate::network_delivery::Delivery::new(delivery_options(input)?)
                .recover(Path::new(target))?;
            Ok(json!({
                "jobs": outcomes.iter().map(|outcome| json!({
                    "job": outcome.job,
                    "action": outcome.action.label(),
                    "note": outcome.note,
                })).collect::<Vec<_>>(),
            }))
        }
        other => Err(format!("Unknown network delivery action {other}")),
    }
}

/// The delivery options a request names, over the shipped defaults.
fn delivery_options(input: &Value) -> R<crate::network_delivery::DeliveryOptions> {
    sync_memory_budget_settings()?;
    let uint = |name: &str| -> R<Option<u64>> {
        match input.get(name) {
            None | Some(Value::Null) => Ok(None),
            Some(value) => value
                .as_u64()
                .map(Some)
                .ok_or_else(|| format!("The delivery {name} must be a whole number")),
        }
    };
    let mut options = crate::network_delivery::DeliveryOptions::default();
    let policy = crate::memory_budget::shared_policy();
    if let Some(chunk) = uint("chunk_bytes")? {
        if chunk == 0 {
            return Err("The delivery chunk_bytes must be at least one".into());
        }
        options.chunk_bytes = usize::try_from(chunk)
            .map_err(|_| "The delivery chunk_bytes does not fit this host".to_owned())?;
    } else if policy.mode.is_yolo() {
        options.chunk_bytes =
            crate::memory_budget::delivery_chunk_bytes(&policy, options.chunk_bytes);
    }
    if policy.mode.is_yolo() {
        options.sync_each_chunk = false;
    }
    if let Some(attempts) = uint("max_attempts")? {
        if attempts == 0 {
            return Err("The delivery max_attempts must be at least one".into());
        }
        options.max_attempts = u32::try_from(attempts)
            .map_err(|_| "The delivery max_attempts does not fit a count".to_owned())?;
    }
    if let Some(backoff) = uint("retry_backoff_ms")? {
        options.retry_base = Duration::from_millis(backoff);
    }
    if let Some(reserve) = uint("reserve_bytes")? {
        options.space.reserve_bytes = reserve;
    }
    Ok(options)
}

/// Hold a studio source's pictures back so it lines up with the other sources
/// in the mix.
///
/// The delay is kept in the settings registry, so it is there again after a
/// restart, and it is applied to the capture running in this process, so a
/// change reaches the compositor while that capture runs.
fn render_delay_operation(x: &Value) -> R<Value> {
    use crate::settings_registry::SettingValue;
    use disc_library::render_delay_filter::{
        self, RenderDelayAction, RenderDelayRequest, RenderDelaySpec,
    };

    let action = match x.get("action") {
        None | Some(Value::Null) => RenderDelayAction::Status,
        Some(Value::String(text)) => RenderDelayAction::parse(text)?,
        Some(_) => return Err("The render delay action must be text".into()),
    };
    let request = RenderDelayRequest::from_value(x)?;
    let mut settings = runtime_settings()?;
    let default = crate::settings_registry::render_delay_spec(&settings)?;
    let mut sources = crate::settings_registry::render_delay_sources(&settings)?;
    let policy = effective_memory_budget_policy()?;
    let frame_bytes = crate::settings_registry::canvas_frame_bytes(&settings);
    let live = render_delay_filter::active_control();

    match action {
        RenderDelayAction::Set => {
            let base = request
                .source
                .as_deref()
                .and_then(|id| sources.get(id).copied())
                .unwrap_or(default);
            let mut spec = request.spec(base)?;
            // Setting a delay turns it on unless the request says otherwise.
            spec.enabled = request.enabled.unwrap_or(true);
            match request.source.clone() {
                Some(source) => {
                    sources.insert(source.clone(), spec);
                    let estimated_bytes = render_delay_filter::validate_delay_plan_against_budget(
                        &default,
                        &sources,
                        frame_bytes,
                        &policy,
                    )?;
                    let document = render_delay_filter::sources_to_json(&sources).to_string();
                    settings
                        .set_user("render_delay.sources", SettingValue::Text(document))
                        .map_err(|e| e.to_string())?;
                    save_studio_settings(&settings)?;
                    render_delay_filter::apply_to_active(Some(&source), spec);
                    render_delay_result(
                        action,
                        Some(&source),
                        Some(&spec),
                        &default,
                        &sources,
                        live.is_some(),
                        estimated_bytes,
                    )
                }
                None => {
                    let estimated_bytes = render_delay_filter::validate_delay_plan_against_budget(
                        &spec,
                        &sources,
                        frame_bytes,
                        &policy,
                    )?;
                    let delay_ms = i64::try_from(spec.delay_ms)
                        .map_err(|_| "The render delay in milliseconds does not fit".to_owned())?;
                    let delay_frames = i64::try_from(spec.delay_frames)
                        .map_err(|_| "The render delay in frames does not fit".to_owned())?;
                    if !spec.enabled {
                        settings
                            .set_user("render_delay.enabled", SettingValue::Bool(false))
                            .map_err(|e| e.to_string())?;
                    }
                    settings
                        .set_user(
                            "render_delay.frame_rate_num",
                            SettingValue::Int(i128::from(spec.frame_rate_num)),
                        )
                        .map_err(|e| e.to_string())?;
                    settings
                        .set_user(
                            "render_delay.frame_rate_den",
                            SettingValue::Int(i128::from(spec.frame_rate_den)),
                        )
                        .map_err(|e| e.to_string())?;
                    settings
                        .set_user(
                            "render_delay.unit",
                            SettingValue::Text(spec.unit.as_str().into()),
                        )
                        .map_err(|e| e.to_string())?;
                    settings
                        .set_user(
                            "render_delay.delay_ms",
                            SettingValue::Int(i128::from(delay_ms)),
                        )
                        .map_err(|e| e.to_string())?;
                    settings
                        .set_user(
                            "render_delay.delay_frames",
                            SettingValue::Int(i128::from(delay_frames)),
                        )
                        .map_err(|e| e.to_string())?;
                    if spec.enabled {
                        settings
                            .set_user("render_delay.enabled", SettingValue::Bool(true))
                            .map_err(|e| e.to_string())?;
                    }
                    save_studio_settings(&settings)?;
                    render_delay_filter::apply_to_active(None, spec);
                    render_delay_result(
                        action,
                        None,
                        Some(&spec),
                        &spec,
                        &sources,
                        live.is_some(),
                        estimated_bytes,
                    )
                }
            }
        }
        RenderDelayAction::Clear => {
            match request.source.clone() {
                Some(source) => {
                    let removed = sources.remove(&source).is_some();
                    let document = render_delay_filter::sources_to_json(&sources).to_string();
                    settings
                        .set_user("render_delay.sources", SettingValue::Text(document))
                        .map_err(|e| e.to_string())?;
                    save_studio_settings(&settings)?;
                    render_delay_filter::clear_in_active(Some(&source));
                    let estimated_bytes = render_delay_filter::validate_delay_plan_against_budget(
                        &default,
                        &sources,
                        frame_bytes,
                        &crate::memory_budget::BudgetPolicy::new(
                            crate::memory_budget::ResourceMode::Yolo,
                            policy.capacity,
                        ),
                    )
                    .unwrap_or(0);
                    render_delay_result(
                        action,
                        Some(&source),
                        None,
                        &default,
                        &sources,
                        live.is_some(),
                        estimated_bytes,
                    )
                    .map(|mut result| {
                        if let Some(map) = result.as_object_mut() {
                            map.insert("removed".into(), json!(removed));
                        }
                        result
                    })
                }
                None => {
                    // Clearing without a source clears the default delay and
                    // every source's own delay with it.
                    sources.clear();
                    let document = render_delay_filter::sources_to_json(&sources).to_string();
                    settings
                        .set_user("render_delay.sources", SettingValue::Text(document))
                        .map_err(|e| e.to_string())?;
                    settings
                        .set_user("render_delay.enabled", SettingValue::Bool(false))
                        .map_err(|e| e.to_string())?;
                    save_studio_settings(&settings)?;
                    render_delay_filter::clear_in_active(None);
                    let cleared = RenderDelaySpec::disabled();
                    render_delay_result(
                        action,
                        None,
                        Some(&cleared),
                        &cleared,
                        &sources,
                        live.is_some(),
                        0,
                    )
                }
            }
        }
        RenderDelayAction::Status | RenderDelayAction::List => {
            let estimated_bytes = render_delay_filter::validate_delay_plan_against_budget(
                &default,
                &sources,
                frame_bytes,
                &crate::memory_budget::BudgetPolicy::new(
                    crate::memory_budget::ResourceMode::Yolo,
                    policy.capacity,
                ),
            )
            .unwrap_or(0);
            render_delay_result(
                action,
                request.source.as_deref(),
                None,
                &default,
                &sources,
                live.is_some(),
                estimated_bytes,
            )
        }
    }
}

/// The result the render delay operation answers with.
fn render_delay_result(
    action: disc_library::render_delay_filter::RenderDelayAction,
    source: Option<&str>,
    delay: Option<&disc_library::render_delay_filter::RenderDelaySpec>,
    default: &disc_library::render_delay_filter::RenderDelaySpec,
    sources: &std::collections::BTreeMap<
        String,
        disc_library::render_delay_filter::RenderDelaySpec,
    >,
    capture_running: bool,
    estimated_bytes: u64,
) -> R<Value> {
    let mut out = serde_json::Map::new();
    out.insert("action".into(), json!(action.as_str()));
    out.insert("ok".into(), json!(true));
    out.insert("capture_running".into(), json!(capture_running));
    out.insert("default".into(), default.to_json());
    if let Some(source) = source {
        out.insert("source".into(), json!(source));
    }
    if let Some(delay) = delay {
        out.insert("delay".into(), delay.to_json());
    }
    let listed: Vec<Value> = sources
        .iter()
        .map(|(id, spec)| {
            let mut entry = spec.to_json();
            if let Some(map) = entry.as_object_mut() {
                map.insert("source".into(), json!(id));
            }
            entry
        })
        .collect();
    out.insert("sources".into(), Value::Array(listed));
    // The running capture's own view of the delays, when a capture runs.
    let live_reports: Vec<Value> = disc_library::render_delay_filter::active_control()
        .and_then(|control| control.lock().ok().map(|held| held.reports().to_vec()))
        .unwrap_or_default()
        .iter()
        .map(|report| report.to_json())
        .collect();
    out.insert("capture_sources".into(), Value::Array(live_reports));
    let budget = crate::memory_budget::cached_shared_status();
    out.insert(
        "memory_budget".into(),
        json!({
            "mode": budget.mode.label(),
            "system_ceiling": budget.system_ceiling,
            "resident_system": budget.resident_system,
            "headroom_system": budget.headroom_system,
            "estimated_bytes": estimated_bytes,
            "over_budget": budget.over_budget,
        }),
    );
    Ok(Value::Object(out))
}

/// Scroll a studio source's picture over time, in any direction.
///
/// The scroll is kept in the settings registry, so it is there again after a
/// restart, and it is applied to the capture running in this process, so a
/// change reaches the compositor while that capture runs.
fn source_scroll_operation(x: &Value) -> R<Value> {
    use crate::settings_registry::SettingValue;
    use disc_library::source_scroll_filter::{self, ScrollAction, ScrollRequest, ScrollSpec};

    let action = match x.get("action") {
        None | Some(Value::Null) => ScrollAction::Status,
        Some(Value::String(text)) => ScrollAction::parse(text)?,
        Some(_) => return Err("The source scroll action must be text".into()),
    };
    let request = ScrollRequest::from_value(x)?;
    let mut settings = runtime_settings()?;
    let default = crate::settings_registry::source_scroll_spec(&settings)?;
    let mut sources = crate::settings_registry::source_scroll_sources(&settings)?;
    let live = source_scroll_filter::active_control();

    // The whole scroll state goes into the settings registry in one breath,
    // so a restart reads back exactly what the operation last wrote.
    let persist = |settings: &mut crate::settings_registry::SettingsRegistry,
                   default: &ScrollSpec,
                   sources: &std::collections::BTreeMap<String, ScrollSpec>|
     -> R<()> {
        let bounds_text = if default.bounds.x.is_none() && default.bounds.y.is_none() {
            String::new()
        } else {
            default.bounds.to_json().to_string()
        };
        settings
            .set_user(
                "source_scroll.sources",
                SettingValue::Text(source_scroll_filter::sources_to_json(sources).to_string()),
            )
            .map_err(|e| e.to_string())?;
        settings
            .set_user("source_scroll.enabled", SettingValue::Bool(default.enabled))
            .map_err(|e| e.to_string())?;
        settings
            .set_user(
                "source_scroll.speed_x",
                SettingValue::Float(default.speed_x),
            )
            .map_err(|e| e.to_string())?;
        settings
            .set_user(
                "source_scroll.speed_y",
                SettingValue::Float(default.speed_y),
            )
            .map_err(|e| e.to_string())?;
        settings
            .set_user(
                "source_scroll.edge_mode",
                SettingValue::Text(default.edge_mode.as_str().into()),
            )
            .map_err(|e| e.to_string())?;
        settings
            .set_user("source_scroll.paused", SettingValue::Bool(default.paused))
            .map_err(|e| e.to_string())?;
        settings
            .set_user("source_scroll.bounds", SettingValue::Text(bounds_text))
            .map_err(|e| e.to_string())?;
        save_studio_settings(settings)
    };

    match action {
        ScrollAction::Set => {
            let base = request
                .source
                .as_deref()
                .and_then(|id| sources.get(id).copied())
                .unwrap_or(default);
            let mut spec = request.spec(base)?;
            // Setting a scroll turns it on unless the request says otherwise.
            spec.enabled = request.enabled.unwrap_or(true);
            match request.source.clone() {
                Some(source) => {
                    sources.insert(source.clone(), spec);
                    persist(&mut settings, &default, &sources)?;
                    let applied = source_scroll_filter::apply_to_active(Some(&source), spec);
                    source_scroll_result(
                        action,
                        Some(&source),
                        Some(&spec),
                        &default,
                        &sources,
                        live.is_some(),
                    )
                    .map(|mut result| {
                        if let Some(map) = result.as_object_mut() {
                            map.insert("applied".into(), json!(applied));
                        }
                        result
                    })
                }
                None => {
                    persist(&mut settings, &spec, &sources)?;
                    let applied = source_scroll_filter::apply_to_active(None, spec);
                    source_scroll_result(action, None, Some(&spec), &spec, &sources, live.is_some())
                        .map(|mut result| {
                            if let Some(map) = result.as_object_mut() {
                                map.insert("applied".into(), json!(applied));
                            }
                            result
                        })
                }
            }
        }
        ScrollAction::Clear => match request.source.clone() {
            Some(source) => {
                let removed = sources.remove(&source).is_some();
                persist(&mut settings, &default, &sources)?;
                source_scroll_filter::clear_in_active(Some(&source));
                source_scroll_result(
                    action,
                    Some(&source),
                    None,
                    &default,
                    &sources,
                    live.is_some(),
                )
                .map(|mut result| {
                    if let Some(map) = result.as_object_mut() {
                        map.insert("removed".into(), json!(removed));
                    }
                    result
                })
            }
            None => {
                // Clearing without a source clears the default scroll and
                // every source's own scroll with it.
                let cleared = ScrollSpec::default();
                let sources = std::collections::BTreeMap::new();
                persist(&mut settings, &cleared, &sources)?;
                source_scroll_filter::clear_in_active(None);
                source_scroll_result(
                    action,
                    None,
                    Some(&cleared),
                    &cleared,
                    &sources,
                    live.is_some(),
                )
            }
        },
        ScrollAction::Pause | ScrollAction::Resume => {
            let paused = action == ScrollAction::Pause;
            let base = request
                .source
                .as_deref()
                .and_then(|id| sources.get(id).copied())
                .unwrap_or(default);
            let mut spec = base;
            spec.paused = paused;
            spec.validate()?;
            match request.source.clone() {
                Some(source) => {
                    sources.insert(source.clone(), spec);
                    persist(&mut settings, &default, &sources)?;
                    let applied = source_scroll_filter::apply_to_active(Some(&source), spec);
                    source_scroll_result(
                        action,
                        Some(&source),
                        Some(&spec),
                        &default,
                        &sources,
                        live.is_some(),
                    )
                    .map(|mut result| {
                        if let Some(map) = result.as_object_mut() {
                            map.insert("applied".into(), json!(applied));
                        }
                        result
                    })
                }
                None => {
                    persist(&mut settings, &spec, &sources)?;
                    let applied = source_scroll_filter::apply_to_active(None, spec);
                    source_scroll_result(action, None, Some(&spec), &spec, &sources, live.is_some())
                        .map(|mut result| {
                            if let Some(map) = result.as_object_mut() {
                                map.insert("applied".into(), json!(applied));
                            }
                            result
                        })
                }
            }
        }
        ScrollAction::Reset => {
            // A reset takes the picture back to its start; the scroll it
            // carries is kept, so nothing is written to the registry.
            let applied = match request.source.as_deref() {
                Some(source) => source_scroll_filter::reset_in_active_source(source),
                None => source_scroll_filter::reset_in_active(),
            };
            source_scroll_result(
                action,
                request.source.as_deref(),
                None,
                &default,
                &sources,
                live.is_some(),
            )
            .map(|mut result| {
                if let Some(map) = result.as_object_mut() {
                    map.insert("applied".into(), json!(applied));
                }
                result
            })
        }
        ScrollAction::Status | ScrollAction::List => source_scroll_result(
            action,
            request.source.as_deref(),
            None,
            &default,
            &sources,
            live.is_some(),
        ),
    }
}

/// The result the source scroll operation answers with.
fn source_scroll_result(
    action: disc_library::source_scroll_filter::ScrollAction,
    source: Option<&str>,
    scroll: Option<&disc_library::source_scroll_filter::ScrollSpec>,
    default: &disc_library::source_scroll_filter::ScrollSpec,
    sources: &std::collections::BTreeMap<String, disc_library::source_scroll_filter::ScrollSpec>,
    capture_running: bool,
) -> R<Value> {
    let mut out = serde_json::Map::new();
    out.insert("action".into(), json!(action.as_str()));
    out.insert("ok".into(), json!(true));
    out.insert("capture_running".into(), json!(capture_running));
    out.insert("default".into(), default.to_json());
    if let Some(source) = source {
        out.insert("source".into(), json!(source));
    }
    if let Some(scroll) = scroll {
        out.insert("scroll".into(), scroll.to_json());
    }
    let listed: Vec<Value> = sources
        .iter()
        .map(|(id, spec)| {
            let mut entry = spec.to_json();
            if let Some(map) = entry.as_object_mut() {
                map.insert("source".into(), json!(id));
            }
            entry
        })
        .collect();
    out.insert("sources".into(), Value::Array(listed));
    // The running capture's own view of the scrolls, when a capture runs.
    let live_reports: Vec<Value> = disc_library::source_scroll_filter::active_control()
        .and_then(|control| control.lock().ok().map(|held| held.reports().to_vec()))
        .unwrap_or_default()
        .iter()
        .map(|report| report.to_json())
        .collect();
    out.insert("capture_sources".into(), Value::Array(live_reports));
    Ok(Value::Object(out))
}
/// Validate that every key in an explicit `network_delivery`, `memory_budget`,
/// `live_chapter_markers`, `audio_loudness`, `audio_mastering`, `audio_route`,
/// `render_delay`, `source_scroll`, or `radio_song_history` request belongs to
/// the chosen operation and action.
pub(crate) fn validate_strict_operation_fields(
    name: &str,
    fields: &serde_json::Map<String, Value>,
) -> R<()> {
    match name {
        "game_capture" => {
            let action = match fields.get("action") {
                None => "status",
                Some(v) => v.as_str().ok_or("The game capture action must be text")?,
            };
            // The list below is the module's own per-action field set: a field
            // the operation reads but this list refuses would be unreachable
            // from the command line, and one listed here but not read would
            // pass the gate and then be refused deeper in.
            let allowed: &[&str] = match action {
                "list_targets" => &[
                    "action", "target", "method", "cursor", "fallback", "follow", "poll_ms",
                ],
                "status" => &[
                    "action", "target", "method", "cursor", "fallback", "follow", "poll_ms",
                ],
                "capture" => &[
                    "action", "target", "method", "cursor", "fallback", "follow", "poll_ms",
                    "output", "width", "height",
                ],
                other => return Err(format!("Unknown game_capture action {other}")),
            };
            for key in fields.keys() {
                if !allowed.contains(&key.as_str()) {
                    return Err(format!("Unknown game_capture field {key:?}"));
                }
            }
        }
        "render_delay" => {
            use disc_library::render_delay_filter::RenderDelayAction;
            let action = match fields.get("action") {
                None | Some(Value::Null) => RenderDelayAction::Status,
                Some(v) => RenderDelayAction::parse(
                    v.as_str().ok_or("The render delay action must be text")?,
                )?,
            };
            // The list below is the module's own per-action field set: a field
            // the operation reads but this list refuses would be unreachable
            // from the command line, and one listed here but not read would
            // pass the gate and then be refused deeper in.
            let allowed =
                disc_library::render_delay_filter::allowed_fields_for_action(action.as_str());
            for key in fields.keys() {
                if !allowed.contains(&key.as_str()) {
                    return Err(format!(
                        "Field {key:?} is not valid for render_delay action {}",
                        action.as_str()
                    ));
                }
            }
        }
        "source_scroll" => {
            use disc_library::source_scroll_filter::ScrollAction;
            let action = match fields.get("action") {
                None | Some(Value::Null) => ScrollAction::Status,
                Some(v) => {
                    ScrollAction::parse(v.as_str().ok_or("The source scroll action must be text")?)?
                }
            };
            // The list below is the module's own per-action field set: a field
            // the operation reads but this list refuses would be unreachable
            // from the command line, and one listed here but not read would
            // pass the gate and then be refused deeper in.
            let allowed =
                disc_library::source_scroll_filter::allowed_fields_for_action(action.as_str());
            for key in fields.keys() {
                if !allowed.contains(&key.as_str()) {
                    return Err(format!(
                        "Field {key:?} is not valid for source_scroll action {}",
                        action.as_str()
                    ));
                }
            }
        }
        "chroma_key" => {
            crate::chroma_key::validate_request_object(fields)?;
        }
        "halftone_print" => {
            crate::halftone_print::validate_request_object(fields)?;
        }
        "privacy_pixelation" => {
            crate::privacy_pixelation::validate_request_keys(fields.keys().map(String::as_str))?;
        }
        "studio_compositor" => {
            let action = fields
                .get("action")
                .and_then(Value::as_str)
                .unwrap_or("status");
            let allowed: &[&str] = match action {
                "status" => &["action"],
                "render" => &[
                    "action",
                    "show",
                    "show_file",
                    "scene",
                    "output",
                    "sources",
                    "sources_file",
                    "width",
                    "height",
                    "transparent",
                    "bit_depth",
                    "cancel_file",
                    "accelerator",
                    "workers",
                    "layout",
                    "transition",
                    "transition_to_scene",
                    "transition_progress",
                    "frames",
                    "fps",
                    "fps_num",
                    "fps_den",
                    "cfr",
                    "frame_durations_ms",
                    "codec",
                    "rate_control",
                    "passes",
                    "bitrate_kbps",
                    "max_bitrate_kbps",
                    "qp",
                    "crf",
                    "keyframe_interval",
                    "b_frames",
                    "profile",
                    "color_space",
                    "full_range",
                    "audio_source",
                    "audio_tracks",
                    "audio_bitrate_kbps",
                    "audio_resync",
                ],
                other => return Err(format!("Unknown studio_compositor action {other}")),
            };
            for (key, value) in fields {
                if !allowed.contains(&key.as_str()) {
                    return Err(format!(
                        "Unknown studio_compositor field {key:?} for {action}"
                    ));
                }
                match key.as_str() {
                    "width"
                    | "height"
                    | "workers"
                    | "frames"
                    | "fps"
                    | "fps_num"
                    | "fps_den"
                    | "bitrate_kbps"
                    | "max_bitrate_kbps"
                    | "keyframe_interval"
                    | "audio_bitrate_kbps"
                        if !value
                            .as_u64()
                            .is_some_and(|n| n > 0 && n <= u32::MAX as u64) =>
                    {
                        return Err(format!(
                            "studio_compositor.{key} must be a positive 32-bit integer"
                        ));
                    }
                    "bit_depth" if !matches!(value.as_u64(), Some(8 | 16)) => {
                        return Err("studio_compositor.bit_depth must be 8 or 16".into());
                    }
                    "frame_durations_ms"
                        if !value.as_array().is_some_and(|arr| {
                            !arr.is_empty()
                                && arr.iter().all(|v| {
                                    v.as_u64()
                                        .is_some_and(|n| n > 0 && n <= u32::MAX as u64)
                                })
                        }) =>
                    {
                        return Err(
                            "studio_compositor.frame_durations_ms must be a non-empty array of positive integers"
                                .into(),
                        );
                    }
                    "passes" if !matches!(value.as_u64(), Some(1 | 2)) => {
                        return Err("studio_compositor.passes must be 1 or 2".into());
                    }
                    "qp" | "crf" if !value.as_u64().is_some_and(|n| n <= 51) => {
                        return Err(format!(
                            "studio_compositor.{key} must be an integer from 0 to 51"
                        ));
                    }
                    "b_frames" if !value.as_u64().is_some_and(|n| n <= u8::MAX as u64) => {
                        return Err(
                            format!(
                                "studio_compositor.b_frames must be an integer from 0 to {}",
                                u8::MAX
                            ),
                        );
                    }
                    "transparent" | "cfr" | "full_range" if !value.is_boolean() => {
                        return Err(format!("studio_compositor.{key} must be a boolean"));
                    }
                    "show_file" | "sources_file" | "output" | "cancel_file" | "audio_source"
                        if !value.as_str().is_some_and(|s| !s.trim().is_empty()) =>
                    {
                        return Err(format!("studio_compositor.{key} must be a nonblank path"));
                    }
                    "scene"
                    | "transition_to_scene"
                    | "accelerator"
                    | "layout"
                    | "transition"
                    | "codec"
                    | "rate_control"
                    | "profile"
                    | "color_space"
                        if !value.is_string() =>
                    {
                        return Err(format!("studio_compositor.{key} must be text"));
                    }
                    "transition_progress"
                        if !value
                            .as_f64()
                            .is_some_and(|v| v.is_finite() && (0.0..=1.0).contains(&v)) =>
                    {
                        return Err(
                            "studio_compositor.transition_progress must be a number from 0 to 1"
                                .into(),
                        );
                    }
                    "show" if !value.is_object() && !value.is_string() => {
                        return Err(
                            "studio_compositor.show must be an object or JSON text".into(),
                        );
                    }
                    "sources" | "audio_resync" if !value.is_object() => {
                        return Err(format!("studio_compositor.{key} must be an object"));
                    }
                    "audio_tracks" if !value.is_array() => {
                        return Err("studio_compositor.audio_tracks must be an array".into());
                    }
                    _ => {}
                }
            }
        }
        "oil_paint_effect" => {
            crate::oil_paint::validate_request_object(fields)?;
        }
        "posterize_effect" => {
            crate::posterize_effect::validate_request_fields(fields.keys().map(String::as_str))?;
        }
        "kaleidoscope" => {
            crate::kaleidoscope::validate_request_object(fields)?;
        }
        "tilt_shift" => {
            crate::tilt_shift::validate_request_object(fields)?;
        }
        "motion_blur" => {
            crate::motion_blur::validate_request_object(fields)?;
        }
        "watercolor_effect" => {
            crate::watercolor_effect::validate_request_object(fields)?;
        }
        "emboss_effect" => {
            crate::emboss_effect::validate_request_object(fields)?;
        }
        "audials_autotag" => {
            let action = match fields.get("action") {
                None => "status",
                Some(v) => v
                    .as_str()
                    .ok_or("The audials_autotag action must be text")?,
            };
            // The list below is the module's own per-action field set: a
            // field the operation reads but this list refuses would be
            // unreachable from the command line, and one listed here but not
            // read would pass the gate and then be refused deeper in.
            let allowed: &[&str] = match action {
                "status" => &["action", "wishlist_dir"],
                "analyze" => &[
                    "action",
                    "source",
                    "metadata",
                    "silence_threshold_db",
                    "min_silence_seconds",
                    "detect_fades",
                    "padding_ms",
                ],
                "split" => &[
                    "action",
                    "source",
                    "metadata",
                    "output_dir",
                    "output_format",
                    "cover",
                    "embed_cover",
                    "write_tags",
                    "name_template",
                    "album",
                    "artist",
                    "genre",
                    "min_track_seconds",
                    "silence_threshold_db",
                    "min_silence_seconds",
                    "detect_fades",
                    "padding_ms",
                ],
                "wishlist" => &[
                    "action",
                    "source",
                    "metadata",
                    "output_dir",
                    "output_format",
                    "cover",
                    "embed_cover",
                    "write_tags",
                    "name_template",
                    "album",
                    "artist",
                    "genre",
                    "match_genre",
                    "wishlist_dir",
                    "silence_threshold_db",
                    "min_silence_seconds",
                    "detect_fades",
                    "padding_ms",
                ],
                "enrich" => &[
                    "action", "source", "metadata", "output", "cover", "album", "artist", "genre",
                ],
                "embed_cover" => &["action", "source", "output", "cover"],
                other => return Err(format!("Unknown audials_autotag action {other}")),
            };
            for key in fields.keys() {
                if !allowed.contains(&key.as_str()) {
                    return Err(format!("Unknown audials_autotag field {key:?}"));
                }
            }
        }
        "live_chapter_markers" => {
            let action = match fields.get("action") {
                None => "status",
                Some(v) => v
                    .as_str()
                    .ok_or("The live chapter marker action must be text")?,
            };
            // The list below is the module's own per-action field set: a field
            // the operation reads but this list refuses would be unreachable
            // from the command line, and one listed here but not read would
            // pass the gate and then be refused deeper in.
            let allowed: &[&str] = match action {
                "add_marker" => &["action", "label", "metadata", "source"],
                "list_markers" => &["action"],
                "rename_marker" => &["action", "id", "label"],
                "remove_marker" => &["action", "id"],
                "split_now" | "pause" | "resume" | "status" => &["action"],
                "embed_chapters" => &["action", "source", "output", "markers", "journal"],
                "recover" => &["action", "directory", "finalize"],
                other => return Err(format!("Unknown live_chapter_markers action {other}")),
            };
            for key in fields.keys() {
                if !allowed.contains(&key.as_str()) {
                    return Err(format!("Unknown live_chapter_markers field {key:?}"));
                }
            }
        }
        "network_delivery" => {
            let action = match fields.get("action") {
                None => "deliver",
                Some(v) => v
                    .as_str()
                    .ok_or("The network delivery action must be text")?,
            };
            let allowed: &[&str] = match action {
                "deliver" => &[
                    "action",
                    "source",
                    "output",
                    "file_name",
                    "chunk_bytes",
                    "max_attempts",
                    "retry_backoff_ms",
                    "reserve_bytes",
                ],
                "verify" => &["action", "output"],
                "recover" => &[
                    "action",
                    "output",
                    "chunk_bytes",
                    "max_attempts",
                    "retry_backoff_ms",
                    "reserve_bytes",
                ],
                other => return Err(format!("Unknown network delivery action {other}")),
            };
            for key in fields.keys() {
                if !allowed.contains(&key.as_str()) {
                    return Err(format!("Unknown network_delivery field {key:?}"));
                }
            }
        }
        "dlna" => {
            let action = match fields.get("action") {
                None => "status",
                Some(v) => v.as_str().ok_or("The media server action must be text")?,
            };
            crate::dlna::validate_request(action, fields)?;
        }
        "scene_collections" => {
            crate::scene_collections::validate_request_object(fields)?;
        }
        "bmp_sequence" => {
            let action = match fields.get("action") {
                None => "export",
                Some(v) => v
                    .as_str()
                    .ok_or("The bitmap sequence action must be text")?,
            };
            let allowed = crate::bmp_sequence::allowed_fields_for_action(action)?;
            for key in fields.keys() {
                if !allowed.contains(&key.as_str()) {
                    return Err(format!("Unknown bmp_sequence field {key:?}"));
                }
            }
        }
        "psd_sequence" => {
            let action = match fields.get("action") {
                None => "export",
                Some(v) => v
                    .as_str()
                    .ok_or("The layered document sequence action must be text")?,
            };
            let allowed = crate::psd_sequence::allowed_fields_for_action(action)?;
            for key in fields.keys() {
                if !allowed.contains(&key.as_str()) {
                    return Err(format!("Unknown psd_sequence field {key:?}"));
                }
            }
        }
        "library_playlists" => {
            let action = match fields.get("action") {
                None => "status",
                Some(v) => v
                    .as_str()
                    .ok_or("The library playlist action must be text")?,
            };
            let allowed = crate::library_playlists::allowed_fields_for_action(action)?;
            for key in fields.keys() {
                if !allowed.contains(&key.as_str()) {
                    return Err(format!("Unknown library_playlists field {key:?}"));
                }
            }
        }
        "farbfeld_sequence" => {
            let action = match fields.get("action") {
                None => "export",
                Some(v) => v
                    .as_str()
                    .ok_or("The farbfeld sequence action must be text")?,
            };
            let allowed = crate::farbfeld_sequence::allowed_fields_for_action(action)?;
            for key in fields.keys() {
                if !allowed.contains(&key.as_str()) {
                    return Err(format!("Unknown farbfeld_sequence field {key:?}"));
                }
            }
        }
        "dds_sequence" => {
            let action = match fields.get("action") {
                None => "export",
                Some(v) => v.as_str().ok_or("The DDS sequence action must be text")?,
            };
            let allowed = crate::dds_sequence::allowed_fields_for_action(action)?;
            for key in fields.keys() {
                if !allowed.contains(&key.as_str()) {
                    return Err(format!("Unknown dds_sequence field {key:?}"));
                }
            }
        }
        "sgi_rgb_sequence" => {
            let action = match fields.get("action") {
                None => "export",
                Some(v) => v
                    .as_str()
                    .ok_or("The SGI RGB sequence action must be text")?,
            };
            let allowed = crate::sgi_rgb_sequence::allowed_fields_for_action(action)?;
            for key in fields.keys() {
                if !allowed.contains(&key.as_str()) {
                    return Err(format!("Unknown sgi_rgb_sequence field {key:?}"));
                }
            }
        }
        "scene_cut" => {
            crate::scene_cut::validate_request_fields(fields)?;
        }
        "beat_analysis" => {
            crate::beat_analysis::validate_request_fields(fields)?;
        }
        "midi_control" => {
            // The list below is the mapping module's own per-action field
            // set: a field the operation reads but this list refuses would be
            // unreachable from the command line, and one listed here but not
            // read would pass the gate and then be refused deeper in.
            let action = match fields.get("action") {
                None => "state",
                Some(v) => v.as_str().ok_or("The MIDI control action must be text")?,
            };
            let allowed: &[&str] = match action {
                "devices" | "state" | "profiles" | "actions" => &["action"],
                "learn_cancel" => &[
                    "action",
                    "output_device",
                    "feedback_enabled",
                    "active_profile",
                ],
                "profile_save" => &["action", "name", "profile", "bindings", "active_profile"],
                "profile_delete" | "profile_activate" => &["action", "name", "active_profile"],
                "profile_export" => &["action", "name", "path"],
                "profile_import" => &["action", "path", "active_profile"],
                "bind" => &["action", "profile", "trigger", "target", "active_profile"],
                "unbind" => &["action", "profile", "trigger", "active_profile"],
                "learn_start" => &[
                    "action",
                    "profile",
                    "target",
                    "learn_timeout_ms",
                    "output_device",
                    "feedback_enabled",
                    "active_profile",
                ],
                "feedback" => &["action", "enabled", "lights", "note_hold_ms", "colors"],
                "run" => &[
                    "action",
                    "bytes",
                    "message",
                    "path",
                    "output_device",
                    "feedback_enabled",
                    "note_hold_ms",
                    "active_profile",
                ],
                "listen" => &[
                    "action",
                    "duration_ms",
                    "learn_timeout_ms",
                    "input_device",
                    "output_device",
                    "feedback_enabled",
                    "note_hold_ms",
                    "active_profile",
                ],
                other => return Err(format!("Unknown midi_control action {other}")),
            };
            for key in fields.keys() {
                if !allowed.contains(&key.as_str()) {
                    return Err(format!("Unknown midi_control field {key:?}"));
                }
            }
        }
        "memory_budget" => {
            const ALL_FIELDS: &[&str] = &[
                "action",
                "mode",
                "ceiling_bytes",
                "reserve_bytes",
                "name",
                "system_bytes",
                "accelerator_bytes",
            ];
            for key in fields.keys() {
                if !ALL_FIELDS.contains(&key.as_str()) {
                    return Err(format!("Unknown memory_budget field {key:?}"));
                }
            }
            let action = match fields.get("action") {
                None => "status",
                Some(v) => v.as_str().ok_or("The memory budget action must be text")?,
            };
            let allowed: &[&str] = match action {
                "status" => &["action"],
                "configure" => &["action", "mode", "ceiling_bytes", "reserve_bytes"],
                "policy" => &["action", "mode"],
                "reserve" => &["action", "reserve_bytes"],
                "ceiling" => &["action", "ceiling_bytes"],
                "load" => &["action", "name", "system_bytes", "accelerator_bytes"],
                "unload" | "touch" => &["action", "name"],
                other => return Err(format!("Unknown memory budget action {other}")),
            };
            let doc = Value::Object(fields.clone());
            if fields.contains_key("mode") {
                let _ = budget_mode(&doc)?;
            }
            if fields.contains_key("ceiling_bytes") {
                let _ = budget_ceiling(&doc)?;
            }
            if let Some(reserve) = fields.get("reserve_bytes") {
                let _ = parse_budget_reserve_bytes(reserve)?;
            }
            if let Some(system_bytes) = fields.get("system_bytes") {
                if !system_bytes.is_null() {
                    system_bytes.as_u64().ok_or(
                        "Invalid system_bytes: the module system_bytes must be a whole number of bytes",
                    )?;
                }
            }
            if let Some(accelerator_bytes) = fields.get("accelerator_bytes") {
                if !accelerator_bytes.is_null() {
                    accelerator_bytes.as_u64().ok_or(
                        "Invalid accelerator_bytes: the module accelerator_bytes must be a whole number of bytes",
                    )?;
                }
            }
            if !matches!(action, "load" | "unload" | "touch") {
                if let Some(name) = fields.get("name") {
                    name.as_str()
                        .map(str::trim)
                        .filter(|v| !v.is_empty())
                        .ok_or("Invalid name: module name must be non-empty text")?;
                }
            }
            for key in fields.keys() {
                if !allowed.contains(&key.as_str()) {
                    return Err(format!(
                        "Field {key:?} is not valid for memory_budget action {action:?}"
                    ));
                }
            }
        }
        "library_catalog" => {
            let action = match fields.get("action") {
                None | Some(Value::Null) => {
                    return Err(
                        "The catalog operation needs an action: scan, report, save, recover, status or a collection action."
                            .into(),
                    );
                }
                Some(v) => v
                    .as_str()
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .ok_or("The catalog action must be text")?
                    .to_ascii_lowercase(),
            };
            let allowed: &[&str] = match action.as_str() {
                // The scan module reads the digest flag and the interface
                // refresh sends it, so the engine list carries it too.
                "scan" => &["action", "root", "directory", "digest"],
                "report" | "recover" | "status" => &["action", "directory"],
                "save" => &["action", "source", "destination", "file_name", "directory"],
                "collections" | "auto_group_franchises" => &["action", "root"],
                "create_collection" => &["action", "root", "name"],
                "rename_collection" => &["action", "root", "collection", "new_name"],
                "order_collections" => &["action", "root", "names"],
                "order_items" => &["action", "root", "collection", "items"],
                "delete_collection" => &["action", "root", "collection"],
                "assign_items" | "remove_items" => &["action", "root", "collection", "items"],
                other => return Err(format!("The catalog operation has no {other} action.")),
            };
            reject_unknown_fields(&Value::Object(fields.clone()), "library_catalog", allowed)?;
            if let Some(digest) = fields.get("digest") {
                if !digest.is_boolean() && !digest.is_null() {
                    return Err("Invalid digest: expected a boolean or null.".into());
                }
            }
            if let Some(include_nfo) = fields.get("include_nfo") {
                if !include_nfo.is_boolean() && !include_nfo.is_null() {
                    return Err("Invalid include_nfo: expected a boolean or null.".into());
                }
            }
            if matches!(action.as_str(), "order_collections") {
                validate_collection_text_list(fields.get("names"), "names")?;
            }
            if matches!(
                action.as_str(),
                "order_items" | "assign_items" | "remove_items"
            ) {
                validate_collection_text_list(fields.get("items"), "items")?;
            }
        }
        "library_search" => {
            let configured = match fields.get("action") {
                None | Some(Value::Null) => None,
                Some(v) => Some(
                    v.as_str()
                        .map(str::trim)
                        .filter(|s| !s.is_empty())
                        .ok_or("The library search action must be text")?
                        .to_ascii_lowercase(),
                ),
            };
            let action = configured.as_deref().unwrap_or("search");
            let allowed = crate::library_search::allowed_fields_for_action(action)?;
            reject_unknown_fields(&Value::Object(fields.clone()), "library_search", allowed)?;
            if let Some(digest) = fields.get("digest") {
                if !digest.is_boolean() && !digest.is_null() {
                    return Err("Invalid digest: expected a boolean or null.".into());
                }
            }
            if let Some(include_nfo) = fields.get("include_nfo") {
                if !include_nfo.is_boolean() && !include_nfo.is_null() {
                    return Err("Invalid include_nfo: expected a boolean or null.".into());
                }
            }
            if let Some(filters) = fields.get("filters").and_then(Value::as_object) {
                if let Some(include_nfo) = filters.get("include_nfo") {
                    if !include_nfo.is_boolean() && !include_nfo.is_null() {
                        return Err("Invalid include_nfo: expected a boolean or null.".into());
                    }
                }
            }
            if let Some(workers) = fields.get("workers") {
                if !workers.is_null() && !workers.as_i64().is_some_and(|n| n >= 0) {
                    return Err("Invalid workers: expected a whole number of 0 or more.".into());
                }
            }
        }
        "output_projector" => {
            crate::output_projector::validate_request_fields(fields)?;
        }
        "delivery_presets" => {
            let action = match fields.get("action") {
                None | Some(Value::Null) => {
                    return Err(
                        "The delivery preset operation needs an action: list, catalog, plan, add, replace, remove, import or export."
                            .into(),
                    );
                }
                Some(v) => v
                    .as_str()
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .ok_or("The delivery preset action must be text")?,
            };
            let allowed: &[&str] = match action {
                "list" | "catalog" => &["action", "catalog", "overrides"],
                "export" => &["action", "catalog", "overrides", "output", "overwrite"],
                "plan" => &["action", "preset", "duration_seconds", "catalog", "overrides"],
                "add" | "replace" => &["action", "preset", "catalog"],
                "remove" => &["action", "preset", "catalog"],
                "import" => &["action", "file", "catalog"],
                other => {
                    return Err(format!(
                        "The delivery preset operation has no {other:?} action."
                    ))
                }
            };
            reject_unknown_fields(
                &Value::Object(fields.clone()),
                "delivery_presets",
                allowed,
            )?;
            if let Some(overwrite) = fields.get("overwrite") {
                if !overwrite.is_boolean() {
                    return Err("The export overwrite flag must be a boolean true or false.".into());
                }
            }
        }
        "audio_track_splitter" => {
            let action = match fields.get("action") {
                None => "analyze",
                Some(v) => v
                    .as_str()
                    .ok_or("The audio track splitter action must be text")?,
            };
            let allowed: &[&str] = match action {
                "analyze" => &[
                    "action",
                    "input",
                    "silence_threshold_db",
                    "min_silence_seconds",
                    "detect_fades",
                    "padding_ms",
                    "manual_splits",
                ],
                "split" => &[
                    "action",
                    "input",
                    "output_dir",
                    "output_format",
                    "silence_threshold_db",
                    "min_silence_seconds",
                    "detect_fades",
                    "padding_ms",
                    "manual_splits",
                    "name_template",
                    "write_tags",
                    "track_sheet",
                ],
                "tag" => &["action", "input", "output", "write_tags", "tags"],
                "status" => &["action"],
                other => return Err(format!("Unknown audio track splitter action {other}")),
            };
            for key in fields.keys() {
                if !allowed.contains(&key.as_str()) {
                    return Err(format!("Unknown audio_track_splitter field {key:?}"));
                }
            }
        }
        "music_video_rip" => {
            let action = match fields.get("action") {
                None => "rip",
                Some(v) => v
                    .as_str()
                    .ok_or("The music video rip action must be text")?,
            };
            let allowed: &[&str] = match action {
                "status" => &["action"],
                "detect" => &[
                    "action",
                    "input",
                    "workers",
                    "sensitivity",
                    "min_clip_ms",
                    "max_clip_ms",
                    "silence_db",
                    "min_silence_ms",
                    "boundary_window_ms",
                    "confidence_floor",
                    "confidence_span",
                    "level_window_ms",
                    "level_hop_ms",
                    "fft_size",
                    "frame_hop_ms",
                    "peak_floor_percent",
                    "peaks_per_frame",
                    "peak_tolerance",
                    "spectral_change_percent",
                    "onset_match_ms",
                    "tempo_min_bpm",
                    "tempo_max_bpm",
                    "grid_size",
                    "black_luma",
                    "shot_change_level",
                    "still_level",
                    "title_card_frames",
                    "title_card_extreme_percent",
                    "overlay_change_level",
                    "silence_weight",
                    "spectral_weight",
                    "onset_weight",
                    "shot_weight",
                    "title_card_weight",
                    "letterbox_weight",
                    "overlay_weight",
                ],
                "rip" => &[
                    "action",
                    "input",
                    "output_dir",
                    "container",
                    "cut_mode",
                    "name_template",
                    "lyrics_source",
                    "catalog_dir",
                    "cover_path",
                    "write_tags",
                    "write_cover",
                    "write_lyrics_sidecar",
                    "overwrite",
                    "video_bitrate_kbps",
                    "audio_bitrate_kbps",
                    "workers",
                    "sensitivity",
                    "min_clip_ms",
                    "max_clip_ms",
                    "silence_db",
                    "min_silence_ms",
                    "boundary_window_ms",
                    "confidence_floor",
                    "confidence_span",
                    "level_window_ms",
                    "level_hop_ms",
                    "fft_size",
                    "frame_hop_ms",
                    "peak_floor_percent",
                    "peaks_per_frame",
                    "peak_tolerance",
                    "spectral_change_percent",
                    "onset_match_ms",
                    "tempo_min_bpm",
                    "tempo_max_bpm",
                    "grid_size",
                    "black_luma",
                    "shot_change_level",
                    "still_level",
                    "title_card_frames",
                    "title_card_extreme_percent",
                    "overlay_change_level",
                    "silence_weight",
                    "spectral_weight",
                    "onset_weight",
                    "shot_weight",
                    "title_card_weight",
                    "letterbox_weight",
                    "overlay_weight",
                ],
                "identify" => &["action", "input", "catalog_dir"],
                "lyrics" => &["action", "input", "output", "lyrics_source", "overwrite"],
                other => {
                    return Err(format!(
                        "Unknown music video rip action {other}; expected status, detect, rip, identify or lyrics"
                    ))
                }
            };
            for key in fields.keys() {
                if !allowed.contains(&key.as_str()) {
                    return Err(format!("Unknown music_video_rip field {key:?}"));
                }
            }
        }
        "premiere_ingest" => crate::premiere_ingest::IngestRequest::validate_fields(fields)?,
        "restore_presets" => {
            if let Some(action_value) = fields.get("action") {
                let action = action_value
                    .as_str()
                    .ok_or("The restore presets action must be text")?;
                let allowed: &[&str] = match action {
                    "list" => &["action"],
                    "show" => &["action", "id", "preset"],
                    "plan" => &[
                        "action",
                        "id",
                        "preset",
                        "source",
                        "target_height",
                        "default_preset",
                        "ai_refine",
                        "width",
                        "height",
                        "target",
                        "ask",
                        "field_order",
                    ],
                    "apply" => &[
                        "action",
                        "id",
                        "preset",
                        "source",
                        "output",
                        "target_height",
                        "target",
                        "container",
                        "default_preset",
                        "ai_refine",
                        "ask",
                        "field_order",
                    ],
                    "status" => &["action"],
                    "save" => &[
                        "action",
                        "id",
                        "label",
                        "description",
                        "class",
                        "source_height",
                        "default_height",
                        "max_height",
                        "recipe",
                        "based_on",
                        "tags",
                        "overwrite",
                    ],
                    "duplicate" => &[
                        "action",
                        "id",
                        "preset",
                        "new_id",
                        "label",
                        "recipe",
                        "overwrite",
                    ],
                    "delete" => &["action", "id", "preset"],
                    "export" => &["action", "id", "preset", "output"],
                    "import" => &["action", "source", "preset_data", "overwrite"],
                    "preview" => &[
                        "action",
                        "id",
                        "preset",
                        "source",
                        "output",
                        "target_height",
                        "target",
                        "default_preset",
                        "ai_refine",
                        "ask",
                        "field_order",
                        "frame_index",
                    ],
                    other => {
                        return Err(format!(
                            "Unknown restore presets action {other}; the operation answers \
list, show, plan, apply, status, save, duplicate, delete, import, export and preview"
                        ))
                    }
                };
                for key in fields.keys() {
                    if !allowed.contains(&key.as_str()) {
                        return Err(format!("Unknown restore_presets field {key:?}"));
                    }
                }
                let named = |name: &str| {
                    fields.get(name).is_some_and(|value| {
                        value.is_string() && !value.as_str().unwrap_or("").trim().is_empty()
                    })
                };
                match action {
                    "show" => {
                        if !named("id") && !named("preset") {
                            return Err("The show action names the preset with id or preset".into());
                        }
                    }
                    "plan" => {
                        let has_dims = fields.contains_key("width")
                            || fields.contains_key("height")
                            || fields.contains_key("target");
                        if !named("source") && !has_dims {
                            return Err("The plan action names the source file with source".into());
                        }
                    }
                    "apply" => {
                        if !named("source") {
                            return Err("The apply action names the source file with source".into());
                        }
                        if !named("output") {
                            return Err("The apply action names the output file with output".into());
                        }
                        if let Some(container) = fields.get("container") {
                            let text = container
                                .as_str()
                                .ok_or("The container field must be a name")?
                                .trim();
                            if text.is_empty() {
                                return Err("The container field is empty".into());
                            }
                        }
                    }
                    "save" => {
                        if !named("id") {
                            return Err("The save action names the custom preset with id".into());
                        }
                    }
                    "duplicate" => {
                        if !named("id") && !named("preset") {
                            return Err(
                                "The duplicate action names the source preset with id or preset"
                                    .into(),
                            );
                        }
                        if !named("new_id") {
                            return Err(
                                "The duplicate action names the new preset with new_id".into()
                            );
                        }
                    }
                    "delete" => {
                        if !named("id") && !named("preset") {
                            return Err(
                                "The delete action names the custom preset with id or preset"
                                    .into(),
                            );
                        }
                    }
                    "import" => {
                        if !named("source") && fields.get("preset_data").is_none() {
                            return Err(
                                "The import action provides a preset file with source or inline preset_data"
                                    .into(),
                            );
                        }
                    }
                    "preview" => {
                        if !named("source") {
                            return Err(
                                "The preview action names the source file with source".into()
                            );
                        }
                    }
                    _ => {}
                }
            } else {
                for key in fields.keys() {
                    if !matches!(
                        key.as_str(),
                        "preset" | "width" | "height" | "target" | "ask"
                    ) {
                        return Err(format!("Unknown restore_presets field {key:?}"));
                    }
                }
            }
        }
        "recording_pause" => {
            for key in fields.keys() {
                if !matches!(key.as_str(), "action" | "connection") {
                    return Err(format!("Unknown recording_pause field {key:?}"));
                }
            }
            if let Some(v) = fields.get("action") {
                let text = v
                    .as_str()
                    .ok_or("The recording pause action must be text")?;
                crate::recording_pause::PauseAction::parse(text)?;
            }
            if let Some(v) = fields.get("connection") {
                if let Some(text) = v.as_str() {
                    if text.len() > crate::recording_pause::MAX_CONNECTION_PATH_BYTES {
                        return Err(format!(
                            "The recording pause connection path exceeds {} bytes",
                            crate::recording_pause::MAX_CONNECTION_PATH_BYTES
                        ));
                    }
                } else if !v.is_null() {
                    return Err("The recording pause connection must be a file path".into());
                }
            }
        }
        "ab_compare" => {
            let allowed: &[&str] = &[
                "source",
                "second",
                "output",
                "reference",
                "alignment",
                "mode",
                "split_ratio",
                "difference_gain",
                "metrics",
                "video_codec",
                "rate_control",
                "multipass",
                "video_bitrate_kbps",
                "max_bitrate_kbps",
                "qp_crf",
                "cfr",
                "output_fps",
                "keyframe_interval",
                "preset",
                "profile",
            ];
            reject_unknown_fields(&Value::Object(fields.clone()), "ab_compare", allowed)?;
            for (field, choices) in [
                ("reference", ["first", "second"]),
                ("alignment", ["frame", "time"]),
            ] {
                if fields
                    .get(field)
                    .is_some_and(|v| !v.as_str().is_some_and(|s| choices.contains(&s)))
                {
                    return Err(format!("Invalid comparison {field}"));
                }
            }
            for required in ["source", "second", "output"] {
                let value = fields
                    .get(required)
                    .ok_or_else(|| format!("The A/B comparison needs {required}"))?;
                let text = value
                    .as_str()
                    .map(str::trim)
                    .filter(|text| !text.is_empty())
                    .ok_or_else(|| format!("The ab_compare {required} must name a file"))?;
                if Path::new(text)
                    .components()
                    .any(|c| matches!(c, std::path::Component::ParentDir))
                {
                    return Err(format!(
                        "The ab_compare {required} path must not contain parent directory traversal ('..')"
                    ));
                }
            }
            validate_ab_compare_option_fields(fields, true)?;
        }
        "color_scopes" => {
            crate::color_scopes::validate_request(&Value::Object(fields.clone()))?;
        }
        "motion_tracking_masks" => {
            crate::motion_tracking_masks::validate_request(fields)?;
        }
        "caption_burn_in" => {
            crate::caption_burn_in::validate_request(&Value::Object(fields.clone()))?;
        }
        "clip_color_match" => {
            crate::clip_color_match::validate_request(&Value::Object(fields.clone()))?;
        }
        "video_stabilizer" => {
            crate::video_stabilizer::validate_request(&Value::Object(fields.clone()))?;
        }
        "library_export" => {
            crate::library_export::validate_request_fields(fields)?;
        }
        "actor_director_tag_search" => {
            crate::actor_director_tag_search::validate_request_fields(fields)?;
        }
        "media_version_grouping" => crate::media_version_grouping::validate(fields, false)?,
        "library_tag_naming" => {
            crate::library_tag_naming::validate_request_fields(fields)?;
        }
        "portable_device_transfer" => {
            let text = Value::Object(fields.clone()).to_string();
            crate::portable_device_transfer::validate_json(&text, false)?;
        }
        "captions" => {
            let action = match fields.get("action") {
                None | Some(Value::Null) => "report",
                Some(v) => v.as_str().ok_or("The captions action must be text")?,
            };
            let allowed: &[&str] = match action {
                "report" => &[
                    "action",
                    "source",
                    "source_frame_rate",
                    "target_frame_rate",
                    "max_chars_per_line",
                    "max_lines",
                ],
                "convert" => &["action", "source", "output", "format", "overwrite"],
                "conform" => &[
                    "action",
                    "source",
                    "output",
                    "format",
                    "source_frame_rate",
                    "target_frame_rate",
                    "overwrite",
                ],
                "shift" => &[
                    "action",
                    "source",
                    "output",
                    "format",
                    "timing_offset_ms",
                    "overwrite",
                ],
                "fix_overlaps" => &[
                    "action",
                    "source",
                    "output",
                    "format",
                    "overlap_policy",
                    "overwrite",
                ],
                "layout" => &[
                    "action",
                    "source",
                    "output",
                    "format",
                    "max_chars_per_line",
                    "max_lines",
                    "overwrite",
                ],
                "decode_cea" => &[
                    "action",
                    "source",
                    "output",
                    "format",
                    "cea_channel",
                    "overwrite",
                ],
                other => return Err(format!("Unknown captions action {other}")),
            };
            reject_unknown_fields(&Value::Object(fields.clone()), "captions", allowed)?;
        }
        "radio_podcast" => {
            crate::radio_subscriptions::validate_operation(fields)?;
        }
        "streaming_outputs" => {
            let action = fields
                .get("action")
                .and_then(Value::as_str)
                .ok_or("The streaming_outputs action must be text")?;
            crate::streaming_outputs::validate_request(action, fields)?;
        }
        "composition_outputs" => {
            crate::composition_outputs::validate(fields, false)?;
        }
        "broadcast_capture" => {
            crate::broadcast_capture::validate_request(fields)?;
        }
        "stream_health" => {
            // The stream health operation carries its own per-action field
            // set, so the command line and the served tool refuse the same
            // request for the same reason. When no action is given, still
            // reject unknown keys before reporting the missing action.
            if !fields.contains_key("action") {
                crate::operation_contract::check(
                    "stream_health",
                    &Value::Object(fields.clone()),
                    false,
                )?;
            }
            let action = fields
                .get("action")
                .and_then(Value::as_str)
                .ok_or("The stream_health action must be text")?;
            crate::stream_health::validate_request(action, fields)?;
        }
        "capture_performance" => {
            // The capture performance operation carries its own per-action
            // field set, so the command line and the served tool refuse the
            // same request for the same reason. When no action is given,
            // still reject unknown keys before reporting the missing action.
            if !fields.contains_key("action") {
                crate::operation_contract::check(
                    "capture_performance",
                    &Value::Object(fields.clone()),
                    false,
                )?;
            }
            let action = fields
                .get("action")
                .and_then(Value::as_str)
                .ok_or("The capture_performance action must be text")?;
            crate::capture_performance::validate_request(action, fields)?;
            if action == "thresholds" {
                // The levels answer with the operation's own scoped refusal
                // instead of the contract's generic out-of-range message.
                crate::capture_performance::validate_threshold_levels(fields)?;
            }
        }
        "jpeg2000" => {
            crate::operation_contract::check("jpeg2000", &Value::Object(fields.clone()), false)?;
            let action = fields
                .get("action")
                .and_then(Value::as_str)
                .unwrap_or("status");
            crate::jpeg2000::validate_request(action, fields)?;
        }
        "whep_studio" => {
            let action = match fields.get("action") {
                None | Some(Value::Null) => "status".to_string(),
                Some(v) => v
                    .as_str()
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .ok_or("The WHEP studio action must be text")?
                    .to_ascii_lowercase(),
            };
            let allowed: &[&str] = match action.as_str() {
                "start" => &["action", "name", "http_port", "bind", "token", "yolo"],
                "connect" => &["action", "name", "url", "token", "yolo"],
                "stop" | "status" | "sessions" | "disconnect" => &["action", "name"],
                _ => {
                    return Err(format!(
                        "The WHEP studio operation has no {action} action: start, stop, status, sessions, connect or disconnect."
                    ))
                }
            };
            reject_unknown_fields(&Value::Object(fields.clone()), "whep_studio", allowed)?;
            if let Some(name) = fields.get("name") {
                name.as_str()
                    .map(str::trim)
                    .filter(|v| !v.is_empty())
                    .ok_or("Invalid name: the WHEP endpoint name must be non-empty text")?;
            }
            if let Some(url) = fields.get("url") {
                let text = url
                    .as_str()
                    .map(str::trim)
                    .filter(|v| !v.is_empty())
                    .ok_or("Invalid url: the WHEP viewer URL must be non-empty text")?;
                crate::screen_capture::studio::whep::parse_whep_url(text)
                    .map_err(|e| format!("Invalid url: {e}"))?;
            } else if action == "connect" {
                return Err("Invalid url: connect requires a WHEP viewer URL".into());
            }
            if let Some(port) = fields.get("http_port") {
                let port = port
                    .as_u64()
                    .ok_or("Invalid http_port: the WHEP signaling port must be a whole number")?;
                if port > u16::from(u16::MAX) as u64 {
                    return Err(
                        "Invalid http_port: the WHEP signaling port must fit 16 bits".into(),
                    );
                }
            }
            if let Some(bind) = fields.get("bind") {
                bind.as_str()
                    .map(str::trim)
                    .filter(|v| !v.is_empty())
                    .ok_or("Invalid bind: the WHEP signaling address must be non-empty text")?;
            }
            if let Some(token) = fields.get("token") {
                if !token.is_null() && token.as_str().is_none() {
                    return Err("Invalid token: the WHEP bearer token must be text".into());
                }
            }
            if let Some(yolo) = fields.get("yolo") {
                if !yolo.is_null() && yolo.as_bool().is_none() {
                    return Err("Invalid yolo: the WHEP resource mode must be true or false".into());
                }
            }
        }
        "sdi_input" => {
            let action = match fields.get("action") {
                None | Some(Value::Null) => "status".to_string(),
                Some(v) => v
                    .as_str()
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .ok_or("The SDI input action must be text")?
                    .to_ascii_lowercase(),
            };
            let allowed: &[&str] = match action.as_str() {
                "probe" | "status" => &["action", "device"],
                "configure" => &[
                    "action",
                    "device",
                    "key_device",
                    "input_format",
                    "key_fill_mode",
                    "audio_channels",
                    "timecode_source",
                    "timecode_drop_frame",
                    "fixture_path",
                    "key_fixture_path",
                    "workers",
                    "yolo",
                    "key_fill_max_skew_ms",
                    "key_fill_sync_policy",
                ],
                "capture_frame" => &[
                    "action",
                    "device",
                    "key_device",
                    "input_format",
                    "key_fill_mode",
                    "audio_channels",
                    "timecode_source",
                    "timecode_drop_frame",
                    "start_timecode",
                    "fixture_path",
                    "key_fixture_path",
                    "backdrop_color",
                    "output",
                    "audio_output",
                    "workers",
                    "yolo",
                    "key_fill_max_skew_ms",
                    "key_fill_sync_policy",
                ],
                "record" => &[
                    "action",
                    "device",
                    "key_device",
                    "input_format",
                    "key_fill_mode",
                    "audio_channels",
                    "timecode_source",
                    "timecode_drop_frame",
                    "start_timecode",
                    "fixture_path",
                    "key_fixture_path",
                    "loop_fixture",
                    "backdrop_color",
                    "output",
                    "audio_output",
                    "frames",
                    "bitrate_kbps",
                    "workers",
                    "yolo",
                    "key_fill_max_skew_ms",
                    "key_fill_sync_policy",
                ],
                "create_fixture" => &[
                    "action",
                    "output",
                    "key_output",
                    "width",
                    "height",
                    "fps_num",
                    "fps_den",
                    "frames",
                    "pixel_format",
                    "include_key",
                    "embedded_audio_channels",
                    "start_timecode",
                    "key_pts_offset_ms",
                    "key_pts_drift_ms_per_frame",
                ],
                "register_scene" => &[
                    "action",
                    "scene",
                    "layer",
                    "source_id",
                    "device",
                    "key_device",
                    "input_format",
                    "key_fill_mode",
                    "audio_channels",
                    "timecode_source",
                    "timecode_drop_frame",
                    "fixture_path",
                    "key_fixture_path",
                    "workers",
                    "yolo",
                    "key_fill_max_skew_ms",
                    "key_fill_sync_policy",
                ],
                _ => {
                    return Err(format!(
                        "The SDI input operation has no {action} action: probe, status, configure, capture_frame, record, create_fixture or register_scene."
                    ))
                }
            };
            reject_unknown_fields(&Value::Object(fields.clone()), "sdi_input", allowed)?;
            if let Some(v) = fields.get("input_format").and_then(Value::as_str) {
                disc_library::sdi_config::SdiInputFormat::parse(v)?;
            }
            if let Some(v) = fields.get("key_fill_mode").and_then(Value::as_str) {
                disc_library::sdi_config::SdiKeyFillMode::parse(v)?;
            }
            if let Some(v) = fields.get("key_fill_sync_policy").and_then(Value::as_str) {
                disc_library::sdi_config::SdiKeyFillSyncPolicy::parse(v)?;
            }
            if let Some(v) = fields.get("audio_channels").and_then(Value::as_str) {
                disc_library::sdi_config::SdiAudioChannelSelection::parse(v)?;
            }
            if let Some(v) = fields.get("timecode_source").and_then(Value::as_str) {
                disc_library::sdi_config::SdiTimecodeSource::parse(v)?;
            }
            if let Some(v) = fields.get("timecode_drop_frame").and_then(Value::as_str) {
                disc_library::sdi_config::SdiDropFrameMode::parse(v)?;
            }
            if let Some(v) = fields.get("pixel_format").and_then(Value::as_str) {
                crate::screen_capture::studio::sdi::SdiPixelFormat::parse(v)?;
            }
            if let Some(v) = fields.get("start_timecode").and_then(Value::as_str) {
                if !v.trim().is_empty() {
                    crate::screen_capture::studio::sdi::Timecode::parse(v)?;
                }
            }
            if let Some(v) = fields.get("backdrop_color").and_then(Value::as_str) {
                if !v.trim().is_empty() {
                    crate::screen_capture::studio::sdi::parse_backdrop_bgra(Some(v))?;
                }
            }
            for dim_key in ["width", "height"] {
                if let Some(v) = fields.get(dim_key) {
                    let n = v
                        .as_u64()
                        .ok_or_else(|| format!("SDI {dim_key} must be an even integer >= 2"))?;
                    if n < 2 || n % 2 != 0 {
                        return Err(format!(
                            "SDI {dim_key} must be an even integer >= 2, got {n}"
                        ));
                    }
                }
            }
            for pos_key in ["fps_num", "fps_den", "frames", "bitrate_kbps"] {
                if let Some(v) = fields.get(pos_key) {
                    let n = v
                        .as_u64()
                        .ok_or_else(|| format!("SDI {pos_key} must be a positive integer"))?;
                    if n == 0 {
                        return Err(format!("SDI {pos_key} must be at least 1"));
                    }
                }
            }
            if let Some(v) = fields.get("embedded_audio_channels") {
                let n = v
                    .as_u64()
                    .ok_or("SDI embedded_audio_channels must be an integer between 1 and 16")?;
                if !(1..=16).contains(&n) {
                    return Err(format!(
                        "SDI embedded_audio_channels must be between 1 and 16, got {n}"
                    ));
                }
            }
        }
        "audio_loudness" => {
            const ALLOWED: &[&str] = &[
                "source",
                "output",
                "format",
                "track",
                "downmix",
                "target_lufs",
                "ceiling_db",
                "dialogue",
                "limit",
                "attack_ms",
                "release_ms",
                "lookahead_ms",
                "bitrate_kbps",
            ];
            for (key, value) in fields {
                if key == "action" {
                    return Err(format!("Unknown audio_loudness action {value}"));
                }
                if !ALLOWED.contains(&key.as_str()) {
                    return Err(format!("Unknown audio_loudness field {key:?}"));
                }
            }
        }
        "loudness_normalizer" => {
            let allowed = crate::loudness_normalizer::FIELDS;
            for (key, _value) in fields {
                if key == "action" {
                    return Err("Unknown loudness_normalizer action".into());
                }
                if !allowed.contains(&key.as_str()) {
                    return Err(format!("Unknown loudness_normalizer field {key:?}"));
                }
            }
        }
        "audio_reverb" => {
            let allowed = crate::audio_reverb::FIELDS;
            for (key, _value) in fields {
                if key == "action" {
                    return Err("Unknown audio_reverb action".into());
                }
                if !allowed.contains(&key.as_str()) {
                    return Err(format!("Unknown audio_reverb field {key:?}"));
                }
            }
        }
        "surround_upmix" => {
            let allowed = crate::surround_upmix::FIELDS;
            for (key, _value) in fields {
                if key == "action" {
                    return Err("Unknown surround_upmix action".into());
                }
                if !allowed.contains(&key.as_str()) {
                    return Err(format!("Unknown surround_upmix field {key:?}"));
                }
            }
        }
        "subtitle_alignment" => {
            let allowed = crate::subtitle_alignment::FIELDS;
            for (key, _value) in fields {
                if !allowed.contains(&key.as_str()) {
                    return Err(format!("Unknown subtitle_alignment field {key:?}"));
                }
            }
        }
        "flanger_effect" => {
            let allowed = crate::flanger_effect::FIELDS;
            for (key, _value) in fields {
                if key == "action" {
                    return Err("Unknown flanger_effect action".into());
                }
                if !allowed.contains(&key.as_str()) {
                    return Err(format!("Unknown flanger_effect field {key:?}"));
                }
            }
        }
        "live_voice_chain" => {
            const MEDIA: &[&str] = &[
                "source",
                "output",
                "format",
                "track",
                "downmix",
                "bitrate_kbps",
            ];
            for (key, value) in fields {
                if key == "action" {
                    return Err(format!("Unknown live_voice_chain action {value}"));
                }
                if !MEDIA.contains(&key.as_str())
                    && !disc_library::live_voice_chain::FIELD_NAMES.contains(&key.as_str())
                {
                    return Err(format!("Unknown live_voice_chain field {key:?}"));
                }
            }
        }
        "audio_mastering" => {
            const ALLOWED: &[&str] = &[
                "source",
                "output",
                "format",
                "track",
                "downmix",
                "target_lufs",
                "ceiling_db",
                "limit",
                "arrangement",
                "low_frequency",
                "cleanup",
                "bitrate_kbps",
                "rumble_cutoff_hz",
                "hum_frequency_hz",
                "presence_frequency_hz",
                "presence_gain_db",
                "click_threshold",
                "gate_threshold",
                "gate_ratio",
                "gate_attack_ms",
                "gate_release_ms",
            ];
            for (key, value) in fields {
                if key == "action" {
                    return Err(format!("Unknown audio_mastering action {value}"));
                }
                if !ALLOWED.contains(&key.as_str()) {
                    return Err(format!("Unknown audio_mastering field {key:?}"));
                }
            }
        }
        "audio_route" => {
            const ALLOWED: &[&str] = &[
                "sources",
                "buses",
                "output",
                "format",
                "track",
                "downmix",
                "stems_dir",
                "stem_format",
                "bitrate_kbps",
            ];
            const ALLOWED_SOURCE: &[&str] = &["source", "track", "bus", "gain_db", "pan", "mute"];
            const ALLOWED_BUS: &[&str] = &["name", "channels", "destination", "gain_db", "mute"];
            for (key, value) in fields {
                if key == "action" {
                    return Err(format!("Unknown audio_route action {value}"));
                }
                if !ALLOWED.contains(&key.as_str()) {
                    return Err(format!("Unknown audio_route field {key:?}"));
                }
            }
            if let Some(sources) = fields.get("sources") {
                let items = sources
                    .as_array()
                    .ok_or("audio_route sources must be an array")?;
                for (index, item) in items.iter().enumerate() {
                    let obj = item
                        .as_object()
                        .ok_or_else(|| format!("sources[{index}] must be a JSON object"))?;
                    for key in obj.keys() {
                        if !ALLOWED_SOURCE.contains(&key.as_str()) {
                            return Err(format!(
                                "Unknown audio_route sources[{index}] field {key:?}"
                            ));
                        }
                    }
                }
            }
            if let Some(buses) = fields.get("buses") {
                let items = buses
                    .as_array()
                    .ok_or("audio_route buses must be an array")?;
                for (index, item) in items.iter().enumerate() {
                    let obj = item
                        .as_object()
                        .ok_or_else(|| format!("buses[{index}] must be a JSON object"))?;
                    for key in obj.keys() {
                        if !ALLOWED_BUS.contains(&key.as_str()) {
                            return Err(format!(
                                "Unknown audio_route buses[{index}] field {key:?}"
                            ));
                        }
                    }
                }
            }
        }
        "universal_auto_capture" => {
            let action = match fields.get("action") {
                None => "plan",
                Some(v) => v
                    .as_str()
                    .ok_or("The universal auto capture action must be text")?,
            };
            // The allowlist is the module's own per-action field set: a field
            // the operation reads but this list refuses would be unreachable
            // from the command line, and one listed here but not read would
            // pass the gate and then be refused deeper in.
            let allowed = crate::universal_auto_capture::allowed_fields(action)?;
            for key in fields.keys() {
                if !allowed.contains(&key.as_str()) {
                    return Err(format!("Unknown universal_auto_capture field {key:?}"));
                }
            }
        }
        "speech_boost" => {
            const ALLOWED: &[&str] = &[
                "source",
                "output",
                "format",
                "track",
                "bitrate_kbps",
                "enabled",
                "name",
                "language",
                "boost_db",
                "band_center_hz",
                "band_width_hz",
                "reduction_db",
                "band_low_hz",
                "band_high_hz",
                "gate_floor_db",
                "gate_ceiling_db",
                "analysis_ms",
                "modulation_window_ms",
                "modulation_floor",
                "modulation_ceiling",
                "attack_ms",
                "release_ms",
                "rumble_cutoff_hz",
                "hum_frequency_hz",
                "hum_harmonics",
                "hum_resonance",
                "presence_frequency_hz",
                "presence_gain_db",
                "trim_db",
                "limit",
                "ceiling_db",
                "limiter_attack_ms",
                "limiter_release_ms",
                "limiter_lookahead_ms",
            ];
            for (key, value) in fields {
                if key == "action" {
                    return Err(format!("Unknown speech_boost action {value}"));
                }
                if !ALLOWED.contains(&key.as_str()) {
                    return Err(format!("Unknown speech_boost field {key:?}"));
                }
            }
        }
        "spoken_language" => {
            const ALLOWED: &[&str] = &[
                "source",
                "sources",
                "track",
                "report",
                "minimum_confidence",
                "analysis_seconds",
                "window_seconds",
                "window_hop_seconds",
                "min_speech_seconds",
                "min_speech_share",
                "workers",
                "resource_mode",
                "preferred_languages",
                "mismatch_policy",
            ];
            for (key, value) in fields {
                if key == "action" {
                    return Err(format!("Unknown spoken_language action {value}"));
                }
                if !ALLOWED.contains(&key.as_str()) {
                    return Err(format!("Unknown spoken_language field {key:?}"));
                }
            }
        }
        "audio_ducking" => {
            const ALLOWED: &[&str] = &[
                "action",
                "sources",
                "output",
                "tracks_dir",
                "monitor",
                "format",
                "bitrate_kbps",
                "threshold_db",
                "ratio",
                "amount_db",
                "attack_ms",
                "release_ms",
                "hold_ms",
                "max_output_tracks",
            ];
            const ALLOWED_SOURCE: &[&str] = &[
                "source",
                "role",
                "track",
                "monitor",
                "gain_db",
                "mute",
                "audio_track",
            ];
            let action = match fields.get("action") {
                None => "status",
                Some(v) => v.as_str().ok_or("The audio_ducking action must be text")?,
            };
            if !matches!(action, "duck" | "route" | "status") {
                return Err(format!(
                    "Unknown audio_ducking action {action:?}: expected duck, route or status"
                ));
            }
            for key in fields.keys() {
                if !ALLOWED.contains(&key.as_str()) {
                    return Err(format!("Unknown audio_ducking field {key:?}"));
                }
            }
            if let Some(sources) = fields.get("sources") {
                let items = sources
                    .as_array()
                    .ok_or("audio_ducking sources must be an array")?;
                for (index, item) in items.iter().enumerate() {
                    let obj = item.as_object().ok_or_else(|| {
                        format!("audio_ducking sources[{index}] must be a JSON object")
                    })?;
                    for key in obj.keys() {
                        if !ALLOWED_SOURCE.contains(&key.as_str()) {
                            return Err(format!(
                                "Unknown audio_ducking sources[{index}] field {key:?}"
                            ));
                        }
                    }
                }
            }
        }
        "web_page" => {
            const ALL_FIELDS: &[&str] = &[
                "action",
                "schema",
                "accepted_schemas",
                "required_capabilities",
                "source_descriptor",
                "url",
                "width",
                "height",
                "fps",
                "css",
                "refresh_ms",
                "transparent",
                "refreshes",
                "max_http_bytes",
                "fetch_timeout_ms",
                "max_input_bytes",
                "max_refreshes",
                "max_workers",
                "javascript",
                "max_js_ops",
                "js_timeout_ms",
                "js_time_advance_ms",
                "max_js_string_bytes",
                "max_js_iterable_items",
                "output",
            ];
            for key in fields.keys() {
                if !ALL_FIELDS.contains(&key.as_str()) {
                    return Err(format!("Unknown web_page field {key:?}"));
                }
            }
            let action = match fields.get("action") {
                None | Some(Value::Null) => "status",
                Some(v) => v
                    .as_str()
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .ok_or("The web page action must be text")?,
            };
            if !matches!(
                action,
                "status" | "negotiate" | "migrate" | "inspect" | "render"
            ) {
                return Err(format!("Unknown web_page action {action}"));
            }
        }
        "spectral_audio_editor" => {
            let action = match fields.get("action") {
                None => "analyze",
                Some(v) => v
                    .as_str()
                    .ok_or("The spectral audio editor action must be text")?,
            };
            let mut allowed: Vec<&str> = vec![
                "action",
                "source",
                "track",
                "fft_size",
                "hop_size",
                "fade_ms",
                "history_limit",
            ];
            match action {
                "analyze" => {
                    allowed.extend_from_slice(&["spectrogram_columns", "spectrogram_rows"])
                }
                "undo" | "redo" | "status" | "reset" | "preview" | "export" => {}
                "select" | "attenuate" | "remove" | "heal" => allowed
                    .extend_from_slice(&["start_ms", "end_ms", "low_hz", "high_hz", "channel"]),
                other => return Err(format!("Unknown spectral audio editor action {other}")),
            }
            if action == "attenuate" {
                allowed.push("gain_db");
            }
            if action == "preview" {
                allowed.push("hardware");
            }
            if action == "export" {
                allowed.extend_from_slice(&["output", "format", "bitrate_kbps"]);
            }
            for key in fields.keys() {
                if !allowed.contains(&key.as_str()) {
                    return Err(format!("Unknown spectral_audio_editor field {key:?}"));
                }
            }
        }
        "audio_fingerprint" => {
            let action = match fields.get("action") {
                None | Some(Value::Null) => "status",
                Some(v) => v
                    .as_str()
                    .ok_or("The audio fingerprint action must be text")?,
            };
            let allowed = crate::audio_fingerprint::allowed_fields_for_action(action)?;
            for key in fields.keys() {
                if !allowed.iter().any(|name| name == key) {
                    return Err(format!("Unknown audio_fingerprint field {key:?}"));
                }
            }
        }
        "radio_recorder" => {
            let action = match fields.get("action") {
                None => "status",
                Some(v) => v.as_str().ok_or("The radio_recorder action must be text")?,
            };
            if targets_radio_recorder_store(fields) {
                let allowed: &[&str] = match action {
                    "status" => &["action", "store_path", "now_epoch_secs"],
                    "scheduler_status" | "scheduler_stop" | "wishlist_list" | "schedule_list" => {
                        &["action", "store_path"]
                    }
                    "scheduler_start" => {
                        &["action", "store_path", "poll_interval_ms", "max_concurrent"]
                    }
                    "wishlist_add" => &[
                        "action",
                        "store_path",
                        "artist",
                        "title",
                        "genre",
                        "enabled",
                    ],
                    "wishlist_remove" | "schedule_remove" => &["action", "store_path", "id"],
                    "schedule_add" => &[
                        "action",
                        "store_path",
                        "station_name",
                        "station_id",
                        "stream_url",
                        "start_epoch_secs",
                        "duration_secs",
                        "repeat",
                        "output_dir",
                        "output_format",
                        "split_songs",
                        "wishlist_only",
                        "enabled",
                    ],
                    "schedule_due" => &["action", "store_path", "now_epoch_secs"],
                    "schedule_run_due" => {
                        &["action", "store_path", "now_epoch_secs", "max_concurrent"]
                    }
                    "record" => &[
                        "action",
                        "store_path",
                        "stream_url",
                        "station_name",
                        "station_id",
                        "output_dir",
                        "output_format",
                        "duration_secs",
                        "max_bytes",
                        "max_tracks",
                        "split_songs",
                        "wishlist_only",
                        "write_tags",
                        "bitrate_kbps",
                    ],
                    "record_multi" => &[
                        "action",
                        "store_path",
                        "stations",
                        "output_dir",
                        "output_format",
                        "duration_secs",
                        "split_songs",
                        "wishlist_only",
                        "write_tags",
                        "bitrate_kbps",
                        "max_concurrent",
                    ],
                    other => return Err(format!("Unknown radio_recorder action {other}")),
                };
                reject_unknown_fields(&Value::Object(fields.clone()), "radio_recorder", allowed)?;
            } else if !crate::radio_podcast::RADIO_ALL_ACTIONS.contains(&action) {
                return Err(format!("radio_recorder: unknown action {action:?}"));
            } else {
                const ALLOWED_PODCAST_RADIO: &[&str] = &[
                    "action",
                    "id",
                    "station_id",
                    "station_ids",
                    "name",
                    "url",
                    "genre",
                    "country",
                    "language",
                    "bitrate_kbps",
                    "codec",
                    "notes",
                    "query",
                    "artist",
                    "title",
                    "output_dir",
                    "output_format",
                    "duration_seconds",
                    "max_bytes",
                    "split_on_metadata",
                    "split_on_silence",
                    "write_tags",
                    "max_parallel_stations",
                    "start_utc",
                    "now_utc",
                    "recurrence",
                    "days_of_week",
                    "enabled",
                    "limit",
                    "resource_mode",
                ];
                reject_unknown_fields(
                    &Value::Object(fields.clone()),
                    "radio_recorder",
                    ALLOWED_PODCAST_RADIO,
                )?;
            }
        }
        "radio_song_history" => {
            let action = match fields.get("action") {
                None | Some(Value::Null) => "status",
                Some(v) => v
                    .as_str()
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .ok_or("The radio song history action must be text")?,
            };
            let allowed = crate::radio_song_history::allowed_fields_for_action(action)?;
            for key in fields.keys() {
                if !allowed.iter().any(|name| name == key) {
                    return Err(format!("Unknown radio_song_history field {key:?}"));
                }
            }
        }
        "per_app_audio" => {
            let action = match fields.get("action") {
                None | Some(Value::Null) => {
                    return Err(
                        "The per-app audio operation needs an action: list_sessions, start, stop or status."
                            .into(),
                    );
                }
                Some(v) => v
                    .as_str()
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .ok_or("The per-app audio action must be text")?
                    .to_ascii_lowercase(),
            };
            let allowed: &[&str] = match action.as_str() {
                "list_sessions" => &["action"],
                "stop" | "status" => &["action", "label"],
                "start" => &[
                    "action",
                    "pid",
                    "window",
                    "executable",
                    "match_priority",
                    "label",
                    "overwrite",
                    "bitrate_kbps",
                    "bit_depth",
                    "sample_rate",
                    "channels",
                    "channel_layout",
                    "channel_map",
                    "mode",
                    "audio_source",
                    "format",
                    "output",
                    "mute_speakers",
                    "duration_ms",
                ],
                other => {
                    return Err(format!(
                        "The per-app audio operation has no {other} action."
                    ))
                }
            };
            reject_unknown_fields(&Value::Object(fields.clone()), "per_app_audio", allowed)?;
        }
        "spherical_video" => {
            // The list below is the operation's own field set: a field the
            // operation reads but this list refuses would be unreachable from
            // the command line, and one listed here but not read would pass
            // the gate and then be refused deeper in. The source may arrive
            // under either name; the rename folds them together later.
            const ALLOWED: &[&str] = &[
                "action",
                "source",
                "source_path",
                "output",
                "source_projection",
                "projection",
                "stereo",
                "stereo_half_size",
                "swapped_eyes",
                "view_yaw",
                "view_pitch",
                "view_roll",
                "view_fov",
                "start_seconds",
                "duration_seconds",
                "width",
                "height",
                "fps",
                "bitrate_kbps",
                "workers",
                "horizon_strength",
                "horizon_smoothing",
                "horizon_max_roll",
                "keyframe_interpolation",
                "bezier_x1",
                "bezier_y1",
                "bezier_x2",
                "bezier_y2",
                "overlay_text",
                "overlay_color",
                "overlay_yaw",
                "overlay_pitch",
                "overlay_scale",
                "overlay_opacity",
                "overlay_image",
                "view_keyframes",
                "write_metadata",
            ];
            for key in fields.keys() {
                if !ALLOWED.contains(&key.as_str()) {
                    return Err(format!("Unknown spherical_video field {key:?}"));
                }
            }
        }
        "media_metadata" => {
            // The module's own field set: the path or root to read, the
            // field groups to read, and the worker count.
            let allowed: &[&str] = &["path", "root", "fields", "workers"];
            for key in fields.keys() {
                if !allowed.contains(&key.as_str()) {
                    return Err(format!("Unknown media_metadata field {key:?}"));
                }
            }
        }
        _ => {}
    }
    Ok(())
}

fn validate_ab_compare_option_fields(
    fields: &serde_json::Map<String, Value>,
    allow_null: bool,
) -> R<()> {
    for (field, choices) in [
        ("reference", &["first", "second"][..]),
        ("alignment", &["frame", "time"][..]),
    ] {
        if let Some(val) = fields.get(field) {
            if !(allow_null && val.is_null()) && !val.as_str().is_some_and(|s| choices.contains(&s))
            {
                return Err(format!("Invalid comparison {field}"));
            }
        }
    }
    if let Some(mode) = fields.get("mode") {
        if !(allow_null && mode.is_null()) {
            mode.as_str()
                .and_then(|text| {
                    [
                        "side_by_side",
                        "split_horizontal",
                        "split_vertical",
                        "difference",
                        "heatmap",
                    ]
                    .contains(&text)
                    .then_some(())
                })
                .ok_or("The ab_compare mode must be side_by_side, split_horizontal, split_vertical, difference or heatmap")?;
        }
    }
    if let Some(ratio) = fields.get("split_ratio") {
        if !(allow_null && ratio.is_null()) {
            let number = ratio
                .as_f64()
                .filter(|n| n.is_finite())
                .ok_or("The ab_compare split_ratio must be a finite number")?;
            if !(0.0..=1.0).contains(&number) {
                return Err("The ab_compare split_ratio must sit between 0 and 1".into());
            }
        }
    }
    if let Some(gain) = fields.get("difference_gain") {
        if !(allow_null && gain.is_null()) {
            let number = gain
                .as_f64()
                .filter(|n| n.is_finite())
                .ok_or("The ab_compare difference_gain must be a finite number")?;
            if number <= 0.0 {
                return Err("The ab_compare difference_gain must be larger than zero".into());
            }
        }
    }
    if let Some(metrics) = fields.get("metrics") {
        if !(allow_null && metrics.is_null()) {
            metrics
                .as_bool()
                .ok_or("The ab_compare metrics flag must be a switch")?;
        }
    }
    for (field, choices) in [
        (
            "video_codec",
            &[
                "auto",
                "h264",
                "h264_intra",
                "hevc",
                "prores",
                "prores_hq",
                "prores_lt",
                "prores_proxy",
            ][..],
        ),
        (
            "rate_control",
            &["vbr", "cbr", "crf", "cqp", "lossless", "abr"][..],
        ),
        ("multipass", &["single", "quarter_res", "full_res"][..]),
        (
            "preset",
            &[
                "ultrafast",
                "fast",
                "balanced",
                "quality",
                "max_quality",
                "low_latency",
            ][..],
        ),
        ("profile", &["baseline", "main", "high"][..]),
    ] {
        if let Some(val) = fields.get(field) {
            if !(allow_null && val.is_null()) {
                let text = val
                    .as_str()
                    .map(|s| s.trim().to_ascii_lowercase())
                    .ok_or_else(|| format!("The ab_compare {field} must be text"))?;
                if !choices.contains(&text.as_str()) {
                    return Err(format!(
                        "Unknown ab_compare {field} {text:?}; expected one of {}",
                        choices.join(", ")
                    ));
                }
            }
        }
    }
    let mut target_kbps: Option<u64> = None;
    if let Some(val) = fields.get("video_bitrate_kbps") {
        if !(allow_null && val.is_null()) {
            let n = val
                .as_u64()
                .filter(|&v| v > 0 && v <= u64::from(u32::MAX))
                .ok_or("The ab_compare video_bitrate_kbps must be a positive integer")?;
            target_kbps = Some(n);
        }
    }
    if let Some(val) = fields.get("max_bitrate_kbps") {
        if !(allow_null && val.is_null()) {
            let n = val
                .as_u64()
                .filter(|&v| v <= u64::from(u32::MAX))
                .ok_or("The ab_compare max_bitrate_kbps must be a non-negative integer")?;
            if n > 0 {
                let effective_target = target_kbps.unwrap_or(6000);
                if n < effective_target {
                    return Err(format!(
                        "The ab_compare max_bitrate_kbps ({n}) must be at least video_bitrate_kbps ({effective_target})"
                    ));
                }
            }
        }
    }
    if let Some(val) = fields.get("qp_crf") {
        if !(allow_null && val.is_null()) {
            val.as_u64()
                .filter(|&v| v <= 51)
                .ok_or("The ab_compare qp_crf must be an integer between 0 and 51")?;
        }
    }
    if let Some(val) = fields.get("cfr") {
        if !(allow_null && val.is_null()) {
            val.as_bool()
                .ok_or("The ab_compare cfr flag must be a switch")?;
        }
    }
    if let Some(val) = fields.get("output_fps") {
        if !(allow_null && val.is_null()) {
            crate::comparison::parse_output_fps(val)?;
        }
    }
    if let Some(val) = fields.get("keyframe_interval") {
        if !(allow_null && val.is_null()) {
            val.as_u64()
                .filter(|&v| v <= u64::from(u32::MAX))
                .ok_or("The ab_compare keyframe_interval must be a non-negative integer")?;
        }
    }
    Ok(())
}

const AB_COMPARE_SAVED_FIELDS: &[&str] = &[
    "reference",
    "alignment",
    "mode",
    "split_ratio",
    "difference_gain",
    "metrics",
    "video_codec",
    "rate_control",
    "multipass",
    "video_bitrate_kbps",
    "max_bitrate_kbps",
    "qp_crf",
    "cfr",
    "output_fps",
    "keyframe_interval",
    "preset",
    "profile",
];

fn validate_ab_compare_defaults(values: &serde_json::Map<String, Value>) -> R<()> {
    reject_unknown_fields(
        &Value::Object(values.clone()),
        "ab_compare",
        AB_COMPARE_SAVED_FIELDS,
    )?;
    validate_ab_compare_option_fields(values, false)
}

static LAST_MEMORY_BUDGET_SYNC: std::sync::Mutex<Option<String>> = std::sync::Mutex::new(None);

struct ParsedMemoryBudgetSettings {
    entries_sig: String,
    signature: String,
    mode: Option<crate::memory_budget::ResourceMode>,
    ceiling: Option<crate::memory_budget::Ceiling>,
    reserve: Option<u64>,
}

impl ParsedMemoryBudgetSettings {
    fn to_config(&self) -> crate::memory_budget::BudgetConfig {
        let mut config = crate::memory_budget::BudgetConfig::default();
        if let Some(mode) = self.mode {
            config.mode = mode;
        }
        if let Some(ceiling) = self.ceiling {
            config.ceiling = ceiling;
        }
        if let Some(reserve) = self.reserve {
            config.reserve = Some(reserve);
        }
        config
    }
}

fn read_memory_budget_settings() -> R<ParsedMemoryBudgetSettings> {
    use crate::settings_registry::{parse_text_value, Origin};
    let settings = runtime_settings()?;
    let mut entries_sig = String::new();
    let mut mode = None;
    let mut ceiling = None;
    let mut reserve = None;
    for key in [
        "memory_budget.mode",
        "memory_budget.ceiling_bytes",
        "memory_budget.reserve_bytes",
    ] {
        let descriptor = settings
            .descriptor(key)
            .ok_or_else(|| format!("Unknown setting {key}"))?;
        let value = if key == "memory_budget.mode" {
            if let Some((flag, raw)) = crate::overrides::get_cli_override("memory_budget_mode") {
                let value =
                    parse_text_value(descriptor.kind, &raw).map_err(|e| format!("{flag}: {e}"))?;
                descriptor
                    .rule
                    .check(descriptor.kind, &value)
                    .map_err(|e| format!("{flag}: {e}"))?;
                entries_sig.push_str(&format!("{key}={flag}={raw};"));
                Some(value)
            } else if let Some((variable, raw)) = crate::overrides::studio_environment(key)? {
                let value = parse_text_value(descriptor.kind, &raw)
                    .map_err(|e| format!("{variable}: {e}"))?;
                descriptor
                    .rule
                    .check(descriptor.kind, &value)
                    .map_err(|e| format!("{variable}: {e}"))?;
                entries_sig.push_str(&format!("{key}={variable}={raw};"));
                Some(value)
            } else {
                let (saved, origin) = settings.get_with_origin(key).map_err(|e| e.to_string())?;
                if origin == Origin::BuiltInDefault {
                    None
                } else {
                    entries_sig.push_str(&format!("{key}={};", saved.to_json()));
                    Some(saved)
                }
            }
        } else {
            match crate::overrides::studio_environment(key)? {
                Some((variable, raw)) => {
                    let value = parse_text_value(descriptor.kind, &raw)
                        .map_err(|e| format!("{variable}: {e}"))?;
                    descriptor
                        .rule
                        .check(descriptor.kind, &value)
                        .map_err(|e| format!("{variable}: {e}"))?;
                    entries_sig.push_str(&format!("{key}={variable}={raw};"));
                    Some(value)
                }
                None => {
                    let (saved, origin) =
                        settings.get_with_origin(key).map_err(|e| e.to_string())?;
                    if origin == Origin::BuiltInDefault {
                        None
                    } else {
                        entries_sig.push_str(&format!("{key}={};", saved.to_json()));
                        Some(saved)
                    }
                }
            }
        };
        let Some(value) = value else {
            continue;
        };
        match key {
            "memory_budget.mode" => {
                let name = value
                    .as_text()
                    .ok_or("memory_budget.mode must name a resource mode")?;
                mode = Some(
                    crate::memory_budget::ResourceMode::parse(name)
                        .ok_or_else(|| format!("Unknown memory budget mode {name}"))?,
                );
            }
            "memory_budget.ceiling_bytes" => {
                let bytes = value
                    .as_int()
                    .ok_or("memory_budget.ceiling_bytes must be a whole number of bytes")?;
                ceiling = Some(if bytes == 0 {
                    crate::memory_budget::Ceiling::Auto
                } else if bytes > 0 {
                    crate::memory_budget::Ceiling::Bytes(bytes as u64)
                } else {
                    return Err("memory_budget.ceiling_bytes cannot be negative".into());
                });
            }
            _ => {
                let bytes = value
                    .as_int()
                    .ok_or("memory_budget.reserve_bytes must be a whole number of bytes")?;
                reserve =
                    Some(u64::try_from(bytes).map_err(|_| {
                        "memory_budget.reserve_bytes cannot be negative".to_owned()
                    })?);
            }
        }
    }
    let signature = format!("{};{entries_sig}", crate::queue::home().display());
    Ok(ParsedMemoryBudgetSettings {
        entries_sig,
        signature,
        mode,
        ceiling,
        reserve,
    })
}

/// Sync runtime preview decode chunk size from environment or persisted settings.
fn sync_preview_decode_chunk_setting() {
    if let Ok(Some((_, raw))) =
        crate::overrides::studio_environment("preview_viewport.decode_chunk_bytes")
    {
        if let Ok(v) = raw.trim().parse::<i64>() {
            if let Ok(valid) = disc_library::preview_media_io::validate_decode_chunk_bytes(v) {
                disc_library::preview_media_io::set_preview_decode_chunk_bytes(valid);
                return;
            }
        }
    }
    if let Ok(settings) = runtime_settings() {
        if let Ok(v) = settings.get_int("preview_viewport.decode_chunk_bytes") {
            if let Ok(valid) = disc_library::preview_media_io::validate_decode_chunk_bytes(v) {
                disc_library::preview_media_io::set_preview_decode_chunk_bytes(valid);
                return;
            }
        }
    }
    disc_library::preview_media_io::set_preview_decode_chunk_bytes(
        disc_library::preview_media_io::DEFAULT_PREVIEW_DECODE_CHUNK_BYTES,
    );
}

/// Sync runtime `compute.parallel_encodes` from CLI, environment, studio.json
/// registry, or legacy settings file into [`crate::memory_budget`].
fn sync_parallel_encodes_setting() {
    let parse_positive = |raw: &str| -> Option<Option<usize>> {
        raw.trim()
            .parse::<usize>()
            .ok()
            .map(|n| (n > 0).then_some(n))
    };
    if let Some((_, raw)) = crate::overrides::get_cli_override("parallel_encodes") {
        if let Some(parsed) = parse_positive(&raw) {
            crate::memory_budget::set_shared_parallel_encodes(parsed);
            return;
        }
    }
    if let Ok(raw) = std::env::var("DISC_PARALLEL_ENCODES") {
        if !raw.trim().is_empty() {
            if let Some(parsed) = parse_positive(&raw) {
                crate::memory_budget::set_shared_parallel_encodes(parsed);
                return;
            }
        }
    }
    if let Ok(Some((_, raw))) = crate::overrides::studio_environment("compute.parallel_encodes") {
        if let Some(parsed) = parse_positive(&raw) {
            crate::memory_budget::set_shared_parallel_encodes(parsed);
            return;
        }
    }
    if let Ok(settings) = runtime_settings() {
        if let Ok((val, origin)) = settings.get_with_origin("compute.parallel_encodes") {
            if origin != crate::settings_registry::Origin::BuiltInDefault {
                if let Some(n) = val.as_int() {
                    let parsed = (n > 0).then_some(n as usize);
                    crate::memory_budget::set_shared_parallel_encodes(parsed);
                    return;
                }
            }
        }
    }
    if let Some(n) = crate::overrides::load_extra_settings().parallel_encodes {
        crate::memory_budget::set_shared_parallel_encodes((n > 0).then_some(n as usize));
        return;
    }
    crate::memory_budget::set_shared_parallel_encodes(None);
}

/// Sync runtime `compute.io_chunk_bytes` from CLI, environment, or studio.json
/// registry into [`crate::memory_budget`].
fn sync_io_chunk_bytes_setting() {
    let parse_positive = |raw: &str| -> Option<Option<usize>> {
        raw.trim()
            .parse::<usize>()
            .ok()
            .map(|n| (n > 0).then_some(n))
    };
    if let Some((_, raw)) = crate::overrides::get_cli_override("io_chunk_bytes") {
        if let Some(parsed) = parse_positive(&raw) {
            crate::memory_budget::set_shared_io_chunk_bytes(parsed);
            return;
        }
    }
    if let Ok(raw) = std::env::var("DISC_IO_CHUNK_BYTES") {
        if !raw.trim().is_empty() {
            if let Some(parsed) = parse_positive(&raw) {
                crate::memory_budget::set_shared_io_chunk_bytes(parsed);
                return;
            }
        }
    }
    if let Ok(Some((_, raw))) = crate::overrides::studio_environment("compute.io_chunk_bytes") {
        if let Some(parsed) = parse_positive(&raw) {
            crate::memory_budget::set_shared_io_chunk_bytes(parsed);
            return;
        }
    }
    if let Ok(settings) = runtime_settings() {
        if let Ok((val, origin)) = settings.get_with_origin("compute.io_chunk_bytes") {
            if origin != crate::settings_registry::Origin::BuiltInDefault {
                if let Some(n) = val.as_int() {
                    let parsed = (n > 0).then_some(n as usize);
                    crate::memory_budget::set_shared_io_chunk_bytes(parsed);
                    return;
                }
            }
        }
    }
    crate::memory_budget::set_shared_io_chunk_bytes(None);
}

/// Applies the saved and environment memory budget preferences to the
/// running budget when they changed since the last apply. Unchanged
/// preferences are not re-applied, so a mode configured through the served
/// operation stays in force until the saved settings themselves change.
pub(crate) fn sync_memory_budget_settings() -> R<()> {
    sync_preview_decode_chunk_setting();
    sync_parallel_encodes_setting();
    sync_io_chunk_bytes_setting();
    let parsed = read_memory_budget_settings()?;
    let mut last = LAST_MEMORY_BUDGET_SYNC
        .lock()
        .map_err(|_| "The memory budget settings lock is poisoned".to_owned())?;
    if last.as_deref() == Some(parsed.signature.as_str()) {
        return Ok(());
    }
    let first_call = last.is_none();
    *last = Some(parsed.signature.clone());
    if first_call && parsed.entries_sig.is_empty() {
        return Ok(());
    }
    crate::memory_budget::apply_shared_config(parsed.to_config());
    Ok(())
}

/// Apply saved, environment, and CLI `hardware_decode.*` preferences to the
/// active runtime [`crate::media_pipeline::hardware_decode::HardwareDecodeConfig`].
pub(crate) fn sync_hardware_decode_settings() -> R<()> {
    use crate::media_pipeline::hardware_decode::{
        set_hardware_decode_config, HardwareDecodeConfig,
    };
    use crate::settings_registry::parse_text_value;
    let settings = runtime_settings()?;
    let mut cfg = HardwareDecodeConfig::default();
    let specs: [(&str, &str); 4] = [
        ("hardware_decode.enabled", "hardware_decode_enabled"),
        ("hardware_decode.av1_enabled", "hardware_decode_av1_enabled"),
        (
            "hardware_decode.av1_verify_window_frames",
            "hardware_decode_av1_verify_window_frames",
        ),
        (
            "hardware_decode.av1_verify_max_plane_mae",
            "hardware_decode_av1_verify_max_plane_mae",
        ),
    ];
    for (key, cli_key) in specs {
        let descriptor = settings
            .descriptor(key)
            .ok_or_else(|| format!("Unknown setting {key}"))?;
        let value = if let Some((flag, raw)) = crate::overrides::get_cli_override(cli_key) {
            let v = parse_text_value(descriptor.kind, &raw).map_err(|e| format!("{flag}: {e}"))?;
            descriptor
                .rule
                .check(descriptor.kind, &v)
                .map_err(|e| format!("{flag}: {e}"))?;
            v
        } else if let Some((var, raw)) = crate::overrides::studio_environment(key)? {
            let v = parse_text_value(descriptor.kind, &raw).map_err(|e| format!("{var}: {e}"))?;
            descriptor
                .rule
                .check(descriptor.kind, &v)
                .map_err(|e| format!("{var}: {e}"))?;
            v
        } else {
            settings.get_with_origin(key).map_err(|e| e.to_string())?.0
        };
        match key {
            "hardware_decode.enabled" => {
                if let Some(b) = value.as_bool() {
                    cfg.enabled = b;
                }
            }
            "hardware_decode.av1_enabled" => {
                if let Some(b) = value.as_bool() {
                    cfg.av1_enabled = b;
                }
            }
            "hardware_decode.av1_verify_window_frames" => {
                if let Some(n) = value.as_int() {
                    cfg.av1_verify_window_frames = n.max(0) as u64;
                }
            }
            "hardware_decode.av1_verify_max_plane_mae" => {
                if let Some(f) = value.as_float() {
                    cfg.av1_verify_max_plane_mae = f.max(0.0);
                }
            }
            _ => {}
        }
    }
    set_hardware_decode_config(cfg);
    Ok(())
}

/// Resolves the effective memory budget policy for a single consumer (such as
/// a `BatchQueue` instance) without mutating the process-wide shared budget.
///
/// Honors `DISC_LIBRARY_MEMORY_BUDGET_*` environment variables and saved
/// `studio.json` overrides, while keeping any live in-process overrides
/// configured through `memory_budget` RPC/operations when the saved settings
/// have not changed since the last sync.
pub(crate) fn effective_memory_budget_policy() -> R<crate::memory_budget::BudgetPolicy> {
    let parsed = read_memory_budget_settings()?;
    let use_shared = {
        let last = LAST_MEMORY_BUDGET_SYNC
            .lock()
            .map_err(|_| "The memory budget settings lock is poisoned".to_owned())?;
        match last.as_deref() {
            Some(previous) => previous == parsed.signature.as_str(),
            None => parsed.entries_sig.is_empty(),
        }
    };
    if use_shared {
        Ok(crate::memory_budget::shared_config().to_policy(crate::memory_budget::measure_cached()))
    } else {
        Ok(parsed
            .to_config()
            .to_policy(crate::memory_budget::measure_cached()))
    }
}

/// Persist memory budget changes to `studio.json` and update the sync marker
/// so `studio.json`, `settings_get`/`settings.get`, `--memory-budget-status`,
/// and the in-process shared ledger stay unified with zero split-brain.
fn persist_memory_budget_changes(
    mode: Option<crate::memory_budget::ResourceMode>,
    ceiling: Option<crate::memory_budget::Ceiling>,
    reserve: Option<u64>,
) -> R<()> {
    use crate::settings_registry::SettingValue;
    if mode.is_some() {
        crate::overrides::remove_cli_override("memory_budget_mode");
    }
    let mut settings = runtime_settings()?;
    if let Some(m) = mode {
        settings
            .set_user("memory_budget.mode", SettingValue::Text(m.key().to_owned()))
            .map_err(|e| e.to_string())?;
    }
    if let Some(c) = ceiling {
        match c {
            crate::memory_budget::Ceiling::Auto => {
                settings
                    .set_user("memory_budget.ceiling_bytes", SettingValue::Int(0))
                    .map_err(|e| e.to_string())?;
            }
            crate::memory_budget::Ceiling::Bytes(bytes) => {
                if let Ok(signed) = i64::try_from(bytes) {
                    settings
                        .set_user(
                            "memory_budget.ceiling_bytes",
                            SettingValue::Int(i128::from(signed)),
                        )
                        .map_err(|e| e.to_string())?;
                }
            }
            crate::memory_budget::Ceiling::Uncapped => {}
        }
    }
    if let Some(r) = reserve {
        if let Ok(signed) = i64::try_from(r) {
            settings
                .set_user(
                    "memory_budget.reserve_bytes",
                    SettingValue::Int(i128::from(signed)),
                )
                .map_err(|e| e.to_string())?;
        }
    }
    save_runtime_settings(&settings)?;
    if let Ok(parsed) = read_memory_budget_settings() {
        if let Ok(mut last) = LAST_MEMORY_BUDGET_SYNC.lock() {
            *last = Some(parsed.signature);
        }
    }
    Ok(())
}

fn budget_module_name<'a>(input: &'a Value, action: &str) -> R<&'a str> {
    input
        .get("name")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|value| !value.is_empty())
        .ok_or_else(|| {
            let label = if action == "unload" {
                "release"
            } else {
                action
            };
            format!("The {label} names no module")
        })
}

/// The memory budget operation: report the budget in force, configure the
/// mode, the ceiling and the reservation, or drive the residency the running
/// program keeps.
fn memory_budget_operation(input: &Value) -> R<Value> {
    sync_memory_budget_settings()?;
    let action = input
        .get("action")
        .and_then(Value::as_str)
        .unwrap_or("status");
    match action {
        "status" => Ok(memory_budget_json(&crate::memory_budget::shared_status())),
        "configure" => {
            let config = budget_config(input)?;
            let source = match config.ceiling_source() {
                crate::memory_budget::CeilingSource::Auto => "auto",
                crate::memory_budget::CeilingSource::Configured => "configured",
            };
            let report = crate::memory_budget::apply_shared_config(config);
            persist_memory_budget_changes(
                Some(config.mode),
                input.get("ceiling_bytes").map(|_| config.ceiling),
                input.get("reserve_bytes").and_then(|_| config.reserve),
            )?;
            Ok(json!({
                "mode": report.mode.label(),
                "ceiling_source": source,
                "evicted": report.evicted,
                "resident_system": report.resident_system,
                "resident_accelerator": report.resident_accelerator,
                "ceiling_system": report.ceiling_system,
                "ceiling_accelerator": report.ceiling_accelerator,
                "status": memory_budget_json(&crate::memory_budget::shared_status()),
            }))
        }
        "policy" => {
            let mode = budget_mode(input)?;
            Ok(memory_budget_policy_json(
                &crate::memory_budget::policy_for(mode),
            ))
        }
        "reserve" => {
            let reserve = match input.get("reserve_bytes") {
                None => return Err("The reservation names no byte count".into()),
                Some(value) => parse_budget_reserve_bytes(value)?,
            };
            let report = crate::memory_budget::set_shared_reserve(reserve);
            persist_memory_budget_changes(None, None, Some(reserve))?;
            Ok(json!({
                "mode": report.mode.label(),
                "evicted": report.evicted,
                "resident_system": report.resident_system,
                "resident_accelerator": report.resident_accelerator,
                "ceiling_system": report.ceiling_system,
                "ceiling_accelerator": report.ceiling_accelerator,
                "status": memory_budget_json(&crate::memory_budget::shared_status()),
            }))
        }
        "ceiling" => {
            if input.get("ceiling_bytes").is_none() {
                return Err("The ceiling names no byte count".into());
            }
            let ceiling = budget_ceiling(input)?;
            let report = crate::memory_budget::set_shared_ceiling(ceiling);
            persist_memory_budget_changes(None, Some(ceiling), None)?;
            Ok(json!({
                "mode": report.mode.label(),
                "evicted": report.evicted,
                "resident_system": report.resident_system,
                "resident_accelerator": report.resident_accelerator,
                "ceiling_system": report.ceiling_system,
                "ceiling_accelerator": report.ceiling_accelerator,
                "status": memory_budget_json(&crate::memory_budget::shared_status()),
            }))
        }
        "load" => {
            let name = budget_module_name(input, action)?;
            let system_bytes = match input.get("system_bytes") {
                None | Some(Value::Null) => 0,
                Some(value) => value
                    .as_u64()
                    .ok_or("The module system_bytes must be a whole number of bytes")?,
            };
            let accelerator_bytes = match input.get("accelerator_bytes") {
                None | Some(Value::Null) => 0,
                Some(value) => value
                    .as_u64()
                    .ok_or("The module accelerator_bytes must be a whole number of bytes")?,
            };
            match crate::memory_budget::load_shared(name, system_bytes, accelerator_bytes) {
                Ok(report) => Ok(json!({
                    "name": report.name,
                    "resident_system": report.resident_system,
                    "resident_accelerator": report.resident_accelerator,
                    "headroom_system": report.headroom_system,
                    "headroom_accelerator": report.headroom_accelerator,
                    "evicted": report.evicted,
                    "status": memory_budget_json(&crate::memory_budget::shared_status()),
                })),
                Err(failure) => Err(json!({
                    "error": "the module does not fit the budget",
                    "name": failure.name,
                    "system_bytes": failure.system_bytes,
                    "accelerator_bytes": failure.accelerator_bytes,
                    "binding": format!("{:?}", failure.binding).to_lowercase(),
                    "ceiling": failure.ceiling,
                    "resident": failure.resident,
                    "evicted": failure.evicted,
                })
                .to_string()),
            }
        }
        "unload" => {
            let name = budget_module_name(input, action)?;
            let released = crate::memory_budget::unload_shared(name);
            Ok(json!({
                "name": name,
                "released": released,
                "status": memory_budget_json(&crate::memory_budget::shared_status()),
            }))
        }
        "touch" => {
            let name = budget_module_name(input, action)?;
            let resident = crate::memory_budget::touch_shared(name);
            Ok(json!({
                "name": name,
                "resident": resident,
                "status": memory_budget_json(&crate::memory_budget::shared_status()),
            }))
        }
        other => Err(format!("Unknown memory budget action {other}")),
    }
}

/// The telemetry of one effective budget policy.
pub fn memory_budget_policy_json(policy: &crate::memory_budget::BudgetPolicy) -> Value {
    let capacity = policy.effective_capacity();
    let runtime = policy.runtime_limits();
    json!({
        "mode": policy.mode.label(),
        "ceiling": policy.ceiling.label(),
        "ceiling_bytes": policy.ceiling.bytes(),
        "mode_clamped": !policy.mode.is_yolo()
            && policy.capacity.system_total != 0
            && match policy.ceiling {
                crate::memory_budget::Ceiling::Bytes(bytes) => bytes > policy.system_ceiling(),
                crate::memory_budget::Ceiling::Uncapped => true,
                crate::memory_budget::Ceiling::Auto => false,
            },
        "ceiling_source": match policy.ceiling_source() {
            crate::memory_budget::CeilingSource::Auto => "auto",
            crate::memory_budget::CeilingSource::Configured => "configured",
        },
        "bounded": policy.bounded(),
        "reserve_bytes": policy.reserve,
        "effective_reserve_bytes": policy.effective_reserve(),
        "system_ceiling": policy.system_ceiling(),
        "accelerator_ceiling": policy.accelerator_ceiling(),
        "combined_ceiling": policy.combined_ceiling(),
        "runtime": runtime_limits_json(&runtime),
        "measured": {
            "system_total": policy.capacity.system_total,
            "system_available": policy.capacity.system_available,
            "accelerator_total": policy.capacity.accelerator_total,
            "accelerator_available": policy.capacity.accelerator_available,
            "unified": policy.capacity.unified,
        },
        "effective": {
            "system_total": capacity.system_total,
            "system_available": capacity.system_available,
            "accelerator_total": capacity.accelerator_total,
            "accelerator_available": capacity.accelerator_available,
            "unified": capacity.unified,
        },
    })
}

/// The resource mode a request names, over the mode in force.
fn budget_mode(input: &Value) -> R<crate::memory_budget::ResourceMode> {
    match input.get("mode") {
        Some(Value::String(mode)) => crate::memory_budget::ResourceMode::parse_strict(mode)
            .ok_or_else(|| {
                if mode.trim().is_empty() {
                    format!(
                        "Invalid memory_budget mode {mode:?} (expected standard, performance, or yolo)"
                    )
                } else {
                    format!("Unknown memory budget mode {mode}")
                }
            }),
        Some(_) => Err("Invalid mode: the memory budget mode must be text".into()),
        None => Ok(crate::memory_budget::shared_config().mode),
    }
}

/// The ceiling a request names: a byte count is the budget exactly, zero
/// follows the host's measured memory, and a null ceiling removes the limit.
fn budget_ceiling(input: &Value) -> R<crate::memory_budget::Ceiling> {
    match input.get("ceiling_bytes") {
        Some(Value::Null) => Ok(crate::memory_budget::Ceiling::Uncapped),
        Some(Value::Number(number)) => {
            let bytes = number.as_u64().ok_or(
                "Invalid ceiling_bytes: the memory ceiling must be a whole number of bytes",
            )?;
            Ok(if bytes == 0 {
                crate::memory_budget::Ceiling::Auto
            } else {
                crate::memory_budget::Ceiling::Bytes(bytes)
            })
        }
        Some(_) => {
            Err("Invalid ceiling_bytes: the memory ceiling must be a whole number of bytes".into())
        }
        None => Ok(crate::memory_budget::shared_config().ceiling),
    }
}

fn parse_budget_reserve_bytes(value: &Value) -> R<u64> {
    value.as_u64().ok_or_else(|| {
        "Invalid reserve_bytes: the memory reservation must be a whole number of bytes".to_owned()
    })
}

/// The budget configuration a request names. A ceiling of zero follows the
/// host's measured memory, a ceiling of bytes is the budget exactly, and a
/// null ceiling removes the limit entirely.
fn budget_config(input: &Value) -> R<crate::memory_budget::BudgetConfig> {
    let mut config = crate::memory_budget::shared_config();
    config.mode = budget_mode(input)?;
    config.ceiling = budget_ceiling(input)?;
    if let Some(value) = input.get("reserve_bytes") {
        config.reserve = Some(parse_budget_reserve_bytes(value)?);
    }
    Ok(config)
}

fn validate_memory_budget_defaults(values: &serde_json::Map<String, Value>) -> R<()> {
    const SAVED_FIELDS: &[&str; 3] = &["mode", "ceiling_bytes", "reserve_bytes"];
    for key in values.keys() {
        if !SAVED_FIELDS.contains(&key.as_str()) {
            return Err(format!("Unknown memory_budget field {key:?}"));
        }
    }
    let doc = Value::Object(values.clone());
    if values.contains_key("mode") {
        let _ = budget_mode(&doc)?;
    }
    if values.contains_key("ceiling_bytes") {
        let _ = budget_ceiling(&doc)?;
    }
    if let Some(reserve) = values.get("reserve_bytes") {
        let _ = parse_budget_reserve_bytes(reserve)?;
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// disc fingerprint
// ---------------------------------------------------------------------------

/// The title a disc states as one JSON document, with its one-line display.
fn disc_title_json(title: &crate::disc_identity::DiscTitle) -> Value {
    let display = title.display();
    match title {
        crate::disc_identity::DiscTitle::Movie { name, year } => json!({
            "kind": "movie",
            "name": name,
            "year": year,
            "display": display,
        }),
        crate::disc_identity::DiscTitle::Episode {
            show,
            season,
            episode,
            episode_title,
        } => json!({
            "kind": "episode",
            "show": show,
            "season": season,
            "episode": episode,
            "episode_title": episode_title,
            "display": display,
        }),
    }
}

/// Read the identity of one disc and the titles it carries.
///
/// `--disc-fingerprint ROOT [VOLUME-LABEL]` reads the disc at the mounted
/// root through the disc identity engine and answers with the identity, the
/// measured evidence the identity was computed from and the title the volume
/// label states. The optional label names the edition; the identity changes
/// with it.
pub fn disc_fingerprint(a: &[String]) -> R<String> {
    let root = first_path(a, "--disc-fingerprint ROOT [VOLUME-LABEL]")?;
    let identity = crate::disc_identity::read_disc_identity(
        Path::new(root),
        a.get(1).map(String::as_str).unwrap_or(""),
    )?;
    Ok(json!({
        "identity": identity.identity,
        "volume_label": identity.evidence.volume_label,
        "evidence": identity.evidence.canonical_json(),
        "title": identity.title.as_ref().map(disc_title_json),
    })
    .to_string())
}

// ---------------------------------------------------------------------------
// restoration presets
// ---------------------------------------------------------------------------

/// List the restoration presets.
///
/// `--preset-list` answers with every preset of the catalog in its stable
/// order. `--preset-list ID` answers with the one preset that carries the
/// identifier.
pub fn preset_list(a: &[String]) -> R<String> {
    match a.first() {
        None => Ok(crate::restore_presets::catalog_json().to_string()),
        Some(id) => {
            let preset = crate::restore_presets::by_id(id)
                .ok_or_else(|| format!("unknown preset '{id}'"))?;
            Ok(crate::restore_presets::preset_json(preset).to_string())
        }
    }
}

// ---------------------------------------------------------------------------
// video bitstream inspection
// ---------------------------------------------------------------------------

/// Inspect the header of one video bitstream.
///
/// `--hevc-av1-inspect FILE` reads the file, recognises whether it carries an
/// HEVC stream behind start codes or an AV1 stream behind open bitstream
/// units, and answers with the decoded parameter sets of the stream: the
/// profile, tier and level, the picture shape and depth, the colour
/// description and the high dynamic range information.
pub fn hevc_av1_inspect(a: &[String]) -> R<String> {
    let path = first_path(a, "--hevc-av1-inspect FILE")?;
    let data = read_whole_file(path)?;
    if data.is_empty() {
        return Err(format!(
            "{}: the file carries no picture data",
            path.display()
        ));
    }
    let mut answer = json!({
        "path": path.display().to_string(),
        "bytes": data.len(),
    });
    match crate::hevc_av1::parse_bitstream(&data)? {
        crate::hevc_av1::ParsedBitstream::Hevc(stream) => {
            answer["codec"] = json!("hevc");
            answer["units"] = json!(stream.units.len());
            answer["unit_types"] = json!(stream
                .units
                .iter()
                .map(|unit| unit.unit_type)
                .collect::<Vec<_>>());
            answer["video_parameter_set"] = stream
                .video_parameter_set
                .as_ref()
                .map(|set| {
                    json!({
                        "id": set.id,
                        "max_layers": set.max_layers,
                        "max_sub_layers": set.max_sub_layers,
                        "temporal_id_nesting": set.temporal_id_nesting,
                        "profile_space": set.profile_tier_level.profile_space,
                        "tier": set.profile_tier_level.tier_flag,
                        "profile_idc": set.profile_tier_level.profile_idc,
                        "profile": set.profile_tier_level.profile_name(),
                        "level_idc": set.profile_tier_level.level_idc,
                        "level": set.profile_tier_level.level_name(),
                        "max_layer_id": set.max_layer_id,
                        "layer_sets": set.layer_sets,
                    })
                })
                .unwrap_or(Value::Null);
            answer["sequence_parameter_set"] = stream
                .sequence_parameter_set
                .as_ref()
                .map(|set| {
                    let (width, height) = set.display_size();
                    json!({
                        "id": set.id,
                        "chroma_format_idc": set.chroma_format_idc,
                        "separate_colour_plane": set.separate_colour_plane,
                        "coded_width": set.width,
                        "coded_height": set.height,
                        "width": width,
                        "height": height,
                        "bit_depth_luma": set.bit_depth_luma,
                        "bit_depth_chroma": set.bit_depth_chroma,
                        "colour": set.colour.as_ref().map(colour_json),
                        "high_dynamic_range": set.is_high_dynamic_range(),
                        "conformance_window": set.conformance_window.as_ref().map(|window| json!({
                            "left": window.left,
                            "right": window.right,
                            "top": window.top,
                            "bottom": window.bottom,
                        })),
                    })
                })
                .unwrap_or(Value::Null);
            answer["picture_parameter_set"] = stream
                .picture_parameter_set
                .as_ref()
                .map(|set| {
                    json!({
                        "id": set.id,
                        "sequence_parameter_set_id": set.sequence_parameter_set_id,
                        "init_qp_minus26": set.init_qp_minus26,
                    })
                })
                .unwrap_or(Value::Null);
            answer["high_dynamic_range"] = stream
                .hdr
                .as_ref()
                .map(|levels| hdr_json(levels))
                .unwrap_or(Value::Null);
        }
        crate::hevc_av1::ParsedBitstream::Av1(stream) => {
            answer["codec"] = json!("av1");
            answer["units"] = json!(stream.units.len());
            answer["unit_types"] = json!(stream
                .units
                .iter()
                .map(|unit| unit.unit_type)
                .collect::<Vec<_>>());
            answer["sequence_header"] = stream
                .sequence_header
                .as_ref()
                .map(|header| {
                    json!({
                        "profile": header.profile,
                        "profile_name": header.profile_name(),
                        "level_index": header.level_index,
                        "level": header.level_name(),
                        "tier": header.tier,
                        "bit_depth": header.bit_depth,
                        "monochrome": header.monochrome,
                        "chroma_subsampling_x": header.chroma_subsampling_x,
                        "chroma_subsampling_y": header.chroma_subsampling_y,
                        "chroma_sample_position": header.chroma_sample_position,
                        "width": header.width,
                        "height": header.height,
                        "frame_rate": header.frame_rate.map(|(numerator, denominator)| json!({
                            "numerator": numerator,
                            "denominator": denominator,
                        })),
                        "film_grain_params_present": header.film_grain_params_present,
                        "colour": header.colour.as_ref().map(colour_json),
                        "high_dynamic_range": header.is_high_dynamic_range(),
                    })
                })
                .unwrap_or(Value::Null);
            answer["high_dynamic_range"] = stream
                .hdr
                .as_ref()
                .map(|levels| hdr_json(levels))
                .unwrap_or(Value::Null);
        }
    }
    Ok(answer.to_string())
}

/// The colour description of a picture, as one JSON object.
fn colour_json(colour: &crate::hevc_av1::ColourDescription) -> Value {
    json!({
        "primaries": colour.primaries,
        "transfer_characteristics": colour.transfer_characteristics,
        "matrix_coefficients": colour.matrix_coefficients,
        "full_range": colour.full_range,
    })
}

/// The high dynamic range information of a stream, as one JSON object.
fn hdr_json(levels: &crate::hevc_av1::HdrMetadata) -> Value {
    json!({
        "max_display_mastering_luminance": levels.max_display_mastering_luminance,
        "min_display_mastering_luminance": levels.min_display_mastering_luminance,
        "max_content_light_level": levels.max_content_light_level,
        "max_frame_average_light_level": levels.max_frame_average_light_level,
    })
}

// ---------------------------------------------------------------------------
// audio loudness measurement
// ---------------------------------------------------------------------------

/// Measure the loudness of all audio tracks in any supported audio or media
/// container file.
///
/// `--audio-master-check FILE` decodes the file through the in-tree decoders
/// and measures each audio track (ordered English first and default) through
/// the audio mastering engine: integrated loudness, loudness range, momentary
/// and short-term maxima, true peak, sample peak, language, and track layout.
pub fn audio_master_check(a: &[String]) -> R<String> {
    let path = first_path(a, "--audio-master-check FILE")?;
    crate::audio_io::refuse_parent_dir_segments(path, "source")?;
    let (program, defaults) = crate::audio_io::read_media_container_order(path)?;
    let default_idx = defaults.iter().position(|&d| d).unwrap_or(0);
    let track = program
        .audio
        .get(default_idx)
        .or_else(|| program.audio.first())
        .ok_or_else(|| format!("{}: no audio track found", path.display()))?;
    let report = crate::audio_mastering::measure(track);
    let track_reports: Vec<Value> = program
        .audio
        .iter()
        .enumerate()
        .map(|(idx, tr)| {
            let r = crate::audio_mastering::measure(tr);
            let lang = std::str::from_utf8(&tr.language).unwrap_or("und");
            json!({
                "index": idx,
                "default": defaults.get(idx).copied().unwrap_or(idx == 0),
                "language": lang,
                "name": tr.name,
                "sample_rate": tr.sample_rate,
                "channels": tr.channels,
                "frames": tr.frames(),
                "seconds": r.seconds,
                "loudness": {
                    "integrated": r.integrated,
                    "range": r.range,
                    "max_momentary": r.max_momentary,
                    "max_short_term": r.max_short_term,
                    "max_true_peak": r.max_true_peak,
                    "sample_peak": r.sample_peak,
                    "relative_gate": r.relative_gate,
                },
            })
        })
        .collect();
    let mut result = json!({
        "path": path.display().to_string(),
        "sample_rate": track.sample_rate,
        "channels": track.channels,
        "frames": track.frames(),
        "seconds": report.seconds,
        "has_video": program.has_video(),
        "audio_tracks": track_reports,
        "loudness": {
            "integrated": report.integrated,
            "range": report.range,
            "max_momentary": report.max_momentary,
            "max_short_term": report.max_short_term,
            "max_true_peak": report.max_true_peak,
            "sample_peak": report.sample_peak,
            "relative_gate": report.relative_gate,
        },
    });
    // Audition the delivery settings in memory without changing the input.
    if let Some(index) = a.iter().position(|arg| arg == "--loudness") {
        let number = |index: usize| {
            a.get(index + 1)
                .and_then(|value| value.parse::<f64>().ok())
                .filter(|n| n.is_finite())
                .ok_or_else(|| format!("{} requires a finite level", a[index]))
        };
        let settings = crate::planner::NormalizationSettings {
            target_lufs: number(index)?,
            ceiling_db: a
                .iter()
                .position(|arg| arg == "--ceiling")
                .map(number)
                .transpose()?
                .unwrap_or(-1.0),
            dialogue: a
                .iter()
                .any(|arg| arg == "--dialogue")
                .then(crate::planner::CompressionSettings::legacy_dialogue),
            channel_positions: Vec::new(),
        };
        let samples: Vec<_> = track.samples.iter().copied().map(f64::from).collect();
        let (adjusted, measured) = crate::planner::normalize_soundtrack(
            &samples,
            track.channels,
            track.sample_rate,
            &settings,
        )?;
        let after =
            crate::planner::measure_soundtrack(&adjusted, track.channels, track.sample_rate)?;
        result["preview"] = json!({
            "target_lufs": measured.target_lufs, "integrated_before": measured.measured_lufs,
            "integrated_after": after.integrated, "gain_db": measured.applied_gain_db,
            "true_peak_before": measured.true_peak_before, "true_peak_after": measured.true_peak_after,
            "compressed": measured.compressed, "gated_blocks": after.gated_blocks,
        });
    } else if a
        .iter()
        .any(|arg| matches!(arg.as_str(), "--ceiling" | "--dialogue"))
    {
        return Err("Specify --loudness for the audio preview".into());
    }
    Ok(result.to_string())
}

// ---------------------------------------------------------------------------
// batch queue status
// ---------------------------------------------------------------------------

/// Report the state of the batch queue.
///
/// `--batch-queue-status [CHECKPOINT]` opens the checkpoint of the batch
/// queue, by default the one in the data folder, and answers with the paused
/// state, the item counts, the completion telemetry and every item with its
/// phase, its progress and its origin.
pub fn batch_queue_status(a: &[String]) -> R<String> {
    let path = match a.first() {
        Some(path) => PathBuf::from(path),
        None => crate::batch_queue::BatchQueue::default_path(),
    };
    let surface =
        crate::queue_widgets::BatchQueueSurface::bind(crate::batch_queue::BatchQueue::open(&path)?);
    let queue = surface.queue();
    let counts = queue.counts();
    let telemetry = queue.telemetry();
    let budget = queue.budget_state();
    let items: Vec<Value> = queue.list().iter().map(item_json).collect();
    Ok(json!({
        "path": queue.path().display().to_string(),
        "summary": surface.status().lines(),
        "paused": queue.paused(),
        "budget": {
            "mode": queue.ledger().policy().mode.label(),
            "ceiling_bytes": budget.ceiling_bytes,
            "resident_bytes": budget.resident_bytes,
            "headroom_bytes": budget.headroom_bytes,
        },
        "counts": {
            "queued": counts.queued,
            "held": counts.held,
            "running": counts.running,
            "waiting": counts.waiting,
            "done": counts.done,
            "failed": counts.failed,
            "total": counts.queued + counts.held + counts.running + counts.waiting + counts.done
                + counts.failed,
        },
        "telemetry": {
            "completed": telemetry.completed,
            "failed": telemetry.failed,
            "completed_work_bytes": telemetry.completed_work_bytes,
            "total_completed_ms": telemetry.total_completed_ms,
            "duration_ema_ms": telemetry.duration_ema_ms,
            "first_started_ms": telemetry.first_started_ms,
            "last_finished_ms": telemetry.last_finished_ms,
        },
        "items": items,
    })
    .to_string())
}

/// The answer of one item of the batch queue.
fn item_json(item: &crate::batch_queue::Item) -> Value {
    let row = crate::queue_widgets::queue_row(item);
    let origin = match &item.origin {
        crate::batch_queue::Origin::Disc { drive, volume } => json!({
            "kind": "disc",
            "drive": drive,
            "volume": volume,
        }),
        crate::batch_queue::Origin::File { path } => json!({
            "kind": "file",
            "path": path.display().to_string(),
        }),
    };
    json!({
        "id": item.id,
        "badge": row.badge.name(),
        "origin_label": row.origin,
        "title": item.title,
        "origin": origin,
        "priority": item.priority,
        "phase": item.phase.name(),
        "attempts": item.attempts,
        "retry_after_ms": item.retry_after_ms,
        "last_error": item.last_error,
        "note": item.note,
        "progress": item.progress,
        "resident_bytes": item.resident_bytes,
        "resource_mode": item.resource_mode.map(|m| m.label().to_ascii_lowercase()),
        "work_bytes": item.work_bytes,
        "enqueued_ms": item.enqueued_ms,
        "active_since_ms": item.active_since_ms,
        "finished_ms": item.finished_ms,
        "completed_ms": item.completed_ms,
    })
}

// ---------------------------------------------------------------------------
// scene quality summary
// ---------------------------------------------------------------------------

/// Summarise the quality control of one video source.
///
/// `--scene-qc-summary SOURCE` reads the source through the scene quality
/// control engine and answers with a compact summary: the label of the
/// source, the shape and the frame count of the pictures, the receipt of the
/// scan, every finding with its evidence, the scene starts, the title cards
/// and the borders of the picture. No review is run; the summary carries the
/// measured facts alone.
pub fn scene_qc_summary(a: &[String]) -> R<String> {
    let path = first_path(a, "--scene-qc-summary SOURCE")?;
    let pictures = crate::scene_qc::pictures_of(path, SCENE_FRAME_LIMIT)?;
    let settings = crate::scene_qc::Settings::default();
    let report = crate::scene_qc::scan(&pictures, &settings);
    let receipt = report.receipt().line().to_owned();
    let facts = crate::scene_qc::ReviewFacts::from_report(
        &crate::scene_qc::label_of(path),
        &pictures,
        &settings,
        report,
    );
    Ok(json!({
        "source": path.display().to_string(),
        "label": facts.label,
        "size": [facts.width, facts.height],
        "frames": facts.frames,
        "receipt": receipt,
        "flags": crate::queue_widgets::qc_flags(&facts).into_iter().map(|flag| json!({
            "defect": flag.defect, "receipt": flag.receipt,
            "first": flag.run.map(|run| run.first), "frames": flag.run.map(|run| run.frames),
        })).collect::<Vec<_>>(),
        "findings": facts
            .findings
            .iter()
            .map(crate::scene_qc::Finding::to_value)
            .collect::<Vec<_>>(),
        "scene_starts": facts.scene_starts,
        "title_cards": facts
            .title_cards
            .iter()
            .map(|card| json!({
                "first": card.run.first,
                "frames": card.run.frames,
                "edges": card.edges,
            }))
            .collect::<Vec<_>>(),
        "borders": facts.borders.map(|borders| json!({
            "top": borders.top,
            "bottom": borders.bottom,
            "left": borders.left,
            "right": borders.right,
        })),
    })
    .to_string())
}

// ---------------------------------------------------------------------------
// disc folder scan
// ---------------------------------------------------------------------------

/// Scan one disc folder.
///
/// `--bdmv-scan ROOT` discovers the disc structure under the root and answers
/// with the title index of the disc, every movie playlist with its parsed
/// playback information, every clip with its parsed stream information and
/// every elementary stream with its size.
pub fn bdmv_scan(a: &[String]) -> R<String> {
    let root = first_path(a, "--bdmv-scan ROOT")?;
    let root = crate::bdmv_reader::BdmvRoot::discover(Path::new(root))?;
    let index = root.index()?;
    let playlists = scan_playlists(&root)?;
    let clips = scan_clip_infos(&root)?;
    let streams = scan_streams(&root)?;
    Ok(json!({
        "path": root.path().display().to_string(),
        "index": index.map(|index| json!({
            "version": index.version,
            "first_play": index.first_play.map(|object| title_object_json(&object)),
            "top_menu": index.top_menu.map(|object| title_object_json(&object)),
            "titles": index.titles.iter().map(title_object_json).collect::<Vec<_>>(),
        })),
        "playlists": playlists,
        "clip_infos": clips,
        "streams": streams,
    })
    .to_string())
}

/// The answer of one title object of a title index.
fn title_object_json(object: &crate::bdmv_reader::TitleObject) -> Value {
    json!({
        "object_type": object.object_type,
        "playback_type": object.playback_type,
        "playlist_ref": object.playlist_ref,
        "name": object.name,
        "names_playlist": object.names_playlist(),
    })
}

/// The playlists of a disc folder, each one parsed when it can be.
fn scan_playlists(root: &crate::bdmv_reader::BdmvRoot) -> R<Vec<Value>> {
    let mut out = Vec::new();
    for path in root.playlists()? {
        let bytes = read_whole_file(&path)?;
        let mut entry = json!({
            "name": file_name(&path),
            "bytes": bytes.len(),
        });
        match crate::bdmv_reader::parse_playlist(&bytes) {
            Ok(playlist) => {
                entry["playback_count"] = json!(playlist.playback_count);
                entry["duration_seconds"] = json!(playlist.duration_seconds());
                entry["play_items"] = json!(playlist.play_items.len());
                entry["marks"] = json!(playlist.marks.len());
                entry["clips"] = json!(playlist
                    .play_items
                    .iter()
                    .map(|item| json!({
                        "clip_id": item.clip_id,
                    }))
                    .collect::<Vec<_>>());
            }
            Err(fault) => {
                entry["parse_error"] = json!(fault);
            }
        }
        out.push(entry);
    }
    Ok(out)
}

/// The clip information files of a disc folder, each one parsed when it can
/// be.
fn scan_clip_infos(root: &crate::bdmv_reader::BdmvRoot) -> R<Vec<Value>> {
    let mut out = Vec::new();
    for path in root.clip_infos()? {
        let bytes = read_whole_file(&path)?;
        let mut entry = json!({
            "name": file_name(&path),
            "bytes": bytes.len(),
        });
        match crate::bdmv_reader::parse_clip_info(&bytes) {
            Ok(clip) => {
                entry["clip_stream_type"] = json!(clip.clip_stream_type);
                entry["application_type"] = json!(clip.application_type);
                entry["source_packets"] = json!(clip.source_packets);
                entry["duration_seconds"] = json!(clip.duration_seconds());
            }
            Err(fault) => {
                entry["parse_error"] = json!(fault);
            }
        }
        out.push(entry);
    }
    Ok(out)
}

/// The elementary streams of a disc folder, each one with its size.
fn scan_streams(root: &crate::bdmv_reader::BdmvRoot) -> R<Vec<Value>> {
    let mut out = Vec::new();
    for path in root.streams()? {
        let size = std::fs::metadata(&path).map(|info| info.len()).unwrap_or(0);
        out.push(json!({
            "name": file_name(&path),
            "bytes": size,
        }));
    }
    Ok(out)
}

// ---------------------------------------------------------------------------
// shared helpers
// ---------------------------------------------------------------------------

/// The first argument as a path, with a usage error when it is missing.
fn first_path<'a>(a: &'a [String], usage: &str) -> R<&'a Path> {
    match a.first() {
        Some(path) => Ok(Path::new(path)),
        None => Err(usage.to_string()),
    }
}

/// Read a whole file, naming the file when the read fails.
fn read_whole_file(path: &Path) -> R<Vec<u8>> {
    std::fs::read(path).map_err(|fault| format!("{}: {fault}", path.display()))
}

/// The file name of a path, as one string.
fn file_name(path: &Path) -> String {
    path.file_name()
        .map(|name| name.to_string_lossy().into_owned())
        .unwrap_or_default()
}

// ---------------------------------------------------------------------------
// the picture engines
// ---------------------------------------------------------------------------

/// The number of pictures the picture engines measure at most. Every engine
/// here answers a question about a whole source, so the bound keeps one
/// answer inside a bounded amount of measured work.
const PICTURE_ENGINE_LIMIT: usize = 240;

/// The peak light the product measures a standard dynamic range source
/// against when it lifts that source onto a high dynamic range display.
const SDR_PEAK_NIT: f64 = 100.0;

/// The peak light the product lifts a standard dynamic range source onto.
const HDR_PEAK_NIT: f64 = 1000.0;

/// The pictures of a source, up to a bound, decoded in process.
///
/// A program stream or an elementary stream is decoded by the scene review's
/// own path and a movie file by the product's own reader, so every engine
/// here runs on the pictures a source really carries and no external program
/// is started for either.
fn picture_engine_frames(path: &Path, limit: usize) -> R<Vec<crate::scene_qc::Picture>> {
    match crate::scene_qc::pictures_of(path, limit) {
        Ok(pictures) if !pictures.is_empty() => Ok(pictures),
        _ => crate::media_pipeline::video_track::decode_video(path)?
            .frames
            .into_iter()
            .take(limit)
            .map(|frame| {
                crate::scene_qc::Picture::new(
                    frame.width as u32,
                    frame.height as u32,
                    frame.y,
                    frame.u,
                    frame.v,
                )
            })
            .collect(),
    }
}

/// The pictures of a source as the frames the delivery measurement carries,
/// with the geometry every one of them shares.
fn picture_engine_planes(
    path: &Path,
) -> R<(
    usize,
    usize,
    Vec<crate::media_pipeline::quality::SceneFrame>,
)> {
    let pictures = picture_engine_frames(path, PICTURE_ENGINE_LIMIT)?;
    if pictures.is_empty() {
        return Err(format!(
            "{}: the source carries no pictures",
            file_name(path)
        ));
    }
    let width = pictures[0].width as usize;
    let height = pictures[0].height as usize;
    let planes = pictures
        .iter()
        .map(|picture| crate::media_pipeline::quality::SceneFrame {
            y: picture.luma.clone(),
            u: picture.cb.clone(),
            v: picture.cr.clone(),
        })
        .collect();
    Ok((width, height, planes))
}

/// The file a flag names on a command line.
fn flagged_file(a: &[String], index: usize, flag: &str) -> R<PathBuf> {
    Ok(PathBuf::from(
        a.get(index + 1)
            .ok_or_else(|| format!("{flag} needs a file"))?,
    ))
}

/// The two files a command line entry names, with a usage error when either
/// is missing.
fn two_files(a: &[String], usage: &str) -> R<(PathBuf, PathBuf)> {
    let first = a
        .first()
        .map(PathBuf::from)
        .ok_or_else(|| usage.to_string())?;
    let second = a
        .get(1)
        .map(PathBuf::from)
        .ok_or_else(|| usage.to_string())?;
    Ok((first, second))
}

// ---------------------------------------------------------------------------
// content identity
// ---------------------------------------------------------------------------

/// The command line entry for the content identity of sources.
///
/// `--content-match SOURCE [SOURCE ...] [--library FILE] [--sound FILE]`
/// measures the recording each source carries from its own pictures and its
/// own sound, and answers with the recordings, the groups the copies fall
/// into and the groups the series fall into. With `--library FILE` the
/// recorded identities are read back, every source is measured against them,
/// and each source answers with the record it matched and the agreement of
/// that match.
pub fn content_match(a: &[String]) -> R<String> {
    let mut library = None;
    let mut sound_path = None;
    let mut sources = Vec::new();
    let mut index = 0;
    while index < a.len() {
        match a[index].as_str() {
            "--library" => {
                library = Some(flagged_file(a, index, "--library")?);
                index += 2;
            }
            "--sound" => {
                sound_path = Some(flagged_file(a, index, "--sound")?);
                index += 2;
            }
            _ => {
                sources.push(PathBuf::from(&a[index]));
                index += 1;
            }
        }
    }
    if sources.is_empty() {
        return Err("--content-match SOURCE [SOURCE ...] [--library FILE]".into());
    }
    let settings = crate::content_match::MatchSettings::default();
    let sound = match &sound_path {
        Some(path) => read_mono_sound(path)?,
        None => crate::content_match::Sound {
            samples: Vec::new(),
            sample_rate: 0,
        },
    };
    let mut recordings = Vec::with_capacity(sources.len());
    for source in &sources {
        let pictures = picture_engine_frames(source, PICTURE_ENGINE_LIMIT)?;
        let frames: Vec<crate::content_match::Frame> = pictures
            .iter()
            .map(|picture| crate::content_match::Frame {
                luma: picture.luma.clone(),
                width: picture.width,
                height: picture.height,
            })
            .collect();
        recordings.push(crate::content_match::build_recording(
            &frames, &sound, &settings,
        ));
    }
    let names: Vec<String> = sources.iter().map(|path| file_name(path)).collect();
    let mut document = json!({
        "sources": names,
        "recordings": recordings
            .iter()
            .enumerate()
            .map(|(index, recording)| json!({
                "source": index,
                "frame_count": recording.frame_count,
                "scene_hashes": recording.scene_hashes.len(),
                "audio_frames": recording.audio_frames.len(),
                "chapter_hints": recording.chapter_hints.len(),
            }))
            .collect::<Vec<Value>>(),
        "copies": grouping_json(
            &crate::content_match::copy_grouping(&recordings, &settings),
            &names,
        ),
        "series": grouping_json(
            &crate::content_match::series_grouping(&recordings, &settings),
            &names,
        ),
    });
    if let Some(path) = &library {
        document["library"] = library_match_json(path, &recordings, &settings)?;
    }
    Ok(document.to_string())
}

/// The agreement of every source with the recorded identities of a library.
fn library_match_json(
    path: &Path,
    recordings: &[crate::content_match::Recording],
    settings: &crate::content_match::MatchSettings,
) -> R<Value> {
    let stored = read_library(path)?;
    let mut matched = Vec::with_capacity(recordings.len());
    for (index, recording) in recordings.iter().enumerate() {
        let mut best: Option<(usize, f64, f64)> = None;
        for (record_index, record) in stored.iter().enumerate() {
            let visual =
                crate::content_match::visual_similarity(recording, &record.recording, settings);
            let audio =
                crate::content_match::audio_similarity(recording, &record.recording, settings);
            if best.map(|(_, left, _)| visual > left).unwrap_or(true) {
                best = Some((record_index, visual, audio));
            }
        }
        matched.push(match best {
            Some((record_index, visual, audio)) => json!({
                "source": index,
                "record": stored[record_index].record_id,
                "visual_similarity": visual,
                "audio_similarity": audio,
                "same_recording": crate::content_match::same_recording(
                    recording,
                    &stored[record_index].recording,
                    settings,
                ),
            }),
            None => json!({
                "source": index,
                "record": Value::Null,
                "visual_similarity": 0.0,
                "audio_similarity": 0.0,
                "same_recording": false,
            }),
        });
    }
    Ok(json!({
        "file": file_name(path),
        "records": stored.len(),
        "matches": matched,
    }))
}

/// A grouping as the answer of a command line entry.
fn grouping_json(grouping: &crate::content_match::Grouping, names: &[String]) -> Value {
    json!({
        "groups": grouping
            .groups
            .iter()
            .map(|group| {
                group
                    .members
                    .iter()
                    .map(|member| names[*member].clone())
                    .collect::<Vec<String>>()
            })
            .collect::<Vec<Vec<String>>>(),
        "singles": grouping
            .singles
            .iter()
            .map(|member| names[*member].clone())
            .collect::<Vec<String>>(),
    })
}

/// The recorded identities read back from a library file: one record per
/// line.
fn read_library(path: &Path) -> R<Vec<crate::content_match::StoredRecord>> {
    let text = read_whole_file(path)?;
    let text = String::from_utf8(text).map_err(|fault| format!("{}: {fault}", path.display()))?;
    text.lines()
        .filter(|line| !line.trim().is_empty())
        .map(crate::content_match::StoredRecord::from_json)
        .collect()
}

/// The primary sound track of any supported audio or media file, mixed down to
/// one mono channel.
fn read_mono_sound(path: &Path) -> R<crate::content_match::Sound> {
    let program = crate::audio_io::read_media(path)?;
    let track = program
        .audio
        .into_iter()
        .next()
        .ok_or_else(|| format!("{}: no audio track found", path.display()))?;
    let channels = track.channels.max(1);
    let mut samples = Vec::with_capacity(track.samples.len() / channels);
    for block in track.samples.chunks(channels) {
        let mut mean = 0.0f32;
        for sample in block {
            mean += *sample;
        }
        samples.push(mean / channels as f32);
    }
    Ok(crate::content_match::Sound {
        samples,
        sample_rate: track.sample_rate,
    })
}

// ---------------------------------------------------------------------------
// detail reconstruction
// ---------------------------------------------------------------------------

/// The command line entry for the reconstruction of a recording from its
/// copies.
///
/// `--detail-reconstruct SOURCE [SOURCE ...]` takes one picture from every
/// source and reconstructs the recording from them: the copies are aligned to
/// the first and added where they agree. The answer carries the fidelity of
/// every reconstructed picture against the first copy.
pub fn detail_reconstruct(a: &[String]) -> R<String> {
    if a.len() < 2 {
        return Err("--detail-reconstruct SOURCE [SOURCE ...]".into());
    }
    let sources: Vec<PathBuf> = a.iter().map(PathBuf::from).collect();
    let copies: Vec<Vec<crate::scene_qc::Picture>> = sources
        .iter()
        .map(|path| picture_engine_frames(path, PICTURE_ENGINE_LIMIT))
        .collect::<R<Vec<_>>>()?;
    let count = copies.iter().map(Vec::len).min().unwrap_or(0);
    let settings = crate::detail_reconstruct::Settings::default();
    let mut pictures = Vec::with_capacity(count);
    for index in 0..count {
        let planes: Vec<crate::detail_reconstruct::Plane> = copies
            .iter()
            .map(|copy| {
                let picture = &copy[index];
                crate::detail_reconstruct::Plane::from_u8(
                    picture.width as usize,
                    picture.height as usize,
                    &picture.luma,
                )
            })
            .collect::<Result<Vec<_>, _>>()?;
        let reconstruction = crate::detail_reconstruct::reconstruct(&planes, &settings)?;
        pictures.push(json!({
            "picture": index,
            "copies": planes.len(),
            "anchor": reconstruction.anchor,
            "fidelity": fidelity_json(&reconstruction.fidelity),
            "fallback_pixels": reconstruction.fallback_pixels,
            "rejected_samples": reconstruction.rejected_samples,
        }));
    }
    Ok(json!({
        "sources": sources.iter().map(|path| file_name(path)).collect::<Vec<String>>(),
        "pictures": pictures,
    })
    .to_string())
}

/// The fidelity of a reconstruction as the answer of a command line entry.
fn fidelity_json(fidelity: &crate::detail_reconstruct::Fidelity) -> Value {
    json!({
        "pixels": fidelity.pixels,
        "psnr_db": fidelity.psnr_db,
        "max_abs_diff": fidelity.max_abs_diff,
        "mean_abs_diff": fidelity.mean_abs_diff,
        "changed_pixels": fidelity.changed_pixels,
        "envelope_violations": fidelity.envelope_violations,
    })
}

// ---------------------------------------------------------------------------
// grain, debanding and dither

/// Apply the selected policy to a raw RGBA frame. The input and output are
/// explicit files, so this command does not depend on a UI session.
pub fn denoise_grain_file(a: &[String]) -> R<String> {
    if a.len() != 4 {
        return Err("--denoise-grain INPUT OUTPUT WxH off|remove|preserve|synthesize".into());
    }
    let input = std::path::Path::new(&a[0]);
    let output = std::path::Path::new(&a[1]);
    let (width, height) = crate::upscale_rust::parse_size(&a[2])?;
    let mode = crate::denoise_grain::Mode::parse(&a[3])?;
    let mut pixels = std::fs::read(input).map_err(|e| e.to_string())?;
    crate::denoise_grain::process_rgba(
        usize::try_from(width).map_err(|_| "Width exceeds host address space")?,
        usize::try_from(height).map_err(|_| "Height exceeds host address space")?,
        &mut pixels,
        mode,
    )?;
    use std::io::Write;
    let mut file = std::fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(output)
        .map_err(|e| e.to_string())?;
    file.write_all(&pixels).map_err(|e| e.to_string())?;
    Ok(format!(
        "Processed {width}x{height} RGBA frame with {} mode",
        mode.label()
    ))
}
// ---------------------------------------------------------------------------

/// The command line entry for the grain, debanding and dither measurement of
/// a source.
///
/// `--grain-analyse SOURCE` runs the deband, grain and dither passes over the
/// pictures of a source and answers with the settings the passes ran with and
/// the share of every picture they changed.
pub fn grain_analyse(a: &[String]) -> R<String> {
    let path = first_path(a, "--grain-analyse SOURCE")?;
    let pictures = picture_engine_frames(path, PICTURE_ENGINE_LIMIT)?;
    if pictures.is_empty() {
        return Err(format!(
            "{}: the source carries no pictures",
            file_name(path)
        ));
    }
    let settings = crate::grain_dither::Settings::default();
    let mut measured = Vec::with_capacity(pictures.len());
    for (index, picture) in pictures.iter().enumerate() {
        let width = picture.width as usize;
        let height = picture.height as usize;
        let treated = crate::grain_dither::process(
            &crate::grain_dither::Yuv {
                luma: crate::grain_dither::Plane::new(width, height, picture.luma.clone()),
                cb: crate::grain_dither::Plane::new(
                    (width + 1) / 2,
                    (height + 1) / 2,
                    picture.cb.clone(),
                ),
                cr: crate::grain_dither::Plane::new(
                    (width + 1) / 2,
                    (height + 1) / 2,
                    picture.cr.clone(),
                ),
            },
            &settings,
        )?;
        measured.push(json!({
            "picture": index,
            "samples": treated.luma.samples.len(),
            "changed_samples": changed_samples(&picture.luma, &treated.luma.samples),
        }));
    }
    Ok(json!({
        "source": file_name(path),
        "pictures": pictures.len(),
        "settings": {
            "deband_max_step": settings.deband.max_step,
            "deband_strength": settings.deband.strength,
            "deband_iterations": settings.deband.iterations,
            "grain_amplitude": settings.grain.amplitude,
            "grain_chroma_scale": settings.grain.chroma_scale,
            "dither_matrix_side": settings.dither.matrix_side,
        },
        "measured": measured,
    })
    .to_string())
}

/// The number of samples that differ between two luma planes.
fn changed_samples(before: &[u8], after: &[u8]) -> usize {
    before
        .iter()
        .zip(after.iter())
        .filter(|(left, right)| left != right)
        .count()
}

// ---------------------------------------------------------------------------
// high dynamic range
// ---------------------------------------------------------------------------

/// The command line entry for the dynamic light metadata of a source.
///
/// `--hdr-dynamic-meta SOURCE` measures the light every picture of a source
/// carries, reads the light distribution of the whole source and builds the
/// tone curve of every picture against a display peak. The answer carries the
/// maximum content light level, the maximum frame average light level, the
/// light percentiles and the curve of every picture.
pub fn hdr_dynamic_meta(a: &[String]) -> R<String> {
    let path = first_path(a, "--hdr-dynamic-meta SOURCE")?;
    let pictures = picture_engine_frames(path, PICTURE_ENGINE_LIMIT)?;
    if pictures.is_empty() {
        return Err(format!(
            "{}: the source carries no pictures",
            file_name(path)
        ));
    }
    // A standard dynamic range picture carries its light in eight bits; the
    // code values of a high dynamic range picture carry the same light in
    // ten, so the lift is exact.
    let code_values: Vec<Vec<u16>> = pictures
        .iter()
        .map(|picture| {
            picture
                .luma
                .iter()
                .map(|&sample| (sample as u16) * 257)
                .collect()
        })
        .collect();
    let samples: Vec<crate::hdr_dynamic_meta::FrameSamples<'_>> = pictures
        .iter()
        .zip(code_values.iter())
        .map(|(picture, pq)| crate::hdr_dynamic_meta::FrameSamples {
            width: picture.width,
            height: picture.height,
            pq,
            colour: None,
        })
        .collect();
    let scene = crate::hdr_dynamic_meta::analyse_scene(&samples)?;
    let payload = crate::hdr_dynamic_meta::build_dynamic_meta(&scene, HDR_PEAK_NIT as f32)?;
    Ok(json!({
        "source": file_name(path),
        "pictures": samples.len(),
        "display_peak": payload.display_peak,
        "max_content_light_level": scene.max_content,
        "max_frame_average_light_level": scene.max_frame_average,
        "percentiles": {
            "p1": scene.percentiles.p1,
            "p5": scene.percentiles.p5,
            "p10": scene.percentiles.p10,
            "p25": scene.percentiles.p25,
            "p50": scene.percentiles.p50,
            "p75": scene.percentiles.p75,
            "p90": scene.percentiles.p90,
            "p95": scene.percentiles.p95,
            "p99": scene.percentiles.p99,
        },
        "gamut_occupancy": scene.gamut_occupancy,
        "frames": payload
            .frames
            .iter()
            .enumerate()
            .map(|(index, curve)| json!({
                "picture": index,
                "peak": curve.peak,
                "points": curve.points.len(),
            }))
            .collect::<Vec<Value>>(),
    })
    .to_string())
}

/// The command line entry for the gain map that carries a source into high
/// dynamic range.
///
/// `--hdr-gainmap SOURCE OUTPUT` measures the luma of the first picture of a
/// source, builds the gain map that says how much light the lift onto a high
/// dynamic range display adds to every pixel, writes the encoded map to the
/// output file and answers with the largest gain and the round trip of the
/// lift and its inverse.
pub fn hdr_gainmap(a: &[String]) -> R<String> {
    let (source, output) = two_files(a, "--hdr-gainmap SOURCE OUTPUT")?;
    let pictures = picture_engine_frames(&source, 1)?;
    let picture = pictures
        .first()
        .ok_or_else(|| format!("{}: the source carries no pictures", file_name(&source)))?;
    let width = picture.width as usize;
    let height = picture.height as usize;
    let luma: Vec<f32> = picture
        .luma
        .iter()
        .map(|&sample| sample as f32 / 255.0)
        .collect();
    let gain_map =
        crate::hdr_gainmap::GainMap::from_luma(&luma, width, height, SDR_PEAK_NIT, HDR_PEAK_NIT)?;
    let mut gains = Vec::with_capacity(width * height);
    for y in 0..height {
        for x in 0..width {
            gains.push(gain_map.gain_at(x, y)? as f32);
        }
    }
    let encoded = crate::hdr_gainmap::encode_gain_map(&gains, gain_map.max_gain())?;
    std::fs::write(&output, &encoded).map_err(|fault| format!("{}: {fault}", output.display()))?;
    let lifted = crate::hdr_gainmap::expand_sdr_to_hdr10(
        &repeat_colour(&luma, width, height),
        SDR_PEAK_NIT,
        HDR_PEAK_NIT,
    )?;
    let collapsed = crate::hdr_gainmap::collapse_hdr10_to_sdr(&lifted, SDR_PEAK_NIT, HDR_PEAK_NIT)?;
    let mut worst = 0.0f32;
    for (left, right) in luma.iter().zip(collapsed.iter()) {
        worst = worst.max((left - right).abs());
    }
    Ok(json!({
        "source": file_name(&source),
        "output": file_name(&output),
        "pixels": gains.len(),
        "encoded_bytes": encoded.len(),
        "max_gain": gain_map.max_gain(),
        "round_trip_worst_sample_error": worst,
    })
    .to_string())
}

/// A luma plane as the interleaved colour values the gain map path carries.
fn repeat_colour(luma: &[f32], width: usize, height: usize) -> Vec<f32> {
    let mut out = Vec::with_capacity(width * height * 3);
    for y in 0..height {
        for x in 0..width {
            let value = luma[y * width + x];
            out.extend_from_slice(&[value, value, value]);
        }
    }
    out
}

// ---------------------------------------------------------------------------
// burned-in overlays
// ---------------------------------------------------------------------------

/// The command line entry for the burned-in overlays of a source.
///
/// `--overlay-detect SOURCE` reads the temporal behaviour of every pixel of a
/// source and answers with the regions a layer laid over the picture owns:
/// their kind, their bounds, their estimated opacity and the share of the
/// picture they cover.
pub fn overlay_detect(a: &[String]) -> R<String> {
    let path = first_path(a, "--overlay-detect SOURCE")?;
    let pictures = picture_engine_frames(path, PICTURE_ENGINE_LIMIT)?;
    if pictures.len() < 2 {
        return Err(format!(
            "{}: the overlay detection needs at least two pictures",
            file_name(path)
        ));
    }
    let frames: Vec<crate::overlay_removal::LumaFrame> = pictures
        .iter()
        .map(|picture| crate::overlay_removal::LumaFrame {
            width: picture.width as usize,
            height: picture.height as usize,
            samples: picture.luma.clone(),
        })
        .collect();
    let clip =
        crate::overlay_removal::detect(&frames, &crate::overlay_removal::Settings::default())?;
    Ok(json!({
        "source": file_name(path),
        "pictures": frames.len(),
        "geometry": {"width": clip.width, "height": clip.height},
        "regions": clip
            .regions
            .iter()
            .map(|region| json!({
                "kind": region_kind_name(region.kind),
                "bounds": {
                    "x0": region.bounds.x0,
                    "y0": region.bounds.y0,
                    "x1": region.bounds.x1,
                    "y1": region.bounds.y1,
                },
                "opacity": region.opacity,
                "pixel_count": region.pixel_count,
                "mean_change": region.mean_change,
                "ring_change": region.ring_change,
            }))
            .collect::<Vec<Value>>(),
    })
    .to_string())
}

/// The plain name of the kind of an overlay region.
fn region_kind_name(kind: crate::overlay_removal::RegionKind) -> &'static str {
    match kind {
        crate::overlay_removal::RegionKind::None => "none",
        crate::overlay_removal::RegionKind::Bug => "bug",
        crate::overlay_removal::RegionKind::Ticker => "ticker",
        crate::overlay_removal::RegionKind::Hud => "hud",
    }
}

// ---------------------------------------------------------------------------
// the quality guard
// ---------------------------------------------------------------------------

/// The command line entry for the quality guard of a delivery.
///
/// `--quality-guard SOURCE DELIVERED` measures every picture of a delivery
/// against the picture it came from, reads the measurement the guard ranks on
/// and answers with the verdict: whether the delivery meets the target and
/// which measurements fell short.
pub fn quality_guard(a: &[String]) -> R<String> {
    let (source, delivered) = two_files(a, "--quality-guard SOURCE DELIVERED")?;
    let (width, height, reference) = picture_engine_planes(&source)?;
    let (_, _, result) = picture_engine_planes(&delivered)?;
    let report =
        crate::media_pipeline::quality::measure_sequence(&reference, &result, width, height)?;
    let measurement = crate::quality_guard::Measurement::new(
        report.mean_psnr_db,
        report.mean_ssim,
        report.mean_banding,
        (100.0 - report.mean_perceptual) / 100.0,
    )?;
    let target = crate::quality_guard::Target::new(38.0, 0.9, 0.25, 0.35)?;
    let verdict = crate::quality_guard::evaluate(&measurement, &target);
    Ok(json!({
        "source": file_name(&source),
        "delivered": file_name(&delivered),
        "pictures": report.frames.len(),
        "measurement": {
            "psnr_db": measurement.psnr_db,
            "ssim": measurement.ssim,
            "banding": measurement.banding,
            "distortion": measurement.distortion,
        },
        "target": {
            "psnr_db": target.psnr_db,
            "ssim": target.ssim,
            "banding": target.banding,
            "distortion": target.distortion,
        },
        "quality": crate::quality_guard::quality(&measurement),
        "meets": verdict.meets,
        "shortfalls": verdict
            .shortfalls
            .iter()
            .map(|shortfall| shortfall.name())
            .collect::<Vec<&'static str>>(),
    })
    .to_string())
}

// ---------------------------------------------------------------------------
// the learned recipe history
// ---------------------------------------------------------------------------

/// The command line entry for the learned recipe history.
///
/// `--recipe-history FILE` answers with what the product has learned: the
/// recorded jobs, the classes of similar sources and the default recipe each
/// class settled on. `--recipe-history --warm-start SOURCE FILE` answers with
/// the recipe a new job on that source should start from, what grounded it
/// and how far the source sits from the nearest recorded job.
pub fn recipe_history(a: &[String]) -> R<String> {
    // The command reads a history file, and warms a job on a source when it
    // is asked to. The two shapes are told apart by their arguments, so a
    // shape that is not one of them is named rather than guessed at.
    let (source, path) = match a.len() {
        1 => (None, PathBuf::from(&a[0])),
        3 if a[0] == "--warm-start" => (Some(PathBuf::from(&a[1])), PathBuf::from(&a[2])),
        _ => {
            return Err("--recipe-history FILE | --recipe-history --warm-start SOURCE FILE".into())
        }
    };
    let warm_start = source.is_some();
    let history = crate::recipe_history::RecipeHistory::load(&path)?;
    if !warm_start {
        let report = history.inspect();
        return Ok(json!({
            "file": file_name(&path),
            "records": report.record_count,
            "classes": report.class_count,
            "baseline": recipe_json(&report.baseline),
            "class_list": report
                .classes
                .iter()
                .map(|class| json!({
                    "anchor": class.anchor,
                    "default": recipe_json(&class.default),
                    "observations": class.observation_count,
                    "agreeing": class.agreeing_observations,
                    "shifted": class.shifted,
                }))
                .collect::<Vec<Value>>(),
        })
        .to_string());
    }
    let source = source.ok_or("--recipe-history --warm-start SOURCE FILE".to_string())?;
    let bytes = read_whole_file(&source)?;
    let fingerprint = crate::recipe_history::source_fingerprint(&bytes);
    let warm = history.warm_start(fingerprint);
    Ok(json!({
        "file": file_name(&path),
        "source": file_name(&source),
        "fingerprint": fingerprint,
        "recipe": recipe_json(&warm.recipe),
        "basis": warm_basis_name(warm.basis),
        "nearest_distance": warm.nearest_distance,
        "class_anchor": warm.class_anchor,
        "supporting_records": warm.supporting_records,
        "grounding": history.grounded_context(fingerprint),
    })
    .to_string())
}

/// A recipe as the answer of a command line entry.
fn recipe_json(recipe: &crate::recipe_history::Recipe) -> Value {
    json!({
        "height": recipe.height,
        "bitrate_kbps": recipe.bitrate_kbps,
        "denoise": recipe.denoise,
        "sharpen": recipe.sharpen,
        "deband": recipe.deband,
        "stabilize": recipe.stabilize,
    })
}

/// The plain name of what grounded a warm start.
fn warm_basis_name(basis: crate::recipe_history::WarmBasis) -> &'static str {
    match basis {
        crate::recipe_history::WarmBasis::ClassConsensus => "class consensus",
        crate::recipe_history::WarmBasis::NearestRecord => "nearest record",
        crate::recipe_history::WarmBasis::ProductBaseline => "product baseline",
    }
}

// ---------------------------------------------------------------------------
// tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn compositor_action_and_defaults_have_scoped_contracts() {
        let status = operation_arguments("studio_compositor", &["status".into()]).unwrap();
        assert_eq!(
            serde_json::from_str::<Value>(&status).unwrap(),
            json!({"action":"status"})
        );
        assert!(operation_arguments(
            "studio_compositor",
            &["render".into(), r#"{"output":"still.png"}"#.into()]
        )
        .is_ok());
        assert!(validate_strict_operation_fields(
            "studio_compositor",
            &serde_json::from_value(json!({"action":"status", "width": 32})).unwrap()
        )
        .is_err());
        assert!(validate_strict_operation_fields(
            "studio_compositor",
            &serde_json::from_value(json!({"action":"render", "width": 0})).unwrap()
        )
        .is_err());
        assert!(operation_defaults("studio_compositor", r#"{"width":"32"}"#).is_err());
        assert!(operation_defaults("studio_compositor", r#"{"width":32}"#).is_ok());
        assert!(operation_defaults("studio_compositor", r#"{"fps":300,"workers":16}"#).is_ok());
        let schema = studio_compositor_input_schema();
        assert_eq!(schema["oneOf"][0]["properties"]["width"]["minimum"], 1);
        assert_eq!(
            schema["oneOf"][0]["properties"]["fps"]["maximum"],
            json!(u32::MAX),
            "fps must not carry an artificial 240 cap"
        );
        assert_eq!(schema["oneOf"][0]["properties"]["workers"]["minimum"], 1);
        assert_eq!(
            schema["oneOf"][0]["properties"]["b_frames"]["maximum"],
            json!(u8::MAX),
            "the public schema must expose the encoder's full u8 range"
        );
        assert!(validate_strict_operation_fields(
            "studio_compositor",
            &serde_json::from_value(json!({"action":"render", "b_frames":u8::MAX})).unwrap()
        )
        .is_ok());
        assert!(validate_strict_operation_fields(
            "studio_compositor",
            &serde_json::from_value(json!({"action":"render", "b_frames":u16::from(u8::MAX) + 1})).unwrap()
        )
        .is_err());
        assert_eq!(schema["oneOf"][0]["additionalProperties"], false);
        assert_eq!(
            schema["oneOf"][0]["allOf"][0]["then"]["oneOf"]
                .as_array()
                .unwrap()
                .len(),
            2
        );
        assert_eq!(
            schema["oneOf"][0]["allOf"][0]["then"]["not"]["required"],
            json!(["sources", "sources_file"])
        );
        assert_eq!(
            schema["oneOf"][1]["properties"]["input"]["type"],
            json!(["object", "string"])
        );
    }

    #[test]
    fn compositor_explicit_inline_sources_outrank_saved_files() {
        let _lock = crate::overrides::test_env_lock();
        let _data = crate::overrides::TestDataDir::new("compositor-saved-precedence");
        settings_command(&[
            "--settings-set".into(),
            r#"studio_compositor={"show_file":"missing-show.json","sources_file":"missing-sources.json","width":32}"#.into(),
        ])
        .unwrap();
        let status = operation_input("studio_compositor", r#"{"action":"status"}"#, false).unwrap();
        assert_eq!(status, json!({"action":"status"}));
        let input =
            json!({"action":"render", "show": {}, "sources": {}, "output":"still.png"}).to_string();
        let render = operation_input("studio_compositor", &input, false).unwrap();
        assert!(render.get("show_file").is_none(), "{render}");
        assert!(render.get("sources_file").is_none(), "{render}");
        assert_eq!(render["width"], 32);
        let gui = operation_input("studio_compositor", &input, true).unwrap();
        assert!(gui.get("show_file").is_none(), "{gui}");
        assert!(gui.get("sources_file").is_none(), "{gui}");
    }
    use crate::audio_mastering::{write_wave, Soundtrack, WaveFormat};
    use crate::batch_queue::{BatchQueue, Origin};
    use crate::bdmv_reader::tests::{
        chapter_mark, clip_info_bytes, fixture_streams, play_item, playlist_bytes, stream_table,
        title_index_bytes,
    };
    use crate::disc_optical::ifo::{
        build_vmg_ifo, build_vts_ifo, AspectRatio, AudioCoding, AudioRole, AudioTrack, CellSpec,
        PgcSpec, VtsSpec,
    };
    use crate::media_pipeline::mpeg2::{generate_mpeg2_clip, Mpeg2ClipSpec, VideoAspect};
    use sha2::{Digest, Sha256};

    /// A private directory for one test's files.
    fn scratch(tag: &str) -> PathBuf {
        crate::media_pipeline::scratch_dir("engine-cli", tag)
    }

    /// One answer a command gives: a command that answers with a JSON text
    /// and one that answers with a value are both read as a value here.
    trait Answer {
        /// The answer as one value.
        fn answer(self) -> Value;
    }

    /// A command that answers with a JSON text.
    impl Answer for String {
        fn answer(self) -> Value {
            serde_json::from_str(&self).expect("the answer is JSON")
        }
    }

    /// A command that answers with a value.
    impl Answer for Value {
        fn answer(self) -> Value {
            self
        }
    }

    /// The answer of a command as parsed JSON.
    fn ok<A: Answer>(result: R<A>) -> Value {
        result.expect("the command succeeds").answer()
    }

    /// The fault of a command, checked to carry a fragment.
    fn failure<A: Answer + std::fmt::Debug>(result: R<A>, fragment: &str) {
        let fault = result.expect_err("the command fails");
        assert!(
            fault.contains(fragment),
            "the fault {fault:?} carries {fragment:?}"
        );
    }

    /// A command that fails, for faults whose wording belongs to the engine
    /// rather than to this surface.
    fn fails<A: Answer + std::fmt::Debug>(result: R<A>) -> String {
        result.expect_err("the command fails")
    }

    /// Every field the operations widget declaration publishes is accepted by
    /// the request table, so a GUI or MCP client can never declare a field the
    /// engine then rejects. Declared `*_file` fields travel under their wire
    /// name, conversion profile parameters travel under the `overrides` object
    /// the panel builds, and an operation that declares actions or roles must
    /// accept the `action` or `role` key.
    #[test]
    fn the_operations_widget_declaration_and_the_request_table_agree() {
        let document: Value = serde_json::from_str(include_str!(
            "../design/widgets/widget.disc-library.operations.dzv3"
        ))
        .expect("the operations widget declaration parses");
        let controls = document["controls"]
            .as_object()
            .expect("the controls object");
        for &(operation, description, defaults) in crate::settings_registry::OPERATIONS {
            let entry = crate::operation_contract::tool(operation, description, defaults);
            let fields = entry["inputSchema"]["properties"].as_object().unwrap();
            // Some operations group encoding settings under an `overrides`
            // object the panel fills, so a declared field is accepted there too.
            let grouped = fields
                .get("overrides")
                .and_then(|o| o.get("properties"))
                .and_then(|p| p.as_object());
            let control = controls
                .get(operation)
                .unwrap_or_else(|| panic!("{operation} carries a .dzv3 control"));
            let specs = control["fields"]
                .as_array()
                .unwrap_or_else(|| panic!("{operation} declares fields"));
            assert!(!specs.is_empty(), "{operation} declares fields");
            for spec in specs.iter().filter_map(Value::as_str) {
                let key = spec.split(':').next().unwrap_or(spec);
                if operation == "photo_slideshow" && key == "controls" {
                    // This selects the panel layout. It is never sent to the movie engine.
                    assert_eq!(spec, "controls:choice:auto|professional");
                    assert!(!fields.contains_key(key));
                    continue;
                }
                if operation == "radio_recorder" && key == "legacy_store" {
                    // This selects the legacy numeric store for removals. The
                    // panel shapes the `id` value from it and never sends it.
                    assert_eq!(spec, "legacy_store:bool");
                    assert!(!fields.contains_key(key));
                    continue;
                }
                let wire = match key {
                    "text_file" => "text",
                    "template_file" => "template",
                    "bindings_file" => "bindings",
                    other => other,
                };
                let nested = (operation == "conversion_profiles"
                    && fields
                        .get("overrides")
                        .and_then(|value| value.get("properties"))
                        .and_then(Value::as_object)
                        .is_some_and(|properties| properties.contains_key(wire)))
                    || (operation == "privacy_pixelation"
                        && wire == "keyframes"
                        && fields
                            .get("regions")
                            .and_then(|value| value.get("items"))
                            .and_then(|value| value.get("properties"))
                            .and_then(Value::as_object)
                            .is_some_and(|properties| properties.contains_key("keyframes")));
                assert!(
                    fields.contains_key(wire)
                        || grouped.is_some_and(|p| p.contains_key(wire))
                        || nested,
                    "{operation} declares {key} but the request table rejects it"
                );
            }
            if control.get("actions").is_some_and(Value::is_array) {
                assert!(
                    fields.contains_key("action"),
                    "{operation} declares actions but the request table has no action key"
                );
            }
            if control.get("roles").is_some_and(Value::is_array) {
                assert!(
                    fields.contains_key("role"),
                    "{operation} declares roles but the request table has no role key"
                );
            }
        }
    }

    /// The SHA-256 of bytes as lowercase hex, computed here independently of
    /// the delivery engine.
    fn sha256_hex(bytes: &[u8]) -> String {
        format!("{:x}", Sha256::digest(bytes))
    }

    /// One path as one string.
    fn text(path: &Path) -> String {
        path.to_str().expect("a UTF-8 path").to_string()
    }

    /// A clean binary file of whole sectors and a partial tail, so the read
    /// session closes exactly one measured window.
    fn clean_file(dir: &Path, name: &str, sectors: usize, tail: usize) -> PathBuf {
        let path = dir.join(name);
        let mut bytes = vec![0xa5u8; sectors * SECTOR_BYTES];
        bytes.resize(sectors * SECTOR_BYTES + tail, 0x5a);
        std::fs::write(&path, &bytes).expect("the file is written");
        path
    }

    /// A synthetic DVD with two video title sets.
    fn dvd_fixture(dir: &Path) -> PathBuf {
        let video_ts = dir.join("VIDEO_TS");
        std::fs::create_dir_all(&video_ts).expect("VIDEO_TS");
        let vts = |number: u8| VtsSpec {
            vts_number: number,
            aspect: AspectRatio::Ratio16x9,
            angles: 1,
            audio_tracks: vec![AudioTrack {
                index: 0,
                coding: AudioCoding::Ac3,
                channels: 6,
                language: "en".to_string(),
                role: AudioRole::Normal,
            }],
            pgcs: vec![PgcSpec {
                chapters: 3,
                cells: vec![CellSpec {
                    vob_id: 1,
                    cell_id: 1,
                    first_sector: 0,
                    last_sector: 100,
                    duration_secs: 60,
                }],
                vm_commands: vec![],
            }],
        };
        let vts_list = [vts(1), vts(2)];
        std::fs::write(video_ts.join("VIDEO_TS.IFO"), build_vmg_ifo(&vts_list, &[]))
            .expect("VMG IFO");
        for spec in &vts_list {
            std::fs::write(
                video_ts.join(format!("VTS_{:02}_0.IFO", spec.vts_number)),
                build_vts_ifo(spec),
            )
            .expect("VTS IFO");
        }
        dir.to_path_buf()
    }

    /// A fixture HEVC stream: the three parameter sets and the high dynamic
    /// range information of a main-10 picture.
    fn hevc_stream() -> Vec<u8> {
        crate::hevc_av1::tests::annex_b(&[
            crate::hevc_av1::tests::video_parameter_set(),
            crate::hevc_av1::tests::sequence_parameter_set(),
            crate::hevc_av1::tests::picture_parameter_set(),
            crate::hevc_av1::tests::supplemental_information(),
        ])
    }

    /// A fixture AV1 stream: a sequence header and the content light level.
    fn av1_stream() -> Vec<u8> {
        let mut stream = crate::hevc_av1::tests::av1_sequence_header();
        stream.extend_from_slice(&crate::hevc_av1::tests::av1_metadata());
        stream
    }

    /// A one second, 48 kHz, mono wave file with a tone at half scale.
    fn tone_wave(dir: &Path) -> PathBuf {
        let path = dir.join("tone.wav");
        let rate = 48_000u32;
        let samples: Vec<f32> = (0..rate)
            .map(|i| {
                let phase = 2.0 * std::f64::consts::PI * 1_000.0 * f64::from(i) / f64::from(rate);
                (phase.sin() as f32) * 0.5
            })
            .collect();
        let track = Soundtrack::new(rate, 1, samples);
        write_wave(&path, &track, WaveFormat::Pcm16).expect("the wave is written");
        path
    }

    /// A generated MPEG-2 clip of six small pictures.
    fn scene_clip(dir: &Path) -> PathBuf {
        let path = dir.join("scene.m2v");
        let clip = generate_mpeg2_clip(&Mpeg2ClipSpec {
            width: 64,
            height: 48,
            aspect: VideoAspect::Ratio4x3,
            frame_count: 6,
            telecined: false,
            letterboxed: false,
            luma_level: 128,
        });
        std::fs::write(&path, &clip).expect("the clip is written");
        path
    }

    /// A synthetic disc folder with a title index, one playlist, one clip
    /// information file and one elementary stream.
    fn bdmv_fixture(dir: &Path) -> PathBuf {
        let bdmv = dir.join("BDMV");
        std::fs::create_dir_all(bdmv.join("PLAYLIST")).expect("PLAYLIST");
        std::fs::create_dir_all(bdmv.join("CLIPINF")).expect("CLIPINF");
        std::fs::create_dir_all(bdmv.join("STREAM")).expect("STREAM");
        std::fs::write(bdmv.join("index.bdmv"), title_index_bytes()).expect("index");

        let streams = fixture_streams();
        let table = stream_table(&streams);
        let items = vec![play_item("00800", &[], 0, 90_000, 0, 0, &table)];
        let marks = vec![chapter_mark(1, 0, 45_000, 0x1011)];
        std::fs::write(
            bdmv.join("PLAYLIST").join("00800.mpls"),
            playlist_bytes(&items, &[], &marks),
        )
        .expect("playlist");
        std::fs::write(
            bdmv.join("CLIPINF").join("00800.clpi"),
            clip_info_bytes(
                &[
                    (0x1011, 0x1b, "eng"),
                    (0x1100, 0x81, "eng"),
                    (0x1200, 0x90, "eng"),
                ],
                &[(1, 0x1011, 45_000, 45_000)],
            ),
        )
        .expect("clip information");
        std::fs::write(
            bdmv.join("STREAM").join("00800.m2ts"),
            vec![0x47u8; 188 * 8],
        )
        .expect("stream");
        dir.to_path_buf()
    }

    // -- drive health ---------------------------------------------------------

    #[test]
    fn the_drive_health_command_measures_a_clean_file() {
        let dir = scratch("drive-health");
        let path = clean_file(&dir, "clean.bin", 150, 100);
        let target = text(&path);

        let answer = ok(drive_health_operation(&json!({ "path": target.clone() })));
        assert_eq!(answer["path"], json!(target));
        assert_eq!(answer["sectors"], json!(151));
        assert_eq!(answer["size"], json!(150 * SECTOR_BYTES as u64 + 100));
        assert_eq!(answer["condition"], json!("sound"));

        let retries = &answer["retries"];
        assert_eq!(retries["reads"], json!(151));
        assert_eq!(retries["sectors_read"], json!(151));
        assert_eq!(retries["sectors_failed"], json!(0));
        assert_eq!(retries["sectors_retried"], json!(0));
        assert_eq!(retries["first_pass_reads"], json!(151));
        assert_eq!(retries["retried_reads"], json!(0));
        assert_eq!(retries["failed_reads"], json!(0));
        assert_eq!(retries["retries"], json!(0));
        assert_eq!(retries["max_attempts"], json!(1));
        assert_eq!(retries["worst_sector"], json!(0));
        assert_eq!(retries["attempts"], json!([[1, 151]]));
        assert_eq!(retries["retry_permille"], json!(0));
        assert_eq!(retries["failure_permille"], json!(0));

        let rate = &answer["rate"];
        assert_eq!(rate["samples"], json!(1));
        assert_eq!(rate["total_sectors"], json!(151));
        assert!(rate["total_micros"].as_u64().expect("micros") >= 151);
        assert_eq!(rate["jitter_milli"], json!(0));
        assert_eq!(rate["jitter_permille"], json!(0));
        assert_eq!(rate["slowdown_permille"], json!(0));
        let slowest = &rate["slowest"];
        assert_eq!(slowest["sector"], json!(0));
        assert_eq!(slowest["sectors"], json!(151));
        assert!(slowest["elapsed_micros"].as_u64().expect("micros") >= 151);

        assert_eq!(answer["gaps"]["gaps"], json!([]));
        assert_eq!(answer["gaps"]["total_failed_sectors"], json!(0));
        assert_eq!(answer["gaps"]["longest"], json!(null));

        assert!(answer["heatmap"]["bins"].is_array());
        assert!(answer["advice"].is_array());
        assert!(!answer["report"].as_str().expect("report").is_empty());

        // The analysis repeats exactly; only the measured durations move.
        let again = ok(drive_health_operation(&json!({ "path": target })));
        assert_eq!(again["condition"], answer["condition"]);
        assert_eq!(again["retries"], answer["retries"]);
        assert_eq!(again["gaps"], answer["gaps"]);
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn the_drive_health_command_answers_an_empty_file() {
        let dir = scratch("drive-health-empty");
        let path = dir.join("empty.bin");
        std::fs::write(&path, []).expect("the file is written");
        let report = dir.join("empty-report.txt");

        let err = drive_health_operation(&json!({
            "path": path.display().to_string(),
            "report": report.display().to_string(),
        }))
        .expect_err("an empty file must not succeed as sound");
        assert!(err.contains("unavailable"), "{err}");
        assert!(err.contains("empty"), "{err}");
        let written = std::fs::read_to_string(&report).expect("the report is written");
        assert!(written.contains("condition: unavailable"), "{written}");
        assert!(!written.contains("condition: sound"), "{written}");
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn the_drive_health_command_reads_its_request() {
        let dir = scratch("drive-health-missing");
        failure(
            drive_health_operation(&json!({"path": dir.join("gone.bin")})),
            "gone.bin",
        );
        failure(
            drive_health_operation(&json!({"attempts": 0})),
            "at least one attempt",
        );
        failure(
            drive_health_operation(&json!({"path": 7})),
            "path names a path",
        );
        failure(
            drive_health_operation(&json!({"bogus_field": 1})),
            "unknown field",
        );
        // Attempts above 255 must be accepted without an artificial u8 cap.
        let sample = dir.join("wide.bin");
        std::fs::write(&sample, vec![1u8; SECTOR_BYTES]).expect("sample");
        let ok_wide = ok(drive_health_operation(&json!({
            "path": sample.display().to_string(),
            "attempts": 300,
        })));
        assert_eq!(ok_wide["condition"], json!("sound"));
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn the_drive_health_command_writes_its_report() {
        let dir = scratch("drive-health-report");
        let source = dir.join("disc.bin");
        std::fs::write(&source, vec![0u8; 4096]).expect("the file");
        let report = dir.join("report.txt");
        ok(drive_health_operation(&json!({
            "path": source.display().to_string(),
            "report": report.display().to_string(),
        })));
        let written = std::fs::read_to_string(&report).expect("the report");
        assert!(written.contains("drive health"), "{}", written);
        std::fs::remove_dir_all(&dir).ok();
    }

    // -- verified delivery ----------------------------------------------------

    #[test]
    fn the_verify_delivery_command_delivers_and_proves_the_copy() {
        let _env_read = crate::overrides::test_env_read_lock();
        let dir = scratch("verify-delivery");
        let bytes: Vec<u8> = (0..5_000u32).map(|i| (i % 251) as u8).collect();
        let source = dir.join("clip.bin");
        std::fs::write(&source, &bytes).expect("the source is written");
        let dest = dir.join("dest");
        std::fs::create_dir_all(&dest).expect("the destination");

        let answer = ok(verify_delivery(&[text(&source), text(&dest)]));
        assert_eq!(answer["verified"], json!(true));
        assert_eq!(answer["size"], json!(5_000));
        assert_eq!(answer["kind"], json!("local"));
        assert_eq!(answer["network_root"], json!(null));
        assert_eq!(answer["chunks"], json!(1));
        assert_eq!(answer["attempts"], json!(1));
        assert_eq!(answer["resumed"], json!(false));
        assert!(!answer["job"].as_str().expect("job").is_empty());
        // The digest is the SHA-256 of the source, computed here independently.
        assert_eq!(answer["digest"], json!(sha256_hex(&bytes)));
        assert_eq!(answer["source"], json!(text(&source)));
        assert_eq!(answer["destination"], json!(text(&dest.join("clip.bin"))));

        // The delivered copy carries the source bytes.
        assert_eq!(std::fs::read(dest.join("clip.bin")).expect("read"), bytes);

        // A named file lands under the name given.
        let answer = ok(verify_delivery(&[
            text(&source),
            text(&dest),
            "renamed.bin".to_string(),
        ]));
        assert_eq!(
            answer["destination"],
            json!(text(&dest.join("renamed.bin")))
        );
        assert_eq!(
            std::fs::read(dest.join("renamed.bin")).expect("read"),
            bytes
        );

        // The arguments are named when they are missing.
        failure(verify_delivery(&[]), "--verify-delivery");
        failure(verify_delivery(&[text(&source)]), "--verify-delivery");

        // A missing source and a missing destination are reported.
        fails(verify_delivery(&[text(&dir.join("gone.bin")), text(&dest)]));
        failure(
            verify_delivery(&[text(&source), text(&dir.join("no-such-dest"))]),
            "destination folder",
        );
        std::fs::remove_dir_all(&dir).ok();
    }

    // -- disc fingerprint -----------------------------------------------------

    #[test]
    fn the_disc_fingerprint_command_reads_a_dvd() {
        let dir = dvd_fixture(&scratch("disc-fingerprint"));
        let root = text(&dir);

        let answer = ok(disc_fingerprint(&[root.clone(), "TEST DISC".to_string()]));
        let identity = answer["identity"].as_str().expect("identity").to_string();
        assert_eq!(identity.len(), 64);
        assert!(identity.chars().all(|c| c.is_ascii_hexdigit()));
        assert_eq!(answer["volume_label"], json!("TEST DISC"));
        // The evidence is the measurement the identity was computed from.
        assert_eq!(answer["evidence"]["volume_label"], json!("TEST DISC"));
        assert!(answer["evidence"]["titles"].is_array());

        // A generic label states no title.
        let answer = ok(disc_fingerprint(&[root.clone(), "DISC".to_string()]));
        assert_eq!(answer["title"], json!(null));

        // The identity is a function of the disc and the label alone: the
        // same call twice gives the same identity, a different label a
        // different one.
        let again = ok(disc_fingerprint(&[root.clone(), "TEST DISC".to_string()]));
        assert_eq!(again["identity"], json!(identity));
        let other = ok(disc_fingerprint(&[root.clone(), "OTHER".to_string()]));
        assert_ne!(other["identity"], json!(identity));

        // A movie label gives a movie title.
        let answer = ok(disc_fingerprint(&[
            root.clone(),
            "The Italian Job (2003)".to_string(),
        ]));
        let title = &answer["title"];
        assert_eq!(title["kind"], json!("movie"));
        assert_eq!(title["name"], json!("The Italian Job"));
        assert_eq!(title["year"], json!(2003));

        // An episode label gives an episode title.
        let answer = ok(disc_fingerprint(&[
            root.clone(),
            "THE SHOW S02E05 PILOT".to_string(),
        ]));
        let title = &answer["title"];
        assert_eq!(title["kind"], json!("episode"));
        assert_eq!(title["show"], json!("The Show"));
        assert_eq!(title["season"], json!(2));
        assert_eq!(title["episode"], json!(5));
        assert_eq!(title["episode_title"], json!("Pilot"));
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn the_disc_fingerprint_command_names_its_arguments() {
        failure(
            disc_fingerprint(&[]),
            "--disc-fingerprint ROOT [VOLUME-LABEL]",
        );
        let bare = scratch("disc-fingerprint-bare");
        failure(
            disc_fingerprint(&[text(&bare), String::new()]),
            "VIDEO_TS.IFO",
        );
        std::fs::remove_dir_all(&bare).ok();
    }

    // -- restoration presets ---------------------------------------------------

    #[test]
    fn the_preset_list_command_lists_the_catalog() {
        let answer = ok(preset_list(&[]));
        assert_eq!(answer["count"], json!(7));
        let presets = answer["presets"].as_array().expect("presets");
        assert_eq!(presets.len(), 7);
        let ids: Vec<&str> = presets
            .iter()
            .map(|preset| preset["id"].as_str().expect("id"))
            .collect();
        assert_eq!(
            ids,
            vec![
                "dvd-480-to-1080",
                "dvd-480-to-2160",
                "hd-1080-to-2160",
                "uhd-8k-ready",
                "tape-interlaced",
                "film-grain",
                "animation",
            ]
        );
        for preset in presets {
            assert!(!preset["label"].as_str().expect("label").is_empty());
            assert!(!preset["description"]
                .as_str()
                .expect("description")
                .is_empty());
            assert!(!preset["class"].as_str().expect("class").is_empty());
            assert!(preset["source_height"].is_number());
            assert!(preset["default_height"].is_number());
            assert!(preset["max_height"].is_number());
        }
    }

    #[test]
    fn the_preset_list_command_answers_one_preset_by_identifier() {
        let answer = ok(preset_list(&["dvd-480-to-1080".to_string()]));
        assert_eq!(answer["id"], json!("dvd-480-to-1080"));
        assert!(answer["label"].as_str().expect("label").len() > 0);
        failure(
            preset_list(&["no-such-preset".to_string()]),
            "unknown preset 'no-such-preset'",
        );
    }

    // -- video bitstream inspection --------------------------------------------

    #[test]
    fn the_hevc_av1_inspect_command_reads_an_hevc_stream() {
        let dir = scratch("hevc-av1-inspect");
        let path = dir.join("clip.hevc");
        std::fs::write(&path, hevc_stream()).expect("the stream is written");

        let answer = ok(hevc_av1_inspect(&[text(&path)]));
        assert_eq!(answer["codec"], json!("hevc"));
        assert_eq!(answer["units"], json!(4));
        assert_eq!(
            answer["unit_types"],
            json!([
                crate::hevc_av1::VIDEO_PARAMETER_SET,
                crate::hevc_av1::SEQUENCE_PARAMETER_SET,
                crate::hevc_av1::PICTURE_PARAMETER_SET,
                crate::hevc_av1::PREFIX_SUPPLEMENTAL_INFORMATION,
            ])
        );

        let vps = &answer["video_parameter_set"];
        assert_eq!(vps["max_sub_layers"], json!(1));
        assert_eq!(vps["profile"], json!("main-10"));
        assert_eq!(vps["level"], json!("5.1"));

        let sps = &answer["sequence_parameter_set"];
        assert_eq!(sps["width"], json!(1920));
        assert_eq!(sps["height"], json!(1080));
        assert_eq!(sps["coded_width"], json!(1920));
        assert_eq!(sps["coded_height"], json!(1080));
        assert_eq!(sps["bit_depth_luma"], json!(10));
        assert_eq!(sps["bit_depth_chroma"], json!(10));
        assert_eq!(sps["colour"]["primaries"], json!(9));

        let pps = &answer["picture_parameter_set"];
        assert_eq!(pps["init_qp_minus26"], json!(-5));

        let hdr = &answer["high_dynamic_range"];
        assert_eq!(hdr["max_content_light_level"], json!(1000));
        assert_eq!(hdr["max_frame_average_light_level"], json!(400));
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn the_hevc_av1_inspect_command_reads_an_av1_stream() {
        let dir = scratch("hevc-av1-inspect-av1");
        let path = dir.join("clip.obu");
        std::fs::write(&path, av1_stream()).expect("the stream is written");

        let answer = ok(hevc_av1_inspect(&[text(&path)]));
        assert_eq!(answer["codec"], json!("av1"));
        assert_eq!(answer["units"], json!(2));
        assert_eq!(
            answer["unit_types"],
            json!([
                crate::hevc_av1::OBU_SEQUENCE_HEADER,
                crate::hevc_av1::OBU_METADATA
            ])
        );

        let header = &answer["sequence_header"];
        assert_eq!(header["profile"], json!(0));
        assert_eq!(header["profile_name"], json!("main"));
        assert_eq!(header["level_index"], json!(8));
        assert_eq!(header["level"], json!("4.0"));
        assert_eq!(header["bit_depth"], json!(10));
        assert_eq!(header["width"], json!(1920));
        assert_eq!(header["height"], json!(1080));
        assert_eq!(header["frame_rate"]["numerator"], json!(60_000));
        assert_eq!(header["frame_rate"]["denominator"], json!(2_002));
        assert_eq!(header["colour"]["primaries"], json!(9));

        let hdr = &answer["high_dynamic_range"];
        assert_eq!(hdr["max_content_light_level"], json!(1000));
        assert_eq!(hdr["max_frame_average_light_level"], json!(400));
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn the_hevc_av1_inspect_command_names_its_arguments() {
        failure(hevc_av1_inspect(&[]), "--hevc-av1-inspect FILE");
        let dir = scratch("hevc-av1-inspect-empty");
        let empty = dir.join("empty.bin");
        std::fs::write(&empty, []).expect("the file is written");
        failure(hevc_av1_inspect(&[text(&empty)]), "carries no picture data");
        let junk = dir.join("junk.bin");
        std::fs::write(&junk, b"just some text").expect("the file is written");
        fails(hevc_av1_inspect(&[text(&junk)]));
        std::fs::remove_dir_all(&dir).ok();
    }

    // -- audio master check ----------------------------------------------------

    #[test]
    fn the_audio_master_check_command_measures_a_wave() {
        let dir = scratch("audio-master-check");
        let path = tone_wave(&dir);
        let target = text(&path);

        let answer = ok(audio_master_check(&[target.clone()]));
        assert_eq!(answer["path"], json!(target));
        assert_eq!(answer["sample_rate"], json!(48_000));
        assert_eq!(answer["channels"], json!(1));
        assert_eq!(answer["frames"], json!(48_000));
        let seconds = answer["seconds"].as_f64().expect("seconds");
        assert!((seconds - 1.0).abs() < 0.001, "seconds {seconds}");

        // A tone at half scale peaks at about -6 dB below full scale.
        let loudness = &answer["loudness"];
        let peak = loudness["sample_peak"].as_f64().expect("sample_peak");
        assert!((peak + 6.02).abs() < 0.05, "sample_peak {peak}");
        assert!(loudness["max_true_peak"].as_f64().expect("true peak") < 0.0);
        assert!(loudness["relative_gate"].as_f64().expect("gate") < 0.0);

        // The measurement is a function of the file alone: it repeats exactly.
        let again = audio_master_check(&[target.clone()]).expect("the measurement repeats");
        assert_eq!(again, answer.to_string());
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn the_audio_master_check_command_names_its_arguments() {
        failure(audio_master_check(&[]), "--audio-master-check FILE");
        let dir = scratch("audio-master-check-missing");
        failure(
            audio_master_check(&[text(&dir.join("gone.wav"))]),
            "gone.wav",
        );
        let junk = dir.join("junk.wav");
        std::fs::write(&junk, b"not a wave file").expect("the file is written");
        fails(audio_master_check(&[text(&junk)]));
        std::fs::remove_dir_all(&dir).ok();
    }

    // -- batch queue status ------------------------------------------------------

    #[test]
    fn the_batch_queue_status_command_reads_an_empty_checkpoint() {
        let _env_read = crate::overrides::test_env_read_lock();
        let dir = scratch("batch-queue-status");
        let checkpoint = dir.join("queue.json");

        let answer = ok(batch_queue_status(&[text(&checkpoint)]));
        assert_eq!(answer["path"], json!(text(&checkpoint)));
        assert_eq!(answer["paused"], json!(false));
        let counts = &answer["counts"];
        assert_eq!(counts["queued"], json!(0));
        assert_eq!(counts["held"], json!(0));
        assert_eq!(counts["running"], json!(0));
        assert_eq!(counts["waiting"], json!(0));
        assert_eq!(counts["done"], json!(0));
        assert_eq!(counts["failed"], json!(0));
        assert_eq!(counts["total"], json!(0));
        assert_eq!(answer["items"], json!([]));
        assert_eq!(answer["telemetry"]["completed"], json!(0));
        assert_eq!(answer["telemetry"]["failed"], json!(0));
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn the_batch_queue_status_command_reports_enqueued_items() {
        let _env_read = crate::overrides::test_env_read_lock();
        let dir = scratch("batch-queue-status-items");
        let checkpoint = dir.join("queue.json");
        let mut queue = BatchQueue::open(&checkpoint).expect("the queue opens");
        queue
            .enqueue("A disc title", Origin::disc("sr0", "TEST"))
            .expect("the disc item joins");
        let media = dir.join("media.bin");
        std::fs::write(&media, b"x").expect("the file is written");
        queue
            .enqueue("A file title", Origin::file(&media))
            .expect("the file item joins");

        let answer = ok(batch_queue_status(&[text(&checkpoint)]));
        assert_eq!(answer["counts"]["queued"], json!(2));
        assert_eq!(answer["counts"]["total"], json!(2));
        let items = answer["items"].as_array().expect("items");
        assert_eq!(items.len(), 2);
        for item in items {
            assert_eq!(item["phase"], json!("queued"));
            assert!(!item["id"].as_str().expect("id").is_empty());
            assert_eq!(item["attempts"], json!(0));
        }
        let titles: Vec<&str> = items
            .iter()
            .map(|item| item["title"].as_str().expect("title"))
            .collect();
        assert!(titles.contains(&"A disc title"));
        assert!(titles.contains(&"A file title"));
        let kinds: Vec<&str> = items
            .iter()
            .map(|item| item["origin"]["kind"].as_str().expect("kind"))
            .collect();
        assert!(kinds.contains(&"disc"));
        assert!(kinds.contains(&"file"));

        // Without an argument the checkpoint of the data folder is read.
        let default = ok(batch_queue_status(&[]));
        assert_eq!(default["path"], json!(text(&BatchQueue::default_path())));
        std::fs::remove_dir_all(&dir).ok();
    }

    // -- scene quality summary ----------------------------------------------------

    #[test]
    fn the_scene_qc_summary_command_scans_a_generated_clip() {
        let dir = scratch("scene-qc-summary");
        let path = scene_clip(&dir);
        let target = text(&path);

        let answer = ok(scene_qc_summary(&[target.clone()]));
        assert_eq!(answer["source"], json!(target));
        assert_eq!(answer["label"], json!("scene"));
        assert_eq!(answer["frames"], json!(6));
        assert_eq!(answer["size"], json!([64, 48]));
        assert!(!answer["receipt"].as_str().expect("receipt").is_empty());
        assert!(answer["findings"].is_array());
        assert!(answer["scene_starts"].is_array());
        assert!(answer["title_cards"].is_array());
        assert!(
            answer["borders"].is_null() || answer["borders"].is_object(),
            "borders {:#?}",
            answer["borders"]
        );

        // The review repeats exactly.
        let again = scene_qc_summary(&[target]).expect("the review repeats");
        assert_eq!(again, answer.to_string());
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn the_scene_qc_summary_command_names_its_arguments() {
        failure(scene_qc_summary(&[]), "--scene-qc-summary SOURCE");
        let dir = scratch("scene-qc-summary-junk");
        let junk = dir.join("junk.txt");
        std::fs::write(&junk, b"not media").expect("the file is written");
        fails(scene_qc_summary(&[text(&junk)]));
        std::fs::remove_dir_all(&dir).ok();
    }

    // -- disc folder scan ----------------------------------------------------------

    #[test]
    fn the_bdmv_scan_command_reads_a_disc_folder() {
        let dir = bdmv_fixture(&scratch("bdmv-scan"));
        let root = text(&dir);

        let answer = ok(bdmv_scan(&[root.clone()]));
        assert_eq!(answer["path"], json!(text(&dir.join("BDMV"))));

        let index = &answer["index"];
        assert_eq!(index["version"], json!("0200"));
        assert_eq!(index["first_play"]["object_type"], json!(1));
        assert_eq!(index["first_play"]["playback_type"], json!(1));
        assert_eq!(index["first_play"]["playlist_ref"], json!(800));
        assert_eq!(index["first_play"]["names_playlist"], json!(true));
        assert_eq!(index["top_menu"]["object_type"], json!(2));
        assert_eq!(index["top_menu"]["name"], json!("TITLE"));
        assert_eq!(index["top_menu"]["names_playlist"], json!(false));
        let titles = index["titles"].as_array().expect("titles");
        assert_eq!(titles.len(), 2);
        assert_eq!(titles[0]["playlist_ref"], json!(800));
        assert_eq!(titles[1]["playlist_ref"], json!(801));

        let playlists = answer["playlists"].as_array().expect("playlists");
        assert_eq!(playlists.len(), 1);
        let playlist = &playlists[0];
        assert_eq!(playlist["name"], json!("00800.mpls"));
        assert!(playlist["bytes"].as_u64().expect("bytes") > 0);
        assert_eq!(playlist["playback_count"], json!(0));
        assert_eq!(playlist["duration_seconds"], json!(2));
        assert_eq!(playlist["play_items"], json!(1));
        assert_eq!(playlist["marks"], json!(1));
        assert_eq!(playlist["clips"], json!([{"clip_id": "00800"}]));

        let clips = answer["clip_infos"].as_array().expect("clip information");
        assert_eq!(clips.len(), 1);
        let clip = &clips[0];
        assert_eq!(clip["name"], json!("00800.clpi"));
        assert!(clip["bytes"].as_u64().expect("bytes") > 0);
        assert_eq!(clip["clip_stream_type"], json!(1));
        assert_eq!(clip["application_type"], json!(1));
        assert_eq!(clip["source_packets"], json!(1_200));
        assert_eq!(clip["duration_seconds"], json!(4));

        let streams = answer["streams"].as_array().expect("streams");
        assert_eq!(streams.len(), 1);
        assert_eq!(streams[0]["name"], json!("00800.m2ts"));
        assert_eq!(streams[0]["bytes"], json!(188 * 8));
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn the_bdmv_scan_command_names_its_arguments() {
        failure(bdmv_scan(&[]), "--bdmv-scan ROOT");
        let bare = scratch("bdmv-scan-bare");
        failure(bdmv_scan(&[text(&bare)]), "PLAYLIST");
        std::fs::remove_dir_all(&bare).ok();
    }

    // -- command line wiring --------------------------------------------------------

    /// One argument vector for the command line.
    fn argv(words: &[&str]) -> Vec<String> {
        words.iter().map(|word| word.to_string()).collect()
    }

    #[test]
    fn the_command_line_wires_every_engine_command() {
        let dir = scratch("command-wiring");

        // --drive-health reads a file as a drive session.
        let file = clean_file(&dir, "wired.bin", 4, 100);
        let answer = ok(crate::command::cli(&argv(&[
            "prog",
            "--drive-health",
            &text(&file),
        ])));
        assert_eq!(answer["sectors"], json!(5));

        // --verify-delivery delivers and proves the copy.
        let bytes: Vec<u8> = (0..900u32).map(|i| (i % 199) as u8).collect();
        let source = dir.join("payload.bin");
        std::fs::write(&source, &bytes).expect("the source is written");
        let dest = dir.join("dest");
        std::fs::create_dir_all(&dest).expect("the destination");
        let answer = ok(crate::command::cli(&argv(&[
            "prog",
            "--verify-delivery",
            &text(&source),
            &text(&dest),
        ])));
        assert_eq!(answer["verified"], json!(true));
        assert_eq!(answer["digest"], json!(sha256_hex(&bytes)));

        // --disc-fingerprint reads a synthetic DVD.
        let dvd = dvd_fixture(&dir.join("dvd"));
        let answer = ok(crate::command::cli(&argv(&[
            "prog",
            "--disc-fingerprint",
            &text(&dvd),
            "TEST DISC",
        ])));
        assert_eq!(answer["identity"].as_str().expect("identity").len(), 64);
        assert_eq!(answer["volume_label"], json!("TEST DISC"));

        // --preset-list answers the catalog.
        let answer = ok(crate::command::cli(&argv(&["prog", "--preset-list"])));
        assert_eq!(answer["count"], json!(7));

        // --hevc-av1-inspect reads both bitstream kinds.
        let hevc = dir.join("wired.hevc");
        std::fs::write(&hevc, hevc_stream()).expect("the stream is written");
        let answer = ok(crate::command::cli(&argv(&[
            "prog",
            "--hevc-av1-inspect",
            &text(&hevc),
        ])));
        assert_eq!(answer["codec"], json!("hevc"));
        let av1 = dir.join("wired.obu");
        std::fs::write(&av1, av1_stream()).expect("the stream is written");
        let answer = ok(crate::command::cli(&argv(&[
            "prog",
            "--hevc-av1-inspect",
            &text(&av1),
        ])));
        assert_eq!(answer["codec"], json!("av1"));

        // --audio-master-check measures a wave file.
        let wave = tone_wave(&dir);
        let answer = ok(crate::command::cli(&argv(&[
            "prog",
            "--audio-master-check",
            &text(&wave),
        ])));
        assert_eq!(answer["sample_rate"], json!(48_000));

        // --batch-queue-status reads a checkpoint.
        let checkpoint = dir.join("wired-queue.json");
        let answer = ok(crate::command::cli(&argv(&[
            "prog",
            "--batch-queue-status",
            &text(&checkpoint),
        ])));
        assert_eq!(answer["counts"]["total"], json!(0));

        // --scene-qc-summary scans a generated clip.
        let clip = scene_clip(&dir);
        let answer = ok(crate::command::cli(&argv(&[
            "prog",
            "--scene-qc-summary",
            &text(&clip),
        ])));
        assert_eq!(answer["frames"], json!(6));
        assert_eq!(answer["size"], json!([64, 48]));

        // --bdmv-scan reads a disc folder.
        let disc = bdmv_fixture(&dir.join("disc"));
        let answer = ok(crate::command::cli(&argv(&[
            "prog",
            "--bdmv-scan",
            &text(&disc),
        ])));
        assert_eq!(answer["index"]["version"], json!("0200"));
        assert_eq!(answer["playlists"].as_array().expect("playlists").len(), 1);

        // The usage still names every engine command.
        let fault =
            crate::command::cli(&argv(&["prog", "--no-such-flag"])).expect_err("unknown flag");
        for command in [
            "--drive-health",
            "--verify-delivery",
            "--disc-fingerprint",
            "--preset-list",
            "--hevc-av1-inspect",
            "--audio-master-check",
            "--batch-queue-status",
            "--scene-qc-summary",
            "--content-match",
            "--detail-reconstruct",
            "--grain-analyse",
            "--hdr-dynamic-meta",
            "--hdr-gainmap",
            "--overlay-detect",
            "--quality-guard",
            "--recipe-history",
            "--bdmv-scan",
        ] {
            assert!(fault.contains(command), "the usage names {command}");
        }
        std::fs::remove_dir_all(&dir).ok();
    }

    // -- the picture engines --------------------------------------------------

    /// A second copy of a generated clip, under its own name.
    fn second_copy(dir: &Path, clip: &Path) -> PathBuf {
        let copy = dir.join("copy.m2v");
        std::fs::write(&copy, std::fs::read(clip).expect("the clip")).expect("the copy");
        copy
    }

    #[test]
    fn the_grain_engine_measures_a_source_and_answers_with_its_settings() {
        let dir = scratch("grain-analyse");
        let clip = scene_clip(&dir);
        let answer = ok(grain_analyse(&[text(&clip)]));
        assert_eq!(answer["source"], json!(file_name(&clip)));
        assert_eq!(answer["pictures"], json!(6));
        // The settings the measurement reports are the ones a delivery is
        // given, so a source is measured against what it would be treated with.
        assert!(
            answer["settings"]["deband_max_step"]
                .as_f64()
                .unwrap_or(0.0)
                > 0.0
        );
        assert!(
            answer["settings"]["dither_matrix_side"]
                .as_u64()
                .unwrap_or(0)
                >= 2
        );
        let measured = answer["measured"]
            .as_array()
            .expect("every picture is measured");
        assert_eq!(measured.len(), 6);
        assert!(measured[0]["samples"].as_u64().unwrap_or(0) > 0);

        // The arguments are named when they are missing.
        failure(grain_analyse(&[]), "--grain-analyse SOURCE");
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn the_content_engine_groups_the_copies_of_one_source() {
        let dir = scratch("content-match");
        let clip = scene_clip(&dir);
        let copy = second_copy(&dir, &clip);

        let answer = ok(content_match(&[text(&clip), text(&copy)]));
        assert_eq!(
            answer["sources"],
            json!([file_name(&clip), file_name(&copy)])
        );
        assert_eq!(
            answer["recordings"].as_array().expect("recordings").len(),
            2
        );
        let groups = answer["copies"]["groups"]
            .as_array()
            .expect("the copies are grouped");
        assert!(
            !groups.is_empty(),
            "the two copies of one source are grouped together"
        );

        // The arguments are named when they are missing.
        failure(content_match(&[]), "--content-match SOURCE");
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn the_detail_engine_reconstructs_a_picture_from_its_copies() {
        let dir = scratch("detail-reconstruct");
        let clip = scene_clip(&dir);
        let copy = second_copy(&dir, &clip);

        let answer = ok(detail_reconstruct(&[text(&clip), text(&copy)]));
        assert_eq!(
            answer["sources"],
            json!([file_name(&clip), file_name(&copy)])
        );
        let pictures = answer["pictures"].as_array().expect("pictures");
        assert_eq!(pictures.len(), 6);
        assert_eq!(pictures[0]["copies"], json!(2));
        assert!(pictures[0]["fidelity"]["pixels"].as_u64().unwrap_or(0) > 0);

        // The arguments are named when they are missing.
        failure(detail_reconstruct(&[]), "--detail-reconstruct SOURCE");
        failure(
            detail_reconstruct(&[text(&clip)]),
            "--detail-reconstruct SOURCE",
        );
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn the_high_dynamic_range_engine_reads_the_light_a_source_carries() {
        let dir = scratch("hdr-light");
        let clip = scene_clip(&dir);
        let answer = ok(hdr_dynamic_meta(&[text(&clip)]));
        assert_eq!(answer["source"], json!(file_name(&clip)));
        assert_eq!(answer["pictures"], json!(6));
        assert!(answer["max_content_light_level"].as_f64().unwrap_or(0.0) > 0.0);
        assert!(answer["percentiles"]["p50"].as_f64().unwrap_or(-1.0) >= 0.0);
        assert_eq!(
            answer["frames"]
                .as_array()
                .expect("a curve per picture")
                .len(),
            6
        );

        failure(hdr_dynamic_meta(&[]), "--hdr-dynamic-meta SOURCE");
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn the_overlay_engine_reports_what_a_source_holds_still() {
        let dir = scratch("overlay-detect");
        let clip = scene_clip(&dir);
        let answer = ok(overlay_detect(&[text(&clip)]));
        assert_eq!(answer["source"], json!(file_name(&clip)));
        assert_eq!(answer["pictures"], json!(6));
        assert_eq!(answer["geometry"]["width"], json!(64));
        assert!(answer["regions"].is_array());

        // One picture cannot say what holds still, and the command says so.
        let one = dir.join("one.m2v");
        let spec = Mpeg2ClipSpec {
            width: 64,
            height: 48,
            aspect: VideoAspect::Ratio4x3,
            frame_count: 1,
            telecined: false,
            letterboxed: false,
            luma_level: 128,
        };
        std::fs::write(&one, generate_mpeg2_clip(&spec)).expect("the clip");
        failure(overlay_detect(&[text(&one)]), "at least two pictures");

        failure(overlay_detect(&[]), "--overlay-detect SOURCE");
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn the_quality_guard_measures_a_delivery_against_its_source() {
        let dir = scratch("quality-guard");
        let clip = scene_clip(&dir);
        let delivered = dir.join("delivered.mp4");
        let mut progress = |_fraction: f32| Ok(());
        let mut request = crate::media_pipeline::EncodeRequest {
            source: &clip,
            output: &delivered,
            height: 0,
            bitrate_kbps: 600,
            tags: crate::media_pipeline::MediaTags::default(),
            chapters: Vec::new(),
            cleanup: crate::media_pipeline::cleanup::Cleanup::default(),
            target: None,
            neural: None,
            reframe: None,
            picture_hook: None,
            deinterlace: None,
            resampler: crate::media_pipeline::scale::Resampler::Bicubic,
            frame_rate: None,
            detail: false,
            grain: None,
            audio_stream: None,
            audio_out: None,
            pad: None,
            progress: &mut progress,
        };
        crate::media_pipeline::encode(&mut request).expect("the delivery is encoded");

        let answer = ok(quality_guard(&[text(&clip), text(&delivered)]));
        assert_eq!(answer["source"], json!(file_name(&clip)));
        assert_eq!(answer["delivered"], json!(file_name(&delivered)));
        assert!(answer["measurement"]["psnr_db"].as_f64().unwrap_or(0.0) > 0.0);
        assert_eq!(answer["target"]["psnr_db"], json!(38.0));
        assert!(answer["meets"].is_boolean());
        assert!(answer["shortfalls"].is_array());

        failure(quality_guard(&[]), "--quality-guard SOURCE DELIVERED");
        failure(
            quality_guard(&[text(&clip)]),
            "--quality-guard SOURCE DELIVERED",
        );
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn the_recipe_history_warms_a_job_from_what_the_product_has_learned() {
        let dir = scratch("recipe-history");
        let clip = scene_clip(&dir);
        let history = dir.join("history.json");
        crate::recipe_history::RecipeHistory::default()
            .save(&history)
            .expect("the history is started");

        // A history that holds no record grounds its suggestion on the
        // baseline of the product rather than on a record.
        let answer = ok(recipe_history(&[
            "--warm-start".to_string(),
            text(&clip),
            text(&history),
        ]));
        assert_eq!(answer["source"], json!(file_name(&clip)));
        assert_eq!(answer["basis"], json!("product baseline"));
        assert!(answer["recipe"]["height"].as_u64().unwrap_or(0) > 0);

        // The inspection answers with what the history holds.
        let inspected = ok(recipe_history(&[text(&history)]));
        assert_eq!(inspected["records"], json!(0));
        assert!(inspected["class_list"].is_array());

        // The two shapes are told apart by their arguments, and a shape that
        // is neither is named rather than guessed at.
        failure(recipe_history(&[]), "--recipe-history");
        failure(
            recipe_history(&["--warm-start".to_string(), text(&clip)]),
            "--recipe-history",
        );
        failure(
            recipe_history(&[text(&clip), text(&history), text(&history)]),
            "--recipe-history",
        );
        std::fs::remove_dir_all(&dir).ok();
    }

    /// The operations audit found the first-frame preview ignoring the time
    /// range: a clip whose range starts after its first frame previewed a
    /// reduced frame while the clip run left that frame untouched. The
    /// preview entry the operations panel drives must show exactly what the
    /// run writes, and a still - which carries no timeline - must stay
    /// reduced in full.
    #[test]
    fn the_posterize_preview_honors_the_clip_range() {
        let _lock = crate::overrides::test_env_lock();
        let dir = scratch("posterize-preview-range");
        let still = dir.join("still.ppm");
        let mut data = b"P6\n64 16\n255\n".to_vec();
        for y in 0..16u8 {
            for x in 0..64u8 {
                data.extend_from_slice(&[x * 4, y * 16, 128]);
            }
        }
        std::fs::write(&still, data).unwrap();
        let clip = dir.join("clip.mp4");
        let footage = crate::footage::Clip {
            width: 64,
            height: 16,
            fps: (25, 1),
            audio: Vec::new(),
            frames: (0..4)
                .map(|t| {
                    (0..64 * 16 * 3)
                        .map(|i| ((i / 3 + t * 29) % 256) as u8)
                        .collect()
                })
                .collect(),
        };
        crate::footage::write(&clip, &footage, 500).unwrap();

        // A clip whose range starts after its first frame previews that
        // frame exactly as the clip run leaves it: untouched.
        let preview = posterize_preview(&json!({
            "source": clip,
            "levels": 2,
            "dither": "none",
            "start_seconds": 0.08
        }))
        .expect("the preview reads the clip");
        assert_eq!(
            preview.before, preview.after,
            "a clip starting after the first frame previews it unchanged"
        );

        // The same clip with the range covering the first frame previews
        // the reduction the run applies.
        let preview = posterize_preview(&json!({
            "source": clip,
            "levels": 2,
            "dither": "none"
        }))
        .expect("the preview reads the clip");
        assert_ne!(
            preview.before, preview.after,
            "a clip whose range covers the first frame previews the reduction"
        );

        // A still carries no timeline: it is reduced in full even when a
        // range that belongs to clips is present.
        let preview = posterize_preview(&json!({
            "source": still,
            "levels": 2,
            "dither": "none",
            "start_seconds": 1.0
        }))
        .expect("the preview reads the still");
        assert_ne!(
            preview.before, preview.after,
            "a still is reduced in full regardless of any range"
        );
        std::fs::remove_dir_all(&dir).ok();
    }
}

pub fn help() -> String {
    let mut lines = String::from(
        "Disc Library\n\
         --drives | --scan ROOT | --probe FILE | --import SOURCE MOVIES\n\
         --convert INPUT OUTPUT [--memory-budget-mode standard|performance|yolo | --yolo] [--lossless] [--height N] [--upscale-mode auto|fast|temporal_ai|deep_ai] [--bit-depth 16|24] [--loudness -16|-23|off] [--audio-restore off|broadcast|tape] [--split-chapters] [--title T] [--artist A] [--album B] [--year Y] [--audio-track N] [--audio-bitrate KBPS] [--format mp4|mkv|mov|flac|wav|m4a|ac3|srt]\n\
         --dvd-nav ROOT | --dvd-nav --menu ROOT OUTPUT.png [selected|activated|plain] [BUTTON] [MILLIS] [TITLE_SET] [MENU]\n\
         --dvd-nav --subpicture PACKET PALETTE OUTPUT\n\
         --dvd-nav '{\"action\":\"play\",\"source\":\"ROOT\",\"output\":\"MOVIE.mp4\",\"title\":1,\"chapter\":0,\"angle\":1,\"audio\":0,\"subtitle\":0}'\n\
         --pipeline SOURCE OUTPUT [PROFILE] [--steps JSON_ARRAY] [--cpu] [--denoise|--no-denoise] [--sharpen|--no-sharpen]\n\
         --upscale INPUT OUTPUT WxH OWxOH [--weights FILE] [--grain-mode off|remove|preserve|synthesize]\n\
         --denoise-grain INPUT OUTPUT WxH off|remove|preserve|synthesize    raw RGBA\n\
         --accel-probe | --accel-bench INPUT --out DIR [--scale N] [--backend auto|cpu|gpu|npu|dsp|gpu:ID|npu:ID]\n\
         --accel-decode INPUT [--out PATH] [--start-frame N] [--max-frames N] [--backend auto|cpu|gpu|npu|dsp|gpu:ID|npu:ID]\n\
         --audio-phaser SOURCE OUTPUT [--stages N] [--rate-hz HZ] [--depth 0..1] [--center-hz HZ] [--feedback GAIN] [--stereo-phase-deg DEG] [--mix 0..1] [--track INDEX] [--bitrate-kbps N] [--workers N] [--resource-mode MODE] [--overwrite]\n\
         --audio-master-check FILE [--loudness LUFS [--ceiling DB] [--dialogue]]\n\
         --audio-bitcrusher [render|preview] JSON    source, output, bit_depth, rate_divisor, downsample_hz, low_bit_mode, bit_op, bit_mask, bit_copy_source, in_gain_db, out_gain_db, smooth, scale, jitter, hp_cutoff_hz, lp_cutoff_hz, dither, seed, mix, track, workers, buffer_frames, resource_mode, bitrate_kbps, hardware, overwrite\n\
         --accelerator auto|npu|gpu|cpu|dsp|gpu:ID|npu:ID [--accel-tile N] [--accel-halo N] [--accel-budget-ms MS]\n\
         --memory-budget-mode standard|performance|yolo | --yolo    Select resource budget mode\n\
         --max-fanout-frames N | --max-buffer-frames N    Configure connected streaming ceilings (0 or --yolo = uncapped)\n\
         --serve [PORT]    JSON-RPC and tools/list at /mcp\n\
         --radio-catalog ACTION [JSON]    discover, import, list, search, add, resolve, favorite, subscribe, refresh, schedule, record, jobs, run_due, cancel, retry (supports --timeout-ms MS and radio.transport_timeout_ms)\n\
         --radio-catalog discover '{\"source\":\"stations\"}'    Uses configured radio.station_directory_url / radio.podcast_directory_url, URLs, or local files\n\
         --studio-remote [PORT] [--max-command-bytes BYTES] [--max-connections COUNT]    Loopback WebSocket JSON-RPC at /studio (0 or --yolo = uncapped)\n\
         --vcam-status    Inspect the program camera API and provider registration\n\
         --vcam-register-machine | --vcam-unregister-machine    Install or remove the adjacent camera provider for the system service\n\
         --studio CONNECTION_FILE METHOD [JSON]    Live actions in a paired studio session\n\
         --studio CONNECTION_FILE studio_camera [JSON]    Read camera status or set enabled, source (program|preview|scene), scene, preview_scene\n\
         --studio CONNECTION_FILE studio_hotkey JSON    Dispatch a configured key stroke\n\
         --studio CONNECTION_FILE stream_start [JSON] | stream_stop    Control streaming independently\n\
         --studio CONNECTION_FILE render_queue JSON    Render queue operation\n\
         --subtitle-search ACTION JSON                Search subtitles or download a chosen match\n\
         --library-playlists JSON                     Local playlists, playback order and M3U8 import/export\n\
         --watch-state ACTION JSON                    Local anonymous Continue Watching and resume state\n\
         --studio CONNECTION_FILE watch_state JSON     Continue Watching and playback resume\n\
         --studio CONNECTION_FILE dvd_remote JSON      DVD or Blu-ray virtual remote\n\
         --studio CONNECTION_FILE dvd_nav JSON         DVD navigation operation\n\
         --studio CONNECTION_FILE preview_viewport JSON    Preview framing and comparison\n\
         --studio CONNECTION_FILE disc_mastering JSON  Optical disc mastering and burn operation\n\
         --studio CONNECTION_FILE autopilot JSON       Automatic workflow operation\n\
         --autopilot [status | propose JSON | accept JSON | execute JSON | plan JSON | undo | FILE | --disc NAME | --capture NAME | --undo]\n\
         --playbook-list | --playbook-run NAME [--var KEY=VALUE]    List or execute capture playbooks\n\
         --hotkey-profile FILE [--save OUT] [--macro-run NAME]      Load a hotkey/macro profile\n\
         --macro-run NAME [--hotkey-profile FILE]                   Run a named studio macro\n\
         --photo-slideshow FOLDER OUTPUT [--soundtrack FILE]       Make a photo movie\n\
         --audio-vibrato SOURCE OUTPUT [--waveform sine|triangle|smoothed_square] [--rate-hz HZ] [--depth-cents CENTS]\n\
             [--phase-deg DEGREES] [--stereo-offset-deg DEGREES] [--fade-in-ms MS] [--mix WET] [--square-smoothing FRACTION]\n\
             [--track NUMBER] [--format FORMAT] [--bitrate-kbps RATE] [--buffer-frames N] [--workers N] [--resource-mode MODE] [--overwrite]\n\
         --organize DIR [--extensions LIST] [--catalog FILE] [--apply]  Organize media files\n\
         --media-version-grouping [scan|list|group|ungroup|prefer|restore] JSON    Library versions by root and members\n\
         --actor-director-tag-search [search|online_search|apply_credits|edit_credits|list_edits|clear_edits|sources|index|reindex] JSON    Search media by actor and director (local default, optional online lookup)\n\
         --library-export [scan|read|export|extract_art|embed_art] JSON    Library metadata and artwork\n\
         --catalog-scan DIR [--extensions LIST] [--catalog FILE]    Scan directory into media-catalog\n\
         --vhs-calibrate INPUT OUTPUT [options]                     Calibrate tape levels, border, and chroma\n\
         --vhs-restore INPUT OUTPUT [options]                       Restore interlaced tape video and audio\n\
         --faded-color-restoration [analyze|restore] JSON           Measure shot colors or restore a movie\n\
         --legacy-intake [--workers N] FILE [FILE ...]              Survey and demux legacy tape/disc files in parallel\n\
         --legacy-intake [probe|inspect|demux|convert|remux] JSON    Inspect packets, extract streams or write a container\n\
         --presets [PRESET_ID WIDTH HEIGHT [TARGET_HEIGHT]]         Catalog or plan restoration presets\n\
         --guided digitize|record [--source PATH] [--directory DIR] [--duration-ms N] (Enter stops live recording)\n\
         --capture-ad-skip-enter-frames N | --capture-ad-skip-resume-frames N    Live ad-skip debounce frame counts (positive whole numbers; override studio.json/GUI)\n\
         --capture-ad-skip-chroma-min|--capture-ad-skip-luma-min|--capture-ad-skip-motion-min|--capture-ad-skip-black-luma-max|--capture-ad-skip-dark-luma-max|--capture-ad-skip-bright-luma-min|--capture-ad-skip-dark-scene-luma-max|--capture-ad-skip-dark-pct-min|--capture-ad-skip-grayscale-chroma-max|--capture-ad-skip-low-sat-chroma-max|--capture-ad-skip-static-motion-max|--capture-ad-skip-audio-gate-dbfs-tenths|--capture-ad-skip-audio-loud-dbfs-tenths|--capture-ad-skip-credits-* N    Live ad-skip classifier thresholds (override studio.json/GUI)\n\
         --studio-transition JSON | --studio-transition-override JSON | --studio-transition-frame JSON\n\
         Scene takes use scene, transition, duration_ms and video.transition_* parameters without the prefix. Frame preview adds from and elapsed_ms.\n\
         --settings-describe | --settings-get KEY | --settings-set KEY=VALUE\n\
         --moved-media-status | --moved-media-scan\n\
         --moved-media-relink ID PATH [--force]    Point a moved, renamed or deleted job source at a replacement\n\
         --moved-media-retry ID | --moved-media-skip ID | --moved-media-remove ID [--delete-file]\n\n\
         Studio operations accept a JSON object with source and output file paths.\n",
    );
    for (name, description, _) in crate::settings_registry::OPERATIONS {
        lines.push_str(&format!(
            "  --{} JSON    {description}\n",
            name.replace('_', "-")
        ));
    }
    lines.push_str(r#"
--ad-breaks auto     '{"source":"recording.mp4"}'
--combing-detection analyze '{"source":"capture.mov","sensitivity":0.7,"min_duration_ms":40,"report":"fields.json"}'
--combing-detection preview '{"source":"capture.mov","output":"review.mp4","region_x":20,"region_y":10,"region_width":600,"region_height":400,"workers":0}'
--silence-splitting analyze  '{"source":"recording.wav","threshold_db":-48,"min_silence_ms":500}'
--silence-splitting split    '{"source":"concert.mp4","output":"tracks","keep_silence_ms":80,"min_segment_ms":1000,"audio_track":1,"workers":0}'
--silence-splitting trim     '{"source":"recording.wav","output":"trimmed.wav","overwrite":false}'
--silence-splitting chapters '{"source":"concert.mp4","output":"chapters.xml"}'
--ad-breaks analyze  '{"source":"show.wav","silence_db":-48}'
--ad-breaks export   '{"source":"show.wav","output":"edit.wav","cuts":[{"start_ms":9000,"end_ms":24000}],"markers":[{"at_ms":26000,"label":"Interview"}]}'
--ad-breaks chapters '{"source":"show.wav","output":"show.chapters.json"}'
--conversion-profiles list
--conversion-profiles save '{"name":"editorial","profile":"edit","overrides":{"codec":"dnxhr_hq"}}'
--convert INPUT OUTPUT --profile edit [--overrides JSON] [--markers JSON] [--reference FILE]
--conversion-profiles export '{"source":"movie.mov","markers":[{"kind":"cut","frame":42,"label":"Take"}]}'
--conversion-profiles export '{"source":"movie.mov","output":"sidecars","export_format":"csv","csv_delimiter":"semicolon"}'
--conversion-profiles export '{"source":"movie.mov","export_format":"edl","export_frame_rate":[30000,1001]}'
--transport-srt listen  '{"bind":"127.0.0.1:9000","output":"received.m2v"}'
--transport-srt send    '{"peer":"127.0.0.1:9000","source":"source.m2v"}'
--transport-srt receive '{"role":"rendezvous","bind":"127.0.0.1:9001","peer":"127.0.0.1:9000","output":"received.m2v"}'
--transport-rist listen '{"profile":"main","bind":"127.0.0.1:1968","output":"received.ts","buffer_ms":200}'
--transport-rist send   '{"profile":"main","peer":"127.0.0.1:1968","source":"source.ts","encryption":"aes256","passphrase":"secret"}'
--transport-rist inspect '{"url":"rist://127.0.0.1:1968?profile=main&buffer=200&encryption=aes256"}'
--time-remap '{"source":"movie.mp4","output":"retimed.mp4","speed_points":[{"at_seconds":0,"speed":1},{"at_seconds":2,"speed":0.5}],"interpolation":"motion"}'
--time-remap '{"source":"track.wav","output":"short.wav","speed":0.5}'
Time remap settings include time_remap.speed, time_remap.direction, time_remap.ramp_shape, time_remap.interpolation, time_remap.refinements, time_remap.search_radius, time_remap.window_radius, time_remap.container, time_remap.video_codec, time_remap.audio_codec, time_remap.rate_control, time_remap.bitrate_kbps, time_remap.max_bitrate_kbps, time_remap.qp, time_remap.crf, time_remap.passes, time_remap.target_fps, time_remap.cfr, time_remap.bit_depth, time_remap.chroma, time_remap.preserve_alpha, time_remap.audio_mode, time_remap.audio_resync, time_remap.audio_sync_offset_ms, time_remap.audio_sync_max_offset_ms, time_remap.audio_resync_horizon_ms, time_remap.audio_bitrate_kbps, time_remap.audio_bit_depth and time_remap.accelerator.
--render-queue render   '{"source":"source.m2v","output":"movie.mp4"}'
--render-queue submit   '{"source":"source.m2v","output":"movie.mp4"}'
--render-queue run
--render-queue watch    '{"directory":"incoming","settle_ms":2000,"presets":[{"name":"video","output_suffix":".mp4"}]}'
--render-queue watch_start '{"directory":"incoming","presets":[{"name":"video","output_suffix":".mp4"}]}'
--render-queue watch_status
--render-queue watch_stop
--render-queue status   '{"id":1}'
--preview-viewport inspect '{"source":"clip.mp4","frame":0}'
--preview-viewport transform '{"source":"clip.mp4","output":"preview.png","width":1280,"height":720,"fit":"fit","resampler":"lanczos"}'
--preview-viewport compare '{"source_a":"before.mp4","source_b":"after.mp4","compare_mode":"split","compare_align":"match_a","split_ratio":0.5}'
--preview-viewport guides '{"width":1920,"height":1080}'
--preview-viewport scopes '{"source":"clip.mp4","frame":0}'
Preview settings: preview_viewport.default_fit_mode, preview_viewport.show_safe_guides, preview_viewport.split_compare_ratio, preview_viewport.zoom_step_percent, preview_viewport.checkerboard_alpha, preview_viewport.resampler, preview_viewport.tone_map, preview_viewport.accelerator, preview_viewport.cache_max_frames, preview_viewport.cache_max_bytes, preview_viewport.decode_chunk_bytes.
--render-queue cancel   '{"id":1}'
--recording-recovery-prompt list
--recording-recovery-prompt recover '{"path":"recording.mp4"}'
--recording-recovery-prompt keep_partial '{"path":"recording.mp4"}'
--recording-recovery-prompt discard '{"path":"recording.mp4"}'
--recording-recovery-prompt restore '{"path":"review/recording.mp4"}'
Recovery settings: recording.recovery_prompt_enabled, recording.recovery_scan_dirs, recording.recovery_review_dir.
--radio-recorder status
--radio-recorder station_add '{"name":"Jazz FM","url":"http://stream.example/jazz","genre":"Jazz"}'
--radio-recorder record_station '{"station_id":"jazz-fm","duration_seconds":30,"output_format":"flac"}'
--radio-recorder schedule_add '{"name":"Morning Jazz","station_id":"jazz-fm","start_utc":"2026-12-27T08:00:00Z","duration_seconds":1800,"recurrence":"daily"}'
--radio-recorder schedule_run_due '{"now_utc":"2026-12-27T08:00:00Z"}'
--radio-song-history status
--radio-song-history record '{"station_id":"jazz-fm","title":"So What","artist":"Miles Davis","duration_seconds":325}'
--radio-song-history list '{"limit":20}'
--radio-song-history search '{"query":"jazz"}'
--radio-song-history export '{"output":"history.json"}'
--radio-song-history save_audio '{"entry_id":1,"audio_path":"recordings/jazz-fm/0001.flac"}'
--radio-song-history prune '{"retention_seconds":604800}'
--radio-song-history filter '{"query":"jazz","workers":4}'
Song history settings: radio_song_history.retention_seconds, radio_song_history.keep_audio, radio_song_history.workers.
--podcast-manager status
--podcast-manager subscribe '{"feed_url":"https://feeds.example/show.xml"}'
--podcast-manager download_episode '{"subscription_id":"show","episode_index":0,"output_format":"source"}'
--podcast-manager schedule_run_due '{"now_utc":"2026-12-27T09:00:00Z"}'
--captions report       '{"source":"captions.srt"}'
--subtitle-search search '{"source":"film.mp4","service":"subtitles.json","title":"Film","year":2024,"language":"en","identity":"prefer","online":false,"workers":0,"resource_mode":"auto","timeout_ms":15000,"max_bytes":0}'
--subtitle-search download '{"source":"film.mp4","service":"subtitles.json","match_id":"english","delivery":"sidecar","output":"film.en.srt","overwrite":false}'
Subtitle service accepts a local catalog or an HTTP(S) URL with online enabled. Use delivery embed for a separate MP4 or MOV with selectable subtitles.
--captions convert      '{"source":"captions.srt","output":"captions.vtt","format":"vtt"}'
--captions conform      '{"source":"captions.srt","output":"captions-25.srt","format":"srt","source_frame_rate":"29.97","target_frame_rate":"25"}'
--captions decode_cea   '{"source":"movie.mp4","output":"captions.srt","format":"srt","cea_channel":"cc1"}'
--auto-reframe '{"source":"movie.mp4","output":"vertical.mp4","aspect":"9:16"}'
--auto-reframe '{"source":"movie.mp4","output":"square.mkv","aspect":"1:1"}'
--auto-reframe '{"source":"movie.mp4","output":"filled.mp4","aspect":"4:5","fill":"blur"}'
--playback-loops set      '{"source":"movie.mp4","name":"chorus","start_ms":30000,"end_ms":45000,"repeats":3}'
--playback-loops activate '{"source":"movie.mp4","name":"chorus"}'
--playback-loops list
--playback-loops delete   '{"source":"movie.mp4","name":"chorus"}'
--playback-loops clear    '{"source":"movie.mp4"}'
--playback-loops export   '{"source":"movie.mp4","name":"chorus","output":"chorus.mp4"}'
--playback-loops export   '{"source":"song.flac","name":"solo","output":"solo.wav","overwrite":false}'
--dvd-remote inspect    '{"source":"disc"}'
--dvd-remote press      '{"source":"disc","button":"next"}'
--dvd-remote jump       '{"source":"disc","title":1,"chapter":2}'
--dvd-remote keymap     '{"keymap":"apply","alias":"ok","button":"enter"}'
--job-notifications history '{"offset":0,"limit":0}'
--job-notifications configure '{"desktop":true,"sound":false,"success":true,"failure":true,"quiet_enabled":true,"quiet_start":"22:00","quiet_end":"07:00"}'
--job-notifications configure '{"shortcut_path_units":0,"shortcut_retries":6,"shortcut_retry_delay_ms":100}'
--job-notifications clear '{"confirm_clear":true}'
--disc-mastering list_burners
--disc-mastering master_iso '{"sources":["movie.mp4"],"output":"archive.iso","volume_label":"ARCHIVE","filesystem":"iso9660_udf"}'
--disc-mastering append_session '{"image":"archive.iso","sources":["notes.txt"]}'
--disc-mastering author_dvd '{"source":"clip.m2v","output":"dvd_out","volume_label":"MOVIE"}'
--disc-mastering author_bdmv '{"source":"clip.m2v","output":"bdmv_out","volume_label":"MOVIE_HD"}'
--disc-mastering author_cdda '{"tracks":[{"source":"track1.wav","title":"Opening"}],"output":"album.cue"}'
--disc-mastering author_mp3_cd '{"tracks":[{"source":"track1.flac","title":"Opening"}],"output":"mp3_cd.iso"}'
--disc-mastering verify '{"path":"archive.iso"}'
--disc-mastering burn_disc '{"image":"archive.iso","device":"/dev/sr0"}'
--disc-mastering burn_audio_cd '{"image":"album.cue","device":"/dev/sr0"}'
--iso-archive dump      '{"source":"/dev/sr0","output_dir":"archive"}'
--iso-archive dump      '{"source":"disc.img","output":"archive/disc.bin"}'
--iso-archive manifest  '{"source":"disc.img","output_dir":"archive","sector_stride":4}'
--iso-archive verify    '{"source":"disc.img","manifest":"archive/disc.manifest.json"}'
--iso-archive browse    '{"source":"disc.iso"}'
--iso-archive extract   '{"source":"disc.iso","destination":"files","paths":["/NOTES.TXT"]}'
--live-private-data-redaction configure '{"enabled":true,"protected_windows":[1234],"style":"solid"}'
--live-private-data-redaction apply '{"source":"capture.mp4","output":"private.mp4","workers":0}'
--broadcast-capture radio_discover '{"directory_url":"https://example.org/stations.json","genre":"jazz"}'
--broadcast-capture radio_record '{"stream_url":"https://example.org/stream","output_dir":"captures","duration_seconds":30,"auto_split":true,"write_tags":true}'
--broadcast-capture radio_record_parallel '{"station_ids":["rad-1","rad-2"],"output_dir":"captures","duration_seconds":30}'
--broadcast-capture wishlist_add '{"artist":"Miles Davis","title":"So What"}'
--broadcast-capture podcast_subscribe '{"feed_url":"https://example.org/podcast.xml"}'
--broadcast-capture podcast_sync '{"output_dir":"podcasts","max_episodes":5}'
--broadcast-capture schedule_add '{"name":"Evening Jazz","station_id":"rad-1","schedule_kind":"weekly","weekdays":["mon","fri"],"time_of_day":"20:00","duration_seconds":1800}'
Enter stop to end the watch console.
Transport roles are caller, listener and rendezvous.
Audio formats (input and output): WAV, FLAC, ALAC, M4A, MP3, MP2, AAC, AC-3, AIFF/AIFC, OGG, Opus, MP4, MKV, MOV (plus legacy container inputs).
Watch state: continue, library, history, status, update, watched, unwatched, resume, clear.
Use source for a file or disc, title for a disc title, position_ms for update. Omit source with clear to clear all saved entries.
Watch settings: watch_state.threshold_percent, watch_state.auto_resume, watch_state.checkpoint_ms.
Remote settings: dvd_remote.default_audio_language, dvd_remote.default_subtitle_language, dvd_remote.auto_skip_warnings, dvd_remote.resume_last_position, dvd_remote.repeat_delay_ms.
Settings: pipeline.steps, time_remap.refinements, render.workers, render.height, render.bitrate_kbps, render.settle_ms, audio.format, audio.stem_format, audio.bitrate_kbps, audio.target_lufs, audio.ceiling_db, audio.attack_ms, audio.release_ms, audio.lookahead_ms, srt.role, srt.bind, srt.peer, srt.timeout_ms, srt.latency_ms, srt.mtu, srt.window_packets, srt.passphrase_file, network_delivery.chunk_bytes, network_delivery.max_attempts, network_delivery.retry_backoff_ms, network_delivery.reserve_bytes, memory_budget.mode, memory_budget.ceiling_bytes, memory_budget.reserve_bytes, hardware_decode.enabled, hardware_decode.av1_enabled, hardware_decode.av1_verify_window_frames, hardware_decode.av1_verify_max_plane_mae, layout.scale_preference, layout.display_dpi, layout.window_width, layout.window_height, layout.margin, captions.format, captions.source_frame_rate, captions.target_frame_rate, captions.timing_offset_ms, captions.overlap_policy, captions.max_chars_per_line, captions.max_lines, captions.cea_channel, burn.write_speed, burn.verify_after_burn, burn.filesystem, burn.finalize_disc, burn.output_dir, burn.mp3_bitrate_kbps, iso_archive.layout, iso_archive.sector_stride, iso_archive.retry_count, iso_archive.retry_backoff_ms, iso_archive.fill_policy, iso_archive.fill_pattern, iso_archive.workers, iso_archive.chunk_sectors, iso_archive.overwrite, restore_presets.default_preset, restore_presets.target_height, restore_presets.ai_refine, radio.max_parallel_stations, playback_loops.default_repeats, playback_loops.mark_snap_ms.
Explicit requests override DISC_LIBRARY_<UPPERCASE_KEY_WITH_UNDERSCORES>, studio.json and GUI preferences."#);
    lines
}

pub fn operation_arguments(name: &str, args: &[String]) -> R<String> {
    if name == "lip_sync_correction" && args.first().is_some_and(|v| v.starts_with("--")) {
        return lip_sync_media::arguments(args);
    }
    if name == "audio_phaser" {
        return crate::audio_phaser::arguments(args);
    }
    if name == "audio_vibrato" {
        return crate::vibrato::arguments(args);
    }
    if name == "photo_slideshow" {
        return match args {
            [body] if body.trim_start().starts_with('{') => Ok(body.clone()),
            [folder, output] => Ok(json!({"folder":folder, "output":output}).to_string()),
            [folder, output, flag, track] if flag == "--soundtrack" => {
                Ok(json!({"folder":folder, "output":output, "soundtrack":track}).to_string())
            }
            _ => Err(
                "Use --photo-slideshow FOLDER OUTPUT [--soundtrack FILE] or a JSON object".into(),
            ),
        };
    }
    if name == "audio_visualization" {
        if let [body] = args {
            if body.trim_start().starts_with('{') {
                return Ok(body.clone());
            }
        }
        if args.len() < 2 {
            return Err(
                "Use --audio-visualization SOURCE OUTPUT [OPTIONS...] or a JSON object".into(),
            );
        }
        let mut obj = serde_json::Map::new();
        obj.insert("source".into(), json!(args[0]));
        obj.insert("output".into(), json!(args[1]));
        let mut i = 2usize;
        while i < args.len() {
            let flag = args[i].as_str();
            let val = args
                .get(i + 1)
                .ok_or_else(|| format!("Missing value for {flag}"))?;
            match flag {
                "--background" => {
                    obj.insert("background".into(), json!(val));
                }
                "--title" => {
                    obj.insert("title".into(), json!(val));
                }
                "--show-title" => {
                    let b = val
                        .parse::<bool>()
                        .map_err(|_| format!("Invalid boolean for {flag}: {val}"))?;
                    obj.insert("show_title".into(), json!(b));
                }
                "--colors" => {
                    obj.insert("colors".into(), json!(val));
                }
                "--frequency-scale" => {
                    obj.insert("frequency_scale".into(), json!(val));
                }
                "--codec" => {
                    obj.insert("codec".into(), json!(val));
                }
                "--container" => {
                    obj.insert("container".into(), json!(val));
                }
                "--rdd36-profile" => {
                    obj.insert("rdd36_profile".into(), json!(val));
                }
                "--h264-rate-control" => {
                    obj.insert("h264_rate_control".into(), json!(val));
                }
                "--audio-track-mode" => {
                    obj.insert("audio_track_mode".into(), json!(val));
                }
                "--smoothing" => {
                    let n = val
                        .parse::<f64>()
                        .map_err(|_| format!("Invalid number for {flag}: {val}"))?;
                    obj.insert("smoothing".into(), json!(n));
                }
                "--width"
                | "--height"
                | "--fps"
                | "--denominator"
                | "--fft-size"
                | "--h264-crf"
                | "--h264-bitrate-kbps"
                | "--audio-track"
                | "--workers" => {
                    let n = val
                        .parse::<u64>()
                        .map_err(|_| format!("Invalid integer for {flag}: {val}"))?;
                    let key = flag.trim_start_matches("--").replace('-', "_");
                    obj.insert(key, json!(n));
                }
                _ => {
                    return Err(format!(
                        "Unknown --audio-visualization flag {flag}. Use --audio-visualization SOURCE OUTPUT [OPTIONS...] or a JSON object"
                    ));
                }
            }
            i += 2;
        }
        return Ok(Value::Object(obj).to_string());
    }
    if name == "adaptive_stream_export" {
        return match args {
            [body] if body.trim_start().starts_with('{') => Ok(body.clone()),
            [source, output] => Ok(json!({"source":source, "output":output}).to_string()),
            _ => Err("Use --adaptive-stream-export SOURCE OUTPUT or a JSON object".into()),
        };
    }
    // The drive, disc and crash recovery operations work on one path, so a
    // single path argument is taken as the path the operation works on.
    if matches!(
        name,
        "drive_health" | "disc_identify" | "crash_safe_recover"
    ) {
        return Ok(match args {
            [] => "{}".to_owned(),
            [value] if value.trim_start().starts_with('{') => value.clone(),
            [value] => json!({ "path": value }).to_string(),
            _ => return Err("Expected one path or one JSON object".into()),
        });
    }
    let (action, body) = match args {
        [] => return Ok("{}".into()),
        [value] if value.trim_start().starts_with('{') => return Ok(value.clone()),
        [action] => (action, "{}"),
        [action, body] => (action, body.as_str()),
        _ => return Err("Expected an operation and a JSON object".into()),
    };
    if name == "library_export" && args.len() == 1 && serde_json::from_str::<Value>(action).is_ok()
    {
        return Err("The library export request must be an object".into());
    }
    if !matches!(
        name,
        "transport_srt"
            | "audio_bitcrusher"
            | "job_notifications"
            | "save_locations"
            | "autopilot"
            | "portable_device_transfer"
            | "transport_rist"
            | "render_queue"
            | "dvd_remote"
            | "watch_state"
            | "subtitle_search"
            | "network_delivery"
            | "dlna"
            | "memory_budget"
            | "legacy_intake"
            | "radio_podcast"
            | "preview_viewport"
            | "output_projector"
            | "audio_track_splitter"
            | "music_video_rip"
            | "audio_ducking"
            | "audio_stereo_widening"
            | "desktop_audio_loopback"
            | "cd_rip"
            | "radio_recorder"
            | "radio_song_history"
            | "radio_hub"
            | "audials_autotag"
            | "podcast_hub"
            | "audiobook_hub"
            | "restore_presets"
            | "recording_pause"
            | "recording_recovery_prompt"
            | "podcast_manager"
            | "color_scopes"
            | "teletext_subtitles"
            | "caption_burn_in"
            | "teleprompter_overlay"
            | "spherical_video"
            | "faded_color_restoration"
            | "clip_color_match"
            | "library_export"
            | "media_version_grouping"
            | "library_tag_naming"
            | "library_search"
            | "actor_director_tag_search"
            | "delivery_presets"
            | "captions"
            | "timecode_slate"
            | "render_delay"
            | "source_scroll"
            | "streaming_outputs"
            | "composition_outputs"
            | "ad_breaks"
            | "silence_splitting"
            | "stream_health"
            | "conversion_profiles"
            | "jpeg2000"
            | "live_chapter_markers"
            | "scene_collections"
            | "studio_compositor"
            | "scene_cut"
            | "combing_detection"
            | "target_quality_encoding"
            | "generation_loss_detection"
            | "beat_analysis"
            | "disc_mastering"
            | "whep_studio"
            | "vc3_codec"
            | "sdi_input"
            | "web_page"
            | "iso_archive"
            | "midi_control"
            | "premiere_ingest"
            | "per_app_audio"
            | "game_capture"
            | "broadcast_capture"
            | "motion_tracking_masks"
            | "live_private_data_redaction"
            | "watch_folder_auto_convert"
            | "spectral_audio_editor"
            | "audio_fingerprint"
            | "pcx_sequence"
            | "playback_loops"
    ) {
        return Err("Expected a JSON object".into());
    }
    reject_duplicate_json_keys(body)?;
    let mut values: serde_json::Map<String, Value> =
        serde_json::from_str(body).map_err(|e| e.to_string())?;
    match values.remove("action") {
        // The action may stand in the body as well as in the argument; the two
        // must name the same action, and one of them is enough.
        Some(existing) if existing == json!(action) => {
            values.insert("action".into(), existing);
        }
        Some(existing) => {
            return Err(format!(
                "The action is supplied twice and the two disagree: {action} and {existing}"
            ));
        }
        None => {
            values.insert("action".into(), json!(action));
        }
    }
    Ok(Value::Object(values).to_string())
}

pub(crate) fn studio_compositor_input_schema() -> Value {
    let mut props = serde_json::Map::new();
    props.insert(
        "action".into(),
        json!({"type": "string", "enum": ["status", "render"]}),
    );
    props.insert("show".into(), json!({"type": ["object", "string"]}));
    props.insert("show_file".into(), json!({"type": "string", "minLength": 1}));
    props.insert("scene".into(), json!({"type": "string"}));
    props.insert("output".into(), json!({"type": "string", "minLength": 1}));
    props.insert("sources".into(), json!({"type": "object"}));
    props.insert(
        "sources_file".into(),
        json!({"type": "string", "minLength": 1}),
    );
    props.insert(
        "width".into(),
        json!({"type": "integer", "minimum": 1, "maximum": u32::MAX}),
    );
    props.insert(
        "height".into(),
        json!({"type": "integer", "minimum": 1, "maximum": u32::MAX}),
    );
    props.insert("transparent".into(), json!({"type": "boolean"}));
    props.insert("bit_depth".into(), json!({"type": "integer", "enum": [8, 16]}));
    props.insert(
        "cancel_file".into(),
        json!({"type": "string", "minLength": 1}),
    );
    props.insert(
        "accelerator".into(),
        json!({"type": "string", "minLength": 1}),
    );
    props.insert(
        "workers".into(),
        json!({"type": "integer", "minimum": 1, "maximum": u32::MAX}),
    );
    props.insert(
        "layout".into(),
        json!({"type": "string", "enum": ["program", "studio_mode", "multiview"]}),
    );
    props.insert(
        "transition".into(),
        json!({"type": "string", "enum": ["cut", "fade", "swipe", "slide", "luma_wipe"]}),
    );
    props.insert("transition_to_scene".into(), json!({"type": "string"}));
    props.insert(
        "transition_progress".into(),
        json!({"type": "number", "minimum": 0.0, "maximum": 1.0}),
    );
    props.insert(
        "frames".into(),
        json!({"type": "integer", "minimum": 1, "maximum": u32::MAX}),
    );
    props.insert(
        "fps".into(),
        json!({"type": "integer", "minimum": 1, "maximum": u32::MAX}),
    );
    props.insert(
        "fps_num".into(),
        json!({"type": "integer", "minimum": 1, "maximum": u32::MAX}),
    );
    props.insert(
        "fps_den".into(),
        json!({"type": "integer", "minimum": 1, "maximum": u32::MAX}),
    );
    props.insert("cfr".into(), json!({"type": "boolean"}));
    props.insert(
        "frame_durations_ms".into(),
        json!({"type": "array", "minItems": 1, "items": {"type": "integer", "minimum": 1, "maximum": u32::MAX}}),
    );
    props.insert(
        "codec".into(),
        json!({"type": "string", "enum": ["h264", "h264_intra", "hevc", "hevc_intra"]}),
    );
    props.insert(
        "rate_control".into(),
        json!({"type": "string", "enum": ["vbr", "cbr", "cqp", "crf", "lossless"]}),
    );
    props.insert("passes".into(), json!({"type": "integer", "enum": [1, 2]}));
    props.insert(
        "bitrate_kbps".into(),
        json!({"type": "integer", "minimum": 1, "maximum": u32::MAX}),
    );
    props.insert(
        "max_bitrate_kbps".into(),
        json!({"type": "integer", "minimum": 1, "maximum": u32::MAX}),
    );
    props.insert(
        "qp".into(),
        json!({"type": "integer", "minimum": 0, "maximum": 51}),
    );
    props.insert(
        "crf".into(),
        json!({"type": "integer", "minimum": 0, "maximum": 51}),
    );
    props.insert(
        "keyframe_interval".into(),
        json!({"type": "integer", "minimum": 1, "maximum": u32::MAX}),
    );
    props.insert(
        "b_frames".into(),
        json!({"type": "integer", "minimum": 0, "maximum": u8::MAX}),
    );
    props.insert(
        "profile".into(),
        json!({"type": "string", "enum": ["baseline", "main", "high", "mezzanine"]}),
    );
    props.insert(
        "color_space".into(),
        json!({"type": "string", "enum": ["bt709", "bt601", "bt2020_pq", "bt2020_hlg"]}),
    );
    props.insert("full_range".into(), json!({"type": "boolean"}));
    props.insert(
        "audio_source".into(),
        json!({"type": "string", "minLength": 1}),
    );
    props.insert(
        "audio_tracks".into(),
        json!({"type": "array", "items": {"type": "object"}}),
    );
    props.insert(
        "audio_bitrate_kbps".into(),
        json!({"type": "integer", "minimum": 1}),
    );
    props.insert(
        "audio_resync".into(),
        json!({
            "type": "object",
            "additionalProperties": false,
            "properties": {
                "offset_ms": {"type": "integer"},
                "video_speed_ratio": {"type": "number", "minimum": 0.5, "maximum": 2.0},
                "reference_audio": {"type": "string", "minLength": 1}
            }
        }),
    );
    let status_forbidden: Vec<Value> = props
        .keys()
        .filter(|k| k.as_str() != "action")
        .map(|k| json!({"required": [k]}))
        .collect();
    let direct = json!({
        "type": "object",
        "additionalProperties": false,
        "properties": Value::Object(props),
        "allOf": [{
            "if": {"properties": {"action": {"const": "render"}}, "required": ["action"]},
            "then": {"required": ["output"], "oneOf": [
                {"required": ["show"], "not": {"required": ["show_file"]}},
                {"required": ["show_file"], "not": {"required": ["show"]}}
            ], "not": {"required": ["sources", "sources_file"]}},
            "else": {"properties": {"action": {"const": "status"}},
                "not": {"anyOf": status_forbidden}}
        }]
    });
    let mut fields = direct["properties"].clone();
    fields["input"] = json!({"type": ["object", "string"], "oneOf": [direct, {"type": "string", "minLength": 1}]});
    json!({
        "type": "object",
        "required": [],
        "additionalProperties": false,
        "properties": fields,
        "oneOf": [direct, {
            "type": "object",
            "additionalProperties": false,
            "required": ["input"],
            "properties": {"input": fields["input"]}
        }]
    })
}

pub fn operation_name(flag: &str) -> Option<&'static str> {
    let key = flag.strip_prefix("--")?.replace('-', "_");
    if key == "live_markers" {
        return Some(crate::live_chapter_markers::OPERATION);
    }
    crate::settings_registry::OPERATIONS
        .iter()
        .find(|op| op.0 == key)
        .map(|op| op.0)
}

const UNIFIED_KEYS: [&str; 10] = [
    "accelerator",
    "accelerator_tile",
    "accelerator_halo",
    "accelerator_budget_ms",
    "denoise_grain.mode",
    "media_recovery.folders",
    "media_recovery.search_depth",
    "media_recovery.verify_digest",
    "media_recovery.max_matches",
    "media_recovery.workers",
];

fn remove_unified_overrides(document: &mut Value) {
    if let Some(saved) = document.get_mut("overrides").and_then(Value::as_object_mut) {
        for key in UNIFIED_KEYS {
            saved.remove(key);
        }
    }
}

fn append_paired_peer_devices(devices: &mut Vec<crate::settings_registry::ComputeDevice>) {
    let peer_path = crate::queue::home().join("worker.peer");
    if peer_path.is_file() {
        if let Ok(peer) = crate::net::Client::load(&peer_path) {
            if let Ok(caps) = peer.negotiate() {
                if let Some(entries) = caps["devices"].as_array() {
                    for entry in entries {
                        if let Some(id) = entry["id"].as_str() {
                            let available = entry["available"] == true;
                            if let Some(existing) =
                                devices.iter_mut().find(|existing| existing.id == id)
                            {
                                if available {
                                    existing.available = true;
                                }
                            } else {
                                devices.push(crate::settings_registry::ComputeDevice {
                                    id: id.to_owned(),
                                    name: entry["name"].as_str().unwrap_or(id).to_owned(),
                                    backend: entry["backend"].as_str().unwrap_or("gpu").to_owned(),
                                    available,
                                });
                            }
                        }
                    }
                } else if let Some(slots) = caps["optional_devices"].as_array() {
                    for id in slots.iter().filter_map(Value::as_str) {
                        if let Some(existing) =
                            devices.iter_mut().find(|existing| existing.id == id)
                        {
                            existing.available = true;
                        } else {
                            devices.push(crate::settings_registry::ComputeDevice {
                                id: id.to_owned(),
                                name: id.to_owned(),
                                backend: id.split(':').next().unwrap_or("gpu").to_owned(),
                                available: true,
                            });
                        }
                    }
                }
            }
        }
    }
}

pub(crate) fn compute_device_inventory_for(
    requested: &str,
) -> Vec<crate::settings_registry::ComputeDevice> {
    let mut devices = crate::settings_registry::discover_compute_devices_for(requested);
    append_paired_peer_devices(&mut devices);
    devices
}

fn persisted_encode_devices(
    document: &Value,
) -> Option<Vec<crate::settings_registry::ComputeDevice>> {
    let mut persisted = Vec::new();
    for section in ["profile", "overrides", "proposals"] {
        if let Some(val) = document
            .get(section)
            .and_then(|s| s.get("enc.device"))
            .and_then(Value::as_str)
        {
            if !matches!(val, "cpu" | "auto")
                && crate::settings_registry::is_valid_compute_device_id(val)
                && !persisted
                    .iter()
                    .any(|d: &crate::settings_registry::ComputeDevice| d.id == val)
            {
                persisted.push(crate::settings_registry::ComputeDevice {
                    id: val.to_owned(),
                    name: val.to_owned(),
                    backend: val.split(':').next().unwrap_or(val).to_owned(),
                    available: true,
                });
            }
        }
    }
    (!persisted.is_empty()).then_some(persisted)
}

pub(crate) fn sync_encode_device_from_settings(
    settings: &mut crate::settings_registry::SettingsRegistry,
) {
    if !crate::queue::home().join("settings").is_file() {
        return;
    }
    let saved_device = crate::queue::Config::load().device;
    if settings.get_text("enc.device").ok().as_deref() == Some(saved_device.as_str()) {
        return;
    }
    if !matches!(saved_device.as_str(), "cpu" | "auto")
        && crate::settings_registry::is_valid_compute_device_id(&saved_device)
    {
        settings.set_compute_devices(vec![crate::settings_registry::ComputeDevice {
            id: saved_device.clone(),
            name: saved_device.clone(),
            backend: saved_device
                .split(':')
                .next()
                .unwrap_or(&saved_device)
                .to_owned(),
            available: true,
        }]);
        let _ = settings.set_user(
            "enc.device",
            crate::settings_registry::SettingValue::Text(saved_device),
        );
        settings.clear_compute_devices();
        return;
    }
    let _ = settings.set_user(
        "enc.device",
        crate::settings_registry::SettingValue::Text(saved_device),
    );
}

pub(crate) fn is_daemon_endpoint_setting(key: &str) -> bool {
    matches!(
        key,
        "daemon.mcp"
            | "daemon.acp"
            | "daemon.a2a"
            | "daemon.share"
            | "daemon.advertise"
            | "daemon.serve_port"
    )
}

pub(crate) fn sync_daemon_endpoints_from_settings(
    settings: &mut crate::settings_registry::SettingsRegistry,
) {
    use crate::settings_registry::SettingValue;
    if !crate::queue::home().join("settings").is_file() {
        return;
    }
    let cfg = crate::queue::Config::load();
    let pairs: [(&str, SettingValue); 6] = [
        ("daemon.mcp", SettingValue::Bool(cfg.mcp)),
        ("daemon.acp", SettingValue::Bool(cfg.extra.serve_acp)),
        ("daemon.a2a", SettingValue::Bool(cfg.extra.serve_a2a)),
        ("daemon.share", SettingValue::Bool(cfg.share)),
        ("daemon.advertise", SettingValue::Bool(cfg.advertise)),
        (
            "daemon.serve_port",
            SettingValue::Int(i128::from(
                crate::overrides::resolve_serve_port(&cfg.extra)
                    .value
                    .unwrap_or(crate::serve_controls::SERVE_PORT),
            )),
        ),
    ];
    for (key, value) in pairs {
        if settings.get(key).ok().as_ref() != Some(&value) {
            let _ = settings.set_user(key, value);
        }
    }
}

pub(crate) fn save_daemon_setting_to_config(
    key: &str,
    value: &crate::settings_registry::SettingValue,
) -> R<()> {
    if !is_daemon_endpoint_setting(key) {
        return Ok(());
    }
    let dir = crate::queue::home();
    std::fs::create_dir_all(&dir).map_err(|e| e.to_string())?;
    let mut cfg = crate::queue::Config::load();
    match key {
        "daemon.mcp" => {
            if let Some(v) = value.as_bool() {
                cfg.mcp = v;
            }
        }
        "daemon.acp" => {
            if let Some(v) = value.as_bool() {
                cfg.extra.serve_acp = v;
            }
        }
        "daemon.a2a" => {
            if let Some(v) = value.as_bool() {
                cfg.extra.serve_a2a = v;
            }
        }
        "daemon.share" => {
            if let Some(v) = value.as_bool() {
                cfg.share = v;
            }
        }
        "daemon.advertise" => {
            if let Some(v) = value.as_bool() {
                cfg.advertise = v;
            }
        }
        "daemon.serve_port" => {
            if let Some(v) = value.as_int().and_then(|p| u16::try_from(p).ok()) {
                cfg.extra.serve_port = (v != crate::serve_controls::SERVE_PORT).then_some(v);
            }
        }
        _ => {}
    }
    crate::queue::save(&dir.join("settings"), &cfg.data())
}

/// Content fingerprint of the shared `studio.json` document.
///
/// The fingerprint is derived from the document bytes, so a same-second
/// overwrite with an unchanged length still registers as a change, which a
/// timestamp alone cannot detect. A missing document keeps its own stamp so
/// a deletion is detected as a change too.
#[derive(Clone, PartialEq, Eq)]
pub(crate) struct StudioSettingsStamp {
    present: bool,
    digest: [u8; 32],
}

impl StudioSettingsStamp {
    /// Fingerprint the document currently on disk.
    pub(crate) fn current() -> Self {
        let bytes = match std::fs::read(crate::queue::home().join("studio.json")) {
            Ok(bytes) => bytes,
            Err(_) => {
                return Self {
                    present: false,
                    digest: [0u8; 32],
                }
            }
        };
        use sha2::Digest;
        let mut digest = [0u8; 32];
        digest.copy_from_slice(&sha2::Sha256::digest(&bytes));
        Self {
            present: true,
            digest,
        }
    }
}

pub fn runtime_settings() -> R<crate::settings_registry::SettingsRegistry> {
    use crate::settings_registry::{SettingValue, SettingsRegistry};
    let path = crate::queue::home().join("studio.json");
    if std::fs::symlink_metadata(&path).is_ok_and(|meta| meta.file_type().is_symlink()) {
        return Err("studio.json must not be a symbolic link".into());
    }
    let mut reg = match std::fs::read_to_string(&path) {
        Ok(text) => {
            let mut document: Value =
                serde_json::from_str(&text).map_err(|e| format!("{}: {e}", path.display()))?;
            remove_unified_overrides(&mut document);
            migrate_metadata_credentials_in_studio_document(&crate::queue::home(), &path, &mut document);
            let persisted = persisted_encode_devices(&document);
            let mut registry = SettingsRegistry::from_json_value_with_devices(&document, persisted)
                .or_else(|error| {
                    // A hand-edited notification preference must not prevent
                    // the engine from loading its compute and media settings.
                    // Retry only after isolating a damaged notification field.
                    let known = SettingsRegistry::new();
                    let mut damaged = false;
                    for layer in ["profile", "overrides"] {
                        if let Some(fields) = document.get_mut(layer).and_then(Value::as_object_mut)
                        {
                            fields.retain(|key, value| {
                                if key != "job_notifications"
                                    && !key.starts_with("job_notifications.")
                                {
                                    return true;
                                }
                                let valid = known.descriptor(key).is_some_and(|d| {
                                    SettingValue::from_json(value, d.kind).is_ok_and(|v| {
                                        crate::settings_registry::validate_descriptor_value(d, &v)
                                            .is_ok()
                                    })
                                });
                                damaged |= !valid;
                                valid
                            });
                        }
                    }
                    if !damaged {
                        return Err(error);
                    }
                    let devices = persisted_encode_devices(&document);
                    let mut recovered =
                        SettingsRegistry::from_json_value_with_devices(&document, devices)?;
                    // Never expose an alert if a quiet period could not be read.
                    recovered.set_user("job_notifications.desktop", SettingValue::Bool(false))?;
                    Ok(recovered)
                })
                .map_err(|e| format!("{}: {e}", path.display()))?;
            registry.clear_compute_devices();
            registry
        }
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => SettingsRegistry::new(),
        Err(e) => return Err(format!("{}: {e}", path.display())),
    };
    if let Some((_, raw)) = crate::overrides::get_cli_override("capture_container") {
        let normalized = raw.trim().to_ascii_lowercase();
        if let Some(container) = crate::container_recording::RecordingContainer::parse(&normalized)
        {
            let _ = reg.set_session(
                "output.container",
                SettingValue::Text(container.key().to_owned()),
            );
        }
    }
    if let Some((_, raw)) = crate::overrides::get_cli_override("memory_budget_mode") {
        reg.set_session("memory_budget.mode", SettingValue::Text(raw))
            .map_err(|e| e.to_string())?;
    }
    if let Some((_, raw)) = crate::overrides::get_cli_override("stream_max_fanout_frames") {
        let parsed = raw
            .parse::<u32>()
            .map_err(|_| format!("Invalid --max-fanout-frames override: {raw:?}"))?;
        reg.set_session(
            "stream.max_fanout_frames",
            SettingValue::Int(i128::from(parsed)),
        )
        .map_err(|e| e.to_string())?;
    }
    if let Some((_, raw)) = crate::overrides::get_cli_override("stream_max_buffer_frames") {
        let parsed = raw
            .parse::<u32>()
            .map_err(|_| format!("Invalid --max-buffer-frames override: {raw:?}"))?;
        reg.set_session(
            "stream.max_buffer_frames",
            SettingValue::Int(i128::from(parsed)),
        )
        .map_err(|e| e.to_string())?;
    }
    for (setting_key, cli_key) in [
        ("hardware_decode.enabled", "hardware_decode_enabled"),
        ("hardware_decode.av1_enabled", "hardware_decode_av1_enabled"),
        (
            "hardware_decode.av1_verify_window_frames",
            "hardware_decode_av1_verify_window_frames",
        ),
        (
            "hardware_decode.av1_verify_max_plane_mae",
            "hardware_decode_av1_verify_max_plane_mae",
        ),
    ] {
        if let Some((_, raw)) = crate::overrides::get_cli_override(cli_key) {
            if let Some(desc) = reg.descriptor(setting_key) {
                if let Ok(parsed) = crate::settings_registry::parse_text_value(desc.kind, &raw) {
                    let _ = reg.set_session(setting_key, parsed);
                }
            }
        }
    }
    Ok(reg)
}

/// Migrate any legacy plaintext `auth_token` fields in `library.credits.sources_json`
/// inside `studio.json` into the encrypted credential vault without losing any
/// configured metadata sources.
///
/// If vault persistence fails, `studio.json` on disk is left untouched (so no
/// credentials are lost) while the in-memory document is still sanitized so
/// plaintext tokens are never echoed through settings UI, CLI, or RPC.
fn migrate_metadata_credentials_in_studio_document(
    data_dir: &Path,
    studio_path: &Path,
    document: &mut Value,
) {
    let mut migrated_any = false;
    let mut migration_failed = false;
    for layer in ["profile", "overrides"] {
        let Some(raw) = document
            .get(layer)
            .and_then(|v| v.get("library.credits.sources_json"))
            .and_then(Value::as_str)
            .map(str::to_owned)
        else {
            continue;
        };
        if !disc_library::actor_director_search_core::has_legacy_plaintext_tokens(&raw) {
            continue;
        }
        match disc_library::actor_director_search_core::migrate_sources_json_to_vault(&raw, data_dir)
        {
            Ok(Some(migrated)) => {
                if let Some(map) = document.get_mut(layer).and_then(Value::as_object_mut) {
                    map.insert(
                        "library.credits.sources_json".to_owned(),
                        Value::String(migrated),
                    );
                    migrated_any = true;
                }
            }
            Ok(None) => {}
            Err(_) => {
                migration_failed = true;
                if let Some(map) = document.get_mut(layer).and_then(Value::as_object_mut) {
                    map.insert(
                        "library.credits.sources_json".to_owned(),
                        Value::String(
                            disc_library::actor_director_search_core::sanitize_sources_json(&raw),
                        ),
                    );
                }
            }
        }
    }
    if migrated_any && !migration_failed {
        let _ = crate::queue::save(studio_path, &document.to_string());
    }
}

/// Prune orphaned metadata source credentials from the encrypted vault after a
/// `library.credits.sources_json` write or reset.
pub(crate) fn prune_metadata_credentials_for_sources_json(raw: &str) -> R<()> {
    let sources = disc_library::actor_director_search_core::validate_sources_json(raw)?;
    let _ = disc_library::actor_director_search_core::prune_metadata_credentials(
        &crate::queue::home(),
        &sources,
    )?;
    Ok(())
}

/// Persist the shared `studio.json` registry document under `studio.lock`,
/// retaining any legacy unified picture overrides verbatim.
pub fn save_studio_settings(registry: &crate::settings_registry::SettingsRegistry) -> R<()> {
    let dir = crate::queue::home();
    std::fs::create_dir_all(&dir).map_err(|e| e.to_string())?;
    let lock = File::options()
        .create(true)
        .read(true)
        .write(true)
        .open(dir.join("studio.lock"))
        .map_err(|e| e.to_string())?;
    lock.lock().map_err(|e| e.to_string())?;
    save_studio_settings_unlocked(registry, &dir)
}

pub(crate) fn save_studio_settings_unlocked(
    registry: &crate::settings_registry::SettingsRegistry,
    dir: &Path,
) -> R<()> {
    save_settings_store(registry, dir)
}

// Consult the unified picture store only for requested values. An invalid
// row must not prevent unrelated Studio work or reads of other settings.
pub(crate) fn picture_settings(
    settings: &mut crate::settings_registry::SettingsRegistry,
    requested: Option<&str>,
) -> R<()> {
    use crate::settings_registry::SettingValue;
    let policy = crate::overrides::load_extra_settings();
    let saved = std::fs::read_to_string(crate::queue::home().join("settings")).unwrap_or_default();
    for key in UNIFIED_KEYS {
        if requested.is_some_and(|name| name != key) {
            continue;
        }
        let field = format!("adv.{}", key.replace('.', "_"));
        let cli = key == "denoise_grain.mode"
            && crate::overrides::get_cli_override("denoise_grain_mode").is_some();
        if !cli {
            if let Some((_, raw)) = policy
                .invalid_policy_rows
                .iter()
                .find(|(name, _)| name == &field)
            {
                return Err(format!("Invalid saved {field} value: {raw:?}"));
            }
            if !saved
                .lines()
                .skip(16)
                .any(|line| line.split_once('=').is_some_and(|(name, _)| name == field))
            {
                continue;
            }
        }
        let value = match key {
            "accelerator" => SettingValue::Text(policy.accelerator.clone()),
            "accelerator_tile" => SettingValue::Int(
                policy
                    .accelerator_tile
                    .try_into()
                    .map_err(|_| "Invalid saved adv.accelerator_tile")?,
            ),
            "accelerator_halo" => SettingValue::Int(
                policy
                    .accelerator_halo
                    .try_into()
                    .map_err(|_| "Invalid saved adv.accelerator_halo")?,
            ),
            "accelerator_budget_ms" => SettingValue::Float(policy.accelerator_budget_ms),
            "denoise_grain.mode" => SettingValue::Text(crate::overrides::denoise_grain_mode()?),
            "media_recovery.folders" => SettingValue::Text(policy.recovery_folders.clone()),
            "media_recovery.search_depth" => {
                SettingValue::Int(policy.recovery_search_depth as i128)
            }
            "media_recovery.verify_digest" => SettingValue::Bool(policy.recovery_verify_digest),
            "media_recovery.max_matches" => SettingValue::Int(policy.recovery_max_matches as i128),
            "media_recovery.workers" => SettingValue::Int(policy.recovery_workers as i128),
            _ => return Err(format!("Unknown picture setting {key}")),
        };
        if cli {
            settings
                .set_session(key, value)
                .map_err(|e| e.to_string())?;
        } else {
            settings.set_user(key, value).map_err(|e| e.to_string())?;
        }
    }
    Ok(())
}

pub(crate) fn reject_duplicate_json_keys(text: &str) -> R<()> {
    crate::net::check_no_duplicate_keys(text.as_bytes())
}

pub(crate) fn operation_defaults(name: &str, text: &str) -> R<serde_json::Map<String, Value>> {
    operation_defaults_inner(name, text, false)
}

fn operation_defaults_inner(
    name: &str,
    text: &str,
    strict_write: bool,
) -> R<serde_json::Map<String, Value>> {
    reject_duplicate_json_keys(text)?;
    let values =
        serde_json::from_str::<serde_json::Map<String, Value>>(text).map_err(|e| e.to_string())?;
    if name == "job_notifications" {
        disc_library::job_notifications::Preferences::parse(Value::Object(values.clone()))?;
        return Ok(values);
    }
    if name == "ad_breaks" {
        crate::ad_breaks::validate_defaults(&values)?;
    }
    if name == "library_tag_naming" {
        crate::library_tag_naming::validate_defaults(&values)?;
    }
    if name == "silence_splitting" && values.contains_key("overwrite") {
        return Err("Set overwrite for each export".into());
    }
    if name == "autopilot" {
        crate::autopilot::validate_fields(&values, true)?;
        return Ok(values);
    }
    if name == "streaming_outputs" {
        let _ = crate::streaming_outputs::OperationState::from_text_with_limits(
            text,
            active_streaming_limits(),
        )?;
        return Ok(values);
    }
    if name == "composition_outputs" {
        crate::composition_outputs::validate(&values, true)?;
        return Ok(values);
    }
    if name == "conversion_profiles" {
        crate::conversion_profiles::validate_defaults(&values)?;
        return Ok(values);
    }
    for field in [
        "source",
        "source_path",
        "sources",
        "output",
        "second",
        "stems_dir",
        "source_folder",
        "source_wav",
        "mask_source",
        "proxy_path",
        "catalog_path",
        "text_file",
        "template_file",
        "bindings_file",
        "connection_file",
        "stream",
        "action",
        "id",
        "passphrase",
        "passphrase_file",
        "packet",
        "palette",
    ] {
        if values.contains_key(field) {
            return Err(format!(
                "Provide {field} with the operation, not as a saved default"
            ));
        }
    }
    if matches!(
        name,
        "audio_loudness"
            | "audio_mastering"
            | "audio_route"
            | "speech_boost"
            | "spoken_language"
            | "live_voice_chain"
    ) {
        if values.is_empty() {
            return Err(format!(
                "The {name} saved default must set at least one field"
            ));
        }
        validate_strict_operation_fields(name, &values)?;
        crate::sound::validate_saved_audio_operation_defaults(name, &values)?;
    }
    if name == "replay_gain_tagging" {
        crate::replay_gain_tagging::validate_defaults(&values)?;
    }
    if name == "loudness_normalizer" {
        crate::loudness_normalizer::validate_defaults(&values)?;
    }
    if name == "audio_phaser" {
        if values.is_empty() {
            return Err("Provide at least one audio_phaser setting".into());
        }
        for key in ["track", "overwrite"] {
            if values.contains_key(key) {
                return Err(format!(
                    "Provide {key} with the operation, not as a saved default"
                ));
            }
        }
    }
    if name == "audio_vibrato" {
        crate::settings_registry::vibrato_config(&values, true)?;
    }
    if name == "audio_reverb" {
        crate::audio_reverb::validate_defaults(&values)?;
    }
    if name == "audio_bitcrusher" {
        crate::settings_registry::validate_bitcrusher_defaults(&values)?;
    }
    if name == "audio_declipping" {
        crate::audio_declipping_media::validate_defaults(&values)?;
    }
    if name == "audio_dereverberation" {
        crate::dereverberation::validate_defaults(&values)?;
    }
    if name == "audio_stereo_widening" {
        crate::stereo_media::validate_defaults(&values)?;
    }
    if name == "ircam_audio_import" {
        crate::ircam_audio_import::validate_defaults(&values)?;
    }
    if name == "au_import" {
        crate::au_import::validate_defaults(&values)?;
    }
    if name == "audio_tremolo" {
        for field in ["track", "overwrite"] {
            if values.contains_key(field) {
                return Err(format!(
                    "Provide {field} with the operation, not as a saved default"
                ));
            }
        }
    }
    if name == "surround_upmix" {
        crate::surround_upmix::validate_defaults(&values)?;
    }
    if name == "subtitle_alignment" {
        crate::subtitle_alignment::validate_defaults(&values)?;
    }
    if name == "flanger_effect" {
        crate::flanger_effect::validate_defaults(&values)?;
    }
    if name == "time_remap" {
        crate::sound::validate_remap_options(&values)?;
    }
    if name == "frame_interpolation" {
        crate::frame_interpolation::validate_defaults(&values)?;
    }
    if name == "keyframe_restoration" {
        for key in ["overwrite", "keyframes", "cuts"] {
            if values.contains_key(key) {
                return Err(format!("Provide {key} with the source movie"));
            }
        }
        keyframe_media::settings(&Value::Object(values.clone()))?;
    }
    if name == "spherical_video" {
        crate::spherical_video::validate_defaults(&values)?;
    }
    if name == "dvd_remote" {
        crate::dvd_remote::validate_defaults(&values)?;
    }
    if name == "media_version_grouping" {
        crate::media_version_grouping::validate(&values, true)?;
    }
    if name == "actor_director_tag_search" {
        disc_library::actor_director_search_core::validate_defaults(&values)?;
    }
    if name == "portable_device_transfer" {
        let text = Value::Object(values.clone()).to_string();
        crate::portable_device_transfer::validate_json(&text, true)?;
    }
    if name == "watch_state" && values.keys().any(|k| k != "threshold_percent") {
        return Err(
            "Only threshold_percent can be saved as a watch state operation default".into(),
        );
    }
    if name == "subtitle_search" {
        if values.keys().any(|key| matches!(key.as_str(), "match_id" | "title" | "year" | "overwrite")) {
            return Err("Choose the movie, match and overwrite permission for each subtitle request".into());
        }
        if let Some(language) = values.get("language").and_then(Value::as_str) {
            disc_library::subtitle_search::language_tag(language)?;
        }
    }
    if name == "capture_playbooks" {
        if let Some(limits) = values.get("limits") {
            crate::capture_playbooks::PlaybookLimits::from_json(limits)?;
        }
    }
    if name == "capture_studio_widgets" {
        crate::capture_studio_widgets::validate_persisted_document(&Value::Object(values.clone()))?;
        if strict_write
            && values
                .get("commands")
                .and_then(Value::as_array)
                .is_some_and(|c| !c.is_empty())
        {
            return Err("Provide commands with the operation, not as a saved default".into());
        }
    }
    if name == "drive_health" {
        validate_drive_health_input(&Value::Object(values.clone()))?;
    }
    if name == "drive_watch" {
        validate_drive_watch_input(&Value::Object(values.clone()))?;
    }
    if name == "audio_track_splitter" {
        crate::audio_track_splitter::validate_defaults(&values)?;
    }
    if name == "music_video_rip" {
        crate::music_video_rip::validate_defaults(&values)?;
    }
    if name == "audio_ducking" {
        crate::audio_ducking::validate_defaults(&values)?;
    }
    if name == "motion_tracking_masks" {
        crate::motion_tracking_masks::validate_defaults(&values)?;
    }
    if name == crate::private_data_redaction::NAME {
        crate::private_data_redaction::validate_defaults(&values)?;
    }
    if name == "spectral_audio_editor" {
        crate::spectral_audio_editor::validate_defaults(&values)?;
    }
    if name == "audio_fingerprint" {
        crate::audio_fingerprint::validate_defaults(&values)?;
    }
    if name == "cd_rip" {
        crate::cd_rip::validate_defaults(&values)?;
    }
    if name == "webp_sequence" {
        crate::webp_sequence::validate_defaults(&Value::Object(values.clone()))?;
    }
    if name == "pcx_sequence" {
        crate::pcx_sequence::validate_defaults(&Value::Object(values.clone()))?;
    }
    if name == "audials_autotag" {
        crate::audials_autotag::validate_defaults(&values)?;
    }
    if name == "intro_credits_markers" {
        crate::intro_credits_markers::validate_defaults(&values)?;
    }
    if name == "jpeg_sequence" {
        crate::jpeg_sequence::validate_defaults(&Value::Object(values.clone()))?;
    }
    if name == "delivery_presets" {
        crate::delivery_presets::validate_defaults(&values)?;
    }
    if name == "disc_identify" {
        validate_disc_identify_input(&Value::Object(values.clone()))?;
    }
    if name == "crash_safe_recover" {
        reject_unknown_fields(
            &Value::Object(values.clone()),
            "crash_safe_recover",
            &["path"],
        )?;
        let _ = operation_path(&Value::Object(values.clone()), "path")?;
    }
    if name == "recording_recovery_prompt" {
        reject_unknown_fields(
            &Value::Object(values.clone()),
            "recording_recovery_prompt",
            &["path"],
        )?;
        if values
            .get("path")
            .is_some_and(|v| v.as_str().is_none_or(|s| s.trim().is_empty()))
        {
            return Err("recording_recovery_prompt: path must be nonempty text".into());
        }
    }
    if name == "network_delivery" {
        for key in values.keys() {
            if !matches!(
                key.as_str(),
                "chunk_bytes" | "max_attempts" | "retry_backoff_ms" | "reserve_bytes"
            ) {
                return Err(format!("Unknown network_delivery field {key:?}"));
            }
        }
        let _ = delivery_options(&Value::Object(values.clone()))?;
    }
    if name == "memory_budget" {
        validate_memory_budget_defaults(&values)?;
    }
    if name == "workload_scheduler" {
        crate::npu_scheduler::validate_defaults(&values)?;
    }
    if name == "accel_kernels" {
        crate::accel_kernels::validate_defaults(&values)?;
    }
    if name == "ab_compare" {
        validate_ab_compare_defaults(&values)?;
    }
    if name == "post_save_verification" {
        crate::post_save_verification::validate_defaults(&values)?;
    }
    if name == "library_catalog" {
        reject_unknown_fields(
            &Value::Object(values.clone()),
            "library_catalog",
            &["directory"],
        )?;
        match values.get("directory") {
            None => {}
            Some(Value::String(text)) if !text.trim().is_empty() => {}
            Some(Value::String(_)) => {
                return Err("The catalog operation needs a directory.".into());
            }
            Some(_) => {
                return Err("The catalog directory must be a text path.".into());
            }
        }
    }
    if name == "preview_viewport" {
        crate::preview_viewport::validate_defaults(&values)?;
    }
    if name == "playback_loops" {
        crate::playback_loops::validate_defaults(&values)?;
    }
    if name == "output_projector" {
        crate::output_projector::validate_persisted_defaults(&Value::Object(values.clone()))?;
    }
    if name == "photo_slideshow" {
        crate::photo_slideshow::validate_options(&values)?;
    }
    if name == "audio_visualization" {
        crate::audio_visualization::validate_options(&values)?;
    }
    if name == "layout_scaling" {
        crate::scaling_widgets::validate_layout_scaling_input(
            &Value::Object(values.clone()),
            false,
        )?;
    }
    if name == "vhs_calibration" {
        crate::vhs_calibration::validate_defaults(&Value::Object(values.clone()))?;
    }
    if name == "vhs_restore" {
        crate::vhs_restore::validate_defaults(&Value::Object(values.clone()))?;
    }
    if name == "auto_reframe" {
        crate::auto_reframe::validate_defaults(&Value::Object(values.clone()))?;
    }
    if name == "emboss_effect" {
        crate::emboss_effect::validate_defaults(&Value::Object(values.clone()))?;
    }
    if name == "legacy_intake" {
        crate::legacy_intake::validate_defaults(&Value::Object(values.clone()))?;
    }
    if name == "radio_podcast" {
        crate::radio_podcast::validate_defaults(&Value::Object(values.clone()))?;
    }
    if name == "restore_presets" {
        if strict_write {
            crate::restore_presets::validate_defaults(&Value::Object(values.clone()))?;
        } else {
            crate::restore_presets::validate_persisted_defaults(&Value::Object(values.clone()))?;
        }
    }
    if name == "library_export" {
        crate::library_export::validate_defaults(&values)?;
    }
    if name == "color_scopes" {
        crate::color_scopes::validate_defaults(&Value::Object(values.clone()))?;
    }
    if name == "faded_color_restoration" {
        crate::faded_color_media::validate_defaults(&values)?;
    }
    if name == "rolling_shutter" {
        crate::rolling_shutter::validate_defaults(&Value::Object(values.clone()))?;
    }
    if name == "teletext_subtitles" {
        teletext_config(&Value::Object(values.clone()))?;
    }
    if name == "caption_burn_in" {
        crate::caption_burn_in::validate_saved_defaults(&values)?;
    }
    if name == "teleprompter_overlay" && strict_write {
        let mut defaults = values.clone();
        defaults.remove("script");
        crate::teleprompter_overlay::config_from_request(&Value::Object(defaults))?;
    }
    if name == "clip_color_match" {
        crate::clip_color_match::validate_defaults(&Value::Object(values.clone()))?;
    }
    if name == "video_stabilizer" {
        crate::video_stabilizer::validate_defaults(&Value::Object(values.clone()))?;
    }
    if name == "lip_sync_correction" {
        lip_sync_media::validate_defaults(&values)?;
    }
    if name == "timecode_slate" {
        crate::timecode_slate::validate_defaults(&Value::Object(values.clone()))?;
    }
    if name == "animated_gif" {
        crate::animated_gif::validate_defaults(&Value::Object(values.clone()))?;
    }
    if name == "scene_collections" {
        crate::scene_collections::validate_saved_defaults(&values)?;
    }
    if name == "scene_cut" {
        crate::scene_cut::validate_defaults(&values)?;
    }
    if name == "combing_detection" {
        crate::combing_video::validate_defaults(&values)?;
    }
    if name == "target_quality_encoding" {
        crate::scene_cut::target_quality::validate_defaults(&values)?;
    }
    if name == "generation_loss_detection" && values.contains_key("overwrite") {
        return Err("Supply overwrite only with this analysis".into());
    }
    if name == "beat_analysis" {
        crate::beat_analysis::validate_defaults(&values)?;
    }
    if name == "disc_mastering" {
        crate::disc_mastering::validate_disc_mastering_defaults(&values)?;
    }
    if name == "chroma_key" {
        crate::chroma_key::validate_defaults(&Value::Object(values.clone()))?;
    }
    if name == "halftone_print" {
        crate::halftone_print::validate_defaults(&Value::Object(values.clone()))?;
    }
    if name == "privacy_pixelation" {
        let text = Value::Object(values.clone()).to_string();
        crate::privacy_pixelation::validate_defaults_str(&text)?;
    }
    if name == "oil_paint_effect" {
        crate::oil_paint::validate_defaults(&Value::Object(values.clone()))?;
    }
    if name == "posterize_effect" {
        crate::posterize_effect::validate_defaults_str(&Value::Object(values.clone()).to_string())?;
    }
    if name == "kaleidoscope" {
        crate::kaleidoscope::validate_defaults(&Value::Object(values.clone()))?;
    }
    if name == "tilt_shift" {
        crate::tilt_shift::validate_defaults(&Value::Object(values.clone()))?;
    }
    if name == "motion_blur" {
        crate::motion_blur::validate_defaults(&Value::Object(values.clone()))?;
    }
    if name == "bloom_effect" {
        bloom_media::settings(&Value::Object(values.clone()))?;
    }
    if name == "watercolor_effect" {
        crate::watercolor_effect::validate_defaults(&Value::Object(values.clone()))?;
    }
    if name == "premiere_ingest" {
        crate::premiere_ingest::validate_defaults(&values)?;
    }
    if name == "radiance_hdr_export" {
        crate::radiance_hdr::validate_defaults(&values)?;
    }
    if name == "studio_compositor" {
        reject_unknown_fields(
            &Value::Object(values.clone()),
            "studio_compositor",
            &[
                "show_file",
                "sources_file",
                "width",
                "height",
                "workers",
                "codec",
                "rate_control",
                "passes",
                "bitrate_kbps",
                "max_bitrate_kbps",
                "qp",
                "crf",
                "fps",
                "fps_num",
                "fps_den",
                "cfr",
                "profile",
                "color_space",
                "accelerator",
            ],
        )?;
        for key in ["show_file", "sources_file"] {
            if let Some(value) = values.get(key) {
                if !value.as_str().is_some_and(|path| !path.trim().is_empty()) {
                    return Err(format!("studio_compositor.{key} must be a nonblank path"));
                }
            }
        }
        for key in [
            "width",
            "height",
            "workers",
            "bitrate_kbps",
            "max_bitrate_kbps",
            "fps",
            "fps_num",
            "fps_den",
        ] {
            if let Some(value) = values.get(key) {
                if !value
                    .as_u64()
                    .is_some_and(|size| size > 0 && size <= u32::MAX as u64)
                {
                    return Err(format!(
                        "studio_compositor.{key} must be a positive 32-bit integer"
                    ));
                }
            }
        }
        if let Some(value) = values.get("passes") {
            if !matches!(value.as_u64(), Some(1 | 2)) {
                return Err("studio_compositor.passes must be 1 or 2".into());
            }
        }
        for key in ["qp", "crf"] {
            if let Some(value) = values.get(key) {
                if !value.as_u64().is_some_and(|q| q <= 51) {
                    return Err(format!(
                        "studio_compositor.{key} must be an integer from 0 to 51"
                    ));
                }
            }
        }
        if let Some(value) = values.get("cfr") {
            if !value.is_boolean() {
                return Err("studio_compositor.cfr must be a boolean".into());
            }
        }
        for key in ["codec", "rate_control", "profile", "color_space", "accelerator"] {
            if let Some(value) = values.get(key) {
                if !value.as_str().is_some_and(|s| !s.trim().is_empty()) {
                    return Err(format!("studio_compositor.{key} must be a nonblank string"));
                }
            }
        }
    }
    if !matches!(name, "restore_presets" | "scene_collections" | "disc_mastering"
        | "audio_track_splitter" | "output_projector" | "layout_scaling" | "vhs_calibration"
        | "vhs_restore" | "legacy_intake" | "workload_scheduler" | "accel_kernels"
        | "premiere_ingest")
    {
        crate::operation_contract::check(name, &Value::Object(values.clone()), true)?;
    }
    Ok(values)
}

/// Validate an operation's persisted JSON defaults string before writing it
/// to `studio.json` (shared across CLI `--settings-set`, MCP `settings_set`,
/// and the Settings tab editor).
pub(crate) fn validate_operation_defaults(name: &str, text: &str) -> R<()> {
    operation_defaults_inner(name, text, true).map(|_| ())
}

/// Validate a dotted operation setting key (such as
/// `audio_track_splitter.<field>`) against the same saved-default rules
/// enforced on whole-JSON operation defaults.
pub(crate) fn validate_dotted_operation_setting(
    key: &str,
    value: &crate::settings_registry::SettingValue,
) -> R<()> {
    if key == "subtitle_search.language" {
        disc_library::subtitle_search::language_tag(value.as_text().ok_or("Expected a language code")?)?;
    }
    if let Some(field) = key.strip_prefix("audio_track_splitter.") {
        crate::audio_track_splitter::validate_default_field(field, value.to_json())?;
    }
    if let Some(field) = key.strip_prefix("audio_ducking.") {
        crate::audio_ducking::validate_default_field(field, value.to_json())?;
    }
    if let Some(field) = key.strip_prefix("caption_burn_in.") {
        crate::caption_burn_in::validate_default_field(field, value.to_json())?;
    }
    if let Some(field) = key.strip_prefix("music_video_rip.") {
        crate::music_video_rip::validate_default_field(field, value.to_json())?;
    }
    if let Some(field) = key.strip_prefix("scene_cut.") {
        crate::scene_cut::validate_default_field(field, value.to_json())?;
    }
    if let Some(field) = key.strip_prefix("beat_analysis.") {
        crate::beat_analysis::validate_default_field(field, value.to_json())?;
    }
    if key == "ab_compare.output_fps" {
        crate::comparison::parse_output_fps(&value.to_json())?;
    }
    if let Some(field) = key.strip_prefix("disc.spoken_language_") {
        crate::sound::validate_spoken_language_field(field, &value.to_json())?;
    }
    if let Some(field) = key.strip_prefix("spectral_audio_editor.") {
        disc_library::spectral_editor_defaults::validate_default_field(field, value.to_json())?;
    }
    if let Some(field) = key.strip_prefix("audio_fingerprint.") {
        crate::audio_fingerprint::validate_default_field(field, value.to_json())?;
    }
    if let Some(field) = key.strip_prefix("cd_rip.") {
        crate::cd_rip::validate_default_field(field, value.to_json())?;
    }
    if let Some(field) = key.strip_prefix("webp_sequence.") {
        crate::webp_sequence::validate_defaults(&json!({(field): value.to_json()}))?;
    }
    if let Some(field) = key.strip_prefix("pcx_sequence.") {
        crate::pcx_sequence::validate_defaults(&json!({(field): value.to_json()}))?;
    }
    if let Some(field) = key.strip_prefix("jpeg_sequence.") {
        crate::jpeg_sequence::validate_defaults(&json!({(field): value.to_json()}))?;
    }
    if let Some(field) = key.strip_prefix("premiere_ingest.") {
        crate::premiere_ingest::validate_default_field(field, value.to_json())?;
    }
    if let Some(field) = key.strip_prefix("timecode_slate.") {
        let mut map = serde_json::Map::new();
        map.insert(field.to_owned(), value.to_json());
        crate::timecode_slate::validate_defaults(&Value::Object(map))?;
    }
    if let Some(field) = key.strip_prefix("animated_gif.") {
        let mut map = serde_json::Map::new();
        map.insert(field.to_owned(), value.to_json());
        crate::animated_gif::validate_defaults(&Value::Object(map))?;
    }
    if let Some(field) = key.strip_prefix("time_remap.") {
        let mut map = serde_json::Map::new();
        map.insert(field.to_owned(), value.to_json());
        crate::sound::validate_remap_options(&map)?;
    }
    if let Some(field) = key.strip_prefix("frame_interpolation.") {
        crate::frame_interpolation::validate_default_field(field, value.to_json())?;
    }
    if let Some(field) = key.strip_prefix("radiance_hdr_export.") {
        let mut map = serde_json::Map::new();
        map.insert(field.to_owned(), value.to_json());
        crate::radiance_hdr::validate_defaults(&map)?;
    }
    if let Some(field) = key.strip_prefix("spherical_video.") {
        crate::spherical_video::validate_default_field(field, value.to_json())?;
    }
    if let Some(field) = key.strip_prefix("audials_autotag.") {
        crate::audials_autotag::validate_default_field(field, value.to_json())?;
    }
    if let Some(field) = key.strip_prefix("delivery_presets.") {
        crate::delivery_presets::validate_default_field(field, value.to_json())?;
    }
    Ok(())
}

fn merge_widget_state_layer(
    target: &mut serde_json::Map<String, Value>,
    incoming: serde_json::Map<String, Value>,
) {
    for (key, value) in incoming {
        if key == "state" {
            if let (Some(Value::Object(dst_state)), Value::Object(src_state)) =
                (target.get_mut("state"), &value)
            {
                for (widget, widget_val) in src_state {
                    if let (Some(Value::Object(dst_widget)), Value::Object(src_widget)) =
                        (dst_state.get_mut(widget), widget_val)
                    {
                        for (field, field_val) in src_widget {
                            dst_widget.insert(field.clone(), field_val.clone());
                        }
                    } else {
                        dst_state.insert(widget.clone(), widget_val.clone());
                    }
                }
                continue;
            }
        }
        target.insert(key, value);
    }
}

/// Resolve only the local secret source. Request parameters cannot redirect
/// the server to read an arbitrary passphrase file.
pub(crate) fn stream_passphrase() -> R<Option<String>> {
    if let Some((_, value)) = crate::overrides::studio_environment("srt.passphrase")? {
        return Ok(Some(value));
    }
    let file = match crate::overrides::studio_environment("srt.passphrase_file")? {
        Some((_, value)) => value,
        None => runtime_settings()?
            .get_text("srt.passphrase_file")
            .map_err(|e| e.to_string())?,
    };
    if file.is_empty() {
        return Ok(None);
    }
    let mut input = File::open(file).map_err(|_| "Unable to open the stream passphrase file")?;
    let meta = input
        .metadata()
        .map_err(|_| "Unable to inspect the stream passphrase file")?;
    if !meta.is_file() {
        return Err("Expected a regular stream passphrase file".into());
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        if meta.permissions().mode() & 0o077 != 0 {
            return Err("Stream passphrase file must be private to its owner".into());
        }
    }
    let mut text = String::new();
    input
        .read_to_string(&mut text)
        .map_err(|_| "Unable to read the stream passphrase")?;
    Ok(Some(text.trim_end_matches(['\r', '\n']).to_owned()))
}

/// Resolve only the local RIST passphrase source (`DISC_LIBRARY_RIST_PASSPHRASE`
/// or `rist.passphrase_file`).
pub(crate) fn rist_passphrase() -> R<Option<String>> {
    if let Some((_, value)) = crate::overrides::studio_environment("rist.passphrase")? {
        return Ok(Some(value));
    }
    let file = match crate::overrides::studio_environment("rist.passphrase_file")? {
        Some((_, value)) => value,
        None => runtime_settings()?
            .get_text("rist.passphrase_file")
            .unwrap_or_default(),
    };
    if file.is_empty() {
        return Ok(None);
    }
    let mut input = File::open(file).map_err(|_| "Unable to open the RIST passphrase file")?;
    let meta = input
        .metadata()
        .map_err(|_| "Unable to inspect the RIST passphrase file")?;
    if !meta.is_file() {
        return Err("Expected a regular RIST passphrase file".into());
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        if meta.permissions().mode() & 0o077 != 0 {
            return Err("RIST passphrase file must be private to its owner".into());
        }
    }
    let mut text = String::new();
    input
        .read_to_string(&mut text)
        .map_err(|_| "Unable to read the RIST passphrase")?;
    Ok(Some(text.trim_end_matches(['\r', '\n']).to_owned()))
}

/// Pause, resume, toggle or inspect a live recording.
///
/// Without `connection` the command drives the recording running in this
/// process. With `connection` it sends the matching live studio RPC to the
/// server that owns the recording.
pub fn recording_pause_operation(x: &Value) -> R<Value> {
    use crate::recording_pause::{self, PauseAction};
    let action = match x.get("action") {
        None | Some(Value::Null) => PauseAction::Status,
        Some(Value::String(text)) => PauseAction::parse(text)?,
        Some(_) => return Err("The recording pause action must be text".into()),
    };
    let connection = match x.get("connection") {
        None | Some(Value::Null) => None,
        Some(Value::String(text)) if text.trim().is_empty() => None,
        Some(Value::String(text)) => Some(text.clone()),
        Some(_) => return Err("The recording pause connection must be a file path".into()),
    };
    if let Some(connection) = connection {
        return remote_recording_pause(&connection, action);
    }
    let controller = recording_pause::active_controller()?;
    let enabled = runtime_settings()?
        .get_bool("recording.pause_enabled")
        .unwrap_or(true);
    let status = recording_pause::perform_action(&controller, action, enabled)?;
    Ok(recording_pause::status_json(&status, Some(action)))
}

fn remote_recording_pause(
    connection: &str,
    action: crate::recording_pause::PauseAction,
) -> R<Value> {
    use crate::recording_pause::PauseAction;
    match action {
        PauseAction::Pause => call_studio_connection(connection, "capture_pause", json!({})),
        PauseAction::Resume => call_studio_connection(connection, "capture_resume", json!({})),
        PauseAction::Status => {
            let status = call_studio_connection(connection, "studio_status", json!({}))?;
            let pause = status.get("pause").cloned().unwrap_or(Value::Null);
            if pause.is_null() {
                return Err("No recording is active".into());
            }
            let mut pause = pause;
            pause["action"] = json!("status");
            Ok(pause)
        }
        PauseAction::Toggle => {
            let status = call_studio_connection(connection, "studio_status", json!({}))?;
            let paused = status
                .get("pause")
                .and_then(|pause| pause.get("paused"))
                .and_then(Value::as_bool)
                .ok_or("No recording is active")?;
            if paused {
                let mut result = call_studio_connection(connection, "capture_resume", json!({}))?;
                result["action"] = json!("toggle");
                Ok(result)
            } else {
                let mut result = call_studio_connection(connection, "capture_pause", json!({}))?;
                result["action"] = json!("toggle");
                Ok(result)
            }
        }
    }
}

fn teletext_config(x: &Value) -> R<disc_library::teletext_subtitles::Config> {
    let mut cfg = disc_library::teletext_subtitles::Config::default();
    for (name, value) in [
        ("page", &mut cfg.page),
        ("pid", &mut cfg.pid),
        ("output_pid", &mut cfg.output_pid),
    ] {
        if let Some(n) = operation_uint(x, name)? {
            *value = n.try_into().map_err(|_| format!("Invalid {name}"))?;
        }
    }
    for (name, value) in [
        ("language", &mut cfg.language),
        ("charset", &mut cfg.charset),
        ("boxes", &mut cfg.boxes),
        ("format", &mut cfg.format),
        ("timeline", &mut cfg.timeline),
        ("resource_mode", &mut cfg.resource_mode),
    ] {
        if let Some(text) = operation_text(x, name)? {
            *value = text.to_ascii_lowercase();
        }
    }
    cfg.workers = operation_uint(x, "workers")?
        .unwrap_or(0)
        .try_into()
        .map_err(|_| "Invalid worker count")?;
    cfg.final_hold_ms = operation_uint(x, "final_hold_ms")?.unwrap_or(cfg.final_hold_ms);
    cfg.validate()?;
    Ok(cfg)
}

pub(crate) fn teletext_operation(x: &Value, cancel: &std::sync::atomic::AtomicBool) -> R<Value> {
    use disc_library::teletext_subtitles::{process, Action};
    sync_memory_budget_settings()?;
    let cfg = teletext_config(x)?;
    let source = operation_path(x, "source")?.ok_or("A transport recording is required")?;
    let output = operation_path(x, "output")?;
    let action = x["action"].as_str().unwrap_or(if output.is_some() {
        "extract"
    } else {
        "inspect"
    });
    let mode = match action {
        "inspect" => Action::Inspect,
        "extract" => Action::Extract,
        "embed" => Action::Embed,
        _ => return Err("Invalid teletext action".into()),
    };
    let report = process(&source, output.as_deref(), mode, &cfg, cancel)?;
    let services: Vec<_> = report.services.iter().map(|s| json!({
        "page":s.page, "pid":s.pid, "language":s.language, "hearing_impaired":s.hearing_impaired,
        "headers":s.headers, "untimed_headers":s.untimed, "clock_error":s.clock_error,
        "cue_count":s.cues, "designation":s.designation,
    })).collect();
    let selected = report.selected.map(|i| &services[i]);
    let sample = report.cues.first().map(|cue| {
        let lines: Vec<_> = cue
            .lines
            .iter()
            .map(|line| {
                let spans: Vec<_> = line
                    .spans
                    .iter()
                    .map(|span| {
                        json!({
                            "text": span.text,
                            "color": span.style.foreground.to_ttml(),
                            "background": span.style.background.to_ttml(),
                            "size": span.style.size.key(),
                            "underline": span.style.underline,
                            "bold": span.style.bold,
                            "italic": span.style.italic,
                            "proportional": span.style.proportional,
                            "flash": span.style.flash.key(),
                        })
                    })
                    .collect();
                json!({
                    "row": line.row,
                    "column": line.column,
                    "width": line.width,
                    "height": line.height,
                    "row_background": line.row_background.to_ttml(),
                    "rtl": line.rtl,
                    "spans": spans,
                })
            })
            .collect();
        json!({
            "start_ticks": cue.start,
            "end_ticks": cue.end,
            "text": cue.text,
            "screen_background": cue.screen_background.to_ttml(),
            "lines": lines,
        })
    });
    Ok(json!({
        "operation":"teletext_subtitles", "action":action, "source":source, "output":output,
        "format":if mode == Action::Embed { "dvb_ttml" } else { &cfg.format },
        "page":selected.map(|s|&s["page"]), "pid":selected.map(|s|&s["pid"]),
        "language":selected.map(|s|&s["language"]), "services":services, "sample":sample,
        "output_pid":report.output_pid, "cue_count":report.cues.len(),
        "clock_hz":90000, "origin_pts":report.origin_pts,
        "end_ticks":report.cues.last().map(|cue|cue.end),
        "packets":report.packets, "packet_bytes":report.packet_bytes, "bytes":report.bytes,
        "damaged_symbols":report.damaged, "discontinuities":report.losses,
        "pcr_fallbacks":report.pcr_fallbacks, "workers":report.workers,
        "active_workers":report.active_workers, "resource_mode":report.resource_mode,
    }))
}

pub fn operation(name: &str, input: &str) -> R<Value> {
    execute_operation(name, input, false, None)
}

fn subtitle_operation(x: &Value, cancel: &std::sync::atomic::AtomicBool) -> R<Value> {
    use disc_library::subtitle_search::{self, Download, Request};
    let action = x["action"].as_str().unwrap_or("search");
    let delivery = x["delivery"].as_str().unwrap_or("sidecar");
    let download = match action {
        "search" => {
            if ["output", "match_id", "overwrite"].iter().any(|key| x.get(key).is_some()) {
                return Err("Choose download to save a subtitle match".into());
            }
            None
        }
        "download" => Some(Download {
            match_id: x["match_id"].as_str().ok_or("Choose a subtitle match_id before downloading")?,
            embed: delivery == "embed",
            output: x["output"].as_str().map(Path::new),
            overwrite: x["overwrite"].as_bool().unwrap_or(false),
        }),
        _ => return Err("Choose search or download".into()),
    };
    let request = Request {
        source: Path::new(x["source"].as_str().ok_or("Choose a media file")?),
        service: x["service"].as_str().unwrap_or_default(),
        online: x["online"].as_bool().unwrap_or(false),
        title: x["title"].as_str(),
        year: x["year"].as_u64().map(u32::try_from).transpose().map_err(|_| "Invalid year")?,
        language: x["language"].as_str().unwrap_or(subtitle_search::DEFAULT_LANGUAGE),
        identity: x["identity"].as_str().unwrap_or("prefer"),
        workers: usize::try_from(x["workers"].as_u64().unwrap_or(0)).map_err(|_| "Invalid worker count")?,
        resource_mode: x["resource_mode"].as_str().unwrap_or("auto"),
        timeout_ms: x["timeout_ms"].as_u64().unwrap_or(subtitle_search::DEFAULT_TIMEOUT_MS),
        max_bytes: usize::try_from(x["max_bytes"].as_u64().unwrap_or(0)).map_err(|_| "Invalid response limit")?,
        download,
    };
    let report = subtitle_search::run(&request, cancel)?;
    let matches = report.matches.iter().map(|m| json!({
        "id": m.id, "title": m.title, "year": m.year, "language": m.language,
        "release": m.release, "format": m.format, "exact_file": m.exact_file,
    })).collect::<Vec<_>>();
    let status = if report.saved.is_some() { "saved" } else if matches.is_empty() { "no_matches" } else { "matches" };
    Ok(json!({
        "action": action, "status": status, "message": report.message,
        "source": request.source, "title": report.title, "year": report.year,
        "language": report.language, "moviehash": report.moviehash, "moviebytesize": report.bytes,
        "workers": report.workers, "resource_mode": report.resource_mode.key(),
        "matches": matches, "match_id": x["match_id"], "delivery": delivery,
        "output": report.saved, "cues": report.cues,
    }))
}

pub fn operation_cancellable(
    name: &str,
    input: &str,
    cancel: &std::sync::atomic::AtomicBool,
) -> R<Value> {
    match name {
        "faded_color_restoration" => {
            sync_memory_budget_settings()?;
            let x = operation_input(name, input, false)?;
            crate::faded_color_media::operation(&x, Some(cancel))
        }
        "teleprompter_overlay" => {
            teleprompter_operation(&operation_input(name, input, false)?, Some(cancel))
        }
        "subtitle_search" => {
            sync_memory_budget_settings()?;
            subtitle_operation(&operation_input(name, input, false)?, cancel)
        }
        "audio_bitcrusher" => {
            let fields = operation_input(name, input, false)?;
            bitcrusher_operation(&fields, Some(cancel))
        }
        "replay_gain_tagging" => replay_gain_operation(input, false, cancel),
        "audio_declipping" => {
            sync_memory_budget_settings()?;
            let x = operation_input(name, input, false)?;
            crate::audio_declipping_media::operation(&x, Some(cancel))
        }
        "audio_dereverberation" => {
            sync_memory_budget_settings()?;
            let x = operation_input(name, input, false)?;
            crate::dereverberation::operation(&x, Some(cancel))
        }
        "lip_sync_correction" => {
            sync_memory_budget_settings()?;
            let x = operation_input(name, input, false)?;
            lip_sync_media::operation(&x, cancel)
        }
        crate::private_data_redaction::NAME => {
            sync_memory_budget_settings()?;
            let x = operation_input(name, input, false)?;
            crate::private_data_redaction::operation(&x, Some(cancel))
        }
        "keyframe_restoration" => {
            sync_memory_budget_settings()?;
            let x = operation_input(name, input, false)?;
            keyframe_media::operation(&x, cancel, None)
        }
        "media_version_grouping" => {
            sync_memory_budget_settings()?;
            let x = operation_input(name, input, false)?;
            crate::media_version_grouping::operation(&x, Some(cancel))
        }
        "actor_director_tag_search" => {
            sync_memory_budget_settings()?;
            let x = operation_input(name, input, false)?;
            crate::actor_director_tag_search::operation_cancellable(
                &x,
                &library_catalog_config(),
                cancel,
            )
        }
        "library_tag_naming" => {
            sync_memory_budget_settings()?;
            let x = operation_input(name, input, false)?;
            crate::library_tag_naming::operation(&x, Some(cancel))
        }
        "portable_device_transfer" => {
            sync_memory_budget_settings()?;
            let x = operation_input(name, input, false)?;
            let raw = crate::portable_device_transfer::operation_json(&x.to_string(), Some(cancel))?;
            serde_json::from_str(&raw).map_err(|e| format!("portable_device_transfer response: {e}"))
        }
        "teletext_subtitles" => {
            let x = operation_input(name, input, false)?;
            teletext_operation(&x, cancel)
        }
        "generation_loss_detection" => {
            sync_memory_budget_settings()?;
            let x = operation_input(name, input, false)?;
            crate::generation_loss_operation::operation(&x, cancel, &Default::default())
        }
        "audio_stereo_widening" => {
            let x = operation_input(name, input, false)?;
            crate::stereo_media::operation(&x, cancel)
        }
        "composition_outputs" => {
            let x = operation_input(name, input, false)?;
            crate::composition_outputs::operation(&x, Some(cancel))
        }
        "ircam_audio_import" => {
            let x = operation_input(name, input, false)?;
            crate::ircam_audio_import::operation(&x, cancel)
        }
        "combing_detection" => {
            sync_memory_budget_settings()?;
            let x = operation_input(name, input, false)?;
            crate::combing_video::operation(&x, cancel, None)
        }
        "audio_tremolo" => {
            let x = operation_input(name, input, false)?;
            crate::tremolo_media::operation(&x, cancel)
        }
        "audio_phaser" => {
            sync_memory_budget_settings()?;
            let x = operation_input(name, input, false)?;
            crate::audio_phaser::operation(&x, cancel)
        }
        "bloom_effect" => {
            let x = operation_input(name, input, false)?;
            bloom_operation(&x, cancel)
        }
        "silence_splitting" => {
            let x = operation_input(name, input, false)?;
            crate::silence_splitting::operation(&x, Some(cancel))
        }
        "audio_vibrato" => {
            sync_memory_budget_settings()?;
            let x = operation_input(name, input, false)?;
            crate::vibrato::operation(&x, Some(cancel))
        }
        "target_quality_encoding" => {
            sync_memory_budget_settings()?;
            let x = operation_input(name, input, false)?;
            crate::scene_cut::target_quality::operation(&x, Some(cancel))
        }
        "watch_folder_auto_convert" => {
            let x = operation_input(name, input, false)?;
            crate::watch_folder_convert_live::operation_with_stop(&x, Some(cancel))
        }
        "tiff_sequence_export" => {
            sync_memory_budget_settings()?;
            let x = operation_input(name, input, false)?;
            crate::tiff_sequence::operation_with_cancel(&x, Some(cancel))
        }
        "tga_sequence_export" => {
            sync_memory_budget_settings()?;
            let x = operation_input(name, input, false)?;
            crate::tga_sequence::operation_with_cancel(&x, Some(cancel))
        }
        "playback_preview_thumbnails" => {
            sync_memory_budget_settings()?;
            let x = operation_input(name, input, false)?;
            playback_preview_thumbnails_operation(&x, Some(cancel))
        }
        _ => execute_operation(name, input, false, None),
    }
}

pub fn gui_operation(name: &str, input: &str) -> R<Value> {
    execute_operation(name, input, true, None)
}

fn host_value_to_preview_json(value: &Value) -> crate::playback_preview_thumbnails::JsonValue {
    use crate::playback_preview_thumbnails::JsonValue;
    match value {
        Value::Null => JsonValue::Null,
        Value::Bool(flag) => JsonValue::Bool(*flag),
        Value::Number(number) => {
            if let Some(u) = number.as_u64() {
                JsonValue::UInt(u)
            } else if let Some(i) = number.as_i64() {
                JsonValue::Int(i)
            } else if let Some(f) = number.as_f64().filter(|n| n.is_finite()) {
                JsonValue::Float(f)
            } else {
                JsonValue::Null
            }
        }
        Value::String(text) => JsonValue::String(text.clone()),
        Value::Array(items) => {
            JsonValue::Array(items.iter().map(host_value_to_preview_json).collect())
        }
        Value::Object(entries) => JsonValue::Object(
            entries
                .iter()
                .map(|(k, v)| (k.clone(), host_value_to_preview_json(v)))
                .collect(),
        ),
    }
}

fn preview_json_to_host_value(value: crate::playback_preview_thumbnails::JsonValue) -> Value {
    use crate::playback_preview_thumbnails::JsonValue;
    match value {
        JsonValue::Null => Value::Null,
        JsonValue::Bool(flag) => Value::Bool(flag),
        JsonValue::UInt(u) => Value::from(u),
        JsonValue::Int(i) => Value::from(i),
        JsonValue::Float(f) => Value::from(f),
        JsonValue::String(text) => Value::String(text),
        JsonValue::Array(items) => {
            Value::Array(items.into_iter().map(preview_json_to_host_value).collect())
        }
        JsonValue::Object(entries) => Value::Object(
            entries
                .into_iter()
                .map(|(k, v)| (k, preview_json_to_host_value(v)))
                .collect(),
        ),
    }
}

pub(crate) fn playback_preview_thumbnails_operation(
    fields: &Value,
    cancel: Option<&std::sync::atomic::AtomicBool>,
) -> R<Value> {
    let request = host_value_to_preview_json(fields);
    let response = crate::playback_preview_thumbnails::operation_value(&request, cancel)?;
    Ok(preview_json_to_host_value(response))
}

pub(crate) fn teleprompter_operation(
    fields: &Value,
    cancel: Option<&std::sync::atomic::AtomicBool>,
) -> R<Value> {
    sync_memory_budget_settings()?;
    crate::teleprompter_overlay::operation_with_cancel(fields, cancel)
}

pub(crate) fn bitcrusher_operation(
    x: &Value,
    cancel: Option<&std::sync::atomic::AtomicBool>,
) -> R<Value> {
    sync_memory_budget_settings()?;
    use disc_library::audio_bitcrusher::{BitOp, Dither, LowBitMode, Settings};
    let count = |key: &str| -> R<usize> {
        x[key].as_u64().and_then(|n| usize::try_from(n).ok())
            .ok_or_else(|| format!("Invalid {key}"))
    };
    let float = |key: &str| -> R<f64> {
        x[key].as_f64().ok_or_else(|| format!("Invalid {key}"))
    };
    let preview = x["action"] == "preview";
    let output = x["output"].as_str().map(Path::new);
    if preview && (output.is_some() || x["overwrite"] == true) {
        return Err("Preview does not write a file. Omit output and overwrite.".into());
    }
    let request = crate::bitcrusher_media::Request {
        source: Path::new(x["source"].as_str().ok_or("Missing source")?),
        output: if preview { None } else { Some(output.ok_or("Missing output")?) },
        settings: Settings {
            bit_depth: float("bit_depth")?,
            rate_divisor: float("rate_divisor")?,
            downsample_hz: float("downsample_hz")?,
            dither: Dither::parse(x["dither"].as_str().ok_or("Invalid dither")?)?,
            low_bit_mode: LowBitMode::parse(x["low_bit_mode"].as_str().ok_or("Invalid low_bit_mode")?)?,
            bit_op: BitOp::parse(x["bit_op"].as_str().ok_or("Invalid bit_op")?)?,
            bit_mask: x["bit_mask"].as_u64().ok_or("Invalid bit_mask")?,
            bit_copy_source: u32::try_from(x["bit_copy_source"].as_u64().ok_or("Invalid bit_copy_source")?)
                .map_err(|_| "Invalid bit_copy_source")?,
            in_gain_db: float("in_gain_db")?,
            out_gain_db: float("out_gain_db")?,
            smooth: float("smooth")?,
            scale: float("scale")?,
            jitter: float("jitter")?,
            hp_cutoff_hz: float("hp_cutoff_hz")?,
            lp_cutoff_hz: float("lp_cutoff_hz")?,
            seed: x["seed"].as_u64().ok_or("Invalid seed")?,
            mix: float("mix")?,
        },
        track: x.get("track").map(|_| count("track")).transpose()?,
        overwrite: x["overwrite"] == true,
        hardware: x["hardware"] == true,
        bitrate_kbps: u32::try_from(count("bitrate_kbps")?).map_err(|_| "Invalid bitrate_kbps")?,
        workers: count("workers")?,
        buffer_frames: count("buffer_frames")?,
        mode: crate::memory_budget::ResourceMode::parse_strict(x["resource_mode"].as_str().unwrap_or("auto")),
    };
    let report = request.run(cancel)?;
    let tracks: Vec<_> = report.tracks.iter().map(|t| json!({
        "track":t.index, "channels":t.channels, "frames":t.frames, "sample_rate":t.rate,
        "effective_rate_hz":t.effective_rate_hz,
        "buffer_frames":t.buffer_frames, "peak":t.peak, "changed_samples":t.changed,
    })).collect();
    Ok(json!({
        "action":if preview { "preview" } else { "render" },
        "source":request.source, "output":request.output, "output_bytes":report.bytes,
        "audio_tracks":report.audio_tracks, "video_preserved":report.video_preserved,
        "tracks":tracks, "bit_depth":x["bit_depth"], "rate_divisor":x["rate_divisor"],
        "downsample_hz":x["downsample_hz"], "low_bit_mode":x["low_bit_mode"],
        "bit_op":x["bit_op"], "bit_mask":x["bit_mask"], "bit_copy_source":x["bit_copy_source"],
        "in_gain_db":x["in_gain_db"], "out_gain_db":x["out_gain_db"],
        "smooth":x["smooth"], "scale":x["scale"], "jitter":x["jitter"],
        "hp_cutoff_hz":x["hp_cutoff_hz"], "lp_cutoff_hz":x["lp_cutoff_hz"],
        "dither":x["dither"], "seed":x["seed"], "mix":x["mix"],
        "workers":report.workers, "workers_used":report.participants,
        "resource_mode":report.mode.key(),
        "monitor":report.monitor.map(|m| json!({"backend":m.backend,
            "hardware_active":m.hardware_active, "frames":m.samples_written, "rate":m.sample_rate})),
    }))
}

pub(crate) fn bitcrusher_panel_defaults() -> R<Value> {
    merged_operation_fields("audio_bitcrusher", &json!({}), true, true)
}

pub(crate) fn replay_gain_operation(
    input: &str,
    gui: bool,
    cancel: &std::sync::atomic::AtomicBool,
) -> R<Value> {
    sync_memory_budget_settings()?;
    let request = operation_input("replay_gain_tagging", input, gui)?;
    crate::replay_gain_tagging::operation(&request, cancel)
}

pub fn gui_watch_folder_auto_convert(
    input: &str,
    stop: &std::sync::atomic::AtomicBool,
    on_progress: &mut (dyn FnMut(Value) + Send),
) -> R<Value> {
    let x = operation_input("watch_folder_auto_convert", input, true)?;
    crate::watch_folder_convert_live::watch_gui_stream(&x, stop, on_progress)
}

pub fn gui_photo_slideshow(input: &str, progress: &crate::photo_slideshow::Progress) -> R<Value> {
    execute_operation("photo_slideshow", input, true, Some(progress))
}

pub fn gui_disc_mastering(
    input: &str,
    on_progress: &mut dyn FnMut(crate::disc_mastering::MasteringProgress),
) -> R<Value> {
    let x = operation_input("disc_mastering", input, true)?;
    crate::disc_mastering::operation_with_progress(&x, on_progress)
}

pub fn gui_iso_archive(
    input: &str,
    on_progress: &mut dyn FnMut(crate::iso_archive::Progress),
) -> R<Value> {
    let x = operation_input("iso_archive", input, true)?;
    crate::iso_archive::operation_with_progress(&x, on_progress)
}

fn request_value(name: &str, input: &str) -> R<Value> {
    reject_duplicate_json_keys(input)?;
    let request = serde_json::from_str(input).map_err(|e| e.to_string())?;
    crate::net::normalize_operation(name, &request)
}

pub(crate) fn operation_input(name: &str, input: &str, gui: bool) -> R<Value> {
    operation_fields(name, &request_value(name, input)?, gui)
}

/// Keep field paths and existing engine diagnostics together on every route.
/// The rejected operation must never run to produce its refusal.
pub(crate) fn operation_error(name: &str, request: &Value, error: String) -> String {
    let Some(fields) = request.as_object() else {
        return error;
    };
    let detail = match name {
        "memory_budget" => match request["action"].as_str() {
            Some(action @ ("load" | "touch" | "unload")) => {
                budget_module_name(request, action).map(|_| ())
            }
            _ => Ok(()),
        },
        "audio_track_splitter" => crate::audio_track_splitter::validate_policy(request),
        "spectral_audio_editor" => crate::spectral_audio_editor::validate_policy(request),
        "audio_fingerprint" => crate::audio_fingerprint::validate_policy(request),
        "audio_loudness" | "audio_mastering" | "audio_route" | "speech_boost"
        | "spoken_language" | "live_voice_chain" => {
            crate::sound::validate_saved_audio_operation_defaults(name, fields)
        }
        "restore_presets" => validate_strict_operation_fields(name, fields)
            .and_then(|_| crate::restore_presets::validate_options(request)),
        "capture_performance"
        | "captions"
        | "streaming_outputs"
        | "composition_outputs"
        | "recording_pause"
        | "ab_compare"
        | "library_export" => validate_strict_operation_fields(name, fields),
        "library_search" | "media_metadata" | "actor_director_tag_search" => {
            validate_strict_operation_fields(name, fields)
        }
        "preview_viewport" => crate::preview_viewport::validate_request_fields(request),
        "per_app_audio" => crate::per_app_audio::validate_request(request),
        "watch_folder_auto_convert" => {
            let action_check = match request.get("action").and_then(Value::as_str) {
                Some(action) => {
                    let trimmed = action.trim();
                    if !trimmed.is_empty()
                        && !matches!(
                            trimmed,
                            "status"
                                | "list"
                                | "scan"
                                | "run"
                                | "watch"
                                | "stop"
                                | "cancel"
                                | "retry"
                        )
                    {
                        Err(format!(
                            "Unknown watch-folder auto-convert action \"{trimmed}\"; use status, list, scan, run, watch, stop, cancel or retry"
                        ))
                    } else {
                        Ok(())
                    }
                }
                None => Ok(()),
            };
            action_check.and_then(|()| {
                if let Some(profile) = request.get("delivery_profile").and_then(Value::as_str) {
                    let trimmed = profile.trim();
                    if !trimmed.is_empty()
                        && crate::delivery_profiles::PlaybackProfile::from_id(trimmed).is_none()
                    {
                        return Err(format!("Unknown delivery profile \"{trimmed}\""));
                    }
                }
                Ok(())
            })
        }
        "time_remap" => {
            let mut normalized = fields.clone();
            if let Some(source) = normalized.remove("source_path") {
                if normalized
                    .get("source")
                    .is_some_and(|other| other != &source)
                {
                    Err("Conflicting source and source_path".into())
                } else {
                    normalized.insert("source".into(), source);
                    crate::sound::validate_remap_options(&normalized)
                }
            } else {
                crate::sound::validate_remap_options(&normalized)
            }
        }
        "frame_interpolation" => crate::frame_interpolation::validate_request(request),
        _ => Ok(()),
    };
    match detail {
        Err(reason) if reason != error => format!("{error}: {reason}"),
        _ => error,
    }
}

pub(crate) fn operation_fields(name: &str, request: &Value, gui: bool) -> R<Value> {
    // Configuration is a patch. Keep absent fields absent so concurrent
    // changes survive and saved preferences can never clear history.
    if name == "job_notifications" {
        crate::operation_contract::check(name, request, false)?;
        return Ok(request.clone());
    }
    // The save locations are a patch too: a configure call only changes the
    // locations it names, and a preview or status reads without writing.
    if name == "save_locations" {
        crate::operation_contract::check(name, request, false)?;
        return Ok(request.clone());
    }
    merged_operation_fields(name, request, gui, false)
}

/// Resolve the same defaults as execution before the operator has selected media.
pub(crate) fn voice_panel_defaults() -> R<Value> {
    merged_operation_fields("live_voice_chain", &serde_json::json!({}), true, true)
}

pub(crate) fn quality_panel_defaults() -> R<Value> {
    merged_operation_fields("target_quality_encoding", &json!({}), true, true)
}

pub(crate) fn color_restoration_defaults() -> R<Value> {
    merged_operation_fields("faded_color_restoration", &json!({}), true, true)
}

pub(crate) fn subtitle_panel_defaults() -> R<Value> {
    merged_operation_fields("subtitle_search", &json!({}), true, true)
}

pub(crate) fn lip_sync_defaults() -> R<Value> {
    merged_operation_fields("lip_sync_correction", &json!({}), true, true)
}

pub(crate) fn gui_lip_sync(input: &str, cancel: &std::sync::atomic::AtomicBool) -> R<Value> {
    sync_memory_budget_settings()?;
    let fields = operation_input("lip_sync_correction", input, true)?;
    lip_sync_media::operation(&fields, cancel)
}

pub(crate) fn version_panel_defaults() -> R<Value> {
    merged_operation_fields("media_version_grouping", &json!({}), true, true)
}

pub(crate) fn generation_panel_defaults() -> R<Value> {
    merged_operation_fields("generation_loss_detection", &json!({}), true, true)
}

pub(crate) fn gui_generation_loss(
    input: &str,
    progress: &crate::generation_loss_operation::Progress,
) -> R<Value> {
    sync_memory_budget_settings()?;
    let fields = operation_input("generation_loss_detection", input, true)?;
    crate::generation_loss_operation::operation(&fields, &progress.cancel, &progress.frames)
}

pub(crate) fn stereo_panel_defaults() -> R<Value> {
    merged_operation_fields("audio_stereo_widening", &json!({}), true, true)
}

pub(crate) fn ircam_panel_defaults() -> R<Value> {
    merged_operation_fields("ircam_audio_import", &json!({}), true, true)
}

pub(crate) fn keyframe_panel_defaults() -> R<Value> {
    merged_operation_fields("keyframe_restoration", &json!({}), true, true)
}

pub(crate) fn gui_keyframe_restoration(
    input: &str,
    progress: &keyframe_media::Progress,
) -> R<Value> {
    sync_memory_budget_settings()?;
    let fields = operation_input("keyframe_restoration", input, true)?;
    keyframe_media::operation(&fields, &progress.cancel, Some(progress))
}

pub(crate) fn combing_panel_defaults() -> R<Value> {
    merged_operation_fields("combing_detection", &json!({}), true, true)
}

pub(crate) fn gui_combing_detection(
    input: &str,
    progress: &crate::combing_video::Progress,
) -> R<Value> {
    sync_memory_budget_settings()?;
    let fields = operation_input("combing_detection", input, true)?;
    crate::combing_video::operation(&fields, &progress.cancel, Some(progress))
}

pub(crate) fn tremolo_panel_defaults() -> R<Value> {
    merged_operation_fields("audio_tremolo", &json!({}), true, true)
}

pub(crate) fn phaser_panel_defaults() -> R<Value> {
    merged_operation_fields("audio_phaser", &json!({}), true, true)
}

#[path = "bloom_media.rs"]
mod bloom_media;

pub(crate) fn bloom_operation(input: &Value, cancel: &std::sync::atomic::AtomicBool) -> R<Value> {
    sync_memory_budget_settings()?;
    bloom_media::operation(input, Some(cancel))
}

pub(crate) fn bloom_panel_defaults() -> R<Value> {
    merged_operation_fields("bloom_effect", &json!({}), true, true)
}

pub(crate) fn bloom_preview(input: &Value) -> R<bloom_media::Preview> {
    sync_memory_budget_settings()?;
    let request = merged_operation_fields("bloom_effect", input, true, true)?;
    bloom_media::preview(&request)
}

pub(crate) fn silence_panel_defaults() -> R<Value> {
    merged_operation_fields("silence_splitting", &json!({}), true, true)
}

pub(crate) fn vibrato_panel_defaults() -> R<Value> {
    merged_operation_fields("audio_vibrato", &json!({}), true, true)
}

pub(crate) fn gui_target_quality(
    input: &str,
    progress: &crate::scene_cut::target_quality::Progress,
) -> R<Value> {
    sync_memory_budget_settings()?;
    let fields = operation_input("target_quality_encoding", input, true)?;
    crate::scene_cut::target_quality::encode(&fields, Some(&progress.cancel), Some(progress))
}

fn merged_operation_fields(name: &str, request: &Value, gui: bool, defaults: bool) -> R<Value> {
    use crate::*;
    use settings_registry::{Origin, OPERATIONS};
    let settings = runtime_settings()?;
    let built_in = OPERATIONS
        .iter()
        .find(|op| op.0 == name)
        .ok_or("Unknown operation")?;
    let mut fields = serde_json::from_str::<serde_json::Map<String, Value>>(built_in.2)
        .map_err(|e| e.to_string())?;
    let mut explicit = request
        .as_object()
        .ok_or("Expected an argument object")?
        .clone();
    if name == "autopilot" {
        autopilot::validate_fields(&explicit, false)?;
    }
    // Report unknown keys even when an action-specific validator would
    // otherwise stop at a missing discriminator.
    if matches!(
        name,
        "library_catalog" | "streaming_outputs" | "per_app_audio"
    ) && !explicit.contains_key("action")
    {
        crate::operation_contract::check(name, request, false)?;
    }
    if name == "per_app_audio"
        && explicit
            .get("action")
            .and_then(Value::as_str)
            .is_some_and(|s| s.trim().eq_ignore_ascii_case("start"))
    {
        // The saved capture preferences fill the request fields the caller
        // omits; a field the request names itself is left alone. This runs
        // before the GUI merge drains the request, so the check holds on
        // both the CLI and the served paths.
        for (field, key) in [
            ("mode", "capture.per_app_audio_mode"),
            ("bit_depth", "capture.per_app_audio_bit_depth"),
            ("bitrate_kbps", "capture.per_app_audio_bitrate_kbps"),
            ("format", "capture.per_app_audio_format"),
            ("mute_speakers", "capture.mute_speakers_while_recording"),
            ("audio_source", "capture.audio_source"),
            ("sample_rate", "capture.per_app_audio_sample_rate_hz"),
            ("channel_layout", "capture.per_app_audio_channel_layout"),
            ("channels", "capture.per_app_audio_channels"),
        ] {
            if explicit.contains_key(field) {
                continue;
            }
            if field == "channel_layout"
                && (explicit.contains_key("channels") || explicit.contains_key("channel_map"))
            {
                continue;
            }
            if field == "channels"
                && (explicit.contains_key("channel_layout") || explicit.contains_key("channel_map"))
            {
                continue;
            }
            let (saved, origin) = settings.get_with_origin(key).map_err(|e| e.to_string())?;
            if origin == Origin::BuiltInDefault {
                continue;
            }
            if matches!(field, "sample_rate" | "channels") && saved.as_int() == Some(0) {
                continue;
            }
            if field == "channel_layout" && saved.as_text() == Some("source") {
                continue;
            }
            // A legacy saved exclusion meant PID-only. Never broaden a saved recording.
            let value = if field == "mode" && saved.as_text() == Some("exclude_tree") {
                json!("single_pid")
            } else {
                saved.to_json()
            };
            fields.insert(field.into(), value);
        }
    }
    if matches!(
        name,
        "network_delivery"
            | "dlna"
            | "memory_budget"
            | "library_catalog"
            | "per_app_audio"
            | "output_projector"
            | "audio_track_splitter"
            | "music_video_rip"
            | "radio_recorder"
            | "radio_song_history"
            | "radio_hub"
            | "audials_autotag"
            | "podcast_hub"
            | "audiobook_hub"
            | "restore_presets"
            | "recording_pause"
            | "ab_compare"
            | "color_scopes"
            | "caption_burn_in"
            | "spherical_video"
            | "clip_color_match"
            | "library_export"
            | "media_version_grouping"
            | "library_tag_naming"
            | "portable_device_transfer"
            | "library_search"
            | "actor_director_tag_search"
            | "delivery_presets"
            | "captions"
            | "timecode_slate"
            | "render_delay"
            | "source_scroll"
            | "streaming_outputs"
            | "composition_outputs"
            | "stream_health"
            | "jpeg2000"
            | "live_chapter_markers"
            | "scene_collections"
            | "studio_compositor"
            | "scene_cut"
            | "beat_analysis"
            | "whep_studio"
            | "sdi_input"
            | "radio_podcast"
            | "chroma_key"
            | "broadcast_capture"
            | "capture_performance"
            | "audio_loudness"
            | "audio_mastering"
            | "audio_route"
            | "vc3_codec"
            | "universal_auto_capture"
            | "speech_boost"
            | "spoken_language"
            | "audio_ducking"
            | "web_page"
            | "motion_tracking_masks"
            | "game_capture"
            | "loudness_normalizer"
            | "video_stabilizer"
            | "live_voice_chain"
            | "spectral_audio_editor"
            | "midi_control"
            | "premiere_ingest"
            | "bmp_sequence"
            | "audio_fingerprint"
            | "halftone_print"
            | "privacy_pixelation"
            | "oil_paint_effect"
            | "posterize_effect"
            | "kaleidoscope"
            | "tilt_shift"
            | "motion_blur"
            | "watercolor_effect"
            | "emboss_effect"
            | "psd_sequence"
            | "library_playlists"
            | "farbfeld_sequence"
            | "dds_sequence"
            | "sgi_rgb_sequence"
            | "subtitle_image_recognition"
    ) {
        validate_strict_operation_fields(name, &explicit)?;
    }
    if name == "layout_scaling" {
        crate::scaling_widgets::validate_explicit_layout_request(&Value::Object(explicit.clone()))?;
    }
    crate::operation_contract::check(name, request, defaults)
        .map_err(|error| operation_error(name, request, error))?;
    if name == crate::private_data_redaction::NAME && !defaults {
        crate::private_data_redaction::validate_fields(&explicit)?;
    }
    if name == "audio_dereverberation" && !defaults {
        crate::dereverberation::validate_request(request)?;
    }
    if matches!(
        name,
        "video_filters"
            | "keyframe_motion"
            | "motion_graphics"
            | "interchange_atoms"
            | "studio_audio_mixer"
            | "mixer_widgets"
            | "audio_restoration"
            | "time_remap"
            | "multicam_sync"
            | "scene_transitions"
            | "timeline_edl"
            | "nested_sequences"
            | "spherical_video"
            | "frame_interpolation"
    ) {
        if let Some(source) = explicit.remove("source_path") {
            if explicit.get("source").is_some_and(|other| other != &source) {
                return Err("Conflicting source and source_path".into());
            }
            explicit.insert("source".into(), source);
        }
    }
    let action_allowed = if name == "color_scopes" {
        let action = explicit
            .get("action")
            .and_then(Value::as_str)
            .ok_or("The request carries no action")?;
        Some(crate::color_scopes::allowed_fields_for_action(action)?)
    } else if name == "clip_color_match" {
        let action = explicit
            .get("action")
            .and_then(Value::as_str)
            .ok_or("The request carries no action")?;
        Some(crate::clip_color_match::allowed_fields_for_action(action)?)
    } else if name == "dds_sequence" {
        // The three actions of a texture sequence read different fields, and
        // most of them are settings. A saved compression, header or naming
        // preference would otherwise reach an import that never reads one and
        // be refused there, so the fields an action does not read are dropped
        // before the saved settings are merged in.
        let action = explicit
            .get("action")
            .and_then(Value::as_str)
            .unwrap_or("export");
        let allowed = crate::dds_sequence::allowed_fields_for_action(action)?;
        fields.retain(|key, _| allowed.contains(&key.as_str()));
        Some(allowed)
    } else if name == "composition_outputs" {
        // Every composition action reads its own fields, and a saved budget or
        // destination would otherwise reach an action that never reads one and
        // be refused there. The fields an action does not read are dropped
        // before the saved settings are merged in.
        let action = explicit
            .get("action")
            .and_then(Value::as_str)
            .unwrap_or("status");
        let allowed = crate::composition_outputs::allowed_fields_for_action(action)?;
        fields.retain(|key, _| allowed.contains(&key.as_str()));
        Some(allowed)
    } else {
        None
    };
    if let Some(allowed) = action_allowed {
        fields.retain(|key, _| allowed.contains(&key.as_str()));
    }
    // The scene-cut detector reads a different field set per action, and a
    // saved default is a standing threshold document that never names the
    // picture, the destination or the replace switch.
    let scene_cut_allowed = if name == "scene_cut" {
        let action = explicit
            .get("action")
            .and_then(Value::as_str)
            .unwrap_or("analyze");
        let allowed = crate::scene_cut::allowed_fields_for_action(action)?;
        fields.retain(|key, _| allowed.contains(&key.as_str()));
        Some(allowed)
    } else {
        None
    };
    // The farbfeld import reads a different field set from the export, and a
    // saved shape setting the import does not read is left out rather than
    // carried into a request the import would refuse.
    let farbfeld_allowed = if name == "farbfeld_sequence" {
        let action = explicit
            .get("action")
            .and_then(Value::as_str)
            .unwrap_or("export");
        let allowed = crate::farbfeld_sequence::allowed_fields_for_action(action)?;
        Some(allowed.to_vec())
    } else {
        None
    };
    // The beat and tempo analyzer reads a different field set per action,
    // and a saved default is a standing settings document that never names
    // the source, the destination or the replace switch.
    let beat_analysis_allowed = if name == "beat_analysis" {
        let action = explicit
            .get("action")
            .and_then(Value::as_str)
            .unwrap_or("analyze");
        let allowed = crate::beat_analysis::allowed_fields_for_action(action)?;
        fields.retain(|key, _| allowed.contains(&key.as_str()));
        Some(allowed)
    } else {
        None
    };
    let library_export_allowed = if name == "library_export" {
        let action = explicit
            .get("action")
            .and_then(Value::as_str)
            .unwrap_or("scan");
        let allowed = crate::library_export::allowed_fields_for_action(action)?;
        fields.retain(|key, _| allowed.contains(&key.as_str()));
        Some(allowed)
    } else {
        None
    };
    // The library naming rules read a different field set per action, so a
    // saved default is dropped for the fields the action does not read.
    let library_tag_naming_allowed = if name == "library_tag_naming" {
        let action = explicit
            .get("action")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|text| !text.is_empty())
            .map(|text| text.to_ascii_lowercase())
            .unwrap_or_else(|| "list".to_owned());
        let allowed = crate::library_tag_naming::allowed_fields_for_action(&action)?;
        fields.retain(|key, _| allowed.contains(&key.as_str()));
        Some(allowed)
    } else {
        None
    };
    // The library search reads a different field set per action, so a saved
    // default is dropped for the fields the action does not read.
    let library_search_allowed = if name == "library_search" {
        let action = explicit
            .get("action")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|text| !text.is_empty())
            .map(str::to_ascii_lowercase)
            .unwrap_or_else(|| "search".to_owned());
        let has_saved = explicit
            .get("saved")
            .and_then(Value::as_str)
            .is_some_and(|text| !text.trim().is_empty());
        let has_explicit_include_nfo = explicit.contains_key("include_nfo")
            || explicit
                .get("filters")
                .and_then(Value::as_object)
                .is_some_and(|filters| filters.contains_key("include_nfo"));
        if action == "save" || (action == "search" && has_saved) {
            if !explicit.contains_key("include_nfo") {
                fields.remove("include_nfo");
            }
        } else if !has_explicit_include_nfo {
            if let Ok((saved, origin)) = settings.get_with_origin("library.credits.include_nfo") {
                if origin != Origin::BuiltInDefault {
                    fields.insert("include_nfo".into(), saved.to_json());
                }
            }
        }
        let allowed = crate::library_search::allowed_fields_for_action(&action)?;
        fields.retain(|key, _| allowed.contains(&key.as_str()));
        Some(allowed)
    } else if name == "actor_director_tag_search" {
        for (field, key) in [
            ("online", "library.credits.online_enabled"),
            ("metadata_source", "library.credits.metadata_source"),
            ("timeout_ms", "library.credits.timeout_ms"),
            ("conflict_policy", "library.credits.conflict_policy"),
            ("workers", "library.credits.workers"),
            ("source_workers", "library.credits.source_workers"),
            ("include_nfo", "library.credits.include_nfo"),
            ("write_nfo", "library.credits.write_nfo"),
        ] {
            if explicit.contains_key(field)
                || (field == "source_workers" && explicit.contains_key("workers"))
            {
                continue;
            }
            if let Ok((saved, origin)) = settings.get_with_origin(key) {
                if origin != Origin::BuiltInDefault {
                    fields.insert(field.into(), saved.to_json());
                }
            }
        }
        let action = explicit
            .get("action")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|text| !text.is_empty())
            .map(str::to_ascii_lowercase)
            .unwrap_or_else(|| "search".to_owned());
        let allowed = crate::actor_director_tag_search::allowed_fields_for_action(&action)?;
        fields.retain(|key, _| allowed.contains(&key.as_str()));
        Some(allowed)
    } else {
        None
    };
    // The song history reads a different field set per action, so a saved
    // default is dropped for the fields the action does not read.
    let radio_song_history_allowed = if name == "radio_song_history" {
        let action = explicit
            .get("action")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|text| !text.is_empty())
            .unwrap_or("status");
        let allowed = crate::radio_song_history::allowed_fields_for_action(action)?;
        fields.retain(|key, _| allowed.iter().any(|allowed_field| allowed_field == key));
        Some(allowed)
    } else {
        None
    };
    // The portable transfer reads a different field set per action, so a
    // saved default is dropped for the fields the action does not read. The
    // action defaults to "scan", the same default the module itself applies
    // to a request without an action.
    let portable_device_transfer_allowed = if name == "portable_device_transfer" {
        let action = explicit
            .get("action")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|text| !text.is_empty())
            .map(str::to_ascii_lowercase)
            .unwrap_or_else(|| "scan".to_owned());
        let allowed = crate::portable_device_transfer::allowed_fields_for_action(&action)?;
        fields.retain(|key, _| allowed.contains(&key.as_str()));
        Some(allowed)
    } else {
        None
    };
    // The caption burn-in action is optional, so the request without one
    // takes the report action's field list; the request itself is validated
    // against the same list before it reaches the operation.
    let caption_burn_in_allowed = if name == "caption_burn_in" {
        let action = explicit
            .get("action")
            .and_then(Value::as_str)
            .unwrap_or("report");
        let allowed = crate::caption_burn_in::allowed_fields_for_action(action)?;
        fields.retain(|key, _| allowed.contains(&key.as_str()));
        Some(allowed)
    } else {
        None
    };
    // The timecode burn-in reads a different set of fields for each action,
    // so the fields the action does not read are dropped before the defaults
    // and the saved settings are merged in.
    let timecode_slate_allowed = if name == "timecode_slate" {
        let action = explicit
            .get("action")
            .and_then(Value::as_str)
            .ok_or("The request carries no action")?;
        let allowed = crate::timecode_slate::allowed_fields_for_action(action)?;
        fields.retain(|key, _| allowed.contains(&key.as_str()));
        Some(allowed)
    } else {
        None
    };
    // The layered document sequence reads a different set of fields for each
    // action, so a saved setting that the action does not read is left out
    // rather than carried into a request the action would refuse.
    let (psd_sequence_allowed, psd_sequence_is_import) = if name == "psd_sequence" {
        let action = explicit
            .get("action")
            .and_then(Value::as_str)
            .unwrap_or("export");
        let is_import = action == "import";
        let allowed = crate::psd_sequence::allowed_fields_for_action(action)?;
        fields.retain(|key, _| allowed.contains(&key.as_str()));
        if is_import {
            fields.remove("codec");
            fields.remove("bitrate_kbps");
        }
        (Some(allowed), is_import)
    } else {
        (None, false)
    };
    // The library playlist reads a different set of fields for each action,
    // so a saved setting the action does not read is left out rather than
    // carried into a request the action would refuse.
    let library_playlists_allowed = if name == "library_playlists" {
        let action = explicit
            .get("action")
            .and_then(Value::as_str)
            .unwrap_or("status");
        let allowed = crate::library_playlists::allowed_fields_for_action(action)?;
        fields.retain(|key, _| allowed.contains(&key.as_str()));
        Some(allowed)
    } else {
        None
    };
    // A Targa sequence reads one picture source or one timeline edit, so a
    // saved path of the kind the request does not name is dropped rather than
    // carried into a request that would refuse both at once.
    let tga_sequence_excluded = if name == "tga_sequence_export" {
        let named = |key: &str| {
            explicit
                .get(key)
                .and_then(Value::as_str)
                .is_some_and(|value| !value.trim().is_empty())
        };
        if named("timeline") {
            Some(vec!["source".to_owned()])
        } else if named("source") {
            Some(vec!["timeline".to_owned()])
        } else {
            None
        }
    } else {
        None
    };
    let delivery_action = if name == "network_delivery" {
        explicit
            .get("action")
            .and_then(Value::as_str)
            .unwrap_or("deliver")
            .to_owned()
    } else {
        String::new()
    };
    let output_projector_action = if name == "output_projector" {
        explicit
            .get("action")
            .and_then(Value::as_str)
            .unwrap_or("status")
            .to_owned()
    } else {
        String::new()
    };
    // The request keys the caller named, kept because the GUI path consumes
    // the request map before the settings merge: for an operation whose
    // saved settings are defaults rather than redirects, a field the panel
    // names itself must survive the merge.
    let midi_control_action = if name == "midi_control" {
        explicit
            .get("action")
            .and_then(Value::as_str)
            .unwrap_or("state")
            .to_owned()
    } else {
        String::new()
    };
    let named_request_keys: Vec<String> = if gui
        && matches!(
            name,
            "restore_presets"
                | "studio_compositor"
                | "midi_control"
                | "premiere_ingest"
                | "watch_folder_auto_convert"
        )
    {
        explicit.keys().cloned().collect()
    } else {
        Vec::new()
    };
    // The preset the caller named, kept for the same reason: a named preset
    // fills the fields the caller left unset, and the GUI path consumes the
    // request map before the settings merge.
    let caller_preset: Option<String> = explicit
        .get("preset")
        .and_then(Value::as_str)
        .map(str::to_owned);
    let restore_presets_geometry_or_omitted = name == "restore_presets"
        && (explicit.get("action").is_none()
            || (explicit.get("action").and_then(Value::as_str) == Some("plan")
                && !explicit.contains_key("source")
                && (explicit.contains_key("width")
                    || explicit.contains_key("height")
                    || explicit.contains_key("target"))));
    let scene_collections_action = if name == "scene_collections" {
        Some(
            explicit
                .get("action")
                .and_then(Value::as_str)
                .map(|raw| crate::scene_collections::normalize_action(raw))
                .transpose()?
                .unwrap_or("list"),
        )
    } else {
        None
    };
    let delivery_presets_action = if name == "delivery_presets" {
        explicit
            .get("action")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_owned)
    } else {
        None
    };
    if gui
        && !matches!(
            name,
            "library_export"
                | "library_search"
                | "actor_director_tag_search"
                | "live_voice_chain"
                | "audio_bitcrusher"
                | "audio_dereverberation"
                | "audio_vibrato"
                | "audio_phaser"
                | "audio_stereo_widening"
                | "ircam_audio_import"
                | "audio_tremolo"
                | "au_import"
                | "media_version_grouping"
                | "portable_device_transfer"
                | "bloom_effect"
                | "audio_declipping"
                | "watch_state"
                | "subtitle_search"
                | "dvd_nav"
                | "dvd_remote"
                | "color_scopes"
                | "rolling_shutter"
                | "faded_color_restoration"
                | "live_private_data_redaction"
                | "teletext_subtitles"
                | "combing_detection"
                | "silence_splitting"
                | "caption_burn_in"
                | "teleprompter_overlay"
                | "clip_color_match"
                | "timecode_slate"
                | "disc_mastering"
                | "legacy_intake"
                | "preview_viewport"
                | "ad_breaks"
                | "photo_slideshow"
                | "audio_fingerprint"
                | "audio_visualization"
                | "recording_recovery_prompt"
                | "desktop_audio_loopback"
                | "video_stabilizer"
                | "keyframe_restoration"
                | "lip_sync_correction"
                | "time_remap"
                | "frame_interpolation"
                | "interchange_atoms"
                | "nested_sequences"
                | "autopilot"
                | "chroma_key"
                | "kaleidoscope"
                | "motion_blur"
        )
    {
        if name == "capture_studio_widgets" {
            merge_widget_state_layer(&mut fields, explicit.clone());
        } else if name == "captions" {
            // The captions panel outranks the saved captions.* settings: the
            // request is kept alongside the built fields instead of being
            // moved into them, so the saved settings below only fill what the
            // panel left out and the panel's own values are re-applied over
            // them at the end of the merge.
            fields.extend(explicit.clone());
        } else if matches!(
            name,
            "scene_collections"
                | "delivery_presets"
                | "ab_compare"
                | "audio_track_splitter"
                | "subtitle_alignment"
                | "music_video_rip"
                | "conversion_profiles"
                | "scene_cut"
                | "target_quality_encoding"
                | "generation_loss_detection"
                | "beat_analysis"
                | "radio_recorder"
                | "radio_song_history"
                | "podcast_manager"
                | "bmp_sequence"
                | "psd_sequence"
                | "farbfeld_sequence"
                | "dds_sequence"
                | "sgi_rgb_sequence"
                | "audials_autotag"
        ) {
            // Keep the panel's request alongside the built fields instead of
            // moving it into them, so the saved settings below only fill what
            // the panel left out and the panel's own values are re-applied
            // over them at the end of the merge.
            fields.append(&mut explicit.clone());
        } else {
            fields.append(&mut explicit);
        }
    }
    if !gui && explicit.contains_key("passphrase_file") {
        return Err("Configure the passphrase file locally in settings".into());
    }
    // Actions and paths are request-specific. Persisted preferences must
    // never redirect a GUI run to another file or turn a query into a write.
    // The streaming_outputs and stream_health settings each store the
    // operation's own state document rather than request fields, so the
    // state is loaded where the action runs.
    let (defaults, origin) = settings.get_with_origin(name).map_err(|e| e.to_string())?;
    // The fields the operation's own saved document names. The document is
    // the operation's own, so a setting that only the family carries does
    // not ride over the field the document itself names.
    let mut saved_document_fields: Vec<String> = Vec::new();
    if origin != Origin::BuiltInDefault
        && name != "streaming_outputs"
        && name != "stream_health"
        && !(name == "studio_compositor"
            && fields
                .get("action")
                .or_else(|| explicit.get("action"))
                .and_then(Value::as_str)
                .unwrap_or("status")
                == "status")
    {
        let saved = defaults.to_json();
        let mut saved_map =
            operation_defaults(name, saved.as_str().ok_or("Invalid operation defaults")?).map_err(
                |e| {
                    let prefix = format!("{name}: ");
                    let clean = e.strip_prefix(&prefix).unwrap_or(&e);
                    format!("studio.json: {name}: {clean}")
                },
            )?;
        if matches!(
            name,
            "network_delivery"
                | "memory_budget"
                | "library_catalog"
                | "delivery_presets"
                | "restore_presets"
                | "ab_compare"
                | "per_app_audio"
                | "audio_track_splitter"
                | "music_video_rip"
                | "audio_ducking"
                | "motion_tracking_masks"
                | "loudness_normalizer"
                | "audio_reverb"
                | "surround_upmix"
                | "subtitle_alignment"
                | "flanger_effect"
                | "spectral_audio_editor"
                | "audio_fingerprint"
                | "cd_rip"
                | "audials_autotag"
                | "intro_credits_markers"
                | "library_tag_naming"
        ) {
            let allowed_saved: &[&str] = match name {
                "network_delivery" => &[
                    "chunk_bytes",
                    "max_attempts",
                    "retry_backoff_ms",
                    "reserve_bytes",
                ],
                "delivery_presets" => crate::delivery_presets::SAVED_DEFAULT_FIELDS,
                "library_tag_naming" => crate::library_tag_naming::SAVED_DEFAULT_FIELDS,
                "memory_budget" => &["mode", "ceiling_bytes", "reserve_bytes"],
                "ab_compare" => AB_COMPARE_SAVED_FIELDS,
                "restore_presets" => &[
                    "default_preset",
                    "target_height",
                    "ai_refine",
                    "preset",
                    "width",
                    "height",
                    "target",
                    "ask",
                ],
                "audio_track_splitter" => crate::audio_track_splitter::SAVED_DEFAULT_FIELDS,
                "music_video_rip" => crate::music_video_rip::SAVED_DEFAULT_FIELDS,
                "audio_ducking" => crate::audio_ducking::SAVED_DEFAULT_FIELDS,
                "motion_tracking_masks" => crate::motion_tracking_masks::SAVED_DEFAULT_FIELDS,
                "loudness_normalizer" => crate::loudness_normalizer::SAVED_DEFAULT_FIELDS,
                "audio_reverb" => crate::audio_reverb::SAVED_DEFAULT_FIELDS,
                "surround_upmix" => crate::surround_upmix::SAVED_DEFAULT_FIELDS,
                "subtitle_alignment" => crate::subtitle_alignment::SAVED_DEFAULT_FIELDS,
                "flanger_effect" => crate::flanger_effect::SAVED_DEFAULT_FIELDS,
                "spectral_audio_editor" => crate::spectral_audio_editor::SAVED_DEFAULT_FIELDS,
                "audio_fingerprint" => crate::audio_fingerprint::SAVED_DEFAULT_FIELDS,
                "cd_rip" => crate::cd_rip::SAVED_DEFAULT_FIELDS,
                "per_app_audio" => &[],
                "audials_autotag" => crate::audials_autotag::SAVED_DEFAULT_FIELDS,
                "intro_credits_markers" => crate::intro_credits_markers::SAVED_DEFAULT_FIELDS,
                _ => &["directory"],
            };
            for key in saved_map.keys() {
                if !allowed_saved.contains(&key.as_str()) {
                    return Err(format!("studio.json: {name}: Unknown {name} field {key:?}"));
                }
            }
            if name == "audio_track_splitter" {
                crate::audio_track_splitter::validate_defaults(&saved_map)?;
            }
            if name == "music_video_rip" {
                crate::music_video_rip::validate_defaults(&saved_map)?;
            } else if name == "audio_ducking" {
                crate::audio_ducking::validate_defaults(&saved_map)?;
            }
            if name == "motion_tracking_masks" {
                crate::motion_tracking_masks::validate_defaults(&saved_map)?;
            }
            if name == "loudness_normalizer" {
                crate::loudness_normalizer::validate_defaults(&saved_map)?;
            }
            if name == "audio_reverb" {
                crate::audio_reverb::validate_defaults(&saved_map)?;
            }
            if name == "surround_upmix" {
                crate::surround_upmix::validate_defaults(&saved_map)?;
            }
            if name == "subtitle_alignment" {
                crate::subtitle_alignment::validate_defaults(&saved_map)?;
            }
            if name == "flanger_effect" {
                crate::flanger_effect::validate_defaults(&saved_map)?;
            }
            if name == "spectral_audio_editor" {
                crate::spectral_audio_editor::validate_defaults(&saved_map)?;
            }
            if name == "audio_fingerprint" {
                crate::audio_fingerprint::validate_defaults(&saved_map)?;
            }
            if name == "cd_rip" {
                crate::cd_rip::validate_defaults(&saved_map)?;
            }
            if name == "audials_autotag" {
                crate::audials_autotag::validate_defaults(&saved_map)?;
            }
            if name == "intro_credits_markers" {
                crate::intro_credits_markers::validate_defaults(&saved_map)?;
            }
            if name == "delivery_presets" {
                crate::delivery_presets::validate_defaults(&saved_map)?;
            }
        } else if matches!(
            name,
            "audio_loudness"
                | "audio_mastering"
                | "audio_route"
                | "speech_boost"
                | "spoken_language"
                | "live_voice_chain"
        ) {
            validate_strict_operation_fields(name, &saved_map)
                .map_err(|e| format!("studio.json: {name}: {e}"))?;
        } else if name == "premiere_ingest" {
            crate::premiere_ingest::validate_defaults(&saved_map)
                .map_err(|e| format!("studio.json: {name}: {e}"))?;
        } else if name == "png_sequence" {
            crate::png_sequence::validate_defaults(&saved_map)
                .map_err(|e| format!("studio.json: {name}: {e}"))?;
        }
        if let Some(allowed) = action_allowed
            .or(library_export_allowed)
            .or(library_tag_naming_allowed)
            .or(library_search_allowed)
            .or(portable_device_transfer_allowed)
        {
            saved_map.retain(|key, _| allowed.contains(&key.as_str()));
        }
        if let Some(allowed) = scene_cut_allowed {
            saved_map.retain(|key, _| allowed.contains(&key.as_str()));
        }
        if let Some(allowed) = beat_analysis_allowed {
            saved_map.retain(|key, _| allowed.contains(&key.as_str()));
        }
        if let Some(allowed) = caption_burn_in_allowed {
            saved_map.retain(|key, _| allowed.contains(&key.as_str()));
        }
        if let Some(ref allowed) = timecode_slate_allowed {
            saved_map.retain(|key, _| allowed.contains(&key.as_str()));
        }
        if let Some(ref allowed) = psd_sequence_allowed {
            saved_map.retain(|key, _| allowed.contains(&key.as_str()));
        }
        if let Some(ref allowed) = library_playlists_allowed {
            saved_map.retain(|key, _| allowed.contains(&key.as_str()));
        }
        if name == "sgi_rgb_sequence" {
            let action = explicit
                .get("action")
                .and_then(Value::as_str)
                .unwrap_or("export");
            if let Ok(allowed) = crate::sgi_rgb_sequence::allowed_fields_for_action(action) {
                saved_map.retain(|key, _| allowed.contains(&key.as_str()));
            }
        }
        saved_document_fields = saved_map.keys().cloned().collect();
        if name == "capture_studio_widgets" {
            merge_widget_state_layer(&mut fields, saved_map);
        } else if name == "studio_compositor" {
            if explicit
                .get("action")
                .and_then(Value::as_str)
                .unwrap_or("status")
                == "render"
                || (gui && fields.get("action").and_then(Value::as_str) == Some("render"))
            {
                for (key, value) in saved_map {
                    if (key == "show_file"
                        && (fields.contains_key("show") || explicit.contains_key("show")))
                        || (key == "sources_file"
                            && (fields.contains_key("sources")
                                || explicit.contains_key("sources")))
                    {
                        continue;
                    }
                    if !fields.contains_key(&key)
                        && !named_request_keys.contains(&key)
                        && !explicit.contains_key(&key)
                    {
                        fields.insert(key, value);
                    }
                }
            }
        } else if gui && name == "restore_presets" {
            for (k, v) in saved_map {
                if !named_request_keys.iter().any(|named| named == &k) {
                    fields.insert(k, v);
                }
            }
        } else if name == "preview_viewport" {
            let action = explicit
                .get("action")
                .and_then(Value::as_str)
                .unwrap_or("inspect");
            fields.extend(
                saved_map
                    .into_iter()
                    .filter(|(key, _)| preview_viewport::accepts_field(action, key)),
            );
        } else if let Some(sc_action) = scene_collections_action {
            let allowed = crate::scene_collections::allowed_fields_for_action(sc_action);
            for (k, v) in saved_map {
                if allowed.contains(&k.as_str()) {
                    fields.insert(k, v);
                }
            }
        } else if let Some(dp_action) = delivery_presets_action.as_deref() {
            for (k, v) in saved_map {
                let keep = match k.as_str() {
                    "catalog" => true,
                    "overrides" => matches!(dp_action, "list" | "catalog" | "plan" | "export"),
                    "duration_seconds" => dp_action == "plan",
                    _ => false,
                };
                if keep {
                    fields.insert(k, v);
                }
            }
        } else if name == "output_projector" && output_projector_action == "configure" {
            // `configure` writes only the settings explicitly supplied in this request;
            // prior persisted defaults must never masquerade as newly configured fields.
        } else {
            fields.extend(saved_map);
        }
    }
    // The Premiere ingest presets are named combinations: a preset fills the
    // fields the caller left unset, so the preset the caller named decides
    // the codec and the rate control rather than a saved preference or a
    // panel default for one of those fields.
    if name == "premiere_ingest" {
        if let Some(preset) = caller_preset.as_deref() {
            if let Some(preset_fields) =
                crate::premiere_ingest::presets::preset_request_fields(preset)
            {
                for (field, value) in preset_fields {
                    if explicit.contains_key(field)
                        || named_request_keys.iter().any(|named| named == field)
                    {
                        continue;
                    }
                    fields.insert(field.to_owned(), value);
                }
            }
        }
    }
    if let Some(prefix) = match name {
        "ad_breaks" => Some("ad_breaks."),
        crate::post_save_verification::OPERATION => Some(crate::post_save_verification::SETTINGS_PREFIX),
        "silence_splitting" => Some("silence_splitting."),
        "render_queue" => Some("render."),
        "photo_slideshow" => Some("slideshow."),
        "audio_visualization" => Some("audio_visualization."),
        "transport_srt" => Some("srt."),
        "transport_rist" => Some("rist."),
        "time_remap" => Some("time_remap."),
        "frame_interpolation" => Some("frame_interpolation."),
        "keyframe_restoration" => Some("keyframe_restoration."),
        "motion_blur" => Some("motion_blur."),
        "alpha_channel_export" => Some("alpha_channel_export."),
        "subtitle_image_recognition" => Some("subtitle_image_recognition."),
        "dpx_sequence_export" => Some("dpx_sequence_export."),
        "radiance_hdr_export" => Some("radiance_hdr_export."),
        "png_sequence" => Some("png_sequence."),
        "tiff_sequence_export" => Some("tiff_sequence."),
        "cineon_sequence_export" => Some("cineon_sequence_export."),
        "contact_sheet" => Some("contact_sheet."),
        "playback_preview_thumbnails" => Some("playback_preview_thumbnails."),
        "hdr_metadata" => Some("hdr_metadata."),
        "webp_sequence" => Some("webp_sequence."),
        "jpeg_sequence" => Some("jpeg_sequence."),
        "qoi_sequence" => Some("qoi_sequence."),
        "bmp_sequence" => Some("bmp_sequence."),
        "psd_sequence" => Some("psd_sequence."),
        "library_playlists" => Some("library_playlists."),
        "farbfeld_sequence" => Some("farbfeld_sequence."),
        "copy_repair" => Some("copy_repair."),
        "verified_copy_repair" => Some("copy_repair."),
        "dds_sequence" => Some("dds_sequence."),
        "sgi_rgb_sequence" => Some("sgi_rgb_sequence."),
        "pcx_sequence" => Some("pcx_sequence."),
        "jpeg_xl_sequence_export" => Some("jpeg_xl_sequence_export."),
        "audio_track_splitter" => Some("audio_track_splitter."),
        "music_video_rip" => Some("music_video_rip."),
        "audio_ducking" => Some("audio_ducking."),
        "intro_credits_markers" => Some("intro_credits_markers."),
        "spherical_video" => Some("spherical_video."),
        "spectral_audio_editor" => Some("spectral_audio_editor."),
        "audio_fingerprint" => Some("audio_fingerprint."),
        "cd_rip" => Some("cd_rip."),
        "audials_autotag" => Some("audials_autotag."),
        "layout_scaling" => Some("layout."),
        "ab_compare" => Some("ab_compare."),
        "network_delivery" if delivery_action != "verify" => Some("network_delivery."),
        "legacy_intake" => Some("legacy_intake."),
        "preview_viewport" => Some("preview_viewport."),
        "dvd_remote" => Some("dvd_remote."),
        "watch_state" => Some("watch_state."),
        "subtitle_search" => Some("subtitle_search."),
        "delivery_presets" => Some("delivery_presets."),
        "output_projector" if output_projector_action != "configure" => Some("output_projector."),
        "captions" => Some("captions."),
        "caption_burn_in" => Some("caption_burn_in."),
        "teleprompter_overlay" => Some("teleprompter_overlay."),
        "timecode_slate" => Some("timecode_slate."),
        "tga_sequence_export" => Some("tga_sequence_export."),
        "animated_gif" => Some("animated_gif."),
        "restore_presets" => Some("restore_presets."),
        "vc3_codec" => Some("vc3."),
        "scene_collections" => Some("scene_collections."),
        "scene_cut" => Some("scene_cut."),
        "combing_detection" => Some("combing_detection."),
        "target_quality_encoding" => Some("target_quality_encoding."),
        "generation_loss_detection" => Some("generation_loss_detection."),
        "beat_analysis" => Some("beat_analysis."),
        // The control-surface settings carry the ports the surface sends
        // from and receives on, the feedback switch and the profile the
        // surface starts on.
        "midi_control" => Some("midi."),
        "broadcast_capture" => Some("broadcast_capture."),
        "video_capture_device" => Some("video_capture_device."),
        // The sound settings carry the output format, bitrate, delivery
        // loudness, peak ceiling and limiter timing; they drive loudness,
        // mastering and routing once the user has configured them.
        "audio_loudness" | "audio_mastering" | "audio_route" | "live_voice_chain" => Some("audio."),
        // The extra speech-boost track carries its own band, gate and front-end
        // settings, so its saved settings sit under the operation's own name.
        "speech_boost" => Some("speech_boost."),
        // The spoken-language reading keeps its own confidence floor, read
        // length and disagreement policy beside the operation that asks for it.
        "spoken_language" => Some("disc.spoken_language_"),
        "disc_mastering" => Some("burn."),
        "web_page" => Some("web_page."),
        "watch_folder_auto_convert" => Some("watch_folder_auto_convert."),
        "iso_archive" => Some("iso_archive."),
        "radio_recorder" if !targets_radio_recorder_store(&explicit) => Some("radio."),
        // The song history keeps its retention window and its audio-retention
        // switch beside the operation that writes the history.
        "radio_song_history" => Some("radio_song_history."),
        "podcast_manager" => Some("podcast."),
        "premiere_ingest" => Some("premiere_ingest."),
        "nested_sequences" => Some("nested_sequences."),
        _ => None,
    } {
        for descriptor in settings.descriptors() {
            let key = descriptor.key;
            let Some(field) = key.strip_prefix(prefix) else {
                continue;
            };
            if name == "watch_state" && field != "threshold_percent" {
                continue;
            }
            if prefix == "render."
                && explicit.contains_key("color_scopes")
                && matches!(field, "height" | "bitrate_kbps")
            {
                continue;
            }
            if prefix == "audio." {
                // Each audio operation reads only a subset of the shared
                // audio.* sound settings; merging a field the operation never
                // consults would let a global setting ride into an input it
                // ignores. Mastering holds its limiter timing at fixed
                // constants, and only routing carries stems.
                let consumed: &[&str] = match name {
                    "audio_loudness" => &[
                        "format",
                        "bitrate_kbps",
                        "target_lufs",
                        "ceiling_db",
                        "attack_ms",
                        "release_ms",
                        "lookahead_ms",
                    ],
                    "audio_mastering" => &["format", "bitrate_kbps", "target_lufs", "ceiling_db"],
                    "live_voice_chain" if matches!(field, "format" | "bitrate_kbps") => {
                        &["format", "bitrate_kbps"]
                    }
                    "live_voice_chain" => disc_library::live_voice_chain::FIELD_NAMES,
                    _ => &["format", "stem_format", "bitrate_kbps"],
                };
                if !consumed.contains(&field) {
                    continue;
                }
            }
            if prefix == "disc.spoken_language_" {
                // The spoken-language family carries a switch for the delivery
                // pipeline beside the operational parameters the command reads;
                // a switch that names no request field is left out.
                const CONSUMED: &[&str] = &[
                    "minimum_confidence",
                    "analysis_seconds",
                    "window_seconds",
                    "window_hop_seconds",
                    "min_speech_seconds",
                    "min_speech_share",
                    "workers",
                    "resource_mode",
                    "mismatch_policy",
                ];
                if !CONSUMED.contains(&field) {
                    continue;
                }
            }
            if prefix == "radio." && name == "radio_recorder" {
                const CONSUMED: &[&str] = &[
                    "output_dir",
                    "output_format",
                    "split_on_metadata",
                    "max_parallel_stations",
                    "write_tags",
                ];
                if !CONSUMED.contains(&field) {
                    continue;
                }
            }
            if prefix == "podcast." && name == "podcast_manager" {
                const CONSUMED: &[&str] = &[
                    "output_dir",
                    "output_format",
                    "poll_interval_minutes",
                    "auto_download",
                    "max_episodes_retained",
                ];
                if !CONSUMED.contains(&field) {
                    continue;
                }
            }
            // A field the request names itself is left alone. On the GUI path
            // the request has already been merged into `fields`, so a field the
            // panel carries is recognised there instead.
            if explicit.contains_key(field)
                || named_request_keys.iter().any(|named| named == field)
                || field == "passphrase_file"
                || (name == "output_projector" && fields.contains_key(field))
            {
                continue;
            }
            // The operation's own saved document is the operation's own
            // choice, so the family setting does not ride over the field
            // the document names. Without this the two settings would be
            // honoured or ignored by turns, depending on whether the
            // family setting happened to be left at its built-in value.
            if name == "spoken_language" && saved_document_fields.iter().any(|saved| saved == field)
            {
                continue;
            }
            if name == "cineon_sequence_export" {
                let is_probe = explicit
                    .get("action")
                    .or_else(|| fields.get("action"))
                    .and_then(Value::as_str)
                    == Some("probe");
                let has_source = explicit.contains_key("source")
                    || named_request_keys.iter().any(|named| named == "source");
                let has_text = explicit.contains_key("text")
                    || named_request_keys.iter().any(|named| named == "text");
                if is_probe && matches!(field, "text_file" | "sources") {
                    continue;
                }
                if field == "text_file" && (has_source || has_text) {
                    continue;
                }
                if field == "sources" && has_source {
                    continue;
                }
            }
            if name == "midi_control"
                && midi_control_action == "feedback"
                && field == "note_hold_ms"
            {
                continue;
            }
            if let Some(sc_action) = scene_collections_action {
                if !crate::scene_collections::allowed_fields_for_action(sc_action).contains(&field)
                {
                    continue;
                }
            }
            if let Some(allowed) = scene_cut_allowed {
                if !allowed.contains(&field) {
                    continue;
                }
            }
            if let Some(ref allowed) = farbfeld_allowed {
                if !allowed.contains(&field) {
                    continue;
                }
            }
            if let Some(allowed) = beat_analysis_allowed {
                if !allowed.contains(&field) {
                    continue;
                }
            }
            // Each timecode action reads its own fields, so a saved overlay
            // setting that the action does not read is left out rather than
            // carried into a request the action would refuse.
            if let Some(allowed) = &timecode_slate_allowed {
                if !allowed.contains(&field) {
                    continue;
                }
            }
            if let Some(allowed) = &psd_sequence_allowed {
                if !allowed.contains(&field) {
                    continue;
                }
            }
            // The same holds for an operation whose actions read different
            // fields: a setting the chosen action does not read must not ride
            // into a request that action would refuse, even when the setting
            // still carries its built-in value.
            if let Some(allowed) = action_allowed {
                if !allowed.contains(&field) {
                    continue;
                }
            }
            if let Some(allowed) = &library_playlists_allowed {
                if !allowed.contains(&field) {
                    continue;
                }
            }
            if let Some(allowed) = &radio_song_history_allowed {
                if !allowed.iter().any(|allowed_field| allowed_field.as_str() == field) {
                    continue;
                }
            }
            if let Some(excluded) = &tga_sequence_excluded {
                if excluded.iter().any(|key| key == field) {
                    continue;
                }
            }
            if let Some(dp_action) = delivery_presets_action.as_deref() {
                if field == "overrides"
                    && !matches!(dp_action, "list" | "catalog" | "plan" | "export")
                {
                    continue;
                }
            }
            let (saved, origin) = settings.get_with_origin(key).map_err(|e| e.to_string())?;
            let value = match overrides::studio_environment(key)? {
                Some((variable, raw)) => {
                    let value = settings_registry::parse_text_value(descriptor.kind, &raw)
                        .map_err(|e| format!("{variable}: {e}"))?;
                    settings_registry::validate_descriptor_value(descriptor, &value)
                        .map_err(|e| format!("{variable}: {e}"))?;
                    validate_dotted_operation_setting(key, &value)
                        .map_err(|e| format!("{variable}: {e}"))?;
                    value.to_json()
                }
                None if name == "vc3_codec" && matches!(origin, Origin::BuiltInDefault | Origin::ModePreset) => {
                    // The encoder supplies its own defaults. In particular, a raw
                    // probe must be able to distinguish an unknown clock from 25 fps.
                    continue
                }
                None if prefix == "audio."
                    && field == "bitrate_kbps"
                    && matches!(origin, Origin::BuiltInDefault | Origin::ModePreset) =>
                {
                    continue
                }
                // The voice chain takes its preset as the base, so a voice
                // setting that still carries a built-in value must not
                // flatten the preset that was chosen. Only a setting the user
                // has chosen rides over the preset.
                None if name == "live_voice_chain"
                    && field.starts_with("voice_")
                    && field != "voice_preset"
                    && matches!(origin, Origin::BuiltInDefault | Origin::ModePreset) =>
                {
                    continue
                }
                None if name == "speech_boost"
                    && field == "enabled"
                    && origin == Origin::BuiltInDefault =>
                {
                    // Standalone `--speech-boost` targets multitrack audio/video
                    // containers (MKA/MKV/MP4/MOV), so a recording-container
                    // default such as FLV must not disable offline speech boost
                    // unless the caller explicitly saved `speech_boost.enabled`.
                    continue;
                }
                None if matches!(name, "premiere_ingest" | "png_sequence" | "motion_blur")
                    && matches!(origin, Origin::BuiltInDefault | Origin::ModePreset) =>
                {
                    // The Premiere ingest panel sends the values its own
                    // dropdowns hold, and the PNG sequence operation derives
                    // its colour type and bit depth from the source. The
                    // built-in defaults of those settings are where the panel
                    // or the operation starts, not a choice the caller made,
                    // so they do not ride into a request.
                    continue;
                }
                None if name == "psd_sequence"
                    && matches!(origin, Origin::BuiltInDefault | Origin::ModePreset)
                    && ((field == "bit_depth" && explicit.contains_key("color_mode"))
                        || (field == "color_mode" && explicit.contains_key("bit_depth"))
                        || (psd_sequence_is_import
                            && matches!(field, "codec" | "bitrate_kbps"))) =>
                {
                    // Allow explicit color_mode/bit_depth auto-pairing, and on
                    // import let built-in codec/bitrate defaults stay implicit
                    // so explicit bitrate_kbps selects H.264 while default
                    // imports preserve the lossless b64a path.
                    continue;
                }
                None if name == "library_playlists"
                    && matches!(origin, Origin::BuiltInDefault | Origin::ModePreset) =>
                {
                    // The built-in order is where the player starts, not a
                    // choice the caller made, so it does not ride into a
                    // request: a bare play resumes the session's own order and
                    // a bare set_mode still names the order it wants. Only an
                    // order the user saved drives a request that repeats none.
                    continue;
                }
                None if origin == Origin::BuiltInDefault
                    && (fields.contains_key(field)
                        || (name == "time_remap"
                            && matches!(
                                field,
                                "search_radius"
                                    | "window_radius"
                                    | "direction"
                                    | "ramp_shape"
                                    | "audio_mode"
                                    | "audio_resync"
                                    | "audio_sync_offset_ms"
                                    | "audio_sync_max_offset_ms"
                                    | "audio_resync_horizon_ms"
                                    | "container"
                                    | "video_codec"
                                    | "audio_codec"
                                    | "rate_control"
                                    | "bitrate_kbps"
                                    | "max_bitrate_kbps"
                                    | "qp"
                                    | "crf"
                                    | "passes"
                                    | "target_fps"
                                    | "cfr"
                                    | "bit_depth"
                                    | "chroma"
                                    | "preserve_alpha"
                                    | "audio_bitrate_kbps"
                                    | "audio_bit_depth"
                                    | "accelerator"
                            ))
                        || saved.to_json() == ""
                        || name == "output_projector"
                        || name == "transport_rist"
                        || name == "broadcast_capture"
                        || (name == "network_delivery" && field == "chunk_bytes")
                        || (name == "timecode_slate" && field == "quality")
                        || (name == "midi_control"
                            && matches!(field, "note_hold_ms" | "learn_timeout_ms"))
                        || (restore_presets_geometry_or_omitted && field == "default_preset")) =>
                {
                    continue
                }
                None if matches!(name, "scene_collections" | "delivery_presets")
                    && saved
                        .as_text()
                        .is_some_and(|text| text.trim().is_empty()) =>
                {
                    continue
                }
                None => saved.to_json(),
            };
            if name == "live_voice_chain" && field == "voice_loudness_channel_positions" {
                // The registry stores JSON text. The voice request and preset
                // preview both consume the same typed array as a manual edit.
                if let Some(raw) = value.as_str() {
                    if !raw.trim().is_empty() {
                        let positions =
                            serde_json::from_str(raw).map_err(|e| format!("audio.{field}: {e}"))?;
                        fields.insert(field.into(), positions);
                    }
                    continue;
                }
            }
            if prefix == "audio." && field == "bitrate_kbps" {
                let fmt_str = explicit
                    .get("format")
                    .or_else(|| fields.get("format"))
                    .and_then(Value::as_str);
                let out_str = explicit
                    .get("output")
                    .or_else(|| fields.get("output"))
                    .and_then(Value::as_str);
                let out_fmt = out_str
                    .and_then(|p| {
                        disc_library::audio_codecs::AudioFormat::resolve_output(
                            Path::new(p),
                            fmt_str,
                        )
                        .ok()
                    })
                    .or_else(|| {
                        fmt_str.and_then(|s| {
                            disc_library::audio_codecs::AudioFormat::parse_option(s)
                                .ok()
                                .flatten()
                        })
                    });
                let stem_fmt = explicit
                    .get("stem_format")
                    .or_else(|| fields.get("stem_format"))
                    .and_then(Value::as_str)
                    .and_then(|s| {
                        disc_library::audio_codecs::AudioFormat::parse_option(s)
                            .ok()
                            .flatten()
                    })
                    .or(out_fmt);
                let any_lossy = out_fmt.is_none_or(|f| f.uses_lossy_bitrate())
                    || (name == "audio_route" && stem_fmt.is_some_and(|f| f.uses_lossy_bitrate()));
                let globally_valid = value.as_i64().is_some_and(|n| (16..=2304).contains(&n));
                if !any_lossy && globally_valid {
                    continue;
                }
            }
            if name == "cineon_sequence_export" && field == "text_file" {
                if value.as_str().map(str::trim).unwrap_or("").is_empty() {
                    continue;
                }
            }
            if name == "cineon_sequence_export" && field == "sources" {
                if let Some(raw) = value.as_str() {
                    let trimmed = raw.trim();
                    if trimmed.is_empty() {
                        continue;
                    }
                    let parsed: Value = serde_json::from_str(trimmed)
                        .map_err(|e| format!("cineon_sequence_export.sources: {e}"))?;
                    fields.insert(field.into(), parsed);
                    continue;
                }
            }
            // Each SGI RGB action reads its own fields, so a saved setting the
            // action does not read is left out rather than carried into a
            // request the action would refuse.
            if name == "sgi_rgb_sequence" {
                let action = explicit
                    .get("action")
                    .or_else(|| fields.get("action"))
                    .and_then(Value::as_str)
                    .unwrap_or("export");
                if let Ok(allowed) = crate::sgi_rgb_sequence::allowed_fields_for_action(action) {
                    if !allowed.contains(&field) {
                        continue;
                    }
                }
            }
            fields.insert(field.into(), value);
        }
    }
    if name == "desktop_audio_loopback" {
        // Device-only selection must not reset the Studio clock or layout. Native
        // capture must not pass built-in stereo defaults as process format hints.
        let native = explicit
            .get("native_format")
            .or_else(|| fields.get("native_format"))
            .and_then(Value::as_bool)
            .unwrap_or(false);
        if native || request["action"] == "select" {
            for key in ["sample_rate", "channels"] {
                if !explicit.contains_key(key) && (native || origin == Origin::BuiltInDefault) {
                    fields.remove(key);
                }
            }
        }
        if explicit.contains_key("device_name") && !explicit.contains_key("device") {
            fields.remove("device");
        }
    }
    if name == "autopilot" && !explicit.contains_key("peer_access") {
        if let Some((variable, raw)) = overrides::studio_environment("autopilot.peer_access")? {
            let enabled = match raw.trim() {
                "true" | "1" => true,
                "false" | "0" => false,
                _ => return Err(format!("{variable}: expected true or false")),
            };
            fields.insert("peer_access".into(), enabled.into());
        }
    }
    // A constant in the request replaces a saved curve/segment list. A curve
    // or segment list supplied in the same request replaces conflicting saved curves.
    if name == "time_remap" {
        if explicit.contains_key("speed") {
            fields.remove("speed_points");
            fields.remove("segments");
        }
        if explicit.contains_key("speed_points") {
            fields.remove("segments");
        }
        if explicit.contains_key("segments") {
            fields.remove("speed_points");
        }
    }
    if name == "interchange_atoms" {
        if explicit.contains_key("pixel_aspect_ratio") {
            for key in crate::net::INTERCHANGE_FLAT_PIXEL_ASPECT_FIELDS {
                fields.remove(*key);
            }
        } else if crate::net::INTERCHANGE_FLAT_PIXEL_ASPECT_FIELDS
            .iter()
            .any(|key| explicit.contains_key(*key))
        {
            fields.remove("pixel_aspect_ratio");
        }
        if explicit.contains_key("timecode") {
            for key in crate::net::INTERCHANGE_FLAT_TIMECODE_FIELDS {
                fields.remove(*key);
            }
        } else if crate::net::INTERCHANGE_FLAT_TIMECODE_FIELDS
            .iter()
            .any(|key| explicit.contains_key(*key))
        {
            fields.remove("timecode");
        }
    }
    if name == "chroma_key" {
        if explicit.contains_key("key_color") && !explicit.contains_key("key_colors") {
            fields.remove("key_colors");
        } else if explicit.contains_key("key_colors") && !explicit.contains_key("key_color") {
            fields.remove("key_color");
        }
        if explicit.contains_key("spill") && !explicit.contains_key("spill_strength") {
            fields.remove("spill_strength");
        } else if explicit.contains_key("spill_strength") && !explicit.contains_key("spill") {
            fields.remove("spill");
        }
    }
    if name == "capture_studio_widgets" {
        merge_widget_state_layer(&mut fields, explicit);
    } else {
        fields.append(&mut explicit);
    }
    if name == "transport_srt" && !fields.contains_key("passphrase") {
        if let Some(secret) = stream_passphrase()? {
            fields.insert("passphrase".into(), Value::String(secret));
        }
    }
    if name == "transport_rist" && !fields.contains_key("passphrase") {
        if let Some(secret) = rist_passphrase()? {
            fields.insert("passphrase".into(), Value::String(secret));
        }
    }
    Ok(Value::Object(fields))
}

/// The saved delivery settings the encoder tuning and codec widget
/// operations seed their negotiation from: the saved render height and the
/// saved video bitrate, with the product's defaults when nothing is saved.
fn saved_delivery() -> R<crate::hw_encoder_tuning::SavedDelivery> {
    let settings = runtime_settings()?;
    Ok(crate::hw_encoder_tuning::SavedDelivery {
        output_height: settings
            .get("render.height")
            .ok()
            .and_then(|value| value.as_int())
            .filter(|height| *height > 0)
            .and_then(|height| u32::try_from(height).ok())
            .unwrap_or(0),
        bitrate_kbps: settings
            .get("render.bitrate_kbps")
            .ok()
            .and_then(|value| value.as_int())
            .filter(|rate| *rate > 0)
            .and_then(|rate| u32::try_from(rate).ok())
            .unwrap_or(6000),
    })
}

/// Resolve the live GUI window and canvas scaling target from `settings`
/// (`layout.*` keys and saved `layout_scaling` defaults), environment overrides,
/// and the active OS display density (`Xft.dpi` on Linux, monitor/system DPI on Windows).
pub(crate) fn gui_layout_target_for(
    settings: &crate::settings_registry::SettingsRegistry,
) -> crate::layout_scaling::GuiLayoutTarget {
    use crate::layout_scaling::{
        GuiLayoutTarget, DESIGN_HEIGHT, DESIGN_WIDTH, DPI_BASELINE, MAX_DISPLAY_DPI,
        MAX_LAYOUT_MARGIN, MAX_LAYOUT_SCALE, MAX_WINDOW_DIM, MIN_DISPLAY_DPI, MIN_LAYOUT_MARGIN,
        MIN_LAYOUT_SCALE, MIN_WINDOW_HEIGHT, MIN_WINDOW_WIDTH,
    };
    use crate::settings_registry::Origin;

    let saved_op: serde_json::Map<String, Value> = settings
        .get_with_origin("layout_scaling")
        .ok()
        .filter(|(_, origin)| *origin != Origin::BuiltInDefault)
        .and_then(|(val, _)| val.as_text().map(str::to_owned))
        .and_then(|raw| operation_defaults("layout_scaling", &raw).ok())
        .unwrap_or_default();

    let read_u32 = |key: &str, field: &str, fallback: u32, min: u32, max: u32| -> u32 {
        if let Ok(Some((_, raw))) = crate::overrides::studio_environment(key) {
            if let Ok(v) = raw.trim().parse::<u32>() {
                if (min..=max).contains(&v) {
                    return v;
                }
            }
        }
        if let Ok((val, origin)) = settings.get_with_origin(key) {
            if origin != Origin::BuiltInDefault {
                if let Some(n) = val
                    .as_int()
                    .and_then(|n| u32::try_from(n).ok())
                    .filter(|n| (min..=max).contains(n))
                {
                    return n;
                }
            }
        }
        if let Some(n) = saved_op
            .get(field)
            .and_then(Value::as_u64)
            .and_then(|n| u32::try_from(n).ok())
            .filter(|n| (min..=max).contains(n))
        {
            return n;
        }
        fallback
    };

    let logical_w = read_u32(
        "layout.window_width",
        "window_width",
        DESIGN_WIDTH as u32,
        MIN_WINDOW_WIDTH,
        MAX_WINDOW_DIM,
    );
    let logical_h = read_u32(
        "layout.window_height",
        "window_height",
        DESIGN_HEIGHT as u32,
        MIN_WINDOW_HEIGHT,
        MAX_WINDOW_DIM,
    );
    let margin = read_u32(
        "layout.margin",
        "margin",
        24,
        MIN_LAYOUT_MARGIN,
        MAX_LAYOUT_MARGIN,
    );

    let pref_text: Option<String> = crate::overrides::studio_environment("layout.scale_preference")
        .ok()
        .flatten()
        .map(|(_, raw)| raw)
        .or_else(|| {
            settings
                .get_with_origin("layout.scale_preference")
                .ok()
                .filter(|(_, origin)| *origin != Origin::BuiltInDefault)
                .and_then(|(val, _)| val.as_text().map(str::to_owned))
        })
        .or_else(|| {
            saved_op
                .get("scale_preference")
                .and_then(Value::as_str)
                .map(str::to_owned)
        });
    let pinned_scale = pref_text.and_then(|text| {
        if text.is_empty() || text.trim() != text || text.eq_ignore_ascii_case("auto") {
            None
        } else {
            text.parse::<f32>()
                .ok()
                .filter(|v| v.is_finite() && (MIN_LAYOUT_SCALE..=MAX_LAYOUT_SCALE).contains(v))
        }
    });

    let explicit_dpi: Option<f32> = crate::overrides::studio_environment("layout.display_dpi")
        .ok()
        .flatten()
        .and_then(|(_, raw)| raw.trim().parse::<f32>().ok())
        .filter(|v| v.is_finite() && (MIN_DISPLAY_DPI..=MAX_DISPLAY_DPI).contains(v))
        .or_else(|| {
            settings
                .get_with_origin("layout.display_dpi")
                .ok()
                .filter(|(_, origin)| *origin != Origin::BuiltInDefault)
                .and_then(|(val, _)| val.as_float().map(|f| f as f32))
                .filter(|v| v.is_finite() && (MIN_DISPLAY_DPI..=MAX_DISPLAY_DPI).contains(v))
        })
        .or_else(|| {
            saved_op
                .get("display_dpi")
                .and_then(Value::as_f64)
                .map(|f| f as f32)
                .filter(|v| v.is_finite() && (MIN_DISPLAY_DPI..=MAX_DISPLAY_DPI).contains(v))
        });

    let dpi = explicit_dpi
        .or_else(|| {
            crate::native::surface_dpi_x1000()
                .filter(|&d| d > 0)
                .map(|d| (d as f32 / 1000.0).clamp(MIN_DISPLAY_DPI, MAX_DISPLAY_DPI))
        })
        .unwrap_or(DPI_BASELINE);

    GuiLayoutTarget::resolve(logical_w, logical_h, dpi, pinned_scale, margin)
}

/// Resolve the live GUI layout target from persisted `studio.json` settings,
/// environment overrides, and live OS DPI, failing explicitly if `studio.json`
/// is corrupt or if a `DISC_LIBRARY_LAYOUT_*` override is out of range.
pub(crate) fn gui_layout_target() -> R<crate::layout_scaling::GuiLayoutTarget> {
    let settings = runtime_settings()?;
    for key in [
        "layout.scale_preference",
        "layout.display_dpi",
        "layout.window_width",
        "layout.window_height",
        "layout.margin",
    ] {
        if let Some((variable, raw)) = crate::overrides::studio_environment(key)? {
            if let Some(descriptor) = settings.descriptor(key) {
                let value = crate::settings_registry::parse_text_value(descriptor.kind, &raw)
                    .map_err(|e| format!("{variable}: {e}"))?;
                descriptor
                    .rule
                    .check(descriptor.kind, &value)
                    .map_err(|e| format!("{variable}: {e}"))?;
            }
        }
    }
    Ok(gui_layout_target_for(&settings))
}

/// Resolve the live desktop monitors and input payload for `layout_scaling`.
///
/// Honors explicit `displays` and explicit/saved `layout.display_dpi` overrides
/// as synthetic profile evaluations. Otherwise enumerates the live desktop
/// monitors with their exact physical framebuffer dimensions and `Xft.dpi` /
/// per-monitor DPI so `profile`, `fit_window_to_screen`, and the live GUI
/// window report identical geometry, scale, and physical metrics.
fn live_layout_context(
    request: &Value,
    raw_input: &Value,
) -> R<(Value, Vec<crate::scaling_widgets::LiveMonitor>)> {
    use crate::layout_scaling::{
        DisplayScale, DPI_BASELINE, MAX_DISPLAY_DPI, MAX_WINDOW_DIM, MIN_DISPLAY_DPI,
        MIN_WINDOW_HEIGHT, MIN_WINDOW_WIDTH,
    };
    use crate::scaling_widgets::LiveMonitor;
    use crate::settings_registry::Origin;

    let explicit_map = raw_input.as_object().ok_or("Expected layout fields")?;

    if request.get("displays").is_some() {
        // An explicit `displays` request describes monitors, not the single
        // window. The single-window defaults operation_input merged in are
        // inert for it, and must not re-introduce the displays-versus-single
        // window ambiguity the caller's raw request was validated against.
        let mut resolved = request.clone();
        if let Some(map) = resolved.as_object_mut() {
            for field in ["display_dpi", "window_width", "window_height"] {
                if !explicit_map.contains_key(field) {
                    map.remove(field);
                }
            }
        }
        return Ok((resolved, Vec::new()));
    }
    let settings = runtime_settings()?;
    let saved_op = settings
        .get_with_origin("layout_scaling")
        .ok()
        .filter(|(_, origin)| *origin != Origin::BuiltInDefault)
        .and_then(|(val, _)| val.as_text().map(str::to_owned))
        .and_then(|raw| operation_defaults("layout_scaling", &raw).ok())
        .unwrap_or_default();

    let custom_dpi = explicit_map.contains_key("display_dpi")
        || saved_op.contains_key("display_dpi")
        || crate::overrides::studio_environment("layout.display_dpi")?.is_some()
        || settings
            .get_with_origin("layout.display_dpi")
            .map_err(|e| e.to_string())?
            .1
            != Origin::BuiltInDefault;

    if custom_dpi {
        return Ok((request.clone(), Vec::new()));
    }

    let bounds_physical = crate::native::display_bounds_are_physical() || cfg!(target_os = "linux");
    let monitors: Vec<LiveMonitor> = disc_os_ffi::capture_devices::enumerate_monitors()
        .into_iter()
        .filter_map(|monitor| {
            let reported_dpi = if monitor.dpi_x1000 > 0 {
                monitor.dpi_x1000 as f64 / 1000.0
            } else {
                f64::from(DPI_BASELINE) * f64::from(monitor.scale_percent.max(1)) / 100.0
            };
            let os_dpi =
                reported_dpi.clamp(f64::from(MIN_DISPLAY_DPI), f64::from(MAX_DISPLAY_DPI)) as f32;
            let density = DisplayScale::from_dpi(os_dpi).factor();
            let physical = |edge: u32| -> u32 {
                if bounds_physical {
                    edge
                } else {
                    (f64::from(edge) * f64::from(density)).round().max(1.0) as u32
                }
            };
            let pw = physical(monitor.bounds.width);
            let ph = physical(monitor.bounds.height);
            if (MIN_WINDOW_WIDTH..=MAX_WINDOW_DIM).contains(&pw)
                && (MIN_WINDOW_HEIGHT..=MAX_WINDOW_DIM).contains(&ph)
            {
                Some(LiveMonitor {
                    physical_width: pw,
                    physical_height: ph,
                    dpi: os_dpi,
                })
            } else {
                None
            }
        })
        .collect();

    if monitors.is_empty() {
        let mut input = request.clone();
        if let Some(dpi_x1000) = crate::native::surface_dpi_x1000().filter(|&d| d > 0) {
            let os_dpi = (dpi_x1000 as f64 / 1000.0)
                .clamp(f64::from(MIN_DISPLAY_DPI), f64::from(MAX_DISPLAY_DPI));
            input["display_dpi"] = json!(os_dpi);
        }
        return Ok((input, Vec::new()));
    }

    Ok((request.clone(), monitors))
}

pub(crate) fn gui_dvd_remote_with_frame(
    input: &str,
) -> R<(Value, Option<crate::dvd_remote::DecodedFrame>)> {
    let x = operation_input("dvd_remote", input, true)?;
    if x["action"] == "window" {
        let report = crate::dvd_remote_window::window_operation(&x, &crate::queue::home())?;
        return Ok((report, None));
    }
    let (report, frame) = crate::dvd_remote::operation_with_frame(&x, &crate::queue::home())?;
    if let Some(source) = report["source"].as_str() {
        crate::dvd_remote_window::notify_window_update(Path::new(source), &report, frame.as_ref());
    }
    Ok((report, frame))
}

fn execute_operation(
    name: &str,
    input: &str,
    gui: bool,
    movie: Option<&crate::photo_slideshow::Progress>,
) -> R<Value> {
    let request = request_value(name, input)?;
    let x = operation_fields(name, &request, gui)?;
    let caption_runtime = if gui {
        crate::caption_burn_in::LiveRuntimeMode::InProcess
    } else {
        crate::caption_burn_in::LiveRuntimeMode::PersistedCli
    };
    run_operation_inner(name, x, &request, movie, caption_runtime)
}

pub(crate) fn run_operation(
    name: &str,
    x: Value,
    input: &Value,
    movie: Option<&crate::photo_slideshow::Progress>,
) -> R<Value> {
    run_operation_inner(
        name,
        x,
        input,
        movie,
        crate::caption_burn_in::LiveRuntimeMode::InProcess,
    )
}

pub(crate) fn run_operation_in_server(
    name: &str,
    x: Value,
    input: &Value,
    movie: Option<&crate::photo_slideshow::Progress>,
) -> R<Value> {
    run_operation_inner(
        name,
        x,
        input,
        movie,
        crate::caption_burn_in::LiveRuntimeMode::PersistentServer,
    )
}

fn try_route_caption_burn_in_to_local_runtime(request: &Value) -> R<Option<Value>> {
    let conn_path = crate::queue::home().join(crate::bridge::RUNTIME_CONNECTION_FILE);
    if std::fs::symlink_metadata(&conn_path).is_ok_and(|meta| meta.file_type().is_symlink()) {
        return Ok(None);
    }
    if !conn_path.is_file() {
        return Ok(None);
    }
    let Ok(client) = crate::net::Client::load(&conn_path) else {
        return Ok(None);
    };
    if std::net::TcpStream::connect_timeout(&client.addr, std::time::Duration::from_millis(250))
        .is_err()
    {
        return Ok(None);
    }
    client.rpc(
        "initialize",
        json!({"protocolVersion":crate::net::VERSION,"capabilities":{},"clientInfo":{"name":"Studio","version":crate::net::VERSION}}),
    )?;
    client.rpc("notifications/initialized", json!({}))?;
    let mut response = client.call("caption_burn_in", request.clone())?;
    if let Some(obj) = response.as_object_mut() {
        obj.insert("routed".into(), json!(true));
        if let Some(live) = obj.get_mut("live").and_then(Value::as_object_mut) {
            live.insert("routed".into(), json!(true));
        }
    }
    Ok(Some(response))
}

fn caption_burn_in_operation(
    x: &Value,
    runtime: crate::caption_burn_in::LiveRuntimeMode,
) -> R<Value> {
    let action = crate::caption_burn_in::validate_request(x)?;
    if matches!(
        action.as_str(),
        "live_start" | "live_ingest" | "live_status" | "live_stop"
    ) {
        if let Some(connection) = x
            .get("connection")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            let mut forwarded = x.clone();
            if let Some(map) = forwarded.as_object_mut() {
                map.remove("connection");
            }
            let mut response = call_studio_connection(connection, "caption_burn_in", forwarded)?;
            if let Some(obj) = response.as_object_mut() {
                obj.insert("routed".into(), json!(true));
                obj.insert("connection".into(), json!(connection));
                if let Some(live) = obj.get_mut("live").and_then(Value::as_object_mut) {
                    live.insert("routed".into(), json!(true));
                }
            }
            return Ok(response);
        }
        if runtime == crate::caption_burn_in::LiveRuntimeMode::PersistedCli {
            if let Some(routed) = try_route_caption_burn_in_to_local_runtime(x)? {
                return Ok(routed);
            }
        }
    }
    crate::caption_burn_in::operation_with_runtime(x, runtime)
}

fn run_operation_inner(
    name: &str,
    x: Value,
    input: &Value,
    movie: Option<&crate::photo_slideshow::Progress>,
    caption_runtime: crate::caption_burn_in::LiveRuntimeMode,
) -> R<Value> {
    use crate::*;
    // Local history and its settings don't require a media resource policy.
    if name == "job_notifications" {
        return notification_operation(&x);
    }
    // The save locations are settings and previews only: no media policy,
    // no media work, and no worker pool is consulted for them.
    if name == "save_locations" {
        return save_locations_operation(&x);
    }
    sync_memory_budget_settings()?;
    let result = match name {
        "dvd_nav" => dvd_nav::operation(&x),
        "dvd_remote" => {
            if x["action"] == "window" {
                dvd_remote_window::window_operation(&x, &queue::home())
            } else {
                let (report, frame) = dvd_remote::operation_with_frame(&x, &queue::home())?;
                if let Some(source) = report["source"].as_str() {
                    dvd_remote_window::notify_window_update(
                        Path::new(source),
                        &report,
                        frame.as_ref(),
                    );
                }
                Ok(report)
            }
        }
        "render_queue" => render::operation(&x),
        "photo_slideshow" => photo_slideshow::operation(&x, movie.unwrap_or(&Default::default())),
        "audio_visualization" => audio_visualization::operation(&x),
        "disc_mastering" => disc_mastering::operation(&x),
        "iso_archive" => iso_archive::operation(&x),
        "transport_srt" => stream::operation(&x),
        "transport_rist" => transport_rist::operation(&x),
        "video_filters" | "keyframe_motion" | "motion_graphics" | "interchange_atoms"
        | "chroma_key" | "halftone_print" | "privacy_pixelation" | "posterize_effect" | "motion_blur" | "oil_paint_effect" | "kaleidoscope" | "tilt_shift" | "watercolor_effect" => {
            picture::operation(name, &x)
        }
        "emboss_effect" => emboss_effect::operation(&x),
        "bloom_effect" => bloom_media::operation(&x, None),
        "alpha_channel_export" => crate::alpha_channel::operation(&x),
        "subtitle_image_recognition" => crate::subtitle_image_recognition::operation(&x),
        "dpx_sequence_export" => crate::dpx_sequence::operation(&x),
        "radiance_hdr_export" => crate::radiance_hdr::operation(&x),
        "png_sequence" => crate::png_sequence::operation(&x),
        "tiff_sequence_export" => crate::tiff_sequence::operation(&x),
        "cineon_sequence_export" => crate::film_log_sequence::operation(&x),
        "contact_sheet" => crate::contact_sheet::operation(&x),
        "playback_preview_thumbnails" => playback_preview_thumbnails_operation(&x, None),
        "watch_state" if x["action"] == "library" => {
            let catalog = library_catalog::Catalog::open(&library_catalog_config().catalog_dir)?;
            crate::watch_state::operation_with_catalog(
                &x,
                &queue::home(),
                catalog.entries().values().map(|entry| entry.path.as_str()),
            )
        }
        "watch_state" => crate::watch_state::operation_in(&x, &queue::home()),
        "subtitle_search" => subtitle_operation(&x, &Default::default()),
        "hdr_metadata" => crate::hdr_passthrough::operation(&x),
        "adaptive_stream_export" => crate::adaptive_stream_export::operation(&x),
        "webp_sequence" => crate::webp_sequence::operation(&x),
        "jpeg_sequence" => crate::jpeg_sequence::operation(&x),
        "qoi_sequence" => crate::qoi_sequence::operation(&x),
        "bmp_sequence" => crate::bmp_sequence::operation(&x),
        "psd_sequence" => crate::psd_sequence::operation(&x),
        "library_playlists" => crate::library_playlists::operation(&x),
        "farbfeld_sequence" => crate::farbfeld_sequence::operation(&x),
        "dds_sequence" => crate::dds_sequence::operation(&x),
        "sgi_rgb_sequence" => crate::sgi_rgb_sequence::operation(&x),
        "pcx_sequence" => crate::pcx_sequence::operation(&x).map(|report| report.into_parts().0),
        "verified_copy_repair" => crate::verified_copy_repair::operation(&x),
        "copy_repair" => crate::copy_repair::operation(&x),
        "jpeg_xl_sequence_export" => crate::jpegxl::operation(&x),
        "capture_playbooks" => {
            let limits = playbook_limits(&x)?;
            capture_playbooks::with_limits(&limits, || edit::operation(name, &x))
        }
        "timeline_edl" | "hotkey_macros" | "proxy_smartrender" | "media_organizer"
        | "nested_sequences" => edit::operation(name, &x),
        "autopilot" => autopilot::operation(&x),
        "library_catalog" => library_catalog::operation(&x, &library_catalog_config()),
        "media_version_grouping" => crate::media_version_grouping::operation(&x, None),
        "library_tag_naming" => crate::library_tag_naming::operation(&x, None),
        "portable_device_transfer" => {
            let raw = crate::portable_device_transfer::operation_json(&x.to_string(), None)?;
            serde_json::from_str(&raw).map_err(|e| format!("portable_device_transfer response: {e}"))
        }
        "library_search" => crate::library_search::operation(&x, &library_catalog_config()),
        "actor_director_tag_search" => {
            crate::actor_director_tag_search::operation(&x, &library_catalog_config())
        }
        "media_metadata" => crate::media_metadata::operation(&x),
        "per_app_audio" => per_app_audio::operation(&x),
        crate::game_capture::OPERATION => crate::game_capture::operation(&x),
        "studio_audio_mixer" | "scene_transitions" | "mixer_widgets" | "audio_restoration"
        | "time_remap" | "multicam_sync" | "audio_loudness" | "audio_mastering" | "audio_route"
        | "speech_boost" | "spoken_language" | "audio_ducking" | "live_voice_chain" => {
            sound::operation(name, &x)
        }
        "keyframe_restoration" => {
            let token = crate::net::operation_token().unwrap_or_default();
            keyframe_media::operation(&x, &token, None)
        }
        "frame_interpolation" => sound::operation(name, &x),
        "ab_compare" => comparison::operation(&x),
        "scene_collections" => scene_collections_operation(&x),
        "scene_cut" => crate::scene_cut::operation(&x),
        "combing_detection" => crate::combing_video::operation(&x, &Default::default(), None),
        "silence_splitting" => crate::silence_splitting::operation(&x, None),
        "target_quality_encoding" => crate::scene_cut::target_quality::operation(&x, None),
        "generation_loss_detection" => crate::generation_loss_operation::operation(
            &x,
            &Default::default(),
            &Default::default(),
        ),
        "beat_analysis" => crate::beat_analysis::operation(&x),
        // One-shot CLI runs operate on persisted widget configuration only;
        // live studio actions require `--serve` or the GUI and are refused inside
        // `operation` so the CLI never returns fake live receipts.
        "capture_studio_widgets" => capture_studio_widgets::operation(&x),
        "universal_auto_capture" => crate::universal_auto_capture::operation(&x),
        "layout_scaling" => {
            let (resolved, monitors) = live_layout_context(&x, input)?;
            if monitors.is_empty() {
                scaling_widgets::operation(&resolved)
            } else {
                scaling_widgets::operation_with_monitors(&resolved, &monitors)
            }
        }
        "drive_health" => drive_health_operation(&x),
        "drive_watch" => drive_watch_operation(&x),
        "disc_identify" => disc_identify_operation(&x),
        "network_delivery" => network_delivery_operation(&x),
        "output_projector" => crate::output_projector::operation(&x),
        "memory_budget" => memory_budget_operation(&x),
        "audio_track_splitter" => {
            sync_memory_budget_settings()?;
            crate::audio_track_splitter::operation(&x)
        }
        "music_video_rip" => {
            sync_memory_budget_settings()?;
            crate::music_video_rip::operation(&x)
        }
        "replay_gain_tagging" => {
            sync_memory_budget_settings()?;
            crate::replay_gain_tagging::operation(&x, &std::sync::atomic::AtomicBool::new(false))
        }
        "intro_credits_markers" => {
            sync_memory_budget_settings()?;
            crate::intro_credits_markers::operation(&x)
        }
        "loudness_normalizer" => {
            sync_memory_budget_settings()?;
            crate::loudness_normalizer::operation(&x)
        }
        "audio_bitcrusher" => bitcrusher_operation(&x, None),
        "audio_phaser" => {
            sync_memory_budget_settings()?;
            let stop = crate::net::operation_token().unwrap_or_default();
            crate::audio_phaser::operation(&x, &stop)
        }
        "audio_vibrato" => {
            sync_memory_budget_settings()?;
            crate::vibrato::operation(&x, None)
        }
        "audio_reverb" => {
            sync_memory_budget_settings()?;
            crate::audio_reverb::operation(&x)
        }
        "audio_declipping" => {
            sync_memory_budget_settings()?;
            crate::audio_declipping_media::operation(&x, crate::net::operation_token().as_deref())
        }
        "audio_dereverberation" => {
            sync_memory_budget_settings()?;
            crate::dereverberation::operation(&x, crate::net::operation_token().as_deref())
        }
        "au_import" => crate::au_import::operation(&x),
        "audio_stereo_widening" => crate::stereo_media::operation(
            &x, &std::sync::atomic::AtomicBool::new(false),
        ),
        "ircam_audio_import" => crate::ircam_audio_import::operation(
            &x, &std::sync::atomic::AtomicBool::new(false),
        ),
        "audio_tremolo" => {
            let stop = crate::net::operation_token().unwrap_or_default();
            crate::tremolo_media::operation(&x, &stop)
        }
        "surround_upmix" => {
            sync_memory_budget_settings()?;
            crate::surround_upmix::operation(&x)
        }
        "subtitle_alignment" => {
            sync_memory_budget_settings()?;
            crate::subtitle_alignment::operation(&x)
        }
        "flanger_effect" => {
            sync_memory_budget_settings()?;
            crate::flanger_effect::operation(&x)
        }
        "desktop_audio_loopback" => {
            use crate::desktop_audio_loopback as desktop;
            use crate::settings_registry::SettingValue;

            let dir = crate::queue::home();
            desktop::hydrate_studio_source_from_dir(&dir);
            if x["action"] == "start" {
                sync_memory_budget_settings()?;
            }
            if x["action"] != "select" {
                return desktop::operation(&x);
            }

            // Serialize read/modify/write with settings edits and other selectors.
            let selection = desktop::studio_selection(&x)?;
            std::fs::create_dir_all(&dir).map_err(|e| e.to_string())?;
            let writer = File::options()
                .create(true)
                .read(true)
                .write(true)
                .open(dir.join("studio.lock"))
                .map_err(|e| e.to_string())?;
            writer.lock().map_err(|e| e.to_string())?;
            let mut reg = runtime_settings()?;
            let raw = selection
                .device
                .as_deref()
                .or(selection.device_name.as_deref())
                .unwrap_or("Default");
            let device = if !selection.enabled {
                "Disabled".to_owned()
            } else if selection.kind.as_deref() == Some("application")
                && !raw.starts_with("app_audio:")
                && !raw.starts_with("application_audio:")
            {
                format!("app_audio:{raw}")
            } else {
                raw.to_owned()
            };
            reg.set_user("audio.desktop_device_1", SettingValue::Text(device))
                .map_err(|e| e.to_string())?;
            if selection.sample_rate > 0 {
                reg.set_user(
                    "audio.sample_rate_hz",
                    SettingValue::Int(selection.sample_rate.into()),
                )
                .map_err(|e| e.to_string())?;
            }
            let layout = match selection.channels {
                1 => Some("mono"),
                2 => Some("stereo"),
                3 => Some("surround_2_1"),
                4 => Some("surround_4_0"),
                6 => Some("surround_5_1"),
                8 => Some("surround_7_1"),
                _ => None,
            };
            if let Some(layout) = layout {
                reg.set_user("audio.channels", SettingValue::Text(layout.to_owned()))
                    .map_err(|e| e.to_string())?;
            }
            // The source delay is fractional and independent of the whole-program
            // timeline. Storing it in audio.sync_offset_ms would apply it twice.
            selection.save_to_dir(&dir)?;
            save_studio_settings_unlocked(&reg, &dir)?;
            let response =
                serde_json::json!({"selected":true,"studio_selection":selection.to_json()});
            desktop::select_studio_source(selection);
            Ok(response)
        }
        "spectral_audio_editor" => {
            sync_memory_budget_settings()?;
            crate::spectral_audio_editor::operation(&x)
        }
        "audio_fingerprint" => {
            sync_memory_budget_settings()?;
            crate::audio_fingerprint::operation(&x)
        }
        "cd_rip" => crate::cd_rip::operation(&x),
        "radio_recorder" => {
            sync_memory_budget_settings()?;
            if x.as_object().is_some_and(targets_radio_recorder_store) {
                crate::radio_recorder::operation(&x)
            } else {
                radio_podcast::radio_operation(&x)
            }
        }
        "radio_song_history" => {
            sync_memory_budget_settings()?;
            crate::radio_song_history::operation(&x)
        }
        "radio_hub" => crate::media_hub::radio_operation(&x),
        "audials_autotag" => {
            sync_memory_budget_settings()?;
            crate::audials_autotag::operation(&x)
        }
        "podcast_hub" => crate::media_hub::podcast_operation(&x),
        "audiobook_hub" => crate::media_hub::audiobook_operation(&x),
        "premiere_ingest" => {
            sync_memory_budget_settings()?;
            crate::premiere_ingest::operation(&x)
        }
        "recording_pause" => recording_pause_operation(&x),
        "whep_studio" => crate::screen_capture::studio::whep::operation(&x),
        "sdi_input" => crate::screen_capture::studio::sdi::operation(&x),
        "web_page" => {
            sync_memory_budget_settings()?;
            crate::web_page::operation(&x)
        }
        "radio_podcast" => crate::radio_subscriptions::dispatch(&x),
        "broadcast_capture" => {
            sync_memory_budget_settings()?;
            let mode = effective_memory_budget_policy()?.mode;
            crate::broadcast_capture::operation_in(&x, &crate::queue::home(), mode)
        }
        "crash_safe_recover" => crash_safe_mp4::operation_with_reconciler(
            &x,
            recording_recovery_prompt::is_active_recording,
            recording_recovery_prompt::verify_and_reconcile_iso_recovery,
        ),
        "recording_recovery_prompt" => recording_recovery_prompt::operation(&x),
        "podcast_manager" => {
            sync_memory_budget_settings()?;
            radio_podcast::podcast_operation(&x)
        }
        "hw_encoder_tuning" => crate::hw_encoder_tuning::operation(
            &x,
            &saved_delivery()?,
            &crate::media::encoder_families(),
        ),
        "codec_widgets" => crate::codec_widgets::operation(
            &x,
            &saved_delivery()?,
            &crate::media::encoder_families(),
        ),
        "streaming_outputs" => streaming_outputs_operation(&x),
        "composition_outputs" => crate::composition_outputs::operation(&x, None),
        "stream_health" => stream_health_operation(&x),
        "capture_performance" => capture_performance_operation(&x),
        "jpeg2000" => jpeg2000_operation(&x),
        "workload_scheduler" => crate::npu_scheduler::operation(&x),
        "accel_kernels" => crate::accel_kernels::operation(&x),
        "preview_viewport" => {
            sync_memory_budget_settings()?;
            preview_viewport::operation(&x)
        }
        "vhs_calibration" => crate::vhs_calibration::operation(&x),
        "vhs_restore" => crate::vhs_restore::operation(&x),
        "auto_reframe" => {
            sync_memory_budget_settings()?;
            crate::auto_reframe::operation(&x)
        }
        "playback_loops" => crate::playback_loops::operation_with_renderer(
            &x, &crate::playback_loops::store_path(), crate::audio_io::render_loop,
        ),
        "legacy_intake" => {
            sync_memory_budget_settings()?;
            crate::legacy_intake::operation(&x)
        }
        "conversion_profiles" => crate::conversion_profiles::operation(&x, |_, _| Ok(())),
        "restore_presets" => crate::restore_presets::operation(&x),
        "studio_compositor" => {
            sync_memory_budget_settings()?;
            crate::screen_capture::studio::compositor::operation(&x)
        }
        "vc3_codec" => crate::vc3_codec::operation(&x),
        "video_capture_device" => crate::video_capture_device::operation(&x),
        "color_scopes" => {
            sync_memory_budget_settings()?;
            register_scope_codecs();
            color_scopes::operation(&x)
        }
        "faded_color_restoration" => {
            sync_memory_budget_settings()?;
            crate::faded_color_media::operation(&x, None)
        }
        "rolling_shutter" => {
            sync_memory_budget_settings()?;
            crate::rolling_shutter::operation(&x)
        }
        crate::private_data_redaction::NAME => {
            sync_memory_budget_settings()?;
            crate::private_data_redaction::operation(&x, None)
        }
        "teletext_subtitles" => {
            let token = crate::net::operation_token().unwrap_or_default();
            teletext_operation(&x, &token)
        }
        "motion_tracking_masks" => {
            sync_memory_budget_settings()?;
            register_scope_codecs();
            crate::motion_tracking_masks::operation(&x)
        }
        "caption_burn_in" => {
            sync_memory_budget_settings()?;
            register_scope_codecs();
            caption_burn_in_operation(&x, caption_runtime)
        }
        "teleprompter_overlay" => teleprompter_operation(&x, crate::net::operation_token().as_deref()),
        "spherical_video" => {
            sync_memory_budget_settings()?;
            crate::spherical_video::operation(&x)
        }
        "clip_color_match" => {
            sync_memory_budget_settings()?;
            register_scope_codecs();
            crate::clip_color_match::operation(&x)
        }
        "library_export" => crate::library_export::operation(&x),
        "delivery_presets" => delivery_presets::request(&x),
        "captions" => crate::captions_operation::operation(&x),
        "ad_breaks" => {
            sync_memory_budget_settings()?;
            crate::ad_breaks::operation(&x)
        }
        "post_save_verification" => crate::post_save_verification::operation(&x),
        "render_delay" => {
            sync_memory_budget_settings()?;
            render_delay_operation(&x)
        }
        "source_scroll" => {
            sync_memory_budget_settings()?;
            source_scroll_operation(&x)
        }
        "video_stabilizer" => {
            sync_memory_budget_settings()?;
            register_stabilizer_host();
            crate::video_stabilizer::operation(&x)
        }
        "lip_sync_correction" => {
            sync_memory_budget_settings()?;
            lip_sync_media::operation(&x, &std::sync::atomic::AtomicBool::new(false))
        }
        "watch_folder_auto_convert" => crate::watch_folder_convert_live::operation(&x),
        "midi_control" => midi_control_operation(&x),
        "timecode_slate" => crate::timecode_slate::operation(&x),
        "tga_sequence_export" => crate::tga_sequence::operation(&x),
        "animated_gif" => {
            sync_memory_budget_settings()?;
            crate::animated_gif::operation(&x)
        }
        // The live actions reach the recording running in this process; the
        // offline actions work on a finished file and need no session.
        "live_chapter_markers" => {
            crate::live_chapter_markers::register_fragmented_iso_salvager(|path| {
                let summary = crate::crash_safe_mp4::inspect(path)?;
                let total_samples: usize = summary.tracks.iter().map(|t| t.samples).sum();
                if summary.fragments == 0 || total_samples == 0 {
                    return Ok(None);
                }
                let recovered = crate::crash_safe_mp4::recover(path)?;
                let _ = crate::recording_recovery_prompt::verify_and_reconcile_iso_recovery(path);
                let duration_ms = recovered
                    .tracks
                    .iter()
                    .map(|t| t.duration_ms)
                    .max()
                    .unwrap_or(0);
                Ok(Some(duration_ms))
            });
            let live = crate::live_chapter_markers::current();
            if let (Some(session), Ok(reg)) = (&live, runtime_settings()) {
                if let Ok(mut held) = session.lock() {
                    held.set_settings(crate::live_chapter_markers::LiveSettings::from_registry(
                        &reg,
                    ));
                }
            }
            crate::live_chapter_markers::operation(&x, live)
        }
        "dlna" => {
            let action = x.get("action").and_then(|v| v.as_str()).unwrap_or("status");
            let fields = x.as_object().cloned().unwrap_or_default();
            crate::dlna::validate_request(action, &fields)?;
            crate::dlna::operation(&x)
        }
        crate::bonus_extras::OPERATION => crate::bonus_extras::operation(&x),
        _ => Err("Unknown operation".into()),
    };
    // The widget operation leaves the two widgets holding state. Persist the
    // state the result carries, so the next call - on this machine or on the
    // server - seeds the widgets from it.
    if name == "capture_studio_widgets" {
        if let Ok(out) = result.as_ref() {
            let mut settings = runtime_settings()?;
            persist_widget_state(&mut settings, out)?;
        }
    }
    // The delivery preset operation persists the catalog its `add`,
    // `replace`, `remove` or `import` produced, so every later request - on
    // this machine or on the server - loads the runtime extension instead of
    // starting from the published presets again.
    if name == "delivery_presets" {
        if let Ok(out) = result.as_ref() {
            persist_delivery_presets(out)?;
        }
    }
    result
}

#[path = "scope_movie.rs"]
pub(crate) mod scope_movie;
pub(crate) use scope_movie::samples as scope_samples;

fn register_scope_codecs() {
    let _ = crate::color_scopes::VIDEO_DECODER.set(decode_color_scopes_video);
    let _ = crate::color_scopes::MOVIE_WRITER.set(scope_movie::render);
}

#[path = "video_stabilizer_media.rs"]
mod video_stabilizer_media;

#[path = "lip_sync_media.rs"]
mod lip_sync_media;

/// Registers the streaming host media services the video stabilisation
/// operation runs through.
fn register_stabilizer_host() {
    video_stabilizer_media::register_host();
}

pub(crate) fn color_preview(
    input: &Value,
) -> R<(crate::color_scopes::Frame, crate::color_scopes::Frame)> {
    sync_memory_budget_settings()?;
    register_scope_codecs();
    let request = operation_input("color_scopes", &input.to_string(), true)?;
    crate::color_scopes::preview(&request)
}

/// Screen the first frame of a source for the live preview of the halftone
/// operation panel.
pub(crate) fn halftone_preview(input: &Value) -> R<crate::halftone_print::Preview> {
    sync_memory_budget_settings()?;
    register_scope_codecs();
    crate::halftone_print::preview(input)
}

/// Hide the regions of the first frame of a source for the live preview of the
/// privacy operation panel.
pub(crate) fn privacy_preview(input: &Value) -> R<crate::privacy_pixelation::Preview> {
    sync_memory_budget_settings()?;
    register_scope_codecs();
    crate::privacy_pixelation::preview_str(&input.to_string())
}

/// Screen the first frame of a source for the live preview of the emboss
/// operation panel. The preview carries the picture before the relief and
/// the picture the relief is cast over.
pub(crate) fn emboss_preview(input: &Value) -> R<crate::emboss_effect::Preview> {
    sync_memory_budget_settings()?;
    register_scope_codecs();
    crate::emboss_effect::preview(input)
}

/// Read the first frame of a source and reduce it, for the live before and
/// after preview of the posterize operation panel.
pub(crate) fn posterize_preview(input: &Value) -> R<crate::posterize_effect::Preview> {
    sync_memory_budget_settings()?;
    register_scope_codecs();
    crate::posterize_effect::preview_str(&input.to_string())
}

/// Render the first frame of a source for the live preview of the kaleidoscope
/// operation panel.
pub(crate) fn kaleidoscope_preview(input: &Value) -> R<crate::kaleidoscope::Preview> {
    sync_memory_budget_settings()?;
    register_scope_codecs();
    let request = merged_operation_fields("kaleidoscope", input, true, true)?;
    crate::kaleidoscope::preview(&request)
}

/// Render a photo or video frame for the live preview of the tilt-shift
/// miniature operation panel, including optional focus-region overlay and
/// keyframe evaluation.
pub(crate) fn tilt_shift_preview(input: &Value) -> R<crate::tilt_shift::Preview> {
    sync_memory_budget_settings()?;
    register_scope_codecs();
    crate::tilt_shift::preview(input)
}

/// Render the first frame of a source for the live preview of the motion blur
/// operation panel.
pub(crate) fn motion_blur_preview(input: &Value) -> R<crate::motion_blur::Preview> {
    sync_memory_budget_settings()?;
    register_scope_codecs();
    crate::motion_blur::preview(input)
}

/// Paint the first frame of a source for the live preview of the watercolour
/// operation panel.
pub(crate) fn watercolor_preview(input: &Value) -> R<crate::watercolor_effect::Preview> {
    sync_memory_budget_settings()?;
    register_scope_codecs();
    crate::watercolor_effect::preview(input)
}

pub(crate) fn queued_grade(input: &Value, cancelled: &dyn Fn() -> bool) -> R<Value> {
    sync_memory_budget_settings()?;
    register_scope_codecs();
    let request = operation_input("color_scopes", &input.to_string(), false)?;
    crate::color_scopes::grade_with_cancel(&request, cancelled)
}

type SignalTags = (Option<u16>, Option<u16>, Option<u16>, Option<bool>);

// Bitstream VUI travels with a lossless remux. Container metadata fills
// unspecified fields independently; dimensions are the final matrix fallback.
fn scope_signal<T: Copy + Into<u16>>(
    width: usize,
    height: usize,
    y: &[T],
    u: &[T],
    v: &[T],
    depth: u8,
    vui: SignalTags,
    container: SignalTags,
) -> R<crate::color_scopes::Frame> {
    let resolve = |a: Option<u16>, b: Option<u16>| a.filter(|&n| n != 2).or(b.filter(|&n| n != 2));
    let primaries = resolve(vui.0, container.0);
    let transfer = resolve(vui.1, container.1);
    let matrix = resolve(vui.2, container.2).unwrap_or_else(|| {
        if primaries == Some(9) {
            9
        } else if width >= 1280 || height >= 720 {
            1
        } else {
            6
        }
    });
    let (red, green, blue) = crate::media_pipeline::color::yuv420p_matrix_to_rgb16(
        y,
        u,
        v,
        width,
        height,
        depth,
        matrix,
        vui.3.or(container.3).unwrap_or(false),
        transfer,
    )?;
    Ok(crate::color_scopes::Frame {
        width,
        height,
        red,
        green,
        blue,
        depth,
        alpha: None,
        primaries,
        transfer,
        matrix: Some(matrix),
    })
}

fn scope_avc(
    config: &[u8],
    tags: SignalTags,
    start: usize,
    target: usize,
    mut packet: impl FnMut(usize) -> R<Vec<u8>>,
) -> R<crate::color_scopes::Frame> {
    let mut decoder = crate::media_pipeline::h264::BaselineH264Decoder::from_avcc(config)?;
    for index in start..target {
        decoder.decode_avcc_sample_checked(&packet(index)?)?;
    }
    let p = decoder.decode_avcc_sample(&packet(target)?)?;
    scope_avc_picture(&decoder, p, tags)
}

fn scope_avc_picture(
    decoder: &crate::media_pipeline::h264::BaselineH264Decoder,
    p: crate::media_pipeline::h264::DecodedYuvFrame,
    tags: SignalTags,
) -> R<crate::color_scopes::Frame> {
    let vui = (
        decoder.vui_primaries().map(u16::from),
        decoder.vui_transfer().map(u16::from),
        decoder.vui_matrix_coefficients().map(u16::from),
        decoder.vui_full_range(),
    );
    scope_signal(p.width, p.height, &p.y, &p.u, &p.v, 8, vui, tags)
}

fn scope_hevc(
    config: &[u8],
    tags: SignalTags,
    total: usize,
    display: usize,
    mut packet: impl FnMut(usize) -> R<Vec<u8>>,
) -> R<crate::color_scopes::Frame> {
    // Drain the decoded picture buffer exactly once, in display order.
    // Discard preceding pictures at the point of emission, even on a long seek.
    let mut decoder = crate::legacy_footage::hevc::dec::HvccStreamDecoder::from_hvcc(config)?;
    let mut ordinal = 0;
    for i in 0..=total {
        let pictures = if i == total {
            decoder.flush_signal()
        } else {
            let bytes = packet(i)?;
            decoder.push_signal(&bytes)?
        };
        for p in pictures {
            if ordinal == display {
                return scope_signal(p.width, p.height, &p.y, &p.u, &p.v, p.depth, p.color, tags);
            }
            ordinal += 1;
        }
    }
    Err("Missing HEVC presentation picture".into())
}

fn scope_decode_budget(width: u64, height: u64, hevc: bool) -> R<crate::color_scopes::BudgetLease> {
    // Coexisting reference surfaces, block metadata, prediction scratch,
    // selected RGB planes, and HEVC's display-ordered 16-bit 4:2:0 output.
    let picture = width
        .max(1)
        .div_ceil(64)
        .saturating_mul(height.max(1).div_ceil(64))
        .saturating_mul(4096);
    let output = if hevc { 16 * 3 } else { 0 };
    crate::color_scopes::reserve_budget(picture.saturating_mul(128u64.saturating_add(output)))
}

fn color_scopes_frame_from_rgb24(
    width: usize,
    height: usize,
    rgb: &[u8],
) -> R<crate::color_scopes::Frame> {
    let pixels = width
        .checked_mul(height)
        .ok_or("Decoded video picture geometry overflows")?;
    let expected = pixels
        .checked_mul(3)
        .ok_or("Decoded video RGB byte count overflows")?;
    if rgb.len() != expected {
        return Err(format!(
            "Decoded video picture carries {} bytes, expected {} for {}x{}",
            rgb.len(),
            expected,
            width,
            height
        ));
    }
    let mut red = Vec::new();
    let mut green = Vec::new();
    let mut blue = Vec::new();
    red.try_reserve_exact(pixels)
        .map_err(|e| format!("Could not allocate decoded red plane: {e}"))?;
    green
        .try_reserve_exact(pixels)
        .map_err(|e| format!("Could not allocate decoded green plane: {e}"))?;
    blue.try_reserve_exact(pixels)
        .map_err(|e| format!("Could not allocate decoded blue plane: {e}"))?;
    for px in rgb.chunks_exact(3) {
        red.push(px[0]);
        green.push(px[1]);
        blue.push(px[2]);
    }
    crate::color_scopes::Frame::from_eight_bit(width, height, &red, &green, &blue)
}

fn select_color_scopes_video_frame(
    selection: crate::color_scopes::VideoSelection,
    total_frames: usize,
    pts_ns: &[u64],
    duration_ns: u64,
) -> R<(usize, u64)> {
    if total_frames == 0 || pts_ns.len() != total_frames || !pts_ns.is_sorted() {
        return Err("The video source contains no decodable picture frames".into());
    }
    let selected = match selection {
        crate::color_scopes::VideoSelection::Default => 0,
        crate::color_scopes::VideoSelection::Frame(index) => {
            if index >= total_frames {
                return Err(format!(
                    "frame {index} is out of range for video source with {total_frames} frames \
                     (0..={})",
                    total_frames - 1
                ));
            }
            index
        }
        crate::color_scopes::VideoSelection::TimestampNs(target_ns) => {
            let max_ns = duration_ns.max(*pts_ns.last().unwrap_or(&0));
            if target_ns > max_ns {
                return Err(format!(
                    "Requested timestamp ({} ms) exceeds video duration ({} ms)",
                    target_ns / 1_000_000,
                    max_ns / 1_000_000
                ));
            }
            let mut chosen = 0usize;
            for (idx, &pts) in pts_ns.iter().enumerate() {
                if pts <= target_ns {
                    chosen = idx;
                } else {
                    break;
                }
            }
            chosen
        }
    };
    let timestamp_ms = pts_ns[selected].saturating_add(500_000) / 1_000_000;
    Ok((selected, timestamp_ms))
}

pub(crate) fn scope_container(path: &std::path::Path) -> R<&'static str> {
    use std::io::Read;
    let mut head = [0u8; 16];
    let head_len = std::fs::File::open(path)
        .and_then(|mut f| f.read(&mut head))
        .map_err(|e| format!("The video at {} could not be read: {e}", path.display()))?;
    let probe = &head[..head_len];

    let looks_iso_bmff = probe.len() >= 8
        && matches!(
            &probe[4..8],
            b"ftyp" | b"moov" | b"mdat" | b"free" | b"skip" | b"wide" | b"pnot" | b"udta" | b"uuid"
        );
    let ext_mov = path
        .extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| e.eq_ignore_ascii_case("mov") || e.eq_ignore_ascii_case("qt"));

    if looks_iso_bmff {
        let format = if (probe.len() >= 12 && &probe[4..8] == b"ftyp" && &probe[8..12] == b"qt  ")
            || (probe.len() >= 8 && matches!(&probe[4..8], b"wide" | b"pnot"))
            || ext_mov
        {
            "mov"
        } else {
            "mp4"
        };
        return Ok(format);
    }
    let format = match crate::media_pipeline::source::detect(path) {
        Ok(crate::media_pipeline::source::SourceKind::Matroska) => "mkv",
        Ok(crate::media_pipeline::source::SourceKind::Avi) => "avi",
        Ok(crate::media_pipeline::source::SourceKind::Asf) => "asf",
        Ok(crate::media_pipeline::source::SourceKind::ProgramStream) => "mpeg_ps",
        Ok(crate::media_pipeline::source::SourceKind::TransportStream) => "mpeg_ts",
        Ok(crate::media_pipeline::source::SourceKind::Mpeg2Elementary) => "mpeg2",
        // Preserve the QuickTime fallback for unrecognised leading atoms,
        // without overriding a recognised container with its file suffix.
        Err(_) if ext_mov => "mov",
        _ => "video",
    };

    Ok(format)
}

fn scope_matroska_tags(track: &crate::legacy_footage::MatroskaVideoPackets) -> R<SignalTags> {
    let code = |v: Option<u64>| {
        v.map(u16::try_from)
            .transpose()
            .map_err(|_| "Invalid Matroska colour code")
    };
    let c = track.colour;
    let tags = (
        code(c.primaries)?,
        code(c.transfer)?,
        code(c.matrix)?,
        match c.range {
            Some(1) => Some(false),
            Some(2) => Some(true),
            _ => None,
        },
    );
    Ok(tags)
}

fn scope_legacy_clip(
    path: &std::path::Path,
    format: &str,
    file_len: u64,
) -> R<(crate::footage::Clip, [crate::color_scopes::BudgetLease; 2])> {
    use std::io::Read;
    // The remaining legacy readers return a complete RGB clip. Charge their
    // decoded timeline before asking for it, independently of compression.
    let estimate = match crate::media_pipeline::source::probe(path) {
        Ok(info) => {
            let pixels = u64::from(info.size.0).saturating_mul(u64::from(info.size.1));
            let frames = u128::from(info.ticks)
                .saturating_mul(u128::from(info.fps.0))
                .div_ceil(10_000_000 * u128::from(info.fps.1.max(1)));
            let frames = if format == "mpeg2" && frames == 0 {
                // Elementary video has no duration table. Count picture headers
                // incrementally, including prefixes that straddle a read.
                let mut input = std::fs::File::open(path).map_err(|e| e.to_string())?;
                let mut buf = [0u8; 16384];
                let mut window = u32::MAX;
                let mut count = 0u64;
                loop {
                    let n = input.read(&mut buf).map_err(|e| e.to_string())?;
                    if n == 0 {
                        break;
                    }
                    for &byte in &buf[..n] {
                        window = (window << 8) | u32::from(byte);
                        if window == 0x100 {
                            count += 1;
                        }
                    }
                }
                count
            } else {
                u64::try_from(frames).unwrap_or(u64::MAX)
            };
            pixels
                .saturating_mul(3)
                .saturating_mul(frames.max(1).saturating_add(8))
                .saturating_add(frames.saturating_mul(64))
        }
        Err(_) => file_len.saturating_mul(8),
    };
    let _decoded = crate::color_scopes::reserve_budget(estimate)?;
    let clip = crate::footage::read_picture_only(path).map_err(|e| {
        format!(
            "The source at {} could not be decoded as a supported image or video: {e}",
            path.display()
        )
    })?;
    if clip.frames.is_empty() || clip.width == 0 || clip.height == 0 {
        return Err(format!(
            "The source at {} contains no decodable video frames",
            path.display()
        ));
    }
    let backing = clip
        .frames
        .iter()
        .fold(0u64, |n, f| {
            n.saturating_add(f.capacity() as u64).saturating_add(64)
        })
        .saturating_add(
            (clip.width as u64)
                .saturating_mul(clip.height as u64)
                .saturating_mul(9),
        );
    let _extra = crate::color_scopes::reserve_budget(backing.saturating_sub(estimate))?;
    Ok((clip, [_decoded, _extra]))
}

fn decode_color_scopes_video(
    path: &std::path::Path,
    selection: crate::color_scopes::VideoSelection,
    preserve: bool,
) -> R<crate::color_scopes::VideoSourceFrame> {
    let format = scope_container(path)?;
    let file_len = std::fs::metadata(path).map_err(|e| e.to_string())?.len();
    if matches!(format, "mp4" | "mov") {
        let _index = scope_movie::index_budget(path)?;
        let tracks = crate::media_pipeline::mp4::read_tracks(path)
            .map_err(|e| format!("Cannot read {format} container at {}: {e}", path.display()))?;
        let video = tracks.iter().find(|t| t.is_video()).ok_or_else(|| {
            format!(
                "The {format} container at {} has no video track",
                path.display()
            )
        })?;
        let total_frames = video.sizes.len();
        if total_frames == 0 {
            return Err(format!(
                "The {format} video track at {} contains zero frames",
                path.display()
            ));
        }
        if video.timescale == 0
            || video.sample_durations.len() != total_frames
            || video.sample_durations.contains(&0)
        {
            return Err(format!(
                "The {format} video track at {} has an invalid sample clock",
                path.display()
            ));
        }

        let _timeline =
            crate::color_scopes::reserve_budget((total_frames as u64).saturating_mul(96))?;
        let mut display_order = Vec::with_capacity(total_frames);
        let mut decode_tick = 0i128;
        for idx in 0..total_frames {
            let offset = i128::from(video.composition_offsets.get(idx).copied().unwrap_or(0));
            display_order.push((decode_tick + offset, idx));
            decode_tick += i128::from(video.sample_durations[idx]);
        }
        display_order.sort_by_key(|&(tick, idx)| (tick, idx));
        let first_tick = display_order[0].0;
        let timescale = u128::from(video.timescale);
        let pts_ns: Vec<u64> = display_order
            .iter()
            .map(|&(tick, _)| {
                let rel = (tick - first_tick).max(0) as u128;
                (rel * 1_000_000_000 / timescale) as u64
            })
            .collect();
        let total_ticks = if video.duration_ticks > 0 {
            u128::from(video.duration_ticks)
        } else {
            decode_tick.max(0) as u128
        };
        let duration_ns = (total_ticks * 1_000_000_000 / timescale) as u64;
        let (selected_frame, timestamp_ms) =
            select_color_scopes_video_frame(selection, total_frames, &pts_ns, duration_ns)?;
        let target_decode_idx = display_order[selected_frame].1;

        let mut file = std::fs::File::open(path).map_err(|e| e.to_string())?;
        let tags = video
            .color_description
            .map(|(p, t, m, f)| (Some(p), Some(t), Some(m), f))
            .unwrap_or_default();
        let hevc = matches!(video.codec.as_str(), "hvc1" | "hev1");
        let _pictures = scope_decode_budget(video.width.into(), video.height.into(), hevc)?;
        let largest = video.sizes.iter().copied().max().unwrap_or(0);
        let _samples = crate::color_scopes::reserve_budget(u64::from(largest).saturating_mul(3))?;
        let frame = match video.codec.as_str() {
            "avc1" | "avc3" => {
                let start = video
                    .sync_samples
                    .iter()
                    .filter_map(|&s| (s as usize).checked_sub(1))
                    .filter(|&idx| idx <= target_decode_idx)
                    .max()
                    .unwrap_or(0);
                scope_avc(&video.avcc_record, tags, start, target_decode_idx, |idx| {
                    crate::media_pipeline::mp4::read_sample(&mut file, video, idx)
                })?
            }
            "hvc1" | "hev1" => scope_hevc(
                &video.avcc_record,
                tags,
                total_frames,
                selected_frame,
                |i| crate::media_pipeline::mp4::read_sample(&mut file, video, i),
            )?,
            "jpeg" | "mjpg" | "png " => {
                let sample =
                    crate::media_pipeline::mp4::read_sample(&mut file, video, target_decode_idx)?;
                crate::color_scopes::decode_still_picture(path, &sample, preserve)?.0
            }
            other => {
                return Err(format!(
                    "Unsupported video codec '{other}' in {format} container {}",
                    path.display()
                ));
            }
        };

        return Ok(crate::color_scopes::VideoSourceFrame {
            frame,
            format,
            total_frames,
            selected_frame,
            timestamp_ms,
        });
    }

    let _container = crate::color_scopes::reserve_budget(file_len.saturating_mul(3))?;
    if format == "mkv" {
        let track = crate::legacy_footage::matroska_video_packets(path)?;
        let total_frames = track.packets.len();
        let pts = track
            .display_to_decode
            .iter()
            .map(|&i| {
                u64::try_from(track.pts_ns[i]).map_err(|_| "Negative relative Matroska timestamp")
            })
            .collect::<Result<Vec<_>, _>>()?;
        let (selected_frame, timestamp_ms) = select_color_scopes_video_frame(
            selection,
            total_frames,
            &pts,
            track.duration_ns.unwrap_or_default(),
        )?;
        let tags = scope_matroska_tags(&track)?;
        let hevc = track.codec == "V_MPEGH/ISO/HEVC";
        let _pictures = scope_decode_budget(track.width as u64, track.height as u64, hevc)?;
        let frame = if hevc {
            scope_hevc(&track.config, tags, total_frames, selected_frame, |i| {
                Ok(track.packets[i].clone())
            })?
        } else {
            scope_avc(
                &track.config,
                tags,
                0,
                track.display_to_decode[selected_frame],
                |i| Ok(track.packets[i].clone()),
            )?
        };
        return Ok(crate::color_scopes::VideoSourceFrame {
            frame,
            format,
            total_frames,
            selected_frame,
            timestamp_ms,
        });
    }

    let (clip, _leases) = scope_legacy_clip(path, format, file_len)?;
    let total_frames = clip.frames.len();
    let fps_num = u128::from(clip.fps.0.max(1));
    let fps_den = u128::from(clip.fps.1.max(1));
    let pts_ns: Vec<u64> = (0..total_frames)
        .map(|idx| ((idx as u128) * 1_000_000_000 * fps_den / fps_num) as u64)
        .collect();
    let duration_ns = ((total_frames as u128) * 1_000_000_000 * fps_den / fps_num) as u64;
    let (selected_frame, timestamp_ms) =
        select_color_scopes_video_frame(selection, total_frames, &pts_ns, duration_ns)?;
    let frame =
        color_scopes_frame_from_rgb24(clip.width, clip.height, &clip.frames[selected_frame])?;
    Ok(crate::color_scopes::VideoSourceFrame {
        frame,
        format,
        total_frames,
        selected_frame,
        timestamp_ms,
    })
}

/// Persist the catalog a delivery preset operation produced.
///
/// Only the writing actions return a catalog, and only a catalog is written:
/// a `list`, a `catalog`, a `plan` or an `export` leaves the saved settings
/// exactly as they were, so a read never rewrites what the user saved.
fn persist_delivery_presets(result: &Value) -> R<()> {
    let action = result
        .get("action")
        .and_then(Value::as_str)
        .unwrap_or_default();
    if !matches!(action, "add" | "replace" | "remove" | "import") {
        return Ok(());
    }
    let catalog = result
        .get("catalog")
        .and_then(Value::as_str)
        .ok_or("the delivery preset operation returned no catalog")?;
    let mut settings = runtime_settings()?;
    settings
        .set_user(
            "delivery_presets.catalog",
            crate::settings_registry::SettingValue::Text(catalog.to_owned()),
        )
        .map_err(|e| e.to_string())?;
    save_runtime_settings(&settings)
}

/// The configuration the local media library catalog runs with: the
/// directory its state and its journal live in, and what a scan reads.
///
/// An empty `library.catalog_dir` is the product's own data directory. The
/// catalog and its journal belong there: they must survive on one filesystem
/// as the save destination does, and it is the directory the product already
/// writes to.
pub(crate) fn library_catalog_config() -> crate::library_catalog::Config {
    let settings = runtime_settings().unwrap_or_default();
    let mut extensions = crate::library::configured_extensions();
    // Include photos in the default catalog without widening custom scan lists.
    if extensions == crate::media_organizer::DEFAULT_MEDIA_EXTENSIONS {
        extensions.extend(
            crate::media_metadata::IMAGE_EXTENSIONS
                .iter()
                .map(|ext| ext.to_string()),
        );
    }
    let catalog_dir = settings
        .get_text("library.catalog_dir")
        .ok()
        .map(|path| path.trim().to_owned())
        .filter(|path| !path.is_empty())
        .map(std::path::PathBuf::from)
        .unwrap_or_else(|| crate::queue::home().join("library-catalog"));
    crate::library_catalog::Config {
        catalog_dir,
        scan: crate::library_catalog::ScanOptions {
            extensions,
            probe_content: crate::library::configured_probe_content(),
        },
        digest_content: settings.get_bool("library.digest_content").unwrap_or(true),
        auto_group_franchises: settings
            .get_bool("library.auto_group_franchises")
            .unwrap_or(true),
    }
}
/// Run one streaming_outputs action over the persisted state under `studio.lock`
/// (with lock-free network fan-out + atomic locked merge) and store secrets in
/// an owner-only local secret store (`secrets/streaming_outputs.keys`) so
/// plaintext stream keys never enter `studio.json`.
fn streaming_outputs_operation(input: &Value) -> R<Value> {
    streaming_outputs_operation_with_studio(input, None)
}

/// Run one control-surface action.
///
/// The mapping lives in the library crate; the host's settings reach it
/// here. No studio is running in this path, so a studio action is reported
/// rather than carried out.
pub(crate) fn midi_control_operation(input: &Value) -> R<Value> {
    crate::midi_control_operation::operation(input)
}

/// Run one control-surface action against the live studio.
///
/// A pad that fires a studio action reaches the same scene switch, mute and
/// recording controls a keystroke reaches.
pub(crate) fn midi_control_operation_with_studio(
    input: &Value,
    live_studio: Option<&dyn disc_library::midi_control::StudioActions>,
) -> R<Value> {
    crate::midi_control_operation::operation_with_studio(input, live_studio)
}

pub(crate) fn streaming_outputs_operation_with_studio(
    input: &Value,
    live_studio: Option<&dyn crate::streaming_backend::LiveStudioBridge>,
) -> R<Value> {
    sync_memory_budget_settings()?;
    let global_yolo = crate::memory_budget::shared_config().mode.is_yolo();
    let configured_max_frames = runtime_settings()
        .ok()
        .and_then(|reg| reg.get_int("stream.fanout_max_frames").ok())
        .and_then(|v| u32::try_from(v).ok())
        .filter(|&v| v > 0);
    let action = input
        .as_object()
        .and_then(|obj| obj.get("action"))
        .and_then(Value::as_str);

    if action == Some("fanout") {
        // 1. Snapshot selected targets + hydrated secrets + stream_health monitors
        //    under studio.lock.
        let plan = {
            let _lock = lock_studio_settings()?;
            let mut limits = active_streaming_limits();
            if let Some(max) = configured_max_frames {
                limits.max_fanout_frames = if limits.max_fanout_frames == 0 {
                    max
                } else {
                    limits.max_fanout_frames.min(max)
                };
            }
            limits.yolo |= global_yolo;
            let mut state = load_streaming_outputs_state_unlocked()?;
            let secrets = load_streaming_outputs_secrets()?;
            state.hydrate_secrets(&secrets);
            let mut health = load_stream_health_state_unlocked()?;
            apply_stream_health_settings(&mut health)?;
            crate::streaming_outputs::prepare_fanout_with_health_and_limits(
                input, &state, &health, limits,
            )?
        };
        // 2. Execute parallel network connects + parallel multicore encode/send
        //    with live transport telemetry -> ABR ladder -> live encoder bitrate
        //    adaptation without holding studio.lock. Always collect per-target
        //    failover refusal counts even when 0 frames deliver.
        let runtime = crate::streaming_backend::ProductStreamingRuntime::new_with_yolo(
            live_studio,
            plan.targets.len(),
            plan.yolo,
        );
        let execution = crate::streaming_outputs::execute_fanout_all(&plan, &runtime)?;
        // 3. Re-acquire studio.lock, reload latest studio.json, merge streaming
        //    outputs AND stream_health telemetry/ABR deltas atomically BEFORE
        //    surfacing any zero-frame delivery error so refusal counts persist
        //    on every path.
        let _lock = lock_studio_settings()?;
        let mut latest = load_streaming_outputs_state_unlocked()?;
        let secrets = load_streaming_outputs_secrets()?;
        latest.hydrate_secrets(&secrets);
        let mut latest_health = load_stream_health_state_unlocked()?;
        apply_stream_health_settings(&mut latest_health)?;
        crate::streaming_outputs::merge_fanout_health(&mut latest_health, &execution);
        let response = crate::streaming_outputs::commit_fanout(&mut latest, &execution);
        persist_streaming_outputs_state_unlocked(&latest, false)?;
        persist_stream_health_state_unlocked(&latest_health)?;
        if let Some(err) = execution.delivery_error {
            return Err(err);
        }
        return Ok(response);
    }

    // Fast local mutations hold studio.lock across the complete read-modify-write
    // cycle, eliminating TOCTOU clobbering between CLI, --serve, and GUI.
    let _lock = lock_studio_settings()?;
    let limits = active_streaming_limits();
    let mut state = load_streaming_outputs_state_unlocked()?;
    let mut secrets = load_streaming_outputs_secrets()?;
    state.hydrate_secrets(&secrets);
    let request_yolo = input
        .as_object()
        .and_then(|obj| obj.get("yolo"))
        .and_then(Value::as_bool)
        .unwrap_or(false);
    let mut limits = limits;
    limits.yolo |= request_yolo || global_yolo;
    let runtime = crate::streaming_backend::ProductStreamingRuntime::new_with_yolo(
        live_studio,
        1,
        request_yolo || global_yolo,
    );
    let output = crate::streaming_outputs::operation_with_runtime_and_limits(
        input, &state, &runtime, limits,
    )?;
    let vcam_published = action == Some("vcam")
        && input
            .get("publish")
            .and_then(Value::as_bool)
            .unwrap_or(false)
        && output
            .response
            .get("published")
            .and_then(Value::as_bool)
            .unwrap_or(false);
    if output.state != state || vcam_published {
        let next_secrets = output.state.extract_secrets();
        if next_secrets != secrets {
            save_streaming_outputs_secrets(&next_secrets)?;
            secrets = next_secrets;
            let _ = secrets;
        }
        persist_streaming_outputs_state_unlocked(&output.state, vcam_published)?;
    }
    Ok(output.response)
}

fn notification_operation(input: &Value) -> R<Value> {
    use crate::settings_registry::SettingValue;
    use disc_library::job_notifications::{self, Preferences};
    let mut fields = input
        .as_object()
        .ok_or("Expected notification fields")?
        .clone();
    let action = fields.remove("action").unwrap_or_else(|| json!("history"));
    let dir = crate::queue::home();
    let mut report = match action.as_str() {
        Some("configure") => {
            Preferences::parse(Value::Object(fields.clone()))?;
            let _lock = lock_studio_settings()?;
            let mut settings = runtime_settings()?;
            for (field, value) in fields {
                let key = format!("job_notifications.{field}");
                let kind = settings
                    .descriptor(&key)
                    .ok_or("Unknown notification setting")?
                    .kind;
                let value = SettingValue::from_json(&value, kind).map_err(|e| e.to_string())?;
                settings.set_user(&key, value).map_err(|e| e.to_string())?;
            }
            let effective = Preferences::resolve(&settings)?;
            save_studio_settings_unlocked(&settings, &dir)?;
            json!({"settings":effective})
        }
        Some("history") => {
            let count = |key: &str| -> R<usize> {
                fields.get(key).map_or(Ok(0), |v| {
                    v.as_u64()
                        .and_then(|n| n.try_into().ok())
                        .ok_or_else(|| format!("Expected an unsigned count for {key}"))
                })
            };
            if fields
                .keys()
                .any(|k| !matches!(k.as_str(), "offset" | "limit"))
            {
                return Err("History accepts only offset and limit".into());
            }
            let mut history = job_notifications::history(&dir, count("offset")?, count("limit")?)?;
            // Already published results remain available even if the settings
            // document becomes unreadable between jobs.
            match Preferences::load(&dir) {
                Ok(settings) => history["settings"] = json!(settings),
                Err(_) => history["settings_unavailable"] = json!(true),
            }
            history
        }
        Some("clear")
            if fields.len() == 1 && fields.get("confirm_clear") == Some(&Value::Bool(true)) =>
        {
            json!({"cleared":job_notifications::clear(&dir)?})
        }
        Some("clear") => {
            return Err("Clearing notification history requires confirm_clear=true".into())
        }
        _ => return Err("Choose history, configure or clear".into()),
    };
    report["operation"] = json!("job_notifications");
    report["action"] = action;
    Ok(report)
}

/// The `save_locations` operation: report the configured audio and video
/// save locations, change them at runtime, or preview the destination a
/// completed conversion output would receive. Nothing here touches media.
fn save_locations_operation(input: &Value) -> R<Value> {
    use crate::save_locations::{SaveLocations, OPERATION};
    use crate::settings_registry::SettingValue;
    let mut fields = input
        .as_object()
        .ok_or("Expected save location fields")?
        .clone();
    let action = fields
        .remove("action")
        .unwrap_or_else(|| json!("status"));
    let action = action
        .as_str()
        .ok_or("The save locations action must be text")?;
    // Each action's field list is closed, so a misspelled field is refused
    // here instead of silently changing a different part of the request.
    let allowed = crate::save_locations::allowed_fields_for_action(action)?;
    for key in fields.keys() {
        if !allowed.contains(&key.as_str()) {
            return Err(format!(
                "Unknown save_locations field {key:?} for action {action:?}"
            ));
        }
    }
    let mut report = match action {
        "configure" => {
            let audio = match fields.remove("audio_dir") {
                Some(value) => Some(crate::save_locations::validate_directory(
                    "audio_dir",
                    &value,
                )?),
                None => None,
            };
            let video = match fields.remove("video_dir") {
                Some(value) => Some(crate::save_locations::validate_directory(
                    "video_dir",
                    &value,
                )?),
                None => None,
            };
            let dir = crate::queue::home();
            let _lock = lock_studio_settings()?;
            let mut settings = runtime_settings()?;
            for (key, value) in [
                (crate::save_locations::AUDIO_DIR_KEY, audio),
                (crate::save_locations::VIDEO_DIR_KEY, video),
            ] {
                let Some(value) = value else {
                    // A configure patch only changes the locations it names.
                    continue;
                };
                let kind = settings
                    .descriptor(key)
                    .ok_or("Unknown save location setting")?
                    .kind;
                let value =
                    SettingValue::from_json(&Value::String(value), kind).map_err(|e| e.to_string())?;
                settings.set_user(key, value).map_err(|e| e.to_string())?;
            }
            save_studio_settings_unlocked(&settings, &dir)?;
            crate::save_locations::status(&SaveLocations::from_settings(&settings)?)
        }
        "preview" => crate::save_locations::preview(&Value::Object(fields))?,
        "status" => {
            let config = SaveLocations::load()?;
            crate::save_locations::status(&config)
        }
        _ => unreachable!("the action was validated above"),
    };
    report["operation"] = json!(OPERATION);
    report["action"] = json!(action);
    Ok(report)
}

pub(crate) fn lock_studio_settings() -> R<File> {
    let dir = crate::queue::home();
    std::fs::create_dir_all(&dir).map_err(|e| e.to_string())?;
    let lock_path = dir.join("studio.lock");
    let studio_path = dir.join("studio.json");
    for guarded in [&lock_path, &studio_path] {
        if std::fs::symlink_metadata(guarded).is_ok_and(|meta| meta.file_type().is_symlink()) {
            return Err(format!("{} must not be a symbolic link", guarded.display()));
        }
    }
    let lock = File::options()
        .create(true)
        .read(true)
        .write(true)
        .open(lock_path)
        .map_err(|e| e.to_string())?;
    lock.lock().map_err(|e| e.to_string())?;
    Ok(lock)
}

/// Load the streaming_outputs state from `studio.json` (caller holds `studio.lock`).
fn load_streaming_outputs_state_unlocked() -> R<crate::streaming_outputs::OperationState> {
    use crate::settings_registry::Origin;
    let studio_path = crate::queue::home().join("studio.json");
    if std::fs::symlink_metadata(&studio_path).is_ok_and(|meta| meta.file_type().is_symlink()) {
        return Err("studio.json must not be a symbolic link".into());
    }
    let settings = runtime_settings()?;
    let (value, origin) = settings
        .get_with_origin("streaming_outputs")
        .map_err(|e| e.to_string())?;
    let raw = value
        .as_text()
        .ok_or_else(|| "studio.json: streaming_outputs: expected text".to_owned())?;
    if origin == Origin::BuiltInDefault {
        return Ok(crate::streaming_outputs::OperationState::default());
    }
    crate::streaming_outputs::OperationState::from_text_with_limits(
        raw,
        crate::streaming_outputs::StreamingLimits::uncapped(),
    )
    .map_err(|e| format!("studio.json: streaming_outputs: {e}"))
}

/// Persist the secret-free streaming_outputs state into `studio.json`
/// (caller holds `studio.lock`).
fn persist_streaming_outputs_state_unlocked(
    state: &crate::streaming_outputs::OperationState,
    enable_vcam_setting: bool,
) -> R<()> {
    let text = state.to_text();
    // Verify the serialized document parses back cleanly and carries zero raw stream keys.
    crate::streaming_outputs::OperationState::from_text_with_limits(
        &text,
        crate::streaming_outputs::StreamingLimits::uncapped(),
    )?;
    let dir = crate::queue::home();
    let mut settings = runtime_settings()?;
    settings
        .set_user(
            "streaming_outputs",
            crate::settings_registry::SettingValue::Text(text),
        )
        .map_err(|e| e.to_string())?;
    if enable_vcam_setting {
        let _ = settings.set_user(
            "output.virtual_camera_enabled",
            crate::settings_registry::SettingValue::Bool(true),
        );
    }
    save_studio_settings_unlocked(&settings, &dir)
}

fn streaming_outputs_secrets_dir() -> PathBuf {
    crate::queue::home().join("secrets")
}

/// Run one stream health operation against the persisted health record.
///
/// The record is read, mutated and written back under `studio.lock`, so the
/// CLI, the `--serve` RPC surface and the operations panel cannot clobber
/// each other. Every level the ladder moves against and the ring depth come
/// from the settings registry unless the request carries its own, so an
/// operator can change any of them from the CLI, the RPC surface, the
/// settings file or the panel without rebuilding.
fn stream_health_operation(input: &Value) -> R<Value> {
    let _lock = lock_studio_settings()?;
    let mut state = load_stream_health_state_unlocked()?;
    apply_stream_health_settings(&mut state)?;
    let action = input
        .as_object()
        .and_then(|o| o.get("action"))
        .and_then(Value::as_str);
    let output =
        crate::stream_health::operation_with_state(input, &mut state).map_err(|e| e.to_string())?;
    // Read-only queries (status, evaluate, window, protocol) never mutate
    // persisted state.
    if !matches!(action, Some("status" | "evaluate" | "window" | "protocol")) {
        persist_stream_health_state_unlocked(&output.state)?;
    }
    Ok(output.response)
}

/// Run one capture performance operation.
///
/// The enabled switch, the record-summary switch and every warning level
/// live in the shared settings registry, so the command line, the served
/// RPC surface, the settings panel and the native interface all change the
/// same numbers under one `studio.lock`. A capture running in this process
/// is watched through the live monitor; a capture in another process is
/// observed through the persisted live record. A warning never stops or
/// discards a recording; it is reported.
fn capture_performance_operation(input: &Value) -> R<Value> {
    use crate::capture_performance::{
        live, persist_state, reported_view, CapturePerformanceMonitor, PerformanceThresholds,
        KEY_ENABLED,
    };
    use crate::settings_registry::SettingValue;

    let object = input
        .as_object()
        .ok_or("The capture_performance request must be a JSON object")?;
    let action = object
        .get("action")
        .and_then(Value::as_str)
        .ok_or("The capture_performance operation must name an action")?;
    match action {
        "status" | "summary" => reported_view(action).ok_or_else(|| {
            format!(
                "the capture_performance operation has no recorded {action} yet: run a capture, or turn on capture_performance.record_summary to record one alongside the media"
            )
        }),
        "thresholds" => {
            let _lock = lock_studio_settings()?;
            let mut settings = runtime_settings()?;
            let mut thresholds = PerformanceThresholds::from_registry(&settings);
            // The threshold levels travel either as the nested thresholds
            // object or as the flat fields the settings panel binds; the
            // flat spellings win when a request carries both.
            let patch = crate::capture_performance::threshold_patch(object);
            if !patch.is_empty() {
                crate::capture_performance::apply_threshold_patch(&mut thresholds, &patch)?;
            }
            thresholds.validate()?;
            thresholds.set_registry(&mut settings)?;
            save_runtime_settings_holding_lock(&settings)?;
            if let Some(monitor) = live() {
                if let Ok(mut guard) = monitor.lock() {
                    guard.set_thresholds(thresholds);
                    let payload = guard.persist_payload();
                    let _ = persist_state(&payload);
                }
            }
            let mut view = crate::capture_performance::idle_thresholds_view();
            view["action"] = json!("thresholds");
            view["thresholds"] = thresholds.to_json();
            view["active"] = json!(live().is_some());
            Ok(view)
        }
        "enable" | "disable" => {
            let enabled = action == "enable";
            let _lock = lock_studio_settings()?;
            let mut settings = runtime_settings()?;
            settings
                .set_user(KEY_ENABLED, SettingValue::Bool(enabled))
                .map_err(|e| e.to_string())?;
            save_runtime_settings_holding_lock(&settings)?;
            if let Some(monitor) = live() {
                if let Ok(mut guard) = monitor.lock() {
                    guard.set_enabled(enabled);
                    let payload = guard.persist_payload();
                    let _ = persist_state(&payload);
                }
            }
            Ok(json!({
                "ok": true,
                "operation": "capture_performance",
                "action": action,
                "enabled": enabled,
                "live": live().is_some(),
            }))
        }
        "reset" => {
            let _lock = lock_studio_settings()?;
            let payload = if let Some(monitor) = live() {
                let mut guard = monitor.lock().map_err(|e| e.to_string())?;
                guard.reset();
                guard.persist_payload()
            } else {
                // No capture in this process: clear the persisted record so
                // the next status and summary read starts clean.
                let settings = runtime_settings()?;
                let monitor = CapturePerformanceMonitor::from_registry(&settings);
                let mut payload = monitor.persist_payload();
                payload["active"] = json!(false);
                payload
            };
            persist_state(&payload)?;
            Ok(json!({
                "ok": true,
                "operation": "capture_performance",
                "action": "reset",
                "reset": true,
            }))
        }
        other => Err(format!(
            "The capture_performance operation has no {other} action: {}",
            crate::capture_performance::ACTIONS.join(", ")
        )),
    }
}

/// Persist the runtime registry while `studio.lock` is already held: the
/// public `save_runtime_settings` opens and flocks the same lock file a
/// second time, and a second flock on a different open file description
/// blocks forever behind the first one.
fn save_runtime_settings_holding_lock(
    settings: &crate::settings_registry::SettingsRegistry,
) -> R<()> {
    if let Some(first) = settings.audit().first() {
        return Err(format!(
            "studio.json validation failed for {}: {}",
            first.key, first.reason
        ));
    }
    save_settings_store(settings, &crate::queue::home())
}

/// Load runtime-configured JPEG 2000 operational settings from `studio.json`
/// and execute a `jpeg2000` operation (CLI, RPC/MCP, or Operations UI).
fn jpeg2000_operation(input: &Value) -> R<Value> {
    sync_memory_budget_settings()?;
    let settings = runtime_settings()?;
    let mut cfg = crate::jpeg2000::Jpeg2000Config::default();
    if let Ok(mode) = settings.get_text("jpeg2000.mode") {
        cfg.encode.lossless = mode != "lossy";
    }
    if let Ok(container) = settings.get_text("jpeg2000.container") {
        if !container.is_empty() {
            cfg.container = container;
        }
    }
    if let Ok(po) = settings.get_text("jpeg2000.progression_order") {
        if let Ok(order) = crate::jpeg2000::ProgressionOrder::from_str_name(&po) {
            cfg.encode.progression_order = order;
        }
    }
    if let Ok(ct) = settings.get_text("jpeg2000.color_transform") {
        if let Ok(mode) = crate::jpeg2000::ColorTransformMode::from_str_name(&ct) {
            cfg.encode.color_transform = mode;
        }
    }
    if let Ok(fmt) = settings.get_text("jpeg2000.output_format") {
        if !fmt.is_empty() {
            cfg.output_format = fmt;
        }
    }
    if let Ok(v) = settings.get_int("jpeg2000.decomposition_levels") {
        cfg.encode.decomposition_levels = v.clamp(0, 32) as u8;
    }
    if let Ok(v) = settings.get_int("jpeg2000.codeblock_width") {
        if v >= 4 {
            cfg.encode.codeblock_width = v as usize;
        }
    }
    if let Ok(v) = settings.get_int("jpeg2000.codeblock_height") {
        if v >= 4 {
            cfg.encode.codeblock_height = v as usize;
        }
    }
    if let Ok(v) = settings.get_int("jpeg2000.tile_width") {
        cfg.encode.tile_width = v.max(0) as usize;
    }
    if let Ok(v) = settings.get_int("jpeg2000.tile_height") {
        cfg.encode.tile_height = v.max(0) as usize;
    }
    if let Ok(v) = settings.get_int("jpeg2000.quality_layers") {
        cfg.encode.quality_layers = v.max(1) as usize;
    }
    if let Ok(v) = settings.get_int("jpeg2000.guard_bits") {
        cfg.encode.guard_bits = v.clamp(0, 7) as u8;
    }
    if let Ok(v) = settings.get_int("jpeg2000.workers") {
        cfg.encode.workers = v.max(0) as usize;
    }
    if let Ok(v) = settings.get_int("jpeg2000.fps_num") {
        if v > 0 {
            cfg.fps_num = v as u32;
        }
    }
    if let Ok(v) = settings.get_int("jpeg2000.fps_den") {
        if v > 0 {
            cfg.fps_den = v as u32;
        }
    }
    if let Ok(v) = settings.get_int("jpeg2000.bit_depth") {
        cfg.bit_depth = v.clamp(0, 38) as u8;
    }
    if let Ok(v) = settings.get_float("jpeg2000.quantization_step") {
        if v.is_finite() && v > 0.0 {
            cfg.encode.quantization_step = v;
        }
    }
    if let Ok(v) = settings.get_float("jpeg2000.compression_ratio") {
        if v.is_finite() && v >= 0.0 {
            cfg.encode.compression_ratio = v;
        }
    }
    if let Ok(v) = settings.get_bool("jpeg2000.signed_components") {
        cfg.signed_components = v;
    }
    if let Ok(v) = settings.get_bool("jpeg2000.yolo") {
        cfg.encode.yolo = v;
    }
    // Honor global R16 resource mode (Standard / Performance / YOLO) and memory
    // ceiling from CLI overrides, environment variables, and persisted studio
    // settings (CPU-only policy resolution — never probes GPUs).
    let shared_budget = crate::memory_budget::shared_config();
    let parsed_budget = read_memory_budget_settings()?;
    let effective_mode = parsed_budget.mode.unwrap_or(shared_budget.mode);
    cfg.encode.resource_mode = Some(effective_mode);
    if effective_mode.is_yolo() {
        cfg.encode.yolo = true;
    }
    let effective_ceiling = parsed_budget
        .ceiling
        .and_then(|c| c.bytes())
        .or_else(|| shared_budget.ceiling.bytes());
    if let Some(bytes) = effective_ceiling {
        if bytes > 0 {
            cfg.encode.memory_ceiling_bytes = Some(bytes);
        }
    }
    crate::jpeg2000::operation(input, &cfg)
}

/// Read the persisted health record (caller holds `studio.lock`).
fn load_stream_health_state_unlocked() -> R<crate::stream_health::StreamHealthState> {
    use crate::settings_registry::Origin;
    let studio_path = crate::queue::home().join("studio.json");
    if std::fs::symlink_metadata(&studio_path).is_ok_and(|meta| meta.file_type().is_symlink()) {
        return Err("studio.json must not be a symbolic link".into());
    }
    let settings = runtime_settings()?;
    let (value, origin) = settings
        .get_with_origin("stream_health")
        .map_err(|e| e.to_string())?;
    let raw = value
        .as_text()
        .ok_or_else(|| "studio.json: stream_health: expected text".to_owned())?;
    if origin == Origin::BuiltInDefault {
        return Ok(crate::stream_health::StreamHealthState::default());
    }
    crate::stream_health::StreamHealthState::from_text(raw)
        .map_err(|e| format!("studio.json: stream_health: {e}"))
}

/// Persist the secret-free health record into `studio.json`
/// (caller holds `studio.lock`).
fn persist_stream_health_state_unlocked(state: &crate::stream_health::StreamHealthState) -> R<()> {
    let text = state.to_text();
    // Verify the serialized document parses back cleanly before it lands.
    crate::stream_health::StreamHealthState::from_text(&text)?;
    let dir = crate::queue::home();
    let mut settings = runtime_settings()?;
    settings
        .set_user(
            "stream_health",
            crate::settings_registry::SettingValue::Text(text),
        )
        .map_err(|e| e.to_string())?;
    save_studio_settings_unlocked(&settings, &dir)
}

/// Carry the settings-registry levels into the health record before an
/// operation runs, so a level an operator changed in the settings file, the
/// RPC surface or the panel reaches the ladder that uses it.
fn apply_stream_health_settings(state: &mut crate::stream_health::StreamHealthState) -> R<()> {
    let settings = runtime_settings()?;
    // A level the operator set is a number the settings store holds as an
    // Int, a Float or a Text depending on the field it was entered in, so
    // the reader takes whichever form it arrives in and refuses one it
    // cannot read rather than silently falling back to a default.
    let read = |key: &str| -> R<Option<f64>> {
        let (value, _) = settings.get_with_origin(key).map_err(|e| e.to_string())?;
        let number = match value.to_json() {
            Value::Number(number) => number.as_f64(),
            Value::String(text) => {
                let trimmed = text.trim();
                if trimmed.is_empty() {
                    return Ok(None);
                }
                Some(
                    trimmed
                        .parse::<f64>()
                        .map_err(|_| format!("{key} must be a number"))?,
                )
            }
            Value::Null => return Ok(None),
            other => return Err(format!("{key} must be a number, got {other}")),
        };
        Ok(number)
    };
    if let Some(capacity) = read("stream_health.ring_capacity")? {
        if capacity.is_finite() && capacity >= 0.0 {
            state.ring_capacity = capacity as usize;
        }
    }
    if let Some(capacity) = read("stream_health.decision_capacity")? {
        if capacity.is_finite() && capacity >= 0.0 {
            state.decision_capacity = capacity as usize;
        }
    }
    if let Some(step) = read("stream_health.rungs_per_step")? {
        if !step.is_finite() || step < 1.0 {
            return Err("stream_health.rungs_per_step must be at least 1".into());
        }
        state.rungs_per_step = step as u32;
    }
    let (rungs_value, _) = settings
        .get_with_origin("stream_health.ladder_rungs")
        .map_err(|e| e.to_string())?;
    if let Some(text) = rungs_value.as_text() {
        let trimmed = text.trim();
        if !trimmed.is_empty() {
            let parsed: R<Vec<u32>> = trimmed
                .split([',', ';', ' '])
                .filter(|part| !part.trim().is_empty())
                .map(|part| {
                    part.trim().parse::<u32>().map_err(|_| {
                        format!("stream_health.ladder_rungs carries invalid rung '{part}'")
                    })
                })
                .collect();
            let rungs = parsed?;
            let ladder = crate::streaming_outputs::BitrateLadder::new(rungs)?;
            state.default_rungs = ladder.rungs().to_vec();
        }
    }
    let thresholds = crate::stream_health::AbrThresholds::new(
        read("stream_health.rtt_step_down_ms")?
            .unwrap_or(crate::stream_health::DEFAULT_RTT_STEP_DOWN_MS),
        read("stream_health.rtt_step_up_ms")?
            .unwrap_or(crate::stream_health::DEFAULT_RTT_STEP_UP_MS),
        read("stream_health.jitter_step_down_ms")?
            .unwrap_or(crate::stream_health::DEFAULT_JITTER_STEP_DOWN_MS),
        read("stream_health.jitter_step_up_ms")?
            .unwrap_or(crate::stream_health::DEFAULT_JITTER_STEP_UP_MS),
        read("stream_health.packet_loss_step_down_percent")?
            .unwrap_or(crate::stream_health::DEFAULT_PACKET_LOSS_STEP_DOWN_PERCENT),
        read("stream_health.packet_loss_step_up_percent")?
            .unwrap_or(crate::stream_health::DEFAULT_PACKET_LOSS_STEP_UP_PERCENT),
        read("stream_health.dropped_frames_step_down")?
            .map(|value| value as u64)
            .unwrap_or(crate::stream_health::DEFAULT_DROPPED_FRAMES_STEP_DOWN),
        read("stream_health.dropped_frames_step_up")?
            .map(|value| value as u64)
            .unwrap_or(crate::stream_health::DEFAULT_DROPPED_FRAMES_STEP_UP),
        read("stream_health.send_buffer_step_down_percent")?
            .unwrap_or(crate::stream_health::DEFAULT_SEND_BUFFER_STEP_DOWN_PERCENT),
        read("stream_health.send_buffer_step_up_percent")?
            .unwrap_or(crate::stream_health::DEFAULT_SEND_BUFFER_STEP_UP_PERCENT),
        read("stream_health.stable_samples_before_step_up")?
            .map(|value| value as u32)
            .unwrap_or(crate::stream_health::DEFAULT_STABLE_SAMPLES_BEFORE_STEP_UP),
    )?;
    state.thresholds = thresholds;

    // The destinations an operator listed in the settings file are watched
    // before any action runs, so the settings registry decides what the
    // program reports on and not only the CLI.
    let (watch_value, _) = settings
        .get_with_origin("stream_health.watch")
        .map_err(|e| e.to_string())?;
    if let Some(text) = watch_value.as_text() {
        for entry in text.split([';', ',']) {
            let entry = entry.trim();
            if entry.is_empty() {
                continue;
            }
            let (name, protocol) = entry.split_once('=').ok_or_else(|| {
                format!("stream_health.watch entry '{entry}' must read name=protocol")
            })?;
            let name = name.trim();
            let protocol = crate::streaming_outputs::StreamProtocol::parse(protocol.trim())
                .ok_or_else(|| {
                    format!(
                        "stream_health.watch names the unknown protocol '{}'",
                        protocol.trim()
                    )
                })?;
            if name.is_empty() {
                return Err("stream_health.watch carries an empty destination name".into());
            }
            state.watch(name, protocol, "", None, None)?;
        }
    }
    Ok(())
}

fn streaming_outputs_secrets_path() -> PathBuf {
    streaming_outputs_secrets_dir().join("streaming_outputs.keys")
}

pub(crate) fn load_streaming_outputs_secrets_snapshot(
) -> R<std::collections::BTreeMap<String, String>> {
    load_streaming_outputs_secrets()
}

fn load_streaming_outputs_secrets() -> R<std::collections::BTreeMap<String, String>> {
    let dir = streaming_outputs_secrets_dir();
    let path = streaming_outputs_secrets_path();
    for guarded in [&dir, &path] {
        if std::fs::symlink_metadata(guarded).is_ok_and(|meta| meta.file_type().is_symlink()) {
            return Err(format!("{} must not be a symbolic link", guarded.display()));
        }
    }
    let raw_bytes = match std::fs::read(&path) {
        Ok(bytes) => bytes,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
            return Ok(std::collections::BTreeMap::new());
        }
        Err(e) => return Err(format!("read streaming_outputs secret store: {e}")),
    };
    if raw_bytes.is_empty() {
        return Ok(std::collections::BTreeMap::new());
    }
    #[cfg(windows)]
    let plain_bytes = disc_os_ffi::platform_win::dpapi_unprotect(&raw_bytes)?;
    #[cfg(not(windows))]
    let plain_bytes = raw_bytes;
    let map: std::collections::BTreeMap<String, String> = serde_json::from_slice(&plain_bytes)
        .map_err(|e| format!("parse streaming_outputs secret store: {e}"))?;
    Ok(map)
}

fn save_streaming_outputs_secrets(secrets: &std::collections::BTreeMap<String, String>) -> R<()> {
    use std::io::Write;
    let dir = streaming_outputs_secrets_dir();
    let path = streaming_outputs_secrets_path();
    if std::fs::symlink_metadata(&dir).is_ok_and(|meta| meta.file_type().is_symlink()) {
        return Err(format!("{} must not be a symbolic link", dir.display()));
    }
    std::fs::create_dir_all(&dir).map_err(|e| format!("create secrets directory: {e}"))?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let _ = std::fs::set_permissions(&dir, std::fs::Permissions::from_mode(0o700));
    }
    if std::fs::symlink_metadata(&path).is_ok_and(|meta| meta.file_type().is_symlink()) {
        return Err(format!("{} must not be a symbolic link", path.display()));
    }
    let plain = serde_json::to_vec(secrets)
        .map_err(|e| format!("serialize streaming_outputs secret store: {e}"))?;
    #[cfg(windows)]
    let payload = disc_os_ffi::platform_win::dpapi_protect(&plain)?;
    #[cfg(not(windows))]
    let payload = plain;

    let tmp_path = dir.join(format!("streaming_outputs.keys.tmp.{}", std::process::id()));
    if std::fs::symlink_metadata(&tmp_path).is_ok_and(|meta| meta.file_type().is_symlink()) {
        return Err(format!(
            "{} must not be a symbolic link",
            tmp_path.display()
        ));
    }
    let mut opts = File::options();
    opts.create(true).write(true).truncate(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        opts.mode(0o600);
    }
    let mut file = opts
        .open(&tmp_path)
        .map_err(|e| format!("open secret temp file: {e}"))?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let _ = std::fs::set_permissions(&tmp_path, std::fs::Permissions::from_mode(0o600));
    }
    file.write_all(&payload)
        .and_then(|_| file.sync_all())
        .map_err(|e| format!("write streaming_outputs secret store: {e}"))?;
    drop(file);
    std::fs::rename(&tmp_path, &path)
        .map_err(|e| format!("commit streaming_outputs secret store: {e}"))?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let _ = std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o600));
    }
    Ok(())
}

fn prune_streaming_outputs_secrets(state: &crate::streaming_outputs::OperationState) -> R<()> {
    let mut secrets = load_streaming_outputs_secrets()?;
    if secrets.is_empty() {
        return Ok(());
    }
    let before = secrets.len();
    secrets.retain(|id, _| state.targets.iter().any(|t| &t.id == id));
    if secrets.len() != before {
        save_streaming_outputs_secrets(&secrets)?;
    }
    Ok(())
}

/// Prune orphaned destination stream keys under `studio.lock` after a
/// `streaming_outputs` settings write from MCP `settings_set` or GUI settings.
pub(crate) fn prune_streaming_outputs_secrets_for_text(raw: &str) -> R<()> {
    let _lock = lock_studio_settings()?;
    let parsed = crate::streaming_outputs::OperationState::from_text_with_limits(
        raw,
        crate::streaming_outputs::StreamingLimits::uncapped(),
    )?;
    prune_streaming_outputs_secrets(&parsed)
}

/// Persist scene-collections preferences into studio.json under the settings lock.
fn persist_scene_collection_settings(
    updates: &[(&str, crate::settings_registry::SettingValue)],
) -> R<()> {
    let dir = crate::queue::home();
    std::fs::create_dir_all(&dir).map_err(|e| e.to_string())?;
    let lock = File::options()
        .create(true)
        .read(true)
        .write(true)
        .open(dir.join("studio.lock"))
        .map_err(|e| e.to_string())?;
    lock.lock().map_err(|e| e.to_string())?;
    let mut settings = runtime_settings()?;
    for (key, value) in updates {
        settings
            .set_user(key, value.clone())
            .map_err(|e| e.to_string())?;
    }
    save_settings_store(&settings, &dir)
}

fn scene_collection_setting(key: &str) -> Option<String> {
    runtime_settings()
        .ok()
        .and_then(|settings| settings.get_text(key).ok())
        .map(|text| text.trim().to_owned())
        .filter(|text| !text.is_empty())
}

/// Resolved scene collections directory honoring `scene_collections.directory`.
/// The settings snapshot is passed in so a caller that already holds the
/// shared registry reads the same folder the rest of the product reads.
pub(crate) fn configured_scene_collections_dir(
    settings: &crate::settings_registry::SettingsRegistry,
) -> PathBuf {
    settings
        .get_text("scene_collections.directory")
        .ok()
        .map(|text| text.trim().to_owned())
        .filter(|text| !text.is_empty())
        .map(PathBuf::from)
        .unwrap_or_else(|| crate::queue::home().join(crate::scene_collections::COLLECTIONS_FOLDER))
}

fn map_profile_audio_channels(channels: u32) -> Option<&'static str> {
    match channels {
        1 => Some("mono"),
        2 => Some("stereo"),
        3 => Some("surround_2_1"),
        4 => Some("surround_4_0"),
        6 => Some("surround_5_1"),
        8 => Some("surround_7_1"),
        _ => None,
    }
}

fn map_profile_video_encoder(codec: &str) -> Option<&'static str> {
    let low = codec.trim().to_ascii_lowercase();
    if low.is_empty() {
        return None;
    }
    if low == "auto" {
        return Some("auto");
    }
    if low.contains("av1") {
        return Some("av1");
    }
    if low.contains("hevc") || low.contains("265") {
        return Some("hevc");
    }
    if low.contains("264")
        || low.contains("avc")
        || low.contains("nvenc")
        || low.contains("qsv")
        || low.contains("amf")
        || low.contains("vt")
    {
        return Some("h264");
    }
    None
}

fn map_profile_rate_control(mode: &str) -> Option<&'static str> {
    match mode.trim().to_ascii_lowercase().as_str() {
        "cbr" => Some("cbr"),
        "vbr" | "qvbr" => Some("vbr"),
        "cqp" => Some("cqp"),
        "crf" => Some("crf"),
        "lossless" => Some("lossless"),
        "abr" => Some("abr"),
        _ => None,
    }
}

fn map_profile_encoder_preset(preset: &str) -> Option<&'static str> {
    match preset.trim().to_ascii_lowercase().as_str() {
        "ultrafast" | "superfast" | "p1" => Some("ultrafast"),
        "veryfast" | "faster" | "fast" | "p2" | "p3" => Some("fast"),
        "medium" | "balanced" | "p4" | "default" => Some("balanced"),
        "slow" | "slower" | "quality" | "p5" | "p6" => Some("quality"),
        "veryslow" | "placebo" | "max_quality" | "p7" => Some("max_quality"),
        "low_latency" | "ll" | "llhq" | "llhp" => Some("low_latency"),
        _ => None,
    }
}

fn map_profile_bitstream_profile(profile: &str) -> Option<&'static str> {
    match profile.trim().to_ascii_lowercase().as_str() {
        "baseline" => Some("baseline"),
        "main" => Some("main"),
        "high" => Some("high"),
        "main10" | "high10" => Some("main10"),
        "high422" => Some("high422"),
        "high444" => Some("high444"),
        _ => None,
    }
}

fn map_profile_container(container: &str) -> Option<&'static str> {
    match container.trim().to_ascii_lowercase().as_str() {
        "hybrid_mp4" | "hybrid-mp4" => Some("hybrid_mp4"),
        "mp4" => Some("mp4"),
        "mkv" | "matroska" => Some("mkv"),
        "mov" => Some("mov"),
        "ts" | "mpegts" => Some("ts"),
        "flv" => Some("flv"),
        "fmp4" | "fragmented_mp4" => Some("fmp4"),
        _ => None,
    }
}

/// Propagate a profile's video, audio, encoder, and output settings into
/// persisted `studio.json` settings atomically. Returns the map of applied
/// setting keys and their persisted JSON values.
fn profile_settings(
    profile: &crate::scene_collections::Profile,
) -> Vec<(&'static str, crate::settings_registry::SettingValue)> {
    use crate::settings_registry::SettingValue;
    let mut updates: Vec<(&'static str, SettingValue)> = vec![(
        "scene_collections.active_profile",
        SettingValue::Text(profile.name.clone()),
    )];
    if profile.video.width >= 2 && profile.video.width % 2 == 0 {
        updates.push((
            "video.canvas_width",
            SettingValue::Int(i128::from(profile.video.width)),
        ));
    }
    if profile.video.height >= 2 && profile.video.height % 2 == 0 {
        updates.push((
            "video.canvas_height",
            SettingValue::Int(i128::from(profile.video.height)),
        ));
    }
    let out_w = if profile.video.output_width > 0 {
        profile.video.output_width
    } else {
        profile.video.width
    };
    let out_h = if profile.video.output_height > 0 {
        profile.video.output_height
    } else {
        profile.video.height
    };
    if out_w >= 2 && out_w % 2 == 0 {
        updates.push(("video.output_width", SettingValue::Int(i128::from(out_w))));
    }
    if out_h >= 2 && out_h % 2 == 0 {
        updates.push(("video.output_height", SettingValue::Int(i128::from(out_h))));
    }
    if profile.video.frame_rate_numerator > 0 {
        updates.push((
            "video.fps_num",
            SettingValue::Int(i128::from(profile.video.frame_rate_numerator)),
        ));
        updates.push((
            "video.fps_den",
            SettingValue::Int(i128::from(profile.video.frame_rate_denominator.max(1))),
        ));
    }
    if profile.audio.sample_rate_hz > 0 {
        updates.push((
            "audio.sample_rate_hz",
            SettingValue::Int(i128::from(profile.audio.sample_rate_hz)),
        ));
    }
    if let Some(layout) = map_profile_audio_channels(profile.audio.channels) {
        updates.push(("audio.channels", SettingValue::Text(layout.to_owned())));
    }
    if !profile.audio.tracks.is_empty() {
        let mut tracks = profile.audio.tracks.clone();
        tracks.sort_unstable();
        tracks.dedup();
        let track_csv = tracks
            .into_iter()
            .filter(|t| *t > 0)
            .map(|t| t.to_string())
            .collect::<Vec<_>>()
            .join(",");
        if !track_csv.is_empty() {
            updates.push(("output.record_audio_tracks", SettingValue::Text(track_csv)));
        }
    }
    if let Some(enc) = map_profile_video_encoder(&profile.encoder.codec) {
        updates.push(("output.video_encoder", SettingValue::Text(enc.to_owned())));
    }
    if let Some(rc) = map_profile_rate_control(&profile.encoder.rate_control) {
        updates.push(("output.rate_control", SettingValue::Text(rc.to_owned())));
    }
    if profile.encoder.video_bitrate_kbps > 0 {
        if let Ok(kbps) = i64::try_from(profile.encoder.video_bitrate_kbps) {
            updates.push((
                "output.video_bitrate_kbps",
                SettingValue::Int(i128::from(kbps)),
            ));
        }
    }
    if let Some(preset) = map_profile_encoder_preset(&profile.encoder.preset) {
        updates.push((
            "output.encoder_preset",
            SettingValue::Text(preset.to_owned()),
        ));
    }
    if let Some(bp) = map_profile_bitstream_profile(&profile.encoder.profile) {
        updates.push(("output.profile", SettingValue::Text(bp.to_owned())));
    }
    if let Some(container) = map_profile_container(&profile.output.container) {
        updates.push(("output.container", SettingValue::Text(container.to_owned())));
    }
    if !profile.output.file_name.trim().is_empty() {
        updates.push((
            "output.filename_template",
            SettingValue::Text(profile.output.file_name.trim().to_owned()),
        ));
    }
    if !profile.output.directory.trim().is_empty() {
        updates.push((
            "output.directory",
            SettingValue::Text(profile.output.directory.trim().to_owned()),
        ));
    }
    updates
}

#[allow(clippy::too_many_arguments)]
fn push_collection_item_layers(
    collection: &crate::scene_collections::Collection,
    item: &crate::scene_collections::Item,
    canvas_w: u32,
    canvas_h: u32,
    offset: [f64; 2],
    parent_visible: bool,
    visited: &mut std::collections::BTreeSet<String>,
    layers: &mut Vec<Value>,
) -> R<()> {
    let effective_visible = parent_visible && item.visible;
    let effective_pos = [offset[0] + item.position[0], offset[1] + item.position[1]];
    let layer_width = if item.size[0] > 0.5 {
        item.size[0].round().max(1.0) as u32
    } else if matches!(item.kind.as_str(), "browser" | "web_page") {
        item.settings
            .get("width")
            .and_then(Value::as_f64)
            .filter(|w| *w > 0.5)
            .map(|w| (w * item.scale[0]).round().max(1.0) as u32)
            .unwrap_or_else(|| (f64::from(canvas_w) * item.scale[0]).round().max(1.0) as u32)
    } else {
        (f64::from(canvas_w) * item.scale[0]).round().max(1.0) as u32
    };
    let layer_height = if item.size[1] > 0.5 {
        item.size[1].round().max(1.0) as u32
    } else if matches!(item.kind.as_str(), "browser" | "web_page") {
        item.settings
            .get("height")
            .and_then(Value::as_f64)
            .filter(|h| *h > 0.5)
            .map(|h| (h * item.scale[1]).round().max(1.0) as u32)
            .unwrap_or_else(|| (f64::from(canvas_h) * item.scale[1]).round().max(1.0) as u32)
    } else {
        (f64::from(canvas_h) * item.scale[1]).round().max(1.0) as u32
    };

    if item.kind == "group" {
        let before = layers.len();
        if visited.insert(format!("group:{}", item.name)) {
            if let Some(raw_children) = item.settings.get("items").and_then(Value::as_array) {
                for raw_child in raw_children {
                    if let Some(child) =
                        crate::scene_collections::resolve_group_item(collection, raw_child)?
                    {
                        push_collection_item_layers(
                            collection,
                            &child,
                            canvas_w,
                            canvas_h,
                            effective_pos,
                            effective_visible,
                            visited,
                            layers,
                        )?;
                    }
                }
            }
            visited.remove(&format!("group:{}", item.name));
        }
        if layers.len() == before {
            layers.push(serde_json::json!({
                "name": item.name,
                "source": {"kind": "color", "id": format!("group:{}", item.name)},
                "x": effective_pos[0].round() as i32,
                "y": effective_pos[1].round() as i32,
                "width": layer_width,
                "height": layer_height,
                "visible": effective_visible,
                "fit": "fit",
                "chroma_key": null,
                "color": null,
            }));
        }
        return Ok(());
    }

    if item.kind == "scene" {
        let before = layers.len();
        if visited.insert(format!("scene:{}", item.name)) {
            if let Some(nested) = collection.scene(&item.name) {
                for child in &nested.items {
                    push_collection_item_layers(
                        collection,
                        child,
                        canvas_w,
                        canvas_h,
                        effective_pos,
                        effective_visible,
                        visited,
                        layers,
                    )?;
                }
            }
            visited.remove(&format!("scene:{}", item.name));
        }
        if layers.len() == before {
            layers.push(serde_json::json!({
                "name": item.name,
                "source": {"kind": "color", "id": format!("scene:{}", item.name)},
                "x": effective_pos[0].round() as i32,
                "y": effective_pos[1].round() as i32,
                "width": layer_width,
                "height": layer_height,
                "visible": effective_visible,
                "fit": "fit",
                "chroma_key": null,
                "color": null,
            }));
        }
        return Ok(());
    }

    let kind = match item.kind.as_str() {
        "screen" => "screen",
        "window" => "window",
        "camera" => "camera",
        "microphone" => "microphone",
        "media" if item.source_id.as_deref() == Some("image_source") => "image",
        "media" => "media",
        "image" => "image",
        "text" => "text",
        "rist" => "rist",
        "sdi" => "sdi",
        "color" => "color",
        "srt" => "srt",
        "network_stream" => "network_stream",
        "browser" => "browser",
        "web_page" => "web_page",
        _ => return Ok(()),
    };
    let setting_str = |keys: &[&str]| -> Option<String> {
        keys.iter().find_map(|key| {
            item.settings
                .get(*key)
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|value| !value.is_empty())
                .map(str::to_owned)
        })
    };
    // Interchange source IDs describe the input type. The file or endpoint
    // actually used by the compositor lives in the source settings.
    let source_id = if matches!(kind, "media" | "image" | "text" | "srt" | "rist") {
        let keys: &[&str] = match kind {
            "image" => &["file", "image_path", "image_file", "path", "local_file"],
            "media" => &["local_file", "path", "file", "input"],
            "text" => &["text", "file"],
            _ => &["url", "stream_url", "input"],
        };
        setting_str(keys)
            .or_else(|| item.source_id.clone().filter(|id| !id.trim().is_empty()))
            .ok_or_else(|| format!("Missing {kind} source for '{}'", item.name))?
    } else if kind == "network_stream" {
        setting_str(&["url", "stream_url", "input", "path"])
            .or_else(|| {
                item.source_id.clone().filter(|id| {
                    let t = id.trim();
                    !t.is_empty() && t != "network_stream" && t != "vlc_source" && t != "net_stream"
                })
            })
            .unwrap_or_else(|| "network_stream:0".to_owned())
    } else if matches!(kind, "browser" | "web_page") {
        let is_local = item
            .settings
            .get("is_local_file")
            .and_then(Value::as_bool)
            .unwrap_or(false);
        let target = if is_local {
            setting_str(&["local_file", "file", "path", "url"])
        } else {
            setting_str(&["url", "local_file", "file", "path"])
        }
        .or_else(|| {
            item.source_id.clone().filter(|id| {
                let t = id.trim();
                !t.is_empty()
                    && !matches!(
                        t,
                        "browser_source"
                            | "linuxbrowser-source"
                            | "browser"
                            | "web_page"
                            | "web-page"
                    )
            })
        })
        .unwrap_or_else(|| format!("{kind}:0"));
        let mut descriptor = serde_json::Map::new();
        descriptor.insert("url".to_owned(), Value::String(target.clone()));
        let mut has_extra = false;
        if let Some(w) = item
            .settings
            .get("width")
            .and_then(Value::as_u64)
            .filter(|v| *v > 0)
        {
            descriptor.insert("width".to_owned(), serde_json::json!(w));
            has_extra = true;
        }
        if let Some(h) = item
            .settings
            .get("height")
            .and_then(Value::as_u64)
            .filter(|v| *v > 0)
        {
            descriptor.insert("height".to_owned(), serde_json::json!(h));
            has_extra = true;
        }
        if let Some(css) = setting_str(&["css", "custom_css", "stylesheet"]) {
            descriptor.insert("css".to_owned(), Value::String(css));
            has_extra = true;
        }
        if let Some(fps) = item
            .settings
            .get("fps")
            .or_else(|| item.settings.get("frame_rate"))
            .and_then(Value::as_u64)
            .filter(|v| *v > 0)
        {
            descriptor.insert("fps".to_owned(), serde_json::json!(fps));
            has_extra = true;
        }
        if let Some(refresh_ms) = item
            .settings
            .get("refresh_ms")
            .or_else(|| item.settings.get("refresh_interval_ms"))
            .and_then(Value::as_u64)
        {
            descriptor.insert("refresh_ms".to_owned(), serde_json::json!(refresh_ms));
            has_extra = true;
        }
        if let Some(transparent) = item
            .settings
            .get("transparent")
            .or_else(|| item.settings.get("transparent_background"))
            .and_then(Value::as_bool)
        {
            descriptor.insert("transparent".to_owned(), Value::Bool(transparent));
            has_extra = true;
        }
        if has_extra {
            Value::Object(descriptor).to_string()
        } else {
            target
        }
    } else {
        item.source_id
            .clone()
            .filter(|id| !id.trim().is_empty())
            .or_else(|| setting_str(&["path", "local_file", "file"]))
            .unwrap_or_else(|| match kind {
                "screen" => "screen".to_owned(),
                "camera" => "camera:0".to_owned(),
                "microphone" => "microphone:0".to_owned(),
                "color" => "color".to_owned(),
                other => format!("{other}:0"),
            })
    };
    let fit = item
        .settings
        .get("fit")
        .or_else(|| item.item_preserved.get("fit"))
        .and_then(Value::as_str)
        .filter(|mode| matches!(*mode, "fit" | "fill"))
        .unwrap_or("fit");
    let chroma_key = item
        .item_preserved
        .get("chroma_key")
        .filter(|v| v.is_object())
        .cloned()
        .or_else(|| {
            item.filters.iter().find_map(|filter| {
                if !filter.enabled {
                    return None;
                }
                let id = filter
                    .filter_id
                    .as_deref()
                    .unwrap_or(&filter.name)
                    .to_ascii_lowercase();
                if !id.contains("chroma") {
                    return None;
                }
                let color = filter
                    .settings
                    .get("color")
                    .and_then(Value::as_array)
                    .filter(|arr| arr.len() == 4)
                    .map(|arr| {
                        [
                            arr[0].as_u64().unwrap_or(0) as u8,
                            arr[1].as_u64().unwrap_or(255) as u8,
                            arr[2].as_u64().unwrap_or(0) as u8,
                            arr[3].as_u64().unwrap_or(255) as u8,
                        ]
                    })
                    .unwrap_or([0, 255, 0, 255]);
                let raw_sim = filter
                    .settings
                    .get("similarity")
                    .and_then(Value::as_f64)
                    .unwrap_or(0.2);
                let similarity = if raw_sim > 1.0 {
                    (raw_sim / 1000.0).clamp(0.0, 1.0)
                } else {
                    raw_sim.clamp(0.0, 1.0)
                };
                let raw_smooth = filter
                    .settings
                    .get("smoothing")
                    .or_else(|| filter.settings.get("smoothness"))
                    .and_then(Value::as_f64)
                    .unwrap_or(0.1);
                let smoothing = if raw_smooth > 1.0 {
                    (raw_smooth / 1000.0).clamp(0.0, 1.0)
                } else {
                    raw_smooth.clamp(0.0, 1.0)
                };
                Some(serde_json::json!({
                    "color": color,
                    "similarity": similarity,
                    "smoothing": smoothing,
                }))
            })
        })
        .unwrap_or(Value::Null);
    let color = item
        .item_preserved
        .get("color")
        .filter(|v| v.is_object())
        .cloned()
        .or_else(|| {
            item.filters.iter().find_map(|filter| {
                if !filter.enabled {
                    return None;
                }
                let id = filter
                    .filter_id
                    .as_deref()
                    .unwrap_or(&filter.name)
                    .to_ascii_lowercase();
                if !id.contains("color_correction") && !id.contains("color_filter") {
                    return None;
                }
                let brightness = filter
                    .settings
                    .get("brightness")
                    .and_then(Value::as_f64)
                    .unwrap_or(0.0)
                    .clamp(-1.0, 1.0);
                let contrast = filter
                    .settings
                    .get("contrast")
                    .and_then(Value::as_f64)
                    .unwrap_or(1.0)
                    .clamp(0.0, 2.0);
                let gamma = filter
                    .settings
                    .get("gamma")
                    .and_then(Value::as_f64)
                    .unwrap_or(1.0)
                    .clamp(0.1, 10.0);
                let saturation = filter
                    .settings
                    .get("saturation")
                    .and_then(Value::as_f64)
                    .unwrap_or(1.0)
                    .clamp(0.0, 2.0);
                Some(serde_json::json!({
                    "brightness": brightness,
                    "contrast": contrast,
                    "gamma": gamma,
                    "saturation": saturation,
                }))
            })
        })
        .unwrap_or(Value::Null);
    layers.push(serde_json::json!({
        "name": item.name,
        "source": {"kind": kind, "id": source_id},
        "x": effective_pos[0].round() as i32,
        "y": effective_pos[1].round() as i32,
        "width": layer_width,
        "height": layer_height,
        "visible": effective_visible,
        "fit": fit,
        "chroma_key": chroma_key,
        "color": color,
    }));
    Ok(())
}

/// Make the chosen collection the live capture studio scene set.
fn studio_scene_set(
    collection: &crate::scene_collections::Collection,
) -> R<crate::screen_capture::studio::scene::SceneSet> {
    if collection.scenes.is_empty() {
        return Ok(crate::screen_capture::studio::scene::SceneSet::default_set());
    }
    let mut scenes = Vec::with_capacity(collection.scenes.len());
    for scene in &collection.scenes {
        let canvas = |key: &str, fallback: u32| -> u32 {
            let raw = scene
                .preserved_settings
                .get(key)
                .or_else(|| scene.preserved.get(key))
                .and_then(Value::as_u64)
                .map(|value| value as u32)
                .unwrap_or(fallback);
            raw.max(2) & !1
        };
        let width = canvas("width", 1920);
        let height = canvas("height", 1080);
        let mut layers = Vec::new();
        let mut visited = std::collections::BTreeSet::new();
        visited.insert(format!("scene:{}", scene.name));
        for item in &scene.items {
            push_collection_item_layers(
                collection,
                item,
                width,
                height,
                [0.0, 0.0],
                true,
                &mut visited,
                &mut layers,
            )?;
        }
        scenes.push(serde_json::json!({
            "name": scene.name,
            "width": width,
            "height": height,
            "layers": layers,
        }));
    }
    let active = collection
        .active_scene
        .as_deref()
        .and_then(|name| {
            collection
                .scenes
                .iter()
                .position(|scene| scene.name == name)
        })
        .unwrap_or(0);
    let document = serde_json::json!({
        "version": 1,
        "active": active.min(scenes.len() - 1),
        "scenes": scenes,
    });
    let set = crate::screen_capture::studio::scene::SceneSet::from_json(&document)?;
    set.validate()?;
    Ok(set)
}

/// Execute a scene collection request with strict directory validation and
/// persist the active collection/profile and studio settings that switch,
/// apply, and rename change.
fn scene_collections_operation(x: &Value) -> R<Value> {
    let previous_active = scene_collection_setting("scene_collections.active_collection");
    let previous_active_profile = scene_collection_setting("scene_collections.active_profile");
    let mut request = x.clone();
    let object = request
        .as_object_mut()
        .ok_or("The scene_collections input must be a JSON object")?;
    let directory = match object.get("directory") {
        None => crate::queue::home()
            .join(crate::scene_collections::COLLECTIONS_FOLDER)
            .display()
            .to_string(),
        Some(Value::String(text)) => {
            let trimmed = text.trim();
            if trimmed.is_empty() {
                return Err("The field 'directory' must not be blank".to_owned());
            }
            trimmed.to_owned()
        }
        Some(_) => return Err("The field 'directory' must be a non-empty string path".to_owned()),
    };
    object.insert("directory".to_owned(), Value::String(directory.clone()));
    let requested_action = object
        .get("action")
        .and_then(Value::as_str)
        .and_then(|s| crate::scene_collections::normalize_action(s).ok());
    if requested_action == Some("delete") && !object.contains_key("active_collection") {
        if let Some(active) = previous_active.as_ref() {
            object.insert(
                "active_collection".to_owned(),
                Value::String(active.clone()),
            );
        }
    }
    if requested_action == Some("profiles_delete") && !object.contains_key("active_profile") {
        if let Some(active) = previous_active_profile.as_ref() {
            object.insert("active_profile".to_owned(), Value::String(active.clone()));
        }
    }
    let mut result = crate::scene_collections::operation(&request)?;
    let action = result["action"].as_str().unwrap_or_default().to_owned();
    match action.as_str() {
        "switch" => {
            if let Some(name) = result["collection"]
                .as_str()
                .or_else(|| result["name"].as_str())
                .map(str::to_owned)
            {
                let collection = crate::scene_collections::load(Path::new(&directory), &name)?;
                let scenes = studio_scene_set(&collection)?;
                let mut updates = Vec::new();
                if let Some(active) = collection.active_profile.as_deref() {
                    let profile = match collection.profile(active) {
                        Some(profile) => profile.clone(),
                        None => {
                            crate::scene_collections::find_profile(Path::new(&directory), active)?
                        }
                    };
                    updates = profile_settings(&profile);
                    result["applied_settings"] = Value::Object(
                        updates
                            .iter()
                            .map(|(k, v)| (k.to_string(), v.to_json()))
                            .collect(),
                    );
                }
                updates.push((
                    "scene_collections.active_collection",
                    crate::settings_registry::SettingValue::Text(name),
                ));
                // Validate both documents before publishing either one. Keep
                // the prior layout recoverable if the settings write fails.
                let _lock = lock_studio_settings()?;
                let mut settings = runtime_settings()?;
                for (key, value) in updates {
                    settings.set_user(key, value).map_err(|e| e.to_string())?;
                }
                let path = crate::screen_capture::studio::scene::SceneSet::path();
                let prior = match std::fs::read_to_string(&path) {
                    Ok(text) => Some(text),
                    Err(e) if e.kind() == std::io::ErrorKind::NotFound => None,
                    Err(e) => return Err(e.to_string()),
                };
                scenes.save()?;
                if let Err(e) = save_settings_store(&settings, &crate::queue::home()) {
                    if let Some(text) = prior {
                        crate::scene_collections::write_atomic(&path, &text)?;
                    } else {
                        crate::screen_capture::studio::scene::SceneSet::default_set().save()?;
                    }
                    return Err(e);
                }
            }
        }
        "profiles_apply" | "profiles_switch" => {
            let name = result["profile"].as_str().ok_or("Missing profile name")?;
            let profile = if let Some(collection) = result["collection"].as_str() {
                crate::scene_collections::load(Path::new(&directory), collection)?
                    .profile(name)
                    .cloned()
                    .ok_or("The selected collection profile is unavailable")?
            } else {
                crate::scene_collections::find_profile(Path::new(&directory), name)?
            };
            let updates = profile_settings(&profile);
            persist_scene_collection_settings(&updates)?;
            result["applied_settings"] = Value::Object(
                updates
                    .into_iter()
                    .map(|(k, v)| (k.to_owned(), v.to_json()))
                    .collect(),
            );
        }
        "rename" => {
            let from = result["from"].as_str().unwrap_or_default();
            let to = result["name"].as_str().unwrap_or_default();
            if previous_active.as_deref() == Some(from) && !to.is_empty() {
                persist_scene_collection_settings(&[(
                    "scene_collections.active_collection",
                    crate::settings_registry::SettingValue::Text(to.to_owned()),
                )])?;
            }
        }
        "profiles_rename" => {
            let from = result["from"].as_str().unwrap_or_default();
            let to = result["name"].as_str().unwrap_or_default();
            if previous_active_profile.as_deref() == Some(from) && !to.is_empty() {
                persist_scene_collection_settings(&[(
                    "scene_collections.active_profile",
                    crate::settings_registry::SettingValue::Text(to.to_owned()),
                )])?;
            }
        }
        _ => {}
    }
    Ok(result)
}

/// Write the state a widget operation left behind into the settings store,
/// wrapped under `"state"` so the next CLI, `--serve`, or GUI load restores
/// every saved field cleanly, and save the store to studio.json.
fn persist_widget_state(
    settings: &mut crate::settings_registry::SettingsRegistry,
    result: &Value,
) -> R<()> {
    let state = result
        .get("state")
        .ok_or_else(|| "the widget operation returned no state".to_owned())?;
    let wrapped = serde_json::json!({"state": state});
    crate::capture_studio_widgets::validate_persisted_document(&wrapped)?;
    // If the widget operation explicitly executed a `mode_set` command,
    // propagate the new product mode to `capture.mode` in `studio.json` and
    // `adv.capture_mode` in `settings` so CLI, `--serve`, and GUI stay unified.
    let mut explicit_mode: Option<crate::settings_registry::Mode> = None;
    if let Some(outcomes) = result.get("outcomes").and_then(Value::as_array) {
        for entry in outcomes {
            if entry.pointer("/outcome/outcome").and_then(Value::as_str) == Some("mode_set") {
                if let Some(mode_str) = entry.pointer("/outcome/mode").and_then(Value::as_str) {
                    explicit_mode = crate::settings_registry::Mode::parse(mode_str);
                }
            }
        }
    }
    if let Some(m) = explicit_mode {
        settings.set_mode(m);
        let mut cfg = crate::queue::Config::load();
        cfg.extra.capture_mode = m.key().to_owned();
        let _ = crate::queue::save(&crate::queue::home().join("settings"), &cfg.data());
    }
    let dir = crate::queue::home();
    std::fs::create_dir_all(&dir).map_err(|e| e.to_string())?;
    let lock = File::options()
        .create(true)
        .read(true)
        .write(true)
        .open(dir.join("studio.lock"))
        .map_err(|e| e.to_string())?;
    lock.lock().map_err(|e| e.to_string())?;
    settings
        .set_user(
            "capture_studio_widgets",
            crate::settings_registry::SettingValue::Text(wrapped.to_string()),
        )
        .map_err(|e| e.to_string())?;
    save_studio_settings_unlocked(settings, &dir)
}

/// Persist the state produced by a capture studio widget operation result.
pub(crate) fn persist_capture_studio_result(result: &Value) -> R<()> {
    let mut settings = runtime_settings()?;
    persist_widget_state(&mut settings, result)
}

/// Load persisted Capture Studio and Macro Pad states from `studio.json`,
/// returning built-in defaults only when no override has been saved, and
/// failing explicitly if saved state is corrupt.
pub(crate) fn load_capture_studio_widgets() -> R<(
    crate::capture_studio_widgets::CaptureStudioState,
    crate::capture_studio_widgets::StreamDeckPadState,
)> {
    use crate::settings_registry::Origin;
    let settings = runtime_settings()?;
    let (value, origin) = settings
        .get_with_origin("capture_studio_widgets")
        .map_err(|e| e.to_string())?;
    let raw = value
        .as_text()
        .ok_or_else(|| "studio.json: capture_studio_widgets: expected text".to_owned())?;
    let document: Value = serde_json::from_str(raw)
        .map_err(|e| format!("studio.json: capture_studio_widgets: {e}"))?;
    let (mut studio, pad) = if origin == Origin::BuiltInDefault {
        crate::capture_studio_widgets::states_from_document(&document)?
    } else {
        crate::capture_studio_widgets::validate_persisted_document(&document)
            .map_err(|e| format!("studio.json: capture_studio_widgets: {e}"))?
    };
    let (kind, source) = settings
        .get_with_origin("video.transition_kind")
        .map_err(|e| e.to_string())?;
    if studio.mode() == crate::capture_studio_widgets::ProductMode::Professional
        && (origin == Origin::BuiltInDefault || source != Origin::BuiltInDefault)
    {
        let transition = kind
            .as_text()
            .and_then(crate::capture_studio_widgets::SceneTransition::parse)
            .ok_or("Invalid scene transition")?;
        studio
            .set_transition(transition)
            .map_err(|e| e.to_string())?;
    }
    Ok((studio, pad))
}

/// Save Capture Studio and Macro Pad states from the GUI into `studio.json`.
pub(crate) fn save_capture_studio_widgets(
    studio: &crate::capture_studio_widgets::CaptureStudioState,
    pad: &crate::capture_studio_widgets::StreamDeckPadState,
) -> R<()> {
    use crate::capture_studio_widgets::{CAPTURE_STUDIO_WIDGET, STREAM_DECK_PAD_WIDGET};
    let result = serde_json::json!({
        "state": {
            CAPTURE_STUDIO_WIDGET: studio.to_state(),
            STREAM_DECK_PAD_WIDGET: pad.to_state(),
        }
    });
    persist_capture_studio_result(&result)
}

/// Save the audio mastering widget's target into the `audio_mastering`
/// operation's persisted defaults, so the CLI and `--serve` operations master
/// to the arrangement, low-frequency routing, output format and target
/// loudness the GUI holds.
pub(crate) fn save_audio_mastering_target(
    target_lufs: f64,
    arrangement: &str,
    low_frequency: &str,
    format: &str,
) -> R<()> {
    use crate::settings_registry::Origin;
    if !target_lufs.is_finite() || target_lufs > 0.0 {
        return Err("Invalid target_lufs: the level must not be above full scale".into());
    }
    if target_lufs < -70.0 {
        return Err("Invalid target_lufs: the level must not be below -70.0 dB".into());
    }
    let mut settings = runtime_settings()?;
    let dir = crate::queue::home();
    std::fs::create_dir_all(&dir).map_err(|e| e.to_string())?;
    let lock = File::options()
        .create(true)
        .read(true)
        .write(true)
        .open(dir.join("studio.lock"))
        .map_err(|e| e.to_string())?;
    lock.lock().map_err(|e| e.to_string())?;
    let mut merged = match settings
        .get_with_origin("audio_mastering")
        .map_err(|e| e.to_string())?
    {
        (_, Origin::BuiltInDefault) => serde_json::Map::new(),
        (val, _) => {
            let raw = val
                .as_text()
                .ok_or("studio.json: audio_mastering: expected text")?;
            serde_json::from_str::<serde_json::Map<String, Value>>(raw)
                .map_err(|e| format!("studio.json: audio_mastering: {e}"))?
        }
    };
    merged.insert("target_lufs".into(), serde_json::json!(target_lufs));
    merged.insert("arrangement".into(), serde_json::json!(arrangement));
    merged.insert("low_frequency".into(), serde_json::json!(low_frequency));
    merged.insert("format".into(), serde_json::json!(format));
    let serialized = Value::Object(merged).to_string();
    operation_defaults("audio_mastering", &serialized)?;
    settings
        .set_user(
            "audio_mastering",
            crate::settings_registry::SettingValue::Text(serialized),
        )
        .map_err(|e| e.to_string())?;
    save_settings_store(&settings, &dir)
}

/// Read the persisted audio mastering widget target back from `studio.json`,
/// returning the target loudness, arrangement, low-frequency routing and
/// output format the GUI left behind. Built-in streaming defaults when nothing
/// was saved; an explicit failure when a saved document cannot be read.
pub(crate) fn load_audio_mastering_target() -> R<(f64, String, String, String)> {
    use crate::settings_registry::Origin;
    let settings = runtime_settings()?;
    let (value, origin) = settings
        .get_with_origin("audio_mastering")
        .map_err(|e| e.to_string())?;
    if origin == Origin::BuiltInDefault {
        let fmt = settings
            .get_text("audio.format")
            .unwrap_or_else(|_| "auto".to_owned());
        return Ok((-16.0, "source".to_owned(), "drop".to_owned(), fmt));
    }
    let text = value
        .as_text()
        .ok_or_else(|| "studio.json: audio_mastering: expected text".to_owned())?;
    let document: Value =
        serde_json::from_str(text).map_err(|e| format!("studio.json: audio_mastering: {e}"))?;
    let number_field = |name: &str, fallback: f64| match document.get(name) {
        None => Ok(fallback),
        Some(v) => v
            .as_f64()
            .ok_or_else(|| format!("studio.json: audio_mastering: {name} is not a number")),
    };
    let text_field = |name: &str, fallback: &str| -> Result<String, String> {
        match document.get(name) {
            None => Ok(fallback.to_owned()),
            Some(v) => v
                .as_str()
                .map(str::to_owned)
                .ok_or_else(|| format!("studio.json: audio_mastering: {name} is not text")),
        }
    };
    let format = match document.get("format") {
        Some(v) => v
            .as_str()
            .ok_or("studio.json: audio_mastering: format is not text")?
            .to_owned(),
        None => settings
            .get_text("audio.format")
            .unwrap_or_else(|_| "auto".to_owned()),
    };
    Ok((
        number_field("target_lufs", -16.0)?,
        text_field("arrangement", "source")?,
        text_field("low_frequency", "drop")?,
        format,
    ))
}

/// Resolve any user-configured `audio.bitrate_kbps` override (or environment
/// override) for `path` and `format_opt`, returning `0` when using the built-in
/// default or exporting a lossless format with a valid setting, and returning
/// an error when the configured bitrate is outside the target codec's legal range.
pub(crate) fn configured_audio_bitrate_for_format(path: &Path, format_opt: Option<&str>) -> R<u32> {
    use crate::settings_registry::Origin;
    let fmt = disc_library::audio_codecs::AudioFormat::resolve_output(path, format_opt)?;
    let settings = runtime_settings()?;
    let (saved, origin) = settings
        .get_with_origin("audio.bitrate_kbps")
        .map_err(|e| e.to_string())?;
    let raw_int = match crate::overrides::studio_environment("audio.bitrate_kbps")? {
        Some((variable, raw)) => {
            let parsed = crate::settings_registry::parse_text_value(
                crate::settings_registry::ValueType::Int,
                &raw,
            )
            .map_err(|e| format!("{variable}: {e}"))?;
            parsed
                .as_int()
                .ok_or_else(|| format!("{variable}: expected integer"))?
        }
        None if matches!(origin, Origin::BuiltInDefault | Origin::ModePreset) => {
            return Ok(0);
        }
        None => saved
            .as_int()
            .ok_or_else(|| "audio.bitrate_kbps: expected integer".to_owned())?,
    };
    let kbps = u32::try_from(raw_int)
        .ok()
        .filter(|&n| n > 0)
        .ok_or_else(|| {
            format!("Invalid audio.bitrate_kbps {raw_int}: must be a positive integer")
        })?;
    fmt.validate_bitrate_kbps(kbps, None, false)?;
    Ok(if fmt.uses_lossy_bitrate() { kbps } else { 0 })
}

/// Persist a full validated `SettingsRegistry` snapshot to `studio.json`
/// under `studio.lock` so GUI Settings, CLI `--settings-set`, and `--serve`
/// share one atomic settings document.
pub(crate) fn save_runtime_settings(
    settings: &crate::settings_registry::SettingsRegistry,
) -> R<()> {
    save_runtime_settings_and_encode_device(settings, None)
}

/// Persist a validated `SettingsRegistry` snapshot to `studio.json` and, when
/// `enc.device` changed, synchronize row 13 of `settings` under the same
/// `studio.lock` critical section.
pub(crate) fn save_runtime_settings_and_encode_device(
    settings: &crate::settings_registry::SettingsRegistry,
    encode_device: Option<&str>,
) -> R<()> {
    let findings = settings.audit();
    if let Some(first) = findings.first() {
        return Err(format!(
            "studio.json validation failed for {}: {}",
            first.key, first.reason
        ));
    }
    let dir = crate::queue::home();
    std::fs::create_dir_all(&dir).map_err(|e| e.to_string())?;
    let lock = File::options()
        .create(true)
        .read(true)
        .write(true)
        .open(dir.join("studio.lock"))
        .map_err(|e| e.to_string())?;
    lock.lock().map_err(|e| e.to_string())?;
    save_settings_store(settings, &dir)?;
    if let Some(device) = encode_device {
        crate::overrides::save_encode_device(device)?;
    }
    Ok(())
}

fn save_settings_store(
    settings: &crate::settings_registry::SettingsRegistry,
    dir: &std::path::Path,
) -> R<()> {
    let mut document = settings.to_json();
    remove_unified_overrides(&mut document);
    if let Ok(text) = std::fs::read_to_string(dir.join("studio.json")) {
        if let Ok(previous) = serde_json::from_str::<Value>(&text) {
            for key in UNIFIED_KEYS {
                if let Some(value) = previous.get("overrides").and_then(|v| v.get(key)).cloned() {
                    if let Some(saved) =
                        document.get_mut("overrides").and_then(Value::as_object_mut)
                    {
                        saved.insert(key.to_owned(), value);
                    }
                }
            }
        }
    }
    crate::queue::save(&dir.join("studio.json"), &document.to_string())
}

/// Validate virtual camera settings (`output.virtual_camera_*`) against a
/// scene collection before persisting them.
pub(crate) fn validate_virtual_camera_settings_against_scenes(
    settings: &crate::settings_registry::SettingsRegistry,
    scenes: &crate::screen_capture::studio::scene::SceneSet,
    preview_scene: Option<&str>,
) -> R<()> {
    let enabled = settings
        .get_bool("output.virtual_camera_enabled")
        .map_err(|e| e.to_string())?;
    if !enabled {
        return Ok(());
    }
    let source = settings
        .get_text("output.virtual_camera_source")
        .unwrap_or_else(|_| "program".to_owned());
    let scene = settings
        .get_text("output.virtual_camera_scene")
        .unwrap_or_default();
    let feed_source = crate::program_camera::FeedSource::from_settings(&source, &scene);
    feed_source.resolve_scene_index(scenes, preview_scene)?;
    Ok(())
}

/// Path to the live `studio.json` configuration document.
pub(crate) fn studio_settings_path() -> PathBuf {
    crate::queue::home().join("studio.json")
}

pub fn settings_command(args: &[String]) -> R<String> {
    use crate::settings_registry::{cli_dispatch, view_to_json, CliOutcome, OPERATIONS};
    let _writer = if args.first().is_some_and(|arg| arg == "--settings-set") {
        let dir = crate::queue::home();
        std::fs::create_dir_all(&dir).map_err(|e| e.to_string())?;
        let lock = File::options()
            .create(true)
            .read(true)
            .write(true)
            .open(dir.join("studio.lock"))
            .map_err(|e| e.to_string())?;
        lock.lock().map_err(|e| e.to_string())?;
        Some(lock)
    } else {
        None
    };
    // Validate a replacement against its descriptor without first parsing a
    // potentially corrupt old value. Only the requested row is persisted.
    let replacement = args
        .get(1)
        .and_then(|pair| pair.split_once('='))
        .filter(|(key, _)| _writer.is_some() && UNIFIED_KEYS.contains(key));
    let mut settings = if replacement.is_some() {
        crate::settings_registry::SettingsRegistry::new()
    } else {
        runtime_settings()?
    };
    match args.first().map(String::as_str) {
        Some("--settings-describe") => {
            picture_settings(&mut settings, None)?;
            sync_encode_device_from_settings(&mut settings);
            sync_daemon_endpoints_from_settings(&mut settings);
        }
        Some("--settings-get") => {
            if let Some(key) = args.get(1) {
                if UNIFIED_KEYS.contains(&key.as_str()) {
                    picture_settings(&mut settings, Some(key))?;
                } else if key == "enc.device" {
                    sync_encode_device_from_settings(&mut settings);
                } else if is_daemon_endpoint_setting(key) {
                    sync_daemon_endpoints_from_settings(&mut settings);
                }
            }
        }
        Some("--settings-set") => {
            if let Some((key, val)) = args.get(1).and_then(|pair| pair.split_once('=')) {
                if key == "enc.device"
                    && !matches!(val, "cpu" | "auto")
                    && crate::settings_registry::is_valid_compute_device_id(val)
                {
                    settings.set_compute_devices(compute_device_inventory_for(val));
                }
            }
        }
        _ => {}
    }
    let before_settings = settings.clone();
    let value = match cli_dispatch(args, &mut settings) {
        CliOutcome::Described(rows) => {
            for (key, _, _) in OPERATIONS {
                let raw = settings.get_text(key).map_err(|e| e.to_string())?;
                operation_defaults(key, &raw).map_err(|e| format!("studio.json: {key}: {e}"))?;
            }
            Value::Array(
                rows.iter()
                    .map(|row| {
                        let mut j = view_to_json(row);
                        if let Some(field) = row.key.strip_prefix("video.transition_") {
                            j["scene_parameter"] =
                                Value::from(if field == "kind" { "transition" } else { field });
                            if let Some(crate::settings_registry::Rule::Choice(options)) =
                                settings.descriptor(row.key).map(|d| d.rule)
                            {
                                j["choices"] = serde_json::json!(options);
                            }
                            if field == "duration_ms" {
                                j["automatic"] =
                                    Value::from("300 ms, or the source length for a stinger");
                            }
                        }
                        if row.key == "streaming_outputs" {
                            if let Some(text) = j.get("value").and_then(Value::as_str) {
                                j["value"] = Value::String(
                                    crate::streaming_outputs::sanitize_state_text(text),
                                );
                            }
                        } else if row.key == "library.credits.sources_json" {
                            if let Some(text) = j.get("value").and_then(Value::as_str) {
                                j["value"] = Value::String(
                                    disc_library::actor_director_search_core::sanitize_sources_json(
                                        text,
                                    ),
                                );
                            }
                        }
                        j
                    })
                    .collect(),
            )
        }
        CliOutcome::Got(row) => {
            if OPERATIONS.iter().any(|op| op.0 == row.key) {
                let raw = settings.get_text(row.key).map_err(|e| e.to_string())?;
                operation_defaults(row.key, &raw)
                    .map_err(|e| format!("studio.json: {}: {e}", row.key))?;
            }
            let mut j = view_to_json(&row);
            if row.key == "streaming_outputs" {
                if let Some(text) = j.get("value").and_then(Value::as_str) {
                    j["value"] = Value::String(crate::streaming_outputs::sanitize_state_text(text));
                }
            } else if row.key == "library.credits.sources_json" {
                if let Some(text) = j.get("value").and_then(Value::as_str) {
                    j["value"] = Value::String(
                        disc_library::actor_director_search_core::sanitize_sources_json(text),
                    );
                }
            }
            j
        }
        CliOutcome::Failed(e) => return Err(e),
        CliOutcome::Set(row) => {
            if row.key == "pipeline.steps" {
                crate::planner::pipeline_steps(Some(
                    &settings.get_text(row.key).map_err(|e| e.to_string())?,
                ))?;
            }
            // JSON cannot encode a nonfinite number. Never replace it with null.
            if row
                .value
                .as_float()
                .is_some_and(|number| !number.is_finite())
            {
                return Err(format!("{} requires a finite number", row.key));
            }
            if row.key == "denoise_grain.mode" {
                crate::overrides::save_grain_mode(
                    row.value.as_text().ok_or("Expected grain mode")?,
                )?;
                return Ok(view_to_json(&row).to_string());
            }
            if let Some((key, text)) = replacement {
                crate::overrides::save_accelerator_setting(
                    &format!("adv.{}", key.replace('.', "_")),
                    text,
                )?;
                if matches!(
                    key,
                    "accelerator"
                        | "accelerator_tile"
                        | "accelerator_halo"
                        | "accelerator_budget_ms"
                ) {
                    if key == "accelerator" {
                        crate::overrides::remove_cli_override("accelerator");
                    }
                    let persisted = crate::overrides::load_extra_settings();
                    crate::accelerator::configure_from_settings(
                        &persisted.accelerator,
                        persisted.accelerator_tile,
                        persisted.accelerator_halo,
                        persisted.accelerator_budget_ms,
                    )?;
                }
                return Ok(view_to_json(&row).to_string());
            }
            if OPERATIONS.iter().any(|op| op.0 == row.key) {
                let defaults = settings.get_text(row.key).map_err(|e| e.to_string())?;
                validate_operation_defaults(row.key, &defaults)?;
            }
            validate_dotted_operation_setting(row.key, &row.value)?;
            if row.key == "memory_budget.mode" {
                crate::overrides::remove_cli_override("memory_budget_mode");
            }
            match row.key {
                "stream.max_fanout_frames" => {
                    crate::overrides::remove_cli_override("stream_max_fanout_frames");
                }
                "stream.max_buffer_frames" => {
                    crate::overrides::remove_cli_override("stream_max_buffer_frames");
                }
                "hardware_decode.enabled" => {
                    crate::overrides::remove_cli_override("hardware_decode_enabled");
                }
                "hardware_decode.av1_enabled" => {
                    crate::overrides::remove_cli_override("hardware_decode_av1_enabled");
                }
                "hardware_decode.av1_verify_window_frames" => {
                    crate::overrides::remove_cli_override(
                        "hardware_decode_av1_verify_window_frames",
                    );
                }
                "hardware_decode.av1_verify_max_plane_mae" => {
                    crate::overrides::remove_cli_override(
                        "hardware_decode_av1_verify_max_plane_mae",
                    );
                }
                "ui.window_backend" => {
                    crate::overrides::remove_cli_override("window_backend");
                }
                "output.container" => {
                    crate::overrides::remove_cli_override("capture_container");
                }
                _ => {}
            }
            let final_row = if crate::capture_select::is_capture_setting_key(row.key) {
                let raw = args
                    .get(1)
                    .and_then(|pair| pair.split_once('='))
                    .map(|(_, value)| value)
                    .unwrap_or_default();
                settings = crate::capture_select::apply_capture_updates_live(
                    &before_settings,
                    &[(row.key, raw)],
                    crate::settings_registry::Origin::Profile,
                )?;
                settings.view(row.key).map_err(|e| e.to_string())?
            } else {
                settings
                    .set_user(row.key, row.value.clone())
                    .map_err(|e| e.to_string())?;
                row
            };
            if final_row.key.starts_with("output.virtual_camera_")
                && settings
                    .get_bool("output.virtual_camera_enabled")
                    .unwrap_or(false)
            {
                let scenes = crate::screen_capture::studio::scene::SceneSet::load_or_default()?;
                validate_virtual_camera_settings_against_scenes(&settings, &scenes, None)?;
            }
            let dir = crate::queue::home();
            std::fs::create_dir_all(&dir).map_err(|e| e.to_string())?;
            save_settings_store(&settings, &dir)?;
            if final_row.key == "streaming_outputs" {
                if let Some(raw) = final_row.value.as_text() {
                    if let Ok(parsed) =
                        crate::streaming_outputs::OperationState::from_text_with_limits(
                            raw,
                            crate::streaming_outputs::StreamingLimits::uncapped(),
                        )
                    {
                        let _ = prune_streaming_outputs_secrets(&parsed);
                    }
                }
            } else if final_row.key == "library.credits.sources_json" {
                if let Some(raw) = final_row.value.as_text() {
                    let _ = prune_metadata_credentials_for_sources_json(raw);
                }
            }
            if final_row.key == "enc.device" {
                if let Some(device) = final_row.value.as_text() {
                    crate::overrides::save_encode_device(device)?;
                }
            }
            if is_daemon_endpoint_setting(final_row.key) {
                save_daemon_setting_to_config(final_row.key, &final_row.value)?;
            }
            if final_row.key.starts_with("memory_budget.")
                || matches!(
                    final_row.key,
                    "compute.parallel_encodes" | "compute.io_chunk_bytes"
                )
            {
                sync_memory_budget_settings()?;
            }
            if final_row.key.starts_with("hardware_decode.") {
                sync_hardware_decode_settings()?;
            }
            let mut out = view_to_json(&final_row);
            if final_row.key == "library.credits.sources_json" {
                if let Some(text) = out.get("value").and_then(Value::as_str) {
                    out["value"] = Value::String(
                        disc_library::actor_director_search_core::sanitize_sources_json(text),
                    );
                }
            }
            out
        }
    };
    Ok(value.to_string())
}

/// Handle `--serve` JSON-RPC `settings.describe`, `settings.get`, and
/// `settings.set` requests through the exact same validation, live compute
/// device discovery, and dual-store persistence as CLI `--settings-*`.
pub(crate) fn settings_rpc(method: &str, params: &Value) -> R<Value> {
    use crate::settings_registry::{SettingValue, SettingsRegistry, ValueType};
    let raw = match method {
        "settings.describe" => {
            let map = params
                .as_object()
                .ok_or("settings.describe expects a JSON object")?;
            if let Some(unknown) = map.keys().next() {
                return Err(format!("Unknown settings.describe field {unknown:?}"));
            }
            settings_command(&["--settings-describe".to_owned()])?
        }
        "settings.get" => {
            let key = params
                .get("key")
                .and_then(Value::as_str)
                .ok_or("Missing setting key")?;
            settings_command(&["--settings-get".to_owned(), key.to_owned()])?
        }
        "settings.set" => {
            let key = params
                .get("key")
                .and_then(Value::as_str)
                .ok_or("Missing setting key")?;
            let json_value = params.get("value").ok_or("Missing setting value")?;
            let probe = SettingsRegistry::new();
            let descriptor = probe
                .descriptor(key)
                .ok_or_else(|| format!("unknown setting: {key}"))?;
            let text = if crate::settings_registry::OPERATIONS
                .iter()
                .any(|op| op.0 == key)
                && json_value.is_object()
            {
                json_value.to_string()
            } else {
                let typed = match SettingValue::from_json(json_value, descriptor.kind) {
                    Ok(value) => value,
                    Err(_) => {
                        // The MCP settings_set tool coerces numeric and boolean
                        // strings to the descriptor's kind; the dotted method is
                        // the same operation and must agree, so a bare string
                        // that names a valid value is accepted here as well.
                        let coerced = json_value.as_str().and_then(|s| match descriptor.kind {
                            ValueType::Int => s
                                .trim()
                                .parse::<i64>()
                                .map(i128::from)
                                .or_else(|_| s.trim().parse::<u64>().map(i128::from))
                                .ok()
                                .map(SettingValue::Int),
                            ValueType::Float => s
                                .trim()
                                .parse::<f64>()
                                .ok()
                                .filter(|v| v.is_finite())
                                .map(SettingValue::Float),
                            ValueType::Bool => match s.trim() {
                                "true" | "1" | "on" | "yes" => Some(SettingValue::Bool(true)),
                                "false" | "0" | "off" | "no" => Some(SettingValue::Bool(false)),
                                _ => None,
                            },
                            ValueType::Text => Some(SettingValue::Text(s.to_owned())),
                        });
                        match coerced {
                            Some(value) => value,
                            None => {
                                let expected = match descriptor.kind {
                                    ValueType::Bool => "a boolean",
                                    ValueType::Int => "an integer",
                                    ValueType::Float => "a number",
                                    ValueType::Text => "text",
                                };
                                return Err(format!("Setting '{key}' expects {expected}"));
                            }
                        }
                    }
                };
                match typed {
                    SettingValue::Bool(v) => v.to_string(),
                    SettingValue::Int(v) => v.to_string(),
                    SettingValue::Float(v) => v.to_string(),
                    SettingValue::Text(v) => v,
                }
            };
            settings_command(&["--settings-set".to_owned(), format!("{key}={text}")])?
        }
        other => return Err(format!("Unknown settings method: {other}")),
    };
    serde_json::from_str(&raw).map_err(|e| e.to_string())
}

pub fn picture_option(
    settings: &crate::settings_registry::SettingsRegistry,
    args: &[String],
    key: &str,
) -> R<bool> {
    let yes = format!("--{key}");
    let no = format!("--no-{key}");
    if let Some(flag) = args.iter().rev().find(|s| **s == yes || **s == no) {
        return Ok(*flag == yes);
    }
    let key = format!("upscale.{key}");
    if let Some((variable, raw)) = crate::overrides::studio_environment(&key)? {
        return match raw.as_str() {
            "true" | "1" => Ok(true),
            "false" | "0" => Ok(false),
            _ => Err(format!("{variable}: expected true or false")),
        };
    }
    let (value, origin) = settings.get_with_origin(&key).map_err(|e| e.to_string())?;
    Ok(origin != crate::settings_registry::Origin::BuiltInDefault && value.as_bool() == Some(true))
}

pub fn playbook_limits(options: &Value) -> R<crate::capture_playbooks::PlaybookLimits> {
    options
        .get("limits")
        .map(crate::capture_playbooks::PlaybookLimits::from_json)
        .transpose()
        .map(Option::unwrap_or_default)
}

fn cli_flag_value(args: &[String], flag: &str) -> Option<String> {
    let prefix = format!("{flag}=");
    for (index, item) in args.iter().enumerate() {
        if let Some(value) = item.strip_prefix(&prefix) {
            return Some(value.to_owned());
        }
        if item == flag {
            if let Some(next) = args.get(index + 1) {
                if !next.starts_with("--") {
                    return Some(next.clone());
                }
            }
        }
    }
    None
}

fn call_studio_connection(connection: &str, method: &str, arguments: Value) -> R<Value> {
    let client = crate::net::Client::load(Path::new(connection))?;
    client.rpc(
        "initialize",
        json!({"protocolVersion":crate::net::VERSION,"capabilities":{},"clientInfo":{"name":"Studio","version":crate::net::VERSION}}),
    )?;
    client.rpc("notifications/initialized", json!({}))?;
    client.call(method, arguments)
}

pub fn playbook_list(args: &[String]) -> R<String> {
    let mut connection: Option<String> = None;
    let mut i = 0usize;
    while i < args.len() {
        if args[i] == "--connection" {
            let val = args
                .get(i + 1)
                .filter(|s| !s.starts_with('-'))
                .ok_or("--connection requires a file path")?;
            connection = Some(val.clone());
            i += 2;
        } else if let Some(val) = args[i].strip_prefix("--connection=") {
            if val.trim().is_empty() {
                return Err("--connection requires a file path".into());
            }
            connection = Some(val.to_owned());
            i += 1;
        } else {
            return Err(format!(
                "Unknown argument '{}' for --playbook-list",
                args[i]
            ));
        }
    }
    let value = if let Some(connection) = connection {
        call_studio_connection(&connection, "playbook_list", json!({}))?
    } else {
        crate::bridge::cli_playbook_list()?
    };
    Ok(value.to_string())
}

pub fn playbook_run(args: &[String]) -> R<String> {
    let mut name: Option<String> = None;
    let mut extra_vars: Vec<(String, String)> = Vec::new();
    let mut connection: Option<String> = None;
    let mut i = 0usize;
    while i < args.len() {
        let arg = &args[i];
        if arg == "--var" {
            let pair = args.get(i + 1).ok_or("--var requires KEY=VALUE")?;
            let (k, v) = pair.split_once('=').ok_or("--var requires KEY=VALUE")?;
            if k.trim().is_empty() {
                return Err("--var variable name cannot be empty".into());
            }
            extra_vars.push((k.trim().to_owned(), v.to_owned()));
            i += 2;
        } else if let Some(pair) = arg.strip_prefix("--var=") {
            let (k, v) = pair.split_once('=').ok_or("--var requires KEY=VALUE")?;
            if k.trim().is_empty() {
                return Err("--var variable name cannot be empty".into());
            }
            extra_vars.push((k.trim().to_owned(), v.to_owned()));
            i += 1;
        } else if arg == "--connection" {
            let val = args
                .get(i + 1)
                .filter(|s| !s.starts_with('-'))
                .ok_or("--connection requires a file path")?;
            connection = Some(val.clone());
            i += 2;
        } else if let Some(val) = arg.strip_prefix("--connection=") {
            if val.trim().is_empty() {
                return Err("--connection requires a file path".into());
            }
            connection = Some(val.to_owned());
            i += 1;
        } else if arg.starts_with('-') {
            return Err(format!("Unknown flag '{arg}' for --playbook-run"));
        } else if name.is_none() {
            name = Some(arg.clone());
            i += 1;
        } else {
            return Err(format!("Unexpected argument '{arg}' for --playbook-run"));
        }
    }
    let name =
        name.ok_or("usage: --playbook-run NAME [--var KEY=VALUE ...] [--connection FILE]")?;
    let value = if let Some(connection) = connection {
        let mut req = json!({"name": name});
        if !extra_vars.is_empty() {
            let mut vars_map = serde_json::Map::new();
            for (k, v) in &extra_vars {
                vars_map.insert(k.clone(), json!(v));
            }
            req["vars"] = Value::Object(vars_map);
        }
        call_studio_connection(&connection, "playbook_run", req)?
    } else {
        crate::bridge::cli_playbook_run(&name, &extra_vars)?
    };
    Ok(value.to_string())
}

pub fn hotkey_profile(args: &[String]) -> R<String> {
    let file = args.first().filter(|s| !s.starts_with("--")).ok_or(
        "usage: --hotkey-profile FILE [--save OUT] [--macro-run NAME] [--connection FILE]",
    )?;
    let abs = std::path::absolute(file).map_err(|e| e.to_string())?;
    let abs_str = abs.display().to_string();
    let save_out = cli_flag_value(args, "--save");
    let connection = cli_flag_value(args, "--connection");
    let loaded = if let Some(ref conn) = connection {
        let mut req = json!({"path": abs_str});
        if let Some(ref out) = save_out {
            req["save_path"] = json!(out);
        }
        call_studio_connection(conn, "hotkey_profile_load", req)?
    } else {
        let res = crate::bridge::cli_hotkey_profile(&abs)?;
        if let Some(ref out) = save_out {
            let profile = crate::hotkey_macros::Profile::load(&abs)?;
            let dest = Path::new(out);
            if let Some(parent) = dest.parent().filter(|p| !p.as_os_str().is_empty()) {
                std::fs::create_dir_all(parent).map_err(|e| e.to_string())?;
            }
            profile.save(dest)?;
        }
        if !args.iter().any(|a| a == "--no-persist") {
            let _ = settings_command(&[
                "--settings-set".to_owned(),
                format!("hotkeys.profile_path={abs_str}"),
            ]);
        }
        res
    };
    if let Some(macro_name) = cli_flag_value(args, "--macro-run") {
        let mut ctx = json!({});
        if let Some(scene) = cli_flag_value(args, "--scene") {
            ctx["scene"] = json!(scene);
        }
        if let Some(endpoint) = cli_flag_value(args, "--endpoint") {
            ctx["endpoint"] = json!(endpoint);
        }
        if let Some(dur) = cli_flag_value(args, "--duration").and_then(|s| s.parse::<u64>().ok()) {
            ctx["duration_seconds"] = json!(dur);
        }
        let ran = if let Some(ref conn) = connection {
            let mut req = ctx;
            req["name"] = json!(macro_name);
            req["profile"] = json!(abs_str);
            call_studio_connection(conn, "macro_run", req)?
        } else {
            crate::bridge::cli_macro_run(&macro_name, Some(&abs), &ctx)?
        };
        return Ok(json!({
            "profile_loaded": true,
            "path": abs_str,
            "macro": ran["macro"],
            "actions_run": ran["actions_run"],
            "results": ran["results"],
        })
        .to_string());
    }
    Ok(loaded.to_string())
}

pub fn macro_run(args: &[String]) -> R<String> {
    let name = args
        .first()
        .filter(|s| !s.starts_with("--"))
        .ok_or("usage: --macro-run NAME [--hotkey-profile FILE] [--connection FILE]")?;
    let profile = cli_flag_value(args, "--hotkey-profile")
        .or_else(|| cli_flag_value(args, "--profile"))
        .map(|p| std::path::absolute(&p).map_err(|e| e.to_string()))
        .transpose()?;
    let mut ctx = json!({});
    if let Some(scene) = cli_flag_value(args, "--scene") {
        ctx["scene"] = json!(scene);
    }
    if let Some(endpoint) = cli_flag_value(args, "--endpoint") {
        ctx["endpoint"] = json!(endpoint);
    }
    if let Some(dur) = cli_flag_value(args, "--duration").and_then(|s| s.parse::<u64>().ok()) {
        ctx["duration_seconds"] = json!(dur);
    }
    let value = if let Some(connection) = cli_flag_value(args, "--connection") {
        let mut req = ctx;
        req["name"] = json!(name);
        if let Some(ref p) = profile {
            req["profile"] = json!(p.display().to_string());
        }
        call_studio_connection(&connection, "macro_run", req)?
    } else {
        crate::bridge::cli_macro_run(name, profile.as_deref(), &ctx)?
    };
    Ok(value.to_string())
}

pub fn organize(args: &[String]) -> R<String> {
    let mut dir: Option<String> = None;
    let mut extensions_spec: Option<String> = None;
    let mut catalog_arg: Option<String> = None;
    let mut connection: Option<String> = None;
    let mut apply = false;
    let mut undo = false;
    let mut probe_yes = false;
    let mut probe_no = false;
    let mut i = 0usize;
    while i < args.len() {
        let arg = &args[i];
        match arg.as_str() {
            "--apply" => {
                apply = true;
                i += 1;
            }
            "--undo" => {
                undo = true;
                i += 1;
            }
            "--probe" => {
                probe_yes = true;
                i += 1;
            }
            "--no-probe" => {
                probe_no = true;
                i += 1;
            }
            "--extensions" => {
                let val = args
                    .get(i + 1)
                    .filter(|s| !s.starts_with('-'))
                    .ok_or("--extensions requires a comma-separated extension list")?;
                extensions_spec = Some(val.clone());
                i += 2;
            }
            "--catalog" => {
                let val = args
                    .get(i + 1)
                    .filter(|s| !s.starts_with('-'))
                    .ok_or("--catalog requires a file path")?;
                catalog_arg = Some(val.clone());
                i += 2;
            }
            "--connection" => {
                let val = args
                    .get(i + 1)
                    .filter(|s| !s.starts_with('-'))
                    .ok_or("--connection requires a file path")?;
                connection = Some(val.clone());
                i += 2;
            }
            _ if arg.starts_with("--extensions=") => {
                let val = &arg["--extensions=".len()..];
                if val.trim().is_empty() {
                    return Err("--extensions requires a comma-separated extension list".into());
                }
                extensions_spec = Some(val.to_owned());
                i += 1;
            }
            _ if arg.starts_with("--catalog=") => {
                let val = &arg["--catalog=".len()..];
                if val.trim().is_empty() {
                    return Err("--catalog requires a file path".into());
                }
                catalog_arg = Some(val.to_owned());
                i += 1;
            }
            _ if arg.starts_with("--connection=") => {
                let val = &arg["--connection=".len()..];
                if val.trim().is_empty() {
                    return Err("--connection requires a file path".into());
                }
                connection = Some(val.to_owned());
                i += 1;
            }
            _ if arg.starts_with('-') => {
                return Err(format!("Unknown flag '{arg}' for --organize"));
            }
            _ => {
                if dir.is_some() {
                    return Err(format!("Unexpected extra argument '{arg}' for --organize"));
                }
                dir = Some(arg.clone());
                i += 1;
            }
        }
    }
    if apply && undo {
        return Err("--organize cannot combine --apply and --undo".into());
    }
    if probe_yes && probe_no {
        return Err("--organize cannot combine --probe and --no-probe".into());
    }
    let dir = dir.ok_or(
        "usage: --organize DIR [--extensions EXT1,EXT2,...] [--catalog FILE] [--apply|--undo] [--probe|--no-probe] [--connection FILE]",
    )?;
    let abs_dir = std::path::absolute(&dir).map_err(|e| e.to_string())?;
    let catalog = catalog_arg
        .map(|p| std::path::absolute(&p).map_err(|e| e.to_string()))
        .transpose()?;
    let probe = if probe_no {
        Some(false)
    } else if probe_yes {
        Some(true)
    } else {
        None
    };
    if let Some(conn) = connection {
        let mut req = json!({
            "directory": abs_dir.display().to_string(),
        });
        if undo {
            req["undo"] = json!(true);
        } else {
            req["apply"] = json!(apply);
        }
        if let Some(spec) = extensions_spec {
            req["extensions"] = json!(spec);
        }
        if let Some(cat) = catalog {
            req["catalog_path"] = json!(cat.display().to_string());
        }
        if let Some(p) = probe {
            req["probe_content"] = json!(p);
        }
        let value = call_studio_connection(&conn, "organizer_organize", req)?;
        return Ok(value.to_string());
    }
    let value = if undo {
        crate::library::organizer_undo_dir(&abs_dir, catalog.as_deref())?
    } else {
        let extensions =
            extensions_spec.map(|spec| crate::media_organizer::parse_extensions(&spec));
        crate::library::organizer_organize_dir(
            &abs_dir,
            extensions.as_deref(),
            catalog.as_deref(),
            probe,
            apply,
        )?
    };
    Ok(value.to_string())
}

pub fn catalog_scan(args: &[String]) -> R<String> {
    let mut dir: Option<String> = None;
    let mut extensions_spec: Option<String> = None;
    let mut catalog_arg: Option<String> = None;
    let mut connection: Option<String> = None;
    let mut probe_yes = false;
    let mut probe_no = false;
    let mut i = 0usize;
    while i < args.len() {
        let arg = &args[i];
        match arg.as_str() {
            "--probe" => {
                probe_yes = true;
                i += 1;
            }
            "--no-probe" => {
                probe_no = true;
                i += 1;
            }
            "--extensions" => {
                let val = args
                    .get(i + 1)
                    .filter(|s| !s.starts_with('-'))
                    .ok_or("--extensions requires a comma-separated extension list")?;
                extensions_spec = Some(val.clone());
                i += 2;
            }
            "--catalog" => {
                let val = args
                    .get(i + 1)
                    .filter(|s| !s.starts_with('-'))
                    .ok_or("--catalog requires a file path")?;
                catalog_arg = Some(val.clone());
                i += 2;
            }
            "--connection" => {
                let val = args
                    .get(i + 1)
                    .filter(|s| !s.starts_with('-'))
                    .ok_or("--connection requires a file path")?;
                connection = Some(val.clone());
                i += 2;
            }
            _ if arg.starts_with("--extensions=") => {
                let val = &arg["--extensions=".len()..];
                if val.trim().is_empty() {
                    return Err("--extensions requires a comma-separated extension list".into());
                }
                extensions_spec = Some(val.to_owned());
                i += 1;
            }
            _ if arg.starts_with("--catalog=") => {
                let val = &arg["--catalog=".len()..];
                if val.trim().is_empty() {
                    return Err("--catalog requires a file path".into());
                }
                catalog_arg = Some(val.to_owned());
                i += 1;
            }
            _ if arg.starts_with("--connection=") => {
                let val = &arg["--connection=".len()..];
                if val.trim().is_empty() {
                    return Err("--connection requires a file path".into());
                }
                connection = Some(val.to_owned());
                i += 1;
            }
            _ if arg.starts_with('-') => {
                return Err(format!("Unknown flag '{arg}' for --catalog-scan"));
            }
            _ => {
                if dir.is_some() {
                    return Err(format!(
                        "Unexpected extra argument '{arg}' for --catalog-scan"
                    ));
                }
                dir = Some(arg.clone());
                i += 1;
            }
        }
    }
    if probe_yes && probe_no {
        return Err("--catalog-scan cannot combine --probe and --no-probe".into());
    }
    let dir = dir.ok_or(
        "usage: --catalog-scan DIR [--extensions EXT1,EXT2,...] [--catalog FILE] [--probe|--no-probe] [--connection FILE]",
    )?;
    let abs_dir = std::path::absolute(&dir).map_err(|e| e.to_string())?;
    let catalog = catalog_arg
        .map(|p| std::path::absolute(&p).map_err(|e| e.to_string()))
        .transpose()?;
    let probe = if probe_no {
        Some(false)
    } else if probe_yes {
        Some(true)
    } else {
        None
    };
    if let Some(conn) = connection {
        let mut req = json!({
            "directory": abs_dir.display().to_string(),
        });
        if let Some(spec) = extensions_spec {
            req["extensions"] = json!(spec);
        }
        if let Some(cat) = catalog {
            req["catalog_path"] = json!(cat.display().to_string());
        }
        if let Some(p) = probe {
            req["probe_content"] = json!(p);
        }
        let value = call_studio_connection(&conn, "organizer_scan", req)?;
        return Ok(value.to_string());
    }
    let extensions = extensions_spec.map(|spec| crate::media_organizer::parse_extensions(&spec));
    let value = crate::library::organizer_catalog_scan(
        &abs_dir,
        extensions.as_deref(),
        catalog.as_deref(),
        probe,
    )?;
    Ok(value.to_string())
}
