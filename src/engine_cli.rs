//! The command line surface of the merged engines.
//!
//! Each entry here is one clean, deterministic subcommand into one of the
//! product engines: a drive health scan of a file, a delivery proof, a disc
//! fingerprint, the restoration preset catalog, a video bitstream header
//! inspection, an audio loudness measurement, the state of the batch queue, a
//! scene quality summary and a disc folder scan. Every entry reads its
//! inputs, calls the engine and answers with one JSON document. Nothing here
//! reaches outside the process, and every answer is a function of the
//! recorded inputs; the only measured values are the read durations of a
//! drive health scan, which come from the clock and nowhere else.

use serde_json::{json, Value};
use std::fs::File;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::time::Instant;

use crate::disc::R;
use crate::drive_health::{
    BinSeverity, CareArea, DiscCondition, DriveHealth, GapSeverity, RateSample, ReadObservation,
    ReadOutcome,
};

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

/// Scan one file as a drive read session and report the drive health.
///
/// `--drive-health FILE` reads the file one logical sector at a time, records
/// every read and every measured read window in the drive health engine, and
/// answers with the condition of the session, its retry statistics, its rate
/// profile, its region heatmap, its splice gaps, its care advice and the
/// rendered report of the engine. The analysis is a pure function of the
/// recorded session; only the durations of the measured windows come from the
/// clock.
pub fn drive_health(a: &[String]) -> R<String> {
    let path = first_path(a, "--drive-health FILE")?;
    let mut health = DriveHealth::new();
    let (sectors, size) = scan_as_read_session(&mut health, path)?;
    let condition = health.condition();
    let retry = health.retry_statistics();
    let profile = health.rate_profile();
    let heatmap = health.region_heatmap();
    let gaps = health.splice_gap_audit();
    let advice = health.care_advice();
    let report = health.render_report();
    Ok(json!({
        "path": path.display().to_string(),
        "size": size,
        "sectors": sectors,
        "condition": condition_name(condition),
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
    })
    .to_string())
}

/// Read one file as a drive read session: every sector is one first-pass
/// read and every group of sectors is one measured read window.
fn scan_as_read_session(health: &mut DriveHealth, path: &Path) -> R<(u64, u64)> {
    let mut file =
        File::open(path).map_err(|fault| format!("{}: {fault}", path.display()))?;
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
        health.record_read(ReadObservation {
            sector: sector_index,
            sectors: 1,
            attempts: 1,
            outcome: ReadOutcome::FirstPass,
        })?;
        sectors += 1;
        size += filled as u64;
        window_sectors += 1;
        window_micros += micros;
        if window_sectors == RATE_WINDOW_SECTORS || filled < SECTOR_BYTES {
            health.record_rate_sample(RateSample {
                sector: window_sector,
                sectors: window_sectors,
                elapsed_micros: window_micros,
            })?;
            window_sector += u64::from(window_sectors);
            window_sectors = 0;
            window_micros = 0;
        }
        if filled < SECTOR_BYTES {
            break;
        }
        sector_index += 1;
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

/// The name of a disc condition.
fn condition_name(condition: DiscCondition) -> &'static str {
    match condition {
        DiscCondition::Sound => "sound",
        DiscCondition::Watch => "watch",
        DiscCondition::Degraded => "degraded",
        DiscCondition::Failing => "failing",
    }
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
    let source = a.first().ok_or(usage)?;
    let destination = a.get(1).ok_or(usage)?;
    let source = Path::new(source);
    let destination = Path::new(destination);
    let file_name = match a.get(2) {
        Some(name) => name.clone(),
        None => source
            .file_name()
            .map(|name| name.to_string_lossy().into_owned())
            .ok_or_else(|| format!("{}: the source names no file", source.display()))?,
    };
    let delivery =
        crate::network_delivery::Delivery::new(crate::network_delivery::DeliveryOptions::default());
    let receipt = delivery.deliver(source, destination, &file_name)?;
    Ok(json!({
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
    .to_string())
}

// ---------------------------------------------------------------------------
// disc fingerprint
// ---------------------------------------------------------------------------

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
        "title": match identity.title {
            Some(crate::disc_identity::DiscTitle::Movie { name, year }) => json!({
                "kind": "movie",
                "name": name,
                "year": year,
            }),
            Some(crate::disc_identity::DiscTitle::Episode {
                show,
                season,
                episode,
                episode_title,
            }) => json!({
                "kind": "episode",
                "show": show,
                "season": season,
                "episode": episode,
                "episode_title": episode_title,
            }),
            None => Value::Null,
        },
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
        None => {
            let presets: Vec<Value> =
                crate::restore_presets::CATALOG.iter().map(preset_json).collect();
            Ok(json!({
                "count": presets.len(),
                "presets": presets,
            })
            .to_string())
        }
        Some(id) => {
            let preset =
                crate::restore_presets::by_id(id).ok_or_else(|| format!("unknown preset '{id}'"))?;
            Ok(preset_json(preset).to_string())
        }
    }
}

/// The answer of one preset of the catalog.
fn preset_json(preset: &crate::restore_presets::Preset) -> Value {
    json!({
        "id": preset.id,
        "label": preset.label,
        "description": preset.description,
        "class": preset.class.name(),
        "source_height": preset.source_height,
        "default_height": preset.default_height,
        "max_height": preset.max_height,
    })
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
        return Err(format!("{}: the file carries no picture data", path.display()));
    }
    let mut answer = json!({
        "path": path.display().to_string(),
        "bytes": data.len(),
    });
    if leads_with_start_code(&data) {
        let stream = crate::hevc_av1::parse_hevc_stream(&data)?;
        answer["codec"] = json!("hevc");
        answer["units"] = json!(stream.units.len());
        answer["unit_types"] = json!(stream
            .units
            .iter()
            .map(|unit| unit.unit_type)
            .collect::<Vec<_>>());
        answer["video_parameter_set"] = stream.video_parameter_set.as_ref().map(|set| {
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
        answer["sequence_parameter_set"] = stream.sequence_parameter_set.as_ref().map(|set| {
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
        answer["picture_parameter_set"] = stream.picture_parameter_set.as_ref().map(|set| {
            json!({
                "id": set.id,
                "sequence_parameter_set_id": set.sequence_parameter_set_id,
                "init_qp_minus26": set.init_qp_minus26,
            })
        })
        .unwrap_or(Value::Null);
        answer["high_dynamic_range"] =
            stream.hdr.as_ref().map(|levels| hdr_json(levels)).unwrap_or(Value::Null);
    } else {
        let stream = crate::hevc_av1::parse_av1_stream(&data)?;
        answer["codec"] = json!("av1");
        answer["units"] = json!(stream.units.len());
        answer["unit_types"] = json!(stream
            .units
            .iter()
            .map(|unit| unit.unit_type)
            .collect::<Vec<_>>());
        answer["sequence_header"] = stream.sequence_header.as_ref().map(|header| {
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
        answer["high_dynamic_range"] = stream.hdr.as_ref().map(|levels| hdr_json(levels)).unwrap_or(Value::Null);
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

/// Whether the bytes open with a start code, the way an HEVC elementary
/// stream carries its units. Leading zero bytes before the start code are
/// part of the stream.
fn leads_with_start_code(data: &[u8]) -> bool {
    for index in 0..data.len().saturating_sub(2) {
        if data[index] == 0 && data[index + 1] == 0 && data[index + 2] == 1 {
            return data[..index].iter().all(|byte| *byte == 0);
        }
    }
    false
}

// ---------------------------------------------------------------------------
// audio loudness measurement
// ---------------------------------------------------------------------------

/// Measure the loudness of one audio track.
///
/// `--audio-master-check FILE` reads the wave file and measures it through
/// the audio mastering engine: the integrated loudness, the loudness range,
/// the momentary and short-term maxima, the true peak and the sample peak of
/// the track.
pub fn audio_master_check(a: &[String]) -> R<String> {
    let path = first_path(a, "--audio-master-check FILE")?;
    let track = crate::audio_mastering::read_wave(path)?;
    let report = crate::audio_mastering::measure(&track);
    Ok(json!({
        "path": path.display().to_string(),
        "sample_rate": track.sample_rate,
        "channels": track.channels,
        "frames": track.frames(),
        "seconds": report.seconds,
        "loudness": {
            "integrated": report.integrated,
            "range": report.range,
            "max_momentary": report.max_momentary,
            "max_short_term": report.max_short_term,
            "max_true_peak": report.max_true_peak,
            "sample_peak": report.sample_peak,
            "relative_gate": report.relative_gate,
        },
    })
    .to_string())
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
    let queue = crate::batch_queue::BatchQueue::open(&path)?;
    let counts = queue.counts();
    let telemetry = queue.telemetry();
    let items: Vec<Value> = queue.list().iter().map(item_json).collect();
    Ok(json!({
        "path": queue.path().display().to_string(),
        "paused": queue.paused(),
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
// tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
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

    /// The answer of a command as parsed JSON.
    fn ok(result: R<String>) -> Value {
        let text = result.expect("the command succeeds");
        serde_json::from_str(&text).expect("the answer is JSON")
    }

    /// The fault of a command, checked to carry a fragment.
    fn failure(result: R<String>, fragment: &str) {
        let fault = result.expect_err("the command fails");
        assert!(
            fault.contains(fragment),
            "the fault {fault:?} carries {fragment:?}"
        );
    }

    /// A command that fails, for faults whose wording belongs to the engine
    /// rather than to this surface.
    fn fails(result: R<String>) -> String {
        result.expect_err("the command fails")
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
                &[(0x1011, 0x1b, "eng"), (0x1100, 0x81, "eng"), (0x1200, 0x90, "eng")],
                &[(1, 0x1011, 45_000, 45_000)],
            ),
        )
        .expect("clip information");
        std::fs::write(bdmv.join("STREAM").join("00800.m2ts"), vec![0x47u8; 188 * 8])
            .expect("stream");
        dir.to_path_buf()
    }

    // -- drive health ---------------------------------------------------------

    #[test]
    fn the_drive_health_command_measures_a_clean_file() {
        let dir = scratch("drive-health");
        let path = clean_file(&dir, "clean.bin", 150, 100);
        let target = text(&path);

        let answer = ok(drive_health(&[target.clone()]));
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
        let again = ok(drive_health(&[target]));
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

        let answer = ok(drive_health(&[text(&path)]));
        assert_eq!(answer["sectors"], json!(0));
        assert_eq!(answer["size"], json!(0));
        assert_eq!(answer["condition"], json!("sound"));
        assert_eq!(answer["retries"]["reads"], json!(0));
        assert_eq!(answer["retries"]["worst_sector"], json!(null));
        assert_eq!(answer["retries"]["attempts"], json!([]));
        assert_eq!(answer["rate"]["samples"], json!(0));
        assert_eq!(answer["rate"]["slowest"], json!(null));
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn the_drive_health_command_names_its_arguments() {
        failure(drive_health(&[]), "--drive-health FILE");
        let dir = scratch("drive-health-missing");
        failure(drive_health(&[text(&dir.join("gone.bin"))]), "gone.bin");
        std::fs::remove_dir_all(&dir).ok();
    }

    // -- verified delivery ----------------------------------------------------

    #[test]
    fn the_verify_delivery_command_delivers_and_proves_the_copy() {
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
        assert_eq!(answer["destination"], json!(text(&dest.join("renamed.bin"))));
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
        let answer = ok(disc_fingerprint(&[root.clone(), "The Italian Job (2003)".to_string()]));
        let title = &answer["title"];
        assert_eq!(title["kind"], json!("movie"));
        assert_eq!(title["name"], json!("The Italian Job"));
        assert_eq!(title["year"], json!(2003));

        // An episode label gives an episode title.
        let answer = ok(disc_fingerprint(&[root.clone(), "THE SHOW S02E05 PILOT".to_string()]));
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
        failure(disc_fingerprint(&[text(&bare), String::new()]), "VIDEO_TS.IFO");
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
            assert!(!preset["description"].as_str().expect("description").is_empty());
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
            json!([crate::hevc_av1::OBU_SEQUENCE_HEADER, crate::hevc_av1::OBU_METADATA])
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
        failure(
            hevc_av1_inspect(&[text(&empty)]),
            "carries no picture data",
        );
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
        assert_eq!(
            default["path"],
            json!(text(&BatchQueue::default_path()))
        );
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
            "--bdmv-scan",
        ] {
            assert!(fault.contains(command), "the usage names {command}");
        }
        std::fs::remove_dir_all(&dir).ok();
    }
}