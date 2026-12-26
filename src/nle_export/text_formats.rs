//! OpenTimelineIO (`.otio`), ALE metadata table (`.ale`), ASC CDL 1.2 (`.cdl`),
//! and project importers for EDL, XMEML, FCPXML (1.15 and legacy 1.14/1.13/1.12/1.11/1.10/1.9),
//! OTIO, ALE, and CDL.

use std::collections::BTreeMap;
use std::path::Path;

use serde_json::{json, Map, Value};

use crate::timeline_edl::{Rational, Timebase, Timecode};

use super::binary_formats::{
    merge_paired_av_clips, verify_parsed_against_sequence, ParsedClipRecord, ParsedReelRecord,
};
use super::{
    attribute, decode_file_url, escape_text, file_url, parse_frames, parse_non_negative_rational,
    parse_quantity, parse_rate, parse_rational_seconds, parse_timebase, parse_xml,
    picture_reference, rational_seconds, read_edl, tracks, AudioTrack, ColorGrade, Cut, Doc, Mark,
    Retime, RetimePoint, Sequence, Transition,
};

type R<T> = Result<T, String>;

/// Formats a parsed interchange sequence as a canonical JSON payload with both
/// top-level summary fields and a clean re-exportable `"sequence"` request.
pub(crate) fn canonical_sequence_json(
    title: &str,
    timebase: Timebase,
    drop_frame: bool,
    reels: &BTreeMap<String, ParsedReelRecord>,
    clips: &[ParsedClipRecord],
    transitions: &[Transition],
    marks: &[Mark],
) -> R<Value> {
    let mut reels_map = Map::new();
    for (name, r) in reels {
        let tb = Timebase::new(r.source_timebase_fps);
        let start_tc = tb
            .timecode_with(r.start_timecode, r.source_drop_frame)
            .map(|tc| tc.to_text(r.source_drop_frame))
            .unwrap_or_else(|_| "00:00:00:00".to_owned());
        let mut robj = Map::new();
        if let Some(p) = &r.path {
            robj.insert("path".to_owned(), Value::String(p.clone()));
        }
        if r.width > 0 && r.height > 0 {
            robj.insert("width".to_owned(), Value::from(r.width));
            robj.insert("height".to_owned(), Value::from(r.height));
        }
        robj.insert("frame_rate".to_owned(), Value::String(format!("{}", r.frame_rate)));
        robj.insert(
            "timecode_rate".to_owned(),
            Value::String(format!("{}", r.source_timebase_fps)),
        );
        robj.insert("drop_frame".to_owned(), Value::from(r.source_drop_frame));
        if r.start_timecode != 0 {
            robj.insert("start_timecode".to_owned(), Value::String(start_tc));
        }
        robj.insert("duration".to_owned(), Value::String(format!("{}", r.duration)));
        if !r.audio.is_empty() {
            robj.insert(
                "audio".to_owned(),
                Value::Array(
                    r.audio
                        .iter()
                        .map(|a| {
                            let mut ao = Map::new();
                            ao.insert("channels".to_owned(), Value::from(a.channels));
                            ao.insert("sample_rate".to_owned(), Value::from(a.sample_rate));
                            if let Some(bd) = a.bit_depth {
                                ao.insert("bit_depth".to_owned(), Value::from(bd));
                            }
                            Value::Object(ao)
                        })
                        .collect(),
                ),
            );
        }
        reels_map.insert(name.clone(), Value::Object(robj));
    }

    let mut clips_arr = Vec::with_capacity(clips.len());
    for c in clips {
        let reel_rec = reels.get(&c.reel);
        let src_tb = reel_rec
            .map(|r| Timebase::new(r.source_timebase_fps))
            .unwrap_or(timebase);
        let src_df = reel_rec.map(|r| r.source_drop_frame).unwrap_or(drop_frame);
        let fmt_src = |f: i64| -> String {
            src_tb
                .timecode_with(f, src_df)
                .map(|tc| tc.to_text(src_df))
                .unwrap_or_else(|_| "00:00:00:00".to_owned())
        };
        let fmt_seq = |f: i64| -> String {
            timebase
                .timecode_with(f, drop_frame)
                .map(|tc| tc.to_text(drop_frame))
                .unwrap_or_else(|_| "00:00:00:00".to_owned())
        };
        let mut cobj = Map::new();
        cobj.insert("name".to_owned(), Value::String(c.name.clone()));
        cobj.insert("reel".to_owned(), Value::String(c.reel.clone()));
        if let Some(vt) = c.video_track {
            cobj.insert("video_track".to_owned(), Value::from(vt));
        }
        if let Some(at) = c.audio_track {
            cobj.insert("audio_track".to_owned(), Value::from(at));
        }
        if !c.channels.is_empty() {
            cobj.insert(
                "channels".to_owned(),
                Value::Array(c.channels.iter().map(|&ch| Value::from(ch)).collect()),
            );
        }
        cobj.insert("source_in".to_owned(), Value::String(fmt_src(c.source_in)));
        cobj.insert("source_out".to_owned(), Value::String(fmt_src(c.source_out)));
        cobj.insert("record_in".to_owned(), Value::String(fmt_seq(c.record_in)));
        cobj.insert(
            "record_out".to_owned(),
            Value::String(fmt_seq(c.record_out)),
        );
        if c.conform != "real_time" {
            cobj.insert("conform".to_owned(), Value::String(c.conform.clone()));
        }
        if let Some(retime) = &c.retime {
            let mut robj = Map::new();
            if let Some(sp) = retime.constant_speed {
                robj.insert("speed".to_owned(), Value::String(format!("{sp}")));
            }
            robj.insert(
                "frame_sampling".to_owned(),
                Value::String(retime.frame_sampling.clone()),
            );
            robj.insert(
                "preserves_pitch".to_owned(),
                Value::from(retime.preserves_pitch),
            );
            if retime.points.len() > 2 || retime.constant_speed.is_none() {
                robj.insert(
                    "keyframes".to_owned(),
                    Value::Array(
                        retime
                            .points
                            .iter()
                            .map(|p| {
                                json!({
                                    "record_offset": rational_seconds(p.record_offset),
                                    "source_time": rational_seconds(p.source_time),
                                    "interp": p.interp,
                                })
                            })
                            .collect(),
                    ),
                );
            }
            cobj.insert("retime".to_owned(), Value::Object(robj));
        }
        if let Some(cdl) = &c.cdl {
            let mut gobj = Map::new();
            gobj.insert("slope".to_owned(), json!(cdl.slope));
            gobj.insert("offset".to_owned(), json!(cdl.offset));
            gobj.insert("power".to_owned(), json!(cdl.power));
            gobj.insert("saturation".to_owned(), json!(cdl.saturation));
            if let Some(desc) = &cdl.description {
                gobj.insert("description".to_owned(), Value::String(desc.clone()));
            }
            cobj.insert("cdl".to_owned(), Value::Object(gobj));
        }
        if let Some(note) = &c.comment {
            cobj.insert("comment".to_owned(), Value::String(note.clone()));
        }
        clips_arr.push(Value::Object(cobj));
    }

    let transitions_arr: Vec<Value> = transitions
        .iter()
        .map(|t| {
            let at_frames = match t.alignment.as_str() {
                "center" => t.record_in + t.duration / 2,
                "end" => t.record_in + t.duration,
                _ => t.record_in,
            };
            let at_tc = timebase
                .timecode_with(at_frames, drop_frame)
                .map(|tc| tc.to_text(drop_frame))
                .unwrap_or_else(|_| "00:00:00:00".to_owned());
            let dur_tc = timebase
                .timecode_with(t.duration, drop_frame)
                .map(|tc| tc.to_text(drop_frame))
                .unwrap_or_else(|_| "00:00:00:01".to_owned());
            json!({
                "kind": t.kind,
                "track_kind": t.track_kind,
                "track": t.track,
                "at": at_tc,
                "duration": dur_tc,
                "alignment": t.alignment,
            })
        })
        .collect();

    let marks_arr: Vec<Value> = marks
        .iter()
        .map(|m| {
            let mut mobj = Map::new();
            mobj.insert("name".to_owned(), Value::String(m.name.clone()));
            mobj.insert(
                "kind".to_owned(),
                Value::String(if m.chapter { "chapter" } else { "cue" }.to_owned()),
            );
            let at_tc = timebase
                .timecode_with(m.record_in, drop_frame)
                .map(|tc| tc.to_text(drop_frame))
                .unwrap_or_else(|_| "00:00:00:00".to_owned());
            mobj.insert("time".to_owned(), Value::String(at_tc));
            if m.record_out - m.record_in > 1 {
                let dur_tc = timebase
                    .timecode_with(m.record_out - m.record_in, drop_frame)
                    .map(|tc| tc.to_text(drop_frame))
                    .unwrap_or_else(|_| "00:00:00:01".to_owned());
                mobj.insert("duration".to_owned(), Value::String(dur_tc));
            }
            if let Some(note) = &m.comment {
                mobj.insert("comment".to_owned(), Value::String(note.clone()));
            }
            Value::Object(mobj)
        })
        .collect();

    let mut sequence_req = Map::new();
    sequence_req.insert("title".to_owned(), Value::String(title.to_owned()));
    sequence_req.insert(
        "timebase".to_owned(),
        Value::String(format!("{}", timebase.fps())),
    );
    sequence_req.insert("drop_frame".to_owned(), Value::from(drop_frame));
    sequence_req.insert("reels".to_owned(), Value::Object(reels_map.clone()));
    sequence_req.insert("clips".to_owned(), Value::Array(clips_arr.clone()));
    if !transitions_arr.is_empty() {
        sequence_req.insert(
            "transitions".to_owned(),
            Value::Array(transitions_arr.clone()),
        );
    }
    if !marks_arr.is_empty() {
        sequence_req.insert("markers".to_owned(), Value::Array(marks_arr.clone()));
    }

    let linked_reels = reels.values().filter(|r| r.linked).count();
    let offline_reels = reels.len() - linked_reels;
    let mut out = Map::new();
    out.insert("title".to_owned(), Value::String(title.to_owned()));
    out.insert(
        "timebase".to_owned(),
        Value::String(format!("{}", timebase.fps())),
    );
    out.insert("drop_frame".to_owned(), Value::from(drop_frame));
    out.insert("reel_count".to_owned(), Value::from(reels.len()));
    out.insert("linked_reels".to_owned(), Value::from(linked_reels));
    out.insert("offline_reels".to_owned(), Value::from(offline_reels));
    out.insert("clip_count".to_owned(), Value::from(clips.len()));
    out.insert(
        "transition_count".to_owned(),
        Value::from(transitions.len()),
    );
    out.insert("marker_count".to_owned(), Value::from(marks.len()));
    out.insert("reels".to_owned(), Value::Object(reels_map));
    out.insert("clips".to_owned(), Value::Array(clips_arr));
    out.insert("transitions".to_owned(), Value::Array(transitions_arr));
    out.insert("markers".to_owned(), Value::Array(marks_arr));
    out.insert("sequence".to_owned(), Value::Object(sequence_req));
    Ok(Value::Object(out))
}

// ===========================================================================
// 1. OpenTimelineIO (`.otio`)
// ===========================================================================

fn otio_rational_time(frames: i64, rate: Rational) -> Value {
    json!({
        "OTIO_SCHEMA": "RationalTime.1",
        "value": frames as f64,
        "rate": rate.to_f64(),
    })
}

fn otio_time_range(start_frames: i64, duration_frames: i64, rate: Rational) -> Value {
    json!({
        "OTIO_SCHEMA": "TimeRange.1",
        "start_time": otio_rational_time(start_frames, rate),
        "duration": otio_rational_time(duration_frames, rate),
    })
}

pub(crate) fn write_otio(sequence: &Sequence) -> Vec<u8> {
    let seq_fps = sequence.timebase.fps();
    let mut track_objs = Vec::new();

    // Build Video tracks and Audio tracks.
    for is_audio in [false, true] {
        let kind_str = if is_audio { "Audio" } else { "Video" };
        let prefix = if is_audio { "A" } else { "V" };
        for trk_num in tracks(&sequence.cuts, !is_audio) {
            let mut trk_cuts: Vec<&Cut> = sequence
                .cuts
                .iter()
                .filter(|c| {
                    if is_audio {
                        c.audio_track == Some(trk_num)
                    } else {
                        c.video_track == Some(trk_num)
                    }
                })
                .collect();
            trk_cuts.sort_by_key(|c| c.record_in);

            let mut children = Vec::new();
            let mut cursor = sequence.start;
            for cut in trk_cuts {
                if cut.record_in > cursor {
                    children.push(json!({
                        "OTIO_SCHEMA": "Gap.1",
                        "name": "",
                        "source_range": otio_time_range(0, cut.record_in - cursor, seq_fps),
                        "effects": [],
                        "markers": [],
                        "metadata": {},
                    }));
                }
                let reel = &sequence.reels[&cut.reel];
                let media_ref = if let Some(path) = &reel.path {
                    let abs = std::path::absolute(path).unwrap_or_else(|_| path.clone());
                    json!({
                        "OTIO_SCHEMA": "ExternalReference.1",
                        "name": reel.name,
                        "target_url": file_url(&abs),
                        "available_range": otio_time_range(
                            reel.start_timecode,
                            (reel.duration * reel.source_timebase.fps()).floor(),
                            reel.source_timebase.fps(),
                        ),
                        "metadata": {
                            "disc_library": otio_reel_meta(reel),
                        },
                    })
                } else {
                    json!({
                        "OTIO_SCHEMA": "MissingReference.1",
                        "name": reel.name,
                        "available_range": otio_time_range(
                            reel.start_timecode,
                            (reel.duration * reel.source_timebase.fps()).floor(),
                            reel.source_timebase.fps(),
                        ),
                        "metadata": {
                            "disc_library": otio_reel_meta(reel),
                        },
                    })
                };

                let mut effects = Vec::new();
                if let Some(retime) = &cut.retime {
                    if let Some(speed) = retime.constant_speed {
                        effects.push(json!({
                            "OTIO_SCHEMA": "LinearTimeWarp.1",
                            "name": "LinearTimeWarp",
                            "effect_name": "LinearTimeWarp",
                            "time_scalar": speed.to_f64(),
                            "metadata": {
                                "disc_library": {
                                    "constant_speed": format!("{speed}"),
                                    "frame_sampling": retime.frame_sampling,
                                    "preserves_pitch": retime.preserves_pitch,
                                    "points": retime.points.iter().map(|p| json!({
                                        "record_offset": rational_seconds(p.record_offset),
                                        "source_time": rational_seconds(p.source_time),
                                        "interp": p.interp,
                                    })).collect::<Vec<_>>(),
                                }
                            }
                        }));
                    } else {
                        effects.push(json!({
                            "OTIO_SCHEMA": "TimeEffect.1",
                            "name": "VariableTimeWarp",
                            "effect_name": "TimeRemap",
                            "metadata": {
                                "disc_library": {
                                    "frame_sampling": retime.frame_sampling,
                                    "preserves_pitch": retime.preserves_pitch,
                                    "points": retime.points.iter().map(|p| json!({
                                        "record_offset": rational_seconds(p.record_offset),
                                        "source_time": rational_seconds(p.source_time),
                                        "interp": p.interp,
                                    })).collect::<Vec<_>>(),
                                }
                            }
                        }));
                    }
                }

                let mut clip_meta = Map::new();
                clip_meta.insert("reel".to_owned(), Value::String(cut.reel.clone()));
                clip_meta.insert("source_in_frame".to_owned(), Value::from(cut.source_in));
                clip_meta.insert("source_out_frame".to_owned(), Value::from(cut.source_out));
                clip_meta.insert(
                    "source_in_time".to_owned(),
                    Value::String(rational_seconds(cut.source_in_time)),
                );
                clip_meta.insert(
                    "source_out_time".to_owned(),
                    Value::String(rational_seconds(cut.source_out_time)),
                );
                clip_meta.insert("record_in_frame".to_owned(), Value::from(cut.record_in));
                clip_meta.insert("record_out_frame".to_owned(), Value::from(cut.record_out));
                clip_meta.insert("conform".to_owned(), Value::String(cut.conform.clone()));
                if is_audio {
                    clip_meta.insert("channels".to_owned(), json!(sequence.channel_numbers(cut)));
                }
                if let Some(cdl) = &cut.cdl {
                    clip_meta.insert(
                        "cdl".to_owned(),
                        json!({
                            "slope": cdl.slope,
                            "offset": cdl.offset,
                            "power": cdl.power,
                            "saturation": cdl.saturation,
                            "description": cdl.description,
                        }),
                    );
                }
                if let Some(note) = &cut.comment {
                    clip_meta.insert("comment".to_owned(), Value::String(note.clone()));
                }

                children.push(json!({
                    "OTIO_SCHEMA": "Clip.2",
                    "name": cut.name,
                    "source_range": otio_time_range(
                        cut.source_in,
                        cut.source_frames(),
                        reel.source_timebase.fps(),
                    ),
                    "media_reference": media_ref,
                    "effects": effects,
                    "markers": [],
                    "metadata": {
                        "disc_library": Value::Object(clip_meta),
                    },
                }));
                cursor = cut.record_out;
            }
            if cursor < sequence.end {
                children.push(json!({
                    "OTIO_SCHEMA": "Gap.1",
                    "name": "",
                    "source_range": otio_time_range(0, sequence.end - cursor, seq_fps),
                    "effects": [],
                    "markers": [],
                    "metadata": {},
                }));
            }

            let tr_meta: Vec<Value> = sequence
                .transitions
                .iter()
                .filter(|t| t.track_kind == if is_audio { "audio" } else { "video" } && t.track == trk_num)
                .map(|t| {
                    json!({
                        "OTIO_SCHEMA": "Transition.1",
                        "name": t.kind,
                        "transition_type": t.kind,
                        "in_offset": otio_rational_time(t.duration / 2, seq_fps),
                        "out_offset": otio_rational_time(t.duration - t.duration / 2, seq_fps),
                        "metadata": {
                            "disc_library": {
                                "record_in": t.record_in,
                                "duration": t.duration,
                                "alignment": t.alignment,
                            }
                        }
                    })
                })
                .collect();

            track_objs.push(json!({
                "OTIO_SCHEMA": "Track.1",
                "name": format!("{prefix}{trk_num}"),
                "kind": kind_str,
                "children": children,
                "effects": [],
                "markers": [],
                "metadata": {
                    "disc_library": {
                        "track_index": trk_num,
                        "transitions": tr_meta,
                    }
                }
            }));
        }
    }

    let markers: Vec<Value> = sequence
        .marks
        .iter()
        .map(|m| {
            json!({
                "OTIO_SCHEMA": "Marker.2",
                "name": m.name,
                "color": if m.chapter { "GREEN" } else { "BLUE" },
                "marked_range": otio_time_range(
                    m.record_in - sequence.start,
                    m.record_out - m.record_in,
                    seq_fps,
                ),
                "comment": m.comment.clone().unwrap_or_default(),
                "metadata": {
                    "disc_library": {
                        "chapter": m.chapter,
                        "has_comment": m.comment.is_some(),
                    }
                }
            })
        })
        .collect();

    let reels_meta: Map<String, Value> = sequence
        .reels
        .iter()
        .map(|(k, r)| (k.clone(), otio_reel_meta(r)))
        .collect();

    let doc = json!({
        "OTIO_SCHEMA": "Timeline.1",
        "name": sequence.title,
        "global_start_time": otio_rational_time(sequence.start, seq_fps),
        "tracks": {
            "OTIO_SCHEMA": "Stack.1",
            "name": "tracks",
            "children": track_objs,
            "effects": [],
            "markers": markers,
            "metadata": {},
        },
        "metadata": {
            "disc_library": {
                "timebase": format!("{seq_fps}"),
                "drop_frame": sequence.drop_frame,
                "start_frame": sequence.start,
                "end_frame": sequence.end,
                "reels": Value::Object(reels_meta),
            }
        }
    });

    if sequence.pretty {
        let mut s = serde_json::to_string_pretty(&doc).unwrap_or_else(|_| "{}".to_owned());
        s.push('\n');
        s.into_bytes()
    } else {
        let mut s = serde_json::to_string(&doc).unwrap_or_else(|_| "{}".to_owned());
        s.push('\n');
        s.into_bytes()
    }
}

fn otio_reel_meta(reel: &super::Reel) -> Value {
    json!({
        "name": reel.name,
        "width": reel.width,
        "height": reel.height,
        "frame_rate": format!("{}", reel.frame_rate),
        "timecode_rate": format!("{}", reel.source_timebase.fps()),
        "drop_frame": reel.source_drop_frame,
        "start_timecode": reel.start_timecode,
        "duration": format!("{}", reel.duration),
        "linked": reel.is_linked(),
        "container": reel.container,
        "path": reel.path.as_ref().map(|p| std::path::absolute(p).unwrap_or_else(|_| p.clone()).display().to_string()),
        "audio": reel.audio.iter().map(|a| json!({
            "channels": a.channels,
            "sample_rate": a.sample_rate,
            "bit_depth": a.bit_depth,
        })).collect::<Vec<_>>(),
    })
}

fn parse_otio(
    text: &str,
) -> R<(
    String,
    Rational,
    bool,
    i64,
    i64,
    BTreeMap<String, ParsedReelRecord>,
    Vec<ParsedClipRecord>,
    Vec<Transition>,
    Vec<Mark>,
)> {
    let v: Value = serde_json::from_str(text).map_err(|e| format!("invalid OTIO JSON: {e}"))?;
    if v["OTIO_SCHEMA"] != "Timeline.1" {
        return Err("OTIO document root is not Timeline.1".to_owned());
    }
    let title = v["name"].as_str().unwrap_or("Sequence").to_owned();
    let dl = &v["metadata"]["disc_library"];
    let fps = if let Some(tb) = dl["timebase"].as_str() {
        parse_rate(tb)?
    } else if let Some(rate) = v["global_start_time"]["rate"].as_f64() {
        parse_rate(&format!("{rate:.6}"))?
    } else {
        Rational::new(30000, 1001)
    };
    let drop_frame = dl["drop_frame"].as_bool().unwrap_or(false);
    let start = dl["start_frame"]
        .as_i64()
        .or_else(|| v["global_start_time"]["value"].as_f64().map(|f| f.round() as i64))
        .unwrap_or(0);

    let mut reels = BTreeMap::new();
    if let Some(rmap) = dl["reels"].as_object() {
        for (name, rv) in rmap {
            reels.insert(name.clone(), parsed_reel_from_otio_meta(name, rv)?);
        }
    }

    let mut raw_clips = Vec::new();
    let mut transitions = Vec::new();
    let tracks_node = &v["tracks"];
    if tracks_node["OTIO_SCHEMA"] != "Stack.1" {
        return Err("OTIO tracks element is not Stack.1".to_owned());
    }
    let mut max_end = start;
    for (ti, trk) in tracks_node["children"]
        .as_array()
        .ok_or("OTIO Stack missing children")?
        .iter()
        .enumerate()
    {
        if trk["OTIO_SCHEMA"] != "Track.1" {
            continue;
        }
        let kind = trk["kind"].as_str().unwrap_or("Video");
        let is_audio = kind.eq_ignore_ascii_case("audio");
        let track_index = trk["metadata"]["disc_library"]["track_index"]
            .as_u64()
            .map(|n| n as u32)
            .unwrap_or((ti + 1) as u32);
        let mut cursor = start;

        for child in trk["children"].as_array().into_iter().flatten() {
            let schema = child["OTIO_SCHEMA"].as_str().unwrap_or("");
            if schema == "Gap.1" {
                let dur = child["source_range"]["duration"]["value"]
                    .as_f64()
                    .or_else(|| child["duration"]["value"].as_f64())
                    .unwrap_or(0.0)
                    .round() as i64;
                cursor += dur;
                continue;
            }
            if schema != "Clip.2" && schema != "Clip.1" {
                continue;
            }
            let cname = child["name"].as_str().unwrap_or("Clip").to_owned();
            let cmeta = &child["metadata"]["disc_library"];
            let mref = &child["media_reference"];
            let reel_name = cmeta["reel"]
                .as_str()
                .or_else(|| mref["name"].as_str())
                .unwrap_or("REEL")
                .to_owned();

            if !reels.contains_key(&reel_name) {
                if let Some(rm) = mref["metadata"]["disc_library"].as_object() {
                    reels.insert(
                        reel_name.clone(),
                        parsed_reel_from_otio_meta(&reel_name, &Value::Object(rm.clone()))?,
                    );
                } else {
                    let target_url = mref["target_url"].as_str();
                    let linked = mref["OTIO_SCHEMA"] == "ExternalReference.1" && target_url.is_some();
                    let path = match target_url {
                        Some(u) if u.starts_with("file://") => Some(decode_file_url(u)?),
                        Some(u) => Some(u.to_owned()),
                        None => None,
                    };
                    let src_rate = child["source_range"]["duration"]["rate"]
                        .as_f64()
                        .and_then(|r| parse_rate(&format!("{r:.6}")).ok())
                        .unwrap_or(fps);
                    let avail_frames = mref["available_range"]["duration"]["value"]
                        .as_f64()
                        .unwrap_or(1000.0);
                    let dur_sec = Rational::from_int(avail_frames.round() as i64)
                        .checked_div(&src_rate)
                        .unwrap_or_else(|| Rational::from_int(60));
                    reels.insert(
                        reel_name.clone(),
                        ParsedReelRecord {
                            path,
                            linked,
                            width: 1920,
                            height: 1080,
                            frame_rate: src_rate,
                            source_timebase_fps: src_rate,
                            source_drop_frame: false,
                            start_timecode: 0,
                            duration: dur_sec,
                            audio: if is_audio {
                                vec![AudioTrack {
                                    channels: 2,
                                    sample_rate: 48000,
                                    bit_depth: None,
                                }]
                            } else {
                                Vec::new()
                            },
                        },
                    );
                }
            }

            let reel_rec = &reels[&reel_name];
            let src_fd = Timebase::new(reel_rec.source_timebase_fps).frame_duration();
            let source_in = cmeta["source_in_frame"]
                .as_i64()
                .or_else(|| {
                    child["source_range"]["start_time"]["value"]
                        .as_f64()
                        .map(|f| f.round() as i64)
                })
                .unwrap_or(0);
            let source_out = cmeta["source_out_frame"]
                .as_i64()
                .or_else(|| {
                    child["source_range"]["duration"]["value"]
                        .as_f64()
                        .map(|f| source_in + f.round() as i64)
                })
                .unwrap_or(source_in + 1);
            let source_in_time = cmeta["source_in_time"]
                .as_str()
                .and_then(|s| parse_rational_seconds(s).ok())
                .unwrap_or_else(|| Rational::from_int(source_in) * src_fd);
            let source_out_time = cmeta["source_out_time"]
                .as_str()
                .and_then(|s| parse_rational_seconds(s).ok())
                .unwrap_or_else(|| Rational::from_int(source_out) * src_fd);

            let mut retime = None;
            let mut time_scalar: Option<f64> = None;
            for eff in child["effects"].as_array().into_iter().flatten() {
                let es = eff["OTIO_SCHEMA"].as_str().unwrap_or("");
                if es == "LinearTimeWarp.1" || es == "TimeEffect.1" {
                    time_scalar = eff["time_scalar"].as_f64();
                    let edl = &eff["metadata"]["disc_library"];
                    if let Some(pts_arr) = edl["points"].as_array() {
                        let mut points = Vec::new();
                        for pt in pts_arr {
                            if let (Some(ro), Some(st)) =
                                (pt["record_offset"].as_str(), pt["source_time"].as_str())
                            {
                                points.push(RetimePoint {
                                    record_offset: parse_rational_seconds(ro)?,
                                    source_time: parse_rational_seconds(st)?,
                                    interp: pt["interp"].as_str().unwrap_or("linear").to_owned(),
                                });
                            }
                        }
                        if points.len() >= 2 {
                            let constant_speed = edl["constant_speed"]
                                .as_str()
                                .and_then(|s| parse_rate(s).ok());
                            retime = Some(Retime {
                                constant_speed,
                                frame_sampling: edl["frame_sampling"]
                                    .as_str()
                                    .unwrap_or("floor")
                                    .to_owned(),
                                preserves_pitch: edl["preserves_pitch"].as_bool().unwrap_or(true),
                                points,
                            });
                        }
                    }
                }
            }

            let record_in = cmeta["record_in_frame"].as_i64().unwrap_or(cursor);
            let record_out = cmeta["record_out_frame"].as_i64().unwrap_or_else(|| {
                let src_dur_sec = (source_out_time - source_in_time).to_f64();
                let scalar = time_scalar.filter(|&s| s > 0.0).unwrap_or(1.0);
                let rec_frames = ((src_dur_sec / scalar) * fps.to_f64()).round().max(1.0) as i64;
                record_in + rec_frames
            });
            cursor = record_out;
            if record_out > max_end {
                max_end = record_out;
            }
            let channels: Vec<u32> = cmeta["channels"]
                .as_array()
                .map(|a| a.iter().filter_map(|v| v.as_u64().map(|n| n as u32)).collect())
                .unwrap_or_default();
            let conform = cmeta["conform"].as_str().unwrap_or("real_time").to_owned();
            let cdl = cmeta.get("cdl").and_then(|gv| {
                if !gv.is_object() {
                    return None;
                }
                let arr = |k: &str, d: [f64; 3]| -> [f64; 3] {
                    gv[k].as_array()
                        .filter(|a| a.len() == 3)
                        .map(|a| {
                            [
                                a[0].as_f64().unwrap_or(d[0]),
                                a[1].as_f64().unwrap_or(d[1]),
                                a[2].as_f64().unwrap_or(d[2]),
                            ]
                        })
                        .unwrap_or(d)
                };
                Some(ColorGrade {
                    slope: arr("slope", [1.0, 1.0, 1.0]),
                    offset: arr("offset", [0.0, 0.0, 0.0]),
                    power: arr("power", [1.0, 1.0, 1.0]),
                    saturation: gv["saturation"].as_f64().unwrap_or(1.0),
                    description: gv["description"].as_str().map(str::to_owned),
                })
            });
            let comment = cmeta["comment"].as_str().map(str::to_owned);
            raw_clips.push(ParsedClipRecord {
                name: cname,
                reel: reel_name,
                video_track: if is_audio { None } else { Some(track_index) },
                audio_track: if is_audio { Some(track_index) } else { None },
                channels,
                source_in,
                source_out,
                source_in_time,
                source_out_time,
                record_in,
                record_out,
                retime,
                conform,
                cdl,
                comment,
            });
        }

        for tr in trk["metadata"]["disc_library"]["transitions"]
            .as_array()
            .into_iter()
            .flatten()
        {
            let td = &tr["metadata"]["disc_library"];
            transitions.push(Transition {
                kind: tr["transition_type"]
                    .as_str()
                    .unwrap_or("cross_dissolve")
                    .to_owned(),
                track_kind: if is_audio { "audio" } else { "video" }.to_owned(),
                track: track_index,
                record_in: td["record_in"].as_i64().unwrap_or(start),
                duration: td["duration"].as_i64().unwrap_or(1),
                alignment: td["alignment"].as_str().unwrap_or("center").to_owned(),
            });
        }
    }

    let mut marks = Vec::new();
    for m in tracks_node["markers"].as_array().into_iter().flatten() {
        let mname = m["name"].as_str().unwrap_or("").to_owned();
        let start_off = m["marked_range"]["start_time"]["value"]
            .as_f64()
            .unwrap_or(0.0)
            .round() as i64;
        let dur = m["marked_range"]["duration"]["value"]
            .as_f64()
            .unwrap_or(1.0)
            .round()
            .max(1.0) as i64;
        let md = &m["metadata"]["disc_library"];
        let chapter = md["chapter"]
            .as_bool()
            .unwrap_or_else(|| m["color"].as_str() == Some("GREEN"));
        let has_comment = md["has_comment"].as_bool();
        let comment = match (has_comment, m["comment"].as_str()) {
            (Some(false), _) => None,
            (Some(true), Some(s)) => Some(s.to_owned()),
            (None, Some(s)) if !s.is_empty() => Some(s.to_owned()),
            _ => None,
        };
        marks.push(Mark {
            name: mname,
            chapter,
            record_in: start + start_off,
            record_out: start + start_off + dur,
            comment,
        });
    }

    let end = dl["end_frame"].as_i64().unwrap_or(max_end);
    let clips = merge_paired_av_clips(raw_clips);
    Ok((
        title,
        fps,
        drop_frame,
        start,
        end - start,
        reels,
        clips,
        transitions,
        marks,
    ))
}

fn parsed_reel_from_otio_meta(_name: &str, rv: &Value) -> R<ParsedReelRecord> {
    let frame_rate = parse_rate(rv["frame_rate"].as_str().unwrap_or("30000/1001"))?;
    let source_tb = match rv["timecode_rate"].as_str() {
        Some(s) => parse_rate(s)?,
        None => frame_rate,
    };
    let duration = parse_quantity(rv["duration"].as_str().unwrap_or("60"), false)?;
    let linked = rv["linked"].as_bool().unwrap_or(false);
    let path = if linked {
        rv["path"].as_str().map(str::to_owned)
    } else {
        None
    };
    let mut audio = Vec::new();
    for a in rv["audio"].as_array().into_iter().flatten() {
        if let (Some(ch), Some(sr)) = (a["channels"].as_u64(), a["sample_rate"].as_u64()) {
            audio.push(AudioTrack {
                channels: ch as u32,
                sample_rate: sr as u32,
                bit_depth: a["bit_depth"].as_u64().map(|b| b as u32),
            });
        }
    }
    Ok(ParsedReelRecord {
        path,
        linked,
        width: rv["width"].as_u64().unwrap_or(0) as u32,
        height: rv["height"].as_u64().unwrap_or(0) as u32,
        frame_rate,
        source_timebase_fps: source_tb,
        source_drop_frame: rv["drop_frame"].as_bool().unwrap_or(false),
        start_timecode: rv["start_timecode"].as_i64().unwrap_or(0),
        duration,
        audio,
    })
}

pub(crate) fn verify_otio(sequence: &Sequence, text: &str) -> R<()> {
    let (title, fps, drop_frame, start, dur, reels, clips, transitions, marks) = parse_otio(text)?;
    verify_parsed_against_sequence(
        "OTIO",
        sequence,
        &title,
        fps,
        drop_frame,
        start,
        dur,
        &reels,
        &clips,
        &transitions,
        &marks,
    )
}

pub(crate) fn import_otio(bytes: &[u8]) -> R<Value> {
    let text = std::str::from_utf8(bytes).map_err(|e| format!("OTIO is not UTF-8: {e}"))?;
    let (title, fps, drop_frame, _start, _dur, reels, clips, transitions, marks) = parse_otio(text)?;
    canonical_sequence_json(
        &title,
        Timebase::new(fps),
        drop_frame,
        &reels,
        &clips,
        &transitions,
        &marks,
    )
}

// ===========================================================================
// 2. ALE Metadata Table (`.ale`)
// ===========================================================================

const ALE_COLUMNS: [&str; 19] = [
    "Name",
    "Tape",
    "Start",
    "End",
    "Duration",
    "Record In",
    "Record Out",
    "Tracks",
    "Video Track",
    "Audio Track",
    "Channels",
    "FPS",
    "Source FPS",
    "Speed",
    "Resolution",
    "Audio SR",
    "Source Path",
    "Media Status",
    "ASC_SOP",
];

fn ale_sanitize(s: &str) -> String {
    s.replace(['\t', '\r', '\n'], " ")
}

pub(crate) fn write_ale(sequence: &Sequence) -> Vec<u8> {
    let reference = picture_reference(sequence).or_else(|| sequence.reels.values().next());
    let video_fmt = reference
        .map(|r| format!("{}x{}", r.width, r.height))
        .unwrap_or_else(|| "1080".to_owned());
    let audio_fmt = reference
        .and_then(|r| r.audio.first())
        .map(|a| format!("{}kHz", a.sample_rate / 1000))
        .unwrap_or_else(|| "48kHz".to_owned());

    let mut out = String::new();
    out.push_str("Heading\n");
    out.push_str("FIELD_DELIM\tTABS\n");
    out.push_str(&format!("TITLE\t{}\n", ale_sanitize(&sequence.title)));
    out.push_str(&format!("VIDEO_FORMAT\t{video_fmt}\n"));
    out.push_str(&format!("AUDIO_FORMAT\t{audio_fmt}\n"));
    out.push_str(&format!("FPS\t{}\n", sequence.timebase.fps()));
    out.push_str(&format!(
        "DROP_FRAME\t{}\n",
        if sequence.drop_frame { "TRUE" } else { "FALSE" }
    ));
    out.push('\n');
    out.push_str("Column\n");
    out.push_str(&ALE_COLUMNS.join("\t"));
    out.push_str("\tASC_SAT\tComments\n");
    out.push_str("Data\n");

    for cut in &sequence.cuts {
        let reel = &sequence.reels[&cut.reel];
        let mut tracks_str = String::new();
        if cut.video_track.is_some() {
            tracks_str.push('V');
        }
        if cut.audio_track.is_some() {
            for ch in sequence.channel_numbers(cut) {
                tracks_str.push_str(&format!("A{ch}"));
            }
        }
        let speed_str = match &cut.retime {
            Some(rt) => match rt.constant_speed {
                Some(sp) => format!("{sp}"),
                None => "VARIABLE".to_owned(),
            },
            None => "1".to_owned(),
        };
        let audio_sr = reel
            .audio
            .first()
            .map(|a| format!("{}/{}", a.channels, a.sample_rate))
            .unwrap_or_default();
        let src_path = match &reel.path {
            Some(p) => std::path::absolute(p)
                .unwrap_or_else(|_| p.clone())
                .display()
                .to_string(),
            None => String::new(),
        };
        let status = if reel.is_linked() { "linked" } else { "offline" };
        let cdl = cut.cdl.clone().unwrap_or_default();
        let sop = format!(
            "({:.6} {:.6} {:.6})({:.6} {:.6} {:.6})({:.6} {:.6} {:.6})",
            cdl.slope[0],
            cdl.slope[1],
            cdl.slope[2],
            cdl.offset[0],
            cdl.offset[1],
            cdl.offset[2],
            cdl.power[0],
            cdl.power[1],
            cdl.power[2],
        );
        let sat = format!("{:.6}", cdl.saturation);
        let cols = [
            ale_sanitize(&cut.name),
            ale_sanitize(&cut.reel),
            reel.clock(cut.source_in),
            reel.clock(cut.source_out),
            reel.clock(cut.source_frames()),
            sequence.clock(cut.record_in),
            sequence.clock(cut.record_out),
            tracks_str,
            cut.video_track.map(|v| v.to_string()).unwrap_or_default(),
            cut.audio_track.map(|a| a.to_string()).unwrap_or_default(),
            sequence
                .channel_numbers(cut)
                .iter()
                .map(|c| c.to_string())
                .collect::<Vec<_>>()
                .join(","),
            format!("{}", sequence.timebase.fps()),
            format!("{}", reel.source_timebase.fps()),
            speed_str,
            format!("{}x{}", reel.width, reel.height),
            audio_sr,
            ale_sanitize(&src_path),
            status.to_owned(),
            sop,
            sat,
            ale_sanitize(cut.comment.as_deref().unwrap_or("")),
        ];
        out.push_str(&cols.join("\t"));
        out.push('\n');
    }
    out.into_bytes()
}

struct ParsedAle {
    title: String,
    fps: Rational,
    drop_frame: bool,
    columns: Vec<String>,
    rows: Vec<BTreeMap<String, String>>,
}

fn parse_ale(text: &str, fallback_tb: Option<&str>) -> R<ParsedAle> {
    let mut section = "";
    let mut heading: BTreeMap<String, String> = BTreeMap::new();
    let mut columns: Vec<String> = Vec::new();
    let mut rows: Vec<BTreeMap<String, String>> = Vec::new();

    for (line_no, raw_line) in text.lines().enumerate() {
        let line = raw_line.trim_end_matches('\r');
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        match trimmed {
            "Heading" => {
                section = "Heading";
                continue;
            }
            "Column" => {
                section = "Column";
                continue;
            }
            "Data" => {
                section = "Data";
                continue;
            }
            _ => {}
        }
        match section {
            "Heading" => {
                if let Some((k, v)) = line.split_once('\t') {
                    heading.insert(k.trim().to_owned(), v.trim().to_owned());
                } else if let Some((k, v)) = line.split_once(' ') {
                    heading.insert(k.trim().to_owned(), v.trim().to_owned());
                }
            }
            "Column" => {
                if columns.is_empty() {
                    columns = line.split('\t').map(|s| s.trim().to_owned()).collect();
                }
            }
            "Data" => {
                if columns.is_empty() {
                    return Err("ALE Data section appeared before Column header".to_owned());
                }
                let cells: Vec<&str> = line.split('\t').collect();
                if cells.len() != columns.len() {
                    return Err(format!(
                        "ALE line {} carries {} tab columns, expected {}",
                        line_no + 1,
                        cells.len(),
                        columns.len()
                    ));
                }
                let mut row = BTreeMap::new();
                for (k, v) in columns.iter().zip(cells.iter()) {
                    row.insert(k.clone(), (*v).trim().to_owned());
                }
                rows.push(row);
            }
            _ => return Err(format!("ALE line {} appears before Heading", line_no + 1)),
        }
    }
    if columns.is_empty() {
        return Err("ALE file carries no Column section".to_owned());
    }
    if heading.get("FIELD_DELIM").map(String::as_str) != Some("TABS") {
        return Err("ALE Heading must declare FIELD_DELIM TABS".to_owned());
    }
    let fps_text = heading
        .get("FPS")
        .map(String::as_str)
        .or(fallback_tb)
        .unwrap_or("30000/1001");
    let fps = parse_rate(fps_text)?;
    let drop_frame = heading.get("DROP_FRAME").is_some_and(|v| v == "TRUE");
    let title = heading
        .get("TITLE")
        .cloned()
        .unwrap_or_else(|| "ALE Import".to_owned());
    Ok(ParsedAle {
        title,
        fps,
        drop_frame,
        columns,
        rows,
    })
}

pub(crate) fn verify_ale(sequence: &Sequence, text: &str) -> R<()> {
    let parsed = parse_ale(text, None)?;
    if parsed.title != sequence.title {
        return Err(format!("ALE title {:?} != {:?}", parsed.title, sequence.title));
    }
    if parsed.fps != sequence.timebase.fps() || parsed.drop_frame != sequence.drop_frame {
        return Err("ALE sequence rate or drop_frame mismatch".to_owned());
    }
    if parsed.rows.len() != sequence.cuts.len() {
        return Err(format!(
            "ALE row count {} != {}",
            parsed.rows.len(),
            sequence.cuts.len()
        ));
    }
    for (row, cut) in parsed.rows.iter().zip(sequence.cuts.iter()) {
        let reel = &sequence.reels[&cut.reel];
        if row.get("Name").map(String::as_str) != Some(cut.name.as_str())
            || row.get("Tape").map(String::as_str) != Some(cut.reel.as_str())
            || row.get("Start").map(String::as_str) != Some(reel.clock(cut.source_in).as_str())
            || row.get("End").map(String::as_str) != Some(reel.clock(cut.source_out).as_str())
            || row.get("Record In").map(String::as_str)
                != Some(sequence.clock(cut.record_in).as_str())
            || row.get("Record Out").map(String::as_str)
                != Some(sequence.clock(cut.record_out).as_str())
            || row.get("Source FPS").map(String::as_str)
                != Some(format!("{}", reel.source_timebase.fps()).as_str())
            || row.get("Media Status").map(String::as_str)
                != Some(if reel.is_linked() { "linked" } else { "offline" })
        {
            return Err(format!("ALE row mismatch for cut {:?}", cut.name));
        }
    }
    Ok(())
}

pub(crate) fn import_ale(bytes: &[u8], fallback_tb: Option<&str>) -> R<Value> {
    let text = std::str::from_utf8(bytes).map_err(|e| format!("ALE is not UTF-8: {e}"))?;
    let parsed = parse_ale(text, fallback_tb)?;
    let seq_tb = Timebase::new(parsed.fps);
    let mut reels: BTreeMap<String, ParsedReelRecord> = BTreeMap::new();
    let mut clips = Vec::new();
    let mut cursor = 0i64;

    for row in &parsed.rows {
        let name = row.get("Name").cloned().unwrap_or_else(|| "Clip".to_owned());
        let tape = row
            .get("Tape")
            .filter(|s| !s.is_empty())
            .cloned()
            .unwrap_or_else(|| "AX".to_owned());
        let src_fps = row
            .get("Source FPS")
            .filter(|s| !s.is_empty())
            .map(|s| parse_rate(s))
            .transpose()?
            .unwrap_or(parsed.fps);
        let src_tb = Timebase::new(src_fps);
        let start_str = row.get("Start").ok_or("ALE row missing Start")?;
        let end_str = row.get("End").ok_or("ALE row missing End")?;
        let src_df = (start_str.contains(';') || end_str.contains(';')) && src_tb.drop_frame();
        let source_in = src_tb
            .index_with(Timecode::parse(start_str).map_err(|e| e.to_string())?, src_df)
            .map_err(|e| e.to_string())?;
        let source_out = src_tb
            .index_with(Timecode::parse(end_str).map_err(|e| e.to_string())?, src_df)
            .map_err(|e| e.to_string())?;
        let src_in_time = Rational::from_int(source_in) * src_tb.frame_duration();
        let src_out_time = Rational::from_int(source_out) * src_tb.frame_duration();

        let (record_in, record_out) =
            match (row.get("Record In").filter(|s| !s.is_empty()), row.get("Record Out").filter(|s| !s.is_empty())) {
                (Some(ri), Some(ro)) => (
                    seq_tb
                        .index_with(Timecode::parse(ri).map_err(|e| e.to_string())?, parsed.drop_frame)
                        .map_err(|e| e.to_string())?,
                    seq_tb
                        .index_with(Timecode::parse(ro).map_err(|e| e.to_string())?, parsed.drop_frame)
                        .map_err(|e| e.to_string())?,
                ),
                _ => {
                    let dur_f = ((src_out_time - src_in_time) * parsed.fps).round().max(1);
                    let ri = cursor;
                    cursor += dur_f;
                    (ri, cursor)
                }
            };

        let video_track = row
            .get("Video Track")
            .and_then(|s| s.parse::<u32>().ok())
            .or_else(|| {
                if row.get("Tracks").is_none_or(|t| t.is_empty() || t.contains('V')) {
                    Some(1)
                } else {
                    None
                }
            });
        let audio_track = row.get("Audio Track").and_then(|s| s.parse::<u32>().ok());
        let channels: Vec<u32> = row
            .get("Channels")
            .map(|s| {
                s.split(',')
                    .filter_map(|p| p.trim().parse::<u32>().ok())
                    .collect()
            })
            .unwrap_or_default();

        let (width, height) = row
            .get("Resolution")
            .and_then(|s| s.split_once('x'))
            .and_then(|(w, h)| Some((w.parse::<u32>().ok()?, h.parse::<u32>().ok()?)))
            .unwrap_or((1920, 1080));
        let mut audio = Vec::new();
        if let Some(sr_pair) = row.get("Audio SR").and_then(|s| s.split_once('/')) {
            if let (Ok(ch), Ok(sr)) = (sr_pair.0.parse::<u32>(), sr_pair.1.parse::<u32>()) {
                audio.push(AudioTrack {
                    channels: ch,
                    sample_rate: sr,
                    bit_depth: None,
                });
            }
        }
        let path_str = row.get("Source Path").filter(|s| !s.is_empty()).cloned();
        let linked = row.get("Media Status").map(String::as_str) == Some("linked") && path_str.is_some();

        let entry = reels.entry(tape.clone()).or_insert_with(|| ParsedReelRecord {
            path: if linked { path_str.clone() } else { None },
            linked,
            width,
            height,
            frame_rate: src_fps,
            source_timebase_fps: src_fps,
            source_drop_frame: src_df,
            start_timecode: 0,
            duration: src_out_time.max(Rational::from_int(1)),
            audio,
        });
        if src_out_time > entry.duration {
            entry.duration = src_out_time;
        }

        let rec_span = Rational::from_int(record_out - record_in) * seq_tb.frame_duration();
        let retime = if (src_out_time - src_in_time) != rec_span {
            Some(Retime {
                constant_speed: (src_out_time - src_in_time).checked_div(&rec_span),
                frame_sampling: "floor".to_owned(),
                preserves_pitch: true,
                points: vec![
                    RetimePoint {
                        record_offset: Rational::from_int(0),
                        source_time: src_in_time,
                        interp: "linear".to_owned(),
                    },
                    RetimePoint {
                        record_offset: rec_span,
                        source_time: src_out_time,
                        interp: "linear".to_owned(),
                    },
                ],
            })
        } else {
            None
        };

        let cdl = parse_ale_cdl(
            row.get("ASC_SOP").map(String::as_str),
            row.get("ASC_SAT").map(String::as_str),
        );
        let comment = row.get("Comments").filter(|s| !s.is_empty()).cloned();
        clips.push(ParsedClipRecord {
            name,
            reel: tape,
            video_track,
            audio_track,
            channels,
            source_in,
            source_out,
            source_in_time: src_in_time,
            source_out_time: src_out_time,
            record_in,
            record_out,
            retime,
            conform: "real_time".to_owned(),
            cdl,
            comment,
        });
    }

    let _ = parsed.columns;
    canonical_sequence_json(
        &parsed.title,
        seq_tb,
        parsed.drop_frame,
        &reels,
        &clips,
        &[],
        &[],
    )
}

fn parse_ale_cdl(sop: Option<&str>, sat: Option<&str>) -> Option<ColorGrade> {
    let sop = sop?.trim();
    if sop.is_empty() {
        return None;
    }
    let groups: Vec<&str> = sop
        .split(')')
        .filter_map(|g| g.trim().strip_prefix('('))
        .collect();
    if groups.len() != 3 {
        return None;
    }
    let slope = parse_cdl_triplet(groups[0]).ok()?;
    let offset = parse_cdl_triplet(groups[1]).ok()?;
    let power = parse_cdl_triplet(groups[2]).ok()?;
    let saturation = sat
        .and_then(|s| s.trim().parse::<f64>().ok())
        .unwrap_or(1.0);
    let g = ColorGrade {
        slope,
        offset,
        power,
        saturation,
        description: None,
    };
    if g == ColorGrade::default() {
        None
    } else {
        Some(g)
    }
}

// ===========================================================================
// 3. ASC CDL 1.2 XML (`.cdl`)
// ===========================================================================

pub(crate) fn parse_cdl_triplet(text: &str) -> R<[f64; 3]> {
    let nums: Vec<f64> = text
        .split_whitespace()
        .map(|s| s.parse::<f64>().map_err(|_| format!("invalid CDL value {s:?}")))
        .collect::<R<Vec<_>>>()?;
    if nums.len() != 3 || nums.iter().any(|v| !v.is_finite()) {
        return Err(format!("expected 3 finite CDL numbers, got {text:?}"));
    }
    Ok([nums[0], nums[1], nums[2]])
}

pub(crate) fn write_cdl(sequence: &Sequence) -> Vec<u8> {
    let mut doc = Doc::new(sequence.pretty);
    doc.line(0, r#"<?xml version="1.0" encoding="UTF-8"?>"#);
    doc.line(0, r#"<ColorDecisionList xmlns="urn:ASC:CDL:v1.2">"#);
    doc.line(
        1,
        &format!("<Description>{}</Description>", escape_text(&sequence.title)),
    );
    for (idx, cut) in sequence.cuts.iter().enumerate() {
        let reel = &sequence.reels[&cut.reel];
        let cdl = cut.cdl.clone().unwrap_or_default();
        doc.line(1, "<ColorDecision>");
        let mut cc = String::from("<ColorCorrection");
        attribute(&mut cc, "id", &format!("{}-{}", cut.name, idx + 1));
        doc.line(2, &format!("{cc}>"));
        doc.line(
            3,
            &format!(
                "<Description>reel={} source={}..{} record={}..{}</Description>",
                escape_text(&cut.reel),
                escape_text(&reel.clock(cut.source_in)),
                escape_text(&reel.clock(cut.source_out)),
                escape_text(&sequence.clock(cut.record_in)),
                escape_text(&sequence.clock(cut.record_out)),
            ),
        );
        doc.line(3, "<SOPNode>");
        if let Some(note) = &cdl.description {
            doc.line(4, &format!("<Description>{}</Description>", escape_text(note)));
        }
        doc.line(
            4,
            &format!(
                "<Slope>{:.6} {:.6} {:.6}</Slope>",
                cdl.slope[0], cdl.slope[1], cdl.slope[2]
            ),
        );
        doc.line(
            4,
            &format!(
                "<Offset>{:.6} {:.6} {:.6}</Offset>",
                cdl.offset[0], cdl.offset[1], cdl.offset[2]
            ),
        );
        doc.line(
            4,
            &format!(
                "<Power>{:.6} {:.6} {:.6}</Power>",
                cdl.power[0], cdl.power[1], cdl.power[2]
            ),
        );
        doc.line(3, "</SOPNode>");
        doc.line(3, "<SatNode>");
        doc.line(
            4,
            &format!("<Saturation>{:.6}</Saturation>", cdl.saturation),
        );
        doc.line(3, "</SatNode>");
        doc.line(2, "</ColorCorrection>");
        doc.line(1, "</ColorDecision>");
    }
    doc.line(0, "</ColorDecisionList>");
    doc.finish()
}

pub(crate) fn verify_cdl(sequence: &Sequence, text: &str) -> R<()> {
    let root = parse_xml(text)?;
    if root.name != "ColorDecisionList" {
        return Err(format!("CDL root is {:?}, not ColorDecisionList", root.name));
    }
    if root.attribute("xmlns") != Some("urn:ASC:CDL:v1.2") {
        return Err("CDL document missing urn:ASC:CDL:v1.2 namespace".to_owned());
    }
    let decisions = root.children_of("ColorDecision");
    if decisions.len() != sequence.cuts.len() {
        return Err(format!(
            "CDL decision count {} != {}",
            decisions.len(),
            sequence.cuts.len()
        ));
    }
    for (idx, (dec, cut)) in decisions.iter().zip(sequence.cuts.iter()).enumerate() {
        let cc = dec
            .child("ColorCorrection")
            .ok_or("ColorDecision missing ColorCorrection")?;
        let want_id = format!("{}-{}", cut.name, idx + 1);
        if cc.attribute("id") != Some(want_id.as_str()) {
            return Err(format!("CDL ColorCorrection id mismatch at {}", idx + 1));
        }
        let sop = cc.child("SOPNode").ok_or("ColorCorrection missing SOPNode")?;
        let sat = cc.child("SatNode").ok_or("ColorCorrection missing SatNode")?;
        let got_slope = parse_cdl_triplet(sop.child_text("Slope").ok_or("missing Slope")?)?;
        let got_offset = parse_cdl_triplet(sop.child_text("Offset").ok_or("missing Offset")?)?;
        let got_power = parse_cdl_triplet(sop.child_text("Power").ok_or("missing Power")?)?;
        let got_sat: f64 = sat
            .child_text("Saturation")
            .and_then(|s| s.trim().parse().ok())
            .ok_or("missing Saturation")?;
        let want = cut.cdl.clone().unwrap_or_default();
        let approx = |a: f64, b: f64| (a - b).abs() < 1e-4;
        if !(0..3).all(|i| {
            approx(got_slope[i], want.slope[i])
                && approx(got_offset[i], want.offset[i])
                && approx(got_power[i], want.power[i])
        }) || !approx(got_sat, want.saturation)
        {
            return Err(format!("CDL values mismatch for cut {:?}", cut.name));
        }
    }
    Ok(())
}

pub(crate) fn import_cdl(bytes: &[u8]) -> R<Value> {
    let text = std::str::from_utf8(bytes).map_err(|e| format!("CDL is not UTF-8: {e}"))?;
    let root = parse_xml(text)?;
    if root.name != "ColorDecisionList" {
        return Err("file is not an ASC CDL ColorDecisionList".to_owned());
    }
    let title = root
        .child_text("Description")
        .unwrap_or("Color Decision List")
        .to_owned();
    let mut decisions = Vec::new();
    for dec in root.children_of("ColorDecision") {
        if let Some(cc) = dec.child("ColorCorrection") {
            let id = cc.attribute("id").unwrap_or("grade").to_owned();
            let sop = cc.child("SOPNode").ok_or("ColorCorrection missing SOPNode")?;
            let slope = parse_cdl_triplet(sop.child_text("Slope").unwrap_or("1 1 1"))?;
            let offset = parse_cdl_triplet(sop.child_text("Offset").unwrap_or("0 0 0"))?;
            let power = parse_cdl_triplet(sop.child_text("Power").unwrap_or("1 1 1"))?;
            let saturation = cc
                .child("SatNode")
                .and_then(|s| s.child_text("Saturation"))
                .and_then(|s| s.trim().parse::<f64>().ok())
                .unwrap_or(1.0);
            decisions.push(json!({
                "id": id,
                "description": cc.child_text("Description"),
                "slope": slope,
                "offset": offset,
                "power": power,
                "saturation": saturation,
            }));
        }
    }
    Ok(json!({
        "title": title,
        "namespace": root.attribute("xmlns").unwrap_or("urn:ASC:CDL:v1.2"),
        "decision_count": decisions.len(),
        "decisions": decisions,
    }))
}

// ===========================================================================
// 4. Importers for EDL, XMEML, and FCPXML (1.15 + legacy 1.14..1.9)
// ===========================================================================

pub(crate) fn import_edl(bytes: &[u8], fallback_tb: Option<&str>) -> R<Value> {
    let text = std::str::from_utf8(bytes).map_err(|e| format!("EDL is not UTF-8: {e}"))?;
    let parsed = read_edl(text)?;
    let tb = match fallback_tb {
        Some(s) => parse_timebase(s)?,
        None => {
            if parsed.drop_frame {
                Timebase::new(Rational::new(30000, 1001))
            } else {
                Timebase::new(Rational::from_int(25))
            }
        }
    };
    let drop_frame = parsed.drop_frame && tb.drop_frame();
    let names_map: BTreeMap<u32, String> = parsed.names.into_iter().collect();

    let mut reels: BTreeMap<String, ParsedReelRecord> = BTreeMap::new();
    let mut clips = Vec::new();
    for ev in &parsed.events {
        let (src_tb, src_df) = match &ev.source_rate {
            Some((r, df)) => {
                let st = parse_timebase(r)?;
                (st, *df && st.drop_frame())
            }
            None => {
                let df = (ev.source_in.contains(';') || ev.source_out.contains(';')) && tb.drop_frame();
                (tb, df)
            }
        };
        let s_in = src_tb
            .index_with(Timecode::parse(&ev.source_in).map_err(|e| e.to_string())?, src_df)
            .map_err(|e| e.to_string())?;
        let s_out = src_tb
            .index_with(Timecode::parse(&ev.source_out).map_err(|e| e.to_string())?, src_df)
            .map_err(|e| e.to_string())?;
        let r_in = tb
            .index_with(Timecode::parse(&ev.record_in).map_err(|e| e.to_string())?, drop_frame)
            .map_err(|e| e.to_string())?;
        let r_out = tb
            .index_with(Timecode::parse(&ev.record_out).map_err(|e| e.to_string())?, drop_frame)
            .map_err(|e| e.to_string())?;
        let s_in_t = Rational::from_int(s_in) * src_tb.frame_duration();
        let s_out_t = Rational::from_int(s_out) * src_tb.frame_duration();
        let r_span_t = Rational::from_int(r_out - r_in) * tb.frame_duration();

        let (video_track, audio_track, channels) = decode_edl_tracks(&ev.track, &ev.aud_ext);
        let max_ch = channels.iter().copied().max().unwrap_or(0);
        let entry = reels.entry(ev.reel.clone()).or_insert_with(|| ParsedReelRecord {
            path: None,
            linked: false,
            width: 1920,
            height: 1080,
            frame_rate: src_tb.fps(),
            source_timebase_fps: src_tb.fps(),
            source_drop_frame: src_df,
            start_timecode: 0,
            duration: s_out_time_floor(s_out_t),
            audio: if max_ch > 0 {
                vec![AudioTrack {
                    channels: max_ch.max(2),
                    sample_rate: 48000,
                    bit_depth: None,
                }]
            } else {
                Vec::new()
            },
        });
        if s_out_t > entry.duration {
            entry.duration = s_out_t;
        }
        if max_ch > 0 && entry.audio.is_empty() {
            entry.audio.push(AudioTrack {
                channels: max_ch.max(2),
                sample_rate: 48000,
                bit_depth: None,
            });
        }

        let retime = if (s_out_t - s_in_t) != r_span_t {
            Some(Retime {
                constant_speed: (s_out_t - s_in_t).checked_div(&r_span_t),
                frame_sampling: "floor".to_owned(),
                preserves_pitch: true,
                points: vec![
                    RetimePoint {
                        record_offset: Rational::from_int(0),
                        source_time: s_in_t,
                        interp: "linear".to_owned(),
                    },
                    RetimePoint {
                        record_offset: r_span_t,
                        source_time: s_out_t,
                        interp: "linear".to_owned(),
                    },
                ],
            })
        } else {
            None
        };

        clips.push(ParsedClipRecord {
            name: names_map
                .get(&ev.number)
                .cloned()
                .unwrap_or_else(|| format!("Event {}", ev.number)),
            reel: ev.reel.clone(),
            video_track,
            audio_track,
            channels,
            source_in: s_in,
            source_out: s_out,
            source_in_time: s_in_t,
            source_out_time: s_out_t,
            record_in: r_in,
            record_out: r_out,
            retime,
            conform: "real_time".to_owned(),
            cdl: None,
            comment: None,
        });
    }

    let mut marks = Vec::new();
    for (tc_str, label) in parsed.comments {
        if let Ok(tc) = Timecode::parse(&tc_str) {
            if let Ok(rec_in) = tb.index_with(tc, drop_frame) {
                marks.push(Mark {
                    name: label,
                    chapter: false,
                    record_in: rec_in,
                    record_out: rec_in + 1,
                    comment: None,
                });
            }
        }
    }

    canonical_sequence_json(&parsed.title, tb, drop_frame, &reels, &clips, &[], &marks)
}

fn s_out_time_floor(t: Rational) -> Rational {
    if t > Rational::from_int(0) {
        t
    } else {
        Rational::from_int(1)
    }
}

fn decode_edl_tracks(track: &str, aud_ext: &[u32]) -> (Option<u32>, Option<u32>, Vec<u32>) {
    let mut has_v = false;
    let mut channels = Vec::new();
    match track {
        "V" => has_v = true,
        "A" | "A1" => channels.push(1),
        "A2" => channels.push(2),
        "AA" => channels.extend_from_slice(&[1, 2]),
        "A/V" => {
            has_v = true;
            channels.push(1);
        }
        "A2/V" => {
            has_v = true;
            channels.push(2);
        }
        "AA/V" => {
            has_v = true;
            channels.extend_from_slice(&[1, 2]);
        }
        "NONE" => {}
        other => {
            if other.contains('V') {
                has_v = true;
            }
            if other.contains("AA") {
                channels.extend_from_slice(&[1, 2]);
            } else if other.contains("A2") {
                channels.push(2);
            } else if other.contains('A') {
                channels.push(1);
            }
        }
    }
    for &c in aud_ext {
        if !channels.contains(&c) {
            channels.push(c);
        }
    }
    channels.sort_unstable();
    let video_track = if has_v { Some(1) } else { None };
    let audio_track = channels.first().copied();
    (video_track, audio_track, channels)
}

fn xmeml_rate_of(node: &super::Node) -> R<Rational> {
    let tb: i64 = node
        .child_text("timebase")
        .and_then(|s| s.parse().ok())
        .ok_or("XMEML rate missing timebase")?;
    let ntsc = node.child_text("ntsc") == Some("TRUE");
    if ntsc {
        Ok(Rational::new(tb * 1000, 1001))
    } else {
        Ok(Rational::from_int(tb))
    }
}

pub(crate) fn import_xmeml(bytes: &[u8]) -> R<Value> {
    let text = std::str::from_utf8(bytes).map_err(|e| format!("XMEML is not UTF-8: {e}"))?;
    let doc = parse_xml(text)?;
    if doc.name != "xmeml" {
        return Err(format!("root element is {:?}, not xmeml", doc.name));
    }
    let seq = doc.child("sequence").ok_or("XMEML carries no sequence")?;
    let title = seq.child_text("name").unwrap_or("Sequence").to_owned();
    let seq_fps = xmeml_rate_of(seq.child("rate").ok_or("XMEML sequence missing rate")?)?;
    let seq_tb = Timebase::new(seq_fps);
    let (seq_start, drop_frame) = match seq.child("timecode") {
        Some(tc) => (
            tc.child_text("frame")
                .and_then(|s| s.parse::<i64>().ok())
                .unwrap_or(0),
            tc.child_text("displayformat") == Some("DF") && seq_tb.drop_frame(),
        ),
        None => (0, false),
    };

    let media = seq.child("media").ok_or("XMEML sequence missing media")?;
    let mut reels: BTreeMap<String, ParsedReelRecord> = BTreeMap::new();
    let mut file_id_to_reel: BTreeMap<String, String> = BTreeMap::new();
    let mut raw_clips = Vec::new();
    let mut transitions = Vec::new();

    for (kind, is_audio) in [("video", false), ("audio", true)] {
        let Some(section) = media.child(kind) else {
            continue;
        };
        for (ti, track) in section.children_of("track").iter().enumerate() {
            let track_num = track
                .attribute("id")
                .and_then(|id| id.rsplit('-').next())
                .and_then(|n| n.parse::<u32>().ok())
                .unwrap_or((ti + 1) as u32);
            for tr in track.children_of("transitionitem") {
                let start: i64 = tr
                    .child_text("start")
                    .and_then(|s| s.parse().ok())
                    .unwrap_or(0);
                let end: i64 = tr
                    .child_text("end")
                    .and_then(|s| s.parse().ok())
                    .unwrap_or(start + 1);
                let eff_kind = tr
                    .child("effect")
                    .and_then(|e| e.child_text("effectid").or_else(|| e.child_text("name")))
                    .unwrap_or("cross_dissolve")
                    .to_owned();
                transitions.push(Transition {
                    kind: eff_kind,
                    track_kind: kind.to_owned(),
                    track: track_num,
                    record_in: seq_start + start,
                    duration: (end - start).max(1),
                    alignment: tr.child_text("alignment").unwrap_or("center").to_owned(),
                });
            }
            for item in track.children_of("clipitem") {
                let cname = item.child_text("name").unwrap_or("Clip").to_owned();
                let start: i64 = item
                    .child_text("start")
                    .and_then(|s| s.parse().ok())
                    .ok_or("XMEML clipitem missing start")?;
                let end: i64 = item
                    .child_text("end")
                    .and_then(|s| s.parse().ok())
                    .ok_or("XMEML clipitem missing end")?;
                let src_in: i64 = item
                    .child_text("in")
                    .and_then(|s| s.parse().ok())
                    .ok_or("XMEML clipitem missing in")?;
                let src_out: i64 = item
                    .child_text("out")
                    .and_then(|s| s.parse().ok())
                    .ok_or("XMEML clipitem missing out")?;
                let file_node = item.child("file").ok_or("XMEML clipitem missing file")?;
                let fid = file_node.attribute("id").unwrap_or("").to_owned();
                let reel_name = if let Some(n) = file_node.child_text("name") {
                    let n = n.to_owned();
                    if !fid.is_empty() {
                        file_id_to_reel.insert(fid.clone(), n.clone());
                    }
                    n
                } else {
                    file_id_to_reel
                        .get(&fid)
                        .cloned()
                        .unwrap_or_else(|| "REEL".to_owned())
                };
                if !reels.contains_key(&reel_name) && file_node.child_text("name").is_some() {
                    let file_fps = file_node
                        .child("rate")
                        .and_then(|r| xmeml_rate_of(r).ok())
                        .unwrap_or(seq_fps);
                    let (tc_fps, tc_df, tc_start) = match file_node.child("timecode") {
                        Some(tc) => {
                            let f = tc
                                .child("rate")
                                .and_then(|r| xmeml_rate_of(r).ok())
                                .unwrap_or(file_fps);
                            let tb = Timebase::new(f);
                            let df = tc.child_text("displayformat") == Some("DF") && tb.drop_frame();
                            let fr = tc
                                .child_text("frame")
                                .and_then(|s| s.parse::<i64>().ok())
                                .unwrap_or(0);
                            (f, df, fr)
                        }
                        None => (file_fps, false, 0),
                    };
                    let dur_frames: i64 = file_node
                        .child_text("duration")
                        .and_then(|s| s.parse().ok())
                        .unwrap_or(src_out.max(1));
                    let duration = Rational::from_int(dur_frames)
                        .checked_div(&file_fps)
                        .unwrap_or_else(|| Rational::from_int(60));
                    let path = file_node
                        .child_text("pathurl")
                        .and_then(|u| decode_file_url(u).ok());
                    let linked = path.as_deref().is_some_and(|p| Path::new(p).is_file());
                    let (width, height) = file_node
                        .child("media")
                        .and_then(|m| m.child("video"))
                        .and_then(|v| v.child("samplecharacteristics"))
                        .map(|sc| {
                            (
                                sc.child_text("width")
                                    .and_then(|s| s.parse().ok())
                                    .unwrap_or(0),
                                sc.child_text("height")
                                    .and_then(|s| s.parse().ok())
                                    .unwrap_or(0),
                            )
                        })
                        .unwrap_or((0, 0));
                    let mut audio = Vec::new();
                    if let Some(an) = file_node.child("media").and_then(|m| m.child("audio")) {
                        let ch = an
                            .child_text("numChannels")
                            .and_then(|s| s.parse::<u32>().ok())
                            .unwrap_or(2);
                        let sc = an.child("samplecharacteristics");
                        let sr = sc
                            .and_then(|s| s.child_text("samplerate"))
                            .and_then(|s| s.parse::<u32>().ok())
                            .unwrap_or(48000);
                        let bd = sc
                            .and_then(|s| s.child_text("depth"))
                            .and_then(|s| s.parse::<u32>().ok());
                        audio.push(AudioTrack {
                            channels: ch,
                            sample_rate: sr,
                            bit_depth: bd,
                        });
                    }
                    reels.insert(
                        reel_name.clone(),
                        ParsedReelRecord {
                            path: if linked { path } else { None },
                            linked,
                            width,
                            height,
                            frame_rate: file_fps,
                            source_timebase_fps: tc_fps,
                            source_drop_frame: tc_df,
                            start_timecode: tc_start,
                            duration,
                            audio,
                        },
                    );
                }

                let reel_rec = reels.get(&reel_name);
                let src_fps = reel_rec
                    .map(|r| r.source_timebase_fps)
                    .or_else(|| item.child("rate").and_then(|r| xmeml_rate_of(r).ok()))
                    .unwrap_or(seq_fps);
                let src_fd = Timebase::new(src_fps).frame_duration();
                let src_in_time = Rational::from_int(src_in) * src_fd;
                let src_out_time = Rational::from_int(src_out) * src_fd;
                let rec_span = Rational::from_int(end - start) * seq_tb.frame_duration();

                let mut retime = None;
                let mut cdl = None;
                for f in item.children_of("filter") {
                    let Some(eff) = f.child("effect") else {
                        continue;
                    };
                    match eff.child_text("effectid") {
                        Some("timeremap") => {
                            let mut pts = Vec::new();
                            let mut speed_opt = None;
                            for p in eff.children_of("parameter") {
                                match p.child_text("parameterid") {
                                    Some("speed") => {
                                        if let Some(sv) = p.child_text("value") {
                                            if let Ok(pct) = parse_non_negative_rational(sv) {
                                                speed_opt = pct.checked_div(&Rational::from_int(100));
                                            }
                                        }
                                    }
                                    Some("graphdict") => {
                                        for kf in p.children_of("keyframe") {
                                            if let (Some(w), Some(val)) =
                                                (kf.child_text("when"), kf.child_text("value"))
                                            {
                                                if let (Ok(ro), Ok(st)) = (
                                                    parse_rational_seconds(w),
                                                    parse_rational_seconds(val),
                                                ) {
                                                    pts.push(RetimePoint {
                                                        record_offset: ro,
                                                        source_time: st,
                                                        interp: kf
                                                            .child_text("interpolation")
                                                            .unwrap_or("linear")
                                                            .to_owned(),
                                                    });
                                                }
                                            }
                                        }
                                    }
                                    _ => {}
                                }
                            }
                            if pts.len() >= 2 {
                                retime = Some(Retime {
                                    constant_speed: speed_opt,
                                    frame_sampling: "floor".to_owned(),
                                    preserves_pitch: true,
                                    points: pts,
                                });
                            }
                        }
                        Some("asccdl") => {
                            if let (Ok(slope), Ok(offset), Ok(power)) = (
                                parse_cdl_triplet(eff.child_text("slope").unwrap_or("1 1 1")),
                                parse_cdl_triplet(eff.child_text("offset").unwrap_or("0 0 0")),
                                parse_cdl_triplet(eff.child_text("power").unwrap_or("1 1 1")),
                            ) {
                                let saturation = eff
                                    .child_text("saturation")
                                    .and_then(|s| s.trim().parse::<f64>().ok())
                                    .unwrap_or(1.0);
                                cdl = Some(ColorGrade {
                                    slope,
                                    offset,
                                    power,
                                    saturation,
                                    description: None,
                                });
                            }
                        }
                        _ => {}
                    }
                }
                if retime.is_none() && (src_out_time - src_in_time) != rec_span {
                    retime = Some(Retime {
                        constant_speed: (src_out_time - src_in_time).checked_div(&rec_span),
                        frame_sampling: "floor".to_owned(),
                        preserves_pitch: true,
                        points: vec![
                            RetimePoint {
                                record_offset: Rational::from_int(0),
                                source_time: src_in_time,
                                interp: "linear".to_owned(),
                            },
                            RetimePoint {
                                record_offset: rec_span,
                                source_time: src_out_time,
                                interp: "linear".to_owned(),
                            },
                        ],
                    });
                }

                let channels: Vec<u32> = item
                    .child("audio")
                    .and_then(|a| a.child("channelgroup"))
                    .and_then(|cg| cg.child_text("name"))
                    .map(|s| {
                        s.split(',')
                            .filter_map(|p| p.trim().parse::<u32>().ok())
                            .collect()
                    })
                    .unwrap_or_default();
                let comment = item
                    .child("comments")
                    .and_then(|c| c.child_text("mastercomment1"))
                    .map(str::to_owned);

                raw_clips.push(ParsedClipRecord {
                    name: cname,
                    reel: reel_name,
                    video_track: if is_audio { None } else { Some(track_num) },
                    audio_track: if is_audio { Some(track_num) } else { None },
                    channels,
                    source_in: src_in,
                    source_out: src_out,
                    source_in_time: src_in_time,
                    source_out_time: src_out_time,
                    record_in: seq_start + start,
                    record_out: seq_start + end,
                    retime,
                    conform: "real_time".to_owned(),
                    cdl,
                    comment,
                });
            }
        }
    }

    let mut marks = Vec::new();
    for m in seq.children_of("marker") {
        let name = m.child_text("name").unwrap_or("").to_owned();
        let m_in: i64 = m
            .child_text("in")
            .and_then(|s| s.parse().ok())
            .unwrap_or(0);
        let m_out: i64 = m
            .child_text("out")
            .and_then(|s| s.parse().ok())
            .unwrap_or(m_in + 1);
        let chapter = m.child_text("chapter") == Some("TRUE");
        let comment = m.child_text("comment").map(str::to_owned);
        marks.push(Mark {
            name,
            chapter,
            record_in: seq_start + m_in,
            record_out: seq_start + m_out.max(m_in + 1),
            comment,
        });
    }

    let clips = merge_paired_av_clips(raw_clips);
    canonical_sequence_json(
        &title,
        seq_tb,
        drop_frame,
        &reels,
        &clips,
        &transitions,
        &marks,
    )
}

/// Imports FCPXML 1.15 (as well as legacy 1.14 / 1.13 / 1.12 / 1.11 / 1.10 / 1.9) back into a
/// canonical sequence payload.
pub(crate) fn import_fcpxml(bytes: &[u8]) -> R<Value> {
    let text = std::str::from_utf8(bytes).map_err(|e| format!("FCPXML is not UTF-8: {e}"))?;
    let doc = parse_xml(text)?;
    if doc.name != "fcpxml" {
        return Err(format!("root element is {:?}, not fcpxml", doc.name));
    }
    let schema_ver = doc.attribute("version").unwrap_or("1.15").to_owned();
    if !matches!(
        schema_ver.as_str(),
        "1.15" | "1.14" | "1.13" | "1.12" | "1.11" | "1.10" | "1.9"
    ) {
        return Err(format!("unsupported FCPXML schema {schema_ver:?}"));
    }

    let resources = doc.child("resources").ok_or("FCPXML missing resources")?;
    let mut formats: BTreeMap<String, (u32, u32, Rational)> = BTreeMap::new();
    for fmt in resources.children_of("format") {
        let id = fmt.attribute("id").ok_or("FCPXML format missing id")?.to_owned();
        let fd = parse_rational_seconds(
            fmt.attribute("frameDuration")
                .ok_or("FCPXML format missing frameDuration")?,
        )?;
        let fps = Rational::new(fd.den(), fd.num());
        let w = fmt
            .attribute("width")
            .and_then(|s| s.parse::<u32>().ok())
            .unwrap_or(1920);
        let h = fmt
            .attribute("height")
            .and_then(|s| s.parse::<u32>().ok())
            .unwrap_or(1080);
        formats.insert(id, (w, h, fps));
    }

    let library = doc.child("library").ok_or("FCPXML missing library")?;
    let event = library.child("event").ok_or("FCPXML missing event")?;
    let project = event.child("project").ok_or("FCPXML missing project")?;
    let seq = project.child("sequence").ok_or("FCPXML missing sequence")?;
    let title = project
        .attribute("name")
        .or_else(|| event.attribute("name"))
        .unwrap_or("Sequence")
        .to_owned();
    let seq_fmt_id = seq.attribute("format").unwrap_or("r1");
    let (_, _, seq_fps) = *formats
        .get(seq_fmt_id)
        .or_else(|| formats.values().next())
        .ok_or("FCPXML has no format resource")?;
    let seq_tb = Timebase::new(seq_fps);
    let frame_duration = seq_tb.frame_duration();
    let drop_frame = seq.attribute("tcFormat") == Some("DF") && seq_tb.drop_frame();
    let seq_start = parse_frames(seq.attribute("tcStart").unwrap_or("0s"), frame_duration)?;

    let mut reels = BTreeMap::new();
    let mut asset_to_reel: BTreeMap<String, String> = BTreeMap::new();
    for asset in resources.children_of("asset") {
        let id = asset.attribute("id").ok_or("FCPXML asset missing id")?.to_owned();
        let name = asset
            .attribute("name")
            .ok_or("FCPXML asset missing name")?
            .to_owned();
        let fmt_id = asset.attribute("format").unwrap_or(seq_fmt_id);
        let (fw, fh, rfps) = formats.get(fmt_id).copied().unwrap_or((1920, 1080, seq_fps));
        let has_video = asset.attribute("hasVideo") != Some("0");
        let width = if has_video { fw } else { 0 };
        let height = if has_video { fh } else { 0 };
        let rtb = Timebase::new(rfps);
        let start_sec = parse_rational_seconds(asset.attribute("start").unwrap_or("0s"))?;
        let start_tc = (start_sec * rfps).round();
        let duration = parse_rational_seconds(asset.attribute("duration").unwrap_or("1s"))?;
        let offline_meta = asset
            .child("metadata")
            .map(|m| {
                m.children_of("md").iter().any(|md| {
                    md.attribute("key") == Some("com.disc-library.mediaStatus")
                        && md.attribute("value") == Some("offline")
                })
            })
            .unwrap_or(false);
        let path = asset
            .child("media-rep")
            .and_then(|mr| mr.attribute("src"))
            .and_then(|u| decode_file_url(u).ok());
        let linked = !offline_meta && path.as_deref().is_some_and(|p| Path::new(p).is_file());
        let mut audio = Vec::new();
        if asset.attribute("hasAudio") == Some("1") {
            let channels = asset
                .attribute("audioChannels")
                .and_then(|s| s.parse::<u32>().ok())
                .unwrap_or(2);
            let sr = asset
                .attribute("audioRate")
                .and_then(|s| s.parse::<u32>().ok())
                .unwrap_or(48000);
            audio.push(AudioTrack {
                channels,
                sample_rate: sr,
                bit_depth: None,
            });
        }
        asset_to_reel.insert(id, name.clone());
        reels.insert(
            name,
            ParsedReelRecord {
                path: if linked { path } else { None },
                linked,
                width,
                height,
                frame_rate: rfps,
                source_timebase_fps: rfps,
                source_drop_frame: rtb.drop_frame() && drop_frame,
                start_timecode: start_tc,
                duration,
                audio,
            },
        );
    }

    let spine = seq.child("spine").ok_or("FCPXML sequence missing spine")?;
    let mut raw_clips = Vec::new();
    let mut transitions = Vec::new();
    let mut marks = Vec::new();

    for element in &spine.children {
        if element.name == "transition" {
            let off = parse_frames(element.attribute("offset").unwrap_or("0s"), frame_duration)?;
            let dur = parse_frames(element.attribute("duration").unwrap_or("1s"), frame_duration)?;
            transitions.push(Transition {
                kind: element
                    .attribute("name")
                    .unwrap_or("cross_dissolve")
                    .to_owned(),
                track_kind: "video".to_owned(),
                track: 1,
                record_in: seq_start + off,
                duration: dur.max(1),
                alignment: "start".to_owned(),
            });
            continue;
        }
        let off_frames = parse_frames(element.attribute("offset").unwrap_or("0s"), frame_duration)?;
        let dur_frames = parse_frames(element.attribute("duration").unwrap_or("0s"), frame_duration)?;
        let local_start = parse_rational_seconds(element.attribute("start").unwrap_or("0s"))?;
        let elem_rec_in = seq_start + off_frames;

        for marker in element
            .children
            .iter()
            .filter(|c| matches!(c.name.as_str(), "marker" | "chapter-marker"))
        {
            let at_sec = parse_rational_seconds(marker.attribute("start").unwrap_or("0s"))?;
            let rel_frames = ((at_sec - local_start) * seq_fps).round();
            let mdur = parse_frames(marker.attribute("duration").unwrap_or("0s"), frame_duration)
                .unwrap_or(1)
                .max(1);
            marks.push(Mark {
                name: marker.attribute("value").unwrap_or("").to_owned(),
                chapter: marker.name == "chapter-marker",
                record_in: elem_rec_in + rel_frames,
                record_out: elem_rec_in + rel_frames + mdur,
                comment: marker.attribute("note").map(str::to_owned),
            });
        }

        if element.name == "asset-clip" {
            raw_clips.push(import_fcpxml_clip(
                element,
                &asset_to_reel,
                &mut reels,
                elem_rec_in,
                dur_frames,
                0,
                frame_duration,
            )?);
        }

        for child in element.children_of("asset-clip") {
            let lane: i32 = child
                .attribute("lane")
                .and_then(|s| s.parse().ok())
                .unwrap_or(1);
            let child_off_sec = parse_rational_seconds(child.attribute("offset").unwrap_or("0s"))?;
            let rel_frames = ((child_off_sec - local_start) * seq_fps).round();
            let child_dur = parse_frames(child.attribute("duration").unwrap_or("0s"), frame_duration)?;
            raw_clips.push(import_fcpxml_clip(
                child,
                &asset_to_reel,
                &mut reels,
                elem_rec_in + rel_frames,
                child_dur,
                lane,
                frame_duration,
            )?);
        }
    }

    let clips = merge_paired_av_clips(raw_clips);
    let mut out = canonical_sequence_json(
        &title,
        seq_tb,
        drop_frame,
        &reels,
        &clips,
        &transitions,
        &marks,
    )?;
    if let Some(obj) = out.as_object_mut() {
        obj.insert("fcpxml_version".to_owned(), Value::String(schema_ver));
    }
    Ok(out)
}

fn import_fcpxml_clip(
    element: &super::Node,
    asset_to_reel: &BTreeMap<String, String>,
    reels: &mut BTreeMap<String, ParsedReelRecord>,
    record_in: i64,
    dur_frames: i64,
    lane: i32,
    seq_frame_dur: Rational,
) -> R<ParsedClipRecord> {
    let reference = element.attribute("ref").ok_or("asset-clip missing ref")?;
    let reel_name = asset_to_reel
        .get(reference)
        .ok_or_else(|| format!("asset-clip references unknown asset {reference:?}"))?
        .clone();
    let name = element
        .attribute("name")
        .unwrap_or(&reel_name)
        .to_owned();
    let local_start = parse_rational_seconds(element.attribute("start").unwrap_or("0s"))?;
    let record_dur_sec = Rational::from_int(dur_frames) * seq_frame_dur;

    let (source_in_time, source_out_time, retime) = if let Some(tm) = element.child("timeMap") {
        let mut pts = Vec::new();
        for pt in tm.children_of("timept") {
            let t = parse_rational_seconds(pt.attribute("time").ok_or("timept missing time")?)?;
            let v = parse_rational_seconds(pt.attribute("value").ok_or("timept missing value")?)?;
            pts.push(RetimePoint {
                record_offset: t - local_start,
                source_time: v,
                interp: pt.attribute("interp").unwrap_or("linear").to_owned(),
            });
        }
        if pts.len() < 2 {
            return Err("FCPXML timeMap needs at least 2 timepts".to_owned());
        }
        let s_in = pts[0].source_time;
        let s_out = pts.last().unwrap().source_time;
        let constant_speed = if pts.len() == 2 {
            (s_out - s_in).checked_div(&record_dur_sec)
        } else {
            None
        };
        let rt = Retime {
            constant_speed,
            frame_sampling: tm.attribute("frameSampling").unwrap_or("floor").to_owned(),
            preserves_pitch: tm.attribute("preservesPitch") != Some("0"),
            points: pts,
        };
        (s_in, s_out, Some(rt))
    } else {
        (local_start, local_start + record_dur_sec, None)
    };

    if let Some(tc_fmt) = element.attribute("tcFormat") {
        if let Some(reel_rec) = reels.get_mut(&reel_name) {
            reel_rec.source_drop_frame = tc_fmt == "DF";
        }
    }
    let reel_rec = &reels[&reel_name];
    let source_in = (source_in_time * reel_rec.source_timebase_fps).round();
    let source_out = (source_out_time * reel_rec.source_timebase_fps).round();

    let conform = if element
        .child("conform-rate")
        .and_then(|c| c.attribute("scaleEnabled"))
        == Some("1")
    {
        "rate_scale".to_owned()
    } else {
        "real_time".to_owned()
    };

    let active_acs = element
        .children_of("audio-channel-source")
        .into_iter()
        .find(|n| n.attribute("active") != Some("0"));
    let channels: Vec<u32> = active_acs
        .and_then(|n| n.attribute("srcCh"))
        .map(|s| {
            s.split(',')
                .filter_map(|p| p.trim().parse::<u32>().ok())
                .collect()
        })
        .unwrap_or_default();

    let (video_track, audio_track) = if lane < 0 {
        (None, Some((-lane) as u32))
    } else if lane > 0 {
        (Some((lane + 1) as u32), None)
    } else {
        let at = if active_acs.is_some()
            || element
                .attribute("audioRole")
                .is_some_and(|r| !r.is_empty())
        {
            Some(1)
        } else {
            None
        };
        (Some(1), at)
    };

    let cdl = element.child("metadata").and_then(|m| {
        let get_md = |k: &str| -> Option<&str> {
            m.children_of("md")
                .into_iter()
                .find(|md| md.attribute("key") == Some(k))
                .and_then(|md| md.attribute("value"))
        };
        let slope = parse_cdl_triplet(get_md("com.disc-library.cdl.slope")?).ok()?;
        let offset = parse_cdl_triplet(get_md("com.disc-library.cdl.offset")?).ok()?;
        let power = parse_cdl_triplet(get_md("com.disc-library.cdl.power")?).ok()?;
        let saturation = get_md("com.disc-library.cdl.saturation")?
            .trim()
            .parse::<f64>()
            .ok()?;
        Some(ColorGrade {
            slope,
            offset,
            power,
            saturation,
            description: None,
        })
    });
    let comment = element.child_text("note").map(str::to_owned);

    Ok(ParsedClipRecord {
        name,
        reel: reel_name,
        video_track,
        audio_track,
        channels,
        source_in,
        source_out,
        source_in_time,
        source_out_time,
        record_in,
        record_out: record_in + dur_frames,
        retime,
        conform,
        cdl,
        comment,
    })
}
