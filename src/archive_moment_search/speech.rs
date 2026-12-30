//! Timed transcripts, acoustic voice regions and local spoken-example search.
use super::{check, Event, Options, R};
use crate::audio_mastering::Soundtrack;
use crate::media_pipeline::{
    mkv, mp4,
    source::{detect, SourceKind},
};
use disc_library::captions_engine as captions;
use disc_library::spoken_language::{speech_timeline, AnalysisConfig, SpeechFrame, SPEECH_HOP_MS};
use std::{
    fs::{self, File},
    path::{Path, PathBuf},
    sync::atomic::AtomicBool,
};

pub(super) fn sidecars(path: &Path) -> Vec<PathBuf> {
    ["srt", "vtt", "ass", "ssa", "ttml", "scc", "mcc"]
        .into_iter()
        .flat_map(|ext| {
            [
                path.with_extension(ext),
                path.with_extension(ext.to_ascii_uppercase()),
            ]
        })
        .filter(|p| p.is_file() && p != path)
        .collect()
}

pub(super) fn transcripts(
    path: &Path,
    sidecars: &[PathBuf],
    duration: u64,
    events: &mut Vec<Event>,
    cancel: &AtomicBool,
) -> R<()> {
    let mut add = |start: u64, end: u64, text: &str, origin: &str| {
        let end = end.min(duration);
        let text = text.split_whitespace().collect::<Vec<_>>().join(" ");
        if start < end && !text.is_empty() {
            events.push(Event::new(start, end, "speech", origin, text, 1.));
        }
    };
    for p in sidecars {
        check(cancel)?;
        let body = fs::read_to_string(p).map_err(|e| format!("{}: {e}", p.display()))?;
        let cues = match super::extension(p).as_str() {
            "srt" => captions::parse_srt(&body),
            "vtt" => captions::parse_vtt(&body),
            "ass" | "ssa" => captions::parse_ass(&body).map(|doc| doc.to_cues()),
            "ttml" => captions::parse_ttml(&body),
            "scc" => captions::parse_scc(&body),
            "mcc" => captions::parse_mcc(&body),
            _ => unreachable!(),
        }
        .map_err(|e| format!("{}: {e}", p.display()))?;
        for cue in cues {
            add(cue.start_ms, cue.end_ms, &cue.text, "sidecar");
        }
    }
    let mut file = File::open(path).map_err(|e| e.to_string())?;
    match detect(path) {
        Ok(SourceKind::Mp4) => {
            let media = mp4::read_tracks_budgeted(
                path,
                crate::memory_budget::effective_config().mode.is_yolo(),
            )?;
            for track in media
                .tracks()
                .iter()
                .filter(|t| t.is_subtitle() && matches!(t.codec.as_str(), "tx3g" | "text"))
            {
                let ms = |t: u64| -> R<u64> {
                    (u128::from(t) * 1000)
                        .checked_div(u128::from(track.timescale))
                        .and_then(|x| u64::try_from(x).ok())
                        .ok_or("Invalid subtitle time".into())
                };
                for span in track.presentation_timeline()?.samples {
                    check(cancel)?;
                    let data = mp4::read_sample(&mut file, track, span.decode_index)?;
                    if data.is_empty() {
                        continue;
                    }
                    let len = u16::from_be_bytes(
                        data.get(..2)
                            .ok_or("Missing timed text length")?
                            .try_into()
                            .unwrap(),
                    ) as usize;
                    let body = data.get(2..2 + len).ok_or("Truncated timed text")?;
                    let text = if body.starts_with(&[0xfe, 0xff]) || body.starts_with(&[0xff, 0xfe])
                    {
                        let units = body[2..]
                            .chunks_exact(2)
                            .map(|p| {
                                if body[0] == 0xfe {
                                    u16::from_be_bytes([p[0], p[1]])
                                } else {
                                    u16::from_le_bytes([p[0], p[1]])
                                }
                            })
                            .collect::<Vec<_>>();
                        String::from_utf16(&units).map_err(|e| e.to_string())?
                    } else {
                        std::str::from_utf8(body)
                            .map_err(|e| e.to_string())?
                            .to_owned()
                    };
                    add(
                        ms(span.pts)?,
                        ms(span.pts.saturating_add(span.duration))?,
                        &text,
                        "embedded",
                    );
                }
            }
        }
        Ok(SourceKind::Matroska) => {
            let index = mkv::index_mkv_media(path)?;
            let mut data = Vec::new();
            for t in index.tracks.iter().filter(|t| {
                matches!(
                    t.codec_id.as_str(),
                    "S_TEXT/UTF8" | "S_TEXT/ASS" | "S_TEXT/SSA" | "S_TEXT/WEBVTT"
                )
            }) {
                let spans: Vec<_> = index
                    .blocks
                    .iter()
                    .filter(|b| b.track_number == t.track_number)
                    .collect();
                for (i, b) in spans.iter().enumerate() {
                    check(cancel)?;
                    mkv::read_mkv_block_span(&mut file, b, &mut data)?;
                    let raw = std::str::from_utf8(&data).map_err(|e| e.to_string())?;
                    let end = b
                        .duration_ms
                        .map(|d| b.pts_ms.saturating_add(d))
                        .unwrap_or_else(|| spans.get(i + 1).map_or(duration, |next| next.pts_ms));
                    if matches!(t.codec_id.as_str(), "S_TEXT/ASS" | "S_TEXT/SSA") {
                        add(
                            b.pts_ms,
                            end,
                            &captions::strip_ass_markup(raw.splitn(9, ',').last().unwrap_or("")),
                            "embedded",
                        );
                    } else {
                        add(b.pts_ms, end, raw, "embedded");
                    }
                }
            }
        }
        _ => {}
    }
    Ok(())
}

pub(super) struct Example {
    word: String,
    frames: Vec<SpeechFrame>,
}

pub(super) fn examples(paths: &[PathBuf], workers: usize, cancel: &AtomicBool) -> R<Vec<Example>> {
    paths
        .iter()
        .map(|p| {
            check(cancel)?;
            let track = crate::audio_mastering::read_wave(p)?;
            let (_, mut frames, _) = speech_timeline(
                &track.samples,
                track.channels,
                track.sample_rate,
                AnalysisConfig {
                    workers,
                    ..Default::default()
                },
                cancel,
            )?;
            let a = frames
                .iter()
                .position(|f| f.speech)
                .ok_or_else(|| format!("No speech in {}", p.display()))?;
            let b = frames.iter().rposition(|f| f.speech).unwrap();
            let word = p
                .file_stem()
                .and_then(|n| n.to_str())
                .ok_or("Invalid spoken example name")?
                .replace('_', " ");
            Ok(Example {
                word,
                frames: frames.drain(a..=b).collect(),
            })
        })
        .collect()
}

// Subsequence dynamic time warping. A fresh start is allowed at every input
// hop. Retain two rows and the winning origin instead of an audio-sized matrix.
fn locate(
    example: &Example,
    frames: &[SpeechFrame],
    confidence: f64,
    cancel: &AtomicBool,
) -> R<Vec<Event>> {
    #[derive(Clone, Copy)]
    struct PathCost {
        cost: f32,
        start: usize,
        length: usize,
    }
    let n = example.frames.len();
    let empty = PathCost {
        cost: f32::INFINITY,
        start: 0,
        length: 0,
    };
    let mut prior = vec![empty; n + 1];
    let mut row = prior.clone();
    let mut matches: Vec<Event> = Vec::new();
    for (i, frame) in frames.iter().enumerate() {
        check(cancel)?;
        prior[0] = PathCost {
            cost: 0.,
            start: i,
            length: 0,
        };
        for (j, reference) in example.frames.iter().enumerate() {
            let cosine = frame
                .spectrum
                .iter()
                .zip(&reference.spectrum)
                .map(|(a, b)| a * b)
                .sum::<f32>();
            let mut p = prior[j];
            for other in [prior[j + 1], row[j]] {
                if other.cost < p.cost {
                    p = other;
                }
            }
            row[j + 1] = PathCost {
                cost: p.cost + (1. - cosine.clamp(-1., 1.)),
                start: p.start,
                length: p.length + 1,
            };
        }
        std::mem::swap(&mut row, &mut prior);
        let path = prior[n];
        let score = (1. - f64::from(path.cost) / path.length as f64).clamp(0., 1.);
        if !frame.speech || score < confidence {
            continue;
        }
        let hit = Event::new(
            frames[path.start].start_ms,
            frame.start_ms + SPEECH_HOP_MS,
            "speech",
            "acoustic match",
            example.word.clone(),
            score,
        );
        if let Some(last) = matches.last_mut().filter(|e| e.end > hit.start) {
            if last.confidence < score {
                *last = hit;
            }
        } else {
            matches.push(hit);
        }
    }
    Ok(matches)
}

pub(super) fn analyze(
    track: &Soundtrack,
    examples: &[Example],
    opts: &Options,
    workers: usize,
    events: &mut Vec<Event>,
    cancel: &AtomicBool,
) -> R<usize> {
    check(cancel)?;
    if track.channels == 0 || track.sample_rate == 0 || track.frames() == 0 {
        return Err("Empty audio track".into());
    }
    let config = AnalysisConfig {
        workers,
        minimum_confidence: opts.language_confidence,
        ..Default::default()
    };
    let (report, frames, active) = speech_timeline(
        &track.samples,
        track.channels,
        track.sample_rate,
        config,
        cancel,
    )?;
    check(cancel)?;
    let mut spans: Vec<(u64, u64)> = Vec::new();
    for f in frames.iter().filter(|f| f.speech) {
        let end = f.start_ms + SPEECH_HOP_MS;
        if let Some(last) = spans
            .last_mut()
            .filter(|s| f.start_ms <= s.1.saturating_add(opts.pause))
        {
            last.1 = end;
        } else {
            spans.push((f.start_ms, end));
        }
    }
    for (start, end) in spans {
        let mut desc = "speech voice dialogue".to_owned();
        if let Some(segment) = report.segments.iter().find(|s| {
            !report.uncertain
                && s.confidence >= opts.language_confidence
                && start < s.end_ms
                && end > s.start_ms
        }) {
            desc.push_str(&format!(" {} {}", segment.language_name, segment.language));
        }
        events.push(Event::new(
            start,
            end,
            "speech",
            "voice activity",
            desc,
            1.0,
        ));
    }
    for example in examples {
        events.extend(locate(example, &frames, opts.speech_confidence, cancel)?);
    }
    Ok(active)
}
