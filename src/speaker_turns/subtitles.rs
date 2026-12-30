//! Keep subtitle payloads on their own clock. Attribute each cue by total
//! overlap per speaker, never by nearest start time or by cue position.
use super::{check, milliseconds, Stop, Turn};
use disc_library::captions_engine::{parse_srt, parse_vtt, write_srt, write_vtt, Cue};
use serde_json::{json, Value};
use std::{
    collections::{BTreeMap, BTreeSet},
    path::Path,
};

fn webvtt(path: &Path) -> Result<bool, String> {
    match path
        .extension()
        .and_then(|p| p.to_str())
        .map(str::to_ascii_lowercase)
        .as_deref()
    {
        Some("srt") => Ok(false),
        Some("vtt") => Ok(true),
        _ => Err(format!(
            "Expected an .srt or .vtt subtitle path: {}",
            path.display()
        )),
    }
}

fn speakers_for(cue: &Cue, turns: &[Turn], rate: u32) -> Vec<usize> {
    let start = u128::from(cue.start_ms) * u128::from(rate);
    let end = u128::from(cue.end_ms) * u128::from(rate);
    let mut overlap = BTreeMap::new();
    let first = turns.partition_point(|t| (t.end as u128) * 1000 <= start);
    for t in &turns[first..] {
        let left = (t.start as u128) * 1000;
        if left >= end {
            break;
        }
        let right = (t.end as u128) * 1000;
        let duration = end.min(right).saturating_sub(start.max(left));
        if duration > 0 {
            for &speaker in &t.speakers {
                let score = overlap
                    .entry(speaker)
                    .or_insert((0u128, std::cmp::Reverse(left)));
                score.0 += duration;
            }
        }
    }
    let best = overlap
        .values()
        .map(|score| score.0)
        .max()
        .unwrap_or_default();
    if best == 0 {
        Vec::new()
    } else {
        let tied: BTreeSet<_> = overlap
            .iter()
            .filter_map(|(&speaker, score)| (score.0 == best).then_some(speaker))
            .collect();
        let mut coactive = BTreeSet::new();
        for t in &turns[first..] {
            let left = (t.start as u128) * 1000;
            if left >= end {
                break;
            }
            if end.min((t.end as u128) * 1000) <= start.max(left) {
                continue;
            }
            let active: Vec<_> = t
                .speakers
                .iter()
                .copied()
                .filter(|speaker| tied.contains(speaker))
                .collect();
            if active.len() > 1 {
                coactive.extend(active);
            }
        }
        if coactive.len() > 1 {
            coactive.into_iter().collect()
        } else {
            overlap
                .into_iter()
                .max_by_key(|(_, score)| *score)
                .map(|(speaker, _)| vec![speaker])
                .unwrap_or_default()
        }
    }
}

fn label(speakers: &[usize]) -> String {
    if speakers.len() == 1 {
        format!("[Speaker {}]", speakers[0])
    } else {
        format!(
            "[Speakers {}]",
            speakers
                .iter()
                .map(usize::to_string)
                .collect::<Vec<_>>()
                .join(", ")
        )
    }
}

/// Preserve WebVTT headers, style and region blocks, comments, identifiers,
/// cue settings and SRT numbering on same-format edits.
fn annotate(document: &str, labels: &[Vec<usize>], vtt: bool) -> Result<String, String> {
    let mut lines: Vec<_> = document.split('\n').map(str::to_owned).collect();
    let mut labels = labels.iter();
    let mut i = 0;
    while i < lines.len() {
        if lines[i].trim().is_empty() {
            i += 1;
            continue;
        }
        let start = i;
        while i < lines.len() && !lines[i].trim().is_empty() {
            i += 1;
        }
        let block = &mut lines[start..i];
        if vtt
            && matches!(
                block[0].split_whitespace().next(),
                Some("WEBVTT" | "NOTE" | "STYLE" | "REGION")
            )
        {
            continue;
        }
        let timing = block
            .iter()
            .position(|line| line.contains("-->"))
            .ok_or("Missing cue time")?;
        let speakers = labels.next().ok_or("Inconsistent subtitle block count")?;
        if !speakers.is_empty() {
            let line = block
                .get_mut(timing + 1)
                .ok_or("Cannot label an empty subtitle")?;
            line.insert_str(0, &format!("{} ", label(speakers)));
        }
    }
    if labels.next().is_some() {
        return Err("Missing subtitle blocks".into());
    }
    Ok(lines.join("\n"))
}

pub(super) fn cues(
    input: Option<&Path>,
    output: Option<&Path>,
    turns: &[Turn],
    selection: &[usize],
    rate: u32,
    stop: Stop<'_>,
) -> Result<(Vec<Value>, String), String> {
    let vtt = output.map(webvtt).transpose()?.unwrap_or(false);
    let mut original = None;
    let (mut cues, labels): (Vec<Cue>, Vec<Vec<usize>>) = if let Some(path) = input {
        let kind = webvtt(path)?;
        let raw = std::fs::read_to_string(path)
            .map_err(|e| format!("Cannot read {}: {e}", path.display()))?;
        let text = raw
            .trim_start_matches('\u{feff}')
            .replace("\r\n", "\n")
            .replace('\r', "\n");
        let cues = if kind {
            parse_vtt(&text)?
        } else {
            parse_srt(&text)?
        };
        if cues.is_empty()
            || cues
                .iter()
                .any(|cue| cue.start_ms >= cue.end_ms || cue.text.trim().is_empty())
        {
            return Err("Subtitles require nonempty cues with a positive duration".into());
        }
        if kind == vtt {
            original = Some(text);
        }
        let mut labels = Vec::with_capacity(cues.len());
        for cue in &cues {
            check(stop)?;
            labels.push(
                speakers_for(cue, turns, rate)
                    .into_iter()
                    .filter(|id| selection.binary_search(id).is_ok())
                    .collect(),
            );
        }
        (cues, labels)
    } else {
        turns
            .iter()
            .filter(|t| {
                t.speakers
                    .iter()
                    .any(|id| selection.binary_search(id).is_ok())
            })
            .map(|t| {
                (
                    Cue::new(milliseconds(t.start, rate), milliseconds(t.end, rate), ""),
                    t.speakers
                        .iter()
                        .copied()
                        .filter(|id| selection.binary_search(id).is_ok())
                        .collect(),
                )
            })
            .unzip()
    };
    let mut report = Vec::new();
    for (cue, speakers) in cues.iter_mut().zip(&labels) {
        if !speakers.is_empty() {
            let prefix = label(speakers);
            cue.text = if cue.text.is_empty() {
                prefix
            } else {
                format!("{prefix} {}", cue.text)
            };
        }
        report.push(json!({"speaker":speakers.first(),"speakers":speakers,
            "start_ms":cue.start_ms,"end_ms":cue.end_ms,"text":cue.text}));
    }
    let rendered = if output.is_none() {
        String::new()
    } else if let Some(text) = original {
        annotate(&text, &labels, vtt)?
    } else if vtt {
        write_vtt(&cues)
    } else {
        write_srt(&cues)
    };
    Ok((report, rendered))
}
