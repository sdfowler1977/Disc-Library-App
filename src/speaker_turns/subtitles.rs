//! Keep subtitle payloads on their own clock. Attribute each cue by total
//! overlap per speaker, never by nearest start time or by cue position.
use super::{check, milliseconds, Stop, Turn};
use disc_library::captions_engine::{parse_srt, parse_vtt, write_srt, write_vtt, Cue};
use serde_json::{json, Value};
use std::{collections::BTreeMap, path::Path};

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

fn speaker_for(cue: &Cue, turns: &[Turn], rate: u32) -> Option<usize> {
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
            let entry = overlap
                .entry(t.speaker)
                .or_insert((0u128, std::cmp::Reverse(left)));
            entry.0 += duration;
        }
    }
    overlap
        .into_iter()
        .max_by_key(|(_, score)| *score)
        .map(|(speaker, _)| speaker)
}

/// Preserve WebVTT headers, style and region blocks, comments, identifiers,
/// cue settings and SRT numbering on same-format edits.
fn annotate(document: &str, labels: &[Option<usize>], vtt: bool) -> Result<String, String> {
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
        let label = labels.next().ok_or("Inconsistent subtitle block count")?;
        if let Some(id) = label {
            let line = block
                .get_mut(timing + 1)
                .ok_or("Cannot label an empty subtitle")?;
            line.insert_str(0, &format!("[Speaker {id}] "));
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
    let (mut cues, labels): (Vec<Cue>, Vec<_>) = if let Some(path) = input {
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
                speaker_for(cue, turns, rate).filter(|id| selection.binary_search(id).is_ok()),
            );
        }
        (cues, labels)
    } else {
        turns
            .iter()
            .filter(|t| selection.binary_search(&t.speaker).is_ok())
            .map(|t| {
                (
                    Cue::new(milliseconds(t.start, rate), milliseconds(t.end, rate), ""),
                    Some(t.speaker),
                )
            })
            .unzip()
    };
    let mut report = Vec::new();
    for (cue, &id) in cues.iter_mut().zip(&labels) {
        if let Some(speaker) = id {
            let label = format!("[Speaker {speaker}]");
            cue.text = if cue.text.is_empty() {
                label
            } else {
                format!("{label} {}", cue.text)
            };
        }
        report.push(
            json!({"speaker":id,"start_ms":cue.start_ms,"end_ms":cue.end_ms,"text":cue.text}),
        );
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
