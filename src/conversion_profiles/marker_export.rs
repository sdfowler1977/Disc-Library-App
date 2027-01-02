//! The marker sidecar writers: a streamed CSV table and an edit decision
//! list built on the shared [`crate::timeline_edl`] marker model.
//!
//! Both writers carry every marker of a conversion, in order, with exact
//! frames, clock readings and millisecond positions measured on the
//! conversion clock, and every label travels verbatim, Unicode included.
//! The CSV table writes one row per marker with the requested delimiter.
//! The edit decision list turns each chapter into an event that cuts from
//! the hour origin onto a record running on from zero, and carries every
//! marker as a marker comment line with its colour and span.

use super::ingest::{Clock, Kind, Marker};
use super::{FrameRate, R};
use crate::timeline_edl::{
    Edl, EdlEvent, Marker as TimelineMarker, MarkerColor, Rational, Timebase, Timecode,
};
use std::io::Write;
use std::path::Path;

/// Resolve the CSV delimiter control: one of the four published names, or
/// any single character other than the CSV quote character (`"`) or control
/// characters (except a literal tab).
pub(super) fn parse_csv_delimiter(value: &str) -> R<char> {
    if value == "\t" {
        return Ok('\t');
    }
    let trimmed = value.trim();
    match trimmed.to_ascii_lowercase().as_str() {
        "comma" => Ok(','),
        "semicolon" => Ok(';'),
        "tab" => Ok('\t'),
        "pipe" => Ok('|'),
        _ => {
            let mut characters = trimmed.chars();
            match (characters.next(), characters.next()) {
                (Some(character), None) => {
                    if character == '"' || character.is_control() {
                        Err(
                            "The CSV delimiter cannot be a double quote or control character; use comma, semicolon, tab, pipe, or another single character"
                                .into(),
                        )
                    } else {
                        Ok(character)
                    }
                }
                _ => Err(
                    "The CSV delimiter must be one character or comma, semicolon, tab or pipe"
                        .into(),
                ),
            }
        }
    }
}

/// Escape one text for a CSV row: quote it when it holds the delimiter, a
/// quote, a carriage return or a line feed, and double every quote inside.
fn csv_field(value: &str, delimiter: char) -> String {
    if value.contains(delimiter)
        || value.contains('"')
        || value.contains('\r')
        || value.contains('\n')
    {
        format!("\"{}\"", value.replace('"', "\"\""))
    } else {
        value.to_owned()
    }
}

fn kind_name(kind: Kind) -> &'static str {
    match kind {
        Kind::Chapter => "chapter",
        Kind::Cut => "cut",
        Kind::Scene => "scene",
    }
}

/// Stream every marker as one row of a CSV table: its kind, its label, the
/// absolute start and end frames, the clock readings and the millisecond
/// positions of both ends. A point marker leaves the end columns empty.
pub(super) fn write_csv(
    out: &mut impl Write,
    markers: &[Marker],
    clock: Clock,
    start_frame: u64,
    delimiter: char,
) -> R<()> {
    if delimiter == '"' || (delimiter.is_control() && delimiter != '\t') {
        return Err(
            "The CSV delimiter cannot be a double quote or control character; use comma, semicolon, tab, pipe, or another single character"
                .into(),
        );
    }
    let fail = |e: std::io::Error| format!("The CSV sidecar could not be written: {e}");
    let mut header = String::new();
    for (index, name) in [
        "kind",
        "label",
        "start_frame",
        "end_frame",
        "start_timecode",
        "end_timecode",
        "start_ms",
        "end_ms",
    ]
    .iter()
    .enumerate()
    {
        if index > 0 {
            header.push(delimiter);
        }
        header.push_str(name);
    }
    writeln!(out, "{header}").map_err(fail)?;
    for marker in markers {
        let start = start_frame
            .checked_add(marker.frame)
            .ok_or("Marker position overflows the timeline")?;
        let end = marker
            .end_frame
            .map(|end| {
                start_frame
                    .checked_add(end)
                    .ok_or("Marker range overflows the timeline")
            })
            .transpose()?;
        let row = [
            kind_name(marker.kind).to_owned(),
            csv_field(&marker.label, delimiter),
            start.to_string(),
            end.map(|end| end.to_string()).unwrap_or_default(),
            csv_field(&clock.tc(start), delimiter),
            end.map(|end| csv_field(&clock.tc(end), delimiter))
                .unwrap_or_default(),
            clock.ms_u128(start).to_string(),
            end.map(|end| clock.ms_u128(end).to_string())
                .unwrap_or_default(),
        ];
        let mut line = String::new();
        for (index, field) in row.iter().enumerate() {
            if index > 0 {
                line.push(delimiter);
            }
            line.push_str(field);
        }
        writeln!(out, "{line}").map_err(fail)?;
    }
    Ok(())
}

/// The clock an edit decision list is written on: the export frame rate the
/// request names, or the conversion clock when it names none. Supported EDL
/// nominal clock rates are `[12, 24, 25, 30, 48, 50, 60]` fps as defined by
/// [`Timebase::nominal_rate`]; a rate outside that set is refused with the
/// name of the control that fixes it. Explicit `drop_frame = Some(false)`
/// selects non-drop display even on pull-down rates.
pub(super) fn edl_clock(
    rate: Option<FrameRate>,
    clock: Clock,
    drop_frame: Option<bool>,
) -> R<(Rational, bool)> {
    let (num, den) = match rate {
        Some(FrameRate((num, den))) => (num, den),
        None => clock.fps,
    };
    let frame_rate = Rational::new(i64::from(num), i64::from(den));
    let timebase = Timebase::new(frame_rate);
    if timebase.nominal_rate().is_none() {
        return Err(format!(
            "The EDL frame rate {frame_rate} carries no clock; set export_frame_rate to a 12, 24, 25, 30, 48, 50 or 60 fps rate such as [30000, 1001] for 29.97 drop frame"
        ));
    }
    let drop = match drop_frame {
        Some(false) => false,
        Some(true) => {
            if !timebase.drop_frame() {
                return Err(format!(
                    "Drop-frame EDL timecode is not supported for {frame_rate}; use a 29.97 or 59.94 fps rate or set drop_frame to false"
                ));
            }
            true
        }
        None => match rate {
            Some(_) => timebase.drop_frame(),
            None => clock.drop_frame(),
        },
    };
    Ok((frame_rate, drop))
}

/// Build the edit decision list document for one conversion.
///
/// Chapters become events: a chapter carrying an explicit range cuts from
/// its first frame to its last, a bare chapter tiles on to the next chapter
/// or to the end of the media, and the record side runs on from zero while
/// the source reads from the hour, the conventions the shared
/// [`crate::timeline_edl`] edit list carries. Every marker, chapter, scene
/// and cut alike, travels as a marker comment line carrying its raw label,
/// its colour and, for a range, its span. Positions are exact seconds, so
/// an export frame rate re-lays the same material out on its own clock
/// without rounding it away.
pub(super) fn edl_document(
    media: &Path,
    markers: &[Marker],
    clock: Clock,
    start_frame: u64,
    frames: u64,
    rate: Option<FrameRate>,
    drop_frame: Option<bool>,
) -> R<String> {
    let name = media
        .file_stem()
        .and_then(|s| s.to_str())
        .filter(|s| !s.is_empty())
        .unwrap_or("source")
        .to_owned();
    let (frame_rate, drop) = edl_clock(rate, clock, drop_frame)?;
    let timebase = Timebase::new(frame_rate);
    let nominal = i64::from(
        timebase
            .nominal_rate()
            .ok_or("The EDL frame rate carries no clock")?,
    );
    let origin = timebase
        .index_with(Timecode::hour(), drop)
        .map_err(|e| e.to_string())?;
    let source = Timebase::new(Rational::new(
        i64::from(clock.fps.0),
        i64::from(clock.fps.1),
    ));

    // The exact seconds one absolute frame of the conversion holds.
    let seconds_of = |frame: u64| -> R<Rational> {
        let index =
            i64::try_from(frame).map_err(|_| "Marker position overflows the clock".to_string())?;
        Rational::from_int(index)
            .checked_div(&source.fps())
            .ok_or_else(|| "Marker position overflows the clock".to_string())
    };
    let edl_index = |seconds: Rational| -> R<i64> {
        let scaled = seconds
            .checked_mul(&timebase.fps())
            .ok_or_else(|| "Marker position overflows the clock".to_string())?;
        Ok(scaled.round())
    };
    let timecode_at = |index: i64| -> R<Timecode> {
        if index < 0 {
            return Err("Marker position precedes the EDL clock".into());
        }
        // `Timecode.hours` is stored as a `u32` in `timeline_edl::Timecode`.
        let max_seconds = i128::from(u32::MAX) * 3600 + 3599;
        if i128::from(index) / i128::from(nominal) > max_seconds {
            return Err("Marker position overflows the EDL timecode clock".into());
        }
        timebase
            .timecode_with(index, drop)
            .map_err(|e| e.to_string())
    };
    let absolute = |frame: u64| -> R<u64> {
        start_frame
            .checked_add(frame)
            .ok_or_else(|| "Marker position overflows the timeline".to_string())
    };
    let color = |kind: Kind| match kind {
        Kind::Chapter => MarkerColor::Yellow,
        Kind::Scene => MarkerColor::Blue,
        Kind::Cut => MarkerColor::Red,
    };

    // One event per chapter: an explicit range wins; a bare chapter tiles
    // on to the next chapter, or to the end of the media when none follows.
    let chapters: Vec<usize> = markers
        .iter()
        .enumerate()
        .filter(|(_, marker)| marker.kind == Kind::Chapter)
        .map(|(index, _)| index)
        .collect();
    let mut events = Vec::new();
    let mut record = 0i64;
    for (position, &index) in chapters.iter().enumerate() {
        let marker = &markers[index];
        let start = absolute(marker.frame)?;
        let end = match marker.end_frame {
            Some(end) => absolute(end)?,
            None => match chapters.get(position + 1) {
                Some(&next) => absolute(markers[next].frame)?,
                None => start_frame
                    .checked_add(frames)
                    .ok_or("The timeline overflows the clock")?,
            },
        };
        let start_index = edl_index(seconds_of(start)?)?;
        let end_index = edl_index(seconds_of(end)?)?;
        let duration = end_index
            .checked_sub(start_index)
            .ok_or("Marker range overflows the clock")?;
        if duration < 1 {
            continue;
        }
        let source_in_idx = start_index
            .checked_add(origin)
            .ok_or("Marker position overflows the clock")?;
        let source_out_idx = end_index
            .checked_add(origin)
            .ok_or("Marker position overflows the clock")?;
        let record_out_idx = record
            .checked_add(duration)
            .ok_or("EDL record position overflows the clock")?;
        let number = u32::try_from(events.len() + 1)
            .map_err(|_| "EDL event count exceeds 32-bit event index".to_string())?;
        events.push(EdlEvent {
            number,
            reel: name.clone(),
            track: "V".to_owned(),
            transition: "C".to_owned(),
            filler: String::new(),
            source_in: timecode_at(source_in_idx)?,
            source_out: timecode_at(source_out_idx)?,
            record_in: timecode_at(record)?,
            record_out: timecode_at(record_out_idx)?,
            comment: Some(format!("FROM CLIP NAME: {}", marker.label)),
            sequence: None,
        });
        record = record_out_idx;
    }

    // Every marker travels as a marker line: the raw label, the exact
    // position in seconds, the colour of its kind and the span of its range.
    let notes = markers
        .iter()
        .map(|marker| {
            let position = seconds_of(absolute(marker.frame)?)?;
            let _ = timecode_at(edl_index(position)?)?;
            let range = match marker.end_frame {
                Some(end) => Some((position, seconds_of(absolute(end)?)?)),
                None => None,
            };
            Ok(TimelineMarker {
                name: marker.label.clone(),
                position,
                range,
                color: color(marker.kind),
            })
        })
        .collect::<R<Vec<_>>>()?;

    let edl = Edl {
        title: name,
        frame_rate,
        drop_frame: drop,
        events,
        markers: notes,
        comments: Vec::new(),
    };
    Ok(edl.to_text())
}

