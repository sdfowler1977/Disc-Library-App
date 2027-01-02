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

#[cfg(test)]
mod tests {
    use super::*;

    fn clock() -> Clock {
        Clock::new((30000, 1001), None).unwrap()
    }

    fn marker(kind: Kind, label: &str, frame: u64, end_frame: Option<u64>) -> Marker {
        Marker {
            kind,
            label: label.into(),
            frame,
            end_frame,
        }
    }

    #[test]
    fn csv_delimiter_accepts_the_published_names_and_single_characters() {
        assert_eq!(parse_csv_delimiter("comma").unwrap(), ',');
        assert_eq!(parse_csv_delimiter("COMMA").unwrap(), ',');
        assert_eq!(parse_csv_delimiter(" semicolon ").unwrap(), ';');
        assert_eq!(parse_csv_delimiter("Tab").unwrap(), '\t');
        assert_eq!(parse_csv_delimiter("PIPE").unwrap(), '|');
        assert_eq!(parse_csv_delimiter(";").unwrap(), ';');
        assert_eq!(parse_csv_delimiter("#").unwrap(), '#');
        assert_eq!(parse_csv_delimiter("，").unwrap(), '，');
        assert_eq!(parse_csv_delimiter("\t").unwrap(), '\t');
        assert!(parse_csv_delimiter("").is_err());
        assert!(parse_csv_delimiter("   ").is_err());
        assert!(parse_csv_delimiter("||").is_err());
        assert!(parse_csv_delimiter("commas").is_err());
        // Double quote conflicts with CSV quoting syntax, and control
        // characters conflict with record boundaries.
        assert!(parse_csv_delimiter("\"").is_err());
        assert!(parse_csv_delimiter("\r").is_err());
        assert!(parse_csv_delimiter("\n").is_err());
        assert!(parse_csv_delimiter("\0").is_err());
    }

    #[test]
    fn csv_fields_escape_delimiters_quotes_and_newlines() {
        assert_eq!(csv_field("plain", ','), "plain");
        assert_eq!(csv_field("héllo wörld", ','), "héllo wörld");
        assert_eq!(csv_field("a,b", ','), "\"a,b\"");
        assert_eq!(csv_field("a;b", ','), "a;b");
        assert_eq!(csv_field("a\tb", '\t'), "\"a\tb\"");
        assert_eq!(csv_field("say \"hi\"", ','), "\"say \"\"hi\"\"\"");
        assert_eq!(csv_field("a\nb", ','), "\"a\nb\"");
        assert_eq!(csv_field("a\rb", ','), "\"a\rb\"");
        assert_eq!(csv_field("a,b", ';'), "a,b");
    }

    #[test]
    fn csv_rows_carry_absolute_frames_timecodes_and_ranges() {
        let clock = clock();
        let start_frame = 100u64;
        let markers = vec![
            marker(Kind::Chapter, "Opening", 0, None),
            marker(Kind::Scene, "héllo, \"world\"", 30, Some(60)),
            marker(Kind::Cut, "ad", 90, None),
        ];
        let mut out: Vec<u8> = Vec::new();
        write_csv(&mut out, &markers, clock, start_frame, ',').unwrap();
        let text = String::from_utf8(out).unwrap();
        assert!(text.ends_with('\n'));
        let lines: Vec<&str> = text.lines().collect();
        assert_eq!(
            lines[0],
            "kind,label,start_frame,end_frame,start_timecode,end_timecode,start_ms,end_ms"
        );
        assert_eq!(
            lines[1],
            format!(
                "chapter,Opening,100,,{},{},{},{}",
                clock.tc(100),
                "",
                clock.ms(100),
                ""
            )
        );
        assert_eq!(
            lines[2],
            format!(
                "scene,\"héllo, \"\"world\"\"\",130,160,{},{},{},{}",
                clock.tc(130),
                clock.tc(160),
                clock.ms(130),
                clock.ms(160)
            )
        );
        assert_eq!(
            lines[3],
            format!(
                "cut,ad,190,,{},{},{},{}",
                clock.tc(190),
                "",
                clock.ms(190),
                ""
            )
        );
    }

    #[test]
    fn csv_delimiter_changes_the_separator_and_the_quoting() {
        let clock = clock();
        let markers = vec![marker(Kind::Scene, "héllo, \"world\"", 30, Some(60))];
        let mut out: Vec<u8> = Vec::new();
        write_csv(&mut out, &markers, clock, 0, ';').unwrap();
        let text = String::from_utf8(out).unwrap();
        let lines: Vec<&str> = text.lines().collect();
        // The header travels on the requested delimiter too.
        assert_eq!(
            lines[0],
            "kind;label;start_frame;end_frame;start_timecode;end_timecode;start_ms;end_ms"
        );
        // The drop-frame clock separates its frames with a semicolon, so the
        // clock readings are quoted on a semicolon delimiter.
        assert_eq!(
            lines[1],
            format!(
                "scene;\"héllo, \"\"world\"\"\";30;60;\"{}\";\"{}\";{};{}",
                clock.tc(30),
                clock.tc(60),
                clock.ms(30),
                clock.ms(60)
            )
        );
        let mut out: Vec<u8> = Vec::new();
        write_csv(&mut out, &markers, clock, 0, '\t').unwrap();
        let text = String::from_utf8(out).unwrap();
        let lines: Vec<&str> = text.lines().collect();
        assert_eq!(
            lines[0],
            "kind\tlabel\tstart_frame\tend_frame\tstart_timecode\tend_timecode\tstart_ms\tend_ms"
        );
        assert!(lines[1].contains("\t\"héllo, \"\"world\"\"\"\t30\t60\t"));
    }

    #[test]
    fn edl_writes_chapter_events_on_the_hour_origin_and_marker_lines() {
        let clock = Clock::new((25, 1), None).unwrap();
        let markers = vec![
            marker(Kind::Chapter, "Opening", 0, None),
            marker(Kind::Chapter, "Act One", 250, Some(500)),
            marker(Kind::Scene, "héllo", 100, None),
            marker(Kind::Cut, "ad", 300, None),
        ];
        let text = edl_document(
            Path::new("movies/Opening.mp4"),
            &markers,
            clock,
            0,
            1000,
            None,
            None,
        )
        .unwrap();
        assert!(text.starts_with("TITLE: Opening\nFCM: NON-DROP FRAME\n\n"));
        // The bare chapter tiles on to the next chapter at frame 250 (10 s);
        // the ranged chapter cuts from frame 250 to frame 500. The source
        // reads from the hour; the record runs on from zero.
        assert!(text.contains("  1  Opening"));
        assert!(text.contains("01:00:00:00 01:00:10:00 00:00:00:00 00:00:10:00"));
        assert!(text.contains("  2  Opening"));
        assert!(text.contains("01:00:10:00 01:00:20:00 00:00:10:00 00:00:20:00"));
        assert!(text.contains("* FROM CLIP NAME: Opening\n"));
        assert!(text.contains("* FROM CLIP NAME: Act One\n"));
        // Scene and cut markers carry no events, only marker lines.
        assert_eq!(text.matches("V     C").count(), 2);
        assert!(text.contains("* MARKER: Opening @ 00:00:00:00 yellow\n"));
        assert!(text.contains("* MARKER: Act One @ 00:00:10:00 yellow 10/1..20/1\n"));
        assert!(text.contains("* MARKER: héllo @ 00:00:04:00 blue\n"));
        assert!(text.contains("* MARKER: ad @ 00:00:12:00 red\n"));
    }

    #[test]
    fn edl_drop_frame_clock_and_unicode_title_come_from_the_export_rate() {
        let clock = Clock::new((25, 1), None).unwrap();
        let markers = vec![marker(Kind::Chapter, "Éclair", 0, None)];
        let text = edl_document(
            Path::new("Éclair.mp4"),
            &markers,
            clock,
            0,
            1000,
            Some(FrameRate((30000, 1001))),
            None,
        )
        .unwrap();
        assert!(text.starts_with("TITLE: Éclair\nFCM: DROP FRAME\n\n"));
        // The 25 fps material re-laid out on the 29.97 drop-frame clock:
        // 1000 frames are 40 s, which lands on frame 1199 of the pull-down
        // grid, labelled 01:00:39;29 from the hour.
        assert!(text.contains("01:00:00;00 01:00:39;29 00:00:00;00 00:00:39;29"));
        assert!(text.contains("* MARKER: Éclair @ 00:00:00;00 yellow\n"));
    }

    #[test]
    fn edl_positions_offset_by_start_frame() {
        let clock = Clock::new((25, 1), None).unwrap();
        let markers = vec![marker(Kind::Chapter, "Opening", 0, None)];
        let text =
            edl_document(Path::new("X.mp4"), &markers, clock, 1000, 500, None, None).unwrap();
        // 1000 frames at 25 fps are 40 s; the media ends 500 frames later.
        assert!(text.contains("01:00:40:00 01:01:00:00 00:00:00:00 00:00:20:00"));
        assert!(text.contains("* MARKER: Opening @ 00:00:40:00 yellow\n"));
    }

    #[test]
    fn edl_same_frame_chapters_collapse_to_one_event() {
        let clock = Clock::new((25, 1), None).unwrap();
        let markers = vec![
            marker(Kind::Chapter, "Same", 10, None),
            marker(Kind::Chapter, "Same", 10, None),
        ];
        let text = edl_document(Path::new("X.mp4"), &markers, clock, 0, 500, None, None).unwrap();
        assert!(text.contains("  1  X"));
        assert!(!text.contains("  2  X"));
        assert_eq!(text.matches("V     C").count(), 1);
    }

    #[test]
    fn edl_refuses_rates_without_a_clock() {
        let clock = Clock::new((25, 1), None).unwrap();
        let markers = vec![marker(Kind::Chapter, "Opening", 0, None)];
        let error = edl_document(
            Path::new("X.mp4"),
            &markers,
            clock,
            0,
            100,
            Some(FrameRate((25, 2))),
            None,
        )
        .unwrap_err();
        assert!(error.contains("carries no clock"));
        assert!(error.contains("export_frame_rate"));
        // The conversion clock itself can carry no clock either.
        let slow = Clock::new((25, 2), None).unwrap();
        let error = edl_document(Path::new("X.mp4"), &[], slow, 0, 100, None, None).unwrap_err();
        assert!(error.contains("25/2 carries no clock"));
    }

    #[test]
    fn edl_respects_explicit_non_drop_frame_setting() {
        let clock = Clock::new((30000, 1001), Some(false)).unwrap();
        let markers = vec![marker(Kind::Chapter, "Opening", 0, None)];
        let text = edl_document(
            Path::new("Show.mp4"),
            &markers,
            clock,
            0,
            9,
            None,
            Some(false),
        )
        .unwrap();
        assert!(
            text.starts_with("TITLE: Show\nFCM: NON-DROP FRAME\n\n"),
            "{text}"
        );
        // Hour origin must be computed in non-drop mode so frame 0 lands at 01:00:00:00.
        assert!(
            text.contains("01:00:00:00 01:00:00:09 00:00:00:00 00:00:00:09"),
            "{text}"
        );
        assert!(
            text.contains("* MARKER: Opening @ 00:00:00:00 yellow\n"),
            "{text}"
        );

        // Explicit drop_frame=false also overrides drop-frame default on an export_frame_rate.
        let pal = Clock::new((25, 1), Some(false)).unwrap();
        let text = edl_document(
            Path::new("Show.mp4"),
            &markers,
            pal,
            0,
            25,
            Some(FrameRate((30000, 1001))),
            Some(false),
        )
        .unwrap();
        assert!(
            text.starts_with("TITLE: Show\nFCM: NON-DROP FRAME\n\n"),
            "{text}"
        );
        assert!(
            text.contains("01:00:00:00 01:00:01:00 00:00:00:00 00:00:01:00"),
            "{text}"
        );

        // Explicit drop_frame=true on a non-drop export_frame_rate is rejected.
        let err = edl_document(
            Path::new("Show.mp4"),
            &markers,
            Clock::new((30000, 1001), Some(true)).unwrap(),
            0,
            9,
            Some(FrameRate((25, 1))),
            Some(true),
        )
        .unwrap_err();
        assert!(err.contains("Drop-frame"), "{err}");
    }

    #[test]
    fn csv_and_edl_accept_start_frames_above_32_bit_xml_limit() {
        let clock = clock();
        let start_frame = u64::from(u32::MAX) + 1;
        let markers = vec![marker(Kind::Chapter, "HighStart", 2, Some(5))];
        let mut out: Vec<u8> = Vec::new();
        write_csv(&mut out, &markers, clock, start_frame, ',').unwrap();
        let csv = String::from_utf8(out).unwrap();
        assert!(
            csv.contains("chapter,HighStart,4294967298,4294967301,"),
            "{csv}"
        );

        let edl = edl_document(
            Path::new("Long.mp4"),
            &markers,
            clock,
            start_frame,
            10,
            None,
            Some(false),
        )
        .unwrap();
        assert!(
            edl.starts_with("TITLE: Long\nFCM: NON-DROP FRAME\n\n"),
            "{edl}"
        );
        assert!(edl.contains("* FROM CLIP NAME: HighStart\n"), "{edl}");
        assert!(edl.contains("00:00:00:00 00:00:00:03"), "{edl}");
    }
}
