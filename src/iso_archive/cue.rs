//! Reading and writing cue sheets.
//!
//! A cue sheet describes the tracks of a disc and the file that holds the
//! sectors. The archive writes one for every dumped disc and reads one when
//! the source of a run is a cue sheet rather than the image itself.

use std::path::{Path, PathBuf};

/// The number of frames in a second of an optical track.
pub const FRAMES_PER_SECOND: u64 = 75;

/// One file a cue sheet points at.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CueFile {
    /// The name of the file, without a directory.
    pub name: String,
    /// The kind of data the file holds, such as `BINARY`.
    pub kind: String,
}

/// One track of a cue sheet.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CueTrack {
    /// The track number.
    pub number: u32,
    /// The track mode, such as `AUDIO` or `MODE1/2352`.
    pub mode: String,
    /// The first frame of the track, counted from the start of the file.
    pub start: u64,
    /// The number of frames before the track.
    pub pregap: u64,
    /// The number of frames after the track.
    pub postgap: u64,
}

/// A parsed cue sheet.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct CueSheet {
    /// The files the sheet points at.
    pub files: Vec<CueFile>,
    /// The tracks the sheet describes.
    pub tracks: Vec<CueTrack>,
    /// The disc title.
    pub title: Option<String>,
    /// The disc performer.
    pub performer: Option<String>,
    /// The catalogue number of the disc.
    pub catalog: Option<String>,
    /// The lines that carry no structure.
    pub remarks: Vec<String>,
}

impl CueSheet {
    /// The file the sheet points at that holds the sectors.
    pub fn sector_file(&self) -> Option<&CueFile> {
        self.files.first()
    }

    /// The start frames of the tracks, in order.
    pub fn track_starts(&self) -> Vec<u64> {
        self.tracks.iter().map(|track| track.start).collect()
    }
}

/// Parse a cue sheet.
pub fn parse(text: &str) -> Result<CueSheet, String> {
    let mut sheet = CueSheet::default();
    let mut track_has_index_01 = false;
    for (number, line) in text.lines().enumerate() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let (keyword, rest) = split_keyword(trimmed);
        match keyword.as_str() {
            "FILE" => {
                let (name, kind) = parse_file(rest)?;
                sheet.files.push(CueFile { name, kind });
            }
            "TRACK" => {
                let mut parts = rest.split_whitespace();
                let number = parts
                    .next()
                    .and_then(|value| value.parse::<u32>().ok())
                    .ok_or_else(|| {
                        format!(
                            "The cue sheet track on line {} carries no number",
                            number + 1
                        )
                    })?;
                let mode = parts.next().unwrap_or("AUDIO").to_owned();
                sheet.tracks.push(CueTrack {
                    number,
                    mode,
                    start: 0,
                    pregap: 0,
                    postgap: 0,
                });
                track_has_index_01 = false;
            }
            "INDEX" => {
                let mut parts = rest.split_whitespace();
                let index_num = parts.next().and_then(|value| value.parse::<u32>().ok());
                let position = parts.next().unwrap_or("00:00:00");
                let frames = parse_position(position).ok_or_else(|| {
                    format!(
                        "The cue sheet index on line {} is not a position",
                        number + 1
                    )
                })?;
                let Some(track) = sheet.tracks.last_mut() else {
                    return Err(format!(
                        "The cue sheet index on line {} names no track",
                        number + 1
                    ));
                };
                if index_num == Some(1) {
                    track.start = frames;
                    track_has_index_01 = true;
                } else if !track_has_index_01 && track.start == 0 {
                    track.start = frames;
                }
            }
            "PREGAP" => {
                let frames = parse_position(rest.trim()).unwrap_or(0);
                if let Some(track) = sheet.tracks.last_mut() {
                    track.pregap = frames;
                }
            }
            "POSTGAP" => {
                let frames = parse_position(rest.trim()).unwrap_or(0);
                if let Some(track) = sheet.tracks.last_mut() {
                    track.postgap = frames;
                }
            }
            "TITLE" => sheet.title = Some(parse_quoted(rest)),
            "PERFORMER" => sheet.performer = Some(parse_quoted(rest)),
            "CATALOG" => sheet.catalog = Some(parse_quoted(rest)),
            "REM" => sheet.remarks.push(rest.trim().to_owned()),
            _ => {}
        }
    }
    if sheet.files.is_empty() {
        return Err("The cue sheet names no file".to_owned());
    }
    Ok(sheet)
}

/// Split a line into its keyword and the rest of the line.
fn split_keyword(line: &str) -> (String, &str) {
    match line.find(char::is_whitespace) {
        Some(index) => (line[..index].to_ascii_uppercase(), line[index..].trim()),
        None => (line.to_ascii_uppercase(), ""),
    }
}

/// Parse the file line of a cue sheet, preserving spaces inside quoted names.
fn parse_file(rest: &str) -> Result<(String, String), String> {
    let trimmed = rest.trim();
    if trimmed.is_empty() {
        return Err("The cue sheet file line names no file".to_owned());
    }
    let (name, after) = if let Some(after_open) = trimmed.strip_prefix('"') {
        let Some(end) = after_open.find('"') else {
            return Err("The cue sheet file name is not closed".to_owned());
        };
        (after_open[..end].to_owned(), after_open[end + 1..].trim())
    } else {
        match trimmed.find(char::is_whitespace) {
            Some(space) => (trimmed[..space].to_owned(), trimmed[space..].trim()),
            None => (trimmed.to_owned(), ""),
        }
    };
    if name.is_empty() {
        return Err("The cue sheet file line names an empty file".to_owned());
    }
    let kind = after
        .split_whitespace()
        .next()
        .unwrap_or("BINARY")
        .to_ascii_uppercase();
    Ok((name, kind))
}

/// Parse a quoted value.
fn parse_quoted(rest: &str) -> String {
    let trimmed = rest.trim();
    if let Some(stripped) = trimmed.strip_prefix('"') {
        if let Some(end) = stripped.find('"') {
            return stripped[..end].to_owned();
        }
    }
    trimmed.to_owned()
}

/// Parse a position in the form `mm:ss:ff`.
pub fn parse_position(text: &str) -> Option<u64> {
    let parts: Vec<&str> = text.trim().split(':').collect();
    if parts.len() != 3 {
        return None;
    }
    let minutes = parts[0].trim().parse::<u64>().ok()?;
    let seconds = parts[1].trim().parse::<u64>().ok()?;
    let frames = parts[2].trim().parse::<u64>().ok()?;
    if seconds >= 60 || frames >= FRAMES_PER_SECOND {
        return None;
    }
    Some((minutes * 60 + seconds) * FRAMES_PER_SECOND + frames)
}

/// Render a position in the form `mm:ss:ff`.
pub fn render_position(frames: u64) -> String {
    let minutes = frames / (60 * FRAMES_PER_SECOND);
    let seconds = (frames / FRAMES_PER_SECOND) % 60;
    let remainder = frames % FRAMES_PER_SECOND;
    format!("{minutes:02}:{seconds:02}:{remainder:02}")
}

/// The mode a cue sheet names for a track of a given framing.
pub fn track_mode(layout_name: &str, audio: bool) -> &'static str {
    if audio {
        return "AUDIO";
    }
    match layout_name {
        "raw2352" => "MODE1/2352",
        "mode2_2336" => "MODE2/2336",
        _ => "MODE1/2048",
    }
}

/// Build the cue sheet of an archived disc.
///
/// The sheet names the file that holds the sectors and the tracks inside it.
/// It carries no remark about the machine or the tool that wrote it.
pub fn build(image_name: &str, layout_name: &str, audio: bool, track_starts: &[u64]) -> String {
    build_with_file_kind(image_name, "BINARY", layout_name, audio, track_starts)
}

/// Build the cue sheet of an archived disc with an explicit CUE `FILE` kind
/// (such as `BINARY` or `MOTOROLA`).
pub fn build_with_file_kind(
    image_name: &str,
    file_kind: &str,
    layout_name: &str,
    audio: bool,
    track_starts: &[u64],
) -> String {
    let mut out = String::new();
    out.push_str(&format!("FILE \"{image_name}\" {file_kind}\n"));
    let starts = if track_starts.is_empty() {
        vec![0u64]
    } else {
        track_starts.to_vec()
    };
    for (index, start) in starts.iter().enumerate() {
        let number = index + 1;
        out.push_str(&format!(
            "  TRACK {number:02} {}\n",
            track_mode(layout_name, audio)
        ));
        out.push_str(&format!("    INDEX 01 {}\n", render_position(*start)));
    }
    out
}

/// Resolve the image a cue sheet points at.
///
/// The name in a cue sheet is a file name, so it is resolved next to the cue
/// sheet itself. A name that reaches outside that directory is refused.
pub fn resolve_image(cue_path: &Path, sheet: &CueSheet) -> Result<PathBuf, String> {
    let file = sheet.sector_file().ok_or("The cue sheet names no file")?;
    let name = Path::new(&file.name);
    if name.components().count() != 1 || name.is_absolute() {
        return Err(format!(
            "The cue sheet names an image outside its own directory: {}",
            file.name
        ));
    }
    let directory = cue_path.parent().unwrap_or_else(|| Path::new("."));
    Ok(directory.join(name))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_cue_sheet_parses() {
        let text = "REM a remark\nFILE \"disc.bin\" BINARY\n  TRACK 01 AUDIO\n    INDEX 01 00:00:00\n  TRACK 02 AUDIO\n    INDEX 01 03:12:45\n";
        let sheet = parse(text).expect("the cue sheet parses");
        assert_eq!(sheet.files.len(), 1);
        assert_eq!(sheet.files[0].name, "disc.bin");
        assert_eq!(sheet.tracks.len(), 2);
        assert_eq!(sheet.tracks[1].start, (3 * 60 + 12) * 75 + 45);
        assert_eq!(sheet.remarks, vec!["a remark".to_owned()]);
    }

    #[test]
    fn positions_round_trip() {
        assert_eq!(parse_position("01:02:03"), Some((62 * 75) + 3));
        assert_eq!(render_position((62 * 75) + 3), "01:02:03");
        assert_eq!(parse_position("01:99:00"), None);
    }

    #[test]
    fn a_built_sheet_names_the_image_and_the_tracks() {
        let text = build("disc.bin", "raw2352", true, &[0, 75 * 60]);
        assert!(text.contains("FILE \"disc.bin\" BINARY"));
        assert!(text.contains("TRACK 01 AUDIO"));
        assert!(text.contains("INDEX 01 01:00:00"));
        let sheet = parse(&text).expect("the built sheet parses");
        assert_eq!(sheet.tracks.len(), 2);
    }

    #[test]
    fn a_sheet_that_names_no_file_is_refused() {
        assert!(parse("REM nothing here\n").is_err());
    }

    #[test]
    fn a_cue_sheet_with_spaces_in_the_file_name_round_trips() {
        let text = build(
            "My Favorite Album (Disc 1).bin",
            "raw2352",
            true,
            &[0, 75 * 10],
        );
        let sheet = parse(&text).expect("quoted file name with spaces parses");
        assert_eq!(sheet.files.len(), 1);
        assert_eq!(sheet.files[0].name, "My Favorite Album (Disc 1).bin");
        assert_eq!(sheet.files[0].kind, "BINARY");
        assert_eq!(sheet.tracks.len(), 2);
        assert_eq!(sheet.tracks[1].start, 75 * 10);

        let motorola = "FILE \"Live Concert 1999.bin\" MOTOROLA\n  TRACK 01 AUDIO\n    INDEX 00 00:00:00\n    INDEX 01 00:02:00\n";
        let parsed = parse(motorola).expect("MOTOROLA sheet with spaces parses");
        assert_eq!(parsed.files[0].name, "Live Concert 1999.bin");
        assert_eq!(parsed.files[0].kind, "MOTOROLA");
        assert_eq!(parsed.tracks[0].start, 150);
    }
}
