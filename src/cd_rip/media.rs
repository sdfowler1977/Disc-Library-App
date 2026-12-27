//! The media behind a CD-DA: an optical drive, or a disc image on disk.
//!
//! Both answer the same three questions - where the tracks are, what the
//! CD-TEXT says, and what the audio frames sound like - so the rip does not
//! care which one it is reading.

use super::cdtext::{self, CdText};
use super::toc::{msf_to_frame, Toc};
use disc_os_ffi::cdda::{CddaDrive, Msf};
use std::fs::{self, File};
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};

/// The size of one CD-DA audio frame.
pub const FRAME_BYTES: u64 = 2352;

/// How many frames one read asks the media for.
pub const READ_BLOCK_FRAMES: u32 = 75;

/// A CD-DA source the rip can read.
pub trait CddaMedia {
    /// The disc's table of contents.
    fn toc(&mut self) -> Result<Toc, String>;
    /// The disc's CD-TEXT, when it carries any.
    fn cd_text(&mut self) -> Result<Option<CdText>, String>;
    /// Read `frames` raw audio frames starting at `frame`.
    fn read_frames(&mut self, frame: u64, frames: u32) -> Result<Vec<u8>, String>;
    /// Where the media comes from, for the receipt.
    fn describe(&self) -> String;
}

/// The media a rip reads from.
pub enum Source {
    /// A disc image on disk: a `.cue` sheet with its `.bin` and `.cdt`.
    Image(ImageMedia),
    /// An optical drive.
    Drive(DriveMedia),
}

impl Source {
    /// Open the media at `path`.
    ///
    /// A path that names a drive device is read as a drive; a path that
    /// names a `.cue` sheet, a `.bin` beside one, or a directory holding a
    /// single sheet is read as a disc image.
    pub fn open(path: &Path) -> Result<Self, String> {
        let metadata = fs::metadata(path)
            .map_err(|e| format!("Cannot read the CD-DA source {}: {e}", path.display()))?;
        if metadata.is_dir() {
            let sheet = find_sheet_in(path)?;
            return Ok(Source::Image(ImageMedia::open(&sheet)?));
        }
        if !metadata.is_file() {
            return Ok(Source::Drive(DriveMedia::open(path)?));
        }
        let extension = path
            .extension()
            .and_then(|e| e.to_str())
            .unwrap_or_default()
            .to_ascii_lowercase();
        match extension.as_str() {
            "cue" => Ok(Source::Image(ImageMedia::open(path)?)),
            "cdt" => Err(format!(
                "{} carries CD-TEXT only; give the .cue sheet beside it or the optical drive",
                path.display()
            )),
            "bin" | "img" | "raw" => {
                let sheet = sheet_beside(path)?;
                Ok(Source::Image(ImageMedia::open(&sheet)?))
            }
            _ => Err(format!(
                "Cannot tell what kind of CD-DA source {} is; give a .cue sheet or an optical drive",
                path.display()
            )),
        }
    }
}

impl CddaMedia for Source {
    fn toc(&mut self) -> Result<Toc, String> {
        match self {
            Source::Image(image) => image.toc(),
            Source::Drive(drive) => drive.toc(),
        }
    }

    fn cd_text(&mut self) -> Result<Option<CdText>, String> {
        match self {
            Source::Image(image) => image.cd_text(),
            Source::Drive(drive) => drive.cd_text(),
        }
    }

    fn read_frames(&mut self, frame: u64, frames: u32) -> Result<Vec<u8>, String> {
        match self {
            Source::Image(image) => image.read_frames(frame, frames),
            Source::Drive(drive) => drive.read_frames(frame, frames),
        }
    }

    fn describe(&self) -> String {
        match self {
            Source::Image(image) => image.describe(),
            Source::Drive(drive) => drive.describe(),
        }
    }
}

/// The one `.cue` sheet inside a directory.
fn find_sheet_in(dir: &Path) -> Result<PathBuf, String> {
    let mut sheets: Vec<PathBuf> = Vec::new();
    let entries = fs::read_dir(dir)
        .map_err(|e| format!("Cannot read the CD-DA source folder {}: {e}", dir.display()))?;
    for entry in entries.flatten() {
        let path = entry.path();
        if path
            .extension()
            .and_then(|e| e.to_str())
            .is_some_and(|e| e.eq_ignore_ascii_case("cue"))
        {
            sheets.push(path);
        }
    }
    sheets.sort();
    match sheets.len() {
        1 => Ok(sheets.remove(0)),
        0 => Err(format!(
            "the folder {} holds no .cue sheet for the disc image",
            dir.display()
        )),
        _ => Err(format!(
            "the folder {} holds {} .cue sheets; give the one to read",
            dir.display(),
            sheets.len()
        )),
    }
}

/// The `.cue` sheet that sits beside a disc image file.
fn sheet_beside(image: &Path) -> Result<PathBuf, String> {
    let stem = image
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or_default()
        .to_owned();
    let dir = image.parent().unwrap_or_else(|| Path::new("."));
    let candidate = dir.join(format!("{stem}.cue"));
    if candidate.is_file() {
        return Ok(candidate);
    }
    Err(format!(
        "the disc image {} has no .cue sheet beside it, so the tracks are unknown",
        image.display()
    ))
}

/// A disc image: a `.cue` sheet, the `.bin` it names, and the `.cdt` it
/// names.
pub struct ImageMedia {
    cue_path: PathBuf,
    bin_path: PathBuf,
    bin: File,
    cdt_path: Option<PathBuf>,
    toc: Toc,
    total_frames: u64,
    sheet_titles: std::collections::BTreeMap<u8, (Option<String>, Option<String>)>,
    sheet_genre: Option<String>,
    sheet_date: Option<String>,
}

impl ImageMedia {
    /// Open the disc image the `.cue` sheet at `cue_path` describes.
    pub fn open(cue_path: &Path) -> Result<Self, String> {
        let sheet = fs::read_to_string(cue_path)
            .map_err(|e| format!("Cannot read the CUE sheet {}: {e}", cue_path.display()))?;
        let parsed = parse_cue(&sheet)?;
        let base = cue_path.parent().unwrap_or_else(|| Path::new("."));
        let bin_path = crate::disc_mastering::cdda::resolve_contained_cue_reference(
            base,
            &parsed.file_name,
            "FILE",
        )?;
        let cdt_path = match parsed.cdtext_file {
            Some(name) => Some(crate::disc_mastering::cdda::resolve_contained_cue_reference(
                base, &name, "CDTEXTFILE",
            )?),
            None => None,
        };
        let bin = File::open(&bin_path)
            .map_err(|e| format!("Cannot open the disc image {}: {e}", bin_path.display()))?;
        let length = bin
            .metadata()
            .map_err(|e| format!("Cannot size the disc image {}: {e}", bin_path.display()))?
            .len();
        if length % FRAME_BYTES != 0 {
            return Err(format!(
                "the disc image {} holds {length} bytes, which is not a whole number of 2352-byte CD-DA frames",
                bin_path.display()
            ));
        }
        let total_frames = length / FRAME_BYTES;
        let starts: Vec<(u8, u64, Option<u64>, u8)> = parsed
            .tracks
            .iter()
            .map(|t| (t.number, t.index01, t.index00, 1u8))
            .collect();
        if starts.is_empty() {
            return Err(format!(
                "the CUE sheet {} names no track",
                cue_path.display()
            ));
        }
        let toc = Toc::from_starts(&starts, total_frames);
        for track in &toc.tracks {
            if track.start_frame >= total_frames {
                return Err(format!(
                    "track {} of {} starts at frame {} but the disc image holds {total_frames} frames",
                    track.number,
                    cue_path.display(),
                    track.start_frame
                ));
            }
        }
        Ok(Self {
            cue_path: cue_path.to_path_buf(),
            bin_path,
            bin,
            cdt_path,
            toc,
            total_frames,
            sheet_titles: parsed.titles,
            sheet_genre: parsed.genre,
            sheet_date: parsed.date,
        })
    }

    /// The `.cue` sheet the image came from.
    pub fn cue_path(&self) -> &Path {
        &self.cue_path
    }

    /// The `.bin` file the sheet names.
    pub fn bin_path(&self) -> &Path {
        &self.bin_path
    }

    /// The `.cdt` file the sheet names, when it names one.
    pub fn cdt_path(&self) -> Option<&Path> {
        self.cdt_path.as_deref()
    }

    /// The titles and performers the sheet itself carries, used when the
    /// disc carries no CD-TEXT.
    pub fn sheet_titles(&self) -> &std::collections::BTreeMap<u8, (Option<String>, Option<String>)> {
        &self.sheet_titles
    }

    /// The genre the sheet itself carries, used when the disc carries no
    /// CD-TEXT genre.
    pub fn sheet_genre(&self) -> Option<&str> {
        self.sheet_genre.as_deref()
    }

    /// The date the sheet itself carries, used when the disc carries no
    /// year.
    pub fn sheet_date(&self) -> Option<&str> {
        self.sheet_date.as_deref()
    }
}

impl CddaMedia for ImageMedia {
    fn toc(&mut self) -> Result<Toc, String> {
        Ok(self.toc.clone())
    }

    fn cd_text(&mut self) -> Result<Option<CdText>, String> {
        let Some(path) = self.cdt_path.clone() else {
            return Ok(None);
        };
        let bytes = fs::read(&path)
            .map_err(|e| format!("Cannot read the CD-TEXT file {}: {e}", path.display()))?;
        if bytes.is_empty() {
            return Ok(None);
        }
        Ok(Some(cdtext::parse(&bytes)?))
    }

    fn read_frames(&mut self, frame: u64, frames: u32) -> Result<Vec<u8>, String> {
        let wanted = frames as u64 * FRAME_BYTES;
        let offset = frame * FRAME_BYTES;
        if offset + wanted > self.total_frames * FRAME_BYTES {
            return Err(format!(
                "frame {frame} plus {frames} frames runs past the end of {}",
                self.bin_path.display()
            ));
        }
        self.bin
            .seek(SeekFrom::Start(offset))
            .map_err(|e| format!("Cannot seek in {}: {e}", self.bin_path.display()))?;
        let mut buffer = vec![0u8; wanted as usize];
        self.bin
            .read_exact(&mut buffer)
            .map_err(|e| format!("Cannot read {}: {e}", self.bin_path.display()))?;
        Ok(buffer)
    }

    fn describe(&self) -> String {
        format!("disc image {}", self.cue_path.display())
    }
}

/// An optical drive holding a CD-DA.
pub struct DriveMedia {
    device: PathBuf,
    drive: CddaDrive,
}

impl DriveMedia {
    /// Open the optical drive at `device`.
    pub fn open(device: &Path) -> Result<Self, String> {
        let drive = CddaDrive::open(device)
            .map_err(|e| format!("Cannot open the optical drive {}: {e}", device.display()))?;
        Ok(Self {
            device: device.to_path_buf(),
            drive,
        })
    }

    /// The device path.
    pub fn device(&self) -> &Path {
        &self.device
    }
}

impl CddaMedia for DriveMedia {
    fn toc(&mut self) -> Result<Toc, String> {
        let header = self
            .drive
            .toc_header()
            .map_err(|e| format!("Cannot read the table of contents of {}: {e}", self.device.display()))?;
        if header.first_track == 0 || header.last_track < header.first_track {
            return Err(format!(
                "{} reports no playable track range ({}..{})",
                self.device.display(),
                header.first_track,
                header.last_track
            ));
        }
        let mut starts = Vec::new();
        for number in header.first_track..=header.last_track {
            let entry = self.drive.track_address(number).map_err(|e| {
                format!(
                    "Cannot read the address of track {number} from {}: {e}",
                    self.device.display()
                )
            })?;
            starts.push((
                entry.track,
                msf_to_frame(entry.address.minute, entry.address.second, entry.address.frame),
                None,
                1u8,
            ));
        }
        let lead_out = self
            .drive
            .track_address(0xaa)
            .map_err(|e| {
                format!(
                    "Cannot read the lead-out address from {}: {e}",
                    self.device.display()
                )
            })?
            .address;
        let lead_out_frame =
            msf_to_frame(lead_out.minute, lead_out.second, lead_out.frame);
        Ok(Toc::from_starts(&starts, lead_out_frame))
    }

    fn cd_text(&mut self) -> Result<Option<CdText>, String> {
        let bytes = self
            .drive
            .read_cd_text()
            .map_err(|e| format!("Cannot read the CD-TEXT of {}: {e}", self.device.display()))?;
        if bytes.is_empty() {
            return Ok(None);
        }
        Ok(Some(cdtext::parse(&bytes)?))
    }

    fn read_frames(&mut self, frame: u64, frames: u32) -> Result<Vec<u8>, String> {
        let address = frame_to_msf(frame);
        let mut buffer = vec![0u8; frames as usize * FRAME_BYTES as usize];
        self.drive
            .read_audio(address, frames, &mut buffer)
            .map_err(|e| format!("Cannot read the audio of {}: {e}", self.device.display()))?;
        Ok(buffer)
    }

    fn describe(&self) -> String {
        format!("optical drive {}", self.device.display())
    }
}

/// Turn a frame number back into a Red Book address.
fn frame_to_msf(frame: u64) -> Msf {
    Msf {
        minute: (frame / (60 * 75)) as u8,
        second: ((frame / 75) % 60) as u8,
        frame: (frame % 75) as u8,
    }
}

/// One track of a parsed CUE sheet.
#[derive(Debug, Clone)]
struct CueTrack {
    number: u8,
    index01: u64,
    index00: Option<u64>,
}

/// A parsed CUE sheet.
#[derive(Debug, Default)]
struct CueSheet {
    file_name: String,
    cdtext_file: Option<String>,
    tracks: Vec<CueTrack>,
    titles: std::collections::BTreeMap<u8, (Option<String>, Option<String>)>,
    genre: Option<String>,
    date: Option<String>,
}

/// Parse a CUE sheet.
fn parse_cue(sheet: &str) -> Result<CueSheet, String> {
    let mut parsed = CueSheet::default();
    let mut current_track: Option<u8> = None;
    let mut current_title: Option<String> = None;
    let mut current_performer: Option<String> = None;
    // The pregap of the track being read. A sheet gives it either as the
    // address the pregap starts at (`INDEX 00`) or as its own length
    // (`PREGAP`), and both arrive before the track's `INDEX 01`.
    let mut current_index00: Option<u64> = None;
    let mut current_pregap_frames: Option<u64> = None;
    for raw_line in sheet.lines() {
        let line = raw_line.trim();
        if line.is_empty() {
            continue;
        }
        if let Some(rest) = line.strip_prefix("FILE ") {
            let (name, _kind) = split_cue_name(rest)?;
            parsed.file_name = name;
        } else if let Some(rest) = line.strip_prefix("CDTEXTFILE ") {
            let (name, _kind) = split_cue_name(rest)?;
            parsed.cdtext_file = Some(name);
        } else if let Some(rest) = line.strip_prefix("REM ") {
            // A mastering tool records the genre and the date of the disc
            // in the sheet itself.
            let rest = rest.trim();
            if let Some(value) = rest.strip_prefix("GENRE ") {
                parsed.genre = Some(unquote(value).trim().to_owned());
            } else if let Some(value) = rest.strip_prefix("DATE ") {
                parsed.date = Some(unquote(value).trim().to_owned());
            }
        } else if let Some(rest) = line.strip_prefix("TRACK ") {
            let mut parts = rest.split_whitespace();
            let number: u8 = parts
                .next()
                .and_then(|n| n.parse().ok())
                .ok_or_else(|| format!("the CUE sheet names a track without a number: {line:?}"))?;
            let kind = parts.next().unwrap_or_default();
            if !kind.eq_ignore_ascii_case("AUDIO") {
                return Err(format!(
                    "track {number} of the CUE sheet is {kind}, not AUDIO, so the disc is not an audio CD"
                ));
            }
            if let Some(previous) = current_track {
                parsed
                    .titles
                    .insert(previous, (current_title.take(), current_performer.take()));
            }
            current_track = Some(number);
            current_title = None;
            current_performer = None;
            current_index00 = None;
            current_pregap_frames = None;
        } else if let Some(rest) = line.strip_prefix("TITLE ") {
            current_title = Some(unquote(rest).trim().to_owned());
        } else if let Some(rest) = line.strip_prefix("PERFORMER ") {
            current_performer = Some(unquote(rest).trim().to_owned());
        } else if let Some(rest) = line.strip_prefix("INDEX 00 ") {
            current_track.ok_or("the CUE sheet has an INDEX 00 before any track")?;
            current_index00 = Some(cue_msf_to_frame(rest)?);
        } else if let Some(rest) = line.strip_prefix("PREGAP ") {
            current_track.ok_or("the CUE sheet has a PREGAP before any track")?;
            current_pregap_frames = Some(cue_msf_to_frame(rest)?);
        } else if let Some(rest) = line.strip_prefix("INDEX 01 ") {
            let track = current_track.ok_or("the CUE sheet has an INDEX 01 before any track")?;
            let frame = cue_msf_to_frame(rest)?;
            let index00 = current_index00.take().or_else(|| {
                current_pregap_frames
                    .take()
                    .map(|frames| frame.saturating_sub(frames))
            });
            parsed.tracks.push(CueTrack {
                number: track,
                index01: frame,
                index00,
            });
        }
    }
    if let Some(track) = current_track {
        parsed.titles.insert(track, (current_title, current_performer));
    }
    if parsed.file_name.is_empty() {
        return Err("the CUE sheet names no FILE".to_owned());
    }
    parsed.tracks.sort_by_key(|t| t.number);
    Ok(parsed)
}

/// Split a quoted CUE file name from the file type that follows it.
fn split_cue_name(rest: &str) -> Result<(String, String), String> {
    let rest = rest.trim();
    let (name, kind) = if let Some(stripped) = rest.strip_prefix('"') {
        let end = stripped
            .find('"')
            .ok_or_else(|| format!("the CUE sheet names a file without a closing quote: {rest:?}"))?;
        (stripped[..end].to_owned(), stripped[end + 1..].trim().to_owned())
    } else {
        let mut parts = rest.split_whitespace();
        let name = parts.next().unwrap_or_default().to_owned();
        (name, parts.next().unwrap_or_default().to_owned())
    };
    if name.trim().is_empty() {
        return Err(format!("the CUE sheet names an empty file: {rest:?}"));
    }
    Ok((name, kind))
}

/// Strip the quotes from a CUE string value.
fn unquote(value: &str) -> &str {
    let value = value.trim();
    value
        .strip_prefix('"')
        .and_then(|v| v.strip_suffix('"'))
        .unwrap_or(value)
}

/// Turn a CUE `MM:SS:FF` address into a frame number.
fn cue_msf_to_frame(value: &str) -> Result<u64, String> {
    let parts: Vec<&str> = value.trim().split(':').collect();
    if parts.len() != 3 {
        return Err(format!("the CUE sheet holds the address {value:?}, which is not MM:SS:FF"));
    }
    let minute: u64 = parts[0]
        .parse()
        .map_err(|_| format!("the CUE sheet holds the address {value:?}, whose minutes are not a number"))?;
    let second: u64 = parts[1]
        .parse()
        .map_err(|_| format!("the CUE sheet holds the address {value:?}, whose seconds are not a number"))?;
    let frame: u64 = parts[2]
        .parse()
        .map_err(|_| format!("the CUE sheet holds the address {value:?}, whose frames are not a number"))?;
    if second >= 60 || frame >= 75 {
        return Err(format!("the CUE sheet holds the address {value:?}, which is out of range"));
    }
    Ok(minute * 60 * 75 + second * 75 + frame)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_cue_sheet_gives_the_tracks_and_the_names() {
        let sheet = "\
FILE \"album.bin\" BINARY
CDTEXTFILE \"album.cdt\"
  TRACK 01 AUDIO
    TITLE \"Opening\"
    PERFORMER \"The Lantern\"
    INDEX 01 00:00:00
  TRACK 02 AUDIO
    TITLE \"Closing\"
    INDEX 00 00:20:00
    INDEX 01 00:25:00
";
        let parsed = parse_cue(sheet).expect("the sheet parses");
        assert_eq!(parsed.file_name, "album.bin");
        assert_eq!(parsed.cdtext_file.as_deref(), Some("album.cdt"));
        assert_eq!(parsed.tracks.len(), 2);
        assert_eq!(parsed.tracks[0].index01, 0);
        assert_eq!(parsed.tracks[1].index01, 25 * 75);
        assert_eq!(parsed.tracks[1].index00, Some(20 * 75));
        assert_eq!(
            parsed.titles.get(&1).and_then(|t| t.0.clone()),
            Some("Opening".to_owned())
        );
    }

    #[test]
    fn a_pregap_line_gives_the_pregap_its_own_length() {
        let sheet = "FILE \"album.bin\" BINARY\n  TRACK 01 AUDIO\n    PREGAP 00:02:00\n    INDEX 01 00:02:00\n";
        let parsed = parse_cue(sheet).expect("the sheet parses");
        assert_eq!(parsed.tracks[0].index01, 150);
        assert_eq!(parsed.tracks[0].index00, Some(0));
    }

    #[test]
    fn a_sheet_carries_the_genre_and_the_date_of_the_disc() {
        let sheet = "\
REM GENRE \"Ambient\"
REM DATE 2026
FILE \"album.bin\" BINARY
  TRACK 01 AUDIO
    INDEX 01 00:00:00
";
        let parsed = parse_cue(sheet).expect("the sheet parses");
        assert_eq!(parsed.genre.as_deref(), Some("Ambient"));
        assert_eq!(parsed.date.as_deref(), Some("2026"));
    }

    #[test]
    fn a_data_track_is_refused() {
        let sheet = "FILE \"data.bin\" BINARY\n  TRACK 01 MODE1/2352\n    INDEX 01 00:00:00\n";
        assert!(parse_cue(sheet).is_err());
    }

    #[test]
    fn a_frame_number_becomes_a_red_book_address() {
        assert_eq!(
            frame_to_msf(0),
            Msf {
                minute: 0,
                second: 0,
                frame: 0
            }
        );
        assert_eq!(
            frame_to_msf(150),
            Msf {
                minute: 0,
                second: 2,
                frame: 0
            }
        );
        assert_eq!(
            frame_to_msf(4500),
            Msf {
                minute: 1,
                second: 0,
                frame: 0
            }
        );
    }
}
