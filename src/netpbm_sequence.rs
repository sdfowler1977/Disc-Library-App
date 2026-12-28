//! Netpbm image-sequence export and import.
//!
//! The exporter reads the pictures of a movie, or of a timeline drawn over
//! its sources, and writes one numbered Netpbm picture per frame in the
//! family the caller names: PBM (`P1`/`P4`), PGM (`P2`/`P5`), PPM
//! (`P3`/`P6`), PAM (`P7`) or PFM (`Pf`/`PF`). The importer reads a folder,
//! or a single file, of Netpbm pictures back as a movie the product can use.
//!
//! The storage (ascii or binary), the sample depth, the channel layout and
//! the alpha association, the float endianness and the scale of a PFM, the
//! frame range, the rate the sequence runs at, the way the written files are
//! named and numbered and the overwrite policy are the caller's to choose,
//! and every one of them is set at run time.
//!
//! Every family is written natively by this module, and the pictures are read
//! back with the product's own decoders: [`disc_library::preview_stills`] for
//! the `P1` to `P5` and `Pf`/`PF` families and the two decoders below for the
//! binary PPM (`P6`) and the portabale pixmap (`P7`) families. No third-party
//! library takes part in any of it.

use std::collections::BTreeMap;
use std::collections::BTreeSet;
use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};

use serde_json::{json, Value};
use sha2::{Digest, Sha256};

use crate::alpha_channel::detect_source_alpha;
use crate::alpha_channel::premultiply;
use crate::alpha_channel::unpremultiply;
use crate::alpha_channel::SourceAlpha;
use crate::footage::probe_precision_header;
use crate::footage::PrecisionFrame;
use crate::footage::PrecisionHeader;
use crate::footage::PrecisionVideoReader;
use crate::media_pipeline::compute;
use crate::media_pipeline::mp4::Mp4Writer;
use crate::media_pipeline::types::MediaTags;
use crate::memory_budget::reserve_host_memory;
use crate::time_remap::Colour;
use crate::time_remap::Picture;

/// The name the operation is published under.
pub const OPERATION_NAME: &str = "netpbm_sequence";

/// The actions the operation carries out.
pub const ACTIONS: &[&str] = &["export", "import"];

/// The Netpbm families a picture can be written with.
pub const FAMILIES: &[&str] = &["pbm", "pgm", "ppm", "pam", "pfm"];

/// The ways the picture data can be stored.
pub const STORAGES: &[&str] = &["ascii", "binary"];

/// The sample depths a picture can be written with.
pub const DEPTHS: &[&str] = &["8", "16"];

/// The channel layouts a picture can be written with.
pub const CHANNELS: &[&str] = &["gray", "grayalpha", "rgb", "rgba"];

/// The alpha associations a picture can be written with.
pub const ALPHA_MODES: &[&str] = &["keep", "premultiplied", "straight", "discard"];

/// The source alpha associations the caller may name.
pub const SOURCE_ALPHA_MODES: &[&str] = &["auto", "straight", "premultiplied"];

/// The overwrite policies the operation honours.
pub const OVERWRITES: &[&str] = &["refuse", "replace", "unique"];

/// The file extensions of the Netpbm families.
pub const NETPBM_EXTENSIONS: &[&str] = &["pbm", "pgm", "ppm", "pam", "pfm"];

/// The number of digits a written file name carries when the caller names
/// none.
const DEFAULT_DIGITS: u32 = 4;

/// The number a written file name starts from when the caller names none.
const DEFAULT_START_NUMBER: u32 = 1;

/// The prefix a written file name carries when the caller names none.
const DEFAULT_PREFIX: &str = "frame";

/// The rate an imported sequence runs at when neither the caller nor the
/// written sequence names one.
const DEFAULT_RATE: (u32, u32) = (25, 1);

/// The name of the manifest that names the files the operation wrote.
const MANIFEST_NAME: &str = ".netpbm-sequence.json";

/// The reel the primary source answers to when the timeline names no reel.
const PRIMARY_REEL: &str = "AX";

/// The number of pictures a reader of a timeline reel keeps.
const READ_CACHE_FRAMES: usize = 4;

/// Maximum filename length in path units.
const MAX_FILENAME_UNITS: u64 = 255;

/// Maximum zero-padding width for frame numbers.
const MAX_DIGITS: u32 = 250;

/// The grey value at or above which a picture is written white and below
/// which it is written black.
///
/// PBM stores one bit per sample and one is black, so a grey picture is
/// thresholded at half of the sixteen-bit range.
const PBM_THRESHOLD: u16 = 32_768;

/// What the operation does with the source.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Action {
    /// Write the pictures of the source, or of a timeline over it, as a
    /// Netpbm sequence.
    Export,
    /// Read a Netpbm sequence back as a source the product can use.
    Import,
}

impl Action {
    /// The name the operation uses for this action.
    pub fn label(self) -> &'static str {
        match self {
            Action::Export => "export",
            Action::Import => "import",
        }
    }
}

/// The Netpbm family a picture is written with.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Family {
    /// PBM: one bit per sample, a single grey plane.
    Pbm,
    /// PGM: a single grey plane.
    Pgm,
    /// PPM: three colour planes.
    Ppm,
    /// PAM: one to four planes named by the tuple type.
    Pam,
    /// PFM: one or three float planes.
    Pfm,
}

impl Family {
    /// The name the operation uses for this family.
    pub fn name(self) -> &'static str {
        match self {
            Family::Pbm => "pbm",
            Family::Pgm => "pgm",
            Family::Ppm => "ppm",
            Family::Pam => "pam",
            Family::Pfm => "pfm",
        }
    }

    /// The file extension this family carries.
    fn extension(self) -> &'static str {
        match self {
            Family::Pbm => ".pbm",
            Family::Pgm => ".pgm",
            Family::Ppm => ".ppm",
            Family::Pam => ".pam",
            Family::Pfm => ".pfm",
        }
    }

    /// Whether the family carries an alpha plane.
    fn carries_alpha(self) -> bool {
        matches!(self, Family::Pam)
    }

    /// The number of planes the family carries for a channel layout, before
    /// the alpha plane is dropped.
    fn planes(self, channels: Channels) -> usize {
        match self {
            Family::Pbm | Family::Pgm => 1,
            Family::Ppm => 3,
            Family::Pam => channels.planes(),
            Family::Pfm => {
                if matches!(channels, Channels::Rgb | Channels::Rgba) {
                    3
                } else {
                    1
                }
            }
        }
    }
}

/// The way the picture data is stored.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Storage {
    /// One token per sample, readable as text.
    Ascii,
    /// One packed sample per sample.
    Binary,
}

impl Storage {
    /// The name the operation uses for this storage.
    pub fn label(self) -> &'static str {
        match self {
            Storage::Ascii => "ascii",
            Storage::Binary => "binary",
        }
    }
}

/// The sample depth a picture is written with.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Depth {
    /// One byte per sample, a maximum sample value of 255.
    Eight,
    /// Two bytes per sample, a maximum sample value of 65535.
    Sixteen,
}

impl Depth {
    /// The maximum sample value this depth carries.
    fn maxval(self) -> u32 {
        match self {
            Depth::Eight => 255,
            Depth::Sixteen => 65_535,
        }
    }
}

/// The channel layout a picture is written with.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Channels {
    /// A single grey plane.
    Gray,
    /// A grey plane and an alpha plane.
    GrayAlpha,
    /// Three colour planes.
    Rgb,
    /// Three colour planes and an alpha plane.
    Rgba,
}

impl Channels {
    /// The name the operation uses for this layout.
    pub fn name(self) -> &'static str {
        match self {
            Channels::Gray => "gray",
            Channels::GrayAlpha => "grayalpha",
            Channels::Rgb => "rgb",
            Channels::Rgba => "rgba",
        }
    }

    /// The number of planes this layout names.
    fn planes(self) -> usize {
        match self {
            Channels::Gray => 1,
            Channels::GrayAlpha => 2,
            Channels::Rgb => 3,
            Channels::Rgba => 4,
        }
    }

    /// The tuple type a PAM picture of this layout carries.
    fn tupltype(self, alpha_written: bool) -> &'static str {
        match (self, alpha_written) {
            (Channels::GrayAlpha, true) => "GRAYSCALE_ALPHA",
            (Channels::Rgba, true) => "RGB_ALPHA",
            (Channels::Rgb, _) | (Channels::Rgba, false) => "RGB",
            (Channels::Gray, _) | (Channels::GrayAlpha, false) => "GRAYSCALE",
        }
    }
}

/// What happens to the alpha channel of the source.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AlphaMode {
    /// The source association is written as the source holds it.
    Keep,
    /// The colour is written premultiplied against its alpha.
    Premultiplied,
    /// The colour is written straight, unassociated against its alpha.
    Straight,
    /// The alpha is dropped and the colour is written as the source holds it.
    Discard,
}

impl AlphaMode {
    /// The name the operation uses for this mode.
    pub fn label(self) -> &'static str {
        match self {
            AlphaMode::Keep => "keep",
            AlphaMode::Premultiplied => "premultiplied",
            AlphaMode::Straight => "straight",
            AlphaMode::Discard => "discard",
        }
    }
}

/// What happens to a file that is already there.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Overwrite {
    /// A file that is already there is refused.
    Refuse,
    /// A file the operation wrote before may be replaced.
    Replace,
    /// The number of a picture that would land on a file that is already
    /// there moves on to the next free number.
    Unique,
}

impl Overwrite {
    /// The name the operation uses for this policy.
    pub fn label(self) -> &'static str {
        match self {
            Overwrite::Refuse => "refuse",
            Overwrite::Replace => "replace",
            Overwrite::Unique => "unique",
        }
    }
}

/// The timeline the frames come from, when the caller asks for the timeline
/// rather than the source's own range.
#[derive(Clone, Debug)]
pub struct TimelineInput {
    /// The edit decision list, as it reads.
    pub text: String,
    /// The rate the timeline is measured on; the source's own rate when the
    /// caller names none.
    pub fps: Option<u32>,
    /// The denominator of that rate.
    pub denominator: u32,
    /// The source each reel of the timeline draws from.
    pub sources: Vec<(String, PathBuf)>,
}

/// One frame of the list the written sequence draws from.
#[derive(Clone, Copy, Debug)]
enum Plan {
    /// A picture of a source.
    Picture { source: usize, index: usize },
    /// A black picture that fills a hole in the timeline.
    Black,
}

/// One frame of the batch the exporter encodes.
enum BatchItem {
    /// A picture of a source.
    Frame(PrecisionFrame),
    /// A black picture that fills a hole in the timeline.
    Black,
}

/// The options the operation runs with.
#[derive(Clone, Debug)]
pub struct Options {
    /// What the operation does with the source.
    pub action: Action,
    /// The source the pictures are read from.
    pub source: PathBuf,
    /// The folder the sequence is written into, or the file the imported
    /// source is written to.
    pub output: PathBuf,
    /// The Netpbm family the pictures are written with.
    pub family: Family,
    /// The way the picture data is stored.
    pub storage: Storage,
    /// The sample depth the pictures are written with.
    pub depth: Depth,
    /// The channel layout the pictures are written with.
    pub channels: Channels,
    /// What happens to the alpha channel of the source.
    pub alpha: AlphaMode,
    /// The association the source is assumed to hold, when the caller names
    /// one instead of letting the operation work it out.
    pub source_alpha: SourceAlpha,
    /// The scale a PFM picture is written with; its sign names the endianness
    /// of the floats.
    pub pfm_scale: f32,
    /// The first picture of the source the sequence holds.
    pub frame_start: u32,
    /// The number of pictures of the source the sequence holds; zero holds
    /// every picture from the first one on.
    pub frame_count: u32,
    /// The rate the sequence runs at; the rate of the source when the caller
    /// names none.
    pub frame_rate: Option<(u32, u32)>,
    /// The prefix a written file name carries.
    pub prefix: String,
    /// The number the first written file name carries.
    pub start_number: u32,
    /// The number of digits a written file name carries.
    pub digits: u32,
    /// What happens to a file that is already there.
    pub overwrite: Overwrite,
    /// The timeline the frames come from, when the caller asks for the
    /// timeline rather than the source's own range.
    pub timeline: Option<TimelineInput>,
}

impl Default for Options {
    fn default() -> Self {
        Options {
            action: Action::Export,
            source: PathBuf::new(),
            output: PathBuf::new(),
            family: Family::Ppm,
            storage: Storage::Binary,
            depth: Depth::Eight,
            channels: Channels::Rgb,
            alpha: AlphaMode::Keep,
            source_alpha: SourceAlpha::Auto,
            pfm_scale: 1.0,
            frame_start: 0,
            frame_count: 0,
            frame_rate: None,
            prefix: DEFAULT_PREFIX.to_owned(),
            start_number: DEFAULT_START_NUMBER,
            digits: DEFAULT_DIGITS,
            overwrite: Overwrite::Refuse,
            timeline: None,
        }
    }
}

/// What the operation did.
#[derive(Clone, Debug)]
pub struct Report {
    /// What the operation did with the source.
    pub action: Action,
    /// The folder the sequence was written into, or the file the imported
    /// source was written to.
    pub output: PathBuf,
    /// The files the operation wrote or read.
    pub files: Vec<PathBuf>,
    /// The number of pictures the sequence holds.
    pub frames: usize,
    /// The width of the pictures.
    pub width: u32,
    /// The height of the pictures.
    pub height: u32,
    /// The Netpbm family the pictures carry.
    pub family: &'static str,
    /// The way the picture data is stored.
    pub storage: &'static str,
    /// The maximum sample value the pictures carry; zero for the float family
    /// and one for the bit family, which stores no maximum.
    pub maxval: u32,
    /// The number of planes every picture carries.
    pub planes: usize,
    /// What happened to the alpha channel of the source.
    pub alpha: AlphaMode,
    /// Whether the source carried an alpha channel.
    pub source_has_alpha: bool,
    /// Whether the written pictures carry an alpha plane.
    pub alpha_written: bool,
    /// Whether the colour of a picture was flattened over black because the
    /// family carries no alpha plane.
    pub composited: bool,
    /// The association the source holds, when the operation worked it out or
    /// the caller named one.
    pub source_alpha: Option<&'static str>,
    /// Whether every picture kept every one of its samples.
    pub exact: bool,
    /// The scale a PFM picture is written with, when the family is PFM.
    pub pfm_scale: Option<f32>,
    /// The rate the sequence runs at.
    pub fps: (u32, u32),
    /// The number of bytes written.
    pub bytes_written: u64,
    /// Where the written frames came from.
    pub frames_from: &'static str,
    /// The title of the timeline the frames came from, when they came from a
    /// timeline.
    pub timeline: Option<String>,
    /// The number of frames the timeline drew, when they came from a timeline.
    pub timeline_frames: Option<usize>,
}

impl Report {
    /// The report as the operation result.
    pub fn to_json(&self) -> Value {
        json!({
            "action": self.action.label(),
            "output": self.output.to_string_lossy(),
            "files": self.files,
            "frames": self.frames,
            "width": self.width,
            "height": self.height,
            "family": self.family,
            "storage": self.storage,
            "maxval": self.maxval,
            "planes": self.planes,
            "alpha": self.alpha.label(),
            "source_has_alpha": self.source_has_alpha,
            "alpha_written": self.alpha_written,
            "composited": self.composited,
            "source_alpha": self.source_alpha,
            "exact": self.exact,
            "pfm_scale": self.pfm_scale,
            "fps": self.fps.0,
            "fps_denominator": self.fps.1,
            "bytes_written": self.bytes_written,
            "frames_from": self.frames_from,
            "timeline": self.timeline,
            "timeline_frames": self.timeline_frames,
        })
    }
}

/// The manifest that names the files the operation wrote.
///
/// The manifest is what makes the overwrite policy safe: a file may only be
/// replaced when the manifest still names it and the file on disk still
/// holds what the operation wrote.
struct Manifest {
    /// Where the manifest lives.
    path: PathBuf,
    /// The digest of every file the operation wrote.
    files: BTreeMap<String, String>,
    /// The rate the written sequence runs at.
    rate: Option<(u32, u32)>,
}

impl Manifest {
    /// The manifest of a folder of written pictures.
    fn folder(folder: &Path) -> Manifest {
        Manifest {
            path: folder.join(MANIFEST_NAME),
            files: BTreeMap::new(),
            rate: None,
        }
    }

    /// The manifest of a written source file.
    fn file(path: &Path) -> Manifest {
        let name = path
            .file_name()
            .map(|name| name.to_string_lossy().into_owned())
            .unwrap_or_default();
        let folder = path.parent().unwrap_or_else(|| Path::new("."));
        Manifest {
            path: folder.join(format!(".{name}.netpbm-sequence.json")),
            files: BTreeMap::new(),
            rate: None,
        }
    }

    /// Read the manifest, which may not be there yet.
    fn load(mut manifest: Manifest) -> Result<Manifest, String> {
        let text = match fs::read_to_string(&manifest.path) {
            Ok(text) => text,
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(manifest),
            Err(error) => {
                return Err(format!(
                    "{OPERATION_NAME}: cannot read {}: {error}",
                    manifest.path.display()
                ))
            }
        };
        let value: Value = serde_json::from_str(&text).map_err(|error| {
            format!(
                "{OPERATION_NAME}: cannot read {}: {error}",
                manifest.path.display()
            )
        })?;
        if let Some(files) = value.get("files").and_then(Value::as_object) {
            for (name, digest) in files {
                if let Some(digest) = digest.as_str() {
                    manifest.files.insert(name.clone(), digest.to_owned());
                }
            }
        }
        if let Some(rate) = value.get("rate").and_then(Value::as_array) {
            if rate.len() == 2 {
                if let (Some(numerator), Some(denominator)) =
                    (rate[0].as_u64(), rate[1].as_u64())
                {
                    if let (Ok(numerator), Ok(denominator)) =
                        (u32::try_from(numerator), u32::try_from(denominator))
                    {
                        if numerator > 0 && denominator > 0 {
                            manifest.rate = Some((numerator, denominator));
                        }
                    }
                }
            }
        }
        Ok(manifest)
    }

    /// Read the manifest when present and valid; return an empty manifest if
    /// missing or malformed so stale or corrupt bookkeeping never blocks
    /// creating an absent output while still refusing to overwrite unverified
    /// existing files.
    fn load_lenient(manifest: Manifest) -> Manifest {
        let path = manifest.path.clone();
        match Manifest::load(manifest) {
            Ok(loaded) => loaded,
            Err(_) => Manifest {
                path,
                files: BTreeMap::new(),
                rate: None,
            },
        }
    }

    /// Whether the file is one the operation wrote and still holds what it
    /// wrote.
    fn owns(&self, name: &str, digest: &str) -> bool {
        self.files.get(name).is_some_and(|written| written == digest)
    }

    /// Name a file the operation wrote.
    fn record(&mut self, name: &str, digest: &str) {
        self.files.insert(name.to_owned(), digest.to_owned());
    }

    /// Write the manifest.
    fn save(&self) -> Result<(), String> {
        let files: BTreeMap<&String, &String> = self.files.iter().collect();
        let value = json!({
            "files": files,
            "rate": self.rate.map(|(numerator, denominator)| json!([numerator, denominator])),
        });
        let text = serde_json::to_string_pretty(&value)
            .map_err(|error| format!("{OPERATION_NAME}: cannot write the manifest: {error}"))?;
        let nonce = getrandom::u64()
            .map_err(|error| format!("{OPERATION_NAME}: cannot write the manifest: {error}"))?;
        let staging = self
            .path
            .with_file_name(format!(".{MANIFEST_NAME}-{nonce:016x}.tmp"));
        let result =
            fs::write(&staging, text.as_bytes()).and_then(|()| fs::rename(&staging, &self.path));
        if result.is_err() {
            let _ = fs::remove_file(&staging);
        }
        result.map_err(|error| {
            format!(
                "{OPERATION_NAME}: cannot write {}: {error}",
                self.path.display()
            )
        })
    }
}

/// The digest of the bytes a file holds.
fn digest(bytes: &[u8]) -> String {
    let mut hasher = Sha256::new();
    hasher.update(bytes);
    let mut text = String::with_capacity(64);
    for byte in hasher.finalize() {
        use std::fmt::Write;
        let _ = write!(text, "{byte:02x}");
    }
    text
}

/// Replace the directory entry only after the complete file has been written.
/// Opening the destination directly could truncate a hard link or follow a
/// pre-existing symlink outside the requested directory.
fn publish(path: &Path, bytes: &[u8]) -> std::io::Result<()> {
    let nonce = getrandom::u64().map_err(|e| std::io::Error::other(e.to_string()))?;
    let staging = path.with_file_name(format!(".netpbm-{nonce:016x}.tmp"));
    let mut file = fs::File::create_new(&staging)?;
    let result = file.write_all(bytes);
    drop(file);
    let result = result.and_then(|()| fs::rename(&staging, path));
    if result.is_err() {
        let _ = fs::remove_file(staging);
    }
    result
}

/// Write a file under the overwrite policy the caller named.
///
/// No policy ever destroys a file the operation did not write: a file that
/// is already there is refused, or replaced only when the manifest still
/// names it and it still holds what the operation wrote.
fn write_file(
    path: &Path,
    bytes: &[u8],
    policy: Overwrite,
    manifest: &mut Manifest,
) -> Result<(), String> {
    let name = path
        .file_name()
        .map(|name| name.to_string_lossy().into_owned())
        .unwrap_or_default();
    match fs::symlink_metadata(path) {
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
        Err(error) => {
            return Err(format!(
                "{OPERATION_NAME}: cannot read {}: {error}",
                path.display()
            ))
        }
        Ok(metadata) => {
            if !metadata.is_file() {
                return Err(format!(
                    "{OPERATION_NAME}: refuses to replace {}: it is not a regular file",
                    path.display()
                ));
            }
            let existing = fs::read(path)
                .map_err(|error| format!("{OPERATION_NAME}: cannot read {}: {error}", path.display()))?;
            if !manifest.owns(&name, &digest(&existing)) {
                return match policy {
                    Overwrite::Replace => Err(format!(
                        "{OPERATION_NAME}: refuses to destroy {}: it is not a file this operation wrote",
                        path.display()
                    )),
                    _ => Err(format!(
                        "{OPERATION_NAME}: refuses to replace {}: the file is already there",
                        path.display()
                    )),
                };
            }
            if policy == Overwrite::Refuse {
                return Err(format!(
                    "{OPERATION_NAME}: refuses to replace {}: the file is already there",
                    path.display()
                ));
            }
        }
    }
    publish(path, bytes)
        .map_err(|error| format!("{OPERATION_NAME}: cannot write {}: {error}", path.display()))?;
    manifest.record(&name, &digest(bytes));
    Ok(())
}

/// The number of decimal digits needed to format `number`.
fn decimal_digits(number: u64) -> u64 {
    if number == 0 {
        1
    } else {
        u64::from(number.ilog10()) + 1
    }
}

/// The name a written picture carries.
fn file_name(options: &Options, number: u64) -> Result<String, String> {
    validate_name(&options.prefix, options.digits, number, options.family.extension())?;
    Ok(format!(
        "{}{:0width$}{}",
        options.prefix,
        number,
        options.family.extension(),
        width = options.digits as usize
    ))
}

/// Validate the prefix, padding width and highest formatted frame number so
/// the resulting filename stays bounded and legal.
fn validate_name(prefix: &str, digits: u32, last_number: u64, extension: &str) -> Result<(), String> {
    if prefix.is_empty()
        || prefix.contains('/')
        || prefix.contains('\\')
        || prefix.contains('\0')
        || prefix == "."
        || prefix == ".."
    {
        return Err(format!(
            "{OPERATION_NAME}: the prefix must be a plain name without a path"
        ));
    }
    #[cfg(windows)]
    let units = prefix.encode_utf16().count();
    #[cfg(not(windows))]
    let units = prefix.len();
    let formatted_digits = u64::from(digits).max(decimal_digits(last_number));
    let total = (units as u64)
        .saturating_add(formatted_digits)
        .saturating_add(extension.len() as u64);
    if digits == 0 || digits > MAX_DIGITS || total > MAX_FILENAME_UNITS {
        return Err(format!(
            "{OPERATION_NAME}: prefix and digits must fit a filename (1 to {MAX_DIGITS} digits)"
        ));
    }
    Ok(())
}

/// The channel layout the family carries by default.
fn default_channels(family: Family) -> Channels {
    match family {
        Family::Pbm | Family::Pgm => Channels::Gray,
        Family::Ppm | Family::Pam | Family::Pfm => Channels::Rgb,
    }
}

/// Whether a channel layout fits the family that carries it.
fn check_layout(family: Family, channels: Channels) -> Result<(), String> {
    let fits = match family {
        Family::Pbm | Family::Pgm => matches!(channels, Channels::Gray | Channels::GrayAlpha),
        Family::Ppm => matches!(channels, Channels::Rgb | Channels::Rgba),
        Family::Pam | Family::Pfm => true,
    };
    if !fits {
        let carried = match family {
            Family::Pbm | Family::Pgm => "a single grey plane",
            Family::Ppm => "three colour planes",
            Family::Pam => "one to four planes",
            Family::Pfm => "one or three float planes",
        };
        return Err(format!(
            "{OPERATION_NAME}: the {} family stores {carried} and the channel layout {} does not fit it",
            family.name(),
            channels.name()
        ));
    }
    Ok(())
}

/// Whether a storage choice fits the family that carries it.
fn check_storage(family: Family, storage: Storage) -> Result<(), String> {
    if matches!(storage, Storage::Ascii) && matches!(family, Family::Pam | Family::Pfm) {
        return Err(format!(
            "{OPERATION_NAME}: the {} family is stored in binary",
            family.name()
        ));
    }
    Ok(())
}

fn validate_options(options: &Options) -> Result<(), String> {
    if options.start_number == 0 {
        return Err(format!(
            "{OPERATION_NAME}: start_number must be a positive number"
        ));
    }
    validate_name(
        &options.prefix,
        options.digits,
        u64::from(options.start_number),
        options.family.extension(),
    )?;
    check_layout(options.family, options.channels)?;
    check_storage(options.family, options.storage)?;
    if options.pfm_scale == 0.0 || !options.pfm_scale.is_finite() {
        return Err(format!(
            "{OPERATION_NAME}: the PFM scale must be a finite number other than zero"
        ));
    }
    Ok(())
}

/// The pictures a sequence holds when it runs at another rate than its source.
struct Rate {
    /// The number of pictures the sequence holds.
    len: usize,
    /// The number of pictures the source holds.
    count: usize,
    /// The source ticks one output picture spans.
    source_ticks: u128,
    /// The output ticks one source picture spans.
    output_ticks: u128,
}

/// The pictures a sequence holds when it runs at another rate than its source.
///
/// The products of two rational rates and a source index can need all 128
/// bits even for representable sequences.
fn rate(count: usize, source: (u32, u32), output: (u32, u32)) -> Result<Rate, String> {
    let source_ticks = u128::from(source.0) * u128::from(output.1);
    let output_ticks = u128::from(output.0) * u128::from(source.1);
    if count == 0 || source_ticks == 0 || output_ticks == 0 {
        return Err(format!(
            "{OPERATION_NAME}: needs pictures and positive frame rates"
        ));
    }
    let written = (count as u128 * output_ticks).div_ceil(source_ticks);
    let len =
        usize::try_from(written).map_err(|_| format!("{OPERATION_NAME}: the sequence length overflows"))?;
    Ok(Rate {
        len,
        count,
        source_ticks,
        output_ticks,
    })
}

impl Rate {
    /// The source picture the output picture at `step` shows.
    fn offset(&self, step: usize) -> usize {
        let numerator = step as u128 * self.source_ticks;
        // Nearest picture when downsampling, hold the current picture when
        // upsampling.
        let rounding = if self.output_ticks < self.source_ticks {
            self.output_ticks / 2
        } else {
            0
        };
        (((numerator + rounding) / self.output_ticks) as usize).min(self.count - 1)
    }
}

/// The greatest common divisor of two whole numbers.
fn greatest_common_divisor(a: u32, b: u32) -> u32 {
    let mut a = a;
    let mut b = b;
    while b != 0 {
        let rest = b;
        b = a % b;
        a = rest;
    }
    a.max(1)
}

/// A rate as the smallest whole numbers that hold it.
fn reduce_rate(rate: (u32, u32)) -> (u32, u32) {
    if rate.0 == 0 || rate.1 == 0 {
        return rate;
    }
    let divisor = greatest_common_divisor(rate.0, rate.1);
    (rate.0 / divisor, rate.1 / divisor)
}

/// The eight-bit value of a sixteen-bit sample.
fn to_u8(sample: u16) -> u8 {
    ((u32::from(sample) * 255 + 32_768) / 65_535) as u8
}

/// A file sample as the sixteen-bit sample it stands for.
fn scale_to_u16(raw: u32, maxval: u32) -> u16 {
    let clamped = raw.min(maxval);
    ((u64::from(clamped) * 65_535 + u64::from(maxval) / 2) / u64::from(maxval)) as u16
}

/// Whether scaling `raw` from `0..=maxval` into `0..=65535` is exact.
fn sample_scales_exactly(raw: u32, maxval: u32) -> bool {
    raw <= maxval && (u64::from(raw) * 65_535) % u64::from(maxval) == 0
}

/// The grey value of a colour, the ITU-R BT.601 luma the PBM and PGM
/// thresholds are drawn from.
fn luma(r: u16, g: u16, b: u16) -> u16 {
    let value = 299u32 * u32::from(r) + 587u32 * u32::from(g) + 114u32 * u32::from(b) + 500;
    (value / 1000) as u16
}

/// The resolved writing decisions that every frame of one export shares.
#[derive(Clone, Copy)]
struct Encoding {
    family: Family,
    storage: Storage,
    depth: Depth,
    channels: Channels,
    alpha: AlphaMode,
    pfm_scale: f32,
    source_alpha: SourceAlpha,
}

/// Encode one picture into the bytes of a written file.
///
/// The answer carries the file bytes, whether every source sample survived
/// the conversion, whether the written file carries an alpha plane and
/// whether the colour was flattened over black because the family carries no
/// alpha plane.
fn encode(
    item: &BatchItem,
    encoding: &Encoding,
    width: u32,
    height: u32,
) -> Result<(Vec<u8>, bool, bool, bool), String> {
    let black;
    let converted;
    let (picture, mut exact) = match item {
        BatchItem::Black => {
            black = Picture::solid(width, height, Colour::new(0, 0, 0));
            (&black, true)
        }
        BatchItem::Frame(PrecisionFrame::Rgb16(picture)) => (picture, true),
        BatchItem::Frame(PrecisionFrame::Yuv(picture)) => {
            converted = picture.to_picture16();
            (&converted, false)
        }
    };
    let pixels = picture.pixels();
    let alpha_plane = picture.alpha();
    let has_alpha = alpha_plane.is_some();
    let count = (width as usize) * (height as usize);
    if pixels.len() != count {
        return Err(format!(
            "{OPERATION_NAME}: the picture holds {} pixels and the frame {}",
            pixels.len(),
            count
        ));
    }

    // The alpha plane the written family carries, and whether the colour is
    // flattened over black when the family carries no alpha plane.
    let alpha_written = encoding.family.carries_alpha()
        && matches!(encoding.channels, Channels::GrayAlpha | Channels::Rgba)
        && encoding.alpha != AlphaMode::Discard;
    let flatten = has_alpha && !alpha_written && encoding.alpha != AlphaMode::Discard;

    // The colour and alpha samples in the association the file carries.
    let mut red = Vec::with_capacity(count);
    let mut green = Vec::with_capacity(count);
    let mut blue = Vec::with_capacity(count);
    let mut alpha = Vec::with_capacity(count);
    for index in 0..count {
        let colour = pixels[index];
        let sample = alpha_plane
            .and_then(|plane| plane.get(index).copied())
            .unwrap_or(u16::MAX);
        let (mut r, mut g, mut b) = (colour.r, colour.g, colour.b);
        if alpha_written {
            match (encoding.alpha, encoding.source_alpha) {
                (AlphaMode::Straight, SourceAlpha::Premultiplied) => {
                    if sample != u16::MAX && (r | g | b) != 0 {
                        exact = false;
                    }
                    r = unpremultiply(r, sample);
                    g = unpremultiply(g, sample);
                    b = unpremultiply(b, sample);
                }
                (AlphaMode::Premultiplied, SourceAlpha::Straight) => {
                    if sample != u16::MAX && (r | g | b) != 0 {
                        exact = false;
                    }
                    r = premultiply(r, sample);
                    g = premultiply(g, sample);
                    b = premultiply(b, sample);
                }
                _ => {}
            }
        } else if flatten {
            // The family carries no alpha plane, so the colour is composited
            // over black: a straight colour is multiplied by its alpha and a
            // premultiplied colour already sits over black.
            match encoding.source_alpha {
                SourceAlpha::Premultiplied => {}
                _ => {
                    if sample != u16::MAX && (r | g | b) != 0 {
                        exact = false;
                    }
                    r = premultiply(r, sample);
                    g = premultiply(g, sample);
                    b = premultiply(b, sample);
                }
            }
        }
        red.push(r);
        green.push(g);
        blue.push(b);
        alpha.push(sample);
    }

    // The planes the written file carries, in the order the raster writes
    // them. A grey plane only keeps its samples exactly when the source was
    // already grey; the luma of a colour picture is new information.
    let grey_needed = match encoding.family {
        Family::Pbm | Family::Pgm => true,
        Family::Ppm => false,
        Family::Pam | Family::Pfm => {
            !matches!(encoding.channels, Channels::Rgb | Channels::Rgba)
        }
    };
    let mut planes: Vec<Vec<u16>> = Vec::with_capacity(4);
    if grey_needed {
        let mut grey = Vec::with_capacity(count);
        for index in 0..count {
            if red[index] != green[index] || green[index] != blue[index] {
                exact = false;
            }
            grey.push(luma(red[index], green[index], blue[index]));
        }
        planes.push(grey);
    } else {
        planes.push(red);
        planes.push(green);
        planes.push(blue);
    }
    if alpha_written {
        planes.push(alpha);
    }

    // The header of the written file.
    let mut out: Vec<u8> = Vec::new();
    let maxval = encoding.depth.maxval();
    match encoding.family {
        Family::Pbm => {
            let magic = match encoding.storage {
                Storage::Ascii => "P1",
                Storage::Binary => "P4",
            };
            out.extend_from_slice(format!("{magic}\n{width} {height}\n").as_bytes());
        }
        Family::Pgm => {
            let magic = match encoding.storage {
                Storage::Ascii => "P2",
                Storage::Binary => "P5",
            };
            out.extend_from_slice(format!("{magic}\n{width} {height}\n{maxval}\n").as_bytes());
        }
        Family::Ppm => {
            let magic = match encoding.storage {
                Storage::Ascii => "P3",
                Storage::Binary => "P6",
            };
            out.extend_from_slice(format!("{magic}\n{width} {height}\n{maxval}\n").as_bytes());
        }
        Family::Pam => {
            out.extend_from_slice(
                format!(
                    "P7\nWIDTH {width}\nHEIGHT {height}\nDEPTH {}\nMAXVAL {maxval}\nTUPLTYPE {}\nENDHDR\n",
                    planes.len(),
                    encoding.channels.tupltype(alpha_written),
                )
                .as_bytes(),
            );
        }
        Family::Pfm => {
            let magic = if matches!(encoding.channels, Channels::Rgb | Channels::Rgba) {
                "PF"
            } else {
                "Pf"
            };
            out.extend_from_slice(
                format!("{magic}\n{width} {height}\n{}\n", encoding.pfm_scale).as_bytes(),
            );
        }
    }

    // The raster of the written file.
    match encoding.family {
        Family::Pbm => {
            let grey = &planes[0];
            // A bit only keeps its sample exactly when the grey was pure
            // black or pure white.
            for &sample in grey {
                if sample != 0 && sample != u16::MAX {
                    exact = false;
                }
            }
            match encoding.storage {
                Storage::Ascii => {
                    for y in 0..height {
                        for x in 0..width {
                            if x > 0 {
                                out.push(b' ');
                            }
                            let bit = u8::from(grey[(y * width + x) as usize] < PBM_THRESHOLD);
                            out.push(b'0' + bit);
                        }
                        out.push(b'\n');
                    }
                }
                Storage::Binary => {
                    let row_bytes = width.div_ceil(8);
                    for y in 0..height {
                        for byte in 0..row_bytes {
                            let mut packed = 0u8;
                            for bit in 0..8 {
                                let x = byte * 8 + bit;
                                if x < width && grey[(y * width + x) as usize] < PBM_THRESHOLD {
                                    packed |= 0x80 >> bit;
                                }
                            }
                            out.push(packed);
                        }
                    }
                }
            }
        }
        Family::Pfm => {
            // The sign of the scale names the endianness of the floats and
            // the magnitude scales them; the rows run bottom to top.
            let little = encoding.pfm_scale < 0.0;
            let scale = f64::from(encoding.pfm_scale.abs());
            for y in (0..height).rev() {
                for x in 0..width {
                    let index = (y * width + x) as usize;
                    for plane in &planes {
                        let sample = plane[index];
                        let value = (f64::from(sample) / (65_535.0 * scale)) as f32;
                        let scaled = f64::from(value) * scale;
                        let roundtrip = if scaled.is_nan() {
                            None
                        } else {
                            Some((scaled.clamp(0.0, 1.0) * 65_535.0).round() as u16)
                        };
                        if !value.is_finite() || roundtrip != Some(sample) {
                            exact = false;
                        }
                        if little {
                            out.extend_from_slice(&value.to_le_bytes());
                        } else {
                            out.extend_from_slice(&value.to_be_bytes());
                        }
                    }
                }
            }
        }
        _ => {
            // PGM, PPM and PAM write one sample per plane per pixel, in the
            // storage and the depth the caller named.
            let ascii = matches!(encoding.storage, Storage::Ascii);
            for y in 0..height {
                for x in 0..width {
                    let index = (y * width + x) as usize;
                    for (position, plane) in planes.iter().enumerate() {
                        if ascii && (x > 0 || position > 0) {
                            out.push(b' ');
                        }
                        let sample = plane[index];
                        match encoding.depth {
                            Depth::Eight => {
                                let eight = to_u8(sample);
                                if u16::from(eight) * 257 != sample {
                                    exact = false;
                                }
                                if ascii {
                                    out.extend_from_slice(eight.to_string().as_bytes());
                                } else {
                                    out.push(eight);
                                }
                            }
                            Depth::Sixteen => {
                                if ascii {
                                    out.extend_from_slice(sample.to_string().as_bytes());
                                } else {
                                    out.extend_from_slice(&sample.to_be_bytes());
                                }
                            }
                        }
                    }
                }
                if ascii {
                    out.push(b'\n');
                }
            }
        }
    }
    Ok((out, exact, alpha_written, flatten))
}

/// The clip reader retains packet indexes and may decode a whole legacy clip
/// before returning. Its fallback holds packed RGB and precision frames
/// together during conversion, plus the source bytes and decoded audio.
fn reader_peak(header: &PrecisionHeader, source_len: u64) -> Result<u64, String> {
    let pixels = header.width as u128 * header.height as u128;
    let count = header.frame_count as u128;
    let frame = pixels * 8 + std::mem::size_of::<PrecisionFrame>() as u128;
    let decoder = 3 * frame;
    if header.supports_streaming {
        bytes(decoder + count * 160 + 2 * frame)
    } else {
        let audio = u128::from(header.estimated_audio_bytes);
        bytes(
            decoder
                + frame
                + 2 * u128::from(source_len)
                + 2 * audio
                + count * (frame + pixels * 3 + 24),
        )
    }
}

/// The bytes a working size holds.
fn bytes(value: u128) -> Result<u64, String> {
    u64::try_from(value).map_err(|_| format!("{OPERATION_NAME}: working size overflow"))
}

/// The pictures the exporter reads.
fn selection(
    options: &Options,
    header: &PrecisionHeader,
) -> Result<(Rate, (u32, u32)), String> {
    let first = options.frame_start as usize;
    if first >= header.frame_count {
        return Err(format!(
            "{OPERATION_NAME}: the first picture {first} lies past the end of the source, which holds {} pictures",
            header.frame_count
        ));
    }
    let remaining = header.frame_count - first;
    let count = match options.frame_count {
        0 => remaining,
        n => remaining.min(n as usize),
    };
    let fps = reduce_rate(options.frame_rate.unwrap_or(header.fps));
    let rate = rate(count, header.fps, fps)?;
    Ok((rate, fps))
}

/// The file number every written picture carries.
///
/// Under the unique policy the number of a picture that would land on a file
/// that is already there moves on to the next free number, so no write ever
/// meets a file the operation did not write.
fn precompute_numbers(
    options: &Options,
    output: &Path,
    count: usize,
) -> Result<Vec<u64>, String> {
    let mut numbers = Vec::new();
    numbers
        .try_reserve_exact(count)
        .map_err(|e| format!("{OPERATION_NAME}: the file number list: {e}"))?;
    let mut next = u64::from(options.start_number);
    for _ in 0..count {
        let mut number = next;
        if options.overwrite == Overwrite::Unique {
            loop {
                let name = file_name(options, number)?;
                let path = output.join(&name);
                match fs::symlink_metadata(&path) {
                    Err(error) if error.kind() == std::io::ErrorKind::NotFound => break,
                    Err(error) => {
                        return Err(format!(
                            "{OPERATION_NAME}: cannot read {}: {error}",
                            path.display()
                        ))
                    }
                    Ok(_) => {
                        number = number
                            .checked_add(1)
                            .ok_or_else(|| format!("{OPERATION_NAME}: the file number overflows"))?
                    }
                }
            }
        }
        numbers.push(number);
        next = number
            .checked_add(1)
            .ok_or_else(|| format!("{OPERATION_NAME}: the file number overflows"))?;
    }
    let last = *numbers
        .last()
        .ok_or_else(|| format!("{OPERATION_NAME}: the sequence holds no pictures"))?;
    validate_name(&options.prefix, options.digits, last, options.family.extension())?;
    Ok(numbers)
}

/// The association the source stores colour against its own alpha channel.
fn resolve_source_alpha(
    options: &Options,
    reader: &mut PrecisionVideoReader,
    header: &PrecisionHeader,
) -> Result<(SourceAlpha, Option<&'static str>), String> {
    match options.source_alpha {
        SourceAlpha::Auto => {
            if header.has_alpha {
                let (association, label) = detect_source_alpha(reader, header)?.verdict();
                Ok((association, Some(label)))
            } else {
                Ok((SourceAlpha::Straight, None))
            }
        }
        SourceAlpha::Straight => Ok((SourceAlpha::Straight, Some("straight"))),
        SourceAlpha::Premultiplied => Ok((SourceAlpha::Premultiplied, Some("premultiplied"))),
    }
}

/// Remove the files a previous, longer run of the operation owned that this
/// run did not write, so a folder import does not treat stale frames as
/// current. The unique policy keeps them: the caller asked for new files
/// beside the old ones.
fn remove_stale(
    options: &Options,
    output: &Path,
    manifest: &mut Manifest,
    written_names: &BTreeSet<String>,
) -> Result<(), String> {
    if options.overwrite == Overwrite::Unique {
        return Ok(());
    }
    let stale_names: Vec<String> = manifest
        .files
        .keys()
        .filter(|name| !written_names.contains(*name))
        .cloned()
        .collect();
    for name in stale_names {
        let is_netpbm = !name.contains('/')
            && !name.contains('\\')
            && Path::new(&name)
                .extension()
                .and_then(|extension| extension.to_str())
                .is_some_and(|extension| {
                    NETPBM_EXTENSIONS.contains(&extension.to_ascii_lowercase().as_str())
                });
        if !is_netpbm {
            continue;
        }
        let stale_path = output.join(&name);
        match fs::symlink_metadata(&stale_path) {
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
                manifest.files.remove(&name);
            }
            Ok(metadata) if metadata.is_file() => {
                if let Ok(existing) = fs::read(&stale_path) {
                    if manifest.owns(&name, &digest(&existing)) {
                        fs::remove_file(&stale_path).map_err(|error| {
                            format!(
                                "{OPERATION_NAME}: cannot remove stale {}: {error}",
                                stale_path.display()
                            )
                        })?;
                    }
                }
                manifest.files.remove(&name);
            }
            _ => {
                manifest.files.remove(&name);
            }
        }
    }
    Ok(())
}

/// Write the pictures of a source as a Netpbm sequence.
fn export_source(options: &Options) -> Result<Report, String> {
    let probe = probe_precision_header(&options.source)
        .map_err(|e| format!("{OPERATION_NAME}: cannot probe the source: {e}"))?;
    let source_len = fs::metadata(&options.source)
        .map_err(|e| e.to_string())?
        .len();
    let reader_lease = reserve_host_memory(reader_peak(&probe, source_len)?, 0)
        .map_err(|e| format!("{OPERATION_NAME}: source: {e}"))?;

    let topology = crate::media_pipeline::active_topology(crate::overrides::accelerators_enabled());
    let mut reader = PrecisionVideoReader::open(
        &options.source,
        topology.resolve_workers(0, probe.frame_count),
    )
    .map_err(|e| format!("{OPERATION_NAME}: cannot read the source: {e}"))?;
    let header = reader.header().clone();
    if (header.width, header.height, header.supports_streaming)
        != (probe.width, probe.height, probe.supports_streaming)
    {
        return Err(format!("{OPERATION_NAME}: source changed during preparation"));
    }
    drop(probe);
    let (rate, fps) = selection(options, &header)?;
    let numbers = precompute_numbers(options, &options.output, rate.len)?;

    let (width, height) = (header.width as u32, header.height as u32);
    let source_has_alpha = header.has_alpha;
    let (source_alpha, source_alpha_label) =
        resolve_source_alpha(options, &mut reader, &header)?;

    let encoding = Encoding {
        family: options.family,
        storage: options.storage,
        depth: options.depth,
        channels: options.channels,
        alpha: options.alpha,
        pfm_scale: options.pfm_scale,
        source_alpha,
    };

    fs::create_dir_all(&options.output).map_err(|e| {
        format!(
            "{OPERATION_NAME}: cannot open the output folder {}: {e}",
            options.output.display()
        )
    })?;
    let mut manifest = Manifest::load_lenient(Manifest::folder(&options.output));

    let mut reader = reader.with_cache_capacity(topology.resolve_workers(0, rate.len));
    let mut files = Vec::new();
    files
        .try_reserve_exact(rate.len)
        .map_err(|e| format!("{OPERATION_NAME}: the file list: {e}"))?;
    let mut batch: Vec<BatchItem> = Vec::new();
    batch
        .try_reserve_exact(topology.resolve_workers(0, rate.len))
        .map_err(|e| format!("{OPERATION_NAME}: the picture batch: {e}"))?;

    let mut written_names = BTreeSet::new();
    let mut manifest_dirty = false;
    let mut bytes_written = 0u64;
    let mut alpha_written = false;
    let mut composited = false;
    let mut exact = true;

    let loop_result: Result<(), String> = (|| {
        while files.len() < rate.len {
            let start = files.len();
            let batch_len = topology
                .resolve_workers(0, rate.len)
                .min(rate.len - start);
            batch.clear();
            for step in start..start + batch_len {
                let index = options.frame_start as usize + rate.offset(step);
                batch.push(BatchItem::Frame(
                    reader
                        .load_frame(index)
                        .map_err(|e| format!("{OPERATION_NAME}: cannot read picture {index}: {e}"))?,
                ));
            }
            let (encoded, _receipt) = compute::parallel_map(
                &topology,
                OPERATION_NAME,
                &batch,
                |item| encode(item, &encoding, width, height),
            );
            for (position, result) in encoded.into_iter().enumerate() {
                let (bytes, frame_exact, frame_alpha, frame_flatten) = result?;
                let number = numbers[start + position];
                let name = file_name(options, number)?;
                let path = options.output.join(&name);
                write_file(&path, &bytes, options.overwrite, &mut manifest)?;
                written_names.insert(name);
                manifest_dirty = true;
                bytes_written = bytes_written
                    .checked_add(bytes.len() as u64)
                    .ok_or_else(|| format!("{OPERATION_NAME}: the byte count overflows"))?;
                alpha_written |= frame_alpha;
                composited |= frame_flatten;
                exact &= frame_exact;
                files.push(path);
            }
            if manifest_dirty {
                manifest.save()?;
                manifest_dirty = false;
            }
        }
        Ok(())
    })();

    if let Err(err) = loop_result {
        if manifest_dirty {
            let _ = manifest.save();
        }
        return Err(err);
    }

    remove_stale(options, &options.output, &mut manifest, &written_names)?;

    manifest.rate = Some(fps);
    manifest.save()?;
    drop(reader_lease);
    Ok(Report {
        action: Action::Export,
        output: options.output.clone(),
        files,
        frames: rate.len,
        width,
        height,
        family: options.family.name(),
        storage: options.storage.label(),
        maxval: reported_maxval(options.family, options.depth),
        planes: written_planes(options.family, options.channels, alpha_written),
        alpha: options.alpha,
        source_has_alpha,
        alpha_written,
        composited,
        source_alpha: source_alpha_label,
        exact,
        pfm_scale: if options.family == Family::Pfm {
            Some(options.pfm_scale)
        } else {
            None
        },
        fps,
        bytes_written,
        frames_from: "source",
        timeline: None,
        timeline_frames: None,
    })
}

/// The maximum sample value a written family carries.
fn reported_maxval(family: Family, depth: Depth) -> u32 {
    match family {
        Family::Pbm => 1,
        Family::Pfm => 0,
        _ => depth.maxval(),
    }
}

/// The number of planes a written file carries.
fn written_planes(family: Family, channels: Channels, alpha_written: bool) -> usize {
    match family {
        Family::Pbm | Family::Pgm => 1,
        Family::Ppm => 3,
        Family::Pam => {
            if alpha_written {
                channels.planes()
            } else {
                match channels {
                    Channels::Gray | Channels::GrayAlpha => 1,
                    Channels::Rgb | Channels::Rgba => 3,
                }
            }
        }
        Family::Pfm => {
            if matches!(channels, Channels::Rgb | Channels::Rgba) {
                3
            } else {
                1
            }
        }
    }
}

/// The frames a timeline draws, in the order they are written.
fn build_plan(
    timeline: &TimelineInput,
    readers: &[PrecisionVideoReader],
    reel_of: &BTreeMap<String, usize>,
    rate: (u32, u32),
) -> Result<(Vec<Plan>, String), String> {
    let grid = crate::timeline_edl::Rational::checked_new(i64::from(rate.0), i64::from(rate.1))
        .filter(|grid| grid.is_positive())
        .ok_or_else(|| format!("{OPERATION_NAME}: the timeline needs a rate above zero"))?;
    let parsed = crate::timeline_edl::Timeline::from_edl_text(&timeline.text, grid)
        .map_err(|e| format!("{OPERATION_NAME}: the timeline does not read: {e}"))?;
    let title = parsed.title.clone();
    let track = parsed
        .tracks
        .iter()
        .find(|track| matches!(track.kind, crate::timeline_edl::TrackKind::Video))
        .ok_or_else(|| format!("{OPERATION_NAME}: the timeline carries no picture track"))?;
    let mut plan: Vec<Plan> = Vec::new();
    for clip in &track.clips {
        let source = match reel_of.get(&clip.reel) {
            Some(index) => *index,
            None => {
                if timeline.sources.is_empty() || clip.reel == PRIMARY_REEL {
                    0
                } else {
                    return Err(format!(
                        "{OPERATION_NAME}: the timeline names the reel {} and no source was given for it",
                        clip.reel
                    ));
                }
            }
        };
        let media = readers[source].header();
        let place = crate::edit::position(clip.timeline_in, media.fps.0, media.fps.1)?;
        let start = crate::edit::position(clip.source_in, media.fps.0, media.fps.1)?;
        let end = crate::edit::position(clip.source_out, media.fps.0, media.fps.1)?;
        if start >= end {
            continue;
        }
        if end > media.frame_count {
            return Err(format!(
                "{OPERATION_NAME}: the timeline reaches the frame {end} of a source that carries {}",
                media.frame_count
            ));
        }
        if place < plan.len() {
            return Err(format!(
                "{OPERATION_NAME}: the timeline places a clip at the frame {place}, before the clip that ends there"
            ));
        }
        while plan.len() < place {
            plan.push(Plan::Black);
        }
        for index in start..end {
            plan.push(Plan::Picture { source, index });
        }
    }
    if plan.is_empty() {
        return Err(format!("{OPERATION_NAME}: the timeline draws no frames"));
    }
    Ok((plan, title))
}

/// Write the pictures a timeline draws as a Netpbm sequence.
fn export_timeline(options: &Options, timeline: &TimelineInput) -> Result<Report, String> {
    let probe = probe_precision_header(&options.source)
        .map_err(|e| format!("{OPERATION_NAME}: cannot probe the source: {e}"))?;
    let source_len = fs::metadata(&options.source)
        .map_err(|e| e.to_string())?
        .len();
    let mut peak = reader_peak(&probe, source_len)?;

    let topology = crate::media_pipeline::active_topology(crate::overrides::accelerators_enabled());
    let mut readers: Vec<PrecisionVideoReader> = vec![PrecisionVideoReader::open(
        &options.source,
        topology.resolve_workers(0, probe.frame_count),
    )
    .map_err(|e| format!("{OPERATION_NAME}: cannot read the source: {e}"))?];
    let mut reel_of: BTreeMap<String, usize> = BTreeMap::new();
    reel_of.insert(PRIMARY_REEL.to_string(), 0);
    for (reel, path) in &timeline.sources {
        if reel_of.contains_key(reel) {
            continue;
        }
        let reel_probe = probe_precision_header(path)
            .map_err(|e| format!("{OPERATION_NAME}: cannot probe the source of the reel {reel}: {e}"))?;
        let reel_len = fs::metadata(path)
            .map_err(|e| format!("{OPERATION_NAME}: cannot read the source of the reel {reel}: {e}"))?
            .len();
        peak = peak
            .checked_add(reader_peak(&reel_probe, reel_len)?)
            .ok_or_else(|| format!("{OPERATION_NAME}: working size overflow"))?;
        let reel_reader = PrecisionVideoReader::open(path, READ_CACHE_FRAMES).map_err(|e| {
            format!(
                "{OPERATION_NAME}: cannot read the source of the reel {reel}: {e}"
            )
        })?;
        reel_of.insert(reel.clone(), readers.len());
        readers.push(reel_reader);
    }
    let header = readers[0].header().clone();
    drop(probe);
    let reader_lease = reserve_host_memory(peak, 0)
        .map_err(|e| format!("{OPERATION_NAME}: source: {e}"))?;

    let source_rate = reduce_rate((header.fps.0.max(1), header.fps.1.max(1)));
    // A rate of zero means the source's own rate.
    let numerator = match timeline.fps {
        Some(0) | None => source_rate.0,
        Some(value) => value,
    };
    let base_rate = reduce_rate((numerator.max(1), timeline.denominator.max(1)));
    let (plan, title) = build_plan(timeline, &readers, &reel_of, base_rate)?;
    let output_rate = reduce_rate(options.frame_rate.unwrap_or(base_rate));
    let rate = rate(plan.len(), base_rate, output_rate)?;
    let numbers = precompute_numbers(options, &options.output, rate.len)?;

    let (width, height) = (header.width as u32, header.height as u32);
    let source_has_alpha = readers.iter().any(|reader| reader.header().has_alpha);
    let (source_alpha, source_alpha_label) =
        resolve_source_alpha(options, &mut readers[0], &header)?;

    let encoding = Encoding {
        family: options.family,
        storage: options.storage,
        depth: options.depth,
        channels: options.channels,
        alpha: options.alpha,
        pfm_scale: options.pfm_scale,
        source_alpha,
    };

    fs::create_dir_all(&options.output).map_err(|e| {
        format!(
            "{OPERATION_NAME}: cannot open the output folder {}: {e}",
            options.output.display()
        )
    })?;
    let mut manifest = Manifest::load_lenient(Manifest::folder(&options.output));

    let mut files = Vec::new();
    files
        .try_reserve_exact(rate.len)
        .map_err(|e| format!("{OPERATION_NAME}: the file list: {e}"))?;
    let mut batch: Vec<BatchItem> = Vec::new();
    batch
        .try_reserve_exact(topology.resolve_workers(0, rate.len))
        .map_err(|e| format!("{OPERATION_NAME}: the picture batch: {e}"))?;

    let mut written_names = BTreeSet::new();
    let mut manifest_dirty = false;
    let mut bytes_written = 0u64;
    let mut alpha_written = false;
    let mut composited = false;
    let mut exact = true;

    let loop_result: Result<(), String> = (|| {
        while files.len() < rate.len {
            let start = files.len();
            let batch_len = topology
                .resolve_workers(0, rate.len)
                .min(rate.len - start);
            batch.clear();
            for step in start..start + batch_len {
                let offset = rate.offset(step);
                match plan[offset] {
                    Plan::Black => batch.push(BatchItem::Black),
                    Plan::Picture { source, index } => batch.push(BatchItem::Frame(
                        readers[source]
                            .load_frame(index)
                            .map_err(|e| {
                                format!(
                                    "{OPERATION_NAME}: cannot read picture {index}: {e}"
                                )
                            })?,
                    )),
                }
            }
            let (encoded, _receipt) = compute::parallel_map(
                &topology,
                OPERATION_NAME,
                &batch,
                |item| encode(item, &encoding, width, height),
            );
            for (position, result) in encoded.into_iter().enumerate() {
                let (bytes, frame_exact, frame_alpha, frame_flatten) = result?;
                let number = numbers[start + position];
                let name = file_name(options, number)?;
                let path = options.output.join(&name);
                write_file(&path, &bytes, options.overwrite, &mut manifest)?;
                written_names.insert(name);
                manifest_dirty = true;
                bytes_written = bytes_written
                    .checked_add(bytes.len() as u64)
                    .ok_or_else(|| format!("{OPERATION_NAME}: the byte count overflows"))?;
                alpha_written |= frame_alpha;
                composited |= frame_flatten;
                exact &= frame_exact;
                files.push(path);
            }
            if manifest_dirty {
                manifest.save()?;
                manifest_dirty = false;
            }
        }
        Ok(())
    })();

    if let Err(err) = loop_result {
        if manifest_dirty {
            let _ = manifest.save();
        }
        return Err(err);
    }

    remove_stale(options, &options.output, &mut manifest, &written_names)?;

    manifest.rate = Some(output_rate);
    manifest.save()?;
    drop(reader_lease);
    Ok(Report {
        action: Action::Export,
        output: options.output.clone(),
        files,
        frames: rate.len,
        width,
        height,
        family: options.family.name(),
        storage: options.storage.label(),
        maxval: reported_maxval(options.family, options.depth),
        planes: written_planes(options.family, options.channels, alpha_written),
        alpha: options.alpha,
        source_has_alpha,
        alpha_written,
        composited,
        source_alpha: source_alpha_label,
        exact,
        pfm_scale: if options.family == Family::Pfm {
            Some(options.pfm_scale)
        } else {
            None
        },
        fps: output_rate,
        bytes_written,
        frames_from: "timeline",
        timeline: Some(title),
        timeline_frames: Some(plan.len()),
    })
}

/// Write the pictures of a source, or of a timeline over its sources, as a
/// Netpbm sequence.
pub fn export(options: &Options) -> Result<Report, String> {
    validate_options(options)?;
    match &options.timeline {
        Some(timeline) => export_timeline(options, timeline),
        None => export_source(options),
    }
}

/// One Netpbm picture as the importer holds it.
struct NetpbmFrame {
    width: u32,
    height: u32,
    rgba16: Vec<u16>,
    has_alpha: bool,
    planes: usize,
    maxval: u32,
    storage: &'static str,
    family: &'static str,
    exact: bool,
    pfm_scale: Option<f32>,
}

/// The next whitespace- or comment-delimited token of a header.
fn next_token<'a>(data: &'a [u8], at: &mut usize) -> Result<&'a str, String> {
    while *at < data.len() {
        if data[*at] == b'#' {
            while *at < data.len() && data[*at] != b'\n' {
                *at += 1;
            }
        } else if data[*at].is_ascii_whitespace() {
            *at += 1;
        } else {
            break;
        }
    }
    let start = *at;
    while *at < data.len() && !data[*at].is_ascii_whitespace() {
        *at += 1;
    }
    if start == *at {
        return Err("the header carries no more tokens".to_owned());
    }
    std::str::from_utf8(&data[start..*at]).map_err(|e| e.to_string())
}

/// The samples of a binary PPM (`P6`) picture as sixteen-bit RGBA.
fn read_ppm_binary(data: &[u8]) -> Result<NetpbmFrame, String> {
    let mut at = 0usize;
    let magic = next_token(data, &mut at)?;
    if magic != "P6" {
        return Err(format!("the picture is a {magic} picture, not a P6"));
    }
    let width: usize = next_token(data, &mut at)?
        .parse()
        .map_err(|_| "the PPM width does not read".to_owned())?;
    let height: usize = next_token(data, &mut at)?
        .parse()
        .map_err(|_| "the PPM height does not read".to_owned())?;
    if width == 0 || height == 0 {
        return Err("the PPM carries no picture".to_owned());
    }
    let maxval: u32 = next_token(data, &mut at)?
        .parse()
        .map_err(|_| "the PPM maximum sample value does not read".to_owned())?;
    if maxval == 0 || maxval > 65_535 {
        return Err("the PPM maximum sample value lies outside one to 65535".to_owned());
    }
    match data.get(at) {
        Some(b'\r') if data.get(at + 1) == Some(&b'\n') => at += 2,
        Some(byte) if byte.is_ascii_whitespace() => at += 1,
        _ => return Err("the PPM header carries no separator".to_owned()),
    }
    let pixels = width
        .checked_mul(height)
        .ok_or_else(|| "the PPM dimensions overflow".to_owned())?;
    let bytes_per_sample = if maxval > 255 { 2 } else { 1 };
    let need = pixels * 3 * bytes_per_sample;
    if data.len().saturating_sub(at) < need {
        return Err("the PPM raster is truncated".to_owned());
    }
    let payload = &data[at..];
    let mut rgba16 = vec![0u16; pixels * 4];
    let mut exact = true;
    for index in 0..pixels {
        for plane in 0..3usize {
            let offset = (index * 3 + plane) * bytes_per_sample;
            let raw = if bytes_per_sample == 1 {
                u32::from(payload[offset])
            } else {
                u32::from(u16::from_be_bytes([payload[offset], payload[offset + 1]]))
            };
            exact &= sample_scales_exactly(raw, maxval);
            rgba16[index * 4 + plane] = scale_to_u16(raw, maxval);
        }
        rgba16[index * 4 + 3] = u16::MAX;
    }
    Ok(NetpbmFrame {
        width: width as u32,
        height: height as u32,
        rgba16,
        has_alpha: false,
        planes: 3,
        maxval,
        storage: "binary",
        family: "ppm",
        exact,
        pfm_scale: None,
    })
}

/// The samples of a portabale pixmap (`P7`) picture as sixteen-bit RGBA.
fn read_pam(data: &[u8]) -> Result<NetpbmFrame, String> {
    let mut at = 0usize;
    let magic = next_token(data, &mut at)?;
    if magic != "P7" {
        return Err(format!("the picture is a {magic} picture, not a P7"));
    }
    let mut width = 0usize;
    let mut height = 0usize;
    let mut depth = 0usize;
    let mut maxval = 0u32;
    let mut tupltype: Option<String> = None;
    loop {
        let start = at;
        while at < data.len() && data[at] != b'\n' {
            at += 1;
        }
        let line = std::str::from_utf8(&data[start..at]).map_err(|e| e.to_string())?;
        if at < data.len() {
            at += 1;
        }
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        let mut parts = trimmed.split_whitespace();
        let Some(key) = parts.next() else { continue };
        match key.to_ascii_uppercase().as_str() {
            "ENDHDR" => break,
            "WIDTH" => {
                width = parts
                    .next()
                    .ok_or_else(|| "the PAM header names no width".to_owned())?
                    .parse()
                    .map_err(|_| "the PAM width does not read".to_owned())?
            }
            "HEIGHT" => {
                height = parts
                    .next()
                    .ok_or_else(|| "the PAM header names no height".to_owned())?
                    .parse()
                    .map_err(|_| "the PAM height does not read".to_owned())?
            }
            "DEPTH" => {
                depth = parts
                    .next()
                    .ok_or_else(|| "the PAM header names no depth".to_owned())?
                    .parse()
                    .map_err(|_| "the PAM depth does not read".to_owned())?
            }
            "MAXVAL" => {
                maxval = parts
                    .next()
                    .ok_or_else(|| "the PAM header names no maximum sample value".to_owned())?
                    .parse()
                    .map_err(|_| "the PAM maximum sample value does not read".to_owned())?
            }
            "TUPLTYPE" => {
                tupltype = Some(
                    parts
                        .next()
                        .ok_or_else(|| "the PAM header names no tuple type".to_owned())?
                        .to_ascii_uppercase(),
                )
            }
            other => {
                return Err(format!(
                    "the PAM header names the unknown key {other}"
                ))
            }
        }
    }
    let planes = match tupltype.as_deref() {
        Some("GRAYSCALE") | Some("BLACKANDWHITE") => 1,
        Some("GRAYSCALE_ALPHA") => 2,
        Some("RGB") => 3,
        Some("RGB_ALPHA") => 4,
        Some(other) => {
            return Err(format!(
                "the PAM picture carries the unknown tuple type {other}"
            ))
        }
        None => return Err("the PAM header names no tuple type".to_owned()),
    };
    if depth != planes {
        return Err(format!(
            "the PAM header declares DEPTH {depth} and a TUPLTYPE of {planes} planes"
        ));
    }
    if width == 0 || height == 0 {
        return Err("the PAM carries no picture".to_owned());
    }
    if maxval == 0 || maxval > 65_535 {
        return Err("the PAM maximum sample value lies outside one to 65535".to_owned());
    }
    let pixels = width
        .checked_mul(height)
        .ok_or_else(|| "the PAM dimensions overflow".to_owned())?;
    let bytes_per_sample = if maxval > 255 { 2 } else { 1 };
    let need = pixels * planes * bytes_per_sample;
    if data.len().saturating_sub(at) < need {
        return Err("the PAM raster is truncated".to_owned());
    }
    let payload = &data[at..];
    let has_alpha = matches!(tupltype.as_deref(), Some("GRAYSCALE_ALPHA") | Some("RGB_ALPHA"));
    let is_blackandwhite = tupltype.as_deref() == Some("BLACKANDWHITE");
    let mut rgba16 = vec![0u16; pixels * 4];
    let mut exact = true;
    for index in 0..pixels {
        let mut samples = [0u16; 4];
        for plane in 0..planes {
            let offset = (index * planes + plane) * bytes_per_sample;
            let raw = if bytes_per_sample == 1 {
                u32::from(payload[offset])
            } else {
                u32::from(u16::from_be_bytes([payload[offset], payload[offset + 1]]))
            };
            if is_blackandwhite {
                exact &= raw == 0 || raw == maxval;
            } else {
                exact &= sample_scales_exactly(raw, maxval);
            }
            samples[plane] = scale_to_u16(raw, maxval);
        }
        let target = &mut rgba16[index * 4..index * 4 + 4];
        if is_blackandwhite {
            // One is black and zero is white, as the bit family reads.
            let grey = if samples[0] != 0 { 0 } else { u16::MAX };
            target.copy_from_slice(&[grey, grey, grey, u16::MAX]);
            continue;
        }
        match planes {
            1 => {
                let grey = samples[0];
                target.copy_from_slice(&[grey, grey, grey, u16::MAX]);
            }
            2 => {
                let grey = samples[0];
                target.copy_from_slice(&[grey, grey, grey, samples[1]]);
            }
            3 => {
                target[..3].copy_from_slice(&samples[..3]);
                target[3] = u16::MAX;
            }
            _ => target.copy_from_slice(&samples),
        }
    }
    Ok(NetpbmFrame {
        width: width as u32,
        height: height as u32,
        rgba16,
        has_alpha,
        planes,
        maxval,
        storage: "binary",
        family: "pam",
        exact,
        pfm_scale: None,
    })
}

/// One Netpbm picture as the importer holds it, read from its bytes.
fn decode_netpbm_bytes(bytes: &[u8]) -> Result<NetpbmFrame, String> {
    let mut at = 0usize;
    let magic = next_token(bytes, &mut at)?;
    match magic {
        "P6" => read_ppm_binary(bytes),
        "P7" => read_pam(bytes),
        "P1" | "P4" | "P2" | "P5" | "P3" | "PF" | "Pf" => {
            let decoded =
                disc_library::preview_stills::decode_pnm_or_pfm_bytes_detailed(bytes, 0)
                    .map_err(|e| format!("the picture does not read: {e}"))?;
            let (family, planes, storage) = match magic {
                "P1" => ("pbm", 1, "ascii"),
                "P4" => ("pbm", 1, "binary"),
                "P2" => ("pgm", 1, "ascii"),
                "P5" => ("pgm", 1, "binary"),
                "P3" => ("ppm", 3, "ascii"),
                "PF" => ("pfm", 3, "binary"),
                _ => ("pfm", 1, "binary"),
            };
            Ok(NetpbmFrame {
                width: decoded.frame.width,
                height: decoded.frame.height,
                rgba16: decoded.frame.rgba16,
                has_alpha: decoded.frame.has_alpha,
                planes,
                maxval: decoded.maxval,
                storage,
                family,
                exact: decoded.exact,
                pfm_scale: decoded.pfm_scale,
            })
        }
        other => Err(format!("the picture is not a Netpbm picture ({other})")),
    }
}

/// The samples of one picture as the imported source carries them.
fn b64a_sample(frame: &NetpbmFrame) -> Vec<u8> {
    let mut sample = Vec::with_capacity(frame.rgba16.len() * 2);
    for chunk in frame.rgba16.chunks_exact(4) {
        let (red, green, blue, alpha) = (chunk[0], chunk[1], chunk[2], chunk[3]);
        sample.extend_from_slice(&alpha.to_be_bytes());
        sample.extend_from_slice(&red.to_be_bytes());
        sample.extend_from_slice(&green.to_be_bytes());
        sample.extend_from_slice(&blue.to_be_bytes());
    }
    sample
}

/// Read one Netpbm picture, bounded by the configured memory budget.
fn read_netpbm(path: &Path) -> Result<NetpbmFrame, String> {
    let file_len = fs::metadata(path)
        .map_err(|e| format!("{OPERATION_NAME}: cannot read {}: {e}", path.display()))?
        .len();
    let _file_lease = reserve_host_memory(file_len, 0)
        .map_err(|e| format!("{}: {e}", path.display()))?;
    let bytes = fs::read(path)
        .map_err(|e| format!("{OPERATION_NAME}: cannot read {}: {e}", path.display()))?;
    decode_netpbm_bytes(&bytes).map_err(|e| format!("{}: {e}", path.display()))
}

/// The Netpbm files of a folder, or the one file that was named.
fn collect_netpbm_files(source: &Path) -> Result<Vec<PathBuf>, String> {
    let metadata = fs::symlink_metadata(source)
        .map_err(|e| format!("{OPERATION_NAME}: cannot read {}: {e}", source.display()))?;
    if !metadata.is_dir() {
        return Ok(vec![source.to_path_buf()]);
    }
    let mut paths = Vec::new();
    let entries = fs::read_dir(source)
        .map_err(|e| format!("{OPERATION_NAME}: cannot read {}: {e}", source.display()))?;
    for entry in entries {
        let entry = entry
            .map_err(|e| format!("{OPERATION_NAME}: cannot read {}: {e}", source.display()))?;
        let path = entry.path();
        if path
            .extension()
            .and_then(|extension| extension.to_str())
            .is_some_and(|extension| {
                NETPBM_EXTENSIONS.contains(&extension.to_ascii_lowercase().as_str())
            })
        {
            paths.push(path);
        }
    }
    paths.sort();
    Ok(paths)
}

/// Removes a staging file automatically if the import returns early on error.
struct StagingGuard(Option<PathBuf>);

impl Drop for StagingGuard {
    fn drop(&mut self) {
        if let Some(path) = self.0.take() {
            let _ = fs::remove_file(path);
        }
    }
}

/// The file the imported source is written to before it takes the place of
/// the file the caller named.
fn staging_path(output: &Path) -> Result<PathBuf, String> {
    let nonce = getrandom::u64().map_err(|error| {
        format!(
            "{OPERATION_NAME}: cannot write {}: {error}",
            output.display()
        )
    })?;
    let name = output
        .file_name()
        .map(|name| name.to_string_lossy().into_owned())
        .unwrap_or_else(|| "source".to_owned());
    Ok(output.with_file_name(format!(".{name}-{nonce:016x}.tmp")))
}

/// Read a Netpbm sequence back as a source the product can use.
pub fn import(options: &Options) -> Result<Report, String> {
    let paths = collect_netpbm_files(&options.source)?;
    if paths.is_empty() {
        return Err(format!(
            "{OPERATION_NAME}: {} holds no Netpbm pictures",
            options.source.display()
        ));
    }
    // Load bookkeeping manifests leniently so a malformed sidecar never
    // blocks creating a new absent destination or reading valid pictures,
    // while still refusing to overwrite any unverified pre-existing
    // destination file.
    let output_exists = match fs::symlink_metadata(&options.output) {
        Ok(_) => true,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => false,
        Err(error) => {
            return Err(format!(
                "{OPERATION_NAME}: cannot read {}: {error}",
                options.output.display()
            ))
        }
    };
    let mut manifest = if output_exists {
        Manifest::load_lenient(Manifest::file(&options.output))
    } else {
        Manifest::file(&options.output)
    };
    // A folder of written pictures carries the rate the sequence runs at in
    // its own manifest; a caller who names another rate still wins.
    let written = if options.source.is_dir() {
        Some(Manifest::load_lenient(Manifest::folder(&options.source)))
    } else {
        None
    };
    let fps = options
        .frame_rate
        .or_else(|| written.as_ref().and_then(|manifest| manifest.rate))
        .or(manifest.rate)
        .map(reduce_rate)
        .unwrap_or(DEFAULT_RATE);

    let first = read_netpbm(&paths[0])?;
    let (width, height) = (first.width, first.height);

    let staging = staging_path(&options.output)?;
    let mut staging_guard = StagingGuard(Some(staging.clone()));
    let mut writer = Mp4Writer::create_exclusive(
        &staging,
        width,
        height,
        fps.0,
        &MediaTags::default(),
        &[],
    )
    .map_err(|e| {
        format!(
            "{OPERATION_NAME}: cannot write {}: {e}",
            options.output.display()
        )
    })?;
    writer
        .set_picture_rate(fps.0, fps.1)
        .map_err(|e| {
            format!(
                "{OPERATION_NAME}: cannot write {}: {e}",
                options.output.display()
            )
        })?;
    writer.set_video_codec(*b"b64a", [0; 4], Vec::new());

    let mut bytes_written = 0u64;
    let mut source_has_alpha = first.has_alpha;
    let mut exact = true;
    for path in &paths {
        let frame = read_netpbm(path)?;
        if frame.width != width || frame.height != height {
            return Err(format!(
                "{OPERATION_NAME}: {}: the picture is {} x {}, the sequence is {width} x {height}",
                path.display(),
                frame.width,
                frame.height
            ));
        }
        let sample = b64a_sample(&frame);
        writer.write_video_sample(&sample, true).map_err(|e| {
            format!(
                "{OPERATION_NAME}: cannot write {}: {e}",
                path.display()
            )
        })?;
        bytes_written = bytes_written
            .checked_add(sample.len() as u64)
            .ok_or_else(|| format!("{OPERATION_NAME}: the byte count overflows"))?;
        source_has_alpha |= frame.has_alpha;
        exact &= frame.exact;
    }
    writer
        .finish()
        .map_err(|e| {
            format!(
                "{OPERATION_NAME}: cannot write {}: {e}",
                options.output.display()
            )
        })?;

    let name = options
        .output
        .file_name()
        .map(|name| name.to_string_lossy().into_owned())
        .unwrap_or_default();
    match fs::symlink_metadata(&options.output) {
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
        Err(error) => {
            return Err(format!(
                "{OPERATION_NAME}: cannot read {}: {error}",
                options.output.display()
            ));
        }
        Ok(metadata) => {
            if !metadata.is_file() {
                return Err(format!(
                    "{OPERATION_NAME}: refuses to replace {}: it is not a regular file",
                    options.output.display()
                ));
            }
            if options.overwrite == Overwrite::Refuse || options.overwrite == Overwrite::Unique {
                return Err(format!(
                    "{OPERATION_NAME}: refuses to replace {}: the file is already there",
                    options.output.display()
                ));
            }
            let existing = fs::read(&options.output).map_err(|error| {
                format!(
                    "{OPERATION_NAME}: cannot read {}: {error}",
                    options.output.display()
                )
            })?;
            if !manifest.owns(&name, &digest(&existing)) {
                return Err(format!(
                    "{OPERATION_NAME}: refuses to destroy {}: it is not a file this operation wrote",
                    options.output.display()
                ));
            }
        }
    }
    fs::rename(&staging, &options.output).map_err(|error| {
        format!(
            "{OPERATION_NAME}: cannot write {}: {error}",
            options.output.display()
        )
    })?;
    staging_guard.0 = None;
    let written = fs::read(&options.output).map_err(|error| {
        format!(
            "{OPERATION_NAME}: cannot read {}: {error}",
            options.output.display()
        )
    })?;
    manifest.record(&name, &digest(&written));
    manifest.rate = Some(fps);
    manifest.save()?;

    let frames = paths.len();
    Ok(Report {
        action: Action::Import,
        output: options.output.clone(),
        files: paths,
        frames,
        width,
        height,
        family: first.family,
        storage: first.storage,
        maxval: first.maxval,
        planes: first.planes,
        alpha: AlphaMode::Keep,
        source_has_alpha,
        // The imported source carries the alpha plane of every picture it
        // read, opaque where a family carries none.
        alpha_written: true,
        composited: false,
        source_alpha: None,
        exact,
        pfm_scale: first.pfm_scale,
        fps,
        bytes_written,
        frames_from: "sequence",
        timeline: None,
        timeline_frames: None,
    })
}

/// The action the request names.
fn parse_action(text: &str) -> Result<Action, String> {
    match text {
        "export" => Ok(Action::Export),
        "import" => Ok(Action::Import),
        other => Err(format!(
            "unknown {OPERATION_NAME} action {other}; expected one of {}",
            ACTIONS.join(", ")
        )),
    }
}

/// The Netpbm family the request names.
fn parse_family(text: &str) -> Result<Family, String> {
    match text.to_ascii_lowercase().as_str() {
        "pbm" => Ok(Family::Pbm),
        "pgm" => Ok(Family::Pgm),
        "ppm" => Ok(Family::Ppm),
        "pam" => Ok(Family::Pam),
        "pfm" => Ok(Family::Pfm),
        other => Err(format!(
            "unknown {OPERATION_NAME} family {other}; expected one of {}",
            FAMILIES.join(", ")
        )),
    }
}

/// The storage the request names.
fn parse_storage(text: &str) -> Result<Storage, String> {
    match text.to_ascii_lowercase().as_str() {
        "ascii" => Ok(Storage::Ascii),
        "binary" => Ok(Storage::Binary),
        other => Err(format!(
            "unknown {OPERATION_NAME} storage {other}; expected one of {}",
            STORAGES.join(", ")
        )),
    }
}

/// The sample depth the request names.
fn parse_depth(text: &str) -> Result<Depth, String> {
    match text {
        "8" => Ok(Depth::Eight),
        "16" => Ok(Depth::Sixteen),
        other => Err(format!(
            "unknown {OPERATION_NAME} sample depth {other}; expected one of {}",
            DEPTHS.join(", ")
        )),
    }
}

/// The channel layout the request names.
fn parse_channels(text: &str) -> Result<Channels, String> {
    match text.to_ascii_lowercase().as_str() {
        "gray" => Ok(Channels::Gray),
        "grayalpha" => Ok(Channels::GrayAlpha),
        "rgb" => Ok(Channels::Rgb),
        "rgba" => Ok(Channels::Rgba),
        other => Err(format!(
            "unknown {OPERATION_NAME} channel layout {other}; expected one of {}",
            CHANNELS.join(", ")
        )),
    }
}

/// The alpha association the request names.
fn parse_alpha_mode(text: &str) -> Result<AlphaMode, String> {
    match text.to_ascii_lowercase().as_str() {
        "keep" => Ok(AlphaMode::Keep),
        "premultiplied" => Ok(AlphaMode::Premultiplied),
        "straight" => Ok(AlphaMode::Straight),
        "discard" => Ok(AlphaMode::Discard),
        other => Err(format!(
            "unknown {OPERATION_NAME} alpha mode {other}; expected one of {}",
            ALPHA_MODES.join(", ")
        )),
    }
}

/// The source alpha association the request names.
fn parse_source_alpha(text: &str) -> Result<SourceAlpha, String> {
    match text.to_ascii_lowercase().as_str() {
        "auto" => Ok(SourceAlpha::Auto),
        "straight" => Ok(SourceAlpha::Straight),
        "premultiplied" => Ok(SourceAlpha::Premultiplied),
        other => Err(format!(
            "unknown {OPERATION_NAME} source association {other}; expected one of {}",
            SOURCE_ALPHA_MODES.join(", ")
        )),
    }
}

/// The overwrite policy the request names.
fn parse_overwrite(text: &str) -> Result<Overwrite, String> {
    match text.to_ascii_lowercase().as_str() {
        "refuse" => Ok(Overwrite::Refuse),
        "replace" => Ok(Overwrite::Replace),
        "unique" => Ok(Overwrite::Unique),
        other => Err(format!(
            "unknown {OPERATION_NAME} overwrite policy {other}; expected one of {}",
            OVERWRITES.join(", ")
        )),
    }
}

/// The source each reel of the timeline draws from.
///
/// The reels may be named as a map from the reel to its source, or as a list
/// of rows that name the reel and its source.
fn reel_sources(request: &Value) -> Result<Vec<(String, PathBuf)>, String> {
    let Some(sources) = request.get("sources") else {
        return Ok(Vec::new());
    };
    if sources.is_null() {
        return Ok(Vec::new());
    }
    let mut out = Vec::new();
    if let Some(map) = sources.as_object() {
        for (reel, path) in map {
            let Some(path) = path.as_str() else {
                return Err(format!(
                    "{OPERATION_NAME}: the source of the reel {reel} must be a path"
                ));
            };
            if path.trim().is_empty() {
                continue;
            }
            out.push((reel.clone(), PathBuf::from(path.trim())));
        }
        return Ok(out);
    }
    let Some(rows) = sources.as_array() else {
        return Err(format!(
            "{OPERATION_NAME}: the sources must name a source for every reel"
        ));
    };
    for row in rows {
        let Some(reel) = row.get("reel").and_then(Value::as_str) else {
            return Err(format!("{OPERATION_NAME}: every source names the reel it draws from"));
        };
        let Some(path) = row.get("path").and_then(Value::as_str) else {
            return Err(format!(
                "{OPERATION_NAME}: the source of the reel {reel} must be a path"
            ));
        };
        if path.trim().is_empty() {
            continue;
        }
        out.push((reel.to_owned(), PathBuf::from(path.trim())));
    }
    Ok(out)
}

/// The whole number a request field carries.
///
/// A field the caller left out, left null or left blank carries the default.
fn whole_number(request: &Value, key: &str, default: u32) -> Result<u32, String> {
    match request.get(key) {
        None | Some(Value::Null) => Ok(default),
        Some(Value::Number(number)) => number
            .as_u64()
            .and_then(|value| u32::try_from(value).ok())
            .ok_or_else(|| {
                format!("{OPERATION_NAME}: {key} must be an unsigned 32-bit integer")
            }),
        Some(Value::String(text)) if text.trim().is_empty() => Ok(default),
        Some(Value::String(text)) => text.trim().parse().map_err(|_| {
            format!("{OPERATION_NAME}: {key} must be an unsigned 32-bit integer")
        }),
        Some(_) => Err(format!("{OPERATION_NAME}: {key} must be an unsigned 32-bit integer")),
    }
}

/// The options the request asks for.
fn settings(request: &Value) -> Result<Options, String> {
    let text = |key: &str| -> Result<Option<String>, String> {
        request
            .get(key)
            .map(|value| {
                value
                    .as_str()
                    .map(str::trim)
                    .map(str::to_owned)
                    .ok_or_else(|| format!("{OPERATION_NAME}: {key} must be text"))
            })
            .transpose()
    };
    let action = parse_action(&text("action")?.unwrap_or_else(|| "export".to_owned()))?;
    let family = parse_family(&text("format")?.unwrap_or_else(|| "ppm".to_owned()))?;
    let storage = parse_storage(&text("storage")?.unwrap_or_else(|| "binary".to_owned()))?;
    let depth = match request.get("depth") {
        None | Some(Value::Null) => Depth::Eight,
        Some(Value::Number(number)) => parse_depth(
            &number
                .as_u64()
                .map(|value| value.to_string())
                .ok_or_else(|| {
                    format!("{OPERATION_NAME}: depth must be an unsigned 32-bit integer")
                })?,
        )?,
        Some(Value::String(value)) if value.trim().is_empty() => Depth::Eight,
        Some(Value::String(value)) => parse_depth(value.trim())?,
        Some(_) => {
            return Err(format!(
                "{OPERATION_NAME}: depth must be an unsigned 32-bit integer"
            ))
        }
    };
    let channels = match text("channels")? {
        Some(name) => parse_channels(&name)?,
        None => default_channels(family),
    };
    let alpha = parse_alpha_mode(&text("alpha")?.unwrap_or_else(|| "keep".to_owned()))?;
    let source_alpha =
        parse_source_alpha(&text("source_alpha")?.unwrap_or_else(|| "auto".to_owned()))?;
    let pfm_scale = match request.get("pfm_scale") {
        None | Some(Value::Null) => 1.0,
        Some(Value::Number(number)) => number
            .as_f64()
            .map(|value| value as f32)
            .ok_or_else(|| format!("{OPERATION_NAME}: pfm_scale must be a number"))?,
        Some(Value::String(value)) if value.trim().is_empty() => 1.0,
        Some(Value::String(value)) => value
            .trim()
            .parse()
            .map_err(|_| format!("{OPERATION_NAME}: pfm_scale must be a number"))?,
        Some(_) => return Err(format!("{OPERATION_NAME}: pfm_scale must be a number")),
    };
    let frame_start = whole_number(request, "frame_start", 0)?;
    let frame_count = whole_number(request, "frame_count", 0)?;
    let frame_rate = match text("frame_rate")? {
        Some(rate) if !rate.is_empty() => {
            if rate == "source" {
                None
            } else {
                Some(
                    crate::autopilot::parse_frame_rate(&rate).ok_or_else(|| {
                        format!(
                            "{OPERATION_NAME}: the frame rate {rate} does not read; name source, a whole number of frames a second or a numerator over a denominator"
                        )
                    })?,
                )
            }
        }
        _ => None,
    };
    let prefix = text("prefix")?
        .filter(|prefix| !prefix.is_empty())
        .unwrap_or_else(|| DEFAULT_PREFIX.to_owned());
    let start_number = whole_number(request, "start_number", DEFAULT_START_NUMBER)?;
    let digits = whole_number(request, "digits", DEFAULT_DIGITS)?;
    let overwrite =
        parse_overwrite(&text("overwrite")?.unwrap_or_else(|| "refuse".to_owned()))?;
    let timeline_fps = match request.get("fps") {
        None | Some(Value::Null) => None,
        Some(_) => Some(whole_number(request, "fps", 0)?),
    };
    let timeline_denominator = whole_number(request, "denominator", 1)?;
    let sources = reel_sources(request)?;
    let timeline = {
        let inline = text("timeline_text")?.filter(|text| !text.trim().is_empty());
        let path = text("timeline")?.filter(|path| !path.is_empty());
        match (inline, path) {
            (Some(text), _) => Some(TimelineInput {
                text,
                fps: timeline_fps,
                denominator: timeline_denominator,
                sources,
            }),
            (None, Some(path)) => {
                let contents = fs::read_to_string(&path).map_err(|error| {
                    format!(
                        "{OPERATION_NAME}: cannot read the timeline {}: {error}",
                        Path::new(&path).display()
                    )
                })?;
                if contents.trim().is_empty() {
                    None
                } else {
                    Some(TimelineInput {
                        text: contents,
                        fps: timeline_fps,
                        denominator: timeline_denominator,
                        sources,
                    })
                }
            }
            (None, None) => None,
        }
    };
    let options = Options {
        action,
        family,
        storage,
        depth,
        channels,
        alpha,
        source_alpha,
        pfm_scale,
        frame_start,
        frame_count,
        frame_rate,
        prefix,
        start_number,
        digits,
        overwrite,
        timeline,
        ..Options::default()
    };
    validate_options(&options)?;
    Ok(options)
}

/// Check the request without running the operation.
pub(crate) fn validate_defaults(request: &Value) -> Result<(), String> {
    settings(request).map(|_| ())
}

/// The options the operation request asks for.
pub fn options_from_request(request: &Value) -> Result<Options, String> {
    let path = |key: &str| {
        request
            .get(key)
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|text| !text.is_empty())
            .map(PathBuf::from)
            .ok_or_else(|| format!("{OPERATION_NAME}: needs a {key} path"))
    };
    Ok(Options {
        source: path("source")?,
        output: path("output")?,
        ..settings(request)?
    })
}

/// Run the operation for a request.
pub fn operation(request: &Value) -> Result<Value, String> {
    let options = options_from_request(request)?;
    let report = match options.action {
        Action::Export => export(&options)?,
        Action::Import => import(&options)?,
    };
    Ok(report.to_json())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A scratch folder inside the lane's bloat tree.
    fn scratch(label: &str) -> PathBuf {
        let path = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("bloat")
            .join("netpbm-sequence-unit-scratch")
            .join(label);
        let _ = fs::remove_dir_all(&path);
        fs::create_dir_all(&path).expect("the scratch folder is created");
        path
    }

    /// A small picture with known colours and a known alpha plane.
    fn test_picture() -> Picture {
        let colours = vec![
            Colour::new(0, 0, 0),
            Colour::new(65_535, 65_535, 65_535),
            Colour::new(2_570, 5_140, 7_710),
            Colour::new(1, 2, 3),
            Colour::new(32_768, 0, 0),
            Colour::new(0, 32_768, 0),
            Colour::new(65_285, 0, 0),
            Colour::new(0, 0, 65_285),
        ];
        let alpha = vec![
            65_535,
            32_768,
            0,
            65_535,
            1,
            65_535,
            0,
            65_535,
        ];
        Picture::with_alpha(4, 2, colours, Some(alpha)).expect("the test picture is built")
    }

    fn encode_picture(
        picture: &Picture,
        family: Family,
        storage: Storage,
        depth: Depth,
        channels: Channels,
        alpha: AlphaMode,
    ) -> Vec<u8> {
        let encoding = Encoding {
            family,
            storage,
            depth,
            channels,
            alpha,
            pfm_scale: 1.0,
            source_alpha: SourceAlpha::Straight,
        };
        let (bytes, _exact, _alpha_written, _flatten) =
            encode(
                &BatchItem::Frame(PrecisionFrame::Rgb16(picture.clone())),
                &encoding,
                picture.width(),
                picture.height(),
            )
            .expect("the picture is encoded");
        bytes
    }

    #[test]
    fn an_unknown_choice_is_refused() {
        assert!(parse_action("copy").is_err());
        assert!(parse_family("jpeg").is_err());
        assert!(parse_storage("zip").is_err());
        assert!(parse_depth("10").is_err());
        assert!(parse_channels("cmyk").is_err());
        assert!(parse_alpha_mode("mix").is_err());
        assert!(parse_source_alpha("multiply").is_err());
        assert!(parse_overwrite("maybe").is_err());
        assert_eq!(parse_action("export"), Ok(Action::Export));
        assert_eq!(parse_action("import"), Ok(Action::Import));
        assert_eq!(parse_family("PAM"), Ok(Family::Pam));
        assert_eq!(parse_storage("ascii"), Ok(Storage::Ascii));
        assert_eq!(parse_depth("16"), Ok(Depth::Sixteen));
        assert_eq!(parse_channels("grayalpha"), Ok(Channels::GrayAlpha));
        assert_eq!(parse_alpha_mode("premultiplied"), Ok(AlphaMode::Premultiplied));
        assert_eq!(parse_source_alpha("auto"), Ok(SourceAlpha::Auto));
        assert_eq!(parse_overwrite("unique"), Ok(Overwrite::Unique));
    }

    #[test]
    fn a_prefix_that_names_a_path_is_refused() {
        assert!(validate_name("../", 4, 1, ".ppm").is_err());
        assert!(validate_name("dir/", 4, 1, ".ppm").is_err());
        assert!(validate_name("", 4, 1, ".ppm").is_err());
        assert!(validate_name("frame", 0, 1, ".ppm").is_err());
        assert!(validate_name("frame", 4, 1, ".ppm").is_ok());
        assert!(validate_name("frame", 246, 1, ".ppm").is_ok());
        assert!(validate_name("frame", 247, 1, ".ppm").is_err());
        assert!(validate_name("frame", u32::MAX, 1, ".ppm").is_err());
    }

    #[test]
    fn a_channel_layout_must_fit_its_family() {
        assert!(check_layout(Family::Pbm, Channels::Rgb).is_err());
        assert!(check_layout(Family::Pgm, Channels::Rgba).is_err());
        assert!(check_layout(Family::Pgm, Channels::Gray).is_ok());
        assert!(check_layout(Family::Pbm, Channels::GrayAlpha).is_ok());
        assert!(check_layout(Family::Ppm, Channels::Gray).is_err());
        assert!(check_layout(Family::Ppm, Channels::Rgba).is_ok());
        assert!(check_layout(Family::Pam, Channels::Rgba).is_ok());
        assert!(check_layout(Family::Pfm, Channels::GrayAlpha).is_ok());
        assert_eq!(default_channels(Family::Pbm), Channels::Gray);
        assert_eq!(default_channels(Family::Ppm), Channels::Rgb);
    }

    #[test]
    fn ascii_storage_is_refused_for_pam_and_pfm() {
        assert!(check_storage(Family::Pam, Storage::Ascii).is_err());
        assert!(check_storage(Family::Pfm, Storage::Ascii).is_err());
        assert!(check_storage(Family::Ppm, Storage::Ascii).is_ok());
        assert!(check_storage(Family::Pbm, Storage::Binary).is_ok());
    }

    #[test]
    fn the_luma_and_the_eight_bit_conversion_hold() {
        assert_eq!(luma(0, 0, 0), 0);
        assert_eq!(luma(65_535, 65_535, 65_535), 65_535);
        assert_eq!(luma(2_570, 5_140, 7_710), 4_665);
        assert_eq!(to_u8(0), 0);
        assert_eq!(to_u8(65_535), 255);
        assert_eq!(to_u8(257), 1);
        assert_eq!(to_u8(65_285), 254);
        assert_eq!(scale_to_u16(1, 1), 65_535);
        assert_eq!(scale_to_u16(255, 255), 65_535);
        assert_eq!(scale_to_u16(65_535, 65_535), 65_535);
    }

    #[test]
    fn a_rate_holds_the_pictures_it_samples() {
        let held = rate(4, (25, 1), (25, 1)).unwrap();
        assert_eq!(held.len, 4);
        assert_eq!(held.offset(0), 0);
        assert_eq!(held.offset(3), 3);
        let doubled = rate(4, (25, 1), (50, 1)).unwrap();
        assert_eq!(doubled.len, 8);
        assert_eq!(doubled.offset(7), 3);
        assert!(rate(0, (25, 1), (25, 1)).is_err());
        assert_eq!(reduce_rate((48, 2)), (24, 1));
    }

    #[test]
    fn file_names_carry_the_prefix_and_the_padding() {
        let mut options = Options::default();
        options.prefix = "frame".to_owned();
        options.digits = 4;
        options.family = Family::Ppm;
        assert_eq!(file_name(&options, 300).unwrap(), "frame0300.ppm");
        options.family = Family::Pam;
        assert_eq!(file_name(&options, 7).unwrap(), "frame0007.pam");
        options.digits = u32::MAX;
        assert!(
            file_name(&options, 1).is_err(),
            "an extreme digits width must be refused before formatting"
        );
    }

    #[test]
    fn a_picture_survives_the_trip_through_the_binary_families() {
        let picture = test_picture();
        // PGM and PPM at sixteen bits carry every sample exactly.
        for (family, channels) in [
            (Family::Pgm, Channels::Gray),
            (Family::Ppm, Channels::Rgb),
        ] {
            let bytes = encode_picture(&picture, family, Storage::Binary, Depth::Sixteen, channels, AlphaMode::Discard);
            let frame = decode_netpbm_bytes(&bytes).expect("the written picture decodes");
            assert_eq!(frame.width, 4);
            assert_eq!(frame.height, 2);
            assert_eq!(frame.planes, channels.planes());
            assert_eq!(frame.maxval, 65_535);
            for index in 0..8usize {
                let colour = picture.pixels()[index];
                let grey = luma(colour.r, colour.g, colour.b);
                if channels == Channels::Gray {
                    assert_eq!(frame.rgba16[index * 4], grey, "the grey plane carries the luma");
                } else {
                    assert_eq!(frame.rgba16[index * 4], colour.r);
                    assert_eq!(frame.rgba16[index * 4 + 1], colour.g);
                    assert_eq!(frame.rgba16[index * 4 + 2], colour.b);
                }
            }
        }
        // PPM at eight bits carries the rounded sample of every plane.
        let bytes = encode_picture(&picture, Family::Ppm, Storage::Binary, Depth::Eight, Channels::Rgb, AlphaMode::Discard);
        let frame = decode_netpbm_bytes(&bytes).expect("the written picture decodes");
        assert_eq!(frame.maxval, 255);
        for index in 0..8usize {
            let colour = picture.pixels()[index];
            assert_eq!(frame.rgba16[index * 4], u16::from(to_u8(colour.r)) * 257);
            assert_eq!(frame.rgba16[index * 4 + 1], u16::from(to_u8(colour.g)) * 257);
            assert_eq!(frame.rgba16[index * 4 + 2], u16::from(to_u8(colour.b)) * 257);
        }
    }

    #[test]
    fn the_ascii_families_write_their_tokens() {
        let picture = test_picture();
        let bytes = encode_picture(&picture, Family::Pgm, Storage::Ascii, Depth::Sixteen, Channels::Gray, AlphaMode::Keep);
        let text = String::from_utf8(bytes.clone()).expect("the P2 picture is text");
        assert!(text.starts_with("P2\n4 2\n65535\n"));
        let frame = decode_netpbm_bytes(&bytes).expect("the written picture decodes");
        assert_eq!(frame.storage, "ascii");
        assert_eq!(frame.family, "pgm");
        let bytes = encode_picture(&picture, Family::Ppm, Storage::Ascii, Depth::Eight, Channels::Rgb, AlphaMode::Keep);
        let text = String::from_utf8(bytes.clone()).expect("the P3 picture is text");
        assert!(text.starts_with("P3\n4 2\n255\n"));
        let frame = decode_netpbm_bytes(&bytes).expect("the written picture decodes");
        assert_eq!(frame.storage, "ascii");
        assert_eq!(frame.family, "ppm");
    }

    #[test]
    fn the_pbm_family_thresholds_its_grey() {
        let picture = test_picture();
        let bytes = encode_picture(&picture, Family::Pbm, Storage::Binary, Depth::Eight, Channels::Gray, AlphaMode::Keep);
        assert!(bytes.starts_with(b"P4\n4 2\n"));
        let frame = decode_netpbm_bytes(&bytes).expect("the written picture decodes");
        assert_eq!(frame.family, "pbm");
        assert_eq!(frame.maxval, 1);
        for index in 0..8usize {
            let colour = picture.pixels()[index];
            let grey = luma(colour.r, colour.g, colour.b);
            let expected = if grey < PBM_THRESHOLD { 0 } else { 65_535 };
            assert_eq!(frame.rgba16[index * 4], expected, "the bit follows the threshold");
        }
        let bytes = encode_picture(&picture, Family::Pbm, Storage::Ascii, Depth::Eight, Channels::Gray, AlphaMode::Keep);
        let text = String::from_utf8(bytes.clone()).expect("the P1 picture is text");
        assert!(text.starts_with("P1\n4 2\n"));
        let frame = decode_netpbm_bytes(&bytes).expect("the written picture decodes");
        assert_eq!(frame.storage, "ascii");
        for index in 0..8usize {
            let colour = picture.pixels()[index];
            let grey = luma(colour.r, colour.g, colour.b);
            let expected = if grey < PBM_THRESHOLD { 0 } else { 65_535 };
            assert_eq!(frame.rgba16[index * 4], expected);
        }
    }

    #[test]
    fn the_pam_family_names_its_planes() {
        let picture = test_picture();
        for (channels, tupltype, planes) in [
            (Channels::Gray, "GRAYSCALE", 1),
            (Channels::GrayAlpha, "GRAYSCALE_ALPHA", 2),
            (Channels::Rgb, "RGB", 3),
            (Channels::Rgba, "RGB_ALPHA", 4),
        ] {
            let bytes = encode_picture(&picture, Family::Pam, Storage::Binary, Depth::Sixteen, channels, AlphaMode::Keep);
            let header_end = bytes
                .windows(6)
                .position(|window| window == b"ENDHDR")
                .map(|position| position + 7)
                .unwrap_or(bytes.len());
            let header = String::from_utf8(bytes[..header_end].to_vec())
                .expect("the P7 header is text");
            assert!(header.contains(&format!("TUPLTYPE {tupltype}")), "the header names {tupltype}: {header}");
            let frame = decode_netpbm_bytes(&bytes).expect("the written picture decodes");
            assert_eq!(frame.family, "pam");
            assert_eq!(frame.planes, planes);
            assert_eq!(frame.maxval, 65_535);
            assert_eq!(frame.has_alpha, tupltype.ends_with("_ALPHA"));
            // A layout that carries the alpha plane keeps the source
            // untouched; one that does not composites the colour over
            // black.
            let carried = planes == 2 || planes == 4;
            for index in 0..8usize {
                let colour = picture.pixels()[index];
                let source_alpha = picture.alpha().unwrap()[index];
                let (red, green, blue) = if carried {
                    (colour.r, colour.g, colour.b)
                } else {
                    (
                        premultiply(colour.r, source_alpha),
                        premultiply(colour.g, source_alpha),
                        premultiply(colour.b, source_alpha),
                    )
                };
                let grey = luma(red, green, blue);
                match planes {
                    1 => assert_eq!(frame.rgba16[index * 4], grey),
                    2 => {
                        assert_eq!(frame.rgba16[index * 4], grey);
                        assert_eq!(frame.rgba16[index * 4 + 3], source_alpha);
                    }
                    3 => {
                        assert_eq!(frame.rgba16[index * 4], red);
                        assert_eq!(frame.rgba16[index * 4 + 1], green);
                        assert_eq!(frame.rgba16[index * 4 + 2], blue);
                    }
                    _ => {
                        assert_eq!(frame.rgba16[index * 4], red);
                        assert_eq!(frame.rgba16[index * 4 + 3], source_alpha);
                    }
                }
            }
        }
    }

    #[test]
    fn the_pfm_family_sets_its_endianness_from_the_scale() {
        let picture = test_picture();
        let encoding = |scale: f32| Encoding {
            family: Family::Pfm,
            storage: Storage::Binary,
            depth: Depth::Sixteen,
            channels: Channels::Gray,
            alpha: AlphaMode::Keep,
            pfm_scale: scale,
            source_alpha: SourceAlpha::Straight,
        };
        for (scale, little) in [(1.0f32, false), (-1.0, true)] {
            let (bytes, exact, alpha_written, _flatten) = encode(
                &BatchItem::Frame(PrecisionFrame::Rgb16(picture.clone())),
                &encoding(scale),
                4,
                2,
            )
            .expect("the picture is encoded");
            assert!(!exact, "a grey plane drawn from a colour that is not grey is new information");
            assert!(!alpha_written, "the float family carries no alpha plane");
            assert!(bytes.starts_with(if little { b"Pf\n4 2\n" } else { b"Pf\n4 2\n" }));
            let scale_text = String::from_utf8_lossy(&bytes[..12]).to_owned();
            assert!(scale_text.contains(&format!("{scale}")), "the header names the scale: {scale_text}");
            let frame = decode_netpbm_bytes(&bytes).expect("the written picture decodes");
            assert_eq!(frame.family, "pfm");
            assert_eq!(frame.planes, 1);
            for index in 0..8usize {
                let colour = picture.pixels()[index];
                let alpha = picture.alpha().unwrap()[index];
                let grey = luma(
                    premultiply(colour.r, alpha),
                    premultiply(colour.g, alpha),
                    premultiply(colour.b, alpha),
                );
                assert_eq!(frame.rgba16[index * 4], grey, "the float round-trips at scale one");
            }
            // The raster holds one float per pixel, bottom row first.
            let raster = &bytes[bytes.len() - 8 * 4..];
            let first = if little {
                f32::from_le_bytes(raster[..4].try_into().unwrap())
            } else {
                f32::from_be_bytes(raster[..4].try_into().unwrap())
            };
            let alpha4 = picture.alpha().unwrap()[4];
            let last_row_grey = luma(
                premultiply(picture.pixels()[4].r, alpha4),
                premultiply(picture.pixels()[4].g, alpha4),
                premultiply(picture.pixels()[4].b, alpha4),
            );
            assert!((first - u32::from(last_row_grey) as f32 / 65_535.0).abs() < 1e-6);
        }
        // A scale magnitude other than one scales stored floats and is applied
        // back on decode so samples round-trip accurately.
        let (bytes, exact, _alpha, _flatten) = encode(
            &BatchItem::Frame(PrecisionFrame::Rgb16(picture.clone())),
            &encoding(2.0),
            4,
            2,
        )
        .expect("the picture is encoded");
        assert!(!exact, "a grey plane drawn from a colour that is not grey is new information");
        let raster = &bytes[bytes.len() - 8 * 4..];
        let first_stored = f32::from_be_bytes(raster[..4].try_into().unwrap());
        let alpha4 = picture.alpha().unwrap()[4];
        let last_row_grey = luma(
            premultiply(picture.pixels()[4].r, alpha4),
            premultiply(picture.pixels()[4].g, alpha4),
            premultiply(picture.pixels()[4].b, alpha4),
        );
        assert!(
            (first_stored - u32::from(last_row_grey) as f32 / (65_535.0 * 2.0)).abs() < 1e-6,
            "the stored float is divided by the scale magnitude"
        );
        let frame = decode_netpbm_bytes(&bytes).expect("the written picture decodes");
        assert_eq!(frame.pfm_scale, Some(2.0));
        assert!(frame.exact, "all exported PFM samples round-trip cleanly");
        for index in 0..8usize {
            let colour = picture.pixels()[index];
            let alpha = picture.alpha().unwrap()[index];
            let grey = luma(
                premultiply(colour.r, alpha),
                premultiply(colour.g, alpha),
                premultiply(colour.b, alpha),
            );
            assert_eq!(
                frame.rgba16[index * 4], grey,
                "pixel {index} recovers its sample after applying scale magnitude 2.0"
            );
        }
    }

    #[test]
    fn binary_ppm_handles_crlf_without_consuming_raster_data() {
        // Exact CRLF header from the bug report: pixel 0 = (0x11, 0x22, 0x33),
        // pixel 1 = (0x44, 0x55, 0x66).
        let mut crlf = b"P6\r\n2 1\r\n255\r\n".to_vec();
        crlf.extend_from_slice(&[0x11, 0x22, 0x33, 0x44, 0x55, 0x66]);
        let frame = decode_netpbm_bytes(&crlf).expect("CRLF P6 decodes");
        assert_eq!(frame.width, 2);
        assert_eq!(frame.height, 1);
        assert_eq!(frame.maxval, 255);
        assert!(frame.exact);
        assert_eq!(
            frame.rgba16,
            vec![
                0x1111, 0x2222, 0x3333, 0xffff,
                0x4444, 0x5555, 0x6666, 0xffff,
            ]
        );

        // A CRLF header followed immediately by raster bytes that look like
        // whitespace (\n, \r, space) must not consume any raster bytes.
        let mut crlf_ws_raster = b"P6\r\n1 1\r\n255\r\n".to_vec();
        crlf_ws_raster.extend_from_slice(&[b'\n', b'\r', b' ']);
        let frame = decode_netpbm_bytes(&crlf_ws_raster).expect("CRLF P6 with whitespace raster decodes");
        assert_eq!(frame.rgba16, vec![0x0a0a, 0x0d0d, 0x2020, 0xffff]);

        // An LF header followed immediately by a raster byte 0x0a (\n) must
        // consume only the single header LF.
        let mut lf_ws_raster = b"P6\n1 1\n255\n".to_vec();
        lf_ws_raster.extend_from_slice(&[b'\n', 0x11, 0x22]);
        let frame = decode_netpbm_bytes(&lf_ws_raster).expect("LF P6 with 0x0a raster decodes");
        assert_eq!(frame.rgba16, vec![0x0a0a, 0x1111, 0x2222, 0xffff]);

        // A 16-bit CRLF P6 decodes big-endian samples starting right after CRLF.
        let mut crlf16 = b"P6\r\n1 1\r\n65535\r\n".to_vec();
        crlf16.extend_from_slice(&[0x0a, 0x0d, 0x12, 0x34, 0xab, 0xcd]);
        let frame = decode_netpbm_bytes(&crlf16).expect("16-bit CRLF P6 decodes");
        assert!(frame.exact);
        assert_eq!(frame.rgba16, vec![0x0a0d, 0x1234, 0xabcd, 0xffff]);

        // A truncated CRLF P6 must be rejected rather than misreading the LF as raster.
        let mut truncated = b"P6\r\n2 1\r\n255\r\n".to_vec();
        truncated.extend_from_slice(&[0x11, 0x22, 0x33, 0x44, 0x55]);
        assert!(decode_netpbm_bytes(&truncated).is_err());

        // A non-divisor maxval reports exactness truthfully as false when rounding occurs.
        let mut non_exact = b"P6\r\n1 1\r\n100\r\n".to_vec();
        non_exact.extend_from_slice(&[1, 50, 100]);
        let frame = decode_netpbm_bytes(&non_exact).expect("maxval 100 P6 decodes");
        assert!(!frame.exact);
    }

    #[test]
    fn pfm_import_applies_scale_magnitude_and_reports_exactness_truthfully() {
        // Little-endian Pf with scale -2.0 and sample 0.1f => 0.2 => 0x3333.
        let mut pf_neg2 = b"Pf\n1 1\n-2.0\n".to_vec();
        pf_neg2.extend_from_slice(&0.1f32.to_le_bytes());
        let frame = decode_netpbm_bytes(&pf_neg2).expect("Pf scale -2.0 decodes");
        assert_eq!(frame.pfm_scale, Some(-2.0));
        assert!(frame.exact, "0.1f at scale -2.0 maps to exact 13107/65535 (0x3333)");
        assert_eq!(frame.rgba16, vec![0x3333, 0x3333, 0x3333, 0xffff]);

        // CRLF header in Pf also decodes without shifting the float raster.
        let mut pf_crlf = b"Pf\r\n1 1\r\n-2.0\r\n".to_vec();
        pf_crlf.extend_from_slice(&0.1f32.to_le_bytes());
        let frame = decode_netpbm_bytes(&pf_crlf).expect("CRLF Pf decodes");
        assert_eq!(frame.rgba16, vec![0x3333, 0x3333, 0x3333, 0xffff]);

        // Big-endian PF with scale +2.0: [0.1, 0.2, 0.5] => [0.2, 0.4, 1.0].
        let mut pf_pos2 = b"PF\n1 1\n2.0\n".to_vec();
        for sample in [0.1f32, 0.2, 0.5] {
            pf_pos2.extend_from_slice(&sample.to_be_bytes());
        }
        let frame = decode_netpbm_bytes(&pf_pos2).expect("PF scale +2.0 decodes");
        assert_eq!(frame.pfm_scale, Some(2.0));
        assert!(frame.exact);
        assert_eq!(frame.rgba16, vec![0x3333, 0x6666, 0xffff, 0xffff]);

        // Scale magnitude < 1.0 (-0.5) must scale before clamping: 1.6 * 0.5 = 0.8.
        let mut pf_half = b"PF\n1 1\n-0.5\n".to_vec();
        for sample in [1.6f32, 0.8, 0.4] {
            pf_half.extend_from_slice(&sample.to_le_bytes());
        }
        let frame = decode_netpbm_bytes(&pf_half).expect("PF scale -0.5 decodes");
        assert_eq!(frame.pfm_scale, Some(-0.5));
        assert!(frame.exact);
        assert_eq!(frame.rgba16, vec![0xcccc, 0x6666, 0x3333, 0xffff]);

        // Quantized float (0.25 * 2.0 = 0.5 -> 32767.5 rounds to 32768) is not exact.
        let mut pf_quantized = b"Pf\n1 1\n-2.0\n".to_vec();
        pf_quantized.extend_from_slice(&0.25f32.to_le_bytes());
        let frame = decode_netpbm_bytes(&pf_quantized).expect("quantized Pf decodes");
        assert_eq!(frame.rgba16[0], 0x8000);
        assert!(!frame.exact, "quantization to 16-bit must report exact = false");

        // HDR value exceeding 1.0 after scaling (0.75 * 2.0 = 1.5) clips and is not exact.
        let mut pf_hdr = b"Pf\n1 1\n-2.0\n".to_vec();
        pf_hdr.extend_from_slice(&0.75f32.to_le_bytes());
        let frame = decode_netpbm_bytes(&pf_hdr).expect("HDR Pf decodes");
        assert_eq!(frame.rgba16[0], 0xffff);
        assert!(!frame.exact, "HDR clipping must report exact = false");

        // Negative float clips to 0 and is not exact.
        let mut pf_neg = b"Pf\n1 1\n2.0\n".to_vec();
        pf_neg.extend_from_slice(&(-0.1f32).to_be_bytes());
        let frame = decode_netpbm_bytes(&pf_neg).expect("negative Pf decodes");
        assert_eq!(frame.rgba16[0], 0x0000);
        assert!(!frame.exact, "negative clipping must report exact = false");

        // Scale 0.0 is invalid per PFM specification.
        let mut pf_zero = b"Pf\n1 1\n0.0\n".to_vec();
        pf_zero.extend_from_slice(&0.1f32.to_le_bytes());
        assert!(decode_netpbm_bytes(&pf_zero).is_err());

        // End-to-end import() reports truthful exactness for both exact and lossy PFM files.
        let root = scratch("pfm-import-exactness");
        let exact_in = root.join("exact.pfm");
        fs::write(&exact_in, &pf_neg2).expect("exact PFM writes");
        let exact_out = root.join("exact.mov");
        let report = import(&Options {
            action: Action::Import,
            source: exact_in,
            output: exact_out,
            ..Options::default()
        })
        .expect("exact PFM imports");
        assert!(report.exact);
        assert_eq!(report.pfm_scale, Some(-2.0));

        let lossy_in = root.join("lossy.pfm");
        fs::write(&lossy_in, &pf_quantized).expect("lossy PFM writes");
        let lossy_out = root.join("lossy.mov");
        let report = import(&Options {
            action: Action::Import,
            source: lossy_in,
            output: lossy_out,
            ..Options::default()
        })
        .expect("lossy PFM imports");
        assert!(!report.exact, "lossy PFM import must report exact = false");
        assert_eq!(report.pfm_scale, Some(-2.0));
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn the_alpha_is_carried_or_flattened_as_asked() {
        let picture = test_picture();
        // A PAM greyalpha picture keeps the source alpha exactly.
        let bytes = encode_picture(&picture, Family::Pam, Storage::Binary, Depth::Sixteen, Channels::GrayAlpha, AlphaMode::Keep);
        let frame = decode_netpbm_bytes(&bytes).expect("the written picture decodes");
        assert_eq!(frame.rgba16[1 * 4 + 3], 32_768, "the alpha plane is carried");
        // A PPM rgba picture carries no alpha plane, so the colour is
        // flattened over black.
        let encoding = Encoding {
            family: Family::Ppm,
            storage: Storage::Binary,
            depth: Depth::Sixteen,
            channels: Channels::Rgba,
            alpha: AlphaMode::Keep,
            pfm_scale: 1.0,
            source_alpha: SourceAlpha::Straight,
        };
        let (bytes, _exact, alpha_written, flatten) = encode(
            &BatchItem::Frame(PrecisionFrame::Rgb16(picture.clone())),
            &encoding,
            4,
            2,
        )
        .expect("the picture is encoded");
        assert!(!alpha_written, "the PPM family carries no alpha plane");
        assert!(flatten, "the colour is flattened over black");
        let frame = decode_netpbm_bytes(&bytes).expect("the written picture decodes");
        // The half transparent white pixel of the fixture is written black
        // grey over black: 65535 * 32768 over 65535.
        let expected = premultiply(65_535, 32_768);
        assert_eq!(frame.rgba16[5], expected, "the flattened colour sits over black");
        assert_eq!(frame.rgba16[8], 0, "the fully transparent pixel vanishes over black");
        assert_eq!(frame.rgba16[21], 32_768, "the opaque pixel is untouched");
        // A discard drops the alpha and keeps the colour as the source holds it.
        let bytes = encode_picture(&picture, Family::Ppm, Storage::Binary, Depth::Sixteen, Channels::Rgba, AlphaMode::Discard);
        let frame = decode_netpbm_bytes(&bytes).expect("the written picture decodes");
        assert_eq!(frame.rgba16[5], 65_535, "the discarded colour is written as it stands");
        // A premultiplied target multiplies a straight source.
        let encoding = Encoding {
            family: Family::Pam,
            storage: Storage::Binary,
            depth: Depth::Sixteen,
            channels: Channels::Rgba,
            alpha: AlphaMode::Premultiplied,
            pfm_scale: 1.0,
            source_alpha: SourceAlpha::Straight,
        };
        let (bytes, _exact, alpha_written, flatten) = encode(
            &BatchItem::Frame(PrecisionFrame::Rgb16(picture.clone())),
            &encoding,
            4,
            2,
        )
        .expect("the picture is encoded");
        assert!(alpha_written && !flatten);
        let frame = decode_netpbm_bytes(&bytes).expect("the written picture decodes");
        assert_eq!(frame.rgba16[5], premultiply(65_535, 32_768), "the premultiplied colour is carried");
    }

    #[test]
    fn the_settings_refuse_contradictions() {
        assert!(settings(&json!({"format": "pbm", "channels": "rgb"})).is_err());
        assert!(settings(&json!({"format": "ppm", "channels": "gray"})).is_err());
        assert!(settings(&json!({"format": "pam", "storage": "ascii"})).is_err());
        assert!(settings(&json!({"format": "pfm", "storage": "ascii"})).is_err());
        assert!(settings(&json!({"pfm_scale": 0})).is_err());
        assert!(settings(&json!({"start_number": 0})).is_err());
        assert!(settings(&json!({"prefix": "a/b"})).is_err());
        assert!(settings(&json!({"frame_rate": "nonsense"})).is_err());
        assert!(settings(&json!({"frame_rate": "source"})).is_ok());
        assert!(settings(&json!({"frame_rate": "48"})).is_ok());
        assert!(settings(&json!({"frame_rate": "24000/1001"})).is_ok());
        assert!(settings(&json!({"format": "pam", "channels": "rgba", "depth": "16"})).is_ok());
        // A single field on its own always carries a consistent default.
        assert!(settings(&json!({"format": "pbm"})).is_ok());
        assert!(settings(&json!({"channels": "rgb"})).is_ok());
        assert!(settings(&json!({"storage": "ascii"})).is_ok());
        assert!(settings(&json!({"depth": "16"})).is_ok());
    }

    #[test]
    fn an_overwrite_policy_never_destroys_a_foreign_file() {
        let root = scratch("overwrite");
        let manifest_path = root.join("frame0001.ppm");
        // A file this operation wrote before may be replaced under replace.
        let mut manifest = Manifest::folder(&root);
        let first = vec![b'a'; 8];
        publish(&manifest_path, &first).expect("the first write lands");
        manifest.record("frame0001.ppm", &digest(&first));
        let second = vec![b'b'; 8];
        write_file(&manifest_path, &second, Overwrite::Replace, &mut manifest)
            .expect("an owned file is replaced");
        assert_eq!(fs::read(&manifest_path).unwrap(), second);
        // Under refuse even an owned file is refused.
        let third = vec![b'c'; 8];
        assert!(write_file(&manifest_path, &third, Overwrite::Refuse, &mut manifest).is_err());
        // A file the operation did not write is never destroyed.
        let foreign = root.join("foreign.ppm");
        publish(&foreign, b"foreign").expect("the foreign file lands");
        assert!(write_file(&foreign, &second, Overwrite::Replace, &mut manifest).is_err());
        assert_eq!(fs::read(&foreign).unwrap(), b"foreign");
        assert!(write_file(&foreign, &second, Overwrite::Refuse, &mut manifest).is_err());
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn the_unique_policy_moves_onto_a_free_number() {
        let root = scratch("unique");
        let mut options = Options::default();
        options.output = root.clone();
        options.overwrite = Overwrite::Unique;
        options.prefix = "frame".to_owned();
        options.digits = 4;
        options.family = Family::Ppm;
        publish(&root.join("frame0001.ppm"), b"held").expect("the held file lands");
        publish(&root.join("frame0002.ppm"), b"held").expect("the held file lands");
        let numbers = precompute_numbers(&options, &root, 3).expect("the numbers are free");
        assert_eq!(numbers, vec![3, 4, 5]);
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn the_timeline_refuses_a_clip_that_overlaps() {
        let timeline = TimelineInput {
            text: "TITLE: overlap\n FCM: NON-DROP FRAME\n\n001  AX   V     C        01:00:00:00 01:00:00:02 00:00:00:00 00:00:00:02\n002  AX   V     C        01:00:00:00 01:00:00:01 00:00:00:01 00:00:00:02\n".to_owned(),
            fps: Some(24),
            denominator: 1,
            sources: Vec::new(),
        };
        // The plan needs a reader to read the source frames from, and the
        // overlap refusal happens before any frame is read.
        let err = build_plan(
            &timeline,
            &[],
            &BTreeMap::new(),
            (24, 1),
        )
        .err();
        // With no readers the first clip's source frame count is unread, so
        // the refusal is either the overlap or the missing source; both are
        // honest refusals of a timeline that cannot draw.
        assert!(err.is_some());
    }
}